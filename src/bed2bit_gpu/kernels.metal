#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// -----------------------------------------------------------------------------
// Register-fused 2-bit PLINK BED Metal kernels (zero float-matrix allocation)
//
//   - K = 1     : SIMD-group scalar dot / coalesced strip AXPY
//   - K >= 2    : Hardware 8x8 `simdgroup_float8x8` + threadgroup SRAM tiling
//                 (unpacks 32x32 tiles in SRAM, zero HBM float materialization)
//   - Supports arbitrary 4-entry per-SNP float4 LUTs (code 00/01/10/11) and
//     optional `row_indices` indirection for post-QC kept SNP subsets.
// -----------------------------------------------------------------------------

struct BedGemmParams {
    uint M;               // number of output SNP rows
    uint N;               // number of samples (original)
    uint bytes_per_snp;   // ceil(N / 4)
    uint padded_n;        // bytes_per_snp * 4
    uint K;               // number of RHS columns (original)
    uint K_pad;           // K rounded up to multiple of K_TILE (8, 16, or 32)
    uint K_out_stride;    // output row stride (K for dense output, K_pad for staged T)
    uint use_row_indices; // 0 = contiguous [0..M), 1 = indirect via row_indices[m]
    uint n_strips;        // row strips for Z^T @ T reduction
    uint strip_rows;      // ceil(M / n_strips)
};

inline float decode_2bit(uint code, float4 lut) {
    float lo = select(lut.x, lut.y, (code & 1u) != 0u);
    float hi = select(lut.z, lut.w, (code & 1u) != 0u);
    return select(lo, hi, (code & 2u) != 0u);
}

// =============================================================================
// 1. K = 1 Forward: t = Z @ v
// =============================================================================
kernel void bed2bit_gemv_k1(
    device const uchar*  packed      [[buffer(0)]],
    device const float4* row_luts    [[buffer(1)]],
    device const float4* v_padded    [[buffer(2)]], // [bytes_per_snp] float4
    device float*        t_out       [[buffer(3)]], // [M]
    constant BedGemmParams& p        [[buffer(4)]],
    device const uint*   row_indices [[buffer(5)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    uint row = tg_id * simds_per_tg + simd_id;
    if (row >= p.M) return;

    uint src_row = (p.use_row_indices != 0u) ? row_indices[row] : row;
    float4 lut = row_luts[row];
    device const uchar* row_ptr = packed + ulong(src_row) * ulong(p.bytes_per_snp);
    float acc = 0.0f;

    for (uint b = lane; b < p.bytes_per_snp; b += 32u) {
        uint byte_u8 = uint(row_ptr[b]);
        float4 q4 = v_padded[b];
        acc += decode_2bit(byte_u8 & 3u, lut)         * q4.x;
        acc += decode_2bit((byte_u8 >> 2u) & 3u, lut) * q4.y;
        acc += decode_2bit((byte_u8 >> 4u) & 3u, lut) * q4.z;
        acc += decode_2bit((byte_u8 >> 6u) & 3u, lut) * q4.w;
    }

    float total = simd_sum(acc);
    if (lane == 0u) {
        t_out[row] = total;
    }
}

// =============================================================================
// 2. K = 1 Backward: Y_partials[strip, b] = sum_r Z[r, 4b..4b+3]^T * t[r]
// =============================================================================
kernel void bed2bit_zt_k1_strip(
    device const uchar*  packed      [[buffer(0)]],
    device const float4* row_luts    [[buffer(1)]],
    device const float*  t_in        [[buffer(2)]], // [M]
    device float4*       partials    [[buffer(3)]], // [n_strips, bytes_per_snp] float4
    constant BedGemmParams& p        [[buffer(4)]],
    device const uint*   row_indices [[buffer(5)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    uint b = gid.x;
    uint strip = gid.y;
    if (b >= p.bytes_per_snp || strip >= p.n_strips) return;

    uint r_start = strip * p.strip_rows;
    uint r_end = min(p.M, r_start + p.strip_rows);
    uint bps = p.bytes_per_snp;

    float4 acc = float4(0.0f);
    for (uint r = r_start; r < r_end; ++r) {
        float tr = t_in[r];
        if (tr == 0.0f) continue;
        uint src_r = (p.use_row_indices != 0u) ? row_indices[r] : r;
        float4 lut = row_luts[r] * tr;
        uint byte_u8 = uint(packed[ulong(src_r) * ulong(bps) + ulong(b)]);
        acc.x += decode_2bit(byte_u8 & 3u, lut);
        acc.y += decode_2bit((byte_u8 >> 2u) & 3u, lut);
        acc.z += decode_2bit((byte_u8 >> 4u) & 3u, lut);
        acc.w += decode_2bit((byte_u8 >> 6u) & 3u, lut);
    }

    partials[ulong(strip) * ulong(bps) + ulong(b)] = acc;
}

kernel void bed2bit_reduce_k1(
    device const float4* partials    [[buffer(0)]], // [n_strips, bytes_per_snp]
    device float4*       y_out       [[buffer(1)]], // [bytes_per_snp]
    constant BedGemmParams& p        [[buffer(2)]],
    uint b                           [[thread_position_in_grid]]
) {
    if (b >= p.bytes_per_snp) return;
    float4 sum = float4(0.0f);
    for (uint s = 0u; s < p.n_strips; ++s) {
        sum += partials[ulong(s) * ulong(p.bytes_per_snp) + ulong(b)];
    }
    y_out[b] = sum;
}

// =============================================================================
// 3. Hardware simdgroup_matrix Forward: T = Z @ V
//    V layout: [padded_n, K_pad] row-major (padded sample rows & K_pad cols = 0)
//    T layout: [M, K_out_stride] row-major
//    Threadgroup: 128 threads (4 simdgroups), computes 32 rows x K_TILE cols.
// =============================================================================
template <uint K_TILE>
inline void bed2bit_gemm_fwd_sg_impl(
    device const uchar*  packed,
    device const float4* row_luts,
    device const float*  v_rm,
    device float*        t_out,
    constant BedGemmParams& p,
    device const uint*   row_indices,
    threadgroup float    (*sZ)[32],
    threadgroup float    (*sV)[K_TILE],
    uint2 tg_pos,
    uint tid,
    uint simd_id
) {
    constexpr uint KT_GROUPS = K_TILE / 8u;
    uint m_base = tg_pos.y * 32u;
    uint k_base = tg_pos.x * K_TILE;
    if (m_base >= p.M || k_base >= p.K_pad) return;

    simdgroup_float8x8 acc[KT_GROUPS];
    for (uint kt = 0u; kt < KT_GROUPS; ++kt) {
        acc[kt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint r0 = tid >> 3u;           // 0..15
    uint r1 = r0 + 16u;            // 16..31
    uint b_loc = tid & 7u;         // 0..7 (8 bytes = 32 samples)
    uint g_r0 = m_base + r0;
    uint g_r1 = m_base + r1;
    uint src_r0 = (g_r0 < p.M) ? ((p.use_row_indices != 0u) ? row_indices[g_r0] : g_r0) : 0u;
    uint src_r1 = (g_r1 < p.M) ? ((p.use_row_indices != 0u) ? row_indices[g_r1] : g_r1) : 0u;
    float4 lut0 = (g_r0 < p.M) ? row_luts[g_r0] : float4(0.0f);
    float4 lut1 = (g_r1 < p.M) ? row_luts[g_r1] : float4(0.0f);

    uint bps = p.bytes_per_snp;

    for (uint b0 = 0u; b0 < bps; b0 += 8u) {
        uint gb = b0 + b_loc;

        // 1) Unpack 32 rows x 8 bytes (= 32 samples) directly into threadgroup sZ
        if (g_r0 < p.M && gb < bps) {
            uint byte_u8 = uint(packed[ulong(src_r0) * ulong(bps) + ulong(gb)]);
            sZ[r0][b_loc * 4u + 0u] = decode_2bit(byte_u8 & 3u, lut0);
            sZ[r0][b_loc * 4u + 1u] = decode_2bit((byte_u8 >> 2u) & 3u, lut0);
            sZ[r0][b_loc * 4u + 2u] = decode_2bit((byte_u8 >> 4u) & 3u, lut0);
            sZ[r0][b_loc * 4u + 3u] = decode_2bit((byte_u8 >> 6u) & 3u, lut0);
        } else {
            sZ[r0][b_loc * 4u + 0u] = 0.0f;
            sZ[r0][b_loc * 4u + 1u] = 0.0f;
            sZ[r0][b_loc * 4u + 2u] = 0.0f;
            sZ[r0][b_loc * 4u + 3u] = 0.0f;
        }
        if (g_r1 < p.M && gb < bps) {
            uint byte_u8 = uint(packed[ulong(src_r1) * ulong(bps) + ulong(gb)]);
            sZ[r1][b_loc * 4u + 0u] = decode_2bit(byte_u8 & 3u, lut1);
            sZ[r1][b_loc * 4u + 1u] = decode_2bit((byte_u8 >> 2u) & 3u, lut1);
            sZ[r1][b_loc * 4u + 2u] = decode_2bit((byte_u8 >> 4u) & 3u, lut1);
            sZ[r1][b_loc * 4u + 3u] = decode_2bit((byte_u8 >> 6u) & 3u, lut1);
        } else {
            sZ[r1][b_loc * 4u + 0u] = 0.0f;
            sZ[r1][b_loc * 4u + 1u] = 0.0f;
            sZ[r1][b_loc * 4u + 2u] = 0.0f;
            sZ[r1][b_loc * 4u + 3u] = 0.0f;
        }

        // 2) Coalesced load of V[s0..s0+32, k_base..k_base+K_TILE] into sV
        //    Note: V rows >= p.N are pre-zeroed so tail bits in last BED byte
        //    multiply by 0.0f automatically.
        uint s0 = b0 * 4u;
        constexpr uint TOTAL_V = 32u * K_TILE;
        for (uint idx = tid; idx < TOTAL_V; idx += 128u) {
            uint vr = idx / K_TILE;
            uint vc = idx % K_TILE;
            uint gs = s0 + vr;
            sV[vr][vc] = (gs < p.padded_n)
                ? v_rm[ulong(gs) * ulong(p.K_pad) + ulong(k_base + vc)]
                : 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3) Hardware 8x8 matrix multiply-accumulate
        uint sg_row = simd_id * 8u;
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_float8x8 a;
            simdgroup_load(a, &sZ[sg_row][ks], 32u, ulong2(0, 0), false);
            for (uint kt = 0u; kt < KT_GROUPS; ++kt) {
                simdgroup_float8x8 b;
                simdgroup_load(b, &sV[ks][kt * 8u], K_TILE, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(acc[kt], a, b, acc[kt]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store through sV (reused as staging buffer) for exact M & K boundary clamping
    uint sg_row = simd_id * 8u;
    for (uint kt = 0u; kt < KT_GROUPS; ++kt) {
        simdgroup_store(acc[kt], &sV[sg_row][kt * 8u], K_TILE, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint TOTAL_OUT = 32u * K_TILE;
    for (uint idx = tid; idx < TOTAL_OUT; idx += 128u) {
        uint tr = idx / K_TILE;
        uint tc = idx % K_TILE;
        uint gr = m_base + tr;
        uint gc = k_base + tc;
        if (gr < p.M && gc < p.K_out_stride) {
            t_out[ulong(gr) * ulong(p.K_out_stride) + ulong(gc)] =
                (gc < p.K) ? sV[tr][tc] : 0.0f;
        }
    }
}

kernel void bed2bit_gemm_fwd_sg8(
    device const uchar*  packed      [[buffer(0)]],
    device const float4* row_luts    [[buffer(1)]],
    device const float*  v_rm        [[buffer(2)]],
    device float*        t_out       [[buffer(3)]],
    constant BedGemmParams& p        [[buffer(4)]],
    device const uint*   row_indices [[buffer(5)]],
    uint2 tg_pos                     [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sZ[32][32];
    threadgroup float sV[32][8];
    bed2bit_gemm_fwd_sg_impl<8u>(packed, row_luts, v_rm, t_out, p, row_indices, sZ, sV, tg_pos, tid, simd_id);
}

kernel void bed2bit_gemm_fwd_sg16(
    device const uchar*  packed      [[buffer(0)]],
    device const float4* row_luts    [[buffer(1)]],
    device const float*  v_rm        [[buffer(2)]],
    device float*        t_out       [[buffer(3)]],
    constant BedGemmParams& p        [[buffer(4)]],
    device const uint*   row_indices [[buffer(5)]],
    uint2 tg_pos                     [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sZ[32][32];
    threadgroup float sV[32][16];
    bed2bit_gemm_fwd_sg_impl<16u>(packed, row_luts, v_rm, t_out, p, row_indices, sZ, sV, tg_pos, tid, simd_id);
}

kernel void bed2bit_gemm_fwd_sg32(
    device const uchar*  packed      [[buffer(0)]],
    device const float4* row_luts    [[buffer(1)]],
    device const float*  v_rm        [[buffer(2)]],
    device float*        t_out       [[buffer(3)]],
    constant BedGemmParams& p        [[buffer(4)]],
    device const uint*   row_indices [[buffer(5)]],
    uint2 tg_pos                     [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sZ[32][32];
    threadgroup float sV[32][32];
    bed2bit_gemm_fwd_sg_impl<32u>(packed, row_luts, v_rm, t_out, p, row_indices, sZ, sV, tg_pos, tid, simd_id);
}

// =============================================================================
// 4. Hardware simdgroup_matrix Backward: Y_partials[strip, N, K_pad] = Z^T @ T
// =============================================================================
template <uint K_TILE>
inline void bed2bit_zt_sg_strip_impl(
    device const uchar*  packed,
    device const float4* row_luts,
    device const float*  t_in,
    device float*        partials,
    constant BedGemmParams& p,
    device const uint*   row_indices,
    threadgroup float    (*sZ)[32],
    threadgroup float    (*sT)[K_TILE],
    uint3 tg_pos,
    uint tid,
    uint simd_id
) {
    constexpr uint KT_GROUPS = K_TILE / 8u;
    uint b0 = tg_pos.x * 8u;
    uint strip = tg_pos.y;
    uint k_base = tg_pos.z * K_TILE;
    if (b0 >= p.bytes_per_snp || strip >= p.n_strips || k_base >= p.K_pad) return;

    uint r_start = strip * p.strip_rows;
    uint r_end = min(p.M, r_start + p.strip_rows);
    uint bps = p.bytes_per_snp;

    simdgroup_float8x8 acc[KT_GROUPS];
    for (uint kt = 0u; kt < KT_GROUPS; ++kt) {
        acc[kt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint r0 = tid >> 3u;
    uint r1 = r0 + 16u;
    uint b_loc = tid & 7u;
    uint gb = b0 + b_loc;

    for (uint rm = r_start; rm < r_end; rm += 32u) {
        uint g_r0 = rm + r0;
        uint g_r1 = rm + r1;

        if (g_r0 < r_end && gb < bps) {
            uint src_r0 = (p.use_row_indices != 0u) ? row_indices[g_r0] : g_r0;
            float4 lut0 = row_luts[g_r0];
            uint byte_u8 = uint(packed[ulong(src_r0) * ulong(bps) + ulong(gb)]);
            sZ[r0][b_loc * 4u + 0u] = decode_2bit(byte_u8 & 3u, lut0);
            sZ[r0][b_loc * 4u + 1u] = decode_2bit((byte_u8 >> 2u) & 3u, lut0);
            sZ[r0][b_loc * 4u + 2u] = decode_2bit((byte_u8 >> 4u) & 3u, lut0);
            sZ[r0][b_loc * 4u + 3u] = decode_2bit((byte_u8 >> 6u) & 3u, lut0);
        } else {
            sZ[r0][b_loc * 4u + 0u] = 0.0f;
            sZ[r0][b_loc * 4u + 1u] = 0.0f;
            sZ[r0][b_loc * 4u + 2u] = 0.0f;
            sZ[r0][b_loc * 4u + 3u] = 0.0f;
        }
        if (g_r1 < r_end && gb < bps) {
            uint src_r1 = (p.use_row_indices != 0u) ? row_indices[g_r1] : g_r1;
            float4 lut1 = row_luts[g_r1];
            uint byte_u8 = uint(packed[ulong(src_r1) * ulong(bps) + ulong(gb)]);
            sZ[r1][b_loc * 4u + 0u] = decode_2bit(byte_u8 & 3u, lut1);
            sZ[r1][b_loc * 4u + 1u] = decode_2bit((byte_u8 >> 2u) & 3u, lut1);
            sZ[r1][b_loc * 4u + 2u] = decode_2bit((byte_u8 >> 4u) & 3u, lut1);
            sZ[r1][b_loc * 4u + 3u] = decode_2bit((byte_u8 >> 6u) & 3u, lut1);
        } else {
            sZ[r1][b_loc * 4u + 0u] = 0.0f;
            sZ[r1][b_loc * 4u + 1u] = 0.0f;
            sZ[r1][b_loc * 4u + 2u] = 0.0f;
            sZ[r1][b_loc * 4u + 3u] = 0.0f;
        }

        constexpr uint TOTAL_T = 32u * K_TILE;
        for (uint idx = tid; idx < TOTAL_T; idx += 128u) {
            uint tr = idx / K_TILE;
            uint tc = idx % K_TILE;
            uint gr = rm + tr;
            sT[tr][tc] = (gr < r_end)
                ? t_in[ulong(gr) * ulong(p.K_pad) + ulong(k_base + tc)]
                : 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_sample = simd_id * 8u;
        for (uint rs = 0u; rs < 32u; rs += 8u) {
            simdgroup_float8x8 a_t;
            simdgroup_load(a_t, &sZ[rs][sg_sample], 32u, ulong2(0, 0), true);
            for (uint kt = 0u; kt < KT_GROUPS; ++kt) {
                simdgroup_float8x8 b;
                simdgroup_load(b, &sT[rs][kt * 8u], K_TILE, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(acc[kt], a_t, b, acc[kt]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint sg_sample = simd_id * 8u;
    for (uint kt = 0u; kt < KT_GROUPS; ++kt) {
        simdgroup_store(acc[kt], &sT[sg_sample][kt * 8u], K_TILE, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint s_base = b0 * 4u;
    ulong strip_off = ulong(strip) * ulong(p.padded_n) * ulong(p.K_pad);
    constexpr uint TOTAL_OUT = 32u * K_TILE;
    for (uint idx = tid; idx < TOTAL_OUT; idx += 128u) {
        uint sr = idx / K_TILE;
        uint sc = idx % K_TILE;
        uint gs = s_base + sr;
        if (gs < p.padded_n) {
            partials[strip_off + ulong(gs) * ulong(p.K_pad) + ulong(k_base + sc)] = sT[sr][sc];
        }
    }
}

kernel void bed2bit_zt_sg8_strip(
    device const uchar*  packed      [[buffer(0)]],
    device const float4* row_luts    [[buffer(1)]],
    device const float*  t_in        [[buffer(2)]],
    device float*        partials    [[buffer(3)]],
    constant BedGemmParams& p        [[buffer(4)]],
    device const uint*   row_indices [[buffer(5)]],
    uint3 tg_pos                     [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sZ[32][32];
    threadgroup float sT[32][8];
    bed2bit_zt_sg_strip_impl<8u>(packed, row_luts, t_in, partials, p, row_indices, sZ, sT, tg_pos, tid, simd_id);
}

kernel void bed2bit_zt_sg16_strip(
    device const uchar*  packed      [[buffer(0)]],
    device const float4* row_luts    [[buffer(1)]],
    device const float*  t_in        [[buffer(2)]],
    device float*        partials    [[buffer(3)]],
    constant BedGemmParams& p        [[buffer(4)]],
    device const uint*   row_indices [[buffer(5)]],
    uint3 tg_pos                     [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sZ[32][32];
    threadgroup float sT[32][16];
    bed2bit_zt_sg_strip_impl<16u>(packed, row_luts, t_in, partials, p, row_indices, sZ, sT, tg_pos, tid, simd_id);
}

kernel void bed2bit_zt_sg32_strip(
    device const uchar*  packed      [[buffer(0)]],
    device const float4* row_luts    [[buffer(1)]],
    device const float*  t_in        [[buffer(2)]],
    device float*        partials    [[buffer(3)]],
    constant BedGemmParams& p        [[buffer(4)]],
    device const uint*   row_indices [[buffer(5)]],
    uint3 tg_pos                     [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sZ[32][32];
    threadgroup float sT[32][32];
    bed2bit_zt_sg_strip_impl<32u>(packed, row_luts, t_in, partials, p, row_indices, sZ, sT, tg_pos, tid, simd_id);
}

// =============================================================================
// 5. Row-major strip reduction: partials[n_strips, padded_n, K_pad] -> y_out[padded_n, K_pad]
// =============================================================================
kernel void bed2bit_reduce_rm(
    device const float* partials     [[buffer(0)]],
    device float*       y_out        [[buffer(1)]],
    constant BedGemmParams& p        [[buffer(2)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    uint k = gid.x;
    uint s = gid.y;
    if (k >= p.K_pad || s >= p.padded_n) return;

    float sum = 0.0f;
    ulong stride = ulong(p.padded_n) * ulong(p.K_pad);
    ulong offset = ulong(s) * ulong(p.K_pad) + ulong(k);
    for (uint st = 0u; st < p.n_strips; ++st) {
        sum += partials[ulong(st) * stride + offset];
    }
    y_out[offset] = sum;
}

// =============================================================================
// 5b. Exact-K (K = 2..8) Register-Fused Forward / Adjoint / Reduce
//     Zero threadgroup sZ materialization, zero threadgroup_barrier in hot loop,
//     column-major Q_cm (float4) + 4-byte aligned uint loads with simd_shuffle.
// =============================================================================
struct ExactKFwdTileParams {
    uint b_start;
    uint b_end;
    uint acc_flag;
    uint u32_aligned;
};

template <uint K_VAL>
inline void bed2bit_transpose_rm_to_cm_impl(
    device const float* v_rm,
    device float*       q_cm,
    constant BedGemmParams& p,
    uint s
) {
    if (s >= p.padded_n) return;
    ulong src_base = ulong(s) * ulong(p.K_pad);
    ulong pn = ulong(p.padded_n);
    for (uint c = 0u; c < K_VAL; ++c) {
        q_cm[ulong(c) * pn + ulong(s)] = v_rm[src_base + ulong(c)];
    }
}

template <uint K_VAL>
inline void bed2bit_gemm_fwd_exact_preloadq_impl(
    device const uchar*        packed,
    device const float4*       row_luts,
    device const float4*       q_cm4,
    device float*              t_out,
    constant BedGemmParams&    p,
    device const uint*         row_indices,
    constant ExactKFwdTileParams& tp,
    threadgroup float4         (*s_lut)[4],
    threadgroup ulong          (*s_row_off)[4],
    uint tg_id,
    uint simd_id,
    uint lane
) {
    uint row_base = (tg_id * 4u + simd_id) * 4u;
    if (row_base >= p.M) return;

    uint bps = p.bytes_per_snp;
    ulong bps64 = ulong(bps);
    if (lane < 4u) {
        uint gr = min(row_base + lane, p.M - 1u);
        uint src_row = (p.use_row_indices != 0u) ? row_indices[gr] : gr;
        s_row_off[simd_id][lane] = ulong(src_row) * bps64;
        s_lut[simd_id][lane] = row_luts[gr];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float acc[4][K_VAL];
    for (uint r = 0u; r < 4u; ++r) {
        for (uint c = 0u; c < K_VAL; ++c) {
            acc[r][c] = 0.0f;
        }
    }

    uint b_cur = tp.b_start;
    if (tp.u32_aligned != 0u) {
        device const uint* packed_u32 = (device const uint*)packed;
        uint b_vec_end = tp.b_start + (((tp.b_end - tp.b_start) >> 7u) << 7u);
        uint lane_word = lane >> 2u;
        uint lane_shift = (lane & 3u) << 3u;
        for (; b_cur < b_vec_end; b_cur += 128u) {
            uint w_idx = (b_cur >> 2u) + lane;
            uint w[4];
            for (uint r = 0u; r < 4u; ++r) {
                w[r] = packed_u32[(s_row_off[simd_id][r] >> 2u) + ulong(w_idx)];
            }
            for (uint j = 0u; j < 4u; ++j) {
                uint b = b_cur + (j << 5u) + lane;
                ushort src_lane = ushort((j << 3u) | lane_word);
                float4 q[K_VAL];
                for (uint c = 0u; c < K_VAL; ++c) {
                    q[c] = q_cm4[ulong(c) * bps64 + ulong(b)];
                }
                for (uint r = 0u; r < 4u; ++r) {
                    uint word = simd_shuffle(w[r], src_lane);
                    uint byte_u8 = (word >> lane_shift) & 0xffu;
                    float4 lut = s_lut[simd_id][r];
                    float z0 = decode_2bit(byte_u8 & 3u, lut);
                    float z1 = decode_2bit((byte_u8 >> 2u) & 3u, lut);
                    float z2 = decode_2bit((byte_u8 >> 4u) & 3u, lut);
                    float z3 = decode_2bit((byte_u8 >> 6u) & 3u, lut);
                    for (uint c = 0u; c < K_VAL; ++c) {
                        float a = acc[r][c];
                        a = fma(z0, q[c].x, a);
                        a = fma(z1, q[c].y, a);
                        a = fma(z2, q[c].z, a);
                        a = fma(z3, q[c].w, a);
                        acc[r][c] = a;
                    }
                }
            }
        }
    }

    for (uint b = b_cur + lane; b < tp.b_end; b += 32u) {
        float4 q[K_VAL];
        for (uint c = 0u; c < K_VAL; ++c) {
            q[c] = q_cm4[ulong(c) * bps64 + ulong(b)];
        }
        for (uint r = 0u; r < 4u; ++r) {
            uint byte_u8 = uint(packed[s_row_off[simd_id][r] + ulong(b)]);
            float4 lut = s_lut[simd_id][r];
            float z0 = decode_2bit(byte_u8 & 3u, lut);
            float z1 = decode_2bit((byte_u8 >> 2u) & 3u, lut);
            float z2 = decode_2bit((byte_u8 >> 4u) & 3u, lut);
            float z3 = decode_2bit((byte_u8 >> 6u) & 3u, lut);
            for (uint c = 0u; c < K_VAL; ++c) {
                float a = acc[r][c];
                a = fma(z0, q[c].x, a);
                a = fma(z1, q[c].y, a);
                a = fma(z2, q[c].z, a);
                a = fma(z3, q[c].w, a);
                acc[r][c] = a;
            }
        }
    }

    for (uint r = 0u; r < 4u; ++r) {
        if (row_base + r >= p.M) break;
        for (uint c = 0u; c < K_VAL; ++c) {
            float v = simd_sum(acc[r][c]);
            if (lane == 0u) {
                ulong out_idx = ulong(row_base + r) * ulong(p.K_out_stride) + ulong(c);
                if (tp.acc_flag != 0u) {
                    t_out[out_idx] += v;
                } else {
                    t_out[out_idx] = v;
                }
            }
        }
    }
}

// Low-register 2-row-per-simdgroup Forward (K=5..8): keeps live state at
// ~28-36 32-bit regs (2*K accumulators + 2 float4 decoded rows + 1 float4 q),
// avoiding Apple AGX thread-local stack spilling.
template <uint K_VAL>
inline void bed2bit_gemm_fwd_exact_r2_impl(
    device const uchar*        packed,
    device const float4*       row_luts,
    device const float4*       q_cm4,
    device float*              t_out,
    constant BedGemmParams&    p,
    device const uint*         row_indices,
    constant ExactKFwdTileParams& tp,
    threadgroup float4         (*s_lut)[4],
    threadgroup ulong          (*s_row_off)[4],
    uint tg_id,
    uint simd_id,
    uint lane
) {
    uint row_base = (tg_id * 4u + simd_id) * 2u;
    if (row_base >= p.M) return;

    uint bps = p.bytes_per_snp;
    ulong bps64 = ulong(bps);
    if (lane < 2u) {
        uint gr = min(row_base + lane, p.M - 1u);
        uint src_row = (p.use_row_indices != 0u) ? row_indices[gr] : gr;
        s_row_off[simd_id][lane] = ulong(src_row) * bps64;
        s_lut[simd_id][lane] = row_luts[gr];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float acc0[K_VAL];
    float acc1[K_VAL];
    for (uint c = 0u; c < K_VAL; ++c) {
        acc0[c] = 0.0f;
        acc1[c] = 0.0f;
    }

    uint b_cur = tp.b_start;
    if (tp.u32_aligned != 0u) {
        device const uint* packed_u32 = (device const uint*)packed;
        uint b_vec_end = tp.b_start + (((tp.b_end - tp.b_start) >> 7u) << 7u);
        uint lane_word = lane >> 2u;
        uint lane_shift = (lane & 3u) << 3u;
        for (; b_cur < b_vec_end; b_cur += 128u) {
            uint w_idx = (b_cur >> 2u) + lane;
            uint w0 = packed_u32[(s_row_off[simd_id][0] >> 2u) + ulong(w_idx)];
            uint w1 = packed_u32[(s_row_off[simd_id][1] >> 2u) + ulong(w_idx)];
            for (uint j = 0u; j < 4u; ++j) {
                uint b = b_cur + (j << 5u) + lane;
                ushort src_lane = ushort((j << 3u) | lane_word);
                uint byte0 = (simd_shuffle(w0, src_lane) >> lane_shift) & 0xffu;
                uint byte1 = (simd_shuffle(w1, src_lane) >> lane_shift) & 0xffu;
                float4 lut0 = s_lut[simd_id][0];
                float4 lut1 = s_lut[simd_id][1];
                float4 z0 = float4(
                    decode_2bit(byte0 & 3u, lut0),
                    decode_2bit((byte0 >> 2u) & 3u, lut0),
                    decode_2bit((byte0 >> 4u) & 3u, lut0),
                    decode_2bit((byte0 >> 6u) & 3u, lut0)
                );
                float4 z1 = float4(
                    decode_2bit(byte1 & 3u, lut1),
                    decode_2bit((byte1 >> 2u) & 3u, lut1),
                    decode_2bit((byte1 >> 4u) & 3u, lut1),
                    decode_2bit((byte1 >> 6u) & 3u, lut1)
                );
                for (uint c = 0u; c < K_VAL; ++c) {
                    float4 q4 = q_cm4[ulong(c) * bps64 + ulong(b)];
                    float a0 = acc0[c];
                    a0 = fma(z0.x, q4.x, a0);
                    a0 = fma(z0.y, q4.y, a0);
                    a0 = fma(z0.z, q4.z, a0);
                    a0 = fma(z0.w, q4.w, a0);
                    acc0[c] = a0;

                    float a1 = acc1[c];
                    a1 = fma(z1.x, q4.x, a1);
                    a1 = fma(z1.y, q4.y, a1);
                    a1 = fma(z1.z, q4.z, a1);
                    a1 = fma(z1.w, q4.w, a1);
                    acc1[c] = a1;
                }
            }
        }
    }

    for (uint b = b_cur + lane; b < tp.b_end; b += 32u) {
        uint byte0 = uint(packed[s_row_off[simd_id][0] + ulong(b)]);
        uint byte1 = uint(packed[s_row_off[simd_id][1] + ulong(b)]);
        float4 lut0 = s_lut[simd_id][0];
        float4 lut1 = s_lut[simd_id][1];
        float4 z0 = float4(
            decode_2bit(byte0 & 3u, lut0),
            decode_2bit((byte0 >> 2u) & 3u, lut0),
            decode_2bit((byte0 >> 4u) & 3u, lut0),
            decode_2bit((byte0 >> 6u) & 3u, lut0)
        );
        float4 z1 = float4(
            decode_2bit(byte1 & 3u, lut1),
            decode_2bit((byte1 >> 2u) & 3u, lut1),
            decode_2bit((byte1 >> 4u) & 3u, lut1),
            decode_2bit((byte1 >> 6u) & 3u, lut1)
        );
        for (uint c = 0u; c < K_VAL; ++c) {
            float4 q4 = q_cm4[ulong(c) * bps64 + ulong(b)];
            float a0 = acc0[c];
            a0 = fma(z0.x, q4.x, a0);
            a0 = fma(z0.y, q4.y, a0);
            a0 = fma(z0.z, q4.z, a0);
            a0 = fma(z0.w, q4.w, a0);
            acc0[c] = a0;

            float a1 = acc1[c];
            a1 = fma(z1.x, q4.x, a1);
            a1 = fma(z1.y, q4.y, a1);
            a1 = fma(z1.z, q4.z, a1);
            a1 = fma(z1.w, q4.w, a1);
            acc1[c] = a1;
        }
    }

    for (uint c = 0u; c < K_VAL; ++c) {
        float v0 = simd_sum(acc0[c]);
        if (lane == 0u) {
            ulong out_idx = ulong(row_base) * ulong(p.K_out_stride) + ulong(c);
            if (tp.acc_flag != 0u) {
                t_out[out_idx] += v0;
            } else {
                t_out[out_idx] = v0;
            }
        }
    }
    if (row_base + 1u < p.M) {
        for (uint c = 0u; c < K_VAL; ++c) {
            float v1 = simd_sum(acc1[c]);
            if (lane == 0u) {
                ulong out_idx = ulong(row_base + 1u) * ulong(p.K_out_stride) + ulong(c);
                if (tp.acc_flag != 0u) {
                    t_out[out_idx] += v1;
                } else {
                    t_out[out_idx] = v1;
                }
            }
        }
    }
}

template <uint K_VAL>
inline void bed2bit_zt_exact_k_strip_contig_impl(
    device const uchar*     packed,
    device const float4*    row_luts,
    device const float*     t_in,
    device float4*          partials_cm4,
    constant BedGemmParams& p,
    uint2 gid
) {
    uint b = gid.x;
    uint strip = gid.y;
    if (b >= p.bytes_per_snp || strip >= p.n_strips) return;

    uint r_start = strip * p.strip_rows;
    uint r_end = min(p.M, r_start + p.strip_rows);
    uint bps = p.bytes_per_snp;
    uint k_stride = p.K_pad;

    float acc0[K_VAL];
    float acc1[K_VAL];
    float acc2[K_VAL];
    float acc3[K_VAL];
    for (uint c = 0u; c < K_VAL; ++c) {
        acc0[c] = 0.0f;
        acc1[c] = 0.0f;
        acc2[c] = 0.0f;
        acc3[c] = 0.0f;
    }

    ulong bps64 = ulong(bps);
    ulong k_stride64 = ulong(k_stride);
    ulong p_off = ulong(r_start) * bps64 + ulong(b);
    ulong t_off = ulong(r_start) * k_stride64;

    for (uint r = r_start; r < r_end; ++r) {
        float4 lut = row_luts[r];
        uint byte_u8 = uint(packed[p_off]);
        float z0 = decode_2bit(byte_u8 & 3u, lut);
        float z1 = decode_2bit((byte_u8 >> 2u) & 3u, lut);
        float z2 = decode_2bit((byte_u8 >> 4u) & 3u, lut);
        float z3 = decode_2bit((byte_u8 >> 6u) & 3u, lut);

        device const float* t_row = t_in + t_off;
        for (uint c = 0u; c < K_VAL; ++c) {
            float tc = t_row[c];
            acc0[c] = fma(z0, tc, acc0[c]);
            acc1[c] = fma(z1, tc, acc1[c]);
            acc2[c] = fma(z2, tc, acc2[c]);
            acc3[c] = fma(z3, tc, acc3[c]);
        }

        p_off += bps64;
        t_off += k_stride64;
    }

    ulong strip_base = ulong(strip) * ulong(K_VAL);
    for (uint c = 0u; c < K_VAL; ++c) {
        partials_cm4[(strip_base + ulong(c)) * bps64 + ulong(b)] =
            float4(acc0[c], acc1[c], acc2[c], acc3[c]);
    }
}

template <uint K_VAL>
inline void bed2bit_zt_exact_k_strip_indexed_impl(
    device const uchar*     packed,
    device const float4*    row_luts,
    device const float*     t_in,
    device float4*          partials_cm4,
    constant BedGemmParams& p,
    device const uint*      row_indices,
    uint2 gid
) {
    uint b = gid.x;
    uint strip = gid.y;
    if (b >= p.bytes_per_snp || strip >= p.n_strips) return;

    uint r_start = strip * p.strip_rows;
    uint r_end = min(p.M, r_start + p.strip_rows);
    uint bps = p.bytes_per_snp;
    uint k_stride = p.K_pad;

    float acc0[K_VAL];
    float acc1[K_VAL];
    float acc2[K_VAL];
    float acc3[K_VAL];
    for (uint c = 0u; c < K_VAL; ++c) {
        acc0[c] = 0.0f;
        acc1[c] = 0.0f;
        acc2[c] = 0.0f;
        acc3[c] = 0.0f;
    }

    ulong bps64 = ulong(bps);
    ulong k_stride64 = ulong(k_stride);
    ulong t_off = ulong(r_start) * k_stride64;

    for (uint r = r_start; r < r_end; ++r) {
        uint src_r = row_indices[r];
        float4 lut = row_luts[r];
        uint byte_u8 = uint(packed[ulong(src_r) * bps64 + ulong(b)]);
        float z0 = decode_2bit(byte_u8 & 3u, lut);
        float z1 = decode_2bit((byte_u8 >> 2u) & 3u, lut);
        float z2 = decode_2bit((byte_u8 >> 4u) & 3u, lut);
        float z3 = decode_2bit((byte_u8 >> 6u) & 3u, lut);

        device const float* t_row = t_in + t_off;
        for (uint c = 0u; c < K_VAL; ++c) {
            float tc = t_row[c];
            acc0[c] = fma(z0, tc, acc0[c]);
            acc1[c] = fma(z1, tc, acc1[c]);
            acc2[c] = fma(z2, tc, acc2[c]);
            acc3[c] = fma(z3, tc, acc3[c]);
        }

        t_off += k_stride64;
    }

    ulong strip_base = ulong(strip) * ulong(K_VAL);
    for (uint c = 0u; c < K_VAL; ++c) {
        partials_cm4[(strip_base + ulong(c)) * bps64 + ulong(b)] =
            float4(acc0[c], acc1[c], acc2[c], acc3[c]);
    }
}

template <uint K_VAL>
inline void bed2bit_reduce_cm_impl(
    device const float4*    partials_cm4,
    device float*           y_out,
    constant BedGemmParams& p,
    uint b
) {
    if (b >= p.bytes_per_snp) return;
    ulong bps64 = ulong(p.bytes_per_snp);
    ulong k_pad64 = ulong(p.K_pad);
    ulong s_base = ulong(b) * 4ul;

    for (uint c = 0u; c < K_VAL; ++c) {
        float4 sum = float4(0.0f);
        for (uint st = 0u; st < p.n_strips; ++st) {
            sum += partials_cm4[(ulong(st) * ulong(K_VAL) + ulong(c)) * bps64 + ulong(b)];
        }
        y_out[(s_base + 0ul) * k_pad64 + ulong(c)] = sum.x;
        y_out[(s_base + 1ul) * k_pad64 + ulong(c)] = sum.y;
        y_out[(s_base + 2ul) * k_pad64 + ulong(c)] = sum.z;
        y_out[(s_base + 3ul) * k_pad64 + ulong(c)] = sum.w;
    }
    for (uint c = K_VAL; c < p.K_pad; ++c) {
        y_out[(s_base + 0ul) * k_pad64 + ulong(c)] = 0.0f;
        y_out[(s_base + 1ul) * k_pad64 + ulong(c)] = 0.0f;
        y_out[(s_base + 2ul) * k_pad64 + ulong(c)] = 0.0f;
        y_out[(s_base + 3ul) * k_pad64 + ulong(c)] = 0.0f;
    }
}

#define DEFINE_EXACT_K_FWD_KERNELS(K_VAL, FWD_IMPL)                                         \
kernel void bed2bit_transpose_rm_to_cm_k##K_VAL(                                            \
    device const float* v_rm [[buffer(0)]],                                                 \
    device float*       q_cm [[buffer(1)]],                                                 \
    constant BedGemmParams& p [[buffer(2)]],                                                \
    uint s [[thread_position_in_grid]]                                                      \
) {                                                                                         \
    bed2bit_transpose_rm_to_cm_impl<K_VAL##u>(v_rm, q_cm, p, s);                            \
}                                                                                           \
kernel void bed2bit_gemm_fwd_exact_k##K_VAL(                                                \
    device const uchar*        packed      [[buffer(0)]],                                   \
    device const float4*       row_luts    [[buffer(1)]],                                   \
    device const float4*       q_cm4       [[buffer(2)]],                                   \
    device float*              t_out       [[buffer(3)]],                                   \
    constant BedGemmParams&    p           [[buffer(4)]],                                   \
    device const uint*         row_indices [[buffer(5)]],                                   \
    constant ExactKFwdTileParams& tp       [[buffer(6)]],                                   \
    uint tg_id                             [[threadgroup_position_in_grid]],                \
    uint simd_id                           [[simdgroup_index_in_threadgroup]],              \
    uint lane                              [[thread_index_in_simdgroup]]                    \
) {                                                                                         \
    threadgroup float4 s_lut[4][4];                                                         \
    threadgroup ulong s_row_off[4][4];                                                      \
    FWD_IMPL<K_VAL##u>(packed, row_luts, q_cm4, t_out, p, row_indices, tp,                  \
                       s_lut, s_row_off, tg_id, simd_id, lane);                             \
}

#define DEFINE_EXACT_K_ADJ_KERNELS(K_VAL)                                                   \
kernel void bed2bit_zt_exact_k##K_VAL##_contig(                                             \
    device const uchar*     packed       [[buffer(0)]],                                     \
    device const float4*    row_luts     [[buffer(1)]],                                     \
    device const float*     t_in         [[buffer(2)]],                                     \
    device float4*          partials_cm4 [[buffer(3)]],                                     \
    constant BedGemmParams& p            [[buffer(4)]],                                     \
    uint2 gid                            [[thread_position_in_grid]]                        \
) {                                                                                         \
    bed2bit_zt_exact_k_strip_contig_impl<K_VAL##u>(packed, row_luts, t_in, partials_cm4, p, gid); \
}                                                                                           \
kernel void bed2bit_zt_exact_k##K_VAL##_indexed(                                            \
    device const uchar*     packed       [[buffer(0)]],                                     \
    device const float4*    row_luts     [[buffer(1)]],                                     \
    device const float*     t_in         [[buffer(2)]],                                     \
    device float4*          partials_cm4 [[buffer(3)]],                                     \
    constant BedGemmParams& p            [[buffer(4)]],                                     \
    device const uint*      row_indices  [[buffer(5)]],                                     \
    uint2 gid                            [[thread_position_in_grid]]                        \
) {                                                                                         \
    bed2bit_zt_exact_k_strip_indexed_impl<K_VAL##u>(packed, row_luts, t_in, partials_cm4, p, row_indices, gid); \
}                                                                                           \
kernel void bed2bit_reduce_cm_k##K_VAL(                                                     \
    device const float4*    partials_cm4 [[buffer(0)]],                                     \
    device float*           y_out        [[buffer(1)]],                                     \
    constant BedGemmParams& p            [[buffer(2)]],                                     \
    uint b                               [[thread_position_in_grid]]                        \
) {                                                                                         \
    bed2bit_reduce_cm_impl<K_VAL##u>(partials_cm4, y_out, p, b);                            \
}

DEFINE_EXACT_K_FWD_KERNELS(2, bed2bit_gemm_fwd_exact_preloadq_impl)
DEFINE_EXACT_K_FWD_KERNELS(3, bed2bit_gemm_fwd_exact_preloadq_impl)
DEFINE_EXACT_K_FWD_KERNELS(4, bed2bit_gemm_fwd_exact_preloadq_impl)
DEFINE_EXACT_K_FWD_KERNELS(5, bed2bit_gemm_fwd_exact_r2_impl)

DEFINE_EXACT_K_ADJ_KERNELS(2)
DEFINE_EXACT_K_ADJ_KERNELS(3)
DEFINE_EXACT_K_ADJ_KERNELS(4)
DEFINE_EXACT_K_ADJ_KERNELS(5)
DEFINE_EXACT_K_ADJ_KERNELS(6)
DEFINE_EXACT_K_ADJ_KERNELS(7)
DEFINE_EXACT_K_ADJ_KERNELS(8)

#undef DEFINE_EXACT_K_FWD_KERNELS
#undef DEFINE_EXACT_K_ADJ_KERNELS

// =============================================================================
// 6. FvLMM Fused Row Sum-of-Squares:
//    Computes d_partials[m, tile_k] = sum_{c in tile_k} (Z[m, :] @ M[:, c])^2
//    directly in threadgroup SRAM without materializing the (M, N) rotated matrix.
//    `p.K_out_stride` carries `n_k_tiles = K_pad / K_TILE`.
// =============================================================================
template <uint K_TILE>
inline void bed2bit_fvlmm_row_sumsq_sg_impl(
    device const uchar*  packed,
    device const float4* row_luts,
    device const float*  v_rm,
    device float*        d_partials,
    constant BedGemmParams& p,
    device const uint*   row_indices,
    threadgroup float    (*sZ)[32],
    threadgroup float    (*sV)[K_TILE],
    uint2 tg_pos,
    uint tid,
    uint simd_id
) {
    constexpr uint KT_GROUPS = K_TILE / 8u;
    uint m_base = tg_pos.y * 32u;
    uint k_base = tg_pos.x * K_TILE;
    if (m_base >= p.M || k_base >= p.K_pad) return;

    simdgroup_float8x8 acc[KT_GROUPS];
    for (uint kt = 0u; kt < KT_GROUPS; ++kt) {
        acc[kt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint r0 = tid >> 3u;
    uint r1 = r0 + 16u;
    uint b_loc = tid & 7u;
    uint g_r0 = m_base + r0;
    uint g_r1 = m_base + r1;
    uint src_r0 = (g_r0 < p.M) ? ((p.use_row_indices != 0u) ? row_indices[g_r0] : g_r0) : 0u;
    uint src_r1 = (g_r1 < p.M) ? ((p.use_row_indices != 0u) ? row_indices[g_r1] : g_r1) : 0u;
    float4 lut0 = (g_r0 < p.M) ? row_luts[g_r0] : float4(0.0f);
    float4 lut1 = (g_r1 < p.M) ? row_luts[g_r1] : float4(0.0f);

    uint bps = p.bytes_per_snp;

    for (uint b0 = 0u; b0 < bps; b0 += 8u) {
        uint gb = b0 + b_loc;
        if (g_r0 < p.M && gb < bps) {
            uint byte_u8 = uint(packed[ulong(src_r0) * ulong(bps) + ulong(gb)]);
            sZ[r0][b_loc * 4u + 0u] = decode_2bit(byte_u8 & 3u, lut0);
            sZ[r0][b_loc * 4u + 1u] = decode_2bit((byte_u8 >> 2u) & 3u, lut0);
            sZ[r0][b_loc * 4u + 2u] = decode_2bit((byte_u8 >> 4u) & 3u, lut0);
            sZ[r0][b_loc * 4u + 3u] = decode_2bit((byte_u8 >> 6u) & 3u, lut0);
        } else {
            sZ[r0][b_loc * 4u + 0u] = 0.0f;
            sZ[r0][b_loc * 4u + 1u] = 0.0f;
            sZ[r0][b_loc * 4u + 2u] = 0.0f;
            sZ[r0][b_loc * 4u + 3u] = 0.0f;
        }
        if (g_r1 < p.M && gb < bps) {
            uint byte_u8 = uint(packed[ulong(src_r1) * ulong(bps) + ulong(gb)]);
            sZ[r1][b_loc * 4u + 0u] = decode_2bit(byte_u8 & 3u, lut1);
            sZ[r1][b_loc * 4u + 1u] = decode_2bit((byte_u8 >> 2u) & 3u, lut1);
            sZ[r1][b_loc * 4u + 2u] = decode_2bit((byte_u8 >> 4u) & 3u, lut1);
            sZ[r1][b_loc * 4u + 3u] = decode_2bit((byte_u8 >> 6u) & 3u, lut1);
        } else {
            sZ[r1][b_loc * 4u + 0u] = 0.0f;
            sZ[r1][b_loc * 4u + 1u] = 0.0f;
            sZ[r1][b_loc * 4u + 2u] = 0.0f;
            sZ[r1][b_loc * 4u + 3u] = 0.0f;
        }

        uint s0 = b0 * 4u;
        constexpr uint TOTAL_V = 32u * K_TILE;
        for (uint idx = tid; idx < TOTAL_V; idx += 128u) {
            uint vr = idx / K_TILE;
            uint vc = idx % K_TILE;
            uint gs = s0 + vr;
            sV[vr][vc] = (gs < p.padded_n)
                ? v_rm[ulong(gs) * ulong(p.K_pad) + ulong(k_base + vc)]
                : 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_row = simd_id * 8u;
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_float8x8 a;
            simdgroup_load(a, &sZ[sg_row][ks], 32u, ulong2(0, 0), false);
            for (uint kt = 0u; kt < KT_GROUPS; ++kt) {
                simdgroup_float8x8 b;
                simdgroup_load(b, &sV[ks][kt * 8u], K_TILE, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(acc[kt], a, b, acc[kt]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint sg_row = simd_id * 8u;
    for (uint kt = 0u; kt < KT_GROUPS; ++kt) {
        simdgroup_store(acc[kt], &sV[sg_row][kt * 8u], K_TILE, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // One thread per row reduces the K_TILE columns in SRAM and writes a single partial float.
    if (tid < 32u) {
        uint gr = m_base + tid;
        if (gr < p.M) {
            float sum_sq = 0.0f;
            uint k_lim = (k_base < p.K) ? min(K_TILE, p.K - k_base) : 0u;
            for (uint tc = 0u; tc < k_lim; ++tc) {
                float v = sV[tid][tc];
                sum_sq = fma(v, v, sum_sq);
            }
            d_partials[ulong(gr) * ulong(p.K_out_stride) + ulong(tg_pos.x)] = sum_sq;
        }
    }
}

kernel void bed2bit_fvlmm_row_sumsq_sg8(
    device const uchar*  packed      [[buffer(0)]],
    device const float4* row_luts    [[buffer(1)]],
    device const float*  v_rm        [[buffer(2)]],
    device float*        d_partials  [[buffer(3)]],
    constant BedGemmParams& p        [[buffer(4)]],
    device const uint*   row_indices [[buffer(5)]],
    uint2 tg_pos                     [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sZ[32][32];
    threadgroup float sV[32][8];
    bed2bit_fvlmm_row_sumsq_sg_impl<8u>(packed, row_luts, v_rm, d_partials, p, row_indices, sZ, sV, tg_pos, tid, simd_id);
}

kernel void bed2bit_fvlmm_row_sumsq_sg16(
    device const uchar*  packed      [[buffer(0)]],
    device const float4* row_luts    [[buffer(1)]],
    device const float*  v_rm        [[buffer(2)]],
    device float*        d_partials  [[buffer(3)]],
    constant BedGemmParams& p        [[buffer(4)]],
    device const uint*   row_indices [[buffer(5)]],
    uint2 tg_pos                     [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sZ[32][32];
    threadgroup float sV[32][16];
    bed2bit_fvlmm_row_sumsq_sg_impl<16u>(packed, row_luts, v_rm, d_partials, p, row_indices, sZ, sV, tg_pos, tid, simd_id);
}

kernel void bed2bit_fvlmm_row_sumsq_sg32(
    device const uchar*  packed      [[buffer(0)]],
    device const float4* row_luts    [[buffer(1)]],
    device const float*  v_rm        [[buffer(2)]],
    device float*        d_partials  [[buffer(3)]],
    constant BedGemmParams& p        [[buffer(4)]],
    device const uint*   row_indices [[buffer(5)]],
    uint2 tg_pos                     [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sZ[32][32];
    threadgroup float sV[32][32];
    bed2bit_fvlmm_row_sumsq_sg_impl<32u>(packed, row_luts, v_rm, d_partials, p, row_indices, sZ, sV, tg_pos, tid, simd_id);
}

// =============================================================================
// 5. In-VRAM 2-bit PLINK BED -> dense f32 panel unpack for MPS GRM SYRK
// =============================================================================
struct BedUnpackParams {
    uint M;
    uint N;
    uint bytes_per_snp;
    uint row_stride; // >= N, matches MPSMatrixDescriptor rowBytes / sizeof(float)
};

kernel void bed2bit_unpack_panel_f32(
    device const uchar*  packed   [[buffer(0)]],
    device const float4* row_luts [[buffer(1)]],
    device float*        panel    [[buffer(2)]], // [M, row_stride] row-major
    constant BedUnpackParams& p   [[buffer(3)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    uint b = gid.x;
    uint row = gid.y;
    if (b >= p.bytes_per_snp || row >= p.M) return;

    uint byte_u8 = uint(packed[ulong(row) * ulong(p.bytes_per_snp) + ulong(b)]);
    float4 lut = row_luts[row];
    uint col = b * 4u;
    ulong dst_base = ulong(row) * ulong(p.row_stride) + ulong(col);
    if (col + 3u < p.N) {
        panel[dst_base]      = decode_2bit(byte_u8 & 3u, lut);
        panel[dst_base + 1u] = decode_2bit((byte_u8 >> 2u) & 3u, lut);
        panel[dst_base + 2u] = decode_2bit((byte_u8 >> 4u) & 3u, lut);
        panel[dst_base + 3u] = decode_2bit((byte_u8 >> 6u) & 3u, lut);
    } else {
        if (col < p.N)      panel[dst_base]      = decode_2bit(byte_u8 & 3u, lut);
        if (col + 1u < p.N) panel[dst_base + 1u] = decode_2bit((byte_u8 >> 2u) & 3u, lut);
        if (col + 2u < p.N) panel[dst_base + 2u] = decode_2bit((byte_u8 >> 4u) & 3u, lut);
    }
}

struct BedUnpackSliceParams {
    uint M;
    uint cur_N;
    uint bytes_per_snp;
    uint byte_offset;
    uint cur_bytes;
    uint row_stride;
};

kernel void bed2bit_unpack_panel_slice_f32(
    device const uchar*            packed   [[buffer(0)]],
    device const float4*           row_luts [[buffer(1)]],
    device float*                  panel    [[buffer(2)]], // [M, row_stride] row-major
    constant BedUnpackSliceParams& p        [[buffer(3)]],
    uint2 gid                               [[thread_position_in_grid]]
) {
    uint b = gid.x;
    uint row = gid.y;
    if (b >= p.cur_bytes || row >= p.M) return;

    uint byte_u8 = uint(packed[ulong(row) * ulong(p.bytes_per_snp) + ulong(p.byte_offset + b)]);
    float4 lut = row_luts[row];
    uint col = b * 4u;
    ulong dst_base = ulong(row) * ulong(p.row_stride) + ulong(col);
    if (col + 3u < p.cur_N) {
        panel[dst_base]      = decode_2bit(byte_u8 & 3u, lut);
        panel[dst_base + 1u] = decode_2bit((byte_u8 >> 2u) & 3u, lut);
        panel[dst_base + 2u] = decode_2bit((byte_u8 >> 4u) & 3u, lut);
        panel[dst_base + 3u] = decode_2bit((byte_u8 >> 6u) & 3u, lut);
    } else {
        if (col < p.cur_N)      panel[dst_base]      = decode_2bit(byte_u8 & 3u, lut);
        if (col + 1u < p.cur_N) panel[dst_base + 1u] = decode_2bit((byte_u8 >> 2u) & 3u, lut);
        if (col + 2u < p.cur_N) panel[dst_base + 2u] = decode_2bit((byte_u8 >> 4u) & 3u, lut);
    }
}

struct LdNormParams {
    uint M;
    uint row_stride;
};

kernel void ld_gram_diag_std_f32(
    device float*            gram     [[buffer(0)]],
    device float*            std_buf  [[buffer(1)]],
    device atomic_uint*      bad_flag [[buffer(2)]],
    constant LdNormParams&   p        [[buffer(3)]],
    uint                     i        [[thread_position_in_grid]]
) {
    if (i >= p.M) return;
    ulong idx = ulong(i) * ulong(p.row_stride) + ulong(i);
    float d = gram[idx];
    if (!isfinite(d)) {
        atomic_store_explicit(bad_flag, 1u, memory_order_relaxed);
        std_buf[i] = 0.0f;
    } else {
        std_buf[i] = sqrt(max(d, 0.0f));
    }
    gram[idx] = 1.0f;
}

kernel void ld_gram_to_r2_sym_f32(
    device float*          gram    [[buffer(0)]],
    device const float*    std_buf [[buffer(1)]],
    constant LdNormParams& p       [[buffer(2)]],
    uint2                  tgid    [[threadgroup_position_in_grid]],
    uint2                  gid     [[thread_position_in_grid]]
) {
    if (tgid.x > tgid.y) return;
    uint col = gid.x;
    uint row = gid.y;
    if (row >= p.M || col >= row) return;
    ulong lo_idx = ulong(row) * ulong(p.row_stride) + ulong(col);
    float cov = gram[lo_idx];
    float den = std_buf[row] * std_buf[col];
    float corr = (den > 1e-20f) ? (cov / den) : 0.0f;
    float r2 = corr * corr;
    if (!isfinite(r2)) {
        r2 = 0.0f;
    }
    r2 = clamp(r2, 0.0f, 1.0f);
    gram[lo_idx] = r2;
    gram[ulong(col) * ulong(p.row_stride) + ulong(row)] = r2;
}

struct BedUnpackIndexedParams {
    uint M;
    uint N;
    uint bytes_per_snp;
    uint row_stride;
    uint row_offset;
    uint use_row_indices;
};

kernel void bed2bit_unpack_panel_indexed_f32(
    device const uchar*  packed      [[buffer(0)]],
    device const float4* row_luts    [[buffer(1)]],
    device const uint*   row_indices [[buffer(2)]],
    device float*        panel       [[buffer(3)]], // [M, row_stride] row-major
    constant BedUnpackIndexedParams& p [[buffer(4)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    uint b = gid.x;
    uint row = gid.y;
    if (b >= p.bytes_per_snp || row >= p.M) return;

    uint g_row = p.row_offset + row;
    uint src_row = (p.use_row_indices != 0u) ? row_indices[g_row] : g_row;
    uint byte_u8 = uint(packed[ulong(src_row) * ulong(p.bytes_per_snp) + ulong(b)]);
    float4 lut = row_luts[g_row];
    uint col = b * 4u;
    ulong dst_base = ulong(row) * ulong(p.row_stride) + ulong(col);
    if (col + 3u < p.N) {
        panel[dst_base]      = decode_2bit(byte_u8 & 3u, lut);
        panel[dst_base + 1u] = decode_2bit((byte_u8 >> 2u) & 3u, lut);
        panel[dst_base + 2u] = decode_2bit((byte_u8 >> 4u) & 3u, lut);
        panel[dst_base + 3u] = decode_2bit((byte_u8 >> 6u) & 3u, lut);
    } else {
        if (col < p.N)      panel[dst_base]      = decode_2bit(byte_u8 & 3u, lut);
        if (col + 1u < p.N) panel[dst_base + 1u] = decode_2bit((byte_u8 >> 2u) & 3u, lut);
        if (col + 2u < p.N) panel[dst_base + 2u] = decode_2bit((byte_u8 >> 4u) & 3u, lut);
    }
}

struct BedPanelRowSumSqParams {
    uint M;
    uint K;
    uint row_stride;
    uint out_offset;
};

kernel void bed2bit_panel_row_sumsq_f32(
    device const float* panel    [[buffer(0)]], // [M, row_stride] row-major
    device float*       out_d    [[buffer(1)]], // [total_M]
    constant BedPanelRowSumSqParams& p [[buffer(2)]],
    uint tg_id                   [[threadgroup_position_in_grid]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint simds_per_tg            [[simdgroups_per_threadgroup]]
) {
    uint row = tg_id * simds_per_tg + simd_id;
    if (row >= p.M) return;

    device const float* row_ptr = panel + ulong(row) * ulong(p.row_stride);
    float acc = 0.0f;
    for (uint c = lane; c < p.K; c += 32u) {
        float v = row_ptr[c];
        acc = fma(v, v, acc);
    }
    float total = simd_sum(acc);
    if (lane == 0u) {
        out_d[p.out_offset + row] = total;
    }
}

kernel void bed2bit_unpack_panel_f16(
    device const uchar*  packed   [[buffer(0)]],
    device const float4* row_luts [[buffer(1)]],
    device half*         panel    [[buffer(2)]], // [M, row_stride] row-major
    constant BedUnpackParams& p   [[buffer(3)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    uint b = gid.x;
    uint row = gid.y;
    if (b >= p.bytes_per_snp || row >= p.M) return;

    uint byte_u8 = uint(packed[ulong(row) * ulong(p.bytes_per_snp) + ulong(b)]);
    float4 lut = row_luts[row];
    uint col = b * 4u;
    ulong dst_base = ulong(row) * ulong(p.row_stride) + ulong(col);
    if (col + 3u < p.N) {
        panel[dst_base]      = half(decode_2bit(byte_u8 & 3u, lut));
        panel[dst_base + 1u] = half(decode_2bit((byte_u8 >> 2u) & 3u, lut));
        panel[dst_base + 2u] = half(decode_2bit((byte_u8 >> 4u) & 3u, lut));
        panel[dst_base + 3u] = half(decode_2bit((byte_u8 >> 6u) & 3u, lut));
    } else {
        if (col < p.N)      panel[dst_base]      = half(decode_2bit(byte_u8 & 3u, lut));
        if (col + 1u < p.N) panel[dst_base + 1u] = half(decode_2bit((byte_u8 >> 2u) & 3u, lut));
        if (col + 2u < p.N) panel[dst_base + 2u] = half(decode_2bit((byte_u8 >> 4u) & 3u, lut));
    }
}

// =============================================================================
// 7. Resident 2-bit Matrix Sum-of-Squares (centered for rrBLUP / raw for HE)
//    128 threads = 4 simdgroups, 1 simdgroup per SNP row (grid-stride over M).
//    Uses Lagrange identity in centered mode to avoid FP32 catastrophic
//    cancellation; outputs one FP32 partial sum per simdgroup for exact f64
//    host reduction.
// =============================================================================
struct BedResidentSsParams {
    uint M;
    uint bytes_per_snp;
    uint use_row_indices;
    uint centered;
    uint total_simds;
};

kernel void bed2bit_resident_ss(
    device const uchar*   packed      [[buffer(0)]],
    device const float4*  row_luts    [[buffer(1)]],
    device const uint4*   sample_mult [[buffer(2)]], // [bytes_per_snp] uint4, tail lanes = 0
    device float*         partials    [[buffer(3)]], // [total_simds]
    constant BedResidentSsParams& p   [[buffer(4)]],
    device const uint*    row_indices [[buffer(5)]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]],
    uint simds_per_tg                 [[simdgroups_per_threadgroup]]
) {
    uint sg_global = tg_id * simds_per_tg + simd_id;
    float acc = 0.0f;

    for (uint row = sg_global; row < p.M; row += p.total_simds) {
        uint src_row = (p.use_row_indices != 0u) ? row_indices[row] : row;
        device const uchar* row_ptr = packed + ulong(src_row) * ulong(p.bytes_per_snp);
        uint c0 = 0u;
        uint c1 = 0u;
        uint c2 = 0u;
        uint c3 = 0u;

        for (uint b = lane; b < p.bytes_per_snp; b += 32u) {
            uint byte_u8 = uint(row_ptr[b]);
            uint4 m4 = sample_mult[b];
            uint k0 = byte_u8 & 3u;
            uint k1 = (byte_u8 >> 2u) & 3u;
            uint k2 = (byte_u8 >> 4u) & 3u;
            uint k3 = (byte_u8 >> 6u) & 3u;
            c0 += (k0 == 0u ? m4.x : 0u) + (k1 == 0u ? m4.y : 0u)
                + (k2 == 0u ? m4.z : 0u) + (k3 == 0u ? m4.w : 0u);
            c1 += (k0 == 1u ? m4.x : 0u) + (k1 == 1u ? m4.y : 0u)
                + (k2 == 1u ? m4.z : 0u) + (k3 == 1u ? m4.w : 0u);
            c2 += (k0 == 2u ? m4.x : 0u) + (k1 == 2u ? m4.y : 0u)
                + (k2 == 2u ? m4.z : 0u) + (k3 == 2u ? m4.w : 0u);
            c3 += (k0 == 3u ? m4.x : 0u) + (k1 == 3u ? m4.y : 0u)
                + (k2 == 3u ? m4.z : 0u) + (k3 == 3u ? m4.w : 0u);
        }

        c0 = simd_sum(c0);
        c1 = simd_sum(c1);
        c2 = simd_sum(c2);
        c3 = simd_sum(c3);

        if (lane == 0u) {
            float4 lut = row_luts[row];
            float f0 = float(c0);
            float f1 = float(c1);
            float f2 = float(c2);
            float f3 = float(c3);
            if (p.centered != 0u) {
                float n_tot = f0 + f1 + f2 + f3;
                if (n_tot > 0.0f) {
                    float inv_n = 1.0f / n_tot;
                    float d01 = lut.x - lut.y;
                    float d02 = lut.x - lut.z;
                    float d03 = lut.x - lut.w;
                    float d12 = lut.y - lut.z;
                    float d13 = lut.y - lut.w;
                    float d23 = lut.z - lut.w;
                    float row_ss = (f0 * inv_n) * (f1 * (d01 * d01) + f2 * (d02 * d02) + f3 * (d03 * d03))
                                 + (f1 * inv_n) * (f2 * (d12 * d12) + f3 * (d13 * d13))
                                 + (f2 * inv_n) * (f3 * (d23 * d23));
                    acc += row_ss;
                }
            } else {
                float row_ss = f0 * (lut.x * lut.x)
                             + f1 * (lut.y * lut.y)
                             + f2 * (lut.z * lut.z)
                             + f3 * (lut.w * lut.w);
                acc += row_ss;
            }
        }
    }

    if (lane == 0u && sg_global < p.total_simds) {
        partials[sg_global] = acc;
    }
}

struct BedResidentSsBatchParams {
    uint M;
    uint bytes_per_snp;
    uint use_row_indices;
    uint centered;
    uint total_simds;
    uint K;
    uint n_words; // ceil(bytes_per_snp / 4)
};

// Fast single-pass batched sum-of-squares for 0/1 sample masks (CV folds, refit, HE).
// `mask_and_ntot` layout:
//   [0 .. K * n_words)           : 2-bit-spaced 0/1 sample masks (bit 2*i = mask for sample 16*w + i)
//   [K * n_words .. K*n_words+K) : precomputed total active sample count N_c per column
kernel void bed2bit_resident_ss_batch_bin(
    device const uchar*           packed        [[buffer(0)]],
    device const float4*          row_luts      [[buffer(1)]],
    device const uint*            mask_and_ntot [[buffer(2)]],
    device float*                 partials      [[buffer(3)]], // [total_simds, K]
    constant BedResidentSsBatchParams& p        [[buffer(4)]],
    device const uint*            row_indices   [[buffer(5)]],
    uint tg_id                                  [[threadgroup_position_in_grid]],
    uint simd_id                                [[simdgroup_index_in_threadgroup]],
    uint lane                                   [[thread_index_in_simdgroup]],
    uint simds_per_tg                           [[simdgroups_per_threadgroup]]
) {
    uint sg_global = tg_id * simds_per_tg + simd_id;
    device const uint* col_n_tot = mask_and_ntot + ulong(p.K) * ulong(p.n_words);
    const bool aligned4 = ((p.bytes_per_snp & 3u) == 0u);

    for (uint k_base = 0u; k_base < p.K; k_base += 8u) {
        uint cur_k = min(8u, p.K - k_base);
        float acc[8];
        for (uint t = 0u; t < 8u; ++t) acc[t] = 0.0f;

        for (uint row = sg_global; row < p.M; row += p.total_simds) {
            uint src_row = (p.use_row_indices != 0u) ? row_indices[row] : row;
            device const uchar* row_ptr = packed + ulong(src_row) * ulong(p.bytes_per_snp);
            uint c0[8];
            uint c2[8];
            uint c3[8];
            for (uint t = 0u; t < 8u; ++t) {
                c0[t] = 0u;
                c2[t] = 0u;
                c3[t] = 0u;
            }

            for (uint w = lane; w < p.n_words; w += 32u) {
                uint word;
                if (aligned4) {
                    word = ((device const uint*)row_ptr)[w];
                } else {
                    uint b0 = w * 4u;
                    word = uint(row_ptr[b0]);
                    if (b0 + 1u < p.bytes_per_snp) word |= uint(row_ptr[b0 + 1u]) << 8u;
                    if (b0 + 2u < p.bytes_per_snp) word |= uint(row_ptr[b0 + 2u]) << 16u;
                    if (b0 + 3u < p.bytes_per_snp) word |= uint(row_ptr[b0 + 3u]) << 24u;
                }
                uint even = word & 0x55555555u;
                uint odd  = (word >> 1u) & 0x55555555u;
                uint is0  = (~even) & (~odd) & 0x55555555u;
                uint is2  = (~even) & odd;
                uint is3  = even & odd;

                for (uint t = 0u; t < cur_k; ++t) {
                    uint m = mask_and_ntot[ulong(k_base + t) * ulong(p.n_words) + ulong(w)];
                    c0[t] += popcount(is0 & m);
                    c2[t] += popcount(is2 & m);
                    c3[t] += popcount(is3 & m);
                }
            }

            for (uint t = 0u; t < cur_k; ++t) {
                c0[t] = simd_sum(c0[t]);
                c2[t] = simd_sum(c2[t]);
                c3[t] = simd_sum(c3[t]);
            }

            if (lane == 0u) {
                float4 lut = row_luts[row];
                if (p.centered != 0u) {
                    float d01 = lut.x - lut.y; float d01_sq = d01 * d01;
                    float d02 = lut.x - lut.z; float d02_sq = d02 * d02;
                    float d03 = lut.x - lut.w; float d03_sq = d03 * d03;
                    float d12 = lut.y - lut.z; float d12_sq = d12 * d12;
                    float d13 = lut.y - lut.w; float d13_sq = d13 * d13;
                    float d23 = lut.z - lut.w; float d23_sq = d23 * d23;
                    for (uint t = 0u; t < cur_k; ++t) {
                        uint n_col = col_n_tot[k_base + t];
                        if (n_col > 0u) {
                            uint c1_val = n_col - (c0[t] + c2[t] + c3[t]);
                            float f0 = float(c0[t]);
                            float f1 = float(c1_val);
                            float f2 = float(c2[t]);
                            float f3 = float(c3[t]);
                            float inv_n = 1.0f / float(n_col);
                            float row_ss = (f0 * inv_n) * (f1 * d01_sq + f2 * d02_sq + f3 * d03_sq)
                                         + (f1 * inv_n) * (f2 * d12_sq + f3 * d13_sq)
                                         + (f2 * inv_n) * (f3 * d23_sq);
                            acc[t] += row_ss;
                        }
                    }
                } else {
                    float v0_sq = lut.x * lut.x;
                    float v1_sq = lut.y * lut.y;
                    float v2_sq = lut.z * lut.z;
                    float v3_sq = lut.w * lut.w;
                    for (uint t = 0u; t < cur_k; ++t) {
                        uint n_col = col_n_tot[k_base + t];
                        if (n_col > 0u) {
                            uint c1_val = n_col - (c0[t] + c2[t] + c3[t]);
                            acc[t] += float(c0[t]) * v0_sq
                                    + float(c1_val) * v1_sq
                                    + float(c2[t]) * v2_sq
                                    + float(c3[t]) * v3_sq;
                        }
                    }
                }
            }
        }

        if (lane == 0u && sg_global < p.total_simds) {
            for (uint t = 0u; t < cur_k; ++t) {
                partials[ulong(sg_global) * ulong(p.K) + ulong(k_base + t)] = acc[t];
            }
        }
    }
}

// General single-pass batched sum-of-squares supporting arbitrary u32 sample multiplicities.
kernel void bed2bit_resident_ss_batch(
    device const uchar*           packed       [[buffer(0)]],
    device const float4*          row_luts     [[buffer(1)]],
    device const uint4*           sample_mults [[buffer(2)]], // [K, bytes_per_snp] uint4, tail lanes = 0
    device float*                 partials     [[buffer(3)]], // [total_simds, K]
    constant BedResidentSsBatchParams& p       [[buffer(4)]],
    device const uint*            row_indices  [[buffer(5)]],
    uint tg_id                                 [[threadgroup_position_in_grid]],
    uint simd_id                               [[simdgroup_index_in_threadgroup]],
    uint lane                                  [[thread_index_in_simdgroup]],
    uint simds_per_tg                          [[simdgroups_per_threadgroup]]
) {
    uint sg_global = tg_id * simds_per_tg + simd_id;

    for (uint k_base = 0u; k_base < p.K; k_base += 8u) {
        uint cur_k = min(8u, p.K - k_base);
        float acc[8];
        for (uint t = 0u; t < 8u; ++t) acc[t] = 0.0f;

        for (uint row = sg_global; row < p.M; row += p.total_simds) {
            uint src_row = (p.use_row_indices != 0u) ? row_indices[row] : row;
            device const uchar* row_ptr = packed + ulong(src_row) * ulong(p.bytes_per_snp);
            uint c0[8];
            uint c1[8];
            uint c2[8];
            uint c3[8];
            for (uint t = 0u; t < 8u; ++t) {
                c0[t] = 0u;
                c1[t] = 0u;
                c2[t] = 0u;
                c3[t] = 0u;
            }

            for (uint b = lane; b < p.bytes_per_snp; b += 32u) {
                uint byte_u8 = uint(row_ptr[b]);
                uint k0 = byte_u8 & 3u;
                uint k1 = (byte_u8 >> 2u) & 3u;
                uint k2 = (byte_u8 >> 4u) & 3u;
                uint k3 = (byte_u8 >> 6u) & 3u;
                for (uint t = 0u; t < cur_k; ++t) {
                    uint4 m4 = sample_mults[ulong(k_base + t) * ulong(p.bytes_per_snp) + ulong(b)];
                    c0[t] += (k0 == 0u ? m4.x : 0u) + (k1 == 0u ? m4.y : 0u)
                           + (k2 == 0u ? m4.z : 0u) + (k3 == 0u ? m4.w : 0u);
                    c1[t] += (k0 == 1u ? m4.x : 0u) + (k1 == 1u ? m4.y : 0u)
                           + (k2 == 1u ? m4.z : 0u) + (k3 == 1u ? m4.w : 0u);
                    c2[t] += (k0 == 2u ? m4.x : 0u) + (k1 == 2u ? m4.y : 0u)
                           + (k2 == 2u ? m4.z : 0u) + (k3 == 2u ? m4.w : 0u);
                    c3[t] += (k0 == 3u ? m4.x : 0u) + (k1 == 3u ? m4.y : 0u)
                           + (k2 == 3u ? m4.z : 0u) + (k3 == 3u ? m4.w : 0u);
                }
            }

            for (uint t = 0u; t < cur_k; ++t) {
                c0[t] = simd_sum(c0[t]);
                c1[t] = simd_sum(c1[t]);
                c2[t] = simd_sum(c2[t]);
                c3[t] = simd_sum(c3[t]);
            }

            if (lane == 0u) {
                float4 lut = row_luts[row];
                if (p.centered != 0u) {
                    float d01 = lut.x - lut.y; float d01_sq = d01 * d01;
                    float d02 = lut.x - lut.z; float d02_sq = d02 * d02;
                    float d03 = lut.x - lut.w; float d03_sq = d03 * d03;
                    float d12 = lut.y - lut.z; float d12_sq = d12 * d12;
                    float d13 = lut.y - lut.w; float d13_sq = d13 * d13;
                    float d23 = lut.z - lut.w; float d23_sq = d23 * d23;
                    for (uint t = 0u; t < cur_k; ++t) {
                        float f0 = float(c0[t]);
                        float f1 = float(c1[t]);
                        float f2 = float(c2[t]);
                        float f3 = float(c3[t]);
                        float n_tot = f0 + f1 + f2 + f3;
                        if (n_tot > 0.0f) {
                            float inv_n = 1.0f / n_tot;
                            float row_ss = (f0 * inv_n) * (f1 * d01_sq + f2 * d02_sq + f3 * d03_sq)
                                         + (f1 * inv_n) * (f2 * d12_sq + f3 * d13_sq)
                                         + (f2 * inv_n) * (f3 * d23_sq);
                            acc[t] += row_ss;
                        }
                    }
                } else {
                    float v0_sq = lut.x * lut.x;
                    float v1_sq = lut.y * lut.y;
                    float v2_sq = lut.z * lut.z;
                    float v3_sq = lut.w * lut.w;
                    for (uint t = 0u; t < cur_k; ++t) {
                        acc[t] += float(c0[t]) * v0_sq
                                + float(c1[t]) * v1_sq
                                + float(c2[t]) * v2_sq
                                + float(c3[t]) * v3_sq;
                    }
                }
            }
        }

        if (lane == 0u && sg_global < p.total_simds) {
            for (uint t = 0u; t < cur_k; ++t) {
                partials[ulong(sg_global) * ulong(p.K) + ulong(k_base + t)] = acc[t];
            }
        }
    }
}

// =============================================================================
// 8. Garfield Max6 native bitset AND + POPCNT + fixed-point 4-bit LUT scoring
// =============================================================================
struct GarfieldBuildLut4Params {
    uint n;
    float inv_scale;
};

kernel void garfield_build_lut4_i32(
    device const float* y_f32  [[buffer(0)]],
    device int*         lut4   [[buffer(1)]],
    constant GarfieldBuildLut4Params& p [[buffer(2)]],
    uint gid                   [[thread_position_in_grid]]
) {
    uint total_nibbles = ((p.n + 63u) >> 6u) << 4u;
    if (gid >= total_nibbles) return;
    uint base = gid << 2u;
    constexpr float Q_SCALE = 268435456.0f; // 2^28
    float f0 = (base + 0u < p.n) ? clamp(y_f32[base + 0u] * p.inv_scale, -1.0f, 1.0f) : 0.0f;
    float f1 = (base + 1u < p.n) ? clamp(y_f32[base + 1u] * p.inv_scale, -1.0f, 1.0f) : 0.0f;
    float f2 = (base + 2u < p.n) ? clamp(y_f32[base + 2u] * p.inv_scale, -1.0f, 1.0f) : 0.0f;
    float f3 = (base + 3u < p.n) ? clamp(y_f32[base + 3u] * p.inv_scale, -1.0f, 1.0f) : 0.0f;
    int q0 = int(rint(f0 * Q_SCALE));
    int q1 = int(rint(f1 * Q_SCALE));
    int q2 = int(rint(f2 * Q_SCALE));
    int q3 = int(rint(f3 * Q_SCALE));
    int a[4] = { 0, q0, q1, q0 + q1 };
    int b[4] = { 0, q2, q3, q2 + q3 };
    uint out_base = gid << 4u;
    for (uint hi = 0u; hi < 4u; ++hi) {
        int bh = b[hi];
        uint row_off = out_base + (hi << 2u);
        lut4[row_off + 0u] = a[0] + bh;
        lut4[row_off + 1u] = a[1] + bh;
        lut4[row_off + 2u] = a[2] + bh;
        lut4[row_off + 3u] = a[3] + bh;
    }
}

struct GarfieldMax6BitsetParams {
    ulong tail_mask;
    uint m_a;
    uint m_b;
    uint n;
    uint row_words;
    uint needed_words;
    uint min_cell;
    uint include_xor;
    uint same_ab;
    uint has_groups;
    uint filter_mode;
    uint max_out;
    float total_y;
    float scale;
    float inv_scale;
    float min_score;
    uint _pad0;
};

static inline long garfield_accum_u32_lut4_sh(
    uint w32,
    uint base,
    threadgroup const int* lut_sh
) {
    // Branchless 8-nibble threadgroup SRAM lookup (lut_sh[base + k*16 + 0] == 0).
    long acc = long(lut_sh[base +   0u + ( w32         & 0xFu)]);
    acc     += long(lut_sh[base +  16u + ((w32 >>  4u) & 0xFu)]);
    acc     += long(lut_sh[base +  32u + ((w32 >>  8u) & 0xFu)]);
    acc     += long(lut_sh[base +  48u + ((w32 >> 12u) & 0xFu)]);
    acc     += long(lut_sh[base +  64u + ((w32 >> 16u) & 0xFu)]);
    acc     += long(lut_sh[base +  80u + ((w32 >> 20u) & 0xFu)]);
    acc     += long(lut_sh[base +  96u + ((w32 >> 24u) & 0xFu)]);
    acc     += long(lut_sh[base + 112u + ((w32 >> 28u) & 0xFu)]);
    return acc;
}

static inline long garfield_accum_u32_lut4_sh_half(
    uint w32,
    uint base,
    threadgroup const int* lut_sh
) {
    // Bit-exact equivalent to garfield_accum_u32_lut4_sh (lut_sh[base + k*16 + 0] == 0),
    // skipping zero 16-bit halves to halve SRAM LUT lookups on sparse intersections.
    long acc = 0l;
    uint lo16 = w32 & 0xFFFFu;
    if (lo16 != 0u) {
        acc += long(lut_sh[base +  0u + ( lo16         & 0xFu)]);
        acc += long(lut_sh[base + 16u + ((lo16 >>  4u) & 0xFu)]);
        acc += long(lut_sh[base + 32u + ((lo16 >>  8u) & 0xFu)]);
        acc += long(lut_sh[base + 48u + ( lo16 >> 12u        )]);
    }
    uint hi16 = w32 >> 16u;
    if (hi16 != 0u) {
        acc += long(lut_sh[base +  64u + ( hi16         & 0xFu)]);
        acc += long(lut_sh[base +  80u + ((hi16 >>  4u) & 0xFu)]);
        acc += long(lut_sh[base +  96u + ((hi16 >>  8u) & 0xFu)]);
        acc += long(lut_sh[base + 112u + ( hi16 >> 12u        )]);
    }
    return acc;
}

static inline void garfield_max6_scan_words_sh(
    device const ulong* bits_a,
    device const ulong* bits_b,
    device const int*   lut4,
    constant GarfieldMax6BitsetParams& p,
    uint i0,
    uint j0,
    uint m_b_rows,
    uint tx,
    uint ty,
    uint tid,
    thread bool& active,
    long lower,
    long upper,
    threadgroup uint* a_sh,
    threadgroup uint* b_sh,
    threadgroup int4* lut_sh_v4,
    threadgroup atomic_uint* sh_any_active,
    thread uint& n11_out,
    thread long& y11_acc_out
) {
    constexpr uint CHUNK_WORDS = 8u;
    threadgroup const int* lut_sh = reinterpret_cast<threadgroup const int*>(lut_sh_v4);
    uint n11 = 0u;
    long y11_acc = 0l;

    if (p.min_cell > 0u) {
        // Pass 1: popcount-only min_cell gate in 8-word (512-sample) 32-bit chunks.
        for (uint w0 = 0u; w0 < p.needed_words; w0 += CHUNK_WORDS) {
            uint cw = min(CHUNK_WORDS, p.needed_words - w0);
            uint total_elems = cw << 4u;
            if (tid < total_elems) {
                uint r = tid / cw;
                uint w = tid - r * cw;
                uint gw = w0 + w;
                ulong mask = (gw + 1u == p.needed_words) ? p.tail_mask : ~0ul;
                uint gr_a = i0 + r;
                uint gr_b = j0 + r;
                ulong va = (gr_a < p.m_a)
                    ? (bits_a[ulong(gr_a) * ulong(p.row_words) + ulong(gw)] & mask)
                    : 0ul;
                ulong vb = (gr_b < m_b_rows)
                    ? (bits_b[ulong(gr_b) * ulong(p.row_words) + ulong(gw)] & mask)
                    : 0ul;
                uint u0 = w << 1u;
                a_sh[(u0 << 4u) | r] = uint(va);
                a_sh[((u0 + 1u) << 4u) | r] = uint(va >> 32u);
                b_sh[(u0 << 4u) | r] = uint(vb);
                b_sh[((u0 + 1u) << 4u) | r] = uint(vb >> 32u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active) {
                uint cu = cw << 1u;
                for (uint u = 0u; u < cu; ++u) {
                    uint inter = a_sh[(u << 4u) | ty] & b_sh[(u << 4u) | tx];
                    n11 += popcount(inter);
                }
                uint processed = (w0 + cw) << 6u;
                uint rem = (processed < p.n) ? (p.n - processed) : 0u;
                if (long(n11) > upper || long(n11 + rem) < lower) {
                    active = false;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (active && (long(n11) < lower || long(n11) > upper)) {
            active = false;
        }
        if (tid == 0u) {
            atomic_store_explicit(sh_any_active, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            atomic_store_explicit(sh_any_active, 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Pass 2: skip completely if no pair in this 16x16 block passed min_cell.
        if (atomic_load_explicit(sh_any_active, memory_order_relaxed) != 0u) {
            for (uint w0 = 0u; w0 < p.needed_words; w0 += CHUNK_WORDS) {
                uint cw = min(CHUNK_WORDS, p.needed_words - w0);
                uint total_elems = cw << 4u;
                if (tid < total_elems) {
                    uint r = tid / cw;
                    uint w = tid - r * cw;
                    uint gw = w0 + w;
                    ulong mask = (gw + 1u == p.needed_words) ? p.tail_mask : ~0ul;
                    uint gr_a = i0 + r;
                    uint gr_b = j0 + r;
                    ulong va = (gr_a < p.m_a)
                        ? (bits_a[ulong(gr_a) * ulong(p.row_words) + ulong(gw)] & mask)
                        : 0ul;
                    ulong vb = (gr_b < m_b_rows)
                        ? (bits_b[ulong(gr_b) * ulong(p.row_words) + ulong(gw)] & mask)
                        : 0ul;
                    uint u0 = w << 1u;
                    a_sh[(u0 << 4u) | r] = uint(va);
                    a_sh[((u0 + 1u) << 4u) | r] = uint(va >> 32u);
                    b_sh[(u0 << 4u) | r] = uint(vb);
                    b_sh[((u0 + 1u) << 4u) | r] = uint(vb >> 32u);
                }
                device const int4* lut4_src =
                    reinterpret_cast<device const int4*>(lut4 + (ulong(w0) << 8u));
                uint n_v4 = cw << 6u;
                for (uint idx = tid; idx < n_v4; idx += 256u) {
                    lut_sh_v4[idx] = lut4_src[idx];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (active) {
                    uint cu = cw << 1u;
                    for (uint u = 0u; u < cu; ++u) {
                        uint inter = a_sh[(u << 4u) | ty] & b_sh[(u << 4u) | tx];
                        if (inter != 0u) {
                            y11_acc += garfield_accum_u32_lut4_sh(inter, u << 7u, lut_sh);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        // Single fused pass when min_cell == 0.
        for (uint w0 = 0u; w0 < p.needed_words; w0 += CHUNK_WORDS) {
            uint cw = min(CHUNK_WORDS, p.needed_words - w0);
            uint total_elems = cw << 4u;
            if (tid < total_elems) {
                uint r = tid / cw;
                uint w = tid - r * cw;
                uint gw = w0 + w;
                ulong mask = (gw + 1u == p.needed_words) ? p.tail_mask : ~0ul;
                uint gr_a = i0 + r;
                uint gr_b = j0 + r;
                ulong va = (gr_a < p.m_a)
                    ? (bits_a[ulong(gr_a) * ulong(p.row_words) + ulong(gw)] & mask)
                    : 0ul;
                ulong vb = (gr_b < m_b_rows)
                    ? (bits_b[ulong(gr_b) * ulong(p.row_words) + ulong(gw)] & mask)
                    : 0ul;
                uint u0 = w << 1u;
                a_sh[(u0 << 4u) | r] = uint(va);
                a_sh[((u0 + 1u) << 4u) | r] = uint(va >> 32u);
                b_sh[(u0 << 4u) | r] = uint(vb);
                b_sh[((u0 + 1u) << 4u) | r] = uint(vb >> 32u);
            }
            device const int4* lut4_src =
                reinterpret_cast<device const int4*>(lut4 + (ulong(w0) << 8u));
            uint n_v4 = cw << 6u;
            for (uint idx = tid; idx < n_v4; idx += 256u) {
                lut_sh_v4[idx] = lut4_src[idx];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active) {
                uint cu = cw << 1u;
                for (uint u = 0u; u < cu; ++u) {
                    uint inter = a_sh[(u << 4u) | ty] & b_sh[(u << 4u) | tx];
                    if (inter != 0u) {
                        n11 += popcount(inter);
                        y11_acc += garfield_accum_u32_lut4_sh(inter, u << 7u, lut_sh);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    n11_out = n11;
    y11_acc_out = y11_acc;
}

kernel void garfield_max6_bitset_f32(
    device const ulong* bits_a    [[buffer(0)]],
    device const ulong* bits_b    [[buffer(1)]],
    device const int*   lut4      [[buffer(2)]],
    device const uint*  n1_a      [[buffer(3)]],
    device const float* y1_a      [[buffer(4)]],
    device const uint*  n1_b      [[buffer(5)]],
    device const float* y1_b      [[buffer(6)]],
    device const uint*  groups_a  [[buffer(7)]],
    device const uint*  groups_b  [[buffer(8)]],
    device float*       out_score [[buffer(9)]],
    device uint*        out_pairs [[buffer(10)]],
    device atomic_uint* out_meta  [[buffer(11)]],
    constant GarfieldMax6BitsetParams& p [[buffer(12)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint2 tid2                    [[thread_position_in_threadgroup]]
) {
    uint j0 = tgid.x << 4u;
    uint i0 = tgid.y << 4u;
    uint tx = tid2.x;
    uint ty = tid2.y;
    uint i = i0 + ty;
    uint j = j0 + tx;
    bool in_bounds = (i < p.m_a) && (j < p.m_b);

    // Whole-tile early exit for strictly lower-triangular tiles when same_ab != 0.
    if (p.same_ab != 0u && i0 >= j0 + 16u) {
        if (p.filter_mode == 0u && in_bounds) {
            out_score[ulong(i) * ulong(p.m_b) + ulong(j)] = -1.0f;
        }
        return;
    }

    bool active = in_bounds;
    if (active && p.same_ab != 0u && i >= j) {
        active = false;
    }
    if (active && p.has_groups != 0u && groups_a[i] == groups_b[j]) {
        active = false;
    }

    uint na = 0u;
    uint nb = 0u;
    long lower = 0l;
    long upper = 0l;
    if (active) {
        na = n1_a[i];
        nb = n1_b[j];
        if (na > p.n || nb > p.n) {
            active = false;
        } else {
            long n64 = long(p.n);
            long na64 = long(na);
            long nb64 = long(nb);
            long m64 = long(p.min_cell);
            long lb_a = na64 + nb64 + m64 - n64;
            lower = (m64 > lb_a) ? m64 : lb_a;
            long ub_a = na64 - m64;
            long ub_b = nb64 - m64;
            upper = (ub_a < ub_b) ? ub_a : ub_b;
            if (lower > upper || lower < 0l || upper < 0l) {
                active = false;
            }
        }
    }

    threadgroup uint a_sh[256];
    threadgroup uint b_sh[256];
    threadgroup int4 lut_sh_v4[512];
    threadgroup atomic_uint sh_any_active;
    uint tid = (ty << 4u) + tx;

    uint n11 = 0u;
    long y11_acc = 0l;
    garfield_max6_scan_words_sh(
        bits_a, bits_b, lut4, p, i0, j0, p.m_b, tx, ty, tid,
        active, lower, upper, a_sh, b_sh, lut_sh_v4, &sh_any_active, n11, y11_acc
    );

    float out_val = -1.0f;
    if (active) {
        uint c3 = n11;
        uint c2 = na - n11;
        uint c1 = nb - n11;
        uint c0 = p.n - na - nb + n11;

        constexpr float INV_Q_SCALE = 1.0f / 268435456.0f;
        float y11_s = float(y11_acc) * INV_Q_SCALE;
        float ya_s = y1_a[i] * p.inv_scale;
        float yb_s = y1_b[j] * p.inv_scale;
        float tot_s = p.total_y * p.inv_scale;
        float s3 = y11_s;
        float s2 = ya_s - y11_s;
        float s1 = yb_s - y11_s;
        float s0 = tot_s - ya_s - yb_s + y11_s;
        float n_f = float(p.n);
        float best_s = -1.0f;

        uint hits[5] = { c3, c1, c2, c0, c1 + c2 };
        float sums[5] = { s3, s1, s2, s0, s1 + s2 };
        uint n_logic = (p.include_xor != 0u) ? 5u : 4u;
        for (uint g = 0u; g < n_logic; ++g) {
            uint nh = hits[g];
            if (nh > 0u && nh < p.n) {
                float hf = float(nh);
                float mf = float(p.n - nh);
                float centered = sums[g] - (hf / n_f) * tot_s;
                float sc = (centered * centered) * (n_f / (hf * mf));
                if (sc > best_s) {
                    best_s = sc;
                }
            }
        }
        if (best_s >= 0.0f && c0 > 0u && c1 > 0u && c2 > 0u && c3 > 0u) {
            float contrast = s3 / float(c3) - s2 / float(c2) - s1 / float(c1) + s0 / float(c0);
            float inv_cnt = 1.0f / float(c0) + 1.0f / float(c1) + 1.0f / float(c2) + 1.0f / float(c3);
            float dsc = (contrast * contrast) / inv_cnt;
            if (dsc > best_s) {
                best_s = dsc;
            }
        }

        if (best_s >= 0.0f) {
            if (p.scale == 1.0f) {
                out_val = best_s;
            } else {
                float z_out = sqrt(best_s) * p.scale;
                if (z_out > 1.82e19f || !(z_out == z_out)) {
                    out_val = -2.0f;
                } else {
                    float sc_out = z_out * z_out;
                    out_val = (sc_out <= 3.402823466e+38f && sc_out == sc_out) ? sc_out : -2.0f;
                }
            }
        }
    }

    if (p.filter_mode == 0u) {
        if (in_bounds) {
            out_score[ulong(i) * ulong(p.m_b) + ulong(j)] = out_val;
        }
    } else {
        threadgroup atomic_uint sh_counts[2];
        if (tid == 0u) {
            atomic_store_explicit(&sh_counts[0], 0u, memory_order_relaxed);
            atomic_store_explicit(&sh_counts[1], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (in_bounds) {
            if (out_val >= 0.0f) {
                atomic_fetch_add_explicit(&sh_counts[0], 1u, memory_order_relaxed);
                if (out_val >= p.min_score) {
                    uint slot = atomic_fetch_add_explicit(&out_meta[1], 1u, memory_order_relaxed);
                    if (slot < p.max_out) {
                        out_pairs[ulong(slot) * 2ul + 0ul] = i;
                        out_pairs[ulong(slot) * 2ul + 1ul] = j;
                        out_score[slot] = out_val;
                    }
                }
            } else if (out_val < -1.5f) {
                atomic_fetch_add_explicit(&sh_counts[1], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint bs = atomic_load_explicit(&sh_counts[0], memory_order_relaxed);
            uint ba = atomic_load_explicit(&sh_counts[1], memory_order_relaxed);
            if (bs > 0u) atomic_fetch_add_explicit(&out_meta[0], bs, memory_order_relaxed);
            if (ba > 0u) atomic_fetch_add_explicit(&out_meta[2], ba, memory_order_relaxed);
        }
    }
}

kernel void garfield_max6_bitset_blocks_f32(
    device const ulong* bits       [[buffer(0)]],
    device const int*   lut4       [[buffer(1)]],
    device const uint*  n1         [[buffer(2)]],
    device const float* y1         [[buffer(3)]],
    device const uint*  block_list [[buffer(4)]],
    device float*       out_scores [[buffer(5)]],
    constant GarfieldMax6BitsetParams& p [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint2 tid2                     [[thread_position_in_threadgroup]]
) {
    uint blk = tgid.x;
    if (blk >= p.m_b) return;
    uint bi = block_list[ulong(blk) * 2ul + 0ul];
    uint bj = block_list[ulong(blk) * 2ul + 1ul];
    uint i0 = bi << 4u;
    uint j0 = bj << 4u;
    uint tx = tid2.x;
    uint ty = tid2.y;
    uint i = i0 + ty;
    uint j = j0 + tx;
    uint tid = (ty << 4u) + tx;
    bool in_bounds = (i < p.m_a) && (j < p.m_a);
    bool active = in_bounds && (i < j);

    uint na = 0u;
    uint nb = 0u;
    long lower = 0l;
    long upper = 0l;
    if (active) {
        na = n1[i];
        nb = n1[j];
        if (na > p.n || nb > p.n) {
            active = false;
        } else {
            long n64 = long(p.n);
            long na64 = long(na);
            long nb64 = long(nb);
            long m64 = long(p.min_cell);
            long lb_a = na64 + nb64 + m64 - n64;
            lower = (m64 > lb_a) ? m64 : lb_a;
            long ub_a = na64 - m64;
            long ub_b = nb64 - m64;
            upper = (ub_a < ub_b) ? ub_a : ub_b;
            if (lower > upper || lower < 0l || upper < 0l) {
                active = false;
            }
        }
    }

    threadgroup uint a_sh[256];
    threadgroup uint b_sh[256];
    threadgroup int4 lut_sh_v4[512];
    threadgroup atomic_uint sh_any_active;

    uint n11 = 0u;
    long y11_acc = 0l;
    garfield_max6_scan_words_sh(
        bits, bits, lut4, p, i0, j0, p.m_a, tx, ty, tid,
        active, lower, upper, a_sh, b_sh, lut_sh_v4, &sh_any_active, n11, y11_acc
    );

    float out_val = -1.0f;
    if (active) {
        uint c3 = n11;
        uint c2 = na - n11;
        uint c1 = nb - n11;
        uint c0 = p.n - na - nb + n11;

        constexpr float INV_Q_SCALE = 1.0f / 268435456.0f;
        float y11_s = float(y11_acc) * INV_Q_SCALE;
        float ya_s = y1[i] * p.inv_scale;
        float yb_s = y1[j] * p.inv_scale;
        float tot_s = p.total_y * p.inv_scale;
        float s3 = y11_s;
        float s2 = ya_s - y11_s;
        float s1 = yb_s - y11_s;
        float s0 = tot_s - ya_s - yb_s + y11_s;
        float n_f = float(p.n);
        float best_s = -1.0f;

        uint hits[5] = { c3, c1, c2, c0, c1 + c2 };
        float sums[5] = { s3, s1, s2, s0, s1 + s2 };
        uint n_logic = (p.include_xor != 0u) ? 5u : 4u;
        for (uint g = 0u; g < n_logic; ++g) {
            uint nh = hits[g];
            if (nh > 0u && nh < p.n) {
                float hf = float(nh);
                float mf = float(p.n - nh);
                float centered = sums[g] - (hf / n_f) * tot_s;
                float sc = (centered * centered) * (n_f / (hf * mf));
                if (sc > best_s) {
                    best_s = sc;
                }
            }
        }
        if (best_s >= 0.0f && c0 > 0u && c1 > 0u && c2 > 0u && c3 > 0u) {
            float contrast = s3 / float(c3) - s2 / float(c2) - s1 / float(c1) + s0 / float(c0);
            float inv_cnt = 1.0f / float(c0) + 1.0f / float(c1) + 1.0f / float(c2) + 1.0f / float(c3);
            float dsc = (contrast * contrast) / inv_cnt;
            if (dsc > best_s) {
                best_s = dsc;
            }
        }

        if (best_s >= 0.0f) {
            if (p.scale == 1.0f) {
                out_val = best_s;
            } else {
                float z_out = sqrt(best_s) * p.scale;
                if (z_out > 1.82e19f || !(z_out == z_out)) {
                    out_val = -2.0f;
                } else {
                    float sc_out = z_out * z_out;
                    out_val = (sc_out <= 3.402823466e+38f && sc_out == sc_out) ? sc_out : -2.0f;
                }
            }
        }
    }
    out_scores[ulong(blk) * 256ul + ulong(ty) * 16ul + ulong(tx)] = out_val;
}

struct GarfieldBlockSummary {
    float max1_score;
    float max2_score;
    ushort max1_cell;
    ushort scored_count;
    uint anomaly;
    ushort valid_rows[16];
};

static inline float garfield_score_pair_f32(
    uint n11,
    long y11_acc,
    uint na,
    uint nb,
    float ya,
    float yb,
    constant GarfieldMax6BitsetParams& p
) {
    uint c3 = n11;
    uint c2 = na - n11;
    uint c1 = nb - n11;
    uint c0 = p.n - na - nb + n11;

    constexpr float INV_Q_SCALE = 1.0f / 268435456.0f;
    float y11_s = float(y11_acc) * INV_Q_SCALE;
    float ya_s = ya * p.inv_scale;
    float yb_s = yb * p.inv_scale;
    float tot_s = p.total_y * p.inv_scale;
    float s3 = y11_s;
    float s2 = ya_s - y11_s;
    float s1 = yb_s - y11_s;
    float s0 = tot_s - ya_s - yb_s + y11_s;
    float n_f = float(p.n);
    float best_s = -1.0f;

    uint hits[5] = { c3, c1, c2, c0, c1 + c2 };
    float sums[5] = { s3, s1, s2, s0, s1 + s2 };
    uint n_logic = (p.include_xor != 0u) ? 5u : 4u;
    for (uint g = 0u; g < n_logic; ++g) {
        uint nh = hits[g];
        if (nh > 0u && nh < p.n) {
            float hf = float(nh);
            float mf = float(p.n - nh);
            float centered = sums[g] - (hf / n_f) * tot_s;
            float sc = (centered * centered) * (n_f / (hf * mf));
            if (sc > best_s) {
                best_s = sc;
            }
        }
    }
    if (best_s >= 0.0f && c0 > 0u && c1 > 0u && c2 > 0u && c3 > 0u) {
        float contrast = s3 / float(c3) - s2 / float(c2) - s1 / float(c1) + s0 / float(c0);
        float inv_cnt = 1.0f / float(c0) + 1.0f / float(c1) + 1.0f / float(c2) + 1.0f / float(c3);
        float dsc = (contrast * contrast) / inv_cnt;
        if (dsc > best_s) {
            best_s = dsc;
        }
    }

    if (best_s < 0.0f) {
        return -1.0f;
    }
    if (p.scale == 1.0f) {
        return best_s;
    }
    float z_out = sqrt(best_s) * p.scale;
    bool z_fin = (as_type<uint>(z_out) & 0x7F800000u) != 0x7F800000u;
    if (!z_fin || z_out > 1.82e19f) {
        return -2.0f;
    }
    float sc_out = z_out * z_out;
    bool sc_fin = (as_type<uint>(sc_out) & 0x7F800000u) != 0x7F800000u;
    return sc_fin ? sc_out : -2.0f;
}

static inline bool garfield_init_pair_bounds(
    bool active,
    uint na,
    uint nb,
    uint n,
    uint min_cell,
    thread uint& lo_out,
    thread uint& up_out
) {
    lo_out = 0u;
    up_out = 0u;
    if (!active || na > n || nb > n) {
        return false;
    }
    long n64 = long(n);
    long na64 = long(na);
    long nb64 = long(nb);
    long m64 = long(min_cell);
    long lb_a = na64 + nb64 + m64 - n64;
    long lower = (m64 > lb_a) ? m64 : lb_a;
    long ub_a = na64 - m64;
    long ub_b = nb64 - m64;
    long upper = (ub_a < ub_b) ? ub_a : ub_b;
    if (lower > upper || lower < 0l || upper < 0l) {
        return false;
    }
    lo_out = uint(lower);
    up_out = uint(upper);
    return true;
}

static inline void garfield_merge_cell_top2(
    float val,
    ushort cell_id,
    thread float& m1,
    thread float& m2,
    thread ushort& c1,
    thread uchar& anom,
    thread bool& is_valid_out
) {
    bool fin = (as_type<uint>(val) & 0x7F800000u) != 0x7F800000u;
    bool valid = fin && (val >= 0.0f);
    is_valid_out = valid;
    if (valid) {
        if (val > m1) {
            m2 = m1;
            m1 = val;
            c1 = cell_id;
        } else if (val == m1) {
            m2 = m1;
            if (cell_id < c1) {
                c1 = cell_id;
            }
        } else if (val > m2) {
            m2 = val;
        }
    } else if (val != -1.0f) {
        anom = uchar(1u);
    }
}

kernel void garfield_max6_bitset_blocks_reduce_f32(
    device const ulong*          bits          [[buffer(0)]],
    device const int*            lut4          [[buffer(1)]],
    device const uint*           n1            [[buffer(2)]],
    device const float*          y1            [[buffer(3)]],
    device const uint*           block_list    [[buffer(4)]],
    device GarfieldBlockSummary* out_summaries [[buffer(5)]],
    constant GarfieldMax6BitsetParams& p       [[buffer(6)]],
    uint2 tgid                                 [[threadgroup_position_in_grid]],
    uint2 tid2                                 [[thread_position_in_threadgroup]],
    uint simd_id                               [[simdgroup_index_in_threadgroup]],
    uint lane                                  [[thread_index_in_simdgroup]],
    uint simds_per_tg                          [[simdgroups_per_threadgroup]]
) {
    // 8x8 threadgroup (64 threads = 2 SIMD groups): 2x2 pair reuse + 4-bit LUT.
    // Total threadgroup memory = 0.5 KB (a_sh) + 0.5 KB (b_sh) + 4.0 KB (lut_sh/reduce) = 5.0 KB,
    // maximizing resident threadgroup occupancy while scanning 4 u64 words (256 samples) per chunk.
    uint blk = tgid.x;
    if (blk >= p.m_b) return;
    uint bi = block_list[ulong(blk) * 2ul + 0ul];
    uint bj = block_list[ulong(blk) * 2ul + 1ul];
    uint i0 = bi << 4u;
    uint j0 = bj << 4u;
    uint tx = tid2.x;
    uint ty = tid2.y;
    uint tid = (ty << 3u) | tx;

    uint r0 = ty << 1u;
    uint r1 = r0 | 1u;
    uint c0 = tx << 1u;
    uint c1 = c0 | 1u;
    uint gr_i0 = i0 + r0;
    uint gr_i1 = i0 + r1;
    uint gr_j0 = j0 + c0;
    uint gr_j1 = j0 + c1;

    bool in_i0 = (gr_i0 < p.m_a);
    bool in_i1 = (gr_i1 < p.m_a);
    bool in_j0 = (gr_j0 < p.m_a);
    bool in_j1 = (gr_j1 < p.m_a);

    uint na0 = in_i0 ? n1[gr_i0] : 0u;
    uint na1 = in_i1 ? n1[gr_i1] : 0u;
    uint nb0 = in_j0 ? n1[gr_j0] : 0u;
    uint nb1 = in_j1 ? n1[gr_j1] : 0u;

    uint lo00, up00, lo01, up01, lo10, up10, lo11, up11;
    bool act00 = garfield_init_pair_bounds(in_i0 && in_j0 && (gr_i0 < gr_j0), na0, nb0, p.n, p.min_cell, lo00, up00);
    bool act01 = garfield_init_pair_bounds(in_i0 && in_j1 && (gr_i0 < gr_j1), na0, nb1, p.n, p.min_cell, lo01, up01);
    bool act10 = garfield_init_pair_bounds(in_i1 && in_j0 && (gr_i1 < gr_j0), na1, nb0, p.n, p.min_cell, lo10, up10);
    bool act11 = garfield_init_pair_bounds(in_i1 && in_j1 && (gr_i1 < gr_j1), na1, nb1, p.n, p.min_cell, lo11, up11);
    bool any_act = act00 || act01 || act10 || act11;

    constexpr uint CHUNK_WORDS = 4u;

    threadgroup uint2 a_sh_v2[64];
    threadgroup uint2 b_sh_v2[64];
    threadgroup int4  lut_sh_v4[256];

    threadgroup uint* a_sh = reinterpret_cast<threadgroup uint*>(a_sh_v2);
    threadgroup uint* b_sh = reinterpret_cast<threadgroup uint*>(b_sh_v2);
    threadgroup const int* lut_sh = reinterpret_cast<threadgroup const int*>(lut_sh_v4);
    threadgroup uint* red_base = reinterpret_cast<threadgroup uint*>(lut_sh_v4);

    uint n11_00 = 0u, n11_01 = 0u, n11_10 = 0u, n11_11 = 0u;
    long y11_00 = 0l, y11_01 = 0l, y11_10 = 0l, y11_11 = 0l;
    bool same_block = (bi == bj);

    if (p.min_cell > 0u) {
        // Pass 1: popcount-only min_cell gate in 4-word (256-sample) 32-bit chunks.
        for (uint w0 = 0u; w0 < p.needed_words; w0 += CHUNK_WORDS) {
            uint cw = min(CHUNK_WORDS, p.needed_words - w0);
            uint total_elems = cw << 4u;
            if (tid < total_elems) {
                uint r = (cw == CHUNK_WORDS) ? (tid >> 2u) : (tid / cw);
                uint w = (cw == CHUNK_WORDS) ? (tid & 3u) : (tid - r * cw);
                uint gw = w0 + w;
                ulong mask = (gw + 1u == p.needed_words) ? p.tail_mask : ~0ul;
                uint ga = i0 + r;
                ulong va = (ga < p.m_a)
                    ? (bits[ulong(ga) * ulong(p.row_words) + ulong(gw)] & mask)
                    : 0ul;
                ulong vb = same_block
                    ? va
                    : (((j0 + r) < p.m_a)
                        ? (bits[ulong(j0 + r) * ulong(p.row_words) + ulong(gw)] & mask)
                        : 0ul);
                uint u0 = w << 1u;
                a_sh[(u0 << 4u) | r] = uint(va);
                a_sh[((u0 + 1u) << 4u) | r] = uint(va >> 32u);
                b_sh[(u0 << 4u) | r] = uint(vb);
                b_sh[((u0 + 1u) << 4u) | r] = uint(vb >> 32u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (any_act) {
                uint cu = cw << 1u;
                for (uint u = 0u; u < cu; ++u) {
                    uint2 av = a_sh_v2[(u << 3u) | ty];
                    uint2 bv = b_sh_v2[(u << 3u) | tx];
                    n11_00 += popcount(av.x & bv.x);
                    n11_01 += popcount(av.x & bv.y);
                    n11_10 += popcount(av.y & bv.x);
                    n11_11 += popcount(av.y & bv.y);
                }
                uint processed = (w0 + cw) << 6u;
                uint rem = (processed < p.n) ? (p.n - processed) : 0u;
                if (act00 && (n11_00 > up00 || ulong(n11_00) + ulong(rem) < ulong(lo00))) act00 = false;
                if (act01 && (n11_01 > up01 || ulong(n11_01) + ulong(rem) < ulong(lo01))) act01 = false;
                if (act10 && (n11_10 > up10 || ulong(n11_10) + ulong(rem) < ulong(lo10))) act10 = false;
                if (act11 && (n11_11 > up11 || ulong(n11_11) + ulong(rem) < ulong(lo11))) act11 = false;
                any_act = act00 || act01 || act10 || act11;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (act00 && (n11_00 < lo00 || n11_00 > up00)) act00 = false;
        if (act01 && (n11_01 < lo01 || n11_01 > up01)) act01 = false;
        if (act10 && (n11_10 < lo10 || n11_10 > up10)) act10 = false;
        if (act11 && (n11_11 < lo11 || n11_11 > up11)) act11 = false;
        any_act = act00 || act01 || act10 || act11;

        // Lock-free SIMD-group reduction for block activity (reusing red_base[0..simds_per_tg-1]).
        bool sg_act = simd_any(any_act);
        if (lane == 0u) {
            red_base[simd_id] = sg_act ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool block_active = false;
        for (uint s = 0u; s < simds_per_tg; ++s) {
            block_active = block_active || (red_base[s] != 0u);
        }

        // Pass 2: skip completely if no pair in this 16x16 block passed min_cell.
        if (block_active) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint w0 = 0u; w0 < p.needed_words; w0 += CHUNK_WORDS) {
                uint cw = min(CHUNK_WORDS, p.needed_words - w0);
                uint total_elems = cw << 4u;
                if (tid < total_elems) {
                    uint r = (cw == CHUNK_WORDS) ? (tid >> 2u) : (tid / cw);
                    uint w = (cw == CHUNK_WORDS) ? (tid & 3u) : (tid - r * cw);
                    uint gw = w0 + w;
                    ulong mask = (gw + 1u == p.needed_words) ? p.tail_mask : ~0ul;
                    uint ga = i0 + r;
                    ulong va = (ga < p.m_a)
                        ? (bits[ulong(ga) * ulong(p.row_words) + ulong(gw)] & mask)
                        : 0ul;
                    ulong vb = same_block
                        ? va
                        : (((j0 + r) < p.m_a)
                            ? (bits[ulong(j0 + r) * ulong(p.row_words) + ulong(gw)] & mask)
                            : 0ul);
                    uint u0 = w << 1u;
                    a_sh[(u0 << 4u) | r] = uint(va);
                    a_sh[((u0 + 1u) << 4u) | r] = uint(va >> 32u);
                    b_sh[(u0 << 4u) | r] = uint(vb);
                    b_sh[((u0 + 1u) << 4u) | r] = uint(vb >> 32u);
                }
                device const int4* lut4_src =
                    reinterpret_cast<device const int4*>(lut4 + (ulong(w0) << 8u));
                uint n_v4 = cw << 6u;
                for (uint idx = tid; idx < n_v4; idx += 64u) {
                    lut_sh_v4[idx] = lut4_src[idx];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (any_act) {
                    uint cu = cw << 1u;
                    for (uint u = 0u; u < cu; ++u) {
                        uint2 av = a_sh_v2[(u << 3u) | ty];
                        uint2 bv = b_sh_v2[(u << 3u) | tx];
                        uint lut_base = u << 7u;
                        if (act00) {
                            uint inter = av.x & bv.x;
                            if (inter != 0u) y11_00 += garfield_accum_u32_lut4_sh_half(inter, lut_base, lut_sh);
                        }
                        if (act01) {
                            uint inter = av.x & bv.y;
                            if (inter != 0u) y11_01 += garfield_accum_u32_lut4_sh_half(inter, lut_base, lut_sh);
                        }
                        if (act10) {
                            uint inter = av.y & bv.x;
                            if (inter != 0u) y11_10 += garfield_accum_u32_lut4_sh_half(inter, lut_base, lut_sh);
                        }
                        if (act11) {
                            uint inter = av.y & bv.y;
                            if (inter != 0u) y11_11 += garfield_accum_u32_lut4_sh_half(inter, lut_base, lut_sh);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        // Single fused pass when min_cell == 0.
        for (uint w0 = 0u; w0 < p.needed_words; w0 += CHUNK_WORDS) {
            uint cw = min(CHUNK_WORDS, p.needed_words - w0);
            uint total_elems = cw << 4u;
            if (tid < total_elems) {
                uint r = (cw == CHUNK_WORDS) ? (tid >> 2u) : (tid / cw);
                uint w = (cw == CHUNK_WORDS) ? (tid & 3u) : (tid - r * cw);
                uint gw = w0 + w;
                ulong mask = (gw + 1u == p.needed_words) ? p.tail_mask : ~0ul;
                uint ga = i0 + r;
                ulong va = (ga < p.m_a)
                    ? (bits[ulong(ga) * ulong(p.row_words) + ulong(gw)] & mask)
                    : 0ul;
                ulong vb = same_block
                    ? va
                    : (((j0 + r) < p.m_a)
                        ? (bits[ulong(j0 + r) * ulong(p.row_words) + ulong(gw)] & mask)
                        : 0ul);
                uint u0 = w << 1u;
                a_sh[(u0 << 4u) | r] = uint(va);
                a_sh[((u0 + 1u) << 4u) | r] = uint(va >> 32u);
                b_sh[(u0 << 4u) | r] = uint(vb);
                b_sh[((u0 + 1u) << 4u) | r] = uint(vb >> 32u);
            }
            device const int4* lut4_src =
                reinterpret_cast<device const int4*>(lut4 + (ulong(w0) << 8u));
            uint n_v4 = cw << 6u;
            for (uint idx = tid; idx < n_v4; idx += 64u) {
                lut_sh_v4[idx] = lut4_src[idx];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (any_act) {
                uint cu = cw << 1u;
                for (uint u = 0u; u < cu; ++u) {
                    uint2 av = a_sh_v2[(u << 3u) | ty];
                    uint2 bv = b_sh_v2[(u << 3u) | tx];
                    uint lut_base = u << 7u;
                    if (act00) {
                        uint inter = av.x & bv.x;
                        if (inter != 0u) {
                            n11_00 += popcount(inter);
                            y11_00 += garfield_accum_u32_lut4_sh_half(inter, lut_base, lut_sh);
                        }
                    }
                    if (act01) {
                        uint inter = av.x & bv.y;
                        if (inter != 0u) {
                            n11_01 += popcount(inter);
                            y11_01 += garfield_accum_u32_lut4_sh_half(inter, lut_base, lut_sh);
                        }
                    }
                    if (act10) {
                        uint inter = av.y & bv.x;
                        if (inter != 0u) {
                            n11_10 += popcount(inter);
                            y11_10 += garfield_accum_u32_lut4_sh_half(inter, lut_base, lut_sh);
                        }
                    }
                    if (act11) {
                        uint inter = av.y & bv.y;
                        if (inter != 0u) {
                            n11_11 += popcount(inter);
                            y11_11 += garfield_accum_u32_lut4_sh_half(inter, lut_base, lut_sh);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    float ya0 = (act00 || act01) ? y1[gr_i0] : 0.0f;
    float ya1 = (act10 || act11) ? y1[gr_i1] : 0.0f;
    float yb0 = (act00 || act10) ? y1[gr_j0] : 0.0f;
    float yb1 = (act01 || act11) ? y1[gr_j1] : 0.0f;

    float v00 = act00 ? garfield_score_pair_f32(n11_00, y11_00, na0, nb0, ya0, yb0, p) : -1.0f;
    float v01 = act01 ? garfield_score_pair_f32(n11_01, y11_01, na0, nb1, ya0, yb1, p) : -1.0f;
    float v10 = act10 ? garfield_score_pair_f32(n11_10, y11_10, na1, nb0, ya1, yb0, p) : -1.0f;
    float v11 = act11 ? garfield_score_pair_f32(n11_11, y11_11, na1, nb1, ya1, yb1, p) : -1.0f;

    float loc_m1 = -1.0f;
    float loc_m2 = -1.0f;
    ushort loc_c1 = ushort(0xFFFFu);
    uchar loc_anom = uchar(0u);
    bool ok00 = false, ok01 = false, ok10 = false, ok11 = false;

    garfield_merge_cell_top2(v00, ushort((r0 << 4u) | c0), loc_m1, loc_m2, loc_c1, loc_anom, ok00);
    garfield_merge_cell_top2(v01, ushort((r0 << 4u) | c1), loc_m1, loc_m2, loc_c1, loc_anom, ok01);
    garfield_merge_cell_top2(v10, ushort((r1 << 4u) | c0), loc_m1, loc_m2, loc_c1, loc_anom, ok10);
    garfield_merge_cell_top2(v11, ushort((r1 << 4u) | c1), loc_m1, loc_m2, loc_c1, loc_anom, ok11);

    uint row0_bits = (ok00 ? (1u << c0) : 0u) | (ok01 ? (1u << c1) : 0u);
    uint row1_bits = (ok10 ? (1u << c0) : 0u) | (ok11 ? (1u << c1) : 0u);

    // Reuse lut_sh_v4 (4 KB) for final block reduction (768 B) to keep total SRAM at 5.0 KB.
    threadgroup float* sh_max1 = reinterpret_cast<threadgroup float*>(red_base + 0u);
    threadgroup float* sh_max2 = reinterpret_cast<threadgroup float*>(red_base + 64u);
    threadgroup ushort* sh_cell1 = reinterpret_cast<threadgroup ushort*>(red_base + 128u);
    threadgroup uchar* sh_anom = reinterpret_cast<threadgroup uchar*>(red_base + 160u);
    threadgroup atomic_uint* sh_vrows =
        reinterpret_cast<threadgroup atomic_uint*>(red_base + 176u);

    if (tid < 16u) {
        atomic_store_explicit(&sh_vrows[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row0_bits != 0u) {
        atomic_fetch_or_explicit(&sh_vrows[r0], row0_bits, memory_order_relaxed);
    }
    if (row1_bits != 0u) {
        atomic_fetch_or_explicit(&sh_vrows[r1], row1_bits, memory_order_relaxed);
    }
    sh_max1[tid] = loc_m1;
    sh_max2[tid] = loc_m2;
    sh_cell1[tid] = loc_c1;
    sh_anom[tid] = loc_anom;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            float a1 = sh_max1[tid];
            float a2 = sh_max2[tid];
            float b1 = sh_max1[tid + stride];
            float b2 = sh_max2[tid + stride];
            ushort b1_c = sh_cell1[tid + stride];
            if (b1 > a1) {
                sh_max2[tid] = (a1 > b2) ? a1 : b2;
                sh_max1[tid] = b1;
                sh_cell1[tid] = b1_c;
            } else if (b1 == a1 && a1 >= 0.0f) {
                sh_max2[tid] = a1;
                if (b1_c < sh_cell1[tid]) {
                    sh_cell1[tid] = b1_c;
                }
            } else {
                sh_max2[tid] = (b1 > a2) ? b1 : a2;
            }
            sh_anom[tid] |= sh_anom[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 16u) {
        out_summaries[blk].valid_rows[tid] =
            ushort(atomic_load_explicit(&sh_vrows[tid], memory_order_relaxed));
    }
    if (tid == 0u) {
        uint cnt = 0u;
        for (uint r = 0u; r < 16u; ++r) {
            cnt += popcount(atomic_load_explicit(&sh_vrows[r], memory_order_relaxed));
        }
        out_summaries[blk].max1_score = sh_max1[0];
        out_summaries[blk].max2_score = sh_max2[0];
        out_summaries[blk].max1_cell = sh_cell1[0];
        out_summaries[blk].scored_count = ushort(cnt);
        out_summaries[blk].anomaly = uint(sh_anom[0]);
    }
}
