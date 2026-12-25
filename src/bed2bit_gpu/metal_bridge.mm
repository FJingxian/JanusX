#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <dispatch/dispatch.h>
#include <mach/mach.h>
#include <mutex>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

struct BedGemmParams {
    uint32_t M;
    uint32_t N;
    uint32_t bytes_per_snp;
    uint32_t padded_n;
    uint32_t K;
    uint32_t K_pad;
    uint32_t K_out_stride;
    uint32_t use_row_indices;
    uint32_t n_strips;
    uint32_t strip_rows;
};

void write_err(char* buf, size_t cap, const std::string& msg) {
    if (!buf || cap == 0) return;
    size_t n = std::min(cap - 1, msg.size());
    std::memcpy(buf, msg.data(), n);
    buf[n] = '\0';
}

bool ztz_stage_timing_enabled() {
    static const bool enabled = []() {
        const char* raw = std::getenv("JX_METAL_ZTZ_TIMING");
        if (!raw || raw[0] == '\0') return false;
        return raw[0] == '1' || raw[0] == 't' || raw[0] == 'T' || raw[0] == 'y' || raw[0] == 'Y';
    }();
    return enabled;
}

// 0 = off, 1 = summary at exit, 2 = verbose per-launch + summary at exit.
int imp_phase_baum_profile_mode() {
    static const int mode = []() {
        const char* raw = std::getenv("JANUSX_IMP_METAL_PB_PROFILE");
        if (raw && raw[0] != '\0') {
            if (std::strcmp(raw, "verbose") == 0 || std::strcmp(raw, "2") == 0) return 2;
            if (raw[0] == '0' || raw[0] == 'f' || raw[0] == 'F' || raw[0] == 'n' || raw[0] == 'N') return 0;
            return 1;
        }
        const char* phase_prof = std::getenv("JANUSX_IMP_PHASE_PROFILE");
        if (phase_prof && phase_prof[0] != '\0' && phase_prof[0] != '0') {
            return 1;
        }
        return 0;
    }();
    return mode;
}

struct MetalImpPbProfileAgg {
    std::mutex mu;
    uint64_t launches = 0;
    uint64_t samples = 0;
    uint64_t single_samples = 0;
    uint64_t three_samples = 0;
    uint64_t panel_bytes = 0;
    uint64_t beta_bytes = 0;
    uint64_t out_bytes = 0;
    double stage_s = 0.0;
    double encode_s = 0.0;
    double wait_s = 0.0;
    double gpu_exec_s = 0.0;
    double copy_out_s = 0.0;

    void record(
        uint32_t n_samples,
        uint32_t n_single,
        uint32_t n_three,
        size_t p_bytes,
        size_t b_bytes,
        size_t o_bytes,
        double st_s,
        double enc_s,
        double w_s,
        double gpu_s,
        double co_s
    ) {
        std::lock_guard<std::mutex> g(mu);
        launches += 1;
        samples += n_samples;
        single_samples += n_single;
        three_samples += n_three;
        panel_bytes += p_bytes;
        beta_bytes += b_bytes;
        out_bytes += o_bytes;
        stage_s += st_s;
        encode_s += enc_s;
        wait_s += w_s;
        gpu_exec_s += gpu_s;
        copy_out_s += co_s;
    }

    ~MetalImpPbProfileAgg() {
        if (launches == 0) return;
        const double dispatch_overhead_s = std::max(0.0, wait_s - gpu_exec_s);
        const double total_s = stage_s + encode_s + wait_s + copy_out_s;
        std::fprintf(
            stderr,
            "JANUSX_IMP_METAL_PB_PROFILE launches=%llu samples=%llu single=%llu three=%llu stage_s=%.6f encode_s=%.6f wait_s=%.6f gpu_exec_s=%.6f dispatch_overhead_s=%.6f copy_out_s=%.6f total_s=%.6f panel_mb=%.2f beta_mb=%.2f out_mb=%.2f\n",
            static_cast<unsigned long long>(launches),
            static_cast<unsigned long long>(samples),
            static_cast<unsigned long long>(single_samples),
            static_cast<unsigned long long>(three_samples),
            stage_s,
            encode_s,
            wait_s,
            gpu_exec_s,
            dispatch_overhead_s,
            copy_out_s,
            total_s,
            static_cast<double>(panel_bytes) / (1024.0 * 1024.0),
            static_cast<double>(beta_bytes) / (1024.0 * 1024.0),
            static_cast<double>(out_bytes) / (1024.0 * 1024.0)
        );
    }
};

MetalImpPbProfileAgg& metal_imp_pb_profile_agg() {
    static MetalImpPbProfileAgg agg;
    return agg;
}

bool garfield_stage_profile_enabled() {
    static const bool enabled = []() {
        const char* raw = std::getenv("JX_GARFIELD_STAGE_PROFILE");
        if (!raw || raw[0] == '\0') return false;
        return raw[0] == '1' || raw[0] == 't' || raw[0] == 'T' || raw[0] == 'y' || raw[0] == 'Y';
    }();
    return enabled;
}

bool fvlmm_gpu_gemm_enabled() {
    static const bool enabled = []() {
        const char* raw = std::getenv("JX_FVLMM_GPU_GEMM");
        if (!raw || raw[0] == '\0') return true;
        return !(raw[0] == '0' || raw[0] == 'f' || raw[0] == 'F' || raw[0] == 'n' || raw[0] == 'N');
    }();
    return enabled;
}

static bool large_k_gemm_enabled() {
    static const bool enabled = []() {
        const char* raw = std::getenv("JX_BED2BIT_LARGE_K_GEMM");
        if (!raw || raw[0] == '\0') return true;
        return !(raw[0] == '0' || raw[0] == 'f' || raw[0] == 'F' || raw[0] == 'n' || raw[0] == 'N');
    }();
    return enabled;
}

static uint32_t large_k_gemm_threshold() {
    static const uint32_t thr = []() {
        const char* raw = std::getenv("JX_BED2BIT_LARGE_K_THRESHOLD");
        if (!raw || raw[0] == '\0') return 32u;
        char* end = nullptr;
        unsigned long v = std::strtoul(raw, &end, 10);
        if (end == raw || v == 0ul) return 32u;
        return static_cast<uint32_t>(std::min<unsigned long>(v, 1048576ul));
    }();
    return thr;
}

struct BedUnpackIndexedParams {
    uint32_t M;
    uint32_t N;
    uint32_t bytes_per_snp;
    uint32_t row_stride;
    uint32_t row_offset;
    uint32_t use_row_indices;
};

struct BedPanelRowSumSqParams {
    uint32_t M;
    uint32_t K;
    uint32_t row_stride;
    uint32_t out_offset;
};

uint32_t choose_k_tile(uint32_t k) {
    if (k <= 1u) return 1u;
    if (k <= 8u) return 8u;
    if (k <= 16u) return 16u;
    return 32u;
}

uint32_t choose_n_strips(uint32_t m_rows, uint32_t padded_n, uint32_t k_pad) {
    uint32_t strips = 1u;
    if (m_rows >= 8192u) strips = 64u;
    else if (m_rows >= 2048u) strips = 32u;
    else if (m_rows >= 512u) strips = 16u;
    else if (m_rows >= 128u) strips = 8u;
    // Cap buf_partials (n_strips * padded_n * k_pad * 4B) to 256 MiB so large-N
    // workloads (e.g. N=500k) do not exhaust GPU VRAM budget and trigger streaming.
    constexpr uint64_t MAX_PARTIALS_BYTES = 256ull * 1024ull * 1024ull;
    const uint64_t per_strip_bytes =
        static_cast<uint64_t>(padded_n) * static_cast<uint64_t>(std::max(1u, k_pad)) * sizeof(float);
    if (per_strip_bytes > 0u) {
        uint64_t cap = MAX_PARTIALS_BYTES / per_strip_bytes;
        if (cap < 1u) cap = 1u;
        if (static_cast<uint64_t>(strips) > cap) {
            strips = static_cast<uint32_t>(cap);
        }
    }
    return std::max(1u, strips);
}

uint32_t round_up_u32(uint32_t x, uint32_t align) {
    return ((x + align - 1u) / align) * align;
}

bool ensure_shared_buffer(
    id<MTLDevice> device,
    id<MTLBuffer> __strong & buf,
    size_t& cap_bytes,
    size_t need_bytes,
    char* err_buf,
    size_t err_cap
) {
    size_t alloc_bytes = std::max<size_t>(need_bytes, 64u);
    if (buf != nil && cap_bytes >= alloc_bytes && [buf storageMode] == MTLStorageModeShared) {
        return true;
    }
    // Grow with slight headroom to avoid churn across variable-sized chunks.
    size_t grown = std::max(alloc_bytes, cap_bytes + (cap_bytes >> 2));
    id<MTLBuffer> next = [device newBufferWithLength:grown options:MTLResourceStorageModeShared];
    if (next == nil) {
        write_err(err_buf, err_cap, "Metal failed to allocate shared staging buffer");
        return false;
    }
    buf = next;
    cap_bytes = grown;
    return true;
}

bool ensure_private_buffer(
    id<MTLDevice> device,
    id<MTLBuffer> __strong & buf,
    size_t& cap_bytes,
    size_t need_bytes,
    char* err_buf,
    size_t err_cap
) {
    size_t alloc_bytes = std::max<size_t>(need_bytes, 64u);
    if (buf != nil && cap_bytes >= alloc_bytes && [buf storageMode] == MTLStorageModePrivate) {
        return true;
    }
    size_t grown = std::max(alloc_bytes, cap_bytes + (cap_bytes >> 2));
    id<MTLBuffer> next = [device newBufferWithLength:grown options:MTLResourceStorageModePrivate];
    if (next == nil) {
        write_err(err_buf, err_cap, "Metal failed to allocate private scratch buffer");
        return false;
    }
    buf = next;
    cap_bytes = grown;
    return true;
}

// Strict IEEE-754 (fastMathEnabled = NO) MSL kernel for dense grm_int pair reductions.
// Uses exact double-float (Knuth TwoSum) accumulation so q_cell / a01 / u0 / u1 / w11 / c11 / d11
// preserve ~48-bit precision before host native FP64 2x2 FWL scoring.
static const char* const kMetalGrmIntPairsMsl = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct MetalGrmIntPairsParams {
    ulong last_mask;
    uint n;
    uint words;
    uint ep_count;
    uint n_pairs;
    uint smin_stride;
    uint simds_per_tg;
};

struct MetalGrmIntPairReduced {
    float2 q_cell;
    float2 a01_lr;
    float2 a01_rl;
    float2 u0;
    float2 u1;
    float2 w11_z_ones;
    float2 c11;
    float2 d11;
    uint chosen;
    uint _pad;
};

inline float2 df_two_sum(float a, float b) {
    float s = a + b;
    float bb = s - a;
    float e = (a - (s - bb)) + (b - bb);
    return float2(s, e);
}

inline float2 df_quick_two_sum(float a, float b) {
    float s = a + b;
    float e = b - (s - a);
    return float2(s, e);
}

inline float2 df_add(float2 a, float2 b) {
    float2 s = df_two_sum(a.x, b.x);
    float2 t = df_two_sum(a.y, b.y);
    s.y += t.x;
    s = df_quick_two_sum(s.x, s.y);
    s.y += t.y;
    return df_quick_two_sum(s.x, s.y);
}

inline float2 simd_df_sum(float2 v) {
    for (ushort offset = 16; offset > 0; offset >>= 1) {
        float hi = simd_shuffle_down(v.x, offset);
        float lo = simd_shuffle_down(v.y, offset);
        v = df_add(v, float2(hi, lo));
    }
    return v;
}

inline uint popcnt64(ulong x) {
    return popcount(uint(x)) + popcount(uint(x >> 32));
}

kernel void grm_int_score_pairs_simd(
    device const float2* pc_df [[buffer(0)]],
    device const float2* z_df [[buffer(1)]],
    device const float2* py_df [[buffer(2)]],
    device const float2* mdiag_df [[buffer(3)]],
    device const float2* z_ones_df [[buffer(4)]],
    device const ulong* ep_bits [[buffer(5)]],
    device const uint* support [[buffer(6)]],
    device const uint* pairs_ij [[buffer(7)]],
    device MetalGrmIntPairReduced* out_pairs [[buffer(8)]],
    constant MetalGrmIntPairsParams& params [[buffer(9)]],
    threadgroup ushort* tg_smin [[threadgroup(0)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint pair_idx = tg_id * params.simds_per_tg + simd_id;
    if (pair_idx >= params.n_pairs) {
        return;
    }
    const uint ei = pairs_ij[pair_idx * 2u + 0u];
    const uint ej = pairs_ij[pair_idx * 2u + 1u];
    if (ei >= params.ep_count || ej >= params.ep_count) {
        if (lane == 0u) {
            out_pairs[pair_idx].chosen = 0xffffffffu;
            out_pairs[pair_idx]._pad = 0u;
        }
        return;
    }

    const uint n = params.n;
    const uint words = params.words;
    const ulong last_mask = params.last_mask;
    const uint half_n = n >> 1u;

    device const ulong* bits_i = ep_bits + ulong(ei) * ulong(words);
    device const ulong* bits_j = ep_bits + ulong(ej) * ulong(words);
    device const float2* zi = z_df + ulong(ei) * ulong(n);
    device const float2* zj = z_df + ulong(ej) * ulong(n);
    const uint s0 = support[ei];
    const uint s1 = support[ej];

    // 1. Compute n11 across all 32 lanes and select smallest 4-cell S_min (|S_min| <= n/4).
    uint n11_part = 0u;
    for (uint w = lane; w < words; w += 32u) {
        ulong inter = bits_i[w] & bits_j[w];
        if (w + 1u == words) inter &= last_mask;
        n11_part += popcnt64(inter);
    }
    const uint n11 = simd_sum(n11_part);

    const uint c0 = n + n11 - s0 - s1;
    const uint c1 = s1 - n11;
    const uint c2 = s0 - n11;
    const uint c3 = n11;
    uint chosen = 0u;
    uint best_c = c0;
    if (c1 < best_c) { best_c = c1; chosen = 1u; }
    if (c2 < best_c) { best_c = c2; chosen = 2u; }
    if (c3 < best_c) { chosen = 3u; }

    // 2. Compact S_min sample indices into threadgroup memory via simdgroup prefix sum.
    threadgroup ushort* s_min = tg_smin + simd_id * params.smin_stride;
    uint k_cnt = 0u;
    for (uint w0 = 0u; w0 < words; w0 += 32u) {
        const uint w = w0 + lane;
        ulong sel = 0ull;
        if (w < words) {
            const ulong bl = bits_i[w];
            const ulong br = bits_j[w];
            if (chosen == 0u) sel = ~(bl | br);
            else if (chosen == 1u) sel = (~bl) & br;
            else if (chosen == 2u) sel = bl & (~br);
            else sel = bl & br;
            if (w + 1u == words) sel &= last_mask;
        }
        const uint cnt = popcnt64(sel);
        const uint excl = simd_prefix_exclusive_sum(cnt);
        const uint chunk_tot = simd_broadcast(excl + cnt, 31);
        uint write_pos = k_cnt + excl;
        const uint base = w << 6u;
        uint lo = uint(sel);
        while (lo != 0u) {
            uint b = ctz(lo);
            s_min[write_pos++] = ushort(base + b);
            lo &= lo - 1u;
        }
        uint hi = uint(sel >> 32);
        while (hi != 0u) {
            uint b = ctz(hi);
            s_min[write_pos++] = ushort(base + 32u + b);
            hi &= hi - 1u;
        }
        k_cnt += chunk_tot;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 3. 2-row unrolled upper-triangular quadratic form q_cell = q_diag + 2 * q_upper.
    float2 q_diag = float2(0.0f, 0.0f);
    float2 q_upper = float2(0.0f, 0.0f);
    uint a = 0u;
    for (; a + 1u < k_cnt; a += 2u) {
        const uint r0 = uint(s_min[a]);
        const uint r1 = uint(s_min[a + 1u]);
        device const float2* row0 = pc_df + ulong(r0) * ulong(n);
        device const float2* row1 = pc_df + ulong(r1) * ulong(n);
        if (lane == 0u) {
            q_diag = df_add(q_diag, row0[r0]);
            q_diag = df_add(q_diag, row1[r1]);
            q_upper = df_add(q_upper, row0[r1]);
        }
        for (uint b = a + 2u + lane; b < k_cnt; b += 32u) {
            const uint col = uint(s_min[b]);
            q_upper = df_add(q_upper, row0[col]);
            q_upper = df_add(q_upper, row1[col]);
        }
    }
    if (a < k_cnt) {
        const uint r0 = uint(s_min[a]);
        device const float2* row0 = pc_df + ulong(r0) * ulong(n);
        if (lane == 0u) {
            q_diag = df_add(q_diag, row0[r0]);
        }
        for (uint b = a + 1u + lane; b < k_cnt; b += 32u) {
            const uint col = uint(s_min[b]);
            q_upper = df_add(q_upper, row0[col]);
        }
    }
    q_upper = simd_df_sum(q_upper);

    // 4. Symmetric a01_lr / a01_rl (with >n/2 complement optimization) + u0, u1, w11_z_ones, c11, d11.
    const bool flip_i = (s0 > half_n);
    const bool flip_j = (s1 > half_n);
    float2 a01_lr = float2(0.0f, 0.0f);
    float2 a01_rl = float2(0.0f, 0.0f);
    float2 u0 = float2(0.0f, 0.0f);
    float2 u1 = float2(0.0f, 0.0f);
    float2 w11_z = float2(0.0f, 0.0f);
    float2 c11 = float2(0.0f, 0.0f);
    float2 d11 = float2(0.0f, 0.0f);

    for (uint w = lane; w < words; w += 32u) {
        const ulong bl = bits_i[w];
        const ulong br = bits_j[w];
        const ulong mask = (w + 1u == words) ? last_mask : ~0ull;
        const ulong sel_i = (flip_i ? ~bl : bl) & mask;
        const ulong sel_j = (flip_j ? ~br : br) & mask;
        const uint base = w << 6u;

        uint lo = uint(sel_i);
        while (lo != 0u) {
            a01_lr = df_add(a01_lr, zj[base + ctz(lo)]);
            lo &= lo - 1u;
        }
        uint hi = uint(sel_i >> 32);
        while (hi != 0u) {
            a01_lr = df_add(a01_lr, zj[base + 32u + ctz(hi)]);
            hi &= hi - 1u;
        }

        lo = uint(sel_j);
        while (lo != 0u) {
            a01_rl = df_add(a01_rl, zi[base + ctz(lo)]);
            lo &= lo - 1u;
        }
        hi = uint(sel_j >> 32);
        while (hi != 0u) {
            a01_rl = df_add(a01_rl, zi[base + 32u + ctz(hi)]);
            hi &= hi - 1u;
        }

        if (chosen != 3u) {
            const ulong inter = (bl & br) & mask;
            lo = uint(inter);
            while (lo != 0u) {
                const uint s = base + ctz(lo);
                u0 = df_add(u0, zi[s]);
                u1 = df_add(u1, zj[s]);
                w11_z = df_add(w11_z, z_ones_df[s]);
                c11 = df_add(c11, py_df[s]);
                d11 = df_add(d11, mdiag_df[s]);
                lo &= lo - 1u;
            }
            hi = uint(inter >> 32);
            while (hi != 0u) {
                const uint s = base + 32u + ctz(hi);
                u0 = df_add(u0, zi[s]);
                u1 = df_add(u1, zj[s]);
                w11_z = df_add(w11_z, z_ones_df[s]);
                c11 = df_add(c11, py_df[s]);
                d11 = df_add(d11, mdiag_df[s]);
                hi &= hi - 1u;
            }
        }
    }

    if (chosen == 3u) {
        for (uint idx = lane; idx < k_cnt; idx += 32u) {
            const uint s = uint(s_min[idx]);
            u0 = df_add(u0, zi[s]);
            u1 = df_add(u1, zj[s]);
            w11_z = df_add(w11_z, z_ones_df[s]);
            c11 = df_add(c11, py_df[s]);
            d11 = df_add(d11, mdiag_df[s]);
        }
    }

    a01_lr = simd_df_sum(a01_lr);
    a01_rl = simd_df_sum(a01_rl);
    u0 = simd_df_sum(u0);
    u1 = simd_df_sum(u1);
    w11_z = simd_df_sum(w11_z);
    c11 = simd_df_sum(c11);
    d11 = simd_df_sum(d11);

    if (lane == 0u) {
        MetalGrmIntPairReduced res;
        res.q_cell = df_add(q_diag, float2(2.0f * q_upper.x, 2.0f * q_upper.y));
        res.a01_lr = a01_lr;
        res.a01_rl = a01_rl;
        res.u0 = u0;
        res.u1 = u1;
        res.w11_z_ones = w11_z;
        res.c11 = c11;
        res.d11 = d11;
        res.chosen = chosen;
        res._pad = 0u;
        out_pairs[pair_idx] = res;
    }
}
)METAL";

struct MetalPcgParams {
    uint32_t n;
    uint32_t padded_n;
    uint32_t k;
    uint32_t k_pad;
    uint32_t s_blocks;
    uint32_t cur_iter;
    uint32_t is_first_slab;
    uint32_t is_last_slab;
    float tol_hi;
    float tol_lo;
    float tiny_hi;
    float tiny_lo;
};
static_assert(sizeof(MetalPcgParams) == 48u, "MetalPcgParams layout mismatch");

static inline void metal_double_to_df(double v, float& hi, float& lo) {
    hi = static_cast<float>(v);
    lo = static_cast<float>(v - static_cast<double>(hi));
}

static inline double metal_df_to_double(float hi, float lo) {
    return static_cast<double>(hi) + static_cast<double>(lo);
}

struct ImpEmTrackDesc {
    uint64_t words_offset;
    uint64_t ckpt_offset;
    uint64_t scratch_offset;
    uint32_t state_count;
    uint32_t state_major;
};

// Strict IEEE-754 (fastMathEnabled = NO) MSL kernel for batched Beagle EM-HMM.
// Runs 1 threadgroup (128 threads, up to 1024 states in registers) per track with
// 128-marker checkpointing and Knuth TwoSum double-float (float2) statistics reduction.
static const char* const kMetalImpEmHmmMsl = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct MetalImpEmTrackDesc {
    ulong words_offset;
    ulong ckpt_offset;
    ulong scratch_offset;
    uint state_count;
    uint state_major;
};

struct MetalImpEmHmmParams {
    uint track_count;
    uint marker_count;
    uint n_blocks;
    uint tile_halo;
    float error_prob;
    float match_prob;
    float _pad1;
    float _pad2;
};

inline float2 imp_df_two_sum(float a, float b) {
    float s = a + b;
    float bb = s - a;
    float e = (a - (s - bb)) + (b - bb);
    return float2(s, e);
}

inline float2 imp_df_quick_two_sum(float a, float b) {
    float s = a + b;
    float e = b - (s - a);
    return float2(s, e);
}

inline float2 imp_df_add_f(float2 a, float b) {
    float2 s = imp_df_two_sum(a.x, b);
    s.y += a.y;
    return imp_df_quick_two_sum(s.x, s.y);
}

inline bool imp_read_mm(
    device const ulong* packed_mismatches,
    const MetalImpEmTrackDesc desc,
    uint marker,
    uint state,
    uint marker_count
) {
    ulong flat_idx = (desc.state_major != 0u)
        ? (ulong(state) * ulong(marker_count) + ulong(marker))
        : (ulong(marker) * ulong(desc.state_count) + ulong(state));
    ulong word = packed_mismatches[desc.words_offset + (flat_idx >> 6)];
    return ((word >> (flat_idx & 63ul)) & 1ul) != 0ul;
}

template <uint BLOCK_THREADS>
inline float imp_tg_reduce_sum_f32(
    float val,
    threadgroup float4* red_buf4,
    uint simd_lane,
    uint simd_id,
    uint simd_count
) {
    val = simd_sum(val);
    if (BLOCK_THREADS == 32u) {
        return val;
    }
    if (simd_lane == 0u) {
        red_buf4[simd_id].x = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = 0.0f;
    for (uint i = 0u; i < simd_count; ++i) {
        res += red_buf4[i].x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

template <uint BLOCK_THREADS>
inline float4 imp_tg_reduce_sum_f32x4(
    float4 val,
    threadgroup float4* red_buf4,
    uint simd_lane,
    uint simd_id,
    uint simd_count
) {
    val = float4(simd_sum(val.x), simd_sum(val.y), simd_sum(val.z), simd_sum(val.w));
    if (BLOCK_THREADS == 32u) {
        return val;
    }
    if (simd_lane == 0u) {
        red_buf4[simd_id] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 res = float4(0.0f);
    for (uint i = 0u; i < simd_count; ++i) {
        res += red_buf4[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

template <uint BLOCK_THREADS, uint MAX_K>
inline void imp_em_hmm_batch_impl(
    device const ulong* packed_mismatches,
    device const MetalImpEmTrackDesc* tracks,
    device const float* recomb_prob,
    device const float* genetic_dist_cm,
    device float* ckpt_fwd,
    device float* ckpt_sum,
    device float* scratch_fwd,
    device float2* out_stats_df,
    constant MetalImpEmHmmParams& p,
    threadgroup float* scratch_sum,
    threadgroup float4* red_buf4,
    uint track_id,
    uint tid,
    uint simd_lane,
    uint simd_id,
    uint simd_count
) {
    if (track_id >= p.track_count) return;
    const MetalImpEmTrackDesc desc = tracks[track_id];
    const uint S = desc.state_count;
    const uint M = p.marker_count;
    const uint n_blocks = p.n_blocks;
    if (S < 2u || S > MAX_K * BLOCK_THREADS || M == 0u) return;

    const float inv_s = 1.0f / float(S);
    const float h_factor = float(S) / float(S - 1u);
    const float error_prob = p.error_prob;
    const float match_prob = p.match_prob;

    float f[MAX_K];
    for (uint k = 0u; k < MAX_K; ++k) {
        uint s = tid + k * BLOCK_THREADS;
        if (s >= S) break;
        f[k] = inv_s;
    }
    float prev_sum = 1.0f;

    // Pass 1: Forward sweep saving 128-marker checkpoints.
    for (uint b = 0u; b < n_blocks; ++b) {
        const uint start = b * 128u;
        const uint len = min(128u, M - start);
        const ulong ckpt_base = desc.ckpt_offset + ulong(b) * ulong(S);
        for (uint k = 0u; k < MAX_K; ++k) {
            uint s = tid + k * BLOCK_THREADS;
            if (s >= S) break;
            ckpt_fwd[ckpt_base + ulong(s)] = f[k];
        }
        if (tid == 0u) {
            ckpt_sum[ulong(track_id) * ulong(n_blocks) + ulong(b)] = prev_sum;
        }
        if (b + 1u < n_blocks) {
            for (uint local = 0u; local < len; ++local) {
                const uint m = start + local;
                const float ps = recomb_prob[m];
                const float shift = ps * inv_s;
                const float scale = (1.0f - ps) / prev_sum;
                float f_sum = 0.0f;
                for (uint k = 0u; k < MAX_K; ++k) {
                    uint s = tid + k * BLOCK_THREADS;
                    if (s >= S) break;
                    bool mm = imp_read_mm(packed_mismatches, desc, m, s, M);
                    float em = mm ? error_prob : match_prob;
                    float nf = em * (scale * f[k] + shift);
                    f[k] = nf;
                    f_sum += nf;
                }
                prev_sum = imp_tg_reduce_sum_f32<BLOCK_THREADS>(f_sum, red_buf4, simd_lane, simd_id, simd_count);
            }
        }
    }
    // For BLOCK_THREADS == 32, only lane 0 writes/reads ckpt_sum and each lane reads its own ckpt_fwd.
    if (BLOCK_THREADS > 32u) {
        threadgroup_barrier(mem_flags::mem_device);
    }

    // Pass 2: Reverse blockwise forward-to-scratch + fused backward & statistics.
    float bwd[MAX_K];
    for (uint k = 0u; k < MAX_K; ++k) {
        uint s = tid + k * BLOCK_THREADS;
        if (s >= S) break;
        bwd[k] = 1.0f;
    }
    float2 mismatch_acc = float2(0.0f, 0.0f);
    float2 switch_dist_acc = float2(0.0f, 0.0f);
    float2 switch_prob_acc = float2(0.0f, 0.0f);
    float s_sum0 = 0.0f;
    float s_sum1 = 0.0f;
    float s_sum2 = 0.0f;
    float s_sum3 = 0.0f;

    for (int b = int(n_blocks) - 1; b >= 0; --b) {
        const uint ub = uint(b);
        const uint start = ub * 128u;
        const uint len = min(128u, M - start);
        const ulong ckpt_base = desc.ckpt_offset + ulong(ub) * ulong(S);
        for (uint k = 0u; k < MAX_K; ++k) {
            uint s = tid + k * BLOCK_THREADS;
            if (s >= S) break;
            f[k] = ckpt_fwd[ckpt_base + ulong(s)];
        }
        if (BLOCK_THREADS == 32u) {
            const float v = (tid == 0u) ? ckpt_sum[ulong(track_id) * ulong(n_blocks) + ulong(ub)] : 0.0f;
            prev_sum = simd_broadcast_first(v);
        } else {
            prev_sum = ckpt_sum[ulong(track_id) * ulong(n_blocks) + ulong(ub)];
        }

        // 2a: Recompute block forward states into scratch_fwd / scratch_sum.
        for (uint local = 0u; local < len; ++local) {
            const ulong sc_base = desc.scratch_offset + ulong(local) * ulong(S);
            for (uint k = 0u; k < MAX_K; ++k) {
                uint s = tid + k * BLOCK_THREADS;
                if (s >= S) break;
                scratch_fwd[sc_base + ulong(s)] = f[k];
            }
            if (BLOCK_THREADS == 32u) {
                if ((local & 31u) == tid) {
                    const uint q = local >> 5;
                    if (q == 0u) s_sum0 = prev_sum;
                    else if (q == 1u) s_sum1 = prev_sum;
                    else if (q == 2u) s_sum2 = prev_sum;
                    else s_sum3 = prev_sum;
                }
            } else if (tid == 0u) {
                scratch_sum[local] = prev_sum;
            }
            if (local + 1u < len) {
                const uint m = start + local;
                const float ps = recomb_prob[m];
                const float shift = ps * inv_s;
                const float scale = (1.0f - ps) / prev_sum;
                float f_sum = 0.0f;
                for (uint k = 0u; k < MAX_K; ++k) {
                    uint s = tid + k * BLOCK_THREADS;
                    if (s >= S) break;
                    bool mm = imp_read_mm(packed_mismatches, desc, m, s, M);
                    float em = mm ? error_prob : match_prob;
                    float nf = em * (scale * f[k] + shift);
                    f[k] = nf;
                    f_sum += nf;
                }
                prev_sum = imp_tg_reduce_sum_f32<BLOCK_THREADS>(f_sum, red_buf4, simd_lane, simd_id, simd_count);
            }
        }
        if (BLOCK_THREADS > 32u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 2b: Backward sweep + fused EM moment statistics.
        for (int l = int(len) - 1; l >= 0; --l) {
            const uint ul = uint(l);
            const uint m = start + ul;
            const float ps = recomb_prob[m];
            const float shift = ps * inv_s;
            float old_sum;
            if (BLOCK_THREADS == 32u) {
                const uint q = ul >> 5;
                const float lane_val = (q == 0u) ? s_sum0 : (q == 1u) ? s_sum1 : (q == 2u) ? s_sum2 : s_sum3;
                old_sum = simd_broadcast(lane_val, ushort(ul & 31u));
            } else {
                old_sum = scratch_sum[ul];
            }
            const float inv_old_sum = 1.0f / old_sum;
            const float scale = (1.0f - ps) * inv_old_sum;
            const ulong sc_base = desc.scratch_offset + ulong(ul) * ulong(S);

            float sw_sum = 0.0f;
            float s_sum = 0.0f;
            float d_sum = 0.0f;
            float b_sum = 0.0f;
            for (uint k = 0u; k < MAX_K; ++k) {
                uint s = tid + k * BLOCK_THREADS;
                if (s >= S) break;
                const float old_f = scratch_fwd[sc_base + ulong(s)];
                const bool mm = imp_read_mm(packed_mismatches, desc, m, s, M);
                const float em = mm ? error_prob : match_prob;
                const float bw = bwd[k];
                const float bwd_em = bw * em;
                const float new_f = em * (scale * old_f + shift);
                const float prob = new_f * bw;
                const float one_minus_ratio = max(0.0f, 1.0f - old_f * inv_old_sum);
                const float sw_num = bwd_em * shift * one_minus_ratio;
                bwd[k] = bwd_em;
                sw_sum += sw_num;
                s_sum += prob;
                if (mm) d_sum += prob;
                b_sum += bwd_em;
            }
            const float4 totals = imp_tg_reduce_sum_f32x4<BLOCK_THREADS>(
                float4(sw_sum, s_sum, d_sum, b_sum),
                red_buf4,
                simd_lane,
                simd_id,
                simd_count
            );
            if (tid == 0u) {
                const float mismatch_prob = totals.z / totals.y;
                const float switch_prob = h_factor * (totals.x / totals.y);
                mismatch_acc = imp_df_add_f(mismatch_acc, mismatch_prob);
                if (switch_prob > 0.0f) {
                    switch_dist_acc = imp_df_add_f(switch_dist_acc, genetic_dist_cm[m]);
                    switch_prob_acc = imp_df_add_f(switch_prob_acc, switch_prob);
                }
            }
            if (m > 0u) {
                const float b_scale = (1.0f - ps) / totals.w;
                for (uint k = 0u; k < MAX_K; ++k) {
                    uint s = tid + k * BLOCK_THREADS;
                    if (s >= S) break;
                    bwd[k] = b_scale * bwd[k] + shift;
                }
            }
        }
        // Ensure all threads finish reading scratch_sum before next block overwrites it.
        if (BLOCK_THREADS > 32u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid == 0u) {
        out_stats_df[ulong(track_id) * 3ul + 0ul] = mismatch_acc;
        out_stats_df[ulong(track_id) * 3ul + 1ul] = switch_dist_acc;
        out_stats_df[ulong(track_id) * 3ul + 2ul] = switch_prob_acc;
    }
}

kernel void imp_em_hmm_batch_t32_k9_f32(
    device const ulong* packed_mismatches [[buffer(0)]],
    device const MetalImpEmTrackDesc* tracks [[buffer(1)]],
    device const float* recomb_prob [[buffer(2)]],
    device const float* genetic_dist_cm [[buffer(3)]],
    device float* ckpt_fwd [[buffer(4)]],
    device float* ckpt_sum [[buffer(5)]],
    device float* scratch_fwd [[buffer(6)]],
    device float2* out_stats_df [[buffer(7)]],
    constant MetalImpEmHmmParams& p [[buffer(8)]],
    uint track_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]
) {
    imp_em_hmm_batch_impl<32u, 9u>(
        packed_mismatches, tracks, recomb_prob, genetic_dist_cm,
        ckpt_fwd, ckpt_sum, scratch_fwd, out_stats_df, p,
        nullptr, nullptr, track_id, tid, simd_lane, simd_id, simd_count);
}

kernel void imp_em_hmm_batch_t64_k5_f32(
    device const ulong* packed_mismatches [[buffer(0)]],
    device const MetalImpEmTrackDesc* tracks [[buffer(1)]],
    device const float* recomb_prob [[buffer(2)]],
    device const float* genetic_dist_cm [[buffer(3)]],
    device float* ckpt_fwd [[buffer(4)]],
    device float* ckpt_sum [[buffer(5)]],
    device float* scratch_fwd [[buffer(6)]],
    device float2* out_stats_df [[buffer(7)]],
    constant MetalImpEmHmmParams& p [[buffer(8)]],
    uint track_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]
) {
    threadgroup float scratch_sum[128];
    threadgroup float4 red_buf4[16];
    imp_em_hmm_batch_impl<64u, 5u>(
        packed_mismatches, tracks, recomb_prob, genetic_dist_cm,
        ckpt_fwd, ckpt_sum, scratch_fwd, out_stats_df, p,
        scratch_sum, red_buf4, track_id, tid, simd_lane, simd_id, simd_count);
}

kernel void imp_em_hmm_batch_k3_f32(
    device const ulong* packed_mismatches [[buffer(0)]],
    device const MetalImpEmTrackDesc* tracks [[buffer(1)]],
    device const float* recomb_prob [[buffer(2)]],
    device const float* genetic_dist_cm [[buffer(3)]],
    device float* ckpt_fwd [[buffer(4)]],
    device float* ckpt_sum [[buffer(5)]],
    device float* scratch_fwd [[buffer(6)]],
    device float2* out_stats_df [[buffer(7)]],
    constant MetalImpEmHmmParams& p [[buffer(8)]],
    uint track_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]
) {
    threadgroup float scratch_sum[128];
    threadgroup float4 red_buf4[16];
    imp_em_hmm_batch_impl<128u, 3u>(
        packed_mismatches, tracks, recomb_prob, genetic_dist_cm,
        ckpt_fwd, ckpt_sum, scratch_fwd, out_stats_df, p,
        scratch_sum, red_buf4, track_id, tid, simd_lane, simd_id, simd_count);
}

kernel void imp_em_hmm_batch_k4_f32(
    device const ulong* packed_mismatches [[buffer(0)]],
    device const MetalImpEmTrackDesc* tracks [[buffer(1)]],
    device const float* recomb_prob [[buffer(2)]],
    device const float* genetic_dist_cm [[buffer(3)]],
    device float* ckpt_fwd [[buffer(4)]],
    device float* ckpt_sum [[buffer(5)]],
    device float* scratch_fwd [[buffer(6)]],
    device float2* out_stats_df [[buffer(7)]],
    constant MetalImpEmHmmParams& p [[buffer(8)]],
    uint track_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]
) {
    threadgroup float scratch_sum[128];
    threadgroup float4 red_buf4[16];
    imp_em_hmm_batch_impl<128u, 4u>(
        packed_mismatches, tracks, recomb_prob, genetic_dist_cm,
        ckpt_fwd, ckpt_sum, scratch_fwd, out_stats_df, p,
        scratch_sum, red_buf4, track_id, tid, simd_lane, simd_id, simd_count);
}

kernel void imp_em_hmm_batch_f32(
    device const ulong* packed_mismatches [[buffer(0)]],
    device const MetalImpEmTrackDesc* tracks [[buffer(1)]],
    device const float* recomb_prob [[buffer(2)]],
    device const float* genetic_dist_cm [[buffer(3)]],
    device float* ckpt_fwd [[buffer(4)]],
    device float* ckpt_sum [[buffer(5)]],
    device float* scratch_fwd [[buffer(6)]],
    device float2* out_stats_df [[buffer(7)]],
    constant MetalImpEmHmmParams& p [[buffer(8)]],
    uint track_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]
) {
    threadgroup float scratch_sum[128];
    threadgroup float4 red_buf4[16];
    imp_em_hmm_batch_impl<128u, 8u>(
        packed_mismatches, tracks, recomb_prob, genetic_dist_cm,
        ckpt_fwd, ckpt_sum, scratch_fwd, out_stats_df, p,
        scratch_sum, red_buf4, track_id, tid, simd_lane, simd_id, simd_count);
}

// Overlap-Tile parallel EM-HMM kernel (TILE_CORE=256, dynamic TILE_HALO, SUB_LEN=32)
// with non-negative switch numerator (Option C: eliminates 1 - J/P cancellation).
template <uint BLOCK_THREADS, uint MAX_K>
inline void imp_em_hmm_tiled_batch_impl(
    device const ulong* packed_mismatches,
    device const MetalImpEmTrackDesc* tracks,
    device const float* recomb_prob,
    device const float* genetic_dist_cm,
    device float* ckpt_fwd,
    device float* ckpt_sum,
    device float* scratch_fwd,
    device float2* out_tile_stats_df,
    constant MetalImpEmHmmParams& p,
    threadgroup float* scratch_sum,
    threadgroup float4* red_buf4,
    uint2 gid,
    uint tid,
    uint simd_lane,
    uint simd_id,
    uint simd_count
) {
    const uint track_id = gid.x;
    const uint tile_id = gid.y;
    const uint n_tiles = p.n_blocks;
    if (track_id >= p.track_count || tile_id >= n_tiles) return;
    const MetalImpEmTrackDesc desc = tracks[track_id];
    const uint S = desc.state_count;
    const uint M = p.marker_count;
    if (S < 2u || S > MAX_K * BLOCK_THREADS || M == 0u) return;

    const uint core_start = tile_id * 256u;
    if (core_start >= M) return;
    const uint core_end = min(M, core_start + 256u);
    const uint core_len = core_end - core_start;
    const uint tile_halo = p.tile_halo;
    const uint halo_left_start = (core_start > tile_halo) ? (core_start - tile_halo) : 0u;
    const uint halo_right_end = min(M, core_end + tile_halo);
    const uint n_sub = (core_len + 31u) / 32u;

    const ulong tile_ckpt_base = desc.ckpt_offset + ulong(tile_id) * 8ul * ulong(S);
    const ulong tile_scratch_base = desc.scratch_offset + ulong(tile_id) * 32ul * ulong(S);
    const ulong tile_sum_base = (ulong(track_id) * ulong(n_tiles) + ulong(tile_id)) * 8ul;

    const float inv_s = 1.0f / float(S);
    const float h_factor = float(S) / float(S - 1u);
    const float error_prob = p.error_prob;
    const float match_prob = p.match_prob;

    float f[MAX_K];
    for (uint k = 0u; k < MAX_K; ++k) {
        uint s = tid + k * BLOCK_THREADS;
        if (s >= S) break;
        f[k] = inv_s;
    }
    float prev_sum = 1.0f;

    // 1. Left halo forward warmup.
    for (uint m = halo_left_start; m < core_start; ++m) {
        const float ps = recomb_prob[m];
        const float shift = ps * inv_s;
        const float scale = (1.0f - ps) / prev_sum;
        float f_sum = 0.0f;
        for (uint k = 0u; k < MAX_K; ++k) {
            uint s = tid + k * BLOCK_THREADS;
            if (s >= S) break;
            bool mm = imp_read_mm(packed_mismatches, desc, m, s, M);
            float em = mm ? error_prob : match_prob;
            float nf = em * (scale * f[k] + shift);
            f[k] = nf;
            f_sum += nf;
        }
        prev_sum = imp_tg_reduce_sum_f32<BLOCK_THREADS>(f_sum, red_buf4, simd_lane, simd_id, simd_count);
    }

    // 2. Core forward sweep saving <= 8 sub-block checkpoints (SUB_LEN = 32).
    for (uint sub = 0u; sub < n_sub; ++sub) {
        const uint sub_start = core_start + sub * 32u;
        const uint sub_len = min(32u, core_end - sub_start);
        const ulong ckpt_base = tile_ckpt_base + ulong(sub) * ulong(S);
        for (uint k = 0u; k < MAX_K; ++k) {
            uint s = tid + k * BLOCK_THREADS;
            if (s >= S) break;
            ckpt_fwd[ckpt_base + ulong(s)] = f[k];
        }
        if (tid == 0u) {
            ckpt_sum[tile_sum_base + ulong(sub)] = prev_sum;
        }
        if (sub + 1u < n_sub) {
            for (uint local = 0u; local < sub_len; ++local) {
                const uint m = sub_start + local;
                const float ps = recomb_prob[m];
                const float shift = ps * inv_s;
                const float scale = (1.0f - ps) / prev_sum;
                float f_sum = 0.0f;
                for (uint k = 0u; k < MAX_K; ++k) {
                    uint s = tid + k * BLOCK_THREADS;
                    if (s >= S) break;
                    bool mm = imp_read_mm(packed_mismatches, desc, m, s, M);
                    float em = mm ? error_prob : match_prob;
                    float nf = em * (scale * f[k] + shift);
                    f[k] = nf;
                    f_sum += nf;
                }
                prev_sum = imp_tg_reduce_sum_f32<BLOCK_THREADS>(f_sum, red_buf4, simd_lane, simd_id, simd_count);
            }
        }
    }
    if (BLOCK_THREADS > 32u) {
        threadgroup_barrier(mem_flags::mem_device);
    }

    // 3. Right halo backward warmup.
    float bwd[MAX_K];
    for (uint k = 0u; k < MAX_K; ++k) {
        uint s = tid + k * BLOCK_THREADS;
        if (s >= S) break;
        bwd[k] = 1.0f;
    }
    if (core_end < halo_right_end) {
        for (int m_i = int(halo_right_end) - 1; m_i >= int(core_end); --m_i) {
            const uint m = uint(m_i);
            const float ps = recomb_prob[m];
            const float shift = ps * inv_s;
            float b_sum = 0.0f;
            for (uint k = 0u; k < MAX_K; ++k) {
                uint s = tid + k * BLOCK_THREADS;
                if (s >= S) break;
                bool mm = imp_read_mm(packed_mismatches, desc, m, s, M);
                float em = mm ? error_prob : match_prob;
                float bwd_em = bwd[k] * em;
                bwd[k] = bwd_em;
                b_sum += bwd_em;
            }
            const float total_bwd =
                imp_tg_reduce_sum_f32<BLOCK_THREADS>(b_sum, red_buf4, simd_lane, simd_id, simd_count);
            const float b_scale = (1.0f - ps) / total_bwd;
            for (uint k = 0u; k < MAX_K; ++k) {
                uint s = tid + k * BLOCK_THREADS;
                if (s >= S) break;
                bwd[k] = b_scale * bwd[k] + shift;
            }
        }
    }

    // 4. Reverse sub-block forward-to-scratch + fused backward & Option-C statistics.
    float2 mismatch_acc = float2(0.0f, 0.0f);
    float2 switch_dist_acc = float2(0.0f, 0.0f);
    float2 switch_prob_acc = float2(0.0f, 0.0f);
    float s_sum0 = 0.0f;

    for (int sub_i = int(n_sub) - 1; sub_i >= 0; --sub_i) {
        const uint sub = uint(sub_i);
        const uint sub_start = core_start + sub * 32u;
        const uint sub_len = min(32u, core_end - sub_start);
        const ulong ckpt_base = tile_ckpt_base + ulong(sub) * ulong(S);
        for (uint k = 0u; k < MAX_K; ++k) {
            uint s = tid + k * BLOCK_THREADS;
            if (s >= S) break;
            f[k] = ckpt_fwd[ckpt_base + ulong(s)];
        }
        if (BLOCK_THREADS == 32u) {
            const float v = (tid == 0u) ? ckpt_sum[tile_sum_base + ulong(sub)] : 0.0f;
            prev_sum = simd_broadcast_first(v);
        } else {
            prev_sum = ckpt_sum[tile_sum_base + ulong(sub)];
        }

        for (uint local = 0u; local < sub_len; ++local) {
            const ulong sc_base = tile_scratch_base + ulong(local) * ulong(S);
            for (uint k = 0u; k < MAX_K; ++k) {
                uint s = tid + k * BLOCK_THREADS;
                if (s >= S) break;
                scratch_fwd[sc_base + ulong(s)] = f[k];
            }
            if (BLOCK_THREADS == 32u) {
                if (local == tid) {
                    s_sum0 = prev_sum;
                }
            } else if (tid == 0u) {
                scratch_sum[local] = prev_sum;
            }
            if (local + 1u < sub_len) {
                const uint m = sub_start + local;
                const float ps = recomb_prob[m];
                const float shift = ps * inv_s;
                const float scale = (1.0f - ps) / prev_sum;
                float f_sum = 0.0f;
                for (uint k = 0u; k < MAX_K; ++k) {
                    uint s = tid + k * BLOCK_THREADS;
                    if (s >= S) break;
                    bool mm = imp_read_mm(packed_mismatches, desc, m, s, M);
                    float em = mm ? error_prob : match_prob;
                    float nf = em * (scale * f[k] + shift);
                    f[k] = nf;
                    f_sum += nf;
                }
                prev_sum = imp_tg_reduce_sum_f32<BLOCK_THREADS>(f_sum, red_buf4, simd_lane, simd_id, simd_count);
            }
        }
        if (BLOCK_THREADS > 32u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (int l = int(sub_len) - 1; l >= 0; --l) {
            const uint ul = uint(l);
            const uint m = sub_start + ul;
            const float ps = recomb_prob[m];
            const float shift = ps * inv_s;
            const float old_sum = (BLOCK_THREADS == 32u)
                ? simd_broadcast(s_sum0, ushort(ul))
                : scratch_sum[ul];
            const float inv_old_sum = 1.0f / old_sum;
            const float scale = (1.0f - ps) * inv_old_sum;
            const ulong sc_base = tile_scratch_base + ulong(ul) * ulong(S);

            float sw_sum = 0.0f;
            float s_sum = 0.0f;
            float d_sum = 0.0f;
            float b_sum = 0.0f;
            for (uint k = 0u; k < MAX_K; ++k) {
                uint s = tid + k * BLOCK_THREADS;
                if (s >= S) break;
                const float old_f = scratch_fwd[sc_base + ulong(s)];
                const bool mm = imp_read_mm(packed_mismatches, desc, m, s, M);
                const float em = mm ? error_prob : match_prob;
                const float bw = bwd[k];
                const float bwd_em = bw * em;
                const float new_f = em * (scale * old_f + shift);
                const float prob = new_f * bw;
                const float one_minus_ratio = max(0.0f, 1.0f - old_f * inv_old_sum);
                const float sw_num = bwd_em * shift * one_minus_ratio;
                bwd[k] = bwd_em;
                sw_sum += sw_num;
                s_sum += prob;
                if (mm) d_sum += prob;
                b_sum += bwd_em;
            }
            const float4 totals = imp_tg_reduce_sum_f32x4<BLOCK_THREADS>(
                float4(sw_sum, s_sum, d_sum, b_sum),
                red_buf4,
                simd_lane,
                simd_id,
                simd_count
            );
            if (tid == 0u) {
                const float mismatch_prob = totals.z / totals.y;
                const float switch_prob = h_factor * (totals.x / totals.y);
                mismatch_acc = imp_df_add_f(mismatch_acc, mismatch_prob);
                if (switch_prob > 0.0f) {
                    switch_dist_acc = imp_df_add_f(switch_dist_acc, genetic_dist_cm[m]);
                    switch_prob_acc = imp_df_add_f(switch_prob_acc, switch_prob);
                }
            }
            if (m > core_start) {
                const float b_scale = (1.0f - ps) / totals.w;
                for (uint k = 0u; k < MAX_K; ++k) {
                    uint s = tid + k * BLOCK_THREADS;
                    if (s >= S) break;
                    bwd[k] = b_scale * bwd[k] + shift;
                }
            }
        }
        if (BLOCK_THREADS > 32u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid == 0u) {
        const ulong out_base = (ulong(track_id) * ulong(n_tiles) + ulong(tile_id)) * 3ul;
        out_tile_stats_df[out_base + 0ul] = mismatch_acc;
        out_tile_stats_df[out_base + 1ul] = switch_dist_acc;
        out_tile_stats_df[out_base + 2ul] = switch_prob_acc;
    }
}

kernel void imp_em_hmm_tiled_batch_t32_k9_f32(
    device const ulong* packed_mismatches [[buffer(0)]],
    device const MetalImpEmTrackDesc* tracks [[buffer(1)]],
    device const float* recomb_prob [[buffer(2)]],
    device const float* genetic_dist_cm [[buffer(3)]],
    device float* ckpt_fwd [[buffer(4)]],
    device float* ckpt_sum [[buffer(5)]],
    device float* scratch_fwd [[buffer(6)]],
    device float2* out_tile_stats_df [[buffer(7)]],
    constant MetalImpEmHmmParams& p [[buffer(8)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]
) {
    imp_em_hmm_tiled_batch_impl<32u, 9u>(
        packed_mismatches, tracks, recomb_prob, genetic_dist_cm,
        ckpt_fwd, ckpt_sum, scratch_fwd, out_tile_stats_df, p,
        nullptr, nullptr, gid, tid, simd_lane, simd_id, simd_count);
}

kernel void imp_em_hmm_tiled_batch_t64_k5_f32(
    device const ulong* packed_mismatches [[buffer(0)]],
    device const MetalImpEmTrackDesc* tracks [[buffer(1)]],
    device const float* recomb_prob [[buffer(2)]],
    device const float* genetic_dist_cm [[buffer(3)]],
    device float* ckpt_fwd [[buffer(4)]],
    device float* ckpt_sum [[buffer(5)]],
    device float* scratch_fwd [[buffer(6)]],
    device float2* out_tile_stats_df [[buffer(7)]],
    constant MetalImpEmHmmParams& p [[buffer(8)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]
) {
    threadgroup float scratch_sum[32];
    threadgroup float4 red_buf4[16];
    imp_em_hmm_tiled_batch_impl<64u, 5u>(
        packed_mismatches, tracks, recomb_prob, genetic_dist_cm,
        ckpt_fwd, ckpt_sum, scratch_fwd, out_tile_stats_df, p,
        scratch_sum, red_buf4, gid, tid, simd_lane, simd_id, simd_count);
}

kernel void imp_em_hmm_tiled_batch_k3_f32(
    device const ulong* packed_mismatches [[buffer(0)]],
    device const MetalImpEmTrackDesc* tracks [[buffer(1)]],
    device const float* recomb_prob [[buffer(2)]],
    device const float* genetic_dist_cm [[buffer(3)]],
    device float* ckpt_fwd [[buffer(4)]],
    device float* ckpt_sum [[buffer(5)]],
    device float* scratch_fwd [[buffer(6)]],
    device float2* out_tile_stats_df [[buffer(7)]],
    constant MetalImpEmHmmParams& p [[buffer(8)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]
) {
    threadgroup float scratch_sum[32];
    threadgroup float4 red_buf4[16];
    imp_em_hmm_tiled_batch_impl<128u, 3u>(
        packed_mismatches, tracks, recomb_prob, genetic_dist_cm,
        ckpt_fwd, ckpt_sum, scratch_fwd, out_tile_stats_df, p,
        scratch_sum, red_buf4, gid, tid, simd_lane, simd_id, simd_count);
}

kernel void imp_em_hmm_tiled_batch_k4_f32(
    device const ulong* packed_mismatches [[buffer(0)]],
    device const MetalImpEmTrackDesc* tracks [[buffer(1)]],
    device const float* recomb_prob [[buffer(2)]],
    device const float* genetic_dist_cm [[buffer(3)]],
    device float* ckpt_fwd [[buffer(4)]],
    device float* ckpt_sum [[buffer(5)]],
    device float* scratch_fwd [[buffer(6)]],
    device float2* out_tile_stats_df [[buffer(7)]],
    constant MetalImpEmHmmParams& p [[buffer(8)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]
) {
    threadgroup float scratch_sum[32];
    threadgroup float4 red_buf4[16];
    imp_em_hmm_tiled_batch_impl<128u, 4u>(
        packed_mismatches, tracks, recomb_prob, genetic_dist_cm,
        ckpt_fwd, ckpt_sum, scratch_fwd, out_tile_stats_df, p,
        scratch_sum, red_buf4, gid, tid, simd_lane, simd_id, simd_count);
}

kernel void imp_em_hmm_tiled_batch_f32(
    device const ulong* packed_mismatches [[buffer(0)]],
    device const MetalImpEmTrackDesc* tracks [[buffer(1)]],
    device const float* recomb_prob [[buffer(2)]],
    device const float* genetic_dist_cm [[buffer(3)]],
    device float* ckpt_fwd [[buffer(4)]],
    device float* ckpt_sum [[buffer(5)]],
    device float* scratch_fwd [[buffer(6)]],
    device float2* out_tile_stats_df [[buffer(7)]],
    constant MetalImpEmHmmParams& p [[buffer(8)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]
) {
    threadgroup float scratch_sum[32];
    threadgroup float4 red_buf4[16];
    imp_em_hmm_tiled_batch_impl<128u, 8u>(
        packed_mismatches, tracks, recomb_prob, genetic_dist_cm,
        ckpt_fwd, ckpt_sum, scratch_fwd, out_tile_stats_df, p,
        scratch_sum, red_buf4, gid, tid, simd_lane, simd_id, simd_count);
}

struct MetalImpPhaseBaumSampleDesc {
    ulong cluster_offset;
    ulong panel_chunk_offset;
    ulong target_chunk_offset;
    ulong beta_cache_offset;
    ulong out_event_offset;
    uint cluster_count;
    uint state_count;
    uint event_count;
    uint n_chunks;
    uint flags;
    uint _pad0;
};

struct MetalImpPhaseBaumClusterDesc {
    float switch_prob;
    float match_prob;
    float mismatch_prob;
    uint marker_start;
    uint marker_end;
    uint event_slot;
    uint kind;
    uint _pad0;
};

struct MetalImpPhaseBaumEventOut {
    float v0;
    float v1;
    float v2;
    float v3;
    uint swap_flag;
    uint _pad0;
};

struct MetalImpPhaseBaumParams {
    uint count;
    uint index_offset;
    uint _pad0;
    uint _pad1;
};

inline float imp_pb_reduce_sum_f32(
    float v,
    threadgroup float* red_buf,
    uint simd_lane,
    uint simd_id,
    uint simd_count
) {
    v = simd_sum(v);
    if (simd_lane == 0u) {
        red_buf[simd_id] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0u; i < simd_count; ++i) {
        total += red_buf[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

template <uint BLOCK_THREADS>
inline float4 imp_pb_reduce_sum_f32x4(
    float4 v,
    threadgroup float4* red_buf,
    uint simd_lane,
    uint simd_id,
    uint simd_count
) {
    v = float4(simd_sum(v.x), simd_sum(v.y), simd_sum(v.z), simd_sum(v.w));
    if (BLOCK_THREADS <= 32u) {
        return v;
    }
    if (simd_lane == 0u) {
        red_buf[simd_id] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 total = float4(0.0f);
    for (uint i = 0u; i < simd_count; ++i) {
        total += red_buf[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

inline bool imp_pb_hom_mismatch(
    device const ulong* panel_chunks,
    device const ulong* target_chunks,
    ulong panel_base,
    ulong target0_base,
    uint S,
    uint s,
    uint start,
    uint end
) {
    const uint first_ch = start >> 6;
    const uint last_ch = (end - 1u) >> 6;
    for (uint ch = first_ch; ch <= last_ch; ++ch) {
        const uint lo = (ch == first_ch) ? (start & 63u) : 0u;
        const uint hi = (ch == last_ch) ? (((end - 1u) & 63u) + 1u) : 64u;
        const uint cnt = hi - lo;
        const ulong mask = (cnt == 64u) ? ~0ul : (((1ul << cnt) - 1ul) << lo);
        const ulong d = panel_chunks[panel_base + ulong(ch) * ulong(S) + ulong(s)];
        const ulong t0 = target_chunks[target0_base + ulong(ch)];
        if (((d ^ t0) & mask) != 0ul) {
            return true;
        }
    }
    return false;
}

// Lightweight 1-track PhaseBaum (Homozygous + Missing) with direct 1-bit panel bitmap.
kernel void imp_phase_baum_single_track_f32(
    device const MetalImpPhaseBaumSampleDesc* samples [[buffer(0)]],
    device const MetalImpPhaseBaumClusterDesc* clusters [[buffer(1)]],
    device const ulong* panel_chunks [[buffer(2)]],
    device const ulong* target_chunks [[buffer(3)]],
    device const uint* sample_indices [[buffer(4)]],
    device float* beta_cache [[buffer(5)]],
    device MetalImpPhaseBaumEventOut* out_events [[buffer(6)]],
    constant MetalImpPhaseBaumParams& p [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]
) {
    if (gid >= p.count) return;
    const uint sample_idx = sample_indices[p.index_offset + gid];
    const MetalImpPhaseBaumSampleDesc desc = samples[sample_idx];
    const uint S = desc.state_count;
    const uint C = desc.cluster_count;
    if (S < 2u || S > 1024u || C == 0u) return;
    const float inv_s = 1.0f / float(S);

    threadgroup float red_buf1[16];
    threadgroup float2 red_buf2[16];

    float b0[8];
    for (uint k = 0u; k < 8u; ++k) {
        uint s = tid + k * 128u;
        if (s >= S) break;
        b0[k] = inv_s;
    }

    // 1. Exact single-track Backward pass.
    for (int ci = int(C) - 1; ci >= 0; --ci) {
        const uint c = uint(ci);
        const MetalImpPhaseBaumClusterDesc cl = clusters[desc.cluster_offset + ulong(c)];
        if (cl.event_slot != 0xFFFFFFFFu) {
            const ulong dst = desc.beta_cache_offset + ulong(cl.event_slot) * ulong(S);
            for (uint k = 0u; k < 8u; ++k) {
                uint s = tid + k * 128u;
                if (s >= S) break;
                beta_cache[dst + ulong(s)] = b0[k];
            }
        }
        if (c > 0u) {
            const float ps = cl.switch_prob;
            const float shift = ps * inv_s;
            const float match_p = cl.match_prob;
            const float mismatch_p = cl.mismatch_prob;
            float s0 = 0.0f;
            for (uint k = 0u; k < 8u; ++k) {
                uint s = tid + k * 128u;
                if (s >= S) break;
                float em = match_p;
                if (cl.kind == 0u) {
                    bool mm = imp_pb_hom_mismatch(
                        panel_chunks, target_chunks, desc.panel_chunk_offset,
                        desc.target_chunk_offset, S, s, cl.marker_start, cl.marker_end);
                    em = mm ? mismatch_p : match_p;
                }
                b0[k] *= em;
                s0 += b0[k];
            }
            const float sum0 = imp_pb_reduce_sum_f32(s0, red_buf1, simd_lane, simd_id, simd_count);
            const float sc0 = (1.0f - ps) / sum0;
            for (uint k = 0u; k < 8u; ++k) {
                uint s = tid + k * 128u;
                if (s >= S) break;
                b0[k] = sc0 * b0[k] + shift;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device);

    // 2. Exact single-track Forward pass (reuse b0 registers as a0).
    for (uint k = 0u; k < 8u; ++k) {
        uint s = tid + k * 128u;
        if (s >= S) break;
        b0[k] = inv_s;
    }
    float fsum0 = 1.0f;
    for (uint c = 0u; c < C; ++c) {
        const MetalImpPhaseBaumClusterDesc cl = clusters[desc.cluster_offset + ulong(c)];
        const float ps = cl.switch_prob;
        const float shift = ps * inv_s;
        const float match_p = cl.match_prob;
        const float mismatch_p = cl.mismatch_prob;
        const float sc0 = (1.0f - ps) / fsum0;
        float s0 = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            uint s = tid + k * 128u;
            if (s >= S) break;
            float em = match_p;
            if (cl.kind == 0u) {
                bool mm = imp_pb_hom_mismatch(
                    panel_chunks, target_chunks, desc.panel_chunk_offset,
                    desc.target_chunk_offset, S, s, cl.marker_start, cl.marker_end);
                em = mm ? mismatch_p : match_p;
            }
            float v = em * (sc0 * b0[k] + shift);
            b0[k] = v;
            s0 += v;
        }
        fsum0 = imp_pb_reduce_sum_f32(s0, red_buf1, simd_lane, simd_id, simd_count);

        if (cl.kind == 4u && cl.event_slot != 0xFFFFFFFFu) {
            const ulong b_base = desc.beta_cache_offset + ulong(cl.event_slot) * ulong(S);
            const uint ch = cl.marker_start >> 6;
            const uint bit = cl.marker_start & 63u;
            const ulong row_base = desc.panel_chunk_offset + ulong(ch) * ulong(S);
            float p0 = 0.0f, p1 = 0.0f;
            for (uint k = 0u; k < 8u; ++k) {
                uint s = tid + k * 128u;
                if (s >= S) break;
                float m0 = b0[k] * beta_cache[b_base + ulong(s)];
                if (m0 > 0.0f && isfinite(m0)) {
                    uint da = uint((panel_chunks[row_base + ulong(s)] >> bit) & 1ul);
                    if (da == 0u) p0 += m0;
                    else p1 += m0;
                }
            }
            float2 sum_p = simd_sum(float2(p0, p1));
            if (simd_lane == 0u) red_buf2[simd_id] = sum_p;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float2 tot = float2(0.0f);
            for (uint i = 0u; i < simd_count; ++i) tot += red_buf2[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                MetalImpPhaseBaumEventOut ev;
                ev.v0 = tot.x;
                ev.v1 = tot.y;
                ev.v2 = tot.x;
                ev.v3 = tot.y;
                ev.swap_flag = 0u;
                ev._pad0 = 0u;
                out_events[desc.out_event_offset + ulong(cl.event_slot)] = ev;
            }
        }
    }
}

// Exact 3-track event-coded PhaseBaum with direct 1-bit panel bitmap and (BLOCK_THREADS, MAX_K) specialization.
template <uint BLOCK_THREADS, uint MAX_K>
inline void imp_phase_baum_three_track_impl(
    device const MetalImpPhaseBaumSampleDesc* samples,
    device const MetalImpPhaseBaumClusterDesc* clusters,
    device const ulong* panel_chunks,
    device const ulong* target_chunks,
    device const uint* sample_indices,
    device float* beta_cache,
    device MetalImpPhaseBaumEventOut* out_events,
    constant MetalImpPhaseBaumParams& p,
    threadgroup float4* red_buf4,
    uint gid,
    uint tid,
    uint simd_lane,
    uint simd_id,
    uint simd_count
) {
    if (gid >= p.count) return;
    const uint sample_idx = sample_indices[p.index_offset + gid];
    const MetalImpPhaseBaumSampleDesc desc = samples[sample_idx];
    const uint S = desc.state_count;
    const uint C = desc.cluster_count;
    if (S < 2u || S > MAX_K * BLOCK_THREADS || C == 0u) return;
    const float inv_s = 1.0f / float(S);
    const ulong target0_base = desc.target_chunk_offset;
    const ulong target1_base = desc.target_chunk_offset + ulong(desc.n_chunks);

    float b0[MAX_K];
    float b1[MAX_K];
    float b2[MAX_K];
    for (uint k = 0u; k < MAX_K; ++k) {
        uint s = tid + k * BLOCK_THREADS;
        if (s >= S) break;
        b0[k] = inv_s;
        b1[k] = inv_s;
        b2[k] = inv_s;
    }

    // 1. Exact 3-track Backward pass (in-place b0/b1/b2, zero ev0/ev1/ev2 register bloat).
    for (int ci = int(C) - 1; ci >= 0; --ci) {
        const uint c = uint(ci);
        const MetalImpPhaseBaumClusterDesc cl = clusters[desc.cluster_offset + ulong(c)];
        const uint kind = cl.kind;
        const bool is_unphased = (kind == 2u);
        const bool next_is_unphased =
            (c + 1u < C) && (clusters[desc.cluster_offset + ulong(c + 1u)].kind == 2u);
        const float ps = cl.switch_prob;
        const float shift = ps * inv_s;
        const float match_p = cl.match_prob;
        const float mismatch_p = cl.mismatch_prob;

        if (is_unphased) {
            const uint ch = cl.marker_start >> 6;
            const uint bit = cl.marker_start & 63u;
            const ulong row_base = desc.panel_chunk_offset + ulong(ch) * ulong(S);
            const uint a0_t = uint((target_chunks[target0_base + ulong(ch)] >> bit) & 1ul);
            const uint a1_t = uint((target_chunks[target1_base + ulong(ch)] >> bit) & 1ul);
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
            for (uint k = 0u; k < MAX_K; ++k) {
                uint s = tid + k * BLOCK_THREADS;
                if (s >= S) break;
                float in0 = b0[k];
                float in1 = next_is_unphased ? in0 : b1[k];
                float in2 = next_is_unphased ? in0 : b2[k];
                uint da = uint((panel_chunks[row_base + ulong(s)] >> bit) & 1ul);
                float em1 = (da == a0_t) ? match_p : mismatch_p;
                float em2 = (da == a1_t) ? match_p : mismatch_p;
                b0[k] = in0 * match_p;
                b1[k] = in1 * em1;
                b2[k] = in2 * em2;
                s0 += b0[k];
                s1 += b1[k];
                s2 += b2[k];
            }
            const float4 sums = imp_pb_reduce_sum_f32x4<BLOCK_THREADS>(float4(s0, s1, s2, 0.0f), red_buf4, simd_lane, simd_id, simd_count);
            const float sc0 = (1.0f - ps) / sums.x;
            const float sc1 = (1.0f - ps) / sums.y;
            const float sc2 = (1.0f - ps) / sums.z;
            const ulong dst = desc.beta_cache_offset + ulong(cl.event_slot) * 2ul * ulong(S);
            for (uint k = 0u; k < MAX_K; ++k) {
                uint s = tid + k * BLOCK_THREADS;
                if (s >= S) break;
                b0[k] = sc0 * b0[k] + shift;
                b1[k] = sc1 * b1[k] + shift;
                b2[k] = sc2 * b2[k] + shift;
                if (cl.event_slot != 0xFFFFFFFFu) {
                    beta_cache[dst + ulong(s)] = b1[k];
                    beta_cache[dst + ulong(S) + ulong(s)] = b2[k];
                }
            }
        } else {
            if (cl.event_slot != 0xFFFFFFFFu) {
                const ulong dst = desc.beta_cache_offset + ulong(cl.event_slot) * 2ul * ulong(S);
                for (uint k = 0u; k < MAX_K; ++k) {
                    uint s = tid + k * BLOCK_THREADS;
                    if (s >= S) break;
                    beta_cache[dst + ulong(s)] = b1[k];
                    beta_cache[dst + ulong(S) + ulong(s)] = b2[k];
                }
            }
            if (next_is_unphased) {
                for (uint k = 0u; k < MAX_K; ++k) {
                    uint s = tid + k * BLOCK_THREADS;
                    if (s >= S) break;
                    b1[k] = b0[k];
                    b2[k] = b0[k];
                }
            }
            if (c > 0u) {
                const uint ch = cl.marker_start >> 6;
                const uint bit = cl.marker_start & 63u;
                const ulong row_base = desc.panel_chunk_offset + ulong(ch) * ulong(S);
                const uint a0_t = (kind == 1u) ? uint((target_chunks[target0_base + ulong(ch)] >> bit) & 1ul) : 0u;
                const uint a1_t = (kind == 1u) ? uint((target_chunks[target1_base + ulong(ch)] >> bit) & 1ul) : 0u;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
                for (uint k = 0u; k < MAX_K; ++k) {
                    uint s = tid + k * BLOCK_THREADS;
                    if (s >= S) break;
                    float em0 = match_p;
                    float em1 = match_p;
                    float em2 = match_p;
                    if (kind == 0u) {
                        bool mm = imp_pb_hom_mismatch(
                            panel_chunks, target_chunks, desc.panel_chunk_offset,
                            target0_base, S, s, cl.marker_start, cl.marker_end);
                        float em = mm ? mismatch_p : match_p;
                        em0 = em;
                        em1 = em;
                        em2 = em;
                    } else if (kind == 1u) {
                        uint da = uint((panel_chunks[row_base + ulong(s)] >> bit) & 1ul);
                        em1 = (da == a0_t) ? match_p : mismatch_p;
                        em2 = (da == a1_t) ? match_p : mismatch_p;
                    }
                    b0[k] *= em0;
                    b1[k] *= em1;
                    b2[k] *= em2;
                    s0 += b0[k];
                    s1 += b1[k];
                    s2 += b2[k];
                }
                const float4 sums = imp_pb_reduce_sum_f32x4<BLOCK_THREADS>(float4(s0, s1, s2, 0.0f), red_buf4, simd_lane, simd_id, simd_count);
                const float sc0 = (1.0f - ps) / sums.x;
                const float sc1 = (1.0f - ps) / sums.y;
                const float sc2 = (1.0f - ps) / sums.z;
                for (uint k = 0u; k < MAX_K; ++k) {
                    uint s = tid + k * BLOCK_THREADS;
                    if (s >= S) break;
                    b0[k] = sc0 * b0[k] + shift;
                    b1[k] = sc1 * b1[k] + shift;
                    b2[k] = sc2 * b2[k] + shift;
                }
            }
        }
    }
    if (BLOCK_THREADS > 32u) {
        threadgroup_barrier(mem_flags::mem_device);
    }

    // 2. Exact 3-track Forward pass (reuse b0/b1/b2 registers as a0/a1/a2).
    for (uint k = 0u; k < MAX_K; ++k) {
        uint s = tid + k * BLOCK_THREADS;
        if (s >= S) break;
        b0[k] = inv_s;
        b1[k] = inv_s;
        b2[k] = inv_s;
    }
    float fsum0 = 1.0f;
    float fsum1 = 1.0f;
    float fsum2 = 1.0f;
    bool swap_haps = false;

    for (uint c = 0u; c < C; ++c) {
        const MetalImpPhaseBaumClusterDesc cl = clusters[desc.cluster_offset + ulong(c)];
        const uint kind = cl.kind;
        const float ps = cl.switch_prob;
        const float shift = ps * inv_s;
        const float match_p = cl.match_prob;
        const float mismatch_p = cl.mismatch_prob;

        if (kind == 2u && cl.event_slot != 0xFFFFFFFFu) {
            const ulong b_base = desc.beta_cache_offset + ulong(cl.event_slot) * 2ul * ulong(S);
            float f0b0 = 0.0f, f0b1 = 0.0f, f1b0 = 0.0f, f1b1 = 0.0f;
            for (uint k = 0u; k < MAX_K; ++k) {
                uint s = tid + k * BLOCK_THREADS;
                if (s >= S) break;
                float bt0 = beta_cache[b_base + ulong(s)];
                float bt1 = beta_cache[b_base + ulong(S) + ulong(s)];
                f0b0 += b1[k] * bt0;
                f0b1 += b1[k] * bt1;
                f1b0 += b2[k] * bt0;
                f1b1 += b2[k] * bt1;
            }
            const float4 dots = imp_pb_reduce_sum_f32x4<BLOCK_THREADS>(float4(f0b0, f0b1, f1b0, f1b1), red_buf4, simd_lane, simd_id, simd_count);
            const float no_swap = dots.x * dots.w;
            const float swap_val = dots.y * dots.z;
            swap_haps = (swap_val > no_swap);
            if (tid == 0u) {
                MetalImpPhaseBaumEventOut ev;
                ev.v0 = no_swap;
                ev.v1 = swap_val;
                ev.v2 = 0.0f;
                ev.v3 = 0.0f;
                ev.swap_flag = swap_haps ? 1u : 0u;
                ev._pad0 = 0u;
                out_events[desc.out_event_offset + ulong(cl.event_slot)] = ev;
            }
            for (uint k = 0u; k < MAX_K; ++k) {
                uint s = tid + k * BLOCK_THREADS;
                if (s >= S) break;
                b1[k] = b0[k];
                b2[k] = b0[k];
            }
            fsum1 = fsum0;
            fsum2 = fsum0;
        }

        const float sc0 = (1.0f - ps) / fsum0;
        const float sc1 = (1.0f - ps) / fsum1;
        const float sc2 = (1.0f - ps) / fsum2;
        const uint ch = cl.marker_start >> 6;
        const uint bit = cl.marker_start & 63u;
        const ulong row_base = desc.panel_chunk_offset + ulong(ch) * ulong(S);
        const uint raw_a0 = (kind == 1u || kind == 2u) ? uint((target_chunks[target0_base + ulong(ch)] >> bit) & 1ul) : 0u;
        const uint raw_a1 = (kind == 1u || kind == 2u) ? uint((target_chunks[target1_base + ulong(ch)] >> bit) & 1ul) : 0u;
        const uint a0_t = swap_haps ? raw_a1 : raw_a0;
        const uint a1_t = swap_haps ? raw_a0 : raw_a1;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        for (uint k = 0u; k < MAX_K; ++k) {
            uint s = tid + k * BLOCK_THREADS;
            if (s >= S) break;
            float em0 = match_p;
            float em1 = match_p;
            float em2 = match_p;
            if (kind == 0u) {
                bool mm = imp_pb_hom_mismatch(
                    panel_chunks, target_chunks, desc.panel_chunk_offset,
                    target0_base, S, s, cl.marker_start, cl.marker_end);
                float em = mm ? mismatch_p : match_p;
                em0 = em;
                em1 = em;
                em2 = em;
            } else if (kind == 1u || kind == 2u) {
                uint da = uint((panel_chunks[row_base + ulong(s)] >> bit) & 1ul);
                em1 = (da == a0_t) ? match_p : mismatch_p;
                em2 = (da == a1_t) ? match_p : mismatch_p;
            }
            b0[k] = em0 * (sc0 * b0[k] + shift);
            b1[k] = em1 * (sc1 * b1[k] + shift);
            b2[k] = em2 * (sc2 * b2[k] + shift);
            s0 += b0[k];
            s1 += b1[k];
            s2 += b2[k];
        }
        const float4 sums = imp_pb_reduce_sum_f32x4<BLOCK_THREADS>(float4(s0, s1, s2, 0.0f), red_buf4, simd_lane, simd_id, simd_count);
        fsum0 = sums.x;
        fsum1 = sums.y;
        fsum2 = sums.z;

        if ((kind == 3u || kind == 4u) && cl.event_slot != 0xFFFFFFFFu) {
            const ulong b_base = desc.beta_cache_offset + ulong(cl.event_slot) * 2ul * ulong(S);
            float p0_0 = 0.0f, p0_1 = 0.0f, p1_0 = 0.0f, p1_1 = 0.0f;
            for (uint k = 0u; k < MAX_K; ++k) {
                uint s = tid + k * BLOCK_THREADS;
                if (s >= S) break;
                float bt0 = beta_cache[b_base + ulong(s)];
                float bt1 = beta_cache[b_base + ulong(S) + ulong(s)];
                float b_for_0 = swap_haps ? bt1 : bt0;
                float b_for_1 = swap_haps ? bt0 : bt1;
                float m0 = b1[k] * b_for_0;
                float m1 = b2[k] * b_for_1;
                uint da = uint((panel_chunks[row_base + ulong(s)] >> bit) & 1ul);
                if (da == 0u) {
                    if (m0 > 0.0f && isfinite(m0)) p0_0 += m0;
                    if (m1 > 0.0f && isfinite(m1)) p1_0 += m1;
                } else {
                    if (m0 > 0.0f && isfinite(m0)) p0_1 += m0;
                    if (m1 > 0.0f && isfinite(m1)) p1_1 += m1;
                }
            }
            const float4 probs = imp_pb_reduce_sum_f32x4<BLOCK_THREADS>(float4(p0_0, p0_1, p1_0, p1_1), red_buf4, simd_lane, simd_id, simd_count);
            if (tid == 0u) {
                MetalImpPhaseBaumEventOut ev;
                ev.v0 = probs.x;
                ev.v1 = probs.y;
                ev.v2 = probs.z;
                ev.v3 = probs.w;
                ev.swap_flag = swap_haps ? 1u : 0u;
                ev._pad0 = 0u;
                out_events[desc.out_event_offset + ulong(cl.event_slot)] = ev;
            }
        }
    }
}

kernel void imp_phase_baum_three_track_t32_k9_f32(
    device const MetalImpPhaseBaumSampleDesc* samples [[buffer(0)]],
    device const MetalImpPhaseBaumClusterDesc* clusters [[buffer(1)]],
    device const ulong* panel_chunks [[buffer(2)]],
    device const ulong* target_chunks [[buffer(3)]],
    device const uint* sample_indices [[buffer(4)]],
    device float* beta_cache [[buffer(5)]],
    device MetalImpPhaseBaumEventOut* out_events [[buffer(6)]],
    constant MetalImpPhaseBaumParams& p [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]
) {
    imp_phase_baum_three_track_impl<32u, 9u>(
        samples, clusters, panel_chunks, target_chunks, sample_indices, beta_cache, out_events, p,
        nullptr, gid, tid, simd_lane, simd_id, simd_count);
}

kernel void imp_phase_baum_three_track_t64_k5_f32(
    device const MetalImpPhaseBaumSampleDesc* samples [[buffer(0)]],
    device const MetalImpPhaseBaumClusterDesc* clusters [[buffer(1)]],
    device const ulong* panel_chunks [[buffer(2)]],
    device const ulong* target_chunks [[buffer(3)]],
    device const uint* sample_indices [[buffer(4)]],
    device float* beta_cache [[buffer(5)]],
    device MetalImpPhaseBaumEventOut* out_events [[buffer(6)]],
    constant MetalImpPhaseBaumParams& p [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]
) {
    threadgroup float4 red_buf4[16];
    imp_phase_baum_three_track_impl<64u, 5u>(
        samples, clusters, panel_chunks, target_chunks, sample_indices, beta_cache, out_events, p,
        red_buf4, gid, tid, simd_lane, simd_id, simd_count);
}

kernel void imp_phase_baum_three_track_k3_f32(
    device const MetalImpPhaseBaumSampleDesc* samples [[buffer(0)]],
    device const MetalImpPhaseBaumClusterDesc* clusters [[buffer(1)]],
    device const ulong* panel_chunks [[buffer(2)]],
    device const ulong* target_chunks [[buffer(3)]],
    device const uint* sample_indices [[buffer(4)]],
    device float* beta_cache [[buffer(5)]],
    device MetalImpPhaseBaumEventOut* out_events [[buffer(6)]],
    constant MetalImpPhaseBaumParams& p [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]
) {
    threadgroup float4 red_buf4[16];
    imp_phase_baum_three_track_impl<128u, 3u>(
        samples, clusters, panel_chunks, target_chunks, sample_indices, beta_cache, out_events, p,
        red_buf4, gid, tid, simd_lane, simd_id, simd_count);
}

kernel void imp_phase_baum_three_track_k4_f32(
    device const MetalImpPhaseBaumSampleDesc* samples [[buffer(0)]],
    device const MetalImpPhaseBaumClusterDesc* clusters [[buffer(1)]],
    device const ulong* panel_chunks [[buffer(2)]],
    device const ulong* target_chunks [[buffer(3)]],
    device const uint* sample_indices [[buffer(4)]],
    device float* beta_cache [[buffer(5)]],
    device MetalImpPhaseBaumEventOut* out_events [[buffer(6)]],
    constant MetalImpPhaseBaumParams& p [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]
) {
    threadgroup float4 red_buf4[16];
    imp_phase_baum_three_track_impl<128u, 4u>(
        samples, clusters, panel_chunks, target_chunks, sample_indices, beta_cache, out_events, p,
        red_buf4, gid, tid, simd_lane, simd_id, simd_count);
}

kernel void imp_phase_baum_three_track_f32(
    device const MetalImpPhaseBaumSampleDesc* samples [[buffer(0)]],
    device const MetalImpPhaseBaumClusterDesc* clusters [[buffer(1)]],
    device const ulong* panel_chunks [[buffer(2)]],
    device const ulong* target_chunks [[buffer(3)]],
    device const uint* sample_indices [[buffer(4)]],
    device float* beta_cache [[buffer(5)]],
    device MetalImpPhaseBaumEventOut* out_events [[buffer(6)]],
    constant MetalImpPhaseBaumParams& p [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]
) {
    threadgroup float4 red_buf4[16];
    imp_phase_baum_three_track_impl<128u, 8u>(
        samples, clusters, panel_chunks, target_chunks, sample_indices, beta_cache, out_events, p,
        red_buf4, gid, tid, simd_lane, simd_id, simd_count);
}

struct MetalImpImputeClusterDesc {
    uint first_union_marker;
    uint last_union_marker;
    float switch_prob;
    float match_prob;
    float mismatch_prob;
    uint member_offset;
    uint member_count;
    uint _pad0;
};

struct MetalImpImputeDonorSeg {
    uint end_marker;
    uint donor_haplotype;
};

struct MetalImpImputeHapDesc {
    ulong seg_state_offset;
    ulong query_code_offset;
    ulong out_post_offset;
    uint state_count;
    uint _pad0;
};

struct MetalImpImputeParams {
    uint n_clusters;
    uint n_union_markers;
    uint n_ref_haps;
    uint ref_words;
    uint n_ckpts;
    uint max_states;
    uint _pad0;
    uint _pad1;
};

inline float imp_imp_reduce_sum_f32(
    float v,
    threadgroup float* red_buf,
    uint simd_lane,
    uint simd_id,
    uint simd_count
) {
    v = simd_sum(v);
    if (simd_lane == 0u) {
        red_buf[simd_id] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0u; i < simd_count; ++i) {
        total += red_buf[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

inline float2 imp_imp_reduce_sum_f32x2(
    float2 v,
    threadgroup float2* red_buf,
    uint simd_lane,
    uint simd_id,
    uint simd_count
) {
    v = simd_sum(v);
    if (simd_lane == 0u) {
        red_buf[simd_id] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 total = float2(0.0f);
    for (uint i = 0u; i < simd_count; ++i) {
        total += red_buf[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

inline MetalImpImputeDonorSeg imp_imp_lookup_seg(
    device const MetalImpImputeDonorSeg* donor_segs,
    uint sb,
    uint se,
    uint marker
) {
    uint lo = sb;
    uint hi = se;
    while (lo < hi) {
        uint mid = lo + ((hi - lo) >> 1);
        if (donor_segs[mid].end_marker <= marker) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo >= se) lo = se - 1u;
    return donor_segs[lo];
}

inline bool imp_imp_eval_mismatch(
    MetalImpImputeClusterDesc cl,
    uint c,
    uint q_bits,
    uint q_known,
    device const uint* cluster_codes,
    device const uint* cluster_members,
    device const ulong* ref_bits,
    device const MetalImpImputeDonorSeg* donor_segs,
    uint n_ref_haps,
    uint ref_words,
    thread uint& cur,
    uint seg_end_idx
) {
    if (q_known == 0u) {
        return false;
    }
    while (cur + 1u < seg_end_idx && donor_segs[cur].end_marker <= cl.first_union_marker) {
        cur += 1u;
    }
    MetalImpImputeDonorSeg seg = donor_segs[cur];
    if (seg.end_marker > cl.last_union_marker) {
        uint d_code = cluster_codes[ulong(c) * ulong(n_ref_haps) + ulong(seg.donor_haplotype)];
        uint d_bits = d_code & 0xFFFFu;
        uint d_known = d_code >> 16;
        return ((d_bits ^ q_bits) & d_known & q_known) != 0u;
    }
    uint t_cur = cur;
    for (uint mi = 0u; mi < cl.member_count; ++mi) {
        if (((q_known >> mi) & 1u) == 0u) continue;
        uint um = cluster_members[cl.member_offset + mi];
        while (t_cur + 1u < seg_end_idx && donor_segs[t_cur].end_marker <= um) {
            t_cur += 1u;
        }
        uint donor = donor_segs[t_cur].donor_haplotype;
        uint d_allele = uint((ref_bits[ulong(um) * ulong(ref_words) + ulong(donor >> 6)] >> (donor & 63u)) & 1ul);
        uint q_allele = (q_bits >> mi) & 1u;
        if (d_allele != q_allele) {
            return true;
        }
    }
    return false;
}

inline void imp_imp_project_range(
    uint tid,
    uint range_start,
    uint range_end,
    bool use_interp,
    uint n_act,
    MetalImpImputeHapDesc desc,
    threadgroup const ushort* sh_act_state,
    threadgroup const float* sh_act_wl,
    threadgroup const float* sh_act_wr,
    threadgroup uint* sh_act_donor,
    threadgroup atomic_uint* sh_min_seg_end,
    device const uint* seg_state_offsets,
    device const MetalImpImputeDonorSeg* donor_segs,
    device const ulong* ref_bits,
    device const uint* union_to_out,
    device const float* union_alpha,
    device float* out_posteriors,
    uint ref_words
) {
    if (range_start >= range_end || n_act == 0u) {
        return;
    }
    if (tid == 0u) {
        atomic_store_explicit(sh_min_seg_end, 0xFFFFFFFFu, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint local_min = 0xFFFFFFFFu;
    for (uint a = tid; a < n_act; a += 256u) {
        uint s = uint(sh_act_state[a]);
        uint sb = seg_state_offsets[desc.seg_state_offset + ulong(s)];
        uint se = seg_state_offsets[desc.seg_state_offset + ulong(s) + 1ul];
        MetalImpImputeDonorSeg seg = imp_imp_lookup_seg(donor_segs, sb, se, range_start);
        sh_act_donor[a] = seg.donor_haplotype;
        if (seg.end_marker < local_min) {
            local_min = seg.end_marker;
        }
    }
    atomic_fetch_min_explicit(sh_min_seg_end, local_min, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint fast_end = atomic_load_explicit(sh_min_seg_end, memory_order_relaxed);

    for (uint m = range_start + tid; m < range_end; m += 256u) {
        uint out_idx = union_to_out[m];
        if (out_idx == 0xFFFFFFFFu) {
            continue;
        }
        ulong row_base = ulong(m) * ulong(ref_words);
        float alpha = use_interp ? union_alpha[m] : 0.0f;
        float one_m_alpha = 1.0f - alpha;
        float tot_w = 0.0f;
        float alt_w = 0.0f;
        if (m < fast_end) {
            for (uint a = 0u; a < n_act; ++a) {
                float w = use_interp ? (one_m_alpha * sh_act_wl[a] + alpha * sh_act_wr[a]) : sh_act_wl[a];
                tot_w += w;
                uint d = sh_act_donor[a];
                if ((ref_bits[row_base + ulong(d >> 6)] >> (d & 63u)) & 1ul) {
                    alt_w += w;
                }
            }
        } else {
            for (uint a = 0u; a < n_act; ++a) {
                float w = use_interp ? (one_m_alpha * sh_act_wl[a] + alpha * sh_act_wr[a]) : sh_act_wl[a];
                tot_w += w;
                uint s = uint(sh_act_state[a]);
                uint sb = seg_state_offsets[desc.seg_state_offset + ulong(s)];
                uint se = seg_state_offsets[desc.seg_state_offset + ulong(s) + 1ul];
                uint d = imp_imp_lookup_seg(donor_segs, sb, se, m).donor_haplotype;
                if ((ref_bits[row_base + ulong(d >> 6)] >> (d & 63u)) & 1ul) {
                    alt_w += w;
                }
            }
        }
        float p = (tot_w > 1.17549435e-38f) ? clamp(alt_w / tot_w, 0.0f, 1.0f) : 0.0f;
        out_posteriors[desc.out_post_offset + ulong(out_idx)] = p;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void imp_impute_fused_f32(
    device const MetalImpImputeHapDesc* haps [[buffer(0)]],
    device const MetalImpImputeClusterDesc* clusters [[buffer(1)]],
    device const uint* cluster_codes [[buffer(2)]],
    device const uint* cluster_members [[buffer(3)]],
    device const ulong* ref_bits [[buffer(4)]],
    device const uint* union_to_out [[buffer(5)]],
    device const float* union_alpha [[buffer(6)]],
    device const uint* seg_state_offsets [[buffer(7)]],
    device const MetalImpImputeDonorSeg* donor_segs [[buffer(8)]],
    device const uint* query_codes [[buffer(9)]],
    device float* ckpt_fwd [[buffer(10)]],
    device float* tile_fwd [[buffer(11)]],
    device float* out_posteriors [[buffer(12)]],
    constant MetalImpImputeParams& params [[buffer(13)]],
    uint hap_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]
) {
    MetalImpImputeHapDesc desc = haps[hap_idx];
    uint S = desc.state_count;
    if (S == 0u || S > 2048u || params.n_clusters == 0u) return;

    threadgroup float red_buf1[16];
    threadgroup float2 red_buf2[16];
    threadgroup float sh_act_wl[2048];
    threadgroup float sh_act_wr[2048];
    threadgroup uint sh_act_donor[2048];
    threadgroup ushort sh_act_state[2048];
    threadgroup atomic_uint sh_n_act;
    threadgroup atomic_uint sh_min_seg_end;

    float inv_S = 1.0f / float(S);
    float state_threshold = min(0.005f, 0.9999f * inv_S);
    ulong ckpt_base = ulong(hap_idx) * ulong(params.n_ckpts) * ulong(params.max_states);
    ulong tile_base = ulong(hap_idx) * 16ul * ulong(params.max_states);

    float fwd[8];
    uint seg_cur[8];
    uint seg_end_arr[8];
    for (uint k = 0u; k < 8u; ++k) {
        uint s = tid + k * 256u;
        if (s < S) {
            fwd[k] = inv_S;
            seg_cur[k] = seg_state_offsets[desc.seg_state_offset + ulong(s)];
            seg_end_arr[k] = seg_state_offsets[desc.seg_state_offset + ulong(s) + 1ul];
        } else {
            fwd[k] = 0.0f;
            seg_cur[k] = 0u;
            seg_end_arr[k] = 0u;
        }
    }

    // Pass 1: Forward sweep saving checkpoints every 16 clusters.
    float prev_sum = 1.0f;
    for (uint c = 0u; c < params.n_clusters; ++c) {
        if ((c & 15u) == 0u) {
            ulong cb = ckpt_base + ulong(c >> 4) * ulong(params.max_states);
            for (uint k = 0u; k < 8u; ++k) {
                uint s = tid + k * 256u;
                if (s >= S) break;
                ckpt_fwd[cb + ulong(s)] = fwd[k];
            }
        }
        MetalImpImputeClusterDesc cl = clusters[c];
        uint q_code = query_codes[desc.query_code_offset + ulong(c)];
        uint q_bits = q_code & 0xFFFFu;
        uint q_known = q_code >> 16;
        float sw = (c == 0u || S <= 1u) ? 0.0f : cl.switch_prob;
        float sc = 1.0f - sw;
        float shift = sw * prev_sum * inv_S;
        float fsum_local = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            uint s = tid + k * 256u;
            if (s >= S) break;
            float em = 1.0f;
            if (q_known != 0u) {
                bool mm = imp_imp_eval_mismatch(
                    cl, c, q_bits, q_known, cluster_codes, cluster_members, ref_bits,
                    donor_segs, params.n_ref_haps, params.ref_words, seg_cur[k], seg_end_arr[k]);
                em = mm ? cl.mismatch_prob : cl.match_prob;
            }
            float v = em * (sc * fwd[k] + shift);
            fwd[k] = v;
            fsum_local += v;
        }
        float fsum = imp_imp_reduce_sum_f32(fsum_local, red_buf1, simd_lane, simd_id, simd_count);
        if (fsum > 1.17549435e-38f) {
            float inv_f = 1.0f / fsum;
            for (uint k = 0u; k < 8u; ++k) {
                if (tid + k * 256u >= S) break;
                fwd[k] *= inv_f;
            }
        } else {
            for (uint k = 0u; k < 8u; ++k) {
                if (tid + k * 256u >= S) break;
                fwd[k] = inv_S;
            }
        }
        prev_sum = 1.0f;
    }

    // Pass 2: Checkpointed Backward sweep + fused active-state pruning + 1-bit linear projection.
    float bwd[8];
    float right_post[8];
    for (uint k = 0u; k < 8u; ++k) {
        uint s = tid + k * 256u;
        bwd[k] = (s < S) ? 1.0f : 0.0f;
        right_post[k] = 0.0f;
    }
    bool has_right = false;
    uint right_first_union_marker = params.n_union_markers;

    for (int b = int(params.n_ckpts) - 1; b >= 0; --b) {
        uint c_start = uint(b) << 4;
        uint block_len = min(16u, params.n_clusters - c_start);
        ulong cb = ckpt_base + ulong(b) * ulong(params.max_states);
        uint first_block_marker = clusters[c_start].first_union_marker;

        for (uint k = 0u; k < 8u; ++k) {
            uint s = tid + k * 256u;
            if (s >= S) break;
            fwd[k] = ckpt_fwd[cb + ulong(s)];
            uint sb = seg_state_offsets[desc.seg_state_offset + ulong(s)];
            uint se = seg_end_arr[k];
            uint lo = sb, hi = se;
            while (lo < hi) {
                uint mid = lo + ((hi - lo) >> 1);
                if (donor_segs[mid].end_marker <= first_block_marker) lo = mid + 1u;
                else hi = mid;
            }
            seg_cur[k] = (lo < se) ? lo : (se - 1u);
        }

        uchar local_mm[16];
        float psum_tile = 1.0f;
        for (uint lc = 0u; lc < block_len; ++lc) {
            uint c = c_start + lc;
            MetalImpImputeClusterDesc cl = clusters[c];
            uint q_code = query_codes[desc.query_code_offset + ulong(c)];
            uint q_bits = q_code & 0xFFFFu;
            uint q_known = q_code >> 16;
            float sw = (c == 0u || S <= 1u) ? 0.0f : cl.switch_prob;
            float sc = 1.0f - sw;
            float shift = sw * psum_tile * inv_S;
            uchar mm_mask = 0u;
            float fsum_local = 0.0f;
            for (uint k = 0u; k < 8u; ++k) {
                uint s = tid + k * 256u;
                if (s >= S) break;
                float em = 1.0f;
                if (q_known != 0u) {
                    bool mm = imp_imp_eval_mismatch(
                        cl, c, q_bits, q_known, cluster_codes, cluster_members, ref_bits,
                        donor_segs, params.n_ref_haps, params.ref_words, seg_cur[k], seg_end_arr[k]);
                    if (mm) mm_mask |= uchar(1u << k);
                    em = mm ? cl.mismatch_prob : cl.match_prob;
                }
                float v = em * (sc * fwd[k] + shift);
                fwd[k] = v;
                fsum_local += v;
            }
            local_mm[lc] = mm_mask;
            float fsum = imp_imp_reduce_sum_f32(fsum_local, red_buf1, simd_lane, simd_id, simd_count);
            ulong tb = tile_base + ulong(lc) * ulong(params.max_states);
            if (fsum > 1.17549435e-38f) {
                float inv_f = 1.0f / fsum;
                for (uint k = 0u; k < 8u; ++k) {
                    uint s = tid + k * 256u;
                    if (s >= S) break;
                    fwd[k] *= inv_f;
                    tile_fwd[tb + ulong(s)] = fwd[k];
                }
            } else {
                for (uint k = 0u; k < 8u; ++k) {
                    uint s = tid + k * 256u;
                    if (s >= S) break;
                    fwd[k] = inv_S;
                    tile_fwd[tb + ulong(s)] = inv_S;
                }
            }
            psum_tile = 1.0f;
        }

        for (int lc = int(block_len) - 1; lc >= 0; --lc) {
            uint c = c_start + uint(lc);
            MetalImpImputeClusterDesc cl = clusters[c];
            uint q_code = query_codes[desc.query_code_offset + ulong(c)];
            uint q_known = q_code >> 16;
            ulong tb = tile_base + ulong(lc) * ulong(params.max_states);
            uchar mm_mask = local_mm[lc];

            float post_local[8];
            float psum_local = 0.0f;
            float ebsum_local = 0.0f;
            for (uint k = 0u; k < 8u; ++k) {
                uint s = tid + k * 256u;
                if (s >= S) {
                    post_local[k] = 0.0f;
                    break;
                }
                float f_val = tile_fwd[tb + ulong(s)];
                float b_val = bwd[k];
                float mass = f_val * b_val;
                post_local[k] = mass;
                psum_local += mass;
                if (c > 0u) {
                    float em = (q_known == 0u) ? 1.0f : (((mm_mask >> k) & 1u) ? cl.mismatch_prob : cl.match_prob);
                    ebsum_local += em * b_val;
                }
            }
            float2 sums = imp_imp_reduce_sum_f32x2(float2(psum_local, ebsum_local), red_buf2, simd_lane, simd_id, simd_count);
            float inv_post = (sums.x > 1.17549435e-38f) ? (1.0f / sums.x) : 1.0f;

            if (tid == 0u) {
                atomic_store_explicit(&sh_n_act, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint k = 0u; k < 8u; ++k) {
                uint s = tid + k * 256u;
                if (s >= S) break;
                float p = post_local[k] * inv_post;
                post_local[k] = p;
                float rp = has_right ? right_post[k] : 0.0f;
                if (p > state_threshold || (has_right && rp > state_threshold)) {
                    uint idx = atomic_fetch_add_explicit(&sh_n_act, 1u, memory_order_relaxed);
                    if (idx < 2048u) {
                        sh_act_state[idx] = ushort(s);
                        sh_act_wl[idx] = p;
                        sh_act_wr[idx] = rp;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint n_act = min(atomic_load_explicit(&sh_n_act, memory_order_relaxed), 2048u);

            if (!has_right && cl.last_union_marker + 1u < params.n_union_markers) {
                imp_imp_project_range(
                    tid, cl.last_union_marker + 1u, params.n_union_markers, false, n_act, desc,
                    sh_act_state, sh_act_wl, sh_act_wr, sh_act_donor, &sh_min_seg_end,
                    seg_state_offsets, donor_segs, ref_bits, union_to_out, union_alpha,
                    out_posteriors, params.ref_words);
            }
            if (has_right && cl.last_union_marker + 1u < right_first_union_marker) {
                imp_imp_project_range(
                    tid, cl.last_union_marker + 1u, right_first_union_marker, true, n_act, desc,
                    sh_act_state, sh_act_wl, sh_act_wr, sh_act_donor, &sh_min_seg_end,
                    seg_state_offsets, donor_segs, ref_bits, union_to_out, union_alpha,
                    out_posteriors, params.ref_words);
            }
            imp_imp_project_range(
                tid, cl.first_union_marker, cl.last_union_marker + 1u, false, n_act, desc,
                sh_act_state, sh_act_wl, sh_act_wr, sh_act_donor, &sh_min_seg_end,
                seg_state_offsets, donor_segs, ref_bits, union_to_out, union_alpha,
                out_posteriors, params.ref_words);
            if (c == 0u && cl.first_union_marker > 0u) {
                imp_imp_project_range(
                    tid, 0u, cl.first_union_marker, false, n_act, desc,
                    sh_act_state, sh_act_wl, sh_act_wr, sh_act_donor, &sh_min_seg_end,
                    seg_state_offsets, donor_segs, ref_bits, union_to_out, union_alpha,
                    out_posteriors, params.ref_words);
            }

            for (uint k = 0u; k < 8u; ++k) {
                if (tid + k * 256u >= S) break;
                right_post[k] = post_local[k];
            }
            has_right = true;
            right_first_union_marker = cl.first_union_marker;

            if (c > 0u) {
                float sw = (S <= 1u) ? 0.0f : cl.switch_prob;
                float sc = 1.0f - sw;
                float uniform = sw * sums.y * inv_S;
                float bsum_local = 0.0f;
                for (uint k = 0u; k < 8u; ++k) {
                    uint s = tid + k * 256u;
                    if (s >= S) break;
                    float em = (q_known == 0u) ? 1.0f : (((mm_mask >> k) & 1u) ? cl.mismatch_prob : cl.match_prob);
                    float bv = sc * em * bwd[k] + uniform;
                    bwd[k] = bv;
                    bsum_local += bv;
                }
                float bsum = imp_imp_reduce_sum_f32(bsum_local, red_buf1, simd_lane, simd_id, simd_count);
                if (bsum > 1.17549435e-38f) {
                    float inv_b = 1.0f / bsum;
                    for (uint k = 0u; k < 8u; ++k) {
                        if (tid + k * 256u >= S) break;
                        bwd[k] *= inv_b;
                    }
                } else {
                    for (uint k = 0u; k < 8u; ++k) {
                        if (tid + k * 256u >= S) break;
                        bwd[k] = inv_S;
                    }
                }
            }
        }
    }
}
)METAL";

// Strict IEEE-754 (fastMathEnabled = NO) MSL kernels for full-iteration resident PCG.
// Uses Knuth TwoSum + FMA TwoProd double-float (float2, ~48-bit mantissa) and 2-stage
// deterministic block reductions (zero atomics).
static const char* const kMetalPcgResidentMsl = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct MetalPcgParams {
    uint n;
    uint padded_n;
    uint k;
    uint k_pad;
    uint s_blocks;
    uint cur_iter;
    uint is_first_slab;
    uint is_last_slab;
    float2 tol_df;
    float2 tiny_df;
};

inline float2 df_two_sum(float a, float b) {
    float s = a + b;
    float bb = s - a;
    float e = (a - (s - bb)) + (b - bb);
    return float2(s, e);
}

inline float2 df_quick_two_sum(float a, float b) {
    float s = a + b;
    float e = b - (s - a);
    return float2(s, e);
}

inline float2 df_add(float2 a, float2 b) {
    float2 s = df_two_sum(a.x, b.x);
    float2 t = df_two_sum(a.y, b.y);
    s.y += t.x;
    s = df_quick_two_sum(s.x, s.y);
    s.y += t.y;
    return df_quick_two_sum(s.x, s.y);
}

inline float2 df_sub(float2 a, float2 b) {
    return df_add(a, float2(-b.x, -b.y));
}

inline float2 df_two_prod(float a, float b) {
    float p = a * b;
    float e = fma(a, b, -p);
    return float2(p, e);
}

inline float2 df_mul(float2 a, float2 b) {
    float2 p = df_two_prod(a.x, b.x);
    p.y += fma(a.x, b.y, a.y * b.x);
    return df_quick_two_sum(p.x, p.y);
}

inline float2 df_div(float2 a, float2 b) {
    float q1 = a.x / b.x;
    float2 r = df_sub(a, df_mul(b, float2(q1, 0.0f)));
    float q2 = r.x / b.x;
    return df_quick_two_sum(q1, q2);
}

inline float2 df_sqrt(float2 a) {
    if (a.x < 0.0f) return float2(NAN, NAN);
    if (a.x == 0.0f) return float2(0.0f, 0.0f);
    float x = sqrt(a.x);
    float2 x2 = df_two_prod(x, x);
    float2 diff = df_sub(a, x2);
    float corr = diff.x / (2.0f * x);
    return df_quick_two_sum(x, corr);
}

inline bool df_is_finite(float2 a) {
    return isfinite(a.x) && isfinite(a.y);
}

inline bool df_le(float2 a, float2 b) {
    return (a.x < b.x) || (a.x == b.x && a.y <= b.y);
}

inline bool df_gt(float2 a, float2 b) {
    return (a.x > b.x) || (a.x == b.x && a.y > b.y);
}

inline float2 simd_df_sum(float2 v) {
    for (ushort offset = 16; offset > 0; offset >>= 1) {
        float hi = simd_shuffle_down(v.x, offset);
        float lo = simd_shuffle_down(v.y, offset);
        v = df_add(v, float2(hi, lo));
    }
    return v;
}

inline float2 tg_df_sum_256(float2 v, threadgroup float2* smem, uint simd_id, uint lane) {
    v = simd_df_sum(v);
    if (lane == 0u) {
        smem[simd_id] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 out = float2(0.0f, 0.0f);
    if (simd_id == 0u) {
        float2 w = (lane < 8u) ? smem[lane] : float2(0.0f, 0.0f);
        out = simd_df_sum(w);
    }
    return out;
}

kernel void pcg_acc_y_df(
    device float* y_f32 [[buffer(0)]],
    device float2* y_df [[buffer(1)]],
    constant MetalPcgParams& params [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint c = tg_id.y;
    if (c >= params.k) return;
    const uint stride = params.s_blocks * 256u;
    for (uint s = tg_id.x * 256u + tid; s < params.n; s += stride) {
        const ulong idx = ulong(s) * ulong(params.k_pad) + ulong(c);
        float2 acc = (params.is_first_slab != 0u)
            ? float2(y_f32[idx], 0.0f)
            : df_add(y_df[idx], float2(y_f32[idx], 0.0f));
        y_df[idx] = acc;
        if (params.is_last_slab != 0u) {
            y_f32[idx] = acc.x;
        }
    }
}

kernel void pcg_center_p_sum_part(
    device const uchar* mask_rm [[buffer(0)]],
    device const float* p_rm [[buffer(1)]],
    device const uchar* active [[buffer(2)]],
    device float2* partial_df [[buffer(3)]],
    constant MetalPcgParams& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float2 smem[8];
    const uint c = tg_id.y;
    if (c >= params.k) return;
    if (active[c] == 0u) {
        if (tid == 0u) {
            partial_df[ulong(c) * ulong(params.s_blocks) + ulong(tg_id.x)] = float2(0.0f, 0.0f);
        }
        return;
    }
    const uint stride = params.s_blocks * 256u;
    float2 sum_p = float2(0.0f, 0.0f);
    for (uint s = tg_id.x * 256u + tid; s < params.n; s += stride) {
        const ulong idx = ulong(s) * ulong(params.k_pad) + ulong(c);
        if (mask_rm[idx] != 0u) {
            sum_p = df_add(sum_p, float2(p_rm[idx], 0.0f));
        }
    }
    float2 blk = tg_df_sum_256(sum_p, smem, simd_id, lane);
    if (tid == 0u) {
        partial_df[ulong(c) * ulong(params.s_blocks) + ulong(tg_id.x)] = blk;
    }
}

kernel void pcg_reduce_mean_fin(
    device const float2* partial_df [[buffer(0)]],
    device const float2* inv_n_df [[buffer(1)]],
    device const uchar* active [[buffer(2)]],
    device float* mean_out [[buffer(3)]],
    constant MetalPcgParams& params [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint c = tg_id;
    if (c >= params.k) return;
    if (active[c] == 0u) {
        if (lane == 0u) mean_out[c] = 0.0f;
        return;
    }
    float2 acc = float2(0.0f, 0.0f);
    const ulong base = ulong(c) * ulong(params.s_blocks);
    for (uint i = lane; i < params.s_blocks; i += 32u) {
        acc = df_add(acc, partial_df[base + ulong(i)]);
    }
    acc = simd_df_sum(acc);
    if (lane == 0u) {
        mean_out[c] = df_mul(acc, inv_n_df[c]).x;
    }
}

kernel void pcg_center_p_apply(
    device const uchar* mask_rm [[buffer(0)]],
    device const float* p_rm [[buffer(1)]],
    device const float* mean_p_in [[buffer(2)]],
    device const uchar* active [[buffer(3)]],
    device float* q_rm [[buffer(4)]],
    constant MetalPcgParams& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint c = tg_id.y;
    if (c >= params.k) return;
    const uint stride = params.s_blocks * 256u;
    if (active[c] == 0u) {
        for (uint s = tg_id.x * 256u + tid; s < params.padded_n; s += stride) {
            q_rm[ulong(s) * ulong(params.k_pad) + ulong(c)] = 0.0f;
        }
        return;
    }
    const float mean_p = mean_p_in[c];
    for (uint s = tg_id.x * 256u + tid; s < params.padded_n; s += stride) {
        const ulong idx = ulong(s) * ulong(params.k_pad) + ulong(c);
        q_rm[idx] = (s < params.n && mask_rm[idx] != 0u) ? (p_rm[idx] - mean_p) : 0.0f;
    }
}

kernel void pcg_step_sum_u_part(
    device const uchar* mask_rm [[buffer(0)]],
    device const float* y_f32 [[buffer(1)]],
    device const uchar* active [[buffer(2)]],
    device float2* partial_df [[buffer(3)]],
    constant MetalPcgParams& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float2 smem[8];
    const uint c = tg_id.y;
    if (c >= params.k) return;
    if (active[c] == 0u) {
        if (tid == 0u) {
            partial_df[ulong(c) * ulong(params.s_blocks) + ulong(tg_id.x)] = float2(0.0f, 0.0f);
        }
        return;
    }
    const uint stride = params.s_blocks * 256u;
    float2 sum_u = float2(0.0f, 0.0f);
    for (uint s = tg_id.x * 256u + tid; s < params.n; s += stride) {
        const ulong idx = ulong(s) * ulong(params.k_pad) + ulong(c);
        if (mask_rm[idx] != 0u) {
            sum_u = df_add(sum_u, float2(y_f32[idx], 0.0f));
        }
    }
    float2 blk = tg_df_sum_256(sum_u, smem, simd_id, lane);
    if (tid == 0u) {
        partial_df[ulong(c) * ulong(params.s_blocks) + ulong(tg_id.x)] = blk;
    }
}

kernel void pcg_step_denom_part(
    device const uchar* mask_rm [[buffer(0)]],
    device const float* y_f32 [[buffer(1)]],
    device const float* p_rm [[buffer(2)]],
    device const float* lambdas [[buffer(3)]],
    device const float* mean_u_in [[buffer(4)]],
    device const uchar* active [[buffer(5)]],
    device float2* partial_df [[buffer(6)]],
    constant MetalPcgParams& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float2 smem[8];
    const uint c = tg_id.y;
    if (c >= params.k) return;
    if (active[c] == 0u) {
        if (tid == 0u) {
            partial_df[ulong(c) * ulong(params.s_blocks) + ulong(tg_id.x)] = float2(0.0f, 0.0f);
        }
        return;
    }
    const float lam = lambdas[c];
    const float mean_u = mean_u_in[c];
    const uint stride = params.s_blocks * 256u;
    float2 denom_acc = float2(0.0f, 0.0f);
    for (uint s = tg_id.x * 256u + tid; s < params.n; s += stride) {
        const ulong idx = ulong(s) * ulong(params.k_pad) + ulong(c);
        if (mask_rm[idx] != 0u) {
            const float pv = p_rm[idx];
            const float apv = (y_f32[idx] - mean_u) + lam * pv;
            denom_acc = df_add(denom_acc, df_two_prod(pv, apv));
        }
    }
    float2 blk = tg_df_sum_256(denom_acc, smem, simd_id, lane);
    if (tid == 0u) {
        partial_df[ulong(c) * ulong(params.s_blocks) + ulong(tg_id.x)] = blk;
    }
}

kernel void pcg_step_finish_alpha(
    device const float2* partial_df [[buffer(0)]],
    device const float2* rz_old_df [[buffer(1)]],
    device uchar* active [[buffer(2)]],
    device float* step_scalar [[buffer(3)]],
    device uchar* step_ok [[buffer(4)]],
    constant MetalPcgParams& params [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint c = tg_id;
    if (c >= params.k) return;
    if (active[c] == 0u) {
        if (lane == 0u) step_ok[c] = 0u;
        return;
    }
    float2 denom = float2(0.0f, 0.0f);
    const ulong base = ulong(c) * ulong(params.s_blocks);
    for (uint i = lane; i < params.s_blocks; i += 32u) {
        denom = df_add(denom, partial_df[base + ulong(i)]);
    }
    denom = simd_df_sum(denom);
    if (lane == 0u) {
        if (!df_is_finite(denom) || df_le(denom, params.tiny_df)) {
            active[c] = 0u;
            step_ok[c] = 0u;
        } else {
            step_scalar[c] = df_div(rz_old_df[c], denom).x;
            step_ok[c] = 1u;
        }
    }
}

kernel void pcg_step_update_xr_part(
    device const uchar* mask_rm [[buffer(0)]],
    device const float* y_f32 [[buffer(1)]],
    device const float* p_rm [[buffer(2)]],
    device const float* lambdas [[buffer(3)]],
    device const float* mean_u_in [[buffer(4)]],
    device const float* alpha_in [[buffer(5)]],
    device const uchar* step_ok [[buffer(6)]],
    device float* x_rm [[buffer(7)]],
    device float* r_rm [[buffer(8)]],
    device float2* partial_df [[buffer(9)]],
    constant MetalPcgParams& params [[buffer(10)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float2 smem[8];
    const uint c = tg_id.y;
    if (c >= params.k) return;
    if (step_ok[c] == 0u) {
        if (tid == 0u) {
            partial_df[ulong(c) * ulong(params.s_blocks) + ulong(tg_id.x)] = float2(0.0f, 0.0f);
        }
        return;
    }
    const float lam = lambdas[c];
    const float mean_u = mean_u_in[c];
    const float alpha = alpha_in[c];
    const uint stride = params.s_blocks * 256u;
    float2 rz_acc = float2(0.0f, 0.0f);
    for (uint s = tg_id.x * 256u + tid; s < params.n; s += stride) {
        const ulong idx = ulong(s) * ulong(params.k_pad) + ulong(c);
        if (mask_rm[idx] != 0u) {
            const float pv = p_rm[idx];
            const float apv = (y_f32[idx] - mean_u) + lam * pv;
            x_rm[idx] += alpha * pv;
            const float r_new = r_rm[idx] - alpha * apv;
            r_rm[idx] = r_new;
            rz_acc = df_add(rz_acc, df_two_prod(r_new, r_new));
        }
    }
    float2 blk = tg_df_sum_256(rz_acc, smem, simd_id, lane);
    if (tid == 0u) {
        partial_df[ulong(c) * ulong(params.s_blocks) + ulong(tg_id.x)] = blk;
    }
}

kernel void pcg_step_finish_beta(
    device const float2* partial_df [[buffer(0)]],
    device const float2* denom_b_df [[buffer(1)]],
    device float2* rz_old_df [[buffer(2)]],
    device float2* rel_res_df [[buffer(3)]],
    device uint* iters_out [[buffer(4)]],
    device uchar* active [[buffer(5)]],
    device uchar* converged [[buffer(6)]],
    device float* step_scalar [[buffer(7)]],
    device uchar* step_ok [[buffer(8)]],
    constant MetalPcgParams& params [[buffer(9)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint c = tg_id;
    if (c >= params.k || step_ok[c] == 0u) return;
    float2 rz_new = float2(0.0f, 0.0f);
    const ulong base = ulong(c) * ulong(params.s_blocks);
    for (uint i = lane; i < params.s_blocks; i += 32u) {
        rz_new = df_add(rz_new, partial_df[base + ulong(i)]);
    }
    rz_new = simd_df_sum(rz_new);
    if (lane == 0u) {
        float2 rel_res = df_div(df_sqrt(rz_new), denom_b_df[c]);
        if (df_is_finite(rel_res) && rel_res.x < 0.0f) {
            rel_res = float2(0.0f, 0.0f);
        }
        rel_res_df[c] = rel_res;
        iters_out[c] = params.cur_iter;
        if (df_is_finite(rel_res) && df_le(rel_res, params.tol_df)) {
            converged[c] = 1u;
            active[c] = 0u;
            step_ok[c] = 0u;
        } else if (!df_is_finite(rz_new) || df_le(rz_new, params.tiny_df)) {
            active[c] = 0u;
            step_ok[c] = 0u;
        } else {
            float2 old_safe = df_gt(rz_old_df[c], params.tiny_df) ? rz_old_df[c] : params.tiny_df;
            step_scalar[c] = df_div(rz_new, old_safe).x;
            rz_old_df[c] = rz_new;
            step_ok[c] = 1u;
        }
    }
}

kernel void pcg_step_update_p(
    device const uchar* mask_rm [[buffer(0)]],
    device const float* r_rm [[buffer(1)]],
    device const float* beta_in [[buffer(2)]],
    device const uchar* step_ok [[buffer(3)]],
    device float* p_rm [[buffer(4)]],
    constant MetalPcgParams& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint c = tg_id.y;
    if (c >= params.k || step_ok[c] == 0u) return;
    const float beta = beta_in[c];
    const uint stride = params.s_blocks * 256u;
    for (uint s = tg_id.x * 256u + tid; s < params.n; s += stride) {
        const ulong idx = ulong(s) * ulong(params.k_pad) + ulong(c);
        if (mask_rm[idx] != 0u) {
            p_rm[idx] = r_rm[idx] + beta * p_rm[idx];
        }
    }
}
)METAL";

struct ExactKFwdTileParams {
    uint32_t b_start;
    uint32_t b_end;
    uint32_t acc_flag;
    uint32_t u32_aligned;
};

constexpr uint32_t kMetalFwdL2TileBytesR4 = 16384u;
constexpr uint32_t kMetalFwdL2TileBytesR2 = 4096u;

static bool metal_exact_k_ztz_env_enabled() {
    const char* env = std::getenv("JX_METAL_EXACT_K_ZTZ");
    if (!env || !env[0]) return true;
    if (env[0] == '0' || env[0] == 'f' || env[0] == 'F' || env[0] == 'n' || env[0] == 'N') {
        return false;
    }
    return true;
}

static bool use_metal_exact_k_fwd(uint32_t k) {
    return k >= 2u && k <= 5u && metal_exact_k_ztz_env_enabled();
}

static bool use_metal_exact_k_adj(uint32_t k) {
    return k >= 2u && k <= 8u && metal_exact_k_ztz_env_enabled();
}

} // namespace

struct JxMetalBed2BitCtx {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pso_gemv_k1 = nil;
    id<MTLComputePipelineState> pso_fwd_sg8 = nil;
    id<MTLComputePipelineState> pso_fwd_sg16 = nil;
    id<MTLComputePipelineState> pso_fwd_sg32 = nil;
    id<MTLComputePipelineState> pso_zt_k1 = nil;
    id<MTLComputePipelineState> pso_red_k1 = nil;
    id<MTLComputePipelineState> pso_zt_sg8 = nil;
    id<MTLComputePipelineState> pso_zt_sg16 = nil;
    id<MTLComputePipelineState> pso_zt_sg32 = nil;
    id<MTLComputePipelineState> pso_red_rm = nil;
    id<MTLComputePipelineState> pso_tr_cm_k[4] = {nil, nil, nil, nil};
    id<MTLComputePipelineState> pso_fwd_exact_k[4] = {nil, nil, nil, nil};
    id<MTLComputePipelineState> pso_zt_exact_contig_k[7] = {nil, nil, nil, nil, nil, nil, nil};
    id<MTLComputePipelineState> pso_zt_exact_indexed_k[7] = {nil, nil, nil, nil, nil, nil, nil};
    id<MTLComputePipelineState> pso_red_cm_k[7] = {nil, nil, nil, nil, nil, nil, nil};
    id<MTLComputePipelineState> pso_sumsq_sg8 = nil;
    id<MTLComputePipelineState> pso_sumsq_sg16 = nil;
    id<MTLComputePipelineState> pso_sumsq_sg32 = nil;
    id<MTLComputePipelineState> pso_unpack_panel = nil;
    id<MTLComputePipelineState> pso_unpack_panel_slice = nil;
    id<MTLComputePipelineState> pso_ld_diag_std = nil;
    id<MTLComputePipelineState> pso_ld_to_r2_sym = nil;
    id<MTLComputePipelineState> pso_unpack_panel_indexed = nil;
    id<MTLComputePipelineState> pso_panel_row_sumsq = nil;
    id<MTLComputePipelineState> pso_unpack_panel_f16 = nil;
    id<MTLComputePipelineState> pso_resident_ss = nil;
    id<MTLComputePipelineState> pso_resident_ss_batch = nil;
    id<MTLComputePipelineState> pso_resident_ss_batch_bin = nil;
    id<MTLComputePipelineState> pso_garfield_lut4 = nil;
    id<MTLComputePipelineState> pso_garfield_max6_bitset = nil;
    id<MTLComputePipelineState> pso_garfield_max6_blocks = nil;
    id<MTLComputePipelineState> pso_garfield_max6_blocks_reduce = nil;
    id<MTLComputePipelineState> pso_grm_int_score_pairs = nil;
    id<MTLComputePipelineState> pso_pcg_acc_y_df = nil;
    id<MTLComputePipelineState> pso_pcg_center_p_sum_part = nil;
    id<MTLComputePipelineState> pso_pcg_reduce_mean_fin = nil;
    id<MTLComputePipelineState> pso_pcg_center_p_apply = nil;
    id<MTLComputePipelineState> pso_pcg_step_sum_u_part = nil;
    id<MTLComputePipelineState> pso_pcg_step_denom_part = nil;
    id<MTLComputePipelineState> pso_pcg_step_finish_alpha = nil;
    id<MTLComputePipelineState> pso_pcg_step_update_xr_part = nil;
    id<MTLComputePipelineState> pso_pcg_step_finish_beta = nil;
    id<MTLComputePipelineState> pso_pcg_step_update_p = nil;
    id<MTLComputePipelineState> pso_imp_em_hmm_batch_t32_k9 = nil;
    id<MTLComputePipelineState> pso_imp_em_hmm_batch_t64_k5 = nil;
    id<MTLComputePipelineState> pso_imp_em_hmm_batch_k3 = nil;
    id<MTLComputePipelineState> pso_imp_em_hmm_batch_k4 = nil;
    id<MTLComputePipelineState> pso_imp_em_hmm_batch = nil;
    id<MTLComputePipelineState> pso_imp_em_hmm_tiled_batch_t32_k9 = nil;
    id<MTLComputePipelineState> pso_imp_em_hmm_tiled_batch_t64_k5 = nil;
    id<MTLComputePipelineState> pso_imp_em_hmm_tiled_batch_k3 = nil;
    id<MTLComputePipelineState> pso_imp_em_hmm_tiled_batch_k4 = nil;
    id<MTLComputePipelineState> pso_imp_em_hmm_tiled_batch = nil;
    id<MTLComputePipelineState> pso_imp_phase_baum_single = nil;
    id<MTLComputePipelineState> pso_imp_phase_baum_three_t32_k9 = nil;
    id<MTLComputePipelineState> pso_imp_phase_baum_three_t64_k5 = nil;
    id<MTLComputePipelineState> pso_imp_phase_baum_three_k3 = nil;
    id<MTLComputePipelineState> pso_imp_phase_baum_three_k4 = nil;
    id<MTLComputePipelineState> pso_imp_phase_baum_three = nil;
    id<MTLComputePipelineState> pso_imp_impute_fused = nil;
    std::string device_name;
    uint64_t max_working_set_bytes = 0;

    // Reusable staging/scratch buffers for batched imp EM-HMM.
    id<MTLBuffer> buf_imp_em_packed = nil;
    size_t cap_imp_em_packed = 0;
    id<MTLBuffer> buf_imp_em_tracks = nil;
    size_t cap_imp_em_tracks = 0;
    id<MTLBuffer> buf_imp_em_recomb = nil;
    size_t cap_imp_em_recomb = 0;
    id<MTLBuffer> buf_imp_em_dist = nil;
    size_t cap_imp_em_dist = 0;
    id<MTLBuffer> buf_imp_em_ckpt_fwd = nil;
    size_t cap_imp_em_ckpt_fwd = 0;
    id<MTLBuffer> buf_imp_em_ckpt_sum = nil;
    size_t cap_imp_em_ckpt_sum = 0;
    id<MTLBuffer> buf_imp_em_scratch_fwd = nil;
    size_t cap_imp_em_scratch_fwd = 0;
    id<MTLBuffer> buf_imp_em_out = nil;
    size_t cap_imp_em_out = 0;

    // Reusable staging/scratch buffers for batched imp PhaseBaum.
    id<MTLBuffer> buf_imp_pb_samples = nil;
    size_t cap_imp_pb_samples = 0;
    id<MTLBuffer> buf_imp_pb_clusters = nil;
    size_t cap_imp_pb_clusters = 0;
    id<MTLBuffer> buf_imp_pb_panel_chunks = nil;
    size_t cap_imp_pb_panel_chunks = 0;
    id<MTLBuffer> buf_imp_pb_target_chunks = nil;
    size_t cap_imp_pb_target_chunks = 0;
    id<MTLBuffer> buf_imp_pb_indices = nil;
    size_t cap_imp_pb_indices = 0;
    id<MTLBuffer> buf_imp_pb_beta = nil;
    size_t cap_imp_pb_beta = 0;
    id<MTLBuffer> buf_imp_pb_out = nil;
    size_t cap_imp_pb_out = 0;

    // Window-resident and batch buffers for Phase B3 fused GPU imputation.
    bool imp_imp_window_valid = false;
    uint32_t imp_imp_n_clusters = 0;
    uint32_t imp_imp_n_union_markers = 0;
    uint32_t imp_imp_n_ref_haps = 0;
    uint32_t imp_imp_ref_words = 0;
    uint32_t imp_imp_n_out_markers = 0;
    id<MTLBuffer> buf_imp_imp_clusters = nil;
    size_t cap_imp_imp_clusters = 0;
    id<MTLBuffer> buf_imp_imp_cluster_codes = nil;
    size_t cap_imp_imp_cluster_codes = 0;
    id<MTLBuffer> buf_imp_imp_cluster_members = nil;
    size_t cap_imp_imp_cluster_members = 0;
    id<MTLBuffer> buf_imp_imp_ref_bits = nil;
    size_t cap_imp_imp_ref_bits = 0;
    id<MTLBuffer> buf_imp_imp_union_to_out = nil;
    size_t cap_imp_imp_union_to_out = 0;
    id<MTLBuffer> buf_imp_imp_union_alpha = nil;
    size_t cap_imp_imp_union_alpha = 0;
    id<MTLBuffer> buf_imp_imp_haps = nil;
    size_t cap_imp_imp_haps = 0;
    id<MTLBuffer> buf_imp_imp_seg_offsets = nil;
    size_t cap_imp_imp_seg_offsets = 0;
    id<MTLBuffer> buf_imp_imp_donor_segs = nil;
    size_t cap_imp_imp_donor_segs = 0;
    id<MTLBuffer> buf_imp_imp_query_codes = nil;
    size_t cap_imp_imp_query_codes = 0;
    id<MTLBuffer> buf_imp_imp_ckpt_fwd = nil;
    size_t cap_imp_imp_ckpt_fwd = 0;
    id<MTLBuffer> buf_imp_imp_tile_fwd = nil;
    size_t cap_imp_imp_tile_fwd = 0;
    id<MTLBuffer> buf_imp_imp_out = nil;
    size_t cap_imp_imp_out = 0;

    // Reusable shared-memory staging buffers (guarded by mutex).
    mutable std::mutex staging_mu;
    id<MTLBuffer> buf_packed = nil;
    size_t cap_packed = 0;
    id<MTLBuffer> buf_luts = nil;
    size_t cap_luts = 0;
    id<MTLBuffer> buf_row_idx = nil;
    size_t cap_row_idx = 0;
    id<MTLBuffer> buf_out = nil;
    size_t cap_out = 0;
    // Reusable Z^T(Z V) scratch buffers.
    id<MTLBuffer> buf_v = nil;
    size_t cap_v = 0;
    id<MTLBuffer> buf_t = nil;
    size_t cap_t = 0;
    id<MTLBuffer> buf_partials = nil;
    size_t cap_partials = 0;
    id<MTLBuffer> buf_y = nil;
    size_t cap_y = 0;
    // Reusable host-side f64 accumulator for multi-slab ztz / gemm_adj.
    std::vector<double> ztz_acc_buf;
    // Reusable GRM MPS panel & output buffers.
    id<MTLBuffer> buf_grm_panel = nil;
    size_t cap_grm_panel = 0;
    id<MTLBuffer> buf_grm_out = nil;
    size_t cap_grm_out = 0;
    // Reusable FvLMM MPS GEMM panel buffers & kernel cache.
    id<MTLBuffer> buf_fvlmm_panel_z = nil;
    size_t cap_fvlmm_panel_z = 0;
    id<MTLBuffer> buf_fvlmm_y_rot = nil;
    size_t cap_fvlmm_y_rot = 0;
    std::unordered_map<uint64_t, MPSMatrixMultiplication*> fvlmm_mm_cache;
};

static uint64_t metal_host_available_memory_bytes() {
    long ps = sysconf(_SC_PAGESIZE);
    uint64_t page_size = (ps > 0) ? static_cast<uint64_t>(ps) : 4096ull;
    mach_port_t host_port = mach_host_self();
    if (host_port == MACH_PORT_NULL) {
        return 0u;
    }
    vm_statistics64_data_t vm_stat{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    kern_return_t kr = host_statistics64(
        host_port,
        HOST_VM_INFO64,
        reinterpret_cast<host_info64_t>(&vm_stat),
        &count
    );
    mach_port_deallocate(mach_task_self(), host_port);
    if (kr != KERN_SUCCESS) {
        return 0u;
    }
    uint64_t avail_pages = static_cast<uint64_t>(vm_stat.free_count)
        + static_cast<uint64_t>(vm_stat.inactive_count);
    return avail_pages * page_size;
}

static void metal_query_live_mem(
    id<MTLDevice> dev,
    uint64_t& out_total_bytes,
    uint64_t& out_free_bytes
) {
    if (dev == nil) {
        out_total_bytes = 0u;
        out_free_bytes = 0u;
        return;
    }
    uint64_t total = static_cast<uint64_t>([dev recommendedMaxWorkingSetSize]);
    uint64_t alloc = static_cast<uint64_t>([dev currentAllocatedSize]);
    uint64_t free_b = (total > alloc) ? (total - alloc) : 0u;
    if ([dev hasUnifiedMemory]) {
        uint64_t host_avail = metal_host_available_memory_bytes();
        if (host_avail > 0u && host_avail < free_b) {
            free_b = host_avail;
        }
    }
    out_total_bytes = total;
    out_free_bytes = free_b;
}

static inline uint64_t metal_usable_95pct_bytes(uint64_t avail_bytes) {
    return (avail_bytes / 20u) * 19u + ((avail_bytes % 20u) * 19u) / 20u;
}

static uint64_t metal_retained_staging_bytes_locked(const JxMetalBed2BitCtx* ctx) {
    if (!ctx) return 0u;
    return static_cast<uint64_t>(ctx->cap_packed)
        + static_cast<uint64_t>(ctx->cap_luts)
        + static_cast<uint64_t>(ctx->cap_row_idx)
        + static_cast<uint64_t>(ctx->cap_out)
        + static_cast<uint64_t>(ctx->cap_v)
        + static_cast<uint64_t>(ctx->cap_t)
        + static_cast<uint64_t>(ctx->cap_partials)
        + static_cast<uint64_t>(ctx->cap_y)
        + static_cast<uint64_t>(ctx->cap_grm_panel)
        + static_cast<uint64_t>(ctx->cap_grm_out)
        + static_cast<uint64_t>(ctx->cap_fvlmm_panel_z)
        + static_cast<uint64_t>(ctx->cap_fvlmm_y_rot)
        + static_cast<uint64_t>(ctx->cap_imp_em_packed)
        + static_cast<uint64_t>(ctx->cap_imp_em_tracks)
        + static_cast<uint64_t>(ctx->cap_imp_em_recomb)
        + static_cast<uint64_t>(ctx->cap_imp_em_dist)
        + static_cast<uint64_t>(ctx->cap_imp_em_ckpt_fwd)
        + static_cast<uint64_t>(ctx->cap_imp_em_ckpt_sum)
        + static_cast<uint64_t>(ctx->cap_imp_em_scratch_fwd)
        + static_cast<uint64_t>(ctx->cap_imp_em_out);
}

static uint64_t metal_live_budget_bytes_locked(const JxMetalBed2BitCtx* ctx) {
    if (!ctx || ctx->device == nil) return 0u;
    uint64_t total = 0u;
    uint64_t free_b = 0u;
    metal_query_live_mem(ctx->device, total, free_b);
    if (total == 0u) return 0u;
    const uint64_t retained = metal_retained_staging_bytes_locked(ctx);
    const uint64_t new_headroom = metal_usable_95pct_bytes(free_b);
    const uint64_t usable = (retained > UINT64_MAX - new_headroom)
        ? UINT64_MAX
        : (retained + new_headroom);
    return std::min<uint64_t>(usable, total);
}

static uint64_t metal_live_budget_bytes(const JxMetalBed2BitCtx* ctx) {
    if (!ctx) return 0u;
    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    return metal_live_budget_bytes_locked(ctx);
}

struct JxMetalRhsColStrip {
    uint32_t col_start = 0;
    uint32_t col_len = 0;
    uint32_t row_start = 0; // aligned down to multiple of 4 (16-byte offset)
    uint32_t row_len = 0;
};

struct JxMetalRhsMatrix {
    id<MTLBuffer> buf = nil;
    id<MTLBuffer> buf_cm = nil; // Pre-transposed [k, padded_n] for zero-transpose Exact-K Fwd (k = 2..5)
    uint32_t n = 0;
    uint32_t padded_n = 0;
    uint32_t k = 0;
    uint32_t k_tile = 1;
    uint32_t k_pad = 1;
    std::vector<JxMetalRhsColStrip> mps_strips;
};

struct JxMetalPackedMatrix {
    id<MTLBuffer> buf_packed = nil;
    id<MTLBuffer> buf_luts = nil;
    id<MTLBuffer> buf_row_idx = nil; // always non-nil (dummy 64B if unused)
    uint32_t m_rows = 0;
    uint32_t n = 0;
    uint32_t bytes_per_snp = 0;
    uint32_t padded_n = 0;
    uint32_t use_row_indices = 0;
};

static id<MTLComputePipelineState> make_pso(
    id<MTLDevice> device,
    id<MTLLibrary> lib,
    const char* name,
    char* err_buf,
    size_t err_cap
) {
    NSString* fn_name = [NSString stringWithUTF8String:name];
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (fn == nil) {
        write_err(err_buf, err_cap, std::string("Missing Metal kernel function: ") + name);
        return nil;
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        std::string msg = std::string("Failed to create pipeline for ") + name;
        if (err != nil) {
            msg += ": ";
            msg += [[err localizedDescription] UTF8String];
        }
        write_err(err_buf, err_cap, msg);
        return nil;
    }
    return pso;
}

// Executes Y(n, k) = Z_2bit(m_rows, n)^T * (Z_2bit(m_rows, n) * V(n, k))
// using caller-supplied GPU buffers for packed / luts / row_idx.
// Caller must hold `ctx->staging_mu`.
static inline void metal_pack_padded_f32_range(
    const float* src,
    float* dst,
    uint32_t r0,
    uint32_t r1,
    uint32_t k,
    uint32_t k_pad
) {
    for (uint32_t row = r0; row < r1; ++row) {
        const float* s_row = src + static_cast<size_t>(row) * static_cast<size_t>(k);
        float* d_row = dst + static_cast<size_t>(row) * static_cast<size_t>(k_pad);
        for (uint32_t col = 0u; col < k; ++col) {
            d_row[col] = s_row[col];
        }
        for (uint32_t col = k; col < k_pad; ++col) {
            d_row[col] = 0.0f;
        }
    }
}

static void metal_pack_padded_f32(
    const float* src,
    float* dst,
    uint32_t n,
    uint32_t padded_n,
    uint32_t k,
    uint32_t k_pad
) {
    constexpr uint32_t ROW_CHUNK = 4096u;
    const bool use_parallel = (static_cast<size_t>(n) * static_cast<size_t>(k) >= 65536u) && (n > ROW_CHUNK);
    if (k == k_pad) {
        if (use_parallel) {
            const size_t n_chunks = (static_cast<size_t>(n) + ROW_CHUNK - 1u) / ROW_CHUNK;
            dispatch_queue_t dqueue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            dispatch_apply(n_chunks, dqueue, ^(size_t c_idx) {
                const uint32_t r0 = static_cast<uint32_t>(c_idx * ROW_CHUNK);
                const uint32_t r1 = std::min<uint32_t>(n, r0 + ROW_CHUNK);
                const size_t off = static_cast<size_t>(r0) * static_cast<size_t>(k);
                const size_t cnt = static_cast<size_t>(r1 - r0) * static_cast<size_t>(k);
                std::memcpy(dst + off, src + off, cnt * sizeof(float));
            });
        } else if (n > 0u) {
            std::memcpy(dst, src, static_cast<size_t>(n) * static_cast<size_t>(k) * sizeof(float));
        }
    } else {
        if (use_parallel) {
            const size_t n_chunks = (static_cast<size_t>(n) + ROW_CHUNK - 1u) / ROW_CHUNK;
            dispatch_queue_t dqueue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            dispatch_apply(n_chunks, dqueue, ^(size_t c_idx) {
                const uint32_t r0 = static_cast<uint32_t>(c_idx * ROW_CHUNK);
                const uint32_t r1 = std::min<uint32_t>(n, r0 + ROW_CHUNK);
                metal_pack_padded_f32_range(src, dst, r0, r1, k, k_pad);
            });
        } else {
            metal_pack_padded_f32_range(src, dst, 0u, n, k, k_pad);
        }
    }
    if (padded_n > n) {
        std::memset(
            dst + static_cast<size_t>(n) * static_cast<size_t>(k_pad),
            0,
            static_cast<size_t>(padded_n - n) * static_cast<size_t>(k_pad) * sizeof(float)
        );
    }
}

static inline void metal_readback_y_f32_to_f64_range(
    const float* y_src,
    double* dst,
    uint32_t r0,
    uint32_t r1,
    uint32_t k,
    uint32_t k_pad,
    bool accumulate
) {
    if (accumulate) {
        for (uint32_t row = r0; row < r1; ++row) {
            const float* src_row = y_src + static_cast<size_t>(row) * static_cast<size_t>(k_pad);
            double* dst_row = dst + static_cast<size_t>(row) * static_cast<size_t>(k);
            for (uint32_t col = 0u; col < k; ++col) {
                dst_row[col] += static_cast<double>(src_row[col]);
            }
        }
    } else {
        for (uint32_t row = r0; row < r1; ++row) {
            const float* src_row = y_src + static_cast<size_t>(row) * static_cast<size_t>(k_pad);
            double* dst_row = dst + static_cast<size_t>(row) * static_cast<size_t>(k);
            for (uint32_t col = 0u; col < k; ++col) {
                dst_row[col] = static_cast<double>(src_row[col]);
            }
        }
    }
}

static void metal_readback_y_f32_to_f64(
    const float* y_src,
    double* dst,
    uint32_t n,
    uint32_t k,
    uint32_t k_pad,
    bool accumulate
) {
    constexpr uint32_t ROW_CHUNK = 4096u;
    const bool use_parallel = (static_cast<size_t>(n) * static_cast<size_t>(k) >= 65536u) && (n > ROW_CHUNK);
    if (use_parallel) {
        const size_t n_chunks = (static_cast<size_t>(n) + ROW_CHUNK - 1u) / ROW_CHUNK;
        dispatch_queue_t dqueue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply(n_chunks, dqueue, ^(size_t c_idx) {
            const uint32_t r0 = static_cast<uint32_t>(c_idx * ROW_CHUNK);
            const uint32_t r1 = std::min<uint32_t>(n, r0 + ROW_CHUNK);
            metal_readback_y_f32_to_f64_range(y_src, dst, r0, r1, k, k_pad, accumulate);
        });
    } else {
        metal_readback_y_f32_to_f64_range(y_src, dst, 0u, n, k, k_pad, accumulate);
    }
}

static void encode_metal_fwd_exact_k_cm(
    const JxMetalBed2BitCtx* ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> buf_packed,
    NSUInteger packed_off,
    id<MTLBuffer> buf_luts,
    NSUInteger luts_off,
    id<MTLBuffer> buf_q_cm,
    id<MTLBuffer> buf_t_out,
    id<MTLBuffer> buf_row_idx,
    NSUInteger ridx_off,
    const BedGemmParams& params
) {
    const uint32_t idx = params.K - 2u;
    [enc setComputePipelineState:ctx->pso_fwd_exact_k[idx]];
    [enc setBuffer:buf_packed offset:packed_off atIndex:0];
    [enc setBuffer:buf_luts offset:luts_off atIndex:1];
    [enc setBuffer:buf_q_cm offset:0 atIndex:2];
    [enc setBuffer:buf_t_out offset:0 atIndex:3];
    [enc setBytes:&params length:sizeof(params) atIndex:4];
    [enc setBuffer:buf_row_idx offset:ridx_off atIndex:5];
    const uint32_t rows_per_tg = (params.K <= 4u) ? 16u : 8u;
    const uint32_t tile_bytes = (params.K <= 4u) ? kMetalFwdL2TileBytesR4 : kMetalFwdL2TileBytesR2;
    const NSUInteger n_tgs = (params.M + rows_per_tg - 1u) / rows_per_tg;
    const bool base_u32_ok = ((packed_off & 3u) == 0u) && ((params.bytes_per_snp & 3u) == 0u);
    for (uint32_t b_start = 0u; b_start < params.bytes_per_snp; b_start += tile_bytes) {
        ExactKFwdTileParams tp{};
        tp.b_start = b_start;
        tp.b_end = std::min(params.bytes_per_snp, b_start + tile_bytes);
        tp.acc_flag = (b_start == 0u) ? 0u : 1u;
        tp.u32_aligned = (base_u32_ok && ((b_start & 3u) == 0u)) ? 1u : 0u;
        [enc setBytes:&tp length:sizeof(tp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

static void encode_metal_fwd_exact_k(
    const JxMetalBed2BitCtx* ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> buf_packed,
    NSUInteger packed_off,
    id<MTLBuffer> buf_luts,
    NSUInteger luts_off,
    id<MTLBuffer> buf_v_rm,
    id<MTLBuffer> buf_q_cm,
    id<MTLBuffer> buf_t_out,
    id<MTLBuffer> buf_row_idx,
    NSUInteger ridx_off,
    const BedGemmParams& params
) {
    const uint32_t idx = params.K - 2u;
    [enc setComputePipelineState:ctx->pso_tr_cm_k[idx]];
    [enc setBuffer:buf_v_rm offset:0 atIndex:0];
    [enc setBuffer:buf_q_cm offset:0 atIndex:1];
    [enc setBytes:&params length:sizeof(params) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((params.padded_n + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    encode_metal_fwd_exact_k_cm(
        ctx, enc, buf_packed, packed_off, buf_luts, luts_off,
        buf_q_cm, buf_t_out, buf_row_idx, ridx_off, params
    );
}

static void encode_metal_adj_exact_k(
    JxMetalBed2BitCtx* ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> buf_packed,
    NSUInteger packed_off,
    id<MTLBuffer> buf_luts,
    NSUInteger luts_off,
    id<MTLBuffer> buf_t_in,
    id<MTLBuffer> buf_partials,
    id<MTLBuffer> buf_row_idx,
    NSUInteger ridx_off,
    const BedGemmParams& params
) {
    const uint32_t idx = params.K - 2u;
    id<MTLComputePipelineState> pso = (params.use_row_indices != 0u)
        ? ctx->pso_zt_exact_indexed_k[idx]
        : ctx->pso_zt_exact_contig_k[idx];
    [enc setComputePipelineState:pso];
    [enc setBuffer:buf_packed offset:packed_off atIndex:0];
    [enc setBuffer:buf_luts offset:luts_off atIndex:1];
    [enc setBuffer:buf_t_in offset:0 atIndex:2];
    [enc setBuffer:buf_partials offset:0 atIndex:3];
    [enc setBytes:&params length:sizeof(params) atIndex:4];
    if (params.use_row_indices != 0u) {
        [enc setBuffer:buf_row_idx offset:ridx_off atIndex:5];
    }
    [enc dispatchThreadgroups:MTLSizeMake((params.bytes_per_snp + 127u) / 128u, params.n_strips, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void encode_metal_red_exact_k(
    JxMetalBed2BitCtx* ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> buf_partials,
    id<MTLBuffer> buf_y,
    const BedGemmParams& params
) {
    const uint32_t idx = params.K - 2u;
    [enc setComputePipelineState:ctx->pso_red_cm_k[idx]];
    [enc setBuffer:buf_partials offset:0 atIndex:0];
    [enc setBuffer:buf_y offset:0 atIndex:1];
    [enc setBytes:&params length:sizeof(params) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((params.bytes_per_snp + 127u) / 128u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static int run_ztz_on_buffers(
    JxMetalBed2BitCtx* ctx,
    id<MTLBuffer> buf_packed,
    id<MTLBuffer> buf_luts,
    id<MTLBuffer> buf_row_idx,
    uint32_t use_row_indices,
    uint32_t bytes_per_snp,
    uint32_t m_rows,
    uint32_t n,
    const float* v_rm,
    uint32_t k,
    double* out_y_f64,
    uint32_t accumulate_into_out,
    char* err_buf,
    size_t err_cap
) {
    uint32_t padded_n = bytes_per_snp * 4u;
    uint32_t k_tile = choose_k_tile(k);
    uint32_t k_pad = (k_tile == 1u) ? 1u : round_up_u32(k, k_tile);
    const bool exact_fwd = use_metal_exact_k_fwd(k);
    const bool exact_adj = use_metal_exact_k_adj(k);
    const uint32_t partials_k = (k_tile == 1u) ? 1u : (exact_adj ? k : k_pad);

    // Cap intermediate T = Z*V scratch buffer to ~128 MiB by slab-tiling over M when needed.
    constexpr size_t MAX_T_BYTES = 128u * 1024u * 1024u;
    size_t row_t_bytes = static_cast<size_t>(k_pad) * sizeof(float);
    uint32_t max_slab_rows = static_cast<uint32_t>(
        std::max<size_t>(32u, (MAX_T_BYTES / std::max<size_t>(row_t_bytes, 4u)) & ~static_cast<size_t>(31u))
    );
    uint32_t slab_rows_cap = std::min(m_rows, max_slab_rows);

    size_t v_bytes = static_cast<size_t>(padded_n) * static_cast<size_t>(k_pad) * sizeof(float);
    size_t t_bytes = static_cast<size_t>(slab_rows_cap) * static_cast<size_t>(k_pad) * sizeof(float);
    uint32_t max_strips = choose_n_strips(slab_rows_cap, padded_n, partials_k);
    size_t partials_bytes = static_cast<size_t>(max_strips) * static_cast<size_t>(padded_n) * static_cast<size_t>(partials_k) * sizeof(float);
    size_t y_bytes = v_bytes;

    if (!ensure_shared_buffer(ctx->device, ctx->buf_v, ctx->cap_v, v_bytes, err_buf, err_cap) ||
        !ensure_shared_buffer(ctx->device, ctx->buf_t, ctx->cap_t, t_bytes, err_buf, err_cap) ||
        !ensure_shared_buffer(ctx->device, ctx->buf_partials, ctx->cap_partials, partials_bytes, err_buf, err_cap) ||
        !ensure_shared_buffer(ctx->device, ctx->buf_y, ctx->cap_y, y_bytes, err_buf, err_cap)) {
        return -4;
    }

    const bool stage_timing = ztz_stage_timing_enabled();
    const auto wall_t0 = stage_timing
        ? std::chrono::steady_clock::now()
        : std::chrono::steady_clock::time_point{};

    // Pack V(n, k) into zero-padded [padded_n, k_pad] shared buffer in parallel
    // without redundant full-buffer memset.
    float* v_dst = static_cast<float*>([ctx->buf_v contents]);
    metal_pack_padded_f32(v_rm, v_dst, n, padded_n, k, k_pad);

    double fwd_gpu_ms = 0.0;
    double zt_gpu_ms = 0.0;
    double red_gpu_ms = 0.0;
    double y_read_ms = 0.0;
    uint32_t n_slabs = 0u;

    // When all rows fit in a single slab (typical for M <= 4M, k_pad=8), write
    // directly into `out_y_f64` after GPU completion (still atomic on failure,
    // zero heap allocation or extra copy). For multi-slab runs, reuse
    // `ctx->ztz_acc_buf` so `out_y_f64` is only mutated after every slab succeeds.
    const size_t out_elems = static_cast<size_t>(n) * static_cast<size_t>(k);
    const bool single_slab = (m_rows <= slab_rows_cap);
    if (!single_slab && ctx->ztz_acc_buf.size() < out_elems) {
        ctx->ztz_acc_buf.resize(out_elems);
    }

    auto encode_stage1_for = [&](id<MTLComputeCommandEncoder> enc, const BedGemmParams& params, NSUInteger packed_off, NSUInteger luts_off, NSUInteger ridx_off) {
        if (k_tile == 1u) {
            [enc setComputePipelineState:ctx->pso_gemv_k1];
            [enc setBuffer:buf_packed offset:packed_off atIndex:0];
            [enc setBuffer:buf_luts offset:luts_off atIndex:1];
            [enc setBuffer:ctx->buf_v offset:0 atIndex:2];
            [enc setBuffer:ctx->buf_t offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc setBuffer:buf_row_idx offset:ridx_off atIndex:5];
            constexpr NSUInteger simds_per_tg = 4;
            NSUInteger n_tgs = (params.M + simds_per_tg - 1u) / simds_per_tg;
            [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32 * simds_per_tg, 1, 1)];
        } else if (exact_fwd) {
            encode_metal_fwd_exact_k(
                ctx, enc, buf_packed, packed_off, buf_luts, luts_off,
                ctx->buf_v, ctx->buf_partials, ctx->buf_t, buf_row_idx, ridx_off, params
            );
        } else {
            id<MTLComputePipelineState> pso_fwd =
                (k_tile == 8u) ? ctx->pso_fwd_sg8
                : (k_tile == 16u) ? ctx->pso_fwd_sg16
                : ctx->pso_fwd_sg32;
            [enc setComputePipelineState:pso_fwd];
            [enc setBuffer:buf_packed offset:packed_off atIndex:0];
            [enc setBuffer:buf_luts offset:luts_off atIndex:1];
            [enc setBuffer:ctx->buf_v offset:0 atIndex:2];
            [enc setBuffer:ctx->buf_t offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc setBuffer:buf_row_idx offset:ridx_off atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(k_pad / k_tile, (params.M + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    };
    auto encode_stage2_for = [&](id<MTLComputeCommandEncoder> enc, const BedGemmParams& params, NSUInteger packed_off, NSUInteger luts_off, NSUInteger ridx_off) {
        if (k_tile == 1u) {
            [enc setComputePipelineState:ctx->pso_zt_k1];
            [enc setBuffer:buf_packed offset:packed_off atIndex:0];
            [enc setBuffer:buf_luts offset:luts_off atIndex:1];
            [enc setBuffer:ctx->buf_t offset:0 atIndex:2];
            [enc setBuffer:ctx->buf_partials offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc setBuffer:buf_row_idx offset:ridx_off atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((bytes_per_snp + 63u) / 64u, params.n_strips, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else if (exact_adj) {
            encode_metal_adj_exact_k(
                ctx, enc, buf_packed, packed_off, buf_luts, luts_off,
                ctx->buf_t, ctx->buf_partials, buf_row_idx, ridx_off, params
            );
        } else {
            id<MTLComputePipelineState> pso_zt =
                (k_tile == 8u) ? ctx->pso_zt_sg8
                : (k_tile == 16u) ? ctx->pso_zt_sg16
                : ctx->pso_zt_sg32;
            [enc setComputePipelineState:pso_zt];
            [enc setBuffer:buf_packed offset:packed_off atIndex:0];
            [enc setBuffer:buf_luts offset:luts_off atIndex:1];
            [enc setBuffer:ctx->buf_t offset:0 atIndex:2];
            [enc setBuffer:ctx->buf_partials offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc setBuffer:buf_row_idx offset:ridx_off atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((bytes_per_snp + 7u) / 8u, params.n_strips, k_pad / k_tile)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    };
    auto encode_stage3_for = [&](id<MTLComputeCommandEncoder> enc, const BedGemmParams& params) {
        if (k_tile == 1u) {
            [enc setComputePipelineState:ctx->pso_red_k1];
            [enc setBuffer:ctx->buf_partials offset:0 atIndex:0];
            [enc setBuffer:ctx->buf_y offset:0 atIndex:1];
            [enc setBytes:&params length:sizeof(params) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((bytes_per_snp + 63u) / 64u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else if (exact_adj) {
            encode_metal_red_exact_k(ctx, enc, ctx->buf_partials, ctx->buf_y, params);
        } else {
            [enc setComputePipelineState:ctx->pso_red_rm];
            [enc setBuffer:ctx->buf_partials offset:0 atIndex:0];
            [enc setBuffer:ctx->buf_y offset:0 atIndex:1];
            [enc setBytes:&params length:sizeof(params) atIndex:2];
            NSUInteger tg_x = std::min<NSUInteger>(k_pad, 32u);
            NSUInteger tg_y = 8u;
            [enc dispatchThreadgroups:MTLSizeMake((k_pad + tg_x - 1u) / tg_x, (padded_n + tg_y - 1u) / tg_y, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, 1)];
        }
    };

    for (uint32_t slab_start = 0u; slab_start < m_rows; slab_start += slab_rows_cap) {
        ++n_slabs;
        uint32_t cur_m = std::min(slab_rows_cap, m_rows - slab_start);
        uint32_t n_strips = choose_n_strips(cur_m, padded_n, partials_k);
        uint32_t strip_rows = (cur_m + n_strips - 1u) / n_strips;

        // When contiguous (use_row_indices == 0), offset packed by slab_start * bps (multiple of 32B).
        // When indexed (use_row_indices == 1), keep packed at offset 0 and offset row_indices by slab_start.
        NSUInteger packed_off = (use_row_indices == 0u)
            ? static_cast<NSUInteger>(static_cast<uint64_t>(slab_start) * static_cast<uint64_t>(bytes_per_snp))
            : 0u;
        NSUInteger luts_off = static_cast<NSUInteger>(static_cast<uint64_t>(slab_start) * 4u * sizeof(float));
        NSUInteger ridx_off = (use_row_indices != 0u)
            ? static_cast<NSUInteger>(static_cast<uint64_t>(slab_start) * sizeof(uint32_t))
            : 0u;

        BedGemmParams params{};
        params.M = cur_m;
        params.N = n;
        params.bytes_per_snp = bytes_per_snp;
        params.padded_n = padded_n;
        params.K = k;
        params.K_pad = k_pad;
        params.K_out_stride = k_pad;
        params.use_row_indices = use_row_indices;
        params.n_strips = n_strips;
        params.strip_rows = strip_rows;

        if (!stage_timing) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                write_err(err_buf, err_cap, "Metal failed to create command buffer for ztz");
                return -5;
            }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                write_err(err_buf, err_cap, "Metal failed to create compute encoder for ztz");
                return -6;
            }
            encode_stage1_for(enc, params, packed_off, luts_off, ridx_off);
            encode_stage2_for(enc, params, packed_off, luts_off, ridx_off);
            encode_stage3_for(enc, params);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                NSError* err = [cb error];
                std::string msg = "Metal ztz command buffer failed";
                if (err != nil) {
                    msg += ": ";
                    msg += [[err localizedDescription] UTF8String];
                }
                write_err(err_buf, err_cap, msg);
                return -7;
            }
        } else {
            auto run_one_stage = [&](auto&& encode_fn, double& gpu_ms_acc) -> int {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    write_err(err_buf, err_cap, "Metal failed to create command buffer for ztz");
                    return -5;
                }
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (enc == nil) {
                    write_err(err_buf, err_cap, "Metal failed to create compute encoder for ztz");
                    return -6;
                }
                encode_fn(enc);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if ([cb status] != MTLCommandBufferStatusCompleted) {
                    NSError* err = [cb error];
                    std::string msg = "Metal ztz command buffer failed";
                    if (err != nil) {
                        msg += ": ";
                        msg += [[err localizedDescription] UTF8String];
                    }
                    write_err(err_buf, err_cap, msg);
                    return -7;
                }
                double gs = [cb GPUStartTime];
                double ge = [cb GPUEndTime];
                if (ge >= gs) {
                    gpu_ms_acc += (ge - gs) * 1e3;
                }
                return 0;
            };
            int rc = run_one_stage([&](id<MTLComputeCommandEncoder> enc) { encode_stage1_for(enc, params, packed_off, luts_off, ridx_off); }, fwd_gpu_ms);
            if (rc != 0) return rc;
            rc = run_one_stage([&](id<MTLComputeCommandEncoder> enc) { encode_stage2_for(enc, params, packed_off, luts_off, ridx_off); }, zt_gpu_ms);
            if (rc != 0) return rc;
            rc = run_one_stage([&](id<MTLComputeCommandEncoder> enc) { encode_stage3_for(enc, params); }, red_gpu_ms);
            if (rc != 0) return rc;
        }

        const auto y_t0 = stage_timing
            ? std::chrono::steady_clock::now()
            : std::chrono::steady_clock::time_point{};
        const float* y_src = static_cast<const float*>([ctx->buf_y contents]);
        if (single_slab) {
            metal_readback_y_f32_to_f64(
                y_src, out_y_f64, n, k, k_pad, accumulate_into_out != 0u
            );
        } else {
            metal_readback_y_f32_to_f64(
                y_src, ctx->ztz_acc_buf.data(), n, k, k_pad, slab_start != 0u
            );
        }
        if (stage_timing) {
            y_read_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - y_t0
            ).count();
        }
    }

    if (!single_slab) {
        if (accumulate_into_out == 0u) {
            std::memcpy(out_y_f64, ctx->ztz_acc_buf.data(), out_elems * sizeof(double));
        } else {
            const double* acc_ptr = ctx->ztz_acc_buf.data();
            for (size_t i = 0; i < out_elems; ++i) {
                out_y_f64[i] += acc_ptr[i];
            }
        }
    }

    if (stage_timing) {
        const double wall_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - wall_t0
        ).count();
        const double packed_gb = static_cast<double>(m_rows) * static_cast<double>(bytes_per_snp) / 1e9;
        std::fprintf(
            stderr,
            "[metal_ztz] M=%u N=%u bps=%u k=%u(pad=%u) slabs=%u fwd_gpu=%.2fms (%.1f GB/s) zt_gpu=%.2fms (%.1f GB/s) red_gpu=%.2fms y_read=%.2fms wall=%.2fms\n",
            m_rows,
            n,
            bytes_per_snp,
            k,
            k_pad,
            n_slabs,
            fwd_gpu_ms,
            fwd_gpu_ms > 0.0 ? (packed_gb / (fwd_gpu_ms * 1e-3)) : 0.0,
            zt_gpu_ms,
            zt_gpu_ms > 0.0 ? (packed_gb / (zt_gpu_ms * 1e-3)) : 0.0,
            red_gpu_ms,
            y_read_ms,
            wall_ms
        );
    }

    return 0;
}

static NSArray<id<MTLDevice>>* list_metal_devices() {
    NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
    if (all != nil && [all count] > 0) {
        return all;
    }
    id<MTLDevice> def = MTLCreateSystemDefaultDevice();
    if (def != nil) {
        return @[def];
    }
    return @[];
}

extern "C" {

uint32_t jx_metal_bed2bit_device_count(void) {
    @autoreleasepool {
        return static_cast<uint32_t>([list_metal_devices() count]);
    }
}

int jx_metal_bed2bit_device_info(
    uint32_t idx,
    char* name_buf,
    size_t name_cap,
    uint64_t* out_free_bytes,
    uint64_t* out_total_bytes
) {
    @autoreleasepool {
        NSArray<id<MTLDevice>>* devs = list_metal_devices();
        if (idx >= [devs count]) {
            return -1;
        }
        id<MTLDevice> dev = devs[idx];
        std::string name = [[dev name] UTF8String];
        if (name_buf && name_cap > 0) {
            size_t n = std::min(name_cap - 1, name.size());
            std::memcpy(name_buf, name.data(), n);
            name_buf[n] = '\0';
        }
        uint64_t total = 0u;
        uint64_t free_b = 0u;
        metal_query_live_mem(dev, total, free_b);
        if (out_total_bytes) *out_total_bytes = total;
        if (out_free_bytes) *out_free_bytes = free_b;
        return 0;
    }
}

JxMetalBed2BitCtx* jx_metal_bed2bit_create(
    const char* msl_source,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!msl_source) {
            write_err(err_buf, err_cap, "null MSL source");
            return nullptr;
        }
        id<MTLDevice> device = nil;
        const char* raw_id = std::getenv("JX_METAL_DEVICE_ID");
        if (!raw_id || raw_id[0] == '\0') {
            raw_id = std::getenv("JX_GPU_DEVICE_ID");
        }
        if (raw_id && raw_id[0] != '\0') {
            char* endp = nullptr;
            long req = std::strtol(raw_id, &endp, 10);
            NSArray<id<MTLDevice>>* devs = list_metal_devices();
            if (endp == raw_id || req < 0 || static_cast<NSUInteger>(req) >= [devs count]) {
                write_err(
                    err_buf, err_cap,
                    std::string("Requested Metal device index ") + raw_id + " out of range (available="
                        + std::to_string([devs count]) + ")"
                );
                return nullptr;
            }
            device = devs[static_cast<NSUInteger>(req)];
        } else {
            device = MTLCreateSystemDefaultDevice();
        }
        if (device == nil) {
            write_err(err_buf, err_cap, "No Metal GPU device available");
            return nullptr;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (queue == nil) {
            write_err(err_buf, err_cap, "Failed to create Metal command queue");
            return nullptr;
        }

        NSError* compile_err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
        NSString* src = [NSString stringWithUTF8String:msl_source];
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&compile_err];
        if (lib == nil) {
            std::string msg = "Metal shader compilation failed";
            if (compile_err != nil) {
                msg += ": ";
                msg += [[compile_err localizedDescription] UTF8String];
            }
            write_err(err_buf, err_cap, msg);
            return nullptr;
        }

        auto* ctx = new JxMetalBed2BitCtx();
        ctx->device = device;
        ctx->queue = queue;
        ctx->device_name = [[device name] UTF8String];
        ctx->max_working_set_bytes = static_cast<uint64_t>([device recommendedMaxWorkingSetSize]);

        ctx->pso_gemv_k1 = make_pso(device, lib, "bed2bit_gemv_k1", err_buf, err_cap);
        ctx->pso_fwd_sg8 = make_pso(device, lib, "bed2bit_gemm_fwd_sg8", err_buf, err_cap);
        ctx->pso_fwd_sg16 = make_pso(device, lib, "bed2bit_gemm_fwd_sg16", err_buf, err_cap);
        ctx->pso_fwd_sg32 = make_pso(device, lib, "bed2bit_gemm_fwd_sg32", err_buf, err_cap);
        ctx->pso_zt_k1 = make_pso(device, lib, "bed2bit_zt_k1_strip", err_buf, err_cap);
        ctx->pso_red_k1 = make_pso(device, lib, "bed2bit_reduce_k1", err_buf, err_cap);
        ctx->pso_zt_sg8 = make_pso(device, lib, "bed2bit_zt_sg8_strip", err_buf, err_cap);
        ctx->pso_zt_sg16 = make_pso(device, lib, "bed2bit_zt_sg16_strip", err_buf, err_cap);
        ctx->pso_zt_sg32 = make_pso(device, lib, "bed2bit_zt_sg32_strip", err_buf, err_cap);
        ctx->pso_red_rm = make_pso(device, lib, "bed2bit_reduce_rm", err_buf, err_cap);
        ctx->pso_sumsq_sg8 = make_pso(device, lib, "bed2bit_fvlmm_row_sumsq_sg8", err_buf, err_cap);
        ctx->pso_sumsq_sg16 = make_pso(device, lib, "bed2bit_fvlmm_row_sumsq_sg16", err_buf, err_cap);
        ctx->pso_sumsq_sg32 = make_pso(device, lib, "bed2bit_fvlmm_row_sumsq_sg32", err_buf, err_cap);
        ctx->pso_unpack_panel = make_pso(device, lib, "bed2bit_unpack_panel_f32", err_buf, err_cap);
        ctx->pso_unpack_panel_slice = make_pso(device, lib, "bed2bit_unpack_panel_slice_f32", err_buf, err_cap);
        ctx->pso_ld_diag_std = make_pso(device, lib, "ld_gram_diag_std_f32", err_buf, err_cap);
        ctx->pso_ld_to_r2_sym = make_pso(device, lib, "ld_gram_to_r2_sym_f32", err_buf, err_cap);
        ctx->pso_unpack_panel_indexed = make_pso(device, lib, "bed2bit_unpack_panel_indexed_f32", err_buf, err_cap);
        ctx->pso_panel_row_sumsq = make_pso(device, lib, "bed2bit_panel_row_sumsq_f32", err_buf, err_cap);
        ctx->pso_unpack_panel_f16 = make_pso(device, lib, "bed2bit_unpack_panel_f16", err_buf, err_cap);
        ctx->pso_resident_ss = make_pso(device, lib, "bed2bit_resident_ss", err_buf, err_cap);
        ctx->pso_resident_ss_batch = make_pso(device, lib, "bed2bit_resident_ss_batch", err_buf, err_cap);
        ctx->pso_resident_ss_batch_bin = make_pso(device, lib, "bed2bit_resident_ss_batch_bin", err_buf, err_cap);
        ctx->pso_garfield_lut4 = make_pso(device, lib, "garfield_build_lut4_i32", err_buf, err_cap);
        ctx->pso_garfield_max6_bitset = make_pso(device, lib, "garfield_max6_bitset_f32", err_buf, err_cap);
        ctx->pso_garfield_max6_blocks = make_pso(device, lib, "garfield_max6_bitset_blocks_f32", err_buf, err_cap);
        ctx->pso_garfield_max6_blocks_reduce = make_pso(device, lib, "garfield_max6_bitset_blocks_reduce_f32", err_buf, err_cap);
        bool exact_k_ok = true;
        for (uint32_t ek = 2u; ek <= 8u; ++ek) {
            const uint32_t idx = ek - 2u;
            const std::string ks = std::to_string(ek);
            if (ek <= 5u) {
                ctx->pso_tr_cm_k[idx] = make_pso(device, lib, ("bed2bit_transpose_rm_to_cm_k" + ks).c_str(), err_buf, err_cap);
                ctx->pso_fwd_exact_k[idx] = make_pso(device, lib, ("bed2bit_gemm_fwd_exact_k" + ks).c_str(), err_buf, err_cap);
                if (!ctx->pso_tr_cm_k[idx] || !ctx->pso_fwd_exact_k[idx]) {
                    exact_k_ok = false;
                    break;
                }
            }
            ctx->pso_zt_exact_contig_k[idx] = make_pso(device, lib, ("bed2bit_zt_exact_k" + ks + "_contig").c_str(), err_buf, err_cap);
            ctx->pso_zt_exact_indexed_k[idx] = make_pso(device, lib, ("bed2bit_zt_exact_k" + ks + "_indexed").c_str(), err_buf, err_cap);
            ctx->pso_red_cm_k[idx] = make_pso(device, lib, ("bed2bit_reduce_cm_k" + ks).c_str(), err_buf, err_cap);
            if (!ctx->pso_zt_exact_contig_k[idx] || !ctx->pso_zt_exact_indexed_k[idx] ||
                !ctx->pso_red_cm_k[idx]) {
                exact_k_ok = false;
                break;
            }
        }

        if (!ctx->pso_gemv_k1 || !ctx->pso_fwd_sg8 || !ctx->pso_fwd_sg16 || !ctx->pso_fwd_sg32 ||
            !ctx->pso_zt_k1 || !ctx->pso_red_k1 || !ctx->pso_zt_sg8 || !ctx->pso_zt_sg16 ||
            !ctx->pso_zt_sg32 || !ctx->pso_red_rm || !ctx->pso_sumsq_sg8 ||
            !ctx->pso_sumsq_sg16 || !ctx->pso_sumsq_sg32 || !ctx->pso_unpack_panel ||
            !ctx->pso_unpack_panel_slice || !ctx->pso_ld_diag_std || !ctx->pso_ld_to_r2_sym ||
            !ctx->pso_unpack_panel_indexed || !ctx->pso_panel_row_sumsq ||
            !ctx->pso_unpack_panel_f16 || !ctx->pso_resident_ss ||
            !ctx->pso_resident_ss_batch || !ctx->pso_resident_ss_batch_bin ||
            !ctx->pso_garfield_lut4 || !ctx->pso_garfield_max6_bitset || !ctx->pso_garfield_max6_blocks ||
            !ctx->pso_garfield_max6_blocks_reduce || !exact_k_ok) {
            delete ctx;
            return nullptr;
        }

        // Compile strict IEEE-754 (fastMathEnabled = NO) library for grm_int double-float q_pairs.
        {
            MTLCompileOptions* opts_strict = [[MTLCompileOptions alloc] init];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts_strict.fastMathEnabled = NO;
#pragma clang diagnostic pop
            NSError* strict_err = nil;
            NSString* strict_src = [NSString stringWithUTF8String:kMetalGrmIntPairsMsl];
            id<MTLLibrary> strict_lib =
                [device newLibraryWithSource:strict_src options:opts_strict error:&strict_err];
            if (strict_lib != nil) {
                ctx->pso_grm_int_score_pairs =
                    make_pso(device, strict_lib, "grm_int_score_pairs_simd", nullptr, 0u);
            }
            NSError* pcg_err = nil;
            NSString* pcg_src = [NSString stringWithUTF8String:kMetalPcgResidentMsl];
            id<MTLLibrary> pcg_lib =
                [device newLibraryWithSource:pcg_src options:opts_strict error:&pcg_err];
            if (pcg_lib != nil) {
                ctx->pso_pcg_acc_y_df = make_pso(device, pcg_lib, "pcg_acc_y_df", nullptr, 0u);
                ctx->pso_pcg_center_p_sum_part = make_pso(device, pcg_lib, "pcg_center_p_sum_part", nullptr, 0u);
                ctx->pso_pcg_reduce_mean_fin = make_pso(device, pcg_lib, "pcg_reduce_mean_fin", nullptr, 0u);
                ctx->pso_pcg_center_p_apply = make_pso(device, pcg_lib, "pcg_center_p_apply", nullptr, 0u);
                ctx->pso_pcg_step_sum_u_part = make_pso(device, pcg_lib, "pcg_step_sum_u_part", nullptr, 0u);
                ctx->pso_pcg_step_denom_part = make_pso(device, pcg_lib, "pcg_step_denom_part", nullptr, 0u);
                ctx->pso_pcg_step_finish_alpha = make_pso(device, pcg_lib, "pcg_step_finish_alpha", nullptr, 0u);
                ctx->pso_pcg_step_update_xr_part = make_pso(device, pcg_lib, "pcg_step_update_xr_part", nullptr, 0u);
                ctx->pso_pcg_step_finish_beta = make_pso(device, pcg_lib, "pcg_step_finish_beta", nullptr, 0u);
                ctx->pso_pcg_step_update_p = make_pso(device, pcg_lib, "pcg_step_update_p", nullptr, 0u);
            }
            NSError* imp_em_err = nil;
            NSString* imp_em_src = [NSString stringWithUTF8String:kMetalImpEmHmmMsl];
            id<MTLLibrary> imp_em_lib =
                [device newLibraryWithSource:imp_em_src options:opts_strict error:&imp_em_err];
            if (imp_em_lib != nil) {
                ctx->pso_imp_em_hmm_batch_t32_k9 =
                    make_pso(device, imp_em_lib, "imp_em_hmm_batch_t32_k9_f32", nullptr, 0u);
                ctx->pso_imp_em_hmm_batch_t64_k5 =
                    make_pso(device, imp_em_lib, "imp_em_hmm_batch_t64_k5_f32", nullptr, 0u);
                ctx->pso_imp_em_hmm_batch_k3 =
                    make_pso(device, imp_em_lib, "imp_em_hmm_batch_k3_f32", nullptr, 0u);
                ctx->pso_imp_em_hmm_batch_k4 =
                    make_pso(device, imp_em_lib, "imp_em_hmm_batch_k4_f32", nullptr, 0u);
                ctx->pso_imp_em_hmm_batch =
                    make_pso(device, imp_em_lib, "imp_em_hmm_batch_f32", nullptr, 0u);
                ctx->pso_imp_em_hmm_tiled_batch_t32_k9 =
                    make_pso(device, imp_em_lib, "imp_em_hmm_tiled_batch_t32_k9_f32", nullptr, 0u);
                ctx->pso_imp_em_hmm_tiled_batch_t64_k5 =
                    make_pso(device, imp_em_lib, "imp_em_hmm_tiled_batch_t64_k5_f32", nullptr, 0u);
                ctx->pso_imp_em_hmm_tiled_batch_k3 =
                    make_pso(device, imp_em_lib, "imp_em_hmm_tiled_batch_k3_f32", nullptr, 0u);
                ctx->pso_imp_em_hmm_tiled_batch_k4 =
                    make_pso(device, imp_em_lib, "imp_em_hmm_tiled_batch_k4_f32", nullptr, 0u);
                ctx->pso_imp_em_hmm_tiled_batch =
                    make_pso(device, imp_em_lib, "imp_em_hmm_tiled_batch_f32", nullptr, 0u);
                ctx->pso_imp_phase_baum_single =
                    make_pso(device, imp_em_lib, "imp_phase_baum_single_track_f32", nullptr, 0u);
                ctx->pso_imp_phase_baum_three_t32_k9 =
                    make_pso(device, imp_em_lib, "imp_phase_baum_three_track_t32_k9_f32", nullptr, 0u);
                ctx->pso_imp_phase_baum_three_t64_k5 =
                    make_pso(device, imp_em_lib, "imp_phase_baum_three_track_t64_k5_f32", nullptr, 0u);
                ctx->pso_imp_phase_baum_three_k3 =
                    make_pso(device, imp_em_lib, "imp_phase_baum_three_track_k3_f32", nullptr, 0u);
                ctx->pso_imp_phase_baum_three_k4 =
                    make_pso(device, imp_em_lib, "imp_phase_baum_three_track_k4_f32", nullptr, 0u);
                ctx->pso_imp_phase_baum_three =
                    make_pso(device, imp_em_lib, "imp_phase_baum_three_track_f32", nullptr, 0u);
                ctx->pso_imp_impute_fused =
                    make_pso(device, imp_em_lib, "imp_impute_fused_f32", nullptr, 0u);
            }
        }
        return ctx;
    }
}

void jx_metal_bed2bit_destroy(JxMetalBed2BitCtx* ctx) {
    if (!ctx) return;
    @autoreleasepool {
        ctx->fvlmm_mm_cache.clear();
        delete ctx;
    }
}

int jx_metal_bed2bit_device_name(
    const JxMetalBed2BitCtx* ctx,
    char* out_buf,
    size_t out_cap
) {
    if (!ctx || !out_buf || out_cap == 0) return -1;
    size_t n = std::min(out_cap - 1, ctx->device_name.size());
    std::memcpy(out_buf, ctx->device_name.data(), n);
    out_buf[n] = '\0';
    return static_cast<int>(n);
}

uint64_t jx_metal_bed2bit_max_working_set_bytes(const JxMetalBed2BitCtx* ctx) {
    return metal_live_budget_bytes(ctx);
}

static void sim_shared_buffer_step(
    size_t& cur_cap,
    size_t need_bytes,
    uint64_t& max_transient
) {
    const size_t alloc_bytes = std::max<size_t>(need_bytes, 64u);
    if (cur_cap < alloc_bytes) {
        const size_t grown = std::max(alloc_bytes, cur_cap + (cur_cap >> 2));
        if (cur_cap > 0u) {
            max_transient = std::max<uint64_t>(max_transient, static_cast<uint64_t>(cur_cap));
        }
        cur_cap = grown;
    }
}

uint64_t jx_metal_bed2bit_current_staging_bytes(JxMetalBed2BitCtx* ctx) {
    if (!ctx) return 0u;
    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    return static_cast<uint64_t>(ctx->cap_packed)
        + static_cast<uint64_t>(ctx->cap_luts)
        + static_cast<uint64_t>(ctx->cap_row_idx)
        + static_cast<uint64_t>(ctx->cap_out)
        + static_cast<uint64_t>(ctx->cap_v)
        + static_cast<uint64_t>(ctx->cap_t)
        + static_cast<uint64_t>(ctx->cap_partials)
        + static_cast<uint64_t>(ctx->cap_y)
        + static_cast<uint64_t>(ctx->cap_grm_panel)
        + static_cast<uint64_t>(ctx->cap_grm_out)
        + static_cast<uint64_t>(ctx->cap_fvlmm_panel_z)
        + static_cast<uint64_t>(ctx->cap_fvlmm_y_rot);
}

// Simulates the exact two-stage RSVD Metal execution sequence on a snapshot of
// `ctx`'s retained staging buffer capacities:
//   Stage 1: `gemm_adj` with `init_rows` (init_proj = Z^T * Omega_m)
//   Stage 2: `ztz` with `ztz_rows` (power iterations / Gram = Z^T * (Z * Q))
// Captures historical retained capacities, 25% growth headroom, and transient
// old+new buffer overlap when Stage 2 grows buffers allocated in Stage 1.
void jx_metal_bed2bit_rsvd_scratch_peaks(
    JxMetalBed2BitCtx* ctx,
    uint32_t init_rows,
    uint32_t ztz_rows,
    uint32_t n,
    uint32_t k,
    uint32_t include_streaming_staging,
    uint64_t* out_init_peak,
    uint64_t* out_ztz_peak
) {
    if (out_init_peak) *out_init_peak = 0u;
    if (out_ztz_peak) *out_ztz_peak = 0u;
    if (!ctx || n == 0u || k == 0u) {
        return;
    }
    const uint32_t bps = (n + 3u) / 4u;
    const uint32_t padded_n = bps * 4u;
    const uint32_t k_tile = choose_k_tile(k);
    const uint32_t k_pad = (k_tile == 1u) ? 1u : round_up_u32(k, k_tile);

    constexpr size_t MAX_T_BYTES = 128u * 1024u * 1024u;
    const size_t row_t_bytes = static_cast<size_t>(k_pad) * sizeof(float);
    const uint32_t max_slab_rows = static_cast<uint32_t>(
        std::max<size_t>(32u, (MAX_T_BYTES / std::max<size_t>(row_t_bytes, 4u)) & ~static_cast<size_t>(31u))
    );
    const size_t v_bytes = static_cast<size_t>(padded_n) * static_cast<size_t>(k_pad) * sizeof(float);
    const size_t y_bytes = v_bytes;

    const uint32_t partials_k = (k_tile == 1u) ? 1u : (use_metal_exact_k_adj(k) ? k : k_pad);
    auto slab_t_and_partials = [&](uint32_t rows, size_t& t_bytes, size_t& partials_bytes) {
        const uint32_t slab_cap = std::min(rows, max_slab_rows);
        t_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(k_pad) * sizeof(float);
        const uint32_t max_strips = choose_n_strips(slab_cap, padded_n, partials_k);
        partials_bytes = static_cast<size_t>(max_strips) * static_cast<size_t>(padded_n) * static_cast<size_t>(partials_k) * sizeof(float);
    };

    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    const uint64_t fixed_other = static_cast<uint64_t>(ctx->cap_out)
        + static_cast<uint64_t>(ctx->cap_grm_panel)
        + static_cast<uint64_t>(ctx->cap_grm_out);
    size_t cap_packed = ctx->cap_packed;
    size_t cap_luts = ctx->cap_luts;
    size_t cap_row_idx = ctx->cap_row_idx;
    size_t cap_v = ctx->cap_v;
    size_t cap_t = ctx->cap_t;
    size_t cap_partials = ctx->cap_partials;
    size_t cap_y = ctx->cap_y;

    auto sum_caps = [&]() -> uint64_t {
        return fixed_other
            + static_cast<uint64_t>(cap_packed)
            + static_cast<uint64_t>(cap_luts)
            + static_cast<uint64_t>(cap_row_idx)
            + static_cast<uint64_t>(cap_v)
            + static_cast<uint64_t>(cap_t)
            + static_cast<uint64_t>(cap_partials)
            + static_cast<uint64_t>(cap_y);
    };

    // Stage 1: gemm_adj(init_rows) — touches packed/luts/row_idx (if streaming), t, partials, y.
    uint64_t init_peak = sum_caps();
    if (init_rows > 0u) {
        uint64_t transient1 = 0u;
        if (include_streaming_staging != 0u) {
            sim_shared_buffer_step(cap_packed, static_cast<size_t>(init_rows) * static_cast<size_t>(bps), transient1);
            sim_shared_buffer_step(cap_luts, static_cast<size_t>(init_rows) * 4u * sizeof(float), transient1);
            sim_shared_buffer_step(cap_row_idx, 64u, transient1);
        }
        size_t t1 = 0u, p1 = 0u;
        slab_t_and_partials(init_rows, t1, p1);
        sim_shared_buffer_step(cap_t, t1, transient1);
        sim_shared_buffer_step(cap_partials, p1, transient1);
        sim_shared_buffer_step(cap_y, y_bytes, transient1);
        init_peak = sum_caps() + transient1;
    }

    // Stage 2: ztz(ztz_rows) — starts from post-Stage-1 capacities; touches packed/luts/row_idx (if streaming), v, t, partials, y.
    uint64_t ztz_peak = sum_caps();
    if (ztz_rows > 0u) {
        uint64_t transient2 = 0u;
        if (include_streaming_staging != 0u) {
            sim_shared_buffer_step(cap_packed, static_cast<size_t>(ztz_rows) * static_cast<size_t>(bps), transient2);
            sim_shared_buffer_step(cap_luts, static_cast<size_t>(ztz_rows) * 4u * sizeof(float), transient2);
            sim_shared_buffer_step(cap_row_idx, 64u, transient2);
        }
        size_t t2 = 0u, p2 = 0u;
        slab_t_and_partials(ztz_rows, t2, p2);
        sim_shared_buffer_step(cap_v, v_bytes, transient2);
        sim_shared_buffer_step(cap_t, t2, transient2);
        sim_shared_buffer_step(cap_partials, p2, transient2);
        sim_shared_buffer_step(cap_y, y_bytes, transient2);
        ztz_peak = sum_caps() + transient2;
    }

    if (out_init_peak) *out_init_peak = init_peak;
    if (out_ztz_peak) *out_ztz_peak = ztz_peak;
}

JxMetalRhsMatrix* jx_metal_bed2bit_prepare_rhs(
    JxMetalBed2BitCtx* ctx,
    const float* rhs_data,
    uint32_t n,
    uint32_t k,
    uint32_t rhs_is_transposed,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!ctx || !rhs_data || n == 0 || k == 0) {
            write_err(err_buf, err_cap, "invalid arguments to prepare_rhs");
            return nullptr;
        }
        uint32_t bps = (n + 3u) / 4u;
        uint32_t padded_n = bps * 4u;
        uint32_t k_tile = choose_k_tile(k);
        uint32_t k_pad = (k_tile == 1u) ? 1u : round_up_u32(k, k_tile);

        size_t total_elems = static_cast<size_t>(padded_n) * static_cast<size_t>(k_pad);
        size_t total_bytes = total_elems * sizeof(float);
        // Reserve one extra row so column-offset submatrix descriptors stay in-bounds.
        size_t alloc_bytes = std::max<size_t>(total_bytes + static_cast<size_t>(k_pad) * sizeof(float), 64u);
        id<MTLBuffer> buf = [ctx->device newBufferWithLength:alloc_bytes
                                                     options:MTLResourceStorageModeShared];
        if (buf == nil) {
            write_err(err_buf, err_cap, "Metal failed to allocate RHS matrix buffer");
            return nullptr;
        }

        float* dst = static_cast<float*>([buf contents]);
        std::memset(dst, 0, alloc_bytes);

        if (rhs_is_transposed != 0u) {
            // rhs_data is [k, n] row-major (e.g. U^T); store V[n, k_pad] row-major
            for (uint32_t col = 0; col < k; ++col) {
                const float* src_row = rhs_data + static_cast<size_t>(col) * static_cast<size_t>(n);
                for (uint32_t row = 0; row < n; ++row) {
                    dst[static_cast<size_t>(row) * static_cast<size_t>(k_pad) + col] = src_row[row];
                }
            }
        } else {
            // rhs_data is [n, k] row-major; store V[n, k_pad] row-major
            for (uint32_t row = 0; row < n; ++row) {
                std::memcpy(
                    dst + static_cast<size_t>(row) * static_cast<size_t>(k_pad),
                    rhs_data + static_cast<size_t>(row) * static_cast<size_t>(k),
                    static_cast<size_t>(k) * sizeof(float)
                );
            }
        }

        id<MTLBuffer> buf_cm = nil;
        if (k >= 2u && k <= 5u) {
            const size_t cm_elems = static_cast<size_t>(k) * static_cast<size_t>(padded_n);
            const size_t cm_alloc_bytes = std::max<size_t>(cm_elems * sizeof(float), 64u);
            buf_cm = [ctx->device newBufferWithLength:cm_alloc_bytes
                                              options:MTLResourceStorageModeShared];
            if (buf_cm != nil) {
                float* dst_cm = static_cast<float*>([buf_cm contents]);
                std::memset(dst_cm, 0, cm_alloc_bytes);
                if (rhs_is_transposed != 0u) {
                    for (uint32_t col = 0u; col < k; ++col) {
                        std::memcpy(
                            dst_cm + static_cast<size_t>(col) * static_cast<size_t>(padded_n),
                            rhs_data + static_cast<size_t>(col) * static_cast<size_t>(n),
                            static_cast<size_t>(n) * sizeof(float)
                        );
                    }
                } else {
                    for (uint32_t row = 0u; row < n; ++row) {
                        const float* src_row = rhs_data + static_cast<size_t>(row) * static_cast<size_t>(k);
                        for (uint32_t col = 0u; col < k; ++col) {
                            dst_cm[static_cast<size_t>(col) * static_cast<size_t>(padded_n) + row] = src_row[col];
                        }
                    }
                }
            }
        }

        auto* mat = new JxMetalRhsMatrix();
        mat->buf = buf;
        mat->buf_cm = buf_cm;
        mat->n = n;
        mat->padded_n = padded_n;
        mat->k = k;
        mat->k_tile = k_tile;
        mat->k_pad = k_pad;

        // Detect triangular / banded sparsity along columns so MPS GEMM can
        // skip zero upper-triangle (and trailing zero) rows per column strip.
        if (n >= 128u && k >= 128u) {
            std::vector<uint32_t> col_min(k, n);
            std::vector<uint32_t> col_max(k, 0u);
            for (uint32_t row = 0; row < n; ++row) {
                const float* rptr = dst + static_cast<size_t>(row) * static_cast<size_t>(k_pad);
                for (uint32_t col = 0; col < k; ++col) {
                    if (rptr[col] != 0.0f) {
                        if (col_min[col] == n) {
                            col_min[col] = row;
                        }
                        col_max[col] = row + 1u;
                    }
                }
            }
            const uint32_t strip_cols = round_up_u32(std::max<uint32_t>(64u, (k + 15u) / 16u), 32u);
            std::vector<JxMetalRhsColStrip> strips;
            strips.reserve((k + strip_cols - 1u) / strip_cols);
            uint64_t strip_work = 0u;
            bool has_empty_strip = false;
            for (uint32_t c0 = 0; c0 < k; c0 += strip_cols) {
                const uint32_t clen = std::min(strip_cols, k - c0);
                uint32_t r_min = n;
                uint32_t r_max = 0u;
                for (uint32_t c = c0; c < c0 + clen; ++c) {
                    if (col_min[c] < r_min) r_min = col_min[c];
                    if (col_max[c] > r_max) r_max = col_max[c];
                }
                if (r_min >= r_max) {
                    has_empty_strip = true;
                    break;
                }
                const uint32_t r_start = r_min & ~3u; // 16-byte aligned float offset
                const uint32_t r_len = r_max - r_start;
                strips.push_back(JxMetalRhsColStrip{c0, clen, r_start, r_len});
                strip_work += static_cast<uint64_t>(clen) * static_cast<uint64_t>(r_len);
            }
            const uint64_t full_work = static_cast<uint64_t>(n) * static_cast<uint64_t>(k);
            if (!has_empty_strip && strips.size() > 1u && strip_work * 100u <= full_work * 80u) {
                mat->mps_strips = std::move(strips);
            }
        }

        return mat;
    }
}

void jx_metal_bed2bit_destroy_rhs(JxMetalRhsMatrix* rhs) {
    if (!rhs) return;
    @autoreleasepool {
        delete rhs;
    }
}

JxMetalPackedMatrix* jx_metal_bed2bit_create_packed_matrix(
    JxMetalBed2BitCtx* ctx,
    const uint8_t* packed,
    size_t packed_bytes,
    uint32_t bytes_per_snp,
    const uint32_t* row_indices,
    const float* lut4,
    uint32_t m_rows,
    uint32_t n,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!ctx || !packed || !lut4 || m_rows == 0 || n == 0) {
            write_err(err_buf, err_cap, "invalid arguments to create_packed_matrix");
            return nullptr;
        }
        uint32_t expected_bps = (n + 3u) / 4u;
        if (bytes_per_snp != expected_bps) {
            write_err(err_buf, err_cap, "bytes_per_snp mismatch in create_packed_matrix");
            return nullptr;
        }

        size_t luts_bytes = static_cast<size_t>(m_rows) * 4u * sizeof(float);
        size_t ridx_bytes = row_indices
            ? static_cast<size_t>(m_rows) * sizeof(uint32_t)
            : 64u;

        id<MTLBuffer> buf_packed = [ctx->device newBufferWithLength:std::max<size_t>(packed_bytes, 64u)
                                                            options:MTLResourceStorageModeShared];
        if (buf_packed == nil) {
            write_err(err_buf, err_cap, "Metal failed to allocate resident packed BED buffer");
            return nullptr;
        }
        id<MTLBuffer> buf_luts = [ctx->device newBufferWithLength:std::max<size_t>(luts_bytes, 64u)
                                                          options:MTLResourceStorageModeShared];
        if (buf_luts == nil) {
            write_err(err_buf, err_cap, "Metal failed to allocate resident LUT buffer");
            return nullptr;
        }
        id<MTLBuffer> buf_row_idx = [ctx->device newBufferWithLength:std::max<size_t>(ridx_bytes, 64u)
                                                             options:MTLResourceStorageModeShared];
        if (buf_row_idx == nil) {
            write_err(err_buf, err_cap, "Metal failed to allocate resident row_indices buffer");
            return nullptr;
        }

        std::memcpy([buf_packed contents], packed, packed_bytes);
        std::memcpy([buf_luts contents], lut4, luts_bytes);
        if (row_indices) {
            std::memcpy([buf_row_idx contents], row_indices, static_cast<size_t>(m_rows) * sizeof(uint32_t));
        }

        auto* mat = new JxMetalPackedMatrix();
        mat->buf_packed = buf_packed;
        mat->buf_luts = buf_luts;
        mat->buf_row_idx = buf_row_idx;
        mat->m_rows = m_rows;
        mat->n = n;
        mat->bytes_per_snp = bytes_per_snp;
        mat->padded_n = bytes_per_snp * 4u;
        mat->use_row_indices = row_indices ? 1u : 0u;
        return mat;
    }
}

JxMetalPackedMatrix* jx_metal_bed2bit_create_packed_matrix_nocopy(
    JxMetalBed2BitCtx* ctx,
    const uint8_t* packed_aligned,
    size_t packed_aligned_bytes,
    uint32_t bytes_per_snp,
    const uint32_t* row_indices,
    const float* lut4,
    uint32_t m_rows,
    uint32_t n,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!ctx || !packed_aligned || packed_aligned_bytes == 0 || m_rows == 0 || n == 0) {
            write_err(err_buf, err_cap, "invalid arguments to create_packed_matrix_nocopy");
            return nullptr;
        }
        uint32_t expected_bps = (n + 3u) / 4u;
        if (bytes_per_snp != expected_bps) {
            write_err(err_buf, err_cap, "bytes_per_snp mismatch in create_packed_matrix_nocopy");
            return nullptr;
        }

        size_t luts_bytes = static_cast<size_t>(m_rows) * 4u * sizeof(float);
        size_t ridx_bytes = row_indices
            ? static_cast<size_t>(m_rows) * sizeof(uint32_t)
            : 64u;

        id<MTLBuffer> buf_packed = [ctx->device newBufferWithBytesNoCopy:const_cast<uint8_t*>(packed_aligned)
                                                                  length:packed_aligned_bytes
                                                                 options:MTLResourceStorageModeShared
                                                             deallocator:nil];
        if (buf_packed == nil) {
            write_err(err_buf, err_cap, "Metal failed to wrap page-aligned packed BED buffer (newBufferWithBytesNoCopy)");
            return nullptr;
        }
        id<MTLBuffer> buf_luts = [ctx->device newBufferWithLength:std::max<size_t>(luts_bytes, 64u)
                                                          options:MTLResourceStorageModeShared];
        if (buf_luts == nil) {
            write_err(err_buf, err_cap, "Metal failed to allocate resident LUT buffer");
            return nullptr;
        }
        id<MTLBuffer> buf_row_idx = [ctx->device newBufferWithLength:std::max<size_t>(ridx_bytes, 64u)
                                                             options:MTLResourceStorageModeShared];
        if (buf_row_idx == nil) {
            write_err(err_buf, err_cap, "Metal failed to allocate resident row_indices buffer");
            return nullptr;
        }

        if (lut4) {
            std::memcpy([buf_luts contents], lut4, luts_bytes);
        }
        if (row_indices) {
            std::memcpy([buf_row_idx contents], row_indices, static_cast<size_t>(m_rows) * sizeof(uint32_t));
        }

        auto* mat = new JxMetalPackedMatrix();
        mat->buf_packed = buf_packed;
        mat->buf_luts = buf_luts;
        mat->buf_row_idx = buf_row_idx;
        mat->m_rows = m_rows;
        mat->n = n;
        mat->bytes_per_snp = bytes_per_snp;
        mat->padded_n = bytes_per_snp * 4u;
        mat->use_row_indices = row_indices ? 1u : 0u;
        return mat;
    }
}

JxMetalPackedMatrix* jx_metal_bed2bit_create_packed_matrix_uninit(
    JxMetalBed2BitCtx* ctx,
    uint32_t bytes_per_snp,
    const float* lut4,
    uint32_t m_rows,
    uint32_t n,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!ctx || m_rows == 0 || n == 0) {
            write_err(err_buf, err_cap, "invalid arguments to create_packed_matrix_uninit");
            return nullptr;
        }
        uint32_t expected_bps = (n + 3u) / 4u;
        if (bytes_per_snp != expected_bps) {
            write_err(err_buf, err_cap, "bytes_per_snp mismatch in create_packed_matrix_uninit");
            return nullptr;
        }

        size_t packed_bytes = static_cast<size_t>(m_rows) * static_cast<size_t>(bytes_per_snp);
        size_t luts_bytes = static_cast<size_t>(m_rows) * 4u * sizeof(float);

        id<MTLBuffer> buf_packed = [ctx->device newBufferWithLength:std::max<size_t>(packed_bytes, 64u)
                                                            options:MTLResourceStorageModeShared];
        if (buf_packed == nil) {
            write_err(err_buf, err_cap, "Metal failed to allocate resident packed BED buffer");
            return nullptr;
        }
        id<MTLBuffer> buf_luts = [ctx->device newBufferWithLength:std::max<size_t>(luts_bytes, 64u)
                                                          options:MTLResourceStorageModeShared];
        if (buf_luts == nil) {
            write_err(err_buf, err_cap, "Metal failed to allocate resident LUT buffer");
            return nullptr;
        }
        id<MTLBuffer> buf_row_idx = [ctx->device newBufferWithLength:64u
                                                             options:MTLResourceStorageModeShared];
        if (buf_row_idx == nil) {
            write_err(err_buf, err_cap, "Metal failed to allocate dummy row_indices buffer");
            return nullptr;
        }

        if (lut4 != nullptr) {
            std::memcpy([buf_luts contents], lut4, luts_bytes);
        }

        auto* mat = new JxMetalPackedMatrix();
        mat->buf_packed = buf_packed;
        mat->buf_luts = buf_luts;
        mat->buf_row_idx = buf_row_idx;
        mat->m_rows = m_rows;
        mat->n = n;
        mat->bytes_per_snp = bytes_per_snp;
        mat->padded_n = bytes_per_snp * 4u;
        mat->use_row_indices = 0u;
        return mat;
    }
}

int jx_metal_bed2bit_packed_matrix_write_rows(
    JxMetalPackedMatrix* mat,
    uint32_t row_start,
    uint32_t row_count,
    const uint8_t* src_packed,
    size_t src_bytes,
    char* err_buf,
    size_t err_cap
) {
    if (!mat || !src_packed) {
        write_err(err_buf, err_cap, "invalid arguments to packed_matrix_write_rows");
        return -1;
    }
    if (row_count == 0u) return 0;
    if (static_cast<uint64_t>(row_start) + static_cast<uint64_t>(row_count) > static_cast<uint64_t>(mat->m_rows)) {
        write_err(err_buf, err_cap, "row range out of bounds in packed_matrix_write_rows");
        return -2;
    }
    size_t copy_bytes = static_cast<size_t>(row_count) * static_cast<size_t>(mat->bytes_per_snp);
    if (src_bytes < copy_bytes) {
        write_err(err_buf, err_cap, "src_packed smaller than row_count * bytes_per_snp");
        return -3;
    }
    uint8_t* dst = static_cast<uint8_t*>([mat->buf_packed contents]);
    size_t dst_off = static_cast<size_t>(row_start) * static_cast<size_t>(mat->bytes_per_snp);
    std::memcpy(dst + dst_off, src_packed, copy_bytes);
    return 0;
}

int jx_metal_bed2bit_packed_matrix_write_luts(
    JxMetalPackedMatrix* mat,
    uint32_t row_start,
    uint32_t row_count,
    const float* src_lut4,
    size_t src_floats,
    char* err_buf,
    size_t err_cap
) {
    if (!mat || !src_lut4) {
        write_err(err_buf, err_cap, "invalid arguments to packed_matrix_write_luts");
        return -1;
    }
    if (row_count == 0u) return 0;
    if (static_cast<uint64_t>(row_start) + static_cast<uint64_t>(row_count) > static_cast<uint64_t>(mat->m_rows)) {
        write_err(err_buf, err_cap, "row range out of bounds in packed_matrix_write_luts");
        return -2;
    }
    size_t need_floats = static_cast<size_t>(row_count) * 4u;
    if (src_floats < need_floats) {
        write_err(err_buf, err_cap, "src_lut4 smaller than row_count * 4");
        return -3;
    }
    float* dst = static_cast<float*>([mat->buf_luts contents]);
    size_t dst_off = static_cast<size_t>(row_start) * 4u;
    std::memcpy(dst + dst_off, src_lut4, need_floats * sizeof(float));
    return 0;
}

void jx_metal_bed2bit_destroy_packed_matrix(JxMetalPackedMatrix* mat) {
    if (!mat) return;
    @autoreleasepool {
        delete mat;
    }
}

struct BedResidentSsBatchParams {
    uint32_t M;
    uint32_t bytes_per_snp;
    uint32_t use_row_indices;
    uint32_t centered;
    uint32_t total_simds;
    uint32_t K;
    uint32_t n_words;
};

int jx_metal_bed2bit_resident_ss_batch(
    JxMetalBed2BitCtx* ctx,
    const JxMetalPackedMatrix* mat,
    const uint32_t* sample_mults_rm,
    uint32_t padded_n,
    uint32_t k,
    uint32_t centered,
    double* out_sum_ss_f64,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!ctx || !mat || !sample_mults_rm || !out_sum_ss_f64 || k == 0u) {
            write_err(err_buf, err_cap, "invalid arguments to resident_ss_batch");
            return -1;
        }
        if (mat->m_rows == 0u || mat->n == 0u) {
            for (uint32_t c = 0u; c < k; ++c) out_sum_ss_f64[c] = 0.0;
            return 0;
        }
        if (padded_n != mat->padded_n) {
            write_err(err_buf, err_cap, "padded_n mismatch in resident_ss_batch");
            return -2;
        }
        std::lock_guard<std::mutex> lock(ctx->staging_mu);

        bool all_binary = true;
        for (uint32_t c = 0u; c < k && all_binary; ++c) {
            const uint32_t* src_col = sample_mults_rm + static_cast<size_t>(c) * static_cast<size_t>(padded_n);
            for (uint32_t s = 0u; s < mat->n; ++s) {
                if (src_col[s] > 1u) {
                    all_binary = false;
                    break;
                }
            }
        }

        const uint32_t n_tgs = std::min<uint32_t>((mat->m_rows + 3u) / 4u, 2048u);
        const uint32_t total_simds = n_tgs * 4u;
        const uint32_t n_words = (mat->bytes_per_snp + 3u) / 4u;
        const size_t partials_bytes = static_cast<size_t>(total_simds) * static_cast<size_t>(k) * sizeof(float);

        if (all_binary) {
            const size_t mask_elems = static_cast<size_t>(k) * static_cast<size_t>(n_words) + static_cast<size_t>(k);
            const size_t mask_bytes = mask_elems * sizeof(uint32_t);
            if (!ensure_shared_buffer(ctx->device, ctx->buf_v, ctx->cap_v, mask_bytes, err_buf, err_cap) ||
                !ensure_shared_buffer(ctx->device, ctx->buf_out, ctx->cap_out, partials_bytes, err_buf, err_cap)) {
                return -4;
            }
            uint32_t* dst = static_cast<uint32_t*>([ctx->buf_v contents]);
            std::memset(dst, 0, mask_bytes);
            uint32_t* n_tot_dst = dst + static_cast<size_t>(k) * static_cast<size_t>(n_words);
            for (uint32_t c = 0u; c < k; ++c) {
                const uint32_t* src_col = sample_mults_rm + static_cast<size_t>(c) * static_cast<size_t>(padded_n);
                uint32_t* col_mask = dst + static_cast<size_t>(c) * static_cast<size_t>(n_words);
                uint32_t n_col = 0u;
                for (uint32_t s = 0u; s < mat->n; ++s) {
                    if (src_col[s] != 0u) {
                        col_mask[s >> 4] |= (1u << ((s & 15u) * 2u));
                        ++n_col;
                    }
                }
                n_tot_dst[c] = n_col;
            }
        } else {
            const size_t mult_bytes = static_cast<size_t>(k) * static_cast<size_t>(padded_n) * sizeof(uint32_t);
            if (!ensure_shared_buffer(ctx->device, ctx->buf_v, ctx->cap_v, mult_bytes, err_buf, err_cap) ||
                !ensure_shared_buffer(ctx->device, ctx->buf_out, ctx->cap_out, partials_bytes, err_buf, err_cap)) {
                return -4;
            }
            uint32_t* mult_dst = static_cast<uint32_t*>([ctx->buf_v contents]);
            for (uint32_t c = 0u; c < k; ++c) {
                uint32_t* dst_col = mult_dst + static_cast<size_t>(c) * static_cast<size_t>(padded_n);
                const uint32_t* src_col = sample_mults_rm + static_cast<size_t>(c) * static_cast<size_t>(padded_n);
                std::memcpy(dst_col, src_col, static_cast<size_t>(mat->n) * sizeof(uint32_t));
                if (padded_n > mat->n) {
                    std::memset(dst_col + mat->n, 0, static_cast<size_t>(padded_n - mat->n) * sizeof(uint32_t));
                }
            }
        }

        BedResidentSsBatchParams params{};
        params.M = mat->m_rows;
        params.bytes_per_snp = mat->bytes_per_snp;
        params.use_row_indices = mat->use_row_indices;
        params.centered = centered ? 1u : 0u;
        params.total_simds = total_simds;
        params.K = k;
        params.n_words = n_words;

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            write_err(err_buf, err_cap, "Metal failed to create command buffer for resident_ss_batch");
            return -5;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            write_err(err_buf, err_cap, "Metal failed to create compute encoder for resident_ss_batch");
            return -6;
        }
        [enc setComputePipelineState:(all_binary ? ctx->pso_resident_ss_batch_bin : ctx->pso_resident_ss_batch)];
        [enc setBuffer:mat->buf_packed offset:0 atIndex:0];
        [enc setBuffer:mat->buf_luts offset:0 atIndex:1];
        [enc setBuffer:ctx->buf_v offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_out offset:0 atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];
        [enc setBuffer:mat->buf_row_idx offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if ([cb status] != MTLCommandBufferStatusCompleted) {
            NSError* err = [cb error];
            std::string msg = "Metal resident_ss_batch command buffer failed";
            if (err != nil) {
                msg += ": ";
                msg += [[err localizedDescription] UTF8String];
            }
            write_err(err_buf, err_cap, msg);
            return -7;
        }

        const float* p_src = static_cast<const float*>([ctx->buf_out contents]);
        for (uint32_t c = 0u; c < k; ++c) {
            out_sum_ss_f64[c] = 0.0;
        }
        for (uint32_t i = 0u; i < total_simds; ++i) {
            const float* row = p_src + static_cast<size_t>(i) * static_cast<size_t>(k);
            for (uint32_t c = 0u; c < k; ++c) {
                out_sum_ss_f64[c] += static_cast<double>(row[c]);
            }
        }
        return 0;
    }
}

int jx_metal_bed2bit_resident_ss(
    JxMetalBed2BitCtx* ctx,
    const JxMetalPackedMatrix* mat,
    const uint32_t* sample_mult,
    uint32_t padded_n,
    uint32_t centered,
    double* out_sum_ss_f64,
    char* err_buf,
    size_t err_cap
) {
    return jx_metal_bed2bit_resident_ss_batch(
        ctx, mat, sample_mult, padded_n, 1u, centered, out_sum_ss_f64, err_buf, err_cap
    );
}

int jx_metal_bed2bit_ztz_resident(
    JxMetalBed2BitCtx* ctx,
    const JxMetalPackedMatrix* mat,
    const float* v_rm,
    uint32_t k,
    double* out_y_f64,
    uint32_t accumulate_into_out,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!ctx || !mat || !v_rm || !out_y_f64 || k == 0) {
            write_err(err_buf, err_cap, "invalid arguments to ztz_resident");
            return -1;
        }
        std::lock_guard<std::mutex> lock(ctx->staging_mu);
        return run_ztz_on_buffers(
            ctx,
            mat->buf_packed,
            mat->buf_luts,
            mat->buf_row_idx,
            mat->use_row_indices,
            mat->bytes_per_snp,
            mat->m_rows,
            mat->n,
            v_rm,
            k,
            out_y_f64,
            accumulate_into_out,
            err_buf,
            err_cap
        );
    }
}

int jx_metal_bed2bit_ztz_chunk(
    JxMetalBed2BitCtx* ctx,
    const uint8_t* packed,
    size_t packed_bytes,
    uint32_t bytes_per_snp,
    const uint32_t* row_indices,
    const float* lut4,
    uint32_t m_rows,
    uint32_t n,
    const float* v_rm,
    uint32_t k,
    double* out_y_f64,
    uint32_t accumulate_into_out,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!ctx || !packed || !lut4 || !v_rm || !out_y_f64 || m_rows == 0 || n == 0 || k == 0) {
            write_err(err_buf, err_cap, "invalid arguments to ztz_chunk");
            return -1;
        }
        uint32_t expected_bps = (n + 3u) / 4u;
        if (bytes_per_snp != expected_bps) {
            write_err(err_buf, err_cap, "bytes_per_snp mismatch in ztz_chunk");
            return -3;
        }

        std::lock_guard<std::mutex> lock(ctx->staging_mu);

        size_t luts_bytes = static_cast<size_t>(m_rows) * 4u * sizeof(float);
        size_t row_idx_bytes = row_indices ? static_cast<size_t>(m_rows) * sizeof(uint32_t) : 64u;

        if (!ensure_shared_buffer(ctx->device, ctx->buf_packed, ctx->cap_packed, packed_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_luts, ctx->cap_luts, luts_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_row_idx, ctx->cap_row_idx, row_idx_bytes, err_buf, err_cap)) {
            return -4;
        }

        std::memcpy([ctx->buf_packed contents], packed, packed_bytes);
        std::memcpy([ctx->buf_luts contents], lut4, luts_bytes);
        if (row_indices) {
            std::memcpy([ctx->buf_row_idx contents], row_indices, static_cast<size_t>(m_rows) * sizeof(uint32_t));
        }

        return run_ztz_on_buffers(
            ctx,
            ctx->buf_packed,
            ctx->buf_luts,
            ctx->buf_row_idx,
            row_indices ? 1u : 0u,
            bytes_per_snp,
            m_rows,
            n,
            v_rm,
            k,
            out_y_f64,
            accumulate_into_out,
            err_buf,
            err_cap
        );
    }
}

static MPSMatrixMultiplication* mps_get_cached_mm(
    id<MTLDevice> device,
    std::unordered_map<uint64_t, MPSMatrixMultiplication*>& cache,
    uint32_t cur_m,
    uint32_t k,
    uint32_t n
) {
    const bool cacheable = (cur_m < (1u << 21)) && (k < (1u << 21)) && (n < (1u << 21));
    uint64_t key = 0u;
    if (cacheable) {
        key = (static_cast<uint64_t>(cur_m) << 42)
            | (static_cast<uint64_t>(k) << 21)
            | static_cast<uint64_t>(n);
        auto it = cache.find(key);
        if (it != cache.end()) {
            return it->second;
        }
    }
    MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
        initWithDevice:device
         transposeLeft:NO
        transposeRight:NO
            resultRows:cur_m
         resultColumns:k
       interiorColumns:n
                 alpha:1.0
                  beta:0.0];
    if (mm != nil && cacheable) {
        cache.emplace(key, mm);
    }
    return mm;
}

static int run_metal_gemm_fwd_on_buffers(
    JxMetalBed2BitCtx* ctx,
    id<MTLBuffer> buf_packed,
    NSUInteger packed_off,
    id<MTLBuffer> buf_luts,
    NSUInteger luts_off,
    id<MTLBuffer> buf_row_idx,
    NSUInteger ridx_off,
    uint32_t use_row_indices,
    uint32_t bytes_per_snp,
    uint32_t m_rows,
    uint32_t n,
    const JxMetalRhsMatrix* rhs,
    float* out_y,
    const char* err_prefix,
    char* err_buf,
    size_t err_cap
) {
    if (large_k_gemm_enabled() && rhs->k > large_k_gemm_threshold() && m_rows >= 4u && n >= 4u) {
        const NSUInteger z_row_bytes =
            [MPSMatrixDescriptor rowBytesForColumns:n dataType:MPSDataTypeFloat32];
        const NSUInteger min_rhs_row_bytes =
            [MPSMatrixDescriptor rowBytesForColumns:rhs->k dataType:MPSDataTypeFloat32];
        const NSUInteger rhs_row_bytes = static_cast<NSUInteger>(rhs->k_pad) * sizeof(float);
        const NSUInteger y_row_bytes =
            [MPSMatrixDescriptor rowBytesForColumns:rhs->k dataType:MPSDataTypeFloat32];

        if (z_row_bytes > 0u && (z_row_bytes % sizeof(float)) == 0u &&
            y_row_bytes > 0u && (y_row_bytes % sizeof(float)) == 0u &&
            rhs_row_bytes >= min_rhs_row_bytes && (rhs_row_bytes % 16u) == 0u) {
            const uint64_t live_budget = metal_live_budget_bytes_locked(ctx);
            const uint64_t budget_use = (live_budget > 0u)
                ? live_budget
                : (512ull * 1024ull * 1024ull);
            const size_t per_row_scratch =
                static_cast<size_t>(z_row_bytes) + static_cast<size_t>(y_row_bytes);
            const size_t max_scratch = std::min<size_t>(
                64ull * 1024ull * 1024ull,
                static_cast<size_t>(std::max<uint64_t>(per_row_scratch, budget_use / 4ull))
            );
            uint32_t sub_m_cap = static_cast<uint32_t>(std::min<size_t>(
                static_cast<size_t>(m_rows),
                std::max<size_t>(1u, max_scratch / std::max<size_t>(per_row_scratch, 1u))
            ));

            const size_t panel_bytes = static_cast<size_t>(sub_m_cap) * static_cast<size_t>(z_row_bytes);
            const size_t y_scratch_bytes = static_cast<size_t>(sub_m_cap) * static_cast<size_t>(y_row_bytes);
            if (sub_m_cap >= 1u &&
                ensure_private_buffer(ctx->device, ctx->buf_fvlmm_panel_z, ctx->cap_fvlmm_panel_z, panel_bytes, err_buf, err_cap) &&
                ensure_shared_buffer(ctx->device, ctx->buf_out, ctx->cap_out, y_scratch_bytes, err_buf, err_cap)) {
                MPSMatrixDescriptor* rhs_desc =
                    [MPSMatrixDescriptor matrixDescriptorWithRows:n
                                                         columns:rhs->k
                                                        rowBytes:rhs_row_bytes
                                                        dataType:MPSDataTypeFloat32];
                MPSMatrix* mat_rhs = [[MPSMatrix alloc] initWithBuffer:rhs->buf descriptor:rhs_desc];
                if (mat_rhs != nil) {
                    const uint32_t z_stride = static_cast<uint32_t>(z_row_bytes / sizeof(float));
                    const uint32_t y_stride = static_cast<uint32_t>(y_row_bytes / sizeof(float));
                    const bool y_packed = (y_stride == rhs->k);

                    for (uint32_t row_off = 0u; row_off < m_rows; row_off += sub_m_cap) {
                        const uint32_t cur_m = std::min(sub_m_cap, m_rows - row_off);
                        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                        if (cb == nil) {
                            write_err(err_buf, err_cap, std::string(err_prefix) + ": failed to create command buffer");
                            return -5;
                        }
                        id<MTLComputeCommandEncoder> enc_unpack = [cb computeCommandEncoder];
                        if (enc_unpack == nil) {
                            write_err(err_buf, err_cap, std::string(err_prefix) + ": failed to create unpack encoder");
                            return -6;
                        }
                        BedUnpackIndexedParams up{};
                        up.M = cur_m;
                        up.N = n;
                        up.bytes_per_snp = bytes_per_snp;
                        up.row_stride = z_stride;
                        up.row_offset = row_off;
                        up.use_row_indices = use_row_indices;
                        [enc_unpack setComputePipelineState:ctx->pso_unpack_panel_indexed];
                        [enc_unpack setBuffer:buf_packed offset:packed_off atIndex:0];
                        [enc_unpack setBuffer:buf_luts offset:luts_off atIndex:1];
                        [enc_unpack setBuffer:buf_row_idx offset:ridx_off atIndex:2];
                        [enc_unpack setBuffer:ctx->buf_fvlmm_panel_z offset:0 atIndex:3];
                        [enc_unpack setBytes:&up length:sizeof(up) atIndex:4];
                        constexpr NSUInteger tg_x = 64u;
                        constexpr NSUInteger tg_y = 4u;
                        [enc_unpack dispatchThreadgroups:MTLSizeMake((bytes_per_snp + tg_x - 1u) / tg_x,
                                                                     (cur_m + tg_y - 1u) / tg_y,
                                                                     1u)
                                   threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, 1u)];
                        [enc_unpack endEncoding];

                        MPSMatrixDescriptor* z_desc =
                            [MPSMatrixDescriptor matrixDescriptorWithRows:cur_m
                                                                 columns:n
                                                                rowBytes:z_row_bytes
                                                                dataType:MPSDataTypeFloat32];
                        MPSMatrixDescriptor* y_desc =
                            [MPSMatrixDescriptor matrixDescriptorWithRows:cur_m
                                                                 columns:rhs->k
                                                                rowBytes:y_row_bytes
                                                                dataType:MPSDataTypeFloat32];
                        MPSMatrix* mat_z = [[MPSMatrix alloc] initWithBuffer:ctx->buf_fvlmm_panel_z descriptor:z_desc];
                        MPSMatrix* mat_y = [[MPSMatrix alloc] initWithBuffer:ctx->buf_out descriptor:y_desc];
                        MPSMatrixMultiplication* mm =
                            mps_get_cached_mm(ctx->device, ctx->fvlmm_mm_cache, cur_m, rhs->k, n);
                        if (mat_z == nil || mat_y == nil || mm == nil) {
                            write_err(err_buf, err_cap, std::string(err_prefix) + ": failed to create MPSMatrixMultiplication");
                            return -6;
                        }
                        [mm encodeToCommandBuffer:cb leftMatrix:mat_z rightMatrix:mat_rhs resultMatrix:mat_y];
                        [cb commit];
                        [cb waitUntilCompleted];
                        if ([cb status] != MTLCommandBufferStatusCompleted) {
                            NSError* err = [cb error];
                            std::string msg = std::string(err_prefix) + " MPS command buffer failed";
                            if (err != nil) {
                                msg += ": ";
                                msg += [[err localizedDescription] UTF8String];
                            }
                            write_err(err_buf, err_cap, msg);
                            return -7;
                        }
                        const float* y_src = static_cast<const float*>([ctx->buf_out contents]);
                        if (y_src == nullptr) {
                            write_err(err_buf, err_cap, std::string(err_prefix) + " MPS output buffer is not CPU-accessible");
                            return -7;
                        }
                        float* y_dst = out_y + static_cast<size_t>(row_off) * static_cast<size_t>(rhs->k);
                        if (y_packed) {
                            std::memcpy(y_dst, y_src, static_cast<size_t>(cur_m) * static_cast<size_t>(rhs->k) * sizeof(float));
                        } else {
                            const size_t row_bytes = static_cast<size_t>(rhs->k) * sizeof(float);
                            for (uint32_t r = 0u; r < cur_m; ++r) {
                                std::memcpy(
                                    y_dst + static_cast<size_t>(r) * static_cast<size_t>(rhs->k),
                                    y_src + static_cast<size_t>(r) * static_cast<size_t>(y_stride),
                                    row_bytes
                                );
                            }
                        }
                    }
                    return 0;
                }
            } else if (err_buf && err_cap > 0u) {
                err_buf[0] = '\0';
            }
        }
    }

    const size_t out_bytes = static_cast<size_t>(m_rows) * static_cast<size_t>(rhs->k) * sizeof(float);
    if (!ensure_shared_buffer(ctx->device, ctx->buf_out, ctx->cap_out, out_bytes, err_buf, err_cap)) {
        return -4;
    }

    BedGemmParams params{};
    params.M = m_rows;
    params.N = n;
    params.bytes_per_snp = bytes_per_snp;
    params.padded_n = rhs->padded_n;
    params.K = rhs->k;
    params.K_pad = rhs->k_pad;
    params.K_out_stride = rhs->k;
    params.use_row_indices = use_row_indices;
    params.n_strips = 1u;
    params.strip_rows = m_rows;

    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        write_err(err_buf, err_cap, std::string(err_prefix) + ": failed to create command buffer");
        return -5;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        write_err(err_buf, err_cap, std::string(err_prefix) + ": failed to create compute encoder");
        return -6;
    }

    if (rhs->k_tile == 1u) {
        [enc setComputePipelineState:ctx->pso_gemv_k1];
        [enc setBuffer:buf_packed offset:packed_off atIndex:0];
        [enc setBuffer:buf_luts offset:luts_off atIndex:1];
        [enc setBuffer:rhs->buf offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_out offset:0 atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];
        [enc setBuffer:buf_row_idx offset:ridx_off atIndex:5];
        constexpr NSUInteger simds_per_tg = 4;
        NSUInteger n_tgs = (m_rows + simds_per_tg - 1u) / simds_per_tg;
        [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32 * simds_per_tg, 1, 1)];
    } else if (use_metal_exact_k_fwd(rhs->k) && rhs->buf_cm != nil) {
        encode_metal_fwd_exact_k_cm(
            ctx, enc, buf_packed, packed_off, buf_luts, luts_off,
            rhs->buf_cm, ctx->buf_out, buf_row_idx, ridx_off, params
        );
    } else {
        id<MTLComputePipelineState> pso =
            (rhs->k_tile == 8u) ? ctx->pso_fwd_sg8
            : (rhs->k_tile == 16u) ? ctx->pso_fwd_sg16
            : ctx->pso_fwd_sg32;
        [enc setComputePipelineState:pso];
        [enc setBuffer:buf_packed offset:packed_off atIndex:0];
        [enc setBuffer:buf_luts offset:luts_off atIndex:1];
        [enc setBuffer:rhs->buf offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_out offset:0 atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];
        [enc setBuffer:buf_row_idx offset:ridx_off atIndex:5];
        MTLSize grid = MTLSizeMake(rhs->k_pad / rhs->k_tile, (m_rows + 31u) / 32u, 1);
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    if ([cb status] != MTLCommandBufferStatusCompleted) {
        NSError* err = [cb error];
        std::string msg = std::string(err_prefix) + " command buffer failed";
        if (err != nil) {
            msg += ": ";
            msg += [[err localizedDescription] UTF8String];
        }
        write_err(err_buf, err_cap, msg);
        return -7;
    }

    std::memcpy(out_y, [ctx->buf_out contents], out_bytes);
    return 0;
}

int jx_metal_bed2bit_gemm_fwd(
    JxMetalBed2BitCtx* ctx,
    const uint8_t* packed,
    size_t packed_bytes,
    uint32_t bytes_per_snp,
    const uint32_t* row_indices,
    const float* lut4,
    uint32_t m_rows,
    uint32_t n,
    const JxMetalRhsMatrix* rhs,
    float* out_y,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!ctx || !packed || !lut4 || !rhs || !out_y || m_rows == 0 || n == 0) {
            write_err(err_buf, err_cap, "invalid arguments to gemm_fwd");
            return -1;
        }
        if (rhs->n != n) {
            write_err(err_buf, err_cap, "RHS sample dimension mismatch");
            return -2;
        }
        uint32_t expected_bps = (n + 3u) / 4u;
        if (bytes_per_snp != expected_bps) {
            write_err(err_buf, err_cap, "bytes_per_snp mismatch");
            return -3;
        }

        std::lock_guard<std::mutex> lock(ctx->staging_mu);

        size_t luts_bytes = static_cast<size_t>(m_rows) * 4u * sizeof(float);
        size_t row_idx_bytes = row_indices ? static_cast<size_t>(m_rows) * sizeof(uint32_t) : 64u;

        if (!ensure_shared_buffer(ctx->device, ctx->buf_packed, ctx->cap_packed, packed_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_luts, ctx->cap_luts, luts_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_row_idx, ctx->cap_row_idx, row_idx_bytes, err_buf, err_cap)) {
            return -4;
        }

        std::memcpy([ctx->buf_packed contents], packed, packed_bytes);
        std::memcpy([ctx->buf_luts contents], lut4, luts_bytes);
        if (row_indices) {
            std::memcpy([ctx->buf_row_idx contents], row_indices, static_cast<size_t>(m_rows) * sizeof(uint32_t));
        }

        return run_metal_gemm_fwd_on_buffers(
            ctx,
            ctx->buf_packed,
            0u,
            ctx->buf_luts,
            0u,
            ctx->buf_row_idx,
            0u,
            row_indices ? 1u : 0u,
            bytes_per_snp,
            m_rows,
            n,
            rhs,
            out_y,
            "Metal gemm_fwd",
            err_buf,
            err_cap
        );
    }
}

int jx_metal_bed2bit_gemm_fwd_resident_slice(
    JxMetalBed2BitCtx* ctx,
    const JxMetalPackedMatrix* mat,
    uint32_t row_start,
    uint32_t row_count,
    const JxMetalRhsMatrix* rhs,
    float* out_y,
    size_t out_y_len,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!ctx || !mat || !rhs || !out_y) {
            write_err(err_buf, err_cap, "invalid arguments to gemm_fwd_resident_slice");
            return -1;
        }
        if (row_count == 0u) {
            return 0;
        }
        if (rhs->n != mat->n) {
            write_err(err_buf, err_cap, "RHS sample dimension mismatch in gemm_fwd_resident_slice");
            return -2;
        }
        if (static_cast<uint64_t>(row_start) + static_cast<uint64_t>(row_count) > static_cast<uint64_t>(mat->m_rows)) {
            write_err(err_buf, err_cap, "row range out of bounds in gemm_fwd_resident_slice");
            return -2;
        }
        const size_t need_elems = static_cast<size_t>(row_count) * static_cast<size_t>(rhs->k);
        if (out_y_len < need_elems) {
            write_err(err_buf, err_cap, "out_y buffer smaller than row_count * rhs->k");
            return -3;
        }

        std::lock_guard<std::mutex> lock(ctx->staging_mu);

        const NSUInteger packed_off = (mat->use_row_indices == 0u)
            ? static_cast<NSUInteger>(static_cast<uint64_t>(row_start) * static_cast<uint64_t>(mat->bytes_per_snp))
            : 0u;
        const NSUInteger luts_off =
            static_cast<NSUInteger>(static_cast<uint64_t>(row_start) * 4u * sizeof(float));
        const NSUInteger ridx_off = (mat->use_row_indices != 0u)
            ? static_cast<NSUInteger>(static_cast<uint64_t>(row_start) * sizeof(uint32_t))
            : 0u;

        return run_metal_gemm_fwd_on_buffers(
            ctx,
            mat->buf_packed,
            packed_off,
            mat->buf_luts,
            luts_off,
            mat->buf_row_idx,
            ridx_off,
            mat->use_row_indices,
            mat->bytes_per_snp,
            row_count,
            mat->n,
            rhs,
            out_y,
            "Metal gemm_fwd_resident_slice",
            err_buf,
            err_cap
        );
    }
}



static bool can_use_fvlmm_mps_gemm(
    uint32_t n,
    const JxMetalRhsMatrix* rhs_u_sqrtw,
    NSUInteger* out_z_row_bytes,
    NSUInteger* out_rhs_row_bytes,
    NSUInteger* out_y_row_bytes
) {
    if (!fvlmm_gpu_gemm_enabled() || !rhs_u_sqrtw || rhs_u_sqrtw->k < 32u || n == 0u) {
        return false;
    }
    const NSUInteger z_row_bytes =
        [MPSMatrixDescriptor rowBytesForColumns:n dataType:MPSDataTypeFloat32];
    const NSUInteger min_rhs_row_bytes =
        [MPSMatrixDescriptor rowBytesForColumns:rhs_u_sqrtw->k dataType:MPSDataTypeFloat32];
    const NSUInteger rhs_row_bytes =
        static_cast<NSUInteger>(rhs_u_sqrtw->k_pad) * sizeof(float);
    const NSUInteger y_row_bytes =
        [MPSMatrixDescriptor rowBytesForColumns:rhs_u_sqrtw->k dataType:MPSDataTypeFloat32];
    if (z_row_bytes == 0u || (z_row_bytes % sizeof(float)) != 0u ||
        y_row_bytes == 0u || (y_row_bytes % sizeof(float)) != 0u ||
        rhs_row_bytes < min_rhs_row_bytes || (rhs_row_bytes % 16u) != 0u) {
        return false;
    }
    if (out_z_row_bytes) *out_z_row_bytes = z_row_bytes;
    if (out_rhs_row_bytes) *out_rhs_row_bytes = rhs_row_bytes;
    if (out_y_row_bytes) *out_y_row_bytes = y_row_bytes;
    return true;
}

static void encode_fvlmm_proj_on_enc(
    const JxMetalBed2BitCtx* ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> buf_packed,
    id<MTLBuffer> buf_luts,
    id<MTLBuffer> buf_row_idx,
    id<MTLBuffer> buf_proj_out,
    uint32_t use_row_indices,
    uint32_t bytes_per_snp,
    uint32_t m_rows,
    uint32_t n,
    const JxMetalRhsMatrix* rhs_proj
) {
    BedGemmParams p_proj{};
    p_proj.M = m_rows;
    p_proj.N = n;
    p_proj.bytes_per_snp = bytes_per_snp;
    p_proj.padded_n = rhs_proj->padded_n;
    p_proj.K = rhs_proj->k;
    p_proj.K_pad = rhs_proj->k_pad;
    p_proj.K_out_stride = rhs_proj->k;
    p_proj.use_row_indices = use_row_indices;
    p_proj.n_strips = 1u;
    p_proj.strip_rows = m_rows;

    if (rhs_proj->k_tile == 1u) {
        [enc setComputePipelineState:ctx->pso_gemv_k1];
        [enc setBuffer:buf_packed offset:0 atIndex:0];
        [enc setBuffer:buf_luts offset:0 atIndex:1];
        [enc setBuffer:rhs_proj->buf offset:0 atIndex:2];
        [enc setBuffer:buf_proj_out offset:0 atIndex:3];
        [enc setBytes:&p_proj length:sizeof(p_proj) atIndex:4];
        [enc setBuffer:buf_row_idx offset:0 atIndex:5];
        constexpr NSUInteger simds_per_tg = 4;
        NSUInteger n_tgs = (m_rows + simds_per_tg - 1u) / simds_per_tg;
        [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32 * simds_per_tg, 1, 1)];
    } else if (use_metal_exact_k_fwd(rhs_proj->k) && rhs_proj->buf_cm != nil) {
        encode_metal_fwd_exact_k_cm(
            ctx, enc, buf_packed, 0, buf_luts, 0,
            rhs_proj->buf_cm, buf_proj_out, buf_row_idx, 0, p_proj
        );
    } else {
        id<MTLComputePipelineState> pso_proj =
            (rhs_proj->k_tile == 8u) ? ctx->pso_fwd_sg8
            : (rhs_proj->k_tile == 16u) ? ctx->pso_fwd_sg16
            : ctx->pso_fwd_sg32;
        [enc setComputePipelineState:pso_proj];
        [enc setBuffer:buf_packed offset:0 atIndex:0];
        [enc setBuffer:buf_luts offset:0 atIndex:1];
        [enc setBuffer:rhs_proj->buf offset:0 atIndex:2];
        [enc setBuffer:buf_proj_out offset:0 atIndex:3];
        [enc setBytes:&p_proj length:sizeof(p_proj) atIndex:4];
        [enc setBuffer:buf_row_idx offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(rhs_proj->k_pad / rhs_proj->k_tile, (m_rows + 31u) / 32u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

static int encode_fvlmm_mps_gemm_on_cb(
    JxMetalBed2BitCtx* ctx,
    id<MTLCommandBuffer> cb,
    id<MTLBuffer> buf_packed,
    id<MTLBuffer> buf_luts,
    id<MTLBuffer> buf_row_idx,
    id<MTLBuffer> buf_d_out,
    id<MTLBuffer> __strong & buf_panel_z,
    size_t& cap_panel_z,
    id<MTLBuffer> __strong & buf_y_rot,
    size_t& cap_y_rot,
    std::unordered_map<uint64_t, MPSMatrixMultiplication*>& mm_cache,
    uint32_t use_row_indices,
    uint32_t bytes_per_snp,
    uint32_t m_rows,
    uint32_t n,
    const JxMetalRhsMatrix* rhs_u_sqrtw,
    NSUInteger z_row_bytes,
    NSUInteger rhs_row_bytes,
    NSUInteger y_row_bytes,
    char* err_buf,
    size_t err_cap
) {
    const uint64_t max_scratch_bytes = (ctx->max_working_set_bytes > 0u)
        ? std::min<uint64_t>(128ull * 1024ull * 1024ull, ctx->max_working_set_bytes / 4u)
        : (128ull * 1024ull * 1024ull);
    const size_t per_row_bytes =
        static_cast<size_t>(z_row_bytes) + static_cast<size_t>(y_row_bytes);
    uint32_t sub_m_cap = static_cast<uint32_t>(
        std::max<size_t>(
            64u,
            (static_cast<size_t>(max_scratch_bytes) / std::max<size_t>(per_row_bytes, 8u))
                & ~static_cast<size_t>(31u)
        )
    );
    sub_m_cap = std::min(sub_m_cap, m_rows);

    const bool use_strips = !rhs_u_sqrtw->mps_strips.empty();
    // Add 1 extra row when using column-offset submatrix descriptors so
    // `offset + cur_m * rowBytes` always stays within buffer length.
    const size_t extra_rows = use_strips ? 1u : 0u;
    const size_t panel_z_bytes =
        (static_cast<size_t>(sub_m_cap) + extra_rows) * static_cast<size_t>(z_row_bytes);
    const size_t y_rot_bytes =
        (static_cast<size_t>(sub_m_cap) + extra_rows) * static_cast<size_t>(y_row_bytes);
    if (!ensure_private_buffer(ctx->device, buf_panel_z, cap_panel_z, panel_z_bytes, err_buf, err_cap) ||
        !ensure_private_buffer(ctx->device, buf_y_rot, cap_y_rot, y_rot_bytes, err_buf, err_cap)) {
        return -4;
    }

    const uint32_t z_stride = static_cast<uint32_t>(z_row_bytes / sizeof(float));
    const uint32_t y_stride = static_cast<uint32_t>(y_row_bytes / sizeof(float));

    MPSMatrix* mat_rhs = nil;
    if (!use_strips) {
        MPSMatrixDescriptor* rhs_desc =
            [MPSMatrixDescriptor matrixDescriptorWithRows:n
                                                 columns:rhs_u_sqrtw->k
                                                rowBytes:rhs_row_bytes
                                                dataType:MPSDataTypeFloat32];
        mat_rhs = [[MPSMatrix alloc] initWithBuffer:rhs_u_sqrtw->buf descriptor:rhs_desc];
        if (mat_rhs == nil) {
            write_err(err_buf, err_cap, "Metal failed to create MPSMatrix for FvLMM RHS");
            return -6;
        }
    }

    for (uint32_t row_off = 0u; row_off < m_rows; row_off += sub_m_cap) {
        const uint32_t cur_m = std::min(sub_m_cap, m_rows - row_off);

        // 1) Unpack 2-bit BED panel -> dense f32 panel_Z[cur_m, z_stride]
        id<MTLComputeCommandEncoder> enc_unpack = [cb computeCommandEncoder];
        if (enc_unpack == nil) {
            write_err(err_buf, err_cap, "Metal failed to create compute encoder for FvLMM unpack");
            return -6;
        }
        BedUnpackIndexedParams up{};
        up.M = cur_m;
        up.N = n;
        up.bytes_per_snp = bytes_per_snp;
        up.row_stride = z_stride;
        up.row_offset = row_off;
        up.use_row_indices = use_row_indices;
        [enc_unpack setComputePipelineState:ctx->pso_unpack_panel_indexed];
        [enc_unpack setBuffer:buf_packed offset:0 atIndex:0];
        [enc_unpack setBuffer:buf_luts offset:0 atIndex:1];
        [enc_unpack setBuffer:buf_row_idx offset:0 atIndex:2];
        [enc_unpack setBuffer:buf_panel_z offset:0 atIndex:3];
        [enc_unpack setBytes:&up length:sizeof(up) atIndex:4];
        const NSUInteger tg_x = 64u;
        const NSUInteger tg_y = 4u;
        [enc_unpack dispatchThreadgroups:MTLSizeMake((bytes_per_snp + tg_x - 1u) / tg_x,
                                                     (cur_m + tg_y - 1u) / tg_y,
                                                     1u)
                   threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, 1u)];
        [enc_unpack endEncoding];

        // 2) Hardware MPS GEMM: Y_rot[cur_m, k] = panel_Z[cur_m, n] @ rhs_u_sqrtw[n, k]
        if (use_strips) {
            for (const JxMetalRhsColStrip& st : rhs_u_sqrtw->mps_strips) {
                const NSUInteger z_off =
                    static_cast<NSUInteger>(st.row_start) * sizeof(float);
                const NSUInteger rhs_off =
                    static_cast<NSUInteger>(st.row_start) * rhs_row_bytes +
                    static_cast<NSUInteger>(st.col_start) * sizeof(float);
                const NSUInteger y_off =
                    static_cast<NSUInteger>(st.col_start) * sizeof(float);
                MPSMatrixDescriptor* z_sub_desc =
                    [MPSMatrixDescriptor matrixDescriptorWithRows:cur_m
                                                         columns:st.row_len
                                                        rowBytes:z_row_bytes
                                                        dataType:MPSDataTypeFloat32];
                MPSMatrixDescriptor* rhs_sub_desc =
                    [MPSMatrixDescriptor matrixDescriptorWithRows:st.row_len
                                                         columns:st.col_len
                                                        rowBytes:rhs_row_bytes
                                                        dataType:MPSDataTypeFloat32];
                MPSMatrixDescriptor* y_sub_desc =
                    [MPSMatrixDescriptor matrixDescriptorWithRows:cur_m
                                                         columns:st.col_len
                                                        rowBytes:y_row_bytes
                                                        dataType:MPSDataTypeFloat32];
                MPSMatrix* mat_z_sub =
                    [[MPSMatrix alloc] initWithBuffer:buf_panel_z offset:z_off descriptor:z_sub_desc];
                MPSMatrix* mat_rhs_sub =
                    [[MPSMatrix alloc] initWithBuffer:rhs_u_sqrtw->buf offset:rhs_off descriptor:rhs_sub_desc];
                MPSMatrix* mat_y_sub =
                    [[MPSMatrix alloc] initWithBuffer:buf_y_rot offset:y_off descriptor:y_sub_desc];
                MPSMatrixMultiplication* mm =
                    mps_get_cached_mm(ctx->device, mm_cache, cur_m, st.col_len, st.row_len);
                if (mat_z_sub == nil || mat_rhs_sub == nil || mat_y_sub == nil || mm == nil) {
                    write_err(err_buf, err_cap, "Metal failed to create striped MPSMatrixMultiplication for FvLMM");
                    return -6;
                }
                [mm encodeToCommandBuffer:cb
                               leftMatrix:mat_z_sub
                              rightMatrix:mat_rhs_sub
                             resultMatrix:mat_y_sub];
            }
        } else {
            MPSMatrixDescriptor* z_desc =
                [MPSMatrixDescriptor matrixDescriptorWithRows:cur_m
                                                     columns:n
                                                    rowBytes:z_row_bytes
                                                    dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor* y_desc =
                [MPSMatrixDescriptor matrixDescriptorWithRows:cur_m
                                                     columns:rhs_u_sqrtw->k
                                                    rowBytes:y_row_bytes
                                                    dataType:MPSDataTypeFloat32];
            MPSMatrix* mat_z = [[MPSMatrix alloc] initWithBuffer:buf_panel_z descriptor:z_desc];
            MPSMatrix* mat_y = [[MPSMatrix alloc] initWithBuffer:buf_y_rot descriptor:y_desc];
            MPSMatrixMultiplication* mm =
                mps_get_cached_mm(ctx->device, mm_cache, cur_m, rhs_u_sqrtw->k, n);
            if (mat_z == nil || mat_y == nil || mm == nil) {
                write_err(err_buf, err_cap, "Metal failed to create MPSMatrixMultiplication for FvLMM");
                return -6;
            }
            [mm encodeToCommandBuffer:cb
                           leftMatrix:mat_z
                          rightMatrix:mat_rhs
                         resultMatrix:mat_y];
        }

        // 3) GPU row sum-of-squares reduction: d_out[row_off + r] = sum_c Y_rot[r, c]^2
        id<MTLComputeCommandEncoder> enc_ss = [cb computeCommandEncoder];
        if (enc_ss == nil) {
            write_err(err_buf, err_cap, "Metal failed to create compute encoder for FvLMM row sumsq");
            return -6;
        }
        BedPanelRowSumSqParams ss{};
        ss.M = cur_m;
        ss.K = rhs_u_sqrtw->k;
        ss.row_stride = y_stride;
        ss.out_offset = row_off;
        [enc_ss setComputePipelineState:ctx->pso_panel_row_sumsq];
        [enc_ss setBuffer:buf_y_rot offset:0 atIndex:0];
        [enc_ss setBuffer:buf_d_out offset:0 atIndex:1];
        [enc_ss setBytes:&ss length:sizeof(ss) atIndex:2];
        constexpr NSUInteger simds_per_tg = 4u;
        const NSUInteger n_tgs = (cur_m + simds_per_tg - 1u) / simds_per_tg;
        [enc_ss dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(32u * simds_per_tg, 1, 1)];
        [enc_ss endEncoding];
    }

    return 0;
}

int jx_metal_bed2bit_fvlmm_fused_stats(
    JxMetalBed2BitCtx* ctx,
    const uint8_t* packed,
    size_t packed_bytes,
    uint32_t bytes_per_snp,
    const uint32_t* row_indices,
    const float* lut4,
    uint32_t m_rows,
    uint32_t n,
    const JxMetalRhsMatrix* rhs_u_sqrtw,
    const JxMetalRhsMatrix* rhs_proj,
    double* out_d_f64,
    float* out_proj_f32,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!ctx || !packed || !lut4 || !rhs_u_sqrtw || !rhs_proj || !out_d_f64 || !out_proj_f32 ||
            m_rows == 0 || n == 0) {
            write_err(err_buf, err_cap, "invalid arguments to fvlmm_fused_stats");
            return -1;
        }
        if (rhs_u_sqrtw->n != n || rhs_proj->n != n) {
            write_err(err_buf, err_cap, "RHS sample dimension mismatch in fvlmm_fused_stats");
            return -2;
        }
        if (rhs_u_sqrtw->k_tile == 1u) {
            write_err(err_buf, err_cap, "fvlmm_fused_stats requires rhs_u_sqrtw->k >= 2");
            return -2;
        }
        uint32_t expected_bps = (n + 3u) / 4u;
        if (bytes_per_snp != expected_bps) {
            write_err(err_buf, err_cap, "bytes_per_snp mismatch in fvlmm_fused_stats");
            return -3;
        }

        std::lock_guard<std::mutex> lock(ctx->staging_mu);

        NSUInteger z_row_bytes = 0u, rhs_row_bytes = 0u, y_row_bytes = 0u;
        const bool use_gemm =
            can_use_fvlmm_mps_gemm(n, rhs_u_sqrtw, &z_row_bytes, &rhs_row_bytes, &y_row_bytes);

        const uint32_t n_k_tiles = use_gemm ? 1u : (rhs_u_sqrtw->k_pad / rhs_u_sqrtw->k_tile);
        const size_t luts_bytes = static_cast<size_t>(m_rows) * 4u * sizeof(float);
        const size_t row_idx_bytes = row_indices ? static_cast<size_t>(m_rows) * sizeof(uint32_t) : 64u;
        const size_t d_partials_bytes =
            static_cast<size_t>(m_rows) * static_cast<size_t>(n_k_tiles) * sizeof(float);
        const size_t proj_out_bytes =
            static_cast<size_t>(m_rows) * static_cast<size_t>(rhs_proj->k) * sizeof(float);

        if (!ensure_shared_buffer(ctx->device, ctx->buf_packed, ctx->cap_packed, packed_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_luts, ctx->cap_luts, luts_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_row_idx, ctx->cap_row_idx, row_idx_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_out, ctx->cap_out, d_partials_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_t, ctx->cap_t, proj_out_bytes, err_buf, err_cap)) {
            return -4;
        }

        std::memcpy([ctx->buf_packed contents], packed, packed_bytes);
        std::memcpy([ctx->buf_luts contents], lut4, luts_bytes);
        if (row_indices) {
            std::memcpy([ctx->buf_row_idx contents], row_indices, static_cast<size_t>(m_rows) * sizeof(uint32_t));
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            write_err(err_buf, err_cap, "Metal failed to create command buffer for fvlmm_fused_stats");
            return -5;
        }

        const uint32_t use_ridx = row_indices ? 1u : 0u;
        if (use_gemm) {
            int rc = encode_fvlmm_mps_gemm_on_cb(
                ctx,
                cb,
                ctx->buf_packed,
                ctx->buf_luts,
                ctx->buf_row_idx,
                ctx->buf_out,
                ctx->buf_fvlmm_panel_z,
                ctx->cap_fvlmm_panel_z,
                ctx->buf_fvlmm_y_rot,
                ctx->cap_fvlmm_y_rot,
                ctx->fvlmm_mm_cache,
                use_ridx,
                bytes_per_snp,
                m_rows,
                n,
                rhs_u_sqrtw,
                z_row_bytes,
                rhs_row_bytes,
                y_row_bytes,
                err_buf,
                err_cap
            );
            if (rc != 0) {
                return rc;
            }
            id<MTLComputeCommandEncoder> enc_proj = [cb computeCommandEncoder];
            if (enc_proj == nil) {
                write_err(err_buf, err_cap, "Metal failed to create compute encoder for fvlmm proj");
                return -6;
            }
            encode_fvlmm_proj_on_enc(
                ctx,
                enc_proj,
                ctx->buf_packed,
                ctx->buf_luts,
                ctx->buf_row_idx,
                ctx->buf_t,
                use_ridx,
                bytes_per_snp,
                m_rows,
                n,
                rhs_proj
            );
            [enc_proj endEncoding];
        } else {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                write_err(err_buf, err_cap, "Metal failed to create compute encoder for fvlmm_fused_stats");
                return -6;
            }

            // Dispatch 1: d_partials[m, n_k_tiles] = row sum-of-squares of Z @ (U * sqrt(w))
            BedGemmParams p_sumsq{};
            p_sumsq.M = m_rows;
            p_sumsq.N = n;
            p_sumsq.bytes_per_snp = bytes_per_snp;
            p_sumsq.padded_n = rhs_u_sqrtw->padded_n;
            p_sumsq.K = rhs_u_sqrtw->k;
            p_sumsq.K_pad = rhs_u_sqrtw->k_pad;
            p_sumsq.K_out_stride = n_k_tiles;
            p_sumsq.use_row_indices = use_ridx;
            p_sumsq.n_strips = 1u;
            p_sumsq.strip_rows = m_rows;

            id<MTLComputePipelineState> pso_sumsq =
                (rhs_u_sqrtw->k_tile == 8u) ? ctx->pso_sumsq_sg8
                : (rhs_u_sqrtw->k_tile == 16u) ? ctx->pso_sumsq_sg16
                : ctx->pso_sumsq_sg32;
            [enc setComputePipelineState:pso_sumsq];
            [enc setBuffer:ctx->buf_packed offset:0 atIndex:0];
            [enc setBuffer:ctx->buf_luts offset:0 atIndex:1];
            [enc setBuffer:rhs_u_sqrtw->buf offset:0 atIndex:2];
            [enc setBuffer:ctx->buf_out offset:0 atIndex:3];
            [enc setBytes:&p_sumsq length:sizeof(p_sumsq) atIndex:4];
            [enc setBuffer:ctx->buf_row_idx offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(n_k_tiles, (m_rows + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // Dispatch 2: proj_out[m, 1 + p] = Z @ [U * py_tilde, U * wx_tilde]
            encode_fvlmm_proj_on_enc(
                ctx,
                enc,
                ctx->buf_packed,
                ctx->buf_luts,
                ctx->buf_row_idx,
                ctx->buf_t,
                use_ridx,
                bytes_per_snp,
                m_rows,
                n,
                rhs_proj
            );
            [enc endEncoding];
        }

        [cb commit];
        [cb waitUntilCompleted];

        if ([cb status] != MTLCommandBufferStatusCompleted) {
            NSError* err = [cb error];
            std::string msg = "Metal fvlmm_fused_stats command buffer failed";
            if (err != nil) {
                msg += ": ";
                msg += [[err localizedDescription] UTF8String];
            }
            write_err(err_buf, err_cap, msg);
            return -7;
        }

        const float* p_src = static_cast<const float*>([ctx->buf_out contents]);
        if (use_gemm) {
            for (uint32_t r = 0u; r < m_rows; ++r) {
                out_d_f64[r] = static_cast<double>(p_src[r]);
            }
        } else {
            for (uint32_t r = 0u; r < m_rows; ++r) {
                const float* row = p_src + static_cast<size_t>(r) * static_cast<size_t>(n_k_tiles);
                double acc = 0.0;
                for (uint32_t t = 0u; t < n_k_tiles; ++t) {
                    acc += static_cast<double>(row[t]);
                }
                out_d_f64[r] = acc;
            }
        }
        std::memcpy(out_proj_f32, [ctx->buf_t contents], proj_out_bytes);
        return 0;
    }
}

struct JxMetalFvlmmAsyncSlot {
    id<MTLBuffer> buf_packed = nil;
    size_t cap_packed = 0;
    id<MTLBuffer> buf_luts = nil;
    size_t cap_luts = 0;
    id<MTLBuffer> buf_row_idx = nil;
    size_t cap_row_idx = 0;
    id<MTLBuffer> buf_d_partials = nil;
    size_t cap_d_partials = 0;
    id<MTLBuffer> buf_proj_out = nil;
    size_t cap_proj_out = 0;
    id<MTLBuffer> buf_panel_z = nil;
    size_t cap_panel_z = 0;
    id<MTLBuffer> buf_y_rot = nil;
    size_t cap_y_rot = 0;
    id<MTLCommandBuffer> cb = nil;
    uint32_t m_rows = 0;
    uint32_t n_k_tiles = 0;
    uint32_t proj_k = 0;
    bool used_gemm_path = false;
};

struct JxMetalFvlmmAsync {
    JxMetalFvlmmAsyncSlot slots[2];
    std::unordered_map<uint64_t, MPSMatrixMultiplication*> mm_cache;
};

JxMetalFvlmmAsync* jx_metal_bed2bit_fvlmm_async_create(void) {
    @autoreleasepool {
        return new JxMetalFvlmmAsync();
    }
}

void jx_metal_bed2bit_fvlmm_async_destroy(JxMetalFvlmmAsync* st) {
    if (!st) return;
    @autoreleasepool {
        for (int i = 0; i < 2; ++i) {
            if (st->slots[i].cb != nil) {
                [st->slots[i].cb waitUntilCompleted];
                st->slots[i].cb = nil;
            }
        }
        st->mm_cache.clear();
        delete st;
    }
}

int jx_metal_bed2bit_fvlmm_async_submit(
    JxMetalBed2BitCtx* ctx,
    JxMetalFvlmmAsync* st,
    uint32_t slot_idx,
    const uint8_t* packed,
    size_t packed_bytes,
    uint32_t bytes_per_snp,
    const uint32_t* row_indices,
    const float* lut4,
    uint32_t m_rows,
    uint32_t n,
    const JxMetalRhsMatrix* rhs_u_sqrtw,
    const JxMetalRhsMatrix* rhs_proj,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!ctx || !st || !packed || !lut4 || !rhs_u_sqrtw || !rhs_proj || m_rows == 0 || n == 0) {
            write_err(err_buf, err_cap, "invalid arguments to fvlmm_async_submit");
            return -1;
        }
        if (rhs_u_sqrtw->n != n || rhs_proj->n != n || rhs_u_sqrtw->k_tile == 1u) {
            write_err(err_buf, err_cap, "RHS dimension mismatch in fvlmm_async_submit");
            return -2;
        }
        uint32_t expected_bps = (n + 3u) / 4u;
        if (bytes_per_snp != expected_bps) {
            write_err(err_buf, err_cap, "bytes_per_snp mismatch in fvlmm_async_submit");
            return -3;
        }

        JxMetalFvlmmAsyncSlot& slot = st->slots[slot_idx & 1u];
        if (slot.cb != nil) {
            [slot.cb waitUntilCompleted];
            slot.cb = nil;
        }

        NSUInteger z_row_bytes = 0u, rhs_row_bytes = 0u, y_row_bytes = 0u;
        const bool use_gemm =
            can_use_fvlmm_mps_gemm(n, rhs_u_sqrtw, &z_row_bytes, &rhs_row_bytes, &y_row_bytes);

        const uint32_t n_k_tiles = use_gemm ? 1u : (rhs_u_sqrtw->k_pad / rhs_u_sqrtw->k_tile);
        const size_t luts_bytes = static_cast<size_t>(m_rows) * 4u * sizeof(float);
        const size_t row_idx_bytes = row_indices ? static_cast<size_t>(m_rows) * sizeof(uint32_t) : 64u;
        const size_t d_partials_bytes =
            static_cast<size_t>(m_rows) * static_cast<size_t>(n_k_tiles) * sizeof(float);
        const size_t proj_out_bytes =
            static_cast<size_t>(m_rows) * static_cast<size_t>(rhs_proj->k) * sizeof(float);

        if (!ensure_shared_buffer(ctx->device, slot.buf_packed, slot.cap_packed, packed_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, slot.buf_luts, slot.cap_luts, luts_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, slot.buf_row_idx, slot.cap_row_idx, row_idx_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, slot.buf_d_partials, slot.cap_d_partials, d_partials_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, slot.buf_proj_out, slot.cap_proj_out, proj_out_bytes, err_buf, err_cap)) {
            return -4;
        }

        std::memcpy([slot.buf_packed contents], packed, packed_bytes);
        std::memcpy([slot.buf_luts contents], lut4, luts_bytes);
        if (row_indices) {
            std::memcpy([slot.buf_row_idx contents], row_indices, static_cast<size_t>(m_rows) * sizeof(uint32_t));
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            write_err(err_buf, err_cap, "Metal failed to create command buffer for fvlmm_async_submit");
            return -5;
        }

        const uint32_t use_ridx = row_indices ? 1u : 0u;
        if (use_gemm) {
            int rc = encode_fvlmm_mps_gemm_on_cb(
                ctx,
                cb,
                slot.buf_packed,
                slot.buf_luts,
                slot.buf_row_idx,
                slot.buf_d_partials,
                slot.buf_panel_z,
                slot.cap_panel_z,
                slot.buf_y_rot,
                slot.cap_y_rot,
                st->mm_cache,
                use_ridx,
                bytes_per_snp,
                m_rows,
                n,
                rhs_u_sqrtw,
                z_row_bytes,
                rhs_row_bytes,
                y_row_bytes,
                err_buf,
                err_cap
            );
            if (rc != 0) {
                return rc;
            }
            id<MTLComputeCommandEncoder> enc_proj = [cb computeCommandEncoder];
            if (enc_proj == nil) {
                write_err(err_buf, err_cap, "Metal failed to create compute encoder for fvlmm async proj");
                return -6;
            }
            encode_fvlmm_proj_on_enc(
                ctx,
                enc_proj,
                slot.buf_packed,
                slot.buf_luts,
                slot.buf_row_idx,
                slot.buf_proj_out,
                use_ridx,
                bytes_per_snp,
                m_rows,
                n,
                rhs_proj
            );
            [enc_proj endEncoding];
        } else {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                write_err(err_buf, err_cap, "Metal failed to create compute encoder for fvlmm_async_submit");
                return -6;
            }

            // Dispatch 1: d_partials[m, n_k_tiles]
            BedGemmParams p_sumsq{};
            p_sumsq.M = m_rows;
            p_sumsq.N = n;
            p_sumsq.bytes_per_snp = bytes_per_snp;
            p_sumsq.padded_n = rhs_u_sqrtw->padded_n;
            p_sumsq.K = rhs_u_sqrtw->k;
            p_sumsq.K_pad = rhs_u_sqrtw->k_pad;
            p_sumsq.K_out_stride = n_k_tiles;
            p_sumsq.use_row_indices = use_ridx;
            p_sumsq.n_strips = 1u;
            p_sumsq.strip_rows = m_rows;

            id<MTLComputePipelineState> pso_sumsq =
                (rhs_u_sqrtw->k_tile == 8u) ? ctx->pso_sumsq_sg8
                : (rhs_u_sqrtw->k_tile == 16u) ? ctx->pso_sumsq_sg16
                : ctx->pso_sumsq_sg32;
            [enc setComputePipelineState:pso_sumsq];
            [enc setBuffer:slot.buf_packed offset:0 atIndex:0];
            [enc setBuffer:slot.buf_luts offset:0 atIndex:1];
            [enc setBuffer:rhs_u_sqrtw->buf offset:0 atIndex:2];
            [enc setBuffer:slot.buf_d_partials offset:0 atIndex:3];
            [enc setBytes:&p_sumsq length:sizeof(p_sumsq) atIndex:4];
            [enc setBuffer:slot.buf_row_idx offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(n_k_tiles, (m_rows + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // Dispatch 2: proj_out[m, 1 + p]
            encode_fvlmm_proj_on_enc(
                ctx,
                enc,
                slot.buf_packed,
                slot.buf_luts,
                slot.buf_row_idx,
                slot.buf_proj_out,
                use_ridx,
                bytes_per_snp,
                m_rows,
                n,
                rhs_proj
            );
            [enc endEncoding];
        }

        [cb commit];

        slot.cb = cb;
        slot.m_rows = m_rows;
        slot.n_k_tiles = n_k_tiles;
        slot.proj_k = rhs_proj->k;
        slot.used_gemm_path = use_gemm;
        return 0;
    }
}

int jx_metal_bed2bit_fvlmm_async_wait(
    JxMetalFvlmmAsync* st,
    uint32_t slot_idx,
    double* out_d_f64,
    size_t out_d_len,
    float* out_proj_f32,
    size_t out_proj_len,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!st || !out_d_f64 || !out_proj_f32) {
            write_err(err_buf, err_cap, "invalid arguments to fvlmm_async_wait");
            return -1;
        }
        JxMetalFvlmmAsyncSlot& slot = st->slots[slot_idx & 1u];
        id<MTLCommandBuffer> cb = slot.cb;
        slot.cb = nil;
        if (cb == nil) {
            write_err(err_buf, err_cap, "no in-flight command buffer in slot");
            return -2;
        }
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            NSError* err = [cb error];
            std::string msg = "Metal fvlmm_async command buffer failed";
            if (err != nil) {
                msg += ": ";
                msg += [[err localizedDescription] UTF8String];
            }
            write_err(err_buf, err_cap, msg);
            return -7;
        }

        const uint32_t m_rows = slot.m_rows;
        const uint32_t n_k_tiles = slot.n_k_tiles;
        const size_t need_d = static_cast<size_t>(m_rows);
        const size_t need_proj = static_cast<size_t>(m_rows) * static_cast<size_t>(slot.proj_k);
        if (out_d_len < need_d || out_proj_len < need_proj) {
            write_err(err_buf, err_cap, "fvlmm_async_wait output buffer smaller than slot dimensions");
            return -3;
        }

        const float* p_src = static_cast<const float*>([slot.buf_d_partials contents]);
        if (slot.used_gemm_path) {
            for (uint32_t r = 0u; r < m_rows; ++r) {
                out_d_f64[r] = static_cast<double>(p_src[r]);
            }
        } else {
            for (uint32_t r = 0u; r < m_rows; ++r) {
                const float* row = p_src + static_cast<size_t>(r) * static_cast<size_t>(n_k_tiles);
                double acc = 0.0;
                for (uint32_t t = 0u; t < n_k_tiles; ++t) {
                    acc += static_cast<double>(row[t]);
                }
                out_d_f64[r] = acc;
            }
        }
        std::memcpy(out_proj_f32, [slot.buf_proj_out contents], need_proj * sizeof(float));
        return 0;
    }
}

struct BedUnpackParams {
    uint32_t M;
    uint32_t N;
    uint32_t bytes_per_snp;
    uint32_t row_stride;
};

static bool grm_f32_fits_mps_budget(
    const JxMetalBed2BitCtx* ctx,
    uint32_t n,
    NSUInteger* out_grm_row_bytes,
    size_t* out_grm_bytes
) {
    if (!ctx || n == 0u) {
        return false;
    }
    const NSUInteger grm_row_bytes =
        [MPSMatrixDescriptor rowBytesForColumns:n dataType:MPSDataTypeFloat32];
    if (grm_row_bytes == 0u || (grm_row_bytes % sizeof(float)) != 0u) {
        return false;
    }
    const uint64_t grm_bytes_u64 = static_cast<uint64_t>(grm_row_bytes) * static_cast<uint64_t>(n);
    const uint64_t max_grm_budget = (ctx->max_working_set_bytes > 0u)
        ? std::min<uint64_t>(ctx->max_working_set_bytes / 2u, 2048ull * 1024ull * 1024ull)
        : (1024ull * 1024ull * 1024ull);
    if (grm_bytes_u64 > max_grm_budget) {
        return false;
    }
    if (out_grm_row_bytes) *out_grm_row_bytes = grm_row_bytes;
    if (out_grm_bytes) *out_grm_bytes = static_cast<size_t>(grm_bytes_u64);
    return true;
}

int jx_metal_bed2bit_grm_can_hold(const JxMetalBed2BitCtx* ctx, uint32_t n) {
    @autoreleasepool {
        return grm_f32_fits_mps_budget(ctx, n, nullptr, nullptr) ? 1 : 0;
    }
}

// Accumulates G(n, n) += Z_2bit(m_rows, n)^T * Z_2bit(m_rows, n) via in-VRAM 2-bit
// unpack + MPSMatrixMultiplication, then adds the resulting f32 Gram block into
// caller-owned row-major f64 `out_grm_f64`.
int jx_metal_bed2bit_grm_syrk_chunk(
    JxMetalBed2BitCtx* ctx,
    const uint8_t* packed_ptr,
    size_t packed_len,
    uint32_t bytes_per_snp,
    const float* lut4_ptr,
    uint32_t m_rows,
    uint32_t n,
    double* out_grm_f64,
    size_t out_grm_len,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !packed_ptr || !lut4_ptr || !out_grm_f64) {
        write_err(err_buf, err_cap, "Null argument to jx_metal_bed2bit_grm_syrk_chunk");
        return -1;
    }
    if (m_rows == 0u || n == 0u || bytes_per_snp == 0u) {
        return 0;
    }
    const size_t need_packed = static_cast<size_t>(m_rows) * static_cast<size_t>(bytes_per_snp);
    const size_t need_out = static_cast<size_t>(n) * static_cast<size_t>(n);
    if (packed_len < need_packed || out_grm_len < need_out) {
        write_err(err_buf, err_cap, "Buffer length too small in jx_metal_bed2bit_grm_syrk_chunk");
        return -2;
    }
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(ctx->staging_mu);

        const NSUInteger panel_row_bytes =
            [MPSMatrixDescriptor rowBytesForColumns:n dataType:MPSDataTypeFloat32];
        NSUInteger grm_row_bytes = 0u;
        size_t grm_bytes = 0u;
        if (panel_row_bytes == 0u || (panel_row_bytes % sizeof(float)) != 0u) {
            write_err(err_buf, err_cap, "Invalid MPS panel rowBytes alignment for GRM");
            return -3;
        }
        if (!grm_f32_fits_mps_budget(ctx, n, &grm_row_bytes, &grm_bytes)) {
            write_err(err_buf, err_cap, "GRM f32 matrix exceeds Metal working-set budget");
            return -4;
        }
        const uint32_t panel_row_stride = static_cast<uint32_t>(panel_row_bytes / sizeof(float));
        const size_t grm_row_stride = static_cast<size_t>(grm_row_bytes / sizeof(float));

        // Cap unpacked f32 panel to ~128 MiB by sub-slabbing over m_rows when needed.
        constexpr size_t MAX_PANEL_BYTES = 128u * 1024u * 1024u;
        uint32_t slab_rows_cap = static_cast<uint32_t>(
            std::max<size_t>(64u, MAX_PANEL_BYTES / std::max<size_t>(panel_row_bytes, 4u))
        );
        slab_rows_cap = std::min(slab_rows_cap, m_rows);

        const size_t luts_bytes = static_cast<size_t>(m_rows) * 4u * sizeof(float);
        const size_t panel_bytes = static_cast<size_t>(slab_rows_cap) * static_cast<size_t>(panel_row_bytes);
        if (!ensure_shared_buffer(ctx->device, ctx->buf_packed, ctx->cap_packed, need_packed, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_luts, ctx->cap_luts, luts_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_grm_panel, ctx->cap_grm_panel, panel_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_grm_out, ctx->cap_grm_out, grm_bytes, err_buf, err_cap)) {
            return -5;
        }

        std::memcpy([ctx->buf_packed contents], packed_ptr, need_packed);
        std::memcpy([ctx->buf_luts contents], lut4_ptr, luts_bytes);

        MPSMatrixDescriptor* grm_desc =
            [MPSMatrixDescriptor matrixDescriptorWithRows:n
                                                 columns:n
                                                rowBytes:grm_row_bytes
                                                dataType:MPSDataTypeFloat32];
        MPSMatrix* mat_grm = [[MPSMatrix alloc] initWithBuffer:ctx->buf_grm_out descriptor:grm_desc];
        if (mat_grm == nil) {
            write_err(err_buf, err_cap, "Metal failed to create MPSMatrix for GRM output");
            return -6;
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            write_err(err_buf, err_cap, "Metal failed to create command buffer for GRM");
            return -7;
        }

        for (uint32_t slab_start = 0u; slab_start < m_rows; slab_start += slab_rows_cap) {
            const uint32_t cur_m = std::min(slab_rows_cap, m_rows - slab_start);
            const NSUInteger packed_off =
                static_cast<NSUInteger>(static_cast<uint64_t>(slab_start) * static_cast<uint64_t>(bytes_per_snp));
            const NSUInteger luts_off =
                static_cast<NSUInteger>(static_cast<uint64_t>(slab_start) * 4u * sizeof(float));

            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                write_err(err_buf, err_cap, "Metal failed to create compute encoder for GRM unpack");
                return -8;
            }
            BedUnpackParams up{};
            up.M = cur_m;
            up.N = n;
            up.bytes_per_snp = bytes_per_snp;
            up.row_stride = panel_row_stride;
            [enc setComputePipelineState:ctx->pso_unpack_panel];
            [enc setBuffer:ctx->buf_packed offset:packed_off atIndex:0];
            [enc setBuffer:ctx->buf_luts offset:luts_off atIndex:1];
            [enc setBuffer:ctx->buf_grm_panel offset:0 atIndex:2];
            [enc setBytes:&up length:sizeof(up) atIndex:3];
            const NSUInteger tg_x = 64u;
            const NSUInteger tg_y = 4u;
            [enc dispatchThreadgroups:MTLSizeMake((bytes_per_snp + tg_x - 1u) / tg_x,
                                                  (cur_m + tg_y - 1u) / tg_y,
                                                  1u)
                threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, 1u)];
            [enc endEncoding];

            MPSMatrixDescriptor* panel_desc =
                [MPSMatrixDescriptor matrixDescriptorWithRows:cur_m
                                                     columns:n
                                                    rowBytes:panel_row_bytes
                                                    dataType:MPSDataTypeFloat32];
            MPSMatrix* mat_panel =
                [[MPSMatrix alloc] initWithBuffer:ctx->buf_grm_panel descriptor:panel_desc];
            MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
                initWithDevice:ctx->device
                 transposeLeft:YES
                transposeRight:NO
                    resultRows:n
                 resultColumns:n
               interiorColumns:cur_m
                         alpha:1.0
                          beta:(slab_start == 0u ? 0.0 : 1.0)];
            if (mat_panel == nil || mm == nil) {
                write_err(err_buf, err_cap, "Metal failed to create MPSMatrixMultiplication for GRM");
                return -9;
            }
            [mm encodeToCommandBuffer:cb
                           leftMatrix:mat_panel
                          rightMatrix:mat_panel
                         resultMatrix:mat_grm];
        }

        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            std::string msg = "Metal GRM MPS command buffer failed";
            if ([cb error] != nil) {
                msg += ": ";
                msg += [[[cb error] localizedDescription] UTF8String];
            }
            write_err(err_buf, err_cap, msg);
            return -10;
        }

        const float* grm_src = static_cast<const float*>([ctx->buf_grm_out contents]);
        for (uint32_t i = 0u; i < n; ++i) {
            const float* src_row = grm_src + static_cast<size_t>(i) * grm_row_stride;
            double* dst_row = out_grm_f64 + static_cast<size_t>(i) * static_cast<size_t>(n);
            for (uint32_t j = 0u; j < n; ++j) {
                dst_row[j] += static_cast<double>(src_row[j]);
            }
        }
        return 0;
    }
}

// Stateful GPU GRM accumulator: caches MPSMatrixMultiplication objects, computes
// only lower-triangle tiles (4x4 -> 10/16 tiles when N >= 512), keeps f32 GRM
// resident on GPU across `flush_every` chunks (beta=1.0), and supports f32 or f16
// unpacked panels into f32 output.
struct JxMetalGrmAccum {
    JxMetalBed2BitCtx* ctx = nullptr;
    uint32_t n = 0;
    uint32_t bytes_per_snp = 0;
    uint32_t max_chunk_rows = 0;
    uint32_t slab_rows_cap = 0;
    uint32_t flush_every = 16;
    uint32_t chunks_in_gpu = 0;
    uint32_t n_tiles = 1;
    uint32_t tile_n = 0;
    bool use_fp16 = false;
    NSUInteger panel_row_bytes = 0;
    uint32_t panel_row_stride = 0;
    NSUInteger grm_row_bytes = 0;
    size_t grm_row_stride = 0;
    id<MTLBuffer> buf_packed = nil;
    id<MTLBuffer> buf_luts = nil;
    id<MTLBuffer> buf_panel = nil;
    id<MTLBuffer> buf_grm_out = nil;
    MPSMatrix* mat_grm = nil;
    std::unordered_map<uint64_t, MPSMatrixMultiplication*> mm_cache;
};

static MPSMatrixMultiplication* grm_accum_get_mm(
    JxMetalGrmAccum* acc,
    uint32_t ti_n,
    uint32_t tj_n,
    uint32_t cur_m,
    bool beta_one
) {
    const uint64_t key = (static_cast<uint64_t>(ti_n) << 40)
        | (static_cast<uint64_t>(tj_n) << 20)
        | (static_cast<uint64_t>(cur_m) << 1)
        | (beta_one ? 1ull : 0ull);
    auto it = acc->mm_cache.find(key);
    if (it != acc->mm_cache.end()) {
        return it->second;
    }
    MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
        initWithDevice:acc->ctx->device
         transposeLeft:YES
        transposeRight:NO
            resultRows:ti_n
         resultColumns:tj_n
       interiorColumns:cur_m
                 alpha:1.0
                  beta:(beta_one ? 1.0 : 0.0)];
    if (mm != nil) {
        acc->mm_cache.emplace(key, mm);
    }
    return mm;
}

static void grm_accum_flush_lower_triangle(
    const JxMetalGrmAccum* acc,
    double* out_grm_f64
) {
    const float* grm_src = static_cast<const float*>([acc->buf_grm_out contents]);
    const size_t n = static_cast<size_t>(acc->n);
    const size_t stride = acc->grm_row_stride;
    for (size_t i = 0; i < n; ++i) {
        const float* src_row = grm_src + i * stride;
        double* dst_row = out_grm_f64 + i * n;
        for (size_t j = 0; j <= i; ++j) {
            dst_row[j] += static_cast<double>(src_row[j]);
        }
    }
}

JxMetalGrmAccum* jx_metal_bed2bit_grm_accum_create(
    JxMetalBed2BitCtx* ctx,
    uint32_t n,
    uint32_t max_chunk_rows,
    uint32_t bytes_per_snp,
    uint32_t use_fp16,
    uint32_t flush_every,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || n == 0u || max_chunk_rows == 0u || bytes_per_snp == 0u) {
        write_err(err_buf, err_cap, "Invalid arguments to jx_metal_bed2bit_grm_accum_create");
        return nullptr;
    }
    @autoreleasepool {
        NSUInteger grm_row_bytes = 0u;
        size_t grm_bytes = 0u;
        if (!grm_f32_fits_mps_budget(ctx, n, &grm_row_bytes, &grm_bytes)) {
            write_err(err_buf, err_cap, "GRM f32 matrix exceeds Metal working-set budget");
            return nullptr;
        }
        const bool fp16 = (use_fp16 != 0u);
        const MPSDataType panel_dtype = fp16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
        const size_t panel_elem_bytes = fp16 ? sizeof(uint16_t) : sizeof(float);
        const NSUInteger panel_row_bytes =
            [MPSMatrixDescriptor rowBytesForColumns:n dataType:panel_dtype];
        if (panel_row_bytes == 0u || (panel_row_bytes % panel_elem_bytes) != 0u) {
            write_err(err_buf, err_cap, "Invalid MPS panel rowBytes alignment for GRM accum");
            return nullptr;
        }

        constexpr size_t MAX_PANEL_BYTES = 128u * 1024u * 1024u;
        uint32_t slab_rows_cap = static_cast<uint32_t>(
            std::max<size_t>(64u, MAX_PANEL_BYTES / std::max<size_t>(panel_row_bytes, 4u))
        );
        slab_rows_cap = std::min(slab_rows_cap, max_chunk_rows);

        const size_t packed_bytes =
            static_cast<size_t>(max_chunk_rows) * static_cast<size_t>(bytes_per_snp);
        const size_t luts_bytes = static_cast<size_t>(max_chunk_rows) * 4u * sizeof(float);
        const size_t panel_bytes =
            static_cast<size_t>(slab_rows_cap) * static_cast<size_t>(panel_row_bytes);

        id<MTLBuffer> buf_packed =
            [ctx->device newBufferWithLength:packed_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_luts =
            [ctx->device newBufferWithLength:luts_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_panel =
            [ctx->device newBufferWithLength:panel_bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> buf_grm_out =
            [ctx->device newBufferWithLength:grm_bytes options:MTLResourceStorageModeShared];
        if (!buf_packed || !buf_luts || !buf_panel || !buf_grm_out) {
            write_err(err_buf, err_cap, "Metal failed to allocate buffers for GRM accumulator");
            return nullptr;
        }
        MPSMatrixDescriptor* grm_desc =
            [MPSMatrixDescriptor matrixDescriptorWithRows:n
                                                 columns:n
                                                rowBytes:grm_row_bytes
                                                dataType:MPSDataTypeFloat32];
        MPSMatrix* mat_grm = [[MPSMatrix alloc] initWithBuffer:buf_grm_out descriptor:grm_desc];
        if (mat_grm == nil) {
            write_err(err_buf, err_cap, "Metal failed to create MPSMatrix for GRM accumulator");
            return nullptr;
        }

        auto* acc = new JxMetalGrmAccum();
        acc->ctx = ctx;
        acc->n = n;
        acc->bytes_per_snp = bytes_per_snp;
        acc->max_chunk_rows = max_chunk_rows;
        acc->slab_rows_cap = slab_rows_cap;
        acc->flush_every = std::max<uint32_t>(1u, flush_every);
        acc->chunks_in_gpu = 0u;
        acc->use_fp16 = fp16;
        acc->panel_row_bytes = panel_row_bytes;
        acc->panel_row_stride = static_cast<uint32_t>(panel_row_bytes / panel_elem_bytes);
        acc->grm_row_bytes = grm_row_bytes;
        acc->grm_row_stride = static_cast<size_t>(grm_row_bytes / sizeof(float));
        acc->buf_packed = buf_packed;
        acc->buf_luts = buf_luts;
        acc->buf_panel = buf_panel;
        acc->buf_grm_out = buf_grm_out;
        acc->mat_grm = mat_grm;

        if (n >= 512u) {
            const uint32_t target_tiles = 4u;
            const uint32_t tile_n = round_up_u32((n + target_tiles - 1u) / target_tiles, 16u);
            acc->tile_n = tile_n;
            acc->n_tiles = (n + tile_n - 1u) / tile_n;
        } else {
            acc->tile_n = n;
            acc->n_tiles = 1u;
        }
        return acc;
    }
}

void jx_metal_bed2bit_grm_accum_destroy(JxMetalGrmAccum* acc) {
    if (!acc) return;
    @autoreleasepool {
        acc->mm_cache.clear();
        delete acc;
    }
}

int jx_metal_bed2bit_grm_accum_push(
    JxMetalGrmAccum* acc,
    const uint8_t* packed_ptr,
    size_t packed_len,
    const float* lut4_ptr,
    uint32_t m_rows,
    double* out_grm_f64,
    size_t out_grm_len,
    char* err_buf,
    size_t err_cap
) {
    if (!acc || !packed_ptr || !lut4_ptr || !out_grm_f64) {
        write_err(err_buf, err_cap, "Null argument to jx_metal_bed2bit_grm_accum_push");
        return -1;
    }
    if (m_rows == 0u) {
        return 0;
    }
    if (m_rows > acc->max_chunk_rows) {
        write_err(err_buf, err_cap, "m_rows exceeds max_chunk_rows in grm_accum_push");
        return -2;
    }
    const size_t need_packed =
        static_cast<size_t>(m_rows) * static_cast<size_t>(acc->bytes_per_snp);
    const size_t need_out = static_cast<size_t>(acc->n) * static_cast<size_t>(acc->n);
    if (packed_len < need_packed || out_grm_len < need_out) {
        write_err(err_buf, err_cap, "Buffer length too small in grm_accum_push");
        return -3;
    }
    @autoreleasepool {
        std::memcpy([acc->buf_packed contents], packed_ptr, need_packed);
        std::memcpy([acc->buf_luts contents], lut4_ptr, static_cast<size_t>(m_rows) * 4u * sizeof(float));

        id<MTLCommandBuffer> cb = [acc->ctx->queue commandBuffer];
        if (cb == nil) {
            write_err(err_buf, err_cap, "Metal failed to create command buffer for GRM accum");
            return -4;
        }
        const MPSDataType panel_dtype = acc->use_fp16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
        id<MTLComputePipelineState> pso_unpack =
            acc->use_fp16 ? acc->ctx->pso_unpack_panel_f16 : acc->ctx->pso_unpack_panel;

        for (uint32_t slab_start = 0u; slab_start < m_rows; slab_start += acc->slab_rows_cap) {
            const uint32_t cur_m = std::min(acc->slab_rows_cap, m_rows - slab_start);
            const bool beta_one = (acc->chunks_in_gpu > 0u) || (slab_start > 0u);
            const NSUInteger packed_off =
                static_cast<NSUInteger>(static_cast<uint64_t>(slab_start) * static_cast<uint64_t>(acc->bytes_per_snp));
            const NSUInteger luts_off =
                static_cast<NSUInteger>(static_cast<uint64_t>(slab_start) * 4u * sizeof(float));

            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                write_err(err_buf, err_cap, "Metal failed to create compute encoder for GRM accum unpack");
                return -5;
            }
            BedUnpackParams up{};
            up.M = cur_m;
            up.N = acc->n;
            up.bytes_per_snp = acc->bytes_per_snp;
            up.row_stride = acc->panel_row_stride;
            [enc setComputePipelineState:pso_unpack];
            [enc setBuffer:acc->buf_packed offset:packed_off atIndex:0];
            [enc setBuffer:acc->buf_luts offset:luts_off atIndex:1];
            [enc setBuffer:acc->buf_panel offset:0 atIndex:2];
            [enc setBytes:&up length:sizeof(up) atIndex:3];
            const NSUInteger tg_x = 64u;
            const NSUInteger tg_y = 4u;
            [enc dispatchThreadgroups:MTLSizeMake((acc->bytes_per_snp + tg_x - 1u) / tg_x,
                                                  (cur_m + tg_y - 1u) / tg_y,
                                                  1u)
                threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, 1u)];
            [enc endEncoding];

            MPSMatrixDescriptor* panel_desc =
                [MPSMatrixDescriptor matrixDescriptorWithRows:cur_m
                                                     columns:acc->n
                                                    rowBytes:acc->panel_row_bytes
                                                    dataType:panel_dtype];
            MPSMatrix* mat_panel =
                [[MPSMatrix alloc] initWithBuffer:acc->buf_panel descriptor:panel_desc];
            if (mat_panel == nil) {
                write_err(err_buf, err_cap, "Metal failed to create panel MPSMatrix for GRM accum");
                return -6;
            }

            for (uint32_t ti = 0u; ti < acc->n_tiles; ++ti) {
                const uint32_t row_start = ti * acc->tile_n;
                const uint32_t ti_n = std::min(acc->tile_n, acc->n - row_start);
                for (uint32_t tj = 0u; tj <= ti; ++tj) {
                    const uint32_t col_start = tj * acc->tile_n;
                    const uint32_t tj_n = std::min(acc->tile_n, acc->n - col_start);
                    MPSMatrixMultiplication* mm = grm_accum_get_mm(acc, ti_n, tj_n, cur_m, beta_one);
                    if (mm == nil) {
                        write_err(err_buf, err_cap, "Metal failed to create MPSMatrixMultiplication for GRM tile");
                        return -7;
                    }
                    mm.leftMatrixOrigin = MTLOriginMake(0u, row_start, 0u);
                    mm.rightMatrixOrigin = MTLOriginMake(0u, col_start, 0u);
                    mm.resultMatrixOrigin = MTLOriginMake(row_start, col_start, 0u);
                    [mm encodeToCommandBuffer:cb
                                   leftMatrix:mat_panel
                                  rightMatrix:mat_panel
                                 resultMatrix:acc->mat_grm];
                }
            }
        }

        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            std::string msg = "Metal GRM accum command buffer failed";
            if ([cb error] != nil) {
                msg += ": ";
                msg += [[[cb error] localizedDescription] UTF8String];
            }
            write_err(err_buf, err_cap, msg);
            return -8;
        }

        acc->chunks_in_gpu += 1u;
        if (acc->chunks_in_gpu >= acc->flush_every) {
            grm_accum_flush_lower_triangle(acc, out_grm_f64);
            acc->chunks_in_gpu = 0u;
        }
        return 0;
    }
}

int jx_metal_bed2bit_grm_accum_finish(
    JxMetalGrmAccum* acc,
    double* out_grm_f64,
    size_t out_grm_len,
    char* err_buf,
    size_t err_cap
) {
    if (!acc || !out_grm_f64) {
        write_err(err_buf, err_cap, "Null argument to jx_metal_bed2bit_grm_accum_finish");
        return -1;
    }
    const size_t need_out = static_cast<size_t>(acc->n) * static_cast<size_t>(acc->n);
    if (out_grm_len < need_out) {
        write_err(err_buf, err_cap, "out_grm_f64 buffer too small in grm_accum_finish");
        return -2;
    }
    if (acc->chunks_in_gpu > 0u) {
        grm_accum_flush_lower_triangle(acc, out_grm_f64);
        acc->chunks_in_gpu = 0u;
    }
    return 0;
}

// Executes Y(n, k) [+]= Z_2bit(m_rows, n)^T * T(m_rows, k) using existing Z^T + reduce
// kernels (Stage 2 & Stage 3 of run_ztz_on_buffers). Caller must hold `ctx->staging_mu`.
static int run_gemm_adj_on_buffers(
    JxMetalBed2BitCtx* ctx,
    id<MTLBuffer> buf_packed,
    id<MTLBuffer> buf_luts,
    id<MTLBuffer> buf_row_idx,
    uint32_t use_row_indices,
    uint32_t base_row_start,
    uint32_t bytes_per_snp,
    uint32_t m_rows,
    uint32_t n,
    const float* t_rm,
    uint32_t k,
    double* out_y_f64,
    uint32_t accumulate_into_out,
    char* err_buf,
    size_t err_cap
) {
    const uint32_t padded_n = bytes_per_snp * 4u;
    const uint32_t k_tile = choose_k_tile(k);
    const uint32_t k_pad = (k_tile == 1u) ? 1u : round_up_u32(k, k_tile);
    const bool exact_adj = use_metal_exact_k_adj(k);
    const uint32_t partials_k = (k_tile == 1u) ? 1u : (exact_adj ? k : k_pad);

    constexpr size_t MAX_T_BYTES = 128u * 1024u * 1024u;
    const size_t row_t_bytes = static_cast<size_t>(k_pad) * sizeof(float);
    const uint32_t max_slab_rows = static_cast<uint32_t>(
        std::max<size_t>(32u, (MAX_T_BYTES / std::max<size_t>(row_t_bytes, 4u)) & ~static_cast<size_t>(31u))
    );
    const uint32_t slab_rows_cap = std::min(m_rows, max_slab_rows);

    const size_t t_bytes = static_cast<size_t>(slab_rows_cap) * static_cast<size_t>(k_pad) * sizeof(float);
    const uint32_t max_strips = choose_n_strips(slab_rows_cap, padded_n, partials_k);
    const size_t partials_bytes = static_cast<size_t>(max_strips) * static_cast<size_t>(padded_n) * static_cast<size_t>(partials_k) * sizeof(float);
    const size_t y_bytes = static_cast<size_t>(padded_n) * static_cast<size_t>(k_pad) * sizeof(float);

    if (!ensure_shared_buffer(ctx->device, ctx->buf_t, ctx->cap_t, t_bytes, err_buf, err_cap) ||
        !ensure_shared_buffer(ctx->device, ctx->buf_partials, ctx->cap_partials, partials_bytes, err_buf, err_cap) ||
        !ensure_shared_buffer(ctx->device, ctx->buf_y, ctx->cap_y, y_bytes, err_buf, err_cap)) {
        return -4;
    }

    const size_t out_elems = static_cast<size_t>(n) * static_cast<size_t>(k);
    const bool single_slab = (m_rows <= slab_rows_cap);
    if (!single_slab && ctx->ztz_acc_buf.size() < out_elems) {
        ctx->ztz_acc_buf.resize(out_elems);
    }

    for (uint32_t slab_start = 0u; slab_start < m_rows; slab_start += slab_rows_cap) {
        const uint32_t cur_m = std::min(slab_rows_cap, m_rows - slab_start);
        const uint32_t n_strips = choose_n_strips(cur_m, padded_n, partials_k);
        const uint32_t strip_rows = (cur_m + n_strips - 1u) / n_strips;

        float* t_dst = static_cast<float*>([ctx->buf_t contents]);
        const float* t_src = t_rm + static_cast<size_t>(slab_start) * static_cast<size_t>(k);
        metal_pack_padded_f32(t_src, t_dst, cur_m, cur_m, k, k_pad);

        const uint32_t abs_row_start = base_row_start + slab_start;
        const NSUInteger packed_off = (use_row_indices == 0u)
            ? static_cast<NSUInteger>(static_cast<uint64_t>(abs_row_start) * static_cast<uint64_t>(bytes_per_snp))
            : 0u;
        const NSUInteger luts_off = static_cast<NSUInteger>(static_cast<uint64_t>(abs_row_start) * 4u * sizeof(float));
        const NSUInteger ridx_off = (use_row_indices != 0u)
            ? static_cast<NSUInteger>(static_cast<uint64_t>(abs_row_start) * sizeof(uint32_t))
            : 0u;

        BedGemmParams params{};
        params.M = cur_m;
        params.N = n;
        params.bytes_per_snp = bytes_per_snp;
        params.padded_n = padded_n;
        params.K = k;
        params.K_pad = k_pad;
        params.K_out_stride = k_pad;
        params.use_row_indices = use_row_indices;
        params.n_strips = n_strips;
        params.strip_rows = strip_rows;

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            write_err(err_buf, err_cap, "Metal failed to create command buffer for gemm_adj");
            return -5;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            write_err(err_buf, err_cap, "Metal failed to create compute encoder for gemm_adj");
            return -6;
        }

        if (k_tile == 1u) {
            [enc setComputePipelineState:ctx->pso_zt_k1];
            [enc setBuffer:buf_packed offset:packed_off atIndex:0];
            [enc setBuffer:buf_luts offset:luts_off atIndex:1];
            [enc setBuffer:ctx->buf_t offset:0 atIndex:2];
            [enc setBuffer:ctx->buf_partials offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc setBuffer:buf_row_idx offset:ridx_off atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((bytes_per_snp + 63u) / 64u, n_strips, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:ctx->pso_red_k1];
            [enc setBuffer:ctx->buf_partials offset:0 atIndex:0];
            [enc setBuffer:ctx->buf_y offset:0 atIndex:1];
            [enc setBytes:&params length:sizeof(params) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((bytes_per_snp + 63u) / 64u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else if (exact_adj) {
            encode_metal_adj_exact_k(
                ctx, enc, buf_packed, packed_off, buf_luts, luts_off,
                ctx->buf_t, ctx->buf_partials, buf_row_idx, ridx_off, params
            );
            encode_metal_red_exact_k(ctx, enc, ctx->buf_partials, ctx->buf_y, params);
        } else {
            id<MTLComputePipelineState> pso_zt =
                (k_tile == 8u) ? ctx->pso_zt_sg8
                : (k_tile == 16u) ? ctx->pso_zt_sg16
                : ctx->pso_zt_sg32;

            [enc setComputePipelineState:pso_zt];
            [enc setBuffer:buf_packed offset:packed_off atIndex:0];
            [enc setBuffer:buf_luts offset:luts_off atIndex:1];
            [enc setBuffer:ctx->buf_t offset:0 atIndex:2];
            [enc setBuffer:ctx->buf_partials offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc setBuffer:buf_row_idx offset:ridx_off atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((bytes_per_snp + 7u) / 8u, n_strips, k_pad / k_tile)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:ctx->pso_red_rm];
            [enc setBuffer:ctx->buf_partials offset:0 atIndex:0];
            [enc setBuffer:ctx->buf_y offset:0 atIndex:1];
            [enc setBytes:&params length:sizeof(params) atIndex:2];
            const NSUInteger tg_x = std::min<NSUInteger>(k_pad, 32u);
            const NSUInteger tg_y = 8u;
            [enc dispatchThreadgroups:MTLSizeMake((k_pad + tg_x - 1u) / tg_x, (padded_n + tg_y - 1u) / tg_y, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            std::string msg = "Metal gemm_adj command buffer failed";
            if ([cb error] != nil) {
                msg += ": ";
                msg += [[[cb error] localizedDescription] UTF8String];
            }
            write_err(err_buf, err_cap, msg);
            return -7;
        }

        const float* y_src = static_cast<const float*>([ctx->buf_y contents]);
        if (single_slab) {
            metal_readback_y_f32_to_f64(
                y_src, out_y_f64, n, k, k_pad, accumulate_into_out != 0u
            );
        } else {
            metal_readback_y_f32_to_f64(
                y_src, ctx->ztz_acc_buf.data(), n, k, k_pad, slab_start != 0u
            );
        }
    }

    if (!single_slab) {
        if (accumulate_into_out == 0u) {
            std::memcpy(out_y_f64, ctx->ztz_acc_buf.data(), out_elems * sizeof(double));
        } else {
            const double* acc_ptr = ctx->ztz_acc_buf.data();
            for (size_t i = 0; i < out_elems; ++i) {
                out_y_f64[i] += acc_ptr[i];
            }
        }
    }
    return 0;
}

int jx_metal_bed2bit_gemm_adj_resident_slice(
    JxMetalBed2BitCtx* ctx,
    const JxMetalPackedMatrix* mat,
    uint32_t row_start,
    uint32_t row_count,
    const float* t_rm,
    size_t t_len,
    uint32_t k,
    double* out_y_f64,
    size_t out_y_len,
    uint32_t accumulate_into_out,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !mat || !t_rm || !out_y_f64) {
        write_err(err_buf, err_cap, "Null argument to jx_metal_bed2bit_gemm_adj_resident_slice");
        return -1;
    }
    if (row_count == 0u || k == 0u) {
        return 0;
    }
    if (static_cast<uint64_t>(row_start) + static_cast<uint64_t>(row_count) > static_cast<uint64_t>(mat->m_rows)) {
        write_err(err_buf, err_cap, "row range out of bounds in gemm_adj_resident_slice");
        return -2;
    }
    const size_t need_t = static_cast<size_t>(row_count) * static_cast<size_t>(k);
    const size_t need_y = static_cast<size_t>(mat->n) * static_cast<size_t>(k);
    if (t_len < need_t || out_y_len < need_y) {
        write_err(err_buf, err_cap, "Buffer too small in gemm_adj_resident_slice");
        return -3;
    }
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(ctx->staging_mu);
        return run_gemm_adj_on_buffers(
            ctx,
            mat->buf_packed,
            mat->buf_luts,
            mat->buf_row_idx,
            mat->use_row_indices,
            row_start,
            mat->bytes_per_snp,
            row_count,
            mat->n,
            t_rm,
            k,
            out_y_f64,
            accumulate_into_out,
            err_buf,
            err_cap
        );
    }
}

int jx_metal_bed2bit_gemm_adj_chunk(
    JxMetalBed2BitCtx* ctx,
    const uint8_t* packed_ptr,
    size_t packed_len,
    uint32_t bytes_per_snp,
    const uint32_t* row_indices_u32,
    const float* lut4_ptr,
    uint32_t m_rows,
    uint32_t n,
    const float* t_rm,
    size_t t_len,
    uint32_t k,
    double* out_y_f64,
    size_t out_y_len,
    uint32_t accumulate_into_out,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !packed_ptr || !lut4_ptr || !t_rm || !out_y_f64) {
        write_err(err_buf, err_cap, "Null argument to jx_metal_bed2bit_gemm_adj_chunk");
        return -1;
    }
    if (m_rows == 0u || n == 0u || k == 0u || bytes_per_snp == 0u) {
        return 0;
    }
    const uint32_t expected_bps = (n + 3u) / 4u;
    if (bytes_per_snp != expected_bps) {
        write_err(err_buf, err_cap, "bytes_per_snp mismatch in gemm_adj_chunk");
        return -3;
    }
    if (!row_indices_u32) {
        const uint64_t need_packed_u64 =
            static_cast<uint64_t>(m_rows) * static_cast<uint64_t>(bytes_per_snp);
        if (static_cast<uint64_t>(packed_len) < need_packed_u64) {
            write_err(err_buf, err_cap, "packed_len too small in gemm_adj_chunk");
            return -2;
        }
    } else {
        const size_t total_rows = packed_len / static_cast<size_t>(bytes_per_snp);
        for (uint32_t i = 0u; i < m_rows; ++i) {
            if (static_cast<size_t>(row_indices_u32[i]) >= total_rows) {
                write_err(err_buf, err_cap, "row_indices_u32 out of bounds in gemm_adj_chunk");
                return -2;
            }
        }
    }
    const size_t need_t = static_cast<size_t>(m_rows) * static_cast<size_t>(k);
    const size_t need_y = static_cast<size_t>(n) * static_cast<size_t>(k);
    if (t_len < need_t || out_y_len < need_y) {
        write_err(err_buf, err_cap, "Buffer too small in gemm_adj_chunk");
        return -2;
    }
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(ctx->staging_mu);
        const size_t luts_bytes = static_cast<size_t>(m_rows) * 4u * sizeof(float);
        const size_t ridx_bytes = row_indices_u32
            ? static_cast<size_t>(m_rows) * sizeof(uint32_t)
            : sizeof(uint32_t);
        if (!ensure_shared_buffer(ctx->device, ctx->buf_packed, ctx->cap_packed, packed_len, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_luts, ctx->cap_luts, luts_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_row_idx, ctx->cap_row_idx, ridx_bytes, err_buf, err_cap)) {
            return -4;
        }
        std::memcpy([ctx->buf_packed contents], packed_ptr, packed_len);
        std::memcpy([ctx->buf_luts contents], lut4_ptr, luts_bytes);
        if (row_indices_u32) {
            std::memcpy([ctx->buf_row_idx contents], row_indices_u32, ridx_bytes);
        }
        return run_gemm_adj_on_buffers(
            ctx,
            ctx->buf_packed,
            ctx->buf_luts,
            ctx->buf_row_idx,
            row_indices_u32 ? 1u : 0u,
            0u,
            bytes_per_snp,
            m_rows,
            n,
            t_rm,
            k,
            out_y_f64,
            accumulate_into_out,
            err_buf,
            err_cap
        );
    }
}

struct BedUnpackSliceParams {
    uint32_t M;
    uint32_t cur_N;
    uint32_t bytes_per_snp;
    uint32_t byte_offset;
    uint32_t cur_bytes;
    uint32_t row_stride;
};

struct LdNormParams {
    uint32_t M;
    uint32_t row_stride;
};

// Computes symmetric LD r^2 matrix from G(m_rows, m_rows) = X_2bit(m_rows, n) * X_2bit(m_rows, n)^T
// in f32 row-major layout (`out_gram_f32[i * m_rows + j]`), slabbing along the sample dimension
// so the unpacked panel stays <= 128 MiB and normalizing G -> r^2 in-VRAM.
// Returns 1 on success (already normalized symmetric r^2), < 0 on error.
int jx_metal_bed2bit_ld_syrk_f32(
    JxMetalBed2BitCtx* ctx,
    const uint8_t* packed_ptr,
    size_t packed_len,
    uint32_t bytes_per_snp,
    const float* lut4_ptr,
    uint32_t m_rows,
    uint32_t n,
    float* out_gram_f32,
    size_t out_gram_len,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !packed_ptr || !lut4_ptr || !out_gram_f32) {
        write_err(err_buf, err_cap, "Null argument to jx_metal_bed2bit_ld_syrk_f32");
        return -1;
    }
    if (m_rows == 0u || n == 0u || bytes_per_snp == 0u) {
        return 0;
    }
    const uint32_t expected_bps = (n / 4u) + ((n & 3u) != 0u);
    if (bytes_per_snp != expected_bps) {
        write_err(err_buf, err_cap, "bytes_per_snp mismatch in jx_metal_bed2bit_ld_syrk_f32");
        return -2;
    }
    const size_t need_packed = static_cast<size_t>(m_rows) * static_cast<size_t>(bytes_per_snp);
    const size_t need_out = static_cast<size_t>(m_rows) * static_cast<size_t>(m_rows);
    if (packed_len < need_packed || out_gram_len < need_out) {
        write_err(err_buf, err_cap, "Buffer length too small in jx_metal_bed2bit_ld_syrk_f32");
        return -2;
    }
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(ctx->staging_mu);

        NSUInteger gram_row_bytes = 0u;
        size_t gram_bytes = 0u;
        if (!grm_f32_fits_mps_budget(ctx, m_rows, &gram_row_bytes, &gram_bytes)) {
            write_err(err_buf, err_cap, "LD Gram f32 matrix exceeds Metal working-set budget");
            return -4;
        }
        const size_t gram_row_stride = static_cast<size_t>(gram_row_bytes / sizeof(float));

        // Slab along the sample dimension (in bytes = 4 samples) to cap panel <= 128 MiB.
        constexpr size_t MAX_PANEL_BYTES = 128u * 1024u * 1024u;
        const size_t max_cols = std::max<size_t>(
            64u,
            (MAX_PANEL_BYTES / std::max<size_t>(static_cast<size_t>(m_rows) * sizeof(float), 4u)) & ~static_cast<size_t>(3u)
        );
        const uint32_t slab_bytes_cap = static_cast<uint32_t>(
            std::min<size_t>(bytes_per_snp, std::max<size_t>(1u, max_cols / 4u))
        );
        const uint32_t max_cur_n = std::min(n, slab_bytes_cap * 4u);
        const NSUInteger max_panel_row_bytes =
            [MPSMatrixDescriptor rowBytesForColumns:max_cur_n dataType:MPSDataTypeFloat32];
        if (max_panel_row_bytes == 0u || (max_panel_row_bytes % sizeof(float)) != 0u) {
            write_err(err_buf, err_cap, "Invalid MPS panel rowBytes alignment for LD SYRK");
            return -3;
        }
        const size_t luts_bytes = static_cast<size_t>(m_rows) * 4u * sizeof(float);
        const size_t panel_bytes = static_cast<size_t>(m_rows) * static_cast<size_t>(max_panel_row_bytes);
        const uint64_t budget_live = metal_live_budget_bytes_locked(ctx);
        if (budget_live > 0u) {
            const uint64_t total_need = static_cast<uint64_t>(need_packed)
                + static_cast<uint64_t>(luts_bytes)
                + static_cast<uint64_t>(panel_bytes)
                + static_cast<uint64_t>(gram_bytes);
            if (total_need > budget_live) {
                write_err(err_buf, err_cap, "LD SYRK working buffers exceed Metal 95% available memory ceiling");
                return -4;
            }
        }
        if (!ensure_shared_buffer(ctx->device, ctx->buf_packed, ctx->cap_packed, need_packed, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_luts, ctx->cap_luts, luts_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_grm_panel, ctx->cap_grm_panel, panel_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_grm_out, ctx->cap_grm_out, gram_bytes, err_buf, err_cap)) {
            return -5;
        }

        std::memcpy([ctx->buf_packed contents], packed_ptr, need_packed);
        std::memcpy([ctx->buf_luts contents], lut4_ptr, luts_bytes);

        MPSMatrixDescriptor* gram_desc =
            [MPSMatrixDescriptor matrixDescriptorWithRows:m_rows
                                                 columns:m_rows
                                                rowBytes:gram_row_bytes
                                                dataType:MPSDataTypeFloat32];
        MPSMatrix* mat_gram = [[MPSMatrix alloc] initWithBuffer:ctx->buf_grm_out descriptor:gram_desc];
        if (mat_gram == nil) {
            write_err(err_buf, err_cap, "Metal failed to create MPSMatrix for LD Gram output");
            return -6;
        }

        uint32_t tile_m = m_rows;
        uint32_t n_tiles = 1u;
        if (m_rows >= 512u) {
            const uint32_t target_tiles = 4u;
            tile_m = round_up_u32((m_rows + target_tiles - 1u) / target_tiles, 16u);
            n_tiles = (m_rows + tile_m - 1u) / tile_m;
        }

        // Cache MPSMatrixMultiplication kernels across full-size accumulation slabs (beta = 1.0).
        const size_t n_tile_pairs = static_cast<size_t>(n_tiles) * static_cast<size_t>(n_tiles + 1u) / 2u;
        std::vector<MPSMatrixMultiplication*> cached_mm_acc(n_tile_pairs, nil);
        MPSMatrix* cached_full_panel = nil;

        auto commit_and_wait = [&](id<MTLCommandBuffer> cmd, const char* label) -> bool {
            [cmd commit];
            [cmd waitUntilCompleted];
            if ([cmd status] != MTLCommandBufferStatusCompleted) {
                std::string msg = label;
                if ([cmd error] != nil) {
                    msg += ": ";
                    msg += [[[cmd error] localizedDescription] UTF8String];
                }
                write_err(err_buf, err_cap, msg);
                return false;
            }
            return true;
        };

        constexpr uint32_t MAX_SLABS_PER_CB = 8u;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            write_err(err_buf, err_cap, "Metal failed to create command buffer for LD SYRK");
            return -7;
        }
        uint32_t slabs_in_cb = 0u;

        for (uint32_t byte_off = 0u; byte_off < bytes_per_snp; byte_off += slab_bytes_cap) {
            const uint32_t cur_bytes = std::min(slab_bytes_cap, bytes_per_snp - byte_off);
            const uint32_t s_start = byte_off * 4u;
            const uint32_t cur_n = std::min(cur_bytes * 4u, n - s_start);
            const bool is_full_slab = (cur_n == max_cur_n);
            const NSUInteger cur_panel_row_bytes = is_full_slab
                ? max_panel_row_bytes
                : [MPSMatrixDescriptor rowBytesForColumns:cur_n dataType:MPSDataTypeFloat32];
            if (cur_panel_row_bytes == 0u || (cur_panel_row_bytes % sizeof(float)) != 0u) {
                write_err(err_buf, err_cap, "Invalid MPS slab panel rowBytes alignment for LD SYRK");
                return -3;
            }
            const uint32_t cur_panel_row_stride = static_cast<uint32_t>(cur_panel_row_bytes / sizeof(float));

            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                write_err(err_buf, err_cap, "Metal failed to create compute encoder for LD unpack");
                return -8;
            }
            BedUnpackSliceParams up{};
            up.M = m_rows;
            up.cur_N = cur_n;
            up.bytes_per_snp = bytes_per_snp;
            up.byte_offset = byte_off;
            up.cur_bytes = cur_bytes;
            up.row_stride = cur_panel_row_stride;
            [enc setComputePipelineState:ctx->pso_unpack_panel_slice];
            [enc setBuffer:ctx->buf_packed offset:0 atIndex:0];
            [enc setBuffer:ctx->buf_luts offset:0 atIndex:1];
            [enc setBuffer:ctx->buf_grm_panel offset:0 atIndex:2];
            [enc setBytes:&up length:sizeof(up) atIndex:3];
            const NSUInteger tg_x = 64u;
            const NSUInteger tg_y = 4u;
            [enc dispatchThreadgroups:MTLSizeMake((cur_bytes + tg_x - 1u) / tg_x,
                                                  (m_rows + tg_y - 1u) / tg_y,
                                                  1u)
                threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, 1u)];
            [enc endEncoding];

            MPSMatrix* mat_panel = nil;
            if (is_full_slab) {
                if (cached_full_panel == nil) {
                    MPSMatrixDescriptor* panel_desc =
                        [MPSMatrixDescriptor matrixDescriptorWithRows:m_rows
                                                             columns:cur_n
                                                            rowBytes:cur_panel_row_bytes
                                                            dataType:MPSDataTypeFloat32];
                    cached_full_panel = [[MPSMatrix alloc] initWithBuffer:ctx->buf_grm_panel descriptor:panel_desc];
                }
                mat_panel = cached_full_panel;
            } else {
                MPSMatrixDescriptor* panel_desc =
                    [MPSMatrixDescriptor matrixDescriptorWithRows:m_rows
                                                         columns:cur_n
                                                        rowBytes:cur_panel_row_bytes
                                                        dataType:MPSDataTypeFloat32];
                mat_panel = [[MPSMatrix alloc] initWithBuffer:ctx->buf_grm_panel descriptor:panel_desc];
            }
            if (mat_panel == nil) {
                write_err(err_buf, err_cap, "Metal failed to create panel MPSMatrix for LD SYRK");
                return -9;
            }

            const double beta_val = (byte_off == 0u) ? 0.0 : 1.0;
            size_t pair_idx = 0u;
            for (uint32_t ti = 0u; ti < n_tiles; ++ti) {
                const uint32_t row_start = ti * tile_m;
                const uint32_t ti_m = std::min(tile_m, m_rows - row_start);
                for (uint32_t tj = 0u; tj <= ti; ++tj, ++pair_idx) {
                    const uint32_t col_start = tj * tile_m;
                    const uint32_t tj_m = std::min(tile_m, m_rows - col_start);
                    MPSMatrixMultiplication* mm = nil;
                    if (is_full_slab && beta_val == 1.0) {
                        if (cached_mm_acc[pair_idx] == nil) {
                            cached_mm_acc[pair_idx] = [[MPSMatrixMultiplication alloc]
                                initWithDevice:ctx->device
                                 transposeLeft:NO
                                transposeRight:YES
                                    resultRows:ti_m
                                 resultColumns:tj_m
                               interiorColumns:cur_n
                                         alpha:1.0
                                          beta:1.0];
                        }
                        mm = cached_mm_acc[pair_idx];
                    } else {
                        mm = [[MPSMatrixMultiplication alloc]
                            initWithDevice:ctx->device
                             transposeLeft:NO
                            transposeRight:YES
                                resultRows:ti_m
                             resultColumns:tj_m
                           interiorColumns:cur_n
                                     alpha:1.0
                                      beta:beta_val];
                    }
                    if (mm == nil) {
                        write_err(err_buf, err_cap, "Metal failed to create MPSMatrixMultiplication for LD SYRK");
                        return -9;
                    }
                    mm.leftMatrixOrigin = MTLOriginMake(row_start, 0u, 0u);
                    mm.rightMatrixOrigin = MTLOriginMake(col_start, 0u, 0u);
                    mm.resultMatrixOrigin = MTLOriginMake(row_start, col_start, 0u);
                    [mm encodeToCommandBuffer:cb
                                   leftMatrix:mat_panel
                                  rightMatrix:mat_panel
                                 resultMatrix:mat_gram];
                }
            }

            slabs_in_cb += 1u;
            const bool has_more = (byte_off + slab_bytes_cap < bytes_per_snp);
            if (has_more && slabs_in_cb >= MAX_SLABS_PER_CB) {
                if (!commit_and_wait(cb, "Metal LD SYRK slab batch failed")) {
                    return -10;
                }
                cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    write_err(err_buf, err_cap, "Metal failed to create command buffer for LD SYRK");
                    return -7;
                }
                slabs_in_cb = 0u;
            }
        }

        // Normalize lower-triangle Gram -> symmetric r^2 in-place on GPU.
        // Reuse buf_luts (4 * m_rows floats >= (m_rows + 1) floats) for std_buf + bad_flag.
        if (!commit_and_wait(cb, "Metal LD SYRK MPS command buffer failed")) {
            return -10;
        }
        const size_t flag_offset = static_cast<size_t>(m_rows) * sizeof(float);
        auto* bad_flag_ptr = reinterpret_cast<uint32_t*>(
            static_cast<uint8_t*>([ctx->buf_luts contents]) + flag_offset
        );
        *bad_flag_ptr = 0u;

        id<MTLCommandBuffer> cb_norm = [ctx->queue commandBuffer];
        if (cb_norm == nil) {
            write_err(err_buf, err_cap, "Metal failed to create command buffer for LD norm");
            return -7;
        }
        id<MTLComputeCommandEncoder> enc_norm = [cb_norm computeCommandEncoder];
        if (enc_norm == nil) {
            write_err(err_buf, err_cap, "Metal failed to create compute encoder for LD norm");
            return -8;
        }
        LdNormParams np{};
        np.M = m_rows;
        np.row_stride = static_cast<uint32_t>(gram_row_stride);
        [enc_norm setComputePipelineState:ctx->pso_ld_diag_std];
        [enc_norm setBuffer:ctx->buf_grm_out offset:0 atIndex:0];
        [enc_norm setBuffer:ctx->buf_luts offset:0 atIndex:1];
        [enc_norm setBuffer:ctx->buf_luts offset:flag_offset atIndex:2];
        [enc_norm setBytes:&np length:sizeof(np) atIndex:3];
        [enc_norm dispatchThreadgroups:MTLSizeMake((m_rows + 255u) / 256u, 1u, 1u)
                 threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc_norm setComputePipelineState:ctx->pso_ld_to_r2_sym];
        [enc_norm setBuffer:ctx->buf_grm_out offset:0 atIndex:0];
        [enc_norm setBuffer:ctx->buf_luts offset:0 atIndex:1];
        [enc_norm setBytes:&np length:sizeof(np) atIndex:2];
        [enc_norm dispatchThreadgroups:MTLSizeMake((m_rows + 15u) / 16u, (m_rows + 15u) / 16u, 1u)
                 threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
        [enc_norm endEncoding];

        if (!commit_and_wait(cb_norm, "Metal LD norm command buffer failed")) {
            return -10;
        }
        if (*bad_flag_ptr != 0u) {
            write_err(err_buf, err_cap, "Non-finite LD Gram diagonal from Metal backend");
            return -11;
        }

        const float* gram_src = static_cast<const float*>([ctx->buf_grm_out contents]);
        if (gram_row_stride == static_cast<size_t>(m_rows)) {
            std::memcpy(out_gram_f32, gram_src, need_out * sizeof(float));
        } else {
            const size_t row_bytes_out = static_cast<size_t>(m_rows) * sizeof(float);
            for (uint32_t i = 0u; i < m_rows; ++i) {
                const float* src_row = gram_src + static_cast<size_t>(i) * gram_row_stride;
                float* dst_row = out_gram_f32 + static_cast<size_t>(i) * static_cast<size_t>(m_rows);
                std::memcpy(dst_row, src_row, row_bytes_out);
            }
        }
        return 1;
    }
}

struct GarfieldBuildLut4Params {
    uint32_t n;
    float inv_scale;
};

struct GarfieldMax6BitsetParams {
    uint64_t tail_mask;
    uint32_t m_a;
    uint32_t m_b;
    uint32_t n;
    uint32_t row_words;
    uint32_t needed_words;
    uint32_t min_cell;
    uint32_t include_xor;
    uint32_t same_ab;
    uint32_t has_groups;
    uint32_t filter_mode;
    uint32_t max_out;
    float total_y;
    float scale;
    float inv_scale;
    float min_score;
    uint32_t _pad0;
};

static inline size_t align_up_16(size_t v) {
    return (v + 15u) & ~size_t(15u);
}

static int metal_max6_pair_tile_impl(
    JxMetalBed2BitCtx* ctx,
    const uint64_t* bits_a,
    const uint32_t* n1_a,
    const float* y1_a,
    const uint32_t* groups_a,
    uint32_t m_a,
    const uint64_t* bits_b,
    const uint32_t* n1_b,
    const float* y1_b,
    const uint32_t* groups_b,
    uint32_t m_b,
    uint32_t row_words,
    const float* y_f32,
    uint32_t n,
    float total_y,
    uint32_t min_cell,
    uint32_t include_xor,
    uint32_t same_ab,
    bool filter_mode,
    float min_score,
    uint32_t* out_pairs_ij,
    float* out_scores_f32,
    size_t out_scores_len,
    uint64_t* out_meta,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!ctx || !bits_a || !n1_a || !y1_a || !y_f32 || !out_scores_f32 ||
            m_a == 0u || m_b == 0u || n == 0u || row_words == 0u) {
            write_err(err_buf, err_cap, "invalid arguments to jx_metal_bed2bit_max6_pair_tile_f32");
            return -1;
        }
        if (filter_mode && (!out_pairs_ij || !out_meta || out_scores_len == 0u ||
                            !std::isfinite(min_score) || min_score < 0.0f)) {
            write_err(err_buf, err_cap, "invalid filter arguments to max6_pair_tile_filter_f32");
            return -1;
        }
        if (same_ab != 0u) {
            if (m_a != m_b) {
                write_err(err_buf, err_cap, "same_ab requires m_a == m_b");
                return -1;
            }
            bits_b = bits_a;
            n1_b = n1_a;
            y1_b = y1_a;
            groups_b = groups_a;
        } else if (!bits_b || !n1_b || !y1_b) {
            write_err(err_buf, err_cap, "null B arguments to max6_pair_tile_f32");
            return -1;
        }
        const uint32_t needed_words = (n + 63u) / 64u;
        if (row_words < needed_words) {
            write_err(err_buf, err_cap, "row_words too small in max6_pair_tile_f32");
            return -2;
        }
        const size_t need_out = static_cast<size_t>(m_a) * static_cast<size_t>(m_b);
        if (!filter_mode && out_scores_len < need_out) {
            write_err(err_buf, err_cap, "out_scores_f32 too small in max6_pair_tile_f32");
            return -3;
        }
        if (!std::isfinite(total_y)) {
            write_err(err_buf, err_cap, "non-finite total_y in max6_pair_tile_f32");
            return -2;
        }
        float y_max = 0.0f;
        for (uint32_t s = 0u; s < n; ++s) {
            const float v = std::fabs(y_f32[s]);
            if (!std::isfinite(v)) {
                write_err(err_buf, err_cap, "non-finite y_f32 in max6_pair_tile_f32");
                return -2;
            }
            if (v > y_max) y_max = v;
        }
        for (uint32_t r = 0u; r < m_a; ++r) {
            if (!std::isfinite(y1_a[r])) {
                write_err(err_buf, err_cap, "non-finite y1_a in max6_pair_tile_f32");
                return -2;
            }
        }
        if (same_ab == 0u) {
            for (uint32_t r = 0u; r < m_b; ++r) {
                if (!std::isfinite(y1_b[r])) {
                    write_err(err_buf, err_cap, "non-finite y1_b in max6_pair_tile_f32");
                    return -2;
                }
            }
        }
        const float scale = (y_max > 0.0f) ? y_max : 1.0f;
        const float inv_scale = 1.0f / scale;
        if (!std::isfinite(inv_scale)) {
            write_err(err_buf, err_cap, "residual scale underflow in max6_pair_tile_f32");
            return -2;
        }
        const bool has_groups = (groups_a != nullptr && groups_b != nullptr);

        const size_t bits_a_bytes = static_cast<size_t>(m_a) * static_cast<size_t>(row_words) * sizeof(uint64_t);
        const size_t bits_b_off = align_up_16(bits_a_bytes);
        const size_t bits_b_bytes = (same_ab != 0u)
            ? 0u
            : (static_cast<size_t>(m_b) * static_cast<size_t>(row_words) * sizeof(uint64_t));
        const size_t packed_total = bits_b_off + bits_b_bytes;

        const size_t off_y = 0u;
        const size_t off_n1_a = align_up_16(off_y + static_cast<size_t>(n) * sizeof(float));
        const size_t off_y1_a = align_up_16(off_n1_a + static_cast<size_t>(m_a) * sizeof(uint32_t));
        const size_t off_n1_b = align_up_16(off_y1_a + static_cast<size_t>(m_a) * sizeof(float));
        const size_t off_y1_b = align_up_16(off_n1_b + static_cast<size_t>(m_b) * sizeof(uint32_t));
        const size_t off_grp_a = align_up_16(off_y1_b + static_cast<size_t>(m_b) * sizeof(float));
        const size_t off_grp_b = has_groups
            ? align_up_16(off_grp_a + static_cast<size_t>(m_a) * sizeof(uint32_t))
            : off_grp_a;
        const size_t meta_total = has_groups
            ? (off_grp_b + static_cast<size_t>(m_b) * sizeof(uint32_t))
            : (off_grp_a + 16u);

        const uint32_t n_nibbles = needed_words * 16u;
        const size_t lut4_bytes = static_cast<size_t>(needed_words) * 256u * sizeof(int32_t);
        const uint32_t max_out_u32 = filter_mode
            ? static_cast<uint32_t>(std::min<size_t>(out_scores_len, UINT32_MAX))
            : 0u;
        const size_t off_out_scores = filter_mode ? 16u : 0u;
        const size_t off_out_pairs = filter_mode
            ? align_up_16(off_out_scores + static_cast<size_t>(max_out_u32) * sizeof(float))
            : 0u;
        const size_t out_bytes = filter_mode
            ? (off_out_pairs + static_cast<size_t>(max_out_u32) * 2u * sizeof(uint32_t))
            : (need_out * sizeof(float));

        const uint64_t total_need = static_cast<uint64_t>(packed_total)
            + static_cast<uint64_t>(meta_total)
            + static_cast<uint64_t>(lut4_bytes)
            + static_cast<uint64_t>(out_bytes);
        const uint64_t live_budget = metal_live_budget_bytes(ctx);
        const uint64_t budget_use = (live_budget > 0u)
            ? live_budget
            : (512ull * 1024ull * 1024ull);
        if (total_need > budget_use) {
            write_err(err_buf, err_cap, "max6_pair_tile_f32 exceeds 95% available Metal memory budget");
            return -4;
        }

        std::lock_guard<std::mutex> lock(ctx->staging_mu);
        if (!ensure_shared_buffer(ctx->device, ctx->buf_packed, ctx->cap_packed, packed_total, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_luts, ctx->cap_luts, meta_total, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_grm_panel, ctx->cap_grm_panel, lut4_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_out, ctx->cap_out, out_bytes, err_buf, err_cap)) {
            return -4;
        }

        uint8_t* p_bits = static_cast<uint8_t*>([ctx->buf_packed contents]);
        std::memcpy(p_bits, bits_a, bits_a_bytes);
        if (same_ab == 0u) {
            std::memcpy(p_bits + bits_b_off, bits_b, bits_b_bytes);
        }
        uint8_t* p_meta = static_cast<uint8_t*>([ctx->buf_luts contents]);
        std::memcpy(p_meta + off_y, y_f32, static_cast<size_t>(n) * sizeof(float));
        std::memcpy(p_meta + off_n1_a, n1_a, static_cast<size_t>(m_a) * sizeof(uint32_t));
        std::memcpy(p_meta + off_y1_a, y1_a, static_cast<size_t>(m_a) * sizeof(float));
        std::memcpy(p_meta + off_n1_b, n1_b, static_cast<size_t>(m_b) * sizeof(uint32_t));
        std::memcpy(p_meta + off_y1_b, y1_b, static_cast<size_t>(m_b) * sizeof(float));
        if (has_groups) {
            std::memcpy(p_meta + off_grp_a, groups_a, static_cast<size_t>(m_a) * sizeof(uint32_t));
            std::memcpy(p_meta + off_grp_b, groups_b, static_cast<size_t>(m_b) * sizeof(uint32_t));
        }
        uint8_t* p_out = static_cast<uint8_t*>([ctx->buf_out contents]);
        if (filter_mode) {
            std::memset(p_out, 0, 16u);
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            write_err(err_buf, err_cap, "Metal failed to create command buffer for max6_pair_tile");
            return -5;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            write_err(err_buf, err_cap, "Metal failed to create compute encoder for max6_pair_tile");
            return -6;
        }

        GarfieldBuildLut4Params lp{n, inv_scale};
        [enc setComputePipelineState:ctx->pso_garfield_lut4];
        [enc setBuffer:ctx->buf_luts offset:off_y atIndex:0];
        [enc setBuffer:ctx->buf_grm_panel offset:0 atIndex:1];
        [enc setBytes:&lp length:sizeof(lp) atIndex:2];
        constexpr NSUInteger ltg = 64u;
        [enc dispatchThreadgroups:MTLSizeMake((n_nibbles + ltg - 1u) / ltg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(ltg, 1u, 1u)];

        const uint64_t tmask = ((n & 63u) == 0u) ? ~0ull : ((1ull << (n & 63u)) - 1ull);
        GarfieldMax6BitsetParams bp{
            tmask, m_a, m_b, n, row_words, needed_words, min_cell, include_xor,
            same_ab, has_groups ? 1u : 0u, filter_mode ? 1u : 0u, max_out_u32,
            total_y, scale, inv_scale, min_score, 0u
        };
        [enc setComputePipelineState:ctx->pso_garfield_max6_bitset];
        [enc setBuffer:ctx->buf_packed offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_packed offset:(same_ab != 0u ? 0u : bits_b_off) atIndex:1];
        [enc setBuffer:ctx->buf_grm_panel offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_luts offset:off_n1_a atIndex:3];
        [enc setBuffer:ctx->buf_luts offset:off_y1_a atIndex:4];
        [enc setBuffer:ctx->buf_luts offset:off_n1_b atIndex:5];
        [enc setBuffer:ctx->buf_luts offset:off_y1_b atIndex:6];
        [enc setBuffer:ctx->buf_luts offset:off_grp_a atIndex:7];
        [enc setBuffer:ctx->buf_luts offset:off_grp_b atIndex:8];
        [enc setBuffer:ctx->buf_out offset:off_out_scores atIndex:9];
        [enc setBuffer:ctx->buf_out offset:off_out_pairs atIndex:10];
        [enc setBuffer:ctx->buf_out offset:0 atIndex:11];
        [enc setBytes:&bp length:sizeof(bp) atIndex:12];
        constexpr NSUInteger stg = 16u;
        [enc dispatchThreadgroups:MTLSizeMake((m_b + stg - 1u) / stg, (m_a + stg - 1u) / stg, 1u)
            threadsPerThreadgroup:MTLSizeMake(stg, stg, 1u)];
        [enc endEncoding];

        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            NSError* err = [cb error];
            std::string msg = "Metal max6_pair_tile command buffer failed";
            if (err != nil) {
                msg += ": ";
                msg += [[err localizedDescription] UTF8String];
            }
            write_err(err_buf, err_cap, msg);
            return -7;
        }
        if (filter_mode) {
            const uint32_t* meta_u32 = reinterpret_cast<const uint32_t*>(p_out);
            out_meta[0] = static_cast<uint64_t>(meta_u32[0]);
            out_meta[1] = static_cast<uint64_t>(meta_u32[1]);
            out_meta[2] = static_cast<uint64_t>(meta_u32[2]);
            const uint32_t to_copy = std::min(meta_u32[1], max_out_u32);
            if (to_copy > 0u) {
                std::memcpy(out_scores_f32, p_out + off_out_scores, static_cast<size_t>(to_copy) * sizeof(float));
                std::memcpy(out_pairs_ij, p_out + off_out_pairs, static_cast<size_t>(to_copy) * 2u * sizeof(uint32_t));
            }
        } else {
            std::memcpy(out_scores_f32, p_out, out_bytes);
        }
        return 0;
    }
}

int jx_metal_bed2bit_max6_pair_tile_f32(
    JxMetalBed2BitCtx* ctx,
    const uint64_t* bits_a,
    const uint32_t* n1_a,
    const float* y1_a,
    const uint32_t* groups_a,
    uint32_t m_a,
    const uint64_t* bits_b,
    const uint32_t* n1_b,
    const float* y1_b,
    const uint32_t* groups_b,
    uint32_t m_b,
    uint32_t row_words,
    const float* y_f32,
    uint32_t n,
    float total_y,
    uint32_t min_cell,
    uint32_t include_xor,
    uint32_t same_ab,
    float* out_scores_f32,
    size_t out_scores_len,
    char* err_buf,
    size_t err_cap
) {
    return metal_max6_pair_tile_impl(
        ctx, bits_a, n1_a, y1_a, groups_a, m_a, bits_b, n1_b, y1_b, groups_b, m_b,
        row_words, y_f32, n, total_y, min_cell, include_xor, same_ab,
        false, 0.0f, nullptr, out_scores_f32, out_scores_len, nullptr, err_buf, err_cap
    );
}

int jx_metal_bed2bit_max6_pair_tile_filter_f32(
    JxMetalBed2BitCtx* ctx,
    const uint64_t* bits_a,
    const uint32_t* n1_a,
    const float* y1_a,
    const uint32_t* groups_a,
    uint32_t m_a,
    const uint64_t* bits_b,
    const uint32_t* n1_b,
    const float* y1_b,
    const uint32_t* groups_b,
    uint32_t m_b,
    uint32_t row_words,
    const float* y_f32,
    uint32_t n,
    float total_y,
    uint32_t min_cell,
    uint32_t include_xor,
    uint32_t same_ab,
    float min_score,
    uint32_t* out_pairs_ij,
    float* out_scores_f32,
    size_t max_out,
    uint64_t* out_meta,
    char* err_buf,
    size_t err_cap
) {
    return metal_max6_pair_tile_impl(
        ctx, bits_a, n1_a, y1_a, groups_a, m_a, bits_b, n1_b, y1_b, groups_b, m_b,
        row_words, y_f32, n, total_y, min_cell, include_xor, same_ab,
        true, min_score, out_pairs_ij, out_scores_f32, max_out, out_meta, err_buf, err_cap
    );
}

int jx_metal_bed2bit_max6_pair_blocks_f32(
    JxMetalBed2BitCtx* ctx,
    const uint64_t* bits,
    const uint32_t* n1,
    const float* y1,
    uint32_t m_rows,
    uint32_t row_words,
    const float* y_f32,
    uint32_t n,
    float total_y,
    uint32_t min_cell,
    uint32_t include_xor,
    const uint32_t* block_list,
    uint32_t num_blocks,
    float* out_scores_f32,
    size_t out_scores_len,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!ctx || !bits || !n1 || !y1 || !y_f32 || !block_list || !out_scores_f32 ||
            m_rows == 0u || n == 0u || row_words == 0u || num_blocks == 0u) {
            write_err(err_buf, err_cap, "invalid arguments to jx_metal_bed2bit_max6_pair_blocks_f32");
            return -1;
        }
        const uint32_t needed_words = (n + 63u) / 64u;
        if (row_words < needed_words) {
            write_err(err_buf, err_cap, "row_words too small in max6_pair_blocks_f32");
            return -2;
        }
        const size_t need_out = static_cast<size_t>(num_blocks) * 256u;
        if (out_scores_len < need_out) {
            write_err(err_buf, err_cap, "out_scores_f32 too small in max6_pair_blocks_f32");
            return -3;
        }
        if (!std::isfinite(total_y)) {
            write_err(err_buf, err_cap, "non-finite total_y in max6_pair_blocks_f32");
            return -2;
        }
        float y_max = 0.0f;
        for (uint32_t s = 0u; s < n; ++s) {
            const float v = std::fabs(y_f32[s]);
            if (!std::isfinite(v)) {
                write_err(err_buf, err_cap, "non-finite y_f32 in max6_pair_blocks_f32");
                return -2;
            }
            if (v > y_max) y_max = v;
        }
        for (uint32_t r = 0u; r < m_rows; ++r) {
            if (!std::isfinite(y1[r])) {
                write_err(err_buf, err_cap, "non-finite y1 in max6_pair_blocks_f32");
                return -2;
            }
        }
        const float scale = (y_max > 0.0f) ? y_max : 1.0f;
        const float inv_scale = 1.0f / scale;
        if (!std::isfinite(inv_scale)) {
            write_err(err_buf, err_cap, "residual scale underflow in max6_pair_blocks_f32");
            return -2;
        }

        const size_t bits_bytes = static_cast<size_t>(m_rows) * static_cast<size_t>(row_words) * sizeof(uint64_t);
        const size_t off_y = 0u;
        const size_t off_n1 = align_up_16(off_y + static_cast<size_t>(n) * sizeof(float));
        const size_t off_y1 = align_up_16(off_n1 + static_cast<size_t>(m_rows) * sizeof(uint32_t));
        const size_t off_blks = align_up_16(off_y1 + static_cast<size_t>(m_rows) * sizeof(float));
        const size_t meta_total = off_blks + static_cast<size_t>(num_blocks) * 2u * sizeof(uint32_t);

        const uint32_t n_nibbles = needed_words * 16u;
        const size_t lut4_bytes = static_cast<size_t>(needed_words) * 256u * sizeof(int32_t);
        const size_t out_bytes = need_out * sizeof(float);

        const uint64_t total_need = static_cast<uint64_t>(bits_bytes)
            + static_cast<uint64_t>(meta_total)
            + static_cast<uint64_t>(lut4_bytes)
            + static_cast<uint64_t>(out_bytes);
        const uint64_t live_budget = metal_live_budget_bytes(ctx);
        const uint64_t budget_use = (live_budget > 0u)
            ? live_budget
            : (512ull * 1024ull * 1024ull);
        if (total_need > budget_use) {
            write_err(err_buf, err_cap, "max6_pair_blocks_f32 exceeds 95% available Metal memory budget");
            return -4;
        }

        std::lock_guard<std::mutex> lock(ctx->staging_mu);
        if (!ensure_shared_buffer(ctx->device, ctx->buf_packed, ctx->cap_packed, bits_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_luts, ctx->cap_luts, meta_total, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_grm_panel, ctx->cap_grm_panel, lut4_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_out, ctx->cap_out, out_bytes, err_buf, err_cap)) {
            return -4;
        }

        std::memcpy([ctx->buf_packed contents], bits, bits_bytes);
        uint8_t* p_meta = static_cast<uint8_t*>([ctx->buf_luts contents]);
        std::memcpy(p_meta + off_y, y_f32, static_cast<size_t>(n) * sizeof(float));
        std::memcpy(p_meta + off_n1, n1, static_cast<size_t>(m_rows) * sizeof(uint32_t));
        std::memcpy(p_meta + off_y1, y1, static_cast<size_t>(m_rows) * sizeof(float));
        std::memcpy(p_meta + off_blks, block_list, static_cast<size_t>(num_blocks) * 2u * sizeof(uint32_t));

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            write_err(err_buf, err_cap, "Metal failed to create command buffer for max6_pair_blocks");
            return -5;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            write_err(err_buf, err_cap, "Metal failed to create compute encoder for max6_pair_blocks");
            return -6;
        }

        GarfieldBuildLut4Params lp{n, inv_scale};
        [enc setComputePipelineState:ctx->pso_garfield_lut4];
        [enc setBuffer:ctx->buf_luts offset:off_y atIndex:0];
        [enc setBuffer:ctx->buf_grm_panel offset:0 atIndex:1];
        [enc setBytes:&lp length:sizeof(lp) atIndex:2];
        constexpr NSUInteger ltg = 64u;
        [enc dispatchThreadgroups:MTLSizeMake((n_nibbles + ltg - 1u) / ltg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(ltg, 1u, 1u)];

        const uint64_t tmask = ((n & 63u) == 0u) ? ~0ull : ((1ull << (n & 63u)) - 1ull);
        GarfieldMax6BitsetParams bp{
            tmask, m_rows, num_blocks, n, row_words, needed_words, min_cell, include_xor,
            1u, 0u, 0u, 0u, total_y, scale, inv_scale, 0.0f, 0u
        };
        [enc setComputePipelineState:ctx->pso_garfield_max6_blocks];
        [enc setBuffer:ctx->buf_packed offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_grm_panel offset:0 atIndex:1];
        [enc setBuffer:ctx->buf_luts offset:off_n1 atIndex:2];
        [enc setBuffer:ctx->buf_luts offset:off_y1 atIndex:3];
        [enc setBuffer:ctx->buf_luts offset:off_blks atIndex:4];
        [enc setBuffer:ctx->buf_out offset:0 atIndex:5];
        [enc setBytes:&bp length:sizeof(bp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(num_blocks, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
        [enc endEncoding];

        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            NSError* err = [cb error];
            std::string msg = "Metal max6_pair_blocks command buffer failed";
            if (err != nil) {
                msg += ": ";
                msg += [[err localizedDescription] UTF8String];
            }
            write_err(err_buf, err_cap, msg);
            return -7;
        }
        std::memcpy(out_scores_f32, [ctx->buf_out contents], out_bytes);
        return 0;
    }
}

struct GarfieldBlockSummary {
    float max1_score;
    float max2_score;
    uint16_t max1_cell;
    uint16_t scored_count;
    uint32_t anomaly;
    uint16_t valid_rows[16];
};
static_assert(sizeof(GarfieldBlockSummary) == 48u, "GarfieldBlockSummary must be 48 bytes");

struct JxMetalMax6ReduceProfile {
    uint64_t calls;
    uint64_t total_blocks;
    uint64_t total_bits_bytes;
    uint64_t total_meta_bytes;
    uint64_t total_out_bytes;
    double validate_s;
    double lock_alloc_s;
    double h2d_memcpy_s;
    double encode_commit_s;
    double wait_wall_s;
    double gpu_exec_s;
    double kernel_exec_s;
    double d2h_memcpy_s;
    double total_wall_s;
};

static std::mutex g_max6_reduce_prof_mu;
static JxMetalMax6ReduceProfile g_max6_reduce_prof{};

void jx_metal_bed2bit_max6_reduce_profile_take(JxMetalMax6ReduceProfile* out) {
    std::lock_guard<std::mutex> lock(g_max6_reduce_prof_mu);
    if (out) {
        *out = g_max6_reduce_prof;
    }
    g_max6_reduce_prof = JxMetalMax6ReduceProfile{};
}

int jx_metal_bed2bit_max6_pair_blocks_reduce_f32(
    JxMetalBed2BitCtx* ctx,
    const uint64_t* bits,
    const uint32_t* n1,
    const float* y1,
    uint32_t m_rows,
    uint32_t row_words,
    const float* y_f32,
    uint32_t n,
    float total_y,
    uint32_t min_cell,
    uint32_t include_xor,
    const uint32_t* block_list,
    uint32_t num_blocks,
    GarfieldBlockSummary* out_summaries,
    size_t out_summaries_len,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        const bool prof = garfield_stage_profile_enabled();
        const auto t_entry = prof
            ? std::chrono::steady_clock::now()
            : std::chrono::steady_clock::time_point{};

        if (!ctx || !bits || !n1 || !y1 || !y_f32 || !block_list || !out_summaries ||
            m_rows == 0u || n == 0u || row_words == 0u || num_blocks == 0u) {
            write_err(err_buf, err_cap, "invalid arguments to jx_metal_bed2bit_max6_pair_blocks_reduce_f32");
            return -1;
        }
        const uint32_t needed_words = (n + 63u) / 64u;
        if (row_words < needed_words) {
            write_err(err_buf, err_cap, "row_words too small in max6_pair_blocks_reduce_f32");
            return -2;
        }
        if (out_summaries_len < static_cast<size_t>(num_blocks)) {
            write_err(err_buf, err_cap, "out_summaries too small in max6_pair_blocks_reduce_f32");
            return -3;
        }
        if (!std::isfinite(total_y)) {
            write_err(err_buf, err_cap, "non-finite total_y in max6_pair_blocks_reduce_f32");
            return -2;
        }
        float y_max = 0.0f;
        for (uint32_t s = 0u; s < n; ++s) {
            const float v = std::fabs(y_f32[s]);
            if (!std::isfinite(v)) {
                write_err(err_buf, err_cap, "non-finite y_f32 in max6_pair_blocks_reduce_f32");
                return -2;
            }
            if (v > y_max) y_max = v;
        }
        for (uint32_t r = 0u; r < m_rows; ++r) {
            if (!std::isfinite(y1[r])) {
                write_err(err_buf, err_cap, "non-finite y1 in max6_pair_blocks_reduce_f32");
                return -2;
            }
        }
        const float scale = (y_max > 0.0f) ? y_max : 1.0f;
        const float inv_scale = 1.0f / scale;
        if (!std::isfinite(inv_scale)) {
            write_err(err_buf, err_cap, "residual scale underflow in max6_pair_blocks_reduce_f32");
            return -2;
        }

        const size_t bits_bytes = static_cast<size_t>(m_rows) * static_cast<size_t>(row_words) * sizeof(uint64_t);
        const size_t off_y = 0u;
        const size_t off_n1 = align_up_16(off_y + static_cast<size_t>(n) * sizeof(float));
        const size_t off_y1 = align_up_16(off_n1 + static_cast<size_t>(m_rows) * sizeof(uint32_t));
        const size_t off_blks = align_up_16(off_y1 + static_cast<size_t>(m_rows) * sizeof(float));
        const size_t meta_total = off_blks + static_cast<size_t>(num_blocks) * 2u * sizeof(uint32_t);

        const uint32_t n_nibbles = needed_words * 16u;
        const size_t lut4_bytes = static_cast<size_t>(needed_words) * 256u * sizeof(int32_t);
        const size_t out_bytes = static_cast<size_t>(num_blocks) * sizeof(GarfieldBlockSummary);

        const uint64_t total_need = static_cast<uint64_t>(bits_bytes)
            + static_cast<uint64_t>(meta_total)
            + static_cast<uint64_t>(lut4_bytes)
            + static_cast<uint64_t>(out_bytes);
        const uint64_t live_budget = metal_live_budget_bytes(ctx);
        const uint64_t budget_use = (live_budget > 0u)
            ? live_budget
            : (512ull * 1024ull * 1024ull);
        if (total_need > budget_use) {
            write_err(err_buf, err_cap, "max6_pair_blocks_reduce_f32 exceeds 95% available Metal memory budget");
            return -4;
        }
        const auto t_val = prof
            ? std::chrono::steady_clock::now()
            : std::chrono::steady_clock::time_point{};

        std::lock_guard<std::mutex> lock(ctx->staging_mu);
        if (!ensure_shared_buffer(ctx->device, ctx->buf_packed, ctx->cap_packed, bits_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_luts, ctx->cap_luts, meta_total, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_grm_panel, ctx->cap_grm_panel, lut4_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_out, ctx->cap_out, out_bytes, err_buf, err_cap)) {
            return -4;
        }
        const auto t_alloc = prof
            ? std::chrono::steady_clock::now()
            : std::chrono::steady_clock::time_point{};

        std::memcpy([ctx->buf_packed contents], bits, bits_bytes);
        uint8_t* p_meta = static_cast<uint8_t*>([ctx->buf_luts contents]);
        std::memcpy(p_meta + off_y, y_f32, static_cast<size_t>(n) * sizeof(float));
        std::memcpy(p_meta + off_n1, n1, static_cast<size_t>(m_rows) * sizeof(uint32_t));
        std::memcpy(p_meta + off_y1, y1, static_cast<size_t>(m_rows) * sizeof(float));
        std::memcpy(p_meta + off_blks, block_list, static_cast<size_t>(num_blocks) * 2u * sizeof(uint32_t));
        const auto t_h2d = prof
            ? std::chrono::steady_clock::now()
            : std::chrono::steady_clock::time_point{};

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            write_err(err_buf, err_cap, "Metal failed to create command buffer for max6_pair_blocks_reduce");
            return -5;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            write_err(err_buf, err_cap, "Metal failed to create compute encoder for max6_pair_blocks_reduce");
            return -6;
        }

        GarfieldBuildLut4Params lp{n, inv_scale};
        [enc setComputePipelineState:ctx->pso_garfield_lut4];
        [enc setBuffer:ctx->buf_luts offset:off_y atIndex:0];
        [enc setBuffer:ctx->buf_grm_panel offset:0 atIndex:1];
        [enc setBytes:&lp length:sizeof(lp) atIndex:2];
        constexpr NSUInteger ltg = 64u;
        [enc dispatchThreadgroups:MTLSizeMake((n_nibbles + ltg - 1u) / ltg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(ltg, 1u, 1u)];

        const uint64_t tmask = ((n & 63u) == 0u) ? ~0ull : ((1ull << (n & 63u)) - 1ull);
        GarfieldMax6BitsetParams bp{
            tmask, m_rows, num_blocks, n, row_words, needed_words, min_cell, include_xor,
            1u, 0u, 0u, 0u, total_y, scale, inv_scale, 0.0f, 0u
        };
        [enc setComputePipelineState:ctx->pso_garfield_max6_blocks_reduce];
        [enc setBuffer:ctx->buf_packed offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_grm_panel offset:0 atIndex:1];
        [enc setBuffer:ctx->buf_luts offset:off_n1 atIndex:2];
        [enc setBuffer:ctx->buf_luts offset:off_y1 atIndex:3];
        [enc setBuffer:ctx->buf_luts offset:off_blks atIndex:4];
        [enc setBuffer:ctx->buf_out offset:0 atIndex:5];
        [enc setBytes:&bp length:sizeof(bp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(num_blocks, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(8u, 8u, 1u)];
        [enc endEncoding];

        [cb commit];
        const auto t_commit = prof
            ? std::chrono::steady_clock::now()
            : std::chrono::steady_clock::time_point{};
        [cb waitUntilCompleted];
        const auto t_wait = prof
            ? std::chrono::steady_clock::now()
            : std::chrono::steady_clock::time_point{};
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            NSError* err = [cb error];
            std::string msg = "Metal max6_pair_blocks_reduce command buffer failed";
            if (err != nil) {
                msg += ": ";
                msg += [[err localizedDescription] UTF8String];
            }
            write_err(err_buf, err_cap, msg);
            return -7;
        }
        std::memcpy(out_summaries, [ctx->buf_out contents], out_bytes);
        if (prof) {
            const auto t_end = std::chrono::steady_clock::now();
            const double gpu_s = [cb GPUStartTime];
            const double gpu_e = [cb GPUEndTime];
            const double kern_s = [cb kernelStartTime];
            const double kern_e = [cb kernelEndTime];
            std::lock_guard<std::mutex> plock(g_max6_reduce_prof_mu);
            g_max6_reduce_prof.calls += 1u;
            g_max6_reduce_prof.total_blocks += static_cast<uint64_t>(num_blocks);
            g_max6_reduce_prof.total_bits_bytes += static_cast<uint64_t>(bits_bytes);
            g_max6_reduce_prof.total_meta_bytes += static_cast<uint64_t>(meta_total);
            g_max6_reduce_prof.total_out_bytes += static_cast<uint64_t>(out_bytes);
            g_max6_reduce_prof.validate_s += std::chrono::duration<double>(t_val - t_entry).count();
            g_max6_reduce_prof.lock_alloc_s += std::chrono::duration<double>(t_alloc - t_val).count();
            g_max6_reduce_prof.h2d_memcpy_s += std::chrono::duration<double>(t_h2d - t_alloc).count();
            g_max6_reduce_prof.encode_commit_s += std::chrono::duration<double>(t_commit - t_h2d).count();
            g_max6_reduce_prof.wait_wall_s += std::chrono::duration<double>(t_wait - t_commit).count();
            if (gpu_e > gpu_s) {
                g_max6_reduce_prof.gpu_exec_s += (gpu_e - gpu_s);
            }
            if (kern_e > kern_s) {
                g_max6_reduce_prof.kernel_exec_s += (kern_e - kern_s);
            }
            g_max6_reduce_prof.d2h_memcpy_s += std::chrono::duration<double>(t_end - t_wait).count();
            g_max6_reduce_prof.total_wall_s += std::chrono::duration<double>(t_end - t_entry).count();
        }
        return 0;
    }
}

} // extern "C"

namespace {

inline bool metal_grm_int_profile_enabled() {
    static const bool enabled = []() {
        const char* raw = std::getenv("JX_GARFIELD_STAGE_PROFILE");
        if (!raw || raw[0] == '\0') return false;
        return (raw[0] == '1' || raw[0] == 't' || raw[0] == 'T' || raw[0] == 'y' || raw[0] == 'Y');
    }();
    return enabled;
}

inline bool metal_grm_int_env_default_true(const char* name) {
    const char* raw = std::getenv(name);
    if (!raw || raw[0] == '\0') return true;
    return !(raw[0] == '0' || raw[0] == 'f' || raw[0] == 'F' || raw[0] == 'n' || raw[0] == 'N' ||
             std::strcmp(raw, "off") == 0 || std::strcmp(raw, "OFF") == 0);
}

inline bool metal_grm_int_gpu_qpairs_enabled() {
    static const bool enabled = metal_grm_int_env_default_true("JX_METAL_GRM_INT_GPU_QPAIRS");
    return enabled;
}

inline bool metal_grm_int_hetero_xpc_enabled() {
    static const bool enabled = metal_grm_int_env_default_true("JX_METAL_GRM_INT_HETERO_XPC");
    return enabled;
}

inline uint32_t metal_grm_int_gpu_share_pct() {
    static const uint32_t pct = []() -> uint32_t {
        const char* raw = std::getenv("JX_METAL_GRM_INT_GPU_SHARE");
        if (!raw || raw[0] == '\0') return 50u;
        char* end = nullptr;
        long v = std::strtol(raw, &end, 10);
        if (end == raw) return 50u;
        if (v < 0l) return 0u;
        if (v > 100l) return 100u;
        return static_cast<uint32_t>(v);
    }();
    return pct;
}

inline uint32_t metal_grm_int_bucket_m(uint32_t m, uint32_t cap) {
    if (m <= 64u) return std::min(64u, cap);
    return std::min(round_up_u32(m, 128u), cap);
}

struct MetalGrmIntDf {
    float hi;
    float lo;
};
static_assert(sizeof(MetalGrmIntDf) == 8u, "MetalGrmIntDf must be 8 bytes");

inline MetalGrmIntDf f64_to_df(double v) {
    const float hi = static_cast<float>(v);
    const float lo = static_cast<float>(v - static_cast<double>(hi));
    return MetalGrmIntDf{hi, lo};
}

inline double df_to_f64(MetalGrmIntDf v) {
    return static_cast<double>(v.hi) + static_cast<double>(v.lo);
}

struct MetalGrmIntPairsParams {
    uint64_t last_mask;
    uint32_t n;
    uint32_t words;
    uint32_t ep_count;
    uint32_t n_pairs;
    uint32_t smin_stride;
    uint32_t simds_per_tg;
};
static_assert(sizeof(MetalGrmIntPairsParams) == 32u, "MetalGrmIntPairsParams must be 32 bytes");

struct MetalGrmIntPairReduced {
    MetalGrmIntDf q_cell;
    MetalGrmIntDf a01_lr;
    MetalGrmIntDf a01_rl;
    MetalGrmIntDf u0;
    MetalGrmIntDf u1;
    MetalGrmIntDf w11_z_ones;
    MetalGrmIntDf c11;
    MetalGrmIntDf d11;
    uint32_t chosen;
    uint32_t _pad;
};
static_assert(sizeof(MetalGrmIntPairReduced) == 72u, "MetalGrmIntPairReduced must be 72 bytes");

inline uint8_t metal_grm_int_fwl_score_host(
    double a00,
    double a11,
    double a01,
    double b0,
    double b1,
    double t0,
    double t1,
    double q,
    double c,
    double interaction_reference,
    double score_scale,
    double* out_chisq
) {
    constexpr double GRM_INT_DENOMINATOR_EPS = 1.0e-12;
    *out_chisq = std::nan("");
    if (!std::isfinite(a00) || !std::isfinite(a11) || !std::isfinite(a01) ||
        !std::isfinite(b0) || !std::isfinite(b1) || !std::isfinite(t0) || !std::isfinite(t1) ||
        !std::isfinite(q) || !std::isfinite(c) || !std::isfinite(interaction_reference) ||
        !std::isfinite(score_scale) || score_scale <= 0.0) {
        return 3u;
    }
    const double metric_scale = std::fmax(a00, a11);
    if (!(a00 > 0.0 && a11 > 0.0 && std::isfinite(metric_scale) && metric_scale > 0.0)) {
        return 1u;
    }
    const double d0 = a00 / metric_scale;
    const double d1 = a11 / metric_scale;
    const double off = a01 / metric_scale;
    const double relative_det = d0 * d1 - off * off;
    if (!(std::isfinite(relative_det) && relative_det > GRM_INT_DENOMINATOR_EPS * d0 * d1)) {
        return 1u;
    }
    const double by0 = b0 / metric_scale;
    const double by1 = b1 / metric_scale;
    const double th0 = t0 / metric_scale;
    const double th1 = t1 / metric_scale;
    const double beta_y0 = (d1 * by0 - off * by1) / relative_det;
    const double beta_y1 = (-off * by0 + d0 * by1) / relative_det;
    const double beta_h0 = (d1 * th0 - off * th1) / relative_det;
    const double beta_h1 = (-off * th0 + d0 * th1) / relative_det;
    const double numerator = c - t0 * beta_y0 - t1 * beta_y1;
    const double denominator = q - t0 * beta_h0 - t1 * beta_h1;
    const double denominator_scale = std::fmax(
        std::fmax(std::fabs(q), std::fabs(t0 * beta_h0)),
        std::fmax(std::fabs(t1 * beta_h1), std::fabs(interaction_reference))
    );
    if (!std::isfinite(beta_y0) || !std::isfinite(beta_y1) ||
        !std::isfinite(beta_h0) || !std::isfinite(beta_h1) ||
        !std::isfinite(numerator) || !std::isfinite(denominator)) {
        return 3u;
    }
    if (!(std::isfinite(denominator_scale) && denominator_scale > 0.0 &&
          denominator > GRM_INT_DENOMINATOR_EPS * denominator_scale)) {
        return 2u;
    }
    const double chisq = score_scale * numerator * numerator / denominator;
    if (std::isfinite(chisq) && chisq >= 0.0) {
        *out_chisq = chisq;
        return 0u;
    }
    return 3u;
}

struct JxMetalGrmIntDenseCtx {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pso_score_pairs = nil;
    std::mutex mu;

    uint32_t n = 0;
    uint32_t words = 0;
    uint64_t last_mask = ~0ull;
    uint32_t slice_bits = 12;
    uint32_t n_slices = 5;
    uint32_t p_cols = 0;
    size_t x_row_bytes = 0;
    size_t p_row_bytes = 0;
    size_t y_row_bytes = 0;
    size_t x_row_stride = 0;
    size_t p_row_stride = 0;
    size_t y_row_stride = 0;
    uint32_t sub_batch_cap = 512;
    double inv_two_b = 0.0;

    bool hetero_xpc = true;
    uint32_t gpu_share_pct = 50;
    bool gpu_qpairs_ready = false;
    uint32_t qpairs_simds_per_tg = 0;
    uint32_t qpairs_smin_stride = 0;

    double ones_z_ones = 0.0;
    double py_sum = 0.0;
    double d_tot = 0.0;

    std::vector<double> p_c;
    std::vector<double> py;
    std::vector<double> metric_diag;
    std::vector<double> z_ones;
    std::vector<double> col_scale0;

    // Unified-memory Metal buffers for exact bit-limited FP32 Ozaki X @ P_all.
    id<MTLBuffer> buf_p_all = nil;
    id<MTLBuffer> buf_x = nil;
    id<MTLBuffer> buf_y = nil;
    std::unordered_map<uint32_t, MPSMatrixMultiplication*> mm_cache;

    // Fixed double-float unified-memory Metal buffers for GPU q_pairs.
    id<MTLBuffer> buf_pc_df = nil;
    id<MTLBuffer> buf_py_df = nil;
    id<MTLBuffer> buf_mdiag_df = nil;
    id<MTLBuffer> buf_zones_df = nil;

    // Dynamic reusable shared buffers for GPU q_pairs.
    id<MTLBuffer> buf_z_df = nil;
    size_t cap_z_df = 0;
    id<MTLBuffer> buf_ep_bits = nil;
    size_t cap_ep_bits = 0;
    id<MTLBuffer> buf_support = nil;
    size_t cap_support = 0;
    id<MTLBuffer> buf_pairs_ij = nil;
    size_t cap_pairs_ij = 0;
    id<MTLBuffer> buf_pair_out = nil;
    size_t cap_pair_out = 0;

    // Reusable host scratch vectors across score_batch calls.
    std::vector<uint32_t> support;
    std::vector<uint8_t> flipped;
    std::vector<double> b_ep;
    std::vector<double> d_ep;
    std::vector<double> a_diag;
    std::vector<double> z_sum;
    std::vector<double> z_ep;
    std::vector<double> x_cpu_f64;

    // Profile accumulators.
    uint64_t prof_batches = 0;
    uint64_t prof_endpoints = 0;
    uint64_t prof_pairs = 0;
    uint64_t prof_gpu_qpairs_batches = 0;
    uint64_t prof_cpu_qpairs_batches = 0;
    double prof_prep_s = 0.0;
    double prof_x_pc_s = 0.0;
    double prof_z_merge_s = 0.0;
    double prof_q_pairs_s = 0.0;
    double prof_total_s = 0.0;
};

} // namespace

extern "C" {

void* jx_metal_bed2bit_grm_int_create(
    JxMetalBed2BitCtx* ctx,
    const double* p_c,
    const double* projected_y,
    const double* metric_diag,
    const double* z_ones,
    uint32_t n,
    double ones_z_ones,
    double py_sum,
    double d_tot,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!ctx || !ctx->device || !p_c || !projected_y || !metric_diag || !z_ones || n == 0u || n > 65535u) {
            write_err(err_buf, err_cap, "invalid arguments to jx_metal_bed2bit_grm_int_create");
            return nullptr;
        }
        const uint32_t max_k = std::max<uint32_t>(1u, n / 2u);
        uint32_t b = 14u;
        while (b > 8u && (static_cast<uint64_t>(max_k) << (b - 1u)) > (1ull << 23u)) {
            --b;
        }
        const uint32_t n_slices = (56u + b - 1u) / b;
        const uint32_t p_cols = n * n_slices;
        const size_t x_row_bytes = static_cast<size_t>(
            [MPSMatrixDescriptor rowBytesForColumns:n dataType:MPSDataTypeFloat32]);
        const size_t p_row_bytes = static_cast<size_t>(
            [MPSMatrixDescriptor rowBytesForColumns:p_cols dataType:MPSDataTypeFloat32]);
        const size_t y_row_bytes = p_row_bytes;
        if (x_row_bytes == 0u || p_row_bytes == 0u ||
            (x_row_bytes % sizeof(float)) != 0u || (p_row_bytes % sizeof(float)) != 0u) {
            write_err(err_buf, err_cap, "Invalid MPS rowBytes alignment for Metal grm_int");
            return nullptr;
        }
        const size_t x_row_stride = x_row_bytes / sizeof(float);
        const size_t p_row_stride = p_row_bytes / sizeof(float);
        const size_t y_row_stride = y_row_bytes / sizeof(float);
        const size_t p_bytes = static_cast<size_t>(n) * p_row_bytes;
        uint32_t sub_cap = static_cast<uint32_t>((128ull * 1024ull * 1024ull) / std::max<size_t>(y_row_bytes, 1u));
        sub_cap = std::max<uint32_t>(64u, std::min<uint32_t>(sub_cap, 2048u));
        const size_t x_bytes = static_cast<size_t>(sub_cap) * x_row_bytes;
        const size_t y_bytes = static_cast<size_t>(sub_cap) * y_row_bytes;
        const uint64_t base_gpu_bytes =
            static_cast<uint64_t>(p_bytes) + static_cast<uint64_t>(x_bytes) + static_cast<uint64_t>(y_bytes);
        const uint64_t budget_bytes = metal_live_budget_bytes(ctx);
        if (budget_bytes > 0u && base_gpu_bytes > budget_bytes) {
            write_err(err_buf, err_cap, "Metal grm_int Ozaki P_C buffers exceed 95% available memory budget");
            return nullptr;
        }

        id<MTLCommandQueue> queue = [ctx->device newCommandQueue];
        if (queue == nil) {
            write_err(err_buf, err_cap, "Metal failed to create dedicated grm_int command queue");
            return nullptr;
        }
        id<MTLBuffer> buf_p_all = [ctx->device newBufferWithLength:std::max<size_t>(p_bytes, 64u)
                                                           options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_x = [ctx->device newBufferWithLength:std::max<size_t>(x_bytes, 64u)
                                                       options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_y = [ctx->device newBufferWithLength:std::max<size_t>(y_bytes, 64u)
                                                       options:MTLResourceStorageModeShared];
        if (buf_p_all == nil || buf_x == nil || buf_y == nil) {
            write_err(err_buf, err_cap, "Metal failed to allocate grm_int Ozaki buffers");
            return nullptr;
        }

        auto* g = new JxMetalGrmIntDenseCtx();
        g->device = ctx->device;
        g->queue = queue;
        g->pso_score_pairs = ctx->pso_grm_int_score_pairs;
        g->n = n;
        g->words = (n + 63u) / 64u;
        g->last_mask = (n % 64u == 0u) ? ~0ull : ((1ull << (n % 64u)) - 1ull);
        g->slice_bits = b;
        g->n_slices = n_slices;
        g->p_cols = p_cols;
        g->x_row_bytes = x_row_bytes;
        g->p_row_bytes = p_row_bytes;
        g->y_row_bytes = y_row_bytes;
        g->x_row_stride = x_row_stride;
        g->p_row_stride = p_row_stride;
        g->y_row_stride = y_row_stride;
        g->sub_batch_cap = sub_cap;
        g->inv_two_b = std::ldexp(1.0, -static_cast<int>(b));
        g->hetero_xpc = metal_grm_int_hetero_xpc_enabled();
        g->gpu_share_pct = metal_grm_int_gpu_share_pct();
        g->ones_z_ones = ones_z_ones;
        g->py_sum = py_sum;
        g->d_tot = d_tot;
        g->buf_p_all = buf_p_all;
        g->buf_x = buf_x;
        g->buf_y = buf_y;

        const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n);
        g->p_c.assign(p_c, p_c + nn);
        g->py.assign(projected_y, projected_y + n);
        g->metric_diag.assign(metric_diag, metric_diag + n);
        g->z_ones.assign(z_ones, z_ones + n);
        g->col_scale0.assign(n, 0.0);

        dispatch_queue_t dqueue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

        // Slice P_C column-by-column into n_slices exact b-bit integer FP32 slices.
        float* p_dst = static_cast<float*>([buf_p_all contents]);
        std::memset(p_dst, 0, p_bytes);
        double* col_scale0_ptr = g->col_scale0.data();
        const double inv_2b = g->inv_two_b;
        const int b_int = static_cast<int>(b);
        dispatch_apply(static_cast<size_t>(n), dqueue, ^(size_t j_sz) {
            const uint32_t j = static_cast<uint32_t>(j_sz);
            double max_abs = 0.0;
            for (uint32_t i = 0u; i < n; ++i) {
                const double a = std::fabs(p_c[static_cast<size_t>(i) * n + j]);
                if (a > max_abs) max_abs = a;
            }
            if (!std::isfinite(max_abs) || max_abs == 0.0) {
                col_scale0_ptr[j] = 0.0;
                return;
            }
            const int exp_j = std::ilogb(max_abs);
            const double scale0 = std::ldexp(1.0, exp_j - b_int + 2);
            col_scale0_ptr[j] = scale0;
            for (uint32_t i = 0u; i < n; ++i) {
                double r = p_c[static_cast<size_t>(i) * n + j];
                double scale = scale0;
                const size_t row_base = static_cast<size_t>(i) * p_row_stride + j;
                for (uint32_t s = 0u; s < n_slices; ++s) {
                    const double q = std::nearbyint(r / scale);
                    p_dst[row_base + static_cast<size_t>(s) * n] = static_cast<float>(q);
                    r -= q * scale;
                    scale *= inv_2b;
                }
            }
        });

        // Optionally initialize Metal double-float GPU q_pairs buffers if enabled,
        // threadgroup memory fits within 32 KiB, and total GPU memory fits within 80% budget.
        if (metal_grm_int_gpu_qpairs_enabled() && g->pso_score_pairs != nil) {
            const uint32_t smin_stride = round_up_u32((n / 4u) + 1u, 16u);
            const size_t per_simd_tg_bytes = static_cast<size_t>(smin_stride) * sizeof(uint16_t);
            uint32_t simds_per_tg = 0u;
            if (per_simd_tg_bytes * 4u <= 32768u) simds_per_tg = 4u;
            else if (per_simd_tg_bytes * 2u <= 32768u) simds_per_tg = 2u;
            else if (per_simd_tg_bytes <= 32768u) simds_per_tg = 1u;

            const size_t pc_df_bytes = nn * sizeof(MetalGrmIntDf);
            const size_t vec_df_bytes = static_cast<size_t>(n) * sizeof(MetalGrmIntDf);
            const uint64_t qpairs_fixed_bytes =
                static_cast<uint64_t>(pc_df_bytes) + 3ull * static_cast<uint64_t>(vec_df_bytes);
            const bool within_budget =
                (budget_bytes == 0u) || (base_gpu_bytes + qpairs_fixed_bytes <= budget_bytes);

            if (simds_per_tg > 0u && within_budget) {
                id<MTLBuffer> buf_pc_df =
                    [ctx->device newBufferWithLength:std::max<size_t>(pc_df_bytes, 64u)
                                             options:MTLResourceStorageModeShared];
                id<MTLBuffer> buf_py_df =
                    [ctx->device newBufferWithLength:std::max<size_t>(vec_df_bytes, 64u)
                                             options:MTLResourceStorageModeShared];
                id<MTLBuffer> buf_mdiag_df =
                    [ctx->device newBufferWithLength:std::max<size_t>(vec_df_bytes, 64u)
                                             options:MTLResourceStorageModeShared];
                id<MTLBuffer> buf_zones_df =
                    [ctx->device newBufferWithLength:std::max<size_t>(vec_df_bytes, 64u)
                                             options:MTLResourceStorageModeShared];
                if (buf_pc_df != nil && buf_py_df != nil && buf_mdiag_df != nil && buf_zones_df != nil) {
                    auto* pc_df_dst = static_cast<MetalGrmIntDf*>([buf_pc_df contents]);
                    dispatch_apply(static_cast<size_t>(n), dqueue, ^(size_t i_sz) {
                        const size_t row_off = i_sz * static_cast<size_t>(n);
                        for (uint32_t j = 0u; j < n; ++j) {
                            pc_df_dst[row_off + j] = f64_to_df(p_c[row_off + j]);
                        }
                    });
                    auto* py_df_dst = static_cast<MetalGrmIntDf*>([buf_py_df contents]);
                    auto* mdiag_df_dst = static_cast<MetalGrmIntDf*>([buf_mdiag_df contents]);
                    auto* zones_df_dst = static_cast<MetalGrmIntDf*>([buf_zones_df contents]);
                    for (uint32_t i = 0u; i < n; ++i) {
                        py_df_dst[i] = f64_to_df(projected_y[i]);
                        mdiag_df_dst[i] = f64_to_df(metric_diag[i]);
                        zones_df_dst[i] = f64_to_df(z_ones[i]);
                    }
                    g->buf_pc_df = buf_pc_df;
                    g->buf_py_df = buf_py_df;
                    g->buf_mdiag_df = buf_mdiag_df;
                    g->buf_zones_df = buf_zones_df;
                    g->qpairs_simds_per_tg = simds_per_tg;
                    g->qpairs_smin_stride = smin_stride;
                    g->gpu_qpairs_ready = true;
                }
            }
        }
        return g;
    }
}

void jx_metal_bed2bit_grm_int_destroy(void* raw) {
    if (!raw) return;
    @autoreleasepool {
        auto* g = static_cast<JxMetalGrmIntDenseCtx*>(raw);
        if (metal_grm_int_profile_enabled() && g->prof_batches > 0u) {
            std::fprintf(
                stderr,
                "[GRM-INT-METAL] n=%u mode=ozaki_f32 slices=%u b=%u hetero_xpc=%u gpu_share=%u%% gpu_qpairs=%u(%llu/%llu) batches=%llu endpoints=%llu pairs=%llu total=%.3fs (prep=%.3fs x_pc=%.3fs z_merge=%.3fs q_pairs=%.3fs)\n",
                g->n,
                g->n_slices,
                g->slice_bits,
                g->hetero_xpc ? 1u : 0u,
                g->gpu_share_pct,
                g->gpu_qpairs_ready ? 1u : 0u,
                static_cast<unsigned long long>(g->prof_gpu_qpairs_batches),
                static_cast<unsigned long long>(g->prof_batches),
                static_cast<unsigned long long>(g->prof_batches),
                static_cast<unsigned long long>(g->prof_endpoints),
                static_cast<unsigned long long>(g->prof_pairs),
                g->prof_total_s,
                g->prof_prep_s,
                g->prof_x_pc_s,
                g->prof_z_merge_s,
                g->prof_q_pairs_s
            );
        }
        g->mm_cache.clear();
        delete g;
    }
}

int jx_metal_bed2bit_grm_int_score_batch(
    void* raw,
    const uint64_t* ep_bits,
    uint32_t ep_count,
    const uint32_t* pairs_ij,
    uint32_t n_pairs,
    double score_scale,
    double* out_chisq,
    uint8_t* out_status,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!raw || (!ep_bits && ep_count > 0u) || (!pairs_ij && n_pairs > 0u) ||
            (!out_chisq && n_pairs > 0u) || (!out_status && n_pairs > 0u)) {
            write_err(err_buf, err_cap, "invalid arguments to jx_metal_bed2bit_grm_int_score_batch");
            return -1;
        }
        if (n_pairs == 0u) return 0;

        auto* g = static_cast<JxMetalGrmIntDenseCtx*>(raw);
        std::lock_guard<std::mutex> lock(g->mu);
        const bool prof = metal_grm_int_profile_enabled();
        const auto t_total0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

        const uint32_t n = g->n;
        const uint32_t words = g->words;
        const uint64_t last_mask = g->last_mask;
        const uint32_t n_slices = g->n_slices;
        const uint32_t p_cols = g->p_cols;
        const double inv_2b = g->inv_two_b;
        const uint32_t half_n = n / 2u;

        g->support.resize(ep_count);
        g->flipped.resize(ep_count);
        g->b_ep.resize(ep_count);
        g->d_ep.resize(ep_count);
        g->a_diag.resize(ep_count);
        g->z_sum.resize(ep_count);
        g->z_ep.resize(static_cast<size_t>(ep_count) * static_cast<size_t>(n));

        // Decide whether this batch uses Metal GPU q_pairs (small batches stay on CPU to avoid CB overhead).
        bool use_gpu_qpairs = g->gpu_qpairs_ready && (n_pairs >= 64u);
        MetalGrmIntDf* z_df_ptr = nullptr;
        if (use_gpu_qpairs) {
            const size_t z_df_bytes =
                static_cast<size_t>(ep_count) * static_cast<size_t>(n) * sizeof(MetalGrmIntDf);
            const size_t ep_bits_bytes =
                static_cast<size_t>(ep_count) * static_cast<size_t>(words) * sizeof(uint64_t);
            const size_t support_bytes = static_cast<size_t>(ep_count) * sizeof(uint32_t);
            const size_t pairs_ij_bytes = static_cast<size_t>(n_pairs) * 2u * sizeof(uint32_t);
            const size_t pair_out_bytes =
                static_cast<size_t>(n_pairs) * sizeof(MetalGrmIntPairReduced);
            if (ensure_shared_buffer(g->device, g->buf_z_df, g->cap_z_df, z_df_bytes, nullptr, 0u) &&
                ensure_shared_buffer(g->device, g->buf_ep_bits, g->cap_ep_bits, ep_bits_bytes, nullptr, 0u) &&
                ensure_shared_buffer(g->device, g->buf_support, g->cap_support, support_bytes, nullptr, 0u) &&
                ensure_shared_buffer(g->device, g->buf_pairs_ij, g->cap_pairs_ij, pairs_ij_bytes, nullptr, 0u) &&
                ensure_shared_buffer(g->device, g->buf_pair_out, g->cap_pair_out, pair_out_bytes, nullptr, 0u)) {
                z_df_ptr = static_cast<MetalGrmIntDf*>([g->buf_z_df contents]);
            } else {
                use_gpu_qpairs = false;
            }
        }

        float* x_buf_ptr = static_cast<float*>([g->buf_x contents]);
        const float* y_buf_ptr = static_cast<const float*>([g->buf_y contents]);
        uint32_t* support_ptr = g->support.data();
        uint8_t* flipped_ptr = g->flipped.data();
        double* b_ep_ptr = g->b_ep.data();
        double* d_ep_ptr = g->d_ep.data();
        double* a_diag_ptr = g->a_diag.data();
        double* z_sum_ptr = g->z_sum.data();
        double* z_ep_ptr = g->z_ep.data();
        const double* py_ptr = g->py.data();
        const double* mdiag_ptr = g->metric_diag.data();
        const double* z_ones_ptr = g->z_ones.data();
        const double* col_scale0_ptr = g->col_scale0.data();
        const double* pc_ptr = g->p_c.data();
        const size_t x_row_stride = g->x_row_stride;
        const size_t y_row_stride = g->y_row_stride;
        const size_t x_row_bytes = g->x_row_bytes;
        const size_t p_row_bytes = g->p_row_bytes;
        const size_t y_row_bytes = g->y_row_bytes;
        const bool hetero_xpc = g->hetero_xpc;
        const uint32_t gpu_share = g->gpu_share_pct;
        dispatch_queue_t dqueue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

        MPSMatrixDescriptor* desc_p = [MPSMatrixDescriptor
            matrixDescriptorWithRows:n
                             columns:p_cols
                            rowBytes:p_row_bytes
                            dataType:MPSDataTypeFloat32];
        MPSMatrix* mat_p = [[MPSMatrix alloc] initWithBuffer:g->buf_p_all descriptor:desc_p];
        if (mat_p == nil) {
            write_err(err_buf, err_cap, "Metal failed to create MPSMatrix for grm_int P_all");
            return -4;
        }

        for (uint32_t e0 = 0u; e0 < ep_count; e0 += g->sub_batch_cap) {
            const uint32_t cur_e = std::min(g->sub_batch_cap, ep_count - e0);
            uint32_t gpu_e = cur_e;
            uint32_t cpu_e = 0u;
            if (hetero_xpc && cur_e >= 64u && gpu_share < 100u) {
                uint32_t raw_gpu_e = (cur_e * gpu_share) / 100u;
                if (raw_gpu_e >= 64u && cur_e >= 256u) {
                    const uint32_t snapped = ((raw_gpu_e + 64u) / 128u) * 128u;
                    raw_gpu_e = std::min(std::max(snapped, 128u), cur_e);
                }
                gpu_e = raw_gpu_e;
                cpu_e = cur_e - gpu_e;
            }
            const uint32_t m_bucket =
                (gpu_e > 0u) ? metal_grm_int_bucket_m(gpu_e, g->sub_batch_cap) : 0u;

            const auto t_p0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

            // 1. Prep GPU slice [0, gpu_e) into aligned unified-memory buf_x (zero-pad to m_bucket).
            if (gpu_e > 0u) {
                dispatch_apply(static_cast<size_t>(gpu_e), dqueue, ^(size_t le_sz) {
                    const uint32_t le = static_cast<uint32_t>(le_sz);
                    const uint32_t e = e0 + le;
                    const uint64_t* row_bits = ep_bits + static_cast<size_t>(e) * words;
                    uint32_t sup = 0u;
                    double bv = 0.0;
                    double dv = 0.0;
                    for (uint32_t w = 0u; w < words; ++w) {
                        uint64_t bits = row_bits[w];
                        if (w + 1u == words) bits &= last_mask;
                        sup += static_cast<uint32_t>(__builtin_popcountll(bits));
                        const uint32_t base = w << 6u;
                        while (bits != 0ull) {
                            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(bits));
                            const uint32_t idx = base + bit;
                            bv += py_ptr[idx];
                            dv += mdiag_ptr[idx];
                            bits &= bits - 1ull;
                        }
                    }
                    const uint8_t fl = (sup > half_n) ? 1u : 0u;
                    support_ptr[e] = sup;
                    flipped_ptr[e] = fl;
                    b_ep_ptr[e] = bv;
                    d_ep_ptr[e] = dv;

                    float* x_row = x_buf_ptr + static_cast<size_t>(le) * x_row_stride;
                    const float one_val = (fl != 0u) ? 0.0f : 1.0f;
                    const float zero_val = (fl != 0u) ? 1.0f : 0.0f;
                    for (uint32_t w = 0u; w < words; ++w) {
                        uint64_t bits = row_bits[w];
                        if (w + 1u == words) bits &= last_mask;
                        const uint32_t base = w << 6u;
                        const uint32_t lim = std::min<uint32_t>(64u, n - base);
                        for (uint32_t k = 0u; k < lim; ++k) {
                            x_row[base + k] = ((bits >> k) & 1ull) ? one_val : zero_val;
                        }
                    }
                    for (size_t pad = n; pad < x_row_stride; ++pad) {
                        x_row[pad] = 0.0f;
                    }
                });
                if (m_bucket > gpu_e) {
                    std::memset(
                        x_buf_ptr + static_cast<size_t>(gpu_e) * x_row_stride,
                        0,
                        static_cast<size_t>(m_bucket - gpu_e) * x_row_bytes
                    );
                }
            }

            const auto t_g0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (prof) g->prof_prep_s += std::chrono::duration<double>(t_g0 - t_p0).count();

            // 2a. Launch bucketed Metal MPS Ozaki GEMM asynchronously for [0, gpu_e).
            id<MTLCommandBuffer> cb = nil;
            if (gpu_e > 0u) {
                MPSMatrixMultiplication* mm = nil;
                auto it = g->mm_cache.find(m_bucket);
                if (it != g->mm_cache.end()) {
                    mm = it->second;
                } else {
                    mm = [[MPSMatrixMultiplication alloc]
                        initWithDevice:g->device
                         transposeLeft:NO
                        transposeRight:NO
                            resultRows:m_bucket
                         resultColumns:p_cols
                       interiorColumns:n
                                 alpha:1.0
                                  beta:0.0];
                    if (mm == nil) {
                        write_err(err_buf, err_cap, "Metal failed to create MPSMatrixMultiplication for grm_int");
                        return -4;
                    }
                    g->mm_cache.emplace(m_bucket, mm);
                }
                MPSMatrixDescriptor* desc_x = [MPSMatrixDescriptor
                    matrixDescriptorWithRows:m_bucket
                                     columns:n
                                    rowBytes:x_row_bytes
                                    dataType:MPSDataTypeFloat32];
                MPSMatrixDescriptor* desc_y = [MPSMatrixDescriptor
                    matrixDescriptorWithRows:m_bucket
                                     columns:p_cols
                                    rowBytes:y_row_bytes
                                    dataType:MPSDataTypeFloat32];
                MPSMatrix* mat_x = [[MPSMatrix alloc] initWithBuffer:g->buf_x descriptor:desc_x];
                MPSMatrix* mat_y = [[MPSMatrix alloc] initWithBuffer:g->buf_y descriptor:desc_y];
                if (mat_x == nil || mat_y == nil) {
                    write_err(err_buf, err_cap, "Metal failed to create MPSMatrix for grm_int X/Y");
                    return -4;
                }

                cb = [g->queue commandBuffer];
                if (cb == nil) {
                    write_err(err_buf, err_cap, "Metal failed to create grm_int command buffer");
                    return -5;
                }
                [mm encodeToCommandBuffer:cb leftMatrix:mat_x rightMatrix:mat_p resultMatrix:mat_y];
                [cb commit];
            }

            // 2b. Concurrently execute CPU Accelerate AMX FP64 dgemm + post-processing for [gpu_e, cur_e).
            if (cpu_e > 0u) {
                g->x_cpu_f64.resize(static_cast<size_t>(cpu_e) * static_cast<size_t>(n));
                double* x_cpu_ptr = g->x_cpu_f64.data();
                const uint32_t cpu_e0 = e0 + gpu_e;

                dispatch_apply(static_cast<size_t>(cpu_e), dqueue, ^(size_t ce_sz) {
                    const uint32_t ce = static_cast<uint32_t>(ce_sz);
                    const uint32_t e = cpu_e0 + ce;
                    const uint64_t* row_bits = ep_bits + static_cast<size_t>(e) * words;
                    uint32_t sup = 0u;
                    double bv = 0.0;
                    double dv = 0.0;
                    for (uint32_t w = 0u; w < words; ++w) {
                        uint64_t bits = row_bits[w];
                        if (w + 1u == words) bits &= last_mask;
                        sup += static_cast<uint32_t>(__builtin_popcountll(bits));
                        const uint32_t base = w << 6u;
                        while (bits != 0ull) {
                            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(bits));
                            const uint32_t idx = base + bit;
                            bv += py_ptr[idx];
                            dv += mdiag_ptr[idx];
                            bits &= bits - 1ull;
                        }
                    }
                    const uint8_t fl = (sup > half_n) ? 1u : 0u;
                    support_ptr[e] = sup;
                    flipped_ptr[e] = fl;
                    b_ep_ptr[e] = bv;
                    d_ep_ptr[e] = dv;

                    double* x_row = x_cpu_ptr + static_cast<size_t>(ce) * static_cast<size_t>(n);
                    const double one_val = (fl != 0u) ? 0.0 : 1.0;
                    const double zero_val = (fl != 0u) ? 1.0 : 0.0;
                    for (uint32_t w = 0u; w < words; ++w) {
                        uint64_t bits = row_bits[w];
                        if (w + 1u == words) bits &= last_mask;
                        const uint32_t base = w << 6u;
                        const uint32_t lim = std::min<uint32_t>(64u, n - base);
                        for (uint32_t k = 0u; k < lim; ++k) {
                            x_row[base + k] = ((bits >> k) & 1ull) ? one_val : zero_val;
                        }
                    }
                });

                double* z_cpu_dst = z_ep_ptr + static_cast<size_t>(cpu_e0) * static_cast<size_t>(n);
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                cblas_dgemm(
                    CblasRowMajor,
                    CblasNoTrans,
                    CblasNoTrans,
                    static_cast<int>(cpu_e),
                    static_cast<int>(n),
                    static_cast<int>(n),
                    1.0,
                    x_cpu_ptr,
                    static_cast<int>(n),
                    pc_ptr,
                    static_cast<int>(n),
                    0.0,
                    z_cpu_dst,
                    static_cast<int>(n)
                );
#pragma clang diagnostic pop

                dispatch_apply(static_cast<size_t>(cpu_e), dqueue, ^(size_t ce_sz) {
                    const uint32_t ce = static_cast<uint32_t>(ce_sz);
                    const uint32_t e = cpu_e0 + ce;
                    double* z_row = z_ep_ptr + static_cast<size_t>(e) * static_cast<size_t>(n);
                    MetalGrmIntDf* z_df_row =
                        z_df_ptr ? (z_df_ptr + static_cast<size_t>(e) * static_cast<size_t>(n)) : nullptr;
                    const bool fl = (flipped_ptr[e] != 0u);
                    double z_sum_acc = 0.0;
                    for (uint32_t j = 0u; j < n; ++j) {
                        double zv = z_row[j];
                        if (fl) {
                            zv = z_ones_ptr[j] - zv;
                            z_row[j] = zv;
                        }
                        z_sum_acc += zv;
                        if (z_df_row) {
                            z_df_row[j] = f64_to_df(zv);
                        }
                    }
                    z_sum_ptr[e] = z_sum_acc;
                    const uint64_t* row_bits = ep_bits + static_cast<size_t>(e) * words;
                    double a_acc = 0.0;
                    for (uint32_t w = 0u; w < words; ++w) {
                        uint64_t bits = row_bits[w];
                        if (w + 1u == words) bits &= last_mask;
                        const uint32_t base = w << 6u;
                        while (bits != 0ull) {
                            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(bits));
                            a_acc += z_row[base + bit];
                            bits &= bits - 1ull;
                        }
                    }
                    a_diag_ptr[e] = a_acc;
                });
            }

            // 2c. Wait for GPU Ozaki GEMM completion.
            if (cb != nil) {
                [cb waitUntilCompleted];
                if ([cb status] != MTLCommandBufferStatusCompleted) {
                    NSError* err = [cb error];
                    std::string msg = "Metal grm_int MPSMatrixMultiplication failed";
                    if (err != nil) {
                        msg += ": ";
                        msg += [[err localizedDescription] UTF8String];
                    }
                    write_err(err_buf, err_cap, msg);
                    return -6;
                }
            }

            const auto t_m0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (prof) g->prof_x_pc_s += std::chrono::duration<double>(t_m0 - t_g0).count();

            // 3. Parallel exact FP64 Horner reconstruction for GPU slice [0, gpu_e).
            if (gpu_e > 0u) {
                dispatch_apply(static_cast<size_t>(gpu_e), dqueue, ^(size_t le_sz) {
                    const uint32_t le = static_cast<uint32_t>(le_sz);
                    const uint32_t e = e0 + le;
                    const float* y_row = y_buf_ptr + static_cast<size_t>(le) * y_row_stride;
                    double* z_row = z_ep_ptr + static_cast<size_t>(e) * static_cast<size_t>(n);
                    MetalGrmIntDf* z_df_row =
                        z_df_ptr ? (z_df_ptr + static_cast<size_t>(e) * static_cast<size_t>(n)) : nullptr;
                    const bool fl = (flipped_ptr[e] != 0u);
                    double z_sum_acc = 0.0;
                    for (uint32_t j = 0u; j < n; ++j) {
                        double acc = static_cast<double>(y_row[static_cast<size_t>(n_slices - 1u) * n + j]);
                        for (int s = static_cast<int>(n_slices) - 2; s >= 0; --s) {
                            acc = acc * inv_2b + static_cast<double>(y_row[static_cast<size_t>(s) * n + j]);
                        }
                        double zv = acc * col_scale0_ptr[j];
                        if (fl) zv = z_ones_ptr[j] - zv;
                        z_row[j] = zv;
                        z_sum_acc += zv;
                        if (z_df_row) {
                            z_df_row[j] = f64_to_df(zv);
                        }
                    }
                    z_sum_ptr[e] = z_sum_acc;
                    const uint64_t* row_bits = ep_bits + static_cast<size_t>(e) * words;
                    double a_acc = 0.0;
                    for (uint32_t w = 0u; w < words; ++w) {
                        uint64_t bits = row_bits[w];
                        if (w + 1u == words) bits &= last_mask;
                        const uint32_t base = w << 6u;
                        while (bits != 0ull) {
                            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(bits));
                            a_acc += z_row[base + bit];
                            bits &= bits - 1ull;
                        }
                    }
                    a_diag_ptr[e] = a_acc;
                });
            }

            if (prof) {
                const auto t_m1 = std::chrono::steady_clock::now();
                g->prof_z_merge_s += std::chrono::duration<double>(t_m1 - t_m0).count();
            }
        }

        // 4. 4-cell min-cell q_cell + centered interaction FWL scoring (Metal GPU simdgroup or CPU fallback).
        const auto t_q0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const double ones_z_ones = g->ones_z_ones;
        const double py_sum = g->py_sum;
        const double d_tot = g->d_tot;
        const double inv_n = 1.0 / static_cast<double>(n);

        bool ran_gpu_qpairs = false;
        if (use_gpu_qpairs) {
            std::memcpy(
                [g->buf_ep_bits contents],
                ep_bits,
                static_cast<size_t>(ep_count) * static_cast<size_t>(words) * sizeof(uint64_t)
            );
            std::memcpy(
                [g->buf_support contents],
                support_ptr,
                static_cast<size_t>(ep_count) * sizeof(uint32_t)
            );
            std::memcpy(
                [g->buf_pairs_ij contents],
                pairs_ij,
                static_cast<size_t>(n_pairs) * 2u * sizeof(uint32_t)
            );

            id<MTLCommandBuffer> cb_q = [g->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc_q = (cb_q != nil) ? [cb_q computeCommandEncoder] : nil;
            if (cb_q != nil && enc_q != nil) {
                const uint32_t simds_per_tg = g->qpairs_simds_per_tg;
                const uint32_t smin_stride = g->qpairs_smin_stride;
                MetalGrmIntPairsParams params{
                    last_mask, n, words, ep_count, n_pairs, smin_stride, simds_per_tg
                };
                const NSUInteger tg_bytes =
                    static_cast<NSUInteger>(simds_per_tg) * static_cast<NSUInteger>(smin_stride) * sizeof(uint16_t);
                const NSUInteger n_tgs =
                    (static_cast<NSUInteger>(n_pairs) + simds_per_tg - 1u) / simds_per_tg;

                [enc_q setComputePipelineState:g->pso_score_pairs];
                [enc_q setBuffer:g->buf_pc_df offset:0 atIndex:0];
                [enc_q setBuffer:g->buf_z_df offset:0 atIndex:1];
                [enc_q setBuffer:g->buf_py_df offset:0 atIndex:2];
                [enc_q setBuffer:g->buf_mdiag_df offset:0 atIndex:3];
                [enc_q setBuffer:g->buf_zones_df offset:0 atIndex:4];
                [enc_q setBuffer:g->buf_ep_bits offset:0 atIndex:5];
                [enc_q setBuffer:g->buf_support offset:0 atIndex:6];
                [enc_q setBuffer:g->buf_pairs_ij offset:0 atIndex:7];
                [enc_q setBuffer:g->buf_pair_out offset:0 atIndex:8];
                [enc_q setBytes:&params length:sizeof(params) atIndex:9];
                [enc_q setThreadgroupMemoryLength:tg_bytes atIndex:0];
                [enc_q dispatchThreadgroups:MTLSizeMake(n_tgs, 1u, 1u)
                      threadsPerThreadgroup:MTLSizeMake(32u * simds_per_tg, 1u, 1u)];
                [enc_q endEncoding];
                [cb_q commit];
                [cb_q waitUntilCompleted];
                if ([cb_q status] == MTLCommandBufferStatusCompleted) {
                    ran_gpu_qpairs = true;
                }
            }
        }

        if (ran_gpu_qpairs) {
            const auto* red_ptr = static_cast<const MetalGrmIntPairReduced*>([g->buf_pair_out contents]);
            const size_t chunk_pairs = 512u;
            const size_t n_chunks = (static_cast<size_t>(n_pairs) + chunk_pairs - 1u) / chunk_pairs;
            dispatch_apply(n_chunks, dqueue, ^(size_t c_idx) {
                const uint32_t p_start = static_cast<uint32_t>(c_idx * chunk_pairs);
                const uint32_t p_end =
                    std::min<uint32_t>(n_pairs, p_start + static_cast<uint32_t>(chunk_pairs));
                for (uint32_t p = p_start; p < p_end; ++p) {
                    const MetalGrmIntPairReduced& r = red_ptr[p];
                    if (r.chosen > 3u) {
                        out_chisq[p] = std::nan("");
                        out_status[p] = 3u;
                        continue;
                    }
                    const uint32_t ei = pairs_ij[static_cast<size_t>(p) * 2u + 0u];
                    const uint32_t ej = pairs_ij[static_cast<size_t>(p) * 2u + 1u];
                    const uint32_t s0 = support_ptr[ei];
                    const uint32_t s1 = support_ptr[ej];
                    const double m0 = static_cast<double>(s0) * inv_n;
                    const double m1 = static_cast<double>(s1) * inv_n;
                    const double a00 = a_diag_ptr[ei];
                    const double a11 = a_diag_ptr[ej];
                    const double b0 = b_ep_ptr[ei];
                    const double b1 = b_ep_ptr[ej];
                    const double d0 = d_ep_ptr[ei];
                    const double d1 = d_ep_ptr[ej];
                    const double z_sum_0 = z_sum_ptr[ei];
                    const double z_sum_1 = z_sum_ptr[ej];

                    const double q_cell = df_to_f64(r.q_cell);
                    const double a01_lr_raw = df_to_f64(r.a01_lr);
                    const double a01_rl_raw = df_to_f64(r.a01_rl);
                    const double a01_lr = (s0 <= half_n) ? a01_lr_raw : (z_sum_1 - a01_lr_raw);
                    const double a01_rl = (s1 <= half_n) ? a01_rl_raw : (z_sum_0 - a01_rl_raw);
                    const double a01 = 0.5 * (a01_lr + a01_rl);
                    const double u0 = df_to_f64(r.u0);
                    const double u1 = df_to_f64(r.u1);
                    const double w11_z_ones = df_to_f64(r.w11_z_ones);
                    const double c11 = df_to_f64(r.c11);
                    const double d11 = df_to_f64(r.d11);

                    double q_11 = q_cell;
                    if (r.chosen == 0u) {
                        q_11 = q_cell - a00 - a11 - 2.0 * a01 + 2.0 * u0 + 2.0 * u1
                             - ones_z_ones + 2.0 * z_sum_0 + 2.0 * z_sum_1 - 2.0 * w11_z_ones;
                    } else if (r.chosen == 1u) {
                        q_11 = q_cell - a11 + 2.0 * u1;
                    } else if (r.chosen == 2u) {
                        q_11 = q_cell - a00 + 2.0 * u0;
                    }

                    const double t0 = u0 - m1 * a00 - m0 * a01 + m0 * m1 * z_sum_0;
                    const double t1 = u1 - m1 * a01 - m0 * a11 + m0 * m1 * z_sum_1;
                    const double q = q_11 - 2.0 * m1 * u0 - 2.0 * m0 * u1
                                   + 2.0 * m0 * m1 * w11_z_ones
                                   + m1 * m1 * a00
                                   + m0 * m0 * a11
                                   + 2.0 * m0 * m1 * a01
                                   - 2.0 * m0 * m1 * m1 * z_sum_0
                                   - 2.0 * m0 * m0 * m1 * z_sum_1
                                   + m0 * m0 * m1 * m1 * ones_z_ones;
                    const double c = c11 - m1 * b0 - m0 * b1 + m0 * m1 * py_sum;
                    const double interaction_reference = (1.0 - 2.0 * m0) * (1.0 - 2.0 * m1) * d11
                                                       + m1 * m1 * (1.0 - 2.0 * m0) * d0
                                                       + m0 * m0 * (1.0 - 2.0 * m1) * d1
                                                       + m0 * m0 * m1 * m1 * d_tot;

                    double chisq = std::nan("");
                    const uint8_t st = metal_grm_int_fwl_score_host(
                        a00, a11, a01, b0, b1, t0, t1, q, c,
                        interaction_reference, score_scale, &chisq
                    );
                    out_chisq[p] = chisq;
                    out_status[p] = st;
                }
            });
            if (prof) g->prof_gpu_qpairs_batches += 1u;
        } else {
            const size_t chunk_pairs = 256u;
            const size_t n_chunks = (static_cast<size_t>(n_pairs) + chunk_pairs - 1u) / chunk_pairs;
            dispatch_apply(n_chunks, dqueue, ^(size_t c_idx) {
                const uint32_t p_start = static_cast<uint32_t>(c_idx * chunk_pairs);
                const uint32_t p_end = std::min<uint32_t>(n_pairs, p_start + static_cast<uint32_t>(chunk_pairs));
                std::vector<uint32_t> active_idx;
                active_idx.reserve(n / 4u + 1u);

                auto sum_over_bits = [&](const uint64_t* rbits, const double* vec, double vec_sum, uint32_t sup) -> double {
                    if (sup <= half_n) {
                        double acc = 0.0;
                        for (uint32_t w = 0u; w < words; ++w) {
                            uint64_t sel = rbits[w];
                            if (w + 1u == words) sel &= last_mask;
                            const uint32_t base = w << 6u;
                            while (sel != 0ull) {
                                acc += vec[base + static_cast<uint32_t>(__builtin_ctzll(sel))];
                                sel &= sel - 1ull;
                            }
                        }
                        return acc;
                    } else {
                        double comp = 0.0;
                        for (uint32_t w = 0u; w < words; ++w) {
                            uint64_t sel = ~rbits[w];
                            if (w + 1u == words) sel &= last_mask;
                            const uint32_t base = w << 6u;
                            while (sel != 0ull) {
                                comp += vec[base + static_cast<uint32_t>(__builtin_ctzll(sel))];
                                sel &= sel - 1ull;
                            }
                        }
                        return vec_sum - comp;
                    }
                };

                for (uint32_t p = p_start; p < p_end; ++p) {
                    const uint32_t ei = pairs_ij[static_cast<size_t>(p) * 2u + 0u];
                    const uint32_t ej = pairs_ij[static_cast<size_t>(p) * 2u + 1u];
                    if (ei >= ep_count || ej >= ep_count) {
                        out_chisq[p] = std::nan("");
                        out_status[p] = 3u;
                        continue;
                    }
                    const uint64_t* bits_i = ep_bits + static_cast<size_t>(ei) * words;
                    const uint64_t* bits_j = ep_bits + static_cast<size_t>(ej) * words;
                    const double* zi = z_ep_ptr + static_cast<size_t>(ei) * n;
                    const double* zj = z_ep_ptr + static_cast<size_t>(ej) * n;
                    const uint32_t s0 = support_ptr[ei];
                    const uint32_t s1 = support_ptr[ej];
                    const double m0 = static_cast<double>(s0) * inv_n;
                    const double m1 = static_cast<double>(s1) * inv_n;
                    const double a00 = a_diag_ptr[ei];
                    const double a11 = a_diag_ptr[ej];
                    const double b0 = b_ep_ptr[ei];
                    const double b1 = b_ep_ptr[ej];
                    const double d0 = d_ep_ptr[ei];
                    const double d1 = d_ep_ptr[ej];
                    const double z_sum_0 = z_sum_ptr[ei];
                    const double z_sum_1 = z_sum_ptr[ej];

                    uint32_t n11 = 0u;
                    for (uint32_t w = 0u; w < words; ++w) {
                        uint64_t inter = bits_i[w] & bits_j[w];
                        if (w + 1u == words) inter &= last_mask;
                        n11 += static_cast<uint32_t>(__builtin_popcountll(inter));
                    }
                    const uint32_t counts[4] = { n + n11 - s0 - s1, s1 - n11, s0 - n11, n11 };
                    uint32_t chosen = 0u;
                    for (uint32_t c_idx = 1u; c_idx < 4u; ++c_idx) {
                        if (counts[c_idx] < counts[chosen]) chosen = c_idx;
                    }

                    active_idx.clear();
                    for (uint32_t w = 0u; w < words; ++w) {
                        const uint64_t bl = bits_i[w];
                        const uint64_t br = bits_j[w];
                        uint64_t sel = 0ull;
                        if (chosen == 0u) sel = ~(bl | br);
                        else if (chosen == 1u) sel = (~bl) & br;
                        else if (chosen == 2u) sel = bl & (~br);
                        else sel = bl & br;
                        if (w + 1u == words) sel &= last_mask;
                        const uint32_t base = w << 6u;
                        while (sel != 0ull) {
                            active_idx.push_back(base + static_cast<uint32_t>(__builtin_ctzll(sel)));
                            sel &= sel - 1ull;
                        }
                    }

                    const size_t k_cnt = active_idx.size();
                    double q_diag = 0.0;
                    double q_upper = 0.0;
                    for (size_t a = 0u; a < k_cnt; ++a) {
                        const uint32_t r = active_idx[a];
                        const double* pc_row = pc_ptr + static_cast<size_t>(r) * n;
                        q_diag += pc_row[r];
                        size_t b_i = a + 1u;
                        double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
                        for (; b_i + 3u < k_cnt; b_i += 4u) {
                            a0 += pc_row[active_idx[b_i + 0u]];
                            a1 += pc_row[active_idx[b_i + 1u]];
                            a2 += pc_row[active_idx[b_i + 2u]];
                            a3 += pc_row[active_idx[b_i + 3u]];
                        }
                        double row_upper = (a0 + a1) + (a2 + a3);
                        for (; b_i < k_cnt; ++b_i) {
                            row_upper += pc_row[active_idx[b_i]];
                        }
                        q_upper += row_upper;
                    }
                    const double q_cell = q_diag + 2.0 * q_upper;

                    const double a01_lr = sum_over_bits(bits_i, zj, z_sum_1, s0);
                    const double a01_rl = sum_over_bits(bits_j, zi, z_sum_0, s1);
                    const double a01 = 0.5 * (a01_lr + a01_rl);

                    double u0 = 0.0, u1 = 0.0, w11_z_ones = 0.0, c11 = 0.0, d11 = 0.0;
                    if (chosen == 3u) {
                        for (uint32_t s : active_idx) {
                            u0 += zi[s];
                            u1 += zj[s];
                            w11_z_ones += z_ones_ptr[s];
                            c11 += py_ptr[s];
                            d11 += mdiag_ptr[s];
                        }
                    } else {
                        for (uint32_t w = 0u; w < words; ++w) {
                            uint64_t sel = bits_i[w] & bits_j[w];
                            if (w + 1u == words) sel &= last_mask;
                            const uint32_t base = w << 6u;
                            while (sel != 0ull) {
                                const uint32_t s = base + static_cast<uint32_t>(__builtin_ctzll(sel));
                                u0 += zi[s];
                                u1 += zj[s];
                                w11_z_ones += z_ones_ptr[s];
                                c11 += py_ptr[s];
                                d11 += mdiag_ptr[s];
                                sel &= sel - 1ull;
                            }
                        }
                    }

                    double q_11 = q_cell;
                    if (chosen == 0u) {
                        q_11 = q_cell - a00 - a11 - 2.0 * a01 + 2.0 * u0 + 2.0 * u1
                             - ones_z_ones + 2.0 * z_sum_0 + 2.0 * z_sum_1 - 2.0 * w11_z_ones;
                    } else if (chosen == 1u) {
                        q_11 = q_cell - a11 + 2.0 * u1;
                    } else if (chosen == 2u) {
                        q_11 = q_cell - a00 + 2.0 * u0;
                    }

                    const double t0 = u0 - m1 * a00 - m0 * a01 + m0 * m1 * z_sum_0;
                    const double t1 = u1 - m1 * a01 - m0 * a11 + m0 * m1 * z_sum_1;
                    const double q = q_11 - 2.0 * m1 * u0 - 2.0 * m0 * u1
                                   + 2.0 * m0 * m1 * w11_z_ones
                                   + m1 * m1 * a00
                                   + m0 * m0 * a11
                                   + 2.0 * m0 * m1 * a01
                                   - 2.0 * m0 * m1 * m1 * z_sum_0
                                   - 2.0 * m0 * m0 * m1 * z_sum_1
                                   + m0 * m0 * m1 * m1 * ones_z_ones;
                    const double c = c11 - m1 * b0 - m0 * b1 + m0 * m1 * py_sum;
                    const double interaction_reference = (1.0 - 2.0 * m0) * (1.0 - 2.0 * m1) * d11
                                                       + m1 * m1 * (1.0 - 2.0 * m0) * d0
                                                       + m0 * m0 * (1.0 - 2.0 * m1) * d1
                                                       + m0 * m0 * m1 * m1 * d_tot;

                    double chisq = std::nan("");
                    const uint8_t st = metal_grm_int_fwl_score_host(
                        a00, a11, a01, b0, b1, t0, t1, q, c,
                        interaction_reference, score_scale, &chisq
                    );
                    out_chisq[p] = chisq;
                    out_status[p] = st;
                }
            });
            if (prof) g->prof_cpu_qpairs_batches += 1u;
        }

        if (prof) {
            const auto t_end = std::chrono::steady_clock::now();
            g->prof_q_pairs_s += std::chrono::duration<double>(t_end - t_q0).count();
            g->prof_total_s += std::chrono::duration<double>(t_end - t_total0).count();
            g->prof_batches += 1u;
            g->prof_endpoints += static_cast<uint64_t>(ep_count);
            g->prof_pairs += static_cast<uint64_t>(n_pairs);
        }
        return 0;
    }
}

typedef int (*JxMetalPcgProgressCallback)(void* user_data, uint32_t iters_now, double max_rel_res, uint32_t all_done);

int jx_metal_bed2bit_pcg_resident_batch(
    JxMetalBed2BitCtx* ctx,
    const JxMetalPackedMatrix* mat,
    const uint8_t* mask_rm,
    const float* b_rm,
    const float* lambdas,
    const uint32_t* n_train_arr,
    uint32_t k,
    uint32_t max_iter,
    double tol,
    double tiny,
    uint32_t step_iters,
    JxMetalPcgProgressCallback progress_cb,
    void* progress_user,
    float* out_x_rm,
    uint32_t* out_iters,
    uint8_t* out_converged,
    double* out_rel_res,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!ctx || !mat || !mask_rm || !b_rm || !lambdas || !n_train_arr ||
            !out_x_rm || !out_iters || !out_converged || !out_rel_res ||
            k == 0u || mat->m_rows == 0u || mat->n == 0u) {
            write_err(err_buf, err_cap, "invalid arguments to metal pcg_resident_batch");
            return -1;
        }
        if (!ctx->pso_pcg_acc_y_df || !ctx->pso_pcg_center_p_sum_part ||
            !ctx->pso_pcg_reduce_mean_fin || !ctx->pso_pcg_center_p_apply ||
            !ctx->pso_pcg_step_sum_u_part || !ctx->pso_pcg_step_denom_part ||
            !ctx->pso_pcg_step_finish_alpha || !ctx->pso_pcg_step_update_xr_part ||
            !ctx->pso_pcg_step_finish_beta || !ctx->pso_pcg_step_update_p) {
            write_err(err_buf, err_cap, "Metal resident PCG pipelines unavailable");
            return -2;
        }

        std::lock_guard<std::mutex> lock(ctx->staging_mu);

        const uint32_t n = mat->n;
        const uint32_t bytes_per_snp = mat->bytes_per_snp;
        const uint32_t padded_n = bytes_per_snp * 4u;
        const uint32_t k_tile = choose_k_tile(k);
        const uint32_t k_pad = (k_tile == 1u) ? 1u : round_up_u32(k, k_tile);
        const bool exact_fwd = use_metal_exact_k_fwd(k);
        const bool exact_adj = use_metal_exact_k_adj(k);
        const uint32_t partials_k = (k_tile == 1u) ? 1u : (exact_adj ? k : k_pad);

        constexpr size_t MAX_T_BYTES = 128u * 1024u * 1024u;
        const size_t row_t_bytes = static_cast<size_t>(k_pad) * sizeof(float);
        const uint32_t max_slab_rows = static_cast<uint32_t>(
            std::max<size_t>(32u, (MAX_T_BYTES / std::max<size_t>(row_t_bytes, 4u)) & ~static_cast<size_t>(31u))
        );
        const uint32_t slab_rows_cap = std::min(mat->m_rows, max_slab_rows);
        const bool multi_slab = (mat->m_rows > slab_rows_cap);

        const size_t mat_elems = static_cast<size_t>(padded_n) * static_cast<size_t>(k_pad);
        const size_t mask_bytes = std::max<size_t>(mat_elems * sizeof(uint8_t), 64u);
        const size_t vec_bytes = std::max<size_t>(mat_elems * sizeof(float), 64u);
        const size_t y_df_bytes = multi_slab ? std::max<size_t>(mat_elems * 2u * sizeof(float), 64u) : 64u;
        const size_t t_bytes = static_cast<size_t>(slab_rows_cap) * static_cast<size_t>(k_pad) * sizeof(float);
        const uint32_t max_strips = choose_n_strips(slab_rows_cap, padded_n, partials_k);
        const size_t partials_bytes = static_cast<size_t>(max_strips) * static_cast<size_t>(padded_n) * static_cast<size_t>(partials_k) * sizeof(float);

        const uint32_t s_blocks = std::max<uint32_t>(1u, std::min<uint32_t>(64u, (padded_n + 255u) / 256u));
        const size_t k_f32_bytes = std::max<size_t>(static_cast<size_t>(k_pad) * sizeof(float), 64u);
        const size_t k_df_bytes = std::max<size_t>(static_cast<size_t>(k_pad) * 2u * sizeof(float), 64u);
        const size_t k_u32_bytes = std::max<size_t>(static_cast<size_t>(k_pad) * sizeof(uint32_t), 64u);
        const size_t k_u8_bytes = std::max<size_t>(static_cast<size_t>(k_pad) * sizeof(uint8_t), 64u);
        const size_t pcg_partial_bytes = std::max<size_t>(static_cast<size_t>(k) * static_cast<size_t>(s_blocks) * 2u * sizeof(float), 64u);

        // Initial host validation and RHS norm matching Rust/CUDA step-for-step.
        std::vector<double> init_inv_n(k_pad, 0.0);
        std::vector<double> init_denom_b(k_pad, 1e-12);
        std::vector<double> init_rz_old(k_pad, 0.0);
        std::vector<double> init_rel_res(k_pad, 0.0);
        std::vector<uint8_t> init_active(k_pad, 0u);
        std::vector<uint8_t> init_converged(k_pad, 0u);

        uint32_t any_active = 0u;
        double init_max_res = 0.0;
        for (uint32_t c = 0u; c < k; ++c) {
            const uint32_t n_c = n_train_arr[c];
            init_inv_n[c] = (n_c > 0u) ? (1.0 / static_cast<double>(n_c)) : 0.0;
            double b2 = 0.0;
            for (uint32_t s = 0u; s < n; ++s) {
                const size_t idx = static_cast<size_t>(s) * static_cast<size_t>(k) + c;
                if (mask_rm[idx] != 0u) {
                    const double bv = static_cast<double>(b_rm[idx]);
                    b2 += bv * bv;
                }
            }
            const double bnorm = std::sqrt(b2);
            if (!std::isfinite(bnorm)) {
                write_err(err_buf, err_cap, "PCG invalid RHS norm");
                return -3;
            }
            const double denom_b = (bnorm > 1e-12) ? bnorm : 1e-12;
            const double rel_res = std::max(bnorm / denom_b, 0.0);
            init_denom_b[c] = denom_b;
            init_rz_old[c] = b2;
            init_rel_res[c] = rel_res;
            if (rel_res > init_max_res) init_max_res = rel_res;
            if (n_c == 0u || max_iter == 0u) {
                init_converged[c] = (n_c == 0u) ? 1u : 0u;
                init_active[c] = 0u;
            } else if (std::isfinite(rel_res) && rel_res <= tol) {
                init_converged[c] = 1u;
                init_active[c] = 0u;
            } else {
                init_active[c] = 1u;
                any_active = 1u;
            }
        }

        if (progress_cb != nullptr) {
            if (progress_cb(progress_user, 0u, init_max_res, any_active == 0u ? 1u : 0u) != 0) {
                write_err(err_buf, err_cap, "PCG cancelled by progress callback");
                return -8;
            }
        }
        if (any_active == 0u) {
            std::memset(out_x_rm, 0, static_cast<size_t>(n) * static_cast<size_t>(k) * sizeof(float));
            for (uint32_t c = 0u; c < k; ++c) {
                out_iters[c] = 0u;
                out_converged[c] = init_converged[c];
                out_rel_res[c] = init_rel_res[c];
            }
            return 0;
        }

        if (!ensure_shared_buffer(ctx->device, ctx->buf_v, ctx->cap_v, vec_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_t, ctx->cap_t, t_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_partials, ctx->cap_partials, partials_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_y, ctx->cap_y, vec_bytes, err_buf, err_cap)) {
            return -4;
        }

        auto make_shared = [&](size_t bytes) -> id<MTLBuffer> {
            id<MTLBuffer> b = [ctx->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (b == nil) {
                write_err(err_buf, err_cap, "Failed to allocate Metal shared buffer for resident PCG");
            }
            return b;
        };
        id<MTLBuffer> buf_mask = make_shared(mask_bytes);
        id<MTLBuffer> buf_x = make_shared(vec_bytes);
        id<MTLBuffer> buf_r = make_shared(vec_bytes);
        id<MTLBuffer> buf_p = make_shared(vec_bytes);
        id<MTLBuffer> buf_y_df = make_shared(y_df_bytes);
        id<MTLBuffer> buf_lambdas = make_shared(k_f32_bytes);
        id<MTLBuffer> buf_inv_n = make_shared(k_df_bytes);
        id<MTLBuffer> buf_denom_b = make_shared(k_df_bytes);
        id<MTLBuffer> buf_rz_old = make_shared(k_df_bytes);
        id<MTLBuffer> buf_rel_res = make_shared(k_df_bytes);
        id<MTLBuffer> buf_iters = make_shared(k_u32_bytes);
        id<MTLBuffer> buf_active = make_shared(k_u8_bytes);
        id<MTLBuffer> buf_converged = make_shared(k_u8_bytes);
        id<MTLBuffer> buf_partial_df = make_shared(pcg_partial_bytes);
        id<MTLBuffer> buf_mean = make_shared(k_f32_bytes);
        id<MTLBuffer> buf_step_scalar = make_shared(k_f32_bytes);
        id<MTLBuffer> buf_step_ok = make_shared(k_u8_bytes);
        if (!buf_mask || !buf_x || !buf_r || !buf_p || !buf_y_df || !buf_lambdas ||
            !buf_inv_n || !buf_denom_b || !buf_rz_old || !buf_rel_res || !buf_iters ||
            !buf_active || !buf_converged || !buf_partial_df || !buf_mean ||
            !buf_step_scalar || !buf_step_ok) {
            return -4;
        }

        // Initialize shared buffers in-place (zero extra CPU-GPU copy on Apple Silicon).
        uint8_t* p_mask = static_cast<uint8_t*>([buf_mask contents]);
        float* p_x = static_cast<float*>([buf_x contents]);
        float* p_r = static_cast<float*>([buf_r contents]);
        float* p_p = static_cast<float*>([buf_p contents]);
        float* p_q = static_cast<float*>([ctx->buf_v contents]);
        std::memset(p_mask, 0, mat_elems * sizeof(uint8_t));
        std::memset(p_x, 0, mat_elems * sizeof(float));
        std::memset(p_r, 0, mat_elems * sizeof(float));
        std::memset(p_p, 0, mat_elems * sizeof(float));
        std::memset(p_q, 0, mat_elems * sizeof(float));

        for (uint32_t s = 0u; s < n; ++s) {
            const size_t src_off = static_cast<size_t>(s) * static_cast<size_t>(k);
            const size_t dst_off = static_cast<size_t>(s) * static_cast<size_t>(k_pad);
            for (uint32_t c = 0u; c < k; ++c) {
                const uint8_t m_bit = (mask_rm[src_off + c] != 0u) ? 1u : 0u;
                p_mask[dst_off + c] = m_bit;
                const float bv = m_bit ? b_rm[src_off + c] : 0.0f;
                p_r[dst_off + c] = bv;
                p_p[dst_off + c] = bv;
            }
        }

        float* p_lam = static_cast<float*>([buf_lambdas contents]);
        float* p_inv_n = static_cast<float*>([buf_inv_n contents]);
        float* p_denom_b = static_cast<float*>([buf_denom_b contents]);
        float* p_rz_old = static_cast<float*>([buf_rz_old contents]);
        float* p_rel_res = static_cast<float*>([buf_rel_res contents]);
        uint32_t* p_iters = static_cast<uint32_t*>([buf_iters contents]);
        uint8_t* p_active = static_cast<uint8_t*>([buf_active contents]);
        uint8_t* p_conv = static_cast<uint8_t*>([buf_converged contents]);
        std::memset(p_lam, 0, k_f32_bytes);
        std::memset(p_inv_n, 0, k_df_bytes);
        std::memset(p_denom_b, 0, k_df_bytes);
        std::memset(p_rz_old, 0, k_df_bytes);
        std::memset(p_rel_res, 0, k_df_bytes);
        std::memset(p_iters, 0, k_u32_bytes);
        std::memset(p_active, 0, k_u8_bytes);
        std::memset(p_conv, 0, k_u8_bytes);

        for (uint32_t c = 0u; c < k; ++c) {
            p_lam[c] = lambdas[c];
            metal_double_to_df(init_inv_n[c], p_inv_n[2u * c], p_inv_n[2u * c + 1u]);
            metal_double_to_df(init_denom_b[c], p_denom_b[2u * c], p_denom_b[2u * c + 1u]);
            metal_double_to_df(init_rz_old[c], p_rz_old[2u * c], p_rz_old[2u * c + 1u]);
            metal_double_to_df(init_rel_res[c], p_rel_res[2u * c], p_rel_res[2u * c + 1u]);
            p_active[c] = init_active[c];
            p_conv[c] = init_converged[c];
        }

        const double tiny_clamped = (tiny > 0.0 && tiny < 1e-37) ? 1e-37 : tiny;
        MetalPcgParams pcg_params{};
        pcg_params.n = n;
        pcg_params.padded_n = padded_n;
        pcg_params.k = k;
        pcg_params.k_pad = k_pad;
        pcg_params.s_blocks = s_blocks;
        pcg_params.cur_iter = 0u;
        pcg_params.is_first_slab = 1u;
        pcg_params.is_last_slab = 1u;
        metal_double_to_df(tol, pcg_params.tol_hi, pcg_params.tol_lo);
        metal_double_to_df(tiny_clamped, pcg_params.tiny_hi, pcg_params.tiny_lo);

        auto encode_ztz_stages = [&](id<MTLComputeCommandEncoder> enc) {
            for (uint32_t slab_start = 0u; slab_start < mat->m_rows; slab_start += slab_rows_cap) {
                const uint32_t cur_m = std::min(slab_rows_cap, mat->m_rows - slab_start);
                const uint32_t n_strips = choose_n_strips(cur_m, padded_n, partials_k);
                const uint32_t strip_rows = (cur_m + n_strips - 1u) / n_strips;
                BedGemmParams gp{};
                gp.M = cur_m;
                gp.N = n;
                gp.bytes_per_snp = bytes_per_snp;
                gp.padded_n = padded_n;
                gp.K = k;
                gp.K_pad = k_pad;
                gp.K_out_stride = k_pad;
                gp.use_row_indices = mat->use_row_indices;
                gp.n_strips = n_strips;
                gp.strip_rows = strip_rows;
                const NSUInteger packed_off = mat->use_row_indices
                    ? 0u
                    : static_cast<NSUInteger>(slab_start) * static_cast<NSUInteger>(bytes_per_snp);
                const NSUInteger luts_off = static_cast<NSUInteger>(slab_start) * 4u * sizeof(float);
                const NSUInteger ridx_off = mat->use_row_indices
                    ? static_cast<NSUInteger>(slab_start) * sizeof(uint32_t)
                    : 0u;

                // Stage 1: T = Z * V
                if (k_tile == 1u) {
                    [enc setComputePipelineState:ctx->pso_gemv_k1];
                    [enc setBuffer:mat->buf_packed offset:packed_off atIndex:0];
                    [enc setBuffer:mat->buf_luts offset:luts_off atIndex:1];
                    [enc setBuffer:ctx->buf_v offset:0 atIndex:2];
                    [enc setBuffer:ctx->buf_t offset:0 atIndex:3];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    [enc setBuffer:mat->buf_row_idx offset:ridx_off atIndex:5];
                    constexpr NSUInteger simds_per_tg = 4;
                    [enc dispatchThreadgroups:MTLSizeMake((cur_m + simds_per_tg - 1u) / simds_per_tg, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32 * simds_per_tg, 1, 1)];
                } else if (exact_fwd) {
                    encode_metal_fwd_exact_k(
                        ctx, enc, mat->buf_packed, packed_off, mat->buf_luts, luts_off,
                        ctx->buf_v, ctx->buf_partials, ctx->buf_t, mat->buf_row_idx, ridx_off, gp
                    );
                } else {
                    id<MTLComputePipelineState> pso_fwd =
                        (k_tile == 8u) ? ctx->pso_fwd_sg8
                        : (k_tile == 16u) ? ctx->pso_fwd_sg16
                        : ctx->pso_fwd_sg32;
                    [enc setComputePipelineState:pso_fwd];
                    [enc setBuffer:mat->buf_packed offset:packed_off atIndex:0];
                    [enc setBuffer:mat->buf_luts offset:luts_off atIndex:1];
                    [enc setBuffer:ctx->buf_v offset:0 atIndex:2];
                    [enc setBuffer:ctx->buf_t offset:0 atIndex:3];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    [enc setBuffer:mat->buf_row_idx offset:ridx_off atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(k_pad / k_tile, (cur_m + 31u) / 32u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                // Stage 2: partials = Z^T * T
                if (k_tile == 1u) {
                    [enc setComputePipelineState:ctx->pso_zt_k1];
                    [enc setBuffer:mat->buf_packed offset:packed_off atIndex:0];
                    [enc setBuffer:mat->buf_luts offset:luts_off atIndex:1];
                    [enc setBuffer:ctx->buf_t offset:0 atIndex:2];
                    [enc setBuffer:ctx->buf_partials offset:0 atIndex:3];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    [enc setBuffer:mat->buf_row_idx offset:ridx_off atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((bytes_per_snp + 63u) / 64u, n_strips, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else if (exact_adj) {
                    encode_metal_adj_exact_k(
                        ctx, enc, mat->buf_packed, packed_off, mat->buf_luts, luts_off,
                        ctx->buf_t, ctx->buf_partials, mat->buf_row_idx, ridx_off, gp
                    );
                } else {
                    id<MTLComputePipelineState> pso_zt =
                        (k_tile == 8u) ? ctx->pso_zt_sg8
                        : (k_tile == 16u) ? ctx->pso_zt_sg16
                        : ctx->pso_zt_sg32;
                    [enc setComputePipelineState:pso_zt];
                    [enc setBuffer:mat->buf_packed offset:packed_off atIndex:0];
                    [enc setBuffer:mat->buf_luts offset:luts_off atIndex:1];
                    [enc setBuffer:ctx->buf_t offset:0 atIndex:2];
                    [enc setBuffer:ctx->buf_partials offset:0 atIndex:3];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    [enc setBuffer:mat->buf_row_idx offset:ridx_off atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((bytes_per_snp + 7u) / 8u, n_strips, k_pad / k_tile)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                // Stage 3: reduce partials -> ctx->buf_y
                if (k_tile == 1u) {
                    [enc setComputePipelineState:ctx->pso_red_k1];
                    [enc setBuffer:ctx->buf_partials offset:0 atIndex:0];
                    [enc setBuffer:ctx->buf_y offset:0 atIndex:1];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake((bytes_per_snp + 63u) / 64u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else if (exact_adj) {
                    encode_metal_red_exact_k(ctx, enc, ctx->buf_partials, ctx->buf_y, gp);
                } else {
                    [enc setComputePipelineState:ctx->pso_red_rm];
                    [enc setBuffer:ctx->buf_partials offset:0 atIndex:0];
                    [enc setBuffer:ctx->buf_y offset:0 atIndex:1];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:2];
                    const NSUInteger tg_x = std::min<NSUInteger>(k_pad, 32u);
                    const NSUInteger tg_y = 8u;
                    [enc dispatchThreadgroups:MTLSizeMake((k_pad + tg_x - 1u) / tg_x, (padded_n + tg_y - 1u) / tg_y, 1)
                        threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, 1)];
                }
                if (multi_slab) {
                    MetalPcgParams acc_p = pcg_params;
                    acc_p.is_first_slab = (slab_start == 0u) ? 1u : 0u;
                    acc_p.is_last_slab = (slab_start + cur_m >= mat->m_rows) ? 1u : 0u;
                    [enc setComputePipelineState:ctx->pso_pcg_acc_y_df];
                    [enc setBuffer:ctx->buf_y offset:0 atIndex:0];
                    [enc setBuffer:buf_y_df offset:0 atIndex:1];
                    [enc setBytes:&acc_p length:sizeof(acc_p) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(s_blocks, k, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
        };

        const uint32_t report_every = std::max<uint32_t>(1u, step_iters);
        // On unified memory, checking p_active between command buffers is zero-copy.
        // When a single ZtZ pass reads >= 16 MiB of packed genotypes, run 1 iter per
        // command buffer to avoid wasting 1..(step_iters-1) full ZtZ passes on zero q
        // after convergence, while preserving progress_cb cadence.
        const uint64_t packed_pass_bytes =
            static_cast<uint64_t>(mat->m_rows) * static_cast<uint64_t>(bytes_per_snp);
        const uint32_t chunk_steps = (packed_pass_bytes >= (16ull * 1024ull * 1024ull))
            ? 1u
            : report_every;
        uint32_t it = 0u;
        while (it < max_iter) {
            const uint32_t run_steps = std::min<uint32_t>(chunk_steps, max_iter - it);
            id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
            if (cmd == nil) {
                write_err(err_buf, err_cap, "Metal failed to create command buffer for pcg_resident_batch");
                return -5;
            }
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (enc == nil) {
                write_err(err_buf, err_cap, "Metal failed to create compute encoder for pcg_resident_batch");
                return -6;
            }
            for (uint32_t s = 0u; s < run_steps; ++s) {
                pcg_params.cur_iter = it + s + 1u;

                // 1. Center p -> q (ctx->buf_v)
                [enc setComputePipelineState:ctx->pso_pcg_center_p_sum_part];
                [enc setBuffer:buf_mask offset:0 atIndex:0];
                [enc setBuffer:buf_p offset:0 atIndex:1];
                [enc setBuffer:buf_active offset:0 atIndex:2];
                [enc setBuffer:buf_partial_df offset:0 atIndex:3];
                [enc setBytes:&pcg_params length:sizeof(pcg_params) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(s_blocks, k, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:ctx->pso_pcg_reduce_mean_fin];
                [enc setBuffer:buf_partial_df offset:0 atIndex:0];
                [enc setBuffer:buf_inv_n offset:0 atIndex:1];
                [enc setBuffer:buf_active offset:0 atIndex:2];
                [enc setBuffer:buf_mean offset:0 atIndex:3];
                [enc setBytes:&pcg_params length:sizeof(pcg_params) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(k, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                [enc setComputePipelineState:ctx->pso_pcg_center_p_apply];
                [enc setBuffer:buf_mask offset:0 atIndex:0];
                [enc setBuffer:buf_p offset:0 atIndex:1];
                [enc setBuffer:buf_mean offset:0 atIndex:2];
                [enc setBuffer:buf_active offset:0 atIndex:3];
                [enc setBuffer:ctx->buf_v offset:0 atIndex:4];
                [enc setBytes:&pcg_params length:sizeof(pcg_params) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(s_blocks, k, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // 2. y = Z^T (Z * q)
                encode_ztz_stages(enc);

                // 3. mean_u = mean(y[mask])
                [enc setComputePipelineState:ctx->pso_pcg_step_sum_u_part];
                [enc setBuffer:buf_mask offset:0 atIndex:0];
                [enc setBuffer:ctx->buf_y offset:0 atIndex:1];
                [enc setBuffer:buf_active offset:0 atIndex:2];
                [enc setBuffer:buf_partial_df offset:0 atIndex:3];
                [enc setBytes:&pcg_params length:sizeof(pcg_params) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(s_blocks, k, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:ctx->pso_pcg_reduce_mean_fin];
                [enc setBuffer:buf_partial_df offset:0 atIndex:0];
                [enc setBuffer:buf_inv_n offset:0 atIndex:1];
                [enc setBuffer:buf_active offset:0 atIndex:2];
                [enc setBuffer:buf_mean offset:0 atIndex:3];
                [enc setBytes:&pcg_params length:sizeof(pcg_params) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(k, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                // 4. denom = <p, Ap> and alpha = rz_old / denom
                [enc setComputePipelineState:ctx->pso_pcg_step_denom_part];
                [enc setBuffer:buf_mask offset:0 atIndex:0];
                [enc setBuffer:ctx->buf_y offset:0 atIndex:1];
                [enc setBuffer:buf_p offset:0 atIndex:2];
                [enc setBuffer:buf_lambdas offset:0 atIndex:3];
                [enc setBuffer:buf_mean offset:0 atIndex:4];
                [enc setBuffer:buf_active offset:0 atIndex:5];
                [enc setBuffer:buf_partial_df offset:0 atIndex:6];
                [enc setBytes:&pcg_params length:sizeof(pcg_params) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(s_blocks, k, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:ctx->pso_pcg_step_finish_alpha];
                [enc setBuffer:buf_partial_df offset:0 atIndex:0];
                [enc setBuffer:buf_rz_old offset:0 atIndex:1];
                [enc setBuffer:buf_active offset:0 atIndex:2];
                [enc setBuffer:buf_step_scalar offset:0 atIndex:3];
                [enc setBuffer:buf_step_ok offset:0 atIndex:4];
                [enc setBytes:&pcg_params length:sizeof(pcg_params) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(k, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                // 5. Update x, r and compute rz_new
                [enc setComputePipelineState:ctx->pso_pcg_step_update_xr_part];
                [enc setBuffer:buf_mask offset:0 atIndex:0];
                [enc setBuffer:ctx->buf_y offset:0 atIndex:1];
                [enc setBuffer:buf_p offset:0 atIndex:2];
                [enc setBuffer:buf_lambdas offset:0 atIndex:3];
                [enc setBuffer:buf_mean offset:0 atIndex:4];
                [enc setBuffer:buf_step_scalar offset:0 atIndex:5];
                [enc setBuffer:buf_step_ok offset:0 atIndex:6];
                [enc setBuffer:buf_x offset:0 atIndex:7];
                [enc setBuffer:buf_r offset:0 atIndex:8];
                [enc setBuffer:buf_partial_df offset:0 atIndex:9];
                [enc setBytes:&pcg_params length:sizeof(pcg_params) atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(s_blocks, k, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // 6. Convergence check & beta
                [enc setComputePipelineState:ctx->pso_pcg_step_finish_beta];
                [enc setBuffer:buf_partial_df offset:0 atIndex:0];
                [enc setBuffer:buf_denom_b offset:0 atIndex:1];
                [enc setBuffer:buf_rz_old offset:0 atIndex:2];
                [enc setBuffer:buf_rel_res offset:0 atIndex:3];
                [enc setBuffer:buf_iters offset:0 atIndex:4];
                [enc setBuffer:buf_active offset:0 atIndex:5];
                [enc setBuffer:buf_converged offset:0 atIndex:6];
                [enc setBuffer:buf_step_scalar offset:0 atIndex:7];
                [enc setBuffer:buf_step_ok offset:0 atIndex:8];
                [enc setBytes:&pcg_params length:sizeof(pcg_params) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(k, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                // 7. Update p = r + beta * p
                [enc setComputePipelineState:ctx->pso_pcg_step_update_p];
                [enc setBuffer:buf_mask offset:0 atIndex:0];
                [enc setBuffer:buf_r offset:0 atIndex:1];
                [enc setBuffer:buf_step_scalar offset:0 atIndex:2];
                [enc setBuffer:buf_step_ok offset:0 atIndex:3];
                [enc setBuffer:buf_p offset:0 atIndex:4];
                [enc setBytes:&pcg_params length:sizeof(pcg_params) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(s_blocks, k, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) {
                NSString* msg = cmd.error ? [cmd.error localizedDescription] : @"Metal pcg_resident_batch command buffer failed";
                write_err(err_buf, err_cap, [msg UTF8String]);
                return -7;
            }

            it += run_steps;
            uint32_t still_active = 0u;
            double cur_max_res = 0.0;
            for (uint32_t c = 0u; c < k; ++c) {
                const double r_c = metal_df_to_double(p_rel_res[2u * c], p_rel_res[2u * c + 1u]);
                if (p_active[c] != 0u) {
                    still_active = 1u;
                    if (r_c > cur_max_res) cur_max_res = r_c;
                }
            }
            if (still_active == 0u) {
                for (uint32_t c = 0u; c < k; ++c) {
                    const double r_c = metal_df_to_double(p_rel_res[2u * c], p_rel_res[2u * c + 1u]);
                    if (r_c > cur_max_res) cur_max_res = r_c;
                }
            }
            const bool should_report = (still_active == 0u) || (it >= max_iter) || ((it % report_every) == 0u);
            if (progress_cb != nullptr && should_report) {
                if (progress_cb(progress_user, it, cur_max_res, still_active == 0u ? 1u : 0u) != 0) {
                    write_err(err_buf, err_cap, "PCG cancelled by progress callback");
                    return -8;
                }
            }
            if (still_active == 0u) {
                break;
            }
        }

        // Unpack final x(n, k) from zero-padded [padded_n, k_pad] shared buffer.
        for (uint32_t s = 0u; s < n; ++s) {
            const float* src = p_x + static_cast<size_t>(s) * static_cast<size_t>(k_pad);
            float* dst = out_x_rm + static_cast<size_t>(s) * static_cast<size_t>(k);
            std::memcpy(dst, src, static_cast<size_t>(k) * sizeof(float));
        }
        for (uint32_t c = 0u; c < k; ++c) {
            out_iters[c] = p_iters[c];
            out_converged[c] = p_conv[c];
            out_rel_res[c] = metal_df_to_double(p_rel_res[2u * c], p_rel_res[2u * c + 1u]);
        }
        return 0;
    }
}

int jx_metal_bed2bit_imp_em_hmm_batch(
    JxMetalBed2BitCtx* ctx,
    const uint64_t* packed_mismatches,
    size_t packed_words_len,
    const ImpEmTrackDesc* tracks,
    uint32_t track_count,
    const float* recomb_prob,
    const float* genetic_dist_cm,
    uint32_t marker_count,
    float error_prob,
    float match_prob,
    double* out_stats_f64,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx) {
        write_err(err_buf, err_cap, "Null Metal context for imp_em_hmm_batch");
        return -1;
    }
    if (track_count == 0u) {
        return 0;
    }
    if (!packed_mismatches || !tracks || !recomb_prob || !genetic_dist_cm || !out_stats_f64 ||
        marker_count == 0u || packed_words_len == 0u) {
        write_err(err_buf, err_cap, "Invalid arguments to imp_em_hmm_batch");
        return -2;
    }
    if (!(error_prob > 0.0f) || !(match_prob > 0.0f)) {
        write_err(err_buf, err_cap, "Non-positive emission probabilities in imp_em_hmm_batch");
        return -2;
    }
    if (ctx->pso_imp_em_hmm_batch == nil) {
        write_err(err_buf, err_cap, "Metal imp_em_hmm_batch pipeline unavailable");
        return -3;
    }

    const uint32_t n_blocks = (marker_count + 127u) / 128u;
    const uint32_t block_len = std::min<uint32_t>(128u, marker_count);
    uint64_t total_ckpt_floats = 0ull;
    uint64_t total_scratch_floats = 0ull;
    uint32_t max_states = 0u;
    std::vector<ImpEmTrackDesc> staged_tracks(track_count);
    for (uint32_t t = 0u; t < track_count; ++t) {
        const uint32_t s = tracks[t].state_count;
        if (s < 2u || s > 1024u) {
            write_err(err_buf, err_cap, "imp_em_hmm_batch track state_count out of [2, 1024]");
            return -2;
        }
        if (s > max_states) max_states = s;
        const uint64_t bits_needed = static_cast<uint64_t>(s) * static_cast<uint64_t>(marker_count);
        const uint64_t words_needed = (bits_needed + 63ull) >> 6;
        if (tracks[t].words_offset > packed_words_len ||
            words_needed > packed_words_len - tracks[t].words_offset) {
            write_err(err_buf, err_cap, "imp_em_hmm_batch packed_mismatches bounds exceeded");
            return -2;
        }
        staged_tracks[t].words_offset = tracks[t].words_offset;
        staged_tracks[t].ckpt_offset = total_ckpt_floats;
        staged_tracks[t].scratch_offset = total_scratch_floats;
        staged_tracks[t].state_count = s;
        staged_tracks[t].state_major = tracks[t].state_major ? 1u : 0u;
        total_ckpt_floats += static_cast<uint64_t>(n_blocks) * static_cast<uint64_t>(s);
        total_scratch_floats += static_cast<uint64_t>(block_len) * static_cast<uint64_t>(s);
    }

    const size_t packed_bytes = packed_words_len * sizeof(uint64_t);
    const size_t tracks_bytes = static_cast<size_t>(track_count) * sizeof(ImpEmTrackDesc);
    const size_t marker_bytes = static_cast<size_t>(marker_count) * sizeof(float);
    const size_t ckpt_fwd_bytes = static_cast<size_t>(total_ckpt_floats) * sizeof(float);
    const size_t ckpt_sum_bytes =
        static_cast<size_t>(track_count) * static_cast<size_t>(n_blocks) * sizeof(float);
    const size_t scratch_fwd_bytes = static_cast<size_t>(total_scratch_floats) * sizeof(float);
    const size_t out_bytes = static_cast<size_t>(track_count) * 3u * 2u * sizeof(float);

    @autoreleasepool {
        std::lock_guard<std::mutex> lock(ctx->staging_mu);
        if (!ensure_shared_buffer(ctx->device, ctx->buf_imp_em_packed, ctx->cap_imp_em_packed, packed_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_imp_em_tracks, ctx->cap_imp_em_tracks, tracks_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_imp_em_recomb, ctx->cap_imp_em_recomb, marker_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_imp_em_dist, ctx->cap_imp_em_dist, marker_bytes, err_buf, err_cap) ||
            !ensure_private_buffer(ctx->device, ctx->buf_imp_em_ckpt_fwd, ctx->cap_imp_em_ckpt_fwd, ckpt_fwd_bytes, err_buf, err_cap) ||
            !ensure_private_buffer(ctx->device, ctx->buf_imp_em_ckpt_sum, ctx->cap_imp_em_ckpt_sum, ckpt_sum_bytes, err_buf, err_cap) ||
            !ensure_private_buffer(ctx->device, ctx->buf_imp_em_scratch_fwd, ctx->cap_imp_em_scratch_fwd, scratch_fwd_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_imp_em_out, ctx->cap_imp_em_out, out_bytes, err_buf, err_cap)) {
            return -4;
        }

        std::memcpy([ctx->buf_imp_em_packed contents], packed_mismatches, packed_bytes);
        std::memcpy([ctx->buf_imp_em_tracks contents], staged_tracks.data(), tracks_bytes);
        std::memcpy([ctx->buf_imp_em_recomb contents], recomb_prob, marker_bytes);
        std::memcpy([ctx->buf_imp_em_dist contents], genetic_dist_cm, marker_bytes);

        struct MetalImpEmHmmParamsHost {
            uint32_t track_count;
            uint32_t marker_count;
            uint32_t n_blocks;
            uint32_t _pad0;
            float error_prob;
            float match_prob;
            float _pad1;
            float _pad2;
        };
        MetalImpEmHmmParamsHost params{};
        params.track_count = track_count;
        params.marker_count = marker_count;
        params.n_blocks = n_blocks;
        params.error_prob = error_prob;
        params.match_prob = match_prob;

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            write_err(err_buf, err_cap, "Metal failed to create command buffer for imp_em_hmm_batch");
            return -5;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            write_err(err_buf, err_cap, "Metal failed to create compute encoder for imp_em_hmm_batch");
            return -5;
        }
        uint32_t override_threads = 0u;
        if (const char* env_t = std::getenv("JANUSX_IMP_EM_THREADS")) {
            const int parsed = std::atoi(env_t);
            if (parsed == 32 || parsed == 64 || parsed == 128) {
                override_threads = static_cast<uint32_t>(parsed);
            }
        }
        const bool can_32 = (max_states <= 288u &&
            ctx->pso_imp_em_hmm_batch_t32_k9 != nil &&
            [ctx->pso_imp_em_hmm_batch_t32_k9 threadExecutionWidth] >= 32u);
        const bool can_64 = (max_states <= 320u &&
            ctx->pso_imp_em_hmm_batch_t64_k5 != nil);
        bool use_32 = false;
        bool use_64 = false;
        if (override_threads == 0u) {
            use_32 = (track_count >= 128u && can_32);
            use_64 = (!use_32 && track_count >= 64u && can_64);
        } else {
            use_32 = (override_threads == 32u && can_32);
            use_64 = (override_threads == 64u && can_64);
        }
        id<MTLComputePipelineState> batch_pso = ctx->pso_imp_em_hmm_batch;
        uint32_t em_threads = 128u;
        if (use_32) {
            batch_pso = ctx->pso_imp_em_hmm_batch_t32_k9;
            em_threads = 32u;
        } else if (use_64) {
            batch_pso = ctx->pso_imp_em_hmm_batch_t64_k5;
            em_threads = 64u;
        } else if (max_states <= 384u && ctx->pso_imp_em_hmm_batch_k3 != nil) {
            batch_pso = ctx->pso_imp_em_hmm_batch_k3;
        } else if (max_states <= 512u && ctx->pso_imp_em_hmm_batch_k4 != nil) {
            batch_pso = ctx->pso_imp_em_hmm_batch_k4;
        }
        [enc setComputePipelineState:batch_pso];
        [enc setBuffer:ctx->buf_imp_em_packed offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_imp_em_tracks offset:0 atIndex:1];
        [enc setBuffer:ctx->buf_imp_em_recomb offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_imp_em_dist offset:0 atIndex:3];
        [enc setBuffer:ctx->buf_imp_em_ckpt_fwd offset:0 atIndex:4];
        [enc setBuffer:ctx->buf_imp_em_ckpt_sum offset:0 atIndex:5];
        [enc setBuffer:ctx->buf_imp_em_scratch_fwd offset:0 atIndex:6];
        [enc setBuffer:ctx->buf_imp_em_out offset:0 atIndex:7];
        [enc setBytes:&params length:sizeof(params) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(track_count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(em_threads, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            NSError* cb_err = [cb error];
            const char* msg = cb_err ? [[cb_err localizedDescription] UTF8String] : "Metal command buffer failed";
            write_err(err_buf, err_cap, msg ? msg : "Metal command buffer failed");
            return -6;
        }

        const float* out_df = static_cast<const float*>([ctx->buf_imp_em_out contents]);
        for (uint32_t t = 0u; t < track_count; ++t) {
            const size_t base = static_cast<size_t>(t) * 6u;
            out_stats_f64[static_cast<size_t>(t) * 3u + 0u] =
                metal_df_to_double(out_df[base + 0u], out_df[base + 1u]);
            out_stats_f64[static_cast<size_t>(t) * 3u + 1u] =
                metal_df_to_double(out_df[base + 2u], out_df[base + 3u]);
            out_stats_f64[static_cast<size_t>(t) * 3u + 2u] =
                metal_df_to_double(out_df[base + 4u], out_df[base + 5u]);
        }
        return 0;
    }
}

int jx_metal_bed2bit_imp_em_hmm_tiled_batch(
    JxMetalBed2BitCtx* ctx,
    const uint64_t* packed_mismatches,
    size_t packed_words_len,
    const ImpEmTrackDesc* tracks,
    uint32_t track_count,
    const float* recomb_prob,
    const float* genetic_dist_cm,
    uint32_t marker_count,
    uint32_t tile_halo,
    float error_prob,
    float match_prob,
    double* out_stats_f64,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx) {
        write_err(err_buf, err_cap, "Null Metal context for imp_em_hmm_tiled_batch");
        return -1;
    }
    if (track_count == 0u) {
        return 0;
    }
    if (!packed_mismatches || !tracks || !recomb_prob || !genetic_dist_cm || !out_stats_f64 ||
        marker_count == 0u || packed_words_len == 0u) {
        write_err(err_buf, err_cap, "Invalid arguments to imp_em_hmm_tiled_batch");
        return -2;
    }
    if (tile_halo > 512u) {
        write_err(err_buf, err_cap, "tile_halo exceeds maximum 512 in imp_em_hmm_tiled_batch");
        return -2;
    }
    if (!(error_prob > 0.0f) || !(match_prob > 0.0f)) {
        write_err(err_buf, err_cap, "Non-positive emission probabilities in imp_em_hmm_tiled_batch");
        return -2;
    }
    if (ctx->pso_imp_em_hmm_tiled_batch == nil) {
        write_err(err_buf, err_cap, "Metal imp_em_hmm_tiled_batch pipeline unavailable");
        return -3;
    }

    const uint32_t n_tiles = (marker_count + 255u) / 256u;
    uint64_t total_ckpt_floats = 0ull;
    uint64_t total_scratch_floats = 0ull;
    uint32_t max_states = 0u;
    std::vector<ImpEmTrackDesc> staged_tracks(track_count);
    for (uint32_t t = 0u; t < track_count; ++t) {
        const uint32_t s = tracks[t].state_count;
        if (s < 2u || s > 1024u) {
            write_err(err_buf, err_cap, "imp_em_hmm_tiled_batch track state_count out of [2, 1024]");
            return -2;
        }
        if (s > max_states) max_states = s;
        const uint64_t bits_needed = static_cast<uint64_t>(s) * static_cast<uint64_t>(marker_count);
        const uint64_t words_needed = (bits_needed + 63ull) >> 6;
        if (tracks[t].words_offset > packed_words_len ||
            words_needed > packed_words_len - tracks[t].words_offset) {
            write_err(err_buf, err_cap, "imp_em_hmm_tiled_batch packed_mismatches bounds exceeded");
            return -2;
        }
        staged_tracks[t].words_offset = tracks[t].words_offset;
        staged_tracks[t].ckpt_offset = total_ckpt_floats;
        staged_tracks[t].scratch_offset = total_scratch_floats;
        staged_tracks[t].state_count = s;
        staged_tracks[t].state_major = tracks[t].state_major ? 1u : 0u;
        total_ckpt_floats += static_cast<uint64_t>(n_tiles) * 8ull * static_cast<uint64_t>(s);
        total_scratch_floats += static_cast<uint64_t>(n_tiles) * 32ull * static_cast<uint64_t>(s);
    }

    const size_t packed_bytes = packed_words_len * sizeof(uint64_t);
    const size_t tracks_bytes = static_cast<size_t>(track_count) * sizeof(ImpEmTrackDesc);
    const size_t marker_bytes = static_cast<size_t>(marker_count) * sizeof(float);
    const size_t ckpt_fwd_bytes = static_cast<size_t>(total_ckpt_floats) * sizeof(float);
    const size_t ckpt_sum_bytes =
        static_cast<size_t>(track_count) * static_cast<size_t>(n_tiles) * 8u * sizeof(float);
    const size_t scratch_fwd_bytes = static_cast<size_t>(total_scratch_floats) * sizeof(float);
    const size_t out_bytes =
        static_cast<size_t>(track_count) * static_cast<size_t>(n_tiles) * 3u * 2u * sizeof(float);

    @autoreleasepool {
        std::lock_guard<std::mutex> lock(ctx->staging_mu);
        if (!ensure_shared_buffer(ctx->device, ctx->buf_imp_em_packed, ctx->cap_imp_em_packed, packed_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_imp_em_tracks, ctx->cap_imp_em_tracks, tracks_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_imp_em_recomb, ctx->cap_imp_em_recomb, marker_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_imp_em_dist, ctx->cap_imp_em_dist, marker_bytes, err_buf, err_cap) ||
            !ensure_private_buffer(ctx->device, ctx->buf_imp_em_ckpt_fwd, ctx->cap_imp_em_ckpt_fwd, ckpt_fwd_bytes, err_buf, err_cap) ||
            !ensure_private_buffer(ctx->device, ctx->buf_imp_em_ckpt_sum, ctx->cap_imp_em_ckpt_sum, ckpt_sum_bytes, err_buf, err_cap) ||
            !ensure_private_buffer(ctx->device, ctx->buf_imp_em_scratch_fwd, ctx->cap_imp_em_scratch_fwd, scratch_fwd_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_imp_em_out, ctx->cap_imp_em_out, out_bytes, err_buf, err_cap)) {
            return -4;
        }

        std::memcpy([ctx->buf_imp_em_packed contents], packed_mismatches, packed_bytes);
        std::memcpy([ctx->buf_imp_em_tracks contents], staged_tracks.data(), tracks_bytes);
        std::memcpy([ctx->buf_imp_em_recomb contents], recomb_prob, marker_bytes);
        std::memcpy([ctx->buf_imp_em_dist contents], genetic_dist_cm, marker_bytes);

        struct MetalImpEmHmmParamsHost {
            uint32_t track_count;
            uint32_t marker_count;
            uint32_t n_blocks;
            uint32_t tile_halo;
            float error_prob;
            float match_prob;
            float _pad1;
            float _pad2;
        };
        MetalImpEmHmmParamsHost params{};
        params.track_count = track_count;
        params.marker_count = marker_count;
        params.n_blocks = n_tiles;
        params.tile_halo = tile_halo;
        params.error_prob = error_prob;
        params.match_prob = match_prob;

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            write_err(err_buf, err_cap, "Metal failed to create command buffer for imp_em_hmm_tiled_batch");
            return -5;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            write_err(err_buf, err_cap, "Metal failed to create compute encoder for imp_em_hmm_tiled_batch");
            return -5;
        }
        uint32_t override_threads = 0u;
        if (const char* env_t = std::getenv("JANUSX_IMP_EM_THREADS")) {
            const int parsed = std::atoi(env_t);
            if (parsed == 32 || parsed == 64 || parsed == 128) {
                override_threads = static_cast<uint32_t>(parsed);
            }
        }
        const uint64_t total_blocks = static_cast<uint64_t>(track_count) * static_cast<uint64_t>(n_tiles);
        const bool can_32 = (max_states <= 288u &&
            ctx->pso_imp_em_hmm_tiled_batch_t32_k9 != nil &&
            [ctx->pso_imp_em_hmm_tiled_batch_t32_k9 threadExecutionWidth] >= 32u);
        const bool can_64 = (max_states <= 320u &&
            ctx->pso_imp_em_hmm_tiled_batch_t64_k5 != nil);
        bool use_32 = false;
        bool use_64 = false;
        if (override_threads == 0u) {
            use_32 = (total_blocks >= 128ull && can_32);
            use_64 = (!use_32 && total_blocks >= 64ull && can_64);
        } else {
            use_32 = (override_threads == 32u && can_32);
            use_64 = (override_threads == 64u && can_64);
        }
        id<MTLComputePipelineState> tiled_pso = ctx->pso_imp_em_hmm_tiled_batch;
        uint32_t em_threads = 128u;
        if (use_32) {
            tiled_pso = ctx->pso_imp_em_hmm_tiled_batch_t32_k9;
            em_threads = 32u;
        } else if (use_64) {
            tiled_pso = ctx->pso_imp_em_hmm_tiled_batch_t64_k5;
            em_threads = 64u;
        } else if (max_states <= 384u && ctx->pso_imp_em_hmm_tiled_batch_k3 != nil) {
            tiled_pso = ctx->pso_imp_em_hmm_tiled_batch_k3;
        } else if (max_states <= 512u && ctx->pso_imp_em_hmm_tiled_batch_k4 != nil) {
            tiled_pso = ctx->pso_imp_em_hmm_tiled_batch_k4;
        }
        [enc setComputePipelineState:tiled_pso];
        [enc setBuffer:ctx->buf_imp_em_packed offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_imp_em_tracks offset:0 atIndex:1];
        [enc setBuffer:ctx->buf_imp_em_recomb offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_imp_em_dist offset:0 atIndex:3];
        [enc setBuffer:ctx->buf_imp_em_ckpt_fwd offset:0 atIndex:4];
        [enc setBuffer:ctx->buf_imp_em_ckpt_sum offset:0 atIndex:5];
        [enc setBuffer:ctx->buf_imp_em_scratch_fwd offset:0 atIndex:6];
        [enc setBuffer:ctx->buf_imp_em_out offset:0 atIndex:7];
        [enc setBytes:&params length:sizeof(params) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(track_count, n_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(em_threads, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            NSError* cb_err = [cb error];
            const char* msg = cb_err ? [[cb_err localizedDescription] UTF8String] : "Metal command buffer failed";
            write_err(err_buf, err_cap, msg ? msg : "Metal command buffer failed");
            return -6;
        }

        const float* out_df = static_cast<const float*>([ctx->buf_imp_em_out contents]);
        for (uint32_t t = 0u; t < track_count; ++t) {
            double m_sum = 0.0;
            double d_sum = 0.0;
            double s_sum = 0.0;
            for (uint32_t tile = 0u; tile < n_tiles; ++tile) {
                const size_t base = (static_cast<size_t>(t) * static_cast<size_t>(n_tiles) + static_cast<size_t>(tile)) * 6u;
                m_sum += metal_df_to_double(out_df[base + 0u], out_df[base + 1u]);
                d_sum += metal_df_to_double(out_df[base + 2u], out_df[base + 3u]);
                s_sum += metal_df_to_double(out_df[base + 4u], out_df[base + 5u]);
            }
            out_stats_f64[static_cast<size_t>(t) * 3u + 0u] = m_sum;
            out_stats_f64[static_cast<size_t>(t) * 3u + 1u] = d_sum;
            out_stats_f64[static_cast<size_t>(t) * 3u + 2u] = s_sum;
        }
        return 0;
    }
}

struct ImpPhaseBaumSampleDesc {
    uint64_t cluster_offset;
    uint64_t panel_chunk_offset;
    uint64_t target_chunk_offset;
    uint64_t beta_cache_offset;
    uint64_t out_event_offset;
    uint32_t cluster_count;
    uint32_t state_count;
    uint32_t event_count;
    uint32_t n_chunks;
    uint32_t flags;
    uint32_t _pad0;
};

struct ImpPhaseBaumClusterDesc {
    float switch_prob;
    float match_prob;
    float mismatch_prob;
    uint32_t marker_start;
    uint32_t marker_end;
    uint32_t event_slot;
    uint32_t kind;
    uint32_t _pad0;
};

struct ImpPhaseBaumEventOut {
    float v0;
    float v1;
    float v2;
    float v3;
    uint32_t swap_flag;
    uint32_t _pad0;
};

int jx_metal_bed2bit_imp_phase_baum_batch(
    JxMetalBed2BitCtx* ctx,
    const ImpPhaseBaumSampleDesc* samples,
    uint32_t sample_count,
    const ImpPhaseBaumClusterDesc* clusters,
    size_t clusters_len,
    const uint64_t* panel_chunks,
    size_t panel_chunks_len,
    const uint64_t* target_chunks,
    size_t target_chunks_len,
    ImpPhaseBaumEventOut* out_events,
    size_t out_events_len,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx) {
        write_err(err_buf, err_cap, "Null Metal context for imp_phase_baum_batch");
        return -1;
    }
    if (sample_count == 0u) {
        return 0;
    }
    if (!samples || !clusters || clusters_len == 0u ||
        !panel_chunks || panel_chunks_len == 0u ||
        !target_chunks || target_chunks_len == 0u ||
        (out_events_len > 0u && !out_events)) {
        write_err(err_buf, err_cap, "Invalid arguments to imp_phase_baum_batch");
        return -2;
    }
    if (ctx->pso_imp_phase_baum_single == nil || ctx->pso_imp_phase_baum_three == nil) {
        write_err(err_buf, err_cap, "Metal imp_phase_baum_batch pipelines unavailable");
        return -3;
    }

    const int prof_mode = imp_phase_baum_profile_mode();
    const auto t_stage_start = (prof_mode > 0)
        ? std::chrono::steady_clock::now()
        : std::chrono::steady_clock::time_point{};

    std::vector<ImpPhaseBaumSampleDesc> staged_samples(sample_count);
    std::vector<uint32_t> single_indices;
    std::vector<uint32_t> three_indices;
    single_indices.reserve(sample_count);
    three_indices.reserve(sample_count);
    uint64_t total_beta_floats = 0ull;
    uint32_t max_three_states = 0u;
    for (uint32_t i = 0u; i < sample_count; ++i) {
        const ImpPhaseBaumSampleDesc& s = samples[i];
        if (s.state_count < 2u || s.state_count > 1024u || s.cluster_count == 0u || s.n_chunks == 0u) {
            write_err(err_buf, err_cap, "imp_phase_baum_batch sample dimensions invalid");
            return -2;
        }
        const uint64_t panel_words = static_cast<uint64_t>(s.n_chunks) * static_cast<uint64_t>(s.state_count);
        const uint64_t target_words = 2ull * static_cast<uint64_t>(s.n_chunks);
        if (s.cluster_offset > clusters_len || s.cluster_count > clusters_len - s.cluster_offset ||
            s.panel_chunk_offset > panel_chunks_len || panel_words > panel_chunks_len - s.panel_chunk_offset ||
            s.target_chunk_offset > target_chunks_len || target_words > target_chunks_len - s.target_chunk_offset ||
            s.out_event_offset > out_events_len || s.event_count > out_events_len - s.out_event_offset) {
            write_err(err_buf, err_cap, "imp_phase_baum_batch sample bounds exceeded");
            return -2;
        }
        const bool is_single = (s.flags & 1u) != 0u;
        staged_samples[i] = s;
        staged_samples[i].beta_cache_offset = total_beta_floats;
        const uint64_t tracks_per_slot = is_single ? 1ull : 2ull;
        total_beta_floats += static_cast<uint64_t>(s.event_count) * tracks_per_slot * static_cast<uint64_t>(s.state_count);
        if (is_single) {
            single_indices.push_back(i);
        } else {
            three_indices.push_back(i);
            if (s.state_count > max_three_states) {
                max_three_states = s.state_count;
            }
        }
    }
    std::vector<uint32_t> all_indices;
    all_indices.reserve(sample_count);
    all_indices.insert(all_indices.end(), single_indices.begin(), single_indices.end());
    const uint32_t three_offset = static_cast<uint32_t>(all_indices.size());
    all_indices.insert(all_indices.end(), three_indices.begin(), three_indices.end());

    const size_t samples_bytes = static_cast<size_t>(sample_count) * sizeof(ImpPhaseBaumSampleDesc);
    const size_t clusters_bytes = clusters_len * sizeof(ImpPhaseBaumClusterDesc);
    const size_t panel_bytes = panel_chunks_len * sizeof(uint64_t);
    const size_t target_bytes = target_chunks_len * sizeof(uint64_t);
    const size_t indices_bytes = static_cast<size_t>(sample_count) * sizeof(uint32_t);
    const size_t beta_bytes = std::max<size_t>(static_cast<size_t>(total_beta_floats) * sizeof(float), 16u);
    const size_t out_bytes = std::max<size_t>(out_events_len * sizeof(ImpPhaseBaumEventOut), sizeof(ImpPhaseBaumEventOut));

    @autoreleasepool {
        std::lock_guard<std::mutex> lock(ctx->staging_mu);
        if (!ensure_shared_buffer(ctx->device, ctx->buf_imp_pb_samples, ctx->cap_imp_pb_samples, samples_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_imp_pb_clusters, ctx->cap_imp_pb_clusters, clusters_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_imp_pb_panel_chunks, ctx->cap_imp_pb_panel_chunks, panel_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_imp_pb_target_chunks, ctx->cap_imp_pb_target_chunks, target_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_imp_pb_indices, ctx->cap_imp_pb_indices, indices_bytes, err_buf, err_cap) ||
            !ensure_private_buffer(ctx->device, ctx->buf_imp_pb_beta, ctx->cap_imp_pb_beta, beta_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_imp_pb_out, ctx->cap_imp_pb_out, out_bytes, err_buf, err_cap)) {
            return -4;
        }

        std::memcpy([ctx->buf_imp_pb_samples contents], staged_samples.data(), samples_bytes);
        std::memcpy([ctx->buf_imp_pb_clusters contents], clusters, clusters_bytes);
        std::memcpy([ctx->buf_imp_pb_panel_chunks contents], panel_chunks, panel_bytes);
        std::memcpy([ctx->buf_imp_pb_target_chunks contents], target_chunks, target_bytes);
        std::memcpy([ctx->buf_imp_pb_indices contents], all_indices.data(), indices_bytes);

        const auto t_encode_start = (prof_mode > 0)
            ? std::chrono::steady_clock::now()
            : std::chrono::steady_clock::time_point{};

        struct MetalImpPhaseBaumParamsHost {
            uint32_t count;
            uint32_t index_offset;
            uint32_t _pad0;
            uint32_t _pad1;
        };

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            write_err(err_buf, err_cap, "Metal failed to create command buffer for imp_phase_baum_batch");
            return -5;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            write_err(err_buf, err_cap, "Metal failed to create compute encoder for imp_phase_baum_batch");
            return -5;
        }
        [enc setBuffer:ctx->buf_imp_pb_samples offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_imp_pb_clusters offset:0 atIndex:1];
        [enc setBuffer:ctx->buf_imp_pb_panel_chunks offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_imp_pb_target_chunks offset:0 atIndex:3];
        [enc setBuffer:ctx->buf_imp_pb_indices offset:0 atIndex:4];
        [enc setBuffer:ctx->buf_imp_pb_beta offset:0 atIndex:5];
        [enc setBuffer:ctx->buf_imp_pb_out offset:0 atIndex:6];
        if (!single_indices.empty()) {
            MetalImpPhaseBaumParamsHost params{static_cast<uint32_t>(single_indices.size()), 0u, 0u, 0u};
            [enc setComputePipelineState:ctx->pso_imp_phase_baum_single];
            [enc setBytes:&params length:sizeof(params) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(single_indices.size(), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        if (!three_indices.empty()) {
            const uint32_t n_three = static_cast<uint32_t>(three_indices.size());
            MetalImpPhaseBaumParamsHost params{n_three, three_offset, 0u, 0u};
            uint32_t override_threads = 0u;
            if (const char* env_t = std::getenv("JANUSX_IMP_PB_THREADS")) {
                const int parsed = std::atoi(env_t);
                if (parsed == 32 || parsed == 64 || parsed == 128) {
                    override_threads = static_cast<uint32_t>(parsed);
                }
            }
            const bool can_32 = (max_three_states <= 288u &&
                ctx->pso_imp_phase_baum_three_t32_k9 != nil &&
                [ctx->pso_imp_phase_baum_three_t32_k9 threadExecutionWidth] >= 32u);
            const bool can_64 = (max_three_states <= 320u &&
                ctx->pso_imp_phase_baum_three_t64_k5 != nil);
            bool use_32 = false;
            bool use_64 = false;
            if (override_threads == 0u) {
                use_32 = (n_three >= 128u && can_32);
                use_64 = (!use_32 && n_three >= 64u && can_64);
            } else {
                use_32 = (override_threads == 32u && can_32);
                use_64 = (override_threads == 64u && can_64);
            }
            id<MTLComputePipelineState> three_pso = ctx->pso_imp_phase_baum_three;
            uint32_t three_threads = 128u;
            if (use_32) {
                three_pso = ctx->pso_imp_phase_baum_three_t32_k9;
                three_threads = 32u;
            } else if (use_64) {
                three_pso = ctx->pso_imp_phase_baum_three_t64_k5;
                three_threads = 64u;
            } else if (max_three_states <= 384u && ctx->pso_imp_phase_baum_three_k3 != nil) {
                three_pso = ctx->pso_imp_phase_baum_three_k3;
            } else if (max_three_states <= 512u && ctx->pso_imp_phase_baum_three_k4 != nil) {
                three_pso = ctx->pso_imp_phase_baum_three_k4;
            }
            [enc setComputePipelineState:three_pso];
            [enc setBytes:&params length:sizeof(params) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(three_indices.size(), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(three_threads, 1, 1)];
        }
        [enc endEncoding];
        const auto t_wait_start = (prof_mode > 0)
            ? std::chrono::steady_clock::now()
            : std::chrono::steady_clock::time_point{};
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            NSError* err = [cb error];
            const char* msg = err ? [[err localizedDescription] UTF8String] : "Metal command buffer failed";
            write_err(err_buf, err_cap, msg ? msg : "Metal command buffer failed");
            return -6;
        }
        const auto t_copy_out_start = (prof_mode > 0)
            ? std::chrono::steady_clock::now()
            : std::chrono::steady_clock::time_point{};
        if (out_events_len > 0u) {
            std::memcpy(out_events, [ctx->buf_imp_pb_out contents], out_events_len * sizeof(ImpPhaseBaumEventOut));
        }
        if (prof_mode > 0) {
            const auto t_end = std::chrono::steady_clock::now();
            const double st_s = std::chrono::duration<double>(t_encode_start - t_stage_start).count();
            const double enc_s = std::chrono::duration<double>(t_wait_start - t_encode_start).count();
            const double w_s = std::chrono::duration<double>(t_copy_out_start - t_wait_start).count();
            const double co_s = std::chrono::duration<double>(t_end - t_copy_out_start).count();
            const double gs = [cb GPUStartTime];
            const double ge = [cb GPUEndTime];
            const double gpu_s = (ge > gs) ? (ge - gs) : 0.0;
            metal_imp_pb_profile_agg().record(
                sample_count,
                static_cast<uint32_t>(single_indices.size()),
                static_cast<uint32_t>(three_indices.size()),
                panel_bytes,
                beta_bytes,
                out_bytes,
                st_s,
                enc_s,
                w_s,
                gpu_s,
                co_s
            );
            if (prof_mode >= 2) {
                std::fprintf(
                    stderr,
                    "JANUSX_IMP_METAL_PB_LAUNCH samples=%u single=%zu three=%zu stage_ms=%.3f encode_ms=%.3f wait_ms=%.3f gpu_exec_ms=%.3f copy_out_ms=%.3f\n",
                    sample_count,
                    single_indices.size(),
                    three_indices.size(),
                    st_s * 1e3,
                    enc_s * 1e3,
                    w_s * 1e3,
                    gpu_s * 1e3,
                    co_s * 1e3
                );
            }
        }
        return 0;
    }
}

struct ImpImputeClusterDesc {
    uint32_t first_union_marker;
    uint32_t last_union_marker;
    float switch_prob;
    float match_prob;
    float mismatch_prob;
    uint32_t member_offset;
    uint32_t member_count;
    uint32_t _pad0;
};

struct ImpImputeDonorSeg {
    uint32_t end_marker;
    uint32_t donor_haplotype;
};

struct ImpImputeHapDesc {
    uint64_t seg_state_offset;
    uint64_t query_code_offset;
    uint64_t out_post_offset;
    uint32_t state_count;
    uint32_t _pad0;
};

int jx_metal_bed2bit_imp_impute_upload_window(
    JxMetalBed2BitCtx* ctx,
    const ImpImputeClusterDesc* clusters,
    uint32_t n_clusters,
    const uint32_t* cluster_codes,
    size_t cluster_codes_len,
    const uint32_t* cluster_members,
    size_t cluster_members_len,
    const uint64_t* ref_bits,
    size_t ref_bits_len,
    const uint32_t* union_to_out,
    size_t n_union_markers,
    const float* union_alpha,
    uint32_t n_ref_haps,
    uint32_t n_out_markers,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx) {
        write_err(err_buf, err_cap, "Null Metal context for imp_impute_upload_window");
        return -1;
    }
    if (!clusters || n_clusters == 0u || !cluster_codes || !ref_bits ||
        !union_to_out || !union_alpha || n_union_markers == 0u ||
        n_ref_haps == 0u || n_out_markers == 0u ||
        (cluster_members_len > 0u && !cluster_members)) {
        write_err(err_buf, err_cap, "Invalid arguments to metal imp_impute_upload_window");
        return -2;
    }
    if (ctx->pso_imp_impute_fused == nil) {
        write_err(err_buf, err_cap, "Metal imp_impute_fused pipeline unavailable");
        return -3;
    }
    const uint32_t ref_words = (n_ref_haps + 63u) / 64u;
    const uint64_t expected_codes = static_cast<uint64_t>(n_clusters) * static_cast<uint64_t>(n_ref_haps);
    const uint64_t expected_ref_bits = static_cast<uint64_t>(n_union_markers) * static_cast<uint64_t>(ref_words);
    if (cluster_codes_len < expected_codes || ref_bits_len < expected_ref_bits) {
        write_err(err_buf, err_cap, "metal imp_impute_upload_window buffer lengths too small");
        return -2;
    }
    for (uint32_t c = 0u; c < n_clusters; ++c) {
        const ImpImputeClusterDesc& cl = clusters[c];
        if (cl.first_union_marker > cl.last_union_marker ||
            cl.last_union_marker >= n_union_markers ||
            cl.member_count == 0u || cl.member_count > 16u ||
            cl.member_offset > cluster_members_len ||
            cl.member_count > cluster_members_len - cl.member_offset) {
            write_err(err_buf, err_cap, "metal imp_impute_upload_window cluster bounds invalid");
            return -2;
        }
    }
    for (size_t i = 0u; i < cluster_members_len; ++i) {
        if (cluster_members[i] >= n_union_markers) {
            write_err(err_buf, err_cap, "metal imp_impute_upload_window cluster_members out of range");
            return -2;
        }
    }
    for (size_t m = 0u; m < n_union_markers; ++m) {
        if (union_to_out[m] != UINT32_MAX && union_to_out[m] >= n_out_markers) {
            write_err(err_buf, err_cap, "metal imp_impute_upload_window union_to_out out of range");
            return -2;
        }
    }

    const size_t clusters_bytes = static_cast<size_t>(n_clusters) * sizeof(ImpImputeClusterDesc);
    const size_t codes_bytes = cluster_codes_len * sizeof(uint32_t);
    const size_t members_bytes = std::max<size_t>(cluster_members_len * sizeof(uint32_t), sizeof(uint32_t));
    const size_t ref_bytes = ref_bits_len * sizeof(uint64_t);
    const size_t u2o_bytes = n_union_markers * sizeof(uint32_t);
    const size_t alpha_bytes = n_union_markers * sizeof(float);

    @autoreleasepool {
        std::lock_guard<std::mutex> lock(ctx->staging_mu);
        if (!ensure_shared_buffer(ctx->device, ctx->buf_imp_imp_clusters, ctx->cap_imp_imp_clusters, clusters_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_imp_imp_cluster_codes, ctx->cap_imp_imp_cluster_codes, codes_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_imp_imp_cluster_members, ctx->cap_imp_imp_cluster_members, members_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_imp_imp_ref_bits, ctx->cap_imp_imp_ref_bits, ref_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_imp_imp_union_to_out, ctx->cap_imp_imp_union_to_out, u2o_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_imp_imp_union_alpha, ctx->cap_imp_imp_union_alpha, alpha_bytes, err_buf, err_cap)) {
            ctx->imp_imp_window_valid = false;
            return -4;
        }
        std::memcpy([ctx->buf_imp_imp_clusters contents], clusters, clusters_bytes);
        std::memcpy([ctx->buf_imp_imp_cluster_codes contents], cluster_codes, codes_bytes);
        if (cluster_members_len > 0u) {
            std::memcpy([ctx->buf_imp_imp_cluster_members contents], cluster_members, cluster_members_len * sizeof(uint32_t));
        }
        std::memcpy([ctx->buf_imp_imp_ref_bits contents], ref_bits, ref_bytes);
        std::memcpy([ctx->buf_imp_imp_union_to_out contents], union_to_out, u2o_bytes);
        std::memcpy([ctx->buf_imp_imp_union_alpha contents], union_alpha, alpha_bytes);

        ctx->imp_imp_n_clusters = n_clusters;
        ctx->imp_imp_n_union_markers = static_cast<uint32_t>(n_union_markers);
        ctx->imp_imp_n_ref_haps = n_ref_haps;
        ctx->imp_imp_ref_words = ref_words;
        ctx->imp_imp_n_out_markers = n_out_markers;
        ctx->imp_imp_window_valid = true;
        return 0;
    }
}

int jx_metal_bed2bit_imp_impute_batch(
    JxMetalBed2BitCtx* ctx,
    const ImpImputeHapDesc* haps,
    uint32_t hap_count,
    const uint32_t* seg_state_offsets,
    size_t seg_state_offsets_len,
    const ImpImputeDonorSeg* donor_segs,
    size_t donor_segs_len,
    const uint32_t* query_codes,
    size_t query_codes_len,
    float* out_posteriors,
    size_t out_posteriors_len,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx) {
        write_err(err_buf, err_cap, "Null Metal context for imp_impute_batch");
        return -1;
    }
    if (hap_count == 0u) {
        return 0;
    }
    if (!haps || !seg_state_offsets || seg_state_offsets_len == 0u ||
        !donor_segs || donor_segs_len == 0u ||
        !query_codes || query_codes_len == 0u ||
        !out_posteriors || out_posteriors_len == 0u) {
        write_err(err_buf, err_cap, "Invalid arguments to metal imp_impute_batch");
        return -2;
    }
    if (ctx->pso_imp_impute_fused == nil) {
        write_err(err_buf, err_cap, "Metal imp_impute_fused pipeline unavailable");
        return -3;
    }

    @autoreleasepool {
        std::lock_guard<std::mutex> lock(ctx->staging_mu);
        if (!ctx->imp_imp_window_valid) {
            write_err(err_buf, err_cap, "metal imp_impute_batch called without uploaded window");
            return -2;
        }
        const uint32_t n_clusters = ctx->imp_imp_n_clusters;
        const uint32_t n_out_markers = ctx->imp_imp_n_out_markers;
        uint32_t max_states = 0u;
        for (uint32_t h = 0u; h < hap_count; ++h) {
            const ImpImputeHapDesc& d = haps[h];
            if (d.state_count == 0u || d.state_count > 2048u) {
                write_err(err_buf, err_cap, "metal imp_impute_batch haplotype state_count invalid");
                return -2;
            }
            const uint64_t seg_off_need = static_cast<uint64_t>(d.state_count) + 1ull;
            if (d.seg_state_offset > seg_state_offsets_len || seg_off_need > seg_state_offsets_len - d.seg_state_offset ||
                d.query_code_offset > query_codes_len || n_clusters > query_codes_len - d.query_code_offset ||
                d.out_post_offset > out_posteriors_len || n_out_markers > out_posteriors_len - d.out_post_offset) {
                write_err(err_buf, err_cap, "metal imp_impute_batch haplotype bounds exceeded");
                return -2;
            }
            for (uint32_t s = 0u; s < d.state_count; ++s) {
                const uint32_t sb = seg_state_offsets[d.seg_state_offset + s];
                const uint32_t se = seg_state_offsets[d.seg_state_offset + s + 1u];
                if (sb >= se || se > donor_segs_len) {
                    write_err(err_buf, err_cap, "metal imp_impute_batch donor_segs state range invalid");
                    return -2;
                }
            }
            if (d.state_count > max_states) {
                max_states = d.state_count;
            }
        }

        const uint32_t ckpt_stride = 16u;
        const uint32_t n_ckpts = (n_clusters + ckpt_stride - 1u) / ckpt_stride;
        const size_t haps_bytes = static_cast<size_t>(hap_count) * sizeof(ImpImputeHapDesc);
        const size_t seg_off_bytes = seg_state_offsets_len * sizeof(uint32_t);
        const size_t segs_bytes = donor_segs_len * sizeof(ImpImputeDonorSeg);
        const size_t qcodes_bytes = query_codes_len * sizeof(uint32_t);
        const size_t ckpt_bytes = std::max<size_t>(static_cast<size_t>(hap_count) * static_cast<size_t>(n_ckpts) * static_cast<size_t>(max_states) * sizeof(float), 16u);
        const size_t tile_bytes = std::max<size_t>(static_cast<size_t>(hap_count) * static_cast<size_t>(ckpt_stride) * static_cast<size_t>(max_states) * sizeof(float), 16u);
        const size_t out_bytes = out_posteriors_len * sizeof(float);

        if (!ensure_shared_buffer(ctx->device, ctx->buf_imp_imp_haps, ctx->cap_imp_imp_haps, haps_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_imp_imp_seg_offsets, ctx->cap_imp_imp_seg_offsets, seg_off_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_imp_imp_donor_segs, ctx->cap_imp_imp_donor_segs, segs_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_imp_imp_query_codes, ctx->cap_imp_imp_query_codes, qcodes_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_imp_imp_ckpt_fwd, ctx->cap_imp_imp_ckpt_fwd, ckpt_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_imp_imp_tile_fwd, ctx->cap_imp_imp_tile_fwd, tile_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_imp_imp_out, ctx->cap_imp_imp_out, out_bytes, err_buf, err_cap)) {
            return -4;
        }

        std::memcpy([ctx->buf_imp_imp_haps contents], haps, haps_bytes);
        std::memcpy([ctx->buf_imp_imp_seg_offsets contents], seg_state_offsets, seg_off_bytes);
        std::memcpy([ctx->buf_imp_imp_donor_segs contents], donor_segs, segs_bytes);
        std::memcpy([ctx->buf_imp_imp_query_codes contents], query_codes, qcodes_bytes);

        struct MetalImpImputeParamsHost {
            uint32_t n_clusters;
            uint32_t n_union_markers;
            uint32_t n_ref_haps;
            uint32_t ref_words;
            uint32_t n_ckpts;
            uint32_t max_states;
            uint32_t _pad0;
            uint32_t _pad1;
        };
        MetalImpImputeParamsHost params{
            n_clusters,
            ctx->imp_imp_n_union_markers,
            ctx->imp_imp_n_ref_haps,
            ctx->imp_imp_ref_words,
            n_ckpts,
            max_states,
            0u,
            0u
        };

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            write_err(err_buf, err_cap, "Metal failed to create command buffer for imp_impute_batch");
            return -5;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            write_err(err_buf, err_cap, "Metal failed to create compute encoder for imp_impute_batch");
            return -5;
        }
        [enc setComputePipelineState:ctx->pso_imp_impute_fused];
        [enc setBuffer:ctx->buf_imp_imp_haps offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_imp_imp_clusters offset:0 atIndex:1];
        [enc setBuffer:ctx->buf_imp_imp_cluster_codes offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_imp_imp_cluster_members offset:0 atIndex:3];
        [enc setBuffer:ctx->buf_imp_imp_ref_bits offset:0 atIndex:4];
        [enc setBuffer:ctx->buf_imp_imp_union_to_out offset:0 atIndex:5];
        [enc setBuffer:ctx->buf_imp_imp_union_alpha offset:0 atIndex:6];
        [enc setBuffer:ctx->buf_imp_imp_seg_offsets offset:0 atIndex:7];
        [enc setBuffer:ctx->buf_imp_imp_donor_segs offset:0 atIndex:8];
        [enc setBuffer:ctx->buf_imp_imp_query_codes offset:0 atIndex:9];
        [enc setBuffer:ctx->buf_imp_imp_ckpt_fwd offset:0 atIndex:10];
        [enc setBuffer:ctx->buf_imp_imp_tile_fwd offset:0 atIndex:11];
        [enc setBuffer:ctx->buf_imp_imp_out offset:0 atIndex:12];
        [enc setBytes:&params length:sizeof(params) atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(hap_count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            NSError* err = [cb error];
            const char* msg = err ? [[err localizedDescription] UTF8String] : "Metal imp_impute_batch command buffer failed";
            write_err(err_buf, err_cap, msg ? msg : "Metal imp_impute_batch command buffer failed");
            return -6;
        }
        std::memcpy(out_posteriors, [ctx->buf_imp_imp_out contents], out_bytes);
        return 0;
    }
}

} // extern "C"
