// Ascend C on-device 1-bit bitset + AI Vector Core Select/ReduceSum + 6-gate
// scoring and 48-byte block reduction kernel for GARFIELD on Huawei Ascend 910B
// (dav-c220-vec).
//
// Eliminates the 64x FP32 panel expansion, aclnnMm Cube round-trips, and ~100 GB
// D2H of the standard-op fallback by keeping compact 1-bit genotypes (8.6 MB per
// batch) in HBM and scoring/reducing 16x16 SNP blocks directly across all 40 AI
// Vector Cores.
//
// Exports:
//   - jx_ascendc_max6_bitset_blocks_reduce_f32  (Pass 1: 48B GarfieldBlockSummary/block)
//   - jx_ascendc_max6_bitset_blocks_f32         (Pass 3: 256 FP32 scores/block)
//
// Built into libjx_ascend_bed2bit_ops.so via scripts/build_ascend_ops.sh.

#include <cstdint>

#if defined(__CCE__) || defined(__CCE_KT_TEST__)
#include "kernel_operator.h"

namespace {

constexpr uint32_t kChunkSamples = 1024u;          // 1024 samples per Vector chunk
constexpr uint32_t kChunkBytes = kChunkSamples / 8u;   // 128 bytes (32B-aligned)
constexpr uint32_t kChunkU16 = kChunkBytes / 2u;       // 64 uint16 lanes
constexpr uint32_t kMaxCachedSamples = 4096u;      // 16 KB y_f32 cached in UB when n <= 4096
constexpr uint32_t kMaxCachedBytes = kMaxCachedSamples / 8u; // 512 B per SNP row in UB
constexpr uint32_t kSummaryBytes = 48u;            // sizeof(GarfieldBlockSummary)

struct AscendMax6BlockSummary {
    float max1_score;
    float max2_score;
    uint16_t max1_cell;
    uint16_t scored_count;
    uint32_t anomaly;
    uint16_t valid_rows[16];
};
static_assert(sizeof(AscendMax6BlockSummary) == 48u, "AscendMax6BlockSummary must be 48 bytes");

__aicore__ inline bool is_finite_f32_dev(float v) {
    union {
        float f;
        uint32_t u;
    } x;
    x.f = v;
    return (x.u & 0x7F800000u) != 0x7F800000u;
}

__aicore__ inline float score_max6_pair_f32_dev(
    int32_t na,
    int32_t nb,
    int32_t n11,
    float ya,
    float yb,
    float y11,
    int32_t n_i,
    float n_f,
    float inv_n,
    float total_y,
    bool total_y_fin,
    uint32_t n_logic
) {
    if (!total_y_fin || !is_finite_f32_dev(ya) || !is_finite_f32_dev(yb) || !is_finite_f32_dev(y11)) {
        return -2.0f;
    }
    const int32_t c3 = n11;
    const int32_t c2 = na - n11;
    const int32_t c1 = nb - n11;
    const int32_t c0 = n_i - na - nb + n11;

    const float s3 = y11;
    const float s2 = ya - y11;
    const float s1 = yb - y11;
    const float s0 = total_y - ya - yb + y11;

    float best = -1.0f;
    const int32_t hits[5] = { c3, c1, c2, c0, c1 + c2 };
    const float sums[5] = { s3, s1, s2, s0, s1 + s2 };
    for (uint32_t g = 0u; g < n_logic; ++g) {
        const int32_t nh = hits[g];
        if (nh > 0 && nh < n_i) {
            const float hf = static_cast<float>(nh);
            const float mf = static_cast<float>(n_i - nh);
            const float centered = sums[g] - (hf * inv_n) * total_y;
            const float sc = (centered * centered) * (n_f / (hf * mf));
            if (!is_finite_f32_dev(sc)) {
                return -2.0f;
            }
            if (sc > best) {
                best = sc;
            }
        }
    }
    if (best >= 0.0f && c0 > 0 && c1 > 0 && c2 > 0 && c3 > 0) {
        const float inv0 = 1.0f / static_cast<float>(c0);
        const float inv1 = 1.0f / static_cast<float>(c1);
        const float inv2 = 1.0f / static_cast<float>(c2);
        const float inv3 = 1.0f / static_cast<float>(c3);
        const float contrast = s3 * inv3 - s2 * inv2 - s1 * inv1 + s0 * inv0;
        const float inv_cnt = inv0 + inv1 + inv2 + inv3;
        const float dsc = (contrast * contrast) / inv_cnt;
        if (!is_finite_f32_dev(dsc)) {
            return -2.0f;
        }
        if (dsc > best) {
            best = dsc;
        }
    }
    return best;
}

class Max6BitsetBlocksKernel {
public:
    __aicore__ inline Max6BitsetBlocksKernel() {}

    __aicore__ inline void Init(
        GM_ADDR d_bits,
        GM_ADDR d_n1,
        GM_ADDR d_y1,
        GM_ADDR d_y_f32,
        GM_ADDR d_block_list,
        GM_ADDR d_out,
        uint32_t m_rows,
        uint32_t row_words,
        uint32_t n,
        float total_y,
        uint32_t min_cell,
        uint32_t include_xor,
        uint32_t num_blocks,
        uint32_t reduce_mode
    ) {
        const uint32_t block_idx = AscendC::GetBlockIdx();
        const uint32_t block_num = AscendC::GetBlockNum();
        const uint32_t blks_per_core = (num_blocks + block_num - 1u) / block_num;
        blk_begin_ = block_idx * blks_per_core;
        blk_end_ = blk_begin_ + blks_per_core;
        if (blk_end_ > num_blocks) {
            blk_end_ = num_blocks;
        }

        m_rows_ = m_rows;
        row_bytes_ = row_words * 8u;
        n_ = n;
        needed_bytes_ = (n + 7u) / 8u;
        total_y_ = total_y;
        total_y_fin_ = is_finite_f32_dev(total_y);
        min_cell_ = min_cell;
        n_logic_ = (include_xor != 0u) ? 5u : 4u;
        reduce_mode_ = (reduce_mode != 0u);
        cache_all_ = (n <= kMaxCachedSamples);
        n_chunks_ = (n + kChunkSamples - 1u) / kChunkSamples;

        bits_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(d_bits));
        n1_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(d_n1));
        y1_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_y1));
        y_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_y_f32));
        blk_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(d_block_list));
        out_u8_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(d_out));
        out_f32_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_out));

        // Total UB footprint: ~54 KB (well within 910B3's 192 KB UB).
        const uint32_t y_ub_elems = cache_all_ ? (n_chunks_ * kChunkSamples) : kChunkSamples;
        const uint32_t bits_row_ub_bytes = cache_all_ ? (n_chunks_ * kChunkBytes) : kChunkBytes;
        bits_row_stride_ = bits_row_ub_bytes;

        pipe_.InitBuffer(y_queue_, 1, y_ub_elems * sizeof(float));
        pipe_.InitBuffer(bits_a_queue_, 1, 16u * bits_row_ub_bytes);
        pipe_.InitBuffer(bits_b_queue_, 1, 16u * bits_row_ub_bytes);
        pipe_.InitBuffer(n1_a_queue_, 1, 16u * sizeof(uint32_t));
        pipe_.InitBuffer(n1_b_queue_, 1, 16u * sizeof(uint32_t));
        pipe_.InitBuffer(y1_a_queue_, 1, 16u * sizeof(float));
        pipe_.InitBuffer(y1_b_queue_, 1, 16u * sizeof(float));
        pipe_.InitBuffer(blk_pair_queue_, 1, 32u); // 2 uint32s padded to 32B
        pipe_.InitBuffer(out_queue_, 1, reduce_mode_ ? 64u : (256u * sizeof(float)));

        pipe_.InitBuffer(ones_f16_buf_, kChunkSamples * sizeof(half));
        pipe_.InitBuffer(ones_tail_f16_buf_, kChunkSamples * sizeof(half));
        pipe_.InitBuffer(inter_buf_, kChunkBytes);
        pipe_.InitBuffer(tmp_f16_buf_, kChunkSamples * sizeof(half));
        pipe_.InitBuffer(work_f16_buf_, kChunkSamples * sizeof(half));
        pipe_.InitBuffer(red_f16_buf_, 64u);
        pipe_.InitBuffer(tmp_f32_buf_, kChunkSamples * sizeof(float));
        pipe_.InitBuffer(work_f32_buf_, kChunkSamples * sizeof(float));
        pipe_.InitBuffer(red_f32_buf_, 64u);

        AscendC::LocalTensor<half> ones_f16 = ones_f16_buf_.Get<half>();
        AscendC::LocalTensor<half> ones_tail_f16 = ones_tail_f16_buf_.Get<half>();
        AscendC::Duplicate(ones_f16, static_cast<half>(1.0f), static_cast<int32_t>(kChunkSamples));
        AscendC::Duplicate(ones_tail_f16, static_cast<half>(0.0f), static_cast<int32_t>(kChunkSamples));
        AscendC::PipeBarrier<PIPE_V>();
        const uint32_t tail_elems = n_ - (n_chunks_ - 1u) * kChunkSamples;
        if (tail_elems < kChunkSamples) {
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            for (uint32_t s = 0u; s < tail_elems; ++s) {
                ones_tail_f16.SetValue(s, static_cast<half>(1.0f));
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
        } else {
            AscendC::Duplicate(ones_tail_f16, static_cast<half>(1.0f), static_cast<int32_t>(kChunkSamples));
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void Process() {
        if (blk_begin_ >= blk_end_) {
            return;
        }

        // If n <= 4096, load y_f32 once per AI Core and keep it resident in UB.
        AscendC::LocalTensor<float> y_cached;
        if (cache_all_) {
            LoadYChunk(0u, n_, n_chunks_ * kChunkSamples);
            y_cached = y_queue_.DeQue<float>();
        }

        const int32_t n_i = static_cast<int32_t>(n_);
        const float n_f = static_cast<float>(n_i);
        const float inv_n = 1.0f / n_f;
        const int64_t n64 = static_cast<int64_t>(n_);
        const int64_t m64 = static_cast<int64_t>(min_cell_);

        AscendC::LocalTensor<half> ones_f16 = ones_f16_buf_.Get<half>();
        AscendC::LocalTensor<half> ones_tail_f16 = ones_tail_f16_buf_.Get<half>();
        AscendC::LocalTensor<uint16_t> inter_u16 = inter_buf_.Get<uint16_t>();
        AscendC::LocalTensor<uint8_t> inter_u8 = inter_buf_.Get<uint8_t>();
        AscendC::LocalTensor<half> tmp_f16 = tmp_f16_buf_.Get<half>();
        AscendC::LocalTensor<half> work_f16 = work_f16_buf_.Get<half>();
        AscendC::LocalTensor<half> red_f16 = red_f16_buf_.Get<half>();
        AscendC::LocalTensor<float> tmp_f32 = tmp_f32_buf_.Get<float>();
        AscendC::LocalTensor<float> work_f32 = work_f32_buf_.Get<float>();
        AscendC::LocalTensor<float> red_f32 = red_f32_buf_.Get<float>();

        for (uint32_t blk = blk_begin_; blk < blk_end_; ++blk) {
            // 1. Load (bi, bj) for this 16x16 block.
            {
                AscendC::LocalTensor<uint32_t> bp_in = blk_pair_queue_.AllocTensor<uint32_t>();
                AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(2u * sizeof(uint32_t)), 0, 0, 0};
                AscendC::DataCopyPadExtParams<uint32_t> pad{false, 0, 0, 0u};
                AscendC::DataCopyPad(bp_in, blk_gm_[static_cast<uint64_t>(blk) * 2ull], cp, pad);
                blk_pair_queue_.EnQue(bp_in);
            }
            AscendC::LocalTensor<uint32_t> bp_loc = blk_pair_queue_.DeQue<uint32_t>();
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            const uint32_t bi = bp_loc.GetValue(0u);
            const uint32_t bj = bp_loc.GetValue(1u);
            blk_pair_queue_.FreeTensor(bp_loc);

            const uint32_t i0 = bi << 4u;
            const uint32_t j0 = bj << 4u;
            const uint32_t cur_a = (i0 < m_rows_) ? ((m_rows_ - i0 < 16u) ? (m_rows_ - i0) : 16u) : 0u;
            const uint32_t cur_b = (j0 < m_rows_) ? ((m_rows_ - j0 < 16u) ? (m_rows_ - j0) : 16u) : 0u;

            // 2. Load n1 & y1 for the 16 A-rows and 16 B-rows.
            uint32_t na_arr[16];
            uint32_t nb_arr[16];
            float ya_arr[16];
            float yb_arr[16];
            for (uint32_t r = 0u; r < 16u; ++r) {
                na_arr[r] = 0u;
                nb_arr[r] = 0u;
                ya_arr[r] = 0.0f;
                yb_arr[r] = 0.0f;
            }
            const bool same_block = (bi == bj);
            if (cur_a > 0u && cur_b > 0u) {
                LoadMeta16(i0, cur_a, n1_a_queue_, y1_a_queue_);
                if (!same_block) {
                    LoadMeta16(j0, cur_b, n1_b_queue_, y1_b_queue_);
                }
                AscendC::LocalTensor<uint32_t> n1_a_loc = n1_a_queue_.DeQue<uint32_t>();
                AscendC::LocalTensor<float> y1_a_loc = y1_a_queue_.DeQue<float>();
                if (same_block) {
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                    for (uint32_t r = 0u; r < cur_a; ++r) {
                        const uint32_t nv = n1_a_loc.GetValue(r);
                        const float yv = y1_a_loc.GetValue(r);
                        na_arr[r] = nv;
                        nb_arr[r] = nv;
                        ya_arr[r] = yv;
                        yb_arr[r] = yv;
                    }
                    n1_a_queue_.FreeTensor(n1_a_loc);
                    y1_a_queue_.FreeTensor(y1_a_loc);
                } else {
                    AscendC::LocalTensor<uint32_t> n1_b_loc = n1_b_queue_.DeQue<uint32_t>();
                    AscendC::LocalTensor<float> y1_b_loc = y1_b_queue_.DeQue<float>();
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                    for (uint32_t r = 0u; r < cur_a; ++r) {
                        na_arr[r] = n1_a_loc.GetValue(r);
                        ya_arr[r] = y1_a_loc.GetValue(r);
                    }
                    for (uint32_t c = 0u; c < cur_b; ++c) {
                        nb_arr[c] = n1_b_loc.GetValue(c);
                        yb_arr[c] = y1_b_loc.GetValue(c);
                    }
                    n1_a_queue_.FreeTensor(n1_a_loc);
                    y1_a_queue_.FreeTensor(y1_a_loc);
                    n1_b_queue_.FreeTensor(n1_b_loc);
                    y1_b_queue_.FreeTensor(y1_b_loc);
                }
            }

            // 3. Pre-filter active pairs in this 16x16 block by margin bounds.
            uint8_t act[256];
            uint32_t lo[256];
            uint32_t up[256];
            uint32_t n11_acc[256];
            float y11_acc[256];
            bool any_active = false;
            for (uint32_t lr = 0u; lr < 16u; ++lr) {
                const uint32_t gi = i0 + lr;
                const uint32_t na_u = na_arr[lr];
                const int64_t na64 = static_cast<int64_t>(na_u);
                for (uint32_t lc = 0u; lc < 16u; ++lc) {
                    const uint32_t cell = (lr << 4u) | lc;
                    act[cell] = 0u;
                    lo[cell] = 0u;
                    up[cell] = 0u;
                    n11_acc[cell] = 0u;
                    y11_acc[cell] = 0.0f;
                    const uint32_t gj = j0 + lc;
                    if (lr >= cur_a || lc >= cur_b || gi >= gj) {
                        continue;
                    }
                    const uint32_t nb_u = nb_arr[lc];
                    if (na_u > n_ || nb_u > n_) {
                        continue;
                    }
                    const int64_t nb64 = static_cast<int64_t>(nb_u);
                    const int64_t lb_a = na64 + nb64 + m64 - n64;
                    const int64_t lower = (m64 > lb_a) ? m64 : lb_a;
                    const int64_t ub_a = na64 - m64;
                    const int64_t ub_b = nb64 - m64;
                    const int64_t upper = (ub_a < ub_b) ? ub_a : ub_b;
                    if (lower <= upper && lower >= 0 && upper >= 0) {
                        act[cell] = 1u;
                        lo[cell] = static_cast<uint32_t>(lower);
                        up[cell] = static_cast<uint32_t>(upper);
                        any_active = true;
                    }
                }
            }

            // 4. Vectorized bitset intersection + exact n11 & y11 accumulation.
            if (any_active) {
                if (cache_all_) {
                    // Load all needed_bytes_ for all 16 A-rows (and B-rows when off-diagonal) once.
                    LoadBitsPanel16(i0, cur_a, 0u, needed_bytes_, bits_a_queue_);
                    if (!same_block) {
                        LoadBitsPanel16(j0, cur_b, 0u, needed_bytes_, bits_b_queue_);
                    }
                    AscendC::LocalTensor<uint16_t> a_u16 = bits_a_queue_.DeQue<uint16_t>();
                    AscendC::LocalTensor<uint16_t> b_u16 = same_block
                        ? a_u16
                        : bits_b_queue_.DeQue<uint16_t>();

                    const uint32_t stride_u16 = bits_row_stride_ >> 1u;

                    // Pass 1: exact n11 popcount with min_cell early exit.
                    if (min_cell_ > 0u) {
                        bool any_surviving = true;
                        for (uint32_t ch = 0u; ch < n_chunks_ && any_surviving; ++ch) {
                            const uint32_t ch_start = ch * kChunkSamples;
                            const uint32_t ch_elems = (n_ - ch_start < kChunkSamples)
                                ? (n_ - ch_start) : kChunkSamples;
                            const uint32_t ch_elems_pad = (ch_elems + 127u) & ~127u;
                            const uint32_t ch_u16_off = ch * kChunkU16;
                            const uint32_t processed = ch_start + ch_elems;
                            const uint32_t rem = (processed < n_) ? (n_ - processed) : 0u;

                            const AscendC::LocalTensor<half>& cur_ones =
                                (ch_elems < kChunkSamples) ? ones_tail_f16 : ones_f16;

                            any_surviving = false;
                            for (uint32_t lr = 0u; lr < cur_a; ++lr) {
                                const uint32_t a_off = lr * stride_u16 + ch_u16_off;
                                for (uint32_t lc = 0u; lc < cur_b; ++lc) {
                                    const uint32_t cell = (lr << 4u) | lc;
                                    if (!act[cell]) continue;
                                    const uint32_t b_off = lc * stride_u16 + ch_u16_off;
                                    AscendC::And(inter_u16, a_u16[a_off], b_u16[b_off], static_cast<int32_t>(kChunkU16));
                                    AscendC::PipeBarrier<PIPE_V>();
                                    AscendC::Select(
                                        tmp_f16, inter_u8, cur_ones, static_cast<half>(0.0f),
                                        AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
                                        static_cast<int32_t>(ch_elems_pad)
                                    );
                                    AscendC::PipeBarrier<PIPE_V>();
                                    AscendC::ReduceSum<half>(red_f16, tmp_f16, work_f16, static_cast<int32_t>(ch_elems_pad));
                                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                                    const uint32_t add_n11 = static_cast<uint32_t>(
                                        static_cast<int32_t>(static_cast<float>(red_f16.GetValue(0u)) + 0.5f)
                                    );
                                    const uint32_t cur_n11 = n11_acc[cell] + add_n11;
                                    n11_acc[cell] = cur_n11;
                                    if (cur_n11 > up[cell] || cur_n11 + rem < lo[cell]) {
                                        act[cell] = 0u;
                                    } else {
                                        any_surviving = true;
                                    }
                                }
                            }
                        }

                        // Pass 2: exact FP32 y11 only when at least one pair survived min_cell.
                        if (any_surviving) {
                            for (uint32_t ch = 0u; ch < n_chunks_; ++ch) {
                                const uint32_t ch_start = ch * kChunkSamples;
                                const uint32_t ch_elems = (n_ - ch_start < kChunkSamples)
                                    ? (n_ - ch_start) : kChunkSamples;
                                const uint32_t ch_elems_pad = (ch_elems + 63u) & ~63u;
                                const uint32_t ch_u16_off = ch * kChunkU16;
                                for (uint32_t lr = 0u; lr < cur_a; ++lr) {
                                    const uint32_t a_off = lr * stride_u16 + ch_u16_off;
                                    for (uint32_t lc = 0u; lc < cur_b; ++lc) {
                                        const uint32_t cell = (lr << 4u) | lc;
                                        if (!act[cell]) continue;
                                        const uint32_t b_off = lc * stride_u16 + ch_u16_off;
                                        AscendC::And(inter_u16, a_u16[a_off], b_u16[b_off], static_cast<int32_t>(kChunkU16));
                                        AscendC::PipeBarrier<PIPE_V>();
                                        AscendC::Select(
                                            tmp_f32, inter_u8, y_cached[ch_start], 0.0f,
                                            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
                                            static_cast<int32_t>(ch_elems_pad)
                                        );
                                        AscendC::PipeBarrier<PIPE_V>();
                                        AscendC::ReduceSum<float>(red_f32, tmp_f32, work_f32, static_cast<int32_t>(ch_elems_pad));
                                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                                        y11_acc[cell] += red_f32.GetValue(0u);
                                    }
                                }
                            }
                        }
                    } else {
                        // min_cell == 0: fused single pass for n11 and y11.
                        for (uint32_t ch = 0u; ch < n_chunks_; ++ch) {
                            const uint32_t ch_start = ch * kChunkSamples;
                            const uint32_t ch_elems = (n_ - ch_start < kChunkSamples)
                                ? (n_ - ch_start) : kChunkSamples;
                            const uint32_t ch_elems_f16 = (ch_elems + 127u) & ~127u;
                            const uint32_t ch_elems_f32 = (ch_elems + 63u) & ~63u;
                            const uint32_t ch_u16_off = ch * kChunkU16;
                            const AscendC::LocalTensor<half>& cur_ones =
                                (ch_elems < kChunkSamples) ? ones_tail_f16 : ones_f16;
                            for (uint32_t lr = 0u; lr < cur_a; ++lr) {
                                const uint32_t a_off = lr * stride_u16 + ch_u16_off;
                                for (uint32_t lc = 0u; lc < cur_b; ++lc) {
                                    const uint32_t cell = (lr << 4u) | lc;
                                    if (!act[cell]) continue;
                                    const uint32_t b_off = lc * stride_u16 + ch_u16_off;
                                    AscendC::And(inter_u16, a_u16[a_off], b_u16[b_off], static_cast<int32_t>(kChunkU16));
                                    AscendC::PipeBarrier<PIPE_V>();
                                    AscendC::Select(
                                        tmp_f16, inter_u8, cur_ones, static_cast<half>(0.0f),
                                        AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
                                        static_cast<int32_t>(ch_elems_f16)
                                    );
                                    AscendC::PipeBarrier<PIPE_V>();
                                    AscendC::ReduceSum<half>(red_f16, tmp_f16, work_f16, static_cast<int32_t>(ch_elems_f16));
                                    AscendC::Select(
                                        tmp_f32, inter_u8, y_cached[ch_start], 0.0f,
                                        AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
                                        static_cast<int32_t>(ch_elems_f32)
                                    );
                                    AscendC::PipeBarrier<PIPE_V>();
                                    AscendC::ReduceSum<float>(red_f32, tmp_f32, work_f32, static_cast<int32_t>(ch_elems_f32));
                                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                                    n11_acc[cell] += static_cast<uint32_t>(
                                        static_cast<int32_t>(static_cast<float>(red_f16.GetValue(0u)) + 0.5f)
                                    );
                                    y11_acc[cell] += red_f32.GetValue(0u);
                                }
                            }
                        }
                    }

                    bits_a_queue_.FreeTensor(a_u16);
                    if (!same_block) {
                        bits_b_queue_.FreeTensor(b_u16);
                    }
                } else {
                    // Streaming path for n > 4096: stream 1024-sample chunks of bits & y_f32.
                    const uint32_t stride_u16 = kChunkU16;
                    for (uint32_t ch = 0u; ch < n_chunks_; ++ch) {
                        const uint32_t ch_start = ch * kChunkSamples;
                        const uint32_t ch_elems = (n_ - ch_start < kChunkSamples)
                            ? (n_ - ch_start) : kChunkSamples;
                        const uint32_t ch_bytes = (ch_elems + 7u) / 8u;
                        const uint32_t ch_elems_f16 = (ch_elems + 127u) & ~127u;
                        const uint32_t ch_elems_f32 = (ch_elems + 63u) & ~63u;
                        const uint32_t processed = ch_start + ch_elems;
                        const uint32_t rem = (processed < n_) ? (n_ - processed) : 0u;

                        LoadBitsPanel16(i0, cur_a, ch * kChunkBytes, ch_bytes, bits_a_queue_);
                        if (!same_block) {
                            LoadBitsPanel16(j0, cur_b, ch * kChunkBytes, ch_bytes, bits_b_queue_);
                        }
                        LoadYChunk(ch_start, ch_elems, kChunkSamples);
                        AscendC::LocalTensor<uint16_t> a_u16 = bits_a_queue_.DeQue<uint16_t>();
                        AscendC::LocalTensor<uint16_t> b_u16 = same_block
                            ? a_u16
                            : bits_b_queue_.DeQue<uint16_t>();
                        AscendC::LocalTensor<float> y_ch = y_queue_.DeQue<float>();

                        const AscendC::LocalTensor<half>& cur_ones =
                            (ch_elems < kChunkSamples) ? ones_tail_f16 : ones_f16;

                        bool any_remaining = false;
                        for (uint32_t lr = 0u; lr < cur_a; ++lr) {
                            const uint32_t a_off = lr * stride_u16;
                            for (uint32_t lc = 0u; lc < cur_b; ++lc) {
                                const uint32_t cell = (lr << 4u) | lc;
                                if (!act[cell]) continue;
                                const uint32_t b_off = lc * stride_u16;
                                AscendC::And(inter_u16, a_u16[a_off], b_u16[b_off], static_cast<int32_t>(kChunkU16));
                                AscendC::PipeBarrier<PIPE_V>();
                                AscendC::Select(
                                    tmp_f16, inter_u8, cur_ones, static_cast<half>(0.0f),
                                    AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
                                    static_cast<int32_t>(ch_elems_f16)
                                );
                                AscendC::PipeBarrier<PIPE_V>();
                                AscendC::ReduceSum<half>(red_f16, tmp_f16, work_f16, static_cast<int32_t>(ch_elems_f16));
                                AscendC::Select(
                                    tmp_f32, inter_u8, y_ch, 0.0f,
                                    AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
                                    static_cast<int32_t>(ch_elems_f32)
                                );
                                AscendC::PipeBarrier<PIPE_V>();
                                AscendC::ReduceSum<float>(red_f32, tmp_f32, work_f32, static_cast<int32_t>(ch_elems_f32));
                                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                                const uint32_t cur_n11 = n11_acc[cell] + static_cast<uint32_t>(
                                    static_cast<int32_t>(static_cast<float>(red_f16.GetValue(0u)) + 0.5f)
                                );
                                n11_acc[cell] = cur_n11;
                                y11_acc[cell] += red_f32.GetValue(0u);
                                if (min_cell_ > 0u && (cur_n11 > up[cell] || cur_n11 + rem < lo[cell])) {
                                    act[cell] = 0u;
                                } else {
                                    any_remaining = true;
                                }
                            }
                        }

                        bits_a_queue_.FreeTensor(a_u16);
                        if (!same_block) {
                            bits_b_queue_.FreeTensor(b_u16);
                        }
                        y_queue_.FreeTensor(y_ch);
                        if (!any_remaining) {
                            break;
                        }
                    }
                }
            }

            // 5. Score surviving pairs and emit either 48B summary or 256 FP32 scores.
            if (reduce_mode_) {
                float m1 = -1.0f;
                float m2 = -1.0f;
                uint16_t c1 = static_cast<uint16_t>(0xFFFFu);
                uint16_t scored_cnt = 0u;
                uint32_t anom = 0u;
                uint16_t valid_rows[16];
                for (uint32_t lr = 0u; lr < 16u; ++lr) {
                    uint16_t row_mask = 0u;
                    const int32_t na = static_cast<int32_t>(na_arr[lr]);
                    const float ya = ya_arr[lr];
                    for (uint32_t lc = 0u; lc < 16u; ++lc) {
                        const uint32_t cell = (lr << 4u) | lc;
                        if (!act[cell]) continue;
                        const uint32_t n11 = n11_acc[cell];
                        if (n11 < lo[cell] || n11 > up[cell]) continue;
                        const float val = score_max6_pair_f32_dev(
                            na, static_cast<int32_t>(nb_arr[lc]), static_cast<int32_t>(n11),
                            ya, yb_arr[lc], y11_acc[cell],
                            n_i, n_f, inv_n, total_y_, total_y_fin_, n_logic_
                        );
                        if (is_finite_f32_dev(val) && val >= 0.0f) {
                            row_mask |= static_cast<uint16_t>(1u << lc);
                            ++scored_cnt;
                            const uint16_t cell_id = static_cast<uint16_t>(cell);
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
                            anom = 1u;
                        }
                    }
                    valid_rows[lr] = row_mask;
                }

                AscendC::LocalTensor<uint8_t> out_loc = out_queue_.AllocTensor<uint8_t>();
                AscendC::LocalTensor<float> out_f32 = out_loc.ReinterpretCast<float>();
                AscendC::LocalTensor<uint16_t> out_u16 = out_loc.ReinterpretCast<uint16_t>();
                AscendC::LocalTensor<uint32_t> out_u32 = out_loc.ReinterpretCast<uint32_t>();
                out_f32.SetValue(0u, m1);
                out_f32.SetValue(1u, m2);
                out_u16.SetValue(4u, c1);
                out_u16.SetValue(5u, scored_cnt);
                out_u32.SetValue(3u, anom);
                for (uint32_t lr = 0u; lr < 16u; ++lr) {
                    out_u16.SetValue(8u + lr, valid_rows[lr]);
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
                out_queue_.EnQue(out_loc);

                AscendC::LocalTensor<uint8_t> out_send = out_queue_.DeQue<uint8_t>();
                AscendC::DataCopyExtParams cp_out{1, kSummaryBytes, 0, 0, 0};
                AscendC::DataCopyPad(
                    out_u8_gm_[static_cast<uint64_t>(blk) * static_cast<uint64_t>(kSummaryBytes)],
                    out_send,
                    cp_out
                );
                out_queue_.FreeTensor(out_send);
            } else {
                AscendC::LocalTensor<float> out_loc = out_queue_.AllocTensor<float>();
                for (uint32_t lr = 0u; lr < 16u; ++lr) {
                    const int32_t na = static_cast<int32_t>(na_arr[lr]);
                    const float ya = ya_arr[lr];
                    for (uint32_t lc = 0u; lc < 16u; ++lc) {
                        const uint32_t cell = (lr << 4u) | lc;
                        float val = -1.0f;
                        if (act[cell]) {
                            const uint32_t n11 = n11_acc[cell];
                            if (n11 >= lo[cell] && n11 <= up[cell]) {
                                val = score_max6_pair_f32_dev(
                                    na, static_cast<int32_t>(nb_arr[lc]), static_cast<int32_t>(n11),
                                    ya, yb_arr[lc], y11_acc[cell],
                                    n_i, n_f, inv_n, total_y_, total_y_fin_, n_logic_
                                );
                            }
                        }
                        out_loc.SetValue(cell, val);
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
                out_queue_.EnQue(out_loc);

                AscendC::LocalTensor<float> out_send = out_queue_.DeQue<float>();
                AscendC::DataCopyExtParams cp_out{
                    1, static_cast<uint32_t>(256u * sizeof(float)), 0, 0, 0
                };
                AscendC::DataCopyPad(
                    out_f32_gm_[static_cast<uint64_t>(blk) * 256ull],
                    out_send,
                    cp_out
                );
                out_queue_.FreeTensor(out_send);
            }
        }

        if (cache_all_) {
            y_queue_.FreeTensor(y_cached);
        }
    }

private:
    __aicore__ inline void LoadYChunk(uint32_t y_start, uint32_t cur_elems, uint32_t total_ub_elems) {
        AscendC::LocalTensor<float> y_loc = y_queue_.AllocTensor<float>();
        if (cur_elems < total_ub_elems) {
            AscendC::Duplicate(y_loc, 0.0f, static_cast<int32_t>(total_ub_elems));
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::DataCopyExtParams cp{
            1, static_cast<uint32_t>(cur_elems * sizeof(float)), 0, 0, 0
        };
        AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
        AscendC::DataCopyPad(y_loc, y_gm_[static_cast<uint64_t>(y_start)], cp, pad);
        y_queue_.EnQue(y_loc);
    }

    __aicore__ inline void LoadMeta16(
        uint32_t row0,
        uint32_t cur_rows,
        AscendC::TQue<AscendC::TPosition::VECIN, 1>& n1_q,
        AscendC::TQue<AscendC::TPosition::VECIN, 1>& y1_q
    ) {
        AscendC::LocalTensor<uint32_t> n1_in = n1_q.AllocTensor<uint32_t>();
        AscendC::DataCopyExtParams cp_n1{
            1, static_cast<uint32_t>(cur_rows * sizeof(uint32_t)), 0, 0, 0
        };
        AscendC::DataCopyPadExtParams<uint32_t> pad_n1{false, 0, 0, 0u};
        AscendC::DataCopyPad(n1_in, n1_gm_[static_cast<uint64_t>(row0)], cp_n1, pad_n1);
        n1_q.EnQue(n1_in);

        AscendC::LocalTensor<float> y1_in = y1_q.AllocTensor<float>();
        AscendC::DataCopyExtParams cp_y1{
            1, static_cast<uint32_t>(cur_rows * sizeof(float)), 0, 0, 0
        };
        AscendC::DataCopyPadExtParams<float> pad_y1{false, 0, 0, 0.0f};
        AscendC::DataCopyPad(y1_in, y1_gm_[static_cast<uint64_t>(row0)], cp_y1, pad_y1);
        y1_q.EnQue(y1_in);
    }

    __aicore__ inline void LoadBitsPanel16(
        uint32_t row0,
        uint32_t cur_rows,
        uint32_t byte_off,
        uint32_t cur_bytes,
        AscendC::TQue<AscendC::TPosition::VECIN, 1>& q
    ) {
        AscendC::LocalTensor<uint8_t> dst = q.AllocTensor<uint8_t>();
        AscendC::Duplicate(
            dst.ReinterpretCast<uint16_t>(),
            static_cast<uint16_t>(0u),
            static_cast<int32_t>((16u * bits_row_stride_) >> 1u)
        );
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyExtParams cp{1, cur_bytes, 0, 0, 0};
        AscendC::DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0u};
        for (uint32_t r = 0u; r < cur_rows; ++r) {
            const uint64_t gm_off =
                static_cast<uint64_t>(row0 + r) * static_cast<uint64_t>(row_bytes_)
                + static_cast<uint64_t>(byte_off);
            AscendC::DataCopyPad(dst[r * bits_row_stride_], bits_gm_[gm_off], cp, pad);
        }
        q.EnQue(dst);
    }

    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> y_queue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> bits_a_queue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> bits_b_queue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> n1_a_queue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> n1_b_queue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> y1_a_queue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> y1_b_queue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> blk_pair_queue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> out_queue_;

    AscendC::TBuf<AscendC::TPosition::VECCALC> ones_f16_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ones_tail_f16_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> inter_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_f16_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> work_f16_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> red_f16_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_f32_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> work_f32_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> red_f32_buf_;

    AscendC::GlobalTensor<uint8_t> bits_gm_;
    AscendC::GlobalTensor<uint32_t> n1_gm_;
    AscendC::GlobalTensor<float> y1_gm_;
    AscendC::GlobalTensor<float> y_gm_;
    AscendC::GlobalTensor<uint32_t> blk_gm_;
    AscendC::GlobalTensor<uint8_t> out_u8_gm_;
    AscendC::GlobalTensor<float> out_f32_gm_;

    uint32_t blk_begin_ = 0u;
    uint32_t blk_end_ = 0u;
    uint32_t m_rows_ = 0u;
    uint32_t row_bytes_ = 0u;
    uint32_t n_ = 0u;
    uint32_t needed_bytes_ = 0u;
    uint32_t bits_row_stride_ = 0u;
    uint32_t n_chunks_ = 0u;
    float total_y_ = 0.0f;
    bool total_y_fin_ = false;
    uint32_t min_cell_ = 0u;
    uint32_t n_logic_ = 5u;
    bool reduce_mode_ = true;
    bool cache_all_ = false;
};

} // namespace

extern "C" __global__ __aicore__ void jx_ascendc_max6_bitset_blocks_kernel(
    GM_ADDR d_bits,
    GM_ADDR d_n1,
    GM_ADDR d_y1,
    GM_ADDR d_y_f32,
    GM_ADDR d_block_list,
    GM_ADDR d_out,
    uint32_t m_rows,
    uint32_t row_words,
    uint32_t n,
    float total_y,
    uint32_t min_cell,
    uint32_t include_xor,
    uint32_t num_blocks,
    uint32_t reduce_mode
) {
    Max6BitsetBlocksKernel op;
    op.Init(
        d_bits, d_n1, d_y1, d_y_f32, d_block_list, d_out,
        m_rows, row_words, n, total_y, min_cell, include_xor, num_blocks, reduce_mode
    );
    op.Process();
}

#ifndef __CCE_KT_TEST__
extern "C" int jx_ascendc_max6_bitset_blocks_reduce_f32(
    void* stream,
    const uint64_t* d_bits,
    const uint32_t* d_n1,
    const float* d_y1,
    const float* d_y_f32,
    const uint32_t* d_block_list,
    void* d_out_summaries,
    uint32_t m_rows,
    uint32_t row_words,
    uint32_t n,
    float total_y,
    uint32_t min_cell,
    uint32_t include_xor,
    uint32_t num_blocks,
    uint32_t block_dim
) {
    if (!d_bits || !d_n1 || !d_y1 || !d_y_f32 || !d_block_list || !d_out_summaries ||
        m_rows == 0u || row_words == 0u || n == 0u || num_blocks == 0u) {
        return -1;
    }
    uint32_t launch_blocks = (block_dim > 0u) ? block_dim : 40u;
    if (launch_blocks > num_blocks) {
        launch_blocks = num_blocks;
    }
    jx_ascendc_max6_bitset_blocks_kernel<<<launch_blocks, nullptr, stream>>>(
        const_cast<uint64_t*>(d_bits),
        const_cast<uint32_t*>(d_n1),
        const_cast<float*>(d_y1),
        const_cast<float*>(d_y_f32),
        const_cast<uint32_t*>(d_block_list),
        d_out_summaries,
        m_rows,
        row_words,
        n,
        total_y,
        min_cell,
        include_xor,
        num_blocks,
        1u
    );
    return 0;
}

extern "C" int jx_ascendc_max6_bitset_blocks_f32(
    void* stream,
    const uint64_t* d_bits,
    const uint32_t* d_n1,
    const float* d_y1,
    const float* d_y_f32,
    const uint32_t* d_block_list,
    float* d_out_scores,
    uint32_t m_rows,
    uint32_t row_words,
    uint32_t n,
    float total_y,
    uint32_t min_cell,
    uint32_t include_xor,
    uint32_t num_blocks,
    uint32_t block_dim
) {
    if (!d_bits || !d_n1 || !d_y1 || !d_y_f32 || !d_block_list || !d_out_scores ||
        m_rows == 0u || row_words == 0u || n == 0u || num_blocks == 0u) {
        return -1;
    }
    uint32_t launch_blocks = (block_dim > 0u) ? block_dim : 40u;
    if (launch_blocks > num_blocks) {
        launch_blocks = num_blocks;
    }
    jx_ascendc_max6_bitset_blocks_kernel<<<launch_blocks, nullptr, stream>>>(
        const_cast<uint64_t*>(d_bits),
        const_cast<uint32_t*>(d_n1),
        const_cast<float*>(d_y1),
        const_cast<float*>(d_y_f32),
        const_cast<uint32_t*>(d_block_list),
        d_out_scores,
        m_rows,
        row_words,
        n,
        total_y,
        min_cell,
        include_xor,
        num_blocks,
        0u
    );
    return 0;
}
#endif // !__CCE_KT_TEST__

// =============================================================================
// Heterogeneous Cube + Vector All-On-Device Pipeline Kernels:
//   1. Max6UnpackPanelF32Kernel: 1-bit HBM bits -> [B_s; BY_s] FP32 panel in HBM
//   2. Max6ScoreReduceSuperTileKernel: HBM [n11; y11] -> 64-lane SIMD 6-gate
//      scoring + 48B GarfieldBlockSummary per 16x16 block (zero per-pair V_S)
// =============================================================================

namespace {

constexpr uint32_t kUnpackVecChunk = 2048u;             // 2048 samples = 8 KB FP32
constexpr uint32_t kUnpackVecBytes = kUnpackVecChunk / 8u; // 256 B bitmask (32B-aligned)
constexpr uint32_t kUnpackMaxCachedY = 4096u;           // 16 KB y_f32 cached in UB

class Max6UnpackPanelF32Kernel {
public:
    __aicore__ inline Max6UnpackPanelF32Kernel() {}

    __aicore__ inline void Init(
        GM_ADDR d_bits,
        GM_ADDR d_y_f32,
        GM_ADDR d_panel,
        uint32_t m_rows,
        uint32_t row_words,
        uint32_t n,
        uint32_t super_rows
    ) {
        const uint32_t block_idx = AscendC::GetBlockIdx();
        const uint32_t block_num = AscendC::GetBlockNum();
        const uint32_t rows_per_core = (m_rows + block_num - 1u) / block_num;
        row_begin_ = block_idx * rows_per_core;
        row_end_ = row_begin_ + rows_per_core;
        if (row_end_ > m_rows) {
            row_end_ = m_rows;
        }

        m_rows_ = m_rows;
        row_bytes_ = row_words * 8u;
        n_ = n;
        super_rows_ = super_rows;
        cache_y_ = (n <= kUnpackMaxCachedY);
        n_chunks_ = (n + kUnpackVecChunk - 1u) / kUnpackVecChunk;

        bits_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(d_bits));
        y_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_y_f32));
        panel_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_panel));

        // Total UB: ~64 KB (double-buffered outputs + cached y_f32).
        const uint32_t y_ub_elems = cache_y_ ? (n_chunks_ * kUnpackVecChunk) : kUnpackVecChunk;
        pipe_.InitBuffer(y_queue_, 1, y_ub_elems * sizeof(float));
        pipe_.InitBuffer(in_bits_queue_, 2, kUnpackVecBytes);
        pipe_.InitBuffer(out_b_queue_, 2, kUnpackVecChunk * sizeof(float));
        pipe_.InitBuffer(out_by_queue_, 2, kUnpackVecChunk * sizeof(float));
        pipe_.InitBuffer(ones_f32_buf_, kUnpackVecChunk * sizeof(float));

        AscendC::LocalTensor<float> ones_f32 = ones_f32_buf_.Get<float>();
        AscendC::Duplicate(ones_f32, 1.0f, static_cast<int32_t>(kUnpackVecChunk));
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Process() {
        if (row_begin_ >= row_end_) {
            return;
        }
        AscendC::LocalTensor<float> y_cached;
        if (cache_y_) {
            LoadY(0u, n_, n_chunks_ * kUnpackVecChunk);
            y_cached = y_queue_.DeQue<float>();
        }
        AscendC::LocalTensor<float> ones_f32 = ones_f32_buf_.Get<float>();

        for (uint32_t r = row_begin_; r < row_end_; ++r) {
            const uint32_t s = r / super_rows_;
            const uint32_t row0 = s * super_rows_;
            const uint32_t rem_rows = m_rows_ - row0;
            const uint32_t cur_m = (rem_rows < super_rows_) ? rem_rows : super_rows_;
            const uint32_t local_r = r - row0;
            const uint64_t b_row_off =
                (static_cast<uint64_t>(row0) * 2ull + static_cast<uint64_t>(local_r))
                * static_cast<uint64_t>(n_);
            const uint64_t by_row_off =
                b_row_off + static_cast<uint64_t>(cur_m) * static_cast<uint64_t>(n_);
            const uint64_t gm_bits_row =
                static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes_);

            for (uint32_t ch = 0u; ch < n_chunks_; ++ch) {
                const uint32_t col0 = ch * kUnpackVecChunk;
                const uint32_t rem_cols = n_ - col0;
                const uint32_t cur_elems = (rem_cols < kUnpackVecChunk) ? rem_cols : kUnpackVecChunk;
                const uint32_t cur_bytes = (cur_elems + 7u) / 8u;
                const uint32_t cur_pad = (cur_elems + 63u) & ~63u;

                {
                    AscendC::LocalTensor<uint8_t> bits_in = in_bits_queue_.AllocTensor<uint8_t>();
                    AscendC::DataCopyExtParams cp{1, cur_bytes, 0, 0, 0};
                    AscendC::DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0u};
                    AscendC::DataCopyPad(
                        bits_in,
                        bits_gm_[gm_bits_row + static_cast<uint64_t>(ch) * kUnpackVecBytes],
                        cp,
                        pad
                    );
                    in_bits_queue_.EnQue(bits_in);
                }

                AscendC::LocalTensor<float> y_ch;
                if (!cache_y_) {
                    LoadY(col0, cur_elems, kUnpackVecChunk);
                    y_ch = y_queue_.DeQue<float>();
                }

                AscendC::LocalTensor<uint8_t> bits_loc = in_bits_queue_.DeQue<uint8_t>();
                AscendC::LocalTensor<float> b_out = out_b_queue_.AllocTensor<float>();
                AscendC::LocalTensor<float> by_out = out_by_queue_.AllocTensor<float>();

                AscendC::Select(
                    b_out, bits_loc, ones_f32, 0.0f,
                    AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
                    static_cast<int32_t>(cur_pad)
                );
                AscendC::Select(
                    by_out, bits_loc, cache_y_ ? y_cached[col0] : y_ch, 0.0f,
                    AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
                    static_cast<int32_t>(cur_pad)
                );

                out_b_queue_.EnQue(b_out);
                out_by_queue_.EnQue(by_out);
                in_bits_queue_.FreeTensor(bits_loc);
                if (!cache_y_) {
                    y_queue_.FreeTensor(y_ch);
                }

                AscendC::LocalTensor<float> b_send = out_b_queue_.DeQue<float>();
                AscendC::LocalTensor<float> by_send = out_by_queue_.DeQue<float>();
                AscendC::DataCopyExtParams cp_out{
                    1, static_cast<uint32_t>(cur_elems * sizeof(float)), 0, 0, 0
                };
                AscendC::DataCopyPad(panel_gm_[b_row_off + col0], b_send, cp_out);
                AscendC::DataCopyPad(panel_gm_[by_row_off + col0], by_send, cp_out);
                out_b_queue_.FreeTensor(b_send);
                out_by_queue_.FreeTensor(by_send);
            }
        }

        if (cache_y_) {
            y_queue_.FreeTensor(y_cached);
        }
    }

private:
    __aicore__ inline void LoadY(uint32_t col0, uint32_t cur_elems, uint32_t total_ub_elems) {
        AscendC::LocalTensor<float> y_loc = y_queue_.AllocTensor<float>();
        if (cur_elems < total_ub_elems) {
            AscendC::Duplicate(y_loc, 0.0f, static_cast<int32_t>(total_ub_elems));
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::DataCopyExtParams cp{
            1, static_cast<uint32_t>(cur_elems * sizeof(float)), 0, 0, 0
        };
        AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
        AscendC::DataCopyPad(y_loc, y_gm_[static_cast<uint64_t>(col0)], cp, pad);
        y_queue_.EnQue(y_loc);
    }

    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> y_queue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 2> in_bits_queue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> out_b_queue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> out_by_queue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ones_f32_buf_;

    AscendC::GlobalTensor<uint8_t> bits_gm_;
    AscendC::GlobalTensor<float> y_gm_;
    AscendC::GlobalTensor<float> panel_gm_;

    uint32_t row_begin_ = 0u;
    uint32_t row_end_ = 0u;
    uint32_t m_rows_ = 0u;
    uint32_t row_bytes_ = 0u;
    uint32_t n_ = 0u;
    uint32_t super_rows_ = 512u;
    uint32_t n_chunks_ = 0u;
    bool cache_y_ = false;
};

class Max6ScoreReduceSuperTileKernel {
public:
    __aicore__ inline Max6ScoreReduceSuperTileKernel() {}

    __aicore__ inline void Init(
        GM_ADDR d_tile_out,
        GM_ADDR d_n1,
        GM_ADDR d_y1,
        GM_ADDR d_block_list,
        GM_ADDR d_tile_blk_indices,
        GM_ADDR d_out_summaries,
        uint32_t cur_a,
        uint32_t cur_b,
        uint32_t super_blk_mask,
        uint32_t m_rows,
        uint32_t n,
        float total_y,
        uint32_t min_cell,
        uint32_t include_xor,
        uint32_t n_tile_blks,
        uint32_t reduce_mode
    ) {
        (void)d_block_list;
        const uint32_t block_idx = AscendC::GetBlockIdx();
        const uint32_t block_num = AscendC::GetBlockNum();
        const uint32_t blks_per_core = (n_tile_blks + block_num - 1u) / block_num;
        idx_begin_ = block_idx * blks_per_core;
        idx_end_ = idx_begin_ + blks_per_core;
        if (idx_end_ > n_tile_blks) {
            idx_end_ = n_tile_blks;
        }

        cur_a_ = cur_a;
        cur_b_ = cur_b;
        tile_elems_ = static_cast<uint64_t>(cur_a) * static_cast<uint64_t>(cur_b);
        super_blk_mask_ = super_blk_mask;
        m_rows_ = m_rows;
        n_ = n;
        total_y_ = total_y;
        total_y_fin_ = is_finite_f32_dev(total_y);
        min_cell_ = min_cell;
        n_logic_ = (include_xor != 0u) ? 5u : 4u;
        reduce_mode_ = (reduce_mode != 0u);

        tile_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_tile_out));
        n1_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(d_n1));
        y1_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_y1));
        // Packed sorted block metadata: [blk_idx, bi, bj, 0] per block (16B/block).
        tile_meta_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(d_tile_blk_indices));
        out_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(d_out_summaries));
        out_f32_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_out_summaries));

        // Total UB: ~44 KB (well within 910B3's 192 KB UB).
        // Keep total VECIN slots <= 4 (strictly below 910B's 8 hardware event IDs/pipe):
        //   tile_queue_(2) [n11|y11] + meta_ab_queue_(1) [n1a|y1a|n1b|y1b] + meta_chunk_queue_(1) = 4.
        constexpr uint32_t kBlk256Bytes = 256u * sizeof(float); // 1024 B
        pipe_.InitBuffer(tile_queue_, 2, 2u * kBlk256Bytes);
        pipe_.InitBuffer(meta_ab_queue_, 1, 64u * sizeof(uint32_t)); // 4 x 64B (32B-aligned)
        pipe_.InitBuffer(meta_chunk_queue_, 1, kMetaChunk * 4u * sizeof(uint32_t));
        pipe_.InitBuffer(out_queue_, 2, reduce_mode_ ? 64u : kBlk256Bytes);

        // Constant 256-float vectors.
        pipe_.InitBuffer(zero_buf_, kBlk256Bytes);
        pipe_.InitBuffer(half_buf_, kBlk256Bytes);
        pipe_.InitBuffer(one_buf_, kBlk256Bytes);
        pipe_.InitBuffer(neg1_5_buf_, kBlk256Bytes);
        pipe_.InitBuffer(upper_tri_buf_, kBlk256Bytes);
        pipe_.InitBuffer(min_cell_buf_, kBlk256Bytes);
        pipe_.InitBuffer(n_f_buf_, kBlk256Bytes);
        pipe_.InitBuffer(tot_y_buf_, kBlk256Bytes);

        // Per-block 256-float working buffers.
        pipe_.InitBuffer(na_buf_, kBlk256Bytes);
        pipe_.InitBuffer(nb_buf_, kBlk256Bytes);
        pipe_.InitBuffer(ya_buf_, kBlk256Bytes);
        pipe_.InitBuffer(yb_buf_, kBlk256Bytes);
        pipe_.InitBuffer(valid_ij_buf_, kBlk256Bytes);
        pipe_.InitBuffer(n11_i32_buf_, kBlk256Bytes);
        pipe_.InitBuffer(c0_buf_, kBlk256Bytes);
        pipe_.InitBuffer(c1_buf_, kBlk256Bytes);
        pipe_.InitBuffer(c2_buf_, kBlk256Bytes);
        pipe_.InitBuffer(c3_buf_, kBlk256Bytes);
        pipe_.InitBuffer(c4_buf_, kBlk256Bytes);
        pipe_.InitBuffer(s0_buf_, kBlk256Bytes);
        pipe_.InitBuffer(s1_buf_, kBlk256Bytes);
        pipe_.InitBuffer(s2_buf_, kBlk256Bytes);
        pipe_.InitBuffer(s4_buf_, kBlk256Bytes);
        pipe_.InitBuffer(min_c_buf_, kBlk256Bytes);
        pipe_.InitBuffer(best_buf_, kBlk256Bytes);
        pipe_.InitBuffer(tmp_a_buf_, kBlk256Bytes);
        pipe_.InitBuffer(tmp_b_buf_, kBlk256Bytes);
        pipe_.InitBuffer(tmp_c_buf_, kBlk256Bytes);
        pipe_.InitBuffer(tmp_d_buf_, kBlk256Bytes);
        pipe_.InitBuffer(inv0_buf_, kBlk256Bytes);
        pipe_.InitBuffer(inv1_buf_, kBlk256Bytes);
        pipe_.InitBuffer(inv2_buf_, kBlk256Bytes);
        pipe_.InitBuffer(inv3_buf_, kBlk256Bytes);

        // 256-bit (32-byte) masks (64B padded).
        pipe_.InitBuffer(mask_a_buf_, 64u);
        pipe_.InitBuffer(mask_b_buf_, 64u);
        pipe_.InitBuffer(mask_c_buf_, 64u);
        pipe_.InitBuffer(mask_geom_buf_, 64u);
        pipe_.InitBuffer(mask_n11_fin_buf_, 64u);

        const float n_f = static_cast<float>(static_cast<int32_t>(n_));
        const float min_cell_f = (min_cell_ > n_)
            ? (n_f + 1.0f)
            : static_cast<float>(static_cast<int32_t>(min_cell_));
        AscendC::Duplicate(zero_buf_.Get<float>(), 0.0f, 256);
        AscendC::Duplicate(half_buf_.Get<float>(), 0.5f, 256);
        AscendC::Duplicate(one_buf_.Get<float>(), 1.0f, 256);
        AscendC::Duplicate(neg1_5_buf_.Get<float>(), -1.5f, 256);
        AscendC::Duplicate(min_cell_buf_.Get<float>(), min_cell_f, 256);
        AscendC::Duplicate(n_f_buf_.Get<float>(), n_f, 256);
        AscendC::Duplicate(tot_y_buf_.Get<float>(), total_y_, 256);

        // Precompute strict upper-triangular 16x16 mask for diagonal blocks (bi == bj).
        AscendC::LocalTensor<float> upper_tri = upper_tri_buf_.Get<float>();
        AscendC::Duplicate(upper_tri, 0.0f, 256);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        for (uint32_t lr = 0u; lr < 16u; ++lr) {
            for (uint32_t lc = lr + 1u; lc < 16u; ++lc) {
                upper_tri.SetValue((lr << 4u) | lc, 1.0f);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Process() {
        if (idx_begin_ >= idx_end_) {
            return;
        }

        const float n_f = static_cast<float>(static_cast<int32_t>(n_));
        const float inv_n = 1.0f / n_f;
        const float tot_over_n = total_y_ * inv_n;

        AscendC::LocalTensor<float> zero_v = zero_buf_.Get<float>();
        AscendC::LocalTensor<float> half_v = half_buf_.Get<float>();
        AscendC::LocalTensor<float> one_v = one_buf_.Get<float>();
        AscendC::LocalTensor<float> neg1_5_v = neg1_5_buf_.Get<float>();
        AscendC::LocalTensor<float> upper_tri_v = upper_tri_buf_.Get<float>();
        AscendC::LocalTensor<float> min_cell_v = min_cell_buf_.Get<float>();
        AscendC::LocalTensor<float> n_f_v = n_f_buf_.Get<float>();
        AscendC::LocalTensor<float> tot_y_v = tot_y_buf_.Get<float>();

        AscendC::LocalTensor<float> na_v = na_buf_.Get<float>();
        AscendC::LocalTensor<float> nb_v = nb_buf_.Get<float>();
        AscendC::LocalTensor<float> ya_v = ya_buf_.Get<float>();
        AscendC::LocalTensor<float> yb_v = yb_buf_.Get<float>();
        AscendC::LocalTensor<float> valid_ij_v = valid_ij_buf_.Get<float>();
        AscendC::LocalTensor<int32_t> n11_i32 = n11_i32_buf_.Get<int32_t>();
        AscendC::LocalTensor<float> c0 = c0_buf_.Get<float>();
        AscendC::LocalTensor<float> c1 = c1_buf_.Get<float>();
        AscendC::LocalTensor<float> c2 = c2_buf_.Get<float>();
        AscendC::LocalTensor<float> c3 = c3_buf_.Get<float>();
        AscendC::LocalTensor<float> c4 = c4_buf_.Get<float>();
        AscendC::LocalTensor<float> s0 = s0_buf_.Get<float>();
        AscendC::LocalTensor<float> s1 = s1_buf_.Get<float>();
        AscendC::LocalTensor<float> s2 = s2_buf_.Get<float>();
        AscendC::LocalTensor<float> s4 = s4_buf_.Get<float>();
        AscendC::LocalTensor<float> min_c = min_c_buf_.Get<float>();
        AscendC::LocalTensor<float> best = best_buf_.Get<float>();
        AscendC::LocalTensor<float> tmp_a = tmp_a_buf_.Get<float>();
        AscendC::LocalTensor<float> tmp_b = tmp_b_buf_.Get<float>();
        AscendC::LocalTensor<float> tmp_c = tmp_c_buf_.Get<float>();
        AscendC::LocalTensor<float> tmp_d = tmp_d_buf_.Get<float>();
        AscendC::LocalTensor<float> inv0 = inv0_buf_.Get<float>();
        AscendC::LocalTensor<float> inv1 = inv1_buf_.Get<float>();
        AscendC::LocalTensor<float> inv2 = inv2_buf_.Get<float>();
        AscendC::LocalTensor<float> inv3 = inv3_buf_.Get<float>();

        AscendC::LocalTensor<uint8_t> mask_a_u8 = mask_a_buf_.Get<uint8_t>();
        AscendC::LocalTensor<uint16_t> mask_a_u16 = mask_a_buf_.Get<uint16_t>();
        AscendC::LocalTensor<uint8_t> mask_b_u8 = mask_b_buf_.Get<uint8_t>();
        AscendC::LocalTensor<uint16_t> mask_b_u16 = mask_b_buf_.Get<uint16_t>();
        AscendC::LocalTensor<uint8_t> mask_c_u8 = mask_c_buf_.Get<uint8_t>();
        AscendC::LocalTensor<uint16_t> mask_c_u16 = mask_c_buf_.Get<uint16_t>();
        AscendC::LocalTensor<uint8_t> mask_geom_u8 = mask_geom_buf_.Get<uint8_t>();
        AscendC::LocalTensor<uint16_t> mask_geom_u16 = mask_geom_buf_.Get<uint16_t>();
        AscendC::LocalTensor<uint8_t> mask_n11_fin_u8 = mask_n11_fin_buf_.Get<uint8_t>();
        AscendC::LocalTensor<uint16_t> mask_n11_fin_u16 = mask_n11_fin_buf_.Get<uint16_t>();

        uint32_t c_blk[kMetaChunk];
        uint32_t c_bi[kMetaChunk];
        uint32_t c_bj[kMetaChunk];

        for (uint32_t chunk_start = idx_begin_; chunk_start < idx_end_; chunk_start += kMetaChunk) {
            const uint32_t rem = idx_end_ - chunk_start;
            const uint32_t chunk_len = (rem < kMetaChunk) ? rem : kMetaChunk;

            // 1. Batch-load up to 64 packed [blk_idx, bi, bj, 0] records in 1 DMA + 1 V_S.
            {
                AscendC::LocalTensor<uint32_t> m_in = meta_chunk_queue_.AllocTensor<uint32_t>();
                AscendC::DataCopyExtParams cp{
                    1, static_cast<uint32_t>(chunk_len * 4u * sizeof(uint32_t)), 0, 0, 0
                };
                AscendC::DataCopyPadExtParams<uint32_t> pad{false, 0, 0, 0u};
                AscendC::DataCopyPad(
                    m_in,
                    tile_meta_gm_[static_cast<uint64_t>(chunk_start) * 4ull],
                    cp,
                    pad
                );
                meta_chunk_queue_.EnQue(m_in);
            }
            {
                AscendC::LocalTensor<uint32_t> m_loc = meta_chunk_queue_.DeQue<uint32_t>();
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                for (uint32_t k = 0u; k < chunk_len; ++k) {
                    const uint32_t off = k << 2u;
                    c_blk[k] = m_loc.GetValue(off + 0u);
                    c_bi[k] = m_loc.GetValue(off + 1u);
                    c_bj[k] = m_loc.GetValue(off + 2u);
                }
                meta_chunk_queue_.FreeTensor(m_loc);
            }

            for (uint32_t k = 0u; k < chunk_len; ++k) {
                const uint32_t blk_idx = c_blk[k];
                const uint32_t bi = c_bi[k];
                const uint32_t bj = c_bj[k];

                const uint32_t li0 = (bi & super_blk_mask_) << 4u;
                const uint32_t lj0 = (bj & super_blk_mask_) << 4u;
                const uint32_t gi0 = bi << 4u;
                const uint32_t gj0 = bj << 4u;
                const uint32_t rows_a = (gi0 < m_rows_) ? ((m_rows_ - gi0 < 16u) ? (m_rows_ - gi0) : 16u) : 0u;
                const uint32_t rows_b = (gj0 < m_rows_) ? ((m_rows_ - gj0 < 16u) ? (m_rows_ - gj0) : 16u) : 0u;

                // 2. Load 16x16 [n11|y11] via 2D strided DataCopyPad (2 ops vs 32) + packed A/B margins.
                LoadTilePair16x16(li0, lj0, rows_a, rows_b);
                if (rows_a > 0u && rows_b > 0u) {
                    LoadMetaAB16(gi0, rows_a, gj0, rows_b);
                }

                // 3. Vector-broadcast nb_v/yb_v (binary doubling) & na_v/ya_v (16 Duplicates).
                if (rows_a > 0u && rows_b > 0u) {
                    AscendC::LocalTensor<uint32_t> meta_u32 = meta_ab_queue_.DeQue<uint32_t>();
                    AscendC::LocalTensor<float> meta_f32 = meta_u32.ReinterpretCast<float>();
                    AscendC::LocalTensor<int32_t> meta_i32 = meta_u32.ReinterpretCast<int32_t>();

                    // Expand B-margins across all 16 rows in 4 Vector doubling steps (zero V_S/S_V).
                    const uint32_t b_n1_off = (gi0 == gj0) ? 0u : 32u;
                    const uint32_t b_y1_off = (gi0 == gj0) ? 16u : 48u;
                    AscendC::Cast(nb_v, meta_i32[b_n1_off], AscendC::RoundMode::CAST_NONE, 16);
                    AscendC::Adds(yb_v, meta_f32[b_y1_off], 0.0f, 16);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(nb_v[16], nb_v, 0.0f, 16);
                    AscendC::Adds(yb_v[16], yb_v, 0.0f, 16);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(nb_v[32], nb_v, 0.0f, 32);
                    AscendC::Adds(yb_v[32], yb_v, 0.0f, 32);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(nb_v[64], nb_v, 0.0f, 64);
                    AscendC::Adds(yb_v[64], yb_v, 0.0f, 64);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(nb_v[128], nb_v, 0.0f, 128);
                    AscendC::Adds(yb_v[128], yb_v, 0.0f, 128);

                    // Expand A-margins: 16 scalar reads -> 16 Vector Duplicates (zero S_V).
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                    for (uint32_t lr = 0u; lr < rows_a; ++lr) {
                        const uint32_t na_u = meta_u32.GetValue(lr);
                        const float na_fl = (na_u <= n_)
                            ? static_cast<float>(static_cast<int32_t>(na_u))
                            : -1.0f;
                        const float ya_fl = meta_f32.GetValue(16u + lr);
                        AscendC::Duplicate(na_v[lr * 16u], na_fl, 16);
                        AscendC::Duplicate(ya_v[lr * 16u], ya_fl, 16);
                    }
                    for (uint32_t lr = rows_a; lr < 16u; ++lr) {
                        AscendC::Duplicate(na_v[lr * 16u], 0.0f, 16);
                        AscendC::Duplicate(ya_v[lr * 16u], 0.0f, 16);
                    }
                    AscendC::PipeBarrier<PIPE_V>();

                    meta_ab_queue_.FreeTensor(meta_u32);
                } else {
                    AscendC::Duplicate(na_v, 0.0f, 256);
                    AscendC::Duplicate(nb_v, 0.0f, 256);
                    AscendC::Duplicate(ya_v, 0.0f, 256);
                    AscendC::Duplicate(yb_v, 0.0f, 256);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                // Geometric validity mask: fast path uses precomputed one_v or upper_tri_v.
                const bool fast_geom = (rows_a == 16u && rows_b == 16u && bi <= bj);
                if (!fast_geom) {
                    for (uint32_t lr = 0u; lr < 16u; ++lr) {
                        const uint32_t gi = gi0 + lr;
                        for (uint32_t lc = 0u; lc < 16u; ++lc) {
                            const uint32_t cell = (lr << 4u) | lc;
                            const uint32_t gj = gj0 + lc;
                            const bool g_ok = (lr < rows_a) && (lc < rows_b) && (gi < gj);
                            valid_ij_v.SetValue(cell, g_ok ? 1.0f : 0.0f);
                        }
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                }
                const AscendC::LocalTensor<float>& geom_v = fast_geom
                    ? ((bi < bj) ? one_v : upper_tri_v)
                    : valid_ij_v;

                AscendC::LocalTensor<float> tile_loc = tile_queue_.DeQue<float>();
                AscendC::LocalTensor<float> n11_raw = tile_loc[0];
                AscendC::LocalTensor<float> y11 = tile_loc[256];

                // 4. 64-lane FP32 Vector scoring across all 256 pairs simultaneously.
                // Capture geometric mask & n11_raw finiteness mask.
                AscendC::Compare(mask_geom_u8, geom_v, half_v, AscendC::CMPMODE::GT, 256);
                AscendC::Sub(tmp_a, n11_raw, n11_raw, 256);
                AscendC::Compare(mask_n11_fin_u8, tmp_a, zero_v, AscendC::CMPMODE::EQ, 256);

                // Round & clamp n11 -> c3, c2, c1, c0.
                AscendC::Cast(n11_i32, n11_raw, AscendC::RoundMode::CAST_RINT, 256);
                AscendC::Cast(c3, n11_i32, AscendC::RoundMode::CAST_NONE, 256);
                AscendC::Min(tmp_a, na_v, nb_v, 256);
                AscendC::Min(c3, c3, tmp_a, 256);
                AscendC::Max(c3, c3, zero_v, 256);

                AscendC::Sub(c2, na_v, c3, 256);
                AscendC::Sub(c1, nb_v, c3, 256);
                AscendC::Sub(tmp_a, n_f_v, na_v, 256);
                AscendC::Sub(tmp_a, tmp_a, nb_v, 256);
                AscendC::Add(c0, tmp_a, c3, 256);
                AscendC::Add(c4, c1, c2, 256);

                // min_c = min(c0, c1, c2, c3).
                AscendC::Min(tmp_a, c0, c1, 256);
                AscendC::Min(tmp_b, c2, c3, 256);
                AscendC::Min(min_c, tmp_a, tmp_b, 256);

                // s3 = y11, s2 = ya - y11, s1 = yb - y11, s0 = total_y - ya - yb + y11, s4 = s1 + s2.
                AscendC::Sub(s2, ya_v, y11, 256);
                AscendC::Sub(s1, yb_v, y11, 256);
                AscendC::Sub(tmp_a, tot_y_v, ya_v, 256);
                AscendC::Sub(tmp_a, tmp_a, yb_v, 256);
                AscendC::Add(s0, tmp_a, y11, 256);
                AscendC::Add(s4, s1, s2, 256);

                // Gate 0..n_logic-1: (c3,y11), (c1,s1), (c2,s2), (c0,s0), (c4,s4).
                AscendC::Duplicate(best, -1.0f, 256);
                EvalGate(c3, y11, tot_over_n, n_f_v, one_v, half_v, best, tmp_a, tmp_b, tmp_c, tmp_d, mask_a_u8, mask_a_u16, mask_b_u8, mask_b_u16, mask_c_u8, mask_c_u16);
                EvalGate(c1, s1, tot_over_n, n_f_v, one_v, half_v, best, tmp_a, tmp_b, tmp_c, tmp_d, mask_a_u8, mask_a_u16, mask_b_u8, mask_b_u16, mask_c_u8, mask_c_u16);
                EvalGate(c2, s2, tot_over_n, n_f_v, one_v, half_v, best, tmp_a, tmp_b, tmp_c, tmp_d, mask_a_u8, mask_a_u16, mask_b_u8, mask_b_u16, mask_c_u8, mask_c_u16);
                EvalGate(c0, s0, tot_over_n, n_f_v, one_v, half_v, best, tmp_a, tmp_b, tmp_c, tmp_d, mask_a_u8, mask_a_u16, mask_b_u8, mask_b_u16, mask_c_u8, mask_c_u16);
                if (n_logic_ > 4u) {
                    EvalGate(c4, s4, tot_over_n, n_f_v, one_v, half_v, best, tmp_a, tmp_b, tmp_c, tmp_d, mask_a_u8, mask_a_u16, mask_b_u8, mask_b_u16, mask_c_u8, mask_c_u16);
                }

                // Gate 6 (dosage contrast) with reciprocal reuse (4 Divs instead of 8).
                AscendC::Max(tmp_a, c0, one_v, 256);
                AscendC::Div(inv0, one_v, tmp_a, 256);
                AscendC::Max(tmp_a, c1, one_v, 256);
                AscendC::Div(inv1, one_v, tmp_a, 256);
                AscendC::Max(tmp_a, c2, one_v, 256);
                AscendC::Div(inv2, one_v, tmp_a, 256);
                AscendC::Max(tmp_a, c3, one_v, 256);
                AscendC::Div(inv3, one_v, tmp_a, 256);

                AscendC::Mul(tmp_a, y11, inv3, 256);
                AscendC::Mul(tmp_b, s2, inv2, 256);
                AscendC::Sub(tmp_a, tmp_a, tmp_b, 256);
                AscendC::Mul(tmp_b, s1, inv1, 256);
                AscendC::Sub(tmp_a, tmp_a, tmp_b, 256);
                AscendC::Mul(tmp_b, s0, inv0, 256);
                AscendC::Add(tmp_a, tmp_a, tmp_b, 256);           // contrast
                AscendC::Mul(tmp_a, tmp_a, tmp_a, 256);           // contrast^2

                AscendC::Add(tmp_b, inv0, inv1, 256);
                AscendC::Add(tmp_c, inv2, inv3, 256);
                AscendC::Add(tmp_b, tmp_b, tmp_c, 256);           // inv_cnt
                AscendC::Div(tmp_d, tmp_a, tmp_b, 256);           // dsc

                AscendC::Compare(mask_a_u8, min_c, half_v, AscendC::CMPMODE::GT, 256);
                AscendC::Compare(mask_b_u8, best, zero_v, AscendC::CMPMODE::GE, 256);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::And(mask_c_u16, mask_a_u16, mask_b_u16, 16);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Select(tmp_d, mask_c_u8, tmp_d, -1.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, 256);
                AscendC::Max(best, best, tmp_d, 256);

                // Finalize exact output values (-2.0f anomaly, -1.0f filtered, >= 0.0f valid) on Vector:
                // (a) pass_cell_mask = geom && (na >= 0) && (nb >= 0) && (nb <= n) && (min_c >= min_cell).
                AscendC::Compare(mask_a_u8, na_v, zero_v, AscendC::CMPMODE::GE, 256);
                AscendC::Compare(mask_b_u8, nb_v, zero_v, AscendC::CMPMODE::GE, 256);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::And(mask_c_u16, mask_a_u16, mask_b_u16, 16);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Compare(mask_a_u8, nb_v, n_f_v, AscendC::CMPMODE::LE, 256);
                AscendC::Compare(mask_b_u8, min_c, min_cell_v, AscendC::CMPMODE::GE, 256);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::And(mask_a_u16, mask_a_u16, mask_b_u16, 16);
                AscendC::And(mask_c_u16, mask_c_u16, mask_a_u16, 16);
                AscendC::And(mask_c_u16, mask_c_u16, mask_geom_u16, 16);

                // (b) y/best finiteness check: (ya-ya)+(yb-yb)+(y11-y11)+(best-best) == 0.0f.
                if (total_y_fin_) {
                    AscendC::Sub(tmp_a, ya_v, ya_v, 256);
                    AscendC::Sub(tmp_b, yb_v, yb_v, 256);
                    AscendC::Add(tmp_a, tmp_a, tmp_b, 256);
                    AscendC::Sub(tmp_b, y11, y11, 256);
                    AscendC::Add(tmp_a, tmp_a, tmp_b, 256);
                    AscendC::Sub(tmp_b, best, best, 256);
                    AscendC::Add(tmp_a, tmp_a, tmp_b, 256);
                    AscendC::Compare(mask_b_u8, tmp_a, zero_v, AscendC::CMPMODE::EQ, 256);
                } else {
                    AscendC::Duplicate(mask_b_u16, static_cast<uint16_t>(0u), 16);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Select(best, mask_b_u8, best, -2.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, 256);
                AscendC::Select(best, mask_c_u8, best, -1.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, 256);

                // (c) n11_raw non-finite override: if geom && !n11_fin -> -2.0f.
                AscendC::Not(mask_a_u16, mask_n11_fin_u16, 16);
                AscendC::And(mask_a_u16, mask_geom_u16, mask_a_u16, 16);
                AscendC::Not(mask_a_u16, mask_a_u16, 16);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Select(best, mask_a_u8, best, -2.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, 256);
                AscendC::PipeBarrier<PIPE_V>();

                // Done with n11_raw & y11; release early for double-buffered MTE2 overlap.
                tile_queue_.FreeTensor(tile_loc);

                if (reduce_mode_) {
                    // Build valid_rows[16] & anomaly bitmasks directly on Vector!
                    AscendC::Compare(mask_a_u8, best, zero_v, AscendC::CMPMODE::GE, 256);
                    AscendC::Compare(mask_b_u8, best, neg1_5_v, AscendC::CMPMODE::LT, 256);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

                    float m1 = -1.0f;
                    float m2 = -1.0f;
                    uint16_t c1_id = static_cast<uint16_t>(0xFFFFu);
                    uint16_t scored_cnt = 0u;
                    uint16_t anom_or = 0u;
                    uint16_t valid_rows[16];
                    for (uint32_t lr = 0u; lr < 16u; ++lr) {
                        const uint16_t row_mask = mask_a_u16.GetValue(lr);
                        anom_or |= mask_b_u16.GetValue(lr);
                        valid_rows[lr] = row_mask;
                        if (row_mask == 0u) continue;
                        const uint32_t row_base = lr << 4u;
                        uint32_t m = static_cast<uint32_t>(row_mask);
                        while (m != 0u) {
                            const uint32_t lc = static_cast<uint32_t>(__builtin_ctz(m));
                            m &= (m - 1u);
                            const uint32_t cell = row_base | lc;
                            const float val = best.GetValue(cell);
                            ++scored_cnt;
                            const uint16_t cell_id = static_cast<uint16_t>(cell);
                            if (val > m1) {
                                m2 = m1;
                                m1 = val;
                                c1_id = cell_id;
                            } else if (val == m1) {
                                m2 = m1;
                                if (cell_id < c1_id) {
                                    c1_id = cell_id;
                                }
                            } else if (val > m2) {
                                m2 = val;
                            }
                        }
                    }
                    const uint32_t anom = (anom_or != 0u) ? 1u : 0u;

                    AscendC::LocalTensor<uint8_t> out_loc = out_queue_.AllocTensor<uint8_t>();
                    AscendC::LocalTensor<float> out_f32 = out_loc.ReinterpretCast<float>();
                    AscendC::LocalTensor<uint16_t> out_u16 = out_loc.ReinterpretCast<uint16_t>();
                    AscendC::LocalTensor<uint32_t> out_u32 = out_loc.ReinterpretCast<uint32_t>();
                    out_f32.SetValue(0u, m1);
                    out_f32.SetValue(1u, m2);
                    out_u16.SetValue(4u, c1_id);
                    out_u16.SetValue(5u, scored_cnt);
                    out_u32.SetValue(3u, anom);
                    for (uint32_t lr = 0u; lr < 16u; ++lr) {
                        out_u16.SetValue(8u + lr, valid_rows[lr]);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
                    out_queue_.EnQue(out_loc);

                    AscendC::LocalTensor<uint8_t> out_send = out_queue_.DeQue<uint8_t>();
                    AscendC::DataCopyExtParams cp_out{1, kSummaryBytes, 0, 0, 0};
                    AscendC::DataCopyPad(
                        out_gm_[static_cast<uint64_t>(blk_idx) * static_cast<uint64_t>(kSummaryBytes)],
                        out_send,
                        cp_out
                    );
                    out_queue_.FreeTensor(out_send);
                } else {
                    // Refine: best already holds exact 256 FP32 outputs; zero V_S / S_V!
                    AscendC::LocalTensor<float> out_loc = out_queue_.AllocTensor<float>();
                    AscendC::Adds(out_loc, best, 0.0f, 256);
                    out_queue_.EnQue(out_loc);

                    AscendC::LocalTensor<float> out_send = out_queue_.DeQue<float>();
                    AscendC::DataCopyExtParams cp_out{
                        1, static_cast<uint32_t>(256u * sizeof(float)), 0, 0, 0
                    };
                    AscendC::DataCopyPad(
                        out_f32_gm_[static_cast<uint64_t>(blk_idx) * 256ull],
                        out_send,
                        cp_out
                    );
                    out_queue_.FreeTensor(out_send);
                }
            }
        }
    }

private:
    static constexpr uint32_t kMetaChunk = 64u;

    __aicore__ inline void EvalGate(
        const AscendC::LocalTensor<float>& hf,
        const AscendC::LocalTensor<float>& sg,
        float tot_over_n,
        const AscendC::LocalTensor<float>& n_f_v,
        const AscendC::LocalTensor<float>& one_v,
        const AscendC::LocalTensor<float>& half_v,
        const AscendC::LocalTensor<float>& best,
        const AscendC::LocalTensor<float>& tmp_a,
        const AscendC::LocalTensor<float>& tmp_b,
        const AscendC::LocalTensor<float>& tmp_c,
        const AscendC::LocalTensor<float>& tmp_d,
        const AscendC::LocalTensor<uint8_t>& mask_a_u8,
        const AscendC::LocalTensor<uint16_t>& mask_a_u16,
        const AscendC::LocalTensor<uint8_t>& mask_b_u8,
        const AscendC::LocalTensor<uint16_t>& mask_b_u16,
        const AscendC::LocalTensor<uint8_t>& mask_c_u8,
        const AscendC::LocalTensor<uint16_t>& mask_c_u16
    ) {
        AscendC::Sub(tmp_a, n_f_v, hf, 256);          // mf = n - hf
        AscendC::Mul(tmp_b, hf, tmp_a, 256);          // hf * mf
        AscendC::Max(tmp_b, tmp_b, one_v, 256);       // safe denom >= 1
        AscendC::Div(tmp_c, n_f_v, tmp_b, 256);       // n / (hf * mf)
        AscendC::Muls(tmp_d, hf, tot_over_n, 256);    // hf * (total_y / n)
        AscendC::Sub(tmp_d, sg, tmp_d, 256);          // centered
        AscendC::Mul(tmp_d, tmp_d, tmp_d, 256);       // centered^2
        AscendC::Mul(tmp_d, tmp_d, tmp_c, 256);       // sc
        // Mask active gate: hf > 0.5 && mf > 0.5.
        AscendC::Compare(mask_a_u8, hf, half_v, AscendC::CMPMODE::GT, 256);
        AscendC::Compare(mask_b_u8, tmp_a, half_v, AscendC::CMPMODE::GT, 256);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::And(mask_c_u16, mask_a_u16, mask_b_u16, 16);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Select(tmp_d, mask_c_u8, tmp_d, -1.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, 256);
        AscendC::Max(best, best, tmp_d, 256);
    }

    __aicore__ inline void LoadTilePair16x16(
        uint32_t li0,
        uint32_t lj0,
        uint32_t rows_a,
        uint32_t rows_b
    ) {
        AscendC::LocalTensor<float> dst = tile_queue_.AllocTensor<float>();
        if (rows_a < 16u || rows_b < 16u) {
            AscendC::Duplicate(dst, 0.0f, 512);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        if (rows_a > 0u && rows_b == 16u) {
            // Fast 2D strided DMA: 2 instructions load both n11 & y11 (64B/row, 32B-aligned).
            AscendC::DataCopyExtParams cp{
                static_cast<uint16_t>(rows_a),
                static_cast<uint32_t>(16u * sizeof(float)),
                static_cast<uint32_t>((cur_b_ - 16u) * sizeof(float)),
                0u,
                0u
            };
            AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
            const uint64_t base_off =
                static_cast<uint64_t>(li0) * static_cast<uint64_t>(cur_b_)
                + static_cast<uint64_t>(lj0);
            AscendC::DataCopyPad(dst[0], tile_gm_[base_off], cp, pad);
            AscendC::DataCopyPad(dst[256], tile_gm_[tile_elems_ + base_off], cp, pad);
        } else if (rows_a > 0u && rows_b > 0u) {
            // Rare right-edge tail block (rows_b < 16).
            AscendC::DataCopyExtParams cp{
                1, static_cast<uint32_t>(rows_b * sizeof(float)), 0, 0, 0
            };
            AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
            for (uint32_t lr = 0u; lr < rows_a; ++lr) {
                const uint64_t base_off =
                    static_cast<uint64_t>(li0 + lr) * static_cast<uint64_t>(cur_b_)
                    + static_cast<uint64_t>(lj0);
                AscendC::DataCopyPad(dst[lr * 16u], tile_gm_[base_off], cp, pad);
                AscendC::DataCopyPad(dst[256u + lr * 16u], tile_gm_[tile_elems_ + base_off], cp, pad);
            }
        }
        tile_queue_.EnQue(dst);
    }

    __aicore__ inline void LoadMetaAB16(
        uint32_t row_a,
        uint32_t cur_a,
        uint32_t row_b,
        uint32_t cur_b
    ) {
        AscendC::LocalTensor<uint32_t> meta_u32 = meta_ab_queue_.AllocTensor<uint32_t>();
        AscendC::LocalTensor<float> meta_f32 = meta_u32.ReinterpretCast<float>();
        if (cur_a < 16u || cur_b < 16u) {
            AscendC::Duplicate(meta_u32.ReinterpretCast<int32_t>(), 0, 64);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::DataCopyExtParams cp_a{1, static_cast<uint32_t>(cur_a * sizeof(uint32_t)), 0, 0, 0};
        AscendC::DataCopyExtParams cp_b{1, static_cast<uint32_t>(cur_b * sizeof(uint32_t)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<uint32_t> pad_u32{false, 0, 0, 0u};
        AscendC::DataCopyPadExtParams<float> pad_f32{false, 0, 0, 0.0f};
        AscendC::DataCopyPad(meta_u32[0], n1_gm_[static_cast<uint64_t>(row_a)], cp_a, pad_u32);
        AscendC::DataCopyPad(meta_f32[16], y1_gm_[static_cast<uint64_t>(row_a)], cp_a, pad_f32);
        if (row_a != row_b) {
            AscendC::DataCopyPad(meta_u32[32], n1_gm_[static_cast<uint64_t>(row_b)], cp_b, pad_u32);
            AscendC::DataCopyPad(meta_f32[48], y1_gm_[static_cast<uint64_t>(row_b)], cp_b, pad_f32);
        }
        meta_ab_queue_.EnQue(meta_u32);
    }

    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, 2> tile_queue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> meta_ab_queue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> meta_chunk_queue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> out_queue_;

    AscendC::TBuf<AscendC::TPosition::VECCALC> zero_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> half_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> one_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> neg1_5_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> upper_tri_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> min_cell_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> n_f_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tot_y_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> na_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> nb_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ya_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> yb_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> valid_ij_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> n11_i32_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> c0_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> c1_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> c2_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> c3_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> c4_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> s0_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> s1_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> s2_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> s4_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> min_c_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> best_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_a_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_b_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_c_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_d_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> inv0_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> inv1_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> inv2_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> inv3_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> mask_a_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> mask_b_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> mask_c_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> mask_geom_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> mask_n11_fin_buf_;

    AscendC::GlobalTensor<float> tile_gm_;
    AscendC::GlobalTensor<uint32_t> n1_gm_;
    AscendC::GlobalTensor<float> y1_gm_;
    AscendC::GlobalTensor<uint32_t> tile_meta_gm_;
    AscendC::GlobalTensor<uint8_t> out_gm_;
    AscendC::GlobalTensor<float> out_f32_gm_;

    uint32_t idx_begin_ = 0u;
    uint32_t idx_end_ = 0u;
    uint32_t cur_a_ = 0u;
    uint32_t cur_b_ = 0u;
    uint64_t tile_elems_ = 0u;
    uint32_t super_blk_mask_ = 63u;
    uint32_t m_rows_ = 0u;
    uint32_t n_ = 0u;
    float total_y_ = 0.0f;
    bool total_y_fin_ = false;
    uint32_t min_cell_ = 0u;
    uint32_t n_logic_ = 5u;
    bool reduce_mode_ = true;
};

} // namespace

extern "C" __global__ __aicore__ void jx_ascendc_unpack_max6_panel_f32_kernel(
    GM_ADDR d_bits,
    GM_ADDR d_y_f32,
    GM_ADDR d_panel,
    uint32_t m_rows,
    uint32_t row_words,
    uint32_t n,
    uint32_t super_rows
) {
    Max6UnpackPanelF32Kernel op;
    op.Init(d_bits, d_y_f32, d_panel, m_rows, row_words, n, super_rows);
    op.Process();
}

extern "C" __global__ __aicore__ void jx_ascendc_score_reduce_super_tile_f32_kernel(
    GM_ADDR d_tile_out,
    GM_ADDR d_n1,
    GM_ADDR d_y1,
    GM_ADDR d_block_list,
    GM_ADDR d_tile_blk_indices,
    GM_ADDR d_out_summaries,
    uint32_t cur_a,
    uint32_t cur_b,
    uint32_t super_blk_mask,
    uint32_t m_rows,
    uint32_t n,
    float total_y,
    uint32_t min_cell,
    uint32_t include_xor,
    uint32_t n_tile_blks,
    uint32_t reduce_mode
) {
    Max6ScoreReduceSuperTileKernel op;
    op.Init(
        d_tile_out, d_n1, d_y1, d_block_list, d_tile_blk_indices, d_out_summaries,
        cur_a, cur_b, super_blk_mask, m_rows, n, total_y, min_cell, include_xor, n_tile_blks, reduce_mode
    );
    op.Process();
}

#ifndef __CCE_KT_TEST__
extern "C" int jx_ascendc_unpack_max6_panel_f32(
    void* stream,
    const uint64_t* d_bits,
    const float* d_y_f32,
    float* d_panel,
    uint32_t m_rows,
    uint32_t row_words,
    uint32_t n,
    uint32_t super_rows,
    uint32_t block_dim
) {
    if (!d_bits || !d_y_f32 || !d_panel || m_rows == 0u || row_words == 0u || n == 0u || super_rows == 0u) {
        return -1;
    }
    uint32_t launch_blocks = (block_dim > 0u) ? block_dim : 40u;
    if (launch_blocks > m_rows) {
        launch_blocks = m_rows;
    }
    jx_ascendc_unpack_max6_panel_f32_kernel<<<launch_blocks, nullptr, stream>>>(
        const_cast<uint64_t*>(d_bits),
        const_cast<float*>(d_y_f32),
        d_panel,
        m_rows,
        row_words,
        n,
        super_rows
    );
    return 0;
}

extern "C" int jx_ascendc_score_reduce_super_tile_f32(
    void* stream,
    const float* d_tile_out,
    const uint32_t* d_n1,
    const float* d_y1,
    const uint32_t* d_block_list,
    const uint32_t* d_tile_blk_indices,
    void* d_out_summaries,
    uint32_t cur_a,
    uint32_t cur_b,
    uint32_t super_blk_mask,
    uint32_t m_rows,
    uint32_t n,
    float total_y,
    uint32_t min_cell,
    uint32_t include_xor,
    uint32_t n_tile_blks,
    uint32_t reduce_mode,
    uint32_t block_dim
) {
    if (!d_tile_out || !d_n1 || !d_y1 || !d_block_list || !d_tile_blk_indices || !d_out_summaries ||
        cur_a == 0u || cur_b == 0u || m_rows == 0u || n == 0u || n_tile_blks == 0u) {
        return -1;
    }
    uint32_t launch_blocks = (block_dim > 0u) ? block_dim : 40u;
    if (launch_blocks > n_tile_blks) {
        launch_blocks = n_tile_blks;
    }
    jx_ascendc_score_reduce_super_tile_f32_kernel<<<launch_blocks, nullptr, stream>>>(
        const_cast<float*>(d_tile_out),
        const_cast<uint32_t*>(d_n1),
        const_cast<float*>(d_y1),
        const_cast<uint32_t*>(d_block_list),
        const_cast<uint32_t*>(d_tile_blk_indices),
        d_out_summaries,
        cur_a,
        cur_b,
        super_blk_mask,
        m_rows,
        n,
        total_y,
        min_cell,
        include_xor,
        n_tile_blks,
        reduce_mode
    );
    return 0;
}
#endif // !__CCE_KT_TEST__

#endif // defined(__CCE__) || defined(__CCE_KT_TEST__)
