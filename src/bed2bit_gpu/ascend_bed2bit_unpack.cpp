// Ascend C vectorized on-device 2-bit PLINK BED unpack kernel for Huawei Ascend 910B (dav-c220-vec).
//
// Reads a compact 2-bit packed genotype matrix resident in NPU HBM (~4.47 GB for
// 11.96M SNPs x 1,493 samples) and unpacks a slab [row_start, row_start + m_rows)
// directly into a row-major FP32 HBM panel [m_rows, n] using per-SNP 4-float LUTs.
//
// Vectorization pipeline (100% AI Vector Core SIMD, zero scalar per-sample loop):
//   1. Batch DMA-load up to 64 rows' LUTs (and optional row_idx) per batch into UB.
//   2. Double-buffered DMA-load packed uint8 tile (<= 512 B = 2048 samples) into UB.
//   3. Cast uint8 -> half -> int16 on Vector unit.
//   4. Gather 4x expansion: [b0,b0,b0,b0, b1,b1,b1,b1, ...] via constant UB offset table.
//   5. Extract 2-bit code * 4 ({0,4,8,12}) in 3 Vector ops:
//        Mul(scale=[64,16,4,1,...]) -> ShiftRight(4) -> And(12).
//      Max intermediate value is 255 * 64 = 16,320 <= 32,767 (exact in int16_t, no overflow).
//   6. Cast int16 -> float -> int32 (reinterpret as uint32 byte offsets {0,4,8,12}).
//   7. Vector Gather from the row's 4-float LUT in UB -> FP32 output tile.
//   8. Double-buffered DataCopyPad writeback to GM (supports arbitrary non-32B-aligned n).
//
// Build into libjx_ascend_bed2bit_ops.so on a Linux Ascend host with CANN 7.0/8.0+:
//   source /usr/local/Ascend/ascend-toolkit/set_env.sh
//   SOC_VERSION=Ascend910B3 bash scripts/build_ascend_ops.sh

#include <cstdint>

#if defined(__CCE__) || defined(__CCE_KT_TEST__)
#include "kernel_operator.h"

namespace {

constexpr uint32_t kBufferNum = 2;
constexpr uint32_t kRowBatch = 64;              // 64 rows' LUTs batched per DMA (1024 B)
constexpr uint32_t kTileBytes = 512;            // 512 packed bytes = 2048 samples (32B-aligned)
constexpr uint32_t kTileElems = kTileBytes * 4; // 2048 FP32 outputs = 8192 bytes (32B-aligned)

class Bed2BitUnpackF32Kernel {
public:
    __aicore__ inline Bed2BitUnpackF32Kernel() {}

    __aicore__ inline void Init(
        GM_ADDR d_packed,
        GM_ADDR d_lut4,
        GM_ADDR d_row_idx,
        GM_ADDR d_out,
        uint32_t row_start,
        uint32_t m_rows,
        uint32_t n,
        uint32_t bytes_per_snp
    ) {
        const uint32_t block_idx = AscendC::GetBlockIdx();
        const uint32_t block_num = AscendC::GetBlockNum();
        const uint32_t rows_per_core = (m_rows + block_num - 1u) / block_num;
        row_begin_ = block_idx * rows_per_core;
        row_end_ = row_begin_ + rows_per_core;
        if (row_end_ > m_rows) {
            row_end_ = m_rows;
        }

        row_start_ = row_start;
        n_ = n;
        bytes_per_snp_ = bytes_per_snp;
        has_row_idx_ = (d_row_idx != nullptr);

        packed_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(d_packed));
        lut_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_lut4));
        if (has_row_idx_) {
            row_idx_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(d_row_idx));
        }
        out_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_out));

        // Total UB footprint: ~60.25 KB (well within 910B3's 192 KB UB).
        pipe_.InitBuffer(in_queue_, kBufferNum, kTileBytes);
        pipe_.InitBuffer(out_queue_, kBufferNum, kTileElems * sizeof(float));
        pipe_.InitBuffer(lut_queue_, 1, kRowBatch * 4u * sizeof(float));
        if (has_row_idx_) {
            pipe_.InitBuffer(ridx_queue_, 1, kRowBatch * sizeof(uint32_t));
        }

        // Constant vector helper tables initialized once per AI Core.
        pipe_.InitBuffer(expand_off_buf_, kTileElems * sizeof(uint32_t));
        pipe_.InitBuffer(scale_buf_, kTileElems * sizeof(int16_t));
        pipe_.InitBuffer(mask12_buf_, kTileElems * sizeof(int16_t));

        // Per-tile vector scratch buffers.
        pipe_.InitBuffer(in_f16_buf_, kTileBytes * sizeof(half));
        pipe_.InitBuffer(in_i16_buf_, kTileBytes * sizeof(int16_t));
        pipe_.InitBuffer(tmp_i16_a_buf_, kTileElems * sizeof(int16_t));
        pipe_.InitBuffer(tmp_i16_b_buf_, kTileElems * sizeof(int16_t));
        pipe_.InitBuffer(tmp_f32_buf_, kTileElems * sizeof(float));
        pipe_.InitBuffer(tmp_i32_buf_, kTileElems * sizeof(int32_t));

        AscendC::LocalTensor<uint32_t> expand_off = expand_off_buf_.Get<uint32_t>();
        AscendC::LocalTensor<int16_t> scale = scale_buf_.Get<int16_t>();
        AscendC::LocalTensor<int16_t> mask12 = mask12_buf_.Get<int16_t>();

        for (uint32_t b = 0u; b < kTileBytes; ++b) {
            const uint32_t byte_off = b * static_cast<uint32_t>(sizeof(int16_t));
            const uint32_t base = b * 4u;
            expand_off.SetValue(base + 0u, byte_off);
            expand_off.SetValue(base + 1u, byte_off);
            expand_off.SetValue(base + 2u, byte_off);
            expand_off.SetValue(base + 3u, byte_off);
            scale.SetValue(base + 0u, static_cast<int16_t>(64));
            scale.SetValue(base + 1u, static_cast<int16_t>(16));
            scale.SetValue(base + 2u, static_cast<int16_t>(4));
            scale.SetValue(base + 3u, static_cast<int16_t>(1));
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::Duplicate(mask12, static_cast<int16_t>(12), static_cast<int32_t>(kTileElems));
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Process() {
        if (row_begin_ >= row_end_) {
            return;
        }
        for (uint32_t batch_r = row_begin_; batch_r < row_end_; batch_r += kRowBatch) {
            uint32_t cur_batch = row_end_ - batch_r;
            if (cur_batch > kRowBatch) {
                cur_batch = kRowBatch;
            }
            const uint32_t batch_abs_start = row_start_ + batch_r;

            // Batch DMA-load LUTs (cur_batch * 4 floats) into UB.
            {
                AscendC::LocalTensor<float> lut_in = lut_queue_.AllocTensor<float>();
                AscendC::DataCopyExtParams lut_copy{
                    1,
                    static_cast<uint32_t>(cur_batch * 4u * sizeof(float)),
                    0,
                    0,
                    0
                };
                AscendC::DataCopyPadExtParams<float> lut_pad{false, 0, 0, 0.0f};
                AscendC::DataCopyPad(
                    lut_in,
                    lut_gm_[static_cast<uint64_t>(batch_abs_start) * 4ull],
                    lut_copy,
                    lut_pad
                );
                lut_queue_.EnQue(lut_in);
            }
            AscendC::LocalTensor<float> lut_batch = lut_queue_.DeQue<float>();

            AscendC::LocalTensor<uint32_t> ridx_batch;
            if (has_row_idx_) {
                AscendC::LocalTensor<uint32_t> ridx_in = ridx_queue_.AllocTensor<uint32_t>();
                AscendC::DataCopyExtParams ridx_copy{
                    1,
                    static_cast<uint32_t>(cur_batch * sizeof(uint32_t)),
                    0,
                    0,
                    0
                };
                AscendC::DataCopyPadExtParams<uint32_t> ridx_pad{false, 0, 0, 0u};
                AscendC::DataCopyPad(
                    ridx_in,
                    row_idx_gm_[static_cast<uint64_t>(batch_abs_start)],
                    ridx_copy,
                    ridx_pad
                );
                ridx_queue_.EnQue(ridx_in);
                ridx_batch = ridx_queue_.DeQue<uint32_t>();
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            }

            for (uint32_t br = 0u; br < cur_batch; ++br) {
                const uint32_t r = batch_r + br;
                const uint32_t abs_r = row_start_ + r;
                const uint32_t src_r = has_row_idx_ ? ridx_batch.GetValue(br) : abs_r;
                const uint32_t lut_byte_base = br * static_cast<uint32_t>(4u * sizeof(float));

                const uint64_t packed_row_off = static_cast<uint64_t>(src_r) * static_cast<uint64_t>(bytes_per_snp_);
                const uint64_t out_row_off = static_cast<uint64_t>(r) * static_cast<uint64_t>(n_);

                for (uint32_t col_byte = 0u; col_byte < bytes_per_snp_; col_byte += kTileBytes) {
                    uint32_t cur_bytes = bytes_per_snp_ - col_byte;
                    if (cur_bytes > kTileBytes) {
                        cur_bytes = kTileBytes;
                    }
                    const uint32_t col_start = col_byte * 4u;
                    uint32_t cur_elems = n_ - col_start;
                    if (cur_elems > kTileElems) {
                        cur_elems = kTileElems;
                    }

                    CopyIn(packed_row_off + col_byte, cur_bytes);
                    ComputeVector(cur_bytes, cur_elems, lut_batch, lut_byte_base);
                    CopyOut(out_row_off + col_start, cur_elems);
                }
            }

            if (has_row_idx_) {
                ridx_queue_.FreeTensor(ridx_batch);
            }
            lut_queue_.FreeTensor(lut_batch);
        }
    }

private:
    __aicore__ inline void CopyIn(uint64_t gm_byte_offset, uint32_t cur_bytes) {
        AscendC::LocalTensor<uint8_t> in_local = in_queue_.AllocTensor<uint8_t>();
        AscendC::DataCopyExtParams copy_params{
            1,
            cur_bytes,
            0,
            0,
            0
        };
        AscendC::DataCopyPadExtParams<uint8_t> pad_params{false, 0, 0, 0};
        AscendC::DataCopyPad(in_local, packed_gm_[gm_byte_offset], copy_params, pad_params);
        in_queue_.EnQue(in_local);
    }

    __aicore__ inline void ComputeVector(
        uint32_t cur_bytes,
        uint32_t cur_elems,
        const AscendC::LocalTensor<float>& lut_batch,
        uint32_t lut_byte_base
    ) {
        AscendC::LocalTensor<uint8_t> in_local = in_queue_.DeQue<uint8_t>();
        AscendC::LocalTensor<float> out_local = out_queue_.AllocTensor<float>();

        const int32_t bytes_pad = static_cast<int32_t>((cur_bytes + 31u) & ~31u);
        const int32_t elems_pad = static_cast<int32_t>((cur_elems + 63u) & ~63u);

        AscendC::LocalTensor<half> in_f16 = in_f16_buf_.Get<half>();
        AscendC::LocalTensor<int16_t> in_i16 = in_i16_buf_.Get<int16_t>();
        AscendC::LocalTensor<int16_t> tmp_i16_a = tmp_i16_a_buf_.Get<int16_t>();
        AscendC::LocalTensor<int16_t> tmp_i16_b = tmp_i16_b_buf_.Get<int16_t>();
        AscendC::LocalTensor<float> tmp_f32 = tmp_f32_buf_.Get<float>();
        AscendC::LocalTensor<int32_t> tmp_i32 = tmp_i32_buf_.Get<int32_t>();

        AscendC::LocalTensor<uint32_t> expand_off = expand_off_buf_.Get<uint32_t>();
        AscendC::LocalTensor<int16_t> scale = scale_buf_.Get<int16_t>();
        AscendC::LocalTensor<int16_t> mask12 = mask12_buf_.Get<int16_t>();

        // 1. uint8 -> half -> int16 (exact for 0..255).
        AscendC::Cast(in_f16, in_local, AscendC::RoundMode::CAST_NONE, bytes_pad);
        AscendC::Cast(in_i16, in_f16, AscendC::RoundMode::CAST_RINT, bytes_pad);

        // 2. 4x replicate each byte into its 4 output lanes.
        AscendC::Gather(tmp_i16_a, in_i16, expand_off, 0u, elems_pad);

        // 3. Extract 2-bit code * 4 ({0, 4, 8, 12}) across all 4 lanes simultaneously.
        AscendC::Mul(tmp_i16_b, tmp_i16_a, scale, elems_pad);
        AscendC::ShiftRight(tmp_i16_a, tmp_i16_b, static_cast<int16_t>(4), elems_pad);
        AscendC::And(tmp_i16_b, tmp_i16_a, mask12, elems_pad);

        // 4. Convert byte offsets {0, 4, 8, 12} to uint32 and Gather from row LUT in UB.
        AscendC::Cast(tmp_f32, tmp_i16_b, AscendC::RoundMode::CAST_NONE, elems_pad);
        AscendC::Cast(tmp_i32, tmp_f32, AscendC::RoundMode::CAST_RINT, elems_pad);
        AscendC::Gather(out_local, lut_batch, tmp_i32.ReinterpretCast<uint32_t>(), lut_byte_base, elems_pad);

        out_queue_.EnQue(out_local);
        in_queue_.FreeTensor(in_local);
    }

    __aicore__ inline void CopyOut(uint64_t gm_elem_offset, uint32_t cur_elems) {
        AscendC::LocalTensor<float> out_local = out_queue_.DeQue<float>();
        AscendC::DataCopyExtParams copy_params{
            1,
            static_cast<uint32_t>(cur_elems * sizeof(float)),
            0,
            0,
            0
        };
        AscendC::DataCopyPad(out_gm_[gm_elem_offset], out_local, copy_params);
        out_queue_.FreeTensor(out_local);
    }

    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, kBufferNum> in_queue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, kBufferNum> out_queue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> lut_queue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> ridx_queue_;

    AscendC::TBuf<AscendC::TPosition::VECCALC> expand_off_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scale_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> mask12_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> in_f16_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> in_i16_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_i16_a_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_i16_b_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_f32_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_i32_buf_;

    AscendC::GlobalTensor<uint8_t> packed_gm_;
    AscendC::GlobalTensor<float> lut_gm_;
    AscendC::GlobalTensor<uint32_t> row_idx_gm_;
    AscendC::GlobalTensor<float> out_gm_;

    uint32_t row_begin_ = 0u;
    uint32_t row_end_ = 0u;
    uint32_t row_start_ = 0u;
    uint32_t n_ = 0u;
    uint32_t bytes_per_snp_ = 0u;
    bool has_row_idx_ = false;
};

} // namespace

extern "C" __global__ __aicore__ void jx_ascendc_unpack_bed2bit_f32_kernel(
    GM_ADDR d_packed,
    GM_ADDR d_lut4,
    GM_ADDR d_row_idx,
    GM_ADDR d_out,
    uint32_t row_start,
    uint32_t m_rows,
    uint32_t n,
    uint32_t bytes_per_snp
) {
    Bed2BitUnpackF32Kernel op;
    op.Init(d_packed, d_lut4, d_row_idx, d_out, row_start, m_rows, n, bytes_per_snp);
    op.Process();
}

#ifndef __CCE_KT_TEST__
extern "C" int jx_ascendc_unpack_bed2bit_f32(
    void* stream,
    const uint8_t* d_packed,
    const float* d_lut4,
    const uint32_t* d_row_idx,
    float* d_out,
    uint32_t row_start,
    uint32_t m_rows,
    uint32_t n,
    uint32_t bytes_per_snp,
    uint32_t block_dim
) {
    if (!d_packed || !d_lut4 || !d_out || m_rows == 0u || n == 0u) {
        return -1;
    }
    const uint32_t expected_bps = (n + 3u) / 4u;
    if (bytes_per_snp != expected_bps) {
        return -2;
    }
    uint32_t launch_blocks = (block_dim > 0u) ? block_dim : 40u;
    if (launch_blocks > m_rows) {
        launch_blocks = m_rows;
    }
    jx_ascendc_unpack_bed2bit_f32_kernel<<<launch_blocks, nullptr, stream>>>(
        const_cast<uint8_t*>(d_packed),
        const_cast<float*>(d_lut4),
        const_cast<uint32_t*>(d_row_idx),
        d_out,
        row_start,
        m_rows,
        n,
        bytes_per_snp
    );
    return 0;
}
#endif // !__CCE_KT_TEST__

namespace {

class Bed2BitUnpackF16Kernel {
public:
    __aicore__ inline Bed2BitUnpackF16Kernel() {}

    __aicore__ inline void Init(
        GM_ADDR d_packed,
        GM_ADDR d_lut4,
        GM_ADDR d_row_idx,
        GM_ADDR d_out,
        uint32_t row_start,
        uint32_t m_rows,
        uint32_t n,
        uint32_t bytes_per_snp
    ) {
        const uint32_t block_idx = AscendC::GetBlockIdx();
        const uint32_t block_num = AscendC::GetBlockNum();
        const uint32_t rows_per_core = (m_rows + block_num - 1u) / block_num;
        row_begin_ = block_idx * rows_per_core;
        row_end_ = row_begin_ + rows_per_core;
        if (row_end_ > m_rows) {
            row_end_ = m_rows;
        }

        row_start_ = row_start;
        n_ = n;
        bytes_per_snp_ = bytes_per_snp;
        has_row_idx_ = (d_row_idx != nullptr);

        packed_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(d_packed));
        lut_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_lut4));
        if (has_row_idx_) {
            row_idx_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(d_row_idx));
        }
        out_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(d_out));

        // Total UB footprint: ~52.75 KB (well within 910B3's 192 KB UB).
        pipe_.InitBuffer(in_queue_, kBufferNum, kTileBytes);
        pipe_.InitBuffer(out_queue_, kBufferNum, kTileElems * sizeof(half));
        pipe_.InitBuffer(lut_queue_, 1, kRowBatch * 4u * sizeof(float));
        pipe_.InitBuffer(lut_f16_buf_, kRowBatch * 4u * sizeof(half));
        if (has_row_idx_) {
            pipe_.InitBuffer(ridx_queue_, 1, kRowBatch * sizeof(uint32_t));
        }

        pipe_.InitBuffer(expand_off_buf_, kTileElems * sizeof(uint32_t));
        pipe_.InitBuffer(scale_buf_, kTileElems * sizeof(int16_t));
        pipe_.InitBuffer(mask6_buf_, kTileElems * sizeof(int16_t));

        pipe_.InitBuffer(in_f16_buf_, kTileBytes * sizeof(half));
        pipe_.InitBuffer(in_i16_buf_, kTileBytes * sizeof(int16_t));
        pipe_.InitBuffer(tmp_i16_a_buf_, kTileElems * sizeof(int16_t));
        pipe_.InitBuffer(tmp_i16_b_buf_, kTileElems * sizeof(int16_t));
        pipe_.InitBuffer(tmp_f32_buf_, kTileElems * sizeof(float));
        pipe_.InitBuffer(tmp_i32_buf_, kTileElems * sizeof(int32_t));

        AscendC::LocalTensor<uint32_t> expand_off = expand_off_buf_.Get<uint32_t>();
        AscendC::LocalTensor<int16_t> scale = scale_buf_.Get<int16_t>();
        AscendC::LocalTensor<int16_t> mask6 = mask6_buf_.Get<int16_t>();

        for (uint32_t b = 0u; b < kTileBytes; ++b) {
            const uint32_t byte_off = b * static_cast<uint32_t>(sizeof(int16_t));
            const uint32_t base = b * 4u;
            expand_off.SetValue(base + 0u, byte_off);
            expand_off.SetValue(base + 1u, byte_off);
            expand_off.SetValue(base + 2u, byte_off);
            expand_off.SetValue(base + 3u, byte_off);
            scale.SetValue(base + 0u, static_cast<int16_t>(64));
            scale.SetValue(base + 1u, static_cast<int16_t>(16));
            scale.SetValue(base + 2u, static_cast<int16_t>(4));
            scale.SetValue(base + 3u, static_cast<int16_t>(1));
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::Duplicate(mask6, static_cast<int16_t>(6), static_cast<int32_t>(kTileElems));
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Process() {
        if (row_begin_ >= row_end_) {
            return;
        }
        AscendC::LocalTensor<half> lut_f16 = lut_f16_buf_.Get<half>();
        for (uint32_t batch_r = row_begin_; batch_r < row_end_; batch_r += kRowBatch) {
            uint32_t cur_batch = row_end_ - batch_r;
            if (cur_batch > kRowBatch) {
                cur_batch = kRowBatch;
            }
            const uint32_t batch_abs_start = row_start_ + batch_r;

            // Batch DMA-load LUTs (cur_batch * 4 floats) into UB, then cast once to FP16.
            {
                AscendC::LocalTensor<float> lut_in = lut_queue_.AllocTensor<float>();
                AscendC::DataCopyExtParams lut_copy{
                    1,
                    static_cast<uint32_t>(cur_batch * 4u * sizeof(float)),
                    0,
                    0,
                    0
                };
                AscendC::DataCopyPadExtParams<float> lut_pad{false, 0, 0, 0.0f};
                AscendC::DataCopyPad(
                    lut_in,
                    lut_gm_[static_cast<uint64_t>(batch_abs_start) * 4ull],
                    lut_copy,
                    lut_pad
                );
                lut_queue_.EnQue(lut_in);
            }
            AscendC::LocalTensor<float> lut_batch = lut_queue_.DeQue<float>();
            const int32_t lut_pad_elems = static_cast<int32_t>(((cur_batch * 4u) + 63u) & ~63u);
            AscendC::Cast(lut_f16, lut_batch, AscendC::RoundMode::CAST_NONE, lut_pad_elems);
            AscendC::PipeBarrier<PIPE_V>();
            lut_queue_.FreeTensor(lut_batch);

            AscendC::LocalTensor<uint32_t> ridx_batch;
            if (has_row_idx_) {
                AscendC::LocalTensor<uint32_t> ridx_in = ridx_queue_.AllocTensor<uint32_t>();
                AscendC::DataCopyExtParams ridx_copy{
                    1,
                    static_cast<uint32_t>(cur_batch * sizeof(uint32_t)),
                    0,
                    0,
                    0
                };
                AscendC::DataCopyPadExtParams<uint32_t> ridx_pad{false, 0, 0, 0u};
                AscendC::DataCopyPad(
                    ridx_in,
                    row_idx_gm_[static_cast<uint64_t>(batch_abs_start)],
                    ridx_copy,
                    ridx_pad
                );
                ridx_queue_.EnQue(ridx_in);
                ridx_batch = ridx_queue_.DeQue<uint32_t>();
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            }

            for (uint32_t br = 0u; br < cur_batch; ++br) {
                const uint32_t r = batch_r + br;
                const uint32_t abs_r = row_start_ + r;
                const uint32_t src_r = has_row_idx_ ? ridx_batch.GetValue(br) : abs_r;
                const uint32_t lut_byte_base = br * static_cast<uint32_t>(4u * sizeof(half));

                const uint64_t packed_row_off = static_cast<uint64_t>(src_r) * static_cast<uint64_t>(bytes_per_snp_);
                const uint64_t out_row_off = static_cast<uint64_t>(r) * static_cast<uint64_t>(n_);

                for (uint32_t col_byte = 0u; col_byte < bytes_per_snp_; col_byte += kTileBytes) {
                    uint32_t cur_bytes = bytes_per_snp_ - col_byte;
                    if (cur_bytes > kTileBytes) {
                        cur_bytes = kTileBytes;
                    }
                    const uint32_t col_start = col_byte * 4u;
                    uint32_t cur_elems = n_ - col_start;
                    if (cur_elems > kTileElems) {
                        cur_elems = kTileElems;
                    }

                    CopyIn(packed_row_off + col_byte, cur_bytes);
                    ComputeVector(cur_bytes, cur_elems, lut_f16, lut_byte_base);
                    CopyOut(out_row_off + col_start, cur_elems);
                }
            }

            if (has_row_idx_) {
                ridx_queue_.FreeTensor(ridx_batch);
            }
        }
    }

private:
    __aicore__ inline void CopyIn(uint64_t gm_byte_offset, uint32_t cur_bytes) {
        AscendC::LocalTensor<uint8_t> in_local = in_queue_.AllocTensor<uint8_t>();
        AscendC::DataCopyExtParams copy_params{
            1,
            cur_bytes,
            0,
            0,
            0
        };
        AscendC::DataCopyPadExtParams<uint8_t> pad_params{false, 0, 0, 0};
        AscendC::DataCopyPad(in_local, packed_gm_[gm_byte_offset], copy_params, pad_params);
        in_queue_.EnQue(in_local);
    }

    __aicore__ inline void ComputeVector(
        uint32_t cur_bytes,
        uint32_t cur_elems,
        const AscendC::LocalTensor<half>& lut_f16,
        uint32_t lut_byte_base
    ) {
        AscendC::LocalTensor<uint8_t> in_local = in_queue_.DeQue<uint8_t>();
        AscendC::LocalTensor<half> out_local = out_queue_.AllocTensor<half>();

        const int32_t bytes_pad = static_cast<int32_t>((cur_bytes + 31u) & ~31u);
        const int32_t elems_pad = static_cast<int32_t>((cur_elems + 63u) & ~63u);

        AscendC::LocalTensor<half> in_f16 = in_f16_buf_.Get<half>();
        AscendC::LocalTensor<int16_t> in_i16 = in_i16_buf_.Get<int16_t>();
        AscendC::LocalTensor<int16_t> tmp_i16_a = tmp_i16_a_buf_.Get<int16_t>();
        AscendC::LocalTensor<int16_t> tmp_i16_b = tmp_i16_b_buf_.Get<int16_t>();
        AscendC::LocalTensor<float> tmp_f32 = tmp_f32_buf_.Get<float>();
        AscendC::LocalTensor<int32_t> tmp_i32 = tmp_i32_buf_.Get<int32_t>();

        AscendC::LocalTensor<uint32_t> expand_off = expand_off_buf_.Get<uint32_t>();
        AscendC::LocalTensor<int16_t> scale = scale_buf_.Get<int16_t>();
        AscendC::LocalTensor<int16_t> mask6 = mask6_buf_.Get<int16_t>();

        // 1. uint8 -> half -> int16 (exact for 0..255).
        AscendC::Cast(in_f16, in_local, AscendC::RoundMode::CAST_NONE, bytes_pad);
        AscendC::Cast(in_i16, in_f16, AscendC::RoundMode::CAST_RINT, bytes_pad);

        // 2. 4x replicate each byte into its 4 output lanes.
        AscendC::Gather(tmp_i16_a, in_i16, expand_off, 0u, elems_pad);

        // 3. Extract 2-bit code * 2 ({0, 2, 4, 6}) across all 4 lanes simultaneously.
        AscendC::Mul(tmp_i16_b, tmp_i16_a, scale, elems_pad);
        AscendC::ShiftRight(tmp_i16_a, tmp_i16_b, static_cast<int16_t>(5), elems_pad);
        AscendC::And(tmp_i16_b, tmp_i16_a, mask6, elems_pad);

        // 4. Convert byte offsets {0, 2, 4, 6} to uint32 and Gather from row FP16 LUT in UB.
        AscendC::Cast(tmp_f32, tmp_i16_b, AscendC::RoundMode::CAST_NONE, elems_pad);
        AscendC::Cast(tmp_i32, tmp_f32, AscendC::RoundMode::CAST_RINT, elems_pad);
        AscendC::Gather(out_local, lut_f16, tmp_i32.ReinterpretCast<uint32_t>(), lut_byte_base, elems_pad);

        out_queue_.EnQue(out_local);
        in_queue_.FreeTensor(in_local);
    }

    __aicore__ inline void CopyOut(uint64_t gm_elem_offset, uint32_t cur_elems) {
        AscendC::LocalTensor<half> out_local = out_queue_.DeQue<half>();
        AscendC::DataCopyExtParams copy_params{
            1,
            static_cast<uint32_t>(cur_elems * sizeof(half)),
            0,
            0,
            0
        };
        AscendC::DataCopyPad(out_gm_[gm_elem_offset], out_local, copy_params);
        out_queue_.FreeTensor(out_local);
    }

    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, kBufferNum> in_queue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, kBufferNum> out_queue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> lut_queue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> ridx_queue_;

    AscendC::TBuf<AscendC::TPosition::VECCALC> lut_f16_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> expand_off_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scale_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> mask6_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> in_f16_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> in_i16_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_i16_a_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_i16_b_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_f32_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_i32_buf_;

    AscendC::GlobalTensor<uint8_t> packed_gm_;
    AscendC::GlobalTensor<float> lut_gm_;
    AscendC::GlobalTensor<uint32_t> row_idx_gm_;
    AscendC::GlobalTensor<half> out_gm_;

    uint32_t row_begin_ = 0u;
    uint32_t row_end_ = 0u;
    uint32_t row_start_ = 0u;
    uint32_t n_ = 0u;
    uint32_t bytes_per_snp_ = 0u;
    bool has_row_idx_ = false;
};

} // namespace

extern "C" __global__ __aicore__ void jx_ascendc_unpack_bed2bit_f16_kernel(
    GM_ADDR d_packed,
    GM_ADDR d_lut4,
    GM_ADDR d_row_idx,
    GM_ADDR d_out,
    uint32_t row_start,
    uint32_t m_rows,
    uint32_t n,
    uint32_t bytes_per_snp
) {
    Bed2BitUnpackF16Kernel op;
    op.Init(d_packed, d_lut4, d_row_idx, d_out, row_start, m_rows, n, bytes_per_snp);
    op.Process();
}

#ifndef __CCE_KT_TEST__
extern "C" int jx_ascendc_unpack_bed2bit_f16(
    void* stream,
    const uint8_t* d_packed,
    const float* d_lut4,
    const uint32_t* d_row_idx,
    void* d_out,
    uint32_t row_start,
    uint32_t m_rows,
    uint32_t n,
    uint32_t bytes_per_snp,
    uint32_t block_dim
) {
    if (!d_packed || !d_lut4 || !d_out || m_rows == 0u || n == 0u) {
        return -1;
    }
    const uint32_t expected_bps = (n + 3u) / 4u;
    if (bytes_per_snp != expected_bps) {
        return -2;
    }
    uint32_t launch_blocks = (block_dim > 0u) ? block_dim : 40u;
    if (launch_blocks > m_rows) {
        launch_blocks = m_rows;
    }
    jx_ascendc_unpack_bed2bit_f16_kernel<<<launch_blocks, nullptr, stream>>>(
        const_cast<uint8_t*>(d_packed),
        const_cast<float*>(d_lut4),
        const_cast<uint32_t*>(d_row_idx),
        d_out,
        row_start,
        m_rows,
        n,
        bytes_per_snp
    );
    return 0;
}
#endif // !__CCE_KT_TEST__

namespace {

constexpr uint32_t kFwdRowBatch = 32;
constexpr uint32_t kFwdTileBytes = 512;
constexpr uint32_t kFwdTileElems = kFwdTileBytes * 4;
constexpr uint32_t kAdjRowBatch = 64;
constexpr uint32_t kMaxKBlock = 8;
constexpr uint32_t kAdjTileBytes = 512;
constexpr uint32_t kAdjTileElems = kAdjTileBytes * 4;

// Fused on-device 2-bit forward projection:
//   T_cm[k, m_rows] = (Z_2bit[row_start .. row_start + m_rows, 0..n] * V_cm[k, n]^T)^T
// Never materializes FP32 Z to HBM; reuses each V tile across kFwdRowBatch=32 rows in UB.
class Bed2BitGemmFwdF32Kernel {
public:
    __aicore__ inline Bed2BitGemmFwdF32Kernel() {}

    __aicore__ inline void Init(
        GM_ADDR d_packed,
        GM_ADDR d_lut4,
        GM_ADDR d_row_idx,
        GM_ADDR d_v_cm,
        GM_ADDR d_t_cm,
        uint32_t row_start,
        uint32_t m_rows,
        uint32_t n,
        uint32_t k,
        uint32_t bytes_per_snp
    ) {
        const uint32_t block_idx = AscendC::GetBlockIdx();
        const uint32_t block_num = AscendC::GetBlockNum();
        const uint32_t rows_per_core = (m_rows + block_num - 1u) / block_num;
        row_begin_ = block_idx * rows_per_core;
        row_end_ = row_begin_ + rows_per_core;
        if (row_end_ > m_rows) {
            row_end_ = m_rows;
        }

        row_start_ = row_start;
        m_rows_ = m_rows;
        n_ = n;
        k_ = k;
        bytes_per_snp_ = bytes_per_snp;
        has_row_idx_ = (d_row_idx != nullptr);

        packed_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(d_packed));
        lut_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_lut4));
        if (has_row_idx_) {
            row_idx_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(d_row_idx));
        }
        v_cm_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_v_cm));
        t_cm_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_t_cm));

        // Total UB footprint: ~124 KB (well within 910B3's 192 KB UB; double-buffered packed,
        // 32-row V tile reuse across all kFwdRowBatch=32 rows per sample tile).
        pipe_.InitBuffer(in_queue_, kBufferNum, kFwdTileBytes);
        pipe_.InitBuffer(lut_queue_, 1, kFwdRowBatch * 4u * sizeof(float));
        if (has_row_idx_) {
            pipe_.InitBuffer(ridx_queue_, 1, kFwdRowBatch * sizeof(uint32_t));
        }
        pipe_.InitBuffer(v_queue_, 1, kMaxKBlock * kFwdTileElems * sizeof(float));
        pipe_.InitBuffer(t_out_queue_, 1, kMaxKBlock * kFwdRowBatch * sizeof(float));

        pipe_.InitBuffer(expand_off_buf_, kFwdTileElems * sizeof(uint32_t));
        pipe_.InitBuffer(scale_buf_, kFwdTileElems * sizeof(int16_t));
        pipe_.InitBuffer(mask12_buf_, kFwdTileElems * sizeof(int16_t));

        pipe_.InitBuffer(in_f16_buf_, kFwdTileBytes * sizeof(half));
        pipe_.InitBuffer(in_i16_buf_, kFwdTileBytes * sizeof(int16_t));
        pipe_.InitBuffer(tmp_i16_a_buf_, kFwdTileElems * sizeof(int16_t));
        pipe_.InitBuffer(tmp_i16_b_buf_, kFwdTileElems * sizeof(int16_t));
        pipe_.InitBuffer(tmp_f32_buf_, kFwdTileElems * sizeof(float));
        pipe_.InitBuffer(tmp_i32_buf_, kFwdTileElems * sizeof(int32_t));
        pipe_.InitBuffer(z_f32_buf_, kFwdTileElems * sizeof(float));
        pipe_.InitBuffer(red_f32_buf_, kFwdRowBatch * kMaxKBlock * 8u * sizeof(float));

        AscendC::LocalTensor<uint32_t> expand_off = expand_off_buf_.Get<uint32_t>();
        AscendC::LocalTensor<int16_t> scale = scale_buf_.Get<int16_t>();
        AscendC::LocalTensor<int16_t> mask12 = mask12_buf_.Get<int16_t>();
        for (uint32_t b = 0u; b < kFwdTileBytes; ++b) {
            const uint32_t byte_off = b * static_cast<uint32_t>(sizeof(int16_t));
            const uint32_t base = b * 4u;
            expand_off.SetValue(base + 0u, byte_off);
            expand_off.SetValue(base + 1u, byte_off);
            expand_off.SetValue(base + 2u, byte_off);
            expand_off.SetValue(base + 3u, byte_off);
            scale.SetValue(base + 0u, static_cast<int16_t>(64));
            scale.SetValue(base + 1u, static_cast<int16_t>(16));
            scale.SetValue(base + 2u, static_cast<int16_t>(4));
            scale.SetValue(base + 3u, static_cast<int16_t>(1));
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::Duplicate(mask12, static_cast<int16_t>(12), static_cast<int32_t>(kFwdTileElems));
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void EnqueueVTile(uint32_t tile_col_byte, uint32_t k0, uint32_t cur_k) {
        const uint32_t tile_col_start = tile_col_byte * 4u;
        uint32_t tile_elems = n_ - tile_col_start;
        if (tile_elems > kFwdTileElems) {
            tile_elems = kFwdTileElems;
        }
        AscendC::LocalTensor<float> v_in = v_queue_.AllocTensor<float>();
        AscendC::DataCopyExtParams v_copy{
            1,
            static_cast<uint32_t>(tile_elems * sizeof(float)),
            0, 0, 0
        };
        AscendC::DataCopyPadExtParams<float> v_pad{false, 0, 0, 0.0f};
        for (uint32_t c = 0u; c < cur_k; ++c) {
            const uint64_t v_off =
                static_cast<uint64_t>(k0 + c) * static_cast<uint64_t>(n_) +
                static_cast<uint64_t>(tile_col_start);
            AscendC::DataCopyPad(
                v_in[c * kFwdTileElems],
                v_cm_gm_[v_off],
                v_copy,
                v_pad
            );
        }
        v_queue_.EnQue(v_in);
    }

    __aicore__ inline void EnqueueFwdRow(
        uint32_t br,
        uint32_t batch_abs_start,
        uint32_t col_byte,
        uint32_t cur_bytes,
        const AscendC::LocalTensor<uint32_t>& ridx_batch
    ) {
        const uint32_t abs_r = batch_abs_start + br;
        const uint32_t src_r = has_row_idx_ ? ridx_batch.GetValue(br) : abs_r;
        const uint64_t packed_off =
            static_cast<uint64_t>(src_r) * static_cast<uint64_t>(bytes_per_snp_) +
            static_cast<uint64_t>(col_byte);
        AscendC::LocalTensor<uint8_t> in_local = in_queue_.AllocTensor<uint8_t>();
        AscendC::DataCopyExtParams copy_params{1, cur_bytes, 0, 0, 0};
        AscendC::DataCopyPadExtParams<uint8_t> pad_params{false, 0, 0, 0};
        AscendC::DataCopyPad(in_local, packed_gm_[packed_off], copy_params, pad_params);
        in_queue_.EnQue(in_local);
    }

    __aicore__ inline void Process() {
        if (row_begin_ >= row_end_) {
            return;
        }
        AscendC::LocalTensor<half> in_f16 = in_f16_buf_.Get<half>();
        AscendC::LocalTensor<int16_t> in_i16 = in_i16_buf_.Get<int16_t>();
        AscendC::LocalTensor<int16_t> tmp_i16_a = tmp_i16_a_buf_.Get<int16_t>();
        AscendC::LocalTensor<int16_t> tmp_i16_b = tmp_i16_b_buf_.Get<int16_t>();
        AscendC::LocalTensor<float> tmp_f32 = tmp_f32_buf_.Get<float>();
        AscendC::LocalTensor<int32_t> tmp_i32 = tmp_i32_buf_.Get<int32_t>();
        AscendC::LocalTensor<float> work_f32 = tmp_i32_buf_.Get<float>();
        AscendC::LocalTensor<float> z_f32 = z_f32_buf_.Get<float>();
        AscendC::LocalTensor<float> red_f32 = red_f32_buf_.Get<float>();
        AscendC::LocalTensor<uint32_t> expand_off = expand_off_buf_.Get<uint32_t>();
        AscendC::LocalTensor<int16_t> scale = scale_buf_.Get<int16_t>();
        AscendC::LocalTensor<int16_t> mask12 = mask12_buf_.Get<int16_t>();

        for (uint32_t batch_r = row_begin_; batch_r < row_end_; batch_r += kFwdRowBatch) {
            uint32_t cur_batch = row_end_ - batch_r;
            if (cur_batch > kFwdRowBatch) {
                cur_batch = kFwdRowBatch;
            }
            const uint32_t batch_abs_start = row_start_ + batch_r;

            {
                AscendC::LocalTensor<float> lut_in = lut_queue_.AllocTensor<float>();
                AscendC::DataCopyExtParams lut_copy{
                    1,
                    static_cast<uint32_t>(cur_batch * 4u * sizeof(float)),
                    0, 0, 0
                };
                AscendC::DataCopyPadExtParams<float> lut_pad{false, 0, 0, 0.0f};
                AscendC::DataCopyPad(
                    lut_in,
                    lut_gm_[static_cast<uint64_t>(batch_abs_start) * 4ull],
                    lut_copy,
                    lut_pad
                );
                lut_queue_.EnQue(lut_in);
            }
            AscendC::LocalTensor<float> lut_batch = lut_queue_.DeQue<float>();

            AscendC::LocalTensor<uint32_t> ridx_batch;
            if (has_row_idx_) {
                AscendC::LocalTensor<uint32_t> ridx_in = ridx_queue_.AllocTensor<uint32_t>();
                AscendC::DataCopyExtParams ridx_copy{
                    1,
                    static_cast<uint32_t>(cur_batch * sizeof(uint32_t)),
                    0, 0, 0
                };
                AscendC::DataCopyPadExtParams<uint32_t> ridx_pad{false, 0, 0, 0u};
                AscendC::DataCopyPad(
                    ridx_in,
                    row_idx_gm_[static_cast<uint64_t>(batch_abs_start)],
                    ridx_copy,
                    ridx_pad
                );
                ridx_queue_.EnQue(ridx_in);
                ridx_batch = ridx_queue_.DeQue<uint32_t>();
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            }

            for (uint32_t k0 = 0u; k0 < k_; k0 += kMaxKBlock) {
                uint32_t cur_k = k_ - k0;
                if (cur_k > kMaxKBlock) {
                    cur_k = kMaxKBlock;
                }
                float t_acc[kMaxKBlock * kFwdRowBatch];
                for (uint32_t i = 0u; i < cur_k * kFwdRowBatch; ++i) {
                    t_acc[i] = 0.0f;
                }

                // Outer loop over sample tiles so each V tile is loaded once and reused
                // across all cur_batch <= 32 rows (16x less V traffic than 2-row reuse),
                // with a single batched V_S sync per sample tile.
                for (uint32_t col_byte = 0u; col_byte < bytes_per_snp_; col_byte += kFwdTileBytes) {
                    uint32_t cur_bytes = bytes_per_snp_ - col_byte;
                    if (cur_bytes > kFwdTileBytes) {
                        cur_bytes = kFwdTileBytes;
                    }
                    const uint32_t col_start = col_byte * 4u;
                    uint32_t cur_elems = n_ - col_start;
                    if (cur_elems > kFwdTileElems) {
                        cur_elems = kFwdTileElems;
                    }
                    const int32_t bytes_pad = static_cast<int32_t>((cur_bytes + 31u) & ~31u);
                    const int32_t elems_pad = static_cast<int32_t>((cur_elems + 63u) & ~63u);

                    EnqueueVTile(col_byte, k0, cur_k);
                    if (cur_batch > 0u) {
                        EnqueueFwdRow(0u, batch_abs_start, col_byte, cur_bytes, ridx_batch);
                    }
                    AscendC::LocalTensor<float> v_tiles = v_queue_.DeQue<float>();
                    if (cur_elems < static_cast<uint32_t>(elems_pad)) {
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                        for (uint32_t c = 0u; c < cur_k; ++c) {
                            const uint32_t base = c * kFwdTileElems;
                            for (uint32_t e = cur_elems; e < static_cast<uint32_t>(elems_pad); ++e) {
                                v_tiles.SetValue(base + e, 0.0f);
                            }
                        }
                        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                    }

                    for (uint32_t br = 0u; br < cur_batch; ++br) {
                        if (br + 1u < cur_batch) {
                            EnqueueFwdRow(br + 1u, batch_abs_start, col_byte, cur_bytes, ridx_batch);
                        }
                        const uint32_t lut_byte_base = br * static_cast<uint32_t>(4u * sizeof(float));
                        AscendC::LocalTensor<uint8_t> in_local = in_queue_.DeQue<uint8_t>();

                        AscendC::Cast(in_f16, in_local, AscendC::RoundMode::CAST_NONE, bytes_pad);
                        AscendC::Cast(in_i16, in_f16, AscendC::RoundMode::CAST_RINT, bytes_pad);
                        AscendC::Gather(tmp_i16_a, in_i16, expand_off, 0u, elems_pad);
                        AscendC::Mul(tmp_i16_b, tmp_i16_a, scale, elems_pad);
                        AscendC::ShiftRight(tmp_i16_a, tmp_i16_b, static_cast<int16_t>(4), elems_pad);
                        AscendC::And(tmp_i16_b, tmp_i16_a, mask12, elems_pad);
                        AscendC::Cast(tmp_f32, tmp_i16_b, AscendC::RoundMode::CAST_NONE, elems_pad);
                        AscendC::Cast(tmp_i32, tmp_f32, AscendC::RoundMode::CAST_RINT, elems_pad);
                        AscendC::Gather(z_f32, lut_batch, tmp_i32.ReinterpretCast<uint32_t>(), lut_byte_base, elems_pad);
                        AscendC::PipeBarrier<PIPE_V>();

                        in_queue_.FreeTensor(in_local);

                        for (uint32_t c = 0u; c < cur_k; ++c) {
                            const uint32_t slot = br * cur_k + c;
                            AscendC::Mul(tmp_f32, z_f32, v_tiles[c * kFwdTileElems], elems_pad);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::ReduceSum<float>(
                                red_f32[slot * 8u],
                                tmp_f32,
                                work_f32,
                                elems_pad
                            );
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                    }

                    v_queue_.FreeTensor(v_tiles);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    for (uint32_t br = 0u; br < cur_batch; ++br) {
                        for (uint32_t c = 0u; c < cur_k; ++c) {
                            t_acc[c * kFwdRowBatch + br] += red_f32.GetValue((br * cur_k + c) * 8u);
                        }
                    }
                }

                // Write cur_k x cur_batch outputs to T_cm[(k0 + c) * m_rows + batch_r].
                {
                    AscendC::LocalTensor<float> t_out_local = t_out_queue_.AllocTensor<float>();
                    for (uint32_t c = 0u; c < cur_k; ++c) {
                        for (uint32_t br = 0u; br < cur_batch; ++br) {
                            t_out_local.SetValue(c * kFwdRowBatch + br, t_acc[c * kFwdRowBatch + br]);
                        }
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                    AscendC::PipeBarrier<PIPE_V>();
                    t_out_queue_.EnQue(t_out_local);
                }
                AscendC::LocalTensor<float> t_out_ready = t_out_queue_.DeQue<float>();
                AscendC::DataCopyExtParams t_copy{
                    1,
                    static_cast<uint32_t>(cur_batch * sizeof(float)),
                    0, 0, 0
                };
                for (uint32_t c = 0u; c < cur_k; ++c) {
                    const uint64_t t_off =
                        static_cast<uint64_t>(k0 + c) * static_cast<uint64_t>(m_rows_) +
                        static_cast<uint64_t>(batch_r);
                    AscendC::DataCopyPad(t_cm_gm_[t_off], t_out_ready[c * kFwdRowBatch], t_copy);
                }
                t_out_queue_.FreeTensor(t_out_ready);
            }

            if (has_row_idx_) {
                ridx_queue_.FreeTensor(ridx_batch);
            }
            lut_queue_.FreeTensor(lut_batch);
        }
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, kBufferNum> in_queue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> lut_queue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> ridx_queue_;
    AscendC::TQue<AscendC::TPosition::VECIN, kBufferNum> v_queue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> t_out_queue_;

    AscendC::TBuf<AscendC::TPosition::VECCALC> expand_off_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scale_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> mask12_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> in_f16_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> in_i16_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_i16_a_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_i16_b_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_f32_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_i32_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> z_f32_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> red_f32_buf_;

    AscendC::GlobalTensor<uint8_t> packed_gm_;
    AscendC::GlobalTensor<float> lut_gm_;
    AscendC::GlobalTensor<uint32_t> row_idx_gm_;
    AscendC::GlobalTensor<float> v_cm_gm_;
    AscendC::GlobalTensor<float> t_cm_gm_;

    uint32_t row_begin_ = 0u;
    uint32_t row_end_ = 0u;
    uint32_t row_start_ = 0u;
    uint32_t m_rows_ = 0u;
    uint32_t n_ = 0u;
    uint32_t k_ = 0u;
    uint32_t bytes_per_snp_ = 0u;
    bool has_row_idx_ = false;
};

// Fused on-device 2-bit adjoint projection:
//   Y_cm[k, n] = (Z_2bit[row_start .. row_start + m_rows, 0..n]^T * T_cm[k, m_rows]^T)^T
// Partitions sample columns across AI Cores (zero atomics, zero partials buffer) and
// accumulates directly in UB without materializing FP32 Z to HBM.
class Bed2BitGemmAdjF32Kernel {
public:
    __aicore__ inline Bed2BitGemmAdjF32Kernel() {}

    __aicore__ inline void Init(
        GM_ADDR d_packed,
        GM_ADDR d_lut4,
        GM_ADDR d_row_idx,
        GM_ADDR d_t_cm,
        GM_ADDR d_y_cm,
        uint32_t row_start,
        uint32_t m_rows,
        uint32_t n,
        uint32_t k,
        uint32_t bytes_per_snp,
        uint32_t accumulate
    ) {
        const uint32_t block_idx = AscendC::GetBlockIdx();
        const uint32_t block_num = AscendC::GetBlockNum();
        const uint32_t raw_bpc = (bytes_per_snp + block_num - 1u) / block_num;
        const uint32_t bytes_per_core = (raw_bpc + 31u) & ~31u;
        byte_begin_ = block_idx * bytes_per_core;
        byte_end_ = byte_begin_ + bytes_per_core;
        if (byte_end_ > bytes_per_snp) {
            byte_end_ = bytes_per_snp;
        }

        row_start_ = row_start;
        m_rows_ = m_rows;
        n_ = n;
        k_ = k;
        bytes_per_snp_ = bytes_per_snp;
        has_row_idx_ = (d_row_idx != nullptr);
        accumulate_ = (accumulate != 0u);

        packed_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(d_packed));
        lut_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_lut4));
        if (has_row_idx_) {
            row_idx_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(d_row_idx));
        }
        t_cm_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_t_cm));
        y_cm_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_y_cm));

        // Total UB footprint: ~118 KB (well within 910B3's 192 KB UB).
        pipe_.InitBuffer(in_queue_, kBufferNum, kAdjTileBytes);
        pipe_.InitBuffer(lut_queue_, 1, kAdjRowBatch * 4u * sizeof(float));
        pipe_.InitBuffer(t_queue_, 1, kMaxKBlock * kAdjRowBatch * sizeof(float));
        if (has_row_idx_) {
            pipe_.InitBuffer(ridx_queue_, 1, kAdjRowBatch * sizeof(uint32_t));
        }
        pipe_.InitBuffer(out_queue_, 1, kMaxKBlock * kAdjTileElems * sizeof(float));

        pipe_.InitBuffer(expand_off_buf_, kAdjTileElems * sizeof(uint32_t));
        pipe_.InitBuffer(scale_buf_, kAdjTileElems * sizeof(int16_t));
        pipe_.InitBuffer(mask12_buf_, kAdjTileElems * sizeof(int16_t));

        pipe_.InitBuffer(in_f16_buf_, kAdjTileBytes * sizeof(half));
        pipe_.InitBuffer(in_i16_buf_, kAdjTileBytes * sizeof(int16_t));
        pipe_.InitBuffer(tmp_i16_a_buf_, kAdjTileElems * sizeof(int16_t));
        pipe_.InitBuffer(tmp_i16_b_buf_, kAdjTileElems * sizeof(int16_t));
        pipe_.InitBuffer(tmp_f32_buf_, kAdjTileElems * sizeof(float));
        pipe_.InitBuffer(tmp_i32_buf_, kAdjTileElems * sizeof(int32_t));
        pipe_.InitBuffer(z_f32_buf_, kAdjTileElems * sizeof(float));

        AscendC::LocalTensor<uint32_t> expand_off = expand_off_buf_.Get<uint32_t>();
        AscendC::LocalTensor<int16_t> scale = scale_buf_.Get<int16_t>();
        AscendC::LocalTensor<int16_t> mask12 = mask12_buf_.Get<int16_t>();
        for (uint32_t b = 0u; b < kAdjTileBytes; ++b) {
            const uint32_t byte_off = b * static_cast<uint32_t>(sizeof(int16_t));
            const uint32_t base = b * 4u;
            expand_off.SetValue(base + 0u, byte_off);
            expand_off.SetValue(base + 1u, byte_off);
            expand_off.SetValue(base + 2u, byte_off);
            expand_off.SetValue(base + 3u, byte_off);
            scale.SetValue(base + 0u, static_cast<int16_t>(64));
            scale.SetValue(base + 1u, static_cast<int16_t>(16));
            scale.SetValue(base + 2u, static_cast<int16_t>(4));
            scale.SetValue(base + 3u, static_cast<int16_t>(1));
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::Duplicate(mask12, static_cast<int16_t>(12), static_cast<int32_t>(kAdjTileElems));
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void EnqueueAdjRow(
        uint32_t row_br,
        uint32_t batch_abs_start,
        uint32_t col_byte,
        uint32_t cur_bytes,
        const AscendC::LocalTensor<uint32_t>& ridx_batch
    ) {
        const uint32_t abs_r = batch_abs_start + row_br;
        const uint32_t src_r = has_row_idx_ ? ridx_batch.GetValue(row_br) : abs_r;
        const uint64_t packed_off =
            static_cast<uint64_t>(src_r) * static_cast<uint64_t>(bytes_per_snp_) +
            static_cast<uint64_t>(col_byte);
        AscendC::LocalTensor<uint8_t> in_local = in_queue_.AllocTensor<uint8_t>();
        AscendC::DataCopyExtParams copy_params{1, cur_bytes, 0, 0, 0};
        AscendC::DataCopyPadExtParams<uint8_t> pad_params{false, 0, 0, 0};
        AscendC::DataCopyPad(in_local, packed_gm_[packed_off], copy_params, pad_params);
        in_queue_.EnQue(in_local);
    }

    __aicore__ inline void Process() {
        if (byte_begin_ >= byte_end_) {
            return;
        }
        AscendC::LocalTensor<half> in_f16 = in_f16_buf_.Get<half>();
        AscendC::LocalTensor<int16_t> in_i16 = in_i16_buf_.Get<int16_t>();
        AscendC::LocalTensor<int16_t> tmp_i16_a = tmp_i16_a_buf_.Get<int16_t>();
        AscendC::LocalTensor<int16_t> tmp_i16_b = tmp_i16_b_buf_.Get<int16_t>();
        AscendC::LocalTensor<float> tmp_f32 = tmp_f32_buf_.Get<float>();
        AscendC::LocalTensor<int32_t> tmp_i32 = tmp_i32_buf_.Get<int32_t>();
        AscendC::LocalTensor<float> z_f32 = z_f32_buf_.Get<float>();
        AscendC::LocalTensor<uint32_t> expand_off = expand_off_buf_.Get<uint32_t>();
        AscendC::LocalTensor<int16_t> scale = scale_buf_.Get<int16_t>();
        AscendC::LocalTensor<int16_t> mask12 = mask12_buf_.Get<int16_t>();

        for (uint32_t col_byte = byte_begin_; col_byte < byte_end_; col_byte += kAdjTileBytes) {
            uint32_t cur_bytes = byte_end_ - col_byte;
            if (cur_bytes > kAdjTileBytes) {
                cur_bytes = kAdjTileBytes;
            }
            const uint32_t col_start = col_byte * 4u;
            uint32_t cur_elems = n_ - col_start;
            if (cur_elems > cur_bytes * 4u) {
                cur_elems = cur_bytes * 4u;
            }
            const int32_t bytes_pad = static_cast<int32_t>((cur_bytes + 31u) & ~31u);
            const int32_t elems_pad = static_cast<int32_t>((cur_elems + 63u) & ~63u);

            for (uint32_t k0 = 0u; k0 < k_; k0 += kMaxKBlock) {
                uint32_t cur_k = k_ - k0;
                if (cur_k > kMaxKBlock) {
                    cur_k = kMaxKBlock;
                }
                AscendC::LocalTensor<float> y_acc = out_queue_.AllocTensor<float>();
                if (accumulate_) {
                    AscendC::DataCopyExtParams y_in_copy{
                        1,
                        static_cast<uint32_t>(cur_elems * sizeof(float)),
                        0, 0, 0
                    };
                    AscendC::DataCopyPadExtParams<float> y_in_pad{false, 0, 0, 0.0f};
                    for (uint32_t c = 0u; c < cur_k; ++c) {
                        const uint64_t y_off =
                            static_cast<uint64_t>(k0 + c) * static_cast<uint64_t>(n_) +
                            static_cast<uint64_t>(col_start);
                        AscendC::DataCopyPad(
                            y_acc[c * kAdjTileElems],
                            y_cm_gm_[y_off],
                            y_in_copy,
                            y_in_pad
                        );
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
                } else {
                    AscendC::Duplicate(y_acc, 0.0f, static_cast<int32_t>(cur_k * kAdjTileElems));
                    AscendC::PipeBarrier<PIPE_V>();
                }

                for (uint32_t batch_r = 0u; batch_r < m_rows_; batch_r += kAdjRowBatch) {
                    uint32_t cur_batch = m_rows_ - batch_r;
                    if (cur_batch > kAdjRowBatch) {
                        cur_batch = kAdjRowBatch;
                    }
                    const uint32_t batch_abs_start = row_start_ + batch_r;

                    {
                        AscendC::LocalTensor<float> lut_in = lut_queue_.AllocTensor<float>();
                        AscendC::DataCopyExtParams lut_copy{
                            1,
                            static_cast<uint32_t>(cur_batch * 4u * sizeof(float)),
                            0, 0, 0
                        };
                        AscendC::DataCopyPadExtParams<float> lut_pad{false, 0, 0, 0.0f};
                        AscendC::DataCopyPad(
                            lut_in,
                            lut_gm_[static_cast<uint64_t>(batch_abs_start) * 4ull],
                            lut_copy,
                            lut_pad
                        );
                        lut_queue_.EnQue(lut_in);
                    }
                    AscendC::LocalTensor<float> lut_batch = lut_queue_.DeQue<float>();

                    {
                        AscendC::LocalTensor<float> t_in = t_queue_.AllocTensor<float>();
                        AscendC::DataCopyExtParams t_copy{
                            1,
                            static_cast<uint32_t>(cur_batch * sizeof(float)),
                            0, 0, 0
                        };
                        AscendC::DataCopyPadExtParams<float> t_pad{false, 0, 0, 0.0f};
                        for (uint32_t c = 0u; c < cur_k; ++c) {
                            const uint64_t t_off =
                                static_cast<uint64_t>(k0 + c) * static_cast<uint64_t>(m_rows_) +
                                static_cast<uint64_t>(batch_r);
                            AscendC::DataCopyPad(t_in[c * kAdjRowBatch], t_cm_gm_[t_off], t_copy, t_pad);
                        }
                        t_queue_.EnQue(t_in);
                    }
                    AscendC::LocalTensor<float> t_batch = t_queue_.DeQue<float>();

                    AscendC::LocalTensor<uint32_t> ridx_batch;
                    if (has_row_idx_) {
                        AscendC::LocalTensor<uint32_t> ridx_in = ridx_queue_.AllocTensor<uint32_t>();
                        AscendC::DataCopyExtParams ridx_copy{
                            1,
                            static_cast<uint32_t>(cur_batch * sizeof(uint32_t)),
                            0, 0, 0
                        };
                        AscendC::DataCopyPadExtParams<uint32_t> ridx_pad{false, 0, 0, 0u};
                        AscendC::DataCopyPad(
                            ridx_in,
                            row_idx_gm_[static_cast<uint64_t>(batch_abs_start)],
                            ridx_copy,
                            ridx_pad
                        );
                        ridx_queue_.EnQue(ridx_in);
                        ridx_batch = ridx_queue_.DeQue<uint32_t>();
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

                    if (cur_batch > 0u) {
                        EnqueueAdjRow(0u, batch_abs_start, col_byte, cur_bytes, ridx_batch);
                    }
                    for (uint32_t br = 0u; br < cur_batch; ++br) {
                        if (br + 1u < cur_batch) {
                            EnqueueAdjRow(br + 1u, batch_abs_start, col_byte, cur_bytes, ridx_batch);
                        }
                        const uint32_t lut_byte_base = br * static_cast<uint32_t>(4u * sizeof(float));
                        AscendC::LocalTensor<uint8_t> in_local = in_queue_.DeQue<uint8_t>();

                        AscendC::Cast(in_f16, in_local, AscendC::RoundMode::CAST_NONE, bytes_pad);
                        AscendC::Cast(in_i16, in_f16, AscendC::RoundMode::CAST_RINT, bytes_pad);
                        AscendC::Gather(tmp_i16_a, in_i16, expand_off, 0u, elems_pad);
                        AscendC::Mul(tmp_i16_b, tmp_i16_a, scale, elems_pad);
                        AscendC::ShiftRight(tmp_i16_a, tmp_i16_b, static_cast<int16_t>(4), elems_pad);
                        AscendC::And(tmp_i16_b, tmp_i16_a, mask12, elems_pad);
                        AscendC::Cast(tmp_f32, tmp_i16_b, AscendC::RoundMode::CAST_NONE, elems_pad);
                        AscendC::Cast(tmp_i32, tmp_f32, AscendC::RoundMode::CAST_RINT, elems_pad);
                        AscendC::Gather(z_f32, lut_batch, tmp_i32.ReinterpretCast<uint32_t>(), lut_byte_base, elems_pad);
                        AscendC::PipeBarrier<PIPE_V>();

                        in_queue_.FreeTensor(in_local);

                        for (uint32_t c = 0u; c < cur_k; ++c) {
                            const float tv = t_batch.GetValue(c * kAdjRowBatch + br);
                            if (tv != 0.0f) {
                                AscendC::Axpy(y_acc[c * kAdjTileElems], z_f32, tv, elems_pad);
                            }
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                    }

                    if (has_row_idx_) {
                        ridx_queue_.FreeTensor(ridx_batch);
                    }
                    t_queue_.FreeTensor(t_batch);
                    lut_queue_.FreeTensor(lut_batch);
                }

                out_queue_.EnQue(y_acc);
                AscendC::LocalTensor<float> y_out = out_queue_.DeQue<float>();
                AscendC::DataCopyExtParams y_copy{
                    1,
                    static_cast<uint32_t>(cur_elems * sizeof(float)),
                    0, 0, 0
                };
                for (uint32_t c = 0u; c < cur_k; ++c) {
                    const uint64_t y_off =
                        static_cast<uint64_t>(k0 + c) * static_cast<uint64_t>(n_) +
                        static_cast<uint64_t>(col_start);
                    AscendC::DataCopyPad(y_cm_gm_[y_off], y_out[c * kAdjTileElems], y_copy);
                }
                out_queue_.FreeTensor(y_out);
            }
        }
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, kBufferNum> in_queue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> lut_queue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> t_queue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> ridx_queue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> out_queue_;

    AscendC::TBuf<AscendC::TPosition::VECCALC> expand_off_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scale_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> mask12_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> in_f16_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> in_i16_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_i16_a_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_i16_b_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_f32_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_i32_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> z_f32_buf_;

    AscendC::GlobalTensor<uint8_t> packed_gm_;
    AscendC::GlobalTensor<float> lut_gm_;
    AscendC::GlobalTensor<uint32_t> row_idx_gm_;
    AscendC::GlobalTensor<float> t_cm_gm_;
    AscendC::GlobalTensor<float> y_cm_gm_;

    uint32_t byte_begin_ = 0u;
    uint32_t byte_end_ = 0u;
    uint32_t row_start_ = 0u;
    uint32_t m_rows_ = 0u;
    uint32_t n_ = 0u;
    uint32_t k_ = 0u;
    uint32_t bytes_per_snp_ = 0u;
    bool has_row_idx_ = false;
    bool accumulate_ = false;
};

} // namespace

extern "C" __global__ __aicore__ void jx_ascendc_bed2bit_gemm_fwd_f32_kernel(
    GM_ADDR d_packed,
    GM_ADDR d_lut4,
    GM_ADDR d_row_idx,
    GM_ADDR d_v_cm,
    GM_ADDR d_t_cm,
    uint32_t row_start,
    uint32_t m_rows,
    uint32_t n,
    uint32_t k,
    uint32_t bytes_per_snp
) {
    Bed2BitGemmFwdF32Kernel op;
    op.Init(d_packed, d_lut4, d_row_idx, d_v_cm, d_t_cm, row_start, m_rows, n, k, bytes_per_snp);
    op.Process();
}

extern "C" __global__ __aicore__ void jx_ascendc_bed2bit_gemm_adj_f32_kernel(
    GM_ADDR d_packed,
    GM_ADDR d_lut4,
    GM_ADDR d_row_idx,
    GM_ADDR d_t_cm,
    GM_ADDR d_y_cm,
    uint32_t row_start,
    uint32_t m_rows,
    uint32_t n,
    uint32_t k,
    uint32_t bytes_per_snp,
    uint32_t accumulate
) {
    Bed2BitGemmAdjF32Kernel op;
    op.Init(d_packed, d_lut4, d_row_idx, d_t_cm, d_y_cm, row_start, m_rows, n, k, bytes_per_snp, accumulate);
    op.Process();
}

#ifndef __CCE_KT_TEST__
extern "C" int jx_ascendc_bed2bit_gemm_fwd_f32(
    void* stream,
    const uint8_t* d_packed,
    const float* d_lut4,
    const uint32_t* d_row_idx,
    const float* d_v_cm,
    float* d_t_cm,
    uint32_t row_start,
    uint32_t m_rows,
    uint32_t n,
    uint32_t k,
    uint32_t bytes_per_snp,
    uint32_t block_dim
) {
    if (!d_packed || !d_lut4 || !d_v_cm || !d_t_cm || m_rows == 0u || n == 0u || k == 0u) {
        return -1;
    }
    const uint32_t expected_bps = (n + 3u) / 4u;
    if (bytes_per_snp != expected_bps) {
        return -2;
    }
    uint32_t launch_blocks = (block_dim > 0u) ? block_dim : 40u;
    if (launch_blocks > m_rows) {
        launch_blocks = m_rows;
    }
    jx_ascendc_bed2bit_gemm_fwd_f32_kernel<<<launch_blocks, nullptr, stream>>>(
        const_cast<uint8_t*>(d_packed),
        const_cast<float*>(d_lut4),
        const_cast<uint32_t*>(d_row_idx),
        const_cast<float*>(d_v_cm),
        d_t_cm,
        row_start,
        m_rows,
        n,
        k,
        bytes_per_snp
    );
    return 0;
}

extern "C" int jx_ascendc_bed2bit_gemm_adj_f32(
    void* stream,
    const uint8_t* d_packed,
    const float* d_lut4,
    const uint32_t* d_row_idx,
    const float* d_t_cm,
    float* d_y_cm,
    uint32_t row_start,
    uint32_t m_rows,
    uint32_t n,
    uint32_t k,
    uint32_t bytes_per_snp,
    uint32_t block_dim,
    uint32_t accumulate
) {
    if (!d_packed || !d_lut4 || !d_t_cm || !d_y_cm || m_rows == 0u || n == 0u || k == 0u) {
        return -1;
    }
    const uint32_t expected_bps = (n + 3u) / 4u;
    if (bytes_per_snp != expected_bps) {
        return -2;
    }
    uint32_t launch_blocks = (block_dim > 0u) ? block_dim : 40u;
    const uint32_t max_blocks = (bytes_per_snp + 31u) / 32u;
    if (launch_blocks > max_blocks) {
        launch_blocks = max_blocks;
    }
    if (launch_blocks == 0u) {
        launch_blocks = 1u;
    }
    jx_ascendc_bed2bit_gemm_adj_f32_kernel<<<launch_blocks, nullptr, stream>>>(
        const_cast<uint8_t*>(d_packed),
        const_cast<float*>(d_lut4),
        const_cast<uint32_t*>(d_row_idx),
        const_cast<float*>(d_t_cm),
        d_y_cm,
        row_start,
        m_rows,
        n,
        k,
        bytes_per_snp,
        accumulate
    );
    return 0;
}

extern "C" uint32_t jx_ascendc_ops_abi_version() {
    // v5: add jx_ascendc_unpack_bed2bit_f16 for experimental FP16 PCG panel path.
    return 5u;
}
#endif // !__CCE_KT_TEST__

#endif // defined(__CCE__) || defined(__CCE_KT_TEST__)
