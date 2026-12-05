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

#endif // defined(__CCE__) || defined(__CCE_KT_TEST__)
