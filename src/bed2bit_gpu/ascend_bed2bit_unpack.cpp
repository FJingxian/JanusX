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

// High-throughput nibble-LUT FP16 unpack kernel:
// - 2048B packed tiles (= 4096 nibbles = 8192 FP16 outputs = 16 KB DMA writes)
// - 16-entry half2 (uint32_t) nibble LUT per row halves Vector lane count (2x vs 4x)
// - Vectorized logarithmic Init() eliminates 4096 scalar UB stores per slab launch
// - 2D (row, col_split) core partitioning eliminates row-level load imbalance on 40 cores
constexpr uint32_t kF16TileBytes = 2048u;
constexpr uint32_t kF16TileNibs = kF16TileBytes * 2u;  // 4096 half2 (uint32_t) outputs
constexpr uint32_t kF16TileElems = kF16TileBytes * 4u; // 8192 FP16 outputs (16 KB)

__aicore__ inline uint32_t compute_f16_col_splits(uint32_t m_rows, uint32_t bytes_per_snp, uint32_t block_num) {
    const uint32_t num_col_tiles = (bytes_per_snp + kF16TileBytes - 1u) / kF16TileBytes;
    if (block_num <= 1u || num_col_tiles <= 1u) {
        return 1u;
    }
    if ((m_rows % block_num) == 0u || m_rows >= block_num * 8u) {
        return 1u;
    }
    uint32_t splits = 4u;
    if (splits > num_col_tiles) {
        splits = num_col_tiles;
    }
    return splits;
}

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

        row_start_ = row_start;
        m_rows_ = m_rows;
        n_ = n;
        bytes_per_snp_ = bytes_per_snp;
        has_row_idx_ = (d_row_idx != nullptr);

        num_col_tiles_ = (bytes_per_snp + kF16TileBytes - 1u) / kF16TileBytes;
        col_splits_ = compute_f16_col_splits(m_rows, bytes_per_snp, block_num);
        tiles_per_split_ = (num_col_tiles_ + col_splits_ - 1u) / col_splits_;
        const uint32_t total_tasks = m_rows * col_splits_;
        const uint32_t base_tasks = total_tasks / block_num;
        const uint32_t rem_tasks = total_tasks % block_num;
        if (block_idx < rem_tasks) {
            task_begin_ = block_idx * (base_tasks + 1u);
            task_end_ = task_begin_ + base_tasks + 1u;
        } else {
            task_begin_ = rem_tasks * (base_tasks + 1u) + (block_idx - rem_tasks) * base_tasks;
            task_end_ = task_begin_ + base_tasks;
        }

        packed_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(d_packed));
        lut_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_lut4));
        if (has_row_idx_) {
            row_idx_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(d_row_idx));
        }
        out_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(d_out));

        // Total UB footprint: ~125 KB (well within 910B3's 192 KB UB).
        pipe_.InitBuffer(in_queue_, kBufferNum, kF16TileBytes);
        pipe_.InitBuffer(out_queue_, kBufferNum, kF16TileElems * sizeof(half));
        pipe_.InitBuffer(lut_queue_, 1, 16u * sizeof(float));
        pipe_.InitBuffer(lut_f16_buf_, 16u * sizeof(half));
        pipe_.InitBuffer(nib_lut_buf_, 16u * sizeof(uint32_t));
        if (has_row_idx_) {
            pipe_.InitBuffer(ridx_queue_, 1, 8u * sizeof(uint32_t));
        }

        pipe_.InitBuffer(dup2_off_buf_, kF16TileNibs * sizeof(int32_t));
        pipe_.InitBuffer(nib_scale_buf_, kF16TileNibs * sizeof(int16_t));
        pipe_.InitBuffer(mask60_buf_, kF16TileNibs * sizeof(int16_t));

        pipe_.InitBuffer(in_f16_buf_, kF16TileBytes * sizeof(half));
        pipe_.InitBuffer(in_i16_buf_, kF16TileBytes * sizeof(int16_t));
        pipe_.InitBuffer(tmp_i16_a_buf_, kF16TileNibs * sizeof(int16_t));
        pipe_.InitBuffer(tmp_i16_b_buf_, kF16TileNibs * sizeof(int16_t));
        pipe_.InitBuffer(tmp_f32_buf_, kF16TileNibs * sizeof(float));
        pipe_.InitBuffer(tmp_i32_buf_, kF16TileNibs * sizeof(int32_t));

        if (task_begin_ >= task_end_) {
            return;
        }

        // Logarithmic vectorized construction of dup2_off and nib_scale (17 Vector ops vs 4096 scalar stores).
        AscendC::LocalTensor<int32_t> dup2_i32 = dup2_off_buf_.Get<int32_t>();
        AscendC::LocalTensor<int16_t> nib_scale = nib_scale_buf_.Get<int16_t>();
        AscendC::LocalTensor<int16_t> mask60 = mask60_buf_.Get<int16_t>();

        for (uint32_t i = 0u; i < 4u; ++i) {
            const int32_t off = static_cast<int32_t>(i * sizeof(int16_t));
            dup2_i32.SetValue(i * 2u + 0u, off);
            dup2_i32.SetValue(i * 2u + 1u, off);
        }
        for (uint32_t i = 0u; i < 8u; ++i) {
            nib_scale.SetValue(i * 2u + 0u, static_cast<int16_t>(16));
            nib_scale.SetValue(i * 2u + 1u, static_cast<int16_t>(1));
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        for (uint32_t len = 8u; len < kF16TileNibs; len <<= 1u) {
            AscendC::Adds(dup2_i32[len], dup2_i32[0], static_cast<int32_t>(len), static_cast<int32_t>(len));
            AscendC::PipeBarrier<PIPE_V>();
        }
        for (uint32_t len = 16u; len < kF16TileNibs; len <<= 1u) {
            AscendC::Adds(nib_scale[len], nib_scale[0], static_cast<int16_t>(0), static_cast<int32_t>(len));
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Duplicate(mask60, static_cast<int16_t>(60), static_cast<int32_t>(kF16TileNibs));
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Process() {
        if (task_begin_ >= task_end_) {
            return;
        }
        AscendC::LocalTensor<half> lut_f16 = lut_f16_buf_.Get<half>();
        AscendC::LocalTensor<uint32_t> nib_lut_u32 = nib_lut_buf_.Get<uint32_t>();
        uint32_t cached_row = 0xFFFFFFFFu;
        uint32_t cached_src_r = 0u;

        for (uint32_t tid = task_begin_; tid < task_end_; ++tid) {
            const uint32_t r = tid / col_splits_;
            const uint32_t cs = tid - r * col_splits_;
            const uint32_t tile_begin = cs * tiles_per_split_;
            uint32_t tile_end = tile_begin + tiles_per_split_;
            if (tile_end > num_col_tiles_) {
                tile_end = num_col_tiles_;
            }
            if (tile_begin >= tile_end) {
                continue;
            }

            if (r != cached_row) {
                const uint32_t abs_r = row_start_ + r;
                if (has_row_idx_) {
                    AscendC::LocalTensor<uint32_t> ridx_in = ridx_queue_.AllocTensor<uint32_t>();
                    AscendC::DataCopyExtParams ridx_copy{1, static_cast<uint32_t>(sizeof(uint32_t)), 0, 0, 0};
                    AscendC::DataCopyPadExtParams<uint32_t> ridx_pad{false, 0, 0, 0u};
                    AscendC::DataCopyPad(ridx_in, row_idx_gm_[static_cast<uint64_t>(abs_r)], ridx_copy, ridx_pad);
                    ridx_queue_.EnQue(ridx_in);
                    AscendC::LocalTensor<uint32_t> ridx_local = ridx_queue_.DeQue<uint32_t>();
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                    cached_src_r = ridx_local.GetValue(0u);
                    ridx_queue_.FreeTensor(ridx_local);
                } else {
                    cached_src_r = abs_r;
                }

                // Load 4-float LUT, cast to FP16, and build 16-entry half2 (uint32_t) nibble LUT in UB.
                {
                    AscendC::LocalTensor<float> lut_in = lut_queue_.AllocTensor<float>();
                    AscendC::DataCopyExtParams lut_copy{1, static_cast<uint32_t>(4u * sizeof(float)), 0, 0, 0};
                    AscendC::DataCopyPadExtParams<float> lut_pad{false, 0, 0, 0.0f};
                    AscendC::DataCopyPad(lut_in, lut_gm_[static_cast<uint64_t>(abs_r) * 4ull], lut_copy, lut_pad);
                    lut_queue_.EnQue(lut_in);
                }
                AscendC::LocalTensor<float> lut_row = lut_queue_.DeQue<float>();
                AscendC::Cast(lut_f16, lut_row, AscendC::RoundMode::CAST_NONE, 16);
                lut_queue_.FreeTensor(lut_row);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

                AscendC::LocalTensor<uint16_t> lut_u16 = lut_f16.ReinterpretCast<uint16_t>();
                const uint16_t h0 = lut_u16.GetValue(0u);
                const uint16_t h1 = lut_u16.GetValue(1u);
                const uint16_t h2 = lut_u16.GetValue(2u);
                const uint16_t h3 = lut_u16.GetValue(3u);
                const uint16_t h[4] = {h0, h1, h2, h3};
                for (uint32_t c1 = 0u; c1 < 4u; ++c1) {
                    const uint32_t hi = static_cast<uint32_t>(h[c1]) << 16u;
                    for (uint32_t c0 = 0u; c0 < 4u; ++c0) {
                        nib_lut_u32.SetValue(c1 * 4u + c0, static_cast<uint32_t>(h[c0]) | hi);
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                cached_row = r;
            }

            const uint64_t packed_row_off = static_cast<uint64_t>(cached_src_r) * static_cast<uint64_t>(bytes_per_snp_);
            const uint64_t out_row_off = static_cast<uint64_t>(r) * static_cast<uint64_t>(n_);

            for (uint32_t t = tile_begin; t < tile_end; ++t) {
                const uint32_t col_byte = t * kF16TileBytes;
                uint32_t cur_bytes = bytes_per_snp_ - col_byte;
                if (cur_bytes > kF16TileBytes) {
                    cur_bytes = kF16TileBytes;
                }
                const uint32_t col_start = col_byte * 4u;
                uint32_t cur_elems = n_ - col_start;
                if (cur_elems > kF16TileElems) {
                    cur_elems = kF16TileElems;
                }

                CopyIn(packed_row_off + col_byte, cur_bytes);
                ComputeVector(cur_bytes, nib_lut_u32);
                CopyOut(out_row_off + col_start, cur_elems);
            }
        }
    }

private:
    __aicore__ inline void CopyIn(uint64_t gm_byte_offset, uint32_t cur_bytes) {
        AscendC::LocalTensor<uint8_t> in_local = in_queue_.AllocTensor<uint8_t>();
        AscendC::DataCopyExtParams copy_params{1, cur_bytes, 0, 0, 0};
        AscendC::DataCopyPadExtParams<uint8_t> pad_params{false, 0, 0, 0};
        AscendC::DataCopyPad(in_local, packed_gm_[gm_byte_offset], copy_params, pad_params);
        in_queue_.EnQue(in_local);
    }

    __aicore__ inline void ComputeVector(
        uint32_t cur_bytes,
        const AscendC::LocalTensor<uint32_t>& nib_lut_u32
    ) {
        AscendC::LocalTensor<uint8_t> in_local = in_queue_.DeQue<uint8_t>();
        AscendC::LocalTensor<half> out_local = out_queue_.AllocTensor<half>();

        const uint32_t cur_nibs = cur_bytes * 2u;
        const int32_t bytes_pad = static_cast<int32_t>((cur_bytes + 31u) & ~31u);
        const int32_t nibs_pad = static_cast<int32_t>((cur_nibs + 63u) & ~63u);

        AscendC::LocalTensor<half> in_f16 = in_f16_buf_.Get<half>();
        AscendC::LocalTensor<int16_t> in_i16 = in_i16_buf_.Get<int16_t>();
        AscendC::LocalTensor<int16_t> tmp_i16_a = tmp_i16_a_buf_.Get<int16_t>();
        AscendC::LocalTensor<int16_t> tmp_i16_b = tmp_i16_b_buf_.Get<int16_t>();
        AscendC::LocalTensor<float> tmp_f32 = tmp_f32_buf_.Get<float>();
        AscendC::LocalTensor<int32_t> tmp_i32 = tmp_i32_buf_.Get<int32_t>();

        AscendC::LocalTensor<uint32_t> dup2_off = dup2_off_buf_.Get<int32_t>().ReinterpretCast<uint32_t>();
        AscendC::LocalTensor<int16_t> nib_scale = nib_scale_buf_.Get<int16_t>();
        AscendC::LocalTensor<int16_t> mask60 = mask60_buf_.Get<int16_t>();

        // 1. uint8 -> half -> int16 (exact for 0..255).
        AscendC::Cast(in_f16, in_local, AscendC::RoundMode::CAST_NONE, bytes_pad);
        AscendC::Cast(in_i16, in_f16, AscendC::RoundMode::CAST_RINT, bytes_pad);

        // 2. 2x replicate each byte into [lo_nibble, hi_nibble] lanes (half the work of 4x expansion).
        AscendC::Gather(tmp_i16_a, in_i16, dup2_off, 0u, nibs_pad);

        // 3. Extract 4-bit nibble * 4 ({0, 4, ..., 60}) byte offsets for the 16-entry half2 LUT.
        AscendC::Mul(tmp_i16_b, tmp_i16_a, nib_scale, nibs_pad);
        AscendC::ShiftRight(tmp_i16_a, tmp_i16_b, static_cast<int16_t>(2), nibs_pad);
        AscendC::And(tmp_i16_b, tmp_i16_a, mask60, nibs_pad);

        // 4. Convert nibble byte offsets to uint32 and Gather 2 FP16 outputs (1 uint32_t) per lane.
        AscendC::Cast(tmp_f32, tmp_i16_b, AscendC::RoundMode::CAST_NONE, nibs_pad);
        AscendC::Cast(tmp_i32, tmp_f32, AscendC::RoundMode::CAST_RINT, nibs_pad);
        AscendC::Gather(out_local.ReinterpretCast<uint32_t>(), nib_lut_u32, tmp_i32.ReinterpretCast<uint32_t>(), 0u, nibs_pad);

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
    AscendC::TBuf<AscendC::TPosition::VECCALC> nib_lut_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> dup2_off_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> nib_scale_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> mask60_buf_;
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

    uint32_t task_begin_ = 0u;
    uint32_t task_end_ = 0u;
    uint32_t num_col_tiles_ = 0u;
    uint32_t col_splits_ = 1u;
    uint32_t tiles_per_split_ = 1u;
    uint32_t row_start_ = 0u;
    uint32_t m_rows_ = 0u;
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
    const uint32_t num_col_tiles = (bytes_per_snp + kF16TileBytes - 1u) / kF16TileBytes;
    const uint32_t max_splits = (num_col_tiles < 4u) ? num_col_tiles : 4u;
    const uint32_t max_tasks = m_rows * (max_splits > 0u ? max_splits : 1u);
    if (launch_blocks > max_tasks) {
        launch_blocks = max_tasks;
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
                if (accumulate_) {
                    // out_queue_.FreeTensor only establishes MTE3 -> V sync, whereas the next
                    // (k0 or col_byte) iteration's accumulate load issues PIPE_MTE2 DataCopyPad
                    // into the same depth-1 UB slot. Explicitly wait MTE3 -> MTE2 to avoid
                    // overwriting y_out while PIPE_MTE3 is still draining it to GM.
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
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
#endif // !__CCE_KT_TEST__

namespace {

constexpr uint32_t kTiledTileBytes = 512u;
constexpr uint32_t kTiledTileElems = kTiledTileBytes * 4u;
constexpr uint32_t kTiledRowChunk = 16u;
constexpr uint32_t kTiledFwdBatch = 16u;
constexpr uint32_t kTiledFwdAccElems = 64u;
constexpr uint32_t kTiledAdjRowBatch = 64u;

// In-HBM superblock repack between row-major [cur_super_m, bytes_per_snp] and
// N-tiled [n_tiles, cur_super_m, tile_cur_bytes] with exact byte-for-byte size preservation.
class Bed2BitRepackSuperblockU8Kernel {
public:
    __aicore__ inline Bed2BitRepackSuperblockU8Kernel() {}

    __aicore__ inline void Init(
        GM_ADDR d_src,
        GM_ADDR d_dst,
        uint32_t m_rows,
        uint32_t bytes_per_snp,
        uint32_t to_tiled
    ) {
        block_idx_ = AscendC::GetBlockIdx();
        block_num_ = AscendC::GetBlockNum();
        m_rows_ = m_rows;
        bytes_per_snp_ = bytes_per_snp;
        to_tiled_ = (to_tiled != 0u);
        n_tiles_ = (bytes_per_snp + kTiledTileBytes - 1u) / kTiledTileBytes;

        src_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(d_src));
        dst_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(d_dst));

        // Total UB: 2 * 8 KB + 2 * 8 KB = 32 KB.
        pipe_.InitBuffer(in_queue_, kBufferNum, kTiledRowChunk * kTiledTileBytes);
        pipe_.InitBuffer(out_queue_, kBufferNum, kTiledRowChunk * kTiledTileBytes);
    }

    __aicore__ inline void Process() {
        for (uint32_t t = block_idx_; t < n_tiles_; t += block_num_) {
            const uint32_t col_byte = t * kTiledTileBytes;
            uint32_t cur_bytes = bytes_per_snp_ - col_byte;
            if (cur_bytes > kTiledTileBytes) {
                cur_bytes = kTiledTileBytes;
            }
            const uint32_t stride32 = (cur_bytes + 31u) & ~31u;
            const bool aligned32 = ((cur_bytes & 31u) == 0u);
            const uint64_t tile_base =
                static_cast<uint64_t>(m_rows_) * static_cast<uint64_t>(col_byte);

            for (uint32_t r0 = 0u; r0 < m_rows_; r0 += kTiledRowChunk) {
                uint32_t cur_chunk = m_rows_ - r0;
                if (cur_chunk > kTiledRowChunk) {
                    cur_chunk = kTiledRowChunk;
                }
                const uint64_t tiled_off =
                    tile_base + static_cast<uint64_t>(r0) * static_cast<uint64_t>(cur_bytes);
                AscendC::LocalTensor<uint8_t> in_local = in_queue_.AllocTensor<uint8_t>();
                AscendC::DataCopyPadExtParams<uint8_t> pad_params{false, 0, 0, 0};
                if (to_tiled_) {
                    AscendC::DataCopyExtParams row_copy{1, cur_bytes, 0, 0, 0};
                    for (uint32_t br = 0u; br < cur_chunk; ++br) {
                        const uint64_t src_off =
                            static_cast<uint64_t>(r0 + br) * static_cast<uint64_t>(bytes_per_snp_) +
                            static_cast<uint64_t>(col_byte);
                        AscendC::DataCopyPad(in_local[br * stride32], src_gm_[src_off], row_copy, pad_params);
                    }
                } else {
                    if (aligned32) {
                        AscendC::DataCopyExtParams burst_copy{1, cur_chunk * cur_bytes, 0, 0, 0};
                        AscendC::DataCopyPad(in_local, src_gm_[tiled_off], burst_copy, pad_params);
                    } else {
                        AscendC::DataCopyExtParams row_copy{1, cur_bytes, 0, 0, 0};
                        for (uint32_t br = 0u; br < cur_chunk; ++br) {
                            const uint64_t src_off =
                                tiled_off + static_cast<uint64_t>(br) * static_cast<uint64_t>(cur_bytes);
                            AscendC::DataCopyPad(in_local[br * stride32], src_gm_[src_off], row_copy, pad_params);
                        }
                    }
                }
                in_queue_.EnQue(in_local);
                AscendC::LocalTensor<uint8_t> in_ready = in_queue_.DeQue<uint8_t>();
                AscendC::LocalTensor<uint8_t> out_local = out_queue_.AllocTensor<uint8_t>();
                AscendC::DataCopy(out_local, in_ready, cur_chunk * stride32);
                in_queue_.FreeTensor(in_ready);
                out_queue_.EnQue(out_local);

                AscendC::LocalTensor<uint8_t> out_ready = out_queue_.DeQue<uint8_t>();
                if (to_tiled_) {
                    if (aligned32) {
                        AscendC::DataCopyExtParams burst_copy{1, cur_chunk * cur_bytes, 0, 0, 0};
                        AscendC::DataCopyPad(dst_gm_[tiled_off], out_ready, burst_copy);
                    } else {
                        AscendC::DataCopyExtParams row_copy{1, cur_bytes, 0, 0, 0};
                        for (uint32_t br = 0u; br < cur_chunk; ++br) {
                            const uint64_t dst_off =
                                tiled_off + static_cast<uint64_t>(br) * static_cast<uint64_t>(cur_bytes);
                            AscendC::DataCopyPad(dst_gm_[dst_off], out_ready[br * stride32], row_copy);
                        }
                    }
                } else {
                    AscendC::DataCopyExtParams row_copy{1, cur_bytes, 0, 0, 0};
                    for (uint32_t br = 0u; br < cur_chunk; ++br) {
                        const uint64_t dst_off =
                            static_cast<uint64_t>(r0 + br) * static_cast<uint64_t>(bytes_per_snp_) +
                            static_cast<uint64_t>(col_byte);
                        AscendC::DataCopyPad(dst_gm_[dst_off], out_ready[br * stride32], row_copy);
                    }
                }
                out_queue_.FreeTensor(out_ready);
            }
        }
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, kBufferNum> in_queue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, kBufferNum> out_queue_;
    AscendC::GlobalTensor<uint8_t> src_gm_;
    AscendC::GlobalTensor<uint8_t> dst_gm_;
    uint32_t block_idx_ = 0u;
    uint32_t block_num_ = 1u;
    uint32_t m_rows_ = 0u;
    uint32_t bytes_per_snp_ = 0u;
    uint32_t n_tiles_ = 0u;
    bool to_tiled_ = true;
};

// ABI 7 superblock N-tiled fused 2-bit forward projection:
//   T_cm[k, m_rows] = (Z_2bit_tiled * V_cm^T)^T
// Contiguous 8 KB (16-row) HBM burst reads + L2-shared V_tile across all cores + exact FP32.
class Bed2BitTiledFwdF32Kernel {
public:
    __aicore__ inline Bed2BitTiledFwdF32Kernel() {}

    __aicore__ inline void Init(
        GM_ADDR d_packed_tiled,
        GM_ADDR d_lut4,
        GM_ADDR d_v_cm,
        GM_ADDR d_t_cm,
        uint32_t m_rows,
        uint32_t n,
        uint32_t k,
        uint32_t bytes_per_snp,
        uint32_t super_m
    ) {
        block_idx_ = AscendC::GetBlockIdx();
        block_num_ = AscendC::GetBlockNum();
        m_rows_ = m_rows;
        n_ = n;
        k_ = k;
        bytes_per_snp_ = bytes_per_snp;
        super_m_ = (super_m > 0u) ? super_m : m_rows;
        n_tiles_ = (bytes_per_snp + kTiledTileBytes - 1u) / kTiledTileBytes;

        packed_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(d_packed_tiled));
        lut_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_lut4));
        v_cm_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_v_cm));
        t_cm_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_t_cm));

        // Total UB footprint: ~159 KB (well within 910B3's 192 KB UB).
        // Deferred cross-tile vector accumulation: acc_vec[kMaxKBlock, kTiledFwdBatch, 64] = 32 KB,
        // eliminating per-tile WholeReduceSum (vcadd) in favor of pure vector Add tree folds.
        pipe_.InitBuffer(in_queue_, kBufferNum, kTiledFwdBatch * kTiledTileBytes);
        pipe_.InitBuffer(lut_queue_, 1, kTiledFwdBatch * 4u * sizeof(float));
        pipe_.InitBuffer(v_queue_, 1, kMaxKBlock * kTiledTileElems * sizeof(float));
        pipe_.InitBuffer(t_out_queue_, 1, kMaxKBlock * kTiledFwdBatch * sizeof(float));
        pipe_.InitBuffer(acc_vec_buf_, kMaxKBlock * kTiledFwdBatch * kTiledFwdAccElems * sizeof(float));

        pipe_.InitBuffer(deinterleave_off_buf_, kTiledTileElems * sizeof(uint32_t));
        pipe_.InitBuffer(mask12_buf_, kTiledTileElems * sizeof(int16_t));

        pipe_.InitBuffer(in_f16_buf_, kTiledTileBytes * sizeof(half));
        pipe_.InitBuffer(in_i16_buf_, kTiledTileBytes * sizeof(int16_t));
        pipe_.InitBuffer(tmp_i16_a_buf_, kTiledTileElems * sizeof(int16_t));
        pipe_.InitBuffer(tmp_i16_b_buf_, kTiledTileElems * sizeof(int16_t));
        pipe_.InitBuffer(tmp_f32_buf_, kTiledTileElems * sizeof(float));
        pipe_.InitBuffer(tmp_i32_buf_, kTiledTileElems * sizeof(int32_t));
        pipe_.InitBuffer(z_f32_buf_, kTiledTileElems * sizeof(float));

        AscendC::LocalTensor<uint32_t> deinterleave_off = deinterleave_off_buf_.Get<uint32_t>();
        AscendC::LocalTensor<int16_t> mask12 = mask12_buf_.Get<int16_t>();
        for (uint32_t b = 0u; b < kTiledTileBytes; ++b) {
            const uint32_t base_byte = b * static_cast<uint32_t>(4u * sizeof(float));
            deinterleave_off.SetValue(b, base_byte);
            deinterleave_off.SetValue(kTiledTileBytes + b, base_byte + 4u);
            deinterleave_off.SetValue(kTiledTileBytes * 2u + b, base_byte + 8u);
            deinterleave_off.SetValue(kTiledTileBytes * 3u + b, base_byte + 12u);
        }
        last_off_bytes_pad_ = kTiledTileBytes;
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::Duplicate(mask12, static_cast<int16_t>(12), static_cast<int32_t>(kTiledTileElems));
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void EnqueueVTile(uint32_t col_byte, uint32_t k0, uint32_t cur_k) {
        const uint32_t col_start = col_byte * 4u;
        uint32_t cur_elems = n_ - col_start;
        if (cur_elems > kTiledTileElems) {
            cur_elems = kTiledTileElems;
        }
        AscendC::LocalTensor<float> v_in = v_queue_.AllocTensor<float>();
        AscendC::DataCopyExtParams v_copy{
            1,
            static_cast<uint32_t>(cur_elems * sizeof(float)),
            0, 0, 0
        };
        AscendC::DataCopyPadExtParams<float> v_pad{false, 0, 0, 0.0f};
        for (uint32_t c = 0u; c < cur_k; ++c) {
            const uint64_t v_off =
                static_cast<uint64_t>(k0 + c) * static_cast<uint64_t>(n_) +
                static_cast<uint64_t>(col_start);
            AscendC::DataCopyPad(v_in[c * kTiledTileElems], v_cm_gm_[v_off], v_copy, v_pad);
        }
        v_queue_.EnQue(v_in);
    }

    __aicore__ inline void EnqueueTiledChunk(
        uint64_t tile_gm_base,
        uint32_t row_in_super,
        uint32_t cur_chunk,
        uint32_t cur_bytes,
        uint32_t stride32,
        bool aligned32
    ) {
        AscendC::LocalTensor<uint8_t> in_local = in_queue_.AllocTensor<uint8_t>();
        AscendC::DataCopyPadExtParams<uint8_t> pad_params{false, 0, 0, 0};
        const uint64_t chunk_off =
            tile_gm_base + static_cast<uint64_t>(row_in_super) * static_cast<uint64_t>(cur_bytes);
        if (aligned32) {
            AscendC::DataCopyExtParams burst_copy{1, cur_chunk * cur_bytes, 0, 0, 0};
            AscendC::DataCopyPad(in_local, packed_gm_[chunk_off], burst_copy, pad_params);
        } else {
            AscendC::DataCopyExtParams row_copy{1, cur_bytes, 0, 0, 0};
            for (uint32_t br = 0u; br < cur_chunk; ++br) {
                const uint64_t src_off =
                    chunk_off + static_cast<uint64_t>(br) * static_cast<uint64_t>(cur_bytes);
                AscendC::DataCopyPad(in_local[br * stride32], packed_gm_[src_off], row_copy, pad_params);
            }
        }
        in_queue_.EnQue(in_local);
    }

    __aicore__ inline void Process() {
        AscendC::LocalTensor<uint32_t> deinterleave_off = deinterleave_off_buf_.Get<uint32_t>();
        AscendC::LocalTensor<int16_t> mask12 = mask12_buf_.Get<int16_t>();
        AscendC::LocalTensor<half> in_f16 = in_f16_buf_.Get<half>();
        AscendC::LocalTensor<int16_t> in_i16 = in_i16_buf_.Get<int16_t>();
        AscendC::LocalTensor<int16_t> tmp_i16_a = tmp_i16_a_buf_.Get<int16_t>();
        AscendC::LocalTensor<int16_t> tmp_i16_b = tmp_i16_b_buf_.Get<int16_t>();
        AscendC::LocalTensor<float> tmp_f32 = tmp_f32_buf_.Get<float>();
        AscendC::LocalTensor<int32_t> tmp_i32 = tmp_i32_buf_.Get<int32_t>();
        AscendC::LocalTensor<float> prod_b = tmp_i32_buf_.Get<float>();
        AscendC::LocalTensor<float> z_f32 = z_f32_buf_.Get<float>();
        AscendC::LocalTensor<float> acc_vec = acc_vec_buf_.Get<float>();

        for (uint32_t super_start = 0u; super_start < m_rows_; super_start += super_m_) {
            uint32_t cur_super_m = m_rows_ - super_start;
            if (cur_super_m > super_m_) {
                cur_super_m = super_m_;
            }
            const uint32_t rows_per_core = (cur_super_m + block_num_ - 1u) / block_num_;
            const uint32_t core_r_begin = block_idx_ * rows_per_core;
            if (core_r_begin >= cur_super_m) {
                continue;
            }
            uint32_t core_r_end = core_r_begin + rows_per_core;
            if (core_r_end > cur_super_m) {
                core_r_end = cur_super_m;
            }
            const uint64_t super_byte_base =
                static_cast<uint64_t>(super_start) * static_cast<uint64_t>(bytes_per_snp_);

            for (uint32_t batch_r = core_r_begin; batch_r < core_r_end; batch_r += kTiledFwdBatch) {
                uint32_t cur_batch = core_r_end - batch_r;
                if (cur_batch > kTiledFwdBatch) {
                    cur_batch = kTiledFwdBatch;
                }
                const uint32_t batch_abs_start = super_start + batch_r;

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

                for (uint32_t k0 = 0u; k0 < k_; k0 += kMaxKBlock) {
                    uint32_t cur_k = k_ - k0;
                    if (cur_k > kMaxKBlock) {
                        cur_k = kMaxKBlock;
                    }
                    AscendC::Duplicate(
                        acc_vec,
                        0.0f,
                        static_cast<int32_t>(cur_k * kTiledFwdBatch * kTiledFwdAccElems)
                    );
                    AscendC::PipeBarrier<PIPE_V>();

                    // Prime tile 0 packed chunk in double-buffered in_queue_.
                    if (n_tiles_ > 0u) {
                        uint32_t t0_bytes = bytes_per_snp_;
                        if (t0_bytes > kTiledTileBytes) {
                            t0_bytes = kTiledTileBytes;
                        }
                        const uint32_t t0_stride32 = (t0_bytes + 31u) & ~31u;
                        const bool t0_aligned32 = ((t0_bytes & 31u) == 0u);
                        EnqueueTiledChunk(super_byte_base, batch_r, cur_batch, t0_bytes, t0_stride32, t0_aligned32);
                    }

                    for (uint32_t t = 0u; t < n_tiles_; ++t) {
                        const uint32_t col_byte = t * kTiledTileBytes;
                        uint32_t cur_bytes = bytes_per_snp_ - col_byte;
                        if (cur_bytes > kTiledTileBytes) {
                            cur_bytes = kTiledTileBytes;
                        }
                        const uint32_t col_start = col_byte * 4u;
                        uint32_t cur_elems = n_ - col_start;
                        if (cur_elems > kTiledTileElems) {
                            cur_elems = kTiledTileElems;
                        }
                        const uint32_t stride32 = (cur_bytes + 31u) & ~31u;
                        const int32_t bytes_pad = static_cast<int32_t>(stride32);
                        const uint32_t elems4_pad_u = stride32 * 4u;
                        const int32_t elems4_pad = static_cast<int32_t>(elems4_pad_u);

                        EnqueueVTile(col_byte, k0, cur_k);
                        AscendC::LocalTensor<uint8_t> in_local = in_queue_.DeQue<uint8_t>();
                        if (t + 1u < n_tiles_) {
                            const uint32_t next_col_byte = (t + 1u) * kTiledTileBytes;
                            uint32_t next_bytes = bytes_per_snp_ - next_col_byte;
                            if (next_bytes > kTiledTileBytes) {
                                next_bytes = kTiledTileBytes;
                            }
                            const uint32_t next_stride32 = (next_bytes + 31u) & ~31u;
                            const bool next_aligned32 = ((next_bytes & 31u) == 0u);
                            const uint64_t next_tile_gm_base =
                                super_byte_base +
                                static_cast<uint64_t>(cur_super_m) * static_cast<uint64_t>(next_col_byte);
                            EnqueueTiledChunk(
                                next_tile_gm_base,
                                batch_r,
                                cur_batch,
                                next_bytes,
                                next_stride32,
                                next_aligned32
                            );
                        }

                        AscendC::LocalTensor<float> v_tiles = v_queue_.DeQue<float>();
                        const bool need_zero_tail = (cur_elems < elems4_pad_u);
                        const bool need_rebuild_off = (stride32 != last_off_bytes_pad_);
                        if (need_zero_tail || need_rebuild_off) {
                            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                            if (need_zero_tail) {
                                for (uint32_t c = 0u; c < cur_k; ++c) {
                                    const uint32_t base = c * kTiledTileElems;
                                    for (uint32_t e = cur_elems; e < elems4_pad_u; ++e) {
                                        v_tiles.SetValue(base + e, 0.0f);
                                    }
                                }
                            }
                            if (need_rebuild_off) {
                                for (uint32_t b = 0u; b < stride32; ++b) {
                                    const uint32_t base_byte = b * static_cast<uint32_t>(4u * sizeof(float));
                                    deinterleave_off.SetValue(b, base_byte);
                                    deinterleave_off.SetValue(stride32 + b, base_byte + 4u);
                                    deinterleave_off.SetValue(stride32 * 2u + b, base_byte + 8u);
                                    deinterleave_off.SetValue(stride32 * 3u + b, base_byte + 12u);
                                }
                                last_off_bytes_pad_ = stride32;
                            }
                            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                        }
                        // Deinterleave v_tiles once per (batch, tile) into 4-lane layout to match fast 4-lane decode.
                        for (uint32_t c = 0u; c < cur_k; ++c) {
                            AscendC::Gather(z_f32, v_tiles[c * kTiledTileElems], deinterleave_off, 0u, elems4_pad);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::DataCopy(v_tiles[c * kTiledTileElems], z_f32, elems4_pad);
                            AscendC::PipeBarrier<PIPE_V>();
                        }

                        for (uint32_t br = 0u; br < cur_batch; ++br) {
                            const uint32_t lut_byte_base = br * static_cast<uint32_t>(4u * sizeof(float));
                            // 4-lane deinterleaved 2-bit decode (no expand Gather, no Mul).
                            AscendC::Cast(in_f16, in_local[br * stride32], AscendC::RoundMode::CAST_NONE, bytes_pad);
                            AscendC::Cast(in_i16, in_f16, AscendC::RoundMode::CAST_RINT, bytes_pad);
                            AscendC::ShiftLeft(tmp_i16_a[0], in_i16, static_cast<int16_t>(2), bytes_pad);
                            AscendC::And(tmp_i16_a[stride32], in_i16, mask12, bytes_pad);
                            AscendC::ShiftRight(tmp_i16_a[stride32 * 2u], in_i16, static_cast<int16_t>(2), bytes_pad);
                            AscendC::ShiftRight(tmp_i16_a[stride32 * 3u], in_i16, static_cast<int16_t>(4), bytes_pad);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::And(tmp_i16_b, tmp_i16_a, mask12, elems4_pad);
                            AscendC::Cast(tmp_f32, tmp_i16_b, AscendC::RoundMode::CAST_NONE, elems4_pad);
                            AscendC::Cast(tmp_i32, tmp_f32, AscendC::RoundMode::CAST_RINT, elems4_pad);
                            AscendC::Gather(z_f32, lut_batch, tmp_i32.ReinterpretCast<uint32_t>(), lut_byte_base, elems4_pad);
                            AscendC::PipeBarrier<PIPE_V>();

                            // Paired Mul + pure-vector Add tree fold into 64-float acc_vec[c, br, :] (zero vcadd per tile).
                            uint32_t c = 0u;
                            for (; c + 1u < cur_k; c += 2u) {
                                const uint32_t acc0 = (c * kTiledFwdBatch + br) * kTiledFwdAccElems;
                                const uint32_t acc1 = ((c + 1u) * kTiledFwdBatch + br) * kTiledFwdAccElems;
                                AscendC::Mul(tmp_f32, z_f32, v_tiles[c * kTiledTileElems], elems4_pad);
                                AscendC::Mul(prod_b, z_f32, v_tiles[(c + 1u) * kTiledTileElems], elems4_pad);
                                AscendC::PipeBarrier<PIPE_V>();
                                if (elems4_pad_u == kTiledTileElems) {
                                    AscendC::Add(tmp_f32[0], tmp_f32[0], tmp_f32[1024], 1024);
                                    AscendC::Add(prod_b[0], prod_b[0], prod_b[1024], 1024);
                                    AscendC::PipeBarrier<PIPE_V>();
                                    AscendC::Add(tmp_f32[0], tmp_f32[0], tmp_f32[512], 512);
                                    AscendC::Add(prod_b[0], prod_b[0], prod_b[512], 512);
                                    AscendC::PipeBarrier<PIPE_V>();
                                    AscendC::Add(tmp_f32[0], tmp_f32[0], tmp_f32[256], 256);
                                    AscendC::Add(prod_b[0], prod_b[0], prod_b[256], 256);
                                    AscendC::PipeBarrier<PIPE_V>();
                                    AscendC::Add(tmp_f32[0], tmp_f32[0], tmp_f32[128], 128);
                                    AscendC::Add(prod_b[0], prod_b[0], prod_b[128], 128);
                                    AscendC::PipeBarrier<PIPE_V>();
                                    AscendC::Add(tmp_f32[0], tmp_f32[0], tmp_f32[64], 64);
                                    AscendC::Add(prod_b[0], prod_b[0], prod_b[64], 64);
                                    AscendC::PipeBarrier<PIPE_V>();
                                    AscendC::Add(acc_vec[acc0], acc_vec[acc0], tmp_f32[0], 64);
                                    AscendC::Add(acc_vec[acc1], acc_vec[acc1], prod_b[0], 64);
                                } else {
                                    for (uint32_t off = 0u; off < elems4_pad_u; off += kTiledFwdAccElems) {
                                        AscendC::Add(
                                            acc_vec[acc0],
                                            acc_vec[acc0],
                                            tmp_f32[off],
                                            static_cast<int32_t>(kTiledFwdAccElems)
                                        );
                                        AscendC::Add(
                                            acc_vec[acc1],
                                            acc_vec[acc1],
                                            prod_b[off],
                                            static_cast<int32_t>(kTiledFwdAccElems)
                                        );
                                        if (off + kTiledFwdAccElems < elems4_pad_u) {
                                            AscendC::PipeBarrier<PIPE_V>();
                                        }
                                    }
                                }
                                if (c + 2u < cur_k) {
                                    AscendC::PipeBarrier<PIPE_V>();
                                }
                            }
                            if (c < cur_k) {
                                const uint32_t acc0 = (c * kTiledFwdBatch + br) * kTiledFwdAccElems;
                                AscendC::Mul(tmp_f32, z_f32, v_tiles[c * kTiledTileElems], elems4_pad);
                                AscendC::PipeBarrier<PIPE_V>();
                                if (elems4_pad_u == kTiledTileElems) {
                                    AscendC::Add(tmp_f32[0], tmp_f32[0], tmp_f32[1024], 1024);
                                    AscendC::PipeBarrier<PIPE_V>();
                                    AscendC::Add(tmp_f32[0], tmp_f32[0], tmp_f32[512], 512);
                                    AscendC::PipeBarrier<PIPE_V>();
                                    AscendC::Add(tmp_f32[0], tmp_f32[0], tmp_f32[256], 256);
                                    AscendC::PipeBarrier<PIPE_V>();
                                    AscendC::Add(tmp_f32[0], tmp_f32[0], tmp_f32[128], 128);
                                    AscendC::PipeBarrier<PIPE_V>();
                                    AscendC::Add(tmp_f32[0], tmp_f32[0], tmp_f32[64], 64);
                                    AscendC::PipeBarrier<PIPE_V>();
                                    AscendC::Add(acc_vec[acc0], acc_vec[acc0], tmp_f32[0], 64);
                                } else {
                                    for (uint32_t off = 0u; off < elems4_pad_u; off += kTiledFwdAccElems) {
                                        AscendC::Add(
                                            acc_vec[acc0],
                                            acc_vec[acc0],
                                            tmp_f32[off],
                                            static_cast<int32_t>(kTiledFwdAccElems)
                                        );
                                        if (off + kTiledFwdAccElems < elems4_pad_u) {
                                            AscendC::PipeBarrier<PIPE_V>();
                                        }
                                    }
                                }
                            }
                        }

                        in_queue_.FreeTensor(in_local);
                        v_queue_.FreeTensor(v_tiles);
                    }

                    // Single deferred WholeReduceSum (64 -> 1) across all (cur_k * kTiledFwdBatch) accumulators.
                    AscendC::PipeBarrier<PIPE_V>();
                    {
                        AscendC::LocalTensor<float> t_out_local = t_out_queue_.AllocTensor<float>();
                        AscendC::WholeReduceSum<float>(
                            t_out_local,
                            acc_vec,
                            static_cast<int32_t>(kTiledFwdAccElems),
                            static_cast<int32_t>(cur_k * kTiledFwdBatch),
                            1, 1, 8
                        );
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
                            static_cast<uint64_t>(batch_abs_start);
                        AscendC::DataCopyPad(t_cm_gm_[t_off], t_out_ready[c * kTiledFwdBatch], t_copy);
                    }
                    t_out_queue_.FreeTensor(t_out_ready);
                }

                lut_queue_.FreeTensor(lut_batch);
            }
        }
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, kBufferNum> in_queue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> lut_queue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> v_queue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> t_out_queue_;

    AscendC::TBuf<AscendC::TPosition::VECCALC> acc_vec_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> deinterleave_off_buf_;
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
    AscendC::GlobalTensor<float> v_cm_gm_;
    AscendC::GlobalTensor<float> t_cm_gm_;

    uint32_t block_idx_ = 0u;
    uint32_t block_num_ = 1u;
    uint32_t m_rows_ = 0u;
    uint32_t n_ = 0u;
    uint32_t k_ = 0u;
    uint32_t bytes_per_snp_ = 0u;
    uint32_t super_m_ = 0u;
    uint32_t n_tiles_ = 0u;
    uint32_t last_off_bytes_pad_ = 0u;
};

// ABI 7 superblock N-tiled fused 2-bit adjoint projection:
//   Y_cm[k, n] = Z_2bit_tiled^T * T_cm
// Each core owns disjoint N-tiles in UB (zero atomics, Y written once) with contiguous 8 KB HBM bursts.
class Bed2BitTiledAdjF32Kernel {
public:
    __aicore__ inline Bed2BitTiledAdjF32Kernel() {}

    __aicore__ inline void Init(
        GM_ADDR d_packed_tiled,
        GM_ADDR d_lut4,
        GM_ADDR d_t_cm,
        GM_ADDR d_y_cm,
        uint32_t m_rows,
        uint32_t n,
        uint32_t k,
        uint32_t bytes_per_snp,
        uint32_t super_m
    ) {
        block_idx_ = AscendC::GetBlockIdx();
        block_num_ = AscendC::GetBlockNum();
        m_rows_ = m_rows;
        n_ = n;
        k_ = k;
        bytes_per_snp_ = bytes_per_snp;
        super_m_ = (super_m > 0u) ? super_m : m_rows;
        n_tiles_ = (bytes_per_snp + kTiledTileBytes - 1u) / kTiledTileBytes;

        packed_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(d_packed_tiled));
        lut_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_lut4));
        t_cm_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_t_cm));
        y_cm_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_y_cm));

        // Total UB footprint: ~129 KB (well within 910B3's 192 KB UB).
        pipe_.InitBuffer(in_queue_, kBufferNum, kTiledRowChunk * kTiledTileBytes);
        pipe_.InitBuffer(lut_queue_, 1, kTiledAdjRowBatch * 4u * sizeof(float));
        pipe_.InitBuffer(t_queue_, 1, kMaxKBlock * kTiledAdjRowBatch * sizeof(float));
        pipe_.InitBuffer(out_queue_, 1, kMaxKBlock * kTiledTileElems * sizeof(float));

        pipe_.InitBuffer(interleave_off_buf_, kTiledTileElems * sizeof(uint32_t));
        pipe_.InitBuffer(mask12_buf_, kTiledTileElems * sizeof(int16_t));

        pipe_.InitBuffer(in_f16_buf_, kTiledTileBytes * sizeof(half));
        pipe_.InitBuffer(in_i16_buf_, kTiledTileBytes * sizeof(int16_t));
        pipe_.InitBuffer(tmp_i16_a_buf_, kTiledTileElems * sizeof(int16_t));
        pipe_.InitBuffer(tmp_i16_b_buf_, kTiledTileElems * sizeof(int16_t));
        pipe_.InitBuffer(tmp_f32_buf_, kTiledTileElems * sizeof(float));
        pipe_.InitBuffer(tmp_i32_buf_, kTiledTileElems * sizeof(int32_t));
        pipe_.InitBuffer(z_f32_buf_, kTiledTileElems * sizeof(float));

        AscendC::LocalTensor<uint32_t> interleave_off = interleave_off_buf_.Get<uint32_t>();
        AscendC::LocalTensor<int16_t> mask12 = mask12_buf_.Get<int16_t>();
        for (uint32_t b = 0u; b < kTiledTileBytes; ++b) {
            const uint32_t base = b * 4u;
            interleave_off.SetValue(base + 0u, b * static_cast<uint32_t>(sizeof(float)));
            interleave_off.SetValue(base + 1u, (kTiledTileBytes + b) * static_cast<uint32_t>(sizeof(float)));
            interleave_off.SetValue(base + 2u, (kTiledTileBytes * 2u + b) * static_cast<uint32_t>(sizeof(float)));
            interleave_off.SetValue(base + 3u, (kTiledTileBytes * 3u + b) * static_cast<uint32_t>(sizeof(float)));
        }
        last_off_bytes_pad_ = kTiledTileBytes;
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::Duplicate(mask12, static_cast<int16_t>(12), static_cast<int32_t>(kTiledTileElems));
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void EnqueueTiledChunk(
        uint64_t tile_gm_base,
        uint32_t row_in_super,
        uint32_t cur_chunk,
        uint32_t cur_bytes,
        uint32_t stride32,
        bool aligned32
    ) {
        AscendC::LocalTensor<uint8_t> in_local = in_queue_.AllocTensor<uint8_t>();
        AscendC::DataCopyPadExtParams<uint8_t> pad_params{false, 0, 0, 0};
        const uint64_t chunk_off =
            tile_gm_base + static_cast<uint64_t>(row_in_super) * static_cast<uint64_t>(cur_bytes);
        if (aligned32) {
            AscendC::DataCopyExtParams burst_copy{1, cur_chunk * cur_bytes, 0, 0, 0};
            AscendC::DataCopyPad(in_local, packed_gm_[chunk_off], burst_copy, pad_params);
        } else {
            AscendC::DataCopyExtParams row_copy{1, cur_bytes, 0, 0, 0};
            for (uint32_t br = 0u; br < cur_chunk; ++br) {
                const uint64_t src_off =
                    chunk_off + static_cast<uint64_t>(br) * static_cast<uint64_t>(cur_bytes);
                AscendC::DataCopyPad(in_local[br * stride32], packed_gm_[src_off], row_copy, pad_params);
            }
        }
        in_queue_.EnQue(in_local);
    }

    __aicore__ inline void Process() {
        AscendC::LocalTensor<uint32_t> interleave_off = interleave_off_buf_.Get<uint32_t>();
        AscendC::LocalTensor<int16_t> mask12 = mask12_buf_.Get<int16_t>();
        AscendC::LocalTensor<half> in_f16 = in_f16_buf_.Get<half>();
        AscendC::LocalTensor<int16_t> in_i16 = in_i16_buf_.Get<int16_t>();
        AscendC::LocalTensor<int16_t> tmp_i16_a = tmp_i16_a_buf_.Get<int16_t>();
        AscendC::LocalTensor<int16_t> tmp_i16_b = tmp_i16_b_buf_.Get<int16_t>();
        AscendC::LocalTensor<float> tmp_f32 = tmp_f32_buf_.Get<float>();
        AscendC::LocalTensor<int32_t> tmp_i32 = tmp_i32_buf_.Get<int32_t>();
        AscendC::LocalTensor<float> z_f32 = z_f32_buf_.Get<float>();

        for (uint32_t t = block_idx_; t < n_tiles_; t += block_num_) {
            const uint32_t col_byte = t * kTiledTileBytes;
            uint32_t cur_bytes = bytes_per_snp_ - col_byte;
            if (cur_bytes > kTiledTileBytes) {
                cur_bytes = kTiledTileBytes;
            }
            const uint32_t col_start = col_byte * 4u;
            uint32_t cur_elems = n_ - col_start;
            if (cur_elems > kTiledTileElems) {
                cur_elems = kTiledTileElems;
            }
            const uint32_t stride32 = (cur_bytes + 31u) & ~31u;
            const bool aligned32 = ((cur_bytes & 31u) == 0u);
            const int32_t bytes_pad = static_cast<int32_t>(stride32);
            const int32_t elems4_pad = static_cast<int32_t>(stride32 * 4u);

            for (uint32_t k0 = 0u; k0 < k_; k0 += kMaxKBlock) {
                uint32_t cur_k = k_ - k0;
                if (cur_k > kMaxKBlock) {
                    cur_k = kMaxKBlock;
                }

                AscendC::LocalTensor<float> y_acc = out_queue_.AllocTensor<float>();
                AscendC::Duplicate(y_acc, 0.0f, static_cast<int32_t>(cur_k * kTiledTileElems));
                AscendC::PipeBarrier<PIPE_V>();

                for (uint32_t super_start = 0u; super_start < m_rows_; super_start += super_m_) {
                    uint32_t cur_super_m = m_rows_ - super_start;
                    if (cur_super_m > super_m_) {
                        cur_super_m = super_m_;
                    }
                    const uint64_t tile_gm_base =
                        static_cast<uint64_t>(super_start) * static_cast<uint64_t>(bytes_per_snp_) +
                        static_cast<uint64_t>(cur_super_m) * static_cast<uint64_t>(col_byte);

                    for (uint32_t batch_r = 0u; batch_r < cur_super_m; batch_r += kTiledAdjRowBatch) {
                        uint32_t cur_batch = cur_super_m - batch_r;
                        if (cur_batch > kTiledAdjRowBatch) {
                            cur_batch = kTiledAdjRowBatch;
                        }
                        const uint32_t batch_abs_start = super_start + batch_r;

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
                                    static_cast<uint64_t>(batch_abs_start);
                                AscendC::DataCopyPad(t_in[c * kTiledAdjRowBatch], t_cm_gm_[t_off], t_copy, t_pad);
                            }
                            t_queue_.EnQue(t_in);
                        }
                        AscendC::LocalTensor<float> t_batch = t_queue_.DeQue<float>();
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

                        uint32_t first_chunk = cur_batch;
                        if (first_chunk > kTiledRowChunk) {
                            first_chunk = kTiledRowChunk;
                        }
                        EnqueueTiledChunk(tile_gm_base, batch_r, first_chunk, cur_bytes, stride32, aligned32);

                        for (uint32_t r_off = 0u; r_off < cur_batch; r_off += kTiledRowChunk) {
                            uint32_t cur_chunk = cur_batch - r_off;
                            if (cur_chunk > kTiledRowChunk) {
                                cur_chunk = kTiledRowChunk;
                            }
                            if (r_off + kTiledRowChunk < cur_batch) {
                                uint32_t next_chunk = cur_batch - (r_off + kTiledRowChunk);
                                if (next_chunk > kTiledRowChunk) {
                                    next_chunk = kTiledRowChunk;
                                }
                                EnqueueTiledChunk(
                                    tile_gm_base,
                                    batch_r + r_off + kTiledRowChunk,
                                    next_chunk,
                                    cur_bytes,
                                    stride32,
                                    aligned32
                                );
                            }
                            AscendC::LocalTensor<uint8_t> in_local = in_queue_.DeQue<uint8_t>();

                            for (uint32_t br = 0u; br < cur_chunk; ++br) {
                                const uint32_t row_in_batch = r_off + br;
                                const uint32_t lut_byte_base =
                                    row_in_batch * static_cast<uint32_t>(4u * sizeof(float));
                                float tv_row[kMaxKBlock];
                                for (uint32_t c = 0u; c < cur_k; ++c) {
                                    tv_row[c] = t_batch.GetValue(c * kTiledAdjRowBatch + row_in_batch);
                                }
                                // 4-lane deinterleaved 2-bit decode (no expand Gather, no Mul).
                                AscendC::Cast(in_f16, in_local[br * stride32], AscendC::RoundMode::CAST_NONE, bytes_pad);
                                AscendC::Cast(in_i16, in_f16, AscendC::RoundMode::CAST_RINT, bytes_pad);
                                AscendC::ShiftLeft(tmp_i16_a[0], in_i16, static_cast<int16_t>(2), bytes_pad);
                                AscendC::And(tmp_i16_a[stride32], in_i16, mask12, bytes_pad);
                                AscendC::ShiftRight(tmp_i16_a[stride32 * 2u], in_i16, static_cast<int16_t>(2), bytes_pad);
                                AscendC::ShiftRight(tmp_i16_a[stride32 * 3u], in_i16, static_cast<int16_t>(4), bytes_pad);
                                AscendC::PipeBarrier<PIPE_V>();
                                AscendC::And(tmp_i16_b, tmp_i16_a, mask12, elems4_pad);
                                AscendC::Cast(tmp_f32, tmp_i16_b, AscendC::RoundMode::CAST_NONE, elems4_pad);
                                AscendC::Cast(tmp_i32, tmp_f32, AscendC::RoundMode::CAST_RINT, elems4_pad);
                                if (br > 0u) {
                                    AscendC::PipeBarrier<PIPE_V>();
                                }
                                AscendC::Gather(z_f32, lut_batch, tmp_i32.ReinterpretCast<uint32_t>(), lut_byte_base, elems4_pad);
                                AscendC::PipeBarrier<PIPE_V>();

                                for (uint32_t c = 0u; c < cur_k; ++c) {
                                    AscendC::Axpy(y_acc[c * kTiledTileElems], z_f32, tv_row[c], elems4_pad);
                                }
                            }
                            AscendC::PipeBarrier<PIPE_V>();

                            in_queue_.FreeTensor(in_local);
                        }

                        t_queue_.FreeTensor(t_batch);
                        lut_queue_.FreeTensor(lut_batch);
                    }
                }

                // Interleave 4-lane y_acc back to sample order once per (N-tile, k0) before HBM write.
                if (stride32 != last_off_bytes_pad_) {
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                    for (uint32_t b = 0u; b < stride32; ++b) {
                        const uint32_t base = b * 4u;
                        interleave_off.SetValue(base + 0u, b * static_cast<uint32_t>(sizeof(float)));
                        interleave_off.SetValue(base + 1u, (stride32 + b) * static_cast<uint32_t>(sizeof(float)));
                        interleave_off.SetValue(base + 2u, (stride32 * 2u + b) * static_cast<uint32_t>(sizeof(float)));
                        interleave_off.SetValue(base + 3u, (stride32 * 3u + b) * static_cast<uint32_t>(sizeof(float)));
                    }
                    last_off_bytes_pad_ = stride32;
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                }
                for (uint32_t c = 0u; c < cur_k; ++c) {
                    AscendC::Gather(z_f32, y_acc[c * kTiledTileElems], interleave_off, 0u, elems4_pad);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::DataCopy(y_acc[c * kTiledTileElems], z_f32, elems4_pad);
                    AscendC::PipeBarrier<PIPE_V>();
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
                    AscendC::DataCopyPad(y_cm_gm_[y_off], y_out[c * kTiledTileElems], y_copy);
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
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> out_queue_;

    AscendC::TBuf<AscendC::TPosition::VECCALC> interleave_off_buf_;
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
    AscendC::GlobalTensor<float> t_cm_gm_;
    AscendC::GlobalTensor<float> y_cm_gm_;

    uint32_t block_idx_ = 0u;
    uint32_t block_num_ = 1u;
    uint32_t m_rows_ = 0u;
    uint32_t n_ = 0u;
    uint32_t k_ = 0u;
    uint32_t bytes_per_snp_ = 0u;
    uint32_t super_m_ = 0u;
    uint32_t n_tiles_ = 0u;
    uint32_t last_off_bytes_pad_ = 0u;
};

} // namespace

extern "C" __global__ __aicore__ void jx_ascendc_repack_bed2bit_superblock_u8_kernel(
    GM_ADDR d_src,
    GM_ADDR d_dst,
    uint32_t m_rows,
    uint32_t bytes_per_snp,
    uint32_t to_tiled
) {
    Bed2BitRepackSuperblockU8Kernel op;
    op.Init(d_src, d_dst, m_rows, bytes_per_snp, to_tiled);
    op.Process();
}

extern "C" __global__ __aicore__ void jx_ascendc_bed2bit_tiled_fwd_f32_kernel(
    GM_ADDR d_packed_tiled,
    GM_ADDR d_lut4,
    GM_ADDR d_v_cm,
    GM_ADDR d_t_cm,
    uint32_t m_rows,
    uint32_t n,
    uint32_t k,
    uint32_t bytes_per_snp,
    uint32_t super_m
) {
    Bed2BitTiledFwdF32Kernel op;
    op.Init(d_packed_tiled, d_lut4, d_v_cm, d_t_cm, m_rows, n, k, bytes_per_snp, super_m);
    op.Process();
}

extern "C" __global__ __aicore__ void jx_ascendc_bed2bit_tiled_adj_f32_kernel(
    GM_ADDR d_packed_tiled,
    GM_ADDR d_lut4,
    GM_ADDR d_t_cm,
    GM_ADDR d_y_cm,
    uint32_t m_rows,
    uint32_t n,
    uint32_t k,
    uint32_t bytes_per_snp,
    uint32_t super_m
) {
    Bed2BitTiledAdjF32Kernel op;
    op.Init(d_packed_tiled, d_lut4, d_t_cm, d_y_cm, m_rows, n, k, bytes_per_snp, super_m);
    op.Process();
}

#ifndef __CCE_KT_TEST__
extern "C" int jx_ascendc_repack_bed2bit_superblock_u8(
    void* stream,
    const uint8_t* d_src,
    uint8_t* d_dst,
    uint32_t m_rows,
    uint32_t bytes_per_snp,
    uint32_t to_tiled,
    uint32_t block_dim
) {
    if (!d_src || !d_dst || m_rows == 0u || bytes_per_snp == 0u) {
        return -1;
    }
    const uint32_t n_tiles = (bytes_per_snp + kTiledTileBytes - 1u) / kTiledTileBytes;
    uint32_t launch_blocks = (block_dim > 0u) ? block_dim : 40u;
    if (launch_blocks > n_tiles) {
        launch_blocks = n_tiles;
    }
    if (launch_blocks == 0u) {
        launch_blocks = 1u;
    }
    jx_ascendc_repack_bed2bit_superblock_u8_kernel<<<launch_blocks, nullptr, stream>>>(
        const_cast<uint8_t*>(d_src),
        d_dst,
        m_rows,
        bytes_per_snp,
        to_tiled
    );
    return 0;
}

extern "C" int jx_ascendc_bed2bit_tiled_fwd_f32(
    void* stream,
    const uint8_t* d_packed_tiled,
    const float* d_lut4,
    const float* d_v_cm,
    float* d_t_cm,
    uint32_t m_rows,
    uint32_t n,
    uint32_t k,
    uint32_t bytes_per_snp,
    uint32_t super_m,
    uint32_t block_dim
) {
    if (!d_packed_tiled || !d_lut4 || !d_v_cm || !d_t_cm || m_rows == 0u || n == 0u || k == 0u) {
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
    if (launch_blocks == 0u) {
        launch_blocks = 1u;
    }
    jx_ascendc_bed2bit_tiled_fwd_f32_kernel<<<launch_blocks, nullptr, stream>>>(
        const_cast<uint8_t*>(d_packed_tiled),
        const_cast<float*>(d_lut4),
        const_cast<float*>(d_v_cm),
        d_t_cm,
        m_rows,
        n,
        k,
        bytes_per_snp,
        super_m
    );
    return 0;
}

extern "C" int jx_ascendc_bed2bit_tiled_adj_f32(
    void* stream,
    const uint8_t* d_packed_tiled,
    const float* d_lut4,
    const float* d_t_cm,
    float* d_y_cm,
    uint32_t m_rows,
    uint32_t n,
    uint32_t k,
    uint32_t bytes_per_snp,
    uint32_t super_m,
    uint32_t block_dim
) {
    if (!d_packed_tiled || !d_lut4 || !d_t_cm || !d_y_cm || m_rows == 0u || n == 0u || k == 0u) {
        return -1;
    }
    const uint32_t expected_bps = (n + 3u) / 4u;
    if (bytes_per_snp != expected_bps) {
        return -2;
    }
    const uint32_t n_tiles = (bytes_per_snp + kTiledTileBytes - 1u) / kTiledTileBytes;
    uint32_t launch_blocks = (block_dim > 0u) ? block_dim : 40u;
    if (launch_blocks > n_tiles) {
        launch_blocks = n_tiles;
    }
    if (launch_blocks == 0u) {
        launch_blocks = 1u;
    }
    jx_ascendc_bed2bit_tiled_adj_f32_kernel<<<launch_blocks, nullptr, stream>>>(
        const_cast<uint8_t*>(d_packed_tiled),
        const_cast<float*>(d_lut4),
        const_cast<float*>(d_t_cm),
        d_y_cm,
        m_rows,
        n,
        k,
        bytes_per_snp,
        super_m
    );
    return 0;
}

extern "C" uint32_t jx_ascendc_ops_abi_version() {
    // v7: add superblock N-tiled 2-bit HBM repack and fused tiled Fwd/Adj FP32 kernels.
    return 7u;
}
#endif // !__CCE_KT_TEST__

#endif // defined(__CCE__) || defined(__CCE_KT_TEST__)
