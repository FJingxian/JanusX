#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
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

uint32_t choose_k_tile(uint32_t k) {
    if (k <= 1u) return 1u;
    if (k <= 8u) return 8u;
    if (k <= 16u) return 16u;
    return 32u;
}

uint32_t choose_n_strips(uint32_t m_rows) {
    if (m_rows >= 8192u) return 64u;
    if (m_rows >= 2048u) return 32u;
    if (m_rows >= 512u) return 16u;
    if (m_rows >= 128u) return 8u;
    return 1u;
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
    if (buf != nil && cap_bytes >= alloc_bytes) {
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
    id<MTLComputePipelineState> pso_sumsq_sg8 = nil;
    id<MTLComputePipelineState> pso_sumsq_sg16 = nil;
    id<MTLComputePipelineState> pso_sumsq_sg32 = nil;
    std::string device_name;
    uint64_t max_working_set_bytes = 0;

    // Reusable shared-memory staging buffers (guarded by mutex).
    std::mutex staging_mu;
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
};

struct JxMetalRhsMatrix {
    id<MTLBuffer> buf = nil;
    uint32_t n = 0;
    uint32_t padded_n = 0;
    uint32_t k = 0;
    uint32_t k_tile = 1;
    uint32_t k_pad = 1;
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

    // Cap intermediate T = Z*V scratch buffer to ~128 MiB by slab-tiling over M when needed.
    constexpr size_t MAX_T_BYTES = 128u * 1024u * 1024u;
    size_t row_t_bytes = static_cast<size_t>(k_pad) * sizeof(float);
    uint32_t max_slab_rows = static_cast<uint32_t>(
        std::max<size_t>(32u, (MAX_T_BYTES / std::max<size_t>(row_t_bytes, 4u)) & ~static_cast<size_t>(31u))
    );
    uint32_t slab_rows_cap = std::min(m_rows, max_slab_rows);

    size_t v_bytes = static_cast<size_t>(padded_n) * static_cast<size_t>(k_pad) * sizeof(float);
    size_t t_bytes = static_cast<size_t>(slab_rows_cap) * static_cast<size_t>(k_pad) * sizeof(float);
    uint32_t max_strips = choose_n_strips(slab_rows_cap);
    size_t partials_bytes = (k_tile == 1u)
        ? static_cast<size_t>(max_strips) * static_cast<size_t>(bytes_per_snp) * 4u * sizeof(float)
        : static_cast<size_t>(max_strips) * static_cast<size_t>(padded_n) * static_cast<size_t>(k_pad) * sizeof(float);
    size_t y_bytes = v_bytes;

    if (!ensure_shared_buffer(ctx->device, ctx->buf_v, ctx->cap_v, v_bytes, err_buf, err_cap) ||
        !ensure_shared_buffer(ctx->device, ctx->buf_t, ctx->cap_t, t_bytes, err_buf, err_cap) ||
        !ensure_shared_buffer(ctx->device, ctx->buf_partials, ctx->cap_partials, partials_bytes, err_buf, err_cap) ||
        !ensure_shared_buffer(ctx->device, ctx->buf_y, ctx->cap_y, y_bytes, err_buf, err_cap)) {
        return -4;
    }

    // Upload V(n, k) into zero-padded [padded_n, k_pad] shared buffer.
    float* v_dst = static_cast<float*>([ctx->buf_v contents]);
    std::memset(v_dst, 0, v_bytes);
    if (k == k_pad) {
        std::memcpy(v_dst, v_rm, static_cast<size_t>(n) * static_cast<size_t>(k) * sizeof(float));
    } else {
        for (uint32_t row = 0; row < n; ++row) {
            std::memcpy(
                v_dst + static_cast<size_t>(row) * static_cast<size_t>(k_pad),
                v_rm + static_cast<size_t>(row) * static_cast<size_t>(k),
                static_cast<size_t>(k) * sizeof(float)
            );
        }
    }

    // Accumulate all slabs into a local staging vector first so `out_y_f64` is
    // only mutated atomically after every slab succeeds (prevents double-counting
    // on partial-slab failure followed by CPU fallback).
    const size_t out_elems = static_cast<size_t>(n) * static_cast<size_t>(k);
    std::vector<double> chunk_acc(out_elems, 0.0);

    for (uint32_t slab_start = 0u; slab_start < m_rows; slab_start += slab_rows_cap) {
        uint32_t cur_m = std::min(slab_rows_cap, m_rows - slab_start);
        uint32_t n_strips = choose_n_strips(cur_m);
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

        if (k_tile == 1u) {
            // Stage 1: t = Z @ v
            [enc setComputePipelineState:ctx->pso_gemv_k1];
            [enc setBuffer:buf_packed offset:packed_off atIndex:0];
            [enc setBuffer:buf_luts offset:luts_off atIndex:1];
            [enc setBuffer:ctx->buf_v offset:0 atIndex:2];
            [enc setBuffer:ctx->buf_t offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc setBuffer:buf_row_idx offset:ridx_off atIndex:5];
            constexpr NSUInteger simds_per_tg = 4;
            NSUInteger n_tgs = (cur_m + simds_per_tg - 1u) / simds_per_tg;
            [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32 * simds_per_tg, 1, 1)];

            // Stage 2: partials[strip, b] = Z_strip^T @ t_strip
            [enc setComputePipelineState:ctx->pso_zt_k1];
            [enc setBuffer:buf_packed offset:packed_off atIndex:0];
            [enc setBuffer:buf_luts offset:luts_off atIndex:1];
            [enc setBuffer:ctx->buf_t offset:0 atIndex:2];
            [enc setBuffer:ctx->buf_partials offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc setBuffer:buf_row_idx offset:ridx_off atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((bytes_per_snp + 63u) / 64u, n_strips, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            // Stage 3: y_out[b] = sum_strip partials[strip, b]
            [enc setComputePipelineState:ctx->pso_red_k1];
            [enc setBuffer:ctx->buf_partials offset:0 atIndex:0];
            [enc setBuffer:ctx->buf_y offset:0 atIndex:1];
            [enc setBytes:&params length:sizeof(params) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((bytes_per_snp + 63u) / 64u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            id<MTLComputePipelineState> pso_fwd =
                (k_tile == 8u) ? ctx->pso_fwd_sg8
                : (k_tile == 16u) ? ctx->pso_fwd_sg16
                : ctx->pso_fwd_sg32;
            id<MTLComputePipelineState> pso_zt =
                (k_tile == 8u) ? ctx->pso_zt_sg8
                : (k_tile == 16u) ? ctx->pso_zt_sg16
                : ctx->pso_zt_sg32;

            // Stage 1: T[cur_m, K_pad] = Z @ V
            [enc setComputePipelineState:pso_fwd];
            [enc setBuffer:buf_packed offset:packed_off atIndex:0];
            [enc setBuffer:buf_luts offset:luts_off atIndex:1];
            [enc setBuffer:ctx->buf_v offset:0 atIndex:2];
            [enc setBuffer:ctx->buf_t offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc setBuffer:buf_row_idx offset:ridx_off atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(k_pad / k_tile, (cur_m + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // Stage 2: partials[strip, padded_n, K_pad] = Z_strip^T @ T_strip
            [enc setComputePipelineState:pso_zt];
            [enc setBuffer:buf_packed offset:packed_off atIndex:0];
            [enc setBuffer:buf_luts offset:luts_off atIndex:1];
            [enc setBuffer:ctx->buf_t offset:0 atIndex:2];
            [enc setBuffer:ctx->buf_partials offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc setBuffer:buf_row_idx offset:ridx_off atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((bytes_per_snp + 7u) / 8u, n_strips, k_pad / k_tile)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // Stage 3: y_out[padded_n, K_pad] = sum_strip partials
            [enc setComputePipelineState:ctx->pso_red_rm];
            [enc setBuffer:ctx->buf_partials offset:0 atIndex:0];
            [enc setBuffer:ctx->buf_y offset:0 atIndex:1];
            [enc setBytes:&params length:sizeof(params) atIndex:2];
            NSUInteger tg_x = std::min<NSUInteger>(k_pad, 32u);
            NSUInteger tg_y = 8u;
            [enc dispatchThreadgroups:MTLSizeMake((k_pad + tg_x - 1u) / tg_x, (padded_n + tg_y - 1u) / tg_y, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, 1)];
        }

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

        const float* y_src = static_cast<const float*>([ctx->buf_y contents]);
        for (uint32_t row = 0; row < n; ++row) {
            const float* src_row = y_src + static_cast<size_t>(row) * static_cast<size_t>(k_pad);
            double* dst_row = chunk_acc.data() + static_cast<size_t>(row) * static_cast<size_t>(k);
            for (uint32_t col = 0; col < k; ++col) {
                dst_row[col] += static_cast<double>(src_row[col]);
            }
        }
    }

    if (accumulate_into_out == 0u) {
        std::memcpy(out_y_f64, chunk_acc.data(), out_elems * sizeof(double));
    } else {
        for (size_t i = 0; i < out_elems; ++i) {
            out_y_f64[i] += chunk_acc[i];
        }
    }

    return 0;
}

extern "C" {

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
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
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

        if (!ctx->pso_gemv_k1 || !ctx->pso_fwd_sg8 || !ctx->pso_fwd_sg16 || !ctx->pso_fwd_sg32 ||
            !ctx->pso_zt_k1 || !ctx->pso_red_k1 || !ctx->pso_zt_sg8 || !ctx->pso_zt_sg16 ||
            !ctx->pso_zt_sg32 || !ctx->pso_red_rm || !ctx->pso_sumsq_sg8 ||
            !ctx->pso_sumsq_sg16 || !ctx->pso_sumsq_sg32) {
            delete ctx;
            return nullptr;
        }
        return ctx;
    }
}

void jx_metal_bed2bit_destroy(JxMetalBed2BitCtx* ctx) {
    if (!ctx) return;
    @autoreleasepool {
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
    return ctx ? ctx->max_working_set_bytes : 0;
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
        id<MTLBuffer> buf = [ctx->device newBufferWithLength:std::max<size_t>(total_bytes, 64u)
                                                     options:MTLResourceStorageModeShared];
        if (buf == nil) {
            write_err(err_buf, err_cap, "Metal failed to allocate RHS matrix buffer");
            return nullptr;
        }

        float* dst = static_cast<float*>([buf contents]);
        std::memset(dst, 0, total_bytes);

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

        auto* mat = new JxMetalRhsMatrix();
        mat->buf = buf;
        mat->n = n;
        mat->padded_n = padded_n;
        mat->k = k;
        mat->k_tile = k_tile;
        mat->k_pad = k_pad;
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
        size_t out_bytes = static_cast<size_t>(m_rows) * static_cast<size_t>(rhs->k) * sizeof(float);

        if (!ensure_shared_buffer(ctx->device, ctx->buf_packed, ctx->cap_packed, packed_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_luts, ctx->cap_luts, luts_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_row_idx, ctx->cap_row_idx, row_idx_bytes, err_buf, err_cap) ||
            !ensure_shared_buffer(ctx->device, ctx->buf_out, ctx->cap_out, out_bytes, err_buf, err_cap)) {
            return -4;
        }

        std::memcpy([ctx->buf_packed contents], packed, packed_bytes);
        std::memcpy([ctx->buf_luts contents], lut4, luts_bytes);
        if (row_indices) {
            std::memcpy([ctx->buf_row_idx contents], row_indices, static_cast<size_t>(m_rows) * sizeof(uint32_t));
        }

        BedGemmParams params{};
        params.M = m_rows;
        params.N = n;
        params.bytes_per_snp = bytes_per_snp;
        params.padded_n = rhs->padded_n;
        params.K = rhs->k;
        params.K_pad = rhs->k_pad;
        params.K_out_stride = rhs->k;
        params.use_row_indices = row_indices ? 1u : 0u;
        params.n_strips = 1u;
        params.strip_rows = m_rows;

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            write_err(err_buf, err_cap, "Metal failed to create command buffer");
            return -5;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            write_err(err_buf, err_cap, "Metal failed to create compute encoder");
            return -6;
        }

        if (rhs->k_tile == 1u) {
            [enc setComputePipelineState:ctx->pso_gemv_k1];
            [enc setBuffer:ctx->buf_packed offset:0 atIndex:0];
            [enc setBuffer:ctx->buf_luts offset:0 atIndex:1];
            [enc setBuffer:rhs->buf offset:0 atIndex:2];
            [enc setBuffer:ctx->buf_out offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc setBuffer:ctx->buf_row_idx offset:0 atIndex:5];
            constexpr NSUInteger simds_per_tg = 4;
            NSUInteger n_tgs = (m_rows + simds_per_tg - 1u) / simds_per_tg;
            [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32 * simds_per_tg, 1, 1)];
        } else {
            id<MTLComputePipelineState> pso =
                (rhs->k_tile == 8u) ? ctx->pso_fwd_sg8
                : (rhs->k_tile == 16u) ? ctx->pso_fwd_sg16
                : ctx->pso_fwd_sg32;
            [enc setComputePipelineState:pso];
            [enc setBuffer:ctx->buf_packed offset:0 atIndex:0];
            [enc setBuffer:ctx->buf_luts offset:0 atIndex:1];
            [enc setBuffer:rhs->buf offset:0 atIndex:2];
            [enc setBuffer:ctx->buf_out offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc setBuffer:ctx->buf_row_idx offset:0 atIndex:5];
            MTLSize grid = MTLSizeMake(rhs->k_pad / rhs->k_tile, (m_rows + 31u) / 32u, 1);
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if ([cb status] != MTLCommandBufferStatusCompleted) {
            NSError* err = [cb error];
            std::string msg = "Metal command buffer failed";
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

        const size_t out_bytes = need_elems * sizeof(float);
        if (!ensure_shared_buffer(ctx->device, ctx->buf_out, ctx->cap_out, out_bytes, err_buf, err_cap)) {
            return -4;
        }

        const NSUInteger packed_off = (mat->use_row_indices == 0u)
            ? static_cast<NSUInteger>(static_cast<uint64_t>(row_start) * static_cast<uint64_t>(mat->bytes_per_snp))
            : 0u;
        const NSUInteger luts_off =
            static_cast<NSUInteger>(static_cast<uint64_t>(row_start) * 4u * sizeof(float));
        const NSUInteger ridx_off = (mat->use_row_indices != 0u)
            ? static_cast<NSUInteger>(static_cast<uint64_t>(row_start) * sizeof(uint32_t))
            : 0u;

        BedGemmParams params{};
        params.M = row_count;
        params.N = mat->n;
        params.bytes_per_snp = mat->bytes_per_snp;
        params.padded_n = rhs->padded_n;
        params.K = rhs->k;
        params.K_pad = rhs->k_pad;
        params.K_out_stride = rhs->k;
        params.use_row_indices = mat->use_row_indices;
        params.n_strips = 1u;
        params.strip_rows = row_count;

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            write_err(err_buf, err_cap, "Metal failed to create command buffer for gemm_fwd_resident_slice");
            return -5;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            write_err(err_buf, err_cap, "Metal failed to create compute encoder for gemm_fwd_resident_slice");
            return -6;
        }

        if (rhs->k_tile == 1u) {
            [enc setComputePipelineState:ctx->pso_gemv_k1];
            [enc setBuffer:mat->buf_packed offset:packed_off atIndex:0];
            [enc setBuffer:mat->buf_luts offset:luts_off atIndex:1];
            [enc setBuffer:rhs->buf offset:0 atIndex:2];
            [enc setBuffer:ctx->buf_out offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc setBuffer:mat->buf_row_idx offset:ridx_off atIndex:5];
            constexpr NSUInteger simds_per_tg = 4;
            NSUInteger n_tgs = (row_count + simds_per_tg - 1u) / simds_per_tg;
            [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32 * simds_per_tg, 1, 1)];
        } else {
            id<MTLComputePipelineState> pso =
                (rhs->k_tile == 8u) ? ctx->pso_fwd_sg8
                : (rhs->k_tile == 16u) ? ctx->pso_fwd_sg16
                : ctx->pso_fwd_sg32;
            [enc setComputePipelineState:pso];
            [enc setBuffer:mat->buf_packed offset:packed_off atIndex:0];
            [enc setBuffer:mat->buf_luts offset:luts_off atIndex:1];
            [enc setBuffer:rhs->buf offset:0 atIndex:2];
            [enc setBuffer:ctx->buf_out offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc setBuffer:mat->buf_row_idx offset:ridx_off atIndex:5];
            MTLSize grid = MTLSizeMake(rhs->k_pad / rhs->k_tile, (row_count + 31u) / 32u, 1);
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if ([cb status] != MTLCommandBufferStatusCompleted) {
            NSError* err = [cb error];
            std::string msg = "Metal gemm_fwd_resident_slice command buffer failed";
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

        uint32_t n_k_tiles = rhs_u_sqrtw->k_pad / rhs_u_sqrtw->k_tile;
        size_t luts_bytes = static_cast<size_t>(m_rows) * 4u * sizeof(float);
        size_t row_idx_bytes = row_indices ? static_cast<size_t>(m_rows) * sizeof(uint32_t) : 64u;
        size_t d_partials_bytes =
            static_cast<size_t>(m_rows) * static_cast<size_t>(n_k_tiles) * sizeof(float);
        size_t proj_out_bytes =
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
        p_sumsq.use_row_indices = row_indices ? 1u : 0u;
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
        BedGemmParams p_proj{};
        p_proj.M = m_rows;
        p_proj.N = n;
        p_proj.bytes_per_snp = bytes_per_snp;
        p_proj.padded_n = rhs_proj->padded_n;
        p_proj.K = rhs_proj->k;
        p_proj.K_pad = rhs_proj->k_pad;
        p_proj.K_out_stride = rhs_proj->k;
        p_proj.use_row_indices = row_indices ? 1u : 0u;
        p_proj.n_strips = 1u;
        p_proj.strip_rows = m_rows;

        if (rhs_proj->k_tile == 1u) {
            [enc setComputePipelineState:ctx->pso_gemv_k1];
            [enc setBuffer:ctx->buf_packed offset:0 atIndex:0];
            [enc setBuffer:ctx->buf_luts offset:0 atIndex:1];
            [enc setBuffer:rhs_proj->buf offset:0 atIndex:2];
            [enc setBuffer:ctx->buf_t offset:0 atIndex:3];
            [enc setBytes:&p_proj length:sizeof(p_proj) atIndex:4];
            [enc setBuffer:ctx->buf_row_idx offset:0 atIndex:5];
            constexpr NSUInteger simds_per_tg = 4;
            NSUInteger n_tgs = (m_rows + simds_per_tg - 1u) / simds_per_tg;
            [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32 * simds_per_tg, 1, 1)];
        } else {
            id<MTLComputePipelineState> pso_proj =
                (rhs_proj->k_tile == 8u) ? ctx->pso_fwd_sg8
                : (rhs_proj->k_tile == 16u) ? ctx->pso_fwd_sg16
                : ctx->pso_fwd_sg32;
            [enc setComputePipelineState:pso_proj];
            [enc setBuffer:ctx->buf_packed offset:0 atIndex:0];
            [enc setBuffer:ctx->buf_luts offset:0 atIndex:1];
            [enc setBuffer:rhs_proj->buf offset:0 atIndex:2];
            [enc setBuffer:ctx->buf_t offset:0 atIndex:3];
            [enc setBytes:&p_proj length:sizeof(p_proj) atIndex:4];
            [enc setBuffer:ctx->buf_row_idx offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(rhs_proj->k_pad / rhs_proj->k_tile, (m_rows + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        [enc endEncoding];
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

        // Exact f64 reduction of the tiny n_k_tiles partial sums directly from shared memory.
        const float* p_src = static_cast<const float*>([ctx->buf_out contents]);
        for (uint32_t r = 0u; r < m_rows; ++r) {
            const float* row = p_src + static_cast<size_t>(r) * static_cast<size_t>(n_k_tiles);
            double acc = 0.0;
            for (uint32_t t = 0u; t < n_k_tiles; ++t) {
                acc += static_cast<double>(row[t]);
            }
            out_d_f64[r] = acc;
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
    id<MTLCommandBuffer> cb = nil;
    uint32_t m_rows = 0;
    uint32_t n_k_tiles = 0;
    uint32_t proj_k = 0;
};

struct JxMetalFvlmmAsync {
    JxMetalFvlmmAsyncSlot slots[2];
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

        uint32_t n_k_tiles = rhs_u_sqrtw->k_pad / rhs_u_sqrtw->k_tile;
        size_t luts_bytes = static_cast<size_t>(m_rows) * 4u * sizeof(float);
        size_t row_idx_bytes = row_indices ? static_cast<size_t>(m_rows) * sizeof(uint32_t) : 64u;
        size_t d_partials_bytes =
            static_cast<size_t>(m_rows) * static_cast<size_t>(n_k_tiles) * sizeof(float);
        size_t proj_out_bytes =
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
        p_sumsq.use_row_indices = row_indices ? 1u : 0u;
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
        BedGemmParams p_proj{};
        p_proj.M = m_rows;
        p_proj.N = n;
        p_proj.bytes_per_snp = bytes_per_snp;
        p_proj.padded_n = rhs_proj->padded_n;
        p_proj.K = rhs_proj->k;
        p_proj.K_pad = rhs_proj->k_pad;
        p_proj.K_out_stride = rhs_proj->k;
        p_proj.use_row_indices = row_indices ? 1u : 0u;
        p_proj.n_strips = 1u;
        p_proj.strip_rows = m_rows;

        if (rhs_proj->k_tile == 1u) {
            [enc setComputePipelineState:ctx->pso_gemv_k1];
            [enc setBuffer:slot.buf_packed offset:0 atIndex:0];
            [enc setBuffer:slot.buf_luts offset:0 atIndex:1];
            [enc setBuffer:rhs_proj->buf offset:0 atIndex:2];
            [enc setBuffer:slot.buf_proj_out offset:0 atIndex:3];
            [enc setBytes:&p_proj length:sizeof(p_proj) atIndex:4];
            [enc setBuffer:slot.buf_row_idx offset:0 atIndex:5];
            constexpr NSUInteger simds_per_tg = 4;
            NSUInteger n_tgs = (m_rows + simds_per_tg - 1u) / simds_per_tg;
            [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32 * simds_per_tg, 1, 1)];
        } else {
            id<MTLComputePipelineState> pso_proj =
                (rhs_proj->k_tile == 8u) ? ctx->pso_fwd_sg8
                : (rhs_proj->k_tile == 16u) ? ctx->pso_fwd_sg16
                : ctx->pso_fwd_sg32;
            [enc setComputePipelineState:pso_proj];
            [enc setBuffer:slot.buf_packed offset:0 atIndex:0];
            [enc setBuffer:slot.buf_luts offset:0 atIndex:1];
            [enc setBuffer:rhs_proj->buf offset:0 atIndex:2];
            [enc setBuffer:slot.buf_proj_out offset:0 atIndex:3];
            [enc setBytes:&p_proj length:sizeof(p_proj) atIndex:4];
            [enc setBuffer:slot.buf_row_idx offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(rhs_proj->k_pad / rhs_proj->k_tile, (m_rows + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];

        slot.cb = cb;
        slot.m_rows = m_rows;
        slot.n_k_tiles = n_k_tiles;
        slot.proj_k = rhs_proj->k;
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
        for (uint32_t r = 0u; r < m_rows; ++r) {
            const float* row = p_src + static_cast<size_t>(r) * static_cast<size_t>(n_k_tiles);
            double acc = 0.0;
            for (uint32_t t = 0u; t < n_k_tiles; ++t) {
                acc += static_cast<double>(row[t]);
            }
            out_d_f64[r] = acc;
        }
        std::memcpy(out_proj_f32, [slot.buf_proj_out contents], need_proj * sizeof(float));
        return 0;
    }
}

} // extern "C"
