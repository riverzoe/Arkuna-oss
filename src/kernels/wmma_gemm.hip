#include "arkuna/kernels/wmma_gemm.hpp"
#include "arkuna/kernels/device.cuh"

#include <cmath>
#include <cstring>

namespace arkuna {
namespace kernels {
namespace wmma {

namespace {

constexpr int WARP_SIZE = detail::WARP_SIZE; // 32
constexpr int WARPS_PER_BLOCK = 4;

// ============================================================================
// Device helper: Weight-amortized Q8_0 x BlockQ8 dot across B_TILE <= 8 tokens!
// Loads each weight block ONCE from VRAM and multiplies against all B_TILE tokens.
// ============================================================================
template <int B_TILE>
__device__ __forceinline__ void dot_q8_0_q8_warp_tile(
    const uint8_t* __restrict__ row_ptr,
    const BlockQ8* __restrict__ x_base,
    int32_t x_stride_blocks,
    int32_t n_blocks,
    int32_t b_count,
    int lane_id,
    float (&accs)[B_TILE])
{
#pragma unroll
    for (int b = 0; b < B_TILE; ++b) accs[b] = 0.0f;

    for (int ib = lane_id; ib < n_blocks; ib += WARP_SIZE) {
        const uint8_t* blk_ptr = row_ptr + static_cast<size_t>(ib) * sizeof(BlockQ8_0);
        uint16_t d_bits;
        std::memcpy(&d_bits, blk_ptr, 2);
        __half d_h;
        std::memcpy(&d_h, &d_bits, 2);
        const float dw = __half2float(d_h);

        int w_i32[8];
        std::memcpy(w_i32, blk_ptr + 2, 32);

#pragma unroll
        for (int b = 0; b < B_TILE; ++b) {
            if (b < b_count) {
                const BlockQ8& xb = x_base[static_cast<size_t>(b) * x_stride_blocks + ib];
                const int* x_i32 = reinterpret_cast<const int*>(xb.qs);
                int sumi = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sumi = detail::dp4a_i8(w_i32[j], x_i32[j], sumi);
                }
                accs[b] = fmaf(dw * xb.d, static_cast<float>(sumi), accs[b]);
            }
        }
    }

#pragma unroll
    for (int b = 0; b < B_TILE; ++b) {
        if (b < b_count) accs[b] = detail::warp_reduce_sum(accs[b]);
    }
}

__device__ __forceinline__ float dot_rocmfp4_q8_warp_single(
    const uint8_t* __restrict__ row_ptr,
    const BlockQ8* __restrict__ x_blocks,
    uint4* s_w_warp,
    int32_t n_blocks,
    int lane_id)
{
    constexpr int CHUNK_BLOCKS = 32;
    constexpr int CHUNK_U4 = (CHUNK_BLOCKS * sizeof(BlockRoCmFP4Fast)) / 16; // 34

    float acc = 0.0f;
    int ib_base = 0;

    for (; ib_base + CHUNK_BLOCKS <= n_blocks; ib_base += CHUNK_BLOCKS) {
        const uint4* w_u4 = reinterpret_cast<const uint4*>(
            row_ptr + static_cast<size_t>(ib_base) * sizeof(BlockRoCmFP4Fast));
        s_w_warp[lane_id] = w_u4[lane_id];
        if (lane_id < (CHUNK_U4 - WARP_SIZE)) {
            s_w_warp[WARP_SIZE + lane_id] = w_u4[WARP_SIZE + lane_id];
        }
        __asm__ __volatile__("" ::: "memory");

        const uint8_t* blk_ptr =
            reinterpret_cast<const uint8_t*>(s_w_warp) +
            static_cast<size_t>(lane_id) * sizeof(BlockRoCmFP4Fast);

        uint32_t q0, q1, q2, q3;
        std::memcpy(&q0, blk_ptr + 0,  4);
        std::memcpy(&q1, blk_ptr + 4,  4);
        std::memcpy(&q2, blk_ptr + 8,  4);
        std::memcpy(&q3, blk_ptr + 12, 4);
        const float dw = detail::ue4m3_half_finite_to_f32(blk_ptr[16]);

        const int2 v0 = detail::decode_rocmfp4_8_nibbles(q0);
        const int2 v1 = detail::decode_rocmfp4_8_nibbles(q1);
        const int2 v2 = detail::decode_rocmfp4_8_nibbles(q2);
        const int2 v3 = detail::decode_rocmfp4_8_nibbles(q3);

        const BlockQ8& xb = x_blocks[ib_base + lane_id];
        const int* x_i32 = reinterpret_cast<const int*>(xb.qs);

        int sumi = 0;
        sumi = detail::dp4a_i8(v0.x, x_i32[0], sumi);
        sumi = detail::dp4a_i8(v1.x, x_i32[1], sumi);
        sumi = detail::dp4a_i8(v2.x, x_i32[2], sumi);
        sumi = detail::dp4a_i8(v3.x, x_i32[3], sumi);
        sumi = detail::dp4a_i8(v0.y, x_i32[4], sumi);
        sumi = detail::dp4a_i8(v1.y, x_i32[5], sumi);
        sumi = detail::dp4a_i8(v2.y, x_i32[6], sumi);
        sumi = detail::dp4a_i8(v3.y, x_i32[7], sumi);
        acc = fmaf(dw * xb.d, static_cast<float>(sumi), acc);
    }

    const int rem = n_blocks - ib_base;
    if (rem > 0 && lane_id < rem) {
        const uint8_t* blk_ptr =
            row_ptr + static_cast<size_t>(ib_base + lane_id) * sizeof(BlockRoCmFP4Fast);
        uint32_t q0, q1, q2, q3;
        std::memcpy(&q0, blk_ptr + 0,  4);
        std::memcpy(&q1, blk_ptr + 4,  4);
        std::memcpy(&q2, blk_ptr + 8,  4);
        std::memcpy(&q3, blk_ptr + 12, 4);
        const float dw = detail::ue4m3_half_finite_to_f32(blk_ptr[16]);

        const int2 v0 = detail::decode_rocmfp4_8_nibbles(q0);
        const int2 v1 = detail::decode_rocmfp4_8_nibbles(q1);
        const int2 v2 = detail::decode_rocmfp4_8_nibbles(q2);
        const int2 v3 = detail::decode_rocmfp4_8_nibbles(q3);

        const BlockQ8& xb = x_blocks[ib_base + lane_id];
        const int* x_i32 = reinterpret_cast<const int*>(xb.qs);

        int sumi = 0;
        sumi = detail::dp4a_i8(v0.x, x_i32[0], sumi);
        sumi = detail::dp4a_i8(v1.x, x_i32[1], sumi);
        sumi = detail::dp4a_i8(v2.x, x_i32[2], sumi);
        sumi = detail::dp4a_i8(v3.x, x_i32[3], sumi);
        sumi = detail::dp4a_i8(v0.y, x_i32[4], sumi);
        sumi = detail::dp4a_i8(v1.y, x_i32[5], sumi);
        sumi = detail::dp4a_i8(v2.y, x_i32[6], sumi);
        sumi = detail::dp4a_i8(v3.y, x_i32[7], sumi);
        acc = fmaf(dw * xb.d, static_cast<float>(sumi), acc);
    }

    return detail::warp_reduce_sum(acc);
}

__device__ __forceinline__ float dot_q8_0_q8_warp_single(
    const uint8_t* __restrict__ row_ptr,
    const BlockQ8* __restrict__ x_blocks,
    int32_t n_blocks,
    int lane_id)
{
    float acc = 0.0f;
    for (int ib = lane_id; ib < n_blocks; ib += WARP_SIZE) {
        const uint8_t* blk_ptr = row_ptr + static_cast<size_t>(ib) * sizeof(BlockQ8_0);
        uint16_t d_bits;
        std::memcpy(&d_bits, blk_ptr, 2);
        __half d_h;
        std::memcpy(&d_h, &d_bits, 2);
        const float dw = __half2float(d_h);

        int w_i32[8];
        std::memcpy(w_i32, blk_ptr + 2, 32);
        const BlockQ8& xb = x_blocks[ib];
        const int* x_i32 = reinterpret_cast<const int*>(xb.qs);
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = detail::dp4a_i8(w_i32[j], x_i32[j], sumi);
        acc = fmaf(dw * xb.d, static_cast<float>(sumi), acc);
    }
    return detail::warp_reduce_sum(acc);
}

__device__ __forceinline__ float softcapped_swiglu_b(
    float g, float u, float inv_g, float cap_g, float inv_u, float cap_u)
{
    return (tanhf(g * inv_g) * cap_g) * (1.0f / (1.0f + expf(-g))) * (tanhf(u * inv_u) * cap_u);
}

// ============================================================================
// 1. Batched Embedding Lookup
// ============================================================================
__global__ void embed_q8_0_batch_kernel(
    const uint8_t* __restrict__ table,
    const int32_t* __restrict__ token_ids,
    int32_t dim,
    float* __restrict__ out)
{
    const int b = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    const int32_t tok = token_ids[b];
    const int32_t n_blocks = dim / 32;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * sizeof(BlockQ8_0);
    const uint8_t* blk = table + static_cast<size_t>(tok) * row_bytes + static_cast<size_t>(i >> 5) * sizeof(BlockQ8_0);
    uint16_t d_bits;
    std::memcpy(&d_bits, blk, 2);
    __half d_h;
    std::memcpy(&d_h, &d_bits, 2);
    out[static_cast<size_t>(b) * dim + i] = __half2float(d_h) * static_cast<float>(static_cast<int8_t>(blk[2 + (i & 31)]));
}

__global__ void embed_bf16_batch_kernel(
    const uint16_t* __restrict__ table,
    const int32_t* __restrict__ token_ids,
    int32_t dim,
    float* __restrict__ out)
{
    const int b = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    out[static_cast<size_t>(b) * dim + i] =
        detail::bf16_to_f32(table[static_cast<size_t>(token_ids[b]) * dim + i]);
}

// ============================================================================
// 2. Weight-Amortized Batched Q8_0 GEMM (B_TILE = 8)
// ============================================================================
__global__ void gemm_q8_0_q8_batch_kernel(
    const uint8_t* __restrict__ w_base,
    const BlockQ8* __restrict__ x_blocks,
    float* __restrict__ y,
    int32_t M,
    int32_t n_blocks,
    int32_t B)
{
    constexpr int B_TILE = 8;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int b0 = blockIdx.y * B_TILE;
    if (row >= M || b0 >= B) return;

    const int b_count = min(B_TILE, B - b0);
    const size_t row_bytes = static_cast<size_t>(n_blocks) * sizeof(BlockQ8_0);
    const uint8_t* row_ptr = w_base + static_cast<size_t>(row) * row_bytes;

    float accs[B_TILE];
    dot_q8_0_q8_warp_tile<B_TILE>(
        row_ptr, x_blocks + static_cast<size_t>(b0) * n_blocks,
        n_blocks, n_blocks, b_count, lane_id, accs);

    if (lane_id == 0) {
#pragma unroll
        for (int b = 0; b < B_TILE; ++b) {
            if (b < b_count) y[static_cast<size_t>(b0 + b) * M + row] = accs[b];
        }
    }
}

__global__ void gemm_q8_0_q8_quad_batch_kernel(
    const uint8_t* __restrict__ w0, float* __restrict__ y0, int32_t M0,
    const uint8_t* __restrict__ w1, float* __restrict__ y1, int32_t M1,
    const uint8_t* __restrict__ w2, float* __restrict__ y2, int32_t M2,
    const uint8_t* __restrict__ w3, float* __restrict__ y3, int32_t M3,
    const BlockQ8* __restrict__ x_blocks,
    int32_t n_blocks,
    int32_t B)
{
    constexpr int B_TILE = 8;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int gid = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int b0 = blockIdx.y * B_TILE;
    if (b0 >= B) return;

    const int b_count = min(B_TILE, B - b0);
    const size_t row_bytes = static_cast<size_t>(n_blocks) * sizeof(BlockQ8_0);

    const uint8_t* row_ptr = nullptr;
    float* y_base = nullptr;
    int32_t y_stride = 0;
    int32_t local_r = 0;

    if (gid < M0) {
        row_ptr = w0 + static_cast<size_t>(gid) * row_bytes;
        y_base = y0; y_stride = M0; local_r = gid;
    } else if (gid < M0 + M1) {
        local_r = gid - M0;
        row_ptr = w1 + static_cast<size_t>(local_r) * row_bytes;
        y_base = y1; y_stride = M1;
    } else if (gid < M0 + M1 + M2) {
        local_r = gid - M0 - M1;
        row_ptr = w2 + static_cast<size_t>(local_r) * row_bytes;
        y_base = y2; y_stride = M2;
    } else if (gid < M0 + M1 + M2 + M3) {
        local_r = gid - M0 - M1 - M2;
        row_ptr = w3 + static_cast<size_t>(local_r) * row_bytes;
        y_base = y3; y_stride = M3;
    } else {
        return;
    }

    float accs[B_TILE];
    dot_q8_0_q8_warp_tile<B_TILE>(
        row_ptr, x_blocks + static_cast<size_t>(b0) * n_blocks,
        n_blocks, n_blocks, b_count, lane_id, accs);

    if (lane_id == 0) {
#pragma unroll
        for (int b = 0; b < B_TILE; ++b) {
            if (b < b_count) y_base[static_cast<size_t>(b0 + b) * y_stride + local_r] = accs[b];
        }
    }
}

template <int B_TILE>
__device__ __forceinline__ void dot_rocmfp4_q8_warp_tile(
    const uint8_t* __restrict__ row_ptr,
    const BlockQ8* __restrict__ x_base,
    int32_t x_stride_blocks,
    uint4* s_w_warp,
    int32_t n_blocks,
    int32_t b_count,
    int lane_id,
    float (&accs)[B_TILE])
{
    constexpr int CHUNK_BLOCKS = 32;
    constexpr int CHUNK_U4 = (CHUNK_BLOCKS * sizeof(BlockRoCmFP4Fast)) / 16; // 34

#pragma unroll
    for (int b = 0; b < B_TILE; ++b) accs[b] = 0.0f;

    int ib_base = 0;
    for (; ib_base + CHUNK_BLOCKS <= n_blocks; ib_base += CHUNK_BLOCKS) {
        const uint4* w_u4 = reinterpret_cast<const uint4*>(
            row_ptr + static_cast<size_t>(ib_base) * sizeof(BlockRoCmFP4Fast));
        s_w_warp[lane_id] = w_u4[lane_id];
        if (lane_id < (CHUNK_U4 - WARP_SIZE)) {
            s_w_warp[WARP_SIZE + lane_id] = w_u4[WARP_SIZE + lane_id];
        }
        __asm__ __volatile__("" ::: "memory");

        const uint8_t* blk_ptr =
            reinterpret_cast<const uint8_t*>(s_w_warp) +
            static_cast<size_t>(lane_id) * sizeof(BlockRoCmFP4Fast);
        uint32_t q0, q1, q2, q3;
        std::memcpy(&q0, blk_ptr + 0,  4);
        std::memcpy(&q1, blk_ptr + 4,  4);
        std::memcpy(&q2, blk_ptr + 8,  4);
        std::memcpy(&q3, blk_ptr + 12, 4);
        const float dw = detail::ue4m3_half_finite_to_f32(blk_ptr[16]);

        const int2 v0 = detail::decode_rocmfp4_8_nibbles(q0);
        const int2 v1 = detail::decode_rocmfp4_8_nibbles(q1);
        const int2 v2 = detail::decode_rocmfp4_8_nibbles(q2);
        const int2 v3 = detail::decode_rocmfp4_8_nibbles(q3);

#pragma unroll
        for (int b = 0; b < B_TILE; ++b) {
            if (b < b_count) {
                const BlockQ8& xb = x_base[static_cast<size_t>(b) * x_stride_blocks + ib_base + lane_id];
                const int* x_i32 = reinterpret_cast<const int*>(xb.qs);
                int sumi = 0;
                sumi = detail::dp4a_i8(v0.x, x_i32[0], sumi);
                sumi = detail::dp4a_i8(v1.x, x_i32[1], sumi);
                sumi = detail::dp4a_i8(v2.x, x_i32[2], sumi);
                sumi = detail::dp4a_i8(v3.x, x_i32[3], sumi);
                sumi = detail::dp4a_i8(v0.y, x_i32[4], sumi);
                sumi = detail::dp4a_i8(v1.y, x_i32[5], sumi);
                sumi = detail::dp4a_i8(v2.y, x_i32[6], sumi);
                sumi = detail::dp4a_i8(v3.y, x_i32[7], sumi);
                accs[b] = fmaf(dw * xb.d, static_cast<float>(sumi), accs[b]);
            }
        }
    }

    const int rem = n_blocks - ib_base;
    if (rem > 0 && lane_id < rem) {
        const uint8_t* blk_ptr =
            row_ptr + static_cast<size_t>(ib_base + lane_id) * sizeof(BlockRoCmFP4Fast);
        uint32_t q0, q1, q2, q3;
        std::memcpy(&q0, blk_ptr + 0,  4);
        std::memcpy(&q1, blk_ptr + 4,  4);
        std::memcpy(&q2, blk_ptr + 8,  4);
        std::memcpy(&q3, blk_ptr + 12, 4);
        const float dw = detail::ue4m3_half_finite_to_f32(blk_ptr[16]);

        const int2 v0 = detail::decode_rocmfp4_8_nibbles(q0);
        const int2 v1 = detail::decode_rocmfp4_8_nibbles(q1);
        const int2 v2 = detail::decode_rocmfp4_8_nibbles(q2);
        const int2 v3 = detail::decode_rocmfp4_8_nibbles(q3);

#pragma unroll
        for (int b = 0; b < B_TILE; ++b) {
            if (b < b_count) {
                const BlockQ8& xb = x_base[static_cast<size_t>(b) * x_stride_blocks + ib_base + lane_id];
                const int* x_i32 = reinterpret_cast<const int*>(xb.qs);
                int sumi = 0;
                sumi = detail::dp4a_i8(v0.x, x_i32[0], sumi);
                sumi = detail::dp4a_i8(v1.x, x_i32[1], sumi);
                sumi = detail::dp4a_i8(v2.x, x_i32[2], sumi);
                sumi = detail::dp4a_i8(v3.x, x_i32[3], sumi);
                sumi = detail::dp4a_i8(v0.y, x_i32[4], sumi);
                sumi = detail::dp4a_i8(v1.y, x_i32[5], sumi);
                sumi = detail::dp4a_i8(v2.y, x_i32[6], sumi);
                sumi = detail::dp4a_i8(v3.y, x_i32[7], sumi);
                accs[b] = fmaf(dw * xb.d, static_cast<float>(sumi), accs[b]);
            }
        }
    }

#pragma unroll
    for (int b = 0; b < B_TILE; ++b) {
        if (b < b_count) accs[b] = detail::warp_reduce_sum(accs[b]);
    }
}

__global__ void gemm_rocmfp4_q8_batch_kernel(
    const uint8_t* __restrict__ w_base,
    const BlockQ8* __restrict__ x_blocks,
    float* __restrict__ y,
    int32_t M,
    int32_t n_blocks,
    int32_t B)
{
    constexpr int B_TILE = 8;
    __shared__ uint4 s_w[WARPS_PER_BLOCK][34];

    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int b0 = blockIdx.y * B_TILE;
    if (row >= M || b0 >= B) return;

    const int b_count = min(B_TILE, B - b0);
    const size_t row_bytes = static_cast<size_t>(n_blocks) * sizeof(BlockRoCmFP4Fast);
    const uint8_t* row_ptr = w_base + static_cast<size_t>(row) * row_bytes;

    float accs[B_TILE];
    dot_rocmfp4_q8_warp_tile<B_TILE>(
        row_ptr, x_blocks + static_cast<size_t>(b0) * n_blocks,
        n_blocks, s_w[warp_id], n_blocks, b_count, lane_id, accs);

    if (lane_id == 0) {
#pragma unroll
        for (int b = 0; b < B_TILE; ++b) {
            if (b < b_count) y[static_cast<size_t>(b0 + b) * M + row] = accs[b];
        }
    }
}

__global__ void gemm_rocmfp4_q8_triple_batch_kernel(
    const uint8_t* __restrict__ w0, float* __restrict__ y0, int32_t M0,
    const uint8_t* __restrict__ w1, float* __restrict__ y1, int32_t M1,
    const uint8_t* __restrict__ w2, float* __restrict__ y2, int32_t M2,
    const BlockQ8* __restrict__ x_blocks,
    int32_t n_blocks,
    int32_t B)
{
    constexpr int B_TILE = 8;
    __shared__ uint4 s_w[WARPS_PER_BLOCK][34];

    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int gid = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int b0 = blockIdx.y * B_TILE;
    if (b0 >= B) return;

    const int b_count = min(B_TILE, B - b0);
    const size_t row_bytes = static_cast<size_t>(n_blocks) * sizeof(BlockRoCmFP4Fast);

    const uint8_t* row_ptr = nullptr;
    float* y_base = nullptr;
    int32_t y_stride = 0;
    int32_t local_r = 0;
    if (gid < M0) {
        row_ptr = w0 + static_cast<size_t>(gid) * row_bytes;
        y_base = y0; y_stride = M0; local_r = gid;
    } else if (gid < M0 + M1) {
        local_r = gid - M0;
        row_ptr = w1 + static_cast<size_t>(local_r) * row_bytes;
        y_base = y1; y_stride = M1;
    } else if (gid < M0 + M1 + M2) {
        local_r = gid - M0 - M1;
        row_ptr = w2 + static_cast<size_t>(local_r) * row_bytes;
        y_base = y2; y_stride = M2;
    } else {
        return;
    }

    float accs[B_TILE];
    dot_rocmfp4_q8_warp_tile<B_TILE>(
        row_ptr, x_blocks + static_cast<size_t>(b0) * n_blocks,
        n_blocks, s_w[warp_id], n_blocks, b_count, lane_id, accs);

    if (lane_id == 0) {
#pragma unroll
        for (int b = 0; b < B_TILE; ++b) {
            if (b < b_count) y_base[static_cast<size_t>(b0 + b) * y_stride + local_r] = accs[b];
        }
    }
}

// ============================================================================
// 3. Batched Block Attention Residuals Mix (block-major [n_blocks, B, H])
// ============================================================================
__global__ void attn_res_mix_with_cur_batch_kernel(
    const float* __restrict__ block_norms, // [MAX_BLOCKS, B, H]
    int32_t n_blocks,
    const float* __restrict__ cur,         // [B, H]
    const float* __restrict__ queries,     // [n_queries, H]
    float* __restrict__ out,               // [n_queries, B, H]
    int32_t H,
    int32_t B,
    float eps,
    float inv_sqrt_h)
{
    constexpr int BLOCK = 256;
    constexpr int NUM_WARPS = BLOCK / WARP_SIZE;
    constexpr int MAX_S = 12;
    __shared__ float s_warp[MAX_S + 2][NUM_WARPS];
    __shared__ float s_alpha[MAX_S + 1];
    __shared__ float s_inv_rms;

    const int q = blockIdx.x;
    const int b = blockIdx.y;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;

    const float* q_ptr = queries + static_cast<size_t>(q) * H;
    const float* cur_b = cur + static_cast<size_t>(b) * H;
    float* out_qb = out + (static_cast<size_t>(q) * B + b) * H;
    const size_t blk_stride = static_cast<size_t>(B) * H;

    float ss_cur = 0.0f;
    float dot_cur_raw = 0.0f;
    float dots[MAX_S];
#pragma unroll
    for (int s = 0; s < MAX_S; ++s) dots[s] = 0.0f;

    for (int i = threadIdx.x; i < H; i += BLOCK) {
        const float qv = q_ptr[i];
        const float cv = cur_b[i];
        ss_cur = fmaf(cv, cv, ss_cur);
        dot_cur_raw = fmaf(cv, qv, dot_cur_raw);
        for (int s = 0; s < n_blocks; ++s) {
            const float sv = block_norms[static_cast<size_t>(s) * blk_stride + static_cast<size_t>(b) * H + i];
            dots[s] = fmaf(sv, qv, dots[s]);
        }
    }

    ss_cur = detail::warp_reduce_sum(ss_cur);
    dot_cur_raw = detail::warp_reduce_sum(dot_cur_raw);
    if (lane_id == 0) {
        s_warp[0][warp_id] = ss_cur;
        s_warp[1][warp_id] = dot_cur_raw;
    }
    for (int s = 0; s < n_blocks; ++s) {
        const float ds = detail::warp_reduce_sum(dots[s]);
        if (lane_id == 0) s_warp[2 + s][warp_id] = ds;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float tot_ss = 0.0f, tot_cur = 0.0f;
#pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            tot_ss  += s_warp[0][w];
            tot_cur += s_warp[1][w];
        }
        const float inv_rms = rsqrtf(tot_ss / static_cast<float>(H) + eps);
        s_inv_rms = inv_rms;
        s_alpha[n_blocks] = (tot_cur * inv_rms) * inv_sqrt_h;

        for (int s = 0; s < n_blocks; ++s) {
            float tot_s = 0.0f;
#pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) tot_s += s_warp[2 + s][w];
            s_alpha[s] = tot_s * inv_sqrt_h;
        }
        const int n_states = n_blocks + 1;
        float max_v = -1e30f;
        for (int s = 0; s < n_states; ++s) max_v = fmaxf(max_v, s_alpha[s]);
        float sum_e = 0.0f;
        for (int s = 0; s < n_states; ++s) {
            s_alpha[s] = expf(s_alpha[s] - max_v);
            sum_e += s_alpha[s];
        }
        const float inv = 1.0f / sum_e;
        for (int s = 0; s < n_states; ++s) s_alpha[s] *= inv;
    }
    __syncthreads();

    const float cur_scale = s_alpha[n_blocks] * s_inv_rms;
    for (int i = threadIdx.x; i < H; i += BLOCK) {
        float acc = cur_scale * cur_b[i];
        for (int s = 0; s < n_blocks; ++s) {
            acc = fmaf(s_alpha[s], block_norms[static_cast<size_t>(s) * blk_stride + static_cast<size_t>(b) * H + i], acc);
        }
        out_qb[i] = acc;
    }
}

__global__ void attn_res_mix_batch_kernel(
    const float* __restrict__ norm_states, // [n_states, B, H]
    const float* __restrict__ queries,     // [n_queries, H]
    float* __restrict__ out,               // [n_queries, B, H]
    int32_t n_states,
    int32_t H,
    int32_t B,
    float inv_sqrt_h)
{
    constexpr int BLOCK = 256;
    constexpr int NUM_WARPS = BLOCK / WARP_SIZE;
    constexpr int MAX_S = 12;
    __shared__ float s_warp[MAX_S][NUM_WARPS];
    __shared__ float s_alpha[MAX_S];

    const int q = blockIdx.x;
    const int b = blockIdx.y;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;

    const float* q_ptr = queries + static_cast<size_t>(q) * H;
    float* out_qb = out + (static_cast<size_t>(q) * B + b) * H;
    const size_t st_stride = static_cast<size_t>(B) * H;

    float dots[MAX_S];
#pragma unroll
    for (int s = 0; s < MAX_S; ++s) dots[s] = 0.0f;

    for (int i = threadIdx.x; i < H; i += BLOCK) {
        const float qv = q_ptr[i];
        for (int s = 0; s < n_states; ++s) {
            dots[s] = fmaf(norm_states[static_cast<size_t>(s) * st_stride + static_cast<size_t>(b) * H + i], qv, dots[s]);
        }
    }
    for (int s = 0; s < n_states; ++s) {
        const float ds = detail::warp_reduce_sum(dots[s]);
        if (lane_id == 0) s_warp[s][warp_id] = ds;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float max_v = -1e30f;
        for (int s = 0; s < n_states; ++s) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) tot += s_warp[s][w];
            s_alpha[s] = tot * inv_sqrt_h;
            max_v = fmaxf(max_v, s_alpha[s]);
        }
        float sum_e = 0.0f;
        for (int s = 0; s < n_states; ++s) {
            s_alpha[s] = expf(s_alpha[s] - max_v);
            sum_e += s_alpha[s];
        }
        const float inv = 1.0f / sum_e;
        for (int s = 0; s < n_states; ++s) s_alpha[s] *= inv;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < H; i += BLOCK) {
        float acc = 0.0f;
        for (int s = 0; s < n_states; ++s) {
            acc = fmaf(s_alpha[s], norm_states[static_cast<size_t>(s) * st_stride + static_cast<size_t>(b) * H + i], acc);
        }
        out_qb[i] = acc;
    }
}

// ============================================================================
// 4. Batched Loop Controller (Concat Norm Q8 + Gain/Forget/Apply)
// ============================================================================
__global__ void concat_rmsnorm_q8_2x_batch_kernel(
    const float* __restrict__ a,      // [B, H]
    const float* __restrict__ b_in,   // [B, H]
    BlockQ8* __restrict__ q8_out,     // [B, 2*H/32]
    int32_t H,
    float eps)
{
    constexpr int BLOCK = 256;
    const int half = blockIdx.x; // 0 -> a, 1 -> b_in
    const int tok = blockIdx.y;
    const float* src = (half == 0 ? a : b_in) + static_cast<size_t>(tok) * H;
    const int n_blocks = H / QK_ROCMFP4;
    BlockQ8* dst = q8_out + (static_cast<size_t>(tok) * 2 + half) * n_blocks;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += BLOCK) {
        const float v = src[i];
        ss = fmaf(v, v, ss);
    }
    const float inv_rms = rsqrtf(detail::block_reduce_sum<BLOCK>(ss) / static_cast<float>(H) + eps);

    constexpr int NUM_WARPS = BLOCK / WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    for (int ib = warp_id; ib < n_blocks; ib += NUM_WARPS) {
        const int idx = ib * QK_ROCMFP4 + lane_id;
        detail::quantize_warp_q8(src[idx] * inv_rms, ib, lane_id, dst);
    }
}

__global__ void loop_control_gain_forget_apply_q8_0_batch_kernel(
    const uint8_t* __restrict__ w_gain,
    const uint8_t* __restrict__ w_forget,
    const float* __restrict__ gate_f32, // [B, R]
    const float* __restrict__ msg,      // [B, H]
    float* __restrict__ vec_io,         // [B, H]
    int32_t H,
    int32_t n_blocks)
{
    __shared__ BlockQ8 s_gate_q8[4];
    const int tok = blockIdx.y;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const float* gate_tok = gate_f32 + static_cast<size_t>(tok) * (n_blocks * 32);

    if (warp_id < n_blocks) {
        detail::quantize_warp_q8(gate_tok[warp_id * 32 + lane_id], warp_id, lane_id, s_gate_q8);
    }
    __syncthreads();

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= H) return;

    const size_t row_bytes = static_cast<size_t>(n_blocks) * sizeof(BlockQ8_0);
    const uint8_t* wg_ptr = w_gain   + static_cast<size_t>(row) * row_bytes;
    const uint8_t* wf_ptr = w_forget + static_cast<size_t>(row) * row_bytes;

    float g_acc = 0.0f, f_acc = 0.0f;
    for (int ib = 0; ib < n_blocks; ++ib) {
        const uint8_t* bg = wg_ptr + static_cast<size_t>(ib) * sizeof(BlockQ8_0);
        const uint8_t* bf = wf_ptr + static_cast<size_t>(ib) * sizeof(BlockQ8_0);
        uint16_t dg_bits, df_bits;
        std::memcpy(&dg_bits, bg, 2);
        std::memcpy(&df_bits, bf, 2);
        __half dg_h, df_h;
        std::memcpy(&dg_h, &dg_bits, 2);
        std::memcpy(&df_h, &df_bits, 2);

        int wg_i32[8], wf_i32[8];
        std::memcpy(wg_i32, bg + 2, 32);
        std::memcpy(wf_i32, bf + 2, 32);

        const BlockQ8& xb = s_gate_q8[ib];
        const int* x_i32 = reinterpret_cast<const int*>(xb.qs);
        int sg = 0, sf = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            sg = detail::dp4a_i8(wg_i32[j], x_i32[j], sg);
            sf = detail::dp4a_i8(wf_i32[j], x_i32[j], sf);
        }
        g_acc = fmaf(__half2float(dg_h) * xb.d, static_cast<float>(sg), g_acc);
        f_acc = fmaf(__half2float(df_h) * xb.d, static_cast<float>(sf), f_acc);
    }

    const size_t idx = static_cast<size_t>(tok) * H + row;
    vec_io[idx] = (1.0f - tanhf(f_acc)) * vec_io[idx] + tanhf(g_acc) * msg[idx];
}

// ============================================================================
// 5. Batched Causal ShortConv (L=4) across B consecutive tokens in ONE launch!
// ============================================================================
__global__ void shortconv_batch_add_kernel(
    const float* __restrict__ cur,          // [B, C]
    const float* __restrict__ static_w,     // [C, 4]
    const float* __restrict__ dyn_taps,     // nullptr or [B, n_heads, 4]
    const float* __restrict__ residual_add, // nullptr or [B, C]
    float* __restrict__ state,              // [C, 3]
    float* __restrict__ out,                // [B, C]
    int32_t C,
    int32_t B,
    int32_t n_heads,
    int32_t head_dim,
    float inv_sqrt_scale,
    float* __restrict__ state_snaps,
    size_t snap_stride_floats)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    float* st = state + static_cast<size_t>(c) * 3;
    float x3 = st[0];
    float x2 = st[1];
    float x1 = st[2];

    const float* w = static_w + static_cast<size_t>(c) * 4;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    const int h = (dyn_taps != nullptr) ? (c / head_dim) : 0;

    for (int b = 0; b < B; ++b) {
        const size_t idx = static_cast<size_t>(b) * C + c;
        const float x0 = cur[idx];
        float acc = w0 * x3 + w1 * x2 + w2 * x1 + w3 * x0;
        if (dyn_taps != nullptr) {
            const float* dt = dyn_taps + (static_cast<size_t>(b) * n_heads + h) * 4;
            acc += dt[0] * x0 + dt[1] * x1 + dt[2] * x2 + dt[3] * x3;
        }
        const float val = (x0 + acc) * inv_sqrt_scale;
        out[idx] = residual_add ? (residual_add[idx] + val) : val;

        x3 = x2;
        x2 = x1;
        x1 = x0;

        if (state_snaps != nullptr) {
            float* snap = state_snaps + static_cast<size_t>(b) * snap_stride_floats + static_cast<size_t>(c) * 3;
            snap[0] = x3;
            snap[1] = x2;
            snap[2] = x1;
        }
    }

    st[0] = x3;
    st[1] = x2;
    st[2] = x1;
}

__global__ void shortconv_prefill_parallel_add_kernel(
    const float* __restrict__ cur,          // [B, C]
    const float* __restrict__ static_w,     // [C, 4]
    const float* __restrict__ dyn_taps,     // nullptr or [B, n_heads, 4]
    const float* __restrict__ residual_add, // nullptr or [B, C]
    const float* __restrict__ state,        // [C, 3] (read-only)
    float* __restrict__ out,                // [B, C]
    int32_t C,
    int32_t B,
    int32_t n_heads,
    int32_t head_dim,
    float inv_sqrt_scale)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C || b >= B) return;

    const float* st = state + static_cast<size_t>(c) * 3;
    const float x0 = cur[static_cast<size_t>(b) * C + c];
    const float x1 = (b >= 1) ? cur[static_cast<size_t>(b - 1) * C + c] : st[2];
    const float x2 = (b >= 2) ? cur[static_cast<size_t>(b - 2) * C + c] : st[1 + b];
    const float x3 = (b >= 3) ? cur[static_cast<size_t>(b - 3) * C + c] : st[b];

    const float* w = static_w + static_cast<size_t>(c) * 4;
    float acc = w[0] * x3 + w[1] * x2 + w[2] * x1 + w[3] * x0;
    if (dyn_taps != nullptr) {
        const int h = c / head_dim;
        const float* dt = dyn_taps + (static_cast<size_t>(b) * n_heads + h) * 4;
        acc += dt[0] * x0 + dt[1] * x1 + dt[2] * x2 + dt[3] * x3;
    }
    const size_t idx = static_cast<size_t>(b) * C + c;
    const float val = (x0 + acc) * inv_sqrt_scale;
    out[idx] = residual_add ? (residual_add[idx] + val) : val;
}

__global__ void shortconv_update_state_kernel(
    const float* __restrict__ cur, // [B, C], B >= 3
    float* __restrict__ state,     // [C, 3]
    int32_t C,
    int32_t B)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float* st = state + static_cast<size_t>(c) * 3;
    st[0] = cur[static_cast<size_t>(B - 3) * C + c];
    st[1] = cur[static_cast<size_t>(B - 2) * C + c];
    st[2] = cur[static_cast<size_t>(B - 1) * C + c];
}

// ============================================================================
// 6. Batched L2 Clip + Scale + Dynamic Tau(pos0 + b)
// ============================================================================
__global__ void l2_clip_scale_heads_batch_kernel(
    float* __restrict__ x,        // [B, n_heads, head_dim]
    const float* __restrict__ sc, // nullptr or [n_heads, head_dim]
    int32_t pos0,
    const int32_t* __restrict__ d_pos0,
    int32_t n_heads,
    int32_t head_dim,
    float threshold,
    bool apply_log_tau,
    float inv_log_floor,
    float log_alpha)
{
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int lane = threadIdx.x;

    const int32_t eff_pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0;
    float* xh = x + (static_cast<size_t>(b) * n_heads + h) * head_dim;
    const float* sh = sc ? (sc + static_cast<size_t>(h) * head_dim) : nullptr;

    float tau = 1.0f;
    if (apply_log_tau) {
        const float ratio = fmaxf(1.0f, static_cast<float>(eff_pos0 + b + 1) * inv_log_floor);
        tau = 1.0f + log_alpha * logf(ratio);
    }

    float ss = 0.0f;
    for (int i = lane; i < head_dim; i += WARP_SIZE) {
        float v = xh[i];
        if (sh) v *= sh[i];
        xh[i] = v;
        ss = fmaf(v, v, ss);
    }
    const float norm = sqrtf(detail::warp_reduce_sum(ss));
    const float factor = (norm > threshold ? (threshold / norm) : 1.0f) * tau;
    for (int i = lane; i < head_dim; i += WARP_SIZE) {
        xh[i] *= factor;
    }
}

// ============================================================================
// 7. Batched Causal Relative-Bias + Zero-Sink GQA Prefill Attention
// ============================================================================
__global__ void kv_cache_store_batch_f32_to_f16_kernel(
    const float* __restrict__ k_cur, // [B, kv_dim]
    const float* __restrict__ v_cur, // [B, kv_dim]
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int32_t pos0,
    const int32_t* __restrict__ d_pos0,
    int32_t cache_cap,
    int32_t kv_dim)
{
    const int b = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kv_dim) return;
    const int32_t eff_pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0;
    const int32_t slot = (eff_pos0 + b) % cache_cap;
    const size_t src = static_cast<size_t>(b) * kv_dim + i;
    const size_t dst = static_cast<size_t>(slot) * kv_dim + i;
    k_cache[dst] = __float2half(k_cur[src]);
    v_cache[dst] = __float2half(v_cur[src]);
}

__global__ void rel_attention_prefill_batch_kernel(
    const float* __restrict__ q,        // [B, n_heads, head_dim]
    const float* __restrict__ r,        // [B, n_heads, d_rel]
    const float* __restrict__ rel_proj, // [rel_extent, d_rel]
    const float* __restrict__ sink,     // [B, n_heads]
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ out,            // [B, n_heads, head_dim]
    int32_t pos0,
    const int32_t* __restrict__ d_pos0,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t d_rel,
    int32_t rel_extent,
    int32_t swa_window,
    int32_t cache_cap,
    float inv_sqrt_d)
{
    constexpr int N_WARPS = 8;
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if (h >= n_heads) return;

    const int32_t eff_pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0;
    const int32_t seq_pos = eff_pos0 + b;
    int32_t start_pos = 0;
    if (swa_window > 0 && seq_pos >= swa_window) {
        start_pos = seq_pos - swa_window + 1;
    }

    const int kv_h = h / (n_heads / n_kv_heads);
    const float* qh = q + (static_cast<size_t>(b) * n_heads + h) * head_dim;
    const float* rh = r + (static_cast<size_t>(b) * n_heads + h) * d_rel;
    const float sink_h = sink[static_cast<size_t>(b) * n_heads + h];

    const int d0 = lane * 4;
    const bool active_d = (d0 < head_dim);
    float4 q4 = active_d ? *reinterpret_cast<const float4*>(qh + d0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const float r_val = (lane < d_rel) ? rh[lane] : 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    const size_t kv_stride = static_cast<size_t>(n_kv_heads) * head_dim;

    for (int pos = start_pos + warp_id; pos <= seq_pos; pos += N_WARPS) {
        const int slot = pos % cache_cap;
        const size_t kv_off = static_cast<size_t>(slot) * kv_stride + static_cast<size_t>(kv_h) * head_dim;
        const __half* k_ptr = k_cache + kv_off;
        const __half* v_ptr = v_cache + kv_off;

        float qk = 0.0f;
        float2 v01 = make_float2(0.0f, 0.0f);
        float2 v23 = make_float2(0.0f, 0.0f);
        if (active_d) {
            const uint2 k_u2 = *reinterpret_cast<const uint2*>(k_ptr + d0);
            const uint2 v_u2 = *reinterpret_cast<const uint2*>(v_ptr + d0);
            const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&k_u2.x));
            const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&k_u2.y));
            v01 = __half22float2(*reinterpret_cast<const __half2*>(&v_u2.x));
            v23 = __half22float2(*reinterpret_cast<const __half2*>(&v_u2.y));
            qk = fmaf(q4.x, k01.x, fmaf(q4.y, k01.y, fmaf(q4.z, k23.x, q4.w * k23.y)));
        }
        qk = detail::warp_reduce_sum(qk) * inv_sqrt_d;

        const int dist = seq_pos - pos;
        float rel_b = 0.0f;
        if (dist < rel_extent) {
            const float p_val = (lane < d_rel) ? rel_proj[static_cast<size_t>(dist) * d_rel + lane] : 0.0f;
            rel_b = detail::warp_reduce_sum(r_val * p_val);
        }

        const float score = qk + rel_b - sink_h;
        const float new_m = fmaxf(m_max, score);
        const float alpha = (l_sum > 0.0f) ? expf(m_max - new_m) : 0.0f;
        const float beta  = expf(score - new_m);

        l_sum = l_sum * alpha + beta;
        acc_v.x = fmaf(acc_v.x, alpha, beta * v01.x);
        acc_v.y = fmaf(acc_v.y, alpha, beta * v01.y);
        acc_v.z = fmaf(acc_v.z, alpha, beta * v23.x);
        acc_v.w = fmaf(acc_v.w, alpha, beta * v23.y);
        m_max = new_m;
    }

    __shared__ float s_m[N_WARPS];
    __shared__ float s_l[N_WARPS];
    __shared__ float4 s_v[N_WARPS][WARP_SIZE];

    if (lane == 0) {
        s_m[warp_id] = m_max;
        s_l[warp_id] = l_sum;
    }
    s_v[warp_id][lane] = acc_v;
    __syncthreads();

    if (warp_id == 0 && active_d) {
        float m_g = 0.0f;
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            m_g = fmaxf(m_g, s_m[w]);
        }
        float l_g = expf(-m_g);
        float4 o_g = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            const float lw = s_l[w];
            if (lw > 0.0f) {
                const float sw = expf(s_m[w] - m_g);
                l_g += lw * sw;
                const float4 vw = s_v[w][lane];
                o_g.x = fmaf(vw.x, sw, o_g.x);
                o_g.y = fmaf(vw.y, sw, o_g.y);
                o_g.z = fmaf(vw.z, sw, o_g.z);
                o_g.w = fmaf(vw.w, sw, o_g.w);
            }
        }
        const float inv_l = 1.0f / l_g;
        float* out_h = out + (static_cast<size_t>(b) * n_heads + h) * head_dim;
        *reinterpret_cast<float4*>(out_h + d0) = make_float4(
            o_g.x * inv_l, o_g.y * inv_l, o_g.z * inv_l, o_g.w * inv_l);
    }
}

#if defined(__HIP_DEVICE_COMPILE__)
using wmma_f16x8 = _Float16 __attribute__((ext_vector_type(8)));
using wmma_f32x8 = float __attribute__((ext_vector_type(8)));
#endif

// 64-Query (4 warps x 16 queries) x 16-Key RDNA 4 FP16 WMMA FlashAttention for Prefill
// (B >= 32, head_dim == 128).
// Uses __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12 for both S = K @ Q^T and O += V^T @ P
// with zero transpose of P between online softmax and P @ V!
__global__ void rel_attention_prefill_wmma_kernel(
    const float* __restrict__ q,        // [B, n_heads, 128]
    const float* __restrict__ r,        // [B, n_heads, d_rel]
    const float* __restrict__ rel_proj, // [rel_extent, d_rel]
    const float* __restrict__ sink,     // [B, n_heads]
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ out,            // [B, n_heads, 128]
    int32_t pos0,
    const int32_t* __restrict__ d_pos0,
    int32_t B,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t d_rel,
    int32_t rel_extent,
    int32_t swa_window,
    int32_t cache_cap,
    float inv_sqrt_d)
{
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr int WARPS = 4;
    constexpr int Q_PER_WARP = 16;
    constexpr int Q_BLOCK = WARPS * Q_PER_WARP; // 64 queries per block
    constexpr int K_TILE = 16;

    const int h = blockIdx.x;
    const int qb_block = blockIdx.y * Q_BLOCK;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q_lane = lane & 15; // 0..15: query index within warp
    const int half = lane >> 4;   // 0 or 1
    if (h >= n_heads) return;

    const int32_t eff_pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0;
    const int qb_warp = qb_block + warp_id * Q_PER_WARP;
    const int qb = qb_warp + q_lane;
    const bool valid_q = (qb < B);
    const int32_t seq_pos = eff_pos0 + qb;
    int32_t start_pos = 0;
    if (swa_window > 0 && seq_pos >= swa_window) {
        start_pos = seq_pos - swa_window + 1;
    }

    const int32_t min_seq_pos = eff_pos0 + qb_block;
    const int32_t max_seq_pos = eff_pos0 + min(B - 1, qb_block + Q_BLOCK - 1);
    const int32_t block_start = (swa_window > 0 && min_seq_pos >= swa_window)
                                    ? (min_seq_pos - swa_window + 1) : 0;

    const int kv_h = h / (n_heads / n_kv_heads);
    const size_t kv_stride = static_cast<size_t>(n_kv_heads) * 128;

    // 1. Load Q[q_lane, 0..127] into 8 x wmma_f16x8 (b operand layout: half*8..half*8+7 per db)
    wmma_f16x8 q_reg[8];
    float r_reg[16];
    float sink_q = 0.0f;
    if (valid_q) {
        const float* qh = q + (static_cast<size_t>(qb) * n_heads + h) * 128;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            const float* qp = qh + db * 16 + half * 8;
            q_reg[db] = {
                static_cast<_Float16>(qp[0]), static_cast<_Float16>(qp[1]),
                static_cast<_Float16>(qp[2]), static_cast<_Float16>(qp[3]),
                static_cast<_Float16>(qp[4]), static_cast<_Float16>(qp[5]),
                static_cast<_Float16>(qp[6]), static_cast<_Float16>(qp[7])
            };
        }
        const float* rh = r + (static_cast<size_t>(qb) * n_heads + h) * d_rel;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            r_reg[i] = (i < d_rel) ? rh[i] : 0.0f;
        }
        sink_q = sink[static_cast<size_t>(qb) * n_heads + h];
    } else {
#pragma unroll
        for (int db = 0; db < 8; ++db) q_reg[db] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int i = 0; i < 16; ++i) r_reg[i] = 0.0f;
    }

    // Online softmax state initialized with zero-sink (m=0, l=1, o=0)
    float m_max = 0.0f;
    float l_sum = 1.0f;
    wmma_f32x8 o_acc[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // Shared K/V tiles: padded stride 136 eliminates LDS bank conflicts on transposed V reads
    __shared__ _Float16 s_k[K_TILE][136];
    __shared__ _Float16 s_v[K_TILE][136];

    for (int32_t kb = block_start; kb <= max_seq_pos; kb += K_TILE) {
        // Cooperatively load 16 K & 16 V vectors (128 threads: 4 warps x 4 rows each, 4 halfs/lane)
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int j = warp_id * 4 + s;
            const int32_t pos = kb + j;
            const int d0 = lane * 4;
            if (pos <= max_seq_pos) {
                const int slot = pos % cache_cap;
                const size_t kv_off = static_cast<size_t>(slot) * kv_stride + static_cast<size_t>(kv_h) * 128 + d0;
                const uint2 ku = *reinterpret_cast<const uint2*>(k_cache + kv_off);
                const uint2 vu = *reinterpret_cast<const uint2*>(v_cache + kv_off);
                *reinterpret_cast<uint2*>(&s_k[j][d0]) = ku;
                *reinterpret_cast<uint2*>(&s_v[j][d0]) = vu;
            } else {
                *reinterpret_cast<uint2*>(&s_k[j][d0]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&s_v[j][d0]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        // Skip entire K tile if all 16 queries in this warp are before kb
        const int32_t warp_max_seq = eff_pos0 + min(B - 1, qb_warp + Q_PER_WARP - 1);
        if (kb <= warp_max_seq) {
            // 2. S[16, 16] = K[16, 128] @ Q[16, 128]^T using 8 FP16 WMMA instructions!
            wmma_f32x8 s_val = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                const _Float16* kp = &s_k[q_lane][db * 16 + half * 8];
                const wmma_f16x8 a_k = {kp[0], kp[1], kp[2], kp[3], kp[4], kp[5], kp[6], kp[7]};
                s_val = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_k, q_reg[db], s_val);
            }

            // 3. Add relative position bias + sink + causal/SWA mask, and compute tile max
            float sc[8];
            float local_m = -INFINITY;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int32_t pos = kb + half * 8 + i;
                if (valid_q && pos >= start_pos && pos <= seq_pos) {
                    const int32_t dist = seq_pos - pos;
                    float rel_b = 0.0f;
                    if (dist < rel_extent) {
                        const float* rp = rel_proj + static_cast<size_t>(dist) * d_rel;
#pragma unroll
                        for (int t = 0; t < 16; ++t) {
                            rel_b = fmaf(r_reg[t], rp[t], rel_b);
                        }
                    }
                    const float v = s_val[i] * inv_sqrt_d + rel_b - sink_q;
                    sc[i] = v;
                    local_m = fmaxf(local_m, v);
                } else {
                    sc[i] = -INFINITY;
                }
            }

            const float tile_m = fmaxf(local_m, __shfl_xor(local_m, 16, WARP_SIZE));
            const float new_m = fmaxf(m_max, tile_m);
            const float alpha = expf(m_max - new_m);

            wmma_f16x8 p_f16;
            float local_l = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float pv = (sc[i] > -1e30f) ? expf(sc[i] - new_m) : 0.0f;
                p_f16[i] = static_cast<_Float16>(pv);
                local_l += pv;
            }
            const float tile_l = local_l + __shfl_xor(local_l, 16, WARP_SIZE);
            l_sum = l_sum * alpha + tile_l;
            m_max = new_m;

            // 4. O[128, 16] = alpha * O + V^T[128, 16] @ P[16, 16] using 8 FP16 WMMA instructions!
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                const int d_self = db * 16 + q_lane;
                const wmma_f16x8 a_v = {
                    s_v[half * 8 + 0][d_self], s_v[half * 8 + 1][d_self],
                    s_v[half * 8 + 2][d_self], s_v[half * 8 + 3][d_self],
                    s_v[half * 8 + 4][d_self], s_v[half * 8 + 5][d_self],
                    s_v[half * 8 + 6][d_self], s_v[half * 8 + 7][d_self]
                };
#pragma unroll
                for (int i = 0; i < 8; ++i) o_acc[db][i] *= alpha;
                o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_v, p_f16, o_acc[db]);
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        const float inv_l = 1.0f / l_sum;
        float* out_h = out + (static_cast<size_t>(qb) * n_heads + h) * 128;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                out_h[db * 16 + half * 8 + i] = o_acc[db][i] * inv_l;
            }
        }
    }
#endif
}

// 64-Query (4 warps x 16 queries) x 16-Key RDNA 4 R4D Transposed FP8 WMMA FlashAttention
// (B >= 32, head_dim == 128, d_rel == 16).
//   FP8_PV == false: FP8 QK (8.5 clk WMMA, 16 VGPR Q) + FP16 PV (high-precision Mode 1)
//   FP8_PV == true : Full FP8 QK + PV (both 8.5 clk WMMA, per-token V scale folded into P)
// Operates directly on existing FP16 KV cache (on-the-fly FP8 quantization in LDS).
template <bool FP8_PV>
__global__ void rel_attention_prefill_wmma_fp8_kernel(
    const float* __restrict__ q,        // [B, n_heads, 128]
    const float* __restrict__ r,        // [B, n_heads, d_rel]
    const float* __restrict__ rel_proj, // [rel_extent, d_rel]
    const float* __restrict__ sink,     // [B, n_heads]
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ out,            // [B, n_heads, 128]
    int32_t pos0,
    const int32_t* __restrict__ d_pos0,
    int32_t B,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t d_rel,
    int32_t rel_extent,
    int32_t swa_window,
    int32_t cache_cap,
    float inv_sqrt_d)
{
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr int WARPS = 4;
    constexpr int Q_PER_WARP = 16;
    constexpr int Q_BLOCK = WARPS * Q_PER_WARP; // 64 queries per block
    constexpr int K_TILE = 16;

    const int h = blockIdx.x;
    const int qb_block = blockIdx.y * Q_BLOCK;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q_lane = lane & 15;
    const int half = lane >> 4;
    if (h >= n_heads) return;

    const int32_t eff_pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0;
    const int qb_warp = qb_block + warp_id * Q_PER_WARP;
    const int qb = qb_warp + q_lane;
    const bool valid_q = (qb < B);
    const int32_t seq_pos = eff_pos0 + qb;
    int32_t start_pos = 0;
    if (swa_window > 0 && seq_pos >= swa_window) {
        start_pos = seq_pos - swa_window + 1;
    }

    const int32_t min_seq_pos = eff_pos0 + qb_block;
    const int32_t max_seq_pos = eff_pos0 + min(B - 1, qb_block + Q_BLOCK - 1);
    const int32_t block_start = (swa_window > 0 && min_seq_pos >= swa_window)
                                    ? (min_seq_pos - swa_window + 1) : 0;

    const int kv_h = h / (n_heads / n_kv_heads);
    const size_t kv_stride = static_cast<size_t>(n_kv_heads) * 128;

    // 1. Load Q[qb, 0..127] and quantize in-register to FP8 E4M3FN (per-query scale, 16 VGPRs vs 32)
    int32_t q_fp8_0[8], q_fp8_1[8];
    float q_scale = 0.0f;
    float r_reg[16];
    float sink_q = 0.0f;
    if (valid_q) {
        const float* qh = q + (static_cast<size_t>(qb) * n_heads + h) * 128;
        float q_tmp[8][8];
        float q_amax = 0.0f;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            const float* qp = qh + db * 16 + half * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = qp[i];
                q_tmp[db][i] = v;
                q_amax = fmaxf(q_amax, fabsf(v));
            }
        }
        q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 16, WARP_SIZE));
        q_scale = q_amax / 240.0f;
        const float inv_qs = (q_amax > 0.0f) ? (240.0f / q_amax) : 0.0f;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            const uint32_t p01 = __builtin_amdgcn_cvt_pk_fp8_f32(q_tmp[db][0] * inv_qs, q_tmp[db][1] * inv_qs, 0u, false);
            const uint32_t p23 = __builtin_amdgcn_cvt_pk_fp8_f32(q_tmp[db][2] * inv_qs, q_tmp[db][3] * inv_qs, 0u, false);
            const uint32_t p45 = __builtin_amdgcn_cvt_pk_fp8_f32(q_tmp[db][4] * inv_qs, q_tmp[db][5] * inv_qs, 0u, false);
            const uint32_t p67 = __builtin_amdgcn_cvt_pk_fp8_f32(q_tmp[db][6] * inv_qs, q_tmp[db][7] * inv_qs, 0u, false);
            q_fp8_0[db] = static_cast<int32_t>((p01 & 0xFFFFu) | ((p23 & 0xFFFFu) << 16));
            q_fp8_1[db] = static_cast<int32_t>((p45 & 0xFFFFu) | ((p67 & 0xFFFFu) << 16));
        }
        const float* rh = r + (static_cast<size_t>(qb) * n_heads + h) * d_rel;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            r_reg[i] = (i < d_rel) ? rh[i] : 0.0f;
        }
        sink_q = sink[static_cast<size_t>(qb) * n_heads + h];
    } else {
#pragma unroll
        for (int db = 0; db < 8; ++db) { q_fp8_0[db] = 0; q_fp8_1[db] = 0; }
#pragma unroll
        for (int i = 0; i < 16; ++i) r_reg[i] = 0.0f;
    }

    // K is L2-clipped and V is RMS-normalized (RMS=1.0), so both fit directly in FP8 E4M3FN
    // without per-tile max-reduction or division!
    constexpr float KV_FP8_GAIN = 16.0f;
    constexpr float INV_KV_FP8_GAIN = 1.0f / 16.0f;
    const float qk_scale = inv_sqrt_d * q_scale * INV_KV_FP8_GAIN;

    // Online softmax state initialized with zero-sink (m=0, l=1, o=0)
    float m_max = 0.0f;
    float l_sum = 1.0f;
    wmma_f32x8 o_acc[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // Shared K (FP8, 2.1 KB) + V (transposed FP8 2.5 KB for 1-inst ds_load_b64, or FP16 4.3 KB)
    __shared__ uint8_t s_k_fp8[K_TILE][136];
    __shared__ uint8_t s_v_fp8_T[FP8_PV ? 128 : 1][FP8_PV ? 20 : 1];
    __shared__ _Float16 s_v_f16[FP8_PV ? 1 : K_TILE][FP8_PV ? 1 : 136];

    for (int32_t kb = block_start; kb <= max_seq_pos; kb += K_TILE) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int j = warp_id * 4 + s;
            const int32_t pos = kb + j;
            const int d0 = lane * 4;
            if (pos <= max_seq_pos) {
                const int slot = pos % cache_cap;
                const size_t kv_off = static_cast<size_t>(slot) * kv_stride + static_cast<size_t>(kv_h) * 128 + d0;
                const uint2 ku = *reinterpret_cast<const uint2*>(k_cache + kv_off);
                const uint2 vu = *reinterpret_cast<const uint2*>(v_cache + kv_off);

                const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&ku.x));
                const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&ku.y));
                const uint32_t kp01 = __builtin_amdgcn_cvt_pk_fp8_f32(k01.x * KV_FP8_GAIN, k01.y * KV_FP8_GAIN, 0u, false);
                const uint32_t kp23 = __builtin_amdgcn_cvt_pk_fp8_f32(k23.x * KV_FP8_GAIN, k23.y * KV_FP8_GAIN, 0u, false);
                *reinterpret_cast<uint32_t*>(&s_k_fp8[j][d0]) = (kp01 & 0xFFFFu) | ((kp23 & 0xFFFFu) << 16);

                if constexpr (FP8_PV) {
                    const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vu.x));
                    const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&vu.y));
                    const uint32_t vp01 = __builtin_amdgcn_cvt_pk_fp8_f32(v01.x * KV_FP8_GAIN, v01.y * KV_FP8_GAIN, 0u, false);
                    const uint32_t vp23 = __builtin_amdgcn_cvt_pk_fp8_f32(v23.x * KV_FP8_GAIN, v23.y * KV_FP8_GAIN, 0u, false);
                    s_v_fp8_T[d0 + 0][j] = static_cast<uint8_t>(vp01 & 0xFFu);
                    s_v_fp8_T[d0 + 1][j] = static_cast<uint8_t>((vp01 >> 8) & 0xFFu);
                    s_v_fp8_T[d0 + 2][j] = static_cast<uint8_t>(vp23 & 0xFFu);
                    s_v_fp8_T[d0 + 3][j] = static_cast<uint8_t>((vp23 >> 8) & 0xFFu);
                } else {
                    *reinterpret_cast<uint2*>(&s_v_f16[j][d0]) = vu;
                }
            } else {
                *reinterpret_cast<uint32_t*>(&s_k_fp8[j][d0]) = 0u;
                if constexpr (FP8_PV) {
                    s_v_fp8_T[d0 + 0][j] = 0u;
                    s_v_fp8_T[d0 + 1][j] = 0u;
                    s_v_fp8_T[d0 + 2][j] = 0u;
                    s_v_fp8_T[d0 + 3][j] = 0u;
                } else {
                    *reinterpret_cast<uint2*>(&s_v_f16[j][d0]) = make_uint2(0u, 0u);
                }
            }
        }
        __syncthreads();

        const int32_t warp_max_seq = eff_pos0 + min(B - 1, qb_warp + Q_PER_WARP - 1);
        if (kb <= warp_max_seq) {
            // 2. S[16, 16] = K_fp8[16, 128] @ Q_fp8[16, 128]^T using 8 FP8 WMMA instructions (8.5 clk each!)
            wmma_f32x8 s_val = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                const uint32_t* kp = reinterpret_cast<const uint32_t*>(&s_k_fp8[q_lane][db * 16 + half * 8]);
                const int32_t __attribute__((ext_vector_type(2))) a_k = {
                    static_cast<int32_t>(kp[0]), static_cast<int32_t>(kp[1])};
                const int32_t __attribute__((ext_vector_type(2))) b_q = {q_fp8_0[db], q_fp8_1[db]};
                s_val = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_k, b_q, s_val);
            }

            // 3. Relative bias + sink + causal/SWA mask + online softmax
            float sc[8];
            float local_m = -INFINITY;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int32_t pos = kb + half * 8 + i;
                if (valid_q && pos >= start_pos && pos <= seq_pos) {
                    const int32_t dist = seq_pos - pos;
                    float rel_b = 0.0f;
                    if (dist < rel_extent) {
                        const float* rp = rel_proj + static_cast<size_t>(dist) * d_rel;
#pragma unroll
                        for (int t = 0; t < 16; ++t) {
                            rel_b = fmaf(r_reg[t], rp[t], rel_b);
                        }
                    }
                    const float v = s_val[i] * qk_scale + rel_b - sink_q;
                    sc[i] = v;
                    local_m = fmaxf(local_m, v);
                } else {
                    sc[i] = -INFINITY;
                }
            }

            const float tile_m = fmaxf(local_m, __shfl_xor(local_m, 16, WARP_SIZE));
            const float new_m = fmaxf(m_max, tile_m);
            const float alpha = expf(m_max - new_m);

            if constexpr (FP8_PV) {
                float p_f[8];
                float local_l = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float pv = (sc[i] > -1e30f) ? expf(sc[i] - new_m) : 0.0f;
                    p_f[i] = pv * 256.0f;
                    local_l += pv;
                }
                const float tile_l = local_l + __shfl_xor(local_l, 16, WARP_SIZE);
                l_sum = l_sum * alpha + tile_l;
                m_max = new_m;

                const uint32_t pp01 = __builtin_amdgcn_cvt_pk_fp8_f32(p_f[0], p_f[1], 0u, false);
                const uint32_t pp23 = __builtin_amdgcn_cvt_pk_fp8_f32(p_f[2], p_f[3], 0u, false);
                const uint32_t pp45 = __builtin_amdgcn_cvt_pk_fp8_f32(p_f[4], p_f[5], 0u, false);
                const uint32_t pp67 = __builtin_amdgcn_cvt_pk_fp8_f32(p_f[6], p_f[7], 0u, false);
                const int32_t __attribute__((ext_vector_type(2))) p_fp8 = {
                    static_cast<int32_t>((pp01 & 0xFFFFu) | ((pp23 & 0xFFFFu) << 16)),
                    static_cast<int32_t>((pp45 & 0xFFFFu) | ((pp67 & 0xFFFFu) << 16))
                };

#pragma unroll
                for (int db = 0; db < 8; ++db) {
                    const int d_self = db * 16 + q_lane;
                    const uint32_t* vp = reinterpret_cast<const uint32_t*>(&s_v_fp8_T[d_self][half * 8]);
                    const int32_t __attribute__((ext_vector_type(2))) a_v = {
                        static_cast<int32_t>(vp[0]), static_cast<int32_t>(vp[1])};
#pragma unroll
                    for (int i = 0; i < 8; ++i) o_acc[db][i] *= alpha;
                    o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_v, p_fp8, o_acc[db]);
                }
            } else {
                wmma_f16x8 p_f16;
                float local_l = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float pv = (sc[i] > -1e30f) ? expf(sc[i] - new_m) : 0.0f;
                    p_f16[i] = static_cast<_Float16>(pv);
                    local_l += pv;
                }
                const float tile_l = local_l + __shfl_xor(local_l, 16, WARP_SIZE);
                l_sum = l_sum * alpha + tile_l;
                m_max = new_m;

#pragma unroll
                for (int db = 0; db < 8; ++db) {
                    const int d_self = db * 16 + q_lane;
                    const wmma_f16x8 a_v = {
                        s_v_f16[half * 8 + 0][d_self], s_v_f16[half * 8 + 1][d_self],
                        s_v_f16[half * 8 + 2][d_self], s_v_f16[half * 8 + 3][d_self],
                        s_v_f16[half * 8 + 4][d_self], s_v_f16[half * 8 + 5][d_self],
                        s_v_f16[half * 8 + 6][d_self], s_v_f16[half * 8 + 7][d_self]
                    };
#pragma unroll
                    for (int i = 0; i < 8; ++i) o_acc[db][i] *= alpha;
                    o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_v, p_f16, o_acc[db]);
                }
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        const float out_scale = FP8_PV ? (1.0f / (l_sum * 256.0f * KV_FP8_GAIN)) : (1.0f / l_sum);
        float* out_h = out + (static_cast<size_t>(qb) * n_heads + h) * 128;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                out_h[db * 16 + half * 8 + i] = o_acc[db][i] * out_scale;
            }
        }
    }
#endif
}

// 8-Query Shared-KV LDS FlashAttention for Prefill (B >= 32, head_dim == 128)
// 8 warps (256 threads) per block: each warp owns 1 query token; all 8 warps cooperatively
// load 16 K/V vectors into 8 KB LDS per tile -> 8x lower KV VRAM bandwidth!
__global__ void rel_attention_prefill_tiled_kernel(
    const float* __restrict__ q,        // [B, n_heads, 128]
    const float* __restrict__ r,        // [B, n_heads, d_rel]
    const float* __restrict__ rel_proj, // [rel_extent, d_rel]
    const float* __restrict__ sink,     // [B, n_heads]
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ out,            // [B, n_heads, 128]
    int32_t pos0,
    const int32_t* __restrict__ d_pos0,
    int32_t B,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t d_rel,
    int32_t rel_extent,
    int32_t swa_window,
    int32_t cache_cap,
    float inv_sqrt_d)
{
    constexpr int Q_TILE = 8;
    constexpr int K_TILE = 16;
    const int h = blockIdx.x;
    const int qb0 = blockIdx.y * Q_TILE;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (h >= n_heads) return;

    const int32_t eff_pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0;
    const int qb = qb0 + warp_id;
    const bool valid_q = (qb < B);
    const int32_t seq_pos = eff_pos0 + qb;
    int32_t start_pos = 0;
    if (swa_window > 0 && seq_pos >= swa_window) {
        start_pos = seq_pos - swa_window + 1;
    }

    // Block-wide KV range covering all 8 queries in this block
    const int32_t min_seq_pos = eff_pos0 + qb0;
    const int32_t max_seq_pos = eff_pos0 + min(B - 1, qb0 + Q_TILE - 1);
    const int32_t block_start = (swa_window > 0 && min_seq_pos >= swa_window)
                                    ? (min_seq_pos - swa_window + 1) : 0;

    const int kv_h = h / (n_heads / n_kv_heads);
    const size_t kv_stride = static_cast<size_t>(n_kv_heads) * 128;
    const int d0 = lane * 4;

    float4 q4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float r_val = 0.0f;
    float sink_h = 0.0f;
    if (valid_q) {
        const float* qh = q + (static_cast<size_t>(qb) * n_heads + h) * 128;
        const float* rh = r + (static_cast<size_t>(qb) * n_heads + h) * d_rel;
        q4 = *reinterpret_cast<const float4*>(qh + d0);
        r_val = (lane < d_rel) ? rh[lane] : 0.0f;
        sink_h = sink[static_cast<size_t>(qb) * n_heads + h];
    }

    // Online softmax initialized with zero-sink (m=0, l=1, v=0)
    float m_max = 0.0f;
    float l_sum = 1.0f;
    float4 acc_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    __shared__ uint2 s_k[K_TILE][32];
    __shared__ uint2 s_v[K_TILE][32];

    for (int32_t kb = block_start; kb <= max_seq_pos; kb += K_TILE) {
        // Cooperatively load K_TILE (16) K/V vectors using 8 warps (2 vectors per warp)
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int j = warp_id * 2 + s;
            const int32_t pos = kb + j;
            if (pos <= max_seq_pos) {
                const int slot = pos % cache_cap;
                const size_t kv_off = static_cast<size_t>(slot) * kv_stride + static_cast<size_t>(kv_h) * 128 + d0;
                s_k[j][lane] = *reinterpret_cast<const uint2*>(k_cache + kv_off);
                s_v[j][lane] = *reinterpret_cast<const uint2*>(v_cache + kv_off);
            }
        }
        __syncthreads();

        if (valid_q) {
            const int32_t j_end = min(K_TILE, max_seq_pos - kb + 1);
            for (int j = 0; j < j_end; ++j) {
                const int32_t pos = kb + j;
                if (pos < start_pos || pos > seq_pos) continue;

                const uint2 k_u2 = s_k[j][lane];
                const uint2 v_u2 = s_v[j][lane];
                const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&k_u2.x));
                const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&k_u2.y));
                const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&v_u2.x));
                const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&v_u2.y));

                float qk = fmaf(q4.x, k01.x, fmaf(q4.y, k01.y, fmaf(q4.z, k23.x, q4.w * k23.y)));
                qk = detail::warp_reduce_sum(qk) * inv_sqrt_d;

                const int dist = seq_pos - pos;
                float rel_b = 0.0f;
                if (dist < rel_extent) {
                    const float p_val = (lane < d_rel) ? rel_proj[static_cast<size_t>(dist) * d_rel + lane] : 0.0f;
                    rel_b = detail::warp_reduce_sum(r_val * p_val);
                }

                const float score = qk + rel_b - sink_h;
                const float new_m = fmaxf(m_max, score);
                const float alpha = expf(m_max - new_m);
                const float beta  = expf(score - new_m);

                l_sum = l_sum * alpha + beta;
                acc_v.x = fmaf(acc_v.x, alpha, beta * v01.x);
                acc_v.y = fmaf(acc_v.y, alpha, beta * v01.y);
                acc_v.z = fmaf(acc_v.z, alpha, beta * v23.x);
                acc_v.w = fmaf(acc_v.w, alpha, beta * v23.y);
                m_max = new_m;
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        const float inv_l = 1.0f / l_sum;
        float* out_h = out + (static_cast<size_t>(qb) * n_heads + h) * 128;
        *reinterpret_cast<float4*>(out_h + d0) = make_float4(
            acc_v.x * inv_l, acc_v.y * inv_l, acc_v.z * inv_l, acc_v.w * inv_l);
    }
}

// ============================================================================
// 8. Batched MoE Router + Gate/Up SiTU Q8 + Down Weighted
// ============================================================================
__global__ void moe_router_sigmoid_topk_batch_kernel(
    const float* __restrict__ logits, // [B, n_experts]
    const float* __restrict__ bias,   // [n_experts]
    int32_t* __restrict__ topk_idx,   // [B, top_k]
    float* __restrict__ topk_weight,  // [B, top_k]
    int32_t n_experts,
    int32_t top_k,
    float route_scale,
    float norm_eps)
{
    const int b = blockIdx.x;
    const int lane = threadIdx.x;
    const float* log_b = logits + static_cast<size_t>(b) * n_experts;
    int32_t* idx_b = topk_idx + static_cast<size_t>(b) * top_k;
    float* w_b = topk_weight + static_cast<size_t>(b) * top_k;

    float p_reg[8], s_reg[8];
    int n_local = 0;
    for (int e = lane; e < n_experts; e += WARP_SIZE) {
        const float p = 1.0f / (1.0f + expf(-log_b[e]));
        p_reg[n_local] = p;
        s_reg[n_local] = bias ? (p + bias[e]) : p;
        ++n_local;
    }

    float sum_w = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float best_s = -1e30f;
        int best_local = -1;
        for (int j = 0; j < n_local; ++j) {
            if (s_reg[j] > best_s) { best_s = s_reg[j]; best_local = j; }
        }
        int best_e = (best_local >= 0) ? (lane + best_local * WARP_SIZE) : 0;
        float best_p = (best_local >= 0) ? p_reg[best_local] : 0.0f;

#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const float os = __shfl_xor(best_s, offset, WARP_SIZE);
            const int   oe = __shfl_xor(best_e, offset, WARP_SIZE);
            const float op = __shfl_xor(best_p, offset, WARP_SIZE);
            if (os > best_s || (os == best_s && oe < best_e)) {
                best_s = os; best_e = oe; best_p = op;
            }
        }
        if ((best_e & (WARP_SIZE - 1)) == lane) {
            const int j = best_e >> 5;
            if (j < n_local) s_reg[j] = -1e30f;
        }
        if (lane == 0) {
            idx_b[k] = best_e;
            w_b[k] = best_p;
            sum_w += best_p;
        }
    }
    if (lane == 0) {
        const float inv = route_scale / (sum_w + norm_eps);
        for (int k = 0; k < top_k; ++k) w_b[k] *= inv;
    }
}

__global__ void moe_gate_up_situ_rocmfp4_q8_batch_kernel(
    const uint8_t* __restrict__ w13_base,
    const BlockQ8* __restrict__ x_blocks, // [B, H/32]
    const int32_t* __restrict__ topk_idx, // [B, top_k]
    BlockQ8* __restrict__ act_q8_out,     // [B, top_k, I/32]
    int32_t top_k,
    int32_t H,
    int32_t I,
    float inv_g, float cap_g, float inv_u, float cap_u)
{
    constexpr int WARPS = 8;
    __shared__ uint4 s_w[WARPS][34];
    __shared__ float s_act[32];

    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int q8_blk = blockIdx.x;
    const int k_slot = blockIdx.y;
    const int b = blockIdx.z;

    const int32_t n_blocks = H / QK_ROCMFP4;
    const BlockQ8* x_b = x_blocks + static_cast<size_t>(b) * n_blocks;
    const int32_t expert = topk_idx[static_cast<size_t>(b) * top_k + k_slot];
    const size_t row_bytes = static_cast<size_t>(n_blocks) * sizeof(BlockRoCmFP4Fast);
    const uint8_t* exp_ptr = w13_base + static_cast<size_t>(expert) * (static_cast<size_t>(2 * I) * row_bytes);

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int local_row = warp_id + r * WARPS;
        const int i_row = q8_blk * 32 + local_row;
        const float g = dot_rocmfp4_q8_warp_single(exp_ptr + static_cast<size_t>(i_row) * row_bytes, x_b, s_w[warp_id], n_blocks, lane_id);
        const float u = dot_rocmfp4_q8_warp_single(exp_ptr + static_cast<size_t>(I + i_row) * row_bytes, x_b, s_w[warp_id], n_blocks, lane_id);
        if (lane_id == 0) s_act[local_row] = softcapped_swiglu_b(g, u, inv_g, cap_g, inv_u, cap_u);
    }
    __syncthreads();

    if (warp_id == 0) {
        const int32_t n_q8_per_exp = I / 32;
        const int32_t out_ib = (b * top_k + k_slot) * n_q8_per_exp + q8_blk;
        detail::quantize_warp_q8(s_act[lane_id], out_ib, lane_id, act_q8_out);
    }
}

__global__ void moe_gate_up_situ_q8_0_q8_batch_kernel(
    const uint8_t* __restrict__ w13_base,
    const BlockQ8* __restrict__ x_blocks,
    const int32_t* __restrict__ topk_idx,
    BlockQ8* __restrict__ act_q8_out,
    int32_t top_k,
    int32_t H,
    int32_t I,
    float inv_g, float cap_g, float inv_u, float cap_u)
{
    constexpr int WARPS = 8;
    __shared__ float s_act[32];

    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int q8_blk = blockIdx.x;
    const int k_slot = blockIdx.y;
    const int b = blockIdx.z;

    const int32_t n_blocks = H / 32;
    const BlockQ8* x_b = x_blocks + static_cast<size_t>(b) * n_blocks;
    const int32_t expert = topk_idx[static_cast<size_t>(b) * top_k + k_slot];
    const size_t row_bytes = static_cast<size_t>(n_blocks) * sizeof(BlockQ8_0);
    const uint8_t* exp_ptr = w13_base + static_cast<size_t>(expert) * (static_cast<size_t>(2 * I) * row_bytes);

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int local_row = warp_id + r * WARPS;
        const int i_row = q8_blk * 32 + local_row;
        const float g = dot_q8_0_q8_warp_single(exp_ptr + static_cast<size_t>(i_row) * row_bytes, x_b, n_blocks, lane_id);
        const float u = dot_q8_0_q8_warp_single(exp_ptr + static_cast<size_t>(I + i_row) * row_bytes, x_b, n_blocks, lane_id);
        if (lane_id == 0) s_act[local_row] = softcapped_swiglu_b(g, u, inv_g, cap_g, inv_u, cap_u);
    }
    __syncthreads();

    if (warp_id == 0) {
        const int32_t n_q8_per_exp = I / 32;
        const int32_t out_ib = (b * top_k + k_slot) * n_q8_per_exp + q8_blk;
        detail::quantize_warp_q8(s_act[lane_id], out_ib, lane_id, act_q8_out);
    }
}

__global__ void moe_down_weighted_rocmfp4_batch_kernel(
    const uint8_t* __restrict__ w2_base,
    const BlockQ8* __restrict__ act_q8,    // [B, top_k, I/32]
    const int32_t* __restrict__ topk_idx,  // [B, top_k]
    const float* __restrict__ topk_weight, // [B, top_k]
    float* __restrict__ out,               // [B, H]
    int32_t top_k,
    int32_t H,
    int32_t I)
{
    __shared__ uint4 s_w[WARPS_PER_BLOCK][34];

    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int h_row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int b = blockIdx.y;
    if (h_row >= H) return;

    const int32_t n_blocks = I / QK_ROCMFP4;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * sizeof(BlockRoCmFP4Fast);
    const size_t expert_stride = static_cast<size_t>(H) * row_bytes;

    const int32_t* idx_b = topk_idx + static_cast<size_t>(b) * top_k;
    const float* w_b = topk_weight + static_cast<size_t>(b) * top_k;
    const BlockQ8* act_b = act_q8 + static_cast<size_t>(b * top_k) * n_blocks;

    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const uint8_t* row_ptr =
            w2_base + static_cast<size_t>(idx_b[k]) * expert_stride +
            static_cast<size_t>(h_row) * row_bytes;
        const float dot = dot_rocmfp4_q8_warp_single(row_ptr, act_b + static_cast<size_t>(k) * n_blocks, s_w[warp_id], n_blocks, lane_id);
        sum = fmaf(w_b[k], dot, sum);
    }
    if (lane_id == 0) out[static_cast<size_t>(b) * H + h_row] = sum;
}

__global__ void moe_down_weighted_q8_0_batch_kernel(
    const uint8_t* __restrict__ w2_base,
    const BlockQ8* __restrict__ act_q8,
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_weight,
    float* __restrict__ out,
    int32_t top_k,
    int32_t H,
    int32_t I)
{
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int h_row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int b = blockIdx.y;
    if (h_row >= H) return;

    const int32_t n_blocks = I / 32;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * sizeof(BlockQ8_0);
    const size_t expert_stride = static_cast<size_t>(H) * row_bytes;

    const int32_t* idx_b = topk_idx + static_cast<size_t>(b) * top_k;
    const float* w_b = topk_weight + static_cast<size_t>(b) * top_k;
    const BlockQ8* act_b = act_q8 + static_cast<size_t>(b * top_k) * n_blocks;

    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const uint8_t* row_ptr =
            w2_base + static_cast<size_t>(idx_b[k]) * expert_stride +
            static_cast<size_t>(h_row) * row_bytes;
        const float dot = dot_q8_0_q8_warp_single(row_ptr, act_b + static_cast<size_t>(k) * n_blocks, n_blocks, lane_id);
        sum = fmaf(w_b[k], dot, sum);
    }
    if (lane_id == 0) out[static_cast<size_t>(b) * H + h_row] = sum;
}

// ============================================================================
// 9. RDNA 4 (gfx1201) INT8 WMMA ROCmFP4 x BlockQ8 Dense GEMM (B % 16 == 0)
//    & Fast Batched F32 Router GEMM
// ============================================================================
#if defined(__HIP_DEVICE_COMPILE__)
using wmma_i32x2 = int32_t __attribute__((ext_vector_type(2)));
using wmma_i32x8 = int32_t __attribute__((ext_vector_type(8)));
#endif

__global__ void gemm_rocmfp4_q8_wmma_b16_kernel(
    const uint8_t* __restrict__ w,
    const BlockQ8* __restrict__ x_q8,
    float* __restrict__ y,
    int32_t M,
    int32_t K)
{
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr int WPB = 4;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x & 31;
    const int m_base = (blockIdx.x * WPB + warp_id) * 16;
    const int b_base = blockIdx.y * 16;
    const int m_self = m_base + (lane_id & 15);
    const int half = lane_id >> 4;
    const int b0 = b_base + (lane_id & 15);
    const int n_blocks = K / QK_ROCMFP4;

    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint8_t* w_row = (m_self < M)
        ? (w + static_cast<size_t>(m_self) * n_blocks * sizeof(BlockRoCmFP4Fast))
        : nullptr;
    const BlockQ8* xb0_base = x_q8 + static_cast<size_t>(b0) * n_blocks;

    for (int ib = 0; ib < n_blocks; ++ib) {
        uint32_t q0 = 0u, q1 = 0u;
        float d_w_self = 0.0f;
        if (w_row != nullptr) {
            const uint8_t* bp = w_row + static_cast<size_t>(ib) * sizeof(BlockRoCmFP4Fast);
            const uint8_t* qp = bp + half * 8;
            q0 = static_cast<uint32_t>(qp[0]) | (static_cast<uint32_t>(qp[1]) << 8)
               | (static_cast<uint32_t>(qp[2]) << 16) | (static_cast<uint32_t>(qp[3]) << 24);
            q1 = static_cast<uint32_t>(qp[4]) | (static_cast<uint32_t>(qp[5]) << 8)
               | (static_cast<uint32_t>(qp[6]) << 16) | (static_cast<uint32_t>(qp[7]) << 24);
            d_w_self = detail::ue4m3_half_finite_to_f32(bp[16]);
        }
        const int2 v0 = detail::decode_rocmfp4_8_nibbles(q0);
        const int2 v1 = detail::decode_rocmfp4_8_nibbles(q1);
        const wmma_i32x2 a_k0 = {v0.x, v1.x};
        const wmma_i32x2 a_k1 = {v0.y, v1.y};

        const BlockQ8& xb0 = xb0_base[ib];
        const int32_t* x0_i32 = reinterpret_cast<const int32_t*>(xb0.qs);
        const wmma_i32x2 b0_k0 = {x0_i32[half * 2 + 0], x0_i32[half * 2 + 1]};
        const wmma_i32x2 b0_k1 = {x0_i32[4 + half * 2 + 0], x0_i32[4 + half * 2 + 1]};

        wmma_i32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_k0, true, b0_k0, c0, false);
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_k1, true, b0_k1, c0, false);

        const float dx0 = xb0.d;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float dw = __shfl(d_w_self, half * 8 + i, WARP_SIZE);
            acc0[i] = fmaf(dw * dx0, static_cast<float>(c0[i]), acc0[i]);
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int gm = m_base + half * 8 + i;
        if (gm < M) {
            y[static_cast<size_t>(b0) * M + gm] = acc0[i];
        }
    }
#endif
}

__global__ void gemm_rocmfp4_q8_wmma_b32_kernel(
    const uint8_t* __restrict__ w,
    const BlockQ8* __restrict__ x_q8,
    float* __restrict__ y,
    int32_t M,
    int32_t K)
{
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr int WPB = 4;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x & 31;
    const int m_base = (blockIdx.x * WPB + warp_id) * 16;
    const int b_base = blockIdx.y * 32;
    const int m_self = m_base + (lane_id & 15);
    const int half = lane_id >> 4;
    const int b0 = b_base + (lane_id & 15);
    const int b1 = b_base + 16 + (lane_id & 15);
    const int n_blocks = K / QK_ROCMFP4;

    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint8_t* w_row = (m_self < M)
        ? (w + static_cast<size_t>(m_self) * n_blocks * sizeof(BlockRoCmFP4Fast))
        : nullptr;
    const BlockQ8* xb0_base = x_q8 + static_cast<size_t>(b0) * n_blocks;
    const BlockQ8* xb1_base = x_q8 + static_cast<size_t>(b1) * n_blocks;

    for (int ib = 0; ib < n_blocks; ++ib) {
        uint32_t q0 = 0u, q1 = 0u;
        float d_w_self = 0.0f;
        if (w_row != nullptr) {
            const uint8_t* bp = w_row + static_cast<size_t>(ib) * sizeof(BlockRoCmFP4Fast);
            const uint8_t* qp = bp + half * 8;
            q0 = static_cast<uint32_t>(qp[0]) | (static_cast<uint32_t>(qp[1]) << 8)
               | (static_cast<uint32_t>(qp[2]) << 16) | (static_cast<uint32_t>(qp[3]) << 24);
            q1 = static_cast<uint32_t>(qp[4]) | (static_cast<uint32_t>(qp[5]) << 8)
               | (static_cast<uint32_t>(qp[6]) << 16) | (static_cast<uint32_t>(qp[7]) << 24);
            d_w_self = detail::ue4m3_half_finite_to_f32(bp[16]);
        }
        const int2 v0 = detail::decode_rocmfp4_8_nibbles(q0);
        const int2 v1 = detail::decode_rocmfp4_8_nibbles(q1);
        const wmma_i32x2 a_k0 = {v0.x, v1.x};
        const wmma_i32x2 a_k1 = {v0.y, v1.y};

        const BlockQ8& xb0 = xb0_base[ib];
        const BlockQ8& xb1 = xb1_base[ib];
        const int32_t* x0_i32 = reinterpret_cast<const int32_t*>(xb0.qs);
        const int32_t* x1_i32 = reinterpret_cast<const int32_t*>(xb1.qs);
        const wmma_i32x2 b0_k0 = {x0_i32[half * 2 + 0], x0_i32[half * 2 + 1]};
        const wmma_i32x2 b0_k1 = {x0_i32[4 + half * 2 + 0], x0_i32[4 + half * 2 + 1]};
        const wmma_i32x2 b1_k0 = {x1_i32[half * 2 + 0], x1_i32[half * 2 + 1]};
        const wmma_i32x2 b1_k1 = {x1_i32[4 + half * 2 + 0], x1_i32[4 + half * 2 + 1]};

        wmma_i32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_i32x8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_k0, true, b0_k0, c0, false);
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_k1, true, b0_k1, c0, false);
        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_k0, true, b1_k0, c1, false);
        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_k1, true, b1_k1, c1, false);

        const float dx0 = xb0.d;
        const float dx1 = xb1.d;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float dw = __shfl(d_w_self, half * 8 + i, WARP_SIZE);
            acc0[i] = fmaf(dw * dx0, static_cast<float>(c0[i]), acc0[i]);
            acc1[i] = fmaf(dw * dx1, static_cast<float>(c1[i]), acc1[i]);
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int gm = m_base + half * 8 + i;
        if (gm < M) {
            y[static_cast<size_t>(b0) * M + gm] = acc0[i];
            y[static_cast<size_t>(b1) * M + gm] = acc1[i];
        }
    }
#endif
}

__global__ void gemm_rocmfp4_q8_wmma_b64_kernel(
    const uint8_t* __restrict__ w,
    const BlockQ8* __restrict__ x_q8,
    float* __restrict__ y,
    int32_t M,
    int32_t K)
{
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr int WPB = 4;
    constexpr int B_TILES = 4; // 64 tokens per block (4 x 16 WMMA weight amortization)
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x & 31;
    const int m_base = (blockIdx.x * WPB + warp_id) * 16;
    const int b_base = blockIdx.y * 64;
    const int m_self = m_base + (lane_id & 15);
    const int half = lane_id >> 4;
    const int n_blocks = K / QK_ROCMFP4;

    float acc[B_TILES][8];
#pragma unroll
    for (int t = 0; t < B_TILES; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;
    }

    __shared__ uint32_t s_w_all[WPB][16 * 17]; // 4 warps x 16 rows x 68B (4 blocks/row) = 4,352 B
    uint32_t* s_w = s_w_all[warp_id];
    const size_t row_bytes = static_cast<size_t>(n_blocks) * sizeof(BlockRoCmFP4Fast);
    const int ld_r = lane_id >> 4;
    const int ld_c = lane_id & 15;

    for (int ib_base = 0; ib_base < n_blocks; ib_base += 4) {
        const size_t chunk_off = static_cast<size_t>(ib_base) * sizeof(BlockRoCmFP4Fast);
#pragma unroll 1
        for (int r0 = 0; r0 < 16; r0 += 2) {
            const int r = r0 + ld_r;
            const int gm = m_base + r;
            if (gm < M) {
                const uint32_t* src = reinterpret_cast<const uint32_t*>(w + static_cast<size_t>(gm) * row_bytes + chunk_off);
                s_w[r * 17 + ld_c] = src[ld_c];
            } else {
                s_w[r * 17 + ld_c] = 0u;
            }
        }
        if (lane_id < 16) {
            const int gm = m_base + lane_id;
            if (gm < M) {
                const uint32_t* src = reinterpret_cast<const uint32_t*>(w + static_cast<size_t>(gm) * row_bytes + chunk_off);
                s_w[lane_id * 17 + 16] = src[16];
            } else {
                s_w[lane_id * 17 + 16] = 0u;
            }
        }
        __asm__ __volatile__("" ::: "memory");

        const uint8_t* s_row = reinterpret_cast<const uint8_t*>(s_w + (lane_id & 15) * 17);
#pragma unroll 1
        for (int k = 0; k < 4; ++k) {
            const int ib = ib_base + k;
            const uint8_t* bp = s_row + k * sizeof(BlockRoCmFP4Fast);
            uint32_t q0, q1;
            std::memcpy(&q0, bp + half * 8, 4);
            std::memcpy(&q1, bp + half * 8 + 4, 4);
            const float d_w_self = detail::ue4m3_half_finite_to_f32(bp[16]);

            const int2 v0 = detail::decode_rocmfp4_8_nibbles(q0);
            const int2 v1 = detail::decode_rocmfp4_8_nibbles(q1);
            const wmma_i32x2 a_k0 = {v0.x, v1.x};
            const wmma_i32x2 a_k1 = {v0.y, v1.y};

            float dw[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dw[i] = __shfl(d_w_self, half * 8 + i, WARP_SIZE);
            }

#pragma unroll
            for (int t = 0; t < B_TILES; ++t) {
                const int bt = b_base + t * 16 + (lane_id & 15);
                const BlockQ8& xb = x_q8[static_cast<size_t>(bt) * n_blocks + ib];
                const int32_t* x_i32 = reinterpret_cast<const int32_t*>(xb.qs);
                const wmma_i32x2 b_k0 = {x_i32[half * 2 + 0], x_i32[half * 2 + 1]};
                const wmma_i32x2 b_k1 = {x_i32[4 + half * 2 + 0], x_i32[4 + half * 2 + 1]};
                const float dx = xb.d;

                wmma_i32x8 c = {0, 0, 0, 0, 0, 0, 0, 0};
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_k0, true, b_k0, c, false);
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_k1, true, b_k1, c, false);

#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[t][i] = fmaf(dw[i] * dx, static_cast<float>(c[i]), acc[t][i]);
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < B_TILES; ++t) {
        const int bt = b_base + t * 16 + (lane_id & 15);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gm = m_base + half * 8 + i;
            if (gm < M) {
                y[static_cast<size_t>(bt) * M + gm] = acc[t][i];
            }
        }
    }
#endif
}

__global__ void gemm_rocmfp4_fp8_wmma_b32_kernel(
    const uint8_t* __restrict__ w,
    const BlockQ8* __restrict__ x_fp8,
    float* __restrict__ y,
    int32_t M,
    int32_t K)
{
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr int WPB = 4;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x & 31;
    const int m_base = (blockIdx.x * WPB + warp_id) * 16;
    const int b_base = blockIdx.y * 32;
    const int half = lane_id >> 4;
    const int b0 = b_base + (lane_id & 15);
    const int b1 = b_base + 16 + (lane_id & 15);
    const int n_blocks = K / QK_ROCMFP4;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * sizeof(BlockRoCmFP4Fast);

    __shared__ uint32_t s_w_all[WPB][16 * 17];
    uint32_t* s_w = s_w_all[warp_id];
    const int r_sub = lane_id >> 2; // 0..7 (8 rows per pass)
    const int c4 = lane_id & 3;     // 0..3 (4 x uint4 = 64B coalesced per row)

    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const BlockQ8* xb0_base = x_fp8 + static_cast<size_t>(b0) * n_blocks;
    const BlockQ8* xb1_base = x_fp8 + static_cast<size_t>(b1) * n_blocks;

    for (int ib_base = 0; ib_base < n_blocks; ib_base += 4) {
        const size_t chunk_off = static_cast<size_t>(ib_base) * sizeof(BlockRoCmFP4Fast);
#pragma unroll
        for (int r0 = 0; r0 < 16; r0 += 8) {
            const int r = r0 + r_sub;
            const int gm = m_base + r;
            uint4 v = {0u, 0u, 0u, 0u};
            if (gm < M) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(gm) * row_bytes + chunk_off);
                v = src4[c4];
            }
            s_w[r * 17 + c4 * 4 + 0] = v.x;
            s_w[r * 17 + c4 * 4 + 1] = v.y;
            s_w[r * 17 + c4 * 4 + 2] = v.z;
            s_w[r * 17 + c4 * 4 + 3] = v.w;
        }
        if (lane_id < 16) {
            const int gm = m_base + lane_id;
            s_w[lane_id * 17 + 16] = (gm < M)
                ? reinterpret_cast<const uint32_t*>(w + static_cast<size_t>(gm) * row_bytes + chunk_off)[16]
                : 0u;
        }
        __asm__ __volatile__("" ::: "memory");

        const uint8_t* s_row = reinterpret_cast<const uint8_t*>(s_w + (lane_id & 15) * 17);
#pragma unroll 1
        for (int k = 0; k < 4; ++k) {
            const int ib = ib_base + k;
            const uint8_t* bp = s_row + k * sizeof(BlockRoCmFP4Fast);
            uint32_t q0, q1;
            std::memcpy(&q0, bp + half * 8, 4);
            std::memcpy(&q1, bp + half * 8 + 4, 4);
            const float d_w_self = detail::ue4m3_half_finite_to_f32(bp[16]);
            const int2 v0 = detail::decode_rocmfp4_8_nibbles_fp8(q0);
            const int2 v1 = detail::decode_rocmfp4_8_nibbles_fp8(q1);
            const wmma_i32x2 a_k0 = {v0.x, v1.x};
            const wmma_i32x2 a_k1 = {v0.y, v1.y};

            const BlockQ8& xb0 = xb0_base[ib];
            const BlockQ8& xb1 = xb1_base[ib];
            const int32_t* x0_i32 = reinterpret_cast<const int32_t*>(xb0.qs);
            const int32_t* x1_i32 = reinterpret_cast<const int32_t*>(xb1.qs);
            const wmma_i32x2 b0_k0 = {x0_i32[half * 2 + 0], x0_i32[half * 2 + 1]};
            const wmma_i32x2 b0_k1 = {x0_i32[4 + half * 2 + 0], x0_i32[4 + half * 2 + 1]};
            const wmma_i32x2 b1_k0 = {x1_i32[half * 2 + 0], x1_i32[half * 2 + 1]};
            const wmma_i32x2 b1_k1 = {x1_i32[4 + half * 2 + 0], x1_i32[4 + half * 2 + 1]};
            const float dx0 = xb0.d;
            const float dx1 = xb1.d;

            wmma_f32x8 c0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            wmma_f32x8 c1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_k0, b0_k0, c0);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_k1, b0_k1, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_k0, b1_k0, c1);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_k1, b1_k1, c1);

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float dw = __shfl(d_w_self, half * 8 + i, WARP_SIZE);
                acc0[i] = fmaf(dw * dx0, c0[i], acc0[i]);
                acc1[i] = fmaf(dw * dx1, c1[i], acc1[i]);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int gm = m_base + half * 8 + i;
        if (gm < M) {
            y[static_cast<size_t>(b0) * M + gm] = acc0[i];
            y[static_cast<size_t>(b1) * M + gm] = acc1[i];
        }
    }
#endif
}

__global__ void gemm_rocmfp4_fp8_wmma_b64_kernel(
    const uint8_t* __restrict__ w,
    const BlockQ8* __restrict__ x_fp8,
    float* __restrict__ y,
    int32_t M,
    int32_t K)
{
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr int WPB = 4;
    constexpr int B_TILES = 4;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x & 31;
    const int m_base = (blockIdx.x * WPB + warp_id) * 16;
    const int b_base = blockIdx.y * 64;
    const int m_self = m_base + (lane_id & 15);
    const int half = lane_id >> 4;
    const int n_blocks = K / QK_ROCMFP4;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * sizeof(BlockRoCmFP4Fast);

    float acc[B_TILES][8];
#pragma unroll
    for (int t = 0; t < B_TILES; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;
    }

    const uint8_t* w_row = (m_self < M)
        ? (w + static_cast<size_t>(m_self) * row_bytes)
        : nullptr;

    for (int ib = 0; ib < n_blocks; ++ib) {
        uint32_t q0 = 0u, q1 = 0u;
        float d_w_self = 0.0f;
        if (w_row != nullptr) {
            const uint8_t* bp = w_row + static_cast<size_t>(ib) * sizeof(BlockRoCmFP4Fast);
            uint64_t q01;
            std::memcpy(&q01, bp + half * 8, 8);
            q0 = static_cast<uint32_t>(q01 & 0xFFFFFFFFu);
            q1 = static_cast<uint32_t>(q01 >> 32);
            d_w_self = detail::ue4m3_half_finite_to_f32(bp[16]);
        }
        const int2 v0 = detail::decode_rocmfp4_8_nibbles_fp8(q0);
        const int2 v1 = detail::decode_rocmfp4_8_nibbles_fp8(q1);
        const wmma_i32x2 a_k0 = {v0.x, v1.x};
        const wmma_i32x2 a_k1 = {v0.y, v1.y};

        float dw[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dw[i] = __shfl(d_w_self, half * 8 + i, WARP_SIZE);
        }

#pragma unroll
        for (int t = 0; t < B_TILES; ++t) {
            const int bt = b_base + t * 16 + (lane_id & 15);
            const BlockQ8& xb = x_fp8[static_cast<size_t>(bt) * n_blocks + ib];
            const int32_t* x_i32 = reinterpret_cast<const int32_t*>(xb.qs);
            const wmma_i32x2 b_k0 = {x_i32[half * 2 + 0], x_i32[half * 2 + 1]};
            const wmma_i32x2 b_k1 = {x_i32[4 + half * 2 + 0], x_i32[4 + half * 2 + 1]};
            const float dx = xb.d;

            wmma_f32x8 c = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_k0, b_k0, c);
            c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_k1, b_k1, c);

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[t][i] = fmaf(dw[i] * dx, c[i], acc[t][i]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < B_TILES; ++t) {
        const int bt = b_base + t * 16 + (lane_id & 15);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gm = m_base + half * 8 + i;
            if (gm < M) {
                y[static_cast<size_t>(bt) * M + gm] = acc[t][i];
            }
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// Phase 2 (②): RDNA 4 (gfx1201) Tiled FP8 WMMA Prefill GEMM (BK = 64 = 2x32)
//   - Cooperative LDS staging (<= 18.1 KiB, well under 32 KiB occupancy cliff)
//   - Zero-padding XOR swizzle: phys_c16 = (2*blk + half) ^ ((row >> 1) & 3)
//   - 100% Wide-K ds_load_b128 + 0-ULP v_perm_b32 FP8 decode ONCE per WG
//   - Exact 32-element block tmp_acc rescaling (preserves UE4M3 3-bit mantissa)
//   - Register-prefetched VMEM overlapped with WMMA waves
//   - A = activation [B, K], B = weight [M, K], C = y [B, M] (coalesced store)
// ---------------------------------------------------------------------------
template <int BM, int BN, int WM, int WN>
__global__ __attribute__((amdgpu_flat_work_group_size(WM * WN * 32, WM * WN * 32)))
__attribute__((amdgpu_waves_per_eu(6, 10)))
void gemm_rocmfp4_fp8_wmma_tiled_kernel(
    const uint8_t* __restrict__ w,
    const BlockQ8* __restrict__ x_fp8,
    float* __restrict__ y,
    int32_t M,
    int32_t K)
{
#if defined(__gfx1201__) || defined(__gfx1200__)
    constexpr int THREADS = WM * WN * 32;
    constexpr int TM = BM / (16 * WM);
    constexpr int TN = BN / (16 * WN);
    constexpr int BK_BLKS = 2; // BK = 64 = 2 x 32-element blocks
    constexpr int A_ITERS = (BM * BK_BLKS + THREADS - 1) / THREADS;
    constexpr int B_ITERS = (BN * BK_BLKS + THREADS - 1) / THREADS;

    static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0, "Tile dims must divide cleanly");

    __shared__ alignas(16) uint4 s_a[BM][4];
    __shared__ alignas(16) uint4 s_b[BN][4];
    __shared__ float s_da[2][BM + 4];
    __shared__ float s_db[2][BN + 4];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int sub = lane & 15;
    const int half = lane >> 4;
    const int wm = warp_id / WN;
    const int wn = warp_id % WN;

    const int b_base = blockIdx.y * BM;
    const int m_base = blockIdx.x * BN;
    const int n_blocks = K / QK_ROCMFP4;
    const int n_tiles_k = n_blocks / BK_BLKS; // requires K % 64 == 0
    const size_t w_row_bytes = static_cast<size_t>(n_blocks) * sizeof(BlockRoCmFP4Fast);

    // Precompute per-thread global base pointers for A (activation) and B (weight)
    const BlockQ8* a_ptr[A_ITERS];
    int a_row_l[A_ITERS], a_blk_l[A_ITERS];
    bool a_valid[A_ITERS];
#pragma unroll
    for (int it = 0; it < A_ITERS; ++it) {
        const int idx = tid + it * THREADS;
        const int r = idx >> 1;
        const int blk = idx & 1;
        a_row_l[it] = r;
        a_blk_l[it] = blk;
        a_valid[it] = (r < BM);
        const int gb = b_base + ((r < BM) ? r : 0);
        a_ptr[it] = x_fp8 + static_cast<size_t>(gb) * n_blocks + blk;
    }

    const uint8_t* b_ptr[B_ITERS];
    int b_row_l[B_ITERS], b_blk_l[B_ITERS];
    bool b_valid[B_ITERS];
#pragma unroll
    for (int it = 0; it < B_ITERS; ++it) {
        const int idx = tid + it * THREADS;
        const int r = idx >> 1;
        const int blk = idx & 1;
        b_row_l[it] = r;
        b_blk_l[it] = blk;
        const int gm = m_base + r;
        b_valid[it] = (r < BN) && (gm < M);
        b_ptr[it] = b_valid[it]
            ? (w + static_cast<size_t>(gm) * w_row_bytes + static_cast<size_t>(blk) * sizeof(BlockRoCmFP4Fast))
            : nullptr;
    }

    // Main FP32 accumulators: TM * TN * 8 VGPRs
    float acc[TM][TN][8];
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
#pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[tm][tn][i] = 0.0f;
        }
    }

    // Register prefetch storage for next K-tile
    detail::u32x4_align4 pa_lo[A_ITERS], pa_hi[A_ITERS];
    float pa_d[A_ITERS];
    uint32_t pb_q0[B_ITERS], pb_q1[B_ITERS], pb_q2[B_ITERS], pb_q3[B_ITERS];
    uint8_t pb_e[B_ITERS];

    auto prefetch_tile = [&](int kt) {
        const size_t ib_off = static_cast<size_t>(kt) * BK_BLKS;
#pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            if (a_valid[it]) {
                const BlockQ8& xb = a_ptr[it][ib_off];
                const auto* xv = reinterpret_cast<const detail::u32x4_align4*>(xb.qs);
                pa_lo[it] = xv[0];
                pa_hi[it] = xv[1];
                pa_d[it] = xb.d;
            } else {
                pa_lo[it] = {0u, 0u, 0u, 0u};
                pa_hi[it] = {0u, 0u, 0u, 0u};
                pa_d[it] = 0.0f;
            }
        }
        const size_t w_byte_off = ib_off * sizeof(BlockRoCmFP4Fast);
#pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            if (b_valid[it]) {
                const uint8_t* bp = b_ptr[it] + w_byte_off;
                std::memcpy(&pb_q0[it], bp + 0, 4);
                std::memcpy(&pb_q1[it], bp + 4, 4);
                std::memcpy(&pb_q2[it], bp + 8, 4);
                std::memcpy(&pb_q3[it], bp + 12, 4);
                pb_e[it] = bp[16];
            } else {
                pb_q0[it] = pb_q1[it] = pb_q2[it] = pb_q3[it] = 0u;
                pb_e[it] = 0u;
            }
        }
    };

    auto store_tile_to_lds = [&]() {
#pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            if (a_valid[it]) {
                const int r = a_row_l[it];
                const int blk = a_blk_l[it];
                const int swz = (r >> 1) & 3;
                const detail::u32x4_align4 lo = pa_lo[it];
                const detail::u32x4_align4 hi = pa_hi[it];
                s_a[r][(2 * blk + 0) ^ swz] = make_uint4(lo.x, lo.y, hi.x, hi.y);
                s_a[r][(2 * blk + 1) ^ swz] = make_uint4(lo.z, lo.w, hi.z, hi.w);
                s_da[blk][r] = pa_d[it];
            }
        }
#pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            if (b_row_l[it] < BN) {
                const int r = b_row_l[it];
                const int blk = b_blk_l[it];
                const int swz = (r >> 1) & 3;
                if (b_valid[it]) {
                    const int2 v0 = detail::decode_rocmfp4_8_nibbles_fp8(pb_q0[it]);
                    const int2 v1 = detail::decode_rocmfp4_8_nibbles_fp8(pb_q1[it]);
                    const int2 v2 = detail::decode_rocmfp4_8_nibbles_fp8(pb_q2[it]);
                    const int2 v3 = detail::decode_rocmfp4_8_nibbles_fp8(pb_q3[it]);
                    s_b[r][(2 * blk + 0) ^ swz] = make_uint4(
                        static_cast<uint32_t>(v0.x), static_cast<uint32_t>(v1.x),
                        static_cast<uint32_t>(v0.y), static_cast<uint32_t>(v1.y));
                    s_b[r][(2 * blk + 1) ^ swz] = make_uint4(
                        static_cast<uint32_t>(v2.x), static_cast<uint32_t>(v3.x),
                        static_cast<uint32_t>(v2.y), static_cast<uint32_t>(v3.y));
                    s_db[blk][r] = detail::ue4m3_half_finite_to_f32(pb_e[it]);
                } else {
                    s_b[r][(2 * blk + 0) ^ swz] = make_uint4(0u, 0u, 0u, 0u);
                    s_b[r][(2 * blk + 1) ^ swz] = make_uint4(0u, 0u, 0u, 0u);
                    s_db[blk][r] = 0.0f;
                }
            }
        }
    };

    // Prologue: load K-tile 0 into LDS
    if (n_tiles_k > 0) {
        prefetch_tile(0);
        store_tile_to_lds();
        __syncthreads();
    }

    for (int kt = 0; kt < n_tiles_k; ++kt) {
        if (kt + 1 < n_tiles_k) {
            prefetch_tile(kt + 1);
        }

        __builtin_amdgcn_s_setprio(1);
#pragma unroll 1
        for (int blk = 0; blk < BK_BLKS; ++blk) {
            // Stream tm/tn tiles with 2-tile tmp_acc ping-pong (keeps VGPRs ~130-168, 0 spills!)
#pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
                const int a_row = (wm * TM + tm) * 16 + sub;
                const uint4 ua = s_a[a_row][(2 * blk + half) ^ ((a_row >> 1) & 3)];
                const wmma_i32x2 a0 = {static_cast<int32_t>(ua.x), static_cast<int32_t>(ua.y)};
                const wmma_i32x2 a1 = {static_cast<int32_t>(ua.z), static_cast<int32_t>(ua.w)};
                const int da_base = (wm * TM + tm) * 16 + half * 8;
                float da[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    da[i] = s_da[blk][da_base + i];
                }

#pragma unroll
                for (int tn = 0; tn < TN; tn += 2) {
                    if constexpr (TN >= 2) {
                        const int b_row0 = (wn * TN + tn) * 16 + sub;
                        const int b_row1 = (wn * TN + tn + 1) * 16 + sub;
                        const uint4 ub0 = s_b[b_row0][(2 * blk + half) ^ ((b_row0 >> 1) & 3)];
                        const uint4 ub1 = s_b[b_row1][(2 * blk + half) ^ ((b_row1 >> 1) & 3)];
                        const wmma_i32x2 b0_k0 = {static_cast<int32_t>(ub0.x), static_cast<int32_t>(ub0.y)};
                        const wmma_i32x2 b0_k1 = {static_cast<int32_t>(ub0.z), static_cast<int32_t>(ub0.w)};
                        const wmma_i32x2 b1_k0 = {static_cast<int32_t>(ub1.x), static_cast<int32_t>(ub1.y)};
                        const wmma_i32x2 b1_k1 = {static_cast<int32_t>(ub1.z), static_cast<int32_t>(ub1.w)};
                        const float db0 = s_db[blk][b_row0];
                        const float db1 = s_db[blk][b_row1];

                        wmma_f32x8 c0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                        wmma_f32x8 c1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                        c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0_k0, c0);
                        c1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b1_k0, c1);
                        c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0_k1, c0);
                        c1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1_k1, c1);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc[tm][tn][i]     = fmaf(da[i] * db0, c0[i], acc[tm][tn][i]);
                            acc[tm][tn + 1][i] = fmaf(da[i] * db1, c1[i], acc[tm][tn + 1][i]);
                        }
                    }
                }
                if constexpr ((TN & 1) != 0) {
                    constexpr int tn = TN - 1;
                    const int b_row0 = (wn * TN + tn) * 16 + sub;
                    const uint4 ub0 = s_b[b_row0][(2 * blk + half) ^ ((b_row0 >> 1) & 3)];
                    const wmma_i32x2 b0_k0 = {static_cast<int32_t>(ub0.x), static_cast<int32_t>(ub0.y)};
                    const wmma_i32x2 b0_k1 = {static_cast<int32_t>(ub0.z), static_cast<int32_t>(ub0.w)};
                    const float db0 = s_db[blk][b_row0];
                    wmma_f32x8 c0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0_k0, c0);
                    c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0_k1, c0);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[tm][tn][i] = fmaf(da[i] * db0, c0[i], acc[tm][tn][i]);
                    }
                }
            }
        }
        __builtin_amdgcn_s_setprio(0);

        if (kt + 1 < n_tiles_k) {
            __syncthreads();
            store_tile_to_lds();
            __syncthreads();
        }
    }

    // Coalesced epilogue store: sub=0..15 writes 16 contiguous columns M in row b_out
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        const int b_row0 = b_base + (wm * TM + tm) * 16 + half * 8;
#pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
            const int m_out = m_base + (wn * TN + tn) * 16 + sub;
            if (m_out < M) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    y[static_cast<size_t>(b_row0 + i) * M + m_out] = acc[tm][tn][i];
                }
            }
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// Phase 3 (③): WPERM Tiled FP8 WMMA Prefill GEMM — B-side LDS COMPLETELY BYPASSED
//   - LDS holds ONLY activation A (s_a + s_da):
//       BM=128 -> 9,248 B (9.03 KiB), BM=64 -> 4,640 B (4.53 KiB), BM=32 -> 2,336 B (2.28 KiB)
//   - Each warp loads its TN weight tiles straight from qs_wperm / sc_wperm via SADDR
//     + uint32_t offsets + register prefetch + 0-ULP v_perm_b32 FP8 decode
// ---------------------------------------------------------------------------
template <int BM, int BN, int WM, int WN>
__device__ __forceinline__ void gemm_rocmfp4_wperm_fp8_wmma_tiled_body(
    const uint8_t* __restrict__ w_wperm,
    const BlockQ8* __restrict__ x_fp8,
    float* __restrict__ y,
    int32_t M,
    int32_t K,
    int32_t m_base,
    int32_t b_base)
{
#if defined(__gfx1201__) || defined(__gfx1200__)
    constexpr int THREADS = WM * WN * 32;
    constexpr int TM = BM / (16 * WM);
    constexpr int TN = BN / (16 * WN);
    constexpr int BK_BLKS = 2; // BK = 64 = 2 x 32-element blocks
    constexpr int A_ITERS = (BM * BK_BLKS + THREADS - 1) / THREADS;

    static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0, "Tile dims must divide cleanly");

    __shared__ alignas(16) uint4 s_a[BM][4];
    __shared__ float s_da[2][BM + 4];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int sub = lane & 15;
    const int half = lane >> 4;
    const int wm = warp_id / WN;
    const int wn = warp_id % WN;

    const int n_blocks = K / QK_ROCMFP4;
    const int n_pairs = n_blocks >> 1; // BK = 64
    const int n_tiles_m = M >> 4;

    // Precompute per-thread global pointers for A (activation)
    const BlockQ8* a_ptr[A_ITERS];
    int a_row_l[A_ITERS], a_blk_l[A_ITERS];
    bool a_valid[A_ITERS];
#pragma unroll
    for (int it = 0; it < A_ITERS; ++it) {
        const int idx = tid + it * THREADS;
        const int r = idx >> 1;
        const int blk = idx & 1;
        a_row_l[it] = r;
        a_blk_l[it] = blk;
        a_valid[it] = (r < BM);
        const int gb = b_base + ((r < BM) ? r : 0);
        a_ptr[it] = x_fp8 + static_cast<size_t>(gb) * n_blocks + blk;
    }

    // Precompute per-warp SADDR pointers for Interleaved 544B WPERM weight tiles [TN]
    const uint8_t* w_tile_base[TN];
    bool w_valid[TN];
#pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
        const int mt = (m_base >> 4) + wn * TN + tn;
        w_valid[tn] = (mt < n_tiles_m);
        const int mt_safe = w_valid[tn] ? mt : 0;
        w_tile_base[tn] = detail::hoist_saddr_ptr(
            w_wperm + static_cast<size_t>(mt_safe) * n_pairs * 544);
    }

    float acc[TM][TN][8];
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
#pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[tm][tn][i] = 0.0f;
        }
    }

    // Register prefetch for A (to LDS) and B (direct to WMMA, zero LDS!)
    detail::u32x4_align4 pa_lo[A_ITERS], pa_hi[A_ITERS];
    float pa_d[A_ITERS];
    uint4 bw_cur[TN], bw_nxt[TN];
    uint8_t bs0_cur[TN], bs1_cur[TN], bs0_nxt[TN], bs1_nxt[TN];

    auto prefetch_a = [&](int kp) {
        const size_t ib_off = static_cast<size_t>(kp) * BK_BLKS;
#pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            if (a_valid[it]) {
                const BlockQ8& xb = a_ptr[it][ib_off];
                const auto* xv = reinterpret_cast<const detail::u32x4_align4*>(xb.qs);
                pa_lo[it] = xv[0];
                pa_hi[it] = xv[1];
                pa_d[it] = xb.d;
            } else {
                pa_lo[it] = {0u, 0u, 0u, 0u};
                pa_hi[it] = {0u, 0u, 0u, 0u};
                pa_d[it] = 0.0f;
            }
        }
    };

    auto prefetch_b = [&](int kp, uint4 (&bw)[TN], uint8_t (&bs0)[TN], uint8_t (&bs1)[TN]) {
        const uint32_t off = static_cast<uint32_t>(kp) * 544u;
#pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
            if (w_valid[tn]) {
                bw[tn] = *reinterpret_cast<const uint4*>(w_tile_base[tn] + off + lane * 16);
                bs0[tn] = w_tile_base[tn][off + 512u + sub];
                bs1[tn] = w_tile_base[tn][off + 528u + sub];
            } else {
                bw[tn] = {0u, 0u, 0u, 0u};
                bs0[tn] = 0u;
                bs1[tn] = 0u;
            }
        }
    };

    auto store_a_to_lds = [&]() {
#pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            if (a_valid[it]) {
                const int r = a_row_l[it];
                const int blk = a_blk_l[it];
                const int swz = (r >> 1) & 3;
                const detail::u32x4_align4 lo = pa_lo[it];
                const detail::u32x4_align4 hi = pa_hi[it];
                s_a[r][(2 * blk + 0) ^ swz] = make_uint4(lo.x, lo.y, hi.x, hi.y);
                s_a[r][(2 * blk + 1) ^ swz] = make_uint4(lo.z, lo.w, hi.z, hi.w);
                s_da[blk][r] = pa_d[it];
            }
        }
    };

    if (n_pairs > 0) {
        prefetch_a(0);
        prefetch_b(0, bw_cur, bs0_cur, bs1_cur);
        store_a_to_lds();
        __syncthreads();
    }

    for (int kp = 0; kp < n_pairs; ++kp) {
        if (kp + 1 < n_pairs) {
            prefetch_a(kp + 1);
            prefetch_b(kp + 1, bw_nxt, bs0_nxt, bs1_nxt);
        }

        __builtin_amdgcn_s_setprio(1);
#pragma unroll 1
        for (int blk = 0; blk < BK_BLKS; ++blk) {
#pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
                const int a_row = (wm * TM + tm) * 16 + sub;
                const uint4 ua = s_a[a_row][(2 * blk + half) ^ ((a_row >> 1) & 3)];
                const wmma_i32x2 a0 = {static_cast<int32_t>(ua.x), static_cast<int32_t>(ua.y)};
                const wmma_i32x2 a1 = {static_cast<int32_t>(ua.z), static_cast<int32_t>(ua.w)};
                const int da_base = (wm * TM + tm) * 16 + half * 8;
                float da[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    da[i] = s_da[blk][da_base + i];
                }

#pragma unroll
                for (int tn = 0; tn < TN; tn += 2) {
                    if constexpr (TN >= 2) {
                        const uint32_t b0_q0 = (blk == 0) ? bw_cur[tn].x : bw_cur[tn].z;
                        const uint32_t b0_q1 = (blk == 0) ? bw_cur[tn].y : bw_cur[tn].w;
                        const uint32_t b1_q0 = (blk == 0) ? bw_cur[tn + 1].x : bw_cur[tn + 1].z;
                        const uint32_t b1_q1 = (blk == 0) ? bw_cur[tn + 1].y : bw_cur[tn + 1].w;

                        const int2 b0_v0 = detail::decode_rocmfp4_8_nibbles_fp8(b0_q0);
                        const int2 b0_v1 = detail::decode_rocmfp4_8_nibbles_fp8(b0_q1);
                        const int2 b1_v0 = detail::decode_rocmfp4_8_nibbles_fp8(b1_q0);
                        const int2 b1_v1 = detail::decode_rocmfp4_8_nibbles_fp8(b1_q1);

                        const wmma_i32x2 b0_k0 = {b0_v0.x, b0_v1.x};
                        const wmma_i32x2 b0_k1 = {b0_v0.y, b0_v1.y};
                        const wmma_i32x2 b1_k0 = {b1_v0.x, b1_v1.x};
                        const wmma_i32x2 b1_k1 = {b1_v0.y, b1_v1.y};

                        const float db0 = detail::ue4m3_half_finite_to_f32((blk == 0) ? bs0_cur[tn] : bs1_cur[tn]);
                        const float db1 = detail::ue4m3_half_finite_to_f32((blk == 0) ? bs0_cur[tn + 1] : bs1_cur[tn + 1]);

                        wmma_f32x8 c0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                        wmma_f32x8 c1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                        c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0_k0, c0);
                        c1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b1_k0, c1);
                        c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0_k1, c0);
                        c1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1_k1, c1);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc[tm][tn][i]     = fmaf(da[i] * db0, c0[i], acc[tm][tn][i]);
                            acc[tm][tn + 1][i] = fmaf(da[i] * db1, c1[i], acc[tm][tn + 1][i]);
                        }
                    }
                }
                if constexpr ((TN & 1) != 0) {
                    constexpr int tn = TN - 1;
                    const uint32_t b0_q0 = (blk == 0) ? bw_cur[tn].x : bw_cur[tn].z;
                    const uint32_t b0_q1 = (blk == 0) ? bw_cur[tn].y : bw_cur[tn].w;
                    const int2 b0_v0 = detail::decode_rocmfp4_8_nibbles_fp8(b0_q0);
                    const int2 b0_v1 = detail::decode_rocmfp4_8_nibbles_fp8(b0_q1);
                    const wmma_i32x2 b0_k0 = {b0_v0.x, b0_v1.x};
                    const wmma_i32x2 b0_k1 = {b0_v0.y, b0_v1.y};
                    const float db0 = detail::ue4m3_half_finite_to_f32((blk == 0) ? bs0_cur[tn] : bs1_cur[tn]);
                    wmma_f32x8 c0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0_k0, c0);
                    c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0_k1, c0);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[tm][tn][i] = fmaf(da[i] * db0, c0[i], acc[tm][tn][i]);
                    }
                }
            }
        }
        __builtin_amdgcn_s_setprio(0);

        if (kp + 1 < n_pairs) {
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                bw_cur[tn] = bw_nxt[tn];
                bs0_cur[tn] = bs0_nxt[tn];
                bs1_cur[tn] = bs1_nxt[tn];
            }
            __syncthreads();
            store_a_to_lds();
            __syncthreads();
        }
    }

    // Coalesced epilogue store: sub=0..15 writes 16 contiguous columns M in row b_out
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        const int b_row0 = b_base + (wm * TM + tm) * 16 + half * 8;
#pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
            const int m_out = m_base + (wn * TN + tn) * 16 + sub;
            if (m_out < M) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    y[static_cast<size_t>(b_row0 + i) * M + m_out] = acc[tm][tn][i];
                }
            }
        }
    }
#endif
}

template <int BM, int BN, int WM, int WN>
__global__ __attribute__((amdgpu_flat_work_group_size(WM * WN * 32, WM * WN * 32)))
__attribute__((amdgpu_waves_per_eu(6, 10)))
void gemm_rocmfp4_wperm_fp8_wmma_tiled_kernel(
    const uint8_t* __restrict__ w_wperm,
    const BlockQ8* __restrict__ x_fp8,
    float* __restrict__ y,
    int32_t M,
    int32_t K)
{
    gemm_rocmfp4_wperm_fp8_wmma_tiled_body<BM, BN, WM, WN>(
        w_wperm, x_fp8, y, M, K, blockIdx.x * BN, blockIdx.y * BM);
}

template <int BM, int BN, int WM, int WN, int N_MATS>
__global__ __attribute__((amdgpu_flat_work_group_size(WM * WN * 32, WM * WN * 32)))
__attribute__((amdgpu_waves_per_eu(6, 10)))
void gemm_rocmfp4_wperm_fp8_wmma_tiled_multi_kernel(
    const uint8_t* __restrict__ w0, float* __restrict__ y0, int32_t M0,
    const uint8_t* __restrict__ w1, float* __restrict__ y1, int32_t M1,
    const uint8_t* __restrict__ w2, float* __restrict__ y2, int32_t M2,
    const uint8_t* __restrict__ w3, float* __restrict__ y3, int32_t M3,
    const BlockQ8* __restrict__ x_fp8,
    int32_t K)
{
    const int32_t b_base = blockIdx.y * BM;
    int32_t tx = blockIdx.x;
    const int32_t g0 = M0 / BN;
    if (tx < g0) {
        gemm_rocmfp4_wperm_fp8_wmma_tiled_body<BM, BN, WM, WN>(w0, x_fp8, y0, M0, K, tx * BN, b_base);
        return;
    }
    tx -= g0;
    const int32_t g1 = M1 / BN;
    if (tx < g1) {
        gemm_rocmfp4_wperm_fp8_wmma_tiled_body<BM, BN, WM, WN>(w1, x_fp8, y1, M1, K, tx * BN, b_base);
        return;
    }
    if constexpr (N_MATS >= 3) {
        tx -= g1;
        const int32_t g2 = M2 / BN;
        if (tx < g2) {
            gemm_rocmfp4_wperm_fp8_wmma_tiled_body<BM, BN, WM, WN>(w2, x_fp8, y2, M2, K, tx * BN, b_base);
            return;
        }
        if constexpr (N_MATS >= 4) {
            tx -= g2;
            const int32_t g3 = M3 / BN;
            if (tx < g3) {
                gemm_rocmfp4_wperm_fp8_wmma_tiled_body<BM, BN, WM, WN>(w3, x_fp8, y3, M3, K, tx * BN, b_base);
                return;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Phase 3 (③-v2): Cooperative Interleaved-544B WPERM -> s_b LDS FP8 WMMA Prefill (B >= 64)
//   - Each warp loads EXACTLY 1 16-row WPERM tile via 512B coalesced global_load_b128 (B_LOAD_ITERS == 1)
//   - Decodes ROCmFP4 -> FP8 ONCE per WG and stores s_b directly in WMMA lane layout (zero swizzle!)
//   - Eliminates 4x-8x redundant B loads/decodes across WM warps while keeping <= 18.1 KiB LDS
// ---------------------------------------------------------------------------
template <int BM, int BN, int WM, int WN>
__device__ __forceinline__ void gemm_rocmfp4_wperm_fp8_wmma_lds_b_body(
    const uint8_t* __restrict__ w_wperm,
    const BlockQ8* __restrict__ x_fp8,
    float* __restrict__ y,
    int32_t M,
    int32_t K,
    int32_t m_base,
    int32_t b_base)
{
#if defined(__gfx1201__) || defined(__gfx1200__)
    constexpr int THREADS = WM * WN * 32;
    constexpr int N_WARPS = WM * WN;
    constexpr int N_TILES_B = BN / 16;
    constexpr int TM = BM / (16 * WM);
    constexpr int TN = BN / (16 * WN);
    constexpr int BK_BLKS = 2; // BK = 64 = 2 x 32-element blocks
    constexpr int A_ITERS = (BM * BK_BLKS + THREADS - 1) / THREADS;

    static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0, "Tile dims must divide cleanly");
    static_assert(N_TILES_B == N_WARPS, "Expected 1 WPERM m_tile16 load per warp");

    __shared__ alignas(16) uint4 s_a[BM][4];
    __shared__ float s_da[2][BM + 4];
    __shared__ alignas(16) uint4 s_b[N_TILES_B][2][32];
    __shared__ float s_db[N_TILES_B][2][16];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int sub = lane & 15;
    const int half = lane >> 4;
    const int wm = warp_id / WN;
    const int wn = warp_id % WN;

    const int n_blocks = K / QK_ROCMFP4;
    const int n_pairs = n_blocks >> 1; // BK = 64
    const int n_tiles_m = M >> 4;

    const BlockQ8* a_ptr[A_ITERS];
    int a_row_l[A_ITERS], a_blk_l[A_ITERS];
    bool a_valid[A_ITERS];
#pragma unroll
    for (int it = 0; it < A_ITERS; ++it) {
        const int idx = tid + it * THREADS;
        const int r = idx >> 1;
        const int blk = idx & 1;
        a_row_l[it] = r;
        a_blk_l[it] = blk;
        a_valid[it] = (r < BM);
        const int gb = b_base + ((r < BM) ? r : 0);
        a_ptr[it] = x_fp8 + static_cast<size_t>(gb) * n_blocks + blk;
    }

    // Cooperative B load: warp_id loads 16-row WPERM tile (m_base>>4) + warp_id
    const int mt_b = (m_base >> 4) + warp_id;
    const bool b_valid = (mt_b < n_tiles_m);
    const int mt_b_safe = b_valid ? mt_b : 0;
    const uint8_t* b_tile_ptr = detail::hoist_saddr_ptr(
        w_wperm + static_cast<size_t>(mt_b_safe) * n_pairs * 544);

    float acc[TM][TN][8];
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
#pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[tm][tn][i] = 0.0f;
        }
    }

    detail::u32x4_align4 pa_lo[A_ITERS], pa_hi[A_ITERS];
    float pa_d[A_ITERS];
    uint4 pb_w = {0u, 0u, 0u, 0u};
    uint8_t pb_s0 = 0u, pb_s1 = 0u;

    auto prefetch_tile = [&](int kp) {
        const size_t ib_off = static_cast<size_t>(kp) * BK_BLKS;
#pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            if (a_valid[it]) {
                const BlockQ8& xb = a_ptr[it][ib_off];
                const auto* xv = reinterpret_cast<const detail::u32x4_align4*>(xb.qs);
                pa_lo[it] = xv[0];
                pa_hi[it] = xv[1];
                pa_d[it] = xb.d;
            } else {
                pa_lo[it] = {0u, 0u, 0u, 0u};
                pa_hi[it] = {0u, 0u, 0u, 0u};
                pa_d[it] = 0.0f;
            }
        }
        if (b_valid) {
            const uint32_t off = static_cast<uint32_t>(kp) * 544u;
            pb_w = *reinterpret_cast<const uint4*>(b_tile_ptr + off + lane * 16);
            pb_s0 = b_tile_ptr[off + 512u + sub];
            pb_s1 = b_tile_ptr[off + 528u + sub];
        } else {
            pb_w = {0u, 0u, 0u, 0u};
            pb_s0 = 0u;
            pb_s1 = 0u;
        }
    };

    auto store_tile_to_lds = [&]() {
#pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            if (a_valid[it]) {
                const int r = a_row_l[it];
                const int blk = a_blk_l[it];
                const int swz = (r >> 1) & 3;
                const detail::u32x4_align4 lo = pa_lo[it];
                const detail::u32x4_align4 hi = pa_hi[it];
                s_a[r][(2 * blk + 0) ^ swz] = make_uint4(lo.x, lo.y, hi.x, hi.y);
                s_a[r][(2 * blk + 1) ^ swz] = make_uint4(lo.z, lo.w, hi.z, hi.w);
                s_da[blk][r] = pa_d[it];
            }
        }
        if (b_valid) {
            const int2 b0_v0 = detail::decode_rocmfp4_8_nibbles_fp8(pb_w.x);
            const int2 b0_v1 = detail::decode_rocmfp4_8_nibbles_fp8(pb_w.y);
            const int2 b1_v0 = detail::decode_rocmfp4_8_nibbles_fp8(pb_w.z);
            const int2 b1_v1 = detail::decode_rocmfp4_8_nibbles_fp8(pb_w.w);
            s_b[warp_id][0][lane] = make_uint4(
                static_cast<uint32_t>(b0_v0.x), static_cast<uint32_t>(b0_v1.x),
                static_cast<uint32_t>(b0_v0.y), static_cast<uint32_t>(b0_v1.y));
            s_b[warp_id][1][lane] = make_uint4(
                static_cast<uint32_t>(b1_v0.x), static_cast<uint32_t>(b1_v1.x),
                static_cast<uint32_t>(b1_v0.y), static_cast<uint32_t>(b1_v1.y));
            if (half == 0) {
                s_db[warp_id][0][sub] = detail::ue4m3_half_finite_to_f32(pb_s0);
                s_db[warp_id][1][sub] = detail::ue4m3_half_finite_to_f32(pb_s1);
            }
        } else {
            s_b[warp_id][0][lane] = make_uint4(0u, 0u, 0u, 0u);
            s_b[warp_id][1][lane] = make_uint4(0u, 0u, 0u, 0u);
            if (half == 0) {
                s_db[warp_id][0][sub] = 0.0f;
                s_db[warp_id][1][sub] = 0.0f;
            }
        }
    };

    if (n_pairs > 0) {
        prefetch_tile(0);
        store_tile_to_lds();
        __syncthreads();
    }

    for (int kp = 0; kp < n_pairs; ++kp) {
        if (kp + 1 < n_pairs) {
            prefetch_tile(kp + 1);
        }

        __builtin_amdgcn_s_setprio(1);
#pragma unroll 1
        for (int blk = 0; blk < BK_BLKS; ++blk) {
#pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
                const int a_row = (wm * TM + tm) * 16 + sub;
                const uint4 ua = s_a[a_row][(2 * blk + half) ^ ((a_row >> 1) & 3)];
                const wmma_i32x2 a0 = {static_cast<int32_t>(ua.x), static_cast<int32_t>(ua.y)};
                const wmma_i32x2 a1 = {static_cast<int32_t>(ua.z), static_cast<int32_t>(ua.w)};
                const int da_base = (wm * TM + tm) * 16 + half * 8;
                float da[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    da[i] = s_da[blk][da_base + i];
                }

#pragma unroll
                for (int tn = 0; tn < TN; tn += 2) {
                    if constexpr (TN >= 2) {
                        const int bt0 = wn * TN + tn;
                        const int bt1 = bt0 + 1;
                        const uint4 ub0 = s_b[bt0][blk][lane];
                        const uint4 ub1 = s_b[bt1][blk][lane];
                        const wmma_i32x2 b0_k0 = {static_cast<int32_t>(ub0.x), static_cast<int32_t>(ub0.y)};
                        const wmma_i32x2 b0_k1 = {static_cast<int32_t>(ub0.z), static_cast<int32_t>(ub0.w)};
                        const wmma_i32x2 b1_k0 = {static_cast<int32_t>(ub1.x), static_cast<int32_t>(ub1.y)};
                        const wmma_i32x2 b1_k1 = {static_cast<int32_t>(ub1.z), static_cast<int32_t>(ub1.w)};
                        const float db0 = s_db[bt0][blk][sub];
                        const float db1 = s_db[bt1][blk][sub];

                        wmma_f32x8 c0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                        wmma_f32x8 c1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                        c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0_k0, c0);
                        c1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b1_k0, c1);
                        c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0_k1, c0);
                        c1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1_k1, c1);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc[tm][tn][i]     = fmaf(da[i] * db0, c0[i], acc[tm][tn][i]);
                            acc[tm][tn + 1][i] = fmaf(da[i] * db1, c1[i], acc[tm][tn + 1][i]);
                        }
                    }
                }
                if constexpr ((TN & 1) != 0) {
                    constexpr int tn = TN - 1;
                    const int bt0 = wn * TN + tn;
                    const uint4 ub0 = s_b[bt0][blk][lane];
                    const wmma_i32x2 b0_k0 = {static_cast<int32_t>(ub0.x), static_cast<int32_t>(ub0.y)};
                    const wmma_i32x2 b0_k1 = {static_cast<int32_t>(ub0.z), static_cast<int32_t>(ub0.w)};
                    const float db0 = s_db[bt0][blk][sub];
                    wmma_f32x8 c0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0_k0, c0);
                    c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0_k1, c0);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[tm][tn][i] = fmaf(da[i] * db0, c0[i], acc[tm][tn][i]);
                    }
                }
            }
        }
        __builtin_amdgcn_s_setprio(0);

        if (kp + 1 < n_pairs) {
            __syncthreads();
            store_tile_to_lds();
            __syncthreads();
        }
    }

#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        const int b_row0 = b_base + (wm * TM + tm) * 16 + half * 8;
#pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
            const int m_out = m_base + (wn * TN + tn) * 16 + sub;
            if (m_out < M) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    y[static_cast<size_t>(b_row0 + i) * M + m_out] = acc[tm][tn][i];
                }
            }
        }
    }
#endif
}

template <int BM, int BN, int WM, int WN>
__global__ __attribute__((amdgpu_flat_work_group_size(WM * WN * 32, WM * WN * 32)))
__attribute__((amdgpu_waves_per_eu(6, 10)))
void gemm_rocmfp4_wperm_fp8_wmma_lds_b_kernel(
    const uint8_t* __restrict__ w_wperm,
    const BlockQ8* __restrict__ x_fp8,
    float* __restrict__ y,
    int32_t M,
    int32_t K)
{
    gemm_rocmfp4_wperm_fp8_wmma_lds_b_body<BM, BN, WM, WN>(
        w_wperm, x_fp8, y, M, K, blockIdx.x * BN, blockIdx.y * BM);
}

template <int BM, int BN, int WM, int WN, int N_MATS>
__global__ __attribute__((amdgpu_flat_work_group_size(WM * WN * 32, WM * WN * 32)))
__attribute__((amdgpu_waves_per_eu(6, 10)))
void gemm_rocmfp4_wperm_fp8_wmma_lds_b_multi_kernel(
    const uint8_t* __restrict__ w0, float* __restrict__ y0, int32_t M0,
    const uint8_t* __restrict__ w1, float* __restrict__ y1, int32_t M1,
    const uint8_t* __restrict__ w2, float* __restrict__ y2, int32_t M2,
    const uint8_t* __restrict__ w3, float* __restrict__ y3, int32_t M3,
    const BlockQ8* __restrict__ x_fp8,
    int32_t K)
{
    const int32_t b_base = blockIdx.y * BM;
    int32_t tx = blockIdx.x;
    const int32_t g0 = M0 / BN;
    if (tx < g0) {
        gemm_rocmfp4_wperm_fp8_wmma_lds_b_body<BM, BN, WM, WN>(w0, x_fp8, y0, M0, K, tx * BN, b_base);
        return;
    }
    tx -= g0;
    const int32_t g1 = M1 / BN;
    if (tx < g1) {
        gemm_rocmfp4_wperm_fp8_wmma_lds_b_body<BM, BN, WM, WN>(w1, x_fp8, y1, M1, K, tx * BN, b_base);
        return;
    }
    if constexpr (N_MATS >= 3) {
        tx -= g1;
        const int32_t g2 = M2 / BN;
        if (tx < g2) {
            gemm_rocmfp4_wperm_fp8_wmma_lds_b_body<BM, BN, WM, WN>(w2, x_fp8, y2, M2, K, tx * BN, b_base);
            return;
        }
        if constexpr (N_MATS >= 4) {
            tx -= g2;
            const int32_t g3 = M3 / BN;
            if (tx < g3) {
                gemm_rocmfp4_wperm_fp8_wmma_lds_b_body<BM, BN, WM, WN>(w3, x_fp8, y3, M3, K, tx * BN, b_base);
                return;
            }
        }
    }
}

__global__ void gemm_q8_0_f32_batch_kernel(
    const uint8_t* __restrict__ w_base,
    const float* __restrict__ x_f32,
    float* __restrict__ y,
    int32_t M,
    int32_t n_blocks,
    int32_t B)
{
    constexpr int B_TILE = 8;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int b0 = blockIdx.y * B_TILE;
    if (row >= M || b0 >= B) return;

    const int b_count = min(B_TILE, B - b0);
    const int32_t K = n_blocks * 32;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * sizeof(BlockQ8_0);
    const uint8_t* row_ptr = w_base + static_cast<size_t>(row) * row_bytes;

    float accs[B_TILE];
#pragma unroll
    for (int b = 0; b < B_TILE; ++b) accs[b] = 0.0f;

    for (int ib = lane_id; ib < n_blocks; ib += WARP_SIZE) {
        const uint8_t* blk_ptr = row_ptr + static_cast<size_t>(ib) * sizeof(BlockQ8_0);
        uint16_t d_bits;
        std::memcpy(&d_bits, blk_ptr, 2);
        __half d_h;
        std::memcpy(&d_h, &d_bits, 2);
        const float dw = __half2float(d_h);
        const int8_t* wq = reinterpret_cast<const int8_t*>(blk_ptr + 2);

#pragma unroll
        for (int b = 0; b < B_TILE; ++b) {
            if (b < b_count) {
                const float* xb = x_f32 + static_cast<size_t>(b0 + b) * K + ib * 32;
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    s = fmaf(static_cast<float>(wq[j]), xb[j], s);
                }
                accs[b] = fmaf(dw, s, accs[b]);
            }
        }
    }

#pragma unroll
    for (int b = 0; b < B_TILE; ++b) {
        if (b < b_count) {
            const float sum = detail::warp_reduce_sum(accs[b]);
            if (lane_id == 0) y[static_cast<size_t>(b0 + b) * M + row] = sum;
        }
    }
}

__global__ void gemm_f32_batch_kernel(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t M,
    int32_t K,
    int32_t B)
{
    constexpr int WPB = 8;
    constexpr int B_TILE = 8;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x & 31;
    const int row = blockIdx.x * WPB + warp_id;
    const int b0 = blockIdx.y * B_TILE;
    if (row >= M) return;

    const int b_rem = min(B_TILE, B - b0);
    const float4* w4 = reinterpret_cast<const float4*>(w + static_cast<size_t>(row) * K);
    const int k4 = K / 4;

    float acc[B_TILE] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int i = lane_id; i < k4; i += WARP_SIZE) {
        const float4 wv = w4[i];
#pragma unroll
        for (int b = 0; b < B_TILE; ++b) {
            if (b < b_rem) {
                const float4 xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(b0 + b) * K)[i];
                acc[b] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[b]))));
            }
        }
    }
#pragma unroll
    for (int b = 0; b < B_TILE; ++b) {
        if (b < b_rem) {
            const float sum = detail::warp_reduce_sum(acc[b]);
            if (lane_id == 0) y[static_cast<size_t>(b0 + b) * M + row] = sum;
        }
    }
}

// ============================================================================
// 10. Expert-Grouped RDNA 4 INT8 WMMA MoE (Gate+Up+SiTU+Q8 & Weighted Down)
// ============================================================================
__global__ void moe_group_tokens_by_expert_kernel(
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_weight,
    int32_t* __restrict__ exp_counts,
    int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ sorted_tok,
    int32_t* __restrict__ sorted_slot,
    float* __restrict__ sorted_weight,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_t0,
    int32_t* __restrict__ tile_rem,
    int32_t* __restrict__ num_tiles,
    int32_t total_pairs,
    int32_t top_k,
    int32_t n_experts,
    int32_t tile_size)
{
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_cur[256];

    const int tid = threadIdx.x;
    if (tid < n_experts) s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total_pairs; i += blockDim.x) {
        atomicAdd(&s_cnt[topk_idx[i]], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int32_t acc = 0;
        int32_t nt = 0;
        for (int e = 0; e < n_experts; ++e) {
            const int32_t c = s_cnt[e];
            exp_counts[e] = c;
            exp_offsets[e] = acc;
            s_cur[e] = acc;
            acc += c;
            for (int32_t t0 = 0; t0 < c; t0 += tile_size) {
                tile_expert[nt] = e;
                tile_t0[nt] = t0;
                tile_rem[nt] = min(tile_size, c - t0);
                ++nt;
            }
        }
        exp_offsets[n_experts] = acc;
        num_tiles[0] = nt;
    }
    __syncthreads();

    for (int i = tid; i < total_pairs; i += blockDim.x) {
        const int e = topk_idx[i];
        const int pos = atomicAdd(&s_cur[e], 1);
        sorted_tok[pos] = i / top_k;
        sorted_slot[pos] = i % top_k;
        sorted_weight[pos] = topk_weight[i];
    }
}

__global__ void moe_gate_up_situ_rocmfp4_q8_grouped_kernel(
    const uint8_t* __restrict__ w13_base,
    const BlockQ8* __restrict__ x_blocks,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_t0,
    const int32_t* __restrict__ tile_rem,
    const int32_t* __restrict__ num_tiles,
    BlockQ8* __restrict__ act_q8_out,
    int32_t top_k,
    int32_t H,
    int32_t I,
    float inv_g, float cap_g, float inv_u, float cap_u)
{
#if defined(__HIP_DEVICE_COMPILE__)
    const int tile_id = blockIdx.y;
    if (tile_id >= num_tiles[0]) return;

    const int expert = tile_expert[tile_id];
    const int t0 = tile_t0[tile_id];
    const int t_rem = tile_rem[tile_id];
    const int off = exp_offsets[expert];

    const int q8_blk = blockIdx.x;       // 0 .. I/32 - 1
    const int warp_id = threadIdx.x >> 5; // 0,1 = Gate (rows 0..31); 2,3 = Up (rows 0..31)
    const int lane_id = threadIdx.x & 31;
    const int t_lane = lane_id & 15;
    const int half = lane_id >> 4;
    const bool is_up = (warp_id >= 2);
    const int sub_warp = warp_id & 1;     // 0 or 1

    const int n_blocks = H / QK_ROCMFP4;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * sizeof(BlockRoCmFP4Fast);
    const uint8_t* exp_ptr = w13_base + static_cast<size_t>(expert) * (static_cast<size_t>(2 * I) * row_bytes);

    const int m_base = q8_blk * 32 + sub_warp * 16;
    const int m_self = m_base + t_lane;
    const uint8_t* w_row = exp_ptr + static_cast<size_t>((is_up ? I : 0) + m_self) * row_bytes;

    __shared__ union {
        float act[32][32];
        uint32_t w_chunk[4][16 * 17]; // 4 warps x 16 rows x 68B (4 ROCmFP4 blocks/row) = 4,352 B
    } smem;

    const int tok0 = (t_lane < t_rem) ? sorted_tok[off + t0 + t_lane] : -1;
    const int tok1 = (16 + t_lane < t_rem) ? sorted_tok[off + t0 + 16 + t_lane] : -1;
    const BlockQ8* xb0_base = (tok0 >= 0) ? (x_blocks + static_cast<size_t>(tok0) * n_blocks) : nullptr;
    const BlockQ8* xb1_base = (tok1 >= 0) ? (x_blocks + static_cast<size_t>(tok1) * n_blocks) : nullptr;
    const bool has_second = (t_rem > 16);

    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint8_t* w_base_m = exp_ptr + static_cast<size_t>((is_up ? I : 0) + m_base) * row_bytes;
    uint32_t* s_w = smem.w_chunk[warp_id];
    const int r_sub = lane_id >> 2; // 0..7 (8 rows per pass)
    const int c4 = lane_id & 3;     // 0..3 (4 x uint4 = 64B coalesced per row!)

    for (int ib_base = 0; ib_base < n_blocks; ib_base += 4) {
        // 2-pass uint4 (global_load_b128) coalesced load of 16 rows x 68B (1,088 B) into warp's LDS slice
        const size_t chunk_off = static_cast<size_t>(ib_base) * sizeof(BlockRoCmFP4Fast);
#pragma unroll
        for (int r0 = 0; r0 < 16; r0 += 8) {
            const int r = r0 + r_sub;
            const uint4* src4 = reinterpret_cast<const uint4*>(w_base_m + static_cast<size_t>(r) * row_bytes + chunk_off);
            const uint4 v = src4[c4];
            s_w[r * 17 + c4 * 4 + 0] = v.x;
            s_w[r * 17 + c4 * 4 + 1] = v.y;
            s_w[r * 17 + c4 * 4 + 2] = v.z;
            s_w[r * 17 + c4 * 4 + 3] = v.w;
        }
        if (lane_id < 16) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(w_base_m + static_cast<size_t>(lane_id) * row_bytes + chunk_off);
            s_w[lane_id * 17 + 16] = src[16];
        }
        __asm__ __volatile__("" ::: "memory");

        const uint8_t* s_row = reinterpret_cast<const uint8_t*>(s_w + t_lane * 17);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int ib = ib_base + k;
            wmma_i32x2 b0_k0 = {0, 0}, b0_k1 = {0, 0};
            float dx0 = 0.0f;
            if (xb0_base != nullptr) {
                const BlockQ8& xb = xb0_base[ib];
                const int32_t* xi = reinterpret_cast<const int32_t*>(xb.qs);
                b0_k0 = {xi[half * 2 + 0], xi[half * 2 + 1]};
                b0_k1 = {xi[4 + half * 2 + 0], xi[4 + half * 2 + 1]};
                dx0 = xb.d;
            }
            wmma_i32x2 b1_k0 = {0, 0}, b1_k1 = {0, 0};
            float dx1 = 0.0f;
            if (xb1_base != nullptr) {
                const BlockQ8& xb = xb1_base[ib];
                const int32_t* xi = reinterpret_cast<const int32_t*>(xb.qs);
                b1_k0 = {xi[half * 2 + 0], xi[half * 2 + 1]};
                b1_k1 = {xi[4 + half * 2 + 0], xi[4 + half * 2 + 1]};
                dx1 = xb.d;
            }

            const uint8_t* bp = s_row + k * sizeof(BlockRoCmFP4Fast);
            uint32_t q0, q1;
            std::memcpy(&q0, bp + half * 8, 4);
            std::memcpy(&q1, bp + half * 8 + 4, 4);
            const float dw_self = detail::ue4m3_half_finite_to_f32(bp[16]);
            const int2 v0 = detail::decode_rocmfp4_8_nibbles_fp8(q0);
            const int2 v1 = detail::decode_rocmfp4_8_nibbles_fp8(q1);
            const wmma_i32x2 a_k0 = {v0.x, v1.x};
            const wmma_i32x2 a_k1 = {v0.y, v1.y};

            wmma_f32x8 c0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_k0, b0_k0, c0);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_k1, b0_k1, c0);
            wmma_f32x8 c1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if (has_second) {
                c1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_k0, b1_k0, c1);
                c1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_k1, b1_k1, c1);
            }

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float dw = __shfl(dw_self, half * 8 + i, WARP_SIZE);
                acc0[i] = fmaf(dw * dx0, c0[i], acc0[i]);
                if (has_second) {
                    acc1[i] = fmaf(dw * dx1, c1[i], acc1[i]);
                }
            }
        }
    }
    __syncthreads(); // Ensure all warps finish reading smem.w_chunk before reusing smem.act

    // Stage 1: Up warps (2, 3) write Up values to smem.act[32][32]
    if (is_up) {
        if (t_lane < t_rem) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                smem.act[t_lane][sub_warp * 16 + half * 8 + i] = acc0[i];
            }
        }
        if (16 + t_lane < t_rem) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                smem.act[16 + t_lane][sub_warp * 16 + half * 8 + i] = acc1[i];
            }
        }
    }
    __syncthreads();

    // Stage 2: Gate warps (0, 1) read Up from smem.act, apply Softcapped SwiGLU, overwrite smem.act
    if (!is_up) {
        if (t_lane < t_rem) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int lr = sub_warp * 16 + half * 8 + i;
                smem.act[t_lane][lr] = softcapped_swiglu_b(acc0[i], smem.act[t_lane][lr], inv_g, cap_g, inv_u, cap_u);
            }
        }
        if (16 + t_lane < t_rem) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int lr = sub_warp * 16 + half * 8 + i;
                smem.act[16 + t_lane][lr] = softcapped_swiglu_b(acc1[i], smem.act[16 + t_lane][lr], inv_g, cap_g, inv_u, cap_u);
            }
        }
    }
    __syncthreads();

    // Stage 3: All 4 warps quantize up to 32 tokens in parallel to FP8 E4M3FN (for FP8 WMMA MoE Down)
    const int32_t n_q8_per_exp = I / 32;
    for (int t = warp_id; t < t_rem; t += 4) {
        const int tok_t = sorted_tok[off + t0 + t];
        const int slot_t = sorted_slot[off + t0 + t];
        const int32_t out_ib = (tok_t * top_k + slot_t) * n_q8_per_exp + q8_blk;
        detail::quantize_warp_fp8(smem.act[t][lane_id], out_ib, lane_id, act_q8_out);
    }
#endif
}

__global__ void moe_down_weighted_rocmfp4_grouped_kernel(
    const uint8_t* __restrict__ w2_base,
    const BlockQ8* __restrict__ act_q8,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const float* __restrict__ sorted_weight,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_t0,
    const int32_t* __restrict__ tile_rem,
    const int32_t* __restrict__ num_tiles,
    float* __restrict__ out,
    int32_t top_k,
    int32_t H,
    int32_t I)
{
#if defined(__HIP_DEVICE_COMPILE__)
    const int tile_id = blockIdx.y;
    if (tile_id >= num_tiles[0]) return;

    constexpr int WPB = 4;
    const int expert = tile_expert[tile_id];
    const int t0 = tile_t0[tile_id];
    const int t_rem = tile_rem[tile_id];
    const int off = exp_offsets[expert];

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int t_lane = lane_id & 15;
    const int half = lane_id >> 4;

    const int m_base = (blockIdx.x * WPB + warp_id) * 16;
    const int m_self = m_base + t_lane;
    const int n_blocks = I / QK_ROCMFP4;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * sizeof(BlockRoCmFP4Fast);
    const uint8_t* w_row = (m_self < H)
        ? (w2_base + static_cast<size_t>(expert) * (static_cast<size_t>(H) * row_bytes) + static_cast<size_t>(m_self) * row_bytes)
        : nullptr;

    const int tok0 = (t_lane < t_rem) ? sorted_tok[off + t0 + t_lane] : -1;
    const int slot0 = (t_lane < t_rem) ? sorted_slot[off + t0 + t_lane] : 0;
    const float w_sc0 = (t_lane < t_rem) ? sorted_weight[off + t0 + t_lane] : 0.0f;
    const BlockQ8* xb0_base = (tok0 >= 0) ? (act_q8 + static_cast<size_t>(tok0 * top_k + slot0) * n_blocks) : nullptr;

    const int tok1 = (16 + t_lane < t_rem) ? sorted_tok[off + t0 + 16 + t_lane] : -1;
    const int slot1 = (16 + t_lane < t_rem) ? sorted_slot[off + t0 + 16 + t_lane] : 0;
    const float w_sc1 = (16 + t_lane < t_rem) ? sorted_weight[off + t0 + 16 + t_lane] : 0.0f;
    const BlockQ8* xb1_base = (tok1 >= 0) ? (act_q8 + static_cast<size_t>(tok1 * top_k + slot1) * n_blocks) : nullptr;
    const bool has_second = (t_rem > 16);

    __shared__ uint32_t s_w_all[WPB][16 * 17]; // 4 warps x 16 rows x 68B = 4,352 B
    uint32_t* s_w = s_w_all[warp_id];
    const uint8_t* w_exp_base = w2_base + static_cast<size_t>(expert) * (static_cast<size_t>(H) * row_bytes);
    const int r_sub = lane_id >> 2;
    const int c4 = lane_id & 3;

    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int ib_base = 0; ib_base < n_blocks; ib_base += 4) {
        const size_t chunk_off = static_cast<size_t>(ib_base) * sizeof(BlockRoCmFP4Fast);
#pragma unroll
        for (int r0 = 0; r0 < 16; r0 += 8) {
            const int r = r0 + r_sub;
            const int gm = m_base + r;
            uint4 v = {0u, 0u, 0u, 0u};
            if (gm < H) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_exp_base + static_cast<size_t>(gm) * row_bytes + chunk_off);
                v = src4[c4];
            }
            s_w[r * 17 + c4 * 4 + 0] = v.x;
            s_w[r * 17 + c4 * 4 + 1] = v.y;
            s_w[r * 17 + c4 * 4 + 2] = v.z;
            s_w[r * 17 + c4 * 4 + 3] = v.w;
        }
        if (lane_id < 16) {
            const int gm = m_base + lane_id;
            s_w[lane_id * 17 + 16] = (gm < H)
                ? reinterpret_cast<const uint32_t*>(w_exp_base + static_cast<size_t>(gm) * row_bytes + chunk_off)[16]
                : 0u;
        }
        __asm__ __volatile__("" ::: "memory");

        const uint8_t* s_row = reinterpret_cast<const uint8_t*>(s_w + t_lane * 17);
#pragma unroll 1
        for (int k = 0; k < 4; ++k) {
            const int ib = ib_base + k;
            wmma_i32x2 b0_k0 = {0, 0}, b0_k1 = {0, 0};
            float dx0 = 0.0f;
            if (xb0_base != nullptr) {
                const BlockQ8& xb = xb0_base[ib];
                const int32_t* xi = reinterpret_cast<const int32_t*>(xb.qs);
                b0_k0 = {xi[half * 2 + 0], xi[half * 2 + 1]};
                b0_k1 = {xi[4 + half * 2 + 0], xi[4 + half * 2 + 1]};
                dx0 = xb.d;
            }
            wmma_i32x2 b1_k0 = {0, 0}, b1_k1 = {0, 0};
            float dx1 = 0.0f;
            if (xb1_base != nullptr) {
                const BlockQ8& xb = xb1_base[ib];
                const int32_t* xi = reinterpret_cast<const int32_t*>(xb.qs);
                b1_k0 = {xi[half * 2 + 0], xi[half * 2 + 1]};
                b1_k1 = {xi[4 + half * 2 + 0], xi[4 + half * 2 + 1]};
                dx1 = xb.d;
            }

            const uint8_t* bp = s_row + k * sizeof(BlockRoCmFP4Fast);
            uint32_t q0, q1;
            std::memcpy(&q0, bp + half * 8, 4);
            std::memcpy(&q1, bp + half * 8 + 4, 4);
            const float d_w_self = detail::ue4m3_half_finite_to_f32(bp[16]);
            const int2 v0 = detail::decode_rocmfp4_8_nibbles_fp8(q0);
            const int2 v1 = detail::decode_rocmfp4_8_nibbles_fp8(q1);
            const wmma_i32x2 a_k0 = {v0.x, v1.x};
            const wmma_i32x2 a_k1 = {v0.y, v1.y};

            wmma_f32x8 c0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_k0, b0_k0, c0);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_k1, b0_k1, c0);
            wmma_f32x8 c1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if (has_second) {
                c1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_k0, b1_k0, c1);
                c1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_k1, b1_k1, c1);
            }

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float dw = __shfl(d_w_self, half * 8 + i, WARP_SIZE);
                acc0[i] = fmaf(dw * dx0, c0[i], acc0[i]);
                if (has_second) {
                    acc1[i] = fmaf(dw * dx1, c1[i], acc1[i]);
                }
            }
        }
    }

    if (tok0 >= 0) {
        float* dst0 = out + static_cast<size_t>(tok0 * top_k + slot0) * H;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gm = m_base + half * 8 + i;
            if (gm < H) {
                dst0[gm] = acc0[i] * w_sc0;
            }
        }
    }
    if (tok1 >= 0) {
        float* dst1 = out + static_cast<size_t>(tok1 * top_k + slot1) * H;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gm = m_base + half * 8 + i;
            if (gm < H) {
                dst1[gm] = acc1[i] * w_sc1;
            }
        }
    }
#endif
}

__global__ void moe_gate_up_situ_rocmfp4_q8_grouped_t64_kernel(
    const uint8_t* __restrict__ w13_base,
    const BlockQ8* __restrict__ x_blocks,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_t0,
    const int32_t* __restrict__ tile_rem,
    const int32_t* __restrict__ num_tiles,
    BlockQ8* __restrict__ act_q8_out,
    int32_t top_k,
    int32_t H,
    int32_t I,
    float inv_g, float cap_g, float inv_u, float cap_u)
{
#if defined(__HIP_DEVICE_COMPILE__)
    const int tile_id = blockIdx.y;
    if (tile_id >= num_tiles[0]) return;

    const int expert = tile_expert[tile_id];
    const int t0 = tile_t0[tile_id];
    const int t_rem = tile_rem[tile_id];
    const int off = exp_offsets[expert];

    const int q8_blk = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int t_lane = lane_id & 15;
    const int half = lane_id >> 4;
    const bool is_up = (warp_id >= 2);
    const int sub_warp = warp_id & 1;

    const int n_blocks = H / QK_ROCMFP4;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * sizeof(BlockRoCmFP4Fast);
    const uint8_t* exp_ptr = w13_base + static_cast<size_t>(expert) * (static_cast<size_t>(2 * I) * row_bytes);
    const int m_base = q8_blk * 32 + sub_warp * 16;

    __shared__ union {
        float act[64][32];
        uint32_t w_chunk[4][16 * 17];
    } smem;

    constexpr int NT = 4;
    const BlockQ8* xb_base[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int idx = t * 16 + t_lane;
        const int tok = (idx < t_rem) ? sorted_tok[off + t0 + idx] : -1;
        xb_base[t] = (tok >= 0) ? (x_blocks + static_cast<size_t>(tok) * n_blocks) : nullptr;
    }

    float acc[NT][8];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;
    }

    const uint8_t* w_base_m = exp_ptr + static_cast<size_t>((is_up ? I : 0) + m_base) * row_bytes;
    uint32_t* s_w = smem.w_chunk[warp_id];
    const int r_sub = lane_id >> 2;
    const int c4 = lane_id & 3;
    const int n_sub = (t_rem + 15) >> 4; // 1..4 active 16-token subtiles

    for (int ib_base = 0; ib_base < n_blocks; ib_base += 4) {
        const size_t chunk_off = static_cast<size_t>(ib_base) * sizeof(BlockRoCmFP4Fast);
#pragma unroll
        for (int r0 = 0; r0 < 16; r0 += 8) {
            const int r = r0 + r_sub;
            const uint4* src4 = reinterpret_cast<const uint4*>(w_base_m + static_cast<size_t>(r) * row_bytes + chunk_off);
            const uint4 v = src4[c4];
            s_w[r * 17 + c4 * 4 + 0] = v.x;
            s_w[r * 17 + c4 * 4 + 1] = v.y;
            s_w[r * 17 + c4 * 4 + 2] = v.z;
            s_w[r * 17 + c4 * 4 + 3] = v.w;
        }
        if (lane_id < 16) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(w_base_m + static_cast<size_t>(lane_id) * row_bytes + chunk_off);
            s_w[lane_id * 17 + 16] = src[16];
        }
        __asm__ __volatile__("" ::: "memory");

        const uint8_t* s_row = reinterpret_cast<const uint8_t*>(s_w + t_lane * 17);
#pragma unroll 1
        for (int k = 0; k < 4; ++k) {
            const int ib = ib_base + k;
            const uint8_t* bp = s_row + k * sizeof(BlockRoCmFP4Fast);
            uint32_t q0, q1;
            std::memcpy(&q0, bp + half * 8, 4);
            std::memcpy(&q1, bp + half * 8 + 4, 4);
            const float dw_self = detail::ue4m3_half_finite_to_f32(bp[16]);
            const int2 v0 = detail::decode_rocmfp4_8_nibbles_fp8(q0);
            const int2 v1 = detail::decode_rocmfp4_8_nibbles_fp8(q1);
            const wmma_i32x2 a_k0 = {v0.x, v1.x};
            const wmma_i32x2 a_k1 = {v0.y, v1.y};

            float dw[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) dw[i] = __shfl(dw_self, half * 8 + i, WARP_SIZE);

#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < n_sub) {
                    wmma_i32x2 bk0 = {0, 0}, bk1 = {0, 0};
                    float dx = 0.0f;
                    if (xb_base[t] != nullptr) {
                        const BlockQ8& xb = xb_base[t][ib];
                        const int32_t* xi = reinterpret_cast<const int32_t*>(xb.qs);
                        bk0 = {xi[half * 2 + 0], xi[half * 2 + 1]};
                        bk1 = {xi[4 + half * 2 + 0], xi[4 + half * 2 + 1]};
                        dx = xb.d;
                    }
                    wmma_f32x8 c = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_k0, bk0, c);
                    c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_k1, bk1, c);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[t][i] = fmaf(dw[i] * dx, c[i], acc[t][i]);
                    }
                }
            }
        }
    }
    __syncthreads();

    if (is_up) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int idx = t * 16 + t_lane;
            if (idx < t_rem) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    smem.act[idx][sub_warp * 16 + half * 8 + i] = acc[t][i];
                }
            }
        }
    }
    __syncthreads();

    if (!is_up) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int idx = t * 16 + t_lane;
            if (idx < t_rem) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int lr = sub_warp * 16 + half * 8 + i;
                    smem.act[idx][lr] = softcapped_swiglu_b(acc[t][i], smem.act[idx][lr], inv_g, cap_g, inv_u, cap_u);
                }
            }
        }
    }
    __syncthreads();

    const int32_t n_q8_per_exp = I / 32;
    for (int t = warp_id; t < t_rem; t += 4) {
        const int tok_t = sorted_tok[off + t0 + t];
        const int slot_t = sorted_slot[off + t0 + t];
        const int32_t out_ib = (tok_t * top_k + slot_t) * n_q8_per_exp + q8_blk;
        detail::quantize_warp_fp8(smem.act[t][lane_id], out_ib, lane_id, act_q8_out);
    }
#endif
}

__global__ void moe_down_weighted_rocmfp4_grouped_t64_kernel(
    const uint8_t* __restrict__ w2_base,
    const BlockQ8* __restrict__ act_q8,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const float* __restrict__ sorted_weight,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_t0,
    const int32_t* __restrict__ tile_rem,
    const int32_t* __restrict__ num_tiles,
    float* __restrict__ out,
    int32_t top_k,
    int32_t H,
    int32_t I)
{
#if defined(__HIP_DEVICE_COMPILE__)
    const int tile_id = blockIdx.y;
    if (tile_id >= num_tiles[0]) return;

    constexpr int WPB = 4;
    constexpr int NT = 4;
    const int expert = tile_expert[tile_id];
    const int t0 = tile_t0[tile_id];
    const int t_rem = tile_rem[tile_id];
    const int off = exp_offsets[expert];

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int t_lane = lane_id & 15;
    const int half = lane_id >> 4;

    const int m_base = (blockIdx.x * WPB + warp_id) * 16;
    const int n_blocks = I / QK_ROCMFP4;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * sizeof(BlockRoCmFP4Fast);
    const uint8_t* w_exp_base = w2_base + static_cast<size_t>(expert) * (static_cast<size_t>(H) * row_bytes);

    int tok[NT], slot[NT];
    float w_sc[NT];
    const BlockQ8* xb_base[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int idx = t * 16 + t_lane;
        const bool ok = (idx < t_rem);
        tok[t] = ok ? sorted_tok[off + t0 + idx] : -1;
        slot[t] = ok ? sorted_slot[off + t0 + idx] : 0;
        w_sc[t] = ok ? sorted_weight[off + t0 + idx] : 0.0f;
        xb_base[t] = ok ? (act_q8 + static_cast<size_t>(tok[t] * top_k + slot[t]) * n_blocks) : nullptr;
    }

    __shared__ uint32_t s_w_all[WPB][16 * 17];
    uint32_t* s_w = s_w_all[warp_id];
    const int r_sub = lane_id >> 2;
    const int c4 = lane_id & 3;
    const int n_sub = (t_rem + 15) >> 4;

    float acc[NT][8];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;
    }

    for (int ib_base = 0; ib_base < n_blocks; ib_base += 4) {
        const size_t chunk_off = static_cast<size_t>(ib_base) * sizeof(BlockRoCmFP4Fast);
#pragma unroll
        for (int r0 = 0; r0 < 16; r0 += 8) {
            const int r = r0 + r_sub;
            const int gm = m_base + r;
            uint4 v = {0u, 0u, 0u, 0u};
            if (gm < H) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_exp_base + static_cast<size_t>(gm) * row_bytes + chunk_off);
                v = src4[c4];
            }
            s_w[r * 17 + c4 * 4 + 0] = v.x;
            s_w[r * 17 + c4 * 4 + 1] = v.y;
            s_w[r * 17 + c4 * 4 + 2] = v.z;
            s_w[r * 17 + c4 * 4 + 3] = v.w;
        }
        if (lane_id < 16) {
            const int gm = m_base + lane_id;
            s_w[lane_id * 17 + 16] = (gm < H)
                ? reinterpret_cast<const uint32_t*>(w_exp_base + static_cast<size_t>(gm) * row_bytes + chunk_off)[16]
                : 0u;
        }
        __asm__ __volatile__("" ::: "memory");

        const uint8_t* s_row = reinterpret_cast<const uint8_t*>(s_w + t_lane * 17);
#pragma unroll 1
        for (int k = 0; k < 4; ++k) {
            const int ib = ib_base + k;
            const uint8_t* bp = s_row + k * sizeof(BlockRoCmFP4Fast);
            uint32_t q0, q1;
            std::memcpy(&q0, bp + half * 8, 4);
            std::memcpy(&q1, bp + half * 8 + 4, 4);
            const float d_w_self = detail::ue4m3_half_finite_to_f32(bp[16]);
            const int2 v0 = detail::decode_rocmfp4_8_nibbles_fp8(q0);
            const int2 v1 = detail::decode_rocmfp4_8_nibbles_fp8(q1);
            const wmma_i32x2 a_k0 = {v0.x, v1.x};
            const wmma_i32x2 a_k1 = {v0.y, v1.y};

            float dw[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) dw[i] = __shfl(d_w_self, half * 8 + i, WARP_SIZE);

#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < n_sub) {
                    wmma_i32x2 bk0 = {0, 0}, bk1 = {0, 0};
                    float dx = 0.0f;
                    if (xb_base[t] != nullptr) {
                        const BlockQ8& xb = xb_base[t][ib];
                        const int32_t* xi = reinterpret_cast<const int32_t*>(xb.qs);
                        bk0 = {xi[half * 2 + 0], xi[half * 2 + 1]};
                        bk1 = {xi[4 + half * 2 + 0], xi[4 + half * 2 + 1]};
                        dx = xb.d;
                    }
                    wmma_f32x8 c = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_k0, bk0, c);
                    c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_k1, bk1, c);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[t][i] = fmaf(dw[i] * dx, c[i], acc[t][i]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (tok[t] >= 0) {
            float* dst = out + static_cast<size_t>(tok[t] * top_k + slot[t]) * H;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gm = m_base + half * 8 + i;
                if (gm < H) {
                    dst[gm] = acc[t][i] * w_sc[t];
                }
            }
        }
    }
#endif
}

__global__ void moe_reduce_down_tmp_kernel(
    const float* __restrict__ down_tmp, // [B, top_k, H]
    float* __restrict__ out,            // [B, H]
    int32_t top_k,
    int32_t H,
    int32_t B)
{
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (h >= H || b >= B) return;
    const float* base = down_tmp + static_cast<size_t>(b * top_k) * H + h;
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < top_k; ++k) {
        sum += base[static_cast<size_t>(k) * H];
    }
    out[static_cast<size_t>(b) * H + h] = sum;
}

// ============================================================================
// 11. Coalesced-uint4 Expert-Grouped MoE for Speculative Verify (B=2..8)
//     Reads each unique active expert's ROCmFP4 weights ONCE via uint4 LDS
//     and reuses across all t_rem (1..8) tokens routed to that expert!
// ============================================================================
template <int MAX_T>
__device__ __forceinline__ void dot_rocmfp4_q8_warp_indexed(
    const uint8_t* __restrict__ row_ptr,
    const BlockQ8* __restrict__ x_blocks,
    const int32_t* s_x_row,
    int32_t t_rem,
    uint4* s_w_warp,
    int32_t n_blocks,
    int lane_id,
    float (&accs)[MAX_T])
{
    constexpr int CHUNK_BLOCKS = 32;
    constexpr int CHUNK_U4 = (CHUNK_BLOCKS * sizeof(BlockRoCmFP4Fast)) / 16; // 34

#pragma unroll
    for (int t = 0; t < MAX_T; ++t) accs[t] = 0.0f;

    int ib_base = 0;
    for (; ib_base + CHUNK_BLOCKS <= n_blocks; ib_base += CHUNK_BLOCKS) {
        const uint4* w_u4 = reinterpret_cast<const uint4*>(
            row_ptr + static_cast<size_t>(ib_base) * sizeof(BlockRoCmFP4Fast));
        s_w_warp[lane_id] = w_u4[lane_id];
        if (lane_id < (CHUNK_U4 - WARP_SIZE)) {
            s_w_warp[WARP_SIZE + lane_id] = w_u4[WARP_SIZE + lane_id];
        }
        __asm__ __volatile__("" ::: "memory");

        const uint8_t* blk_ptr =
            reinterpret_cast<const uint8_t*>(s_w_warp) +
            static_cast<size_t>(lane_id) * sizeof(BlockRoCmFP4Fast);

        uint32_t q0, q1, q2, q3;
        std::memcpy(&q0, blk_ptr + 0,  4);
        std::memcpy(&q1, blk_ptr + 4,  4);
        std::memcpy(&q2, blk_ptr + 8,  4);
        std::memcpy(&q3, blk_ptr + 12, 4);
        const float dw = detail::ue4m3_half_finite_to_f32(blk_ptr[16]);

        const int2 v0 = detail::decode_rocmfp4_8_nibbles(q0);
        const int2 v1 = detail::decode_rocmfp4_8_nibbles(q1);
        const int2 v2 = detail::decode_rocmfp4_8_nibbles(q2);
        const int2 v3 = detail::decode_rocmfp4_8_nibbles(q3);

        for (int t = 0; t < t_rem; ++t) {
            const BlockQ8& xb = x_blocks[static_cast<size_t>(s_x_row[t]) * n_blocks + ib_base + lane_id];
            const int* x_i32 = reinterpret_cast<const int*>(xb.qs);
            int sumi = 0;
            sumi = detail::dp4a_i8(v0.x, x_i32[0], sumi);
            sumi = detail::dp4a_i8(v1.x, x_i32[1], sumi);
            sumi = detail::dp4a_i8(v2.x, x_i32[2], sumi);
            sumi = detail::dp4a_i8(v3.x, x_i32[3], sumi);
            sumi = detail::dp4a_i8(v0.y, x_i32[4], sumi);
            sumi = detail::dp4a_i8(v1.y, x_i32[5], sumi);
            sumi = detail::dp4a_i8(v2.y, x_i32[6], sumi);
            sumi = detail::dp4a_i8(v3.y, x_i32[7], sumi);
            accs[t] = fmaf(dw * xb.d, static_cast<float>(sumi), accs[t]);
        }
    }

    const int rem = n_blocks - ib_base;
    if (rem > 0 && lane_id < rem) {
        const uint8_t* blk_ptr =
            row_ptr + static_cast<size_t>(ib_base + lane_id) * sizeof(BlockRoCmFP4Fast);
        uint32_t q0, q1, q2, q3;
        std::memcpy(&q0, blk_ptr + 0,  4);
        std::memcpy(&q1, blk_ptr + 4,  4);
        std::memcpy(&q2, blk_ptr + 8,  4);
        std::memcpy(&q3, blk_ptr + 12, 4);
        const float dw = detail::ue4m3_half_finite_to_f32(blk_ptr[16]);

        const int2 v0 = detail::decode_rocmfp4_8_nibbles(q0);
        const int2 v1 = detail::decode_rocmfp4_8_nibbles(q1);
        const int2 v2 = detail::decode_rocmfp4_8_nibbles(q2);
        const int2 v3 = detail::decode_rocmfp4_8_nibbles(q3);

        for (int t = 0; t < t_rem; ++t) {
            const BlockQ8& xb = x_blocks[static_cast<size_t>(s_x_row[t]) * n_blocks + ib_base + lane_id];
            const int* x_i32 = reinterpret_cast<const int*>(xb.qs);
            int sumi = 0;
            sumi = detail::dp4a_i8(v0.x, x_i32[0], sumi);
            sumi = detail::dp4a_i8(v1.x, x_i32[1], sumi);
            sumi = detail::dp4a_i8(v2.x, x_i32[2], sumi);
            sumi = detail::dp4a_i8(v3.x, x_i32[3], sumi);
            sumi = detail::dp4a_i8(v0.y, x_i32[4], sumi);
            sumi = detail::dp4a_i8(v1.y, x_i32[5], sumi);
            sumi = detail::dp4a_i8(v2.y, x_i32[6], sumi);
            sumi = detail::dp4a_i8(v3.y, x_i32[7], sumi);
            accs[t] = fmaf(dw * xb.d, static_cast<float>(sumi), accs[t]);
        }
    }

    for (int t = 0; t < t_rem; ++t) {
        accs[t] = detail::warp_reduce_sum(accs[t]);
    }
}

__global__ void moe_gate_up_situ_rocmfp4_q8_verify_grouped_kernel(
    const uint8_t* __restrict__ w13_base,
    const BlockQ8* __restrict__ x_blocks,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_rem,
    const int32_t* __restrict__ num_tiles,
    BlockQ8* __restrict__ act_q8_out,
    int32_t top_k,
    int32_t H,
    int32_t I,
    float inv_g, float cap_g, float inv_u, float cap_u)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= num_tiles[0]) return;

    constexpr int WARPS = 8;
    constexpr int MAX_T = 8;
    __shared__ uint4 s_w[WARPS][34];
    __shared__ float s_act[MAX_T][32];
    __shared__ int32_t s_tok[MAX_T];
    __shared__ int32_t s_slot[MAX_T];

    const int expert = tile_expert[tile_id];
    const int t_rem = min(MAX_T, tile_rem[tile_id]);
    const int off = exp_offsets[expert];

    if (threadIdx.x < t_rem) {
        s_tok[threadIdx.x] = sorted_tok[off + threadIdx.x];
        s_slot[threadIdx.x] = sorted_slot[off + threadIdx.x];
    }
    __syncthreads();

    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int q8_blk = blockIdx.x;

    const int32_t n_blocks = H / QK_ROCMFP4;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * sizeof(BlockRoCmFP4Fast);
    const uint8_t* exp_ptr = w13_base + static_cast<size_t>(expert) * (static_cast<size_t>(2 * I) * row_bytes);

    float g[MAX_T], u[MAX_T];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int local_row = warp_id + r * WARPS;
        const int i_row = q8_blk * 32 + local_row;
        dot_rocmfp4_q8_warp_indexed<MAX_T>(
            exp_ptr + static_cast<size_t>(i_row) * row_bytes,
            x_blocks, s_tok, t_rem, s_w[warp_id], n_blocks, lane_id, g);
        dot_rocmfp4_q8_warp_indexed<MAX_T>(
            exp_ptr + static_cast<size_t>(I + i_row) * row_bytes,
            x_blocks, s_tok, t_rem, s_w[warp_id], n_blocks, lane_id, u);
        if (lane_id == 0) {
            for (int t = 0; t < t_rem; ++t) {
                s_act[t][local_row] = softcapped_swiglu_b(g[t], u[t], inv_g, cap_g, inv_u, cap_u);
            }
        }
    }
    __syncthreads();

    // All t_rem (1..8) tokens quantized in parallel by warps 0..t_rem-1
    if (warp_id < t_rem) {
        const int32_t n_q8_per_exp = I / 32;
        const int32_t out_ib = (s_tok[warp_id] * top_k + s_slot[warp_id]) * n_q8_per_exp + q8_blk;
        detail::quantize_warp_q8(s_act[warp_id][lane_id], out_ib, lane_id, act_q8_out);
    }
}

__global__ void moe_down_weighted_rocmfp4_verify_grouped_kernel(
    const uint8_t* __restrict__ w2_base,
    const BlockQ8* __restrict__ act_q8,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const float* __restrict__ sorted_weight,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_rem,
    const int32_t* __restrict__ num_tiles,
    float* __restrict__ down_tmp,
    int32_t top_k,
    int32_t H,
    int32_t I)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= num_tiles[0]) return;

    constexpr int MAX_T = 8;
    __shared__ uint4 s_w[WARPS_PER_BLOCK][34];
    __shared__ int32_t s_x_row[MAX_T];
    __shared__ float s_w_sc[MAX_T];

    const int expert = tile_expert[tile_id];
    const int t_rem = min(MAX_T, tile_rem[tile_id]);
    const int off = exp_offsets[expert];

    if (threadIdx.x < t_rem) {
        s_x_row[threadIdx.x] = sorted_tok[off + threadIdx.x] * top_k + sorted_slot[off + threadIdx.x];
        s_w_sc[threadIdx.x] = sorted_weight[off + threadIdx.x];
    }
    __syncthreads();

    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int h_row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (h_row >= H) return;

    const int32_t n_blocks = I / QK_ROCMFP4;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * sizeof(BlockRoCmFP4Fast);
    const uint8_t* row_ptr =
        w2_base + static_cast<size_t>(expert) * (static_cast<size_t>(H) * row_bytes) +
        static_cast<size_t>(h_row) * row_bytes;

    float accs[MAX_T];
    dot_rocmfp4_q8_warp_indexed<MAX_T>(
        row_ptr, act_q8, s_x_row, t_rem, s_w[warp_id], n_blocks, lane_id, accs);

    if (lane_id == 0) {
        for (int t = 0; t < t_rem; ++t) {
            down_tmp[static_cast<size_t>(s_x_row[t]) * H + h_row] = accs[t] * s_w_sc[t];
        }
    }
}

} // namespace

// ============================================================================
// Host Launchers
// ============================================================================

void launch_embed_q8_0_batch(
    const void* d_table_q8_0, const int32_t* d_token_ids, int32_t dim, float* d_out, int32_t B, hipStream_t stream)
{
    hipLaunchKernelGGL(
        embed_q8_0_batch_kernel,
        dim3((dim + 255) / 256, B), dim3(256), 0, stream,
        reinterpret_cast<const uint8_t*>(d_table_q8_0), d_token_ids, dim, d_out);
}

void launch_embed_bf16_batch(
    const uint16_t* d_table_bf16, const int32_t* d_token_ids, int32_t dim, float* d_out, int32_t B, hipStream_t stream)
{
    hipLaunchKernelGGL(
        embed_bf16_batch_kernel,
        dim3((dim + 255) / 256, B), dim3(256), 0, stream,
        d_table_bf16, d_token_ids, dim, d_out);
}

// Zero-LDS RDNA 4 (gfx1201) i8a8 INT8 WMMA GEMM for Q8_0 weights x BlockQ8 activations
// Accelerates DFlash2 (B=7..12) and batched Q8_0 projections with 0 LDS and 0 __syncthreads!
template <int B_TILES>
__global__ void gemm_q8_0_q8_wmma_kernel(
    const uint8_t* __restrict__ w_q8_0,
    const BlockQ8* __restrict__ x_q8,
    float* __restrict__ y,
    int32_t M,
    int32_t n_blocks,
    int32_t B)
{
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr int WPB = 4;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x & 31;
    const int m_base = (blockIdx.x * WPB + warp_id) * 16;
    const int b_base = blockIdx.y * (B_TILES * 16);
    const int m_self = m_base + (lane_id & 15);
    const int half = lane_id >> 4;

    float acc[B_TILES][8];
#pragma unroll
    for (int t = 0; t < B_TILES; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;
    }

    const uint8_t* w_row = (m_self < M)
        ? (w_q8_0 + static_cast<size_t>(m_self) * n_blocks * sizeof(BlockQ8_0))
        : nullptr;

    for (int ib = 0; ib < n_blocks; ++ib) {
        wmma_i32x2 a_k0 = {0, 0};
        wmma_i32x2 a_k1 = {0, 0};
        float d_w_self = 0.0f;
        if (w_row != nullptr) {
            const uint8_t* bp = w_row + static_cast<size_t>(ib) * sizeof(BlockQ8_0);
            uint16_t dh_bits;
            std::memcpy(&dh_bits, bp, 2);
            d_w_self = __half2float(*reinterpret_cast<const __half*>(&dh_bits));
            int32_t q0, q1, q2, q3;
            std::memcpy(&q0, bp + 2 + half * 8 + 0, 4);
            std::memcpy(&q1, bp + 2 + half * 8 + 4, 4);
            std::memcpy(&q2, bp + 18 + half * 8 + 0, 4);
            std::memcpy(&q3, bp + 18 + half * 8 + 4, 4);
            a_k0 = {q0, q1};
            a_k1 = {q2, q3};
        }
        float dw[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) dw[i] = __shfl(d_w_self, half * 8 + i, WARP_SIZE);

#pragma unroll
        for (int t = 0; t < B_TILES; ++t) {
            const int bt = b_base + t * 16 + (lane_id & 15);
            wmma_i32x2 b_k0 = {0, 0};
            wmma_i32x2 b_k1 = {0, 0};
            float dx = 0.0f;
            if (bt < B) {
                const BlockQ8& xb = x_q8[static_cast<size_t>(bt) * n_blocks + ib];
                const int32_t* x_i32 = reinterpret_cast<const int32_t*>(xb.qs);
                b_k0 = {x_i32[half * 2 + 0], x_i32[half * 2 + 1]};
                b_k1 = {x_i32[4 + half * 2 + 0], x_i32[4 + half * 2 + 1]};
                dx = xb.d;
            }
            wmma_i32x8 c = {0, 0, 0, 0, 0, 0, 0, 0};
            c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_k0, true, b_k0, c, false);
            c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_k1, true, b_k1, c, false);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[t][i] = fmaf(dw[i] * dx, static_cast<float>(c[i]), acc[t][i]);
            }
        }
    }

    const int out_m0 = m_base + half * 8;
#pragma unroll
    for (int t = 0; t < B_TILES; ++t) {
        const int bt = b_base + t * 16 + (lane_id & 15);
        if (bt < B) {
            float* dst = y + static_cast<size_t>(bt) * M + out_m0;
            if (out_m0 + 7 < M) {
                *reinterpret_cast<float4*>(dst + 0) = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
                *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[t][4], acc[t][5], acc[t][6], acc[t][7]);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (out_m0 + i < M) dst[i] = acc[t][i];
                }
            }
        }
    }
#endif
}

// Intra-WG Cooperative Split-K (DKS warps per 16x16 tile) for small-M Q8_0 INT8 WMMA (B in 5..16).
// Eliminates CU starvation on DFlash-2 conv_proj (M=1664, K=6656 -> 104 WGs instead of 26).
template <int DKS>
__global__ __attribute__((amdgpu_flat_work_group_size(DKS * 32, DKS * 32)))
void gemm_q8_0_q8_wmma_dks_kernel(
    const uint8_t* __restrict__ w_q8_0,
    const BlockQ8* __restrict__ x_q8,
    float* __restrict__ y,
    int32_t M,
    int32_t n_blocks,
    int32_t B)
{
#if defined(__gfx1201__) || defined(__gfx1200__)
    __shared__ float s_acc[DKS][32][8];
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int sub = lane_id & 15;
    const int half = lane_id >> 4;
    const int m_base = blockIdx.x * 16;
    const int b_base = blockIdx.y * 16;
    const int m_self = m_base + sub;
    const int bt = b_base + sub;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint8_t* w_row = (m_self < M)
        ? (w_q8_0 + static_cast<size_t>(m_self) * n_blocks * sizeof(BlockQ8_0))
        : nullptr;
    const BlockQ8* x_row = (bt < B) ? (x_q8 + static_cast<size_t>(bt) * n_blocks) : nullptr;

    for (int ib = warp_id; ib < n_blocks; ib += DKS) {
        wmma_i32x2 a_k0 = {0, 0};
        wmma_i32x2 a_k1 = {0, 0};
        float d_w_self = 0.0f;
        if (w_row != nullptr) {
            const uint8_t* bp = w_row + static_cast<size_t>(ib) * sizeof(BlockQ8_0);
            uint16_t dh_bits;
            std::memcpy(&dh_bits, bp, 2);
            d_w_self = __half2float(*reinterpret_cast<const __half*>(&dh_bits));
            int32_t q0, q1, q2, q3;
            std::memcpy(&q0, bp + 2 + half * 8 + 0, 4);
            std::memcpy(&q1, bp + 2 + half * 8 + 4, 4);
            std::memcpy(&q2, bp + 18 + half * 8 + 0, 4);
            std::memcpy(&q3, bp + 18 + half * 8 + 4, 4);
            a_k0 = {q0, q1};
            a_k1 = {q2, q3};
        }
        float dw[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) dw[i] = __shfl(d_w_self, half * 8 + i, WARP_SIZE);

        wmma_i32x2 b_k0 = {0, 0};
        wmma_i32x2 b_k1 = {0, 0};
        float dx = 0.0f;
        if (x_row != nullptr) {
            const BlockQ8& xb = x_row[ib];
            const int32_t* x_i32 = reinterpret_cast<const int32_t*>(xb.qs);
            b_k0 = {x_i32[half * 2 + 0], x_i32[half * 2 + 1]};
            b_k1 = {x_i32[4 + half * 2 + 0], x_i32[4 + half * 2 + 1]};
            dx = xb.d;
        }
        wmma_i32x8 c = {0, 0, 0, 0, 0, 0, 0, 0};
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_k0, true, b_k0, c, false);
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_k1, true, b_k1, c, false);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(dw[i] * dx, static_cast<float>(c[i]), acc[i]);
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) s_acc[warp_id][lane_id][i] = acc[i];
    __syncthreads();

    if (warp_id == 0 && bt < B) {
        const int out_m0 = m_base + half * 8;
        float tot[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < DKS; ++w) s += s_acc[w][lane_id][i];
            tot[i] = s;
        }
        float* dst = y + static_cast<size_t>(bt) * M + out_m0;
        if (out_m0 + 7 < M) {
            *reinterpret_cast<float4*>(dst + 0) = make_float4(tot[0], tot[1], tot[2], tot[3]);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(tot[4], tot[5], tot[6], tot[7]);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (out_m0 + i < M) dst[i] = tot[i];
            }
        }
    }
#endif
}

void launch_gemm_q8_0_q8_batch(
    const void* d_weight_q8_0, const BlockQ8* d_x_q8, float* d_y, int32_t M, int32_t K, int32_t B, hipStream_t stream,
    bool allow_small_b_wmma)
{
    if (B >= 64) {
        const dim3 grid((M + 63) / 64, (B + 63) / 64);
        gemm_q8_0_q8_wmma_kernel<4><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(d_weight_q8_0), d_x_q8, d_y, M, K / 32, B);
        ARKUNA_HIP_CHECK(hipGetLastError());
        return;
    }
    if (B >= 17) {
        const dim3 grid((M + 63) / 64, (B + 31) / 32);
        gemm_q8_0_q8_wmma_kernel<2><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(d_weight_q8_0), d_x_q8, d_y, M, K / 32, B);
        ARKUNA_HIP_CHECK(hipGetLastError());
        return;
    }
    if (B >= 5 && (B >= 9 || allow_small_b_wmma)) {
        const int32_t n_blocks = K / 32;
        const int32_t tiles_m = (M + 15) / 16;
        const int32_t tiles_b = (B + 15) / 16;
        const int32_t tiles16 = tiles_m * tiles_b;
        if ((tiles16 <= 256 && n_blocks >= 64) || (tiles16 <= 640 && n_blocks >= 256)) {
            const dim3 grid(tiles_m, tiles_b);
            gemm_q8_0_q8_wmma_dks_kernel<4><<<grid, 4 * WARP_SIZE, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(d_weight_q8_0), d_x_q8, d_y, M, n_blocks, B);
            ARKUNA_HIP_CHECK(hipGetLastError());
            return;
        }
        const dim3 grid((M + 63) / 64, (B + 15) / 16);
        gemm_q8_0_q8_wmma_kernel<1><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(d_weight_q8_0), d_x_q8, d_y, M, n_blocks, B);
        ARKUNA_HIP_CHECK(hipGetLastError());
        return;
    }
    constexpr int B_TILE = 8;
    const dim3 block(WARPS_PER_BLOCK * WARP_SIZE);
    const dim3 grid((M + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, (B + B_TILE - 1) / B_TILE);
    hipLaunchKernelGGL(
        gemm_q8_0_q8_batch_kernel, grid, block, 0, stream,
        reinterpret_cast<const uint8_t*>(d_weight_q8_0), d_x_q8, d_y, M, K / 32, B);
}

void launch_gemm_rocmfp4_q8_batch(
    const void* d_weight_fp4, const BlockQ8* d_x_q8, float* d_y, int32_t M, int32_t K, int32_t B, hipStream_t stream)
{
    if ((B % 64) == 0 && B >= 256 && M >= 2048) {
        const dim3 grid((M + 63) / 64, B / 64);
        hipLaunchKernelGGL(
            gemm_rocmfp4_q8_wmma_b64_kernel, grid, dim3(128), 0, stream,
            reinterpret_cast<const uint8_t*>(d_weight_fp4), d_x_q8, d_y, M, K);
        return;
    }
    if ((B % 32) == 0 && B >= 32) {
        const dim3 grid((M + 63) / 64, B / 32);
        hipLaunchKernelGGL(
            gemm_rocmfp4_q8_wmma_b32_kernel, grid, dim3(128), 0, stream,
            reinterpret_cast<const uint8_t*>(d_weight_fp4), d_x_q8, d_y, M, K);
        return;
    }
    if ((B % 16) == 0 && B >= 16) {
        const dim3 grid((M + 63) / 64, B / 16);
        hipLaunchKernelGGL(
            gemm_rocmfp4_q8_wmma_b16_kernel, grid, dim3(128), 0, stream,
            reinterpret_cast<const uint8_t*>(d_weight_fp4), d_x_q8, d_y, M, K);
        return;
    }
    constexpr int B_TILE = 8;
    const dim3 block(WARPS_PER_BLOCK * WARP_SIZE);
    const dim3 grid((M + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, (B + B_TILE - 1) / B_TILE);
    hipLaunchKernelGGL(
        gemm_rocmfp4_q8_batch_kernel, grid, block, 0, stream,
        reinterpret_cast<const uint8_t*>(d_weight_fp4), d_x_q8, d_y, M, K / QK_ROCMFP4, B);
}

void launch_gemm_rocmfp4_q8_triple_batch(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const void* d_w2, float* d_y2, int32_t M2,
    const BlockQ8* d_x_q8, int32_t K, int32_t B, hipStream_t stream)
{
    if ((B % 16) == 0 && B >= 16) {
        launch_gemm_rocmfp4_q8_batch(d_w0, d_x_q8, d_y0, M0, K, B, stream);
        launch_gemm_rocmfp4_q8_batch(d_w1, d_x_q8, d_y1, M1, K, B, stream);
        launch_gemm_rocmfp4_q8_batch(d_w2, d_x_q8, d_y2, M2, K, B, stream);
        return;
    }
    constexpr int B_TILE = 8;
    const int32_t total_m = M0 + M1 + M2;
    const dim3 block(WARPS_PER_BLOCK * WARP_SIZE);
    const dim3 grid((total_m + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, (B + B_TILE - 1) / B_TILE);
    hipLaunchKernelGGL(
        gemm_rocmfp4_q8_triple_batch_kernel, grid, block, 0, stream,
        reinterpret_cast<const uint8_t*>(d_w0), d_y0, M0,
        reinterpret_cast<const uint8_t*>(d_w1), d_y1, M1,
        reinterpret_cast<const uint8_t*>(d_w2), d_y2, M2,
        d_x_q8, K / QK_ROCMFP4, B);
}

void launch_gemm_rocmfp4_fp8_batch(
    const void* d_weight_fp4, const BlockQ8* d_x_fp8, float* d_y, int32_t M, int32_t K, int32_t B, hipStream_t stream)
{
    if ((K % 64) == 0) {
        if ((B % 128) == 0 && B >= 128 && M >= 16384) {
            const dim3 grid((M + 127) / 128, B / 128);
            hipLaunchKernelGGL(
                (gemm_rocmfp4_fp8_wmma_tiled_kernel<128, 128, 4, 2>), grid, dim3(256), 0, stream,
                reinterpret_cast<const uint8_t*>(d_weight_fp4), d_x_fp8, d_y, M, K);
            return;
        }
        if ((B % 64) == 0 && B >= 64 && M >= 2048) {
            const dim3 grid((M + 127) / 128, B / 64);
            hipLaunchKernelGGL(
                (gemm_rocmfp4_fp8_wmma_tiled_kernel<64, 128, 2, 4>), grid, dim3(256), 0, stream,
                reinterpret_cast<const uint8_t*>(d_weight_fp4), d_x_fp8, d_y, M, K);
            return;
        }
        if ((B % 64) == 0 && B >= 64) {
            const dim3 grid((M + 63) / 64, B / 64);
            hipLaunchKernelGGL(
                (gemm_rocmfp4_fp8_wmma_tiled_kernel<64, 64, 2, 2>), grid, dim3(128), 0, stream,
                reinterpret_cast<const uint8_t*>(d_weight_fp4), d_x_fp8, d_y, M, K);
            return;
        }
    }
    if ((B % 64) == 0 && B >= 256 && M >= 2048) {
        const dim3 grid((M + 63) / 64, B / 64);
        hipLaunchKernelGGL(
            gemm_rocmfp4_fp8_wmma_b64_kernel, grid, dim3(128), 0, stream,
            reinterpret_cast<const uint8_t*>(d_weight_fp4), d_x_fp8, d_y, M, K);
        return;
    }
    const dim3 grid((M + 63) / 64, B / 32);
    hipLaunchKernelGGL(
        gemm_rocmfp4_fp8_wmma_b32_kernel, grid, dim3(128), 0, stream,
        reinterpret_cast<const uint8_t*>(d_weight_fp4), d_x_fp8, d_y, M, K);
}

void launch_gemm_rocmfp4_wperm_fp8_batch(
    const void* d_wperm_fp4, const BlockQ8* d_x_fp8, float* d_y, int32_t M, int32_t K, int32_t B, hipStream_t stream)
{
    const auto* w = reinterpret_cast<const uint8_t*>(d_wperm_fp4);
    if ((B % 128) == 0 && B >= 128 && M >= 16384) {
        const dim3 grid((M + 127) / 128, B / 128);
        hipLaunchKernelGGL(
            (gemm_rocmfp4_wperm_fp8_wmma_lds_b_kernel<128, 128, 4, 2>), grid, dim3(256), 0, stream,
            w, d_x_fp8, d_y, M, K);
        return;
    }
    if ((B % 64) == 0 && B >= 64 && M >= 2048) {
        const dim3 grid((M + 127) / 128, B / 64);
        hipLaunchKernelGGL(
            (gemm_rocmfp4_wperm_fp8_wmma_lds_b_kernel<64, 128, 2, 4>), grid, dim3(256), 0, stream,
            w, d_x_fp8, d_y, M, K);
        return;
    }
    if ((B % 64) == 0 && B >= 64) {
        const dim3 grid((M + 63) / 64, B / 64);
        hipLaunchKernelGGL(
            (gemm_rocmfp4_wperm_fp8_wmma_lds_b_kernel<64, 64, 2, 2>), grid, dim3(128), 0, stream,
            w, d_x_fp8, d_y, M, K);
        return;
    }
    if ((B % 32) == 0 && B >= 32 && M >= 8192) {
        const dim3 grid((M + 127) / 128, B / 32);
        hipLaunchKernelGGL(
            (gemm_rocmfp4_wperm_fp8_wmma_tiled_kernel<32, 128, 1, 4>), grid, dim3(128), 0, stream,
            w, d_x_fp8, d_y, M, K);
        return;
    }
    const dim3 grid((M + 63) / 64, B / 32);
    hipLaunchKernelGGL(
        (gemm_rocmfp4_wperm_fp8_wmma_tiled_kernel<32, 64, 1, 2>), grid, dim3(64), 0, stream,
        w, d_x_fp8, d_y, M, K);
}

namespace {

template <int N_MATS>
void dispatch_gemm_rocmfp4_wperm_fp8_multi_impl(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const void* d_w2, float* d_y2, int32_t M2,
    const void* d_w3, float* d_y3, int32_t M3,
    const BlockQ8* d_x_fp8, int32_t K, int32_t B, hipStream_t stream)
{
    const auto* w0 = reinterpret_cast<const uint8_t*>(d_w0);
    const auto* w1 = reinterpret_cast<const uint8_t*>(d_w1);
    const auto* w2 = reinterpret_cast<const uint8_t*>(d_w2);
    const auto* w3 = reinterpret_cast<const uint8_t*>(d_w3);
    const int32_t m_total = M0 + M1 + ((N_MATS >= 3) ? M2 : 0) + ((N_MATS >= 4) ? M3 : 0);

    auto aligned_all = [&](int32_t bn) -> bool {
        if ((M0 % bn) != 0 || (M1 % bn) != 0) return false;
        if constexpr (N_MATS >= 3) { if ((M2 % bn) != 0) return false; }
        if constexpr (N_MATS >= 4) { if ((M3 % bn) != 0) return false; }
        return true;
    };

    if ((B % 128) == 0 && B >= 128 && m_total >= 16384 && aligned_all(128)) {
        const dim3 grid(m_total / 128, B / 128);
        hipLaunchKernelGGL(
            (gemm_rocmfp4_wperm_fp8_wmma_lds_b_multi_kernel<128, 128, 4, 2, N_MATS>), grid, dim3(256), 0, stream,
            w0, d_y0, M0, w1, d_y1, M1, w2, d_y2, M2, w3, d_y3, M3, d_x_fp8, K);
        return;
    }
    if ((B % 64) == 0 && B >= 64 && m_total >= 2048 && aligned_all(128)) {
        const dim3 grid(m_total / 128, B / 64);
        hipLaunchKernelGGL(
            (gemm_rocmfp4_wperm_fp8_wmma_lds_b_multi_kernel<64, 128, 2, 4, N_MATS>), grid, dim3(256), 0, stream,
            w0, d_y0, M0, w1, d_y1, M1, w2, d_y2, M2, w3, d_y3, M3, d_x_fp8, K);
        return;
    }
    if ((B % 64) == 0 && B >= 64 && aligned_all(64)) {
        const dim3 grid(m_total / 64, B / 64);
        hipLaunchKernelGGL(
            (gemm_rocmfp4_wperm_fp8_wmma_lds_b_multi_kernel<64, 64, 2, 2, N_MATS>), grid, dim3(128), 0, stream,
            w0, d_y0, M0, w1, d_y1, M1, w2, d_y2, M2, w3, d_y3, M3, d_x_fp8, K);
        return;
    }
    if ((B % 32) == 0 && B >= 32 && m_total >= 8192 && aligned_all(128)) {
        const dim3 grid(m_total / 128, B / 32);
        hipLaunchKernelGGL(
            (gemm_rocmfp4_wperm_fp8_wmma_tiled_multi_kernel<32, 128, 1, 4, N_MATS>), grid, dim3(128), 0, stream,
            w0, d_y0, M0, w1, d_y1, M1, w2, d_y2, M2, w3, d_y3, M3, d_x_fp8, K);
        return;
    }
    if ((B % 32) == 0 && B >= 32 && aligned_all(64)) {
        const dim3 grid(m_total / 64, B / 32);
        hipLaunchKernelGGL(
            (gemm_rocmfp4_wperm_fp8_wmma_tiled_multi_kernel<32, 64, 1, 2, N_MATS>), grid, dim3(64), 0, stream,
            w0, d_y0, M0, w1, d_y1, M1, w2, d_y2, M2, w3, d_y3, M3, d_x_fp8, K);
        return;
    }

    // Fallback when any M_i is not divisible by BN
    launch_gemm_rocmfp4_wperm_fp8_batch(d_w0, d_x_fp8, d_y0, M0, K, B, stream);
    launch_gemm_rocmfp4_wperm_fp8_batch(d_w1, d_x_fp8, d_y1, M1, K, B, stream);
    if constexpr (N_MATS >= 3) {
        launch_gemm_rocmfp4_wperm_fp8_batch(d_w2, d_x_fp8, d_y2, M2, K, B, stream);
    }
    if constexpr (N_MATS >= 4) {
        launch_gemm_rocmfp4_wperm_fp8_batch(d_w3, d_x_fp8, d_y3, M3, K, B, stream);
    }
}

} // namespace

void launch_gemm_rocmfp4_wperm_fp8_pair_batch(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const BlockQ8* d_x_fp8, int32_t K, int32_t B, hipStream_t stream)
{
    dispatch_gemm_rocmfp4_wperm_fp8_multi_impl<2>(
        d_w0, d_y0, M0, d_w1, d_y1, M1, nullptr, nullptr, 0, nullptr, nullptr, 0, d_x_fp8, K, B, stream);
}

void launch_gemm_rocmfp4_wperm_fp8_triple_batch(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const void* d_w2, float* d_y2, int32_t M2,
    const BlockQ8* d_x_fp8, int32_t K, int32_t B, hipStream_t stream)
{
    dispatch_gemm_rocmfp4_wperm_fp8_multi_impl<3>(
        d_w0, d_y0, M0, d_w1, d_y1, M1, d_w2, d_y2, M2, nullptr, nullptr, 0, d_x_fp8, K, B, stream);
}

void launch_gemm_rocmfp4_wperm_fp8_quad_batch(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const void* d_w2, float* d_y2, int32_t M2,
    const void* d_w3, float* d_y3, int32_t M3,
    const BlockQ8* d_x_fp8, int32_t K, int32_t B, hipStream_t stream)
{
    dispatch_gemm_rocmfp4_wperm_fp8_multi_impl<4>(
        d_w0, d_y0, M0, d_w1, d_y1, M1, d_w2, d_y2, M2, d_w3, d_y3, M3, d_x_fp8, K, B, stream);
}

void launch_gemm_rocmfp4_fp8_triple_batch(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const void* d_w2, float* d_y2, int32_t M2,
    const BlockQ8* d_x_fp8, int32_t K, int32_t B, hipStream_t stream)
{
    launch_gemm_rocmfp4_fp8_batch(d_w0, d_x_fp8, d_y0, M0, K, B, stream);
    launch_gemm_rocmfp4_fp8_batch(d_w1, d_x_fp8, d_y1, M1, K, B, stream);
    launch_gemm_rocmfp4_fp8_batch(d_w2, d_x_fp8, d_y2, M2, K, B, stream);
}

void launch_gemm_q8_0_f32_batch(
    const void* d_weight_q8_0, const float* d_x_f32, float* d_y, int32_t M, int32_t K, int32_t B, hipStream_t stream)
{
    constexpr int B_TILE = 8;
    const dim3 block(WARPS_PER_BLOCK * WARP_SIZE);
    const dim3 grid((M + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, (B + B_TILE - 1) / B_TILE);
    hipLaunchKernelGGL(
        gemm_q8_0_f32_batch_kernel, grid, block, 0, stream,
        reinterpret_cast<const uint8_t*>(d_weight_q8_0), d_x_f32, d_y, M, K / 32, B);
}

void launch_gemm_q8_0_q8_quad_batch(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const void* d_w2, float* d_y2, int32_t M2,
    const void* d_w3, float* d_y3, int32_t M3,
    const BlockQ8* d_x_q8, int32_t K, int32_t B, hipStream_t stream)
{
    constexpr int B_TILE = 8;
    const int32_t total_m = M0 + M1 + M2 + M3;
    const dim3 block(WARPS_PER_BLOCK * WARP_SIZE);
    const dim3 grid((total_m + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, (B + B_TILE - 1) / B_TILE);
    hipLaunchKernelGGL(
        gemm_q8_0_q8_quad_batch_kernel, grid, block, 0, stream,
        reinterpret_cast<const uint8_t*>(d_w0), d_y0, M0,
        reinterpret_cast<const uint8_t*>(d_w1), d_y1, M1,
        reinterpret_cast<const uint8_t*>(d_w2), d_y2, M2,
        reinterpret_cast<const uint8_t*>(d_w3), d_y3, M3,
        d_x_q8, K / 32, B);
}

void launch_attn_res_mix_with_cur_batch(
    const float* d_block_norms, int32_t n_blocks, const float* d_cur, const float* d_queries,
    float* d_out, int32_t n_queries, int32_t H, int32_t B, float eps, hipStream_t stream)
{
    hipLaunchKernelGGL(
        attn_res_mix_with_cur_batch_kernel,
        dim3(n_queries, B), dim3(256), 0, stream,
        d_block_norms, n_blocks, d_cur, d_queries, d_out, H, B, eps, 1.0f / std::sqrt(static_cast<float>(H)));
}

void launch_attn_res_mix_batch(
    const float* d_norm_states, const float* d_queries, float* d_out,
    int32_t n_states, int32_t n_queries, int32_t H, int32_t B, hipStream_t stream)
{
    hipLaunchKernelGGL(
        attn_res_mix_batch_kernel,
        dim3(n_queries, B), dim3(256), 0, stream,
        d_norm_states, d_queries, d_out, n_states, H, B, 1.0f / std::sqrt(static_cast<float>(H)));
}

void launch_concat_rmsnorm_q8_2x_batch(
    const float* d_a, const float* d_b, BlockQ8* d_q8_out, int32_t H, int32_t B, float eps, hipStream_t stream)
{
    hipLaunchKernelGGL(
        concat_rmsnorm_q8_2x_batch_kernel,
        dim3(2, B), dim3(256), 0, stream,
        d_a, d_b, d_q8_out, H, eps);
}

void launch_loop_control_gain_forget_apply_q8_0_batch(
    const void* d_w_gain_q8_0, const void* d_w_forget_q8_0,
    const float* d_gate_f32, const float* d_msg, float* d_vec_io,
    int32_t H, int32_t R, int32_t B, hipStream_t stream)
{
    hipLaunchKernelGGL(
        loop_control_gain_forget_apply_q8_0_batch_kernel,
        dim3((H + 255) / 256, B), dim3(256), 0, stream,
        reinterpret_cast<const uint8_t*>(d_w_gain_q8_0),
        reinterpret_cast<const uint8_t*>(d_w_forget_q8_0),
        d_gate_f32, d_msg, d_vec_io, H, R / 32);
}

void launch_shortconv_batch_add(
    const float* d_cur, const float* d_static_w, const float* d_dyn_taps,
    const float* d_residual_add, float* d_state, float* d_out,
    int32_t C, int32_t B, int32_t n_heads, hipStream_t stream,
    float* d_state_snaps, size_t snap_stride_floats)
{
    const int32_t head_dim = (d_dyn_taps != nullptr && n_heads > 0) ? (C / n_heads) : C;
    const float inv_sqrt = (d_dyn_taps != nullptr) ? (1.0f / 3.0f) : (1.0f / std::sqrt(5.0f));
    if (d_state_snaps == nullptr && B >= 16) {
        hipLaunchKernelGGL(
            shortconv_prefill_parallel_add_kernel,
            dim3((C + 255) / 256, B), dim3(256), 0, stream,
            d_cur, d_static_w, d_dyn_taps, d_residual_add, d_state, d_out,
            C, B, n_heads, head_dim, inv_sqrt);
        hipLaunchKernelGGL(
            shortconv_update_state_kernel,
            dim3((C + 255) / 256), dim3(256), 0, stream,
            d_cur, d_state, C, B);
        return;
    }
    hipLaunchKernelGGL(
        shortconv_batch_add_kernel,
        dim3((C + 255) / 256), dim3(256), 0, stream,
        d_cur, d_static_w, d_dyn_taps, d_residual_add, d_state, d_out,
        C, B, n_heads, head_dim, inv_sqrt, d_state_snaps, snap_stride_floats);
}

void launch_l2_clip_scale_heads_batch(
    float* d_x, const float* d_scale, int32_t pos0, int32_t n_heads, int32_t head_dim, int32_t B,
    float threshold, bool apply_log_tau, float log_scale_floor, float log_scale_alpha, hipStream_t stream,
    const int32_t* d_pos0)
{
    hipLaunchKernelGGL(
        l2_clip_scale_heads_batch_kernel,
        dim3(n_heads, B), dim3(WARP_SIZE), 0, stream,
        d_x, d_scale, pos0, d_pos0, n_heads, head_dim, threshold,
        apply_log_tau, 1.0f / log_scale_floor, log_scale_alpha);
}

void launch_rel_attention_prefill_batch(
    const float* d_q, const float* d_k_cur, const float* d_v_cur,
    const float* d_r, const float* d_rel_proj, const float* d_sink,
    __half* d_k_cache, __half* d_v_cache, float* d_out,
    int32_t pos0, int32_t B, int32_t n_heads, int32_t n_kv_heads, int32_t head_dim,
    int32_t d_rel, int32_t rel_extent, int32_t swa_window, int32_t cache_cap, hipStream_t stream,
    const int32_t* d_pos0)
{
    const int32_t kv_dim = n_kv_heads * head_dim;
    hipLaunchKernelGGL(
        kv_cache_store_batch_f32_to_f16_kernel,
        dim3((kv_dim + 255) / 256, B), dim3(256), 0, stream,
        d_k_cur, d_v_cur, d_k_cache, d_v_cache, pos0, d_pos0, cache_cap, kv_dim);

    if (B >= 32 && head_dim == 128 && d_rel == 16) {
        static const int attn_fp8_mode = []() {
            const char* env = std::getenv("ARKUNA_ATTN_FP8");
            if (!env) return 2; // Default: R4D Transposed Full FP8 QK + PV
            return std::atoi(env);
        }();
        if (attn_fp8_mode == 2) {
            hipLaunchKernelGGL(
                rel_attention_prefill_wmma_fp8_kernel<true>,
                dim3(n_heads, (B + 63) / 64), dim3(128), 0, stream,
                d_q, d_r, d_rel_proj, d_sink, d_k_cache, d_v_cache, d_out,
                pos0, d_pos0, B, n_heads, n_kv_heads, d_rel, rel_extent, swa_window, cache_cap,
                1.0f / std::sqrt(static_cast<float>(head_dim)));
        } else if (attn_fp8_mode == 1) {
            hipLaunchKernelGGL(
                rel_attention_prefill_wmma_fp8_kernel<false>,
                dim3(n_heads, (B + 63) / 64), dim3(128), 0, stream,
                d_q, d_r, d_rel_proj, d_sink, d_k_cache, d_v_cache, d_out,
                pos0, d_pos0, B, n_heads, n_kv_heads, d_rel, rel_extent, swa_window, cache_cap,
                1.0f / std::sqrt(static_cast<float>(head_dim)));
        } else {
            hipLaunchKernelGGL(
                rel_attention_prefill_wmma_kernel,
                dim3(n_heads, (B + 63) / 64), dim3(128), 0, stream,
                d_q, d_r, d_rel_proj, d_sink, d_k_cache, d_v_cache, d_out,
                pos0, d_pos0, B, n_heads, n_kv_heads, d_rel, rel_extent, swa_window, cache_cap,
                1.0f / std::sqrt(static_cast<float>(head_dim)));
        }
        return;
    }
    if (B >= 32 && head_dim == 128) {
        hipLaunchKernelGGL(
            rel_attention_prefill_tiled_kernel,
            dim3(n_heads, (B + 7) / 8), dim3(256), 0, stream,
            d_q, d_r, d_rel_proj, d_sink, d_k_cache, d_v_cache, d_out,
            pos0, d_pos0, B, n_heads, n_kv_heads, d_rel, rel_extent, swa_window, cache_cap,
            1.0f / std::sqrt(static_cast<float>(head_dim)));
        return;
    }
    hipLaunchKernelGGL(
        rel_attention_prefill_batch_kernel,
        dim3(n_heads, B), dim3(256), 0, stream,
        d_q, d_r, d_rel_proj, d_sink, d_k_cache, d_v_cache, d_out,
        pos0, d_pos0, n_heads, n_kv_heads, head_dim, d_rel, rel_extent, swa_window, cache_cap,
        1.0f / std::sqrt(static_cast<float>(head_dim)));
}

void launch_moe_router_sigmoid_topk_batch(
    const float* d_logits, const float* d_bias, int32_t* d_topk_idx, float* d_topk_weight,
    int32_t n_experts, int32_t top_k, int32_t B, float route_scale, float norm_eps, hipStream_t stream)
{
    hipLaunchKernelGGL(
        moe_router_sigmoid_topk_batch_kernel,
        dim3(B), dim3(WARP_SIZE), 0, stream,
        d_logits, d_bias, d_topk_idx, d_topk_weight, n_experts, top_k, route_scale, norm_eps);
}

void launch_moe_gate_up_situ_rocmfp4_q8_batch(
    const void* d_w13_exps, const BlockQ8* d_x_q8, const int32_t* d_topk_idx, BlockQ8* d_act_q8_out,
    int32_t top_k, int32_t H, int32_t I, int32_t B, float gate_softcap, float up_softcap, hipStream_t stream)
{
    hipLaunchKernelGGL(
        moe_gate_up_situ_rocmfp4_q8_batch_kernel,
        dim3(I / 32, top_k, B), dim3(8 * WARP_SIZE), 0, stream,
        reinterpret_cast<const uint8_t*>(d_w13_exps), d_x_q8, d_topk_idx, d_act_q8_out,
        top_k, H, I, 1.0f / gate_softcap, gate_softcap, 1.0f / up_softcap, up_softcap);
}

void launch_moe_gate_up_situ_q8_0_q8_batch(
    const void* d_w13_exps, const BlockQ8* d_x_q8, const int32_t* d_topk_idx, BlockQ8* d_act_q8_out,
    int32_t top_k, int32_t H, int32_t I, int32_t B, float gate_softcap, float up_softcap, hipStream_t stream)
{
    hipLaunchKernelGGL(
        moe_gate_up_situ_q8_0_q8_batch_kernel,
        dim3(I / 32, top_k, B), dim3(8 * WARP_SIZE), 0, stream,
        reinterpret_cast<const uint8_t*>(d_w13_exps), d_x_q8, d_topk_idx, d_act_q8_out,
        top_k, H, I, 1.0f / gate_softcap, gate_softcap, 1.0f / up_softcap, up_softcap);
}

void launch_moe_down_weighted_rocmfp4_batch(
    const void* d_w2_exps, const BlockQ8* d_act_q8, const int32_t* d_topk_idx, const float* d_topk_weight,
    float* d_out, int32_t top_k, int32_t H, int32_t I, int32_t B, hipStream_t stream)
{
    hipLaunchKernelGGL(
        moe_down_weighted_rocmfp4_batch_kernel,
        dim3((H + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, B), dim3(WARPS_PER_BLOCK * WARP_SIZE), 0, stream,
        reinterpret_cast<const uint8_t*>(d_w2_exps), d_act_q8, d_topk_idx, d_topk_weight, d_out, top_k, H, I);
}

void launch_moe_down_weighted_q8_0_batch(
    const void* d_w2_exps, const BlockQ8* d_act_q8, const int32_t* d_topk_idx, const float* d_topk_weight,
    float* d_out, int32_t top_k, int32_t H, int32_t I, int32_t B, hipStream_t stream)
{
    hipLaunchKernelGGL(
        moe_down_weighted_q8_0_batch_kernel,
        dim3((H + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, B), dim3(WARPS_PER_BLOCK * WARP_SIZE), 0, stream,
        reinterpret_cast<const uint8_t*>(d_w2_exps), d_act_q8, d_topk_idx, d_topk_weight, d_out, top_k, H, I);
}

void launch_gemm_f32_batch(
    const float* d_w_f32, const float* d_x_f32, float* d_y_f32,
    int32_t M, int32_t K, int32_t B, hipStream_t stream)
{
    hipLaunchKernelGGL(
        gemm_f32_batch_kernel,
        dim3((M + 7) / 8, (B + 7) / 8), dim3(256), 0, stream,
        d_w_f32, d_x_f32, d_y_f32, M, K, B);
}

void launch_moe_group_tokens_by_expert(
    const int32_t* d_topk_idx, const float* d_topk_weight,
    int32_t* d_exp_counts, int32_t* d_exp_offsets,
    int32_t* d_sorted_tok, int32_t* d_sorted_slot, float* d_sorted_weight,
    int32_t* d_tile_expert, int32_t* d_tile_t0, int32_t* d_tile_rem, int32_t* d_num_tiles,
    int32_t B, int32_t top_k, int32_t n_experts, hipStream_t stream, int32_t tile_size)
{
    hipLaunchKernelGGL(
        moe_group_tokens_by_expert_kernel,
        dim3(1), dim3(256), 0, stream,
        d_topk_idx, d_topk_weight, d_exp_counts, d_exp_offsets,
        d_sorted_tok, d_sorted_slot, d_sorted_weight,
        d_tile_expert, d_tile_t0, d_tile_rem, d_num_tiles,
        B * top_k, top_k, n_experts, tile_size);
}

void launch_moe_gate_up_situ_rocmfp4_q8_grouped(
    const void* d_w13_exps, const BlockQ8* d_x_q8,
    const int32_t* d_exp_offsets,
    const int32_t* d_sorted_tok, const int32_t* d_sorted_slot,
    const int32_t* d_tile_expert, const int32_t* d_tile_t0, const int32_t* d_tile_rem,
    const int32_t* d_num_tiles, int32_t max_tiles,
    BlockQ8* d_act_q8_out,
    int32_t top_k, int32_t H, int32_t I,
    float gate_softcap, float up_softcap, hipStream_t stream, int32_t tile_size)
{
    if (tile_size == 64) {
        hipLaunchKernelGGL(
            moe_gate_up_situ_rocmfp4_q8_grouped_t64_kernel,
            dim3(I / 32, max_tiles), dim3(128), 0, stream,
            reinterpret_cast<const uint8_t*>(d_w13_exps), d_x_q8,
            d_exp_offsets, d_sorted_tok, d_sorted_slot,
            d_tile_expert, d_tile_t0, d_tile_rem, d_num_tiles,
            d_act_q8_out, top_k, H, I,
            1.0f / gate_softcap, gate_softcap, 1.0f / up_softcap, up_softcap);
        return;
    }
    hipLaunchKernelGGL(
        moe_gate_up_situ_rocmfp4_q8_grouped_kernel,
        dim3(I / 32, max_tiles), dim3(128), 0, stream,
        reinterpret_cast<const uint8_t*>(d_w13_exps), d_x_q8,
        d_exp_offsets, d_sorted_tok, d_sorted_slot,
        d_tile_expert, d_tile_t0, d_tile_rem, d_num_tiles,
        d_act_q8_out, top_k, H, I,
        1.0f / gate_softcap, gate_softcap, 1.0f / up_softcap, up_softcap);
}

void launch_moe_down_weighted_rocmfp4_grouped(
    const void* d_w2_exps, const BlockQ8* d_act_q8,
    const int32_t* d_exp_offsets,
    const int32_t* d_sorted_tok, const int32_t* d_sorted_slot, const float* d_sorted_weight,
    const int32_t* d_tile_expert, const int32_t* d_tile_t0, const int32_t* d_tile_rem,
    const int32_t* d_num_tiles, int32_t max_tiles,
    float* d_down_tmp, float* d_out, int32_t top_k, int32_t H, int32_t I, int32_t B, hipStream_t stream, int32_t tile_size)
{
    if (tile_size == 64) {
        hipLaunchKernelGGL(
            moe_down_weighted_rocmfp4_grouped_t64_kernel,
            dim3((H + 63) / 64, max_tiles), dim3(128), 0, stream,
            reinterpret_cast<const uint8_t*>(d_w2_exps), d_act_q8,
            d_exp_offsets, d_sorted_tok, d_sorted_slot, d_sorted_weight,
            d_tile_expert, d_tile_t0, d_tile_rem, d_num_tiles,
            d_down_tmp, top_k, H, I);
    } else {
        hipLaunchKernelGGL(
            moe_down_weighted_rocmfp4_grouped_kernel,
            dim3((H + 63) / 64, max_tiles), dim3(128), 0, stream,
            reinterpret_cast<const uint8_t*>(d_w2_exps), d_act_q8,
            d_exp_offsets, d_sorted_tok, d_sorted_slot, d_sorted_weight,
            d_tile_expert, d_tile_t0, d_tile_rem, d_num_tiles,
            d_down_tmp, top_k, H, I);
    }
    hipLaunchKernelGGL(
        moe_reduce_down_tmp_kernel,
        dim3((H + 255) / 256, B), dim3(256), 0, stream,
        d_down_tmp, d_out, top_k, H, B);
}

void launch_moe_gate_up_situ_rocmfp4_q8_verify_grouped(
    const void* d_w13_exps, const BlockQ8* d_x_q8,
    const int32_t* d_exp_offsets,
    const int32_t* d_sorted_tok, const int32_t* d_sorted_slot,
    const int32_t* d_tile_expert, const int32_t* d_tile_rem,
    const int32_t* d_num_tiles, int32_t max_tiles,
    BlockQ8* d_act_q8_out,
    int32_t top_k, int32_t H, int32_t I,
    float gate_softcap, float up_softcap, hipStream_t stream)
{
    hipLaunchKernelGGL(
        moe_gate_up_situ_rocmfp4_q8_verify_grouped_kernel,
        dim3(I / 32, max_tiles), dim3(256), 0, stream,
        reinterpret_cast<const uint8_t*>(d_w13_exps), d_x_q8,
        d_exp_offsets, d_sorted_tok, d_sorted_slot,
        d_tile_expert, d_tile_rem, d_num_tiles,
        d_act_q8_out, top_k, H, I,
        1.0f / gate_softcap, gate_softcap, 1.0f / up_softcap, up_softcap);
}

void launch_moe_down_weighted_rocmfp4_verify_grouped(
    const void* d_w2_exps, const BlockQ8* d_act_q8,
    const int32_t* d_exp_offsets,
    const int32_t* d_sorted_tok, const int32_t* d_sorted_slot, const float* d_sorted_weight,
    const int32_t* d_tile_expert, const int32_t* d_tile_rem,
    const int32_t* d_num_tiles, int32_t max_tiles,
    float* d_down_tmp, float* d_out, int32_t top_k, int32_t H, int32_t I, int32_t B, hipStream_t stream)
{
    hipLaunchKernelGGL(
        moe_down_weighted_rocmfp4_verify_grouped_kernel,
        dim3((H + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, max_tiles), dim3(WARPS_PER_BLOCK * WARP_SIZE), 0, stream,
        reinterpret_cast<const uint8_t*>(d_w2_exps), d_act_q8,
        d_exp_offsets, d_sorted_tok, d_sorted_slot, d_sorted_weight,
        d_tile_expert, d_tile_rem, d_num_tiles,
        d_down_tmp, top_k, H, I);
    hipLaunchKernelGGL(
        moe_reduce_down_tmp_kernel,
        dim3((H + 255) / 256, B), dim3(256), 0, stream,
        d_down_tmp, d_out, top_k, H, B);
}

} // namespace wmma
} // namespace kernels
} // namespace arkuna
