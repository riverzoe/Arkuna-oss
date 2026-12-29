#include "arkuna/kernels/dspark.hpp"
#include "arkuna/kernels/common.hpp"
#include "arkuna/kernels/device.cuh"

#include <cmath>

namespace arkuna {
namespace kernels {

namespace {

constexpr int WARP_SIZE = 32;

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    return __uint_as_float(u);
}

// ---------------------------------------------------------------------------
// 1. BF16 GEMM for small batches (B_TILE up to 8):
//    8 warps (256 threads) per block, 1 warp per output row,
//    cooperatively caching x[B_TILE, 256] in LDS + 16B (8x BF16) uint4 weight loads.
// ---------------------------------------------------------------------------
template <int B_TILE>
__global__ void bf16_gemm_f32_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ out,
    int32_t N,
    int32_t K,
    int32_t B_rem)
{
    constexpr int WARPS_PER_BLOCK = 8;
    constexpr int K_CHUNK = 256; // 32 lanes * 8 BF16 (uint4) per iteration

    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;

    __shared__ float s_x[B_TILE][K_CHUNK];

    float acc[B_TILE];
#pragma unroll
    for (int b = 0; b < B_TILE; ++b) acc[b] = 0.0f;

    const uint4* w_row8 = (row < N) ? reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row) * K) : nullptr;

    for (int k0 = 0; k0 < K; k0 += K_CHUNK) {
        // Cooperatively load [B_rem, K_CHUNK] into LDS (256 threads -> 1 element per thread per b)
#pragma unroll
        for (int b = 0; b < B_TILE; ++b) {
            if (b < B_rem) {
                s_x[b][threadIdx.x] = x[static_cast<size_t>(b) * K + k0 + threadIdx.x];
            }
        }
        __syncthreads();

        if (w_row8 != nullptr) {
            const uint4 packed = w_row8[(k0 / 8) + lane_id];
            const float w0 = bf16_bits_to_f32(static_cast<uint16_t>(packed.x & 0xFFFFu));
            const float w1 = bf16_bits_to_f32(static_cast<uint16_t>(packed.x >> 16));
            const float w2 = bf16_bits_to_f32(static_cast<uint16_t>(packed.y & 0xFFFFu));
            const float w3 = bf16_bits_to_f32(static_cast<uint16_t>(packed.y >> 16));
            const float w4 = bf16_bits_to_f32(static_cast<uint16_t>(packed.z & 0xFFFFu));
            const float w5 = bf16_bits_to_f32(static_cast<uint16_t>(packed.z >> 16));
            const float w6 = bf16_bits_to_f32(static_cast<uint16_t>(packed.w & 0xFFFFu));
            const float w7 = bf16_bits_to_f32(static_cast<uint16_t>(packed.w >> 16));

            const int lx = lane_id * 8;
#pragma unroll
            for (int b = 0; b < B_TILE; ++b) {
                if (b < B_rem) {
                    const float4 x0 = *reinterpret_cast<const float4*>(&s_x[b][lx]);
                    const float4 x1 = *reinterpret_cast<const float4*>(&s_x[b][lx + 4]);
                    acc[b] = fmaf(x0.x, w0, acc[b]);
                    acc[b] = fmaf(x0.y, w1, acc[b]);
                    acc[b] = fmaf(x0.z, w2, acc[b]);
                    acc[b] = fmaf(x0.w, w3, acc[b]);
                    acc[b] = fmaf(x1.x, w4, acc[b]);
                    acc[b] = fmaf(x1.y, w5, acc[b]);
                    acc[b] = fmaf(x1.z, w6, acc[b]);
                    acc[b] = fmaf(x1.w, w7, acc[b]);
                }
            }
        }
        __syncthreads();
    }

    if (row < N) {
#pragma unroll
        for (int b = 0; b < B_TILE; ++b) {
            if (b < B_rem) {
                float sum = detail::warp_reduce_sum(acc[b]);
                if (lane_id == 0) {
                    out[static_cast<size_t>(b) * N + row] = sum;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. BF16 Embedding lookup
// ---------------------------------------------------------------------------
__global__ void embed_bf16_batch_kernel(
    const uint16_t* __restrict__ embed_bf16,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ out,
    int32_t H)
{
    const int b = blockIdx.y;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= H) return;
    const int32_t tok = token_ids[b];
    out[static_cast<size_t>(b) * H + tid] =
        bf16_bits_to_f32(embed_bf16[static_cast<size_t>(tok) * H + tid]);
}

// ---------------------------------------------------------------------------
// 3. RMSNorm with BF16 weights
// ---------------------------------------------------------------------------
__global__ void rmsnorm_bf16_batch_kernel(
    const float* __restrict__ x,
    const uint16_t* __restrict__ w_bf16,
    float* __restrict__ out,
    int32_t H,
    float eps)
{
    const int b = blockIdx.x;
    const float* xb = x + static_cast<size_t>(b) * H;
    float* ob = out + static_cast<size_t>(b) * H;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = xb[i];
        ss = fmaf(v, v, ss);
    }
    ss = detail::block_reduce_sum<256>(ss);
    __shared__ float s_inv;
    if (threadIdx.x == 0) {
        s_inv = rsqrtf(ss / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv = s_inv;

    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        ob[i] = xb[i] * inv * bf16_bits_to_f32(w_bf16[i]);
    }
}

__global__ void rmsnorm_bf16_and_q8_h6656_kernel(
    const float* __restrict__ x,
    const uint16_t* __restrict__ w_bf16,
    float* __restrict__ norm_out,
    BlockQ8* __restrict__ q8_out,
    float eps)
{
    constexpr int H = 6656;
    constexpr int BLOCK = 256;
    constexpr int ITERS = H / BLOCK; // 26
    __shared__ float s_norm[H];

    const int b = blockIdx.x;
    const float* xb = x + static_cast<size_t>(b) * H;
    float xv[ITERS];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < ITERS; ++k) {
        const float v = xb[k * BLOCK + threadIdx.x];
        xv[k] = v;
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(detail::block_reduce_sum<BLOCK>(ss) * (1.0f / static_cast<float>(H)) + eps);

    float* ob = norm_out ? (norm_out + static_cast<size_t>(b) * H) : nullptr;
#pragma unroll
    for (int k = 0; k < ITERS; ++k) {
        const int idx = k * BLOCK + threadIdx.x;
        const float y = xv[k] * inv * bf16_bits_to_f32(w_bf16[idx]);
        s_norm[idx] = y;
        if (ob != nullptr) ob[idx] = y;
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    BlockQ8* q8_b = q8_out + static_cast<size_t>(b) * (H / 32);
    for (int ib = warp_id; ib < (H / 32); ib += 8) {
        detail::quantize_warp_q8(s_norm[ib * 32 + lane_id], ib, lane_id, q8_b);
    }
}

__global__ void rmsnorm_bf16_and_q8_generic_kernel(
    const float* __restrict__ x,
    const uint16_t* __restrict__ w_bf16,
    float* __restrict__ norm_out,
    BlockQ8* __restrict__ q8_out,
    int32_t H,
    float eps)
{
    const int b = blockIdx.x;
    const float* xb = x + static_cast<size_t>(b) * H;
    float* ob = norm_out ? (norm_out + static_cast<size_t>(b) * H) : nullptr;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = xb[i];
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(detail::block_reduce_sum<256>(ss) / static_cast<float>(H) + eps);

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int n_blocks = H / 32;
    BlockQ8* q8_b = q8_out + static_cast<size_t>(b) * n_blocks;
    for (int ib = warp_id; ib < n_blocks; ib += 8) {
        const int idx = ib * 32 + lane_id;
        const float y = xb[idx] * inv * bf16_bits_to_f32(w_bf16[idx]);
        if (ob != nullptr) ob[idx] = y;
        detail::quantize_warp_q8(y, ib, lane_id, q8_b);
    }
}

__global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
void rmsnorm_bf16_and_q8_fwht128_kernel(
    const float* __restrict__ x,
    const uint16_t* __restrict__ w_bf16,
    float* __restrict__ norm_out,
    BlockQ8* __restrict__ q8_out,
    BlockQ8* __restrict__ q8_unrot_out,
    int32_t H,
    float eps)
{
    const int b = blockIdx.x;
    const float* xb = x + static_cast<size_t>(b) * H;
    float* ob = norm_out ? (norm_out + static_cast<size_t>(b) * H) : nullptr;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += 256) {
        const float v = xb[i];
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(detail::block_reduce_sum<256>(ss) / static_cast<float>(H) + eps);

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int sub_b   = lane_id >> 3; // 0..3 within 128-element group
    const int sub_l   = lane_id & 7;  // 0..7 within 32-element BlockQ8
    const int n_g128  = H >> 7;
    BlockQ8* q8_b = q8_out + static_cast<size_t>(b) * (H >> 5);
    BlockQ8* q8_ub = q8_unrot_out ? (q8_unrot_out + static_cast<size_t>(b) * (H >> 5)) : nullptr;

    for (int g = warp_id; g < n_g128; g += 8) {
        const int idx0 = (g << 7) + (lane_id << 2);
        const float4 xv = *reinterpret_cast<const float4*>(xb + idx0);
        const uint2 wv = *reinterpret_cast<const uint2*>(w_bf16 + idx0);
        float v[4];
        v[0] = xv.x * inv * bf16_bits_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu));
        v[1] = xv.y * inv * bf16_bits_to_f32(static_cast<uint16_t>(wv.x >> 16));
        v[2] = xv.z * inv * bf16_bits_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu));
        v[3] = xv.w * inv * bf16_bits_to_f32(static_cast<uint16_t>(wv.y >> 16));

        if (ob != nullptr) {
            *reinterpret_cast<float4*>(ob + idx0) = make_float4(v[0], v[1], v[2], v[3]);
        }
        if (q8_ub != nullptr) {
            float umax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            umax = fmaxf(umax, __shfl_xor(umax, 4, 32));
            umax = fmaxf(umax, __shfl_xor(umax, 2, 32));
            umax = fmaxf(umax, __shfl_xor(umax, 1, 32));
            const float ud = umax * (1.0f / 127.0f);
            const float uinv = (umax > 0.0f) ? (127.0f / umax) : 0.0f;
            const uint32_t u0 = static_cast<uint8_t>(static_cast<int8_t>(rintf(v[0] * uinv)));
            const uint32_t u1 = static_cast<uint8_t>(static_cast<int8_t>(rintf(v[1] * uinv)));
            const uint32_t u2 = static_cast<uint8_t>(static_cast<int8_t>(rintf(v[2] * uinv)));
            const uint32_t u3 = static_cast<uint8_t>(static_cast<int8_t>(rintf(v[3] * uinv)));
            BlockQ8& ublk = q8_ub[(g << 2) + sub_b];
            *reinterpret_cast<uint32_t*>(ublk.qs + (sub_l << 2)) =
                u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
            if (sub_l == 0) ublk.d = ud;
        }

        detail::wave32_fwht_inplace<128>(v, lane_id);

        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

        const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(rintf(v[0] * inv_d)));
        const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(rintf(v[1] * inv_d)));
        const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(rintf(v[2] * inv_d)));
        const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(rintf(v[3] * inv_d)));
        BlockQ8& dst_blk = q8_b[(g << 2) + sub_b];
        *reinterpret_cast<uint32_t*>(dst_blk.qs + (sub_l << 2)) =
            q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (sub_l == 0) {
            dst_blk.d = d;
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Per-head RMSNorm (BF16 weight) + Full RoPE (rotate_half)
// ---------------------------------------------------------------------------
__global__ void head_rmsnorm_rope_bf16_batch_kernel(
    float* __restrict__ qk,
    const uint16_t* __restrict__ w_bf16,
    int32_t n_heads,
    int32_t head_dim,
    int32_t start_pos,
    const int32_t* __restrict__ d_start_pos,
    float rope_theta,
    float eps)
{
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int half = head_dim / 2;
    float* ptr = qk + (static_cast<size_t>(b) * n_heads + h) * head_dim;

    // 1. Per-head RMSNorm
    float ss = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float v = ptr[i];
        ss = fmaf(v, v, ss);
    }
    ss = detail::block_reduce_sum<256>(ss);
    __shared__ float s_inv;
    if (threadIdx.x == 0) {
        s_inv = rsqrtf(ss / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    const float inv = s_inv;

    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        ptr[i] = ptr[i] * inv * bf16_bits_to_f32(w_bf16[i]);
    }
    __syncthreads();

    // 2. Full RoPE (rotate_half: pair (i, i + half))
    const int32_t base_pos = d_start_pos ? d_start_pos[0] : start_pos;
    const float pos = static_cast<float>(base_pos + b);
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float freq = powf(rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
        const float ang = pos * freq;
        float s, c;
        __sincosf(ang, &s, &c);
        const float x0 = ptr[i];
        const float x1 = ptr[i + half];
        ptr[i]        = x0 * c - x1 * s;
        ptr[i + half] = x1 * c + x0 * s;
    }
}

__global__ void qk_head_rmsnorm_rope_bf16_batch_kernel(
    float* __restrict__ q,
    const uint16_t* __restrict__ q_w_bf16,
    float* __restrict__ k,
    const uint16_t* __restrict__ k_w_bf16,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t start_pos,
    const int32_t* __restrict__ d_start_pos,
    float rope_theta,
    float eps)
{
    const int idx = blockIdx.x;
    const int b = blockIdx.y;
    const bool is_q = (idx < n_q_heads);
    const int h = is_q ? idx : (idx - n_q_heads);
    const int n_h = is_q ? n_q_heads : n_kv_heads;
    const uint16_t* w_bf16 = is_q ? q_w_bf16 : k_w_bf16;
    float* ptr = (is_q ? q : k) + (static_cast<size_t>(b) * n_h + h) * head_dim;

    const int half = head_dim >> 1;
    const int lane = threadIdx.x; // 1 warp handles head_dim=128 (4 floats/lane)
    if (head_dim == 128 && blockDim.x == 32) {
        const float4 v0 = *reinterpret_cast<const float4*>(ptr + lane * 4);
        const float ss = detail::warp_reduce_sum(v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w);
        const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
        const uint2 wu = *reinterpret_cast<const uint2*>(w_bf16 + lane * 4);
        float4 nv = make_float4(
            v0.x * inv * bf16_bits_to_f32(static_cast<uint16_t>(wu.x & 0xFFFFu)),
            v0.y * inv * bf16_bits_to_f32(static_cast<uint16_t>(wu.x >> 16)),
            v0.z * inv * bf16_bits_to_f32(static_cast<uint16_t>(wu.y & 0xFFFFu)),
            v0.w * inv * bf16_bits_to_f32(static_cast<uint16_t>(wu.y >> 16)));
        __shared__ float s_x[128];
        *reinterpret_cast<float4*>(s_x + lane * 4) = nv;
        __syncwarp();
        const int32_t base_pos = d_start_pos ? d_start_pos[0] : start_pos;
        const float pos = static_cast<float>(base_pos + b);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int i = lane + k * 32;
            const float freq = powf(rope_theta, -2.0f * static_cast<float>(i) * (1.0f / 128.0f));
            float s, c;
            __sincosf(pos * freq, &s, &c);
            const float x0 = s_x[i];
            const float x1 = s_x[i + 64];
            ptr[i]      = x0 * c - x1 * s;
            ptr[i + 64] = x1 * c + x0 * s;
        }
        return;
    }

    float ss = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        const float v = ptr[i];
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(detail::warp_reduce_sum(ss) / static_cast<float>(head_dim) + eps);
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        ptr[i] = ptr[i] * inv * bf16_bits_to_f32(w_bf16[i]);
    }
    __syncwarp();
    const int32_t base_pos = d_start_pos ? d_start_pos[0] : start_pos;
    const float pos = static_cast<float>(base_pos + b);
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float freq = powf(rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
        float s, c;
        __sincosf(pos * freq, &s, &c);
        const float x0 = ptr[i];
        const float x1 = ptr[i + half];
        ptr[i]        = x0 * c - x1 * s;
        ptr[i + half] = x1 * c + x0 * s;
    }
}

// ---------------------------------------------------------------------------
// 5. Append F32 K/V to FP16 KV cache (supports SWA ring buffer when kv_capacity > 0)
// ---------------------------------------------------------------------------
__global__ void kv_append_f32_to_f16_kernel(
    const float* __restrict__ k,
    const float* __restrict__ v,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int32_t kv_dim,
    int32_t start_pos,
    const int32_t* __restrict__ d_start_pos,
    int32_t kv_capacity)
{
    const int b = blockIdx.y;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= kv_dim) return;
    const int32_t base_pos = d_start_pos ? d_start_pos[0] : start_pos;
    const int32_t raw_pos = base_pos + b;
    const int32_t slot = (kv_capacity > 0) ? (raw_pos % kv_capacity) : raw_pos;
    const size_t src = static_cast<size_t>(b) * kv_dim + tid;
    const size_t dst = static_cast<size_t>(slot) * kv_dim + tid;
    k_cache[dst] = __float2half(k[src]);
    v_cache[dst] = __float2half(v[src]);
}

// ---------------------------------------------------------------------------
// 6b. 8-Warp Flash-Decoding Bidirectional Block Attention -> Direct BlockQ8
//     Grid: (n_heads, block_size), Block: 256 (8 warps), head_dim = 128 ONLY.
//     Zero barriers inside the KV context loop; supports SWA ring buffer.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void dflash2_block_attn_8warp_q8_kernel(
    const float* __restrict__ q_all,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ k_noise,
    const float* __restrict__ v_noise,
    BlockQ8* __restrict__ out_q8,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t block_size,
    int32_t ctx_len_arg,
    const int32_t* __restrict__ d_ctx_len,
    int32_t sliding_window,
    int32_t kv_capacity)
{
    constexpr int NUM_WARPS = 8;
    constexpr int HD = 128;
    constexpr float LOG2E = 1.44269504088896340736f;
    constexpr float SCALE_LOG2E = 0.08838834764831844f * LOG2E; // rsqrt(128) * log2(e)

    const int h = blockIdx.x;
    const int q_idx = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d0 = lane * 4;

    const int32_t ctx_len = d_ctx_len ? d_ctx_len[0] : ctx_len_arg;
    const int32_t query_pos = ctx_len + q_idx;
    const int32_t win_start = (sliding_window > 0 && query_pos - sliding_window + 1 > 0)
                                  ? (query_pos - sliding_window + 1)
                                  : 0;

    const int kv_h = h / (n_heads / n_kv_heads);
    const int64_t kv_stride = static_cast<int64_t>(n_kv_heads) * HD;
    const int64_t kv_head_off = static_cast<int64_t>(kv_h) * HD;

    const float4 qv = *reinterpret_cast<const float4*>(
        q_all + (static_cast<int64_t>(q_idx) * n_heads + h) * HD + d0);
    const float q0 = qv.x * SCALE_LOG2E;
    const float q1 = qv.y * SCALE_LOG2E;
    const float q2 = qv.z * SCALE_LOG2E;
    const float q3 = qv.w * SCALE_LOG2E;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    // 1. Cached context tokens (zero barriers inside loop, vectorized uint2 FP16 loads)
    for (int32_t t = win_start + warp_id; t < ctx_len; t += NUM_WARPS) {
        const int32_t slot = (kv_capacity > 0) ? (t % kv_capacity) : t;
        const int64_t base = static_cast<int64_t>(slot) * kv_stride + kv_head_off + d0;
        const uint2 ku2 = *reinterpret_cast<const uint2*>(k_cache + base);
        const uint2 vu2 = *reinterpret_cast<const uint2*>(v_cache + base);
        const __half2* kh2 = reinterpret_cast<const __half2*>(&ku2);
        const __half2* vh2 = reinterpret_cast<const __half2*>(&vu2);
        const float2 kf0 = __half22float2(kh2[0]);
        const float2 kf1 = __half22float2(kh2[1]);
        const float dot = detail::warp_reduce_sum(q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y);

        const float m_new = fmaxf(m_i, dot);
        const float alpha = (l_i > 0.0f) ? exp2f(m_i - m_new) : 0.0f;
        const float p = exp2f(dot - m_new);
        const float2 vf0 = __half22float2(vh2[0]);
        const float2 vf1 = __half22float2(vh2[1]);
        l_i = l_i * alpha + p;
        acc0 = fmaf(p, vf0.x, acc0 * alpha);
        acc1 = fmaf(p, vf0.y, acc1 * alpha);
        acc2 = fmaf(p, vf1.x, acc2 * alpha);
        acc3 = fmaf(p, vf1.y, acc3 * alpha);
        m_i = m_new;
    }

    // 2. Bidirectional block noise tokens [0, block_size)
    for (int32_t j = warp_id; j < block_size; j += NUM_WARPS) {
        const int64_t base = static_cast<int64_t>(j) * kv_stride + kv_head_off + d0;
        const float4 kf = *reinterpret_cast<const float4*>(k_noise + base);
        const float4 vf = *reinterpret_cast<const float4*>(v_noise + base);
        const float dot = detail::warp_reduce_sum(q0 * kf.x + q1 * kf.y + q2 * kf.z + q3 * kf.w);

        const float m_new = fmaxf(m_i, dot);
        const float alpha = (l_i > 0.0f) ? exp2f(m_i - m_new) : 0.0f;
        const float p = exp2f(dot - m_new);
        l_i = l_i * alpha + p;
        acc0 = fmaf(p, vf.x, acc0 * alpha);
        acc1 = fmaf(p, vf.y, acc1 * alpha);
        acc2 = fmaf(p, vf.z, acc2 * alpha);
        acc3 = fmaf(p, vf.w, acc3 * alpha);
        m_i = m_new;
    }

    __shared__ float s_m[NUM_WARPS];
    __shared__ float s_l[NUM_WARPS];
    __shared__ float s_o[NUM_WARPS][HD];
    if (lane == 0) {
        s_m[warp_id] = m_i;
        s_l[warp_id] = l_i;
    }
    *reinterpret_cast<float4*>(&s_o[warp_id][d0]) = make_float4(acc0, acc1, acc2, acc3);
    __syncthreads();

    if (warp_id < 4) {
        const int dim_idx = warp_id * 32 + lane;
        float m_max = -1e30f;
#pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_l[w] > 0.0f) m_max = fmaxf(m_max, s_m[w]);
        }
        float l_tot = 0.0f;
        float o_tot = 0.0f;
#pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_l[w] > 0.0f) {
                const float sw = exp2f(s_m[w] - m_max);
                l_tot += s_l[w] * sw;
                o_tot = fmaf(s_o[w][dim_idx], sw, o_tot);
            }
        }
        const float y = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
        const int32_t ib = (q_idx * n_heads + h) * 4 + warp_id;
        detail::quantize_warp_q8(y, ib, lane, out_q8);
    }
}

// ---------------------------------------------------------------------------
// 6. Bidirectional Block Attention with Sliding-Window Context KV Cache
//    Grid: (n_heads, block_size), Block: 256 threads (1 thread per head_dim=256)
// ---------------------------------------------------------------------------
__global__ void dspark_block_attn_f32_kernel(
    const float* __restrict__ q_all,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ k_noise,
    const float* __restrict__ v_noise,
    float* __restrict__ out_all,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t ctx_len_arg,
    const int32_t* __restrict__ d_ctx_len,
    int32_t sliding_window)
{
    const int32_t ctx_len = d_ctx_len ? d_ctx_len[0] : ctx_len_arg;
    const int h = blockIdx.x;
    const int q_idx = blockIdx.y;
    const int d = threadIdx.x;
    const bool active = (d < head_dim);

    const int kv_h = h / (n_heads / n_kv_heads);
    const int kv_stride = n_kv_heads * head_dim;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    const float q_val = active
        ? q_all[(static_cast<size_t>(q_idx) * n_heads + h) * head_dim + d]
        : 0.0f;

    // Online softmax state
    float m = -INFINITY;
    float l = 0.0f;
    float o = 0.0f;

    __shared__ float s_dot;

    // 1. Attend to cached context positions in sliding window [win_start, ctx_len)
    const int32_t query_pos = ctx_len + q_idx;
    const int32_t win_start = (sliding_window > 0 && query_pos - sliding_window + 1 > 0)
                                  ? (query_pos - sliding_window + 1)
                                  : 0;

    for (int32_t t = win_start; t < ctx_len; ++t) {
        const size_t kv_off = static_cast<size_t>(t) * kv_stride + static_cast<size_t>(kv_h) * head_dim + d;
        const float k_val = active ? __half2float(k_cache[kv_off]) : 0.0f;
        const float v_val = active ? __half2float(v_cache[kv_off]) : 0.0f;

        float prod = q_val * k_val;
        float dot = detail::block_reduce_sum<256>(prod);
        if (d == 0) s_dot = dot * scale;
        __syncthreads();
        const float score = s_dot;

        const float m_new = fmaxf(m, score);
        const float alpha = expf(m - m_new);
        const float p = expf(score - m_new);
        o = o * alpha + p * v_val;
        l = l * alpha + p;
        m = m_new;
    }

    // 2. Attend to all block_size noise tokens (non-causal / bidirectional)
    for (int32_t j = 0; j < block_size; ++j) {
        const size_t n_off = static_cast<size_t>(j) * kv_stride + static_cast<size_t>(kv_h) * head_dim + d;
        const float k_val = active ? k_noise[n_off] : 0.0f;
        const float v_val = active ? v_noise[n_off] : 0.0f;

        float prod = q_val * k_val;
        float dot = detail::block_reduce_sum<256>(prod);
        if (d == 0) s_dot = dot * scale;
        __syncthreads();
        const float score = s_dot;

        const float m_new = fmaxf(m, score);
        const float alpha = expf(m - m_new);
        const float p = expf(score - m_new);
        o = o * alpha + p * v_val;
        l = l * alpha + p;
        m = m_new;
    }

    if (active) {
        out_all[(static_cast<size_t>(q_idx) * n_heads + h) * head_dim + d] = (l > 0.0f) ? (o / l) : 0.0f;
    }
}

// ---------------------------------------------------------------------------
// 7. DSpark Markov Head + Argmax + Confidence Head (single position j)
// ---------------------------------------------------------------------------
constexpr int DSPARK_ARGMAX_BLOCKS = 64;
__device__ float g_ds_val[DSPARK_ARGMAX_BLOCKS];
__device__ int32_t g_ds_idx[DSPARK_ARGMAX_BLOCKS];
__device__ unsigned int g_ds_done = 0;

__global__ void dspark_markov_argmax_kernel(
    const float* __restrict__ base_logits,
    const uint16_t* __restrict__ markov_w1_bf16,
    const uint16_t* __restrict__ markov_w2_bf16,
    const int64_t* __restrict__ d2t,
    int32_t prev_tok,
    int32_t draft_vocab,
    int32_t markov_rank,
    int32_t* __restrict__ out_tok)
{
    // Load prev_emb [markov_rank <= 256] into shared memory once per block
    __shared__ float s_prev[256];
    const uint16_t* w1_row = markov_w1_bf16 + static_cast<size_t>(prev_tok) * markov_rank;
    for (int r = threadIdx.x; r < markov_rank; r += blockDim.x) {
        s_prev[r] = bf16_bits_to_f32(w1_row[r]);
    }
    __syncthreads();

    const int bx = blockIdx.x;
    const int n_chunks = gridDim.x;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;

    // Each warp evaluates rows v = (bx * 8 + warp_id), stride = n_chunks * 8
    float best_v = -INFINITY;
    int32_t best_i = 0;

    const int total_warps = n_chunks * 8;
    const int global_warp = bx * 8 + warp_id;
    const int R4 = markov_rank / 4;

    for (int v = global_warp; v < draft_vocab; v += total_warps) {
        const uint2* w2_row4 = reinterpret_cast<const uint2*>(
            markov_w2_bf16 + static_cast<size_t>(v) * markov_rank);
        float acc = 0.0f;
        for (int r4 = lane_id; r4 < R4; r4 += WARP_SIZE) {
            const uint2 p = w2_row4[r4];
            const int r0 = r4 * 4;
            acc = fmaf(s_prev[r0 + 0], bf16_bits_to_f32(static_cast<uint16_t>(p.x & 0xFFFFu)), acc);
            acc = fmaf(s_prev[r0 + 1], bf16_bits_to_f32(static_cast<uint16_t>(p.x >> 16)), acc);
            acc = fmaf(s_prev[r0 + 2], bf16_bits_to_f32(static_cast<uint16_t>(p.y & 0xFFFFu)), acc);
            acc = fmaf(s_prev[r0 + 3], bf16_bits_to_f32(static_cast<uint16_t>(p.y >> 16)), acc);
        }
        float bias = detail::warp_reduce_sum(acc);
        if (lane_id == 0) {
            float score = base_logits[v] + bias;
            if (score > best_v || (score == best_v && v < best_i)) {
                best_v = score;
                best_i = v;
            }
        }
    }

    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ int s_is_last;

    if (lane_id == 0) {
        s_val[warp_id] = best_v;
        s_idx[warp_id] = best_i;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float fv = s_val[0];
        int32_t fi = s_idx[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) {
                fv = s_val[w];
                fi = s_idx[w];
            }
        }
        __hip_atomic_store(&g_ds_val[bx], fv, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&g_ds_idx[bx], fi, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        __threadfence();
        const unsigned int prev = atomicInc(&g_ds_done, static_cast<unsigned int>(n_chunks - 1));
        s_is_last = (prev == static_cast<unsigned int>(n_chunks - 1)) ? 1 : 0;
    }
    __syncthreads();

    if (s_is_last && warp_id == 0) {
        __threadfence();
        float rv = -INFINITY;
        int32_t ri = 0;
        for (int c = lane_id; c < n_chunks; c += WARP_SIZE) {
            const float cv = __hip_atomic_load(&g_ds_val[c], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            const int32_t ci = __hip_atomic_load(&g_ds_idx[c], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            if (cv > rv || (cv == rv && ci < ri)) {
                rv = cv;
                ri = ci;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(rv, off, WARP_SIZE);
            const int32_t oi = __shfl_xor(ri, off, WARP_SIZE);
            if (ov > rv || (ov == rv && oi < ri)) {
                rv = ov;
                ri = oi;
            }
        }
        if (lane_id == 0) {
            out_tok[0] = static_cast<int32_t>(ri + d2t[ri]);
        }
    }
}

__global__ void dspark_confidence_kernel(
    const float* __restrict__ h_j,
    const uint16_t* __restrict__ markov_w1_bf16,
    const uint16_t* __restrict__ conf_w_bf16,
    const uint16_t* __restrict__ conf_b_bf16,
    int32_t prev_tok,
    int32_t H,
    int32_t markov_rank,
    float* __restrict__ out_conf)
{
    const uint16_t* w1_row = markov_w1_bf16 + static_cast<size_t>(prev_tok) * markov_rank;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        acc = fmaf(h_j[i], bf16_bits_to_f32(conf_w_bf16[i]), acc);
    }
    for (int r = threadIdx.x; r < markov_rank; r += blockDim.x) {
        acc = fmaf(bf16_bits_to_f32(w1_row[r]), bf16_bits_to_f32(conf_w_bf16[H + r]), acc);
    }
    float sum = detail::block_reduce_sum<256>(acc);
    if (threadIdx.x == 0) {
        float logit = sum + bf16_bits_to_f32(conf_b_bf16[0]);
        out_conf[0] = 1.0f / (1.0f + expf(-logit));
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Host launchers
// ---------------------------------------------------------------------------
void launch_bf16_gemm_f32(
    const uint16_t* d_w_bf16,
    const float* d_x,
    float* d_out,
    int32_t N,
    int32_t K,
    int32_t B,
    hipStream_t stream)
{
    const int grid_x = (N + 7) / 8;
    for (int32_t b0 = 0; b0 < B; b0 += 8) {
        const int32_t rem = (B - b0 > 8) ? 8 : (B - b0);
        const float* x_tile = d_x + static_cast<size_t>(b0) * K;
        float* o_tile = d_out + static_cast<size_t>(b0) * N;
        if (rem == 1) {
            bf16_gemm_f32_kernel<1><<<grid_x, 256, 0, stream>>>(d_w_bf16, x_tile, o_tile, N, K, 1);
        } else if (rem <= 4) {
            bf16_gemm_f32_kernel<4><<<grid_x, 256, 0, stream>>>(d_w_bf16, x_tile, o_tile, N, K, rem);
        } else {
            bf16_gemm_f32_kernel<8><<<grid_x, 256, 0, stream>>>(d_w_bf16, x_tile, o_tile, N, K, rem);
        }
        ARKUNA_HIP_CHECK(hipGetLastError());
    }
}

void launch_embed_bf16_batch(
    const uint16_t* d_embed_bf16,
    const int32_t* d_token_ids,
    float* d_out,
    int32_t H,
    int32_t B,
    hipStream_t stream)
{
    const dim3 grid((H + 255) / 256, B, 1);
    embed_bf16_batch_kernel<<<grid, 256, 0, stream>>>(d_embed_bf16, d_token_ids, d_out, H);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_rmsnorm_bf16_batch(
    const float* d_x,
    const uint16_t* d_w_bf16,
    float* d_out,
    int32_t H,
    int32_t B,
    float eps,
    hipStream_t stream)
{
    rmsnorm_bf16_batch_kernel<<<B, 256, 0, stream>>>(d_x, d_w_bf16, d_out, H, eps);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_rmsnorm_bf16_and_q8_batch(
    const float* d_x,
    const uint16_t* d_w_bf16,
    float* d_norm_out,
    BlockQ8* d_q8_out,
    int32_t H,
    int32_t B,
    float eps,
    hipStream_t stream,
    bool rotate_fwht128,
    BlockQ8* d_q8_unrot_out)
{
    if (rotate_fwht128 && (H & 127) == 0) {
        rmsnorm_bf16_and_q8_fwht128_kernel<<<B, 256, 0, stream>>>(
            d_x, d_w_bf16, d_norm_out, d_q8_out, d_q8_unrot_out, H, eps);
    } else if (H == 6656) {
        rmsnorm_bf16_and_q8_h6656_kernel<<<B, 256, 0, stream>>>(d_x, d_w_bf16, d_norm_out, d_q8_out, eps);
        if (d_q8_unrot_out != nullptr && d_q8_unrot_out != d_q8_out) {
            ARKUNA_HIP_CHECK(hipMemcpyAsync(
                d_q8_unrot_out, d_q8_out,
                static_cast<size_t>(B) * (H >> 5) * sizeof(BlockQ8),
                hipMemcpyDeviceToDevice, stream));
        }
    } else {
        rmsnorm_bf16_and_q8_generic_kernel<<<B, 256, 0, stream>>>(d_x, d_w_bf16, d_norm_out, d_q8_out, H, eps);
        if (d_q8_unrot_out != nullptr && d_q8_unrot_out != d_q8_out) {
            ARKUNA_HIP_CHECK(hipMemcpyAsync(
                d_q8_unrot_out, d_q8_out,
                static_cast<size_t>(B) * (H >> 5) * sizeof(BlockQ8),
                hipMemcpyDeviceToDevice, stream));
        }
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_head_rmsnorm_rope_bf16_batch(
    float* d_qk,
    const uint16_t* d_w_bf16,
    int32_t n_heads,
    int32_t head_dim,
    int32_t B,
    int32_t start_pos,
    float rope_theta,
    float eps,
    hipStream_t stream,
    const int32_t* d_start_pos)
{
    const dim3 grid(n_heads, B, 1);
    head_rmsnorm_rope_bf16_batch_kernel<<<grid, 256, 0, stream>>>(
        d_qk, d_w_bf16, n_heads, head_dim, start_pos, d_start_pos, rope_theta, eps);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_qk_head_rmsnorm_rope_bf16_batch(
    float* d_q,
    const uint16_t* d_q_w_bf16,
    float* d_k,
    const uint16_t* d_k_w_bf16,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t B,
    int32_t start_pos,
    float rope_theta,
    float eps,
    hipStream_t stream,
    const int32_t* d_start_pos)
{
    const dim3 grid(n_q_heads + n_kv_heads, B, 1);
    qk_head_rmsnorm_rope_bf16_batch_kernel<<<grid, WARP_SIZE, 0, stream>>>(
        d_q, d_q_w_bf16, d_k, d_k_w_bf16, n_q_heads, n_kv_heads, head_dim, start_pos, d_start_pos, rope_theta, eps);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_kv_append_f32_to_f16(
    const float* d_k,
    const float* d_v,
    __half* d_k_cache,
    __half* d_v_cache,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t B,
    int32_t start_pos,
    hipStream_t stream,
    const int32_t* d_start_pos,
    int32_t kv_capacity)
{
    const int32_t kv_dim = n_kv_heads * head_dim;
    const dim3 grid((kv_dim + 255) / 256, B, 1);
    kv_append_f32_to_f16_kernel<<<grid, 256, 0, stream>>>(
        d_k, d_v, d_k_cache, d_v_cache, kv_dim, start_pos, d_start_pos, kv_capacity);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_dflash2_block_attn_8warp_q8(
    const float* d_q,
    const __half* d_k_cache,
    const __half* d_v_cache,
    const float* d_k_noise,
    const float* d_v_noise,
    BlockQ8* d_out_q8,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t ctx_len,
    int32_t sliding_window,
    int32_t kv_capacity,
    hipStream_t stream,
    const int32_t* d_ctx_len)
{
    (void)head_dim;
    const dim3 grid(n_heads, block_size, 1);
    dflash2_block_attn_8warp_q8_kernel<<<grid, 256, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, d_k_noise, d_v_noise, d_out_q8,
        n_heads, n_kv_heads, block_size, ctx_len, d_ctx_len, sliding_window, kv_capacity);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_dspark_block_attn_f32(
    const float* d_q,
    const __half* d_k_cache,
    const __half* d_v_cache,
    const float* d_k_noise,
    const float* d_v_noise,
    float* d_out,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t ctx_len,
    int32_t sliding_window,
    hipStream_t stream,
    const int32_t* d_ctx_len)
{
    const dim3 grid(n_heads, block_size, 1);
    dspark_block_attn_f32_kernel<<<grid, 256, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, d_k_noise, d_v_noise, d_out,
        n_heads, n_kv_heads, head_dim, block_size, ctx_len, d_ctx_len, sliding_window);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_dspark_markov_conf_step(
    const float* d_base_logits_j,
    const float* d_h_j,
    const uint16_t* d_markov_w1_bf16,
    const uint16_t* d_markov_w2_bf16,
    const uint16_t* d_conf_w_bf16,
    const uint16_t* d_conf_b_bf16,
    const int64_t* d_d2t,
    int32_t prev_tok,
    int32_t draft_vocab,
    int32_t H,
    int32_t markov_rank,
    int32_t* d_out_tok,
    float* d_out_conf,
    hipStream_t stream)
{
    dspark_markov_argmax_kernel<<<DSPARK_ARGMAX_BLOCKS, 256, 0, stream>>>(
        d_base_logits_j, d_markov_w1_bf16, d_markov_w2_bf16, d_d2t,
        prev_tok, draft_vocab, markov_rank, d_out_tok);
    ARKUNA_HIP_CHECK(hipGetLastError());

    dspark_confidence_kernel<<<1, 256, 0, stream>>>(
        d_h_j, d_markov_w1_bf16, d_conf_w_bf16, d_conf_b_bf16,
        prev_tok, H, markov_rank, d_out_conf);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

// ---------------------------------------------------------------------------
// 8. DFlash2 2-Tap Grouped Dynamic Causal Convolution
// ---------------------------------------------------------------------------
namespace {

__global__ void dflash2_grouped_conv_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ delta_kernel,
    const uint16_t* __restrict__ base_kernel_bf16,
    float* __restrict__ out,
    BlockQ8* __restrict__ q8_out,
    float* __restrict__ residual_io,
    int32_t B,
    int32_t H,
    int32_t group_size,
    int32_t side)
{
    const int b = blockIdx.y;
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    float val = 0.0f;
    if (h < H) {
        const int num_groups = H / group_size;
        const int g = h / group_size;
        // delta_kernel layout per token b: [2 (side), 2 (tap), num_groups]
        const int d_base = (b * 4 + side * 2) * num_groups;
        // base_kernel layout: [2 (side), 2 (tap), H]
        const int b_base = (side * 2) * H;

        const float c0 = bf16_bits_to_f32(base_kernel_bf16[b_base + h]) + delta_kernel[d_base + g];
        val = x[static_cast<size_t>(b) * H + h] * c0;

        if (b >= 1) {
            const float c1 = bf16_bits_to_f32(base_kernel_bf16[b_base + H + h]) + delta_kernel[d_base + num_groups + g];
            val = fmaf(x[static_cast<size_t>(b - 1) * H + h], c1, val);
        }
        const size_t idx = static_cast<size_t>(b) * H + h;
        if (out != nullptr) out[idx] = val;
        if (residual_io != nullptr) residual_io[idx] += val;
    }

    if (q8_out != nullptr) {
        const int warp_h0 = blockIdx.x * blockDim.x + (threadIdx.x & ~31);
        if (warp_h0 < H) {
            const int ib = b * (H / 32) + blockIdx.x * 8 + (threadIdx.x >> 5);
            detail::quantize_warp_q8(val, ib, threadIdx.x & 31, q8_out);
        }
    }
}

// ---------------------------------------------------------------------------
// 9. Fast Top-16 over [B, V] logits (1 block of 256 threads per row, 16-item heap/insert)
//    Note: V = 248320, B = 7 -> 256 threads * 7 blocks = 1792 threads.
//    To saturate all CUs on gfx1201, we use 32 chunks per row (224 blocks) + final merge!
// ---------------------------------------------------------------------------
constexpr int TOPK_CHUNKS = 32;
__device__ float   g_tk_val[16 * TOPK_CHUNKS * 16];
__device__ int32_t g_tk_idx[16 * TOPK_CHUNKS * 16];
__device__ unsigned int g_tk_done[16];

__device__ __forceinline__ void insert_top16(float* vals, int32_t* ids, float v, int32_t id) {
    if (v <= vals[15]) return;
    int pos = 15;
    while (pos > 0 && v > vals[pos - 1]) {
        vals[pos] = vals[pos - 1];
        ids[pos]  = ids[pos - 1];
        --pos;
    }
    vals[pos] = v;
    ids[pos]  = id;
}

__global__ void topk16_f32_batch_kernel(
    const float* __restrict__ logits_base,
    int32_t* __restrict__ out_ids_base,
    float* __restrict__ out_vals_base,
    int32_t V)
{
    const int bx = blockIdx.x;
    const int b  = blockIdx.y;
    const int n_chunks = gridDim.x;
    const float* logits = logits_base + static_cast<size_t>(b) * V;

    // Each thread finds its local top-4 in scalar registers (zero private spill)
    float tv0 = -INFINITY, tv1 = -INFINITY, tv2 = -INFINITY, tv3 = -INFINITY;
    int32_t ti0 = 0, ti1 = 0, ti2 = 0, ti3 = 0;

    const int stride = n_chunks * 256;
    for (int i = bx * 256 + threadIdx.x; i < V; i += stride) {
        const float v = logits[i];
        if (v > tv3) {
            if (v > tv0) {
                tv3 = tv2; ti3 = ti2; tv2 = tv1; ti2 = ti1; tv1 = tv0; ti1 = ti0; tv0 = v; ti0 = i;
            } else if (v > tv1) {
                tv3 = tv2; ti3 = ti2; tv2 = tv1; ti2 = ti1; tv1 = v; ti1 = i;
            } else if (v > tv2) {
                tv3 = tv2; ti3 = ti2; tv2 = v; ti2 = i;
            } else {
                tv3 = v; ti3 = i;
            }
        }
    }

    __shared__ float s_tv[256 * 4];
    __shared__ int32_t s_ti[256 * 4];
    __shared__ float s_bv[16];
    __shared__ int32_t s_bi[16];
    __shared__ int s_is_last;

    s_tv[threadIdx.x * 4 + 0] = tv0; s_ti[threadIdx.x * 4 + 0] = ti0;
    s_tv[threadIdx.x * 4 + 1] = tv1; s_ti[threadIdx.x * 4 + 1] = ti1;
    s_tv[threadIdx.x * 4 + 2] = tv2; s_ti[threadIdx.x * 4 + 2] = ti2;
    s_tv[threadIdx.x * 4 + 3] = tv3; s_ti[threadIdx.x * 4 + 3] = ti3;
    __syncthreads();

    // Thread 0 merges 1024 local candidates -> chunk top-16
    if (threadIdx.x == 0) {
        for (int k = 0; k < 16; ++k) { s_bv[k] = -INFINITY; s_bi[k] = 0; }
        for (int i = 0; i < 1024; ++i) {
            insert_top16(s_bv, s_bi, s_tv[i], s_ti[i]);
        }
        const int base = (b * TOPK_CHUNKS + bx) * 16;
        for (int k = 0; k < 16; ++k) {
            __hip_atomic_store(&g_tk_val[base + k], s_bv[k], __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_tk_idx[base + k], s_bi[k], __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
        __threadfence();
        const unsigned int prev = atomicInc(&g_tk_done[b], static_cast<unsigned int>(n_chunks - 1));
        s_is_last = (prev == static_cast<unsigned int>(n_chunks - 1)) ? 1 : 0;
    }
    __syncthreads();

    if (s_is_last && threadIdx.x == 0) {
        __threadfence();
        for (int k = 0; k < 16; ++k) { s_bv[k] = -INFINITY; s_bi[k] = 0; }
        for (int c = 0; c < n_chunks; ++c) {
            const int base = (b * TOPK_CHUNKS + c) * 16;
            for (int k = 0; k < 16; ++k) {
                const float cv = __hip_atomic_load(&g_tk_val[base + k], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                const int32_t ci = __hip_atomic_load(&g_tk_idx[base + k], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                insert_top16(s_bv, s_bi, cv, ci);
            }
        }
        for (int k = 0; k < 16; ++k) {
            out_ids_base[b * 16 + k]  = s_bi[k];
            out_vals_base[b * 16 + k] = s_bv[k];
        }
    }
}

// ---------------------------------------------------------------------------
// 10. DFlash2 Candidate Path Selector Step (1 block of 256 threads)
// ---------------------------------------------------------------------------
__global__ void dflash2_selector_step_kernel(
    const float* __restrict__ proj_h,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_vals,
    const uint16_t* __restrict__ pred_cb_bf16,
    const uint16_t* __restrict__ succ_cb_bf16,
    int32_t prev_tok_arg,
    const int32_t* __restrict__ d_prev_tok,
    int32_t rank,
    int32_t top_k,
    float softcap,
    int32_t* __restrict__ out_tok,
    float* __restrict__ out_prob)
{
    const int32_t prev_tok = d_prev_tok ? d_prev_tok[0] : prev_tok_arg;
    __shared__ float s_ctx[256];
    const uint16_t* pred_row = pred_cb_bf16 + static_cast<size_t>(prev_tok) * rank;
    for (int r = threadIdx.x; r < rank; r += blockDim.x) {
        s_ctx[r] = bf16_bits_to_f32(pred_row[r]) * proj_h[r];
    }
    __syncthreads();

    // 8 warps evaluate candidates c = warp_id, warp_id + 8 (for top_k <= 16)
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;

    __shared__ float s_scores[16];
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    for (int c = warp_id; c < top_k; c += 8) {
        const int32_t cid = cand_ids[c];
        const uint16_t* succ_row = succ_cb_bf16 + static_cast<size_t>(cid) * rank;
        float acc = 0.0f;
        for (int r = lane_id; r < rank; r += WARP_SIZE) {
            acc = fmaf(s_ctx[r], bf16_bits_to_f32(succ_row[r]), acc);
        }
        float trans = detail::warp_reduce_sum(acc);
        if (lane_id == 0) {
            float sc = cand_vals[c] + trans;
            if (softcap > 0.0f) sc = softcap * tanhf(sc * inv_cap);
            s_scores[c] = sc;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float best_s = s_scores[0];
        int32_t best_id = cand_ids[0];
        for (int c = 1; c < top_k; ++c) {
            if (s_scores[c] > best_s) {
                best_s = s_scores[c];
                best_id = cand_ids[c];
            }
        }
        out_tok[0] = best_id;
        if (out_prob != nullptr) {
            float sum_exp = 0.0f;
            for (int c = 0; c < top_k; ++c) {
                sum_exp += expf(s_scores[c] - best_s);
            }
            out_prob[0] = 1.0f / sum_exp;
        }
    }
}

} // namespace

void launch_dflash2_grouped_conv_f32(
    const float* d_x,
    const float* d_delta_kernel,
    const uint16_t* d_base_kernel_bf16,
    float* d_out,
    int32_t B,
    int32_t H,
    int32_t group_size,
    int32_t side,
    hipStream_t stream,
    BlockQ8* d_q8_out,
    float* d_residual_io)
{
    const dim3 grid((H + 255) / 256, B, 1);
    dflash2_grouped_conv_f32_kernel<<<grid, 256, 0, stream>>>(
        d_x, d_delta_kernel, d_base_kernel_bf16, d_out, d_q8_out, d_residual_io, B, H, group_size, side);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_topk16_f32_batch(
    const float* d_logits,
    int32_t* d_out_ids,
    float* d_out_vals,
    int32_t V,
    int32_t B,
    hipStream_t stream)
{
    const dim3 grid(TOPK_CHUNKS, B, 1);
    topk16_f32_batch_kernel<<<grid, 256, 0, stream>>>(d_logits, d_out_ids, d_out_vals, V);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_dflash2_selector_step(
    const float* d_proj_h,
    const int32_t* d_cand_ids,
    const float* d_cand_vals,
    const uint16_t* d_pred_cb_bf16,
    const uint16_t* d_succ_cb_bf16,
    int32_t prev_tok,
    int32_t rank,
    int32_t top_k,
    int32_t* d_out_tok,
    hipStream_t stream,
    const int32_t* d_prev_tok,
    float softcap,
    float* d_out_prob)
{
    dflash2_selector_step_kernel<<<1, 256, 0, stream>>>(
        d_proj_h, d_cand_ids, d_cand_vals, d_pred_cb_bf16, d_succ_cb_bf16,
        prev_tok, d_prev_tok, rank, top_k, softcap, d_out_tok, d_out_prob);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

// ============================================================================
// Phase 4 (④): 2-Bit Symmetric Group-128 Interleaved-544B WPERM LM-Head
//              Screening + Top-128 Exact BF16 Rerank -> Sorted Top-16
// ============================================================================
namespace {

using w2_i32x2 = int32_t __attribute__((ext_vector_type(2)));
using w2_i32x8 = int32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ int decode_w2_4(uint32_t q16_shifted) {
#if defined(__HIP_DEVICE_COMPILE__)
    // Map {0,1,2,3} -> {-3 (0xFD), -1 (0xFF), +1 (0x01), +3 (0x03)} in 1 v_perm_b32!
    constexpr uint32_t lut2 = 0x0301FFFDu;
    return static_cast<int>(__builtin_amdgcn_perm(0u, lut2, q16_shifted & 0x03030303u));
#else
    return 0;
#endif
}

// 1 block = 4 warps (128 threads) handles 1 m_tile16 across all n_g128 groups.
// Each warp processes 1 row (sub = warp_id, warp_id+4, ...) with 32 lanes x 4 floats/lane = 128 elements!
__global__ void quantize_bf16_to_w2_g128_wperm_kernel(
    const uint16_t* __restrict__ bf16,
    uint8_t* __restrict__ dst_wperm,
    int32_t M,
    int32_t K)
{
    __shared__ uint8_t s_codes[16][128];
    __shared__ uint16_t s_scales[16];

    const int m_tile = blockIdx.x;
    const int n_g128 = K >> 7;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    uint8_t* tile_dst = dst_wperm + static_cast<size_t>(m_tile) * n_g128 * 544;

    for (int g = 0; g < n_g128; ++g) {
        const int k0 = g << 7;
        for (int sub = warp_id; sub < 16; sub += 4) {
            const int row = (m_tile << 4) + sub;
            const uint16_t* rptr = bf16 + static_cast<size_t>(row) * K + k0;
            float w[4];
            float amax = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v = bf16_bits_to_f32(rptr[j * 32 + lane]);
                w[j] = v;
                amax = fmaxf(amax, fabsf(v));
            }
            amax = detail::warp_reduce_max(amax);
            float alpha = fmaxf(amax * (1.0f / 3.0f), 1e-8f);
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const float inv_a = 1.0f / alpha;
                float num = 0.0f, den = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float q = fminf(3.0f, fmaxf(-3.0f, 2.0f * rintf((w[j] * inv_a + 3.0f) * 0.5f) - 3.0f));
                    num = fmaf(w[j], q, num);
                    den = fmaf(q, q, den);
                }
                num = detail::warp_reduce_sum(num);
                den = detail::warp_reduce_sum(den);
                if (den > 0.0f) alpha = fmaxf(num / den, 1e-8f);
            }
            // Store FP16 scale rounded to exact representable value before final code assignment
            const __half alpha_h = __float2half_rn(alpha);
            const float alpha_q = fmaxf(__half2float(alpha_h), 1e-8f);
            const float inv_aq = 1.0f / alpha_q;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float q = fminf(3.0f, fmaxf(-3.0f, 2.0f * rintf((w[j] * inv_aq + 3.0f) * 0.5f) - 3.0f));
                const uint8_t code = static_cast<uint8_t>((static_cast<int>(q) + 3) >> 1);
                s_codes[sub][j * 32 + lane] = code;
            }
            if (lane == 0) {
                uint16_t bits;
                std::memcpy(&bits, &alpha_h, 2);
                s_scales[sub] = bits;
            }
        }
        __syncthreads();

        if (warp_id == 0) {
            const int sub = lane & 15;
            const int half = lane >> 4;
            uint32_t q[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t* c32 = &s_codes[sub][j * 32];
                uint32_t q16 = 0u;
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const uint32_t c0 = c32[half * 8 + bi];
                    const uint32_t c1 = c32[half * 8 + 4 + bi];
                    const uint32_t c2 = c32[16 + half * 8 + bi];
                    const uint32_t c3 = c32[16 + half * 8 + 4 + bi];
                    q16 |= (c0 | (c1 << 2) | (c2 << 4) | (c3 << 6)) << (bi * 8);
                }
                q[j] = q16;
            }
            uint8_t* blk = tile_dst + static_cast<size_t>(g) * 544;
            reinterpret_cast<uint4*>(blk)[lane] = make_uint4(q[0], q[1], q[2], q[3]);
            if (half == 0) {
                reinterpret_cast<uint16_t*>(blk + 512)[sub] = s_scales[sub];
            }
        }
        __syncthreads();
    }
}

template <int B, int WARPS_PER_BLOCK>
__global__ __attribute__((amdgpu_flat_work_group_size(WARPS_PER_BLOCK * 32, WARPS_PER_BLOCK * 32)))
void gemv_w2_g128_wperm_dp4a_kernel(
    const uint8_t* __restrict__ w2_base,
    const BlockQ8* __restrict__ x_q8,
    float* __restrict__ scores,
    int32_t M,
    int32_t n_blocks)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub = lane & 15;
    const int half = lane >> 4;
    const int m_tile = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (m_tile >= (M >> 4)) return;

    const int n_g128 = n_blocks >> 2;
    if (n_g128 <= 0) return;

    const uint8_t* tile_ptr = detail::hoist_saddr_ptr(
        w2_base + static_cast<size_t>(m_tile) * n_g128 * 544);
    const int half_byte = half * 8;

    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    uint4 w_cur = *reinterpret_cast<const uint4*>(tile_ptr + lane * 16);
    uint16_t sc_cur = *reinterpret_cast<const uint16_t*>(tile_ptr + 512u + sub * 2);

    for (int g = 0; g < n_g128; ++g) {
        uint4 w_nxt = {0u, 0u, 0u, 0u};
        uint16_t sc_nxt = 0u;
        if (g + 1 < n_g128) {
            const uint32_t offn = static_cast<uint32_t>(g + 1) * 544u;
            w_nxt = *reinterpret_cast<const uint4*>(tile_ptr + offn + lane * 16);
            sc_nxt = *reinterpret_cast<const uint16_t*>(tile_ptr + offn + 512u + sub * 2);
        }

        __half sc_h;
        std::memcpy(&sc_h, &sc_cur, 2);
        const float alpha = __half2float(sc_h);
        const uint32_t qs[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
        const int ib0 = g * 4;

        float g_acc[B];
#pragma unroll
        for (int b = 0; b < B; ++b) g_acc[b] = 0.0f;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int v0 = decode_w2_4(qs[j] >> 0);
            const int v1 = decode_w2_4(qs[j] >> 2);
            const int v2 = decode_w2_4(qs[j] >> 4);
            const int v3 = decode_w2_4(qs[j] >> 6);
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const BlockQ8& xb = x_q8[static_cast<size_t>(b) * n_blocks + ib0 + j];
                const auto x_lo = *reinterpret_cast<const detail::u32x2_align4*>(xb.qs + half_byte);
                const auto x_hi = *reinterpret_cast<const detail::u32x2_align4*>(xb.qs + 16 + half_byte);
                int sumi = 0;
                sumi = detail::dp4a_i8(v0, static_cast<int>(x_lo.x), sumi);
                sumi = detail::dp4a_i8(v1, static_cast<int>(x_lo.y), sumi);
                sumi = detail::dp4a_i8(v2, static_cast<int>(x_hi.x), sumi);
                sumi = detail::dp4a_i8(v3, static_cast<int>(x_hi.y), sumi);
                g_acc[b] = fmaf(xb.d, static_cast<float>(sumi), g_acc[b]);
            }
        }
#pragma unroll
        for (int b = 0; b < B; ++b) {
            acc[b] = fmaf(alpha, g_acc[b], acc[b]);
        }

        w_cur = w_nxt;
        sc_cur = sc_nxt;
    }

    const int m_out = (m_tile << 4) + sub;
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float sum = acc[b] + __shfl_xor(acc[b], 16, 32);
        if (half == 0) {
            scores[static_cast<size_t>(b) * M + m_out] = sum;
        }
    }
}

template <int WARPS_PER_BLOCK>
__global__ __attribute__((amdgpu_flat_work_group_size(WARPS_PER_BLOCK * 32, WARPS_PER_BLOCK * 32)))
void gemv_w2_g128_wperm_wmma_kernel(
    const uint8_t* __restrict__ w2_base,
    const BlockQ8* __restrict__ x_q8,
    float* __restrict__ scores,
    int32_t M,
    int32_t n_blocks,
    int32_t B)
{
#if defined(__gfx1201__) || defined(__gfx1200__)
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub = lane & 15;
    const int half = lane >> 4;
    const int m_tile = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (m_tile >= (M >> 4)) return;

    const int n_g128 = n_blocks >> 2;
    if (n_g128 <= 0) return;

    const uint8_t* tile_ptr = detail::hoist_saddr_ptr(
        w2_base + static_cast<size_t>(m_tile) * n_g128 * 544);
    const int bt_safe = (sub < B) ? sub : (B - 1);
    const BlockQ8* x_row = x_q8 + static_cast<size_t>(bt_safe) * n_blocks;
    const int half_byte = half * 8;
    const uint32_t sc_off_half = 512u + static_cast<uint32_t>(half) * 16u;

    float acc[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;

    uint4 w_cur = *reinterpret_cast<const uint4*>(tile_ptr + lane * 16);
    uint4 sc_cur = *reinterpret_cast<const uint4*>(tile_ptr + sc_off_half);

    for (int g = 0; g < n_g128; ++g) {
        uint4 w_nxt = {0u, 0u, 0u, 0u};
        uint4 sc_nxt = {0u, 0u, 0u, 0u};
        if (g + 1 < n_g128) {
            const uint32_t offn = static_cast<uint32_t>(g + 1) * 544u;
            w_nxt = *reinterpret_cast<const uint4*>(tile_ptr + offn + lane * 16);
            sc_nxt = *reinterpret_cast<const uint4*>(tile_ptr + offn + sc_off_half);
        }

        const uint32_t qs[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
        const int ib0 = g * 4;

        float g_acc[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) g_acc[r] = 0.0f;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const w2_i32x2 a_k0 = {decode_w2_4(qs[j] >> 0), decode_w2_4(qs[j] >> 2)};
            const w2_i32x2 a_k1 = {decode_w2_4(qs[j] >> 4), decode_w2_4(qs[j] >> 6)};
            const BlockQ8& xb = x_row[ib0 + j];
            const auto b_lo = *reinterpret_cast<const detail::u32x2_align4*>(xb.qs + half_byte);
            const auto b_hi = *reinterpret_cast<const detail::u32x2_align4*>(xb.qs + 16 + half_byte);
            const w2_i32x2 b_k0 = {static_cast<int32_t>(b_lo.x), static_cast<int32_t>(b_lo.y)};
            const w2_i32x2 b_k1 = {static_cast<int32_t>(b_hi.x), static_cast<int32_t>(b_hi.y)};

            w2_i32x8 c = {0, 0, 0, 0, 0, 0, 0, 0};
            c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_k0, true, b_k0, c, false);
            c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_k1, true, b_k1, c, false);
            const float dx = xb.d;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                g_acc[r] = fmaf(dx, static_cast<float>(c[r]), g_acc[r]);
            }
        }

        const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&sc_cur.x));
        const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&sc_cur.y));
        const float2 a45 = __half22float2(*reinterpret_cast<const __half2*>(&sc_cur.z));
        const float2 a67 = __half22float2(*reinterpret_cast<const __half2*>(&sc_cur.w));
        acc[0] = fmaf(a01.x, g_acc[0], acc[0]);
        acc[1] = fmaf(a01.y, g_acc[1], acc[1]);
        acc[2] = fmaf(a23.x, g_acc[2], acc[2]);
        acc[3] = fmaf(a23.y, g_acc[3], acc[3]);
        acc[4] = fmaf(a45.x, g_acc[4], acc[4]);
        acc[5] = fmaf(a45.y, g_acc[5], acc[5]);
        acc[6] = fmaf(a67.x, g_acc[6], acc[6]);
        acc[7] = fmaf(a67.y, g_acc[7], acc[7]);

        w_cur = w_nxt;
        sc_cur = sc_nxt;
    }

    if (sub < B) {
        const int m0 = (m_tile << 4) + half * 8;
        float* dst = scores + static_cast<size_t>(sub) * M + m0;
        *reinterpret_cast<float4*>(dst)     = make_float4(acc[0], acc[1], acc[2], acc[3]);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    }
#endif
}

// Stage 1A: 32 chunks/row with 32-float cache-line interleaving across blocks so clustered
// low-ID BPE/ASCII tokens [0..255] spread across 8 blocks, and ITEMS_PER_BLOCK=16 (Top-512)
// guarantees 100% retention even if all 16 winners fall in the same 32-token cache line!
template <int ITEMS_PER_BLOCK = 8>
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
void topk256_stage1_kernel(
    const float* __restrict__ rough_scores,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int32_t V)
{
    const int bx = blockIdx.x;
    const int b  = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float* row = rough_scores + static_cast<size_t>(b) * V;

    float tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t ti[4] = {0, 0, 0, 0};

    const int stride32 = gridDim.x * 32;
    const int step = 8 * stride32;
    for (int i = warp_id * stride32 + bx * 32 + lane; i < V; i += step) {
        const float v = row[i];
        if (v > tv[3]) {
            if (v > tv[0]) {
                tv[3] = tv[2]; ti[3] = ti[2]; tv[2] = tv[1]; ti[2] = ti[1];
                tv[1] = tv[0]; ti[1] = ti[0]; tv[0] = v; ti[0] = i;
            } else if (v > tv[1]) {
                tv[3] = tv[2]; ti[3] = ti[2]; tv[2] = tv[1]; ti[2] = ti[1];
                tv[1] = v; ti[1] = i;
            } else if (v > tv[2]) {
                tv[3] = tv[2]; ti[3] = ti[2]; tv[2] = v; ti[2] = i;
            } else {
                tv[3] = v; ti[3] = i;
            }
        }
    }

    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_wt[8];
    __shared__ int32_t s_win_tid;

    int cur = 0;
    const int out_base = (b * gridDim.x + bx) * ITEMS_PER_BLOCK;
    for (int k = 0; k < ITEMS_PER_BLOCK; ++k) {
        float lv = (cur < 4) ? tv[cur] : -INFINITY;
        int32_t li = (cur < 4) ? ti[cur] : 0;
        int32_t lt = tid;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(lv, off, 32);
            const int32_t oi = __shfl_xor(li, off, 32);
            const int32_t ot = __shfl_xor(lt, off, 32);
            if (ov > lv || (ov == lv && ot < lt)) { lv = ov; li = oi; lt = ot; }
        }
        if (lane == 0) { s_wv[warp_id] = lv; s_wi[warp_id] = li; s_wt[warp_id] = lt; }
        __syncthreads();
        if (tid == 0) {
            float bv = s_wv[0]; int32_t bi = s_wi[0]; int32_t bt = s_wt[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_wv[w] > bv || (s_wv[w] == bv && s_wt[w] < bt)) {
                    bv = s_wv[w]; bi = s_wi[w]; bt = s_wt[w];
                }
            }
            out_ids[out_base + k] = bi;
            out_vals[out_base + k] = bv;
            s_win_tid = bt;
        }
        __syncthreads();
        if (tid == s_win_tid) ++cur;
        __syncthreads();
    }
}

// Stage 1B: 256 candidates -> Top-128 IDs via exact parallel rank (1 block/row, 256 threads)
__global__ void topk128_merge_kernel(
    const int32_t* __restrict__ in_ids,
    const float* __restrict__ in_vals,
    int32_t* __restrict__ out_ids)
{
    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    const int b = blockIdx.x;
    const int t = threadIdx.x;
    const float my_v = in_vals[b * 256 + t];
    const int32_t my_i = in_ids[b * 256 + t];
    s_v[t] = my_v;
    s_i[t] = my_i;
    __syncthreads();

    int rank = 0;
    for (int j = 0; j < 256; ++j) {
        const float ov = s_v[j];
        if (ov > my_v || (ov == my_v && j < t)) ++rank;
    }
    if (rank < 128) {
        out_ids[b * 128 + rank] = s_i[t];
    }
}

// Stage 2A: Exact BF16 dot + output_multiplier + tanh softcap for Top-128 candidates (grid(128, D), block(128))
__global__ void rerank_top128_bf16_softcap_kernel(
    const uint16_t* __restrict__ lm_head_bf16,
    const float* __restrict__ h_norm,
    const int32_t* __restrict__ top128_ids,
    float* __restrict__ top128_exact,
    int32_t H,
    float out_mult,
    float softcap)
{
    const int c = blockIdx.x;
    const int b = blockIdx.y;
    const int32_t tok_id = top128_ids[b * 128 + c];
    const uint4* w_u4 = reinterpret_cast<const uint4*>(lm_head_bf16 + static_cast<size_t>(tok_id) * H);
    const float4* x_f4 = reinterpret_cast<const float4*>(h_norm + static_cast<size_t>(b) * H);
    const int n8 = H >> 3;

    float acc = 0.0f;
    for (int i = threadIdx.x; i < n8; i += 128) {
        const uint4 w = w_u4[i];
        const float4 x0 = x_f4[i * 2 + 0];
        const float4 x1 = x_f4[i * 2 + 1];
        acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu)), x0.x, acc);
        acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(w.x >> 16)),      x0.y, acc);
        acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu)), x0.z, acc);
        acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(w.y >> 16)),      x0.w, acc);
        acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(w.z & 0xFFFFu)), x1.x, acc);
        acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(w.z >> 16)),      x1.y, acc);
        acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(w.w & 0xFFFFu)), x1.z, acc);
        acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(w.w >> 16)),      x1.w, acc);
    }
    const float sum = detail::block_reduce_sum<128>(acc);
    if (threadIdx.x == 0) {
        float val = sum * out_mult;
        if (softcap > 0.0f) {
            val = softcap * tanhf(val / softcap);
        }
        top128_exact[b * 128 + c] = val;
    }
}

// Stage 2B: Sorted Top-16 from 128 exact scores via parallel rank (grid(D), block(128))
__global__ void top128_to_top16_kernel(
    const int32_t* __restrict__ in_ids,
    const float* __restrict__ in_exact,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals)
{
    __shared__ float s_v[128];
    const int b = blockIdx.x;
    const int t = threadIdx.x;
    const float my_v = in_exact[b * 128 + t];
    const int32_t my_i = in_ids[b * 128 + t];
    s_v[t] = my_v;
    __syncthreads();

    int rank = 0;
#pragma unroll 4
    for (int j = 0; j < 128; ++j) {
        const float ov = s_v[j];
        if (ov > my_v || (ov == my_v && j < t)) ++rank;
    }
    if (rank < 16) {
        out_ids[b * 16 + rank] = my_i;
        out_vals[b * 16 + rank] = my_v;
    }
}

// Phase Q3: Dequantize 4 contiguous weights at [row, g * 128 + lane * 4 + {0,1,2,3}]
// from TARGET_MODE: 0 = Q8_0, 1 = ROCmFP4 V1, 2 = ROCmFP4 WPERM.
template <int TARGET_MODE>
__device__ __forceinline__ float4 dequant_target_4_f32(
    const uint8_t* __restrict__ target_base,
    int32_t row,
    int32_t K,
    int32_t g,
    int lane)
{
    const int b_sub    = lane >> 3; // 0..3 within 128-group
    const int sub_lane = lane & 7;  // 0..7 within 32-block
    const int n_blocks = K >> 5;
    const int ib       = (g << 2) + b_sub;

    if constexpr (TARGET_MODE == 0) {
        const uint8_t* blk = target_base +
            (static_cast<size_t>(row) * n_blocks + ib) * sizeof(BlockQ8_0);
        uint16_t d_bits;
        std::memcpy(&d_bits, blk, 2);
        __half dh;
        std::memcpy(&dh, &d_bits, 2);
        const float d = __half2float(dh);
        int8_t q[4];
        std::memcpy(q, blk + 2 + (sub_lane << 2), 4);
        return make_float4(
            d * static_cast<float>(q[0]),
            d * static_cast<float>(q[1]),
            d * static_cast<float>(q[2]),
            d * static_cast<float>(q[3]));
    } else if constexpr (TARGET_MODE == 1) {
        const uint8_t* blk = target_base +
            (static_cast<size_t>(row) * n_blocks + ib) * sizeof(BlockRoCmFP4Fast);
        uint32_t q4;
        std::memcpy(&q4, blk + ((sub_lane & 3) << 2), 4);
        const float dw = detail::ue4m3_half_finite_to_f32(blk[16]);
        const int2 dec = detail::decode_rocmfp4_8_nibbles(q4);
        const int32_t pk = (sub_lane < 4) ? dec.x : dec.y;
        int8_t q[4];
        std::memcpy(q, &pk, 4);
        return make_float4(
            dw * static_cast<float>(q[0]),
            dw * static_cast<float>(q[1]),
            dw * static_cast<float>(q[2]),
            dw * static_cast<float>(q[3]));
    } else {
        const int m_tile  = row >> 4;
        const int sub_row = row & 15;
        const int n_pairs = n_blocks >> 1;
        const int kp      = (g << 1) + (b_sub >> 1);
        const int in_pair = b_sub & 1;
        const int half    = (sub_lane >> 1) & 1;
        const int word_i  = (in_pair << 1) | (sub_lane & 1);
        const uint8_t* blk = target_base +
            (static_cast<size_t>(m_tile) * n_pairs + kp) * 544ULL;
        const int wperm_lane = (half << 4) | sub_row;
        const uint32_t q4 = reinterpret_cast<const uint32_t*>(blk)[wperm_lane * 4 + word_i];
        const float dw = detail::ue4m3_half_finite_to_f32(blk[512 + in_pair * 16 + sub_row]);
        const int2 dec = detail::decode_rocmfp4_8_nibbles(q4);
        const int32_t pk = (sub_lane < 4) ? dec.x : dec.y;
        int8_t q[4];
        std::memcpy(q, &pk, 4);
        return make_float4(
            dw * static_cast<float>(q[0]),
            dw * static_cast<float>(q[1]),
            dw * static_cast<float>(q[2]),
            dw * static_cast<float>(q[3]));
    }
}

template <int TARGET_MODE>
__global__ __attribute__((amdgpu_flat_work_group_size(128, 128)))
void quantize_target_out_to_w2_g128_wperm_kernel(
    const uint8_t* __restrict__ target_base,
    uint8_t* __restrict__ dst_wperm,
    int32_t M,
    int32_t K,
    bool apply_fwht128)
{
    __shared__ alignas(4) uint8_t s_codes[16][128];
    __shared__ uint16_t s_scales[16];

    const int m_tile = blockIdx.x;
    const int n_g128 = K >> 7;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    uint8_t* tile_dst = dst_wperm + static_cast<size_t>(m_tile) * n_g128 * 544ULL;

    for (int g = 0; g < n_g128; ++g) {
        for (int sub = warp_id; sub < 16; sub += 4) {
            const int row = (m_tile << 4) + sub;
            const float4 w4 = dequant_target_4_f32<TARGET_MODE>(target_base, row, K, g, lane);
            float w[4] = {w4.x, w4.y, w4.z, w4.w};
            if (apply_fwht128) {
                detail::wave32_fwht_inplace<128>(w, lane);
            }

            float amax = fmaxf(fmaxf(fabsf(w[0]), fabsf(w[1])), fmaxf(fabsf(w[2]), fabsf(w[3])));
            amax = detail::warp_reduce_max(amax);
            float alpha = fmaxf(amax * (1.0f / 3.0f), 1e-8f);
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const float inv_a = 1.0f / alpha;
                float num = 0.0f, den = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float q = fminf(3.0f, fmaxf(-3.0f, 2.0f * rintf((w[j] * inv_a + 3.0f) * 0.5f) - 3.0f));
                    num = fmaf(w[j], q, num);
                    den = fmaf(q, q, den);
                }
                num = detail::warp_reduce_sum(num);
                den = detail::warp_reduce_sum(den);
                if (den > 0.0f) alpha = fmaxf(num / den, 1e-8f);
            }
            const __half alpha_h = __float2half_rn(alpha);
            const float alpha_q = fmaxf(__half2float(alpha_h), 1e-8f);
            const float inv_aq = 1.0f / alpha_q;
            uint32_t packed_codes = 0u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float q = fminf(3.0f, fmaxf(-3.0f, 2.0f * rintf((w[j] * inv_aq + 3.0f) * 0.5f) - 3.0f));
                const uint32_t code = static_cast<uint32_t>((static_cast<int>(q) + 3) >> 1) & 3u;
                packed_codes |= (code << (j * 8));
            }
            *reinterpret_cast<uint32_t*>(&s_codes[sub][lane * 4]) = packed_codes;
            if (lane == 0) {
                uint16_t bits;
                std::memcpy(&bits, &alpha_h, 2);
                s_scales[sub] = bits;
            }
        }
        __syncthreads();

        if (warp_id == 0) {
            const int sub = lane & 15;
            const int half = lane >> 4;
            uint32_t q[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t* c32 = &s_codes[sub][j * 32];
                uint32_t q16 = 0u;
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const uint32_t c0 = c32[half * 8 + bi];
                    const uint32_t c1 = c32[half * 8 + 4 + bi];
                    const uint32_t c2 = c32[16 + half * 8 + bi];
                    const uint32_t c3 = c32[16 + half * 8 + 4 + bi];
                    q16 |= (c0 | (c1 << 2) | (c2 << 4) | (c3 << 6)) << (bi * 8);
                }
                q[j] = q16;
            }
            uint8_t* blk = tile_dst + static_cast<size_t>(g) * 544ULL;
            reinterpret_cast<uint4*>(blk)[lane] = make_uint4(q[0], q[1], q[2], q[3]);
            if (half == 0) {
                reinterpret_cast<uint16_t*>(blk + 512)[sub] = s_scales[sub];
            }
        }
        __syncthreads();
    }
}

template <int TARGET_MODE>
__device__ __forceinline__ void decode_target_i8x4_and_scale(
    const uint8_t* __restrict__ target_base,
    int32_t row,
    int32_t K,
    int32_t g,
    int lane,
    int32_t& out_i8x4,
    float& out_scale)
{
    const int b_sub    = lane >> 3;
    const int sub_lane = lane & 7;
    const int n_blocks = K >> 5;
    const int ib       = (g << 2) + b_sub;

    if constexpr (TARGET_MODE == 0) {
        const uint8_t* blk = target_base +
            (static_cast<size_t>(row) * n_blocks + ib) * sizeof(BlockQ8_0);
        uint16_t d_bits;
        std::memcpy(&d_bits, blk, 2);
        __half dh;
        std::memcpy(&dh, &d_bits, 2);
        out_scale = __half2float(dh);
        std::memcpy(&out_i8x4, blk + 2 + (sub_lane << 2), 4);
    } else if constexpr (TARGET_MODE == 1) {
        const uint8_t* blk = target_base +
            (static_cast<size_t>(row) * n_blocks + ib) * sizeof(BlockRoCmFP4Fast);
        uint32_t q4;
        std::memcpy(&q4, blk + ((sub_lane & 3) << 2), 4);
        out_scale = detail::ue4m3_half_finite_to_f32(blk[16]);
        const int2 dec = detail::decode_rocmfp4_8_nibbles(q4);
        out_i8x4 = (sub_lane < 4) ? dec.x : dec.y;
    } else {
        const int m_tile  = row >> 4;
        const int sub_row = row & 15;
        const int n_pairs = n_blocks >> 1;
        const int kp      = (g << 1) + (b_sub >> 1);
        const int in_pair = b_sub & 1;
        const int half    = (sub_lane >> 1) & 1;
        const int word_i  = (in_pair << 1) | (sub_lane & 1);
        const uint8_t* blk = target_base +
            (static_cast<size_t>(m_tile) * n_pairs + kp) * 544ULL;
        const int wperm_lane = (half << 4) | sub_row;
        const uint32_t q4 = reinterpret_cast<const uint32_t*>(blk)[wperm_lane * 4 + word_i];
        out_scale = detail::ue4m3_half_finite_to_f32(blk[512 + in_pair * 16 + sub_row]);
        const int2 dec = detail::decode_rocmfp4_8_nibbles(q4);
        out_i8x4 = (sub_lane < 4) ? dec.x : dec.y;
    }
}

template <int TARGET_MODE, int K_CAND>
__global__ __attribute__((amdgpu_flat_work_group_size(128, 128)))
void rerank_topk_target_kernel(
    const uint8_t* __restrict__ target_base,
    const BlockQ8* __restrict__ x_q8_unrot,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_vals,
    float* __restrict__ top_exact,
    int32_t H)
{
    const int c = blockIdx.x;
    const int b = blockIdx.y;
    if (!(top_vals[b * K_CAND + c] > -INFINITY)) {
        if (threadIdx.x == 0) top_exact[b * K_CAND + c] = -INFINITY;
        return;
    }
    const int32_t tok_id = top_ids[b * K_CAND + c];

    const int warp_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int b_sub    = lane >> 3;
    const int sub_lane = lane & 7;
    const int n_blocks = H >> 5;
    const int n_g128   = H >> 7;
    const BlockQ8* x_row = x_q8_unrot + static_cast<size_t>(b) * n_blocks;

    __shared__ float s_wsum[4];
    float acc = 0.0f;
    for (int g = warp_id; g < n_g128; g += 4) {
        int32_t w_i8x4 = 0;
        float dw = 0.0f;
        decode_target_i8x4_and_scale<TARGET_MODE>(target_base, tok_id, H, g, lane, w_i8x4, dw);
        const BlockQ8& xb = x_row[(g << 2) + b_sub];
        const int32_t x_i8x4 = *reinterpret_cast<const int32_t*>(xb.qs + (sub_lane << 2));
        int sumi = detail::dp4a_i8(w_i8x4, x_i8x4, 0);
        sumi += __shfl_xor(sumi, 4, 32);
        sumi += __shfl_xor(sumi, 2, 32);
        sumi += __shfl_xor(sumi, 1, 32);
        if (sub_lane == 0) {
            acc = fmaf(dw * xb.d, static_cast<float>(sumi), acc);
        }
    }
    // Sum the 4 sub-warps (lanes 0, 8, 16, 24) inside each warp
    acc += __shfl_xor(acc, 8, 32);
    acc += __shfl_xor(acc, 16, 32);
    if (lane == 0) s_wsum[warp_id] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        top_exact[b * K_CAND + c] = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
    }
}

template <int K_CAND>
__global__ __attribute__((amdgpu_flat_work_group_size(K_CAND, K_CAND)))
void topk_to_top16_kernel(
    const int32_t* __restrict__ in_ids,
    const float* __restrict__ in_exact,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals)
{
    __shared__ float s_v[K_CAND];
    const int b = blockIdx.x;
    const int t = threadIdx.x;
    const int32_t my_i = in_ids[b * K_CAND + t];
    const float my_v = (my_i >= 0) ? in_exact[b * K_CAND + t] : -INFINITY;
    s_v[t] = my_v;
    if (t < 16) {
        out_ids[b * 16 + t] = 0;
        out_vals[b * 16 + t] = -INFINITY;
    }
    __syncthreads();

    if (my_i >= 0 && my_v > -INFINITY) {
        int rank = 0;
#pragma unroll 4
        for (int j = 0; j < K_CAND; ++j) {
            const float ov = s_v[j];
            if (ov > my_v || (ov == my_v && j < t)) ++rank;
        }
        if (rank < 16) {
            out_ids[b * 16 + rank] = my_i;
            out_vals[b * 16 + rank] = my_v;
        }
    }
}

// ============================================================================
// Phase Q3: Zero-LDS 3-Bit Symmetric Group-128 Interleaved-800B WPERM LM-Head
//           Screen ({-13, -8, -4, -1, +1, +4, +8, +13} x FP16 scale, 3.125 bpw)
// ============================================================================
constexpr uint32_t W3_LUT_I8_LO = 0xFFFCF8F3u; // {-13, -8, -4, -1}
constexpr uint32_t W3_LUT_I8_HI = 0x0D080401u; // { +1, +4, +8, +13}

__device__ __forceinline__ int4 decode_w3_16(uint32_t q2, uint32_t q1_lo4) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t sel0 = ( q2        & 0x03030303u) | ((q1_lo4 << 2) & 0x04040404u);
    const uint32_t sel1 = ((q2 >> 2)  & 0x03030303u) | ((q1_lo4 << 1) & 0x04040404u);
    const uint32_t sel2 = ((q2 >> 4)  & 0x03030303u) | ( q1_lo4       & 0x04040404u);
    const uint32_t sel3 = ((q2 >> 6)  & 0x03030303u) | ((q1_lo4 >> 1) & 0x04040404u);
    return make_int4(
        static_cast<int>(__builtin_amdgcn_perm(W3_LUT_I8_HI, W3_LUT_I8_LO, sel0)),
        static_cast<int>(__builtin_amdgcn_perm(W3_LUT_I8_HI, W3_LUT_I8_LO, sel1)),
        static_cast<int>(__builtin_amdgcn_perm(W3_LUT_I8_HI, W3_LUT_I8_LO, sel2)),
        static_cast<int>(__builtin_amdgcn_perm(W3_LUT_I8_HI, W3_LUT_I8_LO, sel3)));
#else
    (void)q2; (void)q1_lo4;
    return make_int4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void quant_w3_lloyd13(float x, float d, float inv_d, uint8_t& out_code, float& out_val) {
    const float ax = fabsf(x) * inv_d;
    uint8_t pos_idx;
    float mag;
    if (ax < 6.0f) {
        if (ax < 2.5f) { pos_idx = 0u; mag = 1.0f; }
        else           { pos_idx = 1u; mag = 4.0f; }
    } else {
        if (ax < 10.5f) { pos_idx = 2u; mag = 8.0f; }
        else            { pos_idx = 3u; mag = 13.0f; }
    }
    if (x < 0.0f) {
        out_code = static_cast<uint8_t>(3u - pos_idx);
        out_val  = -mag * d;
    } else {
        out_code = static_cast<uint8_t>(4u + pos_idx);
        out_val  = mag * d;
    }
}

template <int TARGET_MODE>
__global__ __attribute__((amdgpu_flat_work_group_size(128, 128)))
void quantize_target_out_to_w3_g128_wperm_kernel(
    const uint8_t* __restrict__ target_base,
    uint8_t* __restrict__ dst_wperm,
    int32_t M,
    int32_t K,
    bool apply_fwht128)
{
    __shared__ alignas(4) uint8_t s_codes[16][128];
    __shared__ uint16_t s_scales[16];

    const int m_tile = blockIdx.x;
    const int n_g128 = K >> 7;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    uint8_t* tile_dst = dst_wperm + static_cast<size_t>(m_tile) * n_g128 * 800ULL;

    for (int g = 0; g < n_g128; ++g) {
        for (int sub = warp_id; sub < 16; sub += 4) {
            const int row = (m_tile << 4) + sub;
            const float4 w4 = dequant_target_4_f32<TARGET_MODE>(target_base, row, K, g, lane);
            float w[4] = {w4.x, w4.y, w4.z, w4.w};
            if (apply_fwht128) {
                detail::wave32_fwht_inplace<128>(w, lane);
            }

            float amax = fmaxf(fmaxf(fabsf(w[0]), fabsf(w[1])), fmaxf(fabsf(w[2]), fabsf(w[3])));
            amax = detail::warp_reduce_max(amax);
            __half best_h = __float2half(0.0f);
            if (amax > 0.0f) {
                float best_err = 1e38f;
                for (int step = 0; step < 17; ++step) {
                    const float alpha = 0.68f + 0.025f * static_cast<float>(step);
                    const __half dh = __float2half_rn((amax * alpha) * (1.0f / 13.0f));
                    const float d = __half2float(dh);
                    if (!(d > 0.0f)) continue;
                    const float inv_d = 1.0f / d;
                    float lerr = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint8_t c; float qv;
                        quant_w3_lloyd13(w[j], d, inv_d, c, qv);
                        const float df = w[j] - qv;
                        lerr = fmaf(df, df, lerr);
                    }
                    const float terr = detail::warp_reduce_sum(lerr);
                    if (terr < best_err) {
                        best_err = terr;
                        best_h = dh;
                    }
                }
            }
            const float d = __half2float(best_h);
            const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint32_t packed_codes = 0u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint8_t c = 4u; float qv = 0.0f;
                if (d > 0.0f) quant_w3_lloyd13(w[j], d, inv_d, c, qv);
                packed_codes |= (static_cast<uint32_t>(c) << (j * 8));
            }
            *reinterpret_cast<uint32_t*>(&s_codes[sub][lane * 4]) = packed_codes;
            if (lane == 0) {
                uint16_t bits;
                std::memcpy(&bits, &best_h, 2);
                s_scales[sub] = bits;
            }
        }
        __syncthreads();

        if (warp_id == 0) {
            const int sub = lane & 15;
            const int half = lane >> 4;
            uint32_t q2_w[4] = {0u, 0u, 0u, 0u};
            uint32_t q1_w[2] = {0u, 0u};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t* c32 = &s_codes[sub][j * 32];
                uint32_t w2 = 0u;
                uint32_t w1_nib = 0u;
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const uint32_t c0 = c32[half * 8 + bi];
                    const uint32_t c1 = c32[half * 8 + 4 + bi];
                    const uint32_t c2 = c32[16 + half * 8 + bi];
                    const uint32_t c3 = c32[16 + half * 8 + 4 + bi];
                    w2 |= ((c0 & 3u) | ((c1 & 3u) << 2) | ((c2 & 3u) << 4) | ((c3 & 3u) << 6)) << (bi * 8);
                    w1_nib |= (((c0 >> 2) & 1u) | (((c1 >> 2) & 1u) << 1) |
                               (((c2 >> 2) & 1u) << 2) | (((c3 >> 2) & 1u) << 3)) << (bi * 8);
                }
                q2_w[j] = w2;
                q1_w[j >> 1] |= (w1_nib << ((j & 1) * 4));
            }
            uint8_t* blk = tile_dst + static_cast<size_t>(g) * 800ULL;
            reinterpret_cast<uint4*>(blk)[lane] = make_uint4(q2_w[0], q2_w[1], q2_w[2], q2_w[3]);
            reinterpret_cast<uint2*>(blk + 512)[lane] = make_uint2(q1_w[0], q1_w[1]);
            if (half == 0) {
                reinterpret_cast<uint16_t*>(blk + 768)[sub] = s_scales[sub];
            }
        }
        __syncthreads();
    }
}

template <int B, int WARPS_PER_BLOCK>
__global__ __attribute__((amdgpu_flat_work_group_size(WARPS_PER_BLOCK * 32, WARPS_PER_BLOCK * 32)))
void gemv_w3_g128_wperm_dp4a_kernel(
    const uint8_t* __restrict__ w3_base,
    const BlockQ8* __restrict__ x_q8,
    float* __restrict__ scores,
    int32_t M,
    int32_t n_blocks)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub = lane & 15;
    const int half = lane >> 4;
    const int m_tile = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (m_tile >= (M >> 4)) return;

    const int n_g128 = n_blocks >> 2;
    if (n_g128 <= 0) return;

    const uint8_t* tile_ptr = detail::hoist_saddr_ptr(
        w3_base + static_cast<size_t>(m_tile) * n_g128 * 800ULL);
    const int half_byte = half * 8;

    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    uint4 q2_cur = *reinterpret_cast<const uint4*>(tile_ptr + lane * 16);
    uint2 q1_cur = *reinterpret_cast<const uint2*>(tile_ptr + 512u + lane * 8);
    uint16_t sc_cur = *reinterpret_cast<const uint16_t*>(tile_ptr + 768u + sub * 2);

    for (int g = 0; g < n_g128; ++g) {
        uint4 q2_nxt = {0u, 0u, 0u, 0u};
        uint2 q1_nxt = {0u, 0u};
        uint16_t sc_nxt = 0u;
        if (g + 1 < n_g128) {
            const uint32_t offn = static_cast<uint32_t>(g + 1) * 800u;
            q2_nxt = *reinterpret_cast<const uint4*>(tile_ptr + offn + lane * 16);
            q1_nxt = *reinterpret_cast<const uint2*>(tile_ptr + offn + 512u + lane * 8);
            sc_nxt = *reinterpret_cast<const uint16_t*>(tile_ptr + offn + 768u + sub * 2);
        }

        __half sc_h;
        std::memcpy(&sc_h, &sc_cur, 2);
        const float alpha = __half2float(sc_h);
        const uint32_t q2s[4] = {q2_cur.x, q2_cur.y, q2_cur.z, q2_cur.w};
        const uint32_t q1s[4] = {q1_cur.x, q1_cur.x >> 4, q1_cur.y, q1_cur.y >> 4};
        const int ib0 = g * 4;

        float g_acc[B];
#pragma unroll
        for (int b = 0; b < B; ++b) g_acc[b] = 0.0f;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int4 vw = decode_w3_16(q2s[j], q1s[j]);
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const BlockQ8& xb = x_q8[static_cast<size_t>(b) * n_blocks + ib0 + j];
                const auto x_lo = *reinterpret_cast<const detail::u32x2_align4*>(xb.qs + half_byte);
                const auto x_hi = *reinterpret_cast<const detail::u32x2_align4*>(xb.qs + 16 + half_byte);
                int sumi = 0;
                sumi = detail::dp4a_i8(vw.x, static_cast<int>(x_lo.x), sumi);
                sumi = detail::dp4a_i8(vw.y, static_cast<int>(x_lo.y), sumi);
                sumi = detail::dp4a_i8(vw.z, static_cast<int>(x_hi.x), sumi);
                sumi = detail::dp4a_i8(vw.w, static_cast<int>(x_hi.y), sumi);
                g_acc[b] = fmaf(xb.d, static_cast<float>(sumi), g_acc[b]);
            }
        }
#pragma unroll
        for (int b = 0; b < B; ++b) {
            acc[b] = fmaf(alpha, g_acc[b], acc[b]);
        }

        q2_cur = q2_nxt;
        q1_cur = q1_nxt;
        sc_cur = sc_nxt;
    }

    const int m_out = (m_tile << 4) + sub;
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float sum = acc[b] + __shfl_xor(acc[b], 16, 32);
        if (half == 0) {
            scores[static_cast<size_t>(b) * M + m_out] = sum;
        }
    }
}

template <int WARPS_PER_BLOCK>
__global__ __attribute__((amdgpu_flat_work_group_size(WARPS_PER_BLOCK * 32, WARPS_PER_BLOCK * 32)))
void gemv_w3_g128_wperm_wmma_kernel(
    const uint8_t* __restrict__ w3_base,
    const BlockQ8* __restrict__ x_q8,
    float* __restrict__ scores,
    int32_t M,
    int32_t n_blocks,
    int32_t B)
{
#if defined(__gfx1201__) || defined(__gfx1200__)
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub = lane & 15;
    const int half = lane >> 4;
    const int m_tile = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (m_tile >= (M >> 4)) return;

    const int n_g128 = n_blocks >> 2;
    if (n_g128 <= 0) return;

    const uint8_t* tile_ptr = detail::hoist_saddr_ptr(
        w3_base + static_cast<size_t>(m_tile) * n_g128 * 800ULL);
    const int bt_safe = (sub < B) ? sub : (B - 1);
    const BlockQ8* x_row = x_q8 + static_cast<size_t>(bt_safe) * n_blocks;
    const int half_byte = half * 8;
    const uint32_t sc_off_half = 768u + static_cast<uint32_t>(half) * 16u;

    float acc[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;

    uint4 q2_cur = *reinterpret_cast<const uint4*>(tile_ptr + lane * 16);
    uint2 q1_cur = *reinterpret_cast<const uint2*>(tile_ptr + 512u + lane * 8);
    uint4 sc_cur = *reinterpret_cast<const uint4*>(tile_ptr + sc_off_half);

    for (int g = 0; g < n_g128; ++g) {
        uint4 q2_nxt = {0u, 0u, 0u, 0u};
        uint2 q1_nxt = {0u, 0u};
        uint4 sc_nxt = {0u, 0u, 0u, 0u};
        if (g + 1 < n_g128) {
            const uint32_t offn = static_cast<uint32_t>(g + 1) * 800u;
            q2_nxt = *reinterpret_cast<const uint4*>(tile_ptr + offn + lane * 16);
            q1_nxt = *reinterpret_cast<const uint2*>(tile_ptr + offn + 512u + lane * 8);
            sc_nxt = *reinterpret_cast<const uint4*>(tile_ptr + offn + sc_off_half);
        }

        const uint32_t q2s[4] = {q2_cur.x, q2_cur.y, q2_cur.z, q2_cur.w};
        const uint32_t q1s[4] = {q1_cur.x, q1_cur.x >> 4, q1_cur.y, q1_cur.y >> 4};
        const int ib0 = g * 4;

        float g_acc[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) g_acc[r] = 0.0f;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int4 vw = decode_w3_16(q2s[j], q1s[j]);
            const w2_i32x2 a_k0 = {vw.x, vw.y};
            const w2_i32x2 a_k1 = {vw.z, vw.w};
            const BlockQ8& xb = x_row[ib0 + j];
            const auto b_lo = *reinterpret_cast<const detail::u32x2_align4*>(xb.qs + half_byte);
            const auto b_hi = *reinterpret_cast<const detail::u32x2_align4*>(xb.qs + 16 + half_byte);
            const w2_i32x2 b_k0 = {static_cast<int32_t>(b_lo.x), static_cast<int32_t>(b_lo.y)};
            const w2_i32x2 b_k1 = {static_cast<int32_t>(b_hi.x), static_cast<int32_t>(b_hi.y)};

            w2_i32x8 c = {0, 0, 0, 0, 0, 0, 0, 0};
            c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_k0, true, b_k0, c, false);
            c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_k1, true, b_k1, c, false);
            const float dx = xb.d;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                g_acc[r] = fmaf(dx, static_cast<float>(c[r]), g_acc[r]);
            }
        }

        const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&sc_cur.x));
        const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&sc_cur.y));
        const float2 a45 = __half22float2(*reinterpret_cast<const __half2*>(&sc_cur.z));
        const float2 a67 = __half22float2(*reinterpret_cast<const __half2*>(&sc_cur.w));
        acc[0] = fmaf(a01.x, g_acc[0], acc[0]);
        acc[1] = fmaf(a01.y, g_acc[1], acc[1]);
        acc[2] = fmaf(a23.x, g_acc[2], acc[2]);
        acc[3] = fmaf(a23.y, g_acc[3], acc[3]);
        acc[4] = fmaf(a45.x, g_acc[4], acc[4]);
        acc[5] = fmaf(a45.y, g_acc[5], acc[5]);
        acc[6] = fmaf(a67.x, g_acc[6], acc[6]);
        acc[7] = fmaf(a67.y, g_acc[7], acc[7]);

        q2_cur = q2_nxt;
        q1_cur = q1_nxt;
        sc_cur = sc_nxt;
    }

    if (sub < B) {
        const int m0 = (m_tile << 4) + half * 8;
        float* dst = scores + static_cast<size_t>(sub) * M + m0;
        *reinterpret_cast<float4*>(dst)     = make_float4(acc[0], acc[1], acc[2], acc[3]);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    }
#endif
}

} // namespace

void launch_quantize_bf16_to_w2_g128_wperm(
    const uint16_t* d_bf16,
    void* d_w2_wperm,
    int32_t M,
    int32_t K,
    hipStream_t stream)
{
    quantize_bf16_to_w2_g128_wperm_kernel<<<M >> 4, 128, 0, stream>>>(
        d_bf16, static_cast<uint8_t*>(d_w2_wperm), M, K);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_quantize_target_out_to_w2_g128_wperm(
    const void* d_target_out,
    int32_t target_mode,
    void* d_w2_wperm,
    int32_t M,
    int32_t K,
    bool apply_fwht128,
    hipStream_t stream)
{
    if ((M & 15) != 0 || (K & 127) != 0) {
        std::fprintf(stderr, "launch_quantize_target_out_to_w2_g128_wperm requires M%%16==0 && K%%128==0 (M=%d, K=%d)\n", M, K);
        std::abort();
    }
    const auto* src = static_cast<const uint8_t*>(d_target_out);
    auto* dst = static_cast<uint8_t*>(d_w2_wperm);
    switch (target_mode) {
        case 0:
            quantize_target_out_to_w2_g128_wperm_kernel<0><<<M >> 4, 128, 0, stream>>>(src, dst, M, K, apply_fwht128);
            break;
        case 1:
            quantize_target_out_to_w2_g128_wperm_kernel<1><<<M >> 4, 128, 0, stream>>>(src, dst, M, K, apply_fwht128);
            break;
        default:
            quantize_target_out_to_w2_g128_wperm_kernel<2><<<M >> 4, 128, 0, stream>>>(src, dst, M, K, apply_fwht128);
            break;
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_quantize_target_out_to_w3_g128_wperm(
    const void* d_target_out,
    int32_t target_mode,
    void* d_w3_wperm,
    int32_t M,
    int32_t K,
    bool apply_fwht128,
    hipStream_t stream)
{
    if ((M & 15) != 0 || (K & 127) != 0) {
        std::fprintf(stderr, "launch_quantize_target_out_to_w3_g128_wperm requires M%%16==0 && K%%128==0 (M=%d, K=%d)\n", M, K);
        std::abort();
    }
    const auto* src = static_cast<const uint8_t*>(d_target_out);
    auto* dst = static_cast<uint8_t*>(d_w3_wperm);
    switch (target_mode) {
        case 0:
            quantize_target_out_to_w3_g128_wperm_kernel<0><<<M >> 4, 128, 0, stream>>>(src, dst, M, K, apply_fwht128);
            break;
        case 1:
            quantize_target_out_to_w3_g128_wperm_kernel<1><<<M >> 4, 128, 0, stream>>>(src, dst, M, K, apply_fwht128);
            break;
        default:
            quantize_target_out_to_w3_g128_wperm_kernel<2><<<M >> 4, 128, 0, stream>>>(src, dst, M, K, apply_fwht128);
            break;
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_gemv_w3_g128_wperm_q8_batch(
    const void* d_w3_wperm,
    const BlockQ8* d_x_q8,
    float* d_scores,
    int32_t M,
    int32_t K,
    int32_t B,
    hipStream_t stream)
{
    constexpr int WARPS_PER_BLOCK = 4;
    const int32_t n_blocks = K / QK_ROCMFP4;
    const int32_t n_tiles = M >> 4;
    const int grid = (n_tiles + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    const dim3 block(WARPS_PER_BLOCK * WARP_SIZE);
    const auto* w = static_cast<const uint8_t*>(d_w3_wperm);

    switch (B) {
        case 1: gemv_w3_g128_wperm_dp4a_kernel<1, WARPS_PER_BLOCK><<<grid, block, 0, stream>>>(w, d_x_q8, d_scores, M, n_blocks); break;
        case 2: gemv_w3_g128_wperm_dp4a_kernel<2, WARPS_PER_BLOCK><<<grid, block, 0, stream>>>(w, d_x_q8, d_scores, M, n_blocks); break;
        case 3: gemv_w3_g128_wperm_dp4a_kernel<3, WARPS_PER_BLOCK><<<grid, block, 0, stream>>>(w, d_x_q8, d_scores, M, n_blocks); break;
        case 4: gemv_w3_g128_wperm_dp4a_kernel<4, WARPS_PER_BLOCK><<<grid, block, 0, stream>>>(w, d_x_q8, d_scores, M, n_blocks); break;
        default: gemv_w3_g128_wperm_wmma_kernel<WARPS_PER_BLOCK><<<grid, block, 0, stream>>>(w, d_x_q8, d_scores, M, n_blocks, B); break;
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_topk256_rerank_target_top16_batch(
    const float* d_rough_scores,
    const void* d_target_out,
    int32_t target_mode,
    const BlockQ8* d_x_q8_unrot,
    int32_t* d_top256_ids,
    float* d_top256_vals,
    float* d_top256_exact,
    int32_t* d_out_top16_ids,
    float* d_out_top16_vals,
    int32_t V,
    int32_t H,
    int32_t D,
    hipStream_t stream,
    int32_t rerank_k)
{
    const auto* w = static_cast<const uint8_t*>(d_target_out);
    if (rerank_k >= 512) {
        topk256_stage1_kernel<16><<<dim3(32, D), 256, 0, stream>>>(d_rough_scores, d_top256_ids, d_top256_vals, V);
        ARKUNA_HIP_CHECK(hipGetLastError());
        switch (target_mode) {
            case 0:
                rerank_topk_target_kernel<0, 512><<<dim3(512, D), 128, 0, stream>>>(w, d_x_q8_unrot, d_top256_ids, d_top256_vals, d_top256_exact, H);
                break;
            case 1:
                rerank_topk_target_kernel<1, 512><<<dim3(512, D), 128, 0, stream>>>(w, d_x_q8_unrot, d_top256_ids, d_top256_vals, d_top256_exact, H);
                break;
            default:
                rerank_topk_target_kernel<2, 512><<<dim3(512, D), 128, 0, stream>>>(w, d_x_q8_unrot, d_top256_ids, d_top256_vals, d_top256_exact, H);
                break;
        }
        ARKUNA_HIP_CHECK(hipGetLastError());
        topk_to_top16_kernel<512><<<D, 512, 0, stream>>>(d_top256_ids, d_top256_exact, d_out_top16_ids, d_out_top16_vals);
        ARKUNA_HIP_CHECK(hipGetLastError());
        return;
    }

    topk256_stage1_kernel<<<dim3(32, D), 256, 0, stream>>>(d_rough_scores, d_top256_ids, d_top256_vals, V);
    ARKUNA_HIP_CHECK(hipGetLastError());
    switch (target_mode) {
        case 0:
            rerank_topk_target_kernel<0, 256><<<dim3(256, D), 128, 0, stream>>>(w, d_x_q8_unrot, d_top256_ids, d_top256_vals, d_top256_exact, H);
            break;
        case 1:
            rerank_topk_target_kernel<1, 256><<<dim3(256, D), 128, 0, stream>>>(w, d_x_q8_unrot, d_top256_ids, d_top256_vals, d_top256_exact, H);
            break;
        default:
            rerank_topk_target_kernel<2, 256><<<dim3(256, D), 128, 0, stream>>>(w, d_x_q8_unrot, d_top256_ids, d_top256_vals, d_top256_exact, H);
            break;
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
    topk_to_top16_kernel<256><<<D, 256, 0, stream>>>(d_top256_ids, d_top256_exact, d_out_top16_ids, d_out_top16_vals);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_gemv_w2_g128_wperm_q8_batch(
    const void* d_w2_wperm,
    const BlockQ8* d_x_q8,
    float* d_scores,
    int32_t M,
    int32_t K,
    int32_t B,
    hipStream_t stream)
{
    constexpr int WARPS_PER_BLOCK = 4;
    const int32_t n_blocks = K / QK_ROCMFP4;
    const int32_t n_tiles = M >> 4;
    const int grid = (n_tiles + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    const dim3 block(WARPS_PER_BLOCK * WARP_SIZE);
    const auto* w = static_cast<const uint8_t*>(d_w2_wperm);

    switch (B) {
        case 1: gemv_w2_g128_wperm_dp4a_kernel<1, WARPS_PER_BLOCK><<<grid, block, 0, stream>>>(w, d_x_q8, d_scores, M, n_blocks); break;
        case 2: gemv_w2_g128_wperm_dp4a_kernel<2, WARPS_PER_BLOCK><<<grid, block, 0, stream>>>(w, d_x_q8, d_scores, M, n_blocks); break;
        case 3: gemv_w2_g128_wperm_dp4a_kernel<3, WARPS_PER_BLOCK><<<grid, block, 0, stream>>>(w, d_x_q8, d_scores, M, n_blocks); break;
        case 4: gemv_w2_g128_wperm_dp4a_kernel<4, WARPS_PER_BLOCK><<<grid, block, 0, stream>>>(w, d_x_q8, d_scores, M, n_blocks); break;
        case 5: gemv_w2_g128_wperm_dp4a_kernel<5, WARPS_PER_BLOCK><<<grid, block, 0, stream>>>(w, d_x_q8, d_scores, M, n_blocks); break;
        case 6: gemv_w2_g128_wperm_dp4a_kernel<6, WARPS_PER_BLOCK><<<grid, block, 0, stream>>>(w, d_x_q8, d_scores, M, n_blocks); break;
        default: gemv_w2_g128_wperm_wmma_kernel<WARPS_PER_BLOCK><<<grid, block, 0, stream>>>(w, d_x_q8, d_scores, M, n_blocks, B); break;
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_topk128_rerank_bf16_top16_batch(
    const float* d_rough_scores,
    const uint16_t* d_lm_head_bf16,
    const float* d_h_norm,
    int32_t* d_top256_ids,
    float* d_top256_vals,
    int32_t* d_top128_ids,
    float* d_top128_exact,
    int32_t* d_out_top16_ids,
    float* d_out_top16_vals,
    int32_t V,
    int32_t H,
    int32_t D,
    float out_mult,
    float softcap,
    hipStream_t stream)
{
    topk256_stage1_kernel<<<dim3(32, D), 256, 0, stream>>>(d_rough_scores, d_top256_ids, d_top256_vals, V);
    ARKUNA_HIP_CHECK(hipGetLastError());
    topk128_merge_kernel<<<D, 256, 0, stream>>>(d_top256_ids, d_top256_vals, d_top128_ids);
    ARKUNA_HIP_CHECK(hipGetLastError());
    rerank_top128_bf16_softcap_kernel<<<dim3(128, D), 128, 0, stream>>>(
        d_lm_head_bf16, d_h_norm, d_top128_ids, d_top128_exact, H, out_mult, softcap);
    ARKUNA_HIP_CHECK(hipGetLastError());
    top128_to_top16_kernel<<<D, 128, 0, stream>>>(d_top128_ids, d_top128_exact, d_out_top16_ids, d_out_top16_vals);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

// ============================================================================
// Dual-R9700 TP=2 Sharded DFlash-2 P2P Kernels (Zero PCIe Atomics, Zero s_buf)
// ============================================================================
namespace {

__device__ __forceinline__ void df_store_f4_sys(float4* dst, float4 v) {
    uint2 lo2, hi2;
    std::memcpy(&lo2, &v.x, 8);
    std::memcpy(&hi2, &v.z, 8);
    uint64_t lo, hi;
    std::memcpy(&lo, &lo2, 8);
    std::memcpy(&hi, &hi2, 8);
    auto* p = reinterpret_cast<uint64_t*>(dst);
    __scoped_atomic_store_n(p + 0, lo, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    __scoped_atomic_store_n(p + 1, hi, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ float4 df_load_f4_sys(const float4* src) {
    const auto* p = reinterpret_cast<const uint64_t*>(src);
    const uint64_t lo = __scoped_atomic_load_n(p + 0, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    const uint64_t hi = __scoped_atomic_load_n(p + 1, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    float4 v;
    std::memcpy(&v.x, &lo, 8);
    std::memcpy(&v.z, &hi, 8);
    return v;
}

__device__ __forceinline__ void df_wait_flag_ge(const uint64_t* flag_ptr, uint64_t target_seq) {
    int spin = 0;
    while (__scoped_atomic_load_n(flag_ptr, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) < target_seq) {
        if (spin < 24) ++spin;
        else __builtin_amdgcn_s_sleep(1);
    }
}

__device__ __forceinline__ void df_sub4_store_q8_block(
    const float (&v)[8],
    BlockQ8* dst,
    int sub4)
{
    float amax = fabsf(v[0]);
#pragma unroll
    for (int k = 1; k < 8; ++k) amax = fmaxf(amax, fabsf(v[k]));
    amax = fmaxf(amax, __shfl_xor(amax, 1, WARP_SIZE));
    amax = fmaxf(amax, __shfl_xor(amax, 2, WARP_SIZE));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t q[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int qi = max(-127, min(127, __float2int_rn(v[k] * inv_d)));
        q[k] = static_cast<uint32_t>(static_cast<uint8_t>(qi));
    }
    auto* qs_u32 = reinterpret_cast<uint32_t*>(dst->qs + sub4 * 8);
    qs_u32[0] = q[0] | (q[1] << 8) | (q[2] << 16) | (q[3] << 24);
    qs_u32[1] = q[4] | (q[5] << 8) | (q[6] << 16) | (q[7] << 24);
    if (sub4 == 0) dst->d = d;
}

__global__ void dflash2_tp2_bump_seq_kernel(uint64_t* __restrict__ d_seq_base, uint64_t delta) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *d_seq_base += delta;
}

__global__ __launch_bounds__(256)
void dflash2_tp2_allreduce_add_rmsnorm_bf16_q8_kernel(
    float* __restrict__ residual_io,
    const float* __restrict__ in,
    const uint16_t* __restrict__ w_bf16,
    float* __restrict__ norm_out,
    BlockQ8* __restrict__ q8_out,
    float* __restrict__ peer_inbox0,
    float* __restrict__ peer_inbox1,
    uint64_t* __restrict__ peer_flags0,
    uint64_t* __restrict__ peer_flags1,
    const float* __restrict__ my_inbox0,
    const float* __restrict__ my_inbox1,
    const uint64_t* __restrict__ my_flags0,
    const uint64_t* __restrict__ my_flags1,
    const uint64_t* __restrict__ d_seq_base,
    uint64_t call_offset,
    int32_t H,
    float eps)
{
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int wid = tid >> 5;
    const uint64_t seq = (*d_seq_base) + call_offset;
    const bool slot1 = ((seq & 1ULL) != 0ULL);
    float* peer_row = (slot1 ? peer_inbox1 : peer_inbox0) + static_cast<int64_t>(b) * H;
    const float* my_row = (slot1 ? my_inbox1 : my_inbox0) + static_cast<int64_t>(b) * H;
    uint64_t* peer_flags = slot1 ? peer_flags1 : peer_flags0;
    const uint64_t* my_flags = slot1 ? my_flags1 : my_flags0;

    if (H == 6656) {
        constexpr int N_BLKS = 6656 / 32; // 208
        constexpr int ITERS = 4;
        const int sub4 = lane & 3;
        const int blk_base = wid * 8 + (lane >> 2);
        const float4* in_f4 = reinterpret_cast<const float4*>(in + static_cast<int64_t>(b) * 6656);
        float4* peer_f4 = reinterpret_cast<float4*>(peer_row);
        const float4* my_f4 = reinterpret_cast<const float4*>(my_row);
        float4* res_f4 = residual_io ? reinterpret_cast<float4*>(residual_io + static_cast<int64_t>(b) * 6656) : nullptr;
        float4* nout_f4 = norm_out ? reinterpret_cast<float4*>(norm_out + static_cast<int64_t>(b) * 6656) : nullptr;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_bf16);
        BlockQ8* q_row = q8_out + static_cast<int64_t>(b) * N_BLKS;

        float v[ITERS][8];
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            const int blk = it * 64 + blk_base;
            if (it < 3 || blk < N_BLKS) {
                const int f4_idx = (blk * 4 + sub4) * 2;
                const float4 a = in_f4[f4_idx + 0];
                const float4 c = in_f4[f4_idx + 1];
                df_store_f4_sys(&peer_f4[f4_idx + 0], a);
                df_store_f4_sys(&peer_f4[f4_idx + 1], c);
                v[it][0] = a.x; v[it][1] = a.y; v[it][2] = a.z; v[it][3] = a.w;
                v[it][4] = c.x; v[it][5] = c.y; v[it][6] = c.z; v[it][7] = c.w;
            }
        }
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        __syncthreads();
        if (tid == 0) {
            __scoped_atomic_store_n(&peer_flags[b], seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
            df_wait_flag_ge(&my_flags[b], seq);
        }
        __syncthreads();
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);

        float ss = 0.0f;
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            const int blk = it * 64 + blk_base;
            if (it < 3 || blk < N_BLKS) {
                const int f4_idx = (blk * 4 + sub4) * 2;
                const float4 p0 = df_load_f4_sys(&my_f4[f4_idx + 0]);
                const float4 p1 = df_load_f4_sys(&my_f4[f4_idx + 1]);
                v[it][0] += p0.x; v[it][1] += p0.y; v[it][2] += p0.z; v[it][3] += p0.w;
                v[it][4] += p1.x; v[it][5] += p1.y; v[it][6] += p1.z; v[it][7] += p1.w;
                if (res_f4 != nullptr) {
                    const float4 r0 = res_f4[f4_idx + 0];
                    const float4 r1 = res_f4[f4_idx + 1];
                    v[it][0] += r0.x; v[it][1] += r0.y; v[it][2] += r0.z; v[it][3] += r0.w;
                    v[it][4] += r1.x; v[it][5] += r1.y; v[it][6] += r1.z; v[it][7] += r1.w;
                    res_f4[f4_idx + 0] = make_float4(v[it][0], v[it][1], v[it][2], v[it][3]);
                    res_f4[f4_idx + 1] = make_float4(v[it][4], v[it][5], v[it][6], v[it][7]);
                }
#pragma unroll
                for (int k = 0; k < 8; ++k) ss += v[it][k] * v[it][k];
            }
        }
        const float inv = rsqrtf(detail::block_reduce_sum<256>(ss) * (1.0f / 6656.0f) + eps);
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            const int blk = it * 64 + blk_base;
            if (it < 3 || blk < N_BLKS) {
                const uint4 wu = w_u4[blk * 4 + sub4];
                float nv[8] = {
                    v[it][0] * inv * bf16_bits_to_f32(static_cast<uint16_t>(wu.x & 0xFFFFu)),
                    v[it][1] * inv * bf16_bits_to_f32(static_cast<uint16_t>(wu.x >> 16)),
                    v[it][2] * inv * bf16_bits_to_f32(static_cast<uint16_t>(wu.y & 0xFFFFu)),
                    v[it][3] * inv * bf16_bits_to_f32(static_cast<uint16_t>(wu.y >> 16)),
                    v[it][4] * inv * bf16_bits_to_f32(static_cast<uint16_t>(wu.z & 0xFFFFu)),
                    v[it][5] * inv * bf16_bits_to_f32(static_cast<uint16_t>(wu.z >> 16)),
                    v[it][6] * inv * bf16_bits_to_f32(static_cast<uint16_t>(wu.w & 0xFFFFu)),
                    v[it][7] * inv * bf16_bits_to_f32(static_cast<uint16_t>(wu.w >> 16)),
                };
                if (nout_f4 != nullptr) {
                    const int f4_idx = (blk * 4 + sub4) * 2;
                    nout_f4[f4_idx + 0] = make_float4(nv[0], nv[1], nv[2], nv[3]);
                    nout_f4[f4_idx + 1] = make_float4(nv[4], nv[5], nv[6], nv[7]);
                }
                df_sub4_store_q8_block(nv, q_row + blk, sub4);
            }
        }
    }
}

__global__ __launch_bounds__(256)
void dflash2_tp2_rank0_bcast_anchor_kernel(
    const uint16_t* __restrict__ emb_bf16,
    const int32_t* __restrict__ draft_params,
    float* __restrict__ h_out,
    float* __restrict__ peer_inbox0,
    float* __restrict__ peer_inbox1,
    uint64_t* __restrict__ peer_flags0,
    uint64_t* __restrict__ peer_flags1,
    int32_t* __restrict__ peer_params0,
    int32_t* __restrict__ peer_params1,
    const uint64_t* __restrict__ d_seq_base,
    uint64_t call_offset,
    int32_t H)
{
    const int tid = threadIdx.x;
    const uint64_t seq = (*d_seq_base) + call_offset;
    const bool slot1 = ((seq & 1ULL) != 0ULL);
    float4* peer_f4 = reinterpret_cast<float4*>(slot1 ? peer_inbox1 : peer_inbox0);
    float4* h_f4 = reinterpret_cast<float4*>(h_out);
    uint64_t* peer_flags = slot1 ? peer_flags1 : peer_flags0;
    int32_t* peer_params = slot1 ? peer_params1 : peer_params0;
    const int32_t cur_tok = draft_params[0];
    const uint2* src_u2 = reinterpret_cast<const uint2*>(emb_bf16 + static_cast<int64_t>(cur_tok) * H);
    const int n4 = H >> 2;
    for (int i = tid; i < n4; i += 256) {
        const uint2 wu = src_u2[i];
        const float4 f = make_float4(
            bf16_bits_to_f32(static_cast<uint16_t>(wu.x & 0xFFFFu)),
            bf16_bits_to_f32(static_cast<uint16_t>(wu.x >> 16)),
            bf16_bits_to_f32(static_cast<uint16_t>(wu.y & 0xFFFFu)),
            bf16_bits_to_f32(static_cast<uint16_t>(wu.y >> 16)));
        h_f4[i] = f;
        df_store_f4_sys(&peer_f4[i], f);
    }
    if (tid == 0) {
        __scoped_atomic_store_n(&peer_params[0], cur_tok, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        __scoped_atomic_store_n(&peer_params[1], draft_params[1], __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    __syncthreads();
    if (tid == 0) {
        __scoped_atomic_store_n(&peer_flags[0], seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
}

__global__ __launch_bounds__(256)
void dflash2_tp2_rank1_recv_anchor_kernel(
    int32_t* __restrict__ draft_params_out,
    float* __restrict__ h_out,
    const float* __restrict__ my_inbox0,
    const float* __restrict__ my_inbox1,
    const uint64_t* __restrict__ my_flags0,
    const uint64_t* __restrict__ my_flags1,
    const int32_t* __restrict__ my_params0,
    const int32_t* __restrict__ my_params1,
    const uint64_t* __restrict__ d_seq_base,
    uint64_t call_offset,
    int32_t H)
{
    const int tid = threadIdx.x;
    const uint64_t seq = (*d_seq_base) + call_offset;
    const bool slot1 = ((seq & 1ULL) != 0ULL);
    const float4* in_f4 = reinterpret_cast<const float4*>(slot1 ? my_inbox1 : my_inbox0);
    const uint64_t* my_flags = slot1 ? my_flags1 : my_flags0;
    const int32_t* my_params = slot1 ? my_params1 : my_params0;
    if (tid == 0) {
        df_wait_flag_ge(&my_flags[0], seq);
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
    if (tid == 0) {
        draft_params_out[0] = __scoped_atomic_load_n(&my_params[0], __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        draft_params_out[1] = __scoped_atomic_load_n(&my_params[1], __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    }
    float4* h_f4 = reinterpret_cast<float4*>(h_out);
    const int n4 = H >> 2;
    for (int i = tid; i < n4; i += 256) {
        h_f4[i] = df_load_f4_sys(&in_f4[i]);
    }
}

// Extract Top-64 IDs from 256 candidates (parallel exact rank) and optionally send over PCIe
__global__ __launch_bounds__(256)
void topk64_send_r1_kernel(
    const int32_t* __restrict__ in_ids,
    const float* __restrict__ in_vals,
    int32_t* __restrict__ rank0_inbox0,
    int32_t* __restrict__ rank0_inbox1,
    uint64_t* __restrict__ rank0_flags0,
    uint64_t* __restrict__ rank0_flags1,
    const uint64_t* __restrict__ d_seq_base,
    uint64_t call_offset,
    int32_t vocab_offset)
{
    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    const int b = blockIdx.x;
    const int t = threadIdx.x;
    const float my_v = in_vals[b * 256 + t];
    const int32_t my_i = in_ids[b * 256 + t] + vocab_offset;
    s_v[t] = my_v;
    s_i[t] = my_i;
    __syncthreads();

    int rank = 0;
    for (int j = 0; j < 256; ++j) {
        const float ov = s_v[j];
        if (ov > my_v || (ov == my_v && j < t)) ++rank;
    }
    const uint64_t seq = (*d_seq_base) + call_offset;
    const bool slot1 = ((seq & 1ULL) != 0ULL);
    int32_t* dst = (slot1 ? rank0_inbox1 : rank0_inbox0) + b * 64;
    uint64_t* flags = slot1 ? rank0_flags1 : rank0_flags0;
    if (rank < 64) {
        __scoped_atomic_store_n(&dst[rank], my_i, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    __syncthreads();
    if (t == 0) {
        __scoped_atomic_store_n(&flags[b], seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
}

__global__ __launch_bounds__(256)
void topk64_merge_wait_r0_kernel(
    const int32_t* __restrict__ in_ids,
    const float* __restrict__ in_vals,
    const int32_t* __restrict__ rank0_inbox0,
    const int32_t* __restrict__ rank0_inbox1,
    const uint64_t* __restrict__ rank0_flags0,
    const uint64_t* __restrict__ rank0_flags1,
    const uint64_t* __restrict__ d_seq_base,
    uint64_t call_offset,
    int32_t* __restrict__ out_top128_ids)
{
    __shared__ float s_v[256];
    const int b = blockIdx.x;
    const int t = threadIdx.x;
    const float my_v = in_vals[b * 256 + t];
    const int32_t my_i = in_ids[b * 256 + t];
    s_v[t] = my_v;
    __syncthreads();

    int rank = 0;
    for (int j = 0; j < 256; ++j) {
        const float ov = s_v[j];
        if (ov > my_v || (ov == my_v && j < t)) ++rank;
    }
    if (rank < 64) {
        out_top128_ids[b * 128 + rank] = my_i;
    }
    const uint64_t seq = (*d_seq_base) + call_offset;
    const bool slot1 = ((seq & 1ULL) != 0ULL);
    const int32_t* src = (slot1 ? rank0_inbox1 : rank0_inbox0) + b * 64;
    const uint64_t* flags = slot1 ? rank0_flags1 : rank0_flags0;
    if (t == 0) {
        df_wait_flag_ge(&flags[b], seq);
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
    if (t < 64) {
        out_top128_ids[b * 128 + 64 + t] = __scoped_atomic_load_n(&src[t], __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    }
}

} // namespace

void launch_dflash2_tp2_bump_seq(uint64_t* d_seq_base, uint64_t delta, hipStream_t stream) {
    dflash2_tp2_bump_seq_kernel<<<1, 1, 0, stream>>>(d_seq_base, delta);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_dflash2_tp2_allreduce_add_rmsnorm_bf16_q8_batch(
    float* d_residual_io,
    const float* d_in,
    const uint16_t* d_w_bf16,
    float* d_norm_out,
    BlockQ8* d_q8_out,
    const DFlash2Tp2P2PDesc& p2p,
    uint64_t call_offset,
    int32_t H,
    int32_t B,
    float eps,
    hipStream_t stream)
{
    dflash2_tp2_allreduce_add_rmsnorm_bf16_q8_kernel<<<B, 256, 0, stream>>>(
        d_residual_io, d_in, d_w_bf16, d_norm_out, d_q8_out,
        p2p.peer_inbox[0], p2p.peer_inbox[1], p2p.peer_flags[0], p2p.peer_flags[1],
        p2p.my_inbox[0], p2p.my_inbox[1], p2p.my_flags[0], p2p.my_flags[1],
        p2p.d_seq_base, call_offset, H, eps);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_dflash2_tp2_rank0_bcast_anchor(
    const uint16_t* d_emb_bf16,
    const int32_t* d_draft_params,
    float* d_h_out,
    const DFlash2Tp2P2PDesc& p2p,
    uint64_t call_offset,
    int32_t H,
    hipStream_t stream)
{
    dflash2_tp2_rank0_bcast_anchor_kernel<<<1, 256, 0, stream>>>(
        d_emb_bf16, d_draft_params, d_h_out,
        p2p.peer_inbox[0], p2p.peer_inbox[1], p2p.peer_flags[0], p2p.peer_flags[1],
        p2p.peer_params[0], p2p.peer_params[1], p2p.d_seq_base, call_offset, H);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_dflash2_tp2_rank1_recv_anchor(
    int32_t* d_draft_params_out,
    float* d_h_out,
    const DFlash2Tp2P2PDesc& p2p,
    uint64_t call_offset,
    int32_t H,
    hipStream_t stream)
{
    dflash2_tp2_rank1_recv_anchor_kernel<<<1, 256, 0, stream>>>(
        d_draft_params_out, d_h_out,
        p2p.my_inbox[0], p2p.my_inbox[1], p2p.my_flags[0], p2p.my_flags[1],
        p2p.my_params[0], p2p.my_params[1], p2p.d_seq_base, call_offset, H);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_dflash2_tp2_rank1_send_top64_ids(
    const float* d_rough_scores_half,
    int32_t* d_top256_ids,
    float* d_top256_vals,
    const DFlash2Tp2P2PDesc& p2p,
    uint64_t call_offset,
    int32_t V_half,
    int32_t D,
    hipStream_t stream)
{
    topk256_stage1_kernel<<<dim3(32, D), 256, 0, stream>>>(d_rough_scores_half, d_top256_ids, d_top256_vals, V_half);
    ARKUNA_HIP_CHECK(hipGetLastError());
    topk64_send_r1_kernel<<<D, 256, 0, stream>>>(
        d_top256_ids, d_top256_vals,
        p2p.rank0_cand_inbox[0], p2p.rank0_cand_inbox[1],
        p2p.rank0_cand_flags[0], p2p.rank0_cand_flags[1],
        p2p.d_seq_base, call_offset, V_half);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_dflash2_tp2_rank0_merge_rerank_top16(
    const float* d_rough_scores_half,
    int32_t* d_top256_ids,
    float* d_top256_vals,
    const DFlash2Tp2P2PDesc& p2p,
    uint64_t call_offset,
    const uint16_t* d_lm_head_bf16,
    const float* d_h_norm,
    int32_t* d_top128_ids,
    float* d_top128_exact,
    int32_t* d_out_top16_ids,
    float* d_out_top16_vals,
    int32_t V_half,
    int32_t H,
    int32_t D,
    float out_mult,
    float softcap,
    hipStream_t stream)
{
    topk256_stage1_kernel<<<dim3(32, D), 256, 0, stream>>>(d_rough_scores_half, d_top256_ids, d_top256_vals, V_half);
    ARKUNA_HIP_CHECK(hipGetLastError());
    topk64_merge_wait_r0_kernel<<<D, 256, 0, stream>>>(
        d_top256_ids, d_top256_vals,
        p2p.rank0_cand_inbox[0], p2p.rank0_cand_inbox[1],
        p2p.rank0_cand_flags[0], p2p.rank0_cand_flags[1],
        p2p.d_seq_base, call_offset, d_top128_ids);
    ARKUNA_HIP_CHECK(hipGetLastError());
    rerank_top128_bf16_softcap_kernel<<<dim3(128, D), 128, 0, stream>>>(
        d_lm_head_bf16, d_h_norm, d_top128_ids, d_top128_exact, H, out_mult, softcap);
    ARKUNA_HIP_CHECK(hipGetLastError());
    top128_to_top16_kernel<<<D, 128, 0, stream>>>(d_top128_ids, d_top128_exact, d_out_top16_ids, d_out_top16_vals);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

} // namespace kernels
} // namespace arkuna
