#include "arkuna/kernels/muse_glimmer.hpp"
#include "arkuna/kernels/device.cuh"

#include <cmath>
#include <cstring>
#include <hip/hip_bf16.h>

namespace arkuna {
namespace kernels {

using detail::WARP_SIZE;

namespace {

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        v += __shfl_xor(v, offset, WARP_SIZE);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max_f32(float v) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor(v, offset, WARP_SIZE));
    }
    return v;
}

template <int BLOCK_SIZE>
__device__ __forceinline__ float block_reduce_sum_f32(float v) {
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
    __shared__ float smem[NUM_WARPS];
    const int tid = threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int wid = tid / WARP_SIZE;

    v = warp_reduce_sum_f32(v);
    __syncthreads();
    if (lane == 0) smem[wid] = v;
    __syncthreads();

    float total = (tid < NUM_WARPS) ? smem[tid] : 0.0f;
    if (wid == 0) {
        total = warp_reduce_sum_f32(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}

// Helper: quantize 32 floats held by a single wave (1 float per lane) into 1 BlockQ8 (Q8 or FP8 E4M3FN)
template <bool USE_FP8 = false>
__device__ __forceinline__ void wave_store_act_block(float val, BlockQ8* dst, int lane) {
    if constexpr (USE_FP8) {
        detail::quantize_warp_fp8(val, 0, lane, dst);
    } else {
        const float amax = warp_reduce_max_f32(fabsf(val));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(val * inv_d);
        q = max(-127, min(127, q));
        dst->qs[lane] = static_cast<int8_t>(q);
        if (lane == 0) dst->d = d;
    }
}

// ============================================================================
// 0. Device-side speculative verify setup (zero host roundtrip)
// ============================================================================
__global__ void muse_prepare_spec_verify_dev_kernel(
    int32_t* __restrict__ d_tokens,
    int32_t* __restrict__ d_pos0,
    const int32_t* __restrict__ d_draft_params,
    const int32_t* __restrict__ d_draft_toks,
    int32_t D)
{
    const int tid = threadIdx.x;
    if (tid == 0) {
        d_tokens[0] = d_draft_params[0];
        d_pos0[0] = d_draft_params[1];
    }
    if (tid < D) {
        d_tokens[1 + tid] = d_draft_toks[tid];
    }
}

// ============================================================================
// 1. Fused BF16 Embedding Lookup + Weightless RMSNorm
// ============================================================================
template <int BLOCK_SIZE>
__global__ void muse_embed_bf16_norm_batch_dev_kernel(
    const uint16_t* __restrict__ table_bf16,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ out,
    int32_t dim,
    float eps)
{
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int32_t tok = token_ids[b];
    const uint16_t* row = table_bf16 + static_cast<int64_t>(tok) * dim;
    float* dst = out + static_cast<int64_t>(b) * dim;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += BLOCK_SIZE) {
        float v = bf16_bits_to_f32(row[i]);
        dst[i] = v;
        ss += v * v;
    }
    const float inv_rms = rsqrtf(block_reduce_sum_f32<BLOCK_SIZE>(ss) / static_cast<float>(dim) + eps);
    for (int i = tid; i < dim; i += BLOCK_SIZE) {
        dst[i] *= inv_rms;
    }
}

__global__ void muse_embed_bf16_raw_dev_kernel(
    const uint16_t* __restrict__ table_bf16,
    const int32_t* __restrict__ token_id,
    float* __restrict__ out,
    int32_t dim)
{
    const int32_t tok = token_id[0];
    const uint16_t* row = table_bf16 + static_cast<int64_t>(tok) * dim;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < dim; i += gridDim.x * blockDim.x) {
        out[i] = bf16_bits_to_f32(row[i]);
    }
}

// ============================================================================
// 1b. Fused BF16 Embedding + Weightless RMSNorm + Layer-0 Centered RMSNorm + Q8/FP8
// ============================================================================
template <int BLOCK_SIZE, bool USE_FP8 = false>
__global__ void muse_embed_bf16_norm_centered_rmsnorm_q8_batch_dev_kernel(
    const uint16_t* __restrict__ table_bf16,
    const int32_t* __restrict__ token_ids,
    const float* __restrict__ pre_weight,
    float* __restrict__ x_out,
    BlockQ8* __restrict__ q8_out,
    int32_t dim,
    float eps)
{
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int wid = tid / WARP_SIZE;
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

    const int32_t tok = token_ids[b];
    const uint16_t* row = table_bf16 + static_cast<int64_t>(tok) * dim;
    float* dst = x_out + static_cast<int64_t>(b) * dim;
    const int n_blocks = dim / 32;
    BlockQ8* q_row = q8_out + static_cast<int64_t>(b) * n_blocks;

    if constexpr (BLOCK_SIZE == 256) {
        if (dim == 6656) {
            constexpr int N_ELEMS = 6656 / 256; // 26
            __shared__ float s_x[6656];
            float v_buf[N_ELEMS];
            float ss0 = 0.0f;
#pragma unroll
            for (int k = 0; k < N_ELEMS; ++k) {
                const int i = tid + k * 256;
                const float v = bf16_bits_to_f32(row[i]);
                v_buf[k] = v;
                ss0 += v * v;
            }
            const float inv_rms0 = rsqrtf(block_reduce_sum_f32<BLOCK_SIZE>(ss0) * (1.0f / 6656.0f) + eps);
            float ss1 = 0.0f;
#pragma unroll
            for (int k = 0; k < N_ELEMS; ++k) {
                const int i = tid + k * 256;
                const float n = v_buf[k] * inv_rms0;
                dst[i] = n;
                s_x[i] = n;
                ss1 += n * n;
            }
            const float inv_rms1 = rsqrtf(block_reduce_sum_f32<BLOCK_SIZE>(ss1) * (1.0f / 6656.0f) + eps);
            for (int blk = wid; blk < (6656 / 32); blk += NUM_WARPS) {
                const int idx = blk * 32 + lane;
                const float val = s_x[idx] * inv_rms1 * (1.0f + pre_weight[idx]);
                wave_store_act_block<USE_FP8>(val, q_row + blk, lane);
            }
            return;
        }
    }

    float ss0 = 0.0f;
    for (int i = tid; i < dim; i += BLOCK_SIZE) {
        const float v = bf16_bits_to_f32(row[i]);
        dst[i] = v;
        ss0 += v * v;
    }
    const float inv_rms0 = rsqrtf(block_reduce_sum_f32<BLOCK_SIZE>(ss0) / static_cast<float>(dim) + eps);
    float ss1 = 0.0f;
    for (int i = tid; i < dim; i += BLOCK_SIZE) {
        const float n = dst[i] * inv_rms0;
        dst[i] = n;
        ss1 += n * n;
    }
    const float inv_rms1 = rsqrtf(block_reduce_sum_f32<BLOCK_SIZE>(ss1) / static_cast<float>(dim) + eps);
    for (int blk = wid; blk < n_blocks; blk += NUM_WARPS) {
        const int idx = blk * 32 + lane;
        const float val = dst[idx] * inv_rms1 * (1.0f + pre_weight[idx]);
        wave_store_act_block<USE_FP8>(val, q_row + blk, lane);
    }
}

// ============================================================================
// 1c. Fused Standard RMSNorm (no +1 offset) + BlockQ8 Quantization
// ============================================================================
template <int BLOCK_SIZE>
__global__ void muse_rmsnorm_q8_batch_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    BlockQ8* __restrict__ q8_out,
    int32_t dim,
    float eps)
{
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int wid = tid / WARP_SIZE;
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

    const float* x_row = x + static_cast<int64_t>(b) * dim;
    const int n_blocks = dim / 32;
    BlockQ8* q_row = q8_out + static_cast<int64_t>(b) * n_blocks;

    if constexpr (BLOCK_SIZE == 256) {
        if (dim == 6656) {
            constexpr int N_ELEMS = 6656 / 256;
            __shared__ float s_x[6656];
            float ss = 0.0f;
#pragma unroll
            for (int k = 0; k < N_ELEMS; ++k) {
                const int i = tid + k * 256;
                const float v = x_row[i];
                s_x[i] = v;
                ss += v * v;
            }
            const float inv_rms = rsqrtf(block_reduce_sum_f32<BLOCK_SIZE>(ss) * (1.0f / 6656.0f) + eps);
            for (int blk = wid; blk < (6656 / 32); blk += NUM_WARPS) {
                const int idx = blk * 32 + lane;
                const float val = s_x[idx] * inv_rms * weight[idx];
                wave_store_act_block<false>(val, q_row + blk, lane);
            }
            return;
        }
    }

    float ss = 0.0f;
    for (int i = tid; i < dim; i += BLOCK_SIZE) {
        const float v = x_row[i];
        ss += v * v;
    }
    const float inv_rms = rsqrtf(block_reduce_sum_f32<BLOCK_SIZE>(ss) / static_cast<float>(dim) + eps);
    for (int blk = wid; blk < n_blocks; blk += NUM_WARPS) {
        const int idx = blk * 32 + lane;
        const float val = x_row[idx] * inv_rms * weight[idx];
        wave_store_act_block<false>(val, q_row + blk, lane);
    }
}

// ============================================================================
// 2. Fused Centered RMSNorm (1 + w) + BlockQ8 Quantization
// ============================================================================
template <int BLOCK_SIZE, bool USE_FP8 = false>
__global__ void muse_centered_rmsnorm_q8_batch_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    BlockQ8* __restrict__ q8_out,
    int32_t dim,
    float eps,
    bool rotate_fwht128 = false)
{
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int wid = tid / WARP_SIZE;
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

    const float* x_row = x + static_cast<int64_t>(b) * dim;
    const int n_blocks = dim / 32;
    BlockQ8* q_row = q8_out + static_cast<int64_t>(b) * n_blocks;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += BLOCK_SIZE) {
        float v = x_row[i];
        ss += v * v;
    }
    const float inv_rms = rsqrtf(block_reduce_sum_f32<BLOCK_SIZE>(ss) / static_cast<float>(dim) + eps);

    if (rotate_fwht128 && (dim & 127) == 0) {
        const int n_g128 = dim >> 7;
        for (int g = wid; g < n_g128; g += NUM_WARPS) {
            float v4[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int idx = (g * 4 + r) * 32 + lane;
                v4[r] = x_row[idx] * inv_rms * (1.0f + weight[idx]);
            }
            detail::wave32_fwht_inplace<128>(v4, lane);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                wave_store_act_block<USE_FP8>(v4[r], q_row + g * 4 + r, lane);
            }
        }
        return;
    }

    for (int blk = wid; blk < n_blocks; blk += NUM_WARPS) {
        const int idx = blk * 32 + lane;
        const float val = x_row[idx] * inv_rms * (1.0f + weight[idx]);
        wave_store_act_block<USE_FP8>(val, q_row + blk, lane);
    }
}

// ============================================================================
// 3. Fused Post-Centered-RMSNorm + Residual Add
// ============================================================================
template <int BLOCK_SIZE, bool HAS_TAP = false>
__global__ void muse_post_norm_residual_add_batch_kernel(
    float* __restrict__ residual_io,
    const float* __restrict__ in,
    const float* __restrict__ post_weight,
    int32_t dim,
    float post_eps,
    float* __restrict__ tap_out)
{
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    float* res_row = residual_io + static_cast<int64_t>(b) * dim;
    const float* in_row = in + static_cast<int64_t>(b) * dim;
    float* tap_row = HAS_TAP ? (tap_out + static_cast<int64_t>(b) * dim) : nullptr;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += BLOCK_SIZE) {
        float v = in_row[i];
        ss += v * v;
    }
    const float inv_rms = rsqrtf(block_reduce_sum_f32<BLOCK_SIZE>(ss) / static_cast<float>(dim) + post_eps);

    for (int i = tid; i < dim; i += BLOCK_SIZE) {
        const float r = res_row[i] + in_row[i] * inv_rms * (1.0f + post_weight[i]);
        res_row[i] = r;
        if constexpr (HAS_TAP) tap_row[i] = r;
    }
}

// ============================================================================
// 4. Fused Post-Centered-RMSNorm + Residual Add + Next Pre-Centered-RMSNorm + Q8
// ============================================================================
template <int BLOCK_SIZE, bool USE_FP8 = false, bool HAS_TAP = false>
__global__ void muse_post_norm_add_pre_norm_q8_batch_kernel(
    float* __restrict__ residual_io,
    const float* __restrict__ in,
    const float* __restrict__ post_weight,
    const float* __restrict__ pre_weight,
    BlockQ8* __restrict__ q8_out,
    int32_t dim,
    float post_eps,
    float pre_eps,
    float* __restrict__ tap_out,
    bool rotate_fwht128 = false)
{
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int wid = tid / WARP_SIZE;
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

    float* res_row = residual_io + static_cast<int64_t>(b) * dim;
    const float* in_row = in + static_cast<int64_t>(b) * dim;
    float* tap_row = HAS_TAP ? (tap_out + static_cast<int64_t>(b) * dim) : nullptr;
    const int n_blocks = dim / 32;
    BlockQ8* q_row = q8_out + static_cast<int64_t>(b) * n_blocks;

    // Fast single-read path for Muse-Glimmer H=6656 (in_v cached in 26 VGPRs, updated res cached in 26 KiB LDS)
    if constexpr (BLOCK_SIZE == 256) {
        if (dim == 6656) {
            constexpr int N_ELEMS = 6656 / 256; // 26
            __shared__ float s_res[6656];
            float in_v[N_ELEMS];

            float ss_post = 0.0f;
#pragma unroll
            for (int k = 0; k < N_ELEMS; ++k) {
                const int i = tid + k * 256;
                const float v = in_row[i];
                in_v[k] = v;
                ss_post += v * v;
            }
            const float inv_rms_post = rsqrtf(block_reduce_sum_f32<BLOCK_SIZE>(ss_post) * (1.0f / 6656.0f) + post_eps);

            float ss_pre = 0.0f;
#pragma unroll
            for (int k = 0; k < N_ELEMS; ++k) {
                const int i = tid + k * 256;
                const float r = res_row[i] + in_v[k] * inv_rms_post * (1.0f + post_weight[i]);
                res_row[i] = r;
                if constexpr (HAS_TAP) tap_row[i] = r;
                s_res[i] = r;
                ss_pre += r * r;
            }
            const float inv_rms_pre = rsqrtf(block_reduce_sum_f32<BLOCK_SIZE>(ss_pre) * (1.0f / 6656.0f) + pre_eps);

            if (rotate_fwht128) {
                for (int g = wid; g < (6656 / 128); g += NUM_WARPS) {
                    float v4[4];
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int idx = (g * 4 + r) * 32 + lane;
                        v4[r] = s_res[idx] * inv_rms_pre * (1.0f + pre_weight[idx]);
                    }
                    detail::wave32_fwht_inplace<128>(v4, lane);
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        wave_store_act_block<USE_FP8>(v4[r], q_row + g * 4 + r, lane);
                    }
                }
                return;
            }

            for (int blk = wid; blk < (6656 / 32); blk += NUM_WARPS) {
                const int idx = blk * 32 + lane;
                const float val = s_res[idx] * inv_rms_pre * (1.0f + pre_weight[idx]);
                wave_store_act_block<USE_FP8>(val, q_row + blk, lane);
            }
            return;
        }
    }

    // Pass 1: rms of `in`
    float ss_post = 0.0f;
    for (int i = tid; i < dim; i += BLOCK_SIZE) {
        float v = in_row[i];
        ss_post += v * v;
    }
    const float inv_rms_post = rsqrtf(block_reduce_sum_f32<BLOCK_SIZE>(ss_post) / static_cast<float>(dim) + post_eps);

    // Pass 2: update residual_io and accumulate rms of updated residual_io
    float ss_pre = 0.0f;
    for (int i = tid; i < dim; i += BLOCK_SIZE) {
        float r = res_row[i] + in_row[i] * inv_rms_post * (1.0f + post_weight[i]);
        res_row[i] = r;
        if constexpr (HAS_TAP) tap_row[i] = r;
        ss_pre += r * r;
    }
    const float inv_rms_pre = rsqrtf(block_reduce_sum_f32<BLOCK_SIZE>(ss_pre) / static_cast<float>(dim) + pre_eps);

    // Pass 3: centered pre-norm + Q8/FP8 quantize
    if (rotate_fwht128 && (dim & 127) == 0) {
        const int n_g128 = dim >> 7;
        for (int g = wid; g < n_g128; g += NUM_WARPS) {
            float v4[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int idx = (g * 4 + r) * 32 + lane;
                v4[r] = res_row[idx] * inv_rms_pre * (1.0f + pre_weight[idx]);
            }
            detail::wave32_fwht_inplace<128>(v4, lane);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                wave_store_act_block<USE_FP8>(v4[r], q_row + g * 4 + r, lane);
            }
        }
        return;
    }
    for (int blk = wid; blk < n_blocks; blk += NUM_WARPS) {
        const int idx = blk * 32 + lane;
        const float val = res_row[idx] * inv_rms_pre * (1.0f + pre_weight[idx]);
        wave_store_act_block<USE_FP8>(val, q_row + blk, lane);
    }
}

// ============================================================================
// 5. Fused Weightless QK-Norm + Optional NeoX RoPE + FP16 KV Cache Store
// Grid: (n_q_heads + n_kv_heads, B), Block: 32 (1 wave per head, 4 elems/lane for head_dim=128)
// ============================================================================
__global__ void muse_qk_norm_rope_kv_store_batch_dev_kernel(
    float* __restrict__ q_io,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos0,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t cache_capacity,
    int32_t is_swa,
    int32_t apply_rope,
    float rope_theta,
    float qk_scale_factor,
    float eps)
{
    const int head_idx = blockIdx.x;
    const int b = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    const int32_t pos = d_pos0[0] + b;
    const int half_dim = head_dim >> 1; // 64

    if (head_idx < n_q_heads) {
        // Process Q head: weightless RMSNorm * qk_scale_factor + optional NeoX RoPE
        float* q_ptr = q_io + (static_cast<int64_t>(b) * n_q_heads + head_idx) * head_dim;
        float vals[4];
        float ss = 0.0f;
        // Pair (lane, lane + half_dim) and (lane + 32, lane + 32 + half_dim) for head_dim = 128
        vals[0] = q_ptr[lane];
        vals[1] = q_ptr[lane + 32];
        vals[2] = q_ptr[lane + half_dim];
        vals[3] = q_ptr[lane + 32 + half_dim];
        ss = vals[0] * vals[0] + vals[1] * vals[1] + vals[2] * vals[2] + vals[3] * vals[3];
        const float inv_rms = rsqrtf(warp_reduce_sum_f32(ss) / static_cast<float>(head_dim) + eps) * qk_scale_factor;
        vals[0] *= inv_rms;
        vals[1] *= inv_rms;
        vals[2] *= inv_rms;
        vals[3] *= inv_rms;

        if (apply_rope) {
            const float fpos = static_cast<float>(pos);
            const float inv_dim = 1.0f / static_cast<float>(head_dim);
            // Pair 0: k_idx = lane
            {
                const float angle = fpos * powf(rope_theta, -2.0f * static_cast<float>(lane) * inv_dim);
                float s, c;
                sincosf(angle, &s, &c);
                const float x0 = vals[0], x1 = vals[2];
                vals[0] = x0 * c - x1 * s;
                vals[2] = x1 * c + x0 * s;
            }
            // Pair 1: k_idx = lane + 32
            {
                const float angle = fpos * powf(rope_theta, -2.0f * static_cast<float>(lane + 32) * inv_dim);
                float s, c;
                sincosf(angle, &s, &c);
                const float x0 = vals[1], x1 = vals[3];
                vals[1] = x0 * c - x1 * s;
                vals[3] = x1 * c + x0 * s;
            }
        }

        q_ptr[lane] = vals[0];
        q_ptr[lane + 32] = vals[1];
        q_ptr[lane + half_dim] = vals[2];
        q_ptr[lane + 32 + half_dim] = vals[3];
    } else {
        // Process KV head: weightless RMSNorm on K + optional NeoX RoPE + store K, V to FP16 cache
        const int kv_h = head_idx - n_q_heads;
        if (kv_h >= n_kv_heads) return;

        const float* k_ptr = k_in + (static_cast<int64_t>(b) * n_kv_heads + kv_h) * head_dim;
        const float* v_ptr = v_in + (static_cast<int64_t>(b) * n_kv_heads + kv_h) * head_dim;

        float vals[4];
        vals[0] = k_ptr[lane];
        vals[1] = k_ptr[lane + 32];
        vals[2] = k_ptr[lane + half_dim];
        vals[3] = k_ptr[lane + 32 + half_dim];
        const float ss = vals[0] * vals[0] + vals[1] * vals[1] + vals[2] * vals[2] + vals[3] * vals[3];
        const float inv_rms = rsqrtf(warp_reduce_sum_f32(ss) / static_cast<float>(head_dim) + eps);
        vals[0] *= inv_rms;
        vals[1] *= inv_rms;
        vals[2] *= inv_rms;
        vals[3] *= inv_rms;

        if (apply_rope) {
            const float fpos = static_cast<float>(pos);
            const float inv_dim = 1.0f / static_cast<float>(head_dim);
            {
                const float angle = fpos * powf(rope_theta, -2.0f * static_cast<float>(lane) * inv_dim);
                float s, c;
                sincosf(angle, &s, &c);
                const float x0 = vals[0], x1 = vals[2];
                vals[0] = x0 * c - x1 * s;
                vals[2] = x1 * c + x0 * s;
            }
            {
                const float angle = fpos * powf(rope_theta, -2.0f * static_cast<float>(lane + 32) * inv_dim);
                float s, c;
                sincosf(angle, &s, &c);
                const float x0 = vals[1], x1 = vals[3];
                vals[1] = x0 * c - x1 * s;
                vals[3] = x1 * c + x0 * s;
            }
        }

        const int32_t slot = is_swa ? (pos % cache_capacity) : pos;
        const int64_t cache_off = (static_cast<int64_t>(slot) * n_kv_heads + kv_h) * head_dim;
        __half* kc = k_cache + cache_off;
        __half* vc = v_cache + cache_off;

        kc[lane] = __float2half(vals[0]);
        kc[lane + 32] = __float2half(vals[1]);
        kc[lane + half_dim] = __float2half(vals[2]);
        kc[lane + 32 + half_dim] = __float2half(vals[3]);

        vc[lane] = __float2half(v_ptr[lane]);
        vc[lane + 32] = __float2half(v_ptr[lane + 32]);
        vc[lane + half_dim] = __float2half(v_ptr[lane + half_dim]);
        vc[lane + 32 + half_dim] = __float2half(v_ptr[lane + 32 + half_dim]);
    }
}

// ============================================================================
// 6. Fused GQA (Full / SWA Ring Buffer, FP16 KV) + Sigmoid Gate + BlockQ8
// Grid: (n_q_heads, B), Block: 32 (1 wave per Q head, 4 contiguous Q8 blocks per head)
// ============================================================================
template <bool USE_FP8 = false>
__global__ void muse_gqa_gated_q8_batch_dev_kernel(
    const float* __restrict__ q_in,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ gate_in,
    BlockQ8* __restrict__ q8_out,
    const int32_t* __restrict__ d_pos0,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t cache_capacity,
    int32_t swa_window,
    int32_t is_swa,
    float attn_scale)
{
    const int q_h = blockIdx.x;
    const int b = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    const int group_size = n_q_heads / n_kv_heads;
    const int kv_h = q_h / group_size;

    const int32_t pos = d_pos0[0] + b;
    const int32_t t_start = is_swa ? max(0, pos - swa_window + 1) : 0;
    const int32_t t_end = pos;

    const float* q_ptr = q_in + (static_cast<int64_t>(b) * n_q_heads + q_h) * head_dim;
    const float q0 = q_ptr[lane];
    const float q1 = q_ptr[lane + 32];
    const float q2 = q_ptr[lane + 64];
    const float q3 = q_ptr[lane + 96];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    const int64_t kv_stride = static_cast<int64_t>(n_kv_heads) * head_dim;
    const int64_t kv_head_off = static_cast<int64_t>(kv_h) * head_dim;

    for (int32_t t = t_start; t <= t_end; ++t) {
        const int32_t slot = is_swa ? (t % cache_capacity) : t;
        const int64_t base = static_cast<int64_t>(slot) * kv_stride + kv_head_off;
        const __half* kc = k_cache + base;
        const __half* vc = v_cache + base;

        float dot = q0 * __half2float(kc[lane])
                  + q1 * __half2float(kc[lane + 32])
                  + q2 * __half2float(kc[lane + 64])
                  + q3 * __half2float(kc[lane + 96]);
        dot = warp_reduce_sum_f32(dot) * attn_scale;

        const float m_new = fmaxf(m_max, dot);
        const float alpha = __expf(m_max - m_new);
        const float p = __expf(dot - m_new);

        l_sum = l_sum * alpha + p;
        acc0 = acc0 * alpha + p * __half2float(vc[lane]);
        acc1 = acc1 * alpha + p * __half2float(vc[lane + 32]);
        acc2 = acc2 * alpha + p * __half2float(vc[lane + 64]);
        acc3 = acc3 * alpha + p * __half2float(vc[lane + 96]);
        m_max = m_new;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const float* g_ptr = gate_in + (static_cast<int64_t>(b) * n_q_heads + q_h) * head_dim;

    const float o0 = (acc0 * inv_l) * (1.0f / (1.0f + __expf(-g_ptr[lane])));
    const float o1 = (acc1 * inv_l) * (1.0f / (1.0f + __expf(-g_ptr[lane + 32])));
    const float o2 = (acc2 * inv_l) * (1.0f / (1.0f + __expf(-g_ptr[lane + 64])));
    const float o3 = (acc3 * inv_l) * (1.0f / (1.0f + __expf(-g_ptr[lane + 96])));

    // Store directly as 4 Q8/FP8 blocks for this head (contiguous in [B, n_q_heads * 4])
    const int64_t blk_base = (static_cast<int64_t>(b) * n_q_heads + q_h) * 4;
    wave_store_act_block<USE_FP8>(o0, q8_out + blk_base + 0, lane);
    wave_store_act_block<USE_FP8>(o1, q8_out + blk_base + 1, lane);
    wave_store_act_block<USE_FP8>(o2, q8_out + blk_base + 2, lane);
    wave_store_act_block<USE_FP8>(o3, q8_out + blk_base + 3, lane);
}

// ============================================================================
// 6b. Fused QK-Norm + Optional NeoX RoPE + FP16 KV Cache Store
//     + 8-Warp Vectorized Flash-Decoding GQA + Sigmoid Gate + BlockQ8 (head_dim=128, B<=16)
// Grid: (n_q_heads, B), Block: 256 (8 warps)
// ============================================================================
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
void muse_fused_qkv_gqa_decode_gated_q8_batch_dev_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const float* __restrict__ gate_in,
    BlockQ8* __restrict__ q8_out,
    const int32_t* __restrict__ d_pos0,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t cache_capacity,
    int32_t swa_window,
    int32_t is_swa,
    int32_t apply_rope,
    float rope_theta,
    float qk_scale_factor,
    float eps,
    float attn_scale)
{
    constexpr int HEAD_DIM = 128;
    constexpr int HALF_DIM = 64;
    constexpr int NUM_WARPS = 8;

    __shared__ float s_q[HEAD_DIM];
    __shared__ float s_m[NUM_WARPS];
    __shared__ float s_l[NUM_WARPS];
    union alignas(16) SharedKVOrOut {
        __half kv_new[2][16][HEAD_DIM]; // 8 KiB
        float  o[NUM_WARPS][HEAD_DIM];  // 4 KiB
    };
    __shared__ SharedKVOrOut smem;

    const int q_h = blockIdx.x;
    const int b = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group_size = n_q_heads / n_kv_heads;
    const int kv_h = q_h / group_size;

    const int32_t pos0 = d_pos0[0];
    const int32_t pos = pos0 + b;
    const int64_t kv_stride = static_cast<int64_t>(n_kv_heads) * HEAD_DIM;
    const int64_t kv_head_off = static_cast<int64_t>(kv_h) * HEAD_DIM;

    const float inv_dim = 1.0f / static_cast<float>(HEAD_DIM);
    float s0 = 0.0f, c0 = 1.0f, s1 = 0.0f, c1 = 1.0f;
    float f_freq0 = 0.0f, f_freq1 = 0.0f;
    if (apply_rope) {
        f_freq0 = powf(rope_theta, -2.0f * static_cast<float>(lane) * inv_dim);
        f_freq1 = powf(rope_theta, -2.0f * static_cast<float>(lane + 32) * inv_dim);
    }

    // Prologue A: warp 0 normalizes & rotates Q[b, q_h] into s_q
    if (warp_id == 0) {
        const float* qp = q_in + (static_cast<int64_t>(b) * n_q_heads + q_h) * HEAD_DIM;
        float v0 = qp[lane];
        float v1 = qp[lane + 32];
        float v2 = qp[lane + HALF_DIM];
        float v3 = qp[lane + 32 + HALF_DIM];
        const float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        const float inv_rms = rsqrtf(warp_reduce_sum_f32(ss) * inv_dim + eps) * qk_scale_factor;
        v0 *= inv_rms; v1 *= inv_rms; v2 *= inv_rms; v3 *= inv_rms;
        if (apply_rope) {
            const float fpos = static_cast<float>(pos);
            sincosf(fpos * f_freq0, &s0, &c0);
            sincosf(fpos * f_freq1, &s1, &c1);
            const float x0 = v0, x1 = v2;
            v0 = x0 * c0 - x1 * s0; v2 = x1 * c0 + x0 * s0;
            const float y0 = v1, y1 = v3;
            v1 = y0 * c1 - y1 * s1; v3 = y1 * c1 + y0 * s1;
        }
        s_q[lane] = v0;
        s_q[lane + 32] = v1;
        s_q[lane + HALF_DIM] = v2;
        s_q[lane + 32 + HALF_DIM] = v3;
    }

    // Prologue B: warps normalize & rotate current-batch K[0..b, kv_h] and load V[0..b, kv_h]
    // Store FP16-rounded values into smem.kv_new; first Q head in each GQA group persists jb==b to KV cache.
    const bool is_writer_q = (q_h == kv_h * group_size);
    for (int jb = warp_id; jb <= b; jb += NUM_WARPS) {
        const int32_t jpos = pos0 + jb;
        const float* kp = k_in + (static_cast<int64_t>(jb) * n_kv_heads + kv_h) * HEAD_DIM;
        const float* vp = v_in + (static_cast<int64_t>(jb) * n_kv_heads + kv_h) * HEAD_DIM;

        float k0 = kp[lane];
        float k1 = kp[lane + 32];
        float k2 = kp[lane + HALF_DIM];
        float k3 = kp[lane + 32 + HALF_DIM];
        const float ss = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
        const float inv_rms = rsqrtf(warp_reduce_sum_f32(ss) * inv_dim + eps);
        k0 *= inv_rms; k1 *= inv_rms; k2 *= inv_rms; k3 *= inv_rms;
        if (apply_rope) {
            const float fpos = static_cast<float>(jpos);
            float sk0, ck0, sk1, ck1;
            sincosf(fpos * f_freq0, &sk0, &ck0);
            sincosf(fpos * f_freq1, &sk1, &ck1);
            const float x0 = k0, x1 = k2;
            k0 = x0 * ck0 - x1 * sk0; k2 = x1 * ck0 + x0 * sk0;
            const float y0 = k1, y1 = k3;
            k1 = y0 * ck1 - y1 * sk1; k3 = y1 * ck1 + y0 * sk1;
        }
        const __half kh0 = __float2half(k0);
        const __half kh1 = __float2half(k1);
        const __half kh2 = __float2half(k2);
        const __half kh3 = __float2half(k3);
        const __half vh0 = __float2half(vp[lane]);
        const __half vh1 = __float2half(vp[lane + 32]);
        const __half vh2 = __float2half(vp[lane + HALF_DIM]);
        const __half vh3 = __float2half(vp[lane + 32 + HALF_DIM]);

        smem.kv_new[0][jb][lane] = kh0;
        smem.kv_new[0][jb][lane + 32] = kh1;
        smem.kv_new[0][jb][lane + HALF_DIM] = kh2;
        smem.kv_new[0][jb][lane + 32 + HALF_DIM] = kh3;
        smem.kv_new[1][jb][lane] = vh0;
        smem.kv_new[1][jb][lane + 32] = vh1;
        smem.kv_new[1][jb][lane + HALF_DIM] = vh2;
        smem.kv_new[1][jb][lane + 32 + HALF_DIM] = vh3;

        if (is_writer_q && jb == b) {
            const int32_t slot = is_swa ? (jpos % cache_capacity) : jpos;
            const int64_t cache_off = static_cast<int64_t>(slot) * kv_stride + kv_head_off;
            __half* kc = k_cache + cache_off;
            __half* vc = v_cache + cache_off;
            kc[lane] = kh0;
            kc[lane + 32] = kh1;
            kc[lane + HALF_DIM] = kh2;
            kc[lane + 32 + HALF_DIM] = kh3;
            vc[lane] = vh0;
            vc[lane + 32] = vh1;
            vc[lane + HALF_DIM] = vh2;
            vc[lane + 32 + HALF_DIM] = vh3;
        }
    }
    __syncthreads();

    // 8-Warp Vectorized Flash-Decoding (contiguous float4/uint2 = 4 elems per lane)
    const int d0 = lane * 4;
    const float4 q4 = *reinterpret_cast<const float4*>(&s_q[d0]);
    constexpr float LOG2E = 1.44269504088896340736f;
    const float scale_log2e = attn_scale * LOG2E;
    const float q0 = q4.x * scale_log2e;
    const float q1 = q4.y * scale_log2e;
    const float q2 = q4.z * scale_log2e;
    const float q3 = q4.w * scale_log2e;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    const int32_t t_start = is_swa ? max(0, pos - swa_window + 1) : 0;
    const int32_t past_end = pos0;

    // Past KV cache loop
    for (int32_t t = t_start + warp_id; t < past_end; t += NUM_WARPS) {
        const int32_t slot = is_swa ? (t % cache_capacity) : t;
        const int64_t base = static_cast<int64_t>(slot) * kv_stride + kv_head_off + d0;
        const uint2 ku2 = *reinterpret_cast<const uint2*>(k_cache + base);
        const uint2 vu2 = *reinterpret_cast<const uint2*>(v_cache + base);
        const __half2* kh2 = reinterpret_cast<const __half2*>(&ku2);
        const __half2* vh2 = reinterpret_cast<const __half2*>(&vu2);
        const float2 kf0 = __half22float2(kh2[0]);
        const float2 kf1 = __half22float2(kh2[1]);
        float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
        dot = warp_reduce_sum_f32(dot);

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

    // Current-batch causal KV loop from LDS (exact FP16 rounding, zero global roundtrip)
    const int jb_start = max(0, t_start - pos0);
    for (int jb = jb_start + warp_id; jb <= b; jb += NUM_WARPS) {
        const uint2 ku2 = *reinterpret_cast<const uint2*>(&smem.kv_new[0][jb][d0]);
        const uint2 vu2 = *reinterpret_cast<const uint2*>(&smem.kv_new[1][jb][d0]);
        const __half2* kh2 = reinterpret_cast<const __half2*>(&ku2);
        const __half2* vh2 = reinterpret_cast<const __half2*>(&vu2);
        const float2 kf0 = __half22float2(kh2[0]);
        const float2 kf1 = __half22float2(kh2[1]);
        float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
        dot = warp_reduce_sum_f32(dot);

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
    __syncthreads(); // finish all reads of smem.kv_new before reusing union as smem.o

    if (lane == 0) {
        s_m[warp_id] = m_i;
        s_l[warp_id] = l_i;
    }
    *reinterpret_cast<float4*>(&smem.o[warp_id][d0]) = make_float4(acc0, acc1, acc2, acc3);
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
                o_tot = fmaf(smem.o[w][dim_idx], sw, o_tot);
            }
        }
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        const float g_val = gate_in[(static_cast<int64_t>(b) * n_q_heads + q_h) * HEAD_DIM + dim_idx];
        const float y = (o_tot * inv_l) * (1.0f / (1.0f + __expf(-g_val)));
        const int64_t blk_idx = (static_cast<int64_t>(b) * n_q_heads + q_h) * 4 + warp_id;
        wave_store_act_block<false>(y, q8_out + blk_idx, lane);
    }
}

// ============================================================================
// 6c. RDNA 4 32Q:2KV FP16-WMMA Prefill FlashAttention + Sigmoid Gate + Q8/FP8
//     Grid: (n_q_heads / WARPS, (B + 15) / 16), Block: WARPS * 32
//     Every warp in a WG shares 1 KV head (since group_size = 16 is divisible by 2 and 4).
// ============================================================================
template <int WARPS, bool USE_FP8>
__global__ __attribute__((amdgpu_flat_work_group_size(WARPS * 32, WARPS * 32)))
void muse_gqa_wmma_prefill_gated_batch_dev_kernel(
    const float* __restrict__ q_in,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ gate_in,
    BlockQ8* __restrict__ q8_out,
    const int32_t* __restrict__ d_pos0,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t cache_capacity,
    int32_t swa_window,
    int32_t is_swa,
    float attn_scale,
    int32_t B)
{
#if defined(__gfx1201__) || defined(__gfx1200__)
    using wmma_f16x8 = _Float16 __attribute__((ext_vector_type(8)));
    using wmma_f32x8 = float    __attribute__((ext_vector_type(8)));

    constexpr int HEAD_DIM = 128;
    constexpr int D_BLKS = 8; // 128 / 16
    constexpr int K_TILE = 16;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int q_lane  = lane & 15;
    const int half    = lane >> 4;

    const int q_h = blockIdx.x * WARPS + warp_id;
    const int group_size = n_q_heads / n_kv_heads;
    const int kv_h = (blockIdx.x * WARPS) / group_size;
    const int qb0 = blockIdx.y * 16;
    const int qb = qb0 + q_lane;
    const bool valid_q = (qb < B);

    const int32_t pos0 = d_pos0[0];
    const int32_t seq_pos = pos0 + qb;
    const int32_t t_start_q = is_swa ? max(0, seq_pos - swa_window + 1) : 0;

    const int64_t q_batch_stride = static_cast<int64_t>(n_q_heads) * HEAD_DIM;
    const int64_t kv_stride = static_cast<int64_t>(n_kv_heads) * HEAD_DIM;
    const int64_t kv_head_off = static_cast<int64_t>(kv_h) * HEAD_DIM;

    wmma_f16x8 q_reg[D_BLKS];
    if (valid_q) {
        const float* qh = q_in + static_cast<int64_t>(qb) * q_batch_stride + static_cast<int64_t>(q_h) * HEAD_DIM;
#pragma unroll
        for (int db = 0; db < D_BLKS; ++db) {
            const float* qp = qh + db * 16 + half * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) q_reg[db][i] = static_cast<_Float16>(qp[i]);
        }
    } else {
#pragma unroll
        for (int db = 0; db < D_BLKS; ++db) {
            q_reg[db] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    wmma_f32x8 o_acc[D_BLKS];
#pragma unroll
    for (int db = 0; db < D_BLKS; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    union alignas(16) SharedPrefillKV {
        struct {
            _Float16 k_f16[K_TILE][136]; // +8 padding avoids bank conflicts
            _Float16 v_f16[K_TILE][136];
        } kv;
        float out_blk[WARPS][16][32];
    };
    __shared__ SharedPrefillKV smem;

    const int32_t tile_t_start = is_swa ? max(0, (pos0 + qb0) - swa_window + 1) : 0;
    const int32_t tile_t_end   = pos0 + min(B - 1, qb0 + 15);
    constexpr float LOG2E = 1.44269504088896340736f;
    const float scale_log2e = attn_scale * LOG2E;

    for (int32_t kb = tile_t_start; kb <= tile_t_end; kb += K_TILE) {
        // Cooperative load: 16 rows x 16 uint4s (128 halfs/row) = 256 uint4s total
        for (int idx = threadIdx.x; idx < 256; idx += WARPS * 32) {
            const int j = idx >> 4;
            const int col = (idx & 15) * 8;
            const int32_t pos = kb + j;
            if (pos <= tile_t_end) {
                const int32_t slot = is_swa ? (pos % cache_capacity) : pos;
                const int64_t off = static_cast<int64_t>(slot) * kv_stride + kv_head_off + col;
                *reinterpret_cast<uint4*>(&smem.kv.k_f16[j][col]) = *reinterpret_cast<const uint4*>(k_cache + off);
                *reinterpret_cast<uint4*>(&smem.kv.v_f16[j][col]) = *reinterpret_cast<const uint4*>(v_cache + off);
            } else {
                *reinterpret_cast<uint4*>(&smem.kv.k_f16[j][col]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&smem.kv.v_f16[j][col]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        wmma_f32x8 s_val = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int db = 0; db < D_BLKS; ++db) {
            const _Float16* kp = &smem.kv.k_f16[q_lane][db * 16 + half * 8];
            const wmma_f16x8 a_k = {kp[0], kp[1], kp[2], kp[3], kp[4], kp[5], kp[6], kp[7]};
            s_val = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_k, q_reg[db], s_val);
        }

        float sc[8];
        float local_m = -1e30f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int32_t pos = kb + half * 8 + i;
            if (valid_q && pos >= t_start_q && pos <= seq_pos) {
                const float v = s_val[i] * scale_log2e;
                sc[i] = v;
                local_m = fmaxf(local_m, v);
            } else {
                sc[i] = -1e30f;
            }
        }
        const float tile_m = fmaxf(local_m, __shfl_xor(local_m, 16, WARP_SIZE));
        const float new_m = fmaxf(m_max, tile_m);
        const float alpha = (l_sum > 0.0f) ? exp2f(m_max - new_m) : 0.0f;

        wmma_f16x8 p_f16;
        float local_l = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float pv = (sc[i] > -1e20f) ? exp2f(sc[i] - new_m) : 0.0f;
            p_f16[i] = static_cast<_Float16>(pv);
            local_l += pv;
        }
        const float tile_l = local_l + __shfl_xor(local_l, 16, WARP_SIZE);
        l_sum = l_sum * alpha + tile_l;
        m_max = new_m;

#pragma unroll
        for (int db = 0; db < D_BLKS; ++db) {
            const int d_self = db * 16 + q_lane;
            const wmma_f16x8 a_v = {
                smem.kv.v_f16[half * 8 + 0][d_self], smem.kv.v_f16[half * 8 + 1][d_self],
                smem.kv.v_f16[half * 8 + 2][d_self], smem.kv.v_f16[half * 8 + 3][d_self],
                smem.kv.v_f16[half * 8 + 4][d_self], smem.kv.v_f16[half * 8 + 5][d_self],
                smem.kv.v_f16[half * 8 + 6][d_self], smem.kv.v_f16[half * 8 + 7][d_self]
            };
#pragma unroll
            for (int i = 0; i < 8; ++i) o_acc[db][i] *= alpha;
            o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_v, p_f16, o_acc[db]);
        }
        __syncthreads();
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const float* gate_h = valid_q
        ? (gate_in + static_cast<int64_t>(qb) * q_batch_stride + static_cast<int64_t>(q_h) * HEAD_DIM)
        : nullptr;
    const int n_valid = min(16, B - qb0);

#pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        if (valid_q) {
            const int db0 = blk * 2;
            const int db1 = blk * 2 + 1;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d0_g = blk * 32 + half * 8 + i;
                const float sig0 = 1.0f / (1.0f + __expf(-gate_h[d0_g]));
                smem.out_blk[warp_id][q_lane][half * 8 + i] = (o_acc[db0][i] * inv_l) * sig0;

                const int d1_g = blk * 32 + 16 + half * 8 + i;
                const float sig1 = 1.0f / (1.0f + __expf(-gate_h[d1_g]));
                smem.out_blk[warp_id][q_lane][16 + half * 8 + i] = (o_acc[db1][i] * inv_l) * sig1;
            }
        }
        __syncthreads();

        for (int t = 0; t < n_valid; ++t) {
            BlockQ8* q8_dst = q8_out + static_cast<int64_t>(qb0 + t) * (n_q_heads * 4);
            wave_store_act_block<USE_FP8>(
                smem.out_blk[warp_id][t][lane],
                q8_dst + q_h * 4 + blk, lane);
        }
        __syncthreads();
    }
#endif
}

template <int WARPS>
__global__ __attribute__((amdgpu_flat_work_group_size(WARPS * 32, WARPS * 32)))
void muse_gqa_wmma_prefill_splitk_stage1_kernel(
    const float* __restrict__ q_in,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ split_o_base,
    float2* __restrict__ split_ml_base,
    const int32_t* __restrict__ d_pos0,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    float attn_scale,
    int32_t B,
    int32_t num_splits)
{
#if defined(__gfx1201__) || defined(__gfx1200__)
    using wmma_f16x8 = _Float16 __attribute__((ext_vector_type(8)));
    using wmma_f32x8 = float    __attribute__((ext_vector_type(8)));

    constexpr int HEAD_DIM = 128;
    constexpr int D_BLKS = 8; // 128 / 16
    constexpr int K_TILE = 16;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int q_lane  = lane & 15;
    const int half    = lane >> 4;

    const int q_h = blockIdx.x * WARPS + warp_id;
    const int group_size = n_q_heads / n_kv_heads;
    const int kv_h = (blockIdx.x * WARPS) / group_size;
    const int qb0 = blockIdx.y * 16;
    const int s   = blockIdx.z;
    const int qb  = qb0 + q_lane;
    const bool valid_q = (qb < B);

    const int32_t pos0 = d_pos0[0];
    const int32_t seq_pos = pos0 + qb;
    const int32_t tile_t_end = pos0 + min(B - 1, qb0 + 15);

    const int32_t num_tiles = (tile_t_end + 1 + K_TILE - 1) / K_TILE;
    const int32_t tiles_per_split = (num_tiles + num_splits - 1) / num_splits;
    const int32_t s_kb_start = s * tiles_per_split * K_TILE;

    const size_t ml_idx = valid_q
        ? ((static_cast<size_t>(qb) * n_q_heads + q_h) * num_splits + s)
        : 0;

    if (s_kb_start > tile_t_end) {
        if (valid_q && half == 0) {
            split_ml_base[ml_idx] = make_float2(-1e30f, 0.0f);
        }
        return;
    }

    const int32_t s_kb_end = min(tile_t_end, s_kb_start + tiles_per_split * K_TILE - 1);
    const int64_t q_batch_stride = static_cast<int64_t>(n_q_heads) * HEAD_DIM;
    const int64_t kv_stride = static_cast<int64_t>(n_kv_heads) * HEAD_DIM;
    const int64_t kv_head_off = static_cast<int64_t>(kv_h) * HEAD_DIM;

    wmma_f16x8 q_reg[D_BLKS];
    if (valid_q) {
        const float* qh = q_in + static_cast<int64_t>(qb) * q_batch_stride + static_cast<int64_t>(q_h) * HEAD_DIM;
#pragma unroll
        for (int db = 0; db < D_BLKS; ++db) {
            const float* qp = qh + db * 16 + half * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) q_reg[db][i] = static_cast<_Float16>(qp[i]);
        }
    } else {
#pragma unroll
        for (int db = 0; db < D_BLKS; ++db) {
            q_reg[db] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    wmma_f32x8 o_acc[D_BLKS];
#pragma unroll
    for (int db = 0; db < D_BLKS; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    struct alignas(16) SharedSplitKV {
        _Float16 k_f16[K_TILE][136];
        _Float16 v_f16[K_TILE][136];
    };
    __shared__ SharedSplitKV smem;

    constexpr float LOG2E = 1.44269504088896340736f;
    const float scale_log2e = attn_scale * LOG2E;

    for (int32_t kb = s_kb_start; kb <= s_kb_end; kb += K_TILE) {
        for (int idx = threadIdx.x; idx < 256; idx += WARPS * 32) {
            const int j = idx >> 4;
            const int col = (idx & 15) * 8;
            const int32_t pos = kb + j;
            if (pos <= s_kb_end) {
                const int64_t off = static_cast<int64_t>(pos) * kv_stride + kv_head_off + col;
                *reinterpret_cast<uint4*>(&smem.k_f16[j][col]) = *reinterpret_cast<const uint4*>(k_cache + off);
                *reinterpret_cast<uint4*>(&smem.v_f16[j][col]) = *reinterpret_cast<const uint4*>(v_cache + off);
            } else {
                *reinterpret_cast<uint4*>(&smem.k_f16[j][col]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&smem.v_f16[j][col]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        wmma_f32x8 s_val = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int db = 0; db < D_BLKS; ++db) {
            const _Float16* kp = &smem.k_f16[q_lane][db * 16 + half * 8];
            const wmma_f16x8 a_k = {kp[0], kp[1], kp[2], kp[3], kp[4], kp[5], kp[6], kp[7]};
            s_val = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_k, q_reg[db], s_val);
        }

        float sc[8];
        float local_m = -1e30f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int32_t pos = kb + half * 8 + i;
            if (valid_q && pos <= seq_pos && pos <= s_kb_end) {
                const float v = s_val[i] * scale_log2e;
                sc[i] = v;
                local_m = fmaxf(local_m, v);
            } else {
                sc[i] = -1e30f;
            }
        }
        const float tile_m = fmaxf(local_m, __shfl_xor(local_m, 16, WARP_SIZE));
        const float new_m = fmaxf(m_max, tile_m);
        const float alpha = (l_sum > 0.0f) ? exp2f(m_max - new_m) : 0.0f;

        wmma_f16x8 p_f16;
        float local_l = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float pv = (sc[i] > -1e20f) ? exp2f(sc[i] - new_m) : 0.0f;
            p_f16[i] = static_cast<_Float16>(pv);
            local_l += pv;
        }
        const float tile_l = local_l + __shfl_xor(local_l, 16, WARP_SIZE);
        l_sum = l_sum * alpha + tile_l;
        m_max = new_m;

#pragma unroll
        for (int db = 0; db < D_BLKS; ++db) {
            const int d_self = db * 16 + q_lane;
            const wmma_f16x8 a_v = {
                smem.v_f16[half * 8 + 0][d_self], smem.v_f16[half * 8 + 1][d_self],
                smem.v_f16[half * 8 + 2][d_self], smem.v_f16[half * 8 + 3][d_self],
                smem.v_f16[half * 8 + 4][d_self], smem.v_f16[half * 8 + 5][d_self],
                smem.v_f16[half * 8 + 6][d_self], smem.v_f16[half * 8 + 7][d_self]
            };
#pragma unroll
            for (int i = 0; i < 8; ++i) o_acc[db][i] *= alpha;
            o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_v, p_f16, o_acc[db]);
        }
        __syncthreads();
    }

    if (valid_q) {
        float* out_base = split_o_base + ml_idx * HEAD_DIM;
#pragma unroll
        for (int db = 0; db < D_BLKS; ++db) {
            float* dst = out_base + db * 16 + half * 8;
            *reinterpret_cast<float4*>(dst + 0) = make_float4(o_acc[db][0], o_acc[db][1], o_acc[db][2], o_acc[db][3]);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(o_acc[db][4], o_acc[db][5], o_acc[db][6], o_acc[db][7]);
        }
        if (half == 0) {
            split_ml_base[ml_idx] = make_float2(m_max, l_sum);
        }
    }
#endif
}

// ============================================================================
// 7. Batched SwiGLU + BlockQ8 Quantization
// ============================================================================
template <bool USE_FP8 = false>
__global__ void muse_swiglu_q8_batch_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    BlockQ8* __restrict__ q8_out,
    int32_t n_blocks,
    bool rotate_fwht128 = false)
{
    const int lane = threadIdx.x & (WARP_SIZE - 1);
    const int b = blockIdx.y;

    if (rotate_fwht128) {
        const int g128 = blockIdx.x * (blockDim.x / WARP_SIZE) + (threadIdx.x / WARP_SIZE);
        const int n_g128 = n_blocks >> 2;
        if (g128 >= n_g128) return;
        float v4[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int64_t elem_idx = static_cast<int64_t>(b) * (n_blocks * 32) + (g128 * 4 + r) * 32 + lane;
            const float g = gate[elem_idx];
            const float u = up[elem_idx];
            v4[r] = (g / (1.0f + __expf(-g))) * u;
        }
        detail::wave32_fwht_inplace<128>(v4, lane);
        BlockQ8* q_row = q8_out + static_cast<int64_t>(b) * n_blocks + g128 * 4;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            wave_store_act_block<USE_FP8>(v4[r], q_row + r, lane);
        }
        return;
    }

    const int blk = blockIdx.x * (blockDim.x / WARP_SIZE) + (threadIdx.x / WARP_SIZE);
    if (blk >= n_blocks) return;

    const int64_t elem_idx = static_cast<int64_t>(b) * (n_blocks * 32) + blk * 32 + lane;
    const float g = gate[elem_idx];
    const float u = up[elem_idx];
    const float val = (g / (1.0f + __expf(-g))) * u;
    wave_store_act_block<USE_FP8>(val, q8_out + static_cast<int64_t>(b) * n_blocks + blk, lane);
}

// ============================================================================
// 8. Fused BF16 LM-Head GEMM/GEMV + output_multiplier + tanh softcapping
// Loads each BF16 weight row ONCE from VRAM and reuses across all B tokens!
// Grid: (ceil(V / ROWS_PER_BLOCK), 1), Block: ROWS_PER_BLOCK * 32
// ============================================================================
template <int ROWS_PER_BLOCK, int B>
__global__ void muse_lm_head_bf16_softcap_batch_kernel(
    const uint16_t* __restrict__ weight_bf16,
    const float* __restrict__ x,
    float* __restrict__ logits,
    int32_t V,
    int32_t K,
    float mult_over_cap,
    float softcap)
{
    const int row = blockIdx.x * ROWS_PER_BLOCK + (threadIdx.x / WARP_SIZE);
    if (row >= V) return;

    const int lane = threadIdx.x & (WARP_SIZE - 1);
    const uint16_t* w_row = weight_bf16 + static_cast<int64_t>(row) * K;

    // Vectorized 8x uint16 (uint4 = 128 bits) loads per lane -> 256 elements per step across wave
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_row);
    const int k_vec8 = K >> 3;

    float acc[B];
    #pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    for (int i = lane; i < k_vec8; i += WARP_SIZE) {
        const uint4 wu = w_u4[i];
        const float w0 = bf16_bits_to_f32(static_cast<uint16_t>(wu.x & 0xFFFFu));
        const float w1 = bf16_bits_to_f32(static_cast<uint16_t>(wu.x >> 16));
        const float w2 = bf16_bits_to_f32(static_cast<uint16_t>(wu.y & 0xFFFFu));
        const float w3 = bf16_bits_to_f32(static_cast<uint16_t>(wu.y >> 16));
        const float w4 = bf16_bits_to_f32(static_cast<uint16_t>(wu.z & 0xFFFFu));
        const float w5 = bf16_bits_to_f32(static_cast<uint16_t>(wu.z >> 16));
        const float w6 = bf16_bits_to_f32(static_cast<uint16_t>(wu.w & 0xFFFFu));
        const float w7 = bf16_bits_to_f32(static_cast<uint16_t>(wu.w >> 16));

        #pragma unroll
        for (int b = 0; b < B; ++b) {
            const float4* x_f4 = reinterpret_cast<const float4*>(x + static_cast<int64_t>(b) * K);
            const float4 xa = x_f4[i * 2];
            const float4 xb = x_f4[i * 2 + 1];
            acc[b] = fmaf(w0, xa.x, acc[b]);
            acc[b] = fmaf(w1, xa.y, acc[b]);
            acc[b] = fmaf(w2, xa.z, acc[b]);
            acc[b] = fmaf(w3, xa.w, acc[b]);
            acc[b] = fmaf(w4, xb.x, acc[b]);
            acc[b] = fmaf(w5, xb.y, acc[b]);
            acc[b] = fmaf(w6, xb.z, acc[b]);
            acc[b] = fmaf(w7, xb.w, acc[b]);
        }
    }

    #pragma unroll
    for (int b = 0; b < B; ++b) {
        const float s = warp_reduce_sum_f32(acc[b]);
        if (lane == 0) {
            const float val = (softcap > 0.0f) ? (softcap * tanhf(s * mult_over_cap)) : (s * mult_over_cap);
            logits[static_cast<int64_t>(b) * V + row] = val;
        }
    }
}

__global__ void muse_logit_softcap_inplace_kernel(
    float* __restrict__ logits,
    int64_t n_elems,
    float mult_over_cap,
    float softcap)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    const float x = logits[idx];
    logits[idx] = (softcap > 0.0f) ? (softcap * tanhf(x * mult_over_cap)) : (x * mult_over_cap);
}

} // namespace

// ============================================================================
// Host Launchers
// ============================================================================

void launch_muse_embed_bf16_norm_batch_dev(
    const uint16_t* d_table_bf16,
    const int32_t* d_token_ids,
    float* d_out,
    int32_t dim,
    float eps,
    int32_t B,
    hipStream_t stream)
{
    constexpr int BLOCK_SIZE = 256;
    muse_embed_bf16_norm_batch_dev_kernel<BLOCK_SIZE><<<B, BLOCK_SIZE, 0, stream>>>(
        d_table_bf16, d_token_ids, d_out, dim, eps);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_muse_embed_bf16_raw_dev(
    const uint16_t* d_table_bf16,
    const int32_t* d_token_id,
    float* d_out,
    int32_t dim,
    hipStream_t stream)
{
    constexpr int BLOCK_SIZE = 256;
    const int grid = (dim + BLOCK_SIZE - 1) / BLOCK_SIZE;
    muse_embed_bf16_raw_dev_kernel<<<grid, BLOCK_SIZE, 0, stream>>>(
        d_table_bf16, d_token_id, d_out, dim);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_muse_centered_rmsnorm_q8_batch(
    const float* d_x,
    const float* d_weight,
    BlockQ8* d_q8_out,
    int32_t dim,
    float eps,
    int32_t B,
    hipStream_t stream,
    bool use_fp8,
    bool rotate_fwht128)
{
    constexpr int BLOCK_SIZE = 256;
    if (use_fp8) {
        muse_centered_rmsnorm_q8_batch_kernel<BLOCK_SIZE, true><<<B, BLOCK_SIZE, 0, stream>>>(
            d_x, d_weight, d_q8_out, dim, eps, rotate_fwht128);
    } else {
        muse_centered_rmsnorm_q8_batch_kernel<BLOCK_SIZE, false><<<B, BLOCK_SIZE, 0, stream>>>(
            d_x, d_weight, d_q8_out, dim, eps, rotate_fwht128);
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_muse_prepare_spec_verify_dev(
    int32_t* d_tokens,
    int32_t* d_pos0,
    const int32_t* d_draft_params,
    const int32_t* d_draft_toks,
    int32_t D,
    hipStream_t stream)
{
    muse_prepare_spec_verify_dev_kernel<<<1, WARP_SIZE, 0, stream>>>(
        d_tokens, d_pos0, d_draft_params, d_draft_toks, D);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_muse_embed_bf16_norm_centered_rmsnorm_q8_batch_dev(
    const uint16_t* d_table_bf16,
    const int32_t* d_token_ids,
    const float* d_pre_weight,
    float* d_x_out,
    BlockQ8* d_q8_out,
    int32_t dim,
    float eps,
    int32_t B,
    hipStream_t stream,
    bool use_fp8)
{
    constexpr int BLOCK_SIZE = 256;
    if (use_fp8) {
        muse_embed_bf16_norm_centered_rmsnorm_q8_batch_dev_kernel<BLOCK_SIZE, true><<<B, BLOCK_SIZE, 0, stream>>>(
            d_table_bf16, d_token_ids, d_pre_weight, d_x_out, d_q8_out, dim, eps);
    } else {
        muse_embed_bf16_norm_centered_rmsnorm_q8_batch_dev_kernel<BLOCK_SIZE, false><<<B, BLOCK_SIZE, 0, stream>>>(
            d_table_bf16, d_token_ids, d_pre_weight, d_x_out, d_q8_out, dim, eps);
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_muse_rmsnorm_q8_batch(
    const float* d_x,
    const float* d_weight,
    BlockQ8* d_q8_out,
    int32_t dim,
    float eps,
    int32_t B,
    hipStream_t stream)
{
    constexpr int BLOCK_SIZE = 256;
    muse_rmsnorm_q8_batch_kernel<BLOCK_SIZE><<<B, BLOCK_SIZE, 0, stream>>>(
        d_x, d_weight, d_q8_out, dim, eps);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_muse_post_norm_residual_add_batch(
    float* d_residual_io,
    const float* d_in,
    const float* d_post_weight,
    int32_t dim,
    float post_eps,
    int32_t B,
    hipStream_t stream,
    float* d_tap_out)
{
    constexpr int BLOCK_SIZE = 256;
    if (d_tap_out != nullptr) {
        muse_post_norm_residual_add_batch_kernel<BLOCK_SIZE, true><<<B, BLOCK_SIZE, 0, stream>>>(
            d_residual_io, d_in, d_post_weight, dim, post_eps, d_tap_out);
    } else {
        muse_post_norm_residual_add_batch_kernel<BLOCK_SIZE, false><<<B, BLOCK_SIZE, 0, stream>>>(
            d_residual_io, d_in, d_post_weight, dim, post_eps, nullptr);
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_muse_post_norm_add_pre_norm_q8_batch(
    float* d_residual_io,
    const float* d_in,
    const float* d_post_weight,
    const float* d_pre_weight,
    BlockQ8* d_q8_out,
    int32_t dim,
    float post_eps,
    float pre_eps,
    int32_t B,
    hipStream_t stream,
    bool use_fp8,
    float* d_tap_out,
    bool rotate_fwht128)
{
    constexpr int BLOCK_SIZE = 256;
    if (use_fp8) {
        if (d_tap_out != nullptr) {
            muse_post_norm_add_pre_norm_q8_batch_kernel<BLOCK_SIZE, true, true><<<B, BLOCK_SIZE, 0, stream>>>(
                d_residual_io, d_in, d_post_weight, d_pre_weight, d_q8_out, dim, post_eps, pre_eps, d_tap_out, rotate_fwht128);
        } else {
            muse_post_norm_add_pre_norm_q8_batch_kernel<BLOCK_SIZE, true, false><<<B, BLOCK_SIZE, 0, stream>>>(
                d_residual_io, d_in, d_post_weight, d_pre_weight, d_q8_out, dim, post_eps, pre_eps, nullptr, rotate_fwht128);
        }
    } else {
        if (d_tap_out != nullptr) {
            muse_post_norm_add_pre_norm_q8_batch_kernel<BLOCK_SIZE, false, true><<<B, BLOCK_SIZE, 0, stream>>>(
                d_residual_io, d_in, d_post_weight, d_pre_weight, d_q8_out, dim, post_eps, pre_eps, d_tap_out, rotate_fwht128);
        } else {
            muse_post_norm_add_pre_norm_q8_batch_kernel<BLOCK_SIZE, false, false><<<B, BLOCK_SIZE, 0, stream>>>(
                d_residual_io, d_in, d_post_weight, d_pre_weight, d_q8_out, dim, post_eps, pre_eps, nullptr, rotate_fwht128);
        }
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_muse_qk_norm_rope_kv_store_batch_dev(
    float* d_q_io,
    const float* d_k_in,
    const float* d_v_in,
    __half* d_k_cache,
    __half* d_v_cache,
    const int32_t* d_pos0,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t cache_capacity,
    bool is_swa,
    bool apply_rope,
    float rope_theta,
    float qk_scale_factor,
    float eps,
    int32_t B,
    hipStream_t stream)
{
    const dim3 grid(n_q_heads + n_kv_heads, B, 1);
    muse_qk_norm_rope_kv_store_batch_dev_kernel<<<grid, WARP_SIZE, 0, stream>>>(
        d_q_io, d_k_in, d_v_in, d_k_cache, d_v_cache, d_pos0,
        n_q_heads, n_kv_heads, head_dim, cache_capacity,
        is_swa ? 1 : 0, apply_rope ? 1 : 0,
        rope_theta, qk_scale_factor, eps);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_muse_fused_qkv_gqa_decode_gated_q8_batch_dev(
    const float* d_q_in,
    const float* d_k_in,
    const float* d_v_in,
    __half* d_k_cache,
    __half* d_v_cache,
    const float* d_gate_in,
    BlockQ8* d_q8_out,
    const int32_t* d_pos0,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t cache_capacity,
    int32_t swa_window,
    bool is_swa,
    bool apply_rope,
    float rope_theta,
    float qk_scale_factor,
    float eps,
    float attn_scale,
    int32_t B,
    hipStream_t stream)
{
    (void)head_dim;
    const dim3 grid(n_q_heads, B, 1);
    muse_fused_qkv_gqa_decode_gated_q8_batch_dev_kernel<<<grid, 256, 0, stream>>>(
        d_q_in, d_k_in, d_v_in, d_k_cache, d_v_cache, d_gate_in, d_q8_out, d_pos0,
        n_q_heads, n_kv_heads, cache_capacity, swa_window,
        is_swa ? 1 : 0, apply_rope ? 1 : 0,
        rope_theta, qk_scale_factor, eps, attn_scale);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

// ============================================================================
// 6b-splitk. Shared-KV 16Q:1KV Split-K Flash-Decoding for Full-Attention (NoPE)
//   Stage 1: Grid = (B, n_kv_heads, num_splits), Block = 256 (8 warps = 16 Q heads, 2 Q/warp).
//            Reads each 16x128 FP16 K/V tile ONCE into 8 KiB LDS shared across all 16 Q heads
//            (16x lower DRAM KV traffic vs per-head CTA), keeps exact FP32 Q.
//   Stage 2: Grid = (n_q_heads, B, 1), Block = 128 (1 thread/dim, 4 warps = 4 BlockQ8/head).
//            Exact LSE reduction over active splits + Sigmoid gate + BlockQ8 quantize.
// ============================================================================
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
void muse_gqa16_splitk_stage1_kernel(
    const float* __restrict__ q_base,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ split_o_base,
    float2* __restrict__ split_ml_base,
    const int32_t* __restrict__ d_pos0,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    float attn_scale,
    int32_t num_splits)
{
    constexpr int HEAD_DIM = 128;
    constexpr int BK = 16;
    constexpr float LOG2E = 1.44269504088896340736f;

    __shared__ __half smem_k[BK][HEAD_DIM];
    __shared__ __half smem_v[BK][HEAD_DIM];

    const int b    = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int s    = blockIdx.z;
    const int tid  = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const int h0 = kv_h * 16 + warp_id;
    const int h1 = h0 + 8;

    const int32_t seq_len = d_pos0[0] + b + 1;
    const int32_t num_tiles = (seq_len + BK - 1) / BK;
    const int32_t tiles_per_split = (num_tiles + num_splits - 1) / num_splits;
    const int32_t t_start = s * tiles_per_split * BK;

    const size_t ml_idx0 = (static_cast<size_t>(b) * n_q_heads + h0) * num_splits + s;
    const size_t ml_idx1 = (static_cast<size_t>(b) * n_q_heads + h1) * num_splits + s;

    if (t_start >= seq_len) {
        if (lane == 0) {
            split_ml_base[ml_idx0] = make_float2(-1e30f, 0.0f);
            split_ml_base[ml_idx1] = make_float2(-1e30f, 0.0f);
        }
        return;
    }

    const int32_t t_end = min(seq_len, t_start + tiles_per_split * BK);
    const int d0 = lane * 4;
    const float scale_log2e = attn_scale * LOG2E;
    const size_t q_batch_stride = static_cast<size_t>(n_q_heads) * HEAD_DIM;
    const float* q0_ptr = q_base + static_cast<size_t>(b) * q_batch_stride + static_cast<size_t>(h0) * HEAD_DIM + d0;
    const float* q1_ptr = q_base + static_cast<size_t>(b) * q_batch_stride + static_cast<size_t>(h1) * HEAD_DIM + d0;
    const float4 q0v = *reinterpret_cast<const float4*>(q0_ptr);
    const float4 q1v = *reinterpret_cast<const float4*>(q1_ptr);
    const float q0_0 = q0v.x * scale_log2e, q0_1 = q0v.y * scale_log2e, q0_2 = q0v.z * scale_log2e, q0_3 = q0v.w * scale_log2e;
    const float q1_0 = q1v.x * scale_log2e, q1_1 = q1v.y * scale_log2e, q1_2 = q1v.z * scale_log2e, q1_3 = q1v.w * scale_log2e;

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;

    const int64_t kv_stride = static_cast<int64_t>(n_kv_heads) * HEAD_DIM;
    const int64_t kv_head_off = static_cast<int64_t>(kv_h) * HEAD_DIM;
    const int load_r = tid >> 4; // 0..15
    const int load_c = tid & 15; // 0..15 (16 uint4s = 128 halfs)

    for (int32_t t_base = t_start; t_base < t_end; t_base += BK) {
        const int tile_k = min(BK, t_end - t_base);
        if (load_r < tile_k) {
            const int64_t t_off = static_cast<int64_t>(t_base + load_r) * kv_stride + kv_head_off;
            reinterpret_cast<uint4*>(smem_k[load_r])[load_c] =
                reinterpret_cast<const uint4*>(k_cache + t_off)[load_c];
            reinterpret_cast<uint4*>(smem_v[load_r])[load_c] =
                reinterpret_cast<const uint4*>(v_cache + t_off)[load_c];
        }
        __syncthreads();

        float sc0[BK], sc1[BK];
        float mt0 = -1e30f, mt1 = -1e30f;
        for (int j = 0; j < tile_k; ++j) {
            const uint2 ku2 = *reinterpret_cast<const uint2*>(&smem_k[j][d0]);
            const __half2* kh2 = reinterpret_cast<const __half2*>(&ku2);
            const float2 kf0 = __half22float2(kh2[0]);
            const float2 kf1 = __half22float2(kh2[1]);
            float dot0 = q0_0 * kf0.x + q0_1 * kf0.y + q0_2 * kf1.x + q0_3 * kf1.y;
            float dot1 = q1_0 * kf0.x + q1_1 * kf0.y + q1_2 * kf1.x + q1_3 * kf1.y;
            dot0 = warp_reduce_sum_f32(dot0);
            dot1 = warp_reduce_sum_f32(dot1);
            sc0[j] = dot0;
            sc1[j] = dot1;
            mt0 = fmaxf(mt0, dot0);
            mt1 = fmaxf(mt1, dot1);
        }

        float m0_new = m0;
        if (mt0 > m0) {
            m0_new = mt0;
            if (l0 > 0.0f) {
                const float alpha = exp2f(m0 - m0_new);
                l0 *= alpha;
                a0_0 *= alpha; a0_1 *= alpha; a0_2 *= alpha; a0_3 *= alpha;
            }
        }
        float m1_new = m1;
        if (mt1 > m1) {
            m1_new = mt1;
            if (l1 > 0.0f) {
                const float alpha = exp2f(m1 - m1_new);
                l1 *= alpha;
                a1_0 *= alpha; a1_1 *= alpha; a1_2 *= alpha; a1_3 *= alpha;
            }
        }

        for (int j = 0; j < tile_k; ++j) {
            const float p0 = exp2f(sc0[j] - m0_new);
            const float p1 = exp2f(sc1[j] - m1_new);
            l0 += p0;
            l1 += p1;
            const uint2 vu2 = *reinterpret_cast<const uint2*>(&smem_v[j][d0]);
            const __half2* vh2 = reinterpret_cast<const __half2*>(&vu2);
            const float2 vf0 = __half22float2(vh2[0]);
            const float2 vf1 = __half22float2(vh2[1]);
            a0_0 = fmaf(p0, vf0.x, a0_0); a0_1 = fmaf(p0, vf0.y, a0_1);
            a0_2 = fmaf(p0, vf1.x, a0_2); a0_3 = fmaf(p0, vf1.y, a0_3);
            a1_0 = fmaf(p1, vf0.x, a1_0); a1_1 = fmaf(p1, vf0.y, a1_1);
            a1_2 = fmaf(p1, vf1.x, a1_2); a1_3 = fmaf(p1, vf1.y, a1_3);
        }
        m0 = m0_new;
        m1 = m1_new;
        __syncthreads();
    }

    *reinterpret_cast<float4*>(split_o_base + ml_idx0 * HEAD_DIM + d0) = make_float4(a0_0, a0_1, a0_2, a0_3);
    *reinterpret_cast<float4*>(split_o_base + ml_idx1 * HEAD_DIM + d0) = make_float4(a1_0, a1_1, a1_2, a1_3);
    if (lane == 0) {
        split_ml_base[ml_idx0] = make_float2(m0, l0);
        split_ml_base[ml_idx1] = make_float2(m1, l1);
    }
}

template <bool USE_FP8 = false>
__global__ __attribute__((amdgpu_flat_work_group_size(128, 128)))
void muse_gqa16_splitk_combine_gated_q8_kernel(
    const float* __restrict__ split_o_base,
    const float2* __restrict__ split_ml_base,
    const float* __restrict__ gate_base,
    BlockQ8* __restrict__ q8_out_base,
    int32_t n_q_heads,
    int32_t num_splits)
{
    constexpr int HEAD_DIM = 128;
    constexpr int MAX_SPLITS = MUSE_GQA_SPLITK_MAX_SPLITS;

    __shared__ float smem_m[MAX_SPLITS];
    __shared__ float smem_l[MAX_SPLITS];
    __shared__ float smem_w[MAX_SPLITS];
    __shared__ float smem_inv_l;
    __shared__ int smem_active_splits;

    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int d = threadIdx.x; // 0..127
    const size_t base_ml = (static_cast<size_t>(b) * n_q_heads + h) * num_splits;

    if (d < num_splits) {
        const float2 ml = split_ml_base[base_ml + d];
        smem_m[d] = ml.x;
        smem_l[d] = ml.y;
    } else {
        smem_m[d] = -1e30f;
        smem_l[d] = 0.0f;
    }
    __syncthreads();

    if (d < WARP_SIZE) {
        float local_m = -1e30f;
        int local_max_s = 0;
        for (int s = d; s < num_splits; s += WARP_SIZE) {
            if (smem_l[s] > 0.0f) {
                local_m = fmaxf(local_m, smem_m[s]);
                local_max_s = max(local_max_s, s);
            }
        }
        const float m_max = warp_reduce_max_f32(local_m);
        int max_active = local_max_s;
#pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            max_active = max(max_active, __shfl_xor(max_active, off, WARP_SIZE));
        }

        float local_l = 0.0f;
        for (int s = d; s < num_splits; s += WARP_SIZE) {
            float w = 0.0f;
            if (smem_l[s] > 0.0f) {
                w = exp2f(smem_m[s] - m_max);
                local_l += w * smem_l[s];
            }
            smem_w[s] = w;
        }
        const float l_total = warp_reduce_sum_f32(local_l);
        if (d == 0) {
            smem_inv_l = (l_total > 0.0f) ? (1.0f / l_total) : 0.0f;
            smem_active_splits = max_active + 1;
        }
    }
    __syncthreads();

    const int active_splits = smem_active_splits;
    float acc = 0.0f;
    for (int s = 0; s < active_splits; ++s) {
        const float w = smem_w[s];
        if (w > 0.0f) {
            acc = fmaf(w, split_o_base[(base_ml + s) * HEAD_DIM + d], acc);
        }
    }

    const size_t q_batch_stride = static_cast<size_t>(n_q_heads) * HEAD_DIM;
    const float g_val = gate_base[static_cast<size_t>(b) * q_batch_stride + static_cast<size_t>(h) * HEAD_DIM + d];
    const float y = (acc * smem_inv_l) * (1.0f / (1.0f + __expf(-g_val)));
    const int64_t blk_idx = (static_cast<int64_t>(b) * n_q_heads + h) * 4 + (d >> 5);
    wave_store_act_block<USE_FP8>(y, q8_out_base + blk_idx, d & 31);
}

void launch_muse_gqa16_splitk_decode_gated_q8_batch_dev(
    float* d_q,
    const float* d_k,
    const float* d_v,
    __half* d_k_cache,
    __half* d_v_cache,
    const float* d_gate,
    BlockQ8* d_q8_out,
    float* d_split_o,
    float2* d_split_ml,
    const int32_t* d_pos0,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t cache_capacity,
    float rope_theta,
    float qk_scale_factor,
    float eps,
    float attn_scale,
    int32_t B,
    hipStream_t stream)
{
    if (head_dim != 128 || n_q_heads != 16 * n_kv_heads || B < 1 || B > 16) {
        std::fprintf(stderr, "launch_muse_gqa16_splitk_decode_gated_q8_batch_dev invalid shape nq=%d nkv=%d hd=%d B=%d\n",
                     n_q_heads, n_kv_heads, head_dim, B);
        std::abort();
    }
    const int32_t num_splits = (B == 1) ? 128 : 64;
    launch_muse_qk_norm_rope_kv_store_batch_dev(
        d_q, d_k, d_v, d_k_cache, d_v_cache, d_pos0,
        n_q_heads, n_kv_heads, head_dim, cache_capacity,
        /*is_swa=*/false, /*apply_rope=*/false,
        rope_theta, qk_scale_factor, eps, B, stream);
    const dim3 g1(B, n_kv_heads, num_splits);
    muse_gqa16_splitk_stage1_kernel<<<g1, 256, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, d_split_o, d_split_ml, d_pos0,
        n_q_heads, n_kv_heads, attn_scale, num_splits);
    ARKUNA_HIP_CHECK(hipGetLastError());
    const dim3 g2(n_q_heads, B, 1);
    muse_gqa16_splitk_combine_gated_q8_kernel<false><<<g2, 128, 0, stream>>>(
        d_split_o, d_split_ml, d_gate, d_q8_out, n_q_heads, num_splits);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_muse_gqa_gated_q8_batch_dev(
    const float* d_q,
    const __half* d_k_cache,
    const __half* d_v_cache,
    const float* d_gate,
    BlockQ8* d_q8_out,
    const int32_t* d_pos0,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t cache_capacity,
    int32_t swa_window,
    bool is_swa,
    float attn_scale,
    int32_t B,
    hipStream_t stream,
    bool use_fp8,
    float* d_split_o,
    float2* d_split_ml)
{
    static const bool force_scalar = []() {
        const char* e = std::getenv("ARKUNA_MUSE_SCALAR_PREFILL_ATTN");
        return (e != nullptr) && (std::atoi(e) != 0);
    }();
    if (!force_scalar && B >= 32 && head_dim == 128 && (n_q_heads % 4) == 0 && (n_kv_heads > 0)) {
        const int32_t group_size = n_q_heads / n_kv_heads;
        if (!is_swa && d_split_o != nullptr && d_split_ml != nullptr && B <= 256 && (group_size % 4) == 0) {
            const int32_t num_splits = (B <= 32) ? 32 : ((B <= 64) ? 16 : ((B <= 128) ? 8 : 4));
            const dim3 g1(n_q_heads / 4, (B + 15) / 16, num_splits);
            muse_gqa_wmma_prefill_splitk_stage1_kernel<4><<<g1, 4 * WARP_SIZE, 0, stream>>>(
                d_q, d_k_cache, d_v_cache, d_split_o, d_split_ml, d_pos0,
                n_q_heads, n_kv_heads, attn_scale, B, num_splits);
            ARKUNA_HIP_CHECK(hipGetLastError());
            const dim3 g2(n_q_heads, B, 1);
            if (use_fp8) {
                muse_gqa16_splitk_combine_gated_q8_kernel<true><<<g2, 128, 0, stream>>>(
                    d_split_o, d_split_ml, d_gate, d_q8_out, n_q_heads, num_splits);
            } else {
                muse_gqa16_splitk_combine_gated_q8_kernel<false><<<g2, 128, 0, stream>>>(
                    d_split_o, d_split_ml, d_gate, d_q8_out, n_q_heads, num_splits);
            }
            ARKUNA_HIP_CHECK(hipGetLastError());
            return;
        }
        if (B >= 64 && (group_size % 4) == 0) {
            const dim3 grid(n_q_heads / 4, (B + 15) / 16, 1);
            if (use_fp8) {
                muse_gqa_wmma_prefill_gated_batch_dev_kernel<4, true><<<grid, 4 * WARP_SIZE, 0, stream>>>(
                    d_q, d_k_cache, d_v_cache, d_gate, d_q8_out, d_pos0,
                    n_q_heads, n_kv_heads, cache_capacity, swa_window, is_swa ? 1 : 0, attn_scale, B);
            } else {
                muse_gqa_wmma_prefill_gated_batch_dev_kernel<4, false><<<grid, 4 * WARP_SIZE, 0, stream>>>(
                    d_q, d_k_cache, d_v_cache, d_gate, d_q8_out, d_pos0,
                    n_q_heads, n_kv_heads, cache_capacity, swa_window, is_swa ? 1 : 0, attn_scale, B);
            }
            ARKUNA_HIP_CHECK(hipGetLastError());
            return;
        }
        if ((group_size % 2) == 0) {
            const dim3 grid(n_q_heads / 2, (B + 15) / 16, 1);
            if (use_fp8) {
                muse_gqa_wmma_prefill_gated_batch_dev_kernel<2, true><<<grid, 2 * WARP_SIZE, 0, stream>>>(
                    d_q, d_k_cache, d_v_cache, d_gate, d_q8_out, d_pos0,
                    n_q_heads, n_kv_heads, cache_capacity, swa_window, is_swa ? 1 : 0, attn_scale, B);
            } else {
                muse_gqa_wmma_prefill_gated_batch_dev_kernel<2, false><<<grid, 2 * WARP_SIZE, 0, stream>>>(
                    d_q, d_k_cache, d_v_cache, d_gate, d_q8_out, d_pos0,
                    n_q_heads, n_kv_heads, cache_capacity, swa_window, is_swa ? 1 : 0, attn_scale, B);
            }
            ARKUNA_HIP_CHECK(hipGetLastError());
            return;
        }
    }

    const dim3 grid(n_q_heads, B, 1);
    if (use_fp8) {
        muse_gqa_gated_q8_batch_dev_kernel<true><<<grid, WARP_SIZE, 0, stream>>>(
            d_q, d_k_cache, d_v_cache, d_gate, d_q8_out, d_pos0,
            n_q_heads, n_kv_heads, head_dim, cache_capacity, swa_window,
            is_swa ? 1 : 0, attn_scale);
    } else {
        muse_gqa_gated_q8_batch_dev_kernel<false><<<grid, WARP_SIZE, 0, stream>>>(
            d_q, d_k_cache, d_v_cache, d_gate, d_q8_out, d_pos0,
            n_q_heads, n_kv_heads, head_dim, cache_capacity, swa_window,
            is_swa ? 1 : 0, attn_scale);
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_muse_swiglu_q8_batch(
    const float* d_gate,
    const float* d_up,
    BlockQ8* d_q8_out,
    int32_t inter_dim,
    int32_t B,
    hipStream_t stream,
    bool use_fp8,
    bool rotate_fwht128)
{
    const int32_t n_blocks = inter_dim / 32;
    const bool rot = rotate_fwht128 && ((inter_dim & 127) == 0);
    constexpr int BLOCK_SIZE = 256;
    constexpr int WARPS_PER_BLOCK = BLOCK_SIZE / WARP_SIZE;
    const int32_t units = rot ? (n_blocks >> 2) : n_blocks;
    const dim3 grid((units + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, B, 1);
    if (use_fp8) {
        muse_swiglu_q8_batch_kernel<true><<<grid, BLOCK_SIZE, 0, stream>>>(
            d_gate, d_up, d_q8_out, n_blocks, rot);
    } else {
        muse_swiglu_q8_batch_kernel<false><<<grid, BLOCK_SIZE, 0, stream>>>(
            d_gate, d_up, d_q8_out, n_blocks, rot);
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_muse_lm_head_bf16_softcap_batch(
    const uint16_t* d_weight_bf16,
    const float* d_x,
    float* d_logits,
    int32_t V,
    int32_t K,
    float output_mult,
    float softcap,
    int32_t B,
    hipStream_t stream)
{
    constexpr int ROWS_PER_BLOCK = 4;
    constexpr int BLOCK_SIZE = ROWS_PER_BLOCK * WARP_SIZE;
    const int grid = (V + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
    const float mult_over_cap = (softcap > 0.0f) ? (output_mult / softcap) : output_mult;

    // Process in chunks of up to 8 tokens per launch so weights are read ONCE per chunk!
    int32_t off = 0;
    while (off < B) {
        const int32_t chunk = (B - off >= 8) ? 8 : (B - off);
        const float* x_ptr = d_x + static_cast<size_t>(off) * K;
        float* y_ptr = d_logits + static_cast<size_t>(off) * V;
        switch (chunk) {
            case 1: muse_lm_head_bf16_softcap_batch_kernel<ROWS_PER_BLOCK, 1><<<grid, BLOCK_SIZE, 0, stream>>>(d_weight_bf16, x_ptr, y_ptr, V, K, mult_over_cap, softcap); break;
            case 2: muse_lm_head_bf16_softcap_batch_kernel<ROWS_PER_BLOCK, 2><<<grid, BLOCK_SIZE, 0, stream>>>(d_weight_bf16, x_ptr, y_ptr, V, K, mult_over_cap, softcap); break;
            case 3: muse_lm_head_bf16_softcap_batch_kernel<ROWS_PER_BLOCK, 3><<<grid, BLOCK_SIZE, 0, stream>>>(d_weight_bf16, x_ptr, y_ptr, V, K, mult_over_cap, softcap); break;
            case 4: muse_lm_head_bf16_softcap_batch_kernel<ROWS_PER_BLOCK, 4><<<grid, BLOCK_SIZE, 0, stream>>>(d_weight_bf16, x_ptr, y_ptr, V, K, mult_over_cap, softcap); break;
            case 5: muse_lm_head_bf16_softcap_batch_kernel<ROWS_PER_BLOCK, 5><<<grid, BLOCK_SIZE, 0, stream>>>(d_weight_bf16, x_ptr, y_ptr, V, K, mult_over_cap, softcap); break;
            case 6: muse_lm_head_bf16_softcap_batch_kernel<ROWS_PER_BLOCK, 6><<<grid, BLOCK_SIZE, 0, stream>>>(d_weight_bf16, x_ptr, y_ptr, V, K, mult_over_cap, softcap); break;
            case 7: muse_lm_head_bf16_softcap_batch_kernel<ROWS_PER_BLOCK, 7><<<grid, BLOCK_SIZE, 0, stream>>>(d_weight_bf16, x_ptr, y_ptr, V, K, mult_over_cap, softcap); break;
            default: muse_lm_head_bf16_softcap_batch_kernel<ROWS_PER_BLOCK, 8><<<grid, BLOCK_SIZE, 0, stream>>>(d_weight_bf16, x_ptr, y_ptr, V, K, mult_over_cap, softcap); break;
        }
        ARKUNA_HIP_CHECK(hipGetLastError());
        off += chunk;
    }
}

void launch_muse_logit_softcap_inplace(
    float* d_logits,
    int64_t n_elems,
    float output_mult,
    float softcap,
    hipStream_t stream)
{
    constexpr int BLOCK_SIZE = 256;
    const int grid = static_cast<int>((n_elems + BLOCK_SIZE - 1) / BLOCK_SIZE);
    const float mult_over_cap = (softcap > 0.0f) ? (output_mult / softcap) : output_mult;
    muse_logit_softcap_inplace_kernel<<<grid, BLOCK_SIZE, 0, stream>>>(
        d_logits, n_elems, mult_over_cap, softcap);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

// ============================================================================
// Asymmetric Dual-R9700 TP=2 P2P Kernels (Zero PCIe Atomics, 2-Slot Ping-Pong)
// ============================================================================
namespace {

constexpr int TP2_LOGIT_GATHER_BLKS = 64;

__device__ __forceinline__ void tp2_store_b128_sys(void* dst16, uint4 val) {
    uint64_t lo, hi;
    const uint2 lo2 = make_uint2(val.x, val.y);
    const uint2 hi2 = make_uint2(val.z, val.w);
    std::memcpy(&lo, &lo2, 8);
    std::memcpy(&hi, &hi2, 8);
    auto* p = static_cast<uint64_t*>(dst16);
    __scoped_atomic_store_n(p + 0, lo, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    __scoped_atomic_store_n(p + 1, hi, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ uint4 tp2_load_b128_sys(const void* src16) {
    const auto* p = static_cast<const uint64_t*>(src16);
    const uint64_t lo = __scoped_atomic_load_n(p + 0, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    const uint64_t hi = __scoped_atomic_load_n(p + 1, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    uint2 lo2, hi2;
    std::memcpy(&lo2, &lo, 8);
    std::memcpy(&hi2, &hi, 8);
    return make_uint4(lo2.x, lo2.y, hi2.x, hi2.y);
}

__device__ __forceinline__ void tp2_store_f4_sys(float4* dst, float4 v) {
    uint4 u;
    std::memcpy(&u, &v, 16);
    tp2_store_b128_sys(dst, u);
}

__device__ __forceinline__ float4 tp2_load_f4_sys(const float4* src) {
    const uint4 u = tp2_load_b128_sys(src);
    float4 v;
    std::memcpy(&v, &u, 16);
    return v;
}

__device__ __forceinline__ void tp2_wait_flag_ge(const uint64_t* flag_ptr, uint64_t target_seq) {
    int spin = 0;
    while (__scoped_atomic_load_n(flag_ptr, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) < target_seq) {
        if (spin < 24) {
            ++spin;
        } else {
            __builtin_amdgcn_s_sleep(1);
        }
    }
}

template <bool USE_FP8>
__device__ __forceinline__ void wave_sub4_store_act_block(
    const float (&v)[8],
    BlockQ8* dst,
    int sub4)
{
    float amax = fabsf(v[0]);
#pragma unroll
    for (int k = 1; k < 8; ++k) {
        amax = fmaxf(amax, fabsf(v[k]));
    }
    amax = fmaxf(amax, __shfl_xor(amax, 1, WARP_SIZE));
    amax = fmaxf(amax, __shfl_xor(amax, 2, WARP_SIZE));

    float d = 0.0f;
    uint32_t pk0 = 0u, pk1 = 0u;
    if constexpr (USE_FP8) {
        d = amax * (1.0f / 448.0f);
        const float inv_d = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
        const uint32_t p01 = __builtin_amdgcn_cvt_pk_fp8_f32(v[0] * inv_d, v[1] * inv_d, 0u, false);
        const uint32_t p23 = __builtin_amdgcn_cvt_pk_fp8_f32(v[2] * inv_d, v[3] * inv_d, 0u, false);
        const uint32_t p45 = __builtin_amdgcn_cvt_pk_fp8_f32(v[4] * inv_d, v[5] * inv_d, 0u, false);
        const uint32_t p67 = __builtin_amdgcn_cvt_pk_fp8_f32(v[6] * inv_d, v[7] * inv_d, 0u, false);
        pk0 = (p01 & 0xFFFFu) | ((p23 & 0xFFFFu) << 16);
        pk1 = (p45 & 0xFFFFu) | ((p67 & 0xFFFFu) << 16);
#endif
    } else {
        d = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        uint32_t q[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int qi = max(-127, min(127, __float2int_rn(v[k] * inv_d)));
            q[k] = static_cast<uint32_t>(static_cast<uint8_t>(qi));
        }
        pk0 = q[0] | (q[1] << 8) | (q[2] << 16) | (q[3] << 24);
        pk1 = q[4] | (q[5] << 8) | (q[6] << 16) | (q[7] << 24);
    }
    auto* qs_u32 = reinterpret_cast<uint32_t*>(dst->qs + sub4 * 8);
    qs_u32[0] = pk0;
    qs_u32[1] = pk1;
    if (sub4 == 0) {
        dst->d = d;
    }
}

__global__ void muse_tp2_bump_seq_kernel(uint64_t* __restrict__ d_seq_base, uint64_t delta) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *d_seq_base += delta;
    }
}

template <int BLOCK_SIZE, bool USE_FP8>
__global__ __launch_bounds__(BLOCK_SIZE)
void muse_tp2_rank0_embed_bcast_pre_norm_q8_batch_dev_kernel(
    const uint16_t* __restrict__ table_bf16,
    const int32_t* __restrict__ token_ids,
    const int32_t* __restrict__ d_pos0,
    const float* __restrict__ pre_weight,
    float* __restrict__ x_out,
    BlockQ8* __restrict__ q8_out,
    float* __restrict__ peer_inbox0,
    float* __restrict__ peer_inbox1,
    uint64_t* __restrict__ peer_flags0,
    uint64_t* __restrict__ peer_flags1,
    int32_t* __restrict__ peer_pos0_0,
    int32_t* __restrict__ peer_pos0_1,
    const uint64_t* __restrict__ d_seq_base,
    uint64_t call_offset,
    int32_t dim,
    float eps)
{
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int wid = tid / WARP_SIZE;
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

    const uint64_t seq = (*d_seq_base) + call_offset;
    const bool use_slot1 = ((seq & 1ULL) != 0ULL);
    float* peer_inbox = (use_slot1 ? peer_inbox1 : peer_inbox0) + static_cast<int64_t>(b) * dim;
    uint64_t* peer_flags = use_slot1 ? peer_flags1 : peer_flags0;
    int32_t* peer_pos0 = use_slot1 ? peer_pos0_1 : peer_pos0_0;

    const int32_t tok = token_ids[b];
    const uint16_t* row = table_bf16 + static_cast<int64_t>(tok) * dim;
    float* dst = x_out + static_cast<int64_t>(b) * dim;
    const int n_blocks = dim / 32;
    BlockQ8* q_row = q8_out + static_cast<int64_t>(b) * n_blocks;

    // Zero-s_buf register-resident fast path for H=6656 (sub4 x 8-float layout)
    if (dim == 6656) {
        constexpr int N_BLKS = 6656 / 32; // 208
        constexpr int ITERS = 4;          // 4 * 64 = 256 >= 208
        const int sub4 = lane & 3;
        const int blk_base = wid * 8 + (lane >> 2);
        const uint4* row_u4 = reinterpret_cast<const uint4*>(row);
        float4* dst_f4 = reinterpret_cast<float4*>(dst);
        float4* peer_f4 = reinterpret_cast<float4*>(peer_inbox);
        const float4* pw_f4 = reinterpret_cast<const float4*>(pre_weight);

        float v[ITERS][8];
        float ss0 = 0.0f;
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            const int blk = it * 64 + blk_base;
            if (it < 3 || blk < N_BLKS) {
                const uint4 wu = row_u4[blk * 4 + sub4];
                v[it][0] = bf16_bits_to_f32(static_cast<uint16_t>(wu.x & 0xFFFFu));
                v[it][1] = bf16_bits_to_f32(static_cast<uint16_t>(wu.x >> 16));
                v[it][2] = bf16_bits_to_f32(static_cast<uint16_t>(wu.y & 0xFFFFu));
                v[it][3] = bf16_bits_to_f32(static_cast<uint16_t>(wu.y >> 16));
                v[it][4] = bf16_bits_to_f32(static_cast<uint16_t>(wu.z & 0xFFFFu));
                v[it][5] = bf16_bits_to_f32(static_cast<uint16_t>(wu.z >> 16));
                v[it][6] = bf16_bits_to_f32(static_cast<uint16_t>(wu.w & 0xFFFFu));
                v[it][7] = bf16_bits_to_f32(static_cast<uint16_t>(wu.w >> 16));
#pragma unroll
                for (int k = 0; k < 8; ++k) ss0 += v[it][k] * v[it][k];
            }
        }
        const float inv_rms0 = rsqrtf(block_reduce_sum_f32<BLOCK_SIZE>(ss0) * (1.0f / 6656.0f) + eps);
        float ss1 = 0.0f;
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            const int blk = it * 64 + blk_base;
            if (it < 3 || blk < N_BLKS) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    v[it][k] *= inv_rms0;
                    ss1 += v[it][k] * v[it][k];
                }
                const int f4_idx = (blk * 4 + sub4) * 2;
                const float4 f0 = make_float4(v[it][0], v[it][1], v[it][2], v[it][3]);
                const float4 f1 = make_float4(v[it][4], v[it][5], v[it][6], v[it][7]);
                dst_f4[f4_idx + 0] = f0;
                dst_f4[f4_idx + 1] = f1;
                tp2_store_f4_sys(&peer_f4[f4_idx + 0], f0);
                tp2_store_f4_sys(&peer_f4[f4_idx + 1], f1);
            }
        }
        if (b == 0 && tid == 0) {
            __scoped_atomic_store_n(peer_pos0, *d_pos0, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        }
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        __syncthreads();
        if (tid == 0) {
            __scoped_atomic_store_n(&peer_flags[b], seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        }

        const float inv_rms1 = rsqrtf(block_reduce_sum_f32<BLOCK_SIZE>(ss1) * (1.0f / 6656.0f) + eps);
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            const int blk = it * 64 + blk_base;
            if (it < 3 || blk < N_BLKS) {
                const int f4_idx = (blk * 4 + sub4) * 2;
                const float4 w0 = pw_f4[f4_idx + 0];
                const float4 w1 = pw_f4[f4_idx + 1];
                float nv[8] = {
                    v[it][0] * inv_rms1 * (1.0f + w0.x),
                    v[it][1] * inv_rms1 * (1.0f + w0.y),
                    v[it][2] * inv_rms1 * (1.0f + w0.z),
                    v[it][3] * inv_rms1 * (1.0f + w0.w),
                    v[it][4] * inv_rms1 * (1.0f + w1.x),
                    v[it][5] * inv_rms1 * (1.0f + w1.y),
                    v[it][6] * inv_rms1 * (1.0f + w1.z),
                    v[it][7] * inv_rms1 * (1.0f + w1.w)
                };
                wave_sub4_store_act_block<USE_FP8>(nv, q_row + blk, sub4);
            }
        }
        return;
    }

    // Generic fallback for non-6656 dimensions
    float ss0 = 0.0f;
    for (int i = tid; i < dim; i += BLOCK_SIZE) {
        const float v = bf16_bits_to_f32(row[i]);
        dst[i] = v;
        ss0 += v * v;
    }
    const float inv_rms0 = rsqrtf(block_reduce_sum_f32<BLOCK_SIZE>(ss0) / static_cast<float>(dim) + eps);
    float ss1 = 0.0f;
    for (int i = tid; i < dim; i += BLOCK_SIZE) {
        const float n = dst[i] * inv_rms0;
        dst[i] = n;
        uint32_t bits = 0;
        std::memcpy(&bits, &n, 4);
        __scoped_atomic_store_n(reinterpret_cast<uint32_t*>(peer_inbox) + i, bits, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        ss1 += n * n;
    }
    if (b == 0 && tid == 0) {
        __scoped_atomic_store_n(peer_pos0, *d_pos0, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    __syncthreads();
    if (tid == 0) {
        __scoped_atomic_store_n(&peer_flags[b], seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
    const float inv_rms1 = rsqrtf(block_reduce_sum_f32<BLOCK_SIZE>(ss1) / static_cast<float>(dim) + eps);
    for (int blk = wid; blk < n_blocks; blk += NUM_WARPS) {
        const int idx = blk * 32 + lane;
        const float val = dst[idx] * inv_rms1 * (1.0f + pre_weight[idx]);
        wave_store_act_block<USE_FP8>(val, q_row + blk, lane);
    }
}

template <int BLOCK_SIZE, bool USE_FP8>
__global__ __launch_bounds__(BLOCK_SIZE)
void muse_tp2_rank1_recv_embed_pre_norm_q8_batch_dev_kernel(
    int32_t* __restrict__ d_pos0_out,
    const float* __restrict__ pre_weight,
    float* __restrict__ x_out,
    BlockQ8* __restrict__ q8_out,
    const float* __restrict__ my_inbox0,
    const float* __restrict__ my_inbox1,
    const uint64_t* __restrict__ my_flags0,
    const uint64_t* __restrict__ my_flags1,
    const int32_t* __restrict__ my_pos0_0,
    const int32_t* __restrict__ my_pos0_1,
    const uint64_t* __restrict__ d_seq_base,
    uint64_t call_offset,
    int32_t dim,
    float eps)
{
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int wid = tid / WARP_SIZE;
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

    const uint64_t seq = (*d_seq_base) + call_offset;
    const bool use_slot1 = ((seq & 1ULL) != 0ULL);
    const float* my_inbox = (use_slot1 ? my_inbox1 : my_inbox0) + static_cast<int64_t>(b) * dim;
    const uint64_t* my_flags = use_slot1 ? my_flags1 : my_flags0;
    const int32_t* my_pos0 = use_slot1 ? my_pos0_1 : my_pos0_0;

    if (tid == 0) {
        tp2_wait_flag_ge(&my_flags[b], seq);
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
    if (b == 0 && tid == 0) {
        *d_pos0_out = __scoped_atomic_load_n(my_pos0, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    }

    float* dst = x_out + static_cast<int64_t>(b) * dim;
    const int n_blocks = dim / 32;
    BlockQ8* q_row = q8_out + static_cast<int64_t>(b) * n_blocks;

    // Zero-s_buf register-resident fast path for H=6656 (sub4 x 8-float layout)
    if (dim == 6656) {
        constexpr int N_BLKS = 6656 / 32; // 208
        constexpr int ITERS = 4;          // 4 * 64 = 256 >= 208
        const int sub4 = lane & 3;
        const int blk_base = wid * 8 + (lane >> 2);
        const float4* in_f4 = reinterpret_cast<const float4*>(my_inbox);
        float4* dst_f4 = reinterpret_cast<float4*>(dst);
        const float4* pw_f4 = reinterpret_cast<const float4*>(pre_weight);

        float v[ITERS][8];
        float ss1 = 0.0f;
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            const int blk = it * 64 + blk_base;
            if (it < 3 || blk < N_BLKS) {
                const int f4_idx = (blk * 4 + sub4) * 2;
                const float4 f0 = tp2_load_f4_sys(&in_f4[f4_idx + 0]);
                const float4 f1 = tp2_load_f4_sys(&in_f4[f4_idx + 1]);
                dst_f4[f4_idx + 0] = f0;
                dst_f4[f4_idx + 1] = f1;
                v[it][0] = f0.x; v[it][1] = f0.y; v[it][2] = f0.z; v[it][3] = f0.w;
                v[it][4] = f1.x; v[it][5] = f1.y; v[it][6] = f1.z; v[it][7] = f1.w;
                ss1 += f0.x * f0.x + f0.y * f0.y + f0.z * f0.z + f0.w * f0.w
                     + f1.x * f1.x + f1.y * f1.y + f1.z * f1.z + f1.w * f1.w;
            }
        }
        const float inv_rms1 = rsqrtf(block_reduce_sum_f32<BLOCK_SIZE>(ss1) * (1.0f / 6656.0f) + eps);
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            const int blk = it * 64 + blk_base;
            if (it < 3 || blk < N_BLKS) {
                const int f4_idx = (blk * 4 + sub4) * 2;
                const float4 w0 = pw_f4[f4_idx + 0];
                const float4 w1 = pw_f4[f4_idx + 1];
                float nv[8] = {
                    v[it][0] * inv_rms1 * (1.0f + w0.x),
                    v[it][1] * inv_rms1 * (1.0f + w0.y),
                    v[it][2] * inv_rms1 * (1.0f + w0.z),
                    v[it][3] * inv_rms1 * (1.0f + w0.w),
                    v[it][4] * inv_rms1 * (1.0f + w1.x),
                    v[it][5] * inv_rms1 * (1.0f + w1.y),
                    v[it][6] * inv_rms1 * (1.0f + w1.z),
                    v[it][7] * inv_rms1 * (1.0f + w1.w)
                };
                wave_sub4_store_act_block<USE_FP8>(nv, q_row + blk, sub4);
            }
        }
        return;
    }

    float ss1 = 0.0f;
    for (int i = tid; i < dim; i += BLOCK_SIZE) {
        const uint32_t bits = __scoped_atomic_load_n(reinterpret_cast<const uint32_t*>(my_inbox) + i, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        float n = 0.0f;
        std::memcpy(&n, &bits, 4);
        dst[i] = n;
        ss1 += n * n;
    }
    const float inv_rms1 = rsqrtf(block_reduce_sum_f32<BLOCK_SIZE>(ss1) / static_cast<float>(dim) + eps);
    for (int blk = wid; blk < n_blocks; blk += NUM_WARPS) {
        const int idx = blk * 32 + lane;
        const float val = dst[idx] * inv_rms1 * (1.0f + pre_weight[idx]);
        wave_store_act_block<USE_FP8>(val, q_row + blk, lane);
    }
}

// In-register 128-point normalized FWHT for 16-lane half-waves holding 8 contiguous floats each (0 B LDS)
__device__ __forceinline__ void wave_half16x8_fwht128_inplace(float (&nv)[8], int lane) {
    const float a0 = nv[0] + nv[1], a1 = nv[0] - nv[1];
    const float a2 = nv[2] + nv[3], a3 = nv[2] - nv[3];
    const float a4 = nv[4] + nv[5], a5 = nv[4] - nv[5];
    const float a6 = nv[6] + nv[7], a7 = nv[6] - nv[7];

    const float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    const float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;

    nv[0] = b0 + b4; nv[1] = b1 + b5; nv[2] = b2 + b6; nv[3] = b3 + b7;
    nv[4] = b0 - b4; nv[5] = b1 - b5; nv[6] = b2 - b6; nv[7] = b3 - b7;

#pragma unroll
    for (int s = 1; s <= 8; s <<= 1) {
        const float sign = (lane & s) ? -1.0f : 1.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float partner = __shfl_xor(nv[k], s, WARP_SIZE);
            nv[k] = fmaf(nv[k], sign, partner);
        }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        nv[k] *= 0.08838834764831844055f;
    }
}

template <int BLOCK_SIZE, bool USE_FP8, bool HAS_TAP, bool HAS_PRE_NORM>
__global__ __launch_bounds__(BLOCK_SIZE)
void muse_tp2_allreduce_post_norm_fused_kernel(
    float* __restrict__ residual_io,
    const float* __restrict__ in,
    const float* __restrict__ post_weight,
    const float* __restrict__ pre_weight,
    BlockQ8* __restrict__ q8_out,
    void* __restrict__ peer_inbox0,
    void* __restrict__ peer_inbox1,
    uint64_t* __restrict__ peer_flags0,
    uint64_t* __restrict__ peer_flags1,
    const void* __restrict__ my_inbox0,
    const void* __restrict__ my_inbox1,
    const uint64_t* __restrict__ my_flags0,
    const uint64_t* __restrict__ my_flags1,
    const uint64_t* __restrict__ d_seq_base,
    uint64_t call_offset,
    int32_t dim,
    float post_eps,
    float pre_eps,
    float* __restrict__ tap_out,
    int32_t tap_col_offset,
    int32_t tap_cols,
    bool rotate_fwht128 = false)
{
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int wid = tid / WARP_SIZE;
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

    const uint64_t seq = (*d_seq_base) + call_offset;
    const bool use_slot1 = ((seq & 1ULL) != 0ULL);
    void* peer_raw = use_slot1 ? peer_inbox1 : peer_inbox0;
    const void* my_raw = use_slot1 ? my_inbox1 : my_inbox0;
    uint64_t* peer_flags = use_slot1 ? peer_flags1 : peer_flags0;
    const uint64_t* my_flags = use_slot1 ? my_flags1 : my_flags0;

    float* res_row = residual_io + static_cast<int64_t>(b) * dim;
    const float* in_row = in + static_cast<int64_t>(b) * dim;
    const int32_t eff_tap_cols = (tap_cols > 0) ? tap_cols : dim;
    const int32_t eff_tap_off  = (tap_cols > 0) ? tap_col_offset : 0;
    float* tap_row = HAS_TAP ? (tap_out + static_cast<int64_t>(b) * eff_tap_cols) : nullptr;
    const int n_blocks = dim / 32;
    BlockQ8* q_row = HAS_PRE_NORM ? (q8_out + static_cast<int64_t>(b) * n_blocks) : nullptr;

    // Zero-s_buf register-resident fast path for H=6656 (sub4 x 8-float layout, LDS: 26,656 B -> 32 B)
    if (dim == 6656) {
        constexpr int N_BLKS = 6656 / 32; // 208
        constexpr int ITERS = 4;          // 4 * 64 = 256 >= 208
        const int sub4 = lane & 3;
        const int blk_base = wid * 8 + (lane >> 2);
        const float4* in_f4 = reinterpret_cast<const float4*>(in_row);
        float4* res_f4 = reinterpret_cast<float4*>(res_row);
        const float4* post_w_f4 = reinterpret_cast<const float4*>(post_weight);
        const float4* pre_w_f4 = HAS_PRE_NORM ? reinterpret_cast<const float4*>(pre_weight) : nullptr;

        // 1. Load local shard into registers & issue posted BAR1 writes to peer inbox
        float v[ITERS][8];
        if constexpr (USE_FP8) {
            uint4* peer_u4 = reinterpret_cast<uint4*>(
                static_cast<__hip_bfloat16*>(peer_raw) + static_cast<int64_t>(b) * 6656);
#pragma unroll
            for (int it = 0; it < ITERS; ++it) {
                const int blk = it * 64 + blk_base;
                if (it < 3 || blk < N_BLKS) {
                    const int idx4 = blk * 4 + sub4;
                    const float4 a = in_f4[idx4 * 2 + 0];
                    const float4 c = in_f4[idx4 * 2 + 1];
                    const __hip_bfloat16 pack[8] = {
                        __float2bfloat16(a.x), __float2bfloat16(a.y), __float2bfloat16(a.z), __float2bfloat16(a.w),
                        __float2bfloat16(c.x), __float2bfloat16(c.y), __float2bfloat16(c.z), __float2bfloat16(c.w)
                    };
                    tp2_store_b128_sys(&peer_u4[idx4], *reinterpret_cast<const uint4*>(pack));
                    // Keep rounded BF16 floats for bit-exact symmetric sum: bf16(r0)+bf16(r1) == bf16(r1)+bf16(r0)
#pragma unroll
                    for (int k = 0; k < 8; ++k) v[it][k] = __bfloat162float(pack[k]);
                }
            }
        } else {
            float4* peer_f4 = reinterpret_cast<float4*>(
                static_cast<float*>(peer_raw) + static_cast<int64_t>(b) * 6656);
#pragma unroll
            for (int it = 0; it < ITERS; ++it) {
                const int blk = it * 64 + blk_base;
                if (it < 3 || blk < N_BLKS) {
                    const int f4_idx = (blk * 4 + sub4) * 2;
                    const float4 a = in_f4[f4_idx + 0];
                    const float4 c = in_f4[f4_idx + 1];
                    tp2_store_f4_sys(&peer_f4[f4_idx + 0], a);
                    tp2_store_f4_sys(&peer_f4[f4_idx + 1], c);
                    v[it][0] = a.x; v[it][1] = a.y; v[it][2] = a.z; v[it][3] = a.w;
                    v[it][4] = c.x; v[it][5] = c.y; v[it][6] = c.z; v[it][7] = c.w;
                }
            }
        }
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        __syncthreads();
        if (tid == 0) {
            __scoped_atomic_store_n(&peer_flags[b], seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
            tp2_wait_flag_ge(&my_flags[b], seq);
        }
        __syncthreads();
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);

        // 2. Receive peer inbox & sum symmetrically into registers
        float ss_post = 0.0f;
        if constexpr (USE_FP8) {
            const uint4* my_u4 = reinterpret_cast<const uint4*>(
                static_cast<const __hip_bfloat16*>(my_raw) + static_cast<int64_t>(b) * 6656);
#pragma unroll
            for (int it = 0; it < ITERS; ++it) {
                const int blk = it * 64 + blk_base;
                if (it < 3 || blk < N_BLKS) {
                    const uint4 p = tp2_load_b128_sys(&my_u4[blk * 4 + sub4]);
                    const __hip_bfloat16* pb = reinterpret_cast<const __hip_bfloat16*>(&p);
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float s = v[it][k] + __bfloat162float(pb[k]);
                        v[it][k] = s;
                        ss_post += s * s;
                    }
                }
            }
        } else {
            const float4* my_f4 = reinterpret_cast<const float4*>(
                static_cast<const float*>(my_raw) + static_cast<int64_t>(b) * 6656);
#pragma unroll
            for (int it = 0; it < ITERS; ++it) {
                const int blk = it * 64 + blk_base;
                if (it < 3 || blk < N_BLKS) {
                    const int f4_idx = (blk * 4 + sub4) * 2;
                    const float4 p0 = tp2_load_f4_sys(&my_f4[f4_idx + 0]);
                    const float4 p1 = tp2_load_f4_sys(&my_f4[f4_idx + 1]);
                    v[it][0] += p0.x; v[it][1] += p0.y; v[it][2] += p0.z; v[it][3] += p0.w;
                    v[it][4] += p1.x; v[it][5] += p1.y; v[it][6] += p1.z; v[it][7] += p1.w;
#pragma unroll
                    for (int k = 0; k < 8; ++k) ss_post += v[it][k] * v[it][k];
                }
            }
        }
        const float inv_rms_post = rsqrtf(block_reduce_sum_f32<BLOCK_SIZE>(ss_post) * (1.0f / 6656.0f) + post_eps);

        // 3. Post-Norm + Residual Add (+ optional full or sliced tap copy)
        float ss_pre = 0.0f;
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            const int blk = it * 64 + blk_base;
            if (it < 3 || blk < N_BLKS) {
                const int f4_idx = (blk * 4 + sub4) * 2;
                const float4 r0 = res_f4[f4_idx + 0];
                const float4 r1 = res_f4[f4_idx + 1];
                const float4 w0 = post_w_f4[f4_idx + 0];
                const float4 w1 = post_w_f4[f4_idx + 1];
                const float4 o0 = make_float4(
                    r0.x + v[it][0] * inv_rms_post * (1.0f + w0.x),
                    r0.y + v[it][1] * inv_rms_post * (1.0f + w0.y),
                    r0.z + v[it][2] * inv_rms_post * (1.0f + w0.z),
                    r0.w + v[it][3] * inv_rms_post * (1.0f + w0.w));
                const float4 o1 = make_float4(
                    r1.x + v[it][4] * inv_rms_post * (1.0f + w1.x),
                    r1.y + v[it][5] * inv_rms_post * (1.0f + w1.y),
                    r1.z + v[it][6] * inv_rms_post * (1.0f + w1.z),
                    r1.w + v[it][7] * inv_rms_post * (1.0f + w1.w));
                res_f4[f4_idx + 0] = o0;
                res_f4[f4_idx + 1] = o1;
                if constexpr (HAS_TAP) {
                    const int col0 = (blk * 4 + sub4) * 8;
                    if (eff_tap_off == 0 && eff_tap_cols == 6656) {
                        float4* tap_f4 = reinterpret_cast<float4*>(tap_row);
                        tap_f4[f4_idx + 0] = o0;
                        tap_f4[f4_idx + 1] = o1;
                    } else if (col0 >= eff_tap_off && col0 + 8 <= eff_tap_off + eff_tap_cols) {
                        float4* tap_f4 = reinterpret_cast<float4*>(tap_row + (col0 - eff_tap_off));
                        tap_f4[0] = o0;
                        tap_f4[1] = o1;
                    } else {
                        const float oa[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const int c = col0 + k;
                            if (c >= eff_tap_off && c < eff_tap_off + eff_tap_cols) {
                                tap_row[c - eff_tap_off] = oa[k];
                            }
                        }
                    }
                }
                if constexpr (HAS_PRE_NORM) {
                    v[it][0] = o0.x; v[it][1] = o0.y; v[it][2] = o0.z; v[it][3] = o0.w;
                    v[it][4] = o1.x; v[it][5] = o1.y; v[it][6] = o1.z; v[it][7] = o1.w;
                    ss_pre += o0.x * o0.x + o0.y * o0.y + o0.z * o0.z + o0.w * o0.w
                            + o1.x * o1.x + o1.y * o1.y + o1.z * o1.z + o1.w * o1.w;
                }
            }
        }

        // 4. Optional Pre-Norm + Q8/FP8 quantization directly from registers (2 __shfl_xor!)
        if constexpr (HAS_PRE_NORM) {
            const float inv_rms_pre = rsqrtf(block_reduce_sum_f32<BLOCK_SIZE>(ss_pre) * (1.0f / 6656.0f) + pre_eps);
#pragma unroll
            for (int it = 0; it < ITERS; ++it) {
                const int blk = it * 64 + blk_base;
                if (it < 3 || blk < N_BLKS) {
                    const int f4_idx = (blk * 4 + sub4) * 2;
                    const float4 pw0 = pre_w_f4[f4_idx + 0];
                    const float4 pw1 = pre_w_f4[f4_idx + 1];
                    float nv[8] = {
                        v[it][0] * inv_rms_pre * (1.0f + pw0.x),
                        v[it][1] * inv_rms_pre * (1.0f + pw0.y),
                        v[it][2] * inv_rms_pre * (1.0f + pw0.z),
                        v[it][3] * inv_rms_pre * (1.0f + pw0.w),
                        v[it][4] * inv_rms_pre * (1.0f + pw1.x),
                        v[it][5] * inv_rms_pre * (1.0f + pw1.y),
                        v[it][6] * inv_rms_pre * (1.0f + pw1.z),
                        v[it][7] * inv_rms_pre * (1.0f + pw1.w)
                    };
                    if (rotate_fwht128) {
                        wave_half16x8_fwht128_inplace(nv, lane);
                    }
                    wave_sub4_store_act_block<USE_FP8>(nv, q_row + blk, sub4);
                }
            }
        }
        return;
    }

    // Generic fallback for non-6656 dimensions
    if constexpr (USE_FP8) {
        const int vec8 = dim >> 3;
        const float4* in_f4 = reinterpret_cast<const float4*>(in_row);
        uint4* peer_u4 = reinterpret_cast<uint4*>(
            static_cast<__hip_bfloat16*>(peer_raw) + static_cast<int64_t>(b) * dim);
        for (int v = tid; v < vec8; v += BLOCK_SIZE) {
            const float4 a = in_f4[v * 2 + 0];
            const float4 c = in_f4[v * 2 + 1];
            const __hip_bfloat16 pack[8] = {
                __float2bfloat16(a.x), __float2bfloat16(a.y), __float2bfloat16(a.z), __float2bfloat16(a.w),
                __float2bfloat16(c.x), __float2bfloat16(c.y), __float2bfloat16(c.z), __float2bfloat16(c.w)
            };
            tp2_store_b128_sys(&peer_u4[v], *reinterpret_cast<const uint4*>(pack));
        }
    } else {
        const int vec4 = dim >> 2;
        const float4* in_f4 = reinterpret_cast<const float4*>(in_row);
        float4* peer_f4 = reinterpret_cast<float4*>(
            static_cast<float*>(peer_raw) + static_cast<int64_t>(b) * dim);
        for (int v = tid; v < vec4; v += BLOCK_SIZE) {
            tp2_store_f4_sys(&peer_f4[v], in_f4[v]);
        }
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    __syncthreads();
    if (tid == 0) {
        __scoped_atomic_store_n(&peer_flags[b], seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        tp2_wait_flag_ge(&my_flags[b], seq);
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);

    float ss_post = 0.0f;
    for (int i = tid; i < dim; i += BLOCK_SIZE) {
        float full_v = 0.0f;
        if constexpr (USE_FP8) {
            const auto* my_u16 = reinterpret_cast<const uint16_t*>(static_cast<const __hip_bfloat16*>(my_raw) + static_cast<int64_t>(b) * dim);
            const uint16_t pb_bits = __scoped_atomic_load_n(&my_u16[i], __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            __hip_bfloat16 pb;
            std::memcpy(&pb, &pb_bits, 2);
            full_v = __bfloat162float(__float2bfloat16(in_row[i])) + __bfloat162float(pb);
        } else {
            const auto* my_u32 = reinterpret_cast<const uint32_t*>(static_cast<const float*>(my_raw) + static_cast<int64_t>(b) * dim);
            const uint32_t bits = __scoped_atomic_load_n(&my_u32[i], __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            float pf = 0.0f;
            std::memcpy(&pf, &bits, 4);
            full_v = in_row[i] + pf;
        }
        ss_post += full_v * full_v;
    }
    const float inv_rms_post = rsqrtf(block_reduce_sum_f32<BLOCK_SIZE>(ss_post) / static_cast<float>(dim) + post_eps);
    float ss_pre = 0.0f;
    for (int i = tid; i < dim; i += BLOCK_SIZE) {
        float full_v = 0.0f;
        if constexpr (USE_FP8) {
            const auto* my_u16 = reinterpret_cast<const uint16_t*>(static_cast<const __hip_bfloat16*>(my_raw) + static_cast<int64_t>(b) * dim);
            const uint16_t pb_bits = __scoped_atomic_load_n(&my_u16[i], __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            __hip_bfloat16 pb;
            std::memcpy(&pb, &pb_bits, 2);
            full_v = __bfloat162float(__float2bfloat16(in_row[i])) + __bfloat162float(pb);
        } else {
            const auto* my_u32 = reinterpret_cast<const uint32_t*>(static_cast<const float*>(my_raw) + static_cast<int64_t>(b) * dim);
            const uint32_t bits = __scoped_atomic_load_n(&my_u32[i], __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            float pf = 0.0f;
            std::memcpy(&pf, &bits, 4);
            full_v = in_row[i] + pf;
        }
        const float r = res_row[i] + full_v * inv_rms_post * (1.0f + post_weight[i]);
        res_row[i] = r;
        if constexpr (HAS_TAP) {
            if (i >= eff_tap_off && i < eff_tap_off + eff_tap_cols) {
                tap_row[i - eff_tap_off] = r;
            }
        }
        if constexpr (HAS_PRE_NORM) ss_pre += r * r;
    }
    if constexpr (HAS_PRE_NORM) {
        const float inv_rms_pre = rsqrtf(block_reduce_sum_f32<BLOCK_SIZE>(ss_pre) / static_cast<float>(dim) + pre_eps);
        if (rotate_fwht128 && (dim & 127) == 0) {
            const int n_g128 = dim >> 7;
            for (int g = wid; g < n_g128; g += NUM_WARPS) {
                float v4[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int idx = (g * 4 + r) * 32 + lane;
                    v4[r] = res_row[idx] * inv_rms_pre * (1.0f + pre_weight[idx]);
                }
                detail::wave32_fwht_inplace<128>(v4, lane);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    wave_store_act_block<USE_FP8>(v4[r], q_row + g * 4 + r, lane);
                }
            }
            return;
        }
        for (int blk = wid; blk < n_blocks; blk += NUM_WARPS) {
            const int idx = blk * 32 + lane;
            const float val = res_row[idx] * inv_rms_pre * (1.0f + pre_weight[idx]);
            wave_store_act_block<USE_FP8>(val, q_row + blk, lane);
        }
    }
}

__global__ __launch_bounds__(256)
void muse_tp2_rank1_softcap_send_logits_kernel(
    const float* __restrict__ local_logits_half,
    float* __restrict__ rank0_logits,
    uint64_t* __restrict__ rank0_logit_flags,
    const uint64_t* __restrict__ d_seq_base,
    uint64_t call_offset,
    int32_t V_half,
    int32_t B,
    float mult_over_cap,
    float softcap)
{
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t vh_vec4 = V_half >> 2;
    const int64_t total_vec4 = static_cast<int64_t>(B) * vh_vec4;
    const int64_t per_blk = (total_vec4 + TP2_LOGIT_GATHER_BLKS - 1) / TP2_LOGIT_GATHER_BLKS;
    const int64_t v_begin = static_cast<int64_t>(bid) * per_blk;
    const int64_t v_end = min(total_vec4, v_begin + per_blk);

    const float4* src_f4 = reinterpret_cast<const float4*>(local_logits_half);
    float4* dst_base_f4 = reinterpret_cast<float4*>(rank0_logits);
    const int64_t v_full_vec4 = vh_vec4 * 2;
    const uint64_t seq = (*d_seq_base) + call_offset;

    for (int64_t v = v_begin + tid; v < v_end; v += 256) {
        const int64_t b = v / vh_vec4;
        const int64_t col = v - b * vh_vec4;
        float4 x = src_f4[v];
        if (softcap > 0.0f) {
            x.x = softcap * tanhf(x.x * mult_over_cap);
            x.y = softcap * tanhf(x.y * mult_over_cap);
            x.z = softcap * tanhf(x.z * mult_over_cap);
            x.w = softcap * tanhf(x.w * mult_over_cap);
        } else {
            x.x *= mult_over_cap;
            x.y *= mult_over_cap;
            x.z *= mult_over_cap;
            x.w *= mult_over_cap;
        }
        tp2_store_f4_sys(&dst_base_f4[b * v_full_vec4 + vh_vec4 + col], x);
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    __syncthreads();
    if (tid == 0) {
        __scoped_atomic_store_n(&rank0_logit_flags[bid], seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
}

__global__ __launch_bounds__(256)
void muse_tp2_rank0_softcap_wait_logits_kernel(
    const float* __restrict__ local_logits_half,
    float* __restrict__ rank0_logits,
    const uint64_t* __restrict__ rank0_logit_flags,
    const uint64_t* __restrict__ d_seq_base,
    uint64_t call_offset,
    int32_t V_half,
    int32_t B,
    float mult_over_cap,
    float softcap)
{
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t vh_vec4 = V_half >> 2;
    const int64_t total_vec4 = static_cast<int64_t>(B) * vh_vec4;
    const int64_t per_blk = (total_vec4 + TP2_LOGIT_GATHER_BLKS - 1) / TP2_LOGIT_GATHER_BLKS;
    const int64_t v_begin = static_cast<int64_t>(bid) * per_blk;
    const int64_t v_end = min(total_vec4, v_begin + per_blk);

    const float4* src_f4 = reinterpret_cast<const float4*>(local_logits_half);
    float4* dst_base_f4 = reinterpret_cast<float4*>(rank0_logits);
    const int64_t v_full_vec4 = vh_vec4 * 2;
    const uint64_t seq = (*d_seq_base) + call_offset;

    for (int64_t v = v_begin + tid; v < v_end; v += 256) {
        const int64_t b = v / vh_vec4;
        const int64_t col = v - b * vh_vec4;
        float4 x = src_f4[v];
        if (softcap > 0.0f) {
            x.x = softcap * tanhf(x.x * mult_over_cap);
            x.y = softcap * tanhf(x.y * mult_over_cap);
            x.z = softcap * tanhf(x.z * mult_over_cap);
            x.w = softcap * tanhf(x.w * mult_over_cap);
        } else {
            x.x *= mult_over_cap;
            x.y *= mult_over_cap;
            x.z *= mult_over_cap;
            x.w *= mult_over_cap;
        }
        dst_base_f4[b * v_full_vec4 + col] = x;
    }
    if (tid == 0) {
        while (__scoped_atomic_load_n(&rank0_logit_flags[bid], __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) < seq) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
}

} // namespace

void launch_muse_tp2_bump_seq(uint64_t* d_seq_base, uint64_t delta, hipStream_t stream) {
    muse_tp2_bump_seq_kernel<<<1, 1, 0, stream>>>(d_seq_base, delta);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_muse_tp2_rank0_embed_bcast_pre_norm_q8_batch_dev(
    const uint16_t* d_table_bf16,
    const int32_t* d_token_ids,
    const int32_t* d_pos0,
    const float* d_pre_weight,
    float* d_x_out,
    BlockQ8* d_q8_out,
    const MuseTp2P2PDesc& p2p,
    uint64_t call_offset,
    int32_t dim,
    float eps,
    int32_t B,
    hipStream_t stream,
    bool use_fp8)
{
    constexpr int BLOCK_SIZE = 256;
    auto* pi0 = static_cast<float*>(p2p.peer_inbox[0]);
    auto* pi1 = static_cast<float*>(p2p.peer_inbox[1]);
    if (use_fp8) {
        muse_tp2_rank0_embed_bcast_pre_norm_q8_batch_dev_kernel<BLOCK_SIZE, true><<<B, BLOCK_SIZE, 0, stream>>>(
            d_table_bf16, d_token_ids, d_pos0, d_pre_weight, d_x_out, d_q8_out,
            pi0, pi1, p2p.peer_flags[0], p2p.peer_flags[1], p2p.peer_pos0[0], p2p.peer_pos0[1],
            p2p.d_seq_base, call_offset, dim, eps);
    } else {
        muse_tp2_rank0_embed_bcast_pre_norm_q8_batch_dev_kernel<BLOCK_SIZE, false><<<B, BLOCK_SIZE, 0, stream>>>(
            d_table_bf16, d_token_ids, d_pos0, d_pre_weight, d_x_out, d_q8_out,
            pi0, pi1, p2p.peer_flags[0], p2p.peer_flags[1], p2p.peer_pos0[0], p2p.peer_pos0[1],
            p2p.d_seq_base, call_offset, dim, eps);
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_muse_tp2_rank1_recv_embed_pre_norm_q8_batch_dev(
    int32_t* d_pos0_out,
    const float* d_pre_weight,
    float* d_x_out,
    BlockQ8* d_q8_out,
    const MuseTp2P2PDesc& p2p,
    uint64_t call_offset,
    int32_t dim,
    float eps,
    int32_t B,
    hipStream_t stream,
    bool use_fp8)
{
    constexpr int BLOCK_SIZE = 256;
    const auto* mi0 = static_cast<const float*>(p2p.my_inbox[0]);
    const auto* mi1 = static_cast<const float*>(p2p.my_inbox[1]);
    if (use_fp8) {
        muse_tp2_rank1_recv_embed_pre_norm_q8_batch_dev_kernel<BLOCK_SIZE, true><<<B, BLOCK_SIZE, 0, stream>>>(
            d_pos0_out, d_pre_weight, d_x_out, d_q8_out,
            mi0, mi1, p2p.my_flags[0], p2p.my_flags[1], p2p.my_pos0[0], p2p.my_pos0[1],
            p2p.d_seq_base, call_offset, dim, eps);
    } else {
        muse_tp2_rank1_recv_embed_pre_norm_q8_batch_dev_kernel<BLOCK_SIZE, false><<<B, BLOCK_SIZE, 0, stream>>>(
            d_pos0_out, d_pre_weight, d_x_out, d_q8_out,
            mi0, mi1, p2p.my_flags[0], p2p.my_flags[1], p2p.my_pos0[0], p2p.my_pos0[1],
            p2p.d_seq_base, call_offset, dim, eps);
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_muse_tp2_allreduce_post_norm_residual_add_batch(
    float* d_residual_io,
    const float* d_in,
    const float* d_post_weight,
    const MuseTp2P2PDesc& p2p,
    uint64_t call_offset,
    int32_t dim,
    float post_eps,
    int32_t B,
    hipStream_t stream,
    bool use_fp8,
    float* d_tap_out,
    int32_t tap_col_offset,
    int32_t tap_cols)
{
    constexpr int BLOCK_SIZE = 256;
    if (use_fp8) {
        if (d_tap_out != nullptr) {
            muse_tp2_allreduce_post_norm_fused_kernel<BLOCK_SIZE, true, true, false><<<B, BLOCK_SIZE, 0, stream>>>(
                d_residual_io, d_in, d_post_weight, nullptr, nullptr,
                p2p.peer_inbox[0], p2p.peer_inbox[1], p2p.peer_flags[0], p2p.peer_flags[1],
                p2p.my_inbox[0], p2p.my_inbox[1], p2p.my_flags[0], p2p.my_flags[1],
                p2p.d_seq_base, call_offset, dim, post_eps, 0.0f, d_tap_out, tap_col_offset, tap_cols);
        } else {
            muse_tp2_allreduce_post_norm_fused_kernel<BLOCK_SIZE, true, false, false><<<B, BLOCK_SIZE, 0, stream>>>(
                d_residual_io, d_in, d_post_weight, nullptr, nullptr,
                p2p.peer_inbox[0], p2p.peer_inbox[1], p2p.peer_flags[0], p2p.peer_flags[1],
                p2p.my_inbox[0], p2p.my_inbox[1], p2p.my_flags[0], p2p.my_flags[1],
                p2p.d_seq_base, call_offset, dim, post_eps, 0.0f, nullptr, 0, 0);
        }
    } else {
        if (d_tap_out != nullptr) {
            muse_tp2_allreduce_post_norm_fused_kernel<BLOCK_SIZE, false, true, false><<<B, BLOCK_SIZE, 0, stream>>>(
                d_residual_io, d_in, d_post_weight, nullptr, nullptr,
                p2p.peer_inbox[0], p2p.peer_inbox[1], p2p.peer_flags[0], p2p.peer_flags[1],
                p2p.my_inbox[0], p2p.my_inbox[1], p2p.my_flags[0], p2p.my_flags[1],
                p2p.d_seq_base, call_offset, dim, post_eps, 0.0f, d_tap_out, tap_col_offset, tap_cols);
        } else {
            muse_tp2_allreduce_post_norm_fused_kernel<BLOCK_SIZE, false, false, false><<<B, BLOCK_SIZE, 0, stream>>>(
                d_residual_io, d_in, d_post_weight, nullptr, nullptr,
                p2p.peer_inbox[0], p2p.peer_inbox[1], p2p.peer_flags[0], p2p.peer_flags[1],
                p2p.my_inbox[0], p2p.my_inbox[1], p2p.my_flags[0], p2p.my_flags[1],
                p2p.d_seq_base, call_offset, dim, post_eps, 0.0f, nullptr, 0, 0);
        }
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_muse_tp2_allreduce_post_norm_add_pre_norm_q8_batch(
    float* d_residual_io,
    const float* d_in,
    const float* d_post_weight,
    const float* d_pre_weight,
    BlockQ8* d_q8_out,
    const MuseTp2P2PDesc& p2p,
    uint64_t call_offset,
    int32_t dim,
    float post_eps,
    float pre_eps,
    int32_t B,
    hipStream_t stream,
    bool use_fp8,
    float* d_tap_out,
    int32_t tap_col_offset,
    int32_t tap_cols,
    bool rotate_fwht128)
{
    constexpr int BLOCK_SIZE = 256;
    if (use_fp8) {
        if (d_tap_out != nullptr) {
            muse_tp2_allreduce_post_norm_fused_kernel<BLOCK_SIZE, true, true, true><<<B, BLOCK_SIZE, 0, stream>>>(
                d_residual_io, d_in, d_post_weight, d_pre_weight, d_q8_out,
                p2p.peer_inbox[0], p2p.peer_inbox[1], p2p.peer_flags[0], p2p.peer_flags[1],
                p2p.my_inbox[0], p2p.my_inbox[1], p2p.my_flags[0], p2p.my_flags[1],
                p2p.d_seq_base, call_offset, dim, post_eps, pre_eps, d_tap_out, tap_col_offset, tap_cols, rotate_fwht128);
        } else {
            muse_tp2_allreduce_post_norm_fused_kernel<BLOCK_SIZE, true, false, true><<<B, BLOCK_SIZE, 0, stream>>>(
                d_residual_io, d_in, d_post_weight, d_pre_weight, d_q8_out,
                p2p.peer_inbox[0], p2p.peer_inbox[1], p2p.peer_flags[0], p2p.peer_flags[1],
                p2p.my_inbox[0], p2p.my_inbox[1], p2p.my_flags[0], p2p.my_flags[1],
                p2p.d_seq_base, call_offset, dim, post_eps, pre_eps, nullptr, 0, 0, rotate_fwht128);
        }
    } else {
        if (d_tap_out != nullptr) {
            muse_tp2_allreduce_post_norm_fused_kernel<BLOCK_SIZE, false, true, true><<<B, BLOCK_SIZE, 0, stream>>>(
                d_residual_io, d_in, d_post_weight, d_pre_weight, d_q8_out,
                p2p.peer_inbox[0], p2p.peer_inbox[1], p2p.peer_flags[0], p2p.peer_flags[1],
                p2p.my_inbox[0], p2p.my_inbox[1], p2p.my_flags[0], p2p.my_flags[1],
                p2p.d_seq_base, call_offset, dim, post_eps, pre_eps, d_tap_out, tap_col_offset, tap_cols, rotate_fwht128);
        } else {
            muse_tp2_allreduce_post_norm_fused_kernel<BLOCK_SIZE, false, false, true><<<B, BLOCK_SIZE, 0, stream>>>(
                d_residual_io, d_in, d_post_weight, d_pre_weight, d_q8_out,
                p2p.peer_inbox[0], p2p.peer_inbox[1], p2p.peer_flags[0], p2p.peer_flags[1],
                p2p.my_inbox[0], p2p.my_inbox[1], p2p.my_flags[0], p2p.my_flags[1],
                p2p.d_seq_base, call_offset, dim, post_eps, pre_eps, nullptr, 0, 0, rotate_fwht128);
        }
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_muse_tp2_rank1_softcap_send_logits(
    const float* d_local_logits_half,
    float* d_rank0_logits,
    uint64_t* d_rank0_logit_flags,
    const uint64_t* d_seq_base,
    uint64_t call_offset,
    int32_t V_half,
    int32_t B,
    float output_mult,
    float softcap,
    hipStream_t stream)
{
    const float mult_over_cap = (softcap > 0.0f) ? (output_mult / softcap) : output_mult;
    muse_tp2_rank1_softcap_send_logits_kernel<<<TP2_LOGIT_GATHER_BLKS, 256, 0, stream>>>(
        d_local_logits_half, d_rank0_logits, d_rank0_logit_flags,
        d_seq_base, call_offset, V_half, B, mult_over_cap, softcap);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_muse_tp2_rank0_softcap_wait_logits(
    const float* d_local_logits_half,
    float* d_rank0_logits,
    const uint64_t* d_rank0_logit_flags,
    const uint64_t* d_seq_base,
    uint64_t call_offset,
    int32_t V_half,
    int32_t B,
    float output_mult,
    float softcap,
    hipStream_t stream)
{
    const float mult_over_cap = (softcap > 0.0f) ? (output_mult / softcap) : output_mult;
    muse_tp2_rank0_softcap_wait_logits_kernel<<<TP2_LOGIT_GATHER_BLKS, 256, 0, stream>>>(
        d_local_logits_half, d_rank0_logits, d_rank0_logit_flags,
        d_seq_base, call_offset, V_half, B, mult_over_cap, softcap);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

// ============================================================================
// Zero-Atomic HIP-Graph-Safe Distributed Vocab-Parallel Top-K & Sampling
// ============================================================================
namespace {

__device__ __forceinline__ uint64_t tp2_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float tp2_rand_uniform01(uint64_t seed, uint64_t stream_id) {
    uint64_t h = tp2_splitmix64(seed ^ (stream_id * 0xD6E8FEB86659FD93ULL));
    return static_cast<float>(h >> 40) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ void tp2_insert_topk(
    float* vals, int32_t* ids, int K, float v, int32_t id)
{
    if (v < vals[K - 1] || (v == vals[K - 1] && id >= ids[K - 1])) return;
    int pos = K - 1;
    while (pos > 0 && (v > vals[pos - 1] || (v == vals[pos - 1] && id < ids[pos - 1]))) {
        vals[pos] = vals[pos - 1];
        ids[pos]  = ids[pos - 1];
        --pos;
    }
    vals[pos] = v;
    ids[pos]  = id;
}

__device__ __forceinline__ float tp2_apply_softcap(float x, float mult_over_cap, float softcap) {
    return (softcap > 0.0f) ? (softcap * tanhf(x * mult_over_cap)) : (x * mult_over_cap);
}

__device__ __forceinline__ uint64_t tp2_pack_entry(MuseTp2TopKEntry e) {
    uint64_t u = 0;
    std::memcpy(&u, &e, 8);
    return u;
}

__device__ __forceinline__ MuseTp2TopKEntry tp2_unpack_entry(uint64_t u) {
    MuseTp2TopKEntry e{};
    std::memcpy(&e, &u, 8);
    return e;
}

__global__ __launch_bounds__(256)
void muse_tp2_local_topk_stage1_kernel(
    const float* __restrict__ local_logits_half,
    MuseTp2TopKEntry* __restrict__ chunk_topk_out,
    int32_t V_half,
    int32_t vocab_offset,
    int32_t K,
    float mult_over_cap,
    float softcap,
    int32_t monotone_softcap)
{
    const int bx = blockIdx.x;
    const int b  = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int wid  = tid / WARP_SIZE;
    const int n_chunks = gridDim.x;
    const float* logits = local_logits_half + static_cast<size_t>(b) * V_half;
    const int base_out = (b * MUSE_TP2_TOPK_CHUNKS + bx) * MUSE_TP2_TOPK_MAX_K;

    if (K == 1) {
        float bv = -INFINITY;
        int32_t bi = 0x7FFFFFFF;
        const int stride = n_chunks * 256;
        for (int i = bx * 256 + tid; i < V_half; i += stride) {
            const float raw = logits[i];
            const float v = monotone_softcap ? raw : tp2_apply_softcap(raw, mult_over_cap, softcap);
            const int32_t gi = i + vocab_offset;
            if (v > bv || (v == bv && gi < bi)) {
                bv = v;
                bi = gi;
            }
        }
#pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, WARP_SIZE);
            const int32_t oi = __shfl_xor(bi, off, WARP_SIZE);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        __shared__ float s_wv[8];
        __shared__ int32_t s_wi[8];
        if (lane == 0) {
            s_wv[wid] = bv;
            s_wi[wid] = bi;
        }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_wv[lane] : -INFINITY;
            int32_t id = (lane < 8) ? s_wi[lane] : 0x7FFFFFFF;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor(v, off, WARP_SIZE);
                const int32_t oi = __shfl_xor(id, off, WARP_SIZE);
                if (ov > v || (ov == v && oi < id)) {
                    v = ov;
                    id = oi;
                }
            }
            if (lane == 0) {
                if (monotone_softcap && v > -INFINITY) {
                    v = tp2_apply_softcap(v, mult_over_cap, softcap);
                }
                chunk_topk_out[base_out] = {v, id};
            }
        }
        return;
    }

    // General Top-K (2 <= K <= 64): scalar top-4 per thread -> LDS -> block merge
    float tv0 = -INFINITY, tv1 = -INFINITY, tv2 = -INFINITY, tv3 = -INFINITY;
    int32_t ti0 = 0x7FFFFFFF, ti1 = 0x7FFFFFFF, ti2 = 0x7FFFFFFF, ti3 = 0x7FFFFFFF;
    const int stride = n_chunks * 256;
    for (int i = bx * 256 + tid; i < V_half; i += stride) {
        const float raw = logits[i];
        const float v = monotone_softcap ? raw : tp2_apply_softcap(raw, mult_over_cap, softcap);
        const int32_t gi = i + vocab_offset;
        if (v > tv3 || (v == tv3 && gi < ti3)) {
            if (v > tv0 || (v == tv0 && gi < ti0)) {
                tv3 = tv2; ti3 = ti2; tv2 = tv1; ti2 = ti1; tv1 = tv0; ti1 = ti0; tv0 = v; ti0 = gi;
            } else if (v > tv1 || (v == tv1 && gi < ti1)) {
                tv3 = tv2; ti3 = ti2; tv2 = tv1; ti2 = ti1; tv1 = v; ti1 = gi;
            } else if (v > tv2 || (v == tv2 && gi < ti2)) {
                tv3 = tv2; ti3 = ti2; tv2 = v; ti2 = gi;
            } else {
                tv3 = v; ti3 = gi;
            }
        }
    }

    __shared__ float s_tv[256 * 4];
    __shared__ int32_t s_ti[256 * 4];
    __shared__ float s_bv[MUSE_TP2_TOPK_MAX_K];
    __shared__ int32_t s_bi[MUSE_TP2_TOPK_MAX_K];
    s_tv[tid * 4 + 0] = tv0; s_ti[tid * 4 + 0] = ti0;
    s_tv[tid * 4 + 1] = tv1; s_ti[tid * 4 + 1] = ti1;
    s_tv[tid * 4 + 2] = tv2; s_ti[tid * 4 + 2] = ti2;
    s_tv[tid * 4 + 3] = tv3; s_ti[tid * 4 + 3] = ti3;
    __syncthreads();

    if (tid == 0) {
        for (int k = 0; k < K; ++k) {
            s_bv[k] = -INFINITY;
            s_bi[k] = 0x7FFFFFFF;
        }
        for (int i = 0; i < 1024; ++i) {
            if (s_tv[i] > -INFINITY) {
                tp2_insert_topk(s_bv, s_bi, K, s_tv[i], s_ti[i]);
            }
        }
        for (int k = 0; k < K; ++k) {
            float v = s_bv[k];
            if (monotone_softcap && v > -INFINITY) {
                v = tp2_apply_softcap(v, mult_over_cap, softcap);
            }
            chunk_topk_out[base_out + k] = {v, s_bi[k]};
        }
    }
}

__global__ __launch_bounds__(32)
void muse_tp2_rank1_merge_send_topk_kernel(
    const MuseTp2TopKEntry* __restrict__ chunk_topk_r1,
    MuseTp2TopKEntry* __restrict__ rank0_inbox0,
    MuseTp2TopKEntry* __restrict__ rank0_inbox1,
    uint64_t* __restrict__ rank0_flags0,
    uint64_t* __restrict__ rank0_flags1,
    const uint64_t* __restrict__ d_seq_base,
    uint64_t call_offset,
    int32_t K)
{
    const int b = blockIdx.x;
    const int lane = threadIdx.x;
    const uint64_t seq = (*d_seq_base) + call_offset;
    const bool use_slot1 = ((seq & 1ULL) != 0ULL);
    MuseTp2TopKEntry* inbox = (use_slot1 ? rank0_inbox1 : rank0_inbox0) + b * MUSE_TP2_TOPK_MAX_K;
    uint64_t* flags = use_slot1 ? rank0_flags1 : rank0_flags0;

    if (K == 1) {
        const MuseTp2TopKEntry e = chunk_topk_r1[(b * MUSE_TP2_TOPK_CHUNKS + lane) * MUSE_TP2_TOPK_MAX_K];
        float bv = e.val;
        int32_t bi = e.idx;
#pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, WARP_SIZE);
            const int32_t oi = __shfl_xor(bi, off, WARP_SIZE);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            const uint64_t pk = tp2_pack_entry({bv, bi});
            __scoped_atomic_store_n(reinterpret_cast<uint64_t*>(inbox), pk, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
            __scoped_atomic_store_n(&flags[b], seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        }
        return;
    }

    __shared__ float s_bv[MUSE_TP2_TOPK_MAX_K];
    __shared__ int32_t s_bi[MUSE_TP2_TOPK_MAX_K];
    if (lane == 0) {
        for (int k = 0; k < K; ++k) {
            s_bv[k] = -INFINITY;
            s_bi[k] = 0x7FFFFFFF;
        }
        for (int c = 0; c < MUSE_TP2_TOPK_CHUNKS; ++c) {
            const int base = (b * MUSE_TP2_TOPK_CHUNKS + c) * MUSE_TP2_TOPK_MAX_K;
            for (int k = 0; k < K; ++k) {
                const MuseTp2TopKEntry ce = chunk_topk_r1[base + k];
                if (ce.val > -INFINITY) {
                    tp2_insert_topk(s_bv, s_bi, K, ce.val, ce.idx);
                }
            }
        }
    }
    __syncwarp();
    for (int k = lane; k < K; k += WARP_SIZE) {
        const uint64_t pk = tp2_pack_entry({s_bv[k], s_bi[k]});
        __scoped_atomic_store_n(reinterpret_cast<uint64_t*>(inbox) + k, pk, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    __syncwarp();
    if (lane == 0) {
        __scoped_atomic_store_n(&flags[b], seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
}

__global__ __launch_bounds__(32)
void muse_tp2_rank0_merge_wait_topk_kernel(
    const MuseTp2TopKEntry* __restrict__ chunk_topk_r0,
    MuseTp2TopKEntry* __restrict__ merged_topk_out,
    const MuseTp2TopKEntry* __restrict__ rank0_inbox0,
    const MuseTp2TopKEntry* __restrict__ rank0_inbox1,
    const uint64_t* __restrict__ rank0_flags0,
    const uint64_t* __restrict__ rank0_flags1,
    const uint64_t* __restrict__ d_seq_base,
    uint64_t call_offset,
    int32_t K)
{
    const int b = blockIdx.x;
    const int lane = threadIdx.x;
    const uint64_t seq = (*d_seq_base) + call_offset;
    const bool use_slot1 = ((seq & 1ULL) != 0ULL);
    const MuseTp2TopKEntry* inbox = (use_slot1 ? rank0_inbox1 : rank0_inbox0) + b * MUSE_TP2_TOPK_MAX_K;
    const uint64_t* flags = use_slot1 ? rank0_flags1 : rank0_flags0;
    MuseTp2TopKEntry* dst = merged_topk_out + b * MUSE_TP2_TOPK_MAX_K;

    if (K == 1) {
        const MuseTp2TopKEntry e = chunk_topk_r0[(b * MUSE_TP2_TOPK_CHUNKS + lane) * MUSE_TP2_TOPK_MAX_K];
        float bv = e.val;
        int32_t bi = e.idx;
#pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, WARP_SIZE);
            const int32_t oi = __shfl_xor(bi, off, WARP_SIZE);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            tp2_wait_flag_ge(&flags[b], seq);
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            const uint64_t pk = __scoped_atomic_load_n(reinterpret_cast<const uint64_t*>(inbox), __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            const MuseTp2TopKEntry r1 = tp2_unpack_entry(pk);
            if (r1.val > bv || (r1.val == bv && r1.idx < bi)) {
                bv = r1.val;
                bi = r1.idx;
            }
            dst[0] = {bv, bi};
        }
        return;
    }

    __shared__ float s_bv[MUSE_TP2_TOPK_MAX_K];
    __shared__ int32_t s_bi[MUSE_TP2_TOPK_MAX_K];
    if (lane == 0) {
        for (int k = 0; k < K; ++k) {
            s_bv[k] = -INFINITY;
            s_bi[k] = 0x7FFFFFFF;
        }
        // Overlap Rank 0 local merge with Rank 1 PCIe transfer
        for (int c = 0; c < MUSE_TP2_TOPK_CHUNKS; ++c) {
            const int base = (b * MUSE_TP2_TOPK_CHUNKS + c) * MUSE_TP2_TOPK_MAX_K;
            for (int k = 0; k < K; ++k) {
                const MuseTp2TopKEntry ce = chunk_topk_r0[base + k];
                if (ce.val > -INFINITY) {
                    tp2_insert_topk(s_bv, s_bi, K, ce.val, ce.idx);
                }
            }
        }
        tp2_wait_flag_ge(&flags[b], seq);
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        for (int k = 0; k < K; ++k) {
            const uint64_t pk = __scoped_atomic_load_n(reinterpret_cast<const uint64_t*>(inbox) + k, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            const MuseTp2TopKEntry r1 = tp2_unpack_entry(pk);
            if (r1.val > -INFINITY) {
                tp2_insert_topk(s_bv, s_bi, K, r1.val, r1.idx);
            }
        }
    }
    __syncwarp();
    for (int k = lane; k < K; k += WARP_SIZE) {
        dst[k] = {s_bv[k], s_bi[k]};
    }
}

__device__ __forceinline__ int tp2_filter_and_softmax_topk(
    const MuseTp2TopKEntry* row,
    int K,
    float temperature,
    float top_p,
    float min_p,
    float* probs_out,
    bool compute_entropy,
    float& out_norm_entropy)
{
    const float inv_t = 1.0f / fmaxf(temperature, 1e-6f);
    const float max_l = row[0].val;
    const float min_l_thresh = (min_p > 0.0f) ? (max_l + temperature * logf(min_p)) : -INFINITY;
    float sum_exp = 0.0f;
    for (int k = 0; k < K; ++k) {
        const float lv = row[k].val;
        const bool keep = (k == 0) || (lv >= min_l_thresh);
        const float e = (keep && lv > -INFINITY) ? expf((lv - max_l) * inv_t) : 0.0f;
        probs_out[k] = e;
        sum_exp += e;
    }
    if (sum_exp <= 1e-20f) {
        probs_out[0] = 1.0f;
        for (int k = 1; k < K; ++k) probs_out[k] = 0.0f;
        if (compute_entropy) out_norm_entropy = 0.0f;
        return 1;
    }
    const float inv_sum = 1.0f / sum_exp;
    for (int k = 0; k < K; ++k) probs_out[k] *= inv_sum;

    int eff_k = K;
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        eff_k = 1;
        for (int k = 0; k < K; ++k) {
            cum += probs_out[k];
            eff_k = k + 1;
            if (cum >= top_p) break;
        }
        float nsum = 0.0f;
        for (int k = 0; k < eff_k; ++k) nsum += probs_out[k];
        if (nsum > 1e-20f) {
            const float inv_n = 1.0f / nsum;
            for (int k = 0; k < eff_k; ++k) probs_out[k] *= inv_n;
        } else {
            probs_out[0] = 1.0f;
            eff_k = 1;
        }
        for (int k = eff_k; k < K; ++k) probs_out[k] = 0.0f;
    }
    if (compute_entropy) {
        if (eff_k <= 1) {
            out_norm_entropy = 0.0f;
        } else {
            float ent = 0.0f;
            for (int k = 0; k < eff_k; ++k) {
                const float p = probs_out[k];
                if (p > 1e-12f) ent -= p * logf(p);
            }
            out_norm_entropy = fminf(1.0f, fmaxf(0.0f, ent / logf(static_cast<float>(eff_k))));
        }
    }
    return eff_k;
}

__device__ __forceinline__ int tp2_sample_categorical(const float* probs, int eff_k, float u) {
    float cum = 0.0f;
    for (int k = 0; k < eff_k; ++k) {
        cum += probs[k];
        if (u < cum) return k;
    }
    return eff_k - 1;
}

__global__ __launch_bounds__(1)
void muse_tp2_sample_from_merged_topk_kernel(
    const MuseTp2TopKEntry* __restrict__ merged_topk,
    const int32_t* __restrict__ draft_toks,
    const float* __restrict__ draft_probs,
    int32_t D,
    int32_t K,
    float temperature,
    float top_p,
    float min_p,
    float ears_alpha,
    uint64_t step_seed,
    int32_t* __restrict__ out_accepted,
    int32_t* __restrict__ out_matched,
    float* __restrict__ out_prob)
{
    if (D == 0) {
        if (temperature <= 0.0f) {
            out_accepted[0] = merged_topk[0].idx;
            if (out_prob != nullptr) out_prob[0] = 1.0f;
            return;
        }
        __shared__ float probs[MUSE_TP2_TOPK_MAX_K];
        float unused_ent = 0.0f;
        const int eff_k = tp2_filter_and_softmax_topk(merged_topk, K, temperature, top_p, min_p, probs, false, unused_ent);
        const float u = tp2_rand_uniform01(step_seed, 0ULL);
        const int picked = tp2_sample_categorical(probs, eff_k, u);
        out_accepted[0] = merged_topk[picked].idx;
        if (out_prob != nullptr) out_prob[0] = probs[picked];
        return;
    }

    if (temperature <= 0.0f) {
        int32_t matched = 0;
        for (int32_t j = 0; j < D; ++j) {
            const int32_t pred = merged_topk[j * MUSE_TP2_TOPK_MAX_K].idx;
            out_accepted[j] = pred;
            if (pred == draft_toks[j]) {
                ++matched;
            } else {
                out_matched[0] = matched;
                return;
            }
        }
        out_accepted[D] = merged_topk[D * MUSE_TP2_TOPK_MAX_K].idx;
        out_matched[0] = D;
        return;
    }

    __shared__ float q_probs[MUSE_TP2_TOPK_MAX_K];
    int32_t matched = 0;
    for (int32_t j = 0; j < D; ++j) {
        const MuseTp2TopKEntry* row = merged_topk + j * MUSE_TP2_TOPK_MAX_K;
        float norm_ent = 0.0f;
        const int eff_k = tp2_filter_and_softmax_topk(
            row, K, temperature, top_p, min_p, q_probs, ears_alpha > 0.0f, norm_ent);
        const int32_t x_j = draft_toks[j];
        int match_pos = -1;
        float q_x = 0.0f;
        for (int k = 0; k < eff_k; ++k) {
            if (row[k].idx == x_j) {
                match_pos = k;
                q_x = q_probs[k];
                break;
            }
        }
        const float p_x = (draft_probs != nullptr) ? fmaxf(draft_probs[j], 1e-12f) : 1.0f;
        float accept_ratio = q_x / p_x;
        if (ears_alpha > 0.0f && q_x > 0.0f) {
            accept_ratio *= (1.0f + ears_alpha * norm_ent * 4.0f);
        }
        accept_ratio = fminf(1.0f, fmaxf(0.0f, accept_ratio));
        const float u_acc = tp2_rand_uniform01(step_seed, static_cast<uint64_t>(2 * j + 1));
        if (u_acc < accept_ratio) {
            out_accepted[j] = x_j;
            ++matched;
        } else {
            float res_sum = 0.0f;
            for (int k = 0; k < eff_k; ++k) {
                if (k == match_pos) {
                    q_probs[k] = fmaxf(0.0f, q_probs[k] - p_x);
                }
                res_sum += q_probs[k];
            }
            if (res_sum > 1e-12f) {
                const float inv_r = 1.0f / res_sum;
                for (int k = 0; k < eff_k; ++k) q_probs[k] *= inv_r;
            } else {
                float unused_ent = 0.0f;
                (void)tp2_filter_and_softmax_topk(row, K, temperature, top_p, min_p, q_probs, false, unused_ent);
            }
            const float u_res = tp2_rand_uniform01(step_seed, static_cast<uint64_t>(2 * j + 2));
            const int picked = tp2_sample_categorical(q_probs, eff_k, u_res);
            out_accepted[j] = row[picked].idx;
            out_matched[0] = matched;
            return;
        }
    }
    const MuseTp2TopKEntry* bonus_row = merged_topk + D * MUSE_TP2_TOPK_MAX_K;
    float unused_ent = 0.0f;
    const int eff_k = tp2_filter_and_softmax_topk(bonus_row, K, temperature, top_p, min_p, q_probs, false, unused_ent);
    const float u_bonus = tp2_rand_uniform01(step_seed, static_cast<uint64_t>(2 * D + 3));
    const int picked = tp2_sample_categorical(q_probs, eff_k, u_bonus);
    out_accepted[D] = bonus_row[picked].idx;
    out_matched[0] = D;
}

} // namespace

void launch_muse_tp2_local_topk_stage1(
    const float* d_local_logits_half,
    MuseTp2TopKEntry* d_chunk_topk_out,
    int32_t V_half,
    int32_t vocab_offset,
    int32_t B,
    int32_t K,
    float output_mult,
    float softcap,
    hipStream_t stream)
{
    const float mult_over_cap = (softcap > 0.0f) ? (output_mult / softcap) : output_mult;
    const int32_t monotone = (output_mult > 0.0f) ? 1 : 0;
    const dim3 grid(MUSE_TP2_TOPK_CHUNKS, B, 1);
    muse_tp2_local_topk_stage1_kernel<<<grid, 256, 0, stream>>>(
        d_local_logits_half, d_chunk_topk_out, V_half, vocab_offset, K, mult_over_cap, softcap, monotone);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_muse_tp2_rank1_merge_send_topk(
    const MuseTp2TopKEntry* d_chunk_topk_r1,
    const MuseTp2TopKP2PDesc& p2p,
    uint64_t call_offset,
    int32_t B,
    int32_t K,
    hipStream_t stream)
{
    muse_tp2_rank1_merge_send_topk_kernel<<<B, 32, 0, stream>>>(
        d_chunk_topk_r1, p2p.rank0_inbox[0], p2p.rank0_inbox[1],
        p2p.rank0_flags[0], p2p.rank0_flags[1], p2p.d_seq_base, call_offset, K);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_muse_tp2_rank0_merge_wait_topk(
    const MuseTp2TopKEntry* d_chunk_topk_r0,
    MuseTp2TopKEntry* d_merged_topk_out,
    const MuseTp2TopKP2PDesc& p2p,
    uint64_t call_offset,
    int32_t B,
    int32_t K,
    hipStream_t stream)
{
    muse_tp2_rank0_merge_wait_topk_kernel<<<B, 32, 0, stream>>>(
        d_chunk_topk_r0, d_merged_topk_out, p2p.rank0_inbox[0], p2p.rank0_inbox[1],
        p2p.rank0_flags[0], p2p.rank0_flags[1], p2p.d_seq_base, call_offset, K);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_muse_tp2_sample_from_merged_topk(
    const MuseTp2TopKEntry* d_merged_topk,
    const int32_t* d_draft_toks,
    const float* d_draft_probs,
    int32_t D,
    int32_t K,
    const runtime::SamplingConfig& cfg,
    uint64_t step_seed,
    int32_t* d_out_accepted,
    int32_t* d_out_matched,
    float* d_out_prob,
    hipStream_t stream)
{
    muse_tp2_sample_from_merged_topk_kernel<<<1, 1, 0, stream>>>(
        d_merged_topk, d_draft_toks, d_draft_probs, D, K,
        cfg.temperature, cfg.top_p, cfg.min_p, cfg.ears_alpha, step_seed,
        d_out_accepted, d_out_matched, d_out_prob);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

// ============================================================================
// Native FP8 E4M3FN Full/Global KV Cache Kernels (128B-aligned uint8_t KV + float2 scale)
// ============================================================================
namespace {

__global__ void muse_qk_norm_rope_kv_store_fp8_batch_dev_kernel(
    float* __restrict__ q_io,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    float2* __restrict__ kv_scale_fp8,
    const int32_t* __restrict__ d_pos0,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t cache_capacity,
    int32_t is_swa,
    int32_t apply_rope,
    float rope_theta,
    float qk_scale_factor,
    float eps)
{
    const int head_idx = blockIdx.x;
    const int b = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    const int32_t pos = d_pos0[0] + b;
    const int half_dim = head_dim >> 1; // 64

    if (head_idx < n_q_heads) {
        float* q_ptr = q_io + (static_cast<int64_t>(b) * n_q_heads + head_idx) * head_dim;
        float vals[4];
        vals[0] = q_ptr[lane];
        vals[1] = q_ptr[lane + 32];
        vals[2] = q_ptr[lane + half_dim];
        vals[3] = q_ptr[lane + 32 + half_dim];
        const float ss = vals[0] * vals[0] + vals[1] * vals[1] + vals[2] * vals[2] + vals[3] * vals[3];
        const float inv_rms = rsqrtf(warp_reduce_sum_f32(ss) / static_cast<float>(head_dim) + eps) * qk_scale_factor;
        vals[0] *= inv_rms;
        vals[1] *= inv_rms;
        vals[2] *= inv_rms;
        vals[3] *= inv_rms;

        if (apply_rope) {
            const float fpos = static_cast<float>(pos);
            const float inv_dim = 1.0f / static_cast<float>(head_dim);
            {
                const float angle = fpos * powf(rope_theta, -2.0f * static_cast<float>(lane) * inv_dim);
                float s, c;
                sincosf(angle, &s, &c);
                const float x0 = vals[0], x1 = vals[2];
                vals[0] = x0 * c - x1 * s;
                vals[2] = x1 * c + x0 * s;
            }
            {
                const float angle = fpos * powf(rope_theta, -2.0f * static_cast<float>(lane + 32) * inv_dim);
                float s, c;
                sincosf(angle, &s, &c);
                const float x0 = vals[1], x1 = vals[3];
                vals[1] = x0 * c - x1 * s;
                vals[3] = x1 * c + x0 * s;
            }
        }
        q_ptr[lane] = vals[0];
        q_ptr[lane + 32] = vals[1];
        q_ptr[lane + half_dim] = vals[2];
        q_ptr[lane + 32 + half_dim] = vals[3];
        return;
    }

    const int kv_h = head_idx - n_q_heads;
    if (kv_h >= n_kv_heads) return;

    const float* k_ptr = k_in + (static_cast<int64_t>(b) * n_kv_heads + kv_h) * head_dim;
    const float* v_ptr = v_in + (static_cast<int64_t>(b) * n_kv_heads + kv_h) * head_dim;
    const int32_t slot = is_swa ? (pos % cache_capacity) : pos;
    const int64_t head_slot = static_cast<int64_t>(slot) * n_kv_heads + kv_h;
    const int64_t cache_off = head_slot * head_dim;

    if (!apply_rope) {
        // Fast zero-LDS NoPE path (all 13 Full-Attention layers, head_dim=128 -> float4 per lane)
        const int d0 = lane * 4;
        const float4 kv4 = *reinterpret_cast<const float4*>(k_ptr + d0);
        const float4 vv4 = *reinterpret_cast<const float4*>(v_ptr + d0);
        const float ss = kv4.x * kv4.x + kv4.y * kv4.y + kv4.z * kv4.z + kv4.w * kv4.w;
        const float inv_rms = rsqrtf(warp_reduce_sum_f32(ss) * (1.0f / 128.0f) + eps);
        const float k0 = kv4.x * inv_rms, k1 = kv4.y * inv_rms, k2 = kv4.z * inv_rms, k3 = kv4.w * inv_rms;

        const float k_amax = warp_reduce_max_f32(fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3))));
        const float v_amax = warp_reduce_max_f32(fmaxf(fmaxf(fabsf(vv4.x), fabsf(vv4.y)), fmaxf(fabsf(vv4.z), fabsf(vv4.w))));
        const float inv_k = (k_amax > 0.0f) ? (448.0f / k_amax) : 0.0f;
        const float inv_v = (v_amax > 0.0f) ? (448.0f / v_amax) : 0.0f;

        if (lane == 0) {
            kv_scale_fp8[head_slot] = make_float2(k_amax * (1.0f / 448.0f), v_amax * (1.0f / 448.0f));
        }
        reinterpret_cast<uint32_t*>(k_cache_fp8 + cache_off)[lane] =
            detail::pack_fp8x4_e4m3(k0 * inv_k, k1 * inv_k, k2 * inv_k, k3 * inv_k);
        reinterpret_cast<uint32_t*>(v_cache_fp8 + cache_off)[lane] =
            detail::pack_fp8x4_e4m3(vv4.x * inv_v, vv4.y * inv_v, vv4.z * inv_v, vv4.w * inv_v);
        return;
    }

    __shared__ float s_k[128];
    float vals[4];
    vals[0] = k_ptr[lane];
    vals[1] = k_ptr[lane + 32];
    vals[2] = k_ptr[lane + half_dim];
    vals[3] = k_ptr[lane + 32 + half_dim];
    const float ss = vals[0] * vals[0] + vals[1] * vals[1] + vals[2] * vals[2] + vals[3] * vals[3];
    const float inv_rms = rsqrtf(warp_reduce_sum_f32(ss) / static_cast<float>(head_dim) + eps);
    vals[0] *= inv_rms; vals[1] *= inv_rms; vals[2] *= inv_rms; vals[3] *= inv_rms;

    const float fpos = static_cast<float>(pos);
    const float inv_dim = 1.0f / static_cast<float>(head_dim);
    {
        const float angle = fpos * powf(rope_theta, -2.0f * static_cast<float>(lane) * inv_dim);
        float s, c; sincosf(angle, &s, &c);
        const float x0 = vals[0], x1 = vals[2];
        vals[0] = x0 * c - x1 * s; vals[2] = x1 * c + x0 * s;
    }
    {
        const float angle = fpos * powf(rope_theta, -2.0f * static_cast<float>(lane + 32) * inv_dim);
        float s, c; sincosf(angle, &s, &c);
        const float x0 = vals[1], x1 = vals[3];
        vals[1] = x0 * c - x1 * s; vals[3] = x1 * c + x0 * s;
    }
    s_k[lane] = vals[0];
    s_k[lane + 32] = vals[1];
    s_k[lane + half_dim] = vals[2];
    s_k[lane + 32 + half_dim] = vals[3];
    __syncthreads();

    const int d0 = lane * 4;
    const float k0 = s_k[d0], k1 = s_k[d0 + 1], k2 = s_k[d0 + 2], k3 = s_k[d0 + 3];
    const float4 vv4 = *reinterpret_cast<const float4*>(v_ptr + d0);
    const float k_amax = warp_reduce_max_f32(fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3))));
    const float v_amax = warp_reduce_max_f32(fmaxf(fmaxf(fabsf(vv4.x), fabsf(vv4.y)), fmaxf(fabsf(vv4.z), fabsf(vv4.w))));
    const float inv_k = (k_amax > 0.0f) ? (448.0f / k_amax) : 0.0f;
    const float inv_v = (v_amax > 0.0f) ? (448.0f / v_amax) : 0.0f;
    if (lane == 0) {
        kv_scale_fp8[head_slot] = make_float2(k_amax * (1.0f / 448.0f), v_amax * (1.0f / 448.0f));
    }
    reinterpret_cast<uint32_t*>(k_cache_fp8 + cache_off)[lane] =
        detail::pack_fp8x4_e4m3(k0 * inv_k, k1 * inv_k, k2 * inv_k, k3 * inv_k);
    reinterpret_cast<uint32_t*>(v_cache_fp8 + cache_off)[lane] =
        detail::pack_fp8x4_e4m3(vv4.x * inv_v, vv4.y * inv_v, vv4.z * inv_v, vv4.w * inv_v);
}

__global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
void muse_gqa16_splitk_stage1_fp8kv_kernel(
    const float* __restrict__ q_base,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float2* __restrict__ kv_scale_fp8,
    float* __restrict__ split_o_base,
    float2* __restrict__ split_ml_base,
    const int32_t* __restrict__ d_pos0,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    float attn_scale,
    int32_t num_splits)
{
    constexpr int HEAD_DIM = 128;
    constexpr int BK = 16;
    constexpr float LOG2E = 1.44269504088896340736f;

    __shared__ uint8_t smem_k[BK][HEAD_DIM];
    __shared__ uint8_t smem_v[BK][HEAD_DIM];
    __shared__ float2  smem_sc[BK];

    const int b    = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int s    = blockIdx.z;
    const int tid  = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const int h0 = kv_h * 16 + warp_id;
    const int h1 = h0 + 8;

    const int32_t seq_len = d_pos0[0] + b + 1;
    const int32_t num_tiles = (seq_len + BK - 1) / BK;
    const int32_t tiles_per_split = (num_tiles + num_splits - 1) / num_splits;
    const int32_t t_start = s * tiles_per_split * BK;

    const size_t ml_idx0 = (static_cast<size_t>(b) * n_q_heads + h0) * num_splits + s;
    const size_t ml_idx1 = (static_cast<size_t>(b) * n_q_heads + h1) * num_splits + s;

    if (t_start >= seq_len) {
        if (lane == 0) {
            split_ml_base[ml_idx0] = make_float2(-1e30f, 0.0f);
            split_ml_base[ml_idx1] = make_float2(-1e30f, 0.0f);
        }
        return;
    }

    const int32_t t_end = min(seq_len, t_start + tiles_per_split * BK);
    const int d0 = lane * 4;
    const float scale_log2e = attn_scale * LOG2E;
    const size_t q_batch_stride = static_cast<size_t>(n_q_heads) * HEAD_DIM;
    const float4 q0v = *reinterpret_cast<const float4*>(q_base + static_cast<size_t>(b) * q_batch_stride + static_cast<size_t>(h0) * HEAD_DIM + d0);
    const float4 q1v = *reinterpret_cast<const float4*>(q_base + static_cast<size_t>(b) * q_batch_stride + static_cast<size_t>(h1) * HEAD_DIM + d0);
    const float q0_0 = q0v.x * scale_log2e, q0_1 = q0v.y * scale_log2e, q0_2 = q0v.z * scale_log2e, q0_3 = q0v.w * scale_log2e;
    const float q1_0 = q1v.x * scale_log2e, q1_1 = q1v.y * scale_log2e, q1_2 = q1v.z * scale_log2e, q1_3 = q1v.w * scale_log2e;

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;

    const int load_r = tid >> 4; // 0..15
    const int load_c = tid & 15; // 0..15 (16 uint2s = 128 FP8 bytes)

    for (int32_t t_base = t_start; t_base < t_end; t_base += BK) {
        const int tile_k = min(BK, t_end - t_base);
        if (load_r < tile_k) {
            const int64_t head_slot = static_cast<int64_t>(t_base + load_r) * n_kv_heads + kv_h;
            const int64_t byte_off = head_slot * HEAD_DIM;
            reinterpret_cast<uint2*>(smem_k[load_r])[load_c] =
                reinterpret_cast<const uint2*>(k_cache_fp8 + byte_off)[load_c];
            reinterpret_cast<uint2*>(smem_v[load_r])[load_c] =
                reinterpret_cast<const uint2*>(v_cache_fp8 + byte_off)[load_c];
            if (load_c == 0) {
                smem_sc[load_r] = kv_scale_fp8[head_slot];
            }
        }
        __syncthreads();

        float sc0[BK], sc1[BK];
        float mt0 = -1e30f, mt1 = -1e30f;
        for (int j = 0; j < tile_k; ++j) {
            const uint32_t ku = *reinterpret_cast<const uint32_t*>(&smem_k[j][d0]);
            const float4 kf = detail::unpack_fp8x4_e4m3(ku);
            const float k_sc = smem_sc[j].x;
            float dot0 = q0_0 * kf.x + q0_1 * kf.y + q0_2 * kf.z + q0_3 * kf.w;
            float dot1 = q1_0 * kf.x + q1_1 * kf.y + q1_2 * kf.z + q1_3 * kf.w;
            dot0 = warp_reduce_sum_f32(dot0) * k_sc;
            dot1 = warp_reduce_sum_f32(dot1) * k_sc;
            sc0[j] = dot0;
            sc1[j] = dot1;
            mt0 = fmaxf(mt0, dot0);
            mt1 = fmaxf(mt1, dot1);
        }

        float m0_new = m0;
        if (mt0 > m0) {
            m0_new = mt0;
            if (l0 > 0.0f) {
                const float alpha = exp2f(m0 - m0_new);
                l0 *= alpha;
                a0_0 *= alpha; a0_1 *= alpha; a0_2 *= alpha; a0_3 *= alpha;
            }
        }
        float m1_new = m1;
        if (mt1 > m1) {
            m1_new = mt1;
            if (l1 > 0.0f) {
                const float alpha = exp2f(m1 - m1_new);
                l1 *= alpha;
                a1_0 *= alpha; a1_1 *= alpha; a1_2 *= alpha; a1_3 *= alpha;
            }
        }

        for (int j = 0; j < tile_k; ++j) {
            const float p0 = exp2f(sc0[j] - m0_new);
            const float p1 = exp2f(sc1[j] - m1_new);
            l0 += p0;
            l1 += p1;
            const float v_sc = smem_sc[j].y;
            const float p0v = p0 * v_sc;
            const float p1v = p1 * v_sc;
            const uint32_t vu = *reinterpret_cast<const uint32_t*>(&smem_v[j][d0]);
            const float4 vf = detail::unpack_fp8x4_e4m3(vu);
            a0_0 = fmaf(p0v, vf.x, a0_0); a0_1 = fmaf(p0v, vf.y, a0_1);
            a0_2 = fmaf(p0v, vf.z, a0_2); a0_3 = fmaf(p0v, vf.w, a0_3);
            a1_0 = fmaf(p1v, vf.x, a1_0); a1_1 = fmaf(p1v, vf.y, a1_1);
            a1_2 = fmaf(p1v, vf.z, a1_2); a1_3 = fmaf(p1v, vf.w, a1_3);
        }
        m0 = m0_new;
        m1 = m1_new;
        __syncthreads();
    }

    *reinterpret_cast<float4*>(split_o_base + ml_idx0 * HEAD_DIM + d0) = make_float4(a0_0, a0_1, a0_2, a0_3);
    *reinterpret_cast<float4*>(split_o_base + ml_idx1 * HEAD_DIM + d0) = make_float4(a1_0, a1_1, a1_2, a1_3);
    if (lane == 0) {
        split_ml_base[ml_idx0] = make_float2(m0, l0);
        split_ml_base[ml_idx1] = make_float2(m1, l1);
    }
}

__device__ __forceinline__ void unpack_fp8x8_to_f16_tile(
    uint2 u2, float sc, _Float16* dst)
{
    const float4 f0 = detail::unpack_fp8x4_e4m3(u2.x);
    const float4 f1 = detail::unpack_fp8x4_e4m3(u2.y);
    dst[0] = static_cast<_Float16>(f0.x * sc);
    dst[1] = static_cast<_Float16>(f0.y * sc);
    dst[2] = static_cast<_Float16>(f0.z * sc);
    dst[3] = static_cast<_Float16>(f0.w * sc);
    dst[4] = static_cast<_Float16>(f1.x * sc);
    dst[5] = static_cast<_Float16>(f1.y * sc);
    dst[6] = static_cast<_Float16>(f1.z * sc);
    dst[7] = static_cast<_Float16>(f1.w * sc);
}

template <int WARPS>
__global__ __attribute__((amdgpu_flat_work_group_size(WARPS * 32, WARPS * 32)))
void muse_gqa_wmma_prefill_splitk_stage1_fp8kv_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float2* __restrict__ kv_scale_fp8,
    float* __restrict__ split_o_base,
    float2* __restrict__ split_ml_base,
    const int32_t* __restrict__ d_pos0,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    float attn_scale,
    int32_t B,
    int32_t num_splits)
{
#if defined(__gfx1201__) || defined(__gfx1200__)
    using wmma_f16x8 = _Float16 __attribute__((ext_vector_type(8)));
    using wmma_f32x8 = float    __attribute__((ext_vector_type(8)));

    constexpr int HEAD_DIM = 128;
    constexpr int D_BLKS = 8;
    constexpr int K_TILE = 16;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int q_lane  = lane & 15;
    const int half    = lane >> 4;

    const int q_h = blockIdx.x * WARPS + warp_id;
    const int group_size = n_q_heads / n_kv_heads;
    const int kv_h = (blockIdx.x * WARPS) / group_size;
    const int qb0 = blockIdx.y * 16;
    const int s   = blockIdx.z;
    const int qb  = qb0 + q_lane;
    const bool valid_q = (qb < B);

    const int32_t pos0 = d_pos0[0];
    const int32_t seq_pos = pos0 + qb;
    const int32_t tile_t_end = pos0 + min(B - 1, qb0 + 15);

    const int32_t num_tiles = (tile_t_end + 1 + K_TILE - 1) / K_TILE;
    const int32_t tiles_per_split = (num_tiles + num_splits - 1) / num_splits;
    const int32_t s_kb_start = s * tiles_per_split * K_TILE;

    const size_t ml_idx = valid_q
        ? ((static_cast<size_t>(qb) * n_q_heads + q_h) * num_splits + s)
        : 0;

    if (s_kb_start > tile_t_end) {
        if (valid_q && half == 0) {
            split_ml_base[ml_idx] = make_float2(-1e30f, 0.0f);
        }
        return;
    }

    const int32_t s_kb_end = min(tile_t_end, s_kb_start + tiles_per_split * K_TILE - 1);
    const int64_t q_batch_stride = static_cast<int64_t>(n_q_heads) * HEAD_DIM;

    wmma_f16x8 q_reg[D_BLKS];
    if (valid_q) {
        const float* qh = q_in + static_cast<int64_t>(qb) * q_batch_stride + static_cast<int64_t>(q_h) * HEAD_DIM;
#pragma unroll
        for (int db = 0; db < D_BLKS; ++db) {
            const float* qp = qh + db * 16 + half * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) q_reg[db][i] = static_cast<_Float16>(qp[i]);
        }
    } else {
#pragma unroll
        for (int db = 0; db < D_BLKS; ++db) q_reg[db] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    wmma_f32x8 o_acc[D_BLKS];
#pragma unroll
    for (int db = 0; db < D_BLKS; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    struct alignas(16) SharedSplitKV {
        _Float16 k_f16[K_TILE][136];
        _Float16 v_f16[K_TILE][136];
    };
    __shared__ SharedSplitKV smem;

    constexpr float LOG2E = 1.44269504088896340736f;
    const float scale_log2e = attn_scale * LOG2E;

    for (int32_t kb = s_kb_start; kb <= s_kb_end; kb += K_TILE) {
        for (int idx = threadIdx.x; idx < 256; idx += WARPS * 32) {
            const int j = idx >> 4;
            const int col = (idx & 15) * 8;
            const int32_t pos = kb + j;
            if (pos <= s_kb_end) {
                const int64_t head_slot = static_cast<int64_t>(pos) * n_kv_heads + kv_h;
                const int64_t off = head_slot * HEAD_DIM + col;
                const float2 sc = kv_scale_fp8[head_slot];
                const uint2 ku2 = *reinterpret_cast<const uint2*>(k_cache_fp8 + off);
                const uint2 vu2 = *reinterpret_cast<const uint2*>(v_cache_fp8 + off);
                unpack_fp8x8_to_f16_tile(ku2, sc.x, &smem.k_f16[j][col]);
                unpack_fp8x8_to_f16_tile(vu2, sc.y, &smem.v_f16[j][col]);
            } else {
                *reinterpret_cast<uint4*>(&smem.k_f16[j][col]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&smem.v_f16[j][col]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        wmma_f32x8 s_val = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int db = 0; db < D_BLKS; ++db) {
            const _Float16* kp = &smem.k_f16[q_lane][db * 16 + half * 8];
            const wmma_f16x8 a_k = {kp[0], kp[1], kp[2], kp[3], kp[4], kp[5], kp[6], kp[7]};
            s_val = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_k, q_reg[db], s_val);
        }

        float sc_arr[8];
        float local_m = -1e30f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int32_t pos = kb + half * 8 + i;
            if (valid_q && pos <= seq_pos && pos <= s_kb_end) {
                const float v = s_val[i] * scale_log2e;
                sc_arr[i] = v;
                local_m = fmaxf(local_m, v);
            } else {
                sc_arr[i] = -1e30f;
            }
        }
        const float tile_m = fmaxf(local_m, __shfl_xor(local_m, 16, WARP_SIZE));
        const float new_m = fmaxf(m_max, tile_m);
        const float alpha = (l_sum > 0.0f) ? exp2f(m_max - new_m) : 0.0f;

        wmma_f16x8 p_f16;
        float local_l = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float pv = (sc_arr[i] > -1e20f) ? exp2f(sc_arr[i] - new_m) : 0.0f;
            p_f16[i] = static_cast<_Float16>(pv);
            local_l += pv;
        }
        const float tile_l = local_l + __shfl_xor(local_l, 16, WARP_SIZE);
        l_sum = l_sum * alpha + tile_l;
        m_max = new_m;

#pragma unroll
        for (int db = 0; db < D_BLKS; ++db) {
            const int d_self = db * 16 + q_lane;
            const wmma_f16x8 a_v = {
                smem.v_f16[half * 8 + 0][d_self], smem.v_f16[half * 8 + 1][d_self],
                smem.v_f16[half * 8 + 2][d_self], smem.v_f16[half * 8 + 3][d_self],
                smem.v_f16[half * 8 + 4][d_self], smem.v_f16[half * 8 + 5][d_self],
                smem.v_f16[half * 8 + 6][d_self], smem.v_f16[half * 8 + 7][d_self]
            };
#pragma unroll
            for (int i = 0; i < 8; ++i) o_acc[db][i] *= alpha;
            o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_v, p_f16, o_acc[db]);
        }
        __syncthreads();
    }

    if (valid_q) {
        float* out_base = split_o_base + ml_idx * HEAD_DIM;
#pragma unroll
        for (int db = 0; db < D_BLKS; ++db) {
            float* dst = out_base + db * 16 + half * 8;
            *reinterpret_cast<float4*>(dst + 0) = make_float4(o_acc[db][0], o_acc[db][1], o_acc[db][2], o_acc[db][3]);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(o_acc[db][4], o_acc[db][5], o_acc[db][6], o_acc[db][7]);
        }
        if (half == 0) {
            split_ml_base[ml_idx] = make_float2(m_max, l_sum);
        }
    }
#endif
}

template <bool USE_FP8 = false>
__global__ void muse_gqa_gated_q8_fp8kv_batch_dev_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float2* __restrict__ kv_scale_fp8,
    const float* __restrict__ gate_in,
    BlockQ8* __restrict__ q8_out,
    const int32_t* __restrict__ d_pos0,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    float attn_scale)
{
    const int q_h = blockIdx.x;
    const int b = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    const int kv_h = q_h / (n_q_heads / n_kv_heads);
    const int32_t t_end = d_pos0[0] + b;
    const int d0 = lane * 4;

    const float* q_ptr = q_in + (static_cast<int64_t>(b) * n_q_heads + q_h) * head_dim;
    const float4 qv = *reinterpret_cast<const float4*>(q_ptr + d0);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int32_t t = 0; t <= t_end; ++t) {
        const int64_t head_slot = static_cast<int64_t>(t) * n_kv_heads + kv_h;
        const float2 sc = kv_scale_fp8[head_slot];
        const int64_t base = head_slot * head_dim + d0;
        const float4 kf = detail::unpack_fp8x4_e4m3(*reinterpret_cast<const uint32_t*>(k_cache_fp8 + base));
        const float4 vf = detail::unpack_fp8x4_e4m3(*reinterpret_cast<const uint32_t*>(v_cache_fp8 + base));

        float dot = qv.x * kf.x + qv.y * kf.y + qv.z * kf.z + qv.w * kf.w;
        dot = warp_reduce_sum_f32(dot) * (attn_scale * sc.x);

        const float m_new = fmaxf(m_max, dot);
        const float alpha = (l_sum > 0.0f) ? __expf(m_max - m_new) : 0.0f;
        const float p = __expf(dot - m_new);
        const float pv = p * sc.y;

        l_sum = l_sum * alpha + p;
        acc0 = fmaf(pv, vf.x, acc0 * alpha);
        acc1 = fmaf(pv, vf.y, acc1 * alpha);
        acc2 = fmaf(pv, vf.z, acc2 * alpha);
        acc3 = fmaf(pv, vf.w, acc3 * alpha);
        m_max = m_new;
    }

    // Reorder lane*4 + {0..3} -> blk*32 + lane via 128 floats LDS so wave_store_act_block gets contiguous lane elements!
    __shared__ float s_o[128];
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const float* g_ptr = gate_in + (static_cast<int64_t>(b) * n_q_heads + q_h) * head_dim;
    s_o[d0 + 0] = (acc0 * inv_l) * (1.0f / (1.0f + __expf(-g_ptr[d0 + 0])));
    s_o[d0 + 1] = (acc1 * inv_l) * (1.0f / (1.0f + __expf(-g_ptr[d0 + 1])));
    s_o[d0 + 2] = (acc2 * inv_l) * (1.0f / (1.0f + __expf(-g_ptr[d0 + 2])));
    s_o[d0 + 3] = (acc3 * inv_l) * (1.0f / (1.0f + __expf(-g_ptr[d0 + 3])));
    __syncthreads();

    const int64_t blk_base = (static_cast<int64_t>(b) * n_q_heads + q_h) * 4;
    wave_store_act_block<USE_FP8>(s_o[0 * 32 + lane], q8_out + blk_base + 0, lane);
    wave_store_act_block<USE_FP8>(s_o[1 * 32 + lane], q8_out + blk_base + 1, lane);
    wave_store_act_block<USE_FP8>(s_o[2 * 32 + lane], q8_out + blk_base + 2, lane);
    wave_store_act_block<USE_FP8>(s_o[3 * 32 + lane], q8_out + blk_base + 3, lane);
}

} // namespace

void launch_muse_qk_norm_rope_kv_store_fp8_batch_dev(
    float* d_q_io,
    const float* d_k_in,
    const float* d_v_in,
    uint8_t* d_k_cache_fp8,
    uint8_t* d_v_cache_fp8,
    float2* d_kv_scale_fp8,
    const int32_t* d_pos0,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t cache_capacity,
    bool is_swa,
    bool apply_rope,
    float rope_theta,
    float qk_scale_factor,
    float eps,
    int32_t B,
    hipStream_t stream)
{
    const dim3 grid(n_q_heads + n_kv_heads, B, 1);
    muse_qk_norm_rope_kv_store_fp8_batch_dev_kernel<<<grid, WARP_SIZE, 0, stream>>>(
        d_q_io, d_k_in, d_v_in, d_k_cache_fp8, d_v_cache_fp8, d_kv_scale_fp8,
        d_pos0, n_q_heads, n_kv_heads, head_dim, cache_capacity,
        is_swa ? 1 : 0, apply_rope ? 1 : 0, rope_theta, qk_scale_factor, eps);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_muse_gqa16_splitk_decode_gated_q8_fp8kv_batch_dev(
    float* d_q,
    const float* d_k,
    const float* d_v,
    uint8_t* d_k_cache_fp8,
    uint8_t* d_v_cache_fp8,
    float2* d_kv_scale_fp8,
    const float* d_gate,
    BlockQ8* d_q8_out,
    float* d_split_o,
    float2* d_split_ml,
    const int32_t* d_pos0,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t cache_capacity,
    float rope_theta,
    float qk_scale_factor,
    float eps,
    float attn_scale,
    int32_t B,
    hipStream_t stream)
{
    if (head_dim != 128 || n_q_heads != 16 * n_kv_heads || B < 1 || B > 16) {
        std::fprintf(stderr, "launch_muse_gqa16_splitk_decode_gated_q8_fp8kv_batch_dev invalid shape nq=%d nkv=%d hd=%d B=%d\n",
                     n_q_heads, n_kv_heads, head_dim, B);
        std::abort();
    }
    const int32_t num_splits = (B == 1) ? 128 : 64;
    launch_muse_qk_norm_rope_kv_store_fp8_batch_dev(
        d_q, d_k, d_v, d_k_cache_fp8, d_v_cache_fp8, d_kv_scale_fp8, d_pos0,
        n_q_heads, n_kv_heads, head_dim, cache_capacity,
        /*is_swa=*/false, /*apply_rope=*/false,
        rope_theta, qk_scale_factor, eps, B, stream);
    const dim3 g1(B, n_kv_heads, num_splits);
    muse_gqa16_splitk_stage1_fp8kv_kernel<<<g1, 256, 0, stream>>>(
        d_q, d_k_cache_fp8, d_v_cache_fp8, d_kv_scale_fp8, d_split_o, d_split_ml, d_pos0,
        n_q_heads, n_kv_heads, attn_scale, num_splits);
    ARKUNA_HIP_CHECK(hipGetLastError());
    const dim3 g2(n_q_heads, B, 1);
    muse_gqa16_splitk_combine_gated_q8_kernel<false><<<g2, 128, 0, stream>>>(
        d_split_o, d_split_ml, d_gate, d_q8_out, n_q_heads, num_splits);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_muse_gqa_gated_q8_fp8kv_batch_dev(
    const float* d_q,
    const uint8_t* d_k_cache_fp8,
    const uint8_t* d_v_cache_fp8,
    const float2* d_kv_scale_fp8,
    const float* d_gate,
    BlockQ8* d_q8_out,
    const int32_t* d_pos0,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t cache_capacity,
    float attn_scale,
    int32_t B,
    hipStream_t stream,
    bool use_fp8,
    float* d_split_o,
    float2* d_split_ml)
{
    (void)cache_capacity;
    static const bool force_scalar = []() {
        const char* e = std::getenv("ARKUNA_MUSE_SCALAR_PREFILL_ATTN");
        return (e != nullptr) && (std::atoi(e) != 0);
    }();
    if (!force_scalar && B >= 32 && head_dim == 128 && (n_q_heads % 4) == 0 && (n_kv_heads > 0) &&
        d_split_o != nullptr && d_split_ml != nullptr && B <= 256 && ((n_q_heads / n_kv_heads) % 4) == 0) {
        const int32_t num_splits = (B <= 32) ? 32 : ((B <= 64) ? 16 : ((B <= 128) ? 8 : 4));
        const dim3 g1(n_q_heads / 4, (B + 15) / 16, num_splits);
        muse_gqa_wmma_prefill_splitk_stage1_fp8kv_kernel<4><<<g1, 4 * WARP_SIZE, 0, stream>>>(
            d_q, d_k_cache_fp8, d_v_cache_fp8, d_kv_scale_fp8, d_split_o, d_split_ml, d_pos0,
            n_q_heads, n_kv_heads, attn_scale, B, num_splits);
        ARKUNA_HIP_CHECK(hipGetLastError());
        const dim3 g2(n_q_heads, B, 1);
        if (use_fp8) {
            muse_gqa16_splitk_combine_gated_q8_kernel<true><<<g2, 128, 0, stream>>>(
                d_split_o, d_split_ml, d_gate, d_q8_out, n_q_heads, num_splits);
        } else {
            muse_gqa16_splitk_combine_gated_q8_kernel<false><<<g2, 128, 0, stream>>>(
                d_split_o, d_split_ml, d_gate, d_q8_out, n_q_heads, num_splits);
        }
        ARKUNA_HIP_CHECK(hipGetLastError());
        return;
    }

    const dim3 grid(n_q_heads, B, 1);
    if (use_fp8) {
        muse_gqa_gated_q8_fp8kv_batch_dev_kernel<true><<<grid, WARP_SIZE, 0, stream>>>(
            d_q, d_k_cache_fp8, d_v_cache_fp8, d_kv_scale_fp8, d_gate, d_q8_out, d_pos0,
            n_q_heads, n_kv_heads, head_dim, attn_scale);
    } else {
        muse_gqa_gated_q8_fp8kv_batch_dev_kernel<false><<<grid, WARP_SIZE, 0, stream>>>(
            d_q, d_k_cache_fp8, d_v_cache_fp8, d_kv_scale_fp8, d_gate, d_q8_out, d_pos0,
            n_q_heads, n_kv_heads, head_dim, attn_scale);
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

// ============================================================================
// Phase Q2: Single-Stream Arkuna3BitPlane (ARKUNA_3B_WPERM_G128 / G32) + FWHT128
// ============================================================================
namespace {

using wperm3b_i32x2 = int32_t __attribute__((ext_vector_type(2)));
using wperm3b_i32x8 = int32_t __attribute__((ext_vector_type(8)));
using wperm3b_f32x8 = float   __attribute__((ext_vector_type(8)));

// Symmetric 8-level Lloyd-Max codebook {-13, -8, -4, -1, +1, +4, +8, +13}:
// 100% exact in both signed INT8 and FP8 E4M3FN!
constexpr uint32_t LUT_3B_I8_LO  = 0xFFFCF8F3u; // {-13, -8, -4, -1}
constexpr uint32_t LUT_3B_I8_HI  = 0x0D080401u; // { +1, +4, +8, +13}
constexpr uint32_t LUT_3B_FP8_LO = 0xB8C8D0D5u; // FP8 E4M3FN {-13, -8, -4, -1}
constexpr uint32_t LUT_3B_FP8_HI = 0x55504838u; // FP8 E4M3FN { +1, +4, +8, +13}

template <uint32_t LUT_HI, uint32_t LUT_LO>
__device__ __forceinline__ int4 decode_3bit_16w(uint32_t q2, uint32_t q1_lo4) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t sel0 = ( q2        & 0x03030303u) | ((q1_lo4 << 2) & 0x04040404u);
    const uint32_t sel1 = ((q2 >> 2)  & 0x03030303u) | ((q1_lo4 << 1) & 0x04040404u);
    const uint32_t sel2 = ((q2 >> 4)  & 0x03030303u) | ( q1_lo4       & 0x04040404u);
    const uint32_t sel3 = ((q2 >> 6)  & 0x03030303u) | ((q1_lo4 >> 1) & 0x04040404u);
    return make_int4(
        static_cast<int>(__builtin_amdgcn_perm(LUT_HI, LUT_LO, sel0)),
        static_cast<int>(__builtin_amdgcn_perm(LUT_HI, LUT_LO, sel1)),
        static_cast<int>(__builtin_amdgcn_perm(LUT_HI, LUT_LO, sel2)),
        static_cast<int>(__builtin_amdgcn_perm(LUT_HI, LUT_LO, sel3)));
#else
    (void)q2; (void)q1_lo4;
    return make_int4(0, 0, 0, 0);
#endif
}

// Nearest symmetric Lloyd-Max {-13, -8, -4, -1, +1, +4, +8, +13} quantizer (midpoints: 2.5, 6.0, 10.5)
__device__ __forceinline__ void quant_lloyd13_3bit(float x, float d, float inv_d, uint8_t& out_code, float& out_val) {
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
        out_code = static_cast<uint8_t>(3u - pos_idx); // 0->-13, 1->-8, 2->-4, 3->-1
        out_val  = -mag * d;
    } else {
        out_code = static_cast<uint8_t>(4u + pos_idx); // 4->+1, 5->+4, 6->+8, 7->+13
        out_val  = mag * d;
    }
}

__device__ __forceinline__ int find_ue4m3_center_3bit(float d_target) {
    if (d_target <= 0.0f) return 0;
    int lo = 0, hi = 0x7E;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (detail::ue4m3_half_finite_to_f32(static_cast<uint8_t>(mid)) < d_target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

template <int WARPS_PER_BLOCK, bool IS_G32, bool FROM_FP4_V1>
__global__ __attribute__((amdgpu_flat_work_group_size(WARPS_PER_BLOCK * 32, WARPS_PER_BLOCK * 32)))
void encode_to_3bit_wperm_kernel(
    const void* __restrict__ src_raw,
    uint8_t* __restrict__ dst_3bit,
    int32_t M,
    int32_t K,
    bool apply_fwht128)
{
    constexpr size_t TILE_BYTES = IS_G32 ? ARKUNA_3B_TILE_BYTES_G32 : ARKUNA_3B_TILE_BYTES_G128;
    __shared__ uint8_t s_codes[WARPS_PER_BLOCK][16][128];
    __shared__ uint8_t s_scales[WARPS_PER_BLOCK][64];

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int sub     = lane & 15;
    const int half    = lane >> 4;
    const int n_tiles_m = M >> 4;
    const int n_k128    = K >> 7;
    const int tile_idx  = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (tile_idx >= n_tiles_m * n_k128) return;

    const int m_tile = tile_idx / n_k128;
    const int k_tile = tile_idx % n_k128;
    const int n_blocks32 = K >> 5;

    for (int row = 0; row < 16; ++row) {
        const int gm = (m_tile << 4) + row;
        float v4[4];
        if constexpr (FROM_FP4_V1) {
            const auto* fp4_row = static_cast<const BlockRoCmFP4Fast*>(src_raw) +
                                  static_cast<size_t>(gm) * n_blocks32 + k_tile * 4;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const BlockRoCmFP4Fast& b = fp4_row[r];
                const float dw = detail::ue4m3_half_finite_to_f32(b.e);
                const uint8_t byte_q = b.qs[lane & 15];
                const uint8_t nib = (lane < 16) ? (byte_q & 0xFu) : (byte_q >> 4);
                constexpr float k_cb10[16] = {
                    0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 10.f,
                    0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -10.f
                };
                v4[r] = k_cb10[nib] * dw;
            }
        } else {
            const float* f32_row = static_cast<const float*>(src_raw) +
                                   static_cast<size_t>(gm) * K + k_tile * 128;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                v4[r] = f32_row[r * 32 + lane];
            }
        }

        if (apply_fwht128) {
            detail::wave32_fwht_inplace<128>(v4, lane);
        }

        if constexpr (!IS_G32) {
            const float lmax = fmaxf(fmaxf(fabsf(v4[0]), fabsf(v4[1])), fmaxf(fabsf(v4[2]), fabsf(v4[3])));
            const float amax = warp_reduce_max_f32(lmax);
            __half best_h = __float2half(0.0f);
            if (amax > 0.0f) {
                float best_err = 1e38f;
                for (int step = 0; step < 17; ++step) {
                    const float alpha = 0.68f + 0.025f * static_cast<float>(step);
                    const __half dh = __float2half((amax * alpha) * (1.0f / 13.0f));
                    const float d = __half2float(dh);
                    if (!(d > 0.0f)) continue;
                    const float inv_d = 1.0f / d;
                    float lerr = 0.0f;
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        uint8_t c; float qv;
                        quant_lloyd13_3bit(v4[r], d, inv_d, c, qv);
                        const float df = v4[r] - qv;
                        lerr = fmaf(df, df, lerr);
                    }
                    const float terr = warp_reduce_sum_f32(lerr);
                    if (terr < best_err) {
                        best_err = terr;
                        best_h = dh;
                    }
                }
            }
            const float d = __half2float(best_h);
            const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint8_t c = 4u; float qv = 0.0f;
                if (d > 0.0f) quant_lloyd13_3bit(v4[r], d, inv_d, c, qv);
                s_codes[warp_id][row][r * 32 + lane] = c;
            }
            if (lane == 0) {
                std::memcpy(&s_scales[warp_id][row * 2], &best_h, 2);
            }
        } else {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float x = v4[r];
                const float amax = warp_reduce_max_f32(fabsf(x));
                uint8_t best_e = 0u;
                if (amax > 0.0f) {
                    const int ectr = find_ue4m3_center_3bit(amax * (1.0f / 13.0f));
                    const int elo = max(1, ectr - 8);
                    const int ehi = min(0x7E, ectr + 4);
                    float best_err = 1e38f;
                    for (int ec = elo; ec <= ehi; ++ec) {
                        const float d = detail::ue4m3_half_finite_to_f32(static_cast<uint8_t>(ec));
                        const float inv_d = 1.0f / d;
                        uint8_t c; float qv;
                        quant_lloyd13_3bit(x, d, inv_d, c, qv);
                        const float df = x - qv;
                        const float terr = warp_reduce_sum_f32(df * df);
                        if (terr < best_err) {
                            best_err = terr;
                            best_e = static_cast<uint8_t>(ec);
                        }
                    }
                }
                const float d = detail::ue4m3_half_finite_to_f32(best_e);
                const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                uint8_t c = 4u; float qv = 0.0f;
                if (d > 0.0f) quant_lloyd13_3bit(x, d, inv_d, c, qv);
                s_codes[warp_id][row][r * 32 + lane] = c;
                if (lane == 0) {
                    s_scales[warp_id][r * 16 + row] = best_e;
                }
            }
        }
    }
    __asm__ __volatile__("" ::: "memory");

    // Pack 64 codes owned by `lane` (row = sub, col_half = half) into uint4 q2 + uint2 q1
    uint32_t q2_w[4] = {0u, 0u, 0u, 0u};
    uint32_t q1_w[2] = {0u, 0u};
#pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        const uint8_t* cb = &s_codes[warp_id][sub][bi * 32];
        uint32_t w2 = 0u;
        uint32_t w1_nibble = 0u;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint8_t c0 = cb[half * 8 + t];
            const uint8_t c1 = cb[half * 8 + 4 + t];
            const uint8_t c2 = cb[16 + half * 8 + t];
            const uint8_t c3 = cb[16 + half * 8 + 4 + t];
            const uint32_t b2 = static_cast<uint32_t>((c0 & 3u) | ((c1 & 3u) << 2) | ((c2 & 3u) << 4) | ((c3 & 3u) << 6));
            const uint32_t b1 = static_cast<uint32_t>(((c0 >> 2) & 1u) | (((c1 >> 2) & 1u) << 1) |
                                                      (((c2 >> 2) & 1u) << 2) | (((c3 >> 2) & 1u) << 3));
            w2 |= (b2 << (t * 8));
            w1_nibble |= (b1 << (t * 8));
        }
        q2_w[bi] = w2;
        q1_w[bi >> 1] |= (w1_nibble << ((bi & 1) * 4));
    }

    uint8_t* tile_dst = dst_3bit + (static_cast<size_t>(m_tile) * n_k128 + k_tile) * TILE_BYTES;
    reinterpret_cast<uint4*>(tile_dst)[lane] = make_uint4(q2_w[0], q2_w[1], q2_w[2], q2_w[3]);
    reinterpret_cast<uint2*>(tile_dst + 512)[lane] = make_uint2(q1_w[0], q1_w[1]);
    if constexpr (!IS_G32) {
        tile_dst[768 + lane] = s_scales[warp_id][lane];
    } else {
        tile_dst[768 + lane]      = s_scales[warp_id][lane];
        tile_dst[768 + 32 + lane] = s_scales[warp_id][32 + lane];
    }
}

template <bool IS_G32>
__device__ __forceinline__ void load_3bit_dp4a_scales(
    const uint8_t* tile_ptr, uint32_t off, int sub,
    float& dw0, float& dw1, float& dw2, float& dw3)
{
    if constexpr (!IS_G32) {
        uint16_t hbits;
        std::memcpy(&hbits, tile_ptr + off + 768u + sub * 2, 2);
        __half dh;
        std::memcpy(&dh, &hbits, 2);
        const float d = __half2float(dh);
        dw0 = d; dw1 = d; dw2 = d; dw3 = d;
    } else {
        dw0 = detail::ue4m3_half_finite_to_f32(tile_ptr[off + 768u + sub]);
        dw1 = detail::ue4m3_half_finite_to_f32(tile_ptr[off + 784u + sub]);
        dw2 = detail::ue4m3_half_finite_to_f32(tile_ptr[off + 800u + sub]);
        dw3 = detail::ue4m3_half_finite_to_f32(tile_ptr[off + 816u + sub]);
    }
}

template <int B, int DKS, bool IS_G32>
__device__ __forceinline__ void wperm3b_dp4a_tile_dks_exec(
    const uint8_t* __restrict__ w_base,
    const BlockQ8* __restrict__ x_q8,
    float* __restrict__ y,
    int32_t M,
    int32_t n_blocks,
    int32_t m_tile,
    int warp_id,
    int lane)
{
    constexpr uint32_t TILE_B = IS_G32 ? 832u : 800u;
    __shared__ float s_acc[DKS][B][16];
    const int sub  = lane & 15;
    const int half = lane >> 4;
    const int half_byte = half * 8;
    const int n_k128 = n_blocks >> 2;

    const uint8_t* tile_ptr = detail::hoist_saddr_ptr(
        w_base + static_cast<size_t>(m_tile) * n_k128 * TILE_B);

    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    if (warp_id < n_k128) {
        const uint32_t off0 = static_cast<uint32_t>(warp_id) * TILE_B;
        uint4 q2_cur = *reinterpret_cast<const uint4*>(tile_ptr + off0 + lane * 16);
        uint2 q1_cur = *reinterpret_cast<const uint2*>(tile_ptr + off0 + 512u + lane * 8);
        float dw0, dw1, dw2, dw3;
        load_3bit_dp4a_scales<IS_G32>(tile_ptr, off0, sub, dw0, dw1, dw2, dw3);

        for (int kt = warp_id; kt < n_k128; kt += DKS) {
            uint4 q2_nxt = {0u, 0u, 0u, 0u};
            uint2 q1_nxt = {0u, 0u};
            float ndw0 = 0.f, ndw1 = 0.f, ndw2 = 0.f, ndw3 = 0.f;
            if (kt + DKS < n_k128) {
                const uint32_t offn = static_cast<uint32_t>(kt + DKS) * TILE_B;
                q2_nxt = *reinterpret_cast<const uint4*>(tile_ptr + offn + lane * 16);
                q1_nxt = *reinterpret_cast<const uint2*>(tile_ptr + offn + 512u + lane * 8);
                load_3bit_dp4a_scales<IS_G32>(tile_ptr, offn, sub, ndw0, ndw1, ndw2, ndw3);
            }

            const int4 v0 = decode_3bit_16w<LUT_3B_I8_HI, LUT_3B_I8_LO>(q2_cur.x, q1_cur.x);
            const int4 v1 = decode_3bit_16w<LUT_3B_I8_HI, LUT_3B_I8_LO>(q2_cur.y, q1_cur.x >> 4);
            const int4 v2 = decode_3bit_16w<LUT_3B_I8_HI, LUT_3B_I8_LO>(q2_cur.z, q1_cur.y);
            const int4 v3 = decode_3bit_16w<LUT_3B_I8_HI, LUT_3B_I8_LO>(q2_cur.w, q1_cur.y >> 4);

            const int ib0 = kt * 4;
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const BlockQ8* xr = x_q8 + static_cast<size_t>(b) * n_blocks + ib0;
                auto dot_blk = [&](const int4& vw, const BlockQ8& xb) -> float {
                    const auto x_lo = *reinterpret_cast<const detail::u32x2_align4*>(xb.qs + half_byte);
                    const auto x_hi = *reinterpret_cast<const detail::u32x2_align4*>(xb.qs + 16 + half_byte);
                    int s = 0;
                    s = detail::dp4a_i8(vw.x, static_cast<int>(x_lo.x), s);
                    s = detail::dp4a_i8(vw.y, static_cast<int>(x_lo.y), s);
                    s = detail::dp4a_i8(vw.z, static_cast<int>(x_hi.x), s);
                    s = detail::dp4a_i8(vw.w, static_cast<int>(x_hi.y), s);
                    return xb.d * static_cast<float>(s);
                };
                acc[b] = fmaf(dw0, dot_blk(v0, xr[0]),
                         fmaf(dw1, dot_blk(v1, xr[1]),
                         fmaf(dw2, dot_blk(v2, xr[2]),
                         fmaf(dw3, dot_blk(v3, xr[3]), acc[b]))));
            }

            q2_cur = q2_nxt;
            q1_cur = q1_nxt;
            dw0 = ndw0; dw1 = ndw1; dw2 = ndw2; dw3 = ndw3;
        }
    }

#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float sum = acc[b] + __shfl_xor(acc[b], 16, WARP_SIZE);
        if (half == 0) s_acc[warp_id][b][sub] = sum;
    }
    __syncthreads();

    if (warp_id == 0 && half == 0) {
        const int m_out = (m_tile << 4) + sub;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < DKS; ++w) tot += s_acc[w][b][sub];
            y[static_cast<size_t>(b) * M + m_out] = tot;
        }
    }
}

template <int DKS, bool IS_G32>
__device__ __forceinline__ void wperm3b_wmma_tile_dks_exec(
    const uint8_t* __restrict__ w_base,
    const BlockQ8* __restrict__ x_q8,
    float* __restrict__ y,
    int32_t M,
    int32_t n_blocks,
    int32_t B,
    int32_t m_tile,
    int warp_id,
    int lane)
{
#if defined(__gfx1201__) || defined(__gfx1200__)
    constexpr uint32_t TILE_B = IS_G32 ? 832u : 800u;
    __shared__ float s_acc[DKS][32][8];
    const int sub  = lane & 15;
    const int half = lane >> 4;
    const int half_byte = half * 8;
    const int n_k128 = n_blocks >> 2;

    const uint8_t* tile_ptr = detail::hoist_saddr_ptr(
        w_base + static_cast<size_t>(m_tile) * n_k128 * TILE_B);
    const int bt_safe = (sub < B) ? sub : (B - 1);
    const BlockQ8* x_row = x_q8 + static_cast<size_t>(bt_safe) * n_blocks;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (warp_id < n_k128) {
        const uint32_t off0 = static_cast<uint32_t>(warp_id) * TILE_B;
        uint4 q2_cur = *reinterpret_cast<const uint4*>(tile_ptr + off0 + lane * 16);
        uint2 q1_cur = *reinterpret_cast<const uint2*>(tile_ptr + off0 + 512u + lane * 8);

        for (int kt = warp_id; kt < n_k128; kt += DKS) {
            const uint32_t off = static_cast<uint32_t>(kt) * TILE_B;
            uint4 q2_nxt = {0u, 0u, 0u, 0u};
            uint2 q1_nxt = {0u, 0u};
            if (kt + DKS < n_k128) {
                const uint32_t offn = static_cast<uint32_t>(kt + DKS) * TILE_B;
                q2_nxt = *reinterpret_cast<const uint4*>(tile_ptr + offn + lane * 16);
                q1_nxt = *reinterpret_cast<const uint2*>(tile_ptr + offn + 512u + lane * 8);
            }

            const int4 v0 = decode_3bit_16w<LUT_3B_I8_HI, LUT_3B_I8_LO>(q2_cur.x, q1_cur.x);
            const int4 v1 = decode_3bit_16w<LUT_3B_I8_HI, LUT_3B_I8_LO>(q2_cur.y, q1_cur.x >> 4);
            const int4 v2 = decode_3bit_16w<LUT_3B_I8_HI, LUT_3B_I8_LO>(q2_cur.z, q1_cur.y);
            const int4 v3 = decode_3bit_16w<LUT_3B_I8_HI, LUT_3B_I8_LO>(q2_cur.w, q1_cur.y >> 4);

            const int ib0 = kt * 4;
            auto wmma_blk = [&](const int4& vw, const BlockQ8& xb) -> wperm3b_i32x8 {
                const wperm3b_i32x2 a_k0 = {vw.x, vw.y};
                const wperm3b_i32x2 a_k1 = {vw.z, vw.w};
                const auto b_lo = *reinterpret_cast<const detail::u32x2_align4*>(xb.qs + half_byte);
                const auto b_hi = *reinterpret_cast<const detail::u32x2_align4*>(xb.qs + 16 + half_byte);
                const wperm3b_i32x2 b_k0 = {static_cast<int32_t>(b_lo.x), static_cast<int32_t>(b_lo.y)};
                const wperm3b_i32x2 b_k1 = {static_cast<int32_t>(b_hi.x), static_cast<int32_t>(b_hi.y)};
                wperm3b_i32x8 c = {0, 0, 0, 0, 0, 0, 0, 0};
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_k0, true, b_k0, c, false);
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_k1, true, b_k1, c, false);
                return c;
            };

            const BlockQ8& xb0 = x_row[ib0 + 0];
            const BlockQ8& xb1 = x_row[ib0 + 1];
            const BlockQ8& xb2 = x_row[ib0 + 2];
            const BlockQ8& xb3 = x_row[ib0 + 3];
            const wperm3b_i32x8 c0 = wmma_blk(v0, xb0);
            const wperm3b_i32x8 c1 = wmma_blk(v1, xb1);
            const wperm3b_i32x8 c2 = wmma_blk(v2, xb2);
            const wperm3b_i32x8 c3 = wmma_blk(v3, xb3);

            if constexpr (!IS_G32) {
                const uint4 sc_h8 = *reinterpret_cast<const uint4*>(tile_ptr + off + 768u + half * 16);
                const __half* hp = reinterpret_cast<const __half*>(&sc_h8);
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const float dw = __half2float(hp[g]);
                    const float s_dot = fmaf(xb0.d, static_cast<float>(c0[g]),
                                        fmaf(xb1.d, static_cast<float>(c1[g]),
                                        fmaf(xb2.d, static_cast<float>(c2[g]),
                                             xb3.d * static_cast<float>(c3[g]))));
                    acc[g] = fmaf(dw, s_dot, acc[g]);
                }
            } else {
                uint64_t sc0, sc1, sc2, sc3;
                std::memcpy(&sc0, tile_ptr + off + 768u + half_byte, 8);
                std::memcpy(&sc1, tile_ptr + off + 784u + half_byte, 8);
                std::memcpy(&sc2, tile_ptr + off + 800u + half_byte, 8);
                std::memcpy(&sc3, tile_ptr + off + 816u + half_byte, 8);
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const float dw0 = detail::ue4m3_half_finite_to_f32(static_cast<uint8_t>((sc0 >> (g * 8)) & 0xFFu));
                    const float dw1 = detail::ue4m3_half_finite_to_f32(static_cast<uint8_t>((sc1 >> (g * 8)) & 0xFFu));
                    const float dw2 = detail::ue4m3_half_finite_to_f32(static_cast<uint8_t>((sc2 >> (g * 8)) & 0xFFu));
                    const float dw3 = detail::ue4m3_half_finite_to_f32(static_cast<uint8_t>((sc3 >> (g * 8)) & 0xFFu));
                    acc[g] = fmaf(dw0 * xb0.d, static_cast<float>(c0[g]),
                             fmaf(dw1 * xb1.d, static_cast<float>(c1[g]),
                             fmaf(dw2 * xb2.d, static_cast<float>(c2[g]),
                             fmaf(dw3 * xb3.d, static_cast<float>(c3[g]), acc[g]))));
                }
            }

            q2_cur = q2_nxt;
            q1_cur = q1_nxt;
        }
    }

#pragma unroll
    for (int g = 0; g < 8; ++g) s_acc[warp_id][lane][g] = acc[g];
    __syncthreads();

    if (warp_id == 0 && sub < B) {
        float tot[8];
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < DKS; ++w) s += s_acc[w][lane][g];
            tot[g] = s;
        }
        const int m0 = (m_tile << 4) + half * 8;
        float* dst = y + static_cast<size_t>(sub) * M + m0;
        *reinterpret_cast<float4*>(dst + 0) = make_float4(tot[0], tot[1], tot[2], tot[3]);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(tot[4], tot[5], tot[6], tot[7]);
    }
#endif
}

template <int B, int DKS, bool IS_G32>
__global__ __attribute__((amdgpu_flat_work_group_size(DKS * 32, DKS * 32)))
void gemv_3bit_wperm_q8_dp4a_dks_kernel(
    const uint8_t* __restrict__ w, const BlockQ8* __restrict__ x_q8, float* __restrict__ y,
    int32_t M, int32_t n_blocks)
{
    wperm3b_dp4a_tile_dks_exec<B, DKS, IS_G32>(w, x_q8, y, M, n_blocks, blockIdx.x, threadIdx.x >> 5, threadIdx.x & 31);
}

template <int DKS, bool IS_G32>
__global__ __attribute__((amdgpu_flat_work_group_size(DKS * 32, DKS * 32)))
void gemv_3bit_wperm_q8_wmma_dks_kernel(
    const uint8_t* __restrict__ w, const BlockQ8* __restrict__ x_q8, float* __restrict__ y,
    int32_t M, int32_t n_blocks, int32_t B)
{
    wperm3b_wmma_tile_dks_exec<DKS, IS_G32>(w, x_q8, y, M, n_blocks, B, blockIdx.x, threadIdx.x >> 5, threadIdx.x & 31);
}

template <int B, int DKS, bool IS_G32>
__global__ __attribute__((amdgpu_flat_work_group_size(DKS * 32, DKS * 32)))
void gemv_3bit_wperm_q8_dp4a_dks_pair_kernel(
    const uint8_t* __restrict__ w0, float* __restrict__ y0, int32_t M0,
    const uint8_t* __restrict__ w1, float* __restrict__ y1, int32_t M1,
    const BlockQ8* __restrict__ x_q8, int32_t n_blocks)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t t0 = M0 >> 4;
    if (static_cast<int32_t>(blockIdx.x) < t0) {
        wperm3b_dp4a_tile_dks_exec<B, DKS, IS_G32>(w0, x_q8, y0, M0, n_blocks, blockIdx.x, warp_id, lane);
    } else {
        wperm3b_dp4a_tile_dks_exec<B, DKS, IS_G32>(w1, x_q8, y1, M1, n_blocks, blockIdx.x - t0, warp_id, lane);
    }
}

template <int DKS, bool IS_G32>
__global__ __attribute__((amdgpu_flat_work_group_size(DKS * 32, DKS * 32)))
void gemv_3bit_wperm_q8_wmma_dks_pair_kernel(
    const uint8_t* __restrict__ w0, float* __restrict__ y0, int32_t M0,
    const uint8_t* __restrict__ w1, float* __restrict__ y1, int32_t M1,
    const BlockQ8* __restrict__ x_q8, int32_t n_blocks, int32_t B)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t t0 = M0 >> 4;
    if (static_cast<int32_t>(blockIdx.x) < t0) {
        wperm3b_wmma_tile_dks_exec<DKS, IS_G32>(w0, x_q8, y0, M0, n_blocks, B, blockIdx.x, warp_id, lane);
    } else {
        wperm3b_wmma_tile_dks_exec<DKS, IS_G32>(w1, x_q8, y1, M1, n_blocks, B, blockIdx.x - t0, warp_id, lane);
    }
}

// Fused 3-bit WPERM Gate + Up + SwiGLU + optional FWHT128 + BlockQ8 (128 rows/WG, 16 warps = 512 threads, DKS=2)
template <int B, bool IS_G32>
__global__ __attribute__((amdgpu_flat_work_group_size(512, 512)))
void gemv_3bit_wperm_q8_swiglu_q8_dp4a_kernel(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const BlockQ8* __restrict__ x_q8,
    BlockQ8* __restrict__ y_q8,
    int32_t n_blocks,
    int32_t n_out_blocks,
    bool rotate_out_fwht128)
{
    constexpr uint32_t TILE_B = IS_G32 ? 832u : 800u;
    __shared__ float s_gate[B][128];
    __shared__ float s_part[8][2][B][16];

    const int blk128   = blockIdx.x;
    const int warp_id  = threadIdx.x >> 5; // 0..15
    const int lane     = threadIdx.x & 31;
    const int sub_tile = warp_id >> 1;     // 0..7 (8 x 16 = 128 rows)
    const int k_split  = warp_id & 1;      // 0..1 (DKS = 2)
    const int sub      = lane & 15;
    const int half     = lane >> 4;
    const int half_byte = half * 8;
    const int n_k128   = n_blocks >> 2;
    const int m_tile   = (blk128 << 3) + sub_tile;

#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        const uint8_t* w_mat = (pass == 0) ? w_gate : w_up;
        const uint8_t* tile_ptr = detail::hoist_saddr_ptr(
            w_mat + static_cast<size_t>(m_tile) * n_k128 * TILE_B);
        float acc[B];
#pragma unroll
        for (int b = 0; b < B; ++b) acc[b] = 0.0f;

        for (int kt = k_split; kt < n_k128; kt += 2) {
            const uint32_t off = static_cast<uint32_t>(kt) * TILE_B;
            const uint4 q2 = *reinterpret_cast<const uint4*>(tile_ptr + off + lane * 16);
            const uint2 q1 = *reinterpret_cast<const uint2*>(tile_ptr + off + 512u + lane * 8);
            float dw0, dw1, dw2, dw3;
            load_3bit_dp4a_scales<IS_G32>(tile_ptr, off, sub, dw0, dw1, dw2, dw3);

            const int4 v0 = decode_3bit_16w<LUT_3B_I8_HI, LUT_3B_I8_LO>(q2.x, q1.x);
            const int4 v1 = decode_3bit_16w<LUT_3B_I8_HI, LUT_3B_I8_LO>(q2.y, q1.x >> 4);
            const int4 v2 = decode_3bit_16w<LUT_3B_I8_HI, LUT_3B_I8_LO>(q2.z, q1.y);
            const int4 v3 = decode_3bit_16w<LUT_3B_I8_HI, LUT_3B_I8_LO>(q2.w, q1.y >> 4);

            const int ib0 = kt * 4;
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const BlockQ8* xr = x_q8 + static_cast<size_t>(b) * n_blocks + ib0;
                auto dot_blk = [&](const int4& vw, const BlockQ8& xb) -> float {
                    const auto x_lo = *reinterpret_cast<const detail::u32x2_align4*>(xb.qs + half_byte);
                    const auto x_hi = *reinterpret_cast<const detail::u32x2_align4*>(xb.qs + 16 + half_byte);
                    int s = 0;
                    s = detail::dp4a_i8(vw.x, static_cast<int>(x_lo.x), s);
                    s = detail::dp4a_i8(vw.y, static_cast<int>(x_lo.y), s);
                    s = detail::dp4a_i8(vw.z, static_cast<int>(x_hi.x), s);
                    s = detail::dp4a_i8(vw.w, static_cast<int>(x_hi.y), s);
                    return xb.d * static_cast<float>(s);
                };
                acc[b] = fmaf(dw0, dot_blk(v0, xr[0]),
                         fmaf(dw1, dot_blk(v1, xr[1]),
                         fmaf(dw2, dot_blk(v2, xr[2]),
                         fmaf(dw3, dot_blk(v3, xr[3]), acc[b]))));
            }
        }

#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float sum = acc[b] + __shfl_xor(acc[b], 16, WARP_SIZE);
            if (half == 0) s_part[sub_tile][k_split][b][sub] = sum;
        }
        __syncthreads();

        if (pass == 0) {
            for (int idx = threadIdx.x; idx < B * 128; idx += 512) {
                const int b = idx >> 7;
                const int r128 = idx & 127;
                s_gate[b][r128] = s_part[r128 >> 4][0][b][r128 & 15] + s_part[r128 >> 4][1][b][r128 & 15];
            }
            __syncthreads();
        }
    }

    if (warp_id < B) {
        const int b = warp_id;
        float v4[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int r128 = r * 32 + lane;
            const float g = s_gate[b][r128];
            const float u = s_part[r128 >> 4][0][b][r128 & 15] + s_part[r128 >> 4][1][b][r128 & 15];
            v4[r] = (g / (1.0f + __expf(-g))) * u;
        }
        if (rotate_out_fwht128) {
            detail::wave32_fwht_inplace<128>(v4, lane);
        }
        BlockQ8* dst_row = y_q8 + static_cast<size_t>(b) * n_out_blocks + blk128 * 4;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            wave_store_act_block<false>(v4[r], dst_row + r, lane);
        }
    }
}

template <int MAX_B, bool IS_G32>
__global__ __attribute__((amdgpu_flat_work_group_size(512, 512)))
void gemv_3bit_wperm_q8_swiglu_q8_wmma_kernel(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const BlockQ8* __restrict__ x_q8,
    BlockQ8* __restrict__ y_q8,
    int32_t n_blocks,
    int32_t n_out_blocks,
    int32_t B,
    bool rotate_out_fwht128)
{
#if defined(__gfx1201__) || defined(__gfx1200__)
    constexpr uint32_t TILE_B = IS_G32 ? 832u : 800u;
    // Only 8 KiB (MAX_B=8) or 16 KiB (MAX_B=16) total LDS -> 4 WGs/WGP (128 concurrent WGs = 1 wave for 78 blocks!)
    __shared__ float s_gate[MAX_B][128];
    __shared__ float s_up[MAX_B][128];

    const int blk128    = blockIdx.x;
    const int warp_id   = threadIdx.x >> 5;
    const int lane      = threadIdx.x & 31;
    const int sub_tile  = warp_id >> 1;
    const int k_split   = warp_id & 1;
    const int sub       = lane & 15;
    const int half      = lane >> 4;
    const int half_byte = half * 8;
    const int n_k128    = n_blocks >> 2;
    const int m_tile    = (blk128 << 3) + sub_tile;

    const int bt_safe = (sub < B) ? sub : (B - 1);
    const BlockQ8* x_row = x_q8 + static_cast<size_t>(bt_safe) * n_blocks;

#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        const uint8_t* w_mat = (pass == 0) ? w_gate : w_up;
        const uint8_t* tile_ptr = detail::hoist_saddr_ptr(
            w_mat + static_cast<size_t>(m_tile) * n_k128 * TILE_B);
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        if (k_split < n_k128) {
            const uint32_t off0 = static_cast<uint32_t>(k_split) * TILE_B;
            uint4 q2_cur = *reinterpret_cast<const uint4*>(tile_ptr + off0 + lane * 16);
            uint2 q1_cur = *reinterpret_cast<const uint2*>(tile_ptr + off0 + 512u + lane * 8);

            for (int kt = k_split; kt < n_k128; kt += 2) {
                const uint32_t off = static_cast<uint32_t>(kt) * TILE_B;
                uint4 q2_nxt = {0u, 0u, 0u, 0u};
                uint2 q1_nxt = {0u, 0u};
                if (kt + 2 < n_k128) {
                    const uint32_t offn = static_cast<uint32_t>(kt + 2) * TILE_B;
                    q2_nxt = *reinterpret_cast<const uint4*>(tile_ptr + offn + lane * 16);
                    q1_nxt = *reinterpret_cast<const uint2*>(tile_ptr + offn + 512u + lane * 8);
                }

                const int4 v0 = decode_3bit_16w<LUT_3B_I8_HI, LUT_3B_I8_LO>(q2_cur.x, q1_cur.x);
                const int4 v1 = decode_3bit_16w<LUT_3B_I8_HI, LUT_3B_I8_LO>(q2_cur.y, q1_cur.x >> 4);
                const int4 v2 = decode_3bit_16w<LUT_3B_I8_HI, LUT_3B_I8_LO>(q2_cur.z, q1_cur.y);
                const int4 v3 = decode_3bit_16w<LUT_3B_I8_HI, LUT_3B_I8_LO>(q2_cur.w, q1_cur.y >> 4);

                const int ib0 = kt * 4;
                auto wmma_blk = [&](const int4& vw, const BlockQ8& xb) -> wperm3b_i32x8 {
                    const wperm3b_i32x2 a_k0 = {vw.x, vw.y};
                    const wperm3b_i32x2 a_k1 = {vw.z, vw.w};
                    const auto b_lo = *reinterpret_cast<const detail::u32x2_align4*>(xb.qs + half_byte);
                    const auto b_hi = *reinterpret_cast<const detail::u32x2_align4*>(xb.qs + 16 + half_byte);
                    const wperm3b_i32x2 b_k0 = {static_cast<int32_t>(b_lo.x), static_cast<int32_t>(b_lo.y)};
                    const wperm3b_i32x2 b_k1 = {static_cast<int32_t>(b_hi.x), static_cast<int32_t>(b_hi.y)};
                    wperm3b_i32x8 c = {0, 0, 0, 0, 0, 0, 0, 0};
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_k0, true, b_k0, c, false);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_k1, true, b_k1, c, false);
                    return c;
                };

                const BlockQ8& xb0 = x_row[ib0 + 0];
                const BlockQ8& xb1 = x_row[ib0 + 1];
                const BlockQ8& xb2 = x_row[ib0 + 2];
                const BlockQ8& xb3 = x_row[ib0 + 3];
                const wperm3b_i32x8 c0 = wmma_blk(v0, xb0);
                const wperm3b_i32x8 c1 = wmma_blk(v1, xb1);
                const wperm3b_i32x8 c2 = wmma_blk(v2, xb2);
                const wperm3b_i32x8 c3 = wmma_blk(v3, xb3);

                if constexpr (!IS_G32) {
                    const uint4 sc_h8 = *reinterpret_cast<const uint4*>(tile_ptr + off + 768u + half * 16);
                    const __half* hp = reinterpret_cast<const __half*>(&sc_h8);
#pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        const float dw = __half2float(hp[g]);
                        const float s_dot = fmaf(xb0.d, static_cast<float>(c0[g]),
                                            fmaf(xb1.d, static_cast<float>(c1[g]),
                                            fmaf(xb2.d, static_cast<float>(c2[g]),
                                                 xb3.d * static_cast<float>(c3[g]))));
                        acc[g] = fmaf(dw, s_dot, acc[g]);
                    }
                } else {
                    uint64_t sc0, sc1, sc2, sc3;
                    std::memcpy(&sc0, tile_ptr + off + 768u + half_byte, 8);
                    std::memcpy(&sc1, tile_ptr + off + 784u + half_byte, 8);
                    std::memcpy(&sc2, tile_ptr + off + 800u + half_byte, 8);
                    std::memcpy(&sc3, tile_ptr + off + 816u + half_byte, 8);
#pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        const float dw0 = detail::ue4m3_half_finite_to_f32(static_cast<uint8_t>((sc0 >> (g * 8)) & 0xFFu));
                        const float dw1 = detail::ue4m3_half_finite_to_f32(static_cast<uint8_t>((sc1 >> (g * 8)) & 0xFFu));
                        const float dw2 = detail::ue4m3_half_finite_to_f32(static_cast<uint8_t>((sc2 >> (g * 8)) & 0xFFu));
                        const float dw3 = detail::ue4m3_half_finite_to_f32(static_cast<uint8_t>((sc3 >> (g * 8)) & 0xFFu));
                        acc[g] = fmaf(dw0 * xb0.d, static_cast<float>(c0[g]),
                                 fmaf(dw1 * xb1.d, static_cast<float>(c1[g]),
                                 fmaf(dw2 * xb2.d, static_cast<float>(c2[g]),
                                 fmaf(dw3 * xb3.d, static_cast<float>(c3[g]), acc[g]))));
                    }
                }

                q2_cur = q2_nxt;
                q1_cur = q1_nxt;
            }
        }

        auto& s_dst = (pass == 0) ? s_gate : s_up;
        const int col0 = (sub_tile << 4) + half * 8;
        if (k_split == 0 && sub < B) {
#pragma unroll
            for (int g = 0; g < 8; ++g) s_dst[sub][col0 + g] = acc[g];
        }
        __syncthreads();
        if (k_split == 1 && sub < B) {
#pragma unroll
            for (int g = 0; g < 8; ++g) s_dst[sub][col0 + g] += acc[g];
        }
        __syncthreads();
    }

    if (warp_id < B) {
        const int b = warp_id;
        float v4[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int r128 = r * 32 + lane;
            const float g = s_gate[b][r128];
            const float u = s_up[b][r128];
            v4[r] = (g / (1.0f + __expf(-g))) * u;
        }
        if (rotate_out_fwht128) {
            detail::wave32_fwht_inplace<128>(v4, lane);
        }
        BlockQ8* dst_row = y_q8 + static_cast<size_t>(b) * n_out_blocks + blk128 * 4;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            wave_store_act_block<false>(v4[r], dst_row + r, lane);
        }
    }
#endif
}

// Cooperative Tiled 3-bit WPERM x FP8 E4M3FN WMMA Prefill Body (BM=32 tokens, BN=64 rows, 8 warps = 256 threads)
template <bool IS_G32>
__device__ __forceinline__ void gemm_3bit_wperm_fp8_wmma_body(
    const uint8_t* __restrict__ w_3bit,
    const BlockQ8* __restrict__ x_fp8,
    float* __restrict__ y,
    int32_t M,
    int32_t K,
    int32_t m_base,
    int32_t b_base)
{
#if defined(__gfx1201__) || defined(__gfx1200__)
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int WN = 4;
    constexpr uint32_t TILE_B = IS_G32 ? 832u : 800u;

    __shared__ alignas(16) uint4 s_a[BM][8];
    __shared__ float s_da[4][BM + 4];
    __shared__ alignas(16) uint4 s_b[4][4][32];
    __shared__ float s_db[4][4][16];

    const int tid     = threadIdx.x; // 0..255
    const int warp_id = tid >> 5;    // 0..7
    const int lane    = tid & 31;
    const int sub     = lane & 15;
    const int half    = lane >> 4;
    const int wm      = warp_id / WN; // 0..1
    const int wn      = warp_id % WN; // 0..3

    const int n_blocks = K >> 5;
    const int n_k128   = K >> 7;
    const int n_tiles_m = M >> 4;

    // 256 threads load 32 tokens x 4 blocks = 128 BlockQ8 structs -> tid < 128 loads 1 BlockQ8!
    const int a_tok = tid >> 2;
    const int a_blk = tid & 3;
    const BlockQ8* a_base_ptr = (tid < 128)
        ? (x_fp8 + static_cast<size_t>(b_base + a_tok) * n_blocks + a_blk)
        : nullptr;

    // Warps 0..3 each load 1 16x128 3-bit SuperTile for (m_base >> 4) + warp_id
    const int mt_b = (m_base >> 4) + warp_id;
    const bool b_loader = (warp_id < 4) && (mt_b < n_tiles_m);
    const uint8_t* b_tile_ptr = b_loader
        ? detail::hoist_saddr_ptr(w_3bit + static_cast<size_t>(mt_b) * n_k128 * TILE_B)
        : nullptr;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int kt = 0; kt < n_k128; ++kt) {
        if (tid < 128) {
            const BlockQ8& xb = a_base_ptr[kt * 4];
            const auto* xv = reinterpret_cast<const detail::u32x4_align4*>(xb.qs);
            const detail::u32x4_align4 lo = xv[0];
            const detail::u32x4_align4 hi = xv[1];
            const int swz = (a_tok >> 1) & 3;
            s_a[a_tok][(2 * a_blk + 0) ^ swz] = make_uint4(lo.x, lo.y, hi.x, hi.y);
            s_a[a_tok][(2 * a_blk + 1) ^ swz] = make_uint4(lo.z, lo.w, hi.z, hi.w);
            s_da[a_blk][a_tok] = xb.d;
        }
        if (warp_id < 4) {
            if (b_loader) {
                const uint32_t off = static_cast<uint32_t>(kt) * TILE_B;
                const uint4 q2 = *reinterpret_cast<const uint4*>(b_tile_ptr + off + lane * 16);
                const uint2 q1 = *reinterpret_cast<const uint2*>(b_tile_ptr + off + 512u + lane * 8);
                const int4 v0 = decode_3bit_16w<LUT_3B_FP8_HI, LUT_3B_FP8_LO>(q2.x, q1.x);
                const int4 v1 = decode_3bit_16w<LUT_3B_FP8_HI, LUT_3B_FP8_LO>(q2.y, q1.x >> 4);
                const int4 v2 = decode_3bit_16w<LUT_3B_FP8_HI, LUT_3B_FP8_LO>(q2.z, q1.y);
                const int4 v3 = decode_3bit_16w<LUT_3B_FP8_HI, LUT_3B_FP8_LO>(q2.w, q1.y >> 4);
                s_b[warp_id][0][lane] = make_uint4(v0.x, v0.y, v0.z, v0.w);
                s_b[warp_id][1][lane] = make_uint4(v1.x, v1.y, v1.z, v1.w);
                s_b[warp_id][2][lane] = make_uint4(v2.x, v2.y, v2.z, v2.w);
                s_b[warp_id][3][lane] = make_uint4(v3.x, v3.y, v3.z, v3.w);
                if (half == 0) {
                    float dw0, dw1, dw2, dw3;
                    load_3bit_dp4a_scales<IS_G32>(b_tile_ptr, off, sub, dw0, dw1, dw2, dw3);
                    s_db[warp_id][0][sub] = dw0;
                    s_db[warp_id][1][sub] = dw1;
                    s_db[warp_id][2][sub] = dw2;
                    s_db[warp_id][3][sub] = dw3;
                }
            } else {
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    s_b[warp_id][bi][lane] = make_uint4(0u, 0u, 0u, 0u);
                    if (half == 0) s_db[warp_id][bi][sub] = 0.0f;
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const int a_row = wm * 16 + sub;
            const uint4 ua = s_a[a_row][(2 * bi + half) ^ ((a_row >> 1) & 3)];
            const wperm3b_i32x2 a0 = {static_cast<int32_t>(ua.x), static_cast<int32_t>(ua.y)};
            const wperm3b_i32x2 a1 = {static_cast<int32_t>(ua.z), static_cast<int32_t>(ua.w)};
            const uint4 ub = s_b[wn][bi][lane];
            const wperm3b_i32x2 b0 = {static_cast<int32_t>(ub.x), static_cast<int32_t>(ub.y)};
            const wperm3b_i32x2 b1 = {static_cast<int32_t>(ub.z), static_cast<int32_t>(ub.w)};
            const float db = s_db[wn][bi][sub];

            wperm3b_f32x8 c = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, c);
            c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1, c);

            const int da_base = wm * 16 + half * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i] = fmaf(s_da[bi][da_base + i] * db, c[i], acc[i]);
            }
        }
        __syncthreads();
    }

    const int b_row0 = b_base + wm * 16 + half * 8;
    const int m_out  = m_base + wn * 16 + sub;
    if (m_out < M) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            y[static_cast<size_t>(b_row0 + i) * M + m_out] = acc[i];
        }
    }
#endif
}

// High-throughput BM=64 tokens x BN=128 rows (TM=2, TN=2, 27.1 KiB <= 32 KiB LDS) 3-bit x FP8 WMMA Prefill Body
template <bool IS_G32>
__device__ __forceinline__ void gemm_3bit_wperm_fp8_wmma_64x128_body(
    const uint8_t* __restrict__ w_3bit,
    const BlockQ8* __restrict__ x_fp8,
    float* __restrict__ y,
    int32_t M,
    int32_t K,
    int32_t m_base,
    int32_t b_base)
{
#if defined(__gfx1201__) || defined(__gfx1200__)
    constexpr int BM = 64;
    constexpr int WN = 4;
    constexpr uint32_t TILE_B = IS_G32 ? 832u : 800u;

    __shared__ alignas(16) uint4 s_a[BM][8];
    __shared__ float s_da[4][BM + 4];
    __shared__ alignas(16) uint4 s_b[8][4][32];
    __shared__ float s_db[8][4][16];

    const int tid     = threadIdx.x; // 0..255
    const int warp_id = tid >> 5;    // 0..7
    const int lane    = tid & 31;
    const int sub     = lane & 15;
    const int half    = lane >> 4;
    const int wm      = warp_id / WN; // 0..1 (each covers 2x16 = 32 tokens)
    const int wn      = warp_id % WN; // 0..3 (each covers 2x16 = 32 rows)

    const int n_blocks  = K >> 5;
    const int n_k128    = K >> 7;
    const int n_tiles_m = M >> 4;

    // 256 threads load 64 tokens x 4 blocks = 256 BlockQ8 structs (1 BlockQ8/thread!)
    const int a_tok = tid >> 2;
    const int a_blk = tid & 3;
    const BlockQ8* a_base_ptr = x_fp8 + static_cast<size_t>(b_base + a_tok) * n_blocks + a_blk;

    // All 8 warps each load 1 16x128 3-bit SuperTile (8 x 16 = 128 rows!)
    const int mt_b = (m_base >> 4) + warp_id;
    const bool b_loader = (mt_b < n_tiles_m);
    const uint8_t* b_tile_ptr = b_loader
        ? detail::hoist_saddr_ptr(w_3bit + static_cast<size_t>(mt_b) * n_k128 * TILE_B)
        : nullptr;

    float acc[2][2][8];
#pragma unroll
    for (int tm = 0; tm < 2; ++tm)
#pragma unroll
        for (int tn = 0; tn < 2; ++tn)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[tm][tn][i] = 0.0f;

    for (int kt = 0; kt < n_k128; ++kt) {
        {
            const BlockQ8& xb = a_base_ptr[kt * 4];
            const auto* xv = reinterpret_cast<const detail::u32x4_align4*>(xb.qs);
            const detail::u32x4_align4 lo = xv[0];
            const detail::u32x4_align4 hi = xv[1];
            const int swz = (a_tok >> 1) & 3;
            s_a[a_tok][(2 * a_blk + 0) ^ swz] = make_uint4(lo.x, lo.y, hi.x, hi.y);
            s_a[a_tok][(2 * a_blk + 1) ^ swz] = make_uint4(lo.z, lo.w, hi.z, hi.w);
            s_da[a_blk][a_tok] = xb.d;
        }
        if (b_loader) {
            const uint32_t off = static_cast<uint32_t>(kt) * TILE_B;
            const uint4 q2 = *reinterpret_cast<const uint4*>(b_tile_ptr + off + lane * 16);
            const uint2 q1 = *reinterpret_cast<const uint2*>(b_tile_ptr + off + 512u + lane * 8);
            const int4 v0 = decode_3bit_16w<LUT_3B_FP8_HI, LUT_3B_FP8_LO>(q2.x, q1.x);
            const int4 v1 = decode_3bit_16w<LUT_3B_FP8_HI, LUT_3B_FP8_LO>(q2.y, q1.x >> 4);
            const int4 v2 = decode_3bit_16w<LUT_3B_FP8_HI, LUT_3B_FP8_LO>(q2.z, q1.y);
            const int4 v3 = decode_3bit_16w<LUT_3B_FP8_HI, LUT_3B_FP8_LO>(q2.w, q1.y >> 4);
            s_b[warp_id][0][lane] = make_uint4(v0.x, v0.y, v0.z, v0.w);
            s_b[warp_id][1][lane] = make_uint4(v1.x, v1.y, v1.z, v1.w);
            s_b[warp_id][2][lane] = make_uint4(v2.x, v2.y, v2.z, v2.w);
            s_b[warp_id][3][lane] = make_uint4(v3.x, v3.y, v3.z, v3.w);
            if (half == 0) {
                float dw0, dw1, dw2, dw3;
                load_3bit_dp4a_scales<IS_G32>(b_tile_ptr, off, sub, dw0, dw1, dw2, dw3);
                s_db[warp_id][0][sub] = dw0;
                s_db[warp_id][1][sub] = dw1;
                s_db[warp_id][2][sub] = dw2;
                s_db[warp_id][3][sub] = dw3;
            }
        } else {
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                s_b[warp_id][bi][lane] = make_uint4(0u, 0u, 0u, 0u);
                if (half == 0) s_db[warp_id][bi][sub] = 0.0f;
            }
        }
        __syncthreads();

#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            wperm3b_i32x2 a0[2], a1[2], b0[2], b1[2];
            float db[2];
#pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                const int a_row = (wm * 2 + tm) * 16 + sub;
                const uint4 ua = s_a[a_row][(2 * bi + half) ^ ((a_row >> 1) & 3)];
                a0[tm] = {static_cast<int32_t>(ua.x), static_cast<int32_t>(ua.y)};
                a1[tm] = {static_cast<int32_t>(ua.z), static_cast<int32_t>(ua.w)};
            }
#pragma unroll
            for (int tn = 0; tn < 2; ++tn) {
                const int bn_idx = wn * 2 + tn;
                const uint4 ub = s_b[bn_idx][bi][lane];
                b0[tn] = {static_cast<int32_t>(ub.x), static_cast<int32_t>(ub.y)};
                b1[tn] = {static_cast<int32_t>(ub.z), static_cast<int32_t>(ub.w)};
                db[tn] = s_db[bn_idx][bi][sub];
            }
#pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                const int da_base = (wm * 2 + tm) * 16 + half * 8;
#pragma unroll
                for (int tn = 0; tn < 2; ++tn) {
                    wperm3b_f32x8 c = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0[tm], b0[tn], c);
                    c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1[tm], b1[tn], c);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[tm][tn][i] = fmaf(s_da[bi][da_base + i] * db[tn], c[i], acc[tm][tn][i]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
        const int b_row0 = b_base + (wm * 2 + tm) * 16 + half * 8;
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            const int m_out = m_base + (wn * 2 + tn) * 16 + sub;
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

template <bool IS_G32>
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_3bit_wperm_fp8_wmma_64x128_kernel(
    const uint8_t* __restrict__ w_3bit,
    const BlockQ8* __restrict__ x_fp8,
    float* __restrict__ y,
    int32_t M,
    int32_t K)
{
    gemm_3bit_wperm_fp8_wmma_64x128_body<IS_G32>(w_3bit, x_fp8, y, M, K, blockIdx.x * 128, blockIdx.y * 64);
}

template <bool IS_G32>
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_3bit_wperm_fp8_wmma_64x128_pair_kernel(
    const uint8_t* __restrict__ w0, float* __restrict__ y0, int32_t M0,
    const uint8_t* __restrict__ w1, float* __restrict__ y1, int32_t M1,
    const BlockQ8* __restrict__ x_fp8,
    int32_t K)
{
    const int32_t g0 = M0 / 128;
    if (static_cast<int32_t>(blockIdx.x) < g0) {
        gemm_3bit_wperm_fp8_wmma_64x128_body<IS_G32>(w0, x_fp8, y0, M0, K, blockIdx.x * 128, blockIdx.y * 64);
    } else {
        gemm_3bit_wperm_fp8_wmma_64x128_body<IS_G32>(w1, x_fp8, y1, M1, K, (blockIdx.x - g0) * 128, blockIdx.y * 64);
    }
}

template <bool IS_G32>
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_3bit_wperm_fp8_wmma_kernel(
    const uint8_t* __restrict__ w_3bit,
    const BlockQ8* __restrict__ x_fp8,
    float* __restrict__ y,
    int32_t M,
    int32_t K)
{
    gemm_3bit_wperm_fp8_wmma_body<IS_G32>(w_3bit, x_fp8, y, M, K, blockIdx.x * 64, blockIdx.y * 32);
}

template <bool IS_G32>
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_3bit_wperm_fp8_wmma_pair_kernel(
    const uint8_t* __restrict__ w0, float* __restrict__ y0, int32_t M0,
    const uint8_t* __restrict__ w1, float* __restrict__ y1, int32_t M1,
    const BlockQ8* __restrict__ x_fp8,
    int32_t K)
{
    const int32_t g0 = M0 / 64;
    if (static_cast<int32_t>(blockIdx.x) < g0) {
        gemm_3bit_wperm_fp8_wmma_body<IS_G32>(w0, x_fp8, y0, M0, K, blockIdx.x * 64, blockIdx.y * 32);
    } else {
        gemm_3bit_wperm_fp8_wmma_body<IS_G32>(w1, x_fp8, y1, M1, K, (blockIdx.x - g0) * 64, blockIdx.y * 32);
    }
}

template <int DKS, bool IS_G32>
void launch_3bit_single_dks(
    const uint8_t* w, const BlockQ8* x_q8, float* y, int32_t M, int32_t n_blocks, int32_t B, hipStream_t stream)
{
    const int32_t n_tiles = M >> 4;
    const dim3 block(DKS * WARP_SIZE);
    switch (B) {
        case 1: gemv_3bit_wperm_q8_dp4a_dks_kernel<1, DKS, IS_G32><<<n_tiles, block, 0, stream>>>(w, x_q8, y, M, n_blocks); break;
        case 2: gemv_3bit_wperm_q8_dp4a_dks_kernel<2, DKS, IS_G32><<<n_tiles, block, 0, stream>>>(w, x_q8, y, M, n_blocks); break;
        case 3: gemv_3bit_wperm_q8_dp4a_dks_kernel<3, DKS, IS_G32><<<n_tiles, block, 0, stream>>>(w, x_q8, y, M, n_blocks); break;
        case 4: gemv_3bit_wperm_q8_dp4a_dks_kernel<4, DKS, IS_G32><<<n_tiles, block, 0, stream>>>(w, x_q8, y, M, n_blocks); break;
        default: gemv_3bit_wperm_q8_wmma_dks_kernel<DKS, IS_G32><<<n_tiles, block, 0, stream>>>(w, x_q8, y, M, n_blocks, B); break;
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

template <int DKS, bool IS_G32>
void launch_3bit_pair_dks(
    const uint8_t* w0, float* y0, int32_t M0,
    const uint8_t* w1, float* y1, int32_t M1,
    const BlockQ8* x_q8, int32_t n_blocks, int32_t B, hipStream_t stream)
{
    const int32_t total_tiles = (M0 + M1) >> 4;
    const dim3 block(DKS * WARP_SIZE);
    switch (B) {
        case 1: gemv_3bit_wperm_q8_dp4a_dks_pair_kernel<1, DKS, IS_G32><<<total_tiles, block, 0, stream>>>(w0, y0, M0, w1, y1, M1, x_q8, n_blocks); break;
        case 2: gemv_3bit_wperm_q8_dp4a_dks_pair_kernel<2, DKS, IS_G32><<<total_tiles, block, 0, stream>>>(w0, y0, M0, w1, y1, M1, x_q8, n_blocks); break;
        case 3: gemv_3bit_wperm_q8_dp4a_dks_pair_kernel<3, DKS, IS_G32><<<total_tiles, block, 0, stream>>>(w0, y0, M0, w1, y1, M1, x_q8, n_blocks); break;
        case 4: gemv_3bit_wperm_q8_dp4a_dks_pair_kernel<4, DKS, IS_G32><<<total_tiles, block, 0, stream>>>(w0, y0, M0, w1, y1, M1, x_q8, n_blocks); break;
        default: gemv_3bit_wperm_q8_wmma_dks_pair_kernel<DKS, IS_G32><<<total_tiles, block, 0, stream>>>(w0, y0, M0, w1, y1, M1, x_q8, n_blocks, B); break;
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

} // namespace

void launch_quantize_f32_to_3bit_wperm(
    const float* d_src_f32, void* d_dst_3bit, int32_t M, int32_t K,
    bool is_g32, bool apply_fwht128, hipStream_t stream)
{
    if ((M & 15) != 0 || (K & 127) != 0) {
        std::fprintf(stderr, "launch_quantize_f32_to_3bit_wperm requires M%%16==0 && K%%128==0 (M=%d K=%d)\n", M, K);
        std::abort();
    }
    constexpr int WPB = 4;
    const int total_tiles = (M >> 4) * (K >> 7);
    const int grid = (total_tiles + WPB - 1) / WPB;
    if (is_g32) {
        encode_to_3bit_wperm_kernel<WPB, true, false><<<grid, WPB * WARP_SIZE, 0, stream>>>(
            d_src_f32, static_cast<uint8_t*>(d_dst_3bit), M, K, apply_fwht128);
    } else {
        encode_to_3bit_wperm_kernel<WPB, false, false><<<grid, WPB * WARP_SIZE, 0, stream>>>(
            d_src_f32, static_cast<uint8_t*>(d_dst_3bit), M, K, apply_fwht128);
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_transcode_rocmfp4_v1_to_3bit_wperm(
    const void* d_src_fp4_v1, void* d_dst_3bit, int32_t M, int32_t K,
    bool is_g32, bool apply_fwht128, hipStream_t stream)
{
    if ((M & 15) != 0 || (K & 127) != 0) {
        std::fprintf(stderr, "launch_transcode_rocmfp4_v1_to_3bit_wperm requires M%%16==0 && K%%128==0 (M=%d K=%d)\n", M, K);
        std::abort();
    }
    constexpr int WPB = 4;
    const int total_tiles = (M >> 4) * (K >> 7);
    const int grid = (total_tiles + WPB - 1) / WPB;
    if (is_g32) {
        encode_to_3bit_wperm_kernel<WPB, true, true><<<grid, WPB * WARP_SIZE, 0, stream>>>(
            d_src_fp4_v1, static_cast<uint8_t*>(d_dst_3bit), M, K, apply_fwht128);
    } else {
        encode_to_3bit_wperm_kernel<WPB, false, true><<<grid, WPB * WARP_SIZE, 0, stream>>>(
            d_src_fp4_v1, static_cast<uint8_t*>(d_dst_3bit), M, K, apply_fwht128);
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_gemv_3bit_wperm_q8_batch(
    const void* d_w_3bit, const BlockQ8* d_x_q8, float* d_y,
    int32_t M, int32_t K, int32_t B, bool is_g32, hipStream_t stream)
{
    const auto* w = static_cast<const uint8_t*>(d_w_3bit);
    const int32_t n_blocks = K >> 5;
    const int32_t n_tiles = M >> 4;
    const int32_t n_k128 = K >> 7;
    if (is_g32) {
        if (n_tiles <= 640 && n_k128 >= 16) { launch_3bit_single_dks<8, true>(w, d_x_q8, d_y, M, n_blocks, B, stream); return; }
        if (n_k128 >= 8)                    { launch_3bit_single_dks<4, true>(w, d_x_q8, d_y, M, n_blocks, B, stream); return; }
        launch_3bit_single_dks<1, true>(w, d_x_q8, d_y, M, n_blocks, B, stream);
    } else {
        if (n_tiles <= 640 && n_k128 >= 16) { launch_3bit_single_dks<8, false>(w, d_x_q8, d_y, M, n_blocks, B, stream); return; }
        if (n_k128 >= 8)                    { launch_3bit_single_dks<4, false>(w, d_x_q8, d_y, M, n_blocks, B, stream); return; }
        launch_3bit_single_dks<1, false>(w, d_x_q8, d_y, M, n_blocks, B, stream);
    }
}

void launch_gemv_3bit_wperm_q8_pair_batch(
    const void* d_w0_3bit, float* d_y0, int32_t M0,
    const void* d_w1_3bit, float* d_y1, int32_t M1,
    const BlockQ8* d_x_q8, int32_t K, int32_t B, bool is_g32, hipStream_t stream)
{
    const auto* w0 = static_cast<const uint8_t*>(d_w0_3bit);
    const auto* w1 = static_cast<const uint8_t*>(d_w1_3bit);
    const int32_t n_blocks = K >> 5;
    const int32_t n_k128 = K >> 7;
    if (is_g32) {
        if (n_k128 >= 8) launch_3bit_pair_dks<4, true>(w0, d_y0, M0, w1, d_y1, M1, d_x_q8, n_blocks, B, stream);
        else             launch_3bit_pair_dks<1, true>(w0, d_y0, M0, w1, d_y1, M1, d_x_q8, n_blocks, B, stream);
    } else {
        if (n_k128 >= 8) launch_3bit_pair_dks<4, false>(w0, d_y0, M0, w1, d_y1, M1, d_x_q8, n_blocks, B, stream);
        else             launch_3bit_pair_dks<1, false>(w0, d_y0, M0, w1, d_y1, M1, d_x_q8, n_blocks, B, stream);
    }
}

void launch_gemv_3bit_wperm_q8_swiglu_q8_batch(
    const void* d_w_gate_3bit, const void* d_w_up_3bit,
    const BlockQ8* d_x_q8, BlockQ8* d_y_q8,
    int32_t M, int32_t K, int32_t B,
    bool is_g32, bool rotate_out_fwht128, hipStream_t stream)
{
    if ((M & 127) != 0 || (K & 127) != 0 || B < 1 || B > 16) {
        std::fprintf(stderr, "launch_gemv_3bit_wperm_q8_swiglu_q8_batch invalid shape M=%d K=%d B=%d\n", M, K, B);
        std::abort();
    }
    const auto* wg = static_cast<const uint8_t*>(d_w_gate_3bit);
    const auto* wu = static_cast<const uint8_t*>(d_w_up_3bit);
    const int32_t n_blocks = K >> 5;
    const int32_t n_out_blocks = M >> 5;
    const int32_t n_blk128 = M >> 7;
    auto run = [&]<bool G32>() {
        switch (B) {
            case 1: gemv_3bit_wperm_q8_swiglu_q8_dp4a_kernel<1, G32><<<n_blk128, 512, 0, stream>>>(wg, wu, d_x_q8, d_y_q8, n_blocks, n_out_blocks, rotate_out_fwht128); break;
            case 2: gemv_3bit_wperm_q8_swiglu_q8_dp4a_kernel<2, G32><<<n_blk128, 512, 0, stream>>>(wg, wu, d_x_q8, d_y_q8, n_blocks, n_out_blocks, rotate_out_fwht128); break;
            case 3: gemv_3bit_wperm_q8_swiglu_q8_dp4a_kernel<3, G32><<<n_blk128, 512, 0, stream>>>(wg, wu, d_x_q8, d_y_q8, n_blocks, n_out_blocks, rotate_out_fwht128); break;
            case 4: gemv_3bit_wperm_q8_swiglu_q8_dp4a_kernel<4, G32><<<n_blk128, 512, 0, stream>>>(wg, wu, d_x_q8, d_y_q8, n_blocks, n_out_blocks, rotate_out_fwht128); break;
            default:
                if (B <= 8) {
                    gemv_3bit_wperm_q8_swiglu_q8_wmma_kernel<8, G32><<<n_blk128, 512, 0, stream>>>(wg, wu, d_x_q8, d_y_q8, n_blocks, n_out_blocks, B, rotate_out_fwht128);
                } else {
                    gemv_3bit_wperm_q8_swiglu_q8_wmma_kernel<16, G32><<<n_blk128, 512, 0, stream>>>(wg, wu, d_x_q8, d_y_q8, n_blocks, n_out_blocks, B, rotate_out_fwht128);
                }
                break;
        }
    };
    if (is_g32) run.template operator()<true>();
    else        run.template operator()<false>();
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_gemm_3bit_wperm_fp8_batch(
    const void* d_w_3bit, const BlockQ8* d_x_fp8, float* d_y,
    int32_t M, int32_t K, int32_t B, bool is_g32, hipStream_t stream)
{
    if ((M & 63) != 0 || (K & 127) != 0 || (B & 31) != 0 || B < 32) {
        std::fprintf(stderr, "launch_gemm_3bit_wperm_fp8_batch invalid shape M=%d K=%d B=%d\n", M, K, B);
        std::abort();
    }
    if ((B & 63) == 0 && (M & 127) == 0) {
        const dim3 grid(M / 128, B / 64);
        if (is_g32) {
            gemm_3bit_wperm_fp8_wmma_64x128_kernel<true><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(d_w_3bit), d_x_fp8, d_y, M, K);
        } else {
            gemm_3bit_wperm_fp8_wmma_64x128_kernel<false><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(d_w_3bit), d_x_fp8, d_y, M, K);
        }
        ARKUNA_HIP_CHECK(hipGetLastError());
        return;
    }
    const dim3 grid(M / 64, B / 32);
    if (is_g32) {
        gemm_3bit_wperm_fp8_wmma_kernel<true><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(d_w_3bit), d_x_fp8, d_y, M, K);
    } else {
        gemm_3bit_wperm_fp8_wmma_kernel<false><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(d_w_3bit), d_x_fp8, d_y, M, K);
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_gemm_3bit_wperm_fp8_pair_batch(
    const void* d_w0_3bit, float* d_y0, int32_t M0,
    const void* d_w1_3bit, float* d_y1, int32_t M1,
    const BlockQ8* d_x_fp8, int32_t K, int32_t B, bool is_g32, hipStream_t stream)
{
    if ((M0 & 63) != 0 || (M1 & 63) != 0 || (K & 127) != 0 || (B & 31) != 0 || B < 32) {
        std::fprintf(stderr, "launch_gemm_3bit_wperm_fp8_pair_batch invalid shape M0=%d M1=%d K=%d B=%d\n", M0, M1, K, B);
        std::abort();
    }
    if ((B & 63) == 0 && (M0 & 127) == 0 && (M1 & 127) == 0) {
        const dim3 grid((M0 + M1) / 128, B / 64);
        if (is_g32) {
            gemm_3bit_wperm_fp8_wmma_64x128_pair_kernel<true><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(d_w0_3bit), d_y0, M0,
                static_cast<const uint8_t*>(d_w1_3bit), d_y1, M1, d_x_fp8, K);
        } else {
            gemm_3bit_wperm_fp8_wmma_64x128_pair_kernel<false><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(d_w0_3bit), d_y0, M0,
                static_cast<const uint8_t*>(d_w1_3bit), d_y1, M1, d_x_fp8, K);
        }
        ARKUNA_HIP_CHECK(hipGetLastError());
        return;
    }
    const dim3 grid((M0 + M1) / 64, B / 32);
    if (is_g32) {
        gemm_3bit_wperm_fp8_wmma_pair_kernel<true><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(d_w0_3bit), d_y0, M0,
            static_cast<const uint8_t*>(d_w1_3bit), d_y1, M1, d_x_fp8, K);
    } else {
        gemm_3bit_wperm_fp8_wmma_pair_kernel<false><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(d_w0_3bit), d_y0, M0,
            static_cast<const uint8_t*>(d_w1_3bit), d_y1, M1, d_x_fp8, K);
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

// ============================================================================
// Shared-Prefix Mini-Thought Fork Kernels (K=2..8 parallel branches)
// ============================================================================
namespace {

__global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
void muse_fused_qkv_gqa_fork_gated_q8_batch_dev_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const __half* __restrict__ k_prefix,
    const __half* __restrict__ v_prefix,
    __half* __restrict__ k_fork,
    __half* __restrict__ v_fork,
    const float* __restrict__ gate_in,
    BlockQ8* __restrict__ q8_out,
    const int32_t* __restrict__ d_fork_params,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t prefix_cache_capacity,
    int32_t delta_cap,
    int32_t swa_window,
    float rope_theta,
    float qk_scale_factor,
    float eps,
    float attn_scale)
{
    constexpr int HEAD_DIM = 128;
    constexpr int HALF_DIM = 64;
    constexpr int NUM_WARPS = 8;

    __shared__ float s_q[HEAD_DIM];
    __shared__ __half s_k_cur[HEAD_DIM];
    __shared__ __half s_v_cur[HEAD_DIM];
    __shared__ float s_m[NUM_WARPS];
    __shared__ float s_l[NUM_WARPS];
    __shared__ float s_o[NUM_WARPS][HEAD_DIM];

    const int q_h = blockIdx.x;
    const int b = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group_size = n_q_heads / n_kv_heads;
    const int kv_h = q_h / group_size;

    const int32_t prefix_len = d_fork_params[0];
    const int32_t step = d_fork_params[1];
    const int32_t pos = prefix_len + step;
    const int64_t kv_stride = static_cast<int64_t>(n_kv_heads) * HEAD_DIM;
    const int64_t kv_head_off = static_cast<int64_t>(kv_h) * HEAD_DIM;

    const float inv_dim = 1.0f / static_cast<float>(HEAD_DIM);
    if (warp_id <= 1) {
        const float f_freq0 = powf(rope_theta, -2.0f * static_cast<float>(lane) * inv_dim);
        const float f_freq1 = powf(rope_theta, -2.0f * static_cast<float>(lane + 32) * inv_dim);
        const float fpos = static_cast<float>(pos);
        float s0, c0, s1, c1;
        sincosf(fpos * f_freq0, &s0, &c0);
        sincosf(fpos * f_freq1, &s1, &c1);

        if (warp_id == 0) {
            const float* qp = q_in + (static_cast<int64_t>(b) * n_q_heads + q_h) * HEAD_DIM;
            float v0 = qp[lane];
            float v1 = qp[lane + 32];
            float v2 = qp[lane + HALF_DIM];
            float v3 = qp[lane + 32 + HALF_DIM];
            const float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
            const float inv_rms = rsqrtf(warp_reduce_sum_f32(ss) * inv_dim + eps) * qk_scale_factor;
            v0 *= inv_rms; v1 *= inv_rms; v2 *= inv_rms; v3 *= inv_rms;
            const float x0 = v0, x1 = v2;
            v0 = x0 * c0 - x1 * s0; v2 = x1 * c0 + x0 * s0;
            const float y0 = v1, y1 = v3;
            v1 = y0 * c1 - y1 * s1; v3 = y1 * c1 + y0 * s1;
            s_q[lane] = v0;
            s_q[lane + 32] = v1;
            s_q[lane + HALF_DIM] = v2;
            s_q[lane + 32 + HALF_DIM] = v3;
        } else {
            const float* kp = k_in + (static_cast<int64_t>(b) * n_kv_heads + kv_h) * HEAD_DIM;
            const float* vp = v_in + (static_cast<int64_t>(b) * n_kv_heads + kv_h) * HEAD_DIM;
            float k0 = kp[lane];
            float k1 = kp[lane + 32];
            float k2 = kp[lane + HALF_DIM];
            float k3 = kp[lane + 32 + HALF_DIM];
            const float ss = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
            const float inv_rms = rsqrtf(warp_reduce_sum_f32(ss) * inv_dim + eps);
            k0 *= inv_rms; k1 *= inv_rms; k2 *= inv_rms; k3 *= inv_rms;
            const float x0 = k0, x1 = k2;
            k0 = x0 * c0 - x1 * s0; k2 = x1 * c0 + x0 * s0;
            const float y0 = k1, y1 = k3;
            k1 = y0 * c1 - y1 * s1; k3 = y1 * c1 + y0 * s1;

            const __half kh0 = __float2half(k0);
            const __half kh1 = __float2half(k1);
            const __half kh2 = __float2half(k2);
            const __half kh3 = __float2half(k3);
            const __half vh0 = __float2half(vp[lane]);
            const __half vh1 = __float2half(vp[lane + 32]);
            const __half vh2 = __float2half(vp[lane + HALF_DIM]);
            const __half vh3 = __float2half(vp[lane + 32 + HALF_DIM]);

            s_k_cur[lane] = kh0;
            s_k_cur[lane + 32] = kh1;
            s_k_cur[lane + HALF_DIM] = kh2;
            s_k_cur[lane + 32 + HALF_DIM] = kh3;
            s_v_cur[lane] = vh0;
            s_v_cur[lane + 32] = vh1;
            s_v_cur[lane + HALF_DIM] = vh2;
            s_v_cur[lane + 32 + HALF_DIM] = vh3;

            if (q_h == kv_h * group_size) {
                const int64_t fork_off = (static_cast<int64_t>(b) * delta_cap + step) * kv_stride + kv_head_off;
                __half* kf = k_fork + fork_off;
                __half* vf = v_fork + fork_off;
                kf[lane] = kh0;
                kf[lane + 32] = kh1;
                kf[lane + HALF_DIM] = kh2;
                kf[lane + 32 + HALF_DIM] = kh3;
                vf[lane] = vh0;
                vf[lane + 32] = vh1;
                vf[lane + HALF_DIM] = vh2;
                vf[lane + 32 + HALF_DIM] = vh3;
            }
        }
    }
    __syncthreads();

    const int d0 = lane * 4;
    const float4 q4 = *reinterpret_cast<const float4*>(&s_q[d0]);
    constexpr float LOG2E = 1.44269504088896340736f;
    const float scale_log2e = attn_scale * LOG2E;
    const float q0 = q4.x * scale_log2e;
    const float q1 = q4.y * scale_log2e;
    const float q2 = q4.z * scale_log2e;
    const float q3 = q4.w * scale_log2e;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    const int32_t t_start = max(0, pos - swa_window + 1);

    // 1. Read-only shared prefix KV loop: [t_start, prefix_len)
    for (int32_t t = t_start + warp_id; t < prefix_len; t += NUM_WARPS) {
        const int32_t slot = t % prefix_cache_capacity;
        const int64_t base = static_cast<int64_t>(slot) * kv_stride + kv_head_off + d0;
        const uint2 ku2 = *reinterpret_cast<const uint2*>(k_prefix + base);
        const uint2 vu2 = *reinterpret_cast<const uint2*>(v_prefix + base);
        const __half2* kh2 = reinterpret_cast<const __half2*>(&ku2);
        const __half2* vh2 = reinterpret_cast<const __half2*>(&vu2);
        const float2 kf0 = __half22float2(kh2[0]);
        const float2 kf1 = __half22float2(kh2[1]);
        float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
        dot = warp_reduce_sum_f32(dot);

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

    // 2. Branch-local delta KV loop: [d_start, step)
    const int32_t d_start = max(0, t_start - prefix_len);
    const int64_t branch_base = static_cast<int64_t>(b) * delta_cap * kv_stride + kv_head_off + d0;
    for (int32_t d = d_start + warp_id; d < step; d += NUM_WARPS) {
        const int64_t base = branch_base + static_cast<int64_t>(d) * kv_stride;
        const uint2 ku2 = *reinterpret_cast<const uint2*>(k_fork + base);
        const uint2 vu2 = *reinterpret_cast<const uint2*>(v_fork + base);
        const __half2* kh2 = reinterpret_cast<const __half2*>(&ku2);
        const __half2* vh2 = reinterpret_cast<const __half2*>(&vu2);
        const float2 kf0 = __half22float2(kh2[0]);
        const float2 kf1 = __half22float2(kh2[1]);
        float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
        dot = warp_reduce_sum_f32(dot);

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

    // 3. Current step self-attention from LDS (warp 0)
    if (warp_id == 0) {
        const uint2 ku2 = *reinterpret_cast<const uint2*>(&s_k_cur[d0]);
        const uint2 vu2 = *reinterpret_cast<const uint2*>(&s_v_cur[d0]);
        const __half2* kh2 = reinterpret_cast<const __half2*>(&ku2);
        const __half2* vh2 = reinterpret_cast<const __half2*>(&vu2);
        const float2 kf0 = __half22float2(kh2[0]);
        const float2 kf1 = __half22float2(kh2[1]);
        float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
        dot = warp_reduce_sum_f32(dot);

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
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        const float g_val = gate_in[(static_cast<int64_t>(b) * n_q_heads + q_h) * HEAD_DIM + dim_idx];
        const float y = (o_tot * inv_l) * (1.0f / (1.0f + __expf(-g_val)));
        const int64_t blk_idx = (static_cast<int64_t>(b) * n_q_heads + q_h) * 4 + warp_id;
        wave_store_act_block<false>(y, q8_out + blk_idx, lane);
    }
}

__global__ __launch_bounds__(32)
void muse_qk_norm_fork_kv_store_fp8_batch_dev_kernel(
    float* __restrict__ q_io,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint8_t* __restrict__ k_fork_fp8,
    uint8_t* __restrict__ v_fork_fp8,
    float2* __restrict__ sc_fork_fp8,
    const int32_t* __restrict__ d_fork_params,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t delta_cap,
    float qk_scale_factor,
    float eps)
{
    constexpr int HEAD_DIM = 128;
    const int head_idx = blockIdx.x;
    const int b = blockIdx.y;
    const int lane = threadIdx.x;
    const int d0 = lane * 4;

    if (head_idx < n_q_heads) {
        float* q_ptr = q_io + (static_cast<int64_t>(b) * n_q_heads + head_idx) * HEAD_DIM;
        const float4 qv = *reinterpret_cast<const float4*>(q_ptr + d0);
        const float ss = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
        const float inv_rms = rsqrtf(warp_reduce_sum_f32(ss) * (1.0f / 128.0f) + eps) * qk_scale_factor;
        *reinterpret_cast<float4*>(q_ptr + d0) = make_float4(
            qv.x * inv_rms, qv.y * inv_rms, qv.z * inv_rms, qv.w * inv_rms);
        return;
    }

    const int kv_h = head_idx - n_q_heads;
    if (kv_h >= n_kv_heads) return;

    const int32_t step = d_fork_params[1];
    const float* k_ptr = k_in + (static_cast<int64_t>(b) * n_kv_heads + kv_h) * HEAD_DIM;
    const float* v_ptr = v_in + (static_cast<int64_t>(b) * n_kv_heads + kv_h) * HEAD_DIM;
    const float4 kv4 = *reinterpret_cast<const float4*>(k_ptr + d0);
    const float4 vv4 = *reinterpret_cast<const float4*>(v_ptr + d0);
    const float ss = kv4.x * kv4.x + kv4.y * kv4.y + kv4.z * kv4.z + kv4.w * kv4.w;
    const float inv_rms = rsqrtf(warp_reduce_sum_f32(ss) * (1.0f / 128.0f) + eps);
    const float k0 = kv4.x * inv_rms, k1 = kv4.y * inv_rms, k2 = kv4.z * inv_rms, k3 = kv4.w * inv_rms;

    const float k_amax = warp_reduce_max_f32(fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3))));
    const float v_amax = warp_reduce_max_f32(fmaxf(fmaxf(fabsf(vv4.x), fabsf(vv4.y)), fmaxf(fabsf(vv4.z), fabsf(vv4.w))));
    const float inv_k = (k_amax > 0.0f) ? (448.0f / k_amax) : 0.0f;
    const float inv_v = (v_amax > 0.0f) ? (448.0f / v_amax) : 0.0f;

    const int64_t head_slot = (static_cast<int64_t>(b) * delta_cap + step) * n_kv_heads + kv_h;
    const int64_t cache_off = head_slot * HEAD_DIM;
    if (lane == 0) {
        sc_fork_fp8[head_slot] = make_float2(k_amax * (1.0f / 448.0f), v_amax * (1.0f / 448.0f));
    }
    reinterpret_cast<uint32_t*>(k_fork_fp8 + cache_off)[lane] =
        detail::pack_fp8x4_e4m3(k0 * inv_k, k1 * inv_k, k2 * inv_k, k3 * inv_k);
    reinterpret_cast<uint32_t*>(v_fork_fp8 + cache_off)[lane] =
        detail::pack_fp8x4_e4m3(vv4.x * inv_v, vv4.y * inv_v, vv4.z * inv_v, vv4.w * inv_v);
}

__global__ __launch_bounds__(32)
void muse_qk_norm_fork_kv_store_fp16_batch_dev_kernel(
    float* __restrict__ q_io,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    __half* __restrict__ k_fork,
    __half* __restrict__ v_fork,
    const int32_t* __restrict__ d_fork_params,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t delta_cap,
    float qk_scale_factor,
    float eps)
{
    constexpr int HEAD_DIM = 128;
    const int head_idx = blockIdx.x;
    const int b = blockIdx.y;
    const int lane = threadIdx.x;
    const int d0 = lane * 4;

    if (head_idx < n_q_heads) {
        float* q_ptr = q_io + (static_cast<int64_t>(b) * n_q_heads + head_idx) * HEAD_DIM;
        const float4 qv = *reinterpret_cast<const float4*>(q_ptr + d0);
        const float ss = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
        const float inv_rms = rsqrtf(warp_reduce_sum_f32(ss) * (1.0f / 128.0f) + eps) * qk_scale_factor;
        *reinterpret_cast<float4*>(q_ptr + d0) = make_float4(
            qv.x * inv_rms, qv.y * inv_rms, qv.z * inv_rms, qv.w * inv_rms);
        return;
    }

    const int kv_h = head_idx - n_q_heads;
    if (kv_h >= n_kv_heads) return;

    const int32_t step = d_fork_params[1];
    const float* k_ptr = k_in + (static_cast<int64_t>(b) * n_kv_heads + kv_h) * HEAD_DIM;
    const float* v_ptr = v_in + (static_cast<int64_t>(b) * n_kv_heads + kv_h) * HEAD_DIM;
    const float4 kv4 = *reinterpret_cast<const float4*>(k_ptr + d0);
    const float4 vv4 = *reinterpret_cast<const float4*>(v_ptr + d0);
    const float ss = kv4.x * kv4.x + kv4.y * kv4.y + kv4.z * kv4.z + kv4.w * kv4.w;
    const float inv_rms = rsqrtf(warp_reduce_sum_f32(ss) * (1.0f / 128.0f) + eps);

    const int64_t head_slot = (static_cast<int64_t>(b) * delta_cap + step) * n_kv_heads + kv_h;
    const int64_t cache_off = head_slot * HEAD_DIM + d0;
    __half2 kh[2] = {
        __float22half2_rn(make_float2(kv4.x * inv_rms, kv4.y * inv_rms)),
        __float22half2_rn(make_float2(kv4.z * inv_rms, kv4.w * inv_rms))
    };
    __half2 vh[2] = {
        __float22half2_rn(make_float2(vv4.x, vv4.y)),
        __float22half2_rn(make_float2(vv4.z, vv4.w))
    };
    *reinterpret_cast<uint2*>(k_fork + cache_off) = *reinterpret_cast<const uint2*>(kh);
    *reinterpret_cast<uint2*>(v_fork + cache_off) = *reinterpret_cast<const uint2*>(vh);
}

__global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
void muse_gqa16_splitk_stage1_fork_fp8kv_kernel(
    const float* __restrict__ q_base,
    const uint8_t* __restrict__ k_prefix_fp8,
    const uint8_t* __restrict__ v_prefix_fp8,
    const float2* __restrict__ sc_prefix_fp8,
    const uint8_t* __restrict__ k_fork_fp8,
    const uint8_t* __restrict__ v_fork_fp8,
    const float2* __restrict__ sc_fork_fp8,
    float* __restrict__ split_o_base,
    float2* __restrict__ split_ml_base,
    const int32_t* __restrict__ d_fork_params,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t delta_cap,
    float attn_scale,
    int32_t num_splits)
{
    constexpr int HEAD_DIM = 128;
    constexpr int BK = 16;
    constexpr float LOG2E = 1.44269504088896340736f;

    __shared__ uint8_t smem_k[BK][HEAD_DIM];
    __shared__ uint8_t smem_v[BK][HEAD_DIM];
    __shared__ float2  smem_sc[BK];

    const int b    = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int s    = blockIdx.z;
    const int tid  = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const int h0 = kv_h * 16 + warp_id;
    const int h1 = h0 + 8;

    const int32_t prefix_len = d_fork_params[0];
    const int32_t step = d_fork_params[1];
    const int32_t seq_len = prefix_len + step + 1;
    const int32_t num_tiles = (seq_len + BK - 1) / BK;
    const int32_t tiles_per_split = (num_tiles + num_splits - 1) / num_splits;
    const int32_t t_start = s * tiles_per_split * BK;

    const size_t ml_idx0 = (static_cast<size_t>(b) * n_q_heads + h0) * num_splits + s;
    const size_t ml_idx1 = (static_cast<size_t>(b) * n_q_heads + h1) * num_splits + s;

    if (t_start >= seq_len) {
        if (lane == 0) {
            split_ml_base[ml_idx0] = make_float2(-1e30f, 0.0f);
            split_ml_base[ml_idx1] = make_float2(-1e30f, 0.0f);
        }
        return;
    }

    const int32_t t_end = min(seq_len, t_start + tiles_per_split * BK);
    const int d0 = lane * 4;
    const float scale_log2e = attn_scale * LOG2E;
    const size_t q_batch_stride = static_cast<size_t>(n_q_heads) * HEAD_DIM;
    const float4 q0v = *reinterpret_cast<const float4*>(q_base + static_cast<size_t>(b) * q_batch_stride + static_cast<size_t>(h0) * HEAD_DIM + d0);
    const float4 q1v = *reinterpret_cast<const float4*>(q_base + static_cast<size_t>(b) * q_batch_stride + static_cast<size_t>(h1) * HEAD_DIM + d0);
    const float q0_0 = q0v.x * scale_log2e, q0_1 = q0v.y * scale_log2e, q0_2 = q0v.z * scale_log2e, q0_3 = q0v.w * scale_log2e;
    const float q1_0 = q1v.x * scale_log2e, q1_1 = q1v.y * scale_log2e, q1_2 = q1v.z * scale_log2e, q1_3 = q1v.w * scale_log2e;

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;

    const int load_r = tid >> 4;
    const int load_c = tid & 15;

    for (int32_t t_base = t_start; t_base < t_end; t_base += BK) {
        const int tile_k = min(BK, t_end - t_base);
        if (load_r < tile_k) {
            const int32_t t_pos = t_base + load_r;
            if (t_pos < prefix_len) {
                const int64_t head_slot = static_cast<int64_t>(t_pos) * n_kv_heads + kv_h;
                const int64_t byte_off = head_slot * HEAD_DIM;
                reinterpret_cast<uint2*>(smem_k[load_r])[load_c] =
                    reinterpret_cast<const uint2*>(k_prefix_fp8 + byte_off)[load_c];
                reinterpret_cast<uint2*>(smem_v[load_r])[load_c] =
                    reinterpret_cast<const uint2*>(v_prefix_fp8 + byte_off)[load_c];
                if (load_c == 0) smem_sc[load_r] = sc_prefix_fp8[head_slot];
            } else {
                const int32_t d = t_pos - prefix_len;
                const int64_t head_slot = (static_cast<int64_t>(b) * delta_cap + d) * n_kv_heads + kv_h;
                const int64_t byte_off = head_slot * HEAD_DIM;
                reinterpret_cast<uint2*>(smem_k[load_r])[load_c] =
                    reinterpret_cast<const uint2*>(k_fork_fp8 + byte_off)[load_c];
                reinterpret_cast<uint2*>(smem_v[load_r])[load_c] =
                    reinterpret_cast<const uint2*>(v_fork_fp8 + byte_off)[load_c];
                if (load_c == 0) smem_sc[load_r] = sc_fork_fp8[head_slot];
            }
        }
        __syncthreads();

        float sc0[BK], sc1[BK];
        float mt0 = -1e30f, mt1 = -1e30f;
        for (int j = 0; j < tile_k; ++j) {
            const uint32_t ku = *reinterpret_cast<const uint32_t*>(&smem_k[j][d0]);
            const float4 kf = detail::unpack_fp8x4_e4m3(ku);
            const float k_sc = smem_sc[j].x;
            float dot0 = q0_0 * kf.x + q0_1 * kf.y + q0_2 * kf.z + q0_3 * kf.w;
            float dot1 = q1_0 * kf.x + q1_1 * kf.y + q1_2 * kf.z + q1_3 * kf.w;
            dot0 = warp_reduce_sum_f32(dot0) * k_sc;
            dot1 = warp_reduce_sum_f32(dot1) * k_sc;
            sc0[j] = dot0;
            sc1[j] = dot1;
            mt0 = fmaxf(mt0, dot0);
            mt1 = fmaxf(mt1, dot1);
        }

        float m0_new = m0;
        if (mt0 > m0) {
            m0_new = mt0;
            if (l0 > 0.0f) {
                const float alpha = exp2f(m0 - m0_new);
                l0 *= alpha;
                a0_0 *= alpha; a0_1 *= alpha; a0_2 *= alpha; a0_3 *= alpha;
            }
        }
        float m1_new = m1;
        if (mt1 > m1) {
            m1_new = mt1;
            if (l1 > 0.0f) {
                const float alpha = exp2f(m1 - m1_new);
                l1 *= alpha;
                a1_0 *= alpha; a1_1 *= alpha; a1_2 *= alpha; a1_3 *= alpha;
            }
        }

        for (int j = 0; j < tile_k; ++j) {
            const float p0 = exp2f(sc0[j] - m0_new);
            const float p1 = exp2f(sc1[j] - m1_new);
            l0 += p0;
            l1 += p1;
            const float v_sc = smem_sc[j].y;
            const float p0v = p0 * v_sc;
            const float p1v = p1 * v_sc;
            const uint32_t vu = *reinterpret_cast<const uint32_t*>(&smem_v[j][d0]);
            const float4 vf = detail::unpack_fp8x4_e4m3(vu);
            a0_0 = fmaf(p0v, vf.x, a0_0); a0_1 = fmaf(p0v, vf.y, a0_1);
            a0_2 = fmaf(p0v, vf.z, a0_2); a0_3 = fmaf(p0v, vf.w, a0_3);
            a1_0 = fmaf(p1v, vf.x, a1_0); a1_1 = fmaf(p1v, vf.y, a1_1);
            a1_2 = fmaf(p1v, vf.z, a1_2); a1_3 = fmaf(p1v, vf.w, a1_3);
        }
        m0 = m0_new;
        m1 = m1_new;
        __syncthreads();
    }

    *reinterpret_cast<float4*>(split_o_base + ml_idx0 * HEAD_DIM + d0) = make_float4(a0_0, a0_1, a0_2, a0_3);
    *reinterpret_cast<float4*>(split_o_base + ml_idx1 * HEAD_DIM + d0) = make_float4(a1_0, a1_1, a1_2, a1_3);
    if (lane == 0) {
        split_ml_base[ml_idx0] = make_float2(m0, l0);
        split_ml_base[ml_idx1] = make_float2(m1, l1);
    }
}

__global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
void muse_gqa16_splitk_stage1_fork_fp16kv_kernel(
    const float* __restrict__ q_base,
    const __half* __restrict__ k_prefix,
    const __half* __restrict__ v_prefix,
    const __half* __restrict__ k_fork,
    const __half* __restrict__ v_fork,
    float* __restrict__ split_o_base,
    float2* __restrict__ split_ml_base,
    const int32_t* __restrict__ d_fork_params,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t delta_cap,
    float attn_scale,
    int32_t num_splits)
{
    constexpr int HEAD_DIM = 128;
    constexpr int BK = 16;
    constexpr float LOG2E = 1.44269504088896340736f;

    __shared__ __half smem_k[BK][HEAD_DIM];
    __shared__ __half smem_v[BK][HEAD_DIM];

    const int b    = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int s    = blockIdx.z;
    const int tid  = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const int h0 = kv_h * 16 + warp_id;
    const int h1 = h0 + 8;

    const int32_t prefix_len = d_fork_params[0];
    const int32_t step = d_fork_params[1];
    const int32_t seq_len = prefix_len + step + 1;
    const int32_t num_tiles = (seq_len + BK - 1) / BK;
    const int32_t tiles_per_split = (num_tiles + num_splits - 1) / num_splits;
    const int32_t t_start = s * tiles_per_split * BK;

    const size_t ml_idx0 = (static_cast<size_t>(b) * n_q_heads + h0) * num_splits + s;
    const size_t ml_idx1 = (static_cast<size_t>(b) * n_q_heads + h1) * num_splits + s;

    if (t_start >= seq_len) {
        if (lane == 0) {
            split_ml_base[ml_idx0] = make_float2(-1e30f, 0.0f);
            split_ml_base[ml_idx1] = make_float2(-1e30f, 0.0f);
        }
        return;
    }

    const int32_t t_end = min(seq_len, t_start + tiles_per_split * BK);
    const int d0 = lane * 4;
    const float scale_log2e = attn_scale * LOG2E;
    const size_t q_batch_stride = static_cast<size_t>(n_q_heads) * HEAD_DIM;
    const float4 q0v = *reinterpret_cast<const float4*>(q_base + static_cast<size_t>(b) * q_batch_stride + static_cast<size_t>(h0) * HEAD_DIM + d0);
    const float4 q1v = *reinterpret_cast<const float4*>(q_base + static_cast<size_t>(b) * q_batch_stride + static_cast<size_t>(h1) * HEAD_DIM + d0);
    const float q0_0 = q0v.x * scale_log2e, q0_1 = q0v.y * scale_log2e, q0_2 = q0v.z * scale_log2e, q0_3 = q0v.w * scale_log2e;
    const float q1_0 = q1v.x * scale_log2e, q1_1 = q1v.y * scale_log2e, q1_2 = q1v.z * scale_log2e, q1_3 = q1v.w * scale_log2e;

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;

    const int64_t kv_stride = static_cast<int64_t>(n_kv_heads) * HEAD_DIM;
    const int64_t kv_head_off = static_cast<int64_t>(kv_h) * HEAD_DIM;
    const int load_r = tid >> 4;
    const int load_c = tid & 15;

    for (int32_t t_base = t_start; t_base < t_end; t_base += BK) {
        const int tile_k = min(BK, t_end - t_base);
        if (load_r < tile_k) {
            const int32_t t_pos = t_base + load_r;
            if (t_pos < prefix_len) {
                const int64_t t_off = static_cast<int64_t>(t_pos) * kv_stride + kv_head_off;
                reinterpret_cast<uint4*>(smem_k[load_r])[load_c] =
                    reinterpret_cast<const uint4*>(k_prefix + t_off)[load_c];
                reinterpret_cast<uint4*>(smem_v[load_r])[load_c] =
                    reinterpret_cast<const uint4*>(v_prefix + t_off)[load_c];
            } else {
                const int32_t d = t_pos - prefix_len;
                const int64_t t_off = (static_cast<int64_t>(b) * delta_cap + d) * kv_stride + kv_head_off;
                reinterpret_cast<uint4*>(smem_k[load_r])[load_c] =
                    reinterpret_cast<const uint4*>(k_fork + t_off)[load_c];
                reinterpret_cast<uint4*>(smem_v[load_r])[load_c] =
                    reinterpret_cast<const uint4*>(v_fork + t_off)[load_c];
            }
        }
        __syncthreads();

        float sc0[BK], sc1[BK];
        float mt0 = -1e30f, mt1 = -1e30f;
        for (int j = 0; j < tile_k; ++j) {
            const uint2 ku2 = *reinterpret_cast<const uint2*>(&smem_k[j][d0]);
            const __half2* kh2 = reinterpret_cast<const __half2*>(&ku2);
            const float2 kf0 = __half22float2(kh2[0]);
            const float2 kf1 = __half22float2(kh2[1]);
            float dot0 = q0_0 * kf0.x + q0_1 * kf0.y + q0_2 * kf1.x + q0_3 * kf1.y;
            float dot1 = q1_0 * kf0.x + q1_1 * kf0.y + q1_2 * kf1.x + q1_3 * kf1.y;
            dot0 = warp_reduce_sum_f32(dot0);
            dot1 = warp_reduce_sum_f32(dot1);
            sc0[j] = dot0;
            sc1[j] = dot1;
            mt0 = fmaxf(mt0, dot0);
            mt1 = fmaxf(mt1, dot1);
        }

        float m0_new = m0;
        if (mt0 > m0) {
            m0_new = mt0;
            if (l0 > 0.0f) {
                const float alpha = exp2f(m0 - m0_new);
                l0 *= alpha;
                a0_0 *= alpha; a0_1 *= alpha; a0_2 *= alpha; a0_3 *= alpha;
            }
        }
        float m1_new = m1;
        if (mt1 > m1) {
            m1_new = mt1;
            if (l1 > 0.0f) {
                const float alpha = exp2f(m1 - m1_new);
                l1 *= alpha;
                a1_0 *= alpha; a1_1 *= alpha; a1_2 *= alpha; a1_3 *= alpha;
            }
        }

        for (int j = 0; j < tile_k; ++j) {
            const float p0 = exp2f(sc0[j] - m0_new);
            const float p1 = exp2f(sc1[j] - m1_new);
            l0 += p0;
            l1 += p1;
            const uint2 vu2 = *reinterpret_cast<const uint2*>(&smem_v[j][d0]);
            const __half2* vh2 = reinterpret_cast<const __half2*>(&vu2);
            const float2 vf0 = __half22float2(vh2[0]);
            const float2 vf1 = __half22float2(vh2[1]);
            a0_0 = fmaf(p0, vf0.x, a0_0); a0_1 = fmaf(p0, vf0.y, a0_1);
            a0_2 = fmaf(p0, vf1.x, a0_2); a0_3 = fmaf(p0, vf1.y, a0_3);
            a1_0 = fmaf(p1, vf0.x, a1_0); a1_1 = fmaf(p1, vf0.y, a1_1);
            a1_2 = fmaf(p1, vf1.x, a1_2); a1_3 = fmaf(p1, vf1.y, a1_3);
        }
        m0 = m0_new;
        m1 = m1_new;
        __syncthreads();
    }

    *reinterpret_cast<float4*>(split_o_base + ml_idx0 * HEAD_DIM + d0) = make_float4(a0_0, a0_1, a0_2, a0_3);
    *reinterpret_cast<float4*>(split_o_base + ml_idx1 * HEAD_DIM + d0) = make_float4(a1_0, a1_1, a1_2, a1_3);
    if (lane == 0) {
        split_ml_base[ml_idx0] = make_float2(m0, l0);
        split_ml_base[ml_idx1] = make_float2(m1, l1);
    }
}

__global__ __launch_bounds__(1)
void muse_tp2_sample_fork_from_merged_topk_kernel(
    const MuseTp2TopKEntry* __restrict__ merged_topk,
    int32_t K,
    float temperature,
    float top_p,
    float min_p,
    uint64_t step_seed,
    int32_t* __restrict__ out_toks)
{
    const int b = blockIdx.x;
    const MuseTp2TopKEntry* row = merged_topk + static_cast<size_t>(b) * MUSE_TP2_TOPK_MAX_K;
    if (temperature <= 0.0f) {
        out_toks[b] = row[0].idx;
        return;
    }
    __shared__ float probs[MUSE_TP2_TOPK_MAX_K];
    float unused_ent = 0.0f;
    const int eff_k = tp2_filter_and_softmax_topk(row, K, temperature, top_p, min_p, probs, false, unused_ent);
    const uint64_t branch_nonce = static_cast<uint64_t>(b + 1) * 0x9e3779b97f4a7c15ULL;
    const float u = tp2_rand_uniform01(step_seed, branch_nonce);
    const int picked = tp2_sample_categorical(probs, eff_k, u);
    out_toks[b] = row[picked].idx;
}

} // namespace

void launch_muse_fused_qkv_gqa_fork_gated_q8_batch_dev(
    const float* d_q,
    const float* d_k,
    const float* d_v,
    const __half* d_k_prefix,
    const __half* d_v_prefix,
    __half* d_k_fork,
    __half* d_v_fork,
    const float* d_gate,
    BlockQ8* d_q8_out,
    const int32_t* d_fork_params,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t prefix_cache_capacity,
    int32_t delta_cap,
    int32_t swa_window,
    float rope_theta,
    float qk_scale_factor,
    float eps,
    float attn_scale,
    int32_t B,
    hipStream_t stream)
{
    if (head_dim != 128 || B < 1 || B > 16) {
        std::fprintf(stderr, "launch_muse_fused_qkv_gqa_fork_gated_q8_batch_dev invalid hd=%d B=%d\n", head_dim, B);
        std::abort();
    }
    const dim3 grid(n_q_heads, B);
    muse_fused_qkv_gqa_fork_gated_q8_batch_dev_kernel<<<grid, 256, 0, stream>>>(
        d_q, d_k, d_v, d_k_prefix, d_v_prefix, d_k_fork, d_v_fork,
        d_gate, d_q8_out, d_fork_params, n_q_heads, n_kv_heads,
        prefix_cache_capacity, delta_cap, swa_window,
        rope_theta, qk_scale_factor, eps, attn_scale);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_muse_gqa16_splitk_fork_gated_q8_fp8kv_batch_dev(
    float* d_q,
    const float* d_k,
    const float* d_v,
    const uint8_t* d_k_prefix_fp8,
    const uint8_t* d_v_prefix_fp8,
    const float2* d_sc_prefix_fp8,
    uint8_t* d_k_fork_fp8,
    uint8_t* d_v_fork_fp8,
    float2* d_sc_fork_fp8,
    const float* d_gate,
    BlockQ8* d_q8_out,
    float* d_split_o,
    float2* d_split_ml,
    const int32_t* d_fork_params,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t delta_cap,
    float qk_scale_factor,
    float eps,
    float attn_scale,
    int32_t B,
    hipStream_t stream)
{
    if (head_dim != 128 || B < 1 || B > 16 || n_kv_heads <= 0 || (n_q_heads != n_kv_heads * 16)) {
        std::fprintf(stderr, "launch_muse_gqa16_splitk_fork_gated_q8_fp8kv_batch_dev invalid shape nq=%d nkv=%d hd=%d B=%d\n",
                     n_q_heads, n_kv_heads, head_dim, B);
        std::abort();
    }
    const dim3 grid_kv(n_q_heads + n_kv_heads, B);
    muse_qk_norm_fork_kv_store_fp8_batch_dev_kernel<<<grid_kv, 32, 0, stream>>>(
        d_q, d_k, d_v, d_k_fork_fp8, d_v_fork_fp8, d_sc_fork_fp8,
        d_fork_params, n_q_heads, n_kv_heads, delta_cap, qk_scale_factor, eps);
    ARKUNA_HIP_CHECK(hipGetLastError());

    const int32_t num_splits = (B == 1) ? 128 : 64;
    const dim3 grid_s1(B, n_kv_heads, num_splits);
    muse_gqa16_splitk_stage1_fork_fp8kv_kernel<<<grid_s1, 256, 0, stream>>>(
        d_q, d_k_prefix_fp8, d_v_prefix_fp8, d_sc_prefix_fp8,
        d_k_fork_fp8, d_v_fork_fp8, d_sc_fork_fp8,
        d_split_o, d_split_ml, d_fork_params,
        n_q_heads, n_kv_heads, delta_cap, attn_scale, num_splits);
    ARKUNA_HIP_CHECK(hipGetLastError());

    const dim3 grid_s2(n_q_heads, B);
    muse_gqa16_splitk_combine_gated_q8_kernel<false><<<grid_s2, 128, 0, stream>>>(
        d_split_o, d_split_ml, d_gate, d_q8_out, n_q_heads, num_splits);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_muse_gqa16_splitk_fork_gated_q8_batch_dev(
    float* d_q,
    const float* d_k,
    const float* d_v,
    const __half* d_k_prefix,
    const __half* d_v_prefix,
    __half* d_k_fork,
    __half* d_v_fork,
    const float* d_gate,
    BlockQ8* d_q8_out,
    float* d_split_o,
    float2* d_split_ml,
    const int32_t* d_fork_params,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t delta_cap,
    float qk_scale_factor,
    float eps,
    float attn_scale,
    int32_t B,
    hipStream_t stream)
{
    if (head_dim != 128 || B < 1 || B > 16 || n_kv_heads <= 0 || (n_q_heads != n_kv_heads * 16)) {
        std::fprintf(stderr, "launch_muse_gqa16_splitk_fork_gated_q8_batch_dev invalid shape nq=%d nkv=%d hd=%d B=%d\n",
                     n_q_heads, n_kv_heads, head_dim, B);
        std::abort();
    }
    const dim3 grid_kv(n_q_heads + n_kv_heads, B);
    muse_qk_norm_fork_kv_store_fp16_batch_dev_kernel<<<grid_kv, 32, 0, stream>>>(
        d_q, d_k, d_v, d_k_fork, d_v_fork,
        d_fork_params, n_q_heads, n_kv_heads, delta_cap, qk_scale_factor, eps);
    ARKUNA_HIP_CHECK(hipGetLastError());

    const int32_t num_splits = (B == 1) ? 128 : 64;
    const dim3 grid_s1(B, n_kv_heads, num_splits);
    muse_gqa16_splitk_stage1_fork_fp16kv_kernel<<<grid_s1, 256, 0, stream>>>(
        d_q, d_k_prefix, d_v_prefix, d_k_fork, d_v_fork,
        d_split_o, d_split_ml, d_fork_params,
        n_q_heads, n_kv_heads, delta_cap, attn_scale, num_splits);
    ARKUNA_HIP_CHECK(hipGetLastError());

    const dim3 grid_s2(n_q_heads, B);
    muse_gqa16_splitk_combine_gated_q8_kernel<false><<<grid_s2, 128, 0, stream>>>(
        d_split_o, d_split_ml, d_gate, d_q8_out, n_q_heads, num_splits);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_muse_tp2_sample_fork_from_merged_topk(
    const MuseTp2TopKEntry* d_merged_topk,
    int32_t B,
    int32_t K,
    const runtime::SamplingConfig& cfg,
    uint64_t step_seed,
    int32_t* d_out_toks,
    hipStream_t stream)
{
    if (B < 1 || B > 16 || K < 1 || K > MUSE_TP2_TOPK_MAX_K) {
        std::fprintf(stderr, "launch_muse_tp2_sample_fork_from_merged_topk invalid B=%d K=%d\n", B, K);
        std::abort();
    }
    muse_tp2_sample_fork_from_merged_topk_kernel<<<dim3(B), 1, 0, stream>>>(
        d_merged_topk, K, cfg.temperature, cfg.top_p, cfg.min_p, step_seed, d_out_toks);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

__global__ void dflash2_concat_aux_n_kernel(
    const float* __restrict__ d_aux,
    int32_t num_aux,
    int32_t stride_toks,
    int32_t H,
    float* __restrict__ d_out)
{
    const int32_t t = static_cast<int32_t>(blockIdx.y);
    const int32_t idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t total = num_aux * H;
    if (idx >= total) return;
    const int32_t slot = idx / H;
    const int32_t d    = idx - slot * H;
    d_out[static_cast<size_t>(t) * total + idx] =
        d_aux[(static_cast<size_t>(slot) * stride_toks + t) * H + d];
}

void launch_dflash2_concat_aux_n(
    const float* d_aux,
    int32_t num_aux,
    int32_t stride_toks,
    int32_t n_tok,
    int32_t H,
    float* d_out,
    hipStream_t stream)
{
    if (n_tok <= 0) return;
    dim3 block(256);
    dim3 grid((num_aux * H + 255) / 256, n_tok);
    hipLaunchKernelGGL(dflash2_concat_aux_n_kernel, grid, block, 0, stream,
                       d_aux, num_aux, stride_toks, H, d_out);
}

} // namespace kernels
} // namespace arkuna
