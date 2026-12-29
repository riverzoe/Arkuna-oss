#include "arkuna/kernels/dflash2_aux.hpp"
#include "arkuna/kernels/device.cuh"

#include <cmath>

namespace arkuna {
namespace kernels {
namespace wmma {

namespace {

__global__ void dspark_ctx_mix_norm_kernel(
    const float* __restrict__ aux,
    int32_t stride_toks,
    float a0, float a1, float a2, float a3,
    const uint16_t* __restrict__ norm_bf16,
    float* __restrict__ out,
    int32_t H,
    float eps)
{
    constexpr int BLOCK = 256;
    const int b = blockIdx.x;
    const size_t tap_stride = static_cast<size_t>(stride_toks) * H;
    const float* t0 = aux + 0 * tap_stride + static_cast<size_t>(b) * H;
    const float* t1 = aux + 1 * tap_stride + static_cast<size_t>(b) * H;
    const float* t2 = aux + 2 * tap_stride + static_cast<size_t>(b) * H;
    const float* t3 = aux + 3 * tap_stride + static_cast<size_t>(b) * H;
    float* dst = out + static_cast<size_t>(b) * H;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += BLOCK) {
        const float v = a0 * t0[i] + a1 * t1[i] + a2 * t2[i] + a3 * t3[i];
        dst[i] = v;
        ss = fmaf(v, v, ss);
    }
    const float inv_rms = rsqrtf(detail::block_reduce_sum<BLOCK>(ss) / static_cast<float>(H) + eps);

    for (int i = threadIdx.x; i < H; i += BLOCK) {
        dst[i] = dst[i] * inv_rms * detail::bf16_to_f32(norm_bf16[i]);
    }
}

__global__ void dspark_fill_mask_slots_kernel(
    const uint16_t* __restrict__ mask_bf16,
    float* __restrict__ h,
    int32_t block_size,
    int32_t H)
{
    const int slot = blockIdx.y + 1; // 1 .. block_size - 1
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= block_size || i >= H) return;
    h[static_cast<size_t>(slot) * H + i] = detail::bf16_to_f32(mask_bf16[i]);
}

__global__ void dspark_build_rnn_joint_kernel(
    const float* __restrict__ state,
    const uint16_t* __restrict__ markov_w1,
    int32_t prev_tok,
    const int32_t* __restrict__ d_prev_tok,
    const float* __restrict__ h_draft_j,
    const float* __restrict__ f_rnn,
    float* __restrict__ joint_out,
    int32_t R,
    int32_t H)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = 2 * R + 2 * H;
    if (i >= total) return;
    if (i < R) {
        joint_out[i] = state[i];
    } else if (i < 2 * R) {
        const int r = i - R;
        const int32_t tok = (d_prev_tok != nullptr) ? d_prev_tok[0] : prev_tok;
        joint_out[i] = detail::bf16_to_f32(markov_w1[static_cast<size_t>(tok) * R + r]);
    } else if (i < 2 * R + H) {
        joint_out[i] = h_draft_j[i - 2 * R];
    } else {
        joint_out[i] = f_rnn[i - 2 * R - H];
    }
}

__global__ void dspark_rnn_gate_update_kernel(
    const float* __restrict__ proj_3r,
    const uint16_t* __restrict__ bias_3r,
    float* __restrict__ state_io,
    float* __restrict__ markov_out,
    int32_t R)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= R) return;
    const float g_raw = proj_3r[i]         + detail::bf16_to_f32(bias_3r[i]);
    const float c_raw = proj_3r[R + i]     + detail::bf16_to_f32(bias_3r[R + i]);
    const float m_raw = proj_3r[2 * R + i] + detail::bf16_to_f32(bias_3r[2 * R + i]);

    const float gate = 1.0f / (1.0f + expf(-g_raw));
    const float cand = tanhf(c_raw);
    const float st   = state_io[i];
    state_io[i]   = cand + gate * (st - cand);
    markov_out[i] = tanhf(m_raw);
}

__global__ void dspark_add_hidden_bias_kernel(
    const float* __restrict__ h_draft_j,
    const float* __restrict__ hidden_out,
    const uint16_t* __restrict__ bias_bf16,
    float* __restrict__ out,
    int32_t H)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    out[i] = h_draft_j[i] + hidden_out[i] + detail::bf16_to_f32(bias_bf16[i]);
}

__global__ void dspark_add_bias_batch_kernel(
    const float* __restrict__ h,
    const uint16_t* __restrict__ bias_bf16,
    float* __restrict__ out,
    int32_t H,
    int32_t B)
{
    const int b = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || i >= H) return;
    const size_t idx = static_cast<size_t>(b) * H + i;
    out[idx] = h[idx] + detail::bf16_to_f32(bias_bf16[i]);
}

__global__ void dspark_rescore_topk_q8_0_kernel(
    const BlockQ8_0* __restrict__ unembed_q8_0,
    const float* __restrict__ hidden_delta,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_vals,
    int32_t top_k,
    int32_t H,
    int32_t* __restrict__ out_tok,
    float* __restrict__ out_prob)
{
    // 16 warps (512 threads), 1 warp per candidate c in [0, top_k)
    const int c = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    __shared__ float s_scores[16];

    if (c < top_k) {
        const int32_t tok_id = cand_ids[c];
        const int32_t n_blocks = H / 32;
        const BlockQ8_0* row = unembed_q8_0 + static_cast<size_t>(tok_id) * n_blocks;
        float acc = 0.0f;
        for (int blk = 0; blk < n_blocks; ++blk) {
            const float wd = __half2float(*reinterpret_cast<const __half*>(&row[blk].d));
            const float wv = wd * static_cast<float>(row[blk].qs[lane]);
            acc = fmaf(wv, hidden_delta[blk * 32 + lane], acc);
        }
        const float delta = detail::warp_reduce_sum(acc);
        if (lane == 0) {
            s_scores[c] = cand_vals[c] + delta;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int best_c = 0;
        float best_s = s_scores[0];
        for (int k = 1; k < top_k; ++k) {
            if (s_scores[k] > best_s) {
                best_s = s_scores[k];
                best_c = k;
            }
        }
        out_tok[0] = cand_ids[best_c];
        if (out_prob != nullptr) {
            float sum_exp = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                sum_exp += expf(s_scores[k] - best_s);
            }
            out_prob[0] = 1.0f / sum_exp;
        }
    }
}

__global__ void dspark_quantize_bf16_to_q8_0_kernel(
    const uint16_t* __restrict__ w_bf16,
    BlockQ8_0* __restrict__ w_q8_0,
    int64_t total_blocks)
{
    const int64_t blk = static_cast<int64_t>(blockIdx.x) * (blockDim.x / 32) + (threadIdx.x / 32);
    const int lane = threadIdx.x & 31;
    if (blk >= total_blocks) return;

    const float v = detail::bf16_to_f32(w_bf16[blk * 32 + lane]);
    float amax = fabsf(v);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, offset, 32));
    }
    const float d = amax / 127.0f;
    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    const int q = __float2int_rn(v * inv_d);
    const int8_t qs = static_cast<int8_t>(max(-127, min(127, q)));

    if (lane == 0) {
        __half dh = __float2half(d);
        uint16_t dbits;
        std::memcpy(&dbits, &dh, 2);
        w_q8_0[blk].d = dbits;
    }
    w_q8_0[blk].qs[lane] = qs;
}

__global__ void dflash2_concat_aux_kernel(
    const float* __restrict__ aux,
    int32_t stride_toks,
    int32_t H,
    float* __restrict__ out)
{
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4 * H) return;
    const int l = i / H;
    const int h = i - l * H;
    out[static_cast<size_t>(t) * (4 * H) + i] =
        aux[(static_cast<size_t>(l) * stride_toks + t) * H + h];
}

__global__ void dflash2_fill_mask_f32_kernel(
    const float* __restrict__ mask_f32,
    float* __restrict__ h_out,
    int32_t H)
{
    const int slot = blockIdx.y + 1;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    h_out[static_cast<size_t>(slot) * H + i] = mask_f32[i];
}

__device__ __forceinline__ uint8_t f32_to_ue4m3_ceil(float d) {
    if (d <= 0.0f) return 0u;
    if (d >= 448.0f) return 0x7Eu;
    if (d < (1.0f / 128.0f)) {
        // Subnormal: man / 1024
        int m = static_cast<int>(ceilf(d * 1024.0f));
        if (m < 1) m = 1;
        if (m > 7) return 0x08u; // exp=1, man=0 = 1/128
        return static_cast<uint8_t>(m);
    }
    uint32_t bits = __float_as_uint(d);
    int e_f32 = static_cast<int>((bits >> 23) & 0xFFu) - 119;
    uint32_t m_f32 = bits & 0x7FFFFFu;
    uint32_t man = (m_f32 + 0xFFFFFu) >> 20; // ceil to 3-bit mantissa
    if (man >= 8u) {
        man = 0u;
        e_f32 += 1;
    }
    if (e_f32 < 1) return 0x08u;
    if (e_f32 > 15) return 0x7Eu;
    uint8_t code = static_cast<uint8_t>((e_f32 << 3) | (man & 7u));
    return (code > 0x7Eu) ? 0x7Eu : code;
}

__device__ __forceinline__ uint8_t quant_rocmfp4_nibble(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint8_t mag = 0u;
    if      (a >= 9.0f) mag = 7u; // 10
    else if (a >= 7.0f) mag = 6u; // 8
    else if (a >= 5.0f) mag = 5u; // 6
    else if (a >= 3.5f) mag = 4u; // 4
    else if (a >= 2.5f) mag = 3u; // 3
    else if (a >= 1.5f) mag = 2u; // 2
    else if (a >= 0.5f) mag = 1u; // 1
    else                mag = 0u; // 0
    return (mag == 0u) ? 0u : (sign | mag);
}

__global__ void dspark_quantize_bf16_to_rocmfp4_kernel(
    const uint16_t* __restrict__ w_bf16,
    BlockRoCmFP4Fast* __restrict__ w_fp4,
    int64_t total_blocks)
{
    const int64_t blk = static_cast<int64_t>(blockIdx.x) * (blockDim.x / 32) + (threadIdx.x / 32);
    const int lane = threadIdx.x & 31;
    if (blk >= total_blocks) return;

    const float val = __uint_as_float(static_cast<uint32_t>(w_bf16[blk * 32 + lane]) << 16);
    float amax = fabsf(val);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    }
    const uint8_t e = f32_to_ue4m3_ceil(amax * 0.1f);
    const float d = detail::ue4m3_half_finite_to_f32(e);
    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    const uint8_t nib = quant_rocmfp4_nibble(val * inv_d);
    const uint8_t hi_nib = static_cast<uint8_t>(__shfl_xor(static_cast<int>(nib), 16, 32));
    if (lane < 16) {
        w_fp4[blk].qs[lane] = static_cast<uint8_t>((nib & 0xFu) | ((hi_nib & 0xFu) << 4));
    }
    if (lane == 0) {
        w_fp4[blk].e = e;
    }
}

} // namespace

void launch_dspark_ctx_mix_norm(
    const float* d_aux, int32_t stride_toks, int32_t n_tok,
    float a0, float a1, float a2, float a3,
    const uint16_t* d_norm_bf16, float* d_out, int32_t H, float eps, hipStream_t stream)
{
    hipLaunchKernelGGL(
        dspark_ctx_mix_norm_kernel,
        dim3(n_tok), dim3(256), 0, stream,
        d_aux, stride_toks, a0, a1, a2, a3, d_norm_bf16, d_out, H, eps);
}

void launch_dspark_fill_mask_slots(
    const uint16_t* d_mask_embed_bf16, float* d_h, int32_t block_size, int32_t H, hipStream_t stream)
{
    if (block_size <= 1) return;
    hipLaunchKernelGGL(
        dspark_fill_mask_slots_kernel,
        dim3((H + 255) / 256, block_size - 1), dim3(256), 0, stream,
        d_mask_embed_bf16, d_h, block_size, H);
}

void launch_dspark_build_rnn_joint(
    const float* d_state, const uint16_t* d_markov_w1, int32_t prev_tok,
    const float* d_h_draft_j, const float* d_f_rnn, float* d_joint_out,
    int32_t R, int32_t H, hipStream_t stream, const int32_t* d_prev_tok)
{
    const int total = 2 * R + 2 * H;
    hipLaunchKernelGGL(
        dspark_build_rnn_joint_kernel,
        dim3((total + 255) / 256), dim3(256), 0, stream,
        d_state, d_markov_w1, prev_tok, d_prev_tok, d_h_draft_j, d_f_rnn, d_joint_out, R, H);
}

void launch_dspark_rnn_gate_update(
    const float* d_proj_3r, const uint16_t* d_bias_3r,
    float* d_state_io, float* d_markov_out, int32_t R, hipStream_t stream)
{
    hipLaunchKernelGGL(
        dspark_rnn_gate_update_kernel,
        dim3((R + 255) / 256), dim3(256), 0, stream,
        d_proj_3r, d_bias_3r, d_state_io, d_markov_out, R);
}

void launch_dspark_add_hidden_bias(
    const float* d_h_draft_j, const float* d_hidden_out, const uint16_t* d_bias_bf16,
    float* d_out, int32_t H, hipStream_t stream)
{
    hipLaunchKernelGGL(
        dspark_add_hidden_bias_kernel,
        dim3((H + 255) / 256), dim3(256), 0, stream,
        d_h_draft_j, d_hidden_out, d_bias_bf16, d_out, H);
}

void launch_dspark_add_bias_batch(
    const float* d_h, const uint16_t* d_bias_bf16, float* d_out,
    int32_t H, int32_t B, hipStream_t stream)
{
    hipLaunchKernelGGL(
        dspark_add_bias_batch_kernel,
        dim3((H + 255) / 256, B), dim3(256), 0, stream,
        d_h, d_bias_bf16, d_out, H, B);
}

void launch_dspark_rescore_topk_q8_0(
    const void* d_unembed_q8_0, const float* d_hidden_delta,
    const int32_t* d_cand_ids, const float* d_cand_vals,
    int32_t top_k, int32_t H, int32_t* d_out_tok, hipStream_t stream, float* d_out_prob)
{
    hipLaunchKernelGGL(
        dspark_rescore_topk_q8_0_kernel,
        dim3(1), dim3(512), 0, stream,
        reinterpret_cast<const BlockQ8_0*>(d_unembed_q8_0),
        d_hidden_delta, d_cand_ids, d_cand_vals, top_k, H, d_out_tok, d_out_prob);
}

void launch_dspark_quantize_bf16_to_q8_0(
    const uint16_t* d_w_bf16, void* d_w_q8_0, int32_t M, int32_t K, hipStream_t stream)
{
    const int64_t total_blocks = static_cast<int64_t>(M) * (K / 32);
    constexpr int WARPS_PER_BLOCK = 8;
    const int grid = static_cast<int>((total_blocks + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    hipLaunchKernelGGL(
        dspark_quantize_bf16_to_q8_0_kernel,
        dim3(grid), dim3(WARPS_PER_BLOCK * 32), 0, stream,
        d_w_bf16, reinterpret_cast<BlockQ8_0*>(d_w_q8_0), total_blocks);
}

void launch_dspark_quantize_bf16_to_rocmfp4(
    const uint16_t* d_w_bf16, void* d_w_fp4, int32_t M, int32_t K, hipStream_t stream)
{
    const int64_t total_blocks = static_cast<int64_t>(M) * (K / 32);
    constexpr int WARPS_PER_BLOCK = 8;
    const int grid = static_cast<int>((total_blocks + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    hipLaunchKernelGGL(
        dspark_quantize_bf16_to_rocmfp4_kernel,
        dim3(grid), dim3(WARPS_PER_BLOCK * 32), 0, stream,
        d_w_bf16, reinterpret_cast<BlockRoCmFP4Fast*>(d_w_fp4), total_blocks);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_dflash2_concat_aux(
    const float* d_aux, int32_t stride_toks, int32_t n_tok, int32_t H,
    float* d_out, hipStream_t stream)
{
    if (n_tok <= 0) return;
    hipLaunchKernelGGL(
        dflash2_concat_aux_kernel,
        dim3((4 * H + 255) / 256, n_tok), dim3(256), 0, stream,
        d_aux, stride_toks, H, d_out);
}

void launch_dflash2_fill_mask_f32(
    const float* d_mask_f32, float* d_h, int32_t block_size, int32_t H, hipStream_t stream)
{
    if (block_size <= 1) return;
    hipLaunchKernelGGL(
        dflash2_fill_mask_f32_kernel,
        dim3((H + 255) / 256, block_size - 1), dim3(256), 0, stream,
        d_mask_f32, d_h, H);
}

} // namespace wmma
} // namespace kernels
} // namespace arkuna
