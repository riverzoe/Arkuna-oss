#include "arkuna/kernels/common.hpp"
#include "arkuna/kernels/device.cuh"

#include <cmath>
#include <cstring>

namespace arkuna {
namespace kernels {

namespace {

constexpr int WARP_SIZE = 32;

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor(val, offset, WARP_SIZE);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor(val, offset, WARP_SIZE));
    }
    return val;
}

template <int BLOCK_SIZE>
__device__ __forceinline__ float block_reduce_sum(float val) {
    static_assert(BLOCK_SIZE % WARP_SIZE == 0, "BLOCK_SIZE must be a multiple of 32");
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
    __shared__ float smem[NUM_WARPS];

    val = warp_reduce_sum(val);
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;

    if (lane_id == 0) {
        smem[warp_id] = val;
    }
    __syncthreads();

    float sum = (threadIdx.x < NUM_WARPS) ? smem[threadIdx.x] : 0.0f;
    if (warp_id == 0) {
        sum = warp_reduce_sum(sum);
        if (lane_id == 0) {
            smem[0] = sum;
        }
    }
    __syncthreads();
    return smem[0];
}

template <int BLOCK_SIZE>
__device__ __forceinline__ float block_reduce_max(float val) {
    static_assert(BLOCK_SIZE % WARP_SIZE == 0, "BLOCK_SIZE must be a multiple of 32");
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
    __shared__ float smem[NUM_WARPS];

    val = warp_reduce_max(val);
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;

    if (lane_id == 0) {
        smem[warp_id] = val;
    }
    __syncthreads();

    float mx = (threadIdx.x < NUM_WARPS) ? smem[threadIdx.x] : -INFINITY;
    if (warp_id == 0) {
        mx = warp_reduce_max(mx);
        if (lane_id == 0) {
            smem[0] = mx;
        }
    }
    __syncthreads();
    return smem[0];
}

/**
 * @brief Exact UE4M3 half-finite scale decoder matching ROCmFPX
 * (0x7e is max finite; > 0x7e returns 0.0f)
 */
__device__ __forceinline__ float ue4m3_half_finite_to_f32(uint8_t x) {
    if (x > 0x7eu) {
        return 0.0f;
    }
    const uint32_t exp = (x >> 3) & 0xFu;
    const uint32_t man = x & 0x7u;
    if (exp == 0u) {
        return static_cast<float>(man) * (1.0f / 1024.0f);
    }
    const uint32_t bits = ((exp + 119u) << 23) | (man << 20);
    return __uint_as_float(bits);
}

/**
 * @brief Expand 4 packed bytes (8 nibbles) into two packed int8x4 words
 * using AMD hardware v_perm instructions (no LUT memory traffic):
 *   out.x = decoded int8 weights for low nibbles  (bytes 0..3)
 *   out.y = decoded int8 weights for high nibbles (bytes 0..3)
 */
__device__ __forceinline__ int2 decode_rocmfp4_8_nibbles(uint32_t q4) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr uint32_t values0 = 0x03020100u; // [0, 1, 2, 3]
    constexpr uint32_t values1 = 0x0a080604u; // [4, 6, 8, 10]
    constexpr uint32_t values2 = 0xfdfeff00u; // [0, -1, -2, -3]
    constexpr uint32_t values3 = 0xf6f8fafcu; // [-4, -6, -8, -10]

    const uint32_t q_even = q4;
    const uint32_t q_odd  = q4 >> 4;

    const uint32_t v_even_low  = __builtin_amdgcn_perm(values1, values0, q_even & 0x07070707u);
    const uint32_t v_odd_low   = __builtin_amdgcn_perm(values1, values0, q_odd  & 0x07070707u);
    const uint32_t v_even_high = __builtin_amdgcn_perm(values3, values2, q_even & 0x07070707u);
    const uint32_t v_odd_high  = __builtin_amdgcn_perm(values3, values2, q_odd  & 0x07070707u);

    const uint32_t mask_even = 0x03020100u | ((q_even & 0x08080808u) >> 1);
    const uint32_t mask_odd  = 0x03020100u | ((q_odd  & 0x08080808u) >> 1);

    return make_int2(
        static_cast<int>(__builtin_amdgcn_perm(v_even_high, v_even_low, mask_even)),
        static_cast<int>(__builtin_amdgcn_perm(v_odd_high,  v_odd_low,  mask_odd)));
#else
    return make_int2(0, 0);
#endif
}

__device__ __forceinline__ float dot_int8x4_f32(int packed_w, const float* x_ptr) {
    const int8_t w0 = static_cast<int8_t>(packed_w);
    const int8_t w1 = static_cast<int8_t>(packed_w >> 8);
    const int8_t w2 = static_cast<int8_t>(packed_w >> 16);
    const int8_t w3 = static_cast<int8_t>(packed_w >> 24);
    float acc = static_cast<float>(w0) * x_ptr[0];
    acc = fmaf(static_cast<float>(w1), x_ptr[1], acc);
    acc = fmaf(static_cast<float>(w2), x_ptr[2], acc);
    acc = fmaf(static_cast<float>(w3), x_ptr[3], acc);
    return acc;
}

__device__ __forceinline__ int dp4a_i8(int a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    return c;
#endif
}

__device__ __forceinline__ void quantize_warp_q8(
    float val,
    int32_t ib,
    int lane_id,
    BlockQ8* __restrict__ q8_out)
{
    const float amax = warp_reduce_max(fabsf(val));
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    q8_out[ib].qs[lane_id] = static_cast<int8_t>(rintf(val * inv_d));
    if (lane_id == 0) {
        q8_out[ib].d = d;
    }
}

__global__ void quantize_q8_kernel(
    const float* __restrict__ x,
    BlockQ8* __restrict__ dst,
    int32_t n_blocks,
    bool rotate_fwht32)
{
    const int ib = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    if (ib >= n_blocks) {
        return;
    }
    const int lane = threadIdx.x % WARP_SIZE;
    detail::quantize_warp_q8(x[ib * QK_ROCMFP4 + lane], ib, lane, dst, rotate_fwht32);
}

__global__ void quantize_fp8_kernel(
    const float* __restrict__ x,
    BlockQ8* __restrict__ dst,
    int32_t n_blocks,
    bool rotate_fwht32)
{
    const int ib = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    if (ib >= n_blocks) {
        return;
    }
    const int lane = threadIdx.x % WARP_SIZE;
    detail::quantize_warp_fp8(x[ib * QK_ROCMFP4 + lane], ib, lane, dst, rotate_fwht32);
}

__global__ void repack_q8_to_fp8_kernel(
    const BlockQ8* __restrict__ src_q8,
    BlockQ8* __restrict__ dst_fp8,
    int32_t n_blocks)
{
    const int ib = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    if (ib >= n_blocks) {
        return;
    }
    const int lane = threadIdx.x % WARP_SIZE;
    const float val = src_q8[ib].d * static_cast<float>(src_q8[ib].qs[lane]);
    detail::quantize_warp_fp8(val, ib, lane, dst_fp8, false);
}

__global__ void swiglu_and_q8_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    BlockQ8* __restrict__ dst,
    int32_t n_blocks,
    bool rotate_fwht32)
{
    const int ib = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    if (ib >= n_blocks) {
        return;
    }
    const int lane = threadIdx.x % WARP_SIZE;
    const int idx = ib * QK_ROCMFP4 + lane;
    const float g = gate[idx];
    const float val = (g / (1.0f + expf(-g))) * up[idx];
    detail::quantize_warp_q8(val, ib, lane, dst, rotate_fwht32);
}

// ---------------------------------------------------------------------------
// Fast DP4A Q4_0_ROCMFP4_FAST GEMV (B = 1..4 batched) with coalesced uint4 LDS
// ---------------------------------------------------------------------------
template <int B, int ROWS_PER_BLOCK, int CHUNK_BLOCKS, bool USE_LDS_X, bool ADD_TO_DST, int MAX_K_BLOCKS = 128>
__global__ void gemv_rocmfp4_fast_q8_kernel(
    const uint8_t* __restrict__ weight,
    const BlockQ8* __restrict__ x_q8,
    float* __restrict__ y,
    int32_t M,
    int32_t K)
{
    constexpr int BLOCK_SIZE = ROWS_PER_BLOCK * WARP_SIZE;
    constexpr int CHUNK_U4 = (CHUNK_BLOCKS * sizeof(BlockRoCmFP4Fast)) / 16;

    __shared__ uint4 s_w[ROWS_PER_BLOCK][CHUNK_U4];
    __shared__ uint32_t sx_words[USE_LDS_X ? (B * MAX_K_BLOCKS * 9) : 1];

    const int tid = threadIdx.x;
    const int n_blocks = K / QK_ROCMFP4;

    if constexpr (USE_LDS_X) {
        const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_q8);
        const int total_words = B * n_blocks * 9;
        for (int i = tid; i < total_words; i += BLOCK_SIZE) {
            sx_words[i] = x_u32[i];
        }
        __syncthreads();
    }

    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int m = blockIdx.x * ROWS_PER_BLOCK + warp_id;

    if (m >= M) {
        return;
    }

    const size_t row_bytes = static_cast<size_t>(n_blocks) * sizeof(BlockRoCmFP4Fast);
    const uint8_t* row_ptr = weight + static_cast<size_t>(m) * row_bytes;
    const BlockQ8* x_blocks = USE_LDS_X ? reinterpret_cast<const BlockQ8*>(sx_words) : x_q8;

    float sums[B];
    detail::dot_rocmfp4_q8_warp_batch<B, CHUNK_BLOCKS>(
        row_ptr, x_blocks, n_blocks, s_w[warp_id], n_blocks, lane_id, sums);

    if (lane_id == 0) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            float* dst = y + static_cast<size_t>(b) * M + m;
            if constexpr (ADD_TO_DST) {
                *dst += sums[b];
            } else {
                *dst = sums[b];
            }
        }
    }
}

template <int B, int WARPS_PER_BLOCK, bool ADD_TO_DST>
__global__ void gemv_rocmfp4_fast_q8_k512_kernel(
    const uint8_t* __restrict__ weight,
    const BlockQ8* __restrict__ x_q8,
    float* __restrict__ y,
    int32_t M)
{
    constexpr int N_BLOCKS = 16;
    constexpr int BLOCK_SIZE = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int PAIR_U4 = (2 * N_BLOCKS * sizeof(BlockRoCmFP4Fast)) / 16; // 34

    __shared__ uint4 s_w[WARPS_PER_BLOCK][PAIR_U4];
    __shared__ uint32_t sx_words[B * N_BLOCKS * 9];

    const int tid = threadIdx.x;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_q8);
    constexpr int total_words = B * N_BLOCKS * 9;
    for (int i = tid; i < total_words; i += BLOCK_SIZE) {
        sx_words[i] = x_u32[i];
    }
    __syncthreads();

    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int m0 = blockIdx.x * (2 * WARPS_PER_BLOCK) + 2 * warp_id;

    if (m0 >= M) {
        return;
    }

    const size_t row_bytes = static_cast<size_t>(N_BLOCKS) * sizeof(BlockRoCmFP4Fast);
    const uint8_t* row0_ptr = weight + static_cast<size_t>(m0) * row_bytes;
    const BlockQ8* x_blocks = reinterpret_cast<const BlockQ8*>(sx_words);

    float sums[B];
    detail::dot_rocmfp4_q8_k512_2rows<B>(
        row0_ptr, (m0 + 1 < M), x_blocks, s_w[warp_id], lane_id, sums);

    const int sub_warp = lane_id >> 4;
    const int sub_lane = lane_id & 15;
    const int m_out = m0 + sub_warp;
    if (sub_lane == 0 && m_out < M) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            float* dst = y + static_cast<size_t>(b) * M + m_out;
            if constexpr (ADD_TO_DST) {
                *dst += sums[b];
            } else {
                *dst = sums[b];
            }
        }
    }
}

template <int B, int N_MATS, int ROWS_PER_BLOCK, int CHUNK_BLOCKS, bool USE_LDS_X = true>
__global__ void gemv_rocmfp4_fast_q8_multi_kernel(
    const uint8_t* w0, float* y0, int32_t m0,
    const uint8_t* w1, float* y1, int32_t m1,
    const uint8_t* w2, float* y2, int32_t m2,
    const uint8_t* w3, float* y3, int32_t m3,
    const BlockQ8* __restrict__ x_q8,
    int32_t K)
{
    constexpr int BLOCK_SIZE = ROWS_PER_BLOCK * WARP_SIZE;
    constexpr int CHUNK_U4 = (CHUNK_BLOCKS * sizeof(BlockRoCmFP4Fast)) / 16;

    __shared__ uint4 s_w[ROWS_PER_BLOCK][CHUNK_U4];
    __shared__ uint32_t sx_words[USE_LDS_X ? (B * 64 * 9) : 1];

    const int tid = threadIdx.x;
    const int n_blocks = K / QK_ROCMFP4;
    if constexpr (USE_LDS_X) {
        const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_q8);
        const int total_words = B * n_blocks * 9;
        for (int i = tid; i < total_words; i += BLOCK_SIZE) {
            sx_words[i] = x_u32[i];
        }
        __syncthreads();
    }

    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int gm = blockIdx.x * ROWS_PER_BLOCK + warp_id;

    const uint8_t* w_sel = nullptr;
    float* y_sel = nullptr;
    int32_t local_m = 0;
    int32_t mat_m = 0;

    if (gm < m0) {
        w_sel = w0; y_sel = y0; local_m = gm; mat_m = m0;
    } else if (N_MATS >= 2 && gm < m0 + m1) {
        w_sel = w1; y_sel = y1; local_m = gm - m0; mat_m = m1;
    } else if (N_MATS >= 3 && gm < m0 + m1 + m2) {
        w_sel = w2; y_sel = y2; local_m = gm - m0 - m1; mat_m = m2;
    } else if (N_MATS >= 4 && gm < m0 + m1 + m2 + m3) {
        w_sel = w3; y_sel = y3; local_m = gm - m0 - m1 - m2; mat_m = m3;
    } else {
        return;
    }

    const size_t row_bytes = static_cast<size_t>(n_blocks) * sizeof(BlockRoCmFP4Fast);
    const uint8_t* row_ptr = w_sel + static_cast<size_t>(local_m) * row_bytes;
    const BlockQ8* x_blocks = USE_LDS_X ? reinterpret_cast<const BlockQ8*>(sx_words) : x_q8;

    float sums[B];
    detail::dot_rocmfp4_q8_warp_batch<B, CHUNK_BLOCKS>(
        row_ptr, x_blocks, n_blocks, s_w[warp_id], n_blocks, lane_id, sums);

    if (lane_id == 0) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            y_sel[static_cast<size_t>(b) * mat_m + local_m] = sums[b];
        }
    }
}

// ---------------------------------------------------------------------------
// Q6_K embedding lookup kernel
// Each block of 32 threads (1 Wave32) decodes one BlockQ6K (256 weights).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void embed_q6k_impl(
    const uint8_t* __restrict__ table,
    int32_t token_id,
    int32_t dim,
    float* __restrict__ out)
{
    const int blocks_per_row = dim / QK_Q6K;
    const size_t row_bytes = static_cast<size_t>(blocks_per_row) * sizeof(BlockQ6K);
    const uint8_t* row_ptr = table + static_cast<size_t>(token_id) * row_bytes;

    const int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int warp_id = global_tid / WARP_SIZE;
    const int lane_id = global_tid % WARP_SIZE;

    if (warp_id >= blocks_per_row) {
        return;
    }

    const BlockQ6K* blk = reinterpret_cast<const BlockQ6K*>(row_ptr + warp_id * sizeof(BlockQ6K));
    uint16_t d_bits = 0;
    std::memcpy(&d_bits, &blk->d, sizeof(uint16_t));
    const float d = __half2float(__ushort_as_half(d_bits));

    const int is = lane_id / 16;
    float* y_base = out + warp_id * QK_Q6K;

#pragma unroll
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        const uint8_t* ql = blk->ql + half_idx * 64;
        const uint8_t* qh = blk->qh + half_idx * 32;
        const int8_t*  sc = blk->scales + half_idx * 8;
        float* y = y_base + half_idx * 128;

        const uint8_t ql0 = ql[lane_id];
        const uint8_t ql1 = ql[lane_id + 32];
        const uint8_t qh0 = qh[lane_id];

        const int8_t q1 = static_cast<int8_t>((ql0 & 0x0Fu) | (((qh0 >> 0) & 3u) << 4)) - 32;
        const int8_t q2 = static_cast<int8_t>((ql1 & 0x0Fu) | (((qh0 >> 2) & 3u) << 4)) - 32;
        const int8_t q3 = static_cast<int8_t>((ql0 >> 4)    | (((qh0 >> 4) & 3u) << 4)) - 32;
        const int8_t q4 = static_cast<int8_t>((ql1 >> 4)    | (((qh0 >> 6) & 3u) << 4)) - 32;

        y[lane_id + 0]  = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
        y[lane_id + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
        y[lane_id + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
        y[lane_id + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
    }
}

__global__ void embed_q6k_kernel(
    const uint8_t* __restrict__ table,
    int32_t token_id,
    int32_t dim,
    float* __restrict__ out)
{
    embed_q6k_impl(table, token_id, dim, out);
}

__global__ void embed_q6k_dev_kernel(
    const uint8_t* __restrict__ table,
    const int32_t* __restrict__ d_token_ids,
    int32_t dim,
    float* __restrict__ out)
{
    const int b = blockIdx.y;
    embed_q6k_impl(table, d_token_ids[b], dim, out + static_cast<size_t>(b) * dim);
}

struct BatchTokenArgs {
    int32_t toks[32];
    int32_t n;
    int32_t pos0;
};

__global__ void set_token_pos_kernel(
    int32_t* __restrict__ d_pair,
    int32_t token_id,
    int32_t pos)
{
    d_pair[0] = token_id;
    d_pair[1] = pos;
}

__global__ void set_batch_tokens_pos_kernel(
    int32_t* __restrict__ d_tokens,
    int32_t* __restrict__ d_pos0,
    BatchTokenArgs args)
{
    for (int b = 0; b < args.n; ++b) {
        d_tokens[b] = args.toks[b];
    }
    *d_pos0 = args.pos0;
}

__global__ void mtp_chain_next_kernel(
    const int32_t* __restrict__ d_argmax_tok,
    int32_t* __restrict__ d_verify_tok_slot,
    int32_t* __restrict__ d_mtp_tok_pos,
    bool advance_mtp)
{
    const int32_t tok = d_argmax_tok[0];
    *d_verify_tok_slot = tok;
    if (advance_mtp) {
        d_mtp_tok_pos[0] = tok;
        d_mtp_tok_pos[1] += 1;
    }
}

// ---------------------------------------------------------------------------
// RMSNorm kernels
// ---------------------------------------------------------------------------
template <int BLOCK_SIZE>
__global__ void rmsnorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int32_t dim,
    float eps)
{
    const int row = blockIdx.x;
    const float* x_row = x + static_cast<size_t>(row) * dim;
    float* out_row = out + static_cast<size_t>(row) * dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += BLOCK_SIZE) {
        const float v = x_row[i];
        sum_sq = fmaf(v, v, sum_sq);
    }

    const float total_sq = block_reduce_sum<BLOCK_SIZE>(sum_sq);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(dim) + eps);

    for (int i = threadIdx.x; i < dim; i += BLOCK_SIZE) {
        out_row[i] = x_row[i] * inv_rms * weight[i];
    }
}

template <int BLOCK_SIZE>
__global__ void residual_add_rmsnorm_kernel(
    float* __restrict__ residual_io,
    const float* __restrict__ add_in,
    const float* __restrict__ weight,
    float* __restrict__ norm_out,
    int32_t dim,
    float eps)
{
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += BLOCK_SIZE) {
        const float v = residual_io[i] + add_in[i];
        residual_io[i] = v;
        sum_sq = fmaf(v, v, sum_sq);
    }

    const float total_sq = block_reduce_sum<BLOCK_SIZE>(sum_sq);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(dim) + eps);

    for (int i = threadIdx.x; i < dim; i += BLOCK_SIZE) {
        norm_out[i] = residual_io[i] * inv_rms * weight[i];
    }
}

template <int BLOCK_SIZE, bool USE_FP8 = false>
__global__ void rmsnorm_and_q8_kernel(
    const float* __restrict__ x_in,
    const float* __restrict__ weight,
    float* __restrict__ norm_out_base,
    BlockQ8* __restrict__ q8_out_base,
    int32_t dim,
    float eps)
{
    const int b = blockIdx.x;
    const int n_blocks = dim / QK_ROCMFP4;
    const float* x = x_in + static_cast<size_t>(b) * dim;
    float* norm_out = norm_out_base + static_cast<size_t>(b) * dim;
    BlockQ8* q8_out = q8_out_base + static_cast<size_t>(b) * n_blocks;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += BLOCK_SIZE) {
        const float v = x[i];
        sum_sq = fmaf(v, v, sum_sq);
    }
    const float total_sq = block_reduce_sum<BLOCK_SIZE>(sum_sq);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(dim) + eps);

    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;

    for (int ib = warp_id; ib < n_blocks; ib += NUM_WARPS) {
        const int idx = ib * QK_ROCMFP4 + lane_id;
        const float v = x[idx] * inv_rms * weight[idx];
        norm_out[idx] = v;
        if constexpr (USE_FP8) {
            detail::quantize_warp_fp8(v, ib, lane_id, q8_out);
        } else {
            quantize_warp_q8(v, ib, lane_id, q8_out);
        }
    }
}

template <int BLOCK_SIZE>
__global__ void residual_add_rmsnorm_and_q8_kernel(
    float* __restrict__ residual_io_base,
    const float* __restrict__ add_in_base,
    const float* __restrict__ weight,
    float* __restrict__ norm_out_base,
    BlockQ8* __restrict__ q8_out_base,
    int32_t dim,
    float eps)
{
    const int b = blockIdx.x;
    const int n_blocks = dim / QK_ROCMFP4;
    float* residual_io = residual_io_base + static_cast<size_t>(b) * dim;
    const float* add_in = add_in_base + static_cast<size_t>(b) * dim;
    float* norm_out = norm_out_base + static_cast<size_t>(b) * dim;
    BlockQ8* q8_out = q8_out_base + static_cast<size_t>(b) * n_blocks;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += BLOCK_SIZE) {
        const float v = residual_io[i] + add_in[i];
        residual_io[i] = v;
        sum_sq = fmaf(v, v, sum_sq);
    }
    const float total_sq = block_reduce_sum<BLOCK_SIZE>(sum_sq);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(dim) + eps);

    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;

    for (int ib = warp_id; ib < n_blocks; ib += NUM_WARPS) {
        const int idx = ib * QK_ROCMFP4 + lane_id;
        const float v = residual_io[idx] * inv_rms * weight[idx];
        norm_out[idx] = v;
        quantize_warp_q8(v, ib, lane_id, q8_out);
    }
}

// ---------------------------------------------------------------------------
// Fused [RMSNorm(tok_embd, enorm_w), RMSNorm(h_prev, hnorm_w)] -> BlockQ8
// Grid: 2 blocks (blockIdx.x=0 -> e_norm, blockIdx.x=1 -> h_norm), Block: 256
// ---------------------------------------------------------------------------
template <int BLOCK_SIZE>
__global__ void concat_enorm_hnorm_and_q8_kernel(
    const float* __restrict__ tok_embd,
    const float* __restrict__ h_prev,
    const float* __restrict__ enorm_w,
    const float* __restrict__ hnorm_w,
    BlockQ8* __restrict__ concat_q8_out,
    int32_t dim,
    float eps)
{
    const float* x      = (blockIdx.x == 0) ? tok_embd : h_prev;
    const float* weight = (blockIdx.x == 0) ? enorm_w  : hnorm_w;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += BLOCK_SIZE) {
        const float v = x[i];
        sum_sq = fmaf(v, v, sum_sq);
    }
    const float total_sq = block_reduce_sum<BLOCK_SIZE>(sum_sq);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(dim) + eps);

    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int n_blocks = dim / QK_ROCMFP4;
    const int blk_offset = blockIdx.x * n_blocks;

    for (int ib = warp_id; ib < n_blocks; ib += NUM_WARPS) {
        const int idx = ib * QK_ROCMFP4 + lane_id;
        const float v = x[idx] * inv_rms * weight[idx];
        quantize_warp_q8(v, blk_offset + ib, lane_id, concat_q8_out);
    }
}

// ---------------------------------------------------------------------------
// Element-wise activations & utilities
// ---------------------------------------------------------------------------
__global__ void add_f32_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ dst,
    int32_t n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = a[i] + b[i];
    }
}

__global__ void silu_f32_kernel(
    const float* __restrict__ x,
    float* __restrict__ dst,
    int32_t n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = x[i];
        dst[i] = v / (1.0f + expf(-v));
    }
}

__global__ void swiglu_f32_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ dst,
    int32_t n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        const float s = g / (1.0f + expf(-g));
        dst[i] = s * up[i];
    }
}

__global__ void sigmoid_mul_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gate,
    float* __restrict__ dst,
    int32_t n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        const float sig = 1.0f / (1.0f + expf(-g));
        dst[i] = x[i] * sig;
    }
}

// ---------------------------------------------------------------------------
// Softmax kernel
// ---------------------------------------------------------------------------
template <int BLOCK_SIZE>
__global__ void softmax_f32_kernel(
    const float* __restrict__ x,
    float* __restrict__ dst,
    int32_t dim)
{
    const int row = blockIdx.x;
    const float* x_row = x + static_cast<size_t>(row) * dim;
    float* dst_row = dst + static_cast<size_t>(row) * dim;

    float local_max = -INFINITY;
    for (int i = threadIdx.x; i < dim; i += BLOCK_SIZE) {
        local_max = fmaxf(local_max, x_row[i]);
    }
    const float row_max = block_reduce_max<BLOCK_SIZE>(local_max);

    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += BLOCK_SIZE) {
        const float e = expf(x_row[i] - row_max);
        dst_row[i] = e;
        local_sum += e;
    }
    const float inv_sum = 1.0f / block_reduce_sum<BLOCK_SIZE>(local_sum);

    for (int i = threadIdx.x; i < dim; i += BLOCK_SIZE) {
        dst_row[i] *= inv_sum;
    }
}

// ---------------------------------------------------------------------------
// Text-mode Partial IMRoPE (NeoX split-half over [0..n_rot-1])
// Grid: (n_heads), Block: 256 (or ceil(head_dim/2))
// ---------------------------------------------------------------------------
__global__ void imrope_text_f32_kernel(
    const float* __restrict__ x,
    float* __restrict__ dst,
    int32_t head_dim,
    int32_t n_rot,
    int32_t pos,
    float theta_scale)
{
    const int head = blockIdx.x;
    const float* x_h = x + static_cast<size_t>(head) * head_dim;
    float* dst_h = dst + static_cast<size_t>(head) * head_dim;

    const int half_rot = n_rot / 2;
    const int tid = threadIdx.x;

    if (tid < half_rot) {
        const float angle = static_cast<float>(pos) * powf(theta_scale, static_cast<float>(tid));
        float s, c;
        sincosf(angle, &s, &c);

        const float x0 = x_h[tid];
        const float x1 = x_h[tid + half_rot];
        dst_h[tid]            = x0 * c - x1 * s;
        dst_h[tid + half_rot] = x0 * s + x1 * c;
    }

    // Copy unrotated tail elements [n_rot .. head_dim - 1]
    for (int j = n_rot + tid; j < head_dim; j += blockDim.x) {
        dst_h[j] = x_h[j];
    }
}

// ---------------------------------------------------------------------------
// Q4_0_ROCMFP4_FAST GEMV: y[M] = W[M, K] * x[K]
// 4 warps (4 rows) per workgroup; cooperative LDS cache of x when K <= 4096.
// ---------------------------------------------------------------------------
template <int ROWS_PER_BLOCK, bool USE_LDS, bool ADD_TO_DST>
__global__ void gemv_rocmfp4_fast_kernel(
    const uint8_t* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t M,
    int32_t K)
{
    __shared__ float sx[USE_LDS ? 4096 : 1];

    const int tid = threadIdx.x;
    constexpr int BLOCK_SIZE = ROWS_PER_BLOCK * WARP_SIZE;

    if constexpr (USE_LDS) {
        for (int i = tid; i < K; i += BLOCK_SIZE) {
            sx[i] = x[i];
        }
        __syncthreads();
    }

    const float* x_vec = USE_LDS ? sx : x;

    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int m = blockIdx.x * ROWS_PER_BLOCK + warp_id;

    if (m >= M) {
        return;
    }

    const int n_blocks = K / QK_ROCMFP4;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * sizeof(BlockRoCmFP4Fast);
    const uint8_t* row_ptr = weight + static_cast<size_t>(m) * row_bytes;

    float acc = 0.0f;
    for (int ib = lane_id; ib < n_blocks; ib += WARP_SIZE) {
        const uint8_t* blk_ptr = row_ptr + static_cast<size_t>(ib) * sizeof(BlockRoCmFP4Fast);
        uint32_t q0, q1, q2, q3;
        std::memcpy(&q0, blk_ptr + 0,  4);
        std::memcpy(&q1, blk_ptr + 4,  4);
        std::memcpy(&q2, blk_ptr + 8,  4);
        std::memcpy(&q3, blk_ptr + 12, 4);
        const float d = ue4m3_half_finite_to_f32(blk_ptr[16]);

        const float* xb = x_vec + ib * QK_ROCMFP4;
        const int2 v0 = decode_rocmfp4_8_nibbles(q0);
        const int2 v1 = decode_rocmfp4_8_nibbles(q1);
        const int2 v2 = decode_rocmfp4_8_nibbles(q2);
        const int2 v3 = decode_rocmfp4_8_nibbles(q3);

        float bsum = dot_int8x4_f32(v0.x, xb + 0);
        bsum += dot_int8x4_f32(v1.x, xb + 4);
        bsum += dot_int8x4_f32(v2.x, xb + 8);
        bsum += dot_int8x4_f32(v3.x, xb + 12);
        bsum += dot_int8x4_f32(v0.y, xb + 16);
        bsum += dot_int8x4_f32(v1.y, xb + 20);
        bsum += dot_int8x4_f32(v2.y, xb + 24);
        bsum += dot_int8x4_f32(v3.y, xb + 28);

        acc = fmaf(d, bsum, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane_id == 0) {
        if constexpr (ADD_TO_DST) {
            y[m] += acc;
        } else {
            y[m] = acc;
        }
    }
}

// ---------------------------------------------------------------------------
// Row-major F32 / BF16 GEMV: y[M] = W[M, K] * x[K]
// ---------------------------------------------------------------------------
template <int B, int ROWS_PER_BLOCK, typename WeightT>
__global__ void gemv_float_like_kernel(
    const WeightT* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t M,
    int32_t K)
{
    const int tid = threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int m = blockIdx.x * ROWS_PER_BLOCK + warp_id;

    if (m >= M) {
        return;
    }

    const WeightT* row_ptr = weight + static_cast<size_t>(m) * K;
    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

#pragma unroll 8
    for (int k = lane_id; k < K; k += WARP_SIZE) {
        float w;
        if constexpr (sizeof(WeightT) == 2) {
            w = detail::bf16_to_f32(row_ptr[k]);
        } else {
            w = row_ptr[k];
        }
#pragma unroll
        for (int b = 0; b < B; ++b) {
            acc[b] = fmaf(w, x[static_cast<size_t>(b) * K + k], acc[b]);
        }
    }

#pragma unroll
    for (int b = 0; b < B; ++b) {
        acc[b] = warp_reduce_sum(acc[b]);
    }
    if (lane_id == 0) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            y[static_cast<size_t>(b) * M + m] = acc[b];
        }
    }
}

// ---------------------------------------------------------------------------
// Row-major Q8_0 DP4A GEMV: y[M] = W[M, K] * x_q8[K / 32]
// Uses uint4 coalesced weight staging into LDS when K is multiple of 512.
// ---------------------------------------------------------------------------
template <int ROWS_PER_BLOCK>
__global__ void gemv_q8_0_q8_kernel(
    const uint8_t* __restrict__ weight,
    const BlockQ8* __restrict__ x_q8,
    float* __restrict__ y,
    int32_t M,
    int32_t K)
{
    constexpr int CHUNK_BLOCKS = 16;
    constexpr int CHUNK_U4 = (CHUNK_BLOCKS * sizeof(BlockQ8_0)) / 16; // 34
    constexpr int BLOCK_SIZE = ROWS_PER_BLOCK * WARP_SIZE;

    __shared__ uint32_t sx_words[128 * 9]; // up to K=4096
    __shared__ uint4 s_w[ROWS_PER_BLOCK][CHUNK_U4];

    const int n_blocks = K / QK_ROCMFP4;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_q8);
    const int tid = threadIdx.x;
    const int total_words = n_blocks * 9;
    for (int i = tid; i < total_words; i += BLOCK_SIZE) {
        sx_words[i] = x_u32[i];
    }
    __syncthreads();

    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int m = blockIdx.x * ROWS_PER_BLOCK + warp_id;
    if (m >= M) {
        return;
    }

    const size_t row_bytes = static_cast<size_t>(n_blocks) * sizeof(BlockQ8_0);
    const uint8_t* row_ptr = weight + static_cast<size_t>(m) * row_bytes;
    const BlockQ8* x_blocks = reinterpret_cast<const BlockQ8*>(sx_words);

    float acc = 0.0f;
    for (int ib_base = 0; ib_base < n_blocks; ib_base += CHUNK_BLOCKS) {
        const uint4* w_u4 = reinterpret_cast<const uint4*>(
            row_ptr + static_cast<size_t>(ib_base) * sizeof(BlockQ8_0));
        s_w[warp_id][lane_id] = w_u4[lane_id];
        if (lane_id < (CHUNK_U4 - WARP_SIZE)) {
            s_w[warp_id][WARP_SIZE + lane_id] = w_u4[WARP_SIZE + lane_id];
        }
        __asm__ __volatile__("" ::: "memory");

        if (lane_id < CHUNK_BLOCKS) {
            const uint8_t* blk_ptr =
                reinterpret_cast<const uint8_t*>(s_w[warp_id]) +
                static_cast<size_t>(lane_id) * sizeof(BlockQ8_0);
            uint16_t d_bits;
            std::memcpy(&d_bits, blk_ptr, 2);
            const float dw = __half2float(*reinterpret_cast<const __half*>(&d_bits));

            const BlockQ8& xb = x_blocks[ib_base + lane_id];
            const int* x_i32 = reinterpret_cast<const int*>(xb.qs);

            int sumi = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                int w_i32;
                std::memcpy(&w_i32, blk_ptr + 2 + k * 4, 4);
                sumi = dp4a_i8(w_i32, x_i32[k], sumi);
            }
            acc = fmaf(dw * xb.d, static_cast<float>(sumi), acc);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane_id == 0) {
        y[m] = acc;
    }
}

// ---------------------------------------------------------------------------
// Dequantize Q4_0_ROCMFP4_FAST -> F32 (1 Wave32 per block of 32 weights)
// ---------------------------------------------------------------------------
__global__ void dequant_rocmfp4_fast_kernel(
    const uint8_t* __restrict__ src,
    float* __restrict__ dst,
    int64_t n_blocks)
{
    const int64_t ib = blockIdx.x * (blockDim.x / WARP_SIZE) + (threadIdx.x / WARP_SIZE);
    if (ib >= n_blocks) {
        return;
    }

    const int lane = threadIdx.x % WARP_SIZE; // 0..31
    const uint8_t* blk_ptr = src + ib * sizeof(BlockRoCmFP4Fast);
    const float d = ue4m3_half_finite_to_f32(blk_ptr[16]);

    // First 16 lanes decode low nibble -> [0..15]; next 16 lanes decode high nibble -> [16..31]
    const int j = lane & 15;
    const uint8_t q_byte = blk_ptr[j];
    const uint8_t nib = (lane < 16) ? (q_byte & 0x0Fu) : (q_byte >> 4);

    static constexpr int8_t k_codebook[16] = {
        0, 1, 2, 3, 4, 6, 8, 10,
        0, -1, -2, -3, -4, -6, -8, -10
    };
    dst[ib * QK_ROCMFP4 + lane] = d * static_cast<float>(k_codebook[nib]);
}

template <int B>
void dispatch_gemv_rocmfp4_q8_impl(
    const void* d_weight,
    const BlockQ8* d_x_q8,
    float* d_y,
    int32_t M,
    int32_t K,
    bool add_to_dst,
    hipStream_t stream)
{
    const auto* w = static_cast<const uint8_t*>(d_weight);
    const int32_t n_blocks = K / QK_ROCMFP4;

    if (n_blocks == 16) {
        constexpr int WARPS_PER_BLOCK = 4;
        constexpr int ROWS_PER_BLOCK = 2 * WARPS_PER_BLOCK;
        const int grid = (M + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
        if (add_to_dst) {
            gemv_rocmfp4_fast_q8_k512_kernel<B, WARPS_PER_BLOCK, true><<<grid, WARPS_PER_BLOCK * WARP_SIZE, 0, stream>>>(w, d_x_q8, d_y, M);
        } else {
            gemv_rocmfp4_fast_q8_k512_kernel<B, WARPS_PER_BLOCK, false><<<grid, WARPS_PER_BLOCK * WARP_SIZE, 0, stream>>>(w, d_x_q8, d_y, M);
        }
    } else if (K <= 4096) {
        if (M >= 65536) {
            constexpr int ROWS_PER_BLOCK = 8;
            const int grid = (M + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
            if (add_to_dst) {
                gemv_rocmfp4_fast_q8_kernel<B, ROWS_PER_BLOCK, 32, false, true><<<grid, ROWS_PER_BLOCK * WARP_SIZE, 0, stream>>>(w, d_x_q8, d_y, M, K);
            } else {
                gemv_rocmfp4_fast_q8_kernel<B, ROWS_PER_BLOCK, 32, false, false><<<grid, ROWS_PER_BLOCK * WARP_SIZE, 0, stream>>>(w, d_x_q8, d_y, M, K);
            }
        } else if (K <= 2048) {
            constexpr int ROWS_PER_BLOCK = 4;
            const int grid = (M + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
            if (add_to_dst) {
                gemv_rocmfp4_fast_q8_kernel<B, ROWS_PER_BLOCK, 32, false, true, 64><<<grid, ROWS_PER_BLOCK * WARP_SIZE, 0, stream>>>(w, d_x_q8, d_y, M, K);
            } else {
                gemv_rocmfp4_fast_q8_kernel<B, ROWS_PER_BLOCK, 32, false, false, 64><<<grid, ROWS_PER_BLOCK * WARP_SIZE, 0, stream>>>(w, d_x_q8, d_y, M, K);
            }
        } else if constexpr (B <= 4) {
            constexpr int ROWS_PER_BLOCK = 4;
            const int grid = (M + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
            if (add_to_dst) {
                gemv_rocmfp4_fast_q8_kernel<B, ROWS_PER_BLOCK, 32, false, true, 128><<<grid, ROWS_PER_BLOCK * WARP_SIZE, 0, stream>>>(w, d_x_q8, d_y, M, K);
            } else {
                gemv_rocmfp4_fast_q8_kernel<B, ROWS_PER_BLOCK, 32, false, false, 128><<<grid, ROWS_PER_BLOCK * WARP_SIZE, 0, stream>>>(w, d_x_q8, d_y, M, K);
            }
        } else {
            constexpr int ROWS_PER_BLOCK = 4;
            const int grid = (M + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
            if (add_to_dst) {
                gemv_rocmfp4_fast_q8_kernel<B, ROWS_PER_BLOCK, 32, false, true><<<grid, ROWS_PER_BLOCK * WARP_SIZE, 0, stream>>>(w, d_x_q8, d_y, M, K);
            } else {
                gemv_rocmfp4_fast_q8_kernel<B, ROWS_PER_BLOCK, 32, false, false><<<grid, ROWS_PER_BLOCK * WARP_SIZE, 0, stream>>>(w, d_x_q8, d_y, M, K);
            }
        }
    } else {
        constexpr int ROWS_PER_BLOCK = 4;
        const int grid = (M + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
        if (add_to_dst) {
            gemv_rocmfp4_fast_q8_kernel<B, ROWS_PER_BLOCK, 32, false, true><<<grid, ROWS_PER_BLOCK * WARP_SIZE, 0, stream>>>(w, d_x_q8, d_y, M, K);
        } else {
            gemv_rocmfp4_fast_q8_kernel<B, ROWS_PER_BLOCK, 32, false, false><<<grid, ROWS_PER_BLOCK * WARP_SIZE, 0, stream>>>(w, d_x_q8, d_y, M, K);
        }
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

// ---------------------------------------------------------------------------
// RDNA 4 (gfx1201) Wave32 INT8 WMMA GEMM for ROCmFP4 x BlockQ8 (B % 32 == 0)
// ---------------------------------------------------------------------------
#if defined(__gfx1201__) || defined(__gfx1200__) || defined(__HIP_DEVICE_COMPILE__)
using wmma_i32x2 = int32_t __attribute__((ext_vector_type(2)));
using wmma_i32x8 = int32_t __attribute__((ext_vector_type(8)));
using wmma_f16x8 = _Float16 __attribute__((ext_vector_type(8)));
using wmma_f32x8 = float    __attribute__((ext_vector_type(8)));
#endif

// RDNA 4 FP16 WMMA F32 GEMM (e.g. MoE Router [256, 2048] x [B, 2048]) for B % 16 == 0, K % 16 == 0
template <int B_TILES>
__global__ void gemm_f32_wmma_f16_kernel(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t M,
    int32_t K)
{
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr int WPB = 4;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int m_base = (blockIdx.x * WPB + warp_id) * 16;
    const int b_base = blockIdx.y * (B_TILES * 16);
    const int m_self = m_base + (lane_id & 15);
    const int half = lane_id >> 4;

    wmma_f32x8 c[B_TILES];
#pragma unroll
    for (int t = 0; t < B_TILES; ++t) c[t] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const float* w_row = (m_self < M) ? (w + static_cast<size_t>(m_self) * K) : nullptr;
    const float* x_row[B_TILES];
#pragma unroll
    for (int t = 0; t < B_TILES; ++t) {
        x_row[t] = x + static_cast<size_t>(b_base + t * 16 + (lane_id & 15)) * K;
    }

    for (int k = 0; k < K; k += 16) {
        wmma_f16x8 a_f16 = {0, 0, 0, 0, 0, 0, 0, 0};
        if (w_row != nullptr) {
            const float4 w0 = *reinterpret_cast<const float4*>(w_row + k + half * 8 + 0);
            const float4 w1 = *reinterpret_cast<const float4*>(w_row + k + half * 8 + 4);
            a_f16 = {
                static_cast<_Float16>(w0.x), static_cast<_Float16>(w0.y),
                static_cast<_Float16>(w0.z), static_cast<_Float16>(w0.w),
                static_cast<_Float16>(w1.x), static_cast<_Float16>(w1.y),
                static_cast<_Float16>(w1.z), static_cast<_Float16>(w1.w)
            };
        }
#pragma unroll
        for (int t = 0; t < B_TILES; ++t) {
            const float4 x0 = *reinterpret_cast<const float4*>(x_row[t] + k + half * 8 + 0);
            const float4 x1 = *reinterpret_cast<const float4*>(x_row[t] + k + half * 8 + 4);
            const wmma_f16x8 b_f16 = {
                static_cast<_Float16>(x0.x), static_cast<_Float16>(x0.y),
                static_cast<_Float16>(x0.z), static_cast<_Float16>(x0.w),
                static_cast<_Float16>(x1.x), static_cast<_Float16>(x1.y),
                static_cast<_Float16>(x1.z), static_cast<_Float16>(x1.w)
            };
            c[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_f16, b_f16, c[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < B_TILES; ++t) {
        const int bt = b_base + t * 16 + (lane_id & 15);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gm = m_base + half * 8 + i;
            if (gm < M) {
                y[static_cast<size_t>(bt) * M + gm] = c[t][i];
            }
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
    constexpr int WARPS_PER_BLOCK = 4;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x & 31;
    const int m_base = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * 16;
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
            uint64_t q01;
            std::memcpy(&q01, bp + half * 8, 8);
            q0 = static_cast<uint32_t>(q01 & 0xFFFFFFFFu);
            q1 = static_cast<uint32_t>(q01 >> 32);
            d_w_self = ue4m3_half_finite_to_f32(bp[16]);
        }
        const int2 v0 = decode_rocmfp4_8_nibbles(q0);
        const int2 v1 = decode_rocmfp4_8_nibbles(q1);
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

        wmma_i32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_i32x8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_k0, true, b0_k0, c0, false);
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_k1, true, b0_k1, c0, false);
        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_k0, true, b1_k0, c1, false);
        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_k1, true, b1_k1, c1, false);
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
    constexpr int WARPS_PER_BLOCK = 4;
    constexpr int B_TILES = 4;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x & 31;
    const int m_base = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * 16;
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

    const uint8_t* w_row = (m_self < M)
        ? (w + static_cast<size_t>(m_self) * n_blocks * sizeof(BlockRoCmFP4Fast))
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
            d_w_self = ue4m3_half_finite_to_f32(bp[16]);
        }
        const int2 v0 = decode_rocmfp4_8_nibbles(q0);
        const int2 v1 = decode_rocmfp4_8_nibbles(q1);
        const wmma_i32x2 a_k0 = {v0.x, v1.x};
        const wmma_i32x2 a_k1 = {v0.y, v1.y};

        float dw[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) dw[i] = __shfl(d_w_self, half * 8 + i, WARP_SIZE);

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

    const int out_m0 = m_base + half * 8;
#pragma unroll
    for (int t = 0; t < B_TILES; ++t) {
        const int bt = b_base + t * 16 + (lane_id & 15);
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
#endif
}

// Zero-LDS RDNA 4 INT8 WMMA GEMM for Verify B = 5..16 (handles arbitrary B <= 16 via bt < B guard)
__global__ void gemm_rocmfp4_q8_wmma_b16_kernel(
    const uint8_t* __restrict__ w,
    const BlockQ8* __restrict__ x_q8,
    float* __restrict__ y,
    int32_t M,
    int32_t K,
    int32_t B)
{
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr int WARPS_PER_BLOCK = 4;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x & 31;
    const int m_base = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * 16;
    const int b_base = blockIdx.y * 16;
    const int m_self = m_base + (lane_id & 15);
    const int half = lane_id >> 4;
    const int bt = b_base + (lane_id & 15);
    const bool valid_b = (bt < B);
    const int n_blocks = K / QK_ROCMFP4;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint8_t* w_row = (m_self < M)
        ? (w + static_cast<size_t>(m_self) * n_blocks * sizeof(BlockRoCmFP4Fast))
        : nullptr;
    const BlockQ8* xb_base = valid_b ? (x_q8 + static_cast<size_t>(bt) * n_blocks) : nullptr;

    for (int ib = 0; ib < n_blocks; ++ib) {
        uint32_t q0 = 0u, q1 = 0u;
        float d_w_self = 0.0f;
        if (w_row != nullptr) {
            const uint8_t* bp = w_row + static_cast<size_t>(ib) * sizeof(BlockRoCmFP4Fast);
            uint64_t q01;
            std::memcpy(&q01, bp + half * 8, 8);
            q0 = static_cast<uint32_t>(q01 & 0xFFFFFFFFu);
            q1 = static_cast<uint32_t>(q01 >> 32);
            d_w_self = ue4m3_half_finite_to_f32(bp[16]);
        }
        const int2 v0 = decode_rocmfp4_8_nibbles(q0);
        const int2 v1 = decode_rocmfp4_8_nibbles(q1);
        const wmma_i32x2 a_k0 = {v0.x, v1.x};
        const wmma_i32x2 a_k1 = {v0.y, v1.y};

        wmma_i32x2 b_k0 = {0, 0};
        wmma_i32x2 b_k1 = {0, 0};
        float dx = 0.0f;
        if (valid_b) {
            const BlockQ8& xb = xb_base[ib];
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
            const float dw = __shfl(d_w_self, half * 8 + i, WARP_SIZE);
            acc[i] = fmaf(dw * dx, static_cast<float>(c[i]), acc[i]);
        }
    }

    if (valid_b) {
        const int out_m0 = m_base + half * 8;
        float* dst = y + static_cast<size_t>(bt) * M + out_m0;
        if (out_m0 + 7 < M) {
            *reinterpret_cast<float4*>(dst + 0) = make_float4(acc[0], acc[1], acc[2], acc[3]);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (out_m0 + i < M) dst[i] = acc[i];
            }
        }
    }
#endif
}

static inline void dispatch_gemm_rocmfp4_q8_wmma(
    const void* d_weight,
    const BlockQ8* d_x_q8,
    float* d_y,
    int32_t M,
    int32_t K,
    int32_t B,
    hipStream_t stream)
{
    constexpr int WARPS_PER_BLOCK = 4;
    constexpr int ROWS_PER_BLOCK = WARPS_PER_BLOCK * 16; // 64
    if (B >= 256 && (B % 64 == 0) && M >= 2048) {
        const dim3 grid((M + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK, B / 64, 1);
        gemm_rocmfp4_q8_wmma_b64_kernel<<<grid, WARPS_PER_BLOCK * WARP_SIZE, 0, stream>>>(
            static_cast<const uint8_t*>(d_weight), d_x_q8, d_y, M, K);
        ARKUNA_HIP_CHECK(hipGetLastError());
        return;
    }
    if (B >= 32 && (B % 32 == 0)) {
        const dim3 grid((M + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK, B / 32, 1);
        gemm_rocmfp4_q8_wmma_b32_kernel<<<grid, WARPS_PER_BLOCK * WARP_SIZE, 0, stream>>>(
            static_cast<const uint8_t*>(d_weight), d_x_q8, d_y, M, K);
        ARKUNA_HIP_CHECK(hipGetLastError());
        return;
    }
    const dim3 grid((M + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK, (B + 15) / 16, 1);
    gemm_rocmfp4_q8_wmma_b16_kernel<<<grid, WARPS_PER_BLOCK * WARP_SIZE, 0, stream>>>(
        static_cast<const uint8_t*>(d_weight), d_x_q8, d_y, M, K, B);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

template <int N_MATS>
void dispatch_gemv_rocmfp4_q8_multi_impl(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const void* d_w2, float* d_y2, int32_t M2,
    const void* d_w3, float* d_y3, int32_t M3,
    const BlockQ8* d_x_q8,
    int32_t K,
    int32_t B,
    hipStream_t stream)
{
    if (B >= 9) {
        if (d_w0 && M0 > 0) dispatch_gemm_rocmfp4_q8_wmma(d_w0, d_x_q8, d_y0, M0, K, B, stream);
        if constexpr (N_MATS >= 2) if (d_w1 && M1 > 0) dispatch_gemm_rocmfp4_q8_wmma(d_w1, d_x_q8, d_y1, M1, K, B, stream);
        if constexpr (N_MATS >= 3) if (d_w2 && M2 > 0) dispatch_gemm_rocmfp4_q8_wmma(d_w2, d_x_q8, d_y2, M2, K, B, stream);
        if constexpr (N_MATS >= 4) if (d_w3 && M3 > 0) dispatch_gemm_rocmfp4_q8_wmma(d_w3, d_x_q8, d_y3, M3, K, B, stream);
        return;
    }
    constexpr int ROWS_PER_BLOCK = 4;
    const int total_m = M0 + M1 + M2 + M3;
    const int grid = (total_m + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
    const int n_blocks = K / QK_ROCMFP4;
    auto run = [&](auto b_tag) {
        constexpr int BV = decltype(b_tag)::value;
        if (n_blocks <= 64) {
            gemv_rocmfp4_fast_q8_multi_kernel<BV, N_MATS, ROWS_PER_BLOCK, 32, true>
                <<<grid, ROWS_PER_BLOCK * WARP_SIZE, 0, stream>>>(
                    static_cast<const uint8_t*>(d_w0), d_y0, M0,
                    static_cast<const uint8_t*>(d_w1), d_y1, M1,
                    static_cast<const uint8_t*>(d_w2), d_y2, M2,
                    static_cast<const uint8_t*>(d_w3), d_y3, M3,
                    d_x_q8, K);
        } else {
            gemv_rocmfp4_fast_q8_multi_kernel<BV, N_MATS, ROWS_PER_BLOCK, 32, false>
                <<<grid, ROWS_PER_BLOCK * WARP_SIZE, 0, stream>>>(
                    static_cast<const uint8_t*>(d_w0), d_y0, M0,
                    static_cast<const uint8_t*>(d_w1), d_y1, M1,
                    static_cast<const uint8_t*>(d_w2), d_y2, M2,
                    static_cast<const uint8_t*>(d_w3), d_y3, M3,
                    d_x_q8, K);
        }
    };
    switch (B) {
        case 1: run(std::integral_constant<int, 1>{}); break;
        case 2: run(std::integral_constant<int, 2>{}); break;
        case 3: run(std::integral_constant<int, 3>{}); break;
        case 4: run(std::integral_constant<int, 4>{}); break;
        case 5: run(std::integral_constant<int, 5>{}); break;
        case 6: run(std::integral_constant<int, 6>{}); break;
        case 7: run(std::integral_constant<int, 7>{}); break;
        case 8: run(std::integral_constant<int, 8>{}); break;
        case 16: run(std::integral_constant<int, 16>{}); break;
        default: std::abort();
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

} // namespace

// ---------------------------------------------------------------------------
// Public C++ Launchers
// ---------------------------------------------------------------------------

void launch_embed_q6k(
    const void* d_table,
    int32_t token_id,
    int32_t dim,
    float* d_out,
    hipStream_t stream)
{
    const int n_blocks = dim / QK_Q6K;
    constexpr int BLOCK_SIZE = 256; // 8 warps = 2048 elements per WG
    const int n_warps_per_wg = BLOCK_SIZE / WARP_SIZE;
    const int grid = (n_blocks + n_warps_per_wg - 1) / n_warps_per_wg;
    embed_q6k_kernel<<<grid, BLOCK_SIZE, 0, stream>>>(
        static_cast<const uint8_t*>(d_table), token_id, dim, d_out);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_rmsnorm(
    const float* d_x,
    const float* d_weight,
    float* d_out,
    int32_t n_rows,
    int32_t dim,
    float eps,
    hipStream_t stream)
{
    constexpr int BLOCK_SIZE = 256;
    rmsnorm_kernel<BLOCK_SIZE><<<n_rows, BLOCK_SIZE, 0, stream>>>(
        d_x, d_weight, d_out, dim, eps);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_residual_add_rmsnorm(
    float* d_residual_io,
    const float* d_add_in,
    const float* d_weight,
    float* d_norm_out,
    int32_t dim,
    float eps,
    hipStream_t stream)
{
    constexpr int BLOCK_SIZE = 256;
    residual_add_rmsnorm_kernel<BLOCK_SIZE><<<1, BLOCK_SIZE, 0, stream>>>(
        d_residual_io, d_add_in, d_weight, d_norm_out, dim, eps);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_add_f32(
    const float* d_a,
    const float* d_b,
    float* d_dst,
    int32_t n,
    hipStream_t stream)
{
    constexpr int BLOCK_SIZE = 256;
    const int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    add_f32_kernel<<<grid, BLOCK_SIZE, 0, stream>>>(d_a, d_b, d_dst, n);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_silu_f32(
    const float* d_x,
    float* d_dst,
    int32_t n,
    hipStream_t stream)
{
    constexpr int BLOCK_SIZE = 256;
    const int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    silu_f32_kernel<<<grid, BLOCK_SIZE, 0, stream>>>(d_x, d_dst, n);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_swiglu_f32(
    const float* d_gate,
    const float* d_up,
    float* d_dst,
    int32_t n,
    hipStream_t stream)
{
    constexpr int BLOCK_SIZE = 256;
    const int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    swiglu_f32_kernel<<<grid, BLOCK_SIZE, 0, stream>>>(d_gate, d_up, d_dst, n);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_sigmoid_mul_f32(
    const float* d_x,
    const float* d_gate,
    float* d_dst,
    int32_t n,
    hipStream_t stream)
{
    constexpr int BLOCK_SIZE = 256;
    const int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    sigmoid_mul_f32_kernel<<<grid, BLOCK_SIZE, 0, stream>>>(d_x, d_gate, d_dst, n);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_softmax_f32(
    const float* d_x,
    float* d_dst,
    int32_t n_rows,
    int32_t dim,
    hipStream_t stream)
{
    constexpr int BLOCK_SIZE = 256;
    softmax_f32_kernel<BLOCK_SIZE><<<n_rows, BLOCK_SIZE, 0, stream>>>(
        d_x, d_dst, dim);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_imrope_text_f32(
    const float* d_x,
    float* d_dst,
    int32_t n_heads,
    int32_t head_dim,
    int32_t n_rot,
    int32_t pos,
    float rope_theta,
    hipStream_t stream)
{
    constexpr int BLOCK_SIZE = 256;
    const float theta_scale = powf(rope_theta, -2.0f / static_cast<float>(n_rot));
    imrope_text_f32_kernel<<<n_heads, BLOCK_SIZE, 0, stream>>>(
        d_x, d_dst, head_dim, n_rot, pos, theta_scale);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_gemv_rocmfp4_fast(
    const void* d_weight,
    const float* d_x,
    float* d_y,
    int32_t M,
    int32_t K,
    bool add_to_dst,
    hipStream_t stream)
{
    constexpr int ROWS_PER_BLOCK = 4;
    constexpr int BLOCK_SIZE = ROWS_PER_BLOCK * WARP_SIZE;
    const int grid = (M + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
    const auto* w = static_cast<const uint8_t*>(d_weight);

    if (K <= 4096) {
        if (add_to_dst) {
            gemv_rocmfp4_fast_kernel<ROWS_PER_BLOCK, true, true><<<grid, BLOCK_SIZE, 0, stream>>>(w, d_x, d_y, M, K);
        } else {
            gemv_rocmfp4_fast_kernel<ROWS_PER_BLOCK, true, false><<<grid, BLOCK_SIZE, 0, stream>>>(w, d_x, d_y, M, K);
        }
    } else {
        if (add_to_dst) {
            gemv_rocmfp4_fast_kernel<ROWS_PER_BLOCK, false, true><<<grid, BLOCK_SIZE, 0, stream>>>(w, d_x, d_y, M, K);
        } else {
            gemv_rocmfp4_fast_kernel<ROWS_PER_BLOCK, false, false><<<grid, BLOCK_SIZE, 0, stream>>>(w, d_x, d_y, M, K);
        }
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_gemv_f32_batch(
    const float* d_weight,
    const float* d_x,
    float* d_y,
    int32_t M,
    int32_t K,
    int32_t B,
    hipStream_t stream)
{
    if (B >= 16 && (B % 16) == 0 && (K % 16) == 0) {
        if ((B % 32) == 0) {
            const dim3 grid((M + 63) / 64, B / 32, 1);
            gemm_f32_wmma_f16_kernel<2><<<grid, 128, 0, stream>>>(d_weight, d_x, d_y, M, K);
        } else {
            const dim3 grid((M + 63) / 64, B / 16, 1);
            gemm_f32_wmma_f16_kernel<1><<<grid, 128, 0, stream>>>(d_weight, d_x, d_y, M, K);
        }
        ARKUNA_HIP_CHECK(hipGetLastError());
        return;
    }
    constexpr int ROWS_PER_BLOCK = 4;
    constexpr int BLOCK_SIZE = ROWS_PER_BLOCK * WARP_SIZE;
    const int grid = (M + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
    switch (B) {
        case 1: gemv_float_like_kernel<1, ROWS_PER_BLOCK, float><<<grid, BLOCK_SIZE, 0, stream>>>(d_weight, d_x, d_y, M, K); break;
        case 2: gemv_float_like_kernel<2, ROWS_PER_BLOCK, float><<<grid, BLOCK_SIZE, 0, stream>>>(d_weight, d_x, d_y, M, K); break;
        case 3: gemv_float_like_kernel<3, ROWS_PER_BLOCK, float><<<grid, BLOCK_SIZE, 0, stream>>>(d_weight, d_x, d_y, M, K); break;
        case 4: gemv_float_like_kernel<4, ROWS_PER_BLOCK, float><<<grid, BLOCK_SIZE, 0, stream>>>(d_weight, d_x, d_y, M, K); break;
        case 5: gemv_float_like_kernel<5, ROWS_PER_BLOCK, float><<<grid, BLOCK_SIZE, 0, stream>>>(d_weight, d_x, d_y, M, K); break;
        case 6: gemv_float_like_kernel<6, ROWS_PER_BLOCK, float><<<grid, BLOCK_SIZE, 0, stream>>>(d_weight, d_x, d_y, M, K); break;
        case 7: gemv_float_like_kernel<7, ROWS_PER_BLOCK, float><<<grid, BLOCK_SIZE, 0, stream>>>(d_weight, d_x, d_y, M, K); break;
        case 8: gemv_float_like_kernel<8, ROWS_PER_BLOCK, float><<<grid, BLOCK_SIZE, 0, stream>>>(d_weight, d_x, d_y, M, K); break;
        default: std::abort();
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_gemv_f32(
    const float* d_weight,
    const float* d_x,
    float* d_y,
    int32_t M,
    int32_t K,
    hipStream_t stream)
{
    launch_gemv_f32_batch(d_weight, d_x, d_y, M, K, 1, stream);
}

void launch_gemv_bf16(
    const uint16_t* d_weight_bf16,
    const float* d_x,
    float* d_y,
    int32_t M,
    int32_t K,
    hipStream_t stream)
{
    constexpr int ROWS_PER_BLOCK = 4;
    constexpr int BLOCK_SIZE = ROWS_PER_BLOCK * WARP_SIZE;
    const int grid = (M + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
    gemv_float_like_kernel<1, ROWS_PER_BLOCK, uint16_t><<<grid, BLOCK_SIZE, 0, stream>>>(
        d_weight_bf16, d_x, d_y, M, K);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_gemv_q8_0_q8(
    const void* d_weight_q8_0,
    const BlockQ8* d_x_q8,
    float* d_y,
    int32_t M,
    int32_t K,
    hipStream_t stream)
{
    constexpr int ROWS_PER_BLOCK = 4;
    constexpr int BLOCK_SIZE = ROWS_PER_BLOCK * WARP_SIZE;
    const int grid = (M + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
    gemv_q8_0_q8_kernel<ROWS_PER_BLOCK><<<grid, BLOCK_SIZE, 0, stream>>>(
        static_cast<const uint8_t*>(d_weight_q8_0), d_x_q8, d_y, M, K);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_concat_enorm_hnorm_and_q8(
    const float* d_tok_embd,
    const float* d_h_prev,
    const float* d_enorm_w,
    const float* d_hnorm_w,
    BlockQ8* d_concat_q8_out,
    int32_t dim,
    float eps,
    hipStream_t stream)
{
    constexpr int BLOCK_SIZE = 256;
    concat_enorm_hnorm_and_q8_kernel<BLOCK_SIZE><<<2, BLOCK_SIZE, 0, stream>>>(
        d_tok_embd, d_h_prev, d_enorm_w, d_hnorm_w, d_concat_q8_out, dim, eps);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_dequant_rocmfp4_fast(
    const void* d_src,
    float* d_dst,
    int64_t n_elements,
    hipStream_t stream)
{
    const int64_t n_blocks = n_elements / QK_ROCMFP4;
    constexpr int BLOCK_SIZE = 256;
    constexpr int WARPS_PER_BLOCK = BLOCK_SIZE / WARP_SIZE;
    const int grid = static_cast<int>((n_blocks + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    dequant_rocmfp4_fast_kernel<<<grid, BLOCK_SIZE, 0, stream>>>(
        static_cast<const uint8_t*>(d_src), d_dst, n_blocks);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_quantize_q8(
    const float* d_x,
    BlockQ8* d_q8,
    int32_t K,
    hipStream_t stream,
    bool rotate_fwht32)
{
    const int32_t n_blocks = K / QK_ROCMFP4;
    constexpr int BLOCK_SIZE = 256;
    constexpr int WARPS_PER_BLOCK = BLOCK_SIZE / WARP_SIZE;
    const int grid = (n_blocks + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    quantize_q8_kernel<<<grid, BLOCK_SIZE, 0, stream>>>(d_x, d_q8, n_blocks, rotate_fwht32);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_quantize_fp8(
    const float* d_x,
    BlockQ8* d_fp8,
    int32_t K,
    hipStream_t stream,
    bool rotate_fwht32)
{
    const int32_t n_blocks = K / QK_ROCMFP4;
    constexpr int BLOCK_SIZE = 256;
    constexpr int WARPS_PER_BLOCK = BLOCK_SIZE / WARP_SIZE;
    const int grid = (n_blocks + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    quantize_fp8_kernel<<<grid, BLOCK_SIZE, 0, stream>>>(d_x, d_fp8, n_blocks, rotate_fwht32);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_repack_q8_to_fp8(
    const BlockQ8* d_src_q8,
    BlockQ8* d_dst_fp8,
    int32_t n_blocks,
    hipStream_t stream)
{
    if (n_blocks <= 0) return;
    constexpr int BLOCK_SIZE = 256;
    constexpr int WARPS_PER_BLOCK = BLOCK_SIZE / WARP_SIZE;
    const int grid = (n_blocks + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    repack_q8_to_fp8_kernel<<<grid, BLOCK_SIZE, 0, stream>>>(d_src_q8, d_dst_fp8, n_blocks);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_gemv_rocmfp4_fast_q8(
    const void* d_weight,
    const BlockQ8* d_x_q8,
    float* d_y,
    int32_t M,
    int32_t K,
    bool add_to_dst,
    hipStream_t stream)
{
    dispatch_gemv_rocmfp4_q8_impl<1>(d_weight, d_x_q8, d_y, M, K, add_to_dst, stream);
}

void launch_gemv_rocmfp4_fast_q8_batch(
    const void* d_weight,
    const BlockQ8* d_x_q8,
    float* d_y,
    int32_t M,
    int32_t K,
    int32_t B,
    hipStream_t stream)
{
    if (B >= 9) {
        dispatch_gemm_rocmfp4_q8_wmma(d_weight, d_x_q8, d_y, M, K, B, stream);
        return;
    }
    switch (B) {
        case 1: dispatch_gemv_rocmfp4_q8_impl<1>(d_weight, d_x_q8, d_y, M, K, false, stream); break;
        case 2: dispatch_gemv_rocmfp4_q8_impl<2>(d_weight, d_x_q8, d_y, M, K, false, stream); break;
        case 3: dispatch_gemv_rocmfp4_q8_impl<3>(d_weight, d_x_q8, d_y, M, K, false, stream); break;
        case 4: dispatch_gemv_rocmfp4_q8_impl<4>(d_weight, d_x_q8, d_y, M, K, false, stream); break;
        case 5: dispatch_gemv_rocmfp4_q8_impl<5>(d_weight, d_x_q8, d_y, M, K, false, stream); break;
        case 6: dispatch_gemv_rocmfp4_q8_impl<6>(d_weight, d_x_q8, d_y, M, K, false, stream); break;
        case 7: dispatch_gemv_rocmfp4_q8_impl<7>(d_weight, d_x_q8, d_y, M, K, false, stream); break;
        case 8: dispatch_gemv_rocmfp4_q8_impl<8>(d_weight, d_x_q8, d_y, M, K, false, stream); break;
        case 16: dispatch_gemv_rocmfp4_q8_impl<16>(d_weight, d_x_q8, d_y, M, K, false, stream); break;
        default: std::abort();
    }
}

void launch_embed_q6k_batch_dev(
    const void* d_table,
    const int32_t* d_token_ids,
    int32_t dim,
    float* d_out,
    int32_t B,
    hipStream_t stream)
{
    const int n_blocks = dim / QK_Q6K;
    constexpr int BLOCK_SIZE = 256;
    const int n_warps_per_wg = BLOCK_SIZE / WARP_SIZE;
    const dim3 grid((n_blocks + n_warps_per_wg - 1) / n_warps_per_wg, B, 1);
    embed_q6k_dev_kernel<<<grid, BLOCK_SIZE, 0, stream>>>(
        static_cast<const uint8_t*>(d_table), d_token_ids, dim, d_out);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_embed_q6k_dev(
    const void* d_table,
    const int32_t* d_token_id,
    int32_t dim,
    float* d_out,
    hipStream_t stream)
{
    launch_embed_q6k_batch_dev(d_table, d_token_id, dim, d_out, 1, stream);
}

void launch_set_token_pos(
    int32_t* d_token_pos_pair,
    int32_t token_id,
    int32_t pos,
    hipStream_t stream)
{
    set_token_pos_kernel<<<1, 1, 0, stream>>>(d_token_pos_pair, token_id, pos);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_set_batch_tokens_pos(
    int32_t* d_tokens,
    int32_t* d_pos0,
    const int32_t* h_tokens,
    int32_t B,
    int32_t pos0,
    hipStream_t stream)
{
    BatchTokenArgs args{};
    args.n = B;
    args.pos0 = pos0;
    for (int i = 0; i < B && i < 32; ++i) {
        args.toks[i] = h_tokens[i];
    }
    set_batch_tokens_pos_kernel<<<1, 1, 0, stream>>>(d_tokens, d_pos0, args);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_rmsnorm_and_q8_batch(
    const float* d_x,
    const float* d_weight,
    float* d_norm_out,
    BlockQ8* d_q8_out,
    int32_t dim,
    float eps,
    int32_t B,
    hipStream_t stream)
{
    constexpr int BLOCK_SIZE = 256;
    rmsnorm_and_q8_kernel<BLOCK_SIZE, false><<<B, BLOCK_SIZE, 0, stream>>>(
        d_x, d_weight, d_norm_out, d_q8_out, dim, eps);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_rmsnorm_and_fp8_batch(
    const float* d_x,
    const float* d_weight,
    float* d_norm_out,
    BlockQ8* d_fp8_out,
    int32_t dim,
    float eps,
    int32_t B,
    hipStream_t stream)
{
    constexpr int BLOCK_SIZE = 256;
    rmsnorm_and_q8_kernel<BLOCK_SIZE, true><<<B, BLOCK_SIZE, 0, stream>>>(
        d_x, d_weight, d_norm_out, d_fp8_out, dim, eps);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_rmsnorm_and_q8(
    const float* d_x,
    const float* d_weight,
    float* d_norm_out,
    BlockQ8* d_q8_out,
    int32_t dim,
    float eps,
    hipStream_t stream)
{
    launch_rmsnorm_and_q8_batch(d_x, d_weight, d_norm_out, d_q8_out, dim, eps, 1, stream);
}

void launch_residual_add_rmsnorm_and_q8_batch(
    float* d_residual_io,
    const float* d_add_in,
    const float* d_weight,
    float* d_norm_out,
    BlockQ8* d_q8_out,
    int32_t dim,
    float eps,
    int32_t B,
    hipStream_t stream)
{
    constexpr int BLOCK_SIZE = 256;
    residual_add_rmsnorm_and_q8_kernel<BLOCK_SIZE><<<B, BLOCK_SIZE, 0, stream>>>(
        d_residual_io, d_add_in, d_weight, d_norm_out, d_q8_out, dim, eps);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_residual_add_rmsnorm_and_q8(
    float* d_residual_io,
    const float* d_add_in,
    const float* d_weight,
    float* d_norm_out,
    BlockQ8* d_q8_out,
    int32_t dim,
    float eps,
    hipStream_t stream)
{
    launch_residual_add_rmsnorm_and_q8_batch(
        d_residual_io, d_add_in, d_weight, d_norm_out, d_q8_out, dim, eps, 1, stream);
}

void launch_swiglu_and_q8(
    const float* d_gate,
    const float* d_up,
    BlockQ8* d_q8_out,
    int32_t n,
    hipStream_t stream,
    bool rotate_fwht32)
{
    const int32_t n_blocks = n / QK_ROCMFP4;
    constexpr int BLOCK_SIZE = 256;
    constexpr int WARPS_PER_BLOCK = BLOCK_SIZE / WARP_SIZE;
    const int grid = (n_blocks + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    swiglu_and_q8_kernel<<<grid, BLOCK_SIZE, 0, stream>>>(d_gate, d_up, d_q8_out, n_blocks, rotate_fwht32);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_gemv_rocmfp4_fast_q8_pair_batch(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const BlockQ8* d_x_q8,
    int32_t K,
    int32_t B,
    hipStream_t stream)
{
    dispatch_gemv_rocmfp4_q8_multi_impl<2>(
        d_w0, d_y0, M0, d_w1, d_y1, M1, nullptr, nullptr, 0, nullptr, nullptr, 0, d_x_q8, K, B, stream);
}

void launch_gemv_rocmfp4_fast_q8_pair(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const BlockQ8* d_x_q8,
    int32_t K,
    hipStream_t stream)
{
    launch_gemv_rocmfp4_fast_q8_pair_batch(d_w0, d_y0, M0, d_w1, d_y1, M1, d_x_q8, K, 1, stream);
}

void launch_gemv_rocmfp4_fast_q8_triple_batch(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const void* d_w2, float* d_y2, int32_t M2,
    const BlockQ8* d_x_q8,
    int32_t K,
    int32_t B,
    hipStream_t stream)
{
    dispatch_gemv_rocmfp4_q8_multi_impl<3>(
        d_w0, d_y0, M0, d_w1, d_y1, M1, d_w2, d_y2, M2, nullptr, nullptr, 0, d_x_q8, K, B, stream);
}

void launch_gemv_rocmfp4_fast_q8_triple(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const void* d_w2, float* d_y2, int32_t M2,
    const BlockQ8* d_x_q8,
    int32_t K,
    hipStream_t stream)
{
    launch_gemv_rocmfp4_fast_q8_triple_batch(d_w0, d_y0, M0, d_w1, d_y1, M1, d_w2, d_y2, M2, d_x_q8, K, 1, stream);
}

void launch_gemv_rocmfp4_fast_q8_quad_batch(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const void* d_w2, float* d_y2, int32_t M2,
    const void* d_w3, float* d_y3, int32_t M3,
    const BlockQ8* d_x_q8,
    int32_t K,
    int32_t B,
    hipStream_t stream)
{
    dispatch_gemv_rocmfp4_q8_multi_impl<4>(
        d_w0, d_y0, M0, d_w1, d_y1, M1, d_w2, d_y2, M2, d_w3, d_y3, M3, d_x_q8, K, B, stream);
}

void launch_gemv_rocmfp4_fast_q8_quad(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const void* d_w2, float* d_y2, int32_t M2,
    const void* d_w3, float* d_y3, int32_t M3,
    const BlockQ8* d_x_q8,
    int32_t K,
    hipStream_t stream)
{
    launch_gemv_rocmfp4_fast_q8_quad_batch(
        d_w0, d_y0, M0, d_w1, d_y1, M1, d_w2, d_y2, M2, d_w3, d_y3, M3, d_x_q8, K, 1, stream);
}

void launch_mtp_chain_next(
    const int32_t* d_argmax_tok,
    int32_t* d_verify_tok_slot,
    int32_t* d_mtp_tok_pos,
    bool advance_mtp,
    hipStream_t stream)
{
    mtp_chain_next_kernel<<<1, 1, 0, stream>>>(
        d_argmax_tok, d_verify_tok_slot, d_mtp_tok_pos, advance_mtp);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

// ============================================================================
// Phase 3 (③): On-GPU Interleaved 544B WPERM Preshuffle & DP4A / TM=1 INT8 WMMA
// ============================================================================
namespace {

using wperm_i32x2 = int32_t __attribute__((ext_vector_type(2)));
using wperm_i32x8 = int32_t __attribute__((ext_vector_type(8)));

template <int WARPS_PER_BLOCK>
__global__ void rocmfp4_preshuffle_wperm_kernel(
    const uint8_t* __restrict__ src_v1,
    uint8_t* __restrict__ dst_wperm,
    int32_t M,
    int32_t n_blocks)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub = lane & 15;
    const int half = lane >> 4;
    const int m_tile = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int n_tiles_m = M >> 4;
    if (m_tile >= n_tiles_m) return;

    const int n_pairs = n_blocks >> 1;
    const int m = (m_tile << 4) + sub;
    const size_t src_row_bytes = static_cast<size_t>(n_blocks) * sizeof(BlockRoCmFP4Fast);
    const uint8_t* src_row = src_v1 + static_cast<size_t>(m) * src_row_bytes;

    uint8_t* tile_dst = dst_wperm + static_cast<size_t>(m_tile) * n_pairs * 544;

    for (int kp = 0; kp < n_pairs; ++kp) {
        const uint8_t* b0 = src_row + static_cast<size_t>(kp * 2) * sizeof(BlockRoCmFP4Fast);
        const uint8_t* b1 = b0 + sizeof(BlockRoCmFP4Fast);
        uint32_t q0, q1, q2, q3;
        std::memcpy(&q0, b0 + half * 8 + 0, 4);
        std::memcpy(&q1, b0 + half * 8 + 4, 4);
        std::memcpy(&q2, b1 + half * 8 + 0, 4);
        std::memcpy(&q3, b1 + half * 8 + 4, 4);

        uint8_t* blk = tile_dst + static_cast<size_t>(kp) * 544;
        reinterpret_cast<uint4*>(blk)[lane] = make_uint4(q0, q1, q2, q3);
        blk[512 + lane] = (half == 0) ? b0[16] : b1[16];
    }
}

template <int B>
__device__ __forceinline__ void wperm_dp4a_tile_exec(
    const uint8_t* __restrict__ w_base,
    const BlockQ8* __restrict__ x_q8,
    float* __restrict__ y,
    int32_t M,
    int32_t n_blocks,
    int32_t m_tile,
    int lane)
{
    const int sub = lane & 15;
    const int half = lane >> 4;
    const int n_pairs = n_blocks >> 1;

    const uint8_t* tile_ptr = detail::hoist_saddr_ptr(
        w_base + static_cast<size_t>(m_tile) * n_pairs * 544);

    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    if (n_pairs <= 0) return;

    uint4 w_cur = *reinterpret_cast<const uint4*>(tile_ptr + lane * 16);
    uint8_t s0_cur = tile_ptr[512u + sub];
    uint8_t s1_cur = tile_ptr[528u + sub];

    for (int kp = 0; kp < n_pairs; ++kp) {
        uint4 w_nxt = {0u, 0u, 0u, 0u};
        uint8_t s0_nxt = 0u, s1_nxt = 0u;
        if (kp + 1 < n_pairs) {
            const uint32_t off = static_cast<uint32_t>(kp + 1) * 544u;
            w_nxt = *reinterpret_cast<const uint4*>(tile_ptr + off + lane * 16);
            s0_nxt = tile_ptr[off + 512u + sub];
            s1_nxt = tile_ptr[off + 528u + sub];
        }

        const int2 v0 = detail::decode_rocmfp4_8_nibbles(w_cur.x);
        const int2 v1 = detail::decode_rocmfp4_8_nibbles(w_cur.y);
        const int2 v2 = detail::decode_rocmfp4_8_nibbles(w_cur.z);
        const int2 v3 = detail::decode_rocmfp4_8_nibbles(w_cur.w);
        const float dw0 = detail::ue4m3_half_finite_to_f32(s0_cur);
        const float dw1 = detail::ue4m3_half_finite_to_f32(s1_cur);

        const int ib0 = kp * 2;
        const int half_byte = half * 8;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const BlockQ8& xb0 = x_q8[static_cast<size_t>(b) * n_blocks + ib0];
            const BlockQ8& xb1 = x_q8[static_cast<size_t>(b) * n_blocks + ib0 + 1];

            const auto x0_lo = *reinterpret_cast<const detail::u32x2_align4*>(xb0.qs + half_byte);
            const auto x0_hi = *reinterpret_cast<const detail::u32x2_align4*>(xb0.qs + 16 + half_byte);
            int sumi0 = 0;
            sumi0 = detail::dp4a_i8(v0.x, static_cast<int>(x0_lo.x), sumi0);
            sumi0 = detail::dp4a_i8(v1.x, static_cast<int>(x0_lo.y), sumi0);
            sumi0 = detail::dp4a_i8(v0.y, static_cast<int>(x0_hi.x), sumi0);
            sumi0 = detail::dp4a_i8(v1.y, static_cast<int>(x0_hi.y), sumi0);

            const auto x1_lo = *reinterpret_cast<const detail::u32x2_align4*>(xb1.qs + half_byte);
            const auto x1_hi = *reinterpret_cast<const detail::u32x2_align4*>(xb1.qs + 16 + half_byte);
            int sumi1 = 0;
            sumi1 = detail::dp4a_i8(v2.x, static_cast<int>(x1_lo.x), sumi1);
            sumi1 = detail::dp4a_i8(v3.x, static_cast<int>(x1_lo.y), sumi1);
            sumi1 = detail::dp4a_i8(v2.y, static_cast<int>(x1_hi.x), sumi1);
            sumi1 = detail::dp4a_i8(v3.y, static_cast<int>(x1_hi.y), sumi1);

            acc[b] = fmaf(dw0 * xb0.d, static_cast<float>(sumi0),
                          fmaf(dw1 * xb1.d, static_cast<float>(sumi1), acc[b]));
        }

        w_cur = w_nxt;
        s0_cur = s0_nxt;
        s1_cur = s1_nxt;
    }

    const int m_out = (m_tile << 4) + sub;
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float sum = acc[b] + __shfl_xor(acc[b], 16, 32);
        if (half == 0) {
            y[static_cast<size_t>(b) * M + m_out] = sum;
        }
    }
}

__device__ __forceinline__ void wperm_wmma_tile_exec(
    const uint8_t* __restrict__ w_base,
    const BlockQ8* __restrict__ x_q8,
    float* __restrict__ y,
    int32_t M,
    int32_t n_blocks,
    int32_t B,
    int32_t m_tile,
    int lane)
{
#if defined(__gfx1201__) || defined(__gfx1200__)
    const int sub = lane & 15;
    const int half = lane >> 4;
    const int n_pairs = n_blocks >> 1;

    const uint8_t* tile_ptr = detail::hoist_saddr_ptr(
        w_base + static_cast<size_t>(m_tile) * n_pairs * 544);

    const int bt_safe = (sub < B) ? sub : (B - 1);
    const BlockQ8* x_row = x_q8 + static_cast<size_t>(bt_safe) * n_blocks;
    const int half_byte = half * 8;

    float acc[8];
#pragma unroll
    for (int g = 0; g < 8; ++g) acc[g] = 0.0f;

    if (n_pairs <= 0) return;

    uint4 w_cur = *reinterpret_cast<const uint4*>(tile_ptr + lane * 16);
    uint64_t sc0_cur = 0, sc1_cur = 0;
    std::memcpy(&sc0_cur, tile_ptr + 512u + half_byte, 8);
    std::memcpy(&sc1_cur, tile_ptr + 528u + half_byte, 8);

    for (int kp = 0; kp < n_pairs; ++kp) {
        uint4 w_nxt = {0u, 0u, 0u, 0u};
        uint64_t sc0_nxt = 0, sc1_nxt = 0;
        if (kp + 1 < n_pairs) {
            const uint32_t off = static_cast<uint32_t>(kp + 1) * 544u;
            w_nxt = *reinterpret_cast<const uint4*>(tile_ptr + off + lane * 16);
            std::memcpy(&sc0_nxt, tile_ptr + off + 512u + half_byte, 8);
            std::memcpy(&sc1_nxt, tile_ptr + off + 528u + half_byte, 8);
        }

        const int2 v0 = detail::decode_rocmfp4_8_nibbles(w_cur.x);
        const int2 v1 = detail::decode_rocmfp4_8_nibbles(w_cur.y);
        const int2 v2 = detail::decode_rocmfp4_8_nibbles(w_cur.z);
        const int2 v3 = detail::decode_rocmfp4_8_nibbles(w_cur.w);

        const wperm_i32x2 a0_k0 = {v0.x, v1.x};
        const wperm_i32x2 a0_k1 = {v0.y, v1.y};
        const wperm_i32x2 a1_k0 = {v2.x, v3.x};
        const wperm_i32x2 a1_k1 = {v2.y, v3.y};

        const int ib0 = kp * 2;
        const BlockQ8& xb0 = x_row[ib0];
        const BlockQ8& xb1 = x_row[ib0 + 1];

        const auto b0_lo = *reinterpret_cast<const detail::u32x2_align4*>(xb0.qs + half_byte);
        const auto b0_hi = *reinterpret_cast<const detail::u32x2_align4*>(xb0.qs + 16 + half_byte);
        const auto b1_lo = *reinterpret_cast<const detail::u32x2_align4*>(xb1.qs + half_byte);
        const auto b1_hi = *reinterpret_cast<const detail::u32x2_align4*>(xb1.qs + 16 + half_byte);

        const wperm_i32x2 b0_k0 = {static_cast<int32_t>(b0_lo.x), static_cast<int32_t>(b0_lo.y)};
        const wperm_i32x2 b0_k1 = {static_cast<int32_t>(b0_hi.x), static_cast<int32_t>(b0_hi.y)};
        const wperm_i32x2 b1_k0 = {static_cast<int32_t>(b1_lo.x), static_cast<int32_t>(b1_lo.y)};
        const wperm_i32x2 b1_k1 = {static_cast<int32_t>(b1_hi.x), static_cast<int32_t>(b1_hi.y)};

        wperm_i32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
        wperm_i32x8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0_k0, true, b0_k0, c0, false);
        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1_k0, true, b1_k0, c1, false);
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0_k1, true, b0_k1, c0, false);
        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1_k1, true, b1_k1, c1, false);

        const float dx0 = xb0.d;
        const float dx1 = xb1.d;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const float dw0 = detail::ue4m3_half_finite_to_f32(static_cast<uint8_t>((sc0_cur >> (g * 8)) & 0xFFu));
            const float dw1 = detail::ue4m3_half_finite_to_f32(static_cast<uint8_t>((sc1_cur >> (g * 8)) & 0xFFu));
            acc[g] = fmaf(dw0 * dx0, static_cast<float>(c0[g]),
                          fmaf(dw1 * dx1, static_cast<float>(c1[g]), acc[g]));
        }

        w_cur = w_nxt;
        sc0_cur = sc0_nxt;
        sc1_cur = sc1_nxt;
    }

    if (sub < B) {
        const int m0 = (m_tile << 4) + half * 8;
        float* dst = y + static_cast<size_t>(sub) * M + m0;
        *reinterpret_cast<float4*>(dst)     = make_float4(acc[0], acc[1], acc[2], acc[3]);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    }
#endif
}

template <int B, int WARPS_PER_BLOCK>
__global__ __attribute__((amdgpu_flat_work_group_size(WARPS_PER_BLOCK * 32, WARPS_PER_BLOCK * 32)))
void gemv_rocmfp4_wperm_q8_dp4a_kernel(
    const uint8_t* __restrict__ w_base,
    const BlockQ8* __restrict__ x_q8,
    float* __restrict__ y,
    int32_t M,
    int32_t n_blocks)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m_tile = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (m_tile >= (M >> 4)) return;
    wperm_dp4a_tile_exec<B>(w_base, x_q8, y, M, n_blocks, m_tile, lane);
}

template <int WARPS_PER_BLOCK>
__global__ __attribute__((amdgpu_flat_work_group_size(WARPS_PER_BLOCK * 32, WARPS_PER_BLOCK * 32)))
void gemv_rocmfp4_wperm_q8_wmma_kernel(
    const uint8_t* __restrict__ w_base,
    const BlockQ8* __restrict__ x_q8,
    float* __restrict__ y,
    int32_t M,
    int32_t n_blocks,
    int32_t B)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m_tile = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (m_tile >= (M >> 4)) return;
    wperm_wmma_tile_exec(w_base, x_q8, y, M, n_blocks, B, m_tile, lane);
}

template <int B, int N_MATS, int WARPS_PER_BLOCK>
__global__ __attribute__((amdgpu_flat_work_group_size(WARPS_PER_BLOCK * 32, WARPS_PER_BLOCK * 32)))
void gemv_rocmfp4_wperm_q8_dp4a_multi_kernel(
    const uint8_t* __restrict__ w0, float* __restrict__ y0, int32_t M0,
    const uint8_t* __restrict__ w1, float* __restrict__ y1, int32_t M1,
    const uint8_t* __restrict__ w2, float* __restrict__ y2, int32_t M2,
    const uint8_t* __restrict__ w3, float* __restrict__ y3, int32_t M3,
    const BlockQ8* __restrict__ x_q8,
    int32_t n_blocks)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    int32_t tid_m = blockIdx.x * WARPS_PER_BLOCK + warp_id;

    const int32_t t0 = M0 >> 4;
    if (tid_m < t0) {
        wperm_dp4a_tile_exec<B>(w0, x_q8, y0, M0, n_blocks, tid_m, lane);
        return;
    }
    tid_m -= t0;
    const int32_t t1 = M1 >> 4;
    if (tid_m < t1) {
        wperm_dp4a_tile_exec<B>(w1, x_q8, y1, M1, n_blocks, tid_m, lane);
        return;
    }
    if constexpr (N_MATS >= 3) {
        tid_m -= t1;
        const int32_t t2 = M2 >> 4;
        if (tid_m < t2) {
            wperm_dp4a_tile_exec<B>(w2, x_q8, y2, M2, n_blocks, tid_m, lane);
            return;
        }
        if constexpr (N_MATS >= 4) {
            tid_m -= t2;
            const int32_t t3 = M3 >> 4;
            if (tid_m < t3) {
                wperm_dp4a_tile_exec<B>(w3, x_q8, y3, M3, n_blocks, tid_m, lane);
                return;
            }
        }
    }
}

template <int N_MATS, int WARPS_PER_BLOCK>
__global__ __attribute__((amdgpu_flat_work_group_size(WARPS_PER_BLOCK * 32, WARPS_PER_BLOCK * 32)))
void gemv_rocmfp4_wperm_q8_wmma_multi_kernel(
    const uint8_t* __restrict__ w0, float* __restrict__ y0, int32_t M0,
    const uint8_t* __restrict__ w1, float* __restrict__ y1, int32_t M1,
    const uint8_t* __restrict__ w2, float* __restrict__ y2, int32_t M2,
    const uint8_t* __restrict__ w3, float* __restrict__ y3, int32_t M3,
    const BlockQ8* __restrict__ x_q8,
    int32_t n_blocks,
    int32_t B)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    int32_t tid_m = blockIdx.x * WARPS_PER_BLOCK + warp_id;

    const int32_t t0 = M0 >> 4;
    if (tid_m < t0) {
        wperm_wmma_tile_exec(w0, x_q8, y0, M0, n_blocks, B, tid_m, lane);
        return;
    }
    tid_m -= t0;
    const int32_t t1 = M1 >> 4;
    if (tid_m < t1) {
        wperm_wmma_tile_exec(w1, x_q8, y1, M1, n_blocks, B, tid_m, lane);
        return;
    }
    if constexpr (N_MATS >= 3) {
        tid_m -= t1;
        const int32_t t2 = M2 >> 4;
        if (tid_m < t2) {
            wperm_wmma_tile_exec(w2, x_q8, y2, M2, n_blocks, B, tid_m, lane);
            return;
        }
        if constexpr (N_MATS >= 4) {
            tid_m -= t2;
            const int32_t t3 = M3 >> 4;
            if (tid_m < t3) {
                wperm_wmma_tile_exec(w3, x_q8, y3, M3, n_blocks, B, tid_m, lane);
                return;
            }
        }
    }
}

template <int N_MATS, int DKS>
void launch_wperm_multi_dks(
    const uint8_t* w0, float* y0, int32_t M0,
    const uint8_t* w1, float* y1, int32_t M1,
    const uint8_t* w2, float* y2, int32_t M2,
    const uint8_t* w3, float* y3, int32_t M3,
    const BlockQ8* x_q8, int32_t n_blocks, int32_t B, int32_t total_tiles, hipStream_t stream);

template <int N_MATS>
void dispatch_gemv_rocmfp4_wperm_q8_multi_impl(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const void* d_w2, float* d_y2, int32_t M2,
    const void* d_w3, float* d_y3, int32_t M3,
    const BlockQ8* d_x_q8,
    int32_t K,
    int32_t B,
    hipStream_t stream)
{
    const int32_t n_blocks = K / QK_ROCMFP4;
    const int32_t n_pairs = n_blocks >> 1;
    const int32_t total_tiles = (M0 + M1 + M2 + M3) >> 4;
    const auto* w0 = static_cast<const uint8_t*>(d_w0);
    const auto* w1 = static_cast<const uint8_t*>(d_w1);
    const auto* w2 = static_cast<const uint8_t*>(d_w2);
    const auto* w3 = static_cast<const uint8_t*>(d_w3);

    if (total_tiles <= 640 && n_pairs >= 32) {
        launch_wperm_multi_dks<N_MATS, 8>(w0, d_y0, M0, w1, d_y1, M1, w2, d_y2, M2, w3, d_y3, M3, d_x_q8, n_blocks, B, total_tiles, stream);
        return;
    }
    if (total_tiles <= 2600 && n_pairs >= 16) {
        launch_wperm_multi_dks<N_MATS, 4>(w0, d_y0, M0, w1, d_y1, M1, w2, d_y2, M2, w3, d_y3, M3, d_x_q8, n_blocks, B, total_tiles, stream);
        return;
    }

    constexpr int WARPS_PER_BLOCK = 4;
    const int grid = (total_tiles + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    const dim3 block(WARPS_PER_BLOCK * WARP_SIZE);

    switch (B) {
        case 1: gemv_rocmfp4_wperm_q8_dp4a_multi_kernel<1, N_MATS, WARPS_PER_BLOCK><<<grid, block, 0, stream>>>(w0, d_y0, M0, w1, d_y1, M1, w2, d_y2, M2, w3, d_y3, M3, d_x_q8, n_blocks); break;
        case 2: gemv_rocmfp4_wperm_q8_dp4a_multi_kernel<2, N_MATS, WARPS_PER_BLOCK><<<grid, block, 0, stream>>>(w0, d_y0, M0, w1, d_y1, M1, w2, d_y2, M2, w3, d_y3, M3, d_x_q8, n_blocks); break;
        case 3: gemv_rocmfp4_wperm_q8_dp4a_multi_kernel<3, N_MATS, WARPS_PER_BLOCK><<<grid, block, 0, stream>>>(w0, d_y0, M0, w1, d_y1, M1, w2, d_y2, M2, w3, d_y3, M3, d_x_q8, n_blocks); break;
        case 4: gemv_rocmfp4_wperm_q8_dp4a_multi_kernel<4, N_MATS, WARPS_PER_BLOCK><<<grid, block, 0, stream>>>(w0, d_y0, M0, w1, d_y1, M1, w2, d_y2, M2, w3, d_y3, M3, d_x_q8, n_blocks); break;
        case 5: gemv_rocmfp4_wperm_q8_dp4a_multi_kernel<5, N_MATS, WARPS_PER_BLOCK><<<grid, block, 0, stream>>>(w0, d_y0, M0, w1, d_y1, M1, w2, d_y2, M2, w3, d_y3, M3, d_x_q8, n_blocks); break;
        case 6: gemv_rocmfp4_wperm_q8_dp4a_multi_kernel<6, N_MATS, WARPS_PER_BLOCK><<<grid, block, 0, stream>>>(w0, d_y0, M0, w1, d_y1, M1, w2, d_y2, M2, w3, d_y3, M3, d_x_q8, n_blocks); break;
        default: gemv_rocmfp4_wperm_q8_wmma_multi_kernel<N_MATS, WARPS_PER_BLOCK><<<grid, block, 0, stream>>>(w0, d_y0, M0, w1, d_y1, M1, w2, d_y2, M2, w3, d_y3, M3, d_x_q8, n_blocks, B); break;
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

// Intra-WG Cooperative Split-K (DKS warps per 16-row m_tile) — zero memset, zero atomic, 100% deterministic!
// Keeps all 64 CUs on gfx1201 saturated even for small-M matrices (o_proj, mlp_down, qkvg).
template <int B, int DKS>
__device__ __forceinline__ void wperm_dp4a_tile_dks_exec(
    const uint8_t* __restrict__ w_base,
    const BlockQ8* __restrict__ x_q8,
    float* __restrict__ y,
    int32_t M,
    int32_t n_blocks,
    int32_t m_tile,
    int warp_id,
    int lane)
{
    __shared__ float s_acc[DKS][B][16];
    const int sub = lane & 15;
    const int half = lane >> 4;
    const int n_pairs = n_blocks >> 1;

    const uint8_t* tile_ptr = detail::hoist_saddr_ptr(
        w_base + static_cast<size_t>(m_tile) * n_pairs * 544);

    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    if (warp_id < n_pairs) {
        const uint32_t off0 = static_cast<uint32_t>(warp_id) * 544u;
        uint4 w_cur = *reinterpret_cast<const uint4*>(tile_ptr + off0 + lane * 16);
        uint8_t s0_cur = tile_ptr[off0 + 512u + sub];
        uint8_t s1_cur = tile_ptr[off0 + 528u + sub];

        for (int kp = warp_id; kp < n_pairs; kp += DKS) {
            uint4 w_nxt = {0u, 0u, 0u, 0u};
            uint8_t s0_nxt = 0u, s1_nxt = 0u;
            if (kp + DKS < n_pairs) {
                const uint32_t offn = static_cast<uint32_t>(kp + DKS) * 544u;
                w_nxt = *reinterpret_cast<const uint4*>(tile_ptr + offn + lane * 16);
                s0_nxt = tile_ptr[offn + 512u + sub];
                s1_nxt = tile_ptr[offn + 528u + sub];
            }

            const int2 v0 = detail::decode_rocmfp4_8_nibbles(w_cur.x);
            const int2 v1 = detail::decode_rocmfp4_8_nibbles(w_cur.y);
            const int2 v2 = detail::decode_rocmfp4_8_nibbles(w_cur.z);
            const int2 v3 = detail::decode_rocmfp4_8_nibbles(w_cur.w);
            const float dw0 = detail::ue4m3_half_finite_to_f32(s0_cur);
            const float dw1 = detail::ue4m3_half_finite_to_f32(s1_cur);

            const int ib0 = kp * 2;
            const int half_byte = half * 8;
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const BlockQ8& xb0 = x_q8[static_cast<size_t>(b) * n_blocks + ib0];
                const BlockQ8& xb1 = x_q8[static_cast<size_t>(b) * n_blocks + ib0 + 1];

                const auto x0_lo = *reinterpret_cast<const detail::u32x2_align4*>(xb0.qs + half_byte);
                const auto x0_hi = *reinterpret_cast<const detail::u32x2_align4*>(xb0.qs + 16 + half_byte);
                int sumi0 = 0;
                sumi0 = detail::dp4a_i8(v0.x, static_cast<int>(x0_lo.x), sumi0);
                sumi0 = detail::dp4a_i8(v1.x, static_cast<int>(x0_lo.y), sumi0);
                sumi0 = detail::dp4a_i8(v0.y, static_cast<int>(x0_hi.x), sumi0);
                sumi0 = detail::dp4a_i8(v1.y, static_cast<int>(x0_hi.y), sumi0);

                const auto x1_lo = *reinterpret_cast<const detail::u32x2_align4*>(xb1.qs + half_byte);
                const auto x1_hi = *reinterpret_cast<const detail::u32x2_align4*>(xb1.qs + 16 + half_byte);
                int sumi1 = 0;
                sumi1 = detail::dp4a_i8(v2.x, static_cast<int>(x1_lo.x), sumi1);
                sumi1 = detail::dp4a_i8(v3.x, static_cast<int>(x1_lo.y), sumi1);
                sumi1 = detail::dp4a_i8(v2.y, static_cast<int>(x1_hi.x), sumi1);
                sumi1 = detail::dp4a_i8(v3.y, static_cast<int>(x1_hi.y), sumi1);

                acc[b] = fmaf(dw0 * xb0.d, static_cast<float>(sumi0),
                              fmaf(dw1 * xb1.d, static_cast<float>(sumi1), acc[b]));
            }

            w_cur = w_nxt;
            s0_cur = s0_nxt;
            s1_cur = s1_nxt;
        }
    }

#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float sum = acc[b] + __shfl_xor(acc[b], 16, 32);
        if (half == 0) {
            s_acc[warp_id][b][sub] = sum;
        }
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

template <int DKS>
__device__ __forceinline__ void wperm_wmma_tile_dks_exec(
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
    __shared__ float s_acc[DKS][32][8];
    const int sub = lane & 15;
    const int half = lane >> 4;
    const int n_pairs = n_blocks >> 1;

    const uint8_t* tile_ptr = detail::hoist_saddr_ptr(
        w_base + static_cast<size_t>(m_tile) * n_pairs * 544);

    const int bt_safe = (sub < B) ? sub : (B - 1);
    const BlockQ8* x_row = x_q8 + static_cast<size_t>(bt_safe) * n_blocks;
    const int half_byte = half * 8;

    float acc[8];
#pragma unroll
    for (int g = 0; g < 8; ++g) acc[g] = 0.0f;

    if (warp_id < n_pairs) {
        const uint32_t off0 = static_cast<uint32_t>(warp_id) * 544u;
        uint4 w_cur = *reinterpret_cast<const uint4*>(tile_ptr + off0 + lane * 16);
        uint64_t sc0_cur = 0, sc1_cur = 0;
        std::memcpy(&sc0_cur, tile_ptr + off0 + 512u + half_byte, 8);
        std::memcpy(&sc1_cur, tile_ptr + off0 + 528u + half_byte, 8);

        for (int kp = warp_id; kp < n_pairs; kp += DKS) {
            uint4 w_nxt = {0u, 0u, 0u, 0u};
            uint64_t sc0_nxt = 0, sc1_nxt = 0;
            if (kp + DKS < n_pairs) {
                const uint32_t offn = static_cast<uint32_t>(kp + DKS) * 544u;
                w_nxt = *reinterpret_cast<const uint4*>(tile_ptr + offn + lane * 16);
                std::memcpy(&sc0_nxt, tile_ptr + offn + 512u + half_byte, 8);
                std::memcpy(&sc1_nxt, tile_ptr + offn + 528u + half_byte, 8);
            }

            const int2 v0 = detail::decode_rocmfp4_8_nibbles(w_cur.x);
            const int2 v1 = detail::decode_rocmfp4_8_nibbles(w_cur.y);
            const int2 v2 = detail::decode_rocmfp4_8_nibbles(w_cur.z);
            const int2 v3 = detail::decode_rocmfp4_8_nibbles(w_cur.w);

            const wperm_i32x2 a0_k0 = {v0.x, v1.x};
            const wperm_i32x2 a0_k1 = {v0.y, v1.y};
            const wperm_i32x2 a1_k0 = {v2.x, v3.x};
            const wperm_i32x2 a1_k1 = {v2.y, v3.y};

            const int ib0 = kp * 2;
            const BlockQ8& xb0 = x_row[ib0];
            const BlockQ8& xb1 = x_row[ib0 + 1];

            const auto b0_lo = *reinterpret_cast<const detail::u32x2_align4*>(xb0.qs + half_byte);
            const auto b0_hi = *reinterpret_cast<const detail::u32x2_align4*>(xb0.qs + 16 + half_byte);
            const auto b1_lo = *reinterpret_cast<const detail::u32x2_align4*>(xb1.qs + half_byte);
            const auto b1_hi = *reinterpret_cast<const detail::u32x2_align4*>(xb1.qs + 16 + half_byte);

            const wperm_i32x2 b0_k0 = {static_cast<int32_t>(b0_lo.x), static_cast<int32_t>(b0_lo.y)};
            const wperm_i32x2 b0_k1 = {static_cast<int32_t>(b0_hi.x), static_cast<int32_t>(b0_hi.y)};
            const wperm_i32x2 b1_k0 = {static_cast<int32_t>(b1_lo.x), static_cast<int32_t>(b1_lo.y)};
            const wperm_i32x2 b1_k1 = {static_cast<int32_t>(b1_hi.x), static_cast<int32_t>(b1_hi.y)};

            wperm_i32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
            wperm_i32x8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};
            c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0_k0, true, b0_k0, c0, false);
            c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1_k0, true, b1_k0, c1, false);
            c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0_k1, true, b0_k1, c0, false);
            c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1_k1, true, b1_k1, c1, false);

            const float dx0 = xb0.d;
            const float dx1 = xb1.d;
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                const float dw0 = detail::ue4m3_half_finite_to_f32(static_cast<uint8_t>((sc0_cur >> (g * 8)) & 0xFFu));
                const float dw1 = detail::ue4m3_half_finite_to_f32(static_cast<uint8_t>((sc1_cur >> (g * 8)) & 0xFFu));
                acc[g] = fmaf(dw0 * dx0, static_cast<float>(c0[g]),
                              fmaf(dw1 * dx1, static_cast<float>(c1[g]), acc[g]));
            }

            w_cur = w_nxt;
            sc0_cur = sc0_nxt;
            sc1_cur = sc1_nxt;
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
        *reinterpret_cast<float4*>(dst)     = make_float4(tot[0], tot[1], tot[2], tot[3]);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(tot[4], tot[5], tot[6], tot[7]);
    }
#endif
}

template <int B, int DKS>
__global__ __attribute__((amdgpu_flat_work_group_size(DKS * 32, DKS * 32)))
void gemv_rocmfp4_wperm_q8_dp4a_dks_kernel(
    const uint8_t* __restrict__ w_base,
    const BlockQ8* __restrict__ x_q8,
    float* __restrict__ y,
    int32_t M,
    int32_t n_blocks)
{
    wperm_dp4a_tile_dks_exec<B, DKS>(w_base, x_q8, y, M, n_blocks, blockIdx.x, threadIdx.x >> 5, threadIdx.x & 31);
}

template <int DKS>
__global__ __attribute__((amdgpu_flat_work_group_size(DKS * 32, DKS * 32)))
void gemv_rocmfp4_wperm_q8_wmma_dks_kernel(
    const uint8_t* __restrict__ w_base,
    const BlockQ8* __restrict__ x_q8,
    float* __restrict__ y,
    int32_t M,
    int32_t n_blocks,
    int32_t B)
{
    wperm_wmma_tile_dks_exec<DKS>(w_base, x_q8, y, M, n_blocks, B, blockIdx.x, threadIdx.x >> 5, threadIdx.x & 31);
}

template <int B, int N_MATS, int DKS>
__global__ __attribute__((amdgpu_flat_work_group_size(DKS * 32, DKS * 32)))
void gemv_rocmfp4_wperm_q8_dp4a_dks_multi_kernel(
    const uint8_t* __restrict__ w0, float* __restrict__ y0, int32_t M0,
    const uint8_t* __restrict__ w1, float* __restrict__ y1, int32_t M1,
    const uint8_t* __restrict__ w2, float* __restrict__ y2, int32_t M2,
    const uint8_t* __restrict__ w3, float* __restrict__ y3, int32_t M3,
    const BlockQ8* __restrict__ x_q8,
    int32_t n_blocks)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    int32_t tid_m = blockIdx.x;

    const int32_t t0 = M0 >> 4;
    if (tid_m < t0) { wperm_dp4a_tile_dks_exec<B, DKS>(w0, x_q8, y0, M0, n_blocks, tid_m, warp_id, lane); return; }
    tid_m -= t0;
    const int32_t t1 = M1 >> 4;
    if (tid_m < t1) { wperm_dp4a_tile_dks_exec<B, DKS>(w1, x_q8, y1, M1, n_blocks, tid_m, warp_id, lane); return; }
    if constexpr (N_MATS >= 3) {
        tid_m -= t1;
        const int32_t t2 = M2 >> 4;
        if (tid_m < t2) { wperm_dp4a_tile_dks_exec<B, DKS>(w2, x_q8, y2, M2, n_blocks, tid_m, warp_id, lane); return; }
        if constexpr (N_MATS >= 4) {
            tid_m -= t2;
            const int32_t t3 = M3 >> 4;
            if (tid_m < t3) { wperm_dp4a_tile_dks_exec<B, DKS>(w3, x_q8, y3, M3, n_blocks, tid_m, warp_id, lane); return; }
        }
    }
}

template <int N_MATS, int DKS>
__global__ __attribute__((amdgpu_flat_work_group_size(DKS * 32, DKS * 32)))
void gemv_rocmfp4_wperm_q8_wmma_dks_multi_kernel(
    const uint8_t* __restrict__ w0, float* __restrict__ y0, int32_t M0,
    const uint8_t* __restrict__ w1, float* __restrict__ y1, int32_t M1,
    const uint8_t* __restrict__ w2, float* __restrict__ y2, int32_t M2,
    const uint8_t* __restrict__ w3, float* __restrict__ y3, int32_t M3,
    const BlockQ8* __restrict__ x_q8,
    int32_t n_blocks,
    int32_t B)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    int32_t tid_m = blockIdx.x;

    const int32_t t0 = M0 >> 4;
    if (tid_m < t0) { wperm_wmma_tile_dks_exec<DKS>(w0, x_q8, y0, M0, n_blocks, B, tid_m, warp_id, lane); return; }
    tid_m -= t0;
    const int32_t t1 = M1 >> 4;
    if (tid_m < t1) { wperm_wmma_tile_dks_exec<DKS>(w1, x_q8, y1, M1, n_blocks, B, tid_m, warp_id, lane); return; }
    if constexpr (N_MATS >= 3) {
        tid_m -= t1;
        const int32_t t2 = M2 >> 4;
        if (tid_m < t2) { wperm_wmma_tile_dks_exec<DKS>(w2, x_q8, y2, M2, n_blocks, B, tid_m, warp_id, lane); return; }
        if constexpr (N_MATS >= 4) {
            tid_m -= t2;
            const int32_t t3 = M3 >> 4;
            if (tid_m < t3) { wperm_wmma_tile_dks_exec<DKS>(w3, x_q8, y3, M3, n_blocks, B, tid_m, warp_id, lane); return; }
        }
    }
}

template <int N_MATS, int DKS>
void launch_wperm_multi_dks(
    const uint8_t* w0, float* y0, int32_t M0,
    const uint8_t* w1, float* y1, int32_t M1,
    const uint8_t* w2, float* y2, int32_t M2,
    const uint8_t* w3, float* y3, int32_t M3,
    const BlockQ8* x_q8, int32_t n_blocks, int32_t B, int32_t total_tiles, hipStream_t stream)
{
    const dim3 block(DKS * WARP_SIZE);
    const int32_t n_pairs = n_blocks >> 1;
    const int32_t dp4a_max_b = (DKS >= 8 && n_pairs <= 40) ? 8 : 5;
    if (B <= dp4a_max_b) {
        switch (B) {
            case 1: gemv_rocmfp4_wperm_q8_dp4a_dks_multi_kernel<1, N_MATS, DKS><<<total_tiles, block, 0, stream>>>(w0, y0, M0, w1, y1, M1, w2, y2, M2, w3, y3, M3, x_q8, n_blocks); break;
            case 2: gemv_rocmfp4_wperm_q8_dp4a_dks_multi_kernel<2, N_MATS, DKS><<<total_tiles, block, 0, stream>>>(w0, y0, M0, w1, y1, M1, w2, y2, M2, w3, y3, M3, x_q8, n_blocks); break;
            case 3: gemv_rocmfp4_wperm_q8_dp4a_dks_multi_kernel<3, N_MATS, DKS><<<total_tiles, block, 0, stream>>>(w0, y0, M0, w1, y1, M1, w2, y2, M2, w3, y3, M3, x_q8, n_blocks); break;
            case 4: gemv_rocmfp4_wperm_q8_dp4a_dks_multi_kernel<4, N_MATS, DKS><<<total_tiles, block, 0, stream>>>(w0, y0, M0, w1, y1, M1, w2, y2, M2, w3, y3, M3, x_q8, n_blocks); break;
            case 5: gemv_rocmfp4_wperm_q8_dp4a_dks_multi_kernel<5, N_MATS, DKS><<<total_tiles, block, 0, stream>>>(w0, y0, M0, w1, y1, M1, w2, y2, M2, w3, y3, M3, x_q8, n_blocks); break;
            case 6: gemv_rocmfp4_wperm_q8_dp4a_dks_multi_kernel<6, N_MATS, DKS><<<total_tiles, block, 0, stream>>>(w0, y0, M0, w1, y1, M1, w2, y2, M2, w3, y3, M3, x_q8, n_blocks); break;
            case 7: gemv_rocmfp4_wperm_q8_dp4a_dks_multi_kernel<7, N_MATS, DKS><<<total_tiles, block, 0, stream>>>(w0, y0, M0, w1, y1, M1, w2, y2, M2, w3, y3, M3, x_q8, n_blocks); break;
            case 8: gemv_rocmfp4_wperm_q8_dp4a_dks_multi_kernel<8, N_MATS, DKS><<<total_tiles, block, 0, stream>>>(w0, y0, M0, w1, y1, M1, w2, y2, M2, w3, y3, M3, x_q8, n_blocks); break;
            default: gemv_rocmfp4_wperm_q8_wmma_dks_multi_kernel<N_MATS, DKS><<<total_tiles, block, 0, stream>>>(w0, y0, M0, w1, y1, M1, w2, y2, M2, w3, y3, M3, x_q8, n_blocks, B); break;
        }
    } else {
        gemv_rocmfp4_wperm_q8_wmma_dks_multi_kernel<N_MATS, DKS><<<total_tiles, block, 0, stream>>>(w0, y0, M0, w1, y1, M1, w2, y2, M2, w3, y3, M3, x_q8, n_blocks, B);
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

} // namespace

void launch_rocmfp4_preshuffle_wperm(
    const void* d_src_v1,
    void* d_dst_wperm,
    int32_t M,
    int32_t K,
    hipStream_t stream)
{
    if ((M % 16) != 0 || (K % 64) != 0) {
        std::fprintf(stderr, "launch_rocmfp4_preshuffle_wperm requires M%%16==0 && K%%64==0 (got M=%d, K=%d)\n", M, K);
        std::abort();
    }
    constexpr int WARPS_PER_BLOCK = 4;
    const int32_t n_tiles = M >> 4;
    const int grid = (n_tiles + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    rocmfp4_preshuffle_wperm_kernel<WARPS_PER_BLOCK><<<grid, WARPS_PER_BLOCK * WARP_SIZE, 0, stream>>>(
        static_cast<const uint8_t*>(d_src_v1),
        static_cast<uint8_t*>(d_dst_wperm),
        M, K / QK_ROCMFP4);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_gemv_rocmfp4_wperm_q8_batch(
    const void* d_wperm,
    const BlockQ8* d_x_q8,
    float* d_y,
    int32_t M,
    int32_t K,
    int32_t B,
    hipStream_t stream)
{
    const int32_t n_blocks = K / QK_ROCMFP4;
    const int32_t n_pairs = n_blocks >> 1;
    const int32_t n_tiles = M >> 4;
    const auto* w = static_cast<const uint8_t*>(d_wperm);

    auto launch_single_dks = [&]<int DKS>() {
        const dim3 block(DKS * WARP_SIZE);
        const int32_t dp4a_max_b = (DKS >= 8 && n_pairs <= 40) ? 8 : 5;
        if (B <= dp4a_max_b) {
            switch (B) {
                case 1: gemv_rocmfp4_wperm_q8_dp4a_dks_kernel<1, DKS><<<n_tiles, block, 0, stream>>>(w, d_x_q8, d_y, M, n_blocks); break;
                case 2: gemv_rocmfp4_wperm_q8_dp4a_dks_kernel<2, DKS><<<n_tiles, block, 0, stream>>>(w, d_x_q8, d_y, M, n_blocks); break;
                case 3: gemv_rocmfp4_wperm_q8_dp4a_dks_kernel<3, DKS><<<n_tiles, block, 0, stream>>>(w, d_x_q8, d_y, M, n_blocks); break;
                case 4: gemv_rocmfp4_wperm_q8_dp4a_dks_kernel<4, DKS><<<n_tiles, block, 0, stream>>>(w, d_x_q8, d_y, M, n_blocks); break;
                case 5: gemv_rocmfp4_wperm_q8_dp4a_dks_kernel<5, DKS><<<n_tiles, block, 0, stream>>>(w, d_x_q8, d_y, M, n_blocks); break;
                case 6: gemv_rocmfp4_wperm_q8_dp4a_dks_kernel<6, DKS><<<n_tiles, block, 0, stream>>>(w, d_x_q8, d_y, M, n_blocks); break;
                case 7: gemv_rocmfp4_wperm_q8_dp4a_dks_kernel<7, DKS><<<n_tiles, block, 0, stream>>>(w, d_x_q8, d_y, M, n_blocks); break;
                case 8: gemv_rocmfp4_wperm_q8_dp4a_dks_kernel<8, DKS><<<n_tiles, block, 0, stream>>>(w, d_x_q8, d_y, M, n_blocks); break;
                default: gemv_rocmfp4_wperm_q8_wmma_dks_kernel<DKS><<<n_tiles, block, 0, stream>>>(w, d_x_q8, d_y, M, n_blocks, B); break;
            }
        } else {
            gemv_rocmfp4_wperm_q8_wmma_dks_kernel<DKS><<<n_tiles, block, 0, stream>>>(w, d_x_q8, d_y, M, n_blocks, B);
        }
        ARKUNA_HIP_CHECK(hipGetLastError());
    };

    if (n_tiles <= 640 && n_pairs >= 32)  { launch_single_dks.template operator()<8>(); return; }
    if (n_tiles <= 2600 && n_pairs >= 16) { launch_single_dks.template operator()<4>(); return; }

    constexpr int WARPS_PER_BLOCK = 4;
    const int grid = (n_tiles + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    const dim3 block(WARPS_PER_BLOCK * WARP_SIZE);

    switch (B) {
        case 1: gemv_rocmfp4_wperm_q8_dp4a_kernel<1, WARPS_PER_BLOCK><<<grid, block, 0, stream>>>(w, d_x_q8, d_y, M, n_blocks); break;
        case 2: gemv_rocmfp4_wperm_q8_dp4a_kernel<2, WARPS_PER_BLOCK><<<grid, block, 0, stream>>>(w, d_x_q8, d_y, M, n_blocks); break;
        case 3: gemv_rocmfp4_wperm_q8_dp4a_kernel<3, WARPS_PER_BLOCK><<<grid, block, 0, stream>>>(w, d_x_q8, d_y, M, n_blocks); break;
        case 4: gemv_rocmfp4_wperm_q8_dp4a_kernel<4, WARPS_PER_BLOCK><<<grid, block, 0, stream>>>(w, d_x_q8, d_y, M, n_blocks); break;
        case 5: gemv_rocmfp4_wperm_q8_dp4a_kernel<5, WARPS_PER_BLOCK><<<grid, block, 0, stream>>>(w, d_x_q8, d_y, M, n_blocks); break;
        case 6: gemv_rocmfp4_wperm_q8_dp4a_kernel<6, WARPS_PER_BLOCK><<<grid, block, 0, stream>>>(w, d_x_q8, d_y, M, n_blocks); break;
        default: gemv_rocmfp4_wperm_q8_wmma_kernel<WARPS_PER_BLOCK><<<grid, block, 0, stream>>>(w, d_x_q8, d_y, M, n_blocks, B); break;
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_gemv_rocmfp4_wperm_q8_pair_batch(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const BlockQ8* d_x_q8,
    int32_t K,
    int32_t B,
    hipStream_t stream)
{
    dispatch_gemv_rocmfp4_wperm_q8_multi_impl<2>(
        d_w0, d_y0, M0, d_w1, d_y1, M1, nullptr, nullptr, 0, nullptr, nullptr, 0, d_x_q8, K, B, stream);
}

void launch_gemv_rocmfp4_wperm_q8_triple_batch(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const void* d_w2, float* d_y2, int32_t M2,
    const BlockQ8* d_x_q8,
    int32_t K,
    int32_t B,
    hipStream_t stream)
{
    dispatch_gemv_rocmfp4_wperm_q8_multi_impl<3>(
        d_w0, d_y0, M0, d_w1, d_y1, M1, d_w2, d_y2, M2, nullptr, nullptr, 0, d_x_q8, K, B, stream);
}

void launch_gemv_rocmfp4_wperm_q8_quad_batch(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const void* d_w2, float* d_y2, int32_t M2,
    const void* d_w3, float* d_y3, int32_t M3,
    const BlockQ8* d_x_q8,
    int32_t K,
    int32_t B,
    hipStream_t stream)
{
    dispatch_gemv_rocmfp4_wperm_q8_multi_impl<4>(
        d_w0, d_y0, M0, d_w1, d_y1, M1, d_w2, d_y2, M2, d_w3, d_y3, M3, d_x_q8, K, B, stream);
}

namespace {

template <int B, int DKS>
__global__ __attribute__((amdgpu_flat_work_group_size(4 * DKS * 32, 4 * DKS * 32)))
void gemv_rocmfp4_wperm_q8_swiglu_q8_dp4a_kernel(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const BlockQ8* __restrict__ x_q8,
    BlockQ8* __restrict__ y_q8,
    int32_t n_blocks,
    int32_t n_out_blocks)
{
    __shared__ float s_part[4][DKS][B][16];
    const int blk32 = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_tile = warp_id / DKS;   // 0=gate_lo16, 1=gate_hi16, 2=up_lo16, 3=up_hi16
    const int k_split  = warp_id % DKS;   // 0..DKS-1
    const int sub = lane & 15;
    const int half = lane >> 4;
    const int n_pairs = n_blocks >> 1;

    const uint8_t* w_base = (sub_tile < 2) ? w_gate : w_up;
    const int32_t m_tile = (blk32 << 1) + (sub_tile & 1);
    const uint8_t* tile_ptr = detail::hoist_saddr_ptr(
        w_base + static_cast<size_t>(m_tile) * n_pairs * 544);

    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    if (k_split < n_pairs) {
        const uint32_t off0 = static_cast<uint32_t>(k_split) * 544u;
        uint4 w_cur = *reinterpret_cast<const uint4*>(tile_ptr + off0 + lane * 16);
        uint8_t s0_cur = tile_ptr[off0 + 512u + sub];
        uint8_t s1_cur = tile_ptr[off0 + 528u + sub];
        const int half_byte = half * 8;

        for (int kp = k_split; kp < n_pairs; kp += DKS) {
            uint4 w_nxt = {0u, 0u, 0u, 0u};
            uint8_t s0_nxt = 0u, s1_nxt = 0u;
            if (kp + DKS < n_pairs) {
                const uint32_t offn = static_cast<uint32_t>(kp + DKS) * 544u;
                w_nxt = *reinterpret_cast<const uint4*>(tile_ptr + offn + lane * 16);
                s0_nxt = tile_ptr[offn + 512u + sub];
                s1_nxt = tile_ptr[offn + 528u + sub];
            }

            const int2 v0 = detail::decode_rocmfp4_8_nibbles(w_cur.x);
            const int2 v1 = detail::decode_rocmfp4_8_nibbles(w_cur.y);
            const int2 v2 = detail::decode_rocmfp4_8_nibbles(w_cur.z);
            const int2 v3 = detail::decode_rocmfp4_8_nibbles(w_cur.w);
            const float dw0 = detail::ue4m3_half_finite_to_f32(s0_cur);
            const float dw1 = detail::ue4m3_half_finite_to_f32(s1_cur);

            const int ib0 = kp * 2;
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const BlockQ8& xb0 = x_q8[static_cast<size_t>(b) * n_blocks + ib0];
                const BlockQ8& xb1 = x_q8[static_cast<size_t>(b) * n_blocks + ib0 + 1];

                const auto x0_lo = *reinterpret_cast<const detail::u32x2_align4*>(xb0.qs + half_byte);
                const auto x0_hi = *reinterpret_cast<const detail::u32x2_align4*>(xb0.qs + 16 + half_byte);
                int sumi0 = 0;
                sumi0 = detail::dp4a_i8(v0.x, static_cast<int>(x0_lo.x), sumi0);
                sumi0 = detail::dp4a_i8(v1.x, static_cast<int>(x0_lo.y), sumi0);
                sumi0 = detail::dp4a_i8(v0.y, static_cast<int>(x0_hi.x), sumi0);
                sumi0 = detail::dp4a_i8(v1.y, static_cast<int>(x0_hi.y), sumi0);

                const auto x1_lo = *reinterpret_cast<const detail::u32x2_align4*>(xb1.qs + half_byte);
                const auto x1_hi = *reinterpret_cast<const detail::u32x2_align4*>(xb1.qs + 16 + half_byte);
                int sumi1 = 0;
                sumi1 = detail::dp4a_i8(v2.x, static_cast<int>(x1_lo.x), sumi1);
                sumi1 = detail::dp4a_i8(v3.x, static_cast<int>(x1_lo.y), sumi1);
                sumi1 = detail::dp4a_i8(v2.y, static_cast<int>(x1_hi.x), sumi1);
                sumi1 = detail::dp4a_i8(v3.y, static_cast<int>(x1_hi.y), sumi1);

                acc[b] = fmaf(dw0 * xb0.d, static_cast<float>(sumi0),
                              fmaf(dw1 * xb1.d, static_cast<float>(sumi1), acc[b]));
            }

            w_cur = w_nxt;
            s0_cur = s0_nxt;
            s1_cur = s1_nxt;
        }
    }

#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float sum = acc[b] + __shfl_xor(acc[b], 16, 32);
        if (half == 0) {
            s_part[sub_tile][k_split][b][sub] = sum;
        }
    }
    __syncthreads();

    if (warp_id < B) {
        const int b = warp_id;
        float g = 0.0f;
        float u = 0.0f;
#pragma unroll
        for (int ks = 0; ks < DKS; ++ks) {
            g += s_part[half][ks][b][sub];
            u += s_part[2 + half][ks][b][sub];
        }
        const float val = (g / (1.0f + __expf(-g))) * u;
        const float amax = detail::warp_reduce_max(fabsf(val));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(val * inv_d)));
        BlockQ8& dst = y_q8[static_cast<size_t>(b) * n_out_blocks + blk32];
        dst.qs[lane] = static_cast<int8_t>(q);
        if (lane == 0) dst.d = d;
    }
}

template <int DKS>
__global__ __attribute__((amdgpu_flat_work_group_size(4 * DKS * 32, 4 * DKS * 32)))
void gemv_rocmfp4_wperm_q8_swiglu_q8_wmma_kernel(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const BlockQ8* __restrict__ x_q8,
    BlockQ8* __restrict__ y_q8,
    int32_t n_blocks,
    int32_t n_out_blocks,
    int32_t B)
{
#if defined(__gfx1201__) || defined(__gfx1200__)
    __shared__ float s_part[4][DKS][16][17]; // [sub_tile][k_split][b_sub][half*8 + g], padded to avoid bank conflicts
    const int blk32 = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_tile = warp_id / DKS;
    const int k_split  = warp_id % DKS;
    const int sub = lane & 15;
    const int half = lane >> 4;
    const int n_pairs = n_blocks >> 1;

    const uint8_t* w_base = (sub_tile < 2) ? w_gate : w_up;
    const int32_t m_tile = (blk32 << 1) + (sub_tile & 1);
    const uint8_t* tile_ptr = detail::hoist_saddr_ptr(
        w_base + static_cast<size_t>(m_tile) * n_pairs * 544);

    const int bt_safe = (sub < B) ? sub : (B - 1);
    const BlockQ8* x_row = x_q8 + static_cast<size_t>(bt_safe) * n_blocks;
    const int half_byte = half * 8;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (k_split < n_pairs) {
        const uint32_t off0 = static_cast<uint32_t>(k_split) * 544u;
        uint4 w_cur = *reinterpret_cast<const uint4*>(tile_ptr + off0 + lane * 16);
        uint64_t sc0_cur = 0, sc1_cur = 0;
        std::memcpy(&sc0_cur, tile_ptr + off0 + 512u + half_byte, 8);
        std::memcpy(&sc1_cur, tile_ptr + off0 + 528u + half_byte, 8);

        for (int kp = k_split; kp < n_pairs; kp += DKS) {
            uint4 w_nxt = {0u, 0u, 0u, 0u};
            uint64_t sc0_nxt = 0, sc1_nxt = 0;
            if (kp + DKS < n_pairs) {
                const uint32_t offn = static_cast<uint32_t>(kp + DKS) * 544u;
                w_nxt = *reinterpret_cast<const uint4*>(tile_ptr + offn + lane * 16);
                std::memcpy(&sc0_nxt, tile_ptr + offn + 512u + half_byte, 8);
                std::memcpy(&sc1_nxt, tile_ptr + offn + 528u + half_byte, 8);
            }

            const int2 v0 = detail::decode_rocmfp4_8_nibbles(w_cur.x);
            const int2 v1 = detail::decode_rocmfp4_8_nibbles(w_cur.y);
            const int2 v2 = detail::decode_rocmfp4_8_nibbles(w_cur.z);
            const int2 v3 = detail::decode_rocmfp4_8_nibbles(w_cur.w);

            const wperm_i32x2 a0_k0 = {v0.x, v1.x};
            const wperm_i32x2 a0_k1 = {v0.y, v1.y};
            const wperm_i32x2 a1_k0 = {v2.x, v3.x};
            const wperm_i32x2 a1_k1 = {v2.y, v3.y};

            const int ib0 = kp * 2;
            const BlockQ8& xb0 = x_row[ib0];
            const BlockQ8& xb1 = x_row[ib0 + 1];

            const auto b0_lo = *reinterpret_cast<const detail::u32x2_align4*>(xb0.qs + half_byte);
            const auto b0_hi = *reinterpret_cast<const detail::u32x2_align4*>(xb0.qs + 16 + half_byte);
            const auto b1_lo = *reinterpret_cast<const detail::u32x2_align4*>(xb1.qs + half_byte);
            const auto b1_hi = *reinterpret_cast<const detail::u32x2_align4*>(xb1.qs + 16 + half_byte);

            const wperm_i32x2 b0_k0 = {static_cast<int32_t>(b0_lo.x), static_cast<int32_t>(b0_lo.y)};
            const wperm_i32x2 b0_k1 = {static_cast<int32_t>(b0_hi.x), static_cast<int32_t>(b0_hi.y)};
            const wperm_i32x2 b1_k0 = {static_cast<int32_t>(b1_lo.x), static_cast<int32_t>(b1_lo.y)};
            const wperm_i32x2 b1_k1 = {static_cast<int32_t>(b1_hi.x), static_cast<int32_t>(b1_hi.y)};

            wperm_i32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
            wperm_i32x8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};
            c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0_k0, true, b0_k0, c0, false);
            c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1_k0, true, b1_k0, c1, false);
            c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0_k1, true, b0_k1, c0, false);
            c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1_k1, true, b1_k1, c1, false);

            const float dx0 = xb0.d;
            const float dx1 = xb1.d;
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                const float dw0 = detail::ue4m3_half_finite_to_f32(static_cast<uint8_t>((sc0_cur >> (g * 8)) & 0xFFu));
                const float dw1 = detail::ue4m3_half_finite_to_f32(static_cast<uint8_t>((sc1_cur >> (g * 8)) & 0xFFu));
                acc[g] = fmaf(dw0 * dx0, static_cast<float>(c0[g]),
                              fmaf(dw1 * dx1, static_cast<float>(c1[g]), acc[g]));
            }

            w_cur = w_nxt;
            sc0_cur = sc0_nxt;
            sc1_cur = sc1_nxt;
        }
    }

    if (sub < B) {
        const int col0 = half * 8;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            s_part[sub_tile][k_split][sub][col0 + g] = acc[g];
        }
    }
    __syncthreads();

    for (int b = warp_id; b < B; b += 4 * DKS) {
        const int t_half = lane >> 4;
        const int row16 = lane & 15;
        float g = 0.0f;
        float u = 0.0f;
#pragma unroll
        for (int ks = 0; ks < DKS; ++ks) {
            g += s_part[t_half][ks][b][row16];
            u += s_part[2 + t_half][ks][b][row16];
        }
        const float val = (g / (1.0f + __expf(-g))) * u;
        const float amax = detail::warp_reduce_max(fabsf(val));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(val * inv_d)));
        BlockQ8& dst = y_q8[static_cast<size_t>(b) * n_out_blocks + blk32];
        dst.qs[lane] = static_cast<int8_t>(q);
        if (lane == 0) dst.d = d;
    }
#endif
}

template <int DKS>
void launch_wperm_swiglu_q8_dks(
    const uint8_t* w_gate,
    const uint8_t* w_up,
    const BlockQ8* x_q8,
    BlockQ8* y_q8,
    int32_t M,
    int32_t n_blocks,
    int32_t B,
    hipStream_t stream)
{
    const int32_t n_out_blocks = M >> 5;
    const dim3 block(4 * DKS * WARP_SIZE);
    switch (B) {
        case 1: gemv_rocmfp4_wperm_q8_swiglu_q8_dp4a_kernel<1, DKS><<<n_out_blocks, block, 0, stream>>>(w_gate, w_up, x_q8, y_q8, n_blocks, n_out_blocks); break;
        case 2: gemv_rocmfp4_wperm_q8_swiglu_q8_dp4a_kernel<2, DKS><<<n_out_blocks, block, 0, stream>>>(w_gate, w_up, x_q8, y_q8, n_blocks, n_out_blocks); break;
        case 3: gemv_rocmfp4_wperm_q8_swiglu_q8_dp4a_kernel<3, DKS><<<n_out_blocks, block, 0, stream>>>(w_gate, w_up, x_q8, y_q8, n_blocks, n_out_blocks); break;
        case 4: gemv_rocmfp4_wperm_q8_swiglu_q8_dp4a_kernel<4, DKS><<<n_out_blocks, block, 0, stream>>>(w_gate, w_up, x_q8, y_q8, n_blocks, n_out_blocks); break;
        case 5: gemv_rocmfp4_wperm_q8_swiglu_q8_dp4a_kernel<5, DKS><<<n_out_blocks, block, 0, stream>>>(w_gate, w_up, x_q8, y_q8, n_blocks, n_out_blocks); break;
        default: gemv_rocmfp4_wperm_q8_swiglu_q8_wmma_kernel<DKS><<<n_out_blocks, block, 0, stream>>>(w_gate, w_up, x_q8, y_q8, n_blocks, n_out_blocks, B); break;
    }
    ARKUNA_HIP_CHECK(hipGetLastError());
}

} // namespace

void launch_gemv_rocmfp4_wperm_q8_swiglu_q8_batch(
    const void* d_w_gate,
    const void* d_w_up,
    const BlockQ8* d_x_q8,
    BlockQ8* d_y_q8,
    int32_t M,
    int32_t K,
    int32_t B,
    hipStream_t stream,
    int32_t dks_override)
{
    if ((M % 32) != 0 || (K % 64) != 0 || B < 1 || B > 16) {
        std::fprintf(stderr, "launch_gemv_rocmfp4_wperm_q8_swiglu_q8_batch invalid shape M=%d K=%d B=%d\n", M, K, B);
        std::abort();
    }
    const auto* wg = static_cast<const uint8_t*>(d_w_gate);
    const auto* wu = static_cast<const uint8_t*>(d_w_up);
    const int32_t n_blocks = K / QK_ROCMFP4;
    const int32_t dks = (dks_override == 2 || dks_override == 4) ? dks_override : 4;
    if (dks == 4) {
        launch_wperm_swiglu_q8_dks<4>(wg, wu, d_x_q8, d_y_q8, M, n_blocks, B, stream);
    } else {
        launch_wperm_swiglu_q8_dks<2>(wg, wu, d_x_q8, d_y_q8, M, n_blocks, B, stream);
    }
}

} // namespace kernels
} // namespace arkuna
