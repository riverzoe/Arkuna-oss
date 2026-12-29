#pragma once

#include <cmath>
#include <cstring>
#include "arkuna/kernels/common.hpp"

namespace arkuna {
namespace kernels {
namespace detail {

constexpr int WARP_SIZE = 32;

// 4-byte-aligned 64-bit / 128-bit vector types for safe loads from 36-byte BlockQ8 structs
using u32x2_align4 = uint32_t __attribute__((ext_vector_type(2), aligned(4)));
using u32x4_align4 = uint32_t __attribute__((ext_vector_type(4), aligned(4)));

// Hoist a wave-uniform 64-bit base pointer into SGPRs so base + uint32_t offsets
// compile to SADDR global_load instructions (eliminating per-lane v_add_co pairs).
__device__ __forceinline__ const uint8_t* hoist_saddr_ptr(const uint8_t* p) {
#if defined(__gfx1201__) || defined(__gfx1200__)
    const uint64_t addr = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr >> 32));
    return reinterpret_cast<const uint8_t*>((static_cast<uint64_t>(hi) << 32) | lo);
#else
    return p;
#endif
}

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

    float mx = smem[0];
#pragma unroll
    for (int w = 1; w < NUM_WARPS; ++w) {
        mx = fmaxf(mx, smem[w]);
    }
    __syncthreads();
    return mx;
}

__device__ __forceinline__ uint32_t pack_fp8x4_e4m3(float f0, float f1, float f2, float f3) {
#if defined(__HIP_DEVICE_COMPILE__)
    f0 = fminf(fmaxf(f0, -448.0f), 448.0f);
    f1 = fminf(fmaxf(f1, -448.0f), 448.0f);
    f2 = fminf(fmaxf(f2, -448.0f), 448.0f);
    f3 = fminf(fmaxf(f3, -448.0f), 448.0f);
    uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(f0, f1, 0u, false);
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(f2, f3, pk, true);
    return pk;
#else
    (void)f0; (void)f1; (void)f2; (void)f3;
    return 0u;
#endif
}

__device__ __forceinline__ float4 unpack_fp8x4_e4m3(uint32_t pk) {
#if defined(__HIP_DEVICE_COMPILE__)
    const auto lo = __builtin_amdgcn_cvt_pk_f32_fp8(pk, false);
    const auto hi = __builtin_amdgcn_cvt_pk_f32_fp8(pk, true);
    return make_float4(lo[0], lo[1], hi[0], hi[1]);
#else
    (void)pk;
    return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#endif
}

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

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ int2 decode_rocmfp4_8_nibbles(uint32_t q4) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr uint32_t values0 = 0x03020100u;
    constexpr uint32_t values1 = 0x0a080604u;
    constexpr uint32_t values2 = 0xfdfeff00u;
    constexpr uint32_t values3 = 0xf6f8fafcu;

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

// Fast RDNA 4 (gfx1201) v_perm_b32 + Sign-XOR decoder: ROCmFP4 ({0,1,2,3,4,6,8,10}) -> FP8 E4M3FN
// 2 v_perm_b32 + 2 XOR (3x fewer VALU instructions than INT8 decode_rocmfp4_8_nibbles)
__device__ __forceinline__ int2 decode_rocmfp4_8_nibbles_fp8(uint32_t q4) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr uint32_t lut_lo = 0x44403800u; // FP8 E4M3FN: {0, 1, 2, 3}
    constexpr uint32_t lut_hi = 0x52504c48u; // FP8 E4M3FN: {4, 6, 8, 10}

    const uint32_t q_even = q4;
    const uint32_t q_odd  = q4 >> 4;

    const uint32_t mag_even = __builtin_amdgcn_perm(lut_hi, lut_lo, q_even & 0x07070707u);
    const uint32_t mag_odd  = __builtin_amdgcn_perm(lut_hi, lut_lo, q_odd  & 0x07070707u);

    const uint32_t sgn_even = (q_even & 0x08080808u) << 4;
    const uint32_t sgn_odd  = (q_odd  & 0x08080808u) << 4;

    return make_int2(
        static_cast<int>(mag_even ^ sgn_even),
        static_cast<int>(mag_odd  ^ sgn_odd));
#else
    return make_int2(0, 0);
#endif
}

// ============================================================================
// Wave32 Zero-LDS Normalized Sylvester Fast Walsh-Hadamard Transforms (FWHT)
// Orthogonal & self-inverse: H_d^T == H_d, H_d * H_d == I_d -> (W H_d)(H_d x) == W x
// ============================================================================

/**
 * @brief In-place 32-point normalized FWHT across 32 lanes of a Wave32 wavefront (0 B LDS).
 * Each lane holds element `lane_id` (0..31). 5 __shfl_xor stages + 1/sqrt(32) scale.
 */
__device__ __forceinline__ float wave32_fwht32_inplace(float val, int lane_id) {
#pragma unroll
    for (int s = 1; s < WARP_SIZE; s <<= 1) {
        const float partner = __shfl_xor(val, s, WARP_SIZE);
        const float sign = (lane_id & s) ? -1.0f : 1.0f;
        val = fmaf(val, sign, partner);
    }
    return val * 0.1767766952966368811f; // 1 / sqrt(32)
}

/**
 * @brief In-place 64-point or 128-point normalized FWHT across a Wave32 wavefront (0 B LDS).
 * Each lane holds 4 contiguous floats at `4 * lane_id + {0, 1, 2, 3}` (128 floats per wave):
 *   - ROT_DIM == 128: 1 x 128-point FWHT across all 32 lanes
 *   - ROT_DIM == 64:  2 x independent 64-point FWHTs across lanes 0..15 and 16..31
 */
template <int ROT_DIM>
__device__ __forceinline__ void wave32_fwht_inplace(float (&v)[4], int lane_id) {
    static_assert(ROT_DIM == 64 || ROT_DIM == 128, "ROT_DIM must be 64 or 128");
    const float a0 = v[0] + v[1];
    const float a1 = v[0] - v[1];
    const float a2 = v[2] + v[3];
    const float a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;

    constexpr int MAX_LANE_STRIDE = (ROT_DIM == 128) ? 16 : 8;
#pragma unroll
    for (int s = 1; s <= MAX_LANE_STRIDE; s <<= 1) {
        const float sign = (lane_id & s) ? -1.0f : 1.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float partner = __shfl_xor(v[k], s, WARP_SIZE);
            v[k] = fmaf(v[k], sign, partner);
        }
    }

    constexpr float NORM = (ROT_DIM == 128) ? 0.08838834764831844055f : 0.125f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        v[k] *= NORM;
    }
}

__device__ __forceinline__ void quantize_warp_fp8(
    float val,
    int32_t ib,
    int lane_id,
    BlockQ8* __restrict__ fp8_out,
    bool rotate_fwht32 = false)
{
#if defined(__HIP_DEVICE_COMPILE__)
    if (rotate_fwht32) {
        val = wave32_fwht32_inplace(val, lane_id);
    }
    const float amax = warp_reduce_max(fabsf(val));
    const float d = amax / 448.0f;
    const float inv_d = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
    const uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(val * inv_d, 0.0f, 0u, false);
    reinterpret_cast<uint8_t*>(fp8_out[ib].qs)[lane_id] = static_cast<uint8_t>(pk & 0xFFu);
    if (lane_id == 0) {
        fp8_out[ib].d = d;
    }
#endif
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
    BlockQ8* __restrict__ q8_out,
    bool rotate_fwht32 = false)
{
    if (rotate_fwht32) {
        val = wave32_fwht32_inplace(val, lane_id);
    }
    const float amax = warp_reduce_max(fabsf(val));
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    q8_out[ib].qs[lane_id] = static_cast<int8_t>(rintf(val * inv_d));
    if (lane_id == 0) {
        q8_out[ib].d = d;
    }
}

template <int B, int CHUNK_BLOCKS>
__device__ __forceinline__ void dot_rocmfp4_q8_warp_batch(
    const uint8_t* __restrict__ row_ptr,
    const BlockQ8* __restrict__ x_blocks,
    int32_t x_stride_blocks,
    uint4* s_w_warp,
    int32_t n_blocks,
    int lane_id,
    float (&accs)[B])
{
    constexpr int CHUNK_BYTES = CHUNK_BLOCKS * sizeof(BlockRoCmFP4Fast);
    constexpr int CHUNK_U4 = CHUNK_BYTES / 16;

#pragma unroll
    for (int b = 0; b < B; ++b) {
        accs[b] = 0.0f;
    }

    const int n_full = (n_blocks / CHUNK_BLOCKS) * CHUNK_BLOCKS;
    const uint8_t* row_saddr = hoist_saddr_ptr(row_ptr);

    // Software-pipelined uint4 chunk prefetch (only +4..8 VGPRs) to overlap next chunk's VMEM load with decode+dp4a
    uint4 w_cur = {0u, 0u, 0u, 0u};
    uint4 w_cur_hi = {0u, 0u, 0u, 0u};
    if (n_full > 0) {
        const uint4* w_u4_0 = reinterpret_cast<const uint4*>(row_saddr);
        if constexpr (CHUNK_U4 <= WARP_SIZE) {
            if (lane_id < CHUNK_U4) w_cur = w_u4_0[lane_id];
        } else {
            w_cur = w_u4_0[lane_id];
            if (lane_id < (CHUNK_U4 - WARP_SIZE)) w_cur_hi = w_u4_0[WARP_SIZE + lane_id];
        }
    }

    for (int ib_base = 0; ib_base < n_full; ib_base += CHUNK_BLOCKS) {
        // Issue next chunk's uint4 loads BEFORE storing/decoding current chunk!
        uint4 w_nxt = {0u, 0u, 0u, 0u};
        uint4 w_nxt_hi = {0u, 0u, 0u, 0u};
        if (ib_base + CHUNK_BLOCKS < n_full) {
            const uint32_t next_byte_off =
                static_cast<uint32_t>(ib_base + CHUNK_BLOCKS) * static_cast<uint32_t>(sizeof(BlockRoCmFP4Fast));
            const uint4* w_u4_n = reinterpret_cast<const uint4*>(row_saddr + static_cast<size_t>(next_byte_off));
            if constexpr (CHUNK_U4 <= WARP_SIZE) {
                if (lane_id < CHUNK_U4) w_nxt = w_u4_n[lane_id];
            } else {
                w_nxt = w_u4_n[lane_id];
                if (lane_id < (CHUNK_U4 - WARP_SIZE)) w_nxt_hi = w_u4_n[WARP_SIZE + lane_id];
            }
        }

        if constexpr (CHUNK_U4 <= WARP_SIZE) {
            if (lane_id < CHUNK_U4) {
                s_w_warp[lane_id] = w_cur;
            }
        } else {
            s_w_warp[lane_id] = w_cur;
            if (lane_id < (CHUNK_U4 - WARP_SIZE)) {
                s_w_warp[WARP_SIZE + lane_id] = w_cur_hi;
            }
        }
        __asm__ __volatile__("" ::: "memory");

        if (lane_id < CHUNK_BLOCKS) {
            const uint8_t* blk_ptr =
                reinterpret_cast<const uint8_t*>(s_w_warp) +
                static_cast<size_t>(lane_id) * sizeof(BlockRoCmFP4Fast);

            uint32_t q0, q1, q2, q3;
            std::memcpy(&q0, blk_ptr + 0,  4);
            std::memcpy(&q1, blk_ptr + 4,  4);
            std::memcpy(&q2, blk_ptr + 8,  4);
            std::memcpy(&q3, blk_ptr + 12, 4);
            const float dw = ue4m3_half_finite_to_f32(blk_ptr[16]);

            const int2 v0 = decode_rocmfp4_8_nibbles(q0);
            const int2 v1 = decode_rocmfp4_8_nibbles(q1);
            const int2 v2 = decode_rocmfp4_8_nibbles(q2);
            const int2 v3 = decode_rocmfp4_8_nibbles(q3);

#pragma unroll
            for (int b = 0; b < B; ++b) {
                const BlockQ8& xb = x_blocks[static_cast<size_t>(b) * x_stride_blocks + ib_base + lane_id];
                const auto* x_v4 = reinterpret_cast<const u32x4_align4*>(xb.qs);
                const u32x4_align4 x_lo = x_v4[0];
                const u32x4_align4 x_hi = x_v4[1];

                int sumi = 0;
                sumi = dp4a_i8(v0.x, static_cast<int>(x_lo.x), sumi);
                sumi = dp4a_i8(v1.x, static_cast<int>(x_lo.y), sumi);
                sumi = dp4a_i8(v2.x, static_cast<int>(x_lo.z), sumi);
                sumi = dp4a_i8(v3.x, static_cast<int>(x_lo.w), sumi);
                sumi = dp4a_i8(v0.y, static_cast<int>(x_hi.x), sumi);
                sumi = dp4a_i8(v1.y, static_cast<int>(x_hi.y), sumi);
                sumi = dp4a_i8(v2.y, static_cast<int>(x_hi.z), sumi);
                sumi = dp4a_i8(v3.y, static_cast<int>(x_hi.w), sumi);

                accs[b] = fmaf(dw * xb.d, static_cast<float>(sumi), accs[b]);
            }
        }
        w_cur = w_nxt;
        w_cur_hi = w_nxt_hi;
    }

    // Optional tail for n_blocks % CHUNK_BLOCKS != 0 (e.g. K=6656 -> 6*32 + 16, K=19968 -> 19*32 + 16)
    // Branchless clamped load so LLVM emits batched SADDR loads instead of per-load waits.
    const int rem = n_blocks - n_full;
    if (rem > 0) {
        const uint32_t tail_byte_off =
            static_cast<uint32_t>(n_full) * static_cast<uint32_t>(sizeof(BlockRoCmFP4Fast));
        const uint8_t* tail_ptr = row_saddr + static_cast<size_t>(tail_byte_off);
        const int clamped_lane = (lane_id < rem) ? lane_id : (rem - 1);
        const uint32_t blk_off =
            static_cast<uint32_t>(clamped_lane) * static_cast<uint32_t>(sizeof(BlockRoCmFP4Fast));
        const uint8_t* blk_ptr = tail_ptr + static_cast<size_t>(blk_off);

        uint32_t q0, q1, q2, q3;
        std::memcpy(&q0, blk_ptr + 0,  4);
        std::memcpy(&q1, blk_ptr + 4,  4);
        std::memcpy(&q2, blk_ptr + 8,  4);
        std::memcpy(&q3, blk_ptr + 12, 4);
        const float dw = (lane_id < rem) ? ue4m3_half_finite_to_f32(blk_ptr[16]) : 0.0f;

        const int2 v0 = decode_rocmfp4_8_nibbles(q0);
        const int2 v1 = decode_rocmfp4_8_nibbles(q1);
        const int2 v2 = decode_rocmfp4_8_nibbles(q2);
        const int2 v3 = decode_rocmfp4_8_nibbles(q3);

#pragma unroll
        for (int b = 0; b < B; ++b) {
            const int ib_x = n_full + clamped_lane;
            const BlockQ8& xb = x_blocks[static_cast<size_t>(b) * x_stride_blocks + ib_x];
            const int* x_i32 = reinterpret_cast<const int*>(xb.qs);

            int sumi = 0;
            sumi = dp4a_i8(v0.x, x_i32[0], sumi);
            sumi = dp4a_i8(v1.x, x_i32[1], sumi);
            sumi = dp4a_i8(v2.x, x_i32[2], sumi);
            sumi = dp4a_i8(v3.x, x_i32[3], sumi);
            sumi = dp4a_i8(v0.y, x_i32[4], sumi);
            sumi = dp4a_i8(v1.y, x_i32[5], sumi);
            sumi = dp4a_i8(v2.y, x_i32[6], sumi);
            sumi = dp4a_i8(v3.y, x_i32[7], sumi);

            accs[b] = fmaf(dw * xb.d, static_cast<float>(sumi), accs[b]);
        }
    }

#pragma unroll
    for (int b = 0; b < B; ++b) {
        accs[b] = warp_reduce_sum(accs[b]);
    }
}

template <int CHUNK_BLOCKS>
__device__ __forceinline__ float dot_rocmfp4_q8_warp(
    const uint8_t* __restrict__ row_ptr,
    const BlockQ8* __restrict__ x_blocks,
    uint4* s_w_warp,
    int32_t n_blocks,
    int lane_id)
{
    float accs[1];
    dot_rocmfp4_q8_warp_batch<1, CHUNK_BLOCKS>(row_ptr, x_blocks, n_blocks, s_w_warp, n_blocks, lane_id, accs);
    return accs[0];
}

/**
 * @brief Sub-warp 2-row parallel dot product for K=512 (16 blocks = 272 bytes/row).
 * Lanes 0..15 compute row m0; lanes 16..31 compute row m0 + 1 (100% Wave32 utilization).
 * Caller passes s_w_warp of size 34 uint4s (544 bytes).
 * On return, sub_lane == 0 holds the reduced dot product for row m0 + sub_warp in accs[0..B-1].
 */
template <int B>
__device__ __forceinline__ void dot_rocmfp4_q8_k512_2rows(
    const uint8_t* __restrict__ row0_ptr,
    bool has_row1,
    const BlockQ8* __restrict__ x_blocks,
    uint4* s_w_warp,
    int lane_id,
    float (&accs)[B])
{
    constexpr int N_BLOCKS = 16;
    constexpr size_t ROW_BYTES = N_BLOCKS * sizeof(BlockRoCmFP4Fast); // 272
    constexpr int SINGLE_U4 = (ROW_BYTES + 15) / 16;                  // 17
    constexpr int PAIR_U4   = (2 * ROW_BYTES) / 16;                   // 34

    const uint4* w_u4 = reinterpret_cast<const uint4*>(row0_ptr);
    if (has_row1) {
        s_w_warp[lane_id] = w_u4[lane_id];
        if (lane_id < (PAIR_U4 - WARP_SIZE)) {
            s_w_warp[WARP_SIZE + lane_id] = w_u4[WARP_SIZE + lane_id];
        }
    } else {
        if (lane_id < SINGLE_U4) {
            s_w_warp[lane_id] = w_u4[lane_id];
        }
    }
    __asm__ __volatile__("" ::: "memory");

    const int sub_warp = lane_id >> 4; // 0 or 1
    const int sub_lane = lane_id & 15; // 0..15

    const uint8_t* blk_ptr =
        reinterpret_cast<const uint8_t*>(s_w_warp) +
        static_cast<size_t>(sub_warp) * ROW_BYTES +
        static_cast<size_t>(sub_lane) * sizeof(BlockRoCmFP4Fast);

    uint32_t q0, q1, q2, q3;
    std::memcpy(&q0, blk_ptr + 0,  4);
    std::memcpy(&q1, blk_ptr + 4,  4);
    std::memcpy(&q2, blk_ptr + 8,  4);
    std::memcpy(&q3, blk_ptr + 12, 4);
    const float dw = ue4m3_half_finite_to_f32(blk_ptr[16]);

    const int2 v0 = decode_rocmfp4_8_nibbles(q0);
    const int2 v1 = decode_rocmfp4_8_nibbles(q1);
    const int2 v2 = decode_rocmfp4_8_nibbles(q2);
    const int2 v3 = decode_rocmfp4_8_nibbles(q3);

#pragma unroll
    for (int b = 0; b < B; ++b) {
        const BlockQ8& xb = x_blocks[static_cast<size_t>(b) * N_BLOCKS + sub_lane];
        const int* x_i32 = reinterpret_cast<const int*>(xb.qs);

        int sumi = 0;
        sumi = dp4a_i8(v0.x, x_i32[0], sumi);
        sumi = dp4a_i8(v1.x, x_i32[1], sumi);
        sumi = dp4a_i8(v2.x, x_i32[2], sumi);
        sumi = dp4a_i8(v3.x, x_i32[3], sumi);
        sumi = dp4a_i8(v0.y, x_i32[4], sumi);
        sumi = dp4a_i8(v1.y, x_i32[5], sumi);
        sumi = dp4a_i8(v2.y, x_i32[6], sumi);
        sumi = dp4a_i8(v3.y, x_i32[7], sumi);

        float val = dw * xb.d * static_cast<float>(sumi);
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            val += __shfl_xor(val, off, 16);
        }
        accs[b] = val;
    }
}

} // namespace detail
} // namespace kernels
} // namespace arkuna
