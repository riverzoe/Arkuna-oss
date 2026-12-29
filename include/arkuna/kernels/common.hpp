#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#define ARKUNA_HIP_CHECK(call)                                                      \
    do {                                                                            \
        hipError_t err__ = (call);                                                  \
        if (err__ != hipSuccess) {                                                  \
            std::fprintf(stderr, "HIP error %d (%s) at %s:%d\n",                    \
                         static_cast<int>(err__), hipGetErrorString(err__),         \
                         __FILE__, __LINE__);                                       \
            std::abort();                                                           \
        }                                                                           \
    } while (0)

namespace arkuna {
namespace kernels {

constexpr int QK_ROCMFP4 = 32;
constexpr int QK_Q6K = 256;

#pragma pack(push, 1)
/**
 * @brief ROCm FP4 Fast block layout (32 weights, 17 bytes per block)
 * Matches ROCmFPX block_rocmfp4_fast:
 *   - qs[j] low nibble  -> element j (0..15)
 *   - qs[j] high nibble -> element j + 16 (16..31)
 *   - e: UE4M3 half-finite scale
 */
struct BlockRoCmFP4Fast {
    uint8_t qs[16];
    uint8_t e;
};

/**
 * @brief GGML Q6_K block layout (256 weights, 210 bytes per block)
 */
struct BlockQ6K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
    uint16_t d;
};
#pragma pack(pop)

static_assert(sizeof(BlockRoCmFP4Fast) == 17, "BlockRoCmFP4Fast must be 17 bytes");
static_assert(sizeof(BlockQ6K) == 210, "BlockQ6K must be 210 bytes");

/**
 * @brief Activation Q8 quantization block (32 weights + F32 scale = 36 bytes, 4-byte aligned)
 */
struct alignas(4) BlockQ8 {
    int8_t qs[32];
    float  d;
};
static_assert(sizeof(BlockQ8) == 36, "BlockQ8 must be 36 bytes");

#pragma pack(push, 1)
/**
 * @brief GGML Q8_0 weight block layout (fp16 scale + 32 int8 weights = 34 bytes)
 */
struct BlockQ8_0 {
    uint16_t d;
    int8_t   qs[32];
};
#pragma pack(pop)
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");

/**
 * @brief Quantize F32 activation vector x[K] -> BlockQ8[K / 32]
 */
void launch_quantize_q8(
    const float* d_x,
    BlockQ8* d_q8,
    int32_t K,
    hipStream_t stream = nullptr,
    bool rotate_fwht32 = false);

/**
 * @brief Quantize F32 activation vector x[K] -> FP8 E4M3FN packed in BlockQ8[K / 32]
 */
void launch_quantize_fp8(
    const float* d_x,
    BlockQ8* d_fp8,
    int32_t K,
    hipStream_t stream = nullptr,
    bool rotate_fwht32 = false);

/**
 * @brief Convert existing BlockQ8 (INT8 + F32 scale) -> FP8 E4M3FN packed in BlockQ8[n_blocks]
 */
void launch_repack_q8_to_fp8(
    const BlockQ8* d_src_q8,
    BlockQ8* d_dst_fp8,
    int32_t n_blocks,
    hipStream_t stream = nullptr);

/**
 * @brief Fast DP4A GEMV using Q8 activations and coalesced uint4 weight staging:
 * y[M] = W[M, K] * x_q8[K/32]
 */
void launch_gemv_rocmfp4_fast_q8(
    const void* d_weight,
    const BlockQ8* d_x_q8,
    float* d_y,
    int32_t M,
    int32_t K,
    bool add_to_dst = false,
    hipStream_t stream = nullptr);

/**
 * @brief Embedding lookup for Q6_K table: dst[0..dim-1] = dequant(table[token_id])
 */
void launch_embed_q6k(
    const void* d_table,
    int32_t token_id,
    int32_t dim,
    float* d_out,
    hipStream_t stream = nullptr);

/**
 * @brief Device-pointer embedding lookup (HIP Graph compatible)
 */
void launch_embed_q6k_dev(
    const void* d_table,
    const int32_t* d_token_id,
    int32_t dim,
    float* d_out,
    hipStream_t stream = nullptr);

/**
 * @brief Set [token_id, pos] in device memory cleanly via stream command packet (race-free)
 */
void launch_set_token_pos(
    int32_t* d_token_pos_pair,
    int32_t token_id,
    int32_t pos,
    hipStream_t stream = nullptr);

/**
 * @brief Fused RMSNorm + Q8 quantization for dim (multiple of 32).
 * Produces both F32 d_norm_out and BlockQ8 d_q8_out.
 */
void launch_rmsnorm_and_q8(
    const float* d_x,
    const float* d_weight,
    float* d_norm_out,
    BlockQ8* d_q8_out,
    int32_t dim,
    float eps,
    hipStream_t stream = nullptr);

/**
 * @brief Fused Residual Add + RMSNorm + Q8 quantization:
 *   residual_io += add_in
 *   norm_out = rmsnorm(residual_io) * weight
 *   q8_out = quantize_q8(norm_out)
 */
void launch_residual_add_rmsnorm_and_q8(
    float* d_residual_io,
    const float* d_add_in,
    const float* d_weight,
    float* d_norm_out,
    BlockQ8* d_q8_out,
    int32_t dim,
    float eps,
    hipStream_t stream = nullptr);

/**
 * @brief Fused SwiGLU + Q8 quantization: q8_out = quantize_q8(silu(gate) * up)
 */
void launch_swiglu_and_q8(
    const float* d_gate,
    const float* d_up,
    BlockQ8* d_q8_out,
    int32_t n,
    hipStream_t stream = nullptr,
    bool rotate_fwht32 = false);

/**
 * @brief Fused 2-matrix Q8 DP4A GEMV sharing the same input d_x_q8
 */
void launch_gemv_rocmfp4_fast_q8_pair(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const BlockQ8* d_x_q8,
    int32_t K,
    hipStream_t stream = nullptr);

/**
 * @brief Fused 3-matrix Q8 DP4A GEMV sharing the same input d_x_q8
 */
void launch_gemv_rocmfp4_fast_q8_triple(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const void* d_w2, float* d_y2, int32_t M2,
    const BlockQ8* d_x_q8,
    int32_t K,
    hipStream_t stream = nullptr);

/**
 * @brief Fused 4-matrix Q8 DP4A GEMV sharing the same input d_x_q8
 */
void launch_gemv_rocmfp4_fast_q8_quad(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const void* d_w2, float* d_y2, int32_t M2,
    const void* d_w3, float* d_y3, int32_t M3,
    const BlockQ8* d_x_q8,
    int32_t K,
    hipStream_t stream = nullptr);

/**
 * @brief Row-wise RMSNorm:
 * For each row r in [0, n_rows):
 *   out[r, i] = x[r, i] * rsqrt(mean(x[r, :]^2) + eps) * weight[i]
 * If add_residual != nullptr, first adds residual[r, i] to x[r, i] in-place (residual_out = x + residual).
 */
void launch_rmsnorm(
    const float* d_x,
    const float* d_weight,
    float* d_out,
    int32_t n_rows,
    int32_t dim,
    float eps,
    hipStream_t stream = nullptr);

/**
 * @brief Element-wise residual add + RMSNorm:
 *   residual_io[i] += add_in[i]
 *   norm_out[i] = rmsnorm(residual_io)[i] * weight[i]
 */
void launch_residual_add_rmsnorm(
    float* d_residual_io,
    const float* d_add_in,
    const float* d_weight,
    float* d_norm_out,
    int32_t dim,
    float eps,
    hipStream_t stream = nullptr);

/**
 * @brief Element-wise vector add: dst[i] = a[i] + b[i] (dst can alias a or b)
 */
void launch_add_f32(
    const float* d_a,
    const float* d_b,
    float* d_dst,
    int32_t n,
    hipStream_t stream = nullptr);

/**
 * @brief Element-wise SiLU: dst[i] = x[i] / (1 + expf(-x[i]))
 */
void launch_silu_f32(
    const float* d_x,
    float* d_dst,
    int32_t n,
    hipStream_t stream = nullptr);

/**
 * @brief Element-wise SwiGLU: dst[i] = silu(gate[i]) * up[i]
 */
void launch_swiglu_f32(
    const float* d_gate,
    const float* d_up,
    float* d_dst,
    int32_t n,
    hipStream_t stream = nullptr);

/**
 * @brief Element-wise Sigmoid gating: dst[i] = x[i] * sigmoid(gate[i])
 */
void launch_sigmoid_mul_f32(
    const float* d_x,
    const float* d_gate,
    float* d_dst,
    int32_t n,
    hipStream_t stream = nullptr);

/**
 * @brief Row-wise Softmax over n_rows x dim
 */
void launch_softmax_f32(
    const float* d_x,
    float* d_dst,
    int32_t n_rows,
    int32_t dim,
    hipStream_t stream = nullptr);

/**
 * @brief Text-mode Partial Interleaved MRoPE (NeoX split-half pairing over [0..n_rot-1])
 * Operates in-place or out-of-place on [n_heads, head_dim]
 * For k in [0, n_rot/2): rotates (x[k], x[k + n_rot/2]) by angle = pos * rope_theta^(-2*k/n_rot)
 * Elements [n_rot, head_dim) are copied unmodified.
 */
void launch_imrope_text_f32(
    const float* d_x,
    float* d_dst,
    int32_t n_heads,
    int32_t head_dim,
    int32_t n_rot,
    int32_t pos,
    float rope_theta,
    hipStream_t stream = nullptr);

/**
 * @brief Matrix-Vector multiplication y[M] = W[M, K] * x[K]
 * where W is row-major Q4_0_ROCMFP4_FAST (M rows, K must be a multiple of 32).
 * If add_to_dst is true, accumulates y[m] += W[m, :] * x[:].
 */
void launch_gemv_rocmfp4_fast(
    const void* d_weight,
    const float* d_x,
    float* d_y,
    int32_t M,
    int32_t K,
    bool add_to_dst = false,
    hipStream_t stream = nullptr);

/**
 * @brief Row-major F32 matrix-vector multiplication y[M] = W[M, K] * x[K]
 * Used for small FP32 weights like router ffn_gate_inp [256, 2048].
 */
void launch_gemv_f32(
    const float* d_weight,
    const float* d_x,
    float* d_y,
    int32_t M,
    int32_t K,
    hipStream_t stream = nullptr);

/**
 * @brief Dequantize a Q4_0_ROCMFP4_FAST buffer of n elements (multiple of 32) to F32 (debug/unit check).
 */
void launch_dequant_rocmfp4_fast(
    const void* d_src,
    float* d_dst,
    int64_t n_elements,
    hipStream_t stream = nullptr);

/**
 * @brief Row-major Q8_0 DP4A GEMV: y[M] = W[M, K] * x_q8[K / 32]
 */
void launch_gemv_q8_0_q8(
    const void* d_weight_q8_0,
    const BlockQ8* d_x_q8,
    float* d_y,
    int32_t M,
    int32_t K,
    hipStream_t stream = nullptr);

/**
 * @brief Row-major BF16 GEMV: y[M] = W[M, K] * x[K]
 */
void launch_gemv_bf16(
    const uint16_t* d_weight_bf16,
    const float* d_x,
    float* d_y,
    int32_t M,
    int32_t K,
    hipStream_t stream = nullptr);

/**
 * @brief Fused [RMSNorm(tok_embd, enorm_w), RMSNorm(h_prev, hnorm_w)] -> BlockQ8[2 * dim / 32]
 */
void launch_concat_enorm_hnorm_and_q8(
    const float* d_tok_embd,
    const float* d_h_prev,
    const float* d_enorm_w,
    const float* d_hnorm_w,
    BlockQ8* d_concat_q8_out,
    int32_t dim,
    float eps,
    hipStream_t stream = nullptr);

/**
 * @brief Set up to 4 token IDs and starting position pos0 in device memory cleanly via stream packet
 */
void launch_set_batch_tokens_pos(
    int32_t* d_tokens,
    int32_t* d_pos0,
    const int32_t* h_tokens,
    int32_t B,
    int32_t pos0,
    hipStream_t stream = nullptr);

void launch_embed_q6k_batch_dev(
    const void* d_table,
    const int32_t* d_token_ids,
    int32_t dim,
    float* d_out,
    int32_t B,
    hipStream_t stream = nullptr);

void launch_rmsnorm_and_q8_batch(
    const float* d_x,
    const float* d_weight,
    float* d_norm_out,
    BlockQ8* d_q8_out,
    int32_t dim,
    float eps,
    int32_t B,
    hipStream_t stream = nullptr);

void launch_rmsnorm_and_fp8_batch(
    const float* d_x,
    const float* d_weight,
    float* d_norm_out,
    BlockQ8* d_fp8_out,
    int32_t dim,
    float eps,
    int32_t B,
    hipStream_t stream = nullptr);

void launch_residual_add_rmsnorm_and_q8_batch(
    float* d_residual_io,
    const float* d_add_in,
    const float* d_weight,
    float* d_norm_out,
    BlockQ8* d_q8_out,
    int32_t dim,
    float eps,
    int32_t B,
    hipStream_t stream = nullptr);

void launch_gemv_f32_batch(
    const float* d_weight,
    const float* d_x,
    float* d_y,
    int32_t M,
    int32_t K,
    int32_t B,
    hipStream_t stream = nullptr);

void launch_gemv_rocmfp4_fast_q8_batch(
    const void* d_weight,
    const BlockQ8* d_x_q8,
    float* d_y,
    int32_t M,
    int32_t K,
    int32_t B,
    hipStream_t stream = nullptr);

void launch_gemv_rocmfp4_fast_q8_pair_batch(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const BlockQ8* d_x_q8,
    int32_t K,
    int32_t B,
    hipStream_t stream = nullptr);

void launch_gemv_rocmfp4_fast_q8_triple_batch(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const void* d_w2, float* d_y2, int32_t M2,
    const BlockQ8* d_x_q8,
    int32_t K,
    int32_t B,
    hipStream_t stream = nullptr);

void launch_gemv_rocmfp4_fast_q8_quad_batch(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const void* d_w2, float* d_y2, int32_t M2,
    const void* d_w3, float* d_y3, int32_t M3,
    const BlockQ8* d_x_q8,
    int32_t K,
    int32_t B,
    hipStream_t stream = nullptr);

/**
 * @brief Phase 3 (③): On-GPU Interleaved 544B WPERM preshuffle for ROCmFP4 (17 B / 32 weights, 0 B overhead).
 * Requires M % 16 == 0 and K % 64 == 0.
 * Layout per (m_tile16, kp) 544-byte block at (m_tile16 * (K/64) + kp) * 544:
 *   +0..511:   uint4   qs[32]  (lane = (half<<4)|sub)
 *   +512..543: uint8_t sc[32]  ([0..15]=ib0.e, [16..31]=ib1.e)
 */
void launch_rocmfp4_preshuffle_wperm(
    const void* d_src_v1,
    void* d_dst_wperm,
    int32_t M,
    int32_t K,
    hipStream_t stream = nullptr);

/**
 * @brief WPERM ROCmFP4 x BlockQ8 batched GEMV/WMMA:
 *   B=1..4:  Zero-LDS DECODE_NT DP4A (1 wave per 16 rows, single shfl_xor(16))
 *   B=5..16: Zero-LDS / zero-barrier / zero-shuffle TM=1 INT8 WMMA (1 wave per 16x16 tile)
 */
void launch_gemv_rocmfp4_wperm_q8_batch(
    const void* d_wperm,
    const BlockQ8* d_x_q8,
    float* d_y,
    int32_t M,
    int32_t K,
    int32_t B,
    hipStream_t stream = nullptr);

void launch_gemv_rocmfp4_wperm_q8_pair_batch(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const BlockQ8* d_x_q8,
    int32_t K,
    int32_t B,
    hipStream_t stream = nullptr);

void launch_gemv_rocmfp4_wperm_q8_triple_batch(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const void* d_w2, float* d_y2, int32_t M2,
    const BlockQ8* d_x_q8,
    int32_t K,
    int32_t B,
    hipStream_t stream = nullptr);

void launch_gemv_rocmfp4_wperm_q8_quad_batch(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const void* d_w2, float* d_y2, int32_t M2,
    const void* d_w3, float* d_y3, int32_t M3,
    const BlockQ8* d_x_q8,
    int32_t K,
    int32_t B,
    hipStream_t stream = nullptr);

/**
 * @brief Fused WPERM ROCmFP4 Gate+Up GEMV/WMMA + SwiGLU + BlockQ8 quantization (M%32==0, K%64==0, B in 1..16).
 * dks_override: 0 = auto, 2 or 4 = force intra-WG K-split factor for benchmarking.
 */
void launch_gemv_rocmfp4_wperm_q8_swiglu_q8_batch(
    const void* d_w_gate,
    const void* d_w_up,
    const BlockQ8* d_x_q8,
    BlockQ8* d_y_q8,
    int32_t M,
    int32_t K,
    int32_t B,
    hipStream_t stream = nullptr,
    int32_t dks_override = 0);

/**
 * @brief Device-side MTP draft chaining: writes d_argmax_tok[0] into d_verify_tok_slot[0],
 * and optionally updates d_mtp_tok_pos[0] = d_argmax_tok[0], d_mtp_tok_pos[1] += 1.
 */
void launch_mtp_chain_next(
    const int32_t* d_argmax_tok,
    int32_t* d_verify_tok_slot,
    int32_t* d_mtp_tok_pos,
    bool advance_mtp,
    hipStream_t stream = nullptr);

} // namespace kernels
} // namespace arkuna
