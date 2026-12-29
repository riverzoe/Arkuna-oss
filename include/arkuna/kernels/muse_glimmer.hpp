#pragma once

#include <cstdint>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "arkuna/kernels/common.hpp"
#include "arkuna/runtime/sampling.hpp"

namespace arkuna {
namespace kernels {

/**
 * @brief Fused BF16 embedding lookup + weightless RMSNorm (MuseGlimmerTextNormedEmbedding):
 *   out[b, i] = rmsnorm_weightless(bf16_to_f32(table[token_ids[b], i]), eps)
 * HIP Graph compatible (reads token IDs from device memory).
 */
void launch_muse_embed_bf16_norm_batch_dev(
    const uint16_t* d_table_bf16,
    const int32_t* d_token_ids,
    float* d_out,
    int32_t dim,
    float eps,
    int32_t B,
    hipStream_t stream = nullptr);

/**
 * @brief Raw BF16 embedding lookup WITHOUT weightless RMSNorm (required by DFlash-2 noise_embeds).
 */
void launch_muse_embed_bf16_raw_dev(
    const uint16_t* d_table_bf16,
    const int32_t* d_token_id,
    float* d_out,
    int32_t dim,
    hipStream_t stream = nullptr);

/**
 * @brief Fused Centered RMSNorm (1 + w) + BlockQ8 quantization:
 *   norm[b, i] = x[b, i] * rsqrt(mean(x[b]^2) + eps) * (1.0f + w[i])
 *   q8_out[b, :] = quantize_q8(norm[b, :])
 */
void launch_muse_centered_rmsnorm_q8_batch(
    const float* d_x,
    const float* d_weight,
    BlockQ8* d_q8_out,
    int32_t dim,
    float eps,
    int32_t B,
    hipStream_t stream = nullptr,
    bool use_fp8 = false,
    bool rotate_fwht128 = false);

/**
 * @brief Device-side speculative verify setup: copies [cur_tok, draft_toks[0..D-1]] and pos0
 * into engine device buffers without any host roundtrip.
 */
void launch_muse_prepare_spec_verify_dev(
    int32_t* d_tokens,
    int32_t* d_pos0,
    const int32_t* d_draft_params,
    const int32_t* d_draft_toks,
    int32_t D,
    hipStream_t stream = nullptr);

/**
 * @brief Fused BF16 embedding lookup + weightless RMSNorm + Layer-0 Centered RMSNorm + Q8/FP8:
 *   x[b, :]      = rmsnorm_weightless(bf16_to_f32(table[token_ids[b], :]), eps)
 *   q8_out[b, :] = quantize(centered_rmsnorm(x[b, :], pre_weight, eps))
 */
void launch_muse_embed_bf16_norm_centered_rmsnorm_q8_batch_dev(
    const uint16_t* d_table_bf16,
    const int32_t* d_token_ids,
    const float* d_pre_weight,
    float* d_x_out,
    BlockQ8* d_q8_out,
    int32_t dim,
    float eps,
    int32_t B,
    hipStream_t stream = nullptr,
    bool use_fp8 = false);

/**
 * @brief Fused Standard RMSNorm (no +1 offset) + BlockQ8 quantization.
 */
void launch_muse_rmsnorm_q8_batch(
    const float* d_x,
    const float* d_weight,
    BlockQ8* d_q8_out,
    int32_t dim,
    float eps,
    int32_t B,
    hipStream_t stream = nullptr);

/**
 * @brief Fused Post-Centered-RMSNorm + Residual Add (with optional aux hidden tap copy):
 *   residual_io[b, i] += (in[b, i] * rsqrt(mean(in[b]^2) + post_eps) * (1.0f + post_w[i]))
 */
void launch_muse_post_norm_residual_add_batch(
    float* d_residual_io,
    const float* d_in,
    const float* d_post_weight,
    int32_t dim,
    float post_eps,
    int32_t B,
    hipStream_t stream = nullptr,
    float* d_tap_out = nullptr);

/**
 * @brief Fused Post-Centered-RMSNorm + Residual Add + Next Pre-Centered-RMSNorm + Q8 (with optional aux hidden tap copy):
 *   1. residual_io[b] += centered_rmsnorm(in[b], post_w, post_eps)
 *   2. if (d_tap_out) d_tap_out[b] = residual_io[b]
 *   3. q8_out[b] = quantize_q8(centered_rmsnorm(residual_io[b], pre_w, pre_eps))
 */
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
    hipStream_t stream = nullptr,
    bool use_fp8 = false,
    float* d_tap_out = nullptr,
    bool rotate_fwht128 = false);

/**
 * @brief Fused Weightless QK-Norm (Q scaled by qk_scale_factor) + optional NeoX RoPE + FP16 KV Cache Store.
 *   d_q_io:    [B, n_q_heads, head_dim] (modified in-place)
 *   d_k_in:    [B, n_kv_heads, head_dim]
 *   d_v_in:    [B, n_kv_heads, head_dim]
 *   d_k_cache: [cache_capacity, n_kv_heads, head_dim] (__half)
 *   d_v_cache: [cache_capacity, n_kv_heads, head_dim] (__half)
 *   d_pos0:    device pointer to starting token position pos0 (token b has pos = pos0 + b)
 *   If is_swa: writes to slot (pos % cache_capacity), else slot pos.
 *   If apply_rope: applies NeoX half-split RoPE with rope_theta; else NoPE.
 */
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
    hipStream_t stream = nullptr);

/**
 * @brief Fused Weightless QK-Norm (Q * qk_scale_factor) + optional NeoX RoPE + FP16 KV Cache Store
 *        + 8-Warp Vectorized Flash-Decoding GQA + Sigmoid Gate + BlockQ8 Quantize (head_dim=128, B<=16).
 */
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
    hipStream_t stream = nullptr);

inline constexpr int32_t MUSE_GQA_SPLITK_MAX_SPLITS = 128;

/**
 * @brief Shared-KV 16Q:1KV Split-K Flash-Decoding for Full-Attention (NoPE, head_dim=128) layers.
 *   Static grid (HIP Graph safe): num_splits = (B == 1) ? 128 : 64.
 *   Reuses caller-provided scratch d_split_o (>= B * n_q_heads * num_splits * 128 floats)
 *   and d_split_ml (>= B * n_q_heads * num_splits float2).
 *   Modifies d_q in-place (weightless QK-Norm * qk_scale_factor) and appends normalized K/V to cache.
 */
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
    hipStream_t stream = nullptr);

/**
 * @brief Fused GQA Attention (Full or SWA ring buffer, FP16 KV) + Sigmoid Output Gate + BlockQ8 Quantize:
 *   For token b at pos = pos0 + b:
 *     attn[b, h, :] = softmax((q[b, h] . K[start..pos]) * attn_scale) @ V[start..pos]
 *     gated[b, h, d] = attn[b, h, d] * sigmoid(gate[b, h, d])
 *     d_q8_out[b, :] = quantize_q8(gated[b, :])
 *   Requires head_dim == 128 (4 Q8 blocks per head).
 */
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
    hipStream_t stream = nullptr,
    bool use_fp8 = false,
    float* d_split_o = nullptr,
    float2* d_split_ml = nullptr);

/**
 * @brief Native FP8 E4M3FN Full/Global KV Cache Store + Weightless QK-Norm (+ optional NeoX RoPE).
 *   d_k_cache_fp8 / d_v_cache_fp8: [cache_capacity, n_kv_heads, head_dim] uint8_t
 *   d_kv_scale_fp8:                [cache_capacity, n_kv_heads] float2 (.x = k_scale, .y = v_scale)
 */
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
    hipStream_t stream = nullptr);

/**
 * @brief Shared-KV 16Q:1KV Split-K Flash-Decoding over Native FP8 E4M3FN Full-Attention (NoPE, head_dim=128) KV cache.
 */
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
    hipStream_t stream = nullptr);

/**
 * @brief Fused GQA Attention (WMMA Split-K / WMMA / Scalar) over Native FP8 E4M3FN Full-Attention KV cache
 *   + Sigmoid Output Gate + BlockQ8/FP8 Quantize.
 */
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
    hipStream_t stream = nullptr,
    bool use_fp8 = false,
    float* d_split_o = nullptr,
    float2* d_split_ml = nullptr);

/**
 * @brief Batched SwiGLU + BlockQ8 (or FP8 E4M3FN) quantization:
 *   q8_out[b, :] = quantize(silu(gate[b, :]) * up[b, :])
 */
void launch_muse_swiglu_q8_batch(
    const float* d_gate,
    const float* d_up,
    BlockQ8* d_q8_out,
    int32_t inter_dim,
    int32_t B,
    hipStream_t stream = nullptr,
    bool use_fp8 = false,
    bool rotate_fwht128 = false);

/**
 * @brief Fused BF16 LM-Head GEMV + output_multiplier + tanh softcapping:
 *   logits[b, m] = softcap * tanhf((W_bf16[m] . x[b]) * (output_mult / softcap))
 *   Supports B >= 1.
 */
void launch_muse_lm_head_bf16_softcap_batch(
    const uint16_t* d_weight_bf16,
    const float* d_x,
    float* d_logits,
    int32_t V,
    int32_t K,
    float output_mult,
    float softcap,
    int32_t B,
    hipStream_t stream = nullptr);

/**
 * @brief In-place output_multiplier + tanh softcapping on [B * V] logits:
 *   logits[i] = softcap * tanhf(logits[i] * (output_mult / softcap))
 */
void launch_muse_logit_softcap_inplace(
    float* d_logits,
    int64_t n_elems,
    float output_mult,
    float softcap,
    hipStream_t stream = nullptr);

// ============================================================================
// Asymmetric Dual-R9700 TP=2 P2P Kernels (Zero PCIe Atomics, 2-Slot Ping-Pong)
// ============================================================================

struct MuseTp2P2PDesc {
    void* peer_inbox[2] = {nullptr, nullptr};        // peer finegrained receive buffer [MAX_BATCH * H] floats
    uint64_t* peer_flags[2] = {nullptr, nullptr};    // peer finegrained sequence flags [MAX_BATCH]
    int32_t* peer_pos0[2] = {nullptr, nullptr};      // peer finegrained pos0 inbox (Rank 0 -> Rank 1)
    const void* my_inbox[2] = {nullptr, nullptr};    // local finegrained receive buffer
    const uint64_t* my_flags[2] = {nullptr, nullptr};// local finegrained sequence flags
    const int32_t* my_pos0[2] = {nullptr, nullptr};  // local finegrained pos0 inbox
    const uint64_t* d_seq_base = nullptr;            // local monotonic step sequence base
};

void launch_muse_tp2_bump_seq(
    uint64_t* d_seq_base,
    uint64_t delta,
    hipStream_t stream = nullptr);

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
    hipStream_t stream = nullptr,
    bool use_fp8 = false);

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
    hipStream_t stream = nullptr,
    bool use_fp8 = false);

void launch_muse_tp2_allreduce_post_norm_residual_add_batch(
    float* d_residual_io,
    const float* d_in,
    const float* d_post_weight,
    const MuseTp2P2PDesc& p2p,
    uint64_t call_offset,
    int32_t dim,
    float post_eps,
    int32_t B,
    hipStream_t stream = nullptr,
    bool use_fp8 = false,
    float* d_tap_out = nullptr,
    int32_t tap_col_offset = 0,
    int32_t tap_cols = 0);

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
    hipStream_t stream = nullptr,
    bool use_fp8 = false,
    float* d_tap_out = nullptr,
    int32_t tap_col_offset = 0,
    int32_t tap_cols = 0,
    bool rotate_fwht128 = false);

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
    hipStream_t stream = nullptr);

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
    hipStream_t stream = nullptr);

// Zero-atomic HIP-Graph-safe distributed vocab-parallel Top-K (K <= 64, B <= 16)
static constexpr int MUSE_TP2_TOPK_MAX_K = 64;
static constexpr int MUSE_TP2_TOPK_CHUNKS = 32;
static constexpr int MUSE_TP2_TOPK_MAX_B = 16;

struct MuseTp2TopKEntry {
    float val;
    int32_t idx;
};

struct MuseTp2TopKP2PDesc {
    MuseTp2TopKEntry* rank0_inbox[2] = {nullptr, nullptr}; // [2][MAX_B * MAX_K] finegrained on GPU 0
    uint64_t* rank0_flags[2] = {nullptr, nullptr};         // [2][MAX_B] finegrained on GPU 0
    const uint64_t* d_seq_base = nullptr;
};

void launch_muse_tp2_local_topk_stage1(
    const float* d_local_logits_half,
    MuseTp2TopKEntry* d_chunk_topk_out, // [B * MUSE_TP2_TOPK_CHUNKS * MUSE_TP2_TOPK_MAX_K]
    int32_t V_half,
    int32_t vocab_offset,
    int32_t B,
    int32_t K,
    float output_mult,
    float softcap,
    hipStream_t stream = nullptr);

void launch_muse_tp2_rank1_merge_send_topk(
    const MuseTp2TopKEntry* d_chunk_topk_r1,
    const MuseTp2TopKP2PDesc& p2p,
    uint64_t call_offset,
    int32_t B,
    int32_t K,
    hipStream_t stream = nullptr);

void launch_muse_tp2_rank0_merge_wait_topk(
    const MuseTp2TopKEntry* d_chunk_topk_r0,
    MuseTp2TopKEntry* d_merged_topk_out, // [B * MUSE_TP2_TOPK_MAX_K]
    const MuseTp2TopKP2PDesc& p2p,
    uint64_t call_offset,
    int32_t B,
    int32_t K,
    hipStream_t stream = nullptr);

void launch_muse_tp2_sample_from_merged_topk(
    const MuseTp2TopKEntry* d_merged_topk, // [B * MUSE_TP2_TOPK_MAX_K]
    const int32_t* d_draft_toks,           // nullptr when D == 0
    const float* d_draft_probs,            // nullable
    int32_t D,                             // 0 for single-token decode, >=1 for spec verify
    int32_t K,
    const runtime::SamplingConfig& cfg,
    uint64_t step_seed,
    int32_t* d_out_accepted,               // [D + 1]
    int32_t* d_out_matched,                // nullable when D == 0
    float* d_out_prob = nullptr,           // nullable (single-token decode only)
    hipStream_t stream = nullptr);

// ============================================================================
// Phase Q2: Single-Stream Arkuna3BitPlane (ARKUNA_3B_WPERM_G128 / G32) + FWHT128
//   - Symmetric 8-level Lloyd-Max exact INT8 & FP8 E4M3FN codebook:
//       {-13, -8, -4, -1, +1, +4, +8, +13}
//   - 16 x 128 SuperTile (2,048 weights):
//       G128 (TensorType 121): 800 B = [512B q2 | 256B q1 | 32B fp16_scales]  (3.125 bpw)
//       G32  (TensorType 122): 832 B = [512B q2 | 256B q1 | 64B ue4m3_scales] (3.250 bpw)
//   - Requires M % 16 == 0 && K % 128 == 0.
// ============================================================================

inline constexpr size_t ARKUNA_3B_TILE_BYTES_G128 = 800;
inline constexpr size_t ARKUNA_3B_TILE_BYTES_G32  = 832;

inline constexpr size_t arkuna_3bit_wperm_bytes(int32_t M, int32_t K, bool is_g32) noexcept {
    return static_cast<size_t>(M / 16) * static_cast<size_t>(K / 128) *
           (is_g32 ? ARKUNA_3B_TILE_BYTES_G32 : ARKUNA_3B_TILE_BYTES_G128);
}

/**
 * @brief GPU encoder: quantizes FP32 [M, K] (or dequantizes ROCmFP4 V1 [M, K]) with optional
 *        in-place FWHT128 rotation along K into single-stream ARKUNA_3B_WPERM_G128 or G32.
 */
void launch_quantize_f32_to_3bit_wperm(
    const float* d_src_f32,
    void* d_dst_3bit,
    int32_t M,
    int32_t K,
    bool is_g32,
    bool apply_fwht128 = false,
    hipStream_t stream = nullptr);

void launch_transcode_rocmfp4_v1_to_3bit_wperm(
    const void* d_src_fp4_v1,
    void* d_dst_3bit,
    int32_t M,
    int32_t K,
    bool is_g32,
    bool apply_fwht128 = true,
    hipStream_t stream = nullptr);

/**
 * @brief Single-matrix 3-bit WPERM x BlockQ8 GEMV / Speculative Verify (B in 1..16):
 *        Uses Cooperative Split-K DP4A for B <= 5 and 16x16x16 INT8 WMMA for B in 6..16.
 */
void launch_gemv_3bit_wperm_q8_batch(
    const void* d_w_3bit,
    const BlockQ8* d_x_q8,
    float* d_y,
    int32_t M,
    int32_t K,
    int32_t B,
    bool is_g32,
    hipStream_t stream = nullptr);

void launch_gemv_3bit_wperm_q8_pair_batch(
    const void* d_w0_3bit, float* d_y0, int32_t M0,
    const void* d_w1_3bit, float* d_y1, int32_t M1,
    const BlockQ8* d_x_q8,
    int32_t K,
    int32_t B,
    bool is_g32,
    hipStream_t stream = nullptr);

/**
 * @brief Fused 3-bit WPERM Gate + Up + SwiGLU + optional FWHT128 + BlockQ8 (B in 1..16, M % 128 == 0).
 */
void launch_gemv_3bit_wperm_q8_swiglu_q8_batch(
    const void* d_w_gate_3bit,
    const void* d_w_up_3bit,
    const BlockQ8* d_x_q8,
    BlockQ8* d_y_q8,
    int32_t M,
    int32_t K,
    int32_t B,
    bool is_g32,
    bool rotate_out_fwht128 = false,
    hipStream_t stream = nullptr);

/**
 * @brief Cooperative Tiled 3-bit WPERM x FP8 E4M3FN WMMA Prefill GEMM (B >= 32, B % 32 == 0, M % 64 == 0).
 */
void launch_gemm_3bit_wperm_fp8_batch(
    const void* d_w_3bit,
    const BlockQ8* d_x_fp8,
    float* d_y,
    int32_t M,
    int32_t K,
    int32_t B,
    bool is_g32,
    hipStream_t stream = nullptr);

void launch_gemm_3bit_wperm_fp8_pair_batch(
    const void* d_w0_3bit, float* d_y0, int32_t M0,
    const void* d_w1_3bit, float* d_y1, int32_t M1,
    const BlockQ8* d_x_fp8,
    int32_t K,
    int32_t B,
    bool is_g32,
    hipStream_t stream = nullptr);

// ============================================================================
// Shared-Prefix Mini-Thought Fork Kernels (K=2..8 parallel branches)
//   d_fork_params[0] = prefix_len (read-only shared prefix KV [0..prefix_len-1])
//   d_fork_params[1] = step       (current fork step 0..delta_cap-1; pos = prefix_len + step)
// ============================================================================

/**
 * @brief Fused SWA QK-Norm + RoPE + Branch-Delta KV Store + 8-Warp Shared-Prefix/Branch-Delta
 *   GQA Flash-Decoding + Sigmoid Gate + BlockQ8 Quantize (head_dim == 128, B == K branches).
 */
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
    hipStream_t stream = nullptr);

/**
 * @brief Shared-KV 16Q:1KV Split-K Flash-Decoding for Full-Attention (NoPE, head_dim=128)
 *   over Native FP8 E4M3FN Shared-Prefix + Branch-Delta KV Arena.
 */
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
    hipStream_t stream = nullptr);

/**
 * @brief Shared-KV 16Q:1KV Split-K Flash-Decoding for Full-Attention (NoPE, head_dim=128)
 *   over FP16 Shared-Prefix + Branch-Delta KV Arena (fallback when full_kv_fp8 == false).
 */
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
    hipStream_t stream = nullptr);

/**
 * @brief Parallel K-branch independent sampler from TP=2 merged Top-K entries on Rank 0.
 *   Each branch b in [0..B-1] samples with a distinct deterministic SplitMix64 stream.
 */
void launch_muse_tp2_sample_fork_from_merged_topk(
    const MuseTp2TopKEntry* d_merged_topk,
    int32_t B,
    int32_t K,
    const runtime::SamplingConfig& cfg,
    uint64_t step_seed,
    int32_t* d_out_toks,
    hipStream_t stream = nullptr);

/**
 * @brief Transpose [num_aux, stride_toks, H] -> [n_tok, num_aux * H] for DFlash2 fc.weight.
 */
void launch_dflash2_concat_aux_n(
    const float* d_aux,
    int32_t num_aux,
    int32_t stride_toks,
    int32_t n_tok,
    int32_t H,
    float* d_out,
    hipStream_t stream = nullptr);

} // namespace kernels
} // namespace arkuna
