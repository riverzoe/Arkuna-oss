#pragma once

#include <cstdint>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

#include "arkuna/kernels/common.hpp"

namespace arkuna {
namespace kernels {

/**
 * @brief BF16 weight matrix multiplication for small batches (B <= 32):
 *   out[b, o] = sum_k x[b, k] * W_bf16[o, k]
 * Reads each BF16 weight once and reuses across up to 8 tokens in registers.
 */
void launch_bf16_gemm_f32(
    const uint16_t* d_w_bf16,
    const float* d_x,
    float* d_out,
    int32_t N,
    int32_t K,
    int32_t B,
    hipStream_t stream = nullptr);

/**
 * @brief Lookup BF16 token embeddings for B token IDs into F32 buffer [B, H].
 */
void launch_embed_bf16_batch(
    const uint16_t* d_embed_bf16,
    const int32_t* d_token_ids,
    float* d_out,
    int32_t H,
    int32_t B,
    hipStream_t stream = nullptr);

/**
 * @brief RMSNorm with BF16 weight [H] over B rows: [B, H] -> [B, H].
 */
void launch_rmsnorm_bf16_batch(
    const float* d_x,
    const uint16_t* d_w_bf16,
    float* d_out,
    int32_t H,
    int32_t B,
    float eps,
    hipStream_t stream = nullptr);

/**
 * @brief Fused BF16-weight RMSNorm + BlockQ8 quantization (d_norm_out may be nullptr).
 * When rotate_fwht128 is true (requires H % 128 == 0), d_norm_out receives the unrotated
 * FP32 normalized activations while d_q8_out receives FWHT128-rotated BlockQ8 blocks.
 */
void launch_rmsnorm_bf16_and_q8_batch(
    const float* d_x,
    const uint16_t* d_w_bf16,
    float* d_norm_out,
    BlockQ8* d_q8_out,
    int32_t H,
    int32_t B,
    float eps,
    hipStream_t stream = nullptr,
    bool rotate_fwht128 = false,
    BlockQ8* d_q8_unrot_out = nullptr);

/**
 * @brief Per-head RMSNorm (BF16 weight [head_dim]) + Full RoPE (rotate_half) over [B, n_heads, head_dim].
 * Positions are start_pos + b for b in 0..B-1.
 */
void launch_head_rmsnorm_rope_bf16_batch(
    float* d_qk,
    const uint16_t* d_w_bf16,
    int32_t n_heads,
    int32_t head_dim,
    int32_t B,
    int32_t start_pos,
    float rope_theta,
    float eps,
    hipStream_t stream = nullptr,
    const int32_t* d_start_pos = nullptr);

/**
 * @brief Fused Q + K per-head RMSNorm (BF16 weight) + Full RoPE (rotate_half) in 1 launch.
 */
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
    hipStream_t stream = nullptr,
    const int32_t* d_start_pos = nullptr);

/**
 * @brief Append K [B, n_kv_heads, head_dim] and V [B, n_kv_heads, head_dim] (F32)
 * into FP16 KV cache [max_seq, n_kv_heads, head_dim] at start_pos .. start_pos + B - 1.
 * When kv_capacity > 0, writes to ring-buffer slot ((start_pos + b) % kv_capacity).
 */
void launch_kv_append_f32_to_f16(
    const float* d_k,
    const float* d_v,
    __half* d_k_cache,
    __half* d_v_cache,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t B,
    int32_t start_pos,
    hipStream_t stream = nullptr,
    const int32_t* d_start_pos = nullptr,
    int32_t kv_capacity = 0);

/**
 * @brief 8-Warp Flash-Decoding Bidirectional Block Attention (head_dim=128, zero loop barriers)
 *   directly emitting quantized BlockQ8 output [block_size, n_heads * 4] for o_proj.
 *   Supports FP16 SWA ring buffer when kv_capacity > 0.
 */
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
    int32_t kv_capacity = 0,
    hipStream_t stream = nullptr,
    const int32_t* d_ctx_len = nullptr);

/**
 * @brief DSpark / DFlash bidirectional block attention with sliding-window context KV cache:
 *   Q:       [block_size, n_heads, head_dim] (F32)
 *   K_cache: [max_seq, n_kv_heads, head_dim] (FP16, valid for [0, ctx_len))
 *   V_cache: [max_seq, n_kv_heads, head_dim] (FP16, valid for [0, ctx_len))
 *   K_noise: [block_size, n_kv_heads, head_dim] (F32)
 *   V_noise: [block_size, n_kv_heads, head_dim] (F32)
 *   Out:     [block_size, n_heads, head_dim] (F32)
 * Each query q_idx in [0, block_size) attends to:
 *   - cached ctx positions in [max(0, ctx_len + q_idx - sliding_window + 1), ctx_len)
 *   - all block_size noise positions [0, block_size) (non-causal / bidirectional).
 */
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
    hipStream_t stream = nullptr,
    const int32_t* d_ctx_len = nullptr);

/**
 * @brief Single step of DSpark Markov + Confidence head decoding for position j:
 *   1. prev_emb[r] = bf16_to_f32(markov_w1[prev_tok, r])
 *   2. logits[v]   = base_logits[v] + dot(markov_w2[v, :], prev_emb)   (v in 0..draft_vocab-1)
 *   3. best_v      = argmax_v logits[v]
 *   4. out_tok[0]  = d2t[best_v]
 *   5. out_conf[0] = sigmoid(dot(conf_w[0..H-1], h_j) + dot(conf_w[H..H+R-1], prev_emb) + conf_b)
 */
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
    hipStream_t stream = nullptr);

/**
 * @brief DFlash2 2-tap grouped dynamic causal convolution within a block of B tokens:
 *   x:            [B, H] (F32)
 *   delta_kernel: [B, 2 (in/out), 2 (tap 0/1), num_groups] (F32)
 *   base_kernel:  [2 (in/out), 2 (tap 0/1), H] (BF16)
 *   side:         0 = prepare (input-side), 1 = finish (output-side)
 */
void launch_dflash2_grouped_conv_f32(
    const float* d_x,
    const float* d_delta_kernel,
    const uint16_t* d_base_kernel_bf16,
    float* d_out,
    int32_t B,
    int32_t H,
    int32_t group_size,
    int32_t side,
    hipStream_t stream = nullptr,
    BlockQ8* d_q8_out = nullptr,
    float* d_residual_io = nullptr);

/**
 * @brief Extract Top-16 (token_id, logit) per row for B rows of length V (e.g. V = 248320).
 *   out_ids:  [B, 16] (int32_t)
 *   out_vals: [B, 16] (float)
 */
void launch_topk16_f32_batch(
    const float* d_logits,
    int32_t* d_out_ids,
    float* d_out_vals,
    int32_t V,
    int32_t B,
    hipStream_t stream = nullptr);

/**
 * @brief DFlash2 Candidate Path Selector step for one block position:
 *   Given prev_tok, proj_h [rank], top-16 (cand_ids, cand_vals), predecessor/successor codebooks:
 *   scores[c] = cand_vals[c] + sum_r (pred_cb[prev_tok, r] * proj_h[r] * succ_cb[cand_ids[c], r])
 *   Writes winning token ID to d_out_tok[0].
 */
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
    hipStream_t stream = nullptr,
    const int32_t* d_prev_tok = nullptr,
    float softcap = 0.0f,
    float* d_out_prob = nullptr);

/**
 * @brief Phase 4 (④): 2-bit symmetric group-128 Interleaved-544B WPERM LM-Head screening
 *   Levels {-3, -1, +1, +3} with 1 FP16 scale per (row, 128-group).
 *   Requires M % 16 == 0 and K % 128 == 0. Total bytes = (M/16)*(K/128)*544.
 */
void launch_quantize_bf16_to_w2_g128_wperm(
    const uint16_t* d_bf16,
    void* d_w2_wperm,
    int32_t M,
    int32_t K,
    hipStream_t stream = nullptr);

/**
 * @brief Phase Q3: Dequantize target OUTPUT_WEIGHT (0 = Q8_0, 1 = ROCmFP4 V1, 2 = ROCmFP4 WPERM),
 *   optionally apply in-register Wave32 FWHT128 along K, and quantize to 2-bit symmetric
 *   group-128 Interleaved-544B WPERM ({-3, -1, +1, +3} x FP16 scale) via 4-step Lloyd-Max.
 *   Requires M % 16 == 0 and K % 128 == 0.
 */
void launch_quantize_target_out_to_w2_g128_wperm(
    const void* d_target_out,
    int32_t target_mode,
    void* d_w2_wperm,
    int32_t M,
    int32_t K,
    bool apply_fwht128 = true,
    hipStream_t stream = nullptr);

/**
 * @brief Phase Q3: Dequantize target OUTPUT_WEIGHT (0 = Q8_0, 1 = ROCmFP4 V1, 2 = ROCmFP4 WPERM),
 *   optionally apply in-register Wave32 FWHT128 along K, and quantize to 3-bit symmetric
 *   group-128 Interleaved-800B WPERM ({-13,-8,-4,-1,+1,+4,+8,+13} x FP16 scale, 3.125 bpw).
 *   Requires M % 16 == 0 and K % 128 == 0.
 */
void launch_quantize_target_out_to_w3_g128_wperm(
    const void* d_target_out,
    int32_t target_mode,
    void* d_w3_wperm,
    int32_t M,
    int32_t K,
    bool apply_fwht128 = true,
    hipStream_t stream = nullptr);

void launch_gemv_w2_g128_wperm_q8_batch(
    const void* d_w2_wperm,
    const BlockQ8* d_x_q8,
    float* d_scores,
    int32_t M,
    int32_t K,
    int32_t B,
    hipStream_t stream = nullptr);

void launch_gemv_w3_g128_wperm_q8_batch(
    const void* d_w3_wperm,
    const BlockQ8* d_x_q8,
    float* d_scores,
    int32_t M,
    int32_t K,
    int32_t B,
    hipStream_t stream = nullptr);

/**
 * @brief Phase Q3: Zero-atomic Top-K (256 or 512) rough screening -> exact target OUTPUT_WEIGHT
 *   (0 = Q8_0, 1 = ROCmFP4 V1, 2 = ROCmFP4 WPERM) x unrotated BlockQ8 d_x_q8_unrot DP4A dot product
 *   -> sorted Top-16 (ids, vals) for DFlash-2 Candidate Path Selector.
 *   100% HIP-Graph safe (zero atomics, zero device globals).
 *   Requires scratch: d_top_ids [D*rerank_k], d_top_vals [D*rerank_k], d_top_exact [D*rerank_k].
 */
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
    hipStream_t stream = nullptr,
    int32_t rerank_k = 256);

/**
 * @brief Top-128 rough screening -> exact BF16 dot + softcap -> sorted Top-16.
 *   100% HIP-Graph safe (zero atomics, zero device globals).
 *   Requires scratch: d_top256_ids [D*256], d_top256_vals [D*256],
 *                     d_top128_ids [D*128], d_top128_exact [D*128].
 */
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
    hipStream_t stream = nullptr);

// ============================================================================
// Dual-R9700 TP=2 Sharded DFlash-2 P2P Kernels (Zero PCIe Atomics, 2-Slot Ping-Pong)
// ============================================================================
struct DFlash2Tp2P2PDesc {
    float* peer_inbox[2] = {nullptr, nullptr};         // [MAX_B * H] finegrained
    uint64_t* peer_flags[2] = {nullptr, nullptr};      // [MAX_B] finegrained
    int32_t* peer_params[2] = {nullptr, nullptr};      // [2] (cur_tok, ctx_len) finegrained
    const float* my_inbox[2] = {nullptr, nullptr};
    const uint64_t* my_flags[2] = {nullptr, nullptr};
    const int32_t* my_params[2] = {nullptr, nullptr};
    int32_t* rank0_cand_inbox[2] = {nullptr, nullptr}; // [BLOCK_SIZE * 64] finegrained on GPU 0
    uint64_t* rank0_cand_flags[2] = {nullptr, nullptr};// [BLOCK_SIZE] finegrained on GPU 0
    const uint64_t* d_seq_base = nullptr;
};

void launch_dflash2_tp2_bump_seq(
    uint64_t* d_seq_base,
    uint64_t delta,
    hipStream_t stream = nullptr);

void launch_dflash2_tp2_allreduce_add_rmsnorm_bf16_q8_batch(
    float* d_residual_io,     // nullable when add_residual=false (e.g. fc)
    const float* d_in,
    const uint16_t* d_w_bf16,
    float* d_norm_out,        // nullable
    BlockQ8* d_q8_out,
    const DFlash2Tp2P2PDesc& p2p,
    uint64_t call_offset,
    int32_t H,
    int32_t B,
    float eps,
    hipStream_t stream = nullptr);

void launch_dflash2_tp2_rank0_bcast_anchor(
    const uint16_t* d_emb_bf16,
    const int32_t* d_draft_params,
    float* d_h_out,
    const DFlash2Tp2P2PDesc& p2p,
    uint64_t call_offset,
    int32_t H,
    hipStream_t stream = nullptr);

void launch_dflash2_tp2_rank1_recv_anchor(
    int32_t* d_draft_params_out,
    float* d_h_out,
    const DFlash2Tp2P2PDesc& p2p,
    uint64_t call_offset,
    int32_t H,
    hipStream_t stream = nullptr);

void launch_dflash2_tp2_rank1_send_top64_ids(
    const float* d_rough_scores_half,
    int32_t* d_top256_ids,
    float* d_top256_vals,
    const DFlash2Tp2P2PDesc& p2p,
    uint64_t call_offset,
    int32_t V_half,
    int32_t D,
    hipStream_t stream = nullptr);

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
    hipStream_t stream = nullptr);

} // namespace kernels
} // namespace arkuna
