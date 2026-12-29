#pragma once

#include <cstdint>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "arkuna/kernels/common.hpp"

namespace arkuna {
namespace kernels {
namespace wmma {

/**
 * @brief Batched embedding lookup for Q8_0 / BF16 tables: out[b, 0..dim-1] = table[token_ids[b]]
 */
void launch_embed_q8_0_batch(
    const void* d_table_q8_0,
    const int32_t* d_token_ids,
    int32_t dim,
    float* d_out,
    int32_t B,
    hipStream_t stream = nullptr);

void launch_embed_bf16_batch(
    const uint16_t* d_table_bf16,
    const int32_t* d_token_ids,
    int32_t dim,
    float* d_out,
    int32_t B,
    hipStream_t stream = nullptr);

/**
 * @brief Weight-amortized Batched Q8_0 x BlockQ8 GEMM (B_TILE=8 register blocking).
 * Reads each weight row once per 8 tokens -> 8x VRAM bandwidth reduction!
 */
void launch_gemm_q8_0_q8_batch(
    const void* d_weight_q8_0,
    const BlockQ8* d_x_q8,   // [B, K/32]
    float* d_y,              // [B, M]
    int32_t M,
    int32_t K,
    int32_t B,
    hipStream_t stream = nullptr,
    bool allow_small_b_wmma = true);

/**
 * @brief Weight-amortized Batched ROCmFP4 x BlockQ8 GEMM (B_TILE=8 register blocking).
 */
void launch_gemm_rocmfp4_q8_batch(
    const void* d_weight_fp4,
    const BlockQ8* d_x_q8,   // [B, K/32]
    float* d_y,              // [B, M]
    int32_t M,
    int32_t K,
    int32_t B,
    hipStream_t stream = nullptr);

void launch_gemm_rocmfp4_q8_triple_batch(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const void* d_w2, float* d_y2, int32_t M2,
    const BlockQ8* d_x_q8,
    int32_t K,
    int32_t B,
    hipStream_t stream = nullptr);

void launch_gemm_rocmfp4_fp8_batch(
    const void* d_weight_fp4,
    const BlockQ8* d_x_fp8,  // [B, K/32] FP8 E4M3FN packed in BlockQ8
    float* d_y,              // [B, M]
    int32_t M,
    int32_t K,
    int32_t B,
    hipStream_t stream = nullptr);

/**
 * @brief Phase 3 (③): WPERM ROCmFP4 x FP8 WMMA prefill GEMM with B-side LDS completely bypassed.
 * Requires M % 16 == 0, K % 64 == 0, B % 32 == 0.
 */
void launch_gemm_rocmfp4_wperm_fp8_batch(
    const void* d_wperm_fp4,
    const BlockQ8* d_x_fp8,  // [B, K/32] FP8 E4M3FN packed in BlockQ8
    float* d_y,              // [B, M]
    int32_t M,
    int32_t K,
    int32_t B,
    hipStream_t stream = nullptr);

void launch_gemm_rocmfp4_wperm_fp8_pair_batch(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const BlockQ8* d_x_fp8,
    int32_t K,
    int32_t B,
    hipStream_t stream = nullptr);

void launch_gemm_rocmfp4_wperm_fp8_triple_batch(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const void* d_w2, float* d_y2, int32_t M2,
    const BlockQ8* d_x_fp8,
    int32_t K,
    int32_t B,
    hipStream_t stream = nullptr);

void launch_gemm_rocmfp4_wperm_fp8_quad_batch(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const void* d_w2, float* d_y2, int32_t M2,
    const void* d_w3, float* d_y3, int32_t M3,
    const BlockQ8* d_x_fp8,
    int32_t K,
    int32_t B,
    hipStream_t stream = nullptr);

void launch_gemm_rocmfp4_fp8_triple_batch(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const void* d_w2, float* d_y2, int32_t M2,
    const BlockQ8* d_x_fp8,
    int32_t K,
    int32_t B,
    hipStream_t stream = nullptr);

void launch_gemm_q8_0_f32_batch(
    const void* d_weight_q8_0,
    const float* d_x_f32,    // [B, K]
    float* d_y,              // [B, M]
    int32_t M,
    int32_t K,
    int32_t B,
    hipStream_t stream = nullptr);

/**
 * @brief Fused 4-output Batched Q8_0 GEMM sharing x_q8[B, K/32] (wq + wr + sink + gate_attn).
 */
void launch_gemm_q8_0_q8_quad_batch(
    const void* d_w0, float* d_y0, int32_t M0,
    const void* d_w1, float* d_y1, int32_t M1,
    const void* d_w2, float* d_y2, int32_t M2,
    const void* d_w3, float* d_y3, int32_t M3,
    const BlockQ8* d_x_q8,
    int32_t K,
    int32_t B,
    hipStream_t stream = nullptr);

/**
 * @brief Batched Block Attention Residuals mix:
 * block_norms: [B, n_blocks, H], cur: [B, H], queries: [n_queries, H] -> out: [B, n_queries, H]
 * (or separate per-query contiguous [n_queries, B, H] via query_major=true for Q/K/V branches).
 */
void launch_attn_res_mix_with_cur_batch(
    const float* d_block_norms, // [MAX_BLOCKS, B, H] (block-major for zero-copy push!)
    int32_t n_blocks,
    const float* d_cur,         // [B, H]
    const float* d_queries,     // [n_queries, H]
    float* d_out,               // [n_queries, B, H]
    int32_t n_queries,
    int32_t H,
    int32_t B,
    float eps = 1e-6f,
    hipStream_t stream = nullptr);

void launch_attn_res_mix_batch(
    const float* d_norm_states, // [n_states, B, H]
    const float* d_queries,     // [n_queries, H]
    float* d_out,               // [n_queries, B, H]
    int32_t n_states,
    int32_t n_queries,
    int32_t H,
    int32_t B,
    hipStream_t stream = nullptr);

/**
 * @brief Batched [rms_norm(a[b]); rms_norm(b[b])] -> BlockQ8[B, 2*H/32]
 */
void launch_concat_rmsnorm_q8_2x_batch(
    const float* d_a,      // [B, H]
    const float* d_b,      // [B, H]
    BlockQ8* d_q8_out,     // [B, 2*H/32]
    int32_t H,
    int32_t B,
    float eps = 1e-6f,
    hipStream_t stream = nullptr);

/**
 * @brief Batched Fused Loop Controller tail (quantize gate[B, R] + Q8_0 gain/forget GEMM + apply).
 */
void launch_loop_control_gain_forget_apply_q8_0_batch(
    const void* d_w_gain_q8_0,
    const void* d_w_forget_q8_0,
    const float* d_gate_f32, // [B, R]
    const float* d_msg,      // [B, H]
    float* d_vec_io,         // [B, H]
    int32_t H,
    int32_t R,
    int32_t B,
    hipStream_t stream = nullptr);

/**
 * @brief Batched Causal ShortConv (L=4) across B consecutive tokens in ONE launch!
 * Updates d_state[C, 3] in-place with the final 3 tokens of the window.
 * If d_state_snaps != nullptr (for speculative verify B<=8), saves the post-token-b state
 * into d_state_snaps[b * snap_stride_floats + channel_offset*3] so rollback to ANY accepted
 * count is a single O(1) memcpy with ZERO recomputation!
 */
void launch_shortconv_batch_add(
    const float* d_cur,          // [B, C]
    const float* d_static_w,     // [C, 4]
    const float* d_dyn_taps,     // nullptr or [B, n_heads, 4]
    const float* d_residual_add, // nullptr or [B, C]
    float* d_state,              // [C, 3], updated in-place
    float* d_out,                // [B, C] (may alias d_residual_add, must NOT alias d_cur)
    int32_t C,
    int32_t B,
    int32_t n_heads = 0,
    hipStream_t stream = nullptr,
    float* d_state_snaps = nullptr,
    size_t snap_stride_floats = 0);

/**
 * @brief Batched Per-head Scale + L2 Clip + dynamic log-scaling tau(pos0 + b).
 */
void launch_l2_clip_scale_heads_batch(
    float* d_x,               // [B, n_heads, head_dim]
    const float* d_scale,     // nullptr or [n_heads, head_dim]
    int32_t pos0,
    int32_t n_heads,
    int32_t head_dim,
    int32_t B,
    float threshold,
    bool apply_log_tau,
    float log_scale_floor,
    float log_scale_alpha,
    hipStream_t stream = nullptr,
    const int32_t* d_pos0 = nullptr);

/**
 * @brief Batched Causal Relative-Position Bias + Zero-Sink GQA Prefill Attention.
 * Stores K/V[B, n_kv_heads, head_dim] into FP16 KV cache at (pos0 + b) % cache_cap,
 * then attends causally for all B tokens in parallel!
 */
void launch_rel_attention_prefill_batch(
    const float* d_q,         // [B, n_heads, head_dim]
    const float* d_k_cur,     // [B, n_kv_heads, head_dim]
    const float* d_v_cur,     // [B, n_kv_heads, head_dim]
    const float* d_r,         // [B, n_heads, d_rel]
    const float* d_rel_proj,  // [rel_extent, d_rel]
    const float* d_sink,      // [B, n_heads]
    __half* d_k_cache,        // [cache_cap, n_kv_heads, head_dim]
    __half* d_v_cache,        // [cache_cap, n_kv_heads, head_dim]
    float* d_out,             // [B, n_heads, head_dim]
    int32_t pos0,
    int32_t B,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t d_rel,
    int32_t rel_extent,
    int32_t swa_window,
    int32_t cache_cap,
    hipStream_t stream = nullptr,
    const int32_t* d_pos0 = nullptr);

/**
 * @brief Batched Sigmoid + Bias Top-K MoE Router (1 warp per token).
 */
void launch_moe_router_sigmoid_topk_batch(
    const float* d_logits,    // [B, n_experts]
    const float* d_bias,      // [n_experts]
    int32_t* d_topk_idx,      // [B, top_k]
    float* d_topk_weight,     // [B, top_k]
    int32_t n_experts,
    int32_t top_k,
    int32_t B,
    float route_scale,
    float norm_eps = 1e-20f,
    hipStream_t stream = nullptr);

/**
 * @brief Batched Fused MoE Gate+Up SiTU -> direct BlockQ8 output across B tokens.
 */
void launch_moe_gate_up_situ_rocmfp4_q8_batch(
    const void* d_w13_exps,
    const BlockQ8* d_x_q8,     // [B, H/32]
    const int32_t* d_topk_idx, // [B, top_k]
    BlockQ8* d_act_q8_out,     // [B, top_k, I/32]
    int32_t top_k,
    int32_t H,
    int32_t I,
    int32_t B,
    float gate_softcap = 4.0f,
    float up_softcap = 25.0f,
    hipStream_t stream = nullptr);

void launch_moe_gate_up_situ_q8_0_q8_batch(
    const void* d_w13_exps,
    const BlockQ8* d_x_q8,
    const int32_t* d_topk_idx,
    BlockQ8* d_act_q8_out,
    int32_t top_k,
    int32_t H,
    int32_t I,
    int32_t B,
    float gate_softcap = 4.0f,
    float up_softcap = 25.0f,
    hipStream_t stream = nullptr);

/**
 * @brief Batched Weighted MoE Down projection across B tokens.
 */
void launch_moe_down_weighted_rocmfp4_batch(
    const void* d_w2_exps,
    const BlockQ8* d_act_q8,     // [B, top_k, I/32]
    const int32_t* d_topk_idx,   // [B, top_k]
    const float* d_topk_weight,  // [B, top_k]
    float* d_out,                // [B, H]
    int32_t top_k,
    int32_t H,
    int32_t I,
    int32_t B,
    hipStream_t stream = nullptr);

void launch_moe_down_weighted_q8_0_batch(
    const void* d_w2_exps,
    const BlockQ8* d_act_q8,
    const int32_t* d_topk_idx,
    const float* d_topk_weight,
    float* d_out,
    int32_t top_k,
    int32_t H,
    int32_t I,
    int32_t B,
    hipStream_t stream = nullptr);

/**
 * @brief Fast batched F32 GEMM (e.g. MoE router [128, 2304] x [B, 2304]).
 */
void launch_gemm_f32_batch(
    const float* d_w_f32,
    const float* d_x_f32,
    float* d_y_f32,
    int32_t M,
    int32_t K,
    int32_t B,
    hipStream_t stream = nullptr);

/**
 * @brief Group B * top_k routed (token, slot) pairs by expert_id [0..n_experts-1] on GPU.
 * 100% HIP-Graph safe (single 256-thread block in LDS).
 */
void launch_moe_group_tokens_by_expert(
    const int32_t* d_topk_idx,    // [B, top_k]
    const float* d_topk_weight,   // [B, top_k]
    int32_t* d_exp_counts,        // [n_experts]
    int32_t* d_exp_offsets,       // [n_experts + 1]
    int32_t* d_sorted_tok,        // [B * top_k]
    int32_t* d_sorted_slot,       // [B * top_k]
    float* d_sorted_weight,       // [B * top_k]
    int32_t* d_tile_expert,       // [max_tiles]
    int32_t* d_tile_t0,           // [max_tiles]
    int32_t* d_tile_rem,          // [max_tiles]
    int32_t* d_num_tiles,         // [1]
    int32_t B,
    int32_t top_k,
    int32_t n_experts,
    hipStream_t stream = nullptr,
    int32_t tile_size = 32);

/**
 * @brief Tile-Parallel Expert-Grouped RDNA 4 FP8 WMMA MoE Gate+Up SiTU -> direct FP8 BlockQ8 output.
 */
void launch_moe_gate_up_situ_rocmfp4_q8_grouped(
    const void* d_w13_exps,
    const BlockQ8* d_x_q8,        // [B, H/32]
    const int32_t* d_exp_offsets, // [n_experts + 1]
    const int32_t* d_sorted_tok,  // [B * top_k]
    const int32_t* d_sorted_slot, // [B * top_k]
    const int32_t* d_tile_expert, // [max_tiles]
    const int32_t* d_tile_t0,     // [max_tiles]
    const int32_t* d_tile_rem,    // [max_tiles]
    const int32_t* d_num_tiles,   // [1]
    int32_t max_tiles,
    BlockQ8* d_act_q8_out,        // [B, top_k, I/32]
    int32_t top_k,
    int32_t H,
    int32_t I,
    float gate_softcap = 4.0f,
    float up_softcap = 25.0f,
    hipStream_t stream = nullptr,
    int32_t tile_size = 32);

/**
 * @brief Tile-Parallel Expert-Grouped RDNA 4 FP8 WMMA MoE Weighted Down projection.
 */
void launch_moe_down_weighted_rocmfp4_grouped(
    const void* d_w2_exps,
    const BlockQ8* d_act_q8,      // [B, top_k, I/32]
    const int32_t* d_exp_offsets, // [n_experts + 1]
    const int32_t* d_sorted_tok,  // [B * top_k]
    const int32_t* d_sorted_slot, // [B * top_k]
    const float* d_sorted_weight, // [B * top_k]
    const int32_t* d_tile_expert, // [max_tiles]
    const int32_t* d_tile_t0,     // [max_tiles]
    const int32_t* d_tile_rem,    // [max_tiles]
    const int32_t* d_num_tiles,   // [1]
    int32_t max_tiles,
    float* d_down_tmp,            // [B, top_k, H] zero-atomic scratch
    float* d_out,                 // [B, H]
    int32_t top_k,
    int32_t H,
    int32_t I,
    int32_t B,
    hipStream_t stream = nullptr,
    int32_t tile_size = 32);

/**
 * @brief Coalesced-uint4 Expert-Grouped MoE Gate+Up SiTU -> direct BlockQ8 for Verify (B=2..8).
 * Reads each unique active expert's ROCmFP4 weights ONCE and reuses across all routed tokens.
 */
void launch_moe_gate_up_situ_rocmfp4_q8_verify_grouped(
    const void* d_w13_exps,
    const BlockQ8* d_x_q8,        // [B, H/32]
    const int32_t* d_exp_offsets, // [n_experts + 1]
    const int32_t* d_sorted_tok,  // [B * top_k]
    const int32_t* d_sorted_slot, // [B * top_k]
    const int32_t* d_tile_expert, // [max_tiles]
    const int32_t* d_tile_rem,    // [max_tiles]
    const int32_t* d_num_tiles,   // [1]
    int32_t max_tiles,
    BlockQ8* d_act_q8_out,        // [B, top_k, I/32]
    int32_t top_k,
    int32_t H,
    int32_t I,
    float gate_softcap = 4.0f,
    float up_softcap = 25.0f,
    hipStream_t stream = nullptr);

/**
 * @brief Coalesced-uint4 Expert-Grouped MoE Weighted Down -> zero-atomic down_tmp + reduce for Verify (B=2..8).
 */
void launch_moe_down_weighted_rocmfp4_verify_grouped(
    const void* d_w2_exps,
    const BlockQ8* d_act_q8,      // [B, top_k, I/32]
    const int32_t* d_exp_offsets, // [n_experts + 1]
    const int32_t* d_sorted_tok,  // [B * top_k]
    const int32_t* d_sorted_slot, // [B * top_k]
    const float* d_sorted_weight, // [B * top_k]
    const int32_t* d_tile_expert, // [max_tiles]
    const int32_t* d_tile_rem,    // [max_tiles]
    const int32_t* d_num_tiles,   // [1]
    int32_t max_tiles,
    float* d_down_tmp,            // [B, top_k, H]
    float* d_out,                 // [B, H]
    int32_t top_k,
    int32_t H,
    int32_t I,
    int32_t B,
    hipStream_t stream = nullptr);

} // namespace wmma
} // namespace kernels
} // namespace arkuna
