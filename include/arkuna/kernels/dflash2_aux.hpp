#pragma once

#include <cstdint>
#include <hip/hip_runtime.h>

namespace arkuna {
namespace kernels {
namespace wmma {

/**
 * @brief Mix 4 target aux hidden taps [4, stride_toks, H] with softmaxed alpha[4]
 * and apply BF16 RMSNorm (dflare_norm): out[b, i] = rms_norm(sum_t alpha[t] * aux[t, b, i]) * bf16(norm_w[i]).
 */
void launch_dspark_ctx_mix_norm(
    const float* d_aux,        // [4, stride_toks, H]
    int32_t stride_toks,       // B passed to target (e.g. 1 for decode, B for prefill/verify)
    int32_t n_tok,             // number of tokens to process (<= stride_toks)
    float a0, float a1, float a2, float a3,
    const uint16_t* d_norm_bf16, // [H]
    float* d_out,              // [n_tok, H]
    int32_t H,
    float eps = 1e-6f,
    hipStream_t stream = nullptr);

/**
 * @brief Copy BF16 mask_embed[H] into slots 1..(block_size-1) of d_h[block_size, H].
 */
void launch_dspark_fill_mask_slots(
    const uint16_t* d_mask_embed_bf16,
    float* d_h,
    int32_t block_size,
    int32_t H,
    hipStream_t stream = nullptr);

/**
 * @brief Assemble joint[5120] = [state(R); bf16(markov_w1[prev])(R); h_draft_j(H); f_rnn(H)].
 * If d_prev_tok != nullptr, reads prev_tok from device memory (zero CPU-GPU sync in RNN chain!).
 */
void launch_dspark_build_rnn_joint(
    const float* d_state,          // [R]
    const uint16_t* d_markov_w1,   // [V, R] BF16
    int32_t prev_tok,
    const float* d_h_draft_j,      // [H]
    const float* d_f_rnn,          // [H]
    float* d_joint_out,            // [2*R + 2*H]
    int32_t R,
    int32_t H,
    hipStream_t stream = nullptr,
    const int32_t* d_prev_tok = nullptr);

/**
 * @brief Apply bias + GRU-like RNN gate update:
 *   raw = out768 + bf16(bias768)
 *   gate = sigmoid(raw[0..R-1]), cand = tanh(raw[R..2R-1]), markov = tanh(raw[2R..3R-1])
 *   state = gate * state + (1 - gate) * cand
 */
void launch_dspark_rnn_gate_update(
    const float* d_proj_3r,       // [3*R]
    const uint16_t* d_bias_3r,    // [3*R] BF16
    float* d_state_io,            // [R]
    float* d_markov_out,          // [R]
    int32_t R,
    hipStream_t stream = nullptr);

/**
 * @brief Add residual + BF16 bias: out[i] = h_draft_j[i] + hidden_out[i] + bf16(bias[i])
 */
void launch_dspark_add_hidden_bias(
    const float* d_h_draft_j,
    const float* d_hidden_out,
    const uint16_t* d_bias_bf16,
    float* d_out,
    int32_t H,
    hipStream_t stream = nullptr);

/**
 * @brief Add BF16 bias to B rows of [B, H]: out[b, i] = h[b, i] + bf16(bias[i]).
 */
void launch_dspark_add_bias_batch(
    const float* d_h,
    const uint16_t* d_bias_bf16,
    float* d_out,
    int32_t H,
    int32_t B,
    hipStream_t stream = nullptr);

/**
 * @brief Rescore Top-K (<=16) candidate logits with exact Q8_0 unembed dot product
 * against d_hidden_delta[H] and write winning token ID to d_out_tok[0].
 */
void launch_dspark_rescore_topk_q8_0(
    const void* d_unembed_q8_0,
    const float* d_hidden_delta,
    const int32_t* d_cand_ids,
    const float* d_cand_vals,
    int32_t top_k,
    int32_t H,
    int32_t* d_out_tok,
    hipStream_t stream = nullptr,
    float* d_out_prob = nullptr);

/**
 * @brief Quantize a BF16 weight matrix [M, K] (K % 32 == 0) into BlockQ8_0 [M, K/32] on GPU.
 */
void launch_dspark_quantize_bf16_to_q8_0(
    const uint16_t* d_w_bf16,
    void* d_w_q8_0,
    int32_t M,
    int32_t K,
    hipStream_t stream = nullptr);

/**
 * @brief Quantize a BF16 weight matrix [M, K] (K % 32 == 0) into BlockRoCmFP4Fast [M, K/32] on GPU.
 */
void launch_dspark_quantize_bf16_to_rocmfp4(
    const uint16_t* d_w_bf16,
    void* d_w_fp4,
    int32_t M,
    int32_t K,
    hipStream_t stream = nullptr);

/**
 * @brief Transpose/concat layer-major aux hidden [4, stride_toks, H]
 * into token-major [n_tok, 4 * H] for DFlash2 fc.weight projection.
 */
void launch_dflash2_concat_aux(
    const float* d_aux,
    int32_t stride_toks,
    int32_t n_tok,
    int32_t H,
    float* d_out,
    hipStream_t stream = nullptr);

/**
 * @brief Copy F32 mask vector [H] into slots 1..(block_size-1) of d_h [block_size, H].
 */
void launch_dflash2_fill_mask_f32(
    const float* d_mask_f32,
    float* d_h,
    int32_t block_size,
    int32_t H,
    hipStream_t stream = nullptr);

} // namespace wmma
} // namespace kernels
} // namespace arkuna
