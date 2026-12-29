#pragma once

#include <cstdint>
#include <hip/hip_runtime.h>

#include "arkuna/runtime/sampling.hpp"

namespace arkuna {
namespace kernels {

/**
 * @brief In-place apply vocabulary bitmask (0 -> -INFINITY) and repetition/frequency/presence
 *   penalties across B logit rows [B, V]. For speculative verify rows b >= 1, counts include
 *   preceding draft_toks[0..b-1].
 */
void launch_apply_penalties_and_bitmask_f32(
    float* d_logits,
    int32_t V,
    int32_t B,
    const int32_t* d_base_counts,
    const int32_t* d_draft_toks,
    const uint32_t* d_bitmask,
    int32_t bitmask_words_per_row,
    float repetition_penalty,
    float frequency_penalty,
    float presence_penalty,
    hipStream_t stream = nullptr);

/**
 * @brief GPU-resident single-row filtered sampling:
 *   temperature -> top-k (or full-vocab when top_k <= 0) -> min_p -> top-p -> multinomial sample.
 *
 * Writes sampled token ID to d_out_tok[0], optional probability to d_out_prob[0], and optional
 * log-probability to d_out_logprob[0]. When cfg.is_greedy() is true, performs exact argmax.
 */
void launch_sample_single_f32(
    const float* d_logits,
    int32_t V,
    const runtime::SamplingConfig& cfg,
    uint64_t step_seed,
    int32_t* d_out_tok,
    float* d_out_prob = nullptr,
    hipStream_t stream = nullptr,
    float* d_out_logprob = nullptr);

/**
 * @brief GPU-resident Strict Rejection Sampling + optional EARS over a speculative verify batch:
 *   - d_target_logits: [B, V] where B = 1 + D (positions 0..D-1 verify draft_toks[0..D-1]; pos D is bonus)
 *   - d_draft_toks:    [D] proposed draft token IDs
 *   - d_draft_probs:   optional [D] scalar probabilities p_j(draft_toks[j]) from stochastic draft,
 *                      or nullptr for deterministic / one-hot draft (p = 1.0 for draft_toks[j]).
 *   - d_out_accepted:  [B] output accepted token IDs (valid count = d_out_matched[0] + 1)
 *   - d_out_matched:   [1] output number of accepted draft tokens in [0, D]
 *   - d_out_logprobs:  optional [B] output log-probabilities for each emitted token
 */
void launch_rejection_sample_batch_f32(
    const float* d_target_logits,
    const int32_t* d_draft_toks,
    const float* d_draft_probs,
    int32_t V,
    int32_t D,
    const runtime::SamplingConfig& cfg,
    uint64_t step_seed,
    int32_t* d_out_accepted,
    int32_t* d_out_matched,
    hipStream_t stream = nullptr,
    float* d_out_logprobs = nullptr);

} // namespace kernels
} // namespace arkuna
