#pragma once

#include <cstdint>

namespace arkuna {
namespace runtime {

/**
 * @brief Sampling & Speculative Verification configuration (model-agnostic).
 *
 * When temperature <= 0.0f, Arkuna runs exact Greedy (argmax) with zero overhead.
 * When temperature > 0.0f, Arkuna runs GPU-resident filtered sampling
 * (temperature -> top-k -> top-p -> softmax) and Strict Rejection Sampling
 * (or optional EARS entropy-adaptive relaxation when ears_alpha > 0).
 */
struct SamplingConfig {
    float    temperature = 0.0f;         // <= 0.0f: Greedy (argmax); > 0.0f: stochastic sampling
    int32_t  top_k = 20;                 // <= 0: disabled (full vocab); > 0: keep top-k
    float    top_p = 0.95f;              // >= 1.0f: disabled; (0, 1): nucleus cumulative threshold
    uint64_t seed = 42ULL;               // Deterministic PRNG base seed
    float    ears_alpha = 0.0f;          // 0.0f: strict lossless Rejection Sampling; >0: EARS relaxation
    float    min_p = 0.0f;               // <= 0.0f: disabled; (0, 1): min probability ratio vs top-1 token
    float    repetition_penalty = 1.0f;  // 1.0f: disabled; >1.0f penalizes seen tokens
    float    frequency_penalty = 0.0f;   // 0.0f: disabled; subtracts freq_pen * count
    float    presence_penalty = 0.0f;    // 0.0f: disabled; subtracts pres_pen if count > 0

    constexpr bool is_greedy() const noexcept { return temperature <= 0.0f; }
    constexpr bool has_penalties() const noexcept {
        return repetition_penalty != 1.0f || frequency_penalty != 0.0f || presence_penalty != 0.0f;
    }
    constexpr bool fits_topk64_fastpath() const noexcept {
        return is_greedy() || (top_k >= 1 && top_k <= 64) || min_p >= (1.0f / 64.0f);
    }
};

} // namespace runtime
} // namespace arkuna
