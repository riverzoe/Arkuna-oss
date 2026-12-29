#pragma once

#include <cstddef>
#include <cstdint>

namespace arkuna {
namespace models {
namespace muse_glimmer {
namespace config {

// ============================================================================
// Model Architecture Specification: Meta Muse-Glimmer-1.5-30B (Dense VLM Text)
// ============================================================================
inline constexpr const char* MODEL_ARCH = "muse_glimmer";
inline constexpr const char* MODEL_NAME = "Muse-Glimmer-1.5-30B";

inline constexpr size_t VOCAB_SIZE = 202048;
inline constexpr size_t HIDDEN_SIZE = 6656;
inline constexpr size_t INTERMEDIATE_SIZE = 19968;
inline constexpr size_t NUM_HIDDEN_LAYERS = 52;
inline constexpr size_t FULL_ATTENTION_INTERVAL = 4; // layers 3, 7, ..., 51 (13 full / 39 SWA)
inline constexpr size_t NUM_FULL_LAYERS = 13;
inline constexpr size_t NUM_SWA_LAYERS = 39;

// GQA + Gated Attention
inline constexpr size_t NUM_ATTENTION_HEADS = 32;
inline constexpr size_t NUM_KEY_VALUE_HEADS = 2;
inline constexpr size_t HEAD_DIM = 128;
inline constexpr size_t Q_DIM = NUM_ATTENTION_HEADS * HEAD_DIM;  // 4096
inline constexpr size_t KV_DIM = NUM_KEY_VALUE_HEADS * HEAD_DIM; // 256
inline constexpr size_t SLIDING_WINDOW = 2048;

// Normalization, QK-Norm, RoPE (SWA) / NoPE (Full), Logit Softcapping
inline constexpr float RMS_NORM_EPS = 1e-05f;
inline constexpr float POST_NORM_EPS = 1e-08f;
inline constexpr float QK_SCALE_FACTOR = 3.87f;
inline constexpr float ROPE_THETA = 500000.0f;
inline constexpr float OUTPUT_MULTIPLIER = 0.19611613513818404f;
inline constexpr float FINAL_LOGIT_SOFTCAPPING = 20.0f;
inline constexpr size_t MAX_POSITION_EMBEDDINGS = 1048576;

// Special Tokens (from config.json / tokenizer_config.json)
inline constexpr int32_t TOKEN_BOS = 200000;
inline constexpr int32_t TOKEN_EOS = 200001;
inline constexpr int32_t TOKEN_PAD = 200018;
inline constexpr int32_t TOKEN_EOT = 200008; // <|eot|> / end-of-turn if present

inline constexpr bool is_full_attention_layer(int32_t layer_idx) noexcept {
    return ((layer_idx + 1) % static_cast<int32_t>(FULL_ATTENTION_INTERVAL)) == 0;
}

// Per-layer KV cache slot index:
// Full layers: 0..12, SWA layers: 0..38
inline constexpr int32_t full_layer_slot(int32_t layer_idx) noexcept {
    return layer_idx / static_cast<int32_t>(FULL_ATTENTION_INTERVAL);
}

inline constexpr int32_t swa_layer_slot(int32_t layer_idx) noexcept {
    return layer_idx - (layer_idx / static_cast<int32_t>(FULL_ATTENTION_INTERVAL));
}

} // namespace config
} // namespace muse_glimmer
} // namespace models
} // namespace arkuna
