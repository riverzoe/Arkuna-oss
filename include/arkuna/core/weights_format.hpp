#pragma once

#include <cstddef>
#include <cstdint>

namespace arkuna {
namespace weights {

// ============================================================================
// Arkuna .r9700bin Binary Format Specification (Model-Agnostic)
// ============================================================================
inline constexpr uint64_t WEIGHTS_MAGIC_U64 = 0x303037394E4B5241ULL; // "ARKN9700"
inline constexpr uint32_t WEIGHTS_FORMAT_VERSION = 1;
inline constexpr size_t WEIGHTS_ALIGNMENT = 256;
inline constexpr uint32_t WEIGHTS_FLAG_INLINE_SPANS = 1u; // TensorSpan[tensor_count] table at byte offset 256

// GGML / Arkuna Tensor Type IDs
enum class TensorType : uint32_t {
    F32 = 0,
    Q8_0 = 8,
    Q6_K = 14,
    BF16 = 30,
    Q4_0_ROCMFP4_FAST = 101,
    ARKUNA_3B_WPERM_G128 = 121, // 3.125 bpw: 800 B / 16x128 tile [512B q2 | 256B q1 | 32B fp16_sc]
    ARKUNA_3B_WPERM_G32  = 122, // 3.250 bpw: 832 B / 16x128 tile [512B q2 | 256B q1 | 64B ue4m3_sc]
};

struct alignas(64) ArkunaBinHeader {
    char magic[8];
    uint32_t version;
    uint32_t alignment;
    uint64_t tensor_count;
    uint64_t total_bytes;
    uint32_t flags;        // Format capability flags (0 in legacy v1 files)
    uint32_t rotation_dim; // 0 = unrotated, 32 = FWHT32, 64 = FWHT64, 128 = FWHT128
    uint8_t reserved[216];
};
static_assert(sizeof(ArkunaBinHeader) == 256, "Header must be 256 bytes");

struct TensorSpan {
    uint64_t offset;
    uint64_t n_bytes;
    uint32_t type_id;
    constexpr bool valid() const { return n_bytes > 0; }
};
static_assert(sizeof(TensorSpan) == 24, "TensorSpan binary table entry must be 24 bytes");

/**
 * @brief Optional strict validation spec passed by a concrete model to ModelWeights::load().
 * A value of 0 skips that specific compile-time equality check while still enforcing
 * magic, version, alignment, and header.total_bytes == file_size.
 */
struct WeightLayoutSpec {
    uint64_t expected_tensor_count = 0;
    uint64_t expected_total_bytes = 0;
};

} // namespace weights
} // namespace arkuna
