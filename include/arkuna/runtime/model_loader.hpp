#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <stdexcept>
#include <hip/hip_runtime.h>

#include "arkuna/core/weights_format.hpp"

namespace arkuna {
namespace runtime {

/**
 * @brief Model-agnostic RAII weight loader for .r9700bin files.
 *
 * Maps the weight file via mmap and uploads it as a single contiguous VRAM allocation
 * on gfx1201 using double-buffered 64MB pinned staging buffers + async SDMA.
 */
class ModelWeights {
public:
    ModelWeights() = default;
    ~ModelWeights();

    // Non-copyable, movable
    ModelWeights(const ModelWeights&) = delete;
    ModelWeights& operator=(const ModelWeights&) = delete;
    ModelWeights(ModelWeights&& other) noexcept;
    ModelWeights& operator=(ModelWeights&& other) noexcept;

    /**
     * @brief Open a .r9700bin file via mmap, validate its header, and upload to VRAM.
     * @param bin_path Path to the .r9700bin file
     * @param device_id HIP device ID (default: 0)
     * @param spec Optional strict model layout validation (expected tensor count & byte size)
     */
    void load(
        const std::string& bin_path,
        int device_id = 0,
        const weights::WeightLayoutSpec& spec = {});

    /**
     * @brief Free allocated VRAM.
     */
    void unload();

    bool is_loaded() const noexcept { return d_weights_ != nullptr; }
    int device_id() const noexcept { return device_id_; }
    size_t total_bytes() const noexcept { return total_bytes_; }
    uint64_t tensor_count() const noexcept { return tensor_count_; }
    uint32_t flags() const noexcept { return flags_; }
    uint32_t rotation_dim() const noexcept { return rotation_dim_; }
    double last_transfer_gb_s() const noexcept { return last_transfer_gb_s_; }
    double last_load_ms() const noexcept { return last_load_ms_; }

    /**
     * @brief Resolve a compile-time or runtime TensorSpan to a VRAM device pointer in O(1).
     */
    template <typename T = void>
    const T* get(const weights::TensorSpan& span) const {
        if (!span.valid()) {
            return nullptr;
        }
        return reinterpret_cast<const T*>(
            static_cast<const uint8_t*>(d_weights_) + span.offset
        );
    }

    template <typename T = void>
    T* get_mutable(const weights::TensorSpan& span) {
        if (!span.valid()) {
            return nullptr;
        }
        return reinterpret_cast<T*>(
            static_cast<uint8_t*>(d_weights_) + span.offset
        );
    }

    const void* base_ptr() const noexcept { return d_weights_; }

private:
    void* d_weights_ = nullptr;
    int device_id_ = -1;
    size_t total_bytes_ = 0;
    uint64_t tensor_count_ = 0;
    uint32_t flags_ = 0;
    uint32_t rotation_dim_ = 0;
    double last_load_ms_ = 0.0;
    double last_transfer_gb_s_ = 0.0;
};

} // namespace runtime
} // namespace arkuna
