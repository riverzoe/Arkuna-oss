#include "arkuna/runtime/model_loader.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

namespace arkuna {
namespace runtime {

namespace {

inline void check_hip(hipError_t err, const char* msg) {
    if (err != hipSuccess) {
        std::ostringstream oss;
        oss << msg << ": " << hipGetErrorString(err) << " (code " << static_cast<int>(err) << ")";
        throw std::runtime_error(oss.str());
    }
}

struct ScopedWeightFile {
    int fd = -1;
    int direct_fd = -1;
    size_t length = 0;

    explicit ScopedWeightFile(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error("Failed to open weight file: " + path);
        }

        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            ::close(fd);
            fd = -1;
            throw std::runtime_error("Failed to stat weight file: " + path);
        }
        length = static_cast<size_t>(st.st_size);
        (void)::posix_fadvise(fd, 0, static_cast<off_t>(length), POSIX_FADV_SEQUENTIAL);

#ifdef O_DIRECT
        direct_fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
#endif
    }

    void disable_direct() {
        if (direct_fd >= 0) {
            ::close(direct_fd);
            direct_fd = -1;
        }
    }

    ~ScopedWeightFile() {
        disable_direct();
        if (fd >= 0) {
            ::close(fd);
        }
    }

    ScopedWeightFile(const ScopedWeightFile&) = delete;
    ScopedWeightFile& operator=(const ScopedWeightFile&) = delete;
};

bool pread_all(int fd, void* dst, size_t bytes, size_t offset, int* out_errno = nullptr) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < bytes) {
        ssize_t n = ::pread(fd, p + done, bytes - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            if (out_errno) *out_errno = errno;
            return false;
        }
        if (n == 0) {
            if (out_errno) *out_errno = EIO;
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

struct ScopedPinnedBuffer {
    void* ptr = nullptr;
    explicit ScopedPinnedBuffer(size_t bytes) {
        check_hip(hipHostMalloc(&ptr, bytes), "hipHostMalloc failed for staging buffer");
    }
    ~ScopedPinnedBuffer() {
        if (ptr != nullptr) {
            (void)hipHostFree(ptr);
        }
    }
    ScopedPinnedBuffer(const ScopedPinnedBuffer&) = delete;
    ScopedPinnedBuffer& operator=(const ScopedPinnedBuffer&) = delete;
};

struct ScopedHipStream {
    hipStream_t stream = nullptr;
    ScopedHipStream() {
        check_hip(hipStreamCreate(&stream), "hipStreamCreate failed");
    }
    ~ScopedHipStream() {
        if (stream != nullptr) {
            (void)hipStreamDestroy(stream);
        }
    }
    ScopedHipStream(const ScopedHipStream&) = delete;
    ScopedHipStream& operator=(const ScopedHipStream&) = delete;
};

} // namespace

ModelWeights::~ModelWeights() {
    unload();
}

ModelWeights::ModelWeights(ModelWeights&& other) noexcept
    : d_weights_(other.d_weights_),
      device_id_(other.device_id_),
      total_bytes_(other.total_bytes_),
      tensor_count_(other.tensor_count_),
      flags_(other.flags_),
      rotation_dim_(other.rotation_dim_),
      last_load_ms_(other.last_load_ms_),
      last_transfer_gb_s_(other.last_transfer_gb_s_) {
    other.d_weights_ = nullptr;
    other.device_id_ = -1;
    other.total_bytes_ = 0;
    other.tensor_count_ = 0;
    other.flags_ = 0;
    other.rotation_dim_ = 0;
}

ModelWeights& ModelWeights::operator=(ModelWeights&& other) noexcept {
    if (this != &other) {
        unload();
        d_weights_ = other.d_weights_;
        device_id_ = other.device_id_;
        total_bytes_ = other.total_bytes_;
        tensor_count_ = other.tensor_count_;
        flags_ = other.flags_;
        rotation_dim_ = other.rotation_dim_;
        last_load_ms_ = other.last_load_ms_;
        last_transfer_gb_s_ = other.last_transfer_gb_s_;
        other.d_weights_ = nullptr;
        other.device_id_ = -1;
        other.total_bytes_ = 0;
        other.tensor_count_ = 0;
        other.flags_ = 0;
        other.rotation_dim_ = 0;
    }
    return *this;
}

void ModelWeights::unload() {
    if (d_weights_ != nullptr) {
        if (device_id_ >= 0) {
            (void)hipSetDevice(device_id_);
        }
        (void)hipFree(d_weights_);
        d_weights_ = nullptr;
        device_id_ = -1;
        total_bytes_ = 0;
        tensor_count_ = 0;
        flags_ = 0;
        rotation_dim_ = 0;
    }
}

void ModelWeights::load(
    const std::string& bin_path,
    int device_id,
    const weights::WeightLayoutSpec& spec) {
    unload();

    auto t_start = std::chrono::steady_clock::now();

    check_hip(hipSetDevice(device_id), "hipSetDevice failed");
    device_id_ = device_id;

    // 1. 重みバイナリをオープン (O_DIRECT 優先 + 非アライン端数・非対応時は pread 自動フォールバック)
    ScopedWeightFile wf(bin_path);
    if (wf.length < sizeof(weights::ArkunaBinHeader)) {
        throw std::runtime_error("Weight file too small to contain ArkunaBinHeader");
    }

    // 2. 先頭256Bヘッダの厳密検証 (フォーマット検証 + オプションのモデル固有サイズ検証)
    weights::ArkunaBinHeader header{};
    if (!pread_all(wf.fd, &header, sizeof(header), 0)) {
        throw std::runtime_error("Failed to read ArkunaBinHeader from " + bin_path);
    }

    if (std::memcmp(header.magic, "ARKN9700", 8) != 0) {
        throw std::runtime_error("Invalid .r9700bin magic header");
    }
    if (header.version != weights::WEIGHTS_FORMAT_VERSION) {
        throw std::runtime_error("Unsupported .r9700bin format version");
    }
    if (header.alignment != weights::WEIGHTS_ALIGNMENT) {
        throw std::runtime_error("Mismatched .r9700bin alignment");
    }
    if (spec.expected_tensor_count > 0 && header.tensor_count != spec.expected_tensor_count) {
        throw std::runtime_error("Mismatched tensor count in .r9700bin");
    }
    if (header.total_bytes < sizeof(weights::ArkunaBinHeader) || header.total_bytes != wf.length) {
        throw std::runtime_error("Mismatched total byte size in .r9700bin header vs file size");
    }
    if (spec.expected_total_bytes > 0 &&
        (header.flags & weights::WEIGHTS_FLAG_INLINE_SPANS) == 0 &&
        header.total_bytes != spec.expected_total_bytes) {
        throw std::runtime_error("Mismatched total byte size in .r9700bin vs model layout spec");
    }

    const size_t weight_bytes = static_cast<size_t>(header.total_bytes);

    // 3. R9700 VRAM 上に単一連続領域を確保
    check_hip(hipMalloc(&d_weights_, weight_bytes), "hipMalloc failed for model weights");
    total_bytes_ = weight_bytes;
    tensor_count_ = header.tensor_count;
    flags_ = header.flags;
    rotation_dim_ = header.rotation_dim;

    // 4. 64MB Pinned (Page-Locked) ダブルバッファへ O_DIRECT / pread で直接読み込み、
    //    ページフォルトと二重コピーを排して非同期SDMA一括転送する
    bool used_direct = false;
    try {
        constexpr size_t CHUNK_BYTES = 64ULL * 1024ULL * 1024ULL;
        constexpr size_t DIRECT_ALIGN = 4096ULL;
        ScopedPinnedBuffer buf0(CHUNK_BYTES);
        ScopedPinnedBuffer buf1(CHUNK_BYTES);
        ScopedHipStream stream;

        void* staging[2] = { buf0.ptr, buf1.ptr };
        hipEvent_t events[2];
        check_hip(hipEventCreate(&events[0]), "hipEventCreate 0 failed");
        check_hip(hipEventCreate(&events[1]), "hipEventCreate 1 failed");

        uint8_t* dst_ptr = static_cast<uint8_t*>(d_weights_);

        size_t offset = 0;
        int idx = 0;
        while (offset < weight_bytes) {
            size_t copy_size = std::min(CHUNK_BYTES, weight_bytes - offset);
            int cur = idx & 1;

            // 前回同じバッファで行ったDMA転送が完了しているのを待つ
            if (idx >= 2) {
                check_hip(hipEventSynchronize(events[cur]), "hipEventSynchronize failed");
            }

            const bool can_direct =
                (wf.direct_fd >= 0) &&
                ((offset & (DIRECT_ALIGN - 1)) == 0) &&
                ((copy_size & (DIRECT_ALIGN - 1)) == 0) &&
                ((reinterpret_cast<uintptr_t>(staging[cur]) & (DIRECT_ALIGN - 1)) == 0);

            bool ok = false;
            if (can_direct) {
                int err = 0;
                ok = pread_all(wf.direct_fd, staging[cur], copy_size, offset, &err);
                if (ok) {
                    used_direct = true;
                } else {
                    // Kernel/driver may reject O_DIRECT into GPU-pinned memory (e.g. EFAULT/EINVAL);
                    // transparently fall back to sequential pread + DONTNEED.
                    wf.disable_direct();
                }
            }
            if (!ok) {
                int err = 0;
                if (!pread_all(wf.fd, staging[cur], copy_size, offset, &err)) {
                    throw std::runtime_error(
                        "pread failed for weight file at offset " + std::to_string(offset) +
                        " (errno=" + std::to_string(err) + ")");
                }
                (void)::posix_fadvise(wf.fd, static_cast<off_t>(offset), static_cast<off_t>(copy_size), POSIX_FADV_DONTNEED);
            }

            check_hip(
                hipMemcpyAsync(dst_ptr + offset, staging[cur], copy_size, hipMemcpyHostToDevice, stream.stream),
                "hipMemcpyAsync failed"
            );
            check_hip(hipEventRecord(events[cur], stream.stream), "hipEventRecord failed");

            offset += copy_size;
            ++idx;
        }

        check_hip(hipStreamSynchronize(stream.stream), "hipStreamSynchronize failed after weight upload");
        (void)hipEventDestroy(events[0]);
        (void)hipEventDestroy(events[1]);
    } catch (...) {
        unload();
        throw;
    }

    auto t_end = std::chrono::steady_clock::now();
    std::chrono::duration<double, std::milli> elapsed_ms = t_end - t_start;
    last_load_ms_ = elapsed_ms.count();
    double gib = static_cast<double>(total_bytes_) / (1024.0 * 1024.0 * 1024.0);
    last_transfer_gb_s_ = gib / (last_load_ms_ / 1000.0);
    std::fprintf(
        stderr,
        "[ModelWeights] Loaded %.2f GiB in %.2f s (%.2f GiB/s, mode=%s)\n",
        gib,
        last_load_ms_ / 1000.0,
        last_transfer_gb_s_,
        used_direct ? "O_DIRECT" : "pread"
    );
}

} // namespace runtime
} // namespace arkuna
