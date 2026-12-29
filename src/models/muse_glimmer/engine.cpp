#include "arkuna/models/muse_glimmer/engine.hpp"
#include "arkuna/kernels/dflash2_aux.hpp"
#include "arkuna/kernels/wmma_gemm.hpp"
#include "arkuna/kernels/sampling.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace arkuna {
namespace models {
namespace muse_glimmer {

using namespace arkuna::kernels;

MuseGlimmerEngine::~MuseGlimmerEngine() {
    destroy();
}

const void* MuseGlimmerEngine::weight_ptr(const weights::TensorSpan& span) const noexcept {
    return weights_.get<void>(span);
}

void MuseGlimmerEngine::parse_runtime_spans(
    const arkuna::weights::ArkunaBinHeader& hdr,
    const void* inline_table_bytes)
{
    span_token_embd_ = weights::TOKEN_EMBD;
    span_output_norm_ = weights::OUTPUT_NORM;
    span_lm_head_ = weights::LM_HEAD;
    layer_spans_ = weights::LAYERS;

    if ((hdr.flags & arkuna::weights::WEIGHTS_FLAG_INLINE_SPANS) != 0) {
        const size_t table_bytes = static_cast<size_t>(weights::TENSOR_COUNT) * sizeof(weights::TensorSpan);
        if (inline_table_bytes == nullptr ||
            hdr.tensor_count != weights::TENSOR_COUNT ||
            hdr.total_bytes < sizeof(arkuna::weights::ArkunaBinHeader) + table_bytes) {
            throw std::runtime_error("MuseGlimmerEngine: invalid inline TensorSpan table in .r9700bin");
        }
        const auto* sp = static_cast<const weights::TensorSpan*>(inline_table_bytes);
        auto chk = [&](const weights::TensorSpan& s) -> weights::TensorSpan {
            if (s.n_bytes == 0 || (s.offset & 255ULL) != 0 || s.offset + s.n_bytes > hdr.total_bytes) {
                throw std::runtime_error("MuseGlimmerEngine: out-of-bounds or unaligned inline TensorSpan");
            }
            return s;
        };
        span_token_embd_ = chk(sp[0]);
        span_output_norm_ = chk(sp[1]);
        span_lm_head_ = chk(sp[2]);
        for (size_t l = 0; l < config::NUM_HIDDEN_LAYERS; ++l) {
            const size_t b = 3 + l * 12;
            auto& lw = layer_spans_[l];
            lw.input_layernorm          = chk(sp[b + 0]);
            lw.post_attention_layernorm = chk(sp[b + 1]);
            lw.pre_feedforward_layernorm  = chk(sp[b + 2]);
            lw.post_feedforward_layernorm = chk(sp[b + 3]);
            lw.q_proj         = chk(sp[b + 4]);
            lw.k_proj         = chk(sp[b + 5]);
            lw.v_proj         = chk(sp[b + 6]);
            lw.o_proj         = chk(sp[b + 7]);
            lw.attn_gate_proj = chk(sp[b + 8]);
            lw.mlp_gate_proj  = chk(sp[b + 9]);
            lw.mlp_up_proj    = chk(sp[b + 10]);
            lw.mlp_down_proj  = chk(sp[b + 11]);
        }
    }

    constexpr uint32_t T_3B_G128 = static_cast<uint32_t>(arkuna::weights::TensorType::ARKUNA_3B_WPERM_G128);
    constexpr uint32_t T_3B_G32  = static_cast<uint32_t>(arkuna::weights::TensorType::ARKUNA_3B_WPERM_G32);
    for (size_t l = 0; l < config::NUM_HIDDEN_LAYERS; ++l) {
        const uint32_t tg = layer_spans_[l].mlp_gate_proj.type_id;
        const uint32_t tu = layer_spans_[l].mlp_up_proj.type_id;
        const uint32_t td = layer_spans_[l].mlp_down_proj.type_id;
        const bool g3 = (tg == T_3B_G128 || tg == T_3B_G32);
        const bool u3 = (tu == T_3B_G128 || tu == T_3B_G32);
        const bool d3 = (td == T_3B_G128 || td == T_3B_G32);
        if (g3 != u3 || g3 != d3 || (g3 && tg != tu)) {
            throw std::runtime_error("MuseGlimmerEngine: inconsistent 3-bit MLP tensor types in layer " + std::to_string(l));
        }
        mlp_is_3bit_[l]  = g3;
        mlp_gate_g32_[l] = (tg == T_3B_G32);
        mlp_down_g32_[l] = (td == T_3B_G32);
        mlp_rot128_[l]   = g3 && (hdr.rotation_dim == 128u);
    }
}

namespace {

constexpr uint64_t TP2_SEQ_STRIDE = 107ULL; // odd stride alternates ping-pong slot across step boundaries
constexpr uint64_t TP2_LOGIT_CALL_OFFSET = 106ULL;
constexpr size_t TP2_LOGIT_GATHER_BLKS = 64ULL;

inline size_t align_up_256(size_t n) noexcept {
    return (n + 255ULL) & ~255ULL;
}

inline void enable_peer_access_clean(int src_dev, int dst_dev) {
    ARKUNA_HIP_CHECK(hipSetDevice(src_dev));
    hipError_t perr = hipDeviceEnablePeerAccess(dst_dev, 0);
    if (perr == hipErrorPeerAccessAlreadyEnabled) {
        (void)hipGetLastError();
    } else {
        ARKUNA_HIP_CHECK(perr);
    }
}

struct ScopedMmapFile {
    int fd = -1;
    void* addr = nullptr;
    size_t size = 0;

    explicit ScopedMmapFile(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error("MuseGlimmerEngine TP=2: failed to open " + path);
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            ::close(fd);
            fd = -1;
            throw std::runtime_error("MuseGlimmerEngine TP=2: failed to stat " + path);
        }
        size = static_cast<size_t>(st.st_size);
        addr = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (addr == MAP_FAILED) {
            addr = nullptr;
            ::close(fd);
            fd = -1;
            throw std::runtime_error("MuseGlimmerEngine TP=2: failed to mmap " + path);
        }
    }

    ~ScopedMmapFile() {
        if (addr != nullptr) ::munmap(addr, size);
        if (fd >= 0) ::close(fd);
    }

    ScopedMmapFile(const ScopedMmapFile&) = delete;
    ScopedMmapFile& operator=(const ScopedMmapFile&) = delete;
};

} // namespace

void MuseGlimmerEngine::set_tp_devices(const std::vector<int>& device_ids) {
    if (initialized_) {
        throw std::runtime_error("MuseGlimmerEngine::set_tp_devices must be called before init()");
    }
    if (device_ids.size() == 2) {
        if (device_ids[0] == device_ids[1]) {
            throw std::invalid_argument("MuseGlimmerEngine::set_tp_devices requires two distinct GPUs");
        }
        tp_devices_ = device_ids;
        tp_size_ = 2;
    } else if (device_ids.size() == 1) {
        tp_devices_ = device_ids;
        tp_size_ = 1;
    } else {
        throw std::invalid_argument("MuseGlimmerEngine::set_tp_devices supports 1 or 2 GPUs");
    }
}

MuseTp2P2PDesc MuseGlimmerEngine::make_p2p_desc(int rank) const noexcept {
    const int peer = 1 - rank;
    MuseTp2P2PDesc d{};
    d.peer_inbox[0] = tp_[peer].d_p2p_inbox[0];
    d.peer_inbox[1] = tp_[peer].d_p2p_inbox[1];
    d.peer_flags[0] = tp_[peer].d_p2p_flags[0];
    d.peer_flags[1] = tp_[peer].d_p2p_flags[1];
    d.peer_pos0[0] = tp_[peer].d_p2p_pos0[0];
    d.peer_pos0[1] = tp_[peer].d_p2p_pos0[1];
    d.my_inbox[0] = tp_[rank].d_p2p_inbox[0];
    d.my_inbox[1] = tp_[rank].d_p2p_inbox[1];
    d.my_flags[0] = tp_[rank].d_p2p_flags[0];
    d.my_flags[1] = tp_[rank].d_p2p_flags[1];
    d.my_pos0[0] = tp_[rank].d_p2p_pos0[0];
    d.my_pos0[1] = tp_[rank].d_p2p_pos0[1];
    d.d_seq_base = tp_[rank].d_p2p_seq;
    return d;
}

void MuseGlimmerEngine::init_tp2(const std::string& bin_path, int32_t max_seq_len) {
    bin_path_ = bin_path;
    device_id_ = tp_devices_[0];
    max_seq_len_ = std::max<int32_t>(max_seq_len, 256);
    swa_capacity_ = std::min<int32_t>(
        max_seq_len_,
        static_cast<int32_t>(config::SLIDING_WINDOW) + MAX_BATCH);

    // 1. Validate both GPUs (>= 16 GiB; never touch integrated GPU 2) and enable P2P
    int dev_count = 0;
    ARKUNA_HIP_CHECK(hipGetDeviceCount(&dev_count));
    for (int r = 0; r < 2; ++r) {
        const int dev = tp_devices_[r];
        if (dev < 0 || dev >= dev_count) {
            throw std::invalid_argument("MuseGlimmerEngine TP=2: invalid GPU ordinal " + std::to_string(dev));
        }
        hipDeviceProp_t prop{};
        ARKUNA_HIP_CHECK(hipGetDeviceProperties(&prop, dev));
        if (prop.totalGlobalMem < (16ULL << 30)) {
            throw std::runtime_error(
                "MuseGlimmerEngine TP=2: GPU " + std::to_string(dev) +
                " has < 16 GiB VRAM (" + std::string(prop.name) + ")");
        }
        tp_[r].device_id = dev;
    }
    int can01 = 0, can10 = 0;
    ARKUNA_HIP_CHECK(hipDeviceCanAccessPeer(&can01, tp_[0].device_id, tp_[1].device_id));
    ARKUNA_HIP_CHECK(hipDeviceCanAccessPeer(&can10, tp_[1].device_id, tp_[0].device_id));
    if (!can01 || !can10) {
        throw std::runtime_error("MuseGlimmerEngine TP=2: peer access not supported between selected GPUs");
    }
    enable_peer_access_clean(tp_[0].device_id, tp_[1].device_id);
    enable_peer_access_clean(tp_[1].device_id, tp_[0].device_id);

    // Parse runtime env toggles
    const char* lm_env = std::getenv("ARKUNA_MUSE_LM_HEAD_QUANT");
    const std::string mode_str = (lm_env != nullptr) ? std::string(lm_env) : std::string("rocmfp4");
    const char* wperm_env = std::getenv("ARKUNA_MUSE_WPERM");
    wperm_enabled_ = (wperm_env == nullptr) || (std::atoi(wperm_env) != 0);
    const char* adap_env = std::getenv("ARKUNA_MUSE_ADAPTIVE_D");
    adaptive_d_enabled_ = (adap_env == nullptr) || (std::atoi(adap_env) != 0);
    const char* fmlp_env = std::getenv("ARKUNA_MUSE_FUSED_MLP");
    fused_mlp_enabled_ = (fmlp_env == nullptr) || (std::atoi(fmlp_env) != 0);
    const char* fattn_env = std::getenv("ARKUNA_MUSE_FUSED_ATTN");
    fused_attn_enabled_ = (fattn_env == nullptr) || (std::atoi(fattn_env) != 0);
    const char* kv_fp8_env = std::getenv("ARKUNA_MUSE_KV_FP8");
    full_kv_fp8_ = (kv_fp8_env == nullptr) || (std::atoi(kv_fp8_env) != 0);

    // 2. mmap .r9700bin on host and validate header strictly
    ScopedMmapFile mf(bin_path);
    if (mf.size < sizeof(arkuna::weights::ArkunaBinHeader)) {
        throw std::runtime_error("MuseGlimmerEngine TP=2: weight file too small");
    }
    arkuna::weights::ArkunaBinHeader header{};
    std::memcpy(&header, mf.addr, sizeof(header));
    const bool has_inline_spans = (header.flags & arkuna::weights::WEIGHTS_FLAG_INLINE_SPANS) != 0;
    if (std::memcmp(header.magic, "ARKN9700", 8) != 0 ||
        header.version != arkuna::weights::WEIGHTS_FORMAT_VERSION ||
        header.alignment != arkuna::weights::WEIGHTS_ALIGNMENT ||
        header.tensor_count != weights::TENSOR_COUNT ||
        header.total_bytes != mf.size ||
        (!has_inline_spans && header.total_bytes != weights::TOTAL_BYTES)) {
        throw std::runtime_error("MuseGlimmerEngine TP=2: invalid or mismatched .r9700bin header");
    }
    const uint8_t* file_base = static_cast<const uint8_t*>(mf.addr);
    parse_runtime_spans(header, file_base + sizeof(header));

    constexpr size_t H = config::HIDDEN_SIZE;
    constexpr size_t Q_LOC = config::Q_DIM / 2;
    constexpr size_t KV_LOC = config::KV_DIM / 2;
    constexpr size_t I_LOC = config::INTERMEDIATE_SIZE / 2;
    constexpr size_t V_HALF = config::VOCAB_SIZE / 2;
    constexpr size_t H_B = H / 32;
    constexpr size_t Q_LOC_B = Q_LOC / 32;
    constexpr size_t I_LOC_B = I_LOC / 32;
    constexpr size_t FP4_BLK = sizeof(BlockRoCmFP4Fast); // 17

    // Compute exact compact shard blob size per rank
    size_t shard_blob_bytes = align_up_256(span_output_norm_.n_bytes);
    for (int32_t l = 0; l < static_cast<int32_t>(config::NUM_HIDDEN_LAYERS); ++l) {
        const auto& lw = layer_spans_[l];
        shard_blob_bytes += align_up_256(lw.input_layernorm.n_bytes);
        shard_blob_bytes += align_up_256(lw.post_attention_layernorm.n_bytes);
        shard_blob_bytes += align_up_256(lw.pre_feedforward_layernorm.n_bytes);
        shard_blob_bytes += align_up_256(lw.post_feedforward_layernorm.n_bytes);
        shard_blob_bytes += align_up_256(lw.q_proj.n_bytes / 2);
        shard_blob_bytes += align_up_256(lw.k_proj.n_bytes / 2);
        shard_blob_bytes += align_up_256(lw.v_proj.n_bytes / 2);
        shard_blob_bytes += align_up_256(lw.o_proj.n_bytes / 2);
        shard_blob_bytes += align_up_256(lw.attn_gate_proj.n_bytes / 2);
        shard_blob_bytes += align_up_256(lw.mlp_gate_proj.n_bytes / 2);
        shard_blob_bytes += align_up_256(lw.mlp_up_proj.n_bytes / 2);
        shard_blob_bytes += align_up_256(lw.mlp_down_proj.n_bytes / 2);
    }

    // Create streams and allocate low-peak shard buffers (host pinned staging 64 MiB)
    constexpr size_t STAGE_BYTES = 64ULL * 1024ULL * 1024ULL;
    void* h_stage = nullptr;
    ARKUNA_HIP_CHECK(hipHostMalloc(&h_stage, STAGE_BYTES));

    auto init_rank_weights = [&](int r) {
        auto& rs = tp_[r];
        ARKUNA_HIP_CHECK(hipSetDevice(rs.device_id));
        ARKUNA_HIP_CHECK(hipStreamCreateWithFlags(&rs.stream, hipStreamNonBlocking));
        ARKUNA_HIP_CHECK(hipMalloc(&rs.d_shard_blob, shard_blob_bytes));
        rs.shard_blob_bytes = shard_blob_bytes;

        constexpr size_t MAX_SHARD_TENSOR = I_LOC * H_B * FP4_BLK; // 35.3 MiB
        constexpr size_t LM_CHUNK_ROWS = 4096ULL;
        constexpr size_t LM_CHUNK_BF16 = LM_CHUNK_ROWS * H * sizeof(uint16_t); // 52 MiB
        const size_t tmp_bytes = std::max(MAX_SHARD_TENSOR, LM_CHUNK_BF16);
        uint8_t* d_tmp = nullptr;
        ARKUNA_HIP_CHECK(hipMalloc(&d_tmp, tmp_bytes));

        size_t cur_off = 0;
        auto alloc_slot = [&](size_t nbytes) -> uint8_t* {
            uint8_t* p = rs.d_shard_blob + cur_off;
            cur_off += align_up_256(nbytes);
            return p;
        };
        auto upload_raw = [&](uint8_t* dst, const void* src, size_t nbytes) {
            const uint8_t* s = static_cast<const uint8_t*>(src);
            for (size_t off = 0; off < nbytes; off += STAGE_BYTES) {
                const size_t n = std::min(STAGE_BYTES, nbytes - off);
                std::memcpy(h_stage, s + off, n);
                ARKUNA_HIP_CHECK(hipMemcpyAsync(dst + off, h_stage, n, hipMemcpyHostToDevice, rs.stream));
                ARKUNA_HIP_CHECK(hipStreamSynchronize(rs.stream));
            }
        };
        auto upload_col_par = [&](const weights::TensorSpan& span, int32_t M_local, int32_t K_local) -> const void* {
            constexpr uint32_t T_3B_G128 = static_cast<uint32_t>(arkuna::weights::TensorType::ARKUNA_3B_WPERM_G128);
            constexpr uint32_t T_3B_G32  = static_cast<uint32_t>(arkuna::weights::TensorType::ARKUNA_3B_WPERM_G32);
            const bool is_3b = (span.type_id == T_3B_G128 || span.type_id == T_3B_G32);
            const size_t nbytes = span.n_bytes / 2;
            uint8_t* dst = alloc_slot(nbytes);
            const uint8_t* src = file_base + span.offset + static_cast<size_t>(r) * nbytes;
            if (!is_3b && wperm_enabled_) {
                upload_raw(d_tmp, src, nbytes);
                launch_rocmfp4_preshuffle_wperm(d_tmp, dst, M_local, K_local, rs.stream);
                ARKUNA_HIP_CHECK(hipStreamSynchronize(rs.stream));
            } else {
                upload_raw(dst, src, nbytes);
            }
            return dst;
        };
        auto upload_row_par = [&](const weights::TensorSpan& span, int32_t M_local, int32_t K_local) -> const void* {
            constexpr uint32_t T_3B_G128 = static_cast<uint32_t>(arkuna::weights::TensorType::ARKUNA_3B_WPERM_G128);
            constexpr uint32_t T_3B_G32  = static_cast<uint32_t>(arkuna::weights::TensorType::ARKUNA_3B_WPERM_G32);
            if (span.type_id == T_3B_G128 || span.type_id == T_3B_G32) {
                const size_t tile_b = (span.type_id == T_3B_G32) ? ARKUNA_3B_TILE_BYTES_G32 : ARKUNA_3B_TILE_BYTES_G128;
                const size_t dst_pitch = static_cast<size_t>(K_local / 128) * tile_b;
                const size_t src_pitch = dst_pitch * 2;
                const int32_t n_tiles_m = M_local / 16;
                const size_t nbytes = static_cast<size_t>(n_tiles_m) * dst_pitch;
                uint8_t* dst = alloc_slot(nbytes);
                const uint8_t* src_base = file_base + span.offset + static_cast<size_t>(r) * dst_pitch;
                uint8_t* stage_u8 = static_cast<uint8_t*>(h_stage);
                for (int32_t mt = 0; mt < n_tiles_m; ++mt) {
                    std::memcpy(stage_u8 + static_cast<size_t>(mt) * dst_pitch,
                                src_base + static_cast<size_t>(mt) * src_pitch, dst_pitch);
                }
                ARKUNA_HIP_CHECK(hipMemcpyAsync(dst, stage_u8, nbytes, hipMemcpyHostToDevice, rs.stream));
                ARKUNA_HIP_CHECK(hipStreamSynchronize(rs.stream));
                return dst;
            }
            const size_t src_pitch = static_cast<size_t>(K_local * 2 / 32) * FP4_BLK;
            const size_t dst_pitch = static_cast<size_t>(K_local / 32) * FP4_BLK;
            const size_t nbytes = static_cast<size_t>(M_local) * dst_pitch;
            uint8_t* dst = alloc_slot(nbytes);
            const uint8_t* src_base = file_base + span.offset + static_cast<size_t>(r) * dst_pitch;
            uint8_t* stage_u8 = static_cast<uint8_t*>(h_stage);
            for (int32_t m = 0; m < M_local; ++m) {
                std::memcpy(stage_u8 + static_cast<size_t>(m) * dst_pitch,
                            src_base + static_cast<size_t>(m) * src_pitch, dst_pitch);
            }
            if (wperm_enabled_) {
                ARKUNA_HIP_CHECK(hipMemcpyAsync(d_tmp, stage_u8, nbytes, hipMemcpyHostToDevice, rs.stream));
                launch_rocmfp4_preshuffle_wperm(d_tmp, dst, M_local, K_local, rs.stream);
                ARKUNA_HIP_CHECK(hipStreamSynchronize(rs.stream));
            } else {
                ARKUNA_HIP_CHECK(hipMemcpyAsync(dst, stage_u8, nbytes, hipMemcpyHostToDevice, rs.stream));
                ARKUNA_HIP_CHECK(hipStreamSynchronize(rs.stream));
            }
            return dst;
        };

        // Rank 0 ONLY: upload full BF16 TOKEN_EMBD (2.505 GiB)
        if (r == 0) {
            ARKUNA_HIP_CHECK(hipMalloc(&d_tp_token_embd_, span_token_embd_.n_bytes));
            upload_raw(reinterpret_cast<uint8_t*>(d_tp_token_embd_),
                       file_base + span_token_embd_.offset, span_token_embd_.n_bytes);
        }

        // OUTPUT_NORM (FP32)
        {
            uint8_t* dst = alloc_slot(span_output_norm_.n_bytes);
            upload_raw(dst, file_base + span_output_norm_.offset, span_output_norm_.n_bytes);
            rs.d_output_norm = reinterpret_cast<const float*>(dst);
        }

        // 52 layers sharded weights + replicated 1D FP32 norms
        for (int32_t l = 0; l < static_cast<int32_t>(config::NUM_HIDDEN_LAYERS); ++l) {
            const auto& lw = layer_spans_[l];
            auto& dst_l = rs.layers[l];
            auto up_norm = [&](const weights::TensorSpan& sp) -> const float* {
                uint8_t* p = alloc_slot(sp.n_bytes);
                upload_raw(p, file_base + sp.offset, sp.n_bytes);
                return reinterpret_cast<const float*>(p);
            };
            dst_l.input_layernorm = up_norm(lw.input_layernorm);
            dst_l.post_attention_layernorm = up_norm(lw.post_attention_layernorm);
            dst_l.pre_feedforward_layernorm = up_norm(lw.pre_feedforward_layernorm);
            dst_l.post_feedforward_layernorm = up_norm(lw.post_feedforward_layernorm);

            dst_l.q_proj = upload_col_par(lw.q_proj, static_cast<int32_t>(Q_LOC), static_cast<int32_t>(H));
            dst_l.k_proj = upload_col_par(lw.k_proj, static_cast<int32_t>(KV_LOC), static_cast<int32_t>(H));
            dst_l.v_proj = upload_col_par(lw.v_proj, static_cast<int32_t>(KV_LOC), static_cast<int32_t>(H));
            dst_l.o_proj = upload_row_par(lw.o_proj, static_cast<int32_t>(H), static_cast<int32_t>(Q_LOC));
            dst_l.attn_gate_proj = upload_col_par(lw.attn_gate_proj, static_cast<int32_t>(Q_LOC), static_cast<int32_t>(H));
            dst_l.mlp_gate_proj = upload_col_par(lw.mlp_gate_proj, static_cast<int32_t>(I_LOC), static_cast<int32_t>(H));
            dst_l.mlp_up_proj = upload_col_par(lw.mlp_up_proj, static_cast<int32_t>(I_LOC), static_cast<int32_t>(H));
            dst_l.mlp_down_proj = upload_row_par(lw.mlp_down_proj, static_cast<int32_t>(H), static_cast<int32_t>(I_LOC));
        }

        // Vocab-parallel LM_HEAD shard [101024, 6656] quantized in 4096-row streaming chunks (low peak VRAM)
        const size_t lm_half_bf16_bytes = span_lm_head_.n_bytes / 2;
        const uint8_t* lm_src_base = file_base + span_lm_head_.offset + static_cast<size_t>(r) * lm_half_bf16_bytes;
        if (mode_str == "q8_0" || mode_str == "q8") {
            lm_head_mode_ = 1;
            const size_t q_bytes = V_HALF * H_B * sizeof(BlockQ8_0);
            ARKUNA_HIP_CHECK(hipMalloc(&rs.d_lm_head_shard, q_bytes));
            for (size_t row = 0; row < V_HALF; row += LM_CHUNK_ROWS) {
                const size_t rows = std::min(LM_CHUNK_ROWS, V_HALF - row);
                const size_t src_bytes = rows * H * sizeof(uint16_t);
                std::memcpy(h_stage, lm_src_base + row * H * sizeof(uint16_t), src_bytes);
                ARKUNA_HIP_CHECK(hipMemcpyAsync(d_tmp, h_stage, src_bytes, hipMemcpyHostToDevice, rs.stream));
                auto* dst_chunk = static_cast<uint8_t*>(rs.d_lm_head_shard) + row * H_B * sizeof(BlockQ8_0);
                kernels::wmma::launch_dspark_quantize_bf16_to_q8_0(
                    reinterpret_cast<const uint16_t*>(d_tmp), dst_chunk,
                    static_cast<int32_t>(rows), static_cast<int32_t>(H), rs.stream);
                ARKUNA_HIP_CHECK(hipStreamSynchronize(rs.stream));
            }
        } else if (mode_str == "rocmfp4" || mode_str == "fp4") {
            lm_head_mode_ = 2;
            const size_t q_bytes = V_HALF * H_B * FP4_BLK;
            ARKUNA_HIP_CHECK(hipMalloc(&rs.d_lm_head_shard, q_bytes));
            if (wperm_enabled_) {
                uint8_t* d_lm_v1 = nullptr;
                ARKUNA_HIP_CHECK(hipMalloc(&d_lm_v1, q_bytes));
                for (size_t row = 0; row < V_HALF; row += LM_CHUNK_ROWS) {
                    const size_t rows = std::min(LM_CHUNK_ROWS, V_HALF - row);
                    const size_t src_bytes = rows * H * sizeof(uint16_t);
                    std::memcpy(h_stage, lm_src_base + row * H * sizeof(uint16_t), src_bytes);
                    ARKUNA_HIP_CHECK(hipMemcpyAsync(d_tmp, h_stage, src_bytes, hipMemcpyHostToDevice, rs.stream));
                    auto* dst_chunk = d_lm_v1 + row * H_B * FP4_BLK;
                    kernels::wmma::launch_dspark_quantize_bf16_to_rocmfp4(
                        reinterpret_cast<const uint16_t*>(d_tmp), dst_chunk,
                        static_cast<int32_t>(rows), static_cast<int32_t>(H), rs.stream);
                    ARKUNA_HIP_CHECK(hipStreamSynchronize(rs.stream));
                }
                launch_rocmfp4_preshuffle_wperm(
                    d_lm_v1, rs.d_lm_head_shard, static_cast<int32_t>(V_HALF), static_cast<int32_t>(H), rs.stream);
                ARKUNA_HIP_CHECK(hipStreamSynchronize(rs.stream));
                ARKUNA_HIP_CHECK(hipFree(d_lm_v1));
            } else {
                for (size_t row = 0; row < V_HALF; row += LM_CHUNK_ROWS) {
                    const size_t rows = std::min(LM_CHUNK_ROWS, V_HALF - row);
                    const size_t src_bytes = rows * H * sizeof(uint16_t);
                    std::memcpy(h_stage, lm_src_base + row * H * sizeof(uint16_t), src_bytes);
                    ARKUNA_HIP_CHECK(hipMemcpyAsync(d_tmp, h_stage, src_bytes, hipMemcpyHostToDevice, rs.stream));
                    auto* dst_chunk = static_cast<uint8_t*>(rs.d_lm_head_shard) + row * H_B * FP4_BLK;
                    kernels::wmma::launch_dspark_quantize_bf16_to_rocmfp4(
                        reinterpret_cast<const uint16_t*>(d_tmp), dst_chunk,
                        static_cast<int32_t>(rows), static_cast<int32_t>(H), rs.stream);
                    ARKUNA_HIP_CHECK(hipStreamSynchronize(rs.stream));
                }
            }
        } else {
            lm_head_mode_ = 0;
            ARKUNA_HIP_CHECK(hipMalloc(&rs.d_lm_head_shard, lm_half_bf16_bytes));
            upload_raw(static_cast<uint8_t*>(rs.d_lm_head_shard), lm_src_base, lm_half_bf16_bytes);
        }

        ARKUNA_HIP_CHECK(hipFree(d_tmp));
    };

    try {
        init_rank_weights(0);
        init_rank_weights(1);
    } catch (...) {
        (void)hipHostFree(h_stage);
        destroy_tp2();
        throw;
    }
    (void)hipHostFree(h_stage);

    // 3. Allocate half-sized KV caches (SWA FP16 + Full Native FP8 or FP16), sharded scratch buffers, and finegrained P2P inboxes
    constexpr size_t N_KV_LOC = config::NUM_KEY_VALUE_HEADS / 2; // 1
    swa_kv_elems_ = config::NUM_SWA_LAYERS * static_cast<size_t>(swa_capacity_) * KV_LOC;
    full_kv_elems_ = config::NUM_FULL_LAYERS * static_cast<size_t>(max_seq_len_) * KV_LOC;
    full_scale_elems_ = config::NUM_FULL_LAYERS * static_cast<size_t>(max_seq_len_) * N_KV_LOC;

    for (int r = 0; r < 2; ++r) {
        auto& rs = tp_[r];
        ARKUNA_HIP_CHECK(hipSetDevice(rs.device_id));
        ARKUNA_HIP_CHECK(hipMalloc(&rs.d_k_swa, swa_kv_elems_ * sizeof(__half)));
        ARKUNA_HIP_CHECK(hipMalloc(&rs.d_v_swa, swa_kv_elems_ * sizeof(__half)));
        if (full_kv_fp8_) {
            ARKUNA_HIP_CHECK(hipMalloc(&rs.d_k_full_fp8, full_kv_elems_ * sizeof(uint8_t)));
            ARKUNA_HIP_CHECK(hipMalloc(&rs.d_v_full_fp8, full_kv_elems_ * sizeof(uint8_t)));
            ARKUNA_HIP_CHECK(hipMalloc(&rs.d_kv_full_scale, full_scale_elems_ * sizeof(float2)));
        } else {
            ARKUNA_HIP_CHECK(hipMalloc(&rs.d_k_full, full_kv_elems_ * sizeof(__half)));
            ARKUNA_HIP_CHECK(hipMalloc(&rs.d_v_full, full_kv_elems_ * sizeof(__half)));
        }

        ARKUNA_HIP_CHECK(hipMalloc(&rs.d_x, MAX_BATCH * H * sizeof(float)));
        ARKUNA_HIP_CHECK(hipMalloc(&rs.d_norm_out, MAX_BATCH * H * sizeof(float)));
        ARKUNA_HIP_CHECK(hipMalloc(&rs.d_x_q8, MAX_BATCH * H_B * sizeof(BlockQ8)));

        ARKUNA_HIP_CHECK(hipMalloc(&rs.d_q, MAX_BATCH * Q_LOC * sizeof(float)));
        ARKUNA_HIP_CHECK(hipMalloc(&rs.d_k, MAX_BATCH * KV_LOC * sizeof(float)));
        ARKUNA_HIP_CHECK(hipMalloc(&rs.d_v, MAX_BATCH * KV_LOC * sizeof(float)));
        ARKUNA_HIP_CHECK(hipMalloc(&rs.d_attn_gate, MAX_BATCH * Q_LOC * sizeof(float)));
        ARKUNA_HIP_CHECK(hipMalloc(&rs.d_attn_q8, MAX_BATCH * Q_LOC_B * sizeof(BlockQ8)));
        ARKUNA_HIP_CHECK(hipMalloc(&rs.d_attn_out, MAX_BATCH * H * sizeof(float)));

        ARKUNA_HIP_CHECK(hipMalloc(&rs.d_mlp_gate, MAX_BATCH * I_LOC * sizeof(float)));
        ARKUNA_HIP_CHECK(hipMalloc(&rs.d_mlp_up, MAX_BATCH * I_LOC * sizeof(float)));
        ARKUNA_HIP_CHECK(hipMalloc(&rs.d_mlp_q8, MAX_BATCH * I_LOC_B * sizeof(BlockQ8)));
        ARKUNA_HIP_CHECK(hipMalloc(&rs.d_mlp_out, MAX_BATCH * H * sizeof(float)));

        ARKUNA_HIP_CHECK(hipMalloc(&rs.d_logits_half, MAX_VERIFY_BATCH * V_HALF * sizeof(float)));
        ARKUNA_HIP_CHECK(hipMalloc(
            &rs.d_topk_chunks,
            static_cast<size_t>(MAX_VERIFY_BATCH) * MUSE_TP2_TOPK_CHUNKS * MUSE_TP2_TOPK_MAX_K * sizeof(MuseTp2TopKEntry)));
        ARKUNA_HIP_CHECK(hipMalloc(&rs.d_pos0, sizeof(int32_t)));
        ARKUNA_HIP_CHECK(hipMemset(rs.d_pos0, 0, sizeof(int32_t)));

        for (int s = 0; s < 2; ++s) {
            ARKUNA_HIP_CHECK(hipExtMallocWithFlags(
                &rs.d_p2p_inbox[s], MAX_BATCH * H * sizeof(float), hipDeviceMallocFinegrained));
            ARKUNA_HIP_CHECK(hipExtMallocWithFlags(
                reinterpret_cast<void**>(&rs.d_p2p_flags[s]), MAX_BATCH * sizeof(uint64_t), hipDeviceMallocFinegrained));
            ARKUNA_HIP_CHECK(hipExtMallocWithFlags(
                reinterpret_cast<void**>(&rs.d_p2p_pos0[s]), sizeof(int32_t), hipDeviceMallocFinegrained));
            ARKUNA_HIP_CHECK(hipMemset(rs.d_p2p_flags[s], 0, MAX_BATCH * sizeof(uint64_t)));
            ARKUNA_HIP_CHECK(hipMemset(rs.d_p2p_pos0[s], 0, sizeof(int32_t)));
        }
        ARKUNA_HIP_CHECK(hipMalloc(&rs.d_p2p_seq, sizeof(uint64_t)));
        ARKUNA_HIP_CHECK(hipMemset(rs.d_p2p_seq, 0, sizeof(uint64_t)));
    }

    // Rank 0 control/sampling/logits buffers (finegrained d_logits_ for peer posted-writes)
    ARKUNA_HIP_CHECK(hipSetDevice(tp_[0].device_id));
    stream_ = tp_[0].stream;
    d_pos0_ = tp_[0].d_pos0;
    ARKUNA_HIP_CHECK(hipExtMallocWithFlags(
        reinterpret_cast<void**>(&d_logits_), MAX_VERIFY_BATCH * config::VOCAB_SIZE * sizeof(float),
        hipDeviceMallocFinegrained));
    ARKUNA_HIP_CHECK(hipExtMallocWithFlags(
        reinterpret_cast<void**>(&d_tp_logit_flags_), TP2_LOGIT_GATHER_BLKS * sizeof(uint64_t),
        hipDeviceMallocFinegrained));
    ARKUNA_HIP_CHECK(hipMemset(d_tp_logit_flags_, 0, TP2_LOGIT_GATHER_BLKS * sizeof(uint64_t)));
    ARKUNA_HIP_CHECK(hipMalloc(
        &d_topk_merged_,
        static_cast<size_t>(MAX_VERIFY_BATCH) * MUSE_TP2_TOPK_MAX_K * sizeof(MuseTp2TopKEntry)));
    for (int s = 0; s < 2; ++s) {
        ARKUNA_HIP_CHECK(hipExtMallocWithFlags(
            reinterpret_cast<void**>(&d_tp_topk_inbox_[s]),
            static_cast<size_t>(MAX_VERIFY_BATCH) * MUSE_TP2_TOPK_MAX_K * sizeof(MuseTp2TopKEntry),
            hipDeviceMallocFinegrained));
        ARKUNA_HIP_CHECK(hipExtMallocWithFlags(
            reinterpret_cast<void**>(&d_tp_topk_flags_[s]),
            static_cast<size_t>(MAX_VERIFY_BATCH) * sizeof(uint64_t),
            hipDeviceMallocFinegrained));
        ARKUNA_HIP_CHECK(hipMemset(d_tp_topk_flags_[s], 0, static_cast<size_t>(MAX_VERIFY_BATCH) * sizeof(uint64_t)));
    }
    tp2_topk_k_ = compute_tp2_topk_k();
    ARKUNA_HIP_CHECK(hipMalloc(&d_tokens_, MAX_BATCH * sizeof(int32_t)));
    ARKUNA_HIP_CHECK(hipMalloc(&d_sample_tok_, sizeof(int32_t)));
    ARKUNA_HIP_CHECK(hipMalloc(&d_draft_toks_, MAX_VERIFY_BATCH * sizeof(int32_t)));
    ARKUNA_HIP_CHECK(hipMalloc(&d_spec_out_, (MAX_VERIFY_BATCH + 1) * sizeof(int32_t)));
    d_accepted_ = d_spec_out_;
    d_matched_ = d_spec_out_ + MAX_VERIFY_BATCH;
    ARKUNA_HIP_CHECK(hipHostMalloc(
        reinterpret_cast<void**>(&h_pin_spec_),
        (MAX_VERIFY_BATCH + 2) * sizeof(int32_t),
        hipHostMallocNonCoherent));

    // Launch persistent Rank 1 worker thread
    tp_cmd_seq_.store(0, std::memory_order_relaxed);
    tp_done_seq_.store(0, std::memory_order_relaxed);
    tp_sleeping_.store(false, std::memory_order_relaxed);
    tp_worker_err_ = nullptr;
    tp_worker_ = std::thread(&MuseGlimmerEngine::tp2_worker_loop, this);

    initialized_ = true;
    slot_pool_.configure_from_env("MuseGlimmerEngine");
    slot_pool_.clear_logical_slots();
    last_spec_valid_ = false;
    reset_state();

    const char* lm_label = (lm_head_mode_ == 1) ? "q8_0" : ((lm_head_mode_ == 2) ? "rocmfp4" : "bf16");
    const size_t full_bytes_per_gpu = full_kv_fp8_
        ? (full_kv_elems_ * 2 * sizeof(uint8_t) + full_scale_elems_ * sizeof(float2))
        : (full_kv_elems_ * 2 * sizeof(__half));
    const double kv_mib_per_gpu = static_cast<double>(swa_kv_elems_ * 2 * sizeof(__half) + full_bytes_per_gpu) / (1024.0 * 1024.0);
    std::printf("[MuseGlimmerEngine] Initialized Asymmetric TP=2 on GPU %d (Master) + GPU %d (Worker): "
                "max_seq=%d (swa_cap=%d, full_kv=%s, KV=%.1f MiB/GPU, lm_head=%s, wperm=%s)\n",
                tp_[0].device_id, tp_[1].device_id, max_seq_len_, swa_capacity_,
                full_kv_fp8_ ? "fp8_e4m3" : "fp16",
                kv_mib_per_gpu, lm_label, wperm_enabled_ ? "on" : "off");
}

void MuseGlimmerEngine::tp2_worker_loop() {
    try {
        ARKUNA_HIP_CHECK(hipSetDevice(tp_[1].device_id));
        uint64_t seen = 0;
        for (;;) {
            uint64_t target = tp_cmd_seq_.load(std::memory_order_acquire);
            if (target == seen) {
                // Hybrid spin-then-park: ~2 ms pause spin for <0.2us active decode latency, 0% CPU when idle
                int spins = 0;
                while (target == seen && spins < 20000) {
#if defined(__x86_64__) || defined(_M_X64)
                    _mm_pause();
#endif
                    ++spins;
                    target = tp_cmd_seq_.load(std::memory_order_acquire);
                }
                if (target == seen) {
                    std::unique_lock<std::mutex> lk(tp_mtx_);
                    tp_sleeping_.store(true, std::memory_order_seq_cst);
                    tp_cv_.wait(lk, [&]() {
                        return tp_cmd_seq_.load(std::memory_order_seq_cst) != seen;
                    });
                    tp_sleeping_.store(false, std::memory_order_release);
                    target = tp_cmd_seq_.load(std::memory_order_acquire);
                }
            }

            const WorkerCmd cmd = tp_cmd_;
            if (cmd == WorkerCmd::STOP) {
                tp_done_seq_.store(target, std::memory_order_release);
                return;
            } else if (cmd == WorkerCmd::RUN_FORWARD) {
                auto& rs = tp_[1];
                if (!tp_cmd_use_graph_) {
                    run_tp2_rank_forward(1, tp_cmd_B_, tp_cmd_logits_, tp_cmd_topk_only_);
                } else {
                    hipGraphExec_t& exec = rs.graphs[tp_cmd_graph_slot_];
                    if (!exec) {
                        hipGraph_t graph = nullptr;
                        ARKUNA_HIP_CHECK(hipStreamBeginCapture(rs.stream, hipStreamCaptureModeGlobal));
                        run_tp2_rank_forward(1, tp_cmd_B_, tp_cmd_logits_, tp_cmd_topk_only_);
                        ARKUNA_HIP_CHECK(hipStreamEndCapture(rs.stream, &graph));
                        ARKUNA_HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                        ARKUNA_HIP_CHECK(hipGraphDestroy(graph));
                    }
                    ARKUNA_HIP_CHECK(hipGraphLaunch(exec, rs.stream));
                }
            } else if (cmd == WorkerCmd::RUN_DRAFT_TP2) {
                auto& rs = tp_[1];
                if (dflash2_.is_tp2()) {
                    dflash2_.draft_tp2_rank_graph_body(1, tp_cmd_D_, nullptr, nullptr, rs.stream);
                }
            } else if (cmd == WorkerCmd::ALLOC_FORK_ARENA) {
                auto& rs = tp_[1];
                ensure_fork_arena_rank(1, tp_cmd_fork_k_, tp_cmd_fork_delta_);
                rs.h_pin_fork_params[0] = tp_cmd_pos_;
                rs.h_pin_fork_params[1] = 0;
                ARKUNA_HIP_CHECK(hipMemcpyAsync(
                    rs.d_fork_params, rs.h_pin_fork_params, 2 * sizeof(int32_t),
                    hipMemcpyHostToDevice, rs.stream));
                ARKUNA_HIP_CHECK(hipStreamSynchronize(rs.stream));
            } else if (cmd == WorkerCmd::RUN_FORK_FORWARD) {
                auto& rs = tp_[1];
                rs.h_pin_fork_params[1] = tp_cmd_fork_step_;
                ARKUNA_HIP_CHECK(hipMemcpyAsync(
                    rs.d_fork_params + 1, rs.h_pin_fork_params + 1, sizeof(int32_t),
                    hipMemcpyHostToDevice, rs.stream));
                if (!tp_cmd_use_graph_) {
                    run_tp2_rank_forward(1, tp_cmd_B_, tp_cmd_logits_, tp_cmd_topk_only_, /*is_fork=*/true);
                } else {
                    hipGraphExec_t& exec = rs.graphs[tp_cmd_graph_slot_];
                    if (!exec) {
                        hipGraph_t graph = nullptr;
                        ARKUNA_HIP_CHECK(hipStreamBeginCapture(rs.stream, hipStreamCaptureModeGlobal));
                        run_tp2_rank_forward(1, tp_cmd_B_, tp_cmd_logits_, tp_cmd_topk_only_, /*is_fork=*/true);
                        ARKUNA_HIP_CHECK(hipStreamEndCapture(rs.stream, &graph));
                        ARKUNA_HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                        ARKUNA_HIP_CHECK(hipGraphDestroy(graph));
                    }
                    ARKUNA_HIP_CHECK(hipGraphLaunch(exec, rs.stream));
                }
            } else if (cmd == WorkerCmd::COMMIT_FORK) {
                commit_fork_branch_rank(1, tp_cmd_fork_winner_, tp_cmd_fork_len_);
                ARKUNA_HIP_CHECK(hipStreamSynchronize(tp_[1].stream));
            } else if (cmd == WorkerCmd::RESET_STATE) {
                auto& rs = tp_[1];
                ARKUNA_HIP_CHECK(hipMemsetAsync(rs.d_k_swa, 0, swa_kv_elems_ * sizeof(__half), rs.stream));
                ARKUNA_HIP_CHECK(hipMemsetAsync(rs.d_v_swa, 0, swa_kv_elems_ * sizeof(__half), rs.stream));
                if (full_kv_fp8_) {
                    ARKUNA_HIP_CHECK(hipMemsetAsync(rs.d_k_full_fp8, 0, full_kv_elems_ * sizeof(uint8_t), rs.stream));
                    ARKUNA_HIP_CHECK(hipMemsetAsync(rs.d_v_full_fp8, 0, full_kv_elems_ * sizeof(uint8_t), rs.stream));
                    ARKUNA_HIP_CHECK(hipMemsetAsync(rs.d_kv_full_scale, 0, full_scale_elems_ * sizeof(float2), rs.stream));
                } else {
                    ARKUNA_HIP_CHECK(hipMemsetAsync(rs.d_k_full, 0, full_kv_elems_ * sizeof(__half), rs.stream));
                    ARKUNA_HIP_CHECK(hipMemsetAsync(rs.d_v_full, 0, full_kv_elems_ * sizeof(__half), rs.stream));
                }
                ARKUNA_HIP_CHECK(hipStreamSynchronize(rs.stream));
            } else if (cmd == WorkerCmd::SAVE_SLOT) {
                auto& rs = tp_[1];
                auto& s = state_slots_[tp_cmd_slot_];
                constexpr size_t KV_LOC = config::KV_DIM / 2;
                constexpr size_t N_KV_LOC = config::NUM_KEY_VALUE_HEADS / 2;
                const size_t swa_rows = static_cast<size_t>(std::min<int32_t>(tp_cmd_pos_, swa_capacity_));
                const size_t full_rows = static_cast<size_t>(std::min<int32_t>(tp_cmd_pos_, max_seq_len_));
                const size_t reuse_rows = std::min<size_t>(static_cast<size_t>(std::max<int32_t>(0, tp_cmd_reuse_rows_)), full_rows);
                if (swa_rows > 0) {
                    const size_t dev_pitch = static_cast<size_t>(swa_capacity_) * KV_LOC * sizeof(__half);
                    const size_t host_pitch = swa_rows * KV_LOC * sizeof(__half);
                    ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
                        s.k_swa_r1, host_pitch, rs.d_k_swa, dev_pitch, host_pitch,
                        config::NUM_SWA_LAYERS, hipMemcpyDeviceToHost, rs.stream));
                    ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
                        s.v_swa_r1, host_pitch, rs.d_v_swa, dev_pitch, host_pitch,
                        config::NUM_SWA_LAYERS, hipMemcpyDeviceToHost, rs.stream));
                }
                if (full_rows > reuse_rows) {
                    const size_t delta_rows = full_rows - reuse_rows;
                    if (full_kv_fp8_) {
                        const size_t row_off = reuse_rows * KV_LOC;
                        const size_t dev_pitch = static_cast<size_t>(max_seq_len_) * KV_LOC * sizeof(uint8_t);
                        const size_t host_pitch = s.full_cap_rows * KV_LOC * sizeof(uint8_t);
                        const size_t copy_width = delta_rows * KV_LOC * sizeof(uint8_t);
                        ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
                            s.k_full_fp8_r1 + row_off, host_pitch, rs.d_k_full_fp8 + row_off, dev_pitch, copy_width,
                            config::NUM_FULL_LAYERS, hipMemcpyDeviceToHost, rs.stream));
                        ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
                            s.v_full_fp8_r1 + row_off, host_pitch, rs.d_v_full_fp8 + row_off, dev_pitch, copy_width,
                            config::NUM_FULL_LAYERS, hipMemcpyDeviceToHost, rs.stream));
                        const size_t sc_off = reuse_rows * N_KV_LOC;
                        const size_t sc_dev_pitch = static_cast<size_t>(max_seq_len_) * N_KV_LOC * sizeof(float2);
                        const size_t sc_host_pitch = s.full_cap_rows * N_KV_LOC * sizeof(float2);
                        const size_t sc_width = delta_rows * N_KV_LOC * sizeof(float2);
                        ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
                            s.kv_full_scale_r1 + sc_off, sc_host_pitch, rs.d_kv_full_scale + sc_off, sc_dev_pitch, sc_width,
                            config::NUM_FULL_LAYERS, hipMemcpyDeviceToHost, rs.stream));
                    } else {
                        const size_t row_off = reuse_rows * KV_LOC;
                        const size_t dev_pitch = static_cast<size_t>(max_seq_len_) * KV_LOC * sizeof(__half);
                        const size_t host_pitch = s.full_cap_rows * KV_LOC * sizeof(__half);
                        const size_t copy_width = delta_rows * KV_LOC * sizeof(__half);
                        ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
                            s.k_full_r1 + row_off, host_pitch, rs.d_k_full + row_off, dev_pitch, copy_width,
                            config::NUM_FULL_LAYERS, hipMemcpyDeviceToHost, rs.stream));
                        ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
                            s.v_full_r1 + row_off, host_pitch, rs.d_v_full + row_off, dev_pitch, copy_width,
                            config::NUM_FULL_LAYERS, hipMemcpyDeviceToHost, rs.stream));
                    }
                }
                if (dflash2_.is_tp2() && tp_cmd_pos_ > 0 && s.k_dflash_r1 && s.v_dflash_r1) {
                    dflash2_.save_kv_prefix_rank(1, tp_cmd_pos_, s.k_dflash_r1, s.v_dflash_r1, rs.stream);
                }
                ARKUNA_HIP_CHECK(hipStreamSynchronize(rs.stream));
            } else if (cmd == WorkerCmd::RESTORE_SLOT) {
                auto& rs = tp_[1];
                auto& s = state_slots_[tp_cmd_slot_];
                constexpr size_t KV_LOC = config::KV_DIM / 2;
                constexpr size_t N_KV_LOC = config::NUM_KEY_VALUE_HEADS / 2;
                const size_t swa_rows = static_cast<size_t>(std::min<int32_t>(tp_cmd_pos_, swa_capacity_));
                const size_t full_rows = static_cast<size_t>(std::min<int32_t>(tp_cmd_pos_, max_seq_len_));
                if (swa_rows > 0 && s.k_swa_r1 && s.v_swa_r1) {
                    const size_t dev_pitch = static_cast<size_t>(swa_capacity_) * KV_LOC * sizeof(__half);
                    const size_t host_pitch = swa_rows * KV_LOC * sizeof(__half);
                    ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
                        rs.d_k_swa, dev_pitch, s.k_swa_r1, host_pitch, host_pitch,
                        config::NUM_SWA_LAYERS, hipMemcpyHostToDevice, rs.stream));
                    ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
                        rs.d_v_swa, dev_pitch, s.v_swa_r1, host_pitch, host_pitch,
                        config::NUM_SWA_LAYERS, hipMemcpyHostToDevice, rs.stream));
                }
                if (full_rows > 0) {
                    if (full_kv_fp8_ && s.k_full_fp8_r1 && s.v_full_fp8_r1 && s.kv_full_scale_r1) {
                        const size_t dev_pitch = static_cast<size_t>(max_seq_len_) * KV_LOC * sizeof(uint8_t);
                        const size_t host_pitch = s.full_cap_rows * KV_LOC * sizeof(uint8_t);
                        const size_t copy_width = full_rows * KV_LOC * sizeof(uint8_t);
                        ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
                            rs.d_k_full_fp8, dev_pitch, s.k_full_fp8_r1, host_pitch, copy_width,
                            config::NUM_FULL_LAYERS, hipMemcpyHostToDevice, rs.stream));
                        ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
                            rs.d_v_full_fp8, dev_pitch, s.v_full_fp8_r1, host_pitch, copy_width,
                            config::NUM_FULL_LAYERS, hipMemcpyHostToDevice, rs.stream));
                        const size_t sc_dev_pitch = static_cast<size_t>(max_seq_len_) * N_KV_LOC * sizeof(float2);
                        const size_t sc_host_pitch = s.full_cap_rows * N_KV_LOC * sizeof(float2);
                        const size_t sc_width = full_rows * N_KV_LOC * sizeof(float2);
                        ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
                            rs.d_kv_full_scale, sc_dev_pitch, s.kv_full_scale_r1, sc_host_pitch, sc_width,
                            config::NUM_FULL_LAYERS, hipMemcpyHostToDevice, rs.stream));
                    } else if (!full_kv_fp8_ && s.k_full_r1 && s.v_full_r1) {
                        const size_t dev_pitch = static_cast<size_t>(max_seq_len_) * KV_LOC * sizeof(__half);
                        const size_t host_pitch = s.full_cap_rows * KV_LOC * sizeof(__half);
                        const size_t copy_width = full_rows * KV_LOC * sizeof(__half);
                        ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
                            rs.d_k_full, dev_pitch, s.k_full_r1, host_pitch, copy_width,
                            config::NUM_FULL_LAYERS, hipMemcpyHostToDevice, rs.stream));
                        ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
                            rs.d_v_full, dev_pitch, s.v_full_r1, host_pitch, copy_width,
                            config::NUM_FULL_LAYERS, hipMemcpyHostToDevice, rs.stream));
                    }
                }
                if (dflash2_.is_initialized() && dflash2_.is_tp2() && s.dflash_rows == tp_cmd_pos_ && s.k_dflash_r1 && s.v_dflash_r1) {
                    dflash2_.restore_kv_prefix_rank(1, tp_cmd_pos_, s.k_dflash_r1, s.v_dflash_r1, rs.stream);
                }
                ARKUNA_HIP_CHECK(hipStreamSynchronize(rs.stream));
            } else if (cmd == WorkerCmd::INGEST_DFLASH) {
                auto& rs = tp_[1];
                if (dflash2_.is_tp2() && rs.d_aux_hidden_half != nullptr) {
                    dflash2_.ingest_tp2_rank(1, rs.d_aux_hidden_half, MAX_BATCH, tp_cmd_n_tok_, tp_cmd_pos_, rs.stream);
                }
            } else if (cmd == WorkerCmd::RUN_SPEC_STEP) {
                auto& rs = tp_[1];
                const int32_t D = tp_cmd_D_;
                const int gslot = G_SPEC_STEP_BASE + D;
                if (!tp_cmd_use_graph_) {
                    dflash2_.draft_tp2_rank_graph_body(1, D, nullptr, nullptr, rs.stream);
                    run_tp2_rank_forward(1, 1 + D, true, true);
                } else {
                    hipGraphExec_t& exec = rs.graphs[gslot];
                    if (!exec) {
                        hipGraph_t graph = nullptr;
                        ARKUNA_HIP_CHECK(hipStreamBeginCapture(rs.stream, hipStreamCaptureModeGlobal));
                        dflash2_.draft_tp2_rank_graph_body(1, D, nullptr, nullptr, rs.stream);
                        run_tp2_rank_forward(1, 1 + D, true, true);
                        ARKUNA_HIP_CHECK(hipStreamEndCapture(rs.stream, &graph));
                        ARKUNA_HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                        ARKUNA_HIP_CHECK(hipGraphDestroy(graph));
                    }
                    ARKUNA_HIP_CHECK(hipGraphLaunch(exec, rs.stream));
                }
            } else if (cmd == WorkerCmd::RUN_DRAFT_TP2) {
                auto& rs = tp_[1];
                if (dflash2_.is_tp2()) {
                    dflash2_.draft_tp2_rank_graph_body(1, tp_cmd_D_, nullptr, nullptr, rs.stream);
                }
            } else if (cmd == WorkerCmd::ALLOC_FORK_ARENA) {
                auto& rs = tp_[1];
                ensure_fork_arena_rank(1, tp_cmd_fork_k_, tp_cmd_fork_delta_);
                rs.h_pin_fork_params[0] = tp_cmd_pos_;
                rs.h_pin_fork_params[1] = 0;
                ARKUNA_HIP_CHECK(hipMemcpyAsync(
                    rs.d_fork_params, rs.h_pin_fork_params, 2 * sizeof(int32_t),
                    hipMemcpyHostToDevice, rs.stream));
                ARKUNA_HIP_CHECK(hipStreamSynchronize(rs.stream));
            } else if (cmd == WorkerCmd::RUN_FORK_FORWARD) {
                auto& rs = tp_[1];
                rs.h_pin_fork_params[1] = tp_cmd_fork_step_;
                ARKUNA_HIP_CHECK(hipMemcpyAsync(
                    rs.d_fork_params + 1, rs.h_pin_fork_params + 1, sizeof(int32_t),
                    hipMemcpyHostToDevice, rs.stream));
                if (!tp_cmd_use_graph_) {
                    run_tp2_rank_forward(1, tp_cmd_B_, tp_cmd_logits_, tp_cmd_topk_only_, /*is_fork=*/true);
                } else {
                    hipGraphExec_t& exec = rs.graphs[tp_cmd_graph_slot_];
                    if (!exec) {
                        hipGraph_t graph = nullptr;
                        ARKUNA_HIP_CHECK(hipStreamBeginCapture(rs.stream, hipStreamCaptureModeGlobal));
                        run_tp2_rank_forward(1, tp_cmd_B_, tp_cmd_logits_, tp_cmd_topk_only_, /*is_fork=*/true);
                        ARKUNA_HIP_CHECK(hipStreamEndCapture(rs.stream, &graph));
                        ARKUNA_HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                        ARKUNA_HIP_CHECK(hipGraphDestroy(graph));
                    }
                    ARKUNA_HIP_CHECK(hipGraphLaunch(exec, rs.stream));
                }
            } else if (cmd == WorkerCmd::COMMIT_FORK) {
                commit_fork_branch_rank(1, tp_cmd_fork_winner_, tp_cmd_fork_len_);
                ARKUNA_HIP_CHECK(hipStreamSynchronize(tp_[1].stream));
            }
            seen = target;
            tp_done_seq_.store(target, std::memory_order_release);
        }
    } catch (...) {
        tp_worker_err_ = std::current_exception();
        tp_done_seq_.store(tp_cmd_seq_.load(std::memory_order_acquire), std::memory_order_release);
    }
}

void MuseGlimmerEngine::send_worker_cmd(WorkerCmd cmd) {
    tp_cmd_ = cmd;
    const uint64_t next = tp_cmd_seq_.load(std::memory_order_relaxed) + 1ULL;
    tp_cmd_seq_.store(next, std::memory_order_seq_cst);
    if (tp_sleeping_.load(std::memory_order_seq_cst)) {
        std::lock_guard<std::mutex> lk(tp_mtx_);
        tp_cv_.notify_one();
    }
    while (tp_done_seq_.load(std::memory_order_acquire) < next) {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#endif
    }
    if (tp_worker_err_) {
        std::exception_ptr err = tp_worker_err_;
        tp_worker_err_ = nullptr;
        std::rethrow_exception(err);
    }
}

void MuseGlimmerEngine::destroy_tp2_graphs() {
    for (int r = 0; r < 2; ++r) {
        if (tp_[r].device_id >= 0 && tp_[r].stream) {
            (void)hipSetDevice(tp_[r].device_id);
            (void)hipStreamSynchronize(tp_[r].stream);
        }
    }
    for (int r = 0; r < 2; ++r) {
        if (tp_[r].device_id >= 0) (void)hipSetDevice(tp_[r].device_id);
        for (auto& g : tp_[r].graphs) {
            if (g) {
                (void)hipGraphExecDestroy(g);
                g = nullptr;
            }
        }
    }
    if (tp_[0].device_id >= 0) (void)hipSetDevice(tp_[0].device_id);
}

void MuseGlimmerEngine::destroy_tp2_topk_graphs() {
    for (int r = 0; r < 2; ++r) {
        if (tp_[r].device_id < 0) continue;
        (void)hipSetDevice(tp_[r].device_id);
        if (tp_[r].stream) (void)hipStreamSynchronize(tp_[r].stream);
        if (tp_[r].graphs[G_DECODE_TOPK]) {
            (void)hipGraphExecDestroy(tp_[r].graphs[G_DECODE_TOPK]);
            tp_[r].graphs[G_DECODE_TOPK] = nullptr;
        }
        for (int b = 2; b <= MAX_VERIFY_BATCH; ++b) {
            auto& g = tp_[r].graphs[G_VERIFY_TOPK_BASE + b];
            if (g) {
                (void)hipGraphExecDestroy(g);
                g = nullptr;
            }
        }
        for (int d = 1; d < MAX_VERIFY_BATCH; ++d) {
            auto& g = tp_[r].graphs[G_SPEC_STEP_BASE + d];
            if (g) {
                (void)hipGraphExecDestroy(g);
                g = nullptr;
            }
        }
        for (int k = 1; k <= MAX_FORK_BRANCHES; ++k) {
            auto& g = tp_[r].graphs[G_FORK_TOPK_BASE + k];
            if (g) {
                (void)hipGraphExecDestroy(g);
                g = nullptr;
            }
        }
    }
    if (tp_[0].device_id >= 0) (void)hipSetDevice(tp_[0].device_id);
}

int32_t MuseGlimmerEngine::compute_tp2_topk_k() const noexcept {
    if (sampling_cfg_.is_greedy()) return 1;
    const int32_t k = (sampling_cfg_.top_k > 0) ? sampling_cfg_.top_k : MUSE_TP2_TOPK_MAX_K;
    return std::clamp<int32_t>(k, 1, MUSE_TP2_TOPK_MAX_K);
}

MuseTp2TopKP2PDesc MuseGlimmerEngine::make_topk_p2p_desc(int rank) const noexcept {
    MuseTp2TopKP2PDesc d{};
    d.rank0_inbox[0] = d_tp_topk_inbox_[0];
    d.rank0_inbox[1] = d_tp_topk_inbox_[1];
    d.rank0_flags[0] = d_tp_topk_flags_[0];
    d.rank0_flags[1] = d_tp_topk_flags_[1];
    d.d_seq_base = tp_[rank].d_p2p_seq;
    return d;
}

void MuseGlimmerEngine::destroy_tp2() {
    if (tp_worker_.joinable()) {
        tp_cmd_ = WorkerCmd::STOP;
        const uint64_t next = tp_cmd_seq_.load(std::memory_order_relaxed) + 1ULL;
        tp_cmd_seq_.store(next, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(tp_mtx_);
            tp_cv_.notify_one();
        }
        tp_worker_.join();
    }
    for (int r = 0; r < 2; ++r) {
        if (tp_[r].device_id >= 0 && tp_[r].stream) {
            (void)hipSetDevice(tp_[r].device_id);
            (void)hipStreamSynchronize(tp_[r].stream);
        }
    }
    destroy_tp2_graphs();
    auto free_ptr = [](auto*& p) {
        if (p) { (void)hipFree(p); p = nullptr; }
    };
    dflash2_.destroy();
    if (tp_[0].device_id >= 0) (void)hipSetDevice(tp_[0].device_id);
    free_ptr(d_aux_hidden_);
    free_ptr(d_tp_token_embd_);
    free_ptr(d_tp_lm_head_bf16_);
    free_ptr(d_tp_logit_flags_);
    free_ptr(d_topk_merged_);
    for (int s = 0; s < 2; ++s) {
        free_ptr(d_tp_topk_inbox_[s]);
        free_ptr(d_tp_topk_flags_[s]);
    }
    free_ptr(d_logits_);
    free_ptr(d_tokens_);
    free_ptr(d_sample_tok_);
    free_ptr(d_draft_toks_);
    free_ptr(d_spec_out_);
    free_ptr(d_penalty_counts_);
    free_ptr(d_logit_bitmask_);
    free_ptr(d_step_logprobs_);
    free_ptr(d_fork_out_toks_);
    d_accepted_ = nullptr;
    d_matched_ = nullptr;
    d_pos0_ = nullptr;
    if (h_pin_spec_) { (void)hipHostFree(h_pin_spec_); h_pin_spec_ = nullptr; }
    if (h_pin_fork_toks_) { (void)hipHostFree(h_pin_fork_toks_); h_pin_fork_toks_ = nullptr; }

    for (int r = 0; r < 2; ++r) {
        auto& rs = tp_[r];
        if (rs.device_id < 0) continue;
        free_fork_arena_rank(r);
        (void)hipSetDevice(rs.device_id);
        free_ptr(rs.d_shard_blob);
        rs.shard_blob_bytes = 0;
        rs.d_output_norm = nullptr;
        free_ptr(rs.d_lm_head_shard);
        free_ptr(rs.d_k_swa); free_ptr(rs.d_v_swa);
        free_ptr(rs.d_k_full); free_ptr(rs.d_v_full);
        free_ptr(rs.d_k_full_fp8); free_ptr(rs.d_v_full_fp8); free_ptr(rs.d_kv_full_scale);
        free_ptr(rs.d_x); free_ptr(rs.d_norm_out); free_ptr(rs.d_x_q8);
        free_ptr(rs.d_q); free_ptr(rs.d_k); free_ptr(rs.d_v);
        free_ptr(rs.d_attn_gate); free_ptr(rs.d_attn_q8); free_ptr(rs.d_attn_out);
        free_ptr(rs.d_mlp_gate); free_ptr(rs.d_mlp_up); free_ptr(rs.d_mlp_q8); free_ptr(rs.d_mlp_out);
        free_ptr(rs.d_logits_half);
        free_ptr(rs.d_topk_chunks);
        free_ptr(rs.d_aux_hidden_half);
        free_ptr(rs.d_pos0);
        for (int s = 0; s < 2; ++s) {
            free_ptr(rs.d_p2p_inbox[s]);
            free_ptr(rs.d_p2p_flags[s]);
            free_ptr(rs.d_p2p_pos0[s]);
        }
        free_ptr(rs.d_p2p_seq);
        if (rs.stream) { (void)hipStreamDestroy(rs.stream); rs.stream = nullptr; }
        rs.device_id = -1;
    }
    stream_ = nullptr;
    lm_head_mode_ = 0;
    free_state_slots();
    clear_state_slots();
    initialized_ = false;
}

void MuseGlimmerEngine::run_tp2_rank_forward(int rank, int32_t B, bool compute_logits, bool topk_only, bool is_fork) {
    auto& rs = tp_[rank];
    const auto p2p = make_p2p_desc(rank);
    constexpr int32_t H = static_cast<int32_t>(config::HIDDEN_SIZE);
    constexpr int32_t Q_LOC = static_cast<int32_t>(config::Q_DIM / 2);
    constexpr int32_t KV_LOC = static_cast<int32_t>(config::KV_DIM / 2);
    constexpr int32_t I_LOC = static_cast<int32_t>(config::INTERMEDIATE_SIZE / 2);
    constexpr int32_t V_HALF = static_cast<int32_t>(config::VOCAB_SIZE / 2);
    constexpr int32_t N_Q_LOC = static_cast<int32_t>(config::NUM_ATTENTION_HEADS / 2); // 16
    constexpr int32_t N_KV_LOC = static_cast<int32_t>(config::NUM_KEY_VALUE_HEADS / 2); // 1
    constexpr int32_t HD = static_cast<int32_t>(config::HEAD_DIM);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

    const size_t swa_layer_stride = static_cast<size_t>(swa_capacity_) * KV_LOC;
    const size_t full_layer_stride = static_cast<size_t>(max_seq_len_) * KV_LOC;
    const size_t full_scale_stride = static_cast<size_t>(max_seq_len_) * N_KV_LOC;
    const bool use_fp8 = (B >= 32);

    // 1. Layer-0 Embedding + P2P Broadcast (Rank 0 -> Rank 1) + Pre-Norm (call_offset = 1)
    if (rank == 0) {
        launch_muse_tp2_rank0_embed_bcast_pre_norm_q8_batch_dev(
            d_tp_token_embd_, d_tokens_, rs.d_pos0, rs.layers[0].input_layernorm,
            rs.d_x, rs.d_x_q8, p2p, 1ULL, H, config::RMS_NORM_EPS, B, rs.stream, use_fp8);
    } else {
        launch_muse_tp2_rank1_recv_embed_pre_norm_q8_batch_dev(
            rs.d_pos0, rs.layers[0].input_layernorm,
            rs.d_x, rs.d_x_q8, p2p, 1ULL, H, config::RMS_NORM_EPS, B, rs.stream, use_fp8);
    }

    // 2. 52 Sharded Decoder Layers
    for (int32_t l = 0; l < static_cast<int32_t>(config::NUM_HIDDEN_LAYERS); ++l) {
        const auto& lw = rs.layers[l];
        const bool is_full = config::is_full_attention_layer(l);
        const bool is_swa = !is_full;
        const int32_t cap = is_swa ? swa_capacity_ : max_seq_len_;
        const size_t full_slot = is_full ? static_cast<size_t>(config::full_layer_slot(l)) : 0;

        __half* kc = is_swa
            ? (rs.d_k_swa + static_cast<size_t>(config::swa_layer_slot(l)) * swa_layer_stride)
            : (full_kv_fp8_ ? nullptr : (rs.d_k_full + full_slot * full_layer_stride));
        __half* vc = is_swa
            ? (rs.d_v_swa + static_cast<size_t>(config::swa_layer_slot(l)) * swa_layer_stride)
            : (full_kv_fp8_ ? nullptr : (rs.d_v_full + full_slot * full_layer_stride));
        uint8_t* kc_fp8 = (!is_swa && full_kv_fp8_) ? (rs.d_k_full_fp8 + full_slot * full_layer_stride) : nullptr;
        uint8_t* vc_fp8 = (!is_swa && full_kv_fp8_) ? (rs.d_v_full_fp8 + full_slot * full_layer_stride) : nullptr;
        float2*  sc_fp8 = (!is_swa && full_kv_fp8_) ? (rs.d_kv_full_scale + full_slot * full_scale_stride) : nullptr;

        // 2a. Column-parallel Q, K, V, AttnGate projections (16 Q / 1 KV head per GPU)
        if (use_fp8) {
            if (wperm_enabled_) {
                kernels::wmma::launch_gemm_rocmfp4_wperm_fp8_quad_batch(
                    lw.q_proj, rs.d_q, Q_LOC,
                    lw.k_proj, rs.d_k, KV_LOC,
                    lw.v_proj, rs.d_v, KV_LOC,
                    lw.attn_gate_proj, rs.d_attn_gate, Q_LOC,
                    rs.d_x_q8, H, B, rs.stream);
            } else {
                kernels::wmma::launch_gemm_rocmfp4_fp8_batch(lw.q_proj, rs.d_x_q8, rs.d_q, Q_LOC, H, B, rs.stream);
                kernels::wmma::launch_gemm_rocmfp4_fp8_batch(lw.k_proj, rs.d_x_q8, rs.d_k, KV_LOC, H, B, rs.stream);
                kernels::wmma::launch_gemm_rocmfp4_fp8_batch(lw.v_proj, rs.d_x_q8, rs.d_v, KV_LOC, H, B, rs.stream);
                kernels::wmma::launch_gemm_rocmfp4_fp8_batch(lw.attn_gate_proj, rs.d_x_q8, rs.d_attn_gate, Q_LOC, H, B, rs.stream);
            }
        } else {
            if (wperm_enabled_) {
                launch_gemv_rocmfp4_wperm_q8_quad_batch(
                    lw.q_proj, rs.d_q, Q_LOC,
                    lw.k_proj, rs.d_k, KV_LOC,
                    lw.v_proj, rs.d_v, KV_LOC,
                    lw.attn_gate_proj, rs.d_attn_gate, Q_LOC,
                    rs.d_x_q8, H, B, rs.stream);
            } else {
                launch_gemv_rocmfp4_fast_q8_quad_batch(
                    lw.q_proj, rs.d_q, Q_LOC,
                    lw.k_proj, rs.d_k, KV_LOC,
                    lw.v_proj, rs.d_v, KV_LOC,
                    lw.attn_gate_proj, rs.d_attn_gate, Q_LOC,
                    rs.d_x_q8, H, B, rs.stream);
            }
        }

        // 2b+2c. Local QK-Norm + RoPE + KV Store + 16Q:1KV GQA + Sigmoid Gate + Q8/FP8
        if (is_fork) {
            const size_t fork_swa_stride = static_cast<size_t>(fork_k_cap_) * fork_delta_cap_ * KV_LOC;
            const size_t fork_full_stride = static_cast<size_t>(fork_k_cap_) * fork_delta_cap_ * KV_LOC;
            const size_t fork_sc_stride = static_cast<size_t>(fork_k_cap_) * fork_delta_cap_ * N_KV_LOC;
            if (is_swa) {
                const size_t swa_slot = static_cast<size_t>(config::swa_layer_slot(l));
                launch_muse_fused_qkv_gqa_fork_gated_q8_batch_dev(
                    rs.d_q, rs.d_k, rs.d_v, kc, vc,
                    rs.d_fork_k_swa + swa_slot * fork_swa_stride,
                    rs.d_fork_v_swa + swa_slot * fork_swa_stride,
                    rs.d_attn_gate, rs.d_attn_q8, rs.d_fork_params,
                    N_Q_LOC, N_KV_LOC, HD, cap, fork_delta_cap_,
                    static_cast<int32_t>(config::SLIDING_WINDOW),
                    config::ROPE_THETA, config::QK_SCALE_FACTOR, config::RMS_NORM_EPS,
                    attn_scale, B, rs.stream);
            } else if (kc_fp8 != nullptr) {
                launch_muse_gqa16_splitk_fork_gated_q8_fp8kv_batch_dev(
                    rs.d_q, rs.d_k, rs.d_v, kc_fp8, vc_fp8, sc_fp8,
                    rs.d_fork_k_full_fp8 + full_slot * fork_full_stride,
                    rs.d_fork_v_full_fp8 + full_slot * fork_full_stride,
                    rs.d_fork_sc_full_fp8 + full_slot * fork_sc_stride,
                    rs.d_attn_gate, rs.d_attn_q8,
                    rs.d_mlp_gate, reinterpret_cast<float2*>(rs.d_mlp_up), rs.d_fork_params,
                    N_Q_LOC, N_KV_LOC, HD, fork_delta_cap_,
                    config::QK_SCALE_FACTOR, config::RMS_NORM_EPS,
                    attn_scale, B, rs.stream);
            } else {
                launch_muse_gqa16_splitk_fork_gated_q8_batch_dev(
                    rs.d_q, rs.d_k, rs.d_v, kc, vc,
                    rs.d_fork_k_full + full_slot * fork_full_stride,
                    rs.d_fork_v_full + full_slot * fork_full_stride,
                    rs.d_attn_gate, rs.d_attn_q8,
                    rs.d_mlp_gate, reinterpret_cast<float2*>(rs.d_mlp_up), rs.d_fork_params,
                    N_Q_LOC, N_KV_LOC, HD, fork_delta_cap_,
                    config::QK_SCALE_FACTOR, config::RMS_NORM_EPS,
                    attn_scale, B, rs.stream);
            }
        } else if (!use_fp8 && fused_attn_enabled_ && B <= MAX_VERIFY_BATCH) {
            if (is_swa) {
                launch_muse_fused_qkv_gqa_decode_gated_q8_batch_dev(
                    rs.d_q, rs.d_k, rs.d_v, kc, vc, rs.d_attn_gate, rs.d_attn_q8, rs.d_pos0,
                    N_Q_LOC, N_KV_LOC, HD, cap, static_cast<int32_t>(config::SLIDING_WINDOW),
                    true, /*apply_rope=*/true,
                    config::ROPE_THETA, config::QK_SCALE_FACTOR, config::RMS_NORM_EPS,
                    attn_scale, B, rs.stream);
            } else {
                static_assert(
                    static_cast<size_t>(MAX_VERIFY_BATCH) * N_Q_LOC * 64 * HD <= static_cast<size_t>(MAX_BATCH) * I_LOC,
                    "TP=2 d_mlp_gate scratch too small for Split-K GQA-16 (B<=16, splits=64)");
                static_assert(
                    static_cast<size_t>(N_Q_LOC) * MUSE_GQA_SPLITK_MAX_SPLITS * HD <= static_cast<size_t>(MAX_BATCH) * I_LOC,
                    "TP=2 d_mlp_gate scratch too small for Split-K GQA-16 (B=1, splits=128)");
                static_assert(
                    static_cast<size_t>(MAX_VERIFY_BATCH) * N_Q_LOC * 64 * 2 <= static_cast<size_t>(MAX_BATCH) * I_LOC,
                    "TP=2 d_mlp_up scratch too small for Split-K GQA-16 ml");
                if (kc_fp8 != nullptr) {
                    launch_muse_gqa16_splitk_decode_gated_q8_fp8kv_batch_dev(
                        rs.d_q, rs.d_k, rs.d_v, kc_fp8, vc_fp8, sc_fp8, rs.d_attn_gate, rs.d_attn_q8,
                        rs.d_mlp_gate, reinterpret_cast<float2*>(rs.d_mlp_up), rs.d_pos0,
                        N_Q_LOC, N_KV_LOC, HD, cap,
                        config::ROPE_THETA, config::QK_SCALE_FACTOR, config::RMS_NORM_EPS,
                        attn_scale, B, rs.stream);
                } else {
                    launch_muse_gqa16_splitk_decode_gated_q8_batch_dev(
                        rs.d_q, rs.d_k, rs.d_v, kc, vc, rs.d_attn_gate, rs.d_attn_q8,
                        rs.d_mlp_gate, reinterpret_cast<float2*>(rs.d_mlp_up), rs.d_pos0,
                        N_Q_LOC, N_KV_LOC, HD, cap,
                        config::ROPE_THETA, config::QK_SCALE_FACTOR, config::RMS_NORM_EPS,
                        attn_scale, B, rs.stream);
                }
            }
        } else if (kc_fp8 != nullptr) {
            launch_muse_qk_norm_rope_kv_store_fp8_batch_dev(
                rs.d_q, rs.d_k, rs.d_v, kc_fp8, vc_fp8, sc_fp8, rs.d_pos0,
                N_Q_LOC, N_KV_LOC, HD, cap, /*is_swa=*/false, /*apply_rope=*/false,
                config::ROPE_THETA, config::QK_SCALE_FACTOR, config::RMS_NORM_EPS, B, rs.stream);
            launch_muse_gqa_gated_q8_fp8kv_batch_dev(
                rs.d_q, kc_fp8, vc_fp8, sc_fp8, rs.d_attn_gate, rs.d_attn_q8, rs.d_pos0,
                N_Q_LOC, N_KV_LOC, HD, cap, attn_scale, B, rs.stream, use_fp8,
                rs.d_mlp_gate, reinterpret_cast<float2*>(rs.d_mlp_up));
        } else {
            launch_muse_qk_norm_rope_kv_store_batch_dev(
                rs.d_q, rs.d_k, rs.d_v, kc, vc, rs.d_pos0,
                N_Q_LOC, N_KV_LOC, HD, cap, is_swa, /*apply_rope=*/is_swa,
                config::ROPE_THETA, config::QK_SCALE_FACTOR, config::RMS_NORM_EPS, B, rs.stream);
            static_assert(
                static_cast<size_t>(MAX_BATCH) * N_Q_LOC * 4 * HD <= static_cast<size_t>(MAX_BATCH) * I_LOC,
                "TP=2 d_mlp_gate scratch too small for Split-K WMMA Prefill (B<=256, B*splits<=1024)");
            launch_muse_gqa_gated_q8_batch_dev(
                rs.d_q, kc, vc, rs.d_attn_gate, rs.d_attn_q8, rs.d_pos0,
                N_Q_LOC, N_KV_LOC, HD, cap, static_cast<int32_t>(config::SLIDING_WINDOW),
                is_swa, attn_scale, B, rs.stream, use_fp8,
                is_swa ? nullptr : rs.d_mlp_gate,
                is_swa ? nullptr : reinterpret_cast<float2*>(rs.d_mlp_up));
        }

        // 2d. Row-parallel o_proj -> partial [B, H]
        if (use_fp8) {
            if (wperm_enabled_) {
                kernels::wmma::launch_gemm_rocmfp4_wperm_fp8_batch(lw.o_proj, rs.d_attn_q8, rs.d_attn_out, H, Q_LOC, B, rs.stream);
            } else {
                kernels::wmma::launch_gemm_rocmfp4_fp8_batch(lw.o_proj, rs.d_attn_q8, rs.d_attn_out, H, Q_LOC, B, rs.stream);
            }
        } else {
            if (wperm_enabled_) {
                launch_gemv_rocmfp4_wperm_q8_batch(lw.o_proj, rs.d_attn_q8, rs.d_attn_out, H, Q_LOC, B, rs.stream);
            } else {
                launch_gemv_rocmfp4_fast_q8_batch(lw.o_proj, rs.d_attn_q8, rs.d_attn_out, H, Q_LOC, B, rs.stream);
            }
        }

        // 2e. Fused 1-Shot P2P AllReduce + Post-Attention Centered RMSNorm + Residual Add + Pre-FFN Norm + Q8/FP8
        launch_muse_tp2_allreduce_post_norm_add_pre_norm_q8_batch(
            rs.d_x, rs.d_attn_out, lw.post_attention_layernorm, lw.pre_feedforward_layernorm,
            rs.d_x_q8, p2p, static_cast<uint64_t>(2 + 2 * l), H,
            config::POST_NORM_EPS, config::RMS_NORM_EPS, B, rs.stream, use_fp8,
            nullptr, 0, 0, mlp_rot128_[l]);

        // 2f+2g. Column-parallel MLP Gate + Up [9984, 6656] + SwiGLU + Q8/FP8
        if (mlp_is_3bit_[l]) {
            if (use_fp8) {
                launch_gemm_3bit_wperm_fp8_pair_batch(
                    lw.mlp_gate_proj, rs.d_mlp_gate, I_LOC,
                    lw.mlp_up_proj, rs.d_mlp_up, I_LOC,
                    rs.d_x_q8, H, B, mlp_gate_g32_[l], rs.stream);
                launch_muse_swiglu_q8_batch(
                    rs.d_mlp_gate, rs.d_mlp_up, rs.d_mlp_q8, I_LOC, B, rs.stream, true, mlp_rot128_[l]);
            } else if (fused_mlp_enabled_ && B <= MAX_VERIFY_BATCH) {
                launch_gemv_3bit_wperm_q8_swiglu_q8_batch(
                    lw.mlp_gate_proj, lw.mlp_up_proj, rs.d_x_q8, rs.d_mlp_q8,
                    I_LOC, H, B, mlp_gate_g32_[l], mlp_rot128_[l], rs.stream);
            } else {
                launch_gemv_3bit_wperm_q8_pair_batch(
                    lw.mlp_gate_proj, rs.d_mlp_gate, I_LOC,
                    lw.mlp_up_proj, rs.d_mlp_up, I_LOC,
                    rs.d_x_q8, H, B, mlp_gate_g32_[l], rs.stream);
                launch_muse_swiglu_q8_batch(
                    rs.d_mlp_gate, rs.d_mlp_up, rs.d_mlp_q8, I_LOC, B, rs.stream, false, mlp_rot128_[l]);
            }

            // 2h. Row-parallel 3-bit mlp_down_proj [6656, 9984] -> partial [B, H]
            if (use_fp8) {
                launch_gemm_3bit_wperm_fp8_batch(
                    lw.mlp_down_proj, rs.d_mlp_q8, rs.d_mlp_out, H, I_LOC, B, mlp_down_g32_[l], rs.stream);
            } else {
                launch_gemv_3bit_wperm_q8_batch(
                    lw.mlp_down_proj, rs.d_mlp_q8, rs.d_mlp_out, H, I_LOC, B, mlp_down_g32_[l], rs.stream);
            }
        } else {
            if (use_fp8) {
                if (wperm_enabled_) {
                    kernels::wmma::launch_gemm_rocmfp4_wperm_fp8_pair_batch(
                        lw.mlp_gate_proj, rs.d_mlp_gate, I_LOC,
                        lw.mlp_up_proj, rs.d_mlp_up, I_LOC,
                        rs.d_x_q8, H, B, rs.stream);
                } else {
                    kernels::wmma::launch_gemm_rocmfp4_fp8_batch(lw.mlp_gate_proj, rs.d_x_q8, rs.d_mlp_gate, I_LOC, H, B, rs.stream);
                    kernels::wmma::launch_gemm_rocmfp4_fp8_batch(lw.mlp_up_proj, rs.d_x_q8, rs.d_mlp_up, I_LOC, H, B, rs.stream);
                }
                launch_muse_swiglu_q8_batch(rs.d_mlp_gate, rs.d_mlp_up, rs.d_mlp_q8, I_LOC, B, rs.stream, true);
            } else if (wperm_enabled_ && fused_mlp_enabled_ && B <= MAX_VERIFY_BATCH) {
                launch_gemv_rocmfp4_wperm_q8_swiglu_q8_batch(
                    lw.mlp_gate_proj, lw.mlp_up_proj, rs.d_x_q8, rs.d_mlp_q8, I_LOC, H, B, rs.stream);
            } else {
                if (wperm_enabled_) {
                    launch_gemv_rocmfp4_wperm_q8_pair_batch(
                        lw.mlp_gate_proj, rs.d_mlp_gate, I_LOC,
                        lw.mlp_up_proj, rs.d_mlp_up, I_LOC,
                        rs.d_x_q8, H, B, rs.stream);
                } else {
                    launch_gemv_rocmfp4_fast_q8_pair_batch(
                        lw.mlp_gate_proj, rs.d_mlp_gate, I_LOC,
                        lw.mlp_up_proj, rs.d_mlp_up, I_LOC,
                        rs.d_x_q8, H, B, rs.stream);
                }
                launch_muse_swiglu_q8_batch(rs.d_mlp_gate, rs.d_mlp_up, rs.d_mlp_q8, I_LOC, B, rs.stream, false);
            }

            // 2h. Row-parallel mlp_down_proj [6656, 9984] -> partial [B, H]
            if (use_fp8) {
                if (wperm_enabled_) {
                    kernels::wmma::launch_gemm_rocmfp4_wperm_fp8_batch(lw.mlp_down_proj, rs.d_mlp_q8, rs.d_mlp_out, H, I_LOC, B, rs.stream);
                } else {
                    kernels::wmma::launch_gemm_rocmfp4_fp8_batch(lw.mlp_down_proj, rs.d_mlp_q8, rs.d_mlp_out, H, I_LOC, B, rs.stream);
                }
            } else {
                if (wperm_enabled_) {
                    launch_gemv_rocmfp4_wperm_q8_batch(lw.mlp_down_proj, rs.d_mlp_q8, rs.d_mlp_out, H, I_LOC, B, rs.stream);
                } else {
                    launch_gemv_rocmfp4_fast_q8_batch(lw.mlp_down_proj, rs.d_mlp_q8, rs.d_mlp_out, H, I_LOC, B, rs.stream);
                }
            }
        }

        // Optional DFlash-2 aux hidden tap (Rank 0+1 sliced in TP=2 sharded mode, Rank 0 only in fallback)
        float* tap_dst = nullptr;
        int32_t tap_col_off = 0;
        int32_t tap_cols = 0;
        static const int32_t df_tap_shift = []() {
            const char* e = std::getenv("ARKUNA_MUSE_DFLASH_TAP");
            return e ? std::atoi(e) : 0;
        }();
        if (!is_fork && dflash2_.is_tp2() && rs.d_aux_hidden_half != nullptr) {
            constexpr int32_t H_HALF = H / 2;
            for (int32_t t = 0; t < spec::MuseGlimmerDFlash2Drafter::NUM_AUX; ++t) {
                if (l == spec::MuseGlimmerDFlash2Drafter::TARGET_LAYER_IDS[t] + df_tap_shift) {
                    tap_dst = rs.d_aux_hidden_half + static_cast<size_t>(t) * MAX_BATCH * H_HALF;
                    tap_col_off = rank * H_HALF;
                    tap_cols = H_HALF;
                    break;
                }
            }
        } else if (!is_fork && rank == 0 && d_aux_hidden_ != nullptr) {
            for (int32_t t = 0; t < spec::MuseGlimmerDFlash2Drafter::NUM_AUX; ++t) {
                if (l == spec::MuseGlimmerDFlash2Drafter::TARGET_LAYER_IDS[t] + df_tap_shift) {
                    tap_dst = d_aux_hidden_ + static_cast<size_t>(t) * MAX_BATCH * H;
                    break;
                }
            }
        }

        // 2i. Fused 1-Shot P2P AllReduce + Post-FFN Norm + Residual Add (+ Next Pre-Norm + optional Tap)
        const uint64_t ffn_off = static_cast<uint64_t>(3 + 2 * l);
        if (l + 1 < static_cast<int32_t>(config::NUM_HIDDEN_LAYERS)) {
            launch_muse_tp2_allreduce_post_norm_add_pre_norm_q8_batch(
                rs.d_x, rs.d_mlp_out, lw.post_feedforward_layernorm, rs.layers[l + 1].input_layernorm,
                rs.d_x_q8, p2p, ffn_off, H, config::POST_NORM_EPS, config::RMS_NORM_EPS,
                B, rs.stream, use_fp8, tap_dst, tap_col_off, tap_cols);
        } else {
            launch_muse_tp2_allreduce_post_norm_residual_add_batch(
                rs.d_x, rs.d_mlp_out, lw.post_feedforward_layernorm,
                p2p, ffn_off, H, config::POST_NORM_EPS, B, rs.stream, use_fp8, tap_dst, tap_col_off, tap_cols);
        }
    }

    // 3. Final Standard RMSNorm + Vocab-Parallel LM-Head Shard + Softcap & P2P Gather to Rank 0
    if (compute_logits) {
        if (lm_head_mode_ == 1) {
            launch_muse_rmsnorm_q8_batch(rs.d_x, rs.d_output_norm, rs.d_x_q8, H, config::RMS_NORM_EPS, B, rs.stream);
            kernels::wmma::launch_gemm_q8_0_q8_batch(rs.d_lm_head_shard, rs.d_x_q8, rs.d_logits_half, V_HALF, H, B, rs.stream);
        } else if (lm_head_mode_ == 2) {
            launch_muse_rmsnorm_q8_batch(rs.d_x, rs.d_output_norm, rs.d_x_q8, H, config::RMS_NORM_EPS, B, rs.stream);
            if (wperm_enabled_) {
                launch_gemv_rocmfp4_wperm_q8_batch(rs.d_lm_head_shard, rs.d_x_q8, rs.d_logits_half, V_HALF, H, B, rs.stream);
            } else {
                launch_gemv_rocmfp4_fast_q8_batch(rs.d_lm_head_shard, rs.d_x_q8, rs.d_logits_half, V_HALF, H, B, rs.stream);
            }
        } else {
            launch_rmsnorm(rs.d_x, rs.d_output_norm, rs.d_norm_out, B, H, config::RMS_NORM_EPS, rs.stream);
            launch_muse_lm_head_bf16_softcap_batch(
                static_cast<const uint16_t*>(rs.d_lm_head_shard), rs.d_norm_out, rs.d_logits_half,
                V_HALF, H, 1.0f, 0.0f, B, rs.stream);
        }

        if (topk_only) {
            const MuseTp2TopKP2PDesc tk_p2p = make_topk_p2p_desc(rank);
            if (rank == 0) {
                launch_muse_tp2_local_topk_stage1(
                    rs.d_logits_half, rs.d_topk_chunks, V_HALF, 0, B, tp2_topk_k_,
                    config::OUTPUT_MULTIPLIER, config::FINAL_LOGIT_SOFTCAPPING, rs.stream);
                launch_muse_tp2_rank0_merge_wait_topk(
                    rs.d_topk_chunks, d_topk_merged_, tk_p2p, TP2_LOGIT_CALL_OFFSET, B, tp2_topk_k_, rs.stream);
            } else {
                launch_muse_tp2_local_topk_stage1(
                    rs.d_logits_half, rs.d_topk_chunks, V_HALF, V_HALF, B, tp2_topk_k_,
                    config::OUTPUT_MULTIPLIER, config::FINAL_LOGIT_SOFTCAPPING, rs.stream);
                launch_muse_tp2_rank1_merge_send_topk(
                    rs.d_topk_chunks, tk_p2p, TP2_LOGIT_CALL_OFFSET, B, tp2_topk_k_, rs.stream);
            }
        } else if (rank == 0) {
            launch_muse_tp2_rank0_softcap_wait_logits(
                rs.d_logits_half, d_logits_, d_tp_logit_flags_, rs.d_p2p_seq,
                TP2_LOGIT_CALL_OFFSET, V_HALF, B,
                config::OUTPUT_MULTIPLIER, config::FINAL_LOGIT_SOFTCAPPING, rs.stream);
        } else {
            launch_muse_tp2_rank1_softcap_send_logits(
                rs.d_logits_half, d_logits_, d_tp_logit_flags_, rs.d_p2p_seq,
                TP2_LOGIT_CALL_OFFSET, V_HALF, B,
                config::OUTPUT_MULTIPLIER, config::FINAL_LOGIT_SOFTCAPPING, rs.stream);
        }
    }

    // 4. Advance monotonic P2P sequence base by odd stride (alternates ping-pong slot across steps)
    launch_muse_tp2_bump_seq(rs.d_p2p_seq, TP2_SEQ_STRIDE, rs.stream);
}

void MuseGlimmerEngine::dispatch_tp2_forward(int32_t B, bool compute_logits, int graph_slot, bool topk_only, bool is_fork) {
    // 1. Signal Rank 1 worker thread to capture/launch its graph concurrently
    tp_cmd_B_ = B;
    tp_cmd_logits_ = compute_logits;
    tp_cmd_topk_only_ = topk_only;
    tp_cmd_use_graph_ = use_hip_graph_;
    tp_cmd_graph_slot_ = graph_slot;
    tp_cmd_ = is_fork ? WorkerCmd::RUN_FORK_FORWARD : WorkerCmd::RUN_FORWARD;
    const uint64_t next = tp_cmd_seq_.load(std::memory_order_relaxed) + 1ULL;
    tp_cmd_seq_.store(next, std::memory_order_seq_cst);
    if (tp_sleeping_.load(std::memory_order_seq_cst)) {
        std::lock_guard<std::mutex> lk(tp_mtx_);
        tp_cv_.notify_one();
    }

    // 2. Simultaneously capture/launch Rank 0 on GPU 0
    auto& rs0 = tp_[0];
    if (is_fork) {
        rs0.h_pin_fork_params[1] = tp_cmd_fork_step_;
        ARKUNA_HIP_CHECK(hipMemcpyAsync(
            rs0.d_fork_params + 1, rs0.h_pin_fork_params + 1, sizeof(int32_t),
            hipMemcpyHostToDevice, rs0.stream));
    }
    if (!use_hip_graph_) {
        run_tp2_rank_forward(0, B, compute_logits, topk_only, is_fork);
    } else {
        hipGraphExec_t& exec = rs0.graphs[graph_slot];
        if (!exec) {
            hipGraph_t graph = nullptr;
            ARKUNA_HIP_CHECK(hipStreamBeginCapture(rs0.stream, hipStreamCaptureModeGlobal));
            run_tp2_rank_forward(0, B, compute_logits, topk_only, is_fork);
            ARKUNA_HIP_CHECK(hipStreamEndCapture(rs0.stream, &graph));
            ARKUNA_HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            ARKUNA_HIP_CHECK(hipGraphDestroy(graph));
        }
        ARKUNA_HIP_CHECK(hipGraphLaunch(exec, rs0.stream));
    }

    // 3. Wait for Rank 1 host-side submission ack (NOT GPU stream sync!)
    while (tp_done_seq_.load(std::memory_order_acquire) < next) {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#endif
    }
    if (tp_worker_err_) {
        std::exception_ptr err = tp_worker_err_;
        tp_worker_err_ = nullptr;
        std::rethrow_exception(err);
    }
}

void MuseGlimmerEngine::ingest_dflash_hidden(int32_t n_tok, int32_t start_pos) {
    if (!dflash2_.is_initialized() || n_tok <= 0) return;
    if (dflash2_.is_tp2()) {
        tp_cmd_n_tok_ = n_tok;
        tp_cmd_pos_ = start_pos;
        tp_cmd_ = WorkerCmd::INGEST_DFLASH;
        const uint64_t next = tp_cmd_seq_.load(std::memory_order_relaxed) + 1ULL;
        tp_cmd_seq_.store(next, std::memory_order_seq_cst);
        if (tp_sleeping_.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(tp_mtx_);
            tp_cv_.notify_one();
        }
        dflash2_.ingest_tp2_rank(0, tp_[0].d_aux_hidden_half, MAX_BATCH, n_tok, start_pos, tp_[0].stream);
        while (tp_done_seq_.load(std::memory_order_acquire) < next) {
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#endif
        }
        if (tp_worker_err_) {
            std::exception_ptr err = tp_worker_err_;
            tp_worker_err_ = nullptr;
            std::rethrow_exception(err);
        }
        return;
    }
    dflash2_.ingest_target_hidden(d_aux_hidden_, MAX_BATCH, n_tok, start_pos, stream_);
}

void MuseGlimmerEngine::dispatch_tp2_spec_step(int32_t cur_tok, int32_t orig_pos, int32_t D) {
    dflash2_.prepare_draft_tp2_params(cur_tok, orig_pos, tp_[0].stream);
    tp_cmd_D_ = D;
    tp_cmd_use_graph_ = use_hip_graph_;
    tp_cmd_ = WorkerCmd::RUN_SPEC_STEP;
    const uint64_t next = tp_cmd_seq_.load(std::memory_order_relaxed) + 1ULL;
    tp_cmd_seq_.store(next, std::memory_order_seq_cst);
    if (tp_sleeping_.load(std::memory_order_seq_cst)) {
        std::lock_guard<std::mutex> lk(tp_mtx_);
        tp_cv_.notify_one();
    }

    auto& rs0 = tp_[0];
    const int gslot = G_SPEC_STEP_BASE + D;
    if (!use_hip_graph_) {
        dflash2_.draft_tp2_rank_graph_body(0, D, d_tp_token_embd_, d_tp_lm_head_bf16_, rs0.stream);
        launch_muse_prepare_spec_verify_dev(
            d_tokens_, rs0.d_pos0,
            dflash2_.draft_params_device_ptr(),
            dflash2_.draft_tokens_device_ptr(),
            D, rs0.stream);
        run_tp2_rank_forward(0, 1 + D, true, true);
    } else {
        hipGraphExec_t& exec = rs0.graphs[gslot];
        if (!exec) {
            hipGraph_t graph = nullptr;
            ARKUNA_HIP_CHECK(hipStreamBeginCapture(rs0.stream, hipStreamCaptureModeGlobal));
            dflash2_.draft_tp2_rank_graph_body(0, D, d_tp_token_embd_, d_tp_lm_head_bf16_, rs0.stream);
            launch_muse_prepare_spec_verify_dev(
                d_tokens_, rs0.d_pos0,
                dflash2_.draft_params_device_ptr(),
                dflash2_.draft_tokens_device_ptr(),
                D, rs0.stream);
            run_tp2_rank_forward(0, 1 + D, true, true);
            ARKUNA_HIP_CHECK(hipStreamEndCapture(rs0.stream, &graph));
            ARKUNA_HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            ARKUNA_HIP_CHECK(hipGraphDestroy(graph));
        }
        ARKUNA_HIP_CHECK(hipGraphLaunch(exec, rs0.stream));
    }

    while (tp_done_seq_.load(std::memory_order_acquire) < next) {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#endif
    }
    if (tp_worker_err_) {
        std::exception_ptr err = tp_worker_err_;
        tp_worker_err_ = nullptr;
        std::rethrow_exception(err);
    }
}

void MuseGlimmerEngine::dispatch_tp2_draft_only(
    int32_t cur_tok, int32_t orig_pos, int32_t D, std::vector<int32_t>& out_draft)
{
    out_draft.clear();
    if (!dflash2_.is_tp2() || D <= 0) return;
    dflash2_.prepare_draft_tp2_params(cur_tok, orig_pos, tp_[0].stream);
    tp_cmd_D_ = D;
    tp_cmd_ = WorkerCmd::RUN_DRAFT_TP2;
    const uint64_t next = tp_cmd_seq_.load(std::memory_order_relaxed) + 1ULL;
    tp_cmd_seq_.store(next, std::memory_order_seq_cst);
    if (tp_sleeping_.load(std::memory_order_seq_cst)) {
        std::lock_guard<std::mutex> lk(tp_mtx_);
        tp_cv_.notify_one();
    }
    dflash2_.draft_tp2_rank_graph_body(0, D, d_tp_token_embd_, d_tp_lm_head_bf16_, tp_[0].stream);
    while (tp_done_seq_.load(std::memory_order_acquire) < next) {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#endif
    }
    if (tp_worker_err_) {
        std::exception_ptr err = tp_worker_err_;
        tp_worker_err_ = nullptr;
        std::rethrow_exception(err);
    }
    out_draft.resize(static_cast<size_t>(D));
    ARKUNA_HIP_CHECK(hipMemcpyAsync(
        out_draft.data(), dflash2_.draft_tokens_device_ptr(),
        static_cast<size_t>(D) * sizeof(int32_t), hipMemcpyDeviceToHost, tp_[0].stream));
    ARKUNA_HIP_CHECK(hipStreamSynchronize(tp_[0].stream));
}

void MuseGlimmerEngine::set_penalty_counts(const int32_t* h_counts, size_t n_vocab) {
    if (!initialized_ || h_counts == nullptr || n_vocab == 0) return;
    const int dev = (tp_size_ == 2) ? tp_[0].device_id : device_id_;
    ARKUNA_HIP_CHECK(hipSetDevice(dev));
    if (!d_penalty_counts_) {
        ARKUNA_HIP_CHECK(hipMalloc(&d_penalty_counts_, config::VOCAB_SIZE * sizeof(int32_t)));
    }
    const size_t n = std::min(n_vocab, config::VOCAB_SIZE);
    if (n < config::VOCAB_SIZE) {
        ARKUNA_HIP_CHECK(hipMemsetAsync(d_penalty_counts_, 0, config::VOCAB_SIZE * sizeof(int32_t), stream_));
    }
    ARKUNA_HIP_CHECK(hipMemcpyAsync(
        d_penalty_counts_, h_counts, n * sizeof(int32_t), hipMemcpyHostToDevice, stream_));
    penalty_active_ = true;
}

void MuseGlimmerEngine::update_penalty_token(int32_t tok_id, int32_t delta) {
    if (!initialized_ || !penalty_active_ || !d_penalty_counts_ || delta == 0) return;
    if (tok_id < 0 || static_cast<size_t>(tok_id) >= config::VOCAB_SIZE) return;
    const int dev = (tp_size_ == 2) ? tp_[0].device_id : device_id_;
    ARKUNA_HIP_CHECK(hipSetDevice(dev));
    int32_t cur = 0;
    ARKUNA_HIP_CHECK(hipMemcpyAsync(&cur, d_penalty_counts_ + tok_id, sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
    ARKUNA_HIP_CHECK(hipStreamSynchronize(stream_));
    cur = std::max<int32_t>(0, cur + delta);
    ARKUNA_HIP_CHECK(hipMemcpyAsync(d_penalty_counts_ + tok_id, &cur, sizeof(int32_t), hipMemcpyHostToDevice, stream_));
}

void MuseGlimmerEngine::clear_penalty_counts() {
    penalty_active_ = false;
}

void MuseGlimmerEngine::set_logit_bitmask(const uint32_t* h_bitmask, int32_t rows, int32_t words_per_row) {
    if (!initialized_ || h_bitmask == nullptr || rows <= 0 || words_per_row <= 0) {
        clear_logit_bitmask();
        return;
    }
    const int dev = (tp_size_ == 2) ? tp_[0].device_id : device_id_;
    ARKUNA_HIP_CHECK(hipSetDevice(dev));
    const int32_t max_words = static_cast<int32_t>((config::VOCAB_SIZE + 31) / 32);
    if (!d_logit_bitmask_) {
        ARKUNA_HIP_CHECK(hipMalloc(
            &d_logit_bitmask_, static_cast<size_t>(MAX_VERIFY_BATCH) * max_words * sizeof(uint32_t)));
    }
    const int32_t clamped_rows = std::min<int32_t>(rows, MAX_VERIFY_BATCH);
    const int32_t clamped_words = std::min<int32_t>(words_per_row, max_words);
    const size_t nbytes = static_cast<size_t>(clamped_rows) * clamped_words * sizeof(uint32_t);
    ARKUNA_HIP_CHECK(hipMemcpyAsync(d_logit_bitmask_, h_bitmask, nbytes, hipMemcpyHostToDevice, stream_));
    logit_bitmask_rows_ = clamped_rows;
    logit_bitmask_words_ = clamped_words;
}

void MuseGlimmerEngine::clear_logit_bitmask() {
    logit_bitmask_rows_ = 0;
    logit_bitmask_words_ = 0;
}

void MuseGlimmerEngine::apply_logits_filters_if_needed(int32_t B, const int32_t* d_draft_toks) {
    const bool do_pen = penalty_active_ && sampling_cfg_.has_penalties() && d_penalty_counts_ != nullptr;
    const bool do_mask = (logit_bitmask_rows_ >= B && d_logit_bitmask_ != nullptr);
    if (!do_pen && !do_mask) return;
    kernels::launch_apply_penalties_and_bitmask_f32(
        d_logits_, static_cast<int32_t>(config::VOCAB_SIZE), B,
        do_pen ? d_penalty_counts_ : nullptr,
        do_pen ? d_draft_toks : nullptr,
        do_mask ? d_logit_bitmask_ : nullptr,
        logit_bitmask_words_,
        do_pen ? sampling_cfg_.repetition_penalty : 1.0f,
        do_pen ? sampling_cfg_.frequency_penalty : 0.0f,
        do_pen ? sampling_cfg_.presence_penalty : 0.0f,
        stream_);
}

void MuseGlimmerEngine::propose_draft(
    int32_t cur_tok,
    int32_t pos,
    int32_t draft_len,
    const std::vector<int32_t>& history,
    std::vector<int32_t>& out_draft)
{
    out_draft.clear();
    if (draft_len <= 0) return;
    const int32_t max_d = std::clamp<int32_t>(draft_len, 1, MAX_VERIFY_BATCH - 1);
    int32_t suf_buf[MAX_VERIFY_BATCH];
    runtime::SuffixDraftConfig scfg{};
    scfg.max_draft = max_d;
    const int32_t n_suf = runtime::find_suffix_draft(history, suf_buf, scfg);
    if (n_suf >= scfg.min_draft) {
        out_draft.assign(suf_buf, suf_buf + n_suf);
        return;
    }
    if (!dflash2_.is_initialized()) return;
    if (dflash2_.is_tp2()) {
        dispatch_tp2_draft_only(cur_tok, pos, max_d, out_draft);
    } else {
        const int32_t eff_lm_mode = (lm_head_mode_ == 2 && wperm_enabled_) ? 3 : lm_head_mode_;
        dflash2_.draft_block(
            cur_tok, pos, max_d, weights_, out_draft, stream_, nullptr,
            d_lm_head_quant_, eff_lm_mode,
            static_cast<const uint16_t*>(weight_ptr(span_token_embd_)),
            static_cast<const uint16_t*>(weight_ptr(span_lm_head_)));
    }
}

void MuseGlimmerEngine::init(const std::string& bin_path, int device_id, int32_t max_seq_len) {
    if (initialized_) destroy();

    // Auto-configure TP=2 from env if caller didn't invoke set_tp_devices()
    if (tp_devices_.empty()) {
        const char* tp_env = std::getenv("ARKUNA_MUSE_TP");
        if (tp_env != nullptr && std::atoi(tp_env) == 2) {
            int d0 = 0, d1 = 1;
            const char* dev_env = std::getenv("ARKUNA_MUSE_DEVICES");
            if (dev_env != nullptr) {
                if (std::sscanf(dev_env, "%d,%d", &d0, &d1) != 2) {
                    throw std::invalid_argument("ARKUNA_MUSE_DEVICES must be formatted as 'd0,d1'");
                }
            }
            tp_devices_ = {d0, d1};
            tp_size_ = 2;
        }
    }
    if (tp_size_ == 2) {
        init_tp2(bin_path, max_seq_len);
        return;
    }

    device_id_ = device_id;
    max_seq_len_ = std::max<int32_t>(max_seq_len, 256);
    swa_capacity_ = std::min<int32_t>(
        max_seq_len_,
        static_cast<int32_t>(config::SLIDING_WINDOW) + MAX_BATCH);

    ARKUNA_HIP_CHECK(hipSetDevice(device_id_));
    ARKUNA_HIP_CHECK(hipStreamCreate(&stream_));

    weights_.load(bin_path, device_id_, weights::LAYOUT_SPEC);
    {
        ScopedMmapFile mf(bin_path);
        arkuna::weights::ArkunaBinHeader hdr{};
        std::memcpy(&hdr, mf.addr, sizeof(hdr));
        parse_runtime_spans(hdr, static_cast<const uint8_t*>(mf.addr) + sizeof(hdr));
    }

    // Allocate KV caches (SWA FP16 + Full Native FP8 or FP16)
    const char* kv_fp8_env = std::getenv("ARKUNA_MUSE_KV_FP8");
    full_kv_fp8_ = (kv_fp8_env == nullptr) || (std::atoi(kv_fp8_env) != 0);
    swa_kv_elems_ = config::NUM_SWA_LAYERS * static_cast<size_t>(swa_capacity_) * config::KV_DIM;
    full_kv_elems_ = config::NUM_FULL_LAYERS * static_cast<size_t>(max_seq_len_) * config::KV_DIM;
    full_scale_elems_ = config::NUM_FULL_LAYERS * static_cast<size_t>(max_seq_len_) * config::NUM_KEY_VALUE_HEADS;

    ARKUNA_HIP_CHECK(hipMalloc(&d_k_swa_, swa_kv_elems_ * sizeof(__half)));
    ARKUNA_HIP_CHECK(hipMalloc(&d_v_swa_, swa_kv_elems_ * sizeof(__half)));
    if (full_kv_fp8_) {
        ARKUNA_HIP_CHECK(hipMalloc(&d_k_full_fp8_, full_kv_elems_ * sizeof(uint8_t)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_v_full_fp8_, full_kv_elems_ * sizeof(uint8_t)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_kv_full_scale_, full_scale_elems_ * sizeof(float2)));
    } else {
        ARKUNA_HIP_CHECK(hipMalloc(&d_k_full_, full_kv_elems_ * sizeof(__half)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_v_full_, full_kv_elems_ * sizeof(__half)));
    }

    // Allocate scratch buffers
    constexpr size_t H = config::HIDDEN_SIZE;
    constexpr size_t Q = config::Q_DIM;
    constexpr size_t KV = config::KV_DIM;
    constexpr size_t I = config::INTERMEDIATE_SIZE;

    ARKUNA_HIP_CHECK(hipMalloc(&d_x_, MAX_BATCH * H * sizeof(float)));
    ARKUNA_HIP_CHECK(hipMalloc(&d_norm_out_, MAX_BATCH * H * sizeof(float)));
    ARKUNA_HIP_CHECK(hipMalloc(&d_x_q8_, MAX_BATCH * (H / 32) * sizeof(BlockQ8)));

    ARKUNA_HIP_CHECK(hipMalloc(&d_q_, MAX_BATCH * Q * sizeof(float)));
    ARKUNA_HIP_CHECK(hipMalloc(&d_k_, MAX_BATCH * KV * sizeof(float)));
    ARKUNA_HIP_CHECK(hipMalloc(&d_v_, MAX_BATCH * KV * sizeof(float)));
    ARKUNA_HIP_CHECK(hipMalloc(&d_attn_gate_, MAX_BATCH * Q * sizeof(float)));
    ARKUNA_HIP_CHECK(hipMalloc(&d_attn_q8_, MAX_BATCH * (Q / 32) * sizeof(BlockQ8)));
    ARKUNA_HIP_CHECK(hipMalloc(&d_attn_out_, MAX_BATCH * H * sizeof(float)));

    ARKUNA_HIP_CHECK(hipMalloc(&d_mlp_gate_, MAX_BATCH * I * sizeof(float)));
    ARKUNA_HIP_CHECK(hipMalloc(&d_mlp_up_, MAX_BATCH * I * sizeof(float)));
    ARKUNA_HIP_CHECK(hipMalloc(&d_mlp_q8_, MAX_BATCH * (I / 32) * sizeof(BlockQ8)));
    ARKUNA_HIP_CHECK(hipMalloc(&d_mlp_out_, MAX_BATCH * H * sizeof(float)));

    ARKUNA_HIP_CHECK(hipMalloc(&d_logits_, MAX_VERIFY_BATCH * config::VOCAB_SIZE * sizeof(float)));

    ARKUNA_HIP_CHECK(hipMalloc(&d_tokens_, MAX_BATCH * sizeof(int32_t)));
    ARKUNA_HIP_CHECK(hipMalloc(&d_pos0_, sizeof(int32_t)));
    ARKUNA_HIP_CHECK(hipMalloc(&d_sample_tok_, sizeof(int32_t)));
    ARKUNA_HIP_CHECK(hipMalloc(&d_draft_toks_, MAX_VERIFY_BATCH * sizeof(int32_t)));
    ARKUNA_HIP_CHECK(hipMalloc(&d_spec_out_, (MAX_VERIFY_BATCH + 1) * sizeof(int32_t)));
    d_accepted_ = d_spec_out_;
    d_matched_ = d_spec_out_ + MAX_VERIFY_BATCH;
    ARKUNA_HIP_CHECK(hipHostMalloc(
        reinterpret_cast<void**>(&h_pin_spec_),
        (MAX_VERIFY_BATCH + 2) * sizeof(int32_t),
        hipHostMallocNonCoherent));

    initialized_ = true;
    slot_pool_.configure_from_env("MuseGlimmerEngine");
    slot_pool_.clear_logical_slots();
    last_spec_valid_ = false;

    // In-VRAM lm_head quantization: default rocmfp4 (cos=0.999916 vs BF16, +8.4% B=1, +8.8% DFlash-2)
    // Override via ARKUNA_MUSE_LM_HEAD_QUANT=bf16|q8_0|rocmfp4
    lm_head_mode_ = 0;
    const char* lm_env = std::getenv("ARKUNA_MUSE_LM_HEAD_QUANT");
    const std::string mode_str = (lm_env != nullptr) ? std::string(lm_env) : std::string("rocmfp4");
    {
        const auto* lm_bf16 = static_cast<const uint16_t*>(weight_ptr(span_lm_head_));
        const int32_t V = static_cast<int32_t>(config::VOCAB_SIZE);
        const int32_t H_i = static_cast<int32_t>(config::HIDDEN_SIZE);
        if (mode_str == "q8_0" || mode_str == "q8") {
            const size_t bytes = static_cast<size_t>(V) * (H_i / 32) * sizeof(BlockQ8_0);
            ARKUNA_HIP_CHECK(hipMalloc(&d_lm_head_quant_, bytes));
            kernels::wmma::launch_dspark_quantize_bf16_to_q8_0(lm_bf16, d_lm_head_quant_, V, H_i, stream_);
            ARKUNA_HIP_CHECK(hipStreamSynchronize(stream_));
            lm_head_mode_ = 1;
        } else if (mode_str == "rocmfp4" || mode_str == "fp4") {
            const size_t bytes = static_cast<size_t>(V) * (H_i / 32) * sizeof(BlockRoCmFP4Fast);
            ARKUNA_HIP_CHECK(hipMalloc(&d_lm_head_quant_, bytes));
            kernels::wmma::launch_dspark_quantize_bf16_to_rocmfp4(lm_bf16, d_lm_head_quant_, V, H_i, stream_);
            ARKUNA_HIP_CHECK(hipStreamSynchronize(stream_));
            lm_head_mode_ = 2;
        }
    }

    // Phase 3 (③): On-GPU WPERM preshuffle (default ON; ARKUNA_MUSE_WPERM=0 to disable for A/B)
    const char* wperm_env = std::getenv("ARKUNA_MUSE_WPERM");
    wperm_enabled_ = (wperm_env == nullptr) || (std::atoi(wperm_env) != 0);
    // Track A: RDNA 4 DP4A/WMMA regime-aware adaptive D (default ON; ARKUNA_MUSE_ADAPTIVE_D=0 to disable)
    const char* adap_env = std::getenv("ARKUNA_MUSE_ADAPTIVE_D");
    adaptive_d_enabled_ = (adap_env == nullptr) || (std::atoi(adap_env) != 0);
    // Track B: Fusion toggles (default ON; =0 to disable for A/B)
    const char* fmlp_env = std::getenv("ARKUNA_MUSE_FUSED_MLP");
    fused_mlp_enabled_ = (fmlp_env == nullptr) || (std::atoi(fmlp_env) != 0);
    const char* fattn_env = std::getenv("ARKUNA_MUSE_FUSED_ATTN");
    fused_attn_enabled_ = (fattn_env == nullptr) || (std::atoi(fattn_env) != 0);
    if (wperm_enabled_) {
        const size_t H_b = config::HIDDEN_SIZE / 32;
        const size_t I_b = config::INTERMEDIATE_SIZE / 32;
        const size_t max_layer_bytes = config::INTERMEDIATE_SIZE * H_b * sizeof(BlockRoCmFP4Fast);
        const size_t lm_bytes = config::VOCAB_SIZE * H_b * sizeof(BlockRoCmFP4Fast);
        const size_t scratch_bytes = (lm_head_mode_ == 2 && d_lm_head_quant_ != nullptr)
            ? std::max(max_layer_bytes, lm_bytes)
            : max_layer_bytes;
        void* d_tmp = nullptr;
        ARKUNA_HIP_CHECK(hipMalloc(&d_tmp, scratch_bytes));
        auto convert_inplace = [&](void* d_w, int32_t M, int32_t K) {
            const size_t nbytes = static_cast<size_t>(M) * (K / 32) * sizeof(BlockRoCmFP4Fast);
            ARKUNA_HIP_CHECK(hipMemcpyAsync(d_tmp, d_w, nbytes, hipMemcpyDeviceToDevice, stream_));
            launch_rocmfp4_preshuffle_wperm(d_tmp, d_w, M, K, stream_);
        };
        const int32_t H_i = static_cast<int32_t>(config::HIDDEN_SIZE);
        const int32_t Q_i = static_cast<int32_t>(config::Q_DIM);
        const int32_t KV_i = static_cast<int32_t>(config::KV_DIM);
        const int32_t I_i = static_cast<int32_t>(config::INTERMEDIATE_SIZE);
        for (int32_t l = 0; l < static_cast<int32_t>(config::NUM_HIDDEN_LAYERS); ++l) {
            const auto& lw = layer_spans_[l];
            convert_inplace(weights_.get_mutable<void>(lw.q_proj), Q_i, H_i);
            convert_inplace(weights_.get_mutable<void>(lw.k_proj), KV_i, H_i);
            convert_inplace(weights_.get_mutable<void>(lw.v_proj), KV_i, H_i);
            convert_inplace(weights_.get_mutable<void>(lw.o_proj), H_i, Q_i);
            convert_inplace(weights_.get_mutable<void>(lw.attn_gate_proj), Q_i, H_i);
            if (!mlp_is_3bit_[l]) {
                convert_inplace(weights_.get_mutable<void>(lw.mlp_gate_proj), I_i, H_i);
                convert_inplace(weights_.get_mutable<void>(lw.mlp_up_proj), I_i, H_i);
                convert_inplace(weights_.get_mutable<void>(lw.mlp_down_proj), H_i, I_i);
            }
        }
        if (lm_head_mode_ == 2 && d_lm_head_quant_ != nullptr) {
            convert_inplace(d_lm_head_quant_, static_cast<int32_t>(config::VOCAB_SIZE), H_i);
        }
        ARKUNA_HIP_CHECK(hipStreamSynchronize(stream_));
        ARKUNA_HIP_CHECK(hipFree(d_tmp));
        (void)I_b;
    }

    reset_state();

    const char* lm_label = (lm_head_mode_ == 1) ? "q8_0" : ((lm_head_mode_ == 2) ? "rocmfp4" : "bf16");
    const size_t full_bytes = full_kv_fp8_
        ? (full_kv_elems_ * 2 * sizeof(uint8_t) + full_scale_elems_ * sizeof(float2))
        : (full_kv_elems_ * 2 * sizeof(__half));
    const double kv_mib = static_cast<double>(swa_kv_elems_ * 2 * sizeof(__half) + full_bytes) / (1024.0 * 1024.0);
    std::printf("[MuseGlimmerEngine] Initialized on GPU %d: max_seq=%d (swa_cap=%d, full_kv=%s, KV=%.1f MiB, lm_head=%s, wperm=%s)\n",
                device_id_, max_seq_len_, swa_capacity_, full_kv_fp8_ ? "fp8_e4m3" : "fp16",
                kv_mib, lm_label, wperm_enabled_ ? "on" : "off");
}

void MuseGlimmerEngine::init_drafter(const std::string& drafter_path) {
    if (!initialized_) {
        throw std::runtime_error("MuseGlimmerEngine::init_drafter called before init()");
    }
    if (stream_) ARKUNA_HIP_CHECK(hipStreamSynchronize(stream_));
    if (tp_size_ == 2) {
        ARKUNA_HIP_CHECK(hipSetDevice(tp_[0].device_id));
        destroy_tp2_graphs();
        // Lazy-load full BF16 LM_HEAD (2.505 GiB) onto GPU 0 ONLY for DFlash-2 W2/Top-128 exact rerank
        if (!d_tp_lm_head_bf16_) {
            ScopedMmapFile mf(bin_path_);
            const uint8_t* src = static_cast<const uint8_t*>(mf.addr) + span_lm_head_.offset;
            const size_t total = span_lm_head_.n_bytes;
            ARKUNA_HIP_CHECK(hipMalloc(&d_tp_lm_head_bf16_, total));
            constexpr size_t CHUNK = 64ULL * 1024ULL * 1024ULL;
            void* h_stage = nullptr;
            ARKUNA_HIP_CHECK(hipHostMalloc(&h_stage, CHUNK));
            for (size_t off = 0; off < total; off += CHUNK) {
                const size_t n = std::min(CHUNK, total - off);
                std::memcpy(h_stage, src + off, n);
                ARKUNA_HIP_CHECK(hipMemcpyAsync(
                    reinterpret_cast<uint8_t*>(d_tp_lm_head_bf16_) + off, h_stage, n,
                    hipMemcpyHostToDevice, tp_[0].stream));
                ARKUNA_HIP_CHECK(hipStreamSynchronize(tp_[0].stream));
            }
            (void)hipHostFree(h_stage);
        }
    } else {
        destroy_graphs();
    }

    bool use_tp2_drafter = false;
    if (tp_size_ == 2) {
        const char* td_env = std::getenv("ARKUNA_MUSE_TP2_DRAFTER");
        const bool want_tp2 = (td_env == nullptr) || (std::atoi(td_env) != 0);
        if (want_tp2) {
            size_t free1 = 0, total1 = 0;
            ARKUNA_HIP_CHECK(hipSetDevice(tp_[1].device_id));
            ARKUNA_HIP_CHECK(hipMemGetInfo(&free1, &total1));
            ARKUNA_HIP_CHECK(hipSetDevice(tp_[0].device_id));
            if (free1 >= (3584ULL << 20)) {
                use_tp2_drafter = true;
            } else {
                std::printf("[MuseGlimmerEngine] GPU %d free VRAM (%.2f GiB) < 3.5 GiB; falling back to Rank-0 DFlash-2\n",
                            tp_[1].device_id, static_cast<double>(free1) / (1024.0 * 1024.0 * 1024.0));
            }
        }
    }

    if (use_tp2_drafter) {
        constexpr size_t aux_half_elems = static_cast<size_t>(spec::MuseGlimmerDFlash2Drafter::NUM_AUX) *
                                          static_cast<size_t>(MAX_BATCH) * (config::HIDDEN_SIZE / 2);
        for (int r = 0; r < 2; ++r) {
            if (!tp_[r].d_aux_hidden_half) {
                ARKUNA_HIP_CHECK(hipSetDevice(tp_[r].device_id));
                ARKUNA_HIP_CHECK(hipMalloc(&tp_[r].d_aux_hidden_half, aux_half_elems * sizeof(float)));
                ARKUNA_HIP_CHECK(hipMemset(tp_[r].d_aux_hidden_half, 0, aux_half_elems * sizeof(float)));
            }
        }
        ARKUNA_HIP_CHECK(hipSetDevice(tp_[0].device_id));
        dflash2_.init_tp2(
            drafter_path, tp_[0].device_id, tp_[1].device_id, max_seq_len_,
            bin_path_, span_lm_head_.offset,
            d_tp_token_embd_, d_tp_lm_head_bf16_, tp_[0].stream, tp_[1].stream);
        ARKUNA_HIP_CHECK(hipSetDevice(tp_[0].device_id));
    } else {
        if (!d_aux_hidden_) {
            const size_t aux_elems = static_cast<size_t>(spec::MuseGlimmerDFlash2Drafter::NUM_AUX) *
                                     static_cast<size_t>(MAX_BATCH) * config::HIDDEN_SIZE;
            ARKUNA_HIP_CHECK(hipMalloc(&d_aux_hidden_, aux_elems * sizeof(float)));
            ARKUNA_HIP_CHECK(hipMemset(d_aux_hidden_, 0, aux_elems * sizeof(float)));
        }
        dflash2_.init(drafter_path, tp_size_ == 2 ? tp_[0].device_id : device_id_, max_seq_len_);
    }
}

void MuseGlimmerEngine::destroy_graphs() {
    auto free_g = [](hipGraphExec_t& g) {
        if (g) {
            (void)hipGraphExecDestroy(g);
            g = nullptr;
        }
    };
    free_g(decode_graph_exec_);
    free_g(decode_nologits_graph_exec_);
    free_g(prefill4_graph_exec_);
    free_g(prefill8_graph_exec_);
    free_g(prefill16_graph_exec_);
    free_g(prefill32_graph_exec_);
    free_g(prefill128_graph_exec_);
    free_g(prefill256_graph_exec_);
    for (auto& g : verify_graph_exec_) free_g(g);
    for (auto& g : fork_graph_exec_) free_g(g);
}

void MuseGlimmerEngine::destroy() {
    if (!initialized_) return;
    if (tp_size_ == 2) {
        destroy_tp2();
        return;
    }
    (void)hipSetDevice(device_id_);
    if (stream_) (void)hipStreamSynchronize(stream_);
    destroy_graphs();

    auto free_ptr = [](auto*& p) {
        if (p) {
            (void)hipFree(p);
            p = nullptr;
        }
    };
    dflash2_.destroy();
    free_ptr(d_aux_hidden_);
    free_ptr(d_lm_head_quant_);
    lm_head_mode_ = 0;
    free_ptr(d_k_swa_); free_ptr(d_v_swa_);
    free_ptr(d_k_full_); free_ptr(d_v_full_);
    free_ptr(d_k_full_fp8_); free_ptr(d_v_full_fp8_); free_ptr(d_kv_full_scale_);
    free_ptr(d_x_); free_ptr(d_norm_out_); free_ptr(d_x_q8_);
    free_ptr(d_q_); free_ptr(d_k_); free_ptr(d_v_);
    free_ptr(d_attn_gate_); free_ptr(d_attn_q8_); free_ptr(d_attn_out_);
    free_ptr(d_mlp_gate_); free_ptr(d_mlp_up_); free_ptr(d_mlp_q8_); free_ptr(d_mlp_out_);
    free_ptr(d_logits_);
    free_ptr(d_tokens_); free_ptr(d_pos0_);
    free_ptr(d_sample_tok_); free_ptr(d_draft_toks_);
    free_ptr(d_spec_out_);
    free_ptr(d_penalty_counts_);
    free_ptr(d_logit_bitmask_);
    free_ptr(d_step_logprobs_);
    free_ptr(d_fork_out_toks_);
    free_fork_arena_tp1();
    d_accepted_ = nullptr;
    d_matched_ = nullptr;
    if (h_pin_spec_) { (void)hipHostFree(h_pin_spec_); h_pin_spec_ = nullptr; }
    if (h_pin_fork_toks_) { (void)hipHostFree(h_pin_fork_toks_); h_pin_fork_toks_ = nullptr; }

    if (stream_) {
        (void)hipStreamDestroy(stream_);
        stream_ = nullptr;
    }
    weights_.unload();
    free_state_slots();
    clear_state_slots();
    initialized_ = false;
}

void MuseGlimmerEngine::free_single_slot(int32_t slot) {
    if (slot < 0 || slot >= MAX_STATE_SLOTS) return;
    auto& s = state_slots_[slot];
    slot_pool_.free_pinned_buf(slot, s.fixed_slab, s.fixed_slab_bytes);
    slot_pool_.free_pinned_buf(slot, s.full_slab, s.full_slab_bytes);
    s = HostKVSlot{};
    slot_pool_.on_slot_freed(slot);
}

void MuseGlimmerEngine::free_state_slots() {
    for (int32_t i = 0; i < MAX_STATE_SLOTS; ++i) {
        free_single_slot(i);
    }
    slot_pool_.reset_vram_tracking();
    last_spec_valid_ = false;
}

void MuseGlimmerEngine::note_vram_write(int32_t write_pos) noexcept {
    slot_pool_.note_vram_write(write_pos);
    last_spec_valid_ = false;
}

void MuseGlimmerEngine::reset_state() {
    if (!initialized_) return;
    slot_pool_.reset_vram_tracking();
    last_spec_valid_ = false;
    if (tp_size_ == 2) {
        auto& rs0 = tp_[0];
        ARKUNA_HIP_CHECK(hipSetDevice(rs0.device_id));
        ARKUNA_HIP_CHECK(hipMemsetAsync(rs0.d_k_swa, 0, swa_kv_elems_ * sizeof(__half), rs0.stream));
        ARKUNA_HIP_CHECK(hipMemsetAsync(rs0.d_v_swa, 0, swa_kv_elems_ * sizeof(__half), rs0.stream));
        if (full_kv_fp8_) {
            ARKUNA_HIP_CHECK(hipMemsetAsync(rs0.d_k_full_fp8, 0, full_kv_elems_ * sizeof(uint8_t), rs0.stream));
            ARKUNA_HIP_CHECK(hipMemsetAsync(rs0.d_v_full_fp8, 0, full_kv_elems_ * sizeof(uint8_t), rs0.stream));
            ARKUNA_HIP_CHECK(hipMemsetAsync(rs0.d_kv_full_scale, 0, full_scale_elems_ * sizeof(float2), rs0.stream));
        } else {
            ARKUNA_HIP_CHECK(hipMemsetAsync(rs0.d_k_full, 0, full_kv_elems_ * sizeof(__half), rs0.stream));
            ARKUNA_HIP_CHECK(hipMemsetAsync(rs0.d_v_full, 0, full_kv_elems_ * sizeof(__half), rs0.stream));
        }
        send_worker_cmd(WorkerCmd::RESET_STATE);
        ARKUNA_HIP_CHECK(hipStreamSynchronize(rs0.stream));
        if (dflash2_.is_initialized()) dflash2_.reset_state();
        ema_accept_len_ = 5.5f;
        last_full_hit_ = true;
        return;
    }
    ARKUNA_HIP_CHECK(hipMemsetAsync(d_k_swa_, 0, swa_kv_elems_ * sizeof(__half), stream_));
    ARKUNA_HIP_CHECK(hipMemsetAsync(d_v_swa_, 0, swa_kv_elems_ * sizeof(__half), stream_));
    if (full_kv_fp8_) {
        ARKUNA_HIP_CHECK(hipMemsetAsync(d_k_full_fp8_, 0, full_kv_elems_ * sizeof(uint8_t), stream_));
        ARKUNA_HIP_CHECK(hipMemsetAsync(d_v_full_fp8_, 0, full_kv_elems_ * sizeof(uint8_t), stream_));
        ARKUNA_HIP_CHECK(hipMemsetAsync(d_kv_full_scale_, 0, full_scale_elems_ * sizeof(float2), stream_));
    } else {
        ARKUNA_HIP_CHECK(hipMemsetAsync(d_k_full_, 0, full_kv_elems_ * sizeof(__half), stream_));
        ARKUNA_HIP_CHECK(hipMemsetAsync(d_v_full_, 0, full_kv_elems_ * sizeof(__half), stream_));
    }
    ARKUNA_HIP_CHECK(hipStreamSynchronize(stream_));
    if (dflash2_.is_initialized()) dflash2_.reset_state();
    ema_accept_len_ = 5.5f;
    last_full_hit_ = true;
}

void MuseGlimmerEngine::save_state_slot(int32_t slot, int32_t pos) {
    if (slot < 0 || slot >= MAX_STATE_SLOTS) return;
    if (slot_pool_.is_save_noop(slot, pos)) {
        return;
    }
    auto& s = state_slots_[slot];
    slot_pool_.touch_slot(slot);

    const size_t kv_dim_rank = (tp_size_ == 2) ? (config::KV_DIM / 2) : config::KV_DIM;
    const size_t swa_rows = static_cast<size_t>(std::min<int32_t>(pos, swa_capacity_));
    const size_t full_rows = static_cast<size_t>(std::min<int32_t>(pos, max_seq_len_));
    const size_t swa_max_need = config::NUM_SWA_LAYERS * static_cast<size_t>(swa_capacity_) * kv_dim_rank;
    const size_t need_df = dflash2_.is_initialized() ? dflash2_.kv_prefix_elems(dflash2_.kv_capacity()) : 0;
    const size_t need_df_r1 = (tp_size_ == 2 && dflash2_.is_tp2()) ? need_df : 0;

    auto align256 = [](size_t n) noexcept { return (n + 255ULL) & ~255ULL; };
    auto evict = [this](int32_t v) { free_single_slot(v); };

    // Single 256B-aligned fixed slab per slot holding SWA (+ optional DFlash-2) for all active ranks
    const bool need_fixed_realloc =
        (swa_rows > 0 && s.swa_cap_elems < swa_max_need) ||
        (need_df > 0 && s.dflash_cap_elems < need_df) ||
        (need_df_r1 > 0 && s.k_dflash_r1 == nullptr);
    if (need_fixed_realloc) {
        slot_pool_.free_pinned_buf(slot, s.fixed_slab, s.fixed_slab_bytes);
        s.k_swa = s.v_swa = s.k_swa_r1 = s.v_swa_r1 = nullptr;
        s.k_dflash = s.v_dflash = s.k_dflash_r1 = s.v_dflash_r1 = nullptr;
        s.fixed_slab_bytes = 0;
        s.swa_cap_elems = 0;
        s.dflash_cap_elems = 0;

        const size_t swa_b = align256(swa_max_need * sizeof(__half));
        const size_t swa_r1_b = (tp_size_ == 2) ? swa_b : 0;
        const size_t df_b = align256(need_df * sizeof(__half));
        const size_t df_r1_b = align256(need_df_r1 * sizeof(__half));
        const size_t total_b = 2 * swa_b + 2 * swa_r1_b + 2 * df_b + 2 * df_r1_b;

        slot_pool_.alloc_pinned_nc(slot, s.fixed_slab, total_b, evict);
        uint8_t* p = s.fixed_slab;
        s.k_swa = reinterpret_cast<__half*>(p); p += swa_b;
        s.v_swa = reinterpret_cast<__half*>(p); p += swa_b;
        if (tp_size_ == 2) {
            s.k_swa_r1 = reinterpret_cast<__half*>(p); p += swa_r1_b;
            s.v_swa_r1 = reinterpret_cast<__half*>(p); p += swa_r1_b;
        }
        if (df_b > 0) {
            s.k_dflash = reinterpret_cast<__half*>(p); p += df_b;
            s.v_dflash = reinterpret_cast<__half*>(p); p += df_b;
        }
        if (df_r1_b > 0) {
            s.k_dflash_r1 = reinterpret_cast<__half*>(p); p += df_r1_b;
            s.v_dflash_r1 = reinterpret_cast<__half*>(p); p += df_r1_b;
        }
        s.fixed_slab_bytes = total_b;
        s.swa_cap_elems = swa_max_need;
        s.dflash_cap_elems = need_df;
    }

    // Grow Full-KV host slot capacity geometrically in 16K-row steps as a single 256B-aligned slab,
    // and compute common ancestor prefix `reuse_rows` so only appended `[reuse_rows .. full_rows)` rows transfer over PCIe.
    const size_t n_kv_rank = (tp_size_ == 2) ? (config::NUM_KEY_VALUE_HEADS / 2) : config::NUM_KEY_VALUE_HEADS;
    size_t reuse_rows = 0;
    if (full_rows > 0) {
        bool grew = false;
        if (full_rows > s.full_cap_rows) {
            const size_t new_cap_rows = runtime::PinnedStateSlotPool<MAX_STATE_SLOTS>::geometric_capacity(
                s.full_cap_rows, full_rows, static_cast<size_t>(max_seq_len_));
            const size_t full_cap_need = config::NUM_FULL_LAYERS * new_cap_rows * kv_dim_rank;
            const size_t full_sc_need = config::NUM_FULL_LAYERS * new_cap_rows * n_kv_rank;
            const size_t full_b = full_kv_fp8_
                ? align256(full_cap_need * sizeof(uint8_t))
                : align256(full_cap_need * sizeof(__half));
            const size_t full_sc_b = full_kv_fp8_ ? align256(full_sc_need * sizeof(float2)) : 0;
            const size_t rank_b = 2 * full_b + full_sc_b;
            const size_t total_b = (tp_size_ == 2) ? (2 * rank_b) : rank_b;

            slot_pool_.free_pinned_buf(slot, s.full_slab, s.full_slab_bytes);
            s.k_full = s.v_full = s.k_full_r1 = s.v_full_r1 = nullptr;
            s.k_full_fp8 = s.v_full_fp8 = s.k_full_fp8_r1 = s.v_full_fp8_r1 = nullptr;
            s.kv_full_scale = s.kv_full_scale_r1 = nullptr;
            s.full_slab_bytes = 0;
            s.full_cap_elems = 0;
            s.full_cap_rows = 0;

            slot_pool_.alloc_pinned_nc(slot, s.full_slab, total_b, evict);
            uint8_t* p = s.full_slab;
            if (full_kv_fp8_) {
                s.k_full_fp8 = p; p += full_b;
                s.v_full_fp8 = p; p += full_b;
                s.kv_full_scale = reinterpret_cast<float2*>(p); p += full_sc_b;
                if (tp_size_ == 2) {
                    s.k_full_fp8_r1 = p; p += full_b;
                    s.v_full_fp8_r1 = p; p += full_b;
                    s.kv_full_scale_r1 = reinterpret_cast<float2*>(p);
                }
            } else {
                s.k_full = reinterpret_cast<__half*>(p); p += full_b;
                s.v_full = reinterpret_cast<__half*>(p); p += full_b;
                if (tp_size_ == 2) {
                    s.k_full_r1 = reinterpret_cast<__half*>(p); p += full_b;
                    s.v_full_r1 = reinterpret_cast<__half*>(p);
                }
            }
            s.full_slab_bytes = total_b;
            s.full_cap_elems = full_cap_need;
            s.full_cap_rows = new_cap_rows;
            grew = true;
        }
        reuse_rows = slot_pool_.compute_ancestor_reuse_rows(slot, full_rows, grew);
    }

    __half* k_swa_src = (tp_size_ == 2) ? tp_[0].d_k_swa : d_k_swa_;
    __half* v_swa_src = (tp_size_ == 2) ? tp_[0].d_v_swa : d_v_swa_;
    __half* k_full_src = (tp_size_ == 2) ? tp_[0].d_k_full : d_k_full_;
    __half* v_full_src = (tp_size_ == 2) ? tp_[0].d_v_full : d_v_full_;
    uint8_t* k_full_fp8_src = (tp_size_ == 2) ? tp_[0].d_k_full_fp8 : d_k_full_fp8_;
    uint8_t* v_full_fp8_src = (tp_size_ == 2) ? tp_[0].d_v_full_fp8 : d_v_full_fp8_;
    float2* sc_full_src = (tp_size_ == 2) ? tp_[0].d_kv_full_scale : d_kv_full_scale_;

    if (swa_rows > 0) {
        const size_t dev_pitch = static_cast<size_t>(swa_capacity_) * kv_dim_rank * sizeof(__half);
        const size_t host_pitch = swa_rows * kv_dim_rank * sizeof(__half);
        ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
            s.k_swa, host_pitch, k_swa_src, dev_pitch, host_pitch, config::NUM_SWA_LAYERS,
            hipMemcpyDeviceToHost, stream_));
        ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
            s.v_swa, host_pitch, v_swa_src, dev_pitch, host_pitch, config::NUM_SWA_LAYERS,
            hipMemcpyDeviceToHost, stream_));
    }
    if (full_rows > reuse_rows) {
        const size_t delta_rows = full_rows - reuse_rows;
        if (full_kv_fp8_) {
            const size_t row_off = reuse_rows * kv_dim_rank;
            const size_t dev_pitch = static_cast<size_t>(max_seq_len_) * kv_dim_rank * sizeof(uint8_t);
            const size_t host_pitch = s.full_cap_rows * kv_dim_rank * sizeof(uint8_t);
            const size_t copy_width = delta_rows * kv_dim_rank * sizeof(uint8_t);
            ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
                s.k_full_fp8 + row_off, host_pitch, k_full_fp8_src + row_off, dev_pitch, copy_width, config::NUM_FULL_LAYERS,
                hipMemcpyDeviceToHost, stream_));
            ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
                s.v_full_fp8 + row_off, host_pitch, v_full_fp8_src + row_off, dev_pitch, copy_width, config::NUM_FULL_LAYERS,
                hipMemcpyDeviceToHost, stream_));
            const size_t sc_off = reuse_rows * n_kv_rank;
            const size_t sc_dev_pitch = static_cast<size_t>(max_seq_len_) * n_kv_rank * sizeof(float2);
            const size_t sc_host_pitch = s.full_cap_rows * n_kv_rank * sizeof(float2);
            const size_t sc_width = delta_rows * n_kv_rank * sizeof(float2);
            ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
                s.kv_full_scale + sc_off, sc_host_pitch, sc_full_src + sc_off, sc_dev_pitch, sc_width, config::NUM_FULL_LAYERS,
                hipMemcpyDeviceToHost, stream_));
        } else {
            const size_t row_off = reuse_rows * kv_dim_rank;
            const size_t dev_pitch = static_cast<size_t>(max_seq_len_) * kv_dim_rank * sizeof(__half);
            const size_t host_pitch = s.full_cap_rows * kv_dim_rank * sizeof(__half);
            const size_t copy_width = delta_rows * kv_dim_rank * sizeof(__half);
            ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
                s.k_full + row_off, host_pitch, k_full_src + row_off, dev_pitch, copy_width, config::NUM_FULL_LAYERS,
                hipMemcpyDeviceToHost, stream_));
            ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
                s.v_full + row_off, host_pitch, v_full_src + row_off, dev_pitch, copy_width, config::NUM_FULL_LAYERS,
                hipMemcpyDeviceToHost, stream_));
        }
    }
    if (dflash2_.is_initialized() && pos > 0 && s.k_dflash && s.v_dflash) {
        dflash2_.save_kv_prefix_rank(0, pos, s.k_dflash, s.v_dflash, stream_);
        s.dflash_rows = pos;
    } else {
        s.dflash_rows = 0;
    }
    if (tp_size_ == 2) {
        tp_cmd_slot_ = slot;
        tp_cmd_pos_ = pos;
        tp_cmd_reuse_rows_ = static_cast<int32_t>(reuse_rows);
        send_worker_cmd(WorkerCmd::SAVE_SLOT);
    }
    ARKUNA_HIP_CHECK(hipStreamSynchronize(stream_));
    slot_pool_.commit_save(slot, pos);
}

int32_t MuseGlimmerEngine::restore_state_slot(int32_t slot) {
    int32_t pos = 0;
    bool vram_hit = false;
    if (!slot_pool_.begin_restore(slot, pos, vram_hit)) return 0;
    last_spec_valid_ = false;
    auto& s = state_slots_[slot];

    // Fast path: if GPU0 (+ GPU1 in TP=2) VRAM already holds this exact checkpoint, skip all PCIe H2D copies!
    if (vram_hit) {
        ema_accept_len_ = 5.5f;
        last_full_hit_ = true;
        return pos;
    }

    const size_t kv_dim_rank = (tp_size_ == 2) ? (config::KV_DIM / 2) : config::KV_DIM;
    const size_t n_kv_rank = (tp_size_ == 2) ? (config::NUM_KEY_VALUE_HEADS / 2) : config::NUM_KEY_VALUE_HEADS;
    const size_t swa_rows = static_cast<size_t>(std::min<int32_t>(pos, swa_capacity_));
    const size_t full_rows = static_cast<size_t>(std::min<int32_t>(pos, max_seq_len_));

    __half* k_swa_dst = (tp_size_ == 2) ? tp_[0].d_k_swa : d_k_swa_;
    __half* v_swa_dst = (tp_size_ == 2) ? tp_[0].d_v_swa : d_v_swa_;
    __half* k_full_dst = (tp_size_ == 2) ? tp_[0].d_k_full : d_k_full_;
    __half* v_full_dst = (tp_size_ == 2) ? tp_[0].d_v_full : d_v_full_;
    uint8_t* k_full_fp8_dst = (tp_size_ == 2) ? tp_[0].d_k_full_fp8 : d_k_full_fp8_;
    uint8_t* v_full_fp8_dst = (tp_size_ == 2) ? tp_[0].d_v_full_fp8 : d_v_full_fp8_;
    float2* sc_full_dst = (tp_size_ == 2) ? tp_[0].d_kv_full_scale : d_kv_full_scale_;

    if (swa_rows > 0 && s.k_swa && s.v_swa) {
        const size_t dev_pitch = static_cast<size_t>(swa_capacity_) * kv_dim_rank * sizeof(__half);
        const size_t host_pitch = swa_rows * kv_dim_rank * sizeof(__half);
        ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
            k_swa_dst, dev_pitch, s.k_swa, host_pitch, host_pitch, config::NUM_SWA_LAYERS,
            hipMemcpyHostToDevice, stream_));
        ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
            v_swa_dst, dev_pitch, s.v_swa, host_pitch, host_pitch, config::NUM_SWA_LAYERS,
            hipMemcpyHostToDevice, stream_));
    }
    if (full_rows > 0) {
        if (full_kv_fp8_ && s.k_full_fp8 && s.v_full_fp8 && s.kv_full_scale) {
            const size_t dev_pitch = static_cast<size_t>(max_seq_len_) * kv_dim_rank * sizeof(uint8_t);
            const size_t host_pitch = s.full_cap_rows * kv_dim_rank * sizeof(uint8_t);
            const size_t copy_width = full_rows * kv_dim_rank * sizeof(uint8_t);
            ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
                k_full_fp8_dst, dev_pitch, s.k_full_fp8, host_pitch, copy_width, config::NUM_FULL_LAYERS,
                hipMemcpyHostToDevice, stream_));
            ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
                v_full_fp8_dst, dev_pitch, s.v_full_fp8, host_pitch, copy_width, config::NUM_FULL_LAYERS,
                hipMemcpyHostToDevice, stream_));
            const size_t sc_dev_pitch = static_cast<size_t>(max_seq_len_) * n_kv_rank * sizeof(float2);
            const size_t sc_host_pitch = s.full_cap_rows * n_kv_rank * sizeof(float2);
            const size_t sc_width = full_rows * n_kv_rank * sizeof(float2);
            ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
                sc_full_dst, sc_dev_pitch, s.kv_full_scale, sc_host_pitch, sc_width, config::NUM_FULL_LAYERS,
                hipMemcpyHostToDevice, stream_));
        } else if (!full_kv_fp8_ && s.k_full && s.v_full) {
            const size_t dev_pitch = static_cast<size_t>(max_seq_len_) * kv_dim_rank * sizeof(__half);
            const size_t host_pitch = s.full_cap_rows * kv_dim_rank * sizeof(__half);
            const size_t copy_width = full_rows * kv_dim_rank * sizeof(__half);
            ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
                k_full_dst, dev_pitch, s.k_full, host_pitch, copy_width, config::NUM_FULL_LAYERS,
                hipMemcpyHostToDevice, stream_));
            ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
                v_full_dst, dev_pitch, s.v_full, host_pitch, copy_width, config::NUM_FULL_LAYERS,
                hipMemcpyHostToDevice, stream_));
        }
    }
    if (dflash2_.is_initialized() && s.dflash_rows == pos && s.k_dflash && s.v_dflash) {
        dflash2_.restore_kv_prefix_rank(0, pos, s.k_dflash, s.v_dflash, stream_);
    }
    if (tp_size_ == 2) {
        tp_cmd_slot_ = slot;
        tp_cmd_pos_ = pos;
        send_worker_cmd(WorkerCmd::RESTORE_SLOT);
    }
    ARKUNA_HIP_CHECK(hipStreamSynchronize(stream_));
    slot_pool_.finish_restore(slot, pos);
    ema_accept_len_ = 5.5f;
    last_full_hit_ = true;
    return pos;
}

void MuseGlimmerEngine::run_forward_batch(int32_t B, bool compute_logits, bool is_fork) {
    constexpr int32_t H = static_cast<int32_t>(config::HIDDEN_SIZE);
    constexpr int32_t Q = static_cast<int32_t>(config::Q_DIM);
    constexpr int32_t KV = static_cast<int32_t>(config::KV_DIM);
    constexpr int32_t I = static_cast<int32_t>(config::INTERMEDIATE_SIZE);
    constexpr int32_t V = static_cast<int32_t>(config::VOCAB_SIZE);
    constexpr int32_t N_Q = static_cast<int32_t>(config::NUM_ATTENTION_HEADS);
    constexpr int32_t N_KV = static_cast<int32_t>(config::NUM_KEY_VALUE_HEADS);
    constexpr int32_t HD = static_cast<int32_t>(config::HEAD_DIM);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

    const size_t swa_layer_stride = static_cast<size_t>(swa_capacity_) * config::KV_DIM;
    const size_t full_layer_stride = static_cast<size_t>(max_seq_len_) * config::KV_DIM;
    const size_t full_scale_stride = static_cast<size_t>(max_seq_len_) * config::NUM_KEY_VALUE_HEADS;

    // Use RDNA 4 tiled FP8 WMMA for all batched prefill B >= 32 (Phase 2)
    const bool use_fp8 = (B >= 32);

    // 1. Fused Normed BF16 Embedding + Layer 0 input_layernorm -> Q8 / FP8
    launch_muse_embed_bf16_norm_centered_rmsnorm_q8_batch_dev(
        static_cast<const uint16_t*>(weight_ptr(span_token_embd_)),
        d_tokens_,
        static_cast<const float*>(weight_ptr(layer_spans_[0].input_layernorm)),
        d_x_, d_x_q8_, H, config::RMS_NORM_EPS, B, stream_, use_fp8);

    // 2. 52 Decoder Layers
    for (int32_t l = 0; l < static_cast<int32_t>(config::NUM_HIDDEN_LAYERS); ++l) {
        const auto& lw = layer_spans_[l];
        const bool is_full = config::is_full_attention_layer(l);
        const bool is_swa = !is_full;
        const int32_t cap = is_swa ? swa_capacity_ : max_seq_len_;
        const size_t full_slot = is_full ? static_cast<size_t>(config::full_layer_slot(l)) : 0;

        __half* kc = is_swa
            ? (d_k_swa_ + static_cast<size_t>(config::swa_layer_slot(l)) * swa_layer_stride)
            : (full_kv_fp8_ ? nullptr : (d_k_full_ + full_slot * full_layer_stride));
        __half* vc = is_swa
            ? (d_v_swa_ + static_cast<size_t>(config::swa_layer_slot(l)) * swa_layer_stride)
            : (full_kv_fp8_ ? nullptr : (d_v_full_ + full_slot * full_layer_stride));
        uint8_t* kc_fp8 = (!is_swa && full_kv_fp8_) ? (d_k_full_fp8_ + full_slot * full_layer_stride) : nullptr;
        uint8_t* vc_fp8 = (!is_swa && full_kv_fp8_) ? (d_v_full_fp8_ + full_slot * full_layer_stride) : nullptr;
        float2*  sc_fp8 = (!is_swa && full_kv_fp8_) ? (d_kv_full_scale_ + full_slot * full_scale_stride) : nullptr;

        // 2a. Q + K + V + AttnGate projections (RDNA 4 FP8 WMMA for B>=32, DP4A/INT8-WMMA Quad for B<32)
        if (use_fp8) {
            if (wperm_enabled_) {
                kernels::wmma::launch_gemm_rocmfp4_wperm_fp8_quad_batch(
                    weight_ptr(lw.q_proj), d_q_, Q,
                    weight_ptr(lw.k_proj), d_k_, KV,
                    weight_ptr(lw.v_proj), d_v_, KV,
                    weight_ptr(lw.attn_gate_proj), d_attn_gate_, Q,
                    d_x_q8_, H, B, stream_);
            } else {
                kernels::wmma::launch_gemm_rocmfp4_fp8_batch(weight_ptr(lw.q_proj), d_x_q8_, d_q_, Q, H, B, stream_);
                kernels::wmma::launch_gemm_rocmfp4_fp8_batch(weight_ptr(lw.k_proj), d_x_q8_, d_k_, KV, H, B, stream_);
                kernels::wmma::launch_gemm_rocmfp4_fp8_batch(weight_ptr(lw.v_proj), d_x_q8_, d_v_, KV, H, B, stream_);
                kernels::wmma::launch_gemm_rocmfp4_fp8_batch(weight_ptr(lw.attn_gate_proj), d_x_q8_, d_attn_gate_, Q, H, B, stream_);
            }
        } else {
            if (wperm_enabled_) {
                launch_gemv_rocmfp4_wperm_q8_quad_batch(
                    weight_ptr(lw.q_proj), d_q_, Q,
                    weight_ptr(lw.k_proj), d_k_, KV,
                    weight_ptr(lw.v_proj), d_v_, KV,
                    weight_ptr(lw.attn_gate_proj), d_attn_gate_, Q,
                    d_x_q8_, H, B, stream_);
            } else {
                launch_gemv_rocmfp4_fast_q8_quad_batch(
                    weight_ptr(lw.q_proj), d_q_, Q,
                    weight_ptr(lw.k_proj), d_k_, KV,
                    weight_ptr(lw.v_proj), d_v_, KV,
                    weight_ptr(lw.attn_gate_proj), d_attn_gate_, Q,
                    d_x_q8_, H, B, stream_);
            }
        }

        // 2b+2c. QK-Norm + Selective RoPE/NoPE + FP16 KV Store + GQA + Sigmoid Gate + Q8/FP8
        if (is_fork) {
            const size_t fork_swa_stride = static_cast<size_t>(fork_k_cap_) * fork_delta_cap_ * KV;
            const size_t fork_full_stride = static_cast<size_t>(fork_k_cap_) * fork_delta_cap_ * KV;
            const size_t fork_sc_stride = static_cast<size_t>(fork_k_cap_) * fork_delta_cap_ * N_KV;
            if (is_swa) {
                const size_t swa_slot = static_cast<size_t>(config::swa_layer_slot(l));
                launch_muse_fused_qkv_gqa_fork_gated_q8_batch_dev(
                    d_q_, d_k_, d_v_, kc, vc,
                    d_fork_k_swa_ + swa_slot * fork_swa_stride,
                    d_fork_v_swa_ + swa_slot * fork_swa_stride,
                    d_attn_gate_, d_attn_q8_, d_fork_params_,
                    N_Q, N_KV, HD, cap, fork_delta_cap_,
                    static_cast<int32_t>(config::SLIDING_WINDOW),
                    config::ROPE_THETA, config::QK_SCALE_FACTOR, config::RMS_NORM_EPS,
                    attn_scale, B, stream_);
            } else if (kc_fp8 != nullptr) {
                launch_muse_gqa16_splitk_fork_gated_q8_fp8kv_batch_dev(
                    d_q_, d_k_, d_v_, kc_fp8, vc_fp8, sc_fp8,
                    d_fork_k_full_fp8_ + full_slot * fork_full_stride,
                    d_fork_v_full_fp8_ + full_slot * fork_full_stride,
                    d_fork_sc_full_fp8_ + full_slot * fork_sc_stride,
                    d_attn_gate_, d_attn_q8_,
                    d_mlp_gate_, reinterpret_cast<float2*>(d_mlp_up_), d_fork_params_,
                    N_Q, N_KV, HD, fork_delta_cap_,
                    config::QK_SCALE_FACTOR, config::RMS_NORM_EPS,
                    attn_scale, B, stream_);
            } else {
                launch_muse_gqa16_splitk_fork_gated_q8_batch_dev(
                    d_q_, d_k_, d_v_, kc, vc,
                    d_fork_k_full_ + full_slot * fork_full_stride,
                    d_fork_v_full_ + full_slot * fork_full_stride,
                    d_attn_gate_, d_attn_q8_,
                    d_mlp_gate_, reinterpret_cast<float2*>(d_mlp_up_), d_fork_params_,
                    N_Q, N_KV, HD, fork_delta_cap_,
                    config::QK_SCALE_FACTOR, config::RMS_NORM_EPS,
                    attn_scale, B, stream_);
            }
        } else if (!use_fp8 && fused_attn_enabled_ && B <= MAX_VERIFY_BATCH) {
            if (is_swa) {
                launch_muse_fused_qkv_gqa_decode_gated_q8_batch_dev(
                    d_q_, d_k_, d_v_, kc, vc, d_attn_gate_, d_attn_q8_, d_pos0_,
                    N_Q, N_KV, HD, cap, static_cast<int32_t>(config::SLIDING_WINDOW),
                    true, /*apply_rope=*/true,
                    config::ROPE_THETA, config::QK_SCALE_FACTOR, config::RMS_NORM_EPS,
                    attn_scale, B, stream_);
            } else {
                static_assert(
                    static_cast<size_t>(MAX_VERIFY_BATCH) * N_Q * 64 * HD <= static_cast<size_t>(MAX_BATCH) * I,
                    "TP=1 d_mlp_gate_ scratch too small for Split-K GQA-16 (B<=16, splits=64)");
                static_assert(
                    static_cast<size_t>(N_Q) * MUSE_GQA_SPLITK_MAX_SPLITS * HD <= static_cast<size_t>(MAX_BATCH) * I,
                    "TP=1 d_mlp_gate_ scratch too small for Split-K GQA-16 (B=1, splits=128)");
                static_assert(
                    static_cast<size_t>(MAX_VERIFY_BATCH) * N_Q * 64 * 2 <= static_cast<size_t>(MAX_BATCH) * I,
                    "TP=1 d_mlp_up_ scratch too small for Split-K GQA-16 ml");
                if (kc_fp8 != nullptr) {
                    launch_muse_gqa16_splitk_decode_gated_q8_fp8kv_batch_dev(
                        d_q_, d_k_, d_v_, kc_fp8, vc_fp8, sc_fp8, d_attn_gate_, d_attn_q8_,
                        d_mlp_gate_, reinterpret_cast<float2*>(d_mlp_up_), d_pos0_,
                        N_Q, N_KV, HD, cap,
                        config::ROPE_THETA, config::QK_SCALE_FACTOR, config::RMS_NORM_EPS,
                        attn_scale, B, stream_);
                } else {
                    launch_muse_gqa16_splitk_decode_gated_q8_batch_dev(
                        d_q_, d_k_, d_v_, kc, vc, d_attn_gate_, d_attn_q8_,
                        d_mlp_gate_, reinterpret_cast<float2*>(d_mlp_up_), d_pos0_,
                        N_Q, N_KV, HD, cap,
                        config::ROPE_THETA, config::QK_SCALE_FACTOR, config::RMS_NORM_EPS,
                        attn_scale, B, stream_);
                }
            }
        } else if (kc_fp8 != nullptr) {
            launch_muse_qk_norm_rope_kv_store_fp8_batch_dev(
                d_q_, d_k_, d_v_, kc_fp8, vc_fp8, sc_fp8, d_pos0_,
                N_Q, N_KV, HD, cap, /*is_swa=*/false, /*apply_rope=*/false,
                config::ROPE_THETA, config::QK_SCALE_FACTOR, config::RMS_NORM_EPS, B, stream_);
            launch_muse_gqa_gated_q8_fp8kv_batch_dev(
                d_q_, kc_fp8, vc_fp8, sc_fp8, d_attn_gate_, d_attn_q8_, d_pos0_,
                N_Q, N_KV, HD, cap, attn_scale, B, stream_, use_fp8,
                d_mlp_gate_, reinterpret_cast<float2*>(d_mlp_up_));
        } else {
            launch_muse_qk_norm_rope_kv_store_batch_dev(
                d_q_, d_k_, d_v_, kc, vc, d_pos0_,
                N_Q, N_KV, HD, cap, is_swa, /*apply_rope=*/is_swa,
                config::ROPE_THETA, config::QK_SCALE_FACTOR, config::RMS_NORM_EPS, B, stream_);

            static_assert(
                static_cast<size_t>(MAX_BATCH) * N_Q * 4 * HD <= static_cast<size_t>(MAX_BATCH) * I,
                "TP=1 d_mlp_gate_ scratch too small for Split-K WMMA Prefill (B<=256, B*splits<=1024)");
            launch_muse_gqa_gated_q8_batch_dev(
                d_q_, kc, vc, d_attn_gate_, d_attn_q8_, d_pos0_,
                N_Q, N_KV, HD, cap, static_cast<int32_t>(config::SLIDING_WINDOW),
                is_swa, attn_scale, B, stream_, use_fp8,
                is_swa ? nullptr : d_mlp_gate_,
                is_swa ? nullptr : reinterpret_cast<float2*>(d_mlp_up_));
        }

        // 2d. Output projection o_proj (FP8 WMMA for B>=32, DP4A/INT8-WMMA for B<32)
        if (use_fp8) {
            if (wperm_enabled_) {
                kernels::wmma::launch_gemm_rocmfp4_wperm_fp8_batch(weight_ptr(lw.o_proj), d_attn_q8_, d_attn_out_, H, Q, B, stream_);
            } else {
                kernels::wmma::launch_gemm_rocmfp4_fp8_batch(weight_ptr(lw.o_proj), d_attn_q8_, d_attn_out_, H, Q, B, stream_);
            }
        } else {
            if (wperm_enabled_) {
                launch_gemv_rocmfp4_wperm_q8_batch(
                    weight_ptr(lw.o_proj), d_attn_q8_, d_attn_out_, H, Q, B, stream_);
            } else {
                launch_gemv_rocmfp4_fast_q8_batch(
                    weight_ptr(lw.o_proj), d_attn_q8_, d_attn_out_, H, Q, B, stream_);
            }
        }

        // 2e. Fused Post-Attention Centered RMSNorm + Residual Add + Pre-FFN Centered RMSNorm + Q8/FP8
        launch_muse_post_norm_add_pre_norm_q8_batch(
            d_x_, d_attn_out_,
            static_cast<const float*>(weight_ptr(lw.post_attention_layernorm)),
            static_cast<const float*>(weight_ptr(lw.pre_feedforward_layernorm)),
            d_x_q8_, H, config::POST_NORM_EPS, config::RMS_NORM_EPS, B, stream_, use_fp8,
            nullptr, mlp_rot128_[l]);

        // 2f+2g. MLP Gate + Up projections (+ fused SwiGLU + Q8 when WPERM DP4A/WMMA)
        if (mlp_is_3bit_[l]) {
            if (use_fp8) {
                launch_gemm_3bit_wperm_fp8_pair_batch(
                    weight_ptr(lw.mlp_gate_proj), d_mlp_gate_, I,
                    weight_ptr(lw.mlp_up_proj), d_mlp_up_, I,
                    d_x_q8_, H, B, mlp_gate_g32_[l], stream_);
                launch_muse_swiglu_q8_batch(d_mlp_gate_, d_mlp_up_, d_mlp_q8_, I, B, stream_, true, mlp_rot128_[l]);
            } else if (fused_mlp_enabled_ && B <= MAX_VERIFY_BATCH) {
                launch_gemv_3bit_wperm_q8_swiglu_q8_batch(
                    weight_ptr(lw.mlp_gate_proj), weight_ptr(lw.mlp_up_proj),
                    d_x_q8_, d_mlp_q8_, I, H, B, mlp_gate_g32_[l], mlp_rot128_[l], stream_);
            } else {
                launch_gemv_3bit_wperm_q8_pair_batch(
                    weight_ptr(lw.mlp_gate_proj), d_mlp_gate_, I,
                    weight_ptr(lw.mlp_up_proj), d_mlp_up_, I,
                    d_x_q8_, H, B, mlp_gate_g32_[l], stream_);
                launch_muse_swiglu_q8_batch(d_mlp_gate_, d_mlp_up_, d_mlp_q8_, I, B, stream_, false, mlp_rot128_[l]);
            }

            // 2h. MLP Down projection (3-bit WPERM)
            if (use_fp8) {
                launch_gemm_3bit_wperm_fp8_batch(
                    weight_ptr(lw.mlp_down_proj), d_mlp_q8_, d_mlp_out_, H, I, B, mlp_down_g32_[l], stream_);
            } else {
                launch_gemv_3bit_wperm_q8_batch(
                    weight_ptr(lw.mlp_down_proj), d_mlp_q8_, d_mlp_out_, H, I, B, mlp_down_g32_[l], stream_);
            }
        } else {
            if (use_fp8) {
                if (wperm_enabled_) {
                    kernels::wmma::launch_gemm_rocmfp4_wperm_fp8_pair_batch(
                        weight_ptr(lw.mlp_gate_proj), d_mlp_gate_, I,
                        weight_ptr(lw.mlp_up_proj), d_mlp_up_, I,
                        d_x_q8_, H, B, stream_);
                } else {
                    kernels::wmma::launch_gemm_rocmfp4_fp8_batch(weight_ptr(lw.mlp_gate_proj), d_x_q8_, d_mlp_gate_, I, H, B, stream_);
                    kernels::wmma::launch_gemm_rocmfp4_fp8_batch(weight_ptr(lw.mlp_up_proj), d_x_q8_, d_mlp_up_, I, H, B, stream_);
                }
                launch_muse_swiglu_q8_batch(d_mlp_gate_, d_mlp_up_, d_mlp_q8_, I, B, stream_, true);
            } else if (wperm_enabled_ && fused_mlp_enabled_ && B <= MAX_VERIFY_BATCH) {
                launch_gemv_rocmfp4_wperm_q8_swiglu_q8_batch(
                    weight_ptr(lw.mlp_gate_proj), weight_ptr(lw.mlp_up_proj),
                    d_x_q8_, d_mlp_q8_, I, H, B, stream_);
            } else {
                if (wperm_enabled_) {
                    launch_gemv_rocmfp4_wperm_q8_pair_batch(
                        weight_ptr(lw.mlp_gate_proj), d_mlp_gate_, I,
                        weight_ptr(lw.mlp_up_proj), d_mlp_up_, I,
                        d_x_q8_, H, B, stream_);
                } else {
                    launch_gemv_rocmfp4_fast_q8_pair_batch(
                        weight_ptr(lw.mlp_gate_proj), d_mlp_gate_, I,
                        weight_ptr(lw.mlp_up_proj), d_mlp_up_, I,
                        d_x_q8_, H, B, stream_);
                }
                launch_muse_swiglu_q8_batch(d_mlp_gate_, d_mlp_up_, d_mlp_q8_, I, B, stream_, false);
            }

            // 2h. MLP Down projection
            if (use_fp8) {
                if (wperm_enabled_) {
                    kernels::wmma::launch_gemm_rocmfp4_wperm_fp8_batch(weight_ptr(lw.mlp_down_proj), d_mlp_q8_, d_mlp_out_, H, I, B, stream_);
                } else {
                    kernels::wmma::launch_gemm_rocmfp4_fp8_batch(weight_ptr(lw.mlp_down_proj), d_mlp_q8_, d_mlp_out_, H, I, B, stream_);
                }
            } else {
                if (wperm_enabled_) {
                    launch_gemv_rocmfp4_wperm_q8_batch(
                        weight_ptr(lw.mlp_down_proj), d_mlp_q8_, d_mlp_out_, H, I, B, stream_);
                } else {
                    launch_gemv_rocmfp4_fast_q8_batch(
                        weight_ptr(lw.mlp_down_proj), d_mlp_q8_, d_mlp_out_, H, I, B, stream_);
                }
            }
        }

        // Resolve optional post-layer aux hidden tap for DFlash-2 target_layer_ids = {1, 13, 25, 37, 49}
        float* tap_dst = nullptr;
        if (!is_fork && d_aux_hidden_ != nullptr) {
            static const int32_t tap_off = []() {
                const char* e = std::getenv("ARKUNA_MUSE_DFLASH_TAP");
                return e ? std::atoi(e) : 0;
            }();
            for (int32_t t = 0; t < spec::MuseGlimmerDFlash2Drafter::NUM_AUX; ++t) {
                if (l == spec::MuseGlimmerDFlash2Drafter::TARGET_LAYER_IDS[t] + tap_off) {
                    tap_dst = d_aux_hidden_ + static_cast<size_t>(t) * MAX_BATCH * H;
                    break;
                }
            }
        }

        // 2i. Post-FFN Centered RMSNorm + Residual Add (+ fused next layer's input_layernorm -> Q8/FP8 + optional tap)
        if (l + 1 < static_cast<int32_t>(config::NUM_HIDDEN_LAYERS)) {
            launch_muse_post_norm_add_pre_norm_q8_batch(
                d_x_, d_mlp_out_,
                static_cast<const float*>(weight_ptr(lw.post_feedforward_layernorm)),
                static_cast<const float*>(weight_ptr(layer_spans_[l + 1].input_layernorm)),
                d_x_q8_, H, config::POST_NORM_EPS, config::RMS_NORM_EPS, B, stream_, use_fp8, tap_dst);
        } else {
            launch_muse_post_norm_residual_add_batch(
                d_x_, d_mlp_out_,
                static_cast<const float*>(weight_ptr(lw.post_feedforward_layernorm)),
                H, config::POST_NORM_EPS, B, stream_, tap_dst);
        }
    }

    // 3. Final Standard RMSNorm (NO +1 offset) + LM-Head (BF16 / Q8_0 / ROCmFP4) + output_multiplier + tanh softcap
    if (compute_logits) {
        if (lm_head_mode_ == 1 && d_lm_head_quant_ != nullptr) {
            launch_muse_rmsnorm_q8_batch(
                d_x_, static_cast<const float*>(weight_ptr(span_output_norm_)),
                d_x_q8_, H, config::RMS_NORM_EPS, B, stream_);
            kernels::wmma::launch_gemm_q8_0_q8_batch(
                d_lm_head_quant_, d_x_q8_, d_logits_, V, H, B, stream_);
            launch_muse_logit_softcap_inplace(
                d_logits_, static_cast<int64_t>(B) * V,
                config::OUTPUT_MULTIPLIER, config::FINAL_LOGIT_SOFTCAPPING, stream_);
        } else if (lm_head_mode_ == 2 && d_lm_head_quant_ != nullptr) {
            launch_muse_rmsnorm_q8_batch(
                d_x_, static_cast<const float*>(weight_ptr(span_output_norm_)),
                d_x_q8_, H, config::RMS_NORM_EPS, B, stream_);
            if (wperm_enabled_) {
                launch_gemv_rocmfp4_wperm_q8_batch(
                    d_lm_head_quant_, d_x_q8_, d_logits_, V, H, B, stream_);
            } else {
                launch_gemv_rocmfp4_fast_q8_batch(
                    d_lm_head_quant_, d_x_q8_, d_logits_, V, H, B, stream_);
            }
            launch_muse_logit_softcap_inplace(
                d_logits_, static_cast<int64_t>(B) * V,
                config::OUTPUT_MULTIPLIER, config::FINAL_LOGIT_SOFTCAPPING, stream_);
        } else {
            launch_rmsnorm(
                d_x_,
                static_cast<const float*>(weight_ptr(span_output_norm_)),
                d_norm_out_, B, H, config::RMS_NORM_EPS, stream_);
            launch_muse_lm_head_bf16_softcap_batch(
                static_cast<const uint16_t*>(weight_ptr(span_lm_head_)),
                d_norm_out_, d_logits_, V, H,
                config::OUTPUT_MULTIPLIER, config::FINAL_LOGIT_SOFTCAPPING, B, stream_);
        }
    }
}

void MuseGlimmerEngine::run_prefill_batch(
    const int32_t* token_ids,
    int32_t pos,
    int32_t B,
    hipGraphExec_t& graph_exec)
{
    note_vram_write(pos);
    if (B <= 32) {
        launch_set_batch_tokens_pos(d_tokens_, d_pos0_, token_ids, B, pos, stream_);
    } else {
        auto& buf = h_tokens_staging_[staging_slot_];
        staging_slot_ ^= 1;
        std::memcpy(buf.data(), token_ids, static_cast<size_t>(B) * sizeof(int32_t));
        ARKUNA_HIP_CHECK(hipMemcpyAsync(
            d_tokens_, buf.data(), static_cast<size_t>(B) * sizeof(int32_t),
            hipMemcpyHostToDevice, stream_));
        launch_set_batch_tokens_pos(d_tokens_, d_pos0_, token_ids, 1, pos, stream_);
    }
    if (tp_size_ == 2) {
        const int gslot = (B == 4) ? G_PREFILL_4 :
                          (B == 8) ? G_PREFILL_8 :
                          (B == 16) ? G_PREFILL_16 :
                          (B == 32) ? G_PREFILL_32 :
                          (B == 128) ? G_PREFILL_128 : G_PREFILL_256;
        dispatch_tp2_forward(B, /*compute_logits=*/false, gslot);
    } else if (!use_hip_graph_) {
        run_forward_batch(B, /*compute_logits=*/false);
    } else {
        if (!graph_exec) {
            hipGraph_t graph = nullptr;
            ARKUNA_HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeGlobal));
            run_forward_batch(B, /*compute_logits=*/false);
            ARKUNA_HIP_CHECK(hipStreamEndCapture(stream_, &graph));
            ARKUNA_HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
            ARKUNA_HIP_CHECK(hipGraphDestroy(graph));
        }
        ARKUNA_HIP_CHECK(hipGraphLaunch(graph_exec, stream_));
    }
    if (dflash2_.is_initialized()) {
        ingest_dflash_hidden(B, pos);
    }
}

void MuseGlimmerEngine::step_prefill_batch4(const int32_t* token_ids, int32_t pos) {
    run_prefill_batch(token_ids, pos, 4, prefill4_graph_exec_);
}

void MuseGlimmerEngine::step_prefill_batch8(const int32_t* token_ids, int32_t pos) {
    run_prefill_batch(token_ids, pos, 8, prefill8_graph_exec_);
}

void MuseGlimmerEngine::step_prefill_batch16(const int32_t* token_ids, int32_t pos) {
    run_prefill_batch(token_ids, pos, 16, prefill16_graph_exec_);
}

void MuseGlimmerEngine::step_prefill_batch32(const int32_t* token_ids, int32_t pos) {
    run_prefill_batch(token_ids, pos, 32, prefill32_graph_exec_);
}

void MuseGlimmerEngine::step_prefill_batch128(const int32_t* token_ids, int32_t pos) {
    run_prefill_batch(token_ids, pos, 128, prefill128_graph_exec_);
}

void MuseGlimmerEngine::step_prefill_batch512(const int32_t* token_ids, int32_t pos) {
    run_prefill_batch(token_ids, pos, 256, prefill256_graph_exec_);
    run_prefill_batch(token_ids + 256, pos + 256, 256, prefill256_graph_exec_);
}

void MuseGlimmerEngine::step_forward(int32_t token_id, int32_t pos, bool compute_logits) {
    note_vram_write(pos);
    launch_set_batch_tokens_pos(d_tokens_, d_pos0_, &token_id, 1, pos, stream_);
    if (tp_size_ == 2) {
        dispatch_tp2_forward(1, compute_logits, compute_logits ? G_DECODE_LOGITS : G_DECODE_NOLOGITS);
    } else if (!use_hip_graph_) {
        run_forward_batch(1, compute_logits);
    } else {
        hipGraphExec_t& exec = compute_logits ? decode_graph_exec_ : decode_nologits_graph_exec_;
        if (!exec) {
            hipGraph_t graph = nullptr;
            ARKUNA_HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeGlobal));
            run_forward_batch(1, compute_logits);
            ARKUNA_HIP_CHECK(hipStreamEndCapture(stream_, &graph));
            ARKUNA_HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            ARKUNA_HIP_CHECK(hipGraphDestroy(graph));
        }
        ARKUNA_HIP_CHECK(hipGraphLaunch(exec, stream_));
    }
    if (dflash2_.is_initialized()) {
        ingest_dflash_hidden(1, pos);
    }
}

int32_t MuseGlimmerEngine::step_decode_greedy(int32_t token_id, int32_t pos) {
    note_vram_write(pos);
    const uint64_t step_seed = sampling_cfg_.seed + (++sample_step_counter_);
    const bool full_mode = needs_full_logits();
    if (collect_logprobs_ && !d_step_logprobs_) {
        ARKUNA_HIP_CHECK(hipMalloc(&d_step_logprobs_, MAX_VERIFY_BATCH * sizeof(float)));
    }
    if (tp_size_ == 2 && !full_mode) {
        launch_set_batch_tokens_pos(d_tokens_, d_pos0_, &token_id, 1, pos, stream_);
        dispatch_tp2_forward(1, true, G_DECODE_TOPK, /*topk_only=*/true);
        if (dflash2_.is_initialized()) {
            ingest_dflash_hidden(1, pos);
        }
        launch_muse_tp2_sample_from_merged_topk(
            d_topk_merged_, nullptr, nullptr, 0, tp2_topk_k_, sampling_cfg_, step_seed,
            d_sample_tok_, nullptr, nullptr, stream_);
    } else {
        step_forward(token_id, pos, /*compute_logits=*/true);
        apply_logits_filters_if_needed(1, nullptr);
        launch_sample_single_f32(
            d_logits_, static_cast<int32_t>(config::VOCAB_SIZE),
            sampling_cfg_, step_seed, d_sample_tok_, nullptr, stream_,
            collect_logprobs_ ? d_step_logprobs_ : nullptr);
    }
    int32_t* h_tok = h_pin_spec_ + MAX_VERIFY_BATCH + 1;
    ARKUNA_HIP_CHECK(hipMemcpyAsync(h_tok, d_sample_tok_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
    if (collect_logprobs_) {
        last_step_logprobs_.resize(1);
        ARKUNA_HIP_CHECK(hipMemcpyAsync(
            last_step_logprobs_.data(), d_step_logprobs_, sizeof(float), hipMemcpyDeviceToHost, stream_));
    }
    ARKUNA_HIP_CHECK(hipStreamSynchronize(stream_));
    return *h_tok;
}

void MuseGlimmerEngine::run_verify_graph_only(int32_t B) {
    if (tp_size_ == 2) {
        const int gslot = (B == 1) ? G_DECODE_TOPK : (G_VERIFY_TOPK_BASE + B);
        dispatch_tp2_forward(B, true, gslot, /*topk_only=*/true);
        return;
    }
    if (!use_hip_graph_) {
        run_forward_batch(B, true);
        return;
    }
    hipGraphExec_t& exec = (B == 1) ? decode_graph_exec_ : verify_graph_exec_[B];
    if (!exec) {
        hipGraph_t graph = nullptr;
        ARKUNA_HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeGlobal));
        run_forward_batch(B, true);
        ARKUNA_HIP_CHECK(hipStreamEndCapture(stream_, &graph));
        ARKUNA_HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        ARKUNA_HIP_CHECK(hipGraphDestroy(graph));
    }
    ARKUNA_HIP_CHECK(hipGraphLaunch(exec, stream_));
}

void MuseGlimmerEngine::step_verify_batch(
    const int32_t* token_ids,
    int32_t pos,
    int32_t B,
    int32_t* out_argmax)
{
    if (B < 1 || B > MAX_VERIFY_BATCH) {
        throw std::invalid_argument("MuseGlimmerEngine::step_verify_batch: B must be in [1, 16]");
    }
    note_vram_write(pos);
    if (B == 1) {
        step_forward(token_ids[0], pos, true);
    } else if (tp_size_ == 2 && (out_argmax != nullptr || needs_full_logits())) {
        launch_set_batch_tokens_pos(d_tokens_, d_pos0_, token_ids, B, pos, stream_);
        dispatch_tp2_forward(B, true, G_VERIFY_BASE + B, /*topk_only=*/false);
    } else {
        launch_set_batch_tokens_pos(d_tokens_, d_pos0_, token_ids, B, pos, stream_);
        run_verify_graph_only(B);
    }

    if (out_argmax) {
        runtime::SamplingConfig greedy_cfg{};
        for (int32_t b = 0; b < B; ++b) {
            launch_sample_single_f32(
                d_logits_ + static_cast<size_t>(b) * config::VOCAB_SIZE,
                static_cast<int32_t>(config::VOCAB_SIZE),
                greedy_cfg, 0ULL, d_accepted_ + b, nullptr, stream_);
        }
        ARKUNA_HIP_CHECK(hipMemcpyAsync(out_argmax, d_accepted_, B * sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
        ARKUNA_HIP_CHECK(hipStreamSynchronize(stream_));
    }
}

std::vector<int32_t> MuseGlimmerEngine::step_speculative_mtp(
    int32_t& io_cur_tok,
    int32_t& io_pos,
    int32_t draft_len)
{
    if (dflash2_.is_initialized() && draft_len > 0) {
        note_vram_write(io_pos);
        const int32_t max_d = std::clamp<int32_t>(draft_len, 1, MAX_VERIFY_BATCH - 1);
        int32_t D = max_d;
        if (adaptive_d_enabled_ && max_d >= 5) {
            // Denominator-invariant expected match length prevents D=11 <-> D=4 sawtooth oscillation
            const float mid_len = (tp_size_ == 2) ? 3.2f : 2.6f;
            const float hi_len  = (tp_size_ == 2) ? 6.2f : 5.4f;
            if (last_full_hit_ || ema_accept_len_ >= hi_len) {
                D = max_d;
            } else if (ema_accept_len_ >= mid_len) {
                D = std::min<int32_t>(max_d, 7);
            } else {
                D = 4; // B=5 pure fast DP4A tier (avoids B>=6 WMMA step jump)
            }
        }
        const int32_t orig_pos = io_pos;
        const bool full_mode = needs_full_logits();
        if (tp_size_ == 2 && full_mode && dflash2_.is_tp2()) {
            std::vector<int32_t> draft_toks;
            dispatch_tp2_draft_only(io_cur_tok, orig_pos, D, draft_toks);
            return step_speculative_external(io_cur_tok, io_pos, draft_toks.data(),
                                             static_cast<int32_t>(draft_toks.size()), false);
        }
        int32_t used_d = D;
        if (collect_logprobs_ && !d_step_logprobs_) {
            ARKUNA_HIP_CHECK(hipMalloc(&d_step_logprobs_, MAX_VERIFY_BATCH * sizeof(float)));
        }
        if (dflash2_.is_tp2()) {
            dispatch_tp2_spec_step(io_cur_tok, orig_pos, used_d);
        } else {
            const int32_t eff_lm_mode = (tp_size_ == 2) ? 0 : ((lm_head_mode_ == 2 && wperm_enabled_) ? 3 : lm_head_mode_);
            used_d = dflash2_.draft_block_async(
                io_cur_tok, orig_pos, D, weights_, stream_,
                (tp_size_ == 2) ? nullptr : d_lm_head_quant_,
                eff_lm_mode,
                (tp_size_ == 2) ? d_tp_token_embd_ : static_cast<const uint16_t*>(weight_ptr(span_token_embd_)),
                (tp_size_ == 2) ? d_tp_lm_head_bf16_ : static_cast<const uint16_t*>(weight_ptr(span_lm_head_)));
            launch_muse_prepare_spec_verify_dev(
                d_tokens_, d_pos0_,
                dflash2_.draft_params_device_ptr(),
                dflash2_.draft_tokens_device_ptr(),
                used_d, stream_);
            run_verify_graph_only(1 + used_d);
        }

        const uint64_t step_seed = sampling_cfg_.seed + (++sample_step_counter_);
        if (tp_size_ == 2 && !full_mode) {
            launch_muse_tp2_sample_from_merged_topk(
                d_topk_merged_, dflash2_.draft_tokens_device_ptr(), nullptr, used_d, tp2_topk_k_,
                sampling_cfg_, step_seed, d_accepted_, d_matched_, nullptr, stream_);
        } else {
            apply_logits_filters_if_needed(1 + used_d, dflash2_.draft_tokens_device_ptr());
            launch_rejection_sample_batch_f32(
                d_logits_, dflash2_.draft_tokens_device_ptr(), nullptr,
                static_cast<int32_t>(config::VOCAB_SIZE), used_d,
                sampling_cfg_, step_seed, d_accepted_, d_matched_, stream_,
                collect_logprobs_ ? d_step_logprobs_ : nullptr);
        }

        ARKUNA_HIP_CHECK(hipMemcpyAsync(
            h_pin_spec_, d_spec_out_, (MAX_VERIFY_BATCH + 1) * sizeof(int32_t),
            hipMemcpyDeviceToHost, stream_));
        if (collect_logprobs_) {
            last_step_logprobs_.resize(static_cast<size_t>(1 + used_d));
            ARKUNA_HIP_CHECK(hipMemcpyAsync(
                last_step_logprobs_.data(), d_step_logprobs_,
                static_cast<size_t>(1 + used_d) * sizeof(float), hipMemcpyDeviceToHost, stream_));
        }
        ARKUNA_HIP_CHECK(hipStreamSynchronize(stream_));

        const int32_t h_matched = h_pin_spec_[MAX_VERIFY_BATCH];
        const int32_t n_emit = h_matched + 1;
        if (collect_logprobs_) last_step_logprobs_.resize(static_cast<size_t>(n_emit));
        if (adaptive_d_enabled_ && max_d >= 5) {
            last_full_hit_ = (h_matched == used_d);
            const float obs_len = last_full_hit_
                ? (static_cast<float>(h_matched) + 1.5f)
                : static_cast<float>(h_matched);
            ema_accept_len_ = 0.70f * ema_accept_len_ + 0.30f * obs_len;
        }
        ingest_dflash_hidden(n_emit, orig_pos);
        last_spec_valid_ = true;
        last_spec_pos_ = orig_pos;
        last_spec_committed_ = n_emit;

        std::vector<int32_t> out(h_pin_spec_, h_pin_spec_ + n_emit);
        io_cur_tok = out.back();
        io_pos = orig_pos + n_emit;
        return out;
    }
    int32_t next = step_decode_greedy(io_cur_tok, io_pos);
    io_cur_tok = next;
    io_pos += 1;
    return {next};
}

std::vector<int32_t> MuseGlimmerEngine::step_speculative_external(
    int32_t& io_cur_tok,
    int32_t& io_pos,
    const int32_t* draft_toks,
    int32_t draft_len,
    bool sync_mtp_state)
{
    (void)sync_mtp_state;
    const int32_t D = std::clamp<int32_t>(draft_len, 0, MAX_VERIFY_BATCH - 1);
    if (D == 0) {
        int32_t next = step_decode_greedy(io_cur_tok, io_pos);
        io_cur_tok = next;
        io_pos += 1;
        return {next};
    }

    int32_t batch_toks[MAX_VERIFY_BATCH];
    batch_toks[0] = io_cur_tok;
    for (int32_t i = 0; i < D; ++i) batch_toks[1 + i] = draft_toks[i];
    const int32_t B = 1 + D;
    const int32_t orig_pos = io_pos;

    step_verify_batch(batch_toks, orig_pos, B, nullptr);

    ARKUNA_HIP_CHECK(hipMemcpyAsync(d_draft_toks_, draft_toks, D * sizeof(int32_t), hipMemcpyHostToDevice, stream_));
    const uint64_t step_seed = sampling_cfg_.seed + (++sample_step_counter_);
    const bool full_mode = needs_full_logits();
    if (collect_logprobs_ && !d_step_logprobs_) {
        ARKUNA_HIP_CHECK(hipMalloc(&d_step_logprobs_, MAX_VERIFY_BATCH * sizeof(float)));
    }
    if (tp_size_ == 2 && !full_mode) {
        launch_muse_tp2_sample_from_merged_topk(
            d_topk_merged_, d_draft_toks_, nullptr, D, tp2_topk_k_,
            sampling_cfg_, step_seed, d_accepted_, d_matched_, nullptr, stream_);
    } else {
        apply_logits_filters_if_needed(B, d_draft_toks_);
        launch_rejection_sample_batch_f32(
            d_logits_, d_draft_toks_, nullptr,
            static_cast<int32_t>(config::VOCAB_SIZE), D,
            sampling_cfg_, step_seed, d_accepted_, d_matched_, stream_,
            collect_logprobs_ ? d_step_logprobs_ : nullptr);
    }

    ARKUNA_HIP_CHECK(hipMemcpyAsync(
        h_pin_spec_, d_spec_out_, (MAX_VERIFY_BATCH + 1) * sizeof(int32_t),
        hipMemcpyDeviceToHost, stream_));
    if (collect_logprobs_) {
        last_step_logprobs_.resize(static_cast<size_t>(B));
        ARKUNA_HIP_CHECK(hipMemcpyAsync(
            last_step_logprobs_.data(), d_step_logprobs_,
            static_cast<size_t>(B) * sizeof(float), hipMemcpyDeviceToHost, stream_));
    }
    ARKUNA_HIP_CHECK(hipStreamSynchronize(stream_));

    const int32_t h_matched = h_pin_spec_[MAX_VERIFY_BATCH];
    const int32_t n_emit = h_matched + 1;
    if (collect_logprobs_) last_step_logprobs_.resize(static_cast<size_t>(n_emit));
    if (dflash2_.is_initialized()) {
        ingest_dflash_hidden(n_emit, orig_pos);
    }
    last_spec_valid_ = true;
    last_spec_pos_ = orig_pos;
    last_spec_committed_ = n_emit;

    std::vector<int32_t> out(h_pin_spec_, h_pin_spec_ + n_emit);
    io_cur_tok = out.back();
    io_pos = orig_pos + n_emit;
    return out;
}

bool MuseGlimmerEngine::truncate_last_spec_step(int32_t keep_forwarded) {
    if (!last_spec_valid_ || keep_forwarded < 1 || keep_forwarded > last_spec_committed_) {
        return false;
    }
    // Pure KV-cache Transformer: KV positions [last_spec_pos_ .. last_spec_pos_ + keep_forwarded)
    // were already written causally during verify; caller saves slot at end_pos.
    last_spec_committed_ = keep_forwarded;
    return true;
}

std::vector<int32_t> MuseGlimmerEngine::step_speculative_hybrid(
    int32_t& io_cur_tok,
    int32_t& io_pos,
    const std::vector<int32_t>& history,
    int32_t mtp_draft_len,
    const runtime::SuffixDraftConfig& suffix_cfg,
    bool* out_used_suffix)
{
    int32_t draft_buf[MAX_VERIFY_BATCH];
    const int32_t draft_len = runtime::find_suffix_draft(history, draft_buf, suffix_cfg);
    if (draft_len > 0) {
        if (out_used_suffix) *out_used_suffix = true;
        return step_speculative_external(io_cur_tok, io_pos, draft_buf, draft_len, true);
    }
    if (out_used_suffix) *out_used_suffix = false;
    return step_speculative_mtp(io_cur_tok, io_pos, mtp_draft_len > 0 ? mtp_draft_len : 7);
}

void MuseGlimmerEngine::copy_logits_to_host(std::vector<float>& out) const {
    out.resize(config::VOCAB_SIZE);
    ARKUNA_HIP_CHECK(hipMemcpyAsync(
        out.data(), d_logits_, config::VOCAB_SIZE * sizeof(float), hipMemcpyDeviceToHost, stream_));
    ARKUNA_HIP_CHECK(hipStreamSynchronize(stream_));
}

// ============================================================================
// Shared-Prefix Mini-Thought Fork (VRAM-resident K=2..8 parallel branches)
// ============================================================================
void MuseGlimmerEngine::destroy_fork_graphs() {
    if (tp_size_ == 2) {
        for (int r = 0; r < 2; ++r) {
            if (tp_[r].device_id < 0) continue;
            (void)hipSetDevice(tp_[r].device_id);
            if (tp_[r].stream) (void)hipStreamSynchronize(tp_[r].stream);
            for (int k = 1; k <= MAX_FORK_BRANCHES; ++k) {
                auto& g1 = tp_[r].graphs[G_FORK_BASE + k];
                if (g1) { (void)hipGraphExecDestroy(g1); g1 = nullptr; }
                auto& g2 = tp_[r].graphs[G_FORK_TOPK_BASE + k];
                if (g2) { (void)hipGraphExecDestroy(g2); g2 = nullptr; }
            }
        }
        if (tp_[0].device_id >= 0) (void)hipSetDevice(tp_[0].device_id);
    } else {
        if (stream_) (void)hipStreamSynchronize(stream_);
        for (auto& g : fork_graph_exec_) {
            if (g) { (void)hipGraphExecDestroy(g); g = nullptr; }
        }
    }
}

void MuseGlimmerEngine::free_fork_arena_rank(int rank) {
    auto& rs = tp_[rank];
    if (rs.device_id < 0) return;
    (void)hipSetDevice(rs.device_id);
    auto free_ptr = [](auto*& p) {
        if (p) { (void)hipFree(p); p = nullptr; }
    };
    free_ptr(rs.d_fork_k_swa);
    free_ptr(rs.d_fork_v_swa);
    free_ptr(rs.d_fork_k_full);
    free_ptr(rs.d_fork_v_full);
    free_ptr(rs.d_fork_k_full_fp8);
    free_ptr(rs.d_fork_v_full_fp8);
    free_ptr(rs.d_fork_sc_full_fp8);
    free_ptr(rs.d_fork_params);
    if (rs.h_pin_fork_params) { (void)hipHostFree(rs.h_pin_fork_params); rs.h_pin_fork_params = nullptr; }
}

void MuseGlimmerEngine::ensure_fork_arena_rank(int rank, int32_t k_cap, int32_t delta_cap) {
    auto& rs = tp_[rank];
    ARKUNA_HIP_CHECK(hipSetDevice(rs.device_id));
    if (rs.d_fork_k_swa != nullptr && fork_k_cap_ >= k_cap && fork_delta_cap_ >= delta_cap) {
        return;
    }
    free_fork_arena_rank(rank);
    constexpr size_t KV_LOC = config::KV_DIM / 2;
    constexpr size_t N_KV_LOC = config::NUM_KEY_VALUE_HEADS / 2;
    const size_t swa_elems = static_cast<size_t>(config::NUM_SWA_LAYERS) * k_cap * delta_cap * KV_LOC;
    const size_t full_elems = static_cast<size_t>(config::NUM_FULL_LAYERS) * k_cap * delta_cap * KV_LOC;
    const size_t sc_elems = static_cast<size_t>(config::NUM_FULL_LAYERS) * k_cap * delta_cap * N_KV_LOC;
    ARKUNA_HIP_CHECK(hipMalloc(&rs.d_fork_k_swa, swa_elems * sizeof(__half)));
    ARKUNA_HIP_CHECK(hipMalloc(&rs.d_fork_v_swa, swa_elems * sizeof(__half)));
    if (full_kv_fp8_) {
        ARKUNA_HIP_CHECK(hipMalloc(&rs.d_fork_k_full_fp8, full_elems * sizeof(uint8_t)));
        ARKUNA_HIP_CHECK(hipMalloc(&rs.d_fork_v_full_fp8, full_elems * sizeof(uint8_t)));
        ARKUNA_HIP_CHECK(hipMalloc(&rs.d_fork_sc_full_fp8, sc_elems * sizeof(float2)));
    } else {
        ARKUNA_HIP_CHECK(hipMalloc(&rs.d_fork_k_full, full_elems * sizeof(__half)));
        ARKUNA_HIP_CHECK(hipMalloc(&rs.d_fork_v_full, full_elems * sizeof(__half)));
    }
    ARKUNA_HIP_CHECK(hipMalloc(&rs.d_fork_params, 2 * sizeof(int32_t)));
    ARKUNA_HIP_CHECK(hipHostMalloc(
        reinterpret_cast<void**>(&rs.h_pin_fork_params), 2 * sizeof(int32_t), hipHostMallocNonCoherent));
}

void MuseGlimmerEngine::free_fork_arena_tp1() {
    auto free_ptr = [](auto*& p) {
        if (p) { (void)hipFree(p); p = nullptr; }
    };
    free_ptr(d_fork_k_swa_);
    free_ptr(d_fork_v_swa_);
    free_ptr(d_fork_k_full_);
    free_ptr(d_fork_v_full_);
    free_ptr(d_fork_k_full_fp8_);
    free_ptr(d_fork_v_full_fp8_);
    free_ptr(d_fork_sc_full_fp8_);
    free_ptr(d_fork_params_);
    if (h_pin_fork_params_) { (void)hipHostFree(h_pin_fork_params_); h_pin_fork_params_ = nullptr; }
    fork_k_cap_ = 0;
    fork_delta_cap_ = 0;
}

void MuseGlimmerEngine::ensure_fork_arena_tp1(int32_t k_cap, int32_t delta_cap) {
    ARKUNA_HIP_CHECK(hipSetDevice(device_id_));
    if (d_fork_k_swa_ != nullptr && fork_k_cap_ >= k_cap && fork_delta_cap_ >= delta_cap) {
        return;
    }
    destroy_fork_graphs();
    free_fork_arena_tp1();
    const size_t swa_elems = static_cast<size_t>(config::NUM_SWA_LAYERS) * k_cap * delta_cap * config::KV_DIM;
    const size_t full_elems = static_cast<size_t>(config::NUM_FULL_LAYERS) * k_cap * delta_cap * config::KV_DIM;
    const size_t sc_elems = static_cast<size_t>(config::NUM_FULL_LAYERS) * k_cap * delta_cap * config::NUM_KEY_VALUE_HEADS;
    ARKUNA_HIP_CHECK(hipMalloc(&d_fork_k_swa_, swa_elems * sizeof(__half)));
    ARKUNA_HIP_CHECK(hipMalloc(&d_fork_v_swa_, swa_elems * sizeof(__half)));
    if (full_kv_fp8_) {
        ARKUNA_HIP_CHECK(hipMalloc(&d_fork_k_full_fp8_, full_elems * sizeof(uint8_t)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_fork_v_full_fp8_, full_elems * sizeof(uint8_t)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_fork_sc_full_fp8_, sc_elems * sizeof(float2)));
    } else {
        ARKUNA_HIP_CHECK(hipMalloc(&d_fork_k_full_, full_elems * sizeof(__half)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_fork_v_full_, full_elems * sizeof(__half)));
    }
    ARKUNA_HIP_CHECK(hipMalloc(&d_fork_params_, 2 * sizeof(int32_t)));
    ARKUNA_HIP_CHECK(hipHostMalloc(
        reinterpret_cast<void**>(&h_pin_fork_params_), 2 * sizeof(int32_t), hipHostMallocNonCoherent));
    fork_k_cap_ = k_cap;
    fork_delta_cap_ = delta_cap;
}

void MuseGlimmerEngine::begin_fork_session(int32_t prefix_len, int32_t K, int32_t max_delta) {
    if (!initialized_) throw std::runtime_error("MuseGlimmerEngine::begin_fork_session: not initialized");
    if (K < 1 || K > MAX_FORK_BRANCHES) {
        throw std::invalid_argument("MuseGlimmerEngine::begin_fork_session: K must be in [1, 8]");
    }
    if (prefix_len < 0 || max_delta < 1 || prefix_len + max_delta > max_seq_len_) {
        throw std::invalid_argument("MuseGlimmerEngine::begin_fork_session: prefix_len + max_delta exceeds max_seq_len");
    }
    const int32_t target_k = std::max<int32_t>(
        fork_k_cap_, std::min<int32_t>(MAX_FORK_BRANCHES, std::max<int32_t>(4, K)));
    const int32_t target_delta = std::max<int32_t>(
        fork_delta_cap_,
        std::min<int32_t>(max_seq_len_, std::max<int32_t>(256, ((max_delta + 255) / 256) * 256)));

    if (d_fork_out_toks_ == nullptr) {
        ARKUNA_HIP_CHECK(hipSetDevice(tp_size_ == 2 ? tp_[0].device_id : device_id_));
        ARKUNA_HIP_CHECK(hipMalloc(&d_fork_out_toks_, static_cast<size_t>(MAX_FORK_BRANCHES) * sizeof(int32_t)));
        ARKUNA_HIP_CHECK(hipHostMalloc(
            reinterpret_cast<void**>(&h_pin_fork_toks_),
            static_cast<size_t>(MAX_FORK_BRANCHES) * sizeof(int32_t),
            hipHostMallocNonCoherent));
    }

    if (tp_size_ == 2) {
        const bool need_realloc = (tp_[0].d_fork_k_swa == nullptr || fork_k_cap_ < target_k || fork_delta_cap_ < target_delta);
        if (need_realloc) {
            destroy_fork_graphs();
        }
        tp_cmd_fork_k_ = target_k;
        tp_cmd_fork_delta_ = target_delta;
        tp_cmd_pos_ = prefix_len;
        send_worker_cmd(WorkerCmd::ALLOC_FORK_ARENA);
        ensure_fork_arena_rank(0, target_k, target_delta);
        fork_k_cap_ = std::max(fork_k_cap_, target_k);
        fork_delta_cap_ = std::max(fork_delta_cap_, target_delta);
        auto& rs0 = tp_[0];
        rs0.h_pin_fork_params[0] = prefix_len;
        rs0.h_pin_fork_params[1] = 0;
        ARKUNA_HIP_CHECK(hipMemcpyAsync(
            rs0.d_fork_params, rs0.h_pin_fork_params, 2 * sizeof(int32_t),
            hipMemcpyHostToDevice, rs0.stream));
        ARKUNA_HIP_CHECK(hipStreamSynchronize(rs0.stream));
    } else {
        ensure_fork_arena_tp1(target_k, target_delta);
        h_pin_fork_params_[0] = prefix_len;
        h_pin_fork_params_[1] = 0;
        ARKUNA_HIP_CHECK(hipMemcpyAsync(
            d_fork_params_, h_pin_fork_params_, 2 * sizeof(int32_t),
            hipMemcpyHostToDevice, stream_));
        ARKUNA_HIP_CHECK(hipStreamSynchronize(stream_));
    }

    fork_prefix_len_ = prefix_len;
    fork_active_k_ = K;
    fork_steps_done_ = 0;
    fork_session_active_ = true;
}

void MuseGlimmerEngine::step_fork_decode_batch(
    const int32_t* branch_toks,
    int32_t step,
    int32_t K,
    int32_t* out_next_toks)
{
    if (!fork_session_active_ || K < 1 || K > fork_active_k_ || step < 0 || step >= fork_delta_cap_) {
        throw std::invalid_argument("MuseGlimmerEngine::step_fork_decode_batch: invalid fork state or step");
    }
    const int32_t pos = fork_prefix_len_ + step;
    launch_set_batch_tokens_pos(d_tokens_, d_pos0_, branch_toks, K, pos, stream_);

    const bool use_topk = (tp_size_ == 2) && !needs_full_logits();
    if (tp_size_ == 2) {
        tp_cmd_fork_step_ = step;
        const int gslot = use_topk ? (G_FORK_TOPK_BASE + K) : (G_FORK_BASE + K);
        dispatch_tp2_forward(K, /*compute_logits=*/true, gslot, use_topk, /*is_fork=*/true);
    } else {
        h_pin_fork_params_[1] = step;
        ARKUNA_HIP_CHECK(hipMemcpyAsync(
            d_fork_params_ + 1, h_pin_fork_params_ + 1, sizeof(int32_t),
            hipMemcpyHostToDevice, stream_));
        if (!use_hip_graph_) {
            run_forward_batch(K, /*compute_logits=*/true, /*is_fork=*/true);
        } else {
            hipGraphExec_t& exec = fork_graph_exec_[K];
            if (!exec) {
                hipGraph_t graph = nullptr;
                ARKUNA_HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeGlobal));
                run_forward_batch(K, /*compute_logits=*/true, /*is_fork=*/true);
                ARKUNA_HIP_CHECK(hipStreamEndCapture(stream_, &graph));
                ARKUNA_HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                ARKUNA_HIP_CHECK(hipGraphDestroy(graph));
            }
            ARKUNA_HIP_CHECK(hipGraphLaunch(exec, stream_));
        }
    }

    const uint64_t step_seed = sampling_cfg_.seed + (++sample_step_counter_);
    if (use_topk) {
        launch_muse_tp2_sample_fork_from_merged_topk(
            d_topk_merged_, K, tp2_topk_k_, sampling_cfg_, step_seed, d_fork_out_toks_, stream_);
    } else {
        apply_logits_filters_if_needed(K, nullptr);
        constexpr size_t V = config::VOCAB_SIZE;
        for (int32_t b = 0; b < K; ++b) {
            const uint64_t b_seed = step_seed ^ (static_cast<uint64_t>(b + 1) * 0x9e3779b97f4a7c15ULL);
            launch_sample_single_f32(
                d_logits_ + static_cast<size_t>(b) * V,
                static_cast<int32_t>(V),
                sampling_cfg_,
                b_seed,
                d_fork_out_toks_ + b,
                nullptr,
                stream_);
        }
    }

    ARKUNA_HIP_CHECK(hipMemcpyAsync(
        h_pin_fork_toks_, d_fork_out_toks_, static_cast<size_t>(K) * sizeof(int32_t),
        hipMemcpyDeviceToHost, stream_));
    ARKUNA_HIP_CHECK(hipStreamSynchronize(stream_));
    if (out_next_toks != nullptr) {
        std::memcpy(out_next_toks, h_pin_fork_toks_, static_cast<size_t>(K) * sizeof(int32_t));
    }
    if (step + 1 > fork_steps_done_) {
        fork_steps_done_ = step + 1;
    }
}

void MuseGlimmerEngine::commit_fork_branch_rank(int rank, int32_t winner_branch, int32_t committed_len) {
    auto& rs = tp_[rank];
    ARKUNA_HIP_CHECK(hipSetDevice(rs.device_id));
    constexpr size_t KV_LOC = config::KV_DIM / 2;
    constexpr size_t N_KV_LOC = config::NUM_KEY_VALUE_HEADS / 2;
    const size_t swa_layer_stride = static_cast<size_t>(swa_capacity_) * KV_LOC;
    const size_t full_layer_stride = static_cast<size_t>(max_seq_len_) * KV_LOC;
    const size_t full_scale_stride = static_cast<size_t>(max_seq_len_) * N_KV_LOC;
    const size_t fork_swa_layer_stride = static_cast<size_t>(fork_k_cap_) * fork_delta_cap_ * KV_LOC;
    const size_t fork_full_layer_stride = static_cast<size_t>(fork_k_cap_) * fork_delta_cap_ * KV_LOC;
    const size_t fork_sc_layer_stride = static_cast<size_t>(fork_k_cap_) * fork_delta_cap_ * N_KV_LOC;
    const size_t branch_off = static_cast<size_t>(winner_branch) * fork_delta_cap_;

    // 1. SWA 39 layers (ring-buffer wrap-aware; keep at most last swa_capacity_ tokens)
    const int32_t swa_src_start = std::max<int32_t>(0, committed_len - swa_capacity_);
    const int32_t swa_copy_len = committed_len - swa_src_start;
    const int32_t dst_slot0 = (fork_prefix_len_ + swa_src_start) % swa_capacity_;
    const int32_t part1 = std::min<int32_t>(swa_copy_len, swa_capacity_ - dst_slot0);
    const int32_t part2 = swa_copy_len - part1;
    for (int32_t s = 0; s < static_cast<int32_t>(config::NUM_SWA_LAYERS); ++s) {
        const __half* src_k = rs.d_fork_k_swa + static_cast<size_t>(s) * fork_swa_layer_stride + (branch_off + swa_src_start) * KV_LOC;
        const __half* src_v = rs.d_fork_v_swa + static_cast<size_t>(s) * fork_swa_layer_stride + (branch_off + swa_src_start) * KV_LOC;
        __half* dst_k = rs.d_k_swa + static_cast<size_t>(s) * swa_layer_stride;
        __half* dst_v = rs.d_v_swa + static_cast<size_t>(s) * swa_layer_stride;
        if (part1 > 0) {
            ARKUNA_HIP_CHECK(hipMemcpyAsync(dst_k + static_cast<size_t>(dst_slot0) * KV_LOC, src_k,
                static_cast<size_t>(part1) * KV_LOC * sizeof(__half), hipMemcpyDeviceToDevice, rs.stream));
            ARKUNA_HIP_CHECK(hipMemcpyAsync(dst_v + static_cast<size_t>(dst_slot0) * KV_LOC, src_v,
                static_cast<size_t>(part1) * KV_LOC * sizeof(__half), hipMemcpyDeviceToDevice, rs.stream));
        }
        if (part2 > 0) {
            ARKUNA_HIP_CHECK(hipMemcpyAsync(dst_k, src_k + static_cast<size_t>(part1) * KV_LOC,
                static_cast<size_t>(part2) * KV_LOC * sizeof(__half), hipMemcpyDeviceToDevice, rs.stream));
            ARKUNA_HIP_CHECK(hipMemcpyAsync(dst_v, src_v + static_cast<size_t>(part1) * KV_LOC,
                static_cast<size_t>(part2) * KV_LOC * sizeof(__half), hipMemcpyDeviceToDevice, rs.stream));
        }
    }

    // 2. Full 13 layers (linear contiguous D2D copy)
    for (int32_t f = 0; f < static_cast<int32_t>(config::NUM_FULL_LAYERS); ++f) {
        if (full_kv_fp8_) {
            const uint8_t* src_k = rs.d_fork_k_full_fp8 + static_cast<size_t>(f) * fork_full_layer_stride + branch_off * KV_LOC;
            const uint8_t* src_v = rs.d_fork_v_full_fp8 + static_cast<size_t>(f) * fork_full_layer_stride + branch_off * KV_LOC;
            const float2*  src_s = rs.d_fork_sc_full_fp8 + static_cast<size_t>(f) * fork_sc_layer_stride + branch_off * N_KV_LOC;
            uint8_t* dst_k = rs.d_k_full_fp8 + static_cast<size_t>(f) * full_layer_stride + static_cast<size_t>(fork_prefix_len_) * KV_LOC;
            uint8_t* dst_v = rs.d_v_full_fp8 + static_cast<size_t>(f) * full_layer_stride + static_cast<size_t>(fork_prefix_len_) * KV_LOC;
            float2*  dst_s = rs.d_kv_full_scale + static_cast<size_t>(f) * full_scale_stride + static_cast<size_t>(fork_prefix_len_) * N_KV_LOC;
            ARKUNA_HIP_CHECK(hipMemcpyAsync(dst_k, src_k, static_cast<size_t>(committed_len) * KV_LOC, hipMemcpyDeviceToDevice, rs.stream));
            ARKUNA_HIP_CHECK(hipMemcpyAsync(dst_v, src_v, static_cast<size_t>(committed_len) * KV_LOC, hipMemcpyDeviceToDevice, rs.stream));
            ARKUNA_HIP_CHECK(hipMemcpyAsync(dst_s, src_s, static_cast<size_t>(committed_len) * N_KV_LOC * sizeof(float2), hipMemcpyDeviceToDevice, rs.stream));
        } else {
            const __half* src_k = rs.d_fork_k_full + static_cast<size_t>(f) * fork_full_layer_stride + branch_off * KV_LOC;
            const __half* src_v = rs.d_fork_v_full + static_cast<size_t>(f) * fork_full_layer_stride + branch_off * KV_LOC;
            __half* dst_k = rs.d_k_full + static_cast<size_t>(f) * full_layer_stride + static_cast<size_t>(fork_prefix_len_) * KV_LOC;
            __half* dst_v = rs.d_v_full + static_cast<size_t>(f) * full_layer_stride + static_cast<size_t>(fork_prefix_len_) * KV_LOC;
            ARKUNA_HIP_CHECK(hipMemcpyAsync(dst_k, src_k, static_cast<size_t>(committed_len) * KV_LOC * sizeof(__half), hipMemcpyDeviceToDevice, rs.stream));
            ARKUNA_HIP_CHECK(hipMemcpyAsync(dst_v, src_v, static_cast<size_t>(committed_len) * KV_LOC * sizeof(__half), hipMemcpyDeviceToDevice, rs.stream));
        }
    }
}

bool MuseGlimmerEngine::commit_fork_branch(int32_t winner_branch, int32_t committed_len) {
    if (!fork_session_active_ || winner_branch < 0 || winner_branch >= fork_active_k_ ||
        committed_len < 1 || committed_len > fork_steps_done_ ||
        fork_prefix_len_ + committed_len > max_seq_len_) {
        return false;
    }
    note_vram_write(fork_prefix_len_);
    last_spec_valid_ = false;

    if (tp_size_ == 2) {
        tp_cmd_fork_winner_ = winner_branch;
        tp_cmd_fork_len_ = committed_len;
        send_worker_cmd(WorkerCmd::COMMIT_FORK);
        commit_fork_branch_rank(0, winner_branch, committed_len);
        ARKUNA_HIP_CHECK(hipStreamSynchronize(tp_[0].stream));
    } else {
        ARKUNA_HIP_CHECK(hipSetDevice(device_id_));
        constexpr size_t KV = config::KV_DIM;
        constexpr size_t N_KV = config::NUM_KEY_VALUE_HEADS;
        const size_t swa_layer_stride = static_cast<size_t>(swa_capacity_) * KV;
        const size_t full_layer_stride = static_cast<size_t>(max_seq_len_) * KV;
        const size_t full_scale_stride = static_cast<size_t>(max_seq_len_) * N_KV;
        const size_t fork_swa_layer_stride = static_cast<size_t>(fork_k_cap_) * fork_delta_cap_ * KV;
        const size_t fork_full_layer_stride = static_cast<size_t>(fork_k_cap_) * fork_delta_cap_ * KV;
        const size_t fork_sc_layer_stride = static_cast<size_t>(fork_k_cap_) * fork_delta_cap_ * N_KV;
        const size_t branch_off = static_cast<size_t>(winner_branch) * fork_delta_cap_;

        const int32_t swa_src_start = std::max<int32_t>(0, committed_len - swa_capacity_);
        const int32_t swa_copy_len = committed_len - swa_src_start;
        const int32_t dst_slot0 = (fork_prefix_len_ + swa_src_start) % swa_capacity_;
        const int32_t part1 = std::min<int32_t>(swa_copy_len, swa_capacity_ - dst_slot0);
        const int32_t part2 = swa_copy_len - part1;
        for (int32_t s = 0; s < static_cast<int32_t>(config::NUM_SWA_LAYERS); ++s) {
            const __half* src_k = d_fork_k_swa_ + static_cast<size_t>(s) * fork_swa_layer_stride + (branch_off + swa_src_start) * KV;
            const __half* src_v = d_fork_v_swa_ + static_cast<size_t>(s) * fork_swa_layer_stride + (branch_off + swa_src_start) * KV;
            __half* dst_k = d_k_swa_ + static_cast<size_t>(s) * swa_layer_stride;
            __half* dst_v = d_v_swa_ + static_cast<size_t>(s) * swa_layer_stride;
            if (part1 > 0) {
                ARKUNA_HIP_CHECK(hipMemcpyAsync(dst_k + static_cast<size_t>(dst_slot0) * KV, src_k,
                    static_cast<size_t>(part1) * KV * sizeof(__half), hipMemcpyDeviceToDevice, stream_));
                ARKUNA_HIP_CHECK(hipMemcpyAsync(dst_v + static_cast<size_t>(dst_slot0) * KV, src_v,
                    static_cast<size_t>(part1) * KV * sizeof(__half), hipMemcpyDeviceToDevice, stream_));
            }
            if (part2 > 0) {
                ARKUNA_HIP_CHECK(hipMemcpyAsync(dst_k, src_k + static_cast<size_t>(part1) * KV,
                    static_cast<size_t>(part2) * KV * sizeof(__half), hipMemcpyDeviceToDevice, stream_));
                ARKUNA_HIP_CHECK(hipMemcpyAsync(dst_v, src_v + static_cast<size_t>(part1) * KV,
                    static_cast<size_t>(part2) * KV * sizeof(__half), hipMemcpyDeviceToDevice, stream_));
            }
        }
        for (int32_t f = 0; f < static_cast<int32_t>(config::NUM_FULL_LAYERS); ++f) {
            if (full_kv_fp8_) {
                const uint8_t* src_k = d_fork_k_full_fp8_ + static_cast<size_t>(f) * fork_full_layer_stride + branch_off * KV;
                const uint8_t* src_v = d_fork_v_full_fp8_ + static_cast<size_t>(f) * fork_full_layer_stride + branch_off * KV;
                const float2*  src_s = d_fork_sc_full_fp8_ + static_cast<size_t>(f) * fork_sc_layer_stride + branch_off * N_KV;
                uint8_t* dst_k = d_k_full_fp8_ + static_cast<size_t>(f) * full_layer_stride + static_cast<size_t>(fork_prefix_len_) * KV;
                uint8_t* dst_v = d_v_full_fp8_ + static_cast<size_t>(f) * full_layer_stride + static_cast<size_t>(fork_prefix_len_) * KV;
                float2*  dst_s = d_kv_full_scale_ + static_cast<size_t>(f) * full_scale_stride + static_cast<size_t>(fork_prefix_len_) * N_KV;
                ARKUNA_HIP_CHECK(hipMemcpyAsync(dst_k, src_k, static_cast<size_t>(committed_len) * KV, hipMemcpyDeviceToDevice, stream_));
                ARKUNA_HIP_CHECK(hipMemcpyAsync(dst_v, src_v, static_cast<size_t>(committed_len) * KV, hipMemcpyDeviceToDevice, stream_));
                ARKUNA_HIP_CHECK(hipMemcpyAsync(dst_s, src_s, static_cast<size_t>(committed_len) * N_KV * sizeof(float2), hipMemcpyDeviceToDevice, stream_));
            } else {
                const __half* src_k = d_fork_k_full_ + static_cast<size_t>(f) * fork_full_layer_stride + branch_off * KV;
                const __half* src_v = d_fork_v_full_ + static_cast<size_t>(f) * fork_full_layer_stride + branch_off * KV;
                __half* dst_k = d_k_full_ + static_cast<size_t>(f) * full_layer_stride + static_cast<size_t>(fork_prefix_len_) * KV;
                __half* dst_v = d_v_full_ + static_cast<size_t>(f) * full_layer_stride + static_cast<size_t>(fork_prefix_len_) * KV;
                ARKUNA_HIP_CHECK(hipMemcpyAsync(dst_k, src_k, static_cast<size_t>(committed_len) * KV * sizeof(__half), hipMemcpyDeviceToDevice, stream_));
                ARKUNA_HIP_CHECK(hipMemcpyAsync(dst_v, src_v, static_cast<size_t>(committed_len) * KV * sizeof(__half), hipMemcpyDeviceToDevice, stream_));
            }
        }
        ARKUNA_HIP_CHECK(hipStreamSynchronize(stream_));
    }
    return true;
}

} // namespace muse_glimmer
} // namespace models
} // namespace arkuna
