#include "arkuna/spec/muse_glimmer_dflash2.hpp"
#include "arkuna/kernels/dspark.hpp"
#include "arkuna/kernels/dflash2_aux.hpp"
#include "arkuna/kernels/wmma_gemm.hpp"
#include "arkuna/kernels/muse_glimmer.hpp"
#include "arkuna/models/muse_glimmer/config.hpp"
#include "arkuna/models/muse_glimmer/offsets.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <regex>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace arkuna {
namespace spec {

namespace {

template <typename T>
void alloc_dev(T** ptr, size_t count) {
    ARKUNA_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(ptr), count * sizeof(T)));
    ARKUNA_HIP_CHECK(hipMemset(*ptr, 0, count * sizeof(T)));
}

template <typename T>
void free_dev(T*& ptr) {
    if (ptr != nullptr) {
        (void)hipFree(ptr);
        ptr = nullptr;
    }
}

struct TensorOffset {
    uint64_t begin = 0;
    uint64_t end = 0;
};

std::unordered_map<std::string, TensorOffset> parse_safetensors_header(const std::string& hdr_json) {
    std::unordered_map<std::string, TensorOffset> out;
    static const std::regex re(
        "\"([^\"]+)\"\\s*:\\s*\\{[^\\}]*\"data_offsets\"\\s*:\\s*\\[\\s*(\\d+)\\s*,\\s*(\\d+)\\s*\\]");
    auto it = std::sregex_iterator(hdr_json.begin(), hdr_json.end(), re);
    auto end = std::sregex_iterator();
    for (; it != end; ++it) {
        const std::string name = (*it)[1].str();
        if (name == "__metadata__") continue;
        TensorOffset off;
        off.begin = std::stoull((*it)[2].str());
        off.end   = std::stoull((*it)[3].str());
        out[name] = off;
    }
    return out;
}

} // namespace

MuseGlimmerDFlash2Drafter::~MuseGlimmerDFlash2Drafter() {
    destroy();
}

void MuseGlimmerDFlash2Drafter::init(
    const std::string& safetensors_path,
    int device_id,
    int32_t max_seq_len)
{
    if (initialized_) destroy();
    device_id_ = device_id;
    tp_size_ = 1;
    max_seq_len_ = max_seq_len;
    kv_capacity_ = std::min<int32_t>(max_seq_len_, SLIDING_WINDOW + MAX_INGEST_B + 224);
    ARKUNA_HIP_CHECK(hipSetDevice(device_id_));

    int fd = ::open(safetensors_path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("Failed to open Muse-Glimmer DFlash2 safetensors: " + safetensors_path);
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        throw std::runtime_error("Failed to stat Muse-Glimmer DFlash2 safetensors: " + safetensors_path);
    }
    const size_t file_size = static_cast<size_t>(st.st_size);
    void* mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
        ::close(fd);
        throw std::runtime_error("Failed to mmap Muse-Glimmer DFlash2 safetensors: " + safetensors_path);
    }

    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, mapped, sizeof(hdr_len));
    std::string hdr_json(static_cast<const char*>(mapped) + 8, static_cast<size_t>(hdr_len));
    auto offsets = parse_safetensors_header(hdr_json);

    const uint8_t* payload_src = static_cast<const uint8_t*>(mapped) + 8 + hdr_len;
    blob_bytes_ = file_size - (8 + static_cast<size_t>(hdr_len));

    ARKUNA_HIP_CHECK(hipMalloc(&d_blob_, blob_bytes_));
    constexpr size_t CHUNK = 64ULL * 1024ULL * 1024ULL;
    void* staging = nullptr;
    ARKUNA_HIP_CHECK(hipHostMalloc(&staging, CHUNK));
    for (size_t off = 0; off < blob_bytes_; off += CHUNK) {
        const size_t n = std::min(CHUNK, blob_bytes_ - off);
        std::memcpy(staging, payload_src + off, n);
        ARKUNA_HIP_CHECK(hipMemcpy(
            static_cast<uint8_t*>(d_blob_) + off, staging, n, hipMemcpyHostToDevice));
    }
    (void)hipHostFree(staging);
    ::munmap(mapped, file_size);
    ::close(fd);

    auto get_bf16 = [&](const std::string& name) -> const uint16_t* {
        auto it = offsets.find(name);
        if (it == offsets.end()) {
            throw std::runtime_error("Missing required tensor in Muse-Glimmer DFlash2 safetensors: " + name);
        }
        return reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(d_blob_) + it->second.begin);
    };

    w_fc_          = get_bf16("fc.weight");
    w_hidden_norm_ = get_bf16("hidden_norm.weight");
    w_norm_        = get_bf16("norm.weight");
    w_sel_hproj_   = get_bf16("candidate_selector.hidden_projection.weight");
    w_sel_pred_cb_ = get_bf16("candidate_selector.predecessor_codebook");
    w_sel_succ_cb_ = get_bf16("candidate_selector.successor_codebook");

    for (int l = 0; l < NUM_LAYERS; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        layers_[l].input_layernorm          = get_bf16(p + "input_layernorm.weight");
        layers_[l].post_attention_layernorm = get_bf16(p + "post_attention_layernorm.weight");
        layers_[l].attn_conv_base           = get_bf16(p + "attention_conv.base_kernel");
        layers_[l].attn_conv_proj           = get_bf16(p + "attention_conv.kernel_projection.weight");
        layers_[l].mlp_conv_base            = get_bf16(p + "mlp_conv.base_kernel");
        layers_[l].mlp_conv_proj            = get_bf16(p + "mlp_conv.kernel_projection.weight");
        layers_[l].q_proj                   = get_bf16(p + "self_attn.q_proj.weight");
        layers_[l].k_proj                   = get_bf16(p + "self_attn.k_proj.weight");
        layers_[l].v_proj                   = get_bf16(p + "self_attn.v_proj.weight");
        layers_[l].o_proj                   = get_bf16(p + "self_attn.o_proj.weight");
        layers_[l].q_norm                   = get_bf16(p + "self_attn.q_norm.weight");
        layers_[l].k_norm                   = get_bf16(p + "self_attn.k_norm.weight");
        layers_[l].gate_proj                = get_bf16(p + "mlp.gate_proj.weight");
        layers_[l].up_proj                  = get_bf16(p + "mlp.up_proj.weight");
        layers_[l].down_proj                = get_bf16(p + "mlp.down_proj.weight");
    }

    // Phase 4 / Track A toggles: ARKUNA_DFLASH_FC_Q8=0 to disable Q8_0 fc (default 1), ARKUNA_DFLASH_2BIT_HEAD=0 (default 1)
    const char* fc_q8_env = std::getenv("ARKUNA_DFLASH_FC_Q8");
    fc_use_q8_ = (fc_q8_env == nullptr) || (std::atoi(fc_q8_env) != 0);
    const char* w2_env = std::getenv("ARKUNA_DFLASH_2BIT_HEAD");
    use_2bit_head_ = (w2_env == nullptr) || (std::atoi(w2_env) != 0);

    // In-VRAM quantization: fc (Q8_0 or ROCmFP4 WPERM), conv_proj (Q8_0), q/k/v/o/gate/up/down (ROCmFP4 WPERM)
    {
        auto q8_bytes = [](int32_t M, int32_t K) -> size_t {
            const size_t raw = static_cast<size_t>(M) * (K / 32) * sizeof(kernels::BlockQ8_0);
            return (raw + 255ULL) & ~255ULL;
        };
        auto fp4_bytes = [](int32_t M, int32_t K) -> size_t {
            const size_t raw = static_cast<size_t>(M) * (K / 32) * sizeof(kernels::BlockRoCmFP4Fast);
            return (raw + 255ULL) & ~255ULL;
        };
        const size_t fc_bytes = fc_use_q8_ ? q8_bytes(H, NUM_AUX * H) : fp4_bytes(H, NUM_AUX * H);
        const size_t per_layer =
            q8_bytes(CONV_DELTA_DIM, H) + q8_bytes(CONV_DELTA_DIM, H) +
            fp4_bytes(Q_DIM, H) + fp4_bytes(KV_DIM, H) + fp4_bytes(KV_DIM, H) +
            fp4_bytes(H, Q_DIM) + fp4_bytes(I, H) + fp4_bytes(I, H) + fp4_bytes(H, I);
        ARKUNA_HIP_CHECK(hipMalloc(&d_quant_weights_, fc_bytes + per_layer * NUM_LAYERS));

        const size_t max_fp4_bytes = std::max(fp4_bytes(H, NUM_AUX * H), fp4_bytes(I, H));
        void* d_wperm_tmp = nullptr;
        ARKUNA_HIP_CHECK(hipMalloc(&d_wperm_tmp, max_fp4_bytes));

        size_t cur = 0;
        auto quant_q8 = [&](const uint16_t* src, int32_t M, int32_t K) -> const void* {
            void* dst = static_cast<uint8_t*>(d_quant_weights_) + cur;
            kernels::wmma::launch_dspark_quantize_bf16_to_q8_0(src, dst, M, K, nullptr);
            cur += q8_bytes(M, K);
            return dst;
        };
        auto quant_fp4_wperm = [&](const uint16_t* src, int32_t M, int32_t K) -> const void* {
            void* dst = static_cast<uint8_t*>(d_quant_weights_) + cur;
            kernels::wmma::launch_dspark_quantize_bf16_to_rocmfp4(src, d_wperm_tmp, M, K, nullptr);
            kernels::launch_rocmfp4_preshuffle_wperm(d_wperm_tmp, dst, M, K, nullptr);
            cur += fp4_bytes(M, K);
            return dst;
        };
        w_fc_q8_ = fc_use_q8_
            ? quant_q8(w_fc_, H, NUM_AUX * H)
            : quant_fp4_wperm(w_fc_, H, NUM_AUX * H);
        for (int l = 0; l < NUM_LAYERS; ++l) {
            layers_[l].attn_conv_proj_q = quant_q8(layers_[l].attn_conv_proj, CONV_DELTA_DIM, H);
            layers_[l].mlp_conv_proj_q  = quant_q8(layers_[l].mlp_conv_proj,  CONV_DELTA_DIM, H);
            layers_[l].q_proj_q         = quant_fp4_wperm(layers_[l].q_proj,    Q_DIM, H);
            layers_[l].k_proj_q         = quant_fp4_wperm(layers_[l].k_proj,    KV_DIM, H);
            layers_[l].v_proj_q         = quant_fp4_wperm(layers_[l].v_proj,    KV_DIM, H);
            layers_[l].o_proj_q         = quant_fp4_wperm(layers_[l].o_proj,    H, Q_DIM);
            layers_[l].gate_proj_q      = quant_fp4_wperm(layers_[l].gate_proj, I, H);
            layers_[l].up_proj_q        = quant_fp4_wperm(layers_[l].up_proj,   I, H);
            layers_[l].down_proj_q      = quant_fp4_wperm(layers_[l].down_proj, H, I);
        }
        ARKUNA_HIP_CHECK(hipDeviceSynchronize());
        ARKUNA_HIP_CHECK(hipFree(d_wperm_tmp));
    }

    // VRAM Compaction: keep only small BF16 tensors (~201 MiB) and free the ~5.2 GiB raw safetensors blob!
    {
        auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
        auto tbytes = [&](const std::string& name) -> size_t {
            const auto& o = offsets.at(name);
            return static_cast<size_t>(o.end - o.begin);
        };
        size_t total_small = 0;
        const std::string top_names[] = {
            "hidden_norm.weight", "norm.weight",
            "candidate_selector.hidden_projection.weight",
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        };
        for (const auto& nm : top_names) total_small += align256(tbytes(nm));
        for (int l = 0; l < NUM_LAYERS; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const std::string lnames[] = {
                "input_layernorm.weight", "post_attention_layernorm.weight",
                "attention_conv.base_kernel", "mlp_conv.base_kernel",
                "self_attn.q_norm.weight", "self_attn.k_norm.weight",
            };
            for (const auto& sn : lnames) total_small += align256(tbytes(p + sn));
        }
        ARKUNA_HIP_CHECK(hipMalloc(&d_small_bf16_, total_small));
        size_t sc_off = 0;
        auto pack_small = [&](const std::string& name) -> const uint16_t* {
            const auto& o = offsets.at(name);
            const size_t n = static_cast<size_t>(o.end - o.begin);
            const uint8_t* src = static_cast<const uint8_t*>(d_blob_) + o.begin;
            uint8_t* dst = static_cast<uint8_t*>(d_small_bf16_) + sc_off;
            ARKUNA_HIP_CHECK(hipMemcpy(dst, src, n, hipMemcpyDeviceToDevice));
            sc_off += align256(n);
            return reinterpret_cast<const uint16_t*>(dst);
        };
        w_fc_          = nullptr;
        w_hidden_norm_ = pack_small("hidden_norm.weight");
        w_norm_        = pack_small("norm.weight");
        w_sel_hproj_   = pack_small("candidate_selector.hidden_projection.weight");
        w_sel_pred_cb_ = pack_small("candidate_selector.predecessor_codebook");
        w_sel_succ_cb_ = pack_small("candidate_selector.successor_codebook");
        for (int l = 0; l < NUM_LAYERS; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            layers_[l].input_layernorm          = pack_small(p + "input_layernorm.weight");
            layers_[l].post_attention_layernorm = pack_small(p + "post_attention_layernorm.weight");
            layers_[l].attn_conv_base           = pack_small(p + "attention_conv.base_kernel");
            layers_[l].mlp_conv_base            = pack_small(p + "mlp_conv.base_kernel");
            layers_[l].q_norm                   = pack_small(p + "self_attn.q_norm.weight");
            layers_[l].k_norm                   = pack_small(p + "self_attn.k_norm.weight");
            layers_[l].attn_conv_proj = layers_[l].mlp_conv_proj = nullptr;
            layers_[l].q_proj = layers_[l].k_proj = layers_[l].v_proj = layers_[l].o_proj = nullptr;
            layers_[l].gate_proj = layers_[l].up_proj = layers_[l].down_proj = nullptr;
        }
        ARKUNA_HIP_CHECK(hipDeviceSynchronize());
        ARKUNA_HIP_CHECK(hipFree(d_blob_));
        d_blob_ = nullptr;
    }

    const size_t kv_total = static_cast<size_t>(NUM_LAYERS) * kv_capacity_ * KV_DIM;
    alloc_dev(&d_k_cache_, kv_total);
    alloc_dev(&d_v_cache_, kv_total);

    alloc_dev(&d_aux_concat_,    static_cast<size_t>(MAX_INGEST_B) * NUM_AUX * H);
    alloc_dev(&d_aux_concat_q8_, static_cast<size_t>(MAX_INGEST_B) * (NUM_AUX * H / 32));
    alloc_dev(&d_ctx_raw_,       static_cast<size_t>(MAX_INGEST_B) * H);
    alloc_dev(&d_ctx_norm_,      static_cast<size_t>(MAX_INGEST_B) * H);
    alloc_dev(&d_ctx_norm_q8_,   static_cast<size_t>(MAX_INGEST_B) * (H / 32));
    alloc_dev(&d_mask_embed_, H);
    alloc_dev(&d_mask_tok_id_, 1);
    const int32_t mask_id = MASK_TOKEN_ID;
    ARKUNA_HIP_CHECK(hipMemcpy(d_mask_tok_id_, &mask_id, sizeof(int32_t), hipMemcpyHostToDevice));
    cached_embed_ptr_ = nullptr;

    alloc_dev(&d_h_,          static_cast<size_t>(BLOCK_SIZE) * H);
    alloc_dev(&d_h_norm_,     static_cast<size_t>(BLOCK_SIZE) * H);
    alloc_dev(&d_conv_buf_,   static_cast<size_t>(BLOCK_SIZE) * H);
    alloc_dev(&d_conv_delta_, static_cast<size_t>(BLOCK_SIZE) * CONV_DELTA_DIM);
    alloc_dev(&d_q_,          static_cast<size_t>(BLOCK_SIZE) * Q_DIM);
    alloc_dev(&d_k_,          static_cast<size_t>(MAX_INGEST_B) * KV_DIM);
    alloc_dev(&d_v_,          static_cast<size_t>(MAX_INGEST_B) * KV_DIM);
    alloc_dev(&d_attn_out_,   static_cast<size_t>(BLOCK_SIZE) * Q_DIM);
    alloc_dev(&d_proj_,       static_cast<size_t>(BLOCK_SIZE) * H);
    alloc_dev(&d_gate_,       static_cast<size_t>(BLOCK_SIZE) * I);
    alloc_dev(&d_up_,         static_cast<size_t>(BLOCK_SIZE) * I);
    alloc_dev(&d_act_q8_,     static_cast<size_t>(BLOCK_SIZE) * (I / 32));
    alloc_dev(&d_mlp_q8_,     static_cast<size_t>(BLOCK_SIZE) * (I / 32));
    alloc_dev(&d_logits_,     static_cast<size_t>(BLOCK_SIZE) * models::muse_glimmer::config::VOCAB_SIZE);
    alloc_dev(&d_proj_h_,     static_cast<size_t>(BLOCK_SIZE) * SELECTOR_RANK);
    alloc_dev(&d_cand_ids_,   static_cast<size_t>(BLOCK_SIZE) * SELECTOR_TOP_K);
    alloc_dev(&d_cand_vals_,  static_cast<size_t>(BLOCK_SIZE) * SELECTOR_TOP_K);
    alloc_dev(&d_top256_ids_,   static_cast<size_t>(BLOCK_SIZE) * 256);
    alloc_dev(&d_top256_vals_,  static_cast<size_t>(BLOCK_SIZE) * 256);
    alloc_dev(&d_top128_ids_,   static_cast<size_t>(BLOCK_SIZE) * 128);
    alloc_dev(&d_top128_exact_, static_cast<size_t>(BLOCK_SIZE) * 128);
    alloc_dev(&d_out_toks_,   BLOCK_SIZE);
    alloc_dev(&d_probs_,      BLOCK_SIZE);
    alloc_dev(&d_draft_params_, 2);
    alloc_dev(&d_ingest_pos_,   1);

    ARKUNA_HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&h_pin_tok_), static_cast<size_t>(BLOCK_SIZE) * sizeof(int32_t), hipHostMallocNonCoherent));
    ARKUNA_HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&h_pin_prob_), static_cast<size_t>(BLOCK_SIZE) * sizeof(float), hipHostMallocNonCoherent));
    ARKUNA_HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&h_pin_params_), 2 * sizeof(int32_t), hipHostMallocNonCoherent));
    ARKUNA_HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&h_pin_ingest_pos_), sizeof(int32_t), hipHostMallocNonCoherent));
    draft_graph_exec_.fill(nullptr);
    draft_graph_out_w_.fill(nullptr);
    ingest_graph_exec_.fill(nullptr);
    ingest_graph_aux_ptr_ = nullptr;
    ingest_graph_stride_ = 0;

    initialized_ = true;
    std::printf("[MuseGlimmerDFlash2Drafter] Loaded %s on GPU %d (max_seq=%d, block=%d, fc=%s, w2_head=%s, compacted)\n",
                safetensors_path.c_str(), device_id_, max_seq_len_, BLOCK_SIZE,
                fc_use_q8_ ? "q8_0" : "fp4_wperm", use_2bit_head_ ? "on" : "off");
}

void MuseGlimmerDFlash2Drafter::destroy() {
    if (!initialized_) return;
    if (tp_size_ == 2) {
        destroy_tp2();
        return;
    }
    (void)hipSetDevice(device_id_);
    for (auto& g : draft_graph_exec_) {
        if (g != nullptr) { (void)hipGraphExecDestroy(g); g = nullptr; }
    }
    draft_graph_out_w_.fill(nullptr);
    for (auto& g : ingest_graph_exec_) {
        if (g != nullptr) { (void)hipGraphExecDestroy(g); g = nullptr; }
    }
    ingest_graph_aux_ptr_ = nullptr;
    ingest_graph_stride_ = 0;
    if (d_blob_ != nullptr) { (void)hipFree(d_blob_); d_blob_ = nullptr; }
    if (d_small_bf16_ != nullptr) { (void)hipFree(d_small_bf16_); d_small_bf16_ = nullptr; }
    if (d_quant_weights_ != nullptr) { (void)hipFree(d_quant_weights_); d_quant_weights_ = nullptr; }
    if (d_lm_head_w2_ != nullptr) { (void)hipFree(d_lm_head_w2_); d_lm_head_w2_ = nullptr; }
    lm_head_w2_src_ = nullptr;
    blob_bytes_ = 0;
    free_dev(d_k_cache_);
    free_dev(d_v_cache_);
    free_dev(d_aux_concat_);
    free_dev(d_aux_concat_q8_);
    free_dev(d_ctx_raw_);
    free_dev(d_ctx_norm_);
    free_dev(d_ctx_norm_q8_);
    free_dev(d_mask_embed_);
    free_dev(d_mask_tok_id_);
    cached_embed_ptr_ = nullptr;
    free_dev(d_h_);
    free_dev(d_h_norm_);
    free_dev(d_conv_buf_);
    free_dev(d_conv_delta_);
    free_dev(d_q_);
    free_dev(d_k_);
    free_dev(d_v_);
    free_dev(d_attn_out_);
    free_dev(d_proj_);
    free_dev(d_gate_);
    free_dev(d_up_);
    free_dev(d_act_q8_);
    free_dev(d_mlp_q8_);
    free_dev(d_logits_);
    free_dev(d_proj_h_);
    free_dev(d_cand_ids_);
    free_dev(d_cand_vals_);
    free_dev(d_top256_ids_);
    free_dev(d_top256_vals_);
    free_dev(d_top128_ids_);
    free_dev(d_top128_exact_);
    free_dev(d_out_toks_);
    free_dev(d_probs_);
    free_dev(d_draft_params_);
    free_dev(d_ingest_pos_);
    if (h_pin_tok_ != nullptr) { (void)hipHostFree(h_pin_tok_); h_pin_tok_ = nullptr; }
    if (h_pin_prob_ != nullptr) { (void)hipHostFree(h_pin_prob_); h_pin_prob_ = nullptr; }
    if (h_pin_params_ != nullptr) { (void)hipHostFree(h_pin_params_); h_pin_params_ = nullptr; }
    if (h_pin_ingest_pos_ != nullptr) { (void)hipHostFree(h_pin_ingest_pos_); h_pin_ingest_pos_ = nullptr; }
    initialized_ = false;
}

void MuseGlimmerDFlash2Drafter::reset_state() {
    // KV cache is overwritten monotonically by start_pos.
}

size_t MuseGlimmerDFlash2Drafter::kv_prefix_elems(int32_t pos) const noexcept {
    if (!initialized_ || pos <= 0) return 0;
    const size_t rows = static_cast<size_t>(std::clamp<int32_t>(pos, 0, kv_capacity_));
    return static_cast<size_t>(NUM_LAYERS) * rows * static_cast<size_t>(local_kv_dim());
}

void MuseGlimmerDFlash2Drafter::save_kv_prefix_rank(
    int rank,
    int32_t pos,
    __half* h_k_dst,
    __half* h_v_dst,
    hipStream_t stream) const
{
    if (!initialized_ || pos <= 0 || !h_k_dst || !h_v_dst) return;
    const int32_t kv_d = (tp_size_ == 2) ? (KV_DIM / 2) : KV_DIM;
    const __half* kc = (tp_size_ == 2) ? tp_[rank].d_k_cache : d_k_cache_;
    const __half* vc = (tp_size_ == 2) ? tp_[rank].d_v_cache : d_v_cache_;
    const size_t rows = static_cast<size_t>(std::clamp<int32_t>(pos, 0, kv_capacity_));
    const size_t dev_pitch = static_cast<size_t>(kv_capacity_) * kv_d * sizeof(__half);
    const size_t host_pitch = rows * kv_d * sizeof(__half);
    ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
        h_k_dst, host_pitch, kc, dev_pitch, host_pitch, NUM_LAYERS,
        hipMemcpyDeviceToHost, stream));
    ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
        h_v_dst, host_pitch, vc, dev_pitch, host_pitch, NUM_LAYERS,
        hipMemcpyDeviceToHost, stream));
}

void MuseGlimmerDFlash2Drafter::restore_kv_prefix_rank(
    int rank,
    int32_t pos,
    const __half* h_k_src,
    const __half* h_v_src,
    hipStream_t stream)
{
    if (!initialized_ || pos <= 0 || !h_k_src || !h_v_src) return;
    const int32_t kv_d = (tp_size_ == 2) ? (KV_DIM / 2) : KV_DIM;
    __half* kc = (tp_size_ == 2) ? tp_[rank].d_k_cache : d_k_cache_;
    __half* vc = (tp_size_ == 2) ? tp_[rank].d_v_cache : d_v_cache_;
    const size_t rows = static_cast<size_t>(std::clamp<int32_t>(pos, 0, kv_capacity_));
    const size_t dev_pitch = static_cast<size_t>(kv_capacity_) * kv_d * sizeof(__half);
    const size_t host_pitch = rows * kv_d * sizeof(__half);
    ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
        kc, dev_pitch, h_k_src, host_pitch, host_pitch, NUM_LAYERS,
        hipMemcpyHostToDevice, stream));
    ARKUNA_HIP_CHECK(hipMemcpy2DAsync(
        vc, dev_pitch, h_v_src, host_pitch, host_pitch, NUM_LAYERS,
        hipMemcpyHostToDevice, stream));
}

void MuseGlimmerDFlash2Drafter::save_kv_prefix(
    int32_t pos,
    __half* h_k_dst,
    __half* h_v_dst,
    hipStream_t stream) const
{
    save_kv_prefix_rank(0, pos, h_k_dst, h_v_dst, stream);
}

void MuseGlimmerDFlash2Drafter::restore_kv_prefix(
    int32_t pos,
    const __half* h_k_src,
    const __half* h_v_src,
    hipStream_t stream)
{
    restore_kv_prefix_rank(0, pos, h_k_src, h_v_src, stream);
}

void MuseGlimmerDFlash2Drafter::ingest_target_hidden(
    const float* d_aux_hidden,
    int32_t stride_toks,
    int32_t n_tok,
    int32_t start_pos,
    hipStream_t stream)
{
    if (!initialized_ || n_tok <= 0) return;

    const size_t kv_layer_elems = static_cast<size_t>(kv_capacity_) * KV_DIM;

    auto emit_chunk = [&](const float* d_aux_chunk, int32_t chunk, const int32_t* d_pos_ptr) {
        // 1. Transpose [5, stride_toks, H] -> [chunk, 5 * H] -> fc (WPERM FP4 or Q8_0) -> fused hidden_norm + Q8
        kernels::launch_dflash2_concat_aux_n(
            d_aux_chunk, NUM_AUX, stride_toks, chunk, H, d_aux_concat_, stream);
        kernels::launch_quantize_q8(d_aux_concat_, d_aux_concat_q8_, chunk * NUM_AUX * H, stream);
        if (fc_use_q8_) {
            kernels::wmma::launch_gemm_q8_0_q8_batch(
                w_fc_q8_, d_aux_concat_q8_, d_ctx_raw_, H, NUM_AUX * H, chunk, stream);
        } else {
            kernels::launch_gemv_rocmfp4_wperm_q8_batch(
                w_fc_q8_, d_aux_concat_q8_, d_ctx_raw_, H, NUM_AUX * H, chunk, stream);
        }
        kernels::launch_rmsnorm_bf16_and_q8_batch(
            d_ctx_raw_, w_hidden_norm_, nullptr, d_ctx_norm_q8_, H, chunk, RMS_EPS, stream);

        // 2. Project K/V (WPERM ROCmFP4 fused pair) + k_norm + RoPE -> append to 5-layer FP16 KV cache
        for (int l = 0; l < NUM_LAYERS; ++l) {
            const auto& L = layers_[l];
            kernels::launch_gemv_rocmfp4_wperm_q8_pair_batch(
                L.k_proj_q, d_k_, KV_DIM,
                L.v_proj_q, d_v_, KV_DIM,
                d_ctx_norm_q8_, H, chunk, stream);

            kernels::launch_head_rmsnorm_rope_bf16_batch(
                d_k_, L.k_norm, N_KV, HEAD_DIM,
                chunk, 0, ROPE_THETA, RMS_EPS, stream, d_pos_ptr);

            kernels::launch_kv_append_f32_to_f16(
                d_k_, d_v_,
                d_k_cache_ + static_cast<size_t>(l) * kv_layer_elems,
                d_v_cache_ + static_cast<size_t>(l) * kv_layer_elems,
                N_KV, HEAD_DIM, chunk, 0, stream, d_pos_ptr, kv_capacity_);
        }
    };

    if (n_tok <= MAX_INGEST_B) {
        if (ingest_graph_aux_ptr_ != d_aux_hidden || ingest_graph_stride_ != stride_toks) {
            for (auto& g : ingest_graph_exec_) {
                if (g != nullptr) { (void)hipGraphExecDestroy(g); g = nullptr; }
            }
            ingest_graph_aux_ptr_ = d_aux_hidden;
            ingest_graph_stride_ = stride_toks;
        }
        *h_pin_ingest_pos_ = start_pos;
        ARKUNA_HIP_CHECK(hipMemcpyAsync(
            d_ingest_pos_, h_pin_ingest_pos_, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        if (ingest_graph_exec_[n_tok] == nullptr) {
            ARKUNA_HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
            emit_chunk(d_aux_hidden, n_tok, d_ingest_pos_);
            hipGraph_t graph = nullptr;
            ARKUNA_HIP_CHECK(hipStreamEndCapture(stream, &graph));
            ARKUNA_HIP_CHECK(hipGraphInstantiate(&ingest_graph_exec_[n_tok], graph, nullptr, nullptr, 0));
            ARKUNA_HIP_CHECK(hipGraphDestroy(graph));
        }
        ARKUNA_HIP_CHECK(hipGraphLaunch(ingest_graph_exec_[n_tok], stream));
        return;
    }

    for (int32_t off = 0; off < n_tok; off += MAX_INGEST_B) {
        const int32_t chunk = std::min<int32_t>(MAX_INGEST_B, n_tok - off);
        const float* d_aux_chunk = d_aux_hidden + static_cast<size_t>(off) * H;
        *h_pin_ingest_pos_ = start_pos + off;
        ARKUNA_HIP_CHECK(hipMemcpyAsync(
            d_ingest_pos_, h_pin_ingest_pos_, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        emit_chunk(d_aux_chunk, chunk, d_ingest_pos_);
    }
}

int32_t MuseGlimmerDFlash2Drafter::draft_block_async(
    int32_t cur_tok,
    int32_t ctx_len,
    int32_t max_draft,
    const runtime::ModelWeights& target_weights,
    hipStream_t stream,
    const void* lm_head_override,
    int32_t lm_head_mode,
    const uint16_t* emb_bf16_override,
    const uint16_t* lm_head_bf16_override)
{
    if (!initialized_) {
        throw std::runtime_error("MuseGlimmerDFlash2Drafter::draft_block_async called before init()");
    }
    namespace w = models::muse_glimmer::weights;
    namespace cfg = models::muse_glimmer::config;

    const int32_t D = std::clamp(max_draft, 1, BLOCK_SIZE - 1);
    const int32_t B = D + 1;
    const size_t kv_layer_elems = static_cast<size_t>(kv_capacity_) * KV_DIM;
    const int32_t V = static_cast<int32_t>(cfg::VOCAB_SIZE);
    const uint16_t* emb_ptr = (emb_bf16_override != nullptr)
        ? emb_bf16_override
        : target_weights.get<uint16_t>(w::TOKEN_EMBD);
    const uint16_t* bf16_lm_ptr = (lm_head_bf16_override != nullptr)
        ? lm_head_bf16_override
        : target_weights.get<uint16_t>(w::LM_HEAD);
    const void* out_w_ptr = use_2bit_head_
        ? static_cast<const void*>(bf16_lm_ptr)
        : ((lm_head_override != nullptr) ? lm_head_override : static_cast<const void*>(bf16_lm_ptr));

    // Lazy on-GPU 2-bit group-128 WPERM LM-Head quantization (340.7 MiB)
    if (use_2bit_head_ && (d_lm_head_w2_ == nullptr || lm_head_w2_src_ != bf16_lm_ptr)) {
        if (d_lm_head_w2_ != nullptr) { (void)hipFree(d_lm_head_w2_); d_lm_head_w2_ = nullptr; }
        const size_t w2_bytes = static_cast<size_t>(V >> 4) * (H >> 7) * 544ULL;
        ARKUNA_HIP_CHECK(hipMalloc(&d_lm_head_w2_, w2_bytes));
        kernels::launch_quantize_bf16_to_w2_g128_wperm(bf16_lm_ptr, d_lm_head_w2_, V, H, stream);
        ARKUNA_HIP_CHECK(hipStreamSynchronize(stream));
        lm_head_w2_src_ = bf16_lm_ptr;
    }

    // Precompute raw (un-normed) mask embedding once per target model
    if (cached_embed_ptr_ != emb_ptr) {
        kernels::launch_muse_embed_bf16_raw_dev(emb_ptr, d_mask_tok_id_, d_mask_embed_, H, stream);
        cached_embed_ptr_ = emb_ptr;
    }

    h_pin_params_[0] = cur_tok;
    h_pin_params_[1] = ctx_len;
    ARKUNA_HIP_CHECK(hipMemcpyAsync(
        d_draft_params_, h_pin_params_, 2 * sizeof(int32_t),
        hipMemcpyHostToDevice, stream));

    if (draft_graph_exec_[D] == nullptr || draft_graph_out_w_[D] != out_w_ptr) {
        if (draft_graph_exec_[D] != nullptr) {
            (void)hipGraphExecDestroy(draft_graph_exec_[D]);
            draft_graph_exec_[D] = nullptr;
        }
        ARKUNA_HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));

        // 1. Slot 0 = raw BF16 embed[cur_tok] (no weightless norm!); slots 1..15 = cached mask_embed
        kernels::launch_muse_embed_bf16_raw_dev(emb_ptr, d_draft_params_, d_h_, H, stream);
        kernels::wmma::launch_dflash2_fill_mask_f32(d_mask_embed_, d_h_, B, H, stream);

        // 2. Run 5 DFlash-2 layers (fused RMSNorm+Q8, fused grouped conv+Q8 / residual add, WPERM ROCmFP4)
        for (int l = 0; l < NUM_LAYERS; ++l) {
            const auto& L = layers_[l];

            // Attention block
            kernels::launch_rmsnorm_bf16_and_q8_batch(d_h_, L.input_layernorm, d_h_norm_, d_act_q8_, H, B, RMS_EPS, stream);
            kernels::wmma::launch_gemm_q8_0_q8_batch(L.attn_conv_proj_q, d_act_q8_, d_conv_delta_, CONV_DELTA_DIM, H, B, stream);
            kernels::launch_dflash2_grouped_conv_f32(
                d_h_norm_, d_conv_delta_, L.attn_conv_base, nullptr, B, H, CONV_GROUP_SIZE, 0, stream, d_act_q8_, nullptr);

            kernels::launch_gemv_rocmfp4_wperm_q8_triple_batch(
                L.q_proj_q, d_q_, Q_DIM,
                L.k_proj_q, d_k_, KV_DIM,
                L.v_proj_q, d_v_, KV_DIM,
                d_act_q8_, H, B, stream);

            kernels::launch_qk_head_rmsnorm_rope_bf16_batch(
                d_q_, L.q_norm, d_k_, L.k_norm, N_Q, N_KV, HEAD_DIM, B, 0, ROPE_THETA, RMS_EPS, stream, d_draft_params_ + 1);

            kernels::launch_dflash2_block_attn_8warp_q8(
                d_q_,
                d_k_cache_ + static_cast<size_t>(l) * kv_layer_elems,
                d_v_cache_ + static_cast<size_t>(l) * kv_layer_elems,
                d_k_, d_v_, d_act_q8_,
                N_Q, N_KV, HEAD_DIM, B, 0, SLIDING_WINDOW, kv_capacity_, stream, d_draft_params_ + 1);

            kernels::launch_gemv_rocmfp4_wperm_q8_batch(L.o_proj_q, d_act_q8_, d_proj_, H, Q_DIM, B, stream);
            kernels::launch_dflash2_grouped_conv_f32(
                d_proj_, d_conv_delta_, L.attn_conv_base, nullptr, B, H, CONV_GROUP_SIZE, 1, stream, nullptr, d_h_);

            // MLP block
            kernels::launch_rmsnorm_bf16_and_q8_batch(d_h_, L.post_attention_layernorm, d_h_norm_, d_act_q8_, H, B, RMS_EPS, stream);
            kernels::wmma::launch_gemm_q8_0_q8_batch(L.mlp_conv_proj_q, d_act_q8_, d_conv_delta_, CONV_DELTA_DIM, H, B, stream);
            kernels::launch_dflash2_grouped_conv_f32(
                d_h_norm_, d_conv_delta_, L.mlp_conv_base, nullptr, B, H, CONV_GROUP_SIZE, 0, stream, d_act_q8_, nullptr);

            kernels::launch_gemv_rocmfp4_wperm_q8_swiglu_q8_batch(
                L.gate_proj_q, L.up_proj_q, d_act_q8_, d_mlp_q8_, I, H, B, stream);
            kernels::launch_gemv_rocmfp4_wperm_q8_batch(L.down_proj_q, d_mlp_q8_, d_proj_, H, I, B, stream);

            kernels::launch_dflash2_grouped_conv_f32(
                d_proj_, d_conv_delta_, L.mlp_conv_base, nullptr, B, H, CONV_GROUP_SIZE, 1, stream, nullptr, d_h_);
        }

        // 3-4. Final RMSNorm on draft slots j = 1..D + Unembed -> Top-16
        if (use_2bit_head_) {
            kernels::launch_rmsnorm_bf16_and_q8_batch(d_h_ + H, w_norm_, d_h_norm_, d_act_q8_, H, D, RMS_EPS, stream);
            kernels::launch_gemv_w2_g128_wperm_q8_batch(d_lm_head_w2_, d_act_q8_, d_logits_, V, H, D, stream);
            kernels::launch_topk128_rerank_bf16_top16_batch(
                d_logits_, bf16_lm_ptr, d_h_norm_,
                d_top256_ids_, d_top256_vals_, d_top128_ids_, d_top128_exact_,
                d_cand_ids_, d_cand_vals_, V, H, D,
                cfg::OUTPUT_MULTIPLIER, cfg::FINAL_LOGIT_SOFTCAPPING, stream);
        } else {
            kernels::launch_rmsnorm_bf16_batch(d_h_ + H, w_norm_, d_h_norm_, H, D, RMS_EPS, stream);
            if (lm_head_mode == 1) {
                kernels::launch_quantize_q8(d_h_norm_, d_act_q8_, D * H, stream);
                kernels::wmma::launch_gemm_q8_0_q8_batch(out_w_ptr, d_act_q8_, d_logits_, V, H, D, stream);
                kernels::launch_muse_logit_softcap_inplace(
                    d_logits_, static_cast<int64_t>(D) * V,
                    cfg::OUTPUT_MULTIPLIER, cfg::FINAL_LOGIT_SOFTCAPPING, stream);
            } else if (lm_head_mode == 2) {
                kernels::launch_quantize_q8(d_h_norm_, d_act_q8_, D * H, stream);
                kernels::launch_gemv_rocmfp4_fast_q8_batch(out_w_ptr, d_act_q8_, d_logits_, V, H, D, stream);
                kernels::launch_muse_logit_softcap_inplace(
                    d_logits_, static_cast<int64_t>(D) * V,
                    cfg::OUTPUT_MULTIPLIER, cfg::FINAL_LOGIT_SOFTCAPPING, stream);
            } else if (lm_head_mode == 3) {
                kernels::launch_quantize_q8(d_h_norm_, d_act_q8_, D * H, stream);
                kernels::launch_gemv_rocmfp4_wperm_q8_batch(out_w_ptr, d_act_q8_, d_logits_, V, H, D, stream);
                kernels::launch_muse_logit_softcap_inplace(
                    d_logits_, static_cast<int64_t>(D) * V,
                    cfg::OUTPUT_MULTIPLIER, cfg::FINAL_LOGIT_SOFTCAPPING, stream);
            } else {
                kernels::launch_muse_lm_head_bf16_softcap_batch(
                    static_cast<const uint16_t*>(out_w_ptr), d_h_norm_, d_logits_, V, H,
                    cfg::OUTPUT_MULTIPLIER, cfg::FINAL_LOGIT_SOFTCAPPING, D, stream);
            }
            kernels::launch_topk16_f32_batch(d_logits_, d_cand_ids_, d_cand_vals_, V, D, stream);
        }

        // 5. Batched hidden_projection + Zero-Sync GPU Candidate Path Selector Chain
        kernels::launch_bf16_gemm_f32(w_sel_hproj_, d_h_norm_, d_proj_h_, SELECTOR_RANK, H, D, stream);
        for (int32_t j = 0; j < D; ++j) {
            const int32_t* d_prev = (j == 0) ? d_draft_params_ : (d_out_toks_ + (j - 1));
            kernels::launch_dflash2_selector_step(
                d_proj_h_ + static_cast<size_t>(j) * SELECTOR_RANK,
                d_cand_ids_ + static_cast<size_t>(j) * SELECTOR_TOP_K,
                d_cand_vals_ + static_cast<size_t>(j) * SELECTOR_TOP_K,
                w_sel_pred_cb_, w_sel_succ_cb_,
                0, SELECTOR_RANK, SELECTOR_TOP_K,
                d_out_toks_ + j, stream, d_prev, LOGIT_SOFTCAP, d_probs_ + j);
        }

        hipGraph_t graph = nullptr;
        ARKUNA_HIP_CHECK(hipStreamEndCapture(stream, &graph));
        ARKUNA_HIP_CHECK(hipGraphInstantiate(&draft_graph_exec_[D], graph, nullptr, nullptr, 0));
        ARKUNA_HIP_CHECK(hipGraphDestroy(graph));
        draft_graph_out_w_[D] = out_w_ptr;
    }

    ARKUNA_HIP_CHECK(hipGraphLaunch(draft_graph_exec_[D], stream));
    return D;
}

void MuseGlimmerDFlash2Drafter::draft_block(
    int32_t cur_tok,
    int32_t ctx_len,
    int32_t max_draft,
    const runtime::ModelWeights& target_weights,
    std::vector<int32_t>& out_draft_toks,
    hipStream_t stream,
    std::vector<float>* out_probs,
    const void* lm_head_override,
    int32_t lm_head_mode,
    const uint16_t* emb_bf16_override,
    const uint16_t* lm_head_bf16_override)
{
    const int32_t D = draft_block_async(
        cur_tok, ctx_len, max_draft, target_weights, stream, lm_head_override, lm_head_mode,
        emb_bf16_override, lm_head_bf16_override);
    out_draft_toks.clear();
    out_draft_toks.reserve(D);

    ARKUNA_HIP_CHECK(hipMemcpyAsync(
        h_pin_tok_, d_out_toks_, static_cast<size_t>(D) * sizeof(int32_t),
        hipMemcpyDeviceToHost, stream));
    if (out_probs != nullptr) {
        ARKUNA_HIP_CHECK(hipMemcpyAsync(
            h_pin_prob_, d_probs_, static_cast<size_t>(D) * sizeof(float),
            hipMemcpyDeviceToHost, stream));
    }
    ARKUNA_HIP_CHECK(hipStreamSynchronize(stream));

    for (int32_t d = 0; d < D; ++d) {
        out_draft_toks.push_back(h_pin_tok_[d]);
    }
    if (out_probs != nullptr) {
        out_probs->assign(h_pin_prob_, h_pin_prob_ + D);
    }
}

kernels::DFlash2Tp2P2PDesc MuseGlimmerDFlash2Drafter::make_tp2_p2p_desc(int rank) const noexcept {
    const int peer = 1 - rank;
    kernels::DFlash2Tp2P2PDesc d{};
    for (int s = 0; s < 2; ++s) {
        d.peer_inbox[s] = tp_[peer].d_p2p_inbox[s];
        d.peer_flags[s] = tp_[peer].d_p2p_flags[s];
        d.peer_params[s] = tp_[peer].d_p2p_params[s];
        d.my_inbox[s] = tp_[rank].d_p2p_inbox[s];
        d.my_flags[s] = tp_[rank].d_p2p_flags[s];
        d.my_params[s] = tp_[rank].d_p2p_params[s];
        d.rank0_cand_inbox[s] = d_tp_cand_inbox_[s];
        d.rank0_cand_flags[s] = d_tp_cand_flags_[s];
    }
    d.d_seq_base = tp_[rank].d_p2p_seq;
    return d;
}

void MuseGlimmerDFlash2Drafter::init_tp2(
    const std::string& safetensors_path,
    int dev0,
    int dev1,
    int32_t max_seq_len,
    const std::string& target_bin_path,
    size_t target_lm_head_off_bytes,
    const uint16_t* d_emb_r0,
    const uint16_t* d_lm_head_bf16_r0,
    hipStream_t stream0,
    hipStream_t stream1)
{
    if (initialized_) destroy();
    tp_size_ = 2;
    device_id_ = dev0;
    max_seq_len_ = max_seq_len;
    kv_capacity_ = std::min<int32_t>(max_seq_len_, SLIDING_WINDOW + MAX_INGEST_B + 224);
    tp_[0].device_id = dev0;
    tp_[1].device_id = dev1;

    constexpr int32_t H_HALF = H / 2;       // 3328
    constexpr int32_t Q_LOC = Q_DIM / 2;    // 2048
    constexpr int32_t KV_LOC = KV_DIM / 2;  // 512
    constexpr int32_t I_LOC = I / 2;        // 9984
    constexpr int32_t V = static_cast<int32_t>(models::muse_glimmer::config::VOCAB_SIZE);
    constexpr int32_t V_HALF = V / 2;       // 101024

    const char* fc_q8_env = std::getenv("ARKUNA_DFLASH_FC_Q8");
    fc_use_q8_ = (fc_q8_env == nullptr) || (std::atoi(fc_q8_env) != 0);
    use_2bit_head_ = true;

    int fd = ::open(safetensors_path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Failed to open DFlash2 safetensors: " + safetensors_path);
    struct stat st{};
    if (::fstat(fd, &st) != 0) { ::close(fd); throw std::runtime_error("Failed to stat DFlash2 safetensors"); }
    const size_t file_size = static_cast<size_t>(st.st_size);
    void* mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) { ::close(fd); throw std::runtime_error("Failed to mmap DFlash2 safetensors"); }

    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, mapped, sizeof(hdr_len));
    std::string hdr_json(static_cast<const char*>(mapped) + 8, static_cast<size_t>(hdr_len));
    auto offsets = parse_safetensors_header(hdr_json);
    const uint8_t* payload = static_cast<const uint8_t*>(mapped) + 8 + hdr_len;

    auto q8_bytes = [](int32_t M, int32_t K) -> size_t {
        const size_t raw = static_cast<size_t>(M) * (K / 32) * sizeof(kernels::BlockQ8_0);
        return (raw + 255ULL) & ~255ULL;
    };
    auto fp4_bytes = [](int32_t M, int32_t K) -> size_t {
        const size_t raw = static_cast<size_t>(M) * (K / 32) * sizeof(kernels::BlockRoCmFP4Fast);
        return (raw + 255ULL) & ~255ULL;
    };
    auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };

    const size_t fc_shard_bytes = fc_use_q8_ ? q8_bytes(H, NUM_AUX * H_HALF) : fp4_bytes(H, NUM_AUX * H_HALF);
    const size_t per_layer_bytes =
        q8_bytes(CONV_DELTA_DIM, H) + q8_bytes(CONV_DELTA_DIM, H) +
        fp4_bytes(Q_LOC, H) + fp4_bytes(KV_LOC, H) + fp4_bytes(KV_LOC, H) +
        fp4_bytes(H, Q_LOC) + fp4_bytes(I_LOC, H) + fp4_bytes(I_LOC, H) + fp4_bytes(H, I_LOC);

    // Host scratch buffer for packing sharded BF16 tensors before upload + in-VRAM quant
    const size_t max_bf16_shard = static_cast<size_t>(H) * (NUM_AUX * H_HALF) * sizeof(uint16_t);
    std::vector<uint8_t> h_stage(max_bf16_shard);

    for (int r = 0; r < 2; ++r) {
        auto& rs = tp_[r];
        hipStream_t rst = (r == 0) ? stream0 : stream1;
        ARKUNA_HIP_CHECK(hipSetDevice(rs.device_id));

        // 1. Allocate compact small BF16 blob (selector codebooks on Rank 0 ONLY)
        size_t total_small = 0;
        total_small += align256(offsets.at("hidden_norm.weight").end - offsets.at("hidden_norm.weight").begin);
        total_small += align256(offsets.at("norm.weight").end - offsets.at("norm.weight").begin);
        if (r == 0) {
            total_small += align256(offsets.at("candidate_selector.hidden_projection.weight").end - offsets.at("candidate_selector.hidden_projection.weight").begin);
            total_small += align256(offsets.at("candidate_selector.predecessor_codebook").end - offsets.at("candidate_selector.predecessor_codebook").begin);
            total_small += align256(offsets.at("candidate_selector.successor_codebook").end - offsets.at("candidate_selector.successor_codebook").begin);
        }
        for (int l = 0; l < NUM_LAYERS; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            for (const char* sn : {"input_layernorm.weight", "post_attention_layernorm.weight",
                                   "attention_conv.base_kernel", "mlp_conv.base_kernel",
                                   "self_attn.q_norm.weight", "self_attn.k_norm.weight"}) {
                const auto& o = offsets.at(p + sn);
                total_small += align256(o.end - o.begin);
            }
        }
        ARKUNA_HIP_CHECK(hipMalloc(&rs.d_small_bf16, total_small));
        size_t sc_off = 0;
        auto upload_small = [&](const std::string& name) -> const uint16_t* {
            const auto& o = offsets.at(name);
            const size_t n = static_cast<size_t>(o.end - o.begin);
            uint8_t* dst = static_cast<uint8_t*>(rs.d_small_bf16) + sc_off;
            ARKUNA_HIP_CHECK(hipMemcpy(dst, payload + o.begin, n, hipMemcpyHostToDevice));
            sc_off += align256(n);
            return reinterpret_cast<const uint16_t*>(dst);
        };
        rs.w_hidden_norm = upload_small("hidden_norm.weight");
        rs.w_norm        = upload_small("norm.weight");
        if (r == 0) {
            w_sel_hproj_   = upload_small("candidate_selector.hidden_projection.weight");
            w_sel_pred_cb_ = upload_small("candidate_selector.predecessor_codebook");
            w_sel_succ_cb_ = upload_small("candidate_selector.successor_codebook");
        }
        for (int l = 0; l < NUM_LAYERS; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            auto& L = rs.layers[l];
            L.input_layernorm          = upload_small(p + "input_layernorm.weight");
            L.post_attention_layernorm = upload_small(p + "post_attention_layernorm.weight");
            L.attn_conv_base           = upload_small(p + "attention_conv.base_kernel");
            L.mlp_conv_base            = upload_small(p + "mlp_conv.base_kernel");
            L.q_norm                   = upload_small(p + "self_attn.q_norm.weight");
            L.k_norm                   = upload_small(p + "self_attn.k_norm.weight");
        }

        // 2. Allocate quantized weight blob + small temp staging buffers (freed right after init)
        ARKUNA_HIP_CHECK(hipMalloc(&rs.d_quant_weights, fc_shard_bytes + per_layer_bytes * NUM_LAYERS));
        uint16_t* d_bf16_tmp = nullptr;
        void* d_fp4_tmp = nullptr;
        ARKUNA_HIP_CHECK(hipMalloc(&d_bf16_tmp, max_bf16_shard));
        ARKUNA_HIP_CHECK(hipMalloc(&d_fp4_tmp, std::max(fp4_bytes(H, NUM_AUX * H_HALF), fp4_bytes(I_LOC, H))));
        size_t qoff = 0;

        auto quant_q8_buf = [&](int32_t M, int32_t K) -> const void* {
            void* dst = static_cast<uint8_t*>(rs.d_quant_weights) + qoff;
            kernels::wmma::launch_dspark_quantize_bf16_to_q8_0(d_bf16_tmp, dst, M, K, rst);
            ARKUNA_HIP_CHECK(hipStreamSynchronize(rst));
            qoff += q8_bytes(M, K);
            return dst;
        };
        auto quant_fp4_buf = [&](int32_t M, int32_t K) -> const void* {
            void* dst = static_cast<uint8_t*>(rs.d_quant_weights) + qoff;
            kernels::wmma::launch_dspark_quantize_bf16_to_rocmfp4(d_bf16_tmp, d_fp4_tmp, M, K, rst);
            kernels::launch_rocmfp4_preshuffle_wperm(d_fp4_tmp, dst, M, K, rst);
            ARKUNA_HIP_CHECK(hipStreamSynchronize(rst));
            qoff += fp4_bytes(M, K);
            return dst;
        };
        auto stage_row_shard = [&](const std::string& name, int32_t M_full, int32_t K_full, int32_t row0, int32_t rows) {
            const auto& o = offsets.at(name);
            const size_t row_bytes = static_cast<size_t>(K_full) * 2;
            const uint8_t* src = payload + o.begin + static_cast<size_t>(row0) * row_bytes;
            ARKUNA_HIP_CHECK(hipMemcpy(d_bf16_tmp, src, static_cast<size_t>(rows) * row_bytes, hipMemcpyHostToDevice));
            (void)M_full;
        };
        auto stage_col_shard = [&](const std::string& name, int32_t M_full, int32_t K_full, int32_t col0, int32_t cols) {
            const auto& o = offsets.at(name);
            const size_t full_row = static_cast<size_t>(K_full) * 2;
            const size_t sub_row = static_cast<size_t>(cols) * 2;
            const uint8_t* src = payload + o.begin;
            for (int32_t m = 0; m < M_full; ++m) {
                std::memcpy(h_stage.data() + static_cast<size_t>(m) * sub_row,
                            src + static_cast<size_t>(m) * full_row + static_cast<size_t>(col0) * 2,
                            sub_row);
            }
            ARKUNA_HIP_CHECK(hipMemcpy(d_bf16_tmp, h_stage.data(), static_cast<size_t>(M_full) * sub_row, hipMemcpyHostToDevice));
        };

        // Pack fc shard: 5 aux layers x H_HALF columns each -> [H, NUM_AUX * H_HALF]
        {
            const auto& o = offsets.at("fc.weight");
            const uint8_t* src = payload + o.begin;
            const size_t full_row = static_cast<size_t>(NUM_AUX * H) * 2;
            const size_t slice_bytes = static_cast<size_t>(H_HALF) * 2;
            const size_t dst_row = static_cast<size_t>(NUM_AUX * H_HALF) * 2;
            for (int32_t m = 0; m < H; ++m) {
                uint8_t* drow = h_stage.data() + static_cast<size_t>(m) * dst_row;
                const uint8_t* srow = src + static_cast<size_t>(m) * full_row;
                for (int32_t a = 0; a < NUM_AUX; ++a) {
                    std::memcpy(drow + static_cast<size_t>(a) * slice_bytes,
                                srow + static_cast<size_t>(a * H + r * H_HALF) * 2,
                                slice_bytes);
                }
            }
            ARKUNA_HIP_CHECK(hipMemcpy(d_bf16_tmp, h_stage.data(), static_cast<size_t>(H) * dst_row, hipMemcpyHostToDevice));
            rs.w_fc_q = fc_use_q8_ ? quant_q8_buf(H, NUM_AUX * H_HALF) : quant_fp4_buf(H, NUM_AUX * H_HALF);
        }

        for (int l = 0; l < NUM_LAYERS; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            auto& L = rs.layers[l];
            stage_row_shard(p + "attention_conv.kernel_projection.weight", CONV_DELTA_DIM, H, 0, CONV_DELTA_DIM);
            L.attn_conv_proj_q = quant_q8_buf(CONV_DELTA_DIM, H);
            stage_row_shard(p + "mlp_conv.kernel_projection.weight", CONV_DELTA_DIM, H, 0, CONV_DELTA_DIM);
            L.mlp_conv_proj_q  = quant_q8_buf(CONV_DELTA_DIM, H);

            stage_row_shard(p + "self_attn.q_proj.weight", Q_DIM, H, r * Q_LOC, Q_LOC);
            L.q_proj_q = quant_fp4_buf(Q_LOC, H);
            stage_row_shard(p + "self_attn.k_proj.weight", KV_DIM, H, r * KV_LOC, KV_LOC);
            L.k_proj_q = quant_fp4_buf(KV_LOC, H);
            stage_row_shard(p + "self_attn.v_proj.weight", KV_DIM, H, r * KV_LOC, KV_LOC);
            L.v_proj_q = quant_fp4_buf(KV_LOC, H);
            stage_col_shard(p + "self_attn.o_proj.weight", H, Q_DIM, r * Q_LOC, Q_LOC);
            L.o_proj_q = quant_fp4_buf(H, Q_LOC);

            stage_row_shard(p + "mlp.gate_proj.weight", I, H, r * I_LOC, I_LOC);
            L.gate_proj_q = quant_fp4_buf(I_LOC, H);
            stage_row_shard(p + "mlp.up_proj.weight", I, H, r * I_LOC, I_LOC);
            L.up_proj_q = quant_fp4_buf(I_LOC, H);
            stage_col_shard(p + "mlp.down_proj.weight", H, I, r * I_LOC, I_LOC);
            L.down_proj_q = quant_fp4_buf(H, I_LOC);
        }
        ARKUNA_HIP_CHECK(hipFree(d_bf16_tmp));
        ARKUNA_HIP_CHECK(hipFree(d_fp4_tmp));

        // 3. Allocate ring-buffered FP16 KV cache (22.5 MiB/GPU!) and shard workspaces
        const size_t kv_total = static_cast<size_t>(NUM_LAYERS) * kv_capacity_ * KV_LOC;
        alloc_dev(&rs.d_k_cache, kv_total);
        alloc_dev(&rs.d_v_cache, kv_total);
        alloc_dev(&rs.d_aux_concat,    static_cast<size_t>(MAX_INGEST_B) * NUM_AUX * H_HALF);
        alloc_dev(&rs.d_aux_concat_q8, static_cast<size_t>(MAX_INGEST_B) * (NUM_AUX * H_HALF / 32));
        alloc_dev(&rs.d_ctx_raw,       static_cast<size_t>(MAX_INGEST_B) * H);
        alloc_dev(&rs.d_ctx_norm_q8,   static_cast<size_t>(MAX_INGEST_B) * (H / 32));
        alloc_dev(&rs.d_mask_embed,    H);
        alloc_dev(&rs.d_h,             static_cast<size_t>(BLOCK_SIZE) * H);
        alloc_dev(&rs.d_h_norm,        static_cast<size_t>(BLOCK_SIZE) * H);
        alloc_dev(&rs.d_conv_buf,      static_cast<size_t>(BLOCK_SIZE) * H);
        alloc_dev(&rs.d_conv_delta,    static_cast<size_t>(BLOCK_SIZE) * CONV_DELTA_DIM);
        alloc_dev(&rs.d_q,             static_cast<size_t>(BLOCK_SIZE) * Q_LOC);
        alloc_dev(&rs.d_k,             static_cast<size_t>(MAX_INGEST_B) * KV_LOC);
        alloc_dev(&rs.d_v,             static_cast<size_t>(MAX_INGEST_B) * KV_LOC);
        alloc_dev(&rs.d_act_q8,        static_cast<size_t>(BLOCK_SIZE) * (H / 32));
        alloc_dev(&rs.d_mlp_q8,        static_cast<size_t>(BLOCK_SIZE) * (I_LOC / 32));
        alloc_dev(&rs.d_proj,          static_cast<size_t>(BLOCK_SIZE) * H);
        alloc_dev(&rs.d_logits_half,   static_cast<size_t>(BLOCK_SIZE) * V_HALF);
        alloc_dev(&rs.d_top256_ids,    static_cast<size_t>(BLOCK_SIZE) * 256);
        alloc_dev(&rs.d_top256_vals,   static_cast<size_t>(BLOCK_SIZE) * 256);
        alloc_dev(&rs.d_draft_params,  2);
        alloc_dev(&rs.d_ingest_pos,    1);
        ARKUNA_HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&rs.h_pin_ingest_pos), sizeof(int32_t), hipHostMallocNonCoherent));

        // 4. Dedicated 2-slot ping-pong finegrained P2P buffers (zero atomics!)
        for (int s = 0; s < 2; ++s) {
            ARKUNA_HIP_CHECK(hipExtMallocWithFlags(
                reinterpret_cast<void**>(&rs.d_p2p_inbox[s]),
                static_cast<size_t>(MAX_INGEST_B) * H * sizeof(float), hipDeviceMallocFinegrained));
            ARKUNA_HIP_CHECK(hipExtMallocWithFlags(
                reinterpret_cast<void**>(&rs.d_p2p_flags[s]),
                static_cast<size_t>(MAX_INGEST_B) * sizeof(uint64_t), hipDeviceMallocFinegrained));
            ARKUNA_HIP_CHECK(hipExtMallocWithFlags(
                reinterpret_cast<void**>(&rs.d_p2p_params[s]),
                2 * sizeof(int32_t), hipDeviceMallocFinegrained));
            ARKUNA_HIP_CHECK(hipMemset(rs.d_p2p_flags[s], 0, static_cast<size_t>(MAX_INGEST_B) * sizeof(uint64_t)));
            ARKUNA_HIP_CHECK(hipMemset(rs.d_p2p_params[s], 0, 2 * sizeof(int32_t)));
        }
        alloc_dev(&rs.d_p2p_seq, 1);

        // 5. Vocab-parallel W2 LM-Head shard (170.3 MiB/GPU; Rank 1 stream-quantizes from host mmap!)
        const size_t w2_shard_bytes = static_cast<size_t>(V_HALF >> 4) * (H >> 7) * 544ULL;
        ARKUNA_HIP_CHECK(hipMalloc(&rs.d_lm_head_w2, w2_shard_bytes));
        if (r == 0) {
            kernels::launch_quantize_bf16_to_w2_g128_wperm(d_lm_head_bf16_r0, rs.d_lm_head_w2, V_HALF, H, rst);
            ARKUNA_HIP_CHECK(hipStreamSynchronize(rst));
        } else {
            int tfd = ::open(target_bin_path.c_str(), O_RDONLY);
            if (tfd < 0) throw std::runtime_error("DFlash2 TP=2: failed to open target bin for W2 LM-Head shard");
            struct stat tst{};
            if (::fstat(tfd, &tst) != 0) { ::close(tfd); throw std::runtime_error("DFlash2 TP=2: failed to stat target bin"); }
            void* tm = ::mmap(nullptr, static_cast<size_t>(tst.st_size), PROT_READ, MAP_PRIVATE, tfd, 0);
            if (tm == MAP_FAILED) { ::close(tfd); throw std::runtime_error("DFlash2 TP=2: failed to mmap target bin"); }
            const uint8_t* lm_src = static_cast<const uint8_t*>(tm) + target_lm_head_off_bytes + static_cast<size_t>(V_HALF) * H * 2;
            constexpr int32_t CHUNK_ROWS = 8192; // 104 MiB peak temp VRAM on GPU 1!
            uint16_t* d_lm_chunk = nullptr;
            ARKUNA_HIP_CHECK(hipMalloc(&d_lm_chunk, static_cast<size_t>(CHUNK_ROWS) * H * 2));
            for (int32_t row0 = 0; row0 < V_HALF; row0 += CHUNK_ROWS) {
                const int32_t rows = std::min<int32_t>(CHUNK_ROWS, V_HALF - row0);
                ARKUNA_HIP_CHECK(hipMemcpy(d_lm_chunk, lm_src + static_cast<size_t>(row0) * H * 2,
                                             static_cast<size_t>(rows) * H * 2, hipMemcpyHostToDevice));
                uint8_t* w2_dst = static_cast<uint8_t*>(rs.d_lm_head_w2) + static_cast<size_t>(row0 >> 4) * (H >> 7) * 544ULL;
                kernels::launch_quantize_bf16_to_w2_g128_wperm(d_lm_chunk, w2_dst, rows, H, rst);
                ARKUNA_HIP_CHECK(hipStreamSynchronize(rst));
            }
            ARKUNA_HIP_CHECK(hipFree(d_lm_chunk));
            ::munmap(tm, static_cast<size_t>(tst.st_size));
            ::close(tfd);
        }
        rs.ingest_graphs.fill(nullptr);
        rs.ingest_aux_ptr = nullptr;
        rs.ingest_stride = 0;
    }

    ::munmap(mapped, file_size);
    ::close(fd);

    // 6. Rank 0 selector/rerank buffers + P2P candidate inbox + mask_embed copy (26 KiB) to Rank 1
    ARKUNA_HIP_CHECK(hipSetDevice(dev0));
    for (int s = 0; s < 2; ++s) {
        ARKUNA_HIP_CHECK(hipExtMallocWithFlags(
            reinterpret_cast<void**>(&d_tp_cand_inbox_[s]),
            static_cast<size_t>(BLOCK_SIZE) * 64 * sizeof(int32_t), hipDeviceMallocFinegrained));
        ARKUNA_HIP_CHECK(hipExtMallocWithFlags(
            reinterpret_cast<void**>(&d_tp_cand_flags_[s]),
            static_cast<size_t>(BLOCK_SIZE) * sizeof(uint64_t), hipDeviceMallocFinegrained));
        ARKUNA_HIP_CHECK(hipMemset(d_tp_cand_flags_[s], 0, static_cast<size_t>(BLOCK_SIZE) * sizeof(uint64_t)));
    }
    alloc_dev(&d_mask_tok_id_, 1);
    const int32_t mask_id = MASK_TOKEN_ID;
    ARKUNA_HIP_CHECK(hipMemcpy(d_mask_tok_id_, &mask_id, sizeof(int32_t), hipMemcpyHostToDevice));
    kernels::launch_muse_embed_bf16_raw_dev(d_emb_r0, d_mask_tok_id_, tp_[0].d_mask_embed, H, stream0);
    ARKUNA_HIP_CHECK(hipStreamSynchronize(stream0));
    ARKUNA_HIP_CHECK(hipMemcpyPeer(tp_[1].d_mask_embed, dev1, tp_[0].d_mask_embed, dev0, static_cast<size_t>(H) * sizeof(float)));

    alloc_dev(&d_proj_h_,       static_cast<size_t>(BLOCK_SIZE) * SELECTOR_RANK);
    alloc_dev(&d_cand_ids_,     static_cast<size_t>(BLOCK_SIZE) * SELECTOR_TOP_K);
    alloc_dev(&d_cand_vals_,    static_cast<size_t>(BLOCK_SIZE) * SELECTOR_TOP_K);
    alloc_dev(&d_top128_ids_,   static_cast<size_t>(BLOCK_SIZE) * 128);
    alloc_dev(&d_top128_exact_, static_cast<size_t>(BLOCK_SIZE) * 128);
    alloc_dev(&d_out_toks_,     BLOCK_SIZE);
    alloc_dev(&d_probs_,        BLOCK_SIZE);
    d_draft_params_ = tp_[0].d_draft_params;
    ARKUNA_HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&h_pin_tok_), static_cast<size_t>(BLOCK_SIZE) * sizeof(int32_t), hipHostMallocNonCoherent));
    ARKUNA_HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&h_pin_prob_), static_cast<size_t>(BLOCK_SIZE) * sizeof(float), hipHostMallocNonCoherent));
    ARKUNA_HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&h_pin_params_), 2 * sizeof(int32_t), hipHostMallocNonCoherent));

    initialized_ = true;
    std::printf("[MuseGlimmerDFlash2Drafter] Initialized Asymmetric TP=2 Sharded DFlash-2 on GPU %d + GPU %d "
                "(kv_cap=%d, 22.5 MiB KV/GPU, 170.3 MiB W2/GPU, fc=%s)\n",
                dev0, dev1, kv_capacity_, fc_use_q8_ ? "q8_0" : "fp4_wperm");
}

void MuseGlimmerDFlash2Drafter::destroy_tp2() {
    for (int r = 0; r < 2; ++r) {
        auto& rs = tp_[r];
        if (rs.device_id < 0) continue;
        (void)hipSetDevice(rs.device_id);
        for (auto& g : rs.ingest_graphs) {
            if (g != nullptr) { (void)hipGraphExecDestroy(g); g = nullptr; }
        }
        rs.ingest_aux_ptr = nullptr;
        rs.ingest_stride = 0;
        free_dev(rs.d_small_bf16);
        free_dev(rs.d_quant_weights);
        free_dev(rs.d_lm_head_w2);
        free_dev(rs.d_k_cache);
        free_dev(rs.d_v_cache);
        free_dev(rs.d_aux_concat);
        free_dev(rs.d_aux_concat_q8);
        free_dev(rs.d_ctx_raw);
        free_dev(rs.d_ctx_norm_q8);
        free_dev(rs.d_mask_embed);
        free_dev(rs.d_h);
        free_dev(rs.d_h_norm);
        free_dev(rs.d_conv_buf);
        free_dev(rs.d_conv_delta);
        free_dev(rs.d_q);
        free_dev(rs.d_k);
        free_dev(rs.d_v);
        free_dev(rs.d_act_q8);
        free_dev(rs.d_mlp_q8);
        free_dev(rs.d_proj);
        free_dev(rs.d_logits_half);
        free_dev(rs.d_top256_ids);
        free_dev(rs.d_top256_vals);
        free_dev(rs.d_draft_params);
        free_dev(rs.d_ingest_pos);
        if (rs.h_pin_ingest_pos != nullptr) { (void)hipHostFree(rs.h_pin_ingest_pos); rs.h_pin_ingest_pos = nullptr; }
        for (int s = 0; s < 2; ++s) {
            free_dev(rs.d_p2p_inbox[s]);
            free_dev(rs.d_p2p_flags[s]);
            free_dev(rs.d_p2p_params[s]);
        }
        free_dev(rs.d_p2p_seq);
        rs.device_id = -1;
    }
    if (device_id_ >= 0) (void)hipSetDevice(device_id_);
    for (int s = 0; s < 2; ++s) {
        free_dev(d_tp_cand_inbox_[s]);
        free_dev(d_tp_cand_flags_[s]);
    }
    free_dev(d_mask_tok_id_);
    free_dev(d_proj_h_);
    free_dev(d_cand_ids_);
    free_dev(d_cand_vals_);
    free_dev(d_top128_ids_);
    free_dev(d_top128_exact_);
    free_dev(d_out_toks_);
    free_dev(d_probs_);
    d_draft_params_ = nullptr;
    if (h_pin_tok_ != nullptr) { (void)hipHostFree(h_pin_tok_); h_pin_tok_ = nullptr; }
    if (h_pin_prob_ != nullptr) { (void)hipHostFree(h_pin_prob_); h_pin_prob_ = nullptr; }
    if (h_pin_params_ != nullptr) { (void)hipHostFree(h_pin_params_); h_pin_params_ = nullptr; }
    tp_size_ = 1;
    initialized_ = false;
}

void MuseGlimmerDFlash2Drafter::ingest_tp2_rank(
    int rank,
    const float* d_aux_half,
    int32_t stride_toks,
    int32_t n_tok,
    int32_t start_pos,
    hipStream_t stream)
{
    if (!initialized_ || n_tok <= 0) return;
    auto& rs = tp_[rank];
    const auto p2p = make_tp2_p2p_desc(rank);
    constexpr int32_t H_HALF = H / 2;
    constexpr int32_t KV_LOC = KV_DIM / 2;
    constexpr int32_t N_KV_LOC = N_KV / 2;
    const size_t kv_layer_elems = static_cast<size_t>(kv_capacity_) * KV_LOC;

    auto emit_chunk = [&](const float* d_aux_chunk, int32_t chunk, const int32_t* d_pos_ptr) {
        kernels::launch_dflash2_concat_aux_n(
            d_aux_chunk, NUM_AUX, stride_toks, chunk, H_HALF, rs.d_aux_concat, stream);
        kernels::launch_quantize_q8(rs.d_aux_concat, rs.d_aux_concat_q8, chunk * NUM_AUX * H_HALF, stream);
        if (fc_use_q8_) {
            kernels::wmma::launch_gemm_q8_0_q8_batch(
                rs.w_fc_q, rs.d_aux_concat_q8, rs.d_ctx_raw, H, NUM_AUX * H_HALF, chunk, stream);
        } else {
            kernels::launch_gemv_rocmfp4_wperm_q8_batch(
                rs.w_fc_q, rs.d_aux_concat_q8, rs.d_ctx_raw, H, NUM_AUX * H_HALF, chunk, stream);
        }
        kernels::launch_dflash2_tp2_allreduce_add_rmsnorm_bf16_q8_batch(
            nullptr, rs.d_ctx_raw, rs.w_hidden_norm, nullptr, rs.d_ctx_norm_q8,
            p2p, 1ULL, H, chunk, RMS_EPS, stream);
        for (int l = 0; l < NUM_LAYERS; ++l) {
            const auto& L = rs.layers[l];
            kernels::launch_gemv_rocmfp4_wperm_q8_pair_batch(
                L.k_proj_q, rs.d_k, KV_LOC,
                L.v_proj_q, rs.d_v, KV_LOC,
                rs.d_ctx_norm_q8, H, chunk, stream);
            kernels::launch_head_rmsnorm_rope_bf16_batch(
                rs.d_k, L.k_norm, N_KV_LOC, HEAD_DIM, chunk, 0, ROPE_THETA, RMS_EPS, stream, d_pos_ptr);
            kernels::launch_kv_append_f32_to_f16(
                rs.d_k, rs.d_v,
                rs.d_k_cache + static_cast<size_t>(l) * kv_layer_elems,
                rs.d_v_cache + static_cast<size_t>(l) * kv_layer_elems,
                N_KV_LOC, HEAD_DIM, chunk, 0, stream, d_pos_ptr, kv_capacity_);
        }
        kernels::launch_dflash2_tp2_bump_seq(rs.d_p2p_seq, 3ULL, stream);
    };

    if (n_tok <= MAX_INGEST_B) {
        if (rs.ingest_aux_ptr != d_aux_half || rs.ingest_stride != stride_toks) {
            for (auto& g : rs.ingest_graphs) {
                if (g != nullptr) { (void)hipGraphExecDestroy(g); g = nullptr; }
            }
            rs.ingest_aux_ptr = d_aux_half;
            rs.ingest_stride = stride_toks;
        }
        *rs.h_pin_ingest_pos = start_pos;
        ARKUNA_HIP_CHECK(hipMemcpyAsync(rs.d_ingest_pos, rs.h_pin_ingest_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        if (rs.ingest_graphs[n_tok] == nullptr) {
            ARKUNA_HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
            emit_chunk(d_aux_half, n_tok, rs.d_ingest_pos);
            hipGraph_t graph = nullptr;
            ARKUNA_HIP_CHECK(hipStreamEndCapture(stream, &graph));
            ARKUNA_HIP_CHECK(hipGraphInstantiate(&rs.ingest_graphs[n_tok], graph, nullptr, nullptr, 0));
            ARKUNA_HIP_CHECK(hipGraphDestroy(graph));
        }
        ARKUNA_HIP_CHECK(hipGraphLaunch(rs.ingest_graphs[n_tok], stream));
        return;
    }

    for (int32_t off = 0; off < n_tok; off += MAX_INGEST_B) {
        const int32_t chunk = std::min<int32_t>(MAX_INGEST_B, n_tok - off);
        const float* d_aux_chunk = d_aux_half + static_cast<size_t>(off) * H_HALF;
        *rs.h_pin_ingest_pos = start_pos + off;
        ARKUNA_HIP_CHECK(hipMemcpyAsync(rs.d_ingest_pos, rs.h_pin_ingest_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        emit_chunk(d_aux_chunk, chunk, rs.d_ingest_pos);
    }
}

void MuseGlimmerDFlash2Drafter::prepare_draft_tp2_params(int32_t cur_tok, int32_t ctx_len, hipStream_t stream0) {
    h_pin_params_[0] = cur_tok;
    h_pin_params_[1] = ctx_len;
    ARKUNA_HIP_CHECK(hipMemcpyAsync(
        tp_[0].d_draft_params, h_pin_params_, 2 * sizeof(int32_t), hipMemcpyHostToDevice, stream0));
}

void MuseGlimmerDFlash2Drafter::draft_tp2_rank_graph_body(
    int rank,
    int32_t D,
    const uint16_t* d_emb_r0,
    const uint16_t* d_lm_head_bf16_r0,
    hipStream_t stream)
{
    namespace cfg = models::muse_glimmer::config;
    auto& rs = tp_[rank];
    const auto p2p = make_tp2_p2p_desc(rank);
    const int32_t B = D + 1;
    constexpr int32_t Q_LOC = Q_DIM / 2;
    constexpr int32_t KV_LOC = KV_DIM / 2;
    constexpr int32_t I_LOC = I / 2;
    constexpr int32_t N_Q_LOC = N_Q / 2;
    constexpr int32_t N_KV_LOC = N_KV / 2;
    constexpr int32_t V_HALF = static_cast<int32_t>(cfg::VOCAB_SIZE / 2);
    const size_t kv_layer_elems = static_cast<size_t>(kv_capacity_) * KV_LOC;

    // 1. Broadcast anchor raw embed + (cur_tok, ctx_len) from Rank 0 -> Rank 1; fill mask slots 1..D
    if (rank == 0) {
        kernels::launch_dflash2_tp2_rank0_bcast_anchor(
            d_emb_r0, rs.d_draft_params, rs.d_h, p2p, 1ULL, H, stream);
    } else {
        kernels::launch_dflash2_tp2_rank1_recv_anchor(
            rs.d_draft_params, rs.d_h, p2p, 1ULL, H, stream);
    }
    kernels::wmma::launch_dflash2_fill_mask_f32(rs.d_mask_embed, rs.d_h, B, H, stream);

    // 2. Layer-0 input_layernorm -> Q8
    kernels::launch_rmsnorm_bf16_and_q8_batch(
        rs.d_h, rs.layers[0].input_layernorm, rs.d_h_norm, rs.d_act_q8, H, B, RMS_EPS, stream);

    // 3. 5 Sharded DFlash-2 layers (1 zero-s_buf P2P AllReduce per half-layer via linearity of conv1)
    for (int l = 0; l < NUM_LAYERS; ++l) {
        const auto& L = rs.layers[l];

        // Attention half-layer
        kernels::wmma::launch_gemm_q8_0_q8_batch(L.attn_conv_proj_q, rs.d_act_q8, rs.d_conv_delta, CONV_DELTA_DIM, H, B, stream);
        kernels::launch_dflash2_grouped_conv_f32(
            rs.d_h_norm, rs.d_conv_delta, L.attn_conv_base, nullptr, B, H, CONV_GROUP_SIZE, 0, stream, rs.d_act_q8, nullptr);
        kernels::launch_gemv_rocmfp4_wperm_q8_triple_batch(
            L.q_proj_q, rs.d_q, Q_LOC,
            L.k_proj_q, rs.d_k, KV_LOC,
            L.v_proj_q, rs.d_v, KV_LOC,
            rs.d_act_q8, H, B, stream);
        kernels::launch_qk_head_rmsnorm_rope_bf16_batch(
            rs.d_q, L.q_norm, rs.d_k, L.k_norm, N_Q_LOC, N_KV_LOC, HEAD_DIM, B, 0, ROPE_THETA, RMS_EPS, stream, rs.d_draft_params + 1);
        kernels::launch_dflash2_block_attn_8warp_q8(
            rs.d_q,
            rs.d_k_cache + static_cast<size_t>(l) * kv_layer_elems,
            rs.d_v_cache + static_cast<size_t>(l) * kv_layer_elems,
            rs.d_k, rs.d_v, rs.d_act_q8,
            N_Q_LOC, N_KV_LOC, HEAD_DIM, B, 0, SLIDING_WINDOW, kv_capacity_, stream, rs.d_draft_params + 1);
        kernels::launch_gemv_rocmfp4_wperm_q8_batch(L.o_proj_q, rs.d_act_q8, rs.d_proj, H, Q_LOC, B, stream);
        kernels::launch_dflash2_grouped_conv_f32(
            rs.d_proj, rs.d_conv_delta, L.attn_conv_base, rs.d_conv_buf, B, H, CONV_GROUP_SIZE, 1, stream, nullptr, nullptr);
        kernels::launch_dflash2_tp2_allreduce_add_rmsnorm_bf16_q8_batch(
            rs.d_h, rs.d_conv_buf, L.post_attention_layernorm, rs.d_h_norm, rs.d_act_q8,
            p2p, static_cast<uint64_t>(2 + 2 * l), H, B, RMS_EPS, stream);

        // MLP half-layer
        kernels::wmma::launch_gemm_q8_0_q8_batch(L.mlp_conv_proj_q, rs.d_act_q8, rs.d_conv_delta, CONV_DELTA_DIM, H, B, stream);
        kernels::launch_dflash2_grouped_conv_f32(
            rs.d_h_norm, rs.d_conv_delta, L.mlp_conv_base, nullptr, B, H, CONV_GROUP_SIZE, 0, stream, rs.d_act_q8, nullptr);
        kernels::launch_gemv_rocmfp4_wperm_q8_swiglu_q8_batch(
            L.gate_proj_q, L.up_proj_q, rs.d_act_q8, rs.d_mlp_q8, I_LOC, H, B, stream);
        kernels::launch_gemv_rocmfp4_wperm_q8_batch(L.down_proj_q, rs.d_mlp_q8, rs.d_proj, H, I_LOC, B, stream);
        kernels::launch_dflash2_grouped_conv_f32(
            rs.d_proj, rs.d_conv_delta, L.mlp_conv_base, rs.d_conv_buf, B, H, CONV_GROUP_SIZE, 1, stream, nullptr, nullptr);
        const uint16_t* next_w = (l + 1 < NUM_LAYERS) ? rs.layers[l + 1].input_layernorm : rs.w_norm;
        kernels::launch_dflash2_tp2_allreduce_add_rmsnorm_bf16_q8_batch(
            rs.d_h, rs.d_conv_buf, next_w, rs.d_h_norm, rs.d_act_q8,
            p2p, static_cast<uint64_t>(3 + 2 * l), H, B, RMS_EPS, stream);
    }

    // 4. Vocab-parallel W2 rough scan over V_HALF + Top-64 ID exchange -> Exact BF16 rerank on Rank 0
    kernels::launch_gemv_w2_g128_wperm_q8_batch(
        rs.d_lm_head_w2, rs.d_act_q8 + (H / 32), rs.d_logits_half, V_HALF, H, D, stream);
    if (rank == 0) {
        kernels::launch_dflash2_tp2_rank0_merge_rerank_top16(
            rs.d_logits_half, rs.d_top256_ids, rs.d_top256_vals, p2p, 12ULL,
            d_lm_head_bf16_r0, rs.d_h_norm + H, d_top128_ids_, d_top128_exact_,
            d_cand_ids_, d_cand_vals_, V_HALF, H, D,
            cfg::OUTPUT_MULTIPLIER, cfg::FINAL_LOGIT_SOFTCAPPING, stream);
        // 5. Selector chain (Rank 0 only)
        kernels::launch_bf16_gemm_f32(w_sel_hproj_, rs.d_h_norm + H, d_proj_h_, SELECTOR_RANK, H, D, stream);
        for (int32_t j = 0; j < D; ++j) {
            const int32_t* d_prev = (j == 0) ? rs.d_draft_params : (d_out_toks_ + (j - 1));
            kernels::launch_dflash2_selector_step(
                d_proj_h_ + static_cast<size_t>(j) * SELECTOR_RANK,
                d_cand_ids_ + static_cast<size_t>(j) * SELECTOR_TOP_K,
                d_cand_vals_ + static_cast<size_t>(j) * SELECTOR_TOP_K,
                w_sel_pred_cb_, w_sel_succ_cb_,
                0, SELECTOR_RANK, SELECTOR_TOP_K,
                d_out_toks_ + j, stream, d_prev, LOGIT_SOFTCAP, d_probs_ + j);
        }
    } else {
        kernels::launch_dflash2_tp2_rank1_send_top64_ids(
            rs.d_logits_half, rs.d_top256_ids, rs.d_top256_vals, p2p, 12ULL, V_HALF, D, stream);
    }

    kernels::launch_dflash2_tp2_bump_seq(rs.d_p2p_seq, 13ULL, stream);
}

} // namespace spec
} // namespace arkuna
