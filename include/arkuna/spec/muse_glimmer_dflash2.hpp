#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "arkuna/kernels/common.hpp"
#include "arkuna/kernels/dspark.hpp"
#include "arkuna/runtime/model_loader.hpp"

namespace arkuna {
namespace spec {

/**
 * @brief GPU DFlash-2 block-diffusion drafter for meta-models/Muse-Glimmer-1.5-30B
 * (loads meta-models/Muse-Glimmer-1.5-30B-assistant/model.safetensors directly).
 *
 * Optimizations:
 * - Zero weight duplication: shares target model's BF16 TOKEN_EMBD (raw, un-normed) and LM_HEAD
 * - In-VRAM BF16 -> Q8_0 (fc, k/v) and ROCmFP4 (q/o/gate/up/down) quantization at init
 * - Full per-D (1..15) HIP Graph capture of 5 layers + Batched BF16 Unembed + Zero-Sync Selector Chain
 */
class MuseGlimmerDFlash2Drafter {
public:
    static constexpr int32_t NUM_LAYERS      = 5;
    static constexpr int32_t NUM_AUX         = 5;    // target layers {1, 13, 25, 37, 49}
    static constexpr int32_t H               = 6656;
    static constexpr int32_t I               = 19968;
    static constexpr int32_t N_Q             = 32;
    static constexpr int32_t N_KV            = 8;
    static constexpr int32_t HEAD_DIM        = 128;
    static constexpr int32_t Q_DIM           = N_Q * HEAD_DIM;   // 4096
    static constexpr int32_t KV_DIM          = N_KV * HEAD_DIM;  // 1024
    static constexpr int32_t BLOCK_SIZE      = 16;               // 1 anchor + up to 15 draft slots
    static constexpr int32_t CONV_GROUP_SIZE = 16;
    static constexpr int32_t CONV_DELTA_DIM  = 4 * (H / CONV_GROUP_SIZE); // 1664
    static constexpr int32_t SELECTOR_RANK   = 256;
    static constexpr int32_t SELECTOR_TOP_K  = 16;
    static constexpr int32_t MASK_TOKEN_ID   = 201818;
    static constexpr int32_t SLIDING_WINDOW  = 2048;
    static constexpr float   RMS_EPS         = 1e-5f;
    static constexpr float   ROPE_THETA      = 500000.0f;
    static constexpr float   LOGIT_SOFTCAP   = 0.0f; // already applied in shared target BF16 LM-Head

    static constexpr std::array<int32_t, NUM_AUX> TARGET_LAYER_IDS = {1, 13, 25, 37, 49};

    MuseGlimmerDFlash2Drafter() = default;
    ~MuseGlimmerDFlash2Drafter();

    MuseGlimmerDFlash2Drafter(const MuseGlimmerDFlash2Drafter&) = delete;
    MuseGlimmerDFlash2Drafter& operator=(const MuseGlimmerDFlash2Drafter&) = delete;

    void init(
        const std::string& safetensors_path,
        int device_id = 0,
        int32_t max_seq_len = 4096);

    void init_tp2(
        const std::string& safetensors_path,
        int dev0,
        int dev1,
        int32_t max_seq_len,
        const std::string& target_bin_path,
        size_t target_lm_head_off_bytes,
        const uint16_t* d_emb_r0,
        const uint16_t* d_lm_head_bf16_r0,
        hipStream_t stream0,
        hipStream_t stream1);

    bool is_tp2() const noexcept { return tp_size_ == 2; }
    int32_t kv_capacity() const noexcept { return kv_capacity_; }
    int32_t local_kv_dim() const noexcept { return tp_size_ == 2 ? (KV_DIM / 2) : KV_DIM; }

    void destroy();
    void reset_state();

    size_t kv_prefix_elems(int32_t pos) const noexcept;
    void save_kv_prefix(int32_t pos, __half* h_k_dst, __half* h_v_dst, hipStream_t stream) const;
    void restore_kv_prefix(int32_t pos, const __half* h_k_src, const __half* h_v_src, hipStream_t stream);
    void save_kv_prefix_rank(int rank, int32_t pos, __half* h_k_dst, __half* h_v_dst, hipStream_t stream) const;
    void restore_kv_prefix_rank(int rank, int32_t pos, const __half* h_k_src, const __half* h_v_src, hipStream_t stream);

    void ingest_target_hidden(
        const float* d_aux_hidden,
        int32_t stride_toks,
        int32_t n_tok,
        int32_t start_pos,
        hipStream_t stream);

    void ingest_tp2_rank(
        int rank,
        const float* d_aux_half,
        int32_t stride_toks,
        int32_t n_tok,
        int32_t start_pos,
        hipStream_t stream);

    void prepare_draft_tp2_params(int32_t cur_tok, int32_t ctx_len, hipStream_t stream0);

    // Launches 5-layer sharded draft + W2 Top-64 exchange + BF16 rerank + selector directly onto `stream`
    // (100% HIP-Graph-capture safe for combined RUN_SPEC_STEP graphs!).
    void draft_tp2_rank_graph_body(
        int rank,
        int32_t D,
        const uint16_t* d_emb_r0,
        const uint16_t* d_lm_head_bf16_r0,
        hipStream_t stream);

    int32_t draft_block_async(
        int32_t cur_tok,
        int32_t ctx_len,
        int32_t max_draft,
        const runtime::ModelWeights& target_weights,
        hipStream_t stream,
        const void* lm_head_override = nullptr,
        int32_t lm_head_mode = 0,
        const uint16_t* emb_bf16_override = nullptr,
        const uint16_t* lm_head_bf16_override = nullptr);

    void draft_block(
        int32_t cur_tok,
        int32_t ctx_len,
        int32_t max_draft,
        const runtime::ModelWeights& target_weights,
        std::vector<int32_t>& out_draft_toks,
        hipStream_t stream,
        std::vector<float>* out_probs = nullptr,
        const void* lm_head_override = nullptr,
        int32_t lm_head_mode = 0, // 0=bf16, 1=q8_0, 2=rocmfp4
        const uint16_t* emb_bf16_override = nullptr,
        const uint16_t* lm_head_bf16_override = nullptr);

    const int32_t* draft_params_device_ptr() const noexcept { return d_draft_params_; }
    const int32_t* draft_tokens_device_ptr() const noexcept { return d_out_toks_; }
    const float* draft_probs_device_ptr() const noexcept { return d_probs_; }

    bool is_initialized() const noexcept { return initialized_; }

private:
    struct LayerWeights {
        const uint16_t* input_layernorm = nullptr;
        const uint16_t* post_attention_layernorm = nullptr;
        const uint16_t* attn_conv_base = nullptr;
        const uint16_t* attn_conv_proj = nullptr;
        const uint16_t* mlp_conv_base = nullptr;
        const uint16_t* mlp_conv_proj = nullptr;
        const uint16_t* q_proj = nullptr;
        const uint16_t* k_proj = nullptr;
        const uint16_t* v_proj = nullptr;
        const uint16_t* o_proj = nullptr;
        const uint16_t* q_norm = nullptr;
        const uint16_t* k_norm = nullptr;
        const uint16_t* gate_proj = nullptr;
        const uint16_t* up_proj = nullptr;
        const uint16_t* down_proj = nullptr;
        // In-VRAM quantized copies (ROCmFP4 for large GEMMs, Q8_0 for k/v and conv_proj)
        const void* attn_conv_proj_q = nullptr;
        const void* mlp_conv_proj_q = nullptr;
        const void* q_proj_q = nullptr;
        const void* k_proj_q = nullptr;
        const void* v_proj_q = nullptr;
        const void* o_proj_q = nullptr;
        const void* gate_proj_q = nullptr;
        const void* up_proj_q = nullptr;
        const void* down_proj_q = nullptr;
    };

    static constexpr int32_t MAX_INGEST_B = 32;

    struct Tp2ShardState {
        int device_id = -1;
        void* d_small_bf16 = nullptr;
        void* d_quant_weights = nullptr;
        void* d_lm_head_w2 = nullptr;
        const void* w_fc_q = nullptr;
        const uint16_t* w_hidden_norm = nullptr;
        const uint16_t* w_norm = nullptr;
        std::array<LayerWeights, NUM_LAYERS> layers{};

        __half* d_k_cache = nullptr;
        __half* d_v_cache = nullptr;
        float* d_aux_concat = nullptr;
        kernels::BlockQ8* d_aux_concat_q8 = nullptr;
        float* d_ctx_raw = nullptr;
        kernels::BlockQ8* d_ctx_norm_q8 = nullptr;
        float* d_mask_embed = nullptr;
        float* d_h = nullptr;
        float* d_h_norm = nullptr;
        float* d_conv_buf = nullptr;
        float* d_conv_delta = nullptr;
        float* d_q = nullptr;
        float* d_k = nullptr;
        float* d_v = nullptr;
        kernels::BlockQ8* d_act_q8 = nullptr;
        kernels::BlockQ8* d_mlp_q8 = nullptr;
        float* d_proj = nullptr;
        float* d_logits_half = nullptr;
        int32_t* d_top256_ids = nullptr;
        float* d_top256_vals = nullptr;
        int32_t* d_draft_params = nullptr;
        int32_t* d_ingest_pos = nullptr;
        int32_t* h_pin_ingest_pos = nullptr;

        // Dedicated 2-slot finegrained P2P ping-pong buffers
        float* d_p2p_inbox[2] = {nullptr, nullptr};
        uint64_t* d_p2p_flags[2] = {nullptr, nullptr};
        int32_t* d_p2p_params[2] = {nullptr, nullptr};
        uint64_t* d_p2p_seq = nullptr;

        std::array<hipGraphExec_t, MAX_INGEST_B + 1> ingest_graphs{};
        const float* ingest_aux_ptr = nullptr;
        int32_t ingest_stride = 0;
    };

    kernels::DFlash2Tp2P2PDesc make_tp2_p2p_desc(int rank) const noexcept;
    void destroy_tp2();

    bool initialized_ = false;
    int tp_size_ = 1;
    int device_id_ = 0;
    int32_t max_seq_len_ = 0;
    int32_t kv_capacity_ = 0;
    std::array<Tp2ShardState, 2> tp_{};
    int32_t* d_tp_cand_inbox_[2] = {nullptr, nullptr}; // Rank 0 only, finegrained [BLOCK_SIZE * 64]
    uint64_t* d_tp_cand_flags_[2] = {nullptr, nullptr}; // Rank 0 only, finegrained [BLOCK_SIZE]

    void* d_blob_ = nullptr;
    void* d_small_bf16_ = nullptr;
    size_t blob_bytes_ = 0;
    void* d_quant_weights_ = nullptr;
    bool fc_use_q8_ = false;
    bool use_2bit_head_ = true;
    void* d_lm_head_w2_ = nullptr;
    const void* lm_head_w2_src_ = nullptr;

    const uint16_t* w_fc_ = nullptr;
    const void* w_fc_q8_ = nullptr;
    const uint16_t* w_hidden_norm_ = nullptr;
    const uint16_t* w_norm_ = nullptr;
    const uint16_t* w_sel_hproj_ = nullptr;
    const uint16_t* w_sel_pred_cb_ = nullptr;
    const uint16_t* w_sel_succ_cb_ = nullptr;
    std::array<LayerWeights, NUM_LAYERS> layers_{};

    // 5-layer FP16 KV cache for ingested target context hidden states
    __half* d_k_cache_ = nullptr;
    __half* d_v_cache_ = nullptr;

    float* d_aux_concat_ = nullptr;
    kernels::BlockQ8* d_aux_concat_q8_ = nullptr;
    float* d_ctx_raw_ = nullptr;
    float* d_ctx_norm_ = nullptr;
    kernels::BlockQ8* d_ctx_norm_q8_ = nullptr;
    float* d_mask_embed_ = nullptr;
    int32_t* d_mask_tok_id_ = nullptr;
    const void* cached_embed_ptr_ = nullptr;

    float* d_h_ = nullptr;
    float* d_h_norm_ = nullptr;
    float* d_conv_buf_ = nullptr;
    float* d_conv_delta_ = nullptr;
    float* d_q_ = nullptr;
    float* d_k_ = nullptr;
    float* d_v_ = nullptr;
    float* d_attn_out_ = nullptr;
    float* d_proj_ = nullptr;
    float* d_gate_ = nullptr;
    float* d_up_ = nullptr;
    kernels::BlockQ8* d_act_q8_ = nullptr;
    kernels::BlockQ8* d_mlp_q8_ = nullptr;
    float* d_logits_ = nullptr;
    float* d_proj_h_ = nullptr;
    int32_t* d_cand_ids_ = nullptr;
    float* d_cand_vals_ = nullptr;
    int32_t* d_top256_ids_ = nullptr;
    float* d_top256_vals_ = nullptr;
    int32_t* d_top128_ids_ = nullptr;
    float* d_top128_exact_ = nullptr;
    int32_t* d_out_toks_ = nullptr;
    float* d_probs_ = nullptr;
    int32_t* d_draft_params_ = nullptr;
    int32_t* d_ingest_pos_ = nullptr;

    int32_t* h_pin_tok_ = nullptr;
    float* h_pin_prob_ = nullptr;
    int32_t* h_pin_params_ = nullptr;
    int32_t* h_pin_ingest_pos_ = nullptr;
    std::array<hipGraphExec_t, BLOCK_SIZE> draft_graph_exec_{};
    std::array<const void*, BLOCK_SIZE> draft_graph_out_w_{};
    std::array<hipGraphExec_t, MAX_INGEST_B + 1> ingest_graph_exec_{};
    const float* ingest_graph_aux_ptr_ = nullptr;
    int32_t ingest_graph_stride_ = 0;
};

} // namespace spec
} // namespace arkuna
