#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "arkuna/runtime/engine_interface.hpp"
#include "arkuna/runtime/model_loader.hpp"
#include "arkuna/runtime/state_slot_pool.hpp"
#include "arkuna/runtime/suffix_drafter.hpp"
#include "arkuna/kernels/common.hpp"
#include "arkuna/kernels/muse_glimmer.hpp"
#include "arkuna/models/muse_glimmer/config.hpp"
#include "arkuna/models/muse_glimmer/offsets.hpp"
#include "arkuna/spec/muse_glimmer_dflash2.hpp"

namespace arkuna {
namespace models {
namespace muse_glimmer {

/**
 * @brief Arkuna Muse-Glimmer-1.5-30B Inference Engine on gfx1201 (Radeon AI PRO R9700)
 *
 * Features:
 * - 52-layer Dense Transformer (39 SWA RoPE + 13 Full NoPE, GQA 32Q / 2KV, head_dim=128)
 * - Weightless Normed Embedding, Centered Sandwich RMSNorms (pre=1e-5, post=1e-8),
 *   Weightless QK-Norm (Q * 3.87), Sigmoid Gated Attention Output, SwiGLU MLP,
 *   BF16 LM-Head with output_multiplier + tanh(20.0) softcapping
 * - Ring-buffered FP16 SWA KV cache (2048 window) + FP16 Full KV cache
 * - Full HIP Graph capture for Decode (B=1), Verify (B=2..8), and Prefill (B=4/16/32)
 * - Suffix Lookup Speculative Decoding + GPU Strict Rejection Sampling
 */
class MuseGlimmerEngine final : public runtime::IInferenceEngine {
public:
    static constexpr int32_t MAX_BATCH = 256;
    static constexpr int32_t MAX_VERIFY_BATCH = 16;

    MuseGlimmerEngine() = default;
    ~MuseGlimmerEngine() override;

    MuseGlimmerEngine(const MuseGlimmerEngine&) = delete;
    MuseGlimmerEngine& operator=(const MuseGlimmerEngine&) = delete;

    const char* model_arch() const noexcept override { return config::MODEL_ARCH; }
    const char* model_name() const noexcept override { return config::MODEL_NAME; }
    size_t vocab_size() const noexcept override { return config::VOCAB_SIZE; }
    bool is_eos_token(int32_t token_id) const noexcept override {
        return token_id == config::TOKEN_EOS || token_id == config::TOKEN_EOT;
    }

    void init(const std::string& bin_path, int device_id = 1, int32_t max_seq_len = 4096) override;
    void set_tp_devices(const std::vector<int>& device_ids) override;
    int tp_size() const noexcept override { return tp_size_; }
    void init_drafter(const std::string& drafter_path) override;
    bool has_drafter() const noexcept override { return dflash2_.is_initialized(); }
    bool has_recurrent_state() const noexcept override { return false; }
    void destroy() override;
    void reset_state() override;

    void save_state_slot(int32_t slot, int32_t pos) override;
    int32_t restore_state_slot(int32_t slot) override;
    void clear_state_slots() noexcept override {
        slot_pool_.clear_logical_slots();
        last_spec_valid_ = false;
    }
    int32_t state_slot_pos(int32_t slot) const noexcept override {
        return slot_pool_.slot_pos(slot);
    }
    bool truncate_last_spec_step(int32_t keep_forwarded) override;

    bool supports_fork_decode() const noexcept override { return true; }
    int32_t max_fork_branches() const noexcept override { return MAX_FORK_BRANCHES; }
    void begin_fork_session(int32_t prefix_len, int32_t K, int32_t max_delta) override;
    void step_fork_decode_batch(
        const int32_t* branch_toks,
        int32_t step,
        int32_t K,
        int32_t* out_next_toks) override;
    bool commit_fork_branch(int32_t winner_branch, int32_t committed_len) override;

    void step_prefill_batch4(const int32_t* token_ids, int32_t pos) override;
    void step_prefill_batch8(const int32_t* token_ids, int32_t pos) override;
    void step_prefill_batch16(const int32_t* token_ids, int32_t pos) override;
    void step_prefill_batch32(const int32_t* token_ids, int32_t pos) override;
    void step_prefill_batch128(const int32_t* token_ids, int32_t pos) override;
    void step_prefill_batch512(const int32_t* token_ids, int32_t pos) override;

    void step_forward(int32_t token_id, int32_t pos, bool compute_logits = true) override;
    int32_t step_decode_greedy(int32_t token_id, int32_t pos) override;

    void step_verify_batch(
        const int32_t* token_ids,
        int32_t pos,
        int32_t B,
        int32_t* out_argmax = nullptr) override;

    std::vector<int32_t> step_speculative_mtp(
        int32_t& io_cur_tok,
        int32_t& io_pos,
        int32_t draft_len = 5) override;

    std::vector<int32_t> step_speculative_external(
        int32_t& io_cur_tok,
        int32_t& io_pos,
        const int32_t* draft_toks,
        int32_t draft_len,
        bool sync_mtp_state = true) override;

    std::vector<int32_t> step_speculative_hybrid(
        int32_t& io_cur_tok,
        int32_t& io_pos,
        const std::vector<int32_t>& history,
        int32_t mtp_draft_len = 5,
        const runtime::SuffixDraftConfig& suffix_cfg = runtime::SuffixDraftConfig{},
        bool* out_used_suffix = nullptr) override;

    void set_use_hip_graph(bool enable) noexcept override { use_hip_graph_ = enable; }
    bool use_hip_graph() const noexcept override { return use_hip_graph_; }

    void set_sampling_config(const runtime::SamplingConfig& cfg) noexcept override {
        sampling_cfg_ = cfg;
        sample_step_counter_ = 0;
        if (tp_size_ == 2 && initialized_) {
            const int32_t new_k = compute_tp2_topk_k();
            if (new_k != tp2_topk_k_) {
                destroy_tp2_topk_graphs();
                tp2_topk_k_ = new_k;
            }
        } else if (tp_size_ == 2) {
            tp2_topk_k_ = compute_tp2_topk_k();
        }
    }
    runtime::SamplingConfig sampling_config() const noexcept override { return sampling_cfg_; }

    void set_penalty_counts(const int32_t* h_counts, size_t n_vocab) override;
    void update_penalty_token(int32_t tok_id, int32_t delta) override;
    void clear_penalty_counts() override;
    void set_logit_bitmask(const uint32_t* h_bitmask, int32_t rows, int32_t words_per_row) override;
    void clear_logit_bitmask() override;
    void set_collect_logprobs(bool enable) noexcept override {
        collect_logprobs_ = enable;
        if (!enable) last_step_logprobs_.clear();
    }
    const std::vector<float>& last_step_logprobs() const override { return last_step_logprobs_; }
    void propose_draft(
        int32_t cur_tok,
        int32_t pos,
        int32_t draft_len,
        const std::vector<int32_t>& history,
        std::vector<int32_t>& out_draft) override;

    void copy_logits_to_host(std::vector<float>& out) const override;
    const float* logits_device_ptr() const noexcept override { return d_logits_; }
    hipStream_t stream() const noexcept override { return stream_; }

    int32_t max_seq_len() const noexcept override { return max_seq_len_; }
    int32_t max_verify_batch() const noexcept override { return MAX_VERIFY_BATCH; }
    bool is_initialized() const noexcept override { return initialized_; }

private:
    static constexpr int32_t MAX_FORK_BRANCHES = 8;

    enum GraphSlot : int {
        G_DECODE_LOGITS = 0,
        G_DECODE_NOLOGITS = 1,
        G_DECODE_TOPK = 2,
        G_PREFILL_4 = 3,
        G_PREFILL_8 = 4,
        G_PREFILL_16 = 5,
        G_PREFILL_32 = 6,
        G_PREFILL_128 = 7,
        G_PREFILL_256 = 8,
        G_VERIFY_BASE = 9, // G_VERIFY_BASE + B for B in [2..MAX_VERIFY_BATCH] (full logits)
        G_VERIFY_TOPK_BASE = G_VERIFY_BASE + MAX_VERIFY_BATCH + 1, // G_VERIFY_TOPK_BASE + B (distributed Top-K)
        G_SPEC_STEP_BASE = G_VERIFY_TOPK_BASE + MAX_VERIFY_BATCH + 1, // G_SPEC_STEP_BASE + D (1..MAX_VERIFY_BATCH-1)
        G_FORK_BASE = G_SPEC_STEP_BASE + MAX_VERIFY_BATCH, // G_FORK_BASE + K (1..MAX_FORK_BRANCHES, full logits)
        G_FORK_TOPK_BASE = G_FORK_BASE + MAX_FORK_BRANCHES + 1, // G_FORK_TOPK_BASE + K (distributed Top-K)
        G_NUM_SLOTS = G_FORK_TOPK_BASE + MAX_FORK_BRANCHES + 1
    };

    struct Tp2LayerWeights {
        const float* input_layernorm = nullptr;
        const float* post_attention_layernorm = nullptr;
        const float* pre_feedforward_layernorm = nullptr;
        const float* post_feedforward_layernorm = nullptr;
        const void* q_proj = nullptr;
        const void* k_proj = nullptr;
        const void* v_proj = nullptr;
        const void* o_proj = nullptr;
        const void* attn_gate_proj = nullptr;
        const void* mlp_gate_proj = nullptr;
        const void* mlp_up_proj = nullptr;
        const void* mlp_down_proj = nullptr;
    };

    struct Tp2RankState {
        int device_id = -1;
        hipStream_t stream = nullptr;
        uint8_t* d_shard_blob = nullptr;
        size_t shard_blob_bytes = 0;
        const float* d_output_norm = nullptr;
        void* d_lm_head_shard = nullptr;
        std::array<Tp2LayerWeights, config::NUM_HIDDEN_LAYERS> layers{};

        __half* d_k_swa = nullptr;
        __half* d_v_swa = nullptr;
        __half* d_k_full = nullptr;
        __half* d_v_full = nullptr;
        uint8_t* d_k_full_fp8 = nullptr;
        uint8_t* d_v_full_fp8 = nullptr;
        float2* d_kv_full_scale = nullptr;

        // Lazy Shared-Prefix Mini-Thought Fork KV Arena (allocated on first begin_fork_session)
        __half* d_fork_k_swa = nullptr;
        __half* d_fork_v_swa = nullptr;
        __half* d_fork_k_full = nullptr;
        __half* d_fork_v_full = nullptr;
        uint8_t* d_fork_k_full_fp8 = nullptr;
        uint8_t* d_fork_v_full_fp8 = nullptr;
        float2* d_fork_sc_full_fp8 = nullptr;
        int32_t* d_fork_params = nullptr;     // [2] = {prefix_len, step}
        int32_t* h_pin_fork_params = nullptr; // [2] pinned host staging

        float* d_x = nullptr;
        float* d_norm_out = nullptr;
        kernels::BlockQ8* d_x_q8 = nullptr;
        float* d_q = nullptr;
        float* d_k = nullptr;
        float* d_v = nullptr;
        float* d_attn_gate = nullptr;
        kernels::BlockQ8* d_attn_q8 = nullptr;
        float* d_attn_out = nullptr;
        float* d_mlp_gate = nullptr;
        float* d_mlp_up = nullptr;
        kernels::BlockQ8* d_mlp_q8 = nullptr;
        float* d_mlp_out = nullptr;
        float* d_logits_half = nullptr;
        kernels::MuseTp2TopKEntry* d_topk_chunks = nullptr; // [MAX_VERIFY_BATCH * 32 * 64]
        float* d_aux_hidden_half = nullptr; // [NUM_AUX * MAX_BATCH * (H/2)] for TP=2 DFlash-2
        int32_t* d_pos0 = nullptr;

        // Finegrained 2-slot ping-pong P2P receive buffers (never use PCIe atomics)
        void* d_p2p_inbox[2] = {nullptr, nullptr};
        uint64_t* d_p2p_flags[2] = {nullptr, nullptr};
        int32_t* d_p2p_pos0[2] = {nullptr, nullptr};
        uint64_t* d_p2p_seq = nullptr;

        std::array<hipGraphExec_t, G_NUM_SLOTS> graphs{};
    };

    enum class WorkerCmd : int {
        NONE = 0,
        RUN_FORWARD = 1,
        RESET_STATE = 2,
        SAVE_SLOT = 3,
        RESTORE_SLOT = 4,
        STOP = 5,
        INGEST_DFLASH = 6,
        RUN_SPEC_STEP = 7,
        RUN_DRAFT_TP2 = 8,
        ALLOC_FORK_ARENA = 9,
        RUN_FORK_FORWARD = 10,
        COMMIT_FORK = 11,
    };

    const void* weight_ptr(const weights::TensorSpan& span) const noexcept;
    void parse_runtime_spans(const arkuna::weights::ArkunaBinHeader& hdr, const void* inline_table_bytes);
    void init_tp2(const std::string& bin_path, int32_t max_seq_len);
    void destroy_tp2();
    void destroy_tp2_graphs();
    void destroy_tp2_topk_graphs();
    int32_t compute_tp2_topk_k() const noexcept;
    void run_tp2_rank_forward(int rank, int32_t B, bool compute_logits, bool topk_only = false, bool is_fork = false);
    void dispatch_tp2_forward(int32_t B, bool compute_logits, int graph_slot, bool topk_only = false, bool is_fork = false);
    void ensure_fork_arena_rank(int rank, int32_t k_cap, int32_t delta_cap);
    void free_fork_arena_rank(int rank);
    void commit_fork_branch_rank(int rank, int32_t winner_branch, int32_t committed_len);
    void ensure_fork_arena_tp1(int32_t k_cap, int32_t delta_cap);
    void free_fork_arena_tp1();
    void destroy_fork_graphs();
    void dispatch_tp2_spec_step(int32_t cur_tok, int32_t orig_pos, int32_t D);
    void dispatch_tp2_draft_only(int32_t cur_tok, int32_t orig_pos, int32_t D, std::vector<int32_t>& out_draft);
    bool needs_full_logits() const noexcept {
        return !sampling_cfg_.fits_topk64_fastpath() ||
               (penalty_active_ && sampling_cfg_.has_penalties()) ||
               logit_bitmask_rows_ > 0 ||
               collect_logprobs_;
    }
    void apply_logits_filters_if_needed(int32_t B, const int32_t* d_draft_toks);
    void ingest_dflash_hidden(int32_t n_tok, int32_t start_pos);
    void tp2_worker_loop();
    void send_worker_cmd(WorkerCmd cmd);
    kernels::MuseTp2P2PDesc make_p2p_desc(int rank) const noexcept;
    kernels::MuseTp2TopKP2PDesc make_topk_p2p_desc(int rank) const noexcept;

    void run_forward_batch(int32_t B, bool compute_logits, bool is_fork = false);
    void run_verify_graph_only(int32_t B);
    void run_prefill_batch(const int32_t* token_ids, int32_t pos, int32_t B, hipGraphExec_t& graph_exec);
    void destroy_graphs();
    void free_state_slots();
    void free_single_slot(int32_t slot);
    void note_vram_write(int32_t write_pos) noexcept;

    bool initialized_ = false;
    bool use_hip_graph_ = true;
    int device_id_ = 0;
    int tp_size_ = 1;
    std::vector<int> tp_devices_;
    std::string bin_path_;
    int32_t max_seq_len_ = 4096;
    int32_t swa_capacity_ = 2048;

    // Asymmetric TP=2 state (Rank 0 = Master with embed/DFlash-2, Rank 1 = minimal Worker)
    std::array<Tp2RankState, 2> tp_{};
    uint16_t* d_tp_token_embd_ = nullptr;   // Rank 0 only (2.505 GiB BF16)
    uint16_t* d_tp_lm_head_bf16_ = nullptr; // Rank 0 only, lazy-loaded for DFlash-2 (2.505 GiB BF16)
    uint64_t* d_tp_logit_flags_ = nullptr;  // Rank 0 only, finegrained [64]
    kernels::MuseTp2TopKEntry* d_topk_merged_ = nullptr; // Rank 0 only, [MAX_VERIFY_BATCH * 64]
    kernels::MuseTp2TopKEntry* d_tp_topk_inbox_[2] = {nullptr, nullptr}; // Rank 0 only, finegrained
    uint64_t* d_tp_topk_flags_[2] = {nullptr, nullptr}; // Rank 0 only, finegrained [MAX_VERIFY_BATCH]
    int32_t tp2_topk_k_ = 1;

    // Rank 1 persistent worker thread with hybrid spin-then-park mailbox
    std::thread tp_worker_;
    std::mutex tp_mtx_;
    std::condition_variable tp_cv_;
    std::atomic<uint64_t> tp_cmd_seq_{0};
    std::atomic<uint64_t> tp_done_seq_{0};
    std::atomic<bool> tp_sleeping_{false};
    WorkerCmd tp_cmd_ = WorkerCmd::NONE;
    int32_t tp_cmd_B_ = 1;
    bool tp_cmd_logits_ = false;
    bool tp_cmd_topk_only_ = false;
    bool tp_cmd_use_graph_ = true;
    int tp_cmd_graph_slot_ = 0;
    int32_t tp_cmd_slot_ = 0;
    int32_t tp_cmd_pos_ = 0;
    int32_t tp_cmd_reuse_rows_ = 0;
    int32_t tp_cmd_D_ = 1;
    int32_t tp_cmd_n_tok_ = 1;
    int32_t tp_cmd_fork_k_ = 0;
    int32_t tp_cmd_fork_delta_ = 0;
    int32_t tp_cmd_fork_step_ = 0;
    int32_t tp_cmd_fork_winner_ = 0;
    int32_t tp_cmd_fork_len_ = 0;
    std::exception_ptr tp_worker_err_ = nullptr;

    // Host KV snapshot slots for prefix caching (Rank 1 shards in TP=2)
    struct HostKVSlot {
        uint8_t* fixed_slab = nullptr;
        size_t fixed_slab_bytes = 0;
        uint8_t* full_slab = nullptr;
        size_t full_slab_bytes = 0;
        __half* k_swa = nullptr;
        __half* v_swa = nullptr;
        __half* k_full = nullptr;
        __half* v_full = nullptr;
        uint8_t* k_full_fp8 = nullptr;
        uint8_t* v_full_fp8 = nullptr;
        float2* kv_full_scale = nullptr;
        __half* k_swa_r1 = nullptr;
        __half* v_swa_r1 = nullptr;
        __half* k_full_r1 = nullptr;
        __half* v_full_r1 = nullptr;
        uint8_t* k_full_fp8_r1 = nullptr;
        uint8_t* v_full_fp8_r1 = nullptr;
        float2* kv_full_scale_r1 = nullptr;
        __half* k_dflash = nullptr;
        __half* v_dflash = nullptr;
        __half* k_dflash_r1 = nullptr;
        __half* v_dflash_r1 = nullptr;
        size_t swa_cap_elems = 0;
        size_t full_cap_elems = 0;
        size_t full_cap_rows = 0;
        size_t dflash_cap_elems = 0;
        int32_t dflash_rows = 0;
    };

    runtime::ModelWeights weights_;
    hipStream_t stream_ = nullptr;

    // Runtime-resolved TensorSpan layout (compile-time weights::* default, or inline table when flags & 1)
    weights::TensorSpan span_token_embd_ = weights::TOKEN_EMBD;
    weights::TensorSpan span_output_norm_ = weights::OUTPUT_NORM;
    weights::TensorSpan span_lm_head_ = weights::LM_HEAD;
    std::array<weights::LayerSpans, config::NUM_HIDDEN_LAYERS> layer_spans_ = weights::LAYERS;
    std::array<bool, config::NUM_HIDDEN_LAYERS> mlp_is_3bit_{};
    std::array<bool, config::NUM_HIDDEN_LAYERS> mlp_gate_g32_{};
    std::array<bool, config::NUM_HIDDEN_LAYERS> mlp_down_g32_{};
    std::array<bool, config::NUM_HIDDEN_LAYERS> mlp_rot128_{};

    // KV caches:
    //   SWA : [39, swa_capacity_, 2, 128] FP16
    //   Full: [13, max_seq_len_,  2, 128] Native FP8 E4M3FN (+ float2 scale) or FP16
    bool full_kv_fp8_ = true;
    __half* d_k_swa_ = nullptr;
    __half* d_v_swa_ = nullptr;
    __half* d_k_full_ = nullptr;
    __half* d_v_full_ = nullptr;
    uint8_t* d_k_full_fp8_ = nullptr;
    uint8_t* d_v_full_fp8_ = nullptr;
    float2* d_kv_full_scale_ = nullptr;
    size_t swa_kv_elems_ = 0;
    size_t full_kv_elems_ = 0;
    size_t full_scale_elems_ = 0;

    // Scratch buffers (sized for MAX_BATCH = 32)
    float* d_x_ = nullptr;
    float* d_norm_out_ = nullptr;
    kernels::BlockQ8* d_x_q8_ = nullptr;

    float* d_q_ = nullptr;
    float* d_k_ = nullptr;
    float* d_v_ = nullptr;
    float* d_attn_gate_ = nullptr;
    kernels::BlockQ8* d_attn_q8_ = nullptr;
    float* d_attn_out_ = nullptr;

    float* d_mlp_gate_ = nullptr;
    float* d_mlp_up_ = nullptr;
    kernels::BlockQ8* d_mlp_q8_ = nullptr;
    float* d_mlp_out_ = nullptr;

    float* d_logits_ = nullptr;

    // Device-side control / sampling buffers (HIP Graph safe)
    int32_t* d_tokens_ = nullptr;
    int32_t* d_pos0_ = nullptr;
    int32_t* d_sample_tok_ = nullptr;
    int32_t* d_draft_toks_ = nullptr;
    int32_t* d_spec_out_ = nullptr; // contiguous [accepted[0..15], matched]
    int32_t* d_accepted_ = nullptr;
    int32_t* d_matched_ = nullptr;
    int32_t* h_pin_spec_ = nullptr; // pinned [accepted[0..15], matched, single_sample_tok]

    // Captured HIP Graphs
    hipGraphExec_t decode_graph_exec_ = nullptr;
    hipGraphExec_t decode_nologits_graph_exec_ = nullptr;
    hipGraphExec_t prefill4_graph_exec_ = nullptr;
    hipGraphExec_t prefill8_graph_exec_ = nullptr;
    hipGraphExec_t prefill16_graph_exec_ = nullptr;
    hipGraphExec_t prefill32_graph_exec_ = nullptr;
    hipGraphExec_t prefill128_graph_exec_ = nullptr;
    hipGraphExec_t prefill256_graph_exec_ = nullptr;
    std::array<hipGraphExec_t, MAX_VERIFY_BATCH + 1> verify_graph_exec_{};
    std::array<hipGraphExec_t, MAX_FORK_BRANCHES + 1> fork_graph_exec_{};

    // Shared-Prefix Mini-Thought Fork state (TP=1 lazy arena + shared metadata)
    int32_t fork_k_cap_ = 0;
    int32_t fork_delta_cap_ = 0;
    int32_t fork_prefix_len_ = 0;
    int32_t fork_active_k_ = 0;
    int32_t fork_steps_done_ = 0;
    bool fork_session_active_ = false;
    __half* d_fork_k_swa_ = nullptr;
    __half* d_fork_v_swa_ = nullptr;
    __half* d_fork_k_full_ = nullptr;
    __half* d_fork_v_full_ = nullptr;
    uint8_t* d_fork_k_full_fp8_ = nullptr;
    uint8_t* d_fork_v_full_fp8_ = nullptr;
    float2* d_fork_sc_full_fp8_ = nullptr;
    int32_t* d_fork_params_ = nullptr;
    int32_t* h_pin_fork_params_ = nullptr;
    int32_t* d_fork_out_toks_ = nullptr;
    int32_t* h_pin_fork_toks_ = nullptr;

    // Double-buffered host staging for large prefill batches (B > 32, race-free async H2D)
    std::array<std::array<int32_t, MAX_BATCH>, 2> h_tokens_staging_{};
    int staging_slot_ = 0;

    // Optional DFlash-2 drafter + target aux hidden taps [5, MAX_BATCH, H]
    spec::MuseGlimmerDFlash2Drafter dflash2_;
    float* d_aux_hidden_ = nullptr;

    // Optional in-VRAM quantized lm_head (0=bf16, 1=q8_0, 2=rocmfp4 via ARKUNA_MUSE_LM_HEAD_QUANT)
    int32_t lm_head_mode_ = 0;
    void* d_lm_head_quant_ = nullptr;
    // Phase 3 (③): On-GPU WPERM layout for all ROCmFP4 weights (ARKUNA_MUSE_WPERM=0 to disable)
    bool wperm_enabled_ = true;
    // Track A: RDNA 4 DP4A/WMMA regime-aware adaptive draft length (ARKUNA_MUSE_ADAPTIVE_D=0 to disable)
    bool adaptive_d_enabled_ = true;
    float ema_accept_len_ = 5.5f;
    bool last_full_hit_ = true;
    // Track B: Fusion toggles (default ON; =0 to fall back for A/B)
    bool fused_mlp_enabled_ = true;
    bool fused_attn_enabled_ = true;

    std::array<HostKVSlot, MAX_STATE_SLOTS> state_slots_;
    runtime::PinnedStateSlotPool<MAX_STATE_SLOTS> slot_pool_;
    bool last_spec_valid_ = false;
    int32_t last_spec_pos_ = 0;
    int32_t last_spec_committed_ = 0;

    runtime::SamplingConfig sampling_cfg_{};
    uint64_t sample_step_counter_ = 0;

    // Optional penalty, bitmask, and logprob buffers (lazily allocated)
    int32_t* d_penalty_counts_ = nullptr;
    bool penalty_active_ = false;
    uint32_t* d_logit_bitmask_ = nullptr;
    int32_t logit_bitmask_rows_ = 0;
    int32_t logit_bitmask_words_ = 0;
    float* d_step_logprobs_ = nullptr;
    bool collect_logprobs_ = false;
    std::vector<float> last_step_logprobs_;
};

} // namespace muse_glimmer
} // namespace models
} // namespace arkuna
