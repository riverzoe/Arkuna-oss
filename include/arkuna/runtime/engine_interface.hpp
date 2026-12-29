#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <hip/hip_runtime.h>

#include "arkuna/runtime/suffix_drafter.hpp"
#include "arkuna/runtime/sampling.hpp"

namespace arkuna {
namespace runtime {

struct DynamicMtpConfig {
    int32_t min_draft = 1;           // Minimum MTP draft tokens before allowing early exit
    int32_t max_draft = 5;           // Maximum MTP draft tokens when confidence stays high
    float   margin_threshold = 2.5f; // Continue drafting while (top1_logit - top2_logit) >= threshold
};

/**
 * @brief Model-agnostic inference engine interface for Arkuna runtimes & servers.
 *
 * Concrete model implementations (e.g., MuseGlimmerEngine)
 * implement this interface while using compile-time fixed offsets and specialized HIP kernels
 * internally for zero-overhead execution on gfx1201.
 */
class IInferenceEngine {
public:
    static constexpr int32_t MAX_STATE_SLOTS = 8;

    virtual ~IInferenceEngine() = default;

    // ------------------------------------------------------------------------
    // Model Metadata & Capabilities
    // ------------------------------------------------------------------------
    virtual const char* model_arch() const noexcept = 0;
    virtual const char* model_name() const noexcept = 0;
    virtual size_t vocab_size() const noexcept = 0;
    virtual bool is_eos_token(int32_t token_id) const noexcept = 0;
    virtual bool supports_mtp() const noexcept { return false; }
    virtual bool has_drafter() const noexcept { return false; }
    virtual bool has_recurrent_state() const noexcept { return true; }

    // ------------------------------------------------------------------------
    // Lifecycle & State Management
    // ------------------------------------------------------------------------
    virtual void init(const std::string& bin_path, int device_id = 1, int32_t max_seq_len = 4096) = 0;
    virtual void set_tp_devices(const std::vector<int>& device_ids) { (void)device_ids; }
    virtual int tp_size() const noexcept { return 1; }
    virtual void init_drafter(const std::string& drafter_path) { (void)drafter_path; }
    virtual void destroy() = 0;
    virtual void reset_state() = 0;

    virtual void save_state_slot(int32_t slot, int32_t pos) = 0;
    virtual int32_t restore_state_slot(int32_t slot) = 0;
    virtual void clear_state_slots() noexcept = 0;
    virtual int32_t state_slot_pos(int32_t slot) const noexcept = 0;

    /**
     * @brief TransKV: Truncate/commit the most recent speculative verification step down to
     * `keep_forwarded` tokens (`1 <= keep_forwarded <= committed_step_len`) in O(1) on GPU
     * without re-prefilling. Returns true if active VRAM state is now exact at
     * `last_spec_start_pos + keep_forwarded`.
     */
    virtual bool truncate_last_spec_step(int32_t keep_forwarded) {
        (void)keep_forwarded;
        return false;
    }

    // ------------------------------------------------------------------------
    // Optional Shared-Prefix Parallel Fork Decoding (VRAM-resident K=2..8)
    // ------------------------------------------------------------------------
    virtual bool supports_fork_decode() const noexcept { return false; }
    virtual int32_t max_fork_branches() const noexcept { return 0; }
    virtual void begin_fork_session(int32_t prefix_len, int32_t K, int32_t max_delta) {
        (void)prefix_len; (void)K; (void)max_delta;
        throw std::runtime_error("Shared-prefix fork decoding is not supported by this engine");
    }
    virtual void step_fork_decode_batch(
        const int32_t* branch_toks,
        int32_t step,
        int32_t K,
        int32_t* out_next_toks)
    {
        (void)branch_toks; (void)step; (void)K; (void)out_next_toks;
        throw std::runtime_error("Shared-prefix fork decoding is not supported by this engine");
    }
    virtual bool commit_fork_branch(int32_t winner_branch, int32_t committed_len) {
        (void)winner_branch; (void)committed_len;
        return false;
    }

    // Convenience aliases for slot 0
    void save_base_state(int32_t base_pos) { save_state_slot(0, base_pos); }
    int32_t restore_base_state() { return restore_state_slot(0); }
    void clear_base_state() noexcept { clear_state_slots(); }
    int32_t base_state_pos() const noexcept { return state_slot_pos(0); }

    // ------------------------------------------------------------------------
    // Prefill & Decode Execution
    // ------------------------------------------------------------------------
    virtual void step_prefill_batch4(const int32_t* token_ids, int32_t pos) = 0;
    virtual void step_prefill_batch8(const int32_t* token_ids, int32_t pos) {
        step_prefill_batch4(token_ids, pos);
        step_prefill_batch4(token_ids + 4, pos + 4);
    }
    virtual void step_prefill_batch16(const int32_t* token_ids, int32_t pos) = 0;
    virtual void step_prefill_batch32(const int32_t* token_ids, int32_t pos) = 0;
    virtual void step_prefill_batch128(const int32_t* token_ids, int32_t pos) {
        for (int32_t off = 0; off < 128; off += 32) step_prefill_batch32(token_ids + off, pos + off);
    }
    virtual void step_prefill_batch512(const int32_t* token_ids, int32_t pos) {
        for (int32_t off = 0; off < 512; off += 128) step_prefill_batch128(token_ids + off, pos + off);
    }

    virtual void step_forward(int32_t token_id, int32_t pos, bool compute_logits = true) = 0;
    virtual int32_t step_decode_greedy(int32_t token_id, int32_t pos) = 0;

    virtual void step_verify_batch(
        const int32_t* token_ids,
        int32_t pos,
        int32_t B,
        int32_t* out_argmax = nullptr) = 0;

    // ------------------------------------------------------------------------
    // Speculative Decoding & Optional Native MTP
    // ------------------------------------------------------------------------
    virtual void update_h_from_target() {}
    virtual int32_t step_mtp(int32_t token_id, int32_t pos, bool sample_draft = true) {
        (void)token_id;
        (void)pos;
        (void)sample_draft;
        return -1;
    }

    virtual std::vector<int32_t> step_speculative_mtp(
        int32_t& io_cur_tok,
        int32_t& io_pos,
        int32_t draft_len = 3) = 0;

    virtual std::vector<int32_t> step_speculative_mtp_dynamic(
        int32_t& io_cur_tok,
        int32_t& io_pos,
        const DynamicMtpConfig& cfg = DynamicMtpConfig{},
        int32_t* out_draft_len = nullptr) {
        if (out_draft_len) *out_draft_len = cfg.min_draft;
        return step_speculative_mtp(io_cur_tok, io_pos, cfg.min_draft);
    }

    virtual std::vector<int32_t> step_speculative_external(
        int32_t& io_cur_tok,
        int32_t& io_pos,
        const int32_t* draft_toks,
        int32_t draft_len,
        bool sync_mtp_state = true) = 0;

    virtual std::vector<int32_t> step_speculative_hybrid(
        int32_t& io_cur_tok,
        int32_t& io_pos,
        const std::vector<int32_t>& history,
        int32_t mtp_draft_len = 2,
        const SuffixDraftConfig& suffix_cfg = SuffixDraftConfig{},
        bool* out_used_suffix = nullptr) = 0;

    // ------------------------------------------------------------------------
    // Runtime Controls & Diagnostics
    // ------------------------------------------------------------------------
    virtual void set_use_hip_graph(bool enable) noexcept = 0;
    virtual bool use_hip_graph() const noexcept = 0;

    virtual void set_sampling_config(const SamplingConfig& cfg) noexcept { (void)cfg; }
    virtual SamplingConfig sampling_config() const noexcept { return SamplingConfig{}; }

    // Penalties, vocabulary bitmasking (constrained decoding), logprobs, and draft proposal
    virtual void set_penalty_counts(const int32_t* h_counts, size_t n_vocab) { (void)h_counts; (void)n_vocab; }
    virtual void update_penalty_token(int32_t tok_id, int32_t delta) { (void)tok_id; (void)delta; }
    virtual void clear_penalty_counts() {}

    virtual void set_logit_bitmask(const uint32_t* h_bitmask, int32_t rows, int32_t words_per_row) {
        (void)h_bitmask; (void)rows; (void)words_per_row;
    }
    virtual void clear_logit_bitmask() {}

    virtual void set_collect_logprobs(bool enable) noexcept { (void)enable; }
    virtual const std::vector<float>& last_step_logprobs() const {
        static const std::vector<float> kEmpty;
        return kEmpty;
    }

    virtual void propose_draft(
        int32_t cur_tok,
        int32_t pos,
        int32_t draft_len,
        const std::vector<int32_t>& history,
        std::vector<int32_t>& out_draft)
    {
        (void)cur_tok; (void)pos;
        out_draft.clear();
        if (draft_len <= 0) return;
        int32_t buf[16];
        SuffixDraftConfig scfg{};
        scfg.max_draft = std::min<int32_t>(draft_len, 15);
        const int32_t n = find_suffix_draft(history, buf, scfg);
        if (n >= scfg.min_draft) out_draft.assign(buf, buf + n);
    }

    virtual void copy_logits_to_host(std::vector<float>& out) const = 0;
    virtual const float* logits_device_ptr() const noexcept = 0;
    virtual hipStream_t stream() const noexcept = 0;

    // ------------------------------------------------------------------------
    // Optional Target Hidden State Extraction Hook (for DSpark / DFlash2 / EAGLE-3)
    // ------------------------------------------------------------------------
    virtual void configure_aux_hidden_layers(const std::vector<int32_t>& layer_ids) { (void)layer_ids; }
    virtual const float* aux_hidden_device_ptr() const noexcept { return nullptr; }
    virtual int32_t num_aux_hidden_layers() const noexcept { return 0; }
    virtual int32_t aux_hidden_dim() const noexcept { return 0; }

    virtual int32_t max_seq_len() const noexcept = 0;
    virtual int32_t max_verify_batch() const noexcept { return 8; }
    virtual bool is_initialized() const noexcept = 0;
};

} // namespace runtime
} // namespace arkuna
