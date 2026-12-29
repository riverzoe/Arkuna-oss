#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include "arkuna/core/hardware.hpp"
#include "arkuna/runtime/engine_interface.hpp"
#include "arkuna/runtime/json_grammar.hpp"
#include "arkuna/models/registry.hpp"

namespace {

const std::vector<int32_t> kDefaultBenchPrompt = {
    814, 20139, 3069, 380, 12370, 8404, 12, 83167, 318, 24797,
    36, 8, 3983, 10752, 4918, 3817, 9191, 4478, 383, 3074,
    21966, 11436, 303, 220, 18, 61446, 16916, 3387, 13
};

void run_bench(arkuna::runtime::IInferenceEngine& engine, int n_steps, FILE* out_fp) {
    if (!out_fp) out_fp = stdout;
    if (n_steps < 16) n_steps = 16;
    if (n_steps > 512) n_steps = 512;

    const auto& prompt_ids = kDefaultBenchPrompt;
    std::fprintf(out_fp, "BENCH_PROGRESS stage=mtp_draft pct=10\n");
    std::fflush(out_fp);

    const bool has_mtp = engine.supports_mtp();
    engine.reset_state();
    int32_t pos = 0;
    int32_t next_tok = 0;
    auto t_pf0 = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < prompt_ids.size(); ++i) {
        if (has_mtp) engine.step_mtp(prompt_ids[i], pos, false);
        if (i + 1 < prompt_ids.size()) {
            engine.step_forward(prompt_ids[i], pos, false);
        } else {
            next_tok = engine.step_decode_greedy(prompt_ids[i], pos);
        }
        if (has_mtp) engine.update_h_from_target();
        pos++;
    }
    auto t_pf1 = std::chrono::high_resolution_clock::now();
    const double prefill_sync_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();

    int hits_d1 = 0;
    int hits_d2_given_d1 = 0;
    int trials_d2 = 0;
    double mtp_draft_ms_total = 0.0;
    std::vector<int32_t> target_toks;
    target_toks.reserve(n_steps + 1);
    target_toks.push_back(next_tok);

    int32_t cur_tok = next_tok;
    int32_t prev_draft2 = -1;
    bool prev_d1_hit = false;

    for (int s = 0; s < n_steps; ++s) {
        int32_t draft_1 = -1;
        int32_t draft_2 = -1;
        if (has_mtp) {
            auto t0 = std::chrono::high_resolution_clock::now();
            draft_1 = engine.step_mtp(cur_tok, pos, true);
            auto t1 = std::chrono::high_resolution_clock::now();
            mtp_draft_ms_total += std::chrono::duration<double, std::milli>(t1 - t0).count();
            draft_2 = engine.step_mtp(draft_1, pos + 1, true);
        }
        int32_t true_next = engine.step_decode_greedy(cur_tok, pos);
        if (has_mtp) engine.update_h_from_target();

        if (has_mtp) {
            if (prev_d1_hit) {
                trials_d2++;
                if (prev_draft2 == true_next) hits_d2_given_d1++;
            }
            const bool d1_hit = (draft_1 == true_next);
            if (d1_hit) hits_d1++;
            prev_d1_hit = d1_hit;
            prev_draft2 = draft_2;
        }

        cur_tok = true_next;
        target_toks.push_back(true_next);
        pos++;
    }

    const double d1_rate = has_mtp ? (100.0 * hits_d1 / n_steps) : 0.0;
    const double d2_cond_rate = (has_mtp && trials_d2 > 0) ? (100.0 * hits_d2_given_d1 / trials_d2) : 0.0;
    const double avg_mtp_ms = has_mtp ? (mtp_draft_ms_total / n_steps) : 0.0;

    auto prefill_prompt = [&](bool sync_mtp, double* out_ms) -> int32_t {
        engine.reset_state();
        int32_t p = 0;
        int32_t first_out = 0;
        auto t0 = std::chrono::high_resolution_clock::now();
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            if (sync_mtp && has_mtp) engine.step_mtp(prompt_ids[i], p, false);
            if (i + 1 < prompt_ids.size()) {
                engine.step_forward(prompt_ids[i], p, false);
            } else {
                first_out = engine.step_decode_greedy(prompt_ids[i], p);
            }
            if (sync_mtp && has_mtp) engine.update_h_from_target();
            p++;
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return first_out;
    };

    std::fprintf(out_fp, "BENCH_PROGRESS stage=b1_greedy pct=35\n");
    std::fflush(out_fp);

    double b1_prefill_ms = 0.0;
    int32_t c_tok = prefill_prompt(false, &b1_prefill_ms);
    int32_t p = static_cast<int32_t>(prompt_ids.size());
    auto tb0 = std::chrono::high_resolution_clock::now();
    for (int s = 0; s < n_steps; ++s) {
        c_tok = engine.step_decode_greedy(c_tok, p++);
    }
    auto tb1 = std::chrono::high_resolution_clock::now();
    const double b1_ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count();
    const double b1_tok_s = (b1_ms > 0.0) ? ((1000.0 * n_steps) / b1_ms) : 0.0;
    const double b1_prefill_tok_s = (b1_prefill_ms > 0.0) ? ((1000.0 * prompt_ids.size()) / b1_prefill_ms) : 0.0;

    struct SpecRes {
        int draft_len;
        int batch_size;
        int tokens;
        int steps;
        double avg_accept;
        double ms;
        double tok_s;
        double speedup;
        bool exact_parity;
    };
    std::vector<SpecRes> spec_results;

    if (has_mtp || engine.has_drafter()) {
        for (int32_t draft_len = 1; draft_len <= 3; ++draft_len) {
            std::fprintf(out_fp, "BENCH_PROGRESS stage=spec_d%d pct=%d\n", draft_len, 40 + draft_len * 18);
            std::fflush(out_fp);

            int32_t sc_tok = prefill_prompt(true, nullptr);
            int32_t sp = static_cast<int32_t>(prompt_ids.size());
            std::vector<int32_t> spec_toks;
            spec_toks.reserve(target_toks.size() + 4);
            spec_toks.push_back(sc_tok);

            int spec_calls = 0;
            int gen_tokens = 0;
            auto ts0 = std::chrono::high_resolution_clock::now();
            while (spec_toks.size() < target_toks.size()) {
                auto accepted = engine.step_speculative_mtp(sc_tok, sp, draft_len);
                spec_toks.insert(spec_toks.end(), accepted.begin(), accepted.end());
                gen_tokens += static_cast<int>(accepted.size());
                spec_calls++;
            }
            auto ts1 = std::chrono::high_resolution_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
            const double tok_s = (ms > 0.0) ? ((1000.0 * gen_tokens) / ms) : 0.0;
            const double avg_accept = (spec_calls > 0) ? (static_cast<double>(gen_tokens) / spec_calls) : 0.0;

            bool exact = true;
            for (size_t i = 0; i < target_toks.size(); ++i) {
                if (spec_toks[i] != target_toks[i]) {
                    exact = false;
                    break;
                }
            }
            spec_results.push_back(SpecRes{
                draft_len, draft_len + 1, gen_tokens, spec_calls,
                avg_accept, ms, tok_s, (b1_tok_s > 0.0) ? (tok_s / b1_tok_s) : 0.0, exact
            });
        }
    }

    std::fprintf(
        out_fp,
        "BENCH_DONE {\"steps\":%d,\"prompt_tokens\":%zu,\"prefill_ms\":%.2f,\"prefill_tok_s\":%.2f,"
        "\"prefill_sync_ms\":%.2f,\"avg_mtp_ms\":%.3f,\"d1_accept_pct\":%.2f,\"d2_cond_accept_pct\":%.2f,"
        "\"b1\":{\"tokens\":%d,\"ms\":%.2f,\"tok_s\":%.2f},\"spec\":[",
        n_steps, prompt_ids.size(), b1_prefill_ms, b1_prefill_tok_s,
        prefill_sync_ms, avg_mtp_ms, d1_rate, d2_cond_rate,
        n_steps, b1_ms, b1_tok_s);
    for (size_t i = 0; i < spec_results.size(); ++i) {
        const auto& r = spec_results[i];
        std::fprintf(
            out_fp,
            "%s{\"draft_len\":%d,\"batch_size\":%d,\"tokens\":%d,\"steps\":%d,"
            "\"avg_accept\":%.2f,\"ms\":%.2f,\"tok_s\":%.2f,\"speedup\":%.2f,\"parity\":%s}",
            (i > 0 ? "," : ""), r.draft_len, r.batch_size, r.tokens, r.steps,
            r.avg_accept, r.ms, r.tok_s, r.speedup, r.exact_parity ? "true" : "false");
    }
    std::fprintf(out_fp, "]}\n");
    std::fflush(out_fp);
}

bool is_client_disconnected(FILE* out_fp) {
    if (!out_fp) return true;
    if (std::ferror(out_fp)) return true;
    const int fd = ::fileno(out_fp);
    if (fd < 0 || fd == STDOUT_FILENO) return false;
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLERR | POLLHUP
#ifdef POLLRDHUP
        | POLLRDHUP
#endif
        ;
    const int rc = ::poll(&pfd, 1, 0);
    if (rc > 0) {
        short mask = POLLERR | POLLHUP
#ifdef POLLRDHUP
            | POLLRDHUP
#endif
            ;
        if (pfd.revents & mask) return true;
    }
    return false;
}

using PumpFn = std::function<bool(int64_t)>;

int32_t normalize_prefill_chunk_size(int32_t raw) {
    if (raw <= 0) return 0;
    if (raw >= 512) return (raw / 512) * 512;
    if (raw >= 128) return (raw / 128) * 128;
    if (raw >= 32) return (raw / 32) * 32;
    return 32;
}

bool is_immediate_control_command(const std::string& line) {
    std::istringstream iss(line);
    std::string cmd;
    if (!(iss >> cmd)) return true;
    return cmd == "PING" || cmd == "INFO" || cmd == "QUIT" || cmd == "EXIT" ||
           cmd == "SHUTDOWN" || cmd == "SET_SAVE_SLOT" ||
           cmd == "CLEAR_GRAFT_RULES" || cmd == "ADD_GRAFT_RULE" ||
           cmd == "CLEAR_STOPS" || cmd == "ADD_STOP_SEQ" ||
           cmd == "SET_LOGPROBS" || cmd == "CLEAR_GRAMMAR" ||
           cmd == "SET_GRAMMAR_TRIGGER" || cmd == "SET_GRAMMAR" ||
           cmd == "SET_SAMPLING" || cmd == "SET_REASONING_BUDGET";
}

int32_t prefill_tokens_fast(
    arkuna::runtime::IInferenceEngine& engine,
    const std::vector<int32_t>& tokens,
    int32_t start_pos,
    bool sync_mtp,
    bool decode_last,
    bool emit_progress,
    std::chrono::high_resolution_clock::time_point t_pf0,
    FILE* out_fp = stdout,
    bool* out_aborted = nullptr,
    int32_t prefill_chunk_size = 0,
    hipEvent_t chunk_ev = nullptr,
    const PumpFn& pump_fn = nullptr)
{
    if (out_aborted) *out_aborted = false;
    const int32_t n_tokens = static_cast<int32_t>(tokens.size());
    int32_t pos = start_pos;
    int32_t cur_tok = 0;

    auto check_alive = [&](int64_t wait_us) -> bool {
        if (pump_fn) return pump_fn(wait_us);
        return !is_client_disconnected(out_fp);
    };

    auto wait_chunk_gpu = [&]() -> bool {
        if (chunk_ev != nullptr) {
            (void)hipEventRecord(chunk_ev, engine.stream());
            while (hipEventQuery(chunk_ev) == hipErrorNotReady) {
                if (!check_alive(250)) {
                    (void)hipStreamSynchronize(engine.stream());
                    return false;
                }
            }
        }
        return check_alive(0);
    };

    // Keep tail tokens on B=1 only when Native MTP requires B=1 tail sync.
    const bool need_native_mtp = sync_mtp && engine.supports_mtp() && !engine.has_drafter();
    const int32_t tail_keep = decode_last ? (need_native_mtp ? 32 : 1) : (need_native_mtp ? 16 : 0);
    const int32_t batch_limit = std::max<int32_t>(0, n_tokens - tail_keep);
    int32_t i = 0;
    int32_t last_pp_i = -1;

    while (i < batch_limit) {
        if (!check_alive(0)) {
            if (out_aborted) *out_aborted = true;
            return cur_tok;
        }
        int32_t chunk_end = batch_limit;
        if (prefill_chunk_size > 0) {
            int32_t span = std::min<int32_t>(prefill_chunk_size, batch_limit - i);
            if (prefill_chunk_size >= 512 && span >= 512) {
                span = (span / 512) * 512;
            }
            chunk_end = i + span;
        }

        const int32_t chunk_start = i;
        while (i + 512 <= chunk_end) {
            if (i > chunk_start && !check_alive(0)) {
                if (out_aborted) *out_aborted = true;
                return cur_tok;
            }
            engine.step_prefill_batch512(&tokens[i], pos);
            i += 512;
            pos += 512;
        }
        while (i + 128 <= chunk_end) {
            if (i > chunk_start && !check_alive(0)) {
                if (out_aborted) *out_aborted = true;
                return cur_tok;
            }
            engine.step_prefill_batch128(&tokens[i], pos);
            i += 128;
            pos += 128;
        }
        while (i + 32 <= chunk_end) {
            if (i > chunk_start && !check_alive(0)) {
                if (out_aborted) *out_aborted = true;
                return cur_tok;
            }
            engine.step_prefill_batch32(&tokens[i], pos);
            i += 32;
            pos += 32;
        }
        while (i + 16 <= chunk_end) {
            if (i > chunk_start && !check_alive(0)) {
                if (out_aborted) *out_aborted = true;
                return cur_tok;
            }
            engine.step_prefill_batch16(&tokens[i], pos);
            i += 16;
            pos += 16;
        }
        while (i + 8 <= chunk_end) {
            if (i > chunk_start && !check_alive(0)) {
                if (out_aborted) *out_aborted = true;
                return cur_tok;
            }
            engine.step_prefill_batch8(&tokens[i], pos);
            i += 8;
            pos += 8;
        }
        while (i + 4 <= chunk_end) {
            if (i > chunk_start && !check_alive(0)) {
                if (out_aborted) *out_aborted = true;
                return cur_tok;
            }
            engine.step_prefill_batch4(&tokens[i], pos);
            i += 4;
            pos += 4;
        }

        if (i == chunk_start) {
            // Remaining < 4 tokens inside batch_limit: handled by tail loop below
            break;
        }

        if (!wait_chunk_gpu()) {
            if (out_aborted) *out_aborted = true;
            return cur_tok;
        }

        if (emit_progress && i != last_pp_i) {
            auto t_now = std::chrono::high_resolution_clock::now();
            double el_ms = std::chrono::duration<double, std::milli>(t_now - t_pf0).count();
            std::fprintf(out_fp, "PP %d %d %.2f\n", i, n_tokens, el_ms);
            std::fflush(out_fp);
            last_pp_i = i;
        }
    }

    const int32_t tail_start = i;
    for (; i < n_tokens; ++i) {
        if (((i & 7) == 0) && !check_alive(0)) {
            if (out_aborted) *out_aborted = true;
            return cur_tok;
        }
        if (need_native_mtp) {
            engine.step_mtp(tokens[i], pos, false);
        }
        if (decode_last && (i + 1 == n_tokens)) {
            cur_tok = engine.step_decode_greedy(tokens[i], pos);
        } else {
            engine.step_forward(tokens[i], pos, false);
        }
        if (need_native_mtp) {
            engine.update_h_from_target();
        }
        pos++;
        if (emit_progress && (((i + 1) & 7) == 0 || (i + 1) == n_tokens)) {
            auto t_now = std::chrono::high_resolution_clock::now();
            double el_ms = std::chrono::duration<double, std::milli>(t_now - t_pf0).count();
            std::fprintf(out_fp, "PP %d %d %.2f\n", i + 1, n_tokens, el_ms);
            std::fflush(out_fp);
        }
    }
    if (!decode_last && chunk_ev != nullptr && n_tokens > tail_start) {
        if (!wait_chunk_gpu()) {
            if (out_aborted) *out_aborted = true;
        }
    }
    return cur_tok;
}

struct GraftRule {
    std::vector<int32_t> trigger;
    std::vector<int32_t> draft;
};

struct SharedServeState {
    std::vector<int32_t> slot_history[arkuna::runtime::IInferenceEngine::MAX_STATE_SLOTS];
    std::string slot_tags[arkuna::runtime::IInferenceEngine::MAX_STATE_SLOTS];
    int32_t slot_tag_pos[arkuna::runtime::IInferenceEngine::MAX_STATE_SLOTS]{};
    std::unique_ptr<arkuna::runtime::VocabByteTable> vocab_table;
    std::string model_arch;
    std::string tokenizer_path;
    int32_t prefill_chunk_size = 512;
    hipEvent_t prefill_chunk_ev = nullptr;
    arkuna::hardware::GpuSysfsTelemetry primary_gpu_sysfs;

    struct ActiveForkState {
        bool active = false;
        int32_t prefix_len = 0;       // main KV position before last_prompt_tok
        int32_t last_prompt_tok = 0;  // token fed at fork step 0
        int32_t K = 0;
        int32_t steps_done = 0;
        std::vector<int32_t> prefix_history; // tokens[0 .. prefix_len - 1]
        std::vector<std::vector<int32_t>> branch_toks;
        std::vector<bool> branch_fed_last;   // true if branch's last emitted token already had its KV stored in fork arena
    } fork_state;

    void clear_fork_state() {
        fork_state = ActiveForkState{};
    }

    void clear_slot_tag(int32_t slot) {
        if (slot < 0 || slot >= arkuna::runtime::IInferenceEngine::MAX_STATE_SLOTS) return;
        slot_tags[slot].clear();
        slot_tag_pos[slot] = 0;
    }

    void sync_with_engine(const arkuna::runtime::IInferenceEngine& engine) {
        for (int32_t s = 0; s < arkuna::runtime::IInferenceEngine::MAX_STATE_SLOTS; ++s) {
            const int32_t p = engine.state_slot_pos(s);
            if (p <= 0 && !slot_history[s].empty()) {
                slot_history[s].clear();
            }
            if (p <= 0 || p != slot_tag_pos[s]) {
                slot_tags[s].clear();
                slot_tag_pos[s] = 0;
            }
        }
    }

    bool ensure_vocab_table(const arkuna::runtime::IInferenceEngine& engine, std::string* out_err) {
        if (vocab_table) return true;
        std::vector<std::string> candidates;
        if (!tokenizer_path.empty()) candidates.push_back(tokenizer_path);
        if (const char* env_tok = std::getenv("ARKUNA_TOKENIZER_DIR"); env_tok && env_tok[0] != '\0') {
            candidates.emplace_back(env_tok);
        }
        const std::string arch = model_arch;
        const char* env_models = std::getenv("ARKUNA_MODEL_DIR");
        const std::string model_dir = (env_models && env_models[0] != '\0') ? std::string(env_models) : std::string();
        auto add_model_sub = [&](const char* sub) {
            if (!model_dir.empty()) candidates.emplace_back(model_dir + "/" + sub);
            candidates.emplace_back(std::string("models/") + sub);
            candidates.emplace_back(std::string("../models/") + sub);
        };
        if (arch == "muse_glimmer" || arch.find("muse") != std::string::npos) {
            if (const char* e = std::getenv("ARKUNA_MUSE_TOKENIZER_DIR"); e && e[0] != '\0') candidates.emplace_back(e);
            add_model_sub("Muse-Glimmer-1.5-30B");
            candidates.emplace_back("models/muse-glimmer-tokenizer");
        } else {
            add_model_sub("Muse-Glimmer-1.5-30B");
            candidates.emplace_back("models/tokenizer");
        }
        std::vector<int32_t> eos_ids;
        const size_t vs = engine.vocab_size();
        for (size_t id = 0; id < vs; ++id) {
            if (engine.is_eos_token(static_cast<int32_t>(id))) {
                eos_ids.push_back(static_cast<int32_t>(id));
            }
        }
        std::string last_err = "no tokenizer.json candidate found";
        for (const auto& cand : candidates) {
            if (cand.empty()) continue;
            auto tbl = std::make_unique<arkuna::runtime::VocabByteTable>();
            std::string err;
            if (tbl->load_from_file(cand, eos_ids, vs, &err)) {
                vocab_table = std::move(tbl);
                return true;
            }
            last_err = err;
        }
        if (out_err) *out_err = last_err;
        return false;
    }
};

struct ClientConnState {
    uint64_t id = 0;
    int fd = -1;
    FILE* out_fp = nullptr;
    std::string rx_buf;
    bool closed = false;
    bool peer_disconnected = false;
    int32_t queued_cmds = 0;

    bool use_hybrid_suffix = true;
    int32_t save_slot = 1; // 1..MAX_STATE_SLOTS-1, or -1 for stateless auxiliary mode
    arkuna::runtime::SamplingConfig sampling_cfg{};
    int32_t reasoning_budget = 0;
    int32_t think_close_tok = -1;
    std::vector<int32_t> budget_inject_toks;
    std::vector<int32_t> think_open_seq;
    std::vector<GraftRule> graft_rules;
    std::vector<std::vector<int32_t>> stop_sequences;
    bool emit_logprobs = false;
    std::shared_ptr<const arkuna::runtime::CompiledJsonGrammar> grammar;
    std::vector<int32_t> grammar_trigger;
};

constexpr size_t kMaxClientRxLineBytes = 16ULL * 1024ULL * 1024ULL;

struct GraftMatch {
    const int32_t* data = nullptr;
    int32_t len = 0;
    size_t matched_prefix = 0;
};

// Matches both exact `trigger` suffixes (k=0) and partial overlaps `trigger + draft[0..k-1]`
// when a preceding DFlash-2 / MTP speculative step already emitted the first `k` tokens of `draft`.
static GraftMatch match_graft_rule(
    const std::vector<int32_t>& history,
    const std::vector<GraftRule>& rules)
{
    GraftMatch best{};
    const size_t h_len = history.size();
    for (const auto& r : rules) {
        const size_t t_len = r.trigger.size();
        const size_t d_len = r.draft.size();
        if (t_len == 0 || d_len < 3) continue;
        const size_t max_k = d_len - 3;
        for (size_t k = 0; k <= max_k; ++k) {
            const size_t pat_len = t_len + k;
            if (h_len < pat_len) break;
            const int32_t rem = static_cast<int32_t>(d_len - k);
            if (rem < best.len || (rem == best.len && pat_len <= best.matched_prefix)) continue;
            const int32_t last_pat = (k == 0) ? r.trigger[t_len - 1] : r.draft[k - 1];
            if (history[h_len - 1] != last_pat) continue;
            const size_t base = h_len - pat_len;
            bool ok = true;
            for (size_t i = 0; i < t_len; ++i) {
                if (history[base + i] != r.trigger[i]) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;
            for (size_t j = 0; j < k; ++j) {
                if (history[base + t_len + j] != r.draft[j]) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                best.data = r.draft.data() + k;
                best.len = rem;
                best.matched_prefix = pat_len;
            }
        }
    }
    return best;
}

struct PendingEmit {
    int32_t tok = 0;
    int32_t step_acc = 1;
    float logprob = 0.0f;
};

static size_t match_complete_stop_seq(
    const std::vector<int32_t>& generated,
    const std::vector<std::vector<int32_t>>& stops)
{
    const size_t g_len = generated.size();
    for (const auto& s : stops) {
        const size_t s_len = s.size();
        if (s_len == 0 || g_len < s_len) continue;
        if (std::equal(s.begin(), s.end(), generated.end() - static_cast<ptrdiff_t>(s_len))) {
            return s_len;
        }
    }
    return 0;
}

static size_t max_stop_prefix_hold(
    const std::vector<int32_t>& generated,
    const std::vector<std::vector<int32_t>>& stops)
{
    size_t hold = 0;
    const size_t g_len = generated.size();
    for (const auto& s : stops) {
        const size_t s_len = s.size();
        if (s_len <= 1) continue;
        const size_t max_k = std::min<size_t>(s_len - 1, g_len);
        for (size_t k = max_k; k > hold; --k) {
            if (std::equal(s.begin(), s.begin() + static_cast<ptrdiff_t>(k),
                           generated.end() - static_cast<ptrdiff_t>(k))) {
                hold = k;
                break;
            }
        }
    }
    return hold;
}

static bool is_thinking_stalled(const std::vector<int32_t>& span) {
    const size_t n = span.size();
    if (n < 32) return false;
    const int32_t* ptr = span.data();
    // 1. Exact periodic tandem repeat at tail: period P in [1..128], covering >= max(3*P, 32) tokens
    for (size_t p = 1; p <= 128; ++p) {
        const size_t req = std::max<size_t>(3 * p, 32);
        if (n < req) {
            if (3 * p > n) break;
            continue;
        }
        if (ptr[n - 1] != ptr[n - 1 - p] || ptr[n - 1] != ptr[n - 1 - 2 * p]) continue;
        if (std::memcmp(ptr + n - req, ptr + n - req + p, (req - p) * sizeof(int32_t)) == 0) {
            return true;
        }
    }
    // 2. Non-adjacent 20-gram loop (>= 4 non-overlapping occurrences within last 400 thinking tokens)
    constexpr size_t kGram = 20;
    constexpr size_t kWindow = 400;
    constexpr size_t kMinHits = 4;
    if (n >= kGram * kMinHits) {
        const size_t start = (n > kWindow) ? (n - kWindow) : 0;
        const int32_t* needle = ptr + n - kGram;
        const int32_t last_tok = needle[kGram - 1];
        size_t hits = 0;
        for (size_t i = start; i + kGram <= n; ) {
            if (ptr[i + kGram - 1] == last_tok &&
                std::memcmp(ptr + i, needle, kGram * sizeof(int32_t)) == 0) {
                if (++hits >= kMinHits) return true;
                i += kGram;
            } else {
                ++i;
            }
        }
    }
    return false;
}

void run_gen_request(
    arkuna::runtime::IInferenceEngine& engine,
    SharedServeState& shared,
    ClientConnState& client,
    int32_t draft_len,
    int32_t max_new,
    const std::vector<int32_t>& tokens,
    const std::vector<int32_t>& prefix_history,
    int32_t start_pos,
    int32_t max_seq_len,
    FILE* out_fp = stdout,
    const PumpFn& pump_fn = nullptr)
{
    engine.set_sampling_config(client.sampling_cfg);
    engine.set_collect_logprobs(client.emit_logprobs);
    struct EngineRequestGuard {
        arkuna::runtime::IInferenceEngine& eng;
        ~EngineRequestGuard() {
            eng.clear_penalty_counts();
            eng.clear_logit_bitmask();
            eng.set_collect_logprobs(false);
        }
    } req_guard{engine};

    shared.sync_with_engine(engine);
    const int32_t n_tokens = static_cast<int32_t>(tokens.size());
    const int32_t total_prompt = start_pos + n_tokens;
    if (total_prompt >= max_seq_len - 8) {
        std::fprintf(out_fp, "ERR prompt_too_long\n");
        std::fflush(out_fp);
        return;
    }
    max_new = std::min(max_new, max_seq_len - total_prompt - 8);
    if (max_new < 1) max_new = 1;

    const bool use_penalties = client.sampling_cfg.has_penalties();
    if (use_penalties) {
        std::vector<int32_t> counts(engine.vocab_size(), 0);
        for (int32_t t : prefix_history) {
            if (t >= 0 && static_cast<size_t>(t) < counts.size()) counts[t]++;
        }
        for (int32_t t : tokens) {
            if (t >= 0 && static_cast<size_t>(t) < counts.size()) counts[t]++;
        }
        engine.set_penalty_counts(counts.data(), counts.size());
    }

    const bool stateless_save = (client.save_slot < 0);
    const int32_t dst_slot = stateless_save
        ? -1
        : std::clamp<int32_t>(client.save_slot, 1, arkuna::runtime::IInferenceEngine::MAX_STATE_SLOTS - 1);
    const bool sync_mtp = (draft_len > 0);
    const bool need_native_mtp = sync_mtp && engine.supports_mtp() && !engine.has_drafter();
    const bool has_grammar = (client.grammar != nullptr && shared.vocab_table != nullptr);
    bool grammar_active = has_grammar && client.grammar_trigger.empty();
    arkuna::runtime::JsonGrammarState g_state = has_grammar
        ? arkuna::runtime::JsonGrammarState(client.grammar)
        : arkuna::runtime::JsonGrammarState{};
    const int32_t mask_words = has_grammar ? shared.vocab_table->words_per_row() : 0;
    std::vector<uint32_t> mask_buf;
    auto apply_single_grammar_mask = [&]() {
        if (!has_grammar) return;
        if (!grammar_active) {
            engine.clear_logit_bitmask();
            return;
        }
        mask_buf.resize(static_cast<size_t>(mask_words));
        g_state.compute_bitmask(*shared.vocab_table, mask_buf.data());
        engine.set_logit_bitmask(mask_buf.data(), 1, mask_words);
    };

    auto t_pf0 = std::chrono::high_resolution_clock::now();
    // Always checkpoint prompt end into dst_slot before decode (unless stateless aux mode)
    int32_t cur_tok = 0;
    bool aborted = false;
    if (n_tokens > 1) {
        std::vector<int32_t> head_toks(tokens.begin(), tokens.end() - 1);
        (void)prefill_tokens_fast(engine, head_toks, start_pos, sync_mtp, false, true, t_pf0, out_fp, &aborted,
                                  shared.prefill_chunk_size, shared.prefill_chunk_ev, pump_fn);
        if (aborted || (pump_fn ? !pump_fn(0) : is_client_disconnected(out_fp))) {
            return;
        }
        const int32_t last_pos = start_pos + n_tokens - 1;
        apply_single_grammar_mask();
        if (need_native_mtp) engine.step_mtp(tokens.back(), last_pos, false);
        cur_tok = engine.step_decode_greedy(tokens.back(), last_pos);
        if (need_native_mtp) engine.update_h_from_target();
    } else {
        apply_single_grammar_mask();
        cur_tok = prefill_tokens_fast(engine, tokens, start_pos, sync_mtp, true, true, t_pf0, out_fp, &aborted,
                                      shared.prefill_chunk_size, shared.prefill_chunk_ev, pump_fn);
        if (aborted || (pump_fn ? !pump_fn(0) : is_client_disconnected(out_fp))) {
            return;
        }
    }
    int32_t pos = total_prompt;
    auto t_pf1 = std::chrono::high_resolution_clock::now();
    const double prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();
    const double prefill_tok_s = (prefill_ms > 0.0) ? (1000.0 * n_tokens / prefill_ms) : 0.0;

    int32_t output_tokens = 0;
    int32_t decode_tokens = 0;
    int32_t spec_steps = 0;
    int32_t suffix_steps = 0;
    int32_t graft_steps = 0;
    std::string finish = "length";
    bool eos_clean = false;
    bool custom_stop_hit = false;
    int32_t eos_tok = -1;
    std::vector<int32_t> generated_toks;
    generated_toks.reserve(max_new + 2);
    // Full token history for Suffix / Prompt Lookup hybrid speculative decoding
    std::vector<int32_t> history;
    history.reserve(prefix_history.size() + tokens.size() + max_new + 2);
    history.insert(history.end(), prefix_history.begin(), prefix_history.end());
    history.insert(history.end(), tokens.begin(), tokens.end());
    std::deque<PendingEmit> pending_emit;

    auto emit_one = [&](const PendingEmit& pe) -> bool {
        if (client.emit_logprobs) {
            return (std::fprintf(out_fp, "T %d %d %.6f\n", pe.tok, pe.step_acc, pe.logprob) >= 0) &&
                   (std::fflush(out_fp) == 0);
        }
        return (std::fprintf(out_fp, "T %d %d\n", pe.tok, pe.step_acc) >= 0) &&
               (std::fflush(out_fp) == 0);
    };

    // Returns 0 = continue, 1 = stop_seq hit, -1 = client aborted
    auto on_token_committed = [&](int32_t tok) {
        if (!has_grammar) return;
        if (!grammar_active) {
            const size_t tlen = client.grammar_trigger.size();
            if (tlen > 0 && generated_toks.size() >= tlen &&
                std::equal(client.grammar_trigger.begin(), client.grammar_trigger.end(),
                           generated_toks.end() - static_cast<ptrdiff_t>(tlen))) {
                grammar_active = true;
                g_state = arkuna::runtime::JsonGrammarState(client.grammar);
            }
        } else {
            (void)g_state.advance_token(*shared.vocab_table, tok);
        }
    };

    auto push_generated = [&](int32_t tok, int32_t step_acc, float lp, bool& out_aborted) -> int {
        output_tokens++;
        generated_toks.push_back(tok);
        history.push_back(tok);
        pending_emit.push_back(PendingEmit{tok, step_acc, lp});
        if (use_penalties) engine.update_penalty_token(tok, 1);
        on_token_committed(tok);

        if (!client.stop_sequences.empty()) {
            const size_t hit_len = match_complete_stop_seq(generated_toks, client.stop_sequences);
            if (hit_len > 0) {
                for (size_t i = 0; i < hit_len; ++i) {
                    if (!generated_toks.empty()) generated_toks.pop_back();
                    if (!history.empty()) history.pop_back();
                    if (!pending_emit.empty()) pending_emit.pop_back();
                    if (output_tokens > 0) output_tokens--;
                }
                finish = "stop";
                custom_stop_hit = true;
                return 1;
            }
            const size_t hold = max_stop_prefix_hold(generated_toks, client.stop_sequences);
            while (pending_emit.size() > hold) {
                if (!emit_one(pending_emit.front())) {
                    out_aborted = true;
                    finish = "aborted";
                    return -1;
                }
                pending_emit.pop_front();
            }
            return 0;
        }
        if (!emit_one(pending_emit.front())) {
            out_aborted = true;
            finish = "aborted";
            return -1;
        }
        pending_emit.pop_front();
        return 0;
    };

    auto flush_pending = [&](bool& out_aborted) {
        while (!pending_emit.empty()) {
            if (!emit_one(pending_emit.front())) {
                out_aborted = true;
                finish = "aborted";
                return;
            }
            pending_emit.pop_front();
        }
    };

    const int32_t inject_k = static_cast<int32_t>(client.budget_inject_toks.size());
    const int32_t spec_slack = std::min<int32_t>(16, max_new / 8);
    const int32_t answer_reserve = std::min<int32_t>(256, max_new / 4);
    const int32_t budget_cap = max_new - answer_reserve - inject_k - spec_slack;
    const int32_t effective_think_budget =
        (client.reasoning_budget > 0 && budget_cap >= 8)
            ? std::min<int32_t>(client.reasoning_budget, budget_cap)
            : 0;
    const bool think_monitor_armed =
        (effective_think_budget > 0 && client.think_close_tok >= 0 && !client.budget_inject_toks.empty());
    bool prompt_preopened_think = false;
    if (think_monitor_armed && !client.think_open_seq.empty()) {
        const size_t olen = client.think_open_seq.size();
        for (size_t i = 0; i + olen <= tokens.size(); ++i) {
            if (std::equal(client.think_open_seq.begin(), client.think_open_seq.end(),
                           tokens.begin() + static_cast<ptrdiff_t>(i))) {
                prompt_preopened_think = true;
                i += olen - 1;
            } else if (prompt_preopened_think &&
                       (tokens[i] == client.think_close_tok || engine.is_eos_token(tokens[i]))) {
                prompt_preopened_think = false;
            }
        }
    }
    bool in_thinking = think_monitor_armed && (client.think_open_seq.empty() || prompt_preopened_think);
    bool think_spliced = false;
    bool think_stalled = false;
    std::string think_splice_reason = "none";
    int32_t thinking_tokens = 0;
    std::vector<int32_t> think_span_toks;
    if (think_monitor_armed) {
        think_span_toks.reserve(static_cast<size_t>(std::min<int32_t>(effective_think_budget + 32, 8192)));
    }

    auto observe_thinking_token = [&](int32_t tok) {
        if (!think_monitor_armed || think_spliced) return;
        if (!in_thinking) {
            const size_t olen = client.think_open_seq.size();
            if (olen > 0 && generated_toks.size() >= olen &&
                std::equal(client.think_open_seq.begin(), client.think_open_seq.end(),
                           generated_toks.end() - static_cast<ptrdiff_t>(olen))) {
                in_thinking = true;
                think_span_toks.clear();
            }
            return;
        }
        if (tok == client.think_close_tok) {
            in_thinking = false;
            think_span_toks.clear();
            return;
        }
        thinking_tokens++;
        think_span_toks.push_back(tok);
        if (!think_stalled && is_thinking_stalled(think_span_toks)) {
            think_stalled = true;
        }
    };

    if (engine.is_eos_token(cur_tok)) {
        finish = "stop";
        eos_clean = true;
        eos_tok = cur_tok;
    } else {
        const float lp0 = (client.emit_logprobs && !engine.last_step_logprobs().empty())
            ? engine.last_step_logprobs()[0] : 0.0f;
        const int pr = push_generated(cur_tok, 1, lp0, aborted);
        if (pr < 0) return;
        if (pr == 0) observe_thinking_token(cur_tok);
    }

    const arkuna::runtime::SuffixDraftConfig suffix_cfg{};

    auto maybe_inject_think_close = [&]() -> bool {
        if (!in_thinking || think_spliced || (!think_stalled && thinking_tokens < effective_think_budget)) {
            return false;
        }
        const int32_t k = static_cast<int32_t>(client.budget_inject_toks.size());
        if (pos + k + 4 >= max_seq_len || output_tokens + k >= max_new) {
            in_thinking = false;
            return false;
        }
        think_splice_reason = think_stalled ? "stall" : "budget";
        think_spliced = true;
        in_thinking = false;
        think_span_toks.clear();

        // Forward pending cur_tok at pos so KV/DeltaNet/MTP/DFlash-2 state includes it
        if (need_native_mtp) engine.step_mtp(cur_tok, pos, false);
        engine.step_forward(cur_tok, pos, false);
        if (need_native_mtp) engine.update_h_from_target();
        pos++;

        for (int32_t j = 0; j < k; ++j) {
            const int32_t itok = client.budget_inject_toks[j];
            decode_tokens++;
            const int pr = push_generated(itok, 1, 0.0f, aborted);
            if (pr != 0) {
                return true;
            }
            if (j + 1 < k) {
                if (need_native_mtp) engine.step_mtp(itok, pos, false);
                engine.step_forward(itok, pos, false);
                if (need_native_mtp) engine.update_h_from_target();
                pos++;
            } else {
                cur_tok = itok;
            }
        }
        return false;
    };

    auto t_dec0 = std::chrono::high_resolution_clock::now();
    int32_t last_spec_orig_pos = -1;
    if (finish != "stop" && !maybe_inject_think_close()) {
        while (output_tokens < max_new && pos + 4 < max_seq_len) {
            if (pump_fn ? !pump_fn(0) : is_client_disconnected(out_fp)) {
                aborted = true;
                finish = "aborted";
                break;
            }
            if (draft_len == 0) {
                last_spec_orig_pos = -1;
                apply_single_grammar_mask();
                cur_tok = engine.step_decode_greedy(cur_tok, pos++);
                spec_steps++;
                if (engine.is_eos_token(cur_tok)) {
                    finish = "stop";
                    eos_clean = true;
                    eos_tok = cur_tok;
                    break;
                }
                decode_tokens++;
                const float lpi = (client.emit_logprobs && !engine.last_step_logprobs().empty())
                    ? engine.last_step_logprobs()[0] : 0.0f;
                const int pr = push_generated(cur_tok, 1, lpi, aborted);
                if (pr != 0) break;
                observe_thinking_token(cur_tok);
                if (maybe_inject_think_close()) {
                    last_spec_orig_pos = -1;
                    break;
                }
            } else {
                const int32_t step_orig_pos = pos;
                bool used_suffix = false;
                std::vector<int32_t> accepted;
                // Cascade priority: Deterministic Schema Grafting (0ms, exact) -> Suffix Lookup (0ms, history) -> MTP/Drafter
                const int32_t max_verify_d = std::clamp<int32_t>(engine.max_verify_batch() - 1, 1, 15);
                int32_t suffix_buf[16];
                arkuna::runtime::SuffixDraftConfig scfg = suffix_cfg;
                scfg.max_draft = max_verify_d;
                const int32_t max_allowed_step = std::min<int32_t>(max_verify_d, std::max<int32_t>(0, max_seq_len - 2 - pos));
                if (scfg.max_draft > max_allowed_step) scfg.max_draft = max_allowed_step;

                if (!has_grammar) {
                    const GraftMatch graft = (!in_thinking && !client.graft_rules.empty())
                        ? match_graft_rule(history, client.graft_rules)
                        : GraftMatch{};
                    const int32_t g_len = (graft.data != nullptr)
                        ? std::min<int32_t>(graft.len, max_allowed_step)
                        : 0;
                    if (g_len >= 3) {
                        accepted = engine.step_speculative_external(
                            cur_tok, pos, graft.data, g_len, need_native_mtp);
                        graft_steps++;
                    } else {
                        const int32_t suf_len = client.use_hybrid_suffix
                            ? arkuna::runtime::find_suffix_draft(history, suffix_buf, scfg)
                            : 0;
                        if (suf_len >= scfg.min_draft) {
                            accepted = engine.step_speculative_external(
                                cur_tok, pos, suffix_buf, suf_len, need_native_mtp);
                            used_suffix = true;
                            suffix_steps++;
                        } else if (client.use_hybrid_suffix) {
                            accepted = engine.step_speculative_hybrid(
                                cur_tok, pos, history, draft_len, scfg, &used_suffix);
                            if (used_suffix) suffix_steps++;
                        } else {
                            accepted = engine.step_speculative_mtp(cur_tok, pos, draft_len);
                        }
                    }
                } else {
                    std::vector<int32_t> cand_draft;
                    const GraftMatch graft = (!in_thinking && !client.graft_rules.empty())
                        ? match_graft_rule(history, client.graft_rules)
                        : GraftMatch{};
                    const int32_t g_len = (graft.data != nullptr)
                        ? std::min<int32_t>(graft.len, max_allowed_step)
                        : 0;
                    if (g_len >= 3) {
                        cand_draft.assign(graft.data, graft.data + g_len);
                        graft_steps++;
                    } else {
                        const int32_t req_d = std::min<int32_t>(draft_len, max_allowed_step);
                        if (req_d > 0) {
                            engine.propose_draft(cur_tok, pos, req_d, history, cand_draft);
                            if (static_cast<int32_t>(cand_draft.size()) > max_allowed_step) {
                                cand_draft.resize(static_cast<size_t>(max_allowed_step));
                            }
                        }
                    }
                    const int32_t cand_len = static_cast<int32_t>(cand_draft.size());
                    int32_t b_trig = grammar_active ? 0 : -1;
                    if (b_trig < 0 && !client.grammar_trigger.empty()) {
                        const size_t tlen = client.grammar_trigger.size();
                        for (int32_t b = 1; b <= cand_len; ++b) {
                            if (generated_toks.size() + static_cast<size_t>(b) < tlen) continue;
                            bool match = true;
                            for (size_t j = 0; j < tlen; ++j) {
                                const size_t idx = generated_toks.size() + static_cast<size_t>(b) - tlen + j;
                                const int32_t tok_val = (idx < generated_toks.size())
                                    ? generated_toks[idx]
                                    : cand_draft[idx - generated_toks.size()];
                                if (tok_val != client.grammar_trigger[j]) { match = false; break; }
                            }
                            if (match) { b_trig = b; break; }
                        }
                    }
                    if (!grammar_active && b_trig < 0) {
                        engine.clear_logit_bitmask();
                        accepted = engine.step_speculative_external(
                            cur_tok, pos, cand_draft.data(), cand_len, sync_mtp && !engine.has_drafter());
                    } else {
                        mask_buf.resize(static_cast<size_t>(1 + cand_len) * static_cast<size_t>(mask_words));
                        const auto& all_valid = shared.vocab_table->all_valid_bitmask();
                        for (int32_t b = 0; b < b_trig; ++b) {
                            std::memcpy(&mask_buf[static_cast<size_t>(b) * mask_words],
                                        all_valid.data(), static_cast<size_t>(mask_words) * sizeof(uint32_t));
                        }
                        arkuna::runtime::JsonGrammarState sim_state = (b_trig == 0)
                            ? g_state
                            : arkuna::runtime::JsonGrammarState(client.grammar);
                        int32_t k_valid = b_trig;
                        sim_state.compute_bitmask(*shared.vocab_table,
                                                  &mask_buf[static_cast<size_t>(b_trig) * mask_words]);
                        for (int32_t b = b_trig; b < cand_len; ++b) {
                            const int32_t dtok = cand_draft[static_cast<size_t>(b)];
                            const uint32_t* row_b = &mask_buf[static_cast<size_t>(b) * mask_words];
                            if (dtok < 0 || (dtok >> 5) >= mask_words ||
                                ((row_b[dtok >> 5] >> (dtok & 31)) & 1u) == 0u) {
                                break;
                            }
                            if (engine.is_eos_token(dtok)) {
                                k_valid = b + 1;
                                uint32_t* row_next = &mask_buf[static_cast<size_t>(b + 1) * mask_words];
                                std::memset(row_next, 0, static_cast<size_t>(mask_words) * sizeof(uint32_t));
                                for (int32_t eos : shared.vocab_table->eos_token_ids()) {
                                    shared.vocab_table->set_bit(row_next, eos);
                                }
                                break;
                            }
                            if (!sim_state.advance_token(*shared.vocab_table, dtok)) break;
                            k_valid = b + 1;
                            sim_state.compute_bitmask(*shared.vocab_table,
                                                      &mask_buf[static_cast<size_t>(b + 1) * mask_words]);
                        }
                        engine.set_logit_bitmask(mask_buf.data(), 1 + k_valid, mask_words);
                        accepted = engine.step_speculative_external(
                            cur_tok, pos, cand_draft.data(), k_valid, sync_mtp && !engine.has_drafter());
                    }
                }
                spec_steps++;
                const int step_acc = static_cast<int>(accepted.size());
                last_spec_orig_pos = step_orig_pos;
                bool stop_now = false;
                for (int idx = 0; idx < step_acc; ++idx) {
                    const int32_t tok = accepted[idx];
                    if (engine.is_eos_token(tok)) {
                        finish = "stop";
                        eos_tok = tok;
                        if (idx == step_acc - 1) {
                            eos_clean = true;
                        }
                        stop_now = true;
                        break;
                    }
                    decode_tokens++;
                    const float lpi = (client.emit_logprobs && static_cast<size_t>(idx) < engine.last_step_logprobs().size())
                        ? engine.last_step_logprobs()[idx] : 0.0f;
                    const int pr = push_generated(tok, step_acc, lpi, aborted);
                    if (pr != 0) {
                        stop_now = true;
                        break;
                    }
                    observe_thinking_token(tok);
                    if (output_tokens >= max_new) {
                        finish = "length";
                        stop_now = true;
                        break;
                    }
                }
                if (stop_now) break;
                if (maybe_inject_think_close()) {
                    last_spec_orig_pos = -1;
                    break;
                }
            }
        }
    }
    if (aborted) {
        return;
    }
    flush_pending(aborted);
    if (aborted) {
        return;
    }
    auto t_dec1 = std::chrono::high_resolution_clock::now();
    const double decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    const double decode_tok_s = (decode_ms > 0.0 && decode_tokens > 0)
        ? (1000.0 * decode_tokens / decode_ms)
        : 0.0;
    const double avg_accept = (spec_steps > 0)
        ? (static_cast<double>(decode_tokens) / spec_steps)
        : 1.0;

    // Auto-save post-generation state into dst_slot using TransKV O(1) truncation (no pre-decode copy or re-prefill!)
    int32_t saved_slot = -1;
    int32_t saved_pos = 0;
    int32_t saved_mode = 0;
    if (!stateless_save && eos_clean && eos_tok >= 0 && pos + 2 < max_seq_len) {
        if (need_native_mtp) {
            engine.step_mtp(eos_tok, pos, false);
        }
        engine.step_forward(eos_tok, pos, false);
        if (need_native_mtp) {
            engine.update_h_from_target();
        }
        pos++;
        engine.save_state_slot(dst_slot, pos);
        shared.slot_history[dst_slot] = history;
        shared.slot_history[dst_slot].push_back(eos_tok);
        saved_slot = dst_slot;
        saved_pos = pos;
        saved_mode = 2;
    } else if (!stateless_save && eos_tok >= 0) {
        const int32_t end_pos = total_prompt + static_cast<int32_t>(generated_toks.size()) + 1;
        const int32_t keep_fwd = end_pos - last_spec_orig_pos;
        const bool state_ok = !engine.has_recurrent_state() ||
                              (last_spec_orig_pos >= 0 && keep_fwd >= 1 && engine.truncate_last_spec_step(keep_fwd));
        if (state_ok && end_pos + 2 < max_seq_len) {
            engine.save_state_slot(dst_slot, end_pos);
            shared.slot_history[dst_slot] = history;
            shared.slot_history[dst_slot].push_back(eos_tok);
            saved_slot = dst_slot;
            saved_pos = end_pos;
            saved_mode = 2;
        }
    } else if (!stateless_save && custom_stop_hit) {
        const int32_t end_pos = total_prompt + static_cast<int32_t>(generated_toks.size());
        const int32_t keep_fwd = end_pos - last_spec_orig_pos;
        const bool state_ok = !engine.has_recurrent_state() ||
                              (pos == end_pos) ||
                              (last_spec_orig_pos >= 0 && keep_fwd >= 1 && engine.truncate_last_spec_step(keep_fwd));
        if (state_ok && end_pos + 2 < max_seq_len) {
            engine.save_state_slot(dst_slot, end_pos);
            shared.slot_history[dst_slot] = history;
            saved_slot = dst_slot;
            saved_pos = end_pos;
            saved_mode = 2;
        }
    }

    if (saved_slot >= 0) {
        shared.clear_slot_tag(saved_slot);
    }

    std::fprintf(
        out_fp,
        "DONE prompt_tokens=%d cached_tokens=%d output_tokens=%d decode_tokens=%d prefill_ms=%.2f decode_ms=%.2f "
        "prefill_tok_s=%.2f decode_tok_s=%.2f spec_steps=%d suffix_steps=%d graft_steps=%d avg_accept=%.2f draft_len=%d finish=%s "
        "saved_slot=%d saved_pos=%d saved_mode=%d eos_tok=%d think_tokens=%d think_splice=%s\n",
        total_prompt, start_pos, output_tokens, decode_tokens, prefill_ms, decode_ms,
        prefill_tok_s, decode_tok_s, spec_steps, suffix_steps, graft_steps, avg_accept, draft_len, finish.c_str(),
        saved_slot, saved_pos, saved_mode, eos_tok, thinking_tokens, think_splice_reason.c_str());
    std::fflush(out_fp);
}

bool handle_command_line(
    arkuna::runtime::IInferenceEngine& engine,
    SharedServeState& shared,
    ClientConnState& client,
    int32_t max_seq_len,
    const std::string& line,
    FILE* out_fp,
    bool is_uds,
    bool* out_shutdown = nullptr,
    bool in_flight_gpu = false,
    const PumpFn& pump_fn = nullptr)
{
    if (out_shutdown) *out_shutdown = false;
    if (line.empty()) return true;
    std::istringstream iss(line);
    std::string cmd;
    iss >> cmd;
    const int32_t max_draft_cap = engine.has_drafter() ? std::clamp<int32_t>(engine.max_verify_batch() - 1, 1, 15) : 3;
    if (cmd == "SHUTDOWN") {
        if (out_shutdown) *out_shutdown = true;
        std::fprintf(out_fp, "SHUTTING_DOWN\n");
        std::fflush(out_fp);
        return false;
    } else if (cmd == "QUIT" || cmd == "EXIT") {
        if (!is_uds && out_shutdown) *out_shutdown = true;
        return false;
    } else if (cmd == "PING") {
        std::fprintf(out_fp, "PONG\n");
        std::fflush(out_fp);
    } else if (cmd == "INFO") {
        if (!in_flight_gpu) {
            shared.sync_with_engine(engine);
        }
        std::fprintf(
            out_fp,
            "INFO model_arch=\"%s\" model_name=\"%s\" vocab_size=%zu max_seq_len=%d max_state_slots=%d "
            "supports_mtp=%d has_drafter=%d hybrid_suffix=%d tp=%d prefill_chunk=%d slot0_pos=%d slot1_pos=%d "
            "slot_tags=1 fork_decode=%d max_fork=%d",
            engine.model_arch(), engine.model_name(), engine.vocab_size(), max_seq_len,
            arkuna::runtime::IInferenceEngine::MAX_STATE_SLOTS,
            engine.supports_mtp() ? 1 : 0, engine.has_drafter() ? 1 : 0,
            client.use_hybrid_suffix ? 1 : 0, engine.tp_size(), shared.prefill_chunk_size,
            engine.state_slot_pos(0), engine.state_slot_pos(1),
            engine.supports_fork_decode() ? 1 : 0, engine.max_fork_branches());
        if (shared.primary_gpu_sysfs.power_cap_w > 0) {
            std::fprintf(out_fp, " power_cap_w=%d", shared.primary_gpu_sysfs.power_cap_w);
        }
        if (!shared.primary_gpu_sysfs.dpm_level.empty()) {
            std::fprintf(out_fp, " dpm=\"%s\"", shared.primary_gpu_sysfs.dpm_level.c_str());
        }
        std::fprintf(out_fp, "\n");
        std::fflush(out_fp);
    } else if (cmd == "CLEAR_SLOTS") {
        engine.clear_state_slots();
        shared.clear_fork_state();
        for (int32_t s = 0; s < arkuna::runtime::IInferenceEngine::MAX_STATE_SLOTS; ++s) {
            shared.slot_history[s].clear();
            shared.clear_slot_tag(s);
        }
        client.save_slot = 1;
        std::fprintf(out_fp, "SLOTS_CLEARED\n");
        std::fflush(out_fp);
    } else if (cmd == "SET_SLOT_TAG") {
        int32_t slot = -1;
        int32_t expected_pos = 0;
        std::string tag;
        if (!(iss >> slot >> expected_pos >> tag) ||
            slot < 0 || slot >= arkuna::runtime::IInferenceEngine::MAX_STATE_SLOTS ||
            expected_pos <= 0 || tag.empty() || tag.size() > 512) {
            std::fprintf(out_fp, "ERR invalid_slot_tag\n");
            std::fflush(out_fp);
            return true;
        }
        for (unsigned char ch : tag) {
            if (ch <= 0x20 || ch == 0x7f) {
                std::fprintf(out_fp, "ERR invalid_slot_tag\n");
                std::fflush(out_fp);
                return true;
            }
        }
        shared.sync_with_engine(engine);
        const int32_t actual = engine.state_slot_pos(slot);
        if (actual != expected_pos) {
            std::fprintf(out_fp, "ERR slot_pos_mismatch actual=%d\n", actual);
            std::fflush(out_fp);
            return true;
        }
        shared.slot_tags[slot] = std::move(tag);
        shared.slot_tag_pos[slot] = expected_pos;
        std::fprintf(out_fp, "SLOT_TAG_SET slot=%d pos=%d\n", slot, expected_pos);
        std::fflush(out_fp);
    } else if (cmd == "GET_SLOT_TAGS") {
        shared.sync_with_engine(engine);
        std::fprintf(out_fp, "SLOT_TAGS count=%d", arkuna::runtime::IInferenceEngine::MAX_STATE_SLOTS);
        for (int32_t s = 0; s < arkuna::runtime::IInferenceEngine::MAX_STATE_SLOTS; ++s) {
            const int32_t p = engine.state_slot_pos(s);
            const char* tg = (p > 0 && !shared.slot_tags[s].empty()) ? shared.slot_tags[s].c_str() : "-";
            std::fprintf(out_fp, " s%d=%d:%s", s, p, tg);
        }
        std::fprintf(out_fp, "\n");
        std::fflush(out_fp);
    } else if (cmd == "SET_SAVE_SLOT") {
        int32_t dst = 1;
        if (!(iss >> dst) || (dst != -1 && (dst < 1 || dst >= arkuna::runtime::IInferenceEngine::MAX_STATE_SLOTS))) {
            std::fprintf(out_fp, "ERR invalid_save_slot\n");
            std::fflush(out_fp);
            return true;
        }
        client.save_slot = dst;
        std::fprintf(out_fp, "SAVE_SLOT_SET slot=%d\n", client.save_slot);
        std::fflush(out_fp);
    } else if (cmd == "CLEAR_GRAFT_RULES") {
        client.graft_rules.clear();
        std::fprintf(out_fp, "GRAFT_RULES_CLEARED\n");
        std::fflush(out_fp);
    } else if (cmd == "ADD_GRAFT_RULE") {
        int32_t n_trig = 0;
        int32_t n_draft = 0;
        if (!(iss >> n_trig >> n_draft) || n_trig <= 0 || n_trig > 16 || n_draft <= 0 || n_draft > 15) {
            std::fprintf(out_fp, "ERR invalid_graft_rule\n");
            std::fflush(out_fp);
            return true;
        }
        GraftRule rule;
        rule.trigger.resize(n_trig);
        rule.draft.resize(n_draft);
        for (int32_t i = 0; i < n_trig; ++i) iss >> rule.trigger[i];
        for (int32_t i = 0; i < n_draft; ++i) iss >> rule.draft[i];
        if (client.graft_rules.size() < 64) {
            client.graft_rules.push_back(std::move(rule));
        }
        std::fprintf(out_fp, "GRAFT_RULE_ADDED count=%zu\n", client.graft_rules.size());
        std::fflush(out_fp);
    } else if (cmd == "CLEAR_STOPS") {
        client.stop_sequences.clear();
        std::fprintf(out_fp, "STOPS_CLEARED\n");
        std::fflush(out_fp);
    } else if (cmd == "ADD_STOP_SEQ") {
        int32_t n_tok = 0;
        if (!(iss >> n_tok) || n_tok <= 0 || n_tok > 32) {
            std::fprintf(out_fp, "ERR invalid_stop_seq\n");
            std::fflush(out_fp);
            return true;
        }
        std::vector<int32_t> seq(static_cast<size_t>(n_tok));
        for (int32_t i = 0; i < n_tok; ++i) iss >> seq[static_cast<size_t>(i)];
        if (client.stop_sequences.size() < 16) {
            client.stop_sequences.push_back(std::move(seq));
        }
        std::fprintf(out_fp, "STOP_SEQ_ADDED count=%zu\n", client.stop_sequences.size());
        std::fflush(out_fp);
    } else if (cmd == "SET_LOGPROBS") {
        int32_t on = 0;
        if (iss >> on) client.emit_logprobs = (on != 0);
        std::fprintf(out_fp, "LOGPROBS_SET enabled=%d\n", client.emit_logprobs ? 1 : 0);
        std::fflush(out_fp);
    } else if (cmd == "CLEAR_GRAMMAR") {
        client.grammar.reset();
        client.grammar_trigger.clear();
        std::fprintf(out_fp, "GRAMMAR_CLEARED\n");
        std::fflush(out_fp);
    } else if (cmd == "SET_GRAMMAR_TRIGGER") {
        int32_t n_tok = 0;
        if (!(iss >> n_tok) || n_tok < 0 || n_tok > 32) {
            std::fprintf(out_fp, "ERR invalid_grammar_trigger\n");
            std::fflush(out_fp);
            return true;
        }
        std::vector<int32_t> trig(static_cast<size_t>(n_tok));
        for (int32_t i = 0; i < n_tok; ++i) iss >> trig[static_cast<size_t>(i)];
        client.grammar_trigger = std::move(trig);
        std::fprintf(out_fp, "GRAMMAR_TRIGGER_SET count=%zu\n", client.grammar_trigger.size());
        std::fflush(out_fp);
    } else if (cmd == "SET_GRAMMAR") {
        std::string mode;
        iss >> mode;
        std::string err;
        if (!shared.ensure_vocab_table(engine, &err)) {
            std::fprintf(out_fp, "ERR tokenizer_load_failed %s\n", err.c_str());
            std::fflush(out_fp);
            return true;
        }
        if (mode == "json_object") {
            auto g = arkuna::runtime::CompiledJsonGrammar::compile_json_object(*shared.vocab_table, &err);
            if (!g) {
                std::fprintf(out_fp, "ERR invalid_json_grammar %s\n", err.c_str());
                std::fflush(out_fp);
                return true;
            }
            client.grammar = std::move(g);
            std::fprintf(out_fp, "GRAMMAR_SET mode=json_object\n");
            std::fflush(out_fp);
        } else if (mode == "json_schema") {
            std::string rest;
            std::getline(iss, rest);
            const size_t first_ns = rest.find_first_not_of(" \t\r\n");
            if (first_ns == std::string::npos) {
                std::fprintf(out_fp, "ERR missing_json_schema\n");
                std::fflush(out_fp);
                return true;
            }
            rest = rest.substr(first_ns);
            auto g = arkuna::runtime::CompiledJsonGrammar::compile_json_schema(*shared.vocab_table, rest, &err);
            if (!g) {
                std::fprintf(out_fp, "ERR invalid_json_schema %s\n", err.c_str());
                std::fflush(out_fp);
                return true;
            }
            client.grammar = std::move(g);
            std::fprintf(out_fp, "GRAMMAR_SET mode=json_schema\n");
            std::fflush(out_fp);
        } else {
            std::fprintf(out_fp, "ERR unsupported_grammar_mode %s\n", mode.c_str());
            std::fflush(out_fp);
        }
    } else if (cmd == "SET_SAMPLING") {
        arkuna::runtime::SamplingConfig scfg = client.sampling_cfg;
        std::vector<std::string> toks;
        std::string tok;
        while (iss >> tok) toks.push_back(tok);
        auto parse_f32 = [](const std::string& s, float& out) -> bool {
            char* endp = nullptr;
            errno = 0;
            const float v = std::strtof(s.c_str(), &endp);
            if (errno != 0 || endp == s.c_str() || *endp != '\0' || !std::isfinite(v)) return false;
            out = v;
            return true;
        };
        auto parse_i32 = [](const std::string& s, int32_t& out) -> bool {
            char* endp = nullptr;
            errno = 0;
            const long long v = std::strtoll(s.c_str(), &endp, 10);
            if (errno != 0 || endp == s.c_str() || *endp != '\0' || v < INT32_MIN || v > INT32_MAX) return false;
            out = static_cast<int32_t>(v);
            return true;
        };
        auto parse_u64 = [](const std::string& s, uint64_t& out) -> bool {
            if (s.empty() || s[0] == '-') return false;
            char* endp = nullptr;
            errno = 0;
            const unsigned long long v = std::strtoull(s.c_str(), &endp, 10);
            if (errno != 0 || endp == s.c_str() || *endp != '\0') return false;
            out = static_cast<uint64_t>(v);
            return true;
        };
        bool ok = true;
        if (ok && toks.size() >= 1) ok = parse_f32(toks[0], scfg.temperature);
        if (ok && toks.size() >= 2) ok = parse_i32(toks[1], scfg.top_k);
        if (ok && toks.size() >= 3) ok = parse_f32(toks[2], scfg.top_p);
        if (ok && toks.size() >= 4) ok = parse_u64(toks[3], scfg.seed);
        if (ok && toks.size() >= 5) ok = parse_f32(toks[4], scfg.ears_alpha);
        if (ok && toks.size() >= 6) ok = parse_f32(toks[5], scfg.min_p);
        if (ok && toks.size() >= 7) ok = parse_f32(toks[6], scfg.repetition_penalty);
        if (ok && toks.size() >= 8) ok = parse_f32(toks[7], scfg.frequency_penalty);
        if (ok && toks.size() >= 9) ok = parse_f32(toks[8], scfg.presence_penalty);
        if (!ok || toks.size() > 9) {
            std::fprintf(out_fp, "ERR invalid_sampling\n");
            std::fflush(out_fp);
            return true;
        }
        client.sampling_cfg = scfg;
        std::fprintf(out_fp, "SAMPLING_SET temperature=%.3f top_k=%d top_p=%.3f seed=%llu ears=%.3f min_p=%.3f rep=%.3f freq=%.3f pres=%.3f\n",
                     scfg.temperature, scfg.top_k, scfg.top_p,
                     static_cast<unsigned long long>(scfg.seed), scfg.ears_alpha,
                     scfg.min_p, scfg.repetition_penalty, scfg.frequency_penalty, scfg.presence_penalty);
        std::fflush(out_fp);
    } else if (cmd == "SET_REASONING_BUDGET") {
        int32_t budget = 0;
        int32_t close_tok = -1;
        client.budget_inject_toks.clear();
        client.think_open_seq.clear();
        if (iss >> budget) {
            client.reasoning_budget = std::max<int32_t>(0, budget);
            if (iss >> close_tok) {
                client.think_close_tok = close_tok;
                std::string tok_str;
                bool in_open = false;
                while (iss >> tok_str) {
                    if (tok_str == "OPEN") {
                        in_open = true;
                        continue;
                    }
                    char* endp = nullptr;
                    const long v = std::strtol(tok_str.c_str(), &endp, 10);
                    if (endp == tok_str.c_str() || *endp != '\0') {
                        std::fprintf(out_fp, "ERR invalid_reasoning_budget\n");
                        std::fflush(out_fp);
                        return true;
                    }
                    if (in_open) {
                        if (client.think_open_seq.size() < 32) {
                            client.think_open_seq.push_back(static_cast<int32_t>(v));
                        }
                    } else {
                        if (client.budget_inject_toks.size() < 32) {
                            client.budget_inject_toks.push_back(static_cast<int32_t>(v));
                        }
                    }
                }
                if (client.budget_inject_toks.empty() && close_tok >= 0) {
                    client.budget_inject_toks.push_back(close_tok);
                }
            } else {
                client.think_close_tok = -1;
            }
        }
        std::fprintf(out_fp, "REASONING_BUDGET_SET budget=%d close_tok=%d inject_len=%zu open_len=%zu\n",
                     client.reasoning_budget, client.think_close_tok,
                     client.budget_inject_toks.size(), client.think_open_seq.size());
        std::fflush(out_fp);
    } else if (cmd == "BENCH") {
        int n_steps = 128;
        if (!(iss >> n_steps)) n_steps = 128;
        shared.clear_fork_state();
        engine.set_sampling_config(client.sampling_cfg);
        run_bench(engine, n_steps, out_fp);
    } else if (cmd == "SAVE_SLOT") {
        shared.sync_with_engine(engine);
        shared.clear_fork_state();
        engine.set_sampling_config(client.sampling_cfg);
        int32_t slot = 0;
        int32_t draft_len = 3;
        int32_t start_slot = -1;
        int32_t n_tok = 0;
        if (!(iss >> slot >> draft_len >> start_slot >> n_tok) ||
            slot < 0 || slot >= arkuna::runtime::IInferenceEngine::MAX_STATE_SLOTS ||
            start_slot < -1 || start_slot >= arkuna::runtime::IInferenceEngine::MAX_STATE_SLOTS ||
            n_tok <= 0) {
            std::fprintf(out_fp, "ERR invalid_save_slot_header\n");
            std::fflush(out_fp);
            return true;
        }
        int32_t start_pos = 0;
        if (start_slot >= 0) {
            start_pos = engine.restore_state_slot(start_slot);
            if (start_pos <= 0) {
                std::fprintf(out_fp, "ERR empty_start_slot\n");
                std::fflush(out_fp);
                return true;
            }
        } else {
            engine.reset_state();
        }
        if (static_cast<int64_t>(start_pos) + static_cast<int64_t>(n_tok) >= static_cast<int64_t>(max_seq_len) - 16) {
            std::fprintf(out_fp, "ERR slot_too_long\n");
            std::fflush(out_fp);
            return true;
        }
        std::vector<int32_t> tok_ids(static_cast<size_t>(n_tok));
        const size_t vocab_sz = engine.vocab_size();
        for (int32_t i = 0; i < n_tok; ++i) {
            if (!(iss >> tok_ids[i])) {
                std::fprintf(out_fp, "ERR truncated_tokens\n");
                std::fflush(out_fp);
                return true;
            }
            if (tok_ids[i] < 0 || static_cast<size_t>(tok_ids[i]) >= vocab_sz) {
                std::fprintf(out_fp, "ERR invalid_token_id\n");
                std::fflush(out_fp);
                return true;
            }
        }
        auto t_pf0 = std::chrono::high_resolution_clock::now();
        bool aborted = false;
        (void)prefill_tokens_fast(engine, tok_ids, start_pos, true, false, true, t_pf0, out_fp, &aborted,
                                  shared.prefill_chunk_size, shared.prefill_chunk_ev, pump_fn);
        if (aborted || (pump_fn ? !pump_fn(0) : is_client_disconnected(out_fp))) {
            return false;
        }
        engine.save_state_slot(slot, start_pos + n_tok);
        shared.clear_slot_tag(slot);
        if (start_slot >= 0) {
            std::vector<int32_t> merged = shared.slot_history[start_slot];
            merged.insert(merged.end(), tok_ids.begin(), tok_ids.end());
            shared.slot_history[slot] = std::move(merged);
        } else {
            shared.slot_history[slot] = tok_ids;
        }
        shared.sync_with_engine(engine);
        auto t_pf1 = std::chrono::high_resolution_clock::now();
        const double prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();
        std::fprintf(out_fp, "SLOT_SAVED slot=%d tokens=%d added=%d prefill_ms=%.2f\n",
                     slot, start_pos + n_tok, n_tok, prefill_ms);
        std::fflush(out_fp);
    } else if (cmd == "GEN_FROM_SLOT") {
        shared.sync_with_engine(engine);
        shared.clear_fork_state();
        engine.set_sampling_config(client.sampling_cfg);
        int32_t slot = 0;
        int32_t draft_len = 3;
        int32_t max_new = 512;
        int32_t n_suffix = 0;
        if (!(iss >> slot >> draft_len >> max_new >> n_suffix) ||
            slot < 0 || slot >= arkuna::runtime::IInferenceEngine::MAX_STATE_SLOTS ||
            max_new <= 0 || n_suffix <= 0) {
            std::fprintf(out_fp, "ERR invalid_gen_header\n");
            std::fflush(out_fp);
            return true;
        }
        if (static_cast<int64_t>(n_suffix) >= static_cast<int64_t>(max_seq_len)) {
            std::fprintf(out_fp, "ERR prompt_too_long\n");
            std::fflush(out_fp);
            return true;
        }
        draft_len = std::clamp(draft_len, 0, max_draft_cap);
        std::vector<int32_t> suffix_ids(static_cast<size_t>(n_suffix));
        const size_t vocab_sz = engine.vocab_size();
        for (int32_t i = 0; i < n_suffix; ++i) {
            if (!(iss >> suffix_ids[i])) {
                std::fprintf(out_fp, "ERR truncated_tokens\n");
                std::fflush(out_fp);
                return true;
            }
            if (suffix_ids[i] < 0 || static_cast<size_t>(suffix_ids[i]) >= vocab_sz) {
                std::fprintf(out_fp, "ERR invalid_token_id\n");
                std::fflush(out_fp);
                return true;
            }
        }
        int32_t slot_pos = engine.restore_state_slot(slot);
        if (slot_pos <= 0) {
            std::fprintf(out_fp, "ERR no_slot_state\n");
            std::fflush(out_fp);
            return true;
        }
        if (static_cast<int64_t>(slot_pos) + static_cast<int64_t>(n_suffix) >= static_cast<int64_t>(max_seq_len) - 2) {
            std::fprintf(out_fp, "ERR prompt_too_long\n");
            std::fflush(out_fp);
            return true;
        }
        run_gen_request(engine, shared, client, draft_len, max_new, suffix_ids, shared.slot_history[slot], slot_pos, max_seq_len, out_fp, pump_fn);
    } else if (cmd == "SAVE_BASE") {
        shared.sync_with_engine(engine);
        shared.clear_fork_state();
        engine.set_sampling_config(client.sampling_cfg);
        int32_t draft_len = 3;
        int32_t n_base = 0;
        if (!(iss >> draft_len >> n_base) || n_base <= 0) {
            std::fprintf(out_fp, "ERR invalid_save_base_header\n");
            std::fflush(out_fp);
            return true;
        }
        if (static_cast<int64_t>(n_base) >= static_cast<int64_t>(max_seq_len) - 16) {
            std::fprintf(out_fp, "ERR base_too_long\n");
            std::fflush(out_fp);
            return true;
        }
        std::vector<int32_t> base_ids(static_cast<size_t>(n_base));
        const size_t vocab_sz = engine.vocab_size();
        for (int32_t i = 0; i < n_base; ++i) {
            if (!(iss >> base_ids[i])) {
                std::fprintf(out_fp, "ERR truncated_tokens\n");
                std::fflush(out_fp);
                return true;
            }
            if (base_ids[i] < 0 || static_cast<size_t>(base_ids[i]) >= vocab_sz) {
                std::fprintf(out_fp, "ERR invalid_token_id\n");
                std::fflush(out_fp);
                return true;
            }
        }
        engine.reset_state();
        auto t_pf0 = std::chrono::high_resolution_clock::now();
        bool aborted = false;
        (void)prefill_tokens_fast(engine, base_ids, 0, true, false, false, t_pf0, out_fp, &aborted,
                                  shared.prefill_chunk_size, shared.prefill_chunk_ev, pump_fn);
        if (aborted || (pump_fn ? !pump_fn(0) : is_client_disconnected(out_fp))) {
            return false;
        }
        engine.save_base_state(n_base);
        shared.clear_slot_tag(0);
        shared.slot_history[0] = base_ids;
        shared.sync_with_engine(engine);
        auto t_pf1 = std::chrono::high_resolution_clock::now();
        const double prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();
        std::fprintf(out_fp, "BASE_SAVED tokens=%d prefill_ms=%.2f\n", n_base, prefill_ms);
        std::fflush(out_fp);
    } else if (cmd == "GEN_FROM_BASE") {
        shared.sync_with_engine(engine);
        shared.clear_fork_state();
        engine.set_sampling_config(client.sampling_cfg);
        int32_t draft_len = 3;
        int32_t max_new = 512;
        int32_t n_suffix = 0;
        if (!(iss >> draft_len >> max_new >> n_suffix) || max_new <= 0 || n_suffix <= 0) {
            std::fprintf(out_fp, "ERR invalid_gen_header\n");
            std::fflush(out_fp);
            return true;
        }
        if (static_cast<int64_t>(n_suffix) >= static_cast<int64_t>(max_seq_len)) {
            std::fprintf(out_fp, "ERR prompt_too_long\n");
            std::fflush(out_fp);
            return true;
        }
        draft_len = std::clamp(draft_len, 0, max_draft_cap);
        std::vector<int32_t> suffix_ids(static_cast<size_t>(n_suffix));
        const size_t vocab_sz = engine.vocab_size();
        for (int32_t i = 0; i < n_suffix; ++i) {
            if (!(iss >> suffix_ids[i])) {
                std::fprintf(out_fp, "ERR truncated_tokens\n");
                std::fflush(out_fp);
                return true;
            }
            if (suffix_ids[i] < 0 || static_cast<size_t>(suffix_ids[i]) >= vocab_sz) {
                std::fprintf(out_fp, "ERR invalid_token_id\n");
                std::fflush(out_fp);
                return true;
            }
        }
        int32_t base_pos = engine.restore_base_state();
        if (base_pos <= 0) {
            std::fprintf(out_fp, "ERR no_base_state\n");
            std::fflush(out_fp);
            return true;
        }
        if (static_cast<int64_t>(base_pos) + static_cast<int64_t>(n_suffix) >= static_cast<int64_t>(max_seq_len) - 2) {
            std::fprintf(out_fp, "ERR prompt_too_long\n");
            std::fflush(out_fp);
            return true;
        }
        run_gen_request(engine, shared, client, draft_len, max_new, suffix_ids, shared.slot_history[0], base_pos, max_seq_len, out_fp, pump_fn);
    } else if (cmd == "GEN") {
        engine.set_sampling_config(client.sampling_cfg);
        int32_t draft_len = 3;
        int32_t max_new = 512;
        int32_t n_prompt = 0;
        if (!(iss >> draft_len >> max_new >> n_prompt) || max_new <= 0 || n_prompt <= 0) {
            std::fprintf(out_fp, "ERR invalid_gen_header\n");
            std::fflush(out_fp);
            return true;
        }
        if (static_cast<int64_t>(n_prompt) >= static_cast<int64_t>(max_seq_len) - 2) {
            std::fprintf(out_fp, "ERR prompt_too_long\n");
            std::fflush(out_fp);
            return true;
        }
        draft_len = std::clamp(draft_len, 0, max_draft_cap);
        std::vector<int32_t> prompt_ids(static_cast<size_t>(n_prompt));
        const size_t vocab_sz = engine.vocab_size();
        for (int32_t i = 0; i < n_prompt; ++i) {
            if (!(iss >> prompt_ids[i])) {
                std::fprintf(out_fp, "ERR truncated_tokens\n");
                std::fflush(out_fp);
                return true;
            }
            if (prompt_ids[i] < 0 || static_cast<size_t>(prompt_ids[i]) >= vocab_sz) {
                std::fprintf(out_fp, "ERR invalid_token_id\n");
                std::fflush(out_fp);
                return true;
            }
        }
        engine.reset_state();
        shared.clear_fork_state();
        static const std::vector<int32_t> kEmptyHistory;
        run_gen_request(engine, shared, client, draft_len, max_new, prompt_ids, kEmptyHistory, 0, max_seq_len, out_fp, pump_fn);
    } else if (cmd == "FORK_GEN" || cmd == "FORK_GEN_FROM_SLOT") {
        if (!engine.supports_fork_decode()) {
            std::fprintf(out_fp, "ERR fork_not_supported\n");
            std::fflush(out_fp);
            return true;
        }
        shared.sync_with_engine(engine);
        shared.clear_fork_state();
        engine.set_sampling_config(client.sampling_cfg);

        int32_t from_slot = -1;
        int32_t K = 0;
        int32_t max_new = 256;
        int32_t n_tok = 0;
        bool ok_hdr = false;
        if (cmd == "FORK_GEN_FROM_SLOT") {
            ok_hdr = static_cast<bool>(iss >> from_slot >> K >> max_new >> n_tok) &&
                     from_slot >= 0 && from_slot < arkuna::runtime::IInferenceEngine::MAX_STATE_SLOTS;
        } else {
            ok_hdr = static_cast<bool>(iss >> K >> max_new >> n_tok);
        }
        if (!ok_hdr || K < 1 || K > engine.max_fork_branches() || max_new <= 0 || n_tok <= 0) {
            std::fprintf(out_fp, "ERR invalid_fork_header\n");
            std::fflush(out_fp);
            return true;
        }
        if (static_cast<int64_t>(n_tok) + static_cast<int64_t>(max_new) + 1 > static_cast<int64_t>(max_seq_len)) {
            std::fprintf(out_fp, "ERR fork_exceeds_max_seq\n");
            std::fflush(out_fp);
            return true;
        }
        std::vector<int32_t> prompt_ids(static_cast<size_t>(n_tok));
        const size_t vocab_sz = engine.vocab_size();
        for (int32_t i = 0; i < n_tok; ++i) {
            if (!(iss >> prompt_ids[i])) {
                std::fprintf(out_fp, "ERR truncated_tokens\n");
                std::fflush(out_fp);
                return true;
            }
            if (prompt_ids[i] < 0 || static_cast<size_t>(prompt_ids[i]) >= vocab_sz) {
                std::fprintf(out_fp, "ERR invalid_token_id\n");
                std::fflush(out_fp);
                return true;
            }
        }

        int32_t start_pos = 0;
        std::vector<int32_t> prefix_hist;
        if (from_slot >= 0) {
            start_pos = engine.restore_state_slot(from_slot);
            if (start_pos <= 0) {
                std::fprintf(out_fp, "ERR no_slot_state\n");
                std::fflush(out_fp);
                return true;
            }
            prefix_hist = shared.slot_history[from_slot];
        } else {
            engine.reset_state();
        }

        const int64_t prefix_len64 = static_cast<int64_t>(start_pos) + static_cast<int64_t>(n_tok) - 1;
        if (prefix_len64 + static_cast<int64_t>(max_new) + 2 > static_cast<int64_t>(max_seq_len)) {
            std::fprintf(out_fp, "ERR fork_exceeds_max_seq\n");
            std::fflush(out_fp);
            return true;
        }
        const int32_t prefix_len = static_cast<int32_t>(prefix_len64);

        auto t_pf0 = std::chrono::high_resolution_clock::now();
        bool aborted = false;
        if (n_tok > 1) {
            std::vector<int32_t> pre_only(prompt_ids.begin(), prompt_ids.end() - 1);
            (void)prefill_tokens_fast(engine, pre_only, start_pos, /*sync_mtp=*/false,
                                      /*compute_last_logits=*/false, /*emit_progress=*/true,
                                      t_pf0, out_fp, &aborted, shared.prefill_chunk_size,
                                      shared.prefill_chunk_ev, pump_fn);
            if (aborted || (pump_fn ? !pump_fn(0) : is_client_disconnected(out_fp))) {
                return false;
            }
            prefix_hist.insert(prefix_hist.end(), pre_only.begin(), pre_only.end());
        }
        auto t_pf1 = std::chrono::high_resolution_clock::now();
        const double prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();

        const int32_t last_prompt_tok = prompt_ids.back();
        engine.begin_fork_session(prefix_len, K, max_new);

        std::vector<int32_t> cur_toks(K, last_prompt_tok);
        std::vector<int32_t> next_toks(K, 0);
        std::vector<bool> done(K, false);
        std::vector<bool> fed_last(K, false);
        std::vector<std::vector<int32_t>> branch_toks(K);
        std::vector<std::string> branch_finish(K, "length");

        auto t_dec0 = std::chrono::high_resolution_clock::now();
        int32_t steps_done = 0;
        int32_t total_emitted = 0;
        const int32_t eos_pad = last_prompt_tok;
        std::string overall_finish = "stop";

        for (int32_t step = 0; step < max_new; ++step) {
            if (pump_fn ? !pump_fn(0) : is_client_disconnected(out_fp)) {
                overall_finish = "aborted";
                aborted = true;
                break;
            }
            // Mark branches that were still alive at the start of step > 0 as having fed their previous token
            if (step > 0) {
                for (int32_t b = 0; b < K; ++b) {
                    if (!done[b] && !branch_toks[b].empty()) {
                        fed_last[b] = true;
                    }
                }
            }
            engine.step_fork_decode_batch(cur_toks.data(), step, K, next_toks.data());
            steps_done = step + 1;

            int32_t alive = 0;
            for (int32_t b = 0; b < K; ++b) {
                if (done[b]) continue;
                const int32_t nt = next_toks[b];
                if (engine.is_eos_token(nt)) {
                    done[b] = true;
                    branch_finish[b] = "stop";
                    cur_toks[b] = eos_pad;
                    continue;
                }
                branch_toks[b].push_back(nt);
                fed_last[b] = false;
                ++total_emitted;
                std::fprintf(out_fp, "FTOK %d %d\n", b, nt);

                // Optional stop sequence check per branch
                bool hit_stop = false;
                for (const auto& sseq : client.stop_sequences) {
                    if (!sseq.empty() && branch_toks[b].size() >= sseq.size() &&
                        std::equal(sseq.begin(), sseq.end(),
                                   branch_toks[b].end() - static_cast<ptrdiff_t>(sseq.size()))) {
                        hit_stop = true;
                        break;
                    }
                }
                if (hit_stop) {
                    done[b] = true;
                    branch_finish[b] = "stop";
                    cur_toks[b] = eos_pad;
                } else {
                    cur_toks[b] = nt;
                    ++alive;
                }
            }
            std::fflush(out_fp);
            if (alive == 0) break;
        }
        auto t_dec1 = std::chrono::high_resolution_clock::now();
        const double decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
        const double total_tok_s = (decode_ms > 0.0) ? (1000.0 * static_cast<double>(total_emitted) / decode_ms) : 0.0;
        if (aborted) return false;

        shared.fork_state.active = true;
        shared.fork_state.prefix_len = prefix_len;
        shared.fork_state.last_prompt_tok = last_prompt_tok;
        shared.fork_state.K = K;
        shared.fork_state.steps_done = steps_done;
        shared.fork_state.prefix_history = std::move(prefix_hist);
        shared.fork_state.branch_toks = branch_toks;
        shared.fork_state.branch_fed_last = fed_last;

        std::string lens_csv, fin_csv;
        for (int32_t b = 0; b < K; ++b) {
            if (b > 0) { lens_csv += ","; fin_csv += ","; }
            lens_csv += std::to_string(branch_toks[b].size());
            fin_csv += branch_finish[b];
        }
        std::fprintf(
            out_fp,
            "FORK_DONE branches=%d prompt_tokens=%d total_tokens=%d steps=%d prefill_ms=%.2f decode_ms=%.2f "
            "total_tok_s=%.2f finish=%s lens=%s finishes=%s\n",
            K, start_pos + n_tok, total_emitted, steps_done, prefill_ms, decode_ms,
            total_tok_s, overall_finish.c_str(), lens_csv.c_str(), fin_csv.c_str());
        std::fflush(out_fp);
    } else if (cmd == "COMMIT_FORK") {
        int32_t winner = -1;
        int32_t save_slot = -1;
        if (!(iss >> winner)) {
            std::fprintf(out_fp, "ERR invalid_commit_fork\n");
            std::fflush(out_fp);
            return true;
        }
        (void)(iss >> save_slot);
        auto& fs = shared.fork_state;
        if (!fs.active || winner < 0 || winner >= fs.K) {
            std::fprintf(out_fp, "ERR no_active_fork\n");
            std::fflush(out_fp);
            return true;
        }
        const auto& wtoks = fs.branch_toks[winner];
        const int32_t gen_len = static_cast<int32_t>(wtoks.size());
        // Number of KV rows already present in fork arena for winner branch:
        //   step 0 stored last_prompt_tok, step 1..stored_gen stored wtoks[0..stored_gen-1].
        const int32_t stored_gen = (gen_len == 0) ? 0 : (fs.branch_fed_last[winner] ? gen_len : (gen_len - 1));
        const int32_t commit_rows = 1 + stored_gen;
        if (!engine.commit_fork_branch(winner, commit_rows)) {
            std::fprintf(out_fp, "ERR fork_commit_failed\n");
            std::fflush(out_fp);
            return true;
        }
        int32_t new_pos = fs.prefix_len + commit_rows;
        if (gen_len > stored_gen) {
            engine.step_forward(wtoks.back(), new_pos, /*compute_logits=*/false);
            ++new_pos;
        }
        int32_t saved_slot_out = -1;
        if (save_slot >= 0 && save_slot < arkuna::runtime::IInferenceEngine::MAX_STATE_SLOTS) {
            engine.save_state_slot(save_slot, new_pos);
            shared.clear_slot_tag(save_slot);
            std::vector<int32_t> full_hist = fs.prefix_history;
            full_hist.push_back(fs.last_prompt_tok);
            full_hist.insert(full_hist.end(), wtoks.begin(), wtoks.end());
            shared.slot_history[save_slot] = std::move(full_hist);
            shared.sync_with_engine(engine);
            saved_slot_out = save_slot;
        }
        shared.clear_fork_state();
        std::fprintf(out_fp, "FORK_COMMITTED branch=%d pos=%d tokens=%d save_slot=%d\n",
                     winner, new_pos, gen_len, saved_slot_out);
        std::fflush(out_fp);
    }
    return true;
}

void close_client_conn(ClientConnState& c) {
    if (c.closed) return;
    c.closed = true;
    if (c.out_fp && c.out_fp != stdout) {
        std::fclose(c.out_fp);
        c.out_fp = nullptr;
    }
    if (c.fd >= 0) {
        ::close(c.fd);
        c.fd = -1;
    }
    c.rx_buf.clear();
}

ClientConnState* find_client(std::vector<std::unique_ptr<ClientConnState>>& clients, uint64_t id) {
    for (auto& c : clients) {
        if (c && c->id == id && !c->closed) return c.get();
    }
    return nullptr;
}

} // namespace

static void print_serve_usage(const char* prog) {
    const auto archs = arkuna::models::registered_model_archs();
    std::string arch_list;
    for (size_t i = 0; i < archs.size(); ++i) {
        if (i > 0) arch_list += ", ";
        arch_list += archs[i];
    }
    std::printf(
        "Usage: %s [options]\n\n"
        "Arkuna resident inference daemon for AMD Radeon AI PRO R9700 (gfx1201).\n\n"
        "Options:\n"
        "  --arch <name>               Model architecture (%s) [default: muse_glimmer]\n"
        "  --model <path>              Path to .r9700bin weights file\n"
        "  --mtp <path>                Optional external drafter .safetensors path\n"
        "  --tokenizer <path>          Optional tokenizer.json path or directory\n"
        "  --device <id>               HIP GPU device index [default: 1]\n"
        "  --tp <N>                    Tensor parallel degree (1 or 2) [default: 1]\n"
        "  --devices <id0,id1>         Comma-separated HIP device list for TP>1\n"
        "  --max-seq-len <N>           Maximum context length [default: 4096]\n"
        "  --prefill-chunk-size <N>    Chunked prefill size (0 disables) [default: 512]\n"
        "  --unix-socket <path>        Listen on Unix domain socket instead of stdio\n"
        "  --no-suffix                 Disable prompt-lookup suffix drafter\n"
        "  --temperature <f>           Initial sampling temperature [default: 0.0]\n"
        "  --top-k <N>                 Initial top-k [default: 1]\n"
        "  --top-p <f>                 Initial top-p [default: 0.95]\n"
        "  --seed <u64>                Initial PRNG seed [default: 42]\n"
        "  --ears <f>                  Initial EARS alpha [default: 0.0]\n"
        "  -h, --help                  Show this help and exit\n",
        prog, arch_list.c_str());
}

int main(int argc, char** argv) try {
    using namespace arkuna;

    std::string model_arch = "muse_glimmer";
    const char* env_model = std::getenv("ARKUNA_MODEL");
    std::string bin_path = (env_model && env_model[0] != '\0') ? env_model : "models/muse_glimmer_15_30b_q2_3bit.r9700bin";
    std::string mtp_path;
    std::string tokenizer_path;
    std::string unix_sock_path;
    int device_id = 1;
    int tp_size = 1;
    std::vector<int> tp_devices;
    int32_t max_seq_len = 4096;
    SharedServeState shared_state;
    if (const char* env_chunk = std::getenv("ARKUNA_PREFILL_CHUNK"); env_chunk && env_chunk[0] != '\0') {
        shared_state.prefill_chunk_size = normalize_prefill_chunk_size(std::stoi(env_chunk));
    }
    bool default_hybrid_suffix = true;
    runtime::SamplingConfig init_sampling{};

    auto require_val = [&](int& idx, const std::string& flag) -> const char* {
        if (idx + 1 >= argc) {
            std::fprintf(stderr, "ERR missing value for %s (run with --help)\n", flag.c_str());
            std::exit(2);
        }
        return argv[++idx];
    };

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_serve_usage(argv[0]);
            return 0;
        }
        try {
            if (arg == "--arch") model_arch = require_val(i, arg);
            else if (arg == "--model") bin_path = require_val(i, arg);
            else if (arg == "--mtp") mtp_path = require_val(i, arg);
            else if (arg == "--tokenizer") tokenizer_path = require_val(i, arg);
            else if (arg == "--device") device_id = std::stoi(require_val(i, arg));
            else if (arg == "--tp") tp_size = std::stoi(require_val(i, arg));
            else if (arg == "--devices") {
                std::stringstream ds(require_val(i, arg));
                std::string item;
                tp_devices.clear();
                while (std::getline(ds, item, ',')) {
                    if (!item.empty()) tp_devices.push_back(std::stoi(item));
                }
            }
            else if (arg == "--max-seq-len") max_seq_len = std::stoi(require_val(i, arg));
            else if (arg == "--prefill-chunk-size") {
                shared_state.prefill_chunk_size = normalize_prefill_chunk_size(std::stoi(require_val(i, arg)));
            }
            else if (arg == "--unix-socket") unix_sock_path = require_val(i, arg);
            else if (arg == "--no-suffix") default_hybrid_suffix = false;
            else if (arg == "--temperature") init_sampling.temperature = std::stof(require_val(i, arg));
            else if (arg == "--top-k") init_sampling.top_k = std::stoi(require_val(i, arg));
            else if (arg == "--top-p") init_sampling.top_p = std::stof(require_val(i, arg));
            else if (arg == "--seed") init_sampling.seed = std::stoull(require_val(i, arg));
            else if (arg == "--ears") init_sampling.ears_alpha = std::stof(require_val(i, arg));
            else {
                std::fprintf(stderr, "ERR unknown argument: %s (run with --help)\n", arg.c_str());
                return 2;
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "ERR invalid value for %s: %s\n", arg.c_str(), e.what());
            return 2;
        }
    }

    if (!unix_sock_path.empty() && unix_sock_path.size() >= sizeof(sockaddr_un{}.sun_path)) {
        std::fprintf(stderr, "ERR unix_socket path too long (len=%zu, max=%zu): %s\n",
                     unix_sock_path.size(), sizeof(sockaddr_un{}.sun_path) - 1, unix_sock_path.c_str());
        return 1;
    }

    auto engine_ptr = models::create_engine(model_arch);
    runtime::IInferenceEngine& engine = *engine_ptr;
    if (tp_size > 1) {
        if (tp_devices.empty()) {
            for (int r = 0; r < tp_size; ++r) tp_devices.push_back(r);
        }
        engine.set_tp_devices(tp_devices);
        device_id = tp_devices[0];
    } else if (tp_devices.size() == 1) {
        device_id = tp_devices[0];
    }
    engine.init(bin_path, device_id, max_seq_len);
    if (!mtp_path.empty()) {
        engine.init_drafter(mtp_path);
    }
    engine.set_sampling_config(init_sampling);
    shared_state.model_arch = engine.model_arch();
    shared_state.tokenizer_path = tokenizer_path;
    (void)hipSetDevice(device_id);
    if (hipEventCreateWithFlags(&shared_state.prefill_chunk_ev, hipEventDisableTiming) != hipSuccess) {
        shared_state.prefill_chunk_ev = nullptr;
    }

    hipDeviceProp_t prop{};
    (void)hipGetDeviceProperties(&prop, device_id);
    char pci_bus_id[64] = {0};
    (void)hipDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), device_id);

    // Non-root Linux amdgpu sysfs startup audit (0 ns inference overhead)
    std::vector<int> active_devs = tp_devices;
    if (active_devs.empty()) active_devs.push_back(device_id);
    for (size_t di = 0; di < active_devs.size(); ++di) {
        const int dev = active_devs[di];
        char dev_bdf[64] = {0};
        (void)hipDeviceGetPCIBusId(dev_bdf, sizeof(dev_bdf), dev);
        auto tel = arkuna::hardware::probe_gpu_sysfs(dev_bdf);
        if (dev == device_id || di == 0) {
            shared_state.primary_gpu_sysfs = tel;
        }
        if (tel.power_cap_w > 0 || !tel.dpm_level.empty()) {
            std::fprintf(
                stderr,
                "[Arkuna] GPU %d (%s): power_cap=%dW (default=%dW) dpm=%s sclk=%s\n",
                dev,
                tel.pci_bdf.empty() ? dev_bdf : tel.pci_bdf.c_str(),
                tel.power_cap_w,
                tel.power_cap_default_w,
                tel.dpm_level.empty() ? "unknown" : tel.dpm_level.c_str(),
                tel.active_sclk.empty() ? "unknown" : tel.active_sclk.c_str());
            if (tel.dpm_level == "auto") {
                std::fprintf(
                    stderr,
                    "[Arkuna] Notice: GPU %d (%s) DPM is 'auto' (short bursts may fluctuate by ~9-19%%).\n",
                    dev, tel.pci_bdf.c_str());
            }
            if (engine.tp_size() == 1 && tel.power_cap_w > 0 && tel.power_cap_default_w > 0 &&
                tel.power_cap_w < tel.power_cap_default_w) {
                std::fprintf(
                    stderr,
                    "[Arkuna] Notice: GPU %d (%s) is power-capped at %dW (default %dW); headless %dW GPU may run faster.\n",
                    dev, tel.pci_bdf.c_str(), tel.power_cap_w, tel.power_cap_default_w, tel.power_cap_default_w);
            }
        }
    }

    // Warmup all HIP Graphs (prefill B=1/B=4/B=16/B=32/B=128/B=256 WMMA, B=1 decode, verify B=2..8 for Suffix, and optional MTP/DSpark/DFlash-2)
    const int32_t warm512[512] = {};
    if (max_seq_len >= 600) {
        engine.step_prefill_batch512(warm512, 0);
        engine.reset_state();
    }
    if (max_seq_len >= 256) {
        engine.step_prefill_batch128(warm512, 0);
        engine.reset_state();
    }
    engine.step_prefill_batch32(warm512, 0);
    engine.step_prefill_batch16(warm512, 0);
    engine.step_prefill_batch8(warm512, 0);
    engine.step_prefill_batch4(warm512, 0);
    engine.reset_state();
    if (engine.supports_mtp()) {
        engine.step_mtp(0, 0, false);
        engine.step_mtp(0, 0, true);
    }
    engine.step_forward(0, 0, false);
    (void)engine.step_decode_greedy(0, 0);
    if (default_hybrid_suffix) {
        int32_t dummy_argmax[16]{};
        for (int32_t B = 2; B <= 8; ++B) {
            engine.reset_state();
            engine.step_verify_batch(warm512, 0, B, dummy_argmax);
        }
        if (engine.max_verify_batch() >= 16) {
            engine.reset_state();
            engine.step_verify_batch(warm512, 0, 16, dummy_argmax);
        }
    }
    if (engine.supports_mtp()) {
        for (int32_t d = 1; d <= 3; ++d) {
            engine.reset_state();
            int32_t w_tok = 814;
            int32_t w_pos = 0;
            (void)engine.step_speculative_mtp(w_tok, w_pos, d);
        }
    }
    if (engine.has_drafter()) {
        const int32_t warm_ds[] = {4, 7, 11};
        for (int32_t d : warm_ds) {
            if (d > engine.max_verify_batch() - 1) continue;
            engine.reset_state();
            engine.step_forward(1, 0, false);
            int32_t w_tok = 1;
            int32_t w_pos = 1;
            (void)engine.step_speculative_mtp(w_tok, w_pos, d);
        }
    }
    engine.reset_state();

    std::printf("INFO model_arch=\"%s\" model_name=\"%s\" hybrid_suffix=%d drafter=%d tp=%d prefill_chunk=%d gpu_name=\"%s\" pci_bus=\"%s\" gcn_arch=\"%s\" vram_total=%zu max_seq_len=%d device=%d",
                engine.model_arch(), engine.model_name(), default_hybrid_suffix ? 1 : 0,
                engine.has_drafter() ? 1 : 0, engine.tp_size(), shared_state.prefill_chunk_size,
                prop.name, pci_bus_id, prop.gcnArchName, prop.totalGlobalMem, max_seq_len, device_id);
    if (shared_state.primary_gpu_sysfs.power_cap_w > 0) {
        std::printf(" power_cap_w=%d", shared_state.primary_gpu_sysfs.power_cap_w);
    }
    if (!shared_state.primary_gpu_sysfs.dpm_level.empty()) {
        std::printf(" dpm=\"%s\"", shared_state.primary_gpu_sysfs.dpm_level.c_str());
    }
    std::printf("\n");
    std::signal(SIGPIPE, SIG_IGN);

    if (!unix_sock_path.empty()) {
        ::unlink(unix_sock_path.c_str());
        int srv_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (srv_fd < 0) {
            std::perror("socket");
            return 1;
        }
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::strncpy(addr.sun_path, unix_sock_path.c_str(), sizeof(addr.sun_path) - 1);
        const mode_t old_umask = ::umask(0077);
        const int bind_rc = ::bind(srv_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
        ::umask(old_umask);
        if (bind_rc < 0) {
            std::perror("bind");
            ::close(srv_fd);
            return 1;
        }
        (void)::chmod(unix_sock_path.c_str(), 0600);
        if (::listen(srv_fd, 64) < 0) {
            std::perror("listen");
            ::close(srv_fd);
            return 1;
        }
        std::printf("READY max_seq_len=%d device=%d unix_socket=%s\n",
                    max_seq_len, device_id, unix_sock_path.c_str());
        std::fflush(stdout);

        std::vector<std::unique_ptr<ClientConnState>> clients;
        std::deque<std::pair<uint64_t, std::string>> cmd_queue;
        uint64_t next_client_id = 1;
        uint64_t active_gpu_client_id = 0;
        bool shutdown = false;

        auto poll_and_drain = [&](int64_t timeout_us) {
            std::vector<struct pollfd> pfds;
            pfds.reserve(1 + clients.size());
            struct pollfd lpfd{};
            lpfd.fd = srv_fd;
            lpfd.events = POLLIN;
            pfds.push_back(lpfd);

            const short rd_mask = POLLIN | POLLERR | POLLHUP
#ifdef POLLRDHUP
                | POLLRDHUP
#endif
                ;
            std::vector<ClientConnState*> polled_clients;
            polled_clients.reserve(clients.size());
            for (const auto& c : clients) {
                if (!c || c->closed || c->fd < 0) continue;
                struct pollfd cpfd{};
                cpfd.fd = c->fd;
                cpfd.events = rd_mask;
                pfds.push_back(cpfd);
                polled_clients.push_back(c.get());
            }

            struct timespec ts{};
            struct timespec* tsp = nullptr;
            if (timeout_us >= 0) {
                ts.tv_sec = static_cast<time_t>(timeout_us / 1000000LL);
                ts.tv_nsec = static_cast<long>((timeout_us % 1000000LL) * 1000LL);
                tsp = &ts;
            }
            const int prc = ::ppoll(pfds.data(), static_cast<nfds_t>(pfds.size()), tsp, nullptr);
            if (prc <= 0) return;

            if (pfds[0].revents & POLLIN) {
                for (;;) {
                    int cfd = ::accept(srv_fd, nullptr, nullptr);
                    if (cfd < 0) {
                        if (errno == EINTR) continue;
                        break;
                    }
                    int out_fd = ::dup(cfd);
                    FILE* out_fp = (out_fd >= 0) ? ::fdopen(out_fd, "w") : nullptr;
                    if (!out_fp) {
                        if (out_fd >= 0) ::close(out_fd);
                        ::close(cfd);
                        continue;
                    }
                    auto c = std::make_unique<ClientConnState>();
                    c->id = next_client_id++;
                    c->fd = cfd;
                    c->out_fp = out_fp;
                    c->use_hybrid_suffix = default_hybrid_suffix;
                    c->sampling_cfg = init_sampling;
                    clients.push_back(std::move(c));
                    // Check if another pending connection is already waiting without blocking
                    struct pollfd again{};
                    again.fd = srv_fd;
                    again.events = POLLIN;
                    if (::poll(&again, 1, 0) <= 0 || !(again.revents & POLLIN)) break;
                }
            }

            char tmp[16384];
            for (size_t i = 0; i < polled_clients.size() && (i + 1) < pfds.size(); ++i) {
                auto& c = *polled_clients[i];
                if (c.closed) continue;
                const short rev = pfds[i + 1].revents;
                if (!(rev & (POLLIN | POLLERR | POLLHUP
#ifdef POLLRDHUP
                    | POLLRDHUP
#endif
                    ))) {
                    continue;
                }
                const bool is_active = (c.id == active_gpu_client_id);
                if (rev & (POLLERR | POLLHUP
#ifdef POLLRDHUP
                    | POLLRDHUP
#endif
                    )) {
                    if (is_active) c.peer_disconnected = true;
                }
                bool eof_or_err = false;
                if (rev & POLLIN) {
                    for (;;) {
                        const ssize_t n = ::recv(c.fd, tmp, sizeof(tmp), MSG_DONTWAIT);
                        if (n > 0) {
                            if (c.rx_buf.size() + static_cast<size_t>(n) > kMaxClientRxLineBytes) {
                                if (!is_active) {
                                    std::fprintf(c.out_fp, "ERR line_too_long\n");
                                    std::fflush(c.out_fp);
                                }
                                eof_or_err = true;
                                break;
                            }
                            c.rx_buf.append(tmp, static_cast<size_t>(n));
                            size_t nl = 0;
                            while ((nl = c.rx_buf.find('\n')) != std::string::npos) {
                                size_t end = nl;
                                if (end > 0 && c.rx_buf[end - 1] == '\r') --end;
                                std::string one_line = c.rx_buf.substr(0, end);
                                c.rx_buf.erase(0, nl + 1);
                                if (!is_active && active_gpu_client_id != 0 &&
                                    c.queued_cmds == 0 && is_immediate_control_command(one_line)) {
                                    bool req_sd = false;
                                    const bool keep = handle_command_line(
                                        engine, shared_state, c, max_seq_len, one_line, c.out_fp,
                                        /*is_uds=*/true, &req_sd, /*in_flight_gpu=*/true);
                                    if (req_sd) shutdown = true;
                                    if (!keep) {
                                        close_client_conn(c);
                                        break;
                                    }
                                } else {
                                    c.queued_cmds++;
                                    cmd_queue.emplace_back(c.id, std::move(one_line));
                                }
                            }
                            if (c.closed) break;
                        } else if (n == 0) {
                            eof_or_err = true;
                            break;
                        } else {
                            if (errno == EINTR) continue;
                            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                            eof_or_err = true;
                            break;
                        }
                    }
                }
                if (eof_or_err || (rev & (POLLERR | POLLHUP
#ifdef POLLRDHUP
                    | POLLRDHUP
#endif
                    ))) {
                    if (is_active) {
                        c.peer_disconnected = true;
                    } else if (!c.closed) {
                        close_client_conn(c);
                    }
                }
            }

            if (active_gpu_client_id == 0) {
                clients.erase(
                    std::remove_if(clients.begin(), clients.end(),
                        [](const std::unique_ptr<ClientConnState>& c) { return !c || c->closed; }),
                    clients.end());
            }
        };

        while (!shutdown) {
            poll_and_drain(cmd_queue.empty() ? -1 : 0);
            if (cmd_queue.empty()) continue;

            auto item = std::move(cmd_queue.front());
            cmd_queue.pop_front();
            ClientConnState* c = find_client(clients, item.first);
            if (!c) continue;
            c->queued_cmds = std::max<int32_t>(0, c->queued_cmds - 1);
            active_gpu_client_id = c->id;
            PumpFn pump_fn = [&](int64_t wait_us) -> bool {
                poll_and_drain(wait_us);
                return !shutdown && !c->closed && !c->peer_disconnected && !is_client_disconnected(c->out_fp);
            };
            bool req_shutdown = false;
            const bool keep_open = handle_command_line(
                engine, shared_state, *c, max_seq_len, item.second, c->out_fp,
                /*is_uds=*/true, &req_shutdown, /*in_flight_gpu=*/false, pump_fn);
            active_gpu_client_id = 0;
            if (!keep_open || c->peer_disconnected) {
                close_client_conn(*c);
            }
            clients.erase(
                std::remove_if(clients.begin(), clients.end(),
                    [](const std::unique_ptr<ClientConnState>& p) { return !p || p->closed; }),
                clients.end());
            if (req_shutdown) {
                shutdown = true;
            }
        }
        for (auto& c : clients) {
            if (c) close_client_conn(*c);
        }
        if (shared_state.prefill_chunk_ev) {
            (void)hipSetDevice(device_id);
            (void)hipEventDestroy(shared_state.prefill_chunk_ev);
            shared_state.prefill_chunk_ev = nullptr;
        }
        ::close(srv_fd);
        ::unlink(unix_sock_path.c_str());
        return 0;
    }

    std::printf("READY max_seq_len=%d device=%d\n", max_seq_len, device_id);
    std::fflush(stdout);

    ClientConnState stdio_client;
    stdio_client.out_fp = stdout;
    stdio_client.use_hybrid_suffix = default_hybrid_suffix;
    stdio_client.sampling_cfg = init_sampling;
    std::string line;
    while (std::getline(std::cin, line)) {
        bool req_shutdown = false;
        if (!handle_command_line(engine, shared_state, stdio_client, max_seq_len, line, stdout, /*is_uds=*/false, &req_shutdown)) {
            break;
        }
    }

    if (shared_state.prefill_chunk_ev) {
        (void)hipSetDevice(device_id);
        (void)hipEventDestroy(shared_state.prefill_chunk_ev);
        shared_state.prefill_chunk_ev = nullptr;
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "ERR fatal: %s\n", e.what());
    return 1;
}
