#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace arkuna {
namespace runtime {

/**
 * @brief Lightweight, zero-VRAM Suffix / Prompt Lookup drafter.
 *
 * Searches the recent token history (prompt + generated tokens) from newest to oldest
 * for the longest suffix matching the tail of `history`, and proposes the immediately
 * following tokens as zero-cost speculative draft candidates.
 */
struct SuffixDraftConfig {
    int32_t min_ngram = 5;       // Minimum matching suffix length (avoids free-form false positives on MoE)
    int32_t max_ngram = 6;       // Maximum suffix length to attempt first
    int32_t min_draft = 3;       // Minimum draft tokens required to prefer Suffix over MTP
    int32_t max_draft = 7;       // Maximum draft tokens (<= MAX_DRAFT_D)
    int32_t max_window = 16384;  // Maximum backward search window in tokens
};

/**
 * @brief Find up to `cfg.max_draft` draft tokens from `history` (which must end with `cur_tok`).
 *
 * @param history  Full token sequence up to and including the current token at `pos`.
 * @param out_buf  Output array of size >= cfg.max_draft.
 * @param cfg      Lookup configuration.
 * @return Number of draft tokens written to `out_buf` (0 if no valid match >= min_draft).
 */
inline int32_t find_suffix_draft(
    const std::vector<int32_t>& history,
    int32_t* out_buf,
    const SuffixDraftConfig& cfg = SuffixDraftConfig{})
{
    const int32_t len = static_cast<int32_t>(history.size());
    if (len < cfg.min_ngram + 1 || cfg.max_draft <= 0) {
        return 0;
    }

    const int32_t* h = history.data();
    const int32_t max_n = std::min(cfg.max_ngram, len - 1);
    const int32_t search_start_min = std::max<int32_t>(0, len - 1 - cfg.max_window);

    // Prefer longer n-gram matches first; within a given n, prefer the most recent occurrence.
    for (int32_t n = max_n; n >= cfg.min_ngram; --n) {
        const int32_t tail_start = len - n;
        const int32_t last_tok = h[len - 1];
        const int32_t first_tok = h[tail_start];

        // Candidate match starts at `i`, ends at `i + n - 1`, and has continuation starting at `i + n`.
        // We require `i + n < len` so at least 1 continuation token exists, and in fact
        // `len - (i + n) >= cfg.min_draft` so we have enough tokens to beat MTP.
        const int32_t i_max = len - n - cfg.min_draft;
        const int32_t i_min = search_start_min;
        if (i_max < i_min) {
            continue;
        }

        for (int32_t i = i_max; i >= i_min; --i) {
            // Fast 2-endpoint rejection filter before inner loop
            if (h[i + n - 1] != last_tok || h[i] != first_tok) {
                continue;
            }
            bool match = true;
            for (int32_t k = 1; k < n - 1; ++k) {
                if (h[i + k] != h[tail_start + k]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                const int32_t avail = len - (i + n);
                // MoE-aware adaptive cap: only spend B=8 verify on strong matches (n >= 5)
                const int32_t cap = (n >= 5) ? cfg.max_draft : std::min<int32_t>(cfg.max_draft, 4);
                const int32_t draft_len = std::min(cap, avail);
                for (int32_t d = 0; d < draft_len; ++d) {
                    out_buf[d] = h[i + n + d];
                }
                return draft_len;
            }
        }
    }

    return 0;
}

} // namespace runtime
} // namespace arkuna
