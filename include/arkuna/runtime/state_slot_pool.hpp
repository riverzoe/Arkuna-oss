#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>
#include <hip/hip_runtime.h>

#include "arkuna/kernels/common.hpp"

namespace arkuna {
namespace runtime {

/**
 * @brief Model-agnostic Tier-2 Pinned Host RAM state slot metadata & LRU budget manager.
 *
 * Manages:
 * - `ARKUNA_MAX_PINNED_SLOT_MB` budget enforcement with 3-pass LRU eviction
 *   (Pass 0 protects slot 0, VRAM-resident slot, and last restored slot;
 *    Pass 1 protects slot 0; Pass 2 evicts any slot != protected_slot).
 * - OOM-retry `hipHostMallocNonCoherent` allocation wrapper.
 * - 0 ms VRAM-residency fast-path tracking for both `save_state_slot` and `restore_state_slot`.
 * - Geometric power-of-2 capacity planning (16K-row minimum step).
 * - Monotonic `(pos, epoch)` ancestor chain tracking for delta-D2H transfers & dead-epoch pruning.
 */
template <int32_t MaxSlots = 8>
class PinnedStateSlotPool {
public:
    struct SlotEntry {
        int32_t pos = 0;
        bool valid = false;
        uint64_t last_used = 0;
        size_t pinned_bytes = 0;
        std::vector<std::pair<int32_t, uint64_t>> ancestors;
    };

    void configure_from_env(const char* owner_tag) noexcept {
        owner_tag_ = (owner_tag && owner_tag[0] != '\0') ? owner_tag : "StateSlotPool";
        const char* env_mb = std::getenv("ARKUNA_MAX_PINNED_SLOT_MB");
        if (env_mb && env_mb[0] != '\0') {
            const long long mb = std::atoll(env_mb);
            if (mb <= 0) {
                max_pinned_bytes_ = 0;
            } else {
                max_pinned_bytes_ = static_cast<size_t>(mb) * 1024ULL * 1024ULL;
            }
        } else {
            max_pinned_bytes_ = 4096ULL * 1024ULL * 1024ULL;
        }
    }

    void set_max_pinned_bytes(size_t bytes) noexcept { max_pinned_bytes_ = bytes; }
    size_t max_pinned_bytes() const noexcept { return max_pinned_bytes_; }
    size_t total_pinned_bytes() const noexcept { return total_pinned_bytes_; }

    size_t slot_pinned_bytes(int32_t slot) const noexcept {
        if (slot < 0 || slot >= MaxSlots) return 0;
        return slots_[slot].pinned_bytes;
    }

    int32_t slot_pos(int32_t slot) const noexcept {
        if (slot < 0 || slot >= MaxSlots || !slots_[slot].valid) return 0;
        return slots_[slot].pos;
    }

    int32_t vram_slot() const noexcept { return vram_slot_; }
    int32_t vram_pos() const noexcept { return vram_pos_; }
    int32_t last_restored_slot() const noexcept { return last_restored_slot_; }
    size_t vram_ancestor_count() const noexcept { return vram_ancestors_.size(); }

    static size_t geometric_capacity(
        size_t cur_cap,
        size_t req_rows,
        size_t max_rows,
        size_t min_step = 16384) noexcept
    {
        if (req_rows == 0 || max_rows == 0) return 0;
        size_t cap = std::max<size_t>(min_step, cur_cap ? (cur_cap * 2) : min_step);
        while (cap < req_rows && cap < max_rows) {
            if (cap > max_rows / 2) {
                cap = max_rows;
                break;
            }
            cap *= 2;
        }
        return std::min<size_t>(cap, max_rows);
    }

    int32_t select_lru_victim(int32_t protected_slot) const noexcept {
        int32_t victim = -1;
        for (int pass = 0; pass < 3 && victim < 0; ++pass) {
            uint64_t oldest = UINT64_MAX;
            for (int32_t v = 0; v < MaxSlots; ++v) {
                if (v == protected_slot) continue;
                if (pass == 0 && (v == 0 || v == vram_slot_ || v == last_restored_slot_)) continue;
                if (pass == 1 && v == 0) continue;
                if (slots_[v].pinned_bytes == 0) continue;
                if (slots_[v].last_used < oldest) {
                    oldest = slots_[v].last_used;
                    victim = v;
                }
            }
        }
        return victim;
    }

    template <typename EvictFn>
    void ensure_budget(int32_t protected_slot, size_t extra_bytes, EvictFn&& evict_slot) {
        if (max_pinned_bytes_ == 0) return;
        while (total_pinned_bytes_ + extra_bytes > max_pinned_bytes_) {
            const int32_t victim = select_lru_victim(protected_slot);
            if (victim < 0) break;
            std::fprintf(stderr,
                         "[%s] Pinned slot RAM budget (%.1f MiB): evicting LRU slot %d (pos=%d)\n",
                         owner_tag_,
                         static_cast<double>(max_pinned_bytes_) / (1024.0 * 1024.0),
                         victim, slots_[victim].pos);
            evict_slot(victim);
            on_slot_freed(victim);
        }
    }

    void charge_bytes(int32_t slot, size_t bytes) noexcept {
        if (slot < 0 || slot >= MaxSlots || bytes == 0) return;
        slots_[slot].pinned_bytes += bytes;
        total_pinned_bytes_ += bytes;
    }

    void release_bytes(int32_t slot, size_t bytes) noexcept {
        if (slot < 0 || slot >= MaxSlots || bytes == 0) return;
        const size_t dec = std::min<size_t>(bytes, slots_[slot].pinned_bytes);
        slots_[slot].pinned_bytes -= dec;
        total_pinned_bytes_ = (dec <= total_pinned_bytes_) ? (total_pinned_bytes_ - dec) : 0;
    }

    void on_slot_freed(int32_t slot) noexcept {
        if (slot < 0 || slot >= MaxSlots) return;
        const size_t rem = slots_[slot].pinned_bytes;
        total_pinned_bytes_ = (rem <= total_pinned_bytes_) ? (total_pinned_bytes_ - rem) : 0;
        slots_[slot] = SlotEntry{};
        if (vram_slot_ == slot) {
            vram_slot_ = -1;
            vram_pos_ = -1;
        }
        if (last_restored_slot_ == slot) {
            last_restored_slot_ = -1;
        }
    }

    template <typename T, typename EvictFn>
    void alloc_pinned_nc(int32_t slot, T*& ptr, size_t elems, EvictFn&& evict_slot) {
        const size_t nbytes = elems * sizeof(T);
        if (nbytes == 0) {
            ptr = nullptr;
            return;
        }
        ensure_budget(slot, nbytes, evict_slot);
        hipError_t err = hipHostMalloc(
            reinterpret_cast<void**>(&ptr), nbytes, hipHostMallocNonCoherent);
        if (err == hipErrorOutOfMemory) {
            for (int32_t v = MaxSlots - 1; v >= 0; --v) {
                if (v != slot && slots_[v].pinned_bytes > 0) {
                    evict_slot(v);
                    on_slot_freed(v);
                }
            }
            err = hipHostMalloc(
                reinterpret_cast<void**>(&ptr), nbytes, hipHostMallocNonCoherent);
        }
        ARKUNA_HIP_CHECK(err);
        charge_bytes(slot, nbytes);
    }

    template <typename T>
    void free_pinned_buf(int32_t slot, T*& ptr, size_t elems) noexcept {
        if (ptr != nullptr) {
            (void)hipHostFree(ptr);
            ptr = nullptr;
            release_bytes(slot, elems * sizeof(T));
        }
    }

    bool is_save_noop(int32_t slot, int32_t pos) noexcept {
        if (slot < 0 || slot >= MaxSlots) return false;
        if (vram_slot_ == slot && vram_pos_ == pos &&
            slots_[slot].valid && slots_[slot].pos == pos) {
            slots_[slot].last_used = ++lru_clock_;
            return true;
        }
        return false;
    }

    void touch_slot(int32_t slot) noexcept {
        if (slot < 0 || slot >= MaxSlots) return;
        slots_[slot].last_used = ++lru_clock_;
    }

    size_t compute_ancestor_reuse_rows(
        int32_t slot,
        size_t target_rows,
        bool capacity_grew) const noexcept
    {
        if (capacity_grew || target_rows == 0 || slot < 0 || slot >= MaxSlots) return 0;
        size_t reuse_rows = 0;
        for (const auto& anc : slots_[slot].ancestors) {
            if (anc.first <= 0 || static_cast<size_t>(anc.first) > target_rows) continue;
            for (const auto& vanc : vram_ancestors_) {
                if (vanc.first == anc.first && vanc.second == anc.second) {
                    reuse_rows = std::max<size_t>(reuse_rows, static_cast<size_t>(anc.first));
                    break;
                }
            }
        }
        return reuse_rows;
    }

    void commit_save(int32_t slot, int32_t pos, bool mark_last_restored = false) {
        if (slot < 0 || slot >= MaxSlots) return;
        slots_[slot].pos = pos;
        slots_[slot].valid = true;
        slots_[slot].last_used = ++lru_clock_;

        while (!vram_ancestors_.empty() && vram_ancestors_.back().first >= pos) {
            vram_ancestors_.pop_back();
        }
        const uint64_t new_ep = next_epoch_++;
        vram_ancestors_.emplace_back(pos, new_ep);
        slots_[slot].ancestors = vram_ancestors_;

        if (vram_ancestors_.size() > static_cast<size_t>(MaxSlots) * 2) {
            auto is_live_tip = [&](uint64_t ep) -> bool {
                if (ep == new_ep) return true;
                for (int32_t i = 0; i < MaxSlots; ++i) {
                    if (slots_[i].valid && slots_[i].pos > 0 && !slots_[i].ancestors.empty() &&
                        slots_[i].ancestors.back().second == ep) {
                        return true;
                    }
                }
                return false;
            };
            std::vector<std::pair<int32_t, uint64_t>> pruned;
            pruned.reserve(MaxSlots);
            for (const auto& entry : vram_ancestors_) {
                if (is_live_tip(entry.second)) pruned.push_back(entry);
            }
            vram_ancestors_.swap(pruned);
            slots_[slot].ancestors = vram_ancestors_;
        }

        vram_slot_ = slot;
        vram_pos_ = pos;
        if (mark_last_restored) {
            last_restored_slot_ = slot;
        }
    }

    bool begin_restore(int32_t slot, int32_t& out_pos, bool& out_vram_hit) noexcept {
        if (slot < 0 || slot >= MaxSlots || !slots_[slot].valid || slots_[slot].pos <= 0) {
            return false;
        }
        out_pos = slots_[slot].pos;
        slots_[slot].last_used = ++lru_clock_;
        last_restored_slot_ = slot;
        out_vram_hit = (vram_slot_ == slot && vram_pos_ == out_pos);
        return true;
    }

    void finish_restore(int32_t slot, int32_t pos) {
        if (slot < 0 || slot >= MaxSlots) return;
        vram_slot_ = slot;
        vram_pos_ = pos;
        vram_ancestors_ = slots_[slot].ancestors;
    }

    void note_vram_write(int32_t write_pos) noexcept {
        vram_slot_ = -1;
        vram_pos_ = -1;
        const int32_t safe_pos = std::max<int32_t>(0, write_pos);
        while (!vram_ancestors_.empty() && vram_ancestors_.back().first > safe_pos) {
            vram_ancestors_.pop_back();
        }
    }

    void reset_vram_tracking() noexcept {
        vram_slot_ = -1;
        vram_pos_ = -1;
        last_restored_slot_ = -1;
        vram_ancestors_.clear();
    }

    void clear_logical_slots() noexcept {
        for (int32_t s = 0; s < MaxSlots; ++s) {
            slots_[s].pos = 0;
            slots_[s].valid = false;
            slots_[s].ancestors.clear();
        }
        reset_vram_tracking();
    }

private:
    std::array<SlotEntry, MaxSlots> slots_{};
    size_t total_pinned_bytes_ = 0;
    size_t max_pinned_bytes_ = 4096ULL * 1024ULL * 1024ULL;
    uint64_t lru_clock_ = 0;
    uint64_t next_epoch_ = 1;
    int32_t vram_slot_ = -1;
    int32_t vram_pos_ = -1;
    int32_t last_restored_slot_ = -1;
    std::vector<std::pair<int32_t, uint64_t>> vram_ancestors_;
    const char* owner_tag_ = "StateSlotPool";
};

} // namespace runtime
} // namespace arkuna
