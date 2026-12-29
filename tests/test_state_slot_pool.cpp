#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "arkuna/runtime/state_slot_pool.hpp"

int main() {
    using Pool = arkuna::runtime::PinnedStateSlotPool<8>;

    // Test 1: 3-pass LRU eviction (slot 0, vram_slot, last_restored_slot protection)
    {
        Pool p;
        p.set_max_pinned_bytes(300);
        std::vector<int32_t> evicted;
        auto evict_fn = [&](int32_t s) { evicted.push_back(s); };

        p.charge_bytes(0, 100); p.commit_save(0, 100); // slot 0 (oldest, base protected)
        p.charge_bytes(1, 100); p.commit_save(1, 200); // slot 1 (unprotected oldest)
        p.charge_bytes(2, 100); p.commit_save(2, 300, /*mark_last_restored=*/true); // vram + last_restored
        assert(p.total_pinned_bytes() == 300);

        // Pass 0 must evict slot 1 (not slot 0 or slot 2)
        p.ensure_budget(3, 100, evict_fn);
        assert(evicted.size() == 1 && evicted[0] == 1);
        assert(p.total_pinned_bytes() == 200);

        // Allocate slot 3 (now 300 total) and mark slot 2 as last_restored via restore
        p.charge_bytes(3, 100); p.commit_save(3, 400);
        int32_t rpos = 0; bool vhit = false;
        assert(p.begin_restore(2, rpos, vhit) && rpos == 300 && !vhit);
        p.finish_restore(2, rpos);
        // Pass 0 skips slot 0 and slot 2 (vram+last_restored), evicts slot 3
        p.ensure_budget(4, 100, evict_fn);
        assert(evicted.size() == 2 && evicted[1] == 3);

        // Now only slot 0 and slot 2 remain; requesting 200 must evict slot 2 (Pass 1) then protect slot 0
        p.ensure_budget(4, 200, evict_fn);
        assert(evicted.size() == 3 && evicted[2] == 2);
        assert(p.total_pinned_bytes() == 100);

        // Requesting 250 must fall through to Pass 2 and evict slot 0
        p.ensure_budget(4, 250, evict_fn);
        assert(evicted.size() == 4 && evicted[3] == 0);
        assert(p.total_pinned_bytes() == 0);
        std::printf("[state_slot_pool] PASS Test 1: 3-pass LRU eviction\n");
    }

    // Test 2: Monotonic ancestor delta-D2H reuse across /tree fork
    {
        Pool p;
        p.commit_save(1, 512);
        p.note_vram_write(512);
        assert(p.compute_ancestor_reuse_rows(2, 1024, false) == 0);
        p.commit_save(2, 1024);

        // Linear extension of slot 2 -> reuses 1024
        p.note_vram_write(1024);
        assert(p.compute_ancestor_reuse_rows(2, 1536, false) == 1024);
        p.commit_save(2, 1536);

        // Capacity growth forces full transfer (reuse=0)
        assert(p.compute_ancestor_reuse_rows(2, 17000, true) == 0);

        // Divergent /tree fork from slot 1 @ 512 -> overwriting slot 2 @ 900 must reuse 512, NOT 1024!
        int32_t rpos = 0; bool vhit = false;
        assert(p.begin_restore(1, rpos, vhit) && rpos == 512 && !vhit);
        p.finish_restore(1, rpos);
        p.note_vram_write(512);
        assert(p.compute_ancestor_reuse_rows(2, 900, false) == 512);
        p.commit_save(2, 900);
        std::printf("[state_slot_pool] PASS Test 2: monotonic ancestor delta-D2H fork\n");
    }

    // Test 3: Dead-epoch pruning after 25 sequential saves into slot 1
    {
        Pool p;
        for (int i = 1; i <= 25; ++i) {
            p.note_vram_write((i - 1) * 64);
            p.commit_save(1, i * 64);
            if (i == 17) {
                // Pruning triggers at > MaxSlots * 2 (16), collapsing all dead epochs to the single live tip
                assert(p.vram_ancestor_count() == 1);
            }
        }
        assert(p.vram_ancestor_count() <= 16);
        std::printf("[state_slot_pool] PASS Test 3: dead-epoch pruning (count=%zu)\n",
                    p.vram_ancestor_count());
    }

    // Test 4: is_save_noop, begin_restore VRAM-hit fast path, and note_vram_write invalidation
    {
        Pool p;
        p.commit_save(2, 128);
        assert(p.is_save_noop(2, 128));
        assert(!p.is_save_noop(2, 129));
        int32_t rpos = 0; bool vhit = false;
        assert(p.begin_restore(2, rpos, vhit) && rpos == 128 && vhit);
        p.note_vram_write(128);
        assert(!p.is_save_noop(2, 128));
        assert(p.begin_restore(2, rpos, vhit) && rpos == 128 && !vhit);
        p.finish_restore(2, rpos);
        assert(p.begin_restore(2, rpos, vhit) && rpos == 128 && vhit);
        p.clear_logical_slots();
        assert(p.slot_pos(2) == 0);
        assert(!p.begin_restore(2, rpos, vhit));
        std::printf("[state_slot_pool] PASS Test 4: VRAM residency tracking & invalidation\n");
    }

    // Test 5: geometric_capacity planning
    {
        assert(Pool::geometric_capacity(0, 100, 131072) == 16384);
        assert(Pool::geometric_capacity(16384, 20000, 131072) == 32768);
        assert(Pool::geometric_capacity(65536, 120000, 100000) == 100000);
        std::printf("[state_slot_pool] PASS Test 5: geometric capacity planning\n");
    }

    std::printf("[state_slot_pool] ALL TESTS PASSED!\n");
    return 0;
}
