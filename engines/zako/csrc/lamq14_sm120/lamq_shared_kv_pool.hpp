#pragma once
// Shared dynamic VRAM KV page pool for multi-slot zako-lamq14.
// Pure C++17 (no CUDA dependency) so allocator invariants unit-test directly via g++.

#include <algorithm>
#include <cstdint>
#include <vector>

namespace zako_lamq_kv {

struct SharedKvPagePool {
    static constexpr int kPageShift = 10;                 // 1024 tokens per logical/physical page
    static constexpr int kPageTok   = 1 << kPageShift;    // 1024

    int max_slots     = 0;
    int total_pages   = 0;
    int max_log_pages = 0;

    std::vector<int32_t> free_pages;
    std::vector<std::vector<int32_t>> page_tables; // [slot][log_page] -> phys_page or -1 (UVA spill)
    std::vector<uint8_t> dirty;

    void init(int num_slots, int total_vram_tok, int slot_max_seq) {
        max_slots     = std::max(0, num_slots);
        total_pages   = std::max(0, total_vram_tok >> kPageShift);
        max_log_pages = std::max(0, (slot_max_seq + kPageTok - 1) >> kPageShift);

        free_pages.resize((size_t)total_pages);
        for (int p = 0; p < total_pages; ++p) {
            // LIFO stack: pop yields 0, 1, 2, ... first for clean sequential placement.
            free_pages[(size_t)p] = total_pages - 1 - p;
        }
        page_tables.assign((size_t)max_slots, std::vector<int32_t>((size_t)max_log_pages, -1));
        dirty.assign((size_t)max_slots, 1u);
    }

    int free_count() const { return (int)free_pages.size(); }

    int allocated_for_slot(int slot) const {
        if (slot < 0 || slot >= max_slots) return 0;
        int n = 0;
        for (int32_t p : page_tables[(size_t)slot]) {
            if (p >= 0) ++n;
        }
        return n;
    }

    // Ensure logical pages covering [start_pos, end_pos) are mapped when free VRAM pages exist.
    // Returns number of newly allocated physical pages; unmapped pages remain -1 (spill to UVA).
    int ensure_range(int slot, int start_pos, int end_pos) {
        if (slot < 0 || slot >= max_slots || end_pos <= start_pos || max_log_pages <= 0) return 0;
        int lp0 = std::max(0, start_pos >> kPageShift);
        int lp1 = std::min(max_log_pages - 1, (end_pos - 1) >> kPageShift);
        int added = 0;
        auto& tbl = page_tables[(size_t)slot];
        for (int lp = lp0; lp <= lp1; ++lp) {
            if (tbl[(size_t)lp] >= 0) continue;
            if (free_pages.empty()) break; // Clean spill to pinned host UVA
            int32_t pp = free_pages.back();
            free_pages.pop_back();
            tbl[(size_t)lp] = pp;
            dirty[(size_t)slot] = 1u;
            ++added;
        }
        return added;
    }

    // Release all VRAM pages held by `slot` back to the global free list.
    int release_slot(int slot) {
        if (slot < 0 || slot >= max_slots) return 0;
        int freed = 0;
        auto& tbl = page_tables[(size_t)slot];
        for (int32_t& pp : tbl) {
            if (pp >= 0) {
                free_pages.push_back(pp);
                pp = -1;
                ++freed;
            }
        }
        if (freed > 0) dirty[(size_t)slot] = 1u;
        return freed;
    }

    bool consume_dirty(int slot) {
        if (slot < 0 || slot >= max_slots) return false;
        bool d = (dirty[(size_t)slot] != 0u);
        dirty[(size_t)slot] = 0u;
        return d;
    }
};

} // namespace zako_lamq_kv
