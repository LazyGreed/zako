#include <cassert>
#include <cinttypes>
#include <cstdio>
#include <unordered_set>
#include <utility>
#include <vector>

#include "kv_page_pool.hpp"
#include "radix_kv_tree.hpp"

using namespace zako_kv;

static std::vector<int64_t> make_pages(const std::vector<int64_t>& seeds, int page_tokens = 4) {
    std::vector<int64_t> out;
    out.reserve(seeds.size() * static_cast<size_t>(page_tokens));
    for (int64_t s : seeds) {
        for (int i = 0; i < page_tokens; ++i) {
            out.push_back(s * 1000 + i);
        }
    }
    return out;
}

static std::vector<uint64_t> expected_chain_hashes(const std::vector<int64_t>& toks, int page_tokens = 4) {
    std::vector<uint64_t> out;
    uint64_t h = RadixKvTree::kFnv1aOffsetBasis;
    const size_t pages = toks.size() / static_cast<size_t>(page_tokens);
    for (size_t p = 0; p < pages; ++p) {
        h = RadixKvTree::hash_page_chain(h, toks.data() + p * static_cast<size_t>(page_tokens), page_tokens);
        out.push_back(h);
    }
    return out;
}

int main() {
    PagedKvPool pool;
    // 4 tokens/page, 4 slots, 8 VRAM pages, 0 host expansion.
    pool.init(4, 4, 8, 8, 16, 1024, nullptr);
    RadixKvTree tree(4);
    tree.set_delta_tracking(true);

    std::vector<std::pair<bool, uint64_t>> cb_events;
    std::unordered_set<uint64_t> cb_resident;
    tree.set_delta_callback([&](bool is_insert, uint64_t h) {
        cb_events.emplace_back(is_insert, h);
        if (is_insert) cb_resident.insert(h);
        else cb_resident.erase(h);
    });

    pool.set_evict_callback([&](int32_t min_pages) {
        return tree.evict_lru_leaves(pool, min_pages);
    });

    // 0. Verify hash_single_page == hash_page_chain(offset_basis, ...)
    auto p1 = make_pages({1, 2, 3, 4});
    auto h1 = expected_chain_hashes(p1, 4);
    assert(h1.size() == 4);
    assert(h1[0] == RadixKvTree::hash_single_page(p1.data(), 4));

    // 1. Insert 4-page prompt [A, B, C, D] with checkpoints at 2 pages and 4 pages.
    assert(pool.ensure_slot_pages(0, 16));
    auto pages0 = pool.slot_pages(0);
    auto ckpt2 = std::make_shared<RadixGdnCheckpoint>();
    ckpt2->pos = 8; ckpt2->bytes = 1000;
    auto ckpt4 = std::make_shared<RadixGdnCheckpoint>();
    ckpt4->pos = 16; ckpt4->bytes = 1000;
    assert(tree.insert_prefix(pool, std::vector<int64_t>(p1.begin(), p1.begin() + 8),
                              std::vector<int32_t>(pages0.begin(), pages0.begin() + 2), ckpt2) == 2);
    assert(tree.insert_prefix(pool, p1, pages0, ckpt4) == 2);
    assert(tree.cached_pages() == 4);
    assert(tree.gdn_ckpt_count() == 2);

    // Check delta batch for [A, B, C, D] inserts
    std::vector<std::pair<bool, uint64_t>> drained;
    bool cleared = false;
    assert(tree.has_pending_deltas());
    assert(tree.drain_deltas(drained, cleared));
    assert(!cleared);
    assert(drained.size() == 4);
    for (size_t i = 0; i < 4; ++i) {
        assert(drained[i].first == true);
        assert(drained[i].second == h1[i]);
    }
    assert(!tree.has_pending_deltas());
    assert(cb_resident.size() == 4);

    // Release slot 0: pages must STAY alive in VRAM (refcount == 1 held by radix tree)!
    pool.release_slot(0);
    assert(pool.vram_free_count() == 4);
    for (int32_t p : pages0) assert(pool.page_refcount(p) == 1U);

    // 2. Branching prompt [A, B, E, F]: should match 2 pages [A, B] + ckpt2 (zero-copy attach)!
    auto p2 = make_pages({1, 2, 5, 6});
    auto h2 = expected_chain_hashes(p2, 4);
    assert(h2[0] == h1[0] && h2[1] == h1[1]);
    assert(h2[2] != h1[2] && h2[3] != h1[3]);

    auto m2 = tree.match_prefix(p2);
    assert(m2.matched_pages == 2);
    assert(m2.ckpt_pages == 2);
    assert(m2.gdn_ckpt == ckpt2);
    for (int i = 0; i < m2.ckpt_pages; ++i) {
        assert(pool.attach_phys_page(1, i, m2.phys_pages[i]));
        assert(pool.page_refcount(m2.phys_pages[i]) == 2U);
    }
    // Allocate 2 more pages for [E, F] on slot 1, insert branch (triggers node split on [A, B] / [C, D]).
    assert(pool.ensure_slot_pages(1, 16));
    auto ckpt_b = std::make_shared<RadixGdnCheckpoint>();
    ckpt_b->pos = 16; ckpt_b->bytes = 1000;
    assert(tree.insert_prefix(pool, p2, pool.slot_pages(1), ckpt_b) == 2);
    assert(tree.cached_pages() == 6);
    assert(pool.vram_free_count() == 2);

    // Only the 2 new pages [E, F] must appear in deltas (split must NOT emit spurious events!)
    assert(tree.drain_deltas(drained, cleared));
    assert(!cleared);
    assert(drained.size() == 2);
    assert(drained[0].first == true && drained[0].second == h2[2]);
    assert(drained[1].first == true && drained[1].second == h2[3]);
    assert(cb_resident.size() == 6);

    // 3. COW write protection on shared page 0 of slot 1: must NOT mutate radix page!
    int32_t orig_p0 = pool.slot_pages(1)[0];
    int copy_calls = 0;
    int32_t new_p0 = pool.prepare_write_page(1, 0, [&](int32_t dst, int32_t src) {
        assert(src == orig_p0 && dst != src);
        ++copy_calls;
    });
    assert(new_p0 >= 0 && new_p0 != orig_p0 && copy_calls == 1);
    assert(pool.page_refcount(orig_p0) == 1U); // Still pinned in radix tree!

    // 4. Exhaust VRAM free pages (1 left) -> allocate 3 pages for slot 2 -> MUST evict oldest unreferenced leaf [C, D]!
    assert(pool.ensure_slot_pages(2, 12));
    assert(tree.evictions() >= 1);
    // [C, D] was oldest unreferenced leaf; [A, B] had slot 1 pinned on page 1 so [E, F] / [A, B] stayed safe!
    auto m1_after = tree.match_prefix(p1);
    assert(m1_after.matched_pages == 2); // [A, B] survived, [C, D] evicted!

    // Verify eviction deltas match exact hashes of evicted leaf [C, D] (h1[2], h1[3])!
    assert(tree.drain_deltas(drained, cleared));
    assert(!cleared);
    assert(drained.size() == 2);
    assert(drained[0].first == false && drained[0].second == h1[2]);
    assert(drained[1].first == false && drained[1].second == h1[3]);
    assert(cb_resident.count(h1[0]) == 1 && cb_resident.count(h1[1]) == 1);
    assert(cb_resident.count(h1[2]) == 0 && cb_resident.count(h1[3]) == 0);
    assert(cb_resident.count(h2[2]) == 1 && cb_resident.count(h2[3]) == 1);

    // 5. GDN checkpoint RAM trimming.
    tree.trim_gdn_checkpoints(1000);
    assert(tree.gdn_ckpt_bytes() <= 1000);

    // 6. Reset must emit cleared=true in drain_deltas and evict remaining pages in callback.
    pool.release_slot(1);
    pool.release_slot(2);
    tree.reset(&pool);
    assert(pool.vram_free_count() == 8);
    assert(cb_resident.empty());
    assert(tree.drain_deltas(drained, cleared));
    assert(cleared);
    assert(drained.empty());

    // 7. Print 256-token parity reference vector for cross-checking with Python FNV-1a 64-bit
    std::vector<int64_t> parity_toks(512);
    for (int i = 0; i < 512; ++i) parity_toks[i] = static_cast<int64_t>((i * 131 + 17) % 151936);
    uint64_t p0_hash = RadixKvTree::hash_single_page(parity_toks.data(), 256);
    uint64_t p1_hash = RadixKvTree::hash_page_chain(p0_hash, parity_toks.data() + 256, 256);
    printf("PARITY_256_P0=%016" PRIx64 " PARITY_256_P1=%016" PRIx64 "\n", p0_hash, p1_hash);
    // 8. GreedyDual-Size: hot small leaf survives over newer cold larger leaf.
    {
        PagedKvPool p2;
        p2.init(4, 4, 8, 8, 16, 1024, nullptr);
        RadixKvTree t2(4);
        p2.set_evict_callback([&](int32_t min_pages) {
            return t2.evict_lru_leaves(p2, min_pages);
        });
        auto hot_small = make_pages({10});           // 1 page
        auto cold_big  = make_pages({20, 21, 22});   // 3 pages
        assert(p2.ensure_slot_pages(0, 4));
        assert(t2.insert_prefix(p2, hot_small, p2.slot_pages(0)) == 1);
        p2.release_slot(0);
        // Hit hot_small twice so its GD-Size priority >> cold_big
        assert(t2.match_prefix(hot_small).matched_pages == 1);
        assert(t2.match_prefix(hot_small).matched_pages == 1);

        assert(p2.ensure_slot_pages(1, 12));
        assert(t2.insert_prefix(p2, cold_big, p2.slot_pages(1)) == 3);
        p2.release_slot(1);

        // Allocate 6 pages -> must evict cold_big (newer, larger, cold) and preserve hot_small!
        assert(p2.ensure_slot_pages(2, 24));
        assert(t2.match_prefix(hot_small).matched_pages == 1);
        assert(t2.match_prefix(cold_big).matched_pages == 0);
        p2.release_slot(2);
    }

    // 9. Fork/end-only GDN checkpoint pruning: linear interior checkpoint pruned before fork/leaf.
    {
        PagedKvPool p3;
        p3.init(4, 4, 8, 8, 16, 1024, nullptr);
        RadixKvTree t3(4);
        auto seq = make_pages({30, 31, 32});
        assert(p3.ensure_slot_pages(0, 12));
        auto pages = p3.slot_pages(0);
        auto ck_lin  = std::make_shared<RadixGdnCheckpoint>(); ck_lin->pos = 4;  ck_lin->bytes = 1000;
        auto ck_leaf = std::make_shared<RadixGdnCheckpoint>(); ck_leaf->pos = 12; ck_leaf->bytes = 1000;
        assert(t3.insert_prefix(p3, std::vector<int64_t>(seq.begin(), seq.begin() + 4),
                                std::vector<int32_t>(pages.begin(), pages.begin() + 1), ck_lin) == 1);
        assert(t3.insert_prefix(p3, seq, pages, ck_leaf) == 2);
        // Touch linear interior node so it has newer last_used than leaf; trim must STILL prune linear first!
        assert(t3.match_prefix(std::vector<int64_t>(seq.begin(), seq.begin() + 4)).ckpt_pages == 1);
        t3.trim_gdn_checkpoints(1000);
        assert(t3.gdn_ckpt_count() == 1);
        assert(t3.match_prefix(seq).ckpt_pages == 3); // leaf checkpoint survived!
        assert(t3.match_prefix(std::vector<int64_t>(seq.begin(), seq.begin() + 4)).ckpt_pages == 0);
        p3.release_slot(0);
    }

    printf("ALL_RADIX_KV_TREE_TESTS_PASSED!\n");
    return 0;
}
