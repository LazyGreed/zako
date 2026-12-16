#include <cassert>
#include <cstdio>
#include <memory>
#include <vector>

#include "radix_kv_tree.hpp"

using namespace zako_kv;

static std::vector<int64_t> make_pages(const std::vector<int64_t>& seeds, int pg_tok = 4) {
    std::vector<int64_t> out;
    for (int64_t s : seeds) {
        for (int i = 0; i < pg_tok; ++i) out.push_back(s * 100 + i);
    }
    return out;
}

int main() {
    PagedKvPool pool;
    pool.init(/*page_tokens=*/4, /*max_slots=*/4, /*max_logical_pages=*/16, /*vram_pages=*/8, /*slab_pages=*/0, /*bytes=*/1024);
    RadixKvTree tree(/*page_tokens=*/4);
    pool.set_evict_callback([&](int32_t need) { return tree.evict_lru_leaves(pool, need); });

    // 1. Insert 4 pages [A, B, C, D] with GDN checkpoint at 2 pages (8 toks) and 4 pages (16 toks).
    assert(pool.ensure_slot_pages(0, 16));
    auto p1 = make_pages({1, 2, 3, 4});
    auto ckpt2 = std::make_shared<RadixGdnCheckpoint>();
    ckpt2->pos = 8; ckpt2->bytes = 1000;
    auto ckpt4 = std::make_shared<RadixGdnCheckpoint>();
    ckpt4->pos = 16; ckpt4->bytes = 1000;

    std::vector<int32_t> pages0 = pool.slot_pages(0);
    assert(tree.insert_prefix(pool, std::vector<int64_t>(p1.begin(), p1.begin() + 8),
                              std::vector<int32_t>(pages0.begin(), pages0.begin() + 2), ckpt2) == 2);
    assert(tree.insert_prefix(pool, p1, pages0, ckpt4) == 2);
    assert(tree.cached_pages() == 4);
    assert(tree.gdn_ckpt_count() == 2);

    // Release slot 0: pages must STAY alive in VRAM (refcount == 1 held by radix tree)!
    pool.release_slot(0);
    assert(pool.vram_free_count() == 4);
    for (int32_t p : pages0) assert(pool.page_refcount(p) == 1U);

    // 2. Branching prompt [A, B, E, F]: should match 2 pages [A, B] + ckpt2 (zero-copy attach)!
    auto p2 = make_pages({1, 2, 5, 6});
    auto m2 = tree.match_prefix(p2);
    assert(m2.matched_pages == 2);
    assert(m2.ckpt_pages == 2);
    assert(m2.gdn_ckpt == ckpt2);
    for (int i = 0; i < m2.ckpt_pages; ++i) {
        assert(pool.attach_phys_page(1, i, m2.phys_pages[i]));
        assert(pool.page_refcount(m2.phys_pages[i]) == 2U);
    }
    // Allocate 2 more pages for [E, F] on slot 1, insert branch.
    assert(pool.ensure_slot_pages(1, 16));
    auto ckpt_b = std::make_shared<RadixGdnCheckpoint>();
    ckpt_b->pos = 16; ckpt_b->bytes = 1000;
    assert(tree.insert_prefix(pool, p2, pool.slot_pages(1), ckpt_b) == 2);
    assert(tree.cached_pages() == 6);
    assert(pool.vram_free_count() == 2);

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

    // 5. GDN checkpoint RAM trimming.
    tree.trim_gdn_checkpoints(1000);
    assert(tree.gdn_ckpt_bytes() <= 1000);

    pool.release_slot(1);
    pool.release_slot(2);
    tree.reset(&pool);
    assert(pool.vram_free_count() == 8);
    printf("ALL_RADIX_KV_TREE_TESTS_PASSED!\n");
    return 0;
}
