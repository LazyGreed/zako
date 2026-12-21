#include <cassert>
#include <cstdio>
#include <set>
#include "../lamq14_sm120/lamq_shared_kv_pool.hpp"

int main() {
    using zako_lamq_kv::SharedKvPagePool;
    SharedKvPagePool pool;
    // FTC config: 8 slots, 131072 total VRAM tokens (128 pages x 1024 tok), 131072 max_seq
    pool.init(8, 131072, 131072);
    assert(pool.total_pages == 128);
    assert(pool.max_log_pages == 128);
    assert(pool.free_count() == 128);

    // 1) Solo session gets full 131072 tokens (128 pages) in pure VRAM
    int added = pool.ensure_range(0, 0, 131072);
    assert(added == 128);
    assert(pool.free_count() == 0);
    assert(pool.allocated_for_slot(0) == 128);

    // 2) Second slot cleanly spills (-1) when pool is full without double-alloc or crash
    assert(pool.ensure_range(1, 0, 4096) == 0);
    assert(pool.page_tables[1][0] == -1);
    assert(pool.free_count() == 0);

    // 3) Releasing slot 0 conserves all 128 pages
    assert(pool.release_slot(0) == 128);
    assert(pool.free_count() == 128);
    assert(pool.allocated_for_slot(0) == 0);
    assert(pool.consume_dirty(0) == true);
    assert(pool.consume_dirty(0) == false);

    // 4) Asymmetric 1+3 coding workload: 100K + 3x4K = 112 pages, 0 spill
    assert(pool.ensure_range(0, 0, 100 * 1024) == 100);
    assert(pool.ensure_range(1, 0, 4 * 1024) == 4);
    assert(pool.ensure_range(2, 0, 4 * 1024) == 4);
    assert(pool.ensure_range(3, 0, 4 * 1024) == 4);
    assert(pool.free_count() == 16);

    // Verify zero duplicate physical page assignments across all slots
    std::set<int32_t> seen;
    for (int s = 0; s < 8; ++s) {
        for (int32_t pp : pool.page_tables[s]) {
            if (pp >= 0) assert(seen.insert(pp).second);
        }
    }
    assert((int)seen.size() == 112);

    // 5) Full release restores exact conservation
    for (int s = 0; s < 8; ++s) pool.release_slot(s);
    assert(pool.free_count() == 128);

    // 6) OOB logical positions rejected safely
    assert(pool.ensure_range(0, 0, 500000) == 128);
    assert(pool.ensure_range(-1, 0, 1024) == 0);
    assert(pool.ensure_range(99, 0, 1024) == 0);

    std::printf("PASS: test_lamq_shared_kv_pool (6/6 invariants)\n");
    return 0;
}
