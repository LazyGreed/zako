#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <vector>

#include "../csrc/include/kv_page_pool.hpp"

int main() {
    using namespace zako_kv;

    // 1. Env parser defaults & overrides
    unsetenv("ZAKO_DYNAMIC_KV");
    unsetenv("ZAKO_KV_MIN_WARM_SLABS");
    unsetenv("ZAKO_KV_SHRINK_IDLE_SEC");
    assert(!is_dynamic_kv_enabled());
    assert(dynamic_kv_min_warm_slabs() == 2);
    assert(dynamic_kv_shrink_idle_sec() == 60);

    setenv("ZAKO_DYNAMIC_KV", "1", 1);
    setenv("ZAKO_KV_MIN_WARM_SLABS", "3", 1);
    setenv("ZAKO_KV_SHRINK_IDLE_SEC", "45", 1);
    assert(is_dynamic_kv_enabled());
    assert(dynamic_kv_min_warm_slabs() == 3);
    assert(dynamic_kv_shrink_idle_sec() == 45);
    unsetenv("ZAKO_DYNAMIC_KV");
    unsetenv("ZAKO_KV_MIN_WARM_SLABS");
    unsetenv("ZAKO_KV_SHRINK_IDLE_SEC");

    // 2. Lazy growth, hysteresis, active-page pinning, min_warm_slabs, full shrink, & ID reuse
    PagedKvPool pool;
    pool.mem_guard().configure(/*auto_mode=*/false, /*cap_mib=*/64, /*headroom_mib=*/0);
    pool.set_mem_available_reader([]() -> size_t { return 256ULL * MemAvailableGuard::kMiB; });

    std::unordered_map<int32_t, int32_t> live_slabs;
    int alloc_calls = 0;
    int free_calls = 0;
    constexpr size_t kBytesPerPage = 1ULL * MemAvailableGuard::kMiB; // 4 MiB per 4-page slab

    pool.init(
        /*page_tokens=*/16,
        /*max_slots=*/4,
        /*max_logical_pages_per_slot=*/32,
        /*vram_pages=*/4,
        /*slab_pages=*/4,
        kBytesPerPage,
        [&](int32_t first_phys, int32_t num_pages) -> bool {
            assert(live_slabs.find(first_phys) == live_slabs.end());
            live_slabs[first_phys] = num_pages;
            ++alloc_calls;
            return true;
        });

    pool.set_free_host_slab_callback([&](int32_t first_phys, int32_t num_pages) {
        auto it = live_slabs.find(first_phys);
        assert(it != live_slabs.end() && it->second == num_pages);
        live_slabs.erase(it);
        ++free_calls;
    });

    // Allocate 16 pages across slot 0 (4 VRAM + 3 dynamic slabs of 4 pages = 12 host pages)
    assert(pool.ensure_slot_pages(0, 16 * 16));
    assert(alloc_calls == 3);
    assert(pool.live_dynamic_slabs() == 3);
    assert(pool.host_pages() == 12);
    assert(pool.mem_guard().host_allocated_bytes() == 12ULL * kBytesPerPage);

    // Active pages pinned -> shrink must reclaim 0 even far in the future
    const int64_t far_future = PagedKvPool::steady_now_ns() + 600'000'000'000LL;
    assert(pool.shrink_idle_slabs(far_future, 60'000'000'000LL, 0) == 0);
    assert(free_calls == 0);

    // Release slot 0 -> all 3 dynamic slabs become idle
    pool.release_slot(0);
    assert(pool.host_free_count() == 12);

    // Hysteresis protection: now + 1s < 60s threshold -> 0 reclaimed
    const int64_t too_soon = PagedKvPool::steady_now_ns() + 1'000'000'000LL;
    assert(pool.shrink_idle_slabs(too_soon, 60'000'000'000LL, 0) == 0);
    assert(free_calls == 0);

    // min_warm_slabs=1 -> reclaims 2 slabs (8 pages), preserves 1 warm slab (4 pages)
    const int64_t after_idle = PagedKvPool::steady_now_ns() + 120'000'000'000LL;
    const int32_t reclaimed = pool.shrink_idle_slabs(after_idle, 60'000'000'000LL, /*min_warm_slabs=*/1);
    assert(reclaimed == 8);
    assert(free_calls == 2);
    assert(pool.live_dynamic_slabs() == 1);
    assert(pool.freed_dynamic_slabs() == 2);
    assert(pool.host_pages() == 4);
    assert(pool.host_free_count() == 4);
    assert(pool.mem_guard().host_allocated_bytes() == 4ULL * kBytesPerPage);
    assert(pool.total_slabs_reclaimed() == 2);

    // Re-allocate 16 pages -> must reuse the 2 freed physical page ID ranges without growing max page ID
    assert(pool.ensure_slot_pages(1, 16 * 16));
    assert(alloc_calls == 5);
    assert(pool.live_dynamic_slabs() == 3);
    assert(pool.freed_dynamic_slabs() == 0);
    assert(pool.total_pages() == 16);
    assert(live_slabs.size() == 3);
    for (int32_t phys : pool.slot_pages(1)) {
        assert(phys >= 0 && phys < 16);
    }

    // Release and shrink all with min_warm_slabs=0
    pool.release_slot(1);
    assert(pool.shrink_idle_slabs(PagedKvPool::steady_now_ns() + 120'000'000'000LL, 60'000'000'000LL, 0) == 12);
    assert(pool.live_dynamic_slabs() == 0);
    assert(pool.host_pages() == 0);
    assert(pool.mem_guard().host_allocated_bytes() == 0);
    assert(live_slabs.empty());

    std::printf("test_dynamic_kv_pool: ALL 7 CHECKS PASSED\n");
    return 0;
}
