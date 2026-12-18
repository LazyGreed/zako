#include <cassert>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

#include "kv_page_pool.hpp"

using namespace zako_kv;

static constexpr size_t kMiB = 1024ULL * 1024ULL;
static constexpr size_t kGiB = 1024ULL * kMiB;

static void test_mem_available_guard() {
    // 1. Deterministic /proc/meminfo parsing (KiB -> bytes).
    const std::string fake_meminfo =
        "MemTotal:       131072000 kB\n"
        "MemFree:         20000000 kB\n"
        "MemAvailable:    83886080 kB\n" // 80 GiB
        "Buffers:          1048576 kB\n";
    assert(MemAvailableGuard::parse_meminfo_available_bytes(fake_meminfo) == 80ULL * kGiB);
    assert(MemAvailableGuard::parse_meminfo_available_bytes("MemTotal: 1024 kB\n") == 0);
    assert(MemAvailableGuard::parse_meminfo_available_bytes("MemAvailable: -500 kB\n") == 0);

    // Live /proc/meminfo on Linux should report > 0 bytes.
    assert(MemAvailableGuard::read_system_mem_available_bytes() > 0);

    // 2. Env var parsing: auto mode (unset ZAKO_HOST_KV_CAP_MIB) + default 4096 MiB headroom.
    unsetenv("ZAKO_HOST_KV_CAP_MIB");
    unsetenv("ZAKO_HOST_KV_HEADROOM_MIB");
    {
        MemAvailableGuard guard;
        assert(guard.is_auto_cap());
        assert(guard.cap_bytes() == 65536ULL * kMiB);
        assert(guard.headroom_bytes() == 4096ULL * kMiB);

        // With 10 GiB available and 4 GiB headroom -> 6 GiB usable (< 64 GiB cap).
        const size_t avail_10g = 10ULL * kGiB;
        assert(guard.remaining_budget_bytes(&avail_10g) == 6ULL * kGiB);
        assert(guard.can_allocate(6ULL * kGiB, &avail_10g));
        assert(!guard.can_allocate(6ULL * kGiB + 1, &avail_10g));

        // With 100 GiB available and 4 GiB headroom -> bounded by 64 GiB auto cap.
        const size_t avail_100g = 100ULL * kGiB;
        assert(guard.remaining_budget_bytes(&avail_100g) == 64ULL * kGiB);
    }

    // 3. Explicit ZAKO_HOST_KV_CAP_MIB=0 disables host overflow completely.
    setenv("ZAKO_HOST_KV_CAP_MIB", "0", 1);
    {
        MemAvailableGuard guard;
        assert(!guard.is_auto_cap());
        assert(guard.cap_bytes() == 0);
        const size_t avail_100g = 100ULL * kGiB;
        assert(guard.remaining_budget_bytes(&avail_100g) == 0);
        assert(!guard.can_allocate(1, &avail_100g));
    }

    // 4. Explicit cap + custom headroom + alloc/free accounting.
    setenv("ZAKO_HOST_KV_CAP_MIB", "2048", 1);
    setenv("ZAKO_HOST_KV_HEADROOM_MIB", "1024", 1);
    {
        MemAvailableGuard guard;
        assert(!guard.is_auto_cap());
        assert(guard.cap_bytes() == 2048ULL * kMiB);
        assert(guard.headroom_bytes() == 1024ULL * kMiB);

        const size_t avail_2500m = 2500ULL * kMiB;
        // System allows 2500 - 1024 = 1476 MiB; cap allows 2048 MiB -> min = 1476 MiB.
        assert(guard.remaining_budget_bytes(&avail_2500m) == 1476ULL * kMiB);
        assert(guard.can_allocate(1024ULL * kMiB, &avail_2500m));
        guard.record_alloc(1024ULL * kMiB);
        assert(guard.host_allocated_bytes() == 1024ULL * kMiB);

        // After 1024 MiB allocated, cap remaining is 1024 MiB.
        const size_t avail_10g = 10ULL * kGiB;
        assert(guard.remaining_budget_bytes(&avail_10g) == 1024ULL * kMiB);
        assert(!guard.can_allocate(1025ULL * kMiB, &avail_10g));

        // Low MemAvailable below headroom triggers strict backpressure.
        const size_t avail_low = 1024ULL * kMiB;
        assert(guard.remaining_budget_bytes(&avail_low) == 0);
        assert(!guard.can_allocate(1, &avail_low));

        // Free accounting restores cap budget without underflow.
        guard.record_free(512ULL * kMiB);
        assert(guard.host_allocated_bytes() == 512ULL * kMiB);
        guard.record_free(9999ULL * kMiB);
        assert(guard.host_allocated_bytes() == 0);
    }

    unsetenv("ZAKO_HOST_KV_CAP_MIB");
    unsetenv("ZAKO_HOST_KV_HEADROOM_MIB");
}

static void test_vram_first_and_lazy_host_overflow() {
    PagedKvPool pool;
    int slab_calls = 0;
    bool allow_slab_cb = true;
    std::vector<std::pair<int32_t, int32_t>> slab_history;

    // 4 VRAM pages, slab_pages = 4, 64 MiB per page -> 256 MiB per host slab.
    const size_t bytes_per_page = 64ULL * kMiB;
    pool.init(/*page_tokens=*/256,
              /*max_slots=*/8,
              /*max_logical_pages_per_slot=*/32,
              /*vram_pages=*/4,
              /*slab_pages=*/4,
              /*bytes_per_page_all_layers=*/bytes_per_page,
              [&](int32_t first_phys, int32_t num_pages) -> bool {
                  ++slab_calls;
                  if (!allow_slab_cb) {
                      return false;
                  }
                  slab_history.emplace_back(first_phys, num_pages);
                  return true;
              });

    // Cap = 512 MiB (2 host slabs = 8 host pages), headroom = 1024 MiB.
    pool.mem_guard().configure(/*auto_mode=*/false, /*cap_mib=*/512, /*headroom_mib=*/1024);
    size_t simulated_avail = 4096ULL * kMiB;
    pool.set_mem_available_reader([&]() { return simulated_avail; });

    assert(pool.vram_pages() == 4);
    assert(pool.host_pages() == 0);
    assert(pool.vram_free_count() == 4);
    assert(pool.host_free_count() == 0);
    assert(pool.max_expandable_pages() == 8);

    // Allocate 4 pages -> must come strictly from Tier-0 VRAM (0, 1, 2, 3), 0 host slab calls.
    for (int32_t expected = 0; expected < 4; ++expected) {
        const int32_t p = pool.allocate_page();
        assert(p == expected);
        assert(!pool.is_host_page(p));
    }
    assert(slab_calls == 0);
    assert(pool.vram_free_count() == 0);
    assert(pool.host_pages() == 0);

    // 5th allocation triggers lazy Tier-1 host slab #1 (pages 4..7).
    const int32_t p4 = pool.allocate_page();
    assert(p4 == 4);
    assert(pool.is_host_page(p4));
    assert(slab_calls == 1);
    assert(slab_history.size() == 1 && slab_history[0].first == 4 && slab_history[0].second == 4);
    assert(pool.host_pages() == 4);
    assert(pool.host_free_count() == 3);
    assert(pool.mem_guard().host_allocated_bytes() == 256ULL * kMiB);
    assert(pool.max_expandable_pages() == 4);

    // Drain remaining 3 pages of slab #1 (5, 6, 7) without triggering slab #2.
    assert(pool.allocate_page() == 5);
    assert(pool.allocate_page() == 6);
    assert(pool.allocate_page() == 7);
    assert(slab_calls == 1);
    assert(pool.host_free_count() == 0);

    // Simulate MemAvailable dropping close to headroom (1024 + 128 MiB < 256 MiB slab):
    // must reject cleanly without calling slab callback!
    simulated_avail = 1152ULL * kMiB;
    assert(pool.max_expandable_pages() == 0);
    assert(pool.allocate_page() == -1);
    assert(slab_calls == 1);

    // Restore MemAvailable, test callback failure rejection.
    simulated_avail = 4096ULL * kMiB;
    allow_slab_cb = false;
    assert(pool.allocate_page() == -1);
    assert(slab_calls == 2);
    assert(pool.host_pages() == 4);

    // Allow callback -> slab #2 succeeds (pages 8..11), hitting 512 MiB host cap.
    allow_slab_cb = true;
    assert(pool.allocate_page() == 8);
    assert(pool.allocate_page() == 9);
    assert(pool.allocate_page() == 10);
    assert(pool.allocate_page() == 11);
    assert(pool.host_pages() == 8);
    assert(pool.total_pages() == 12);
    assert(pool.mem_guard().host_allocated_bytes() == 512ULL * kMiB);
    assert(pool.max_expandable_pages() == 0);

    // Next allocation hits host cap -> clean -1 backpressure.
    assert(pool.allocate_page() == -1);
}

static void test_cow_prefix_sharing_and_release() {
    PagedKvPool pool;
    pool.init(/*page_tokens=*/256,
              /*max_slots=*/8,
              /*max_logical_pages_per_slot=*/16,
              /*vram_pages=*/8,
              /*slab_pages=*/0,
              /*bytes_per_page_all_layers=*/1024);

    // Deterministic rolling hash test.
    const std::vector<int32_t> sys_page0(256, 42);
    const std::vector<int32_t> sys_page1(256, 99);
    const uint64_t h0 = hash_prefix_page(0ULL, sys_page0.data(), sys_page0.size());
    const uint64_t h1 = hash_prefix_page(h0, sys_page1.data(), sys_page1.size());
    assert(h0 != h1);
    assert(h0 == hash_prefix_page(0ULL, sys_page0.data(), sys_page0.size()));

    // Slot 0 allocates 2 pages (512 tokens) and registers them as shared prefix pages.
    assert(pool.ensure_slot_pages(0, 512));
    assert(pool.vram_free_count() == 6);
    const int32_t s0_p0 = pool.slot_page_table_row(0)[0];
    const int32_t s0_p1 = pool.slot_page_table_row(0)[1];
    assert(s0_p0 == 0 && s0_p1 == 1);
    assert(pool.register_prefix_page(0, 0, h0));
    assert(pool.register_prefix_page(0, 1, h1));
    assert(pool.cow_shared_pages() == 0);

    // Slot 1 & Slot 2 attach the same 2 prefix pages -> 0 extra pages allocated!
    assert(pool.attach_prefix_page(1, 0, h0));
    assert(pool.attach_prefix_page(1, 1, h1));
    assert(pool.attach_prefix_page(2, 0, h0));
    assert(pool.attach_prefix_page(2, 1, h1));
    assert(pool.vram_free_count() == 6);
    assert(pool.page_refcount(s0_p0) == 3);
    assert(pool.page_refcount(s0_p1) == 3);
    assert(pool.cow_shared_pages() == 2);
    assert(pool.slot_page_table_row(1)[0] == s0_p0);
    assert(pool.slot_page_table_row(2)[1] == s0_p1);

    // Slot 1 diverges on logical page 1 -> CoW clone must allocate new physical page and call copy_fn.
    int copy_calls = 0;
    int32_t copied_dst = -1;
    int32_t copied_src = -1;
    const int32_t s1_p1_new = pool.prepare_write_page(1, 1, [&](int32_t dst, int32_t src) {
        ++copy_calls;
        copied_dst = dst;
        copied_src = src;
    });
    assert(copy_calls == 1);
    assert(s1_p1_new >= 0 && s1_p1_new != s0_p1);
    assert(copied_dst == s1_p1_new && copied_src == s0_p1);
    assert(pool.slot_page_table_row(1)[1] == s1_p1_new);
    assert(pool.page_refcount(s0_p1) == 2);
    assert(pool.page_refcount(s1_p1_new) == 1);
    assert(pool.vram_free_count() == 5);

    // Subsequent write to Slot 1 page 1 is already exclusive (refcount == 1) -> no copy!
    const int32_t s1_p1_again = pool.prepare_write_page(1, 1, [&](int32_t, int32_t) {
        ++copy_calls;
    });
    assert(s1_p1_again == s1_p1_new);
    assert(copy_calls == 1);

    // Release Slot 0 -> shared pages stay alive for Slots 1 & 2 (refcounts drop to 2 and 1).
    pool.release_slot(0);
    assert(pool.slot_reserved_pages(0) == 0);
    assert(pool.slot_page_table_row(0)[0] == -1);
    assert(pool.page_refcount(s0_p0) == 2);
    assert(pool.page_refcount(s0_p1) == 1);
    assert(pool.vram_free_count() == 5);

    // Release Slot 1 -> s1_p1_new freed, s0_p0 drops to refcount 1.
    pool.release_slot(1);
    assert(pool.page_refcount(s0_p0) == 1);
    assert(pool.page_refcount(s1_p1_new) == 0);
    assert(pool.vram_free_count() == 6);

    // Release Slot 2 -> s0_p0 & s0_p1 freed and evicted from prefix index!
    pool.release_slot(2);
    assert(pool.vram_free_count() == 8);
    assert(pool.cow_shared_pages() == 0);
    assert(pool.page_refcount(s0_p0) == 0);
    assert(pool.page_refcount(s0_p1) == 0);

    // Stale prefix hashes must no longer attach.
    assert(!pool.attach_prefix_page(3, 0, h0));
    assert(!pool.attach_prefix_page(3, 1, h1));
}

static void test_slot_growth_rollback_on_exhaustion() {
    PagedKvPool pool;
    // Two VRAM pages, host overflow disabled (slab_pages = 0) -> growth can exhaust.
    pool.init(/*page_tokens=*/256,
              /*max_slots=*/4,
              /*max_logical_pages_per_slot=*/8,
              /*vram_pages=*/2,
              /*slab_pages=*/0,
              /*bytes_per_page_all_layers=*/1024);

    // One page reserved.
    assert(pool.ensure_slot_pages(0, 256));
    assert(pool.slot_reserved_pages(0) == 1);
    assert(pool.slot_page_table_row(0)[0] == 0);
    assert(pool.vram_free_count() == 1);
    assert(pool.host_free_count() == 0);

    // Growth 1 -> 3 cannot complete: only one free page. Must fail intact.
    assert(!pool.ensure_slot_pages(0, 768));
    assert(pool.slot_reserved_pages(0) == 1);
    assert(pool.slot_pages(0).size() == 1);
    assert(pool.slot_page_table_row(0)[0] == 0);
    assert(pool.slot_page_table_row(0)[1] == -1);
    assert(pool.page_refcount(0) == 1);
    assert(pool.page_refcount(1) == 0);
    assert(pool.vram_free_count() == 1);
    assert(pool.host_free_count() == 0);

    // Retry 1 -> 2 succeeds using the reclaimed page.
    assert(pool.ensure_slot_pages(0, 512));
    assert(pool.slot_reserved_pages(0) == 2);
    assert(pool.slot_page_table_row(0)[1] == 1);
    assert(pool.vram_free_count() == 0);

    pool.release_slot(0);
    assert(pool.slot_reserved_pages(0) == 0);
    assert(pool.vram_free_count() == 2);
}

static void test_cow_failure_retry_and_neighbor_isolation() {
    PagedKvPool pool;
    // Two VRAM pages, host overflow disabled.
    pool.init(/*page_tokens=*/256,
              /*max_slots=*/4,
              /*max_logical_pages_per_slot=*/8,
              /*vram_pages=*/2,
              /*slab_pages=*/0,
              /*bytes_per_page_all_layers=*/1024);

    // Slot 0 owns page 0 and registers its prefix hash.
    assert(pool.ensure_slot_pages(0, 256));
    const int32_t p0 = pool.slot_page_table_row(0)[0];
    assert(p0 == 0);
    const std::vector<int32_t> toks(256, 11);
    const uint64_t h = hash_prefix_page(0ULL, toks.data(), toks.size());
    assert(pool.register_prefix_page(0, 0, h));

    // Slot 1 forks the prefix page -> refcount 2.
    assert(pool.attach_prefix_page(1, 0, h));
    assert(pool.page_refcount(p0) == 2);
    assert(pool.slot_page_table_row(1)[0] == p0);

    // Slot 2 consumes the last VRAM page: CoW has no page to allocate.
    assert(pool.ensure_slot_pages(2, 256));
    const int32_t p1 = pool.slot_page_table_row(2)[0];
    assert(pool.vram_free_count() == 0);

    // Allocation failure is atomic: no copy, no remap, no refcount change.
    int copy_calls = 0;
    assert(pool.prepare_write_page(1, 0, [&](int32_t, int32_t) { ++copy_calls; }) == -1);
    assert(copy_calls == 0);
    assert(pool.slot_page_table_row(1)[0] == p0);
    assert(pool.page_refcount(p0) == 2);
    assert(pool.vram_free_count() == 0);

    // Invalid coordinates and ranges are rejected without mutation.
    assert(pool.prepare_write_page(-1, 0, nullptr) == -1);
    assert(pool.prepare_write_page(1, -1, nullptr) == -1);
    assert(pool.prepare_write_page(1, 8, nullptr) == -1);
    assert(pool.prepare_write_page(1, 1, nullptr) == -1); // beyond reserved pages
    assert(!pool.attach_prefix_page(1, 8, h));
    assert(!pool.register_prefix_page(1, 8, h));
    assert(!pool.attach_phys_page(1, 8, p0));
    assert(pool.page_refcount(p0) == 2);

    // The untouched prefix page still resolves for a neighbor after the failure.
    assert(pool.attach_prefix_page(3, 0, h));
    assert(pool.slot_page_table_row(3)[0] == p0);
    assert(pool.page_refcount(p0) == 3);

    // Free the neighbor page and retry: CoW succeeds and copies exactly once.
    pool.release_slot(2);
    assert(pool.vram_free_count() == 1);
    int32_t copied_dst = -1;
    int32_t copied_src = -1;
    const int32_t p_new = pool.prepare_write_page(1, 0, [&](int32_t dst, int32_t src) {
        ++copy_calls;
        copied_dst = dst;
        copied_src = src;
    });
    assert(copy_calls == 1);
    assert(p_new == p1);
    assert(copied_dst == p_new && copied_src == p0);
    assert(pool.slot_page_table_row(1)[0] == p_new);
    assert(pool.page_refcount(p0) == 2); // slots 0 and 3 still share
    assert(pool.page_refcount(p_new) == 1);
    assert(pool.slot_page_table_row(0)[0] == p0);
    assert(pool.slot_page_table_row(3)[0] == p0);
    assert(pool.vram_free_count() == 0);

    // The CoW target is now exclusive: a second write does not copy again.
    assert(pool.prepare_write_page(1, 0, [&](int32_t, int32_t) { ++copy_calls; }) == p_new);
    assert(copy_calls == 1);
    assert(pool.page_refcount(p_new) == 1);

    pool.release_slot(0);
    pool.release_slot(1);
    pool.release_slot(3);
    assert(pool.vram_free_count() == 2);
}

static void test_prefix_fork_hole_fill_atomicity() {
    PagedKvPool pool;
    pool.init(/*page_tokens=*/256,
              /*max_slots=*/3,
              /*max_logical_pages_per_slot=*/8,
              /*vram_pages=*/3,
              /*slab_pages=*/0,
              /*bytes_per_page_all_layers=*/1024);

    // Slot 0 owns page 0 and registers its prefix hash.
    assert(pool.ensure_slot_pages(0, 256));
    const int32_t p0 = pool.slot_page_table_row(0)[0];
    const std::vector<int32_t> toks(256, 21);
    const uint64_t h = hash_prefix_page(0ULL, toks.data(), toks.size());
    assert(pool.register_prefix_page(0, 0, h));

    // Out-of-order prefix fork at logical page 3 leaves holes 1 and 2.
    assert(pool.attach_prefix_page(0, 3, h));
    assert(pool.slot_reserved_pages(0) == 4);
    assert(pool.page_refcount(p0) == 2);
    assert(pool.slot_page_table_row(0)[1] == -1);
    assert(pool.slot_page_table_row(0)[2] == -1);

    // Neighbor takes one VRAM page, leaving exactly one free page.
    assert(pool.ensure_slot_pages(1, 256));
    const int32_t neighbor = pool.slot_page_table_row(1)[0];
    assert(pool.vram_free_count() == 1);

    // Four logical pages need holes 1 and 2 but only one page is free:
    // must fail atomically, preserving existing/shared/neighbor pages.
    assert(!pool.ensure_slot_pages(0, 4 * 256));
    assert(pool.slot_reserved_pages(0) == 4);
    assert(pool.slot_page_table_row(0)[0] == p0);
    assert(pool.slot_page_table_row(0)[1] == -1);
    assert(pool.slot_page_table_row(0)[2] == -1);
    assert(pool.slot_page_table_row(0)[3] == p0);
    assert(pool.page_refcount(p0) == 2);
    assert(pool.slot_page_table_row(1)[0] == neighbor);
    assert(pool.page_refcount(neighbor) == 1);
    assert(pool.vram_free_count() == 1);

    // Huge token counts must be rejected by range, not wrap into a no-op success.
    assert(!pool.ensure_slot_pages(0, INT_MAX));
    assert(pool.slot_reserved_pages(0) == 4);

    // Free the neighbor and retry: both holes fill, shared pages untouched.
    pool.release_slot(1);
    assert(pool.vram_free_count() == 2);
    assert(pool.ensure_slot_pages(0, 4 * 256));
    assert(pool.slot_reserved_pages(0) == 4);
    assert(pool.slot_page_table_row(0)[0] == p0);
    assert(pool.slot_page_table_row(0)[3] == p0);
    const int32_t hole1 = pool.slot_page_table_row(0)[1];
    const int32_t hole2 = pool.slot_page_table_row(0)[2];
    assert(hole1 >= 0 && hole2 >= 0 && hole1 != hole2);
    assert(pool.page_refcount(p0) == 2);
    assert(pool.vram_free_count() == 0);

    // Filled holes are writable.
    assert(pool.prepare_write_page(0, 1, nullptr) == hole1);
    assert(pool.prepare_write_page(0, 2, nullptr) == hole2);

    pool.release_slot(0);
    assert(pool.vram_free_count() == 3);
}

static void test_parked_slot_scheduler() {
    ParkedSlotScheduler sched;
    sched.init(16, 48);
    assert(sched.total_capacity() == 64);
    assert(sched.active_count() == 0);
    assert(sched.parked_count() == 0);

    // Fill 16 active slots and verify unique compute lanes 0..15.
    std::vector<int> wave1;
    std::set<int> lanes;
    for (int i = 0; i < 16; ++i) {
        const int s = sched.acquire_active();
        assert(s >= 0 && s < 64);
        assert(sched.slot_state(s) == ParkedSlotScheduler::SlotState::ACTIVE);
        const int lane = sched.compute_lane(s);
        assert(lane >= 0 && lane < 16);
        lanes.insert(lane);
        wave1.push_back(s);
    }
    assert(lanes.size() == 16);
    assert(sched.active_count() == 16);
    assert(sched.acquire_active() == -1); // all 16 compute lanes busy

    // Park wave 1 -> frees all 16 compute lanes while keeping 16 logical sessions resident.
    for (int s : wave1) {
        assert(sched.park_slot(s));
        assert(sched.slot_state(s) == ParkedSlotScheduler::SlotState::PARKED);
        assert(sched.compute_lane(s) == -1);
    }
    assert(sched.active_count() == 0);
    assert(sched.parked_count() == 16);

    // Admit wave 2 (16), park it; admit wave 3 (16), park it -> 48 parked.
    std::vector<int> wave2, wave3, wave4;
    for (int i = 0; i < 16; ++i) {
        wave2.push_back(sched.acquire_active());
        assert(wave2.back() >= 0);
    }
    for (int s : wave2) {
        assert(sched.park_slot(s));
    }
    assert(sched.parked_count() == 32);

    for (int i = 0; i < 16; ++i) {
        wave3.push_back(sched.acquire_active());
        assert(wave3.back() >= 0);
    }
    for (int s : wave3) {
        assert(sched.park_slot(s));
    }
    assert(sched.parked_count() == 48);
    assert(sched.active_count() == 0);

    // Admit wave 4 (16 active) -> full 64-session capacity (16 active + 48 parked)!
    for (int i = 0; i < 16; ++i) {
        wave4.push_back(sched.acquire_active());
        assert(wave4.back() >= 0);
    }
    assert(sched.active_count() == 16);
    assert(sched.parked_count() == 48);
    assert(sched.acquire_active() == -1);
    assert(!sched.park_slot(wave4[0])); // max_parked (48) reached

    // Release 2 active slots from wave 4 -> resume 2 parked slots from wave 1 and verify lane reuse.
    const int freed_lane0 = sched.compute_lane(wave4[0]);
    const int freed_lane1 = sched.compute_lane(wave4[1]);
    assert(sched.release_slot(wave4[0]));
    assert(sched.release_slot(wave4[1]));
    assert(sched.active_count() == 14);

    assert(sched.resume_slot(wave1[0]));
    assert(sched.resume_slot(wave1[1]));
    assert(sched.active_count() == 16);
    assert(sched.parked_count() == 46);
    const int reused0 = sched.compute_lane(wave1[0]);
    const int reused1 = sched.compute_lane(wave1[1]);
    assert((reused0 == freed_lane0 && reused1 == freed_lane1) ||
           (reused0 == freed_lane1 && reused1 == freed_lane0));

    // Capacity math helper check: 64 users * 128K seq * 18 layers * 2 kv_heads * 256 head_dim * int4 = 72 GiB.
    const uint64_t kv_bytes = ParkedSlotScheduler::compute_kv_budget_bytes(
        /*num_users=*/64,
        /*seq_len=*/131072,
        /*num_layers=*/18,
        /*n_kv_heads=*/2,
        /*head_dim=*/256,
        /*bits_per_elem=*/4);
    assert(kv_bytes == 72ULL * kGiB);
    assert(ParkedSlotScheduler::compute_kv_budget_bytes(0, 131072, 18, 2, 256, 4) == 0ULL);
}

static void test_zero_nvme_telemetry_and_pool_writes() {
    // 1. Deterministic /proc/self/io write_bytes parsing (must not match cancelled_write_bytes).
    const std::string fake_proc_io =
        "rchar: 123456\n"
        "wchar: 7890\n"
        "syscr: 42\n"
        "syscw: 7\n"
        "read_bytes: 4096\n"
        "cancelled_write_bytes: 999999\n"
        "write_bytes: 8192\n";
    assert(parse_proc_io_write_bytes(fake_proc_io) == 8192ULL);
    assert(parse_proc_io_write_bytes("write_bytes: 0\n") == 0ULL);
    assert(parse_proc_io_write_bytes("cancelled_write_bytes: 4096\n") == 0ULL);
    assert(parse_proc_io_write_bytes("write_bytes: -128\n") == 0ULL);
    assert(parse_proc_io_write_bytes("") == 0ULL);

    // 2. Deterministic /proc/vmstat pswpout parsing.
    const std::string fake_vmstat =
        "nr_free_pages 500000\n"
        "pswpin 12\n"
        "pswpout_extra 999\n"
        "pswpout 3456\n";
    assert(parse_vmstat_pswpout(fake_vmstat) == 3456ULL);
    assert(parse_vmstat_pswpout("pswpout 0\n") == 0ULL);
    assert(parse_vmstat_pswpout("pswpin 10\n") == 0ULL);
    assert(parse_vmstat_pswpout("pswpout -5\n") == 0ULL);
    assert(parse_vmstat_pswpout("") == 0ULL);

    // 3. ZAKO_NO_NVME_WRITES env var helper: true by default (unset or != "0"), false only if "0".
    unsetenv("ZAKO_NO_NVME_WRITES");
    assert(is_no_nvme_writes_enabled());
    setenv("ZAKO_NO_NVME_WRITES", "1", 1);
    assert(is_no_nvme_writes_enabled());
    setenv("ZAKO_NO_NVME_WRITES", "true", 1);
    assert(is_no_nvme_writes_enabled());
    setenv("ZAKO_NO_NVME_WRITES", "0", 1);
    assert(!is_no_nvme_writes_enabled());
    unsetenv("ZAKO_NO_NVME_WRITES");

    // 4. Live reads on Linux + verify kv_page_pool operations produce 0 additional write_bytes.
    const uint64_t pswpout_before = read_vmstat_pswpout();
    (void)pswpout_before;
    const uint64_t write_bytes_before = read_proc_self_write_bytes();

    PagedKvPool pool;
    pool.init(/*page_tokens=*/256,
              /*max_slots=*/8,
              /*max_logical_pages_per_slot=*/16,
              /*vram_pages=*/4,
              /*slab_pages=*/4,
              /*bytes_per_page_all_layers=*/1024,
              [](int32_t, int32_t) -> bool { return true; });
    size_t avail = 16ULL * kGiB;
    pool.set_mem_available_reader([&]() { return avail; });
    assert(pool.ensure_slot_pages(0, 1536)); // 6 pages: 4 VRAM + 2 host slab pages
    const std::vector<int32_t> toks(256, 7);
    const uint64_t h = hash_prefix_page(0ULL, toks.data(), toks.size());
    assert(pool.register_prefix_page(0, 0, h));
    assert(pool.attach_prefix_page(1, 0, h));
    const int32_t cow_p = pool.prepare_write_page(1, 0, [](int32_t, int32_t) {});
    assert(cow_p >= 0);
    pool.release_slot(0);
    pool.release_slot(1);

    const uint64_t write_bytes_after = read_proc_self_write_bytes();
    assert(write_bytes_after == write_bytes_before);
}

int main() {
    test_mem_available_guard();
    test_vram_first_and_lazy_host_overflow();
    test_cow_prefix_sharing_and_release();
    test_slot_growth_rollback_on_exhaustion();
    test_cow_failure_retry_and_neighbor_isolation();
    test_prefix_fork_hole_fill_atomicity();
    test_parked_slot_scheduler();
    test_zero_nvme_telemetry_and_pool_writes();
    std::printf("test_kv_page_pool: ALL TESTS PASSED\n");
    return 0;
}
