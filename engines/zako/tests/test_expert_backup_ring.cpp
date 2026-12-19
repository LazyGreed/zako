#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>
#include "expert_residency.hpp"

int main() {
    using bw_contract::ColdExpertBackupRing;
    constexpr size_t kStride = 4096;
    constexpr size_t kSlots = 4;
    std::vector<uint8_t> pool(kStride * kSlots, 0);

    ColdExpertBackupRing ring;
    ring.init(pool.data(), pool.size(), kStride);
    assert(ring.enabled());
    assert(ring.num_slots() == kSlots);

    // Stage 2 experts and verify staged-but-not-ready returns miss until mark_all_staged_ready
    uint8_t* dst0 = nullptr;
    uint8_t* dst1 = nullptr;
    assert(ring.stage_backup(0, 10, 1024, &dst0));
    assert(ring.stage_backup(1, 20, 2048, &dst1));
    std::memset(dst0, 0x5A, 1024);
    std::memset(dst1, 0xA5, 2048);

    // Duplicate stage should be rejected
    uint8_t* dup = nullptr;
    assert(!ring.stage_backup(0, 10, 1024, &dup));

    const uint8_t* src = nullptr;
    size_t sz = 0;
    assert(!ring.take_backup(0, 10, &src, &sz)); // not ready yet

    ring.mark_all_staged_ready();
    assert(ring.is_backed_up(0, 10));
    assert(ring.is_backed_up(1, 20));

    // Take backup hit -> exact payload parity + bytes_saved_d2h
    assert(ring.take_backup(0, 10, &src, &sz));
    assert(sz == 1024 && src[0] == 0x5A && src[1023] == 0x5A);
    assert(!ring.is_backed_up(0, 10)); // consumed
    assert(ring.stats().backup_hits == 1);
    assert(ring.stats().bytes_saved_d2h == 1024);

    // Invalidate removes ready entry
    ring.invalidate(1, 20);
    assert(!ring.is_backed_up(1, 20));
    assert(ring.stats().invalidations == 1);

    // LRU wrap-around across > kSlots entries
    for (int e = 0; e < 6; ++e) {
        uint8_t* d = nullptr;
        assert(ring.stage_backup(2, e, 512, &d));
        std::memset(d, static_cast<int>(0x10 + e), 512);
    }
    ring.mark_all_staged_ready();
    assert(!ring.is_backed_up(2, 0)); // evicted by LRU
    assert(!ring.is_backed_up(2, 1)); // evicted by LRU
    assert(ring.is_backed_up(2, 5));
    assert(ring.take_backup(2, 5, &src, &sz));
    assert(sz == 512 && src[0] == 0x15);

    std::printf("PASS: test_expert_backup_ring (hits=%llu, saved=%llu B)\n",
                (unsigned long long)ring.stats().backup_hits,
                (unsigned long long)ring.stats().bytes_saved_d2h);
    return 0;
}
