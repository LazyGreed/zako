#include <cassert>
#include <cstdio>
#include <vector>
#include "expert_residency.hpp"

int main() {
    bw_contract::ClassLruTracker lru;
    lru.init(2, 16);
    std::vector<bool> in_vram(16, false);
    for (int e = 0; e < 8; ++e) in_vram[e] = true;

    for (int e = 0; e < 4; ++e) { lru.touch(0, e, 2); assert(lru.tier(0, e) == 1); }
    for (int e = 4; e < 8; ++e) { lru.touch(0, e, 1); assert(lru.tier(0, e) == 0); }

    int v1 = lru.pick_victim(0, in_vram, 1024, [](int) -> size_t { return 1024; });
    assert(v1 == 4);

    int v2 = lru.pick_victim(0, in_vram, 2048, [](int e) -> size_t { return (e == 6) ? 2048 : 1024; });
    assert(v2 == 6);

    lru.end_turn_decay();
    lru.end_turn_decay();
    assert(lru.tier(0, 0) == 0);

    printf("PASS: test_class_lru (protected isolation + bucket filter + decay)\n");
    return 0;
}
