#include "../engines/zako/csrc/core/fp8_weight_cache.hpp"
#include <cassert>
#include <limits>

int main() {
    using namespace fp8_weight_cache;
    for (const char* value : {"", "0", "-1", "+1", " 4", "4 ", "5.0", "12345678901234567890x"})
        assert(requested_bytes(value) == 0);
    assert(requested_bytes(nullptr) == 0);
    assert(requested_bytes("256") == 256 * mib);
    assert(requested_bytes("2049") == 2048 * mib);
    assert(requested_bytes("1234567890123456789012345") == 2048 * mib);

    assert(remaining(12, 13) == 0);
    constexpr size_t gb = 1024 * mib;
    assert(budget(0, gb, 0, gb, gb) == 0);
    assert(budget(mib, gb, 0, gb, gb) == mib);
    assert(budget(gb, gb, 512 * mib, gb, gb) == 512 * mib);
    assert(budget(gb, 4 * gb, 512 * mib, 384 * mib, gb) == 0);
    assert(budget(gb, 4 * gb, 512 * mib, gb, 576 * mib) == 64 * mib);
    assert(budget(gb, gb, 0, 300 * mib, gb) == 44 * mib);
    assert(budget(gb, gb, 0, gb, 257 * mib) == mib);
    assert(budget(gb, 256 * mib, 0, gb, gb) == 0);

    constexpr size_t cost = 16 * 32 + sizeof(float);
    size_t left = cost;
    left -= select_bytes(32, 32, true, 1, left);
    assert(left == cost);
    left -= select_bytes(16, 32, true, 1, left);
    assert(left == 0);
    assert(!select_bytes(16, 32, false, 1, cost - 1));
    assert(select_bytes(16, 16, false, 1, cost) == 256 + sizeof(float));
    assert(!select_bytes(16, 16, true, 1, cost));
    assert(!select_bytes(16, 32, true, 0, cost));
    assert(!select_bytes(16, 32, true, std::numeric_limits<float>::infinity(), cost));
    assert(!select_bytes(15, 32, true, 1, cost));
    assert(!select_bytes(16, 8208, false, 1, gb));
    assert(!select_bytes(12288, 8192, true, 1, gb));
}
