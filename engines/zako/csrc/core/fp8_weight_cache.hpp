#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace fp8_weight_cache {
constexpr size_t mib = 1u << 20;

inline size_t requested_bytes(const char* value) {
    if (!value) return 0;
    size_t amount = 0;
    for (; *value; ++value) {
        if (*value < '0' || *value > '9') return 0;
        amount = std::min<size_t>(2048, amount * 10 + (*value - '0'));
    }
    return amount * mib;
}

inline size_t remaining(size_t cap, size_t used) {
    return cap > used ? cap - used : 0;
}

inline size_t budget(size_t requested, size_t free_bytes, size_t reserve,
                     size_t cap_available, size_t ledger_available) {
    constexpr size_t graph_pad = 256 * mib;
    const size_t headroom = std::max(reserve, graph_pad);
    return std::min({requested, remaining(free_bytes, headroom),
                     remaining(cap_available, headroom), remaining(ledger_available, headroom)});
}

// Only called for registered dense matrices. A scale follows the packed weight region per entry.
inline size_t select_bytes(int n, int k, bool packed, float scale, size_t available) {
    if (n <= 0 || k <= 0 || n % 16 || k % (packed ? 32 : 16) || k > 8192 ||
        !(scale > 0) || !std::isfinite(scale)) return 0;
    const size_t bytes = size_t(n) * k;
    if (bytes > 12288u * 2048 * 2 || bytes + sizeof(float) > available) return 0;
    return bytes + sizeof(float);
}
} // namespace fp8_weight_cache
