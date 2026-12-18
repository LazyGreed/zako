#pragma once

#include <algorithm>
#include <cstring>

namespace zako_prefill {

struct Progress {
    int quantum = 0;
    bool bypassed = false;
};

// Time bounds for one interactive prefill round, in seconds. Both origins are
// monotonic timestamps: `slice` counts from the start of the round, `decode`
// from the last completed decode step. A bound <= 0 is disabled.
struct Deadline {
    double slice = 0.0;
    double decode = 0.0;
};

// Predicate evaluated before each prefill chunk. A waiting decode step always
// wins at equality; with nothing decoding, prefill is the only progress and is
// never time-blocked.
inline bool may_dispatch(double now, double slice_start, double last_decode, bool decode_waiting,
                         const Deadline& deadline) {
    if (!decode_waiting) return true;
    if (deadline.slice > 0.0 && !(now < slice_start + deadline.slice)) return false;
    if (deadline.decode > 0.0 && !(now < last_decode + deadline.decode)) return false;
    return true;
}

inline bool enabled(const char* flag, bool fair, bool explicit_chunk, int slots) {
    return flag && std::strcmp(flag, "1") == 0 && fair && !explicit_chunk && slots > 1;
}

inline int quantum(const Progress& progress, int legacy_cap) {
    return progress.quantum ? progress.quantum : std::min(512, legacy_cap);
}

// Rotate only the waiting suffix to the front. The displaced request keeps
// priority until it actually runs, even if another short request arrives.
template<class Queue>
int begin_round(Queue& queue, int legacy_cap) {
    auto& front = queue.front().pf_progress;
    const int initial = quantum({}, legacy_cap);
    if (front.quantum && !front.bypassed) {
        for (auto it = queue.begin() + 1; it != queue.end(); ++it) {
            if (!it->pf_progress.quantum && (int)it->prompt.size() - it->pf_off <= initial) {
                front.bypassed = true;
                std::rotate(queue.begin(), it, it + 1);
                break;
            }
        }
    }
    return quantum(queue.front().pf_progress, legacy_cap);
}

} // namespace zako_prefill
