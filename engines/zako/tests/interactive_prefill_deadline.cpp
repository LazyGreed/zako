// Fake-clock coverage for the interactive-prefill deadline predicate.
// A chunk may dispatch before either bound, an idle engine always progresses,
// and another chunk is refused at exact slice or decode deadline equality.
// Checks are explicit so -DNDEBUG cannot turn this test into a silent PASS.

#include "../csrc/core/interactive_prefill.hpp"

#include <cstdio>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

struct FakeClock {
    double now = 0.0;
    void advance(double seconds) { now += seconds; }
};

} // namespace

int main() {
    using namespace zako_prefill;
    const Deadline deadline{5.0, 4.0};
    FakeClock clock;

    // Early work: both bounds are still open while a decode step waits.
    check(may_dispatch(clock.now, 0.0, 0.0, true, deadline), "early work");
    clock.advance(2.0);
    check(may_dispatch(clock.now, 0.0, 0.0, true, deadline), "still early");

    // Idle progress: with no decode waiting, elapsed time cannot block prefill.
    check(may_dispatch(1e9, 1e9, 0.0, false, deadline), "idle progress");

    // Exact slice deadline refuses another chunk; just inside permits it.
    check(!may_dispatch(5.0, 0.0, 4.9, true, deadline), "exact slice deadline");
    check(may_dispatch(4.999, 0.0, 4.9, true, deadline), "inside slice deadline");

    // Exact decode deadline refuses another chunk even in a fresh slice.
    check(!may_dispatch(4.0, 3.9, 0.0, true, deadline), "exact decode deadline");
    check(may_dispatch(3.999, 3.9, 0.0, true, deadline), "inside decode deadline");

    // A zero bound is disabled.
    check(may_dispatch(100.0, 0.0, 0.0, true, Deadline{0.0, 0.0}), "zero bound disabled");

    // Slice loop: 2s chunks, 5s slice -> dispatch at t=0,2,4; refuse at t=6.
    clock = {};
    int chunks = 0;
    for (;;) {
        if (!may_dispatch(clock.now, 0.0, 0.0, true, Deadline{5.0, 100.0})) break;
        ++chunks;
        clock.advance(2.0);
    }
    check(chunks == 3, "slice chunk loop");

    // Decode loop: last decode at t=0, 4s bound, 1s chunks -> dispatch at
    // t=0..3; refuse at t=4.
    clock = {};
    int decode_chunks = 0;
    for (;;) {
        if (!may_dispatch(clock.now, clock.now, 0.0, true, Deadline{100.0, 4.0})) break;
        ++decode_chunks;
        clock.advance(1.0);
    }
    check(decode_chunks == 4, "decode chunk loop");

    // Consecutive rounds: the slice origin resets each round while the decode
    // origin only moves when a decode completes. A decode between rounds must
    // keep the next round dispatchable instead of starving it.
    clock = {};
    double slice_start = 0.0;
    double last_decode = 0.0;
    int round_chunks = 0;
    for (int round = 0; round < 2; ++round) {
        slice_start = clock.now;
        for (;;) {
            if (!may_dispatch(clock.now, slice_start, last_decode, true, Deadline{3.0, 4.0})) break;
            ++round_chunks;
            clock.advance(1.0);
        }
        last_decode = clock.now; // decode completes between rounds
    }
    check(round_chunks == 6, "consecutive rounds dispatch");

    if (failures) {
        std::printf("interactive prefill deadline: FAIL (%d)\n", failures);
        return 1;
    }
    std::puts("interactive prefill deadline: PASS");
    return 0;
}
