// Fake-clock coverage for the interactive-prefill deadline predicate.
// A chunk may dispatch before either bound, an idle engine always progresses,
// and another chunk is refused at exact slice or decode deadline equality.

#include "../csrc/core/interactive_prefill.hpp"

#include <cassert>
#include <cstdio>

namespace {

struct FakeClock {
    double now = 0.0;
    void advance(double seconds) { now += seconds; }
};

} // namespace

int main() {
    using namespace zako_prefill;
    const Deadline deadline{5.0, 4.0};

    // Early work: both bounds are still open while a decode step waits.
    FakeClock clock;
    assert(may_dispatch(clock.now, 0.0, 0.0, true, deadline));
    clock.advance(2.0);
    assert(may_dispatch(clock.now, 0.0, 0.0, true, deadline));

    // Idle progress: with no decode waiting, elapsed time cannot block prefill.
    assert(may_dispatch(1e9, 1e9, 0.0, false, deadline));

    // Exact slice deadline refuses another chunk; just inside permits it.
    assert(!may_dispatch(5.0, 0.0, 4.9, true, deadline));
    assert(may_dispatch(4.999, 0.0, 4.9, true, deadline));

    // Exact decode deadline refuses another chunk even in a fresh slice.
    assert(!may_dispatch(4.0, 3.9, 0.0, true, deadline));
    assert(may_dispatch(3.999, 3.9, 0.0, true, deadline));

    // A zero bound is disabled.
    assert(may_dispatch(100.0, 0.0, 0.0, true, Deadline{0.0, 0.0}));

    // Chunk loop: 2s chunks, 5s slice -> dispatch at t=0,2,4; refuse at t=6.
    clock = {};
    int chunks = 0;
    for (;;) {
        if (!may_dispatch(clock.now, 0.0, 0.0, true, Deadline{5.0, 100.0})) break;
        ++chunks;
        clock.advance(2.0);
    }
    assert(chunks == 3);

    // Decode loop: last decode at t=0, 4s bound, 1s chunks -> dispatch at
    // t=0..3; refuse at t=4.
    clock = {};
    int decode_chunks = 0;
    for (;;) {
        if (!may_dispatch(clock.now, clock.now, 0.0, true, Deadline{100.0, 4.0})) break;
        ++decode_chunks;
        clock.advance(1.0);
    }
    assert(decode_chunks == 4);

    std::puts("interactive prefill deadline: PASS");
    return 0;
}
