#include "zako_think_guard.hpp"
#include <cassert>
#include <cstdio>

int main() {
    using zako_think_guard::ThinkLoopGuard;

    // 1. Normal varied reasoning tokens must not trigger.
    {
        ThinkLoopGuard g;
        for (int i = 0; i < 600; ++i) {
            bool hit = g.observe_and_detect(100 + (i * 37) % 10000);
            assert(!hit);
        }
        assert(g.loop_cuts == 0);
    }

    // 2. Single-token stutter (8x identical) triggers immediately on 8th token.
    {
        ThinkLoopGuard g;
        for (int i = 0; i < 7; ++i) assert(!g.observe_and_detect(99999));
        assert(g.observe_and_detect(99999));
        assert(g.loop_cuts == 1);
    }

    // 3. Short-period stutter (period 2 repeated 6x) triggers on 12th token.
    {
        ThinkLoopGuard g;
        bool triggered = false;
        for (int r = 0; r < 6; ++r) {
            assert(!g.observe_and_detect(10));
            bool h = g.observe_and_detect(20);
            if (r < 5) assert(!h);
            else triggered = h;
        }
        assert(triggered);
        assert(g.loop_cuts == 1);
    }

    // 4. Phrase/sentence loop (period 12 repeated 3x) triggers on 36th token.
    {
        ThinkLoopGuard g;
        bool triggered = false;
        for (int r = 0; r < 3; ++r) {
            for (int k = 0; k < 12; ++k) {
                bool h = g.observe_and_detect(500 + k);
                if (r == 2 && k == 11) triggered = h;
                else assert(!h);
            }
        }
        assert(triggered);
        assert(g.loop_cuts == 1);
    }

    std::printf("PASS: test_think_guard\n");
    return 0;
}
