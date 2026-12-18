#include "interactive_prefill.hpp"
#include <cassert>
#include <deque>
#include <vector>

struct Request {
    std::vector<int> prompt;
    int pf_off;
    zako_prefill::Progress pf_progress;
};

int main() {
    using namespace zako_prefill;
    assert(enabled("1", true, false, 2));
    assert(!enabled(nullptr, true, false, 2));
    assert(!enabled("10", true, false, 2));
    assert(!enabled("1", false, false, 2));
    assert(!enabled("1", true, true, 2));
    assert(!enabled("1", true, false, 1));

    std::deque<Request> queue{{std::vector<int>(4096), 0, {}}};
    assert(begin_round(queue, 4096) == 512);
    assert(quantum({}, 128) == 128);
    queue.front().pf_progress = {512, false};
    queue.front().pf_off = 512;
    queue.push_back({std::vector<int>(513), 0, {}});
    assert(begin_round(queue, 1024) == 512);
    assert(queue.front().pf_off == 512);

    // Only the uncached suffix counts. Preserve the other requests' order.
    queue.push_back({std::vector<int>(1536), 1024, {}});
    assert(begin_round(queue, 1024) == 512);
    assert(queue.front().pf_off == 1024);
    queue.pop_front();
    assert(queue.front().pf_progress.bypassed && queue[1].prompt.size() == 513);

    queue.pop_back();

    // A continuous stream of short arrivals still allows one long step every two turns.
    for (int offset = 512; offset < 4096; offset += 512) {
        queue.push_back({std::vector<int>(64), 0, {}});
        assert(begin_round(queue, 256) == 512);
        assert(queue.front().pf_off == offset);
        queue.front().pf_off += 512;
        queue.front().pf_progress = {512, false};
        if (queue.front().pf_off == 4096) break;
        assert(begin_round(queue, 256) == 256);
        assert(queue.front().prompt.size() == 64);
        queue.pop_front();
        assert(quantum(queue.front().pf_progress, 256) > 256 - 64);
    }
    assert(queue.front().pf_off == 4096);
    assert(quantum({256, false}, 1024) == 256);
}
