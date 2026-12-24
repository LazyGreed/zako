#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace zako_think_guard {

// Lightweight n-gram repetition detector active only inside <think>...</think>.
// Catches both single/short-token stutters (e.g. "专门专门..." x8) and
// multi-token phrase/sentence loops (period 5..96 repeated 3x consecutively),
// allowing the engine to force </think> cleanly before runaway loops burn the
// full thinking budget.
struct ThinkLoopGuard {
    static constexpr size_t kMaxWindow = 512;
    static constexpr size_t kTrimKeep  = 320; // > 96 * 3 = 288
    static constexpr size_t kMinPhrasePeriod = 5;
    static constexpr size_t kMaxPhrasePeriod = 96;
    static constexpr size_t kSingleRepeatMin = 8;
    static constexpr size_t kShortRepeatMin  = 6;
    static constexpr size_t kPhraseRepeatMin = 3;

    std::vector<int64_t> recent;
    int loop_cuts = 0;

    void reset() {
        recent.clear();
    }

    // Observe a thinking token. Returns true if a degenerate repetition loop
    // is detected at the tail of `recent`.
    bool observe_and_detect(int64_t tok) {
        if (recent.size() >= kMaxWindow) {
            recent.erase(recent.begin(), recent.begin() + (recent.size() - kTrimKeep));
        }
        recent.push_back(tok);
        const size_t n = recent.size();

        // 1. Single-token stutter: period == 1 repeated >= 8 times.
        if (n >= kSingleRepeatMin) {
            bool all_same = true;
            for (size_t i = 1; i < kSingleRepeatMin; ++i) {
                if (recent[n - 1 - i] != tok) {
                    all_same = false;
                    break;
                }
            }
            if (all_same) {
                loop_cuts++;
                recent.clear();
                return true;
            }
        }

        // 2. Short-period stutter: period 2..4 repeated >= 6 times.
        for (size_t p = 2; p <= 4; ++p) {
            const size_t need = p * kShortRepeatMin;
            if (n < need) continue;
            bool match = true;
            const size_t start = n - need;
            for (size_t i = p; i < need; ++i) {
                if (recent[start + i] != recent[start + (i % p)]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                loop_cuts++;
                recent.clear();
                return true;
            }
        }

        // 3. Phrase/sentence loop: period 5..96 repeated 3x consecutively.
        const size_t max_p = std::min(kMaxPhrasePeriod, n / kPhraseRepeatMin);
        for (size_t p = kMinPhrasePeriod; p <= max_p; ++p) {
            // Quick tail check before scanning the full period.
            if (recent[n - 1] != recent[n - 1 - p] ||
                recent[n - 1] != recent[n - 1 - 2 * p]) {
                continue;
            }
            bool match = true;
            const size_t b0 = n - 3 * p;
            const size_t b1 = n - 2 * p;
            const size_t b2 = n - p;
            for (size_t i = 0; i < p; ++i) {
                if (recent[b2 + i] != recent[b1 + i] ||
                    recent[b1 + i] != recent[b0 + i]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                loop_cuts++;
                recent.clear();
                return true;
            }
        }
        return false;
    }
};


// Unified thinking-budget + repetition-loop enforcement shared by all engines.
inline bool apply_think_budget_guarded(
    ThinkLoopGuard& guard,
    int thinking_token_budget,
    int64_t think_start_id,
    int64_t think_end_id,
    bool& in_think,
    int& think_tokens_generated,
    int64_t& tok,
    int64_t tool_call_id = -1
) {
    if (think_tokens_generated == 0 && !guard.recent.empty()) {
        guard.reset();
    }
    if (in_think && thinking_token_budget > 0 && think_tokens_generated >= thinking_token_budget) {
        tok = think_end_id;
        in_think = false;
        guard.reset();
        return true;
    }
    if (tok == think_start_id) {
        in_think = true;
        guard.reset();
    } else if (tok == think_end_id || (tool_call_id >= 0 && tok == tool_call_id)) {
        in_think = false;
        guard.reset();
    } else if (in_think) {
        if (guard.observe_and_detect(tok)) {
            tok = think_end_id;
            in_think = false;
            return true;
        }
        think_tokens_generated++;
    }
    return false;
}

} // namespace zako_think_guard
