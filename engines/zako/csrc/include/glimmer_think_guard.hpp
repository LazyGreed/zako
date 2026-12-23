#pragma once
#include <cstdint>
#include <vector>
#include "zako_think_guard.hpp"

namespace zako_glimmer_guard {

// Muse Glimmer 1.5 special / turn-framing token IDs (from tokenizer.json).
static constexpr int32_t kGlimmerEosTokenId     = 200001; // <|end_of_text|>
static constexpr int32_t kGlimmerEomTokenId     = 200007; // <|eom|> (closes to=self)
static constexpr int32_t kGlimmerEotTokenId     = 200008; // <|eot|> (closes to=user)
static constexpr int32_t kGlimmerStartTokenId   = 200022; // <|start|>
static constexpr int32_t kGlimmerMessageTokenId = 200023; // <|message|>
static constexpr int32_t kGlimmerSelfTokenId    = 2540;   // "self"
static constexpr int32_t kGlimmerEqSelfTokenId  = 19669;  // "=self"

enum class GlimmerChannel : uint8_t {
    HEADER = 0, // Inside `<|start|>assistant to=<channel><|message|>`
    SELF   = 1, // Inside `to=self<|message|>...<|eom|>` (reasoning)
    USER   = 2, // Inside `to=user<|message|>...<|eot|>` (visible answer)
};

// Channel-aware thinking-budget & premature-EOS state for Muse Glimmer 1.5.
// Fixes two structural failure modes:
//   1. Header tokens (`<|start|>`, `assistant`, ` to`, `=user`, `<|message|>`)
//      after `<|eom|>` no longer increment `answer_tokens`, so an immediate
//      `<|eot|>` right after `to=user<|message|>` is caught and resampled.
//   2. Direct `to=user<|message|>` replies without `to=self` never enter SELF,
//      so `think_budget` never injects a spurious `<|eom|>` and legitimate
//      `<|eot|>` is never suppressed.
struct GlimmerTurnState {
    GlimmerChannel channel = GlimmerChannel::HEADER;
    bool header_is_self = false;
    bool in_think = false;
    bool saw_think_end = false;
    int  think_tokens = 0;
    int  answer_tokens = 0;
    zako_think_guard::ThinkLoopGuard think_guard;

    void init(const std::vector<int32_t>& prompt) {
        header_is_self = false;
        in_think = false;
        saw_think_end = false;
        think_tokens = 0;
        answer_tokens = 0;
        think_guard.reset();
        // When thinking is disabled, tokenizer ends prompt with `to=user<|message|>`.
        // When thinking is enabled, prompt ends with `<|start|>assistant`.
        if (!prompt.empty() && prompt.back() == kGlimmerMessageTokenId) {
            channel = GlimmerChannel::USER;
        } else {
            channel = GlimmerChannel::HEADER;
        }
    }

    static bool is_control_token(int32_t tok, int32_t eos_id, int32_t eot_id) {
        return tok == eos_id ||
               tok == eot_id ||
               tok == kGlimmerEomTokenId ||
               tok == kGlimmerStartTokenId ||
               tok == kGlimmerMessageTokenId;
    }

    // Guard premature EOS/EOT while still inside header, inside to=self, or
    // inside to=user with zero visible answer tokens after closing to=self.
    bool should_guard_premature_eos(uint32_t completion_tokens, int max_new) const {
        const bool can_continue = static_cast<int>(completion_tokens) + 1 < max_new;
        if (!can_continue) return false;
        return channel == GlimmerChannel::HEADER ||
               channel == GlimmerChannel::SELF ||
               (channel == GlimmerChannel::USER && saw_think_end && answer_tokens == 0);
    }

    // Apply think_budget / loop guard (only while in SELF) and advance channel state.
    // Returns true if `tok` was overridden (e.g. forced `<|eom|>`).
    bool apply(int think_budget, int32_t eos_id, int32_t eot_id, int32_t& tok) {
        bool overridden = false;
        if (channel == GlimmerChannel::SELF) {
            int64_t t = tok;
            overridden = zako_think_guard::apply_think_budget_guarded(
                think_guard, think_budget,
                -1LL, static_cast<int64_t>(kGlimmerEomTokenId),
                in_think, think_tokens, t);
            tok = static_cast<int32_t>(t);
        }

        if (tok == kGlimmerEomTokenId) {
            saw_think_end = true;
            in_think = false;
            channel = GlimmerChannel::HEADER;
            header_is_self = false;
            think_guard.reset();
        } else if (tok == kGlimmerStartTokenId) {
            in_think = false;
            channel = GlimmerChannel::HEADER;
            header_is_self = false;
        } else if (channel == GlimmerChannel::HEADER) {
            if (tok == kGlimmerSelfTokenId || tok == kGlimmerEqSelfTokenId) {
                header_is_self = true;
            } else if (tok == kGlimmerMessageTokenId) {
                if (header_is_self) {
                    channel = GlimmerChannel::SELF;
                    in_think = true;
                    think_guard.reset();
                } else {
                    channel = GlimmerChannel::USER;
                    in_think = false;
                    answer_tokens = 0;
                }
            }
        } else if (channel == GlimmerChannel::USER) {
            if (!is_control_token(tok, eos_id, eot_id)) {
                answer_tokens++;
            }
        }

        return overridden;
    }
};

} // namespace zako_glimmer_guard
