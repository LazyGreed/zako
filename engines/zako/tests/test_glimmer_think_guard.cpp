#include <cassert>
#include <cstdio>
#include <vector>
#include "glimmer_think_guard.hpp"

using namespace zako_glimmer_guard;

int main() {
    // 1. Regression for niah_4096 empty content:
    //    `to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>`
    //    Header tokens after `<|eom|>` MUST NOT increment `answer_tokens`, so
    //    `<|eot|>` right after `to=user<|message|>` is caught by the guard.
    {
        GlimmerTurnState st;
        std::vector<int32_t> prompt = {200000, kGlimmerStartTokenId, 140680}; // <|start|>assistant
        st.init(prompt);
        assert(st.channel == GlimmerChannel::HEADER);
        assert(!st.in_think);
        assert(st.should_guard_premature_eos(0, 128));

        // Emit ` to`, `=self`, `<|message|>`
        int32_t toks_self_hdr[] = {328, kGlimmerEqSelfTokenId, kGlimmerMessageTokenId};
        uint32_t comp = 0;
        for (int32_t t : toks_self_hdr) {
            int32_t tok = t;
            assert(!st.apply(100, kGlimmerEosTokenId, kGlimmerEotTokenId, tok));
            comp++;
        }
        assert(st.channel == GlimmerChannel::SELF);
        assert(st.in_think);
        assert(st.should_guard_premature_eos(comp, 128));

        // Emit 3 reasoning tokens + `<|eom|>`
        for (int32_t t : {100, 101, 102, kGlimmerEomTokenId}) {
            int32_t tok = t;
            assert(!st.apply(100, kGlimmerEosTokenId, kGlimmerEotTokenId, tok));
            comp++;
        }
        assert(st.saw_think_end);
        assert(!st.in_think);
        assert(st.channel == GlimmerChannel::HEADER);
        assert(st.answer_tokens == 0);

        // Emit 5 turn-header tokens: `<|start|>`, `assistant`, ` to`, `=user`, `<|message|>`
        for (int32_t t : {kGlimmerStartTokenId, 140680, 328, 76976, kGlimmerMessageTokenId}) {
            int32_t tok = t;
            assert(!st.apply(100, kGlimmerEosTokenId, kGlimmerEotTokenId, tok));
            comp++;
        }
        assert(st.channel == GlimmerChannel::USER);
        assert(st.answer_tokens == 0);
        // Immediate <|eot|> right after to=user<|message|> MUST be guarded!
        assert(st.should_guard_premature_eos(comp, 128));

        // After 1 real answer token, <|eot|> MUST be allowed!
        int32_t ans = 4242;
        assert(!st.apply(100, kGlimmerEosTokenId, kGlimmerEotTokenId, ans));
        comp++;
        assert(st.answer_tokens == 1);
        assert(!st.should_guard_premature_eos(comp, 128));
    }

    // 2. Direct `to=user<|message|>` reply without `to=self` under think_budget > 0:
    //    Must never enter SELF, must never force `<|eom|>`, and must allow `<|eot|>`.
    {
        GlimmerTurnState st;
        std::vector<int32_t> prompt = {200000, kGlimmerStartTokenId, 140680};
        st.init(prompt);
        uint32_t comp = 0;
        for (int32_t t : {328, 76976, kGlimmerMessageTokenId}) {
            int32_t tok = t;
            assert(!st.apply(4, kGlimmerEosTokenId, kGlimmerEotTokenId, tok));
            comp++;
        }
        assert(st.channel == GlimmerChannel::USER);
        assert(!st.in_think);
        for (int i = 0; i < 10; ++i) {
            int32_t tok = 500 + i;
            assert(!st.apply(4, kGlimmerEosTokenId, kGlimmerEotTokenId, tok));
            assert(tok == 500 + i);
            comp++;
        }
        assert(st.answer_tokens == 10);
        assert(!st.should_guard_premature_eos(comp, 128));
    }

    // 3. Thinking disabled prompt ending with `to=user<|message|>`:
    //    Starts directly in USER, does not guard <|eot|> after answer.
    {
        GlimmerTurnState st;
        std::vector<int32_t> prompt = {200000, kGlimmerStartTokenId, 140680, 328, 76976, kGlimmerMessageTokenId};
        st.init(prompt);
        assert(st.channel == GlimmerChannel::USER);
        assert(!st.should_guard_premature_eos(0, 64));
        int32_t tok = 999;
        assert(!st.apply(0, kGlimmerEosTokenId, kGlimmerEotTokenId, tok));
        assert(st.answer_tokens == 1);
    }

    // 4. Think budget exhaustion forces `<|eom|>` and transitions to HEADER cleanly.
    {
        GlimmerTurnState st;
        std::vector<int32_t> prompt = {200000, kGlimmerStartTokenId, 140680};
        st.init(prompt);
        for (int32_t t : {328, kGlimmerEqSelfTokenId, kGlimmerMessageTokenId}) {
            int32_t tok = t;
            st.apply(3, kGlimmerEosTokenId, kGlimmerEotTokenId, tok);
        }
        assert(st.channel == GlimmerChannel::SELF);
        for (int i = 0; i < 3; ++i) {
            int32_t tok = 1000 + i;
            assert(!st.apply(3, kGlimmerEosTokenId, kGlimmerEotTokenId, tok));
        }
        int32_t tok = 1003;
        assert(st.apply(3, kGlimmerEosTokenId, kGlimmerEotTokenId, tok));
        assert(tok == kGlimmerEomTokenId);
        assert(st.saw_think_end);
        assert(st.channel == GlimmerChannel::HEADER);
        assert(st.answer_tokens == 0);
    }

    std::printf("test_glimmer_think_guard: PASS\n");
    return 0;
}
