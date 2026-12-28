// Host unit tests for zako_grammar::JsonGrammarMask strict tool_choice modes
// (TOOL_CALL_GEMMA4 and TOOL_CALL_QWEN) + backwards-compatible JSON modes.
#include <cassert>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "../include/gpu_grammar_mask.cuh"

using zako_grammar::GrammarMode;
using zako_grammar::JsonGrammarMask;
using zako_grammar::grammar_mode_from_u8;

static std::vector<std::string> build_test_vocab() {
    return {
        "<eos>",                       // 0 (EOS)
        "<|tool_call>",                // 1
        "call:",                       // 2
        "get_weather",                 // 3
        "get_time",                    // 4
        "evil_tool",                   // 5
        "{",                           // 6
        "\"city\"",                    // 7
        ":",                           // 8
        "\"Phnom Penh\"",              // 9
        "}",                           // 10
        "<tool_call|>",                // 11
        "<tool_call>",                 // 12
        "{\"name\":\"",                // 13
        "\",\"arguments\":",           // 14
        "}</tool_call>",               // 15
        "Hello world",                 // 16
        "\"",                          // 17
        "city",                        // 18
        "<|\"|>",                      // 19
        "Phnom Penh",                  // 20
    };
}

static bool bit_set(const std::vector<uint32_t>& mask, int tid) {
    return (mask[static_cast<size_t>(tid >> 5)] & (1u << (tid & 31))) != 0u;
}

static void test_gemma4_named_tool_choice() {
    auto vocab = build_test_vocab();
    JsonGrammarMask g;
    g.init(vocab, {0});
    g.reset(GrammarMode::TOOL_CALL_GEMMA4, {"get_weather"});

    std::vector<uint32_t> mask(static_cast<size_t>(g.mask_words()), 0);
    assert(!g.can_finish());
    g.build_bitmask(mask.data());
    assert(bit_set(mask, 1));   // <|call> allowed
    assert(!bit_set(mask, 0));  // EOS blocked
    assert(!bit_set(mask, 16)); // plain prose blocked

    assert(g.advance(1)); // <|call>
    assert(g.advance(2)); // call:

    g.build_bitmask(mask.data());
    assert(bit_set(mask, 3));  // get_weather allowed
    assert(!bit_set(mask, 4)); // get_time blocked (only get_weather allowed)
    assert(!bit_set(mask, 5)); // evil_tool blocked

    assert(g.advance(3));  // get_weather
    assert(g.advance(6));  // {
    assert(g.advance(7));  // "city"
    assert(g.advance(8));  // :
    assert(g.advance(9));  // "Phnom Penh"
    assert(g.advance(10)); // }
    assert(!g.can_finish()); // must emit <call|> before EOS!

    g.build_bitmask(mask.data());
    assert(bit_set(mask, 11)); // <call|> allowed
    assert(!bit_set(mask, 0)); // EOS still blocked

    assert(g.advance(11)); // <tool_call|>
    assert(g.can_finish());
    assert(g.is_done());

    g.build_bitmask(mask.data());
    assert(bit_set(mask, 0)); // EOS now allowed
    assert(g.advance(0));

    // Also verify Gemma 4 native unquoted keys + <|"|> string delimiters!
    g.reset(GrammarMode::TOOL_CALL_GEMMA4, {"get_weather"});
    assert(g.advance(1));  // <|tool_call>
    assert(g.advance(2));  // call:
    assert(g.advance(3));  // get_weather
    assert(g.advance(6));  // {
    assert(g.advance(18)); // city (unquoted)
    assert(g.advance(8));  // :
    assert(g.advance(19)); // <|"|>
    assert(g.advance(20)); // Phnom Penh
    assert(g.advance(19)); // <|"|>
    assert(g.advance(10)); // }
    assert(g.advance(11)); // <tool_call|>
    assert(g.can_finish());
    assert(g.is_done());
}

static void test_gemma4_required_multiple_tools() {
    auto vocab = build_test_vocab();
    JsonGrammarMask g;
    g.init(vocab, {0});
    g.reset(GrammarMode::TOOL_CALL_GEMMA4, {"get_weather", "get_time"});

    assert(g.advance(1)); // <|call>
    assert(g.advance(2)); // call:
    assert(g.can_accept_token(3));  // get_weather
    assert(g.can_accept_token(4));  // get_time
    assert(!g.can_accept_token(5)); // evil_tool rejected
    assert(g.advance(4));           // get_time
    assert(g.advance(6));           // {
    assert(g.advance(10));          // }
    assert(g.advance(11));          // <call|>
    assert(g.can_finish());
}

static void test_qwen_tool_choice() {
    auto vocab = build_test_vocab();
    JsonGrammarMask g;
    g.init(vocab, {0});
    g.reset(GrammarMode::TOOL_CALL_QWEN, {"get_weather"});

    assert(!g.can_accept_token(16)); // plain prose rejected
    assert(!g.can_accept_token(0));  // EOS rejected
    assert(g.advance(12));           // <tool_call>
    assert(g.advance(13));           // {"name":"
    assert(g.can_accept_token(3));   // get_weather allowed
    assert(!g.can_accept_token(4));  // get_time blocked
    assert(g.advance(3));            // get_weather
    assert(g.advance(14));           // ","arguments":
    assert(g.advance(6));            // {
    assert(g.advance(7));            // "city"
    assert(g.advance(8));            // :
    assert(g.advance(9));            // "Phnom Penh"
    assert(g.advance(10));           // }
    assert(!g.can_finish());         // must emit }</tool_call>
    assert(g.advance(15));           // }</tool_call>
    assert(g.can_finish());
    assert(g.advance(0));            // EOS
}

static void test_json_object_still_restricts_keys() {
    auto vocab = build_test_vocab();
    JsonGrammarMask g;
    g.init(vocab, {0});
    g.reset(GrammarMode::JSON_OBJECT, {"city"});

    assert(grammar_mode_from_u8(1) == GrammarMode::JSON_OBJECT);
    assert(grammar_mode_from_u8(3) == GrammarMode::TOOL_CALL_GEMMA4);
    assert(grammar_mode_from_u8(4) == GrammarMode::TOOL_CALL_QWEN);

    assert(g.advance(6));  // {
    assert(g.advance(7));  // "city"
    assert(g.advance(8));  // :
    assert(g.advance(9));  // "Phnom Penh"
    assert(g.advance(10)); // }
    assert(g.can_finish());
}

static void test_json_object_no_leading_ws_and_ws_cap() {
    std::vector<std::string> vocab = {
        "<eos>", " ", "\n", "{", "\"ok\"", ":", "true", "}"
    };
    JsonGrammarMask g;
    g.init(vocab, {0});
    g.reset(GrammarMode::JSON_OBJECT, {});

    // Leading whitespace must be rejected before root '{'
    assert(!g.can_accept_token(1)); // " "
    assert(!g.can_accept_token(2)); // "\n"
    assert(g.can_accept_token(3));  // "{"
    assert(g.advance(3));

    // Structural whitespace inside object capped at kMaxWsRun (4 bytes)
    for (int i = 0; i < JsonGrammarMask::kMaxWsRun; ++i) {
        assert(g.can_accept_token(1));
        assert(g.advance(1));
    }
    assert(!g.can_accept_token(1)); // 5th consecutive ws rejected
    assert(!g.can_accept_token(2));
    assert(g.can_accept_token(4));  // ""ok""
    assert(g.advance(4));
    // Non-ws resets ws_run
    assert(g.can_accept_token(1));
    assert(g.advance(1));
    assert(g.advance(5)); // :
    assert(g.advance(6)); // true
    assert(g.advance(7)); // }
    assert(g.can_finish());
}

static void test_json_object_pretty_printed_nested() {
    std::vector<std::string> vocab = {
        "<eos>", "{", "\n    ", "\"a\"", ":", " ", "\n        ", "\"b\"", "1", "}", "\n"
    };
    JsonGrammarMask g;
    g.init(vocab, {0});
    g.reset(GrammarMode::JSON_OBJECT, {});
    assert(g.advance(1));  // {
    assert(g.advance(2));  // "\n    " (5 bytes, valid 4-space indent)
    assert(g.advance(3));  // "a"
    assert(g.advance(4));  // :
    assert(g.advance(5));  // " "
    assert(g.advance(1));  // {
    assert(g.advance(6));  // "\n        " (9 bytes, valid nested 8-space indent)
    assert(g.advance(7));  // "b"
    assert(g.advance(4));  // :
    assert(g.advance(8));  // 1
    assert(g.advance(2));  // "\n    "
    assert(g.advance(9));  // }
    assert(g.advance(10)); // "\n"
    assert(g.advance(9));  // }
    assert(g.can_finish());
}


static void test_gemma4_typed_tool_params_block_nested_object() {
    auto vocab = build_test_vocab();
    JsonGrammarMask g;
    g.init(vocab, {0});
    g.reset(GrammarMode::TOOL_CALL_GEMMA4, {"get_weather|city=s"});

    // Unquoted bare key path: <|tool_call>call:get_weather{city:<|"|>Phnom Penh<|"|>}
    assert(g.advance(1));  // <|tool_call>
    assert(g.advance(2));  // call:
    assert(g.can_accept_token(3));  // get_weather
    assert(!g.can_accept_token(4)); // get_time blocked
    assert(g.advance(3));  // get_weather
    assert(g.advance(6));  // {
    assert(g.advance(18)); // city (bare key)
    assert(g.advance(8));  // :
    assert(!g.can_accept_token(6)); // '{' MUST be blocked for string param!
    assert(g.can_accept_token(17)); // '"' allowed
    assert(g.can_accept_token(19)); // <|"|> allowed
    assert(g.advance(19)); // <|"|>
    assert(g.advance(20)); // Phnom Penh
    assert(g.advance(19)); // <|"|>
    assert(g.advance(10)); // }
    assert(g.advance(11)); // <tool_call|>
    assert(g.can_finish());

    // Quoted key path: <|tool_call>call:get_weather{"city":"Phnom Penh"}<tool_call|>
    g.reset(GrammarMode::TOOL_CALL_GEMMA4, {"get_weather|city=s"});
    assert(g.advance(1));  // <|tool_call>
    assert(g.advance(2));  // call:
    assert(g.advance(3));  // get_weather
    assert(g.advance(6));  // {
    assert(g.advance(7));  // "city"
    assert(g.advance(8));  // :
    assert(!g.can_accept_token(6)); // '{' blocked for quoted string param too!
    assert(g.can_accept_token(9));  // "Phnom Penh" allowed
    assert(g.advance(9));
    assert(g.advance(10)); // }
    assert(g.advance(11)); // <tool_call|>
    assert(g.can_finish());
}

int main() {
    test_gemma4_named_tool_choice();
    test_gemma4_required_multiple_tools();
    test_qwen_tool_choice();
    test_json_object_still_restricts_keys();
    test_json_object_no_leading_ws_and_ws_cap();
    test_json_object_pretty_printed_nested();
    test_gemma4_typed_tool_params_block_nested_object();
    std::cout << "test_tool_choice_grammar: ALL 7 TESTS PASSED\n";
    return 0;
}
