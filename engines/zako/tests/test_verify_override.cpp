// Unit tests for zako::explicit_verify_T / zako::adaptive_verify_T policy.
#include "../csrc/include/verify_override.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <optional>

using zako::adaptive_verify_T;
using zako::adaptive_zero_draft;
using zako::explicit_verify_T;
using zako::parse_verify_T;

static void test_parse() {
    assert(parse_verify_T(nullptr) == std::nullopt);
    assert(parse_verify_T("") == std::nullopt);
    assert(parse_verify_T("junk") == std::nullopt);
    assert(parse_verify_T("1") == std::nullopt);
    assert(parse_verify_T("9") == std::nullopt);
    assert(parse_verify_T("4x") == std::nullopt);
    assert(parse_verify_T("2") == 2);
    assert(parse_verify_T("8") == 8);
    assert(parse_verify_T(" 4 ") == 4);
    std::printf("[PASS] test_parse\n");
}

static void test_precedence() {
    // CLI wins over both env vars.
    assert(explicit_verify_T(std::optional<int>(6), "3", "2") == 6);
    // ZAKO_DF_VERIFY_T wins over BW_VERIFY_T.
    assert(explicit_verify_T(std::nullopt, "3", "2") == 3);
    // Invalid ZAKO_DF_VERIFY_T falls through to BW_VERIFY_T.
    assert(explicit_verify_T(std::nullopt, "9", "2") == 2);
    assert(explicit_verify_T(std::nullopt, "junk", "5") == 5);
    // Invalid CLI does not block valid env values.
    assert(explicit_verify_T(std::optional<int>(1), "3", "2") == 3);
    // Nothing valid: no override, defaults stay unchanged.
    assert(explicit_verify_T(std::nullopt, nullptr, nullptr) == std::nullopt);
    assert(explicit_verify_T(std::nullopt, "1", "9") == std::nullopt);
    std::printf("[PASS] test_precedence\n");
}

static void test_env_wrapper() {
    unsetenv("ZAKO_DF_VERIFY_T");
    unsetenv("BW_VERIFY_T");
    assert(explicit_verify_T() == std::nullopt);
    assert(explicit_verify_T(false, 4) == std::nullopt);

    setenv("BW_VERIFY_T", "5", 1);
    assert(explicit_verify_T() == 5);
    assert(explicit_verify_T(false, 4) == 5);

    setenv("ZAKO_DF_VERIFY_T", "3", 1);
    assert(explicit_verify_T() == 3);
    assert(explicit_verify_T(true, 7) == 7);

    setenv("ZAKO_DF_VERIFY_T", "0", 1);
    assert(explicit_verify_T() == 5);

    unsetenv("ZAKO_DF_VERIFY_T");
    unsetenv("BW_VERIFY_T");
    std::printf("[PASS] test_env_wrapper\n");
}

static void test_zero_draft_respects_explicit() {
    // Adaptive wants AR (zero draft): veto DFlash only without an explicit width.
    assert(adaptive_zero_draft(std::nullopt, 0));
    assert(!adaptive_zero_draft(std::optional<int>(4), 0));
    assert(!adaptive_zero_draft(std::nullopt, 3));
    // Invalid env values are not explicit and cannot mask the LAMQ default T=8.
    const auto invalid = explicit_verify_T(std::nullopt, "0", "junk");
    assert(invalid == std::nullopt);
    assert(adaptive_zero_draft(invalid, 0));
    assert(adaptive_verify_T(invalid, 8, 8) == 8);
    // Explicit width survives a zero-draft recommendation.
    assert(adaptive_verify_T(explicit_verify_T(std::optional<int>(4), "0", nullptr), 1, 8) == 4);
    std::printf("[PASS] test_zero_draft_respects_explicit\n");
}

static void test_adaptive_cannot_override_explicit() {
    const int max_T = 8;
    // No override: adaptive recommendation is honored (clamped).
    assert(adaptive_verify_T(std::nullopt, 7, max_T) == 7);
    assert(adaptive_verify_T(std::nullopt, 1, max_T) == 2);
    // Explicit CLI/env value is preserved even when adaptive wants another T.
    assert(adaptive_verify_T(std::optional<int>(2), 7, max_T) == 2);
    assert(adaptive_verify_T(std::optional<int>(8), 3, max_T) == 8);
    // Invalid env values do not count as explicit.
    assert(adaptive_verify_T(explicit_verify_T(std::nullopt, "9", "junk"), 6, max_T) == 6);
    std::printf("[PASS] test_adaptive_cannot_override_explicit\n");
}

int main() {
    test_parse();
    test_precedence();
    test_env_wrapper();
    test_zero_draft_respects_explicit();
    test_adaptive_cannot_override_explicit();
    std::printf("all verify_override tests passed\n");
    return 0;
}
