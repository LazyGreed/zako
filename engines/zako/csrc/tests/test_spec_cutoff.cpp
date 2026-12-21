// Host unit tests for zako::DynamicSpecCutoff (ZAKO_SPEC_MAX_BATCH + rolling low-acceptance bypass + probe recovery).
#include "../include/adaptive_spec_controller.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>

using zako::DynamicSpecCutoff;
using zako::DynamicSpecCutoffConfig;

static void test_batch_size_cutoff_default() {
    DynamicSpecCutoff cutoff;
    assert(cutoff.config().max_batch == 8);

    // Fast path: B = 1..=8 allowed
    for (int b = 1; b <= 8; ++b) {
        assert(cutoff.allows_batch(b));
        assert(cutoff.should_spec(b));
    }
    // B > 8 bypassed
    for (int b : {9, 10, 12, 16, 32}) {
        assert(!cutoff.allows_batch(b));
        assert(!cutoff.should_spec(b));
        cutoff.observe_ar(b);
    }
    assert(cutoff.stats().batch_cutoff_steps == 5);
    assert(!cutoff.stats().bypassed);

    // Dropping back to B <= 8 immediately re-enables spec decode
    assert(cutoff.should_spec(8));
    assert(cutoff.should_spec(1));
    std::printf("[PASS] test_batch_size_cutoff_default\n");
}

static void test_batch_size_cutoff_unlimited_and_custom() {
    DynamicSpecCutoffConfig unlimited_cfg;
    unlimited_cfg.max_batch = 0; // 0 = unlimited / always-on
    DynamicSpecCutoff unlimited(unlimited_cfg);
    for (int b : {1, 4, 8, 9, 16, 64}) {
        assert(unlimited.allows_batch(b));
        assert(unlimited.should_spec(b));
    }

    DynamicSpecCutoffConfig custom_cfg;
    custom_cfg.max_batch = 4;
    DynamicSpecCutoff custom(custom_cfg);
    assert(custom.should_spec(4));
    assert(!custom.should_spec(5));
    std::printf("[PASS] test_batch_size_cutoff_unlimited_and_custom\n");
}

static void test_low_acceptance_bypass_and_probe_recovery() {
    DynamicSpecCutoffConfig cfg;
    cfg.max_batch = 8;
    cfg.min_mean_accepted_draft = 0.50f;
    cfg.accept_window = 6;
    cfg.probe_interval = 4;
    DynamicSpecCutoff cutoff(cfg);

    // Fill window with low acceptance (< 0.50 draft tokens/step); must not bypass before window fills
    for (int i = 0; i < cfg.accept_window - 1; ++i) {
        assert(cutoff.should_spec(4));
        cutoff.observe_spec(4, 0.25f);
        assert(!cutoff.stats().bypassed);
    }
    // Completing the window triggers bypass
    cutoff.observe_spec(4, 0.25f);
    assert(cutoff.stats().bypassed);
    assert(cutoff.stats().bypass_triggers == 1);
    assert(!cutoff.should_spec(4));

    // AR steps below probe_interval stay bypassed
    for (int i = 0; i < cfg.probe_interval - 1; ++i) {
        cutoff.observe_ar(4);
        assert(!cutoff.should_spec(4));
    }
    // At probe_interval, recovery probe is scheduled
    cutoff.observe_ar(4);
    assert(cutoff.should_spec(4));

    // Failed probe (still low acceptance) keeps bypass active and resets streak
    cutoff.observe_spec(4, 0.10f);
    assert(cutoff.stats().bypassed);
    assert(cutoff.stats().probe_steps == 1);
    assert(cutoff.stats().probe_recoveries == 0);
    assert(!cutoff.should_spec(4));

    // Wait another probe_interval AR steps -> probe again
    for (int i = 0; i < cfg.probe_interval; ++i) {
        cutoff.observe_ar(4);
    }
    assert(cutoff.should_spec(4));

    // Successful probe (>= 0.50 draft tokens) clears bypass and re-seeds window
    cutoff.observe_spec(4, 2.5f);
    assert(!cutoff.stats().bypassed);
    assert(cutoff.stats().probe_steps == 2);
    assert(cutoff.stats().probe_recoveries == 1);
    assert(cutoff.should_spec(4));
    assert(std::fabs(cutoff.stats().rolling_mean_draft - 2.5f) < 1e-5f);
    std::printf("[PASS] test_low_acceptance_bypass_and_probe_recovery\n");
}

static void test_single_slot_bypass_and_multislot_drop_restore() {
    DynamicSpecCutoffConfig cfg;
    cfg.max_batch = 8;
    cfg.min_mean_accepted_draft = 0.50f;
    cfg.accept_window = 4;
    cfg.probe_interval = 3;
    DynamicSpecCutoff cutoff(cfg);

    // Multi-slot B=6 enters low-acceptance bypass
    for (int i = 0; i < 4; ++i) cutoff.observe_spec(6, 0.0f);
    assert(cutoff.stats().bypassed);
    assert(!cutoff.should_spec(6));

    // Dropping to single-slot B=1 immediately restores spec decode (never throttled by stale multi-slot bypass)
    assert(cutoff.should_spec(1));
    cutoff.observe_spec(1, 3.0f);
    assert(!cutoff.stats().bypassed);
    assert(cutoff.should_spec(1));

    // Single-slot B=1 itself entering low-acceptance bypass DOES stay bypassed until probe_interval
    for (int i = 0; i < 4; ++i) cutoff.observe_spec(1, 0.0f);
    assert(cutoff.stats().bypassed);
    assert(!cutoff.should_spec(1));
    for (int i = 0; i < 3; ++i) cutoff.observe_ar(1);
    assert(cutoff.should_spec(1));
    cutoff.observe_spec(1, 1.5f);
    assert(!cutoff.stats().bypassed);
    std::printf("[PASS] test_single_slot_bypass_and_multislot_drop_restore\n");
}

static void test_env_parsing_and_invalid_inputs() {
    setenv("ZAKO_SPEC_MAX_BATCH", "0", 1);
    setenv("ZAKO_SPEC_MIN_ACCEPT", "0.75", 1);
    setenv("ZAKO_SPEC_ACCEPT_WINDOW", "12", 1);
    setenv("ZAKO_SPEC_PROBE_INTERVAL", "24", 1);
    auto cfg = DynamicSpecCutoffConfig::from_env();
    assert(cfg.max_batch == 0);
    assert(std::fabs(cfg.min_mean_accepted_draft - 0.75f) < 1e-5f);
    assert(cfg.accept_window == 12);
    assert(cfg.probe_interval == 24);

    // Invalid / negative values fall back to defaults cleanly
    setenv("ZAKO_SPEC_MAX_BATCH", "-5", 1);
    setenv("ZAKO_SPEC_MIN_ACCEPT", "nan", 1);
    setenv("ZAKO_SPEC_ACCEPT_WINDOW", "999", 1);
    setenv("ZAKO_SPEC_PROBE_INTERVAL", "-1", 1);
    auto def_cfg = DynamicSpecCutoffConfig::from_env();
    assert(def_cfg.max_batch == 8);
    assert(std::fabs(def_cfg.min_mean_accepted_draft - 0.50f) < 1e-5f);
    assert(def_cfg.accept_window == 8);
    assert(def_cfg.probe_interval == 16);

    unsetenv("ZAKO_SPEC_MAX_BATCH");
    unsetenv("ZAKO_SPEC_MIN_ACCEPT");
    unsetenv("ZAKO_SPEC_ACCEPT_WINDOW");
    unsetenv("ZAKO_SPEC_PROBE_INTERVAL");

    // NaN / negative observations stay finite and safe
    DynamicSpecCutoff cutoff;
    cutoff.observe_spec(-1, std::nanf(""));
    cutoff.observe_spec(0, -5.0f);
    assert(std::isfinite(cutoff.stats().rolling_mean_draft));
    assert(cutoff.stats().rolling_mean_draft >= 0.0f);
    std::printf("[PASS] test_env_parsing_and_invalid_inputs\n");
}

int main() {
    test_batch_size_cutoff_default();
    test_batch_size_cutoff_unlimited_and_custom();
    test_low_acceptance_bypass_and_probe_recovery();
    test_single_slot_bypass_and_multislot_drop_restore();
    test_env_parsing_and_invalid_inputs();
    std::printf("ALL DYNAMIC SPEC CUTOFF TESTS PASSED!\n");
    return 0;
}
