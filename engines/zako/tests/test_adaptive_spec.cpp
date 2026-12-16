// Unit tests for zako::AdaptiveSpecController (HybridSpec / AdaSpec arXiv:2611.04055).
#include "../csrc/include/adaptive_spec_controller.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>

using zako::AdaptiveSpecConfig;
using zako::AdaptiveSpecController;

static void test_batch_ladder() {
    AdaptiveSpecController ctrl;
    // B = 1: init k = 6, max k = 7 (verify_T = 7..8)
    assert(ctrl.max_k_for_batch(1) == 7);
    assert(ctrl.initial_k_for_batch(1) == 6);
    assert(ctrl.recommended_draft_k(1) == 6);
    assert(ctrl.recommended_verify_T(1) == 7);

    // B = 2..4: max k = 4 (verify_T = 5)
    for (int b = 2; b <= 4; ++b) {
        assert(ctrl.max_k_for_batch(b) == 4);
        assert(ctrl.initial_k_for_batch(b) == 4);
        assert(ctrl.recommended_draft_k(b) == 4);
        assert(ctrl.recommended_verify_T(b) == 5);
    }

    // B = 5..10: max k = 3, init k = 2 (verify_T = 3..4)
    for (int b = 5; b <= 10; ++b) {
        assert(ctrl.max_k_for_batch(b) == 3);
        assert(ctrl.initial_k_for_batch(b) == 2);
        assert(ctrl.recommended_draft_k(b) == 3 || ctrl.recommended_draft_k(b) == 2);
    }

    // B > 10: compute-bound bypass (k = 0, verify_T = 1)
    assert(ctrl.max_k_for_batch(11) == 0);
    assert(ctrl.recommended_draft_k(11) == 0);
    assert(ctrl.recommended_verify_T(11) == 1);
    assert(ctrl.recommended_draft_k(16) == 0);
    std::printf("[PASS] test_batch_ladder\n");
}

static void test_dinkelbach_math() {
    AdaptiveSpecController ctrl;
    // G(1) == 1.0
    assert(std::fabs(AdaptiveSpecController::expected_gain(1, 0.5f) - 1.0f) < 1e-6f);
    // G(5) at p=0.5 = (1 - 0.5^5)/0.5 = 1.9375
    assert(std::fabs(AdaptiveSpecController::expected_gain(5, 0.5f) - 1.9375f) < 1e-5f);
    // At very high acceptance p=0.95, B=1, Dinkelbach score should favor k=7 over k=0 and k=2
    const float rho = 1.0f / ctrl.estimate_latency_ms(1, 0); // AR baseline throughput
    const float s0 = ctrl.dinkelbach_score(1, 0, 0.95f, rho);
    const float s2 = ctrl.dinkelbach_score(1, 2, 0.95f, rho);
    const float s7 = ctrl.dinkelbach_score(1, 7, 0.95f, rho);
    assert(std::fabs(s0) < 1e-5f); // G(1) - (1/L(1,0))*L(1,0) == 0
    assert(s7 > s2 && s2 > s0);

    // At very low acceptance p=0.05, B=1, AR bypass (k=0) must beat k=6 on Dinkelbach score
    const float s0_lo = ctrl.dinkelbach_score(1, 0, 0.05f, rho);
    const float s6_lo = ctrl.dinkelbach_score(1, 6, 0.05f, rho);
    assert(s0_lo > s6_lo);
    std::printf("[PASS] test_dinkelbach_math\n");
}

static void test_warmup_and_high_ema_promotion() {
    AdaptiveSpecConfig cfg;
    cfg.warmup_steps = 4;
    cfg.hysteresis_streak = 2;
    AdaptiveSpecController ctrl(cfg);

    // During warmup (steps 1..3), k must remain at initial_k = 6 even with 100% acceptance
    for (int i = 0; i < 3; ++i) {
        int k = ctrl.observe(1, 6, 7, 0.0);
        assert(k == 6);
    }
    // Continue feeding 100% acceptance: post-warmup + hysteresis promotes k=6 -> k=7 (verify_T=8)
    for (int i = 0; i < 8; ++i) {
        ctrl.observe(1, ctrl.recommended_draft_k(1), ctrl.recommended_draft_k(1) + 1, 0.0);
    }
    assert(ctrl.recommended_draft_k(1) == 7);
    assert(ctrl.recommended_verify_T(1) == 8);
    assert(ctrl.stats().p_ema > 0.90f);
    std::printf("[PASS] test_warmup_and_high_ema_promotion\n");
}

static void test_low_ema_bypass_and_probe_recovery() {
    AdaptiveSpecConfig cfg;
    cfg.warmup_steps = 4;
    cfg.bypass_ema_threshold = 0.28f;
    cfg.bypass_probe_interval = 8;
    cfg.ema_alpha = 0.30f;
    AdaptiveSpecController ctrl(cfg);

    // Feed persistent zero-draft-acceptance prose (n_acc = 1 out of 7)
    for (int i = 0; i < 10; ++i) {
        int k = ctrl.recommended_draft_k(1);
        if (k > 0) ctrl.observe(1, k, 1, 0.0);
        else ctrl.observe_ar(1, 0.0);
    }
    assert(ctrl.recommended_draft_k(1) == 0);
    assert(ctrl.recommended_verify_T(1) == 1);
    assert(ctrl.stats().p_ema < cfg.bypass_ema_threshold);

    // Run bypass_probe_interval AR steps -> controller should emit a k=2 probe
    for (int i = 0; i < cfg.bypass_probe_interval; ++i) {
        ctrl.observe_ar(1, 0.0);
    }
    assert(ctrl.recommended_draft_k(1) == 2);

    // Regime switches back to high-acceptance code (100% accepted on probes)
    for (int i = 0; i < 10; ++i) {
        int k = ctrl.recommended_draft_k(1);
        if (k > 0) {
            ctrl.observe(1, k, k + 1, 0.0);
        } else {
            for (int j = 0; j < cfg.bypass_probe_interval; ++j) ctrl.observe_ar(1, 0.0);
        }
    }
    assert(ctrl.recommended_draft_k(1) >= 4);
    assert(ctrl.stats().probe_steps >= 1);
    std::printf("[PASS] test_low_ema_bypass_and_probe_recovery\n");
}

static void test_hysteresis_blocks_single_step_thrash() {
    AdaptiveSpecConfig cfg;
    cfg.warmup_steps = 2;
    cfg.hysteresis_streak = 3;
    cfg.ema_alpha = 0.20f;
    AdaptiveSpecController ctrl(cfg);

    // Establish stable high-acceptance regime at k = 7
    for (int i = 0; i < 12; ++i) {
        int k = ctrl.recommended_draft_k(1);
        ctrl.observe(1, k, k + 1, 0.0);
    }
    assert(ctrl.recommended_draft_k(1) == 7);
    const uint64_t sw_before = ctrl.stats().switches;

    // Single bad step should NOT immediately thrash k down
    ctrl.observe(1, 7, 1, 0.0);
    assert(ctrl.recommended_draft_k(1) == 7);
    assert(ctrl.stats().switches == sw_before);
    std::printf("[PASS] test_hysteresis_blocks_single_step_thrash\n");
}

static void test_batch_size_jump_clamps_immediately() {
    AdaptiveSpecController ctrl;
    // Promote to k = 7 at B = 1
    for (int i = 0; i < 12; ++i) {
        int k = ctrl.recommended_draft_k(1);
        ctrl.observe(1, k, k + 1, 0.0);
    }
    assert(ctrl.recommended_draft_k(1) == 7);

    // Jump to B = 3 -> immediately clamps to <= 4
    assert(ctrl.recommended_draft_k(3) == 4);
    ctrl.observe(3, 4, 5, 0.0);
    assert(ctrl.recommended_draft_k(3) <= 4);

    // Jump to B = 8 -> immediately clamps to <= 3
    assert(ctrl.recommended_draft_k(8) <= 3);
    ctrl.observe(8, ctrl.recommended_draft_k(8), ctrl.recommended_draft_k(8) + 1, 0.0);
    assert(ctrl.recommended_draft_k(8) <= 3);

    // Jump to B = 12 -> immediately bypasses to k = 0
    assert(ctrl.recommended_draft_k(12) == 0);
    ctrl.observe(12, 0, 1, 0.0);
    assert(ctrl.recommended_draft_k(12) == 0);
    std::printf("[PASS] test_batch_size_jump_clamps_immediately\n");
}

int main() {
    test_batch_ladder();
    test_dinkelbach_math();
    test_warmup_and_high_ema_promotion();
    test_low_ema_bypass_and_probe_recovery();
    test_hysteresis_blocks_single_step_thrash();
    test_batch_size_jump_clamps_immediately();
    std::printf("ALL ADAPTIVE SPEC TESTS PASSED!\n");
    return 0;
}
