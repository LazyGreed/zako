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

static void test_batch_to_single_slot_restores_full_spec() {
    AdaptiveSpecConfig cfg;
    cfg.warmup_steps = 4;
    cfg.bypass_ema_threshold = 0.28f;
    cfg.ema_alpha = 0.30f;
    AdaptiveSpecController ctrl(cfg);

    // Run a B=8 batch that drives bucket B=5..10 into low-EMA bypass (k=0) and AR steps.
    for (int i = 0; i < 12; ++i) {
        int k = ctrl.recommended_draft_k(8);
        if (k > 0) ctrl.observe(8, k, 1, 35.0);
        else ctrl.observe_ar(8, 30.0);
    }
    assert(ctrl.recommended_draft_k(8) == 0);
    assert(ctrl.stats().p_ema < cfg.bypass_ema_threshold);

    // Transition B=8 -> B=1 MUST immediately restore full B=1 speculation (k = max_k = 7, verify_T = 8).
    assert(ctrl.recommended_draft_k(1) == ctrl.max_k_for_batch(1));
    assert(ctrl.recommended_verify_T(1) == cfg.max_verify_T);

    // Observing a B=1 spec step keeps full B=1 speculation and is not poisoned by stale B=8 EMA.
    int k_after = ctrl.observe(1, ctrl.recommended_draft_k(1), 5, 55.0);
    assert(k_after >= ctrl.initial_k_for_batch(1));
    assert(ctrl.stats().p_ema >= 0.50f);

    // Also verify B=12 compute-bound bypass -> B=1 (even via observe_ar(1)) restores full B=1 speculation.
    for (int i = 0; i < 6; ++i) {
        assert(ctrl.recommended_draft_k(12) == 0);
        ctrl.observe_ar(12, 42.0);
    }
    assert(ctrl.recommended_draft_k(1) == ctrl.max_k_for_batch(1));
    assert(ctrl.recommended_verify_T(1) == cfg.max_verify_T);
    int k_after_ar = ctrl.observe_ar(1, 20.0);
    assert(k_after_ar == ctrl.max_k_for_batch(1));
    assert(ctrl.recommended_draft_k(1) == ctrl.max_k_for_batch(1));

    // Verify B=12 -> B=4 drop upshifts immediately to initial_k_for_batch(4) == 4.
    ctrl.observe_ar(12, 42.0);
    assert(ctrl.recommended_draft_k(4) == ctrl.initial_k_for_batch(4));
    std::printf("[PASS] test_batch_to_single_slot_restores_full_spec\n");
}

static void test_b1_uncalibrated_latency_does_not_throttle() {
    AdaptiveSpecController ctrl;
    // Simulate DGX B=1 greedy decode with 65 ms wall-clock spec steps and no prior AR calibration.
    for (int i = 0; i < 20; ++i) {
        int k = ctrl.recommended_draft_k(1);
        assert(k >= ctrl.initial_k_for_batch(1));
        ctrl.observe(1, k, 5, 65.0);
    }
    assert(ctrl.recommended_draft_k(1) >= ctrl.initial_k_for_batch(1));
    std::printf("[PASS] test_b1_uncalibrated_latency_does_not_throttle\n");
}

static void assert_bounds(const AdaptiveSpecController& ctrl, int batch_size) {
    const int b = std::max(1, batch_size);
    const int k = ctrl.recommended_draft_k(b);
    assert(k >= 0 && k <= ctrl.max_k_for_batch(b));
    const int vt = ctrl.recommended_verify_T(b);
    assert(vt >= 1 && vt <= ctrl.config().max_verify_T);
    assert(ctrl.stats().p_ema >= 0.05f && ctrl.stats().p_ema <= 0.99f);
    assert(std::isfinite(ctrl.stats().rho_tok_per_ms));
}

static void test_measured_regime_shift_reanchors_rho() {
    AdaptiveSpecConfig cfg;
    cfg.warmup_steps = 100; // hold k while instrumenting rho
    AdaptiveSpecController ctrl(cfg);
    assert(ctrl.stats().rho_tok_per_ms > 0.0f);

    // Measured throughput > 2x the prior: re-anchor up instead of EMA crawling.
    ctrl.observe(1, 6, 7, 20.0);
    assert(std::fabs(ctrl.stats().rho_tok_per_ms - 7.0f / 20.0f) < 1e-5f);

    // Sudden latency regime shift (3x slower): re-anchor down.
    ctrl.observe(1, 6, 7, 60.0);
    assert(std::fabs(ctrl.stats().rho_tok_per_ms - 7.0f / 60.0f) < 1e-5f);

    // Small deviation stays on the normal EMA path.
    const float before = ctrl.stats().rho_tok_per_ms;
    ctrl.observe(1, 6, 7, 66.0);
    const float ema = 0.85f * before + 0.15f * (7.0f / 66.0f);
    assert(std::fabs(ctrl.stats().rho_tok_per_ms - ema) < 1e-4f);
    std::printf("[PASS] test_measured_regime_shift_reanchors_rho\n");
}

static void test_measured_rho_survives_switch() {
    AdaptiveSpecConfig cfg;
    cfg.warmup_steps = 0;
    cfg.hysteresis_streak = 1;
    AdaptiveSpecController ctrl(cfg);
    const uint64_t sw0 = ctrl.stats().switches;
    for (int i = 0; i < 20 && ctrl.stats().switches == sw0; ++i) {
        ctrl.observe(1, 6, 7, 20.0);
    }
    assert(ctrl.stats().switches > sw0);
    // Measured 7/20 = 0.35 must not be clobbered by the analytical model (~0.2).
    assert(ctrl.stats().rho_tok_per_ms > 0.30f);
    std::printf("[PASS] test_measured_rho_survives_switch\n");
}

static void test_default_path_model_rho_on_switch() {
    AdaptiveSpecConfig cfg;
    cfg.warmup_steps = 0;
    cfg.hysteresis_streak = 1;
    AdaptiveSpecController ctrl(cfg);
    const uint64_t sw0 = ctrl.stats().switches;
    for (int i = 0; i < 20 && ctrl.stats().switches == sw0; ++i) {
        ctrl.observe(1, 6, 7, 0.0);
    }
    assert(ctrl.stats().switches > sw0);
    // Unmeasured path keeps refreshing rho from the analytical model at the new k.
    const zako::AdaptiveSpecStats s = ctrl.stats();
    const float model_rho = AdaptiveSpecController::expected_gain(
                                s.cur_k <= 0 ? 1 : s.cur_k + 1, s.p_ema) /
                            std::max(1.0f, ctrl.estimate_latency_ms(1, s.cur_k));
    assert(std::fabs(s.rho_tok_per_ms - model_rho) < 1e-5f);
    std::printf("[PASS] test_default_path_model_rho_on_switch\n");
}

static void test_measured_acceptance_regimes_and_recovery() {
    AdaptiveSpecConfig cfg;
    cfg.warmup_steps = 4;
    cfg.bypass_ema_threshold = 0.28f;
    cfg.bypass_probe_interval = 8;
    cfg.ema_alpha = 0.30f;
    AdaptiveSpecController ctrl(cfg);

    // High-acceptance regime with measured (slightly slow) steps: promote, stay bounded.
    for (int i = 0; i < 12; ++i) {
        const int k = ctrl.recommended_draft_k(1);
        ctrl.observe(1, k, k + 1, 1.1 * ctrl.estimate_latency_ms(1, k));
        assert_bounds(ctrl, 1);
    }
    assert(ctrl.recommended_draft_k(1) == 7);

    // Regime shift: near-zero acceptance, slow measured steps -> bypass.
    int guard = 0;
    while (ctrl.recommended_draft_k(1) != 0 && guard++ < 20) {
        ctrl.observe(1, ctrl.recommended_draft_k(1), 1, 40.0);
        assert_bounds(ctrl, 1);
    }
    assert(ctrl.recommended_draft_k(1) == 0);
    assert(ctrl.stats().p_ema < cfg.bypass_ema_threshold);

    // Bypass probe, then regime recovery back to high acceptance.
    for (int i = 0; i < cfg.bypass_probe_interval; ++i) ctrl.observe_ar(1, 40.0);
    assert(ctrl.recommended_draft_k(1) == 2);
    for (int i = 0; i < 12; ++i) {
        const int k = ctrl.recommended_draft_k(1);
        if (k > 0) ctrl.observe(1, k, k + 1, 1.1 * ctrl.estimate_latency_ms(1, k));
        else for (int j = 0; j < cfg.bypass_probe_interval; ++j) ctrl.observe_ar(1, 40.0);
        assert_bounds(ctrl, 1);
    }
    assert(ctrl.recommended_draft_k(1) >= 4);
    assert(ctrl.stats().probe_steps >= 1);
    std::printf("[PASS] test_measured_acceptance_regimes_and_recovery\n");
}

static void test_invalid_samples_stay_bounded() {
    AdaptiveSpecController ctrl;
    const int bad_batches[] = {-3, 0, 1, 3, 8, 12, 64};
    const int bad_ks[]      = {-5, 0, 1, 3, 6, 9, 1000};
    for (int b : bad_batches) {
        for (int k : bad_ks) {
            ctrl.observe(b, k, 3, 20.0);
            assert_bounds(ctrl, b);
        }
    }
    const int bad_acc[] = {-10, 0, 1, 2, 7, 8, 5000};
    for (int a : bad_acc) {
        ctrl.observe(1, 6, a, 20.0);
        assert_bounds(ctrl, 1);
    }
    const double bad_ms[] = {-1.0, 0.0, 0.4, 1e9,
                             std::nan(""), -std::nan("")};
    for (double ms : bad_ms) {
        ctrl.observe(1, 6, 7, ms);
        assert_bounds(ctrl, 1);
        ctrl.observe_ar(1, ms);
        assert_bounds(ctrl, 1);
    }
    // Bucket 3 has cap 0: a bogus positive draft length must still land at k = 0.
    ctrl.observe(12, 1000, 1000, 20.0);
    assert(ctrl.recommended_draft_k(12) == 0);
    assert(ctrl.stats().p_ema <= 0.99f);
    std::printf("[PASS] test_invalid_samples_stay_bounded\n");
}

int main() {
    test_batch_ladder();
    test_dinkelbach_math();
    test_warmup_and_high_ema_promotion();
    test_low_ema_bypass_and_probe_recovery();
    test_hysteresis_blocks_single_step_thrash();
    test_batch_size_jump_clamps_immediately();
    test_batch_to_single_slot_restores_full_spec();
    test_b1_uncalibrated_latency_does_not_throttle();
    test_measured_regime_shift_reanchors_rho();
    test_measured_rho_survives_switch();
    test_default_path_model_rho_on_switch();
    test_measured_acceptance_regimes_and_recovery();
    test_invalid_samples_stay_bounded();
    std::printf("ALL ADAPTIVE SPEC TESTS PASSED!\n");
    return 0;
}
