#pragma once
// HybridSpec / AdaSpec (arXiv:2611.04055) Batch-Size & EMA-Acceptance-Aware
// Adaptive Speculative Verify Length Controller.
//
// 100% lossless: only adapts the draft length k (verify window M = k + 1, or k = 0
// for pure autoregressive bypass). Target distribution is never altered.
//
// Core model:
//   - Batch-size-aware verify length ladder:
//       B == 1       -> k in {0, 2, 4, 6, 7} (init k = 6)
//       B in [2, 4]  -> k in {0, 2, 4}       (init k = 4)
//       B in [5, 10] -> k in {0, 2, 3}       (init k = 2)
//       B > 10       -> k = 0 (compute-bound bypass)
//   - Expected accepted tokens (geometric acceptance with EMA p):
//       G(M) = (1 - p^M) / (1 - p)   for M = k + 1 (G(1) = 1.0)
//   - Latency model L(B, k):
//       L(B, 0) = base_ms(B)
//       L(B, k) = base_ms(B) + draft_overhead_ms + slope_ms(B) * k
//   - Dinkelbach fractional-programming score at current throughput rho (tok/ms):
//       S(M) = G(M) - rho * L(B, k)
//   - Warmup + Hysteresis + Low-EMA prose bypass (k = 0) with periodic probe recovery.

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace zako {

struct AdaptiveSpecConfig {
    int   max_verify_T          = 8;     // Maximum verify tokens M = k + 1 (clamped to [2, 8])
    int   warmup_steps          = 4;     // Steps to collect EMA before switching away from initial k
    int   hysteresis_streak     = 2;     // Consecutive steps a new k must win before switching
    float hysteresis_margin     = 0.03f; // Relative Dinkelbach score margin (+3% over current k)
    float ema_alpha             = 0.20f; // EMA smoothing factor for per-token acceptance probability p
    float init_p_ema            = 0.72f; // Initial prior acceptance probability
    float bypass_ema_threshold  = 0.28f; // Below this p_ema (post-warmup), bypass spec decode (k = 0)
    int   bypass_probe_interval = 16;    // AR steps in bypass before probing k = 2 for regime change
    // Default latency model priors (ms); online EWMA refines base/slope when step_ms > 0 is passed
    float ar_base_ms            = 18.0f; // B=1 autoregressive step latency
    float batch_base_slope_ms   = 1.8f;  // Extra base latency per additional batch item
    float draft_overhead_ms     = 2.2f;  // Fixed DFlash2 draft pass overhead
    float verify_slope_b1_ms    = 1.1f;  // Extra verify latency per draft token at B=1
    float verify_slope_batch_ms = 0.75f; // Additional per-draft-token latency per extra batch item
    float lat_ema_alpha         = 0.15f; // EWMA smoothing for online latency updates
};

struct AdaptiveSpecStats {
    uint64_t total_steps     = 0;
    uint64_t spec_steps      = 0;
    uint64_t bypass_steps    = 0;
    uint64_t probe_steps     = 0;
    uint64_t switches        = 0;
    float    p_ema           = 0.72f;
    float    rho_tok_per_ms  = 0.0f;
    int      cur_k           = 6;
    int      last_batch_size = 1;
};

class AdaptiveSpecController {
public:
    explicit AdaptiveSpecController(const AdaptiveSpecConfig& cfg = AdaptiveSpecConfig{})
        : cfg_(cfg) {
        reset();
    }

    void reset() {
        cfg_.max_verify_T = std::clamp(cfg_.max_verify_T, 2, 8);
        p_ema_            = std::clamp(cfg_.init_p_ema, 0.05f, 0.99f);
        ar_base_ms_       = std::max(1.0f, cfg_.ar_base_ms);
        verify_slope_b1_  = std::max(0.1f, cfg_.verify_slope_b1_ms);
        last_batch_size_  = 1;
        cur_k_            = initial_k_for_batch(1);
        pending_k_        = -1;
        pending_streak_   = 0;
        total_steps_      = 0;
        spec_steps_       = 0;
        bypass_steps_     = 0;
        probe_steps_      = 0;
        switches_         = 0;
        bypass_ar_streak_ = 0;
        rho_              = expected_gain(cur_k_ + 1, p_ema_) /
                            std::max(1.0f, estimate_latency_ms(1, cur_k_));
    }

    void set_max_verify_T(int max_vt) {
        cfg_.max_verify_T = std::clamp(max_vt, 2, 8);
        cur_k_ = std::min(cur_k_, max_k_for_batch(last_batch_size_));
    }

    // Batch-size-aware maximum draft length k (verify window M = k + 1, or k = 0 bypass).
    int max_k_for_batch(int batch_size) const {
        const int cap = std::max(0, cfg_.max_verify_T - 1);
        if (batch_size <= 1)  return std::min(7, cap);
        if (batch_size <= 4)  return std::min(4, cap);
        if (batch_size <= 10) return std::min(3, cap);
        return 0;
    }

    // Batch-size-aware warmup/initial draft length k.
    int initial_k_for_batch(int batch_size) const {
        const int cap = max_k_for_batch(batch_size);
        if (batch_size <= 1)  return std::min(6, cap);
        if (batch_size <= 4)  return std::min(4, cap);
        if (batch_size <= 10) return std::min(2, cap);
        return 0;
    }

    // Expected accepted tokens G(M) for M = k + 1 tokens under geometric acceptance p.
    static float expected_gain(int M, float p) {
        if (M <= 1) return 1.0f;
        const float pc = std::clamp(p, 0.0f, 0.9999f);
        if (pc > 0.999f) return static_cast<float>(M);
        return (1.0f - std::pow(pc, static_cast<float>(M))) / (1.0f - pc);
    }

    // Estimated step latency L(B, k) in milliseconds.
    float estimate_latency_ms(int batch_size, int k) const {
        const int b_extra = std::max(0, batch_size - 1);
        const float base = ar_base_ms_ + cfg_.batch_base_slope_ms * static_cast<float>(b_extra);
        if (k <= 0) return std::max(1.0f, base);
        const float slope = verify_slope_b1_ + cfg_.verify_slope_batch_ms * static_cast<float>(b_extra);
        return std::max(1.0f, base + cfg_.draft_overhead_ms + slope * static_cast<float>(k));
    }

    // Dinkelbach fractional-programming score: S(M) = G(M) - rho * L(B, k).
    float dinkelbach_score(int batch_size, int k, float p, float rho) const {
        const int M = (k <= 0) ? 1 : (k + 1);
        return expected_gain(M, p) - rho * estimate_latency_ms(batch_size, k);
    }

    // Recommend draft length k in [0, max_k_for_batch(batch_size)] (0 = AR bypass).
    int recommended_draft_k(int batch_size) const {
        const int b = std::max(1, batch_size);
        const int cap = max_k_for_batch(b);
        if (cap <= 0) return 0;
        // If batch size changed since last observation, clamp immediately to the new ladder.
        if (b != last_batch_size_) {
            if (cur_k_ == 0 && bypass_ar_streak_ < cfg_.bypass_probe_interval) return 0;
            return std::min(cur_k_ > 0 ? cur_k_ : initial_k_for_batch(b), cap);
        }
        // In bypass mode, periodically probe with k = 2 (clamped to cap) to detect regime recovery.
        if (cur_k_ == 0 && cfg_.bypass_probe_interval > 0 &&
            bypass_ar_streak_ >= cfg_.bypass_probe_interval) {
            return std::min(2, cap);
        }
        return std::clamp(cur_k_, 0, cap);
    }

    // Recommend verify window T = (k == 0 ? 1 : k + 1).
    int recommended_verify_T(int batch_size) const {
        const int k = recommended_draft_k(batch_size);
        return (k <= 0) ? 1 : std::min(cfg_.max_verify_T, k + 1);
    }

    // Observe a speculative verification step (draft_k >= 1, n_accepted_total in [1, draft_k + 1]).
    // Pass step_ms <= 0.0 to use the analytical latency prior.
    int observe(int batch_size, int draft_k, int n_accepted_total, double step_ms = 0.0) {
        const int b = std::max(1, batch_size);
        const bool batch_changed = (b != last_batch_size_);
        last_batch_size_ = b;
        total_steps_++;

        const int cap = max_k_for_batch(b);
        if (draft_k <= 0) {
            return observe_ar_internal(b, step_ms, batch_changed);
        }

        const bool was_probe = (cur_k_ == 0);
        spec_steps_++;
        if (was_probe) {
            probe_steps_++;
            bypass_ar_streak_ = 0;
        }

        // Update acceptance probability EMA from tested draft positions.
        const int clamped_acc = std::clamp(n_accepted_total, 1, draft_k + 1);
        const int tested = std::min(clamped_acc, draft_k);
        if (tested > 0) {
            const float obs_p = static_cast<float>(clamped_acc - 1) / static_cast<float>(tested);
            const float a = std::clamp(cfg_.ema_alpha, 0.01f, 0.9f);
            p_ema_ = std::clamp((1.0f - a) * p_ema_ + a * obs_p, 0.05f, 0.99f);
        }

        // Update online latency model if real timing was provided.
        if (step_ms > 0.5 && step_ms < 5000.0) {
            const float pred = estimate_latency_ms(b, draft_k);
            const float err  = static_cast<float>(step_ms) - pred;
            const float al   = std::clamp(cfg_.lat_ema_alpha, 0.01f, 0.5f);
            if (b == 1) {
                verify_slope_b1_ = std::clamp(
                    verify_slope_b1_ + al * err / static_cast<float>(std::max(1, draft_k)),
                    0.2f, 25.0f);
            }
            const float obs_rho = static_cast<float>(clamped_acc) / static_cast<float>(step_ms);
            rho_ = (rho_ <= 0.0f) ? obs_rho : ((1.0f - al) * rho_ + al * obs_rho);
        } else {
            const float model_rho = expected_gain(draft_k + 1, p_ema_) /
                                    std::max(1.0f, estimate_latency_ms(b, draft_k));
            rho_ = (rho_ <= 0.0f) ? model_rho : (0.5f * rho_ + 0.5f * model_rho);
        }

        // Immediate safety clamp if batch size increased above current k's cap.
        if (cap == 0) {
            set_cur_k(0);
            return 0;
        }
        if (batch_changed && cur_k_ > cap) {
            set_cur_k(initial_k_for_batch(b));
        }

        // Warmup: hold batch-appropriate initial k while EMA stabilizes.
        if (static_cast<int>(total_steps_) < cfg_.warmup_steps) {
            if (batch_changed) set_cur_k(initial_k_for_batch(b));
            return cur_k_;
        }

        // Fast bypass guard for low-EMA prose.
        if (p_ema_ < cfg_.bypass_ema_threshold) {
            if (cur_k_ != 0) set_cur_k(0);
            pending_k_ = -1;
            pending_streak_ = 0;
            return 0;
        }

        // Evaluate Dinkelbach score S(M) = G(M) - rho * L(B, k) across batch ladder.
        int best_k = select_best_dinkelbach_k(b, p_ema_, rho_);

        // If we were probing out of bypass and Dinkelbach wants k > 0, re-engage immediately.
        if (was_probe && best_k > 0) {
            set_cur_k(best_k);
            return cur_k_;
        }

        // Hysteresis check before switching cur_k_.
        if (best_k == cur_k_) {
            pending_k_ = -1;
            pending_streak_ = 0;
            return cur_k_;
        }

        const float cur_score  = dinkelbach_score(b, cur_k_,  p_ema_, rho_);
        const float best_score = dinkelbach_score(b, best_k,  p_ema_, rho_);
        const float cur_tps    = expected_gain(cur_k_ <= 0 ? 1 : cur_k_ + 1, p_ema_) /
                                 std::max(1.0f, estimate_latency_ms(b, cur_k_));
        const float best_tps   = expected_gain(best_k <= 0 ? 1 : best_k + 1, p_ema_) /
                                 std::max(1.0f, estimate_latency_ms(b, best_k));
        const float margin     = std::max(0.0f, cfg_.hysteresis_margin);

        const bool beats_margin = (best_score > cur_score) &&
                                  (best_tps >= cur_tps * (1.0f + margin));
        if (!beats_margin) {
            pending_k_ = -1;
            pending_streak_ = 0;
            return cur_k_;
        }

        if (pending_k_ == best_k) {
            pending_streak_++;
        } else {
            pending_k_ = best_k;
            pending_streak_ = 1;
        }

        if (pending_streak_ >= std::max(1, cfg_.hysteresis_streak)) {
            set_cur_k(best_k);
            // Refresh Dinkelbach operating throughput rho at newly chosen operating point.
            rho_ = expected_gain(cur_k_ <= 0 ? 1 : cur_k_ + 1, p_ema_) /
                   std::max(1.0f, estimate_latency_ms(b, cur_k_));
        }
        return cur_k_;
    }

    // Observe an autoregressive (bypass / k = 0) step.
    int observe_ar(int batch_size, double step_ms = 0.0) {
        const int b = std::max(1, batch_size);
        const bool batch_changed = (b != last_batch_size_);
        last_batch_size_ = b;
        total_steps_++;
        return observe_ar_internal(b, step_ms, batch_changed);
    }

    AdaptiveSpecStats stats() const {
        AdaptiveSpecStats s;
        s.total_steps     = total_steps_;
        s.spec_steps      = spec_steps_;
        s.bypass_steps    = bypass_steps_;
        s.probe_steps     = probe_steps_;
        s.switches        = switches_;
        s.p_ema           = p_ema_;
        s.rho_tok_per_ms  = rho_;
        s.cur_k           = cur_k_;
        s.last_batch_size = last_batch_size_;
        return s;
    }

    const AdaptiveSpecConfig& config() const { return cfg_; }

private:
    int observe_ar_internal(int b, double step_ms, bool batch_changed) {
        bypass_steps_++;
        bypass_ar_streak_++;
        if (step_ms > 0.5 && step_ms < 5000.0 && b == 1) {
            const float al = std::clamp(cfg_.lat_ema_alpha, 0.01f, 0.5f);
            ar_base_ms_ = std::clamp((1.0f - al) * ar_base_ms_ + al * static_cast<float>(step_ms),
                                     1.0f, 500.0f);
        }
        const int cap = max_k_for_batch(b);
        if (cap == 0) {
            if (cur_k_ != 0) set_cur_k(0);
            return 0;
        }
        if (batch_changed && cur_k_ > cap) {
            set_cur_k(initial_k_for_batch(b));
        }
        return cur_k_;
    }

    int select_best_dinkelbach_k(int batch_size, float p, float rho) const {
        int cands[5];
        int n_cands = 0;
        const int cap = max_k_for_batch(batch_size);
        if (cap <= 0) return 0;

        cands[n_cands++] = 0;
        if (batch_size <= 1) {
            const int ladder[4] = {2, 4, 6, 7};
            for (int k : ladder) if (k <= cap) cands[n_cands++] = k;
        } else if (batch_size <= 4) {
            const int ladder[2] = {2, 4};
            for (int k : ladder) if (k <= cap) cands[n_cands++] = k;
        } else if (batch_size <= 10) {
            const int ladder[2] = {2, 3};
            for (int k : ladder) if (k <= cap) cands[n_cands++] = k;
        }

        // Fixed-point Dinkelbach evaluation: pick k maximizing G(M) - rho * L(B, k).
        int best_k = 0;
        float best_score = dinkelbach_score(batch_size, 0, p, rho);
        for (int i = 1; i < n_cands; ++i) {
            const int k = cands[i];
            const float sc = dinkelbach_score(batch_size, k, p, rho);
            if (sc > best_score) {
                best_score = sc;
                best_k = k;
            }
        }
        return best_k;
    }

    void set_cur_k(int next_k) {
        if (next_k != cur_k_) {
            cur_k_ = next_k;
            switches_++;
        }
        pending_k_ = -1;
        pending_streak_ = 0;
        if (cur_k_ != 0) bypass_ar_streak_ = 0;
    }

    AdaptiveSpecConfig cfg_;
    float    p_ema_            = 0.72f;
    float    ar_base_ms_       = 18.0f;
    float    verify_slope_b1_  = 1.1f;
    float    rho_              = 0.0f;
    int      last_batch_size_  = 1;
    int      cur_k_            = 6;
    int      pending_k_        = -1;
    int      pending_streak_   = 0;
    int      bypass_ar_streak_ = 0;
    uint64_t total_steps_      = 0;
    uint64_t spec_steps_       = 0;
    uint64_t bypass_steps_     = 0;
    uint64_t probe_steps_      = 0;
    uint64_t switches_         = 0;
};

} // namespace zako
