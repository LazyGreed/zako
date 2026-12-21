#pragma once
// HybridSpec / AdaSpec (arXiv:2611.04055) Batch-Size & EMA-Acceptance-Aware
// Adaptive Speculative Verify Length Controller.
//
// 100% lossless: only adapts the draft length k (verify window M = k + 1, or k = 0
// for pure autoregressive bypass). Target distribution is never altered.
//
// Core model:
//   - Batch-size-aware verify length ladder (with isolated per-bucket state):
//       Bucket 0: B == 1       -> k in {0, 2, 4, 6, 7} (init k = 6)
//       Bucket 1: B in [2, 4]  -> k in {0, 2, 4}       (init k = 4)
//       Bucket 2: B in [5, 10] -> k in {0, 2, 3}       (init k = 2)
//       Bucket 3: B > 10       -> k = 0 (compute-bound bypass)
//   - Instant upshift on batch drop:
//       * Dropping from B > 1 to B == 1 ALWAYS immediately restores full
//         single-slot T_max (k = max_k_for_batch(1)) and clears bypass state,
//         so stale B>=8 EMA/bypass never throttles single-slot decode.
//       * Dropping from a larger batch bucket to a smaller multi-slot bucket
//         immediately upshifts to at least initial_k_for_batch(B).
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
#include <cstdlib>

namespace zako {

// Lightweight dynamic DFlash-2 batch-size cutoff + rolling low-acceptance auto-bypass
// with periodic probe recovery.
//
// Designed for zero overhead on the hot B=1..max_batch decode path:
//   - should_spec(B) is two branch-predicted checks when not bypassed.
//   - If active_slots > max_batch (when max_batch > 0), immediately returns false
//     so the caller falls back cleanly to batched AR decode.
//   - Tracks a fixed-size ring buffer of rolling mean accepted *draft* tokens
//     (total_accepted - 1). Once the window fills, if rolling mean < min_mean_accepted_draft,
//     enters AR bypass and probes every probe_interval AR steps for regime recovery.
struct DynamicSpecCutoffConfig {
    int   max_batch               = 8;     // ZAKO_SPEC_MAX_BATCH (0 = unlimited/always-on)
    float min_mean_accepted_draft = 0.50f; // ZAKO_SPEC_MIN_ACCEPT (0.0 = disable low-accept bypass)
    int   accept_window           = 8;     // ZAKO_SPEC_ACCEPT_WINDOW (clamped to [1, 32])
    int   probe_interval          = 16;    // ZAKO_SPEC_PROBE_INTERVAL (AR steps between recovery probes)

    static DynamicSpecCutoffConfig from_env() {
        DynamicSpecCutoffConfig cfg;
        if (const char* e = std::getenv("ZAKO_SPEC_MAX_BATCH"); e && e[0] != '\0') {
            char* end = nullptr;
            long v = std::strtol(e, &end, 10);
            if (end != e && v >= 0 && v <= 4096) {
                cfg.max_batch = static_cast<int>(v);
            }
        }
        if (const char* e = std::getenv("ZAKO_SPEC_MIN_ACCEPT"); e && e[0] != '\0') {
            char* end = nullptr;
            float v = std::strtof(e, &end);
            if (end != e && std::isfinite(v) && v >= 0.0f && v <= 16.0f) {
                cfg.min_mean_accepted_draft = v;
            }
        }
        if (const char* e = std::getenv("ZAKO_SPEC_ACCEPT_WINDOW"); e && e[0] != '\0') {
            char* end = nullptr;
            long v = std::strtol(e, &end, 10);
            if (end != e && v >= 1 && v <= 32) {
                cfg.accept_window = static_cast<int>(v);
            }
        }
        if (const char* e = std::getenv("ZAKO_SPEC_PROBE_INTERVAL"); e && e[0] != '\0') {
            char* end = nullptr;
            long v = std::strtol(e, &end, 10);
            if (end != e && v >= 0 && v <= 4096) {
                cfg.probe_interval = static_cast<int>(v);
            }
        }
        return cfg;
    }
};

struct DynamicSpecCutoffStats {
    uint64_t spec_steps         = 0;
    uint64_t ar_steps           = 0;
    uint64_t batch_cutoff_steps = 0;
    uint64_t bypass_triggers    = 0;
    uint64_t probe_steps        = 0;
    uint64_t probe_recoveries   = 0;
    float    rolling_mean_draft = 0.0f;
    bool     bypassed           = false;
};

class DynamicSpecCutoff {
public:
    static constexpr int kMaxWindow = 32;

    explicit DynamicSpecCutoff(const DynamicSpecCutoffConfig& cfg = DynamicSpecCutoffConfig{})
        : cfg_(cfg) {
        reset();
    }

    void reset() {
        cfg_.max_batch = std::max(0, cfg_.max_batch);
        cfg_.accept_window = std::clamp(cfg_.accept_window, 1, kMaxWindow);
        cfg_.probe_interval = std::max(0, cfg_.probe_interval);
        if (!std::isfinite(cfg_.min_mean_accepted_draft) || cfg_.min_mean_accepted_draft < 0.0f) {
            cfg_.min_mean_accepted_draft = 0.0f;
        }
        for (int i = 0; i < kMaxWindow; ++i) ring_[i] = 0.0f;
        window_head_        = 0;
        window_count_       = 0;
        window_sum_         = 0.0f;
        bypassed_           = false;
        bypass_batch_size_  = 0;
        ar_bypass_streak_   = 0;
        spec_steps_         = 0;
        ar_steps_           = 0;
        batch_cutoff_steps_ = 0;
        bypass_triggers_    = 0;
        probe_steps_        = 0;
        probe_recoveries_   = 0;
    }

    bool allows_batch(int active_slots) const {
        const int b = (active_slots < 1) ? 1 : active_slots;
        return (cfg_.max_batch == 0) || (b <= cfg_.max_batch);
    }

    // Fast-path decision: returns true if this step should run DFlash-2 speculative decode,
    // false if it should bypass and run batched AR decode instead.
    bool should_spec(int active_slots) const {
        const int b = (active_slots < 1) ? 1 : active_slots;
        if (cfg_.max_batch > 0 && b > cfg_.max_batch) return false;
        if (!bypassed_) return true;
        // Dropping from a bypassed multi-slot batch to single-slot B == 1 immediately restores spec.
        if (b == 1 && bypass_batch_size_ > 1) return true;
        return (cfg_.probe_interval > 0 && ar_bypass_streak_ >= cfg_.probe_interval);
    }

    // Observe a completed speculative step with mean accepted *draft* tokens (total_accepted - 1).
    void observe_spec(int active_slots, float mean_accepted_draft) {
        const int b = (active_slots < 1) ? 1 : active_slots;
        const float acc = (std::isfinite(mean_accepted_draft) && mean_accepted_draft > 0.0f)
            ? mean_accepted_draft : 0.0f;
        spec_steps_++;

        // Clear stale multi-slot bypass when returning to single-slot decode.
        if (bypassed_ && b == 1 && bypass_batch_size_ > 1) {
            clear_bypass_with_seed(acc);
            return;
        }

        if (bypassed_) {
            // This step was a periodic recovery probe.
            probe_steps_++;
            ar_bypass_streak_ = 0;
            if (cfg_.min_mean_accepted_draft <= 0.0f || acc >= cfg_.min_mean_accepted_draft) {
                probe_recoveries_++;
                clear_bypass_with_seed(acc);
            }
            return;
        }

        push_sample(acc);
        if (cfg_.min_mean_accepted_draft > 0.0f && window_count_ >= cfg_.accept_window) {
            const float mean = window_sum_ / static_cast<float>(window_count_);
            if (mean < cfg_.min_mean_accepted_draft) {
                bypassed_ = true;
                bypass_batch_size_ = b;
                ar_bypass_streak_ = 0;
                bypass_triggers_++;
            }
        }
    }

    // Observe a completed AR (non-speculative) step.
    void observe_ar(int active_slots) {
        const int b = (active_slots < 1) ? 1 : active_slots;
        ar_steps_++;
        if (cfg_.max_batch > 0 && b > cfg_.max_batch) {
            batch_cutoff_steps_++;
            return;
        }
        if (bypassed_) {
            if (b == 1 && bypass_batch_size_ > 1) {
                // Multi-slot bypass must not hold back single-slot decode.
                bypassed_ = false;
                bypass_batch_size_ = 0;
                ar_bypass_streak_ = 0;
                window_head_ = 0;
                window_count_ = 0;
                window_sum_ = 0.0f;
            } else {
                ar_bypass_streak_++;
            }
        }
    }

    DynamicSpecCutoffStats stats() const {
        DynamicSpecCutoffStats s;
        s.spec_steps         = spec_steps_;
        s.ar_steps           = ar_steps_;
        s.batch_cutoff_steps = batch_cutoff_steps_;
        s.bypass_triggers    = bypass_triggers_;
        s.probe_steps        = probe_steps_;
        s.probe_recoveries   = probe_recoveries_;
        s.rolling_mean_draft = (window_count_ > 0)
            ? (window_sum_ / static_cast<float>(window_count_)) : 0.0f;
        s.bypassed           = bypassed_;
        return s;
    }

    const DynamicSpecCutoffConfig& config() const { return cfg_; }

private:
    void push_sample(float acc) {
        const int win = cfg_.accept_window;
        if (window_count_ < win) {
            ring_[window_head_] = acc;
            window_sum_ += acc;
            window_count_++;
            window_head_ = (window_head_ + 1) % win;
        } else {
            window_sum_ -= ring_[window_head_];
            ring_[window_head_] = acc;
            window_sum_ += acc;
            if (window_sum_ < 0.0f) window_sum_ = 0.0f;
            window_head_ = (window_head_ + 1) % win;
        }
    }

    void clear_bypass_with_seed(float acc) {
        bypassed_ = false;
        bypass_batch_size_ = 0;
        ar_bypass_streak_ = 0;
        ring_[0] = acc;
        window_sum_ = acc;
        window_count_ = 1;
        window_head_ = (cfg_.accept_window > 1) ? 1 : 0;
    }

    DynamicSpecCutoffConfig cfg_;
    float    ring_[kMaxWindow]  = {};
    int      window_head_       = 0;
    int      window_count_      = 0;
    float    window_sum_        = 0.0f;
    bool     bypassed_          = false;
    int      bypass_batch_size_ = 0;
    int      ar_bypass_streak_  = 0;
    uint64_t spec_steps_        = 0;
    uint64_t ar_steps_          = 0;
    uint64_t batch_cutoff_steps_= 0;
    uint64_t bypass_triggers_   = 0;
    uint64_t probe_steps_       = 0;
    uint64_t probe_recoveries_  = 0;
};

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
    static constexpr int kNumBuckets = 4;

    explicit AdaptiveSpecController(const AdaptiveSpecConfig& cfg = AdaptiveSpecConfig{})
        : cfg_(cfg) {
        reset();
    }

    static int bucket_for_batch(int batch_size) {
        if (batch_size <= 1)  return 0;
        if (batch_size <= 4)  return 1;
        if (batch_size <= 10) return 2;
        return 3;
    }

    void reset() {
        cfg_.max_verify_T = std::clamp(cfg_.max_verify_T, 2, 8);
        ar_base_ms_       = std::max(1.0f, cfg_.ar_base_ms);
        ar_base_observed_ = false;
        verify_slope_b1_  = std::max(0.1f, cfg_.verify_slope_b1_ms);
        last_batch_size_  = 1;
        total_steps_      = 0;
        spec_steps_       = 0;
        bypass_steps_     = 0;
        probe_steps_      = 0;
        switches_         = 0;

        static constexpr int kRepBatch[kNumBuckets] = {1, 2, 8, 12};
        for (int i = 0; i < kNumBuckets; ++i) {
            auto& bk = buckets_[i];
            bk.p_ema            = std::clamp(cfg_.init_p_ema, 0.05f, 0.99f);
            bk.cur_k            = initial_k_for_batch(kRepBatch[i]);
            bk.pending_k        = -1;
            bk.pending_streak   = 0;
            bk.bypass_ar_streak = 0;
            bk.steps            = 0;
            bk.measured_steps   = 0;
            bk.rho              = expected_gain(bk.cur_k <= 0 ? 1 : bk.cur_k + 1, bk.p_ema) /
                                  std::max(1.0f, estimate_latency_ms(kRepBatch[i], bk.cur_k));
        }
    }

    void set_max_verify_T(int max_vt) {
        cfg_.max_verify_T = std::clamp(max_vt, 2, 8);
        static constexpr int kRepBatch[kNumBuckets] = {1, 2, 8, 12};
        for (int i = 0; i < kNumBuckets; ++i) {
            buckets_[i].cur_k = std::min(buckets_[i].cur_k, max_k_for_batch(kRepBatch[i]));
        }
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

        const int bkt = bucket_for_batch(b);
        const auto& bk = buckets_[bkt];

        // Returning to single-slot B == 1 from any multi-slot batch ALWAYS immediately
        // restores full single-slot T_max (never throttled by stale B>=2 EMA/bypass).
        if (b == 1 && last_batch_size_ > 1) {
            return cap;
        }

        // Instant upshift when dropping from a larger batch bucket to a smaller bucket.
        if (bkt < bucket_for_batch(last_batch_size_)) {
            return std::clamp(std::max(bk.cur_k, initial_k_for_batch(b)), 0, cap);
        }

        // Moving to a larger batch bucket immediately clamps to the target bucket's ladder.
        if (b != last_batch_size_) {
            if (bk.cur_k == 0 && bk.bypass_ar_streak < cfg_.bypass_probe_interval) return 0;
            return std::min(bk.cur_k > 0 ? bk.cur_k : initial_k_for_batch(b), cap);
        }

        // In bypass mode, periodically probe with k = 2 (clamped to cap) to detect regime recovery.
        if (bk.cur_k == 0 && cfg_.bypass_probe_interval > 0 &&
            bk.bypass_ar_streak >= cfg_.bypass_probe_interval) {
            return std::min(2, cap);
        }
        return std::clamp(bk.cur_k, 0, cap);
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
        const int prev_b = last_batch_size_;
        const bool batch_changed = (b != prev_b);
        const int prev_bkt = bucket_for_batch(prev_b);
        const int bkt = bucket_for_batch(b);
        last_batch_size_ = b;
        total_steps_++;

        auto& bk = buckets_[bkt];
        const int cap = max_k_for_batch(b);

        // Instant restore/upshift on batch drop before evaluating the step.
        if (b == 1 && prev_b > 1) {
            restore_single_slot_bucket();
        } else if (bkt < prev_bkt && bk.cur_k < initial_k_for_batch(b)) {
            set_bucket_k(bk, initial_k_for_batch(b));
        }

        if (draft_k <= 0) {
            return observe_ar_internal(b, prev_b, step_ms, batch_changed);
        }

        const bool was_probe = (bk.cur_k == 0);
        spec_steps_++;
        bk.steps++;
        if (was_probe) {
            probe_steps_++;
            bk.bypass_ar_streak = 0;
        }

        // Clamp a malformed draft length to this bucket's ladder before deriving
        // acceptance/throughput samples, so invalid samples stay bounded.
        const int sample_k = std::clamp(draft_k, 1, std::max(1, cap));

        // Update acceptance probability EMA strictly inside this batch bucket.
        const int clamped_acc = std::clamp(n_accepted_total, 1, sample_k + 1);
        const int tested = std::min(clamped_acc, sample_k);
        if (tested > 0) {
            const float obs_p = static_cast<float>(clamped_acc - 1) / static_cast<float>(tested);
            const float a = std::clamp(cfg_.ema_alpha, 0.01f, 0.9f);
            bk.p_ema = std::clamp((1.0f - a) * bk.p_ema + a * obs_p, 0.05f, 0.99f);
        }

        // Update online latency model if real timing was provided.
        // Only adapt verify_slope_b1_ once ar_base_ms_ has been calibrated at B=1 so an
        // uncalibrated base latency prior cannot inflate verify_slope_b1_ and throttle B=1.
        if (step_ms > 0.5 && step_ms < 5000.0) {
            const float al = std::clamp(cfg_.lat_ema_alpha, 0.01f, 0.5f);
            if (b == 1 && ar_base_observed_) {
                const float pred = estimate_latency_ms(b, sample_k);
                const float err  = static_cast<float>(step_ms) - pred;
                verify_slope_b1_ = std::clamp(
                    verify_slope_b1_ + al * err / static_cast<float>(std::max(1, sample_k)),
                    0.2f, 25.0f);
            }
            const float obs_rho = static_cast<float>(clamped_acc) / static_cast<float>(step_ms);
            // A measured >= 2x throughput move is a regime shift: re-anchor instead of
            // crawling there with a fixed EMA. Small deviations keep smoothing.
            if (bk.rho <= 0.0f || obs_rho < 0.5f * bk.rho || obs_rho > 2.0f * bk.rho) {
                bk.rho = obs_rho;
            } else {
                bk.rho = (1.0f - al) * bk.rho + al * obs_rho;
            }
            bk.measured_steps++;
        } else {
            const float model_rho = expected_gain(draft_k + 1, bk.p_ema) /
                                    std::max(1.0f, estimate_latency_ms(b, draft_k));
            bk.rho = (bk.rho <= 0.0f) ? model_rho : (0.5f * bk.rho + 0.5f * model_rho);
        }

        // Immediate safety clamp if batch size increased above current k's cap.
        if (cap == 0) {
            set_bucket_k(bk, 0);
            return 0;
        }
        if (batch_changed && bk.cur_k > cap) {
            set_bucket_k(bk, initial_k_for_batch(b));
        }

        // Warmup: hold batch-appropriate initial k while this bucket's EMA stabilizes.
        if (static_cast<int>(bk.steps) < cfg_.warmup_steps) {
            if (batch_changed && b != 1) set_bucket_k(bk, initial_k_for_batch(b));
            return bk.cur_k;
        }

        // Fast bypass guard for low-EMA prose.
        if (bk.p_ema < cfg_.bypass_ema_threshold) {
            if (bk.cur_k != 0) set_bucket_k(bk, 0);
            bk.pending_k = -1;
            bk.pending_streak = 0;
            return 0;
        }

        // Evaluate Dinkelbach score S(M) = G(M) - rho * L(B, k) across batch ladder.
        int best_k = select_best_dinkelbach_k(b, bk.p_ema, bk.rho);

        // If we were probing out of bypass and Dinkelbach wants k > 0, re-engage immediately.
        if (was_probe && best_k > 0) {
            set_bucket_k(bk, best_k);
            return bk.cur_k;
        }

        // Hysteresis check before switching cur_k.
        if (best_k == bk.cur_k) {
            bk.pending_k = -1;
            bk.pending_streak = 0;
            return bk.cur_k;
        }

        const float cur_score  = dinkelbach_score(b, bk.cur_k, bk.p_ema, bk.rho);
        const float best_score = dinkelbach_score(b, best_k,   bk.p_ema, bk.rho);
        const float cur_tps    = expected_gain(bk.cur_k <= 0 ? 1 : bk.cur_k + 1, bk.p_ema) /
                                 std::max(1.0f, estimate_latency_ms(b, bk.cur_k));
        const float best_tps   = expected_gain(best_k <= 0 ? 1 : best_k + 1, bk.p_ema) /
                                 std::max(1.0f, estimate_latency_ms(b, best_k));
        const float margin     = std::max(0.0f, cfg_.hysteresis_margin);

        const bool beats_margin = (best_score > cur_score) &&
                                  (best_tps >= cur_tps * (1.0f + margin));
        if (!beats_margin) {
            bk.pending_k = -1;
            bk.pending_streak = 0;
            return bk.cur_k;
        }

        if (bk.pending_k == best_k) {
            bk.pending_streak++;
        } else {
            bk.pending_k = best_k;
            bk.pending_streak = 1;
        }

        if (bk.pending_streak >= std::max(1, cfg_.hysteresis_streak)) {
            set_bucket_k(bk, best_k);
            // Refresh the Dinkelbach operating throughput only when no measured
            // throughput exists; a measured rho reflects the real regime.
            if (bk.measured_steps == 0) {
                bk.rho = expected_gain(bk.cur_k <= 0 ? 1 : bk.cur_k + 1, bk.p_ema) /
                         std::max(1.0f, estimate_latency_ms(b, bk.cur_k));
            }
        }
        return bk.cur_k;
    }

    // Observe an autoregressive (bypass / k = 0) step.
    int observe_ar(int batch_size, double step_ms = 0.0) {
        const int b = std::max(1, batch_size);
        const int prev_b = last_batch_size_;
        const bool batch_changed = (b != prev_b);
        last_batch_size_ = b;
        total_steps_++;
        return observe_ar_internal(b, prev_b, step_ms, batch_changed);
    }

    AdaptiveSpecStats stats() const {
        const auto& bk = buckets_[bucket_for_batch(last_batch_size_)];
        AdaptiveSpecStats s;
        s.total_steps     = total_steps_;
        s.spec_steps      = spec_steps_;
        s.bypass_steps    = bypass_steps_;
        s.probe_steps     = probe_steps_;
        s.switches        = switches_;
        s.p_ema           = bk.p_ema;
        s.rho_tok_per_ms  = bk.rho;
        s.cur_k           = bk.cur_k;
        s.last_batch_size = last_batch_size_;
        return s;
    }

    const AdaptiveSpecConfig& config() const { return cfg_; }

private:
    struct BucketState {
        float    p_ema            = 0.72f;
        float    rho              = 0.0f;
        int      cur_k            = 6;
        int      pending_k        = -1;
        int      pending_streak   = 0;
        int      bypass_ar_streak = 0;
        uint64_t steps            = 0;
        uint64_t measured_steps   = 0;
    };

    void restore_single_slot_bucket() {
        auto& b0 = buckets_[0];
        const int full_k = max_k_for_batch(1);
        b0.p_ema = std::max(b0.p_ema, std::clamp(cfg_.init_p_ema, 0.05f, 0.99f));
        set_bucket_k(b0, full_k);
        b0.bypass_ar_streak = 0;
        if (b0.measured_steps == 0) {
            b0.rho = expected_gain(full_k + 1, b0.p_ema) /
                     std::max(1.0f, estimate_latency_ms(1, full_k));
        }
    }

    int observe_ar_internal(int b, int prev_b, double step_ms, bool batch_changed) {
        const int bkt = bucket_for_batch(b);
        const int prev_bkt = bucket_for_batch(prev_b);
        auto& bk = buckets_[bkt];

        bypass_steps_++;
        if (step_ms > 0.5 && step_ms < 5000.0 && b == 1) {
            const float al = std::clamp(cfg_.lat_ema_alpha, 0.01f, 0.5f);
            ar_base_ms_ = ar_base_observed_
                ? std::clamp((1.0f - al) * ar_base_ms_ + al * static_cast<float>(step_ms), 1.0f, 500.0f)
                : std::clamp(static_cast<float>(step_ms), 1.0f, 500.0f);
            ar_base_observed_ = true;
        }

        // Transitioning from multi-slot batch down to B == 1 immediately restores full
        // single-slot speculation instead of inheriting bypass state from the batch.
        if (b == 1 && prev_b > 1) {
            restore_single_slot_bucket();
            return bk.cur_k;
        }

        bk.bypass_ar_streak++;
        const int cap = max_k_for_batch(b);
        if (cap == 0) {
            if (bk.cur_k != 0) set_bucket_k(bk, 0);
            return 0;
        }
        if (bkt < prev_bkt && bk.cur_k < initial_k_for_batch(b)) {
            set_bucket_k(bk, initial_k_for_batch(b));
        } else if (batch_changed && bk.cur_k > cap) {
            set_bucket_k(bk, initial_k_for_batch(b));
        }
        return bk.cur_k;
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

    void set_bucket_k(BucketState& bk, int next_k) {
        if (next_k != bk.cur_k) {
            bk.cur_k = next_k;
            switches_++;
        }
        bk.pending_k = -1;
        bk.pending_streak = 0;
        if (bk.cur_k != 0) bk.bypass_ar_streak = 0;
    }

    AdaptiveSpecConfig cfg_;
    BucketState buckets_[kNumBuckets];
    float    ar_base_ms_       = 18.0f;
    bool     ar_base_observed_ = false;
    float    verify_slope_b1_  = 1.1f;
    int      last_batch_size_  = 1;
    uint64_t total_steps_      = 0;
    uint64_t spec_steps_       = 0;
    uint64_t bypass_steps_     = 0;
    uint64_t probe_steps_      = 0;
    uint64_t switches_         = 0;
};

} // namespace zako
