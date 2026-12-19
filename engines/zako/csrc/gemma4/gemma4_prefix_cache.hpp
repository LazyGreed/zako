#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace gemma4 {

// In-place KV prefix cache state tracker for Gemma 4 hybrid attention
// (sliding-window ring-buffer layers + global linear-buffer layers).
struct Gemma4PrefixCache {
    std::vector<int32_t> cached_tokens;
    int  valid_len      = 0;     // Number of valid cached token positions [0 .. valid_len - 1]
    int  written_len    = 0;     // High-water written position in sliding ring buffer (>= valid_len)
    int  sliding_window = 1024;  // Sliding-window attention span (0 disables sliding-window check)
    int  ring_cap       = 0;     // Sliding ring-buffer capacity (<= 0 defaults to sliding_window)
    bool enabled        = true;  // Controlled via ZAKO_GEMMA4_PREFIX_CACHE (0 disables)

    Gemma4PrefixCache() = default;
    explicit Gemma4PrefixCache(int sliding_win, int ring_capacity = 0, bool is_enabled = true)
        : sliding_window(sliding_win),
          ring_cap(ring_capacity > 0 ? ring_capacity : sliding_win),
          enabled(is_enabled) {}

    void configure(int sliding_win, int ring_capacity = 0) {
        sliding_window = sliding_win;
        ring_cap = (ring_capacity > 0) ? ring_capacity : sliding_win;
        reset();
    }

    void load_env_override() {
        if (const char* env = std::getenv("ZAKO_GEMMA4_PREFIX_CACHE")) {
            enabled = (std::atoi(env) != 0);
        } else {
            enabled = true;
        }
    }

    void reset() {
        cached_tokens.clear();
        valid_len = 0;
        written_len = 0;
    }

    // Embeddings are absent from token keys, including those of subsequent decode steps.
    Gemma4PrefixCache* begin_request(bool multimodal) {
        load_env_override();
        if (!multimodal) return this;
        reset();
        return nullptr;
    }

    // Longest common prefix between cached_tokens[0..valid_len) and prompt_ids[0..limit).
    int compute_lcp(const std::vector<int32_t>& prompt_ids, int max_len = -1) const {
        const int n_prompt = (max_len >= 0)
            ? std::min(max_len, static_cast<int>(prompt_ids.size()))
            : static_cast<int>(prompt_ids.size());
        const int n_cached = std::min(valid_len, static_cast<int>(cached_tokens.size()));
        const int limit = std::min(n_cached, n_prompt);
        int lcp = 0;
        while (lcp < limit && cached_tokens[lcp] == prompt_ids[lcp]) {
            ++lcp;
        }
        return lcp;
    }

    // Computes how many leading prompt tokens can be safely reused in-place from KV cache.
    // Guarantees:
    //   1) Always re-evaluates at least the last prompt token (reuse <= n_prompt - 1)
    //      so d_logits (and final hidden state for speculative drafting) are freshly computed.
    //   2) Sliding-window ring-buffer safety: attention at pos = reuse needs sliding KV positions
    //      [max(0, reuse - sliding_window + 1), reuse - 1]. After writing [0 .. prev_written - 1]
    //      into a ring buffer of capacity `cap`, intact positions are
    //      [max(0, prev_written - cap), prev_written - 1]. Reuse is safe iff
    //      intact_start <= needed_start; otherwise returns 0 for clean full re-prefill.
    int compute_reuse_len(const std::vector<int32_t>& prompt_ids, int effective_prompt_len = -1) const {
        if (!enabled || valid_len <= 0 || prompt_ids.empty()) {
            return 0;
        }
        const int n_prompt = (effective_prompt_len >= 0)
            ? std::min(effective_prompt_len, static_cast<int>(prompt_ids.size()))
            : static_cast<int>(prompt_ids.size());
        if (n_prompt <= 1) {
            return 0;
        }

        const int lcp = compute_lcp(prompt_ids, n_prompt);
        const int reuse = std::min(lcp, n_prompt - 1);
        if (reuse <= 0) {
            return 0;
        }

        if (sliding_window > 0) {
            const int cap = (ring_cap > 0) ? ring_cap : sliding_window;
            const int prev_written = std::max(valid_len, written_len);
            const int intact_start = (prev_written > cap) ? (prev_written - cap) : 0;
            const int needed_start = (reuse >= sliding_window) ? (reuse - sliding_window + 1) : 0;
            if (intact_start > needed_start) {
                return 0;
            }
        }
        return reuse;
    }

    // Records prompt tokens [0 .. n_prompt - 1] as resident in KV cache after prefill finishes.
    void commit_prefill(const int32_t* prompt_ids, int reuse_len, int n_prompt) {
        if (n_prompt <= 0 || prompt_ids == nullptr) {
            reset();
            return;
        }
        if (reuse_len <= 0) {
            cached_tokens.assign(prompt_ids, prompt_ids + n_prompt);
            valid_len = n_prompt;
            written_len = n_prompt;
        } else {
            cached_tokens.resize(n_prompt);
            for (int i = reuse_len; i < n_prompt; ++i) {
                cached_tokens[i] = prompt_ids[i];
            }
            valid_len = n_prompt;
            written_len = std::max(written_len, n_prompt);
        }
    }

    // Appends a single decoded token whose KV was just written at position `valid_len`.
    void append_token(int32_t tok) {
        cached_tokens.push_back(tok);
        valid_len = static_cast<int>(cached_tokens.size());
        if (valid_len > written_len) {
            written_len = valid_len;
        }
    }

    // Appends `n_accepted` tokens whose KV was written during a speculative verify batch
    // of width `total_written` (where total_written >= n_accepted; extra tail slots are rejected drafts).
    void append_verified(const int32_t* accepted_ids, int n_accepted, int total_written) {
        const int base_pos = valid_len;
        if (accepted_ids != nullptr && n_accepted > 0) {
            cached_tokens.insert(cached_tokens.end(), accepted_ids, accepted_ids + n_accepted);
            valid_len = static_cast<int>(cached_tokens.size());
        }
        const int high = base_pos + std::max(n_accepted, total_written);
        if (high > written_len) {
            written_len = high;
        }
    }
};

// ============================================================================
// Retained Prefix Cache Domain Model for Continuous Batching
// ============================================================================

enum class SlotRetentionState : uint8_t {
    IDLE_COLD = 0, // Free slot; no valid retained KV state
    IDLE_WARM = 1, // Free slot; retains valid token history + sliding/global KV
    ACTIVE    = 2, // Executing PREFILL or DECODE (holds a compute lane)
    PARKED    = 3, // Explicitly parked via PARK (retains in-flight state, no lane)
};

struct PrefixMatchResult {
    int     slot_id   = -1;
    int     reuse_len = 0;  // Exact sliding-window-safe reusable prefix length
    int64_t match_ns  = 0;  // Measured via std::chrono::steady_clock
    bool    was_warm  = false;
};

// Slot retention lifecycle and LRU eviction metadata for S = total_kv_slots.
// Invariants:
//   - active_count_ <= max_active_
//   - parked_count_ <= max_parked_
//   - IDLE_WARM slots have valid monotonic (last_done_ns, done_seq) for O(S) LRU eviction
//   - Space: O(S)
class IdleKvRetention {
public:
    void init(int total_slots, int max_active, int max_parked) {
        total_slots_ = std::max(1, total_slots);
        max_active_  = std::max(1, std::min(max_active, total_slots_));
        max_parked_  = std::max(0, std::min(max_parked, total_slots_));
        states_.assign(static_cast<size_t>(total_slots_), SlotRetentionState::IDLE_COLD);
        last_done_ns_.assign(static_cast<size_t>(total_slots_), 0);
        done_seq_.assign(static_cast<size_t>(total_slots_), 0ULL);
        gd_priority_.assign(static_cast<size_t>(total_slots_), 0.0);
        hit_count_.assign(static_cast<size_t>(total_slots_), 0U);
        cached_len_.assign(static_cast<size_t>(total_slots_), 0);
        active_count_ = 0;
        parked_count_ = 0;
        seq_counter_  = 0ULL;
        gd_L_         = 0.0;
    }

    int total_slots() const noexcept { return total_slots_; }
    int max_active() const noexcept { return max_active_; }
    int max_parked() const noexcept { return max_parked_; }
    int active_count() const noexcept { return active_count_; }
    int parked_count() const noexcept { return parked_count_; }

    SlotRetentionState state(int sid) const noexcept {
        if (!valid_slot(sid)) return SlotRetentionState::IDLE_COLD;
        return states_[static_cast<size_t>(sid)];
    }

    bool is_idle(int sid) const noexcept {
        if (!valid_slot(sid)) return false;
        const SlotRetentionState st = states_[static_cast<size_t>(sid)];
        return st == SlotRetentionState::IDLE_COLD || st == SlotRetentionState::IDLE_WARM;
    }

    int64_t last_done_ns(int sid) const noexcept {
        return valid_slot(sid) ? last_done_ns_[static_cast<size_t>(sid)] : 0;
    }

    bool is_older_lru(int lhs, int rhs) const noexcept {
        const size_t a = static_cast<size_t>(lhs);
        const size_t b = static_cast<size_t>(rhs);
        if (last_done_ns_[a] != last_done_ns_[b]) {
            return last_done_ns_[a] < last_done_ns_[b];
        }
        return done_seq_[a] < done_seq_[b];
    }

    bool is_newer_mru(int lhs, int rhs) const noexcept {
        const size_t a = static_cast<size_t>(lhs);
        const size_t b = static_cast<size_t>(rhs);
        if (last_done_ns_[a] != last_done_ns_[b]) {
            return last_done_ns_[a] > last_done_ns_[b];
        }
        return done_seq_[a] > done_seq_[b];
    }

    // GreedyDual-Size priority comparison (lower priority evicted first; LRU tie-break).
    bool is_lower_gd_priority(int lhs, int rhs) const noexcept {
        const size_t a = static_cast<size_t>(lhs);
        const size_t b = static_cast<size_t>(rhs);
        if (gd_priority_[a] != gd_priority_[b]) {
            return gd_priority_[a] < gd_priority_[b];
        }
        return is_older_lru(lhs, rhs);
    }

    double gd_priority(int sid) const noexcept {
        return valid_slot(sid) ? gd_priority_[static_cast<size_t>(sid)] : 0.0;
    }

    void record_gd_eviction(int victim_sid) noexcept {
        if (!valid_slot(victim_sid)) return;
        const double p = gd_priority_[static_cast<size_t>(victim_sid)];
        if (p > gd_L_) gd_L_ = p;
    }

    // Transitions IDLE_COLD or IDLE_WARM -> ACTIVE. O(1).
    bool mark_active(int sid) noexcept {
        if (!valid_slot(sid) || active_count_ >= max_active_ || !is_idle(sid)) {
            return false;
        }
        states_[static_cast<size_t>(sid)] = SlotRetentionState::ACTIVE;
        ++active_count_;
        return true;
    }

    // Transitions ACTIVE or PARKED -> IDLE_WARM, retaining KV with GD-Size + LRU metadata. O(1).
    // When cached_tokens == 0, cost defaults to 1.0 (degrades cleanly to monotonic LRU).
    bool mark_idle_warm(int sid, int64_t done_ns, int cached_tokens = 0, bool was_hit = false) noexcept {
        if (!valid_slot(sid)) return false;
        const size_t idx = static_cast<size_t>(sid);
        const SlotRetentionState prev = states_[idx];
        if (prev == SlotRetentionState::ACTIVE) {
            --active_count_;
        } else if (prev == SlotRetentionState::PARKED) {
            --parked_count_;
        } else if (prev != SlotRetentionState::IDLE_WARM) {
            return false;
        }
        states_[idx]       = SlotRetentionState::IDLE_WARM;
        last_done_ns_[idx] = done_ns;
        done_seq_[idx]     = ++seq_counter_;
        hit_count_[idx]    = was_hit ? std::min<uint32_t>(hit_count_[idx] + 1U, 64U) : 1U;
        cached_len_[idx]   = std::max(0, cached_tokens);
        const double cost  = std::max(1.0, static_cast<double>(cached_len_[idx]))
                           * static_cast<double>(hit_count_[idx]);
        gd_priority_[idx]  = gd_L_ + cost;
        return true;
    }

    // Transitions any state -> IDLE_COLD, advancing GD-Size inflation clock if evicting warm KV. O(1).
    bool mark_idle_cold(int sid) noexcept {
        if (!valid_slot(sid)) return false;
        const size_t idx = static_cast<size_t>(sid);
        const SlotRetentionState prev = states_[idx];
        if (prev == SlotRetentionState::IDLE_WARM && gd_priority_[idx] > gd_L_) {
            gd_L_ = gd_priority_[idx];
        } else if (prev == SlotRetentionState::ACTIVE) {
            --active_count_;
        } else if (prev == SlotRetentionState::PARKED) {
            --parked_count_;
        }
        states_[idx]       = SlotRetentionState::IDLE_COLD;
        last_done_ns_[idx] = 0;
        done_seq_[idx]     = 0ULL;
        gd_priority_[idx]  = 0.0;
        hit_count_[idx]    = 0U;
        cached_len_[idx]   = 0;
        return true;
    }

    // Transitions ACTIVE -> PARKED. O(1).
    bool park_slot(int sid) noexcept {
        if (!valid_slot(sid) || parked_count_ >= max_parked_) return false;
        const size_t idx = static_cast<size_t>(sid);
        if (states_[idx] != SlotRetentionState::ACTIVE) return false;
        states_[idx] = SlotRetentionState::PARKED;
        --active_count_;
        ++parked_count_;
        return true;
    }

    // Transitions PARKED -> ACTIVE. O(1).
    bool resume_slot(int sid) noexcept {
        if (!valid_slot(sid) || active_count_ >= max_active_) return false;
        const size_t idx = static_cast<size_t>(sid);
        if (states_[idx] != SlotRetentionState::PARKED) return false;
        states_[idx] = SlotRetentionState::ACTIVE;
        --parked_count_;
        ++active_count_;
        return true;
    }

    // Picks the oldest IDLE_WARM slot matching `eligible_fn(sid)` for LRU eviction.
    // Complexity: Time O(S), Space O(1), where S = total_kv_slots.
    template <typename EligibleFn>
    int pick_lru_warm_victim(int exclude_sid, EligibleFn&& eligible_fn) const {
        int victim = -1;
        for (int sid = 0; sid < total_slots_; ++sid) {
            if (sid == exclude_sid) continue;
            if (states_[static_cast<size_t>(sid)] != SlotRetentionState::IDLE_WARM) continue;
            if (!eligible_fn(sid)) continue;
            if (victim < 0 || is_lower_gd_priority(sid, victim)) {
                victim = sid;
            }
        }
        return victim;
    }

private:
    bool valid_slot(int sid) const noexcept {
        return sid >= 0 && sid < total_slots_;
    }

    int                             total_slots_  = 0;
    int                             max_active_   = 0;
    int                             max_parked_   = 0;
    int                             active_count_ = 0;
    int                             parked_count_ = 0;
    uint64_t                        seq_counter_  = 0ULL;
    std::vector<SlotRetentionState> states_;
    double                          gd_L_         = 0.0;
    std::vector<int64_t>            last_done_ns_;
    std::vector<uint64_t>           done_seq_;
    std::vector<double>             gd_priority_;
    std::vector<uint32_t>           hit_count_;
    std::vector<int>                cached_len_;
};

// Stateless domain matcher selecting the optimal idle slot for an incoming prompt.
// Selection policy:
//   1) Maximum sliding-window-safe LCP across IDLE_WARM slots (MRU tie-break).
//   2) If no warm slot matches (LCP == 0), prefer lowest-index IDLE_COLD slot
//      to preserve warm KV prefixes in other slots.
//   3) If all idle slots are IDLE_WARM with LCP == 0, evict the LRU warm slot
//      (minimum last_done_ns).
//
// Exact Complexity:
//   Time:  O(S * L) worst-case, where S = total_kv_slots and
//          L = min(prompt_len, max_{s in IDLE_WARM} cached_len_s).
//          Cold/active/parked slots skip in O(1); mismatched warm slots early-exit
//          at the first differing token.
//   Space: O(1) auxiliary space (zero heap allocations).
struct PrefixSlotMatcher {
    static PrefixMatchResult select_idle_slot(
        const IdleKvRetention& retention,
        const std::vector<Gemma4PrefixCache>& slot_caches,
        const std::vector<int32_t>& prompt_ids,
        int effective_prompt_len)
    {
        const auto t0 = std::chrono::steady_clock::now();
        PrefixMatchResult res{};

        int best_match_sid = -1;
        int best_reuse     = 0;
        int first_cold_sid = -1;
        int lru_warm_sid   = -1;

        const int total_slots = retention.total_slots();
        const int n_caches    = static_cast<int>(slot_caches.size());
        for (int sid = 0; sid < total_slots; ++sid) {
            const SlotRetentionState st = retention.state(sid);
            if (st == SlotRetentionState::IDLE_COLD) {
                if (first_cold_sid < 0) {
                    first_cold_sid = sid;
                }
                continue;
            }
            if (st != SlotRetentionState::IDLE_WARM) {
                continue;
            }
            if (lru_warm_sid < 0 || retention.is_lower_gd_priority(sid, lru_warm_sid)) {
                lru_warm_sid = sid;
            }
            if (sid < n_caches) {
                const int reuse = slot_caches[static_cast<size_t>(sid)].compute_reuse_len(
                    prompt_ids, effective_prompt_len);
                if (reuse > best_reuse ||
                    (reuse > 0 && reuse == best_reuse &&
                     (best_match_sid < 0 || retention.is_newer_mru(sid, best_match_sid)))) {
                    best_reuse     = reuse;
                    best_match_sid = sid;
                }
            }
        }

        if (best_match_sid >= 0) {
            res.slot_id   = best_match_sid;
            res.reuse_len = best_reuse;
            res.was_warm  = true;
        } else if (first_cold_sid >= 0) {
            res.slot_id   = first_cold_sid;
            res.reuse_len = 0;
            res.was_warm  = false;
        } else if (lru_warm_sid >= 0) {
            res.slot_id   = lru_warm_sid;
            res.reuse_len = 0;
            res.was_warm  = true;
        }

        res.match_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t0).count();
        return res;
    }
};

} // namespace gemma4
