#pragma once

#include <algorithm>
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

} // namespace gemma4
