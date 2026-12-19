#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <unordered_map>
#include <vector>

namespace bw_contract {

inline int dflash_pruned_vocab_from_env() {
    const char* env = std::getenv("ZAKO_DFLASH_PRUNED_VOCAB");
    if (!env || env[0] == '\0') return 0; // opt-in: 0 = full vocab
    int v = std::atoi(env);
    return (v < 0) ? 0 : v;
}

inline int dflash_prompt_tokens_from_env() {
    const char* env = std::getenv("ZAKO_DFLASH_PROMPT_TOKENS");
    if (!env || env[0] == '\0') return 1024;
    int v = std::atoi(env);
    return (v < 0) ? 0 : v;
}

inline size_t dflash_selector_cache_mib_from_env() {
    const char* env = std::getenv("ZAKO_DFLASH_SELECTOR_CACHE_MIB");
    if (!env || env[0] == '\0') return 16ULL;
    long v = std::strtol(env, nullptr, 10);
    return (v < 0) ? 0ULL : static_cast<size_t>(v);
}

// ActiveVocabTable: Zero-copy pruned LM-head index table combining:
//   - Base frequent vocabulary (e.g. 40,000 tokens)
//   - Up to max_prompt_tokens (e.g. 1,024) dynamic active-prompt tokens
// Indexed directly into the main model LM-head (0 MiB duplicate draft-head VRAM).
class ActiveVocabTable {
public:
    void init(int full_vocab, int base_vocab = 40000, int max_prompt_tokens = 1024,
              const std::vector<int32_t>* custom_base_ids = nullptr) {
        full_vocab_ = std::max(0, full_vocab);
        max_prompt_tokens_ = std::max(0, max_prompt_tokens);
        base_ids_.clear();
        active_ids_.clear();
        full_to_active_.clear();

        if (base_vocab <= 0 || full_vocab_ <= 0) {
            enabled_ = false;
            return;
        }

        const int clamped_base = std::min(base_vocab, full_vocab_);
        base_ids_.reserve(static_cast<size_t>(clamped_base));
        if (custom_base_ids && !custom_base_ids->empty()) {
            for (int32_t id : *custom_base_ids) {
                if (id < 0 || id >= full_vocab_) continue;
                if (full_to_active_.count(id)) continue;
                full_to_active_[id] = static_cast<int32_t>(base_ids_.size());
                base_ids_.push_back(id);
                if (static_cast<int>(base_ids_.size()) >= clamped_base) break;
            }
        } else {
            for (int32_t id = 0; id < clamped_base; ++id) {
                full_to_active_[id] = id;
                base_ids_.push_back(id);
            }
        }
        active_ids_ = base_ids_;
        enabled_ = true;
    }

    // Reset dynamic prompt tokens while preserving the base frequent vocabulary.
    void reset_prompt_tokens() {
        if (!enabled_) return;
        for (size_t i = base_ids_.size(); i < active_ids_.size(); ++i) {
            full_to_active_.erase(active_ids_[i]);
        }
        active_ids_.resize(base_ids_.size());
    }

    // Inject up to max_prompt_tokens unique out-of-base token IDs from the active prompt.
    // Returns number of newly added dynamic tokens.
    template <typename IntT>
    int inject_prompt_tokens(const IntT* tokens, int n_tokens) {
        if (!enabled_ || !tokens || n_tokens <= 0 || max_prompt_tokens_ <= 0) return 0;
        reset_prompt_tokens();
        int added = 0;
        for (int i = 0; i < n_tokens && added < max_prompt_tokens_; ++i) {
            const int32_t id = static_cast<int32_t>(tokens[i]);
            if (id < 0 || id >= full_vocab_) continue;
            if (full_to_active_.count(id)) continue;
            full_to_active_[id] = static_cast<int32_t>(active_ids_.size());
            active_ids_.push_back(id);
            added++;
        }
        return added;
    }

    bool enabled() const noexcept { return enabled_; }
    int full_vocab() const noexcept { return full_vocab_; }
    int base_count() const noexcept { return static_cast<int>(base_ids_.size()); }
    int active_count() const noexcept { return static_cast<int>(active_ids_.size()); }
    int dynamic_count() const noexcept { return active_count() - base_count(); }
    const std::vector<int32_t>& active_ids() const noexcept { return active_ids_; }

    int32_t active_to_full(int32_t active_idx) const noexcept {
        if (active_idx < 0 || active_idx >= static_cast<int32_t>(active_ids_.size())) return -1;
        return active_ids_[static_cast<size_t>(active_idx)];
    }

    int32_t full_to_active(int32_t full_id) const {
        auto it = full_to_active_.find(full_id);
        return (it == full_to_active_.end()) ? -1 : it->second;
    }

    static size_t selector_cache_entries(size_t cache_mib, size_t row_bytes) noexcept {
        if (cache_mib == 0 || row_bytes == 0) return 0;
        return (cache_mib * 1024ULL * 1024ULL) / row_bytes;
    }

private:
    bool enabled_ = false;
    int full_vocab_ = 0;
    int max_prompt_tokens_ = 1024;
    std::vector<int32_t> base_ids_;
    std::vector<int32_t> active_ids_;
    std::unordered_map<int32_t, int32_t> full_to_active_;
};

} // namespace bw_contract
