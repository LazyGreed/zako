#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "kv_page_pool.hpp"

namespace zako_kv {

// Compact boundary checkpoint for hybrid linear-attention (GDN + PLE + QSA tail) models.
struct RadixGdnCheckpoint {
    int pos = 0;                 // Exact token count covered (multiple of page_tokens)
    bool has_next_tok = false;
    int64_t next_tok = 0;
    size_t bytes = 0;            // Approximate host RAM footprint
    int64_t ple_prev[2] = {0, 0};
    std::vector<uint16_t> ple_conv;
    std::vector<int8_t> gdn_state_q8;  // Per-row INT8 quantized GDN recurrent state
    std::vector<float> gdn_state_sc;   // Per-row FP32 absmax scales
    std::vector<float> gdn_conv;
    std::vector<uint16_t> idx_tail;
    bool has_dflash_saved = false;
    int df_ctx_len_saved = 0;
    size_t df_bytes = 0;
    std::vector<uint16_t> df_k;
    std::vector<uint16_t> df_v;
};

// Page-aligned Radix Tree over PagedKvPool physical pages.
// - Each node edge owns k >= 1 full pages (k * page_tokens tokens) and holds +1 pin on each
//   physical page in PagedKvPool so completed KV pages survive slot release in GPU VRAM.
// - Children are keyed by the first page's standalone token-block hash for O(1) branching.
// - Leaf-first LRU eviction unpins unreferenced leaf pages (refcount == 1) back to PagedKvPool
//   whenever VRAM free pages run low.
class RadixKvTree {
public:
    struct Node {
        Node* parent = nullptr;
        uint64_t edge_key = 0ULL;
        std::vector<int64_t> tokens;
        std::vector<int32_t> phys_pages;
        std::vector<uint64_t> page_hashes;
        std::unordered_map<uint64_t, std::unique_ptr<Node>> children;
        uint64_t last_used = 0ULL;
        uint32_t hit_count = 1U;
        double gd_priority = 0.0;
        std::shared_ptr<RadixGdnCheckpoint> gdn_ckpt;
    };

    struct MatchResult {
        int matched_pages = 0;
        int matched_tokens = 0;
        std::vector<int32_t> phys_pages;
        int ckpt_pages = 0;
        int ckpt_tokens = 0;
        std::shared_ptr<RadixGdnCheckpoint> gdn_ckpt;
    };

    struct PrefixPeek {
        int matched_pages = 0;
        int matched_tokens = 0;
        int ckpt_pages = 0;
        int ckpt_tokens = 0;
    };

    // Read-only prefix probe for scheduler admission scoring (does NOT mutate LRU timestamps or stats).
    PrefixPeek peek_prefix(const std::vector<int64_t>& prompt_ids) const noexcept {
        PrefixPeek res;
        const int total_pages = static_cast<int>(prompt_ids.size()) / page_tokens_;
        if (total_pages <= 0) return res;
        const Node* cur = root_.get();
        int pg_off = 0;
        while (pg_off < total_pages) {
            const uint64_t key = hash_single_page(prompt_ids.data() + static_cast<size_t>(pg_off) * page_tokens_, page_tokens_);
            auto it = cur->children.find(key);
            if (it == cur->children.end()) break;
            const Node* child = it->second.get();
            const int edge_pages = static_cast<int>(child->phys_pages.size());
            const int common = common_prefix_pages(
                child->tokens.data(), edge_pages,
                prompt_ids.data() + static_cast<size_t>(pg_off) * page_tokens_, total_pages - pg_off
            );
            if (common == 0) break;
            pg_off += common;
            res.matched_pages = pg_off;
            res.matched_tokens = pg_off * page_tokens_;
            if (common == edge_pages && child->gdn_ckpt && child->gdn_ckpt->pos == res.matched_tokens) {
                res.ckpt_pages = res.matched_pages;
                res.ckpt_tokens = res.matched_tokens;
            }
            if (common < edge_pages) break;
            cur = child;
        }
        return res;
    }

    explicit RadixKvTree(int32_t page_tokens = 256)
        : page_tokens_(std::max<int32_t>(1, page_tokens)),
          root_(std::make_unique<Node>()) {}

    using DeltaCallback = std::function<void(bool is_insert, uint64_t page_hash)>;

    static constexpr uint64_t kFnv1aOffsetBasis = 0xcbf29ce484222325ULL;
    static constexpr uint64_t kFnv1aPrime = 0x100000001b3ULL;

    void set_delta_callback(DeltaCallback cb) {
        delta_cb_ = std::move(cb);
    }

    void set_delta_tracking(bool enabled) noexcept {
        delta_tracking_ = enabled;
        if (!enabled) {
            pending_deltas_.clear();
            pending_cleared_ = false;
        }
    }

    bool delta_tracking() const noexcept { return delta_tracking_; }

    bool has_pending_deltas() const noexcept {
        return pending_cleared_ || !pending_deltas_.empty();
    }

    bool drain_deltas(std::vector<std::pair<bool, uint64_t>>& out_events, bool& out_cleared) {
        if (!pending_cleared_ && pending_deltas_.empty()) {
            out_cleared = false;
            out_events.clear();
            return false;
        }
        out_cleared = pending_cleared_;
        out_events.swap(pending_deltas_);
        pending_deltas_.clear();
        pending_cleared_ = false;
        return true;
    }

    void reset(PagedKvPool* pool = nullptr) {
        const bool had_pages = (cached_pages_ > 0);
        if (delta_cb_ && had_pages) {
            emit_evict_subtree(root_.get());
        }
        if (pool) unpin_subtree(root_.get(), *pool);
        root_ = std::make_unique<Node>();
        cached_pages_ = 0;
        gdn_ckpt_bytes_ = 0;
        dflash_ckpt_bytes_ = 0;
        gdn_ckpt_count_ = 0;
        clock_ = 0;
        gd_L_ = 0.0;
        hits_ = 0;
        misses_ = 0;
        evictions_ = 0;
        if (delta_tracking_ && had_pages) {
            pending_deltas_.clear();
            pending_cleared_ = true;
        }
    }

    static uint64_t hash_page_chain(uint64_t prev_hash, const int64_t* toks, int32_t page_tokens) noexcept {
        // Match zako_kv::hash_prefix_page (SplitMix64-chained FNV-1a + length finalizer).
        uint64_t h = kFnv1aOffsetBasis ^ splitmix64(prev_hash);
        if (toks != nullptr && page_tokens > 0) {
            for (int32_t i = 0; i < page_tokens; ++i) {
                h ^= static_cast<uint64_t>(toks[i]);
                h *= kFnv1aPrime;
            }
        }
        const uint64_t count = (page_tokens > 0) ? static_cast<uint64_t>(page_tokens) : 0ULL;
        return splitmix64(h ^ count);
    }

    static uint64_t hash_single_page(const int64_t* toks, int32_t page_tokens) noexcept {
        return hash_page_chain(kFnv1aOffsetBasis, toks, page_tokens);
    }

    MatchResult match_prefix(const std::vector<int64_t>& prompt_ids) {
        MatchResult res;
        const int total_pages = static_cast<int>(prompt_ids.size()) / page_tokens_;
        if (total_pages <= 0) {
            ++misses_;
            return res;
        }
        const uint64_t now = ++clock_;
        Node* cur = root_.get();
        cur->last_used = now;
        int pg_off = 0;

        while (pg_off < total_pages) {
            const uint64_t key = hash_single_page(prompt_ids.data() + static_cast<size_t>(pg_off) * page_tokens_, page_tokens_);
            auto it = cur->children.find(key);
            if (it == cur->children.end()) break;
            Node* child = it->second.get();
            const int edge_pages = static_cast<int>(child->phys_pages.size());
            const int common = common_prefix_pages(
                child->tokens.data(), edge_pages,
                prompt_ids.data() + static_cast<size_t>(pg_off) * page_tokens_, total_pages - pg_off
            );
            if (common == 0) break;

            touch_node(child, now, true);
            for (int i = 0; i < common; ++i) {
                res.phys_pages.push_back(child->phys_pages[static_cast<size_t>(i)]);
            }
            pg_off += common;
            res.matched_pages = pg_off;
            res.matched_tokens = pg_off * page_tokens_;

            if (common == edge_pages && child->gdn_ckpt && child->gdn_ckpt->pos == res.matched_tokens) {
                res.ckpt_pages = res.matched_pages;
                res.ckpt_tokens = res.matched_tokens;
                res.gdn_ckpt = child->gdn_ckpt;
            }
            if (common < edge_pages) break;
            cur = child;
        }

        if (res.matched_pages > 0) ++hits_;
        else ++misses_;
        return res;
    }

    int insert_prefix(
        PagedKvPool& pool,
        const std::vector<int64_t>& prompt_ids,
        const std::vector<int32_t>& phys_pages,
        std::shared_ptr<RadixGdnCheckpoint> gdn_ckpt = nullptr
    ) {
        const int total_pages = std::min<int>(
            static_cast<int>(prompt_ids.size()) / page_tokens_,
            static_cast<int>(phys_pages.size())
        );
        if (total_pages <= 0) return 0;

        const uint64_t now = ++clock_;
        Node* cur = root_.get();
        cur->last_used = now;
        uint64_t cur_hash = kFnv1aOffsetBasis;
        int pg_off = 0;
        int newly_pinned = 0;

        while (pg_off < total_pages) {
            const uint64_t key = hash_single_page(prompt_ids.data() + static_cast<size_t>(pg_off) * page_tokens_, page_tokens_);
            auto it = cur->children.find(key);
            if (it == cur->children.end()) {
                auto leaf = std::make_unique<Node>();
                leaf->parent = cur;
                leaf->edge_key = key;
                const int rem = total_pages - pg_off;
                leaf->tokens.assign(
                    prompt_ids.begin() + static_cast<ptrdiff_t>(pg_off) * page_tokens_,
                    prompt_ids.begin() + static_cast<ptrdiff_t>(total_pages) * page_tokens_
                );
                leaf->phys_pages.reserve(static_cast<size_t>(rem));
                bool pin_ok = true;
                for (int i = 0; i < rem; ++i) {
                    const int32_t p = phys_pages[static_cast<size_t>(pg_off + i)];
                    if (!pool.pin_page(p)) {
                        pin_ok = false;
                        break;
                    }
                    leaf->phys_pages.push_back(p);
                }
                if (!pin_ok) {
                    for (int32_t p : leaf->phys_pages) pool.unpin_page(p);
                    return newly_pinned;
                }
                leaf->page_hashes.reserve(static_cast<size_t>(rem));
                for (int i = 0; i < rem; ++i) {
                    cur_hash = hash_page_chain(
                        cur_hash,
                        leaf->tokens.data() + static_cast<size_t>(i) * page_tokens_,
                        page_tokens_
                    );
                    leaf->page_hashes.push_back(cur_hash);
                    record_delta(true, cur_hash);
                }
                newly_pinned += rem;
                cached_pages_ += rem;
                touch_node(leaf.get(), now, false);
                Node* leaf_ptr = leaf.get();
                cur->children.emplace(key, std::move(leaf));
                cur = leaf_ptr;
                pg_off = total_pages;
                break;
            }

            Node* child = it->second.get();
            const int edge_pages = static_cast<int>(child->phys_pages.size());
            const int common = common_prefix_pages(
                child->tokens.data(), edge_pages,
                prompt_ids.data() + static_cast<size_t>(pg_off) * page_tokens_, total_pages - pg_off
            );
            // Guard against 64-bit edge_key collision: never split a 0-page edge or attach a checkpoint to a mismatched node.
            if (common == 0) return newly_pinned;

            if (common < edge_pages) {
                auto split_parent = std::make_unique<Node>();
                split_parent->parent = cur;
                split_parent->edge_key = child->edge_key;
                split_parent->hit_count = child->hit_count;
                split_parent->tokens.assign(
                    child->tokens.begin(),
                    child->tokens.begin() + static_cast<ptrdiff_t>(common) * page_tokens_
                );
                split_parent->phys_pages.assign(
                    child->phys_pages.begin(),
                    child->phys_pages.begin() + common
                );
                split_parent->page_hashes.assign(
                    child->page_hashes.begin(),
                    child->page_hashes.begin() + common
                );

                std::unique_ptr<Node> moved_child = std::move(it->second);
                cur->children.erase(it);

                moved_child->tokens.erase(
                    moved_child->tokens.begin(),
                    moved_child->tokens.begin() + static_cast<ptrdiff_t>(common) * page_tokens_
                );
                moved_child->phys_pages.erase(
                    moved_child->phys_pages.begin(),
                    moved_child->phys_pages.begin() + common
                );
                moved_child->page_hashes.erase(
                    moved_child->page_hashes.begin(),
                    moved_child->page_hashes.begin() + common
                );
                moved_child->parent = split_parent.get();
                moved_child->edge_key = hash_single_page(moved_child->tokens.data(), page_tokens_);
                recompute_gd_priority(moved_child.get());
                touch_node(split_parent.get(), now, false);
                const uint64_t tail_key = moved_child->edge_key;
                split_parent->children.emplace(tail_key, std::move(moved_child));

                Node* sp_ptr = split_parent.get();
                cur->children.emplace(sp_ptr->edge_key, std::move(split_parent));
                cur = sp_ptr;
                if (!cur->page_hashes.empty()) cur_hash = cur->page_hashes.back();
                pg_off += common;
                continue;
            }

            touch_node(child, now, true);
            cur = child;
            if (!cur->page_hashes.empty()) cur_hash = cur->page_hashes.back();
            pg_off += edge_pages;
        }

        if (pg_off == total_pages && gdn_ckpt && gdn_ckpt->pos == total_pages * page_tokens_) {
            attach_gdn_checkpoint(cur, std::move(gdn_ckpt));
        }
        return newly_pinned;
    }

    int32_t evict_lru_leaves(PagedKvPool& pool, int32_t min_pages) {
        int32_t freed = 0;
        while (freed < min_pages) {
            Node* victim = find_oldest_evictable_leaf(root_.get(), pool);
            if (!victim) break;
            if (victim->gd_priority > gd_L_) gd_L_ = victim->gd_priority;
            for (uint64_t h : victim->page_hashes) {
                record_delta(false, h);
            }
            for (int32_t p : victim->phys_pages) {
                pool.unpin_page(p);
                ++freed;
                --cached_pages_;
            }
            detach_gdn_checkpoint(victim);
            ++evictions_;
            Node* parent = victim->parent;
            if (parent) {
                parent->children.erase(victim->edge_key);
            } else {
                break;
            }
        }
        return freed;
    }

    size_t trim_gdn_checkpoints(size_t max_bytes) {
        size_t freed_bytes = 0;
        while (gdn_ckpt_bytes_ > max_bytes) {
            Node* victim = find_oldest_gdn_node(root_.get());
            if (!victim) break;
            freed_bytes += victim->gdn_ckpt->bytes;
            detach_gdn_checkpoint(victim);
        }
        return freed_bytes;
    }

    int32_t page_tokens() const noexcept { return page_tokens_; }
    int32_t cached_pages() const noexcept { return cached_pages_; }
    size_t gdn_ckpt_bytes() const noexcept { return gdn_ckpt_bytes_; }
    size_t dflash_ckpt_bytes() const noexcept { return dflash_ckpt_bytes_; }
    size_t gdn_ckpt_count() const noexcept { return gdn_ckpt_count_; }
    uint64_t hits() const noexcept { return hits_; }
    uint64_t misses() const noexcept { return misses_; }
    uint64_t evictions() const noexcept { return evictions_; }

private:
    int common_prefix_pages(const int64_t* a, int a_pages, const int64_t* b, int b_pages) const noexcept {
        const int lim = std::min(a_pages, b_pages);
        int matched = 0;
        for (int p = 0; p < lim; ++p) {
            const int64_t* ap = a + static_cast<size_t>(p) * page_tokens_;
            const int64_t* bp = b + static_cast<size_t>(p) * page_tokens_;
            bool eq = true;
            for (int j = 0; j < page_tokens_; ++j) {
                if (ap[j] != bp[j]) { eq = false; break; }
            }
            if (!eq) break;
            ++matched;
        }
        return matched;
    }

    void attach_gdn_checkpoint(Node* node, std::shared_ptr<RadixGdnCheckpoint> ckpt) {
        detach_gdn_checkpoint(node);
        if (ckpt) {
            gdn_ckpt_bytes_ += ckpt->bytes;
            dflash_ckpt_bytes_ += ckpt->df_bytes;
            ++gdn_ckpt_count_;
            node->gdn_ckpt = std::move(ckpt);
        }
    }

    void detach_gdn_checkpoint(Node* node) {
        if (node && node->gdn_ckpt) {
            if (gdn_ckpt_bytes_ >= node->gdn_ckpt->bytes) gdn_ckpt_bytes_ -= node->gdn_ckpt->bytes;
            else gdn_ckpt_bytes_ = 0;
            if (dflash_ckpt_bytes_ >= node->gdn_ckpt->df_bytes) dflash_ckpt_bytes_ -= node->gdn_ckpt->df_bytes;
            else dflash_ckpt_bytes_ = 0;
            if (gdn_ckpt_count_ > 0) --gdn_ckpt_count_;
            node->gdn_ckpt.reset();
        }
    }

    static bool is_leaf_evictable(const Node* node, const PagedKvPool& pool) noexcept {
        if (!node || !node->parent || !node->children.empty()) return false;
        for (int32_t p : node->phys_pages) {
            // Only pages pinned solely by this tree leaf (refcount == 1) are evictable.
            // Reject both refcount > 1 (in use by a slot) and refcount == 0 (invalid/desynced).
            if (pool.page_refcount(p) != 1U) return false;
        }
        return true;
    }

    void recompute_gd_priority(Node* node) const noexcept {
        if (!node) return;
        const double sz = static_cast<double>(std::max<size_t>(1, node->phys_pages.size()));
        node->gd_priority = gd_L_ + static_cast<double>(std::max<uint32_t>(1U, node->hit_count)) / sz;
    }

    void touch_node(Node* node, uint64_t now, bool count_hit) const noexcept {
        if (!node) return;
        node->last_used = now;
        if (count_hit && node->hit_count < UINT32_MAX) ++node->hit_count;
        recompute_gd_priority(node);
    }

    // SLRU + GD-Size: evict probationary leaves (hit_count < 2) before
    // protected hot system/tool prefix leaves (hit_count >= 2), then GD-Size + LRU.
    static bool is_better_leaf_victim(const Node* cand, const Node* best) noexcept {
        if (!best) return true;
        const bool cand_protected = (cand->hit_count >= 2U);
        const bool best_protected = (best->hit_count >= 2U);
        if (cand_protected != best_protected) return !cand_protected;
        if (cand->gd_priority != best->gd_priority) return cand->gd_priority < best->gd_priority;
        return cand->last_used < best->last_used;
    }

    Node* find_oldest_evictable_leaf(Node* cur, const PagedKvPool& pool) const noexcept {
        if (!cur) return nullptr;
        if (cur->children.empty()) {
            return is_leaf_evictable(cur, pool) ? cur : nullptr;
        }
        Node* best = nullptr;
        for (const auto& kv : cur->children) {
            Node* cand = find_oldest_evictable_leaf(kv.second.get(), pool);
            if (cand && is_better_leaf_victim(cand, best)) {
                best = cand;
            }
        }
        return best;
    }

    // Prefer pruning linear-chain interior checkpoints (1 child) before fork (>=2) or leaf/end (0).
    static bool is_better_gdn_victim(const Node* cand, const Node* best) noexcept {
        if (!best) return true;
        const bool cand_linear = (cand->children.size() == 1);
        const bool best_linear = (best->children.size() == 1);
        if (cand_linear != best_linear) return cand_linear;
        const double c_score = static_cast<double>(std::max<uint32_t>(1U, cand->hit_count)) /
                               static_cast<double>(std::max<size_t>(1, cand->gdn_ckpt->bytes));
        const double b_score = static_cast<double>(std::max<uint32_t>(1U, best->hit_count)) /
                               static_cast<double>(std::max<size_t>(1, best->gdn_ckpt->bytes));
        if (c_score != b_score) return c_score < b_score;
        return cand->last_used < best->last_used;
    }

    Node* find_oldest_gdn_node(Node* cur) const noexcept {
        if (!cur) return nullptr;
        Node* best = (cur->gdn_ckpt != nullptr) ? cur : nullptr;
        for (const auto& kv : cur->children) {
            Node* cand = find_oldest_gdn_node(kv.second.get());
            if (cand && is_better_gdn_victim(cand, best)) {
                best = cand;
            }
        }
        return best;
    }

    void record_delta(bool is_insert, uint64_t page_hash) {
        if (delta_tracking_) {
            pending_deltas_.emplace_back(is_insert, page_hash);
        }
        if (delta_cb_) {
            delta_cb_(is_insert, page_hash);
        }
    }

    void emit_evict_subtree(Node* cur) {
        if (!cur) return;
        for (auto& kv : cur->children) emit_evict_subtree(kv.second.get());
        for (uint64_t h : cur->page_hashes) delta_cb_(false, h);
    }

    void unpin_subtree(Node* cur, PagedKvPool& pool) {
        if (!cur) return;
        for (auto& kv : cur->children) unpin_subtree(kv.second.get(), pool);
        for (int32_t p : cur->phys_pages) pool.unpin_page(p);
        cur->phys_pages.clear();
        cur->page_hashes.clear();
        cur->gdn_ckpt.reset();
        cur->children.clear();
    }

    int32_t page_tokens_ = 256;
    bool delta_tracking_ = false;
    bool pending_cleared_ = false;
    std::vector<std::pair<bool, uint64_t>> pending_deltas_;
    DeltaCallback delta_cb_;
    std::unique_ptr<Node> root_;
    int32_t cached_pages_ = 0;
    size_t gdn_ckpt_bytes_ = 0;
    size_t dflash_ckpt_bytes_ = 0;
    size_t gdn_ckpt_count_ = 0;
    uint64_t clock_ = 0;
    double gd_L_ = 0.0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t evictions_ = 0;
};

}  // namespace zako_kv
