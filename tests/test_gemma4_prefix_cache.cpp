#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "gemma4_prefix_cache.hpp"

using gemma4::Gemma4PrefixCache;

static std::vector<int32_t> make_seq(int len, int32_t offset = 100) {
    std::vector<int32_t> v(len);
    for (int i = 0; i < len; ++i) {
        v[i] = offset + i;
    }
    return v;
}

static void test_empty_and_reset() {
    Gemma4PrefixCache cache(1024);
    auto p1 = make_seq(64);
    assert(cache.compute_lcp(p1) == 0);
    assert(cache.compute_reuse_len(p1) == 0);

    cache.commit_prefill(p1.data(), 0, static_cast<int>(p1.size()));
    assert(cache.valid_len == 64);
    assert(cache.cached_tokens.size() == 64);

    // Empty prompt -> 0
    std::vector<int32_t> empty;
    assert(cache.compute_reuse_len(empty) == 0);

    // Single-token prompt -> 0 (must evaluate last token)
    std::vector<int32_t> single = {p1[0]};
    assert(cache.compute_reuse_len(single) == 0);

    // Reset clears everything
    cache.reset();
    assert(cache.valid_len == 0);
    assert(cache.written_len == 0);
    assert(cache.cached_tokens.empty());
    assert(cache.compute_reuse_len(p1) == 0);
}

static void test_exact_multiturn_continuation() {
    Gemma4PrefixCache cache(1024);
    // Turn 1: 1200 prompt tokens + 31 decoded tokens cached (> sliding_window=1024)
    auto t1_prompt = make_seq(1200, 10);
    assert(cache.compute_reuse_len(t1_prompt) == 0);
    cache.commit_prefill(t1_prompt.data(), 0, static_cast<int>(t1_prompt.size()));
    for (int i = 0; i < 31; ++i) {
        cache.append_token(5000 + i);
    }
    assert(cache.valid_len == 1231);

    // Turn 2: Turn 1 prompt + 32 generated tokens + 40 new follow-up tokens
    std::vector<int32_t> t2_prompt = t1_prompt;
    for (int i = 0; i < 32; ++i) {
        t2_prompt.push_back(5000 + i);
    }
    for (int i = 0; i < 40; ++i) {
        t2_prompt.push_back(9000 + i);
    }

    // lcp == prev_len == 1231; prev_len <= lcp + 1 holds even though prev_len > 1024
    assert(cache.compute_lcp(t2_prompt) == 1231);
    int reuse = cache.compute_reuse_len(t2_prompt);
    assert(reuse == 1231);

    cache.commit_prefill(t2_prompt.data(), reuse, static_cast<int>(t2_prompt.size()));
    assert(cache.valid_len == static_cast<int>(t2_prompt.size()));
    assert(cache.cached_tokens == t2_prompt);
}

static void test_prompt_equals_lcp_reevaluates_last_token() {
    Gemma4PrefixCache cache(1024);
    auto p1 = make_seq(1500, 1);
    cache.commit_prefill(p1.data(), 0, static_cast<int>(p1.size()));

    // Identical prompt repeated: lcp == 1500 == prompt_ids.size().
    // Must return 1499 so last token is freshly evaluated for d_logits.
    // Also prev_len (1500) <= reuse (1499) + 1 holds, so sliding window is intact!
    assert(cache.compute_lcp(p1) == 1500);
    assert(cache.compute_reuse_len(p1) == 1499);
}

static void test_single_token_divergence() {
    Gemma4PrefixCache cache(1024);
    // Case A: prev_len <= sliding_window (500 <= 1024) -> divergence anywhere is safe
    auto p1 = make_seq(500, 1);
    cache.commit_prefill(p1.data(), 0, static_cast<int>(p1.size()));

    auto p2 = p1;
    p2[300] = 999999; // diverges at index 300
    assert(cache.compute_lcp(p2) == 300);
    assert(cache.compute_reuse_len(p2) == 300);

    // Case B: prev_len > sliding_window (1500 > 1024), diverges at very last token (index 1499)
    // lcp == 1499 == prev_len - 1 -> prev_len <= lcp + 1 -> sliding window [476..1498] is STILL intact!
    auto p3 = make_seq(1500, 1);
    cache.reset();
    cache.commit_prefill(p3.data(), 0, static_cast<int>(p3.size()));

    auto p4 = p3;
    p4[1499] = 888888;
    p4.push_back(777777);
    assert(cache.compute_lcp(p4) == 1499);
    assert(cache.compute_reuse_len(p4) == 1499);

    // Case C: prev_len > sliding_window (1500 > 1024), diverges at index 1499 AND prompt length == 1500
    // lcp == 1499, reuse == min(1499, 1499) == 1499 -> still safe!
    auto p5 = p3;
    p5[1499] = 888888;
    assert(cache.compute_reuse_len(p5) == 1499);
}

static void test_sliding_window_overwrite_safety() {
    Gemma4PrefixCache cache(1024); // ring_cap defaults to sliding_window=1024
    auto p1 = make_seq(1500, 1);
    cache.commit_prefill(p1.data(), 0, static_cast<int>(p1.size()));

    // Diverges at index 1498: prev_len=1500 > lcp+1 (1499) and prev_len > 1024.
    // Ring buffer holds [476..1499]; pos=1498 needs [475..1497], so pos 475 was overwritten!
    // Must fall back safely to 0.
    auto p2 = p1;
    p2[1498] = 777777;
    assert(cache.compute_lcp(p2) == 1498);
    assert(cache.compute_reuse_len(p2) == 0);

    // Diverges early at index 600: pos 0..475 were overwritten in ring buffer -> must return 0.
    auto p3 = p1;
    p3[600] = 666666;
    assert(cache.compute_lcp(p3) == 600);
    assert(cache.compute_reuse_len(p3) == 0);

    // With larger actual ring_cap (e.g. sliding_window + chunk_cap = 5120 > 1500):
    // Nothing wrapped at prev_len=1500, so reusing 1498 is safe!
    Gemma4PrefixCache large_ring(1024, 5120);
    large_ring.commit_prefill(p1.data(), 0, static_cast<int>(p1.size()));
    assert(large_ring.compute_reuse_len(p2) == 1498);

    // When prev_len exceeds ring_cap=5120 (e.g. 6000), intact_start = 880.
    // If reuse=1500, needed_start = 477 < 880 -> unsafe -> 0!
    auto p_long = make_seq(6000, 1);
    large_ring.reset();
    large_ring.commit_prefill(p_long.data(), 0, static_cast<int>(p_long.size()));
    auto p_div = p_long;
    p_div[1500] = 555555;
    assert(large_ring.compute_reuse_len(p_div) == 0);

    // If reuse=5999 (or 6000 continuation), needed_start >= 4976 >= 880 -> safe!
    auto p_cont = p_long;
    p_cont.push_back(444444);
    assert(large_ring.compute_reuse_len(p_cont) == 6000);
}

static void test_speculative_verify_and_env_toggle() {
    Gemma4PrefixCache cache(1024); // ring_cap=1024
    auto p1 = make_seq(1200, 1);
    cache.commit_prefill(p1.data(), 0, static_cast<int>(p1.size()));

    // Spec verify batch of B=5 wrote slots 1200..1204, only 2 accepted (1200, 1201)
    int32_t acc[2] = {9001, 9002};
    cache.append_verified(acc, 2, 5);
    assert(cache.valid_len == 1202);
    assert(cache.written_len == 1205);

    // With ring_cap=1024, written_len=1205 overwrote 180, while pos=1202 needs 179 -> unsafe -> 0!
    auto p2 = p1;
    p2.push_back(9001);
    p2.push_back(9002);
    p2.push_back(9999);
    assert(cache.compute_reuse_len(p2) == 0);

    // With realistic engine ring_cap=5120, written_len=1205 never wrapped -> safe -> 1202!
    Gemma4PrefixCache engine_cache(1024, 5120);
    engine_cache.commit_prefill(p1.data(), 0, static_cast<int>(p1.size()));
    engine_cache.append_verified(acc, 2, 5);
    assert(engine_cache.compute_reuse_len(p2) == 1202);

    // Env toggle ZAKO_GEMMA4_PREFIX_CACHE=0 disables reuse cleanly
    setenv("ZAKO_GEMMA4_PREFIX_CACHE", "0", 1);
    engine_cache.load_env_override();
    assert(!engine_cache.enabled);
    assert(engine_cache.compute_reuse_len(p2) == 0);

    setenv("ZAKO_GEMMA4_PREFIX_CACHE", "1", 1);
    engine_cache.load_env_override();
    assert(engine_cache.enabled);
    assert(engine_cache.compute_reuse_len(p2) == 1202);
    unsetenv("ZAKO_GEMMA4_PREFIX_CACHE");
}

static void test_multimodal_cache_isolation() {
    Gemma4PrefixCache cache(1024, 2144);
    auto ids = make_seq(16);
    ids.insert(ids.end(), 560, 258880);
    ids.insert(ids.end(), {258881, 5, 6});
    cache.commit_prefill(ids.data(), 0, 100);
    assert(cache.compute_reuse_len(ids) == 100); // Would resume inside the image.
    auto* request = cache.begin_request(true);
    assert(!request);
    assert(cache.cached_tokens.empty() && cache.valid_len == 0 && cache.written_len == 0);
    auto* text = cache.begin_request(false);
    assert(text && text->compute_reuse_len(ids) == 0);
    text->commit_prefill(ids.data(), 0, 16);
    text->append_token(ids[16]);
    text->append_verified(ids.data() + 17, 2, 4);
    assert(text->compute_reuse_len(ids) == 19);
    assert(!cache.begin_request(true));
    assert(cache.begin_request(false)->compute_reuse_len(ids) == 0);
}

static void test_idle_retention_gd_size_eviction() {
    gemma4::IdleKvRetention ret;
    ret.init(2, 2, 0);
    std::vector<gemma4::Gemma4PrefixCache> caches(2, gemma4::Gemma4PrefixCache(1024, 4096));

    // Slot 0: long, reused warm prefix (2048 tokens, hit -> high GD-Size priority)
    auto p0 = make_seq(2048, 100);
    caches[0].commit_prefill(p0.data(), 0, static_cast<int>(p0.size()));
    assert(ret.mark_active(0));
    assert(ret.mark_idle_warm(0, 1000, caches[0].valid_len, true));

    // Slot 1: short, newer single-use warm prefix (64 tokens, no hit -> lower GD-Size priority despite newer timestamp)
    auto p1 = make_seq(64, 50000);
    caches[1].commit_prefill(p1.data(), 0, static_cast<int>(p1.size()));
    assert(ret.mark_active(1));
    assert(ret.mark_idle_warm(1, 2000, caches[1].valid_len, false));

    // Unrelated prompt must evict slot 1 (short, low priority) and preserve slot 0 (long, high priority)
    auto p_new = make_seq(128, 90000);
    auto m = gemma4::PrefixSlotMatcher::select_idle_slot(ret, caches, p_new, static_cast<int>(p_new.size()));
    assert(m.slot_id == 1);
    assert(m.reuse_len == 0);

    // pick_lru_warm_victim also selects lower GD-Size priority slot 1
    int v = ret.pick_lru_warm_victim(-1, [](int) { return true; });
    assert(v == 1);
}

int main() {
    test_multimodal_cache_isolation();
    test_empty_and_reset();
    test_exact_multiturn_continuation();
    test_prompt_equals_lcp_reevaluates_last_token();
    test_single_token_divergence();
    test_sliding_window_overwrite_safety();
    test_speculative_verify_and_env_toggle();
    test_idle_retention_gd_size_eviction();
    std::printf("[PASS] test_gemma4_prefix_cache: all 8 test suites passed\n");
    return 0;
}
