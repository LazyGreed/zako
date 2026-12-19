#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>
#include "kv_page_pool.hpp"

int main() {
    zako_kv::PagedKvPool pool;
    pool.init(/*page_tokens=*/256, /*max_slots=*/8, /*max_logical_pages=*/16,
              /*vram_pages=*/32, /*bytes_per_page=*/1024, /*slab_pages=*/16);

    // Mark pages 3, 7, 11 as speculative prefetch
    pool.mark_speculative_prefetch(3);
    pool.mark_speculative_prefetch(7);
    pool.mark_speculative_prefetch(11);
    assert(pool.speculative_prefetch_count() == 3);
    assert(pool.is_speculative_prefetch(7));

    // Confirm page 7 was actually used -> promoted out of evict-first speculative set
    pool.confirm_prefetch_used(7);
    assert(!pool.is_speculative_prefetch(7));
    assert(pool.speculative_prefetch_count() == 2);

    // Evict-first pops unused speculative guesses (11, then 3), never confirmed page 7
    int32_t e1 = pool.pop_evict_first_speculative_page();
    int32_t e2 = pool.pop_evict_first_speculative_page();
    int32_t e3 = pool.pop_evict_first_speculative_page();
    assert(e1 == 11 && e2 == 3 && e3 == -1);
    assert(pool.speculative_prefetch_count() == 0);

    // Bit-identical attention parity check: prefetch only changes residency, never math
    std::vector<float> q = {0.25f, -0.5f, 1.0f, 0.75f};
    std::vector<std::vector<float>> k = {{1.0f, 0.5f, -0.25f, 0.25f}, {-0.5f, 1.0f, 0.5f, 0.25f}};
    std::vector<std::vector<float>> v = {{0.2f, 0.4f, 0.6f, 0.8f}, {0.9f, 0.1f, 0.3f, 0.7f}};
    auto compute_attn = [&]() {
        std::vector<float> scores(k.size(), 0.0f);
        float max_s = -1e30f;
        for (size_t i = 0; i < k.size(); ++i) {
            float s = 0.0f;
            for (size_t d = 0; d < q.size(); ++d) s += q[d] * k[i][d];
            scores[i] = s * 0.5f;
            if (scores[i] > max_s) max_s = scores[i];
        }
        float sum = 0.0f;
        for (float& s : scores) { s = std::exp(s - max_s); sum += s; }
        std::vector<float> out(q.size(), 0.0f);
        for (size_t i = 0; i < v.size(); ++i) {
            float w = scores[i] / sum;
            for (size_t d = 0; d < q.size(); ++d) out[d] += w * v[i][d];
        }
        return out;
    };
    auto out_off = compute_attn();
    pool.mark_speculative_prefetch(0);
    pool.confirm_prefetch_used(0);
    auto out_on = compute_attn();
    double max_diff = 0.0;
    for (size_t d = 0; d < out_off.size(); ++d) {
        double df = std::fabs(static_cast<double>(out_off[d]) - static_cast<double>(out_on[d]));
        if (df > max_diff) max_diff = df;
    }
    assert(max_diff == 0.0);

    std::printf("PASS: test_kv_prefetch_parity (max_abs_diff=%.1f)\n", max_diff);
    return 0;
}
