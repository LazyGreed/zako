// Standalone verification for the slot-zero page table on the FP4 Tensor Core
// GQA kernel (k_qsa_gqa8_f16tc_iq<3>, kernels_iq_w4_attn.cuh).
// Build & Run:
//   nvcc -O2 -std=c++17 -arch=sm_86 -I engines/zako/csrc/core \
//       tests/test_qsa_paged_parity.cu -o /tmp/test_qsa_paged_parity && /tmp/test_qsa_paged_parity
//
// The kernel maps a logical position through slot_page_table[pos >> 8] (page =
// 256 tokens) before indexing slot-zero KV. This test stores each logical page
// in a fixed permuted physical page and checks that:
//   1. Sparse top-k attention over >2048 KV tokens, across the 2048 boundary and
//      with a partial tail, is bit-identical to the contiguous layout.
//   2. Dense attention is likewise identical, so the mapping cannot be bypassed
//      by dropping top-k.
//   3. Wrong, drifted, and stale page tables produce different output, so the
//      parity checks above are actually sensitive to the mapping.
//   4. Appending a new page after the fixed permutation still maps correctly.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#define ZAKO_QSA_SLOT_VIEWS_ONLY
#include "../engines/zako/csrc/core/engine_iq_state.cuh"
#define ZAKO_QSA_PROFILE_STANDALONE
#include "../engines/zako/csrc/core/engine_iq_forward.cuh"
#include "kernels_iq_sm86.cuh"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace q4iq;

static int g_failures = 0;

static void expect(bool cond, const char* what) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

#define CUDA_OK(call)                                                                 \
    do {                                                                              \
        cudaError_t _e = (call);                                                      \
        if (_e != cudaSuccess) {                                                       \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,              \
                    cudaGetErrorString(_e));                                          \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

static constexpr int QH         = ATTN_Q_HEADS;   // 16
static constexpr int KVH        = ATTN_KV_HEADS;  // 2
static constexpr int HD         = ATTN_HEAD_DIM;  // 256
static constexpr int PAGE       = 256;            // slot_page_table page size
static constexpr int FIXED_PAGES = 10;            // 2560 fixed KV positions
static constexpr int TOTAL_PAGES = 11;            // one appended growth page
static constexpr int B          = 8;

// Fixed permutation of the slot-zero pages (index = logical, value = physical).
static const int kPerm[FIXED_PAGES] = {7, 2, 9, 0, 4, 8, 1, 6, 3, 5};

static uint8_t* g_k = nullptr;
static uint8_t* g_v = nullptr;
static half*    g_ks = nullptr;
static half*    g_vs = nullptr;
static __nv_bfloat16* g_q = nullptr;
static float*   g_o = nullptr;
static float*   g_m = nullptr;
static float*   g_l = nullptr;
static int*     g_topk = nullptr;
static int*     g_tab = nullptr;

struct Run {
    std::vector<float> o, m, l;
};

static Run run(const uint8_t* k, const uint8_t* v, const half* ks, const half* vs,
               const int* topk, int base, const int* table) {
    const int ns = qsa_fp4_splits(B);
    const size_t oc = (size_t)B * QH * ns * HD;
    const size_t ml = (size_t)B * QH * ns;
    CUDA_OK(cudaMemset(g_o, 0, oc * sizeof(float)));
    CUDA_OK(cudaMemset(g_m, 0, ml * sizeof(float)));
    CUDA_OK(cudaMemset(g_l, 0, ml * sizeof(float)));
    k_qsa_gqa8_f16tc_iq<3><<<dim3(B, 2, ns), 128>>>(
        g_q, k, v, ks, vs, topk, g_o, g_m, g_l, nullptr, base, ns, table,
        nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0);
    CUDA_OK(cudaDeviceSynchronize());
    Run r;
    r.o.resize(oc); r.m.resize(ml); r.l.resize(ml);
    CUDA_OK(cudaMemcpy(r.o.data(), g_o, oc * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(r.m.data(), g_m, ml * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(r.l.data(), g_l, ml * sizeof(float), cudaMemcpyDeviceToHost));
    return r;
}

static bool same(const Run& a, const Run& b) {
    return a.o == b.o && a.m == b.m && a.l == b.l;
}

template <typename T>
static std::vector<T> permute_pages(const std::vector<T>& src, size_t page_elems,
                                   const int* table) {
    std::vector<T> dst(src.size(), T{});
    for (int p = 0; p < TOTAL_PAGES; ++p)
        std::memcpy(&dst[(size_t)table[p] * page_elems], &src[(size_t)p * page_elems],
                    page_elems * sizeof(T));
    return dst;
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        fprintf(stderr, "SKIP: no CUDA device\n");
        return 0;
    }

    const size_t kv_page = (size_t)PAGE * KVH * 128;  // FP4 bytes per page
    const size_t sc_page = (size_t)PAGE * KVH * 8;    // halves per page
    const size_t kv_total = kv_page * TOTAL_PAGES;
    const size_t sc_total = sc_page * TOTAL_PAGES;

    std::mt19937 rng(0x9e3779b9u);
    std::vector<uint8_t> h_k(kv_total), h_v(kv_total);
    for (auto& x : h_k) x = (uint8_t)(rng() & 0xFF);
    for (auto& x : h_v) x = (uint8_t)(rng() & 0xFF);
    std::vector<half> h_ks(sc_total), h_vs(sc_total);
    for (size_t i = 0; i < sc_total; ++i) {
        h_ks[i] = __float2half(0.25f + 0.125f * (float)(i % 7));
        h_vs[i] = __float2half(0.5f + 0.25f * (float)(i % 5));
    }

    std::vector<int> tab_fixed(TOTAL_PAGES), tab_growth(TOTAL_PAGES),
                     tab_wrong(TOTAL_PAGES), tab_drift(TOTAL_PAGES),
                     tab_stale(TOTAL_PAGES);
    for (int i = 0; i < TOTAL_PAGES; ++i) {
        tab_fixed[i]  = (i < FIXED_PAGES) ? kPerm[i] : i;
        tab_growth[i] = tab_fixed[i];
        tab_wrong[i]  = i;
        tab_drift[i]  = (i < FIXED_PAGES) ? (kPerm[i] + 1) % FIXED_PAGES : i;
        tab_stale[i]  = tab_growth[i];
    }
    tab_stale[FIXED_PAGES] = kPerm[0];  // page appended but table still points elsewhere

    const std::vector<uint8_t> h_k_perm = permute_pages(h_k, kv_page, tab_fixed.data());
    const std::vector<uint8_t> h_v_perm = permute_pages(h_v, kv_page, tab_fixed.data());
    const std::vector<half> h_ks_perm = permute_pages(h_ks, sc_page, tab_fixed.data());
    const std::vector<half> h_vs_perm = permute_pages(h_vs, sc_page, tab_fixed.data());

    std::vector<__nv_bfloat16> h_q((size_t)B * QH * HD);
    for (auto& q : h_q) q = __float2bfloat16((float)((int)(rng() % 2001) - 1000) / 1000.0f);

    std::vector<int> h_topk((size_t)B * 512);
    for (int b = 0; b < B; ++b)
        for (int j = 0; j < 512; ++j) h_topk[(size_t)b * 512 + j] = j;  // every group once

    CUDA_OK(cudaMalloc(&g_k, kv_total));
    CUDA_OK(cudaMalloc(&g_v, kv_total));
    CUDA_OK(cudaMalloc(&g_ks, sc_total * sizeof(half)));
    CUDA_OK(cudaMalloc(&g_vs, sc_total * sizeof(half)));
    CUDA_OK(cudaMalloc(&g_q, h_q.size() * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&g_o, (size_t)B * QH * 4 * HD * sizeof(float)));
    CUDA_OK(cudaMalloc(&g_m, (size_t)B * QH * 4 * sizeof(float)));
    CUDA_OK(cudaMalloc(&g_l, (size_t)B * QH * 4 * sizeof(float)));
    CUDA_OK(cudaMalloc(&g_topk, h_topk.size() * sizeof(int)));
    CUDA_OK(cudaMalloc(&g_tab, TOTAL_PAGES * sizeof(int)));

    CUDA_OK(cudaMemcpy(g_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(g_topk, h_topk.data(), h_topk.size() * sizeof(int), cudaMemcpyHostToDevice));

    struct Cfg { const char* name; int base; bool growth; };
    const Cfg cfgs[] = {
        {"boundary base=2047", 2047, false},
        {"partial tail base=2101", 2101, false},
        {"appended page base=2593", 2593, true},
    };

    for (const Cfg& cfg : cfgs) {
        const bool growth = cfg.growth;
        const int fail_before = g_failures;
        // Growth must exercise a complete selected group on the appended page,
        // not just the partial tail. Group 641 covers positions 2564..2567.
        if (growth) {
            std::vector<int> h_topk_growth = h_topk;
            for (int b = 0; b < B; ++b) h_topk_growth[(size_t)b * 512 + 511] = 641;
            CUDA_OK(cudaMemcpy(g_topk, h_topk_growth.data(),
                               h_topk_growth.size() * sizeof(int), cudaMemcpyHostToDevice));
        }
        const int* tab_main = growth ? tab_growth.data() : tab_fixed.data();
        const int* tab_bad  = tab_wrong.data();
        const int* tab_shift = tab_drift.data();

        CUDA_OK(cudaMemcpy(g_k, h_k.data(), kv_total, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(g_v, h_v.data(), kv_total, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(g_ks, h_ks.data(), sc_total * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(g_vs, h_vs.data(), sc_total * sizeof(half), cudaMemcpyHostToDevice));
        Run ref_sparse = run(g_k, g_v, g_ks, g_vs, g_topk, cfg.base, nullptr);

        CUDA_OK(cudaMemcpy(g_k, h_k_perm.data(), kv_total, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(g_v, h_v_perm.data(), kv_total, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(g_ks, h_ks_perm.data(), sc_total * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(g_vs, h_vs_perm.data(), sc_total * sizeof(half), cudaMemcpyHostToDevice));

        char label[192];
        auto check = [&](bool cond, const char* what) {
            snprintf(label, sizeof(label), "%s: %s", cfg.name, what);
            expect(cond, label);
        };
        auto paged = [&](const int* tab, const int* topk) {
            CUDA_OK(cudaMemcpy(g_tab, tab, TOTAL_PAGES * sizeof(int), cudaMemcpyHostToDevice));
            return run(g_k, g_v, g_ks, g_vs, topk, cfg.base, g_tab);
        };

        Run got_sparse = paged(tab_main, g_topk);
        check(same(ref_sparse, got_sparse), "sparse permuted pages match contiguous");
        check(!same(ref_sparse, paged(tab_bad, g_topk)), "sparse wrong mapping differs");
        check(!same(ref_sparse, paged(tab_shift, g_topk)), "sparse drifted mapping differs");
        if (growth)
            check(!same(ref_sparse, paged(tab_stale.data(), g_topk)), "sparse stale page read differs");

        // Dense bypass: no top-k, but the page mapping must still be honored.
        CUDA_OK(cudaMemcpy(g_k, h_k.data(), kv_total, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(g_v, h_v.data(), kv_total, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(g_ks, h_ks.data(), sc_total * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(g_vs, h_vs.data(), sc_total * sizeof(half), cudaMemcpyHostToDevice));
        Run ref_dense = run(g_k, g_v, g_ks, g_vs, nullptr, cfg.base, nullptr);

        CUDA_OK(cudaMemcpy(g_k, h_k_perm.data(), kv_total, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(g_v, h_v_perm.data(), kv_total, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(g_ks, h_ks_perm.data(), sc_total * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(g_vs, h_vs_perm.data(), sc_total * sizeof(half), cudaMemcpyHostToDevice));
        check(same(ref_dense, paged(tab_main, nullptr)), "dense permuted pages match contiguous");
        check(!same(ref_dense, paged(tab_bad, nullptr)), "dense wrong mapping differs");

        // Explicit anti-bypass control: with top-k active the sparse result must
        // not coincide with the dense result, otherwise ignoring top-k passes.
        if (cfg.base == 2101 || growth)
            check(!same(got_sparse, ref_dense), "sparse result differs from dense (top-k honored)");

        printf("case %s: %s (base=%d, growth=%d)\n", cfg.name,
               (g_failures == fail_before) ? "PASS" : "FAIL", cfg.base, (int)growth);
    }

    if (g_failures == 0) printf("PASS: all paged parity checks\n");
    else fprintf(stderr, "%d failure(s)\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
