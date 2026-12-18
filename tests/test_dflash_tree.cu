// Standalone CUDA unit & Monte Carlo verification suite for DFlash2 Iso-Budget Skinny Tree
// Build: nvcc -O3 -std=c++17 -arch=sm_121a tests/test_dflash_tree.cu -o /tmp/test_dflash_tree

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cassert>

#include "../engines/zako/csrc/core/kernels_iq_dflash_tree.cuh"

using namespace q4iq;

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err = (call);                                                        \
        if (err != cudaSuccess) {                                                        \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                \
                    cudaGetErrorString(err));                                            \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

static int popcount8(uint8_t x) {
    int c = 0;
    while (x) { c += (x & 1u); x >>= 1; }
    return c;
}

static void check_tree_invariants(const DFlashTreePlan& p, int64_t expected_anchor, int expected_n) {
    if (p.n_nodes != expected_n || p.n_nodes < 1 || p.n_nodes > DF_TREE_MAX_N) {
        fprintf(stderr, "FAIL: n_nodes=%d expected=%d\n", p.n_nodes, expected_n);
        std::exit(1);
    }
    if (p.token_id[0] != expected_anchor || p.parent_idx[0] != -1 ||
        p.depth[0] != 0 || p.ancestor_mask[0] != 0x01u) {
        fprintf(stderr, "FAIL: invalid root: tok=%lld parent=%d depth=%u mask=0x%02x\n",
                (long long)p.token_id[0], (int)p.parent_idx[0],
                (unsigned)p.depth[0], (unsigned)p.ancestor_mask[0]);
        std::exit(1);
    }
    for (int u = 1; u < p.n_nodes; ++u) {
        int par = p.parent_idx[u];
        if (par < 0 || par >= u) {
            fprintf(stderr, "FAIL: node %d has invalid/cyclic parent %d\n", u, par);
            std::exit(1);
        }
        if (p.depth[u] != p.depth[par] + 1 || p.depth[u] > DF_TREE_MAX_DEPTH) {
            fprintf(stderr, "FAIL: node %d depth=%u parent_depth=%u\n",
                    u, (unsigned)p.depth[u], (unsigned)p.depth[par]);
            std::exit(1);
        }
        uint8_t exp_mask = static_cast<uint8_t>(p.ancestor_mask[par] | (1u << u));
        if (p.ancestor_mask[u] != exp_mask) {
            fprintf(stderr, "FAIL: node %d mask=0x%02x expected=0x%02x\n",
                    u, (unsigned)p.ancestor_mask[u], (unsigned)exp_mask);
            std::exit(1);
        }
        if (popcount8(p.ancestor_mask[u]) != (int)p.depth[u] + 1) {
            fprintf(stderr, "FAIL: node %d mask popcount mismatch\n", u);
            std::exit(1);
        }
        // Check sibling uniqueness
        for (int v = 1; v < u; ++v) {
            if (p.parent_idx[v] == par && p.token_id[v] == p.token_id[u]) {
                fprintf(stderr, "FAIL: duplicate sibling token %lld under parent %d\n",
                        (long long)p.token_id[u], par);
                std::exit(1);
            }
        }
    }
}

// Compute exact CPU reference filtered target distribution (matches engine_iq_sampling.cuh)
static std::vector<double> compute_ref_probs(
    const float* logits, int k_in, const DFlashTreeVerifyParams& sp
) {
    int n = (sp.top_k > 0 && sp.top_k < k_in) ? sp.top_k : k_in;
    std::vector<double> probs(k_in, 0.0);
    double max_v = (double)logits[0];
    double inv_t = 1.0 / (double)sp.temp;
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        probs[i] = std::exp(((double)logits[i] - max_v) * inv_t);
        sum += probs[i];
    }
    for (int i = 0; i < n; ++i) probs[i] /= sum;
    if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
        double thresh = (double)sp.min_p * probs[0];
        int keep = 1;
        while (keep < n && probs[keep] >= thresh) ++keep;
        for (int i = keep; i < n; ++i) probs[i] = 0.0;
        n = keep;
        double ns = 0.0;
        for (int i = 0; i < n; ++i) ns += probs[i];
        for (int i = 0; i < n; ++i) probs[i] /= ns;
    }
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        double cum = 0.0;
        int cut = n;
        for (int i = 0; i < n; ++i) {
            cum += probs[i];
            if (cum >= (double)sp.top_p) { cut = i + 1; break; }
        }
        for (int i = cut; i < n; ++i) probs[i] = 0.0;
        n = cut;
        double ns = 0.0;
        for (int i = 0; i < n; ++i) ns += probs[i];
        for (int i = 0; i < n; ++i) probs[i] /= ns;
    }
    return probs;
}

// ============================================================================
// Test 1: Structural Invariants, Pair-Score Sensitivity & Adaptive Shape
// ============================================================================
static void test_tree_builder_invariants() {
    const int B = 16;
    const int VOCAB = 128;

    std::vector<int64_t> h_anc(B);
    std::vector<int64_t> h_cids(B * 7 * 16);
    std::vector<float>   h_ulog(B * 7 * 16);
    std::vector<__nv_bfloat16> h_hproj(B * 7 * 256);
    std::vector<__nv_bfloat16> h_pred(VOCAB * 256);
    std::vector<__nv_bfloat16> h_succ(VOCAB * 256);

    for (int v = 0; v < VOCAB * 256; ++v) {
        h_pred[v] = __float2bfloat16(0.0f);
        h_succ[v] = __float2bfloat16(0.0f);
    }
    for (int i = 0; i < B * 7 * 256; ++i) {
        h_hproj[i] = __float2bfloat16(0.0f);
    }

    // Slot 0: very confident (low entropy) -> should collapse to pure deep linear chain (max depth 7)
    // Slot 1: moderate T=0.6 entropy -> should branch at depth 1 (root has >= 2 children)
    // Slot 2: pair-score override! Unary favors cand 0 (tok 10), but pair score S_0(anc=5, tok=11) = +8.0
    // Slots 3..15: varied synthetic entropies
    for (int b = 0; b < B; ++b) {
        h_anc[b] = 5 + b;
        for (int s = 0; s < 7; ++s) {
            for (int c = 0; c < 16; ++c) {
                h_cids[(b * 7 + s) * 16 + c] = 10 + ((s * 16 + c) % 100);
                if (b == 0) {
                    h_ulog[(b * 7 + s) * 16 + c] = (c == 0) ? 10.0f : -5.0f;
                } else if (b == 1) {
                    // Two strong competing branches at every step (~55% / 35% at T=0.6)
                    float base = (c == 0) ? 2.0f : (c == 1) ? 1.72f : (c == 2) ? 0.5f : -4.0f;
                    h_ulog[(b * 7 + s) * 16 + c] = base;
                } else if (b == 2) {
                    h_ulog[(b * 7 + s) * 16 + c] = (c == 0) ? 3.0f : (c == 1) ? 1.0f : -3.0f;
                } else {
                    float spread = 0.25f + 0.15f * (b % 5);
                    h_ulog[(b * 7 + s) * 16 + c] = 3.0f - spread * (float)c;
                }
            }
        }
    }

    // Inject strong pair score for slot 2: anchor=7 (5+2), step s=0, cand 1 (tok=11) gets +8.0
    // 16 dims each contributing 0.5 * 1.0 * 1.0 = 0.5 -> sum = +8.0
    for (int d = 0; d < 16; ++d) {
        h_pred[7 * 256 + d] = __float2bfloat16(0.5f);
        h_hproj[(2 * 7 + 0) * 256 + d] = __float2bfloat16(1.0f);
        h_succ[11 * 256 + d] = __float2bfloat16(1.0f);
    }

    int64_t *d_anc = nullptr, *d_cids = nullptr, *d_flat = nullptr;
    float *d_ulog = nullptr;
    __nv_bfloat16 *d_hproj = nullptr, *d_pred = nullptr, *d_succ = nullptr;
    DFlashTreePlan *d_plans = nullptr;

    CUDA_CHECK(cudaMalloc(&d_anc,   B * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_cids,  B * 7 * 16 * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_ulog,  B * 7 * 16 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hproj, B * 7 * 256 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_pred,  VOCAB * 256 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_succ,  VOCAB * 256 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_plans, B * sizeof(DFlashTreePlan)));
    CUDA_CHECK(cudaMalloc(&d_flat,  B * 8 * sizeof(int64_t)));

    CUDA_CHECK(cudaMemcpy(d_anc,   h_anc.data(),   B * sizeof(int64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cids,  h_cids.data(),  B * 7 * 16 * sizeof(int64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ulog,  h_ulog.data(),  B * 7 * 16 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hproj, h_hproj.data(), B * 7 * 256 * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pred,  h_pred.data(),  VOCAB * 256 * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_succ,  h_succ.data(),  VOCAB * 256 * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    std::vector<DFlashTreePlan> h_plans(B);
    std::vector<int64_t> h_flat(B * 8);

    for (int N : {6, 7, 8}) {
        k_df_build_skinny_tree_batch_iq<<<B, 32>>>(
            d_anc, d_cids, d_ulog, d_hproj, d_pred, d_succ,
            d_plans, d_flat, B, N, 0.6f, 3, 2, 8);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(h_plans.data(), d_plans, B * sizeof(DFlashTreePlan), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_flat.data(),  d_flat,  B * 8 * sizeof(int64_t), cudaMemcpyDeviceToHost));

        for (int b = 0; b < B; ++b) {
            check_tree_invariants(h_plans[b], h_anc[b], N);
            for (int i = 0; i < N; ++i) {
                assert(h_flat[b * 8 + i] == h_plans[b].token_id[i]);
            }
        }

        // Check slot 0 collapsed to pure chain of depth N-1
        uint8_t max_d0 = 0;
        for (int i = 0; i < N; ++i) max_d0 = std::max(max_d0, h_plans[0].depth[i]);
        assert(max_d0 == N - 1);

        // Check slot 1 branched at depth 1 (root has >= 2 children)
        int root_children_1 = 0;
        for (int i = 1; i < N; ++i) if (h_plans[1].parent_idx[i] == 0) ++root_children_1;
        assert(root_children_1 >= 2);

        // Check slot 2 pair-score override: node 1 must be tok=11 (not tok=10!)
        assert(h_plans[2].parent_idx[1] == 0 && h_plans[2].token_id[1] == 11);
    }

    printf("[PASS] Test 1: Tree invariants (N=6,7,8), pair-score S_t(a,b) override, and adaptive shape\n");

    cudaFree(d_anc); cudaFree(d_cids); cudaFree(d_ulog);
    cudaFree(d_hproj); cudaFree(d_pred); cudaFree(d_succ);
    cudaFree(d_plans); cudaFree(d_flat);
}

// ============================================================================
// Test 2: Exact Greedy (T=0) Verification Across Branches + Unsorted Top-K
// ============================================================================
static void test_greedy_tree_verify() {
    // Fixed N=8 skinny tree:
    //   0 (anc=100)
    //   ├── 1 (tok=10) -> 3 (tok=30) -> 5 (tok=50) -> 7 (tok=70)
    //   └── 2 (tok=20) -> 4 (tok=40) -> 6 (tok=60)
    DFlashTreePlan plan{};
    plan.n_nodes = 8;
    const int64_t toks[8]    = {100, 10, 20, 30, 40, 50, 60, 70};
    const int8_t  parents[8] = {-1,   0,  0,  1,  2,  3,  4,  5};
    const uint8_t depths[8]  = {0,    1,  1,  2,  2,  3,  3,  4};
    for (int i = 0; i < 8; ++i) {
        plan.token_id[i] = toks[i];
        plan.parent_idx[i] = parents[i];
        plan.depth[i] = depths[i];
        plan.ancestor_mask[i] = (i == 0) ? 1u : (uint8_t)(plan.ancestor_mask[parents[i]] | (1u << i));
    }

    const int B = 4;
    const int K = 16;
    std::vector<DFlashTreePlan> h_plans(B, plan);
    std::vector<float>   h_tv(B * 8 * K, -10.0f);
    std::vector<int32_t> h_ti(B * 8 * K, 999);

    auto set_argmax = [&](int slot, int node, int32_t tok, bool shuffle_unsorted = false) {
        int base = (slot * 8 + node) * K;
        for (int k = 0; k < K; ++k) {
            h_ti[base + k] = 500 + k;
            h_tv[base + k] = -1.0f - 0.1f * k;
        }
        int pos = shuffle_unsorted ? 7 : 0;
        h_ti[base + pos] = tok;
        h_tv[base + pos] = 5.0f;
    };

    // Slot 0: follow branch 1 all the way to leaf 7 -> 0->1->3->5->7, bonus=777 (n_acc=5)
    set_argmax(0, 0, 10);
    set_argmax(0, 1, 30);
    set_argmax(0, 3, 50);
    set_argmax(0, 5, 70);
    set_argmax(0, 7, 777);

    // Slot 1: follow branch 2 (unsorted top-K!) -> 0->2->4->6, bonus=666 (n_acc=4)
    set_argmax(1, 0, 20, true);
    set_argmax(1, 2, 40, true);
    set_argmax(1, 4, 60, true);
    set_argmax(1, 6, 666, true);

    // Slot 2: diverge immediately at root -> bonus=888 (n_acc=1)
    set_argmax(2, 0, 888);

    // Slot 3: follow 0->2, diverge at node 2 -> bonus=222 (n_acc=2)
    set_argmax(3, 0, 20);
    set_argmax(3, 2, 222);

    DFlashTreePlan *d_plans = nullptr;
    float *d_tv = nullptr;
    int32_t *d_ti = nullptr, *d_acc_nodes = nullptr, *d_n_acc = nullptr;
    int64_t *d_acc_toks = nullptr;

    CUDA_CHECK(cudaMalloc(&d_plans,     B * sizeof(DFlashTreePlan)));
    CUDA_CHECK(cudaMalloc(&d_tv,        B * 8 * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ti,        B * 8 * K * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_acc_nodes, B * 8 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_acc_toks,  B * 8 * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_n_acc,     B * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_plans, h_plans.data(), B * sizeof(DFlashTreePlan), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tv,    h_tv.data(),    B * 8 * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ti,    h_ti.data(),    B * 8 * K * sizeof(int32_t), cudaMemcpyHostToDevice));

    DFlashTreeVerifyParams sp_greedy{};
    sp_greedy.temp = 0.0f;

    k_df_tree_verify_lossless_batch_iq<<<B, 32>>>(
        d_plans, d_tv, d_ti, nullptr, sp_greedy, nullptr,
        d_acc_nodes, d_acc_toks, d_n_acc, B, 8, K, 8);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> h_nodes(B * 8), h_nacc(B);
    std::vector<int64_t> h_toks(B * 8);
    CUDA_CHECK(cudaMemcpy(h_nodes.data(), d_acc_nodes, B * 8 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_toks.data(),  d_acc_toks,  B * 8 * sizeof(int64_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_nacc.data(),  d_n_acc,     B * sizeof(int32_t), cudaMemcpyDeviceToHost));

    // Slot 0
    assert(h_nacc[0] == 5);
    const int exp_n0[5] = {0, 1, 3, 5, 7};
    const int64_t exp_t0[5] = {10, 30, 50, 70, 777};
    for (int i = 0; i < 5; ++i) { assert(h_nodes[i] == exp_n0[i] && h_toks[i] == exp_t0[i]); }

    // Slot 1 (branch 2, unsorted top-K)
    assert(h_nacc[1] == 4);
    const int exp_n1[4] = {0, 2, 4, 6};
    const int64_t exp_t1[4] = {20, 40, 60, 666};
    for (int i = 0; i < 4; ++i) { assert(h_nodes[8 + i] == exp_n1[i] && h_toks[8 + i] == exp_t1[i]); }

    // Slot 2
    assert(h_nacc[2] == 1 && h_nodes[16] == 0 && h_toks[16] == 888);

    // Slot 3
    assert(h_nacc[3] == 2 && h_nodes[24] == 0 && h_nodes[25] == 2 && h_toks[24] == 20 && h_toks[25] == 222);

    printf("[PASS] Test 2: Exact greedy (T=0) tree verification across branches & unsorted top-K\n");

    cudaFree(d_plans); cudaFree(d_tv); cudaFree(d_ti);
    cudaFree(d_acc_nodes); cudaFree(d_acc_toks); cudaFree(d_n_acc);
}

// ============================================================================
// Test 3: Monte Carlo Exact Lossless Distribution Verification at T = 0.6
// ============================================================================
static void test_lossless_distribution_t06() {
    const int M = 200000;
    const int K = 16;

    // Tree: root 0 -> children 1 (tok=0), 2 (tok=2); node 1 -> child 3 (tok=1); node 2 -> child 4 (tok=3)
    DFlashTreePlan plan{};
    plan.n_nodes = 5;
    const int64_t toks[5]    = {99, 0, 2, 1, 3};
    const int8_t  parents[5] = {-1, 0, 0, 1, 2};
    const uint8_t depths[5]  = {0,  1, 1, 2, 2};
    for (int i = 0; i < 5; ++i) {
        plan.token_id[i] = toks[i];
        plan.parent_idx[i] = parents[i];
        plan.depth[i] = depths[i];
        plan.ancestor_mask[i] = (i == 0) ? 1u : (uint8_t)(plan.ancestor_mask[parents[i]] | (1u << i));
    }

    // Target logits at node 0 (root) and node 1 (child 1) over token IDs 0..15
    const float logits_root[K] = {
        2.10f, 1.90f, 1.65f, 1.30f, 0.90f, 0.40f, -0.10f, -0.60f,
        -1.20f, -2.0f, -3.0f, -4.0f, -5.0f, -6.0f, -7.0f, -8.0f
    };
    const float logits_node1[K] = {
        2.40f, 2.00f, 1.40f, 0.80f, 0.20f, -0.50f, -1.50f, -2.50f,
        -3.5f, -4.5f, -5.5f, -6.5f, -7.5f, -8.5f, -9.5f, -10.5f
    };

    DFlashTreeVerifyParams sp{};
    sp.temp  = 0.6f;
    sp.top_k = 16;
    sp.top_p = 0.95f;
    sp.min_p = 0.05f;

    std::vector<double> ref_root  = compute_ref_probs(logits_root, K, sp);
    std::vector<double> ref_node1 = compute_ref_probs(logits_node1, K, sp);

    // Tile across M slots (using 16 warps/block = 512 threads/block)
    std::vector<DFlashTreePlan> h_plans(M, plan);
    std::vector<float>   h_tv((size_t)M * 8 * K, -10.0f);
    std::vector<int32_t> h_ti((size_t)M * 8 * K, 0);
    std::vector<uint64_t> h_rng(M);

    for (int m = 0; m < M; ++m) {
        h_rng[m] = 0x123456789ABCDEF0ULL + (uint64_t)m * 0x9E3779B97F4A7C15ULL;
        for (int node = 0; node < 5; ++node) {
            size_t base = ((size_t)m * 8 + node) * K;
            const float* src = (node == 0) ? logits_root : logits_node1;
            for (int k = 0; k < K; ++k) {
                h_tv[base + k] = src[k];
                h_ti[base + k] = k;
            }
        }
    }

    DFlashTreePlan *d_plans = nullptr;
    float *d_tv = nullptr;
    int32_t *d_ti = nullptr, *d_acc_nodes = nullptr, *d_n_acc = nullptr;
    int64_t *d_acc_toks = nullptr;
    uint64_t *d_rng = nullptr;

    CUDA_CHECK(cudaMalloc(&d_plans,     (size_t)M * sizeof(DFlashTreePlan)));
    CUDA_CHECK(cudaMalloc(&d_tv,        (size_t)M * 8 * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ti,        (size_t)M * 8 * K * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rng,       (size_t)M * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_acc_nodes, (size_t)M * 8 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_acc_toks,  (size_t)M * 8 * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_n_acc,     (size_t)M * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_plans, h_plans.data(), (size_t)M * sizeof(DFlashTreePlan), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tv,    h_tv.data(),    (size_t)M * 8 * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ti,    h_ti.data(),    (size_t)M * 8 * K * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rng,   h_rng.data(),   (size_t)M * sizeof(uint64_t), cudaMemcpyHostToDevice));

    const int W = 8; // 8 warps = 256 threads per block
    k_df_tree_verify_lossless_batch_iq<<<(M + W - 1) / W, W * 32>>>(
        d_plans, d_tv, d_ti, nullptr, sp, d_rng,
        d_acc_nodes, d_acc_toks, d_n_acc, M, 8, K, 8);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> h_nodes((size_t)M * 8), h_nacc(M);
    std::vector<int64_t> h_toks((size_t)M * 8);
    CUDA_CHECK(cudaMemcpy(h_nodes.data(), d_acc_nodes, (size_t)M * 8 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_toks.data(),  d_acc_toks,  (size_t)M * 8 * sizeof(int64_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_nacc.data(),  d_n_acc,     (size_t)M * sizeof(int32_t), cudaMemcpyDeviceToHost));

    std::vector<int64_t> cnt_root(K, 0), cnt_node1(K, 0);
    int64_t tot_node1 = 0;
    for (int m = 0; m < M; ++m) {
        int64_t t0 = h_toks[(size_t)m * 8 + 0];
        assert(t0 >= 0 && t0 < K);
        cnt_root[t0]++;
        // Verify consistency: if t0 == 0 (child 1), accepted_nodes[1] MUST be 1 and n_acc >= 2
        if (t0 == 0) {
            assert(h_nacc[m] >= 2 && h_nodes[(size_t)m * 8 + 1] == 1);
            int64_t t1 = h_toks[(size_t)m * 8 + 1];
            assert(t1 >= 0 && t1 < K);
            cnt_node1[t1]++;
            tot_node1++;
        } else if (t0 == 2) {
            assert(h_nacc[m] >= 2 && h_nodes[(size_t)m * 8 + 1] == 2);
        } else {
            assert(h_nacc[m] == 1);
        }
    }

    double tv_root = 0.0, max_err_root = 0.0;
    for (int k = 0; k < K; ++k) {
        double emp = (double)cnt_root[k] / (double)M;
        double err = std::fabs(emp - ref_root[k]);
        tv_root += 0.5 * err;
        max_err_root = std::max(max_err_root, err);
        if (ref_root[k] == 0.0) assert(cnt_root[k] == 0);
    }

    double tv_node1 = 0.0, max_err_node1 = 0.0;
    for (int k = 0; k < K; ++k) {
        double emp = (double)cnt_node1[k] / (double)tot_node1;
        double err = std::fabs(emp - ref_node1[k]);
        tv_node1 += 0.5 * err;
        max_err_node1 = std::max(max_err_node1, err);
        if (ref_node1[k] == 0.0) assert(cnt_node1[k] == 0);
    }

    printf("[PASS] Test 3: Lossless T=0.6 (top_p=0.95, min_p=0.05, N=%d trials)\n"
           "       Step-0 marginal:    TV=%.5f, max_abs_err=%.5f\n"
           "       Step-1 conditional: TV=%.5f, max_abs_err=%.5f (n=%lld)\n",
           M, tv_root, max_err_root, tv_node1, max_err_node1, (long long)tot_node1);

    assert(tv_root < 0.005 && max_err_root < 0.004);
    assert(tv_node1 < 0.008 && max_err_node1 < 0.006);

    cudaFree(d_plans); cudaFree(d_tv); cudaFree(d_ti); cudaFree(d_rng);
    cudaFree(d_acc_nodes); cudaFree(d_acc_toks); cudaFree(d_n_acc);
}

// ============================================================================
// Test 4: Iso-Budget Expected Accepted Tokens (Skinny Tree N=8 vs Chain N=8 at T=0.6)
// ============================================================================
static void test_iso_budget_tree_vs_chain_t06() {
    const int B = 65536;
    const int N = 8;
    const int K = 16;

    // Realistic T=0.6 entropy profile per step:
    //   logits = [2.00, 1.72, 1.10, 0.50, -0.20, -1.0, ...]
    // At T=0.6: p(top1) ~ 0.48, p(top2) ~ 0.30, p(top3) ~ 0.11, tail ~ 0.11.
    // Under exact iso-budget N=8:
    //   Linear chain only covers top-1 at each depth -> E[n_acc] = sum_{d=0}^7 0.48^d ~ 1.92
    //   Skinny tree covers top-2/3 at depth 1 + continuations -> significantly higher E[n_acc]!
    const float step_logits[16] = {
        2.00f, 1.72f, 1.10f, 0.50f, -0.20f, -0.90f, -1.60f, -2.30f,
        -3.0f, -3.7f, -4.4f, -5.1f, -5.8f, -6.5f, -7.2f, -8.0f
    };

    // Build 1 canonical skinny tree (N=8) and 1 canonical linear chain (N=8) on GPU
    int64_t h_anc = 42;
    std::vector<int64_t> h_cids(7 * 16);
    std::vector<float>   h_ulog(7 * 16);
    for (int s = 0; s < 7; ++s) {
        for (int c = 0; c < 16; ++c) {
            h_cids[s * 16 + c] = c;
            h_ulog[s * 16 + c] = step_logits[c];
        }
    }

    int64_t *d_anc1 = nullptr, *d_cids1 = nullptr;
    float *d_ulog1 = nullptr;
    DFlashTreePlan *d_plan1 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_anc1,  sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_cids1, 7 * 16 * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_ulog1, 7 * 16 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_plan1, sizeof(DFlashTreePlan)));
    CUDA_CHECK(cudaMemcpy(d_anc1,  &h_anc, sizeof(int64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cids1, h_cids.data(), 7 * 16 * sizeof(int64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ulog1, h_ulog.data(), 7 * 16 * sizeof(float), cudaMemcpyHostToDevice));

    DFlashTreePlan h_tree_plan{}, h_chain_plan{};
    // Skinny tree (N=8, max_branch_root=3, max_branch_inner=2)
    k_df_build_skinny_tree_batch_iq<<<1, 32>>>(
        d_anc1, d_cids1, d_ulog1, nullptr, nullptr, nullptr,
        d_plan1, nullptr, 1, N, 0.6f, 3, 2, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&h_tree_plan, d_plan1, sizeof(DFlashTreePlan), cudaMemcpyDeviceToHost));
    check_tree_invariants(h_tree_plan, h_anc, N);

    // Linear chain (iso-budget N=8, max_branch_root=1, max_branch_inner=1)
    k_df_build_skinny_tree_batch_iq<<<1, 32>>>(
        d_anc1, d_cids1, d_ulog1, nullptr, nullptr, nullptr,
        d_plan1, nullptr, 1, N, 0.6f, 1, 1, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&h_chain_plan, d_plan1, sizeof(DFlashTreePlan), cudaMemcpyDeviceToHost));
    check_tree_invariants(h_chain_plan, h_anc, N);

    // Prepare identical target logits across all B trials and all 8 nodes
    std::vector<float>    h_tv((size_t)B * N * K);
    std::vector<int32_t>  h_ti((size_t)B * N * K);
    std::vector<uint64_t> h_rng(B);
    for (int b = 0; b < B; ++b) {
        h_rng[b] = 0xCAFEBABE12345678ULL + (uint64_t)b * 0x9E3779B97F4A7C15ULL;
        for (int node = 0; node < N; ++node) {
            size_t base = ((size_t)b * N + node) * K;
            for (int k = 0; k < K; ++k) {
                h_tv[base + k] = step_logits[k];
                h_ti[base + k] = k;
            }
        }
    }

    DFlashTreePlan *d_plans = nullptr;
    float *d_tv = nullptr;
    int32_t *d_ti = nullptr, *d_acc_nodes = nullptr, *d_n_acc = nullptr;
    int64_t *d_acc_toks = nullptr;
    uint64_t *d_rng = nullptr;

    CUDA_CHECK(cudaMalloc(&d_plans,     (size_t)B * sizeof(DFlashTreePlan)));
    CUDA_CHECK(cudaMalloc(&d_tv,        (size_t)B * N * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ti,        (size_t)B * N * K * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rng,       (size_t)B * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_acc_nodes, (size_t)B * N * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_acc_toks,  (size_t)B * N * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_n_acc,     (size_t)B * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_tv, h_tv.data(), (size_t)B * N * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ti, h_ti.data(), (size_t)B * N * K * sizeof(int32_t), cudaMemcpyHostToDevice));

    DFlashTreeVerifyParams sp{};
    sp.temp  = 0.6f;
    sp.top_k = 16;
    sp.top_p = 0.95f;
    sp.min_p = 0.0f;

    auto eval_plan = [&](const DFlashTreePlan& p) -> double {
        std::vector<DFlashTreePlan> vp(B, p);
        CUDA_CHECK(cudaMemcpy(d_plans, vp.data(), (size_t)B * sizeof(DFlashTreePlan), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rng, h_rng.data(), (size_t)B * sizeof(uint64_t), cudaMemcpyHostToDevice));
        const int W = 8;
        k_df_tree_verify_lossless_batch_iq<<<(B + W - 1) / W, W * 32>>>(
            d_plans, d_tv, d_ti, nullptr, sp, d_rng,
            d_acc_nodes, d_acc_toks, d_n_acc, B, N, K, N);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<int32_t> h_nacc(B);
        CUDA_CHECK(cudaMemcpy(h_nacc.data(), d_n_acc, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost));
        double sum = 0.0;
        for (int b = 0; b < B; ++b) sum += (double)h_nacc[b];
        return sum / (double)B;
    };

    double e_chain = eval_plan(h_chain_plan);
    double e_tree  = eval_plan(h_tree_plan);
    double gain_pct = (e_tree / e_chain - 1.0) * 100.0;

    printf("[PASS] Test 4: Iso-Budget N=%d at T=0.6 (%d trials)\n"
           "       Skinny Tree topology (parent_idx): [", N, B);
    for (int i = 0; i < N; ++i) printf("%d%s", (int)h_tree_plan.parent_idx[i], (i + 1 < N) ? "," : "]\n");
    printf("       Linear Chain N=8 E[n_acc] = %.4f\n"
           "       Skinny Tree  N=8 E[n_acc] = %.4f  (+%.2f%% accepted tokens @ identical B*N budget!)\n",
           e_chain, e_tree, gain_pct);

    assert(e_tree > e_chain * 1.10);

    cudaFree(d_anc1); cudaFree(d_cids1); cudaFree(d_ulog1); cudaFree(d_plan1);
    cudaFree(d_plans); cudaFree(d_tv); cudaFree(d_ti); cudaFree(d_rng);
    cudaFree(d_acc_nodes); cudaFree(d_acc_toks); cudaFree(d_n_acc);
}

// ============================================================================
// Test 5: Flat Graph-Captured Outputs + Base Pos + Early-Exhaustion Padding
// ============================================================================
static void test_flat_outputs_and_padding() {
    const int B = 4;
    const int N = 6;

    std::vector<int64_t> h_anc = {10, 20, 30, 40};
    std::vector<int32_t> h_base_pos = {100, 250, 0, 1024};
    std::vector<int64_t> h_cids(B * 7 * 16);
    std::vector<float>   h_ulog(B * 7 * 16);

    for (int b = 0; b < B; ++b) {
        for (int s = 0; s < 7; ++s) {
            for (int c = 0; c < 16; ++c) {
                h_cids[(b * 7 + s) * 16 + c] = 50 + s * 16 + c;
                if (b == 3) {
                    // Degenerate NaN logits -> forces frontier exhaustion & safe padding to N
                    h_ulog[(b * 7 + s) * 16 + c] = NAN;
                } else {
                    // Moderate entropy -> true branching under max_branch_root=3, max_branch_inner=2
                    h_ulog[(b * 7 + s) * 16 + c] = (c == 0) ? 2.0f : (c == 1) ? 1.8f : (c == 2) ? 1.4f : -3.0f;
                }
            }
        }
    }

    int64_t *d_anc = nullptr, *d_cids = nullptr;
    float *d_ulog = nullptr;
    DFlashTreePlan *d_plans = nullptr;
    int32_t *d_flat_toks = nullptr, *d_flat_rope = nullptr, *d_flat_kv = nullptr, *d_base_pos = nullptr;
    int8_t  *d_flat_par = nullptr;
    uint8_t *d_flat_dep = nullptr, *d_flat_anc = nullptr;

    CUDA_CHECK(cudaMalloc(&d_anc,       B * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_cids,      B * 7 * 16 * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_ulog,      B * 7 * 16 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_plans,     B * sizeof(DFlashTreePlan)));
    CUDA_CHECK(cudaMalloc(&d_flat_toks, B * N * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_flat_par,  B * N * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_flat_dep,  B * N * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_flat_anc,  B * N * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_flat_rope, B * N * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_flat_kv,   B * N * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_base_pos,  B * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_anc,      h_anc.data(),      B * sizeof(int64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cids,     h_cids.data(),     B * 7 * 16 * sizeof(int64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ulog,     h_ulog.data(),     B * 7 * 16 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_base_pos, h_base_pos.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));

    k_df_build_skinny_tree_batch_iq<<<B, 32>>>(
        d_anc, d_cids, d_ulog, nullptr, nullptr, nullptr,
        d_plans, nullptr, B, N, 0.6f, 3, 2, N,
        d_flat_toks, d_flat_par, d_flat_dep, d_flat_anc,
        d_flat_rope, d_flat_kv, d_base_pos);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<DFlashTreePlan> h_plans(B);
    std::vector<int32_t> h_ftoks(B * N), h_frope(B * N), h_fkv(B * N);
    std::vector<int8_t>  h_fpar(B * N);
    std::vector<uint8_t> h_fdep(B * N), h_fanc(B * N);

    CUDA_CHECK(cudaMemcpy(h_plans.data(), d_plans,     B * sizeof(DFlashTreePlan), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ftoks.data(), d_flat_toks, B * N * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_fpar.data(),  d_flat_par,  B * N * sizeof(int8_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_fdep.data(),  d_flat_dep,  B * N * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_fanc.data(),  d_flat_anc,  B * N * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_frope.data(), d_flat_rope, B * N * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_fkv.data(),   d_flat_kv,   B * N * sizeof(int32_t), cudaMemcpyDeviceToHost));

    for (int b = 0; b < B; ++b) {
        check_tree_invariants(h_plans[b], h_anc[b], N);
        for (int k = 0; k < N; ++k) {
            int idx = b * N + k;
            assert(h_ftoks[idx] == (int32_t)h_plans[b].token_id[k]);
            assert(h_fpar[idx]  == h_plans[b].parent_idx[k]);
            assert(h_fdep[idx]  == h_plans[b].depth[k]);
            assert(h_fanc[idx]  == h_plans[b].ancestor_mask[k]);
            assert(h_frope[idx] == h_base_pos[b] + (int32_t)h_plans[b].depth[k]);
            assert(h_fkv[idx]   == h_base_pos[b] + k);
        }
    }
    // Verify slot 3 padded cleanly as depth-1 children of root
    for (int k = 1; k < N; ++k) {
        assert(h_plans[3].parent_idx[k] == 0 && h_plans[3].depth[k] == 1);
    }

    printf("[PASS] Test 5: Flat graph-captured outputs (toks/parent/depth/anc_mask/rope_pos/kv_pos) & padding\n");

    cudaFree(d_anc); cudaFree(d_cids); cudaFree(d_ulog); cudaFree(d_plans);
    cudaFree(d_flat_toks); cudaFree(d_flat_par); cudaFree(d_flat_dep); cudaFree(d_flat_anc);
    cudaFree(d_flat_rope); cudaFree(d_flat_kv); cudaFree(d_base_pos);
}

// ============================================================================
// Test 6: T=0 Direct Argmax Fast-Path (Null Top-K Buffers + out_next_anchor)
// ============================================================================
static void test_greedy_argmax_fast_path() {
    DFlashTreePlan plan{};
    plan.n_nodes = 8;
    const int64_t toks[8]    = {100, 10, 20, 30, 40, 50, 60, 70};
    const int8_t  parents[8] = {-1,   0,  0,  1,  2,  3,  4,  5};
    const uint8_t depths[8]  = {0,    1,  1,  2,  2,  3,  3,  4};
    for (int i = 0; i < 8; ++i) {
        plan.token_id[i] = toks[i];
        plan.parent_idx[i] = parents[i];
        plan.depth[i] = depths[i];
        plan.ancestor_mask[i] = (i == 0) ? 1u : (uint8_t)(plan.ancestor_mask[parents[i]] | (1u << i));
    }

    const int B = 7;                    // not a multiple of warps_per_block -> partial final block
    const int max_n = 8;
    const int out_stride = max_n + 3;    // padded output stride
    const int warps_per_block = 4;
    const int blocks = (B + warps_per_block - 1) / warps_per_block;
    const int rows = B + 1;              // extra row catches writes from the out-of-range warp
    const int32_t SENT32 = 0x7F7F7F7F;
    const int64_t SENT64 = 0x7F7F7F7F7F7F7F7FLL;

    // Intended greedy paths: full accept, partial rejection and immediate root rejection.
    struct SlotCase {
        int n;
        int32_t nodes[8];
        int64_t toks[8];
    };
    const SlotCase cases[B] = {
        {5, {0, 1, 3, 5, 7}, {10, 30, 50, 70, 777}},
        {4, {0, 2, 4, 6},    {20, 40, 60, 666}},
        {1, {0},             {888}},
        {2, {0, 2},          {20, 222}},
        {2, {0, 1},          {10, 111}},
        {3, {0, 1, 3},       {10, 30, 333}},
        {4, {0, 2, 4, 6},    {20, 40, 60, 999}}
    };

    std::vector<DFlashTreePlan> h_plans(B, plan);
    std::vector<int32_t> h_argmax(B * max_n, 999);
    for (int s = 0; s < B; ++s) {
        for (int k = 0; k < cases[s].n; ++k) {
            h_argmax[s * max_n + cases[s].nodes[k]] = (int32_t)cases[s].toks[k];
        }
    }

    DFlashTreePlan *d_plans = nullptr;
    int32_t *d_argmax = nullptr, *d_acc_nodes = nullptr, *d_n_acc = nullptr, *d_next_anchor = nullptr;
    int64_t *d_acc_toks = nullptr;

    CUDA_CHECK(cudaMalloc(&d_plans,       B * sizeof(DFlashTreePlan)));
    CUDA_CHECK(cudaMalloc(&d_argmax,      B * max_n * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_acc_nodes,   rows * out_stride * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_acc_toks,    rows * out_stride * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_n_acc,       rows * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_next_anchor, rows * sizeof(int32_t)));

    CUDA_CHECK(cudaMemset(d_acc_nodes,   0x7F, rows * out_stride * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_acc_toks,    0x7F, rows * out_stride * sizeof(int64_t)));
    CUDA_CHECK(cudaMemset(d_n_acc,       0x7F, rows * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_next_anchor, 0x7F, rows * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_plans,  h_plans.data(),  B * sizeof(DFlashTreePlan), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_argmax, h_argmax.data(), B * max_n * sizeof(int32_t), cudaMemcpyHostToDevice));

    DFlashTreeVerifyParams sp_greedy{};
    sp_greedy.temp = 0.0f;

    // Pass nullptr for target_topk_v and target_topk_i to prove zero top-32 LM-head dependency at T=0!
    k_df_tree_verify_lossless_batch_iq<<<blocks, warps_per_block * 32>>>(
        d_plans, nullptr, nullptr, nullptr, sp_greedy, nullptr,
        d_acc_nodes, d_acc_toks, d_n_acc, B, max_n, 32, out_stride,
        d_argmax, d_next_anchor);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> h_nodes(rows * out_stride), h_nacc(rows), h_next_anc(rows);
    std::vector<int64_t> h_toks(rows * out_stride);
    CUDA_CHECK(cudaMemcpy(h_nodes.data(),    d_acc_nodes,   rows * out_stride * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_toks.data(),     d_acc_toks,    rows * out_stride * sizeof(int64_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_nacc.data(),     d_n_acc,       rows * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_next_anc.data(), d_next_anchor, rows * sizeof(int32_t), cudaMemcpyDeviceToHost));

    for (int s = 0; s < B; ++s) {
        const SlotCase& c = cases[s];
        assert(h_nacc[s] == c.n);
        assert(h_next_anc[s] == (int32_t)c.toks[c.n - 1]);
        assert(h_next_anc[s] == (int32_t)h_toks[s * out_stride + c.n - 1]);
        assert(h_nodes[s * out_stride + 0] == 0);
        for (int k = 0; k < c.n; ++k) {
            assert(h_nodes[s * out_stride + k] == c.nodes[k]);
            assert(h_toks[s * out_stride + k] == c.toks[k]);
            if (k > 0) assert(h_nodes[s * out_stride + k] > h_nodes[s * out_stride + k - 1]);
        }
        for (int k = c.n; k < out_stride; ++k) {
            assert(h_nodes[s * out_stride + k] == SENT32);
            assert(h_toks[s * out_stride + k] == SENT64);
        }
    }
    // The warp whose slot is past B_slots in the partial final block must not write.
    for (int k = 0; k < out_stride; ++k) {
        assert(h_nodes[B * out_stride + k] == SENT32);
        assert(h_toks[B * out_stride + k] == SENT64);
    }
    assert(h_nacc[B] == SENT32);
    assert(h_next_anc[B] == SENT32);

    // Re-run each slot in isolation and require bit-identical batched results.
    int32_t *d_iso_nodes = nullptr, *d_iso_nacc = nullptr, *d_iso_anchor = nullptr;
    int64_t *d_iso_toks = nullptr;
    CUDA_CHECK(cudaMalloc(&d_iso_nodes,  out_stride * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_iso_toks,   out_stride * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_iso_nacc,   sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_iso_anchor, sizeof(int32_t)));

    std::vector<int32_t> i_nodes(out_stride), i_nacc(1), i_anchor(1);
    std::vector<int64_t> i_toks(out_stride);
    for (int s = 0; s < B; ++s) {
        CUDA_CHECK(cudaMemset(d_iso_nodes,  0x7F, out_stride * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_iso_toks,   0x7F, out_stride * sizeof(int64_t)));
        CUDA_CHECK(cudaMemset(d_iso_nacc,   0x7F, sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_iso_anchor, 0x7F, sizeof(int32_t)));
        k_df_tree_verify_lossless_batch_iq<<<1, 32>>>(
            d_plans + s, nullptr, nullptr, nullptr, sp_greedy, nullptr,
            d_iso_nodes, d_iso_toks, d_iso_nacc, 1, max_n, 32, out_stride,
            d_argmax + s * max_n, d_iso_anchor);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(i_nodes.data(),  d_iso_nodes,  out_stride * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(i_toks.data(),   d_iso_toks,   out_stride * sizeof(int64_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(i_nacc.data(),   d_iso_nacc,   sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(i_anchor.data(), d_iso_anchor, sizeof(int32_t), cudaMemcpyDeviceToHost));

        assert(i_nacc[0] == h_nacc[s]);
        assert(i_anchor[0] == h_next_anc[s]);
        for (int k = 0; k < out_stride; ++k) {
            assert(i_nodes[k] == h_nodes[s * out_stride + k]);
            assert(i_toks[k] == h_toks[s * out_stride + k]);
        }
    }

    printf("[PASS] Test 6: T=0 argmax fast-path (nullptr top-K), batched warp isolation,\n"
           "       partial final block, padded strides & correction-inclusive anchors\n");

    cudaFree(d_plans); cudaFree(d_argmax); cudaFree(d_acc_nodes);
    cudaFree(d_acc_toks); cudaFree(d_n_acc); cudaFree(d_next_anchor);
    cudaFree(d_iso_nodes); cudaFree(d_iso_toks); cudaFree(d_iso_nacc); cudaFree(d_iso_anchor);
}

int main() {
    test_tree_builder_invariants();
    test_greedy_tree_verify();
    test_lossless_distribution_t06();
    test_iso_budget_tree_vs_chain_t06();
    test_flat_outputs_and_padding();
    test_greedy_argmax_fast_path();
    printf("ALL DFLASH2 SKINNY TREE TESTS PASSED!\n");
    return 0;
}
