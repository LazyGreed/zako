// Standalone CUDA Bit-Exactness Verification Suite for Workstream 1 QSA Tree Kernels
// Build & Run:
//   nvcc -O3 -std=c++17 -arch=sm_121a -I engines/zako/csrc/core tests/test_dflash_tree_qsa.cu -o /tmp/test_dflash_tree_qsa && /tmp/test_dflash_tree_qsa
//
// Verifies GPU bit-exactness / 0-ULP (and byte-exact KV storage & compaction) across:
//   1. k_qsa_qkv_rope_store_kv_iq with d_batch_rope_pos (base_pos + depth[u]) + physical slot (base_pos + u)
//   2. k_qsa_splitkv_gqa8_qt_iq<KV_MODE, 4> (multi-slot, KV_MODE=0 BF16 & KV_MODE=3 FP4, paged KV)
//   3. k_qsa_splitkv_gqa8_iq<KV_MODE> (single-slot, KV_MODE=0 BF16 & KV_MODE=3 FP4, unpaged & paged KV)
//   4. k_qsa_kv_tree_compact_batch_iq (paged KV & tiered page-ptr KV, KV_MODE=0 & KV_MODE=3, 10 QSA layers)
//      across page boundary KV_PAGE_TOKENS=256 (e.g. base_pos=253, acc_nodes=[0, 2, 5, 7])
// Across 3 branching topologies (binary, deep_fork, star) with vt=8.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <array>
#include <string>
#include <random>
#include <algorithm>

#include "kernels_iq_sm86.cuh"

using namespace q4iq;

#define CUDA_OK(call) do {                                                            \
    cudaError_t _e = (call);                                                          \
    if (_e != cudaSuccess) {                                                          \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                 \
                cudaGetErrorString(_e));                                              \
        std::exit(1);                                                                 \
    }                                                                                 \
} while (0)

static constexpr int VT             = 8;
static constexpr int KV_PAGE_TOKENS = 256;
static constexpr int Q_RAW_DIM      = ATTN_Q_OUT_DIM; // 8192
static constexpr int Q_DIM          = ATTN_Q_HEADS * ATTN_HEAD_DIM;  // 4096
static constexpr int KV_DIM         = ATTN_KV_HEADS * ATTN_HEAD_DIM; // 512

struct TreeTopo {
    const char* name;
    int parent[VT];
    int depth[VT];
    uint8_t anc_mask[VT];
    std::vector<int> acc_nodes; // Non-contiguous accepted path for compaction test
};

static TreeTopo make_topo(const char* name, const int parent_in[VT], std::vector<int> acc_path) {
    TreeTopo t{};
    t.name = name;
    for (int u = 0; u < VT; ++u) {
        t.parent[u] = parent_in[u];
        if (u == 0) {
            t.depth[u] = 0;
            t.anc_mask[u] = 0x01u;
        } else {
            int p = t.parent[u];
            if (p < 0 || p >= u) {
                fprintf(stderr, "Invalid topological parent for %s node %d: %d\n", name, u, p);
                std::exit(1);
            }
            t.depth[u] = t.depth[p] + 1;
            t.anc_mask[u] = static_cast<uint8_t>(t.anc_mask[p] | (1u << u));
        }
    }
    t.acc_nodes = std::move(acc_path);
    return t;
}

static std::vector<int> root_to_node_path(const TreeTopo& t, int u) {
    std::vector<int> path;
    for (int cur = u; cur >= 0; cur = t.parent[cur]) {
        path.push_back(cur);
    }
    std::reverse(path.begin(), path.end());
    return path;
}

static std::vector<TreeTopo> get_topologies() {
    // 1. binary: 0 -> {1, 2}; 1 -> {3, 4}; 2 -> {5, 6}; 5 -> {7}
    //    path to 7 = [0, 2, 5, 7]
    const int p_binary[VT]    = {-1, 0, 0, 1, 1, 2, 2, 5};
    // 2. deep_fork: 0 -> 1 -> 2 -> 3 -> 4; fork at 2 -> 5 -> 6 -> 7
    //    path to 7 = [0, 1, 2, 5, 6, 7]
    const int p_deep_fork[VT] = {-1, 0, 1, 2, 3, 2, 5, 6};
    // 3. star: 0 -> {1, 2, 3, 4, 5, 6, 7}
    //    path to 6 = [0, 6]
    const int p_star[VT]      = {-1, 0, 0, 0, 0, 0, 0, 0};

    return {
        make_topo("binary",    p_binary,    {0, 2, 5, 7}),
        make_topo("deep_fork", p_deep_fork, {0, 1, 2, 5, 6, 7}),
        make_topo("star",      p_star,      {0, 6})
    };
}

// Deterministic random fill helpers
static void fill_bf16(std::vector<__nv_bfloat16>& v, uint32_t seed, float scale = 0.5f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    for (auto& x : v) x = __float2bfloat16(dist(rng));
}

static void fill_f32_positive(std::vector<float>& v, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(0.5f, 1.5f);
    for (auto& x : v) x = dist(rng);
}

static size_t kv_bytes_per_token(int kv_mode) {
    if (kv_mode == 0) return (size_t)ATTN_KV_HEADS * ATTN_HEAD_DIM * sizeof(__nv_bfloat16); // 1024 B
    if (kv_mode == 1) return (size_t)ATTN_KV_HEADS * ATTN_HEAD_DIM * sizeof(int8_t);        //  512 B
    return (size_t)ATTN_KV_HEADS * (ATTN_HEAD_DIM / 2);                                     //  256 B (INT4/FP4)
}

static size_t kv_scale_bytes_per_token(int kv_mode) {
    return (kv_mode == 0) ? 0 : ((size_t)ATTN_KV_HEADS * 8 * sizeof(half)); // 32 B
}

struct DiffStats {
    size_t total_elems = 0;
    size_t bit_diffs   = 0;
    float  max_abs     = 0.0f;
};

static DiffStats compare_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, size_t n) {
    DiffStats s{};
    s.total_elems = n;
    for (size_t i = 0; i < n; ++i) {
        uint16_t ua, ub;
        memcpy(&ua, &a[i], 2);
        memcpy(&ub, &b[i], 2);
        if (ua != ub) {
            s.bit_diffs++;
            float diff = fabsf(__bfloat162float(a[i]) - __bfloat162float(b[i]));
            if (diff > s.max_abs) s.max_abs = diff;
        }
    }
    return s;
}

static DiffStats compare_f32(const float* a, const float* b, size_t n) {
    DiffStats s{};
    s.total_elems = n;
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua, ub;
        memcpy(&ua, &a[i], 4);
        memcpy(&ub, &b[i], 4);
        if (ua != ub) {
            s.bit_diffs++;
            float diff = fabsf(a[i] - b[i]);
            if (diff > s.max_abs) s.max_abs = diff;
        }
    }
    return s;
}

static size_t compare_bytes(const uint8_t* a, const uint8_t* b, size_t n) {
    size_t diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) diffs++;
    }
    return diffs;
}

// Helper: extract logical token [pos] bytes from a paged (contiguous or tiered) KV buffer on GPU
static void download_paged_token_kv(
    int kv_mode,
    const void* d_k_pool, const void* d_v_pool,
    const half* d_ks_pool, const half* d_vs_pool,
    const std::vector<void*>& h_k_pages, const std::vector<void*>& h_v_pages,
    const std::vector<half*>& h_ks_pages, const std::vector<half*>& h_vs_pages,
    bool use_page_ptrs,
    const std::vector<int>& page_table,
    int log_pos,
    std::vector<uint8_t>& k_out, std::vector<uint8_t>& v_out,
    std::vector<uint8_t>& ks_out, std::vector<uint8_t>& vs_out
) {
    size_t kb = kv_bytes_per_token(kv_mode);
    size_t sb = kv_scale_bytes_per_token(kv_mode);
    k_out.resize(kb);
    v_out.resize(kb);
    ks_out.resize(sb);
    vs_out.resize(sb);

    int pg = page_table[log_pos >> 8];
    int in_pg = log_pos & 255;
    if (use_page_ptrs) {
        CUDA_OK(cudaMemcpy(k_out.data(), reinterpret_cast<const uint8_t*>(h_k_pages[pg]) + (size_t)in_pg * kb, kb, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(v_out.data(), reinterpret_cast<const uint8_t*>(h_v_pages[pg]) + (size_t)in_pg * kb, kb, cudaMemcpyDeviceToHost));
        if (sb > 0) {
            CUDA_OK(cudaMemcpy(ks_out.data(), reinterpret_cast<const uint8_t*>(h_ks_pages[pg]) + (size_t)in_pg * sb, sb, cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(vs_out.data(), reinterpret_cast<const uint8_t*>(h_vs_pages[pg]) + (size_t)in_pg * sb, sb, cudaMemcpyDeviceToHost));
        }
    } else {
        size_t phys = (size_t)((pg << 8) | in_pg);
        CUDA_OK(cudaMemcpy(k_out.data(), reinterpret_cast<const uint8_t*>(d_k_pool) + phys * kb, kb, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(v_out.data(), reinterpret_cast<const uint8_t*>(d_v_pool) + phys * kb, kb, cudaMemcpyDeviceToHost));
        if (sb > 0) {
            CUDA_OK(cudaMemcpy(ks_out.data(), reinterpret_cast<const uint8_t*>(d_ks_pool) + phys * sb, sb, cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(vs_out.data(), reinterpret_cast<const uint8_t*>(d_vs_pool) + phys * sb, sb, cudaMemcpyDeviceToHost));
        }
    }
}

struct TestCounters {
    int passed = 0;
    int failed = 0;
    float global_max_abs_exact  = 0.0f;
    float global_max_abs_split4 = 0.0f;
    size_t global_byte_diffs    = 0;

    void record(const char* label, bool ok, size_t bit_or_byte_diffs, float max_abs, bool is_split4 = false) {
        if (ok) passed++; else failed++;
        if (is_split4) {
            if (max_abs > global_max_abs_split4) global_max_abs_split4 = max_abs;
        } else {
            if (max_abs > global_max_abs_exact) global_max_abs_exact = max_abs;
            global_byte_diffs += bit_or_byte_diffs;
        }
        printf("[%s] %-72s diffs=%-8zu max_abs=%.3e\n",
               ok ? "PASS" : "FAIL", label, bit_or_byte_diffs, max_abs);
    }
};

// ============================================================================
// Suite 1: k_qsa_qkv_rope_store_kv_iq with d_batch_rope_pos + paged KV
// ============================================================================
static void run_suite1_rope_store(const std::vector<TreeTopo>& topos, TestCounters& tc) {
    printf("\n=== Suite 1: k_qsa_qkv_rope_store_kv_iq (d_batch_rope_pos + paged KV across 256 boundary) ===\n");
    const int base_pos = 253; // 253..260 crosses KV_PAGE_TOKENS=256
    const int n_pages  = 3;
    const std::vector<int> h_pt = {2, 0}; // non-contiguous physical pages: log_pg 0 -> phys 2, log_pg 1 -> phys 0

    std::vector<float> h_qn(ATTN_HEAD_DIM), h_kn(ATTN_HEAD_DIM);
    fill_f32_positive(h_qn, 101);
    fill_f32_positive(h_kn, 102);

    float *d_qn = nullptr, *d_kn = nullptr;
    CUDA_OK(cudaMalloc(&d_qn, ATTN_HEAD_DIM * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_kn, ATTN_HEAD_DIM * sizeof(float)));
    CUDA_OK(cudaMemcpy(d_qn, h_qn.data(), ATTN_HEAD_DIM * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_kn, h_kn.data(), ATTN_HEAD_DIM * sizeof(float), cudaMemcpyHostToDevice));

    int* d_pt = nullptr;
    CUDA_OK(cudaMalloc(&d_pt, h_pt.size() * sizeof(int)));
    CUDA_OK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int), cudaMemcpyHostToDevice));

    __nv_bfloat16 *d_q_raw = nullptr, *d_k_raw = nullptr, *d_v_raw = nullptr;
    __nv_bfloat16 *d_q_tree = nullptr, *d_g_tree = nullptr;
    __nv_bfloat16 *d_q_lin = nullptr, *d_g_lin = nullptr;
    CUDA_OK(cudaMalloc(&d_q_raw,  VT * Q_RAW_DIM * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_k_raw,  VT * KV_DIM    * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_v_raw,  VT * KV_DIM    * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_q_tree, VT * Q_DIM     * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_g_tree, VT * Q_DIM     * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_q_lin,  VT * Q_DIM     * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_g_lin,  VT * Q_DIM     * sizeof(__nv_bfloat16)));

    int *d_pos = nullptr, *d_rope_pos = nullptr;
    CUDA_OK(cudaMalloc(&d_pos,      VT * sizeof(int)));
    CUDA_OK(cudaMalloc(&d_rope_pos, VT * sizeof(int)));

    for (int kv_mode : {0, 3}) {
        size_t kb = kv_bytes_per_token(kv_mode);
        size_t sb = kv_scale_bytes_per_token(kv_mode);
        size_t pool_kv_bytes = (size_t)n_pages * KV_PAGE_TOKENS * kb;
        size_t pool_sc_bytes = (size_t)n_pages * KV_PAGE_TOKENS * sb;

        void *d_k_tree = nullptr, *d_v_tree = nullptr, *d_k_lin = nullptr, *d_v_lin = nullptr;
        half *d_ks_tree = nullptr, *d_vs_tree = nullptr, *d_ks_lin = nullptr, *d_vs_lin = nullptr;
        CUDA_OK(cudaMalloc(&d_k_tree, pool_kv_bytes));
        CUDA_OK(cudaMalloc(&d_v_tree, pool_kv_bytes));
        CUDA_OK(cudaMalloc(&d_k_lin,  pool_kv_bytes));
        CUDA_OK(cudaMalloc(&d_v_lin,  pool_kv_bytes));
        if (sb > 0) {
            CUDA_OK(cudaMalloc(&d_ks_tree, pool_sc_bytes));
            CUDA_OK(cudaMalloc(&d_vs_tree, pool_sc_bytes));
            CUDA_OK(cudaMalloc(&d_ks_lin,  pool_sc_bytes));
            CUDA_OK(cudaMalloc(&d_vs_lin,  pool_sc_bytes));
        }

        for (size_t ti = 0; ti < topos.size(); ++ti) {
            const auto& topo = topos[ti];
            std::vector<__nv_bfloat16> h_q_raw(VT * Q_RAW_DIM), h_k_raw(VT * KV_DIM), h_v_raw(VT * KV_DIM);
            fill_bf16(h_q_raw, 1000 + (uint32_t)kv_mode * 100 + (uint32_t)ti * 10 + 1);
            fill_bf16(h_k_raw, 1000 + (uint32_t)kv_mode * 100 + (uint32_t)ti * 10 + 2);
            fill_bf16(h_v_raw, 1000 + (uint32_t)kv_mode * 100 + (uint32_t)ti * 10 + 3);

            CUDA_OK(cudaMemcpy(d_q_raw, h_q_raw.data(), h_q_raw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_k_raw, h_k_raw.data(), h_k_raw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_v_raw, h_v_raw.data(), h_v_raw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

            CUDA_OK(cudaMemset(d_k_tree, 0xA5, pool_kv_bytes));
            CUDA_OK(cudaMemset(d_v_tree, 0x5A, pool_kv_bytes));
            if (sb > 0) {
                CUDA_OK(cudaMemset(d_ks_tree, 0x3C, pool_sc_bytes));
                CUDA_OK(cudaMemset(d_vs_tree, 0xC3, pool_sc_bytes));
            }

            std::vector<int> h_pos(VT), h_rope_pos(VT);
            for (int u = 0; u < VT; ++u) {
                h_pos[u]      = base_pos + u;
                h_rope_pos[u] = base_pos + topo.depth[u];
            }
            CUDA_OK(cudaMemcpy(d_pos,      h_pos.data(),      VT * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_rope_pos, h_rope_pos.data(), VT * sizeof(int), cudaMemcpyHostToDevice));

            k_qsa_qkv_rope_store_kv_iq<<<dim3(VT, 20), 256>>>(
                d_q_raw, d_k_raw, d_v_raw, nullptr,
                d_qn, d_kn, nullptr, nullptr, nullptr,
                d_q_tree, d_g_tree, nullptr, nullptr,
                d_k_tree, d_v_tree, d_ks_tree, d_vs_tree,
                nullptr, nullptr, nullptr,
                nullptr, base_pos, kv_mode,
                d_pos, nullptr, 0,
                d_pt, (int)h_pt.size(), nullptr,
                nullptr, nullptr, nullptr, nullptr,
                d_rope_pos);
            CUDA_OK(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> h_q_tree(VT * Q_DIM), h_g_tree(VT * Q_DIM);
            CUDA_OK(cudaMemcpy(h_q_tree.data(), d_q_tree, h_q_tree.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(h_g_tree.data(), d_g_tree, h_g_tree.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

            size_t total_q_diffs = 0, total_g_diffs = 0, total_kv_byte_diffs = 0;
            float max_q_abs = 0.0f;

            // Compare each node u against independent linear root-to-node run (d_batch_rope_pos = nullptr)
            for (int u = 0; u < VT; ++u) {
                auto path = root_to_node_path(topo, u);
                int L = (int)path.size();
                std::vector<__nv_bfloat16> lq(L * Q_RAW_DIM), lk(L * KV_DIM), lv(L * KV_DIM);
                std::vector<int> lpos(L);
                for (int m = 0; m < L; ++m) {
                    int node = path[m];
                    memcpy(&lq[(size_t)m * Q_RAW_DIM], &h_q_raw[(size_t)node * Q_RAW_DIM], Q_RAW_DIM * sizeof(__nv_bfloat16));
                    memcpy(&lk[(size_t)m * KV_DIM],    &h_k_raw[(size_t)node * KV_DIM],    KV_DIM    * sizeof(__nv_bfloat16));
                    memcpy(&lv[(size_t)m * KV_DIM],    &h_v_raw[(size_t)node * KV_DIM],    KV_DIM    * sizeof(__nv_bfloat16));
                    lpos[m] = base_pos + m;
                }
                CUDA_OK(cudaMemcpy(d_q_raw, lq.data(), lq.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(d_k_raw, lk.data(), lk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(d_v_raw, lv.data(), lv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(d_pos,   lpos.data(), L * sizeof(int), cudaMemcpyHostToDevice));

                k_qsa_qkv_rope_store_kv_iq<<<dim3(L, 20), 256>>>(
                    d_q_raw, d_k_raw, d_v_raw, nullptr,
                    d_qn, d_kn, nullptr, nullptr, nullptr,
                    d_q_lin, d_g_lin, nullptr, nullptr,
                    d_k_lin, d_v_lin, d_ks_lin, d_vs_lin,
                    nullptr, nullptr, nullptr,
                    nullptr, base_pos, kv_mode,
                    d_pos, nullptr, 0,
                    d_pt, (int)h_pt.size(), nullptr,
                    nullptr, nullptr, nullptr, nullptr,
                    nullptr); // linear rope_pos == pos!
                CUDA_OK(cudaDeviceSynchronize());

                std::vector<__nv_bfloat16> h_q_lin(Q_DIM), h_g_lin(Q_DIM);
                CUDA_OK(cudaMemcpy(h_q_lin.data(), d_q_lin + (size_t)(L - 1) * Q_DIM, Q_DIM * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(h_g_lin.data(), d_g_lin + (size_t)(L - 1) * Q_DIM, Q_DIM * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

                auto dq = compare_bf16(&h_q_tree[(size_t)u * Q_DIM], h_q_lin.data(), Q_DIM);
                auto dg = compare_bf16(&h_g_tree[(size_t)u * Q_DIM], h_g_lin.data(), Q_DIM);
                total_q_diffs += dq.bit_diffs;
                total_g_diffs += dg.bit_diffs;
                max_q_abs = fmaxf(max_q_abs, fmaxf(dq.max_abs, dg.max_abs));

                std::vector<uint8_t> kt, vt_b, kst, vst, kl, vl, ksl, vsl;
                std::vector<void*> empty_vp;
                std::vector<half*> empty_hp;
                download_paged_token_kv(kv_mode, d_k_tree, d_v_tree, d_ks_tree, d_vs_tree,
                                        empty_vp, empty_vp, empty_hp, empty_hp, false,
                                        h_pt, base_pos + u, kt, vt_b, kst, vst);
                download_paged_token_kv(kv_mode, d_k_lin, d_v_lin, d_ks_lin, d_vs_lin,
                                        empty_vp, empty_vp, empty_hp, empty_hp, false,
                                        h_pt, base_pos + (L - 1), kl, vl, ksl, vsl);

                total_kv_byte_diffs += compare_bytes(kt.data(),  kl.data(),  kt.size());
                total_kv_byte_diffs += compare_bytes(vt_b.data(), vl.data(), vt_b.size());
                if (sb > 0) {
                    total_kv_byte_diffs += compare_bytes(kst.data(), ksl.data(), kst.size());
                    total_kv_byte_diffs += compare_bytes(vst.data(), vsl.data(), vst.size());
                }
            }

            char label[128];
            snprintf(label, sizeof(label), "S1 rope_store kv_mode=%d (%s) topo=%-9s Q+Gate+KV+Scales",
                     kv_mode, kv_mode == 0 ? "BF16" : "FP4 ", topo.name);
            size_t total_diffs = total_q_diffs + total_g_diffs + total_kv_byte_diffs;
            tc.record(label, total_diffs == 0, total_diffs, max_q_abs, false);
        }

        CUDA_OK(cudaFree(d_k_tree));
        CUDA_OK(cudaFree(d_v_tree));
        CUDA_OK(cudaFree(d_k_lin));
        CUDA_OK(cudaFree(d_v_lin));
        if (sb > 0) {
            CUDA_OK(cudaFree(d_ks_tree));
            CUDA_OK(cudaFree(d_vs_tree));
            CUDA_OK(cudaFree(d_ks_lin));
            CUDA_OK(cudaFree(d_vs_lin));
        }
    }

    CUDA_OK(cudaFree(d_qn)); CUDA_OK(cudaFree(d_kn));
    CUDA_OK(cudaFree(d_pt));
    CUDA_OK(cudaFree(d_q_raw)); CUDA_OK(cudaFree(d_k_raw)); CUDA_OK(cudaFree(d_v_raw));
    CUDA_OK(cudaFree(d_q_tree)); CUDA_OK(cudaFree(d_g_tree));
    CUDA_OK(cudaFree(d_q_lin)); CUDA_OK(cudaFree(d_g_lin));
    CUDA_OK(cudaFree(d_pos)); CUDA_OK(cudaFree(d_rope_pos));
}

// ============================================================================
// Suite 2: k_qsa_splitkv_gqa8_qt_iq<KV_MODE, 4> (multi-slot, paged KV)
// ============================================================================
template<int KV_MODE>
static void run_suite2_qt_mode(const std::vector<TreeTopo>& topos, bool use_page_ptrs, TestCounters& tc) {
    constexpr int B_SLOTS   = 3;
    constexpr int PT_STRIDE = 2; // 2 pages = 512 tokens per slot
    constexpr int N_PAGES   = B_SLOTS * PT_STRIDE; // 6 physical pages
    const int base_pos[B_SLOTS]    = {253, 250, 37}; // Slot 0 & 1 cross page boundary 256
    const int slot_id_map[B_SLOTS] = {2, 0, 1};      // Permuted slot IDs into page table
    // Page table [max_slots=3, PT_STRIDE=2]: non-contiguous physical pages
    const int h_pt[B_SLOTS * PT_STRIDE] = {
        3, 1, // slot_id 0 (batch slot 1)
        5, 2, // slot_id 1 (batch slot 2)
        4, 0  // slot_id 2 (batch slot 0)
    };

    size_t kb = kv_bytes_per_token(KV_MODE);
    size_t sb = kv_scale_bytes_per_token(KV_MODE);
    size_t pg_kv_bytes = (size_t)KV_PAGE_TOKENS * kb;
    size_t pg_sc_bytes = (size_t)KV_PAGE_TOKENS * sb;

    // Norm weights
    std::vector<float> h_qn(ATTN_HEAD_DIM), h_kn(ATTN_HEAD_DIM);
    fill_f32_positive(h_qn, 201 + KV_MODE);
    fill_f32_positive(h_kn, 202 + KV_MODE);
    float *d_qn = nullptr, *d_kn = nullptr;
    CUDA_OK(cudaMalloc(&d_qn, ATTN_HEAD_DIM * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_kn, ATTN_HEAD_DIM * sizeof(float)));
    CUDA_OK(cudaMemcpy(d_qn, h_qn.data(), ATTN_HEAD_DIM * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_kn, h_kn.data(), ATTN_HEAD_DIM * sizeof(float), cudaMemcpyHostToDevice));

    // Allocate paged KV pool (contiguous OR per-page pointers)
    void *d_k_pool = nullptr, *d_v_pool = nullptr;
    half *d_ks_pool = nullptr, *d_vs_pool = nullptr;
    std::vector<void*> h_k_ptrs(N_PAGES, nullptr), h_v_ptrs(N_PAGES, nullptr);
    std::vector<half*> h_ks_ptrs(N_PAGES, nullptr), h_vs_ptrs(N_PAGES, nullptr);
    void **d_k_ptrs = nullptr, **d_v_ptrs = nullptr;
    half **d_ks_ptrs = nullptr, **d_vs_ptrs = nullptr;

    if (use_page_ptrs) {
        for (int p = 0; p < N_PAGES; ++p) {
            CUDA_OK(cudaMalloc(&h_k_ptrs[p], pg_kv_bytes));
            CUDA_OK(cudaMalloc(&h_v_ptrs[p], pg_kv_bytes));
            if (sb > 0) {
                CUDA_OK(cudaMalloc(&h_ks_ptrs[p], pg_sc_bytes));
                CUDA_OK(cudaMalloc(&h_vs_ptrs[p], pg_sc_bytes));
            }
        }
        CUDA_OK(cudaMalloc(&d_k_ptrs, N_PAGES * sizeof(void*)));
        CUDA_OK(cudaMalloc(&d_v_ptrs, N_PAGES * sizeof(void*)));
        CUDA_OK(cudaMemcpy(d_k_ptrs, h_k_ptrs.data(), N_PAGES * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_v_ptrs, h_v_ptrs.data(), N_PAGES * sizeof(void*), cudaMemcpyHostToDevice));
        if (sb > 0) {
            CUDA_OK(cudaMalloc(&d_ks_ptrs, N_PAGES * sizeof(half*)));
            CUDA_OK(cudaMalloc(&d_vs_ptrs, N_PAGES * sizeof(half*)));
            CUDA_OK(cudaMemcpy(d_ks_ptrs, h_ks_ptrs.data(), N_PAGES * sizeof(half*), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_vs_ptrs, h_vs_ptrs.data(), N_PAGES * sizeof(half*), cudaMemcpyHostToDevice));
        }
    } else {
        CUDA_OK(cudaMalloc(&d_k_pool, N_PAGES * pg_kv_bytes));
        CUDA_OK(cudaMalloc(&d_v_pool, N_PAGES * pg_kv_bytes));
        if (sb > 0) {
            CUDA_OK(cudaMalloc(&d_ks_pool, N_PAGES * pg_sc_bytes));
            CUDA_OK(cudaMalloc(&d_vs_pool, N_PAGES * pg_sc_bytes));
        }
    }

    // Separate linear reference KV pool (2 pages = 512 tokens)
    void *d_k_ref = nullptr, *d_v_ref = nullptr;
    half *d_ks_ref = nullptr, *d_vs_ref = nullptr;
    CUDA_OK(cudaMalloc(&d_k_ref, 2 * pg_kv_bytes));
    CUDA_OK(cudaMalloc(&d_v_ref, 2 * pg_kv_bytes));
    if (sb > 0) {
        CUDA_OK(cudaMalloc(&d_ks_ref, 2 * pg_sc_bytes));
        CUDA_OK(cudaMalloc(&d_vs_ref, 2 * pg_sc_bytes));
    }

    int* d_pt = nullptr;
    CUDA_OK(cudaMalloc(&d_pt, B_SLOTS * PT_STRIDE * sizeof(int)));
    CUDA_OK(cudaMemcpy(d_pt, h_pt, B_SLOTS * PT_STRIDE * sizeof(int), cudaMemcpyHostToDevice));

    // Generate prefix & tree inputs per slot and populate prefix into paged KV
    std::vector<std::vector<__nv_bfloat16>> pref_q(B_SLOTS), pref_k(B_SLOTS), pref_v(B_SLOTS);
    std::vector<std::vector<__nv_bfloat16>> tree_q_raw(B_SLOTS), tree_k_raw(B_SLOTS), tree_v_raw(B_SLOTS);

    int max_pref = 256;
    __nv_bfloat16 *d_tmp_qraw = nullptr, *d_tmp_kraw = nullptr, *d_tmp_vraw = nullptr;
    __nv_bfloat16 *d_tmp_q = nullptr, *d_tmp_g = nullptr;
    int *d_tmp_pos = nullptr, *d_tmp_slots = nullptr;
    CUDA_OK(cudaMalloc(&d_tmp_qraw,  max_pref * Q_RAW_DIM * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_tmp_kraw,  max_pref * KV_DIM    * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_tmp_vraw,  max_pref * KV_DIM    * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_tmp_q,     max_pref * Q_DIM     * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_tmp_g,     max_pref * Q_DIM     * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_tmp_pos,   max_pref * sizeof(int)));
    CUDA_OK(cudaMalloc(&d_tmp_slots, max_pref * sizeof(int)));

    for (int s = 0; s < B_SLOTS; ++s) {
        int P = base_pos[s];
        pref_q[s].resize((size_t)P * Q_RAW_DIM);
        pref_k[s].resize((size_t)P * KV_DIM);
        pref_v[s].resize((size_t)P * KV_DIM);
        fill_bf16(pref_q[s], 2000 + s * 30 + KV_MODE * 3 + 1);
        fill_bf16(pref_k[s], 2000 + s * 30 + KV_MODE * 3 + 2);
        fill_bf16(pref_v[s], 2000 + s * 30 + KV_MODE * 3 + 3);

        tree_q_raw[s].resize((size_t)VT * Q_RAW_DIM);
        tree_k_raw[s].resize((size_t)VT * KV_DIM);
        tree_v_raw[s].resize((size_t)VT * KV_DIM);
        fill_bf16(tree_q_raw[s], 3000 + s * 30 + KV_MODE * 3 + 1);
        fill_bf16(tree_k_raw[s], 3000 + s * 30 + KV_MODE * 3 + 2);
        fill_bf16(tree_v_raw[s], 3000 + s * 30 + KV_MODE * 3 + 3);

        std::vector<int> ppos(P), pslots(P, slot_id_map[s]);
        for (int i = 0; i < P; ++i) ppos[i] = i;
        CUDA_OK(cudaMemcpy(d_tmp_qraw,  pref_q[s].data(), pref_q[s].size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_tmp_kraw,  pref_k[s].data(), pref_k[s].size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_tmp_vraw,  pref_v[s].data(), pref_v[s].size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_tmp_pos,   ppos.data(),      P * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_tmp_slots, pslots.data(),    P * sizeof(int), cudaMemcpyHostToDevice));

        k_qsa_qkv_rope_store_kv_iq<<<dim3(P, 20), 256>>>(
            d_tmp_qraw, d_tmp_kraw, d_tmp_vraw, nullptr,
            d_qn, d_kn, nullptr, nullptr, nullptr,
            d_tmp_q, d_tmp_g, nullptr, nullptr,
            d_k_pool, d_v_pool, d_ks_pool, d_vs_pool,
            nullptr, nullptr, nullptr,
            nullptr, 0, KV_MODE,
            d_tmp_pos, nullptr, 0,
            d_pt, PT_STRIDE, d_tmp_slots,
            d_k_ptrs, d_v_ptrs, d_ks_ptrs, d_vs_ptrs,
            nullptr);
    }
    CUDA_OK(cudaDeviceSynchronize());

    // Pack all B_SLOTS * VT tree tokens into multi-slot batch and run RoPE+store
    constexpr int B_TOT = B_SLOTS * VT;
    std::vector<__nv_bfloat16> h_bqraw(B_TOT * Q_RAW_DIM), h_bkraw(B_TOT * KV_DIM), h_bvraw(B_TOT * KV_DIM);
    std::vector<int> h_bpos(B_TOT), h_brope(B_TOT), h_bslots(B_TOT), h_slot_base(B_SLOTS);
    std::vector<uint8_t> h_bmask(B_TOT);

    for (int s = 0; s < B_SLOTS; ++s) {
        h_slot_base[s] = base_pos[s];
        memcpy(&h_bqraw[(size_t)s * VT * Q_RAW_DIM], tree_q_raw[s].data(), VT * Q_RAW_DIM * sizeof(__nv_bfloat16));
        memcpy(&h_bkraw[(size_t)s * VT * KV_DIM],    tree_k_raw[s].data(), VT * KV_DIM    * sizeof(__nv_bfloat16));
        memcpy(&h_bvraw[(size_t)s * VT * KV_DIM],    tree_v_raw[s].data(), VT * KV_DIM    * sizeof(__nv_bfloat16));
        for (int u = 0; u < VT; ++u) {
            int idx = s * VT + u;
            h_bpos[idx]   = base_pos[s] + u;
            h_brope[idx]  = base_pos[s] + topos[s].depth[u];
            h_bslots[idx] = slot_id_map[s];
            h_bmask[idx]  = topos[s].anc_mask[u];
        }
    }

    __nv_bfloat16 *d_bqraw = nullptr, *d_bkraw = nullptr, *d_bvraw = nullptr;
    __nv_bfloat16 *d_bq = nullptr, *d_bg = nullptr, *d_bout = nullptr;
    int *d_bpos = nullptr, *d_brope = nullptr, *d_bslots = nullptr, *d_slot_base = nullptr;
    uint8_t *d_bmask = nullptr;
    CUDA_OK(cudaMalloc(&d_bqraw,     B_TOT * Q_RAW_DIM * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_bkraw,     B_TOT * KV_DIM    * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_bvraw,     B_TOT * KV_DIM    * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_bq,        B_TOT * Q_DIM     * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_bg,        B_TOT * Q_DIM     * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_bout,      B_TOT * Q_DIM     * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_bpos,      B_TOT * sizeof(int)));
    CUDA_OK(cudaMalloc(&d_brope,     B_TOT * sizeof(int)));
    CUDA_OK(cudaMalloc(&d_bslots,    B_TOT * sizeof(int)));
    CUDA_OK(cudaMalloc(&d_slot_base, B_SLOTS * sizeof(int)));
    CUDA_OK(cudaMalloc(&d_bmask,     B_TOT * sizeof(uint8_t)));

    CUDA_OK(cudaMemcpy(d_bqraw,     h_bqraw.data(),     h_bqraw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_bkraw,     h_bkraw.data(),     h_bkraw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_bvraw,     h_bvraw.data(),     h_bvraw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_bpos,      h_bpos.data(),      B_TOT * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_brope,     h_brope.data(),     B_TOT * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_bslots,    h_bslots.data(),    B_TOT * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_slot_base, h_slot_base.data(), B_SLOTS * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_bmask,     h_bmask.data(),     B_TOT * sizeof(uint8_t), cudaMemcpyHostToDevice));

    k_qsa_qkv_rope_store_kv_iq<<<dim3(B_TOT, 20), 256>>>(
        d_bqraw, d_bkraw, d_bvraw, nullptr,
        d_qn, d_kn, nullptr, nullptr, nullptr,
        d_bq, d_bg, nullptr, nullptr,
        d_k_pool, d_v_pool, d_ks_pool, d_vs_pool,
        nullptr, nullptr, nullptr,
        nullptr, 0, KV_MODE,
        d_bpos, nullptr, 0,
        d_pt, PT_STRIDE, d_bslots,
        d_k_ptrs, d_v_ptrs, d_ks_ptrs, d_vs_ptrs,
        d_brope);
    CUDA_OK(cudaDeviceSynchronize());

    const int max_splits = 4;
    float *d_part_O = nullptr, *d_part_m = nullptr, *d_part_l = nullptr;
    float *d_ref_O = nullptr, *d_ref_m = nullptr, *d_ref_l = nullptr;
    __nv_bfloat16 *d_ref_q = nullptr, *d_ref_g = nullptr, *d_ref_out = nullptr;
    CUDA_OK(cudaMalloc(&d_part_O,  (size_t)B_TOT * ATTN_Q_HEADS * max_splits * ATTN_HEAD_DIM * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_part_m,  (size_t)B_TOT * ATTN_Q_HEADS * max_splits * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_part_l,  (size_t)B_TOT * ATTN_Q_HEADS * max_splits * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_ref_O,   (size_t)VT    * ATTN_Q_HEADS * max_splits * ATTN_HEAD_DIM * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_ref_m,   (size_t)VT    * ATTN_Q_HEADS * max_splits * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_ref_l,   (size_t)VT    * ATTN_Q_HEADS * max_splits * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_ref_q,   (size_t)VT    * Q_DIM * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_ref_g,   (size_t)VT    * Q_DIM * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_ref_out, (size_t)VT    * Q_DIM * sizeof(__nv_bfloat16)));

    for (int n_splits : {1, 4}) {
        int tiles_per_slot = (VT + 3) / 4; // 2
        int grid_x = B_SLOTS * tiles_per_slot;

        k_qsa_splitkv_gqa8_qt_iq<KV_MODE, 4><<<dim3(grid_x, 2, n_splits), 256>>>(
            d_bq, d_k_pool, d_v_pool, d_ks_pool, d_vs_pool,
            d_part_O, d_part_m, d_part_l,
            VT, tiles_per_slot, n_splits,
            d_bpos, nullptr,
            d_pt, PT_STRIDE, d_bslots,
            d_k_ptrs, d_v_ptrs, d_ks_ptrs, d_vs_ptrs,
            d_bmask, d_slot_base, VT);
        k_qsa_splitkv_stage2_gate_q8<<<dim3(B_TOT, 16), 256>>>(
            d_part_O, d_part_m, d_part_l, d_bg, d_bout, nullptr, n_splits);
        CUDA_OK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> h_bout(B_TOT * Q_DIM);
        CUDA_OK(cudaMemcpy(h_bout.data(), d_bout, h_bout.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        std::vector<float> h_part_O;
        if (n_splits == 1) {
            h_part_O.resize((size_t)B_TOT * Q_DIM);
            CUDA_OK(cudaMemcpy(h_part_O.data(), d_part_O, h_part_O.size() * sizeof(float), cudaMemcpyDeviceToHost));
        }

        // Verify each slot and every node u against independent linear root-to-node path
        for (int s = 0; s < B_SLOTS; ++s) {
            int P = base_pos[s];
            // Populate linear prefix into d_k_ref/d_v_ref (unpaged linear)
            CUDA_OK(cudaMemcpy(d_tmp_qraw, pref_q[s].data(), pref_q[s].size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_tmp_kraw, pref_k[s].data(), pref_k[s].size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_tmp_vraw, pref_v[s].data(), pref_v[s].size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            k_qsa_qkv_rope_store_kv_iq<<<dim3(P, 20), 256>>>(
                d_tmp_qraw, d_tmp_kraw, d_tmp_vraw, nullptr,
                d_qn, d_kn, nullptr, nullptr, nullptr,
                d_tmp_q, d_tmp_g, nullptr, nullptr,
                d_k_ref, d_v_ref, d_ks_ref, d_vs_ref,
                nullptr, nullptr, nullptr,
                nullptr, 0, KV_MODE);
            CUDA_OK(cudaDeviceSynchronize());

            size_t slot_bf16_diffs = 0, slot_f32_diffs = 0;
            float slot_max_abs_bf16 = 0.0f, slot_max_abs_f32 = 0.0f;

            for (int u = 0; u < VT; ++u) {
                auto path = root_to_node_path(topos[s], u);
                int L = (int)path.size();
                std::vector<__nv_bfloat16> lq(L * Q_RAW_DIM), lk(L * KV_DIM), lv(L * KV_DIM);
                for (int m = 0; m < L; ++m) {
                    int node = path[m];
                    memcpy(&lq[(size_t)m * Q_RAW_DIM], &tree_q_raw[s][(size_t)node * Q_RAW_DIM], Q_RAW_DIM * sizeof(__nv_bfloat16));
                    memcpy(&lk[(size_t)m * KV_DIM],    &tree_k_raw[s][(size_t)node * KV_DIM],    KV_DIM    * sizeof(__nv_bfloat16));
                    memcpy(&lv[(size_t)m * KV_DIM],    &tree_v_raw[s][(size_t)node * KV_DIM],    KV_DIM    * sizeof(__nv_bfloat16));
                }
                CUDA_OK(cudaMemcpy(d_tmp_qraw, lq.data(), lq.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(d_tmp_kraw, lk.data(), lk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(d_tmp_vraw, lv.data(), lv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

                k_qsa_qkv_rope_store_kv_iq<<<dim3(L, 20), 256>>>(
                    d_tmp_qraw, d_tmp_kraw, d_tmp_vraw, nullptr,
                    d_qn, d_kn, nullptr, nullptr, nullptr,
                    d_ref_q, d_ref_g, nullptr, nullptr,
                    d_k_ref, d_v_ref, d_ks_ref, d_vs_ref,
                    nullptr, nullptr, nullptr,
                    nullptr, P, KV_MODE);

                // Linear reference attention with n_splits=1 (exact ground truth)
                k_qsa_splitkv_gqa8_iq<KV_MODE><<<dim3(L, 2, 1), 256>>>(
                    d_ref_q, d_k_ref, d_v_ref, d_ks_ref, d_vs_ref, nullptr,
                    d_ref_O, d_ref_m, d_ref_l,
                    nullptr, P, 1);
                k_qsa_splitkv_stage2_gate_q8<<<dim3(L, 16), 256>>>(
                    d_ref_O, d_ref_m, d_ref_l, d_ref_g, d_ref_out, nullptr, 1);
                CUDA_OK(cudaDeviceSynchronize());

                std::vector<__nv_bfloat16> h_ref_u(Q_DIM);
                CUDA_OK(cudaMemcpy(h_ref_u.data(), d_ref_out + (size_t)(L - 1) * Q_DIM, Q_DIM * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

                int bidx = s * VT + u;
                auto db = compare_bf16(&h_bout[(size_t)bidx * Q_DIM], h_ref_u.data(), Q_DIM);
                slot_bf16_diffs += db.bit_diffs;
                slot_max_abs_bf16 = fmaxf(slot_max_abs_bf16, db.max_abs);

                if (n_splits == 1) {
                    std::vector<float> h_ref_O_u(Q_DIM);
                    CUDA_OK(cudaMemcpy(h_ref_O_u.data(), d_ref_O + (size_t)(L - 1) * Q_DIM, Q_DIM * sizeof(float), cudaMemcpyDeviceToHost));
                    auto df = compare_f32(&h_part_O[(size_t)bidx * Q_DIM], h_ref_O_u.data(), Q_DIM);
                    slot_f32_diffs += df.bit_diffs;
                    slot_max_abs_f32 = fmaxf(slot_max_abs_f32, df.max_abs);
                }
            }

            char label[128];
            snprintf(label, sizeof(label), "S2 qt4 kv=%d(%s) %s sp=%d slot=%d(%-9s base=%3d)",
                     KV_MODE, KV_MODE == 0 ? "BF16" : "FP4 ",
                     use_page_ptrs ? "tiered" : "paged ",
                     n_splits, s, topos[s].name, P);
            if (n_splits == 1) {
                bool ok = (slot_bf16_diffs == 0 && slot_f32_diffs == 0);
                tc.record(label, ok, slot_bf16_diffs + slot_f32_diffs, fmaxf(slot_max_abs_bf16, slot_max_abs_f32), false);
            } else {
                // Split-KV with n_splits=4 has different split boundaries -> allow <= 1e-2 BF16 tol (typically 0 or 1 ULP)
                bool ok = (slot_max_abs_bf16 < 1e-2f);
                tc.record(label, ok, slot_bf16_diffs, slot_max_abs_bf16, true);
            }
        }
    }

    CUDA_OK(cudaFree(d_qn)); CUDA_OK(cudaFree(d_kn));
    CUDA_OK(cudaFree(d_pt));
    if (use_page_ptrs) {
        for (int p = 0; p < N_PAGES; ++p) {
            CUDA_OK(cudaFree(h_k_ptrs[p])); CUDA_OK(cudaFree(h_v_ptrs[p]));
            if (sb > 0) { CUDA_OK(cudaFree(h_ks_ptrs[p])); CUDA_OK(cudaFree(h_vs_ptrs[p])); }
        }
        CUDA_OK(cudaFree(d_k_ptrs)); CUDA_OK(cudaFree(d_v_ptrs));
        if (sb > 0) { CUDA_OK(cudaFree(d_ks_ptrs)); CUDA_OK(cudaFree(d_vs_ptrs)); }
    } else {
        CUDA_OK(cudaFree(d_k_pool)); CUDA_OK(cudaFree(d_v_pool));
        if (sb > 0) { CUDA_OK(cudaFree(d_ks_pool)); CUDA_OK(cudaFree(d_vs_pool)); }
    }
    CUDA_OK(cudaFree(d_k_ref)); CUDA_OK(cudaFree(d_v_ref));
    if (sb > 0) { CUDA_OK(cudaFree(d_ks_ref)); CUDA_OK(cudaFree(d_vs_ref)); }
    CUDA_OK(cudaFree(d_tmp_qraw)); CUDA_OK(cudaFree(d_tmp_kraw)); CUDA_OK(cudaFree(d_tmp_vraw));
    CUDA_OK(cudaFree(d_tmp_q)); CUDA_OK(cudaFree(d_tmp_g));
    CUDA_OK(cudaFree(d_tmp_pos)); CUDA_OK(cudaFree(d_tmp_slots));
    CUDA_OK(cudaFree(d_bqraw)); CUDA_OK(cudaFree(d_bkraw)); CUDA_OK(cudaFree(d_bvraw));
    CUDA_OK(cudaFree(d_bq)); CUDA_OK(cudaFree(d_bg)); CUDA_OK(cudaFree(d_bout));
    CUDA_OK(cudaFree(d_bpos)); CUDA_OK(cudaFree(d_brope)); CUDA_OK(cudaFree(d_bslots));
    CUDA_OK(cudaFree(d_slot_base)); CUDA_OK(cudaFree(d_bmask));
    CUDA_OK(cudaFree(d_part_O)); CUDA_OK(cudaFree(d_part_m)); CUDA_OK(cudaFree(d_part_l));
    CUDA_OK(cudaFree(d_ref_O)); CUDA_OK(cudaFree(d_ref_m)); CUDA_OK(cudaFree(d_ref_l));
    CUDA_OK(cudaFree(d_ref_q)); CUDA_OK(cudaFree(d_ref_g)); CUDA_OK(cudaFree(d_ref_out));
}

// ============================================================================
// Suite 3: k_qsa_splitkv_gqa8_iq<KV_MODE> (single-slot, unpaged & paged KV)
// ============================================================================
template<int KV_MODE>
static void run_suite3_single_mode(const std::vector<TreeTopo>& topos, bool paged, TestCounters& tc) {
    const int base_pos = 253; // Crosses page boundary 256
    const int n_pages  = 3;
    const std::vector<int> h_pt = {2, 0};

    size_t kb = kv_bytes_per_token(KV_MODE);
    size_t sb = kv_scale_bytes_per_token(KV_MODE);
    size_t pool_kv_bytes = (size_t)n_pages * KV_PAGE_TOKENS * kb;
    size_t pool_sc_bytes = (size_t)n_pages * KV_PAGE_TOKENS * sb;

    std::vector<float> h_qn(ATTN_HEAD_DIM), h_kn(ATTN_HEAD_DIM);
    fill_f32_positive(h_qn, 301 + KV_MODE);
    fill_f32_positive(h_kn, 302 + KV_MODE);
    float *d_qn = nullptr, *d_kn = nullptr;
    CUDA_OK(cudaMalloc(&d_qn, ATTN_HEAD_DIM * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_kn, ATTN_HEAD_DIM * sizeof(float)));
    CUDA_OK(cudaMemcpy(d_qn, h_qn.data(), ATTN_HEAD_DIM * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_kn, h_kn.data(), ATTN_HEAD_DIM * sizeof(float), cudaMemcpyHostToDevice));

    int* d_pt = nullptr;
    if (paged) {
        CUDA_OK(cudaMalloc(&d_pt, h_pt.size() * sizeof(int)));
        CUDA_OK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int), cudaMemcpyHostToDevice));
    }

    void *d_k_tree = nullptr, *d_v_tree = nullptr, *d_k_ref = nullptr, *d_v_ref = nullptr;
    half *d_ks_tree = nullptr, *d_vs_tree = nullptr, *d_ks_ref = nullptr, *d_vs_ref = nullptr;
    CUDA_OK(cudaMalloc(&d_k_tree, pool_kv_bytes));
    CUDA_OK(cudaMalloc(&d_v_tree, pool_kv_bytes));
    CUDA_OK(cudaMalloc(&d_k_ref,  pool_kv_bytes));
    CUDA_OK(cudaMalloc(&d_v_ref,  pool_kv_bytes));
    if (sb > 0) {
        CUDA_OK(cudaMalloc(&d_ks_tree, pool_sc_bytes));
        CUDA_OK(cudaMalloc(&d_vs_tree, pool_sc_bytes));
        CUDA_OK(cudaMalloc(&d_ks_ref,  pool_sc_bytes));
        CUDA_OK(cudaMalloc(&d_vs_ref,  pool_sc_bytes));
    }

    __nv_bfloat16 *d_pqraw = nullptr, *d_pkraw = nullptr, *d_pvraw = nullptr;
    __nv_bfloat16 *d_pq = nullptr, *d_pg = nullptr;
    __nv_bfloat16 *d_tqraw = nullptr, *d_tkraw = nullptr, *d_tvraw = nullptr;
    __nv_bfloat16 *d_tq = nullptr, *d_tg = nullptr, *d_tout = nullptr;
    __nv_bfloat16 *d_rq = nullptr, *d_rg = nullptr, *d_rout = nullptr;
    CUDA_OK(cudaMalloc(&d_pqraw, base_pos * Q_RAW_DIM * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_pkraw, base_pos * KV_DIM    * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_pvraw, base_pos * KV_DIM    * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_pq,    base_pos * Q_DIM     * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_pg,    base_pos * Q_DIM     * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_tqraw, VT * Q_RAW_DIM * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_tkraw, VT * KV_DIM    * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_tvraw, VT * KV_DIM    * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_tq,    VT * Q_DIM     * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_tg,    VT * Q_DIM     * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_tout,  VT * Q_DIM     * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_rq,    VT * Q_DIM     * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_rg,    VT * Q_DIM     * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_rout,  VT * Q_DIM     * sizeof(__nv_bfloat16)));

    int *d_rope = nullptr;
    uint8_t *d_mask = nullptr;
    CUDA_OK(cudaMalloc(&d_rope, VT * sizeof(int)));
    CUDA_OK(cudaMalloc(&d_mask, VT * sizeof(uint8_t)));

    const int max_splits = 4;
    float *d_part_O = nullptr, *d_part_m = nullptr, *d_part_l = nullptr;
    float *d_ref_O = nullptr, *d_ref_m = nullptr, *d_ref_l = nullptr;
    CUDA_OK(cudaMalloc(&d_part_O, (size_t)VT * ATTN_Q_HEADS * max_splits * ATTN_HEAD_DIM * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_part_m, (size_t)VT * ATTN_Q_HEADS * max_splits * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_part_l, (size_t)VT * ATTN_Q_HEADS * max_splits * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_ref_O,  (size_t)VT * ATTN_Q_HEADS * max_splits * ATTN_HEAD_DIM * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_ref_m,  (size_t)VT * ATTN_Q_HEADS * max_splits * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_ref_l,  (size_t)VT * ATTN_Q_HEADS * max_splits * sizeof(float)));

    // Populate shared prefix into BOTH tree KV and ref KV
    std::vector<__nv_bfloat16> h_pq(base_pos * Q_RAW_DIM), h_pk(base_pos * KV_DIM), h_pv(base_pos * KV_DIM);
    fill_bf16(h_pq, 4001 + KV_MODE);
    fill_bf16(h_pk, 4002 + KV_MODE);
    fill_bf16(h_pv, 4003 + KV_MODE);
    CUDA_OK(cudaMemcpy(d_pqraw, h_pq.data(), h_pq.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_pkraw, h_pk.data(), h_pk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_pvraw, h_pv.data(), h_pv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    k_qsa_qkv_rope_store_kv_iq<<<dim3(base_pos, 20), 256>>>(
        d_pqraw, d_pkraw, d_pvraw, nullptr,
        d_qn, d_kn, nullptr, nullptr, nullptr,
        d_pq, d_pg, nullptr, nullptr,
        d_k_tree, d_v_tree, d_ks_tree, d_vs_tree,
        nullptr, nullptr, nullptr,
        nullptr, 0, KV_MODE,
        nullptr, nullptr, 0,
        d_pt, paged ? (int)h_pt.size() : 0, nullptr);
    k_qsa_qkv_rope_store_kv_iq<<<dim3(base_pos, 20), 256>>>(
        d_pqraw, d_pkraw, d_pvraw, nullptr,
        d_qn, d_kn, nullptr, nullptr, nullptr,
        d_pq, d_pg, nullptr, nullptr,
        d_k_ref, d_v_ref, d_ks_ref, d_vs_ref,
        nullptr, nullptr, nullptr,
        nullptr, 0, KV_MODE);
    CUDA_OK(cudaDeviceSynchronize());

    for (size_t ti = 0; ti < topos.size(); ++ti) {
        const auto& topo = topos[ti];
        std::vector<__nv_bfloat16> h_tq(VT * Q_RAW_DIM), h_tk(VT * KV_DIM), h_tv(VT * KV_DIM);
        fill_bf16(h_tq, 5000 + (uint32_t)ti * 10 + KV_MODE + 1);
        fill_bf16(h_tk, 5000 + (uint32_t)ti * 10 + KV_MODE + 2);
        fill_bf16(h_tv, 5000 + (uint32_t)ti * 10 + KV_MODE + 3);
        CUDA_OK(cudaMemcpy(d_tqraw, h_tq.data(), h_tq.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_tkraw, h_tk.data(), h_tk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_tvraw, h_tv.data(), h_tv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        std::vector<int> h_rope(VT);
        for (int u = 0; u < VT; ++u) h_rope[u] = base_pos + topo.depth[u];
        CUDA_OK(cudaMemcpy(d_rope, h_rope.data(), VT * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_mask, topo.anc_mask, VT * sizeof(uint8_t), cudaMemcpyHostToDevice));

        k_qsa_qkv_rope_store_kv_iq<<<dim3(VT, 20), 256>>>(
            d_tqraw, d_tkraw, d_tvraw, nullptr,
            d_qn, d_kn, nullptr, nullptr, nullptr,
            d_tq, d_tg, nullptr, nullptr,
            d_k_tree, d_v_tree, d_ks_tree, d_vs_tree,
            nullptr, nullptr, nullptr,
            nullptr, base_pos, KV_MODE,
            nullptr, nullptr, 0,
            d_pt, paged ? (int)h_pt.size() : 0, nullptr,
            nullptr, nullptr, nullptr, nullptr,
            d_rope);
        CUDA_OK(cudaDeviceSynchronize());

        for (int n_splits : {1, 4}) {
            k_qsa_splitkv_gqa8_iq<KV_MODE><<<dim3(VT, 2, n_splits), 256>>>(
                d_tq, d_k_tree, d_v_tree, d_ks_tree, d_vs_tree, nullptr,
                d_part_O, d_part_m, d_part_l,
                nullptr, base_pos, n_splits,
                nullptr, nullptr, 0,
                d_pt, paged ? (int)h_pt.size() : 0, nullptr,
                nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr,
                d_mask, base_pos, VT);
            k_qsa_splitkv_stage2_gate_q8<<<dim3(VT, 16), 256>>>(
                d_part_O, d_part_m, d_part_l, d_tg, d_tout, nullptr, n_splits);
            CUDA_OK(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> h_tout(VT * Q_DIM);
            CUDA_OK(cudaMemcpy(h_tout.data(), d_tout, h_tout.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            std::vector<float> h_part_O;
            if (n_splits == 1) {
                h_part_O.resize((size_t)VT * Q_DIM);
                CUDA_OK(cudaMemcpy(h_part_O.data(), d_part_O, h_part_O.size() * sizeof(float), cudaMemcpyDeviceToHost));
            }

            size_t bf16_diffs = 0, f32_diffs = 0;
            float max_abs_bf16 = 0.0f, max_abs_f32 = 0.0f;

            for (int u = 0; u < VT; ++u) {
                auto path = root_to_node_path(topo, u);
                int L = (int)path.size();
                std::vector<__nv_bfloat16> lq(L * Q_RAW_DIM), lk(L * KV_DIM), lv(L * KV_DIM);
                for (int m = 0; m < L; ++m) {
                    int node = path[m];
                    memcpy(&lq[(size_t)m * Q_RAW_DIM], &h_tq[(size_t)node * Q_RAW_DIM], Q_RAW_DIM * sizeof(__nv_bfloat16));
                    memcpy(&lk[(size_t)m * KV_DIM],    &h_tk[(size_t)node * KV_DIM],    KV_DIM    * sizeof(__nv_bfloat16));
                    memcpy(&lv[(size_t)m * KV_DIM],    &h_tv[(size_t)node * KV_DIM],    KV_DIM    * sizeof(__nv_bfloat16));
                }
                CUDA_OK(cudaMemcpy(d_tqraw, lq.data(), lq.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(d_tkraw, lk.data(), lk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(d_tvraw, lv.data(), lv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

                k_qsa_qkv_rope_store_kv_iq<<<dim3(L, 20), 256>>>(
                    d_tqraw, d_tkraw, d_tvraw, nullptr,
                    d_qn, d_kn, nullptr, nullptr, nullptr,
                    d_rq, d_rg, nullptr, nullptr,
                    d_k_ref, d_v_ref, d_ks_ref, d_vs_ref,
                    nullptr, nullptr, nullptr,
                    nullptr, base_pos, KV_MODE);
                k_qsa_splitkv_gqa8_iq<KV_MODE><<<dim3(L, 2, 1), 256>>>(
                    d_rq, d_k_ref, d_v_ref, d_ks_ref, d_vs_ref, nullptr,
                    d_ref_O, d_ref_m, d_ref_l,
                    nullptr, base_pos, 1);
                k_qsa_splitkv_stage2_gate_q8<<<dim3(L, 16), 256>>>(
                    d_ref_O, d_ref_m, d_ref_l, d_rg, d_rout, nullptr, 1);
                CUDA_OK(cudaDeviceSynchronize());

                std::vector<__nv_bfloat16> h_ref_u(Q_DIM);
                CUDA_OK(cudaMemcpy(h_ref_u.data(), d_rout + (size_t)(L - 1) * Q_DIM, Q_DIM * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                auto db = compare_bf16(&h_tout[(size_t)u * Q_DIM], h_ref_u.data(), Q_DIM);
                bf16_diffs += db.bit_diffs;
                max_abs_bf16 = fmaxf(max_abs_bf16, db.max_abs);

                if (n_splits == 1) {
                    std::vector<float> h_ref_O_u(Q_DIM);
                    CUDA_OK(cudaMemcpy(h_ref_O_u.data(), d_ref_O + (size_t)(L - 1) * Q_DIM, Q_DIM * sizeof(float), cudaMemcpyDeviceToHost));
                    auto df = compare_f32(&h_part_O[(size_t)u * Q_DIM], h_ref_O_u.data(), Q_DIM);
                    f32_diffs += df.bit_diffs;
                    max_abs_f32 = fmaxf(max_abs_f32, df.max_abs);
                }
            }

            char label[128];
            snprintf(label, sizeof(label), "S3 gqa8 kv=%d(%s) %s sp=%d topo=%-9s base=%3d",
                     KV_MODE, KV_MODE == 0 ? "BF16" : "FP4 ",
                     paged ? "paged  " : "unpaged",
                     n_splits, topo.name, base_pos);
            if (n_splits == 1) {
                bool ok = (bf16_diffs == 0 && f32_diffs == 0);
                tc.record(label, ok, bf16_diffs + f32_diffs, fmaxf(max_abs_bf16, max_abs_f32), false);
            } else {
                bool ok = (max_abs_bf16 < 1e-2f);
                tc.record(label, ok, bf16_diffs, max_abs_bf16, true);
            }
        }
    }

    CUDA_OK(cudaFree(d_qn)); CUDA_OK(cudaFree(d_kn));
    if (d_pt) CUDA_OK(cudaFree(d_pt));
    CUDA_OK(cudaFree(d_k_tree)); CUDA_OK(cudaFree(d_v_tree));
    CUDA_OK(cudaFree(d_k_ref));  CUDA_OK(cudaFree(d_v_ref));
    if (sb > 0) {
        CUDA_OK(cudaFree(d_ks_tree)); CUDA_OK(cudaFree(d_vs_tree));
        CUDA_OK(cudaFree(d_ks_ref));  CUDA_OK(cudaFree(d_vs_ref));
    }
    CUDA_OK(cudaFree(d_pqraw)); CUDA_OK(cudaFree(d_pkraw)); CUDA_OK(cudaFree(d_pvraw));
    CUDA_OK(cudaFree(d_pq)); CUDA_OK(cudaFree(d_pg));
    CUDA_OK(cudaFree(d_tqraw)); CUDA_OK(cudaFree(d_tkraw)); CUDA_OK(cudaFree(d_tvraw));
    CUDA_OK(cudaFree(d_tq)); CUDA_OK(cudaFree(d_tg)); CUDA_OK(cudaFree(d_tout));
    CUDA_OK(cudaFree(d_rq)); CUDA_OK(cudaFree(d_rg)); CUDA_OK(cudaFree(d_rout));
    CUDA_OK(cudaFree(d_rope)); CUDA_OK(cudaFree(d_mask));
    CUDA_OK(cudaFree(d_part_O)); CUDA_OK(cudaFree(d_part_m)); CUDA_OK(cudaFree(d_part_l));
    CUDA_OK(cudaFree(d_ref_O));  CUDA_OK(cudaFree(d_ref_m));  CUDA_OK(cudaFree(d_ref_l));
}

// ============================================================================
// Suite 4: k_qsa_kv_tree_compact_batch_iq (paged & tiered, 10 layers, cross-page)
// ============================================================================
template<int KV_MODE>
static void run_suite4_compact_mode(const std::vector<TreeTopo>& topos, bool use_page_ptrs, TestCounters& tc) {
    constexpr int B_SLOTS   = 3;
    constexpr int PT_STRIDE = 2;
    constexpr int N_PAGES   = B_SLOTS * PT_STRIDE; // 6 physical pages
    // Every slot crosses KV_PAGE_TOKENS=256!
    // Slot 0 (binary):    base=253, acc=[0, 2, 5, 7] -> moves 255->254, 258(pg1)->255(pg0), 260(pg1)->256(pg1)
    // Slot 1 (deep_fork): base=252, acc=[0, 1, 2, 5, 6, 7] -> moves 257(pg1)->255(pg0), 258->256, 259->257
    // Slot 2 (star):      base=255, acc=[0, 6] -> moves 261(pg1)->256(pg1)
    const int base_pos[B_SLOTS]    = {253, 252, 255};
    const int slot_id_map[B_SLOTS] = {2, 0, 1};
    const int h_pt[B_SLOTS * PT_STRIDE] = {
        3, 1, // slot_id 0 (batch slot 1)
        5, 2, // slot_id 1 (batch slot 2)
        4, 0  // slot_id 2 (batch slot 0)
    };

    size_t kb = kv_bytes_per_token(KV_MODE);
    size_t sb = kv_scale_bytes_per_token(KV_MODE);
    size_t pg_kv_bytes = (size_t)KV_PAGE_TOKENS * kb;
    size_t pg_sc_bytes = (size_t)KV_PAGE_TOKENS * sb;

    // Allocate 10 QSA layers for BOTH tree (to compact) and linear reference
    std::vector<void*> h_k_tree_layers(NUM_QSA_LAYERS, nullptr), h_v_tree_layers(NUM_QSA_LAYERS, nullptr);
    std::vector<half*> h_ks_tree_layers(NUM_QSA_LAYERS, nullptr), h_vs_tree_layers(NUM_QSA_LAYERS, nullptr);
    std::vector<void*> h_k_ref_layers(NUM_QSA_LAYERS, nullptr), h_v_ref_layers(NUM_QSA_LAYERS, nullptr);
    std::vector<half*> h_ks_ref_layers(NUM_QSA_LAYERS, nullptr), h_vs_ref_layers(NUM_QSA_LAYERS, nullptr);

    // For tiered page pointer mode: [NUM_QSA_LAYERS][N_PAGES]
    std::vector<std::vector<void*>> h_k_ptrs_all(NUM_QSA_LAYERS, std::vector<void*>(N_PAGES, nullptr));
    std::vector<std::vector<void*>> h_v_ptrs_all(NUM_QSA_LAYERS, std::vector<void*>(N_PAGES, nullptr));
    std::vector<std::vector<half*>> h_ks_ptrs_all(NUM_QSA_LAYERS, std::vector<half*>(N_PAGES, nullptr));
    std::vector<std::vector<half*>> h_vs_ptrs_all(NUM_QSA_LAYERS, std::vector<half*>(N_PAGES, nullptr));
    std::vector<void**> h_d_k_ptrs_layer(NUM_QSA_LAYERS, nullptr), h_d_v_ptrs_layer(NUM_QSA_LAYERS, nullptr);
    std::vector<half**> h_d_ks_ptrs_layer(NUM_QSA_LAYERS, nullptr), h_d_vs_ptrs_layer(NUM_QSA_LAYERS, nullptr);

    for (int l = 0; l < NUM_QSA_LAYERS; ++l) {
        CUDA_OK(cudaMalloc(&h_k_ref_layers[l], N_PAGES * pg_kv_bytes));
        CUDA_OK(cudaMalloc(&h_v_ref_layers[l], N_PAGES * pg_kv_bytes));
        if (sb > 0) {
            CUDA_OK(cudaMalloc(&h_ks_ref_layers[l], N_PAGES * pg_sc_bytes));
            CUDA_OK(cudaMalloc(&h_vs_ref_layers[l], N_PAGES * pg_sc_bytes));
        }
        if (use_page_ptrs) {
            for (int p = 0; p < N_PAGES; ++p) {
                CUDA_OK(cudaMalloc(&h_k_ptrs_all[l][p], pg_kv_bytes));
                CUDA_OK(cudaMalloc(&h_v_ptrs_all[l][p], pg_kv_bytes));
                if (sb > 0) {
                    CUDA_OK(cudaMalloc(&h_ks_ptrs_all[l][p], pg_sc_bytes));
                    CUDA_OK(cudaMalloc(&h_vs_ptrs_all[l][p], pg_sc_bytes));
                }
            }
            CUDA_OK(cudaMalloc(&h_d_k_ptrs_layer[l], N_PAGES * sizeof(void*)));
            CUDA_OK(cudaMalloc(&h_d_v_ptrs_layer[l], N_PAGES * sizeof(void*)));
            CUDA_OK(cudaMemcpy(h_d_k_ptrs_layer[l], h_k_ptrs_all[l].data(), N_PAGES * sizeof(void*), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(h_d_v_ptrs_layer[l], h_v_ptrs_all[l].data(), N_PAGES * sizeof(void*), cudaMemcpyHostToDevice));
            if (sb > 0) {
                CUDA_OK(cudaMalloc(&h_d_ks_ptrs_layer[l], N_PAGES * sizeof(half*)));
                CUDA_OK(cudaMalloc(&h_d_vs_ptrs_layer[l], N_PAGES * sizeof(half*)));
                CUDA_OK(cudaMemcpy(h_d_ks_ptrs_layer[l], h_ks_ptrs_all[l].data(), N_PAGES * sizeof(half*), cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(h_d_vs_ptrs_layer[l], h_vs_ptrs_all[l].data(), N_PAGES * sizeof(half*), cudaMemcpyHostToDevice));
            }
        } else {
            CUDA_OK(cudaMalloc(&h_k_tree_layers[l], N_PAGES * pg_kv_bytes));
            CUDA_OK(cudaMalloc(&h_v_tree_layers[l], N_PAGES * pg_kv_bytes));
            if (sb > 0) {
                CUDA_OK(cudaMalloc(&h_ks_tree_layers[l], N_PAGES * pg_sc_bytes));
                CUDA_OK(cudaMalloc(&h_vs_tree_layers[l], N_PAGES * pg_sc_bytes));
            }
        }
    }

    void **d_k_layers = nullptr, **d_v_layers = nullptr;
    half **d_ks_layers = nullptr, **d_vs_layers = nullptr;
    void* const** d_k_ptrs_all = nullptr;
    void* const** d_v_ptrs_all = nullptr;
    half* const** d_ks_ptrs_all = nullptr;
    half* const** d_vs_ptrs_all = nullptr;

    if (use_page_ptrs) {
        CUDA_OK(cudaMalloc(&d_k_ptrs_all, NUM_QSA_LAYERS * sizeof(void**)));
        CUDA_OK(cudaMalloc(&d_v_ptrs_all, NUM_QSA_LAYERS * sizeof(void**)));
        CUDA_OK(cudaMemcpy(d_k_ptrs_all, h_d_k_ptrs_layer.data(), NUM_QSA_LAYERS * sizeof(void**), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_v_ptrs_all, h_d_v_ptrs_layer.data(), NUM_QSA_LAYERS * sizeof(void**), cudaMemcpyHostToDevice));
        if (sb > 0) {
            CUDA_OK(cudaMalloc(&d_ks_ptrs_all, NUM_QSA_LAYERS * sizeof(half**)));
            CUDA_OK(cudaMalloc(&d_vs_ptrs_all, NUM_QSA_LAYERS * sizeof(half**)));
            CUDA_OK(cudaMemcpy(d_ks_ptrs_all, h_d_ks_ptrs_layer.data(), NUM_QSA_LAYERS * sizeof(half**), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_vs_ptrs_all, h_d_vs_ptrs_layer.data(), NUM_QSA_LAYERS * sizeof(half**), cudaMemcpyHostToDevice));
        }
    } else {
        CUDA_OK(cudaMalloc(&d_k_layers, NUM_QSA_LAYERS * sizeof(void*)));
        CUDA_OK(cudaMalloc(&d_v_layers, NUM_QSA_LAYERS * sizeof(void*)));
        CUDA_OK(cudaMemcpy(d_k_layers, h_k_tree_layers.data(), NUM_QSA_LAYERS * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_v_layers, h_v_tree_layers.data(), NUM_QSA_LAYERS * sizeof(void*), cudaMemcpyHostToDevice));
        if (sb > 0) {
            CUDA_OK(cudaMalloc(&d_ks_layers, NUM_QSA_LAYERS * sizeof(half*)));
            CUDA_OK(cudaMalloc(&d_vs_layers, NUM_QSA_LAYERS * sizeof(half*)));
            CUDA_OK(cudaMemcpy(d_ks_layers, h_ks_tree_layers.data(), NUM_QSA_LAYERS * sizeof(half*), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_vs_layers, h_vs_tree_layers.data(), NUM_QSA_LAYERS * sizeof(half*), cudaMemcpyHostToDevice));
        }
    }

    int* d_pt = nullptr;
    CUDA_OK(cudaMalloc(&d_pt, B_SLOTS * PT_STRIDE * sizeof(int)));
    CUDA_OK(cudaMemcpy(d_pt, h_pt, B_SLOTS * PT_STRIDE * sizeof(int), cudaMemcpyHostToDevice));

    std::vector<float> h_qn(ATTN_HEAD_DIM), h_kn(ATTN_HEAD_DIM);
    fill_f32_positive(h_qn, 601 + KV_MODE);
    fill_f32_positive(h_kn, 602 + KV_MODE);
    float *d_qn = nullptr, *d_kn = nullptr;
    CUDA_OK(cudaMalloc(&d_qn, ATTN_HEAD_DIM * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_kn, ATTN_HEAD_DIM * sizeof(float)));
    CUDA_OK(cudaMemcpy(d_qn, h_qn.data(), ATTN_HEAD_DIM * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_kn, h_kn.data(), ATTN_HEAD_DIM * sizeof(float), cudaMemcpyHostToDevice));

    int max_tok = 260;
    __nv_bfloat16 *d_qraw = nullptr, *d_kraw = nullptr, *d_vraw = nullptr, *d_qtmp = nullptr, *d_gtmp = nullptr;
    int *d_pos = nullptr, *d_rope = nullptr, *d_slots = nullptr;
    CUDA_OK(cudaMalloc(&d_qraw,  max_tok * Q_RAW_DIM * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_kraw,  max_tok * KV_DIM    * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_vraw,  max_tok * KV_DIM    * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_qtmp,  max_tok * Q_DIM     * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_gtmp,  max_tok * Q_DIM     * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_pos,   max_tok * sizeof(int)));
    CUDA_OK(cudaMalloc(&d_rope,  max_tok * sizeof(int)));
    CUDA_OK(cudaMalloc(&d_slots, max_tok * sizeof(int)));

    // Populate ALL 10 layers for each slot:
    //   - Identical prefix 0..base_pos[s]-1 into both tree & ref
    //   - Tree tokens (VT=8) into tree KV at pos=base_pos+u, rope_pos=base_pos+depth[u]
    //   - Accepted linear path tokens (n_acc) into ref KV at pos=base_pos+m, rope_pos=base_pos+m
    for (int l = 0; l < NUM_QSA_LAYERS; ++l) {
        for (int s = 0; s < B_SLOTS; ++s) {
            int P = base_pos[s];
            std::vector<__nv_bfloat16> pq(P * Q_RAW_DIM), pk(P * KV_DIM), pv(P * KV_DIM);
            fill_bf16(pq, 7000 + l * 100 + s * 10 + 1);
            fill_bf16(pk, 7000 + l * 100 + s * 10 + 2);
            fill_bf16(pv, 7000 + l * 100 + s * 10 + 3);
            std::vector<int> ppos(P), pslots(P, slot_id_map[s]);
            for (int i = 0; i < P; ++i) ppos[i] = i;

            CUDA_OK(cudaMemcpy(d_qraw,  pq.data(),     pq.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_kraw,  pk.data(),     pk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_vraw,  pv.data(),     pv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_pos,   ppos.data(),   P * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_slots, pslots.data(), P * sizeof(int), cudaMemcpyHostToDevice));

            // Prefix -> tree KV
            k_qsa_qkv_rope_store_kv_iq<<<dim3(P, 20), 256>>>(
                d_qraw, d_kraw, d_vraw, nullptr, d_qn, d_kn, nullptr, nullptr, nullptr,
                d_qtmp, d_gtmp, nullptr, nullptr,
                h_k_tree_layers[l], h_v_tree_layers[l], h_ks_tree_layers[l], h_vs_tree_layers[l],
                nullptr, nullptr, nullptr,
                nullptr, 0, KV_MODE,
                d_pos, nullptr, 0, d_pt, PT_STRIDE, d_slots,
                h_d_k_ptrs_layer[l], h_d_v_ptrs_layer[l], h_d_ks_ptrs_layer[l], h_d_vs_ptrs_layer[l],
                nullptr);
            // Prefix -> ref KV
            k_qsa_qkv_rope_store_kv_iq<<<dim3(P, 20), 256>>>(
                d_qraw, d_kraw, d_vraw, nullptr, d_qn, d_kn, nullptr, nullptr, nullptr,
                d_qtmp, d_gtmp, nullptr, nullptr,
                h_k_ref_layers[l], h_v_ref_layers[l], h_ks_ref_layers[l], h_vs_ref_layers[l],
                nullptr, nullptr, nullptr,
                nullptr, 0, KV_MODE,
                d_pos, nullptr, 0, d_pt, PT_STRIDE, d_slots);

            // Tree tokens (VT=8)
            std::vector<__nv_bfloat16> tq(VT * Q_RAW_DIM), tk(VT * KV_DIM), tv(VT * KV_DIM);
            fill_bf16(tq, 8000 + l * 100 + s * 10 + 1);
            fill_bf16(tk, 8000 + l * 100 + s * 10 + 2);
            fill_bf16(tv, 8000 + l * 100 + s * 10 + 3);
            std::vector<int> tpos(VT), trope(VT), tslots(VT, slot_id_map[s]);
            for (int u = 0; u < VT; ++u) {
                tpos[u]  = P + u;
                trope[u] = P + topos[s].depth[u];
            }
            CUDA_OK(cudaMemcpy(d_qraw,  tq.data(),     tq.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_kraw,  tk.data(),     tk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_vraw,  tv.data(),     tv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_pos,   tpos.data(),   VT * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_rope,  trope.data(),  VT * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_slots, tslots.data(), VT * sizeof(int), cudaMemcpyHostToDevice));

            k_qsa_qkv_rope_store_kv_iq<<<dim3(VT, 20), 256>>>(
                d_qraw, d_kraw, d_vraw, nullptr, d_qn, d_kn, nullptr, nullptr, nullptr,
                d_qtmp, d_gtmp, nullptr, nullptr,
                h_k_tree_layers[l], h_v_tree_layers[l], h_ks_tree_layers[l], h_vs_tree_layers[l],
                nullptr, nullptr, nullptr,
                nullptr, P, KV_MODE,
                d_pos, nullptr, 0, d_pt, PT_STRIDE, d_slots,
                h_d_k_ptrs_layer[l], h_d_v_ptrs_layer[l], h_d_ks_ptrs_layer[l], h_d_vs_ptrs_layer[l],
                d_rope);

            // Linear accepted path -> ref KV
            int na = (int)topos[s].acc_nodes.size();
            std::vector<__nv_bfloat16> aq(na * Q_RAW_DIM), ak(na * KV_DIM), av(na * KV_DIM);
            std::vector<int> apos(na), aslots(na, slot_id_map[s]);
            for (int m = 0; m < na; ++m) {
                int node = topos[s].acc_nodes[m];
                memcpy(&aq[(size_t)m * Q_RAW_DIM], &tq[(size_t)node * Q_RAW_DIM], Q_RAW_DIM * sizeof(__nv_bfloat16));
                memcpy(&ak[(size_t)m * KV_DIM],    &tk[(size_t)node * KV_DIM],    KV_DIM    * sizeof(__nv_bfloat16));
                memcpy(&av[(size_t)m * KV_DIM],    &tv[(size_t)node * KV_DIM],    KV_DIM    * sizeof(__nv_bfloat16));
                apos[m] = P + m;
            }
            CUDA_OK(cudaMemcpy(d_qraw,  aq.data(),     aq.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_kraw,  ak.data(),     ak.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_vraw,  av.data(),     av.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_pos,   apos.data(),   na * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_slots, aslots.data(), na * sizeof(int), cudaMemcpyHostToDevice));

            k_qsa_qkv_rope_store_kv_iq<<<dim3(na, 20), 256>>>(
                d_qraw, d_kraw, d_vraw, nullptr, d_qn, d_kn, nullptr, nullptr, nullptr,
                d_qtmp, d_gtmp, nullptr, nullptr,
                h_k_ref_layers[l], h_v_ref_layers[l], h_ks_ref_layers[l], h_vs_ref_layers[l],
                nullptr, nullptr, nullptr,
                nullptr, P, KV_MODE,
                d_pos, nullptr, 0, d_pt, PT_STRIDE, d_slots);
        }
    }
    CUDA_OK(cudaDeviceSynchronize());

    // Launch k_qsa_kv_tree_compact_batch_iq across ALL 10 QSA layers & B_SLOTS=3
    std::vector<int> h_base(B_SLOTS), h_bslot_ids(B_SLOTS);
    std::vector<int32_t> h_acc(B_SLOTS * VT, 0), h_n_acc(B_SLOTS);
    for (int s = 0; s < B_SLOTS; ++s) {
        h_base[s]      = base_pos[s];
        h_bslot_ids[s] = slot_id_map[s];
        h_n_acc[s]     = (int32_t)topos[s].acc_nodes.size();
        for (size_t m = 0; m < topos[s].acc_nodes.size(); ++m) {
            h_acc[s * VT + m] = (int32_t)topos[s].acc_nodes[m];
        }
    }

    int *d_base = nullptr, *d_bslot_ids = nullptr;
    int32_t *d_acc = nullptr, *d_n_acc = nullptr;
    CUDA_OK(cudaMalloc(&d_base,      B_SLOTS * sizeof(int)));
    CUDA_OK(cudaMalloc(&d_bslot_ids, B_SLOTS * sizeof(int)));
    CUDA_OK(cudaMalloc(&d_acc,       B_SLOTS * VT * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_n_acc,     B_SLOTS * sizeof(int32_t)));
    CUDA_OK(cudaMemcpy(d_base,      h_base.data(),      B_SLOTS * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_bslot_ids, h_bslot_ids.data(), B_SLOTS * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_acc,       h_acc.data(),       B_SLOTS * VT * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_n_acc,     h_n_acc.data(),     B_SLOTS * sizeof(int32_t), cudaMemcpyHostToDevice));

    k_qsa_kv_tree_compact_batch_iq<<<dim3(B_SLOTS, NUM_QSA_LAYERS), 128>>>(
        d_k_layers, d_v_layers, d_ks_layers, d_vs_layers,
        d_base, d_acc, d_n_acc, VT, KV_MODE,
        d_pt, PT_STRIDE, d_bslot_ids, nullptr,
        d_k_ptrs_all, d_v_ptrs_all, d_ks_ptrs_all, d_vs_ptrs_all);
    CUDA_OK(cudaDeviceSynchronize());

    // Byte-by-byte verification across ALL 10 layers and ALL tokens [0 .. base_pos[s] + n_acc[s] - 1]
    std::vector<void*> empty_vp;
    std::vector<half*> empty_hp;
    for (int s = 0; s < B_SLOTS; ++s) {
        int sid = slot_id_map[s];
        std::vector<int> slot_pt = {h_pt[sid * PT_STRIDE + 0], h_pt[sid * PT_STRIDE + 1]};
        int total_len = base_pos[s] + (int)topos[s].acc_nodes.size();
        size_t k_diffs = 0, v_diffs = 0, ks_diffs = 0, vs_diffs = 0;

        for (int l = 0; l < NUM_QSA_LAYERS; ++l) {
            for (int pos = 0; pos < total_len; ++pos) {
                std::vector<uint8_t> kt, vt_b, kst, vst, kr, vr, ksr, vsr;
                download_paged_token_kv(KV_MODE,
                                        h_k_tree_layers[l], h_v_tree_layers[l],
                                        h_ks_tree_layers[l], h_vs_tree_layers[l],
                                        h_k_ptrs_all[l], h_v_ptrs_all[l],
                                        h_ks_ptrs_all[l], h_vs_ptrs_all[l],
                                        use_page_ptrs, slot_pt, pos,
                                        kt, vt_b, kst, vst);
                download_paged_token_kv(KV_MODE,
                                        h_k_ref_layers[l], h_v_ref_layers[l],
                                        h_ks_ref_layers[l], h_vs_ref_layers[l],
                                        empty_vp, empty_vp, empty_hp, empty_hp,
                                        false, slot_pt, pos,
                                        kr, vr, ksr, vsr);
                k_diffs += compare_bytes(kt.data(), kr.data(), kt.size());
                v_diffs += compare_bytes(vt_b.data(), vr.data(), vt_b.size());
                if (sb > 0) {
                    ks_diffs += compare_bytes(kst.data(), ksr.data(), kst.size());
                    vs_diffs += compare_bytes(vst.data(), vsr.data(), vst.size());
                }
            }
        }
        size_t tot_diffs = k_diffs + v_diffs + ks_diffs + vs_diffs;
        char label[128];
        snprintf(label, sizeof(label), "S4 compact kv=%d(%s) %s 10L slot=%d(%-9s base=%3d n_acc=%d)",
                 KV_MODE, KV_MODE == 0 ? "BF16" : "FP4 ",
                 use_page_ptrs ? "tiered" : "paged ",
                 s, topos[s].name, base_pos[s], (int)topos[s].acc_nodes.size());
        tc.record(label, tot_diffs == 0, tot_diffs, 0.0f, false);
    }

    // Cleanup
    for (int l = 0; l < NUM_QSA_LAYERS; ++l) {
        CUDA_OK(cudaFree(h_k_ref_layers[l])); CUDA_OK(cudaFree(h_v_ref_layers[l]));
        if (sb > 0) { CUDA_OK(cudaFree(h_ks_ref_layers[l])); CUDA_OK(cudaFree(h_vs_ref_layers[l])); }
        if (use_page_ptrs) {
            for (int p = 0; p < N_PAGES; ++p) {
                CUDA_OK(cudaFree(h_k_ptrs_all[l][p])); CUDA_OK(cudaFree(h_v_ptrs_all[l][p]));
                if (sb > 0) { CUDA_OK(cudaFree(h_ks_ptrs_all[l][p])); CUDA_OK(cudaFree(h_vs_ptrs_all[l][p])); }
            }
            CUDA_OK(cudaFree(h_d_k_ptrs_layer[l])); CUDA_OK(cudaFree(h_d_v_ptrs_layer[l]));
            if (sb > 0) { CUDA_OK(cudaFree(h_d_ks_ptrs_layer[l])); CUDA_OK(cudaFree(h_d_vs_ptrs_layer[l])); }
        } else {
            CUDA_OK(cudaFree(h_k_tree_layers[l])); CUDA_OK(cudaFree(h_v_tree_layers[l]));
            if (sb > 0) { CUDA_OK(cudaFree(h_ks_tree_layers[l])); CUDA_OK(cudaFree(h_vs_tree_layers[l])); }
        }
    }
    if (d_k_layers) CUDA_OK(cudaFree(d_k_layers));
    if (d_v_layers) CUDA_OK(cudaFree(d_v_layers));
    if (d_ks_layers) CUDA_OK(cudaFree(d_ks_layers));
    if (d_vs_layers) CUDA_OK(cudaFree(d_vs_layers));
    if (d_k_ptrs_all) CUDA_OK(cudaFree(d_k_ptrs_all));
    if (d_v_ptrs_all) CUDA_OK(cudaFree(d_v_ptrs_all));
    if (d_ks_ptrs_all) CUDA_OK(cudaFree(d_ks_ptrs_all));
    if (d_vs_ptrs_all) CUDA_OK(cudaFree(d_vs_ptrs_all));
    CUDA_OK(cudaFree(d_pt));
    CUDA_OK(cudaFree(d_qn)); CUDA_OK(cudaFree(d_kn));
    CUDA_OK(cudaFree(d_qraw)); CUDA_OK(cudaFree(d_kraw)); CUDA_OK(cudaFree(d_vraw));
    CUDA_OK(cudaFree(d_qtmp)); CUDA_OK(cudaFree(d_gtmp));
    CUDA_OK(cudaFree(d_pos)); CUDA_OK(cudaFree(d_rope)); CUDA_OK(cudaFree(d_slots));
    CUDA_OK(cudaFree(d_base)); CUDA_OK(cudaFree(d_bslot_ids));
    CUDA_OK(cudaFree(d_acc)); CUDA_OK(cudaFree(d_n_acc));
}

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, dev));
    printf("Device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    auto topos = get_topologies();
    TestCounters tc{};

    // Suite 1: k_qsa_qkv_rope_store_kv_iq
    run_suite1_rope_store(topos, tc);

    // Suite 2: k_qsa_splitkv_gqa8_qt_iq<KV_MODE, 4>
    printf("\n=== Suite 2: k_qsa_splitkv_gqa8_qt_iq<KV_MODE, 4> (multi-slot, paged & tiered KV) ===\n");
    run_suite2_qt_mode<0>(topos, false, tc);
    run_suite2_qt_mode<3>(topos, false, tc);
    run_suite2_qt_mode<0>(topos, true,  tc);
    run_suite2_qt_mode<3>(topos, true,  tc);

    // Suite 3: k_qsa_splitkv_gqa8_iq<KV_MODE>
    printf("\n=== Suite 3: k_qsa_splitkv_gqa8_iq<KV_MODE> (single-slot, unpaged & paged KV) ===\n");
    run_suite3_single_mode<0>(topos, false, tc);
    run_suite3_single_mode<3>(topos, false, tc);
    run_suite3_single_mode<0>(topos, true,  tc);
    run_suite3_single_mode<3>(topos, true,  tc);

    // Suite 4: k_qsa_kv_tree_compact_batch_iq
    printf("\n=== Suite 4: k_qsa_kv_tree_compact_batch_iq (10 QSA layers, cross-256 boundary) ===\n");
    run_suite4_compact_mode<0>(topos, false, tc);
    run_suite4_compact_mode<3>(topos, false, tc);
    run_suite4_compact_mode<0>(topos, true,  tc);
    run_suite4_compact_mode<3>(topos, true,  tc);

    printf("\n================================================================================\n");
    printf("SUMMARY: passed=%d failed=%d total=%d\n", tc.passed, tc.failed, tc.passed + tc.failed);
    printf("  Exact checks (n_splits=1, RoPE+Store, Compact): total_bit_or_byte_diffs=%zu max_abs=%.3e\n",
           tc.global_byte_diffs, tc.global_max_abs_exact);
    printf("  Multi-split checks (n_splits=4):                max_abs=%.3e\n",
           tc.global_max_abs_split4);
    printf("================================================================================\n");

    return (tc.failed == 0) ? 0 : 1;
}
