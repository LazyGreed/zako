// Standalone verification for the QSA dispatch preparation.
// Build & Run:
//   nvcc -O2 -std=c++17 -arch=sm_86 -I engines/zako/csrc/core \
//       tests/test_qsa_dispatch.cu -o /tmp/test_qsa_dispatch && /tmp/test_qsa_dispatch
//
// Covers the M1b acceptance separately:
//   1. Nonzero-base FP4 Tensor Core GQA (k_qsa_gqa8_f16tc_iq<3>) against slot zero
//      at batches 8/16/32 with the FP4 split counts 4/2/1, dense and sparse top-k.
//      The KV cache holds identical bytes at slot 0 and the nonzero slot, so a
//      correct base offset is bit-identical; an off-by-one base must differ.
//   2. Sparse group offsets (union mark/remap/gather) with a nonzero group offset,
//      a slot-local group bound smaller than max_groups, and the legacy score
//      stride. Selected groups are checked against a host reference.
//   3. Negative cases: paged sparse dispatch and top-k aliasing with the score or
//      staging buffers are rejected by qsa_sparse_plan instead of dispatched.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#define ZAKO_QSA_SLOT_VIEWS_ONLY
#include "../engines/zako/csrc/core/engine_iq_state.cuh"
#define ZAKO_QSA_PROFILE_STANDALONE
#include "../engines/zako/csrc/core/engine_iq_forward.cuh"
#include "kernels_iq_sm86.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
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

template <typename T>
static T* dev_alloc(size_t n) {
    T* p = nullptr;
    CUDA_OK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

static void upload(void* dst, const void* src, size_t bytes) {
    CUDA_OK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
}

static void download(void* dst, const void* src, size_t bytes) {
    CUDA_OK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}

static bool has_cuda_device() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        cudaGetLastError();
        return false;
    }
    return true;
}

// --- 1. Nonzero-base FP4 Tensor Core GQA against slot zero -------------------
static void test_fp4_gqa_nonzero_base() {
    constexpr int Q_HEADS   = ATTN_Q_HEADS;          // 16
    constexpr int KV_HEADS  = ATTN_KV_HEADS;         // 2
    constexpr int HEAD_DIM  = ATTN_HEAD_DIM;         // 256
    constexpr int SLOT_TOK  = 64;                    // tokens per slot window
    constexpr int SLOTS     = 3;
    constexpr int BASE_POS  = 16;
    constexpr int MAX_B     = 32;
    constexpr int MAX_SPLIT = 4;

    const size_t kv_bytes   = (size_t)SLOTS * SLOT_TOK * KV_HEADS * 128; // FP4: 128 B/head
    const size_t scale_cnt  = (size_t)SLOTS * SLOT_TOK * KV_HEADS * 8;

    std::mt19937 rng(0x5a17u);
    std::vector<uint8_t> h_k(kv_bytes), h_v(kv_bytes);
    for (auto& b : h_k) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_v) b = (uint8_t)(rng() & 0xFF);
    std::vector<half> h_ks(scale_cnt), h_vs(scale_cnt);
    for (size_t i = 0; i < scale_cnt; ++i) {
        h_ks[i] = __float2half(0.25f + 0.125f * (float)(i % 7));
        h_vs[i] = __float2half(0.5f + 0.25f * (float)(i % 5));
    }
    // Slot 0 and slot 1 hold identical bytes/scales: only the base offset differs.
    const size_t slot_kv = (size_t)SLOT_TOK * KV_HEADS * 128;
    const size_t slot_sc = (size_t)SLOT_TOK * KV_HEADS * 8;
    std::memcpy(&h_k[slot_kv], &h_k[0], slot_kv);
    std::memcpy(&h_v[slot_kv], &h_v[0], slot_kv);
    std::memcpy(&h_ks[slot_sc], &h_ks[0], slot_sc * sizeof(half));
    std::memcpy(&h_vs[slot_sc], &h_vs[0], slot_sc * sizeof(half));

    uint8_t *d_k = dev_alloc<uint8_t>(kv_bytes), *d_v = dev_alloc<uint8_t>(kv_bytes);
    half *d_ks = dev_alloc<half>(scale_cnt), *d_vs = dev_alloc<half>(scale_cnt);
    upload(d_k, h_k.data(), kv_bytes);
    upload(d_v, h_v.data(), kv_bytes);
    upload(d_ks, h_ks.data(), scale_cnt * sizeof(half));
    upload(d_vs, h_vs.data(), scale_cnt * sizeof(half));

    std::vector<__nv_bfloat16> h_q((size_t)MAX_B * Q_HEADS * HEAD_DIM);
    for (auto& q : h_q) q = __float2bfloat16((float)((int)(rng() % 2001) - 1000) / 1000.0f);
    __nv_bfloat16* d_q = dev_alloc<__nv_bfloat16>(h_q.size());
    upload(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16));

    float* d_o = dev_alloc<float>((size_t)MAX_B * Q_HEADS * MAX_SPLIT * HEAD_DIM);
    float* d_m = dev_alloc<float>((size_t)MAX_B * Q_HEADS * MAX_SPLIT);
    float* d_l = dev_alloc<float>((size_t)MAX_B * Q_HEADS * MAX_SPLIT);
    int* d_topk = dev_alloc<int>((size_t)MAX_B * 512);

    std::vector<int> h_topk((size_t)MAX_B * 512);
    for (int b = 0; b < MAX_B; ++b)
        for (int j = 0; j < 512; ++j) h_topk[(size_t)b * 512 + j] = (j * 7 + b * 3) % 4;
    upload(d_topk, h_topk.data(), h_topk.size() * sizeof(int));

    std::vector<float> ref_o, ref_m, ref_l, got_o, got_m, got_l;
    for (int B : {8, 16, 32}) {
        const int ns = qsa_fp4_splits(B);
        const size_t o_cnt = (size_t)B * Q_HEADS * ns * HEAD_DIM;
        const size_t ml_cnt = (size_t)B * Q_HEADS * ns;
        for (int sparse = 0; sparse < 2; ++sparse) {
            const int* topk = sparse ? d_topk : nullptr;
            auto launch = [&](int slot) {
                CUDA_OK(cudaMemset(d_o, 0, o_cnt * sizeof(float)));
                CUDA_OK(cudaMemset(d_m, 0, ml_cnt * sizeof(float)));
                CUDA_OK(cudaMemset(d_l, 0, ml_cnt * sizeof(float)));
                k_qsa_gqa8_f16tc_iq<3><<<dim3(B, 2, ns), 128>>>(
                    d_q,
                    d_k + (size_t)slot * slot_kv, d_v + (size_t)slot * slot_kv,
                    d_ks + (size_t)slot * slot_sc, d_vs + (size_t)slot * slot_sc,
                    topk, d_o, d_m, d_l, nullptr, BASE_POS, ns, nullptr,
                    d_k + (size_t)slot * slot_kv, d_v + (size_t)slot * slot_kv,
                    d_ks + (size_t)slot * slot_sc, d_vs + (size_t)slot * slot_sc,
                    nullptr, 0, 0);
                CUDA_OK(cudaDeviceSynchronize());
            };
            auto collect = [&](std::vector<float>& o, std::vector<float>& m, std::vector<float>& l) {
                o.resize(o_cnt); m.resize(ml_cnt); l.resize(ml_cnt);
                download(o.data(), d_o, o_cnt * sizeof(float));
                download(m.data(), d_m, ml_cnt * sizeof(float));
                download(l.data(), d_l, ml_cnt * sizeof(float));
            };
            launch(0);
            collect(ref_o, ref_m, ref_l);
            launch(1); // nonzero base
            collect(got_o, got_m, got_l);
            char label[160];
            snprintf(label, sizeof(label), "FP4 TC GQA slot parity B=%d splits=%d sparse=%d O", B, ns, sparse);
            expect(std::memcmp(ref_o.data(), got_o.data(), o_cnt * sizeof(float)) == 0, label);
            snprintf(label, sizeof(label), "FP4 TC GQA slot parity B=%d splits=%d sparse=%d m", B, ns, sparse);
            expect(std::memcmp(ref_m.data(), got_m.data(), ml_cnt * sizeof(float)) == 0, label);
            snprintf(label, sizeof(label), "FP4 TC GQA slot parity B=%d splits=%d sparse=%d l", B, ns, sparse);
            expect(std::memcmp(ref_l.data(), got_l.data(), ml_cnt * sizeof(float)) == 0, label);

            // Negative control: one-token-shifted base must not match, so the
            // parity check above is sensitive to the base offset.
            CUDA_OK(cudaMemset(d_o, 0, o_cnt * sizeof(float)));
            k_qsa_gqa8_f16tc_iq<3><<<dim3(B, 2, ns), 128>>>(
                d_q,
                d_k + slot_kv + KV_HEADS * 128, d_v + slot_kv + KV_HEADS * 128,
                d_ks + slot_sc + KV_HEADS * 8, d_vs + slot_sc + KV_HEADS * 8,
                topk, d_o, d_m, d_l, nullptr, BASE_POS, ns, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0);
            CUDA_OK(cudaDeviceSynchronize());
            collect(got_o, got_m, got_l);
            snprintf(label, sizeof(label), "FP4 TC GQA detects shifted base B=%d splits=%d sparse=%d", B, ns, sparse);
            expect(std::memcmp(ref_o.data(), got_o.data(), o_cnt * sizeof(float)) != 0, label);
        }
    }

    CUDA_OK(cudaFree(d_k)); CUDA_OK(cudaFree(d_v));
    CUDA_OK(cudaFree(d_ks)); CUDA_OK(cudaFree(d_vs));
    CUDA_OK(cudaFree(d_q)); CUDA_OK(cudaFree(d_o));
    CUDA_OK(cudaFree(d_m)); CUDA_OK(cudaFree(d_l));
    CUDA_OK(cudaFree(d_topk));
}

// --- 2. Sparse group offsets, slot-local bound, legacy score stride ----------
static void test_sparse_group_offsets() {
    constexpr int MG      = 128;
    constexpr int B       = 32;
    constexpr int BASE    = 64;
    constexpr int OFF     = 37; // nonzero group offset
    constexpr int NGRP    = 20;
    constexpr int SLOT_G  = 40; // slot-local bound, smaller than MG

    std::mt19937 rng(0xbeefu);
    std::vector<int> h_topk((size_t)B * 512);
    for (int b = 0; b < B; ++b)
        for (int j = 0; j < 512; ++j)
            h_topk[(size_t)b * 512 + j] = OFF + (int)(rng() % NGRP);

    int* d_topk = dev_alloc<int>(h_topk.size());
    int* d_gmap = dev_alloc<int>(MG);
    int* d_glist = dev_alloc<int>(MG);
    int* d_num_u = dev_alloc<int>(1);
    int* d_remap = dev_alloc<int>(h_topk.size());
    upload(d_topk, h_topk.data(), h_topk.size() * sizeof(int));

    for (int bound : {SLOT_G, MG}) {
        std::vector<int> init(MG, -1), zero(1, 0);
        upload(d_gmap, init.data(), MG * sizeof(int));
        upload(d_num_u, zero.data(), sizeof(int));
        k_qsa_union_mark_iq<<<B, 256>>>(d_topk, d_gmap, d_glist, d_num_u, nullptr, BASE, bound);
        k_qsa_union_remap_iq<<<B, 256>>>(d_topk, d_gmap, d_remap, nullptr, BASE, bound);
        CUDA_OK(cudaDeviceSynchronize());

        int num_u = 0;
        std::vector<int> h_gmap(MG), h_glist(MG), h_remap(h_topk.size());
        download(&num_u, d_num_u, sizeof(int));
        download(h_gmap.data(), d_gmap, MG * sizeof(int));
        download(h_glist.data(), d_glist, MG * sizeof(int));
        download(h_remap.data(), d_remap, h_topk.size() * sizeof(int));

        // Host reference: only the first min((BASE+q+1)>>2, 512) entries of each
        // row are considered; groups outside [0, bound) are rejected.
        std::set<int> selected;
        for (int q = 0; q < B; ++q) {
            const int n_grp = std::min((BASE + q + 1) >> 2, 512);
            for (int j = 0; j < n_grp; ++j) {
                int g = h_topk[(size_t)q * 512 + j];
                if (g >= 0 && g < bound) selected.insert(g);
            }
        }
        expect(num_u == (int)selected.size(), "union mark counts selected groups");
        expect(std::set<int>(h_glist.begin(), h_glist.begin() + num_u) == selected,
               "union list holds exactly the selected groups");
        for (int q = 0; q < B; ++q) {
            const int n_grp = std::min((BASE + q + 1) >> 2, 512);
            for (int j = 0; j < 512; ++j) {
                int g = (j < n_grp) ? h_topk[(size_t)q * 512 + j] : -1;
                int want = (g >= 0 && g < bound) ? h_gmap[g] : -1;
                if (h_remap[(size_t)q * 512 + j] != want) {
                    char label[160];
                    snprintf(label, sizeof(label), "remap q=%d j=%d bound=%d", q, j, bound);
                    expect(false, label);
                    q = B; // one report per configuration
                    break;
                }
            }
        }
        for (int g = 0; g < MG; ++g) {
            if (selected.count(g) == 0) {
                char label[120];
                snprintf(label, sizeof(label), "unselected group %d untouched (bound=%d)", g, bound);
                expect(h_gmap[g] == -1, label);
            } else {
                expect(h_gmap[g] >= 0 && h_gmap[g] < num_u, "selected group maps into the union list");
            }
        }
        // The two bounds must actually differ for this fixture.
        if (bound == SLOT_G) expect(num_u < NGRP, "slot-local bound drops out-of-window groups");
    }

    // 3. Gather staged KV for the selected groups and match the source bytes.
    {
        std::vector<int> init(MG, -1), zero(1, 0);
        upload(d_gmap, init.data(), MG * sizeof(int));
        upload(d_num_u, zero.data(), sizeof(int));
        k_qsa_union_mark_iq<<<B, 256>>>(d_topk, d_gmap, d_glist, d_num_u, nullptr, BASE, MG);
        CUDA_OK(cudaDeviceSynchronize());
        int num_u = 0;
        download(&num_u, d_num_u, sizeof(int));
        std::vector<int> h_glist(MG);
        download(h_glist.data(), d_glist, MG * sizeof(int));

        // One group stages 4 tokens x 2 heads: 64 uint4 of KV and 8 uint4 of scales.
        // Two source slot windows with different bytes: gathering from slot 1
        // must never return slot 0 data.
        std::vector<uint8_t> sk0((size_t)MG * 1024), sv0((size_t)MG * 1024);
        std::vector<half> sks0((size_t)MG * 64), svs0((size_t)MG * 64);
        for (size_t i = 0; i < sk0.size(); ++i) { sk0[i] = (uint8_t)(i * 13 + 7); sv0[i] = (uint8_t)(i * 29 + 3); }
        for (size_t i = 0; i < sks0.size(); ++i) { sks0[i] = __float2half((float)i * 0.5f); svs0[i] = __float2half((float)i * 0.25f); }
        std::vector<uint8_t> sk1(sk0), sv1(sv0);
        std::vector<half> sks1(sks0), svs1(svs0);
        for (auto& x : sk1) x = (uint8_t)(x ^ 0xA5);
        for (auto& x : sv1) x = (uint8_t)(x ^ 0x5A);
        for (size_t i = 0; i < sks1.size(); ++i) { sks1[i] = __float2half((float)i * 0.75f + 1.0f); svs1[i] = __float2half((float)i * 0.125f + 2.0f); }
        const size_t slot_k = sk0.size(), slot_v = sv0.size(), slot_ks = sks0.size(), slot_vs = svs0.size();
        uint8_t *dk = dev_alloc<uint8_t>(2 * slot_k), *dv = dev_alloc<uint8_t>(2 * slot_v);
        half *dks = dev_alloc<half>(2 * slot_ks), *dvs = dev_alloc<half>(2 * slot_vs);
        uint8_t *ok = dev_alloc<uint8_t>(slot_k), *ov = dev_alloc<uint8_t>(slot_v);
        half *oks = dev_alloc<half>(slot_ks), *ovs = dev_alloc<half>(slot_vs);
        upload(dk, sk0.data(), slot_k); upload(dk + slot_k, sk1.data(), slot_k);
        upload(dv, sv0.data(), slot_v); upload(dv + slot_v, sv1.data(), slot_v);
        upload(dks, sks0.data(), slot_ks * sizeof(half)); upload(dks + slot_ks, sks1.data(), slot_ks * sizeof(half));
        upload(dvs, svs0.data(), slot_vs * sizeof(half)); upload(dvs + slot_vs, svs1.data(), slot_vs * sizeof(half));
        for (int slot = 0; slot < 2; ++slot) {
            k_qsa_gather_kv_int4_iq<<<80, 256>>>(dk + (size_t)slot * slot_k, dv + (size_t)slot * slot_v,
                                               dks + (size_t)slot * slot_ks, dvs + (size_t)slot * slot_vs,
                                               ok, ov, oks, ovs, d_glist, d_num_u);
            CUDA_OK(cudaDeviceSynchronize());
            std::vector<uint8_t> hok(slot_k), hov(slot_v);
            std::vector<half> hoks(slot_ks), hovs(slot_vs);
            download(hok.data(), ok, slot_k); download(hov.data(), ov, slot_v);
            download(hoks.data(), oks, slot_ks * sizeof(half)); download(hovs.data(), ovs, slot_vs * sizeof(half));
            const std::vector<uint8_t>& want_k = (slot == 0) ? sk0 : sk1;
            const std::vector<uint8_t>& want_v = (slot == 0) ? sv0 : sv1;
            const std::vector<half>& want_ks = (slot == 0) ? sks0 : sks1;
            const std::vector<half>& want_vs = (slot == 0) ? svs0 : svs1;
            for (int u = 0; u < num_u; ++u) {
                const int g = h_glist[u];
                expect(std::memcmp(&hok[(size_t)u * 1024], &want_k[(size_t)g * 1024], 1024) == 0, "gather K bytes match source slot group");
                expect(std::memcmp(&hov[(size_t)u * 1024], &want_v[(size_t)g * 1024], 1024) == 0, "gather V bytes match source slot group");
                expect(std::memcmp(&hoks[(size_t)u * 64], &want_ks[(size_t)g * 64], 64 * sizeof(half)) == 0, "gather K scales match source slot");
                expect(std::memcmp(&hovs[(size_t)u * 64], &want_vs[(size_t)g * 64], 64 * sizeof(half)) == 0, "gather V scales match source slot");
            }
        }
        CUDA_OK(cudaFree(dk)); CUDA_OK(cudaFree(dv));
        CUDA_OK(cudaFree(dks)); CUDA_OK(cudaFree(dvs));
        CUDA_OK(cudaFree(ok)); CUDA_OK(cudaFree(ov));
        CUDA_OK(cudaFree(oks)); CUDA_OK(cudaFree(ovs));
    }

    CUDA_OK(cudaFree(d_topk)); CUDA_OK(cudaFree(d_gmap));
    CUDA_OK(cudaFree(d_glist)); CUDA_OK(cudaFree(d_num_u));
    CUDA_OK(cudaFree(d_remap));
}

// --- Host-side dispatch preparation -----------------------------------------
static void test_dispatch_plan() {
    expect(qsa_fp4_splits(1) == 4 && qsa_fp4_splits(8) == 4, "FP4 splits at batch 1/8");
    expect(qsa_fp4_splits(16) == 2, "FP4 splits at batch 16");
    expect(qsa_fp4_splits(32) == 1 && qsa_fp4_splits(64) == 1, "FP4 splits at batch 32/64");

    // Request 1 of layer 1 gets a slot-local window: ceil(128/4) = 32 groups.
    QsaSlotConfig cfg;
    cfg.groups = 128; cfg.slots = 4; cfg.verify_tokens = 8; cfg.layers = 2;
    QsaSlotLayout layout;
    expect(qsa_slot_layout(cfg, &layout), "slot layout");
    alignas(256) uint8_t arena[1 << 17];
    expect(layout.total_bytes <= sizeof(arena), "arena fits");
    QsaSlotView v0, v1;
    expect(qsa_slot_view(arena, sizeof(arena), cfg, 1, 0, &v0), "view layer 1 request 0");
    expect(qsa_slot_view(arena, sizeof(arena), cfg, 1, 1, &v1), "view layer 1 request 1");
    expect(v0.groups == 128 && v1.groups == 32, "request 0 keeps max_groups, request 1 is local");
    QsaSlotView v0s1, v1s0;
    expect(qsa_slot_view(arena, sizeof(arena), cfg, 0, 1, &v0s1), "view layer 0 request 1");
    expect(qsa_slot_view(arena, sizeof(arena), cfg, 1, 0, &v1s0), "view layer 1 request 0");
    expect(v0s1.k_grp != v1.k_grp && v0s1.k_grp != v1s0.k_grp, "layer and request both select the arena window");

    // Slot resolution from the bound KV base: exact boundaries, opt-in, no paging.
    int slot = -1;
    expect(qsa_slot_from_kv_base(true, 0, 4096, 4, 16384, false, &slot) && slot == 0, "zero base resolves slot 0");
    expect(qsa_slot_from_kv_base(true, 8192, 4096, 4, 16384, false, &slot) && slot == 2, "exact boundary resolves slot 2");
    expect(!qsa_slot_from_kv_base(false, 8192, 4096, 4, 16384, false, &slot), "nonzero slot requires opt-in");
    expect(!qsa_slot_from_kv_base(true, 8193, 4096, 4, 16384, false, &slot), "reject unaligned KV base");
    expect(!qsa_slot_from_kv_base(true, 16384, 4096, 4, 16384, false, &slot), "reject slot past max_slots");
    expect(!qsa_slot_from_kv_base(true, 12288, 4096, 4, 12288, false, &slot), "reject slot past KV allocation");
    expect(!qsa_slot_from_kv_base(true, 8192, 4096, 1, 16384, false, &slot), "reject single-slot engine");
    expect(!qsa_slot_from_kv_base(true, 0, 4096, 4, 16384, true, &slot), "reject paged KV");

    int scores[128] = {}, topk[128] = {}, gmap[128] = {}, glist[128] = {};
    QsaSparsePlan p = qsa_sparse_plan(true, true, false, (int)v1.groups, 128, topk, scores, gmap, glist);
    expect(p.sparse && p.topk == topk, "contiguous nonzero sparse is prepared");
    expect(p.group_bound == 32, "union bound follows the slot-local view");
    expect(p.score_stride == 128, "scores keep the legacy max_groups stride");

    expect(!qsa_sparse_plan(true, true, true, 32, 128, topk, scores, gmap, glist).sparse,
           "reject paged sparse dispatch");
    expect(!qsa_sparse_plan(true, true, false, 32, 128, topk, topk, gmap, glist).sparse,
           "reject topk aliased with scores");
    expect(!qsa_sparse_plan(true, true, false, 32, 128, topk, scores, topk, glist).sparse,
           "reject topk aliased with gmap");
    expect(!qsa_sparse_plan(true, true, false, 32, 128, topk, scores, gmap, topk).sparse,
           "reject topk aliased with glist");
    expect(!qsa_sparse_plan(true, true, false, 0, 128, topk, scores, gmap, glist).sparse,
           "reject empty slot window");
    expect(!qsa_sparse_plan(true, true, false, 129, 128, topk, scores, gmap, glist).sparse,
           "reject window larger than max_groups");
    expect(!qsa_sparse_plan(false, true, false, 32, 128, topk, scores, gmap, glist).sparse,
           "reject inactive indexer");
    expect(!qsa_sparse_plan(true, false, false, 32, 128, topk, scores, gmap, glist).sparse,
           "reject dense dispatch");
}

int main() {
    test_dispatch_plan();
    if (!has_cuda_device()) {
        printf("SKIP: no CUDA device; host dispatch checks only\n");
    } else {
        test_fp4_gqa_nonzero_base();
        test_sparse_group_offsets();
    }
    if (g_failures) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    printf("PASS: QSA dispatch preparation\n");
    return 0;
}
