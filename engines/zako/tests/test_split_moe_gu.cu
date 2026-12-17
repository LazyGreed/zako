#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

#include "model_format_iq.hpp"
#include "kernels_iq_sm86.cuh"

using namespace q4iq;

#define CHECK_CUDA(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

#define CHECK_TRUE(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        std::exit(1); \
    } \
} while (0)

namespace {

static inline void get_scale_min_k4_host(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)   | ((q[j - 0] >> 6) << 4);
    }
}

static void dequant_q4_K_row(const block_q4_K* blks, int n_blks, float* out) {
    for (int b = 0; b < n_blks; ++b) {
        const block_q4_K& blk = blks[b];
        float d    = __half2float(blk.dm.x);
        float dmin = __half2float(blk.dm.y);
        const uint8_t* q = blk.qs;
        float* y = out + b * QK_K;
        int is = 0;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4_host(is + 0, blk.scales, sc, m);
            float d1 = d * sc, m1 = dmin * m;
            get_scale_min_k4_host(is + 1, blk.scales, sc, m);
            float d2 = d * sc, m2 = dmin * m;
            for (int l = 0; l < 32; ++l) y[j + l]      = d1 * (q[l] & 0x0F) - m1;
            for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * (q[l] >> 4)   - m2;
            q += 32;
            is += 2;
        }
    }
}

static void dequant_q5_K_row(const block_q5_K* blks, int n_blks, float* out) {
    for (int b = 0; b < n_blks; ++b) {
        const block_q5_K& blk = blks[b];
        float d    = __half2float(blk.dm.x);
        float dmin = __half2float(blk.dm.y);
        const uint8_t* ql = blk.qs;
        const uint8_t* qh = blk.qh;
        float* y = out + b * QK_K;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4_host(is + 0, blk.scales, sc, m);
            float d1 = d * sc, m1 = dmin * m;
            get_scale_min_k4_host(is + 1, blk.scales, sc, m);
            float d2 = d * sc, m2 = dmin * m;
            for (int l = 0; l < 32; ++l) {
                int v1 = (ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0);
                int v2 = (ql[l] >> 4)   + ((qh[l] & u2) ? 16 : 0);
                y[j + l]      = d1 * v1 - m1;
                y[j + 32 + l] = d2 * v2 - m2;
            }
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

static inline uint32_t xorshift32(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static void fill_synthetic_q4_K(block_q4_K* blks, int n_blks, uint32_t& rng) {
    for (int b = 0; b < n_blks; ++b) {
        float d    = 0.0008f + 0.0004f * ((xorshift32(rng) & 7u) / 7.0f);
        float dmin = 0.0005f + 0.0003f * ((xorshift32(rng) & 7u) / 7.0f);
        blks[b].dm = __floats2half2_rn(d, dmin);
        for (int i = 0; i < K_SCALE_SIZE; ++i) {
            blks[b].scales[i] = (uint8_t)(xorshift32(rng) & 0x3Fu);
        }
        for (int i = 0; i < QK_K / 2; ++i) {
            blks[b].qs[i] = (uint8_t)(xorshift32(rng) & 0xFFu);
        }
    }
}

static void fill_synthetic_q5_K(block_q5_K* blks, int n_blks, uint32_t& rng) {
    for (int b = 0; b < n_blks; ++b) {
        float d    = 0.0004f + 0.0003f * ((xorshift32(rng) & 7u) / 7.0f);
        float dmin = 0.0003f + 0.0002f * ((xorshift32(rng) & 7u) / 7.0f);
        blks[b].dm = __floats2half2_rn(d, dmin);
        for (int i = 0; i < K_SCALE_SIZE; ++i) {
            blks[b].scales[i] = (uint8_t)(xorshift32(rng) & 0x3Fu);
        }
        for (int i = 0; i < QK_K / 8; ++i) {
            blks[b].qh[i] = (uint8_t)(xorshift32(rng) & 0xFFu);
        }
        for (int i = 0; i < QK_K / 2; ++i) {
            blks[b].qs[i] = (uint8_t)(xorshift32(rng) & 0xFFu);
        }
    }
}

static void fill_synthetic_q8_1(block_q8_1* blks, int n_blks, float* out_f32, uint32_t& rng) {
    for (int b = 0; b < n_blks; ++b) {
        float d = 0.00390625f; // exact 2^-8 in fp16
        int sum = 0;
        for (int i = 0; i < QK8_1; ++i) {
            int v = (int)(xorshift32(rng) % 17u) - 8; // [-8, 8]
            blks[b].qs[i] = (int8_t)v;
            sum += v;
            out_f32[b * QK8_1 + i] = d * (float)v;
        }
        blks[b].ds = __floats2half2_rn(d, d * (float)sum);
    }
}

static void test_metadata_and_layout() {
    // Legacy 7-int64 metadata: u_type defaults to g_type, up_row_bytes defaults to gate_row_bytes
    int64_t legacy_meta[7] = {
        (int64_t)GGML_TYPE_Q4_K, (int64_t)GGML_TYPE_Q5_K,
        1152, 352, 589824, 1179648, 1900544
    };
    MoeLayerMeta parsed{};
    CHECK_TRUE(parse_moe_layer_meta(legacy_meta, 7, parsed), "legacy parse failed");
    CHECK_TRUE(!parsed.gu.is_split(), "legacy should not be split");
    CHECK_TRUE(parsed.gu.gate_type == GGML_TYPE_Q4_K, "legacy gate_type");
    CHECK_TRUE(parsed.gu.up_type == GGML_TYPE_Q4_K, "legacy up_type default");
    CHECK_TRUE(parsed.gu.gate_row_bytes == 1152 && parsed.gu.up_row_bytes == 1152, "legacy row bytes");
    CHECK_TRUE(parsed.gu.up_off == 589824 && parsed.dn_off == 1179648, "legacy offsets");

    // Split 9-int64 metadata matching AD-Q4-NoMTP blk.15 (Q4_K/Q5_K/Q5_K) and blk.19 (Q4_K/Q5_K/Q4_K)
    int64_t split_meta_15[9] = {
        (int64_t)GGML_TYPE_Q4_K, (int64_t)GGML_TYPE_Q5_K,
        1152, 352, 589824, 1310720, 2031616,
        (int64_t)GGML_TYPE_Q5_K, 1408
    };
    MoeLayerMeta parsed15{};
    CHECK_TRUE(parse_moe_layer_meta(split_meta_15, 9, parsed15), "split15 parse failed");
    CHECK_TRUE(parsed15.gu.is_split(), "split15 should be split");
    CHECK_TRUE(parsed15.gu.gate_type == GGML_TYPE_Q4_K && parsed15.gu.up_type == GGML_TYPE_Q5_K, "split15 types");
    CHECK_TRUE(parsed15.gu.gate_row_bytes == 1152 && parsed15.gu.up_row_bytes == 1408, "split15 row bytes");
    CHECK_TRUE(parsed15.gu.up_off == 589824 && parsed15.dn_off == 1310720, "split15 offsets");
    const uint8_t* base = reinterpret_cast<const uint8_t*>(0x100000ULL);
    CHECK_TRUE(parsed15.gu.gate_ptr(base, 7) == base + 7 * 1152, "gate_ptr arithmetic");
    CHECK_TRUE(parsed15.gu.up_ptr(base, 7) == base + 589824 + 7 * 1408, "up_ptr arithmetic");

    CHECK_TRUE(is_supported_split_gu_pair(GGML_TYPE_Q4_K, GGML_TYPE_Q5_K), "Q4_K/Q5_K supported");
    CHECK_TRUE(is_supported_split_gu_pair(GGML_TYPE_Q5_K, GGML_TYPE_Q4_K), "Q5_K/Q4_K supported");
    CHECK_TRUE(is_supported_split_gu_pair(GGML_TYPE_Q4_K, GGML_TYPE_Q6_K), "Q4_K/Q6_K supported");
    CHECK_TRUE(!is_supported_split_gu_pair(GGML_TYPE_Q4_K, GGML_TYPE_Q4_K), "equal pair not split");
    CHECK_TRUE(!is_supported_split_gu_pair(GGML_TYPE_IQ4_XS, GGML_TYPE_Q5_K), "IQ4_XS split unsupported");
}

struct AccuracyStats {
    float max_abs_err = 0.0f;
    int   nan_inf_cnt = 0;
};

static AccuracyStats eval_inter_q8_vs_ref(
    const block_q8_1* got_q8,
    const std::vector<float>& ref_f32,
    int n_pairs)
{
    AccuracyStats st{};
    for (int p = 0; p < n_pairs; ++p) {
        const block_q8_1* row_q8 = got_q8 + p * 16;
        const float* row_ref = ref_f32.data() + p * MOE_INTER;
        for (int b = 0; b < 16; ++b) {
            float d = __half2float(row_q8[b].ds.x);
            if (!std::isfinite(d)) { st.nan_inf_cnt++; continue; }
            for (int i = 0; i < 32; ++i) {
                float v = d * (float)row_q8[b].qs[i];
                if (!std::isfinite(v)) { st.nan_inf_cnt++; continue; }
                float err = std::fabs(v - row_ref[b * 32 + i]);
                if (err > st.max_abs_err) st.max_abs_err = err;
            }
        }
    }
    return st;
}

static void run_gpu_tests() {
    constexpr int N_TEST_EXP = 8;
    constexpr int B_MAX      = 6;
    constexpr int N_KBLKS    = HIDDEN_SIZE / QK_K; // 8
    constexpr size_t G_RB    = N_KBLKS * sizeof(block_q4_K); // 1152
    constexpr size_t U_RB    = N_KBLKS * sizeof(block_q5_K); // 1408
    constexpr size_t UP_OFF  = (size_t)MOE_INTER * G_RB;     // 589824
    constexpr size_t SPLIT_EXP_BYTES = UP_OFF + (size_t)MOE_INTER * U_RB; // 1310720
    constexpr size_t FUSED_EXP_BYTES = UP_OFF + (size_t)MOE_INTER * G_RB; // 1179648

    uint32_t rng = 0xC0FFEE15u;

    // 1. Build synthetic split Q4_K/Q5_K expert blobs + FP32 dequantized reference weights
    std::vector<uint8_t> h_split_blobs(N_TEST_EXP * SPLIT_EXP_BYTES, 0);
    std::vector<float>   w_gate_f32((size_t)N_TEST_EXP * MOE_INTER * HIDDEN_SIZE);
    std::vector<float>   w_up_f32((size_t)N_TEST_EXP * MOE_INTER * HIDDEN_SIZE);

    for (int e = 0; e < N_TEST_EXP; ++e) {
        uint8_t* ebase = h_split_blobs.data() + e * SPLIT_EXP_BYTES;
        for (int r = 0; r < MOE_INTER; ++r) {
            auto* g_blks = reinterpret_cast<block_q4_K*>(ebase + r * G_RB);
            auto* u_blks = reinterpret_cast<block_q5_K*>(ebase + UP_OFF + r * U_RB);
            fill_synthetic_q4_K(g_blks, N_KBLKS, rng);
            fill_synthetic_q5_K(u_blks, N_KBLKS, rng);
            dequant_q4_K_row(g_blks, N_KBLKS, &w_gate_f32[((size_t)e * MOE_INTER + r) * HIDDEN_SIZE]);
            dequant_q5_K_row(u_blks, N_KBLKS, &w_up_f32[((size_t)e * MOE_INTER + r) * HIDDEN_SIZE]);
        }
    }

    // 2. Build synthetic legacy fused Q4_K/Q4_K expert blobs + FP32 ref
    std::vector<uint8_t> h_fused_blobs(N_TEST_EXP * FUSED_EXP_BYTES, 0);
    std::vector<float>   w_fused_g_f32((size_t)N_TEST_EXP * MOE_INTER * HIDDEN_SIZE);
    std::vector<float>   w_fused_u_f32((size_t)N_TEST_EXP * MOE_INTER * HIDDEN_SIZE);
    for (int e = 0; e < N_TEST_EXP; ++e) {
        uint8_t* ebase = h_fused_blobs.data() + e * FUSED_EXP_BYTES;
        for (int r = 0; r < MOE_INTER; ++r) {
            auto* g_blks = reinterpret_cast<block_q4_K*>(ebase + r * G_RB);
            auto* u_blks = reinterpret_cast<block_q4_K*>(ebase + UP_OFF + r * G_RB);
            fill_synthetic_q4_K(g_blks, N_KBLKS, rng);
            fill_synthetic_q4_K(u_blks, N_KBLKS, rng);
            dequant_q4_K_row(g_blks, N_KBLKS, &w_fused_g_f32[((size_t)e * MOE_INTER + r) * HIDDEN_SIZE]);
            dequant_q4_K_row(u_blks, N_KBLKS, &w_fused_u_f32[((size_t)e * MOE_INTER + r) * HIDDEN_SIZE]);
        }
    }

    // 3. Build synthetic Q8_1 input activations for B_MAX tokens
    std::vector<block_q8_1> h_x_q8(B_MAX * 64);
    std::vector<float>      h_x_f32(B_MAX * HIDDEN_SIZE);
    for (int t = 0; t < B_MAX; ++t) {
        fill_synthetic_q8_1(&h_x_q8[t * 64], 64, &h_x_f32[t * HIDDEN_SIZE], rng);
    }

    // Deterministic topk_ids (all within [0, N_TEST_EXP-1], unique per token)
    std::vector<int> h_topk_ids(B_MAX * TOP_K);
    for (int t = 0; t < B_MAX; ++t) {
        for (int k = 0; k < TOP_K; ++k) {
            h_topk_ids[t * TOP_K + k] = (k + t) % N_TEST_EXP;
        }
    }

    // Compute exact FP32 reference for split and fused
    auto compute_ref = [&](const std::vector<float>& wg, const std::vector<float>& wu,
                           int B, std::vector<float>& out_ref) {
        out_ref.assign((size_t)B * TOP_K * MOE_INTER, 0.0f);
        for (int t = 0; t < B; ++t) {
            const float* x = &h_x_f32[t * HIDDEN_SIZE];
            for (int k = 0; k < TOP_K; ++k) {
                int e = h_topk_ids[t * TOP_K + k];
                for (int r = 0; r < MOE_INTER; ++r) {
                    const float* gr = &wg[((size_t)e * MOE_INTER + r) * HIDDEN_SIZE];
                    const float* ur = &wu[((size_t)e * MOE_INTER + r) * HIDDEN_SIZE];
                    double sg = 0.0, su = 0.0;
                    for (int c = 0; c < HIDDEN_SIZE; ++c) {
                        sg += (double)gr[c] * (double)x[c];
                        su += (double)ur[c] * (double)x[c];
                    }
                    double silu_g = sg / (1.0 + std::exp(-sg));
                    out_ref[((size_t)t * TOP_K + k) * MOE_INTER + r] = (float)(silu_g * su);
                }
            }
        }
    };

    std::vector<float> ref_split_b6, ref_fused_b1;
    compute_ref(w_gate_f32, w_up_f32, B_MAX, ref_split_b6);
    compute_ref(w_fused_g_f32, w_fused_u_f32, 1, ref_fused_b1);

    // Upload buffers to GPU
    uint8_t *d_split_blobs = nullptr, *d_fused_blobs = nullptr;
    const uint8_t **d_split_ptrs = nullptr, **d_fused_ptrs = nullptr;
    block_q8_1 *d_x_q8 = nullptr, *d_inter_q8 = nullptr;
    int *d_topk_ids = nullptr, *d_exp_cnt = nullptr, *d_exp_off = nullptr;
    int *d_act_exp = nullptr, *d_n_act = nullptr, *d_sorted_tok = nullptr, *d_sorted_slot = nullptr;
    int *d_tile_exp = nullptr, *d_tile_start = nullptr, *d_tile_cnt = nullptr, *d_n_tiles = nullptr;

    CHECK_CUDA(cudaMalloc(&d_split_blobs, h_split_blobs.size()));
    CHECK_CUDA(cudaMalloc(&d_fused_blobs, h_fused_blobs.size()));
    CHECK_CUDA(cudaMemcpy(d_split_blobs, h_split_blobs.data(), h_split_blobs.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_fused_blobs, h_fused_blobs.data(), h_fused_blobs.size(), cudaMemcpyHostToDevice));

    std::vector<const uint8_t*> h_split_ptrs(NUM_EXPERTS, nullptr), h_fused_ptrs(NUM_EXPERTS, nullptr);
    for (int e = 0; e < N_TEST_EXP; ++e) {
        h_split_ptrs[e] = d_split_blobs + e * SPLIT_EXP_BYTES;
        h_fused_ptrs[e] = d_fused_blobs + e * FUSED_EXP_BYTES;
    }
    CHECK_CUDA(cudaMalloc(&d_split_ptrs, NUM_EXPERTS * sizeof(const uint8_t*)));
    CHECK_CUDA(cudaMalloc(&d_fused_ptrs, NUM_EXPERTS * sizeof(const uint8_t*)));
    CHECK_CUDA(cudaMemcpy(d_split_ptrs, h_split_ptrs.data(), NUM_EXPERTS * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_fused_ptrs, h_fused_ptrs.data(), NUM_EXPERTS * sizeof(const uint8_t*), cudaMemcpyHostToDevice));

    CHECK_CUDA(cudaMalloc(&d_x_q8, h_x_q8.size() * sizeof(block_q8_1)));
    CHECK_CUDA(cudaMemcpy(d_x_q8, h_x_q8.data(), h_x_q8.size() * sizeof(block_q8_1), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_inter_q8, (size_t)B_MAX * TOP_K * 16 * sizeof(block_q8_1)));
    CHECK_CUDA(cudaMalloc(&d_topk_ids, h_topk_ids.size() * sizeof(int)));
    CHECK_CUDA(cudaMemcpy(d_topk_ids, h_topk_ids.data(), h_topk_ids.size() * sizeof(int), cudaMemcpyHostToDevice));

    CHECK_CUDA(cudaMalloc(&d_exp_cnt, NUM_EXPERTS * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_exp_off, (NUM_EXPERTS + 1) * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_act_exp, NUM_EXPERTS * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_n_act, sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_sorted_tok, B_MAX * TOP_K * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_sorted_slot, B_MAX * TOP_K * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_tile_exp, 512 * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_tile_start, 512 * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_tile_cnt, 512 * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_n_tiles, sizeof(int)));

    std::vector<block_q8_1> h_inter_q8(B_MAX * TOP_K * 16);

    // Helper: reorder grouped/sorted output back to (tok, slot) order for comparison against ref_split_b6
    auto eval_grouped = [&](int B, const char* label) {
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_inter_q8.data(), d_inter_q8, (size_t)B * TOP_K * 16 * sizeof(block_q8_1), cudaMemcpyDeviceToHost));
        std::vector<int> h_st(B * TOP_K), h_ss(B * TOP_K);
        CHECK_CUDA(cudaMemcpy(h_st.data(), d_sorted_tok, B * TOP_K * sizeof(int), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_ss.data(), d_sorted_slot, B * TOP_K * sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<block_q8_1> unpermuted(B * TOP_K * 16);
        for (int idx = 0; idx < B * TOP_K; ++idx) {
            int dst = h_st[idx] * TOP_K + h_ss[idx];
            std::memcpy(&unpermuted[dst * 16], &h_inter_q8[idx * 16], 16 * sizeof(block_q8_1));
        }
        AccuracyStats st = eval_inter_q8_vs_ref(unpermuted.data(), ref_split_b6, B * TOP_K);
        printf("  %-36s B=%d max_abs_err=%.6e nan_inf=%d\n", label, B, st.max_abs_err, st.nan_inf_cnt);
        CHECK_TRUE(st.nan_inf_cnt == 0, label);
        CHECK_TRUE(st.max_abs_err < 1e-3f, label);
    };

    // Test A: Legacy fused B=1 Q4_K/Q4_K
    CHECK_CUDA(cudaMemset(d_inter_q8, 0, TOP_K * 16 * sizeof(block_q8_1)));
    k_moe_gu_silu_q8_t1<GGML_TYPE_Q4_K><<<dim3(8, 16), 256>>>(
        d_fused_ptrs, d_topk_ids, d_x_q8, d_inter_q8, G_RB, UP_OFF);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_inter_q8.data(), d_inter_q8, TOP_K * 16 * sizeof(block_q8_1), cudaMemcpyDeviceToHost));
    {
        AccuracyStats st = eval_inter_q8_vs_ref(h_inter_q8.data(), ref_fused_b1, TOP_K);
        printf("  %-36s B=1 max_abs_err=%.6e nan_inf=%d\n", "legacy_fused_t1 (Q4_K/Q4_K)", st.max_abs_err, st.nan_inf_cnt);
        CHECK_TRUE(st.nan_inf_cnt == 0, "legacy_fused_t1 nan_inf");
        CHECK_TRUE(st.max_abs_err < 1e-3f, "legacy_fused_t1 err");
    }

    // Test B: Split B=1 decode k_moe_gu_silu_q8_t1_split<Q4_K, Q5_K>
    CHECK_CUDA(cudaMemset(d_inter_q8, 0, TOP_K * 16 * sizeof(block_q8_1)));
    k_moe_gu_silu_q8_t1_split<GGML_TYPE_Q4_K, GGML_TYPE_Q5_K><<<dim3(8, 16), 256>>>(
        d_split_ptrs, d_topk_ids, d_x_q8, d_inter_q8, G_RB, U_RB, UP_OFF);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_inter_q8.data(), d_inter_q8, TOP_K * 16 * sizeof(block_q8_1), cudaMemcpyDeviceToHost));
    {
        AccuracyStats st = eval_inter_q8_vs_ref(h_inter_q8.data(), ref_split_b6, TOP_K);
        printf("  %-36s B=1 max_abs_err=%.6e nan_inf=%d\n", "split_t1 (Q4_K/Q5_K)", st.max_abs_err, st.nan_inf_cnt);
        CHECK_TRUE(st.nan_inf_cnt == 0, "split_t1 nan_inf");
        CHECK_TRUE(st.max_abs_err < 1e-3f, "split_t1 err");
    }

    // Group tokens for B=3 (grouped_v2_split)
    {
        int B = 3;
        k_moe_group_tokens_wl<<<1, 256>>>(
            d_topk_ids, B, d_exp_cnt, d_exp_off, d_act_exp, d_n_act, d_sorted_tok, d_sorted_slot,
            nullptr, nullptr, nullptr, nullptr);
        CHECK_CUDA(cudaMemset(d_inter_q8, 0, (size_t)B * TOP_K * 16 * sizeof(block_q8_1)));
        k_moe_gu_silu_q8_grouped_v2_split<GGML_TYPE_Q4_K, GGML_TYPE_Q5_K><<<dim3(std::min(256, B * 8), 16), 256>>>(
            d_split_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_x_q8, d_inter_q8, G_RB, U_RB, UP_OFF);
        eval_grouped(B, "split_grouped_v2 (Q4_K/Q5_K)");
    }

    // Group tokens + worklist for B=6 (grouped_sm121_split, s8tc_pf_wl_split, q8_pf_split)
    {
        int B = B_MAX;
        k_moe_group_tokens_wl<<<1, 256>>>(
            d_topk_ids, B, d_exp_cnt, d_exp_off, d_act_exp, d_n_act, d_sorted_tok, d_sorted_slot,
            d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles);

        // Test C: grouped_sm121_split
        CHECK_CUDA(cudaMemset(d_inter_q8, 0, (size_t)B * TOP_K * 16 * sizeof(block_q8_1)));
        k_moe_gu_silu_q8_grouped_sm121_split<GGML_TYPE_Q4_K, GGML_TYPE_Q5_K><<<dim3(std::min(256, B * 8), 16), 256>>>(
            d_split_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_x_q8, d_inter_q8, G_RB, U_RB, UP_OFF);
        eval_grouped(B, "split_grouped_sm121 (Q4_K/Q5_K)");

        // Test D: s8tc_pf_wl_split
        CHECK_CUDA(cudaMemset(d_inter_q8, 0, (size_t)B * TOP_K * 16 * sizeof(block_q8_1)));
        int wl_grid = 256 + (B * 8 + 63) / 64;
        k_moe_gu_silu_s8tc_pf_wl_split<GGML_TYPE_Q4_K, GGML_TYPE_Q5_K><<<dim3(wl_grid, 16), 256>>>(
            d_split_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_x_q8, d_inter_q8, G_RB, U_RB, UP_OFF);
        eval_grouped(B, "split_s8tc_pf_wl (Q4_K/Q5_K)");

        // Test E: q8_pf_split
        CHECK_CUDA(cudaMemset(d_inter_q8, 0, (size_t)B * TOP_K * 16 * sizeof(block_q8_1)));
        k_moe_gu_silu_q8_pf_split<GGML_TYPE_Q4_K, GGML_TYPE_Q5_K><<<dim3(256, 16), 256>>>(
            d_split_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_x_q8, d_inter_q8, G_RB, U_RB, UP_OFF);
        eval_grouped(B, "split_q8_pf (Q4_K/Q5_K)");
    }

    cudaFree(d_split_blobs);
    cudaFree(d_fused_blobs);
    cudaFree(d_split_ptrs);
    cudaFree(d_fused_ptrs);
    cudaFree(d_x_q8);
    cudaFree(d_inter_q8);
    cudaFree(d_topk_ids);
    cudaFree(d_exp_cnt);
    cudaFree(d_exp_off);
    cudaFree(d_act_exp);
    cudaFree(d_n_act);
    cudaFree(d_sorted_tok);
    cudaFree(d_sorted_slot);
    cudaFree(d_tile_exp);
    cudaFree(d_tile_start);
    cudaFree(d_tile_cnt);
    cudaFree(d_n_tiles);
}

} // namespace

int main() {
    test_metadata_and_layout();
    run_gpu_tests();
    printf("PASS: test_split_moe_gu\n");
    return 0;
}
