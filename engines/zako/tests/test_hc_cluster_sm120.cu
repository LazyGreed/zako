// Standalone sm_120a / sm_121a parity & latency benchmark for 2-CTA Cluster Split-K
// Hyper-Connections DSMEM kernel vs global d_hc_part4 split-K reference.
//
// Build on Blackwell sm_120a:
//   nvcc -O3 -std=c++17 -arch=sm_120a --use_fast_math -diag-suppress 177 \
//     -I engines/zako/csrc/core engines/zako/tests/test_hc_cluster_sm120.cu \
//     -o /dev/shm/test_hc_cluster_sm120 && /dev/shm/test_hc_cluster_sm120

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
#include <functional>

#include "model_format_iq.hpp"
#include "kernels_iq_sm86.cuh"
#include "kernels_iq_w4_s8tc.cuh"
#include "kernels_iq_w4_super.cuh"
#include "kernels_iq_hc_cluster.cuh"

using namespace q4iq;

#define CHECK_CUDA(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

namespace {

static inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static inline float rand_sym(uint32_t& rng, float scale) {
    uint32_t r = xorshift32(rng);
    float u = (float)(r & 0xFFFFu) * (1.0f / 32768.0f) - 1.0f;
    return u * scale;
}

static void fill_synthetic_q4_K(block_q4_K* blks, int n_blks, uint32_t& rng) {
    for (int b = 0; b < n_blks; ++b) {
        float d    = 0.0012f + 0.0006f * ((xorshift32(rng) & 7u) / 7.0f);
        float dmin = 0.0008f + 0.0004f * ((xorshift32(rng) & 7u) / 7.0f);
        blks[b].dm = __floats2half2_rn(d, dmin);
        for (int i = 0; i < K_SCALE_SIZE; ++i) {
            blks[b].scales[i] = (uint8_t)(xorshift32(rng) & 0x3Fu);
        }
        for (int i = 0; i < QK_K / 2; ++i) {
            blks[b].qs[i] = (uint8_t)(xorshift32(rng) & 0xFFu);
        }
    }
}

static void fill_synthetic_q8_1(block_q8_1* blks, int n_blks, uint32_t& rng) {
    for (int b = 0; b < n_blks; ++b) {
        float vals[32];
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            vals[i] = rand_sym(rng, 1.5f);
            amax = std::max(amax, fabsf(vals[i]));
        }
        float d = amax * (1.0f / 127.0f);
        int sum_q = 0;
        for (int i = 0; i < 32; ++i) {
            int q = (amax > 0.0f) ? std::max(-127, std::min(127, (int)lrintf(vals[i] * (127.0f / amax)))) : 0;
            blks[b].qs[i] = (int8_t)q;
            sum_q += q;
        }
        blks[b].ds = __floats2half2_rn(d, d * (float)sum_q);
    }
}

template<int GTYPE>
static void run_ref_sk4(
    const uint8_t* d_W_tiles,
    const block_q8_1* d_X_q8,
    float* d_hc_part4,
    __nv_bfloat16* d_down_bf,
    block_q8_1* d_down_q8,
    float* d_inj_w,
    int N, int K, int B,
    cudaStream_t stream
) {
    const int n_tiles = (N + 15) >> 4;
    if (B == 1) {
        k_s8tc_packed_16r_sk4x8_part_b1<GTYPE><<<dim3(n_tiles, 4), 256, 0, stream>>>(
            d_W_tiles, d_X_q8, d_hc_part4, N, K);
    } else if (B <= 8) {
        constexpr int BT = 1;
        int gz = (B + BT * 8 - 1) / (BT * 8);
        k_s8tc_packed_16r_sk4x8_part<GTYPE, BT><<<dim3(n_tiles, 4, gz), 256, 0, stream>>>(
            d_W_tiles, d_X_q8, d_hc_part4, N, K, B);
    } else if (B <= 16) {
        constexpr int BT = 2;
        int gz = (B + BT * 8 - 1) / (BT * 8);
        k_s8tc_packed_16r_sk4x8_part<GTYPE, BT><<<dim3(n_tiles, 4, gz), 256, 0, stream>>>(
            d_W_tiles, d_X_q8, d_hc_part4, N, K, B);
    } else {
        constexpr int BT = 4;
        int gz = (B + BT * 8 - 1) / (BT * 8);
        k_s8tc_packed_16r_sk4x8_part<GTYPE, BT><<<dim3(n_tiles, 4, gz), 256, 0, stream>>>(
            d_W_tiles, d_X_q8, d_hc_part4, N, K, B);
    }
    k_hc_down_silu_q8_inj_sk4<<<B, 256, 0, stream>>>(d_hc_part4, d_down_bf, d_down_q8, d_inj_w, B);
}

static float measure_us(const std::function<void()>& fn, int warmup, int iters, cudaStream_t stream) {
    for (int i = 0; i < warmup; ++i) fn();
    CHECK_CUDA(cudaStreamSynchronize(stream));
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    CHECK_CUDA(cudaEventRecord(ev0, stream));
    for (int i = 0; i < iters; ++i) fn();
    CHECK_CUDA(cudaEventRecord(ev1, stream));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    return (ms * 1000.0f) / (float)iters;
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    if (prop.major < 12) {
        fprintf(stderr, "SKIP: 2-CTA cluster DSMEM production path targets sm_120+ (found sm_%d%d)\n", prop.major, prop.minor);
        return 0;
    }

    // 1. Unit-test production dispatch gate boundaries
    {
        auto check_gate = [](bool cond, const char* msg) {
            if (!cond) {
                fprintf(stderr, "FAIL gate test: %s\n", msg);
                std::exit(1);
            }
        };
        check_gate(hc_cluster2_compiled_sm120(), "compiled_sm120 must be true on sm_120+ build");
        check_gate( can_use_hc_down_inj_cluster2(12, 16, 260, 8192, true,  true),  "B=16 sm_120 valid");
        check_gate( can_use_hc_down_inj_cluster2(12, 32, 260, 8192, true,  true),  "B=32 sm_120 valid");
        check_gate( can_use_hc_down_inj_cluster2(12, 64, 260, 8192, true,  true),  "B=64 sm_120 valid");
        check_gate(!can_use_hc_down_inj_cluster2(12,  1, 260, 8192, true,  true),  "B=1 rejected");
        check_gate(!can_use_hc_down_inj_cluster2(12, 15, 260, 8192, true,  true),  "B=15 rejected");
        check_gate(!can_use_hc_down_inj_cluster2(12, 65, 260, 8192, true,  true),  "B=65 rejected");
        check_gate(!can_use_hc_down_inj_cluster2( 8, 32, 260, 8192, true,  true),  "sm_8x rejected");
        check_gate(!can_use_hc_down_inj_cluster2( 9, 32, 260, 8192, true,  true),  "sm_9x rejected");
        check_gate(!can_use_hc_down_inj_cluster2(12, 32, 256, 8192, true,  true),  "N!=260 rejected");
        check_gate(!can_use_hc_down_inj_cluster2(12, 32, 260, 8160, true,  true),  "K%64!=0 rejected");
        check_gate(!can_use_hc_down_inj_cluster2(12, 32, 260, 8192, false, true),  "non-s8tc rejected");
        check_gate(!can_use_hc_down_inj_cluster2(12, 32, 260, 8192, true,  false), "null X_q8 rejected");
        printf("Gate checks: PASS (13/13)\n");
    }

    constexpr int N = HC_LOW_RANK + HC_COUNT; // 260
    constexpr int K = HC_DIM;                 // 8192
    constexpr int MAX_B = 64;
    constexpr int GTYPE = GGML_TYPE_Q4_K;
    const int n_tiles = (N + 15) >> 4;        // 17
    const int n_blks  = K >> 5;               // 256
    const size_t row_bytes = (size_t)(K / QK_K) * sizeof(block_q4_K);

    uint32_t rng = 0x5A4B2026u;
    std::vector<block_q4_K> h_W_raw((size_t)N * (K / QK_K));
    fill_synthetic_q4_K(h_W_raw.data(), (int)h_W_raw.size(), rng);

    std::vector<block_q8_1> h_X_q8((size_t)MAX_B * n_blks);
    fill_synthetic_q8_1(h_X_q8.data(), (int)h_X_q8.size(), rng);

    uint8_t* d_W_raw = nullptr;
    uint8_t* d_W_tiles = nullptr;
    block_q8_1* d_X_q8 = nullptr;
    float* d_hc_part4 = nullptr;
    __nv_bfloat16 *d_down_ref = nullptr, *d_down_clu = nullptr;
    block_q8_1 *d_q8_ref = nullptr, *d_q8_clu = nullptr;
    float *d_inj_ref = nullptr, *d_inj_clu = nullptr;

    CHECK_CUDA(cudaMalloc(&d_W_raw, h_W_raw.size() * sizeof(block_q4_K)));
    CHECK_CUDA(cudaMalloc(&d_W_tiles, (size_t)n_tiles * n_blks * s8tc_tile_bytes<GTYPE>()));
    CHECK_CUDA(cudaMalloc(&d_X_q8, h_X_q8.size() * sizeof(block_q8_1)));
    CHECK_CUDA(cudaMalloc(&d_hc_part4, (size_t)4 * MAX_B * N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_down_ref, (size_t)MAX_B * HC_LOW_RANK * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_down_clu, (size_t)MAX_B * HC_LOW_RANK * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_q8_ref, (size_t)MAX_B * 8 * sizeof(block_q8_1)));
    CHECK_CUDA(cudaMalloc(&d_q8_clu, (size_t)MAX_B * 8 * sizeof(block_q8_1)));
    CHECK_CUDA(cudaMalloc(&d_inj_ref, (size_t)MAX_B * HC_COUNT * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_inj_clu, (size_t)MAX_B * HC_COUNT * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_W_raw, h_W_raw.data(), h_W_raw.size() * sizeof(block_q4_K), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_X_q8, h_X_q8.data(), h_X_q8.size() * sizeof(block_q8_1), cudaMemcpyHostToDevice));

    // Repack W_raw -> coalesced s8tc_packed tiles
    int total_w = n_tiles * n_blks;
    k_repack_to_s8tc<GTYPE><<<(total_w + 3) / 4, 128>>>(d_W_raw, d_W_tiles, N, K, row_bytes);
    CHECK_CUDA(cudaDeviceSynchronize());

    // Warm up GPU boost clock before timing loop so all B sizes run at steady clock.
    for (int i = 0; i < 60; ++i) {
        run_ref_sk4<GTYPE>(d_W_tiles, d_X_q8, d_hc_part4, d_down_ref, d_q8_ref, d_inj_ref, N, K, 64, 0);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    const int Bs[] = {1, 4, 16, 32, 64};
    bool all_ok = true;

    printf("\nShape: N=%d (down=%d, inj=%d), K=%d (n_streams=%d), W=Q4_K s8tc_packed\n",
           N, HC_LOW_RANK, HC_COUNT, K, HC_COUNT);
    printf("| B | ref_sk4 (us) | cluster2+q8 (us) | cluster2_only (us) | speedup (+q8) | speedup (no-q8) | down_max_err | inj_max_err | q8_max_err | nan_inf |\n");
    printf("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");

    for (int B : Bs) {
        CHECK_CUDA(cudaMemset(d_down_ref, 0, (size_t)B * HC_LOW_RANK * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_down_clu, 0, (size_t)B * HC_LOW_RANK * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_q8_ref,   0, (size_t)B * 8 * sizeof(block_q8_1)));
        CHECK_CUDA(cudaMemset(d_q8_clu,   0, (size_t)B * 8 * sizeof(block_q8_1)));
        CHECK_CUDA(cudaMemset(d_inj_ref,  0, (size_t)B * HC_COUNT * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_inj_clu,  0, (size_t)B * HC_COUNT * sizeof(float)));

        run_ref_sk4<GTYPE>(d_W_tiles, d_X_q8, d_hc_part4, d_down_ref, d_q8_ref, d_inj_ref, N, K, B, 0);
        CHECK_CUDA(launch_hc_down_inj_cluster2<GTYPE>(d_W_tiles, d_X_q8, d_down_clu, d_q8_clu, d_inj_clu, N, K, B, 0));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> h_down_ref((size_t)B * HC_LOW_RANK), h_down_clu((size_t)B * HC_LOW_RANK);
        std::vector<float> h_inj_ref((size_t)B * HC_COUNT), h_inj_clu((size_t)B * HC_COUNT);
        std::vector<block_q8_1> h_q8_ref((size_t)B * 8), h_q8_clu((size_t)B * 8);

        CHECK_CUDA(cudaMemcpy(h_down_ref.data(), d_down_ref, h_down_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_down_clu.data(), d_down_clu, h_down_clu.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_inj_ref.data(),  d_inj_ref,  h_inj_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_inj_clu.data(),  d_inj_clu,  h_inj_clu.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_q8_ref.data(),   d_q8_ref,   h_q8_ref.size() * sizeof(block_q8_1), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_q8_clu.data(),   d_q8_clu,   h_q8_clu.size() * sizeof(block_q8_1), cudaMemcpyDeviceToHost));

        float down_max_err = 0.0f;
        int   down_max_ulp = 0;
        float inj_max_err  = 0.0f;
        float q8_max_err   = 0.0f;
        int nan_inf        = 0;

        for (size_t i = 0; i < h_down_ref.size(); ++i) {
            float a = __bfloat162float(h_down_ref[i]);
            float b = __bfloat162float(h_down_clu[i]);
            if (!std::isfinite(a) || !std::isfinite(b)) {
                ++nan_inf;
            } else {
                down_max_err = std::max(down_max_err, fabsf(a - b));
                uint16_t ua = 0, ub = 0;
                std::memcpy(&ua, &h_down_ref[i], sizeof(uint16_t));
                std::memcpy(&ub, &h_down_clu[i], sizeof(uint16_t));
                int ulp = (ua == ub) ? 0 : std::abs((int)ua - (int)ub);
                down_max_ulp = std::max(down_max_ulp, ulp);
            }
        }
        for (size_t i = 0; i < h_inj_ref.size(); ++i) {
            float a = h_inj_ref[i];
            float b = h_inj_clu[i];
            if (!std::isfinite(a) || !std::isfinite(b)) ++nan_inf;
            else inj_max_err = std::max(inj_max_err, fabsf(a - b));
        }
        for (size_t blk = 0; blk < h_q8_ref.size(); ++blk) {
            float dr = __half2float(h_q8_ref[blk].ds.x);
            float dc = __half2float(h_q8_clu[blk].ds.x);
            if (!std::isfinite(dr) || !std::isfinite(dc)) { ++nan_inf; continue; }
            for (int j = 0; j < 32; ++j) {
                float a = dr * (float)h_q8_ref[blk].qs[j];
                float b = dc * (float)h_q8_clu[blk].qs[j];
                q8_max_err = std::max(q8_max_err, fabsf(a - b));
            }
        }

        // Verify BF16-only 16-row cluster kernel parity as well
        CHECK_CUDA(cudaMemset(d_down_clu, 0, (size_t)B * HC_LOW_RANK * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_inj_clu,  0, (size_t)B * HC_COUNT * sizeof(float)));
        CHECK_CUDA(launch_hc_down_inj_cluster2<GTYPE>(d_W_tiles, d_X_q8, d_down_clu, nullptr, d_inj_clu, N, K, B, 0));
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_down_clu.data(), d_down_clu, h_down_clu.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_inj_clu.data(),  d_inj_clu,  h_inj_clu.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h_down_ref.size(); ++i) {
            float a = __bfloat162float(h_down_ref[i]);
            float b = __bfloat162float(h_down_clu[i]);
            if (!std::isfinite(b)) { ++nan_inf; }
            else {
                down_max_err = std::max(down_max_err, fabsf(a - b));
                uint16_t ua = 0, ub = 0;
                std::memcpy(&ua, &h_down_ref[i], sizeof(uint16_t));
                std::memcpy(&ub, &h_down_clu[i], sizeof(uint16_t));
                down_max_ulp = std::max(down_max_ulp, (ua == ub) ? 0 : std::abs((int)ua - (int)ub));
            }
        }
        for (size_t i = 0; i < h_inj_ref.size(); ++i) {
            if (!std::isfinite(h_inj_clu[i])) ++nan_inf;
            else inj_max_err = std::max(inj_max_err, fabsf(h_inj_ref[i] - h_inj_clu[i]));
        }

        const int warmup = 40, iters = 200;
        float t_ref = measure_us([&]() {
            run_ref_sk4<GTYPE>(d_W_tiles, d_X_q8, d_hc_part4, d_down_ref, d_q8_ref, d_inj_ref, N, K, B, 0);
        }, warmup, iters, 0);
        float t_clu_q8 = measure_us([&]() {
            CHECK_CUDA(launch_hc_down_inj_cluster2<GTYPE>(d_W_tiles, d_X_q8, d_down_clu, d_q8_clu, d_inj_clu, N, K, B, 0));
        }, warmup, iters, 0);
        float t_clu_only = measure_us([&]() {
            CHECK_CUDA(launch_hc_down_inj_cluster2<GTYPE>(d_W_tiles, d_X_q8, d_down_clu, nullptr, d_inj_clu, N, K, B, 0));
        }, warmup, iters, 0);

        printf("| %2d | %12.2f | %16.2f | %18.2f | %12.2fx | %14.2fx | %12.3e (%d ULP) | %11.3e | %10.3e | %7d |\n",
               B, t_ref, t_clu_q8, t_clu_only,
               t_ref / t_clu_q8, t_ref / t_clu_only,
               down_max_err, down_max_ulp, inj_max_err, q8_max_err, nan_inf);

        // BF16 rounding boundary can differ by <= 1 ULP due to 2-way vs 4-way FP32 K-reduction order.
        if (nan_inf != 0 || down_max_ulp > 1 || inj_max_err > 1e-4f || q8_max_err > 5e-2f) {
            fprintf(stderr, "FAIL parity at B=%d: down_err=%g (ulp=%d) inj_err=%g q8_err=%g nan_inf=%d\n",
                    B, down_max_err, down_max_ulp, inj_max_err, q8_max_err, nan_inf);
            all_ok = false;
        }
    }

    // 2. Verify CUDA Graph capture + replay parity on production B=16, 32, 64
    cudaStream_t cg_stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&cg_stream));
    for (int B : {16, 32, 64}) {
        CHECK_CUDA(cudaMemset(d_down_ref, 0, (size_t)B * HC_LOW_RANK * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_down_clu, 0, (size_t)B * HC_LOW_RANK * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_q8_ref,   0, (size_t)B * 8 * sizeof(block_q8_1)));
        CHECK_CUDA(cudaMemset(d_q8_clu,   0, (size_t)B * 8 * sizeof(block_q8_1)));
        CHECK_CUDA(cudaMemset(d_inj_ref,  0, (size_t)B * HC_COUNT * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_inj_clu,  0, (size_t)B * HC_COUNT * sizeof(float)));

        run_ref_sk4<GTYPE>(d_W_tiles, d_X_q8, d_hc_part4, d_down_ref, d_q8_ref, d_inj_ref, N, K, B, cg_stream);
        CHECK_CUDA(cudaStreamSynchronize(cg_stream));

        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(cg_stream, cudaStreamCaptureModeGlobal));
        CHECK_CUDA(launch_hc_down_inj_cluster2<GTYPE>(d_W_tiles, d_X_q8, d_down_clu, d_q8_clu, d_inj_clu, N, K, B, cg_stream));
        CHECK_CUDA(cudaStreamEndCapture(cg_stream, &g));
        CHECK_CUDA(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphDestroy(g));
        CHECK_CUDA(cudaGraphLaunch(ge, cg_stream));
        CHECK_CUDA(cudaStreamSynchronize(cg_stream));
        CHECK_CUDA(cudaGraphExecDestroy(ge));

        std::vector<__nv_bfloat16> h_dr((size_t)B * HC_LOW_RANK), h_dc((size_t)B * HC_LOW_RANK);
        std::vector<float> h_ir((size_t)B * HC_COUNT), h_ic((size_t)B * HC_COUNT);
        std::vector<block_q8_1> h_qr((size_t)B * 8), h_qc((size_t)B * 8);
        CHECK_CUDA(cudaMemcpy(h_dr.data(), d_down_ref, h_dr.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_dc.data(), d_down_clu, h_dc.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_ir.data(), d_inj_ref,  h_ir.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_ic.data(), d_inj_clu,  h_ic.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_qr.data(), d_q8_ref,   h_qr.size() * sizeof(block_q8_1), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_qc.data(), d_q8_clu,   h_qc.size() * sizeof(block_q8_1), cudaMemcpyDeviceToHost));

        int cg_ulp = 0, cg_nan = 0;
        float cg_inj_err = 0.0f, cg_q8_err = 0.0f;
        for (size_t i = 0; i < h_dr.size(); ++i) {
            float a = __bfloat162float(h_dr[i]), b = __bfloat162float(h_dc[i]);
            if (!std::isfinite(a) || !std::isfinite(b)) { ++cg_nan; }
            else {
                uint16_t ua = 0, ub = 0;
                std::memcpy(&ua, &h_dr[i], sizeof(uint16_t));
                std::memcpy(&ub, &h_dc[i], sizeof(uint16_t));
                cg_ulp = std::max(cg_ulp, (ua == ub) ? 0 : std::abs((int)ua - (int)ub));
            }
        }
        for (size_t i = 0; i < h_ir.size(); ++i) {
            if (!std::isfinite(h_ic[i])) ++cg_nan;
            else cg_inj_err = std::max(cg_inj_err, fabsf(h_ir[i] - h_ic[i]));
        }
        for (size_t blk = 0; blk < h_qr.size(); ++blk) {
            float dr = __half2float(h_qr[blk].ds.x), dc = __half2float(h_qc[blk].ds.x);
            if (!std::isfinite(dr) || !std::isfinite(dc)) { ++cg_nan; continue; }
            for (int j = 0; j < 32; ++j) {
                cg_q8_err = std::max(cg_q8_err, fabsf(dr * (float)h_qr[blk].qs[j] - dc * (float)h_qc[blk].qs[j]));
            }
        }
        printf("CUDA Graph B=%2d: max_ulp=%d inj_err=%.3e q8_err=%.3e nan_inf=%d -> %s\n",
               B, cg_ulp, cg_inj_err, cg_q8_err, cg_nan,
               (cg_nan == 0 && cg_ulp <= 1 && cg_inj_err <= 1e-4f && cg_q8_err <= 5e-2f) ? "PASS" : "FAIL");
        if (cg_nan != 0 || cg_ulp > 1 || cg_inj_err > 1e-4f || cg_q8_err > 5e-2f) all_ok = false;
    }
    CHECK_CUDA(cudaStreamDestroy(cg_stream));

    CHECK_CUDA(cudaFree(d_W_raw));
    CHECK_CUDA(cudaFree(d_W_tiles));
    CHECK_CUDA(cudaFree(d_X_q8));
    CHECK_CUDA(cudaFree(d_hc_part4));
    CHECK_CUDA(cudaFree(d_down_ref));
    CHECK_CUDA(cudaFree(d_down_clu));
    CHECK_CUDA(cudaFree(d_q8_ref));
    CHECK_CUDA(cudaFree(d_q8_clu));
    CHECK_CUDA(cudaFree(d_inj_ref));
    CHECK_CUDA(cudaFree(d_inj_clu));

    printf("\nRESULT: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
