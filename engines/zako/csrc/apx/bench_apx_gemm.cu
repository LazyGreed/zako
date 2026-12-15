// Zako APX v0.1.1 Phase 2: Hardware Precision Shootout Microbenchmark
// Compares BF16-TC, INT8-TC, FP8-E4M3-TC, and NVFP4-E2M1-TC (Blackwell)
// across real Gemma 4 & Qwen 4 prefill / spec-verify / LM-head shapes.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublasLt.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>

#define CUDA_OK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

struct ShapeSpec {
    const char* name;
    int B;
    int N;
    int K;
};

static int round_up(int x, int m) {
    return ((x + m - 1) / m) * m;
}

static double bench_lt_gemm(
    cublasLtHandle_t lt,
    void* workspace,
    size_t ws_bytes,
    void* dA,
    void* dB,
    void* dC,
    void* dA_scale,
    void* dB_scale,
    int N,
    int M,
    int K,
    cudaDataType_t a_type,
    cudaDataType_t b_type,
    cudaDataType_t c_type,
    cublasComputeType_t comp_type,
    cudaDataType_t scale_type,
    bool use_fp4_vec16,
    bool use_fp8_tensor_scale,
    int warmup,
    int iters)
{
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    if (cublasLtMatmulDescCreate(&opDesc, comp_type, scale_type) != CUBLAS_STATUS_SUCCESS) return -1.0;

    cublasOperation_t opT = CUBLAS_OP_T;
    cublasOperation_t opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    if (use_fp4_vec16) {
        cublasLtMatmulMatrixScale_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode));
        cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode));
        cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dA_scale, sizeof(dA_scale));
        cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dB_scale, sizeof(dB_scale));
    }
#endif
    if (use_fp8_tensor_scale) {
        cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dA_scale, sizeof(dA_scale));
        cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dB_scale, sizeof(dB_scale));
    }

    // Col-major TN: op(A) is [N, K] (stored [K, N]), op(B) is [K, M] (stored [K, M]), C is [N, M]
    if (cublasLtMatrixLayoutCreate(&aDesc, a_type, K, N, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&bDesc, b_type, K, M, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&cDesc, c_type, N, M, N) != CUBLAS_STATUS_SUCCESS) {
        if (aDesc) cublasLtMatrixLayoutDestroy(aDesc);
        if (bDesc) cublasLtMatrixLayoutDestroy(bDesc);
        if (cDesc) cublasLtMatrixLayoutDestroy(cDesc);
        cublasLtMatmulDescDestroy(opDesc);
        return -1.0;
    }

    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));

    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
        lt, opDesc, aDesc, bDesc, cDesc, cDesc, pref, 1, &heur, &returned);

    double us = -1.0;
    if (hs == CUBLAS_STATUS_SUCCESS && returned > 0) {
        float alpha_f = 1.0f, beta_f = 0.0f;
        int32_t alpha_i = 1, beta_i = 0;
        const void* p_alpha = (scale_type == CUDA_R_32I) ? (const void*)&alpha_i : (const void*)&alpha_f;
        const void* p_beta  = (scale_type == CUDA_R_32I) ? (const void*)&beta_i  : (const void*)&beta_f;

        bool ok = true;
        for (int i = 0; i < warmup; ++i) {
            if (cublasLtMatmul(lt, opDesc, p_alpha, dA, aDesc, dB, bDesc, p_beta,
                               dC, cDesc, dC, cDesc, &heur.algo, workspace, ws_bytes, 0) != CUBLAS_STATUS_SUCCESS) {
                ok = false;
                break;
            }
        }
        if (ok) {
            CUDA_OK(cudaDeviceSynchronize());
            cudaEvent_t ev0, ev1;
            CUDA_OK(cudaEventCreate(&ev0));
            CUDA_OK(cudaEventCreate(&ev1));
            CUDA_OK(cudaEventRecord(ev0, 0));
            for (int i = 0; i < iters; ++i) {
                cublasLtMatmul(lt, opDesc, p_alpha, dA, aDesc, dB, bDesc, p_beta,
                               dC, cDesc, dC, cDesc, &heur.algo, workspace, ws_bytes, 0);
            }
            CUDA_OK(cudaEventRecord(ev1, 0));
            CUDA_OK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
            us = (static_cast<double>(ms) * 1000.0) / static_cast<double>(iters);
            CUDA_OK(cudaEventDestroy(ev0));
            CUDA_OK(cudaEventDestroy(ev1));
        }
    }

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatrixLayoutDestroy(bDesc);
    cublasLtMatrixLayoutDestroy(cDesc);
    cublasLtMatmulDescDestroy(opDesc);
    return us;
}

int main() {
    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, 0));
    int sm = prop.major * 10 + prop.minor;

    cublasLtHandle_t lt = nullptr;
    if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cublasLtCreate failed\n");
        return 1;
    }

    // Max shape allocations: fit cleanly on 6 GB RTX 3050 too!
    // Max A: 262144 * 3840 * 2B (BF16) = 2.01 GB (skip LM-head on <8GB if needed)
    size_t free_b = 0, total_b = 0;
    CUDA_OK(cudaMemGetInfo(&free_b, &total_b));
    const bool large_vram = (total_b >= (10ULL << 30));

    std::vector<ShapeSpec> shapes = {
        {"qwen4_dense",   1,    6144,  2048},
        {"qwen4_dense",   8,    6144,  2048},
        {"qwen4_dense",   64,   6144,  2048},
        {"qwen4_dense",   256,  6144,  2048},
        {"qwen4_dense",   1024, 6144,  2048},
        {"qwen4_dense",   2048, 6144,  2048},
        {"gemma4_mlp",    1,    15360, 3840},
        {"gemma4_mlp",    8,    15360, 3840},
        {"gemma4_mlp",    64,   15360, 3840},
        {"gemma4_mlp",    256,  15360, 3840},
        {"gemma4_mlp",    1024, 15360, 3840},
        {"gemma4_mlp",    2048, 15360, 3840},
        {"qwen4_lmhead",  1,    151936, 2048},
        {"qwen4_lmhead",  8,    151936, 2048},
    };
    if (large_vram) {
        shapes.push_back({"gemma4_lmhead", 1, 262144, 3840});
        shapes.push_back({"gemma4_lmhead", 8, 262144, 3840});
    }

    size_t max_a_bytes = 0, max_b_bytes = 0, max_c_bytes = 0, max_sa_bytes = 0, max_sb_bytes = 0;
    for (const auto& s : shapes) {
        int m_pad = round_up(s.B, 128);
        int n_pad = round_up(s.N, 128);
        int k_pad = round_up(s.K, 128);
        max_a_bytes  = std::max(max_a_bytes,  static_cast<size_t>(s.N) * s.K * 2);
        max_b_bytes  = std::max(max_b_bytes,  static_cast<size_t>(m_pad) * s.K * 2);
        max_c_bytes  = std::max(max_c_bytes,  static_cast<size_t>(s.N) * m_pad * 4);
        max_sa_bytes = std::max(max_sa_bytes, static_cast<size_t>(n_pad) * (k_pad / 16));
        max_sb_bytes = std::max(max_sb_bytes, static_cast<size_t>(m_pad) * (k_pad / 16));
    }

    size_t ws_bytes = 32ULL << 20;
    void *dA = nullptr, *dB = nullptr, *dC = nullptr, *dSA = nullptr, *dSB = nullptr, *dWS = nullptr;
    CUDA_OK(cudaMalloc(&dA, max_a_bytes));
    CUDA_OK(cudaMalloc(&dB, max_b_bytes));
    CUDA_OK(cudaMalloc(&dC, max_c_bytes));
    CUDA_OK(cudaMalloc(&dSA, std::max<size_t>(max_sa_bytes, 256)));
    CUDA_OK(cudaMalloc(&dSB, std::max<size_t>(max_sb_bytes, 256)));
    CUDA_OK(cudaMalloc(&dWS, ws_bytes));
    CUDA_OK(cudaMemset(dA, 0x3c, max_a_bytes));
    CUDA_OK(cudaMemset(dB, 0x3c, max_b_bytes));
    CUDA_OK(cudaMemset(dC, 0, max_c_bytes));
    // Fill scales with 1.0f / valid UE4M3 byte (0x38 = 1.0 in E4M3)
    CUDA_OK(cudaMemset(dSA, 0x38, std::max<size_t>(max_sa_bytes, 256)));
    CUDA_OK(cudaMemset(dSB, 0x38, std::max<size_t>(max_sb_bytes, 256)));
    float one = 1.0f;
    void *dOneA = nullptr, *dOneB = nullptr;
    CUDA_OK(cudaMalloc(&dOneA, sizeof(float)));
    CUDA_OK(cudaMalloc(&dOneB, sizeof(float)));
    CUDA_OK(cudaMemcpy(dOneA, &one, sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dOneB, &one, sizeof(float), cudaMemcpyHostToDevice));

    std::printf("{\n  \"gpu\": \"%s\",\n  \"sm\": %d,\n  \"vram_mib\": %llu,\n  \"results\": [\n",
                prop.name, sm, static_cast<unsigned long long>(total_b >> 20));

    for (size_t idx = 0; idx < shapes.size(); ++idx) {
        const auto& s = shapes[idx];
        const int warmup = (s.N >= 100000) ? 3 : 5;
        const int iters  = (s.N >= 100000) ? 10 : 25;
        const int m_int8 = round_up(s.B, 16);
        const int m_fp8  = round_up(s.B, 16);
        const int m_fp4  = round_up(s.B, 16);

        double bf16_us = bench_lt_gemm(
            lt, dWS, ws_bytes, dA, dB, dC, nullptr, nullptr,
            s.N, s.B, s.K, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
            CUBLAS_COMPUTE_32F, CUDA_R_32F, false, false, warmup, iters);

        double int8_us = bench_lt_gemm(
            lt, dWS, ws_bytes, dA, dB, dC, nullptr, nullptr,
            s.N, m_int8, s.K, CUDA_R_8I, CUDA_R_8I, CUDA_R_32I,
            CUBLAS_COMPUTE_32I, CUDA_R_32I, false, false, warmup, iters);

        double fp8_us = -1.0;
        double nvfp4_us = -1.0;
        if (sm >= 89) {
            fp8_us = bench_lt_gemm(
                lt, dWS, ws_bytes, dA, dB, dC, dOneA, dOneB,
                s.N, m_fp8, s.K, CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_16BF,
                CUBLAS_COMPUTE_32F, CUDA_R_32F, false, true, warmup, iters);
        }
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
        if (sm >= 100) {
            nvfp4_us = bench_lt_gemm(
                lt, dWS, ws_bytes, dA, dB, dC, dSA, dSB,
                s.N, m_fp4, s.K, CUDA_R_4F_E2M1, CUDA_R_4F_E2M1, CUDA_R_16BF,
                CUBLAS_COMPUTE_32F, CUDA_R_32F, true, false, warmup, iters);
        }
#endif

        const char* winner = "bf16";
        double best_us = bf16_us;
        if (int8_us > 0.0 && (best_us <= 0.0 || int8_us < best_us)) { best_us = int8_us; winner = "int8"; }
        if (fp8_us  > 0.0 && (best_us <= 0.0 || fp8_us  < best_us)) { best_us = fp8_us;  winner = "fp8";  }
        if (nvfp4_us > 0.0 && (best_us <= 0.0 || nvfp4_us < best_us)) { best_us = nvfp4_us; winner = "nvfp4"; }

        double speedup = (bf16_us > 0.0 && best_us > 0.0) ? (bf16_us / best_us) : 0.0;
        double flops = 2.0 * static_cast<double>(s.B) * s.N * s.K;
        double tflops = (best_us > 0.0) ? (flops / (best_us * 1e6)) : 0.0;

        std::printf(
            "    {\"shape\": \"%s\", \"B\": %d, \"N\": %d, \"K\": %d, "
            "\"bf16_us\": %.2f, \"int8_us\": %.2f, \"fp8_us\": %.2f, \"nvfp4_us\": %.2f, "
            "\"winner\": \"%s\", \"speedup_vs_bf16\": %.2f, \"winner_tflops\": %.2f}%s\n",
            s.name, s.B, s.N, s.K, bf16_us, int8_us, fp8_us, nvfp4_us,
            winner, speedup, tflops, (idx + 1 < shapes.size()) ? "," : "");
    }
    std::printf("  ]\n}\n");

    cudaFree(dOneA); cudaFree(dOneB);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    cudaFree(dSA); cudaFree(dSB); cudaFree(dWS);
    cublasLtDestroy(lt);
    return 0;
}
