#pragma once
// Universal IQ/s8tc/BF16-TC matmul dispatcher, DFlash2 draft/commit, and CUDA graph capture.

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
inline void Qwen4IQEngine::convert_fp8_weight(const GMat& W, uint8_t* dst, float* scale) {
    if (W.is_s8tc) {
        int n_tiles = (W.N + 15) >> 4;
        int total_w = n_tiles * (W.K >> 5);
        if (W.fp8_scale <= 0.0f) {
            CUDA_CHECK(cudaMemsetAsync(d_fp8_w_amax_u32, 0, sizeof(uint32_t), stream));
            int blk_r = std::min(512, (total_w + 3) / 4);
            #define CALL_WA_S8(GT) k_s8tc_amax_reduce<GT><<<blk_r, 128, 0, stream>>>(W.ptr, d_fp8_w_amax_u32, W.N, W.K)
            DISPATCH_S8TC_TYPE(W.gtype, CALL_WA_S8);
            #undef CALL_WA_S8
        }
        #define CALL_DQ_S8FP8(GT) k_dequant_s8tc_to_fp8<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(             W.ptr, dst, W.fp8_scale, d_fp8_w_amax_u32, scale, W.N, W.K, W.N)
        DISPATCH_S8TC_TYPE(W.gtype, CALL_DQ_S8FP8);
        #undef CALL_DQ_S8FP8
    } else {
        int64_t nw = (int64_t)W.N * W.K;
        if (W.fp8_scale > 0.0f) {
            int blk_q = (int)std::min<int64_t>(1024, ((nw >> 3) + 255) / 256 + 1);
            k_bf16_to_fp8_static<<<blk_q, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(W.ptr), dst, W.fp8_scale, scale, nw);
        } else {
            CUDA_CHECK(cudaMemsetAsync(d_fp8_w_amax_u32, 0, sizeof(uint32_t), stream));
            int blk_r = (int)std::min<int64_t>(256, ((nw >> 3) + 255) / 256 + 1);
            k_bf16_amax_reduce<<<blk_r, 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(W.ptr), d_fp8_w_amax_u32, nw);
            int blk_q = (int)std::min<int64_t>(1024, ((nw >> 3) + 255) / 256 + 1);
            k_bf16_to_fp8_quant<<<blk_q, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(W.ptr), dst, d_fp8_w_amax_u32, scale, W.N, W.N, W.K);
        }
    }
}
#endif

// ========================================================================
// Universal Matrix Multiply Dispatcher (Wave 4.5: s8tc_packed + BF16-TC + cuBLAS BF16-TC!)
// ========================================================================
inline bool Qwen4IQEngine::matmul_fp8_lt_blackwell(
    const GMat& W,
    const __nv_bfloat16* X_bf16,
    void* Y,
    int B, bool out_f32, bool reuse_x_fp8
) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    if (!apx_fp8_prefill || !lt_fp8_op_desc || out_f32 || d_pf_A_f16 == nullptr || d_pf_W_bf16 == nullptr) {
        return false;
    }
    const int B_pad = (B + 15) & ~15;
    if (B_pad <= 0 || B_pad > pf_chunk || (W.N & 15) != 0 || (W.K & 15) != 0 || W.K > 8192) {
        return false;
    }
    if ((size_t)W.N * (size_t)W.K > (size_t)12288 * 2048 * 2) {
        return false;
    }
    if (!W.is_s8tc && W.gtype != GGML_TYPE_BF16) {
        return false;
    }

    uint8_t* d_x_fp8 = reinterpret_cast<uint8_t*>(d_pf_A_f16);
    uint8_t* d_w_fp8 = reinterpret_cast<uint8_t*>(d_pf_W_bf16);

    // 1. Quantize X_bf16 -> FP8 E4M3 (skip when consecutive sibling projection reuses identical X!)
    if (!(reuse_x_fp8 && fp8_x_valid)) {
        CUDA_CHECK(cudaMemsetAsync(d_fp8_x_amax_u32, 0, sizeof(uint32_t), stream));
        int64_t nx = (int64_t)B * W.K;
        int blk_r = (int)std::min<int64_t>(256, ((nx >> 3) + 255) / 256 + 1);
        k_bf16_amax_reduce<<<blk_r, 256, 0, stream>>>(X_bf16, d_fp8_x_amax_u32, nx);
        int64_t nx_pad8 = ((int64_t)B_pad * W.K) >> 3;
        int blk_q = (int)std::min<int64_t>(1024, (nx_pad8 + 255) / 256 + 1);
        k_bf16_to_fp8_quant<<<blk_q, 256, 0, stream>>>(X_bf16, d_x_fp8, d_fp8_x_amax_u32, d_fp8_x_scale, B, B_pad, W.K);
    }

    const CachedWeight* cached = nullptr;
    if (d_fp8_weight_cache) {
        auto hit = fp8_weights.find(&W);
        if (hit != fp8_weights.end()) {
            const GMat& src = hit->second.source;
            if (src.ptr == W.ptr && src.N == W.N && src.K == W.K && src.gtype == W.gtype &&
                src.is_s8tc == W.is_s8tc && src.fp8_scale == W.fp8_scale) cached = &hit->second;
        }
    }
    if (cached) {
        d_w_fp8 = cached->data;
        // The shared Lt descriptor always reads this address, including on graph replay.
        CUDA_CHECK(cudaMemcpyAsync(d_fp8_w_scale, cached->scale, sizeof(float), cudaMemcpyDeviceToDevice, stream));
    } else {
        convert_fp8_weight(W, d_w_fp8, d_fp8_w_scale);
    }

    // 3. cuBLASLt FP8 E4M3 x FP8 E4M3 -> BF16 (FP32 accum, cached heuristic algo)
    cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
    if (cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_8F_E4M3, W.K, W.N, W.K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_8F_E4M3, W.K, B_pad, W.K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_16BF, W.N, B_pad, W.N) != CUBLAS_STATUS_SUCCESS) {
        if (aDesc) cublasLtMatrixLayoutDestroy(aDesc);
        if (bDesc) cublasLtMatrixLayoutDestroy(bDesc);
        if (cDesc) cublasLtMatrixLayoutDestroy(cDesc);
        return false;
    }

    uint64_t key = ((uint64_t)W.N << 40) | ((uint64_t)B_pad << 20) | (uint64_t)W.K;
    auto it = lt_fp8_algo_cache.find(key);
    cublasLtMatmulAlgo_t algo{};
    bool have_algo = (it != lt_fp8_algo_cache.end());
    if (have_algo) {
        algo = it->second;
    } else {
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws = lt_ws_bytes;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
        cublasLtMatmulHeuristicResult_t heur{};
        int ret = 0;
        if (cublasLtMatmulAlgoGetHeuristic(cublas_lt, lt_fp8_op_desc, aDesc, bDesc, cDesc, cDesc, pref, 1, &heur, &ret) == CUBLAS_STATUS_SUCCESS && ret > 0) {
            algo = heur.algo;
            lt_fp8_algo_cache.emplace(key, algo);
            have_algo = true;
        }
        cublasLtMatmulPreferenceDestroy(pref);
    }

    bool ok = false;
    if (have_algo) {
        float alpha = 1.0f, beta = 0.0f;
        ok = (cublasLtMatmul(
            cublas_lt, lt_fp8_op_desc, &alpha,
            d_w_fp8, aDesc, d_x_fp8, bDesc, &beta,
            Y, cDesc, Y, cDesc,
            &algo, d_lt_ws, lt_ws_bytes, stream) == CUBLAS_STATUS_SUCCESS);
    }
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatrixLayoutDestroy(bDesc);
    cublasLtMatrixLayoutDestroy(cDesc);
    return ok;
#else
    (void)W; (void)X_bf16; (void)Y; (void)B; (void)out_f32; (void)reuse_x_fp8;
    return false;
#endif
}

inline void Qwen4IQEngine::matmul_iq(
    const GMat& W,
    const __nv_bfloat16* X_bf16,
    const block_q8_1* X_q8,
    void* Y,
    int B, bool out_f32, bool allow_s8tc_drafter, bool exact_verify,
    bool reuse_x_fp8,
    cudaStream_t exec_stream
) {
    cudaStream_t s = (exec_stream != nullptr) ? exec_stream : stream;
    bool use_exact = exact_verify || (B <= 64);
    if (W.gtype == GGML_TYPE_BF16 && use_exact) {
        if (W.N <= 128 && (W.K & 7) == 0) {
            // High-occupancy 1-row/block BF16 MMV for small-N (gdn.ba [64, 2048] -> 64 blocks = 78% SM!)
            if (B == 1) {
                if (out_f32) k_bf16_mmv_1row_256<1, true> <<<dim3(W.N, 1), 256, 0, s>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                else         k_bf16_mmv_1row_256<1, false><<<dim3(W.N, 1), 256, 0, s>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
            } else {
                dim3 g(W.N, (B + 7) / 8);
                if (out_f32) k_bf16_mmv_1row_256<8, true> <<<g, 256, 0, s>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                else         k_bf16_mmv_1row_256<8, false><<<g, 256, 0, s>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
            }
            return;
        } else if (W.N <= 1024 && (W.K & 7) == 0) {
            // Small-N BF16 (e.g. mhc.down_inj 260x8192, attn.idx_qk 640x2048): use identical
            // 4-row uint4 MMV for both B=1 and B>1 so exact_path is 0-DIFF across B=1..128!
            if (B == 1) {
                dim3 g((W.N + 3) / 4, 1);
                if (out_f32) k_bf16_mmv_batched<1, true> <<<g, 128, 0, s>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                else         k_bf16_mmv_batched<1, false><<<g, 128, 0, s>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
            } else {
                dim3 g((W.N + 3) / 4, (B + 7) / 8);
                if (out_f32) k_bf16_mmv_batched<8, true> <<<g, 128, 0, s>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                else         k_bf16_mmv_batched<8, false><<<g, 128, 0, s>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
            }
            return;
        } else if ((W.K & 15) == 0) {
            // Native BF16 Tensor Core GEMV (100% 0-diff across B=1..128!)
            dim3 g((W.N + 15) / 16, (B + 7) / 8);
            if (out_f32) k_bf16_tc_16r_sk4<true> <<<g, 128, 0, s>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
            else         k_bf16_tc_16r_sk4<false><<<g, 128, 0, s>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
            return;
        } else if (B == 1) {
            dim3 g((W.N + 3) / 4, 1);
            if (out_f32) k_bf16_mmv_batched<1, true> <<<g, 128, 0, s>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
            else         k_bf16_mmv_batched<1, false><<<g, 128, 0, s>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
            return;
        } else {
            dim3 g((W.N + 3) / 4, (B + 7) / 8);
            if (out_f32) k_bf16_mmv_batched<8, true> <<<g, 128, 0, s>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
            else         k_bf16_mmv_batched<8, false><<<g, 128, 0, s>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
            return;
        }
    } else if (W.gtype == GGML_TYPE_F32 && use_exact) {
        if (B == 1) {
            dim3 g(W.N, 1);
            if (out_f32) k_f32_mmv_1row_256<1, true> <<<g, 256, 0, s>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, 1);
            else         k_f32_mmv_1row_256<1, false><<<g, 256, 0, s>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, 1);
            return;
        } else {
            dim3 g(W.N, (B + 7) / 8);
            if (out_f32) k_f32_mmv_1row_256<8, true> <<<g, 256, 0, s>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, B);
            else         k_f32_mmv_1row_256<8, false><<<g, 256, 0, s>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, B);
            return;
        }
    }

    // Wave 4.7: Coalesced 16x32 Tile-Major INT8-TC (guaranteed 0-diff across B=1, 8, 16, 32, 64, 128!)
    if (W.is_s8tc && X_q8 != nullptr && use_exact) {
        int n_tiles = (W.N + 15) >> 4;
        if (B == 1) {
            #define CALL_S8P_B1(GT) do { \
                if (W.K == 256) { \
                    if (gpu_sm_major >= 12) { \
                        int g = (n_tiles + 1) / 2; \
                        if (out_f32) k_s8tc_packed_32r_b1<GT, true> <<<g, 64, 0, s>>>(W.ptr, X_q8, Y, W.N, W.K); \
                        else         k_s8tc_packed_32r_b1<GT, false><<<g, 64, 0, s>>>(W.ptr, X_q8, Y, W.N, W.K); \
                    } else { \
                        int g = (n_tiles + 3) / 4; \
                        if (out_f32) k_s8tc_packed_64r_b1<GT, true> <<<g, 128, 0, s>>>(W.ptr, X_q8, Y, W.N, W.K); \
                        else         k_s8tc_packed_64r_b1<GT, false><<<g, 128, 0, s>>>(W.ptr, X_q8, Y, W.N, W.K); \
                    } \
                } else if ((W.N <= 512 && W.K >= 4096) || (W.N <= 128 && W.K >= 1024)) { \
                    if (out_f32) k_s8tc_packed_16r_sk8_b1<GT, true> <<<n_tiles, 256, 0, s>>>(W.ptr, X_q8, Y, W.N, W.K); \
                    else         k_s8tc_packed_16r_sk8_b1<GT, false><<<n_tiles, 256, 0, s>>>(W.ptr, X_q8, Y, W.N, W.K); \
                } else { \
                    if (out_f32) k_s8tc_packed_16r_sk4_b1<GT, true> <<<n_tiles, 128, 0, s>>>(W.ptr, X_q8, Y, W.N, W.K); \
                    else         k_s8tc_packed_16r_sk4_b1<GT, false><<<n_tiles, 128, 0, s>>>(W.ptr, X_q8, Y, W.N, W.K); \
                } \
            } while (0)
            DISPATCH_S8TC_TYPE(W.gtype, CALL_S8P_B1);
            #undef CALL_S8P_B1
            return;
        }
        auto launch_packed = [&](auto bt_tag) {
            constexpr int BT = decltype(bt_tag)::value;
            int gy = (B + BT * 8 - 1) / (BT * 8);
            #define CALL_S8P(GT) do { \
                if (W.K == 256) { \
                    int g = (n_tiles + 3) / 4; \
                    if (out_f32) k_s8tc_packed_64r<GT, BT, true>     <<<dim3(g, gy), 128, 0, s>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                    else         k_s8tc_packed_64r<GT, BT, false>    <<<dim3(g, gy), 128, 0, s>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                } else if ((W.N <= 512 && W.K >= 4096) || (W.N <= 128 && W.K >= 1024)) { \
                    if (out_f32) k_s8tc_packed_16r_sk8<GT, BT, true> <<<dim3(n_tiles, gy), 256, 0, s>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                    else         k_s8tc_packed_16r_sk8<GT, BT, false><<<dim3(n_tiles, gy), 256, 0, s>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                } else { \
                    if (out_f32) k_s8tc_packed_16r_sk4<GT, BT, true> <<<dim3(n_tiles, gy), 128, 0, s>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                    else         k_s8tc_packed_16r_sk4<GT, BT, false><<<dim3(n_tiles, gy), 128, 0, s>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                } \
            } while (0)
            DISPATCH_S8TC_TYPE(W.gtype, CALL_S8P);
            #undef CALL_S8P
        };
        if      (B <= 8)  launch_packed(std::integral_constant<int, 1>{});
        else if (B <= 16) launch_packed(std::integral_constant<int, 2>{});
        else              launch_packed(std::integral_constant<int, 4>{});
        return;
    }

    if (!W.is_s8tc && X_q8 != nullptr && B <= 8 && W.gtype != GGML_TYPE_BF16 && W.gtype != GGML_TYPE_F32) {
        if (allow_s8tc_drafter && B >= 2 && W.gtype == GGML_TYPE_Q4_0 && W.N >= 512 && W.K >= 512) {
            int g = (W.N + 15) / 16;
            if (out_f32) k_ggml_mmq_s8tc_b8_16r_sk4<GGML_TYPE_Q4_0, true> <<<g, 128, 0, s>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B);
            else         k_ggml_mmq_s8tc_b8_16r_sk4<GGML_TYPE_Q4_0, false><<<g, 128, 0, s>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B);
            return;
        }
        if (B >= 2 && W.K == 2048 && W.N >= 512) {
            #define CALL_MMVQ_SX(GT) do { \
                int g = (W.N + 15) / 16; \
                if (out_f32) k_ggml_mmvq_32_k2048_sx<GT, 8, 4, true> <<<g, 128, 0, s>>>(W.ptr, X_q8, Y, W.N, W.row_bytes, B); \
                else         k_ggml_mmvq_32_k2048_sx<GT, 8, 4, false><<<g, 128, 0, s>>>(W.ptr, X_q8, Y, W.N, W.row_bytes, B); \
            } while (0)
            DISPATCH_GGML_TYPE(W.gtype, CALL_MMVQ_SX);
            #undef CALL_MMVQ_SX
            return;
        }
        auto launch_mmvq = [&](auto b_tag) {
            constexpr int BT = decltype(b_tag)::value;
            #define CALL_MMVQ(GT) do { \
                if (W.K == 256) { \
                    int g = (W.N + 15) / 16; \
                    if (out_f32) k_ggml_mmvq_subwarp<GT, BT, 8, true><<<g, 128, 0, s>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    else         k_ggml_mmvq_subwarp<GT, BT, 8, false><<<g, 128, 0, s>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                } else if (W.K == 512) { \
                    int g = (W.N + 7) / 8; \
                    if (out_f32) k_ggml_mmvq_subwarp<GT, BT, 16, true><<<g, 128, 0, s>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    else         k_ggml_mmvq_subwarp<GT, BT, 16, false><<<g, 128, 0, s>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                } else if (W.N <= 512 && W.K >= 4096) { \
                    if (out_f32) k_ggml_mmvq_1row_256<GT, BT, true><<<W.N, 256, 0, s>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    else         k_ggml_mmvq_1row_256<GT, BT, false><<<W.N, 256, 0, s>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                } else { \
                    int g = (W.N + 3) / 4; \
                    if (out_f32) k_ggml_mmvq_32<GT, BT, true><<<g, 128, 0, s>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    else         k_ggml_mmvq_32<GT, BT, false><<<g, 128, 0, s>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                } \
            } while (0)
            DISPATCH_GGML_TYPE(W.gtype, CALL_MMVQ);
            #undef CALL_MMVQ
        };
        if (B == 1) launch_mmvq(std::integral_constant<int, 1>{});
        else        launch_mmvq(std::integral_constant<int, 8>{});
        return;
    }

    // P0 Blackwell FP8-E4M3 cuBLASLt Prefill Fast Path (2x Tensor Core TFLOPS + 2x less W/X DRAM traffic,
    // also avoids sm_120a CUBLAS_COMPUTE_16F 13.7x cliff on gdn_qkvz at B=65..127!)
    if (apx_fp8_prefill && !out_f32 && B > 64) {
        if (matmul_fp8_lt_blackwell(W, X_bf16, Y, B, out_f32, reuse_x_fp8)) {
            fp8_x_valid = true;
            return;
        }
    }
    fp8_x_valid = false;

    // Wave 4.6 Prefill (B > 64, or unpacked > 8):
    //   - out_f32==false & s8tc & K<=4096 -> 114-TFLOPS FP16-TC (CUBLAS_COMPUTE_16F, 1.8x faster on RTX 3090!)
    //   - out_f32==true (hc_down_inj, router, gdn.ba) or K>4096 -> exact FP32-accum BF16-TC (CUBLAS_COMPUTE_32F)!
    if ((gpu_sm_major < 12 || B < 512) && !out_f32 && W.is_s8tc && W.K <= 4096 && d_pf_A_f16 != nullptr) {
        size_t n_a = (size_t)B * W.K;
        k_bf16_to_half<<<(n_a + 1023) / 1024, 256, 0, stream>>>(X_bf16, d_pf_A_f16, n_a);
        int n_tiles = (W.N + 15) >> 4;
        int total_w = n_tiles * (W.K >> 5);
        half* W_h = reinterpret_cast<half*>(d_pf_W_bf16);
        #define CALL_DQ_S8H(GT) k_dequant_s8tc_to_half<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(W.ptr, W_h, W.N, W.K)
        DISPATCH_S8TC_TYPE(W.gtype, CALL_DQ_S8H);
        #undef CALL_DQ_S8H
        half al16 = __float2half(1.0f), be16 = __float2half(0.0f);
        CUBLAS_CHECK(cublasGemmEx(
            cublas_h,
            CUBLAS_OP_T, CUBLAS_OP_N,
            W.N, B, W.K,
            &al16,
            W_h,        CUDA_R_16F, W.K,
            d_pf_A_f16, CUDA_R_16F, W.K,
            &be16,
            Y,          CUDA_R_16F, W.N,
            CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ));
        size_t n_y = (size_t)B * W.N;
        k_half_to_bf16_inplace<<<(n_y + 1023) / 1024, 256, 0, stream>>>(Y, n_y);
        return;
    }

    const __nv_bfloat16* W_bf = nullptr;
    int N_eff = W.N;
    if (W.gtype == GGML_TYPE_BF16) {
        W_bf = reinterpret_cast<const __nv_bfloat16*>(W.ptr);
    } else if (W.gtype == GGML_TYPE_F32) {
        size_t nw = (size_t)W.N * W.K;
        k_f32_to_bf16<<<(nw + 1023) / 1024, 256, 0, stream>>>(reinterpret_cast<const float*>(W.ptr), d_pf_W_bf16, nw);
        W_bf = d_pf_W_bf16;
    } else if (W.is_s8tc) {
        // Pad hc_down_inj N=260 -> 264 (multiple of 8) so cuBLAS hits BF16 Tensor Cores (3x faster!)
        if (W.N == 260 && out_f32) N_eff = 264;
        int n_tiles = (W.N + 15) >> 4;
        int total_w = n_tiles * (W.K >> 5);
        #define CALL_DQ_S8BF(GT) k_dequant_s8tc_to_bf16<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(W.ptr, d_pf_W_bf16, W.N, W.K, N_eff)
        DISPATCH_S8TC_TYPE(W.gtype, CALL_DQ_S8BF);
        #undef CALL_DQ_S8BF
        W_bf = d_pf_W_bf16;
    } else {
        int total_sb = W.N * (W.K >> 8);
        int dq_g = (total_sb + 3) / 4;
        half* W_h = reinterpret_cast<half*>(d_pf_W_bf16);
        #define CALL_DQ(GT) k_dequant_mat_to_half<GT><<<dq_g, 128, 0, stream>>>(W.ptr, W_h, W.N, W.K, W.row_bytes)
        DISPATCH_GGML_TYPE(W.gtype, CALL_DQ);
        #undef CALL_DQ
        size_t nw = (size_t)W.N * W.K;
        k_half_to_bf16_inplace<<<(nw + 1023) / 1024, 256, 0, stream>>>(d_pf_W_bf16, nw);
        W_bf = d_pf_W_bf16;
    }

    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(
        cublas_h,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N_eff, B, W.K,
        &alpha,
        W_bf,   CUDA_R_16BF, W.K,
        X_bf16, CUDA_R_16BF, W.K,
        &beta,
        Y, out_f32 ? CUDA_R_32F : CUDA_R_16BF, N_eff,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    ));
}

// ========================================================================
// DFlash2 Context Commit + Draft Block (165 MiB VRAM + 0-VRAM UVA codebooks!)
// ========================================================================
inline void Qwen4IQEngine::dflash2_commit_ctx(int n_tok, const int* pos_ptr, int base_pos_imm, int taps_off, const int32_t* d_acc_nodes) {
    if (!has_dflash || n_tok <= 0) return;
    const __nv_bfloat16* taps_ptr = d_df_taps + (size_t)taps_off * 10240;
    bool need_q8 = (n_tok <= 64);
    if (d_acc_nodes != nullptr && need_q8 && d_phase_arena != nullptr &&
        phase_arena_bytes >= (size_t)n_tok * 10240 * sizeof(__nv_bfloat16)) {
        __nv_bfloat16* gathered = reinterpret_cast<__nv_bfloat16*>(d_phase_arena);
        k_df_gather_taps_batch_q8<<<dim3(n_tok, 10240 / 128), 128, 0, stream>>>(
            taps_ptr, d_acc_nodes, gathered, d_df_q8_10240);
        taps_ptr = gathered;
    } else if (need_q8) {
        k_quantize_bf16_to_q8_1<<<dim3(n_tok, 10240 / 128), 128, 0, stream>>>(taps_ptr, d_df_q8_10240, 10240);
    }
    matmul_iq(df_fc, taps_ptr, need_q8 ? d_df_q8_10240 : nullptr, d_df_ctx_h, n_tok, false);
    k_df_plain_rmsnorm_q8<<<n_tok, 256, 0, stream>>>(d_df_ctx_h, df_hnorm, d_df_ctx_h, need_q8 ? d_df_q8_2048 : nullptr);
    for (int l = 0; l < DF_NUM_LAYERS; ++l) {
        // Rows 2048..2560 of df_layers[l].qkv are K[256] + V[256] = 512 rows!
        GMat kv_m = df_layers[l].qkv.slice_rows(2048, 512);
        matmul_iq(kv_m, d_df_ctx_h, need_q8 ? d_df_q8_2048 : nullptr, d_df_ctx_kv, n_tok, false);
        k_df_store_ctx_kv<<<dim3(n_tok, 2), 128, 0, stream>>>(
            d_df_ctx_kv, df_layers[l].k_norm, d_df_k_cache[l], d_df_v_cache[l], pos_ptr, base_pos_imm);
    }
    if (pos_ptr == nullptr) df_ctx_len = base_pos_imm + n_tok;
}

inline void Qwen4IQEngine::dflash2_draft_body(const int* ctx_len_ptr, int ctx_len_imm, bool tree_mode, int tree_vt) {
    if (!embed_on_demand) {
        k_df_embed_block_iq<<<8, 256, 0, stream>>>(d_df_anchor, d_embed, d_df_x);
    }
    k_df_plain_rmsnorm_q8<<<8, 256, 0, stream>>>(d_df_x, df_layers[0].in_norm, d_df_xn, nullptr);

    for (int l = 0; l < DF_NUM_LAYERS; ++l) {
        const auto& dl = df_layers[l];
        GMat ac_m{reinterpret_cast<const uint8_t*>(dl.aconv_proj), GGML_TYPE_BF16, 512, 2048, 4096, 512*4096, false};
        matmul_iq(ac_m, d_df_xn, nullptr, d_df_coeffs, 8, false);
        k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_xn, d_df_coeffs, dl.aconv_base, d_df_c1, d_df_q8_2048, 0);

        matmul_iq(dl.qkv, d_df_c1, d_df_q8_2048, d_df_qkv, 8, false, true);
        k_df_attn_q8<<<dim3(8, 16), 128, 0, stream>>>(
            d_df_qkv, dl.q_norm, dl.k_norm, d_df_k_cache[l], d_df_v_cache[l], d_df_attn, ctx_len_ptr, ctx_len_imm);
        k_quantize_bf16_to_q8_1<<<dim3(8, 2048 / 128), 128, 0, stream>>>(d_df_attn, d_df_q8_2048, 2048);
        matmul_iq(dl.o, d_df_attn, d_df_q8_2048, d_df_o, 8, false, true);

        k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_o, d_df_coeffs, dl.aconv_base, d_df_c1, nullptr, 1);
        k_df_add_rmsnorm_q8<<<8, 256, 0, stream>>>(d_df_c1, d_df_x, dl.post_norm, d_df_xn, nullptr);

        GMat mc_m{reinterpret_cast<const uint8_t*>(dl.mconv_proj), GGML_TYPE_BF16, 512, 2048, 4096, 512*4096, false};
        matmul_iq(mc_m, d_df_xn, nullptr, d_df_coeffs, 8, false);
        k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_xn, d_df_coeffs, dl.mconv_base, d_df_c1, d_df_q8_2048, 0);
        matmul_iq(dl.gu, d_df_c1, d_df_q8_2048, d_df_gu, 8, false, true);
        k_df_swiglu_6144_q8<<<dim3(8, 192), 32, 0, stream>>>(d_df_gu, d_df_q8_6144);
        matmul_iq(dl.dn, nullptr, d_df_q8_6144, d_df_dn, 8, false, true);

        k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_dn, d_df_coeffs, dl.mconv_base, d_df_c1, nullptr, 1);
        const __nv_bfloat16* next_n = (l + 1 < DF_NUM_LAYERS) ? df_layers[l + 1].in_norm : df_norm;
        k_df_add_rmsnorm_q8<<<8, 256, 0, stream>>>(d_df_c1, d_df_x, next_n, d_df_xn, (l + 1 == DF_NUM_LAYERS) ? d_df_q8_2048 : nullptr);
    }

    // Wave 4: Coalesced INT8-TC DFlash2 Top-16 LM-Head (0.38 ms on Q4_0 copy, 0.58 ms on packed Q6_K!)
    if (d_df_lm_q4 != nullptr) {
        k_df_lmhead_topk16_stage1_packed<GGML_TYPE_Q4_0><<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(
            d_df_lm_q4, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, df_vocab_limit);
    } else if (w_lm_head.is_s8tc) {
        #define CALL_DFLM_P(GT) k_df_lmhead_topk16_stage1_packed<GT><<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, df_vocab_limit)
        DISPATCH_S8TC_TYPE(w_lm_head.gtype, CALL_DFLM_P);
        #undef CALL_DFLM_P
    } else {
        switch (w_lm_head.gtype) {
            case GGML_TYPE_Q6_K:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q6_K>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
            case GGML_TYPE_Q8_0:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q8_0>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
            case GGML_TYPE_Q4_K:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q4_K>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
            case GGML_TYPE_Q5_K:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q5_K>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
            case GGML_TYPE_IQ4_XS: k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_IQ4_XS><<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
            default: fprintf(stderr, "Unsupported lm_head gtype %u\n", w_lm_head.gtype); std::exit(1);
        }
    }
    k_df_lmhead_topk16_stage2_iq<<<7, 128, 0, stream>>>(d_df_part_v, d_df_part_i, d_df_top16_v, d_df_top16_i);

    GMat hp_m{reinterpret_cast<const uint8_t*>(df_sel_hproj), GGML_TYPE_BF16, 256, 2048, 4096, 256*4096, false};
    matmul_iq(hp_m, d_df_xn + HIDDEN_SIZE, nullptr, d_df_hproj, 7, false);
    if (tree_mode) {
        const int tvt = (tree_vt > 0) ? tree_vt : df_verify_T;
        q4iq::k_df_build_skinny_tree_batch_iq<<<1, 32, 0, stream>>>(
            d_df_anchor, d_df_top16_i, d_df_top16_v, d_df_hproj,
            d_df_pred_cb, d_df_succ_cb, d_tree_plans, d_tok_ids,
            /*B_slots=*/1, /*target_n=*/tvt, /*tree_temp=*/df_tree_temp,
            /*max_branch_root=*/df_tree_branch_root, /*max_branch_inner=*/df_tree_branch_inner,
            /*out_stride=*/tvt,
            /*out_flat_toks=*/nullptr,
            /*out_flat_parent=*/d_tree_parent,
            /*out_flat_depth=*/d_tree_depth,
            /*out_flat_anc_mask=*/d_tree_anc_mask,
            /*out_flat_rope_pos=*/d_tree_rope_pos,
            /*out_flat_kv_pos=*/nullptr,
            /*d_slot_base_pos=*/d_pos);
    } else {
        k_df_selector_greedy_iq<<<1, 512, 0, stream>>>(
            d_df_anchor, d_df_top16_i, d_df_top16_v, d_df_hproj, d_df_pred_cb, d_df_succ_cb, d_df_block, d_df_probs);
    }
}

// ========================================================================
// Batched Multi-Slot DFlash2 Top-16 LM-Head, Draft Body, & Context Commit
// Shares ONE weight read of DFlash2 layers + d_df_lm_q4 (272.8 MiB) across B_slots!
// ========================================================================
// Single-pass (gy=1) Batched Multi-Slot DFlash2 Top-16 LM-Head:
// Each block processes tile_idx = blockIdx.x, blockIdx.x + gridDim.x, ... ONCE from HBM
// while partitioning M = B_slots * 7 tokens evenly across its 4 warps (disjoint SMEM, 0 cross-warp merge).
// Keeps SMEM <= 36 KB (even at B_slots=32, M=224) and 0 B local spill on sm_121a.
template<int GTYPE, int BT, int W_CHUNKS = 1>
__global__ void __launch_bounds__(128) k_df_lmhead_topk16_stage1_packed_batch(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,  // [M, 64] where M = B_slots * 7
    float* __restrict__ part_vals,        // [M, DF_TOPK_BLOCKS_IQ, 16]
    int* __restrict__ part_ids,           // [M, DF_TOPK_BLOCKS_IQ, 16]
    int M,
    int vocab_limit = VOCAB_SIZE
) {
    constexpr int W_TILE_M = BT * 8;
    constexpr int W_MAX_M  = W_TILE_M * W_CHUNKS;

    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int base_per_w = M >> 2;
    int rem_w      = M & 3;
    int m_off      = wid * base_per_w + (wid < rem_w ? wid : rem_w);
    int loc_M      = base_per_w + (wid < rem_w ? 1 : 0);
    if (loc_M <= 0) return;

    constexpr int n_blks = 64;
    constexpr size_t TB  = s8tc_tile_bytes<GTYPE>();
    int n_tiles = (vocab_limit + 15) >> 4;

    __shared__ float s_v[4][W_MAX_M][16];
    __shared__ int   s_i[4][W_MAX_M][16];
    __shared__ float s_min[4][W_MAX_M];
    __shared__ int   s_min_pos[4][W_MAX_M];
    __shared__ float s_tile[4][8][16];

    if (lane < 16) {
        for (int s = 0; s < loc_M; ++s) { s_v[wid][s][lane] = -1e30f; s_i[wid][s][lane] = 0; }
    }
    for (int s = lane; s < loc_M; s += 32) { s_min[wid][s] = -1e30f; s_min_pos[wid][s] = 0; }
    __syncwarp();

    auto process_tile = [&](int tile_idx) {
        int row0 = tile_idx * 16;
        const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
        #pragma unroll
        for (int ch = 0; ch < W_CHUNKS; ++ch) {
            int ch_off = ch * W_TILE_M;
            if (ch_off >= loc_M) break;
            int ch_M = min(W_TILE_M, loc_M - ch_off);
            const block_q8_1* X_ch = X_q8 + (size_t)(m_off + ch_off) * n_blks;

            float acc[BT][4];
            #pragma unroll
            for (int bt = 0; bt < BT; ++bt) acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;
            for (int blk = 0; blk < n_blks; ++blk) {
                mma_packed_tile_step<GTYPE, BT>(tp + (size_t)blk * TB, X_ch, n_blks, blk, ch_M, lane, gid, gth, acc);
            }
            #pragma unroll
            for (int bt = 0; bt < BT; ++bt) {
                int b_base = bt * 8;
                if (b_base >= ch_M) break;
                int sub_B = min(8, ch_M - b_base);
                int t0 = 2 * gth + 0, t1 = 2 * gth + 1;
                bool beat = false;
                if (t0 < sub_B) {
                    float mn = s_min[wid][ch_off + b_base + t0];
                    if (acc[bt][0] > mn || acc[bt][2] > mn) beat = true;
                }
                if (t1 < sub_B) {
                    float mn = s_min[wid][ch_off + b_base + t1];
                    if (acc[bt][1] > mn || acc[bt][3] > mn) beat = true;
                }
                if (__any_sync(0xFFFFFFFFu, beat)) {
                    if (t0 < sub_B) { s_tile[wid][t0][gid] = acc[bt][0]; s_tile[wid][t0][gid + 8] = acc[bt][2]; }
                    if (t1 < sub_B) { s_tile[wid][t1][gid] = acc[bt][1]; s_tile[wid][t1][gid + 8] = acc[bt][3]; }
                    __syncwarp();
                    if (lane < sub_B) {
                        int s = ch_off + b_base + lane;
                        float mn = s_min[wid][s];
                        int mp = s_min_pos[wid][s];
                        for (int r = 0; r < 16; ++r) {
                            int gr = row0 + r;
                            if (gr >= VOCAB_SIZE) break;
                            float val = s_tile[wid][lane][r];
                            if (val > mn) {
                                s_v[wid][s][mp] = val;
                                s_i[wid][s][mp] = gr;
                                float nm = s_v[wid][s][0]; int nmi = 0;
                                #pragma unroll
                                for (int k = 1; k < 16; ++k) if (s_v[wid][s][k] < nm) { nm = s_v[wid][s][k]; nmi = k; }
                                mn = nm; mp = nmi;
                            }
                        }
                        s_min[wid][s] = mn;
                        s_min_pos[wid][s] = mp;
                    }
                    __syncwarp();
                }
            }
        }
    };

    for (int tile_idx = blockIdx.x; tile_idx < n_tiles; tile_idx += gridDim.x) {
        process_tile(tile_idx);
    }
    if (vocab_limit < 248096 && blockIdx.x < 4) {
        int sp_tile = (248032 / 16) + blockIdx.x;
        if (sp_tile >= n_tiles) process_tile(sp_tile);
    }

    if (lane < 16) {
        for (int s = 0; s < loc_M; ++s) {
            size_t dst = ((size_t)(m_off + s) * DF_TOPK_BLOCKS_IQ + blockIdx.x) * 16 + lane;
            part_vals[dst] = s_v[wid][s][lane];
            part_ids[dst]  = s_i[wid][s][lane];
        }
    }
}

struct DfBatchDraftGraphEntry {
    const Qwen4IQEngine* eng = nullptr;
    const uint8_t*       arena = nullptr;
    const int64_t*       out_blocks = nullptr;
    const uint8_t*       lm_ptr = nullptr;
    int                  B_slots = 0;
    int                  vt = 0;
    int                  vocab_limit = 0;
    bool                 tree_mode = false;
    cudaGraphExec_t      exec = nullptr;
};

inline std::vector<DfBatchDraftGraphEntry>& df_batch_draft_graph_cache() {
    static std::vector<DfBatchDraftGraphEntry> cache;
    return cache;
}

inline void clear_df_batch_draft_graphs(const Qwen4IQEngine* eng = nullptr) {
    auto& cache = df_batch_draft_graph_cache();
    size_t w = 0;
    for (size_t i = 0; i < cache.size(); ++i) {
        if (eng == nullptr || cache[i].eng == eng) {
            if (cache[i].exec) cudaGraphExecDestroy(cache[i].exec);
        } else {
            cache[w++] = cache[i];
        }
    }
    cache.resize(w);
}

inline bool dflash2_draft_body_batch(
    Qwen4IQEngine& eng,
    int B_slots,
    int vt,
    const int* h_lanes,
    const int* h_ctx_lens,
    const int64_t* h_anchors,
    int64_t* d_out_blocks,
    bool tree_mode
) {
    if (!eng.has_dflash || B_slots <= 0 || B_slots > Qwen4IQEngine::MAX_BATCH_SLOTS || vt < 2 || vt > 8) return false;
    const int T = B_slots * 8;
    const int M = B_slots * 7;
    auto al256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };

    // Carve zero-extra-VRAM scratch from eng.d_phase_arena (idle before target forward!).
    size_t off = 0;
    const size_t off_anchors  = off; off += al256((size_t)B_slots * sizeof(int64_t));
    const size_t off_lanes    = off; off += al256((size_t)B_slots * sizeof(int));
    const size_t off_ctxlens  = off; off += al256((size_t)B_slots * sizeof(int));
    const size_t off_x        = off; off += al256((size_t)T * HIDDEN_SIZE * sizeof(__nv_bfloat16));
    const size_t off_xn       = off; off += al256((size_t)T * HIDDEN_SIZE * sizeof(__nv_bfloat16));
    const size_t off_q8_2048  = off; off += al256((size_t)T * 64 * sizeof(block_q8_1));
    const size_t base_union   = off;

    // Phase A: 5 DFlash2 layers scratch
    size_t pa = base_union;
    const size_t off_c1       = pa; pa += al256((size_t)T * HIDDEN_SIZE * sizeof(__nv_bfloat16));
    const size_t off_coeffs   = pa; pa += al256((size_t)T * 512 * sizeof(__nv_bfloat16));
    const size_t off_qkv      = pa; pa += al256((size_t)T * 2560 * sizeof(__nv_bfloat16));
    const size_t off_attn     = pa; pa += al256((size_t)T * HIDDEN_SIZE * sizeof(__nv_bfloat16));
    const size_t off_o        = pa; pa += al256((size_t)T * HIDDEN_SIZE * sizeof(__nv_bfloat16));
    const size_t off_gu       = pa; pa += al256((size_t)T * 12288 * sizeof(__nv_bfloat16));
    const size_t off_dn       = pa; pa += al256((size_t)T * HIDDEN_SIZE * sizeof(__nv_bfloat16));
    const size_t off_q8_6144  = pa; pa += al256((size_t)T * 192 * sizeof(block_q8_1));
    const size_t off_anc_emb  = pa; pa += al256((size_t)B_slots * HIDDEN_SIZE * sizeof(__nv_bfloat16));

    // Phase B: Batched LM-Head + CandidateSelector scratch (disjoint lifetime from Phase A)
    size_t pb = base_union;
    const size_t off_xn_lm    = pb; pb += al256((size_t)M * HIDDEN_SIZE * sizeof(__nv_bfloat16));
    const size_t off_q8_lm    = pb; pb += al256((size_t)M * 64 * sizeof(block_q8_1));
    const size_t off_hproj    = pb; pb += al256((size_t)M * 256 * sizeof(__nv_bfloat16));
    const size_t off_part_v   = pb; pb += al256((size_t)M * DF_TOPK_BLOCKS_IQ * 16 * sizeof(float));
    const size_t off_part_i   = pb; pb += al256((size_t)M * DF_TOPK_BLOCKS_IQ * 16 * sizeof(int));
    const size_t off_top16_v  = pb; pb += al256((size_t)M * 16 * sizeof(float));
    const size_t off_top16_i  = pb; pb += al256((size_t)M * 16 * sizeof(int64_t));

    const size_t total_need = std::max(pa, pb);
    if (eng.d_phase_arena == nullptr || eng.phase_arena_bytes < total_need) return false;

    uint8_t* arena = eng.d_phase_arena;
    int64_t*       d_anc      = reinterpret_cast<int64_t*>(arena + off_anchors);
    int*           d_lanes    = reinterpret_cast<int*>(arena + off_lanes);
    int*           d_ctxlens  = reinterpret_cast<int*>(arena + off_ctxlens);
    __nv_bfloat16* d_x        = reinterpret_cast<__nv_bfloat16*>(arena + off_x);
    __nv_bfloat16* d_xn       = reinterpret_cast<__nv_bfloat16*>(arena + off_xn);
    block_q8_1*    d_q8_2048  = reinterpret_cast<block_q8_1*>(arena + off_q8_2048);

    __nv_bfloat16* d_c1       = reinterpret_cast<__nv_bfloat16*>(arena + off_c1);
    __nv_bfloat16* d_coeffs   = reinterpret_cast<__nv_bfloat16*>(arena + off_coeffs);
    __nv_bfloat16* d_qkv      = reinterpret_cast<__nv_bfloat16*>(arena + off_qkv);
    __nv_bfloat16* d_attn     = reinterpret_cast<__nv_bfloat16*>(arena + off_attn);
    __nv_bfloat16* d_o        = reinterpret_cast<__nv_bfloat16*>(arena + off_o);
    __nv_bfloat16* d_gu       = reinterpret_cast<__nv_bfloat16*>(arena + off_gu);
    __nv_bfloat16* d_dn       = reinterpret_cast<__nv_bfloat16*>(arena + off_dn);
    block_q8_1*    d_q8_6144  = reinterpret_cast<block_q8_1*>(arena + off_q8_6144);
    __nv_bfloat16* d_anc_emb  = reinterpret_cast<__nv_bfloat16*>(arena + off_anc_emb);

    __nv_bfloat16* d_xn_lm    = reinterpret_cast<__nv_bfloat16*>(arena + off_xn_lm);
    block_q8_1*    d_q8_lm    = reinterpret_cast<block_q8_1*>(arena + off_q8_lm);
    __nv_bfloat16* d_hproj    = reinterpret_cast<__nv_bfloat16*>(arena + off_hproj);
    float*         d_part_v   = reinterpret_cast<float*>(arena + off_part_v);
    int*           d_part_i   = reinterpret_cast<int*>(arena + off_part_i);
    float*         d_top16_v  = reinterpret_cast<float*>(arena + off_top16_v);
    int64_t*       d_top16_i  = reinterpret_cast<int64_t*>(arena + off_top16_i);

    // Stage metadata into pinned h_io for truly asynchronous H2D DMA (zero host sync!)
    for (int b = 0; b < B_slots; ++b) {
        eng.h_io->batch_toks[b]  = h_anchors[b];
        eng.h_io->batch_slots[b] = h_lanes[b];
        eng.h_io->batch_pos[b]   = h_ctx_lens[b];
    }
    CUDA_CHECK(cudaMemcpyAsync(d_anc,     eng.h_io->batch_toks,  (size_t)B_slots * sizeof(int64_t), cudaMemcpyHostToDevice, eng.stream));
    CUDA_CHECK(cudaMemcpyAsync(d_lanes,   eng.h_io->batch_slots, (size_t)B_slots * sizeof(int),     cudaMemcpyHostToDevice, eng.stream));
    CUDA_CHECK(cudaMemcpyAsync(d_ctxlens, eng.h_io->batch_pos,   (size_t)B_slots * sizeof(int),     cudaMemcpyHostToDevice, eng.stream));

    auto emit_gpu_body = [&]() {
        // 1. Embed [B_slots, 8] blocks (anchor + 7x MASK)
        if (!eng.embed_on_demand) {
            k_df_embed_block_batch_iq<<<dim3(8, B_slots), 256, 0, eng.stream>>>(d_anc, eng.d_embed, d_x);
        } else {
            k_df_scatter_anchor_mask_batch_iq<<<dim3(8, B_slots), 256, 0, eng.stream>>>(d_anc_emb, eng.d_df_mask7, d_x);
        }

        k_df_plain_rmsnorm_q8<<<T, 256, 0, eng.stream>>>(d_x, eng.df_layers[0].in_norm, d_xn, nullptr);

        // 2. Run all 5 DFlash2 layers ONCE across T = B_slots * 8 tokens (1 shared weight read!)
        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            const auto& dl = eng.df_layers[l];
            GMat ac_m{reinterpret_cast<const uint8_t*>(dl.aconv_proj), GGML_TYPE_BF16, 512, 2048, 4096, 512*4096, false};
            eng.matmul_iq(ac_m, d_xn, nullptr, d_coeffs, T, false, false, /*exact_verify=*/true);
            k_df_grouped_conv_batch_q8<<<dim3(8, B_slots), 256, 0, eng.stream>>>(d_xn, d_coeffs, dl.aconv_base, d_c1, d_q8_2048, 0);

            eng.matmul_iq(dl.qkv, d_c1, d_q8_2048, d_qkv, T, false, true, /*exact_verify=*/true);
            k_df_attn_batch_q8<<<dim3(8, 16, B_slots), 128, 0, eng.stream>>>(
                d_qkv, dl.q_norm, dl.k_norm, eng.d_df_k_cache_all[l], eng.d_df_v_cache_all[l], d_attn, d_lanes, d_ctxlens);
            k_quantize_bf16_to_q8_1<<<dim3(T, 2048 / 128), 128, 0, eng.stream>>>(d_attn, d_q8_2048, 2048);
            eng.matmul_iq(dl.o, d_attn, d_q8_2048, d_o, T, false, true, /*exact_verify=*/true);

            k_df_grouped_conv_batch_q8<<<dim3(8, B_slots), 256, 0, eng.stream>>>(d_o, d_coeffs, dl.aconv_base, d_c1, nullptr, 1);
            k_df_add_rmsnorm_q8<<<T, 256, 0, eng.stream>>>(d_c1, d_x, dl.post_norm, d_xn, nullptr);

            GMat mc_m{reinterpret_cast<const uint8_t*>(dl.mconv_proj), GGML_TYPE_BF16, 512, 2048, 4096, 512*4096, false};
            eng.matmul_iq(mc_m, d_xn, nullptr, d_coeffs, T, false, false, /*exact_verify=*/true);
            k_df_grouped_conv_batch_q8<<<dim3(8, B_slots), 256, 0, eng.stream>>>(d_xn, d_coeffs, dl.mconv_base, d_c1, d_q8_2048, 0);
            eng.matmul_iq(dl.gu, d_c1, d_q8_2048, d_gu, T, false, true, /*exact_verify=*/true);
            k_df_swiglu_6144_q8<<<dim3(T, 192), 32, 0, eng.stream>>>(d_gu, d_q8_6144);
            eng.matmul_iq(dl.dn, nullptr, d_q8_6144, d_dn, T, false, true, /*exact_verify=*/true);

            k_df_grouped_conv_batch_q8<<<dim3(8, B_slots), 256, 0, eng.stream>>>(d_dn, d_coeffs, dl.mconv_base, d_c1, nullptr, 1);
            const __nv_bfloat16* next_n = (l + 1 < DF_NUM_LAYERS) ? eng.df_layers[l + 1].in_norm : eng.df_norm;
            k_df_add_rmsnorm_q8<<<T, 256, 0, eng.stream>>>(d_c1, d_x, next_n, d_xn, (l + 1 == DF_NUM_LAYERS) ? d_q8_2048 : nullptr);
        }

        // 3. Gather draft positions k=1..7 of all B_slots into contiguous [M = B_slots * 7] arrays
        k_df_gather_draft7_q8_bf16<<<dim3(7, B_slots), 256, 0, eng.stream>>>(d_xn, d_q8_2048, d_xn_lm, d_q8_lm);

        // 4. Single-pass (gy=1) Batched Top-16 LM-Head: reads d_df_lm_q4 (272.8 MiB) EXACTLY ONCE for all M tokens!
        auto launch_packed_lm = [&](auto bt_tag, auto ch_tag, const uint8_t* w_ptr, uint32_t gtype) {
            constexpr int BT       = decltype(bt_tag)::value;
            constexpr int W_CHUNKS = decltype(ch_tag)::value;
            #define CALL_DFLM_PB(GT) k_df_lmhead_topk16_stage1_packed_batch<GT, BT, W_CHUNKS><<<DF_TOPK_BLOCKS_IQ, 128, 0, eng.stream>>>(w_ptr, d_q8_lm, d_part_v, d_part_i, M, eng.df_vocab_limit)
            DISPATCH_S8TC_TYPE(gtype, CALL_DFLM_PB);
            #undef CALL_DFLM_PB
        };
        if (eng.d_df_lm_q4 != nullptr) {
            if      (M <= 32)  launch_packed_lm(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, eng.d_df_lm_q4, GGML_TYPE_Q4_0);
            else if (M <= 64)  launch_packed_lm(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{}, eng.d_df_lm_q4, GGML_TYPE_Q4_0);
            else if (M <= 96)  launch_packed_lm(std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{}, eng.d_df_lm_q4, GGML_TYPE_Q4_0);
            else if (M <= 128) launch_packed_lm(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{}, eng.d_df_lm_q4, GGML_TYPE_Q4_0);
            else               launch_packed_lm(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, eng.d_df_lm_q4, GGML_TYPE_Q4_0);
        } else if (eng.w_lm_head.is_s8tc) {
            if      (M <= 32)  launch_packed_lm(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, eng.w_lm_head.ptr, eng.w_lm_head.gtype);
            else if (M <= 64)  launch_packed_lm(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{}, eng.w_lm_head.ptr, eng.w_lm_head.gtype);
            else if (M <= 96)  launch_packed_lm(std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{}, eng.w_lm_head.ptr, eng.w_lm_head.gtype);
            else if (M <= 128) launch_packed_lm(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{}, eng.w_lm_head.ptr, eng.w_lm_head.gtype);
            else               launch_packed_lm(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, eng.w_lm_head.ptr, eng.w_lm_head.gtype);
        } else {
            for (int b = 0; b < B_slots; ++b) {
                const block_q8_1* xb = d_q8_lm + (size_t)b * 7 * 64;
                float* pv = d_part_v + (size_t)b * 7 * DF_TOPK_BLOCKS_IQ * 16;
                int*   pi = d_part_i + (size_t)b * 7 * DF_TOPK_BLOCKS_IQ * 16;
                switch (eng.w_lm_head.gtype) {
                    case GGML_TYPE_Q6_K:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q6_K>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, eng.stream>>>(eng.w_lm_head.ptr, xb, pv, pi, eng.w_lm_head.row_bytes, eng.df_vocab_limit); break;
                    case GGML_TYPE_Q8_0:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q8_0>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, eng.stream>>>(eng.w_lm_head.ptr, xb, pv, pi, eng.w_lm_head.row_bytes, eng.df_vocab_limit); break;
                    case GGML_TYPE_Q4_K:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q4_K>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, eng.stream>>>(eng.w_lm_head.ptr, xb, pv, pi, eng.w_lm_head.row_bytes, eng.df_vocab_limit); break;
                    case GGML_TYPE_Q5_K:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q5_K>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, eng.stream>>>(eng.w_lm_head.ptr, xb, pv, pi, eng.w_lm_head.row_bytes, eng.df_vocab_limit); break;
                    case GGML_TYPE_IQ4_XS: k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_IQ4_XS><<<DF_TOPK_BLOCKS_IQ, 128, 0, eng.stream>>>(eng.w_lm_head.ptr, xb, pv, pi, eng.w_lm_head.row_bytes, eng.df_vocab_limit); break;
                    default: fprintf(stderr, "Unsupported lm_head gtype %u\n", eng.w_lm_head.gtype); std::exit(1);
                }
            }
        }
        k_df_lmhead_topk16_stage2_iq<<<M, 128, 0, eng.stream>>>(d_part_v, d_part_i, d_top16_v, d_top16_i);

        // 5. Batched CandidateSelector projection + deterministic greedy argmax walk (or skinny tree builder!)
        GMat hp_m{reinterpret_cast<const uint8_t*>(eng.df_sel_hproj), GGML_TYPE_BF16, 256, 2048, 4096, 256*4096, false};
        eng.matmul_iq(hp_m, d_xn_lm, nullptr, d_hproj, M, false, false, /*exact_verify=*/true);
        if (tree_mode) {
            q4iq::k_df_build_skinny_tree_batch_iq<<<B_slots, 32, 0, eng.stream>>>(
                d_anc, d_top16_i, d_top16_v, d_hproj,
                eng.d_df_pred_cb, eng.d_df_succ_cb, eng.d_tree_plans, d_out_blocks,
                /*B_slots=*/B_slots, /*target_n=*/vt, /*tree_temp=*/eng.df_tree_temp,
                /*max_branch_root=*/eng.df_tree_branch_root, /*max_branch_inner=*/eng.df_tree_branch_inner,
                /*out_stride=*/vt,
                /*out_flat_toks=*/nullptr,
                /*out_flat_parent=*/eng.d_tree_parent,
                /*out_flat_depth=*/eng.d_tree_depth,
                /*out_flat_anc_mask=*/eng.d_tree_anc_mask,
                /*out_flat_rope_pos=*/eng.d_tree_rope_pos,
                /*out_flat_kv_pos=*/eng.d_batch_pos,
                /*d_slot_base_pos=*/eng.d_tree_slot_base_pos);
        } else {
            k_df_selector_greedy_batch_iq<<<B_slots, 512, 0, eng.stream>>>(
                d_anc, d_top16_i, d_top16_v, d_hproj, eng.d_df_pred_cb, eng.d_df_succ_cb, d_out_blocks, nullptr, vt);
        }
    };

    if (eng.embed_on_demand) {
        for (int b = 0; b < B_slots; ++b) {
            const __nv_bfloat16* row = eng.cpu_get_embed_row(h_anchors[b]);
            std::memcpy(eng.h_embed_hyper_tmp + (size_t)b * HIDDEN_SIZE, row, HIDDEN_SIZE * sizeof(__nv_bfloat16));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_anc_emb, eng.h_embed_hyper_tmp,
                                   (size_t)B_slots * HIDDEN_SIZE * sizeof(__nv_bfloat16),
                                   cudaMemcpyHostToDevice, eng.stream));
    }

    // Per-(B_slots, vt) CUDA graph replay for the GPU body: d_anc, d_lanes, d_ctxlens are updated
    // via async H2D DMA above on every step so variable ctx_len / lanes / anchors remain 100% dynamic.
    static const bool allow_df_batch_cg = []() {
        const char* v = std::getenv("ZAKO_DF_BATCH_CUDAGRAPH");
        return !(v && v[0] == '0');
    }();
    const uint8_t* lm_key_ptr = (eng.d_df_lm_q4 != nullptr) ? eng.d_df_lm_q4 : eng.w_lm_head.ptr;
    const bool can_use_df_batch_cg = allow_df_batch_cg && !eng.embed_on_demand && !eng.in_graph_capture &&
                                     eng.profile_layers == 0 && eng.graph_df_draft != nullptr &&
                                     (eng.d_df_lm_q4 != nullptr || eng.w_lm_head.is_s8tc);
    if (can_use_df_batch_cg) {
        auto& cache = df_batch_draft_graph_cache();
        cudaGraphExec_t ge = nullptr;
        for (const auto& e : cache) {
            if (e.eng == &eng && e.arena == arena && e.out_blocks == d_out_blocks &&
                e.lm_ptr == lm_key_ptr && e.B_slots == B_slots && e.vt == vt &&
                e.vocab_limit == eng.df_vocab_limit && e.tree_mode == tree_mode) {
                ge = e.exec;
                break;
            }
        }
        if (ge == nullptr) {
            cudaGraph_t g = nullptr;
            eng.in_graph_capture = true;
            cudaError_t ce = cudaStreamBeginCapture(eng.stream, cudaStreamCaptureModeThreadLocal);
            if (ce == cudaSuccess) {
                emit_gpu_body();
                ce = cudaStreamEndCapture(eng.stream, &g);
            }
            eng.in_graph_capture = false;
            if (ce == cudaSuccess && g != nullptr) {
                ce = cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0);
                cudaGraphDestroy(g);
            }
            if (ce == cudaSuccess && ge != nullptr) {
                cache.push_back(DfBatchDraftGraphEntry{
                    &eng, arena, d_out_blocks, lm_key_ptr, B_slots, vt, eng.df_vocab_limit, tree_mode, ge
                });
            } else {
                cudaGetLastError();
                ge = nullptr;
            }
        }
        if (ge != nullptr) {
            CUDA_CHECK(cudaGraphLaunch(ge, eng.stream));
            return true;
        }
    }

    emit_gpu_body();
    return true;
}

// Batched DFlash2 context commit across all accepted tokens of B_slots (1 shared read of df_fc + 5x kv_m!)
inline bool dflash2_commit_ctx_batch(
    Qwen4IQEngine& eng,
    int total_acc,
    const int* h_src_rows,
    const int* h_lanes,
    const int* h_pos
) {
    if (!eng.has_dflash || total_acc <= 0 || total_acc > eng.pf_chunk) return false;
    auto al256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };

    size_t off = 0;
    const size_t off_src_rows = off; off += al256((size_t)total_acc * sizeof(int));
    const size_t off_lanes    = off; off += al256((size_t)total_acc * sizeof(int));
    const size_t off_pos      = off; off += al256((size_t)total_acc * sizeof(int));
    const size_t off_taps     = off; off += al256((size_t)total_acc * 10240 * sizeof(__nv_bfloat16));
    const size_t off_q8_10240 = off; off += al256((size_t)total_acc * 320 * sizeof(block_q8_1));
    const size_t off_q8_2048  = off; off += al256((size_t)total_acc * 64 * sizeof(block_q8_1));
    if (eng.d_phase_arena == nullptr || eng.phase_arena_bytes < off) return false;

    uint8_t* arena = eng.d_phase_arena;
    int*           d_src_rows = reinterpret_cast<int*>(arena + off_src_rows);
    int*           d_lanes    = reinterpret_cast<int*>(arena + off_lanes);
    int*           d_pos      = reinterpret_cast<int*>(arena + off_pos);
    __nv_bfloat16* d_taps     = reinterpret_cast<__nv_bfloat16*>(arena + off_taps);
    block_q8_1*    d_q8_10240 = reinterpret_cast<block_q8_1*>(arena + off_q8_10240);
    block_q8_1*    d_q8_2048  = reinterpret_cast<block_q8_1*>(arena + off_q8_2048);

    CUDA_CHECK(cudaMemcpyAsync(d_src_rows, h_src_rows, (size_t)total_acc * sizeof(int), cudaMemcpyHostToDevice, eng.stream));
    CUDA_CHECK(cudaMemcpyAsync(d_lanes,    h_lanes,    (size_t)total_acc * sizeof(int), cudaMemcpyHostToDevice, eng.stream));
    CUDA_CHECK(cudaMemcpyAsync(d_pos,      h_pos,      (size_t)total_acc * sizeof(int), cudaMemcpyHostToDevice, eng.stream));

    k_df_gather_taps_batch_q8<<<dim3(total_acc, 10240 / 128), 128, 0, eng.stream>>>(
        eng.d_df_taps, d_src_rows, d_taps, d_q8_10240);
    eng.matmul_iq(eng.df_fc, d_taps, d_q8_10240, eng.d_df_ctx_h, total_acc, false, false, /*exact_verify=*/true);
    k_df_plain_rmsnorm_q8<<<total_acc, 256, 0, eng.stream>>>(eng.d_df_ctx_h, eng.df_hnorm, eng.d_df_ctx_h, d_q8_2048);

    for (int l = 0; l < DF_NUM_LAYERS; ++l) {
        GMat kv_m = eng.df_layers[l].qkv.slice_rows(2048, 512);
        eng.matmul_iq(kv_m, eng.d_df_ctx_h, d_q8_2048, eng.d_df_ctx_kv, total_acc, false, false, /*exact_verify=*/true);
        k_df_store_ctx_kv_batch<<<dim3(total_acc, 2), 128, 0, eng.stream>>>(
            eng.d_df_ctx_kv, eng.df_layers[l].k_norm, eng.d_df_k_cache_all[l], eng.d_df_v_cache_all[l], d_lanes, d_pos);
    }
    return true;
}

// ========================================================================
// Capture CUDA Graphs for Zero-Overhead T=1/8/16/32/64 and DFlash2!
// ========================================================================
inline cudaGraphExec_t Qwen4IQEngine::ensure_df_draft_graph(int lane, bool tree_mode, int tree_vt) {
    if (!has_dflash || lane < 0 || lane >= max_slots) return nullptr;
    if (tree_mode) {
        const int tvt = (tree_vt > 0) ? tree_vt : df_verify_T;
        if (graph_df_draft_tree_slot[lane] != nullptr && graph_df_draft_tree_vt[lane] == tvt) {
            return graph_df_draft_tree_slot[lane];
        }
        if (graph_df_draft_tree_slot[lane] != nullptr) {
            cudaGraphExecDestroy(graph_df_draft_tree_slot[lane]);
            graph_df_draft_tree_slot[lane] = nullptr;
        }
        ensure_dflash_tree_buffers();
        bind_slot(lane);
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        in_graph_capture = true;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        dflash2_draft_body(d_df_ctx_len, 0, /*tree_mode=*/true, tvt);
        CUDA_CHECK(cudaStreamEndCapture(stream, &g));
        in_graph_capture = false;
        CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
        graph_df_draft_tree_slot[lane] = ge;
        graph_df_draft_tree_vt[lane] = tvt;
        return ge;
    }
    if (lane == 0 && graph_df_draft != nullptr) return graph_df_draft;
    if (graph_df_draft_slot[lane] != nullptr) return graph_df_draft_slot[lane];
    bind_slot(lane);
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    in_graph_capture = true;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    dflash2_draft_body(d_df_ctx_len, 0);
    CUDA_CHECK(cudaStreamEndCapture(stream, &g));
    in_graph_capture = false;
    CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphDestroy(g));
    graph_df_draft_slot[lane] = ge;
    return ge;
}

inline void Qwen4IQEngine::capture_graphs() {
    auto clr = [](cudaGraphExec_t& g) { if (g) { cudaGraphExecDestroy(g); g = nullptr; } };
    clr(graph_t1_dense);         clr(graph_t1_sparse);
    clr(graph_t1_ple_l0);        clr(graph_t1_ple_tail_dense); clr(graph_t1_ple_tail_sparse);
    clr(graph_t1_ple_tail_topk32_dense); clr(graph_t1_ple_tail_topk32_sparse);
    for (int k = 0; k < TV_PLE_N; ++k) {
        clr(graph_tv_ple_l0[k]); clr(graph_tv_ple_tail_dense[k]); clr(graph_tv_ple_tail_sparse[k]);
        clr(graph_tv_ple_tail_topk32_dense[k]); clr(graph_tv_ple_tail_topk32_sparse[k]);
    }
    clr(graph_t8_dense);         clr(graph_t8_sparse);
    clr(graph_t16_dense);        clr(graph_t16_sparse);
    clr(graph_t32_dense);        clr(graph_t32_sparse);
    clr(graph_t64_dense);        clr(graph_t64_sparse);
    clr(graph_t128_dense);       clr(graph_t128_sparse);
    clr(graph_df_draft);
    clr(graph_df_draft_tree);
    for (int s = 0; s < MAX_BATCH_SLOTS; ++s) {
        clr(graph_df_draft_slot[s]);
        clr(graph_df_draft_tree_slot[s]);
        graph_df_draft_tree_vt[s] = 0;
    }
    clear_df_batch_draft_graphs(this);
    clr(graph_df_verify_dense);  clr(graph_df_verify_sparse);
    for (int i = 0; i < 8; ++i) clr(graph_commit[i]);
    for (int l = 0; l < NUM_LAYERS; ++l) {
        if (l % 4 != 3) {
            for (int mb = 0; mb < 9; ++mb) g_l_pre[mb * 2 + 1][l] = nullptr;
        }
        for (int m = 0; m < 18; ++m) clr(g_l_pre[m][l]);
        for (int m = 0; m < 9; ++m) clr(g_l_lamq_sh[m][l]);
        for (int m = 0; m < 9; ++m) clr(g_l_moe[m][l]);
    }
    layer_graphs_captured = false;
    lamq_layer_graphs_captured = false;
    clear_batch_decode_graphs();

    auto cap = [&](auto fn) -> cudaGraphExec_t {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ex = nullptr;
        in_graph_capture = true;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        fn();
        CUDA_CHECK(cudaStreamEndCapture(stream, &g));
        in_graph_capture = false;
        CUDA_CHECK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
        return ex;
    };
    reset_state();
    int64_t dummy[256];
    for (int i = 0; i < 256; ++i) dummy[i] = 1;
    CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, dummy, (size_t)max_verify_T * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
    forward_target_body(1, false, false, d_pos, 0, true);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    reset_state();

    bool any_cpu_cold_layer = false;
    if (!use_lamq && use_cpu_cold_moe && vram_experts < total_experts) {
        for (int l = 0; l < NUM_LAYERS; ++l) {
            if (layers[l].is_pure_q4k_moe()) {
                any_cpu_cold_layer = true;
                break;
            }
        }
    }
    if (ple_on_demand && !embed_on_demand && !use_lamq && !any_cpu_cold_layer) {
        // GB10 / sm_121a split-graph decode & verify: L0 graph overlaps host PLE Q5_1 lookup,
        // then L1..39 + LM-Head run in a single zero-launch-overhead CUDA Graph!
        graph_t1_ple_l0          = cap([&]() { forward_target_body(1, false, false, d_pos, 0, false, false, nullptr, nullptr, nullptr, 0, 1); });
        graph_t1_ple_tail_dense  = cap([&]() { forward_target_body(1, false, false, d_pos, 0, true,  false, nullptr, nullptr, nullptr, 1, NUM_LAYERS); });
        graph_t1_ple_tail_sparse = cap([&]() { forward_target_body(1, false, true,  d_pos, 0, true,  false, nullptr, nullptr, nullptr, 1, NUM_LAYERS); });
        if (w_lm_head.is_s8tc) {
            graph_t1_ple_tail_topk32_dense  = cap([&]() { forward_target_body(1, false, false, d_pos, 0, true, false, nullptr, nullptr, nullptr, 1, NUM_LAYERS, true); });
            graph_t1_ple_tail_topk32_sparse = cap([&]() { forward_target_body(1, false, true,  d_pos, 0, true, false, nullptr, nullptr, nullptr, 1, NUM_LAYERS, true); });
        }
        for (int k = 0; k < TV_PLE_N; ++k) {
            int tb = TV_PLE_B[k];
            if (tb <= max_verify_T) {
                graph_tv_ple_l0[k]          = cap([&, tb]() { forward_target_body(tb, true, false, d_pos, 0, false, false, nullptr, nullptr, nullptr, 0, 1); });
                graph_tv_ple_tail_dense[k]  = cap([&, tb]() { forward_target_body(tb, true, false, d_pos, 0, true,  false, nullptr, nullptr, nullptr, 1, NUM_LAYERS); });
                graph_tv_ple_tail_sparse[k] = cap([&, tb]() { forward_target_body(tb, true, true,  d_pos, 0, true,  false, nullptr, nullptr, nullptr, 1, NUM_LAYERS); });
                if (w_lm_head.is_s8tc) {
                    graph_tv_ple_tail_topk32_dense[k]  = cap([&, tb]() { forward_target_body(tb, true, false, d_pos, 0, true, false, nullptr, nullptr, nullptr, 1, NUM_LAYERS, true); });
                    graph_tv_ple_tail_topk32_sparse[k] = cap([&, tb]() { forward_target_body(tb, true, true,  d_pos, 0, true, false, nullptr, nullptr, nullptr, 1, NUM_LAYERS, true); });
                }
            }
        }
    }
    if (!ple_on_demand) {
        graph_t1_dense  = cap([&]() { forward_target_body(1, false, false, d_pos, 0, true); });
        graph_t1_sparse = cap([&]() { forward_target_body(1, false, true,  d_pos, 0, true); });
        graph_t8_dense  = cap([&]() { forward_target_body(8, true,  false, d_pos, 0, true); });
        graph_t8_sparse = cap([&]() { forward_target_body(8, true,  true,  d_pos, 0, true); });
        if (max_verify_T >= 16) {
            graph_t16_dense  = cap([&]() { forward_target_body(16, true, false, d_pos, 0, true); });
            graph_t16_sparse = cap([&]() { forward_target_body(16, true, true,  d_pos, 0, true); });
        }
        if (max_verify_T >= 32) {
            graph_t32_dense  = cap([&]() { forward_target_body(32, true, false, d_pos, 0, true); });
            graph_t32_sparse = cap([&]() { forward_target_body(32, true, true,  d_pos, 0, true); });
        }
        if (max_verify_T >= 64) {
            graph_t64_dense  = cap([&]() { forward_target_body(64, true, false, d_pos, 0, true); });
            graph_t64_sparse = cap([&]() { forward_target_body(64, true, true,  d_pos, 0, true); });
        }
        if (max_verify_T >= 128) {
            graph_t128_dense  = cap([&]() { forward_target_body(128, true, false, d_pos, 0, true); });
            graph_t128_sparse = cap([&]() { forward_target_body(128, true, true,  d_pos, 0, true); });
        }
    }
    if (has_dflash) {
        graph_df_draft = cap([&]() { dflash2_draft_body(d_df_ctx_len, 0); });
        int vt = df_verify_T;
        df_verify_graph_T = vt;
        if (!ple_on_demand) {
        graph_df_verify_dense = cap([&, vt]() {
            dflash2_draft_body(d_df_ctx_len, 0);
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, d_df_block, vt * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
            forward_target_body(vt, true, false, d_pos, 0, true);
            k_df_pack_step_res<<<1, 32, 0, stream>>>(d_out_ids, d_df_block, d_step_out, vt);
        });
        graph_df_verify_sparse = cap([&, vt]() {
            dflash2_draft_body(d_df_ctx_len, 0);
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, d_df_block, vt * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
            forward_target_body(vt, true, true, d_pos, 0, true);
            k_df_pack_step_res<<<1, 32, 0, stream>>>(d_out_ids, d_df_block, d_step_out, vt);
        });
        }
    }
    for (int n_acc = 1; n_acc <= 8; ++n_acc) {
        graph_commit[n_acc - 1] = cap([&, n_acc]() { commit_verify_state_body(n_acc, d_pos, 0); });
    }
    if (!use_lamq && use_cpu_cold_moe && vram_experts < total_experts) {
        static constexpr int LG_B[5] = {1, 2, 4, 6, 8};
        for (int l = 0; l < NUM_LAYERS; ++l) {
            if (!layers[l].is_pure_q4k_moe()) continue;
            for (int mb = 0; mb < 5; ++mb) {
                int bsz = LG_B[mb];
                bool isv = (bsz > 1);
                g_l_pre[mb * 2 + 0][l] = cap([&, l, bsz, isv]() {
                    double dummy_pt0 = 0.0;
                    run_layer_pre_canonical(l, bsz, isv, false, true, true, d_pos, 0, false, true, true, false, dummy_pt0);
                });
                if (l % 4 == 3) {
                    g_l_pre[mb * 2 + 1][l] = cap([&, l, bsz, isv]() {
                        double dummy_pt0 = 0.0;
                        run_layer_pre_canonical(l, bsz, isv, true, true, true, d_pos, 0, false, true, true, false, dummy_pt0);
                    });
                } else {
                    g_l_pre[mb * 2 + 1][l] = g_l_pre[mb * 2 + 0][l];
                }
                g_l_moe[mb][l] = cap([&, l, bsz]() {
                    bool dummy_busy = false;
                    run_layer_moe_canonical(l, bsz, true, true, true, false, dummy_busy);
                });
            }
        }
        layer_graphs_captured = true;
    } else if (use_lamq && vram_experts < total_experts) {
        static constexpr int LG_B[9] = {1, 2, 4, 6, 8, 16, 32, 64, 128};
        const bool need_mirror = (exp_direct_fd >= 0);
        for (int l = 0; l < NUM_LAYERS; ++l) {
            for (int mb = 0; mb < 9; ++mb) {
                int bsz = LG_B[mb];
                if (bsz > max_verify_T) continue;
                bool isv = (bsz > 1);
                g_l_pre[mb * 2 + 0][l] = cap([&, l, bsz, isv, need_mirror]() {
                    double dummy_pt0 = 0.0;
                    run_layer_pre_canonical(l, bsz, isv, false, true, true, d_pos, 0, false, need_mirror, true, false, dummy_pt0);
                });
                if (l % 4 == 3) {
                    g_l_pre[mb * 2 + 1][l] = cap([&, l, bsz, isv, need_mirror]() {
                        double dummy_pt0 = 0.0;
                        run_layer_pre_canonical(l, bsz, isv, true, true, true, d_pos, 0, false, need_mirror, true, false, dummy_pt0);
                    });
                } else {
                    g_l_pre[mb * 2 + 1][l] = g_l_pre[mb * 2 + 0][l];
                }
                g_l_lamq_sh[mb][l] = cap([&, l, bsz]() {
                    run_layer_shared_expert_canonical(l, bsz, true, true, false);
                });
                g_l_moe[mb][l] = cap([&, l, bsz]() {
                    bool dummy_busy = false;
                    run_layer_routed_moe_canonical(l, bsz, true, true, true, false, dummy_busy, false);
                });
            }
        }
        if (d_lamq_miss_ptrs != nullptr) {
            for (int mb = 0; mb < 9; ++mb) {
                int bsz = LG_B[mb];
                if (bsz > max_verify_T) continue;
                if (g_lamq_moe_miss[mb]) { cudaGraphExecDestroy(g_lamq_moe_miss[mb]); g_lamq_moe_miss[mb] = nullptr; }
                g_lamq_moe_miss[mb] = cap([&, bsz]() {
                    bool dummy_busy = false;
                    run_layer_routed_moe_canonical(0, bsz, true, true, true, false, dummy_busy, true, d_lamq_miss_ptrs);
                });
            }
        }
        lamq_layer_graphs_captured = true;
    }
    graphs_captured = true;
    printf("CUDA Graphs captured (T=1..%d dense+sparse, pf_chunk=%d, commit[1..8]%s, df_vocab=%d)!\n",
           max_verify_T, pf_chunk, has_dflash ? ", DFlash2+Verify mega" : "", df_vocab_limit);
}

