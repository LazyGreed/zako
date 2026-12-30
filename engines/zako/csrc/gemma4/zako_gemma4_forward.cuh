#pragma once

inline bool gemma4_batch_invariant_enabled() {
    static const bool enabled = []() {
        const char* e = std::getenv("ZAKO_BATCH_INVARIANT");
        return e && std::string(e) == "1";
    }();
    return enabled;
}

// Empirically tuned on GB10 sm_121a: at B=16 decode (cnt ~ 1..2/expert), scalar cp.async
// (154.5 tok/s) beats m16n8k16 TC (139.6 tok/s) due to 256B coalesced K-reads and zero N-padding.
// Route TC to B >= 32 (prefill/large-batch where cnt fills N=8); ZAKO_GEMMA4_MOE_TC=2 forces B>=8, =0 disables.
inline int gemma4_moe_tc_mode() {
    static const int mode = []() {
        const char* e = std::getenv("ZAKO_GEMMA4_MOE_TC");
        if (!e) return 1;
        if (std::string(e) == "0") return 0;
        if (std::string(e) == "2") return 2;
        if (std::string(e) == "3") return 3;
        return 1;
    }();
    return mode;
}

inline int gemma4_device_sm_major() {
    static const int sm_major = []() {
        int dev = 0;
        int major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return 0;
        return major;
    }();
    return sm_major;
}

inline bool gemma4_moe_mxf4_supported() {
    if (gemma4_moe_tc_mode() != 3) return false;
    static const bool supported = []() {
        const int major = gemma4_device_sm_major();
        if (major >= 12) return true;
        std::fprintf(
            stderr,
            "[gemma4] WARNING: ZAKO_GEMMA4_MOE_TC=3 requires SM120+ (Blackwell), detected sm_%d; falling back to m16n8k16 TC kernel.\n",
            major
        );
        return false;
    }();
    return supported;
}

inline bool gemma4_moe_tc_enabled_for_batch(int B) {
    const int mode = gemma4_moe_tc_mode();
    if (mode == 0) return false;
    if (mode == 2) return B >= 8;
    return B >= 32;
}


#include "zako_gemma4_types.cuh"
#include <array>
#include <cstdint>
#include <cstdlib>

namespace gemma4 {

inline bool Gemma4Engine::gemm_f8_lt_blackwell(const float* X, const DeviceLinearF8& w, float* Y, int B_valid, int B_pad, bool reuse_x_fp8) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    if (!apx_fp8_prefill || !lt_fp8_op_desc || B_pad <= 0 || (B_pad & 15) != 0 || (w.N & 15) != 0 || (w.K & 15) != 0) {
        return false;
    }
    uint8_t* d_x_fp8 = reinterpret_cast<uint8_t*>(d_x_bf16);
    if (!reuse_x_fp8) {
        launch_quantize_f32_to_fp8(X, d_x_fp8, d_x_fp8_amax_u32, d_x_fp8_scale, B_valid, B_pad, w.K, stream);
    }

    cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
    cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_8F_E4M3, w.K, w.N, w.K);
    cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_8F_E4M3, w.K, B_pad, w.K);
    cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_32F, w.N, B_pad, w.N);

    uint64_t key = (static_cast<uint64_t>(w.N) << 40) | (static_cast<uint64_t>(B_pad) << 20) | static_cast<uint64_t>(w.K);
    auto it = lt_fp8_algo_cache.find(key);
    cublasLtMatmulAlgo_t algo{};
    bool have_algo = (it != lt_fp8_algo_cache.end());
    if (have_algo) {
        algo = it->second;
    } else {
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws = kLtWsBytes;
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
            w.weight, aDesc, d_x_fp8, bDesc, &beta,
            Y, cDesc, Y, cDesc,
            &algo, d_lt_ws, kLtWsBytes, stream) == CUBLAS_STATUS_SUCCESS);
        if (ok) {
            launch_mul_col_bf16_scale(Y, w.scale, B_valid, w.N, stream);
        }
    }
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatrixLayoutDestroy(bDesc);
    cublasLtMatrixLayoutDestroy(cDesc);
    return ok;
#else
    (void)X; (void)w; (void)Y; (void)B_valid; (void)B_pad; (void)reuse_x_fp8;
    return false;
#endif
}

inline void Gemma4Engine::gemm_f8_dispatch(const float* X, const DeviceLinearF8& w, float* Y, int B, bool reuse_x_fp8) {
    if (B >= 16) {
        int b_pad = (B + 15) & ~15;
        if (apx_fp8_prefill && B >= 64 && b_pad <= chunk_cap) {
            if (gemm_f8_lt_blackwell(X, w, Y, B, b_pad, reuse_x_fp8)) {
                return;
            }
        }
        launch_f32_to_bf16(X, d_x_bf16, static_cast<int64_t>(B) * w.K, stream);
        launch_dequant_f8_to_bf16(w.weight, w.scale, d_w_bf16, w.N, w.K, stream);
        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            w.N, B, w.K,
            &alpha,
            d_w_bf16, CUDA_R_16BF, w.K,
            d_x_bf16, CUDA_R_16BF, w.K,
            &beta,
            Y, CUDA_R_32F, w.N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        launch_gemm_f8(X, w.weight, w.scale, Y, B, w.N, w.K, stream);
    }
}

template <typename ActT>
inline bool Gemma4Engine::gemm_nvfp4_lt_blackwell(const ActT* X, const DeviceLinearNVFP4& w, float* Y, int B_valid, int B_mult16, bool reuse_x_fp4) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    if (!apx_nvfp4_prefill || !lt_nvfp4_op_desc || B_mult16 <= 0 || (B_mult16 & 15) != 0 || (w.N & 15) != 0 || (w.K & 63) != 0) {
        return false;
    }
    uint8_t* d_x_fp4 = reinterpret_cast<uint8_t*>(d_x_bf16);
    if (!reuse_x_fp4) {
        launch_quantize_to_nvfp4_swiz<ActT>(X, d_x_fp4, d_x_scale_swiz, B_valid, w.K, stream);
    }
    const uint8_t* pre_swiz = detail::engine_aux(this).nvfp4_scales.lookup(w.weight_scale);
    const uint8_t* a_scale_ptr = pre_swiz ? pre_swiz : d_w_scale_swiz;
    if (!pre_swiz) {
        launch_swizzle_nvfp4_scales(w.weight_scale, d_w_scale_swiz, w.N, w.K >> 4, stream);
    }
    cublasLtMatmulDescSetAttribute(
        lt_nvfp4_op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale_ptr, sizeof(a_scale_ptr));

    cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
    cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_4F_E2M1, w.K, w.N, w.K);
    cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_4F_E2M1, w.K, B_mult16, w.K);
    cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_32F, w.N, B_mult16, w.N);

    uint64_t key = (static_cast<uint64_t>(w.N) << 40) | (static_cast<uint64_t>(B_mult16) << 20) | static_cast<uint64_t>(w.K);
    auto it = lt_nvfp4_algo_cache.find(key);
    cublasLtMatmulAlgo_t algo{};
    bool have_algo = (it != lt_nvfp4_algo_cache.end());
    if (have_algo) {
        algo = it->second;
    } else {
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws = kLtWsBytes;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
        constexpr int kMaxHeur = 12;
        cublasLtMatmulHeuristicResult_t heurs[kMaxHeur]{};
        int ret = 0;
        if (cublasLtMatmulAlgoGetHeuristic(cublas_lt, lt_nvfp4_op_desc, aDesc, bDesc, cDesc, cDesc, pref, kMaxHeur, heurs, &ret) == CUBLAS_STATUS_SUCCESS && ret > 0) {
            int best_idx = 0;
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            if (ret > 1 && B_mult16 > 32 && B_mult16 <= 128 &&
                cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                cap_st == cudaStreamCaptureStatusNone) {
                float alpha_t = w.inv_global_scale, beta_t = 0.0f;
                cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
                    float best_ms = 1e30f;
                    for (int hi = 0; hi < std::min(ret, 4); ++hi) {
                        if (cublasLtMatmul(cublas_lt, lt_nvfp4_op_desc, &alpha_t,
                                w.weight_packed, aDesc, d_x_fp4, bDesc, &beta_t,
                                Y, cDesc, Y, cDesc,
                                &heurs[hi].algo, d_lt_ws, kLtWsBytes, stream) != CUBLAS_STATUS_SUCCESS) {
                            continue;
                        }
                        cudaEventRecord(ev0, stream);
                        bool ok_run = true;
                        for (int r = 0; r < 3; ++r) {
                            if (cublasLtMatmul(cublas_lt, lt_nvfp4_op_desc, &alpha_t,
                                    w.weight_packed, aDesc, d_x_fp4, bDesc, &beta_t,
                                    Y, cDesc, Y, cDesc,
                                    &heurs[hi].algo, d_lt_ws, kLtWsBytes, stream) != CUBLAS_STATUS_SUCCESS) {
                                ok_run = false;
                                break;
                            }
                        }
                        cudaEventRecord(ev1, stream);
                        if (!ok_run) continue;
                        if (cudaEventSynchronize(ev1) == cudaSuccess) {
                            float ms = 0.0f;
                            cudaEventElapsedTime(&ms, ev0, ev1);
                            if (ms < best_ms) {
                                best_ms = ms;
                                best_idx = hi;
                            }
                        }
                    }
                    cudaEventDestroy(ev0);
                    cudaEventDestroy(ev1);
                }
            }
            algo = heurs[best_idx].algo;
            lt_nvfp4_algo_cache.emplace(key, algo);
            have_algo = true;
        }
        cublasLtMatmulPreferenceDestroy(pref);
    }

    bool ok = false;
    if (have_algo) {
        float alpha = w.inv_global_scale, beta = 0.0f;
        ok = (cublasLtMatmul(
            cublas_lt, lt_nvfp4_op_desc, &alpha,
            w.weight_packed, aDesc, d_x_fp4, bDesc, &beta,
            Y, cDesc, Y, cDesc,
            &algo, d_lt_ws, kLtWsBytes, stream) == CUBLAS_STATUS_SUCCESS);
    }

    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatrixLayoutDestroy(bDesc);
    cublasLtMatrixLayoutDestroy(cDesc);
    return ok;
#else
    (void)X; (void)w; (void)Y; (void)B_valid; (void)B_mult16; (void)reuse_x_fp4;
    return false;
#endif
}

inline bool Gemma4Engine::gemm_nvfp4_dispatch(const float* X, const DeviceLinearNVFP4& w, float* Y, int B, bool reuse_x_fp4) {
    const bool swiz_inplace = detail::engine_aux(this).nvfp4_scales.is_inplace(w.weight_scale);
    if (apx_nvfp4_prefill && B >= 4) {
        int b_pad = (B + 15) & ~15;
        if (b_pad <= chunk_cap) {
            // Zero-remainder padded NVFP4 cublasLt: quantize_to_nvfp4_swiz handles B < b_pad via zero scales
            if (gemm_nvfp4_lt_blackwell<float>(X, w, Y, B, b_pad, reuse_x_fp4)) {
                return true;
            }
        }
    }
    if (B >= 16) {
        launch_f32_to_bf16(X, d_x_bf16, static_cast<int64_t>(B) * w.K, stream);
        launch_dequant_nvfp4_to_bf16(w.weight_packed, w.weight_scale, d_w_bf16, w.N, w.K, w.inv_global_scale, stream, swiz_inplace);
        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            w.N, B, w.K,
            &alpha,
            d_w_bf16, CUDA_R_16BF, w.K,
            d_x_bf16, CUDA_R_16BF, w.K,
            &beta,
            Y, CUDA_R_32F, w.N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        launch_gemm_nvfp4(X, w.weight_packed, w.weight_scale, Y, B, w.N, w.K, w.inv_global_scale, 1.0f, false, stream, swiz_inplace);
    }
    return false;
}

inline bool Gemma4Engine::gemm_nvfp4_bf16in_dispatch(const __nv_bfloat16* X_bf16, const DeviceLinearNVFP4& w, float* Y, int B, bool reuse_x_fp4) {
    int b_pad = (B + 15) & ~15;
    if (apx_nvfp4_prefill && B >= 8 && b_pad <= ((chunk_cap + 15) & ~15)) {
        float* dst = (b_pad == B) ? Y : d_exp_y_pad;
        if (gemm_nvfp4_lt_blackwell<__nv_bfloat16>(X_bf16, w, dst, B, b_pad, reuse_x_fp4)) {
            if (dst != Y) {
                CUDA_CHECK(cudaMemcpyAsync(
                    Y, dst, static_cast<size_t>(B) * w.N * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream));
            }
            return true;
        }
    }

    launch_dequant_nvfp4_to_bf16(w.weight_packed, w.weight_scale, d_w_bf16, w.N, w.K, w.inv_global_scale, stream);
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        w.N, B, w.K,
        &alpha,
        d_w_bf16, CUDA_R_16BF, w.K,
        X_bf16, CUDA_R_16BF, w.K,
        &beta,
        Y, CUDA_R_32F, w.N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    return false;
}

inline void Gemma4Engine::flash_attention_prefill_cublas(
    const DeviceLayer& dl, const LayerKVCache& kv,
    int B, int n_q_heads, int pos_offset,
    const int32_t* bidir_max_pos, KvFormat l_fmt)
{
    const int HD  = dl.head_dim;
    const int gqa = n_q_heads / dl.n_kv_heads;
    const float one  = 1.0f;
    const float zero = 0.0f;

    for (int q0 = 0; q0 < B; q0 += kFaQBlk) {
        int qb  = std::min(kFaQBlk, B - q0);
        int M_q = gqa * qb;
        int total_rows = n_q_heads * qb;

        fa_pack_q_bf16_kernel<<<total_rows, 256, 0, stream>>>(
            d_q, d_fa_q_bf16, d_fa_o_f32, d_fa_m_f32, d_fa_l_f32,
            q0, qb, n_q_heads, dl.n_kv_heads, HD, 1.0f);

        int q_pos_min = pos_offset + q0;
        int q_pos_max = pos_offset + q0 + qb - 1;
        int k_start = (kv.is_sliding && q_pos_min >= cfg.sliding_window)
            ? (q_pos_min - cfg.sliding_window + 1) : 0;
        int k_end = (kv.is_sliding && bidir_max_pos != nullptr)
            ? (pos_offset + B - 1) : q_pos_max;

        for (int k0 = k_start; k0 <= k_end; k0 += kFaKBlk) {
            int kb = std::min(kFaKBlk, k_end - k0 + 1);

            if (is_turbo_kv(l_fmt)) {
                const int g_grid = (dl.n_kv_heads * kb + 7) / 8;
                if (HD == 256) {
                    if (l_fmt == KvFormat::TURBO4) {
                        fa_gather_kv_bf16_turbo_kernel<256, 4><<<g_grid, 256, 0, stream>>>(
                            kv.k_cache, kv.v_cache, d_fa_k_bf16, d_fa_v_bf16,
                            k0, kb, dl.n_kv_heads, kv.cache_cap, kv.is_sliding,
                            kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                    } else {
                        fa_gather_kv_bf16_turbo_kernel<256, 3><<<g_grid, 256, 0, stream>>>(
                            kv.k_cache, kv.v_cache, d_fa_k_bf16, d_fa_v_bf16,
                            k0, kb, dl.n_kv_heads, kv.cache_cap, kv.is_sliding,
                            kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                    }
                } else {
                    if (l_fmt == KvFormat::TURBO4) {
                        fa_gather_kv_bf16_turbo_kernel<512, 4><<<g_grid, 256, 0, stream>>>(
                            kv.k_cache, kv.v_cache, d_fa_k_bf16, d_fa_v_bf16,
                            k0, kb, dl.n_kv_heads, kv.cache_cap, kv.is_sliding,
                            kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                    } else {
                        fa_gather_kv_bf16_turbo_kernel<512, 3><<<g_grid, 256, 0, stream>>>(
                            kv.k_cache, kv.v_cache, d_fa_k_bf16, d_fa_v_bf16,
                            k0, kb, dl.n_kv_heads, kv.cache_cap, kv.is_sliding,
                            kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                    }
                }
            } else if (l_fmt == KvFormat::FP8) {
                fa_gather_kv_bf16_kernel<true><<<dl.n_kv_heads * kb, 256, 0, stream>>>(
                    kv.k_cache, kv.v_cache, d_fa_k_bf16, d_fa_v_bf16,
                    k0, kb, dl.n_kv_heads, HD, kv.cache_cap, kv.is_sliding,
                    dl.k_scale, dl.v_scale,
                    kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
            } else {
                fa_gather_kv_bf16_kernel<false><<<dl.n_kv_heads * kb, 256, 0, stream>>>(
                    kv.k_cache, kv.v_cache, d_fa_k_bf16, d_fa_v_bf16,
                    k0, kb, dl.n_kv_heads, HD, kv.cache_cap, kv.is_sliding,
                    1.0f, 1.0f,
                    kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
            }

            // S[n_kv_heads, M_q, kb] = Q[n_kv_heads, M_q, HD] @ K[n_kv_heads, kb, HD]^T
            CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                kb, M_q, HD,
                &one,
                d_fa_k_bf16, CUDA_R_16BF, HD, static_cast<long long>(kb) * HD,
                d_fa_q_bf16, CUDA_R_16BF, HD, static_cast<long long>(M_q) * HD,
                &zero,
                d_fa_s_f32,  CUDA_R_32F,  kb, static_cast<long long>(M_q) * kb,
                dl.n_kv_heads,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

            // Online softmax + causal/sliding/vision-bidir mask + O rescale
            fa_online_softmax_kernel<<<total_rows, 256, 0, stream>>>(
                d_fa_s_f32, d_fa_p_bf16, d_fa_o_f32, d_fa_m_f32, d_fa_l_f32,
                pos_offset, q0, qb, k0, kb, HD, cfg.sliding_window, kv.is_sliding,
                kv.is_sliding ? bidir_max_pos : nullptr);

            // O[n_kv_heads, M_q, HD] += P[n_kv_heads, M_q, kb] @ V[n_kv_heads, kb, HD]
            CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                HD, M_q, kb,
                &one,
                d_fa_v_bf16, CUDA_R_16BF, HD, static_cast<long long>(kb) * HD,
                d_fa_p_bf16, CUDA_R_16BF, kb, static_cast<long long>(M_q) * kb,
                &one,
                d_fa_o_f32,  CUDA_R_32F,  HD, static_cast<long long>(M_q) * HD,
                dl.n_kv_heads,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }

        fa_finalize_out_kernel<<<total_rows, 256, 0, stream>>>(
            d_fa_o_f32, d_fa_l_f32, d_attn_out,
            q0, qb, n_q_heads, dl.n_kv_heads, HD);
    }
}

inline void Gemma4Engine::forward_device(
    int B, int pos_offset, const int32_t* pos_ptr,
    bool compute_logits, bool all_logits,
    const __nv_bfloat16* d_vis_emb, int n_vis, int vis_offset,
    const __nv_bfloat16* d_aud_emb, int n_aud, int aud_offset)
{
    const int D = cfg.hidden_size;
    const float embed_scale = std::sqrt(static_cast<float>(D));
    const float inv_sqrt_d  = 1.0f / embed_scale;

    auto& aux = detail::engine_aux(this);
    const bool do_prof = aux.profiler.enabled && (pos_ptr == nullptr) && (B >= 8) && (cfg.num_hidden_layers > 0);
    if (do_prof) {
        aux.profiler.ensure_init(cfg.num_hidden_layers);
    }

    {
        dim3 block(256);
        dim3 grid((D + 255) / 256, B);
        embed_lookup_bf16_kernel<<<grid, block, 0, stream>>>(
            d_embed_tokens, d_token_ids, d_h, B, D, cfg.vocab_size, embed_scale);
    }

    const bool use_bidir_vision =
        (d_vis_emb != nullptr && n_vis > 0 && vis_offset < n_vis && pos_ptr == nullptr && B > 1);
    const int32_t* active_bidir = nullptr;
    if (d_vis_emb != nullptr && n_vis > 0 && vis_offset < n_vis) {
        const int img_tok = vision ? vision->config().image_token_id : 258880;
        Gemma4VisionEncoder::scatter_vision_embeddings(
            d_h,
            d_vis_emb + static_cast<int64_t>(vis_offset) * D,
            d_token_ids,
            B,
            n_vis - vis_offset,
            D,
            stream,
            img_tok);
        if (use_bidir_vision) {
            build_vision_bidir_max_pos_kernel<<<(B + 255) / 256, 256, 0, stream>>>(
                d_token_ids, d_bidir_max_pos, B, pos_offset, img_tok);
            active_bidir = d_bidir_max_pos;
        }
    }

    if (d_aud_emb != nullptr && n_aud > 0 && aud_offset < n_aud) {
        const int aud_tok = vision ? vision->config().audio_token_id : 258881;
        Gemma4VisionEncoder::scatter_vision_embeddings(
            d_h,
            d_aud_emb + static_cast<int64_t>(aud_offset) * D,
            d_token_ids,
            B,
            n_aud - aud_offset,
            D,
            stream,
            aud_tok);
    }

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const DeviceLayer& dl = layers[l];
        const LayerKVCache& kv = kv_caches[l];
        const KvFormat l_fmt = layer_kv_format(l);
        const bool l_fp8 = (l_fmt == KvFormat::FP8);
        const int n_q_heads = dl.q_proj.N / dl.head_dim;

        // 1) Input RMSNorm
        launch_rmsnorm(d_h, dl.input_layernorm, d_h_norm, B, D, cfg.rms_norm_eps, 1.0f, stream);

        // 2) Q, K, V projections (F8_E4M3; Tensor Core BF16 GEMM for B >= 16)
        gemm_f8_dispatch(d_h_norm, dl.q_proj, d_q, B, false);
        gemm_f8_dispatch(d_h_norm, dl.k_proj, d_k, B, true);
        if (dl.v_proj.weight != nullptr) {
            gemm_f8_dispatch(d_h_norm, dl.v_proj, d_v, B, true);
        } else {
            // Global K==V: copy un-normed K projection output into V before K-norm/RoPE
            CUDA_CHECK(cudaMemcpyAsync(
                d_v, d_k, static_cast<size_t>(B) * dl.k_proj.N * sizeof(float),
                cudaMemcpyDeviceToDevice, stream));
        }

        // 3) Per-head Q-norm+RoPE, K-norm+RoPE, V-norm (unit RMSNorm, no RoPE)
        head_rmsnorm_rope_kernel<<<B * n_q_heads, 256, 0, stream>>>(
            d_q, dl.q_norm, B, n_q_heads, dl.head_dim, dl.rotary_dim,
            pos_offset, dl.rope_theta, cfg.rms_norm_eps, pos_ptr);
        head_rmsnorm_rope_kernel<<<B * dl.n_kv_heads, 256, 0, stream>>>(
            d_k, dl.k_norm, B, dl.n_kv_heads, dl.head_dim, dl.rotary_dim,
            pos_offset, dl.rope_theta, cfg.rms_norm_eps, pos_ptr);
        head_rmsnorm_rope_kernel<<<B * dl.n_kv_heads, 256, 0, stream>>>(
            d_v, nullptr, B, dl.n_kv_heads, dl.head_dim, 0,
            pos_offset, dl.rope_theta, cfg.rms_norm_eps, pos_ptr);

        // 4) Write K, V to cache (TurboQuant 3/4-bit, calibrated FP8 E4M3, or BF16)
        {
            if (is_turbo_kv(l_fmt)) {
                const int w_grid = (B * dl.n_kv_heads + 7) / 8;
                if (dl.head_dim == 256) {
                    if (l_fmt == KvFormat::TURBO4) {
                        write_kv_cache_turbo_kernel<256, 4><<<w_grid, 256, 0, stream>>>(
                            d_k, d_v, kv.k_cache, kv.v_cache,
                            B, dl.n_kv_heads, pos_offset, kv.cache_cap, kv.is_sliding, pos_ptr,
                            kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                    } else {
                        write_kv_cache_turbo_kernel<256, 3><<<w_grid, 256, 0, stream>>>(
                            d_k, d_v, kv.k_cache, kv.v_cache,
                            B, dl.n_kv_heads, pos_offset, kv.cache_cap, kv.is_sliding, pos_ptr,
                            kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                    }
                } else {
                    if (l_fmt == KvFormat::TURBO4) {
                        write_kv_cache_turbo_kernel<512, 4><<<w_grid, 256, 0, stream>>>(
                            d_k, d_v, kv.k_cache, kv.v_cache,
                            B, dl.n_kv_heads, pos_offset, kv.cache_cap, kv.is_sliding, pos_ptr,
                            kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                    } else {
                        write_kv_cache_turbo_kernel<512, 3><<<w_grid, 256, 0, stream>>>(
                            d_k, d_v, kv.k_cache, kv.v_cache,
                            B, dl.n_kv_heads, pos_offset, kv.cache_cap, kv.is_sliding, pos_ptr,
                            kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                    }
                }
            } else {
                int64_t total_kv = static_cast<int64_t>(B) * dl.n_kv_heads * dl.head_dim;
                int blocks = static_cast<int>((total_kv + 255) / 256);
                if (l_fp8) {
                    float inv_ks = (dl.k_scale > 0.0f) ? (1.0f / dl.k_scale) : 1.0f;
                    float inv_vs = (dl.v_scale > 0.0f) ? (1.0f / dl.v_scale) : 1.0f;
                    write_kv_cache_fp8_kernel<<<blocks, 256, 0, stream>>>(
                        d_k, d_v,
                        static_cast<uint8_t*>(kv.k_cache),
                        static_cast<uint8_t*>(kv.v_cache),
                        B, dl.n_kv_heads, dl.head_dim,
                        pos_offset, kv.cache_cap, kv.is_sliding,
                        inv_ks, inv_vs, pos_ptr,
                        kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                } else {
                    write_kv_cache_bf16_kernel<<<blocks, 256, 0, stream>>>(
                        d_k, d_v,
                        static_cast<__nv_bfloat16*>(kv.k_cache),
                        static_cast<__nv_bfloat16*>(kv.v_cache),
                        B, dl.n_kv_heads, dl.head_dim,
                        pos_offset, kv.cache_cap, kv.is_sliding, pos_ptr,
                        kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                }
            }
        }

        // 5) Attention (sliding W=1024 or global K==V, attn_scale = 1.0f for Gemma 4)
        if (do_prof) CUDA_CHECK(cudaEventRecord(aux.profiler.ev_attn_start[static_cast<size_t>(l)], stream));
        if (is_turbo_kv(l_fmt) && (dl.head_dim == 256 || dl.head_dim == 512)) {
            const int total_bh = B * n_q_heads;
            const int rot_grid = (total_bh + 7) / 8;
            // Rotate Q once: Q' = R Q = H D Q
            if (dl.head_dim == 256) {
                turbo_fwht_heads_kernel<256, false><<<rot_grid, 256, 0, stream>>>(d_q, total_bh);
            } else {
                turbo_fwht_heads_kernel<512, false><<<rot_grid, 256, 0, stream>>>(d_q, total_bh);
            }

            if ((B >= 16 || use_bidir_vision) && pos_ptr == nullptr) {
                // Prefill in rotated domain using cuBLAS BF16 Tensor Cores (O' = attn(Q', K', V'))
                flash_attention_prefill_cublas(dl, kv, B, n_q_heads, pos_offset, active_bidir, l_fmt);
            } else {
                // Decode (B=1) and Verify (B=2..15) via SplitK in rotated domain
                constexpr int kSplitK = 16;
                dim3 g_p1(total_bh, kSplitK);
                if (dl.head_dim == 256) {
                    if (l_fmt == KvFormat::TURBO4) {
                        gemma4_attn_splitk_phase1_turbo_kernel<256, 4, kSplitK><<<g_p1, 256, 0, stream>>>(
                            d_q, kv.k_cache, kv.v_cache, d_attn_split_m, d_attn_split_l, d_attn_split_out,
                            B, n_q_heads, dl.n_kv_heads,
                            pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                            1.0f, pos_ptr,
                            kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                    } else {
                        gemma4_attn_splitk_phase1_turbo_kernel<256, 3, kSplitK><<<g_p1, 256, 0, stream>>>(
                            d_q, kv.k_cache, kv.v_cache, d_attn_split_m, d_attn_split_l, d_attn_split_out,
                            B, n_q_heads, dl.n_kv_heads,
                            pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                            1.0f, pos_ptr,
                            kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                    }
                    gemma4_attn_splitk_phase2_kernel<256, kSplitK><<<total_bh, 256, 0, stream>>>(
                        d_attn_split_m, d_attn_split_l, d_attn_split_out, d_attn_out, total_bh);
                } else {
                    if (l_fmt == KvFormat::TURBO4) {
                        gemma4_attn_splitk_phase1_turbo_kernel<512, 4, kSplitK><<<g_p1, 256, 0, stream>>>(
                            d_q, kv.k_cache, kv.v_cache, d_attn_split_m, d_attn_split_l, d_attn_split_out,
                            B, n_q_heads, dl.n_kv_heads,
                            pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                            1.0f, pos_ptr,
                            kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                    } else {
                        gemma4_attn_splitk_phase1_turbo_kernel<512, 3, kSplitK><<<g_p1, 256, 0, stream>>>(
                            d_q, kv.k_cache, kv.v_cache, d_attn_split_m, d_attn_split_l, d_attn_split_out,
                            B, n_q_heads, dl.n_kv_heads,
                            pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                            1.0f, pos_ptr,
                            kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                    }
                    gemma4_attn_splitk_phase2_kernel<512, kSplitK><<<total_bh, 256, 0, stream>>>(
                        d_attn_split_m, d_attn_split_l, d_attn_split_out, d_attn_out, total_bh);
                }
            }

            // Inverse-rotate O once: O = R^T O' = D H O'
            if (dl.head_dim == 256) {
                turbo_fwht_heads_kernel<256, true><<<rot_grid, 256, 0, stream>>>(d_attn_out, total_bh);
            } else {
                turbo_fwht_heads_kernel<512, true><<<rot_grid, 256, 0, stream>>>(d_attn_out, total_bh);
            }
        } else if (B == 1 && !kv.is_sliding && dl.head_dim == 512 &&
            dl.n_kv_heads > 0 && (n_q_heads % dl.n_kv_heads) == 0 && (n_q_heads / dl.n_kv_heads) <= 8 &&
            use_flash_decode && flash_decode_scratch.valid()) {
            CUDA_CHECK(launch_gemma4_flash_decode(
                d_q, kv.k_cache, kv.v_cache, d_attn_out,
                flash_decode_scratch,
                B, n_q_heads, dl.n_kv_heads, dl.head_dim,
                pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                l_fp8,
                1.0f, dl.k_scale, dl.v_scale,
                pos_ptr, stream, 0, -1,
                kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs));
        } else if ((B >= 16 || use_bidir_vision) && pos_ptr == nullptr && (dl.head_dim == 256 || dl.head_dim == 512)) {
            flash_attention_prefill_cublas(dl, kv, B, n_q_heads, pos_offset, active_bidir, l_fmt);
        } else if (B >= 16 && (dl.head_dim == 256 || dl.head_dim == 512)) {
            if (dl.head_dim == 256) {
                int g_tiles = ((B + 7) / 8) * n_q_heads;
                if (l_fp8) {
                    gemma4_attention_prefill_tiled_kernel<256, true, 8><<<g_tiles, 256, 0, stream>>>(
                        d_q, kv.k_cache, kv.v_cache, d_attn_out,
                        B, n_q_heads, dl.n_kv_heads,
                        pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                        1.0f, dl.k_scale, dl.v_scale, pos_ptr,
                        kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs, active_bidir);
                } else {
                    gemma4_attention_prefill_tiled_kernel<256, false, 8><<<g_tiles, 256, 0, stream>>>(
                        d_q, kv.k_cache, kv.v_cache, d_attn_out,
                        B, n_q_heads, dl.n_kv_heads,
                        pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                        1.0f, 1.0f, 1.0f, pos_ptr,
                        kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs, active_bidir);
                }
            } else {
                int g_tiles = ((B + 3) / 4) * n_q_heads;
                if (l_fp8) {
                    gemma4_attention_prefill_tiled_kernel<512, true, 4><<<g_tiles, 256, 0, stream>>>(
                        d_q, kv.k_cache, kv.v_cache, d_attn_out,
                        B, n_q_heads, dl.n_kv_heads,
                        pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                        1.0f, dl.k_scale, dl.v_scale, pos_ptr,
                        kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs, active_bidir);
                } else {
                    gemma4_attention_prefill_tiled_kernel<512, false, 4><<<g_tiles, 256, 0, stream>>>(
                        d_q, kv.k_cache, kv.v_cache, d_attn_out,
                        B, n_q_heads, dl.n_kv_heads,
                        pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                        1.0f, 1.0f, 1.0f, pos_ptr,
                        kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs, active_bidir);
                }
            }
        } else if (dl.head_dim == 256 || dl.head_dim == 512) {
            constexpr int kSplitK = 16;
            int total_bh = B * n_q_heads;
            dim3 g_p1(total_bh, kSplitK);
            if (dl.head_dim == 256) {
                if (l_fp8) {
                    gemma4_attn_splitk_phase1_kernel<256, true, kSplitK><<<g_p1, 256, 0, stream>>>(
                        d_q, kv.k_cache, kv.v_cache, d_attn_split_m, d_attn_split_l, d_attn_split_out,
                        B, n_q_heads, dl.n_kv_heads,
                        pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                        1.0f, dl.k_scale, dl.v_scale, pos_ptr,
                        kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                } else {
                    gemma4_attn_splitk_phase1_kernel<256, false, kSplitK><<<g_p1, 256, 0, stream>>>(
                        d_q, kv.k_cache, kv.v_cache, d_attn_split_m, d_attn_split_l, d_attn_split_out,
                        B, n_q_heads, dl.n_kv_heads,
                        pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                        1.0f, 1.0f, 1.0f, pos_ptr,
                        kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                }
                gemma4_attn_splitk_phase2_kernel<256, kSplitK><<<total_bh, 256, 0, stream>>>(
                    d_attn_split_m, d_attn_split_l, d_attn_split_out, d_attn_out, total_bh);
            } else {
                if (l_fp8) {
                    gemma4_attn_splitk_phase1_kernel<512, true, kSplitK><<<g_p1, 256, 0, stream>>>(
                        d_q, kv.k_cache, kv.v_cache, d_attn_split_m, d_attn_split_l, d_attn_split_out,
                        B, n_q_heads, dl.n_kv_heads,
                        pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                        1.0f, dl.k_scale, dl.v_scale, pos_ptr,
                        kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                } else {
                    gemma4_attn_splitk_phase1_kernel<512, false, kSplitK><<<g_p1, 256, 0, stream>>>(
                        d_q, kv.k_cache, kv.v_cache, d_attn_split_m, d_attn_split_l, d_attn_split_out,
                        B, n_q_heads, dl.n_kv_heads,
                        pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                        1.0f, 1.0f, 1.0f, pos_ptr,
                        kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                }
                gemma4_attn_splitk_phase2_kernel<512, kSplitK><<<total_bh, 256, 0, stream>>>(
                    d_attn_split_m, d_attn_split_l, d_attn_split_out, d_attn_out, total_bh);
            }
        } else {
            size_t smem_bytes = (2 * dl.head_dim + 32) * sizeof(float);
            if (l_fp8) {
                gemma4_attention_kernel<true><<<B * n_q_heads, 256, smem_bytes, stream>>>(
                    d_q, kv.k_cache, kv.v_cache, d_attn_out,
                    B, n_q_heads, dl.n_kv_heads, dl.head_dim,
                    pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                    1.0f, dl.k_scale, dl.v_scale, pos_ptr,
                    kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs, active_bidir);
            } else {
                gemma4_attention_kernel<false><<<B * n_q_heads, 256, smem_bytes, stream>>>(
                    d_q, kv.k_cache, kv.v_cache, d_attn_out,
                    B, n_q_heads, dl.n_kv_heads, dl.head_dim,
                    pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                    1.0f, 1.0f, 1.0f, pos_ptr,
                    kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs, active_bidir);
            }
        }
        if (do_prof) CUDA_CHECK(cudaEventRecord(aux.profiler.ev_attn_end[static_cast<size_t>(l)], stream));

        // 6) Output projection + post_attention_layernorm + residual add
        gemm_f8_dispatch(d_attn_out, dl.o_proj, d_o_out, B);
        launch_rmsnorm_residual_add_scale(d_h, d_o_out, dl.post_attn_layernorm, B, D, cfg.rms_norm_eps, 1.0f, stream);

        // 7) Shared MLP branch (NVFP4 GeGLU; Tensor Core BF16 GEMM for B >= 16)
        launch_rmsnorm(d_h, dl.pre_ff_layernorm, d_h_norm, B, D, cfg.rms_norm_eps, 1.0f, stream);
        const bool used_fp4_gu = gemm_nvfp4_dispatch(d_h_norm, dl.mlp_gate, d_mlp_gate, B, false);
        gemm_nvfp4_dispatch(d_h_norm, dl.mlp_up, d_mlp_up, B, used_fp4_gu);
        {
            int n_act = B * dl.mlp_gate.N;
            geglu_tanh_kernel<<<(n_act + 255) / 256, 256, 0, stream>>>(d_mlp_gate, d_mlp_up, d_mlp_act, n_act);
        }
        gemm_nvfp4_dispatch(d_mlp_act, dl.mlp_down, d_mlp_out, B);
        if (dl.post_ff_layernorm_1 != nullptr) {
            launch_rmsnorm(d_mlp_out, dl.post_ff_layernorm_1, d_mlp_out, B, D, cfg.rms_norm_eps, 1.0f, stream);
        }

        // 8) MoE branch (Zero-CPU-sync GPU-native top-8 of 128 NVFP4 experts)
        // Complexity per layer (L=30, E=128, k=8, D=2816, I_moe=704):
        //   - Zero-sync grouped path (8 <= B <= moe_grouped_max_b, default 128):
        //       * Host syncs: 0 (vs O(L)=30 D2H syncs/chunk in serial loop)
        //       * Kernel launches: O(1) = 4/layer (vs O(E) <= 384/layer in serial loop)
        //       * Bucketing work: O(B*k + E) in 1 CTA (warp-aggregated shared atomics)
        //       * GEMM compute: O(B*k*D*I_moe) FLOPs; expert weight reads amortized by TILE_T=16
        //   - Large-chunk Blackwell cuBLASLt path (B > moe_grouped_max_b):
        //       * E[cnt_e] = B*k/E > 32 -> hits Blackwell NVFP4 Tensor Cores per expert
        //   - Small-batch warp-GEMV path (B < 8, decode B=1 & spec verify B=2..7):
        //       * 2 fixed-grid launches/layer, CUDA-Graph safe
        if (do_prof) CUDA_CHECK(cudaEventRecord(aux.profiler.ev_moe_start[static_cast<size_t>(l)], stream));
        if (dl.router_proj != nullptr && !dl.experts.empty()) {
            launch_rmsnorm(d_h, dl.router_scale, d_h_norm, B, D, cfg.rms_norm_eps, inv_sqrt_d, stream);
            {
                constexpr int kRouterWarps = 8;
                dim3 g_r((cfg.num_experts + kRouterWarps - 1) / kRouterWarps, B);
                moe_router_logits_parallel_kernel<<<g_r, kRouterWarps * 32, 0, stream>>>(
                    d_h_norm, dl.router_proj, d_router_logits, B, D, cfg.num_experts);
                moe_router_select_top8_kernel<<<B, 128, 0, stream>>>(
                    d_router_logits, dl.router_per_expert_scale,
                    d_topk_ids, d_topk_weights, B, cfg.num_experts, cfg.top_k_experts);
            }

            launch_rmsnorm(d_h, dl.pre_ff_layernorm_2, d_h_norm, B, D, cfg.rms_norm_eps, 1.0f, stream);

            constexpr int kWarpsPerBlock = 8;
            if (B > aux.moe_grouped_max_b) {
                const int total_pairs = B * cfg.top_k_experts;
                moe_bucket_tokens_kernel<<<1, 256, 0, stream>>>(
                    d_topk_ids, d_exp_counts, d_exp_offsets, d_exp_slots, d_exp_inv_slots,
                    total_pairs, cfg.num_experts);
                int gx = ((D >> 2) + 255) / 256;
                moe_gather_bf16_kernel<<<dim3(gx, total_pairs), 256, 0, stream>>>(
                    d_h_norm, d_exp_slots, d_exp_x_bf16, total_pairs, cfg.top_k_experts, D);

                int32_t* h_exp_counts  = h_exp_counts_pinned;
                int32_t* h_exp_offsets = h_exp_offsets_pinned;
                CUDA_CHECK(cudaMemcpyAsync(h_exp_counts, d_exp_counts,
                    cfg.num_experts * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(h_exp_offsets, d_exp_offsets,
                    cfg.num_experts * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));

                for (int eid = 0; eid < cfg.num_experts; ++eid) {
                    int cnt = h_exp_counts[eid];
                    if (cnt <= 0) continue;
                    int off = h_exp_offsets[eid];
                    const auto& eg = dl.experts[eid].gate;
                    bool used_fp4 = gemm_nvfp4_bf16in_dispatch(
                        d_exp_x_bf16 + static_cast<int64_t>(off) * D, eg,
                        d_exp_gate_buf + static_cast<int64_t>(off) * eg.N, cnt, false);
                    const auto& eu = dl.experts[eid].up;
                    gemm_nvfp4_bf16in_dispatch(
                        d_exp_x_bf16 + static_cast<int64_t>(off) * D, eu,
                        d_exp_up_buf + static_cast<int64_t>(off) * eu.N, cnt, used_fp4);
                }

                int64_t n_exp_act = static_cast<int64_t>(total_pairs) * cfg.moe_intermediate_size;
                geglu_tanh_to_bf16_kernel<<<(n_exp_act + 255) / 256, 256, 0, stream>>>(
                    d_exp_gate_buf, d_exp_up_buf, d_exp_act_bf16, n_exp_act);

                for (int eid = 0; eid < cfg.num_experts; ++eid) {
                    int cnt = h_exp_counts[eid];
                    if (cnt <= 0) continue;
                    int off = h_exp_offsets[eid];
                    const auto& ed = dl.experts[eid].down;
                    gemm_nvfp4_bf16in_dispatch(
                        d_exp_act_bf16 + static_cast<int64_t>(off) * ed.K, ed,
                        d_exp_down_out + static_cast<int64_t>(off) * ed.N, cnt);
                }

                moe_scatter_reduce_topk_kernel<<<(B * D + 255) / 256, 256, 0, stream>>>(
                    d_exp_down_out, d_exp_inv_slots, d_topk_weights, d_moe_out,
                    B, cfg.top_k_experts, D);
            } else if (B >= 8 && cfg.num_experts <= 128 && !gemma4_batch_invariant_enabled()) {
                const int total_pairs = B * cfg.top_k_experts;
                moe_bucket_tokens_kernel<<<1, 256, 0, stream>>>(
                    d_topk_ids, d_exp_counts, d_exp_offsets, d_exp_slots, d_exp_inv_slots,
                    total_pairs, cfg.num_experts);
                if (gemma4_moe_tc_enabled_for_batch(B) && (cfg.moe_intermediate_size % 16 == 0) && (D % 16 == 0)) {
                    constexpr int kTcWarps = 4;
                    dim3 g_gu((cfg.moe_intermediate_size + kTcWarps * 16 - 1) / (kTcWarps * 16), cfg.num_experts);
                    dim3 g_dn((D + kTcWarps * 16 - 1) / (kTcWarps * 16), cfg.num_experts);
                    if (gemma4_moe_mxf4_supported() && (D % 64 == 0) && (cfg.moe_intermediate_size % 64 == 0)) {
                        moe_nvfp4_grouped_gate_up_geglu_mxf4_kernel<<<g_gu, kTcWarps * 32, 0, stream>>>(
                            d_h_norm, d_exp_counts, d_exp_offsets, d_exp_slots,
                            dl.d_exp_gate_p, dl.d_exp_gate_s, dl.d_exp_gate_igs,
                            dl.d_exp_up_p, dl.d_exp_up_s, dl.d_exp_up_igs,
                            d_exp_act, cfg.top_k_experts, cfg.moe_intermediate_size, D);
                        moe_nvfp4_grouped_down_mxf4_kernel<<<g_dn, kTcWarps * 32, 0, stream>>>(
                            d_exp_act, d_topk_weights, d_exp_counts, d_exp_offsets, d_exp_slots,
                            dl.d_exp_down_p, dl.d_exp_down_s, dl.d_exp_down_igs,
                            d_exp_down_out, D, cfg.moe_intermediate_size);
                    } else {
                        moe_nvfp4_grouped_gate_up_geglu_tc_kernel<<<g_gu, kTcWarps * 32, 0, stream>>>(
                            d_h_norm, d_exp_counts, d_exp_offsets, d_exp_slots,
                            dl.d_exp_gate_p, dl.d_exp_gate_s, dl.d_exp_gate_igs,
                            dl.d_exp_up_p, dl.d_exp_up_s, dl.d_exp_up_igs,
                            d_exp_act, cfg.top_k_experts, cfg.moe_intermediate_size, D);
                        moe_nvfp4_grouped_down_tc_kernel<<<g_dn, kTcWarps * 32, 0, stream>>>(
                            d_exp_act, d_topk_weights, d_exp_counts, d_exp_offsets, d_exp_slots,
                            dl.d_exp_down_p, dl.d_exp_down_s, dl.d_exp_down_igs,
                            d_exp_down_out, D, cfg.moe_intermediate_size);
                    }
                } else {
                    dim3 g_gu((cfg.moe_intermediate_size + kWarpsPerBlock - 1) / kWarpsPerBlock, cfg.num_experts);
                    moe_nvfp4_grouped_gate_up_geglu_kernel<<<g_gu, kWarpsPerBlock * 32, 0, stream>>>(
                        d_h_norm, d_exp_counts, d_exp_offsets, d_exp_slots,
                        dl.d_exp_gate_p, dl.d_exp_gate_s, dl.d_exp_gate_igs,
                        dl.d_exp_up_p, dl.d_exp_up_s, dl.d_exp_up_igs,
                        d_exp_act, cfg.top_k_experts, cfg.moe_intermediate_size, D);
                    dim3 g_dn((D + kWarpsPerBlock - 1) / kWarpsPerBlock, cfg.num_experts);
                    moe_nvfp4_grouped_down_kernel<<<g_dn, kWarpsPerBlock * 32, 0, stream>>>(
                        d_exp_act, d_topk_weights, d_exp_counts, d_exp_offsets, d_exp_slots,
                        dl.d_exp_down_p, dl.d_exp_down_s, dl.d_exp_down_igs,
                        d_exp_down_out, D, cfg.moe_intermediate_size);
                }
                moe_reduce_topk_kernel<<<(B * D + 255) / 256, 256, 0, stream>>>(
                    d_exp_down_out, d_moe_out, B, cfg.top_k_experts, D);
            } else {
                dim3 g_gu((cfg.moe_intermediate_size + kWarpsPerBlock * 2 - 1) / (kWarpsPerBlock * 2), B * cfg.top_k_experts);
                moe_nvfp4_gate_up_geglu_kernel<<<g_gu, kWarpsPerBlock * 32, 0, stream>>>(d_h_norm, d_topk_ids,
                    dl.d_exp_gate_p, dl.d_exp_gate_s, dl.d_exp_gate_igs,
                    dl.d_exp_up_p, dl.d_exp_up_s, dl.d_exp_up_igs,
                    d_exp_act, B, cfg.top_k_experts, cfg.num_experts, cfg.moe_intermediate_size, D);
                dim3 g_dn((D + kWarpsPerBlock * 2 - 1) / (kWarpsPerBlock * 2), B);
                moe_nvfp4_down_accum_kernel<<<g_dn, kWarpsPerBlock * 32, 0, stream>>>(d_exp_act, d_topk_ids, d_topk_weights,
                    dl.d_exp_down_p, dl.d_exp_down_s, dl.d_exp_down_igs,
                    d_moe_out, B, cfg.top_k_experts, cfg.num_experts, D, cfg.moe_intermediate_size);
            }

            if (dl.post_ff_layernorm_2 != nullptr) {
                launch_rmsnorm_residual_add_scale(d_mlp_out, d_moe_out, dl.post_ff_layernorm_2, B, D, cfg.rms_norm_eps, 1.0f, stream);
            } else {
                int total = B * D;
                residual_add_scale_kernel<<<(total + 255) / 256, 256, 0, stream>>>(d_mlp_out, d_mlp_out, d_moe_out, total, 1.0f);
            }
        }
        if (do_prof) CUDA_CHECK(cudaEventRecord(aux.profiler.ev_moe_end[static_cast<size_t>(l)], stream));

        // 9) post_feedforward_layernorm + residual add + layer_scalar
        launch_rmsnorm_residual_add_scale(d_h, d_mlp_out, dl.post_ff_layernorm, B, D, cfg.rms_norm_eps, dl.layer_scalar, stream);
    }

    if (do_prof) {
        CUDA_CHECK(cudaEventSynchronize(aux.profiler.ev_moe_end[static_cast<size_t>(cfg.num_hidden_layers - 1)]));
        double attn_ns = 0.0;
        double moe_ns  = 0.0;
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            float ms_a = 0.0f, ms_m = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms_a, aux.profiler.ev_attn_start[static_cast<size_t>(l)],
                                            aux.profiler.ev_attn_end[static_cast<size_t>(l)]));
            CUDA_CHECK(cudaEventElapsedTime(&ms_m, aux.profiler.ev_moe_start[static_cast<size_t>(l)],
                                            aux.profiler.ev_moe_end[static_cast<size_t>(l)]));
            attn_ns += static_cast<double>(ms_a) * 1e6;
            moe_ns  += static_cast<double>(ms_m) * 1e6;
        }
        const char* moe_mode = (cfg.num_experts == 0) ? "dense"
            : (B > aux.moe_grouped_max_b ? "lt_serial"
            : ((B >= 8 && cfg.num_experts <= 128) ? "grouped_zero_sync" : "warp_gemv"));
        std::fprintf(stderr,
            "[zako-gemma4][profile_ns] B=%d pos=%d layers=%d attn_ns=%.0f moe_ns=%.0f moe_mode=%s\n",
            B, pos_offset, cfg.num_hidden_layers, attn_ns, moe_ns, moe_mode);
    }

    if (compute_logits) {
        if (all_logits && B > 1) {
            if (B > logits_batch_cap) {
                std::fprintf(stderr, "[zako-gemma4] Batch %d exceeds logits_batch_cap %d\n", B, logits_batch_cap);
                std::exit(1);
            }
            launch_rmsnorm(d_h, d_final_norm, d_h_norm, B, D, cfg.rms_norm_eps, 1.0f, stream);
            constexpr int kWarpsPerBlock = 8;
            int grid = (cfg.vocab_size + kWarpsPerBlock - 1) / kWarpsPerBlock;
            if (B <= 8) {
                if (use_q4_lmhead) {
                    lm_head_q4_softcap_batch_kernel<8><<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                        d_h_norm, d_lm_head_q4, d_lm_head_scale, d_logits,
                        B, cfg.vocab_size, D, cfg.final_logit_softcapping);
                } else {
                    lm_head_bf16_softcap_batch_kernel<8><<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                        d_h_norm, d_embed_tokens, d_logits,
                        B, cfg.vocab_size, D, cfg.final_logit_softcapping);
                }
            } else {
                for (int b0 = 0; b0 < B; b0 += 16) {
                    const int nb = std::min(16, B - b0);
                    if (use_q4_lmhead) {
                        lm_head_q4_softcap_batch_kernel<16><<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                            d_h_norm + static_cast<int64_t>(b0) * D,
                            d_lm_head_q4, d_lm_head_scale,
                            d_logits + static_cast<int64_t>(b0) * cfg.vocab_size,
                            nb, cfg.vocab_size, D, cfg.final_logit_softcapping);
                    } else {
                        lm_head_bf16_softcap_batch_kernel<16><<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                            d_h_norm + static_cast<int64_t>(b0) * D,
                            d_embed_tokens,
                            d_logits + static_cast<int64_t>(b0) * cfg.vocab_size,
                            nb, cfg.vocab_size, D, cfg.final_logit_softcapping);
                    }
                }
            }
        } else {
            const float* last_h = d_h + static_cast<int64_t>(B - 1) * D;
            launch_rmsnorm(last_h, d_final_norm, d_h_norm, 1, D, cfg.rms_norm_eps, 1.0f, stream);
            constexpr int kWarpsPerBlock = 8;
            int grid = (cfg.vocab_size + kWarpsPerBlock - 1) / kWarpsPerBlock;
            if (use_q4_lmhead) {
                lm_head_q4_softcap_kernel<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                    d_h_norm, d_lm_head_q4, d_lm_head_scale, d_logits, cfg.vocab_size, D, cfg.final_logit_softcapping);
            } else {
                lm_head_bf16_softcap_kernel<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                    d_h_norm, d_embed_tokens, d_logits, cfg.vocab_size, D, cfg.final_logit_softcapping);
            }
        }
    }
}

inline void Gemma4Engine::forward_chunk(
    const int32_t* ids, int B, int pos_offset,
    bool compute_logits, bool all_logits,
    const __nv_bfloat16* d_vis_emb, int n_vis, int vis_offset,
    const __nv_bfloat16* d_aud_emb, int n_aud, int aud_offset)
{
    const bool using_active_vis =
        (d_vis_emb == nullptr && !all_logits && active_vis_emb != nullptr && active_vis_n > 0);
    if (using_active_vis) {
        d_vis_emb  = active_vis_emb;
        n_vis      = active_vis_n;
        vis_offset = active_vis_offset;
    }
    const bool using_active_aud =
        (d_aud_emb == nullptr && !all_logits && active_aud_emb != nullptr && active_aud_n > 0);
    if (using_active_aud) {
        d_aud_emb  = active_aud_emb;
        n_aud      = active_aud_n;
        aud_offset = active_aud_offset;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_token_ids, ids, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    forward_device(B, pos_offset, nullptr, compute_logits, all_logits,
                   d_vis_emb, n_vis, vis_offset,
                   d_aud_emb, n_aud, aud_offset);
    if (using_active_vis) {
        const int img_tok = vision ? vision->config().image_token_id : 258880;
        int chunk_img = 0;
        for (int i = 0; i < B; ++i) {
            if (ids[i] == img_tok) ++chunk_img;
        }
        active_vis_offset += chunk_img;
        if (compute_logits) {
            active_vis_emb    = nullptr;
            active_vis_n      = 0;
            active_vis_offset = 0;
        }
    }
    if (using_active_aud) {
        const int aud_tok = vision ? vision->config().audio_token_id : 258881;
        int chunk_aud = 0;
        for (int i = 0; i < B; ++i) {
            if (ids[i] == aud_tok) ++chunk_aud;
        }
        active_aud_offset += chunk_aud;
        if (compute_logits) {
            active_aud_emb    = nullptr;
            active_aud_n      = 0;
            active_aud_offset = 0;
        }
    }
}

inline void Gemma4Engine::argmax_batch(int B, int32_t* h_out_ids) {
    for (int b = 0; b < B; ++b) {
        argmax_block_kernel<<<256, 256, 0, stream>>>(
            d_logits + static_cast<int64_t>(b) * cfg.vocab_size,
            d_argmax_vals + static_cast<int64_t>(b) * 256,
            d_argmax_idxs + static_cast<int64_t>(b) * 256,
            cfg.vocab_size);
        argmax_final_kernel<<<1, 256, 0, stream>>>(
            d_argmax_vals + static_cast<int64_t>(b) * 256,
            d_argmax_idxs + static_cast<int64_t>(b) * 256,
            d_argmax_out + b,
            256);
    }
    CUDA_CHECK(cudaMemcpyAsync(h_out_ids, d_argmax_out, B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

inline void Gemma4Engine::forward_decode_b1(int32_t tok, int pos) {
    if (decode_graph_exec == nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaGraph_t graph = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        forward_device(1, 0, d_pos, true);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&decode_graph_exec, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
    CUDA_CHECK(cudaMemcpyAsync(d_token_ids, &tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaGraphLaunch(decode_graph_exec, stream));
}

inline void Gemma4Engine::forward_decode_b1_slot(int slot_id, int32_t tok, int pos) {
    if (total_kv_slots <= 1 || slot_id < 0 || slot_id >= total_kv_slots) {
        forward_decode_b1(tok, pos);
        return;
    }
    bind_slot_kv(slot_id);
    cudaGraphExec_t& gexec = slot_decode_graphs[static_cast<size_t>(slot_id)];
    if (gexec == nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaGraph_t graph = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        forward_device(1, 0, d_pos, true);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
    CUDA_CHECK(cudaMemcpyAsync(d_token_ids, &tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaGraphLaunch(gexec, stream));
}

inline void Gemma4Engine::forward_verify_batch(const int32_t* ids, int B, int pos) {
    if (B >= 2 && B <= 8) {
        if (verify_graph_exec[B] == nullptr) {
            // Deferral is opt-in: only ZAKO_GEMMA4_VERIFY_GRAPH_DEFER=1 makes a
            // rare shape stay eager on first sighting.
            static const bool defer_capture = []() {
                const char* v = std::getenv("ZAKO_GEMMA4_VERIFY_GRAPH_DEFER");
                return v != nullptr && v[0] == '1' && v[1] == '\0';
            }();
            // Explicit memory cap: an operator can bound how many verify graphs
            // may be instantiated. Unset or invalid keeps one per in-range shape.
            static const int capture_cap = []() {
                const char* v = std::getenv("ZAKO_GEMMA4_VERIFY_GRAPH_MAX_CAPTURES");
                if (v == nullptr || v[0] == '\0') return VerifyGraphShapeStats::kMaxCaptures;
                char* end = nullptr;
                const long n = std::strtol(v, &end, 10);
                if (end == v || *end != '\0' || n < 0) return VerifyGraphShapeStats::kMaxCaptures;
                return static_cast<int>(std::min<long>(n, VerifyGraphShapeStats::kMaxCaptures));
            }();
            verify_graph_shapes.defer_capture = defer_capture;
            verify_graph_shapes.capture_cap   = capture_cap;
            if (!verify_graph_shapes.should_capture(B)) {
                forward_chunk(ids, B, pos, true, true);
                return;
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaGraph_t graph = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            forward_device(B, 0, d_pos, true, true);
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&verify_graph_exec[B], graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_token_ids, ids, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaGraphLaunch(verify_graph_exec[B], stream));
    } else {
        forward_chunk(ids, B, pos, true, true);
    }
}

// ============================================================================
// Wave 2C: True B=N Batched Decode across Independent KV Slots
//
// Exact Complexity (B active decode slots, L layers, W model weight bytes,
// S_kv mean KV length per slot, V vocab size):
//   Serial decode loop (B x forward_decode_b1_slot + B x sample):
//     - Weight HBM reads/step : O(B * W)          (weights streamed B times)
//     - KV HBM reads/step     : O(B * L * S_kv)
//     - Kernel launches/step  : O(B * L)
//     - Host-device syncs/step: B                 (1 cudaStreamSynchronize/slot)
//   True B=N batched decode (forward_decode_batch_slots + sample_batch_slots):
//     - Weight HBM reads/step : O(W)              (1x read, amortized across B)
//     - KV HBM reads/step     : O(B * L * S_kv)   (independent per-slot indirection)
//     - Kernel launches/step  : 1 (B=2..4 CUDA Graph) / O(L) (B>4 or graph disabled)
//     - Host-device syncs/step: 1                 (single sync for all B slots)
//     - Indirection H2D/step  : O(B * L) bytes    (single upfront upload before graph launch)
// ============================================================================

struct DecodeBatchPlan {
    std::vector<int>     slots;
    std::vector<int32_t> tokens;
    std::vector<int32_t> positions;

    void clear() {
        slots.clear();
        tokens.clear();
        positions.clear();
    }
    void reserve(size_t n) {
        slots.reserve(n);
        tokens.reserve(n);
        positions.reserve(n);
    }
    void push(int slot_id, int32_t token_id, int32_t pos) {
        slots.push_back(slot_id);
        tokens.push_back(token_id);
        positions.push_back(pos);
    }
    int  size()  const { return static_cast<int>(slots.size()); }
    bool empty() const { return slots.empty(); }
};

namespace detail {

inline bool batch_cudagraph_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("ZAKO_GEMMA4_BATCH_CUDAGRAPH");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return enabled;
}

struct BatchDecodeGraphKey {
    int       B             = 0;
    int       kv_mode       = 0; // (static_cast<int>(kv_format) << 1) | (use_fp8_kv ? 1 : 0)
    int       use_q4_lmhead = 0;
    int       num_layers    = 0;
    int       num_experts   = 0;
    int       hidden_size   = 0;
    uintptr_t d_token_ids   = 0;
    uintptr_t d_h           = 0;
    uintptr_t d_batch_pos   = 0;
    uintptr_t d_batch_k     = 0;
    uintptr_t d_batch_v     = 0;
    uintptr_t d_batch_pt    = 0;
    uintptr_t d_out_logits  = 0;
    uintptr_t d_split_m     = 0;

    bool operator==(const BatchDecodeGraphKey& o) const {
        return B == o.B
            && kv_mode == o.kv_mode
            && use_q4_lmhead == o.use_q4_lmhead
            && num_layers == o.num_layers
            && num_experts == o.num_experts
            && hidden_size == o.hidden_size
            && d_token_ids == o.d_token_ids
            && d_h == o.d_h
            && d_batch_pos == o.d_batch_pos
            && d_batch_k == o.d_batch_k
            && d_batch_v == o.d_batch_v
            && d_batch_pt == o.d_batch_pt
            && d_out_logits == o.d_out_logits
            && d_split_m == o.d_split_m;
    }
};

struct BatchDecodeGraphKeyHash {
    size_t operator()(const BatchDecodeGraphKey& k) const noexcept {
        size_t h = 1469598103934665603ULL;
        auto mix = [&h](uint64_t v) {
            h ^= static_cast<size_t>(v);
            h *= 1099511628211ULL;
        };
        mix(static_cast<uint64_t>(k.B));
        mix(static_cast<uint64_t>(k.kv_mode));
        mix(static_cast<uint64_t>(k.use_q4_lmhead));
        mix(static_cast<uint64_t>(k.num_layers));
        mix(static_cast<uint64_t>(k.num_experts));
        mix(static_cast<uint64_t>(k.hidden_size));
        mix(static_cast<uint64_t>(k.d_token_ids));
        mix(static_cast<uint64_t>(k.d_h));
        mix(static_cast<uint64_t>(k.d_batch_pos));
        mix(static_cast<uint64_t>(k.d_batch_k));
        mix(static_cast<uint64_t>(k.d_batch_v));
        mix(static_cast<uint64_t>(k.d_batch_pt));
        mix(static_cast<uint64_t>(k.d_out_logits));
        mix(static_cast<uint64_t>(k.d_split_m));
        return h;
    }
};

struct BatchDecodeGraphCache {
    static constexpr int    kMinB       = 2;
    static constexpr int    kMaxB       = 16;
    static constexpr size_t kMaxEntries = 32;

    struct Entry {
        cudaGraphExec_t exec = nullptr;
        uint64_t        last_used = 0;
    };

    std::unordered_map<BatchDecodeGraphKey, Entry, BatchDecodeGraphKeyHash> entries;
    uint64_t lru_clock = 0;

    ~BatchDecodeGraphCache() { clear(); }

    void clear() {
        for (auto& kv : entries) {
            if (kv.second.exec != nullptr) {
                cudaGraphExecDestroy(kv.second.exec);
            }
        }
        entries.clear();
        lru_clock = 0;
    }

    cudaGraphExec_t find(const BatchDecodeGraphKey& key) {
        auto it = entries.find(key);
        if (it == entries.end()) return nullptr;
        it->second.last_used = ++lru_clock;
        return it->second.exec;
    }

    void insert(const BatchDecodeGraphKey& key, cudaGraphExec_t exec) {
        auto existing = entries.find(key);
        if (existing != entries.end()) {
            if (existing->second.exec != nullptr && existing->second.exec != exec) {
                cudaGraphExecDestroy(existing->second.exec);
            }
            existing->second = Entry{exec, ++lru_clock};
            return;
        }
        if (entries.size() >= kMaxEntries) {
            auto victim = entries.begin();
            for (auto it = entries.begin(); it != entries.end(); ++it) {
                if (it->second.last_used < victim->second.last_used) victim = it;
            }
            if (victim->second.exec != nullptr) {
                cudaGraphExecDestroy(victim->second.exec);
            }
            entries.erase(victim);
        }
        entries[key] = Entry{exec, ++lru_clock};
    }
};

struct MultiSlotKvIndirection {
    int            cap_b          = 0;
    int            cap_layers     = 0;
    int            cap_logits_b   = 0;
    int            cap_sampling_b = 0;
    int            cap_split_b    = 0;

    // Device indirection tables (allocated via eng.alloc_gpu -> freed by ~Gemma4Engine)
    int32_t*       d_batch_pos         = nullptr; // [cap_b]
    void**         d_batch_k_sliding   = nullptr; // [cap_layers * cap_b]
    void**         d_batch_v_sliding   = nullptr; // [cap_layers * cap_b]
    const int32_t** d_batch_page_tables = nullptr; // [cap_layers * cap_b]

    // Host staging buffers (avoid per-step heap allocations)
    std::vector<void*>          h_k_ptrs;
    std::vector<void*>          h_v_ptrs;
    std::vector<const int32_t*> h_pt_ptrs;
    int                         last_ind_b = 0;

    // Lazy batch logits / sampling / SplitK scratch when B exceeds engine defaults
    float*   d_batch_logits       = nullptr; // [cap_logits_b * vocab]
    float*   d_batch_argmax_vals  = nullptr; // [cap_sampling_b * 256]
    int32_t* d_batch_argmax_idxs  = nullptr; // [cap_sampling_b * 256]
    int32_t* d_batch_argmax_out   = nullptr; // [cap_sampling_b]
    float*   d_batch_topk_s1_vals = nullptr; // [cap_sampling_b * kTopKBlocks * kTopKMax]
    int32_t* d_batch_topk_s1_idxs = nullptr; // [cap_sampling_b * kTopKBlocks * kTopKMax]
    float*   d_batch_topk_out_vals = nullptr; // [cap_sampling_b * kTopKMax]
    int32_t* d_batch_topk_out_idxs = nullptr; // [cap_sampling_b * kTopKMax]

    float*   d_split_m_ext   = nullptr;
    float*   d_split_l_ext   = nullptr;
    float*   d_split_out_ext = nullptr;

    // Per-slot CUDA Graphs for speculative verify [slot_id][B=2..8]
    std::vector<std::array<cudaGraphExec_t, 9>> slot_verify_graphs;

    // Batched decode CUDA Graphs for B=2..4 (O(L) launches -> 1 cudaGraphLaunch)
    BatchDecodeGraphCache batch_decode_graphs;

    // Per-step decode profiler events (ZAKO_GEMMA4_PROFILE_NS=1)
    bool        step_prof_inited = false;
    cudaEvent_t ev_step_start    = nullptr;
    cudaEvent_t ev_step_end      = nullptr;

    void ensure_step_prof() {
        if (step_prof_inited) return;
        CUDA_CHECK(cudaEventCreate(&ev_step_start));
        CUDA_CHECK(cudaEventCreate(&ev_step_end));
        step_prof_inited = true;
    }

    void ensure_capacity(Gemma4Engine& eng, int needed_b) {
        const int L = eng.cfg.num_hidden_layers;
        if (needed_b > cap_b || L > cap_layers) {
            int new_b = std::max(needed_b, std::max(cap_b, std::min(16, std::max(2, eng.total_kv_slots))));
            size_t total = static_cast<size_t>(L) * static_cast<size_t>(new_b);
            d_batch_pos         = eng.alloc_gpu<int32_t>(static_cast<size_t>(new_b));
            d_batch_k_sliding   = eng.alloc_gpu<void*>(total);
            d_batch_v_sliding   = eng.alloc_gpu<void*>(total);
            d_batch_page_tables = eng.alloc_gpu<const int32_t*>(total);
            h_k_ptrs.resize(total);
            h_v_ptrs.resize(total);
            h_pt_ptrs.resize(total);
            cap_b      = new_b;
            cap_layers = L;
            last_ind_b = 0;
            batch_decode_graphs.clear();
        }
        if (needed_b > 16 && needed_b > cap_split_b) {
            int max_qh = 0;
            int max_hd = 0;
            for (const auto& dl : eng.layers) {
                int qh = (dl.head_dim > 0) ? (dl.q_proj.N / dl.head_dim) : 0;
                if (qh > max_qh) max_qh = qh;
                if (dl.head_dim > max_hd) max_hd = dl.head_dim;
            }
            constexpr int kSplitK = 16;
            size_t bh_sk = static_cast<size_t>(needed_b) * static_cast<size_t>(max_qh) * kSplitK;
            d_split_m_ext   = eng.alloc_gpu<float>(bh_sk);
            d_split_l_ext   = eng.alloc_gpu<float>(bh_sk);
            d_split_out_ext = eng.alloc_gpu<float>(bh_sk * static_cast<size_t>(max_hd));
            cap_split_b     = needed_b;
            batch_decode_graphs.clear();
        }
    }

    float* logits_ptr(Gemma4Engine& eng, int B) {
        if (B <= eng.logits_batch_cap && eng.d_logits != nullptr) {
            return eng.d_logits;
        }
        if (B > cap_logits_b) {
            int new_b = std::max(B, std::min(16, std::max(2, eng.total_kv_slots)));
            d_batch_logits = eng.alloc_gpu<float>(
                static_cast<size_t>(new_b) * static_cast<size_t>(eng.cfg.vocab_size));
            cap_logits_b = new_b;
            batch_decode_graphs.clear();
        }
        return d_batch_logits;
    }

    void ensure_sampling_buffers(Gemma4Engine& eng, int B) {
        if (B <= eng.logits_batch_cap) return;
        if (B > cap_sampling_b) {
            int new_b = std::max(B, std::min(16, std::max(2, eng.total_kv_slots)));
            d_batch_argmax_vals   = eng.alloc_gpu<float>(static_cast<size_t>(new_b) * 256);
            d_batch_argmax_idxs   = eng.alloc_gpu<int32_t>(static_cast<size_t>(new_b) * 256);
            d_batch_argmax_out    = eng.alloc_gpu<int32_t>(static_cast<size_t>(new_b));
            d_batch_topk_s1_vals  = eng.alloc_gpu<float>(
                static_cast<size_t>(new_b) * kTopKBlocks * kTopKMax);
            d_batch_topk_s1_idxs  = eng.alloc_gpu<int32_t>(
                static_cast<size_t>(new_b) * kTopKBlocks * kTopKMax);
            d_batch_topk_out_vals = eng.alloc_gpu<float>(
                static_cast<size_t>(new_b) * kTopKMax);
            d_batch_topk_out_idxs = eng.alloc_gpu<int32_t>(
                static_cast<size_t>(new_b) * kTopKMax);
            cap_sampling_b = new_b;
        }
    }

    float*   argmax_vals_ptr(Gemma4Engine& eng, int B) { return (B <= eng.logits_batch_cap) ? eng.d_argmax_vals : d_batch_argmax_vals; }
    int32_t* argmax_idxs_ptr(Gemma4Engine& eng, int B) { return (B <= eng.logits_batch_cap) ? eng.d_argmax_idxs : d_batch_argmax_idxs; }
    int32_t* argmax_out_ptr (Gemma4Engine& eng, int B) { return (B <= eng.logits_batch_cap) ? eng.d_argmax_out  : d_batch_argmax_out;  }
    float*   topk_s1_vals_ptr(Gemma4Engine& eng, int B) { return (B <= eng.logits_batch_cap) ? eng.d_topk_stage1_vals : d_batch_topk_s1_vals; }
    int32_t* topk_s1_idxs_ptr(Gemma4Engine& eng, int B) { return (B <= eng.logits_batch_cap) ? eng.d_topk_stage1_idxs : d_batch_topk_s1_idxs; }
    float*   topk_out_vals_ptr(Gemma4Engine& eng, int B) { return (B <= eng.logits_batch_cap) ? eng.d_topk_out_vals : d_batch_topk_out_vals; }
    int32_t* topk_out_idxs_ptr(Gemma4Engine& eng, int B) { return (B <= eng.logits_batch_cap) ? eng.d_topk_out_idxs : d_batch_topk_out_idxs; }

    float* split_m_ptr  (Gemma4Engine& eng, int B) { return (B <= 16) ? eng.d_attn_split_m   : d_split_m_ext;   }
    float* split_l_ptr  (Gemma4Engine& eng, int B) { return (B <= 16) ? eng.d_attn_split_l   : d_split_l_ext;   }
    float* split_out_ptr(Gemma4Engine& eng, int B) { return (B <= 16) ? eng.d_attn_split_out : d_split_out_ext; }
};

inline MultiSlotKvIndirection& batch_indirection(const Gemma4Engine* eng) {
    static std::unordered_map<const Gemma4Engine*, MultiSlotKvIndirection> g_ind;
    return g_ind[eng];
}

inline float* batch_logits_ptr(Gemma4Engine& eng, int B) {
    return batch_indirection(&eng).logits_ptr(eng, B);
}

inline void launch_decode_batch_slots_kernels(
    Gemma4Engine& eng,
    MultiSlotKvIndirection& ind,
    int B,
    float* out_logits)
{
    const int D = eng.cfg.hidden_size;
    const int L = eng.cfg.num_hidden_layers;
    const float embed_scale = std::sqrt(static_cast<float>(D));
    const float inv_sqrt_d  = 1.0f / embed_scale;

    // 0) Batched embedding lookup
    {
        dim3 block(256);
        dim3 grid((D + 255) / 256, B);
        embed_lookup_bf16_kernel<<<grid, block, 0, eng.stream>>>(
            eng.d_embed_tokens, eng.d_token_ids, eng.d_h, B, D, eng.cfg.vocab_size, embed_scale);
    }

    float* split_m   = ind.split_m_ptr(eng, B);
    float* split_l   = ind.split_l_ptr(eng, B);
    float* split_out = ind.split_out_ptr(eng, B);

    for (int l = 0; l < L; ++l) {
        const DeviceLayer& dl   = eng.layers[static_cast<size_t>(l)];
        // Layer metadata (cache_cap, is_sliding, d_k_page_ptrs, d_v_page_ptrs) is slot-invariant.
        const LayerKVCache& kv0 = eng.slot_kv_caches[0][static_cast<size_t>(l)];
        const int n_q_heads = dl.q_proj.N / dl.head_dim;
        const KvFormat l_fmt = eng.layer_kv_format(l);
        const bool l_fp8 = (l_fmt == KvFormat::FP8);
        const size_t l_off  = static_cast<size_t>(l) * static_cast<size_t>(B);
        void* const* d_k_slots          = ind.d_batch_k_sliding + l_off;
        void* const* d_v_slots          = ind.d_batch_v_sliding + l_off;
        const int32_t* const* d_pt_slots = ind.d_batch_page_tables + l_off;

        // 1) Input RMSNorm
        launch_rmsnorm(eng.d_h, dl.input_layernorm, eng.d_h_norm, B, D, eng.cfg.rms_norm_eps, 1.0f, eng.stream);

        // 2) Q, K, V projections (1x weight read across all B slots via gemm_f8_batch_kernel<8>)
        const bool fuse_fp8_kv = (!is_turbo_kv(l_fmt) && l_fp8 && dl.head_dim <= 512);
        eng.gemm_f8_dispatch(eng.d_h_norm, dl.q_proj, eng.d_q, B, false);
        eng.gemm_f8_dispatch(eng.d_h_norm, dl.k_proj, eng.d_k, B, true);
        if (dl.v_proj.weight != nullptr) {
            eng.gemm_f8_dispatch(eng.d_h_norm, dl.v_proj, eng.d_v, B, true);
        } else if (!fuse_fp8_kv) {
            CUDA_CHECK(cudaMemcpyAsync(
                eng.d_v, eng.d_k, static_cast<size_t>(B) * dl.k_proj.N * sizeof(float),
                cudaMemcpyDeviceToDevice, eng.stream));
        }

        // 3) Batched per-head Q-norm+RoPE
        head_rmsnorm_rope_batched_kernel<<<B * n_q_heads, 256, 0, eng.stream>>>(
            eng.d_q, dl.q_norm, ind.d_batch_pos, B, n_q_heads, dl.head_dim, dl.rotary_dim,
            dl.rope_theta, eng.cfg.rms_norm_eps);

        // 4) Batched K/V norm+RoPE + KV write across B independent (slot_b, pos_b)
        if (fuse_fp8_kv) {
            const float inv_ks = (dl.k_scale > 0.0f) ? (1.0f / dl.k_scale) : 1.0f;
            const float inv_vs = (dl.v_scale > 0.0f) ? (1.0f / dl.v_scale) : 1.0f;
            const float* v_src = (dl.v_proj.weight != nullptr) ? eng.d_v : eng.d_k;
            kv_norm_rope_write_fp8_batched_kernel<<<B * dl.n_kv_heads, 256, 0, eng.stream>>>(
                eng.d_k, v_src, dl.k_norm, d_k_slots, d_v_slots, ind.d_batch_pos,
                B, dl.n_kv_heads, dl.head_dim, dl.rotary_dim,
                dl.rope_theta, eng.cfg.rms_norm_eps,
                kv0.cache_cap, kv0.is_sliding, inv_ks, inv_vs,
                d_pt_slots, kv0.d_k_page_ptrs, kv0.d_v_page_ptrs);
        } else {
            head_rmsnorm_rope_batched_kernel<<<B * dl.n_kv_heads, 256, 0, eng.stream>>>(
                eng.d_k, dl.k_norm, ind.d_batch_pos, B, dl.n_kv_heads, dl.head_dim, dl.rotary_dim,
                dl.rope_theta, eng.cfg.rms_norm_eps);
            head_rmsnorm_rope_batched_kernel<<<B * dl.n_kv_heads, 256, 0, eng.stream>>>(
                eng.d_v, nullptr, ind.d_batch_pos, B, dl.n_kv_heads, dl.head_dim, 0,
                dl.rope_theta, eng.cfg.rms_norm_eps);
            if (is_turbo_kv(l_fmt)) {
                const int w_grid = (B * dl.n_kv_heads + 7) / 8;
                if (dl.head_dim == 256) {
                    if (l_fmt == KvFormat::TURBO4) {
                        write_kv_cache_turbo_batched_kernel<256, 4><<<w_grid, 256, 0, eng.stream>>>(
                            eng.d_k, eng.d_v, d_k_slots, d_v_slots, ind.d_batch_pos,
                            B, dl.n_kv_heads, kv0.cache_cap, kv0.is_sliding,
                            d_pt_slots, kv0.d_k_page_ptrs, kv0.d_v_page_ptrs);
                    } else {
                        write_kv_cache_turbo_batched_kernel<256, 3><<<w_grid, 256, 0, eng.stream>>>(
                            eng.d_k, eng.d_v, d_k_slots, d_v_slots, ind.d_batch_pos,
                            B, dl.n_kv_heads, kv0.cache_cap, kv0.is_sliding,
                            d_pt_slots, kv0.d_k_page_ptrs, kv0.d_v_page_ptrs);
                    }
                } else {
                    if (l_fmt == KvFormat::TURBO4) {
                        write_kv_cache_turbo_batched_kernel<512, 4><<<w_grid, 256, 0, eng.stream>>>(
                            eng.d_k, eng.d_v, d_k_slots, d_v_slots, ind.d_batch_pos,
                            B, dl.n_kv_heads, kv0.cache_cap, kv0.is_sliding,
                            d_pt_slots, kv0.d_k_page_ptrs, kv0.d_v_page_ptrs);
                    } else {
                        write_kv_cache_turbo_batched_kernel<512, 3><<<w_grid, 256, 0, eng.stream>>>(
                            eng.d_k, eng.d_v, d_k_slots, d_v_slots, ind.d_batch_pos,
                            B, dl.n_kv_heads, kv0.cache_cap, kv0.is_sliding,
                            d_pt_slots, kv0.d_k_page_ptrs, kv0.d_v_page_ptrs);
                    }
                }
            } else {
                int64_t total_kv = static_cast<int64_t>(B) * dl.n_kv_heads * dl.head_dim;
                int blocks = static_cast<int>((total_kv + 255) / 256);
                if (l_fp8) {
                    float inv_ks = (dl.k_scale > 0.0f) ? (1.0f / dl.k_scale) : 1.0f;
                    float inv_vs = (dl.v_scale > 0.0f) ? (1.0f / dl.v_scale) : 1.0f;
                    write_kv_cache_fp8_batched_kernel<<<blocks, 256, 0, eng.stream>>>(
                        eng.d_k, eng.d_v, d_k_slots, d_v_slots, ind.d_batch_pos,
                        B, dl.n_kv_heads, dl.head_dim, kv0.cache_cap, kv0.is_sliding,
                        inv_ks, inv_vs, d_pt_slots, kv0.d_k_page_ptrs, kv0.d_v_page_ptrs);
                } else {
                    write_kv_cache_bf16_batched_kernel<<<blocks, 256, 0, eng.stream>>>(
                        eng.d_k, eng.d_v, d_k_slots, d_v_slots, ind.d_batch_pos,
                        B, dl.n_kv_heads, dl.head_dim, kv0.cache_cap, kv0.is_sliding,
                        d_pt_slots, kv0.d_k_page_ptrs, kv0.d_v_page_ptrs);
                }
            }
        }

        // 5) Batched SplitK Attention (sliding ring-buffer + paged/contiguous global KV)
        {
            constexpr int kSplitK = 16;
            const int total_bh = B * n_q_heads;
            dim3 g_p1(total_bh, kSplitK);
            if (is_turbo_kv(l_fmt)) {
                const int rot_grid = (total_bh + 7) / 8;
                if (dl.head_dim == 256) {
                    turbo_fwht_heads_kernel<256, false><<<rot_grid, 256, 0, eng.stream>>>(eng.d_q, total_bh);
                    if (l_fmt == KvFormat::TURBO4) {
                        gemma4_attn_splitk_phase1_batched_turbo_kernel<256, 4, kSplitK><<<g_p1, 256, 0, eng.stream>>>(
                            eng.d_q, d_k_slots, d_v_slots, ind.d_batch_pos,
                            split_m, split_l, split_out,
                            B, n_q_heads, dl.n_kv_heads,
                            kv0.cache_cap, eng.cfg.sliding_window, kv0.is_sliding,
                            1.0f, d_pt_slots, kv0.d_k_page_ptrs, kv0.d_v_page_ptrs);
                    } else {
                        gemma4_attn_splitk_phase1_batched_turbo_kernel<256, 3, kSplitK><<<g_p1, 256, 0, eng.stream>>>(
                            eng.d_q, d_k_slots, d_v_slots, ind.d_batch_pos,
                            split_m, split_l, split_out,
                            B, n_q_heads, dl.n_kv_heads,
                            kv0.cache_cap, eng.cfg.sliding_window, kv0.is_sliding,
                            1.0f, d_pt_slots, kv0.d_k_page_ptrs, kv0.d_v_page_ptrs);
                    }
                    gemma4_attn_splitk_phase2_batched_kernel<256, kSplitK><<<total_bh, 256, 0, eng.stream>>>(
                        split_m, split_l, split_out, eng.d_attn_out, total_bh);
                    turbo_fwht_heads_kernel<256, true><<<rot_grid, 256, 0, eng.stream>>>(eng.d_attn_out, total_bh);
                } else {
                    turbo_fwht_heads_kernel<512, false><<<rot_grid, 256, 0, eng.stream>>>(eng.d_q, total_bh);
                    if (l_fmt == KvFormat::TURBO4) {
                        gemma4_attn_splitk_phase1_batched_turbo_kernel<512, 4, kSplitK><<<g_p1, 256, 0, eng.stream>>>(
                            eng.d_q, d_k_slots, d_v_slots, ind.d_batch_pos,
                            split_m, split_l, split_out,
                            B, n_q_heads, dl.n_kv_heads,
                            kv0.cache_cap, eng.cfg.sliding_window, kv0.is_sliding,
                            1.0f, d_pt_slots, kv0.d_k_page_ptrs, kv0.d_v_page_ptrs);
                    } else {
                        gemma4_attn_splitk_phase1_batched_turbo_kernel<512, 3, kSplitK><<<g_p1, 256, 0, eng.stream>>>(
                            eng.d_q, d_k_slots, d_v_slots, ind.d_batch_pos,
                            split_m, split_l, split_out,
                            B, n_q_heads, dl.n_kv_heads,
                            kv0.cache_cap, eng.cfg.sliding_window, kv0.is_sliding,
                            1.0f, d_pt_slots, kv0.d_k_page_ptrs, kv0.d_v_page_ptrs);
                    }
                    gemma4_attn_splitk_phase2_batched_kernel<512, kSplitK><<<total_bh, 256, 0, eng.stream>>>(
                        split_m, split_l, split_out, eng.d_attn_out, total_bh);
                    turbo_fwht_heads_kernel<512, true><<<rot_grid, 256, 0, eng.stream>>>(eng.d_attn_out, total_bh);
                }
            } else if (dl.head_dim == 256) {
                if (l_fp8) {
                    gemma4_attn_splitk_phase1_batched_kernel<256, true, kSplitK><<<g_p1, 256, 0, eng.stream>>>(
                        eng.d_q, d_k_slots, d_v_slots, ind.d_batch_pos,
                        split_m, split_l, split_out,
                        B, n_q_heads, dl.n_kv_heads,
                        kv0.cache_cap, eng.cfg.sliding_window, kv0.is_sliding,
                        1.0f, dl.k_scale, dl.v_scale,
                        d_pt_slots, kv0.d_k_page_ptrs, kv0.d_v_page_ptrs);
                } else {
                    gemma4_attn_splitk_phase1_batched_kernel<256, false, kSplitK><<<g_p1, 256, 0, eng.stream>>>(
                        eng.d_q, d_k_slots, d_v_slots, ind.d_batch_pos,
                        split_m, split_l, split_out,
                        B, n_q_heads, dl.n_kv_heads,
                        kv0.cache_cap, eng.cfg.sliding_window, kv0.is_sliding,
                        1.0f, 1.0f, 1.0f,
                        d_pt_slots, kv0.d_k_page_ptrs, kv0.d_v_page_ptrs);
                }
                gemma4_attn_splitk_phase2_batched_kernel<256, kSplitK><<<total_bh, 256, 0, eng.stream>>>(
                    split_m, split_l, split_out, eng.d_attn_out, total_bh);
            } else {
                if (l_fp8) {
                    gemma4_attn_splitk_phase1_batched_kernel<512, true, kSplitK><<<g_p1, 256, 0, eng.stream>>>(
                        eng.d_q, d_k_slots, d_v_slots, ind.d_batch_pos,
                        split_m, split_l, split_out,
                        B, n_q_heads, dl.n_kv_heads,
                        kv0.cache_cap, eng.cfg.sliding_window, kv0.is_sliding,
                        1.0f, dl.k_scale, dl.v_scale,
                        d_pt_slots, kv0.d_k_page_ptrs, kv0.d_v_page_ptrs);
                } else {
                    gemma4_attn_splitk_phase1_batched_kernel<512, false, kSplitK><<<g_p1, 256, 0, eng.stream>>>(
                        eng.d_q, d_k_slots, d_v_slots, ind.d_batch_pos,
                        split_m, split_l, split_out,
                        B, n_q_heads, dl.n_kv_heads,
                        kv0.cache_cap, eng.cfg.sliding_window, kv0.is_sliding,
                        1.0f, 1.0f, 1.0f,
                        d_pt_slots, kv0.d_k_page_ptrs, kv0.d_v_page_ptrs);
                }
                gemma4_attn_splitk_phase2_batched_kernel<512, kSplitK><<<total_bh, 256, 0, eng.stream>>>(
                    split_m, split_l, split_out, eng.d_attn_out, total_bh);
            }
        }

        // 6) Output projection + post_attention_layernorm + residual add
        eng.gemm_f8_dispatch(eng.d_attn_out, dl.o_proj, eng.d_o_out, B);
        launch_rmsnorm_residual_add_scale(eng.d_h, eng.d_o_out, dl.post_attn_layernorm, B, D, eng.cfg.rms_norm_eps, 1.0f, eng.stream);

        // 7) Shared / Dense MLP branch (1x weight read via gemm_nvfp4_batch_kernel<8, SwizzledScale>)
        launch_rmsnorm(eng.d_h, dl.pre_ff_layernorm, eng.d_h_norm, B, D, eng.cfg.rms_norm_eps, 1.0f, eng.stream);
        const bool used_fp4_gu = eng.gemm_nvfp4_dispatch(eng.d_h_norm, dl.mlp_gate, eng.d_mlp_gate, B, false);
        eng.gemm_nvfp4_dispatch(eng.d_h_norm, dl.mlp_up, eng.d_mlp_up, B, used_fp4_gu);
        {
            int n_act = B * dl.mlp_gate.N;
            geglu_tanh_kernel<<<(n_act + 255) / 256, 256, 0, eng.stream>>>(eng.d_mlp_gate, eng.d_mlp_up, eng.d_mlp_act, n_act);
        }
        eng.gemm_nvfp4_dispatch(eng.d_mlp_act, dl.mlp_down, eng.d_mlp_out, B);
        if (dl.post_ff_layernorm_1 != nullptr) {
            launch_rmsnorm(eng.d_mlp_out, dl.post_ff_layernorm_1, eng.d_mlp_out, B, D, eng.cfg.rms_norm_eps, 1.0f, eng.stream);
        }

        // 8) MoE branch (26B-A4B grouped zero-sync for B >= 2; skipped cleanly on dense 12B num_experts == 0)
        if (dl.router_proj != nullptr && !dl.experts.empty()) {
            launch_rmsnorm(eng.d_h, dl.router_scale, eng.d_h_norm, B, D, eng.cfg.rms_norm_eps, inv_sqrt_d, eng.stream);
            {
                constexpr int kRouterWarps = 8;
                dim3 g_r((eng.cfg.num_experts + kRouterWarps - 1) / kRouterWarps, B);
                moe_router_logits_parallel_kernel<<<g_r, kRouterWarps * 32, 0, eng.stream>>>(
                    eng.d_h_norm, dl.router_proj, eng.d_router_logits, B, D, eng.cfg.num_experts);
                moe_router_select_top8_kernel<<<B, 128, 0, eng.stream>>>(
                    eng.d_router_logits, dl.router_per_expert_scale,
                    eng.d_topk_ids, eng.d_topk_weights, B, eng.cfg.num_experts, eng.cfg.top_k_experts);
            }

            launch_rmsnorm(eng.d_h, dl.pre_ff_layernorm_2, eng.d_h_norm, B, D, eng.cfg.rms_norm_eps, 1.0f, eng.stream);

            constexpr int kWarpsPerBlock = 8;
            if (eng.cfg.num_experts <= 128 && !gemma4_batch_invariant_enabled()) {
                const int total_pairs = B * eng.cfg.top_k_experts;
                moe_bucket_tokens_kernel<<<1, 256, 0, eng.stream>>>(
                    eng.d_topk_ids, eng.d_exp_counts, eng.d_exp_offsets, eng.d_exp_slots, eng.d_exp_inv_slots,
                    total_pairs, eng.cfg.num_experts);
                if (gemma4_moe_tc_enabled_for_batch(B) && (eng.cfg.moe_intermediate_size % 16 == 0) && (D % 16 == 0)) {
                    constexpr int kTcWarps = 4;
                    dim3 g_gu((eng.cfg.moe_intermediate_size + kTcWarps * 16 - 1) / (kTcWarps * 16), eng.cfg.num_experts);
                    moe_nvfp4_grouped_gate_up_geglu_tc_kernel<<<g_gu, kTcWarps * 32, 0, eng.stream>>>(
                        eng.d_h_norm, eng.d_exp_counts, eng.d_exp_offsets, eng.d_exp_slots,
                        dl.d_exp_gate_p, dl.d_exp_gate_s, dl.d_exp_gate_igs,
                        dl.d_exp_up_p, dl.d_exp_up_s, dl.d_exp_up_igs,
                        eng.d_exp_act, eng.cfg.top_k_experts, eng.cfg.moe_intermediate_size, D);
                    dim3 g_dn((D + kTcWarps * 16 - 1) / (kTcWarps * 16), eng.cfg.num_experts);
                    moe_nvfp4_grouped_down_tc_kernel<<<g_dn, kTcWarps * 32, 0, eng.stream>>>(
                        eng.d_exp_act, eng.d_topk_weights, eng.d_exp_counts, eng.d_exp_offsets, eng.d_exp_slots,
                        dl.d_exp_down_p, dl.d_exp_down_s, dl.d_exp_down_igs,
                        eng.d_exp_down_out, D, eng.cfg.moe_intermediate_size);
                } else {
                    dim3 g_gu((eng.cfg.moe_intermediate_size + kWarpsPerBlock - 1) / kWarpsPerBlock, eng.cfg.num_experts);
                    moe_nvfp4_grouped_gate_up_geglu_kernel<<<g_gu, kWarpsPerBlock * 32, 0, eng.stream>>>(
                        eng.d_h_norm, eng.d_exp_counts, eng.d_exp_offsets, eng.d_exp_slots,
                        dl.d_exp_gate_p, dl.d_exp_gate_s, dl.d_exp_gate_igs,
                        dl.d_exp_up_p, dl.d_exp_up_s, dl.d_exp_up_igs,
                        eng.d_exp_act, eng.cfg.top_k_experts, eng.cfg.moe_intermediate_size, D);
                    dim3 g_dn((D + kWarpsPerBlock - 1) / kWarpsPerBlock, eng.cfg.num_experts);
                    moe_nvfp4_grouped_down_kernel<<<g_dn, kWarpsPerBlock * 32, 0, eng.stream>>>(
                        eng.d_exp_act, eng.d_topk_weights, eng.d_exp_counts, eng.d_exp_offsets, eng.d_exp_slots,
                        dl.d_exp_down_p, dl.d_exp_down_s, dl.d_exp_down_igs,
                        eng.d_exp_down_out, D, eng.cfg.moe_intermediate_size);
                }
                moe_reduce_topk_kernel<<<(B * D + 255) / 256, 256, 0, eng.stream>>>(
                    eng.d_exp_down_out, eng.d_moe_out, B, eng.cfg.top_k_experts, D);
            } else {
                dim3 g_gu((eng.cfg.moe_intermediate_size + kWarpsPerBlock * 2 - 1) / (kWarpsPerBlock * 2), B * eng.cfg.top_k_experts);
                moe_nvfp4_gate_up_geglu_kernel<<<g_gu, kWarpsPerBlock * 32, 0, eng.stream>>>(eng.d_h_norm, eng.d_topk_ids,
                    dl.d_exp_gate_p, dl.d_exp_gate_s, dl.d_exp_gate_igs,
                    dl.d_exp_up_p, dl.d_exp_up_s, dl.d_exp_up_igs,
                    eng.d_exp_act, B, eng.cfg.top_k_experts, eng.cfg.num_experts, eng.cfg.moe_intermediate_size, D);
                dim3 g_dn((D + kWarpsPerBlock * 2 - 1) / (kWarpsPerBlock * 2), B);
                moe_nvfp4_down_accum_kernel<<<g_dn, kWarpsPerBlock * 32, 0, eng.stream>>>(eng.d_exp_act, eng.d_topk_ids, eng.d_topk_weights,
                    dl.d_exp_down_p, dl.d_exp_down_s, dl.d_exp_down_igs,
                    eng.d_moe_out, B, eng.cfg.top_k_experts, eng.cfg.num_experts, D, eng.cfg.moe_intermediate_size);
            }

            if (dl.post_ff_layernorm_2 != nullptr) {
                launch_rmsnorm(eng.d_moe_out, dl.post_ff_layernorm_2, eng.d_moe_out, B, D, eng.cfg.rms_norm_eps, 1.0f, eng.stream);
            }
            int total = B * D;
            residual_add_scale_kernel<<<(total + 255) / 256, 256, 0, eng.stream>>>(eng.d_mlp_out, eng.d_mlp_out, eng.d_moe_out, total, 1.0f);
        }

        // 9) post_feedforward_layernorm + residual add + layer_scalar
        launch_rmsnorm_residual_add_scale(eng.d_h, eng.d_mlp_out, dl.post_ff_layernorm, B, D, eng.cfg.rms_norm_eps, dl.layer_scalar, eng.stream);
    }

    // 10) Final RMSNorm + Batched LM-head (B<=8 uses <8>, B=9..16 uses <16> for 1x weight read)
    launch_rmsnorm(eng.d_h, eng.d_final_norm, eng.d_h_norm, B, D, eng.cfg.rms_norm_eps, 1.0f, eng.stream);
    {
        constexpr int kWarpsPerBlock = 8;
        const int grid = (eng.cfg.vocab_size + kWarpsPerBlock - 1) / kWarpsPerBlock;
        for (int b0 = 0; b0 < B; b0 += 16) {
            const int chunk_b = std::min(16, B - b0);
            const float* h_ptr = eng.d_h_norm + static_cast<int64_t>(b0) * D;
            float*       l_ptr = out_logits + static_cast<int64_t>(b0) * eng.cfg.vocab_size;
            if (chunk_b == 1) {
                if (eng.use_q4_lmhead) {
                    lm_head_q4_softcap_kernel<<<grid, kWarpsPerBlock * 32, 0, eng.stream>>>(
                        h_ptr, eng.d_lm_head_q4, eng.d_lm_head_scale, l_ptr,
                        eng.cfg.vocab_size, D, eng.cfg.final_logit_softcapping);
                } else {
                    lm_head_bf16_softcap_kernel<<<grid, kWarpsPerBlock * 32, 0, eng.stream>>>(
                        h_ptr, eng.d_embed_tokens, l_ptr,
                        eng.cfg.vocab_size, D, eng.cfg.final_logit_softcapping);
                }
            } else if (chunk_b <= 8) {
                if (eng.use_q4_lmhead) {
                    lm_head_q4_softcap_batch_kernel<8><<<grid, kWarpsPerBlock * 32, 0, eng.stream>>>(
                        h_ptr, eng.d_lm_head_q4, eng.d_lm_head_scale, l_ptr,
                        chunk_b, eng.cfg.vocab_size, D, eng.cfg.final_logit_softcapping);
                } else {
                    lm_head_bf16_softcap_batch_kernel<8><<<grid, kWarpsPerBlock * 32, 0, eng.stream>>>(
                        h_ptr, eng.d_embed_tokens, l_ptr,
                        chunk_b, eng.cfg.vocab_size, D, eng.cfg.final_logit_softcapping);
                }
            } else {
                if (eng.use_q4_lmhead) {
                    lm_head_q4_softcap_batch_kernel<16><<<grid, kWarpsPerBlock * 32, 0, eng.stream>>>(
                        h_ptr, eng.d_lm_head_q4, eng.d_lm_head_scale, l_ptr,
                        chunk_b, eng.cfg.vocab_size, D, eng.cfg.final_logit_softcapping);
                } else {
                    lm_head_bf16_softcap_batch_kernel<16><<<grid, kWarpsPerBlock * 32, 0, eng.stream>>>(
                        h_ptr, eng.d_embed_tokens, l_ptr,
                        chunk_b, eng.cfg.vocab_size, D, eng.cfg.final_logit_softcapping);
                }
            }
        }
    }
}

} // namespace detail

inline void forward_verify_batch_slot(Gemma4Engine& eng, int slot_id, const int32_t* ids, int B, int pos) {
    if (eng.total_kv_slots <= 1 || slot_id < 0 || slot_id >= eng.total_kv_slots) {
        eng.forward_verify_batch(ids, B, pos);
        return;
    }
    eng.bind_slot_kv(slot_id);
    // Multi-slot serving deliberately keeps one graph per (slot, B) and captures
    // each on first sighting: the deferral policy is single-slot only, and each
    // slot's shapes are independent, so deferring here would need per-slot stats.
    if (B >= 2 && B <= 8) {
        auto& ind = detail::batch_indirection(&eng);
        if (static_cast<int>(ind.slot_verify_graphs.size()) < eng.total_kv_slots) {
            ind.slot_verify_graphs.resize(static_cast<size_t>(eng.total_kv_slots), std::array<cudaGraphExec_t, 9>{});
        }
        cudaGraphExec_t& gexec = ind.slot_verify_graphs[static_cast<size_t>(slot_id)][static_cast<size_t>(B)];
        if (gexec == nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(eng.stream));
            cudaGraph_t graph = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(eng.stream, cudaStreamCaptureModeGlobal));
            eng.forward_device(B, 0, eng.d_pos, true, true);
            CUDA_CHECK(cudaStreamEndCapture(eng.stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
        }
        CUDA_CHECK(cudaMemcpyAsync(eng.d_token_ids, ids, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, eng.stream));
        CUDA_CHECK(cudaMemcpyAsync(eng.d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, eng.stream));
        CUDA_CHECK(cudaGraphLaunch(gexec, eng.stream));
    } else {
        eng.forward_chunk(ids, B, pos, true, true);
    }
}

inline void warmup_batch_decode_graphs(Gemma4Engine& eng, int max_batch_slots) {
    if (!detail::batch_cudagraph_enabled()) return;
    const int cap_b = std::min(detail::BatchDecodeGraphCache::kMaxB, max_batch_slots);
    if (cap_b < detail::BatchDecodeGraphCache::kMinB) return;

    std::vector<int> targets;
    const char* env = std::getenv("ZAKO_GEMMA4_WARMUP_BATCHES");
    if (env != nullptr) {
        std::string s(env);
        if (s == "0" || s == "off" || s == "false") return;
        size_t pos = 0;
        while (pos < s.size()) {
            size_t comma = s.find(',', pos);
            std::string tok = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
            int b = std::atoi(tok.c_str());
            if (b >= detail::BatchDecodeGraphCache::kMinB && b <= cap_b) {
                if (std::find(targets.begin(), targets.end(), b) == targets.end()) {
                    targets.push_back(b);
                }
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    } else {
        for (int b = detail::BatchDecodeGraphCache::kMinB; b <= std::min(cap_b, 8); ++b) {
            targets.push_back(b);
        }
        for (int b : {12, 16}) {
            if (b <= cap_b) targets.push_back(b);
        }
        if (cap_b >= detail::BatchDecodeGraphCache::kMinB &&
            std::find(targets.begin(), targets.end(), cap_b) == targets.end()) {
            targets.push_back(cap_b);
        }
    }
    if (targets.empty()) return;
    std::sort(targets.begin(), targets.end());
    const int max_b = targets.back();

    auto t0 = std::chrono::steady_clock::now();
    auto& ind = detail::batch_indirection(&eng);
    // Pre-allocate indirection & logits buffers at max_b so smaller captures are never invalidated.
    ind.ensure_capacity(eng, max_b);
    (void)ind.logits_ptr(eng, max_b);

    const int L = eng.cfg.num_hidden_layers;
    int captured = 0;
    for (int B : targets) {
        float* graph_logits = ind.logits_ptr(eng, B);
        detail::BatchDecodeGraphKey key{};
        key.B             = B;
        key.kv_mode       = (static_cast<int>(eng.kv_format) << 1) | (eng.use_fp8_kv ? 1 : 0) | (eng.keep_l0_k ? 0x10 : 0);
        key.use_q4_lmhead = eng.use_q4_lmhead ? 1 : 0;
        key.num_layers    = L;
        key.num_experts   = eng.cfg.num_experts;
        key.hidden_size   = eng.cfg.hidden_size;
        key.d_token_ids   = reinterpret_cast<uintptr_t>(eng.d_token_ids);
        key.d_h           = reinterpret_cast<uintptr_t>(eng.d_h);
        key.d_batch_pos   = reinterpret_cast<uintptr_t>(ind.d_batch_pos);
        key.d_batch_k     = reinterpret_cast<uintptr_t>(ind.d_batch_k_sliding);
        key.d_batch_v     = reinterpret_cast<uintptr_t>(ind.d_batch_v_sliding);
        key.d_batch_pt    = reinterpret_cast<uintptr_t>(ind.d_batch_page_tables);
        key.d_out_logits  = reinterpret_cast<uintptr_t>(graph_logits);
        key.d_split_m     = reinterpret_cast<uintptr_t>(ind.split_m_ptr(eng, B));

        if (ind.batch_decode_graphs.find(key) != nullptr) continue;
        CUDA_CHECK(cudaStreamSynchronize(eng.stream));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t gexec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(eng.stream, cudaStreamCaptureModeThreadLocal));
        detail::launch_decode_batch_slots_kernels(eng, ind, B, graph_logits);
        CUDA_CHECK(cudaStreamEndCapture(eng.stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(graph));
        ind.batch_decode_graphs.insert(key, gexec);
        ++captured;
    }
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[zako-gemma4] pre-captured %d batch decode CUDA graphs (max_B=%d) in %.1f ms\n",
                 captured, max_b, ms);
}

inline void forward_decode_batch_slots(
    Gemma4Engine& eng,
    int B,
    const int* h_slots,
    const int* h_tokens,
    const int* h_positions,
    float* d_out_logits_B)
{
    if (B <= 0) return;
    if (B == 1) {
        eng.forward_decode_b1_slot(h_slots[0], h_tokens[0], h_positions[0]);
        if (d_out_logits_B != nullptr && d_out_logits_B != eng.d_logits) {
            CUDA_CHECK(cudaMemcpyAsync(
                d_out_logits_B, eng.d_logits,
                static_cast<size_t>(eng.cfg.vocab_size) * sizeof(float),
                cudaMemcpyDeviceToDevice, eng.stream));
        }
        return;
    }

    const int L = eng.cfg.num_hidden_layers;

    auto& aux = detail::engine_aux(&eng);
    auto& ind = detail::batch_indirection(&eng);
    ind.ensure_capacity(eng, B);
    float* graph_logits = ind.logits_ptr(eng, B);
    float* out_logits   = (d_out_logits_B != nullptr) ? d_out_logits_B : graph_logits;

    const bool use_graph =
        detail::batch_cudagraph_enabled()
        && B >= detail::BatchDecodeGraphCache::kMinB
        && B <= detail::BatchDecodeGraphCache::kMaxB;

    cudaGraphExec_t gexec = nullptr;
    if (use_graph) {
        detail::BatchDecodeGraphKey key{};
        key.B             = B;
        key.kv_mode       = (static_cast<int>(eng.kv_format) << 1) | (eng.use_fp8_kv ? 1 : 0) | (eng.keep_l0_k ? 0x10 : 0);
        key.use_q4_lmhead = eng.use_q4_lmhead ? 1 : 0;
        key.num_layers    = L;
        key.num_experts   = eng.cfg.num_experts;
        key.hidden_size   = eng.cfg.hidden_size;
        key.d_token_ids   = reinterpret_cast<uintptr_t>(eng.d_token_ids);
        key.d_h           = reinterpret_cast<uintptr_t>(eng.d_h);
        key.d_batch_pos   = reinterpret_cast<uintptr_t>(ind.d_batch_pos);
        key.d_batch_k     = reinterpret_cast<uintptr_t>(ind.d_batch_k_sliding);
        key.d_batch_v     = reinterpret_cast<uintptr_t>(ind.d_batch_v_sliding);
        key.d_batch_pt    = reinterpret_cast<uintptr_t>(ind.d_batch_page_tables);
        key.d_out_logits  = reinterpret_cast<uintptr_t>(graph_logits);
        key.d_split_m     = reinterpret_cast<uintptr_t>(ind.split_m_ptr(eng, B));

        gexec = ind.batch_decode_graphs.find(key);
        if (gexec == nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(eng.stream));
            cudaGraph_t graph = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(eng.stream, cudaStreamCaptureModeThreadLocal));
            detail::launch_decode_batch_slots_kernels(eng, ind, B, graph_logits);
            CUDA_CHECK(cudaStreamEndCapture(eng.stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            ind.batch_decode_graphs.insert(key, gexec);
        }
    }

    const bool do_prof = aux.profiler.enabled;
    if (do_prof) {
        ind.ensure_step_prof();
        CUDA_CHECK(cudaEventRecord(ind.ev_step_start, eng.stream));
    }

    // Populate per-layer KV indirection tables on host; skip the 3 L*B H2D copies when unchanged
    bool ptrs_dirty = (ind.last_ind_b != B);
    for (int l = 0; l < L; ++l) {
        for (int b = 0; b < B; ++b) {
            const LayerKVCache& kv = eng.slot_kv_caches[static_cast<size_t>(h_slots[b])][static_cast<size_t>(l)];
            const size_t idx = static_cast<size_t>(l) * static_cast<size_t>(B) + static_cast<size_t>(b);
            if (ind.h_k_ptrs[idx] != kv.k_cache ||
                ind.h_v_ptrs[idx] != kv.v_cache ||
                ind.h_pt_ptrs[idx] != kv.d_page_table) {
                ind.h_k_ptrs[idx]  = kv.k_cache;
                ind.h_v_ptrs[idx]  = kv.v_cache;
                ind.h_pt_ptrs[idx] = kv.d_page_table;
                ptrs_dirty = true;
            }
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(eng.d_token_ids, h_tokens, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, eng.stream));
    CUDA_CHECK(cudaMemcpyAsync(ind.d_batch_pos, h_positions, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, eng.stream));
    if (ptrs_dirty) {
        const size_t lb_count = static_cast<size_t>(L) * static_cast<size_t>(B);
        CUDA_CHECK(cudaMemcpyAsync(ind.d_batch_k_sliding, ind.h_k_ptrs.data(), lb_count * sizeof(void*), cudaMemcpyHostToDevice, eng.stream));
        CUDA_CHECK(cudaMemcpyAsync(ind.d_batch_v_sliding, ind.h_v_ptrs.data(), lb_count * sizeof(void*), cudaMemcpyHostToDevice, eng.stream));
        CUDA_CHECK(cudaMemcpyAsync(ind.d_batch_page_tables, ind.h_pt_ptrs.data(), lb_count * sizeof(const int32_t*), cudaMemcpyHostToDevice, eng.stream));
        ind.last_ind_b = B;
    }

    if (gexec != nullptr) {
        CUDA_CHECK(cudaGraphLaunch(gexec, eng.stream));
        if (out_logits != graph_logits) {
            CUDA_CHECK(cudaMemcpyAsync(
                out_logits, graph_logits,
                static_cast<size_t>(B) * static_cast<size_t>(eng.cfg.vocab_size) * sizeof(float),
                cudaMemcpyDeviceToDevice, eng.stream));
        }
    } else {
        detail::launch_decode_batch_slots_kernels(eng, ind, B, out_logits);
    }

    if (do_prof) {
        CUDA_CHECK(cudaEventRecord(ind.ev_step_end, eng.stream));
        CUDA_CHECK(cudaEventSynchronize(ind.ev_step_end));
        float ms_step = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms_step, ind.ev_step_start, ind.ev_step_end));
        const double step_ns = static_cast<double>(ms_step) * 1e6;
        std::fprintf(stderr,
            "[zako-gemma4][decode_profile_ns] B=%d layers=%d step_ns=%.0f ns_per_tok=%.0f moe=%s graph=%d\n",
            B, L, step_ns, step_ns / static_cast<double>(B),
            (eng.cfg.num_experts == 0) ? "dense" : "grouped_zero_sync",
            (gexec != nullptr) ? 1 : 0);
    }
}

} // namespace gemma4
