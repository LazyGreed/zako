#pragma once

#include "zako_gemma4_types.cuh"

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
        cublasLtMatmulHeuristicResult_t heur{};
        int ret = 0;
        if (cublasLtMatmulAlgoGetHeuristic(cublas_lt, lt_nvfp4_op_desc, aDesc, bDesc, cDesc, cDesc, pref, 1, &heur, &ret) == CUBLAS_STATUS_SUCCESS && ret > 0) {
            algo = heur.algo;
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

inline void Gemma4Engine::gemm_nvfp4_dispatch(const float* X, const DeviceLinearNVFP4& w, float* Y, int B) {
    const bool swiz_inplace = detail::engine_aux(this).nvfp4_scales.is_inplace(w.weight_scale);
    if (B >= 16) {
        int b_pad = (B + 15) & ~15;
        if (apx_nvfp4_prefill && B >= 64 && b_pad <= chunk_cap) {
            // Zero-remainder padded NVFP4 cublasLt: quantize_to_nvfp4_swiz handles B < b_pad via zero scales
            if (gemm_nvfp4_lt_blackwell<float>(X, w, Y, B, b_pad)) {
                return;
            }
        }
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
}

inline bool Gemma4Engine::gemm_nvfp4_bf16in_dispatch(const __nv_bfloat16* X_bf16, const DeviceLinearNVFP4& w, float* Y, int B, bool reuse_x_fp4) {
    int b_pad = (B + 15) & ~15;
    if (apx_nvfp4_prefill && B >= 32 && b_pad <= ((chunk_cap + 15) & ~15)) {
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
    int B, int n_q_heads, int pos_offset)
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
        int k_end = q_pos_max;

        for (int k0 = k_start; k0 <= k_end; k0 += kFaKBlk) {
            int kb = std::min(kFaKBlk, k_end - k0 + 1);

            if (use_fp8_kv) {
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

            // Online softmax + causal/sliding mask + O rescale
            fa_online_softmax_kernel<<<total_rows, 256, 0, stream>>>(
                d_fa_s_f32, d_fa_p_bf16, d_fa_o_f32, d_fa_m_f32, d_fa_l_f32,
                pos_offset, q0, qb, k0, kb, HD, cfg.sliding_window, kv.is_sliding);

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

inline void Gemma4Engine::forward_device(int B, int pos_offset, const int32_t* pos_ptr, bool compute_logits, bool all_logits) {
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

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const DeviceLayer& dl = layers[l];
        const LayerKVCache& kv = kv_caches[l];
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

        // 4) Write K, V to cache (calibrated FP8 E4M3 or BF16)
        {
            int64_t total_kv = static_cast<int64_t>(B) * dl.n_kv_heads * dl.head_dim;
            int blocks = static_cast<int>((total_kv + 255) / 256);
            if (use_fp8_kv) {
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

        // 5) Attention (sliding W=1024 or global K==V, attn_scale = 1.0f for Gemma 4)
        if (do_prof) CUDA_CHECK(cudaEventRecord(aux.profiler.ev_attn_start[static_cast<size_t>(l)], stream));
        if (B == 1 && !kv.is_sliding && dl.head_dim == 512 &&
            dl.n_kv_heads > 0 && (n_q_heads % dl.n_kv_heads) == 0 && (n_q_heads / dl.n_kv_heads) <= 8 &&
            use_flash_decode && flash_decode_scratch.valid()) {
            CUDA_CHECK(launch_gemma4_flash_decode(
                d_q, kv.k_cache, kv.v_cache, d_attn_out,
                flash_decode_scratch,
                B, n_q_heads, dl.n_kv_heads, dl.head_dim,
                pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                use_fp8_kv,
                1.0f, dl.k_scale, dl.v_scale,
                pos_ptr, stream, 0, -1,
                kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs));
        } else if (B >= 16 && pos_ptr == nullptr && (dl.head_dim == 256 || dl.head_dim == 512)) {
            flash_attention_prefill_cublas(dl, kv, B, n_q_heads, pos_offset);
        } else if (B >= 16 && (dl.head_dim == 256 || dl.head_dim == 512)) {
            if (dl.head_dim == 256) {
                int g_tiles = ((B + 7) / 8) * n_q_heads;
                if (use_fp8_kv) {
                    gemma4_attention_prefill_tiled_kernel<256, true, 8><<<g_tiles, 256, 0, stream>>>(
                        d_q, kv.k_cache, kv.v_cache, d_attn_out,
                        B, n_q_heads, dl.n_kv_heads,
                        pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                        1.0f, dl.k_scale, dl.v_scale, pos_ptr,
                        kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                } else {
                    gemma4_attention_prefill_tiled_kernel<256, false, 8><<<g_tiles, 256, 0, stream>>>(
                        d_q, kv.k_cache, kv.v_cache, d_attn_out,
                        B, n_q_heads, dl.n_kv_heads,
                        pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                        1.0f, 1.0f, 1.0f, pos_ptr,
                        kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                }
            } else {
                int g_tiles = ((B + 3) / 4) * n_q_heads;
                if (use_fp8_kv) {
                    gemma4_attention_prefill_tiled_kernel<512, true, 4><<<g_tiles, 256, 0, stream>>>(
                        d_q, kv.k_cache, kv.v_cache, d_attn_out,
                        B, n_q_heads, dl.n_kv_heads,
                        pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                        1.0f, dl.k_scale, dl.v_scale, pos_ptr,
                        kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                } else {
                    gemma4_attention_prefill_tiled_kernel<512, false, 4><<<g_tiles, 256, 0, stream>>>(
                        d_q, kv.k_cache, kv.v_cache, d_attn_out,
                        B, n_q_heads, dl.n_kv_heads,
                        pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                        1.0f, 1.0f, 1.0f, pos_ptr,
                        kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                }
            }
        } else if (dl.head_dim == 256 || dl.head_dim == 512) {
            constexpr int kSplitK = 16;
            int total_bh = B * n_q_heads;
            dim3 g_p1(total_bh, kSplitK);
            if (dl.head_dim == 256) {
                if (use_fp8_kv) {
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
                if (use_fp8_kv) {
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
            if (use_fp8_kv) {
                gemma4_attention_kernel<true><<<B * n_q_heads, 256, smem_bytes, stream>>>(
                    d_q, kv.k_cache, kv.v_cache, d_attn_out,
                    B, n_q_heads, dl.n_kv_heads, dl.head_dim,
                    pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                    1.0f, dl.k_scale, dl.v_scale, pos_ptr,
                    kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
            } else {
                gemma4_attention_kernel<false><<<B * n_q_heads, 256, smem_bytes, stream>>>(
                    d_q, kv.k_cache, kv.v_cache, d_attn_out,
                    B, n_q_heads, dl.n_kv_heads, dl.head_dim,
                    pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                    1.0f, 1.0f, 1.0f, pos_ptr,
                    kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
            }
        }
        if (do_prof) CUDA_CHECK(cudaEventRecord(aux.profiler.ev_attn_end[static_cast<size_t>(l)], stream));

        // 6) Output projection + post_attention_layernorm + residual add
        gemm_f8_dispatch(d_attn_out, dl.o_proj, d_o_out, B);
        launch_rmsnorm(d_o_out, dl.post_attn_layernorm, d_o_out, B, D, cfg.rms_norm_eps, 1.0f, stream);
        {
            int total = B * D;
            residual_add_scale_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
                d_h, d_h, d_o_out, total, 1.0f);
        }

        // 7) Shared MLP branch (NVFP4 GeGLU; Tensor Core BF16 GEMM for B >= 16)
        launch_rmsnorm(d_h, dl.pre_ff_layernorm, d_h_norm, B, D, cfg.rms_norm_eps, 1.0f, stream);
        gemm_nvfp4_dispatch(d_h_norm, dl.mlp_gate, d_mlp_gate, B);
        gemm_nvfp4_dispatch(d_h_norm, dl.mlp_up, d_mlp_up, B);
        {
            int n_act = B * dl.mlp_gate.N;
            geglu_tanh_kernel<<<(n_act + 255) / 256, 256, 0, stream>>>(
                d_mlp_gate, d_mlp_up, d_mlp_act, n_act);
        }
        gemm_nvfp4_dispatch(d_mlp_act, dl.mlp_down, d_mlp_out, B);
        if (dl.post_ff_layernorm_1 != nullptr) {
            launch_rmsnorm(d_mlp_out, dl.post_ff_layernorm_1, d_mlp_out, B, D, cfg.rms_norm_eps, 1.0f, stream);
        }

        // 8) MoE branch (Zero-CPU-sync GPU-native top-8 of 128 NVFP4 experts)
        // Complexity per layer (L=30, E=128, k=8, D=2816, I_moe=704):
        //   - Zero-sync grouped path (8 <= B <= moe_grouped_max_b, default 512):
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

                std::vector<int32_t> h_exp_counts(cfg.num_experts);
                std::vector<int32_t> h_exp_offsets(cfg.num_experts);
                CUDA_CHECK(cudaMemcpyAsync(h_exp_counts.data(), d_exp_counts,
                    cfg.num_experts * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(h_exp_offsets.data(), d_exp_offsets,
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
            } else if (B >= 8 && cfg.num_experts <= 128) {
                const int total_pairs = B * cfg.top_k_experts;
                moe_bucket_tokens_kernel<<<1, 256, 0, stream>>>(
                    d_topk_ids, d_exp_counts, d_exp_offsets, d_exp_slots, d_exp_inv_slots,
                    total_pairs, cfg.num_experts);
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
                moe_reduce_topk_kernel<<<(B * D + 255) / 256, 256, 0, stream>>>(
                    d_exp_down_out, d_moe_out, B, cfg.top_k_experts, D);
            } else {
                dim3 g_gu((cfg.moe_intermediate_size + kWarpsPerBlock - 1) / kWarpsPerBlock, B * cfg.top_k_experts);
                moe_nvfp4_gate_up_geglu_kernel<<<g_gu, kWarpsPerBlock * 32, 0, stream>>>(
                    d_h_norm, d_topk_ids,
                    dl.d_exp_gate_p, dl.d_exp_gate_s, dl.d_exp_gate_igs,
                    dl.d_exp_up_p, dl.d_exp_up_s, dl.d_exp_up_igs,
                    d_exp_act, B, cfg.top_k_experts, cfg.num_experts, cfg.moe_intermediate_size, D);
                dim3 g_dn((D + kWarpsPerBlock - 1) / kWarpsPerBlock, B);
                moe_nvfp4_down_accum_kernel<<<g_dn, kWarpsPerBlock * 32, 0, stream>>>(
                    d_exp_act, d_topk_ids, d_topk_weights,
                    dl.d_exp_down_p, dl.d_exp_down_s, dl.d_exp_down_igs,
                    d_moe_out, B, cfg.top_k_experts, cfg.num_experts, D, cfg.moe_intermediate_size);
            }

            if (dl.post_ff_layernorm_2 != nullptr) {
                launch_rmsnorm(d_moe_out, dl.post_ff_layernorm_2, d_moe_out, B, D, cfg.rms_norm_eps, 1.0f, stream);
            }

            // Combine shared MLP + MoE outputs
            int total = B * D;
            residual_add_scale_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
                d_mlp_out, d_mlp_out, d_moe_out, total, 1.0f);
        }
        if (do_prof) CUDA_CHECK(cudaEventRecord(aux.profiler.ev_moe_end[static_cast<size_t>(l)], stream));

        // 9) post_feedforward_layernorm + residual add + layer_scalar
        launch_rmsnorm(d_mlp_out, dl.post_ff_layernorm, d_mlp_out, B, D, cfg.rms_norm_eps, 1.0f, stream);
        {
            int total = B * D;
            residual_add_scale_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
                d_h, d_h, d_mlp_out, total, dl.layer_scalar);
        }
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
                for (int b = 0; b < B; ++b) {
                    if (use_q4_lmhead) {
                        lm_head_q4_softcap_kernel<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                            d_h_norm + static_cast<int64_t>(b) * D,
                            d_lm_head_q4, d_lm_head_scale,
                            d_logits + static_cast<int64_t>(b) * cfg.vocab_size,
                            cfg.vocab_size, D, cfg.final_logit_softcapping);
                    } else {
                        lm_head_bf16_softcap_kernel<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                            d_h_norm + static_cast<int64_t>(b) * D,
                            d_embed_tokens,
                            d_logits + static_cast<int64_t>(b) * cfg.vocab_size,
                            cfg.vocab_size, D, cfg.final_logit_softcapping);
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

inline void Gemma4Engine::forward_chunk(const int32_t* ids, int B, int pos_offset, bool compute_logits, bool all_logits) {
    CUDA_CHECK(cudaMemcpyAsync(d_token_ids, ids, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    forward_device(B, pos_offset, nullptr, compute_logits, all_logits);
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

} // namespace gemma4
