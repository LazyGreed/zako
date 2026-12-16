#pragma once
// BlackwellLAMQEngine member module: dense linear execution (GEMV/TC/BF16), Hyper-Connection mix+inject, and LM head.

    // ========================================================================
    // Dense Linear Execution (T=1 fast GEMV vs T>1 dequant + cuBLAS BF16 GEMM)
    // ========================================================================
    template <typename Tout, int MAX_T>
    void dispatch_dense_batched(const DenseLinearGPU& lin, const __nv_bfloat16* x, Tout* y, int T, cudaStream_t st, float* f32_rot, bool x_already_rot = false) {
        if (lin.fmt == FMT_NVFP4R) {
            int total_blks = T * (lin.N >> 4);
            block16_rht_in_sm120_kernel<__nv_bfloat16><<<(total_blks * 16 + 255) / 256, 256, 0, st>>>(x, lin.d_s_in, f32_rot, T, lin.N);
            lamq_nvfp4r_gemm_t_sm120_kernel<Tout, MAX_T><<<(lin.M + 3) / 4, 128, 0, st>>>(
                f32_rot, (const uint8_t*)lin.d_codes, lin.d_bscales, lin.d_outer, y, lin.M, lin.N, T);
            return;
        }
        if (!x_already_rot) launch_fwht_rht_bf16_in(x, lin.d_s_in, f32_rot, T, lin.N, st);
        int g4 = (lin.M + 3) / 4;
        switch (lin.fmt) {
            case FMT_LM8:
                if (lin.M <= 256 && lin.N >= 4096) lamq_lm8_gemm_t_wide_sm120_kernel<Tout, MAX_T><<<lin.M, 256, 0, st>>>(f32_rot, (const uint8_t*)lin.d_codes, lin.d_scales, lin.d_lut, y, lin.M, lin.N, T);
                else if constexpr (MAX_T <= 8) {
                    if ((lin.N & 511) == 0) lamq_lm8_gemm_t_smem_sm120_kernel<Tout, MAX_T><<<(lin.M + 15) / 16, 256, 0, st>>>(f32_rot, (const uint8_t*)lin.d_codes, lin.d_scales, lin.d_lut, y, lin.M, lin.N, T, nullptr, lin.M);
                    else lamq_lm8_gemm_t_sm120_kernel<Tout, MAX_T><<<g4, 128, 0, st>>>(f32_rot, (const uint8_t*)lin.d_codes, lin.d_scales, lin.d_lut, y, lin.M, lin.N, T, nullptr, lin.M);
                } else lamq_lm8_gemm_t_sm120_kernel<Tout, MAX_T><<<g4, 128, 0, st>>>(f32_rot, (const uint8_t*)lin.d_codes, lin.d_scales, lin.d_lut, y, lin.M, lin.N, T, nullptr, lin.M);
                break;
            case FMT_LM6:  lamq_lm6_gemm_t_sm120_kernel<Tout, MAX_T><<<g4, 128, 0, st>>>(f32_rot, (const uint8_t*)lin.d_codes, lin.d_scales, lin.d_lut, y, lin.M, lin.N, T, nullptr, lin.M); break;
            case FMT_LM5:
                if (lin.N == 8192) lamq_lm5_gemm_t_n8192_sm120_kernel<Tout, MAX_T><<<lin.M, 256, 0, st>>>(f32_rot, (const uint32_t*)lin.d_codes, lin.d_scales, lin.d_lut, y, lin.M, T);
                else lamq_lm5_gemm_t_sm120_kernel<Tout, MAX_T><<<g4, 128, 0, st>>>(f32_rot, (const uint32_t*)lin.d_codes, lin.d_scales, lin.d_lut, y, lin.M, lin.N, T);
                break;
            case FMT_LM4:  lamq_lm4_gemm_t_sm120_kernel<Tout, MAX_T><<<g4, 128, 0, st>>>(f32_rot, (const uint8_t*)lin.d_codes, lin.d_scales, lin.d_lut, y, lin.M, lin.N, T); break;
            case FMT_RTR2: lamq_rtr_gemm_t_sm120_kernel<2, Tout, MAX_T><<<(lin.M + 31) / 32, 256, 0, st>>>(f32_rot, (const uint32_t*)lin.d_codes, lin.d_scales, lin.d_lut, y, lin.M, lin.N, T, nullptr, lin.M); break;
            case FMT_RTR3: lamq_rtr_gemm_t_sm120_kernel<3, Tout, MAX_T><<<(lin.M + 31) / 32, 256, 0, st>>>(f32_rot, (const uint32_t*)lin.d_codes, lin.d_scales, lin.d_lut, y, lin.M, lin.N, T, nullptr, lin.M); break;
            case FMT_RTR4: lamq_rtr_gemm_t_sm120_kernel<4, Tout, MAX_T><<<(lin.M + 31) / 32, 256, 0, st>>>(f32_rot, (const uint32_t*)lin.d_codes, lin.d_scales, lin.d_lut, y, lin.M, lin.N, T, nullptr, lin.M); break;
            default: break;
        }
    }

    void run_dense_f32out(const DenseLinearGPU& lin, const __nv_bfloat16* x, float* y_f32, int T) {
        if (T == 1) {
            if (lin.fmt == FMT_NVFP4R) {
                int blks = (lin.N >> 4);
                block16_rht_in_sm120_kernel<__nv_bfloat16><<<(blks * 16 + 255) / 256, 256, 0, stream>>>(x, lin.d_s_in, d_f32_a, 1, lin.N);
                if (lin.N == 256) {
                    lamq_nvfp4r_gemv_n256_32r_kernel<float><<<(lin.M + 31) / 32, 128, 0, stream>>>(
                        d_f32_a, (const uint8_t*)lin.d_codes, lin.d_bscales, lin.d_outer, y_f32, lin.M);
                } else {
                    lamq_nvfp4r_gemv_sm120_kernel<<<(lin.M + 3) / 4, 128, 0, stream>>>(
                        d_f32_a, (const uint8_t*)lin.d_codes, lin.d_bscales, lin.d_outer, y_f32, lin.M, lin.N);
                }
                return;
            }
            launch_fwht_rht_bf16_in(x, lin.d_s_in, d_f32_a, 1, lin.N, stream);
            int g4 = (lin.M + 3) / 4;
            switch (lin.fmt) {
                case FMT_LM8:
                    if (lin.N == 256) lamq_lm8_gemv_n256_32r_kernel<float><<<(lin.M + 31) / 32, 128, 0, stream>>>(d_f32_a, (const uint8_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_f32, lin.M);
                    else if (lin.M <= 256 && lin.N >= 4096) lamq_lm8_gemv_wide_u4_kernel<float><<<lin.M, 128, 0, stream>>>(d_f32_a, (const uint8_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_f32, lin.M, lin.N);
                    else lamq_lm8_gemv_u4_kernel<float><<<(lin.M + 7) / 8, 256, 0, stream>>>(d_f32_a, (const uint8_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_f32, lin.M, lin.N);
                    break;
                case FMT_LM6: lamq_lm6_gemv_sm120_kernel<<<g4, 128, 0, stream>>>(d_f32_a, (const uint8_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_f32, lin.M, lin.N); break;
                case FMT_LM5:
                    if (lin.N == 8192) lamq_lm5_gemv_n8192_fast_kernel<float><<<lin.M, 256, 0, stream>>>(d_f32_a, (const uint32_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_f32, lin.M);
                    else if (lin.N == 2048) lamq_lm5_gemm_t_sm120_kernel<float, 1><<<(lin.M + 3) / 4, 128, 0, stream>>>(d_f32_a, (const uint32_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_f32, lin.M, lin.N, 1);
                    else if (lin.M <= 512 && lin.N >= 2048) lamq_lm5_gemv_wide_sm120_kernel<<<lin.M, 128, 0, stream>>>(d_f32_a, (const uint32_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_f32, lin.M, lin.N);
                    else lamq_lm5_gemv_sm120_kernel<<<g4, 128, 0, stream>>>(d_f32_a, (const uint32_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_f32, lin.M, lin.N);
                    break;
                case FMT_LM4: lamq_lm4_gemv_sm120_kernel<<<g4, 128, 0, stream>>>(d_f32_a, (const uint8_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_f32, lin.M, lin.N); break;
                case FMT_RTR2: lamq_rtr_gemv_fast_kernel<2, float><<<(lin.M + 31) / 32, 256, 0, stream>>>(d_f32_a, (const uint32_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_f32, lin.M, lin.N); break;
                case FMT_RTR3: lamq_rtr_gemv_fast_kernel<3, float><<<(lin.M + 31) / 32, 256, 0, stream>>>(d_f32_a, (const uint32_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_f32, lin.M, lin.N); break;
                case FMT_RTR4: lamq_rtr_gemv_fast_kernel<4, float><<<(lin.M + 31) / 32, 256, 0, stream>>>(d_f32_a, (const uint32_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_f32, lin.M, lin.N); break;
                default: break;
            }
            return;
        }
        if (T <= 8) { dispatch_dense_batched<float, 8>(lin, x, y_f32, T, stream, d_f32_a); return; }
        if (T <= 16) { dispatch_dense_batched<float, 16>(lin, x, y_f32, T, stream, d_f32_a); return; }
        if (false) {
            // Rotate input x -> d_f32_a[N]
            if (lin.fmt == FMT_NVFP4R) {
                int blks = (lin.N >> 4);
                int threads = 256;
                int grid = (blks * 16 + threads - 1) / threads;
                block16_rht_in_sm120_kernel<__nv_bfloat16><<<grid, threads, 0, stream>>>(x, lin.d_s_in, d_f32_a, 1, lin.N);
                lamq_nvfp4r_gemv_sm120_kernel<<<(lin.M + 3) / 4, 128, 0, stream>>>(
                    d_f32_a, (const uint8_t*)lin.d_codes, lin.d_bscales, lin.d_outer, y_f32, lin.M, lin.N);
                return;
            }
            launch_fwht_rht_bf16_in(x, lin.d_s_in, d_f32_a, 1, lin.N, stream);
            int g4 = (lin.M + 3) / 4;
            switch (lin.fmt) {
                case FMT_LM8:
                    lamq_lm8_gemv_sm120_kernel<<<g4, 128, 0, stream>>>(d_f32_a, (const uint8_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_f32, lin.M, lin.N);
                    break;
                case FMT_LM6:
                    lamq_lm6_gemv_sm120_kernel<<<g4, 128, 0, stream>>>(d_f32_a, (const uint8_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_f32, lin.M, lin.N);
                    break;
                case FMT_LM5:
                    lamq_lm5_gemv_sm120_kernel<<<g4, 128, 0, stream>>>(d_f32_a, (const uint32_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_f32, lin.M, lin.N);
                    break;
                case FMT_LM4:
                    lamq_lm4_gemv_sm120_kernel<<<g4, 128, 0, stream>>>(d_f32_a, (const uint8_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_f32, lin.M, lin.N);
                    break;
                case FMT_RTR2:
                    lamq_rtr_gemv_sm120_kernel<2><<<(lin.M + 3) / 4, 128, 0, stream>>>(d_f32_a, (const uint32_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_f32, lin.M, lin.N);
                    break;
                case FMT_RTR3:
                    lamq_rtr_gemv_sm120_kernel<3><<<(lin.M + 3) / 4, 128, 0, stream>>>(d_f32_a, (const uint32_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_f32, lin.M, lin.N);
                    break;
                case FMT_RTR4:
                    lamq_rtr_gemv_sm120_kernel<4><<<(lin.M + 3) / 4, 128, 0, stream>>>(d_f32_a, (const uint32_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_f32, lin.M, lin.N);
                    break;
                default: break;
            }
            return;
        }

        if (T >= 2 && T <= 8) { dispatch_dense_batched<float, 8>(lin, x, y_f32, T, stream, d_f32_a); return; }
        
        run_dense_tc<float>(lin, x, y_f32, T, false);
    }

    template <typename OutT>
    void run_dense_tc(const DenseLinearGPU& lin, const __nv_bfloat16* x, OutT* y_out, int T, bool x_already_rot = false) {
        // Wave 10B: Direct-BF16 FWHT/block16-RHT (zero d_f32_a round-trip) + stream2 dequant overlap (T>=256) + direct BF16/F32 cuBLAS output!
        bool overlap_dq = false; // Wave 16A A/B: cross-stream event syncs per dense proj hurt 64K prefill on WSL2
        cudaStream_t dq_st = overlap_dq ? stream2 : stream;
        if (overlap_dq) {
            CUDA_CHECK(cudaEventRecord(ev1, stream));
            CUDA_CHECK(cudaStreamWaitEvent(stream2, ev1, 0));
        }
        int64_t mn = (int64_t)lin.M * lin.N;
        switch (lin.fmt) {
            case FMT_LM8:
                dequant_lm8_to_bf16_kernel<<<((mn >> 3) + 255) / 256, 256, 0, dq_st>>>((const uint8_t*)lin.d_codes, lin.d_scales, lin.d_lut, d_w_dequant, lin.M, lin.N);
                break;
            case FMT_LM6:
                dequant_lm6_to_bf16_kernel<<<((mn >> 2) + 255) / 256, 256, 0, dq_st>>>((const uint8_t*)lin.d_codes, lin.d_scales, lin.d_lut, d_w_dequant, lin.M, lin.N);
                break;
            case FMT_LM5:
                dequant_lm5_to_bf16_kernel<<<(lin.M + 31) / 32, 256, 0, dq_st>>>((const uint32_t*)lin.d_codes, lin.d_scales, lin.d_lut, d_w_dequant, lin.M, lin.N);
                break;
            case FMT_LM4:
                dequant_lm4_to_bf16_kernel<<<((mn >> 1) + 255) / 256, 256, 0, dq_st>>>((const uint8_t*)lin.d_codes, lin.d_scales, lin.d_lut, d_w_dequant, lin.M, lin.N);
                break;
            case FMT_RTR2:
                dequant_rtr_to_bf16_kernel<2><<<(lin.M + 31) / 32, 256, 0, dq_st>>>((const uint32_t*)lin.d_codes, lin.d_scales, lin.d_lut, d_w_dequant, lin.M, lin.N);
                break;
            case FMT_RTR3:
                dequant_rtr_to_bf16_kernel<3><<<(lin.M + 31) / 32, 256, 0, dq_st>>>((const uint32_t*)lin.d_codes, lin.d_scales, lin.d_lut, d_w_dequant, lin.M, lin.N);
                break;
            case FMT_RTR4:
                dequant_rtr_to_bf16_kernel<4><<<(lin.M + 31) / 32, 256, 0, dq_st>>>((const uint32_t*)lin.d_codes, lin.d_scales, lin.d_lut, d_w_dequant, lin.M, lin.N);
                break;
            case FMT_NVFP4R:
                dequant_nvfp4r_to_bf16_kernel<<<((mn >> 3) + 255) / 256, 256, 0, dq_st>>>((const uint8_t*)lin.d_codes, lin.d_bscales, lin.d_outer, d_w_dequant, lin.M, lin.N);
                break;
            default: break;
        }
        if (overlap_dq) {
            CUDA_CHECK(cudaEventRecord(ev2, stream2));
        }
        if (!x_already_rot) {
            if (lin.fmt == FMT_NVFP4R) {
                int total_blks = T * (lin.N >> 4);
                block16_rht_in_sm120_kernel<__nv_bfloat16, __nv_bfloat16><<<(total_blks * 16 + 255) / 256, 256, 0, stream>>>(x, lin.d_s_in, d_bf16_a, T, lin.N);
            } else {
                launch_fwht_rht_bf16_in_bf16(x, lin.d_s_in, d_bf16_a, T, lin.N, stream);
            }
        }
        if (overlap_dq) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, ev2, 0));
        }
        float alpha = 1.0f, beta = 0.0f;
        cudaDataType_t ctype = (sizeof(OutT) == 2) ? CUDA_R_16BF : CUDA_R_32F;
        CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            lin.M, T, lin.N,
            &alpha,
            d_w_dequant, CUDA_R_16BF, lin.N,
            d_bf16_a, CUDA_R_16BF, lin.N,
            &beta,
            y_out, ctype, lin.M,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ));
    }

    void run_dense_bf16out(const DenseLinearGPU& lin, const __nv_bfloat16* x, __nv_bfloat16* y_bf16, int T, bool x_already_rot = false) {
        if (T == 1 && (lin.fmt == FMT_LM8 || lin.fmt == FMT_RTR4 || (lin.fmt == FMT_LM5 && (lin.N == 2048 || lin.N == 8192)))) {
            if (!x_already_rot) launch_fwht_rht_bf16_in(x, lin.d_s_in, d_f32_a, 1, lin.N, stream);
            if (lin.fmt == FMT_LM8) {
                if (lin.N == 256) lamq_lm8_gemv_n256_32r_kernel<__nv_bfloat16><<<(lin.M + 31) / 32, 128, 0, stream>>>(d_f32_a, (const uint8_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_bf16, lin.M);
                else if (lin.M <= 256 && lin.N >= 4096) lamq_lm8_gemv_wide_u4_kernel<__nv_bfloat16><<<lin.M, 128, 0, stream>>>(d_f32_a, (const uint8_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_bf16, lin.M, lin.N);
                else lamq_lm8_gemv_u4_kernel<__nv_bfloat16><<<(lin.M + 7) / 8, 256, 0, stream>>>(d_f32_a, (const uint8_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_bf16, lin.M, lin.N);
            } else if (lin.fmt == FMT_LM5) {
                if (lin.N == 8192) lamq_lm5_gemv_n8192_fast_kernel<__nv_bfloat16><<<lin.M, 256, 0, stream>>>(d_f32_a, (const uint32_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_bf16, lin.M);
                else lamq_lm5_gemm_t_sm120_kernel<__nv_bfloat16, 1><<<(lin.M + 3) / 4, 128, 0, stream>>>(d_f32_a, (const uint32_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_bf16, lin.M, lin.N, 1);
            } else {
                lamq_rtr_gemv_fast_kernel<4, __nv_bfloat16><<<(lin.M + 31) / 32, 256, 0, stream>>>(d_f32_a, (const uint32_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_bf16, lin.M, lin.N);
            }
            return;
        }
        if (T == 1) { dispatch_dense_batched<__nv_bfloat16, 1>(lin, x, y_bf16, 1, stream, d_f32_a, x_already_rot); return; }
        if (apx_force_bf16) { run_dense_tc<__nv_bfloat16>(lin, x, y_bf16, T, x_already_rot); return; }
        if (T >= 2 && T <= 8) { dispatch_dense_batched<__nv_bfloat16, 8>(lin, x, y_bf16, T, stream, d_f32_a, x_already_rot); return; }
        if (T >= 9 && T <= 16) { dispatch_dense_batched<__nv_bfloat16, 16>(lin, x, y_bf16, T, stream, d_f32_a, x_already_rot); return; }
        run_dense_tc<__nv_bfloat16>(lin, x, y_bf16, T, x_already_rot);
    }

    bool can_run_t1_on_stream2(const DenseLinearGPU& lin) const {
        return (lin.fmt == FMT_LM8 || lin.fmt == FMT_RTR4 || (lin.fmt == FMT_LM5 && (lin.N == 2048 || lin.N == 8192)));
    }

    void run_dense_bf16out_t1_stream(const DenseLinearGPU& lin, const __nv_bfloat16* x, __nv_bfloat16* y_bf16, cudaStream_t st, float* f32_scratch) {
        launch_fwht_rht_bf16_in(x, lin.d_s_in, f32_scratch, 1, lin.N, st);
        if (lin.fmt == FMT_LM8) {
            if (lin.N == 256) lamq_lm8_gemv_n256_32r_kernel<__nv_bfloat16><<<(lin.M + 31) / 32, 128, 0, st>>>(f32_scratch, (const uint8_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_bf16, lin.M);
            else if (lin.M <= 256 && lin.N >= 4096) lamq_lm8_gemv_wide_u4_kernel<__nv_bfloat16><<<lin.M, 128, 0, st>>>(f32_scratch, (const uint8_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_bf16, lin.M, lin.N);
            else lamq_lm8_gemv_u4_kernel<__nv_bfloat16><<<(lin.M + 7) / 8, 256, 0, st>>>(f32_scratch, (const uint8_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_bf16, lin.M, lin.N);
        } else if (lin.fmt == FMT_LM5) {
            if (lin.N == 8192) lamq_lm5_gemv_n8192_fast_kernel<__nv_bfloat16><<<lin.M, 256, 0, st>>>(f32_scratch, (const uint32_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_bf16, lin.M);
            else lamq_lm5_gemm_t_sm120_kernel<__nv_bfloat16, 1><<<(lin.M + 3) / 4, 128, 0, st>>>(f32_scratch, (const uint32_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_bf16, lin.M, lin.N, 1);
        } else {
            lamq_rtr_gemv_fast_kernel<4, __nv_bfloat16><<<(lin.M + 31) / 32, 256, 0, st>>>(f32_scratch, (const uint32_t*)lin.d_codes, lin.d_scales, lin.d_lut, y_bf16, lin.M, lin.N);
        }
    }

    void run_bf16_linear(const __nv_bfloat16* W, const __nv_bfloat16* x, __nv_bfloat16* y, int M, int N, int T) {
        if (T == 1) {
            if (M <= 1024 && (N & 7) == 0) lamq_bf16_gemv_wide_u4_kernel<__nv_bfloat16><<<M, 128, 0, stream>>>(x, W, y, M, N);
            else lamq_bf16_gemv_sm120_kernel<__nv_bfloat16, __nv_bfloat16><<<(M + 3) / 4, 128, 0, stream>>>(x, W, y, M, N);
        } else if (T <= 16 && M <= 64 && N >= 1024 && (N & 7) == 0) {
            lamq_bf16_gemm_t_smallm_sm120_kernel<__nv_bfloat16><<<dim3(M, T), 256, 0, stream>>>(x, W, y, M, N);
        } else if (T <= 8) {
            lamq_bf16_gemm_t_sm120_kernel<__nv_bfloat16, 8><<<(M + 3) / 4, 128, 0, stream>>>(x, W, y, M, N, T, nullptr, M);
        } else {
            float alpha = 1.0f, beta = 0.0f;
            CUBLAS_CHECK(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                M, T, N,
                &alpha,
                W, CUDA_R_16BF, N,
                x, CUDA_R_16BF, N,
                &beta,
                y, CUDA_R_16BF, M,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            ));
        }
    }

    // ========================================================================
    // Hyper-Connection Mix + Inject
    // ========================================================================
    void run_hc_tail_t1(const GatedResidualGPU& hc, __nv_bfloat16* mixed_out, __nv_bfloat16* inj_out) {
        // 2. Fused down_q (256 blocks) + block_inject (4 blocks) -> d_mix_w[256] + inj_out[4]
        // Eliminates 80 launches + 320 cross-stream CUDA graph event nodes/tok!
        int n_blk = 256 + (inj_out != nullptr ? C : 0);
        if (hc.down_q.fmt == FMT_LM8) {
            lamq_lm8_gemv_wide_u4_silu_kernel<<<n_blk, 128, 0, stream>>>(
                d_f32_a, (const uint8_t*)hc.down_q.d_codes, hc.down_q.d_scales, hc.down_q.d_lut, d_mix_w, 256, CH, 0.25f,
                d_h_norm, hc.d_block_inject, inj_out);
        } else {
            lamq_lm5_gemv_n8192_silu_kernel<<<n_blk, 256, 0, stream>>>(
                d_f32_a, (const uint32_t*)hc.down_q.d_codes, hc.down_q.d_scales, hc.down_q.d_lut, d_mix_w, 256, 0.25f,
                d_h_norm, hc.d_block_inject, inj_out);
        }
        // 3. Fused inline RHT(256) + up_q [4*2048, 256] + HC Mix -> mixed_out[2048]
        if (hc.up_q.fmt == FMT_LM8) {
            lamq_lm8_gemv_n256_rht_mix_kernel<<<H / 16, 256, 0, stream>>>(
                d_mix_w, hc.up_q.d_s_in, (const uint8_t*)hc.up_q.d_codes, hc.up_q.d_scales, hc.up_q.d_lut, d_h_norm, mixed_out);
        } else if (hc.up_q.fmt == FMT_LM5) {
            lamq_lm5_gemv_n256_rht_mix_kernel<<<H / 16, 256, 0, stream>>>(
                d_mix_w, hc.up_q.d_s_in, (const uint32_t*)hc.up_q.d_codes, hc.up_q.d_scales, hc.up_q.d_lut, d_h_norm, mixed_out);
        } else {
            lamq_nvfp4r_gemv_n256_rht_mix_kernel<<<H / 16, 256, 0, stream>>>(
                d_mix_w, hc.up_q.d_s_in, (const uint8_t*)hc.up_q.d_codes, hc.up_q.d_bscales, hc.up_q.d_outer, d_h_norm, mixed_out);
        }
    }

    template <int MAX_T>
    void run_hc_tail_batched(const GatedResidualGPU& hc, __nv_bfloat16* mixed_out, __nv_bfloat16* inj_out, int T) {
        int n_blk = 256 + (inj_out != nullptr ? C : 0);
        if (hc.down_q.fmt == FMT_LM8) {
            lamq_lm8_gemm_wide_u4_silu_batched_kernel<MAX_T><<<n_blk, 128, 0, stream>>>(
                d_f32_a, (const uint8_t*)hc.down_q.d_codes, hc.down_q.d_scales, hc.down_q.d_lut, d_mix_w, 256, CH, T, 0.25f,
                d_h_norm, hc.d_block_inject, inj_out);
        } else {
            lamq_lm5_gemm_n8192_silu_batched_kernel<MAX_T><<<n_blk, 256, 0, stream>>>(
                d_f32_a, (const uint32_t*)hc.down_q.d_codes, hc.down_q.d_scales, hc.down_q.d_lut, d_mix_w, 256, T, 0.25f,
                d_h_norm, hc.d_block_inject, inj_out);
        }
        if (hc.up_q.fmt == FMT_LM8) {
            lamq_lm8_gemm_n256_rht_mix_batched_kernel<MAX_T><<<H / 16, 256, 0, stream>>>(
                d_mix_w, hc.up_q.d_s_in, (const uint8_t*)hc.up_q.d_codes, hc.up_q.d_scales, hc.up_q.d_lut, d_h_norm, mixed_out, T);
        } else if (hc.up_q.fmt == FMT_LM5) {
            lamq_lm5_gemm_n256_rht_mix_batched_kernel<MAX_T><<<H / 16, 256, 0, stream>>>(
                d_mix_w, hc.up_q.d_s_in, (const uint32_t*)hc.up_q.d_codes, hc.up_q.d_scales, hc.up_q.d_lut, d_h_norm, mixed_out, T);
        } else {
            lamq_nvfp4r_gemm_n256_rht_mix_batched_kernel<MAX_T><<<H / 16, 256, 0, stream>>>(
                d_mix_w, hc.up_q.d_s_in, (const uint8_t*)hc.up_q.d_codes, hc.up_q.d_bscales, hc.up_q.d_outer, d_h_norm, mixed_out, T);
        }
    }

    void run_hc(const GatedResidualGPU& hc, const __nv_bfloat16* h_in_4, __nv_bfloat16* mixed_out, __nv_bfloat16* inj_out, int T) {
        if (T == 1 && !hc.is_bf16_weights && (hc.down_q.fmt == FMT_LM8 || hc.down_q.fmt == FMT_LM5) &&
            (hc.up_q.fmt == FMT_LM8 || hc.up_q.fmt == FMT_LM5 || hc.up_q.fmt == FMT_NVFP4R)) {
            // 1. Fused RMSNorm(4x2048) + FWHT(8192) (512 threads, 1-pass reg-cached, bit-exact) -> d_h_norm + d_f32_a
            qwen4_hc_rmsnorm_fwht8192_sm120_kernel<<<1, 512, 0, stream>>>(
                h_in_4, hc.d_hc_norm, hc.down_q.d_s_in, d_h_norm, d_f32_a, EPS);
            run_hc_tail_t1(hc, mixed_out, inj_out);
            return;
        }
        // Wave M3 Opt 3 + Wave 16B: Fused 3-kernel batched HC for T=2..16 (<8> for T<=8, <16> for 9<=T<=16)!
        if (T >= 2 && T <= 16 && !hc.is_bf16_weights && (hc.down_q.fmt == FMT_LM8 || hc.down_q.fmt == FMT_LM5) &&
            (hc.up_q.fmt == FMT_LM8 || hc.up_q.fmt == FMT_LM5 || hc.up_q.fmt == FMT_NVFP4R)) {
            qwen4_hc_rmsnorm_fwht8192_f32_batched_sm120_kernel<<<T, 512, 0, stream>>>(
                h_in_4, hc.d_hc_norm, hc.down_q.d_s_in, d_h_norm, d_f32_a, EPS);
            if (T <= 8) run_hc_tail_batched<8>(hc, mixed_out, inj_out, T);
            else        run_hc_tail_batched<16>(hc, mixed_out, inj_out, T);
            return;
        }
        // Wave 10B: Fused multi-token HC for T > 8 (Prefill & Verify T=16..128):
        // 1-pass RMSNorm + FWHT8192 -> d_h_norm + d_bf16_a, plus direct-BF16 up_q!
        if (T > 8 && !hc.is_bf16_weights && hc.down_q.fmt != FMT_NVFP4R) {
            qwen4_hc_rmsnorm_fwht8192_bf16_batched_sm120_kernel<<<T, 512, 0, stream>>>(
                h_in_4, hc.d_hc_norm, hc.down_q.d_s_in, d_h_norm, d_bf16_a, EPS,
                inj_out ? hc.d_block_inject : nullptr, inj_out);
            run_dense_tc<float>(hc.down_q, d_h_norm, d_f32_b, T, true);
            qwen4_silu_div_sm120_kernel<<<(T * 256 + 255) / 256, 256, 0, stream>>>(d_f32_b, d_mix_w, T * 256, 0.25f);
            run_dense_tc<float>(hc.up_q, d_mix_w, d_f32_b, T, false);
            dim3 g((H + 255) / 256, T);
            qwen4_hc_mix_inj_sm120_kernel<float><<<g, 256, 0, stream>>>(d_h_norm, d_f32_b, nullptr, mixed_out, nullptr, T, C, H);
            return;
        }
        // Generic / T=2..8 / final_mixer path
        qwen4_rms_norm_sm120_kernel<<<T * C, 256, 0, stream>>>(h_in_4, hc.d_hc_norm, d_h_norm, T * C, H, C, EPS);
        if (hc.is_bf16_weights) {
            run_bf16_linear(hc.d_down_bf16, d_h_norm, d_mix_w, 256, CH, T);
            qwen4_silu_div_bf16_sm120_kernel<<<(T * 256 + 255) / 256, 256, 0, stream>>>(d_mix_w, d_mix_w, T * 256, 0.25f);
            run_bf16_linear(hc.d_up_bf16, d_mix_w, d_bf16_b, CH, 256, T);
            dim3 g((H + 255) / 256, T);
            qwen4_hc_mix_inj_sm120_kernel<__nv_bfloat16><<<g, 256, 0, stream>>>(d_h_norm, d_bf16_b, nullptr, mixed_out, nullptr, T, C, H);
        } else {
            run_dense_f32out(hc.down_q, d_h_norm, d_f32_b, T);
            qwen4_silu_div_sm120_kernel<<<(T * 256 + 255) / 256, 256, 0, stream>>>(d_f32_b, d_mix_w, T * 256, 0.25f);
            run_dense_f32out(hc.up_q, d_mix_w, d_f32_b, T);
            run_bf16_linear(hc.d_block_inject, d_h_norm, d_inj_raw, C, CH, T);
            dim3 g((H + 255) / 256, T);
            qwen4_hc_mix_inj_sm120_kernel<float><<<g, 256, 0, stream>>>(d_h_norm, d_f32_b, d_inj_raw, mixed_out, inj_out, T, C, H);
        }
    }

    // ========================================================================
    // Full 40-Layer Body + Final Mixer + LM Head Argmax
    // ========================================================================

    void dbg_norm_bf16(const char* tag, const __nv_bfloat16* dev, int n) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint16_t> b(n);
        CUDA_CHECK(cudaMemcpy(b.data(), dev, n * 2, cudaMemcpyDeviceToHost));
        double n2 = 0;
        for (int i = 0; i < n; ++i) { double v = bf16_to_f32_cpu(b[i]); n2 += v * v; }
        fprintf(stderr, "DBG %s: norm=%.5f first4=[%.5f, %.5f, %.5f, %.5f]\n",
                tag, std::sqrt(n2), bf16_to_f32_cpu(b[0]), bf16_to_f32_cpu(b[1]), bf16_to_f32_cpu(b[2]), bf16_to_f32_cpu(b[3]));
    }

    template <int MAX_T>
    void run_lm_head_batched_impl(const __nv_bfloat16* d_h_src, float* d_logits_out, int T) {
        for (const auto& b : lm_head) {
            if (b.lin.fmt == FMT_FP16) {
                lamq_bf16_gemm_t_sm120_kernel<float, MAX_T><<<(b.lin.M + 3) / 4, 128, 0, stream>>>(
                    d_h_src, b.lin.d_dense, d_logits_out, b.lin.M, H, T, b.d_rows, VOCAB);
            } else {
                launch_fwht_rht_bf16_in(d_h_src, b.lin.d_s_in, d_f32_a, T, H, stream);
                int g4 = (b.lin.M + 3) / 4;
                if (b.lin.fmt == FMT_LM8) {
                    lamq_lm8_gemm_t_sm120_kernel<float, MAX_T><<<g4, 128, 0, stream>>>(
                        d_f32_a, (const uint8_t*)b.lin.d_codes, b.lin.d_scales, b.lin.d_lut, d_logits_out, b.lin.M, H, T, b.d_rows, VOCAB);
                } else if (b.lin.fmt == FMT_LM6) {
                    lamq_lm6_gemm_t_sm120_kernel<float, MAX_T><<<g4, 128, 0, stream>>>(
                        d_f32_a, (const uint8_t*)b.lin.d_codes, b.lin.d_scales, b.lin.d_lut, d_logits_out, b.lin.M, H, T, b.d_rows, VOCAB);
                } else if (b.lin.fmt == FMT_RTR2) {
                    lamq_rtr_gemm_t_sm120_kernel<2, float, MAX_T><<<(b.lin.M + 31) / 32, 256, 0, stream>>>(
                        d_f32_a, (const uint32_t*)b.lin.d_codes, b.lin.d_scales, b.lin.d_lut, d_logits_out, b.lin.M, H, T, b.d_rows, VOCAB);
                } else if (b.lin.fmt == FMT_RTR3) {
                    lamq_rtr_gemm_t_sm120_kernel<3, float, MAX_T><<<(b.lin.M + 31) / 32, 256, 0, stream>>>(
                        d_f32_a, (const uint32_t*)b.lin.d_codes, b.lin.d_scales, b.lin.d_lut, d_logits_out, b.lin.M, H, T, b.d_rows, VOCAB);
                } else if (b.lin.fmt == FMT_RTR4) {
                    lamq_rtr_gemm_t_sm120_kernel<4, float, MAX_T><<<(b.lin.M + 31) / 32, 256, 0, stream>>>(
                        d_f32_a, (const uint32_t*)b.lin.d_codes, b.lin.d_scales, b.lin.d_lut, d_logits_out, b.lin.M, H, T, b.d_rows, VOCAB);
                }
            }
        }
    }

    void run_lm_head_batched(const __nv_bfloat16* d_h_src, float* d_logits_out, int T) {
        if (T <= 8) run_lm_head_batched_impl<8>(d_h_src, d_logits_out, T);
        else run_lm_head_batched_impl<16>(d_h_src, d_logits_out, T);
    }

    static int get_lm_tile_m() {
        static int tile_m = []() {
            const char* e = std::getenv("ZAKO_LM_TILE");
            int v = e ? std::atoi(e) : 8192;
            if (v < 512) v = 512;
            if (v > 8192) v = 8192;
            return v;
        }();
        return tile_m;
    }

    // Wave 7D + 15A + 16B: L2-hot Tiled BF16 Tensor-Core LM Head + Lock-Free Multi-CTA Argmax (0 extra VRAM!)
    void run_lm_head_argmax_tc(const __nv_bfloat16* d_h_src, int* d_out_tok_dst, int T) {
        unsigned long long* d_best_kv = reinterpret_cast<unsigned long long*>(d_arg_v);
        qwen4_argmax_init_par_sm120_kernel<<<(T + 127) / 128, 128, 0, stream>>>(d_best_kv, T);
        const int TILE_M = get_lm_tile_m();
        float alpha = 1.0f, beta = 0.0f;
        float* d_tile = d_moe_dn;
        for (const auto& b : lm_head) {
            const __nv_bfloat16* x_bf16 = d_h_src;
            if (b.lin.fmt != FMT_FP16) {
                launch_fwht_rht_bf16_in_bf16(d_h_src, b.lin.d_s_in, d_bf16_a, T, H, stream);
                x_bf16 = d_bf16_a;
            }
            for (int r0 = 0; r0 < b.lin.M; r0 += TILE_M) {
                int cm = std::min(TILE_M, b.lin.M - r0);
                const __nv_bfloat16* w_ptr = d_w_dequant;
                int64_t mn = (int64_t)cm * H;
                if (b.lin.fmt == FMT_FP16) {
                    w_ptr = b.lin.d_dense + (int64_t)r0 * H;
                } else if (b.lin.fmt == FMT_LM8) {
                    dequant_lm8_to_bf16_kernel<<<((mn >> 3) + 255) / 256, 256, 0, stream>>>(
                        (const uint8_t*)b.lin.d_codes + (int64_t)r0 * H, b.lin.d_scales + r0, b.lin.d_lut, d_w_dequant, cm, H);
                } else if (b.lin.fmt == FMT_LM6) {
                    int64_t bpr = (H >> 2) * 3;
                    dequant_lm6_to_bf16_kernel<<<((mn >> 2) + 255) / 256, 256, 0, stream>>>(
                        (const uint8_t*)b.lin.d_codes + (int64_t)r0 * bpr, b.lin.d_scales + r0, b.lin.d_lut, d_w_dequant, cm, H);
                } else if (b.lin.fmt == FMT_RTR2) {
                    int64_t wpr = (H * 2) >> 5;
                    dequant_rtr_to_bf16_kernel<2><<<(cm + 31) / 32, 256, 0, stream>>>(
                        (const uint32_t*)b.lin.d_codes + (int64_t)r0 * wpr, b.lin.d_scales + r0, b.lin.d_lut, d_w_dequant, cm, H);
                } else if (b.lin.fmt == FMT_RTR3) {
                    int64_t wpr = (H * 3) >> 5;
                    dequant_rtr_to_bf16_kernel<3><<<(cm + 31) / 32, 256, 0, stream>>>(
                        (const uint32_t*)b.lin.d_codes + (int64_t)r0 * wpr, b.lin.d_scales + r0, b.lin.d_lut, d_w_dequant, cm, H);
                } else if (b.lin.fmt == FMT_RTR4) {
                    int64_t wpr = (H * 4) >> 5;
                    dequant_rtr_to_bf16_kernel<4><<<(cm + 31) / 32, 256, 0, stream>>>(
                        (const uint32_t*)b.lin.d_codes + (int64_t)r0 * wpr, b.lin.d_scales + r0, b.lin.d_lut, d_w_dequant, cm, H);
                }
                CUBLAS_CHECK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    cm, T, H, &alpha,
                    w_ptr, CUDA_R_16BF, H,
                    x_bf16, CUDA_R_16BF, H,
                    &beta, d_tile, CUDA_R_32F, cm,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                qwen4_argmax_chunk_update_par_sm120_kernel<4><<<dim3(4, T), 256, 0, stream>>>(
                    d_tile, b.d_rows + r0, cm, d_best_kv);
            }
        }
        qwen4_argmax_finalize_par_sm120_kernel<<<(T + 127) / 128, 128, 0, stream>>>(
            d_best_kv, d_out_tok_dst, nullptr, T);
    }

    // Wave 15A: L2-hot Tiled BF16 Tensor-Core LM Head + Fused Top-16 for Greedy DFlash2 Draft (zero d_logits VRAM traffic!)
    void run_lm_head_topk16_tc(const __nv_bfloat16* d_h_src, float* d_top16_v, int64_t* d_top16_i, int T) {
        df_topk16_init_sm120_kernel<<<(T * 16 + 127) / 128, 128, 0, stream>>>(d_top16_v, d_top16_i, T);
        const int TILE_M = get_lm_tile_m();
        float alpha = 1.0f, beta = 0.0f;
        float* d_tile = d_moe_dn;
        for (const auto& b : lm_head) {
            const __nv_bfloat16* x_bf16 = d_h_src;
            if (b.lin.fmt != FMT_FP16) {
                launch_fwht_rht_bf16_in_bf16(d_h_src, b.lin.d_s_in, d_bf16_a, T, H, stream);
                x_bf16 = d_bf16_a;
            }
            for (int r0 = 0; r0 < b.lin.M; r0 += TILE_M) {
                int cm = std::min(TILE_M, b.lin.M - r0);
                const __nv_bfloat16* w_ptr = d_w_dequant;
                int64_t mn = (int64_t)cm * H;
                if (b.lin.fmt == FMT_FP16) {
                    w_ptr = b.lin.d_dense + (int64_t)r0 * H;
                } else if (b.lin.fmt == FMT_LM8) {
                    dequant_lm8_to_bf16_kernel<<<((mn >> 3) + 255) / 256, 256, 0, stream>>>(
                        (const uint8_t*)b.lin.d_codes + (int64_t)r0 * H, b.lin.d_scales + r0, b.lin.d_lut, d_w_dequant, cm, H);
                } else if (b.lin.fmt == FMT_LM6) {
                    int64_t bpr = (H >> 2) * 3;
                    dequant_lm6_to_bf16_kernel<<<((mn >> 2) + 255) / 256, 256, 0, stream>>>(
                        (const uint8_t*)b.lin.d_codes + (int64_t)r0 * bpr, b.lin.d_scales + r0, b.lin.d_lut, d_w_dequant, cm, H);
                } else if (b.lin.fmt == FMT_RTR2) {
                    int64_t wpr = (H * 2) >> 5;
                    dequant_rtr_to_bf16_kernel<2><<<(cm + 31) / 32, 256, 0, stream>>>(
                        (const uint32_t*)b.lin.d_codes + (int64_t)r0 * wpr, b.lin.d_scales + r0, b.lin.d_lut, d_w_dequant, cm, H);
                } else if (b.lin.fmt == FMT_RTR3) {
                    int64_t wpr = (H * 3) >> 5;
                    dequant_rtr_to_bf16_kernel<3><<<(cm + 31) / 32, 256, 0, stream>>>(
                        (const uint32_t*)b.lin.d_codes + (int64_t)r0 * wpr, b.lin.d_scales + r0, b.lin.d_lut, d_w_dequant, cm, H);
                } else if (b.lin.fmt == FMT_RTR4) {
                    int64_t wpr = (H * 4) >> 5;
                    dequant_rtr_to_bf16_kernel<4><<<(cm + 31) / 32, 256, 0, stream>>>(
                        (const uint32_t*)b.lin.d_codes + (int64_t)r0 * wpr, b.lin.d_scales + r0, b.lin.d_lut, d_w_dequant, cm, H);
                }
                CUBLAS_CHECK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    cm, T, H, &alpha,
                    w_ptr, CUDA_R_16BF, H,
                    x_bf16, CUDA_R_16BF, H,
                    &beta, d_tile, CUDA_R_32F, cm,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                df_logits_tile_topk16_update_sm120_kernel<<<T, 256, 0, stream>>>(
                    d_tile, b.d_rows + r0, cm, d_top16_v, d_top16_i);
            }
        }
    }

    // Exact Fused L2-hot Tiled BF16 Tensor-Core LM Head + Top-32 for Sampled Verify (zero d_logits scatter!)
    void run_lm_head_topk32_tc(const __nv_bfloat16* d_h_src, float* d_top32_v, int* d_top32_i, int T) {
        qwen4_topk32_init_sm120_kernel<<<(T * 32 + 127) / 128, 128, 0, stream>>>(d_top32_v, d_top32_i, T);
        const int TILE_M = get_lm_tile_m();
        float alpha = 1.0f, beta = 0.0f;
        float* d_tile = d_moe_dn;
        for (const auto& b : lm_head) {
            const __nv_bfloat16* x_bf16 = d_h_src;
            if (b.lin.fmt != FMT_FP16) {
                launch_fwht_rht_bf16_in_bf16(d_h_src, b.lin.d_s_in, d_bf16_a, T, H, stream);
                x_bf16 = d_bf16_a;
            }
            for (int r0 = 0; r0 < b.lin.M; r0 += TILE_M) {
                int cm = std::min(TILE_M, b.lin.M - r0);
                const __nv_bfloat16* w_ptr = d_w_dequant;
                int64_t mn = (int64_t)cm * H;
                if (b.lin.fmt == FMT_FP16) {
                    w_ptr = b.lin.d_dense + (int64_t)r0 * H;
                } else if (b.lin.fmt == FMT_LM8) {
                    dequant_lm8_to_bf16_kernel<<<((mn >> 3) + 255) / 256, 256, 0, stream>>>(
                        (const uint8_t*)b.lin.d_codes + (int64_t)r0 * H, b.lin.d_scales + r0, b.lin.d_lut, d_w_dequant, cm, H);
                } else if (b.lin.fmt == FMT_LM6) {
                    int64_t bpr = (H >> 2) * 3;
                    dequant_lm6_to_bf16_kernel<<<((mn >> 2) + 255) / 256, 256, 0, stream>>>(
                        (const uint8_t*)b.lin.d_codes + (int64_t)r0 * bpr, b.lin.d_scales + r0, b.lin.d_lut, d_w_dequant, cm, H);
                } else if (b.lin.fmt == FMT_RTR2) {
                    int64_t wpr = (H * 2) >> 5;
                    dequant_rtr_to_bf16_kernel<2><<<(cm + 31) / 32, 256, 0, stream>>>(
                        (const uint32_t*)b.lin.d_codes + (int64_t)r0 * wpr, b.lin.d_scales + r0, b.lin.d_lut, d_w_dequant, cm, H);
                } else if (b.lin.fmt == FMT_RTR3) {
                    int64_t wpr = (H * 3) >> 5;
                    dequant_rtr_to_bf16_kernel<3><<<(cm + 31) / 32, 256, 0, stream>>>(
                        (const uint32_t*)b.lin.d_codes + (int64_t)r0 * wpr, b.lin.d_scales + r0, b.lin.d_lut, d_w_dequant, cm, H);
                } else if (b.lin.fmt == FMT_RTR4) {
                    int64_t wpr = (H * 4) >> 5;
                    dequant_rtr_to_bf16_kernel<4><<<(cm + 31) / 32, 256, 0, stream>>>(
                        (const uint32_t*)b.lin.d_codes + (int64_t)r0 * wpr, b.lin.d_scales + r0, b.lin.d_lut, d_w_dequant, cm, H);
                }
                CUBLAS_CHECK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    cm, T, H, &alpha,
                    w_ptr, CUDA_R_16BF, H,
                    x_bf16, CUDA_R_16BF, H,
                    &beta, d_tile, CUDA_R_32F, cm,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                qwen4_logits_tile_topk32_update_sm120_kernel<<<T, 256, 0, stream>>>(
                    d_tile, b.d_rows + r0, cm, d_top32_v, d_top32_i);
            }
        }
    }

    // Wave 14A + 15A + 16B: L2-hot Tiled BF16 Tensor-Core LM Head -> d_logits_out[T, VOCAB] (for sampled verify/draft)
    void run_lm_head_scatter_tc(const __nv_bfloat16* d_h_src, float* d_logits_out, int* d_out_tok_dst, int T) {
        unsigned long long* d_best_kv = reinterpret_cast<unsigned long long*>(d_arg_v);
        if (d_out_tok_dst) {
            qwen4_argmax_init_par_sm120_kernel<<<(T + 127) / 128, 128, 0, stream>>>(d_best_kv, T);
        }
        const int TILE_M = get_lm_tile_m();
        float alpha = 1.0f, beta = 0.0f;
        float* d_tile = d_moe_dn;
        for (const auto& b : lm_head) {
            const __nv_bfloat16* x_bf16 = d_h_src;
            if (b.lin.fmt != FMT_FP16) {
                launch_fwht_rht_bf16_in_bf16(d_h_src, b.lin.d_s_in, d_bf16_a, T, H, stream);
                x_bf16 = d_bf16_a;
            }
            for (int r0 = 0; r0 < b.lin.M; r0 += TILE_M) {
                int cm = std::min(TILE_M, b.lin.M - r0);
                const __nv_bfloat16* w_ptr = d_w_dequant;
                int64_t mn = (int64_t)cm * H;
                if (b.lin.fmt == FMT_FP16) {
                    w_ptr = b.lin.d_dense + (int64_t)r0 * H;
                } else if (b.lin.fmt == FMT_LM8) {
                    dequant_lm8_to_bf16_kernel<<<((mn >> 3) + 255) / 256, 256, 0, stream>>>(
                        (const uint8_t*)b.lin.d_codes + (int64_t)r0 * H, b.lin.d_scales + r0, b.lin.d_lut, d_w_dequant, cm, H);
                } else if (b.lin.fmt == FMT_LM6) {
                    int64_t bpr = (H >> 2) * 3;
                    dequant_lm6_to_bf16_kernel<<<((mn >> 2) + 255) / 256, 256, 0, stream>>>(
                        (const uint8_t*)b.lin.d_codes + (int64_t)r0 * bpr, b.lin.d_scales + r0, b.lin.d_lut, d_w_dequant, cm, H);
                } else if (b.lin.fmt == FMT_RTR2) {
                    int64_t wpr = (H * 2) >> 5;
                    dequant_rtr_to_bf16_kernel<2><<<(cm + 31) / 32, 256, 0, stream>>>(
                        (const uint32_t*)b.lin.d_codes + (int64_t)r0 * wpr, b.lin.d_scales + r0, b.lin.d_lut, d_w_dequant, cm, H);
                } else if (b.lin.fmt == FMT_RTR3) {
                    int64_t wpr = (H * 3) >> 5;
                    dequant_rtr_to_bf16_kernel<3><<<(cm + 31) / 32, 256, 0, stream>>>(
                        (const uint32_t*)b.lin.d_codes + (int64_t)r0 * wpr, b.lin.d_scales + r0, b.lin.d_lut, d_w_dequant, cm, H);
                } else if (b.lin.fmt == FMT_RTR4) {
                    int64_t wpr = (H * 4) >> 5;
                    dequant_rtr_to_bf16_kernel<4><<<(cm + 31) / 32, 256, 0, stream>>>(
                        (const uint32_t*)b.lin.d_codes + (int64_t)r0 * wpr, b.lin.d_scales + r0, b.lin.d_lut, d_w_dequant, cm, H);
                }
                CUBLAS_CHECK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    cm, T, H, &alpha,
                    w_ptr, CUDA_R_16BF, H,
                    x_bf16, CUDA_R_16BF, H,
                    &beta, d_tile, CUDA_R_32F, cm,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                qwen4_scatter_logits_chunk_kernel<<<dim3((cm + 255) / 256, T), 256, 0, stream>>>(
                    d_tile, b.d_rows + r0, d_logits_out, cm, VOCAB, T);
                if (d_out_tok_dst) {
                    qwen4_argmax_chunk_update_par_sm120_kernel<4><<<dim3(4, T), 256, 0, stream>>>(
                        d_tile, b.d_rows + r0, cm, d_best_kv);
                }
            }
        }
        if (d_out_tok_dst) {
            qwen4_argmax_finalize_par_sm120_kernel<<<(T + 127) / 128, 128, 0, stream>>>(
                d_best_kv, d_out_tok_dst, nullptr, T);
        }
    }
