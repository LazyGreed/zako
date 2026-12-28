#pragma once
// BlackwellLAMQEngine member module: Qwen4 40-layer forward pass (MoE/GDN/attention), profiling, and hot-expert residency.

    void run_body(int T, int start_pos, const int* pos_dev, bool compute_logits, bool is_verify = false, bool prof_ver = false, int need_logits = 0, int df_tap_skip = -1, int df_tap_n = 0, const int* batch_slots = nullptr, const int* batch_pos = nullptr) {
        const bool is_batch_decode = (batch_slots != nullptr && batch_pos != nullptr && T >= 2);
        enum ProfCat { PC_HC=0, PC_GDN, PC_FA, PC_SH, PC_RTR, PC_MSORT, PC_MGU, PC_MMID, PC_MDN, PC_MPOST, PC_LM, PC_N };
        struct ProfSpan { int cat; cudaEvent_t e0, e1; };
        std::vector<ProfSpan> prof_spans;
        cudaEvent_t pt0=nullptr, pt1=nullptr;
        auto prof_begin = [&](int cat) -> size_t {
            if (!prof_ver) return 0;
            cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
            cudaEventRecord(a, stream);
            prof_spans.push_back({cat, a, b});
            return prof_spans.size() - 1;
        };
        auto prof_end = [&](size_t idx) {
            if (!prof_ver) return;
            cudaEventRecord(prof_spans[idx].e1, stream);
        };
        auto prof_finish = [&](double p[PC_N], double& p_tot) {
            for (int i = 0; i < PC_N; ++i) p[i] = 0.0;
            cudaEventRecord(pt1, stream);
            cudaEventSynchronize(pt1);
            float tot = 0; cudaEventElapsedTime(&tot, pt0, pt1); p_tot = tot;
            for (auto& s : prof_spans) {
                float ms = 0; cudaEventElapsedTime(&ms, s.e0, s.e1);
                p[s.cat] += ms;
                cudaEventDestroy(s.e0); cudaEventDestroy(s.e1);
            }
            cudaEventDestroy(pt0); cudaEventDestroy(pt1);
        };
        if (prof_ver) { prof_spans.reserve(512); cudaEventCreate(&pt0); cudaEventCreate(&pt1); cudaEventRecord(pt0, stream); }
        size_t ps_cur = 0;
        // Replicate x_emb [T, H] -> d_h [T, 4*H] (1-launch kernel)
        {
            int64_t tot = (int64_t)T * C * H;
            qwen4_replicate_emb_kernel<<<(int)((tot + 255) / 256), 256, 0, stream>>>(d_x_emb, d_h, T, C, H);
        }

        bool attn_hc_precomputed = false;
        for (int li = 0; li < 40; ++li) {
            const LayerGPU& L = layers[li];

            // 1. PLE (only Layer 1)
            if (L.has_ple) {
                // k_raw -> d_bf16_b [T, 8192], val -> d_bf16_c [T, 2048]
                run_dense_bf16out(L.ple_key_proj, d_ple_emb, d_bf16_b, T);
                run_dense_bf16out(L.ple_value_proj, d_ple_emb, d_bf16_c, T);
                // key_n -> d_bf16_b, q_n -> d_h_norm
                qwen4_rms_norm_sm120_kernel<<<T * C, 256, 0, stream>>>(d_bf16_b, L.d_ple_norm_key, d_bf16_b, T * C, H, C, EPS);
                qwen4_rms_norm_sm120_kernel<<<T * C, 256, 0, stream>>>(d_h, L.d_ple_norm_query, d_h_norm, T * C, H, C, EPS);
                // gv -> d_bf16_a [T, 8192]
                qwen4_ple_gate_val_sm120_kernel<<<T * C, 256, 0, stream>>>(d_bf16_b, d_h_norm, d_bf16_c, d_bf16_a, T, H);
                if (is_verify) {
                    qwen4_rms_norm_sm120_kernel<<<T * C, 256, 0, stream>>>(d_bf16_a, L.d_ple_norm_conv, d_ver_ple_gv_norm, T * C, H, C, EPS);
                    qwen4_ple_conv_add_verify_sm120_kernel<<<(CH + 255) / 256, 256, 0, stream>>>(
                        d_h, d_bf16_a, d_ver_ple_gv_norm, cache.ple_conv, L.d_ple_conv_w, T, CH);
                } else {
                    // gv_norm -> d_bf16_b [T, 8192]
                    qwen4_rms_norm_sm120_kernel<<<T * C, 256, 0, stream>>>(d_bf16_a, L.d_ple_norm_conv, d_bf16_b, T * C, H, C, EPS);
                    // dilated conv1d (dilation=3, st_len=9) + SiLU + gv + d_h
                    if (is_batch_decode) {
                        for (int b = 0; b < T; ++b) {
                            qwen4_ple_conv_add_sm120_kernel<<<(CH + 255) / 256, 256, 0, stream>>>(
                                d_h + (size_t)b * CH, d_bf16_a + (size_t)b * CH, d_bf16_b + (size_t)b * CH,
                                slot_caches[batch_slots[b]].ple_conv, L.d_ple_conv_w, 1, CH, 3, 9);
                        }
                    } else {
                        qwen4_ple_conv_add_sm120_kernel<<<(CH + 255) / 256, 256, 0, stream>>>(
                            d_h, d_bf16_a, d_bf16_b, cache.ple_conv, L.d_ple_conv_w, T, CH, 3, 9);
                    }
                }
            }

            // 2. Attention Hyper-Connection (reuse precomputed RMSNorm+FWHT8192 from prev layer's MoE!)
            if (attn_hc_precomputed) {
                if (T == 1) {
                    run_hc_tail_t1(L.attn_hc, d_h_in, d_inj);
                } else if (T <= 16) {
                    ps_cur = prof_begin(PC_HC);
                    if (T <= 8) run_hc_tail_batched<8>(L.attn_hc, d_h_in, d_inj, T);
                    else        run_hc_tail_batched<16>(L.attn_hc, d_h_in, d_inj, T);
                    prof_end(ps_cur);
                } else {
                    ps_cur = prof_begin(PC_HC);
                    run_dense_tc<float>(L.attn_hc.down_q, d_h_norm, d_f32_b, T, true);
                    qwen4_silu_div_sm120_kernel<<<(T * 256 + 255) / 256, 256, 0, stream>>>(d_f32_b, d_mix_w, T * 256, 0.25f);
                    run_dense_tc<float>(L.attn_hc.up_q, d_mix_w, d_f32_b, T, false);
                    dim3 g((H + 255) / 256, T);
                    qwen4_hc_mix_inj_sm120_kernel<float><<<g, 256, 0, stream>>>(d_h_norm, d_f32_b, nullptr, d_h_in, nullptr, T, C, H);
                    prof_end(ps_cur);
                }
                attn_hc_precomputed = false;
            } else {
                ps_cur = prof_begin(PC_HC);
                run_hc(L.attn_hc, d_h, d_h_in, d_inj, T);
                prof_end(ps_cur);
            }
            if (dflash.enabled && li >= 20 && li <= 36 && ((li - 20) % 4 == 0)) {
                int tap_idx = (li - 20) / 4;
                if (df_tap_n > 0) {
                    dflash.accumulate_tap_tc(cublas, d_h_in + (size_t)df_tap_skip * H, df_tap_n, tap_idx, d_df_ctx_f32, d_w_dequant, stream);
                } else if (T <= MAX_CHUNK) {
                    int64_t tot = (int64_t)T * H;
                    qwen4_capture_df_tap_kernel<<<(int)((tot + 255) / 256), 256, 0, stream>>>(d_h_in, dflash.d_taps, T, tap_idx);
                }
            }
            if (debug_norms && li == 0 && pos_dev == nullptr) { dbg_norm_bf16("L0 attn_hc h_in", d_h_in + (size_t)(T-1)*H, H); dbg_norm_bf16("L0 attn_hc inj", d_inj + (size_t)(T-1)*C, C); }

            // 3. Attention (GDN or FullAttn)
            if (!L.is_full_attn) {
                __nv_bfloat16* d_a_p = d_bf16_d;
                __nv_bfloat16* d_b_p = d_bf16_d + (size_t)T * 32;
                if (T == 1 && can_run_t1_on_stream2(L.gdn_z)) {
                    // Dual-stream GDN: overlap z + a + b on stream2 behind qkv + conv1d on stream!
                    CUDA_CHECK(cudaEventRecord(ev1, stream));
                    CUDA_CHECK(cudaStreamWaitEvent(stream2, ev1, 0));
                    run_dense_bf16out_t1_stream(L.gdn_z, d_h_in, d_bf16_c, stream2, d_f32_a2);
                    lamq_bf16_gemv_ab_u4_kernel<<<64, 128, 0, stream2>>>(d_h_in, L.d_in_proj_a, L.d_in_proj_b, d_a_p, H);
                    CUDA_CHECK(cudaEventRecord(ev2, stream2));

                    run_dense_bf16out(L.gdn_qkv, d_h_in, d_bf16_b, 1);
                    qwen4_gdn_conv1d_t1_sm120_kernel<<<(CH + 255) / 256, 256, 0, stream>>>(
                        cache.gdn_conv[li], d_bf16_b, L.d_conv_w, d_bf16_a, CH);
                    CUDA_CHECK(cudaStreamWaitEvent(stream, ev2, 0));
                    qwen4_gdn_recurrence_reg_t1_4split_sm120_kernel<<<dim3(4, 32), 128, 0, stream>>>(
                        d_bf16_a, d_b_p, d_a_p,
                        L.d_A_exp_neg, L.d_dt_bias,
                        cache.gdn_rec[li], d_bf16_b);
                    if (can_run_t1_on_stream2(L.gdn_out)) {
                        qwen4_gdn_norm_gate_fwht4096_sm120_kernel<float><<<1, 512, 0, stream>>>(
                            d_bf16_b, d_bf16_c, L.d_gdn_norm_w, L.gdn_out.d_s_in, d_f32_a, EPS);
                        run_dense_bf16out(L.gdn_out, d_bf16_b, d_sub_out, 1, true);
                    } else {
                        qwen4_gdn_norm_gate_sm120_kernel<<<dim3(32, 1), 128, 0, stream>>>(
                            d_bf16_b, d_bf16_c, L.d_gdn_norm_w, d_bf16_b, 1, EPS);
                        run_dense_bf16out(L.gdn_out, d_bf16_b, d_sub_out, 1);
                    }
                } else if (is_verify) {
                    ps_cur = prof_begin(PC_GDN);
                    int gi = gdn_idx_of[li];
                    __nv_bfloat16* d_va = d_ver_gdn_ab[gi];
                    __nv_bfloat16* d_vb = d_ver_gdn_ab[gi] + (size_t)MAX_VERIFY_T * 32;
                    if (T >= 2 && T <= 16) {
                        // Dual-stream GDN verify: overlap z + a + b on stream2 behind qkv + conv1d on stream!
                        CUDA_CHECK(cudaEventRecord(ev1, stream));
                        CUDA_CHECK(cudaStreamWaitEvent(stream2, ev1, 0));
                        if (T <= 8) dispatch_dense_batched<__nv_bfloat16, 8>(L.gdn_z, d_h_in, d_bf16_c, T, stream2, d_f32_a2);
                        else        dispatch_dense_batched<__nv_bfloat16, 16>(L.gdn_z, d_h_in, d_bf16_c, T, stream2, d_f32_a2);
                        qwen4_gdn_in_proj_ab_bf16_sm120_kernel<<<dim3(32, T), 256, 0, stream2>>>(
                            d_h_in, L.d_in_proj_a, L.d_in_proj_b, d_va, d_vb, T, H);
                        CUDA_CHECK(cudaEventRecord(ev2, stream2));

                        run_dense_bf16out(L.gdn_qkv, d_h_in, d_ver_gdn_qkv[gi], T);
                        qwen4_gdn_conv1d_verify_sm120_kernel<<<dim3((CH + 255) / 256, (T + 3) / 4), 256, 0, stream>>>(
                            cache.gdn_conv[li], d_ver_gdn_qkv[gi], L.d_conv_w, d_ver_gdn_conv[gi], T, CH);
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev2, 0));
                    } else {
                        run_dense_bf16out(L.gdn_qkv, d_h_in, d_ver_gdn_qkv[gi], T);
                        run_dense_bf16out(L.gdn_z, d_h_in, d_bf16_c, T);
                        run_bf16_linear(L.d_in_proj_a, d_h_in, d_va, 32, H, T);
                        run_bf16_linear(L.d_in_proj_b, d_h_in, d_vb, 32, H, T);
                        qwen4_gdn_conv1d_verify_sm120_kernel<<<dim3((CH + 255) / 256, (T + 3) / 4), 256, 0, stream>>>(
                            cache.gdn_conv[li], d_ver_gdn_qkv[gi], L.d_conv_w, d_ver_gdn_conv[gi], T, CH);
                    }
                    qwen4_gdn_recurrence_reg_verify_sm120_kernel<<<dim3(4, 32), 128, 0, stream>>>(
                        d_ver_gdn_conv[gi], d_vb, d_va,
                        L.d_A_exp_neg, L.d_dt_bias,
                        cache.gdn_rec[li], d_bf16_b, T);
                    if (T > 16 && L.gdn_out.fmt != FMT_NVFP4R) {
                        qwen4_gdn_norm_gate_fwht4096_sm120_kernel<__nv_bfloat16><<<T, 512, 0, stream>>>(
                            d_bf16_b, d_bf16_c, L.d_gdn_norm_w, L.gdn_out.d_s_in, d_bf16_a, EPS);
                        run_dense_tc<__nv_bfloat16>(L.gdn_out, d_bf16_b, d_sub_out, T, true);
                    } else {
                        qwen4_gdn_norm_gate_sm120_kernel<<<dim3(32, T), 128, 0, stream>>>(
                            d_bf16_b, d_bf16_c, L.d_gdn_norm_w, d_bf16_b, T, EPS);
                        run_dense_bf16out(L.gdn_out, d_bf16_b, d_sub_out, T);
                    }
                } else {
                    ps_cur = prof_begin(PC_GDN);
                    run_dense_bf16out(L.gdn_qkv, d_h_in, d_bf16_b, T);
                    run_dense_bf16out(L.gdn_z, d_h_in, d_bf16_c, T);
                    if (T <= 16) {
                        qwen4_gdn_in_proj_ab_bf16_sm120_kernel<<<dim3(32, T), 256, 0, stream>>>(
                            d_h_in, L.d_in_proj_a, L.d_in_proj_b, d_a_p, d_b_p, T, H);
                    } else {
                        run_bf16_linear(L.d_in_proj_a, d_h_in, d_a_p, 32, H, T);
                        run_bf16_linear(L.d_in_proj_b, d_h_in, d_b_p, 32, H, T);
                    }
                    if (T == 1) {
                        qwen4_gdn_conv1d_t1_sm120_kernel<<<(CH + 255) / 256, 256, 0, stream>>>(
                            cache.gdn_conv[li], d_bf16_b, L.d_conv_w, d_bf16_a, CH);
                        qwen4_gdn_recurrence_reg_t1_4split_sm120_kernel<<<dim3(4, 32), 128, 0, stream>>>(
                            d_bf16_a, d_b_p, d_a_p,
                            L.d_A_exp_neg, L.d_dt_bias,
                            cache.gdn_rec[li], d_bf16_b);
                        if (can_run_t1_on_stream2(L.gdn_out)) {
                            qwen4_gdn_norm_gate_fwht4096_sm120_kernel<float><<<1, 512, 0, stream>>>(
                                d_bf16_b, d_bf16_c, L.d_gdn_norm_w, L.gdn_out.d_s_in, d_f32_a, EPS);
                            run_dense_bf16out(L.gdn_out, d_bf16_b, d_sub_out, 1, true);
                        } else {
                            qwen4_gdn_norm_gate_sm120_kernel<<<dim3(32, 1), 128, 0, stream>>>(
                                d_bf16_b, d_bf16_c, L.d_gdn_norm_w, d_bf16_b, 1, EPS);
                            run_dense_bf16out(L.gdn_out, d_bf16_b, d_sub_out, 1);
                        }
                    }
                    else {
                        if (is_batch_decode) {
                            if (T <= 16) {
                                GdnBatchPtrs conv_ptrs{}, rec_ptrs{};
                                for (int b = 0; b < T; ++b) {
                                    EngineCache& sc = slot_caches[batch_slots[b]];
                                    conv_ptrs.p[b] = sc.gdn_conv[li];
                                    rec_ptrs.p[b]  = sc.gdn_rec[li];
                                }
                                qwen4_gdn_conv1d_t1_batch_sm120_kernel<<<dim3((CH + 255) / 256, T), 256, 0, stream>>>(
                                    conv_ptrs, d_bf16_b, L.d_conv_w, d_bf16_a, CH);
                                qwen4_gdn_recurrence_reg_t1_4split_batch_sm120_kernel<<<dim3(4, 32, T), 128, 0, stream>>>(
                                    d_bf16_a, d_b_p, d_a_p, L.d_A_exp_neg, L.d_dt_bias, rec_ptrs, d_bf16_b);
                            } else {
                                for (int b = 0; b < T; ++b) {
                                    EngineCache& sc = slot_caches[batch_slots[b]];
                                    qwen4_gdn_conv1d_t1_sm120_kernel<<<(CH + 255) / 256, 256, 0, stream>>>(
                                        sc.gdn_conv[li], d_bf16_b + (size_t)b * CH, L.d_conv_w, d_bf16_a + (size_t)b * CH, CH);
                                    qwen4_gdn_recurrence_reg_t1_4split_sm120_kernel<<<dim3(4, 32), 128, 0, stream>>>(
                                        d_bf16_a + (size_t)b * CH, d_b_p + (size_t)b * 32, d_a_p + (size_t)b * 32,
                                        L.d_A_exp_neg, L.d_dt_bias,
                                        sc.gdn_rec[li], d_bf16_b + (size_t)b * 4096);
                                }
                            }
                        } else {
                            qwen4_gdn_conv1d_prefill_2d_sm120_kernel<<<dim3((CH + 255) / 256, (T + 15) / 16), 256, 0, stream>>>(
                                cache.gdn_conv[li], d_bf16_b, L.d_conv_w, d_bf16_a, T, CH);
                            qwen4_gdn_recurrence_reg_prefill_sm120_kernel<<<dim3(4, 32), 128, 0, stream>>>(
                                d_bf16_a, d_b_p, d_a_p, L.d_A_exp_neg, L.d_dt_bias,
                                cache.gdn_rec[li], d_bf16_b, T);
                        }
                        if (L.gdn_out.fmt != FMT_NVFP4R) {
                            if (T <= 8) {
                                qwen4_gdn_norm_gate_fwht4096_sm120_kernel<float><<<T, 512, 0, stream>>>(
                                    d_bf16_b, d_bf16_c, L.d_gdn_norm_w, L.gdn_out.d_s_in, d_f32_a, EPS);
                                dispatch_dense_batched<__nv_bfloat16, 8>(L.gdn_out, d_bf16_b, d_sub_out, T, stream, d_f32_a, true);
                            } else {
                                qwen4_gdn_norm_gate_fwht4096_sm120_kernel<__nv_bfloat16><<<T, 512, 0, stream>>>(
                                    d_bf16_b, d_bf16_c, L.d_gdn_norm_w, L.gdn_out.d_s_in, d_bf16_a, EPS);
                                run_dense_tc<__nv_bfloat16>(L.gdn_out, d_bf16_b, d_sub_out, T, true);
                            }
                        } else {
                            qwen4_gdn_norm_gate_sm120_kernel<<<dim3(32, T), 128, 0, stream>>>(
                                d_bf16_b, d_bf16_c, L.d_gdn_norm_w, d_bf16_b, T, EPS);
                            run_dense_bf16out(L.gdn_out, d_bf16_b, d_sub_out, T);
                        }
                    }
                }
                prof_end(ps_cur);
            } else {
                int fi = L.full_idx;
                __nv_bfloat16* d_k_raw = d_bf16_c;
                __nv_bfloat16* d_v_raw = d_bf16_c + (size_t)T * 512;
                __nv_bfloat16* d_q = d_bf16_a;
                __nv_bfloat16* d_gate = d_bf16_a + (size_t)T * 4096;

                int8_t* k_q8_dev = cache.k_q8[fi]; __half* k_sc_dev = cache.k_sc[fi];
                int8_t* v_q8_dev = cache.v_q8[fi]; __half* v_sc_dev = cache.v_sc[fi];
                int8_t* k_q8_u = cache.k_q8_uva_dev[fi]; __half* k_sc_u = cache.k_sc_uva_dev[fi];
                int8_t* v_q8_u = cache.v_q8_uva_dev[fi]; __half* v_sc_u = cache.v_sc_uva_dev[fi];

                if (is_batch_decode) {
                    ps_cur = prof_begin(PC_FA);
                    // Batched projections across all B slots (amortizes dense weight reads Bx!)
                    run_dense_bf16out(L.q_proj, d_h_in, d_bf16_b, T);
                    run_dense_bf16out(L.k_proj, d_h_in, d_k_raw, T);
                    run_dense_bf16out(L.v_proj, d_h_in, d_v_raw, T);
                    run_bf16_linear(L.d_idx_qk_w, d_h_in, d_bf16_d2, 640, H, T);

                    bool can_batch_fa = (T <= 16);
                    bool batch_fp4_kv = false;
                    bool batch_k_bf16 = false;
                    int uniform_max_groups = 0;
                    int max_active_groups = 0;
                    int max_sp_b = 0;
                    if (can_batch_fa) {
                        const EngineCache& sc0 = slot_caches[batch_slots[0]];
                        batch_fp4_kv = (sc0.kv_mode == 3);
                        batch_k_bf16 = sc0.is_k_bf16(fi);
                        uniform_max_groups = sc0.max_groups;
                        for (int b = 0; b < T; ++b) {
                            const EngineCache& sc = slot_caches[batch_slots[b]];
                            if ((sc.kv_mode == 3) != batch_fp4_kv || sc.is_k_bf16(fi) != batch_k_bf16 || sc.max_groups != uniform_max_groups) {
                                can_batch_fa = false;
                                break;
                            }
                            int sp_b = batch_pos[b];
                            int ag = std::min(sc.max_groups, (sp_b + 1 + 3) / 4);
                            if (ag > max_active_groups) max_active_groups = ag;
                            if (sp_b > max_sp_b) max_sp_b = sp_b;
                        }
                    }

                    if (can_batch_fa) {
                        FaBatchPtrs16 fa_kv{};
                        FaIdxBatchPtrs16 fa_idx{};
                        for (int b = 0; b < T; ++b) {
                            EngineCache& sc = slot_caches[batch_slots[b]];
                            int sp_b = batch_pos[b];
                            h_pos_pin[b] = sp_b;
                            fa_kv.slot[b] = {
                                sc.k_q8[fi], sc.k_sc[fi], sc.v_q8[fi], sc.v_sc[fi],
                                sc.k_q8_uva_dev[fi], sc.k_sc_uva_dev[fi], sc.v_q8_uva_dev[fi], sc.v_sc_uva_dev[fi],
                                sc.d_vram_page_tbl, sp_b, sc.kv_vram_cap, sc.kv_uva_cap,
                                sc.kv_page_shift, sc.kv_max_log_pages
                            };
                            fa_idx.slot[b] = {sc.qsa_k_raw[fi], sc.qsa_k_cmp[fi], sp_b, sc.max_groups};
                        }
                        CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, (size_t)T * sizeof(int), cudaMemcpyHostToDevice, stream));

                        // Pass 1 (batched): Q norm+RoPE + KV write in 2 launches instead of 2*T
                        qwen4_q_norm_rope_sm120_kernel<<<T * 16, 256, 0, stream>>>(
                            d_bf16_b, L.d_q_norm, d_cos_tbl, d_sin_tbl, d_pos_t1, 0,
                            d_q, d_gate, T, EPS);
                        if (batch_fp4_kv && batch_k_bf16) {
                            qwen4_kv_write_q8_batch_sm120_kernel<true, true><<<dim3(2, T), 256, 0, stream>>>(
                                d_k_raw, d_v_raw, L.d_k_norm, fa_kv, T, EPS);
                        } else if (batch_fp4_kv) {
                            qwen4_kv_write_q8_batch_sm120_kernel<true, false><<<dim3(2, T), 256, 0, stream>>>(
                                d_k_raw, d_v_raw, L.d_k_norm, fa_kv, T, EPS);
                        } else if (batch_k_bf16) {
                            qwen4_kv_write_q8_batch_sm120_kernel<false, true><<<dim3(2, T), 256, 0, stream>>>(
                                d_k_raw, d_v_raw, L.d_k_norm, fa_kv, T, EPS);
                        } else {
                            qwen4_kv_write_q8_batch_sm120_kernel<false, false><<<dim3(2, T), 256, 0, stream>>>(
                                d_k_raw, d_v_raw, L.d_k_norm, fa_kv, T, EPS);
                        }

                        // Pass 2 (batched): QSA indexer + compress + score + top-512 + split-K attend + reduce
                        qwen4_indexer_prep_sm120_kernel<<<T * 4, 128, 0, stream>>>(
                            d_bf16_d2, L.d_idx_q_norm, L.d_idx_k_norm, d_cos_tbl, d_sin_tbl, d_pos_t1, 0,
                            d_bf16_c, nullptr, nullptr, T, 128, EPS);
                        qwen4_indexer_compress_batch_sm120_kernel<<<T, 128, 0, stream>>>(
                            d_bf16_d2, L.d_idx_k_norm, fa_idx, T, 128, EPS);
                        if (max_active_groups > 512) {
                            int gx = std::min((max_active_groups + 3) / 4, 256);
                            dim3 sg(std::max(1, gx), T);
                            qwen4_qsa_score_groups_batch_sm120_kernel<<<sg, 128, 0, stream>>>(
                                d_bf16_c, fa_idx, d_qsa_scores, T, uniform_max_groups);
                        }
                        {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
                            if (max_active_groups > 512) {
                                cudaLaunchConfig_t lcfg{};
                                lcfg.gridDim = dim3(T);
                                lcfg.blockDim = dim3(256);
                                lcfg.stream = stream;
                                cudaLaunchAttribute lattr{};
                                lattr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                                lattr.val.programmaticStreamSerializationAllowed = 1;
                                lcfg.attrs = &lattr;
                                lcfg.numAttrs = 1;
                                cudaLaunchKernelEx(&lcfg, qwen4_qsa_topk512_sm120_kernel,
                                    d_qsa_scores, (const int*)d_pos_t1, 0, d_qsa_top_g, d_qsa_top_c, T, uniform_max_groups);
                            } else
#endif
                            {
                                qwen4_qsa_topk512_sm120_kernel<<<T, 256, 0, stream>>>(
                                    d_qsa_scores, d_pos_t1, 0, d_qsa_top_g, d_qsa_top_c, T, uniform_max_groups);
                            }
                        }
                        const int n_sp = qsa_choose_splits(max_sp_b, T);
                        if (batch_fp4_kv && batch_k_bf16) {
                            qwen4_qsa_attend_gqa8_splitk_batch_kernel<true, true><<<dim3(2, n_sp, T), 128, 0, stream>>>(
                                d_q, fa_kv, d_qsa_top_g, d_qsa_top_c, d_qsa_pm, d_qsa_pl, d_qsa_po, T, n_sp);
                        } else if (batch_fp4_kv) {
                            qwen4_qsa_attend_gqa8_splitk_batch_kernel<true, false><<<dim3(2, n_sp, T), 128, 0, stream>>>(
                                d_q, fa_kv, d_qsa_top_g, d_qsa_top_c, d_qsa_pm, d_qsa_pl, d_qsa_po, T, n_sp);
                        } else if (batch_k_bf16) {
                            qwen4_qsa_attend_gqa8_splitk_batch_kernel<false, true><<<dim3(2, n_sp, T), 128, 0, stream>>>(
                                d_q, fa_kv, d_qsa_top_g, d_qsa_top_c, d_qsa_pm, d_qsa_pl, d_qsa_po, T, n_sp);
                        } else {
                            qwen4_qsa_attend_gqa8_splitk_batch_kernel<false, false><<<dim3(2, n_sp, T), 128, 0, stream>>>(
                                d_q, fa_kv, d_qsa_top_g, d_qsa_top_c, d_qsa_pm, d_qsa_pl, d_qsa_po, T, n_sp);
                        }
                        qwen4_qsa_splitk_reduce_kernel<<<dim3(16, T), 256, 0, stream>>>(
                            d_qsa_pm, d_qsa_pl, d_qsa_po, d_gate, d_bf16_d, T, n_sp);
                    } else {
                    // Pass 1: Q norm+RoPE and KV write for all B slots (consumes d_k_raw/d_v_raw before d_bf16_c is reused)
                    for (int b = 0; b < T; ++b) {
                        EngineCache& sc = slot_caches[batch_slots[b]];
                        int sp_b = batch_pos[b];
                        qwen4_q_norm_rope_sm120_kernel<<<16, 256, 0, stream>>>(
                            d_bf16_b + (size_t)b * 8192, L.d_q_norm, d_cos_tbl, d_sin_tbl, nullptr, sp_b,
                            d_q + (size_t)b * 4096, d_gate + (size_t)b * 4096, 1, EPS);
                        if (sc.kv_mode == 3 && sc.is_k_bf16(fi)) {
                            qwen4_kv_write_q8_sm120_kernel<true, true><<<2, 256, 0, stream>>>(
                                d_k_raw + (size_t)b * 512, d_v_raw + (size_t)b * 512, L.d_k_norm, d_cos_tbl, d_sin_tbl, nullptr, sp_b,
                                sc.k_q8[fi], sc.k_sc[fi], sc.v_q8[fi], sc.v_sc[fi],
                                sc.k_q8_uva_dev[fi], sc.k_sc_uva_dev[fi], sc.v_q8_uva_dev[fi], sc.v_sc_uva_dev[fi],
                                1, sc.kv_vram_cap, sc.kv_uva_cap, EPS, sc.d_vram_page_tbl, sc.kv_page_shift, sc.kv_max_log_pages);
                        } else if (sc.kv_mode == 3) {
                            qwen4_kv_write_q8_sm120_kernel<true, false><<<2, 256, 0, stream>>>(
                                d_k_raw + (size_t)b * 512, d_v_raw + (size_t)b * 512, L.d_k_norm, d_cos_tbl, d_sin_tbl, nullptr, sp_b,
                                sc.k_q8[fi], sc.k_sc[fi], sc.v_q8[fi], sc.v_sc[fi],
                                sc.k_q8_uva_dev[fi], sc.k_sc_uva_dev[fi], sc.v_q8_uva_dev[fi], sc.v_sc_uva_dev[fi],
                                1, sc.kv_vram_cap, sc.kv_uva_cap, EPS, sc.d_vram_page_tbl, sc.kv_page_shift, sc.kv_max_log_pages);
                        } else if (sc.is_k_bf16(fi)) {
                            qwen4_kv_write_q8_sm120_kernel<false, true><<<2, 256, 0, stream>>>(
                                d_k_raw + (size_t)b * 512, d_v_raw + (size_t)b * 512, L.d_k_norm, d_cos_tbl, d_sin_tbl, nullptr, sp_b,
                                sc.k_q8[fi], sc.k_sc[fi], sc.v_q8[fi], sc.v_sc[fi],
                                sc.k_q8_uva_dev[fi], sc.k_sc_uva_dev[fi], sc.v_q8_uva_dev[fi], sc.v_sc_uva_dev[fi],
                                1, sc.kv_vram_cap, sc.kv_uva_cap, EPS, sc.d_vram_page_tbl, sc.kv_page_shift, sc.kv_max_log_pages);
                        } else {
                            qwen4_kv_write_q8_sm120_kernel<false, false><<<2, 256, 0, stream>>>(
                                d_k_raw + (size_t)b * 512, d_v_raw + (size_t)b * 512, L.d_k_norm, d_cos_tbl, d_sin_tbl, nullptr, sp_b,
                                sc.k_q8[fi], sc.k_sc[fi], sc.v_q8[fi], sc.v_sc[fi],
                                sc.k_q8_uva_dev[fi], sc.k_sc_uva_dev[fi], sc.v_q8_uva_dev[fi], sc.v_sc_uva_dev[fi],
                                1, sc.kv_vram_cap, sc.kv_uva_cap, EPS, sc.d_vram_page_tbl, sc.kv_page_shift, sc.kv_max_log_pages);
                        }
                    }

                    // Pass 2: Per-slot QSA indexer + top-512 + split-K attend
                    for (int b = 0; b < T; ++b) {
                        EngineCache& sc = slot_caches[batch_slots[b]];
                        int sp_b = batch_pos[b];
                        qwen4_indexer_prep_sm120_kernel<<<4, 128, 0, stream>>>(
                            d_bf16_d2 + (size_t)b * 640, L.d_idx_q_norm, L.d_idx_k_norm, d_cos_tbl, d_sin_tbl, nullptr, sp_b,
                            d_bf16_c, sc.qsa_k_raw[fi], sc.qsa_k_cmp[fi], 1, 128, EPS);
                        qwen4_indexer_compress_sm120_kernel<<<1, 128, 0, stream>>>(
                            d_bf16_d2 + (size_t)b * 640, L.d_idx_k_norm, d_cos_tbl, d_sin_tbl, nullptr, sp_b,
                            sc.qsa_k_raw[fi], sc.qsa_k_cmp[fi], 1, 128, EPS);
                        int active_groups = std::min(sc.max_groups, (sp_b + 1 + 3) / 4);
                        if (active_groups > 512) {
                            int gx = std::min((active_groups + 3) / 4, 256);
                            dim3 sg(std::max(1, gx), 1);
                            qwen4_qsa_score_groups_sm120_kernel<<<sg, 128, 0, stream>>>(
                                d_bf16_c, sc.qsa_k_cmp[fi], nullptr, sp_b, d_qsa_scores, 1, sc.max_groups);
                        }
                        {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
                            if (active_groups > 512) {
                                cudaLaunchConfig_t lcfg{};
                                lcfg.gridDim = dim3(1);
                                lcfg.blockDim = dim3(256);
                                lcfg.stream = stream;
                                cudaLaunchAttribute lattr{};
                                lattr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                                lattr.val.programmaticStreamSerializationAllowed = 1;
                                lcfg.attrs = &lattr;
                                lcfg.numAttrs = 1;
                                cudaLaunchKernelEx(&lcfg, qwen4_qsa_topk512_sm120_kernel,
                                    d_qsa_scores, (const int*)nullptr, sp_b, d_qsa_top_g, d_qsa_top_c, 1, sc.max_groups);
                            } else
#endif
                            {
                                qwen4_qsa_topk512_sm120_kernel<<<1, 256, 0, stream>>>(
                                    d_qsa_scores, nullptr, sp_b, d_qsa_top_g, d_qsa_top_c, 1, sc.max_groups);
                            }
                        }
                        const int n_sp = qsa_choose_splits(sp_b, 1);
                        if (sc.kv_mode == 3 && sc.is_k_bf16(fi)) {
                            qwen4_qsa_attend_gqa8_splitk_kernel<true, true><<<dim3(2, n_sp, 1), 128, 0, stream>>>(
                                d_q + (size_t)b * 4096, sc.k_q8[fi], sc.k_sc[fi], sc.v_q8[fi], sc.v_sc[fi],
                                sc.k_q8_uva_dev[fi], sc.k_sc_uva_dev[fi], sc.v_q8_uva_dev[fi], sc.v_sc_uva_dev[fi],
                                d_qsa_top_g, d_qsa_top_c, nullptr, sp_b,
                                d_qsa_pm, d_qsa_pl, d_qsa_po, 1, sc.kv_vram_cap, sc.kv_uva_cap, n_sp, sc.d_vram_page_tbl, sc.kv_page_shift, sc.kv_max_log_pages);
                        } else if (sc.kv_mode == 3) {
                            qwen4_qsa_attend_gqa8_splitk_kernel<true, false><<<dim3(2, n_sp, 1), 128, 0, stream>>>(
                                d_q + (size_t)b * 4096, sc.k_q8[fi], sc.k_sc[fi], sc.v_q8[fi], sc.v_sc[fi],
                                sc.k_q8_uva_dev[fi], sc.k_sc_uva_dev[fi], sc.v_q8_uva_dev[fi], sc.v_sc_uva_dev[fi],
                                d_qsa_top_g, d_qsa_top_c, nullptr, sp_b,
                                d_qsa_pm, d_qsa_pl, d_qsa_po, 1, sc.kv_vram_cap, sc.kv_uva_cap, n_sp, sc.d_vram_page_tbl, sc.kv_page_shift, sc.kv_max_log_pages);
                        } else if (sc.is_k_bf16(fi)) {
                            qwen4_qsa_attend_gqa8_splitk_kernel<false, true><<<dim3(2, n_sp, 1), 128, 0, stream>>>(
                                d_q + (size_t)b * 4096, sc.k_q8[fi], sc.k_sc[fi], sc.v_q8[fi], sc.v_sc[fi],
                                sc.k_q8_uva_dev[fi], sc.k_sc_uva_dev[fi], sc.v_q8_uva_dev[fi], sc.v_sc_uva_dev[fi],
                                d_qsa_top_g, d_qsa_top_c, nullptr, sp_b,
                                d_qsa_pm, d_qsa_pl, d_qsa_po, 1, sc.kv_vram_cap, sc.kv_uva_cap, n_sp, sc.d_vram_page_tbl, sc.kv_page_shift, sc.kv_max_log_pages);
                        } else {
                            qwen4_qsa_attend_gqa8_splitk_kernel<false, false><<<dim3(2, n_sp, 1), 128, 0, stream>>>(
                                d_q + (size_t)b * 4096, sc.k_q8[fi], sc.k_sc[fi], sc.v_q8[fi], sc.v_sc[fi],
                                sc.k_q8_uva_dev[fi], sc.k_sc_uva_dev[fi], sc.v_q8_uva_dev[fi], sc.v_sc_uva_dev[fi],
                                d_qsa_top_g, d_qsa_top_c, nullptr, sp_b,
                                d_qsa_pm, d_qsa_pl, d_qsa_po, 1, sc.kv_vram_cap, sc.kv_uva_cap, n_sp, sc.d_vram_page_tbl, sc.kv_page_shift, sc.kv_max_log_pages);
                        }
                        qwen4_qsa_splitk_reduce_kernel<<<dim3(16, 1), 256, 0, stream>>>(
                            d_qsa_pm, d_qsa_pl, d_qsa_po, d_gate + (size_t)b * 4096, d_bf16_d + (size_t)b * 4096, 1, n_sp);
                    }
                    }
                } else if (T == 1 && can_run_t1_on_stream2(L.k_proj) && can_run_t1_on_stream2(L.v_proj)) {
                    // Dual-stream FA: overlap k_proj + v_proj + idx_qk on stream2 behind q_proj + q_norm_rope on stream!
                    CUDA_CHECK(cudaEventRecord(ev1, stream));
                    CUDA_CHECK(cudaStreamWaitEvent(stream2, ev1, 0));
                    run_dense_bf16out_t1_stream(L.k_proj, d_h_in, d_k_raw, stream2, d_f32_a2);
                    run_dense_bf16out_t1_stream(L.v_proj, d_h_in, d_v_raw, stream2, d_f32_a2);
                    lamq_bf16_gemv_wide_u4_kernel<__nv_bfloat16><<<640, 128, 0, stream2>>>(d_h_in, L.d_idx_qk_w, d_bf16_d2, 640, H);
                    CUDA_CHECK(cudaEventRecord(ev2, stream2));

                    run_dense_bf16out(L.q_proj, d_h_in, d_bf16_b, 1);
                    qwen4_q_norm_rope_sm120_kernel<<<16, 256, 0, stream>>>(
                        d_bf16_b, L.d_q_norm, d_cos_tbl, d_sin_tbl, pos_dev, start_pos, d_q, d_gate, 1, EPS);

                    CUDA_CHECK(cudaStreamWaitEvent(stream, ev2, 0));
                    if (cache.kv_mode == 3 && cache.is_k_bf16(fi)) {
                        qwen4_kv_write_q8_sm120_kernel<true, true><<<2, 256, 0, stream>>>(
                            d_k_raw, d_v_raw, L.d_k_norm, d_cos_tbl, d_sin_tbl, pos_dev, start_pos,
                            k_q8_dev, k_sc_dev, v_q8_dev, v_sc_dev,
                            k_q8_u, k_sc_u, v_q8_u, v_sc_u, 1, cache.kv_vram_cap, cache.kv_uva_cap, EPS, cache.d_vram_page_tbl, cache.kv_page_shift, cache.kv_max_log_pages);
                    } else if (cache.kv_mode == 3) {
                        qwen4_kv_write_q8_sm120_kernel<true, false><<<2, 256, 0, stream>>>(
                            d_k_raw, d_v_raw, L.d_k_norm, d_cos_tbl, d_sin_tbl, pos_dev, start_pos,
                            k_q8_dev, k_sc_dev, v_q8_dev, v_sc_dev,
                            k_q8_u, k_sc_u, v_q8_u, v_sc_u, 1, cache.kv_vram_cap, cache.kv_uva_cap, EPS, cache.d_vram_page_tbl, cache.kv_page_shift, cache.kv_max_log_pages);
                    } else if (cache.is_k_bf16(fi)) {
                        qwen4_kv_write_q8_sm120_kernel<false, true><<<2, 256, 0, stream>>>(
                            d_k_raw, d_v_raw, L.d_k_norm, d_cos_tbl, d_sin_tbl, pos_dev, start_pos,
                            k_q8_dev, k_sc_dev, v_q8_dev, v_sc_dev,
                            k_q8_u, k_sc_u, v_q8_u, v_sc_u, 1, cache.kv_vram_cap, cache.kv_uva_cap, EPS, cache.d_vram_page_tbl, cache.kv_page_shift, cache.kv_max_log_pages);
                    } else {
                        qwen4_kv_write_q8_sm120_kernel<false, false><<<2, 256, 0, stream>>>(
                            d_k_raw, d_v_raw, L.d_k_norm, d_cos_tbl, d_sin_tbl, pos_dev, start_pos,
                            k_q8_dev, k_sc_dev, v_q8_dev, v_sc_dev,
                            k_q8_u, k_sc_u, v_q8_u, v_sc_u, 1, cache.kv_vram_cap, cache.kv_uva_cap, EPS, cache.d_vram_page_tbl, cache.kv_page_shift, cache.kv_max_log_pages);
                    }
                    qwen4_indexer_prep_sm120_kernel<<<4, 128, 0, stream>>>(
                        d_bf16_d2, L.d_idx_q_norm, L.d_idx_k_norm, d_cos_tbl, d_sin_tbl, pos_dev, start_pos,
                        d_bf16_c, cache.qsa_k_raw[fi], cache.qsa_k_cmp[fi], 1, 128, EPS);
                    qwen4_indexer_compress_sm120_kernel<<<1, 128, 0, stream>>>(
                        d_bf16_d2, L.d_idx_k_norm, d_cos_tbl, d_sin_tbl, pos_dev, start_pos,
                        cache.qsa_k_raw[fi], cache.qsa_k_cmp[fi], 1, 128, EPS);
                } else if (is_verify && T >= 2 && T <= 16) {
                    ps_cur = prof_begin(PC_FA);
                    // Dual-stream FA verify: overlap k_proj + v_proj + idx_qk on stream2 behind q_proj + q_norm_rope on stream!
                    CUDA_CHECK(cudaEventRecord(ev1, stream));
                    CUDA_CHECK(cudaStreamWaitEvent(stream2, ev1, 0));
                    if (T <= 8) {
                        dispatch_dense_batched<__nv_bfloat16, 8>(L.k_proj, d_h_in, d_k_raw, T, stream2, d_f32_a2);
                        dispatch_dense_batched<__nv_bfloat16, 8>(L.v_proj, d_h_in, d_v_raw, T, stream2, d_f32_a2);
                        lamq_bf16_gemm_t_sm120_kernel<__nv_bfloat16, 8><<<(640 + 3) / 4, 128, 0, stream2>>>(d_h_in, L.d_idx_qk_w, d_bf16_d2, 640, H, T, nullptr, 640);
                    } else {
                        dispatch_dense_batched<__nv_bfloat16, 16>(L.k_proj, d_h_in, d_k_raw, T, stream2, d_f32_a2);
                        dispatch_dense_batched<__nv_bfloat16, 16>(L.v_proj, d_h_in, d_v_raw, T, stream2, d_f32_a2);
                        lamq_bf16_gemm_t_sm120_kernel<__nv_bfloat16, 16><<<(640 + 3) / 4, 128, 0, stream2>>>(d_h_in, L.d_idx_qk_w, d_bf16_d2, 640, H, T, nullptr, 640);
                    }
                    CUDA_CHECK(cudaEventRecord(ev2, stream2));

                    run_dense_bf16out(L.q_proj, d_h_in, d_bf16_b, T);
                    qwen4_q_norm_rope_sm120_kernel<<<T * 16, 256, 0, stream>>>(
                        d_bf16_b, L.d_q_norm, d_cos_tbl, d_sin_tbl, pos_dev, start_pos, d_q, d_gate, T, EPS);

                    CUDA_CHECK(cudaStreamWaitEvent(stream, ev2, 0));
                    if (cache.kv_mode == 3 && cache.is_k_bf16(fi)) {
                        qwen4_kv_write_q8_sm120_kernel<true, true><<<T * 2, 256, 0, stream>>>(
                            d_k_raw, d_v_raw, L.d_k_norm, d_cos_tbl, d_sin_tbl, pos_dev, start_pos,
                            k_q8_dev, k_sc_dev, v_q8_dev, v_sc_dev,
                            k_q8_u, k_sc_u, v_q8_u, v_sc_u, T, cache.kv_vram_cap, cache.kv_uva_cap, EPS, cache.d_vram_page_tbl, cache.kv_page_shift, cache.kv_max_log_pages);
                    } else if (cache.kv_mode == 3) {
                        qwen4_kv_write_q8_sm120_kernel<true, false><<<T * 2, 256, 0, stream>>>(
                            d_k_raw, d_v_raw, L.d_k_norm, d_cos_tbl, d_sin_tbl, pos_dev, start_pos,
                            k_q8_dev, k_sc_dev, v_q8_dev, v_sc_dev,
                            k_q8_u, k_sc_u, v_q8_u, v_sc_u, T, cache.kv_vram_cap, cache.kv_uva_cap, EPS, cache.d_vram_page_tbl, cache.kv_page_shift, cache.kv_max_log_pages);
                    } else if (cache.is_k_bf16(fi)) {
                        qwen4_kv_write_q8_sm120_kernel<false, true><<<T * 2, 256, 0, stream>>>(
                            d_k_raw, d_v_raw, L.d_k_norm, d_cos_tbl, d_sin_tbl, pos_dev, start_pos,
                            k_q8_dev, k_sc_dev, v_q8_dev, v_sc_dev,
                            k_q8_u, k_sc_u, v_q8_u, v_sc_u, T, cache.kv_vram_cap, cache.kv_uva_cap, EPS, cache.d_vram_page_tbl, cache.kv_page_shift, cache.kv_max_log_pages);
                    } else {
                        qwen4_kv_write_q8_sm120_kernel<false, false><<<T * 2, 256, 0, stream>>>(
                            d_k_raw, d_v_raw, L.d_k_norm, d_cos_tbl, d_sin_tbl, pos_dev, start_pos,
                            k_q8_dev, k_sc_dev, v_q8_dev, v_sc_dev,
                            k_q8_u, k_sc_u, v_q8_u, v_sc_u, T, cache.kv_vram_cap, cache.kv_uva_cap, EPS, cache.d_vram_page_tbl, cache.kv_page_shift, cache.kv_max_log_pages);
                    }
                    qwen4_indexer_prep_sm120_kernel<<<T * 4, 128, 0, stream>>>(
                        d_bf16_d2, L.d_idx_q_norm, L.d_idx_k_norm, d_cos_tbl, d_sin_tbl, pos_dev, start_pos,
                        d_bf16_c, cache.qsa_k_raw[fi], cache.qsa_k_cmp[fi], T, 128, EPS);
                    qwen4_indexer_compress_sm120_kernel<<<1, 128, 0, stream>>>(
                        d_bf16_d2, L.d_idx_k_norm, d_cos_tbl, d_sin_tbl, pos_dev, start_pos,
                        cache.qsa_k_raw[fi], cache.qsa_k_cmp[fi], T, 128, EPS);
                } else {
                    ps_cur = prof_begin(PC_FA);
                    run_dense_bf16out(L.q_proj, d_h_in, d_bf16_b, T);
                    run_dense_bf16out(L.k_proj, d_h_in, d_k_raw, T);
                    run_dense_bf16out(L.v_proj, d_h_in, d_v_raw, T);
                    qwen4_q_norm_rope_sm120_kernel<<<T * 16, 256, 0, stream>>>(
                        d_bf16_b, L.d_q_norm, d_cos_tbl, d_sin_tbl, pos_dev, start_pos, d_q, d_gate, T, EPS);
                    if (cache.kv_mode == 3 && cache.is_k_bf16(fi)) {
                        qwen4_kv_write_q8_sm120_kernel<true, true><<<T * 2, 256, 0, stream>>>(
                            d_k_raw, d_v_raw, L.d_k_norm, d_cos_tbl, d_sin_tbl, pos_dev, start_pos,
                            k_q8_dev, k_sc_dev, v_q8_dev, v_sc_dev,
                            k_q8_u, k_sc_u, v_q8_u, v_sc_u, T, cache.kv_vram_cap, cache.kv_uva_cap, EPS, cache.d_vram_page_tbl, cache.kv_page_shift, cache.kv_max_log_pages);
                    } else if (cache.kv_mode == 3) {
                        qwen4_kv_write_q8_sm120_kernel<true, false><<<T * 2, 256, 0, stream>>>(
                            d_k_raw, d_v_raw, L.d_k_norm, d_cos_tbl, d_sin_tbl, pos_dev, start_pos,
                            k_q8_dev, k_sc_dev, v_q8_dev, v_sc_dev,
                            k_q8_u, k_sc_u, v_q8_u, v_sc_u, T, cache.kv_vram_cap, cache.kv_uva_cap, EPS, cache.d_vram_page_tbl, cache.kv_page_shift, cache.kv_max_log_pages);
                    } else if (cache.is_k_bf16(fi)) {
                        qwen4_kv_write_q8_sm120_kernel<false, true><<<T * 2, 256, 0, stream>>>(
                            d_k_raw, d_v_raw, L.d_k_norm, d_cos_tbl, d_sin_tbl, pos_dev, start_pos,
                            k_q8_dev, k_sc_dev, v_q8_dev, v_sc_dev,
                            k_q8_u, k_sc_u, v_q8_u, v_sc_u, T, cache.kv_vram_cap, cache.kv_uva_cap, EPS, cache.d_vram_page_tbl, cache.kv_page_shift, cache.kv_max_log_pages);
                    } else {
                        qwen4_kv_write_q8_sm120_kernel<false, false><<<T * 2, 256, 0, stream>>>(
                            d_k_raw, d_v_raw, L.d_k_norm, d_cos_tbl, d_sin_tbl, pos_dev, start_pos,
                            k_q8_dev, k_sc_dev, v_q8_dev, v_sc_dev,
                            k_q8_u, k_sc_u, v_q8_u, v_sc_u, T, cache.kv_vram_cap, cache.kv_uva_cap, EPS, cache.d_vram_page_tbl, cache.kv_page_shift, cache.kv_max_log_pages);
                    }
                    run_bf16_linear(L.d_idx_qk_w, d_h_in, d_bf16_b, 640, H, T);
                    qwen4_indexer_prep_sm120_kernel<<<T * 4, 128, 0, stream>>>(
                        d_bf16_b, L.d_idx_q_norm, L.d_idx_k_norm, d_cos_tbl, d_sin_tbl, pos_dev, start_pos,
                        d_bf16_c, cache.qsa_k_raw[fi], cache.qsa_k_cmp[fi], T, 128, EPS);
                    int idx_cmp_blks = pos_dev ? ((T + 3) / 4) : std::max(1, ((start_pos + T) >> 2) - (start_pos >> 2));
                    qwen4_indexer_compress_par_sm120_kernel<<<idx_cmp_blks, 128, 0, stream>>>(
                        d_bf16_b, L.d_idx_k_norm, d_cos_tbl, d_sin_tbl, pos_dev, start_pos,
                        cache.qsa_k_raw[fi], cache.qsa_k_cmp[fi], T, 128, EPS);
                }

                // QSA score + top-512 + attend (tiled by 128 so d_qsa_scores stays 16 MiB even at pf_chunk=512!)
                if (!is_batch_decode) for (int qt0 = 0; qt0 < T; qt0 += MAX_CHUNK) {
                    int nt = std::min(MAX_CHUNK, T - qt0);
                    const int* p_tile = pos_dev ? (pos_dev + qt0) : nullptr;
                    int sp_tile = start_pos + qt0;
                    int active_groups = (p_tile != nullptr) ? cache.max_groups : std::min(cache.max_groups, (sp_tile + nt + 3) / 4);
                    const bool ran_qsa_score = (active_groups > 512 || p_tile != nullptr);
                    if (ran_qsa_score) {
                        if (nt >= 4 && !is_verify) {
                            int gx = std::min((active_groups + 31) / 32, 256);
                            dim3 sg(std::max(1, gx), (nt + 15) / 16);
                            qwen4_qsa_score_groups_tc_sm120_kernel<<<sg, 128, 0, stream>>>(
                                d_bf16_c + (size_t)qt0 * 512, cache.qsa_k_cmp[fi], p_tile, sp_tile, d_qsa_scores, nt, cache.max_groups);
                        } else {
                            int gx = std::min((active_groups + 3) / 4, 256);
                            dim3 sg(std::max(1, gx), nt);
                            qwen4_qsa_score_groups_sm120_kernel<<<sg, 128, 0, stream>>>(
                                d_bf16_c + (size_t)qt0 * 512, cache.qsa_k_cmp[fi], p_tile, sp_tile, d_qsa_scores, nt, cache.max_groups);
                        }
                    }
                    {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
                        if (ran_qsa_score) {
                            cudaLaunchConfig_t lcfg{};
                            lcfg.gridDim = dim3(nt);
                            lcfg.blockDim = dim3(256);
                            lcfg.stream = stream;
                            cudaLaunchAttribute lattr{};
                            lattr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                            lattr.val.programmaticStreamSerializationAllowed = 1;
                            lcfg.attrs = &lattr;
                            lcfg.numAttrs = 1;
                            cudaLaunchKernelEx(&lcfg, qwen4_qsa_topk512_sm120_kernel,
                                d_qsa_scores, p_tile, sp_tile, d_qsa_top_g, d_qsa_top_c, nt, cache.max_groups);
                        } else
#endif
                        {
                            qwen4_qsa_topk512_sm120_kernel<<<nt, 256, 0, stream>>>(
                                d_qsa_scores, p_tile, sp_tile, d_qsa_top_g, d_qsa_top_c, nt, cache.max_groups);
                        }
                    }

                    // QSA Attention: 1-pass direct kernel for nt >= 32 (zero split-K scratch/reduce!), split-K for small T
                    if (nt >= 32) {
                        // Wave 9: Zero-extra-VRAM Union-KV staging into unused 32 MiB d_w_dequant for >kv_vram_cap prefill!
                        const int* d_uva_map_arg = nullptr;
                        const int8_t* st_k_q8_arg = nullptr;
                        const __half* st_k_sc_arg = nullptr;
                        const int8_t* st_v_q8_arg = nullptr;
                        const __half* st_v_sc_arg = nullptr;
                        int stage_g_arg = 0;
                        int vram_groups = cache.kv_vram_cap >> 2;
                        if (!cache.is_k_bf16(fi) && p_tile == nullptr && cache.kv_uva_cap > 0 && active_groups > vram_groups && cache.max_groups <= 65536) {
                            uint8_t* st_base = reinterpret_cast<uint8_t*>(d_w_dequant);
                            int* d_uva_map  = reinterpret_cast<int*>(st_base);                              // 256 KiB
                            int* d_unique_g = reinterpret_cast<int*>(st_base + 262144);                     // up to 64 KiB
                            int* d_u_cnt    = reinterpret_cast<int*>(st_base + 327680);                     // 256 B
                            int max_stage_g;
                            int8_t* st_k_q8;
                            int8_t* st_v_q8;
                            __half* st_k_sc;
                            __half* st_v_sc;
                            if (pf_chunk >= 512) {
                                // Zero-extra-VRAM: alias dead 32 MiB d_moe_dn + 32 MiB d_moe_dn_rot -> 14,336 unique UVA groups (57,344 tok)!
                                max_stage_g = 14336;
                                st_k_q8 = reinterpret_cast<int8_t*>(d_moe_dn);                              // 28.0 MiB <= 32 MiB
                                st_v_q8 = reinterpret_cast<int8_t*>(d_moe_dn_rot);                          // 28.0 MiB <= 32 MiB
                                st_k_sc = reinterpret_cast<__half*>(st_base + 327936);                      // 1.75 MiB
                                st_v_sc = reinterpret_cast<__half*>(st_base + 327936 + 1835008);            // 1.75 MiB
                            } else {
                                max_stage_g = 7168;
                                const size_t st_kv_bytes = (size_t)2 * (size_t)max_stage_g * 4 * cache.kv_bpt();
                                const size_t st_sc_bytes = (size_t)2 * (size_t)max_stage_g * 4 * 8 * sizeof(__half);
                                st_k_q8 = reinterpret_cast<int8_t*>(st_base + 327936);
                                st_v_q8 = reinterpret_cast<int8_t*>(st_base + 327936 + st_kv_bytes);
                                st_k_sc = reinterpret_cast<__half*>(st_base + 327936 + 2 * st_kv_bytes);
                                st_v_sc = reinterpret_cast<__half*>(st_base + 327936 + 2 * st_kv_bytes + st_sc_bytes);
                            }
                            int n_uva_g = active_groups - vram_groups;
                            CUDA_CHECK(cudaMemsetAsync(d_uva_map + vram_groups, 0xFF, (size_t)n_uva_g * sizeof(int), stream));
                            CUDA_CHECK(cudaMemsetAsync(d_u_cnt, 0, sizeof(int), stream));
                            qwen4_qsa_collect_uva_groups_kernel<<<nt, 256, 0, stream>>>(
                                d_qsa_top_g, d_qsa_top_c, sp_tile, nt, vram_groups, active_groups, max_stage_g,
                                d_uva_map, d_unique_g, d_u_cnt);
                            if (cache.kv_mode == 3) {
                                qwen4_qsa_stage_uva_groups_kernel<true><<<dim3(2, 256), 128, 0, stream>>>(
                                    k_q8_u, k_sc_u, v_q8_u, v_sc_u, d_unique_g, d_u_cnt,
                                    cache.kv_vram_cap, cache.kv_uva_cap, max_stage_g,
                                    st_k_q8, st_k_sc, st_v_q8, st_v_sc);
                            } else {
                                qwen4_qsa_stage_uva_groups_kernel<false><<<dim3(2, 256), 128, 0, stream>>>(
                                    k_q8_u, k_sc_u, v_q8_u, v_sc_u, d_unique_g, d_u_cnt,
                                    cache.kv_vram_cap, cache.kv_uva_cap, max_stage_g,
                                    st_k_q8, st_k_sc, st_v_q8, st_v_sc);
                            }
                            d_uva_map_arg = d_uva_map;
                            st_k_q8_arg = st_k_q8; st_k_sc_arg = st_k_sc;
                            st_v_q8_arg = st_v_q8; st_v_sc_arg = st_v_sc;
                            stage_g_arg = max_stage_g;
                        }
                        if (cache.kv_mode == 3 && cache.is_k_bf16(fi)) {
                            qwen4_qsa_attend_gqa8_direct_kernel<true, true><<<dim3(2, nt), 128, 0, stream>>>(
                                d_q + (size_t)qt0 * 4096, k_q8_dev, k_sc_dev, v_q8_dev, v_sc_dev,
                                k_q8_u, k_sc_u, v_q8_u, v_sc_u,
                                d_qsa_top_g, d_qsa_top_c, p_tile, sp_tile,
                                d_gate + (size_t)qt0 * 4096, d_bf16_d + (size_t)qt0 * 4096, nt, cache.kv_vram_cap, cache.kv_uva_cap,
                                d_uva_map_arg, st_k_q8_arg, st_k_sc_arg, st_v_q8_arg, st_v_sc_arg, stage_g_arg, cache.d_vram_page_tbl, cache.kv_page_shift, cache.kv_max_log_pages);
                        } else if (cache.kv_mode == 3) {
                            qwen4_qsa_attend_gqa8_direct_kernel<true, false><<<dim3(2, nt), 128, 0, stream>>>(
                                d_q + (size_t)qt0 * 4096, k_q8_dev, k_sc_dev, v_q8_dev, v_sc_dev,
                                k_q8_u, k_sc_u, v_q8_u, v_sc_u,
                                d_qsa_top_g, d_qsa_top_c, p_tile, sp_tile,
                                d_gate + (size_t)qt0 * 4096, d_bf16_d + (size_t)qt0 * 4096, nt, cache.kv_vram_cap, cache.kv_uva_cap,
                                d_uva_map_arg, st_k_q8_arg, st_k_sc_arg, st_v_q8_arg, st_v_sc_arg, stage_g_arg, cache.d_vram_page_tbl, cache.kv_page_shift, cache.kv_max_log_pages);
                        } else if (cache.is_k_bf16(fi)) {
                            qwen4_qsa_attend_gqa8_direct_kernel<false, true><<<dim3(2, nt), 128, 0, stream>>>(
                                d_q + (size_t)qt0 * 4096, k_q8_dev, k_sc_dev, v_q8_dev, v_sc_dev,
                                k_q8_u, k_sc_u, v_q8_u, v_sc_u,
                                d_qsa_top_g, d_qsa_top_c, p_tile, sp_tile,
                                d_gate + (size_t)qt0 * 4096, d_bf16_d + (size_t)qt0 * 4096, nt, cache.kv_vram_cap, cache.kv_uva_cap,
                                d_uva_map_arg, st_k_q8_arg, st_k_sc_arg, st_v_q8_arg, st_v_sc_arg, stage_g_arg, cache.d_vram_page_tbl, cache.kv_page_shift, cache.kv_max_log_pages);
                        } else {
                            qwen4_qsa_attend_gqa8_direct_kernel<false, false><<<dim3(2, nt), 128, 0, stream>>>(
                                d_q + (size_t)qt0 * 4096, k_q8_dev, k_sc_dev, v_q8_dev, v_sc_dev,
                                k_q8_u, k_sc_u, v_q8_u, v_sc_u,
                                d_qsa_top_g, d_qsa_top_c, p_tile, sp_tile,
                                d_gate + (size_t)qt0 * 4096, d_bf16_d + (size_t)qt0 * 4096, nt, cache.kv_vram_cap, cache.kv_uva_cap,
                                d_uva_map_arg, st_k_q8_arg, st_k_sc_arg, st_v_q8_arg, st_v_sc_arg, stage_g_arg, cache.d_vram_page_tbl, cache.kv_page_shift, cache.kv_max_log_pages);
                        }
                    } else {
                        for (int q0 = 0; q0 < nt; q0 += 16) {
                            int nq = std::min(16, nt - q0);
                            int gq = qt0 + q0;
                            const int n_sp = qsa_choose_splits(start_pos + gq + nq, nq);
                            if (cache.kv_mode == 3 && cache.is_k_bf16(fi)) {
                                qwen4_qsa_attend_gqa8_splitk_kernel<true, true><<<dim3(2, n_sp, nq), 128, 0, stream>>>(
                                    d_q + (size_t)gq * 4096, k_q8_dev, k_sc_dev, v_q8_dev, v_sc_dev,
                                    k_q8_u, k_sc_u, v_q8_u, v_sc_u,
                                    d_qsa_top_g + (size_t)q0 * 512, d_qsa_top_c + q0,
                                    (pos_dev ? (pos_dev + gq) : nullptr), start_pos + gq,
                                    d_qsa_pm, d_qsa_pl, d_qsa_po, nq, cache.kv_vram_cap, cache.kv_uva_cap, n_sp, cache.d_vram_page_tbl, cache.kv_page_shift, cache.kv_max_log_pages);
                            } else if (cache.kv_mode == 3) {
                                qwen4_qsa_attend_gqa8_splitk_kernel<true, false><<<dim3(2, n_sp, nq), 128, 0, stream>>>(
                                    d_q + (size_t)gq * 4096, k_q8_dev, k_sc_dev, v_q8_dev, v_sc_dev,
                                    k_q8_u, k_sc_u, v_q8_u, v_sc_u,
                                    d_qsa_top_g + (size_t)q0 * 512, d_qsa_top_c + q0,
                                    (pos_dev ? (pos_dev + gq) : nullptr), start_pos + gq,
                                    d_qsa_pm, d_qsa_pl, d_qsa_po, nq, cache.kv_vram_cap, cache.kv_uva_cap, n_sp, cache.d_vram_page_tbl, cache.kv_page_shift, cache.kv_max_log_pages);
                            } else if (cache.is_k_bf16(fi)) {
                                qwen4_qsa_attend_gqa8_splitk_kernel<false, true><<<dim3(2, n_sp, nq), 128, 0, stream>>>(
                                    d_q + (size_t)gq * 4096, k_q8_dev, k_sc_dev, v_q8_dev, v_sc_dev,
                                    k_q8_u, k_sc_u, v_q8_u, v_sc_u,
                                    d_qsa_top_g + (size_t)q0 * 512, d_qsa_top_c + q0,
                                    (pos_dev ? (pos_dev + gq) : nullptr), start_pos + gq,
                                    d_qsa_pm, d_qsa_pl, d_qsa_po, nq, cache.kv_vram_cap, cache.kv_uva_cap, n_sp, cache.d_vram_page_tbl, cache.kv_page_shift, cache.kv_max_log_pages);
                            } else {
                                qwen4_qsa_attend_gqa8_splitk_kernel<false, false><<<dim3(2, n_sp, nq), 128, 0, stream>>>(
                                    d_q + (size_t)gq * 4096, k_q8_dev, k_sc_dev, v_q8_dev, v_sc_dev,
                                    k_q8_u, k_sc_u, v_q8_u, v_sc_u,
                                    d_qsa_top_g + (size_t)q0 * 512, d_qsa_top_c + q0,
                                    (pos_dev ? (pos_dev + gq) : nullptr), start_pos + gq,
                                    d_qsa_pm, d_qsa_pl, d_qsa_po, nq, cache.kv_vram_cap, cache.kv_uva_cap, n_sp, cache.d_vram_page_tbl, cache.kv_page_shift, cache.kv_max_log_pages);
                            }
                            qwen4_qsa_splitk_reduce_kernel<<<dim3(16, nq), 256, 0, stream>>>(
                                d_qsa_pm, d_qsa_pl, d_qsa_po, d_gate + (size_t)gq * 4096, d_bf16_d + (size_t)gq * 4096, nq, n_sp);
                        }
                    }
                }

                run_dense_bf16out(L.o_proj, d_bf16_d, d_sub_out, T);
                prof_end(ps_cur);
            }

            if (debug_norms && li == 0 && pos_dev == nullptr) dbg_norm_bf16("L0 gdn_out", d_sub_out + (size_t)(T-1)*H, H);
            // 4+5. Fused Attention HC Combine + MLP Hyper-Connection (saves 40 launches + 40x16KB d_h reads!)
            if (T == 1 && !L.mlp_hc.is_bf16_weights &&
                (L.mlp_hc.down_q.fmt == FMT_LM8 || L.mlp_hc.down_q.fmt == FMT_LM5) &&
                (L.mlp_hc.up_q.fmt == FMT_LM8 || L.mlp_hc.up_q.fmt == FMT_LM5 || L.mlp_hc.up_q.fmt == FMT_NVFP4R) && !debug_norms) {
                qwen4_hc_combine_rmsnorm_fwht8192_sm120_kernel<<<1, 512, 0, stream>>>(
                    d_h, d_sub_out, d_inj, L.mlp_hc.d_hc_norm, L.mlp_hc.down_q.d_s_in, d_h_norm, d_f32_a, EPS);
                run_hc_tail_t1(L.mlp_hc, d_h_in, d_inj);
            } else if (T >= 2 && T <= 16 && !L.mlp_hc.is_bf16_weights &&
                (L.mlp_hc.down_q.fmt == FMT_LM8 || L.mlp_hc.down_q.fmt == FMT_LM5) &&
                (L.mlp_hc.up_q.fmt == FMT_LM8 || L.mlp_hc.up_q.fmt == FMT_LM5 || L.mlp_hc.up_q.fmt == FMT_NVFP4R) && !debug_norms) {
                ps_cur = prof_begin(PC_HC);
                qwen4_hc_combine_rmsnorm_fwht8192_f32_batched_sm120_kernel<<<T, 512, 0, stream>>>(
                    d_h, d_sub_out, d_inj, L.mlp_hc.d_hc_norm, L.mlp_hc.down_q.d_s_in, d_h_norm, d_f32_a, EPS);
                if (T <= 8) run_hc_tail_batched<8>(L.mlp_hc, d_h_in, d_inj, T);
                else        run_hc_tail_batched<16>(L.mlp_hc, d_h_in, d_inj, T);
                prof_end(ps_cur);
            } else if (T > 8 && !L.mlp_hc.is_bf16_weights && L.mlp_hc.down_q.fmt != FMT_NVFP4R && !debug_norms) {
                ps_cur = prof_begin(PC_HC);
                qwen4_hc_combine_rmsnorm_fwht8192_bf16_batched_sm120_kernel<<<T, 512, 0, stream>>>(
                    d_h, d_sub_out, d_inj, L.mlp_hc.d_hc_norm, L.mlp_hc.down_q.d_s_in, d_h_norm, d_bf16_a, EPS,
                    L.mlp_hc.d_block_inject, d_inj);
                run_dense_tc<float>(L.mlp_hc.down_q, d_h_norm, d_f32_b, T, true);
                qwen4_silu_div_sm120_kernel<<<(T * 256 + 255) / 256, 256, 0, stream>>>(d_f32_b, d_mix_w, T * 256, 0.25f);
                run_dense_tc<float>(L.mlp_hc.up_q, d_mix_w, d_f32_b, T, false);
                dim3 g((H + 255) / 256, T);
                qwen4_hc_mix_inj_sm120_kernel<float><<<g, 256, 0, stream>>>(d_h_norm, d_f32_b, nullptr, d_h_in, nullptr, T, C, H);
                prof_end(ps_cur);
            } else {
                ps_cur = prof_begin(PC_HC);
                {
                    dim3 g((H + 255) / 256, T);
                    qwen4_hc_combine_sm120_kernel<<<g, 256, 0, stream>>>(d_h, d_sub_out, d_inj, d_h, T, C, H);
                }
                if (debug_norms && li == 0 && pos_dev == nullptr) dbg_norm_bf16("L0 after_attn_h", d_h + (size_t)(T-1)*CH, CH);
                run_hc(L.mlp_hc, d_h, d_h_in, d_inj, T);
                prof_end(ps_cur);
                if (debug_norms && li == 0 && pos_dev == nullptr) { dbg_norm_bf16("L0 mlp_hc h_in", d_h_in + (size_t)(T-1)*H, H); dbg_norm_bf16("L0 mlp_hc inj", d_inj + (size_t)(T-1)*C, C); }
            }

            // 6. MoE (Shared Expert overlapped on stream2 + Fused Top-8 Routed Experts on stream!)
            if (T == 1 && L.sh_gate.fmt == FMT_LM8 && L.sh_up.fmt == FMT_LM8 && L.sh_down.fmt == FMT_LM8) {
                // Fork stream2 for Shared Expert (100% hidden behind RTR + MoE!)
                CUDA_CHECK(cudaEventRecord(ev1, stream));
                CUDA_CHECK(cudaStreamWaitEvent(stream2, ev1, 0));
                launch_fwht_rht_bf16_in(d_h_in, L.sh_gate.d_s_in, d_f32_a2, 1, H, stream2);
                lamq_lm8_gemv_u4_kernel<__nv_bfloat16><<<512 / 8, 256, 0, stream2>>>(
                    d_f32_a2, (const uint8_t*)L.sh_gate.d_codes, L.sh_gate.d_scales, L.sh_gate.d_lut, d_bf16_c2, 512, H);
                launch_fwht_rht_bf16_in(d_h_in, L.sh_up.d_s_in, d_f32_a2, 1, H, stream2);
                lamq_lm8_gemv_u4_kernel<__nv_bfloat16><<<512 / 8, 256, 0, stream2>>>(
                    d_f32_a2, (const uint8_t*)L.sh_up.d_codes, L.sh_up.d_scales, L.sh_up.d_lut, d_bf16_d2, 512, H);
                qwen4_sh_swiglu_fwht512_sm120_kernel<<<1, 256, 0, stream2>>>(d_bf16_c2, d_bf16_d2, L.sh_down.d_s_in, d_f32_a2);
                lamq_lm8_gemv_u4_kernel<float><<<H / 8, 256, 0, stream2>>>(
                    d_f32_a2, (const uint8_t*)L.sh_down.d_codes, L.sh_down.d_scales, L.sh_down.d_lut, d_f32_c, H, 512);
                shexp_lora.apply_swiglu_bf16_to_f32(li, d_bf16_c2, d_bf16_d2, d_f32_c, 1, stream2);

                // Stream 1: Fused Router(256)+ShGate(1) -> SoftmaxTop8 -> GU -> FusedMid -> DN(64r) -> DN_RHT
                lamq_router_shgate_gemv_u4_kernel<<<257, 128, 0, stream>>>(d_h_in, L.d_router_w, L.d_sh_gate_w, d_f32_b, H);
                qwen4_moe_softmax_topk_fast_kernel<<<1, 32, 0, stream>>>(d_f32_b, d_f32_b + 256, d_topk_idx, d_topk_w, d_sh_gate, d_exp_counts + li * 256, 1);
                // Wave 16F: Async UVA->L2 prefetch for T=1 L.dn overlapped with L.gu on stream2 (0 extra VRAM, CUDA-Graph safe)
                static bool enable_t1_uva_pf = !(std::getenv("ZAKO_UVA_PREFETCH") && std::atoi(std::getenv("ZAKO_UVA_PREFETCH")) == 0);
                if (enable_t1_uva_pf) {
                    CUDA_CHECK(cudaEventRecord(ev_pf, stream));
                    CUDA_CHECK(cudaStreamWaitEvent(stream2, ev_pf, 0));
                    lamq_moe_prefetch_uva_l2_sm120_kernel<I_MOE><<<K_TOP, 256, 0, stream2>>>(
                        d_topk_idx, nullptr, L.dn.d_codes_ptrs, L.dn.d_kbits, L.dn.d_uva_mask, H);
                }
                CUDA_CHECK(cudaEventRecord(ev2, stream2));
                launch_fwht_rht_bf16_in(d_h_in, L.gu.d_s_in, d_f32_a, 1, H, stream);
                lamq_moe_ptr_rtr_topk_sm120_kernel<H, K_TOP><<<dim3((2 * I_MOE + 31) / 32, K_TOP), 256, 0, stream>>>(
                    d_f32_a, d_topk_idx, L.gu.d_codes_ptrs, L.gu.d_scales_ptrs, L.gu.d_kbits,
                    d_lut_rtr3, d_lut_rtr4, d_moe_gu, 2 * I_MOE);
                moe_mid_fused_sm120_kernel<<<K_TOP, 256, 0, stream>>>(
                    d_moe_gu, d_topk_idx, L.gu.d_s_out, L.dn.d_s_in, d_moe_mid_rot, K_TOP);
                lamq_moe_ptr_rtr_dn512_64r_sm120_kernel<<<dim3((H + 63) / 64, K_TOP), 256, 0, stream>>>(
                    d_moe_mid_rot, d_topk_idx, L.dn.d_codes_ptrs, L.dn.d_scales_ptrs, L.dn.d_kbits,
                    d_lut_rtr3, d_lut_rtr4, d_moe_dn, H);
                fwht_rht_expert_indexed_sm120_kernel<float, 2048, true><<<K_TOP, 256, 0, stream>>>(
                    d_moe_dn, d_topk_idx, L.dn.d_s_out, d_moe_dn_rot, K_TOP);

                // Join stream2 + Fused MoE Reduce + HC Combine (+ Next-Layer Attn HC RMSNorm+FWHT8192!)
                CUDA_CHECK(cudaStreamWaitEvent(stream, ev2, 0));
                if (li + 1 < 40 && !layers[li + 1].has_ple && !debug_norms &&
                    !layers[li + 1].attn_hc.is_bf16_weights &&
                    (layers[li + 1].attn_hc.down_q.fmt == FMT_LM8 || layers[li + 1].attn_hc.down_q.fmt == FMT_LM5) &&
                    (layers[li + 1].attn_hc.up_q.fmt == FMT_LM8 || layers[li + 1].attn_hc.up_q.fmt == FMT_LM5 || layers[li + 1].attn_hc.up_q.fmt == FMT_NVFP4R)) {
                    const GatedResidualGPU& next_hc = layers[li + 1].attn_hc;
                    qwen4_moe_reduce_hc_combine_rmsnorm_fwht8192_sm120_kernel<<<1, 512, 0, stream>>>(
                        d_moe_dn_rot, d_topk_w, d_f32_c, d_sh_gate,
                        d_h, d_inj, next_hc.d_hc_norm, next_hc.down_q.d_s_in,
                        d_h_norm, d_f32_a, EPS);
                    attn_hc_precomputed = true;
                } else {
                    qwen4_moe_reduce_hc_combine_sm120_kernel<<<dim3((H + 255) / 256, 1), 256, 0, stream>>>(
                        d_moe_dn_rot, d_topk_w, d_f32_c, d_sh_gate, d_h, d_inj, d_h, 1, C, H);
                }
            } else {
                bool sh_overlapped = ((is_verify || is_batch_decode) && T >= 2 && T <= 16);
                if (sh_overlapped) {
                    // Fork stream2 for Shared Expert (overlapped behind Router + MoE!)
                    CUDA_CHECK(cudaEventRecord(ev1, stream));
                    CUDA_CHECK(cudaStreamWaitEvent(stream2, ev1, 0));
                    if (T <= 8) {
                        dispatch_dense_batched<__nv_bfloat16, 8>(L.sh_gate, d_h_in, d_bf16_c2, T, stream2, d_f32_a2);
                        dispatch_dense_batched<__nv_bfloat16, 8>(L.sh_up, d_h_in, d_bf16_d2, T, stream2, d_f32_a2);
                        if (L.sh_down.fmt != FMT_NVFP4R) {
                            qwen4_sh_swiglu_fwht512_batched_sm120_kernel<float><<<T, 256, 0, stream2>>>(d_bf16_c2, d_bf16_d2, L.sh_down.d_s_in, d_f32_a2);
                            dispatch_dense_batched<float, 8>(L.sh_down, d_bf16_c2, d_f32_c, T, stream2, d_f32_a2, true);
                            shexp_lora.apply_swiglu_bf16_to_f32(li, d_bf16_c2, d_bf16_d2, d_f32_c, T, stream2);
                        } else {
                            qwen4_swiglu_pair_sm120_kernel<<<(T * 512 + 255) / 256, 256, 0, stream2>>>(d_bf16_c2, d_bf16_d2, d_bf16_c2, T * 512);
                            dispatch_dense_batched<float, 8>(L.sh_down, d_bf16_c2, d_f32_c, T, stream2, d_f32_a2);
                            shexp_lora.apply_act_bf16_to_f32(li, d_bf16_c2, d_f32_c, T, stream2);
                        }
                    } else {
                        dispatch_dense_batched<__nv_bfloat16, 16>(L.sh_gate, d_h_in, d_bf16_c2, T, stream2, d_f32_a2);
                        dispatch_dense_batched<__nv_bfloat16, 16>(L.sh_up, d_h_in, d_bf16_d2, T, stream2, d_f32_a2);
                        if (L.sh_down.fmt != FMT_NVFP4R) {
                            qwen4_sh_swiglu_fwht512_batched_sm120_kernel<float><<<T, 256, 0, stream2>>>(d_bf16_c2, d_bf16_d2, L.sh_down.d_s_in, d_f32_a2);
                            dispatch_dense_batched<float, 16>(L.sh_down, d_bf16_c2, d_f32_c, T, stream2, d_f32_a2, true);
                            shexp_lora.apply_swiglu_bf16_to_f32(li, d_bf16_c2, d_bf16_d2, d_f32_c, T, stream2);
                        } else {
                            qwen4_swiglu_pair_sm120_kernel<<<(T * 512 + 255) / 256, 256, 0, stream2>>>(d_bf16_c2, d_bf16_d2, d_bf16_c2, T * 512);
                            dispatch_dense_batched<float, 16>(L.sh_down, d_bf16_c2, d_f32_c, T, stream2, d_f32_a2);
                            shexp_lora.apply_act_bf16_to_f32(li, d_bf16_c2, d_f32_c, T, stream2);
                        }
                    }
                    CUDA_CHECK(cudaEventRecord(ev2, stream2));
                } else {
                    ps_cur = prof_begin(PC_SH);
                    run_dense_bf16out(L.sh_gate, d_h_in, d_bf16_c, T);
                    run_dense_bf16out(L.sh_up, d_h_in, d_bf16_d, T);
                    if (T > 8 && L.sh_down.fmt != FMT_NVFP4R) {
                        qwen4_sh_swiglu_fwht512_batched_sm120_kernel<__nv_bfloat16><<<T, 256, 0, stream>>>(d_bf16_c, d_bf16_d, L.sh_down.d_s_in, d_bf16_a);
                        run_dense_tc<float>(L.sh_down, d_bf16_c, d_f32_c, T, true);
                        shexp_lora.apply_swiglu_bf16_to_f32(li, d_bf16_c, d_bf16_d, d_f32_c, T, stream);
                    } else {
                        qwen4_swiglu_pair_sm120_kernel<<<(T * 512 + 255) / 256, 256, 0, stream>>>(d_bf16_c, d_bf16_d, d_bf16_c, T * 512);
                        run_dense_f32out(L.sh_down, d_bf16_c, d_f32_c, T);
                        shexp_lora.apply_act_bf16_to_f32(li, d_bf16_c, d_f32_c, T, stream);
                    }
                    prof_end(ps_cur);
                }

                ps_cur = prof_begin(PC_RTR);
                if (T == 1) {
                    lamq_router_shgate_gemv_u4_kernel<<<257, 128, 0, stream>>>(d_h_in, L.d_router_w, L.d_sh_gate_w, d_f32_b, H);
                    qwen4_moe_softmax_topk_fast_kernel<<<1, 32, 0, stream>>>(d_f32_b, d_f32_b + 256, d_topk_idx, d_topk_w, d_sh_gate, d_exp_counts + li * 256, 1);
                } else if (is_verify || (is_batch_decode && T <= 16)) {
                    if (T <= 8) {
                        lamq_router_shgate_gemm_t_u4_kernel<8><<<257, 128, 0, stream>>>(d_h_in, L.d_router_w, L.d_sh_gate_w, d_f32_b, H, T);
                    } else if (T <= 16) {
                        lamq_router_shgate_gemm_t_u4_kernel<16><<<257, 128, 0, stream>>>(d_h_in, L.d_router_w, L.d_sh_gate_w, d_f32_b, H, T);
                    } else {
                        float alpha = 1.0f, beta = 0.0f;
                        CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, 256, T, H, &alpha,
                            L.d_router_w, CUDA_R_16BF, H, d_h_in, CUDA_R_16BF, H, &beta, d_f32_b, CUDA_R_32F, 256, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                        CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, 1, T, H, &alpha,
                            L.d_sh_gate_w, CUDA_R_16BF, H, d_h_in, CUDA_R_16BF, H, &beta, d_f32_b + (size_t)T * 256, CUDA_R_32F, 1, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                    }
                    qwen4_moe_softmax_topk_fast_kernel<<<T, 32, 0, stream>>>(d_f32_b, d_f32_b + (size_t)T * 256, d_topk_idx, d_topk_w, d_sh_gate, d_exp_counts + li * 256, T);
                } else {
                    float alpha = 1.0f, beta = 0.0f;
                    CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, 256, T, H, &alpha,
                        L.d_router_w, CUDA_R_16BF, H, d_h_in, CUDA_R_16BF, H, &beta, d_f32_b, CUDA_R_32F, 256, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                    lamq_sh_gate_dot_batched_sm120_kernel<<<T, 128, 0, stream>>>(
                        d_h_in, L.d_sh_gate_w, d_f32_b + (size_t)T * 256, T);
                    qwen4_moe_softmax_topk_fast_kernel<<<T, 32, 0, stream>>>(d_f32_b, d_f32_b + (size_t)T * 256, d_topk_idx, d_topk_w, d_sh_gate, d_exp_counts + li * 256, T);
                }

                prof_end(ps_cur);
                if (is_verify || (is_batch_decode && T <= 16)) {
                    ps_cur = prof_begin(PC_MSORT);
                    int ntk = T * K_TOP;
                    launch_fwht_rht_bf16_in(d_h_in, L.gu.d_s_in, d_f32_a, T, H, stream);
                    qwen4_moe_group_gpu_sm120_kernel<<<1, 256, 0, stream>>>(
                        d_topk_idx, ntk, d_moe_exp_ids, d_moe_exp_off, d_moe_sorted_tk, d_moe_num_tasks);
                    // Wave 11: Async UVA->L2 prefetch for L.dn overlapped with L.gu on stream2 (0 extra VRAM, CUDA-Graph safe)
                    static bool enable_uva_pf = !(std::getenv("ZAKO_UVA_PREFETCH") && std::atoi(std::getenv("ZAKO_UVA_PREFETCH")) == 0);
                    if (enable_uva_pf) {
                        CUDA_CHECK(cudaEventRecord(ev_pf, stream));
                        CUDA_CHECK(cudaStreamWaitEvent(stream2, ev_pf, 0));
                        lamq_moe_prefetch_uva_l2_sm120_kernel<I_MOE><<<std::min(ntk, 256), 256, 0, stream2>>>(
                            d_moe_exp_ids, d_moe_num_tasks, L.dn.d_codes_ptrs, L.dn.d_kbits, L.dn.d_uva_mask, H);
                        CUDA_CHECK(cudaEventRecord(ev_pf_done, stream2));
                    }
                    prof_end(ps_cur); ps_cur = prof_begin(PC_MGU);
                    if (T > 16) {
                        int max_t = std::min(ntk, 256);
                        lamq_moe_ptr_rtr_tf32_sm120_kernel<H, K_TOP><<<dim3((2 * I_MOE + 63) / 64, max_t), 128, 0, stream>>>(
                            d_f32_a, d_moe_exp_ids, d_moe_exp_off, d_moe_sorted_tk, d_moe_num_tasks,
                            L.gu.d_codes_ptrs, L.gu.d_scales_ptrs, L.gu.d_kbits,
                            d_lut_rtr3, d_lut_rtr4, d_moe_gu, 2 * I_MOE);
                        lamq_moe_ptr_rtr_grouped_dyn_sm120_kernel<H, K_TOP, 4, true><<<dim3((2 * I_MOE + 31) / 32, max_t), 256, 0, stream>>>(
                            d_f32_a, d_moe_exp_ids, d_moe_exp_off, d_moe_sorted_tk, d_moe_num_tasks,
                            L.gu.d_codes_ptrs, L.gu.d_scales_ptrs, L.gu.d_kbits,
                            d_lut_rtr3, d_lut_rtr4, d_moe_gu, 2 * I_MOE);
                        prof_end(ps_cur); ps_cur = prof_begin(PC_MMID);
                        moe_mid_fused_sm120_kernel<<<ntk, 256, 0, stream>>>(
                            d_moe_gu, d_topk_idx, L.gu.d_s_out, L.dn.d_s_in, d_moe_mid_rot, ntk);
                        prof_end(ps_cur); ps_cur = prof_begin(PC_MDN);
                        lamq_moe_ptr_rtr_tf32_sm120_kernel<I_MOE, 1><<<dim3((H + 63) / 64, max_t), 128, 0, stream>>>(
                            d_moe_mid_rot, d_moe_exp_ids, d_moe_exp_off, d_moe_sorted_tk, d_moe_num_tasks,
                            L.dn.d_codes_ptrs, L.dn.d_scales_ptrs, L.dn.d_kbits,
                            d_lut_rtr3, d_lut_rtr4, d_moe_dn, H);
                        lamq_moe_ptr_rtr_grouped_dn512_sm120_kernel<true><<<dim3((H + 63) / 64, max_t), 256, 0, stream>>>(
                            d_moe_mid_rot, d_moe_exp_ids, d_moe_exp_off, d_moe_sorted_tk, d_moe_num_tasks,
                            L.dn.d_codes_ptrs, L.dn.d_scales_ptrs, L.dn.d_kbits,
                            d_lut_rtr3, d_lut_rtr4, d_moe_dn, H);
                    } else {
                        lamq_moe_ptr_rtr_grouped_dyn_sm120_kernel<H, K_TOP, 4><<<dim3((2 * I_MOE + 31) / 32, std::min(ntk, 256)), 256, 0, stream>>>(
                            d_f32_a, d_moe_exp_ids, d_moe_exp_off, d_moe_sorted_tk, d_moe_num_tasks,
                            L.gu.d_codes_ptrs, L.gu.d_scales_ptrs, L.gu.d_kbits,
                            d_lut_rtr3, d_lut_rtr4, d_moe_gu, 2 * I_MOE);
                        prof_end(ps_cur); ps_cur = prof_begin(PC_MMID);
                        moe_mid_fused_sm120_kernel<<<ntk, 256, 0, stream>>>(
                            d_moe_gu, d_topk_idx, L.gu.d_s_out, L.dn.d_s_in, d_moe_mid_rot, ntk);
                        prof_end(ps_cur); ps_cur = prof_begin(PC_MDN);
                        lamq_moe_ptr_rtr_grouped_dn512_sm120_kernel<false><<<dim3((H + 63) / 64, std::min(ntk, 256)), 256, 0, stream>>>(
                            d_moe_mid_rot, d_moe_exp_ids, d_moe_exp_off, d_moe_sorted_tk, d_moe_num_tasks,
                            L.dn.d_codes_ptrs, L.dn.d_scales_ptrs, L.dn.d_kbits,
                            d_lut_rtr3, d_lut_rtr4, d_moe_dn, H);
                    }
                    prof_end(ps_cur); ps_cur = prof_begin(PC_MPOST);
                    fwht_rht_expert_indexed_sm120_kernel<float, 2048, true><<<ntk, 256, 0, stream>>>(
                        d_moe_dn, d_topk_idx, L.dn.d_s_out, d_moe_dn_rot, ntk);
                    if (sh_overlapped) {
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev2, 0));
                    }
                    if (enable_uva_pf) CUDA_CHECK(cudaStreamWaitEvent(stream, ev_pf_done, 0));
                    qwen4_moe_reduce_hc_combine_sm120_kernel<<<dim3((H + 255) / 256, T), 256, 0, stream>>>(
                        d_moe_dn_rot, d_topk_w, d_f32_c, d_sh_gate, d_h, d_inj, d_h, T, C, H);
                    prof_end(ps_cur);
                } else if (T > 1) {
                    ps_cur = prof_begin(PC_MSORT);
                    int ntk = T * K_TOP;
                    CUDA_CHECK(cudaMemcpyAsync(h_topk_pin, d_topk_idx, (size_t)ntk * sizeof(int), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaEventRecord(ev1, stream));
                    launch_fwht_rht_bf16_in(d_h_in, L.gu.d_s_in, d_f32_a, T, H, stream);
                    CUDA_CHECK(cudaEventSynchronize(ev1));

                    // Partition experts: big (c >= 4) -> BF16 TC cuBLAS (interleaved VRAM+UVA order preserves stream2 overlap),
                    // small (c < 4) -> grouped kernel; pinned host buffers eliminate pageable staging copies.
                    int e_cnt[256] = {0};
                    for (int tk = 0; tk < ntk; ++tk) e_cnt[h_topk_pin[tk]]++;
                    int e_off[256];
                    int cur_big = 0;
                    struct BigExp { int e, st, c; };
                    BigExp big_exps_arr[256];
                    int nb_exps = 0;
                    for (int e = 0; e < 256; ++e) {
                        if (e_cnt[e] >= 4) {
                            e_off[e] = cur_big;
                            big_exps_arr[nb_exps++] = {e, cur_big, e_cnt[e]};
                            cur_big += e_cnt[e];
                        }
                    }
                    int n_big = cur_big;
                    int cur_small = n_big;
                    int n_small = 0;
                    for (int e = 0; e < 256; ++e) {
                        if (e_cnt[e] > 0 && e_cnt[e] < 4) {
                            e_off[e] = cur_small;
                            h_small_tasks_pin[n_small++] = {e, cur_small, e_cnt[e]};
                            cur_small += e_cnt[e];
                        }
                    }
                    int e_cur[256];
                    std::memcpy(e_cur, e_off, sizeof(e_cur));
                    if (n_small == 0 && n_big == ntk) {
                        for (int tk = 0; tk < ntk; ++tk) {
                            int s = e_cur[h_topk_pin[tk]]++;
                            h_sorted_pin[s] = tk;
                            h_topk_pin[tk] = s; // in-place inverse map (h_topk_pin is dead after this loop)
                        }
                    } else {
                        for (int tk = 0; tk < ntk; ++tk) h_sorted_pin[e_cur[h_topk_pin[tk]]++] = tk;
                    }
                    std::vector<BigExp> big_exps(big_exps_arr, big_exps_arr + nb_exps);
                    CUDA_CHECK(cudaMemcpyAsync(d_moe_sorted_tk, h_sorted_pin, (size_t)ntk * sizeof(int), cudaMemcpyHostToDevice, stream));
                    if (n_small > 0) {
                        CUDA_CHECK(cudaMemcpyAsync(d_moe_tasks, h_small_tasks_pin, (size_t)n_small * sizeof(MoEGroupTask), cudaMemcpyHostToDevice, stream));
                    } else if (n_big == ntk) {
                        CUDA_CHECK(cudaMemcpyAsync(d_moe_tasks, h_topk_pin, (size_t)ntk * sizeof(int), cudaMemcpyHostToDevice, stream));
                    }

                    // Reuse 32 MiB d_w_dequant with ZERO extra VRAM:
                    // [0..4MiB] weight, [4..12MiB] x_bf16 [<=2048, 2048], [12..28MiB] y_f32 [<=2048, 2048]
                    // GU scratch aliases d_moe_dn (unused during GU): first half=x_bf16 [n_big, H], second half=y_f32 [n_big, 2*I_MOE]
                    __nv_bfloat16* d_moe_x_bf16 = reinterpret_cast<__nv_bfloat16*>(d_moe_dn);
                    float* d_moe_y_f32 = d_moe_dn + (size_t)pf_chunk * K_TOP * (H / 2);
                    float alpha = 1.0f, beta = 0.0f;


                    prof_end(ps_cur); ps_cur = prof_begin(PC_MGU);
                    // GU: big experts via BF16 Tensor Core Grouped Batched GEMM + small via grouped kernel
                    if (n_big > 0) {
                        moe_gather_f32_to_bf16_kernel<H, K_TOP><<<n_big, 256, 0, stream>>>(d_f32_a, d_moe_sorted_tk, d_moe_x_bf16, n_big);
                        static constexpr size_t GU_STRIDE = (size_t)(2 * I_MOE) * H; // 2M BF16 = 4MB
                        static constexpr size_t B4 = 4;
                        size_t nb_gu = big_exps.size();
                        if (nb_gu > 0) {
                            auto launch_dq_gu = [&](size_t g0, int slot) {
                                BatchDeqArgs args{};
                                args.n = (int)std::min(B4, nb_gu - g0);
                                for (int k = 0; k < args.n; ++k) args.e[k] = big_exps[g0 + k].e;
                                __nv_bfloat16* base = d_w_dequant + (size_t)slot * B4 * GU_STRIDE;
                                dequant_rtr_expert_bf16_batch_kernel<H><<<dim3((2 * I_MOE + 31) / 32, args.n), 256, 0, stream2>>>(
                                    L.gu.d_codes_ptrs, L.gu.d_scales_ptrs, L.gu.d_kbits, args,
                                    d_lut_rtr3, d_lut_rtr4, base, 2 * I_MOE, GU_STRIDE);
                                CUDA_CHECK(cudaEventRecord(dq_ev[slot], stream2));
                            };
                            CUDA_CHECK(cudaEventRecord(ev1, stream));
                            CUDA_CHECK(cudaStreamWaitEvent(stream2, ev1, 0));
                            launch_dq_gu(0, 0);
                            int grp_n[8];
                            for (size_t g0 = 0, grp = 0; g0 < nb_gu; g0 += B4, ++grp) {
                                int cur = (int)(grp & 1), nxt = cur ^ 1;
                                if (g0 + B4 < nb_gu) {
                                    if (grp >= 1) CUDA_CHECK(cudaStreamWaitEvent(stream2, gm_ev[nxt], 0));
                                    launch_dq_gu(g0 + B4, nxt);
                                }
                                CUDA_CHECK(cudaStreamWaitEvent(stream, dq_ev[cur], 0));
                                __nv_bfloat16* base = d_w_dequant + (size_t)cur * B4 * GU_STRIDE;
                                static bool env_grouped_moe = !(std::getenv("ZAKO_GROUPED_MOE") && std::atoi(std::getenv("ZAKO_GROUPED_MOE")) == 0);
                                if (env_grouped_moe) {
                                    MoEGroupedGemmArgs gargs{};
                                    int max_c = 0;
                                    for (size_t k = 0; k < B4 && g0 + k < nb_gu; ++k) {
                                        const auto& be = big_exps[g0 + k];
                                        gargs.st[k] = be.st;
                                        gargs.c[k] = be.c;
                                        if (be.c > max_c) max_c = be.c;
                                        gargs.n_exps = (int)(k + 1);
                                    }
                                    int bn = (max_c <= 32) ? 32 : 64;
                                    gargs.tile_off[0] = 0;
                                    for (int k = 0; k < gargs.n_exps; ++k) {
                                        gargs.tile_off[k + 1] = gargs.tile_off[k] + (gargs.c[k] + bn - 1) / bn;
                                    }
                                    gargs.total_n_tiles = gargs.tile_off[gargs.n_exps];
                                    if (bn == 32) {
                                        lamq_moe_grouped_bf16_gemm_sm120_kernel<2 * I_MOE, H, 64, 32, 3><<<dim3((2 * I_MOE) / 64, gargs.total_n_tiles), 128, 0, stream>>>(
                                            base, GU_STRIDE, d_moe_x_bf16, d_moe_y_f32, gargs);
                                    } else {
                                        lamq_moe_grouped_bf16_gemm_sm120_kernel<2 * I_MOE, H, 64, 64, 3><<<dim3((2 * I_MOE) / 64, gargs.total_n_tiles), 128, 0, stream>>>(
                                            base, GU_STRIDE, d_moe_x_bf16, d_moe_y_f32, gargs);
                                    }
                                } else {
                                    for (size_t k = 0; k < B4 && g0 + k < nb_gu; ++k) {
                                        const auto& be = big_exps[g0 + k];
                                        CUBLAS_CHECK(cublasGemmEx(
                                            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                            2 * I_MOE, be.c, H,
                                            &alpha,
                                            base + k * GU_STRIDE, CUDA_R_16BF, H,
                                            d_moe_x_bf16 + (size_t)be.st * H, CUDA_R_16BF, H,
                                            &beta,
                                            d_moe_y_f32 + (size_t)be.st * (2 * I_MOE), CUDA_R_32F, 2 * I_MOE,
                                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                                    }
                                }
                                CUDA_CHECK(cudaEventRecord(gm_ev[cur], stream));
                            }
                        }
                        if (n_small > 0) {
                            moe_scatter_f32_kernel<2 * I_MOE><<<n_big, 256, 0, stream>>>(d_moe_y_f32, d_moe_sorted_tk, d_moe_gu, n_big);
                        }
                    }
                    if (n_small > 0) {
                        lamq_moe_ptr_rtr_grouped_sm120_kernel<H, K_TOP><<<dim3((2 * I_MOE + 31) / 32, n_small), 256, 0, stream>>>(
                            d_f32_a, d_moe_tasks, d_moe_sorted_tk,
                            L.gu.d_codes_ptrs, L.gu.d_scales_ptrs, L.gu.d_kbits,
                            d_lut_rtr3, d_lut_rtr4, d_moe_gu, 2 * I_MOE);
                    }

                    // DN scratch: x_bf16 [n_big, I_MOE] aliases d_bf16_a (dead during DN!), freeing ALL 32MB of d_w_dequant for Batch-8 double-buf DN!
                    d_moe_x_bf16 = d_bf16_a;
                    if (n_small == 0 && n_big == ntk) {
                        // Wave 10D Zero-Scatter/Zero-Gather Fast Path (-15.4 GB/4K chunk)!
                        moe_mid_fused_sorted_to_bf16_sm120_kernel<<<n_big, 256, 0, stream>>>(
                            d_moe_y_f32, d_moe_sorted_tk, d_topk_idx, L.gu.d_s_out, L.dn.d_s_in, d_moe_x_bf16, n_big);
                    } else {
                        moe_mid_fused_sm120_kernel<<<ntk, 256, 0, stream>>>(
                            d_moe_gu, d_topk_idx, L.gu.d_s_out, L.dn.d_s_in, d_moe_mid_rot, ntk);
                        if (n_big > 0) {
                            moe_gather_f32_to_bf16_kernel<I_MOE, 1><<<n_big, 256, 0, stream>>>(d_moe_mid_rot, d_moe_sorted_tk, d_moe_x_bf16, n_big);
                        }
                    }
                    prof_end(ps_cur); ps_cur = prof_begin(PC_MDN);
                    d_moe_y_f32 = d_moe_dn_rot;
                    if (n_big > 0) {
                        static constexpr size_t DN_STRIDE = (size_t)H * I_MOE; // 1M BF16 = 2MB
                        static constexpr size_t B8D = 8; // 8 * 2MB * 2 slots = 32MB (exact fit in d_w_dequant!)
                        size_t nb_dn = big_exps.size();
                        if (nb_dn > 0) {
                            auto launch_dq_dn = [&](size_t g0, int slot) {
                                BatchDeqArgs args{};
                                args.n = (int)std::min(B8D, nb_dn - g0);
                                for (int k = 0; k < args.n; ++k) args.e[k] = big_exps[g0 + k].e;
                                __nv_bfloat16* base = d_w_dequant + (size_t)slot * B8D * DN_STRIDE;
                                dequant_rtr_expert_bf16_batch_kernel<I_MOE><<<dim3((H + 31) / 32, args.n), 256, 0, stream2>>>(
                                    L.dn.d_codes_ptrs, L.dn.d_scales_ptrs, L.dn.d_kbits, args,
                                    d_lut_rtr3, d_lut_rtr4, base, H, DN_STRIDE);
                                CUDA_CHECK(cudaEventRecord(dq_ev[slot], stream2));
                            };
                            CUDA_CHECK(cudaEventRecord(ev1, stream));
                            CUDA_CHECK(cudaStreamWaitEvent(stream2, ev1, 0));
                            launch_dq_dn(0, 0);
                            int grp_n[8];
                            for (size_t g0 = 0, grp = 0; g0 < nb_dn; g0 += B8D, ++grp) {
                                int cur = (int)(grp & 1), nxt = cur ^ 1;
                                if (g0 + B8D < nb_dn) {
                                    if (grp >= 1) CUDA_CHECK(cudaStreamWaitEvent(stream2, gm_ev[nxt], 0));
                                    launch_dq_dn(g0 + B8D, nxt);
                                }
                                CUDA_CHECK(cudaStreamWaitEvent(stream, dq_ev[cur], 0));
                                __nv_bfloat16* base = d_w_dequant + (size_t)cur * B8D * DN_STRIDE;
                                static bool env_grouped_moe_dn = !(std::getenv("ZAKO_GROUPED_MOE") && std::atoi(std::getenv("ZAKO_GROUPED_MOE")) == 0);
                                if (env_grouped_moe_dn) {
                                    MoEGroupedGemmArgs gargs{};
                                    int max_c = 0;
                                    for (size_t k = 0; k < B8D && g0 + k < nb_dn; ++k) {
                                        const auto& be = big_exps[g0 + k];
                                        gargs.st[k] = be.st;
                                        gargs.c[k] = be.c;
                                        if (be.c > max_c) max_c = be.c;
                                        gargs.n_exps = (int)(k + 1);
                                    }
                                    int bn = (max_c <= 32) ? 32 : 64;
                                    gargs.tile_off[0] = 0;
                                    for (int k = 0; k < gargs.n_exps; ++k) {
                                        gargs.tile_off[k + 1] = gargs.tile_off[k] + (gargs.c[k] + bn - 1) / bn;
                                    }
                                    gargs.total_n_tiles = gargs.tile_off[gargs.n_exps];
                                    if (bn == 32) {
                                        lamq_moe_grouped_bf16_gemm_sm120_kernel<H, I_MOE, 128, 32, 2><<<dim3(H / 128, gargs.total_n_tiles), 256, 0, stream>>>(
                                            base, DN_STRIDE, d_moe_x_bf16, d_moe_y_f32, gargs);
                                    } else {
                                        lamq_moe_grouped_bf16_gemm_sm120_kernel<H, I_MOE, 128, 64, 2><<<dim3(H / 128, gargs.total_n_tiles), 256, 0, stream>>>(
                                            base, DN_STRIDE, d_moe_x_bf16, d_moe_y_f32, gargs);
                                    }
                                } else {
                                    for (size_t k = 0; k < B8D && g0 + k < nb_dn; ++k) {
                                        const auto& be = big_exps[g0 + k];
                                        CUBLAS_CHECK(cublasGemmEx(
                                            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                            H, be.c, I_MOE,
                                            &alpha,
                                            base + k * DN_STRIDE, CUDA_R_16BF, I_MOE,
                                            d_moe_x_bf16 + (size_t)be.st * I_MOE, CUDA_R_16BF, I_MOE,
                                            &beta,
                                            d_moe_y_f32 + (size_t)be.st * H, CUDA_R_32F, H,
                                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                                    }
                                }
                                CUDA_CHECK(cudaEventRecord(gm_ev[cur], stream));
                            }
                        }
                        if (n_small > 0) {
                            moe_scatter_f32_kernel<H><<<n_big, 256, 0, stream>>>(d_moe_y_f32, d_moe_sorted_tk, d_moe_dn, n_big);
                        }
                    }
                    if (n_small > 0) {
                        lamq_moe_ptr_rtr_grouped_sm120_kernel<I_MOE, 1><<<dim3((H + 31) / 32, n_small), 256, 0, stream>>>(
                            d_moe_mid_rot, d_moe_tasks, d_moe_sorted_tk,
                            L.dn.d_codes_ptrs, L.dn.d_scales_ptrs, L.dn.d_kbits,
                            d_lut_rtr3, d_lut_rtr4, d_moe_dn, H);
                    }

                    if (n_small == 0 && n_big == ntk) {
                        // Wave 16D Zero-Scatter + Zero-d_moe_dn Fast Path (-21.44 GB/4K chunk = -85.8 GB/16K)!
                        const int* d_moe_inv_tk = reinterpret_cast<const int*>(d_moe_tasks);
                        if (T > 16 && li + 1 < 40 && !layers[li + 1].has_ple && !debug_norms &&
                            !layers[li + 1].attn_hc.is_bf16_weights && layers[li + 1].attn_hc.down_q.fmt != FMT_NVFP4R) {
                            const GatedResidualGPU& next_hc = layers[li + 1].attn_hc;
                            qwen4_moe_fwht2048_reduce_hc_combine_rmsnorm_fwht8192_bf16_batched_sm120_kernel<<<T, 512, 0, stream>>>(
                                d_moe_y_f32, d_moe_inv_tk, d_topk_idx, L.dn.d_s_out, d_topk_w, d_f32_c, d_sh_gate,
                                d_h, d_inj, next_hc.d_hc_norm, next_hc.down_q.d_s_in,
                                d_h_norm, d_bf16_a, EPS, next_hc.d_block_inject, d_inj);
                            attn_hc_precomputed = true;
                        } else {
                            qwen4_moe_fwht2048_reduce_hc_combine_sm120_kernel<<<T, 512, 0, stream>>>(
                                d_moe_y_f32, d_moe_inv_tk, d_topk_idx, L.dn.d_s_out, d_topk_w, d_f32_c, d_sh_gate, d_h, d_inj);
                        }
                    } else {
                        fwht_rht_expert_indexed_sm120_kernel<float, 2048, true><<<ntk, 256, 0, stream>>>(
                            d_moe_dn, d_topk_idx, L.dn.d_s_out, d_moe_dn_rot, ntk);
                        if (T > 16 && li + 1 < 40 && !layers[li + 1].has_ple && !debug_norms &&
                            !layers[li + 1].attn_hc.is_bf16_weights && layers[li + 1].attn_hc.down_q.fmt != FMT_NVFP4R) {
                            const GatedResidualGPU& next_hc = layers[li + 1].attn_hc;
                            qwen4_moe_reduce_hc_combine_rmsnorm_fwht8192_bf16_batched_sm120_kernel<<<T, 512, 0, stream>>>(
                                d_moe_dn_rot, d_topk_w, d_f32_c, d_sh_gate,
                                d_h, d_inj, next_hc.d_hc_norm, next_hc.down_q.d_s_in,
                                d_h_norm, d_bf16_a, EPS, next_hc.d_block_inject, d_inj);
                            attn_hc_precomputed = true;
                        } else {
                            qwen4_moe_reduce_hc_combine_sm120_kernel<<<dim3((H + 255) / 256, T), 256, 0, stream>>>(
                                d_moe_dn_rot, d_topk_w, d_f32_c, d_sh_gate,
                                d_h, d_inj, d_h, T, C, H);
                        }
                    }
                    prof_end(ps_cur);
                } else {
                    launch_fwht_rht_bf16_in(d_h_in, L.gu.d_s_in, d_f32_a, 1, H, stream);
                    lamq_moe_ptr_rtr_topk_sm120_kernel<H, K_TOP><<<dim3((2 * I_MOE + 31) / 32, K_TOP), 256, 0, stream>>>(
                        d_f32_a, d_topk_idx, L.gu.d_codes_ptrs, L.gu.d_scales_ptrs, L.gu.d_kbits,
                        d_lut_rtr3, d_lut_rtr4, d_moe_gu, 2 * I_MOE);
                    moe_mid_fused_sm120_kernel<<<K_TOP, 256, 0, stream>>>(
                        d_moe_gu, d_topk_idx, L.gu.d_s_out, L.dn.d_s_in, d_moe_mid_rot, K_TOP);
                    lamq_moe_ptr_rtr_dn512_64r_sm120_kernel<<<dim3((H + 63) / 64, K_TOP), 256, 0, stream>>>(
                        d_moe_mid_rot, d_topk_idx, L.dn.d_codes_ptrs, L.dn.d_scales_ptrs, L.dn.d_kbits,
                        d_lut_rtr3, d_lut_rtr4, d_moe_dn, H);
                    fwht_rht_expert_indexed_sm120_kernel<float, 2048, true><<<K_TOP, 256, 0, stream>>>(
                        d_moe_dn, d_topk_idx, L.dn.d_s_out, d_moe_dn_rot, K_TOP);
                    qwen4_moe_reduce_hc_combine_sm120_kernel<<<dim3((H + 255) / 256, 1), 256, 0, stream>>>(
                        d_moe_dn_rot, d_topk_w, d_f32_c, d_sh_gate, d_h, d_inj, d_h, 1, C, H);
                }
            }
            if (debug_norms && pos_dev == nullptr && (li == 0 || li == 1 || li == 2 || li == 3 || li == 39)) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<uint16_t> hb(CH);
                CUDA_CHECK(cudaMemcpy(hb.data(), d_h + (size_t)(T - 1) * CH, CH * 2, cudaMemcpyDeviceToHost));
                double n2 = 0;
                for (int k = 0; k < CH; ++k) { double v = bf16_to_f32_cpu(hb[k]); n2 += v * v; }
                fprintf(stderr, "DBG L%02d[-1,:4]: [%.4f, %.4f, %.4f, %.4f] norm=%.4f\n",
                        li, bf16_to_f32_cpu(hb[0]), bf16_to_f32_cpu(hb[1]), bf16_to_f32_cpu(hb[2]), bf16_to_f32_cpu(hb[3]), std::sqrt(n2));
            }
        }

        if (df_tap_n > 0) {
            dflash.commit_ctx_from_f32_tc(cublas, df_tap_n, start_pos + df_tap_skip,
                                          d_df_ctx_f32, d_h_in, d_w_dequant, stream);
        }

        if (!compute_logits) {
            if (prof_ver) {
                double p[PC_N], tot = 0; prof_finish(p, tot);
                double p_moe = p[PC_MSORT] + p[PC_MGU] + p[PC_MMID] + p[PC_MDN] + p[PC_MPOST];
                fprintf(stderr, "[PROF_PF T=%d] total=%.2fms | hc=%.2f gdn=%.2f fa=%.2f sh=%.2f rtr=%.2f moe=%.2f (sort=%.2f gu=%.2f mid=%.2f dn=%.2f post=%.2f) other=%.2fms\n",
                        T, tot, p[PC_HC], p[PC_GDN], p[PC_FA], p[PC_SH], p[PC_RTR], p_moe, p[PC_MSORT], p[PC_MGU], p[PC_MMID], p[PC_MDN], p[PC_MPOST],
                        tot - (p[PC_HC] + p[PC_GDN] + p[PC_FA] + p[PC_SH] + p[PC_RTR] + p_moe));
            }
            return;
        }

        if (is_verify || is_batch_decode) {
            ps_cur = prof_begin(PC_LM);
            run_hc(final_mixer, d_h, d_h_in, nullptr, T);
            static int lm_tc_min_t = std::getenv("ZAKO_TC_LM") ? std::atoi(std::getenv("ZAKO_TC_LM")) : 8;
            static int lm_tc_samp_min_t = std::getenv("ZAKO_TC_LM") ? std::atoi(std::getenv("ZAKO_TC_LM")) : 4;
            if (!apx_force_w4 && need_logits == 0 && T >= lm_tc_min_t) {
                run_lm_head_argmax_tc(d_h_in, d_out_tok, T);
            } else if (!apx_force_w4 && need_logits == 2 && T >= lm_tc_samp_min_t) {
                run_lm_head_topk32_tc(d_h_in, d_scand_v, d_scand_i, T);
            } else if (!apx_force_w4 && need_logits != 0 && T >= lm_tc_samp_min_t) {
                run_lm_head_scatter_tc(d_h_in, d_logits, nullptr, T);
                if (is_batch_decode) {
                    qwen4_argmax_stage1_batched_kernel<<<dim3(256, T), 256, 0, stream>>>(d_logits, d_arg_v, d_arg_i, VOCAB);
                    qwen4_argmax_stage2_batched_kernel<<<T, 256, 0, stream>>>(d_arg_v, d_arg_i, d_out_tok, 256);
                }
            } else {
                run_lm_head_batched(d_h_in, d_logits, T);
                qwen4_argmax_stage1_batched_kernel<<<dim3(256, T), 256, 0, stream>>>(d_logits, d_arg_v, d_arg_i, VOCAB);
                qwen4_argmax_stage2_batched_kernel<<<T, 256, 0, stream>>>(d_arg_v, d_arg_i, d_out_tok, 256);
            }
            prof_end(ps_cur);
            if (prof_ver) {
                double p[PC_N], tot = 0; prof_finish(p, tot);
                double p_moe = p[PC_MSORT] + p[PC_MGU] + p[PC_MMID] + p[PC_MDN] + p[PC_MPOST];
                fprintf(stderr, "[PROF T=%d] total=%.2fms | hc=%.2f gdn=%.2f fa=%.2f sh=%.2f rtr=%.2f moe=%.2f (sort=%.2f gu=%.2f mid=%.2f dn=%.2f post=%.2f) lm=%.2f other=%.2fms\n",
                        T, tot, p[PC_HC], p[PC_GDN], p[PC_FA], p[PC_SH], p[PC_RTR], p_moe, p[PC_MSORT], p[PC_MGU], p[PC_MMID], p[PC_MDN], p[PC_MPOST],
                        p[PC_LM], tot - (p[PC_HC] + p[PC_GDN] + p[PC_FA] + p[PC_SH] + p[PC_RTR] + p_moe + p[PC_LM]));
            }
            return;
        }
        // Final Mixer on last token only -> d_h_in[0..H]
        run_hc(final_mixer, d_h + (size_t)(T - 1) * CH, d_h_in, nullptr, 1);

        // LM Head (all 12 buckets -> d_logits[VOCAB], dual-stream overlap: small b0..b6 on stream2 behind large b7..b11 on stream!)
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaStreamWaitEvent(stream2, ev1, 0));
        auto run_lm_bucket = [&](const auto& b, cudaStream_t st, float* f32_rot) {
            if (b.lin.fmt == FMT_FP16) {
                lamq_bf16_gemv_sm120_kernel<__nv_bfloat16, float><<<(b.lin.M + 3) / 4, 128, 0, st>>>(
                    d_h_in, b.lin.d_dense, d_lm_tmp, b.lin.M, H);
                qwen4_scatter_logits_sm120_kernel<<<(b.lin.M + 255) / 256, 256, 0, st>>>(
                    d_lm_tmp, b.d_rows, d_logits, b.lin.M);
            } else if (b.lin.fmt == FMT_LM8) {
                launch_fwht_rht_bf16_in(d_h_in, b.lin.d_s_in, f32_rot, 1, H, st);
                lamq_lm8_gemv_u4_kernel<float><<<(b.lin.M + 7) / 8, 256, 0, st>>>(
                    f32_rot, (const uint8_t*)b.lin.d_codes, b.lin.d_scales, b.lin.d_lut, d_logits, b.lin.M, H, b.d_rows);
            } else if (b.lin.fmt == FMT_LM6) {
                launch_fwht_rht_bf16_in(d_h_in, b.lin.d_s_in, f32_rot, 1, H, st);
                lamq_lm6_gemv_u4_n2048_kernel<<<(b.lin.M + 7) / 8, 256, 0, st>>>(
                    f32_rot, (const uint8_t*)b.lin.d_codes, b.lin.d_scales, b.lin.d_lut, d_logits, b.lin.M, b.d_rows);
            } else if (b.lin.fmt == FMT_RTR2) {
                launch_fwht_rht_bf16_in(d_h_in, b.lin.d_s_in, f32_rot, 1, H, st);
                lamq_rtr_gemv_fast_kernel<2, float, 8><<<(b.lin.M + 63) / 64, 256, 0, st>>>(
                    f32_rot, (const uint32_t*)b.lin.d_codes, b.lin.d_scales, b.lin.d_lut, d_logits, b.lin.M, H, b.d_rows);
            } else if (b.lin.fmt == FMT_RTR3) {
                launch_fwht_rht_bf16_in(d_h_in, b.lin.d_s_in, f32_rot, 1, H, st);
                lamq_rtr_gemv_fast_kernel<3, float, 8><<<(b.lin.M + 63) / 64, 256, 0, st>>>(
                    f32_rot, (const uint32_t*)b.lin.d_codes, b.lin.d_scales, b.lin.d_lut, d_logits, b.lin.M, H, b.d_rows);
            } else if (b.lin.fmt == FMT_RTR4) {
                launch_fwht_rht_bf16_in(d_h_in, b.lin.d_s_in, f32_rot, 1, H, st);
                lamq_rtr_gemv_fast_kernel<4, float, 8><<<(b.lin.M + 63) / 64, 256, 0, st>>>(
                    f32_rot, (const uint32_t*)b.lin.d_codes, b.lin.d_scales, b.lin.d_lut, d_logits, b.lin.M, H, b.d_rows);
            } else {
                run_dense_f32out(b.lin, d_h_in, d_lm_tmp, 1);
                qwen4_scatter_logits_sm120_kernel<<<(b.lin.M + 255) / 256, 256, 0, stream>>>(
                    d_lm_tmp, b.d_rows, d_logits, b.lin.M);
            }
        };
        for (const auto& b : lm_head) {
            if (b.lin.fmt == FMT_FP16 || b.lin.fmt == FMT_LM8) {
                run_lm_bucket(b, stream2, d_f32_a2);
            } else {
                run_lm_bucket(b, stream, d_f32_a);
            }
        }
        CUDA_CHECK(cudaEventRecord(ev2, stream2));
        CUDA_CHECK(cudaStreamWaitEvent(stream, ev2, 0));

        // 2-stage GPU Argmax -> d_out_tok[0]
        qwen4_argmax_stage1_kernel<<<256, 256, 0, stream>>>(d_logits, d_arg_v, d_arg_i, VOCAB);
        qwen4_argmax_stage2_kernel<<<1, 256, 0, stream>>>(d_arg_v, d_arg_i, d_out_tok, 256);
    }

    // Prefill prompt tokens -> returns first generated token ID

    // Quick profile of 1 decode step (ungraphed)
    void profile_t1() {
        auto sync_ms = [&](auto fn) {
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            cudaEventRecord(e0, stream);
            fn();
            cudaEventRecord(e1, stream);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            return ms;
        };
        float t_hc=0, t_gdn=0, t_fa=0, t_sh=0, t_rtr=0, t_moe=0, t_lm=0;
        for (int li = 0; li < 40; ++li) {
            const LayerGPU& L = layers[li];
            t_hc += sync_ms([&]{ run_hc(L.attn_hc, d_h, d_h_in, d_inj, 1); });
            if (!L.is_full_attn) {
                t_gdn += sync_ms([&]{
                    run_dense_bf16out(L.gdn_qkv, d_h_in, d_bf16_b, 1);
                    run_dense_bf16out(L.gdn_z, d_h_in, d_bf16_c, 1);
                    run_bf16_linear(L.d_in_proj_a, d_h_in, d_bf16_d, 32, H, 1);
                    run_bf16_linear(L.d_in_proj_b, d_h_in, d_bf16_d + 32, 32, H, 1);
                    qwen4_gdn_conv1d_t1_sm120_kernel<<<(CH+255)/256, 256, 0, stream>>>(cache.gdn_conv[li], d_bf16_b, L.d_conv_w, d_bf16_a, CH);
                    qwen4_gdn_recurrence_t1_sm120_kernel<<<32, 128, 65536, stream>>>(d_bf16_a, d_bf16_c, d_bf16_d+32, d_bf16_d, L.d_A_exp_neg, L.d_dt_bias, L.d_gdn_norm_w, cache.gdn_rec[li], d_bf16_b, EPS);
                    run_dense_bf16out(L.gdn_out, d_bf16_b, d_sub_out, 1);
                });
            } else {
                t_fa += sync_ms([&]{
                    int fi = L.full_idx;
                    run_dense_bf16out(L.q_proj, d_h_in, d_bf16_b, 1);
                    run_dense_bf16out(L.k_proj, d_h_in, d_bf16_c, 1);
                    run_dense_bf16out(L.v_proj, d_h_in, d_bf16_c + 512, 1);
                    run_bf16_linear(L.d_idx_qk_w, d_h_in, d_bf16_b, 640, H, 1);
                    run_dense_bf16out(L.o_proj, d_bf16_d, d_sub_out, 1);
                });
            }
            t_hc += sync_ms([&]{ run_hc(L.mlp_hc, d_h, d_h_in, d_inj, 1); });
            t_sh += sync_ms([&]{
                run_dense_bf16out(L.sh_gate, d_h_in, d_bf16_c, 1);
                run_dense_bf16out(L.sh_up, d_h_in, d_bf16_d, 1);
                run_dense_f32out(L.sh_down, d_bf16_c, d_f32_c, 1);
            });
            t_rtr += sync_ms([&]{
                lamq_bf16_gemv_wide_u4_kernel<float><<<256, 128, 0, stream>>>(d_h_in, L.d_router_w, d_f32_b, 256, H); lamq_bf16_gemv_wide_u4_kernel<float><<<1, 128, 0, stream>>>(d_h_in, L.d_sh_gate_w, d_f32_b + 256, 1, H); qwen4_moe_softmax_topk_fast_kernel<<<1, 32, 0, stream>>>(d_f32_b, d_f32_b + 256, d_topk_idx, d_topk_w, d_sh_gate, d_exp_counts + li * 256, 1);
            });
            t_moe += sync_ms([&]{
                launch_fwht_rht_bf16_in(d_h_in, L.gu.d_s_in, d_f32_a, 1, H, stream);
                dim3 g_gu((2 * I_MOE + 31) / 32, K_TOP);
                lamq_moe_ptr_rtr_topk_sm120_kernel<H, K_TOP><<<g_gu, 256, 0, stream>>>(d_f32_a, d_topk_idx, L.gu.d_codes_ptrs, L.gu.d_scales_ptrs, L.gu.d_kbits, d_lut_rtr3, d_lut_rtr4, d_moe_gu, 2 * I_MOE);
                moe_mid_fused_sm120_kernel<<<K_TOP, 256, 0, stream>>>(d_moe_gu, d_topk_idx, L.gu.d_s_out, L.dn.d_s_in, d_moe_mid_rot, K_TOP);
                lamq_moe_ptr_rtr_dn512_64r_sm120_kernel<<<dim3((H + 63) / 64, K_TOP), 256, 0, stream>>>(d_moe_mid_rot, d_topk_idx, L.dn.d_codes_ptrs, L.dn.d_scales_ptrs, L.dn.d_kbits, d_lut_rtr3, d_lut_rtr4, d_moe_dn, H);
                fwht_rht_expert_indexed_sm120_kernel<float, 2048, true><<<K_TOP, 256, 0, stream>>>(d_moe_dn, d_topk_idx, L.dn.d_s_out, d_moe_dn_rot, K_TOP);
            });
        }
        t_lm = sync_ms([&]{
            for (const auto& b : lm_head) {
                if (b.lin.fmt == FMT_FP16) lamq_bf16_gemv_sm120_kernel<__nv_bfloat16, float><<<(b.lin.M + 3)/4, 128, 0, stream>>>(d_h_in, b.lin.d_dense, d_lm_tmp, b.lin.M, H);
                else run_dense_f32out(b.lin, d_h_in, d_lm_tmp, 1);
            }
        });
        fprintf(stderr, "[PROFILE T=1] HC=%.2fms GDN=%.2fms FA=%.2fms SH=%.2fms RTR=%.2fms MoE=%.2fms LM=%.2fms | SUM=%.2fms\n",
                t_hc, t_gdn, t_fa, t_sh, t_rtr, t_moe, t_lm, t_hc+t_gdn+t_fa+t_sh+t_rtr+t_moe+t_lm);
    }


    // Zero-VRAM In-Place Adaptive Hot-Expert Swapper (double-buffered async PCIe + CPU memcpy overlap)
    int adapt_hot_experts(int max_swaps_per_layer = 16, uint32_t min_cold_count = 1,
                          float ewma_decay = 0.75f, float swap_margin = 1.15f) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        uint32_t counts[40][256];
        CUDA_CHECK(cudaMemcpy(counts, d_exp_counts, sizeof(counts), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemsetAsync(d_exp_counts, 0, sizeof(counts), stream));
        for (int li = 0; li < 40; ++li) {
            double sum_c = 0.0;
            for (int e = 0; e < 256; ++e) sum_c += (double)counts[li][e];
            if (sum_c > 0.0) {
                float inv_c = (float)((1.0 - (double)ewma_decay) / sum_c);
                for (int e = 0; e < 256; ++e) {
                    exp_ewma[li][e] = exp_ewma[li][e] * ewma_decay + (float)counts[li][e] * inv_c;
                }
            }
        }
        int total_swaps = 0;

        constexpr size_t HALF_C = 16 * 1024 * 1024;
        constexpr size_t HALF_S = 65536;
        struct GlobalSwap { MoESideGPU* side; int ec, eh; size_t cb, sb, c_off, s_off; };
        std::vector<GlobalSwap> batches[2];
        std::vector<MoESideGPU*> dirty_sides;
        cudaEvent_t ev_d2h[2] = {ev1, ev2};
        cudaEvent_t ev_h2d[2];
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_h2d[0], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_h2d[1], cudaEventDisableTiming));
        bool inflight[2] = {false, false};
        int cur = 0;
        size_t off_c = 0, off_s = 0;

        auto finish_slot = [&](int b) {
            if (!inflight[b]) return;
            CUDA_CHECK(cudaEventSynchronize(ev_h2d[b]));
            uint8_t* base_c = h_swap_c + (size_t)b * HALF_C;
            uint8_t* base_s = h_swap_s + (size_t)b * HALF_S;
            for (const auto& p : batches[b]) {
                std::memcpy(p.side->h_codes_host_ptr[p.ec], base_c + p.c_off, p.cb);
                std::memcpy(p.side->h_scales_host_ptr[p.ec], base_s + p.s_off, p.sb);
                std::swap(p.side->h_in_vram[p.ec], p.side->h_in_vram[p.eh]);
                std::swap(p.side->h_codes_dev_ptr[p.ec], p.side->h_codes_dev_ptr[p.eh]);
                std::swap(p.side->h_scales_dev_ptr[p.ec], p.side->h_scales_dev_ptr[p.eh]);
                std::swap(p.side->h_codes_host_ptr[p.ec], p.side->h_codes_host_ptr[p.eh]);
                std::swap(p.side->h_scales_host_ptr[p.ec], p.side->h_scales_host_ptr[p.eh]);
                total_swaps++;
            }
            batches[b].clear();
            inflight[b] = false;
        };

        auto flush_batch = [&]() {
            if (batches[cur].empty()) return;
            uint8_t* base_c = h_swap_c + (size_t)cur * HALF_C;
            uint8_t* base_s = h_swap_s + (size_t)cur * HALF_S;
            // Full-duplex PCIe: D2H on stream, H2D on stream2 (overlaps D2H[cur] with H2D[prev]!)
            for (const auto& p : batches[cur]) {
                CUDA_CHECK(cudaMemcpyAsync(base_c + p.c_off, p.side->h_codes_dev_ptr[p.eh], p.cb, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(base_s + p.s_off, p.side->h_scales_dev_ptr[p.eh], p.sb, cudaMemcpyDeviceToHost, stream));
            }
            CUDA_CHECK(cudaEventRecord(ev_d2h[cur], stream));
            CUDA_CHECK(cudaStreamWaitEvent(stream2, ev_d2h[cur], 0));
            for (const auto& p : batches[cur]) {
                CUDA_CHECK(cudaMemcpyAsync(p.side->h_codes_dev_ptr[p.eh], p.side->h_codes_host_ptr[p.ec], p.cb, cudaMemcpyHostToDevice, stream2));
                CUDA_CHECK(cudaMemcpyAsync(p.side->h_scales_dev_ptr[p.eh], p.side->h_scales_host_ptr[p.ec], p.sb, cudaMemcpyHostToDevice, stream2));
            }
            CUDA_CHECK(cudaEventRecord(ev_h2d[cur], stream2));
            inflight[cur] = true;
            cur ^= 1;
            off_c = 0;
            off_s = 0;
            // Overlap CPU memcpy of previous slot with full-duplex GPU DMA!
            finish_slot(cur);
        };

        auto queue_side = [&](MoESideGPU& side, const uint32_t* lcnt, const float* lewma) {
            int added = 0;
            for (int kb : {4, 3}) {
                std::vector<int> cold_cands, hot_cands;
                for (int e = 0; e < 256; ++e) {
                    if (side.h_kbits[e] != kb) continue;
                    if (!side.h_in_vram[e] && lcnt[e] >= min_cold_count) cold_cands.push_back(e);
                    if (side.h_in_vram[e]) hot_cands.push_back(e);
                }
                if (cold_cands.empty() || hot_cands.empty()) continue;
                std::sort(cold_cands.begin(), cold_cands.end(), [&](int a, int b) { return lewma[a] > lewma[b]; });
                std::sort(hot_cands.begin(), hot_cands.end(), [&](int a, int b) { return lewma[a] < lewma[b]; });

                size_t n_pair = std::min(cold_cands.size(), hot_cands.size());
                for (size_t k = 0; k < n_pair && added < max_swaps_per_layer; ++k) {
                    int ec = cold_cands[k];
                    int eh = hot_cands[k];
                    if (lewma[ec] <= lewma[eh] * swap_margin) break;
                    size_t cb = side.h_code_bytes[ec];
                    size_t sb = side.h_scale_bytes[ec];
                    if (off_c + cb > HALF_C || off_s + sb > HALF_S) {
                        flush_batch();
                    }
                    batches[cur].push_back({&side, ec, eh, cb, sb, off_c, off_s});
                    off_c += cb;
                    off_s += sb;
                    added++;
                }
            }
            if (added > 0) dirty_sides.push_back(&side);
        };

        for (int li = 0; li < 40; ++li) {
            float joint_prio[256];
            for (int e = 0; e < 256; ++e) {
                joint_prio[e] = exp_ewma[li][e] + 0.25f * spec_verified_ewma[li][e];
                spec_verified_ewma[li][e] *= 0.85f;
            }
            queue_side(layers[li].gu, counts[li], joint_prio);
            queue_side(layers[li].dn, counts[li], joint_prio);
        }
        flush_batch();
        finish_slot(0);
        finish_slot(1);
        CUDA_CHECK(cudaEventDestroy(ev_h2d[0]));
        CUDA_CHECK(cudaEventDestroy(ev_h2d[1]));
        for (MoESideGPU* s : dirty_sides) {
            std::memset(s->h_uva_mask, 0, sizeof(s->h_uva_mask));
            for (int e = 0; e < 256; ++e) {
                if (!s->h_in_vram[e]) s->h_uva_mask[e >> 5] |= (1u << (e & 31));
            }
            CUDA_CHECK(cudaMemcpyAsync(s->d_codes_ptrs, s->h_codes_dev_ptr, 256 * sizeof(void*), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(s->d_scales_ptrs, s->h_scales_dev_ptr, 256 * sizeof(void*), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(s->d_uva_mask, s->h_uva_mask, sizeof(s->h_uva_mask), cudaMemcpyHostToDevice, stream));
        }
        uint64_t post_v = 0, post_tot = 0;
        for (int li = 0; li < 40; ++li) {
            for (int e = 0; e < 256; ++e) {
                uint32_t c = counts[li][e];
                if (!c) continue;
                post_tot += 2ull * c;
                if (layers[li].gu.h_in_vram[e]) post_v += c;
                if (layers[li].dn.h_in_vram[e]) post_v += c;
            }
        }
        if (post_tot > 0) {
            last_post_swap_miss_rate = std::max(0.0f, std::min(1.0f, 1.0f - (float)((double)post_v / (double)post_tot)));
        }
        return total_swaps;
    }

    // Wave 12: Live MoE VRAM hit/miss sampling (0 extra VRAM, amortized over verified spec blocks)
    float sample_live_moe_miss_rate(int n_acc, int T, bool reset_counts) {
        uint32_t counts[40][256];
        if (exp_counts_pin_primed) {
            std::memcpy(counts, h_exp_counts_pin, sizeof(counts));
        } else {
            std::memset(counts, 0, sizeof(counts));
        }
        CUDA_CHECK(cudaMemcpyAsync(h_exp_counts_pin, d_exp_counts, sizeof(counts), cudaMemcpyDeviceToHost, stream));
        if (reset_counts) {
            CUDA_CHECK(cudaMemsetAsync(d_exp_counts, 0, sizeof(counts), stream));
        }
        exp_counts_pin_primed = true;
        uint64_t v_hits = 0, tot_hits = 0;
        float acc_w = (float)std::max(1, n_acc) / (float)std::max(1, T);
        float alpha = 0.20f * acc_w;
        for (int li = 0; li < 40; ++li) {
            double lsum = 0.0;
            for (int e = 0; e < 256; ++e) {
                uint32_t c = counts[li][e];
                if (!c) continue;
                lsum += (double)c;
                tot_hits += 2ull * c;
                if (layers[li].gu.h_in_vram[e]) v_hits += c;
                if (layers[li].dn.h_in_vram[e]) v_hits += c;
            }
            if (lsum > 0.0) {
                float inv_l = (float)(alpha / lsum);
                float keep = 1.0f - alpha;
                for (int e = 0; e < 256; ++e) {
                    spec_verified_ewma[li][e] = spec_verified_ewma[li][e] * keep + (float)counts[li][e] * inv_l;
                }
            }
        }
        if (tot_hits == 0) return -1.0f;
        float miss = std::max(0.0f, std::min(1.0f, 1.0f - (float)((double)v_hits / (double)tot_hits)));
        last_live_miss_rate = miss;
        joint_miss_samples++;
        return miss;
    }

    void print_moe_hit_stats(const char* tag) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        uint32_t counts[40][256];
        CUDA_CHECK(cudaMemcpy(counts, d_exp_counts, sizeof(counts), cudaMemcpyDeviceToHost));
        uint64_t gu_v = 0, gu_tot = 0, dn_v = 0, dn_tot = 0;
        for (int li = 0; li < 40; ++li) {
            for (int e = 0; e < 256; ++e) {
                uint32_t c = counts[li][e];
                if (!c) continue;
                gu_tot += c; if (layers[li].gu.h_in_vram[e]) gu_v += c;
                dn_tot += c; if (layers[li].dn.h_in_vram[e]) dn_v += c;
            }
        }
        fprintf(stderr, "[MoE HIT %s] gu=%.1f%% dn=%.1f%% total=%.1f%% (%llu/%llu)\n",
                tag,
                100.0 * gu_v / std::max<uint64_t>(1, gu_tot),
                100.0 * dn_v / std::max<uint64_t>(1, dn_tot),
                100.0 * (gu_v + dn_v) / std::max<uint64_t>(1, gu_tot + dn_tot),
                (unsigned long long)(gu_v + dn_v), (unsigned long long)(gu_tot + dn_tot));
    }

    void dump_cme_trace(const std::string& path) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        uint32_t counts[40][256];
        CUDA_CHECK(cudaMemcpy(counts, d_exp_counts, sizeof(counts), cudaMemcpyDeviceToHost));
        auto& led = lamq_alloc_ledger();
        FILE* f = fopen(path.c_str(), "w");
        if (!f) { fprintf(stderr, "[CME_TRACE] failed to open %s\n", path.c_str()); return; }
        fprintf(f, "{\n");
        fprintf(f, "  \"max_seq\": %d,\n", cache.max_seq);
        fprintf(f, "  \"seen_tokens\": %d,\n", cache.seen_tokens);
        fprintf(f, "  \"max_groups\": %d,\n", cache.max_groups);
        fprintf(f, "  \"vram_tracked_mib\": %.2f,\n", led.vram_peak_bytes / (1024.0 * 1024.0));
        fprintf(f, "  \"dense_mib\": %.2f,\n", led.cat_bytes[(int)AllocCat::VRAM_DENSE] / (1024.0 * 1024.0));
        fprintf(f, "  \"moe_vram_mib\": %.2f,\n", led.cat_bytes[(int)AllocCat::VRAM_MOE] / (1024.0 * 1024.0));
        fprintf(f, "  \"kv_vram_mib\": %.2f,\n", led.cat_bytes[(int)AllocCat::VRAM_KV] / (1024.0 * 1024.0));
        fprintf(f, "  \"dflash_vram_mib\": %.2f,\n", led.cat_bytes[(int)AllocCat::VRAM_DFLASH] / (1024.0 * 1024.0));
        fprintf(f, "  \"scratch_vram_mib\": %.2f,\n", led.cat_bytes[(int)AllocCat::VRAM_SCRATCH] / (1024.0 * 1024.0));
        fprintf(f, "  \"moe_uva_mib\": %.2f,\n", led.cat_bytes[(int)AllocCat::HOST_MOE_UVA] / (1024.0 * 1024.0));
        fprintf(f, "  \"kv_uva_mib\": %.2f,\n", led.cat_bytes[(int)AllocCat::HOST_KV_UVA] / (1024.0 * 1024.0));
        fprintf(f, "  \"layers\": [\n");
        for (int li = 0; li < 40; ++li) {
            int gu_v = 0, dn_v = 0;
            for (int e = 0; e < 256; ++e) {
                if (layers[li].gu.h_in_vram[e]) gu_v++;
                if (layers[li].dn.h_in_vram[e]) dn_v++;
            }
            fprintf(f, "    {\"layer\": %d, \"gu_vram_n\": %d, \"dn_vram_n\": %d, \"counts\": [", li, gu_v, dn_v);
            for (int e = 0; e < 256; ++e) fprintf(f, "%s%u", e ? "," : "", counts[li][e]);
            fprintf(f, "], \"gu_in_vram\": [");
            for (int e = 0; e < 256; ++e) fprintf(f, "%s%d", e ? "," : "", layers[li].gu.h_in_vram[e] ? 1 : 0);
            fprintf(f, "], \"dn_in_vram\": [");
            for (int e = 0; e < 256; ++e) fprintf(f, "%s%d", e ? "," : "", layers[li].dn.h_in_vram[e] ? 1 : 0);
            fprintf(f, "]}%s\n", (li == 39) ? "" : ",");
        }
        fprintf(f, "  ]\n}\n");
        fclose(f);
        fprintf(stderr, "[CME_TRACE] wrote %s\n", path.c_str());
    }
