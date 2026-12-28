#pragma once
// BlackwellLAMQEngine member module: DFlash dump helpers, model/weight loader, and VRAM residency setup.

    void open_dflash_dump(const std::string& path) {
        dump_dflash_fp = fopen(path.c_str(), "wb");
        if (!dump_dflash_fp) {
            fprintf(stderr, "[ERROR] Failed to open --dump-dflash-train: %s\n", path.c_str());
            exit(1);
        }
        const char magic[8] = {'D','F','T','R','v','0','0','1'};
        uint32_t meta[2] = {(uint32_t)DF_HIDDEN, 5u};
        fwrite(magic, 1, 8, dump_dflash_fp);
        fwrite(meta, 4, 2, dump_dflash_fp);
        fflush(dump_dflash_fp);
        prefix_cache_enabled = false;
        fprintf(stderr, "[zako-lamq] Opt-in DFlash2 training dump enabled: %s\n", path.c_str());
    }

    void close_dflash_dump() {
        if (dump_dflash_fp) {
            fclose(dump_dflash_fp);
            dump_dflash_fp = nullptr;
        }
    }

    void dump_dflash_seq_start() {
        if (!dump_dflash_fp) return;
        int32_t rec[2] = {1, 0};
        fwrite(rec, 4, 2, dump_dflash_fp);
    }

    void dump_dflash_tokens(const int64_t* toks, int n_tok, int is_prompt) {
        if (!dump_dflash_fp || !dflash.enabled || n_tok <= 0) return;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        size_t n_elems = (size_t)n_tok * 5 * DF_HIDDEN;
        if (dump_taps_host.size() < n_elems) dump_taps_host.resize(n_elems);
        CUDA_CHECK(cudaMemcpy(dump_taps_host.data(), dflash.d_taps, n_elems * 2, cudaMemcpyDeviceToHost));
        int32_t hdr[3] = {2, n_tok, is_prompt};
        fwrite(hdr, 4, 3, dump_dflash_fp);
        std::vector<int32_t> t32(n_tok);
        for (int i = 0; i < n_tok; ++i) t32[i] = (int32_t)toks[i];
        fwrite(t32.data(), 4, n_tok, dump_dflash_fp);
        fwrite(dump_taps_host.data(), 2, n_elems, dump_dflash_fp);
    }

    void dump_dflash_seq_end(int final_tok) {
        if (!dump_dflash_fp) return;
        int32_t rec[3] = {3, 1, final_tok};
        fwrite(rec, 4, 3, dump_dflash_fp);
        fflush(dump_dflash_fp);
    }
    cudaGraphExec_t graph_commit_32 = nullptr;
    cudaGraphExec_t graph_commit_64 = nullptr;
    cudaGraphExec_t graph_commit_128 = nullptr;
    bool spec_graphs_ready = false;

    int total_experts_vram = 0;
    int total_experts_uva = 0;

    // Wave 5: Persistent hardware latency priors (indexed 0=greedy, 1=sampled) calibrated to actual MoE VRAM residency
    bool  hw_lat_init[2] = {false, false};
    float hw_ar_ms[2] = {0.0f, 0.0f};
    float hw_df4_ms[2] = {0.0f, 0.0f};
    float hw_df8_ms[2] = {0.0f, 0.0f};
    float hw_df12_ms[2] = {0.0f, 0.0f};
    float hw_df16_ms[2] = {0.0f, 0.0f};
    float hw_lkp_base_ms[2] = {0.0f, 0.0f};

    DenseLinearGPU load_dense(
        const SafetensorsFile& st, const std::string& key_prefix,
        const JsonVal& meta_entry
    ) {
        DenseLinearGPU lin;
        std::string fmt_s = meta_entry["fmt"].as_str();
        lin.fmt = parse_fmt(fmt_s);
        lin.M = meta_entry["shape"][0].as_int();
        lin.N = meta_entry["shape"][1].as_int();
        std::string p = "lin." + key_prefix + ".";

        auto& ci = st.get(p + "codes");
        lin.d_codes = gpu_alloc_copy(st.tensor_ptr(p + "codes"), ci.nbytes);

        if (lin.fmt == FMT_NVFP4R) {
            auto& bsi = st.get(p + "block_scales");
            lin.d_bscales = (uint8_t*)gpu_alloc_copy(st.tensor_ptr(p + "block_scales"), bsi.nbytes);
            lin.d_outer = (float*)gpu_alloc_copy(st.tensor_ptr(p + "outer"), 4);
            lin.d_s_in = (int8_t*)gpu_alloc_copy(st.tensor_ptr(p + "s_blk"), 16);
        } else {
            auto& si = st.get(p + "scales");
            lin.d_scales = (__half*)gpu_alloc_copy(st.tensor_ptr(p + "scales"), si.nbytes);
            lin.d_s_in = (int8_t*)gpu_alloc_copy(st.tensor_ptr(p + "s_in"), lin.N);
            lin.d_lut = luts_gpu.at(fmt_s);
        }
        return lin;
    }

    void load_moe_side(
        const SafetensorsFile& st, const std::string& side, int M, int N,
        MoESideGPU& out, double vram_target_mib, int layer_idx = -1
    ) {
        out.M = M; out.N = N;
        std::string p = "exp." + side + ".";

        // Load fmt [256] and slot [256]
        const uint8_t* fmt_arr = reinterpret_cast<const uint8_t*>(st.tensor_ptr(p + "fmt"));
        const int32_t* slot_arr = reinterpret_cast<const int32_t*>(st.tensor_ptr(p + "slot"));

        std::vector<uint8_t> kbits_h(256, 3);
        std::vector<const uint32_t*> c_ptrs_h(256, nullptr);
        std::vector<const __half*> s_ptrs_h(256, nullptr);

        // s_in & s_out
        if (side == "gu") {
            out.d_s_in = (int8_t*)gpu_alloc_copy(st.tensor_ptr(p + "s_in"), N);
        }
        std::vector<int8_t> s_in_all((size_t)256 * N, 1);
        std::vector<int8_t> s_out_all((size_t)256 * M, 1);

        // Check which formats exist (rtr3 = fmt_id 2, rtr4 = fmt_id 3)
        const char* fmts[2] = {"rtr4", "rtr3"};
        int fids[2] = {3, 2};
        int kbs[2] = {4, 3};

        for (int fi = 0; fi < 2; ++fi) {
            std::string fp = p + fmts[fi] + ".";
            if (!st.has(fp + "codes")) continue;

            auto& ci = st.get(fp + "codes");
            auto& si = st.get(fp + "scales");
            int cnt = (int)ci.shape[0];
            size_t e_code_bytes = ci.nbytes / (size_t)cnt;
            size_t e_scale_bytes = si.nbytes / (size_t)cnt;
            const uint8_t* c_src = reinterpret_cast<const uint8_t*>(st.tensor_ptr(fp + "codes"));
            const uint8_t* s_src = reinterpret_cast<const uint8_t*>(st.tensor_ptr(fp + "scales"));
            const int32_t* eids = reinterpret_cast<const int32_t*>(st.tensor_ptr(fp + "eids"));

            // Unpack s_in_bits (for dn) and s_out_bits (for both)
            if (side == "dn" && st.has(fp + "s_in_bits")) {
                auto unp = unpack_signs(reinterpret_cast<const uint8_t*>(st.tensor_ptr(fp + "s_in_bits")), cnt, N);
                for (int i = 0; i < cnt; ++i) {
                    std::memcpy(s_in_all.data() + (size_t)eids[i] * N, unp.data() + (size_t)i * N, N);
                }
            }
            if (st.has(fp + "s_out_bits")) {
                auto unp = unpack_signs(reinterpret_cast<const uint8_t*>(st.tensor_ptr(fp + "s_out_bits")), cnt, M);
                for (int i = 0; i < cnt; ++i) {
                    std::memcpy(s_out_all.data() + (size_t)eids[i] * M, unp.data() + (size_t)i * M, M);
                }
            }

            // Decide how many experts in this slab go to VRAM vs Pinned UVA based on vram_target_mib!
            double used_mib = get_vram_used_mib();
            double avail_mib = vram_target_mib - used_mib;
            double per_exp_mib = (double)(e_code_bytes + e_scale_bytes) / (1024.0 * 1024.0);
            int n_vram = (avail_mib > per_exp_mib) ? std::min(cnt, (int)(avail_mib / per_exp_mib)) : 0;
            int n_uva = cnt - n_vram;

            // P1: Predictive expert residency ordering from measured routing distribution
            std::vector<int> order(cnt), inv_order(cnt);
            for (int i = 0; i < cnt; ++i) order[i] = i;
            bool reorder = (has_routing_profile && layer_idx >= 0 && layer_idx < 40 && n_vram > 0 && n_vram < cnt);
            if (reorder) {
                std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                    return routing_profile[layer_idx][eids[a]] > routing_profile[layer_idx][eids[b]];
                });
            }
            for (int i = 0; i < cnt; ++i) inv_order[order[i]] = i;

            uint8_t* vram_c = nullptr;
            uint8_t* vram_s = nullptr;
            if (n_vram > 0) {
                if (reorder) {
                    std::vector<uint8_t> vc_tmp((size_t)n_vram * e_code_bytes);
                    std::vector<uint8_t> vs_tmp((size_t)n_vram * e_scale_bytes);
                    for (int i = 0; i < n_vram; ++i) {
                        int src_i = order[i];
                        std::memcpy(vc_tmp.data() + (size_t)i * e_code_bytes, c_src + (size_t)src_i * e_code_bytes, e_code_bytes);
                        std::memcpy(vs_tmp.data() + (size_t)i * e_scale_bytes, s_src + (size_t)src_i * e_scale_bytes, e_scale_bytes);
                    }
                    vram_c = (uint8_t*)gpu_alloc_copy(vc_tmp.data(), vc_tmp.size(), AllocCat::VRAM_MOE);
                    vram_s = (uint8_t*)gpu_alloc_copy(vs_tmp.data(), vs_tmp.size(), AllocCat::VRAM_MOE);
                } else {
                    vram_c = (uint8_t*)gpu_alloc_copy(c_src, (size_t)n_vram * e_code_bytes, AllocCat::VRAM_MOE);
                    vram_s = (uint8_t*)gpu_alloc_copy(s_src, (size_t)n_vram * e_scale_bytes, AllocCat::VRAM_MOE);
                }
                out.vram_slabs.push_back(vram_c);
                out.vram_slabs.push_back(vram_s);
            }
            uint8_t* uva_c = nullptr;
            uint8_t* uva_s = nullptr;
            uint8_t* uva_c_dev = nullptr;
            uint8_t* uva_s_dev = nullptr;
            if (n_uva > 0) {
                CUDA_CHECK(lamq_cuda_host_alloc((void**)&uva_c, (size_t)n_uva * e_code_bytes, cudaHostAllocMapped, AllocCat::HOST_MOE_UVA));
                CUDA_CHECK(lamq_cuda_host_alloc((void**)&uva_s, (size_t)n_uva * e_scale_bytes, cudaHostAllocMapped, AllocCat::HOST_MOE_UVA));
                if (reorder) {
                    for (int ui = 0; ui < n_uva; ++ui) {
                        int src_i = order[n_vram + ui];
                        std::memcpy(uva_c + (size_t)ui * e_code_bytes, c_src + (size_t)src_i * e_code_bytes, e_code_bytes);
                        std::memcpy(uva_s + (size_t)ui * e_scale_bytes, s_src + (size_t)src_i * e_scale_bytes, e_scale_bytes);
                    }
                } else {
                    std::memcpy(uva_c, c_src + (size_t)n_vram * e_code_bytes, (size_t)n_uva * e_code_bytes);
                    std::memcpy(uva_s, s_src + (size_t)n_vram * e_scale_bytes, (size_t)n_uva * e_scale_bytes);
                }
                CUDA_CHECK(cudaHostGetDevicePointer(&uva_c_dev, uva_c, 0));
                CUDA_CHECK(cudaHostGetDevicePointer(&uva_s_dev, uva_s, 0));
                out.uva_slabs.push_back(uva_c);
                out.uva_slabs.push_back(uva_s);
            }
            total_experts_vram += n_vram;
            total_experts_uva += n_uva;

            for (int e = 0; e < 256; ++e) {
                if ((int)fmt_arr[e] == fids[fi]) {
                    int sl = inv_order[slot_arr[e]];
                    kbits_h[e] = (uint8_t)kbs[fi];
                    out.h_kbits[e] = (uint8_t)kbs[fi];
                    out.h_code_bytes[e] = e_code_bytes;
                    out.h_scale_bytes[e] = e_scale_bytes;
                    if (sl < n_vram) {
                        out.h_in_vram[e] = true;
                        out.h_codes_dev_ptr[e] = vram_c + (size_t)sl * e_code_bytes;
                        out.h_scales_dev_ptr[e] = vram_s + (size_t)sl * e_scale_bytes;
                        out.h_codes_host_ptr[e] = nullptr;
                        out.h_scales_host_ptr[e] = nullptr;
                        c_ptrs_h[e] = reinterpret_cast<const uint32_t*>(out.h_codes_dev_ptr[e]);
                        s_ptrs_h[e] = reinterpret_cast<const __half*>(out.h_scales_dev_ptr[e]);
                    } else {
                        int u = sl - n_vram;
                        out.h_in_vram[e] = false;
                        out.h_codes_dev_ptr[e] = uva_c_dev + (size_t)u * e_code_bytes;
                        out.h_scales_dev_ptr[e] = uva_s_dev + (size_t)u * e_scale_bytes;
                        out.h_codes_host_ptr[e] = uva_c + (size_t)u * e_code_bytes;
                        out.h_scales_host_ptr[e] = uva_s + (size_t)u * e_scale_bytes;
                        c_ptrs_h[e] = reinterpret_cast<const uint32_t*>(out.h_codes_dev_ptr[e]);
                        s_ptrs_h[e] = reinterpret_cast<const __half*>(out.h_scales_dev_ptr[e]);
                    }
                }
            }
        }

        if (side == "dn") {
            out.d_s_in = (int8_t*)gpu_alloc_copy(s_in_all.data(), s_in_all.size());
        }
        out.d_s_out = (int8_t*)gpu_alloc_copy(s_out_all.data(), s_out_all.size());
        out.d_kbits = (uint8_t*)gpu_alloc_copy(kbits_h.data(), 256);
        out.d_codes_ptrs = (const uint32_t**)gpu_alloc_copy(c_ptrs_h.data(), 256 * sizeof(void*));
        out.d_scales_ptrs = (const __half**)gpu_alloc_copy(s_ptrs_h.data(), 256 * sizeof(void*));
        std::memset(out.h_uva_mask, 0, sizeof(out.h_uva_mask));
        for (int e = 0; e < 256; ++e) {
            if (!out.h_in_vram[e]) out.h_uva_mask[e >> 5] |= (1u << (e & 31));
        }
        out.d_uva_mask = (uint32_t*)gpu_alloc_copy(out.h_uva_mask, sizeof(out.h_uva_mask));
    }

    void load(const std::string& model_dir, int max_seq, double vram_target_mib, double gu_ratio = 0.65,
              const std::string& dflash_path = "", bool enable_spec = false, int kv_mode = 1,
              int max_slots_in = 1, int host_kv_cap_mib_in = 0, bool keep_l0_k = false) {
        loaded_model_dir = model_dir;
        auto t0 = std::chrono::steady_clock::now();
        int dev_cnt = 0;
        if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0) {
            fprintf(stderr, "[FATAL] No CUDA GPU detected.\n");
            std::exit(1);
        }
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        if (prop.major < 12) {
            fprintf(stderr, "[FATAL] zako-lamq14 requires Blackwell GPU (sm_120+, cc >= 12.0), detected %s (cc %d.%d). Use zako-core for Ampere/Ada GPUs.\n",
                    prop.name, prop.major, prop.minor);
            std::exit(1);
        }
        if (max_seq <= 0 || max_seq > 262144) {
            fprintf(stderr, "[FATAL] Unsupported --max-seq %d (valid range: 1..262144).\n", max_seq);
            std::exit(1);
        }
        // APX Phase 3/4: Detect hardware tier & select static precision dispatch plan
        hw_profile = bw_contract::HardwareProfile::detect(
            prop.totalGlobalMem >> 20, std::getenv("ZAKO_PROFILE"), prop.major, prop.minor, prop.integrated != 0);
        const char* apx_force = std::getenv("ZAKO_APX_FORCE");
        apx_dense_prefill = bw_contract::select_apx_precision(
            hw_profile.tier, bw_contract::ApxOperator::DENSE_LINEAR, bw_contract::ApxPhase::PREFILL, 256, max_seq, apx_force);
        apx_attn_prefill = bw_contract::select_apx_precision(
            hw_profile.tier, bw_contract::ApxOperator::ATTN_QKV_O, bw_contract::ApxPhase::PREFILL, 256, max_seq, apx_force);
        apx_moe_prefill = bw_contract::select_apx_precision(
            hw_profile.tier, bw_contract::ApxOperator::MOE_EXPERT, bw_contract::ApxPhase::PREFILL, 256, max_seq, apx_force);
        apx_lm_prefill = bw_contract::select_apx_precision(
            hw_profile.tier, bw_contract::ApxOperator::LM_HEAD, bw_contract::ApxPhase::PREFILL, 256, max_seq, apx_force);
        apx_kv_cache = bw_contract::select_apx_precision(
            hw_profile.tier, bw_contract::ApxOperator::KV_CACHE, bw_contract::ApxPhase::DECODE_B1, 1, max_seq, apx_force);
        apx_dense_decode = bw_contract::select_apx_precision(
            hw_profile.tier, bw_contract::ApxOperator::DENSE_LINEAR, bw_contract::ApxPhase::DECODE_B1, 1, max_seq, apx_force);
        apx_force_bf16 = (apx_force && bw_contract::contains_ci(apx_force, "bf16"));
        apx_force_w4   = (apx_force && bw_contract::contains_ci(apx_force, "w4"));
        if (const char* env_cpu_topk = std::getenv("ZAKO_CPU_TOPK")) {
            if (std::string(env_cpu_topk) == "1") apx_gpu_topk = false;
        }
        double total_vram_mib = (double)prop.totalGlobalMem / (1024.0 * 1024.0);
        double max_allowed_target = std::min(12350.0, total_vram_mib * 0.76);
        if (const char* env_vram = std::getenv("ZAKO_VRAM_CAP_MIB"); env_vram && env_vram[0] != '\0') {
            double env_cap = std::atof(env_vram);
            double hard_ceil = std::max(4096.0, total_vram_mib - 1536.0);
            if (env_cap >= 4096.0) {
                max_allowed_target = std::min(env_cap, hard_ceil);
            }
        }
        if (vram_target_mib <= 0.0 || vram_target_mib > max_allowed_target) {
            fprintf(stderr, "[zako-lamq] Clamping vram_target_mib %.1f -> %.1f MiB (cap on %.0f MiB GPU)\n",
                    vram_target_mib, max_allowed_target, total_vram_mib);
            vram_target_mib = max_allowed_target;
        }
        lamq_alloc_ledger().configure_caps(vram_target_mib);
        spec_enabled = enable_spec || !dflash_path.empty();
        CUBLAS_CHECK(cublasCreate(&cublas));
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaStreamCreate(&stream2));
        CUDA_CHECK(cudaFuncSetAttribute(qwen4_gdn_recurrence_t1_sm120_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        CUDA_CHECK(cudaFuncSetAttribute(qwen4_gdn_recurrence_smem_verify_sm120_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        CUDA_CHECK(cudaFuncSetAttribute(qwen4_gdn_recurrence_smem_prefill_sm120_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        CUDA_CHECK(cudaFuncSetAttribute(qwen4_gdn_recurrence_smem_commit_sm120_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        CUDA_CHECK(cudaFuncSetAttribute(lamq_moe_ptr_rtr_tf32_sm120_kernel<H, K_TOP>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        CUDA_CHECK(cudaFuncSetAttribute(lamq_moe_ptr_rtr_tf32_sm120_kernel<I_MOE, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev1, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev2, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_pf, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_pf_done, cudaEventDisableTiming));
        for (int b = 0; b < 2; ++b) {
            CUDA_CHECK(cudaEventCreateWithFlags(&dq_ev[b], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&gm_ev[b], cudaEventDisableTiming));
        }
        CUDA_CHECK(lamq_cuda_malloc((void**)&d_f32_a2, 32768 * sizeof(float), AllocCat::VRAM_SCRATCH));
        CUDA_CHECK(lamq_cuda_malloc((void**)&d_bf16_c2, 8192 * sizeof(__nv_bfloat16), AllocCat::VRAM_SCRATCH));
        CUDA_CHECK(lamq_cuda_malloc((void**)&d_bf16_d2, 10240 * sizeof(__nv_bfloat16), AllocCat::VRAM_SCRATCH));
        CUDA_CHECK(lamq_cuda_host_alloc((void**)&h_swap_c, 32 * 1024 * 1024, cudaHostAllocDefault, AllocCat::HOST_MISC));
        CUDA_CHECK(lamq_cuda_host_alloc((void**)&h_swap_s, 131072, cudaHostAllocDefault, AllocCat::HOST_MISC));
        pf_chunk = (!spec_enabled && max_seq > 8192) ? 4096 : ((max_seq >= 262144) ? 256 : ((max_seq >= 1024) ? 1024 : 128));
        if (const char* env_pfc = std::getenv("ZAKO_PF_CHUNK")) {
            int req = std::atoi(env_pfc);
            if (req >= 128 && req <= 4096 && (req % 128) == 0) pf_chunk = req;
        }
        CUDA_CHECK(lamq_cuda_malloc((void**)&d_moe_tasks, (size_t)pf_chunk * K_TOP * sizeof(MoEGroupTask), AllocCat::VRAM_SCRATCH));
        CUDA_CHECK(lamq_cuda_malloc((void**)&d_moe_sorted_tk, (size_t)pf_chunk * K_TOP * sizeof(int), AllocCat::VRAM_SCRATCH));
        CUDA_CHECK(lamq_cuda_host_alloc((void**)&h_topk_pin, (size_t)pf_chunk * K_TOP * sizeof(int), cudaHostAllocDefault, AllocCat::HOST_MISC));
        CUDA_CHECK(lamq_cuda_host_alloc((void**)&h_sorted_pin, (size_t)pf_chunk * K_TOP * sizeof(int), cudaHostAllocDefault, AllocCat::HOST_MISC));
        CUDA_CHECK(lamq_cuda_host_alloc((void**)&h_small_tasks_pin, 256 * sizeof(MoEGroupTask), cudaHostAllocDefault, AllocCat::HOST_MISC));
        CUDA_CHECK(lamq_cuda_host_alloc((void**)&h_exp_counts_pin, 40 * 256 * sizeof(uint32_t), cudaHostAllocDefault, AllocCat::HOST_MISC));
        CUBLAS_CHECK(cublasSetStream(cublas, stream));

        // 1. LUTs
        SafetensorsFile luts_st;
        luts_st.open(model_dir + "/luts.safetensors");
        for (const char* nm : {"lm4", "lm5", "lm6", "lm8", "rtr1", "rtr2", "rtr3", "rtr4"}) {
            if (luts_st.has(nm)) {
                auto& ti = luts_st.get(nm);
                size_t cnt = ti.nbytes / 4;
                std::vector<float> v(cnt);
                std::memcpy(v.data(), luts_st.tensor_ptr(nm), ti.nbytes);
                luts_cpu[nm] = v;
                luts_gpu[nm] = (float*)gpu_alloc_copy(v.data(), ti.nbytes);
            }
        }
        d_lut_rtr3 = luts_gpu.at("rtr3");
        d_lut_rtr4 = luts_gpu.at("rtr4");

        // 2. Steering + Embed + PLE
        SafetensorsFile steering;
        steering.open(model_dir + "/steering.safetensors");
        embed_cpu.open(model_dir, luts_cpu);
        ple_cpu.open(model_dir, steering, luts_cpu, 248044);

        // 3. On-the-fly FP64 RoPE (partial_rotary_factor=0.25 -> rd=64, rope_theta=10000000, 0 MiB VRAM!)
        double inv_freq[32];
        for (int i = 0; i < 32; ++i) {
            inv_freq[i] = 1.0 / std::pow(10000000.0, (double)(2 * i) / 64.0);
        }
        CUDA_CHECK(cudaMemcpyToSymbol(c_qwen4_rope_inv_freq, inv_freq, sizeof(inv_freq)));
        d_cos_tbl = nullptr;
        d_sin_tbl = nullptr;

        // 4. Final mixer (BF16 in steering)
        {
            std::string fp = "model.language_model.hyper_connection_mixer.";
            final_mixer.is_bf16_weights = true;
            final_mixer.d_hc_norm = (__nv_bfloat16*)gpu_alloc_copy(steering.tensor_ptr(fp + "hc_norm.weight"), 8192 * 2);
            final_mixer.d_down_bf16 = (__nv_bfloat16*)gpu_alloc_copy(steering.tensor_ptr(fp + "input_mix_weight_down.weight"), 256 * 8192 * 2);
            final_mixer.d_up_bf16 = (__nv_bfloat16*)gpu_alloc_copy(steering.tensor_ptr(fp + "input_mix_weight_up.weight"), 8192 * 256 * 2);
        }

        // 5. LM Head (12 buckets)
        {
            auto hmeta = JsonParser::parse_file(model_dir + "/head_meta.json");
            SafetensorsFile hst;
            hst.open(model_dir + "/head_packed.safetensors");
            for (auto& bm : hmeta["buckets"].arr) {
                int kb = bm["bucket"].as_int();
                std::string fmt_s = bm["fmt"].as_str();
                int rows = bm["rows"].as_int();
                LMHeadBucketGPU b;
                b.lin.fmt = parse_fmt(fmt_s);
                b.lin.M = rows;
                b.lin.N = H;
                std::string p = "b" + std::to_string(kb) + ".";
                b.d_rows = (int*)gpu_alloc_copy(hst.tensor_ptr(p + "rows"), (size_t)rows * 4);
                if (fmt_s == "fp16") {
                    b.lin.d_dense = (__nv_bfloat16*)gpu_alloc_copy(hst.tensor_ptr(p + "dense"), (size_t)rows * H * 2);
                } else {
                    auto& ci = hst.get(p + "codes");
                    b.lin.d_codes = gpu_alloc_copy(hst.tensor_ptr(p + "codes"), ci.nbytes);
                    b.lin.d_scales = (__half*)gpu_alloc_copy(hst.tensor_ptr(p + "scales"), (size_t)rows * 2);
                    b.lin.d_s_in = (int8_t*)gpu_alloc_copy(hst.tensor_ptr(p + "s_in"), H);
                    b.lin.d_lut = luts_gpu.at(fmt_s);
                }
                lm_head.push_back(b);
            }
        }

        // 6. Cache & Scratch buffers (allocate BEFORE MoE slabs so VRAM budget is exact!)
        max_slots = std::max(1, std::min(max_slots_in, 16));
        slot_caches.clear();
        slot_caches.resize(max_slots);
        if (max_slots == 1) {
            slot_caches[0].init(max_seq, kv_mode, -1, -1, keep_l0_k);
        } else {
            int default_kv_cap = (kv_mode == 3) ? 32768 : 16384;
            int env_kv_cap = std::getenv("ZAKO_KV_VRAM_CAP") ? std::atoi(std::getenv("ZAKO_KV_VRAM_CAP")) : default_kv_cap;
            int total_vram_tok = std::max(4096, env_kv_cap);
            int slot_vram_tok = std::min(max_seq, std::max(1024, (total_vram_tok / max_slots) & ~3)) & ~3;

            int host_kv_cap_mib = host_kv_cap_mib_in;
            if (host_kv_cap_mib <= 0) {
                if (const char* env_h = std::getenv("ZAKO_HOST_KV_CAP_MIB")) {
                    host_kv_cap_mib = std::atoi(env_h);
                } else {
                    host_kv_cap_mib = 2560; // Safe default: 2.5 GiB pinned host KV across all slots
                }
            }
            const size_t bpt = (kv_mode == 3) ? 128ULL : 256ULL;
            // 10 FullAttn layers * 2 (K+V) * 2 KV heads * (bpt + 8*2 bytes scales) + KeepL0 delta on layer 0 K
            const size_t bytes_per_tok = 10ULL * 2ULL * (2ULL * bpt + 2ULL * 8ULL * 2ULL)
                                         + (keep_l0_k ? (2ULL * (512ULL - bpt)) : 0ULL);
            const size_t per_slot_host_bytes = ((size_t)std::max(0, host_kv_cap_mib) * 1024ULL * 1024ULL) / (size_t)max_slots;
            const int max_uva_tok = (bytes_per_tok > 0) ? (int)std::min<size_t>((size_t)max_seq, per_slot_host_bytes / bytes_per_tok) : 0;
            const char* dyn_env = std::getenv("ZAKO_DYNAMIC_KV");
            const bool use_shared_kv = dyn_env && (dyn_env[0] == '1' || dyn_env[0] == 't' || dyn_env[0] == 'T')
                                       && (max_uva_tok >= max_seq) && (total_vram_tok >= 1024);
            if (use_shared_kv) {
                const int pool_vram_tok = (total_vram_tok / zako_lamq_kv::SharedKvPagePool::kPageTok)
                                          * zako_lamq_kv::SharedKvPagePool::kPageTok;
                const int slot_uva_full = max_seq & ~3;
                shared_kv_pool.init(max_slots, pool_vram_tok, slot_uva_full);
                const size_t kv_v_v_bytes = (size_t)2 * pool_vram_tok * bpt;
                const size_t sc_v_bytes = (size_t)2 * pool_vram_tok * 8 * 2;
                std::vector<int8_t*> sh_kq(10, nullptr), sh_vq(10, nullptr);
                std::vector<__half*> sh_ks(10, nullptr), sh_vs(10, nullptr);
                for (int fi = 0; fi < 10; ++fi) {
                    const size_t kv_v_k_bytes = (size_t)2 * pool_vram_tok * ((keep_l0_k && fi == 0) ? 512ULL : bpt);
                    sh_kq[fi] = (int8_t*)gpu_alloc_zero(kv_v_k_bytes, AllocCat::VRAM_KV);
                    sh_ks[fi] = (__half*)gpu_alloc_zero(sc_v_bytes, AllocCat::VRAM_KV);
                    sh_vq[fi] = (int8_t*)gpu_alloc_zero(kv_v_v_bytes, AllocCat::VRAM_KV);
                    sh_vs[fi] = (__half*)gpu_alloc_zero(sc_v_bytes, AllocCat::VRAM_KV);
                }
                for (int si = 0; si < max_slots; ++si) {
                    slot_caches[si].init(slot_uva_full, kv_mode, 0, slot_uva_full, keep_l0_k);
                    slot_caches[si].kv_vram_cap = pool_vram_tok;
                    slot_caches[si].kv_page_shift = zako_lamq_kv::SharedKvPagePool::kPageShift;
                    slot_caches[si].kv_max_log_pages = shared_kv_pool.max_log_pages;
                    for (int fi = 0; fi < 10; ++fi) {
                        slot_caches[si].k_q8[fi] = sh_kq[fi];
                        slot_caches[si].k_sc[fi] = sh_ks[fi];
                        slot_caches[si].v_q8[fi] = sh_vq[fi];
                        slot_caches[si].v_sc[fi] = sh_vs[fi];
                    }
                    std::vector<int32_t> init_tbl((size_t)shared_kv_pool.max_log_pages, -1);
                    CUDA_CHECK(lamq_cuda_malloc((void**)&slot_caches[si].d_vram_page_tbl,
                                                init_tbl.size() * sizeof(int32_t), AllocCat::VRAM_KV));
                    CUDA_CHECK(cudaMemcpy(slot_caches[si].d_vram_page_tbl, init_tbl.data(),
                                          init_tbl.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                }
                fprintf(stderr, "[zako-lamq] multi-slot SHARED-KV: max_slots=%d slot_max_seq=%d (shared_vram_pool=%d tok / %d pages, uva_backing=%d/slot) host_kv_cap_mib=%d (page-table-aware prefix_cache enabled)\n",
                        max_slots, slot_caches[0].max_seq, pool_vram_tok, shared_kv_pool.total_pages, slot_uva_full, host_kv_cap_mib);
            } else {
                const int slot_uva_tok = std::min(std::max(0, max_seq - slot_vram_tok), max_uva_tok) & ~3;
                for (int si = 0; si < max_slots; ++si) {
                    slot_caches[si].init(slot_vram_tok + slot_uva_tok, kv_mode, slot_vram_tok, slot_uva_tok, keep_l0_k);
                }
                fprintf(stderr, "[zako-lamq] multi-slot: max_slots=%d slot_max_seq=%d (vram=%d uva=%d) host_kv_cap_mib=%d\n",
                        max_slots, slot_caches[0].max_seq, slot_vram_tok, slot_uva_tok, host_kv_cap_mib);
            }
        }
        cache = slot_caches[0];
        bound_slot = 0;
        d_h          = (__nv_bfloat16*)gpu_alloc_zero((size_t)pf_chunk * CH * 2);
        d_h_norm     = (__nv_bfloat16*)gpu_alloc_zero((size_t)pf_chunk * CH * 2);
        d_x_emb      = (__nv_bfloat16*)gpu_alloc_zero((size_t)pf_chunk * H * 2);
        d_ple_emb    = (__nv_bfloat16*)gpu_alloc_zero((size_t)pf_chunk * H * 2);
        d_h_in       = (__nv_bfloat16*)gpu_alloc_zero((size_t)pf_chunk * H * 2);
        d_inj_raw    = (__nv_bfloat16*)gpu_alloc_zero((size_t)pf_chunk * C * 2);
        d_inj        = (__nv_bfloat16*)gpu_alloc_zero((size_t)pf_chunk * C * 2);
        d_mix_w      = (__nv_bfloat16*)gpu_alloc_zero((size_t)pf_chunk * 256 * 2);
        d_sub_out    = (__nv_bfloat16*)gpu_alloc_zero((size_t)pf_chunk * H * 2);
        d_f32_a      = (float*)gpu_alloc_zero(std::max((size_t)pf_chunk * H, (size_t)16 * CH) * 4);
        d_f32_c      = (float*)gpu_alloc_zero((size_t)pf_chunk * H * 4);
        d_bf16_a     = (__nv_bfloat16*)gpu_alloc_zero((size_t)pf_chunk * CH * 2);
        d_bf16_b     = (__nv_bfloat16*)gpu_alloc_zero((size_t)pf_chunk * CH * 2);
        d_bf16_c     = (__nv_bfloat16*)gpu_alloc_zero((size_t)pf_chunk * 4096 * 2);
        d_bf16_d     = (__nv_bfloat16*)gpu_alloc_zero((size_t)pf_chunk * 4096 * 2);
        d_w_dequant  = (__nv_bfloat16*)gpu_alloc_zero((size_t)8192 * 2048 * 2); // 32 MB reusable Tensor Core scratch

        d_topk_idx   = (int*)gpu_alloc_zero((size_t)pf_chunk * K_TOP * 4);
        d_topk_w     = (float*)gpu_alloc_zero((size_t)pf_chunk * K_TOP * 4);
        d_sh_gate    = (float*)gpu_alloc_zero((size_t)pf_chunk * 4);
        d_moe_dn     = (float*)gpu_alloc_zero((size_t)pf_chunk * K_TOP * H * 4);
        d_moe_dn_rot = (float*)gpu_alloc_zero((size_t)pf_chunk * K_TOP * H * 4);
        d_moe_gu     = d_moe_dn_rot; // Non-overlapping lifetime (GU dies before DN RHT writes dn_rot)
        d_f32_b      = d_moe_dn;     // Non-overlapping lifetime (HC/router die before MoE GU/DN)
        d_moe_mid_rot= reinterpret_cast<float*>(d_bf16_b); // Exact same byte size (pf_chunk*8*512*4 == pf_chunk*8192*2), disjoint from MoE

        d_qsa_scores = (float*)gpu_alloc_zero((size_t)MAX_CHUNK * cache.max_groups * 4);
        d_qsa_top_g  = (int*)gpu_alloc_zero((size_t)MAX_CHUNK * 512 * 4);
        d_qsa_top_c  = (int*)gpu_alloc_zero((size_t)MAX_CHUNK * 4);
        d_qsa_pm     = (float*)gpu_alloc_zero((size_t)16 * 16 * QSA_SPLITS * sizeof(float));
        d_qsa_pl     = (float*)gpu_alloc_zero((size_t)16 * 16 * QSA_SPLITS * sizeof(float));
        d_qsa_po     = (float*)gpu_alloc_zero((size_t)16 * 16 * QSA_SPLITS * 256 * sizeof(float));

        int logits_rows = std::max(spec_enabled ? 16 : 1, max_slots);
        d_logits     = (float*)gpu_alloc_zero((size_t)logits_rows * VOCAB * 4);
        d_lm_tmp     = (float*)gpu_alloc_zero((size_t)120000 * 4);
        d_arg_v      = (float*)gpu_alloc_zero((size_t)MAX_VERIFY_T * 256 * 4);
        d_arg_i      = (int*)gpu_alloc_zero((size_t)MAX_VERIFY_T * 256 * 4);
        d_scand_v    = (float*)gpu_alloc_zero((size_t)MAX_VERIFY_T * SAMPLE_CAND_CAP * 4);
        d_scand_i    = (int*)gpu_alloc_zero((size_t)MAX_VERIFY_T * SAMPLE_CAND_CAP * 4);
        d_scand_cnt  = (int*)gpu_alloc_zero((size_t)MAX_VERIFY_T * 4);
        // APX Phase 1: Alias 512 KiB Top-64 stage-1 scratch into 32 MiB d_w_dequant (idle during sampling, 0 extra VRAM)
        d_topk64_stage1_v = reinterpret_cast<float*>(d_w_dequant);
        d_topk64_stage1_i = reinterpret_cast<int32_t*>(
            d_topk64_stage1_v + (size_t)MAX_VERIFY_T * lamq::kLamqTopKBlocks * lamq::kLamqTopKMax);
        d_out_tok    = (int*)gpu_alloc_zero((size_t)MAX_VERIFY_T * 4);
        d_pos_t1     = (int*)gpu_alloc_zero((size_t)MAX_VERIFY_T * 4);
        d_exp_counts = (uint32_t*)gpu_alloc_zero(40 * 256 * 4);
        d_moe_exp_ids   = (int*)gpu_alloc_zero(256 * 4);
        d_moe_exp_off   = (int*)gpu_alloc_zero(257 * 4);
        d_moe_num_tasks = (int*)gpu_alloc_zero(4);
        if (spec_enabled) {
            d_ver_ple_gv_norm = (__nv_bfloat16*)gpu_alloc_zero((size_t)MAX_VERIFY_T * CH * 2);
            for (int gi = 0; gi < 30; ++gi) {
                d_ver_gdn_qkv[gi]  = (__nv_bfloat16*)gpu_alloc_zero((size_t)MAX_VERIFY_T * CH * 2);
                d_ver_gdn_conv[gi] = (__nv_bfloat16*)gpu_alloc_zero((size_t)MAX_VERIFY_T * CH * 2);
                d_ver_gdn_ab[gi]   = (__nv_bfloat16*)gpu_alloc_zero((size_t)MAX_VERIFY_T * 64 * 2);
            }
        }
        if (!dflash_path.empty()) {
            int64_t mask_id = DF_MASK_TOKEN_ID;
            std::vector<uint16_t> mask_emb(H);
            embed_cpu.lookup_bf16(&mask_id, 1, mask_emb.data());
            dflash.load(dflash_path, mask_emb.data());
            if ((size_t)std::min(pf_chunk, DF_SLIDING_WIN) * H <= (size_t)logits_rows * VOCAB) {
                d_df_ctx_f32 = d_logits;
            } else {
                d_df_ctx_f32 = (float*)gpu_alloc_zero((size_t)DF_SLIDING_WIN * H * sizeof(float));
            }
        }
        swap_tmp_c.resize(2 * 1024 * 1024);
        swap_tmp_s.resize(16 * 1024);

        CUDA_CHECK(lamq_cuda_host_alloc((void**)&h_x_emb_pin, (size_t)std::max(pf_chunk, MAX_VERIFY_T) * H * 2, cudaHostAllocDefault, AllocCat::HOST_MISC));
        CUDA_CHECK(lamq_cuda_host_alloc((void**)&h_ple_emb_pin, (size_t)std::max(pf_chunk, MAX_VERIFY_T) * H * 2, cudaHostAllocDefault, AllocCat::HOST_MISC));
        CUDA_CHECK(lamq_cuda_host_alloc((void**)&h_x_emb_alt, (size_t)pf_chunk * H * 2, cudaHostAllocDefault, AllocCat::HOST_MISC));
        CUDA_CHECK(lamq_cuda_host_alloc((void**)&h_ple_emb_alt, (size_t)pf_chunk * H * 2, cudaHostAllocDefault, AllocCat::HOST_MISC));
        CUDA_CHECK(lamq_cuda_host_alloc((void**)&h_pos_pin, (size_t)MAX_VERIFY_T * 4, cudaHostAllocDefault, AllocCat::HOST_MISC));
        CUDA_CHECK(lamq_cuda_host_alloc((void**)&h_out_tok_pin, (size_t)MAX_VERIFY_T * 4, cudaHostAllocDefault, AllocCat::HOST_MISC));
        CUDA_CHECK(lamq_cuda_host_alloc((void**)&h_logits_pin, (size_t)VOCAB * sizeof(float), cudaHostAllocDefault, AllocCat::HOST_MISC));
        CUDA_CHECK(lamq_cuda_host_alloc((void**)&h_scand_v_pin, (size_t)MAX_VERIFY_T * SAMPLE_CAND_CAP * sizeof(float), cudaHostAllocDefault, AllocCat::HOST_MISC));
        CUDA_CHECK(lamq_cuda_host_alloc((void**)&h_scand_i_pin, (size_t)MAX_VERIFY_T * SAMPLE_CAND_CAP * sizeof(int), cudaHostAllocDefault, AllocCat::HOST_MISC));
        CUDA_CHECK(lamq_cuda_host_alloc((void**)&h_scand_cnt_pin, (size_t)MAX_VERIFY_T * sizeof(int), cudaHostAllocDefault, AllocCat::HOST_MISC));
        if (spec_enabled) {
            CUDA_CHECK(lamq_cuda_host_alloc((void**)&h_logits_spec_pin, (size_t)16 * VOCAB * sizeof(float), cudaHostAllocDefault, AllocCat::HOST_MISC));
        }

        // 6b. Asynchronous page-cache prefetch for 40 per-layer safetensors + ple_ngram.bin
        //     so OS readahead pipelines cold NVMe/WSL2 reads ahead of sequential Pass 1/2 mmaps.
        {
            std::vector<std::string> prefetch_paths;
            prefetch_paths.reserve(41);
            for (int i = 0; i < 40; ++i) {
                char pbuf[64];
                snprintf(pbuf, sizeof(pbuf), "/layer_%02d_packed.safetensors", i);
                prefetch_paths.push_back(model_dir + pbuf);
            }
            prefetch_paths.push_back(model_dir + "/ple_ngram.bin");
            constexpr int kPrefetchThreads = 4;
            std::vector<std::thread> pthreads;
            pthreads.reserve(kPrefetchThreads);
            for (int t = 0; t < kPrefetchThreads; ++t) {
                pthreads.emplace_back([&prefetch_paths, t]() {
                    for (size_t idx = t; idx < prefetch_paths.size(); idx += kPrefetchThreads) {
                        int fd = ::open(prefetch_paths[idx].c_str(), O_RDONLY);
                        if (fd >= 0) {
                            ::posix_fadvise(fd, 0, 0, POSIX_FADV_WILLNEED);
                            ::close(fd);
                        }
                    }
                });
            }
            for (auto& th : pthreads) th.join();
        }

        // 7. Pass 1: load ALL dense linears & steering for all 40 layers into VRAM first!
        int full_cnt = 0, gdn_cnt = 0;
        for (int i = 0; i < 40; ++i) {
            LayerGPU& L = layers[i];
            L.idx = i;
            L.is_full_attn = ((i % 4) == 3);
            L.has_ple = (i == 1);
            if (L.is_full_attn) { L.full_idx = full_cnt++; gdn_idx_of[i] = -1; }
            else { gdn_idx_of[i] = gdn_cnt++; }

            char buf[64];
            snprintf(buf, sizeof(buf), "/layer_%02d_meta.json", i);
            auto meta = JsonParser::parse_file(model_dir + buf);
            auto& lins = meta["linears"];

            snprintf(buf, sizeof(buf), "/layer_%02d_packed.safetensors", i);
            SafetensorsFile lst;
            lst.open(model_dir + buf);

            std::string sp = "model.language_model.layers." + std::to_string(i) + ".";

            // PLE (layer 1)
            if (L.has_ple) {
                L.ple_key_proj = load_dense(lst, "ple.key_proj", lins["ple.key_proj"]);
                L.ple_value_proj = load_dense(lst, "ple.value_proj", lins["ple.value_proj"]);
                L.d_ple_norm_key = (__nv_bfloat16*)gpu_alloc_copy(steering.tensor_ptr(sp + "ple.norm_key.weight"), CH * 2);
                L.d_ple_norm_query = (__nv_bfloat16*)gpu_alloc_copy(steering.tensor_ptr(sp + "ple.norm_query.weight"), CH * 2);
                L.d_ple_norm_conv = (__nv_bfloat16*)gpu_alloc_copy(steering.tensor_ptr(sp + "ple.norm_conv.weight"), CH * 2);
                L.d_ple_conv_w = (__nv_bfloat16*)gpu_alloc_copy(steering.tensor_ptr(sp + "ple.conv1d.weight"), CH * 4 * 2);
            }

            // Hyper-Connections
            L.attn_hc.d_hc_norm = (__nv_bfloat16*)gpu_alloc_copy(steering.tensor_ptr(sp + "attn_hyper_connection.hc_norm.weight"), CH * 2);
            L.attn_hc.d_block_inject = (__nv_bfloat16*)gpu_alloc_copy(steering.tensor_ptr(sp + "attn_hyper_connection.block_inject_weight.weight"), 4 * CH * 2);
            L.attn_hc.down_q = load_dense(lst, "attn_hyper_connection.input_mix_weight_down", lins["attn_hyper_connection.input_mix_weight_down"]);
            L.attn_hc.up_q = load_dense(lst, "attn_hyper_connection.input_mix_weight_up", lins["attn_hyper_connection.input_mix_weight_up"]);

            L.mlp_hc.d_hc_norm = (__nv_bfloat16*)gpu_alloc_copy(steering.tensor_ptr(sp + "mlp_hyper_connection.hc_norm.weight"), CH * 2);
            L.mlp_hc.d_block_inject = (__nv_bfloat16*)gpu_alloc_copy(steering.tensor_ptr(sp + "mlp_hyper_connection.block_inject_weight.weight"), 4 * CH * 2);
            L.mlp_hc.down_q = load_dense(lst, "mlp_hyper_connection.input_mix_weight_down", lins["mlp_hyper_connection.input_mix_weight_down"]);
            L.mlp_hc.up_q = load_dense(lst, "mlp_hyper_connection.input_mix_weight_up", lins["mlp_hyper_connection.input_mix_weight_up"]);

            if (!L.is_full_attn) {
                L.gdn_qkv = load_dense(lst, "linear_attn.in_proj_qkv", lins["linear_attn.in_proj_qkv"]);
                L.gdn_z = load_dense(lst, "linear_attn.in_proj_z", lins["linear_attn.in_proj_z"]);
                L.gdn_out = load_dense(lst, "linear_attn.out_proj", lins["linear_attn.out_proj"]);
                L.d_in_proj_a = (__nv_bfloat16*)gpu_alloc_copy(steering.tensor_ptr(sp + "linear_attn.in_proj_a.weight"), 32 * H * 2);
                L.d_in_proj_b = (__nv_bfloat16*)gpu_alloc_copy(steering.tensor_ptr(sp + "linear_attn.in_proj_b.weight"), 32 * H * 2);
                L.d_conv_w = (__nv_bfloat16*)gpu_alloc_copy(steering.tensor_ptr(sp + "linear_attn.conv1d.weight"), CH * 4 * 2);

                // Precompute A_exp_neg = -exp(A_log), dt_bias f32, gdn_norm_w f32
                const uint16_t* alog_bf = reinterpret_cast<const uint16_t*>(steering.tensor_ptr(sp + "linear_attn.A_log"));
                const uint16_t* dtb_bf = reinterpret_cast<const uint16_t*>(steering.tensor_ptr(sp + "linear_attn.dt_bias"));
                const uint16_t* gnw_bf = reinterpret_cast<const uint16_t*>(steering.tensor_ptr(sp + "linear_attn.norm.weight"));
                float a_neg[32], dt_b[32], gn_w[128];
                for (int j = 0; j < 32; ++j) {
                    a_neg[j] = -std::exp(bf16_to_f32_cpu(alog_bf[j]));
                    dt_b[j] = bf16_to_f32_cpu(dtb_bf[j]);
                }
                for (int j = 0; j < 128; ++j) gn_w[j] = bf16_to_f32_cpu(gnw_bf[j]);
                L.d_A_exp_neg = (float*)gpu_alloc_copy(a_neg, 32 * 4);
                L.d_dt_bias = (float*)gpu_alloc_copy(dt_b, 32 * 4);
                L.d_gdn_norm_w = (float*)gpu_alloc_copy(gn_w, 128 * 4);
            } else {
                L.q_proj = load_dense(lst, "self_attn.q_proj", lins["self_attn.q_proj"]);
                L.k_proj = load_dense(lst, "self_attn.k_proj", lins["self_attn.k_proj"]);
                L.v_proj = load_dense(lst, "self_attn.v_proj", lins["self_attn.v_proj"]);
                L.o_proj = load_dense(lst, "self_attn.o_proj", lins["self_attn.o_proj"]);
                L.d_q_norm = (__nv_bfloat16*)gpu_alloc_copy(steering.tensor_ptr(sp + "self_attn.q_norm.weight"), 256 * 2);
                L.d_k_norm = (__nv_bfloat16*)gpu_alloc_copy(steering.tensor_ptr(sp + "self_attn.k_norm.weight"), 256 * 2);
                L.d_idx_qk_w = (__nv_bfloat16*)gpu_alloc_copy(steering.tensor_ptr(sp + "self_attn.indexer.index_qk_proj.weight"), 640 * H * 2);
                L.d_idx_q_norm = (__nv_bfloat16*)gpu_alloc_copy(steering.tensor_ptr(sp + "self_attn.indexer.q_layernorm.weight"), 128 * 2);
                L.d_idx_k_norm = (__nv_bfloat16*)gpu_alloc_copy(steering.tensor_ptr(sp + "self_attn.indexer.k_layernorm.weight"), 128 * 2);
            }

            // MoE shared + router
            L.d_router_w = (__nv_bfloat16*)gpu_alloc_copy(steering.tensor_ptr(sp + "mlp.gate.weight"), 256 * H * 2);
            L.d_sh_gate_w = (__nv_bfloat16*)gpu_alloc_copy(steering.tensor_ptr(sp + "mlp.shared_expert_gate.weight"), H * 2);
            L.sh_gate = load_dense(lst, "mlp.shared_expert.gate_proj", lins["mlp.shared_expert.gate_proj"]);
            L.sh_up = load_dense(lst, "mlp.shared_expert.up_proj", lins["mlp.shared_expert.up_proj"]);
            L.sh_down = load_dense(lst, "mlp.shared_expert.down_proj", lins["mlp.shared_expert.down_proj"]);
        }

        double vram_after_dense = get_vram_used_mib();

        // 8. Pass 2: load ALL MoE experts across all 40 layers with strict VRAM cap!
        //    Distribute VRAM evenly across all 40 layers so every layer gets ~same hot fraction!
        double moe_budget_mib = std::max(0.0, vram_target_mib - vram_after_dense);
        double per_layer_moe_mib = moe_budget_mib / 40.0;
        for (int i = 0; i < 40; ++i) {
            char buf[64];
            snprintf(buf, sizeof(buf), "/layer_%02d_packed.safetensors", i);
            SafetensorsFile lst;
            lst.open(model_dir + buf);
            double base_vram = get_vram_used_mib();
            double gu_cap = std::min(base_vram + per_layer_moe_mib * gu_ratio, vram_target_mib);
            load_moe_side(lst, "gu", 2 * I_MOE, H, layers[i].gu, gu_cap, i);
            double dn_cap = std::min(base_vram + per_layer_moe_mib, vram_target_mib);
            load_moe_side(lst, "dn", H, I_MOE, layers[i].dn, dn_cap, i);
        }

        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        double rss_now = get_rss_gib();
        // Wave 11: Seed scale-invariant normalized EWMA residency distribution (sum_e == 1.0 per layer)
        if (has_routing_profile) {
            for (int li = 0; li < 40; ++li) {
                double sum_p = 0.0;
                for (int e = 0; e < 256; ++e) sum_p += (double)routing_profile[li][e];
                float inv_s = (sum_p > 0.0) ? (float)(1.0 / sum_p) : (1.0f / 256.0f);
                for (int e = 0; e < 256; ++e) exp_ewma[li][e] = (float)routing_profile[li][e] * inv_s;
            }
            ewma_initialized = true;
        }
        lamq_alloc_ledger().print_summary("startup");
        fprintf(stderr, "[APX] tier=%s dense=%s attn=%s moe=%s lm=%s kv=%s decode=%s gpu_topk=%d%s%s\n",
                hw_profile.name,
                bw_contract::apx_precision_name(apx_dense_prefill),
                bw_contract::apx_precision_name(apx_attn_prefill),
                bw_contract::apx_precision_name(apx_moe_prefill),
                bw_contract::apx_precision_name(apx_lm_prefill),
                bw_contract::apx_precision_name(apx_kv_cache),
                bw_contract::apx_precision_name(apx_dense_decode),
                apx_gpu_topk ? 1 : 0,
                (apx_force && apx_force[0]) ? " force=" : "",
                (apx_force && apx_force[0]) ? apx_force : "");
        fprintf(stderr, "[zako-lamq] Loaded 40L in %.2fs | kv=%s vram_cap=%d | VRAM=%.1f MiB (dense=%.1f, target=%.1f) | RSS=%.2f GiB | MoE sides: %d VRAM / %d UVA (%.1f%% VRAM)\n",
                dt, (cache.kv_mode == 3 ? "fp4" : "q8_0"), cache.kv_vram_cap,
                get_vram_used_mib(), vram_after_dense, vram_target_mib, rss_now,
                total_experts_vram, total_experts_uva,
                100.0 * total_experts_vram / std::max(1, total_experts_vram + total_experts_uva));
        double ram_cap_gib = 10.0;
        if (const char* env_ram = std::getenv("ZAKO_RAM_CAP_MIB"); env_ram && env_ram[0] != '\0') {
            double mib = std::atof(env_ram);
            if (mib >= 1024.0) ram_cap_gib = mib / 1024.0;
        }
        if (rss_now >= ram_cap_gib) {
            fprintf(stderr, "[FATAL] Host RAM RSS %.2f GiB exceeded %.1f GiB hardware budget!\n", rss_now, ram_cap_gib);
            std::exit(1);
        }
    }
