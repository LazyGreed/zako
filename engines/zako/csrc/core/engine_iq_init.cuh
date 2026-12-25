#pragma once
// Model/GGUF initialization, hot/cold expert placement, and state/scratch allocation.

#include "../include/verify_override.hpp"

// ========================================================================
// Init: Load Dense + Auto-Budget KV + Hot/Cold Expert Placement!
// ========================================================================
inline void Qwen4IQEngine::init(
    const std::string& model_path,
    const std::string& ple_gguf_path,
    const std::string& dflash_path,
    const std::string& cvec_path,
    const std::string& exp_prof_path,
    int req_max_seq,
    int req_kv_mode,   // -1=auto, 0=bf16, 1=int8, 2=int4, 3=fp4
    int vram_reserve_mb,
    int force_vram_mb, // >0 to simulate smaller VRAM card (e.g., 12288 for 4070!)
    float cvec_scale
) {
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUDA_CHECK(cudaStreamCreateWithFlags(&exp_copy_stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&uva_pf_stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_stage_done, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_moe_done, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_sh_done, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_uva_pf, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_uva_pf_done, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_pf_h2d_done[0], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_pf_h2d_done[1], cudaEventDisableTiming));
    CUDA_CHECK(cudaStreamCreateWithFlags(&indexer_stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_idx_start, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_idx_done, cudaEventDisableTiming));
    if (const char* e_idx = std::getenv("ZAKO_QSA_INDEXER_STREAM")) {
        use_indexer_stream = (std::atoi(e_idx) != 0);
    }
    // Wave 117: keep use_async_pf_stage enabled for max_slots > 1 (+2.19x multi-slot prefill + idle-slab decode cache!)
    if (const char* e = std::getenv("BW_ASYNC_PF_STAGE")) use_async_pf_stage = (atoi(e) != 0);
    if (const char* e = std::getenv("BW_DYNAMIC_RESIDENCY")) use_dynamic_residency = (atoi(e) != 0);
    if (const char* e = std::getenv("ZAKO_MOE_CLASS_LRU")) use_class_lru = (std::atoi(e) != 0);
    class_lru.init(NUM_LAYERS, NUM_EXPERTS);
    if (const auto verify_T_override = zako::explicit_verify_T(df_verify_T_explicit, df_verify_T)) {
        df_verify_T = *verify_T_override;
    }
    if (const char* e = std::getenv("ZAKO_ADAPTIVE_SPEC")) use_hybridspec_adaptive = (atoi(e) != 0);
    if (const char* e = std::getenv("ZAKO_FUSED_GDN_COMMIT")) use_fused_gdn_commit = (atoi(e) != 0);
    use_gdn_state_bf16 = zako_gdn_state_bf16_enabled();
    if (const char* e = std::getenv("BW_CPU_COLD_MOE")) use_cpu_cold_moe = (atoi(e) != 0);
    if (const char* e = std::getenv("ZAKO_UVA_PREFETCH")) use_uva_prefetch = (atoi(e) != 0);
    size_t host_avail_ram_mb = 0;
    {
        size_t _fb = 0, _tb = 0;
        CUDA_CHECK(cudaMemGetInfo(&_fb, &_tb));
        cudaDeviceProp _prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&_prop, 0));
        const bool _is_integrated = (_prop.integrated != 0);
        size_t _host_ram_mb = 0;
#if defined(_SC_PHYS_PAGES) && defined(_SC_PAGE_SIZE)
        {
            long _pages = sysconf(_SC_PHYS_PAGES);
            long _pgsz  = sysconf(_SC_PAGE_SIZE);
            if (_pages > 0 && _pgsz > 0) {
                _host_ram_mb = (static_cast<size_t>(_pages) * static_cast<size_t>(_pgsz)) >> 20;
            }
        }
#endif
        if (FILE* _mi = fopen("/proc/meminfo", "r")) {
            char _mline[256];
            while (fgets(_mline, sizeof(_mline), _mi)) {
                unsigned long long _kb = 0;
                if (sscanf(_mline, "MemAvailable: %llu kB", &_kb) == 1) {
                    host_avail_ram_mb = static_cast<size_t>(_kb >> 10);
                    break;
                }
            }
            fclose(_mi);
        }
        if (host_avail_ram_mb == 0) host_avail_ram_mb = _host_ram_mb;
        char _hw_err[256] = {};
        const char* _zprof = std::getenv("ZAKO_PROFILE");
        if (!bw_contract::HardwareProfile::validate_hardware(
                _prop.major, _prop.minor, _tb >> 20, _zprof, _hw_err, sizeof(_hw_err),
                _is_integrated, _host_ram_mb)) {
            fprintf(stderr, "ERROR: %s\n", _hw_err);
            std::exit(2);
        }
        hw_profile = bw_contract::HardwareProfile::detect(
            _tb >> 20, _zprof, _prop.major, _prop.minor, _is_integrated, host_avail_ram_mb);
        cpu_cold_threads = hw_profile.max_cpu_threads;
        alloc_ledger.configure_caps(hw_profile.max_vram_cap_mb, hw_profile.max_ram_cap_mb, hw_profile.unified_memory);
        ram_cap_mb = hw_profile.max_ram_cap_mb;
        if (hw_profile.unified_memory) {
            use_async_pf_stage = false;
            kv_in_uva = false;
        }
        printf("[zako] HardwareProfile=%s (sm_%d%d, integrated=%d, VRAM=%zu MiB, host_avail=%zu MiB, unified=%d, caps: <=%d threads, <=%d MiB RAM, <=%d MiB VRAM)\n",
               hw_profile.name, _prop.major, _prop.minor, _is_integrated ? 1 : 0, _tb >> 20, host_avail_ram_mb,
               hw_profile.unified_memory ? 1 : 0, hw_profile.max_cpu_threads,
               hw_profile.max_ram_cap_mb, hw_profile.max_vram_cap_mb);
    }
    {
        const char* _ram_env = std::getenv("ZAKO_RAM_CAP_MB");
        if (!_ram_env || !_ram_env[0]) _ram_env = std::getenv("BW_RAM_CAP_MB");
        if (_ram_env && _ram_env[0]) {
            int req_ram = atoi(_ram_env);
            if (req_ram >= 2048) {
                ram_cap_mb = std::min(req_ram, hw_profile.max_ram_cap_mb);
                alloc_ledger.configure_caps(hw_profile.max_vram_cap_mb, ram_cap_mb, hw_profile.unified_memory);
            }
        }
    }
    constexpr int kHighRamUnifiedCapMb = 49152;
    const bool high_ram_unified = hw_profile.unified_memory &&
                                  host_avail_ram_mb >= static_cast<size_t>(kHighRamUnifiedCapMb) &&
                                  !(std::getenv("ZAKO_RAM_CAP_MB") || std::getenv("BW_RAM_CAP_MB"));
    if (high_ram_unified) {
        ram_cap_mb = std::max(ram_cap_mb, kHighRamUnifiedCapMb);
        alloc_ledger.configure_caps(std::max(hw_profile.max_vram_cap_mb, kHighRamUnifiedCapMb), ram_cap_mb, true);
    }
    ple_on_demand = (ram_cap_mb <= 30000) || (hw_profile.unified_memory && !high_ram_unified);
    embed_on_demand = (ram_cap_mb <= 22000) && !hw_profile.unified_memory;
    if (const char* e = std::getenv("BW_EMBED_ON_DEMAND")) embed_on_demand = (atoi(e) != 0);
    if (const char* e = std::getenv("BW_PLE_ON_DEMAND")) {
        if (ram_cap_mb > 22000 && (!hw_profile.unified_memory || high_ram_unified)) ple_on_demand = (atoi(e) != 0);
    }
    if (high_ram_unified && !ple_on_demand) {
        use_batch_cudagraph = true;
    }
    if (const char* e = std::getenv("BW_STAGE_DECODE_CACHE")) use_stage_decode_cache = (atoi(e) != 0);
    if (const char* e = std::getenv("BW_NVME_OVERLAP")) use_nvme_overlap = (atoi(e) != 0);
    if (const char* e = std::getenv("BW_PROFILE_LAYERS")) profile_layers = atoi(e);
    if (const char* e = std::getenv("BW_PROFILE_ROOFLINE")) profile_roofline = (atoi(e) != 0);
    if (const char* e = std::getenv("BW_TRACE_ROUTES")) {
        if (e[0] && !route_trace_fp) {
            route_trace_fp = fopen(e, "wb");
            if (!route_trace_fp) fprintf(stderr, "[WARN] failed to open BW_TRACE_ROUTES=%s\n", e);
        }
    }
    if (!h_swap_bounce) {
        swap_bounce_cap = 8ULL * 2ULL * 1024ULL * 1024ULL; // 16 MiB batched 8-slot pinned bounce pool
        pinned_alloc(&h_swap_bounce, swap_bounce_cap, cudaHostAllocDefault, "h_swap_bounce");
    }
    if (!ev_cold_backup_done) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_cold_backup_done, cudaEventDisableTiming));
    }
    if (!h_cold_backup_pool && h_exp_uva != nullptr) {
        const size_t backup_mib = bw_contract::expert_backup_mib_from_env();
        if (backup_mib > 0) {
            const size_t stride = 2ULL * 1024ULL * 1024ULL;
            const size_t cap = backup_mib * 1024ULL * 1024ULL;
            if (cudaHostAlloc(&h_cold_backup_pool, cap, cudaHostAllocDefault) == cudaSuccess) {
                cold_backup_pool_cap = cap;
                cold_backup_ring.init(h_cold_backup_pool, cap, stride);
            }
        }
    }
    cpu_cold_threads = std::min(cpu_cold_threads, hw_profile.max_cpu_threads);
    if (const char* e = std::getenv("BW_CPU_THREADS")) { int v = atoi(e); if (v >= 1 && v <= hw_profile.max_cpu_threads) cpu_cold_threads = v; else if (v > hw_profile.max_cpu_threads) cpu_cold_threads = hw_profile.max_cpu_threads; }
    if (const char* e = std::getenv("BW_ADAPTIVE_SPEC")) use_adaptive_spec = (atoi(e) != 0);
    if (const char* e = std::getenv("BW_CONF_SPEC")) use_conf_spec = (atoi(e) != 0);
    if (const char* e = std::getenv("BW_COLD_SCHED_LPT")) cold_sched_policy.enabled = (atoi(e) != 0);
    if (const char* e = std::getenv("BW_DECODE_PLE_OVERLAP")) use_decode_ple_overlap = (atoi(e) != 0);
    if (const char* e = std::getenv("BW_PREFILL_PLE_PIPE"))   use_prefill_ple_pipe   = (atoi(e) != 0);
    if (const char* e = std::getenv("BW_BATCH_GRAPHS"))       use_batch_graphs       = (atoi(e) != 0);
    if (const char* e = std::getenv("ZAKO_BATCH_CUDAGRAPH"))  use_batch_cudagraph    = (atoi(e) != 0);
    if (const char* e = std::getenv("BW_PAGED_KV"))           use_paged_kv           = (atoi(e) != 0);
    if (const char* e = std::getenv("BW_BATCH_GRAPH_CACHE_MAX")) {
        mb_graph_cache_max = std::max(1, std::min(MAX_MB_B, atoi(e)));
    }
    if (const char* e = std::getenv("BW_GPU_COLD_PCT")) { int v = atoi(e); if (v >= 0 && v <= 100) gpu_cold_pct = v; }
    nvme_cold_pct = -1; // auto-compute from ram_cap_mb
    if (const char* e = std::getenv("BW_NVME_COLD_PCT")) { int v = atoi(e); if (v >= 0 && v <= 95) nvme_cold_pct = v; }
    if (gpu_cold_pct < 0) gpu_cold_pct = 0;
    pinned_alloc(&h_cold_topk_ids, LAMQ_CHUNK_B * 8 * sizeof(int), cudaHostAllocMapped, "h_cold_topk_ids");
    CUDA_CHECK(cudaHostGetDevicePointer(&d_cold_topk_ids, h_cold_topk_ids, 0));
    pinned_alloc(&h_cold_topk_w, MAX_BATCH_SLOTS * 8 * sizeof(float), cudaHostAllocMapped, "h_cold_topk_w");
    CUDA_CHECK(cudaHostGetDevicePointer(&d_cold_topk_w, h_cold_topk_w, 0));
    pinned_alloc(&h_cold_x_q8, MAX_BATCH_SLOTS * 64 * sizeof(block_q8_1), cudaHostAllocMapped, "h_cold_x_q8");
    CUDA_CHECK(cudaHostGetDevicePointer(&d_cold_x_q8, h_cold_x_q8, 0));
    pinned_alloc(&h_cold_x_f32, MAX_BATCH_SLOTS * HIDDEN_SIZE * sizeof(float), cudaHostAllocMapped, "h_cold_x_f32");
    CUDA_CHECK(cudaHostGetDevicePointer(&d_cold_x_f32, h_cold_x_f32, 0));
    pinned_alloc(&h_cold_part8, MAX_BATCH_SLOTS * 8 * 2048 * sizeof(float), cudaHostAllocDefault, "h_cold_part8");
    pinned_alloc(&h_cold_packed, MAX_BATCH_SLOTS * 2048 * sizeof(float), cudaHostAllocMapped, "h_cold_packed");
    CUDA_CHECK(cudaHostGetDevicePointer(&d_cold_packed, h_cold_packed, 0));
    pinned_alloc(&h_cold_dst_idx, NUM_LAYERS * MAX_BATCH_SLOTS * 8 * sizeof(int), cudaHostAllocMapped, "h_cold_dst_idx");
    CUDA_CHECK(cudaHostGetDevicePointer(&d_cold_dst_idx, h_cold_dst_idx, 0));
    vram_alloc(&d_batch_slots, 256 * sizeof(int), "d_batch_slots");
    vram_alloc(&d_batch_pos, 256 * sizeof(int), "d_batch_pos");
    vram_alloc(&d_batch_mrope_delta, 256 * sizeof(int), "d_batch_mrope_delta");
    CUDA_CHECK(cudaMemset(d_batch_mrope_delta, 0, 256 * sizeof(int)));
    vram_alloc(&d_batch_kv_base, 256 * sizeof(int), "d_batch_kv_base");
    vram_alloc(&d_batch_slot_ids, MAX_BATCH_SLOTS * sizeof(int), "d_batch_slot_ids");
    vram_alloc(&d_batch_n_acc, MAX_BATCH_SLOTS * sizeof(int), "d_batch_n_acc");
    CUBLAS_CHECK(cublasCreate(&cublas_h));
    CUBLAS_CHECK(cublasSetStream(cublas_h, stream));
    vram_alloc(&d_cublas_ws, 4ULL << 20, "d_cublas_ws");
    CUBLAS_CHECK(cublasSetWorkspace(cublas_h, d_cublas_ws, 4ULL << 20));
    cvec_scale_mult = cvec_scale;

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    gpu_sm_count = prop.multiProcessorCount;
    gpu_sm_major = prop.major;
    use_nvfp4_moe = (gpu_sm_major >= 12) && q4iq::nvfp4_moe_enabled();
    if (use_nvfp4_moe) printf("[zako] ZAKO_NVFP4_MOE=1 active (sm_%d%d)\n", prop.major, prop.minor);
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    double total_gib = (double)total_b / (1024.0 * 1024.0 * 1024.0);
    printf("GPU: %s (sm_%d%d, %d SMs, %.2f GiB VRAM)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount, total_gib);

    Q4IQFile mf;
    mf.open(model_path);
    mf.configure_readahead_from_env();

    // Decide VRAM tier: 24GB+ gets full s8tc_packed + T=64 hybrid + pf_chunk=1024 + Q4_0 DF2 LM-head;
    // 16GB gets s8tc_packed + T=16 + pf_chunk=512; 12GB keeps exact 11.63 GiB footprint!
    size_t eff_total_b = (force_vram_mb > 0) ? ((size_t)force_vram_mb << 20) : total_b;
    if (hw_profile.unified_memory) {
        eff_total_b = std::min(eff_total_b, (size_t)hw_profile.max_vram_cap_mb << 20);
    }
    const uint32_t embed_src_gtype = mf.entry("embed_tokens").ggml_type;
    bool embed_in_uva = hw_profile.unified_memory || (eff_total_b < (20ULL << 30)) || (embed_src_gtype != GGML_TYPE_BF16);
    use_s8tc_packed   = true; // Ampere sm_86: in-place INT8-TC dense weights -> 0-DIFF parity + faster verify!
    if (eff_total_b >= (20ULL << 30))      max_verify_T = (req_max_seq <= 262144) ? 128 : 64;
    else if (eff_total_b >= (14ULL << 30)) max_verify_T = (!lamq_meta_path.empty() ? 128 : 64);
    else if (eff_total_b >= (10ULL << 30)) max_verify_T = (!lamq_meta_path.empty() ? 256 : 64);
    else                                   max_verify_T = 16; // Wave 14B: 6GB sm_86 reclaims +420 MiB scratch for hot experts
    // P0 Adaptive Chunked Prefill sizing: scale pf_chunk from 2048 up to 4096-16384 (32768 via env)
    // when post-model VRAM headroom permits, amortizing weight dequant & MoE reads across 2-4x more
    // tokens on solo prefill (especially GB10 LPDDR5X) while never sacrificing hot expert residency.
    size_t est_model_b = 0;
    for (const auto& kv : mf.map) est_model_b += kv.second.nbytes;
    size_t est_headroom_b = (eff_total_b > est_model_b + (2ULL << 30))
                          ? (eff_total_b - est_model_b - (2ULL << 30)) : 0;
    if (eff_total_b >= (20ULL << 30)) {
        if (req_max_seq <= 262144) {
            if (est_headroom_b >= (12ULL << 30) && gpu_sm_major >= 12)     pf_chunk = 16384;
            else if (est_headroom_b >= (5ULL << 30) && gpu_sm_major >= 12) pf_chunk = 8192;
            else if (est_headroom_b >= (3ULL << 30))                       pf_chunk = 4096;
            else                                                           pf_chunk = 2048;
        } else if (req_max_seq <= 524544) {
            pf_chunk = (est_headroom_b >= (4ULL << 30) && gpu_sm_major >= 12) ? 4096 : 1024;
        } else {
            pf_chunk = 512;
        }
    } else if (eff_total_b >= (14ULL << 30)) {
        pf_chunk = (est_headroom_b >= (3ULL << 30) && gpu_sm_major >= 12) ? 1024 : 512;
    } else if (eff_total_b >= (10ULL << 30)) {
        pf_chunk = 256;
    } else {
        pf_chunk = (!lamq_meta_path.empty() ? 256 : 128);
    }
    if (const char* e = std::getenv("ZAKO_PF_CHUNK")) {
        int v = (atoi(e) / 64) * 64;
        if (v >= 64 && v <= 32768) pf_chunk = v;
    }
    if (const char* e = std::getenv("QWEN4_PF_CHUNK")) {
        int v = (atoi(e) / 64) * 64;
        if (v >= 64 && v <= 32768) pf_chunk = v;
    }
    if (const char* e = std::getenv("QWEN4_MAX_VERIFY_T")) { int v = atoi(e); if (v >= 8 && v <= 256) max_verify_T = v; }
    if (max_slots > max_verify_T) max_verify_T = max_slots;
    if (max_slots > 16 && eff_total_b >= (20ULL << 30) && max_verify_T < 256) max_verify_T = 256;
    bool make_df_lm_q4 = (!dflash_path.empty() && eff_total_b >= (18ULL << 30));

    // 1. Partition dense tensors: raw vs coalesced 16x32 s8tc_packed!
    size_t dense_slab_bytes = 0, s8tc_slab_bytes = 0, max_pack_raw = 0;
    std::vector<std::string> dense_names, pack_names;
    for (const auto& kv : mf.map) {
        const std::string& name = kv.first;
        if (name.find(".moe.blobs") != std::string::npos) continue;
        if (name.find(".moe.meta")  != std::string::npos) continue;
        if (embed_in_uva && name == "embed_tokens") continue;
        const auto& e = kv.second;
        bool can_pack = use_s8tc_packed && gtype_supports_s8tc(e.ggml_type)
                     && e.ndim == 2 && (e.shape[1] % 32 == 0) && e.shape[0] >= 16;
        if (can_pack) {
            pack_names.push_back(name);
            size_t tb = s8tc_tile_bytes_rt(e.ggml_type);
            size_t pb = (size_t)((e.shape[0] + 15) >> 4) * (size_t)(e.shape[1] >> 5) * tb;
            s8tc_slab_bytes += align256(pb);
            if (e.nbytes > max_pack_raw) max_pack_raw = e.nbytes;
        } else {
            dense_names.push_back(name);
            dense_slab_bytes += align256(e.nbytes);
        }
    }
    std::sort(dense_names.begin(), dense_names.end());
    std::sort(pack_names.begin(), pack_names.end());

    double t0 = now_sec();
    vram_alloc(&d_dense_slab, dense_slab_bytes, "d_dense_slab");
    if (s8tc_slab_bytes > 0) vram_alloc(&d_dense_s8tc, s8tc_slab_bytes, "d_dense_s8tc");
    std::unordered_map<std::string, uint8_t*> dev_ptrs;
    std::unordered_map<std::string, bool> is_packed;
    {
        std::vector<uint8_t> hbuf;
        size_t cur = 0;
        for (const auto& name : dense_names) {
            const auto& e = mf.entry(name);
            if (hbuf.size() < e.nbytes) hbuf.resize(e.nbytes);
            mf.read_tensor_host(name, hbuf.data());
            if (name == "ple.conv1d" && e.ggml_type == GGML_TYPE_F16) {
                const size_t n_f16 = e.nbytes / sizeof(uint16_t);
                std::vector<__nv_bfloat16> bf_tmp(n_f16);
                const uint16_t* src16 = reinterpret_cast<const uint16_t*>(hbuf.data());
                for (size_t i = 0; i < n_f16; ++i) {
                    bf_tmp[i] = __float2bfloat16(bw_contract::fp16_bits_to_f32(src16[i]));
                }
                memcpy(hbuf.data(), bf_tmp.data(), e.nbytes);
            }
            CUDA_CHECK(cudaMemcpy(d_dense_slab + cur, hbuf.data(), e.nbytes, cudaMemcpyHostToDevice));
            dev_ptrs[name] = d_dense_slab + cur;
            is_packed[name] = false;
            cur += align256(e.nbytes);
        }
        if (!pack_names.empty()) {
            uint8_t* d_tmp = nullptr;
            vram_alloc(&d_tmp, max_pack_raw, "d_tmp");
            size_t pcur = 0;
            for (const auto& name : pack_names) {
                const auto& e = mf.entry(name);
                if (hbuf.size() < e.nbytes) hbuf.resize(e.nbytes);
                mf.read_tensor_host(name, hbuf.data());
                CUDA_CHECK(cudaMemcpy(d_tmp, hbuf.data(), e.nbytes, cudaMemcpyHostToDevice));
                int N = (int)e.shape[0], K = (int)e.shape[1];
                size_t rb = e.nbytes / (size_t)N;
                int total_w = ((N + 15) >> 4) * (K >> 5);
                #define CALL_RP(GT) k_repack_to_s8tc<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(d_tmp, d_dense_s8tc + pcur, N, K, rb)
                DISPATCH_S8TC_TYPE(e.ggml_type, CALL_RP);
                #undef CALL_RP
                if (make_df_lm_q4 && name == "lm_head") {
                    size_t q4_bytes = (size_t)((N + 15) >> 4) * (size_t)(K >> 5) * sizeof(s8tc_tile_q4_0);
                    vram_alloc(&d_df_lm_q4, q4_bytes, "d_df_lm_q4");
                    #define CALL_Q4LM(GT) k_repack_lmhead_to_df_q4_0<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(d_tmp, reinterpret_cast<s8tc_tile_q4_0*>(d_df_lm_q4), N, K, rb)
                    DISPATCH_S8TC_TYPE(e.ggml_type, CALL_Q4LM);
                    #undef CALL_Q4LM
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));
                dev_ptrs[name] = d_dense_s8tc + pcur;
                is_packed[name] = true;
                size_t pb = (size_t)((N + 15) >> 4) * (size_t)(K >> 5) * s8tc_tile_bytes_rt(e.ggml_type);
                pcur += align256(pb);
            }
            vram_free(d_tmp);
        }
    }
    if (embed_in_uva && embed_on_demand) {
        const auto& e = mf.entry("embed_tokens");
        embed_fd = open(model_path.c_str(), O_RDONLY | O_DIRECT);
        if (embed_fd >= 0) { embed_direct_io = true; }
        else { embed_fd = open(model_path.c_str(), O_RDONLY); embed_direct_io = false; }
        if (embed_fd < 0) { fprintf(stderr, "Failed to open embed model: %s\n", model_path.c_str()); std::exit(1); }
        embed_file_off  = e.offset;
        embed_gtype     = e.ggml_type;
        embed_row_bytes = (e.shape[0] > 0) ? (e.nbytes / (size_t)e.shape[0]) : 0;
        posix_fadvise(embed_fd, (off_t)embed_file_off, (off_t)e.nbytes, POSIX_FADV_DONTNEED);
        emb_cache.assign(EMB_CACHE_SLOTS, EmbCacheEntry{-1, {}});
        size_t pf_pipe_cap = (size_t)std::max(512, pf_chunk);
        pinned_alloc(&h_embed_hyper_tmp, pf_pipe_cap * HC_DIM * sizeof(__nv_bfloat16), cudaHostAllocDefault, "h_embed_hyper_tmp");
        pinned_alloc(&h_embed_hyper_pf_alt, pf_pipe_cap * HC_DIM * sizeof(__nv_bfloat16), cudaHostAllocDefault, "h_embed_hyper_pf_alt");
        pinned_alloc(&h_df_anchor_emb, HIDDEN_SIZE * sizeof(__nv_bfloat16), cudaHostAllocDefault, "h_df_anchor_emb");
        vram_alloc(&d_df_mask7, 7 * HIDDEN_SIZE * sizeof(__nv_bfloat16), "d_df_mask7");
        std::vector<__nv_bfloat16> mrow(HIDDEN_SIZE);
        {
            std::vector<uint8_t> raw(embed_row_bytes);
            ssize_t got = pread_exact(embed_fd, raw.data(), embed_row_bytes, embed_file_off + (uint64_t)DF_MASK_TOKEN_ID * embed_row_bytes, embed_direct_io);
            if (got == (ssize_t)embed_row_bytes) {
                dequant_embed_row_to_bf16(raw.data(), embed_gtype, HIDDEN_SIZE, mrow.data());
            }
            for (int k = 0; k < 7; ++k) {
                CUDA_CHECK(cudaMemcpy(d_df_mask7 + k * HIDDEN_SIZE, mrow.data(), HIDDEN_SIZE * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            }
        }
        d_embed = nullptr;
        printf("  embed_tokens (0.95 GiB BF16) -> on-demand pread() + %.1f MiB hot-token cache (saves 0.93 GiB RAM!)\n",
               (EMB_CACHE_SLOTS * sizeof(EmbCacheEntry)) / 1048576.0);
    } else if (embed_in_uva) {
        const auto& e = mf.entry("embed_tokens");
        if (e.ggml_type == GGML_TYPE_Q8_0 || e.ggml_type == GGML_TYPE_Q5_K || e.ggml_type == GGML_TYPE_IQ4_NL || e.ggml_type == GGML_TYPE_F16) {
            size_t n_rows = (size_t)e.shape[0];
            size_t row_cols = (size_t)e.shape[1];
            size_t row_src_b = (n_rows > 0) ? (e.nbytes / n_rows) : 0;
            size_t bf16_bytes = n_rows * row_cols * sizeof(__nv_bfloat16);
            std::vector<uint8_t> raw_all(e.nbytes);
            mf.read_tensor_host("embed_tokens", raw_all.data());
            pinned_alloc(&h_embed_uva, bf16_bytes, cudaHostAllocMapped, "h_embed_uva");
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(h_embed_uva);
            for (size_t r = 0; r < n_rows; ++r) {
                dequant_embed_row_to_bf16(raw_all.data() + r * row_src_b, e.ggml_type, (int)row_cols, dst + r * row_cols);
            }
            void* dev_p = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&dev_p, h_embed_uva, 0));
            d_embed = reinterpret_cast<const __nv_bfloat16*>(dev_p);
            printf("  embed_tokens (gtype=%u -> %.2f GiB BF16) -> zero-copy UVA pinned RAM (saves VRAM!)\n", e.ggml_type, bf16_bytes / 1073741824.0);
        } else {
            pinned_alloc(&h_embed_uva, e.nbytes, cudaHostAllocMapped, "h_embed_uva");
            mf.read_tensor_host("embed_tokens", h_embed_uva);
            void* dev_p = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&dev_p, h_embed_uva, 0));
            d_embed = reinterpret_cast<const __nv_bfloat16*>(dev_p);
            printf("  embed_tokens (%.2f GiB) -> zero-copy UVA pinned RAM (saves VRAM!)\n", e.nbytes / 1073741824.0);
        }
    } else {
        d_embed = reinterpret_cast<const __nv_bfloat16*>(dev_ptrs["embed_tokens"]);
    }

    auto get_mat = [&](const std::string& name) -> GMat {
        const auto& e = mf.entry(name);
        GMat m;
        m.ptr = dev_ptrs.at(name);
        m.gtype = e.ggml_type;
        m.N = (int)e.shape[0];
        m.K = (e.ndim >= 2) ? (int)e.shape[1] : 1;
        m.nbytes = e.nbytes;
        m.row_bytes = (m.N > 0) ? (e.nbytes / (size_t)m.N) : 0;
        m.is_s8tc = is_packed[name];
        return m;
    };
    auto get_f32 = [&](const std::string& name) -> const float* {
        return reinterpret_cast<const float*>(dev_ptrs.at(name));
    };

    w_lm_head     = get_mat("lm_head");
    w_out_hc_norm = get_f32("output_hc.norm");
    w_out_hc_down = get_mat("output_hc.down");
    w_out_hc_up   = get_mat("output_hc.up");
    d_ple_mult    = reinterpret_cast<const int64_t*>(dev_ptrs.at("ple.multipliers"));
    d_ple_offs    = reinterpret_cast<const int64_t*>(dev_ptrs.at("ple.offsets"));
    d_ple_vsz     = reinterpret_cast<const int64_t*>(dev_ptrs.at("ple.vocab_sizes"));
    CUDA_CHECK(cudaMemcpy(h_ple_mult, d_ple_mult, 3 * sizeof(int64_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ple_offs, d_ple_offs, 16 * sizeof(int64_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ple_vsz,  d_ple_vsz,  16 * sizeof(int64_t), cudaMemcpyDeviceToHost));
    w_ple_key     = get_mat("ple.key_proj");
    w_ple_val     = get_mat("ple.value_proj");
    w_ple_nk      = get_f32("ple.norm_key");
    w_ple_nq      = get_f32("ple.norm_query");
    w_ple_nc      = get_f32("ple.norm_conv");
    w_ple_conv    = reinterpret_cast<const __nv_bfloat16*>(dev_ptrs.at("ple.conv1d"));

    size_t total_exp_bytes = 0;
    for (int l = 0; l < NUM_LAYERS; ++l) {
        auto& lw = layers[l];
        std::string lp = "L" + std::to_string(l) + ".";
        lw.ahc_norm     = get_f32(lp + "ahc.norm");
        lw.ahc_down_inj = get_mat(lp + "ahc.down_inj");
        lw.ahc_up       = get_mat(lp + "ahc.up");
        lw.mhc_norm     = get_f32(lp + "mhc.norm");
        lw.mhc_down_inj = get_mat(lp + "mhc.down_inj");
        lw.mhc_up       = get_mat(lp + "mhc.up");
        if (l % 4 != 3) {
            lw.gdn_qkvz    = get_mat(lp + "gdn.qkvz");
            lw.gdn_ba      = get_mat(lp + "gdn.ba");
            lw.gdn_conv    = get_f32(lp + "gdn.conv");
            lw.gdn_neg_A   = get_f32(lp + "gdn.neg_A");
            lw.gdn_dt_bias = get_f32(lp + "gdn.dt_bias");
            lw.gdn_norm    = get_f32(lp + "gdn.norm");
            lw.gdn_out     = get_mat(lp + "gdn.out");
        } else {
            lw.attn_q      = get_mat(lp + "attn.q");
            lw.attn_k      = get_mat(lp + "attn.k");
            lw.attn_v      = get_mat(lp + "attn.v");
            lw.attn_q_norm = get_f32(lp + "attn.q_norm");
            lw.attn_k_norm = get_f32(lp + "attn.k_norm");
            lw.attn_o      = get_mat(lp + "attn.o");
            lw.attn_idx_qk = get_mat(lp + "attn.idx_qk");
            lw.attn_idx_qn = get_f32(lp + "attn.idx_qn");
            lw.attn_idx_kn = get_f32(lp + "attn.idx_kn");
        }
        lw.moe_router  = get_mat(lp + "moe.router");
        lw.moe_sh_gate = get_f32(lp + "moe.sh_gate");
        lw.moe_sh_g    = get_mat(lp + "moe.sh_g");
        lw.moe_sh_u    = get_mat(lp + "moe.sh_u");
        lw.moe_sh_d    = get_mat(lp + "moe.sh_d");

        const auto& me = mf.entry(lp + "moe.meta");
        const size_t n_meta = me.nbytes / sizeof(int64_t);
        std::vector<int64_t> meta(n_meta, 0);
        mf.read_tensor_host(lp + "moe.meta", meta.data());
        MoeLayerMeta parsed{};
        if (!parse_moe_layer_meta(meta.data(), n_meta, parsed)) {
            fprintf(stderr, "[FATAL] Layer %d invalid moe.meta length=%zu\n", l, n_meta);
            std::exit(1);
        }
        if (parsed.gu.is_split() && !is_supported_split_gu_pair(parsed.gu.gate_type, parsed.gu.up_type)) {
            fprintf(stderr, "[FATAL] Layer %d unsupported split MoE gate/up types: g_type=%u u_type=%u\n",
                    l, parsed.gu.gate_type, parsed.gu.up_type);
            std::exit(1);
        }
        lw.moe_gu       = parsed.gu;
        lw.gu_type      = parsed.gu.gate_type;
        lw.dn_type      = parsed.dn_type;
        lw.gu_row_bytes = parsed.gu.gate_row_bytes;
        lw.dn_row_bytes = parsed.dn_row_bytes;
        lw.up_off       = parsed.gu.up_off;
        lw.dn_off       = parsed.dn_off;
        lw.blob_bytes   = parsed.blob_bytes;
        total_exp_bytes += lw.blob_bytes * NUM_EXPERTS;
    }
    printf("Loaded dense weights (%.2f GiB raw + %.2f GiB s8tc_packed%s) in %.2fs\n",
           dense_slab_bytes / 1073741824.0, s8tc_slab_bytes / 1073741824.0,
           d_df_lm_q4 ? " + 0.27 GiB DF2-Q4 LM" : "", now_sec() - t0);

    // 2. Load DFlash2 (compact Q4_0/Q8_0 ~165 MiB VRAM, repacked IN-PLACE to s8tc_packed + 0-VRAM UVA codebooks!)
    if (!dflash_path.empty()) {
        Q4IQFile df;
        df.open(dflash_path);
        df.configure_readahead_from_env();
        size_t df_gpu_bytes = 0, df_max_raw = 0;
        std::vector<std::string> df_gpu_names;
        for (const auto& kv : df.map) {
            if (kv.first == "sel.pred_cb" || kv.first == "sel.succ_cb") continue;
            df_gpu_names.push_back(kv.first);
            const auto& e = kv.second;
            bool can_p = (e.ggml_type == GGML_TYPE_Q4_0 || e.ggml_type == GGML_TYPE_Q8_0)
                       && e.ndim == 2 && (e.shape[0] % 16 == 0) && (e.shape[1] % 32 == 0);
            size_t bsz = can_p ? ((size_t)(e.shape[0] >> 4) * (size_t)(e.shape[1] >> 5) * s8tc_tile_bytes_rt(e.ggml_type)) : e.nbytes;
            df_gpu_bytes += align256(bsz);
            if (can_p && e.nbytes > df_max_raw) df_max_raw = e.nbytes;
        }
        std::sort(df_gpu_names.begin(), df_gpu_names.end());
        vram_alloc(&d_df_slab, df_gpu_bytes, "d_df_slab");
        uint8_t* d_df_tmp = nullptr;
        if (df_max_raw > 0) vram_alloc(&d_df_tmp, df_max_raw, "d_df_tmp");
        std::unordered_map<std::string, uint8_t*> df_ptrs;
        std::unordered_map<std::string, bool> df_packed;
        std::vector<uint8_t> hbuf;
        size_t cur = 0;
        for (const auto& name : df_gpu_names) {
            const auto& e = df.entry(name);
            if (hbuf.size() < e.nbytes) hbuf.resize(e.nbytes);
            df.read_tensor_host(name, hbuf.data());
            bool can_p = (e.ggml_type == GGML_TYPE_Q4_0 || e.ggml_type == GGML_TYPE_Q8_0)
                       && e.ndim == 2 && (e.shape[0] % 16 == 0) && (e.shape[1] % 32 == 0);
            if (can_p) {
                CUDA_CHECK(cudaMemcpy(d_df_tmp, hbuf.data(), e.nbytes, cudaMemcpyHostToDevice));
                int N = (int)e.shape[0], K = (int)e.shape[1];
                size_t rb = e.nbytes / (size_t)N;
                int total_w = (N >> 4) * (K >> 5);
                if (e.ggml_type == GGML_TYPE_Q4_0) k_repack_to_s8tc<GGML_TYPE_Q4_0><<<(total_w + 3) / 4, 128, 0, stream>>>(d_df_tmp, d_df_slab + cur, N, K, rb);
                else                               k_repack_to_s8tc<GGML_TYPE_Q8_0><<<(total_w + 3) / 4, 128, 0, stream>>>(d_df_tmp, d_df_slab + cur, N, K, rb);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                df_ptrs[name] = d_df_slab + cur;
                df_packed[name] = true;
                cur += align256((size_t)(N >> 4) * (size_t)(K >> 5) * s8tc_tile_bytes_rt(e.ggml_type));
            } else {
                CUDA_CHECK(cudaMemcpy(d_df_slab + cur, hbuf.data(), e.nbytes, cudaMemcpyHostToDevice));
                df_ptrs[name] = d_df_slab + cur;
                df_packed[name] = false;
                cur += align256(e.nbytes);
            }
        }
        if (d_df_tmp) vram_free(d_df_tmp);
        // pred_cb + succ_cb in zero-copy UVA pinned RAM (0 MiB VRAM!)
        const auto& ep = df.entry("sel.pred_cb");
        const auto& es = df.entry("sel.succ_cb");
        size_t cb_tot = align256(ep.nbytes) + align256(es.nbytes);
        pinned_alloc(&h_df_cb_uva, cb_tot, cudaHostAllocMapped, "h_df_cb_uva");
        df.read_tensor_host("sel.pred_cb", h_df_cb_uva);
        df.read_tensor_host("sel.succ_cb", h_df_cb_uva + align256(ep.nbytes));
        void* dev_cb = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&dev_cb, h_df_cb_uva, 0));
        d_df_pred_cb = reinterpret_cast<const __nv_bfloat16*>(dev_cb);
        d_df_succ_cb = reinterpret_cast<const __nv_bfloat16*>(reinterpret_cast<uint8_t*>(dev_cb) + align256(ep.nbytes));

        auto df_mat = [&](const std::string& name) -> GMat {
            const auto& e = df.entry(name);
            GMat m; m.ptr = df_ptrs.at(name); m.gtype = e.ggml_type;
            m.N = (int)e.shape[0]; m.K = (e.ndim >= 2) ? (int)e.shape[1] : 1;
            m.nbytes = e.nbytes; m.row_bytes = e.nbytes / (size_t)m.N;
            m.is_s8tc = df_packed[name];
            return m;
        };
        df_fc        = df_mat("fc");
        df_hnorm     = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at("hidden_norm"));
        df_norm      = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at("norm"));
        df_sel_hproj = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at("sel.hproj"));
        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            std::string dp = "D" + std::to_string(l) + ".";
            auto& dl = df_layers[l];
            dl.in_norm    = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "in_norm"));
            dl.post_norm  = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "post_norm"));
            dl.q_norm     = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "q_norm"));
            dl.k_norm     = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "k_norm"));
            dl.qkv        = df_mat(dp + "qkv");
            dl.o          = df_mat(dp + "o");
            dl.gu         = df_mat(dp + "gu");
            dl.dn         = df_mat(dp + "dn");
            dl.aconv_base = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "aconv.base"));
            dl.aconv_proj = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "aconv.proj"));
            dl.mconv_base = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "mconv.base"));
            dl.mconv_proj = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "mconv.proj"));
        }
        df.close();
        has_dflash = true;
        printf("Loaded DFlash2 drafter (%.1f MiB VRAM + 0-VRAM UVA codebooks)\n", df_gpu_bytes / 1048576.0);
    }

    // 3. Load optional Control Vector (--cvec)
    if (!cvec_path.empty()) {
        Q4IQFile cf;
        cf.open(cvec_path);
        cf.configure_readahead_from_env();
        std::vector<float> dirs(NUM_LAYERS * HIDDEN_SIZE);
        cf.read_tensor_host("cvec.dirs", dirs.data());
        cf.read_tensor_host("cvec.scales", h_cvec_scales);
        vram_alloc(&d_cvec_dirs, dirs.size() * sizeof(float), "d_cvec_dirs");
        CUDA_CHECK(cudaMemcpy(d_cvec_dirs, dirs.data(), dirs.size() * sizeof(float), cudaMemcpyHostToDevice));
        cf.close();
        has_cvec = true;
        printf("Loaded refusal control vector (%s, scale=%.2f)\n", cvec_path.c_str(), cvec_scale_mult);
    }

    // 4. PLE table (IQ4_NL or Q5_1): on-demand O_DIRECT pread() + hot-row cache (~0 GiB RAM!)
    {
        double tp = now_sec();
        uint64_t ple_bytes = 0;
        uint32_t ple_gtype = bw_contract::PleCodec::TYPE_IQ4_NL;
        uint64_t ple_off = find_gguf_first_tensor_offset(ple_gguf_path, ple_bytes, &ple_gtype);
        ple_codec = bw_contract::PleCodec::from_ggml_type(ple_gtype);
        if (!ple_codec.is_valid()) {
            fprintf(stderr, "Unsupported PLE tensor GGML type %u in %s (expected IQ4_NL=20 or Q5_1=7)\n",
                    ple_gtype, ple_gguf_path.c_str());
            std::exit(1);
        }
        if (!ple_on_demand && ple_codec.gtype != bw_contract::PleCodec::TYPE_IQ4_NL) {
            ple_on_demand = true; // Q5_1 streams on-demand via O_DIRECT
        }
        ple_file_off = ple_off;
        ple_file_bytes = ple_bytes;
        if (ple_on_demand) {
            ple_fd = open(ple_gguf_path.c_str(), O_RDONLY | O_DIRECT);
            if (ple_fd >= 0) { ple_direct_io = true; }
            else { ple_fd = open(ple_gguf_path.c_str(), O_RDONLY); ple_direct_io = false; }
            if (ple_fd < 0) { fprintf(stderr, "Failed to open PLE GGUF: %s\n", ple_gguf_path.c_str()); std::exit(1); }
            posix_fadvise(ple_fd, (off_t)ple_off, (off_t)ple_bytes, POSIX_FADV_DONTNEED);
            ple_cache.assign(PLE_CACHE_SLOTS, PleCacheEntry{-1, {}});
            size_t ple_pipe_cap = (size_t)std::max(512, pf_chunk);
            pinned_alloc(&h_ple_tok_tmp, ple_pipe_cap * sizeof(int64_t), cudaHostAllocDefault, "h_ple_tok_tmp");
            pinned_alloc(&h_ple_slots_tmp, ple_pipe_cap * sizeof(int), cudaHostAllocDefault, "h_ple_slots_tmp");
            pinned_alloc(&h_ple_prev_tmp, 64 * 2 * sizeof(int64_t), cudaHostAllocDefault, "h_ple_prev_tmp");
            pinned_alloc(&h_ple_emb_tmp, ple_pipe_cap * PLE_IN_DIM * sizeof(__nv_bfloat16), cudaHostAllocDefault, "h_ple_emb_tmp");
            pinned_alloc(&h_ple_emb_pf_alt, ple_pipe_cap * PLE_IN_DIM * sizeof(__nv_bfloat16), cudaHostAllocDefault, "h_ple_emb_pf_alt");
            d_ple_tbl = nullptr;
            printf("PLE %s table (%.2f GiB, %zu B/row) -> on-demand %s + %.1f MiB hot-row cache (BW_RAM_CAP_MB=%d, ~0 GiB RAM!)\n",
                   ple_codec.type_name(), ple_bytes / 1073741824.0, ple_codec.row_bytes,
                   ple_direct_io ? "O_DIRECT" : "pread()",
                   (PLE_CACHE_SLOTS * sizeof(PleCacheEntry)) / 1048576.0, ram_cap_mb);
        } else {
            pinned_alloc(&h_ple_uva, ple_bytes, cudaHostAllocMapped, "h_ple_uva");
            int pfd = open(ple_gguf_path.c_str(), O_RDONLY);
            if (pfd < 0) { fprintf(stderr, "Failed to open PLE GGUF: %s\n", ple_gguf_path.c_str()); std::exit(1); }
#if defined(__linux__)
            posix_fadvise(pfd, (off_t)ple_off, (off_t)ple_bytes, POSIX_FADV_SEQUENTIAL);
#endif
            const size_t n_thr = std::min<size_t>(std::max(1, cpu_cold_threads), 8);
            const size_t stripe = std::max<size_t>(64ULL << 20, (ple_bytes + n_thr - 1) / n_thr);
            std::atomic<bool> io_fail{false};
            std::vector<std::thread> readers;
            readers.reserve(n_thr);
            for (size_t t = 0; t < n_thr; ++t) {
                const size_t beg = t * stripe;
                if (beg >= ple_bytes) break;
                const size_t len = std::min(stripe, ple_bytes - beg);
                readers.emplace_back([&, beg, len]() {
                    size_t done = 0;
                    while (done < len) {
                        const size_t ask = std::min<size_t>(len - done, 64ULL << 20);
                        ssize_t got = pread(pfd, h_ple_uva + beg + done, ask, (off_t)(ple_off + beg + done));
                        if (got <= 0) { io_fail.store(true); return; }
                        done += (size_t)got;
                    }
                });
            }
            for (auto& th : readers) th.join();
            if (io_fail.load()) { fprintf(stderr, "Short PLE pread\n"); std::exit(1); }
#if defined(__linux__)
            posix_fadvise(pfd, (off_t)ple_off, (off_t)ple_bytes, POSIX_FADV_DONTNEED);
#endif
            close(pfd);
            void* dev_p = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&dev_p, h_ple_uva, 0));
            d_ple_tbl = reinterpret_cast<const block_iq4_nl*>(dev_p);
            printf("Loaded PLE IQ4_NL table (%.2f GiB) into zero-copy UVA RAM in %.2fs\n",
                   ple_bytes / 1073741824.0, now_sec() - tp);
        }
    }

    // 5. Auto-select highest-precision KV mode & allocate states + KV + scratch!
    max_seq = req_max_seq;
    max_groups = (max_seq + 3) / 4;
    if (req_kv_mode >= 0) {
        kv_mode = req_kv_mode;
    } else if (hw_profile.unified_memory) {
        // GB10 30 GiB unified memory: default INT8 KV (2.66 GiB @ 256K)
        kv_mode = (max_seq <= 524544) ? 1 : 2;
    } else {
        // Auto: pick BF16 <= 64K if >=20GB, else INT8 if fits with 100% experts (or <=128K on 12GB), else INT4!
        if (eff_total_b >= (20ULL << 30)) {
            if (max_seq <= 65536) kv_mode = 0;
            else if (max_seq <= 524544) kv_mode = 1;
            else kv_mode = 2;
        } else if (eff_total_b >= (10ULL << 30)) {
            kv_mode = (max_seq <= 131072) ? 1 : 2;
        } else {
            kv_mode = 2; // INT4 KV on <=6 GiB Ampere GPU (~0.68 GiB @ 131K)
        }
    }
    {
        size_t kv_row_b = (kv_mode == 0) ? (2ULL * 256ULL * sizeof(__nv_bfloat16))
                        : (kv_mode == 1) ? (2ULL * 256ULL * sizeof(int8_t))
                        : (kv_mode == 4) ? (2ULL * 132ULL)
                        : (kv_mode == 5) ? (2ULL * 100ULL)
                                         : (2ULL * 128ULL * sizeof(uint8_t));
        size_t sc_row_b = (kv_mode == 0 || kv_mode == 4 || kv_mode == 5) ? 0ULL : (2ULL * 8ULL * sizeof(half));
        size_t total_kv_b = (size_t)NUM_QSA_LAYERS * 2ULL * (size_t)max_seq * (kv_row_b + sc_row_b);
        kv_in_uva = (!hw_profile.unified_memory) && (eff_total_b < (10ULL << 30)) && (total_kv_b >= (512ULL << 20));
        if (!hw_profile.unified_memory) {
            if (const char* e = std::getenv("ZAKO_KV_UVA")) kv_in_uva = (atoi(e) != 0);
        }
        if (kv_in_uva) {
            const char* km = (kv_mode == 0) ? "BF16" : (kv_mode == 1 ? "INT8" : (kv_mode == 3 ? "FP4" : (kv_mode == 4 ? "TURBO4" : (kv_mode == 5 ? "TURBO3" : "INT4"))));
            printf("  KV cache (%s, max_seq=%d, %.1f MiB) -> zero-copy pinned UVA RAM (frees %.1f MiB VRAM for hot experts!)\n",
                   km, max_seq, total_kv_b / 1048576.0, total_kv_b / 1048576.0);
        }
    }
    allocate_states_and_scratch(!disable_wy && (eff_total_b >= (14ULL << 30) || !lamq_meta_path.empty()));

    // 6. Auto-Resident Expert Placement (100% VRAM on 3090/4090/16GB/5090; Hot-VRAM + UVA RAM on 12GB 4070!)
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    // On unified-memory GPUs (GB10), cudaMemGetInfo free_b excludes reclaimable Linux page cache,
    // artificially starving expert placement right after reading model weights from disk.
    // Use MemAvailable from /proc/meminfo when larger so cap_avail (30 GiB contract) governs placement.
    size_t eff_free_b = free_b;
    if (hw_profile.unified_memory) {
        if (FILE* mf = fopen("/proc/meminfo", "r")) {
            char mline[256];
            while (fgets(mline, sizeof(mline), mf)) {
                unsigned long long kb = 0;
                if (sscanf(mline, "MemAvailable: %llu kB", &kb) == 1) {
                    size_t avail_b = (size_t)kb * 1024ULL;
                    if (avail_b > eff_free_b) eff_free_b = avail_b;
                    break;
                }
            }
            fclose(mf);
        }
    }
    size_t dense_cache_cap = eff_total_b;
    size_t avail_for_exp = 0;
    size_t res_b = (size_t)vram_reserve_mb << 20;
    if (force_vram_mb > 0) {
        size_t used_now = hw_profile.unified_memory ? alloc_ledger.combined_bytes() : (total_b - eff_free_b);
        size_t cap_b = (size_t)force_vram_mb << 20;
        dense_cache_cap = std::min(dense_cache_cap, cap_b);
        avail_for_exp = (cap_b > used_now + res_b) ? (cap_b - used_now - res_b) : 0;
    } else {
        avail_for_exp = (eff_free_b > res_b) ? (eff_free_b - res_b) : 0;
    }
    {
        int hard_vcap_mb = hw_profile.unified_memory
            ? std::max(hw_profile.default_vram_mb, std::max(hw_profile.max_vram_cap_mb, ram_cap_mb) - 1024)
            : hw_profile.default_vram_mb;
        const bool allow_overcap = (std::getenv("ZAKO_ALLOW_OVERCAP_VRAM") && atoi(std::getenv("ZAKO_ALLOW_OVERCAP_VRAM")) != 0);
        const int phys_max_mb = (int)(total_b >> 20) - std::max(256, vram_reserve_mb);
        const int upper_cap_mb = allow_overcap ? std::max(hw_profile.max_vram_cap_mb, phys_max_mb) : hw_profile.max_vram_cap_mb;
        if (vram_budget_mb >= 1024) {
            int clamped = std::min(vram_budget_mb, upper_cap_mb);
            if (clamped != vram_budget_mb) {
                printf("[zako] Clamping --vram-budget %d -> %d MiB (profile=%s cap; set ZAKO_ALLOW_OVERCAP_VRAM=1 to exceed)\n",
                       vram_budget_mb, clamped, hw_profile.name);
            } else {
                printf("[zako] Using --vram-budget=%d MiB (profile=%s)\n", clamped, hw_profile.name);
            }
            hard_vcap_mb = clamped;
            if (allow_overcap && clamped > hw_profile.max_vram_cap_mb) {
                alloc_ledger.configure_caps(clamped, ram_cap_mb, hw_profile.unified_memory);
            }
        }
        if (const char* e = std::getenv("BW_VRAM_CAP_MB")) {
            int req_v = atoi(e);
            if (req_v >= 1024) hard_vcap_mb = std::min(req_v, upper_cap_mb);
        }
        size_t cap_b = (size_t)hard_vcap_mb << 20;
        dense_cache_cap = std::min(dense_cache_cap, cap_b);
        // On unified memory (GB10), measure our own combined allocations rather than system-wide used RAM.
        size_t used_now = hw_profile.unified_memory ? alloc_ledger.combined_bytes() : (total_b - free_b);
        // Reserve 256 MiB (200 MiB on 6GB sm_86 when max_verify_T<=16 skips T=32..256 CUDA graphs) so NVML peak VRAM <= 5050 MiB!
        size_t vram_pad = (eff_total_b < (10ULL << 30) && max_verify_T <= 16) ? (200ULL << 20) : (256ULL << 20);
        size_t cap_avail = (cap_b > used_now + vram_pad) ? (cap_b - used_now - vram_pad) : 0;
        if (cap_avail < avail_for_exp) avail_for_exp = cap_avail;
        // Keep use_async_pf_stage=true on discrete GPUs; disabled on unified-memory GB10.
    }

    // Native LAMQ metadata & switchable router loading
    if (!lamq_experts_path.empty() && !lamq_meta_path.empty()) {
        FILE* fm = fopen(lamq_meta_path.c_str(), "rb");
        if (!fm) { fprintf(stderr, "[FATAL] Failed to open --lamq-meta %s\n", lamq_meta_path.c_str()); exit(1); }
        lamq::LamqMetaHeader lhdr{};
        if (fread(&lhdr, sizeof(lhdr), 1, fm) != 1 || lhdr.magic != lamq::LAMQ_META_MAGIC) {
            fprintf(stderr, "[FATAL] Invalid LAMQ meta header in %s\n", lamq_meta_path.c_str()); exit(1);
        }
        h_lamq_lut3.resize(lamq::LUT_SIZE);
        h_lamq_lut4.resize(lamq::LUT_SIZE);
        h_lamq_gu_s_in.resize((size_t)NUM_LAYERS * HIDDEN_SIZE);
        h_lamq_ram_mask.resize((size_t)NUM_LAYERS * NUM_EXPERTS);
        h_lamq_entries.resize((size_t)NUM_LAYERS * NUM_EXPERTS);
        auto must_fread = [&](void* dst, size_t elem_sz, size_t count, const char* what) {
            if (fread(dst, elem_sz, count, fm) != count) {
                fprintf(stderr, "[FATAL] Truncated LAMQ meta (%s) in %s\n", what, lamq_meta_path.c_str());
                fclose(fm);
                exit(1);
            }
        };
        must_fread(h_lamq_lut3.data(), sizeof(float), lamq::LUT_SIZE, "lut3");
        must_fread(h_lamq_lut4.data(), sizeof(float), lamq::LUT_SIZE, "lut4");
        must_fread(h_lamq_gu_s_in.data(), sizeof(float), h_lamq_gu_s_in.size(), "gu_s_in");
        must_fread(h_lamq_ram_mask.data(), 1, h_lamq_ram_mask.size(), "ram_mask");

        int mode_idx = 2; // default sweetspot
        if      (lamq_router_mode == "stock")     mode_idx = 0;
        else if (lamq_router_mode == "balanced")  mode_idx = 1;
        else if (lamq_router_mode == "sweetspot") mode_idx = 2;
        else if (lamq_router_mode == "turbo")     mode_idx = 3;
        else fprintf(stderr, "[WARN] Unknown --router-mode %s, defaulting to sweetspot\n", lamq_router_mode.c_str());

        size_t router_mode_bytes = (size_t)NUM_LAYERS * NUM_EXPERTS * HIDDEN_SIZE * sizeof(float);
        std::vector<float> sel_router((size_t)NUM_EXPERTS * HIDDEN_SIZE);
        long router_start = ftell(fm);
        fseek(fm, router_start + (long)(mode_idx * router_mode_bytes), SEEK_SET);
        for (int l = 0; l < NUM_LAYERS; ++l) {
            must_fread(sel_router.data(), sizeof(float), sel_router.size(), "router");
            auto& rw = layers[l].moe_router;
            if (rw.gtype == GGML_TYPE_F32) {
                CUDA_CHECK(cudaMemcpy((void*)rw.ptr, sel_router.data(), sel_router.size() * sizeof(float), cudaMemcpyHostToDevice));
            } else if (rw.gtype == GGML_TYPE_BF16) {
                std::vector<__nv_bfloat16> tmp_bf16(sel_router.size());
                for (size_t i = 0; i < sel_router.size(); ++i) tmp_bf16[i] = __float2bfloat16(sel_router[i]);
                CUDA_CHECK(cudaMemcpy((void*)rw.ptr, tmp_bf16.data(), tmp_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            } else {
                fprintf(stderr, "[FATAL] Unsupported moe_router gtype=%d for LAMQ router override\n", rw.gtype);
                exit(1);
            }
        }
        fseek(fm, router_start + (long)(4 * router_mode_bytes), SEEK_SET);
        must_fread(h_lamq_entries.data(), sizeof(lamq::LamqExpEntry), h_lamq_entries.size(), "entries");
        fclose(fm);

        lamq_max_blob_bytes = 0;
        int n_hot_mask = 0;
        for (size_t i = 0; i < h_lamq_entries.size(); ++i) {
            lamq_max_blob_bytes = std::max(lamq_max_blob_bytes, align256((size_t)h_lamq_entries[i].nbytes));
            if (h_lamq_ram_mask[i]) n_hot_mask++;
        }
        vram_alloc(&d_lamq_lut3, lamq::LUT_SIZE * sizeof(float), "d_lamq_lut3");
        vram_alloc(&d_lamq_lut4, lamq::LUT_SIZE * sizeof(float), "d_lamq_lut4");
        vram_alloc(&d_lamq_gu_s_in, h_lamq_gu_s_in.size() * sizeof(float), "d_lamq_gu_s_in");
        CUDA_CHECK(cudaMemcpy(d_lamq_lut3,    h_lamq_lut3.data(),    lamq::LUT_SIZE * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lamq_lut4,    h_lamq_lut4.data(),    lamq::LUT_SIZE * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lamq_gu_s_in, h_lamq_gu_s_in.data(), h_lamq_gu_s_in.size() * sizeof(float), cudaMemcpyHostToDevice));
        // Wave 11: d_lamq_xr_gu, d_lamq_xr_dn, d_lamq_dn_y, d_lamq_gu_y all live inside d_phase_arena (0 extra VRAM!)
        d_lamq_dn_y = d_moe_part8;
        d_lamq_gu_y = d_moe_part8;
        vram_alloc(&d_lamq_grp_eids, 512 * sizeof(int), "d_lamq_grp_eids");
        vram_alloc(&d_lamq_grp_counts, 512 * sizeof(int), "d_lamq_grp_counts");
        vram_alloc(&d_lamq_grp_slots, 512 * 128 * sizeof(int), "d_lamq_grp_slots");
        vram_alloc(&d_lamq_num_groups, sizeof(int), "d_lamq_num_groups");
        use_lamq = true;
        if (!std::getenv("BW_GPU_COLD_PCT")) gpu_cold_pct = 100;
        // Re-account exact VRAM used by LAMQ LUTs/group buffers (xr_gu/xr_dn/dn_y/gu_y already in d_phase_arena!)
        size_t lamq_extra = (512 * 130) * sizeof(int) + (1ULL << 20);
        avail_for_exp = (avail_for_exp > lamq_extra) ? (avail_for_exp - lamq_extra) : 0;
        printf("Native LAMQ active: router=%s (idx=%d) | ram_mask hot=%d/10240 | max_blob=%.2f MiB\n",
               lamq_router_mode.c_str(), mode_idx, n_hot_mask, lamq_max_blob_bytes / 1048576.0);
    }

    // Build priority order of (layer, expert)
    std::vector<std::pair<int, int>> order;
    order.reserve(NUM_LAYERS * NUM_EXPERTS);
    bool loaded_prof = false;
    std::vector<uint32_t> prof_cnts;
    std::string resolved_prof = exp_prof_path;
    if (resolved_prof.empty() && !(std::getenv("ZAKO_NO_AUTO_PROFILE") && atoi(std::getenv("ZAKO_NO_AUTO_PROFILE")) != 0)) {
        const char* cands[] = {
            "engines/zako/profiles/expert_profile_q4ep.bin",
            "profiles/expert_profile_q4ep.bin",
        };
        for (const char* cp : cands) {
            if (access(cp, R_OK) == 0) { resolved_prof = cp; break; }
        }
    }
    if (!resolved_prof.empty()) {
        FILE* ef = fopen(resolved_prof.c_str(), "rb");
        if (ef) {
            uint32_t magic = 0;
            if (fread(&magic, 4, 1, ef) == 1 && magic == 0x50453451u) { // "Q4EP"
                prof_cnts.resize(NUM_LAYERS * NUM_EXPERTS);
                if (fread(prof_cnts.data(), 4, prof_cnts.size(), ef) == prof_cnts.size()) {
                    loaded_prof = true;
                } else {
                    prof_cnts.clear();
                }
            }
            fclose(ef);
        }
    }
    if (use_lamq) {
        // Wave 5: Keep LAMQ calibrated ram_mask hot experts FIRST (off NVMe!), ranked by Q4EP frequency
        // so the hottest 1038 fill VRAM and the hottest non-ram_mask experts fill UVA instead of NVMe!
        if (loaded_prof) {
            std::vector<std::pair<int, int>> hot_v, cold_v;
            for (int e = 0; e < NUM_EXPERTS; ++e)
                for (int l = 0; l < NUM_LAYERS; ++l) {
                    if (h_lamq_ram_mask[(size_t)l * NUM_EXPERTS + e]) hot_v.push_back({l, e});
                    else cold_v.push_back({l, e});
                }
            auto cmp = [&](const std::pair<int, int>& a, const std::pair<int, int>& b) {
                return prof_cnts[(size_t)a.first * NUM_EXPERTS + a.second] >
                       prof_cnts[(size_t)b.first * NUM_EXPERTS + b.second];
            };
            std::stable_sort(hot_v.begin(), hot_v.end(), cmp);
            std::stable_sort(cold_v.begin(), cold_v.end(), cmp);
            order.insert(order.end(), hot_v.begin(), hot_v.end());
            order.insert(order.end(), cold_v.begin(), cold_v.end());
        } else {
            for (int e = 0; e < NUM_EXPERTS; ++e)
                for (int l = 0; l < NUM_LAYERS; ++l)
                    if (h_lamq_ram_mask[(size_t)l * NUM_EXPERTS + e]) order.push_back({l, e});
            for (int e = 0; e < NUM_EXPERTS; ++e)
                for (int l = 0; l < NUM_LAYERS; ++l)
                    if (!h_lamq_ram_mask[(size_t)l * NUM_EXPERTS + e]) order.push_back({l, e});
        }
    } else if (loaded_prof) {
        std::vector<std::pair<uint32_t, int>> ranked;
        ranked.reserve(prof_cnts.size());
        for (int idx = 0; idx < NUM_LAYERS * NUM_EXPERTS; ++idx) {
            ranked.push_back({prof_cnts[idx], idx});
        }
        std::stable_sort(ranked.begin(), ranked.end(),
            [](const auto& a, const auto& b){ return a.first > b.first; });
        for (const auto& r : ranked) order.push_back({r.second / NUM_EXPERTS, r.second % NUM_EXPERTS});
    } else {
        for (int e = 0; e < NUM_EXPERTS; ++e)
            for (int l = 0; l < NUM_LAYERS; ++l)
                order.push_back({l, e});
    }

    // Check if all experts fit; if not and use_async_pf_stage is on, reserve staging slab for 1 layer's cold experts!
    size_t total_exp_bytes_all = 0;
    for (int l = 0; l < NUM_LAYERS; ++l)
        for (int e = 0; e < NUM_EXPERTS; ++e)
            total_exp_bytes_all += align256(exp_blob_bytes(l, e));
    if (use_lamq) use_async_pf_stage = false;
    size_t stage_res_bytes = use_lamq ? 0ULL : (436ULL << 20);
    size_t stage_reserve = (use_async_pf_stage && total_exp_bytes_all > avail_for_exp) ? stage_res_bytes : 0;
    size_t eff_avail_exp = (avail_for_exp > stage_reserve) ? (avail_for_exp - stage_reserve) : avail_for_exp;

    // Partition experts into Tier-1 VRAM (<5 GiB), Tier-3 DDR5 UVA (<10 GiB RAM), and Tier-4 NVMe O_DIRECT
    std::vector<bool> in_vram(NUM_LAYERS * NUM_EXPERTS, false);
    std::vector<bool> is_nvme_all(NUM_LAYERS * NUM_EXPERTS, false);
    size_t vram_exp_bytes = 0, uva_exp_bytes = 0;
    vram_experts = 0;
    int total_exp_all = (int)order.size();
    size_t max_b_est = use_lamq ? lamq_max_blob_bytes : 0;
    if (!use_lamq) for (int l = 0; l < NUM_LAYERS; ++l) max_b_est = std::max(max_b_est, align256(layers[l].blob_bytes));
    size_t nvme_slot_est = (max_b_est + 4095ULL) & ~4095ULL;
    size_t nvme_cache_est = NVME_EXP_SLOTS * nvme_slot_est;
    size_t cur_rss_bytes = 0;
    if (FILE* sf = fopen("/proc/self/status", "r")) {
        char line[256];
        while (fgets(line, sizeof(line), sf)) {
            if (strncmp(line, "VmRSS:", 6) == 0) { cur_rss_bytes = (size_t)atoll(line + 6) * 1024ULL; break; }
        }
        fclose(sf);
    }
    size_t ram_cap_bytes = (size_t)ram_cap_mb << 20;
    // Reserve current RSS + NVMe aligned cache + 480 MiB runtime/CUDA host headroom so total RSS stays strictly < ram_cap_mb.
    // On unified memory (GB10), avoid double-counting unified VRAM+RAM against the single 30 GiB cap.
    size_t ram_pad = use_lamq ? (832ULL << 20) : (640ULL << 20);
    size_t base_host_bytes = hw_profile.unified_memory
        ? std::max(cur_rss_bytes, alloc_ledger.combined_bytes())
        : cur_rss_bytes;
    size_t non_vram_exp_need = (total_exp_bytes_all > eff_avail_exp) ? (total_exp_bytes_all - eff_avail_exp) : 0;
    size_t fit_without_nvme_need = hw_profile.unified_memory ? total_exp_bytes_all : non_vram_exp_need;
    bool need_nvme = (nvme_cold_pct > 0) ||
                     (base_host_bytes + ram_pad + fit_without_nvme_need > ram_cap_bytes);
    size_t host_reserve_bytes = base_host_bytes + (need_nvme ? nvme_cache_est : 0ULL) + ram_pad;
    size_t uva_budget_bytes = (ram_cap_bytes > host_reserve_bytes) ? (ram_cap_bytes - host_reserve_bytes) : 0;
    // Only layers with an active decode-time NVMe fetch path (LAMQ GPU NVMe or pure Q4_K CPU cold-MoE)
    // may spill to Tier-4 NVMe; placing non-Q4_K experts on Tier-4 leaves d_exp_ptrs[e]=nullptr during
    // GPU decode, causing silent expert dropout and corrupted token output.
    auto layer_supports_nvme_decode = [&](int l) -> bool {
        if (use_lamq) return true;
        return use_cpu_cold_moe && layers[l].is_pure_q4k_moe();
    };
    int nvme_quota = 0;
    int nvme_blocked_non_q4k = 0;
    int forced_nvme_start = (nvme_cold_pct >= 0) ? (total_exp_all - (total_exp_all * nvme_cold_pct) / 100) : total_exp_all;
    int ord_idx = 0;
    for (const auto& le : order) {
        size_t bsz = align256(exp_blob_bytes(le.first, le.second));
        const bool want_nvme = (nvme_cold_pct >= 0 && ord_idx >= forced_nvme_start) ||
                               (hw_profile.unified_memory
                                    ? (vram_exp_bytes + uva_exp_bytes + bsz > uva_budget_bytes)
                                    : (uva_exp_bytes + bsz > uva_budget_bytes));
        if (vram_exp_bytes + bsz <= eff_avail_exp) {
            in_vram[le.first * 256 + le.second] = true;
            vram_exp_bytes += bsz;
            vram_experts++;
        } else if (want_nvme && layer_supports_nvme_decode(le.first)) {
            is_nvme_all[le.first * 256 + le.second] = true;
            nvme_quota++;
        } else {
            if (want_nvme && !layer_supports_nvme_decode(le.first)) nvme_blocked_non_q4k++;
            uva_exp_bytes += bsz;
        }
        ord_idx++;
    }
    if (nvme_blocked_non_q4k > 0) {
        const size_t need_pinned_mb = ((alloc_ledger.pinned_bytes + uva_exp_bytes) >> 20) + 128ULL;
        const size_t safe_host_mb = (host_avail_ram_mb > 2048ULL) ? (host_avail_ram_mb - 2048ULL) : host_avail_ram_mb;
        if (!hw_profile.unified_memory && need_pinned_mb > (size_t)ram_cap_mb) {
            if (need_pinned_mb <= safe_host_mb) {
                fprintf(stderr,
                        "[zako] WARN: %d non-Q4_K experts cannot spill to Tier-4 NVMe (no decode-time NVMe path for non-Q4_K); "
                        "raising pinned RAM cap %d -> %zu MiB (host_avail=%zu MiB) to keep them in UVA RAM and avoid NULL-pointer corruption.\n",
                        nvme_blocked_non_q4k, ram_cap_mb, need_pinned_mb, host_avail_ram_mb);
                ram_cap_mb = static_cast<int>(need_pinned_mb);
                alloc_ledger.configure_caps(hw_profile.max_vram_cap_mb, ram_cap_mb, hw_profile.unified_memory);
            } else {
                fprintf(stderr,
                        "[FATAL] %d non-Q4_K experts require %zu MiB pinned UVA RAM (exceeds safe host RAM %zu MiB) "
                        "and cannot spill to Tier-4 NVMe without silent NULL-pointer corruption.\n",
                        nvme_blocked_non_q4k, need_pinned_mb, safe_host_mb);
                std::exit(2);
            }
        }
    }
    printf("Dynamic RAM budget: cap=%d MiB | cur_rss=%.1f MiB | nvme_cache=%.1f MiB | uva_exp=%.1f MiB | vram_exp=%.1f MiB (%d) | nvme_exp=%d/%d\n",
           ram_cap_mb, cur_rss_bytes / 1048576.0, nvme_cache_est / 1048576.0,
           uva_exp_bytes / 1048576.0, vram_exp_bytes / 1048576.0, vram_experts, nvme_quota, total_exp_all);
    if (nvme_quota > 0) {
        const std::string& dio_path = use_lamq ? lamq_experts_path : model_path;
        exp_direct_fd = open(dio_path.c_str(), O_RDONLY | O_DIRECT);
        exp_direct_io = (exp_direct_fd >= 0);
        if (!exp_direct_io) exp_direct_fd = open(dio_path.c_str(), O_RDONLY);
        size_t max_b = max_b_est;
        nvme_slot_bytes = (max_b + 4095ULL) & ~4095ULL;
        nvme_exp_slots.assign(NVME_EXP_SLOTS, NvmeExpSlot{-1, -1});
        if (use_lamq) {
            pinned_alloc(&nvme_exp_data, NVME_EXP_SLOTS * nvme_slot_bytes, cudaHostAllocMapped, "nvme_exp_data");
            void* ndp = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&ndp, nvme_exp_data, 0));
            d_nvme_exp_data_dev = reinterpret_cast<uint8_t*>(ndp);
        } else {
            nvme_exp_data = reinterpret_cast<uint8_t*>(aligned_alloc(4096, NVME_EXP_SLOTS * nvme_slot_bytes));
        }
        nvme_dio_cap = nvme_slot_bytes + 8192;
        nvme_dio_tmp = reinterpret_cast<uint8_t*>(aligned_alloc(4096, nvme_dio_cap));
        printf("Tier-4 NVMe cold experts: %d/%d (%s, %.1f MiB cache)\n",
               nvme_quota, total_exp_all, exp_direct_io ? "O_DIRECT" : "pread",
               (NVME_EXP_SLOTS * nvme_slot_bytes) / 1048576.0);
    }

    // Compute max cold slab size across layers
    size_t max_layer_cold = 0;
    for (int l = 0; l < NUM_LAYERS; ++l) {
        size_t lc = 0;
        for (int e = 0; e < NUM_EXPERTS; ++e) if (!in_vram[l * 256 + e]) lc += align256(exp_blob_bytes(l, e));
        if (lc > max_layer_cold) max_layer_cold = lc;
    }
    if (uva_exp_bytes == 0) use_async_pf_stage = false;

    double te = now_sec();
    if (vram_exp_bytes > 0) vram_alloc(&d_exp_vram, vram_exp_bytes, "d_exp_vram");
    if (uva_exp_bytes > 0) {
        pinned_alloc(&h_exp_uva, uva_exp_bytes, cudaHostAllocMapped, "h_exp_uva");
        void* dp = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&dp, h_exp_uva, 0));
        d_exp_uva_dev = reinterpret_cast<uint8_t*>(dp);
        if (use_async_pf_stage && max_layer_cold > 0) {
            vram_alloc(&d_exp_stage, max_layer_cold, "d_exp_stage");
            exp_stage_cap = max_layer_cold;
            printf("Allocated async H2D prefill expert staging slab: %.1f MiB\n", max_layer_cold / 1048576.0);
        }
    }

    size_t v_cur = 0, u_cur = 0;
    std::vector<uint8_t> layer_buf;
    FILE* f_lamq_exp = use_lamq ? fopen(lamq_experts_path.c_str(), "rb") : nullptr;
    if (use_lamq && !f_lamq_exp) { fprintf(stderr, "[FATAL] Failed to open --lamq-experts %s\n", lamq_experts_path.c_str()); exit(1); }
    for (int l = 0; l < NUM_LAYERS; ++l) {
        if (!use_lamq) {
            std::string bname = "L" + std::to_string(l) + ".moe.blobs";
            const auto& e_ent = mf.entry(bname);
            layers[l].exp_file_off = e_ent.offset;
            if (layer_buf.size() < e_ent.nbytes) layer_buf.resize(e_ent.nbytes);
            mf.read_tensor_host(bname, layer_buf.data());
        } else {
            if (layer_buf.size() < lamq_max_blob_bytes) layer_buf.resize(lamq_max_blob_bytes);
        }
        layers[l].cold_uva_off = u_cur;
        size_t local_cold = 0;
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            size_t bsz = exp_blob_bytes(l, e);
            size_t bsz_a = align256(bsz);
            const uint8_t* src = nullptr;
            layers[l].in_vram[e] = in_vram[l * 256 + e];
            layers[l].is_nvme[e] = is_nvme_all[l * 256 + e];
            if (!layers[l].is_nvme[e]) {
                if (use_lamq) {
                    const auto& le = h_lamq_entries[(size_t)l * NUM_EXPERTS + e];
                    fseeko(f_lamq_exp, (off_t)le.file_off, SEEK_SET);
                    if (fread(layer_buf.data(), 1, bsz, f_lamq_exp) != bsz) {
                        fprintf(stderr, "[FATAL] Short read lamq_experts.bin l=%d e=%d\n", l, e); exit(1);
                    }
                    src = layer_buf.data();
                } else {
                    src = layer_buf.data() + (size_t)e * bsz;
                }
            }
            if (in_vram[l * 256 + e]) {
                CUDA_CHECK(cudaMemcpyAsync(d_exp_vram + v_cur, src, bsz, cudaMemcpyHostToDevice, stream));
                layers[l].h_ptrs[e] = d_exp_vram + v_cur;
                layers[l].h_ptrs_staged[e] = d_exp_vram + v_cur;
                v_cur += bsz_a;
            } else if (!layers[l].is_nvme[e]) {
                memcpy(h_exp_uva + u_cur, src, bsz);
                layers[l].h_ptrs[e] = d_exp_uva_dev + u_cur;
                layers[l].h_ptrs_staged[e] = (d_exp_stage != nullptr) ? (d_exp_stage + local_cold) : (d_exp_uva_dev + u_cur);
                u_cur += bsz_a;
                local_cold += bsz_a;
            } else {
                layers[l].h_ptrs[e] = nullptr;
                layers[l].h_ptrs_staged[e] = nullptr;
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        layers[l].cold_bytes = local_cold;
        size_t nvme_off_cur = local_cold;
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            if (layers[l].is_nvme[e]) {
                size_t bsz_a = align256(exp_blob_bytes(l, e));
                layers[l].nvme_stage_off[e] = nvme_off_cur;
                layers[l].h_ptrs_staged[e] = (d_exp_stage != nullptr) ? (d_exp_stage + nvme_off_cur) : nullptr;
                nvme_off_cur += bsz_a;
            }
        }
        vram_alloc(&layers[l].d_exp_ptrs, NUM_EXPERTS * sizeof(uint8_t*), "layers[l].d_exp_ptrs");
        CUDA_CHECK(cudaMemcpy(layers[l].d_exp_ptrs, layers[l].h_ptrs.data(), NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        vram_alloc(&layers[l].d_exp_ptrs_staged, NUM_EXPERTS * sizeof(uint8_t*), "layers[l].d_exp_ptrs_staged");
        CUDA_CHECK(cudaMemcpy(layers[l].d_exp_ptrs_staged, layers[l].h_ptrs_staged.data(), NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        std::array<const uint8_t*, NUM_EXPERTS> gpu_only{};
        int cold_seen = 0, cold_total = 0;
        for (int e = 0; e < NUM_EXPERTS; ++e) if (!layers[l].in_vram[e] && !layers[l].is_nvme[e]) cold_total++;
        int gpu_uva_quota = (cold_total * gpu_cold_pct) / 100;
        // Assign warmest cold experts (by profile order) to GPU PCIe+L2 Tier 2, rest to CPU AVX-VNNI Tier 3!
        std::array<bool, NUM_EXPERTS> is_gpu_uva{};
        if (gpu_uva_quota > 0) {
            for (const auto& le : order) {
                if (le.first == l && !layers[l].in_vram[le.second] && !layers[l].is_nvme[le.second]) {
                    if (cold_seen < gpu_uva_quota) is_gpu_uva[le.second] = true;
                    cold_seen++;
                }
            }
        }
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            if (layers[l].in_vram[e] || is_gpu_uva[e]) {
                gpu_only[e] = layers[l].h_ptrs[e];
                layers[l].h_cold_host_ptrs[e] = nullptr;
            } else if (!layers[l].is_nvme[e]) {
                gpu_only[e] = nullptr;
                layers[l].h_cold_host_ptrs[e] = h_exp_uva + (size_t)(layers[l].h_ptrs[e] - d_exp_uva_dev);
            } else {
                gpu_only[e] = nullptr;
                layers[l].h_cold_host_ptrs[e] = nullptr; // loaded on demand via Tier-4 NVMe O_DIRECT
            }
        }
        layers[l].h_ptrs_gpu_only = gpu_only;
        if (use_lamq) {
            if (!h_lamq_ptrs_pinned) pinned_alloc(&h_lamq_ptrs_pinned, (size_t)NUM_LAYERS * NUM_EXPERTS * sizeof(uint8_t*), cudaHostAllocDefault, "h_lamq_ptrs_pinned");
            if (!h_lamq_miss_ptrs_pinned) {
                pinned_alloc(&h_lamq_miss_ptrs_pinned, (size_t)NUM_LAYERS * NUM_EXPERTS * sizeof(uint8_t*), cudaHostAllocDefault, "h_lamq_miss_ptrs_pinned");
                memset(h_lamq_miss_ptrs_pinned, 0, (size_t)NUM_LAYERS * NUM_EXPERTS * sizeof(uint8_t*));
                vram_alloc(&d_lamq_miss_ptrs, NUM_EXPERTS * sizeof(uint8_t*), "d_lamq_miss_ptrs");
                CUDA_CHECK(cudaMemset(d_lamq_miss_ptrs, 0, NUM_EXPERTS * sizeof(uint8_t*)));
            }
            memcpy(h_lamq_ptrs_pinned + (size_t)l * NUM_EXPERTS, gpu_only.data(), NUM_EXPERTS * sizeof(uint8_t*));
        }
        vram_alloc(&layers[l].d_exp_ptrs_gpu_only, NUM_EXPERTS * sizeof(uint8_t*), "layers[l].d_exp_ptrs_gpu_only");
        CUDA_CHECK(cudaMemcpy(layers[l].d_exp_ptrs_gpu_only, gpu_only.data(), NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        layers[l].h_uva_mask.fill(0u);
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            if (!layers[l].in_vram[e] && !layers[l].is_nvme[e]) {
                layers[l].h_uva_mask[e >> 5] |= (1u << (e & 31));
            }
        }
        vram_alloc(&layers[l].d_uva_mask, 8 * sizeof(uint32_t), "layers[l].d_uva_mask");
        CUDA_CHECK(cudaMemcpy(layers[l].d_uva_mask, layers[l].h_uva_mask.data(), 8 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    if (vram_experts >= total_experts || h_exp_uva == nullptr) use_uva_prefetch = false;
    expert_init_order = order;
    layer_buf.clear();
    layer_buf.shrink_to_fit();
    if (f_lamq_exp) fclose(f_lamq_exp);
    mf.close();
    malloc_trim(0);

    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    const char* kv_str = (kv_mode == 0) ? "BF16" : (kv_mode == 1 ? "INT8" : (kv_mode == 3 ? "FP4" : (kv_mode == 4 ? "TURBO4" : (kv_mode == 5 ? "TURBO3" : "INT4"))));
    printf("Experts resident: %d/%d (%.1f%% VRAM = %.2f GiB, UVA RAM = %.2f GiB, profile=%s) loaded in %.2fs\n",
           vram_experts, total_experts, 100.0 * vram_experts / total_experts,
           vram_exp_bytes / 1073741824.0, uva_exp_bytes / 1073741824.0,
           loaded_prof ? (use_lamq ? "ram_mask+q4ep" : "yes") : "round-robin", now_sec() - te);
    {
        double rss_mib = 0.0;
        FILE* sf = fopen("/proc/self/status", "r");
        if (sf) {
            char line[256];
            while (fgets(line, sizeof(line), sf)) {
                if (strncmp(line, "VmRSS:", 6) == 0) {
                    long kb = 0;
                    if (sscanf(line + 6, "%ld", &kb) == 1) rss_mib = kb / 1024.0;
                    break;
                }
            }
            fclose(sf);
        }
        printf("Ready! max_seq=%d (%s KV%s, QSA-Top2048 INT8-TC) | VRAM used: %.2f / %.2f GiB (%.2f GiB free) | Host RSS: %.2f / %.2f GiB cap\n",
               max_seq, kv_str, kv_in_uva ? "-UVA" : "", (total_b - free_b) / 1073741824.0, total_b / 1073741824.0, free_b / 1073741824.0,
               rss_mib / 1024.0, ram_cap_mb / 1024.0);
        alloc_ledger.print_summary(stdout);
    }

    // P0 Blackwell cuBLASLt FP8 E4M3 Prefill GEMM setup + static weight scale precomputation
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    {
        bool want_fp8 = (gpu_sm_major >= 12) && (d_pf_A_f16 != nullptr) && (d_pf_W_bf16 != nullptr);
        if (const char* e = std::getenv("ZAKO_APX_FORCE")) {
            if (bw_contract::contains_ci(e, "bf16")) want_fp8 = false;
            else if (bw_contract::contains_ci(e, "fp8") && gpu_sm_major >= 9) want_fp8 = true;
        }
        if (const char* e = std::getenv("ZAKO_CORE_FP8_PREFILL")) {
            want_fp8 = (atoi(e) != 0) && (gpu_sm_major >= 9) && (d_pf_A_f16 != nullptr) && (d_pf_W_bf16 != nullptr);
        }
        if (want_fp8 && cublasLtCreate(&cublas_lt) == CUBLAS_STATUS_SUCCESS) {
            lt_ws_bytes = 16ULL << 20;
            vram_alloc(&d_lt_ws, lt_ws_bytes, "d_lt_ws");
            vram_alloc(&d_fp8_w_scale, sizeof(float), "d_fp8_w_scale");
            vram_alloc(&d_fp8_x_scale, sizeof(float), "d_fp8_x_scale");
            vram_alloc(&d_fp8_w_amax_u32, sizeof(uint32_t), "d_fp8_w_amax_u32");
            vram_alloc(&d_fp8_x_amax_u32, sizeof(uint32_t), "d_fp8_x_amax_u32");
            if (cublasLtMatmulDescCreate(&lt_fp8_op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
                cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
                cublasLtMatmulDescSetAttribute(lt_fp8_op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
                cublasLtMatmulDescSetAttribute(lt_fp8_op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
                cublasLtMatmulDescSetAttribute(lt_fp8_op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_fp8_w_scale, sizeof(d_fp8_w_scale));
                cublasLtMatmulDescSetAttribute(lt_fp8_op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_fp8_x_scale, sizeof(d_fp8_x_scale));
                apx_fp8_prefill = true;

                // Precompute static per-tensor FP8 weight scales once at init() so prefill dequant is single-pass!
                std::vector<GMat*> fp8_mats;
                fp8_mats.reserve(NUM_LAYERS * 10 + 4);
                auto reg_mat = [&](GMat& m) {
                    if (m.ptr != nullptr && (m.N & 15) == 0 && (m.K & 15) == 0 &&
                        (m.is_s8tc || m.gtype == GGML_TYPE_BF16)) {
                        fp8_mats.push_back(&m);
                    }
                };
                if (w_ple_key.ptr) reg_mat(w_ple_key);
                if (w_ple_val.ptr) reg_mat(w_ple_val);
                for (int l = 0; l < NUM_LAYERS; ++l) {
                    auto& lw = layers[l];
                    reg_mat(lw.ahc_up);
                    reg_mat(lw.mhc_up);
                    if (l % 4 != 3) {
                        reg_mat(lw.gdn_qkvz);
                        reg_mat(lw.gdn_out);
                    } else {
                        reg_mat(lw.attn_q);
                        reg_mat(lw.attn_k);
                        reg_mat(lw.attn_v);
                        reg_mat(lw.attn_o);
                        reg_mat(lw.attn_idx_qk);
                    }
                }
                const size_t dense_count = fp8_mats.size();
                for (int l = 0; l < NUM_LAYERS; ++l) {
                    auto& lw = layers[l];
                    reg_mat(lw.moe_sh_g);
                    reg_mat(lw.moe_sh_u);
                    reg_mat(lw.moe_sh_d);
                }
                if (!fp8_mats.empty()) {
                    uint32_t* d_all_amax = nullptr;
                    vram_alloc(&d_all_amax, fp8_mats.size() * sizeof(uint32_t), "d_fp8_init_amax");
                    CUDA_CHECK(cudaMemsetAsync(d_all_amax, 0, fp8_mats.size() * sizeof(uint32_t), stream));
                    for (size_t i = 0; i < fp8_mats.size(); ++i) {
                        const GMat& m = *fp8_mats[i];
                        if (m.is_s8tc) {
                            int n_tiles = (m.N + 15) >> 4;
                            int total_w = n_tiles * (m.K >> 5);
                            int blk = std::min(512, (total_w + 3) / 4);
                            #define CALL_AMAX_S8(GT) k_s8tc_amax_reduce<GT><<<blk, 128, 0, stream>>>(m.ptr, d_all_amax + i, m.N, m.K)
                            DISPATCH_S8TC_TYPE(m.gtype, CALL_AMAX_S8);
                            #undef CALL_AMAX_S8
                        } else if (m.gtype == GGML_TYPE_BF16) {
                            int64_t ne = (int64_t)m.N * m.K;
                            int blk = (int)std::min<int64_t>(256, ((ne >> 3) + 255) / 256 + 1);
                            k_bf16_amax_reduce<<<blk, 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(m.ptr), d_all_amax + i, ne);
                        }
                    }
                    std::vector<uint32_t> h_amax(fp8_mats.size(), 0u);
                    CUDA_CHECK(cudaMemcpyAsync(h_amax.data(), d_all_amax, fp8_mats.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    for (size_t i = 0; i < fp8_mats.size(); ++i) {
                        float amax = 0.0f;
                        memcpy(&amax, &h_amax[i], sizeof(float));
                        fp8_mats[i]->fp8_scale = std::max(amax * (1.0f / 448.0f), 1e-12f);
                    }
                    vram_free(d_all_amax);
                }
                const size_t requested = fp8_weight_cache::requested_bytes(std::getenv("ZAKO_FP8_WEIGHT_CACHE_MIB"));
                if (requested) {
                    namespace cache = fp8_weight_cache;
                    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
                    const bool unified = alloc_ledger.unified_memory;
                    const size_t used = unified ? alloc_ledger.combined_bytes() : total_b - free_b;
                    const size_t ledger_free = unified
                        ? cache::remaining(alloc_ledger.unified_cap_bytes, used)
                        : cache::remaining(alloc_ledger.vram_cap_bytes, alloc_ledger.vram_bytes);
                    const size_t limit = cache::budget(requested, free_b, res_b,
                        cache::remaining(dense_cache_cap, used), ledger_free);
                    size_t bytes = 0;
                    std::vector<const GMat*> selected;
                    for (size_t i = 0; i < dense_count; ++i) {
                        const GMat& m = *fp8_mats[i];
                        size_t cost = cache::select_bytes(m.N, m.K, m.is_s8tc, m.fp8_scale, limit - bytes);
                        if (!cost) continue;
                        selected.push_back(&m);
                        bytes += cost;
                    }
                    const char* tag = "d_fp8_weight_cache";
                    if (bytes && alloc_ledger.check_before_alloc(bytes, true, tag)) {
                        uint8_t* slab = nullptr;
                        cudaError_t status = cudaMalloc(&slab, bytes);
                        if (status == cudaSuccess) {
                            alloc_ledger.record_alloc(slab, bytes, true, tag);
                            d_fp8_weight_cache = slab;
                            // N*K is a multiple of 256. Keep scales at the end to preserve Lt alignment.
                            float* scale = reinterpret_cast<float*>(slab + bytes - selected.size() * sizeof(float));
                            for (const GMat* m : selected) {
                                convert_fp8_weight(*m, slab, scale);
                                fp8_weights.emplace(m, CachedWeight{*m, slab, scale});
                                slab += size_t(m->N) * m->K;
                                ++scale;
                            }
                            CUDA_CHECK(cudaStreamSynchronize(stream));
                        } else if (status == cudaErrorMemoryAllocation) {
                            (void)cudaGetLastError();
                            fprintf(stderr, "[zako] FP8 weight cache allocation failed, using scratch\n");
                        } else {
                            CUDA_CHECK(status);
                        }
                    }
                    printf("[zako] FP8 weight cache: %zu/%zu dense matrices, %zu bytes used (budget %zu, requested %zu)\n",
                           fp8_weights.size(), dense_count, d_fp8_weight_cache ? bytes : 0, limit, requested);
                }
                printf("  Blackwell FP8-E4M3 cuBLASLt prefill enabled (%zu dense matrices pre-scaled, pf_chunk=%d, 16 MiB Lt WS)\n",
                       fp8_mats.size(), pf_chunk);
            }
        }
    }
#endif

    // Warm up cuBLAS BF16-TC + FP16-TC + Blackwell FP8-TC kernels during init() so cold prefill pays ZERO JIT overhead!
    {
        float al = 1.0f, be = 0.0f;
        half al16 = __float2half(1.0f), be16 = __float2half(0.0f);
        int wb = pf_chunk;
        CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, 264, wb, 8192, &al,
            d_pf_W_bf16, CUDA_R_16BF, 8192, d_normed, CUDA_R_16BF, 8192, &be,
            d_hc_down_inj_f32, CUDA_R_32F, 264, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, 12288, wb, 2048, &al,
            d_pf_W_bf16, CUDA_R_16BF, 2048, d_mixed, CUDA_R_16BF, 2048, &be,
            d_gdn_qkvz, CUDA_R_16BF, 12288, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        if (d_pf_A_f16 != nullptr) {
            CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, 12288, wb, 2048, &al16,
                d_pf_W_bf16, CUDA_R_16F, 2048, d_pf_A_f16, CUDA_R_16F, 2048, &be16,
                d_gdn_qkvz, CUDA_R_16F, 12288, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        if (apx_fp8_prefill && layers[0].gdn_qkvz.ptr != nullptr) {
            (void)matmul_fp8_lt_blackwell(layers[0].gdn_qkvz, d_mixed, d_gdn_qkvz, wb, false, false);
            if (layers[0].gdn_out.ptr != nullptr) {
                (void)matmul_fp8_lt_blackwell(layers[0].gdn_out, d_gdn_core, d_block_out, wb, false, false);
            }
            if (NUM_LAYERS > 3 && layers[3].attn_q.ptr != nullptr) {
                (void)matmul_fp8_lt_blackwell(layers[3].attn_q, d_mixed, d_q_raw, wb, false, false);
            }
            fp8_x_valid = false;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    reset_state();
    capture_graphs();
}

inline void Qwen4IQEngine::allocate_states_and_scratch(bool enable_wy) {
    max_slots = std::max(1, std::min(MAX_BATCH_SLOTS, max_slots));
    max_parked_slots = std::max(0, std::min(48, max_parked_slots));
    total_slots = std::min(64, max_slots + max_parked_slots);
    slot_scheduler.init(max_slots, max_parked_slots);
    slot_kv_reserved_pages.assign((size_t)total_slots, 0);
    slot_max_seq = (max_slots > 1 && !use_paged_kv) ? ((max_seq / max_slots) & ~15) : max_seq;
    kv_num_pages = max_seq / KV_PAGE_TOKENS;
    // Zero-extra-VRAM multi-slot policy: on unified-memory GPUs (e.g. GB10) or when
    // ZAKO_ZERO_EXTRA_VRAM=1 (override with ZAKO_ZERO_EXTRA_VRAM=0), keep per-slot
    // state buffers in zero-copy mapped pinned UVA memory so max_slots > 1 adds 0 B VRAM
    // while preserving lockstep batched GDN/PLE decode kernels.
    bool zero_extra_slot_vram = (max_slots > 1) && hw_profile.unified_memory;
    if (const char* e = std::getenv("ZAKO_ZERO_EXTRA_VRAM")) {
        zero_extra_slot_vram = (max_slots > 1) && (atoi(e) != 0);
    }
    auto alloc_slot_buf = [&](auto* d_ptr_out, size_t bytes, const char* tag) {
        if (zero_extra_slot_vram) {
            void* h_ptr = nullptr;
            void* dev_ptr = nullptr;
            pinned_alloc(&h_ptr, bytes, cudaHostAllocMapped, tag);
            CUDA_CHECK(cudaHostGetDevicePointer(&dev_ptr, h_ptr, 0));
            *d_ptr_out = reinterpret_cast<std::remove_reference_t<decltype(*d_ptr_out)>>(dev_ptr);
        } else {
            vram_alloc(d_ptr_out, bytes, tag);
        }
    };
    alloc_slot_buf(&d_ple_prev_all, (size_t)max_slots * 2 * sizeof(int64_t), "d_ple_prev_all");
    alloc_slot_buf(&d_ple_conv_state_all, (size_t)max_slots * 9 * HC_DIM * sizeof(__nv_bfloat16), "d_ple_conv_state_all");
    d_ple_prev = d_ple_prev_all;
    d_ple_conv_state = d_ple_conv_state_all;
    for (int i = 0; i < 30; ++i) {
        alloc_slot_buf(&d_gdn_state_all[i], (size_t)max_slots * 32ULL * 128ULL * 128ULL * sizeof(float), "d_gdn_state_all[i]");
        alloc_slot_buf(&d_gdn_conv_state_all[i], (size_t)max_slots * 3ULL * GDN_QKV_DIM * sizeof(float), "d_gdn_conv_state_all[i]");
        d_gdn_state[i] = d_gdn_state_all[i];
        d_gdn_conv_state[i] = d_gdn_conv_state_all[i];
        vram_alloc(&d_gdn_preconv[i], (size_t)max_verify_T * GDN_QKV_DIM * sizeof(__nv_bfloat16), "d_gdn_preconv[i]");
        vram_alloc(&d_gdn_ba_save[i], (size_t)max_verify_T * 64 * sizeof(float), "d_gdn_ba_save[i]");
        // Wave 11: d_gdn_qkvz_save eliminated (-180 MiB VRAM at T=256!); commit replays from d_gdn_preconv[i]!
    }
    vram_alloc(&d_gdn_conv_ptrs, 30 * sizeof(float*), "d_gdn_conv_ptrs");
    vram_alloc(&d_gdn_preconv_ptrs, 30 * sizeof(__nv_bfloat16*), "d_gdn_preconv_ptrs");
    CUDA_CHECK(cudaMemcpy(d_gdn_conv_ptrs, d_gdn_conv_state, 30 * sizeof(float*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gdn_preconv_ptrs, d_gdn_preconv, 30 * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
    if (use_gdn_state_bf16) {
        const size_t gdn_bf16_bytes = (size_t)max_slots * 32ULL * 128ULL * 128ULL * sizeof(__nv_bfloat16);
        for (int i = 0; i < 30; ++i) {
            if (zero_extra_slot_vram) {
                void* h_ptr = nullptr;
                void* dev_ptr = nullptr;
                pinned_alloc(&h_ptr, gdn_bf16_bytes, cudaHostAllocMapped, "d_gdn_state_bf16_all[i]");
                std::memset(h_ptr, 0, gdn_bf16_bytes);
                CUDA_CHECK(cudaHostGetDevicePointer(&dev_ptr, h_ptr, 0));
                h_gdn_state_bf16_mapped[i] = h_ptr;
                d_gdn_state_bf16_all[i] = reinterpret_cast<__nv_bfloat16*>(dev_ptr);
            } else {
                vram_alloc(&d_gdn_state_bf16_all[i], gdn_bf16_bytes, "d_gdn_state_bf16_all[i]");
                CUDA_CHECK(cudaMemset(d_gdn_state_bf16_all[i], 0, gdn_bf16_bytes));
            }
        }
        vram_alloc(&d_gdn_state_bf16_ptrs, 30 * sizeof(__nv_bfloat16*), "d_gdn_state_bf16_ptrs");
        CUDA_CHECK(cudaMemcpy(d_gdn_state_bf16_ptrs, d_gdn_state_bf16_all, 30 * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
    }
    {
        GdnCommitLayerDesc h_gdn_desc[30];
        for (int gi = 0; gi < 30; ++gi) {
            int l = gi + gi / 3;
            h_gdn_desc[gi].state_all      = d_gdn_state_all[gi];
            h_gdn_desc[gi].conv_state_all = d_gdn_conv_state_all[gi];
            h_gdn_desc[gi].preconv_save   = d_gdn_preconv[gi];
            h_gdn_desc[gi].ba_save        = d_gdn_ba_save[gi];
            h_gdn_desc[gi].conv_w         = layers[l].gdn_conv;
            h_gdn_desc[gi].ssm_a          = layers[l].gdn_neg_A;
            h_gdn_desc[gi].dt_bias        = layers[l].gdn_dt_bias;
        }
        vram_alloc(&d_gdn_commit_desc, 30 * sizeof(GdnCommitLayerDesc), "d_gdn_commit_desc");
        CUDA_CHECK(cudaMemcpy(d_gdn_commit_desc, h_gdn_desc, 30 * sizeof(GdnCommitLayerDesc), cudaMemcpyHostToDevice));
    }
    adaptive_spec_ctrl.set_max_verify_T(std::min(8, max_verify_T));
    if (use_hybridspec_adaptive) {
        df_verify_T = zako::adaptive_verify_T(
            zako::explicit_verify_T(df_verify_T_explicit, df_verify_T),
            adaptive_spec_ctrl.recommended_verify_T(1), max_verify_T);
    }

    // KV Cache (10 QSA layers; optionally zero-copy pinned UVA RAM on <=8 GiB GPUs for 256K context!)
    auto alloc_kv_buf = [&](void** d_ptr, size_t bytes) {
        if (kv_in_uva) {
            void* h_ptr = nullptr;
            pinned_alloc(&h_ptr, bytes, cudaHostAllocMapped, "h_ptr");
            CUDA_CHECK(cudaHostGetDevicePointer(d_ptr, h_ptr, 0));
        } else {
            vram_alloc(d_ptr, bytes, "d_ptr");
        }
    };
    // One checked arena for every QSA layer and request slot.
    idx_slot_cfg.groups        = (size_t)max_groups;
    idx_slot_cfg.slots         = max_slots;
    idx_slot_cfg.verify_tokens = max_verify_T;
    idx_slot_cfg.layers        = NUM_QSA_LAYERS;
    if (!qsa_slot_layout(idx_slot_cfg, &idx_slot_layout)) {
        fprintf(stderr, "[QSA] invalid indexer slot layout (max_groups=%d, max_slots=%d)\n",
                max_groups, max_slots);
        std::exit(1);
    }
    idx_slot_arena_bytes = idx_slot_layout.total_bytes;
    vram_alloc(&d_idx_slot_arena, idx_slot_arena_bytes, "d_idx_slot_arena");
    if (!qsa_slot_verify(d_idx_slot_arena, idx_slot_arena_bytes, idx_slot_cfg)) {
        fprintf(stderr, "[QSA] indexer slot scratch verification failed\n");
        std::exit(1);
    }
    kv_vram_pages_allocated = 0;
    size_t kv_alloc_tokens = (size_t)max_seq;
    if (total_slots > 1 && use_paged_kv && kv_num_pages > 0 && zako_kv::is_dynamic_kv_enabled()) {
        const int warm_pages = std::max(16, (int)zako_kv::dynamic_kv_min_warm_slabs() * 16);
        kv_vram_pages_allocated = std::min(kv_num_pages, warm_pages);
        kv_alloc_tokens = (size_t)kv_vram_pages_allocated * (size_t)KV_PAGE_TOKENS;
    }
    for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
        if (kv_mode == 0) {
            size_t kb = kv_alloc_tokens * 2 * 256 * sizeof(__nv_bfloat16);
            alloc_kv_buf(&d_k_cache[q], kb);
            alloc_kv_buf(&d_v_cache[q], kb);
        } else if (kv_mode == 1) {
            size_t kb = kv_alloc_tokens * 2 * 256 * sizeof(int8_t);
            size_t sb = kv_alloc_tokens * 2 * 8 * sizeof(half);
            alloc_kv_buf(&d_k_cache[q], kb);
            alloc_kv_buf(&d_v_cache[q], kb);
            void *ks = nullptr, *vs = nullptr;
            alloc_kv_buf(&ks, sb); alloc_kv_buf(&vs, sb);
            d_k_scales[q] = reinterpret_cast<half*>(ks);
            d_v_scales[q] = reinterpret_cast<half*>(vs);
        } else if (kv_mode == 4 || kv_mode == 5) {
            const size_t hd_b = (kv_mode == 4) ? 132ULL : 100ULL;
            size_t kb = kv_alloc_tokens * 2 * hd_b;
            alloc_kv_buf(&d_k_cache[q], kb);
            alloc_kv_buf(&d_v_cache[q], kb);
            d_k_scales[q] = nullptr;
            d_v_scales[q] = nullptr;
        } else {
            size_t kb = kv_alloc_tokens * 2 * 128 * sizeof(uint8_t);
            size_t sb = kv_alloc_tokens * 2 * 8 * sizeof(half);
            alloc_kv_buf(&d_k_cache[q], kb);
            alloc_kv_buf(&d_v_cache[q], kb);
            void *ks = nullptr, *vs = nullptr;
            alloc_kv_buf(&ks, sb); alloc_kv_buf(&vs, sb);
            d_k_scales[q] = reinterpret_cast<half*>(ks);
            d_v_scales[q] = reinterpret_cast<half*>(vs);
        }
        QsaSlotView idx_slot;
        if (!idx_slot_view(q, 0, &idx_slot)) {
            fprintf(stderr, "[QSA] rejected indexer slot 0 of layer %d\n", q);
            std::exit(1);
        }
        d_idx_k_grp[q]    = idx_slot.k_grp;
        d_idx_k_sc[q]     = idx_slot.k_sc;
        d_idx_tail[q]     = idx_slot.tail;
        d_idx_raw_save[q] = idx_slot.raw_save;
    }

    if (total_slots > 1 && use_paged_kv && kv_num_pages > 0) {
        init_kv_page_pool();
    }

    if (has_dflash) {
        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            size_t df_slot_bytes = (size_t)DF_SLIDING_WIN * 2 * 128 * sizeof(__nv_bfloat16);
            alloc_slot_buf(&d_df_k_cache_all[l], (size_t)max_slots * df_slot_bytes, "d_df_k_cache_all[l]");
            alloc_slot_buf(&d_df_v_cache_all[l], (size_t)max_slots * df_slot_bytes, "d_df_v_cache_all[l]");
            d_df_k_cache[l] = d_df_k_cache_all[l];
            d_df_v_cache[l] = d_df_v_cache_all[l];
        }
        for (int s = 0; s < MAX_BATCH_SLOTS; ++s) { slot_df_ctx_len[s] = 0; slot_df_valid[s] = false; }
    }

    int C = pf_chunk;
    vram_alloc(&d_tok_ids, C * sizeof(int64_t), "d_tok_ids");
    vram_alloc(&d_out_ids, (size_t)std::max(max_verify_T, 256) * sizeof(int64_t), "d_out_ids");
    vram_alloc(&d_step_in, sizeof(StepIn), "d_step_in");
    CUDA_CHECK(cudaMemset(d_step_in, 0, sizeof(StepIn)));
    d_pos        = &d_step_in->pos;
    d_df_ctx_len = &d_step_in->df_ctx_len;
    pinned_alloc(&h_io, sizeof(PinnedStepIO), cudaHostAllocMapped, "h_io");
    CUDA_CHECK(cudaHostGetDevicePointer(&d_step_out, &h_io->out, 0));
    CUDA_CHECK(cudaHostGetDevicePointer(&d_df_probs, h_io->df_probs, 0));
    CUDA_CHECK(cudaHostGetDevicePointer(&d_df_q_ids, h_io->df_q_ids, 0));
    CUDA_CHECK(cudaHostGetDevicePointer(&d_df_q_probs, h_io->df_q_probs, 0));
    CUDA_CHECK(cudaHostGetDevicePointer(&d_lm_top32_v, h_io->lm_top32_v, 0));
    CUDA_CHECK(cudaHostGetDevicePointer(&d_lm_top32_i, h_io->lm_top32_i, 0));

    vram_alloc(&d_hyper, (size_t)C * HC_DIM * sizeof(__nv_bfloat16), "d_hyper");
    vram_alloc(&d_normed, (size_t)C * HC_DIM * sizeof(__nv_bfloat16), "d_normed");
    vram_alloc(&d_hc_down_inj_f32, (size_t)C * 264 * sizeof(float), "d_hc_down_inj_f32");
    vram_alloc(&d_hc_down, (size_t)C * 256 * sizeof(__nv_bfloat16), "d_hc_down");
    vram_alloc(&d_hc_up, (size_t)C * HC_DIM * sizeof(__nv_bfloat16), "d_hc_up");
    vram_alloc(&d_mixed, (size_t)C * HIDDEN_SIZE * sizeof(__nv_bfloat16), "d_mixed");
    vram_alloc(&d_inj_w, (size_t)C * 4 * sizeof(float), "d_inj_w");

    // Wave 11: d_q8_* only used on exact_path (is_verify || B <= 64) -> size to max(max_verify_T, 64) instead of C!
    int Q8_C = std::max(max_verify_T, 64);
    vram_alloc(&d_q8_8192, (size_t)Q8_C * 256 * sizeof(block_q8_1), "d_q8_8192");
    vram_alloc(&d_q8_256, (size_t)Q8_C * 8   * sizeof(block_q8_1), "d_q8_256");
    vram_alloc(&d_q8_2048, (size_t)(lamq_meta_path.empty() ? C : Q8_C) * 64  * sizeof(block_q8_1), "d_q8_2048");
    vram_alloc(&d_q8_4096, (size_t)Q8_C * 128 * sizeof(block_q8_1), "d_q8_4096");
    vram_alloc(&d_q8_512, (size_t)Q8_C * 16  * sizeof(block_q8_1), "d_q8_512");

    vram_alloc(&d_ple_emb, (size_t)C * PLE_IN_DIM * sizeof(__nv_bfloat16), "d_ple_emb");
    // d_ple_gvn stays separate (persists across layers during verify for commit_verify_state_body!)
    vram_alloc(&d_ple_gvn, (size_t)C * HC_DIM * sizeof(__nv_bfloat16), "d_ple_gvn");

    vram_alloc(&d_gdn_ba_f32, (size_t)C * 64 * sizeof(float), "d_gdn_ba_f32");
    vram_alloc(&d_gdn_core, (size_t)C * 4096 * sizeof(__nv_bfloat16), "d_gdn_core");
    vram_alloc(&d_block_out, (size_t)C * HIDDEN_SIZE * sizeof(__nv_bfloat16), "d_block_out");

    vram_alloc(&d_k_raw, (size_t)C * 512 * sizeof(__nv_bfloat16), "d_k_raw");
    vram_alloc(&d_v_raw, (size_t)C * 512 * sizeof(__nv_bfloat16), "d_v_raw");
    vram_alloc(&d_idx_qk, (size_t)C * 640 * sizeof(__nv_bfloat16), "d_idx_qk");
    vram_alloc(&d_idx_q_s8, (size_t)C * 4 * 128 * sizeof(int8_t), "d_idx_q_s8");
    vram_alloc(&d_idx_q_sc, (size_t)C * 4 * sizeof(float), "d_idx_q_sc");
    // Wave 11: keep idx_batch=64 up to 262K (max_groups <= 65536) for 4x faster 163K+ QSA indexing!
    idx_batch = (max_groups <= 65536) ? 64 : 16;
    vram_alloc(&d_qsa_topk, (size_t)C * 512 * sizeof(int), "d_qsa_topk");
    size_t max_part_slots = std::max<size_t>((size_t)(lamq_meta_path.empty() ? max_verify_T : std::min(max_verify_T, 64)) * 16 * 16, (size_t)C * 16 * 1);

    vram_alloc(&d_router_logits, (size_t)C * 256 * sizeof(float), "d_router_logits");
    vram_alloc(&d_topk_ids, (size_t)C * 8 * sizeof(int), "d_topk_ids");
    vram_alloc(&d_topk_w, (size_t)C * 8 * sizeof(float), "d_topk_w");
    vram_alloc(&d_exp_cnt, 256 * sizeof(int), "d_exp_cnt");
    vram_alloc(&d_exp_off, 257 * sizeof(int), "d_exp_off");
    vram_alloc(&d_act_exp, 256 * sizeof(int), "d_act_exp");
    vram_alloc(&d_n_act, sizeof(int), "d_n_act");
    vram_alloc(&d_sorted_tok, (size_t)C * 8 * sizeof(int), "d_sorted_tok");
    vram_alloc(&d_sorted_slot, (size_t)C * 8 * sizeof(int), "d_sorted_slot");
    max_moe_tiles = std::max(1024, 256 + (C * 8) / 64 + 16);
    vram_alloc(&d_tile_exp, (size_t)max_moe_tiles * sizeof(int), "d_tile_exp");
    vram_alloc(&d_tile_start, (size_t)max_moe_tiles * sizeof(int), "d_tile_start");
    vram_alloc(&d_tile_cnt, (size_t)max_moe_tiles * sizeof(int), "d_tile_cnt");
    vram_alloc(&d_n_tiles, sizeof(int), "d_n_tiles");
    vram_alloc(&d_hc_part4, (size_t)4 * std::max(max_verify_T, 64) * 260 * sizeof(float), "d_hc_part4");
    if (lamq_meta_path.empty()) {
        vram_alloc(&d_moe_inter_q8, (size_t)C * 8 * 16 * sizeof(block_q8_1), "d_moe_inter_q8");
    }

    // Wave 11: Unified Disjoint Phase Scratch Arena (PLE / GDN / QSA / MoE never overlap in lifetime!)
    {
        auto al256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
        // Phase 1: PLE (d_ple_k aliases d_ple_gv since d_ple_k is dead after RMSNorm)
        size_t p1 = al256((size_t)C * HC_DIM * sizeof(__nv_bfloat16)) * 3
                  + al256((size_t)C * HIDDEN_SIZE * sizeof(__nv_bfloat16));
        // Phase 2a: GDN (d_gdn_qkvz + optional WY buffers)
        int C_pad = ((C + 63) / 64) * 64;
        int n_ch_max = C_pad / 64;
        size_t p2a = al256((size_t)C * 12288 * sizeof(__nv_bfloat16));
        if (enable_wy) {
            p2a += al256((size_t)32 * C_pad * 128 * sizeof(__nv_bfloat16)) * 4
                 + al256((size_t)32 * n_ch_max * 64 * 64 * sizeof(__nv_bfloat16))
                 + al256((size_t)32 * n_ch_max * sizeof(float))
                 + al256((size_t)(n_ch_max + 1) * 3 * GDN_QKV_DIM * sizeof(float));
        }
        // Phase 2b: QSA (d_q_raw + d_q_rot + d_q_gate + d_attn_out + d_qsa_scores + d_part_O/m/l)
        size_t p2b = al256((size_t)C * 8192 * sizeof(__nv_bfloat16))
                   + al256((size_t)C * 4096 * sizeof(__nv_bfloat16)) * 3
                   + al256((size_t)idx_batch * max_groups * sizeof(float))
                   + al256(max_part_slots * 256 * sizeof(float))
                   + al256(max_part_slots * sizeof(float)) * 2;
        // Phase 3: MoE (d_moe_part8 + LAMQ xr_gu/xr_dn)
        size_t p3 = al256((size_t)C * 8 * HIDDEN_SIZE * sizeof(float));
        if (!lamq_meta_path.empty()) {
            p3 += al256((size_t)LAMQ_CHUNK_B * 2048 * sizeof(float))
                + al256((size_t)LAMQ_CHUNK_B * 8 * 512 * sizeof(float));
        }
        size_t arena_bytes = std::max(std::max(p1, p2a), std::max(p2b, p3));
        phase_arena_bytes = arena_bytes;
        vram_alloc(&d_phase_arena, arena_bytes, "d_phase_arena");

        // Carve Phase 1 (PLE)
        size_t off = 0;
        d_ple_k  = reinterpret_cast<__nv_bfloat16*>(d_phase_arena + off);
        d_ple_gv = d_ple_k; off += al256((size_t)C * HC_DIM * sizeof(__nv_bfloat16));
        d_ple_kn = reinterpret_cast<__nv_bfloat16*>(d_phase_arena + off); off += al256((size_t)C * HC_DIM * sizeof(__nv_bfloat16));
        d_ple_qn = reinterpret_cast<__nv_bfloat16*>(d_phase_arena + off); off += al256((size_t)C * HC_DIM * sizeof(__nv_bfloat16));
        d_ple_v  = reinterpret_cast<__nv_bfloat16*>(d_phase_arena + off);

        // Carve Phase 2a (GDN)
        off = 0;
        d_gdn_qkvz = reinterpret_cast<__nv_bfloat16*>(d_phase_arena + off); off += al256((size_t)C * 12288 * sizeof(__nv_bfloat16));
        if (enable_wy) {
            d_wy_W     = reinterpret_cast<__nv_bfloat16*>(d_phase_arena + off); off += al256((size_t)32 * C_pad * 128 * sizeof(__nv_bfloat16));
            d_wy_U     = reinterpret_cast<__nv_bfloat16*>(d_phase_arena + off); off += al256((size_t)32 * C_pad * 128 * sizeof(__nv_bfloat16));
            d_wy_Q     = reinterpret_cast<__nv_bfloat16*>(d_phase_arena + off); off += al256((size_t)32 * C_pad * 128 * sizeof(__nv_bfloat16));
            d_wy_K     = reinterpret_cast<__nv_bfloat16*>(d_phase_arena + off); off += al256((size_t)32 * C_pad * 128 * sizeof(__nv_bfloat16));
            d_wy_Mqk   = reinterpret_cast<__nv_bfloat16*>(d_phase_arena + off); off += al256((size_t)32 * n_ch_max * 64 * 64 * sizeof(__nv_bfloat16));
            d_wy_Glast = reinterpret_cast<float*>(d_phase_arena + off);         off += al256((size_t)32 * n_ch_max * sizeof(float));
            d_wy_halo  = reinterpret_cast<float*>(d_phase_arena + off);
        }

        // Carve Phase 2b (QSA)
        off = 0;
        d_q_raw      = reinterpret_cast<__nv_bfloat16*>(d_phase_arena + off); off += al256((size_t)C * 8192 * sizeof(__nv_bfloat16));
        d_q_rot      = reinterpret_cast<__nv_bfloat16*>(d_phase_arena + off); off += al256((size_t)C * 4096 * sizeof(__nv_bfloat16));
        d_q_gate     = reinterpret_cast<__nv_bfloat16*>(d_phase_arena + off); off += al256((size_t)C * 4096 * sizeof(__nv_bfloat16));
        d_attn_out   = reinterpret_cast<__nv_bfloat16*>(d_phase_arena + off); off += al256((size_t)C * 4096 * sizeof(__nv_bfloat16));
        d_qsa_scores = reinterpret_cast<float*>(d_phase_arena + off);         off += al256((size_t)idx_batch * max_groups * sizeof(float));
        d_part_O     = reinterpret_cast<float*>(d_phase_arena + off);         off += al256(max_part_slots * 256 * sizeof(float));
        d_part_m     = reinterpret_cast<float*>(d_phase_arena + off);         off += al256(max_part_slots * sizeof(float));
        d_part_l     = reinterpret_cast<float*>(d_phase_arena + off);         off += al256(max_part_slots * sizeof(float));

        // Wave 5: Carve Zero-Extra-VRAM Union-KV staging buffer from unused Phase 2b arena tail!
        if (const char* e = std::getenv("ZAKO_KV_STAGE")) use_kv_stage = (atoi(e) != 0);
        use_kv_prefetch_lookahead = zako_kv::kv_prefetch_lookahead_enabled();
        size_t qsa_tail = (arena_bytes > off) ? (arena_bytes - off) : 0;
        if (use_kv_stage && kv_in_uva && (kv_mode == 2 || kv_mode == 3) && qsa_tail >= (10ULL << 20)) {
            int cap_g = (qsa_tail >= (38ULL << 20)) ? 16384 : ((qsa_tail >= (20ULL << 20)) ? 8192 : 4096);
            kv_stage_max_groups = cap_g;
            kv_stage_max_qt = std::min(32, cap_g / 512);
            d_kv_stage_k     = reinterpret_cast<uint8_t*>(d_phase_arena + off); off += al256((size_t)cap_g * 4 * 2 * 128);
            d_kv_stage_v     = reinterpret_cast<uint8_t*>(d_phase_arena + off); off += al256((size_t)cap_g * 4 * 2 * 128);
            d_kv_stage_ks    = reinterpret_cast<half*>(d_phase_arena + off);    off += al256((size_t)cap_g * 4 * 2 * 8 * sizeof(half));
            d_kv_stage_vs    = reinterpret_cast<half*>(d_phase_arena + off);    off += al256((size_t)cap_g * 4 * 2 * 8 * sizeof(half));
            d_kv_stage_glist = reinterpret_cast<int*>(d_phase_arena + off);     off += al256((size_t)cap_g * sizeof(int));
            d_kv_stage_topk  = reinterpret_cast<int*>(d_phase_arena + off);     off += al256((size_t)kv_stage_max_qt * 512 * sizeof(int));
            vram_alloc(&d_kv_stage_gmap, (size_t)max_groups * sizeof(int), "d_kv_stage_gmap");
            vram_alloc(&d_kv_stage_num_u, 2 * sizeof(int), "d_kv_stage_num_u");
            CUDA_CHECK(cudaMemset(d_kv_stage_gmap,  0xFF, (size_t)max_groups * sizeof(int)));
            CUDA_CHECK(cudaMemset(d_kv_stage_num_u, 0,    2 * sizeof(int)));
        }

        // Carve Phase 3 (MoE)
        off = 0;
        d_moe_part8  = reinterpret_cast<float*>(d_phase_arena + off); off += al256((size_t)C * 8 * HIDDEN_SIZE * sizeof(float));
        if (!lamq_meta_path.empty()) {
            d_lamq_xr_gu = reinterpret_cast<float*>(d_phase_arena + off); off += al256((size_t)LAMQ_CHUNK_B * 2048 * sizeof(float));
            d_lamq_xr_dn = reinterpret_cast<float*>(d_phase_arena + off);
        }
    }

    vram_alloc(&d_sh_g, (size_t)C * 512 * sizeof(__nv_bfloat16), "d_sh_g");
    vram_alloc(&d_sh_u, (size_t)C * 512 * sizeof(__nv_bfloat16), "d_sh_u");
    vram_alloc(&d_sh_act, (size_t)C * 512 * sizeof(__nv_bfloat16), "d_sh_act");
    vram_alloc(&d_sh_out, (size_t)C * HIDDEN_SIZE * sizeof(__nv_bfloat16), "d_sh_out");
    vram_alloc(&d_sh_gate_f32, (size_t)C * sizeof(float), "d_sh_gate_f32");

    vram_alloc(&d_lm_part_v, (size_t)std::max(max_verify_T, 256) * 512 * sizeof(float), "d_lm_part_v");
    vram_alloc(&d_lm_part_i, (size_t)std::max(max_verify_T, 256) * 512 * sizeof(int), "d_lm_part_i");

    // Wave 11: Alias d_pf_W_bf16 (48 MiB) into tail of d_phase_arena when Phase 1/2a/2b all leave >=48 MiB tail!
    // Phase 3a (Shared Expert) uses d_pf_W_bf16 before Phase 3b (Routed LAMQ) writes d_lamq_xr_gu/dn (last 48 MiB).
    {
        const size_t pfw_bytes = (size_t)12288 * 2048 * sizeof(__nv_bfloat16);
        auto al256_w = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
        size_t moe_part8_b = al256_w((size_t)C * 8 * HIDDEN_SIZE * sizeof(float));
        size_t lamq_xr_b   = al256_w((size_t)LAMQ_CHUNK_B * 2048 * sizeof(float)) + al256_w((size_t)LAMQ_CHUNK_B * 8 * 512 * sizeof(float));
        if (!lamq_meta_path.empty() && C >= 2048 && lamq_xr_b >= pfw_bytes && moe_part8_b >= (124ULL << 20)) {
            d_pf_W_bf16 = reinterpret_cast<__nv_bfloat16*>(d_phase_arena + moe_part8_b);
        } else {
            vram_alloc(&d_pf_W_bf16, pfw_bytes, "d_pf_W_bf16");
        }
    }
    if (enable_wy) vram_alloc(&d_pf_A_f16, (size_t)C * 4096 * sizeof(half), "d_pf_A_f16");

    if (has_dflash) {
        vram_alloc(&d_df_taps, (size_t)C * 10240 * sizeof(__nv_bfloat16), "d_df_taps");
        vram_alloc(&d_df_ctx_h, (size_t)C * 2048 * sizeof(__nv_bfloat16), "d_df_ctx_h");
        vram_alloc(&d_df_ctx_kv, (size_t)C * 512 * sizeof(__nv_bfloat16), "d_df_ctx_kv");
        vram_alloc(&d_df_x, 8 * 2048 * sizeof(__nv_bfloat16), "d_df_x");
        vram_alloc(&d_df_xn, 8 * 2048 * sizeof(__nv_bfloat16), "d_df_xn");
        vram_alloc(&d_df_c1, 8 * 2048 * sizeof(__nv_bfloat16), "d_df_c1");
        vram_alloc(&d_df_coeffs, 8 * 512 * sizeof(__nv_bfloat16), "d_df_coeffs");
        vram_alloc(&d_df_qkv, 8 * 2560 * sizeof(__nv_bfloat16), "d_df_qkv");
        vram_alloc(&d_df_attn, 8 * 2048 * sizeof(__nv_bfloat16), "d_df_attn");
        vram_alloc(&d_df_o, 8 * 2048 * sizeof(__nv_bfloat16), "d_df_o");
        vram_alloc(&d_df_gu, 8 * 12288 * sizeof(__nv_bfloat16), "d_df_gu");
        vram_alloc(&d_df_dn, 8 * 2048 * sizeof(__nv_bfloat16), "d_df_dn");
        vram_alloc(&d_df_hproj, 8 * 256 * sizeof(__nv_bfloat16), "d_df_hproj");
        vram_alloc(&d_df_q8_10240, (size_t)64 * 320 * sizeof(block_q8_1), "d_df_q8_10240");
        vram_alloc(&d_df_q8_2048, (size_t)64 * 64 * sizeof(block_q8_1), "d_df_q8_2048");
        vram_alloc(&d_df_q8_6144, 8 * 192 * sizeof(block_q8_1), "d_df_q8_6144");
        vram_alloc(&d_df_part_v, 7 * DF_TOPK_BLOCKS_IQ * 16 * sizeof(float), "d_df_part_v");
        vram_alloc(&d_df_part_i, 7 * DF_TOPK_BLOCKS_IQ * 16 * sizeof(int), "d_df_part_i");
        vram_alloc(&d_df_top16_v, 7 * 16 * sizeof(float), "d_df_top16_v");
        vram_alloc(&d_df_top16_i, 7 * 16 * sizeof(int64_t), "d_df_top16_i");
        d_df_anchor = &d_step_in->anchor;
        vram_alloc(&d_df_block, 8 * sizeof(int64_t), "d_df_block");
    }
}

