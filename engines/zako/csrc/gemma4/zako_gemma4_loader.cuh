#pragma once

#include "zako_gemma4_types.cuh"

namespace gemma4 {

namespace detail {

// Per-engine sidecar for load-time pre-swizzled NVFP4 weight scales,
// grouped MoE threshold, and optional nanosecond prefill profiler.
struct Nvfp4ScaleCache {
    // Maps linear weight_scale -> Blackwell swizzled scale pointer.
    // value == key indicates in-place swizzle (0 extra VRAM);
    // value != key indicates exact-size buffer owned by Gemma4Engine::gpu_allocs.
    std::unordered_map<const uint8_t*, const uint8_t*> swizzled_ptr;
    size_t extra_vram_bytes = 0;
    int    inplace_count    = 0;
    int    outofplace_count = 0;

    const uint8_t* lookup(const uint8_t* linear_scale) const {
        auto it = swizzled_ptr.find(linear_scale);
        return (it != swizzled_ptr.end()) ? it->second : nullptr;
    }

    bool is_inplace(const uint8_t* linear_scale) const {
        auto it = swizzled_ptr.find(linear_scale);
        return (it != swizzled_ptr.end()) && (it->second == linear_scale);
    }
};

struct PrefillNsProfiler {
    bool enabled     = false;
    bool initialized = false;
    int  num_layers  = 0;
    std::vector<cudaEvent_t> ev_attn_start;
    std::vector<cudaEvent_t> ev_attn_end;
    std::vector<cudaEvent_t> ev_moe_start;
    std::vector<cudaEvent_t> ev_moe_end;

    void ensure_init(int n_layers) {
        if (initialized && num_layers == n_layers) return;
        destroy();
        num_layers = n_layers;
        ev_attn_start.resize(static_cast<size_t>(n_layers), nullptr);
        ev_attn_end.resize(static_cast<size_t>(n_layers), nullptr);
        ev_moe_start.resize(static_cast<size_t>(n_layers), nullptr);
        ev_moe_end.resize(static_cast<size_t>(n_layers), nullptr);
        for (int l = 0; l < n_layers; ++l) {
            CUDA_CHECK(cudaEventCreate(&ev_attn_start[static_cast<size_t>(l)]));
            CUDA_CHECK(cudaEventCreate(&ev_attn_end[static_cast<size_t>(l)]));
            CUDA_CHECK(cudaEventCreate(&ev_moe_start[static_cast<size_t>(l)]));
            CUDA_CHECK(cudaEventCreate(&ev_moe_end[static_cast<size_t>(l)]));
        }
        initialized = true;
    }

    void destroy() {
        auto free_vec = [](std::vector<cudaEvent_t>& v) {
            for (cudaEvent_t e : v) {
                if (e) cudaEventDestroy(e);
            }
            v.clear();
        };
        free_vec(ev_attn_start);
        free_vec(ev_attn_end);
        free_vec(ev_moe_start);
        free_vec(ev_moe_end);
        num_layers  = 0;
        initialized = false;
    }
};

struct EngineAuxState {
    Nvfp4ScaleCache   nvfp4_scales;
    PrefillNsProfiler profiler;
    int               moe_grouped_max_b = 128;
};

inline std::unordered_map<const Gemma4Engine*, EngineAuxState>& engine_aux_registry() {
    static std::unordered_map<const Gemma4Engine*, EngineAuxState> reg;
    return reg;
}

inline EngineAuxState& engine_aux(const Gemma4Engine* eng) {
    return engine_aux_registry()[eng];
}

inline void erase_engine_aux(const Gemma4Engine* eng) {
    auto& reg = engine_aux_registry();
    auto it = reg.find(eng);
    if (it != reg.end()) {
        it->second.profiler.destroy();
        reg.erase(it);
    }
}

} // namespace detail

inline Gemma4Engine::~Gemma4Engine() {
    detail::erase_engine_aux(this);
    if (decode_graph_exec) cudaGraphExecDestroy(decode_graph_exec);
    for (cudaGraphExec_t g : slot_decode_graphs) {
        if (g) cudaGraphExecDestroy(g);
    }
    for (int b = 0; b < 9; ++b) {
        if (verify_graph_exec[b]) cudaGraphExecDestroy(verify_graph_exec[b]);
    }
    flash_decode_scratch.destroy();
    grammar_mask_buf.free_buffers();
    uva_allocator.free_all();
    if (cublas) cublasDestroy(cublas);
    if (lt_nvfp4_op_desc) cublasLtMatmulDescDestroy(lt_nvfp4_op_desc);
    if (lt_fp8_op_desc) cublasLtMatmulDescDestroy(lt_fp8_op_desc);
    if (cublas_lt) cublasLtDestroy(cublas_lt);
    if (stream) cudaStreamSynchronize(stream);
    for (auto& kv : dynamic_kv_slabs) {
        for (void* p : kv.second.ptrs) {
            if (!p) continue;
            if (kv.second.is_async_vram) {
                cudaFreeAsync(p, stream);
            } else {
                cudaFreeHost(p);
            }
        }
    }
    dynamic_kv_slabs.clear();
    if (stream) cudaStreamDestroy(stream);
    for (void* p : gpu_allocs) {
        if (p) cudaFree(p);
    }
    for (void* p : host_pinned_allocs) cudaFreeHost(p);
    if (h_am_pinned) cudaFreeHost(h_am_pinned);
    if (h_topk_vals_pinned) cudaFreeHost(h_topk_vals_pinned);
    if (h_topk_idxs_pinned) cudaFreeHost(h_topk_idxs_pinned);
}

template <typename T>
inline T* Gemma4Engine::alloc_gpu(size_t count) {
    if (count == 0) return nullptr;
    T* ptr = nullptr;
    CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
    total_gpu_bytes += count * sizeof(T);
    gpu_allocs.push_back(ptr);
    return ptr;
}

template <typename T>
inline T* Gemma4Engine::upload_tensor(const G4TensorView& tv, bool required, const std::string& label) {
    if (!tv.valid()) {
        if (required) {
            std::fprintf(stderr, "[zako-gemma4] Missing required tensor: %s\n", label.c_str());
            std::exit(1);
        }
        return nullptr;
    }
    if (d_weight_slab != nullptr) {
        return reinterpret_cast<T*>(d_weight_slab + tv.rel_offset);
    }
    void* d_ptr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ptr, tv.nbytes));
    CUDA_CHECK(cudaMemcpy(d_ptr, tv.data, tv.nbytes, cudaMemcpyHostToDevice));
    if (model_file.fd() >= 0 && tv.nbytes > 0) {
        ::posix_fadvise(model_file.fd(), static_cast<off_t>(tv.abs_offset),
                        static_cast<off_t>(tv.nbytes), POSIX_FADV_DONTNEED);
    }
    total_gpu_bytes += tv.nbytes;
    gpu_allocs.push_back(d_ptr);
    return static_cast<T*>(d_ptr);
}

inline bool Gemma4Engine::is_moe_expert_tensor_name(const std::string& name) {
    if (name.find(".exp.gate_packed") != std::string::npos ||
        name.find(".exp.gate_scale")  != std::string::npos ||
        name.find(".exp.up_packed")   != std::string::npos ||
        name.find(".exp.up_scale")    != std::string::npos ||
        name.find(".exp.down_packed") != std::string::npos ||
        name.find(".exp.down_scale")  != std::string::npos) {
        return true;
    }
    if (name.find(".experts.") != std::string::npos &&
        (name.find("packed") != std::string::npos || name.find("scale") != std::string::npos) &&
        name.find("global_scale") == std::string::npos &&
        name.find("_wgs") == std::string::npos) {
        return true;
    }
    return false;
}

inline void Gemma4Engine::load_weight_slab_streaming(
    size_t est_non_expert_weight_bytes,
    size_t est_kv_bytes,
    size_t est_scratch_bytes)
{
    const uint64_t payload_sz = model_file.payload_size();
    if (payload_sz == 0) return;

    vram_cap_bytes = Gemma4UvaSpillPlan::detect_vram_cap_bytes(0);
    const size_t assistant_bytes = has_assistant ? assistant.total_vram_bytes() : 0;
    const size_t full_vram_needed =
        static_cast<size_t>(payload_sz) + est_kv_bytes + est_scratch_bytes + assistant_bytes;

    if (full_vram_needed <= vram_cap_bytes || cfg.num_experts == 0) {
        if (cfg.num_experts == 0 && full_vram_needed > vram_cap_bytes) {
            std::fprintf(stderr,
                "[zako-gemma4] WARNING: dense model (num_experts=0) full_vram_needed=%zu bytes (%.2f MiB) "
                "exceeds vram_cap_bytes=%zu bytes (%.2f MiB); MoE UVA spill disabled for dense models — "
                "proceeding with standard VRAM allocation (adjust ZAKO_VRAM_CAP_MIB to raise cap)\n",
                full_vram_needed, static_cast<double>(full_vram_needed) / (1024.0 * 1024.0),
                vram_cap_bytes, static_cast<double>(vram_cap_bytes) / (1024.0 * 1024.0));
        }
        // Fast full-VRAM slab path (e.g., DGX GB10 30 GiB cap) — zero overhead
        uva_spill_active = false;
        CUDA_CHECK(cudaMalloc(&d_weight_slab, payload_sz));
        total_gpu_bytes += static_cast<size_t>(payload_sz);
        gpu_allocs.push_back(d_weight_slab);

        constexpr size_t kChunk = 64ULL * 1024ULL * 1024ULL;
        void* h_stage = nullptr;
        CUDA_CHECK(cudaMallocHost(&h_stage, std::min<uint64_t>(kChunk, payload_sz)));

        const int fd = model_file.fd();
        const uint64_t data_start = model_file.header().data_start;
        uint64_t copied = 0;
        while (copied < payload_sz) {
            size_t to_read = static_cast<size_t>(std::min<uint64_t>(kChunk, payload_sz - copied));
            size_t got = 0;
            while (got < to_read) {
                ssize_t r = ::pread(fd, static_cast<uint8_t*>(h_stage) + got,
                                    to_read - got, static_cast<off_t>(data_start + copied + got));
                if (r <= 0) {
                    std::fprintf(stderr, "[zako-gemma4] pread failed at offset %llu\n",
                                 static_cast<unsigned long long>(data_start + copied + got));
                    cudaFreeHost(h_stage);
                    std::exit(1);
                }
                got += static_cast<size_t>(r);
            }
            CUDA_CHECK(cudaMemcpy(d_weight_slab + copied, h_stage, to_read, cudaMemcpyHostToDevice));
            ::posix_fadvise(fd, static_cast<off_t>(data_start + copied), static_cast<off_t>(to_read),
                            POSIX_FADV_DONTNEED);
            copied += to_read;
        }
        CUDA_CHECK(cudaFreeHost(h_stage));
        return;
    }

    // UVA cold-expert spill path (e.g., RTX 5070 Ti 16 GB / 11,412 MiB cap or ZAKO_VRAM_CAP_MIB override)
    uva_spill_active = true;
    d_weight_slab = nullptr;

    const size_t non_expert_vram_bytes =
        est_non_expert_weight_bytes + est_kv_bytes + est_scratch_bytes + assistant_bytes;
    Gemma4ExpertLayout expert_layout =
        Gemma4ExpertLayout::from_dims(cfg.hidden_size, cfg.moe_intermediate_size);

    Gemma4UvaSpillPlan spill_plan;
    spill_plan.num_layers            = cfg.num_hidden_layers;
    spill_plan.num_experts_per_layer = cfg.num_experts;
    if (const char* prof_path = std::getenv("ZAKO_GEMMA4_ROUTING_PROFILE")) {
        if (*prof_path) {
            std::string perr;
            if (!spill_plan.load_routing_profile(prof_path, &perr)) {
                std::fprintf(stderr, "[zako-gemma4] Routing profile warning: %s\n", perr.c_str());
            }
        }
    }

    std::string plan_err;
    if (!spill_plan.build(
            cfg.num_hidden_layers, cfg.num_experts,
            expert_layout.total_expert_bytes,
            non_expert_vram_bytes, vram_cap_bytes,
            Gemma4UvaSpillPlan::kDefaultSafetyHeadroomBytes,
            false, &plan_err)) {
        std::fprintf(stderr, "[zako-gemma4] UVA spill plan failed: %s\n", plan_err.c_str());
        std::exit(1);
    }
    spill_plan.print_summary(stderr);

    std::string alloc_err;
    if (!uva_allocator.allocate(spill_plan, expert_layout, cudaHostAllocMapped, nullptr, &alloc_err)) {
        std::fprintf(stderr, "[zako-gemma4] UVA allocator failed: %s\n", alloc_err.c_str());
        std::exit(1);
    }
    total_gpu_bytes += uva_allocator.vram_bytes;

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        for (int e = 0; e < cfg.num_experts; ++e) {
            std::string lerr;
            if (!uva_allocator.stream_load_expert_from_g4file(model_file, l, e, stream, &lerr)) {
                std::fprintf(stderr, "[zako-gemma4] UVA expert stream load failed (L%d E%d): %s\n",
                             l, e, lerr.c_str());
                std::exit(1);
            }
        }
    }
    uva_allocator.release_staging_buffer();
}

inline G4TensorView Gemma4Engine::find_any(const std::string& a, const std::string& b) const {
    G4TensorView v = model_file.find_flex(a);
    if (v.valid() || b.empty()) return v;
    return model_file.find_flex(b);
}

inline DeviceLinearF8 Gemma4Engine::load_linear_f8(const std::string& hf_prefix, const std::string& short_name, bool required) {
    DeviceLinearF8 lin;
    G4TensorView wv = find_any(short_name, hf_prefix + ".weight");
    if (!wv.valid()) {
        if (required) {
            std::fprintf(stderr, "[zako-gemma4] Missing F8 linear weight: %s / %s.weight\n",
                         short_name.c_str(), hf_prefix.c_str());
            std::exit(1);
        }
        return lin;
    }
    lin.N = static_cast<int>(wv.shape[0]);
    lin.K = static_cast<int>(wv.shape[1]);
    lin.weight = upload_tensor<uint8_t>(wv, true, short_name);

    G4TensorView sv = find_any(short_name + ".weight_scale", hf_prefix + ".weight_scale");
    lin.scale = upload_tensor<__nv_bfloat16>(sv, false, short_name + ".weight_scale");
    return lin;
}

inline DeviceLinearNVFP4 Gemma4Engine::load_linear_nvfp4(const std::string& hf_prefix, const std::string& short_base, bool required) {
    DeviceLinearNVFP4 lin;
    G4TensorView wv = find_any(short_base + "_packed", hf_prefix + ".weight_packed");
    if (!wv.valid()) {
        if (required) {
            std::fprintf(stderr, "[zako-gemma4] Missing NVFP4 weight_packed: %s / %s\n",
                         short_base.c_str(), hf_prefix.c_str());
            std::exit(1);
        }
        return lin;
    }
    lin.N = static_cast<int>(wv.shape[0]);
    lin.K = static_cast<int>(wv.shape[1]) * 2; // 2 E2M1 nibbles per byte
    lin.weight_packed = upload_tensor<uint8_t>(wv, true, short_base + "_packed");

    G4TensorView sv = find_any(short_base + "_scale", hf_prefix + ".weight_scale");
    lin.weight_scale = upload_tensor<uint8_t>(sv, true, short_base + "_scale");

    G4TensorView gv = find_any(short_base + "_wgs", hf_prefix + ".weight_global_scale");
    float gscale = read_scalar_tensor(gv, 1.0f);
    lin.inv_global_scale = (gscale > 0.0f) ? (1.0f / gscale) : 1.0f;
    return lin;
}

inline bool Gemma4Engine::load(const std::string& model_path, const std::string& assistant_path,
                               int max_seq_in, KvFormat kv_fmt, bool q4_lmhead,
                               int max_slots_in, int max_parked_slots_in, bool with_vision) {
    max_seq          = std::max(64, max_seq_in);
    kv_format        = kv_fmt;
    use_fp8_kv       = (kv_fmt == KvFormat::FP8);
    use_q4_lmhead    = q4_lmhead;
    max_batch_slots  = std::max(1, std::min(max_slots_in, zako_kv::ParkedSlotScheduler::kMaxActiveSlots));
    max_parked_slots = std::max(0, std::min(max_parked_slots_in, zako_kv::ParkedSlotScheduler::kMaxParkedSlots));
    total_kv_slots   = std::min(zako_kv::ParkedSlotScheduler::kMaxTotalSlots, max_batch_slots + max_parked_slots);
    slot_scheduler.init(max_batch_slots, max_parked_slots);

    if (tokenizer_path.empty()) {
        size_t slash = model_path.find_last_of('/');
        std::string dir = (slash == std::string::npos) ? "." : model_path.substr(0, slash);
        tokenizer_path = dir + "/tokenizer.json";
    }
    if (const char* env_fd = std::getenv("ZAKO_GEMMA4_FLASH_DECODE")) {
        if (std::string(env_fd) == "0") use_flash_decode = false;
        else if (std::string(env_fd) == "1") use_flash_decode = true;
    }

    std::string err;
    if (!model_file.open_file(model_path, &err)) {
        std::fprintf(stderr, "[zako-gemma4] %s\n", err.c_str());
        return false;
    }

    if (!assistant_path.empty()) {
        std::string aerr;
        if (assistant.load(assistant_path, &aerr)) {
            has_assistant = true;
            std::fprintf(stderr, "[zako-gemma4] Loaded assistant: %s (%u tensors, %.2f MiB VRAM)\n",
                         assistant_path.c_str(), assistant.model_file.header().n_tensors,
                         static_cast<double>(assistant.total_vram_bytes()) / (1024.0 * 1024.0));
        } else {
            std::fprintf(stderr, "[zako-gemma4] Failed to load assistant %s: %s\n",
                         assistant_path.c_str(), aerr.c_str());
            return false;
        }
    }

    use_paged_global_kv = (!has_assistant || total_kv_slots > 1);
    if (const char* env_pkv = std::getenv("ZAKO_GEMMA4_PAGED_KV")) {
        if (std::string(env_pkv) == "0") use_paged_global_kv = false;
        else if (std::string(env_pkv) == "1") use_paged_global_kv = true;
    }

    CUDA_CHECK(cudaStreamCreate(&stream));
    CUBLAS_CHECK(cublasCreate(&cublas));
    CUBLAS_CHECK(cublasSetStream(cublas, stream));

    // Pre-scan mmap header metadata (zero GPU allocations) to size VRAM cap & UVA spill plan accurately
    G4TensorView emb_tv = find_any("embed_tokens", "embed_tokens.weight");
    if (!emb_tv.valid()) {
        std::fprintf(stderr, "[zako-gemma4] Missing embed_tokens in %s\n", model_path.c_str());
        return false;
    }
    if (emb_tv.ndim >= 2) {
        cfg.vocab_size  = static_cast<int>(emb_tv.shape[0]);
        cfg.hidden_size = static_cast<int>(emb_tv.shape[1]);
    }

    int detected_layers = 0;
    while (find_any("L" + std::to_string(detected_layers) + ".input_layernorm",
                    "layers." + std::to_string(detected_layers) + ".input_layernorm.weight").valid()) {
        ++detected_layers;
    }
    if (detected_layers > 0) cfg.num_hidden_layers = detected_layers;

    // Detect expert dimensions & pre-estimate KV + non-expert weights + scratch VRAM
    if (cfg.num_hidden_layers > 0) {
        G4TensorView r0 = find_any("L0.router.proj", "layers.0.router.proj.weight");
        if (r0.valid()) {
            cfg.num_experts = static_cast<int>(r0.shape[0]);
            G4TensorView s_gp0 = model_file.find("L0.exp.gate_packed");
            if (s_gp0.valid()) {
                cfg.moe_intermediate_size = static_cast<int>(s_gp0.shape[1]);
            } else {
                G4TensorView e0 = find_any("layers.0.experts.0.gate_packed", "layers.0.experts.0.gate_proj.weight_packed");
                if (e0.valid()) cfg.moe_intermediate_size = static_cast<int>(e0.shape[0]);
            }
        } else {
            // Dense Gemma 4 model (no MoE router/experts): zero out MoE dims before scratch allocation
            cfg.num_experts           = 0;
            cfg.moe_intermediate_size = 0;
            cfg.top_k_experts         = 0;
        }
        G4TensorView m0 = find_any("L0.mlp.gate_packed", "layers.0.mlp.gate_proj.weight_packed");
        if (m0.valid()) cfg.intermediate_size = static_cast<int>(m0.shape[0]);
    }

    size_t est_non_expert_weight_bytes = 0;
    for (const auto& ent : model_file.entries()) {
        char nb[129];
        std::memcpy(nb, ent.name, 128);
        nb[128] = '\0';
        if (!is_moe_expert_tensor_name(std::string(nb))) {
            est_non_expert_weight_bytes += static_cast<size_t>(ent.nbytes);
        }
    }

    // Budget scratch and sliding KV for one full image only when --vision is enabled.
    const size_t probe_cap = Gemma4UvaSpillPlan::detect_vram_cap_bytes(0);
    if (probe_cap <= (12ULL << 30)) {
        chunk_cap = std::min(chunk_cap, with_vision ? kMaxImageTokens : 1024);
    }

    size_t est_kv_bytes = 0;
    int est_max_q_dim = 0, est_max_kv_dim = 0, est_max_q_heads = 16, est_max_kv_heads = 8;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        std::string lp = "layers." + std::to_string(l);
        std::string sp = "L" + std::to_string(l);
        G4TensorView qv = find_any(sp + ".attn.q_proj", lp + ".self_attn.q_proj.weight");
        G4TensorView kv = find_any(sp + ".attn.k_proj", lp + ".self_attn.k_proj.weight");
        G4TensorView vv = find_any(sp + ".attn.v_proj", lp + ".self_attn.v_proj.weight");
        bool is_glob = (!vv.valid()) || cfg.is_global_layer(l);
        int hd = is_glob ? cfg.global_head_dim : cfg.head_dim;
        int qn = qv.valid() ? static_cast<int>(qv.shape[0]) : (16 * hd);
        int kn = kv.valid() ? static_cast<int>(kv.shape[0]) : ((is_glob ? 2 : 8) * hd);
        int nkvh = kn / std::max(1, hd);
        est_max_q_dim    = std::max(est_max_q_dim, qn);
        est_max_kv_dim   = std::max(est_max_kv_dim, kn);
        est_max_q_heads  = std::max(est_max_q_heads, qn / std::max(1, hd));
        est_max_kv_heads = std::max(est_max_kv_heads, nkvh);
        const size_t tok_kv_bytes = TurboQuantConfig::token_layer_kv_bytes(kv_format, nkvh, hd);
        if (is_glob && use_paged_global_kv) {
            const size_t vram_toks = static_cast<size_t>((max_seq + kGemma4KvPageTokens - 1) / kGemma4KvPageTokens)
                                   * static_cast<size_t>(kGemma4KvPageTokens);
            est_kv_bytes += vram_toks * tok_kv_bytes;
        } else if (!is_glob) {
            int cap = std::min(max_seq, cfg.sliding_window + chunk_cap);
            const char* zev = std::getenv("ZAKO_ZERO_EXTRA_VRAM");
            bool use_uva_extra = (zev == nullptr || std::string(zev) != "0");
            size_t vram_slots = (total_kv_slots > 1 && use_uva_extra) ? 1ULL : static_cast<size_t>(total_kv_slots);
            est_kv_bytes += vram_slots * static_cast<size_t>(cap) * tok_kv_bytes;
        } else {
            est_kv_bytes += static_cast<size_t>(max_seq) * tok_kv_bytes;
        }
    }

    size_t est_scratch_bytes = 0;
    {
        const size_t cc = static_cast<size_t>(chunk_cap);
        const size_t D  = static_cast<size_t>(cfg.hidden_size);
        const size_t I  = static_cast<size_t>(cfg.intermediate_size);
        const size_t MI = static_cast<size_t>(cfg.moe_intermediate_size);
        const size_t TK = static_cast<size_t>(cfg.top_k_experts);
        const size_t max_w_elems = std::max({
            static_cast<size_t>(est_max_q_dim) * D,
            D * static_cast<size_t>(est_max_q_dim),
            I * D
        });
        const size_t max_x_dim = std::max({D, static_cast<size_t>(est_max_q_dim), I});
        const size_t n_d_bufs = (cfg.num_experts > 0) ? 5ULL : 4ULL;
        est_scratch_bytes += cc * (n_d_bufs * D + 2 * est_max_q_dim + 2 * est_max_kv_dim + 3 * I) * sizeof(float);
        if (cfg.num_experts > 0) {
            est_scratch_bytes += cc * TK * (3 * MI + D) * sizeof(float) + cc * TK * (D + MI) * sizeof(__nv_bfloat16);
        }
        est_scratch_bytes += (max_w_elems + cc * max_x_dim) * sizeof(__nv_bfloat16);
        est_scratch_bytes += static_cast<size_t>(has_assistant ? 16 : 1) * cfg.vocab_size * sizeof(float);
        est_scratch_bytes += (64ULL << 20); // cuBLASLt ws + FlashAttn + FlashDecode + topk + ptr tables
        if (use_q4_lmhead) {
            est_scratch_bytes += static_cast<size_t>(cfg.vocab_size) * (D / 2)
                               + static_cast<size_t>(cfg.vocab_size) * (D >> 5) * sizeof(__half);
        }
        // Account for any out-of-place pre-swizzled shared/dense MLP NVFP4 scales
        // (0 bytes when dims align to 128x64 tiles, e.g., dense 12B 15360x3840).
        if (I > 0 && D > 0) {
            size_t est_swiz = 0;
            if (!nvfp4_can_swizzle_inplace(static_cast<int>(I), static_cast<int>(D))) {
                est_swiz += 2ULL * static_cast<size_t>(cfg.num_hidden_layers)
                          * nvfp4_swizzled_scale_bytes(static_cast<int>(I), static_cast<int>(D));
            }
            if (!nvfp4_can_swizzle_inplace(static_cast<int>(D), static_cast<int>(I))) {
                est_swiz += static_cast<size_t>(cfg.num_hidden_layers)
                          * nvfp4_swizzled_scale_bytes(static_cast<int>(D), static_cast<int>(I));
            }
            est_scratch_bytes += est_swiz;
        }
    }

    auto t_load0 = std::chrono::steady_clock::now();
    load_weight_slab_streaming(est_non_expert_weight_bytes, est_kv_bytes, est_scratch_bytes);
    double load_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    if (!uva_spill_active) {
        std::fprintf(stderr, "[zako-gemma4] Streamed %.2f GiB weight slab to GPU in %.2fs\n",
                     static_cast<double>(model_file.payload_size()) / (1024.0 * 1024.0 * 1024.0), load_sec);
    } else {
        std::fprintf(stderr, "[zako-gemma4] Streamed UVA-spilled MoE experts (VRAM=%.2f MiB, UVA=%.2f MiB) in %.2fs\n",
                     uva_allocator.vram_bytes / 1048576.0, uva_allocator.uva_host_bytes / 1048576.0, load_sec);
    }

    d_embed_tokens = upload_tensor<__nv_bfloat16>(emb_tv, true, "embed_tokens");
    d_final_norm   = upload_tensor<__nv_bfloat16>(find_any("norm", "norm.weight"), true, "norm");

    layers.resize(cfg.num_hidden_layers);
    kv_caches.resize(cfg.num_hidden_layers);
    slot_decode_graphs.assign(static_cast<size_t>(total_kv_slots), nullptr);
    if (total_kv_slots > 1) {
        slot_kv_caches.assign(static_cast<size_t>(total_kv_slots),
                              std::vector<LayerKVCache>(cfg.num_hidden_layers));
    }

    global_layer_indices.clear();
    global_layer_page_bytes.clear();
    h_k_page_ptrs.clear();
    h_v_page_ptrs.clear();
    d_k_page_ptrs.clear();
    d_v_page_ptrs.clear();
    if (use_paged_global_kv) {
        global_max_logical_pages = (max_seq + kGemma4KvPageTokens - 1) / kGemma4KvPageTokens;
        if (zako_kv::is_dynamic_kv_enabled()) {
            const int32_t warm_pages =
                std::max<int32_t>(16, zako_kv::dynamic_kv_min_warm_slabs() * 16);
            global_vram_pages = std::min(global_max_logical_pages, warm_pages);
        } else {
            global_vram_pages = global_max_logical_pages;
        }
        const size_t pt_elems = static_cast<size_t>(total_kv_slots) * static_cast<size_t>(global_max_logical_pages);
        CUDA_CHECK(cudaHostAlloc(&h_global_page_table, pt_elems * sizeof(int32_t), cudaHostAllocMapped));
        CUDA_CHECK(cudaHostGetDevicePointer(&d_global_page_table, h_global_page_table, 0));
        host_pinned_allocs.push_back(h_global_page_table);
        for (size_t i = 0; i < pt_elems; ++i) {
            h_global_page_table[i] = -1;
        }
    }

    int max_q_dim  = 0;
    int max_kv_dim = 0;

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        DeviceLayer& dl = layers[l];
        std::string lp = "layers." + std::to_string(l);
        std::string sp = "L" + std::to_string(l);

        dl.q_proj = load_linear_f8(lp + ".self_attn.q_proj", sp + ".attn.q_proj", true);
        dl.k_proj = load_linear_f8(lp + ".self_attn.k_proj", sp + ".attn.k_proj", true);
        dl.v_proj = load_linear_f8(lp + ".self_attn.v_proj", sp + ".attn.v_proj", false); // absent on global K==V layers
        dl.o_proj = load_linear_f8(lp + ".self_attn.o_proj", sp + ".attn.o_proj", true);

        // Global layer detection: either K==V (no v_proj) or config modulo 6 == 5
        dl.is_global  = (dl.v_proj.weight == nullptr) || cfg.is_global_layer(l);
        dl.head_dim   = dl.is_global ? cfg.global_head_dim : cfg.head_dim;
        dl.n_kv_heads = dl.k_proj.N / dl.head_dim;
        dl.rotary_dim = dl.is_global
            ? static_cast<int>(std::round(dl.head_dim * cfg.global_partial_rotary))
            : dl.head_dim;
        dl.rope_theta = dl.is_global ? cfg.global_rope_theta : cfg.sliding_rope_theta;

        max_q_dim  = std::max(max_q_dim,  dl.q_proj.N);
        max_kv_dim = std::max(max_kv_dim, dl.k_proj.N);

        dl.input_layernorm     = upload_tensor<__nv_bfloat16>(find_any(sp + ".input_layernorm", lp + ".input_layernorm.weight"), true, sp + ".input_layernorm");
        dl.post_attn_layernorm = upload_tensor<__nv_bfloat16>(find_any(sp + ".post_attention_layernorm", lp + ".post_attention_layernorm.weight"), true, sp + ".post_attention_layernorm");
        dl.pre_ff_layernorm    = upload_tensor<__nv_bfloat16>(find_any(sp + ".pre_feedforward_layernorm", lp + ".pre_feedforward_layernorm.weight"), true, sp + ".pre_feedforward_layernorm");
        dl.post_ff_layernorm_1 = upload_tensor<__nv_bfloat16>(find_any(sp + ".post_feedforward_layernorm_1", lp + ".post_feedforward_layernorm_1.weight"), false, sp + ".post_feedforward_layernorm_1");
        dl.pre_ff_layernorm_2  = upload_tensor<__nv_bfloat16>(find_any(sp + ".pre_feedforward_layernorm_2", lp + ".pre_feedforward_layernorm_2.weight"), false, sp + ".pre_feedforward_layernorm_2");
        dl.post_ff_layernorm_2 = upload_tensor<__nv_bfloat16>(find_any(sp + ".post_feedforward_layernorm_2", lp + ".post_feedforward_layernorm_2.weight"), false, sp + ".post_feedforward_layernorm_2");
        dl.post_ff_layernorm   = upload_tensor<__nv_bfloat16>(find_any(sp + ".post_feedforward_layernorm", lp + ".post_feedforward_layernorm.weight"), true, sp + ".post_feedforward_layernorm");

        dl.layer_scalar = read_scalar_tensor(find_any(sp + ".layer_scalar", lp + ".layer_scalar"), 1.0f);
        dl.q_norm       = upload_tensor<__nv_bfloat16>(find_any(sp + ".attn.q_norm", lp + ".self_attn.q_norm.weight"), false, sp + ".attn.q_norm");
        dl.k_norm       = upload_tensor<__nv_bfloat16>(find_any(sp + ".attn.k_norm", lp + ".self_attn.k_norm.weight"), false, sp + ".attn.k_norm");

        dl.k_scale = read_scalar_tensor(find_any(sp + ".attn.k_scale", lp + ".self_attn.k_scale"), 1.0f);
        dl.v_scale = read_scalar_tensor(find_any(sp + ".attn.v_scale", lp + ".self_attn.v_scale"), 1.0f);

        // Shared MLP (NVFP4)
        dl.mlp_gate = load_linear_nvfp4(lp + ".mlp.gate_proj", sp + ".mlp.gate", true);
        dl.mlp_up   = load_linear_nvfp4(lp + ".mlp.up_proj",   sp + ".mlp.up",   true);
        dl.mlp_down = load_linear_nvfp4(lp + ".mlp.down_proj", sp + ".mlp.down", true);
        cfg.intermediate_size = dl.mlp_gate.N;

        // MoE Router & 128 Experts (supports stacked 3D L{l}.exp.* and per-expert layers.{l}.experts.{e}.*)
        G4TensorView rproj = find_any(sp + ".router.proj", lp + ".router.proj.weight");
        if (rproj.valid()) {
            cfg.num_experts = static_cast<int>(rproj.shape[0]);
            dl.router_proj             = upload_tensor<__nv_bfloat16>(rproj, true, sp + ".router.proj");
            dl.router_scale            = upload_tensor<__nv_bfloat16>(find_any(sp + ".router.scale", lp + ".router.scale"), false, sp + ".router.scale");
            dl.router_per_expert_scale = upload_tensor<__nv_bfloat16>(find_any(sp + ".router.per_expert_scale", lp + ".router.per_expert_scale"), false, sp + ".router.per_expert_scale");

            dl.experts.resize(cfg.num_experts);
            G4TensorView s_gp = model_file.find(sp + ".exp.gate_packed");
            if (uva_spill_active) {
                // UVA cold-expert spill active: bind device pointers directly from Gemma4UvaAllocator
                int exp_inter = cfg.moe_intermediate_size;
                int exp_k_in  = cfg.hidden_size;
                int exp_d_out = cfg.hidden_size;
                int exp_d_in  = cfg.moe_intermediate_size;
                const float* h_gw = nullptr;
                const float* h_uw = nullptr;
                const float* h_dw = nullptr;
                if (s_gp.valid()) {
                    G4TensorView s_gw = model_file.find(sp + ".exp.gate_wgs");
                    G4TensorView s_uw = model_file.find(sp + ".exp.up_wgs");
                    G4TensorView s_dw = model_file.find(sp + ".exp.down_wgs");
                    h_gw = static_cast<const float*>(s_gw.data);
                    h_uw = static_cast<const float*>(s_uw.data);
                    h_dw = static_cast<const float*>(s_dw.data);
                }
                for (int e = 0; e < cfg.num_experts; ++e) {
                    Gemma4ExpertDevicePtrs ep = uva_allocator.get_expert_ptrs(l, e);
                    float g_igs = 1.0f, u_igs = 1.0f, d_igs = 1.0f;
                    if (s_gp.valid()) {
                        g_igs = (h_gw && h_gw[e] > 0.0f) ? (1.0f / h_gw[e]) : 1.0f;
                        u_igs = (h_uw && h_uw[e] > 0.0f) ? (1.0f / h_uw[e]) : 1.0f;
                        d_igs = (h_dw && h_dw[e] > 0.0f) ? (1.0f / h_dw[e]) : 1.0f;
                    } else {
                        std::string ebase = lp + ".experts." + std::to_string(e);
                        float gs = read_scalar_tensor(find_any(ebase + ".gate_wgs", ebase + ".gate_proj.weight_global_scale"), 1.0f);
                        float us = read_scalar_tensor(find_any(ebase + ".up_wgs",   ebase + ".up_proj.weight_global_scale"), 1.0f);
                        float ds = read_scalar_tensor(find_any(ebase + ".down_wgs", ebase + ".down_proj.weight_global_scale"), 1.0f);
                        g_igs = (gs > 0.0f) ? (1.0f / gs) : 1.0f;
                        u_igs = (us > 0.0f) ? (1.0f / us) : 1.0f;
                        d_igs = (ds > 0.0f) ? (1.0f / ds) : 1.0f;
                    }
                    dl.experts[e].gate = {ep.gate_packed, ep.gate_scale, g_igs, exp_inter, exp_k_in};
                    dl.experts[e].up   = {ep.up_packed,   ep.up_scale,   u_igs, exp_inter, exp_k_in};
                    dl.experts[e].down = {ep.down_packed, ep.down_scale, d_igs, exp_d_out, exp_d_in};
                }
            } else if (s_gp.valid()) {
                // Fast stacked 3D expert tensors [num_experts, N, K/2]
                G4TensorView s_gs  = model_file.find(sp + ".exp.gate_scale");
                G4TensorView s_gw  = model_file.find(sp + ".exp.gate_wgs");
                G4TensorView s_up  = model_file.find(sp + ".exp.up_packed");
                G4TensorView s_us  = model_file.find(sp + ".exp.up_scale");
                G4TensorView s_uw  = model_file.find(sp + ".exp.up_wgs");
                G4TensorView s_dp  = model_file.find(sp + ".exp.down_packed");
                G4TensorView s_ds  = model_file.find(sp + ".exp.down_scale");
                G4TensorView s_dw  = model_file.find(sp + ".exp.down_wgs");

                uint8_t* d_gp = upload_tensor<uint8_t>(s_gp, true, sp + ".exp.gate_packed");
                uint8_t* d_gs = upload_tensor<uint8_t>(s_gs, true, sp + ".exp.gate_scale");
                uint8_t* d_up = upload_tensor<uint8_t>(s_up, true, sp + ".exp.up_packed");
                uint8_t* d_us = upload_tensor<uint8_t>(s_us, true, sp + ".exp.up_scale");
                uint8_t* d_dp = upload_tensor<uint8_t>(s_dp, true, sp + ".exp.down_packed");
                uint8_t* d_ds = upload_tensor<uint8_t>(s_ds, true, sp + ".exp.down_scale");

                const float* h_gw = static_cast<const float*>(s_gw.data);
                const float* h_uw = static_cast<const float*>(s_uw.data);
                const float* h_dw = static_cast<const float*>(s_dw.data);

                int exp_inter = static_cast<int>(s_gp.shape[1]);
                int exp_k_in  = static_cast<int>(s_gp.shape[2]) * 2;
                int exp_d_out = static_cast<int>(s_dp.shape[1]);
                int exp_d_in  = static_cast<int>(s_dp.shape[2]) * 2;
                if (l == 0) cfg.moe_intermediate_size = exp_inter;

                size_t gp_stride = static_cast<size_t>(exp_inter) * (exp_k_in / 2);
                size_t gs_stride = static_cast<size_t>(exp_inter) * (exp_k_in / 16);
                size_t dp_stride = static_cast<size_t>(exp_d_out) * (exp_d_in / 2);
                size_t ds_stride = static_cast<size_t>(exp_d_out) * (exp_d_in / 16);

                for (int e = 0; e < cfg.num_experts; ++e) {
                    dl.experts[e].gate = {d_gp + e * gp_stride, d_gs + e * gs_stride, (h_gw && h_gw[e] > 0.0f) ? (1.0f / h_gw[e]) : 1.0f, exp_inter, exp_k_in};
                    dl.experts[e].up   = {d_up + e * gp_stride, d_us + e * gs_stride, (h_uw && h_uw[e] > 0.0f) ? (1.0f / h_uw[e]) : 1.0f, exp_inter, exp_k_in};
                    dl.experts[e].down = {d_dp + e * dp_stride, d_ds + e * ds_stride, (h_dw && h_dw[e] > 0.0f) ? (1.0f / h_dw[e]) : 1.0f, exp_d_out, exp_d_in};
                }
            } else {
                for (int e = 0; e < cfg.num_experts; ++e) {
                    std::string ep = lp + ".experts." + std::to_string(e);
                    dl.experts[e].gate = load_linear_nvfp4(ep + ".gate_proj", ep + ".gate", true);
                    dl.experts[e].up   = load_linear_nvfp4(ep + ".up_proj",   ep + ".up",   true);
                    dl.experts[e].down = load_linear_nvfp4(ep + ".down_proj", ep + ".down", true);
                    if (l == 0 && e == 0) cfg.moe_intermediate_size = dl.experts[e].gate.N;
                }
            }

            // Upload device pointer tables for zero-CPU-sync GPU MoE
            int ne = cfg.num_experts;
            std::vector<const uint8_t*> h_gp(ne), h_gs(ne), h_up(ne), h_us(ne), h_dp(ne), h_ds(ne);
            std::vector<float> h_gigs(ne), h_uigs(ne), h_digs(ne);
            for (int e = 0; e < ne; ++e) {
                h_gp[e]   = dl.experts[e].gate.weight_packed;
                h_gs[e]   = dl.experts[e].gate.weight_scale;
                h_gigs[e] = dl.experts[e].gate.inv_global_scale;
                h_up[e]   = dl.experts[e].up.weight_packed;
                h_us[e]   = dl.experts[e].up.weight_scale;
                h_uigs[e] = dl.experts[e].up.inv_global_scale;
                h_dp[e]   = dl.experts[e].down.weight_packed;
                h_ds[e]   = dl.experts[e].down.weight_scale;
                h_digs[e] = dl.experts[e].down.inv_global_scale;
            }
            dl.d_exp_gate_p   = alloc_gpu<const uint8_t*>(ne);
            dl.d_exp_gate_s   = alloc_gpu<const uint8_t*>(ne);
            dl.d_exp_gate_igs = alloc_gpu<float>(ne);
            dl.d_exp_up_p     = alloc_gpu<const uint8_t*>(ne);
            dl.d_exp_up_s     = alloc_gpu<const uint8_t*>(ne);
            dl.d_exp_up_igs   = alloc_gpu<float>(ne);
            dl.d_exp_down_p   = alloc_gpu<const uint8_t*>(ne);
            dl.d_exp_down_s   = alloc_gpu<const uint8_t*>(ne);
            dl.d_exp_down_igs = alloc_gpu<float>(ne);

            CUDA_CHECK(cudaMemcpy(dl.d_exp_gate_p,   h_gp.data(),   ne * sizeof(uint8_t*), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dl.d_exp_gate_s,   h_gs.data(),   ne * sizeof(uint8_t*), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dl.d_exp_gate_igs, h_gigs.data(), ne * sizeof(float),    cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dl.d_exp_up_p,     h_up.data(),   ne * sizeof(uint8_t*), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dl.d_exp_up_s,     h_us.data(),   ne * sizeof(uint8_t*), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dl.d_exp_up_igs,   h_uigs.data(), ne * sizeof(float),    cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dl.d_exp_down_p,   h_dp.data(),   ne * sizeof(uint8_t*), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dl.d_exp_down_s,   h_ds.data(),   ne * sizeof(uint8_t*), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dl.d_exp_down_igs, h_digs.data(), ne * sizeof(float),    cudaMemcpyHostToDevice));
        }

        // Allocate KV cache for this layer.
        // Global layers use Dynamic Paged KV (512 tok/page): ONE shared Tier-0 VRAM pool
        // (0 B extra VRAM vs max_slots==1) + lazy Tier-1 mapped pinned host RAM overflow.
        // Sliding-window layers remain contiguous ring buffers (slots >= 1 in mapped UVA host RAM).
        LayerKVCache& kv = kv_caches[l];
        kv.is_sliding    = !dl.is_global;
        kv.d_page_table  = nullptr;
        kv.d_k_page_ptrs = nullptr;
        kv.d_v_page_ptrs = nullptr;
        const size_t tok_tensor_bytes = TurboQuantConfig::token_tensor_bytes(kv_format, dl.n_kv_heads, dl.head_dim);
        if (!kv.is_sliding && use_paged_global_kv) {
            kv.cache_cap = max_seq;
            const size_t page_bytes = static_cast<size_t>(kGemma4KvPageTokens) * tok_tensor_bytes;
            const size_t pool_bytes = static_cast<size_t>(global_vram_pages) * page_bytes;
            void* k_base = nullptr;
            void* v_base = nullptr;
            CUDA_CHECK(cudaMalloc(&k_base, pool_bytes));
            CUDA_CHECK(cudaMalloc(&v_base, pool_bytes));
            total_gpu_bytes += 2ULL * pool_bytes;
            gpu_allocs.push_back(k_base);
            gpu_allocs.push_back(v_base);

            void** hk_ptrs = nullptr;
            void** hv_ptrs = nullptr;
            void*  dk_ptrs_raw = nullptr;
            void*  dv_ptrs_raw = nullptr;
            CUDA_CHECK(cudaHostAlloc(&hk_ptrs, static_cast<size_t>(kMaxGlobalPhysPages) * sizeof(void*), cudaHostAllocMapped));
            CUDA_CHECK(cudaHostAlloc(&hv_ptrs, static_cast<size_t>(kMaxGlobalPhysPages) * sizeof(void*), cudaHostAllocMapped));
            CUDA_CHECK(cudaHostGetDevicePointer(&dk_ptrs_raw, hk_ptrs, 0));
            CUDA_CHECK(cudaHostGetDevicePointer(&dv_ptrs_raw, hv_ptrs, 0));
            host_pinned_allocs.push_back(hk_ptrs);
            host_pinned_allocs.push_back(hv_ptrs);
            std::memset(hk_ptrs, 0, static_cast<size_t>(kMaxGlobalPhysPages) * sizeof(void*));
            std::memset(hv_ptrs, 0, static_cast<size_t>(kMaxGlobalPhysPages) * sizeof(void*));
            for (int p = 0; p < global_vram_pages; ++p) {
                hk_ptrs[p] = static_cast<uint8_t*>(k_base) + static_cast<size_t>(p) * page_bytes;
                hv_ptrs[p] = static_cast<uint8_t*>(v_base) + static_cast<size_t>(p) * page_bytes;
            }

            global_layer_indices.push_back(l);
            global_layer_page_bytes.push_back(page_bytes);
            h_k_page_ptrs.push_back(hk_ptrs);
            h_v_page_ptrs.push_back(hv_ptrs);
            d_k_page_ptrs.push_back(reinterpret_cast<void* const*>(dk_ptrs_raw));
            d_v_page_ptrs.push_back(reinterpret_cast<void* const*>(dv_ptrs_raw));

            kv.k_cache       = k_base;
            kv.v_cache       = v_base;
            kv.d_page_table  = d_global_page_table;
            kv.d_k_page_ptrs = d_k_page_ptrs.back();
            kv.d_v_page_ptrs = d_v_page_ptrs.back();

            if (total_kv_slots > 1) {
                for (int s = 0; s < total_kv_slots; ++s) {
                    LayerKVCache& skv = slot_kv_caches[static_cast<size_t>(s)][l];
                    skv.is_sliding    = false;
                    skv.cache_cap     = max_seq;
                    skv.k_cache       = k_base;
                    skv.v_cache       = v_base;
                    skv.d_page_table  = d_global_page_table
                                      + static_cast<size_t>(s) * static_cast<size_t>(global_max_logical_pages);
                    skv.d_k_page_ptrs = kv.d_k_page_ptrs;
                    skv.d_v_page_ptrs = kv.d_v_page_ptrs;
                }
            }
        } else if (!kv.is_sliding && total_kv_slots > 1) {
            const int slot_global_cap = std::max(64, (max_seq / total_kv_slots) & ~15);
            kv.cache_cap = slot_global_cap;
            const size_t slot_bytes  = static_cast<size_t>(slot_global_cap) * tok_tensor_bytes;
            const size_t total_bytes = slot_bytes * static_cast<size_t>(total_kv_slots);
            void* k_base = nullptr;
            void* v_base = nullptr;
            CUDA_CHECK(cudaMalloc(&k_base, total_bytes));
            CUDA_CHECK(cudaMalloc(&v_base, total_bytes));
            total_gpu_bytes += 2ULL * total_bytes;
            gpu_allocs.push_back(k_base);
            gpu_allocs.push_back(v_base);
            kv.k_cache = k_base;
            kv.v_cache = v_base;
            for (int s = 0; s < total_kv_slots; ++s) {
                LayerKVCache& skv = slot_kv_caches[static_cast<size_t>(s)][l];
                skv.is_sliding    = false;
                skv.cache_cap     = slot_global_cap;
                skv.k_cache       = static_cast<uint8_t*>(k_base) + static_cast<size_t>(s) * slot_bytes;
                skv.v_cache       = static_cast<uint8_t*>(v_base) + static_cast<size_t>(s) * slot_bytes;
                skv.d_page_table  = nullptr;
                skv.d_k_page_ptrs = nullptr;
                skv.d_v_page_ptrs = nullptr;
            }
        } else {
            kv.cache_cap = kv.is_sliding ? std::min(max_seq, cfg.sliding_window + chunk_cap) : max_seq;
            const size_t kv_bytes = static_cast<size_t>(kv.cache_cap) * tok_tensor_bytes;
            CUDA_CHECK(cudaMalloc(&kv.k_cache, kv_bytes));
            CUDA_CHECK(cudaMalloc(&kv.v_cache, kv_bytes));
            total_gpu_bytes += 2ULL * kv_bytes;
            gpu_allocs.push_back(kv.k_cache);
            gpu_allocs.push_back(kv.v_cache);
            if (total_kv_slots > 1) {
                const char* zev = std::getenv("ZAKO_ZERO_EXTRA_VRAM");
                bool use_uva_extra = (zev == nullptr || std::string(zev) != "0");
                slot_kv_caches[0][l] = kv;
                for (int s = 1; s < total_kv_slots; ++s) {
                    LayerKVCache& skv = slot_kv_caches[static_cast<size_t>(s)][l];
                    skv.is_sliding    = kv.is_sliding;
                    skv.cache_cap     = kv.cache_cap;
                    skv.d_page_table  = nullptr;
                    skv.d_k_page_ptrs = nullptr;
                    skv.d_v_page_ptrs = nullptr;
                    if (use_uva_extra) {
                        void* hk = nullptr;
                        void* hv = nullptr;
                        CUDA_CHECK(cudaHostAlloc(&hk, kv_bytes, cudaHostAllocMapped));
                        CUDA_CHECK(cudaHostAlloc(&hv, kv_bytes, cudaHostAllocMapped));
                        CUDA_CHECK(cudaHostGetDevicePointer(&skv.k_cache, hk, 0));
                        CUDA_CHECK(cudaHostGetDevicePointer(&skv.v_cache, hv, 0));
                        host_pinned_allocs.push_back(hk);
                        host_pinned_allocs.push_back(hv);
                    } else {
                        CUDA_CHECK(cudaMalloc(&skv.k_cache, kv_bytes));
                        CUDA_CHECK(cudaMalloc(&skv.v_cache, kv_bytes));
                        total_gpu_bytes += 2ULL * kv_bytes;
                        gpu_allocs.push_back(skv.k_cache);
                        gpu_allocs.push_back(skv.v_cache);
                    }
                }
            }
        }
    }

    if (has_assistant) {
        int last_sliding = -1;
        int last_global  = -1;
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            if (layers[l].is_global) last_global = l;
            else last_sliding = l;
        }
        int sl_kvh = (last_sliding >= 0) ? layers[last_sliding].n_kv_heads : cfg.num_key_value_heads;
        int gl_kvh = (last_global  >= 0) ? layers[last_global].n_kv_heads  : cfg.num_global_kv_heads;
        assistant.bind_backbone_kv_layout(last_sliding, last_global, sl_kvh, gl_kvh);
    }

    if (use_paged_global_kv && !global_layer_indices.empty()) {
        size_t bytes_per_page_all_layers = 0;
        for (size_t pb : global_layer_page_bytes) {
            bytes_per_page_all_layers += 2ULL * pb;
        }
        const bool dyn_kv = zako_kv::is_dynamic_kv_enabled();
        dynamic_kv_uses_async_pool = false;
        if (dyn_kv) {
            int mem_pool_supported = 0;
            if (cudaDeviceGetAttribute(&mem_pool_supported, cudaDevAttrMemoryPoolsSupported, 0) == cudaSuccess &&
                mem_pool_supported) {
                cudaMemPool_t pool = nullptr;
                if (cudaDeviceGetDefaultMemPool(&pool, 0) == cudaSuccess && pool != nullptr) {
                    uint64_t zero_thresh = 0;
                    cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &zero_thresh);
                    dynamic_kv_uses_async_pool = true;
                }
            }
        }
        global_kv_pool.init(
            kGemma4KvPageTokens,
            total_kv_slots,
            global_max_logical_pages,
            global_vram_pages,
            /*slab_pages=*/16,
            bytes_per_page_all_layers,
            [this, dyn_kv](int32_t first_phys_page, int32_t num_pages) -> bool {
                if (first_phys_page < 0 || num_pages <= 0 ||
                    first_phys_page + num_pages > kMaxGlobalPhysPages) {
                    return false;
                }
                const size_t n_gl = global_layer_indices.size();
                if (dyn_kv && dynamic_kv_uses_async_pool) {
                    DynamicKvSlab slab;
                    slab.is_async_vram = true;
                    slab.ptrs.reserve(n_gl * 2);
                    bool vram_ok = true;
                    for (size_t g = 0; g < n_gl; ++g) {
                        const size_t pb = global_layer_page_bytes[g];
                        const size_t slab_bytes = static_cast<size_t>(num_pages) * pb;
                        void* dk = nullptr;
                        void* dv = nullptr;
                        if (cudaMallocAsync(&dk, slab_bytes, stream) != cudaSuccess) {
                            vram_ok = false;
                            break;
                        }
                        slab.ptrs.push_back(dk);
                        if (cudaMallocAsync(&dv, slab_bytes, stream) != cudaSuccess) {
                            vram_ok = false;
                            break;
                        }
                        slab.ptrs.push_back(dv);
                    }
                    if (vram_ok) {
                        for (size_t g = 0; g < n_gl; ++g) {
                            const size_t pb = global_layer_page_bytes[g];
                            uint8_t* dk = static_cast<uint8_t*>(slab.ptrs[2 * g]);
                            uint8_t* dv = static_cast<uint8_t*>(slab.ptrs[2 * g + 1]);
                            for (int i = 0; i < num_pages; ++i) {
                                h_k_page_ptrs[g][first_phys_page + i] = dk + static_cast<size_t>(i) * pb;
                                h_v_page_ptrs[g][first_phys_page + i] = dv + static_cast<size_t>(i) * pb;
                            }
                        }
                        dynamic_kv_slabs[first_phys_page] = std::move(slab);
                        return true;
                    }
                    for (void* p : slab.ptrs) {
                        cudaFreeAsync(p, stream);
                    }
                    cudaGetLastError(); // clear async VRAM OOM before host pinned fallback
                }
                std::vector<void*> newly_alloced;
                newly_alloced.reserve(n_gl * 2);
                for (size_t g = 0; g < n_gl; ++g) {
                    const size_t pb = global_layer_page_bytes[g];
                    const size_t slab_bytes = static_cast<size_t>(num_pages) * pb;
                    void* hk = nullptr;
                    void* hv = nullptr;
                    void* dk = nullptr;
                    void* dv = nullptr;
                    if (cudaHostAlloc(&hk, slab_bytes, cudaHostAllocMapped) != cudaSuccess) {
                        for (void* p : newly_alloced) cudaFreeHost(p);
                        return false;
                    }
                    newly_alloced.push_back(hk);
                    if (cudaHostAlloc(&hv, slab_bytes, cudaHostAllocMapped) != cudaSuccess) {
                        for (void* p : newly_alloced) cudaFreeHost(p);
                        return false;
                    }
                    newly_alloced.push_back(hv);
                    if (cudaHostGetDevicePointer(&dk, hk, 0) != cudaSuccess ||
                        cudaHostGetDevicePointer(&dv, hv, 0) != cudaSuccess) {
                        for (void* p : newly_alloced) cudaFreeHost(p);
                        return false;
                    }
                    for (int i = 0; i < num_pages; ++i) {
                        h_k_page_ptrs[g][first_phys_page + i] = static_cast<uint8_t*>(dk) + static_cast<size_t>(i) * pb;
                        h_v_page_ptrs[g][first_phys_page + i] = static_cast<uint8_t*>(dv) + static_cast<size_t>(i) * pb;
                    }
                }
                if (dyn_kv) {
                    DynamicKvSlab slab;
                    slab.is_async_vram = false;
                    slab.ptrs = std::move(newly_alloced);
                    dynamic_kv_slabs[first_phys_page] = std::move(slab);
                } else {
                    for (void* p : newly_alloced) {
                        host_pinned_allocs.push_back(p);
                    }
                }
                return true;
            });
        if (dyn_kv) {
            global_kv_pool.set_free_host_slab_callback(
                [this](int32_t first_phys_page, int32_t num_pages) {
                    auto it = dynamic_kv_slabs.find(first_phys_page);
                    if (it == dynamic_kv_slabs.end()) return;
                    if (stream) {
                        cudaStreamSynchronize(stream);
                    } else {
                        cudaDeviceSynchronize();
                    }
                    const size_t n_gl = global_layer_indices.size();
                    for (size_t g = 0; g < n_gl; ++g) {
                        for (int i = 0; i < num_pages; ++i) {
                            if (first_phys_page + i < kMaxGlobalPhysPages) {
                                h_k_page_ptrs[g][first_phys_page + i] = nullptr;
                                h_v_page_ptrs[g][first_phys_page + i] = nullptr;
                            }
                        }
                    }
                    const bool was_async = it->second.is_async_vram;
                    for (void* p : it->second.ptrs) {
                        if (!p) continue;
                        if (was_async) {
                            cudaFreeAsync(p, stream);
                        } else {
                            cudaFreeHost(p);
                        }
                    }
                    dynamic_kv_slabs.erase(it);
                    if (was_async) {
                        if (stream) cudaStreamSynchronize(stream);
                        cudaMemPool_t pool = nullptr;
                        if (cudaDeviceGetDefaultMemPool(&pool, 0) == cudaSuccess && pool != nullptr) {
                            cudaMemPoolTrimTo(pool, 0);
                        }
                    }
                });
        }
    }

    // Configure in-place prefix KV cache (tracks sliding ring-buffer capacity)
    int sliding_cache_cap = std::min(max_seq, cfg.sliding_window + chunk_cap);
    prefix_cache.configure(cfg.sliding_window, sliding_cache_cap);
    prefix_cache.load_env_override();
    if (total_kv_slots > 1) {
        slot_prefix_caches.resize(static_cast<size_t>(total_kv_slots));
        for (int s = 0; s < total_kv_slots; ++s) {
            slot_prefix_caches[static_cast<size_t>(s)].configure(cfg.sliding_window, sliding_cache_cap);
            slot_prefix_caches[static_cast<size_t>(s)].load_env_override();
        }
    }

    // Scratch allocations
    d_token_ids     = alloc_gpu<int32_t>(chunk_cap);
    d_bidir_max_pos = alloc_gpu<int32_t>(chunk_cap);
    d_pos           = alloc_gpu<int32_t>(1);
    d_h            = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.hidden_size);
    d_h_norm       = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.hidden_size);
    d_q            = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * max_q_dim);
    d_k            = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * max_kv_dim);
    d_v            = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * max_kv_dim);
    d_attn_out     = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * max_q_dim);
    d_o_out        = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.hidden_size);
    d_mlp_gate     = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.intermediate_size);
    d_mlp_up       = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.intermediate_size);
    d_mlp_act      = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.intermediate_size);
    d_mlp_out      = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.hidden_size);
    if (cfg.num_experts > 0) {
        d_moe_out       = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.hidden_size);
        d_exp_act       = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts * cfg.moe_intermediate_size);
        d_exp_down_out  = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts * cfg.hidden_size);
        d_exp_counts    = alloc_gpu<int32_t>(cfg.num_experts);
        d_exp_offsets   = alloc_gpu<int32_t>(cfg.num_experts);
        d_exp_slots     = alloc_gpu<int32_t>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts);
        d_exp_inv_slots = alloc_gpu<int32_t>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts);
        d_exp_x_bf16    = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts * cfg.hidden_size);
        d_exp_gate_buf  = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts * cfg.moe_intermediate_size);
        d_exp_up_buf    = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts * cfg.moe_intermediate_size);
        d_exp_act_bf16  = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts * cfg.moe_intermediate_size);
        CUDA_CHECK(cudaHostAlloc(&h_exp_counts_pinned,  static_cast<size_t>(cfg.num_experts) * sizeof(int32_t), cudaHostAllocDefault));
        host_pinned_allocs.push_back(h_exp_counts_pinned);
        CUDA_CHECK(cudaHostAlloc(&h_exp_offsets_pinned, static_cast<size_t>(cfg.num_experts) * sizeof(int32_t), cudaHostAllocDefault));
        host_pinned_allocs.push_back(h_exp_offsets_pinned);
    }

    size_t max_w_elems = std::max({
        static_cast<size_t>(max_q_dim) * cfg.hidden_size,
        static_cast<size_t>(cfg.hidden_size) * max_q_dim,
        static_cast<size_t>(cfg.intermediate_size) * cfg.hidden_size
    });
    size_t max_x_dim = std::max({cfg.hidden_size, max_q_dim, cfg.intermediate_size});
    d_w_bf16       = alloc_gpu<__nv_bfloat16>(max_w_elems);
    d_x_bf16       = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(chunk_cap) * max_x_dim);

    logits_batch_cap = has_assistant ? 16 : 1;
    if (cfg.num_experts > 0) {
        d_router_logits  = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.num_experts);
        d_topk_ids       = alloc_gpu<int32_t>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts);
        d_topk_weights   = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts);
    }
    d_logits         = alloc_gpu<float>(static_cast<size_t>(logits_batch_cap) * cfg.vocab_size);
    d_argmax_vals    = alloc_gpu<float>(static_cast<size_t>(logits_batch_cap) * 256);
    d_argmax_idxs    = alloc_gpu<int32_t>(static_cast<size_t>(logits_batch_cap) * 256);
    d_argmax_out     = alloc_gpu<int32_t>(logits_batch_cap);
    d_topk_stage1_vals = alloc_gpu<float>(static_cast<size_t>(logits_batch_cap) * kTopKBlocks * kTopKMax);
    d_topk_stage1_idxs = alloc_gpu<int32_t>(static_cast<size_t>(logits_batch_cap) * kTopKBlocks * kTopKMax);
    d_topk_out_vals    = alloc_gpu<float>(static_cast<size_t>(logits_batch_cap) * kTopKMax);
    d_topk_out_idxs    = alloc_gpu<int32_t>(static_cast<size_t>(logits_batch_cap) * kTopKMax);
    pen_cap            = 32768;
    d_pen_ids          = alloc_gpu<int32_t>(static_cast<size_t>(pen_cap));
    d_pen_cnts         = alloc_gpu<int32_t>(static_cast<size_t>(pen_cap));
    d_draft_ids        = alloc_gpu<int32_t>(static_cast<size_t>(logits_batch_cap));
    CUDA_CHECK(cudaHostAlloc(&h_pen_ids_pinned,   static_cast<size_t>(pen_cap) * sizeof(int32_t), cudaHostAllocDefault));
    host_pinned_allocs.push_back(h_pen_ids_pinned);
    CUDA_CHECK(cudaHostAlloc(&h_pen_cnts_pinned,  static_cast<size_t>(pen_cap) * sizeof(int32_t), cudaHostAllocDefault));
    host_pinned_allocs.push_back(h_pen_cnts_pinned);
    CUDA_CHECK(cudaHostAlloc(&h_draft_ids_pinned, static_cast<size_t>(logits_batch_cap) * sizeof(int32_t), cudaHostAllocDefault));
    host_pinned_allocs.push_back(h_draft_ids_pinned);
    if (const char* env_cpu_topk = std::getenv("ZAKO_GEMMA4_TOPK_CPU")) {
        if (std::string(env_cpu_topk) == "1") apx_gpu_topk = false;
    }
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    {
        cudaDeviceProp dp{};
        CUDA_CHECK(cudaGetDeviceProperties(&dp, 0));
        const char* apx_force = std::getenv("ZAKO_APX_FORCE");
        auto hw_prof = bw_contract::HardwareProfile::detect(
            dp.totalGlobalMem >> 20, std::getenv("ZAKO_PROFILE"), dp.major, dp.minor, dp.integrated != 0);
        auto dense_p = bw_contract::select_apx_precision(
            hw_prof.tier, bw_contract::ApxOperator::DENSE_LINEAR, bw_contract::ApxPhase::PREFILL, 256, max_seq, apx_force);
        auto attn_p = bw_contract::select_apx_precision(
            hw_prof.tier, bw_contract::ApxOperator::ATTN_QKV_O, bw_contract::ApxPhase::PREFILL, 256, max_seq, apx_force);
        bool env_nvfp4_on = (dense_p == bw_contract::ApxPrecision::NVFP4_E2M1);
        if (const char* e = std::getenv("ZAKO_GEMMA4_APX_NVFP4")) {
            if (std::string(e) == "0") env_nvfp4_on = false;
            else if (std::string(e) == "1") env_nvfp4_on = true;
        }
        bool env_fp8_on = (attn_p == bw_contract::ApxPrecision::FP8_E4M3);
        if (const char* e = std::getenv("ZAKO_GEMMA4_APX_FP8")) {
            if (std::string(e) == "0") env_fp8_on = false;
            else if (std::string(e) == "1") env_fp8_on = true;
        }
        if (dp.major >= 10 && (env_nvfp4_on || env_fp8_on)) {
            if (cublasLtCreate(&cublas_lt) == CUBLAS_STATUS_SUCCESS) {
                d_lt_ws = alloc_gpu<uint8_t>(kLtWsBytes);
                cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
                if (env_nvfp4_on) {
                    size_t max_n_pad = ((std::max({cfg.hidden_size, cfg.intermediate_size, cfg.moe_intermediate_size}) + 127) / 128) * 128;
                    size_t max_k_pad = ((((std::max({cfg.hidden_size, cfg.intermediate_size, cfg.moe_intermediate_size}) / 16) + 3) / 4) * 4);
                    size_t max_b_pad = ((chunk_cap + 127) / 128) * 128;
                    d_w_scale_swiz = alloc_gpu<uint8_t>(max_n_pad * max_k_pad);
                    d_x_scale_swiz = alloc_gpu<uint8_t>(max_b_pad * max_k_pad);
                    if (cfg.num_experts > 0) {
                        size_t exp_y_rows = static_cast<size_t>((chunk_cap + 15) & ~15);
                        d_exp_y_pad    = alloc_gpu<float>(exp_y_rows * std::max(cfg.hidden_size, cfg.moe_intermediate_size));
                    }
                    if (cublasLtMatmulDescCreate(&lt_nvfp4_op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
                        cublasLtMatmulDescSetAttribute(lt_nvfp4_op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
                        cublasLtMatmulDescSetAttribute(lt_nvfp4_op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
                        cublasLtMatmulMatrixScale_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
                        cublasLtMatmulDescSetAttribute(lt_nvfp4_op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode));
                        cublasLtMatmulDescSetAttribute(lt_nvfp4_op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode));
                        cublasLtMatmulDescSetAttribute(lt_nvfp4_op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_w_scale_swiz, sizeof(d_w_scale_swiz));
                        cublasLtMatmulDescSetAttribute(lt_nvfp4_op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_x_scale_swiz, sizeof(d_x_scale_swiz));
                        apx_nvfp4_prefill = true;

                        // Load-time NVFP4 scale pre-swizzle for static shared/dense MLP weights.
                        // Aligned tensors (N%128==0 && (K/16)%4==0, e.g., dense 12B & 26B mlp_down)
                        // swizzle in-place (0 extra VRAM); padded tensors allocate exact-size buffers.
                        auto& sc = detail::engine_aux(this).nvfp4_scales;
                        sc = detail::Nvfp4ScaleCache{};
                        auto pre_swizzle_linear = [&](const DeviceLinearNVFP4& w) {
                            if (!w.weight_scale || w.N <= 0 || w.K <= 0) return;
                            if ((w.N & 15) != 0 || (w.K & 63) != 0) return;
                            if (sc.swizzled_ptr.count(w.weight_scale)) return;
                            const size_t swiz_bytes = nvfp4_swizzled_scale_bytes(w.N, w.K);
                            if (nvfp4_can_swizzle_inplace(w.N, w.K)) {
                                launch_swizzle_nvfp4_scales(w.weight_scale, d_w_scale_swiz, w.N, w.K >> 4, stream);
                                CUDA_CHECK(cudaMemcpyAsync(w.weight_scale, d_w_scale_swiz, swiz_bytes,
                                                           cudaMemcpyDeviceToDevice, stream));
                                sc.swizzled_ptr.emplace(w.weight_scale, w.weight_scale);
                                sc.inplace_count++;
                            } else {
                                uint8_t* dst = alloc_gpu<uint8_t>(swiz_bytes);
                                launch_swizzle_nvfp4_scales(w.weight_scale, dst, w.N, w.K >> 4, stream);
                                sc.swizzled_ptr.emplace(w.weight_scale, dst);
                                sc.extra_vram_bytes += swiz_bytes;
                                sc.outofplace_count++;
                            }
                        };
                        for (const auto& dl : layers) {
                            pre_swizzle_linear(dl.mlp_gate);
                            pre_swizzle_linear(dl.mlp_up);
                            pre_swizzle_linear(dl.mlp_down);
                        }
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        std::fprintf(stderr,
                            "[zako-gemma4] Pre-swizzled static NVFP4 scales: inplace=%d outofplace=%d extra_vram=%.2fMiB\n",
                            sc.inplace_count, sc.outofplace_count,
                            static_cast<double>(sc.extra_vram_bytes) / (1024.0 * 1024.0));
                    }
                }
                if (env_fp8_on) {
                    d_one_f32        = alloc_gpu<float>(1);
                    d_x_fp8_scale    = alloc_gpu<float>(1);
                    d_x_fp8_amax_u32 = alloc_gpu<uint32_t>(1);
                    float one_val = 1.0f;
                    CUDA_CHECK(cudaMemcpy(d_one_f32, &one_val, sizeof(float), cudaMemcpyHostToDevice));
                    if (cublasLtMatmulDescCreate(&lt_fp8_op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
                        cublasLtMatmulDescSetAttribute(lt_fp8_op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
                        cublasLtMatmulDescSetAttribute(lt_fp8_op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
                        cublasLtMatmulDescSetAttribute(lt_fp8_op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_one_f32, sizeof(d_one_f32));
                        cublasLtMatmulDescSetAttribute(lt_fp8_op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_x_fp8_scale, sizeof(d_x_fp8_scale));
                        apx_fp8_prefill = true;
                    }
                }
            }
        }
    }
#endif
    {
        auto& aux = detail::engine_aux(this);
        if (const char* e = std::getenv("ZAKO_GEMMA4_PROFILE_NS")) {
            aux.profiler.enabled = (std::string(e) == "1");
        }
        if (const char* e = std::getenv("ZAKO_GEMMA4_MOE_GROUPED_MAX_B")) {
            int v = std::atoi(e);
            if (v >= 0) aux.moe_grouped_max_b = v;
        }
    }
    int max_q_heads  = 16;
    for (const auto& dl : layers) {
        max_q_heads = std::max(max_q_heads, dl.q_proj.N / std::max(1, dl.head_dim));
    }
    int split_bh_cap = 16 * max_q_heads;
    d_attn_split_m   = alloc_gpu<float>(static_cast<size_t>(split_bh_cap) * 16);
    d_attn_split_l   = alloc_gpu<float>(static_cast<size_t>(split_bh_cap) * 16);
    d_attn_split_out = alloc_gpu<float>(static_cast<size_t>(split_bh_cap) * 16 * cfg.global_head_dim);
    // cuBLAS BF16 TensorCore Tiled FlashAttention scratch
    int max_kv_heads = 1;
    for (const auto& dl : layers) max_kv_heads = std::max(max_kv_heads, dl.n_kv_heads);
    d_fa_q_bf16 = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(max_q_heads) * kFaQBlk * cfg.global_head_dim);
    d_fa_k_bf16 = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(max_kv_heads) * kFaKBlk * cfg.global_head_dim);
    d_fa_v_bf16 = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(max_kv_heads) * kFaKBlk * cfg.global_head_dim);
    d_fa_s_f32  = alloc_gpu<float>(static_cast<size_t>(max_q_heads) * kFaQBlk * kFaKBlk);
    d_fa_p_bf16 = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(max_q_heads) * kFaQBlk * kFaKBlk);
    d_fa_o_f32  = alloc_gpu<float>(static_cast<size_t>(max_q_heads) * kFaQBlk * cfg.global_head_dim);
    d_fa_m_f32  = alloc_gpu<float>(static_cast<size_t>(max_q_heads) * kFaQBlk);
    d_fa_l_f32  = alloc_gpu<float>(static_cast<size_t>(max_q_heads) * kFaQBlk);
    if (use_q4_lmhead) {
        int n_groups = cfg.hidden_size >> 5;
        d_lm_head_q4    = alloc_gpu<uint8_t>(static_cast<size_t>(cfg.vocab_size) * (cfg.hidden_size / 2));
        d_lm_head_scale = alloc_gpu<__half>(static_cast<size_t>(cfg.vocab_size) * n_groups);
        int64_t total_g = static_cast<int64_t>(cfg.vocab_size) * n_groups;
        int qblocks = static_cast<int>((total_g + 255) / 256);
        quantize_bf16_to_q4_kernel<<<qblocks, 256, 0, stream>>>(
            d_embed_tokens, d_lm_head_q4, d_lm_head_scale, cfg.vocab_size, cfg.hidden_size);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Wave 1: Allocate FlashDecoding Split-KV scratch once at init (CUDA-graph safe, ~2.25 MiB)
    {
        constexpr int kFlashSplitsCap = 64;
        CUDA_CHECK(flash_decode_scratch.allocate(
            1, max_q_heads, cfg.global_head_dim, kFlashSplitsCap, max_kv_heads, max_seq));
        total_gpu_bytes += static_cast<size_t>(max_q_heads) * kFlashSplitsCap * cfg.global_head_dim * sizeof(float)
                         + static_cast<size_t>(max_q_heads) * kFlashSplitsCap * 2 * sizeof(float)
                         + static_cast<size_t>(max_kv_heads) * flash_decode_scratch.max_blocks * 8ULL;
    }
    // Wave 1: Allocate GPU grammar mask buffer (~32 KiB per slot)
    CUDA_CHECK(grammar_mask_buf.allocate(cfg.vocab_size, std::max(1, total_kv_slots)));
    total_gpu_bytes += static_cast<size_t>(grammar_mask_buf.max_slots()) * grammar_mask_buf.slot_bytes();

    size_t mem_free = 0, mem_total = 0;
    cudaMemGetInfo(&mem_free, &mem_total);
    double used_gib   = static_cast<double>(mem_total - mem_free) / (1024.0 * 1024.0 * 1024.0);
    double total_gib  = static_cast<double>(mem_total) / (1024.0 * 1024.0 * 1024.0);
    double engine_gib = static_cast<double>(total_gpu_bytes) / (1024.0 * 1024.0 * 1024.0);
    double engine_mib = static_cast<double>(total_gpu_bytes) / (1024.0 * 1024.0);
    size_t host_kv_cap_mib = use_paged_global_kv ? (global_kv_pool.mem_guard().cap_bytes() >> 20) : 0ULL;
    std::fprintf(stderr,
        "[zako-gemma4] Loaded %s: layers=%d hidden=%d vocab=%d experts=%d(top-%d) kv=%s max_seq=%d slots=%d parked=%d paged_kv=%d host_kv_cap_mib=%zu flash_decode=%d uva_spill=%d engine_vram=%.2fMiB(%.2fGiB) uva_host=%.2fMiB cap=%.2fMiB cuda_used=%.2f/%.2fGiB\n",
        model_path.c_str(), cfg.num_hidden_layers, cfg.hidden_size, cfg.vocab_size,
        cfg.num_experts, cfg.top_k_experts, kv_format_name(kv_format), max_seq,
        max_batch_slots, max_parked_slots, use_paged_global_kv ? 1 : 0, host_kv_cap_mib,
        use_flash_decode ? 1 : 0, uva_spill_active ? 1 : 0,
        engine_mib, engine_gib,
        static_cast<double>(uva_allocator.uva_host_bytes) / (1024.0 * 1024.0),
        static_cast<double>(vram_cap_bytes) / (1024.0 * 1024.0),
        used_gib, total_gib);
    return true;
}

} // namespace gemma4
