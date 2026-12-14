#include "gemma4_format.hpp"
#include "gemma4_kernels.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "[zako-gemma4] CUDA error at %s:%d: %s\n",              \
                         __FILE__, __LINE__, cudaGetErrorString(err__));                 \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

namespace gemma4 {

static inline float bf16_bits_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static float read_scalar_tensor(const G4TensorView& tv, float fallback) {
    if (!tv.valid() || tv.nbytes == 0) return fallback;
    auto dt = static_cast<G4DType>(tv.dtype);
    if (dt == G4DType::F32 && tv.nbytes >= 4) {
        float v = fallback;
        std::memcpy(&v, tv.data, sizeof(float));
        return v;
    }
    if (dt == G4DType::BF16 && tv.nbytes >= 2) {
        uint16_t b = 0;
        std::memcpy(&b, tv.data, sizeof(uint16_t));
        return bf16_bits_to_f32(b);
    }
    if (dt == G4DType::F16 && tv.nbytes >= 2) {
        __half h;
        std::memcpy(&h, tv.data, sizeof(__half));
        return __half2float(h);
    }
    return fallback;
}

struct DeviceLinearF8 {
    uint8_t*       weight = nullptr; // [N, K] F8_E4M3
    __nv_bfloat16* scale  = nullptr; // [N] BF16
    int N = 0;
    int K = 0;
};

struct DeviceLinearNVFP4 {
    uint8_t* weight_packed    = nullptr; // [N, K/2] U8
    uint8_t* weight_scale     = nullptr; // [N, K/16] F8_E4M3
    float    inv_global_scale = 1.0f;
    int N = 0;
    int K = 0;
};

struct DeviceExpert {
    DeviceLinearNVFP4 gate;
    DeviceLinearNVFP4 up;
    DeviceLinearNVFP4 down;
};

struct DeviceLayer {
    bool  is_global  = false;
    int   head_dim   = 256;
    int   n_kv_heads = 8;
    int   rotary_dim = 256;
    float rope_theta = 10000.0f;

    __nv_bfloat16* input_layernorm       = nullptr;
    __nv_bfloat16* post_attn_layernorm   = nullptr;
    __nv_bfloat16* pre_ff_layernorm      = nullptr;
    __nv_bfloat16* post_ff_layernorm_1   = nullptr;
    __nv_bfloat16* pre_ff_layernorm_2    = nullptr;
    __nv_bfloat16* post_ff_layernorm_2   = nullptr;
    __nv_bfloat16* post_ff_layernorm     = nullptr;
    float          layer_scalar          = 1.0f;

    __nv_bfloat16* q_norm                = nullptr;
    __nv_bfloat16* k_norm                = nullptr;

    DeviceLinearF8 q_proj;
    DeviceLinearF8 k_proj;
    DeviceLinearF8 v_proj; // nullptr on global K==V layers
    DeviceLinearF8 o_proj;
    float          k_scale = 1.0f;
    float          v_scale = 1.0f;

    DeviceLinearNVFP4 mlp_gate;
    DeviceLinearNVFP4 mlp_up;
    DeviceLinearNVFP4 mlp_down;

    __nv_bfloat16* router_scale            = nullptr; // [hidden]
    __nv_bfloat16* router_proj             = nullptr; // [num_experts, hidden]
    __nv_bfloat16* router_per_expert_scale = nullptr; // [num_experts]
    std::vector<DeviceExpert> experts;
};

struct LayerKVCache {
    void* k_cache   = nullptr; // uint8_t* (FP8) or __nv_bfloat16* (BF16)
    void* v_cache   = nullptr;
    int   cache_cap = 0;
    bool  is_sliding = true;
};

class Gemma4Engine {
public:
    Gemma4Config cfg;
    int          max_seq     = 8192;
    bool         use_fp8_kv  = true;
    int          chunk_cap   = 64;

    G4MmapFile   model_file;
    G4MmapFile   assistant_file;
    bool         has_assistant = false;

    cudaStream_t stream = nullptr;

    // GPU allocations tracked for clean teardown
    std::vector<void*> gpu_allocs;
    uint8_t*           d_weight_slab = nullptr;

    __nv_bfloat16* d_embed_tokens = nullptr;
    __nv_bfloat16* d_final_norm   = nullptr;
    std::vector<DeviceLayer>  layers;
    std::vector<LayerKVCache> kv_caches;

    // Scratch buffers
    int32_t* d_token_ids    = nullptr; // [chunk_cap]
    float*   d_h            = nullptr; // [chunk_cap, hidden]
    float*   d_h_norm       = nullptr; // [chunk_cap, hidden]
    float*   d_q            = nullptr; // [chunk_cap, max_q_dim]
    float*   d_k            = nullptr; // [chunk_cap, max_kv_dim]
    float*   d_v            = nullptr; // [chunk_cap, max_kv_dim]
    float*   d_attn_out     = nullptr; // [chunk_cap, max_q_dim]
    float*   d_o_out        = nullptr; // [chunk_cap, hidden]
    float*   d_mlp_gate     = nullptr; // [chunk_cap, intermediate]
    float*   d_mlp_up       = nullptr; // [chunk_cap, intermediate]
    float*   d_mlp_act      = nullptr; // [chunk_cap, intermediate]
    float*   d_mlp_out      = nullptr; // [chunk_cap, hidden]
    float*   d_moe_out      = nullptr; // [chunk_cap, hidden]
    float*   d_exp_gate     = nullptr; // [moe_intermediate]
    float*   d_exp_up       = nullptr; // [moe_intermediate]
    float*   d_exp_act      = nullptr; // [moe_intermediate]
    int32_t* d_topk_ids     = nullptr; // [chunk_cap, top_k]
    float*   d_topk_weights = nullptr; // [chunk_cap, top_k]
    float*   d_logits       = nullptr; // [vocab_size]
    float*   d_argmax_vals  = nullptr; // [256]
    int32_t* d_argmax_idxs  = nullptr; // [256]
    int32_t* d_argmax_out   = nullptr; // [1]

    std::vector<int32_t> h_topk_ids;
    std::vector<float>   h_topk_weights;
    std::vector<float>   h_logits;

    ~Gemma4Engine() {
        if (stream) cudaStreamDestroy(stream);
        for (void* p : gpu_allocs) {
            if (p) cudaFree(p);
        }
    }

    template <typename T>
    T* alloc_gpu(size_t count) {
        T* ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
        gpu_allocs.push_back(ptr);
        return ptr;
    }

    template <typename T>
    T* upload_tensor(const G4TensorView& tv, bool required, const std::string& label) {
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
        gpu_allocs.push_back(d_ptr);
        return static_cast<T*>(d_ptr);
    }

    void load_weight_slab_streaming() {
        const uint64_t payload_sz = model_file.payload_size();
        if (payload_sz == 0) return;

        CUDA_CHECK(cudaMalloc(&d_weight_slab, payload_sz));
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
    }

    G4TensorView find_any(const std::string& a, const std::string& b = "") const {
        G4TensorView v = model_file.find_flex(a);
        if (v.valid() || b.empty()) return v;
        return model_file.find_flex(b);
    }

    DeviceLinearF8 load_linear_f8(const std::string& hf_prefix, const std::string& short_name, bool required) {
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

    DeviceLinearNVFP4 load_linear_nvfp4(const std::string& hf_prefix, const std::string& short_base, bool required) {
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

    bool load(const std::string& model_path, const std::string& assistant_path,
              int max_seq_in, bool fp8_kv) {
        max_seq    = std::max(64, max_seq_in);
        use_fp8_kv = fp8_kv;

        std::string err;
        if (!model_file.open_file(model_path, &err)) {
            std::fprintf(stderr, "[zako-gemma4] %s\n", err.c_str());
            return false;
        }

        if (!assistant_path.empty()) {
            std::string aerr;
            if (assistant_file.open_file(assistant_path, &aerr)) {
                has_assistant = true;
                std::fprintf(stderr, "[zako-gemma4] Loaded assistant: %s (%u tensors)\n",
                             assistant_path.c_str(), assistant_file.header().n_tensors);
            } else {
                std::fprintf(stderr, "[zako-gemma4] Warning: assistant not loaded (%s); falling back to nospec\n",
                             aerr.c_str());
            }
        }

        CUDA_CHECK(cudaStreamCreate(&stream));

        auto t_load0 = std::chrono::steady_clock::now();
        load_weight_slab_streaming();
        double load_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
        std::fprintf(stderr, "[zako-gemma4] Streamed %.2f GiB weight slab to GPU in %.2fs\n",
                     static_cast<double>(model_file.payload_size()) / (1024.0 * 1024.0 * 1024.0), load_sec);

        // Infer core dimensions from embed_tokens if present
        G4TensorView emb_tv = find_any("embed_tokens", "embed_tokens.weight");
        if (!emb_tv.valid()) {
            std::fprintf(stderr, "[zako-gemma4] Missing embed_tokens in %s\n", model_path.c_str());
            return false;
        }
        if (emb_tv.ndim >= 2) {
            cfg.vocab_size  = static_cast<int>(emb_tv.shape[0]);
            cfg.hidden_size = static_cast<int>(emb_tv.shape[1]);
        }
        d_embed_tokens = upload_tensor<__nv_bfloat16>(emb_tv, true, "embed_tokens");
        d_final_norm   = upload_tensor<__nv_bfloat16>(find_any("norm", "norm.weight"), true, "norm");

        // Detect number of layers present (supports both L{i}.* and layers.{i}.*)
        int detected_layers = 0;
        while (find_any("L" + std::to_string(detected_layers) + ".input_layernorm",
                        "layers." + std::to_string(detected_layers) + ".input_layernorm.weight").valid()) {
            ++detected_layers;
        }
        if (detected_layers > 0) cfg.num_hidden_layers = detected_layers;

        layers.resize(cfg.num_hidden_layers);
        kv_caches.resize(cfg.num_hidden_layers);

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
                if (s_gp.valid()) {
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
            }

            // Allocate KV cache for this layer
            LayerKVCache& kv = kv_caches[l];
            kv.is_sliding = !dl.is_global;
            kv.cache_cap  = kv.is_sliding ? std::min(max_seq, cfg.sliding_window) : max_seq;
            size_t kv_elems = static_cast<size_t>(kv.cache_cap) * dl.n_kv_heads * dl.head_dim;
            size_t elem_sz  = use_fp8_kv ? sizeof(uint8_t) : sizeof(__nv_bfloat16);
            CUDA_CHECK(cudaMalloc(&kv.k_cache, kv_elems * elem_sz));
            CUDA_CHECK(cudaMalloc(&kv.v_cache, kv_elems * elem_sz));
            gpu_allocs.push_back(kv.k_cache);
            gpu_allocs.push_back(kv.v_cache);
        }

        // Scratch allocations
        d_token_ids    = alloc_gpu<int32_t>(chunk_cap);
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
        d_moe_out      = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.hidden_size);
        d_exp_gate     = alloc_gpu<float>(cfg.moe_intermediate_size);
        d_exp_up       = alloc_gpu<float>(cfg.moe_intermediate_size);
        d_exp_act      = alloc_gpu<float>(cfg.moe_intermediate_size);
        d_topk_ids     = alloc_gpu<int32_t>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts);
        d_topk_weights = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts);
        d_logits       = alloc_gpu<float>(cfg.vocab_size);
        d_argmax_vals  = alloc_gpu<float>(256);
        d_argmax_idxs  = alloc_gpu<int32_t>(256);
        d_argmax_out   = alloc_gpu<int32_t>(1);

        h_topk_ids.resize(static_cast<size_t>(chunk_cap) * cfg.top_k_experts);
        h_topk_weights.resize(static_cast<size_t>(chunk_cap) * cfg.top_k_experts);

        std::fprintf(stderr,
            "[zako-gemma4] Loaded %s: layers=%d hidden=%d vocab=%d experts=%d(top-%d) kv=%s max_seq=%d\n",
            model_path.c_str(), cfg.num_hidden_layers, cfg.hidden_size, cfg.vocab_size,
            cfg.num_experts, cfg.top_k_experts, use_fp8_kv ? "fp8" : "bf16", max_seq);
        return true;
    }

    void forward_chunk(const int32_t* ids, int B, int pos_offset, bool compute_logits) {
        const int D = cfg.hidden_size;
        const float embed_scale = std::sqrt(static_cast<float>(D));
        const float inv_sqrt_d  = 1.0f / embed_scale;

        CUDA_CHECK(cudaMemcpyAsync(d_token_ids, ids, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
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

            // 2) Q, K, V projections (F8_E4M3)
            launch_gemm_f8(d_h_norm, dl.q_proj.weight, dl.q_proj.scale, d_q, B, dl.q_proj.N, D, stream);
            launch_gemm_f8(d_h_norm, dl.k_proj.weight, dl.k_proj.scale, d_k, B, dl.k_proj.N, D, stream);
            if (dl.v_proj.weight != nullptr) {
                launch_gemm_f8(d_h_norm, dl.v_proj.weight, dl.v_proj.scale, d_v, B, dl.v_proj.N, D, stream);
            } else {
                // Global K==V: copy un-normed K projection output into V before K-norm/RoPE
                CUDA_CHECK(cudaMemcpyAsync(
                    d_v, d_k, static_cast<size_t>(B) * dl.k_proj.N * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream));
            }

            // 3) Per-head Q-norm+RoPE, K-norm+RoPE, V-norm (unit RMSNorm, no RoPE)
            head_rmsnorm_rope_kernel<<<B * n_q_heads, 256, 0, stream>>>(
                d_q, dl.q_norm, B, n_q_heads, dl.head_dim, dl.rotary_dim,
                pos_offset, dl.rope_theta, cfg.rms_norm_eps);
            head_rmsnorm_rope_kernel<<<B * dl.n_kv_heads, 256, 0, stream>>>(
                d_k, dl.k_norm, B, dl.n_kv_heads, dl.head_dim, dl.rotary_dim,
                pos_offset, dl.rope_theta, cfg.rms_norm_eps);
            head_rmsnorm_rope_kernel<<<B * dl.n_kv_heads, 256, 0, stream>>>(
                d_v, nullptr, B, dl.n_kv_heads, dl.head_dim, 0,
                pos_offset, dl.rope_theta, cfg.rms_norm_eps);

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
                        inv_ks, inv_vs);
                } else {
                    write_kv_cache_bf16_kernel<<<blocks, 256, 0, stream>>>(
                        d_k, d_v,
                        static_cast<__nv_bfloat16*>(kv.k_cache),
                        static_cast<__nv_bfloat16*>(kv.v_cache),
                        B, dl.n_kv_heads, dl.head_dim,
                        pos_offset, kv.cache_cap, kv.is_sliding);
                }
            }

            // 5) Attention (sliding W=1024 or global K==V, attn_scale = 1.0f for Gemma 4)
            {
                size_t smem_bytes = (2 * dl.head_dim + 32) * sizeof(float);
                if (use_fp8_kv) {
                    gemma4_attention_kernel<true><<<B * n_q_heads, 256, smem_bytes, stream>>>(
                        d_q, kv.k_cache, kv.v_cache, d_attn_out,
                        B, n_q_heads, dl.n_kv_heads, dl.head_dim,
                        pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                        1.0f, dl.k_scale, dl.v_scale);
                } else {
                    gemma4_attention_kernel<false><<<B * n_q_heads, 256, smem_bytes, stream>>>(
                        d_q, kv.k_cache, kv.v_cache, d_attn_out,
                        B, n_q_heads, dl.n_kv_heads, dl.head_dim,
                        pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                        1.0f, 1.0f, 1.0f);
                }
            }

            // 6) Output projection + post_attention_layernorm + residual add
            launch_gemm_f8(d_attn_out, dl.o_proj.weight, dl.o_proj.scale, d_o_out, B, D, dl.o_proj.K, stream);
            launch_rmsnorm(d_o_out, dl.post_attn_layernorm, d_o_out, B, D, cfg.rms_norm_eps, 1.0f, stream);
            {
                int total = B * D;
                residual_add_scale_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
                    d_h, d_h, d_o_out, total, 1.0f);
            }

            // 7) Shared MLP branch (NVFP4 GeGLU)
            launch_rmsnorm(d_h, dl.pre_ff_layernorm, d_h_norm, B, D, cfg.rms_norm_eps, 1.0f, stream);
            launch_gemm_nvfp4(d_h_norm, dl.mlp_gate.weight_packed, dl.mlp_gate.weight_scale,
                              d_mlp_gate, B, dl.mlp_gate.N, D, dl.mlp_gate.inv_global_scale, 1.0f, false, stream);
            launch_gemm_nvfp4(d_h_norm, dl.mlp_up.weight_packed, dl.mlp_up.weight_scale,
                              d_mlp_up, B, dl.mlp_up.N, D, dl.mlp_up.inv_global_scale, 1.0f, false, stream);
            {
                int n_act = B * dl.mlp_gate.N;
                geglu_tanh_kernel<<<(n_act + 255) / 256, 256, 0, stream>>>(
                    d_mlp_gate, d_mlp_up, d_mlp_act, n_act);
            }
            launch_gemm_nvfp4(d_mlp_act, dl.mlp_down.weight_packed, dl.mlp_down.weight_scale,
                              d_mlp_out, B, D, dl.mlp_down.K, dl.mlp_down.inv_global_scale, 1.0f, false, stream);
            if (dl.post_ff_layernorm_1 != nullptr) {
                launch_rmsnorm(d_mlp_out, dl.post_ff_layernorm_1, d_mlp_out, B, D, cfg.rms_norm_eps, 1.0f, stream);
            }

            // 8) MoE branch (top-8 of 128 NVFP4 experts)
            if (dl.router_proj != nullptr && !dl.experts.empty()) {
                // Router input: RMSNorm(h) * router.scale * (1/sqrt(D))
                launch_rmsnorm(d_h, dl.router_scale, d_h_norm, B, D, cfg.rms_norm_eps, inv_sqrt_d, stream);
                moe_router_top8_of_128_kernel<<<B, 128, 0, stream>>>(
                    d_h_norm, dl.router_proj, dl.router_per_expert_scale,
                    d_topk_ids, d_topk_weights, B, D, cfg.num_experts, cfg.top_k_experts);

                // Copy top-k selections to host for dispatching active experts
                CUDA_CHECK(cudaMemcpyAsync(
                    h_topk_ids.data(), d_topk_ids,
                    static_cast<size_t>(B) * cfg.top_k_experts * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(
                    h_topk_weights.data(), d_topk_weights,
                    static_cast<size_t>(B) * cfg.top_k_experts * sizeof(float),
                    cudaMemcpyDeviceToHost, stream));

                // Expert input norm
                launch_rmsnorm(d_h, dl.pre_ff_layernorm_2, d_h_norm, B, D, cfg.rms_norm_eps, 1.0f, stream);
                CUDA_CHECK(cudaMemsetAsync(d_moe_out, 0, static_cast<size_t>(B) * D * sizeof(float), stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));

                for (int b = 0; b < B; ++b) {
                    const float* x_tok = d_h_norm + static_cast<int64_t>(b) * D;
                    float*       y_tok = d_moe_out + static_cast<int64_t>(b) * D;
                    for (int k = 0; k < cfg.top_k_experts; ++k) {
                        int   eid = h_topk_ids[b * cfg.top_k_experts + k];
                        float ew  = h_topk_weights[b * cfg.top_k_experts + k];
                        if (eid < 0 || eid >= cfg.num_experts) continue;
                        const DeviceExpert& ex = dl.experts[eid];
                        launch_gemm_nvfp4(x_tok, ex.gate.weight_packed, ex.gate.weight_scale,
                                          d_exp_gate, 1, ex.gate.N, D, ex.gate.inv_global_scale, 1.0f, false, stream);
                        launch_gemm_nvfp4(x_tok, ex.up.weight_packed, ex.up.weight_scale,
                                          d_exp_up, 1, ex.up.N, D, ex.up.inv_global_scale, 1.0f, false, stream);
                        geglu_tanh_kernel<<<(ex.gate.N + 255) / 256, 256, 0, stream>>>(
                            d_exp_gate, d_exp_up, d_exp_act, ex.gate.N);
                        launch_gemm_nvfp4(d_exp_act, ex.down.weight_packed, ex.down.weight_scale,
                                          y_tok, 1, D, ex.down.K, ex.down.inv_global_scale, ew, true, stream);
                    }
                }

                if (dl.post_ff_layernorm_2 != nullptr) {
                    launch_rmsnorm(d_moe_out, dl.post_ff_layernorm_2, d_moe_out, B, D, cfg.rms_norm_eps, 1.0f, stream);
                }

                // Combine shared MLP + MoE outputs
                int total = B * D;
                residual_add_scale_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
                    d_mlp_out, d_mlp_out, d_moe_out, total, 1.0f);
            }

            // 9) post_feedforward_layernorm + residual add + layer_scalar
            launch_rmsnorm(d_mlp_out, dl.post_ff_layernorm, d_mlp_out, B, D, cfg.rms_norm_eps, 1.0f, stream);
            {
                int total = B * D;
                residual_add_scale_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
                    d_h, d_h, d_mlp_out, total, dl.layer_scalar);
            }
        }

        if (compute_logits) {
            const float* last_h = d_h + static_cast<int64_t>(B - 1) * D;
            launch_rmsnorm(last_h, d_final_norm, d_h_norm, 1, D, cfg.rms_norm_eps, 1.0f, stream);
            constexpr int kWarpsPerBlock = 8;
            int grid = (cfg.vocab_size + kWarpsPerBlock - 1) / kWarpsPerBlock;
            lm_head_bf16_softcap_kernel<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                d_h_norm, d_embed_tokens, d_logits, cfg.vocab_size, D, cfg.final_logit_softcapping);
        }
    }

    int32_t sample_token(float temp, uint64_t& rng_state) {
        if (temp <= 1e-6f) {
            argmax_block_kernel<<<256, 256, 0, stream>>>(d_logits, d_argmax_vals, d_argmax_idxs, cfg.vocab_size);
            argmax_final_kernel<<<1, 256, 0, stream>>>(d_argmax_vals, d_argmax_idxs, d_argmax_out, 256);
            int32_t tok = 0;
            CUDA_CHECK(cudaMemcpyAsync(&tok, d_argmax_out, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            return tok;
        }

        if (static_cast<int>(h_logits.size()) != cfg.vocab_size) {
            h_logits.resize(cfg.vocab_size);
        }
        CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), d_logits, cfg.vocab_size * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        float max_l = -1e30f;
        for (int i = 0; i < cfg.vocab_size; ++i) {
            if (h_logits[i] > max_l) max_l = h_logits[i];
        }
        double sum = 0.0;
        float inv_t = 1.0f / temp;
        for (int i = 0; i < cfg.vocab_size; ++i) {
            float p = std::exp((h_logits[i] - max_l) * inv_t);
            h_logits[i] = p;
            sum += static_cast<double>(p);
        }
        // xorshift64*
        rng_state ^= rng_state >> 12;
        rng_state ^= rng_state << 25;
        rng_state ^= rng_state >> 27;
        double u = static_cast<double>((rng_state * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
        double target = u * sum;
        double cdf = 0.0;
        for (int i = 0; i < cfg.vocab_size; ++i) {
            cdf += static_cast<double>(h_logits[i]);
            if (cdf >= target) return i;
        }
        return cfg.vocab_size - 1;
    }

    struct GenStats {
        int    generated = 0;
        double pf_tps    = 0.0;
        double dec_tps   = 0.0;
        double acc       = 1.0;
    };

    GenStats generate(
        const std::vector<int32_t>& prompt_ids,
        int max_new,
        const std::unordered_set<int32_t>& stops,
        float temp,
        uint64_t seed,
        bool stream_protocol)
    {
        GenStats st{};
        if (prompt_ids.empty() || max_new <= 0) return st;

        int pos = 0;
        auto t_pf0 = std::chrono::steady_clock::now();
        int n_prompt = static_cast<int>(prompt_ids.size());
        if (n_prompt >= max_seq) n_prompt = max_seq - 1;

        while (pos < n_prompt) {
            int step = std::min(chunk_cap, n_prompt - pos);
            bool is_last = (pos + step == n_prompt);
            forward_chunk(prompt_ids.data() + pos, step, pos, is_last);
            pos += step;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto t_pf1 = std::chrono::steady_clock::now();
        double pf_sec = std::chrono::duration<double>(t_pf1 - t_pf0).count();
        st.pf_tps = (pf_sec > 1e-9) ? (static_cast<double>(n_prompt) / pf_sec) : 0.0;

        uint64_t rng = seed ? seed : 42ULL;
        auto t_dec0 = std::chrono::steady_clock::now();

        int32_t next_tok = sample_token(temp, rng);
        for (int step = 0; step < max_new && pos < max_seq; ++step) {
            if (stream_protocol) {
                std::printf("T %d\n", next_tok);
                std::fflush(stdout);
            } else {
                std::printf("%d%s", next_tok, (step + 1 < max_new) ? "," : "\n");
            }
            st.generated++;

            if (stops.find(next_tok) != stops.end()) break;
            if (step + 1 >= max_new || pos + 1 >= max_seq) break;

            forward_chunk(&next_tok, 1, pos, true);
            pos += 1;
            next_tok = sample_token(temp, rng);
        }

        auto t_dec1 = std::chrono::steady_clock::now();
        double dec_sec = std::chrono::duration<double>(t_dec1 - t_dec0).count();
        st.dec_tps = (dec_sec > 1e-9 && st.generated > 0)
            ? (static_cast<double>(st.generated) / dec_sec)
            : 0.0;
        st.acc = 1.0;
        return st;
    }
};

static bool parse_i32_csv(const std::string& csv, std::vector<int32_t>& out) {
    out.clear();
    if (csv.empty()) return false;
    size_t pos = 0;
    while (pos < csv.size()) {
        size_t c = csv.find(',', pos);
        if (c == std::string::npos) c = csv.size();
        if (c == pos) return false;
        std::string tok = csv.substr(pos, c - pos);
        char* end = nullptr;
        long v = std::strtol(tok.c_str(), &end, 10);
        if (!end || *end != '\0') return false;
        out.push_back(static_cast<int32_t>(v));
        if (c == csv.size()) break;
        pos = c + 1;
    }
    return !out.empty();
}

static void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s --model <path.g4fp4> [options]\n"
        "  --model <path>       Path to .g4fp4 Gemma-4 checkpoint (required)\n"
        "  --assistant <path>   Optional .g4as speculative assistant checkpoint\n"
        "  --kv <fp8|bf16>      KV cache precision (default: fp8)\n"
        "  --max-seq <int>      Maximum sequence length (default: 8192)\n"
        "  --mode <str>         Decode mode: nospec|spec|auto (default: auto)\n"
        "  --temp <float>       Default sampling temperature (default: 0.0)\n"
        "  --serve-stdin        Run persistent READY/GEN/T/DONE/QUIT stdin server\n"
        "  --prompt-ids <csv>   One-shot prompt token IDs (non-serve mode)\n"
        "  --max-new <int>      One-shot max generated tokens (default: 64)\n",
        prog);
}

} // namespace gemma4

int main(int argc, char** argv) {
    std::string model_path;
    std::string assistant_path;
    std::string kv_mode      = "fp8";
    std::string default_mode = "auto";
    std::string prompt_csv;
    int         max_seq      = 8192;
    int         max_new      = 64;
    float       default_temp = 0.0f;
    bool        serve_stdin  = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (a == "--assistant" && i + 1 < argc) {
            assistant_path = argv[++i];
        } else if (a == "--kv" && i + 1 < argc) {
            kv_mode = argv[++i];
        } else if (a == "--max-seq" && i + 1 < argc) {
            max_seq = std::atoi(argv[++i]);
        } else if (a == "--mode" && i + 1 < argc) {
            default_mode = argv[++i];
        } else if (a == "--temp" && i + 1 < argc) {
            default_temp = std::strtof(argv[++i], nullptr);
        } else if (a == "--serve-stdin") {
            serve_stdin = true;
        } else if (a == "--prompt-ids" && i + 1 < argc) {
            prompt_csv = argv[++i];
        } else if (a == "--max-new" && i + 1 < argc) {
            max_new = std::atoi(argv[++i]);
        } else if (a == "--help" || a == "-h") {
            gemma4::print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "[zako-gemma4] Unknown argument: %s\n", a.c_str());
            gemma4::print_usage(argv[0]);
            return 1;
        }
    }

    if (model_path.empty()) {
        gemma4::print_usage(argv[0]);
        return 1;
    }

    bool use_fp8_kv = (kv_mode != "bf16" && kv_mode != "fp16");
    gemma4::Gemma4Engine engine;
    if (!engine.load(model_path, assistant_path, max_seq, use_fp8_kv)) {
        return 1;
    }

    if (serve_stdin) {
        std::printf("READY\n");
        std::fflush(stdout);

        std::string line;
        while (std::getline(std::cin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
                line.pop_back();
            }
            if (line.empty()) continue;
            if (line == "QUIT") break;
            if (line.rfind("PING", 0) == 0) {
                std::string payload = (line.size() > 5) ? line.substr(5) : "";
                if (payload.empty()) std::printf("PONG\n");
                else                 std::printf("PONG %s\n", payload.c_str());
                std::fflush(stdout);
                continue;
            }

            std::istringstream iss(line);
            std::string cmd, req_mode, stops_csv, ids_csv;
            int req_max_new = 0;
            if (!(iss >> cmd >> req_mode >> req_max_new >> stops_csv >> ids_csv) || cmd != "GEN") {
                std::printf("ERR bad_request\n");
                std::fflush(stdout);
                continue;
            }

            float req_temp = default_temp;
            uint64_t req_seed = 42ULL;
            std::string kv_tok;
            while (iss >> kv_tok) {
                size_t eq = kv_tok.find('=');
                if (eq == std::string::npos) continue;
                std::string k = kv_tok.substr(0, eq);
                std::string v = kv_tok.substr(eq + 1);
                if (k == "temp" || k == "temperature") req_temp = std::strtof(v.c_str(), nullptr);
                else if (k == "seed") req_seed = std::strtoull(v.c_str(), nullptr, 10);
            }

            std::vector<int32_t> pids;
            if (!gemma4::parse_i32_csv(ids_csv, pids)) {
                std::printf("ERR invalid_prompt_ids\n");
                std::fflush(stdout);
                continue;
            }

            std::unordered_set<int32_t> stops;
            if (stops_csv == "-" || stops_csv == "default") {
                stops.insert(engine.cfg.eos_token_id);
                stops.insert(engine.cfg.eot_token_id);
            } else {
                std::vector<int32_t> sv;
                if (gemma4::parse_i32_csv(stops_csv, sv)) {
                    for (int32_t s : sv) stops.insert(s);
                }
            }

            (void)req_mode;
            (void)default_mode;
            auto st = engine.generate(pids, req_max_new, stops, req_temp, req_seed, true);
            std::printf("DONE %d %.2f %.2f %.3f\n", st.generated, st.pf_tps, st.dec_tps, st.acc);
            std::fflush(stdout);
        }
        return 0;
    }

    // One-shot CLI mode
    std::vector<int32_t> pids;
    if (!prompt_csv.empty()) {
        if (!gemma4::parse_i32_csv(prompt_csv, pids)) {
            std::fprintf(stderr, "[zako-gemma4] Invalid --prompt-ids\n");
            return 1;
        }
    } else {
        pids = {engine.cfg.bos_token_id};
    }

    std::unordered_set<int32_t> stops = {engine.cfg.eos_token_id, engine.cfg.eot_token_id};
    auto st = engine.generate(pids, max_new, stops, default_temp, 42ULL, false);
    std::fprintf(stderr, "[zako-gemma4] DONE n=%d pf=%.2f tok/s dec=%.2f tok/s acc=%.3f\n",
                 st.generated, st.pf_tps, st.dec_tps, st.acc);
    return 0;
}
