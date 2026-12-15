#include "gemma4_format.hpp"
#include "gemma4_kernels.cuh"
#include "gemma4_assistant.cuh"
#include "gemma4_prefix_cache.hpp"
#include "../core/engine_contracts.hpp"

#include <cublas_v2.h>
#include <cublasLt.h>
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
#include <unordered_map>
#include <unordered_set>
#include <poll.h>
#include <unistd.h>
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

#define CUBLAS_CHECK(call)                                                               \
    do {                                                                                 \
        cublasStatus_t st__ = (call);                                                    \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                             \
            std::fprintf(stderr, "[zako-gemma4] cuBLAS error at %s:%d: %d\n",            \
                         __FILE__, __LINE__, static_cast<int>(st__));                    \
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

    // Device pointer tables for zero-CPU-sync GPU MoE
    const uint8_t** d_exp_gate_p   = nullptr;
    const uint8_t** d_exp_gate_s   = nullptr;
    float*          d_exp_gate_igs = nullptr;
    const uint8_t** d_exp_up_p     = nullptr;
    const uint8_t** d_exp_up_s     = nullptr;
    float*          d_exp_up_igs   = nullptr;
    const uint8_t** d_exp_down_p   = nullptr;
    const uint8_t** d_exp_down_s   = nullptr;
    float*          d_exp_down_igs = nullptr;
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
    bool         use_fp8_kv    = true;
    bool         use_q4_lmhead = true;
    int          chunk_cap     = 4096;

    G4MmapFile             model_file;
    Gemma4AssistantDrafter assistant;
    bool                   has_assistant    = false;
    int                    logits_batch_cap = 1;

    cudaStream_t    stream            = nullptr;
    cublasHandle_t  cublas            = nullptr;
    cublasLtHandle_t     cublas_lt         = nullptr;
    cublasLtMatmulDesc_t lt_nvfp4_op_desc  = nullptr;
    cublasLtMatmulDesc_t lt_fp8_op_desc    = nullptr;
    bool                 apx_nvfp4_prefill = false;
    bool                 apx_fp8_prefill   = false;
    uint8_t*             d_w_scale_swiz    = nullptr;
    uint8_t*             d_x_scale_swiz    = nullptr;
    float*               d_exp_y_pad       = nullptr;
    float*               d_one_f32         = nullptr;
    float*               d_x_fp8_scale     = nullptr;
    uint32_t*            d_x_fp8_amax_u32  = nullptr;
    void*                d_lt_ws           = nullptr;
    static constexpr size_t kLtWsBytes = 32ULL << 20;
    std::unordered_map<uint64_t, cublasLtMatmulAlgo_t> lt_nvfp4_algo_cache;
    std::unordered_map<uint64_t, cublasLtMatmulAlgo_t> lt_fp8_algo_cache;
    cudaGraphExec_t decode_graph_exec = nullptr;

    // GPU allocations tracked for clean teardown
    std::vector<void*> gpu_allocs;
    size_t             total_gpu_bytes = 0;
    uint8_t*           d_weight_slab = nullptr;

    __nv_bfloat16* d_embed_tokens = nullptr;
    __nv_bfloat16* d_final_norm   = nullptr;
    std::vector<DeviceLayer>  layers;
    std::vector<LayerKVCache> kv_caches;
    Gemma4PrefixCache         prefix_cache;

    // Scratch buffers
    int32_t*       d_token_ids    = nullptr; // [chunk_cap]
    int32_t*       d_pos          = nullptr; // [1]
    float*         d_h            = nullptr; // [chunk_cap, hidden]
    float*         d_h_norm       = nullptr; // [chunk_cap, hidden]
    float*         d_q            = nullptr; // [chunk_cap, max_q_dim]
    float*         d_k            = nullptr; // [chunk_cap, max_kv_dim]
    float*         d_v            = nullptr; // [chunk_cap, max_kv_dim]
    float*         d_attn_out     = nullptr; // [chunk_cap, max_q_dim]
    float*         d_o_out        = nullptr; // [chunk_cap, hidden]
    float*         d_mlp_gate     = nullptr; // [chunk_cap, intermediate]
    float*         d_mlp_up       = nullptr; // [chunk_cap, intermediate]
    float*         d_mlp_act      = nullptr; // [chunk_cap, intermediate]
    float*         d_mlp_out      = nullptr; // [chunk_cap, hidden]
    float*         d_moe_out      = nullptr; // [chunk_cap, hidden]
    float*         d_exp_act      = nullptr; // [chunk_cap * top_k * moe_intermediate]
    float*         d_exp_down_out = nullptr; // [chunk_cap * top_k * hidden]
    int32_t*       d_exp_counts   = nullptr; // [num_experts]
    int32_t*       d_exp_offsets  = nullptr; // [num_experts]
    int32_t*       d_exp_slots    = nullptr; // [chunk_cap * top_k]
    int32_t*       d_exp_inv_slots = nullptr; // [chunk_cap * top_k]
    __nv_bfloat16* d_exp_x_bf16   = nullptr; // [chunk_cap * top_k * hidden]
    float*         d_exp_gate_buf = nullptr; // [chunk_cap * top_k * moe_intermediate]
    float*         d_exp_up_buf   = nullptr; // [chunk_cap * top_k * moe_intermediate]
    __nv_bfloat16* d_exp_act_bf16 = nullptr; // [chunk_cap * top_k * moe_intermediate]
    __nv_bfloat16* d_w_bf16       = nullptr; // reusable BF16 weight scratch for Tensor Core prefill
    __nv_bfloat16* d_x_bf16       = nullptr; // reusable BF16 activation scratch for Tensor Core prefill
    float*         d_router_logits = nullptr; // [chunk_cap, num_experts]
    int32_t*       d_topk_ids     = nullptr; // [chunk_cap, top_k]
    float*         d_topk_weights = nullptr; // [chunk_cap, top_k]
    float*         d_logits       = nullptr; // [vocab_size]
    float*         d_argmax_vals  = nullptr; // [256]
    int32_t*       d_argmax_idxs  = nullptr; // [256]
    int32_t*       d_argmax_out     = nullptr; // [1]
    float*         d_topk_stage1_vals = nullptr; // [logits_batch_cap * kTopKBlocks * kTopKMax]
    int32_t*       d_topk_stage1_idxs = nullptr; // [logits_batch_cap * kTopKBlocks * kTopKMax]
    float*         d_topk_out_vals    = nullptr; // [logits_batch_cap * kTopKMax]
    int32_t*       d_topk_out_idxs    = nullptr; // [logits_batch_cap * kTopKMax]
    std::vector<float>   h_topk_vals;
    std::vector<int32_t> h_topk_idxs;
    bool           apx_gpu_topk       = true;
    float*         d_attn_split_m   = nullptr; // [16 * 16 * 16]
    float*         d_attn_split_l   = nullptr; // [16 * 16 * 16]
    float*         d_attn_split_out = nullptr; // [16 * 16 * 16 * max_head_dim]
    cudaGraphExec_t verify_graph_exec[9] = {};   // CUDA graphs for B=2..8 spec verify
    // Q4_0 quantized main lm_head (415 MB vs 1,476 MB BF16)
    uint8_t*       d_lm_head_q4    = nullptr;
    __half*        d_lm_head_scale = nullptr;
    // cuBLAS BF16 TensorCore Tiled FlashAttention scratch (~52 MB)
    static constexpr int kFaQBlk = 256;
    static constexpr int kFaKBlk = 1024;
    __nv_bfloat16* d_fa_q_bf16 = nullptr;
    __nv_bfloat16* d_fa_k_bf16 = nullptr;
    __nv_bfloat16* d_fa_v_bf16 = nullptr;
    float*         d_fa_s_f32  = nullptr;
    __nv_bfloat16* d_fa_p_bf16 = nullptr;
    float*         d_fa_o_f32  = nullptr;
    float*         d_fa_m_f32  = nullptr;
    float*         d_fa_l_f32  = nullptr;

    std::vector<float> h_logits;

    ~Gemma4Engine() {
        if (decode_graph_exec) cudaGraphExecDestroy(decode_graph_exec);
        for (int b = 0; b < 9; ++b) {
            if (verify_graph_exec[b]) cudaGraphExecDestroy(verify_graph_exec[b]);
        }
        if (cublas) cublasDestroy(cublas);
        if (lt_nvfp4_op_desc) cublasLtMatmulDescDestroy(lt_nvfp4_op_desc);
        if (lt_fp8_op_desc) cublasLtMatmulDescDestroy(lt_fp8_op_desc);
        if (cublas_lt) cublasLtDestroy(cublas_lt);
        if (stream) cudaStreamDestroy(stream);
        for (void* p : gpu_allocs) {
            if (p) cudaFree(p);
        }
    }

    template <typename T>
    T* alloc_gpu(size_t count) {
        T* ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
        total_gpu_bytes += count * sizeof(T);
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
              int max_seq_in, bool fp8_kv, bool q4_lmhead = true) {
        max_seq    = std::max(64, max_seq_in);
        use_fp8_kv = fp8_kv;
        use_q4_lmhead = q4_lmhead;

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

        CUDA_CHECK(cudaStreamCreate(&stream));
        CUBLAS_CHECK(cublasCreate(&cublas));
        CUBLAS_CHECK(cublasSetStream(cublas, stream));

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

            // Allocate KV cache for this layer
            LayerKVCache& kv = kv_caches[l];
            kv.is_sliding = !dl.is_global;
            kv.cache_cap  = kv.is_sliding ? std::min(max_seq, cfg.sliding_window + chunk_cap) : max_seq;
            size_t kv_elems = static_cast<size_t>(kv.cache_cap) * dl.n_kv_heads * dl.head_dim;
            size_t elem_sz  = use_fp8_kv ? sizeof(uint8_t) : sizeof(__nv_bfloat16);
            CUDA_CHECK(cudaMalloc(&kv.k_cache, kv_elems * elem_sz));
            CUDA_CHECK(cudaMalloc(&kv.v_cache, kv_elems * elem_sz));
            gpu_allocs.push_back(kv.k_cache);
            gpu_allocs.push_back(kv.v_cache);
        }

        // Configure in-place prefix KV cache (tracks sliding ring-buffer capacity)
        int sliding_cache_cap = std::min(max_seq, cfg.sliding_window + chunk_cap);
        prefix_cache.configure(cfg.sliding_window, sliding_cache_cap);
        prefix_cache.load_env_override();

        // Scratch allocations
        d_token_ids    = alloc_gpu<int32_t>(chunk_cap);
        d_pos          = alloc_gpu<int32_t>(1);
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
        d_exp_act      = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts * cfg.moe_intermediate_size);
        d_exp_down_out = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts * cfg.hidden_size);
        d_exp_counts   = alloc_gpu<int32_t>(cfg.num_experts);
        d_exp_offsets  = alloc_gpu<int32_t>(cfg.num_experts);
        d_exp_slots    = alloc_gpu<int32_t>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts);
        d_exp_inv_slots = alloc_gpu<int32_t>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts);
        d_exp_x_bf16   = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts * cfg.hidden_size);
        d_exp_gate_buf = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts * cfg.moe_intermediate_size);
        d_exp_up_buf   = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts * cfg.moe_intermediate_size);
        d_exp_act_bf16 = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts * cfg.moe_intermediate_size);

        size_t max_w_elems = std::max({
            static_cast<size_t>(max_q_dim) * cfg.hidden_size,
            static_cast<size_t>(cfg.hidden_size) * max_q_dim,
            static_cast<size_t>(cfg.intermediate_size) * cfg.hidden_size
        });
        size_t max_x_dim = std::max({cfg.hidden_size, max_q_dim, cfg.intermediate_size});
        d_w_bf16       = alloc_gpu<__nv_bfloat16>(max_w_elems);
        d_x_bf16       = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(chunk_cap) * max_x_dim);

        logits_batch_cap = has_assistant ? 16 : 1;
        d_router_logits  = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.num_experts);
        d_topk_ids       = alloc_gpu<int32_t>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts);
        d_topk_weights   = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts);
        d_logits         = alloc_gpu<float>(static_cast<size_t>(logits_batch_cap) * cfg.vocab_size);
        d_argmax_vals    = alloc_gpu<float>(static_cast<size_t>(logits_batch_cap) * 256);
        d_argmax_idxs    = alloc_gpu<int32_t>(static_cast<size_t>(logits_batch_cap) * 256);
        d_argmax_out     = alloc_gpu<int32_t>(logits_batch_cap);
        d_topk_stage1_vals = alloc_gpu<float>(static_cast<size_t>(logits_batch_cap) * kTopKBlocks * kTopKMax);
        d_topk_stage1_idxs = alloc_gpu<int32_t>(static_cast<size_t>(logits_batch_cap) * kTopKBlocks * kTopKMax);
        d_topk_out_vals    = alloc_gpu<float>(static_cast<size_t>(logits_batch_cap) * kTopKMax);
        d_topk_out_idxs    = alloc_gpu<int32_t>(static_cast<size_t>(logits_batch_cap) * kTopKMax);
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
                        size_t exp_y_rows = static_cast<size_t>((chunk_cap + 15) & ~15);
                        d_exp_y_pad    = alloc_gpu<float>(exp_y_rows * std::max(cfg.hidden_size, cfg.moe_intermediate_size));
                        if (cublasLtMatmulDescCreate(&lt_nvfp4_op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
                            cublasLtMatmulDescSetAttribute(lt_nvfp4_op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
                            cublasLtMatmulDescSetAttribute(lt_nvfp4_op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
                            cublasLtMatmulMatrixScale_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
                            cublasLtMatmulDescSetAttribute(lt_nvfp4_op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode));
                            cublasLtMatmulDescSetAttribute(lt_nvfp4_op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode));
                            cublasLtMatmulDescSetAttribute(lt_nvfp4_op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_w_scale_swiz, sizeof(d_w_scale_swiz));
                            cublasLtMatmulDescSetAttribute(lt_nvfp4_op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_x_scale_swiz, sizeof(d_x_scale_swiz));
                            apx_nvfp4_prefill = true;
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

        size_t mem_free = 0, mem_total = 0;
        cudaMemGetInfo(&mem_free, &mem_total);
        double used_gib  = static_cast<double>(mem_total - mem_free) / (1024.0 * 1024.0 * 1024.0);
        double total_gib = static_cast<double>(mem_total) / (1024.0 * 1024.0 * 1024.0);
        double engine_gib = static_cast<double>(total_gpu_bytes) / (1024.0 * 1024.0 * 1024.0);
        std::fprintf(stderr,
            "[zako-gemma4] Loaded %s: layers=%d hidden=%d vocab=%d experts=%d(top-%d) kv=%s max_seq=%d engine_alloc=%.2fGiB cuda_used=%.2f/%.2fGiB\n",
            model_path.c_str(), cfg.num_hidden_layers, cfg.hidden_size, cfg.vocab_size,
            cfg.num_experts, cfg.top_k_experts, use_fp8_kv ? "fp8" : "bf16", max_seq,
            engine_gib, used_gib, total_gib);
        return true;
    }

    bool gemm_f8_lt_blackwell(const float* X, const DeviceLinearF8& w, float* Y, int B_valid, int B_pad, bool reuse_x_fp8) {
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

    void gemm_f8_dispatch(const float* X, const DeviceLinearF8& w, float* Y, int B, bool reuse_x_fp8 = false) {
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
    bool gemm_nvfp4_lt_blackwell(const ActT* X, const DeviceLinearNVFP4& w, float* Y, int B_valid, int B_mult16, bool reuse_x_fp4 = false) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
        if (!apx_nvfp4_prefill || !lt_nvfp4_op_desc || B_mult16 <= 0 || (B_mult16 & 15) != 0 || (w.N & 15) != 0 || (w.K & 63) != 0) {
            return false;
        }
        uint8_t* d_x_fp4 = reinterpret_cast<uint8_t*>(d_x_bf16);
        if (!reuse_x_fp4) {
            launch_quantize_to_nvfp4_swiz<ActT>(X, d_x_fp4, d_x_scale_swiz, B_valid, w.K, stream);
        }
        launch_swizzle_nvfp4_scales(w.weight_scale, d_w_scale_swiz, w.N, w.K >> 4, stream);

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

    void gemm_nvfp4_dispatch(const float* X, const DeviceLinearNVFP4& w, float* Y, int B) {
        if (B >= 16) {
            int b_pad = (B + 15) & ~15;
            if (apx_nvfp4_prefill && B >= 64 && b_pad <= chunk_cap) {
                // Zero-remainder padded NVFP4 cublasLt: quantize_to_nvfp4_swiz handles B < b_pad via zero scales
                if (gemm_nvfp4_lt_blackwell<float>(X, w, Y, B, b_pad)) {
                    return;
                }
            }
            launch_f32_to_bf16(X, d_x_bf16, static_cast<int64_t>(B) * w.K, stream);
            launch_dequant_nvfp4_to_bf16(w.weight_packed, w.weight_scale, d_w_bf16, w.N, w.K, w.inv_global_scale, stream);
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
            launch_gemm_nvfp4(X, w.weight_packed, w.weight_scale, Y, B, w.N, w.K, w.inv_global_scale, 1.0f, false, stream);
        }
    }

    bool gemm_nvfp4_bf16in_dispatch(const __nv_bfloat16* X_bf16, const DeviceLinearNVFP4& w, float* Y, int B, bool reuse_x_fp4 = false) {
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

    Gemma4SharedKVView make_shared_kv_view(int layer_idx) const {
        Gemma4SharedKVView v{};
        if (layer_idx >= 0 && layer_idx < static_cast<int>(layers.size())) {
            v.k_cache    = kv_caches[layer_idx].k_cache;
            v.v_cache    = kv_caches[layer_idx].v_cache;
            v.cache_cap  = kv_caches[layer_idx].cache_cap;
            v.k_scale    = layers[layer_idx].k_scale;
            v.v_scale    = layers[layer_idx].v_scale;
            v.use_fp8_kv = use_fp8_kv;
        }
        return v;
    }

    void flash_attention_prefill_cublas(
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
                        dl.k_scale, dl.v_scale);
                } else {
                    fa_gather_kv_bf16_kernel<false><<<dl.n_kv_heads * kb, 256, 0, stream>>>(
                        kv.k_cache, kv.v_cache, d_fa_k_bf16, d_fa_v_bf16,
                        k0, kb, dl.n_kv_heads, HD, kv.cache_cap, kv.is_sliding,
                        1.0f, 1.0f);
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

    void forward_device(int B, int pos_offset, const int32_t* pos_ptr, bool compute_logits, bool all_logits = false) {
        const int D = cfg.hidden_size;
        const float embed_scale = std::sqrt(static_cast<float>(D));
        const float inv_sqrt_d  = 1.0f / embed_scale;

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
                        inv_ks, inv_vs, pos_ptr);
                } else {
                    write_kv_cache_bf16_kernel<<<blocks, 256, 0, stream>>>(
                        d_k, d_v,
                        static_cast<__nv_bfloat16*>(kv.k_cache),
                        static_cast<__nv_bfloat16*>(kv.v_cache),
                        B, dl.n_kv_heads, dl.head_dim,
                        pos_offset, kv.cache_cap, kv.is_sliding, pos_ptr);
                }
            }

            // 5) Attention (sliding W=1024 or global K==V, attn_scale = 1.0f for Gemma 4)
            if (B >= 16 && pos_ptr == nullptr && (dl.head_dim == 256 || dl.head_dim == 512)) {
                flash_attention_prefill_cublas(dl, kv, B, n_q_heads, pos_offset);
            } else if (B >= 16 && (dl.head_dim == 256 || dl.head_dim == 512)) {
                if (dl.head_dim == 256) {
                    int g_tiles = ((B + 7) / 8) * n_q_heads;
                    if (use_fp8_kv) {
                        gemma4_attention_prefill_tiled_kernel<256, true, 8><<<g_tiles, 256, 0, stream>>>(
                            d_q, kv.k_cache, kv.v_cache, d_attn_out,
                            B, n_q_heads, dl.n_kv_heads,
                            pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                            1.0f, dl.k_scale, dl.v_scale, pos_ptr);
                    } else {
                        gemma4_attention_prefill_tiled_kernel<256, false, 8><<<g_tiles, 256, 0, stream>>>(
                            d_q, kv.k_cache, kv.v_cache, d_attn_out,
                            B, n_q_heads, dl.n_kv_heads,
                            pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                            1.0f, 1.0f, 1.0f, pos_ptr);
                    }
                } else {
                    int g_tiles = ((B + 3) / 4) * n_q_heads;
                    if (use_fp8_kv) {
                        gemma4_attention_prefill_tiled_kernel<512, true, 4><<<g_tiles, 256, 0, stream>>>(
                            d_q, kv.k_cache, kv.v_cache, d_attn_out,
                            B, n_q_heads, dl.n_kv_heads,
                            pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                            1.0f, dl.k_scale, dl.v_scale, pos_ptr);
                    } else {
                        gemma4_attention_prefill_tiled_kernel<512, false, 4><<<g_tiles, 256, 0, stream>>>(
                            d_q, kv.k_cache, kv.v_cache, d_attn_out,
                            B, n_q_heads, dl.n_kv_heads,
                            pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                            1.0f, 1.0f, 1.0f, pos_ptr);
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
                            1.0f, dl.k_scale, dl.v_scale, pos_ptr);
                    } else {
                        gemma4_attn_splitk_phase1_kernel<256, false, kSplitK><<<g_p1, 256, 0, stream>>>(
                            d_q, kv.k_cache, kv.v_cache, d_attn_split_m, d_attn_split_l, d_attn_split_out,
                            B, n_q_heads, dl.n_kv_heads,
                            pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                            1.0f, 1.0f, 1.0f, pos_ptr);
                    }
                    gemma4_attn_splitk_phase2_kernel<256, kSplitK><<<total_bh, 256, 0, stream>>>(
                        d_attn_split_m, d_attn_split_l, d_attn_split_out, d_attn_out, total_bh);
                } else {
                    if (use_fp8_kv) {
                        gemma4_attn_splitk_phase1_kernel<512, true, kSplitK><<<g_p1, 256, 0, stream>>>(
                            d_q, kv.k_cache, kv.v_cache, d_attn_split_m, d_attn_split_l, d_attn_split_out,
                            B, n_q_heads, dl.n_kv_heads,
                            pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                            1.0f, dl.k_scale, dl.v_scale, pos_ptr);
                    } else {
                        gemma4_attn_splitk_phase1_kernel<512, false, kSplitK><<<g_p1, 256, 0, stream>>>(
                            d_q, kv.k_cache, kv.v_cache, d_attn_split_m, d_attn_split_l, d_attn_split_out,
                            B, n_q_heads, dl.n_kv_heads,
                            pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                            1.0f, 1.0f, 1.0f, pos_ptr);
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
                        1.0f, dl.k_scale, dl.v_scale, pos_ptr);
                } else {
                    gemma4_attention_kernel<false><<<B * n_q_heads, 256, smem_bytes, stream>>>(
                        d_q, kv.k_cache, kv.v_cache, d_attn_out,
                        B, n_q_heads, dl.n_kv_heads, dl.head_dim,
                        pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                        1.0f, 1.0f, 1.0f, pos_ptr);
                }
            }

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
                if (B >= 128) {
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

            // 9) post_feedforward_layernorm + residual add + layer_scalar
            launch_rmsnorm(d_mlp_out, dl.post_ff_layernorm, d_mlp_out, B, D, cfg.rms_norm_eps, 1.0f, stream);
            {
                int total = B * D;
                residual_add_scale_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
                    d_h, d_h, d_mlp_out, total, dl.layer_scalar);
            }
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

    void forward_chunk(const int32_t* ids, int B, int pos_offset, bool compute_logits, bool all_logits = false) {
        CUDA_CHECK(cudaMemcpyAsync(d_token_ids, ids, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        forward_device(B, pos_offset, nullptr, compute_logits, all_logits);
    }

    void argmax_batch(int B, int32_t* h_out_ids) {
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

    void forward_decode_b1(int32_t tok, int pos) {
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

    void forward_verify_batch(const int32_t* ids, int B, int pos) {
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

    static bool check_stdin_cancel(bool stream_protocol) {
        if (!stream_protocol) return false;
        struct pollfd pfd{};
        pfd.fd = STDIN_FILENO;
        pfd.events = POLLIN;
        if (poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN)) {
            std::string cmd;
            if (std::getline(std::cin, cmd)) {
                while (!cmd.empty() && (cmd.back() == '\r' || cmd.back() == '\n' || cmd.back() == ' ')) {
                    cmd.pop_back();
                }
                if (cmd == "CANCEL") return true;
            }
        }
        return false;
    }

    struct SamplingParams {
        float    temp   = 0.0f;
        float    top_p  = 1.0f;
        int      top_k  = 0;
        float    min_p  = 0.0f;
        float    pres   = 0.0f;
        float    freq   = 0.0f;
        float    rep    = 1.0f;
        uint64_t seed   = 42ULL;

        bool has_penalties() const {
            return pres != 0.0f || freq != 0.0f || (rep != 1.0f && rep > 0.0f);
        }
        bool is_greedy() const {
            return temp <= 1e-6f && !has_penalties();
        }
    };

    struct ProbCand {
        int32_t id;
        float   val;
    };

    static void apply_penalties(
        float* row,
        int vocab_size,
        const SamplingParams& sp,
        const std::unordered_map<int32_t, int>& counts)
    {
        if (!sp.has_penalties() || counts.empty()) return;
        for (const auto& kv : counts) {
            int32_t tid = kv.first;
            int c = kv.second;
            if (tid < 0 || tid >= vocab_size || c <= 0) continue;
            float l = row[tid];
            if (sp.rep != 1.0f && sp.rep > 0.0f) {
                l = (l > 0.0f) ? (l / sp.rep) : (l * sp.rep);
            }
            if (sp.pres != 0.0f) l -= sp.pres;
            if (sp.freq != 0.0f) l -= sp.freq * static_cast<float>(c);
            row[tid] = l;
        }
    }

    // Build filtered target probability distribution (top_k -> softmax -> min_p -> top_p).
    // Returns normalized candidates sorted by descending probability.
    static void build_filtered_dist(
        float* row,
        int vocab_size,
        const SamplingParams& sp,
        const std::unordered_map<int32_t, int>& counts,
        std::vector<ProbCand>& out)
    {
        out.clear();
        apply_penalties(row, vocab_size, sp, counts);

        if (sp.temp <= 1e-6f) {
            int32_t best_id = 0;
            float best_l = -1e30f;
            for (int i = 0; i < vocab_size; ++i) {
                if (row[i] > best_l) {
                    best_l = row[i];
                    best_id = i;
                }
            }
            out.push_back({best_id, 1.0f});
            return;
        }

        const int eff_k = (sp.top_k > 0 && sp.top_k < vocab_size) ? sp.top_k : 0;
        if (eff_k > 0) {
            // Fast O(V) min-heap of size eff_k (tie-break by smaller id to match GPU topk_better)
            out.reserve(eff_k);
            auto better = [](const ProbCand& a, const ProbCand& b) {
                return (a.val > b.val) || (a.val == b.val && a.id < b.id);
            };
            for (int i = 0; i < eff_k; ++i) {
                out.push_back({i, row[i]});
            }
            std::make_heap(out.begin(), out.end(), better);
            for (int i = eff_k; i < vocab_size; ++i) {
                ProbCand cand{i, row[i]};
                if (better(cand, out.front())) {
                    std::pop_heap(out.begin(), out.end(), better);
                    out.back() = cand;
                    std::push_heap(out.begin(), out.end(), better);
                }
            }
            std::sort(out.begin(), out.end(), better);
        } else {
            float max_l = -1e30f;
            for (int i = 0; i < vocab_size; ++i) {
                if (row[i] > max_l) max_l = row[i];
            }
            // Keep all logits within 20*T of max (exp(-20) ~ 2e-9)
            float cutoff = max_l - 20.0f * sp.temp;
            out.reserve(512);
            for (int i = 0; i < vocab_size; ++i) {
                if (row[i] >= cutoff) out.push_back({i, row[i]});
            }
            if (out.empty()) out.push_back({0, row[0]});
            std::sort(out.begin(), out.end(),
                      [](const ProbCand& a, const ProbCand& b) { return a.val > b.val; });
        }

        const float max_l = out[0].val;
        const float inv_t = 1.0f / sp.temp;
        double sum = 0.0;
        for (auto& c : out) {
            c.val = std::exp((c.val - max_l) * inv_t);
            sum += static_cast<double>(c.val);
        }
        if (sum <= 0.0) {
            out.resize(1);
            out[0].val = 1.0f;
            return;
        }
        const float inv_sum = static_cast<float>(1.0 / sum);
        for (auto& c : out) c.val *= inv_sum;

        // min_p filter (relative to top probability)
        if (sp.min_p > 0.0f && sp.min_p < 1.0f && out.size() > 1) {
            float p_cut = sp.min_p * out[0].val;
            size_t keep = 1;
            while (keep < out.size() && out[keep].val >= p_cut) keep++;
            out.resize(keep);
        }

        // top_p (nucleus) filter
        if (sp.top_p > 0.0f && sp.top_p < 1.0f && out.size() > 1) {
            double cum = 0.0;
            size_t keep = 0;
            for (size_t i = 0; i < out.size(); ++i) {
                cum += static_cast<double>(out[i].val);
                keep = i + 1;
                if (cum >= static_cast<double>(sp.top_p)) break;
            }
            out.resize(std::max<size_t>(1, keep));
        }

        // Renormalize surviving distribution
        double fsum = 0.0;
        for (const auto& c : out) fsum += static_cast<double>(c.val);
        if (fsum > 0.0) {
            float inv_f = static_cast<float>(1.0 / fsum);
            for (auto& c : out) c.val *= inv_f;
        } else {
            out.resize(1);
            out[0].val = 1.0f;
        }
    }

    static int32_t sample_from_dist(const std::vector<ProbCand>& dist, uint64_t& rng_state) {
        if (dist.size() <= 1) return dist.empty() ? 0 : dist[0].id;
        double target = next_rand01(rng_state);
        double cdf = 0.0;
        for (const auto& c : dist) {
            cdf += static_cast<double>(c.val);
            if (cdf >= target) return c.id;
        }
        return dist.back().id;
    }

    bool can_use_gpu_topk(const SamplingParams& sp) const {
        return apx_gpu_topk
            && sp.temp > 1e-6f
            && sp.top_k > 0
            && sp.top_k <= kTopKMax
            && sp.top_k < cfg.vocab_size
            && !sp.has_penalties();
    }

    static void build_dist_from_sorted_topk(
        const float* vals,
        const int32_t* idxs,
        int K,
        const SamplingParams& sp,
        std::vector<ProbCand>& out)
    {
        out.clear();
        out.reserve(K);
        for (int i = 0; i < K; ++i) {
            out.push_back({idxs[i], vals[i]});
        }
        if (out.empty()) return;

        const float max_l = out[0].val;
        const float inv_t = 1.0f / sp.temp;
        double sum = 0.0;
        for (auto& c : out) {
            c.val = std::exp((c.val - max_l) * inv_t);
            sum += static_cast<double>(c.val);
        }
        if (sum <= 0.0) {
            out.resize(1);
            out[0].val = 1.0f;
            return;
        }
        const float inv_sum = static_cast<float>(1.0 / sum);
        for (auto& c : out) c.val *= inv_sum;

        if (sp.min_p > 0.0f && sp.min_p < 1.0f && out.size() > 1) {
            float p_cut = sp.min_p * out[0].val;
            size_t keep = 1;
            while (keep < out.size() && out[keep].val >= p_cut) keep++;
            out.resize(keep);
        }

        if (sp.top_p > 0.0f && sp.top_p < 1.0f && out.size() > 1) {
            double cum = 0.0;
            size_t keep = 0;
            for (size_t i = 0; i < out.size(); ++i) {
                cum += static_cast<double>(out[i].val);
                keep = i + 1;
                if (cum >= static_cast<double>(sp.top_p)) break;
            }
            out.resize(std::max<size_t>(1, keep));
        }

        double fsum = 0.0;
        for (const auto& c : out) fsum += static_cast<double>(c.val);
        if (fsum > 0.0) {
            float inv_f = static_cast<float>(1.0 / fsum);
            for (auto& c : out) c.val *= inv_f;
        } else {
            out.resize(1);
            out[0].val = 1.0f;
        }
    }

    void run_gpu_topk_batch(int B, int K) {
        dim3 g1(kTopKBlocks, B);
        topk64_stage1_kernel<<<g1, 256, 0, stream>>>(
            d_logits, d_topk_stage1_vals, d_topk_stage1_idxs, cfg.vocab_size, K);
        topk64_stage2_kernel<<<B, 256, 0, stream>>>(
            d_topk_stage1_vals, d_topk_stage1_idxs, d_topk_out_vals, d_topk_out_idxs, K);
        const size_t total = static_cast<size_t>(B) * K;
        if (h_topk_vals.size() < total) {
            h_topk_vals.resize(total);
            h_topk_idxs.resize(total);
        }
        CUDA_CHECK(cudaMemcpyAsync(
            h_topk_vals.data(), d_topk_out_vals, total * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            h_topk_idxs.data(), d_topk_out_idxs, total * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    int32_t sample_token(
        const SamplingParams& sp,
        uint64_t& rng_state,
        const std::unordered_map<int32_t, int>& counts,
        std::vector<ProbCand>& scratch_dist)
    {
        if (sp.is_greedy()) {
            argmax_block_kernel<<<256, 256, 0, stream>>>(d_logits, d_argmax_vals, d_argmax_idxs, cfg.vocab_size);
            argmax_final_kernel<<<1, 256, 0, stream>>>(d_argmax_vals, d_argmax_idxs, d_argmax_out, 256);
            int32_t tok = 0;
            CUDA_CHECK(cudaMemcpyAsync(&tok, d_argmax_out, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            return tok;
        }

        if (can_use_gpu_topk(sp)) {
            run_gpu_topk_batch(1, sp.top_k);
            build_dist_from_sorted_topk(h_topk_vals.data(), h_topk_idxs.data(), sp.top_k, sp, scratch_dist);
            return sample_from_dist(scratch_dist, rng_state);
        }

        if (static_cast<int>(h_logits.size()) < cfg.vocab_size) {
            h_logits.resize(cfg.vocab_size);
        }
        CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), d_logits, cfg.vocab_size * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        build_filtered_dist(h_logits.data(), cfg.vocab_size, sp, counts, scratch_dist);
        return sample_from_dist(scratch_dist, rng_state);
    }

    struct GenStats {
        int    generated     = 0;
        int    cached_tokens = 0;
        double pf_tps        = 0.0;
        double dec_tps       = 0.0;
        double acc           = 1.0;
        double avg_accept    = 0.0;
        bool   cancelled     = false;
    };

    static double next_rand01(uint64_t& rng_state) {
        rng_state ^= rng_state >> 12;
        rng_state ^= rng_state << 25;
        rng_state ^= rng_state >> 27;
        return static_cast<double>((rng_state * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
    }

    GenStats generate(
        const std::vector<int32_t>& prompt_ids,
        int max_new,
        const std::unordered_set<int32_t>& stops,
        const SamplingParams& sp,
        bool stream_protocol,
        const std::string& mode = "auto",
        int gamma = 4)
    {
        GenStats st{};
        if (prompt_ids.empty() || max_new <= 0) return st;

        prefix_cache.load_env_override();
        int n_prompt = static_cast<int>(prompt_ids.size());
        if (n_prompt >= max_seq) n_prompt = max_seq - 1;

        int reuse_len = prefix_cache.compute_reuse_len(prompt_ids, n_prompt);
        st.cached_tokens = reuse_len;
        int pos = reuse_len;
        auto t_pf0 = std::chrono::steady_clock::now();

        while (pos < n_prompt) {
            if (check_stdin_cancel(stream_protocol)) {
                st.cancelled = true;
                prefix_cache.reset();
                CUDA_CHECK(cudaStreamSynchronize(stream));
                return st;
            }
            int step = std::min(chunk_cap, n_prompt - pos);
            bool is_last = (pos + step == n_prompt);
            forward_chunk(prompt_ids.data() + pos, step, pos, is_last, false);
            pos += step;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        prefix_cache.commit_prefill(prompt_ids.data(), reuse_len, n_prompt);
        auto t_pf1 = std::chrono::steady_clock::now();
        double pf_sec = std::chrono::duration<double>(t_pf1 - t_pf0).count();
        st.pf_tps = (pf_sec > 1e-9) ? (static_cast<double>(n_prompt) / pf_sec) : 0.0;

        uint64_t rng = sp.seed ? sp.seed : 42ULL;
        std::unordered_map<int32_t, int> token_counts;
        std::vector<ProbCand> scratch_dist;
        auto t_dec0 = std::chrono::steady_clock::now();

        auto emit_tok = [&](int32_t tok, bool is_last_tok) {
            if (stream_protocol) {
                std::printf("T %d\n", tok);
                std::fflush(stdout);
            } else {
                std::printf("%d%s", tok, is_last_tok ? "\n" : ",");
            }
        };

        const bool use_spec = has_assistant && (mode != "nospec" && mode != "NOSPEC") && (gamma > 0);

        int32_t next_tok = sample_token(sp, rng, token_counts, scratch_dist);
        if (!use_spec) {
            for (int step = 0; step < max_new && pos < max_seq; ++step) {
                emit_tok(next_tok, (step + 1 >= max_new));
                token_counts[next_tok]++;
                st.generated++;

                if (stops.find(next_tok) != stops.end()) break;
                if (step + 1 >= max_new || pos + 1 >= max_seq) break;
                if (check_stdin_cancel(stream_protocol)) {
                    st.cancelled = true;
                    break;
                }

                forward_decode_b1(next_tok, pos);
                prefix_cache.append_token(next_tok);
                pos += 1;
                next_tok = sample_token(sp, rng, token_counts, scratch_dist);
            }
            st.acc = 1.0;
        } else {
            const int max_g = std::min(gamma, logits_batch_cap - 1);
            const Gemma4SharedKVView sliding_kv = make_shared_kv_view(assistant.cfg.backbone_sliding_kv_layer);
            const Gemma4SharedKVView global_kv  = make_shared_kv_view(assistant.cfg.backbone_global_kv_layer);
            const float* h_backbone_ptr = d_h_norm;

            long total_drafted  = 0;
            long total_accepted = 0;
            long spec_rounds    = 0;
            double ema_acc      = 0.60;
            int  skip_rounds    = 0;

            std::vector<int32_t> verify_ids(1 + max_g);
            std::vector<int32_t> target_preds(1 + max_g);

            while (st.generated < max_new && pos < max_seq) {
                emit_tok(next_tok, (st.generated + 1 >= max_new));
                token_counts[next_tok]++;
                st.generated++;

                if (stops.find(next_tok) != stops.end()) break;
                if (st.generated >= max_new || pos + 1 >= max_seq) break;
                if (check_stdin_cancel(stream_protocol)) {
                    st.cancelled = true;
                    break;
                }

                int target_g = (spec_rounds >= 3 && ema_acc < 0.52) ? std::min(2, max_g) : max_g;
                int cur_gamma = std::min(target_g, std::min(max_new - st.generated, max_seq - pos - 1));
                if (skip_rounds > 0 || cur_gamma <= 0) {
                    if (skip_rounds > 0) skip_rounds--;
                    forward_decode_b1(next_tok, pos);
                    prefix_cache.append_token(next_tok);
                    pos += 1;
                    next_tok = sample_token(sp, rng, token_counts, scratch_dist);
                    h_backbone_ptr = d_h_norm;
                    continue;
                }

                std::vector<int32_t> drafted = assistant.draft_tokens(
                    next_tok, h_backbone_ptr, d_embed_tokens,
                    sliding_kv, global_kv, pos, cur_gamma, stream);
                int d_len = static_cast<int>(drafted.size());
                total_drafted += d_len;
                spec_rounds++;

                verify_ids[0] = next_tok;
                for (int k = 0; k < d_len; ++k) {
                    verify_ids[1 + k] = drafted[k];
                }
                int B = 1 + d_len;
                forward_verify_batch(verify_ids.data(), B, pos);

                int n_acc = 0;
                bool hit_stop = false;
                if (sp.is_greedy()) {
                    argmax_batch(B, target_preds.data());
                    for (int k = 0; k < d_len; ++k) {
                        if (drafted[k] == target_preds[k]) {
                            n_acc++;
                            emit_tok(drafted[k], (st.generated + 1 >= max_new));
                            token_counts[drafted[k]]++;
                            st.generated++;
                            if (stops.find(drafted[k]) != stops.end() || st.generated >= max_new) {
                                hit_stop = true;
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                    next_tok = target_preds[n_acc];
                } else {
                    // Lossless speculative rejection sampling over filtered (top_k/top_p/min_p/penalty) target dist
                    const bool use_gpu_topk = can_use_gpu_topk(sp);
                    if (use_gpu_topk) {
                        run_gpu_topk_batch(B, sp.top_k);
                    } else {
                        if (static_cast<int>(h_logits.size()) < B * cfg.vocab_size) {
                            h_logits.resize(static_cast<size_t>(B) * cfg.vocab_size);
                        }
                        CUDA_CHECK(cudaMemcpyAsync(
                            h_logits.data(), d_logits,
                            static_cast<size_t>(B) * cfg.vocab_size * sizeof(float),
                            cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                    }

                    int32_t bonus_or_resamp = 0;
                    for (int k = 0; k <= d_len; ++k) {
                        if (use_gpu_topk) {
                            const int64_t off = static_cast<int64_t>(k) * sp.top_k;
                            build_dist_from_sorted_topk(
                                h_topk_vals.data() + off, h_topk_idxs.data() + off,
                                sp.top_k, sp, scratch_dist);
                        } else {
                            float* row = h_logits.data() + static_cast<int64_t>(k) * cfg.vocab_size;
                            build_filtered_dist(row, cfg.vocab_size, sp, token_counts, scratch_dist);
                        }
                        if (k == d_len) {
                            bonus_or_resamp = sample_from_dist(scratch_dist, rng);
                            break;
                        }
                        int32_t d_tok = drafted[k];
                        double p_d = 0.0;
                        int d_idx = -1;
                        for (int ci = 0; ci < static_cast<int>(scratch_dist.size()); ++ci) {
                            if (scratch_dist[ci].id == d_tok) {
                                p_d = static_cast<double>(scratch_dist[ci].val);
                                d_idx = ci;
                                break;
                            }
                        }
                        if (p_d > 0.0 && next_rand01(rng) < p_d) {
                            n_acc++;
                            emit_tok(d_tok, (st.generated + 1 >= max_new));
                            token_counts[d_tok]++;
                            st.generated++;
                            if (stops.find(d_tok) != stops.end() || st.generated >= max_new) {
                                hit_stop = true;
                                break;
                            }
                        } else {
                            // Reject: sample from normalized (p_target - one_hot(d_tok))_+
                            double rem_sum = 1.0 - p_d;
                            if (d_idx >= 0) scratch_dist[d_idx].val = 0.0f;
                            if (rem_sum <= 1e-9) {
                                bonus_or_resamp = d_tok;
                            } else {
                                double target = next_rand01(rng) * rem_sum;
                                double cdf = 0.0;
                                bonus_or_resamp = scratch_dist.back().id;
                                for (const auto& c : scratch_dist) {
                                    cdf += static_cast<double>(c.val);
                                    if (cdf >= target) { bonus_or_resamp = c.id; break; }
                                }
                            }
                            break;
                        }
                    }
                    next_tok = bonus_or_resamp;
                }

                total_accepted += n_acc;
                if (d_len > 0) {
                    double r_acc = static_cast<double>(n_acc) / static_cast<double>(d_len);
                    ema_acc = 0.65 * ema_acc + 0.35 * r_acc;
                    if (spec_rounds >= 3 && ema_acc < 0.44) {
                        skip_rounds = 6;
                    }
                }
                prefix_cache.append_verified(verify_ids.data(), 1 + n_acc, B);
                pos += 1 + n_acc;

                if (hit_stop || pos >= max_seq) break;

                h_backbone_ptr = d_h_norm + static_cast<int64_t>(n_acc) * cfg.hidden_size;
            }

            st.acc        = (total_drafted > 0) ? (static_cast<double>(total_accepted) / static_cast<double>(total_drafted)) : 1.0;
            st.avg_accept = (spec_rounds > 0)   ? (static_cast<double>(total_accepted) / static_cast<double>(spec_rounds))   : 0.0;
        }

        auto t_dec1 = std::chrono::steady_clock::now();
        double dec_sec = std::chrono::duration<double>(t_dec1 - t_dec0).count();
        st.dec_tps = (dec_sec > 1e-9 && st.generated > 0)
            ? (static_cast<double>(st.generated) / dec_sec)
            : 0.0;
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
        "  --gamma <int>        Speculative draft length (default: 4)\n"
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
    std::string lm_head_mode = "q4";
    std::string default_mode = "auto";
    std::string prompt_csv;
    int         max_seq      = 8192;
    int         max_new      = 64;
    int         gamma        = 4;
    gemma4::Gemma4Engine::SamplingParams default_sp{};
    bool        serve_stdin  = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (a == "--assistant" && i + 1 < argc) {
            assistant_path = argv[++i];
        } else if (a == "--kv" && i + 1 < argc) {
            kv_mode = argv[++i];
        } else if (a == "--lm-head" && i + 1 < argc) {
            lm_head_mode = argv[++i];
        } else if (a == "--max-seq" && i + 1 < argc) {
            max_seq = std::atoi(argv[++i]);
        } else if (a == "--mode" && i + 1 < argc) {
            default_mode = argv[++i];
        } else if (a == "--gamma" && i + 1 < argc) {
            gamma = std::atoi(argv[++i]);
        } else if (a == "--temp" && i + 1 < argc) {
            default_sp.temp = std::strtof(argv[++i], nullptr);
        } else if (a == "--top-p" && i + 1 < argc) {
            default_sp.top_p = std::strtof(argv[++i], nullptr);
        } else if (a == "--top-k" && i + 1 < argc) {
            default_sp.top_k = std::atoi(argv[++i]);
        } else if (a == "--min-p" && i + 1 < argc) {
            default_sp.min_p = std::strtof(argv[++i], nullptr);
        } else if (a == "--pres" && i + 1 < argc) {
            default_sp.pres = std::strtof(argv[++i], nullptr);
        } else if (a == "--freq" && i + 1 < argc) {
            default_sp.freq = std::strtof(argv[++i], nullptr);
        } else if (a == "--rep" && i + 1 < argc) {
            default_sp.rep = std::strtof(argv[++i], nullptr);
        } else if (a == "--seed" && i + 1 < argc) {
            default_sp.seed = std::strtoull(argv[++i], nullptr, 10);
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

    if (kv_mode != "fp8" && kv_mode != "bf16" && kv_mode != "fp16") {
        std::fprintf(stderr, "[zako-gemma4] Unsupported --kv mode: %s (expected fp8 or bf16)\n", kv_mode.c_str());
        return 1;
    }
    if (lm_head_mode != "q4" && lm_head_mode != "bf16") {
        std::fprintf(stderr, "[zako-gemma4] Unsupported --lm-head mode: %s (expected q4 or bf16)\n", lm_head_mode.c_str());
        return 1;
    }
    bool use_fp8_kv = (kv_mode == "fp8");
    bool use_q4_lmhead = (lm_head_mode == "q4");
    gemma4::Gemma4Engine engine;
    if (!engine.load(model_path, assistant_path, max_seq, use_fp8_kv, use_q4_lmhead)) {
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

            gemma4::Gemma4Engine::SamplingParams req_sp = default_sp;
            std::string kv_tok;
            while (iss >> kv_tok) {
                size_t eq = kv_tok.find('=');
                if (eq == std::string::npos) continue;
                std::string k = kv_tok.substr(0, eq);
                std::string v = kv_tok.substr(eq + 1);
                if (k == "temp" || k == "temperature") req_sp.temp = std::strtof(v.c_str(), nullptr);
                else if (k == "top_p") req_sp.top_p = std::strtof(v.c_str(), nullptr);
                else if (k == "top_k") req_sp.top_k = std::atoi(v.c_str());
                else if (k == "min_p") req_sp.min_p = std::strtof(v.c_str(), nullptr);
                else if (k == "pres" || k == "presence_penalty") req_sp.pres = std::strtof(v.c_str(), nullptr);
                else if (k == "freq" || k == "frequency_penalty") req_sp.freq = std::strtof(v.c_str(), nullptr);
                else if (k == "rep" || k == "repetition_penalty") req_sp.rep = std::strtof(v.c_str(), nullptr);
                else if (k == "seed") req_sp.seed = std::strtoull(v.c_str(), nullptr, 10);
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

            std::string active_mode = (req_mode == "auto" || req_mode == "-" || req_mode.empty())
                ? default_mode
                : req_mode;
            auto st = engine.generate(pids, req_max_new, stops, req_sp, true, active_mode, gamma);
            std::fprintf(stderr, "[zako-gemma4] GEN mode=%s n=%d cached=%d pf=%.2f dec=%.2f acc=%.3f avg_accept=%.2f\n",
                         active_mode.c_str(), st.generated, st.cached_tokens, st.pf_tps, st.dec_tps, st.acc, st.avg_accept);
            std::printf("DONE %d %.2f %.2f %.3f cached_tokens=%d%s\n",
                        st.generated, st.pf_tps, st.dec_tps, st.acc,
                        st.cached_tokens, st.cancelled ? " cancelled=1" : "");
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
    auto st = engine.generate(pids, max_new, stops, default_sp, false, default_mode, gamma);
    std::fprintf(stderr, "[zako-gemma4] DONE n=%d pf=%.2f tok/s dec=%.2f tok/s acc=%.3f avg_accept=%.2f\n",
                 st.generated, st.pf_tps, st.dec_tps, st.acc, st.avg_accept);
    return 0;
}
