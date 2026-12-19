// zako-glimmer: Native Blackwell sm_121a NVFP4 Inference Engine for Muse Glimmer 1.5 (30B)
// Exact 52L 3:1 SWA-2048/Global-NoPE hybrid forward pass + DFlash-2 5L speculative decoding,
// ZKIP UDS server, prefix KV reuse, and ThinkLoopGuard.

#include "glimmer_kernels.cuh"
#include "glimmer_dflash2.cuh"
#include "../gemma4/gemma4_format.hpp"
#include "../include/zako_ipc_uds.hpp"
#include "../include/zako_think_guard.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace glimmer {

#define GLIMMER_CUDA_CHECK(call) do {                                      \
    cudaError_t err__ = (call);                                            \
    if (err__ != cudaSuccess) {                                            \
        std::fprintf(stderr, "[zako-glimmer] CUDA error %s at %s:%d\n",    \
                     cudaGetErrorString(err__), __FILE__, __LINE__);       \
        std::exit(1);                                                      \
    }                                                                      \
} while (0)

#define GLIMMER_CUBLAS_CHECK(call) do {                                    \
    cublasStatus_t st__ = (call);                                          \
    if (st__ != CUBLAS_STATUS_SUCCESS) {                                   \
        std::fprintf(stderr, "[zako-glimmer] cuBLAS error %d at %s:%d\n",  \
                     static_cast<int>(st__), __FILE__, __LINE__);          \
        std::exit(1);                                                      \
    }                                                                      \
} while (0)

struct GlimmerConfig {
    int hidden_size       = 6656;
    int intermediate_size = 19968;
    int num_layers        = 52;
    int num_q_heads       = 32;
    int num_kv_heads      = 2;
    int head_dim          = 128;
    int vocab_size        = 202048;
    int sliding_window    = 2048;
    int bos_token_id      = 200000;
    int eos_token_id      = 200001;
    int eot_token_id      = 200008;
    float rms_norm_eps    = 1e-5f;
    float post_norm_eps   = 1e-8f;
    float rope_theta      = 500000.0f;
    float qk_scale_factor = 3.87f;
    float output_mult     = 0.19611613513818404f;
    float logit_softcap   = 20.0f;

    bool is_sliding_layer(int l) const { return (l % 4) != 3; }
    float attn_scale() const { return qk_scale_factor / std::sqrt(static_cast<float>(head_dim)); }
};

struct Nvfp4Linear {
    uint8_t* w_packed = nullptr;
    uint8_t* w_scale  = nullptr;
    float    scale2   = 1.0f;
    int      N        = 0;
    int      K        = 0;
    bool     swizzled = false;
};

struct GlimmerLayerWeights {
    __nv_bfloat16* input_ln     = nullptr;
    __nv_bfloat16* post_attn_ln = nullptr;
    __nv_bfloat16* pre_ff_ln    = nullptr;
    __nv_bfloat16* post_ff_ln   = nullptr;

    Nvfp4Linear q_proj, k_proj, v_proj, gate_proj, o_proj;
    Nvfp4Linear mlp_gate, mlp_up, mlp_down;
};

struct SamplingParams {
    float    temperature        = 0.0f;
    float    top_p              = 0.95f;
    int      top_k              = 64;
    float    repetition_penalty = 1.0f;
    uint64_t seed               = 42ULL;
    int      max_new            = 256;
    std::vector<int32_t> stop_ids;
};

static std::atomic<bool> g_stop_requested{false};
static void handle_sig(int) { g_stop_requested.store(true); }

static uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float rng_uniform(uint64_t& rng) {
    return static_cast<float>((splitmix64(rng) >> 40) & 0xffffffu) / 16777216.0f;
}

class GlimmerEngine {
public:
    GlimmerConfig cfg;
    int max_seq   = 32768;
    int chunk_cap = 256;

    cudaStream_t   stream = nullptr;
    cublasHandle_t cublas = nullptr;

    Nvfp4Linear embed_tokens;
    Nvfp4Linear lm_head;
    __nv_bfloat16* final_norm = nullptr;
    std::vector<GlimmerLayerWeights> layers;
    std::vector<void*> gpu_allocs;

    std::vector<__nv_bfloat16*> k_caches;
    std::vector<__nv_bfloat16*> v_caches;

    int32_t*       d_tok_ids   = nullptr;
    float*         d_hidden    = nullptr;
    float*         d_normed    = nullptr;
    float*         d_q         = nullptr;
    float*         d_k         = nullptr;
    float*         d_v         = nullptr;
    float*         d_agate     = nullptr;
    float*         d_attn_out  = nullptr;
    float*         d_proj_out  = nullptr;
    float*         d_mlp_gate  = nullptr;
    float*         d_mlp_up    = nullptr;
    float*         d_logits    = nullptr; // [16, V]

    __nv_bfloat16* d_x_bf16    = nullptr;
    __nv_bfloat16* d_w_bf16    = nullptr;

    float*         d_am_val    = nullptr;
    int32_t*       d_am_idx    = nullptr;
    int32_t*       d_am_out    = nullptr; // [16]

    std::vector<float>   h_logits;
    std::vector<int32_t> cached_tokens_hist;

    BlackwellFp4Lt   fp4_lt;
    DFlash2Assistant assistant;

    ~GlimmerEngine() {
        for (void* p : gpu_allocs) if (p) cudaFree(p);
        if (cublas) cublasDestroy(cublas);
        if (stream) cudaStreamDestroy(stream);
    }

    template <typename T>
    T* gpu_alloc(size_t count) {
        T* ptr = nullptr;
        GLIMMER_CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
        gpu_allocs.push_back(ptr);
        return ptr;
    }

    void* upload_tensor(const gemma4::G4MmapFile& f, const std::string& name) {
        auto tv = f.find(name);
        if (!tv.data) {
            std::fprintf(stderr, "[zako-glimmer] Missing tensor: %s\n", name.c_str());
            std::exit(1);
        }
        void* d_ptr = nullptr;
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_ptr, tv.nbytes));
        GLIMMER_CUDA_CHECK(cudaMemcpy(d_ptr, tv.data, tv.nbytes, cudaMemcpyHostToDevice));
        gpu_allocs.push_back(d_ptr);
        return d_ptr;
    }

    float read_f32_scalar(const gemma4::G4MmapFile& f, const std::string& name) {
        auto tv = f.find(name);
        if (!tv.data || tv.nbytes < 4) {
            std::fprintf(stderr, "[zako-glimmer] Missing F32 scalar: %s\n", name.c_str());
            std::exit(1);
        }
        float v = 1.0f;
        std::memcpy(&v, tv.data, 4);
        return v;
    }

    Nvfp4Linear load_nvfp4(const gemma4::G4MmapFile& f, const std::string& prefix, int N, int K) {
        Nvfp4Linear lin;
        lin.N = N;
        lin.K = K;
        lin.w_packed = static_cast<uint8_t*>(upload_tensor(f, prefix + ".weight"));
        lin.w_scale  = static_cast<uint8_t*>(upload_tensor(f, prefix + ".weight_scale"));
        lin.scale2   = read_f32_scalar(f, prefix + ".weight_scale_2");
        return lin;
    }

    void load_model(const std::string& path, const std::string& assistant_path, int max_seq_in) {
        max_seq = max_seq_in;
        GLIMMER_CUDA_CHECK(cudaStreamCreate(&stream));
        GLIMMER_CUBLAS_CHECK(cublasCreate(&cublas));
        GLIMMER_CUBLAS_CHECK(cublasSetStream(cublas, stream));

        gemma4::G4MmapFile f;
        std::string err;
        if (!f.open_file(path, &err)) {
            std::fprintf(stderr, "[zako-glimmer] %s\n", err.c_str());
            std::exit(1);
        }

        auto t0 = std::chrono::steady_clock::now();
        std::fprintf(stderr, "[zako-glimmer] Loading %s (%u tensors, %.2f GiB)...\n",
                     path.c_str(), f.header().n_tensors,
                     static_cast<double>(f.file_size()) / (1024.0 * 1024.0 * 1024.0));

        const int D = cfg.hidden_size;
        const int I = cfg.intermediate_size;
        const int Qdim = cfg.num_q_heads * cfg.head_dim;
        const int KVdim = cfg.num_kv_heads * cfg.head_dim;

        embed_tokens = load_nvfp4(f, "model.language_model.embed_tokens", cfg.vocab_size, D);
        lm_head      = load_nvfp4(f, "lm_head", cfg.vocab_size, D);
        final_norm   = static_cast<__nv_bfloat16*>(upload_tensor(f, "model.language_model.norm.weight"));

        layers.resize(cfg.num_layers);
        for (int l = 0; l < cfg.num_layers; ++l) {
            std::string p = "model.language_model.layers." + std::to_string(l) + ".";
            auto& lw = layers[l];
            lw.input_ln     = static_cast<__nv_bfloat16*>(upload_tensor(f, p + "input_layernorm.weight"));
            lw.post_attn_ln = static_cast<__nv_bfloat16*>(upload_tensor(f, p + "post_attention_layernorm.weight"));
            lw.pre_ff_ln    = static_cast<__nv_bfloat16*>(upload_tensor(f, p + "pre_feedforward_layernorm.weight"));
            lw.post_ff_ln   = static_cast<__nv_bfloat16*>(upload_tensor(f, p + "post_feedforward_layernorm.weight"));

            lw.q_proj    = load_nvfp4(f, p + "self_attn.q_proj",    Qdim,  D);
            lw.k_proj    = load_nvfp4(f, p + "self_attn.k_proj",    KVdim, D);
            lw.v_proj    = load_nvfp4(f, p + "self_attn.v_proj",    KVdim, D);
            lw.gate_proj = load_nvfp4(f, p + "self_attn.gate_proj", Qdim,  D);
            lw.o_proj    = load_nvfp4(f, p + "self_attn.o_proj",    D,     Qdim);

            lw.mlp_gate  = load_nvfp4(f, p + "mlp.gate_proj", I, D);
            lw.mlp_up    = load_nvfp4(f, p + "mlp.up_proj",   I, D);
            lw.mlp_down  = load_nvfp4(f, p + "mlp.down_proj", D, I);
        }

        k_caches.resize(cfg.num_layers);
        v_caches.resize(cfg.num_layers);
        size_t total_kv_bytes = 0;
        for (int l = 0; l < cfg.num_layers; ++l) {
            int cap = cfg.is_sliding_layer(l) ? cfg.sliding_window : max_seq;
            size_t elems = static_cast<size_t>(cap) * KVdim;
            k_caches[l] = gpu_alloc<__nv_bfloat16>(elems);
            v_caches[l] = gpu_alloc<__nv_bfloat16>(elems);
            total_kv_bytes += elems * 2 * sizeof(__nv_bfloat16);
        }

        d_tok_ids  = gpu_alloc<int32_t>(chunk_cap);
        d_hidden   = gpu_alloc<float>(static_cast<size_t>(chunk_cap) * D);
        d_normed   = gpu_alloc<float>(static_cast<size_t>(chunk_cap) * D);
        d_q        = gpu_alloc<float>(static_cast<size_t>(chunk_cap) * Qdim);
        d_k        = gpu_alloc<float>(static_cast<size_t>(chunk_cap) * KVdim);
        d_v        = gpu_alloc<float>(static_cast<size_t>(chunk_cap) * KVdim);
        d_agate    = gpu_alloc<float>(static_cast<size_t>(chunk_cap) * Qdim);
        d_attn_out = gpu_alloc<float>(static_cast<size_t>(chunk_cap) * Qdim);
        d_proj_out = gpu_alloc<float>(static_cast<size_t>(chunk_cap) * D);
        d_mlp_gate = gpu_alloc<float>(static_cast<size_t>(chunk_cap) * I);
        d_mlp_up   = gpu_alloc<float>(static_cast<size_t>(chunk_cap) * I);
        d_logits   = gpu_alloc<float>(static_cast<size_t>(16) * cfg.vocab_size);

        d_x_bf16   = gpu_alloc<__nv_bfloat16>(static_cast<size_t>(chunk_cap) * I);
        d_w_bf16   = gpu_alloc<__nv_bfloat16>(static_cast<size_t>(I) * D);

        d_am_val   = gpu_alloc<float>(128);
        d_am_idx   = gpu_alloc<int32_t>(128);
        d_am_out   = gpu_alloc<int32_t>(16);

        h_logits.resize(cfg.vocab_size);

        fp4_lt.init(chunk_cap, cfg.vocab_size, std::max(cfg.intermediate_size, 5 * cfg.hidden_size));
        if (fp4_lt.ready) {
            auto swiz = [&](Nvfp4Linear& w) {
                if (BlackwellFp4Lt::can_swizzle_inplace(w.N, w.K)) {
                    fp4_lt.swizzle_inplace(w.w_scale, w.N, w.K, stream);
                    w.swizzled = true;
                }
            };
            for (int l = 0; l < cfg.num_layers; ++l) {
                swiz(layers[l].q_proj); swiz(layers[l].k_proj); swiz(layers[l].v_proj);
                swiz(layers[l].gate_proj); swiz(layers[l].o_proj);
                swiz(layers[l].mlp_gate); swiz(layers[l].mlp_up); swiz(layers[l].mlp_down);
            }
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        if (!assistant_path.empty()) {
            assistant.load(assistant_path, chunk_cap, &fp4_lt, stream);
        }

        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[zako-glimmer] Loaded in %.2fs | max_seq=%d | KV=%.2f GiB | dflash2=%s\n",
                     dt, max_seq, static_cast<double>(total_kv_bytes) / (1024.0 * 1024.0 * 1024.0),
                     assistant.loaded ? "ON" : "OFF");
    }

    // Y[M, N] = X[M, K] @ W[N, K]^T
    void linear_nvfp4(const float* X, const Nvfp4Linear& W, float* Y, int M) {
        if (M == 1) {
            gemma4::launch_gemm_nvfp4(
                X, W.w_packed, W.w_scale, Y, 1, W.N, W.K,
                W.scale2, 1.0f, false, stream, W.swizzled);
            return;
        }
        int m_pad = (M + 15) & ~15;
        if (M >= 8 && m_pad <= chunk_cap && fp4_lt.ready) {
            if (fp4_lt.gemm(X, W.w_packed, W.w_scale, W.swizzled, Y, M, m_pad, W.N, W.K, W.scale2, stream)) {
                return;
            }
        }
        if (M <= 15) {
            gemma4::launch_gemm_nvfp4(
                X, W.w_packed, W.w_scale, Y, M, W.N, W.K,
                W.scale2, 1.0f, false, stream, W.swizzled);
        } else {
            gemma4::launch_f32_to_bf16(X, d_x_bf16, static_cast<int64_t>(M) * W.K, stream);
            gemma4::launch_dequant_nvfp4_to_bf16(W.w_packed, W.w_scale, d_w_bf16, W.N, W.K, W.scale2, stream, W.swizzled);
            float alpha = 1.0f, beta = 0.0f;
            GLIMMER_CUBLAS_CHECK(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K,
                &alpha, d_w_bf16, CUDA_R_16BF, W.K, d_x_bf16, CUDA_R_16BF, W.K,
                &beta, Y, CUDA_R_32F, W.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    }

    void forward_batch(const int32_t* h_tokens, int B, int pos_start, int compute_logits_count = 1, bool capture_dflash = false) {
        const int D = cfg.hidden_size;
        const int I = cfg.intermediate_size;
        const float attn_scale = cfg.attn_scale();

        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            d_tok_ids, h_tokens, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        launch_glimmer_embed_nvfp4(
            d_tok_ids, embed_tokens.w_packed, embed_tokens.w_scale,
            d_hidden, B, D, cfg.vocab_size, embed_tokens.scale2, stream);
        launch_glimmer_centered_rmsnorm(d_hidden, nullptr, d_hidden, B, D, cfg.rms_norm_eps, stream, 0.0f);

        for (int l = 0; l < cfg.num_layers; ++l) {
            const auto& lw = layers[l];
            bool sliding = cfg.is_sliding_layer(l);
            int kv_cap = sliding ? cfg.sliding_window : max_seq;

            launch_glimmer_centered_rmsnorm(d_hidden, lw.input_ln, d_normed, B, D, cfg.rms_norm_eps, stream);

            linear_nvfp4(d_normed, lw.q_proj,    d_q,     B);
            linear_nvfp4(d_normed, lw.k_proj,    d_k,     B);
            linear_nvfp4(d_normed, lw.v_proj,    d_v,     B);
            linear_nvfp4(d_normed, lw.gate_proj, d_agate, B);

            launch_glimmer_qk_norm_rope_kv_write(
                d_q, d_k, d_v, k_caches[l], v_caches[l],
                B, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim,
                pos_start, kv_cap, sliding, cfg.rope_theta, cfg.rms_norm_eps, stream);

            launch_glimmer_attention_gated(
                d_q, d_agate, k_caches[l], v_caches[l], d_attn_out,
                B, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim,
                pos_start, kv_cap, sliding, cfg.sliding_window, attn_scale, stream);

            linear_nvfp4(d_attn_out, lw.o_proj, d_proj_out, B);
            launch_glimmer_centered_rmsnorm_residual_add(
                d_proj_out, lw.post_attn_ln, d_hidden, B, D, cfg.post_norm_eps, stream);

            launch_glimmer_centered_rmsnorm(d_hidden, lw.pre_ff_ln, d_normed, B, D, cfg.rms_norm_eps, stream);
            linear_nvfp4(d_normed, lw.mlp_gate, d_mlp_gate, B);
            linear_nvfp4(d_normed, lw.mlp_up,   d_mlp_up,   B);
            launch_glimmer_swiglu(d_mlp_gate, d_mlp_up, d_mlp_gate, static_cast<int64_t>(B) * I, stream);
            linear_nvfp4(d_mlp_gate, lw.mlp_down, d_proj_out, B);

            launch_glimmer_centered_rmsnorm_residual_add(
                d_proj_out, lw.post_ff_ln, d_hidden, B, D, cfg.post_norm_eps, stream);

            if (capture_dflash && assistant.loaded) {
                int slot = DFlash2Assistant::target_layer_slot(l);
                if (slot >= 0) {
                    launch_dflash2_capture_feat(d_hidden, assistant.d_target_feats, B, D, slot, stream);
                }
            }
        }

        if (compute_logits_count > 0) {
            int offset = B - compute_logits_count;
            const float* src_h = d_hidden + static_cast<int64_t>(offset) * D;
            launch_glimmer_centered_rmsnorm(src_h, final_norm, d_normed, compute_logits_count, D, cfg.rms_norm_eps, stream, 0.0f);
            linear_nvfp4(d_normed, lm_head, d_logits, compute_logits_count);
            launch_glimmer_logit_softcap(
                d_logits, static_cast<int64_t>(compute_logits_count) * cfg.vocab_size,
                cfg.output_mult, cfg.logit_softcap, stream);
        }
    }

    int32_t sample_from_row(int row_idx, const SamplingParams& sp, uint64_t& rng, const std::unordered_map<int32_t, int>& counts) {
        const float* row_ptr = d_logits + static_cast<int64_t>(row_idx) * cfg.vocab_size;
        if (sp.temperature <= 1e-6f && sp.repetition_penalty == 1.0f) {
            launch_glimmer_argmax(row_ptr, d_am_val, d_am_idx, d_am_out, cfg.vocab_size, stream);
            int32_t tok = 0;
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(&tok, d_am_out, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(stream));
            return tok;
        }

        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            h_logits.data(), row_ptr, cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(stream));

        if (sp.repetition_penalty != 1.0f && !counts.empty()) {
            for (const auto& kv : counts) {
                if (kv.first >= 0 && kv.first < cfg.vocab_size) {
                    float& v = h_logits[kv.first];
                    v = (v > 0.0f) ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
                }
            }
        }

        if (sp.temperature <= 1e-6f) {
            int32_t best_i = 0;
            float best_v = h_logits[0];
            for (int i = 1; i < cfg.vocab_size; ++i) {
                if (h_logits[i] > best_v) { best_v = h_logits[i]; best_i = i; }
            }
            return best_i;
        }

        float inv_t = 1.0f / sp.temperature;
        int k = (sp.top_k > 0 && sp.top_k < cfg.vocab_size) ? sp.top_k : 64;
        std::vector<std::pair<float, int32_t>> top;
        top.reserve(k + 1);
        float min_top = -1e30f;
        for (int i = 0; i < cfg.vocab_size; ++i) {
            float v = h_logits[i] * inv_t;
            if (static_cast<int>(top.size()) < k) {
                top.push_back({v, i});
                if (static_cast<int>(top.size()) == k) {
                    std::sort(top.begin(), top.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
                    min_top = top.back().first;
                }
            } else if (v > min_top) {
                top.back() = {v, i};
                for (int j = k - 1; j > 0 && top[j].first > top[j - 1].first; --j) {
                    std::swap(top[j], top[j - 1]);
                }
                min_top = top.back().first;
            }
        }
        std::sort(top.begin(), top.end(), [](const auto& a, const auto& b){ return a.first > b.first; });

        float max_v = top[0].first;
        float sum = 0.0f;
        for (auto& p : top) {
            p.first = std::exp(p.first - max_v);
            sum += p.first;
        }
        float cum = 0.0f;
        size_t keep = top.size();
        for (size_t i = 0; i < top.size(); ++i) {
            top[i].first /= sum;
            cum += top[i].first;
            if (cum >= sp.top_p) { keep = i + 1; break; }
        }
        float r = rng_uniform(rng) * cum;
        float acc = 0.0f;
        for (size_t i = 0; i < keep; ++i) {
            acc += top[i].first;
            if (acc >= r) return top[i].second;
        }
        return top[0].second;
    }

    bool is_stop_token(int32_t tok, const std::vector<int32_t>& extra_stops) const {
        if (tok == cfg.eos_token_id || tok == cfg.eot_token_id) return true;
        for (int32_t s : extra_stops) if (tok == s) return true;
        return false;
    }

    int prefill_with_prefix_reuse(const std::vector<int32_t>& prompt, uint64_t& prefix_hit_ns) {
        auto t0 = std::chrono::steady_clock::now();
        int reuse = 0;
        int max_match = static_cast<int>(std::min(prompt.size(), cached_tokens_hist.size()));
        if (max_match > 0) {
            max_match = std::min(max_match, static_cast<int>(prompt.size()) - 1);
            while (reuse < max_match && prompt[reuse] == cached_tokens_hist[reuse]) ++reuse;
            if (static_cast<int>(cached_tokens_hist.size()) > cfg.sliding_window) reuse = 0;
            if (assistant.loaded && assistant.ctx_frontier < reuse) reuse = 0;
        }
        if (assistant.loaded) {
            assistant.ctx_frontier = reuse;
        }
        prefix_hit_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0).count());

        int pos = reuse;
        int total = static_cast<int>(prompt.size());
        while (pos < total) {
            int step = std::min(chunk_cap, total - pos);
            int want_logits = (pos + step == total) ? 1 : 0;
            forward_batch(prompt.data() + pos, step, pos, want_logits, assistant.loaded);
            if (assistant.loaded) {
                assistant.materialize_context(step, pos, stream);
            }
            pos += step;
        }

        cached_tokens_hist = prompt;
        return reuse;
    }

    // Batch GPU argmax for M rows (M <= 16)
    void argmax_rows(int M, int32_t* h_out) {
        for (int m = 0; m < M; ++m) {
            const float* rp = d_logits + static_cast<int64_t>(m) * cfg.vocab_size;
            launch_glimmer_argmax(rp, d_am_val, d_am_idx, d_am_out + m, cfg.vocab_size, stream);
        }
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out, d_am_out, M * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    template <typename EmitFn>
    void decode_loop(
        int start_pos, const SamplingParams& sp, uint64_t& rng,
        std::unordered_map<int32_t, int>& counts,
        zako_think_guard::ThinkLoopGuard& think_guard,
        EmitFn emit_tok,
        uint32_t& out_tokens, int& out_dflash_steps, int& out_dflash_accepted)
    {
        out_tokens = 0;
        out_dflash_steps = 0;
        out_dflash_accepted = 0;
        int pos = start_pos;

        // First token from prefill logits
        int32_t tok = sample_from_row(0, sp, rng, counts);
        if (!emit_tok(tok)) return;
        out_tokens++;
        counts[tok]++;
        if (is_stop_token(tok, sp.stop_ids) || think_guard.observe_and_detect(tok)) return;

        bool use_dflash = assistant.loaded && (sp.temperature <= 1e-6f) && (sp.repetition_penalty == 1.0f);

        if (!use_dflash) {
            while (static_cast<int>(out_tokens) < sp.max_new && pos < max_seq) {
                forward_batch(&tok, 1, pos, 1, false);
                pos++;
                cached_tokens_hist.push_back(tok);

                tok = sample_from_row(0, sp, rng, counts);
                if (!emit_tok(tok)) return;
                out_tokens++;
                counts[tok]++;
                if (is_stop_token(tok, sp.stop_ids) || think_guard.observe_and_detect(tok)) return;
            }
            return;
        }

        // Exact Lossless Greedy DFlash-2 Speculative Decoding Loop!
        // Invariant: `tok` is the latest emitted & verified anchor token, NOT yet fed to target at `pos`.
        // Target KV cache & assistant context KV cache both cover [0 .. pos).
        int32_t block_ids[DFlash2Assistant::kBlockSize];
        int32_t target_argmax[DFlash2Assistant::kBlockSize];

        while (static_cast<int>(out_tokens) < sp.max_new && pos + DFlash2Assistant::kBlockSize <= max_seq) {
            // 1. Propose 15 draft tokens conditioned on anchor `tok` at `pos`
            assistant.propose_block(
                tok, pos, block_ids,
                embed_tokens.w_packed, embed_tokens.w_scale, embed_tokens.scale2,
                lm_head.w_packed, lm_head.w_scale, lm_head.scale2,
                cfg.output_mult, cfg.logit_softcap, cfg.vocab_size,
                d_logits, cublas, &fp4_lt, stream);

            // 2. Verify all 16 tokens [anchor, draft_1..15] in parallel with target
            forward_batch(block_ids, DFlash2Assistant::kBlockSize, pos, DFlash2Assistant::kBlockSize, true);
            argmax_rows(DFlash2Assistant::kBlockSize, target_argmax);

            // 3. Exact greedy verification
            int accepted_draft = 0;
            bool stopped = false;
            int32_t next_anchor = target_argmax[0];

            for (int i = 0; i < DFlash2Assistant::kBlockSize - 1; ++i) {
                int32_t t_tok = target_argmax[i];
                next_anchor = t_tok;
                if (!emit_tok(t_tok)) { stopped = true; break; }
                out_tokens++;
                counts[t_tok]++;
                if (is_stop_token(t_tok, sp.stop_ids) || think_guard.observe_and_detect(t_tok) ||
                    static_cast<int>(out_tokens) >= sp.max_new) {
                    stopped = true;
                    break;
                }
                if (t_tok == block_ids[i + 1]) {
                    accepted_draft++;
                } else {
                    break;
                }
            }

            // Bonus token if all 15 draft tokens matched!
            int committed = accepted_draft + 1; // target positions [pos .. pos + committed) are now verified!
            if (!stopped && accepted_draft == DFlash2Assistant::kBlockSize - 1) {
                int32_t bonus = target_argmax[DFlash2Assistant::kBlockSize - 1];
                next_anchor = bonus;
                if (!emit_tok(bonus)) { stopped = true; }
                else {
                    out_tokens++;
                    counts[bonus]++;
                    if (is_stop_token(bonus, sp.stop_ids) || think_guard.observe_and_detect(bonus) ||
                        static_cast<int>(out_tokens) >= sp.max_new) {
                        stopped = true;
                    }
                }
            }

            out_dflash_steps++;
            out_dflash_accepted += accepted_draft;

            // Commit the `committed` verified target positions into assistant context KV cache & prefix history
            for (int c = 0; c < committed; ++c) cached_tokens_hist.push_back(block_ids[c]);
            assistant.materialize_context(committed, pos, stream);
            pos += committed;
            tok = next_anchor;
            if (stopped) return;
        }

        // Tail fallback if near max_seq
        while (static_cast<int>(out_tokens) < sp.max_new && pos < max_seq) {
            forward_batch(&tok, 1, pos, 1, false);
            pos++;
            cached_tokens_hist.push_back(tok);
            tok = sample_from_row(0, sp, rng, counts);
            if (!emit_tok(tok)) return;
            out_tokens++;
            counts[tok]++;
            if (is_stop_token(tok, sp.stop_ids) || think_guard.observe_and_detect(tok)) return;
        }
    }

    int run_cli(const std::vector<int32_t>& prompt, const SamplingParams& sp) {
        if (prompt.empty()) {
            std::fprintf(stderr, "[zako-glimmer] Empty prompt\n");
            return 1;
        }
        uint64_t hit_ns = 0;
        auto t_pf0 = std::chrono::steady_clock::now();
        prefill_with_prefix_reuse(prompt, hit_ns);
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(stream));
        double pf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();

        uint64_t rng = sp.seed ? sp.seed : 42ULL;
        std::unordered_map<int32_t, int> counts;
        zako_think_guard::ThinkLoopGuard think_guard;
        think_guard.reset();
        std::vector<int32_t> generated;
        uint32_t n_tok = 0;
        int df_steps = 0, df_acc = 0;

        auto t_dec0 = std::chrono::steady_clock::now();
        decode_loop(
            static_cast<int>(prompt.size()), sp, rng, counts, think_guard,
            [&](int32_t t) { generated.push_back(t); return true; },
            n_tok, df_steps, df_acc);
        double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();

        std::printf("GENERATED_IDS:");
        for (size_t i = 0; i < generated.size(); ++i) {
            std::printf("%s%d", (i == 0 ? " " : ","), generated[i]);
        }
        std::printf("\n");
        double mean_accept = df_steps > 0 ? (1.0 + static_cast<double>(df_acc) / df_steps) : 1.0;
        std::fprintf(stderr, "[zako-glimmer] prefill=%zu tok (%.1f tok/s) | decode=%u tok in %.2fs (%.2f tok/s) | dflash2_steps=%d mean_tok/step=%.2f\n",
                     prompt.size(), static_cast<double>(prompt.size()) / std::max(pf_s, 1e-6),
                     n_tok, dec_s, static_cast<double>(n_tok) / std::max(dec_s, 1e-6),
                     df_steps, mean_accept);
        return 0;
    }

    int run_serve_uds(const std::string& sock_path) {
        zako_ipc::ZkipUdsServer server;
        if (!server.listen_path(sock_path)) {
            std::fprintf(stderr, "[zako-glimmer] Failed to listen UDS: %s\n", sock_path.c_str());
            return 1;
        }
        std::fprintf(stderr, "[zako-glimmer] ZKIP v1 UDS listening: %s (max_slots=1, max_ctx=%d, dflash2=%s)\n",
                     sock_path.c_str(), max_seq, assistant.loaded ? "ON" : "OFF");
        std::fflush(stderr);

        zako_ipc::ZkipUdsClient client;
        if (!server.accept_client(client)) {
            std::fprintf(stderr, "[zako-glimmer] Failed to accept UDS client on %s\n", sock_path.c_str());
            return 1;
        }
        if (!client.send_ready(0, 1, static_cast<uint32_t>(max_seq), 0)) {
            std::fprintf(stderr, "[zako-glimmer] Failed to send READY\n");
            return 1;
        }

        zako_ipc::ZkipHeader hdr{};
        std::vector<uint8_t> payload;
        while (!g_stop_requested.load()) {
            if (!client.recv_frame(hdr, payload)) break;
            auto op = static_cast<zako_ipc::Opcode>(hdr.msg_type);
            if (op == zako_ipc::Opcode::QUIT) break;
            if (op == zako_ipc::Opcode::PING) {
                client.send_pong(hdr.req_id, payload.data(), static_cast<uint32_t>(payload.size()));
                continue;
            }
            if (op != zako_ipc::Opcode::ADD) continue;

            zako_ipc::ZkipAddReq req{};
            if (!zako_ipc::decode_add_payload(payload.data(), payload.size(), req)) {
                client.send_err(hdr.req_id, 400, "Invalid ADD payload");
                continue;
            }

            std::vector<int32_t> prompt;
            prompt.reserve(req.prompt_ids.size());
            for (uint32_t id : req.prompt_ids) prompt.push_back(static_cast<int32_t>(id));
            if (prompt.empty() || static_cast<int>(prompt.size()) >= max_seq) {
                client.send_err(hdr.req_id, 400, "Prompt empty or exceeds max_seq");
                continue;
            }

            SamplingParams sp;
            sp.temperature        = req.hdr.temperature;
            sp.top_p              = (req.hdr.top_p > 0.0f) ? req.hdr.top_p : 0.95f;
            sp.top_k              = (req.hdr.top_k > 0u) ? static_cast<int>(req.hdr.top_k) : 64;
            sp.repetition_penalty = (req.hdr.repetition_penalty > 0.0f) ? req.hdr.repetition_penalty : 1.0f;
            sp.seed               = req.hdr.seed ? req.hdr.seed : 42ULL;
            sp.max_new            = std::min(static_cast<int>(req.hdr.max_new), max_seq - static_cast<int>(prompt.size()));
            for (uint32_t s : req.stop_ids) sp.stop_ids.push_back(static_cast<int32_t>(s));

            uint64_t prefix_hit_ns = 0;
            auto t_pf0 = std::chrono::steady_clock::now();
            int cached = prefill_with_prefix_reuse(prompt, prefix_hit_ns);
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(stream));
            double pf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();

            uint64_t rng = sp.seed;
            std::unordered_map<int32_t, int> counts;
            zako_think_guard::ThinkLoopGuard think_guard;
            think_guard.reset();
            uint32_t completion_tokens = 0;
            int df_steps = 0, df_acc = 0;
            bool cancelled = false;
            auto t_dec0 = std::chrono::steady_clock::now();

            decode_loop(
                static_cast<int>(prompt.size()), sp, rng, counts, think_guard,
                [&](int32_t tok) -> bool {
                    while (zako_ipc::poll_readable(client.fd(), 0)) {
                        zako_ipc::ZkipHeader chdr{};
                        std::vector<uint8_t> cpay;
                        if (!client.recv_frame(chdr, cpay)) { cancelled = true; return false; }
                        auto cop = static_cast<zako_ipc::Opcode>(chdr.msg_type);
                        if (cop == zako_ipc::Opcode::CANCEL && chdr.req_id == hdr.req_id) {
                            cancelled = true; return false;
                        } else if (cop == zako_ipc::Opcode::QUIT) {
                            g_stop_requested.store(true); cancelled = true; return false;
                        } else if (cop == zako_ipc::Opcode::PING) {
                            client.send_pong(chdr.req_id, cpay.data(), static_cast<uint32_t>(cpay.size()));
                        }
                    }
                    uint32_t u_tok = static_cast<uint32_t>(tok);
                    if (!client.send_tok(hdr.req_id, 0, &u_tok, 1)) { cancelled = true; return false; }
                    return true;
                },
                completion_tokens, df_steps, df_acc);

            double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
            zako_ipc::ZkipDone done{};
            done.completion_tokens = completion_tokens;
            done.cached_tokens     = static_cast<uint32_t>(cached);
            done.prefill_tps       = static_cast<float>(static_cast<double>(prompt.size() - cached) / std::max(pf_s, 1e-6));
            done.decode_tps        = static_cast<float>(static_cast<double>(completion_tokens) / std::max(dec_s, 1e-6));
            done.prefix_hit_ns     = prefix_hit_ns;
            done.think_loop_cuts   = static_cast<uint32_t>(think_guard.loop_cuts);
            client.send_done(hdr.req_id, cancelled ? zako_ipc::FLAG_CANCELLED : 0u, done);
        }
        client.close();
        return 0;
    }
};

static std::vector<int32_t> parse_csv_i32(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

} // namespace glimmer

int main(int argc, char** argv) {
    std::signal(SIGINT, glimmer::handle_sig);
    std::signal(SIGTERM, glimmer::handle_sig);

    std::string model_path;
    std::string assistant_path;
    std::string serve_uds;
    std::string prompt_csv;
    int max_seq = 32768;
    glimmer::SamplingParams sp;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", a.c_str());
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--model")            model_path     = next_val();
        else if (a == "--assistant")   assistant_path = next_val();
        else if (a == "--serve-uds" || a == "--ipc-uds") serve_uds = next_val();
        else if (a == "--prompt-ids")  prompt_csv     = next_val();
        else if (a == "--max-seq")     max_seq        = std::stoi(next_val());
        else if (a == "--max-new")     sp.max_new     = std::stoi(next_val());
        else if (a == "--temp")        sp.temperature = std::stof(next_val());
        else if (a == "--top-p")       sp.top_p       = std::stof(next_val());
        else if (a == "--top-k")       sp.top_k       = std::stoi(next_val());
        else if (a == "--seed")        sp.seed        = std::stoull(next_val());
        else if (a == "--max-slots" || a == "--kv-cache-dtype" || a == "--kv-budget-gib" || a == "--kv" || a == "--mode" || a == "--dflash" || a == "--vision") {
            (void)next_val();
        } else if (a == "--ipc-batch") {
            // single-slot native engine
        }
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: zako-glimmer --model <path.glfp4> [--assistant <path.glas>] [--max-seq N] [--serve-uds <sock> | --prompt-ids 1,2,3]\n");
        return 1;
    }

    glimmer::GlimmerEngine eng;
    eng.load_model(model_path, assistant_path, max_seq);

    if (!serve_uds.empty()) {
        return eng.run_serve_uds(serve_uds);
    }
    return eng.run_cli(glimmer::parse_csv_i32(prompt_csv), sp);
}
