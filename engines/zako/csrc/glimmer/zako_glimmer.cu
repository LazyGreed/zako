#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
// zako-glimmer: Native Blackwell sm_121a NVFP4 Inference Engine for Muse Glimmer 1.5 (30B)
// Exact 52L 3:1 SWA-2048/Global-NoPE hybrid forward pass + DFlash-2 5L speculative decoding,
// ZKIP UDS server, prefix KV reuse, and ThinkLoopGuard.

#include "glimmer_kernels.cuh"
#include "glimmer_dflash2.cuh"
#include "../include/adaptive_spec_controller.hpp"
#include "glimmer_vision.cuh"
#include "../gemma4/gemma4_format.hpp"
#include "../include/zako_ipc_uds.hpp"
#include "../include/zako_logprobs.cuh"
#include "../include/zako_think_guard.hpp"
#include "../include/glimmer_think_guard.hpp"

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
#include <deque>
#include <mutex>
#include <condition_variable>
#include <thread>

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
    uint8_t* w_packed     = nullptr;
    uint8_t* w_scale      = nullptr;
    uint8_t* w_scale_swiz = nullptr;
    float    scale2       = 1.0f;
    int      N            = 0;
    int      K            = 0;
    bool     swizzled     = false;
};

struct GlimmerLayerWeights {
    __nv_bfloat16* input_ln     = nullptr;
    __nv_bfloat16* post_attn_ln = nullptr;
    __nv_bfloat16* pre_ff_ln    = nullptr;
    __nv_bfloat16* post_ff_ln   = nullptr;

    Nvfp4Linear q_proj, k_proj, v_proj, gate_proj, o_proj;
    Nvfp4Linear mlp_gate, mlp_up, mlp_down;
    Nvfp4Linear qkvg_fused;
    Nvfp4Linear mlp_gu_fused;
};

struct SamplingParams {
    float    temperature        = 0.0f;
    float    top_p              = 0.95f;
    float    min_p              = 0.0f;
    int      top_k              = 64;
    float    repetition_penalty = 1.0f;
    float    presence_penalty   = 0.0f;
    float    frequency_penalty  = 0.0f;
    int      think_budget       = 0;
    uint64_t seed               = 42ULL;
    int      max_new            = 256;
    std::vector<int32_t> stop_ids;
};

static std::atomic<bool> g_stop_requested{false};
static void handle_sig(int) { g_stop_requested.store(true); }

static __global__ void mask_eos_logits_kernel(
    float* row_logits, int vocab_size, int eos_id, int eot_id
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (eos_id >= 0 && eos_id < vocab_size) row_logits[eos_id] = -INFINITY;
        if (eot_id >= 0 && eot_id < vocab_size) row_logits[eot_id] = -INFINITY;
    }
}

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
    int max_slots = 1;
    int chunk_cap = 512;
    enum class KvMode { BF16 = 0, FP8 = 1, NVFP4_MIXED = 2 };
    KvMode kv_mode = KvMode::BF16;

    cudaStream_t   stream = nullptr;
    cublasHandle_t cublas = nullptr;

    Nvfp4Linear embed_tokens;
    Nvfp4Linear lm_head;
    __nv_bfloat16* final_norm = nullptr;
    std::vector<GlimmerLayerWeights> layers;
    std::vector<void*> gpu_allocs;
    uint8_t* d_weight_slab = nullptr;

    std::vector<__nv_bfloat16*> k_caches; // alias to slot 0 for CLI compatibility
    std::vector<__nv_bfloat16*> v_caches;
    std::vector<std::vector<__nv_bfloat16*>> slot_k_caches;
    std::vector<std::vector<__nv_bfloat16*>> slot_v_caches;
    std::vector<std::vector<uint8_t*>>       slot_k_caches_fp8;
    std::vector<std::vector<uint8_t*>>       slot_v_caches_fp8;
    std::vector<std::vector<float*>>         slot_k_scales_fp8;
    std::vector<std::vector<float*>>         slot_v_scales_fp8;
    std::vector<std::vector<uint8_t*>>       slot_k_caches_fp4;
    std::vector<std::vector<uint8_t*>>       slot_v_caches_fp4;
    std::vector<std::vector<uint8_t*>>       slot_k_scales_fp4;
    std::vector<std::vector<uint8_t*>>       slot_v_scales_fp4;
    std::vector<std::vector<int32_t>>        slot_cached_tokens;
    std::vector<int>                         slot_global_cap;
    double                                   kv_budget_gib = 0.0;
    int                                      max_batch_tokens = DFlash2Assistant::kMaxDraftTokens;
    __nv_bfloat16** d_batch_k_ptrs_all = nullptr; // [num_layers * max_slots]
    __nv_bfloat16** d_batch_v_ptrs_all = nullptr; // [num_layers * max_slots]
    uint8_t**       d_batch_k_fp8_ptrs_all   = nullptr;
    uint8_t**       d_batch_v_fp8_ptrs_all   = nullptr;
    float**         d_batch_ks_fp8_ptrs_all  = nullptr;
    float**         d_batch_vs_fp8_ptrs_all  = nullptr;
    uint8_t**       d_batch_k_fp4_ptrs_all   = nullptr;
    uint8_t**       d_batch_v_fp4_ptrs_all   = nullptr;
    uint8_t**       d_batch_ks_fp4_ptrs_all  = nullptr;
    uint8_t**       d_batch_vs_fp4_ptrs_all  = nullptr;
    int*            d_batch_positions  = nullptr; // [max_slots]
    int*            d_pos_start        = nullptr; // [1] device pos_start for CUDA Graph capture
    std::unordered_map<uint64_t, cudaGraphExec_t> decode_graphs;
    std::unordered_map<uint64_t, int>             decode_graph_state; // 0=unseen, 1=warmed, 2=captured, -1=disabled
    std::unordered_map<int, cudaGraphExec_t>      batched_graphs;
    std::unordered_map<int, int>                  batched_graph_state;
    std::vector<__nv_bfloat16*> h_batch_k_ptrs;
    std::vector<__nv_bfloat16*> h_batch_v_ptrs;
    std::vector<uint8_t*>       h_batch_k_fp8_ptrs;
    std::vector<uint8_t*>       h_batch_v_fp8_ptrs;
    std::vector<float*>         h_batch_ks_fp8_ptrs;
    std::vector<float*>         h_batch_vs_fp8_ptrs;
    std::vector<uint8_t*>       h_batch_k_fp4_ptrs;
    std::vector<uint8_t*>       h_batch_v_fp4_ptrs;
    std::vector<uint8_t*>       h_batch_ks_fp4_ptrs;
    std::vector<uint8_t*>       h_batch_vs_fp4_ptrs;

    int32_t*       d_tok_ids   = nullptr;
    float*         d_hidden    = nullptr;
    float*         d_normed    = nullptr;
    float*         d_q         = nullptr;
    float*         d_k         = nullptr;
    float*         d_v         = nullptr;
    float*         d_agate     = nullptr;
    float*         d_attn_out  = nullptr;
    float*         d_proj_out  = nullptr;
    float*         d_qkvg      = nullptr;
    float*         d_mlp_gu    = nullptr;
    float*         d_mlp_gate  = nullptr;
    float*         d_mlp_up    = nullptr;
    float*         d_tc_part_o = nullptr; // [512, num_q_heads, head_dim] Split-KV scratch
    float*         d_tc_part_m = nullptr; // [512, num_q_heads]
    float*         d_tc_part_l = nullptr; // [512, num_q_heads]
    float*         d_logits    = nullptr; // [16, V]

    __nv_bfloat16* d_x_bf16    = nullptr;
    __nv_bfloat16* d_w_bf16    = nullptr;

    float*         d_am_val    = nullptr;
    int32_t*       d_am_idx    = nullptr;
    int32_t*       d_am_out    = nullptr; // [16]

    std::vector<float>   h_logits;
    std::vector<int32_t> cached_tokens_hist;

    BlackwellFp4Lt       fp4_lt;
    DFlash2Assistant     assistant;
    static zako::DynamicSpecCutoff make_spec_cutoff() {
        auto scfg = zako::DynamicSpecCutoffConfig::from_env();
        if (!std::getenv("ZAKO_SPEC_MAX_BATCH")) scfg.max_batch = DFlash2Assistant::kMaxDraftBatch;
        return zako::DynamicSpecCutoff{scfg};
    }
    zako::DynamicSpecCutoff spec_cutoff{make_spec_cutoff()};
    GlimmerVisionEncoder vision;
    float*               d_vis_embeds     = nullptr;
    int                  vis_embeds_cap   = 0;

    void ensure_vis_embeds(int total_tokens) {
        if (total_tokens <= vis_embeds_cap) return;
        if (d_vis_embeds) cudaFree(d_vis_embeds);
        vis_embeds_cap = std::max(total_tokens, 1024);
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_vis_embeds, static_cast<size_t>(vis_embeds_cap) * cfg.hidden_size * sizeof(float)));
    }

    int32_t* d_topk64_ids  = nullptr;
    float*   d_topk64_vals = nullptr;

    ~GlimmerEngine() {
        if (d_topk64_ids)  { cudaFree(d_topk64_ids);  d_topk64_ids = nullptr; }
        if (d_topk64_vals) { cudaFree(d_topk64_vals); d_topk64_vals = nullptr; }
        for (auto& kv : decode_graphs)  if (kv.second) cudaGraphExecDestroy(kv.second);
        for (auto& kv : batched_graphs) if (kv.second) cudaGraphExecDestroy(kv.second);
        decode_graphs.clear();
        batched_graphs.clear();
        for (int s = 0; s < static_cast<int>(slot_global_cap.size()); ++s) {
            free_slot_kv(s, false);
        }
        if (d_vis_embeds) cudaFree(d_vis_embeds);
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

    void stream_weight_slab(const gemma4::G4MmapFile& f) {
        const uint64_t payload_sz = f.payload_size();
        if (payload_sz == 0 || f.fd() < 0) return;

        auto t_slab0 = std::chrono::steady_clock::now();
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_weight_slab, payload_sz));
        gpu_allocs.push_back(d_weight_slab);

        constexpr size_t kChunk = 64ULL * 1024ULL * 1024ULL;
        const size_t stage_bytes = static_cast<size_t>(std::min<uint64_t>(kChunk, payload_sz));
        void* h_stage[2] = {nullptr, nullptr};
        GLIMMER_CUDA_CHECK(cudaMallocHost(&h_stage[0], stage_bytes));
        GLIMMER_CUDA_CHECK(cudaMallocHost(&h_stage[1], stage_bytes));
        cudaStream_t copy_stream = nullptr;
        cudaEvent_t buf_done[2] = {nullptr, nullptr};
        GLIMMER_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
        GLIMMER_CUDA_CHECK(cudaEventCreateWithFlags(&buf_done[0], cudaEventDisableTiming));
        GLIMMER_CUDA_CHECK(cudaEventCreateWithFlags(&buf_done[1], cudaEventDisableTiming));
        bool buf_in_flight[2] = {false, false};

        const int fd = f.fd();
        const uint64_t data_start = f.header().data_start;
        ::posix_fadvise(fd, static_cast<off_t>(data_start),
                        static_cast<off_t>(std::min<uint64_t>(2ULL * kChunk, payload_sz)),
                        POSIX_FADV_WILLNEED);
        uint64_t copied = 0;
        int cur = 0;
        while (copied < payload_sz) {
            if (buf_in_flight[cur]) {
                GLIMMER_CUDA_CHECK(cudaEventSynchronize(buf_done[cur]));
                buf_in_flight[cur] = false;
            }
            const size_t to_read = static_cast<size_t>(std::min<uint64_t>(kChunk, payload_sz - copied));
            if (copied + to_read < payload_sz) {
                const uint64_t next_off = data_start + copied + to_read;
                const size_t next_len = static_cast<size_t>(std::min<uint64_t>(kChunk, payload_sz - copied - to_read));
                ::posix_fadvise(fd, static_cast<off_t>(next_off), static_cast<off_t>(next_len),
                                POSIX_FADV_WILLNEED);
            }
            size_t got = 0;
            while (got < to_read) {
                ssize_t r = ::pread(fd, static_cast<uint8_t*>(h_stage[cur]) + got,
                                    to_read - got, static_cast<off_t>(data_start + copied + got));
                if (r < 0 && errno == EINTR) {
                    continue;
                }
                if (r <= 0) {
                    std::fprintf(stderr, "[zako-glimmer] pread failed at offset %llu (errno=%d)\n",
                                 static_cast<unsigned long long>(data_start + copied + got), errno);
                    cudaStreamSynchronize(copy_stream);
                    cudaEventDestroy(buf_done[0]);
                    cudaEventDestroy(buf_done[1]);
                    cudaStreamDestroy(copy_stream);
                    cudaFreeHost(h_stage[0]);
                    cudaFreeHost(h_stage[1]);
                    std::exit(1);
                }
                got += static_cast<size_t>(r);
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_weight_slab + copied, h_stage[cur], to_read,
                                               cudaMemcpyHostToDevice, copy_stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(buf_done[cur], copy_stream));
            buf_in_flight[cur] = true;
            ::posix_fadvise(fd, static_cast<off_t>(data_start + copied), static_cast<off_t>(to_read),
                            POSIX_FADV_DONTNEED);
            copied += to_read;
            cur ^= 1;
        }
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(copy_stream));
        GLIMMER_CUDA_CHECK(cudaEventDestroy(buf_done[0]));
        GLIMMER_CUDA_CHECK(cudaEventDestroy(buf_done[1]));
        GLIMMER_CUDA_CHECK(cudaStreamDestroy(copy_stream));
        GLIMMER_CUDA_CHECK(cudaFreeHost(h_stage[0]));
        GLIMMER_CUDA_CHECK(cudaFreeHost(h_stage[1]));
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_slab0).count();
        std::fprintf(stderr, "[zako-glimmer] Streamed %.2f GiB weight slab to GPU in %.2fs\n",
                     static_cast<double>(payload_sz) / (1024.0 * 1024.0 * 1024.0), sec);
    }

    void* upload_tensor(const gemma4::G4MmapFile& f, const std::string& name) {
        auto tv = f.find(name);
        if (!tv.data) {
            std::fprintf(stderr, "[zako-glimmer] Missing tensor: %s\n", name.c_str());
            std::exit(1);
        }
        if (d_weight_slab != nullptr) {
            return d_weight_slab + tv.rel_offset;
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

    template <typename T>
    T* slot_kv_alloc(size_t count) {
        T* ptr = nullptr;
        GLIMMER_CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
        return ptr;
    }

    size_t kv_bytes_for_cap(int global_cap) const {
        if (global_cap <= 0) return 0;
        const int KVdim = cfg.num_kv_heads * cfg.head_dim;
        size_t bytes = 0;
        for (int l = 0; l < cfg.num_layers; ++l) {
            bool sliding = cfg.is_sliding_layer(l);
            int cap = sliding ? cfg.sliding_window : global_cap;
            if (kv_mode == KvMode::FP8) {
                bytes += static_cast<size_t>(cap) * KVdim * 2 * sizeof(uint8_t)
                       + static_cast<size_t>(cap) * cfg.num_kv_heads * 2 * sizeof(float);
            } else if (kv_mode == KvMode::NVFP4_MIXED) {
                if (sliding) {
                    bytes += static_cast<size_t>(cap) * KVdim * 2 * sizeof(__nv_bfloat16);
                } else {
                    bytes += static_cast<size_t>(cap) * cfg.num_kv_heads * (cfg.head_dim >> 1) * 2
                           + static_cast<size_t>(cap) * cfg.num_kv_heads * (cfg.head_dim >> 4) * 2;
                }
            } else {
                bytes += static_cast<size_t>(cap) * KVdim * 2 * sizeof(__nv_bfloat16);
            }
        }
        return bytes;
    }

    size_t total_allocated_kv_bytes() const {
        size_t total = 0;
        for (int c : slot_global_cap) total += kv_bytes_for_cap(c);
        return total;
    }

    void invalidate_slot_decode_graphs(int slot) {
        for (auto it = decode_graphs.begin(); it != decode_graphs.end(); ) {
            if (static_cast<int>(it->first >> 16) == slot) {
                if (it->second) cudaGraphExecDestroy(it->second);
                decode_graph_state.erase(it->first);
                it = decode_graphs.erase(it);
            } else {
                ++it;
            }
        }
    }

    void free_slot_kv(int slot, bool sync_stream = true) {
        if (slot < 0 || slot >= static_cast<int>(slot_global_cap.size())) return;
        if (slot_global_cap[slot] == 0) return;
        if (sync_stream && stream) cudaStreamSynchronize(stream);
        invalidate_slot_decode_graphs(slot);
        auto free_vec = [](auto& vec) {
            for (auto* p : vec) if (p) cudaFree(p);
            vec.clear();
        };
        if (slot < static_cast<int>(slot_k_caches.size()))      free_vec(slot_k_caches[slot]);
        if (slot < static_cast<int>(slot_v_caches.size()))      free_vec(slot_v_caches[slot]);
        if (slot < static_cast<int>(slot_k_caches_fp8.size()))  free_vec(slot_k_caches_fp8[slot]);
        if (slot < static_cast<int>(slot_v_caches_fp8.size()))  free_vec(slot_v_caches_fp8[slot]);
        if (slot < static_cast<int>(slot_k_scales_fp8.size()))  free_vec(slot_k_scales_fp8[slot]);
        if (slot < static_cast<int>(slot_v_scales_fp8.size()))  free_vec(slot_v_scales_fp8[slot]);
        if (slot < static_cast<int>(slot_k_caches_fp4.size()))  free_vec(slot_k_caches_fp4[slot]);
        if (slot < static_cast<int>(slot_v_caches_fp4.size()))  free_vec(slot_v_caches_fp4[slot]);
        if (slot < static_cast<int>(slot_k_scales_fp4.size()))  free_vec(slot_k_scales_fp4[slot]);
        if (slot < static_cast<int>(slot_v_scales_fp4.size()))  free_vec(slot_v_scales_fp4[slot]);
        if (slot < static_cast<int>(slot_cached_tokens.size())) slot_cached_tokens[slot].clear();
        slot_global_cap[slot] = 0;
        if (assistant.loaded) {
            assistant.free_slot(slot);
        }
        if (slot == 0 && kv_mode == KvMode::BF16) {
            k_caches.clear();
            v_caches.clear();
        }
    }

    int round_slot_kv_cap(int required_tokens) const {
        int min_cap = std::min(max_seq, 16384);
        int cap = min_cap;
        while (cap < required_tokens && cap < max_seq) {
            cap = (cap > max_seq / 2) ? max_seq : (cap * 2);
        }
        return std::min(max_seq, std::max(min_cap, cap));
    }

    void ensure_slot_kv(int slot, int required_tokens = 16384, int preserve_tokens = 0) {
        if (slot < 0 || slot >= max_slots) return;
        const int target = round_slot_kv_cap(required_tokens);
        const int old_cap = slot_global_cap[slot];
        if (old_cap >= target) return;

        const int KVdim = cfg.num_kv_heads * cfg.head_dim;
        const int copy_len = (old_cap > 0 && preserve_tokens > 0) ? std::min(preserve_tokens, old_cap) : 0;

        if (old_cap > 0) {
            if (stream) GLIMMER_CUDA_CHECK(cudaStreamSynchronize(stream));
            invalidate_slot_decode_graphs(slot);
        }

        if (kv_mode == KvMode::FP8) {
            std::vector<uint8_t*> nk(cfg.num_layers, nullptr), nv(cfg.num_layers, nullptr);
            std::vector<float*>   nks(cfg.num_layers, nullptr), nvs(cfg.num_layers, nullptr);
            std::vector<void*>    old_ptrs;
            for (int l = 0; l < cfg.num_layers; ++l) {
                bool sliding = cfg.is_sliding_layer(l);
                if (old_cap > 0 && sliding) {
                    nk[l] = slot_k_caches_fp8[slot][l]; nv[l] = slot_v_caches_fp8[slot][l];
                    nks[l] = slot_k_scales_fp8[slot][l]; nvs[l] = slot_v_scales_fp8[slot][l];
                    continue;
                }
                int cap = sliding ? cfg.sliding_window : target;
                nk[l]  = slot_kv_alloc<uint8_t>(static_cast<size_t>(cap) * KVdim);
                nv[l]  = slot_kv_alloc<uint8_t>(static_cast<size_t>(cap) * KVdim);
                nks[l] = slot_kv_alloc<float>(static_cast<size_t>(cap) * cfg.num_kv_heads);
                nvs[l] = slot_kv_alloc<float>(static_cast<size_t>(cap) * cfg.num_kv_heads);
                if (copy_len > 0 && !sliding) {
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(nk[l], slot_k_caches_fp8[slot][l], static_cast<size_t>(copy_len) * KVdim, cudaMemcpyDeviceToDevice, stream));
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(nv[l], slot_v_caches_fp8[slot][l], static_cast<size_t>(copy_len) * KVdim, cudaMemcpyDeviceToDevice, stream));
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(nks[l], slot_k_scales_fp8[slot][l], static_cast<size_t>(copy_len) * cfg.num_kv_heads * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(nvs[l], slot_v_scales_fp8[slot][l], static_cast<size_t>(copy_len) * cfg.num_kv_heads * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                }
                if (old_cap > 0 && !sliding) {
                    old_ptrs.push_back(slot_k_caches_fp8[slot][l]);
                    old_ptrs.push_back(slot_v_caches_fp8[slot][l]);
                    old_ptrs.push_back(slot_k_scales_fp8[slot][l]);
                    old_ptrs.push_back(slot_v_scales_fp8[slot][l]);
                }
            }
            if (!old_ptrs.empty()) {
                if (copy_len > 0) GLIMMER_CUDA_CHECK(cudaStreamSynchronize(stream));
                for (void* p : old_ptrs) cudaFree(p);
            }
            slot_k_caches_fp8[slot] = std::move(nk); slot_v_caches_fp8[slot] = std::move(nv);
            slot_k_scales_fp8[slot] = std::move(nks); slot_v_scales_fp8[slot] = std::move(nvs);
        } else if (kv_mode == KvMode::NVFP4_MIXED) {
            std::vector<__nv_bfloat16*> nk(cfg.num_layers, nullptr), nv(cfg.num_layers, nullptr);
            std::vector<uint8_t*> nkf4(cfg.num_layers, nullptr), nvf4(cfg.num_layers, nullptr);
            std::vector<uint8_t*> nks4(cfg.num_layers, nullptr), nvs4(cfg.num_layers, nullptr);
            std::vector<void*>    old_ptrs;
            for (int l = 0; l < cfg.num_layers; ++l) {
                if (cfg.is_sliding_layer(l)) {
                    if (old_cap > 0) {
                        nk[l] = slot_k_caches[slot][l]; nv[l] = slot_v_caches[slot][l];
                    } else {
                        size_t elems = static_cast<size_t>(cfg.sliding_window) * KVdim;
                        nk[l] = slot_kv_alloc<__nv_bfloat16>(elems);
                        nv[l] = slot_kv_alloc<__nv_bfloat16>(elems);
                    }
                } else {
                    size_t code_bytes  = static_cast<size_t>(target) * cfg.num_kv_heads * (cfg.head_dim >> 1);
                    size_t scale_bytes = static_cast<size_t>(target) * cfg.num_kv_heads * (cfg.head_dim >> 4);
                    nkf4[l] = slot_kv_alloc<uint8_t>(code_bytes);
                    nvf4[l] = slot_kv_alloc<uint8_t>(code_bytes);
                    nks4[l] = slot_kv_alloc<uint8_t>(scale_bytes);
                    nvs4[l] = slot_kv_alloc<uint8_t>(scale_bytes);
                    if (copy_len > 0) {
                        size_t c_copy = static_cast<size_t>(copy_len) * cfg.num_kv_heads * (cfg.head_dim >> 1);
                        size_t s_copy = static_cast<size_t>(copy_len) * cfg.num_kv_heads * (cfg.head_dim >> 4);
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(nkf4[l], slot_k_caches_fp4[slot][l], c_copy, cudaMemcpyDeviceToDevice, stream));
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(nvf4[l], slot_v_caches_fp4[slot][l], c_copy, cudaMemcpyDeviceToDevice, stream));
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(nks4[l], slot_k_scales_fp4[slot][l], s_copy, cudaMemcpyDeviceToDevice, stream));
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(nvs4[l], slot_v_scales_fp4[slot][l], s_copy, cudaMemcpyDeviceToDevice, stream));
                    }
                    if (old_cap > 0) {
                        old_ptrs.push_back(slot_k_caches_fp4[slot][l]);
                        old_ptrs.push_back(slot_v_caches_fp4[slot][l]);
                        old_ptrs.push_back(slot_k_scales_fp4[slot][l]);
                        old_ptrs.push_back(slot_v_scales_fp4[slot][l]);
                    }
                }
            }
            if (!old_ptrs.empty()) {
                if (copy_len > 0) GLIMMER_CUDA_CHECK(cudaStreamSynchronize(stream));
                for (void* p : old_ptrs) cudaFree(p);
            }
            slot_k_caches[slot] = std::move(nk); slot_v_caches[slot] = std::move(nv);
            slot_k_caches_fp4[slot] = std::move(nkf4); slot_v_caches_fp4[slot] = std::move(nvf4);
            slot_k_scales_fp4[slot] = std::move(nks4); slot_v_scales_fp4[slot] = std::move(nvs4);
        } else {
            std::vector<__nv_bfloat16*> nk(cfg.num_layers, nullptr), nv(cfg.num_layers, nullptr);
            std::vector<void*> old_ptrs;
            for (int l = 0; l < cfg.num_layers; ++l) {
                bool sliding = cfg.is_sliding_layer(l);
                if (old_cap > 0 && sliding) {
                    nk[l] = slot_k_caches[slot][l]; nv[l] = slot_v_caches[slot][l];
                    continue;
                }
                int cap = sliding ? cfg.sliding_window : target;
                nk[l] = slot_kv_alloc<__nv_bfloat16>(static_cast<size_t>(cap) * KVdim);
                nv[l] = slot_kv_alloc<__nv_bfloat16>(static_cast<size_t>(cap) * KVdim);
                if (copy_len > 0 && !sliding) {
                    size_t c_bytes = static_cast<size_t>(copy_len) * KVdim * sizeof(__nv_bfloat16);
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(nk[l], slot_k_caches[slot][l], c_bytes, cudaMemcpyDeviceToDevice, stream));
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(nv[l], slot_v_caches[slot][l], c_bytes, cudaMemcpyDeviceToDevice, stream));
                }
                if (old_cap > 0 && !sliding) {
                    old_ptrs.push_back(slot_k_caches[slot][l]);
                    old_ptrs.push_back(slot_v_caches[slot][l]);
                }
            }
            if (!old_ptrs.empty()) {
                if (copy_len > 0) GLIMMER_CUDA_CHECK(cudaStreamSynchronize(stream));
                for (void* p : old_ptrs) cudaFree(p);
            }
            slot_k_caches[slot] = std::move(nk); slot_v_caches[slot] = std::move(nv);
            if (slot == 0) {
                k_caches = slot_k_caches[0];
                v_caches = slot_v_caches[0];
            }
        }
        if (old_cap > 0 && copy_len == 0) {
            slot_cached_tokens[slot].clear();
        }
        slot_global_cap[slot] = target;
    }

    void reclaim_idle_kv(const std::vector<bool>& slot_used) {
        const size_t budget_bytes = (kv_budget_gib > 0.0)
            ? static_cast<size_t>(kv_budget_gib * 1024.0 * 1024.0 * 1024.0)
            : 0;
        for (int s = max_slots - 1; s >= 1; --s) {
            if (slot_used[s] || slot_global_cap[s] == 0) continue;
            bool over_budget = (budget_bytes > 0 && total_allocated_kv_bytes() > budget_bytes);
            bool oversized_burst = (s >= 4 && slot_global_cap[s] > 65536);
            if (over_budget || oversized_burst) {
                free_slot_kv(s, true);
            }
        }
    }

    void load_model(const std::string& path, const std::string& assistant_path, int max_seq_in, int max_slots_in = 1, const std::string& vision_path = "", KvMode req_kv_mode = KvMode::BF16) {
        max_seq = max_seq_in;
        kv_mode = req_kv_mode;
        max_slots = std::max(1, std::min(max_slots_in, 64));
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

        stream_weight_slab(f);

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

        slot_k_caches.resize(max_slots);
        slot_v_caches.resize(max_slots);
        slot_k_caches_fp8.resize(max_slots);
        slot_v_caches_fp8.resize(max_slots);
        slot_k_scales_fp8.resize(max_slots);
        slot_v_scales_fp8.resize(max_slots);
        slot_k_caches_fp4.resize(max_slots);
        slot_v_caches_fp4.resize(max_slots);
        slot_k_scales_fp4.resize(max_slots);
        slot_v_scales_fp4.resize(max_slots);
        slot_cached_tokens.resize(max_slots);
        slot_global_cap.assign(max_slots, 0);
        ensure_slot_kv(0, std::min(max_seq, 16384));
        if (kv_mode == KvMode::BF16) {
            k_caches = slot_k_caches[0];
            v_caches = slot_v_caches[0];
        }
        {
            size_t free_vram = 0, total_vram = 0;
            if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess && free_vram > (24ULL << 30)) {
                chunk_cap = std::max(chunk_cap, 1024);
            }
        }
        chunk_cap = std::max(chunk_cap, DFlash2Assistant::kMaxDraftTokens);
        max_batch_tokens = std::max({max_slots, DFlash2Assistant::kMaxDraftTokens, chunk_cap});
        const int max_logit_rows = std::max(max_slots, 128);
        size_t total_kv_bytes = kv_bytes_for_cap(slot_global_cap[0]);
        size_t batch_ptr_n = static_cast<size_t>(cfg.num_layers) * max_batch_tokens;
        if (kv_mode == KvMode::FP8) {
            d_batch_k_fp8_ptrs_all  = gpu_alloc<uint8_t*>(batch_ptr_n);
            d_batch_v_fp8_ptrs_all  = gpu_alloc<uint8_t*>(batch_ptr_n);
            d_batch_ks_fp8_ptrs_all = gpu_alloc<float*>(batch_ptr_n);
            d_batch_vs_fp8_ptrs_all = gpu_alloc<float*>(batch_ptr_n);
            h_batch_k_fp8_ptrs.resize(batch_ptr_n, nullptr);
            h_batch_v_fp8_ptrs.resize(batch_ptr_n, nullptr);
            h_batch_ks_fp8_ptrs.resize(batch_ptr_n, nullptr);
            h_batch_vs_fp8_ptrs.resize(batch_ptr_n, nullptr);
        } else if (kv_mode == KvMode::NVFP4_MIXED) {
            d_batch_k_ptrs_all      = gpu_alloc<__nv_bfloat16*>(batch_ptr_n);
            d_batch_v_ptrs_all      = gpu_alloc<__nv_bfloat16*>(batch_ptr_n);
            h_batch_k_ptrs.resize(batch_ptr_n, nullptr);
            h_batch_v_ptrs.resize(batch_ptr_n, nullptr);
            d_batch_k_fp4_ptrs_all  = gpu_alloc<uint8_t*>(batch_ptr_n);
            d_batch_v_fp4_ptrs_all  = gpu_alloc<uint8_t*>(batch_ptr_n);
            d_batch_ks_fp4_ptrs_all = gpu_alloc<uint8_t*>(batch_ptr_n);
            d_batch_vs_fp4_ptrs_all = gpu_alloc<uint8_t*>(batch_ptr_n);
            h_batch_k_fp4_ptrs.resize(batch_ptr_n, nullptr);
            h_batch_v_fp4_ptrs.resize(batch_ptr_n, nullptr);
            h_batch_ks_fp4_ptrs.resize(batch_ptr_n, nullptr);
            h_batch_vs_fp4_ptrs.resize(batch_ptr_n, nullptr);
        } else {
            d_batch_k_ptrs_all = gpu_alloc<__nv_bfloat16*>(batch_ptr_n);
            d_batch_v_ptrs_all = gpu_alloc<__nv_bfloat16*>(batch_ptr_n);
            h_batch_k_ptrs.resize(batch_ptr_n, nullptr);
            h_batch_v_ptrs.resize(batch_ptr_n, nullptr);
        }
        d_batch_positions  = gpu_alloc<int>(max_batch_tokens);
        d_pos_start        = gpu_alloc<int>(1);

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
        d_tc_part_o = gpu_alloc<float>(static_cast<size_t>(512) * Qdim);
        d_tc_part_m = gpu_alloc<float>(static_cast<size_t>(512) * cfg.num_q_heads);
        d_tc_part_l = gpu_alloc<float>(static_cast<size_t>(512) * cfg.num_q_heads);
        d_logits   = gpu_alloc<float>(static_cast<size_t>(max_logit_rows) * cfg.vocab_size);

        d_x_bf16   = gpu_alloc<__nv_bfloat16>(static_cast<size_t>(chunk_cap) * I);
        d_w_bf16   = gpu_alloc<__nv_bfloat16>(static_cast<size_t>(I) * D);

        d_am_val   = gpu_alloc<float>(128);
        d_am_idx   = gpu_alloc<int32_t>(128);
        d_am_out   = gpu_alloc<int32_t>(max_logit_rows);

        h_logits.resize(static_cast<size_t>(max_logit_rows) * cfg.vocab_size);

        fp4_lt.init(chunk_cap, cfg.vocab_size, std::max(cfg.intermediate_size, 5 * cfg.hidden_size));
        if (fp4_lt.ready) {
            size_t free_vram = 0, total_vram = 0;
            bool enable_fuse = (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess &&
                                free_vram > (14ULL << 30) &&
                                BlackwellFp4Lt::can_swizzle_inplace(2 * Qdim + 2 * KVdim, D) &&
                                BlackwellFp4Lt::can_swizzle_inplace(2 * I, D));
            if (const char* ef = std::getenv("ZAKO_GLIMMER_FUSE_PROJ"); ef && ef[0] == '0') {
                enable_fuse = false;
            }
            if (enable_fuse) {
                d_qkvg   = gpu_alloc<float>(static_cast<size_t>(chunk_cap) * (2 * Qdim + 2 * KVdim));
                d_mlp_gu = gpu_alloc<float>(static_cast<size_t>(chunk_cap) * (2 * I));
                auto concat_nvfp4 = [&](const std::vector<const Nvfp4Linear*>& parts) -> Nvfp4Linear {
                    Nvfp4Linear out{};
                    out.K = parts[0]->K;
                    out.scale2 = 1.0f;
                    for (const auto* p : parts) out.N += p->N;
                    size_t w_bytes = static_cast<size_t>(out.N) * (out.K >> 1);
                    size_t s_bytes = static_cast<size_t>(out.N) * (out.K >> 4);
                    out.w_packed = gpu_alloc<uint8_t>(w_bytes);
                    out.w_scale  = gpu_alloc<uint8_t>(s_bytes);
                    size_t w_off = 0, s_off = 0;
                    for (const auto* p : parts) {
                        size_t pw = static_cast<size_t>(p->N) * (p->K >> 1);
                        size_t ps = static_cast<size_t>(p->N) * (p->K >> 4);
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(out.w_packed + w_off, p->w_packed, pw, cudaMemcpyDeviceToDevice, stream));
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(out.w_scale  + s_off, p->w_scale,  ps, cudaMemcpyDeviceToDevice, stream));
                        w_off += pw;
                        s_off += ps;
                    }
                    return out;
                };
                for (int l = 0; l < cfg.num_layers; ++l) {
                    auto& lw = layers[l];
                    lw.qkvg_fused   = concat_nvfp4({&lw.q_proj, &lw.k_proj, &lw.v_proj, &lw.gate_proj});
                    lw.mlp_gu_fused = concat_nvfp4({&lw.mlp_gate, &lw.mlp_up});
                }
            }

            auto swiz = [&](Nvfp4Linear& w) {
                if (w.w_packed && BlackwellFp4Lt::can_swizzle_inplace(w.N, w.K)) {
                    fp4_lt.swizzle_inplace(w.w_scale, w.N, w.K, stream);
                    w.swizzled = true;
                }
            };
            for (int l = 0; l < cfg.num_layers; ++l) {
                swiz(layers[l].q_proj); swiz(layers[l].k_proj); swiz(layers[l].v_proj);
                swiz(layers[l].gate_proj); swiz(layers[l].o_proj);
                swiz(layers[l].mlp_gate); swiz(layers[l].mlp_up); swiz(layers[l].mlp_down);
                swiz(layers[l].qkvg_fused); swiz(layers[l].mlp_gu_fused);
            }
            if (((lm_head.K >> 4) & 3) == 0) {
                size_t n_pad = static_cast<size_t>((lm_head.N + 127) & ~127);
                size_t k_blk = static_cast<size_t>(lm_head.K >> 4);
                lm_head.w_scale_swiz = gpu_alloc<uint8_t>(n_pad * k_blk);
                gemma4::launch_swizzle_nvfp4_scales(lm_head.w_scale, lm_head.w_scale_swiz, lm_head.N, lm_head.K >> 4, stream);
            }
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        if (!assistant_path.empty()) {
            assistant.load(assistant_path, chunk_cap, &fp4_lt, stream);
            if (assistant.loaded) assistant.init_slots(max_slots);
        }
        if (!vision_path.empty()) {
            vision.load(vision_path);
        }

        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[zako-glimmer] Loaded in %.2fs | max_seq=%d | KV=%.2f GiB (%s) | dflash2=%s | vision=%s\n",
                     dt, max_seq, static_cast<double>(total_kv_bytes) / (1024.0 * 1024.0 * 1024.0),
                     kv_mode == KvMode::NVFP4_MIXED ? "nvfp4-global/bf16-swa" : (kv_mode == KvMode::FP8 ? "fp8" : "bf16"),
                     assistant.loaded ? "ON" : "OFF",
                     vision.loaded ? "ON" : "OFF");
    }

    // Y[M, N] = X[M, K] @ W[N, K]^T
    void linear_nvfp4(const float* X, const Nvfp4Linear& W, float* Y, int M, bool reuse_x = false) {
        if (M == 1) {
            gemma4::launch_gemm_nvfp4(
                X, W.w_packed, W.w_scale, Y, 1, W.N, W.K,
                W.scale2, 1.0f, false, stream, W.swizzled);
            return;
        }
        int m_pad = (M + 15) & ~15;
        if (M >= 2 && m_pad <= chunk_cap && fp4_lt.ready) {
            const uint8_t* w_sc = W.w_scale_swiz ? W.w_scale_swiz : W.w_scale;
            bool w_swiz = (W.w_scale_swiz != nullptr) || W.swizzled;
            if (fp4_lt.gemm(X, W.w_packed, w_sc, w_swiz, Y, M, m_pad, W.N, W.K, W.scale2, stream, reuse_x)) {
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
        forward_batch_slot(0, h_tokens, B, pos_start, compute_logits_count, capture_dflash);
    }

    void forward_batch_slot(int slot, const int32_t* h_tokens, int B, int pos_start, int compute_logits_count = 1, bool capture_dflash = false, const float* d_vis_all = nullptr, int total_vis = 0, int* vis_cursor = nullptr) {
        auto& sk = slot_k_caches[slot];
        auto& sv = slot_v_caches[slot];
        auto& sk8 = slot_k_caches_fp8[slot];
        auto& sv8 = slot_v_caches_fp8[slot];
        auto& sks = slot_k_scales_fp8[slot];
        auto& svs = slot_v_scales_fp8[slot];
        auto& sk4 = slot_k_caches_fp4[slot];
        auto& sv4 = slot_v_caches_fp4[slot];
        auto& sks4 = slot_k_scales_fp4[slot];
        auto& svs4 = slot_v_scales_fp4[slot];
        const int D = cfg.hidden_size;
        const int I = cfg.intermediate_size;
        const float attn_scale = cfg.attn_scale();

        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            d_tok_ids, h_tokens, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        bool graph_eligible = (d_vis_all == nullptr) &&
            ((B == 1 && compute_logits_count == 1) || (B == 16 && compute_logits_count == 16));
        const int* dev_pos_ptr = nullptr;
        uint64_t gkey = 0;
        if (graph_eligible) {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                d_pos_start, &pos_start, sizeof(int), cudaMemcpyHostToDevice, stream));
            dev_pos_ptr = d_pos_start;
            gkey = (static_cast<uint64_t>(slot) << 16) | (static_cast<uint64_t>(B) << 2) | (capture_dflash ? 1u : 0u);
            auto git = decode_graphs.find(gkey);
            if (git != decode_graphs.end()) {
                GLIMMER_CUDA_CHECK(cudaGraphLaunch(git->second, stream));
                return;
            }
        }

        auto run_body = [&]() {
        launch_glimmer_embed_nvfp4(
            d_tok_ids, embed_tokens.w_packed, embed_tokens.w_scale,
            d_hidden, B, D, cfg.vocab_size, embed_tokens.scale2, stream);
        launch_glimmer_centered_rmsnorm(d_hidden, nullptr, d_hidden, B, D, cfg.rms_norm_eps, stream, 0.0f);

        if (d_vis_all && vis_cursor && total_vis > 0) {
            constexpr int32_t kImagePatchTokenId = 200092;
            int i = 0;
            while (i < B) {
                if (h_tokens[i] == kImagePatchTokenId && *vis_cursor < total_vis) {
                    int run = 0;
                    while (i + run < B && h_tokens[i + run] == kImagePatchTokenId && (*vis_cursor + run) < total_vis) {
                        ++run;
                    }
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                        d_hidden + static_cast<size_t>(i) * D,
                        d_vis_all + static_cast<size_t>(*vis_cursor) * D,
                        static_cast<size_t>(run) * D * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream));
                    *vis_cursor += run;
                    i += run;
                } else {
                    ++i;
                }
            }
        }

        for (int l = 0; l < cfg.num_layers; ++l) {
            const auto& lw = layers[l];
            bool sliding = cfg.is_sliding_layer(l);
            int kv_cap = sliding ? cfg.sliding_window : slot_global_cap[slot];

            launch_glimmer_centered_rmsnorm(d_hidden, lw.input_ln, d_normed, B, D, cfg.rms_norm_eps, stream);

            if (B >= 2 && lw.qkvg_fused.w_packed != nullptr) {
                linear_nvfp4(d_normed, lw.qkvg_fused, d_qkvg, B, false);
                launch_glimmer_split_qkvg(
                    d_qkvg, d_q, d_k, d_v, d_agate, B,
                    cfg.num_q_heads * cfg.head_dim, cfg.num_kv_heads * cfg.head_dim,
                    lw.q_proj.scale2, lw.k_proj.scale2, lw.v_proj.scale2, lw.gate_proj.scale2, stream);
            } else {
                linear_nvfp4(d_normed, lw.q_proj,    d_q,     B, false);
                linear_nvfp4(d_normed, lw.k_proj,    d_k,     B, true);
                linear_nvfp4(d_normed, lw.v_proj,    d_v,     B, true);
                linear_nvfp4(d_normed, lw.gate_proj, d_agate, B, true);
            }

            if (kv_mode == KvMode::FP8) {
                launch_glimmer_qk_norm_rope_kv_write_fp8(
                    d_q, d_k, d_v, sk8[l], sv8[l], sks[l], svs[l],
                    B, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim,
                    pos_start, kv_cap, sliding, cfg.rope_theta, cfg.rms_norm_eps, stream, dev_pos_ptr);

                launch_glimmer_attention_gated_fp8(
                    d_q, d_agate, sk8[l], sv8[l], sks[l], svs[l], d_attn_out,
                    B, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim,
                    pos_start, kv_cap, sliding, cfg.sliding_window, attn_scale, stream, dev_pos_ptr);
            } else if (kv_mode == KvMode::NVFP4_MIXED && !sliding) {
                launch_glimmer_qk_norm_kv_write_nvfp4(
                    d_q, d_k, d_v, sk4[l], sv4[l], sks4[l], svs4[l],
                    B, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim,
                    pos_start, cfg.rms_norm_eps, stream, dev_pos_ptr);

                if (cfg.head_dim == 128 && cfg.num_q_heads == cfg.num_kv_heads * 16) {
                    launch_glimmer_tc_attention_nvfp4(
                        d_q, d_agate, sk4[l], sv4[l], sks4[l], svs4[l],
                        d_attn_out, d_tc_part_o, d_tc_part_m, d_tc_part_l,
                        B, cfg.num_q_heads, cfg.num_kv_heads,
                        pos_start, attn_scale, stream, dev_pos_ptr);
                } else {
                    launch_glimmer_attention_gated_nvfp4(
                        d_q, d_agate, sk4[l], sv4[l], sks4[l], svs4[l], d_attn_out,
                        B, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim,
                        pos_start, attn_scale, stream, dev_pos_ptr);
                }
            } else {
                launch_glimmer_qk_norm_rope_kv_write(
                    d_q, d_k, d_v, sk[l], sv[l],
                    B, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim,
                    pos_start, kv_cap, sliding, cfg.rope_theta, cfg.rms_norm_eps, stream, dev_pos_ptr);

                if (cfg.head_dim == 128 && cfg.num_q_heads == cfg.num_kv_heads * 16) {
                    launch_glimmer_tc_attention_bf16(
                        d_q, d_agate, sk[l], sv[l],
                        d_attn_out, d_tc_part_o, d_tc_part_m, d_tc_part_l,
                        B, cfg.num_q_heads, cfg.num_kv_heads, kv_cap,
                        pos_start, sliding, cfg.sliding_window, attn_scale, stream, dev_pos_ptr);
                } else {
                    launch_glimmer_attention_gated(
                        d_q, d_agate, sk[l], sv[l], d_attn_out,
                        B, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim,
                        pos_start, kv_cap, sliding, cfg.sliding_window, attn_scale, stream, dev_pos_ptr);
                }
            }

            linear_nvfp4(d_attn_out, lw.o_proj, d_proj_out, B);
            launch_glimmer_centered_rmsnorm_residual_add(
                d_proj_out, lw.post_attn_ln, d_hidden, B, D, cfg.post_norm_eps, stream);

            launch_glimmer_centered_rmsnorm(d_hidden, lw.pre_ff_ln, d_normed, B, D, cfg.rms_norm_eps, stream);
            if (B >= 2 && lw.mlp_gu_fused.w_packed != nullptr) {
                linear_nvfp4(d_normed, lw.mlp_gu_fused, d_mlp_gu, B, false);
                launch_glimmer_swiglu_fused(d_mlp_gu, d_mlp_gate, B, I, lw.mlp_gate.scale2, lw.mlp_up.scale2, stream);
            } else {
                linear_nvfp4(d_normed, lw.mlp_gate, d_mlp_gate, B, false);
                linear_nvfp4(d_normed, lw.mlp_up,   d_mlp_up,   B, true);
                launch_glimmer_swiglu(d_mlp_gate, d_mlp_up, d_mlp_gate, static_cast<int64_t>(B) * I, stream);
            }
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
        };

        if (graph_eligible) {
            int& st = decode_graph_state[gkey];
            if (st == 0) {
                // First call: warm up cuBLASLt algo_cache eagerly before capturing.
                run_body();
                st = 1;
                return;
            }
            if (st == 1) {
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(stream));
                if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
                    run_body();
                    cudaGraph_t graph = nullptr;
                    cudaError_t ce = cudaStreamEndCapture(stream, &graph);
                    if (ce == cudaSuccess && graph != nullptr) {
                        cudaGraphExec_t exec = nullptr;
                        if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess) {
                            decode_graphs.emplace(gkey, exec);
                            st = 2;
                            cudaGraphDestroy(graph);
                            GLIMMER_CUDA_CHECK(cudaGraphLaunch(exec, stream));
                            return;
                        }
                        cudaGraphDestroy(graph);
                    }
                }
                // Fallback safely if capture is unsupported
                st = -1;
                cudaGetLastError();
            }
        }
        run_body();
    }

    // Batched decode (AR or Batched DFlash-2 verify) across B tokens in ONE FP4 Tensor Core pass!
    void forward_batched_decode(const int* slots, const int32_t* h_tokens, const int* h_positions, int B, bool capture_dflash = false) {
        const int D = cfg.hidden_size;
        const int I = cfg.intermediate_size;
        const float attn_scale = cfg.attn_scale();
        const size_t stride = static_cast<size_t>(max_batch_tokens);
        const size_t n_ptrs = static_cast<size_t>(cfg.num_layers) * stride;

        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            d_tok_ids, h_tokens, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            d_batch_positions, h_positions, B * sizeof(int), cudaMemcpyHostToDevice, stream));
        if (kv_mode == KvMode::FP8) {
            for (int l = 0; l < cfg.num_layers; ++l) {
                size_t base = static_cast<size_t>(l) * stride;
                for (int b = 0; b < B; ++b) {
                    h_batch_k_fp8_ptrs[base + b]  = slot_k_caches_fp8[slots[b]][l];
                    h_batch_v_fp8_ptrs[base + b]  = slot_v_caches_fp8[slots[b]][l];
                    h_batch_ks_fp8_ptrs[base + b] = slot_k_scales_fp8[slots[b]][l];
                    h_batch_vs_fp8_ptrs[base + b] = slot_v_scales_fp8[slots[b]][l];
                }
            }
            const size_t pitch_p = stride * sizeof(void*);
            const size_t width_p = static_cast<size_t>(B) * sizeof(void*);
            GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                d_batch_k_fp8_ptrs_all, pitch_p, h_batch_k_fp8_ptrs.data(), pitch_p,
                width_p, cfg.num_layers, cudaMemcpyHostToDevice, stream));
            GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                d_batch_v_fp8_ptrs_all, pitch_p, h_batch_v_fp8_ptrs.data(), pitch_p,
                width_p, cfg.num_layers, cudaMemcpyHostToDevice, stream));
            GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                d_batch_ks_fp8_ptrs_all, pitch_p, h_batch_ks_fp8_ptrs.data(), pitch_p,
                width_p, cfg.num_layers, cudaMemcpyHostToDevice, stream));
            GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                d_batch_vs_fp8_ptrs_all, pitch_p, h_batch_vs_fp8_ptrs.data(), pitch_p,
                width_p, cfg.num_layers, cudaMemcpyHostToDevice, stream));
        } else if (kv_mode == KvMode::NVFP4_MIXED) {
            for (int l = 0; l < cfg.num_layers; ++l) {
                size_t base = static_cast<size_t>(l) * stride;
                if (cfg.is_sliding_layer(l)) {
                    for (int b = 0; b < B; ++b) {
                        h_batch_k_ptrs[base + b] = slot_k_caches[slots[b]][l];
                        h_batch_v_ptrs[base + b] = slot_v_caches[slots[b]][l];
                    }
                } else {
                    for (int b = 0; b < B; ++b) {
                        h_batch_k_fp4_ptrs[base + b]  = slot_k_caches_fp4[slots[b]][l];
                        h_batch_v_fp4_ptrs[base + b]  = slot_v_caches_fp4[slots[b]][l];
                        h_batch_ks_fp4_ptrs[base + b] = slot_k_scales_fp4[slots[b]][l];
                        h_batch_vs_fp4_ptrs[base + b] = slot_v_scales_fp4[slots[b]][l];
                    }
                }
            }
            const size_t pitch_p = stride * sizeof(void*);
            const size_t width_p = static_cast<size_t>(B) * sizeof(void*);
            GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                d_batch_k_ptrs_all, pitch_p, h_batch_k_ptrs.data(), pitch_p,
                width_p, cfg.num_layers, cudaMemcpyHostToDevice, stream));
            GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                d_batch_v_ptrs_all, pitch_p, h_batch_v_ptrs.data(), pitch_p,
                width_p, cfg.num_layers, cudaMemcpyHostToDevice, stream));
            GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                d_batch_k_fp4_ptrs_all, pitch_p, h_batch_k_fp4_ptrs.data(), pitch_p,
                width_p, cfg.num_layers, cudaMemcpyHostToDevice, stream));
            GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                d_batch_v_fp4_ptrs_all, pitch_p, h_batch_v_fp4_ptrs.data(), pitch_p,
                width_p, cfg.num_layers, cudaMemcpyHostToDevice, stream));
            GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                d_batch_ks_fp4_ptrs_all, pitch_p, h_batch_ks_fp4_ptrs.data(), pitch_p,
                width_p, cfg.num_layers, cudaMemcpyHostToDevice, stream));
            GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                d_batch_vs_fp4_ptrs_all, pitch_p, h_batch_vs_fp4_ptrs.data(), pitch_p,
                width_p, cfg.num_layers, cudaMemcpyHostToDevice, stream));
        } else {
            for (int l = 0; l < cfg.num_layers; ++l) {
                size_t base = static_cast<size_t>(l) * stride;
                for (int b = 0; b < B; ++b) {
                    h_batch_k_ptrs[base + b] = slot_k_caches[slots[b]][l];
                    h_batch_v_ptrs[base + b] = slot_v_caches[slots[b]][l];
                }
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                d_batch_k_ptrs_all, h_batch_k_ptrs.data(),
                n_ptrs * sizeof(__nv_bfloat16*),
                cudaMemcpyHostToDevice, stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                d_batch_v_ptrs_all, h_batch_v_ptrs.data(),
                n_ptrs * sizeof(__nv_bfloat16*),
                cudaMemcpyHostToDevice, stream));
        }

        const int gkey = (B << 1) | (capture_dflash ? 1 : 0);
        auto bgit = batched_graphs.find(gkey);
        if (bgit != batched_graphs.end()) {
            GLIMMER_CUDA_CHECK(cudaGraphLaunch(bgit->second, stream));
            return;
        }

        auto run_batched_body = [&]() {
        launch_glimmer_embed_nvfp4(
            d_tok_ids, embed_tokens.w_packed, embed_tokens.w_scale,
            d_hidden, B, D, cfg.vocab_size, embed_tokens.scale2, stream);
        launch_glimmer_centered_rmsnorm(d_hidden, nullptr, d_hidden, B, D, cfg.rms_norm_eps, stream, 0.0f);

        for (int l = 0; l < cfg.num_layers; ++l) {
            const auto& lw = layers[l];
            bool sliding = cfg.is_sliding_layer(l);
            int kv_cap = sliding ? cfg.sliding_window : max_seq;
            launch_glimmer_centered_rmsnorm(d_hidden, lw.input_ln, d_normed, B, D, cfg.rms_norm_eps, stream);

            if (B >= 2 && lw.qkvg_fused.w_packed != nullptr) {
                linear_nvfp4(d_normed, lw.qkvg_fused, d_qkvg, B, false);
                launch_glimmer_split_qkvg(
                    d_qkvg, d_q, d_k, d_v, d_agate, B,
                    cfg.num_q_heads * cfg.head_dim, cfg.num_kv_heads * cfg.head_dim,
                    lw.q_proj.scale2, lw.k_proj.scale2, lw.v_proj.scale2, lw.gate_proj.scale2, stream);
            } else {
                linear_nvfp4(d_normed, lw.q_proj,    d_q,     B, false);
                linear_nvfp4(d_normed, lw.k_proj,    d_k,     B, true);
                linear_nvfp4(d_normed, lw.v_proj,    d_v,     B, true);
                linear_nvfp4(d_normed, lw.gate_proj, d_agate, B, true);
            }

            if (kv_mode == KvMode::FP8) {
                size_t loff = static_cast<size_t>(l) * stride;
                uint8_t* const* k_ptrs  = d_batch_k_fp8_ptrs_all  + loff;
                uint8_t* const* v_ptrs  = d_batch_v_fp8_ptrs_all  + loff;
                float* const*   ks_ptrs = d_batch_ks_fp8_ptrs_all + loff;
                float* const*   vs_ptrs = d_batch_vs_fp8_ptrs_all + loff;
                launch_glimmer_batched_qk_norm_rope_kv_write_fp8(
                    d_q, d_k, d_v, k_ptrs, v_ptrs, ks_ptrs, vs_ptrs, d_batch_positions,
                    B, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim,
                    kv_cap, sliding, cfg.rope_theta, cfg.rms_norm_eps, stream);

                launch_glimmer_batched_attention_gated_fp8(
                    d_q, d_agate, k_ptrs, v_ptrs, ks_ptrs, vs_ptrs, d_batch_positions, d_attn_out,
                    B, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim,
                    kv_cap, sliding, cfg.sliding_window, attn_scale, stream);
            } else if (kv_mode == KvMode::NVFP4_MIXED && !sliding) {
                size_t loff = static_cast<size_t>(l) * stride;
                uint8_t* const* k_ptrs  = d_batch_k_fp4_ptrs_all  + loff;
                uint8_t* const* v_ptrs  = d_batch_v_fp4_ptrs_all  + loff;
                uint8_t* const* ks_ptrs = d_batch_ks_fp4_ptrs_all + loff;
                uint8_t* const* vs_ptrs = d_batch_vs_fp4_ptrs_all + loff;
                launch_glimmer_batched_qk_norm_kv_write_nvfp4(
                    d_q, d_k, d_v, k_ptrs, v_ptrs, ks_ptrs, vs_ptrs, d_batch_positions,
                    B, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim, cfg.rms_norm_eps, stream);

                if (cfg.head_dim == 128 && cfg.num_q_heads == cfg.num_kv_heads * 16) {
                    launch_glimmer_tc_batched_attention_nvfp4(
                        d_q, d_agate, k_ptrs, v_ptrs, ks_ptrs, vs_ptrs, d_batch_positions,
                        d_attn_out, d_tc_part_o, d_tc_part_m, d_tc_part_l,
                        B, cfg.num_q_heads, cfg.num_kv_heads, attn_scale, stream);
                } else {
                    launch_glimmer_batched_attention_gated_nvfp4(
                        d_q, d_agate, k_ptrs, v_ptrs, ks_ptrs, vs_ptrs, d_batch_positions, d_attn_out,
                        B, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim, attn_scale, stream);
                }
            } else {
                __nv_bfloat16* const* k_ptrs = d_batch_k_ptrs_all + static_cast<size_t>(l) * stride;
                __nv_bfloat16* const* v_ptrs = d_batch_v_ptrs_all + static_cast<size_t>(l) * stride;
                launch_glimmer_batched_qk_norm_rope_kv_write(
                    d_q, d_k, d_v, k_ptrs, v_ptrs, d_batch_positions,
                    B, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim,
                    kv_cap, sliding, cfg.rope_theta, cfg.rms_norm_eps, stream);

                if (cfg.head_dim == 128 && cfg.num_q_heads == cfg.num_kv_heads * 16) {
                    launch_glimmer_tc_batched_attention_bf16(
                        d_q, d_agate, k_ptrs, v_ptrs, d_batch_positions,
                        d_attn_out, d_tc_part_o, d_tc_part_m, d_tc_part_l,
                        B, cfg.num_q_heads, cfg.num_kv_heads, kv_cap,
                        sliding, cfg.sliding_window, attn_scale, stream);
                } else {
                    launch_glimmer_batched_attention_gated(
                        d_q, d_agate, k_ptrs, v_ptrs, d_batch_positions, d_attn_out,
                        B, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim,
                        kv_cap, sliding, cfg.sliding_window, attn_scale, stream);
                }
            }

            linear_nvfp4(d_attn_out, lw.o_proj, d_proj_out, B);
            launch_glimmer_centered_rmsnorm_residual_add(
                d_proj_out, lw.post_attn_ln, d_hidden, B, D, cfg.post_norm_eps, stream);

            launch_glimmer_centered_rmsnorm(d_hidden, lw.pre_ff_ln, d_normed, B, D, cfg.rms_norm_eps, stream);
            if (B >= 2 && lw.mlp_gu_fused.w_packed != nullptr) {
                linear_nvfp4(d_normed, lw.mlp_gu_fused, d_mlp_gu, B, false);
                launch_glimmer_swiglu_fused(d_mlp_gu, d_mlp_gate, B, I, lw.mlp_gate.scale2, lw.mlp_up.scale2, stream);
            } else {
                linear_nvfp4(d_normed, lw.mlp_gate, d_mlp_gate, B, false);
                linear_nvfp4(d_normed, lw.mlp_up,   d_mlp_up,   B, true);
                launch_glimmer_swiglu(d_mlp_gate, d_mlp_up, d_mlp_gate, static_cast<int64_t>(B) * I, stream);
            }
            linear_nvfp4(d_mlp_gate, lw.mlp_down, d_proj_out, B);

            launch_glimmer_centered_rmsnorm_residual_add(
                d_proj_out, lw.post_ff_ln, d_hidden, B, D, cfg.post_norm_eps, stream);

            if (capture_dflash && assistant.loaded) {
                int fslot = DFlash2Assistant::target_layer_slot(l);
                if (fslot >= 0) {
                    launch_dflash2_capture_feat(d_hidden, assistant.d_target_feats, B, D, fslot, stream);
                }
            }
        }

        launch_glimmer_centered_rmsnorm(d_hidden, final_norm, d_normed, B, D, cfg.rms_norm_eps, stream, 0.0f);
        linear_nvfp4(d_normed, lm_head, d_logits, B);
        launch_glimmer_logit_softcap(
            d_logits, static_cast<int64_t>(B) * cfg.vocab_size,
            cfg.output_mult, cfg.logit_softcap, stream);
        };

        int& bst = batched_graph_state[gkey];
        if (bst == 0) {
            run_batched_body();
            bst = 1;
            return;
        }
        if (bst == 1) {
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(stream));
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
                run_batched_body();
                cudaGraph_t graph = nullptr;
                cudaError_t ce = cudaStreamEndCapture(stream, &graph);
                if (ce == cudaSuccess && graph != nullptr) {
                    cudaGraphExec_t exec = nullptr;
                    if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess) {
                        batched_graphs.emplace(gkey, exec);
                        bst = 2;
                        cudaGraphDestroy(graph);
                        GLIMMER_CUDA_CHECK(cudaGraphLaunch(exec, stream));
                        return;
                    }
                    cudaGraphDestroy(graph);
                }
            }
            bst = -1;
            cudaGetLastError();
        }
        run_batched_body();
    }

    // Multi-slot batched prefill: packs up to chunk_cap tokens across multiple prefilling slots in ONE weight read,
    // computing lm_head ONLY on the n_logits last-token rows (h_logit_rows[0..n_logits-1]). 100% lossless.
    void forward_batched_prefill(
        const int* slots, const int32_t* h_tokens, const int* h_positions, int B,
        const int* h_logit_rows, int n_logits, bool capture_dflash = false)
    {
        const int D = cfg.hidden_size;
        const int I = cfg.intermediate_size;
        const float attn_scale = cfg.attn_scale();
        const size_t stride = static_cast<size_t>(max_batch_tokens);
        const size_t n_ptrs = static_cast<size_t>(cfg.num_layers) * stride;

        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            d_tok_ids, h_tokens, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            d_batch_positions, h_positions, B * sizeof(int), cudaMemcpyHostToDevice, stream));
        if (kv_mode == KvMode::FP8) {
            for (int l = 0; l < cfg.num_layers; ++l) {
                size_t base = static_cast<size_t>(l) * stride;
                for (int b = 0; b < B; ++b) {
                    h_batch_k_fp8_ptrs[base + b]  = slot_k_caches_fp8[slots[b]][l];
                    h_batch_v_fp8_ptrs[base + b]  = slot_v_caches_fp8[slots[b]][l];
                    h_batch_ks_fp8_ptrs[base + b] = slot_k_scales_fp8[slots[b]][l];
                    h_batch_vs_fp8_ptrs[base + b] = slot_v_scales_fp8[slots[b]][l];
                }
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_batch_k_fp8_ptrs_all, h_batch_k_fp8_ptrs.data(), n_ptrs * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_batch_v_fp8_ptrs_all, h_batch_v_fp8_ptrs.data(), n_ptrs * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_batch_ks_fp8_ptrs_all, h_batch_ks_fp8_ptrs.data(), n_ptrs * sizeof(float*), cudaMemcpyHostToDevice, stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_batch_vs_fp8_ptrs_all, h_batch_vs_fp8_ptrs.data(), n_ptrs * sizeof(float*), cudaMemcpyHostToDevice, stream));
        } else if (kv_mode == KvMode::NVFP4_MIXED) {
            for (int l = 0; l < cfg.num_layers; ++l) {
                size_t base = static_cast<size_t>(l) * stride;
                if (cfg.is_sliding_layer(l)) {
                    for (int b = 0; b < B; ++b) {
                        h_batch_k_ptrs[base + b] = slot_k_caches[slots[b]][l];
                        h_batch_v_ptrs[base + b] = slot_v_caches[slots[b]][l];
                    }
                } else {
                    for (int b = 0; b < B; ++b) {
                        h_batch_k_fp4_ptrs[base + b]  = slot_k_caches_fp4[slots[b]][l];
                        h_batch_v_fp4_ptrs[base + b]  = slot_v_caches_fp4[slots[b]][l];
                        h_batch_ks_fp4_ptrs[base + b] = slot_k_scales_fp4[slots[b]][l];
                        h_batch_vs_fp4_ptrs[base + b] = slot_v_scales_fp4[slots[b]][l];
                    }
                }
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_batch_k_ptrs_all, h_batch_k_ptrs.data(), n_ptrs * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_batch_v_ptrs_all, h_batch_v_ptrs.data(), n_ptrs * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_batch_k_fp4_ptrs_all, h_batch_k_fp4_ptrs.data(), n_ptrs * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_batch_v_fp4_ptrs_all, h_batch_v_fp4_ptrs.data(), n_ptrs * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_batch_ks_fp4_ptrs_all, h_batch_ks_fp4_ptrs.data(), n_ptrs * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_batch_vs_fp4_ptrs_all, h_batch_vs_fp4_ptrs.data(), n_ptrs * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream));
        } else {
            for (int l = 0; l < cfg.num_layers; ++l) {
                size_t base = static_cast<size_t>(l) * stride;
                for (int b = 0; b < B; ++b) {
                    h_batch_k_ptrs[base + b] = slot_k_caches[slots[b]][l];
                    h_batch_v_ptrs[base + b] = slot_v_caches[slots[b]][l];
                }
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_batch_k_ptrs_all, h_batch_k_ptrs.data(), n_ptrs * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_batch_v_ptrs_all, h_batch_v_ptrs.data(), n_ptrs * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, stream));
        }

        launch_glimmer_embed_nvfp4(
            d_tok_ids, embed_tokens.w_packed, embed_tokens.w_scale,
            d_hidden, B, D, cfg.vocab_size, embed_tokens.scale2, stream);
        launch_glimmer_centered_rmsnorm(d_hidden, nullptr, d_hidden, B, D, cfg.rms_norm_eps, stream, 0.0f);

        for (int l = 0; l < cfg.num_layers; ++l) {
            const auto& lw = layers[l];
            bool sliding = cfg.is_sliding_layer(l);
            int kv_cap = sliding ? cfg.sliding_window : max_seq;
            launch_glimmer_centered_rmsnorm(d_hidden, lw.input_ln, d_normed, B, D, cfg.rms_norm_eps, stream);

            if (B >= 2 && lw.qkvg_fused.w_packed != nullptr) {
                linear_nvfp4(d_normed, lw.qkvg_fused, d_qkvg, B, false);
                launch_glimmer_split_qkvg(
                    d_qkvg, d_q, d_k, d_v, d_agate, B,
                    cfg.num_q_heads * cfg.head_dim, cfg.num_kv_heads * cfg.head_dim,
                    lw.q_proj.scale2, lw.k_proj.scale2, lw.v_proj.scale2, lw.gate_proj.scale2, stream);
            } else {
                linear_nvfp4(d_normed, lw.q_proj,    d_q,     B, false);
                linear_nvfp4(d_normed, lw.k_proj,    d_k,     B, true);
                linear_nvfp4(d_normed, lw.v_proj,    d_v,     B, true);
                linear_nvfp4(d_normed, lw.gate_proj, d_agate, B, true);
            }

            if (kv_mode == KvMode::FP8) {
                size_t loff = static_cast<size_t>(l) * stride;
                launch_glimmer_batched_qk_norm_rope_kv_write_fp8(
                    d_q, d_k, d_v, d_batch_k_fp8_ptrs_all + loff, d_batch_v_fp8_ptrs_all + loff,
                    d_batch_ks_fp8_ptrs_all + loff, d_batch_vs_fp8_ptrs_all + loff, d_batch_positions,
                    B, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim,
                    kv_cap, sliding, cfg.rope_theta, cfg.rms_norm_eps, stream);
                launch_glimmer_batched_attention_gated_fp8(
                    d_q, d_agate, d_batch_k_fp8_ptrs_all + loff, d_batch_v_fp8_ptrs_all + loff,
                    d_batch_ks_fp8_ptrs_all + loff, d_batch_vs_fp8_ptrs_all + loff, d_batch_positions, d_attn_out,
                    B, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim,
                    kv_cap, sliding, cfg.sliding_window, attn_scale, stream);
            } else if (kv_mode == KvMode::NVFP4_MIXED && !sliding) {
                size_t loff = static_cast<size_t>(l) * stride;
                launch_glimmer_batched_qk_norm_kv_write_nvfp4(
                    d_q, d_k, d_v, d_batch_k_fp4_ptrs_all + loff, d_batch_v_fp4_ptrs_all + loff,
                    d_batch_ks_fp4_ptrs_all + loff, d_batch_vs_fp4_ptrs_all + loff, d_batch_positions,
                    B, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim, cfg.rms_norm_eps, stream);
                if (cfg.head_dim == 128 && cfg.num_q_heads == cfg.num_kv_heads * 16) {
                    launch_glimmer_tc_batched_attention_nvfp4(
                        d_q, d_agate, d_batch_k_fp4_ptrs_all + loff, d_batch_v_fp4_ptrs_all + loff,
                        d_batch_ks_fp4_ptrs_all + loff, d_batch_vs_fp4_ptrs_all + loff, d_batch_positions,
                        d_attn_out, d_tc_part_o, d_tc_part_m, d_tc_part_l,
                        B, cfg.num_q_heads, cfg.num_kv_heads, attn_scale, stream);
                } else {
                    launch_glimmer_batched_attention_gated_nvfp4(
                        d_q, d_agate, d_batch_k_fp4_ptrs_all + loff, d_batch_v_fp4_ptrs_all + loff,
                        d_batch_ks_fp4_ptrs_all + loff, d_batch_vs_fp4_ptrs_all + loff, d_batch_positions, d_attn_out,
                        B, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim, attn_scale, stream);
                }
            } else {
                size_t loff = static_cast<size_t>(l) * stride;
                launch_glimmer_batched_qk_norm_rope_kv_write(
                    d_q, d_k, d_v, d_batch_k_ptrs_all + loff, d_batch_v_ptrs_all + loff, d_batch_positions,
                    B, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim,
                    kv_cap, sliding, cfg.rope_theta, cfg.rms_norm_eps, stream);
                if (cfg.head_dim == 128 && cfg.num_q_heads == cfg.num_kv_heads * 16) {
                    launch_glimmer_tc_batched_attention_bf16(
                        d_q, d_agate, d_batch_k_ptrs_all + loff, d_batch_v_ptrs_all + loff, d_batch_positions,
                        d_attn_out, d_tc_part_o, d_tc_part_m, d_tc_part_l,
                        B, cfg.num_q_heads, cfg.num_kv_heads, kv_cap,
                        sliding, cfg.sliding_window, attn_scale, stream);
                } else {
                    launch_glimmer_batched_attention_gated(
                        d_q, d_agate, d_batch_k_ptrs_all + loff, d_batch_v_ptrs_all + loff, d_batch_positions, d_attn_out,
                        B, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim,
                        kv_cap, sliding, cfg.sliding_window, attn_scale, stream);
                }
            }

            linear_nvfp4(d_attn_out, lw.o_proj, d_proj_out, B);
            launch_glimmer_centered_rmsnorm_residual_add(d_proj_out, lw.post_attn_ln, d_hidden, B, D, cfg.post_norm_eps, stream);

            launch_glimmer_centered_rmsnorm(d_hidden, lw.pre_ff_ln, d_normed, B, D, cfg.rms_norm_eps, stream);
            if (B >= 2 && lw.mlp_gu_fused.w_packed != nullptr) {
                linear_nvfp4(d_normed, lw.mlp_gu_fused, d_mlp_gu, B, false);
                launch_glimmer_swiglu_fused(d_mlp_gu, d_mlp_gate, B, I, lw.mlp_gate.scale2, lw.mlp_up.scale2, stream);
            } else {
                linear_nvfp4(d_normed, lw.mlp_gate, d_mlp_gate, B, false);
                linear_nvfp4(d_normed, lw.mlp_up,   d_mlp_up,   B, true);
                launch_glimmer_swiglu(d_mlp_gate, d_mlp_up, d_mlp_gate, static_cast<int64_t>(B) * I, stream);
            }
            linear_nvfp4(d_mlp_gate, lw.mlp_down, d_proj_out, B);

            launch_glimmer_centered_rmsnorm_residual_add(d_proj_out, lw.post_ff_ln, d_hidden, B, D, cfg.post_norm_eps, stream);

            if (capture_dflash && assistant.loaded) {
                int fslot = DFlash2Assistant::target_layer_slot(l);
                if (fslot >= 0) {
                    launch_dflash2_capture_feat(d_hidden, assistant.d_target_feats, B, D, fslot, stream);
                }
            }
        }

        if (n_logits > 0) {
            for (int i = 0; i < n_logits; ++i) {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    d_proj_out + static_cast<int64_t>(i) * D,
                    d_hidden + static_cast<int64_t>(h_logit_rows[i]) * D,
                    D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            }
            launch_glimmer_centered_rmsnorm(d_proj_out, final_norm, d_normed, n_logits, D, cfg.rms_norm_eps, stream, 0.0f);
            linear_nvfp4(d_normed, lm_head, d_logits, n_logits);
            launch_glimmer_logit_softcap(
                d_logits, static_cast<int64_t>(n_logits) * cfg.vocab_size,
                cfg.output_mult, cfg.logit_softcap, stream);
        }
    }

    struct SwaPrefixSnapshot {
        std::vector<int32_t> tokens;
        uint64_t last_used = 0;
        // Indexed by layer l (0..num_layers-1); SWA layers store swa_k/v (BF16 ring),
        // global layers store glob_k/v/ks/vs (NVFP4 [0..snap_len)).
        std::vector<std::vector<uint16_t>> swa_k;
        std::vector<std::vector<uint16_t>> swa_v;
        std::vector<std::vector<uint8_t>>  glob_k;
        std::vector<std::vector<uint8_t>>  glob_v;
        std::vector<std::vector<uint8_t>>  glob_ks;
        std::vector<std::vector<uint8_t>>  glob_vs;
    };
    static constexpr size_t kMaxSwaSnapshots = 4;
    static constexpr int    kMaxSnapTokens   = 32768;
    std::vector<SwaPrefixSnapshot> swa_snapshots;
    uint64_t swa_snap_clock = 0;

    int try_restore_swa_snapshot(int slot, const std::vector<int32_t>& prompt) {
        if (kv_mode != KvMode::NVFP4_MIXED || swa_snapshots.empty()) return 0;
        const int n = static_cast<int>(prompt.size());
        int best_idx = -1;
        int best_len = 0;
        for (int i = 0; i < static_cast<int>(swa_snapshots.size()); ++i) {
            const auto& e = swa_snapshots[i];
            const int sl = static_cast<int>(e.tokens.size());
            if (sl <= best_len || sl >= n) continue;
            if (std::equal(e.tokens.begin(), e.tokens.end(), prompt.begin())) {
                best_len = sl;
                best_idx = i;
            }
        }
        if (best_idx < 0) return 0;
        auto& snap = swa_snapshots[best_idx];
        snap.last_used = ++swa_snap_clock;
        const size_t swa_elems = static_cast<size_t>(cfg.sliding_window) * cfg.num_kv_heads * cfg.head_dim;
        const size_t glob_kv_bytes = static_cast<size_t>(best_len) * cfg.num_kv_heads * (cfg.head_dim / 2);
        const size_t glob_sc_bytes = static_cast<size_t>(best_len) * cfg.num_kv_heads * (cfg.head_dim / 16);
        for (int l = 0; l < cfg.num_layers; ++l) {
            const bool sliding = ((l % 4) != 3);
            if (sliding) {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(slot_k_caches[slot][l], snap.swa_k[l].data(),
                                                   swa_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(slot_v_caches[slot][l], snap.swa_v[l].data(),
                                                   swa_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            } else {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(slot_k_caches_fp4[slot][l], snap.glob_k[l].data(),
                                                   glob_kv_bytes, cudaMemcpyHostToDevice, stream));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(slot_v_caches_fp4[slot][l], snap.glob_v[l].data(),
                                                   glob_kv_bytes, cudaMemcpyHostToDevice, stream));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(slot_k_scales_fp4[slot][l], snap.glob_ks[l].data(),
                                                   glob_sc_bytes, cudaMemcpyHostToDevice, stream));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(slot_v_scales_fp4[slot][l], snap.glob_vs[l].data(),
                                                   glob_sc_bytes, cudaMemcpyHostToDevice, stream));
            }
        }
        slot_cached_tokens[slot] = snap.tokens;
        return best_len;
    }

    void save_swa_snapshot(int slot, const std::vector<int32_t>& prompt, int snap_len) {
        if (kv_mode != KvMode::NVFP4_MIXED) return;
        if (snap_len < cfg.sliding_window || snap_len > kMaxSnapTokens || snap_len >= static_cast<int>(prompt.size())) return;
        // Skip if an identical snapshot already exists
        for (auto& e : swa_snapshots) {
            if (static_cast<int>(e.tokens.size()) == snap_len &&
                std::equal(e.tokens.begin(), e.tokens.end(), prompt.begin())) {
                e.last_used = ++swa_snap_clock;
                return;
            }
        }
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(stream));
        SwaPrefixSnapshot* dst = nullptr;
        if (swa_snapshots.size() < kMaxSwaSnapshots) {
            swa_snapshots.emplace_back();
            dst = &swa_snapshots.back();
        } else {
            size_t lru = 0;
            for (size_t i = 1; i < swa_snapshots.size(); ++i) {
                if (swa_snapshots[i].last_used < swa_snapshots[lru].last_used) lru = i;
            }
            dst = &swa_snapshots[lru];
        }
        dst->tokens.assign(prompt.begin(), prompt.begin() + snap_len);
        dst->last_used = ++swa_snap_clock;
        dst->swa_k.resize(cfg.num_layers);
        dst->swa_v.resize(cfg.num_layers);
        dst->glob_k.resize(cfg.num_layers);
        dst->glob_v.resize(cfg.num_layers);
        dst->glob_ks.resize(cfg.num_layers);
        dst->glob_vs.resize(cfg.num_layers);
        const size_t swa_elems = static_cast<size_t>(cfg.sliding_window) * cfg.num_kv_heads * cfg.head_dim;
        const size_t glob_kv_bytes = static_cast<size_t>(snap_len) * cfg.num_kv_heads * (cfg.head_dim / 2);
        const size_t glob_sc_bytes = static_cast<size_t>(snap_len) * cfg.num_kv_heads * (cfg.head_dim / 16);
        for (int l = 0; l < cfg.num_layers; ++l) {
            const bool sliding = ((l % 4) != 3);
            if (sliding) {
                dst->swa_k[l].resize(swa_elems);
                dst->swa_v[l].resize(swa_elems);
                GLIMMER_CUDA_CHECK(cudaMemcpy(dst->swa_k[l].data(), slot_k_caches[slot][l],
                                              swa_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                GLIMMER_CUDA_CHECK(cudaMemcpy(dst->swa_v[l].data(), slot_v_caches[slot][l],
                                              swa_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            } else {
                dst->glob_k[l].resize(glob_kv_bytes);
                dst->glob_v[l].resize(glob_kv_bytes);
                dst->glob_ks[l].resize(glob_sc_bytes);
                dst->glob_vs[l].resize(glob_sc_bytes);
                GLIMMER_CUDA_CHECK(cudaMemcpy(dst->glob_k[l].data(), slot_k_caches_fp4[slot][l],
                                              glob_kv_bytes, cudaMemcpyDeviceToHost));
                GLIMMER_CUDA_CHECK(cudaMemcpy(dst->glob_v[l].data(), slot_v_caches_fp4[slot][l],
                                              glob_kv_bytes, cudaMemcpyDeviceToHost));
                GLIMMER_CUDA_CHECK(cudaMemcpy(dst->glob_ks[l].data(), slot_k_scales_fp4[slot][l],
                                              glob_sc_bytes, cudaMemcpyDeviceToHost));
                GLIMMER_CUDA_CHECK(cudaMemcpy(dst->glob_vs[l].data(), slot_v_scales_fp4[slot][l],
                                              glob_sc_bytes, cudaMemcpyDeviceToHost));
            }
        }
    }

    int prepare_slot_prefix(int slot, const std::vector<int32_t>& prompt, uint64_t& prefix_hit_ns,
                            bool capture_dflash, const float* d_vis_all = nullptr, int total_vis = 0) {
        auto t0 = std::chrono::steady_clock::now();
        auto& hist = slot_cached_tokens[slot];
        int n = static_cast<int>(prompt.size());
        int match = 0;
        if (!d_vis_all || total_vis == 0) {
            int lim = std::min(n - 1, static_cast<int>(hist.size()));
            while (match < lim && hist[match] == prompt[match]) ++match;
            if (static_cast<int>(hist.size()) > cfg.sliding_window && match < static_cast<int>(hist.size())) match = 0;
            // Try SWA-2048 host snapshot if it gives a longer match (especially for prompts > 2048)
            int best_snap_len = 0;
            for (const auto& e : swa_snapshots) {
                int sl = static_cast<int>(e.tokens.size());
                if (sl > match && sl > best_snap_len && sl < n &&
                    std::equal(e.tokens.begin(), e.tokens.end(), prompt.begin())) {
                    best_snap_len = sl;
                }
            }
            if (best_snap_len > match) {
                int restored = try_restore_swa_snapshot(slot, prompt);
                if (restored > 0) match = restored;
            }
        }
        if (match > 0) {
            prefix_hit_ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t0).count());
        } else {
            prefix_hit_ns = 0;
        }
        if (capture_dflash && assistant.loaded) {
            assistant.ensure_slot(slot);
            if (match == 0) {
                assistant.reset_context_slot(slot);
            } else if (assistant.slot_ctx_frontier[slot] >= match && match >= assistant.slot_ctx_valid_start[slot]) {
                assistant.slot_ctx_frontier[slot] = match;
            } else if (match <= 256) {
                match = 0;
                prefix_hit_ns = 0;
                assistant.reset_context_slot(slot);
            } else {
                assistant.reset_context_slot(slot);
            }
        }
        return match;
    }

    int prefill_slot_with_prefix(int slot, const std::vector<int32_t>& prompt, uint64_t& prefix_hit_ns, bool capture_dflash,
                                 const float* d_vis_all = nullptr, int total_vis = 0) {
        auto t0 = std::chrono::steady_clock::now();
        auto& hist = slot_cached_tokens[slot];
        int n = static_cast<int>(prompt.size());
        int match = 0;
        if (!d_vis_all || total_vis == 0) {
            int lim = std::min(n - 1, static_cast<int>(hist.size()));
            while (match < lim && hist[match] == prompt[match]) ++match;
            if (static_cast<int>(hist.size()) > cfg.sliding_window && match < static_cast<int>(hist.size())) match = 0;
        }
        if (match > 0) {
            prefix_hit_ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t0).count());
        } else {
            prefix_hit_ns = 0;
        }
        if (capture_dflash && assistant.loaded) {
            assistant.ensure_slot(slot);
            if (match == 0 || assistant.slot_ctx_frontier[slot] < match || match < assistant.slot_ctx_valid_start[slot]) {
                match = 0;
                assistant.reset_context_slot(slot);
            } else {
                assistant.slot_ctx_frontier[slot] = match;
            }
        }
        int vis_cursor = 0;
        int pos = match;
        while (pos < n) {
            int B = std::min(chunk_cap, n - pos);
            int compute_logits = (pos + B == n) ? 1 : 0;
            bool in_df_window = capture_dflash && assistant.loaded &&
                                (pos + B > n - DFlash2Assistant::kRingCap);
            forward_batch_slot(slot, prompt.data() + pos, B, pos, compute_logits,
                               in_df_window,
                               d_vis_all, total_vis, &vis_cursor);
            if (in_df_window) {
                assistant.materialize_context_slot(slot, B, pos, stream, &fp4_lt);
            }
            pos += B;
        }
        if (d_vis_all && total_vis > 0) {
            hist.clear();
        } else {
            hist = prompt;
        }
        return match;
    }

    void build_target_top_probs(
        float* row,
        const SamplingParams& sp,
        const std::unordered_map<int32_t, int>& counts,
        std::vector<std::pair<float, int32_t>>& out_probs) const
    {
        out_probs.clear();
        if (!counts.empty() && (sp.repetition_penalty != 1.0f || sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f)) {
            for (const auto& kv : counts) {
                if (kv.first >= 0 && kv.first < cfg.vocab_size) {
                    float& v = row[kv.first];
                    if (sp.repetition_penalty != 1.0f) {
                        v = (v > 0.0f) ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
                    }
                    if (sp.presence_penalty != 0.0f) {
                        v -= sp.presence_penalty;
                    }
                    if (sp.frequency_penalty != 0.0f) {
                        v -= sp.frequency_penalty * static_cast<float>(kv.second);
                    }
                }
            }
        }

        if (sp.temperature <= 1e-6f) {
            int32_t best_i = 0;
            float best_v = row[0];
            for (int i = 1; i < cfg.vocab_size; ++i) {
                if (row[i] > best_v) { best_v = row[i]; best_i = i; }
            }
            out_probs.push_back({1.0f, best_i});
            return;
        }

        float inv_t = 1.0f / sp.temperature;
        if (sp.top_k > 0 && sp.top_k < cfg.vocab_size) {
            int k = sp.top_k;
            out_probs.reserve(k + 1);
            float min_top = -1e30f;
            for (int i = 0; i < cfg.vocab_size; ++i) {
                float v = row[i] * inv_t;
                if (static_cast<int>(out_probs.size()) < k) {
                    out_probs.push_back({v, i});
                    if (static_cast<int>(out_probs.size()) == k) {
                        std::sort(out_probs.begin(), out_probs.end(),
                                  [](const auto& a, const auto& b){ return a.first > b.first; });
                        min_top = out_probs.back().first;
                    }
                } else if (v > min_top) {
                    out_probs.back() = {v, i};
                    for (int j = k - 1; j > 0 && out_probs[j].first > out_probs[j - 1].first; --j) {
                        std::swap(out_probs[j], out_probs[j - 1]);
                    }
                    min_top = out_probs.back().first;
                }
            }
            std::sort(out_probs.begin(), out_probs.end(),
                      [](const auto& a, const auto& b){ return a.first > b.first; });
        } else {
            float max_v_raw = row[0] * inv_t;
            for (int i = 1; i < cfg.vocab_size; ++i) {
                float v = row[i] * inv_t;
                if (v > max_v_raw) max_v_raw = v;
            }
            float floor_p = (sp.min_p > 1e-6f) ? sp.min_p : 1e-6f;
            float thresh = max_v_raw + std::log(floor_p);
            out_probs.reserve(256);
            for (int i = 0; i < cfg.vocab_size; ++i) {
                float v = row[i] * inv_t;
                if (v >= thresh) out_probs.push_back({v, i});
            }
            if (out_probs.size() > 2048) {
                std::nth_element(out_probs.begin(), out_probs.begin() + 2048, out_probs.end(),
                                 [](const auto& a, const auto& b){ return a.first > b.first; });
                out_probs.resize(2048);
            }
            std::sort(out_probs.begin(), out_probs.end(),
                      [](const auto& a, const auto& b){ return a.first > b.first; });
        }

        float max_v = out_probs[0].first;
        float sum = 0.0f;
        for (auto& p : out_probs) {
            p.first = std::exp(p.first - max_v);
            sum += p.first;
        }
        if (sp.min_p > 0.0f && out_probs.size() > 1) {
            float min_keep = sp.min_p * out_probs[0].first;
            size_t keep_mp = 1;
            while (keep_mp < out_probs.size() && out_probs[keep_mp].first >= min_keep) {
                ++keep_mp;
            }
            if (keep_mp < out_probs.size()) {
                out_probs.resize(keep_mp);
                sum = 0.0f;
                for (const auto& p : out_probs) sum += p.first;
            }
        }
        float cum = 0.0f;
        size_t keep = out_probs.size();
        for (size_t i = 0; i < out_probs.size(); ++i) {
            out_probs[i].first /= sum;
            cum += out_probs[i].first;
            if (cum >= sp.top_p) { keep = i + 1; break; }
        }
        out_probs.resize(keep);
        float inv_cum = (cum > 0.0f) ? (1.0f / cum) : 1.0f;
        for (auto& p : out_probs) p.first *= inv_cum;
    }

    static int32_t sample_from_probs(const std::vector<std::pair<float, int32_t>>& probs, uint64_t& rng) {
        if (probs.size() <= 1) return probs[0].second;
        float r = rng_uniform(rng);
        float acc = 0.0f;
        for (const auto& p : probs) {
            acc += p.first;
            if (acc >= r) return p.second;
        }
        return probs[0].second;
    }

    // Exact Leviathan speculative rejection sampling for a deterministic drafter q(x) = 1[x == draft_tok].
    // Target marginal is mathematically identical to sampling directly from `probs`:
    //   P(emit d) = p(d); P(emit x != d) = (1 - p(d)) * p(x) / (1 - p(d)) = p(x).
    static std::pair<bool, int32_t> verify_draft_token_exact(
        const std::vector<std::pair<float, int32_t>>& probs,
        int32_t draft_tok,
        uint64_t& rng)
    {
        int draft_idx = -1;
        float p_d = 0.0f;
        for (size_t i = 0; i < probs.size(); ++i) {
            if (probs[i].second == draft_tok) {
                draft_idx = static_cast<int>(i);
                p_d = probs[i].first;
                break;
            }
        }
        if (p_d >= 1.0f - 1e-7f) {
            return {true, draft_tok};
        }
        float u = rng_uniform(rng);
        if (p_d > 0.0f && u < p_d) {
            return {true, draft_tok};
        }
        // Rejected: sample replacement from exact residual p(x) / (1 - p(d)) for x != draft_tok.
        float rem_sum = 0.0f;
        int32_t last_non_draft = probs[0].second;
        for (size_t i = 0; i < probs.size(); ++i) {
            if (static_cast<int>(i) == draft_idx) continue;
            rem_sum += probs[i].first;
            last_non_draft = probs[i].second;
        }
        if (rem_sum <= 1e-12f) {
            return {true, draft_tok};
        }
        float r = rng_uniform(rng) * rem_sum;
        float acc = 0.0f;
        for (size_t i = 0; i < probs.size(); ++i) {
            if (static_cast<int>(i) == draft_idx) continue;
            acc += probs[i].first;
            if (acc >= r) return {false, probs[i].second};
        }
        return {false, last_non_draft};
    }

    int32_t sample_from_row(int row_idx, const SamplingParams& sp, uint64_t& rng, const std::unordered_map<int32_t, int>& counts) {
        const float* row_ptr = d_logits + static_cast<int64_t>(row_idx) * cfg.vocab_size;
        if (sp.temperature <= 1e-6f && sp.repetition_penalty == 1.0f &&
            sp.presence_penalty == 0.0f && sp.frequency_penalty == 0.0f) {
            launch_glimmer_argmax(row_ptr, d_am_val, d_am_idx, d_am_out, cfg.vocab_size, stream);
            int32_t tok = 0;
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(&tok, d_am_out, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(stream));
            return tok;
        }

        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            h_logits.data(), row_ptr, cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<std::pair<float, int32_t>> probs;
        build_target_top_probs(h_logits.data(), sp, counts, probs);
        return sample_from_probs(probs, rng);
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
            if (static_cast<int>(cached_tokens_hist.size()) > cfg.sliding_window && reuse < static_cast<int>(cached_tokens_hist.size())) reuse = 0;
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
        launch_glimmer_argmax_batch(d_logits, d_am_out, M, cfg.vocab_size, stream);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out, d_am_out, M * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void topk64_rows(int M, int32_t* h_ids, float* h_vals) {
        if (!d_topk64_ids) {
            GLIMMER_CUDA_CHECK(cudaMalloc(&d_topk64_ids, static_cast<size_t>(DFlash2Assistant::kMaxDraftTokens) * 64 * sizeof(int32_t)));
            GLIMMER_CUDA_CHECK(cudaMalloc(&d_topk64_vals, static_cast<size_t>(DFlash2Assistant::kMaxDraftTokens) * 64 * sizeof(float)));
        }
        launch_glimmer_topk64(d_logits, d_topk64_ids, d_topk64_vals, M, cfg.vocab_size, stream);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_ids, d_topk64_ids, static_cast<size_t>(M) * 64 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_vals, d_topk64_vals, static_cast<size_t>(M) * 64 * sizeof(float), cudaMemcpyDeviceToHost, stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    static void build_target_top_probs_from_topk64(
        const int32_t* ids,
        const float* vals,
        const SamplingParams& sp,
        std::vector<std::pair<float, int32_t>>& out_probs)
    {
        out_probs.clear();
        if (sp.temperature <= 1e-6f) {
            out_probs.push_back({1.0f, ids[0]});
            return;
        }
        const int k = (sp.top_k > 0 && sp.top_k < 64) ? sp.top_k : 64;
        const float inv_t = 1.0f / sp.temperature;
        out_probs.reserve(k);
        for (int i = 0; i < k; ++i) {
            out_probs.push_back({vals[i] * inv_t, ids[i]});
        }
        const float max_v = out_probs[0].first;
        float sum = 0.0f;
        for (auto& p : out_probs) {
            p.first = std::exp(p.first - max_v);
            sum += p.first;
        }
        if (sp.min_p > 0.0f && out_probs.size() > 1) {
            const float min_keep = sp.min_p * out_probs[0].first;
            size_t keep_mp = 1;
            while (keep_mp < out_probs.size() && out_probs[keep_mp].first >= min_keep) {
                ++keep_mp;
            }
            if (keep_mp < out_probs.size()) {
                out_probs.resize(keep_mp);
                sum = 0.0f;
                for (const auto& p : out_probs) sum += p.first;
            }
        }
        float cum = 0.0f;
        size_t keep = out_probs.size();
        for (size_t i = 0; i < out_probs.size(); ++i) {
            out_probs[i].first /= sum;
            cum += out_probs[i].first;
            if (cum >= sp.top_p) { keep = i + 1; break; }
        }
        out_probs.resize(keep);
        const float inv_cum = (cum > 0.0f) ? (1.0f / cum) : 1.0f;
        for (auto& p : out_probs) p.first *= inv_cum;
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

        ensure_slot_kv(0, std::min(max_seq, start_pos + sp.max_new + DFlash2Assistant::kBlockSize), start_pos);
        bool use_dflash = assistant.loaded;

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

        // Exact Lossless DFlash-2 Speculative Decoding Loop (greedy fast path + exact Leviathan rejection sampling)!
        // Invariant: `tok` is the latest emitted & verified anchor token, NOT yet fed to target at `pos`.
        // Target KV cache & assistant context KV cache both cover [0 .. pos).
        constexpr int B = DFlash2Assistant::kBlockSize;
        int32_t block_ids[B];
        int32_t target_argmax[B];
        const bool greedy_fast = (sp.temperature <= 1e-6f && sp.repetition_penalty == 1.0f &&
                                  sp.presence_penalty == 0.0f && sp.frequency_penalty == 0.0f);
        std::vector<std::pair<float, int32_t>> top_probs;

        while (static_cast<int>(out_tokens) < sp.max_new && pos + B <= max_seq) {
            if (!spec_cutoff.should_spec(1)) {
                forward_batch(&tok, 1, pos, 1, true);
                assistant.materialize_context(1, pos, stream);
                pos++;
                cached_tokens_hist.push_back(tok);
                spec_cutoff.observe_ar(1);

                tok = sample_from_row(0, sp, rng, counts);
                if (!emit_tok(tok)) return;
                out_tokens++;
                counts[tok]++;
                if (is_stop_token(tok, sp.stop_ids) || think_guard.observe_and_detect(tok)) return;
                continue;
            }
            // 1. Propose 15 draft tokens conditioned on anchor `tok` at `pos`
            assistant.propose_block(
                tok, pos, block_ids,
                embed_tokens.w_packed, embed_tokens.w_scale, embed_tokens.scale2,
                lm_head.w_packed, lm_head.w_scale, lm_head.scale2,
                cfg.output_mult, cfg.logit_softcap, cfg.vocab_size,
                d_logits, cublas, &fp4_lt, stream, lm_head.w_scale_swiz);

            // 2. Verify all 16 tokens [anchor, draft_1..15] in parallel with target
            forward_batch(block_ids, B, pos, B, true);

            int accepted_draft = 0;
            bool stopped = false;
            int32_t next_anchor = block_ids[0];

            if (greedy_fast) {
                argmax_rows(B, target_argmax);
                next_anchor = target_argmax[0];
                for (int i = 0; i < B - 1; ++i) {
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
            } else {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    h_logits.data(), d_logits,
                    static_cast<size_t>(B) * cfg.vocab_size * sizeof(float),
                    cudaMemcpyDeviceToHost, stream));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(stream));

                for (int i = 0; i < B - 1; ++i) {
                    float* row = h_logits.data() + static_cast<size_t>(i) * cfg.vocab_size;
                    build_target_top_probs(row, sp, counts, top_probs);
                    auto [accepted, t_tok] = verify_draft_token_exact(top_probs, block_ids[i + 1], rng);
                    next_anchor = t_tok;
                    if (!emit_tok(t_tok)) { stopped = true; break; }
                    out_tokens++;
                    counts[t_tok]++;
                    if (is_stop_token(t_tok, sp.stop_ids) || think_guard.observe_and_detect(t_tok) ||
                        static_cast<int>(out_tokens) >= sp.max_new) {
                        stopped = true;
                        break;
                    }
                    if (accepted) {
                        accepted_draft++;
                    } else {
                        break;
                    }
                }
            }

            // Bonus token if all 15 draft tokens accepted!
            int committed = accepted_draft + 1; // target positions [pos .. pos + committed) are now verified!
            if (!stopped && accepted_draft == B - 1) {
                int32_t bonus = 0;
                if (greedy_fast) {
                    bonus = target_argmax[B - 1];
                } else {
                    float* row = h_logits.data() + static_cast<size_t>(B - 1) * cfg.vocab_size;
                    build_target_top_probs(row, sp, counts, top_probs);
                    bonus = sample_from_probs(top_probs, rng);
                }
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
            spec_cutoff.observe_spec(1, static_cast<float>(accepted_draft));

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

    struct PendingAdd {
        uint64_t req_id = 0;
        uint32_t flags = 0;
        zako_ipc::ZkipAddReq req;
    };

    struct ActiveSlot {
        int slot_id = -1;
        uint64_t req_id = 0;
        SamplingParams sp;
        uint64_t rng = 42ULL;
        std::unordered_map<int32_t, int> counts;
        zako_glimmer_guard::GlimmerTurnState turn;
        int pos = 0;
        int32_t last_tok = 0;
        uint32_t completion_tokens = 0;
        uint32_t cached_tokens = 0;
        float prefill_tps = 0.0f;
        uint64_t prefix_hit_ns = 0;
        bool dflash_primed = false;
        uint32_t dflash_steps = 0;
        uint32_t dflash_committed = 0;
        bool want_logprobs = false;
        uint8_t top_logprobs = 0;
        std::chrono::steady_clock::time_point t_dec0;
    };

    bool is_eos_or_eot(int32_t tok) const {
        return tok == cfg.eos_token_id || tok == cfg.eot_token_id;
    }

    static bool should_guard_premature_eos(const ActiveSlot& as) {
        return as.turn.should_guard_premature_eos(as.completion_tokens, as.sp.max_new);
    }

    int32_t resample_without_eos(int row_idx, const ActiveSlot& as, uint64_t& rng) {
        float* row_ptr = d_logits + static_cast<int64_t>(row_idx) * cfg.vocab_size;
        mask_eos_logits_kernel<<<1, 1, 0, stream>>>(
            row_ptr, cfg.vocab_size, cfg.eos_token_id, cfg.eot_token_id);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        return sample_from_row(row_idx, as.sp, rng, as.counts);
    }

    bool apply_think_budget(ActiveSlot& as, int32_t& tok) const {
        return as.turn.apply(as.sp.think_budget, cfg.eos_token_id, cfg.eot_token_id, tok);
    }

    bool is_stop_tok_sp(int32_t tok, const SamplingParams& sp) const {
        return is_stop_token(tok, sp.stop_ids);
    }

    int pick_free_slot(const std::vector<bool>& slot_used, const std::vector<int32_t>& prompt) const {
        int best = -1;
        int best_match = -1;
        for (int s = 0; s < max_slots; ++s) {
            if (slot_used[s]) continue;
            const auto& hist = slot_cached_tokens[s];
            int lim = std::min(static_cast<int>(prompt.size()) - 1, static_cast<int>(hist.size()));
            int m = 0;
            while (m < lim && hist[m] == prompt[m]) ++m;
            if (m > best_match) {
                best_match = m;
                best = s;
            }
        }
        return best;
    }

    int run_serve_uds(const std::string& sock_path) {
        zako_ipc::ZkipUdsServer server;
        if (!server.listen_path(sock_path)) {
            std::fprintf(stderr, "[zako-glimmer] Failed to listen UDS: %s\n", sock_path.c_str());
            return 1;
        }
        std::fprintf(stderr, "[zako-glimmer] ZKIP v1 mux UDS listening: %s (max_slots=%d, max_ctx=%d, dflash2=%s, spec_max_batch=%d, spec_min_accept=%.2f)\n",
                     sock_path.c_str(), max_slots, max_seq, assistant.loaded ? "ON" : "OFF",
                     spec_cutoff.config().max_batch, spec_cutoff.config().min_mean_accepted_draft);
        std::fflush(stderr);

        zako_ipc::ZkipUdsClient client;
        if (!server.accept_client(client)) {
            std::fprintf(stderr, "[zako-glimmer] Failed to accept UDS client on %s\n", sock_path.c_str());
            return 1;
        }
        if (!client.send_ready(0, static_cast<uint32_t>(max_slots), static_cast<uint32_t>(max_seq), 0)) {
            std::fprintf(stderr, "[zako-glimmer] Failed to send READY\n");
            return 1;
        }

        std::mutex q_mu, write_mu;
        std::condition_variable q_cv;
        std::deque<PendingAdd> pending_adds;
        std::vector<uint64_t> pending_cancels;
        std::atomic<bool> reader_done{false};

        zako_ipc::ZkipUdsClient::TokLogprobEntry* d_lp_entry = nullptr;
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_lp_entry, sizeof(*d_lp_entry)));
        auto safe_send_tok = [&](uint64_t req_id, int32_t tok,
                                 const zako_ipc::ZkipUdsClient::TokLogprobEntry* lp = nullptr) -> bool {
            uint32_t u = static_cast<uint32_t>(tok);
            std::lock_guard<std::mutex> lk(write_mu);
            if (lp) return client.send_tok_with_logprobs(req_id, 0, &u, lp, 1u);
            return client.send_tok(req_id, 0, &u, 1);
        };
        auto send_slot_tok = [&](const ActiveSlot& s, int row_idx, int32_t tok) -> bool {
            if (!s.want_logprobs) return safe_send_tok(s.req_id, tok);
            zako_ipc::ZkipUdsClient::TokLogprobEntry lp{};
            zako_logprobs::compute_gpu(
                d_logits + static_cast<size_t>(row_idx) * static_cast<size_t>(cfg.vocab_size),
                cfg.vocab_size, tok, s.top_logprobs, d_lp_entry, stream, lp);
            return safe_send_tok(s.req_id, tok, &lp);
        };
        auto safe_send_done = [&](uint64_t req_id, uint16_t flags, const zako_ipc::ZkipDone& done) -> bool {
            std::lock_guard<std::mutex> lk(write_mu);
            return client.send_done(req_id, flags, done);
        };
        auto safe_send_err = [&](uint64_t req_id, uint32_t code, const char* msg) -> bool {
            std::lock_guard<std::mutex> lk(write_mu);
            return client.send_err(req_id, code, msg);
        };

        std::thread reader([&]() {
            zako_ipc::ZkipHeader hdr{};
            std::vector<uint8_t> payload;
            while (!g_stop_requested.load()) {
                if (!zako_ipc::poll_readable(client.fd(), 100)) continue;
                if (!client.recv_frame(hdr, payload)) break;
                auto op = static_cast<zako_ipc::Opcode>(hdr.msg_type);
                if (op == zako_ipc::Opcode::QUIT) {
                    g_stop_requested.store(true);
                    break;
                }
                if (op == zako_ipc::Opcode::PING) {
                    std::lock_guard<std::mutex> lk(write_mu);
                    if (!client.send_pong(hdr.req_id, payload.data(), static_cast<uint32_t>(payload.size()))) break;
                    continue;
                }
                if (op == zako_ipc::Opcode::CANCEL) {
                    {
                        std::lock_guard<std::mutex> lk(q_mu);
                        pending_cancels.push_back(hdr.req_id);
                    }
                    q_cv.notify_one();
                    continue;
                }
                if (op == zako_ipc::Opcode::ADD) {
                    PendingAdd pa;
                    pa.req_id = hdr.req_id;
                    pa.flags = hdr.flags;
                    if (!zako_ipc::decode_add_payload(payload.data(), payload.size(), pa.req)) {
                        safe_send_err(hdr.req_id, 400, "Invalid ADD payload");
                        continue;
                    }
                    {
                        std::lock_guard<std::mutex> lk(q_mu);
                        pending_adds.push_back(std::move(pa));
                    }
                    q_cv.notify_one();
                }
            }
            reader_done.store(true);
            q_cv.notify_all();
        });

        std::vector<bool> slot_used(max_slots, false);
        struct PrefillingSlot {
            ActiveSlot as;
            std::vector<int32_t> prompt;
            int prefill_pos = 0;
            int cached = 0;
            int snap_target = 0;
            bool snap_saved = false;
            bool dflash_capture = false;
            std::chrono::steady_clock::time_point t_pf0;
        };
        std::vector<ActiveSlot> active;
        std::vector<PrefillingSlot> prefilling;
        std::vector<int> b_slots;
        std::vector<int32_t> b_toks;
        std::vector<int> b_pos;

        auto finish_slot = [&](ActiveSlot& as, bool cancelled) {
            double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - as.t_dec0).count();
            zako_ipc::ZkipDone done{};
            done.completion_tokens = as.completion_tokens;
            done.cached_tokens     = as.cached_tokens;
            done.prefill_tps       = as.prefill_tps;
            done.decode_tps        = (as.completion_tokens > 1 && dec_s > 1e-9)
                ? static_cast<float>(static_cast<double>(as.completion_tokens - 1) / dec_s)
                : 0.0f;
            done.avg_accept        = (as.dflash_steps > 0)
                ? static_cast<float>(as.dflash_committed) / static_cast<float>(as.dflash_steps)
                : 0.0f;
            done.prefix_hit_ns     = as.prefix_hit_ns;
            done.think_loop_cuts   = static_cast<uint32_t>(as.turn.think_guard.loop_cuts);
            safe_send_done(as.req_id, cancelled ? zako_ipc::FLAG_CANCELLED : 0u, done);
            slot_used[as.slot_id] = false;
            reclaim_idle_kv(slot_used);
        };

        while ((!g_stop_requested.load() && !reader_done.load()) || (!active.empty() && !reader_done.load())) {
            // 1. Wait if idle
            if (active.empty() && prefilling.empty()) {
                std::unique_lock<std::mutex> lk(q_mu);
                q_cv.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                    return !pending_adds.empty() || !pending_cancels.empty() || reader_done.load() || g_stop_requested.load();
                });
            }

            // 2. Drain cancels
            std::vector<uint64_t> cancels;
            {
                std::lock_guard<std::mutex> lk(q_mu);
                cancels.swap(pending_cancels);
                if (!cancels.empty()) {
                    for (uint64_t cid : cancels) {
                        for (auto it = pending_adds.begin(); it != pending_adds.end(); ) {
                            if (it->req_id == cid) {
                                zako_ipc::ZkipDone d{};
                                safe_send_done(cid, zako_ipc::FLAG_CANCELLED, d);
                                it = pending_adds.erase(it);
                            } else {
                                ++it;
                            }
                        }
                    }
                }
            }
            for (uint64_t cid : cancels) {
                for (auto it = prefilling.begin(); it != prefilling.end(); ) {
                    if (it->as.req_id == cid) {
                        slot_cached_tokens[it->as.slot_id].clear();
                        finish_slot(it->as, true);
                        it = prefilling.erase(it);
                    } else {
                        ++it;
                    }
                }
                for (auto it = active.begin(); it != active.end(); ) {
                    if (it->req_id == cid) {
                        finish_slot(*it, true);
                        it = active.erase(it);
                    } else {
                        ++it;
                    }
                }
            }

            // 3. Admit arriving ADD requests while slots are free (reject queued adds during SIGTERM drain)
            if (g_stop_requested.load()) {
                std::deque<PendingAdd> rejected;
                {
                    std::lock_guard<std::mutex> lk(q_mu);
                    rejected.swap(pending_adds);
                }
                for (const auto& pa : rejected) {
                    safe_send_err(pa.req_id, 503, "engine_shutting_down");
                }
            }
            while (!g_stop_requested.load() && static_cast<int>(active.size() + prefilling.size()) < max_slots) {
                PendingAdd pa;
                {
                    std::lock_guard<std::mutex> lk(q_mu);
                    if (pending_adds.empty()) break;
                    size_t best_idx = 0;
                    for (size_t i = 1; i < pending_adds.size(); ++i) {
                        if (pending_adds[i].req.prompt_ids.size() < pending_adds[best_idx].req.prompt_ids.size()) {
                            best_idx = i;
                        }
                    }
                    pa = std::move(pending_adds[best_idx]);
                    pending_adds.erase(pending_adds.begin() + static_cast<std::ptrdiff_t>(best_idx));
                }

                std::vector<int32_t> prompt;
                prompt.reserve(pa.req.prompt_ids.size());
                for (uint32_t id : pa.req.prompt_ids) prompt.push_back(static_cast<int32_t>(id));
                if (prompt.empty() || static_cast<int>(prompt.size()) >= max_seq) {
                    safe_send_err(pa.req_id, 400, "Prompt empty or exceeds max_seq");
                    continue;
                }

                int sid = pick_free_slot(slot_used, prompt);
                if (sid < 0) break;
                slot_used[sid] = true;
                int req_max_new = std::min(static_cast<int>(pa.req.hdr.max_new), max_seq - static_cast<int>(prompt.size()));
                int req_need = std::min(max_seq, static_cast<int>(prompt.size()) + std::min(req_max_new, 2048) + DFlash2Assistant::kBlockSize);
                ensure_slot_kv(sid, req_need);

                ActiveSlot as;
                as.slot_id = sid;
                as.req_id  = pa.req_id;
                as.sp.temperature        = pa.req.hdr.temperature;
                as.sp.top_p              = (pa.req.hdr.top_p > 0.0f) ? pa.req.hdr.top_p : 0.95f;
                as.sp.min_p              = (pa.req.hdr.min_p > 0.0f && pa.req.hdr.min_p <= 1.0f) ? pa.req.hdr.min_p : 0.0f;
                as.sp.top_k              = static_cast<int>(pa.req.hdr.top_k);
                as.sp.repetition_penalty = (pa.req.hdr.repetition_penalty > 0.0f) ? pa.req.hdr.repetition_penalty : 1.0f;
                as.sp.presence_penalty   = std::isfinite(pa.req.hdr.presence_penalty) ? pa.req.hdr.presence_penalty : 0.0f;
                as.sp.frequency_penalty  = std::isfinite(pa.req.hdr.frequency_penalty) ? pa.req.hdr.frequency_penalty : 0.0f;
                as.sp.think_budget       = static_cast<int>(pa.req.hdr.think_budget);
                as.sp.seed               = pa.req.hdr.seed ? pa.req.hdr.seed : 42ULL;
                as.sp.max_new            = std::min(static_cast<int>(pa.req.hdr.max_new), max_seq - static_cast<int>(prompt.size()));
                for (uint32_t st : pa.req.stop_ids) as.sp.stop_ids.push_back(static_cast<int32_t>(st));
                as.want_logprobs = (pa.flags & zako_ipc::FLAG_LOGPROBS) != 0u;
                as.top_logprobs  = static_cast<uint8_t>(std::min<uint32_t>(pa.req.hdr._pad0 & 0xFFu, zako_ipc::MAX_TOP_LOGPROBS));
                as.rng = as.sp.seed;
                as.turn.init(prompt);

                const float* req_vis_ptr = nullptr;
                int req_vis_tokens = 0;
                if (!pa.req.vis_shm.empty()) {
                    std::string vis_shm_name;
                    size_t start = 0;
                    while (start <= pa.req.vis_shm.size()) {
                        size_t bar = pa.req.vis_shm.find('|', start);
                        std::string tok = (bar == std::string::npos)
                            ? pa.req.vis_shm.substr(start)
                            : pa.req.vis_shm.substr(start, bar - start);
                        if (!tok.empty() && tok.rfind("zako_aud_", 0) != 0) {
                            vis_shm_name = tok;
                        }
                        if (bar == std::string::npos) break;
                        start = bar + 1;
                    }
                    if (!vis_shm_name.empty()) {
                        if (!vision.loaded) {
                            std::string full_p = (vis_shm_name[0] == '/') ? vis_shm_name : ("/dev/shm/" + vis_shm_name);
                            ::unlink(full_p.c_str());
                            slot_used[sid] = false;
                            safe_send_err(pa.req_id, 400, "vision_not_loaded");
                            continue;
                        }
                        ZkviPayload zkvi;
                        if (!read_zkvi_shm(vis_shm_name, zkvi)) {
                            slot_used[sid] = false;
                            safe_send_err(pa.req_id, 500, "vision_shm_error");
                            continue;
                        }
                        int total_soft = 0;
                        for (const auto& img : zkvi.grids) total_soft += static_cast<int>(img.n_soft_tokens);
                        if (total_soft > 0) {
                            ensure_vis_embeds(total_soft);
                            size_t patch_off = 0;
                            int soft_off = 0;
                            for (const auto& img : zkvi.grids) {
                                const __nv_bfloat16* p_ptr = reinterpret_cast<const __nv_bfloat16*>(
                                    zkvi.patches_bf16.data() + patch_off * GlimmerVisionEncoder::kPatchDim);
                                vision.encode_image(
                                    p_ptr, static_cast<int>(img.grid_h), static_cast<int>(img.grid_w),
                                    d_vis_embeds + static_cast<size_t>(soft_off) * cfg.hidden_size,
                                    cublas, stream, static_cast<int>(img.n_soft_tokens));
                                patch_off += img.n_patches;
                                soft_off  += static_cast<int>(img.n_soft_tokens);
                            }
                            req_vis_ptr    = d_vis_embeds;
                            req_vis_tokens = total_soft;
                        }
                    }
                }

                if (req_vis_ptr && req_vis_tokens > 0) {
                    bool use_df_vis = !as.want_logprobs && assistant.loaded;
                    auto t_pf0 = std::chrono::steady_clock::now();
                    int cached = prefill_slot_with_prefix(sid, prompt, as.prefix_hit_ns, use_df_vis, req_vis_ptr, req_vis_tokens);
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(stream));
                    double pf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
                    as.cached_tokens = static_cast<uint32_t>(cached);
                    as.prefill_tps   = static_cast<float>(static_cast<double>(prompt.size() - cached) / std::max(pf_s, 1e-6));
                    as.pos           = static_cast<int>(prompt.size());
                    as.t_dec0        = std::chrono::steady_clock::now();
                    as.dflash_primed = use_df_vis && (assistant.slot_ctx_frontier[sid] >= as.pos);

                    int32_t tok0 = sample_from_row(0, as.sp, as.rng, as.counts);
                    if (is_eos_or_eot(tok0) && should_guard_premature_eos(as)) tok0 = resample_without_eos(0, as, as.rng);
                    apply_think_budget(as, tok0);
                    as.counts[tok0]++;
                    as.completion_tokens++;
                    as.last_tok = tok0;

                    if (!send_slot_tok(as, 0, tok0)) {
                        finish_slot(as, true);
                        continue;
                    }
                    if (is_stop_tok_sp(tok0, as.sp) ||
                        static_cast<int>(as.completion_tokens) >= as.sp.max_new || as.pos >= max_seq) {
                        finish_slot(as, false);
                        continue;
                    }
                    active.push_back(std::move(as));
                } else {
                    PrefillingSlot ps;
                    ps.t_pf0 = std::chrono::steady_clock::now();
                    ps.dflash_capture = !as.want_logprobs && assistant.loaded;
                    int cached = prepare_slot_prefix(sid, prompt, as.prefix_hit_ns, ps.dflash_capture, nullptr, 0);
                    if (ps.dflash_capture && cached > 0 &&
                        (assistant.slot_ctx_frontier[sid] < cached || cached < assistant.slot_ctx_valid_start[sid])) {
                        ps.dflash_capture = false;
                    }
                    ps.as = std::move(as);
                    ps.prompt = std::move(prompt);
                    ps.cached = cached;
                    ps.prefill_pos = cached;
                    int n_tok = static_cast<int>(ps.prompt.size());
                    int snap_t = (n_tok - 1) & ~255;
                    ps.snap_target = (kv_mode == KvMode::NVFP4_MIXED && snap_t >= cfg.sliding_window && snap_t <= kMaxSnapTokens && snap_t > cached) ? snap_t : 0;
                    prefilling.push_back(std::move(ps));
                }
            }

            // 3b. Batched chunked-prefill (SRPT): pack multiple prefilling slots up to chunk_cap (512) tokens in ONE pass!
            if (!prefilling.empty()) {
                std::vector<size_t> order(prefilling.size());
                for (size_t i = 0; i < prefilling.size(); ++i) order[i] = i;
                std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                    int ra = static_cast<int>(prefilling[a].prompt.size()) - prefilling[a].prefill_pos;
                    int rb = static_cast<int>(prefilling[b].prompt.size()) - prefilling[b].prefill_pos;
                    return ra < rb;
                });

                struct PfPiece {
                    size_t pf_idx;
                    int    chunk_len;
                    int    row_off;
                    int    logit_row;
                    bool   is_last;
                    bool   use_df;
                };
                std::vector<PfPiece> pieces;
                int budget = chunk_cap;
                for (size_t idx : order) {
                    if (budget <= 0) break;
                    auto& ps = prefilling[idx];
                    int n_tok = static_cast<int>(ps.prompt.size());
                    int rem = n_tok - ps.prefill_pos;
                    int B = std::min(budget, rem);
                    if (ps.snap_target > 0 && !ps.snap_saved && ps.prefill_pos < ps.snap_target && ps.prefill_pos + B > ps.snap_target) {
                        B = ps.snap_target - ps.prefill_pos;
                    }
                    if (B <= 0) continue;
                    PfPiece pc{};
                    pc.pf_idx    = idx;
                    pc.chunk_len = B;
                    pc.row_off   = chunk_cap - budget;
                    pc.is_last   = (ps.prefill_pos + B == n_tok);
                    pc.use_df    = ps.dflash_capture && assistant.loaded &&
                                   (ps.prefill_pos + B > n_tok - DFlash2Assistant::kRingCap);
                    pc.logit_row = -1;
                    pieces.push_back(pc);
                    budget -= B;
                }

                if (pieces.size() == 1) {
                    const auto& pc = pieces[0];
                    PrefillingSlot& ps = prefilling[pc.pf_idx];
                    int n_tok = static_cast<int>(ps.prompt.size());
                    forward_batch_slot(ps.as.slot_id, ps.prompt.data() + ps.prefill_pos, pc.chunk_len, ps.prefill_pos,
                                       pc.is_last ? 1 : 0, pc.use_df, nullptr, 0, nullptr);
                    if (pc.use_df) {
                        assistant.materialize_context_slot(ps.as.slot_id, pc.chunk_len, ps.prefill_pos, stream, &fp4_lt);
                    }
                    ps.prefill_pos += pc.chunk_len;
                    if (ps.snap_target > 0 && !ps.snap_saved && ps.prefill_pos == ps.snap_target) {
                        save_swa_snapshot(ps.as.slot_id, ps.prompt, ps.snap_target);
                        ps.snap_saved = true;
                    }
                    if (pc.is_last) {
                        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(stream));
                        slot_cached_tokens[ps.as.slot_id] = ps.prompt;
                        double pf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ps.t_pf0).count();
                        ActiveSlot as = std::move(ps.as);
                        as.cached_tokens = static_cast<uint32_t>(ps.cached);
                        as.prefill_tps   = static_cast<float>(static_cast<double>(n_tok - ps.cached) / std::max(pf_s, 1e-6));
                        as.pos           = n_tok;
                        as.t_dec0        = std::chrono::steady_clock::now();
                        as.dflash_primed = pc.use_df && (assistant.slot_ctx_frontier[as.slot_id] >= n_tok);
                        prefilling.erase(prefilling.begin() + static_cast<std::ptrdiff_t>(pc.pf_idx));

                        int32_t tok0 = sample_from_row(0, as.sp, as.rng, as.counts);
                        if (is_eos_or_eot(tok0) && should_guard_premature_eos(as)) tok0 = resample_without_eos(0, as, as.rng);
                        apply_think_budget(as, tok0);
                        as.counts[tok0]++;
                        as.completion_tokens++;
                        as.last_tok = tok0;

                        if (!send_slot_tok(as, 0, tok0)) {
                            finish_slot(as, true);
                        } else if (is_stop_tok_sp(tok0, as.sp) ||
                                   static_cast<int>(as.completion_tokens) >= as.sp.max_new || as.pos >= max_seq) {
                            finish_slot(as, false);
                        } else {
                            active.push_back(std::move(as));
                        }
                    }
                } else if (pieces.size() >= 2) {
                    const int total_P = chunk_cap - budget;
                    b_slots.resize(total_P);
                    b_toks.resize(total_P);
                    b_pos.resize(total_P);
                    std::vector<int> h_logit_rows;
                    bool any_df = false;
                    int cur = 0;
                    for (auto& pc : pieces) {
                        auto& ps = prefilling[pc.pf_idx];
                        pc.row_off = cur;
                        for (int j = 0; j < pc.chunk_len; ++j) {
                            b_slots[cur] = ps.as.slot_id;
                            b_toks[cur]  = ps.prompt[ps.prefill_pos + j];
                            b_pos[cur]   = ps.prefill_pos + j;
                            cur++;
                        }
                        if (pc.is_last) {
                            pc.logit_row = static_cast<int>(h_logit_rows.size());
                            h_logit_rows.push_back(cur - 1);
                        }
                        if (pc.use_df) any_df = true;
                    }

                    forward_batched_prefill(
                        b_slots.data(), b_toks.data(), b_pos.data(), total_P,
                        h_logit_rows.data(), static_cast<int>(h_logit_rows.size()), any_df);

                    if (any_df) {
                        std::vector<int> m_slots, m_counts, m_pos, m_offs;
                        for (const auto& pc : pieces) {
                            if (!pc.use_df) continue;
                            auto& ps = prefilling[pc.pf_idx];
                            m_slots.push_back(ps.as.slot_id);
                            m_counts.push_back(pc.chunk_len);
                            m_pos.push_back(ps.prefill_pos);
                            m_offs.push_back(pc.row_off);
                        }
                        assistant.materialize_context_batch(
                            static_cast<int>(m_slots.size()),
                            m_slots.data(), m_counts.data(), m_pos.data(), m_offs.data(),
                            stream, &fp4_lt);
                    }

                    for (const auto& pc : pieces) {
                        auto& ps = prefilling[pc.pf_idx];
                        ps.prefill_pos += pc.chunk_len;
                        if (ps.snap_target > 0 && !ps.snap_saved && ps.prefill_pos == ps.snap_target) {
                            save_swa_snapshot(ps.as.slot_id, ps.prompt, ps.snap_target);
                            ps.snap_saved = true;
                        }
                    }

                    if (!h_logit_rows.empty()) {
                        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(stream));
                        std::vector<size_t> finished_indices;
                        for (const auto& pc : pieces) {
                            if (!pc.is_last) continue;
                            auto& ps = prefilling[pc.pf_idx];
                            int n_tok = static_cast<int>(ps.prompt.size());
                            slot_cached_tokens[ps.as.slot_id] = ps.prompt;
                            double pf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ps.t_pf0).count();
                            ActiveSlot as = std::move(ps.as);
                            as.cached_tokens = static_cast<uint32_t>(ps.cached);
                            as.prefill_tps   = static_cast<float>(static_cast<double>(n_tok - ps.cached) / std::max(pf_s, 1e-6));
                            as.pos           = n_tok;
                            as.t_dec0        = std::chrono::steady_clock::now();
                            as.dflash_primed = pc.use_df && (assistant.slot_ctx_frontier[as.slot_id] >= n_tok);
                            finished_indices.push_back(pc.pf_idx);

                            int32_t tok0 = sample_from_row(pc.logit_row, as.sp, as.rng, as.counts);
                            if (is_eos_or_eot(tok0) && should_guard_premature_eos(as)) tok0 = resample_without_eos(pc.logit_row, as, as.rng);
                            apply_think_budget(as, tok0);
                            as.counts[tok0]++;
                            as.completion_tokens++;
                            as.last_tok = tok0;

                            if (!send_slot_tok(as, pc.logit_row, tok0)) {
                                finish_slot(as, true);
                            } else if (is_stop_tok_sp(tok0, as.sp) ||
                                       static_cast<int>(as.completion_tokens) >= as.sp.max_new || as.pos >= max_seq) {
                                finish_slot(as, false);
                            } else {
                                active.push_back(std::move(as));
                            }
                        }
                        std::sort(finished_indices.rbegin(), finished_indices.rend());
                        for (size_t fi : finished_indices) {
                            prefilling.erase(prefilling.begin() + static_cast<std::ptrdiff_t>(fi));
                        }
                    }
                }
            }

            if (active.empty()) continue;

            // 4. Decode step: Batched DFlash-2 (S = 1..8) with CUDA-graphed draft+verify, else batched AR decode!
            const int S = static_cast<int>(active.size());
            bool all_spec_eligible = assistant.loaded && S >= 1 && S <= DFlash2Assistant::kMaxDraftBatch &&
                                     spec_cutoff.should_spec(S);
            bool all_primed = true;
            if (all_spec_eligible) {
                for (int s = 0; s < S; ++s) {
                    const auto& as = active[s];
                    if (as.want_logprobs ||
                        as.pos + DFlash2Assistant::kBlockSize > max_seq ||
                        static_cast<int>(as.completion_tokens) >= as.sp.max_new) {
                        all_spec_eligible = false;
                        break;
                    }
                    if (!as.dflash_primed) all_primed = false;
                }
            }

            // Re-prime unprimed slots in a single 1-token batched capture step when concurrency <= 8
            if (all_spec_eligible && !all_primed) {
                b_slots.resize(S);
                b_toks.resize(S);
                b_pos.resize(S);
                for (int s = 0; s < S; ++s) {
                    auto& as = active[s];
                    if (as.pos + DFlash2Assistant::kBlockSize > slot_global_cap[as.slot_id]) {
                        ensure_slot_kv(as.slot_id, as.pos + DFlash2Assistant::kBlockSize, as.pos);
                    }
                    if (!as.dflash_primed) {
                        assistant.ensure_slot(as.slot_id);
                        assistant.reset_context_slot(as.slot_id);
                    }
                    b_slots[s] = as.slot_id;
                    b_toks[s]  = as.last_tok;
                    b_pos[s]   = as.pos;
                }
                if (S == 1) {
                    forward_batch_slot(b_slots[0], b_toks.data(), 1, b_pos[0], 1, true);
                } else {
                    forward_batched_decode(b_slots.data(), b_toks.data(), b_pos.data(), S, /*capture_dflash=*/true);
                }
                int rp_cnt[DFlash2Assistant::kMaxDraftBatch];
                int rp_off[DFlash2Assistant::kMaxDraftBatch];
                for (int s = 0; s < S; ++s) {
                    rp_cnt[s] = 1;
                    rp_off[s] = s;
                    active[s].dflash_primed = true;
                }
                assistant.materialize_context_batch(S, b_slots.data(), rp_cnt, b_pos.data(), rp_off, stream, &fp4_lt);
                std::vector<ActiveSlot> next_active;
                next_active.reserve(S);
                for (int s = 0; s < S; ++s) {
                    auto& as = active[s];
                    int32_t tok = sample_from_row(s, as.sp, as.rng, as.counts);
                    if (is_eos_or_eot(tok) && should_guard_premature_eos(as)) tok = resample_without_eos(s, as, as.rng);
                    apply_think_budget(as, tok);
                    slot_cached_tokens[as.slot_id].push_back(as.last_tok);
                    as.pos += 1;
                    as.counts[tok]++;
                    as.completion_tokens++;
                    as.last_tok = tok;
                    if (!safe_send_tok(as.req_id, tok)) {
                        finish_slot(as, true);
                    } else if (is_stop_tok_sp(tok, as.sp) ||
                               static_cast<int>(as.completion_tokens) >= as.sp.max_new || as.pos >= max_seq) {
                        finish_slot(as, false);
                    } else {
                        next_active.push_back(std::move(as));
                    }
                }
                active = std::move(next_active);
                continue;
            }

            if (all_spec_eligible && all_primed) {
                // Adaptive lossless verify window maximizing K_eff while keeping total_B = S*B <= 64:
                // S=1..4: K_eff=16 (16..64), S=5: 12 (60), S=6: 10 (60), S=7: 9 (63), S=8: 8 (64)
                int B = std::min(DFlash2Assistant::kBlockSize, std::max(2, 64 / S));
                if (const char* ke = std::getenv("ZAKO_GLIMMER_DFLASH_KEFF"); ke && ke[0]) {
                    int v = std::atoi(ke);
                    if (v >= 2 && v <= DFlash2Assistant::kBlockSize) B = v;
                }
                B = std::min(B, std::max(2, 128 / S));
                const int total_B = S * B;
                int h_slots[DFlash2Assistant::kMaxDraftBatch];
                int32_t h_anchors[DFlash2Assistant::kMaxDraftBatch];
                int h_pos_Fs[DFlash2Assistant::kMaxDraftBatch];
                int32_t block_ids[DFlash2Assistant::kMaxDraftTokens];
                int32_t target_argmax[DFlash2Assistant::kMaxDraftTokens];
                int32_t h_topk64_ids[DFlash2Assistant::kMaxDraftTokens * 64];
                float   h_topk64_vals[DFlash2Assistant::kMaxDraftTokens * 64];
                bool greedy_flags[DFlash2Assistant::kMaxDraftBatch];
                bool all_greedy = true;
                bool all_topk64_fast = true;

                for (int s = 0; s < S; ++s) {
                    auto& as = active[s];
                    if (as.pos + B > slot_global_cap[as.slot_id]) {
                        ensure_slot_kv(as.slot_id, as.pos + B, as.pos);
                    }
                    h_slots[s]   = as.slot_id;
                    h_anchors[s] = as.last_tok;
                    h_pos_Fs[s]  = as.pos;
                    const bool no_pen = (as.sp.repetition_penalty == 1.0f &&
                                         as.sp.presence_penalty == 0.0f &&
                                         as.sp.frequency_penalty == 0.0f);
                    greedy_flags[s] = (as.sp.temperature <= 1e-6f && no_pen);
                    if (!greedy_flags[s]) all_greedy = false;
                    if (!(no_pen && (as.sp.temperature <= 1e-6f || (as.sp.top_k > 0 && as.sp.top_k <= 64)))) {
                        all_topk64_fast = false;
                    }
                }

                // 1. Batched CUDA-graphed DFlash-2 draft proposal for all S slots (truncated to B verify tokens)
                assistant.propose_block_batch(
                    S, h_slots, h_anchors, h_pos_Fs, block_ids,
                    embed_tokens.w_packed, embed_tokens.w_scale, embed_tokens.scale2,
                    lm_head.w_packed, lm_head.w_scale, lm_head.scale2,
                    cfg.output_mult, cfg.logit_softcap, cfg.vocab_size,
                    d_logits, cublas, &fp4_lt, stream, lm_head.w_scale_swiz, B);

                // 2. Single batched target verify pass across all S * 16 tokens (reads weights ONCE!)
                if (S == 1) {
                    forward_batch_slot(h_slots[0], block_ids, B, h_pos_Fs[0], B, true);
                } else {
                    b_slots.resize(total_B);
                    b_toks.resize(total_B);
                    b_pos.resize(total_B);
                    for (int s = 0; s < S; ++s) {
                        for (int j = 0; j < B; ++j) {
                            b_slots[s * B + j] = h_slots[s];
                            b_toks[s * B + j]  = block_ids[s * B + j];
                            b_pos[s * B + j]   = h_pos_Fs[s] + j;
                        }
                    }
                    forward_batched_decode(b_slots.data(), b_toks.data(), b_pos.data(), total_B, /*capture_dflash=*/true);
                }

                // 3. Logit extraction (GPU argmax if all greedy, GPU topk64 if no-penalty top_k<=64, else full D2H)
                if (all_greedy) {
                    argmax_rows(total_B, target_argmax);
                } else if (all_topk64_fast) {
                    topk64_rows(total_B, h_topk64_ids, h_topk64_vals);
                } else {
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                        h_logits.data(), d_logits,
                        static_cast<size_t>(total_B) * cfg.vocab_size * sizeof(float),
                        cudaMemcpyDeviceToHost, stream));
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(stream));
                }

                // 4. Verify all S slots, then batch-materialize accepted features once across all S slots
                std::vector<std::pair<float, int32_t>> top_probs;
                std::vector<ActiveSlot> next_active;
                next_active.reserve(S);
                int sum_accepted_draft = 0;
                int mat_slots[DFlash2Assistant::kMaxDraftBatch];
                int mat_counts[DFlash2Assistant::kMaxDraftBatch];
                int mat_pos[DFlash2Assistant::kMaxDraftBatch];
                int mat_offs[DFlash2Assistant::kMaxDraftBatch];
                int mat_n = 0;

                for (int s = 0; s < S; ++s) {
                    auto& as = active[s];
                    const int row_base = s * B;
                    const int32_t* s_blk = block_ids + row_base;
                    const bool greedy_fast = greedy_flags[s];

                    int accepted_draft = 0;
                    bool done_req = false;
                    bool cancel_req = false;
                    int32_t next_anchor = s_blk[0];

                    if (all_greedy) {
                        next_anchor = target_argmax[row_base];
                        for (int i = 0; i < B - 1; ++i) {
                            int32_t t_tok = target_argmax[row_base + i];
                            bool eos_overridden = false;
                            if (is_eos_or_eot(t_tok) && should_guard_premature_eos(as)) {
                                t_tok = resample_without_eos(row_base + i, as, as.rng);
                                eos_overridden = true;
                            }
                            const bool overridden = apply_think_budget(as, t_tok) || eos_overridden;
                            next_anchor = t_tok;
                            if (!safe_send_tok(as.req_id, t_tok)) { cancel_req = true; break; }
                            as.completion_tokens++;
                            as.counts[t_tok]++;
                            if (is_stop_tok_sp(t_tok, as.sp) ||
                                static_cast<int>(as.completion_tokens) >= as.sp.max_new) {
                                done_req = true;
                                break;
                            }
                            if (!overridden && t_tok == s_blk[i + 1]) {
                                accepted_draft++;
                            } else {
                                break;
                            }
                        }
                    } else if (greedy_fast) {
                        for (int i = 0; i < B - 1; ++i) {
                            int32_t t_tok = 0;
                            if (all_topk64_fast) {
                                t_tok = h_topk64_ids[(row_base + i) * 64];
                            } else {
                                const float* row = h_logits.data() + static_cast<size_t>(row_base + i) * cfg.vocab_size;
                                float best_v = row[0];
                                for (int v = 1; v < cfg.vocab_size; ++v) {
                                    if (row[v] > best_v) { best_v = row[v]; t_tok = v; }
                                }
                            }
                            bool eos_overridden = false;
                            if (is_eos_or_eot(t_tok) && should_guard_premature_eos(as)) {
                                t_tok = resample_without_eos(row_base + i, as, as.rng);
                                eos_overridden = true;
                            }
                            const bool overridden = apply_think_budget(as, t_tok) || eos_overridden;
                            next_anchor = t_tok;
                            if (!safe_send_tok(as.req_id, t_tok)) { cancel_req = true; break; }
                            as.completion_tokens++;
                            as.counts[t_tok]++;
                            if (is_stop_tok_sp(t_tok, as.sp) ||
                                static_cast<int>(as.completion_tokens) >= as.sp.max_new) {
                                done_req = true;
                                break;
                            }
                            if (!overridden && t_tok == s_blk[i + 1]) {
                                accepted_draft++;
                            } else {
                                break;
                            }
                        }
                    } else {
                        for (int i = 0; i < B - 1; ++i) {
                            if (all_topk64_fast) {
                                const int off = (row_base + i) * 64;
                                build_target_top_probs_from_topk64(h_topk64_ids + off, h_topk64_vals + off, as.sp, top_probs);
                            } else {
                                float* row = h_logits.data() + static_cast<size_t>(row_base + i) * cfg.vocab_size;
                                build_target_top_probs(row, as.sp, as.counts, top_probs);
                            }
                            auto [accepted, t_tok] = verify_draft_token_exact(top_probs, s_blk[i + 1], as.rng);
                            bool eos_overridden = false;
                            if (is_eos_or_eot(t_tok) && should_guard_premature_eos(as)) {
                                t_tok = resample_without_eos(row_base + i, as, as.rng);
                                eos_overridden = true;
                            }
                            if (apply_think_budget(as, t_tok) || eos_overridden) {
                                accepted = false;
                            }
                            next_anchor = t_tok;
                            if (!safe_send_tok(as.req_id, t_tok)) { cancel_req = true; break; }
                            as.completion_tokens++;
                            as.counts[t_tok]++;
                            if (is_stop_tok_sp(t_tok, as.sp) ||
                                static_cast<int>(as.completion_tokens) >= as.sp.max_new) {
                                done_req = true;
                                break;
                            }
                            if (accepted) {
                                accepted_draft++;
                            } else {
                                break;
                            }
                        }
                    }

                    int committed = accepted_draft + 1;
                    if (!done_req && !cancel_req && accepted_draft == B - 1) {
                        int32_t bonus = 0;
                        if (all_greedy) {
                            bonus = target_argmax[row_base + B - 1];
                        } else if (greedy_fast) {
                            if (all_topk64_fast) {
                                bonus = h_topk64_ids[(row_base + B - 1) * 64];
                            } else {
                                const float* row = h_logits.data() + static_cast<size_t>(row_base + B - 1) * cfg.vocab_size;
                                float best_v = row[0];
                                for (int v = 1; v < cfg.vocab_size; ++v) {
                                    if (row[v] > best_v) { best_v = row[v]; bonus = v; }
                                }
                            }
                        } else {
                            if (all_topk64_fast) {
                                const int off = (row_base + B - 1) * 64;
                                build_target_top_probs_from_topk64(h_topk64_ids + off, h_topk64_vals + off, as.sp, top_probs);
                            } else {
                                float* row = h_logits.data() + static_cast<size_t>(row_base + B - 1) * cfg.vocab_size;
                                build_target_top_probs(row, as.sp, as.counts, top_probs);
                            }
                            bonus = sample_from_probs(top_probs, as.rng);
                        }
                        if (is_eos_or_eot(bonus) && should_guard_premature_eos(as)) bonus = resample_without_eos(row_base + B - 1, as, as.rng);
                        apply_think_budget(as, bonus);
                        next_anchor = bonus;
                        if (!safe_send_tok(as.req_id, bonus)) {
                            cancel_req = true;
                        } else {
                            as.completion_tokens++;
                            as.counts[bonus]++;
                            if (is_stop_tok_sp(bonus, as.sp) ||
                                static_cast<int>(as.completion_tokens) >= as.sp.max_new) {
                                done_req = true;
                            }
                        }
                    }

                    for (int c = 0; c < committed; ++c) slot_cached_tokens[as.slot_id].push_back(s_blk[c]);
                    if (!cancel_req && !done_req) {
                        mat_slots[mat_n]  = as.slot_id;
                        mat_counts[mat_n] = committed;
                        mat_pos[mat_n]    = as.pos;
                        mat_offs[mat_n]   = row_base;
                        mat_n++;
                    }
                    as.dflash_steps++;
                    as.dflash_committed += static_cast<uint32_t>(committed);
                    sum_accepted_draft += accepted_draft;
                    as.pos += committed;
                    as.last_tok = next_anchor;
                    if (cancel_req || done_req) {
                        finish_slot(as, cancel_req);
                    } else {
                        next_active.push_back(std::move(as));
                    }
                }
                if (mat_n > 0) {
                    assistant.materialize_context_batch(mat_n, mat_slots, mat_counts, mat_pos, mat_offs, stream, &fp4_lt);
                }
                spec_cutoff.observe_spec(S, static_cast<float>(sum_accepted_draft) / static_cast<float>(S));
                active = std::move(next_active);
            } else {
                int B = static_cast<int>(active.size());
                b_slots.resize(B);
                b_toks.resize(B);
                b_pos.resize(B);
                for (int b = 0; b < B; ++b) {
                    if (active[b].pos + 1 > slot_global_cap[active[b].slot_id]) {
                        ensure_slot_kv(active[b].slot_id, active[b].pos + 1, active[b].pos);
                    }
                    b_slots[b] = active[b].slot_id;
                    b_toks[b]  = active[b].last_tok;
                    b_pos[b]   = active[b].pos;
                    active[b].dflash_primed = false;
                }
                forward_batched_decode(b_slots.data(), b_toks.data(), b_pos.data(), B);
                if (assistant.loaded) {
                    spec_cutoff.observe_ar(B);
                }

                std::vector<ActiveSlot> next_active;
                next_active.reserve(B);
                for (int b = 0; b < B; ++b) {
                    ActiveSlot& as = active[b];
                    int32_t tok = sample_from_row(b, as.sp, as.rng, as.counts);
                    if (is_eos_or_eot(tok) && should_guard_premature_eos(as)) tok = resample_without_eos(b, as, as.rng);
                    apply_think_budget(as, tok);
                    as.pos += 1;
                    as.counts[tok]++;
                    as.completion_tokens++;
                    slot_cached_tokens[as.slot_id].push_back(b_toks[b]);
                    as.last_tok = tok;

                    if (!send_slot_tok(as, b, tok)) {
                        finish_slot(as, true);
                        continue;
                    }
                    if (is_stop_tok_sp(tok, as.sp) ||
                        static_cast<int>(as.completion_tokens) >= as.sp.max_new ||
                        as.pos >= max_seq) {
                        finish_slot(as, false);
                        continue;
                    }
                    next_active.push_back(std::move(as));
                }
                active.swap(next_active);
            }
        }

        for (auto& as : active) finish_slot(as, true);
        client.close();
        if (reader.joinable()) reader.join();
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
    std::string vision_path;
    std::string serve_uds;
    std::string prompt_csv;
    int max_seq = 32768;
    int max_slots = 1;
    double kv_budget_gib = 0.0;
    glimmer::GlimmerEngine::KvMode kv_mode = glimmer::GlimmerEngine::KvMode::BF16;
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
        else if (a == "--temp")        sp.temperature = std::max(0.0f, std::stof(next_val()));
        else if (a == "--top-p")       sp.top_p       = std::stof(next_val());
        else if (a == "--top-k")       sp.top_k       = std::stoi(next_val());
        else if (a == "--seed")        sp.seed        = std::stoull(next_val());
        else if (a == "--max-slots")    max_slots      = std::stoi(next_val());
        else if (a == "--vision")      vision_path    = next_val();
        else if (a == "--kv-cache-dtype" || a == "--kv") {
            std::string kv_str = next_val();
            if (kv_str == "nvfp4" || kv_str == "NVFP4" || kv_str == "fp4" || kv_str == "FP4" || kv_str == "e2m1" || kv_str == "mixed") {
                kv_mode = glimmer::GlimmerEngine::KvMode::NVFP4_MIXED;
            } else if (kv_str == "fp8" || kv_str == "FP8" || kv_str == "e4m3" || kv_str == "fp8_e4m3") {
                kv_mode = glimmer::GlimmerEngine::KvMode::FP8;
            } else {
                kv_mode = glimmer::GlimmerEngine::KvMode::BF16;
            }
        } else if (a == "--kv-budget-gib") {
            kv_budget_gib = std::stod(next_val());
        } else if (a == "--mode" || a == "--dflash") {
            std::string ignored = next_val();
            std::fprintf(stderr, "[glimmer] warning: ignoring unsupported flag %s=%s\n", a.c_str(), ignored.c_str());
        } else if (a == "--ipc-batch") {
            std::fprintf(stderr, "[glimmer] warning: ignoring unsupported flag --ipc-batch\n");
        }
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: zako-glimmer --model <path.glfp4> [--assistant <path.glas>] [--max-seq N] [--serve-uds <sock> | --prompt-ids 1,2,3]\n");
        return 1;
    }

    glimmer::GlimmerEngine eng;
    eng.kv_budget_gib = kv_budget_gib;
    eng.load_model(model_path, assistant_path, max_seq, max_slots, vision_path, kv_mode);

    if (!serve_uds.empty()) {
        return eng.run_serve_uds(serve_uds);
    }
    return eng.run_cli(glimmer::parse_csv_i32(prompt_csv), sp);
}
