#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <thread>
#include <random>
#include <unordered_set>
#include <unordered_map>
#include <functional>
#include <sstream>
#include <string>
#include <vector>
#include <deque>
#include <climits>
#include <map>
#include <iostream>
#include <algorithm>
#include <stdexcept>
#include <fstream>
#include <unistd.h>
#include <poll.h>
#include "../include/zako_ipc_uds.hpp"
#include "../include/zako_think_guard.hpp"

#include "safetensors_mmap.hpp"
#include "json_lite.hpp"
#include "lamq_kernels_sm120.cuh"
#include "lamq_extra_kernels_sm120.cuh"
#include "lamq_fast_dense_sm120.cuh"
#include "lamq_moe_ptr_sm120.cuh"
#include "qwen4_ops_sm120.cuh"
#include "../include/gdn_state_quant.h"
#include "../include/shexp_rank1_lora.cuh"
#include "ple_embed_cpu.hpp"
#include "lamq_alloc_ledger.hpp"
#include "lamq_shared_kv_pool.hpp"
#include "lamq_dflash2_sm120.cuh"
#include "../core/engine_contracts.hpp"
#include "../include/expert_residency.hpp"
#include "../include/gpu_grammar_mask.cuh"

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

#include "zako_lamq_types.cuh"

// Single-CTA warp-reduced row logprobs + exact tie-broken top-K (k <= MAX_TOP_LOGPROBS).
// Avoids 993 KiB D2H logits copy; transfers only sizeof(TokLogprobEntry) (~168 B).
__global__ void zako_row_logprobs_kernel(
    const float* __restrict__ row_ptr,
    int vocab,
    int chosen,
    uint8_t k,
    zako_ipc::ZkipUdsClient::TokLogprobEntry* __restrict__ out
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_max[8];
    __shared__ double s_sum[8];
    __shared__ int s_idx[8];
    __shared__ float s_row_max;
    __shared__ double s_lse;
    __shared__ uint32_t s_top_i[zako_ipc::MAX_TOP_LOGPROBS];

    // Pass 1: row max
    float lmax = -1e30f;
    for (int i = tid; i < vocab; i += blockDim.x) {
        float v = row_ptr[i];
        if (v > lmax) lmax = v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(0xffffffffu, lmax, off);
        if (o > lmax) lmax = o;
    }
    if (lane == 0) s_max[wid] = lmax;
    __syncthreads();
    if (tid == 0) {
        float m = s_max[0];
        for (int w = 1; w < 8; ++w) if (s_max[w] > m) m = s_max[w];
        s_row_max = m;
    }
    __syncthreads();

    // Pass 2: double-precision sum_exp -> log_sum_exp
    const double rmax = static_cast<double>(s_row_max);
    double lsum = 0.0;
    for (int i = tid; i < vocab; i += blockDim.x) {
        lsum += exp(static_cast<double>(row_ptr[i]) - rmax);
    }
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_down_sync(0xffffffffu, lsum, off);
    }
    if (lane == 0) s_sum[wid] = lsum;
    __syncthreads();
    if (tid == 0) {
        double s = 0.0;
        for (int w = 0; w < 8; ++w) s += s_sum[w];
        s_lse = rmax + log(fmax(1e-30, s));
        out->logprob = static_cast<float>(static_cast<double>(row_ptr[chosen]) - s_lse);
        out->n_top = k;
    }
    __syncthreads();

    // Pass 3: exact top-K (k <= 20) over L2-hot row, smallest index wins ties (matches CPU insertion sort)
    for (uint8_t j = 0; j < k; ++j) {
        float bv = -1e30f;
        uint32_t bi = 0xffffffffu;
        for (int i = tid; i < vocab; i += blockDim.x) {
            bool skip = false;
            for (uint8_t p = 0; p < j; ++p) {
                if (static_cast<uint32_t>(i) == s_top_i[p]) { skip = true; break; }
            }
            if (skip) continue;
            float v = row_ptr[i];
            if (v > bv || (v == bv && static_cast<uint32_t>(i) < bi)) {
                bv = v;
                bi = static_cast<uint32_t>(i);
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, off);
            uint32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            s_max[wid] = bv;
            s_idx[wid] = static_cast<int>(bi);
        }
        __syncthreads();
        if (tid == 0) {
            float wv = s_max[0];
            uint32_t wi = static_cast<uint32_t>(s_idx[0]);
            for (int w = 1; w < 8; ++w) {
                float ov = s_max[w];
                uint32_t oi = static_cast<uint32_t>(s_idx[w]);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            s_top_i[j] = wi;
            out->top_ids[j] = wi;
            out->top_lps[j] = static_cast<float>(static_cast<double>(wv) - s_lse);
        }
        __syncthreads();
    }
}

// ============================================================================
// Main Engine Class
// ============================================================================
class BlackwellLAMQEngine {
public:
    static constexpr int H = 2048;
    static constexpr int C = 4;
    static constexpr int CH = 8192;
    static constexpr int I_MOE = 512;
    static constexpr int K_TOP = 8;
    static constexpr int VOCAB = 248320;
    static constexpr float EPS = 1e-6f;
    static constexpr int MAX_CHUNK = 128;
    int pf_chunk = 128;

    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;
    cudaStream_t stream2 = nullptr;
    cudaEvent_t ev1 = nullptr, ev2 = nullptr, ev_pf = nullptr, ev_pf_done = nullptr;
    cudaEvent_t dq_ev[2] = {nullptr, nullptr}, gm_ev[2] = {nullptr, nullptr};
    float* d_f32_a2 = nullptr;
    __nv_bfloat16* d_bf16_c2 = nullptr;
    __nv_bfloat16* d_bf16_d2 = nullptr;
    uint8_t* h_swap_c = nullptr;
    uint8_t* h_swap_s = nullptr;
    MoEGroupTask* d_moe_tasks = nullptr;
    int* d_moe_sorted_tk = nullptr;
    int* h_topk_pin = nullptr;
    int* h_sorted_pin = nullptr;
    MoEGroupTask* h_small_tasks_pin = nullptr;
    uint32_t* h_exp_counts_pin = nullptr;
    bool exp_counts_pin_primed = false;

    std::map<std::string, std::vector<float>> luts_cpu;
    std::map<std::string, float*> luts_gpu;
    float* d_lut_rtr3 = nullptr;
    float* d_lut_rtr4 = nullptr;

    PackedQwen4EmbedCPU embed_cpu;
    FlashPLENgramCPU ple_cpu;

    LayerGPU layers[40];
    GatedResidualGPU final_mixer;
    std::vector<LMHeadBucketGPU> lm_head;

    float* d_cos_tbl = nullptr; // [max_seq + 16, 64]
    float* d_sin_tbl = nullptr; // [max_seq + 16, 64]

    EngineCache cache;
    std::vector<EngineCache> slot_caches;
    zako_lamq_kv::SharedKvPagePool shared_kv_pool;

    void ensure_kv_pages_for_slot(int si, int start_pos, int end_pos) {
        if (si < 0 || si >= (int)slot_caches.size()) return;
        EngineCache& sc = slot_caches[si];
        if (!sc.d_vram_page_tbl) return;
        if (shared_kv_pool.ensure_range(si, start_pos, end_pos) > 0 && shared_kv_pool.consume_dirty(si)) {
            const auto& tbl = shared_kv_pool.page_tables[(size_t)si];
            CUDA_CHECK(cudaMemcpyAsync(sc.d_vram_page_tbl, tbl.data(),
                                       tbl.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        }
    }

    void release_kv_pages_for_slot(int si) {
        if (si < 0 || si >= (int)slot_caches.size()) return;
        EngineCache& sc = slot_caches[si];
        if (!sc.d_vram_page_tbl) return;
        if (shared_kv_pool.release_slot(si) > 0 && shared_kv_pool.consume_dirty(si)) {
            const auto& tbl = shared_kv_pool.page_tables[(size_t)si];
            CUDA_CHECK(cudaMemcpyAsync(sc.d_vram_page_tbl, tbl.data(),
                                       tbl.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        }
    }

    zako_ipc::ZkipUdsClient::TokLogprobEntry* d_logprob_out = nullptr;

    void compute_row_logprobs(int row, int chosen, uint8_t n_top, zako_ipc::ZkipUdsClient::TokLogprobEntry& out) {
        out.logprob = 0.0f;
        out.n_top = 0;
        if (!d_logits || chosen < 0 || chosen >= VOCAB) return;
        if (!d_logprob_out) {
            CUDA_CHECK(cudaMalloc(&d_logprob_out, sizeof(zako_ipc::ZkipUdsClient::TokLogprobEntry)));
        }
        const uint8_t k = n_top > zako_ipc::MAX_TOP_LOGPROBS ? zako_ipc::MAX_TOP_LOGPROBS : n_top;
        zako_row_logprobs_kernel<<<1, 256, 0, stream>>>(
            d_logits + (size_t)row * VOCAB, VOCAB, chosen, k, d_logprob_out);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(
            &out, d_logprob_out, sizeof(zako_ipc::ZkipUdsClient::TokLogprobEntry),
            cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    int max_slots = 1;
    int bound_slot = 0;

    void bind_slot(int s) {
        if (s < 0 || s >= (int)slot_caches.size()) return;
        if (s == bound_slot) return;
        if (bound_slot >= 0 && bound_slot < (int)slot_caches.size()) {
            slot_caches[bound_slot].seen_tokens = cache.seen_tokens;
            ple_cpu.get_ctx(slot_caches[bound_slot].ple_p0, slot_caches[bound_slot].ple_p1);
        }
        cache = slot_caches[s];
        ple_cpu.set_ctx(cache.ple_p0, cache.ple_p1);
        bound_slot = s;
    }

    void sync_bound_slot() {
        if (bound_slot >= 0 && bound_slot < (int)slot_caches.size()) {
            slot_caches[bound_slot].seen_tokens = cache.seen_tokens;
            ple_cpu.get_ctx(slot_caches[bound_slot].ple_p0, slot_caches[bound_slot].ple_p1);
            cache.ple_p0 = slot_caches[bound_slot].ple_p0;
            cache.ple_p1 = slot_caches[bound_slot].ple_p1;
        }
    }

    // Reusable scratch buffers (sized for MAX_CHUNK = 256)
    __nv_bfloat16* d_h = nullptr;          // [MAX_CHUNK, 8192]
    __nv_bfloat16* d_h_norm = nullptr;     // [MAX_CHUNK, 8192]
    __nv_bfloat16* d_x_emb = nullptr;      // [MAX_CHUNK, 2048]
    __nv_bfloat16* d_ple_emb = nullptr;    // [MAX_CHUNK, 2048]
    __nv_bfloat16* d_h_in = nullptr;       // [MAX_CHUNK, 2048]
    __nv_bfloat16* d_inj_raw = nullptr;    // [MAX_CHUNK, 4]
    __nv_bfloat16* d_inj = nullptr;        // [MAX_CHUNK, 4]
    __nv_bfloat16* d_mix_w = nullptr;      // [MAX_CHUNK, 256]
    __nv_bfloat16* d_sub_out = nullptr;    // [MAX_CHUNK, 2048]
    float* d_f32_a = nullptr;              // [MAX_CHUNK, 8192]
    float* d_f32_b = nullptr;              // [MAX_CHUNK, 8192]
    float* d_f32_c = nullptr;              // [MAX_CHUNK, 4096]
    __nv_bfloat16* d_bf16_a = nullptr;     // [MAX_CHUNK, 8192]
    __nv_bfloat16* d_bf16_b = nullptr;     // [MAX_CHUNK, 8192]
    __nv_bfloat16* d_bf16_c = nullptr;     // [MAX_CHUNK, 4096]
    __nv_bfloat16* d_bf16_d = nullptr;     // [MAX_CHUNK, 4096]
    __nv_bfloat16* d_w_dequant = nullptr;  // [8192, 8192] -> 128 MB? No, max dense is 8192x2048 = 32 MB!
    // MoE scratch (micro-sliced at 64 tokens for prefill, 1 for decode)
    int* d_topk_idx = nullptr;             // [MAX_CHUNK, 8]
    float* d_topk_w = nullptr;             // [MAX_CHUNK, 8]
    float* d_sh_gate = nullptr;            // [MAX_CHUNK]
    float* d_moe_gu = nullptr;             // [64 * 8, 1024]
    float* d_moe_gu_rot = nullptr;         // [64 * 8, 1024]
    __nv_bfloat16* d_moe_mid = nullptr;    // [64 * 8, 512]
    float* d_moe_mid_rot = nullptr;        // [64 * 8, 512]
    float* d_moe_dn = nullptr;             // [64 * 8, 2048]
    float* d_moe_dn_rot = nullptr;         // [64 * 8, 2048]
    // QSA scratch
    float* d_qsa_scores = nullptr;         // [MAX_CHUNK, max_groups]
    int* d_qsa_top_g = nullptr;            // [MAX_CHUNK, 512]
    int* d_qsa_top_c = nullptr;            // [MAX_CHUNK]
    float* d_qsa_pm = nullptr;             // [MAX_CHUNK, 16, QSA_SPLITS]
    float* d_qsa_pl = nullptr;             // [MAX_CHUNK, 16, QSA_SPLITS]
    float* d_qsa_po = nullptr;             // [MAX_CHUNK, 16, QSA_SPLITS, 256]
    // LM head scratch
    float* d_logits = nullptr;             // [VOCAB]
    float* d_df_ctx_f32 = nullptr;         // [min(pf_chunk, 2048), H] (aliases d_logits when <=1940, 0 extra VRAM)
    float* d_lm_tmp = nullptr;             // [120000]
    float* d_arg_v = nullptr;              // [256]
    int* d_arg_i = nullptr;                // [256]
    int* d_out_tok = nullptr;              // [1]
    int* d_pos_t1 = nullptr;               // [1]
    uint32_t* d_exp_counts = nullptr;      // [40 * 256] (40 KB!)
    std::vector<uint8_t> swap_tmp_c;
    std::vector<uint8_t> swap_tmp_s;
    // Pinned host staging for T=1 decode
    uint16_t* h_x_emb_pin = nullptr;
    uint16_t* h_ple_emb_pin = nullptr;
    uint16_t* h_x_emb_alt = nullptr;
    uint16_t* h_ple_emb_alt = nullptr;
    int* h_pos_pin = nullptr;
    int* h_out_tok_pin = nullptr;
    float* h_logits_pin = nullptr;
    float* h_logits_spec_pin = nullptr; // [16 * VOCAB] for distribution-preserving speculative sampling
    float* d_scand_v = nullptr;         // [MAX_VERIFY_T, SAMPLE_CAND_CAP] GPU filtered logits
    int*   d_scand_i = nullptr;         // [MAX_VERIFY_T, SAMPLE_CAND_CAP] GPU filtered token IDs
    int*   d_scand_cnt = nullptr;       // [MAX_VERIFY_T] candidate counts (-1 on overflow)
    float*   d_topk64_stage1_v = nullptr; // [MAX_VERIFY_T, 64, 64] aliases d_w_dequant (0 extra VRAM)
    int32_t* d_topk64_stage1_i = nullptr; // [MAX_VERIFY_T, 64, 64] aliases d_w_dequant (0 extra VRAM)
    float* h_scand_v_pin = nullptr;
    int*   h_scand_i_pin = nullptr;
    int*   h_scand_cnt_pin = nullptr;

    // Lazy GPU-side JSON/grammar constrained Top-64 state (+0 B VRAM/RAM on normal requests)
    std::string loaded_model_dir;
    zako_grammar::GpuGrammarMaskBuffer grammar_mask_buf;
    zako_grammar::JsonGrammarMask grammar_mask;
    bool grammar_vocab_loaded = false;

    // APX Phase 1/3/4: Static precision dispatch plan + GPU Top-64 toggle
    bw_contract::HardwareProfile hw_profile;
    bw_contract::ApxPrecision apx_dense_prefill = bw_contract::ApxPrecision::NVFP4_E2M1;
    bw_contract::ApxPrecision apx_attn_prefill  = bw_contract::ApxPrecision::FP8_E4M3;
    bw_contract::ApxPrecision apx_moe_prefill   = bw_contract::ApxPrecision::NVFP4_E2M1;
    bw_contract::ApxPrecision apx_lm_prefill    = bw_contract::ApxPrecision::NVFP4_E2M1;
    bw_contract::ApxPrecision apx_kv_cache      = bw_contract::ApxPrecision::KV_FP8;
    bw_contract::ApxPrecision apx_dense_decode  = bw_contract::ApxPrecision::W4_GEMV;
    bool apx_force_bf16 = false;
    bool apx_force_w4   = false;
    bool apx_gpu_topk   = true;

    // CUDA Graph for T=1 decode
    cudaGraph_t decode_graph = nullptr;
    cudaGraphExec_t decode_graph_exec = nullptr;
    bool graph_ready = false;
    bool debug_norms = false;
    bool do_profile = false;

    // Wave 7: Lossless DFlash2 + HYBRID Speculative Decoding (T=8/16 CUDA-Graphed Verify)
    static constexpr int MAX_VERIFY_T = 16;
    static constexpr int MAX_COMMIT_GRAPH = 16;
    bool spec_enabled = false;
    DFlash2SM120 dflash;
    int df_verify_t_override = 0; // 0 = adaptive cost model; {4,8,12,16} = fixed verify width
    int gdn_idx_of[40];
    int* d_moe_exp_ids = nullptr;
    int* d_moe_exp_off = nullptr;
    int* d_moe_num_tasks = nullptr;
    __nv_bfloat16* d_ver_ple_gv_norm = nullptr;
    __nv_bfloat16* d_ver_gdn_qkv[30] = {};
    __nv_bfloat16* d_ver_gdn_conv[30] = {};
    __nv_bfloat16* d_ver_gdn_ab[30] = {};
    cudaGraphExec_t graph_ver_t4 = nullptr;
    cudaGraphExec_t graph_ver_t8 = nullptr;
    cudaGraphExec_t graph_ver_t12 = nullptr;
    cudaGraphExec_t graph_ver_t16 = nullptr;
    cudaGraphExec_t graph_ver_t32 = nullptr;
    cudaGraphExec_t graph_ver_t64 = nullptr;
    cudaGraphExec_t graph_ver_t128 = nullptr;
    cudaGraphExec_t graph_df_draft = nullptr;
    cudaGraphExec_t graph_df_draft_t4 = nullptr;
    cudaGraphExec_t graph_df_draft_n4 = nullptr;
    cudaGraphExec_t graph_ver_t4_logits = nullptr;
    cudaGraphExec_t graph_ver_t8_logits = nullptr;
    cudaGraphExec_t graph_ver_t4_topk32 = nullptr;
    cudaGraphExec_t graph_ver_t8_topk32 = nullptr;
    bool spec_sample_graphs_ready = false;
    cudaGraphExec_t graph_commit[MAX_COMMIT_GRAPH] = {};

    // P1: Predictive MoE residency profile (40 layers x 256 experts activation frequencies)
    bool has_routing_profile = false;
    uint32_t routing_profile[40][256] = {};
    float exp_ewma[40][256] = {};
    float spec_verified_ewma[40][256] = {};
    bool ewma_initialized = false;
    bool preserve_exp_counts = false;
    bool disable_adapt = false;
    float last_post_swap_miss_rate = -1.0f;
    float last_live_miss_rate = -1.0f;
    uint64_t joint_miss_samples = 0;

    // Persistent pinned staging buffers for GDN Q8 prefix-cache restore (avoids per-restore cudaMallocHost)
    float* gdn_restore_stage[2] = {nullptr, nullptr};
    cudaEvent_t gdn_restore_ev[2] = {nullptr, nullptr};

    zako_lora::ShExpRank1Lora shexp_lora;

    ~BlackwellLAMQEngine() {
        shexp_lora.release();
        for (int b = 0; b < 2; ++b) {
            if (gdn_restore_ev[b]) { cudaEventDestroy(gdn_restore_ev[b]); gdn_restore_ev[b] = nullptr; }
            if (gdn_restore_stage[b]) { cudaFreeHost(gdn_restore_stage[b]); gdn_restore_stage[b] = nullptr; }
        }
        if (lamq_alloc_ledger().vram_allocs > 0) {
            if (joint_miss_samples > 0) {
                fprintf(stderr, "[JOINT_SCHED shutdown] miss_samples=%llu last_post_swap_miss=%.3f last_live_miss=%.3f\n",
                        (unsigned long long)joint_miss_samples, last_post_swap_miss_rate, last_live_miss_rate);
            }
            lamq_alloc_ledger().print_summary("shutdown");
        }
    }

    // Multi-slot LRU cross-request two-tier prefix cache (0 VRAM, host RAM bounded by ZAKO_PREFIX_CACHE_MB)
    struct PrefixCache {
        bool valid = false;
        bool is_base = false;
        int prefix_len = 0;
        uint64_t last_used = 0;
        size_t est_bytes = 0;
        std::vector<int64_t> tokens;
        int64_t ple_p1 = 0, ple_p2 = 0;
        std::vector<uint16_t> ple_conv;
        std::vector<uint16_t> gdn_conv[40];
        bool gdn_rec_q8_mode = true;
        std::vector<int8_t> gdn_rec_q8[40];
        std::vector<float> gdn_rec_sc[40];
        std::vector<float> gdn_rec_fp32[40];
        std::vector<int8_t> k_q8[10][2], v_q8[10][2];
        std::vector<__half> k_sc[10][2], v_sc[10][2];
        std::vector<__nv_bfloat16> qsa_k_raw[10], qsa_k_cmp[10];
        bool has_df = false;
        int df_ctx_len = 0;
        std::vector<uint16_t> df_k[DF_NUM_LAYERS], df_v[DF_NUM_LAYERS];
    };
    std::vector<PrefixCache> prefix_cache_pool;
    uint64_t prefix_cache_lru_clock = 0;
    bool prefix_cache_enabled = true;
    int prefix_cache_hits = 0;
    uint32_t last_cached_tokens = 0;

    // Opt-in M4 DFlash2 training data dump (--dump-dflash-train <path>); nullptr = zero overhead
    FILE* dump_dflash_fp = nullptr;
    std::vector<uint16_t> dump_taps_host;


    #include "zako_lamq_loader.cuh"
    #include "zako_lamq_dense_lmhead.cuh"
    #include "zako_lamq_forward.cuh"
    #include "zako_lamq_sampling_cache.cuh"
    #include "zako_lamq_spec_decode.cuh"
};

// ============================================================================
// CLI Entrypoint
// ============================================================================
int main(int argc, char** argv) {
    std::string model_dir = "models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB";
    std::string prompt_ids_str = "9707";
    int max_tokens = 32;
    int max_seq = 4096;
    int kv_mode = 1; // 1=q8_0, 3=fp4
    bool keep_l0_k = false;
    double vram_target_mib = 12280.0;
    double gu_ratio = 0.60;
    int adapt_min_cnt = 1;
    int adapt_max_swaps = 16;
    int adapt_mode = 0; // 0: s==16||48, 1: s==16 only, 2: s==24 only, 3: off
    double pace_ms = 0.0;
    bool use_graph = true;
    bool daemon_mode = false;
    bool serve_stdin = false;
    std::string ipc_uds_path = "";
    bool self_test_rollback = false;
    bool debug_norms = false;
    bool do_profile = false;
    std::string dflash_path = "";
    std::string lora_path;
    float lora_scale = 1.0f;
    std::string spec_mode = "nospec";
    int df_verify_t_cli = 0;
    std::string dump_dflash_train_path = "";
    std::string dump_embed_head_dir = "";
    std::string routing_profile_path;
    std::string save_routing_profile_path;
    std::string dump_cme_trace_path;
    bool no_prefix_cache = false;
    int max_slots = 1;
    int host_kv_cap_mib = 0;
    bool structured_flag = false;
    std::string residency_policy_arg = "";
    bool residency_policy_explicit = false;
    if (const char* env_rp = std::getenv("ZAKO_RESIDENCY_POLICY"); env_rp && env_rp[0] != '\0') {
        residency_policy_arg = env_rp;
        residency_policy_explicit = true;
    }
    BlackwellLAMQEngine::SamplingParams default_sp;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--prompt-ids" && i + 1 < argc) prompt_ids_str = argv[++i];
        else if (a == "--prompt-file" && i + 1 < argc) {
            std::ifstream pf(argv[++i]);
            if (!pf) { fprintf(stderr, "Failed to open prompt file: %s\n", argv[i]); return 1; }
            prompt_ids_str.assign((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
        }
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
        else if (a == "--max-seq" && i + 1 < argc) max_seq = std::stoi(argv[++i]);
        else if ((a == "--kv" || a == "--kv-mode") && i + 1 < argc) {
            std::string kv_arg = argv[++i];
            if (kv_arg == "q8_0" || kv_arg == "int8") {
                kv_mode = 1;
            } else if (kv_arg == "fp4" || kv_arg == "nvfp4" || kv_arg == "e2m1") {
                kv_mode = 3;
            } else {
                fprintf(stderr, "[FATAL] Unsupported --kv mode '%s' for zako-lamq14 (supported: q8_0, int8, fp4, nvfp4, e2m1).\n", kv_arg.c_str());
                return 1;
            }
        }
        else if (a == "--keep-l0-k" || a == "--keep-l0-keys") keep_l0_k = true;
        else if (a == "--vram-target-mib" && i + 1 < argc) vram_target_mib = std::stod(argv[++i]);
        else if (a == "--gu-ratio" && i + 1 < argc) gu_ratio = std::stod(argv[++i]);
        else if (a == "--adapt-min-cnt" && i + 1 < argc) adapt_min_cnt = std::stoi(argv[++i]);
        else if (a == "--adapt-max-swaps" && i + 1 < argc) adapt_max_swaps = std::stoi(argv[++i]);
        else if (a == "--adapt-mode" && i + 1 < argc) adapt_mode = std::stoi(argv[++i]);
        else if (a == "--pace-ms" && i + 1 < argc) pace_ms = std::stod(argv[++i]);
        else if (a == "--temperature" && i + 1 < argc) default_sp.temperature = std::stof(argv[++i]);
        else if (a == "--think-temp" && i + 1 < argc) default_sp.think_temperature = std::stof(argv[++i]);
        else if (a == "--in-think" && i + 1 < argc) default_sp.start_in_think = std::stoi(argv[++i]);
        else if ((a == "--think-budget" || a == "--thinking-token-budget") && i + 1 < argc) default_sp.thinking_token_budget = std::max(0, std::stoi(argv[++i]));
        else if (a == "--top-p" && i + 1 < argc) default_sp.top_p = std::stof(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) default_sp.top_k = std::stoi(argv[++i]);
        else if (a == "--min-p" && i + 1 < argc) default_sp.min_p = std::stof(argv[++i]);
        else if (a == "--presence-penalty" && i + 1 < argc) default_sp.presence_penalty = std::stof(argv[++i]);
        else if (a == "--frequency-penalty" && i + 1 < argc) default_sp.frequency_penalty = std::stof(argv[++i]);
        else if (a == "--repetition-penalty" && i + 1 < argc) default_sp.repetition_penalty = std::stof(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) default_sp.seed = std::stoull(argv[++i]);
        else if (a == "--stop-on-eos") default_sp.stop_on_eos = true;
        else if (a == "--ignore-eos") default_sp.stop_on_eos = false;
        else if (a == "--no-graph") use_graph = false;
        else if (a == "--daemon") { daemon_mode = true; default_sp.stop_on_eos = true; }
        else if (a == "--serve-stdin") serve_stdin = true;
        else if (a == "--ipc-uds" && i + 1 < argc) ipc_uds_path = argv[++i];
        else if (a == "--self-test-rollback") self_test_rollback = true;
        else if (a == "--debug-norms") debug_norms = true;
        else if (a == "--profile") do_profile = true;
        else if (a == "--dflash" && i + 1 < argc) dflash_path = argv[++i];
        else if (a == "--lora" && i + 1 < argc) lora_path = argv[++i];
        else if (a == "--lora-scale" && i + 1 < argc) lora_scale = std::stof(argv[++i]);
        else if (a == "--dump-dflash-train" && i + 1 < argc) dump_dflash_train_path = argv[++i];
        else if (a == "--dump-embed-head" && i + 1 < argc) dump_embed_head_dir = argv[++i];
        else if (a == "--spec-mode" && i + 1 < argc) spec_mode = argv[++i];
        else if (a == "--df-verify-t" && i + 1 < argc) {
            int vt = std::stoi(argv[++i]);
            if (vt == 0 || vt == 4 || vt == 8 || vt == 12 || vt == 16) {
                df_verify_t_cli = vt;
            } else {
                fprintf(stderr, "[FATAL] Unsupported --df-verify-t %d (supported: 0, 4, 8, 12, 16).\n", vt);
                return 1;
            }
        }
        else if (a == "--routing-profile" && i + 1 < argc) routing_profile_path = argv[++i];
        else if (a == "--save-routing-profile" && i + 1 < argc) save_routing_profile_path = argv[++i];
        else if (a == "--dump-cme-trace" && i + 1 < argc) dump_cme_trace_path = argv[++i];
        else if (a == "--no-prefix-cache") no_prefix_cache = true;
        else if (a == "--max-slots" && i + 1 < argc) max_slots = std::stoi(argv[++i]);
        else if (a == "--host-kv-cap-mib" && i + 1 < argc) host_kv_cap_mib = std::stoi(argv[++i]);
        else if (a == "--structured") structured_flag = true;
        else if (a == "--residency-policy" && i + 1 < argc) { residency_policy_arg = argv[++i]; residency_policy_explicit = true; }
    }
    if ((spec_mode == "dflash2" || spec_mode == "hybrid") && dflash_path.empty()) {
        dflash_path = "models/DFlash2/dflash2_q4.q4iq";
    }

    auto is_eos = [](int t) { return t == 248046 || t == 248044 || t == 151645 || t == 151643; };

    if (!dump_embed_head_dir.empty()) {
        std::map<std::string, std::vector<float>> luts_cpu;
        SafetensorsFile lut_st;
        lut_st.open(model_dir + "/luts.safetensors");
        for (const char* nm : {"lm4", "lm5", "lm6", "lm8", "rtr1", "rtr2", "rtr3", "rtr4"}) {
            if (lut_st.has(nm)) {
                auto& ti = lut_st.get(nm);
                std::vector<float> v(ti.nbytes / sizeof(float));
                std::memcpy(v.data(), lut_st.tensor_ptr(nm), ti.nbytes);
                luts_cpu[nm] = std::move(v);
            }
        }
        // 1. Dump embed_tokens.bf16 [248320, 2048]
        {
            PackedQwen4EmbedCPU emb;
            emb.open(model_dir, luts_cpu);
            std::string ep = dump_embed_head_dir + "/embed_tokens.bf16";
            FILE* f = fopen(ep.c_str(), "wb");
            if (!f) { fprintf(stderr, "[ERROR] Cannot write %s\n", ep.c_str()); return 1; }
            const int V = 248320, D = 2048, B = 4096;
            std::vector<int64_t> ids(B);
            std::vector<uint16_t> buf((size_t)B * D);
            for (int r0 = 0; r0 < V; r0 += B) {
                int cur = std::min(B, V - r0);
                for (int i = 0; i < cur; ++i) ids[i] = r0 + i;
                emb.lookup_bf16(ids.data(), cur, buf.data());
                fwrite(buf.data(), 2, (size_t)cur * D, f);
            }
            fclose(f);
            fprintf(stderr, "[dump-embed-head] Wrote %s\n", ep.c_str());
        }
        // 2. Dump lm_head.bf16 [248320, 2048]
        {
            auto hmeta = JsonParser::parse_file(model_dir + "/head_meta.json");
            int V = hmeta["shape"][0].as_int();
            int D = hmeta["shape"][1].as_int();
            SafetensorsFile hst;
            hst.open(model_dir + "/head_packed.safetensors");
            std::vector<uint16_t> out((size_t)V * D, 0);
            std::vector<float> tmp(D);
            for (auto& bm : hmeta["buckets"].arr) {
                int kb = bm["bucket"].as_int();
                std::string fmt_s = bm["fmt"].as_str();
                int rows = bm["rows"].as_int();
                std::string p = "b" + std::to_string(kb) + ".";
                const int32_t* row_ids = reinterpret_cast<const int32_t*>(hst.tensor_ptr(p + "rows"));
                if (fmt_s == "fp16") {
                    auto& ti = hst.get(p + "dense");
                    const uint16_t* dense = reinterpret_cast<const uint16_t*>(hst.tensor_ptr(p + "dense"));
                    bool is_bf16 = (ti.dtype == "BF16");
                    for (int loc = 0; loc < rows; ++loc) {
                        uint16_t* dst = out.data() + (size_t)row_ids[loc] * D;
                        const uint16_t* src_r = dense + (size_t)loc * D;
                        if (is_bf16) std::memcpy(dst, src_r, D * 2);
                        else for (int c = 0; c < D; ++c) dst[c] = f32_to_bf16_cpu(fp16_to_f32_cpu(src_r[c]));
                    }
                } else {
                    auto& ci = hst.get(p + "codes");
                    const uint8_t* codes = reinterpret_cast<const uint8_t*>(hst.tensor_ptr(p + "codes"));
                    size_t rcb = ci.nbytes / (size_t)ci.shape[0];
                    const uint16_t* scales = reinterpret_cast<const uint16_t*>(hst.tensor_ptr(p + "scales"));
                    const int8_t* s_in = reinterpret_cast<const int8_t*>(hst.tensor_ptr(p + "s_in"));
                    const float* lut = hst.has(p + "lut")
                        ? reinterpret_cast<const float*>(hst.tensor_ptr(p + "lut"))
                        : luts_cpu.at(fmt_s).data();
                    for (int loc = 0; loc < rows; ++loc) {
                        float sc = fp16_to_f32_cpu(scales[loc]);
                        decode_row_cpu(fmt_s, codes + (size_t)loc * rcb, sc, lut, s_in, tmp.data(), D);
                        uint16_t* dst = out.data() + (size_t)row_ids[loc] * D;
                        for (int c = 0; c < D; ++c) dst[c] = f32_to_bf16_cpu(tmp[c]);
                    }
                }
            }
            std::string hp = dump_embed_head_dir + "/lm_head.bf16";
            FILE* f = fopen(hp.c_str(), "wb");
            if (!f) { fprintf(stderr, "[ERROR] Cannot write %s\n", hp.c_str()); return 1; }
            fwrite(out.data(), 2, (size_t)V * D, f);
            fclose(f);
            fprintf(stderr, "[dump-embed-head] Wrote %s\n", hp.c_str());
        }
        return 0;
    }

    BlackwellLAMQEngine eng;
    eng.debug_norms = debug_norms;
    eng.prefix_cache_enabled = !no_prefix_cache;
    if (routing_profile_path.empty()) {
        std::string cand1 = model_dir + "/routing_profile.bin";
        std::string cand2 = "profiles/lamq14_routing.bin";
        if (FILE* f = fopen(cand1.c_str(), "rb")) { fclose(f); routing_profile_path = cand1; }
        else if (FILE* f = fopen(cand2.c_str(), "rb")) { fclose(f); routing_profile_path = cand2; }
    }
    if (!routing_profile_path.empty()) {
        if (FILE* f = fopen(routing_profile_path.c_str(), "rb")) {
            size_t nr = fread(eng.routing_profile, sizeof(uint32_t), 40 * 256, f);
            fclose(f);
            if (nr == 40 * 256) {
                eng.has_routing_profile = true;
                fprintf(stderr, "[zako-lamq] Loaded predictive routing profile: %s\n", routing_profile_path.c_str());
            }
        }
    }
    eng.disable_adapt = (adapt_mode < 0);
    eng.preserve_exp_counts = !dump_cme_trace_path.empty();
    if (!lora_path.empty()) {
        if (!eng.shexp_lora.load(lora_path, lora_scale)) {
            fprintf(stderr, "[zako-lamq] Failed to load --lora %s\n", lora_path.c_str());
            return 1;
        }
    }
    eng.load(model_dir, max_seq, vram_target_mib, gu_ratio, dflash_path,
             (max_slots == 1) && ((spec_mode != "nospec") || serve_stdin || !ipc_uds_path.empty() || self_test_rollback),
             kv_mode, max_slots, host_kv_cap_mib, keep_l0_k);
    eng.df_verify_t_override = df_verify_t_cli;
    if (keep_l0_k) {
        fprintf(stderr, "[zako-lamq] KeepL0 enabled: FullAttn layer 0 K in BF16 (512 B/head/tok), V & layers 1..9 in %s\n",
                kv_mode == 3 ? "fp4" : "q8_0");
    }
    bw_contract::ExpertResidencyManager residency_mgr;
    {
        bool policy_ok = true;
        auto req_pol = bw_contract::parse_residency_policy(residency_policy_arg.c_str(), &policy_ok);
        if (residency_policy_explicit && !policy_ok) {
            fprintf(stderr, "[zako-lamq][residency] Unknown policy '%s'; safely falling back to static\n",
                    residency_policy_arg.c_str());
        }
        bw_contract::GpuProperties gprops{};
        bw_contract::HardwareCapabilityPlan hplan{};
        if (bw_contract::query_cuda_gpu_properties(0, gprops)) {
            hplan = bw_contract::build_hardware_capability_plan(gprops);
        }
        auto rcfg = bw_contract::ResidencyConfig::from_hardware_plan(hplan, req_pol);
        residency_mgr.init(rcfg);
        size_t free_b = 0, total_b = 0;
        uint64_t obs_vram = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b >= free_b) {
            obs_vram = static_cast<uint64_t>(total_b - free_b);
        }
        residency_mgr.sample_external_memory(obs_vram);
        if (residency_mgr.active_policy() == bw_contract::ResidencyPolicy::STATIC_ROUTING_RANKED &&
            (residency_policy_explicit || residency_mgr.fallback_triggered())) {
            adapt_mode = 3; // Safe static fallback when static requested or memory caps approached
        }
        if (residency_policy_explicit || std::getenv("ZAKO_RESIDENCY_TELEMETRY")) {
            fprintf(stderr, "[RESIDENCY] %s\n", residency_mgr.to_json().c_str());
        }
    }
    if (!dump_dflash_train_path.empty()) eng.open_dflash_dump(dump_dflash_train_path);
    eng.preserve_exp_counts = !save_routing_profile_path.empty();

    auto parse_i64_csv = [](const std::string& csv) {
        std::vector<int64_t> res;
        size_t pos = 0;
        while (pos < csv.size()) {
            size_t c = csv.find(',', pos);
            if (c == std::string::npos) c = csv.size();
            if (c > pos) res.push_back(std::stoll(csv.substr(pos, c - pos)));
            pos = c + 1;
        }
        return res;
    };

    if (self_test_rollback) {
        std::vector<int64_t> pids = parse_i64_csv(prompt_ids_str);
        bool ok = eng.self_test_rollback(pids);
        return ok ? 0 : 1;
    }

    if (!ipc_uds_path.empty()) {
        if (eng.spec_enabled && !eng.spec_graphs_ready) eng.capture_spec_graphs();
        if (use_graph && !eng.graph_ready) eng.capture_decode_graph();

        zako_ipc::ZkipUdsServer server;
        if (!server.listen_path(ipc_uds_path)) {
            fprintf(stderr, "[FATAL] Failed to bind --ipc-uds %s\n", ipc_uds_path.c_str());
            return 1;
        }
        fprintf(stderr, "[zako-lamq14] ZKIP v1 UDS listening: %s\n", ipc_uds_path.c_str());
        zako_ipc::ZkipUdsClient client;
        if (!server.accept_client(client)) {
            fprintf(stderr, "[FATAL] Failed to accept on --ipc-uds %s\n", ipc_uds_path.c_str());
            return 1;
        }
        const uint32_t caps = eng.dflash.enabled ? 1u : 0u;
        if (!client.send_ready(0, static_cast<uint32_t>(eng.max_slots), static_cast<uint32_t>(eng.cache.max_seq), caps)) {
            return 1;
        }

        if (eng.max_slots > 1) {
            struct IpcSlot {
                bool active = false;
                bool prefilling = false;
                int pf_wait_chunks = 0;
                BlackwellLAMQEngine::PrefillState pf;
                uint64_t req_id = 0;
                int n_gen = 0;
                int emitted = 0;
                int last_tok = -1;
                uint32_t cached_tokens = 0;
                double pf_tps = 0.0;
                std::chrono::steady_clock::time_point t_dec0;
                BlackwellLAMQEngine::SamplingParams sp;
                std::unordered_map<int, int> token_counts;
                std::mt19937_64 rng;
                std::vector<int> stop_ids;
                bool in_think = false;
                int think_tokens_generated = 0;
                bool has_grammar = false;
        bool want_logprobs = false;
        bool disable_lora = false;
        uint8_t top_logprobs = 0;
                zako_grammar::JsonGrammarMask grammar;
            };
            std::vector<IpcSlot> slots(eng.max_slots);
            auto finish_slot = [&](int si, bool cancelled) -> bool {
                IpcSlot& st = slots[si];
                const auto td1 = std::chrono::steady_clock::now();
                const double dec_s = std::chrono::duration<double>(td1 - st.t_dec0).count();
                const int dec_cnt = std::max(0, st.emitted - 1);
                const double dec_tps = (dec_cnt > 0) ? (static_cast<double>(dec_cnt) / std::max(1e-6, dec_s)) : 0.0;
                zako_ipc::ZkipDone done{};
                done.completion_tokens = static_cast<uint32_t>(st.emitted);
                done.cached_tokens     = st.cached_tokens;
                done.prefill_tps       = static_cast<float>(st.pf_tps);
                done.decode_tps        = static_cast<float>(dec_tps);
                done.avg_accept        = 1.0f;
                done.prefix_hit_ns     = 0u;
                done.vram_mib          = static_cast<float>(static_cast<double>(lamq_alloc_ledger().vram_peak_bytes) / (1024.0 * 1024.0));
                done.think_loop_cuts   = static_cast<uint32_t>(std::max(0, st.sp.think_loop_guard.loop_cuts));
                const uint32_t done_flags = cancelled ? zako_ipc::FLAG_CANCELLED : 0u;
                const bool ok = client.send_done(st.req_id, done_flags, done);
                eng.release_kv_pages_for_slot(si);
                st.active = false;
                st.prefilling = false;
                st.pf_wait_chunks = 0;
                st.pf = {};
                st.req_id = 0;
                st.token_counts.clear();
                st.stop_ids.clear();
                st.has_grammar = false;
                return ok;
            };

            struct PendingAdd {
                uint64_t req_id = 0;
                uint32_t hdr_flags = 0;
                zako_ipc::ZkipAddReq areq;
                std::vector<int64_t> pids;
            };
            std::deque<PendingAdd> pending_reqs;
            const int srpt_max_wait = []() {
                if (const char* env = std::getenv("ZAKO_LAMQ_SRPT_MAX_WAIT_CHUNKS")) {
                    int v = std::atoi(env);
                    if (v >= 0) return v;
                }
                return 4;
            }();
            zako_ipc::ZkipHeader hdr{};
            std::vector<uint8_t> payload;
            bool running = true;
            while (running) {
                int active_cnt = 0;
                int prefilling_cnt = 0;
                for (const auto& st : slots) {
                    if (st.active) ++active_cnt;
                    if (st.prefilling) ++prefilling_cnt;
                }

                // Drain all pending IPC frames (blocking only when completely idle)
                while (running) {
                    const int wait_ms = (active_cnt == 0 && prefilling_cnt == 0 && pending_reqs.empty()) ? -1 : 0;
                    if (!zako_ipc::poll_readable(client.fd(), wait_ms)) break;
                    if (!client.recv_frame(hdr, payload)) { running = false; break; }
                    const auto op = static_cast<zako_ipc::Opcode>(hdr.msg_type);
                    if (op == zako_ipc::Opcode::QUIT) { running = false; break; }
                    if (op == zako_ipc::Opcode::PING) {
                        if (!client.send_pong(hdr.req_id, payload.data(), static_cast<uint32_t>(payload.size()))) { running = false; break; }
                        continue;
                    }
                    if (op == zako_ipc::Opcode::CANCEL) {
                        bool found = false;
                        for (int si = 0; si < eng.max_slots; ++si) {
                            if ((slots[si].active || slots[si].prefilling) && slots[si].req_id == hdr.req_id) {
                                const bool was_active = slots[si].active;
                                const bool was_pf = slots[si].prefilling;
                                if (!finish_slot(si, true)) running = false;
                                if (was_active) --active_cnt;
                                if (was_pf) --prefilling_cnt;
                                found = true;
                                break;
                            }
                        }
                        if (!found) {
                            for (auto it = pending_reqs.begin(); it != pending_reqs.end(); ++it) {
                                if (it->req_id == hdr.req_id) {
                                    pending_reqs.erase(it);
                                    zako_ipc::ZkipDone dp{};
                                    if (!client.send_done(hdr.req_id, zako_ipc::FLAG_CANCELLED, dp)) running = false;
                                    break;
                                }
                            }
                        }
                        continue;
                    }
                    if (op != zako_ipc::Opcode::ADD) {
                        if (!client.send_err(hdr.req_id, 1u, "unsupported_opcode")) running = false;
                        continue;
                    }

                    zako_ipc::ZkipAddReq areq;
                    if (!zako_ipc::decode_add_payload(payload.data(), payload.size(), areq)) {
                        if (!client.send_err(hdr.req_id, 2u, "bad_add_payload")) running = false;
                        continue;
                    }
                    static constexpr int CONTEXT_SAFETY_MARGIN = 16;
                    const int max_prompt_len = std::max(1, eng.slot_caches[0].max_seq - CONTEXT_SAFETY_MARGIN);
                    if (areq.prompt_ids.empty() || static_cast<int>(areq.prompt_ids.size()) >= max_prompt_len) {
                        if (!client.send_err(hdr.req_id, 3u, "context_length_exceeded")) running = false;
                        continue;
                    }
                    if (std::any_of(areq.prompt_ids.begin(), areq.prompt_ids.end(),
                                    [](uint32_t id) { return id >= static_cast<uint32_t>(BlackwellLAMQEngine::VOCAB); })) {
                        if (!client.send_err(hdr.req_id, 3u, "invalid_prompt_token")) running = false;
                        continue;
                    }

                    PendingAdd pa;
                    pa.req_id = hdr.req_id;
                    pa.hdr_flags = hdr.flags;
                    pa.pids.reserve(areq.prompt_ids.size());
                    for (uint32_t id : areq.prompt_ids) pa.pids.push_back(static_cast<int64_t>(id));
                    pa.areq = std::move(areq);
                    pending_reqs.push_back(std::move(pa));
                }
                if (!running) break;

                // Admit queued requests into free slots in SRPT (shortest prompt first) order
                while (!pending_reqs.empty()) {
                    int free_si = -1;
                    for (int si = 0; si < eng.max_slots; ++si) {
                        if (!slots[si].active && !slots[si].prefilling) { free_si = si; break; }
                    }
                    if (free_si < 0) break;
                    size_t best_q = 0;
                    for (size_t qi = 1; qi < pending_reqs.size(); ++qi) {
                        if (pending_reqs[qi].pids.size() < pending_reqs[best_q].pids.size()) best_q = qi;
                    }
                    PendingAdd pa = std::move(pending_reqs[best_q]);
                    pending_reqs.erase(pending_reqs.begin() + static_cast<ptrdiff_t>(best_q));

                    IpcSlot& st = slots[free_si];
                    st.req_id = pa.req_id;
                    st.stop_ids.clear();
                    for (uint32_t id : pa.areq.stop_ids) st.stop_ids.push_back(static_cast<int>(id));
                    st.sp = default_sp;
                    st.sp.temperature        = zako_ipc::sanitize_f32(pa.areq.hdr.temperature, default_sp.temperature, 0.0f, 100.0f);
                    st.sp.think_temperature  = std::isfinite(pa.areq.hdr.think_temperature)
                        ? (pa.areq.hdr.think_temperature < 0.0f ? -1.0f : std::min(pa.areq.hdr.think_temperature, 100.0f))
                        : -1.0f;
                    st.sp.top_p              = zako_ipc::sanitize_f32(pa.areq.hdr.top_p, default_sp.top_p, 0.0f, 1.0f);
                    st.sp.top_k              = zako_ipc::clamp_u32_to_i32(pa.areq.hdr.top_k);
                    st.sp.min_p              = zako_ipc::sanitize_f32(pa.areq.hdr.min_p, default_sp.min_p, 0.0f, 1.0f);
                    st.sp.presence_penalty   = zako_ipc::sanitize_f32(pa.areq.hdr.presence_penalty, 0.0f, -10.0f, 10.0f);
                    st.sp.frequency_penalty  = zako_ipc::sanitize_f32(pa.areq.hdr.frequency_penalty, 0.0f, -10.0f, 10.0f);
                    st.sp.repetition_penalty = zako_ipc::sanitize_f32(pa.areq.hdr.repetition_penalty, 1.0f, 0.1f, 10.0f);
                    st.sp.seed               = pa.areq.hdr.seed;
                    st.sp.start_in_think     = (pa.hdr_flags & zako_ipc::FLAG_IN_THINK) ? 1 : -1;
                    st.sp.thinking_token_budget = zako_ipc::clamp_u32_to_i32(pa.areq.hdr.think_budget);
                    st.think_tokens_generated = 0;
                    st.sp.stop_on_eos        = !st.stop_ids.empty();
                    st.token_counts.clear();
                    st.rng.seed(st.sp.seed);
                    st.has_grammar = false;
                    if (pa.areq.hdr.grammar_mode != 0) {
                        if (!eng.ensure_grammar_ready()) {
                            if (!client.send_err(pa.req_id, 5u, "grammar_vocab_load_failed")) { running = false; break; }
                            st.req_id = 0;
                            continue;
                        }
                        const auto gmode = zako_grammar::grammar_mode_from_u8(pa.areq.hdr.grammar_mode);
                        std::vector<std::string> schema_keys_vec;
                        if (!pa.areq.schema_keys.empty()) {
                            size_t pos = 0;
                            while (pos < pa.areq.schema_keys.size()) {
                                size_t c = pa.areq.schema_keys.find(',', pos);
                                if (c == std::string::npos) c = pa.areq.schema_keys.size();
                                if (c > pos) schema_keys_vec.push_back(pa.areq.schema_keys.substr(pos, c - pos));
                                if (c == pa.areq.schema_keys.size()) break;
                                pos = c + 1;
                            }
                        }
                        st.grammar = eng.grammar_mask;
                        st.grammar.reset(gmode, schema_keys_vec);
                        st.has_grammar = true;
                    }

                    const int req_max_new = std::max(1, zako_ipc::clamp_u32_to_i32(pa.areq.hdr.max_new));
                    st.n_gen = std::max(1, std::min(req_max_new, eng.slot_caches[free_si].max_seq - static_cast<int>(pa.pids.size())));
                    st.in_think = st.sp.detect_in_think_from_prompt(pa.pids);
                    st.want_logprobs = (pa.hdr_flags & zako_ipc::FLAG_LOGPROBS) != 0;
                    st.disable_lora = (pa.hdr_flags & zako_ipc::FLAG_DISABLE_LORA) != 0;
                    st.top_logprobs = static_cast<uint8_t>(std::min<uint32_t>(pa.areq.hdr._pad0 & 0xFFu, zako_ipc::MAX_TOP_LOGPROBS));
                    st.pf = {};
                    st.pf.prompt_ids = std::move(pa.pids);
                    st.pf.total = static_cast<int>(st.pf.prompt_ids.size());
                    st.pf_wait_chunks = 0;
                    st.prefilling = true;
                    ++prefilling_cnt;
                }
                if (!running) break;

                // Execute ONE SRPT prefill chunk (shortest remaining prompt first, with anti-starvation)
                int best_pf = -1;
                bool best_starved = false;
                int best_rem = INT_MAX;
                for (int si = 0; si < eng.max_slots; ++si) {
                    if (!slots[si].prefilling) continue;
                    const bool i_starved = (slots[si].pf_wait_chunks >= srpt_max_wait);
                    const int i_rem = slots[si].pf.remaining_tokens();
                    if (best_pf < 0 ||
                        (i_starved && !best_starved) ||
                        (i_starved == best_starved && i_starved &&
                         (slots[si].pf_wait_chunks > slots[best_pf].pf_wait_chunks ||
                          (slots[si].pf_wait_chunks == slots[best_pf].pf_wait_chunks && i_rem < best_rem))) ||
                        (i_starved == best_starved && !i_starved && i_rem < best_rem)) {
                        best_pf = si;
                        best_starved = i_starved;
                        best_rem = i_rem;
                    }
                }
                if (best_pf >= 0) {
                    for (int si = 0; si < eng.max_slots; ++si) {
                        if (slots[si].prefilling) {
                            slots[si].pf_wait_chunks = (si == best_pf) ? 0 : (slots[si].pf_wait_chunks + 1);
                        }
                    }
                    IpcSlot& st = slots[best_pf];
                    eng.bind_slot(best_pf);
                    eng.shexp_lora.set_runtime_enabled(!st.disable_lora, eng.stream);
                    bool init_ok = true;
                    if (!st.pf.initialized) {
                        eng.ensure_kv_pages_for_slot(best_pf, 0, st.pf.total + 1);
                        std::vector<int64_t> tmp_pids = std::move(st.pf.prompt_ids);
                        if (!eng.prefill_begin_state(st.pf, std::move(tmp_pids))) {
                            init_ok = false;
                        } else {
                            st.cached_tokens = st.pf.cached_tokens;
                        }
                    }
                    int tok = -1;
                    zako_grammar::JsonGrammarMask* active_grammar = st.has_grammar ? &st.grammar : nullptr;
                    int rc = init_ok ? eng.prefill_step_chunk(st.pf, st.sp, st.token_counts, st.rng, active_grammar, tok) : -1;
                    eng.sync_bound_slot();
                    if (rc < 0) {
                        eng.release_kv_pages_for_slot(best_pf);
                        if (!client.send_err(st.req_id, 6u, "prefill_failed")) { running = false; break; }
                        st.prefilling = false;
                        st.pf_wait_chunks = 0;
                        st.pf = {};
                        st.req_id = 0;
                    } else if (rc == 1) {
                        const auto tp1 = std::chrono::steady_clock::now();
                        st.think_tokens_generated = 0;
                        {
                            int64_t tok64 = tok;
                            st.sp.apply_think_budget(st.in_think, st.think_tokens_generated, tok64);
                            tok = static_cast<int>(tok64);
                        }
                        if (active_grammar) active_grammar->advance(tok);
                        const double pf_s = std::chrono::duration<double>(tp1 - st.pf.t_pf_all0).count();
                        st.pf_tps = static_cast<double>(st.pf.total) / std::max(1e-6, pf_s);
                        st.emitted = 1;
                        st.last_tok = tok;
                        st.token_counts[tok]++;
                        st.t_dec0 = std::chrono::steady_clock::now();
                        st.prefilling = false;
                        st.pf_wait_chunks = 0;
                        st.pf = {};
                        st.active = true;

                        uint32_t tok_u32 = static_cast<uint32_t>(tok);
                        if (st.want_logprobs) {
                            zako_ipc::ZkipUdsClient::TokLogprobEntry lp_entry;
                            eng.compute_row_logprobs(0, tok, st.top_logprobs, lp_entry);
                            if (!client.send_tok_with_logprobs(st.req_id, 0u, &tok_u32, &lp_entry, 1u)) { running = false; break; }
                        } else {
                            if (!client.send_tok(st.req_id, 0u, &tok_u32, 1u)) { running = false; break; }
                        }
                        bool hit_stop = false;
                        for (int sid : st.stop_ids) if (tok == sid) { hit_stop = true; break; }
                        if (hit_stop || st.emitted >= st.n_gen || (st.has_grammar && st.grammar.is_done())) {
                            if (!finish_slot(best_pf, false)) { running = false; break; }
                        } else {
                            ++active_cnt;
                        }
                    }
                }
                if (!running) break;

                // Gather all active decoding slots and step in one batched forward pass
                std::vector<int> b_slots;
                std::vector<int64_t> b_toks;
                std::vector<const BlackwellLAMQEngine::SamplingParams*> b_sps;
                std::vector<const std::unordered_map<int, int>*> b_counts;
                std::vector<std::mt19937_64*> b_rngs;
                std::vector<bool> b_thinks;
                std::vector<zako_grammar::JsonGrammarMask*> b_grammars;
                for (int si = 0; si < eng.max_slots; ++si) {
                    if (!slots[si].active) continue;
                    b_slots.push_back(si);
                    b_toks.push_back(slots[si].last_tok);
                    b_sps.push_back(&slots[si].sp);
                    b_counts.push_back(&slots[si].token_counts);
                    b_rngs.push_back(&slots[si].rng);
                    b_thinks.push_back(slots[si].in_think);
                    b_grammars.push_back(slots[si].has_grammar ? &slots[si].grammar : nullptr);
                }
                if (b_slots.empty()) continue;

                bool b_lora_en[zako_lora::kMaxBatchSlots];
                const int n_lora = std::min((int)b_slots.size(), zako_lora::kMaxBatchSlots);
                for (int bi = 0; bi < n_lora; ++bi) b_lora_en[bi] = !slots[b_slots[bi]].disable_lora;
                eng.shexp_lora.set_batch_enabled(b_lora_en, n_lora, eng.stream);

                auto next_toks = eng.decode_batch_step(b_slots, b_toks, b_sps, b_counts, b_rngs, b_thinks, b_grammars);
                for (size_t bi = 0; bi < b_slots.size(); ++bi) {
                    const int si = b_slots[bi];
                    IpcSlot& st = slots[si];
                    int tok = next_toks[bi];
                    if (tok < 0) {
                        if (!finish_slot(si, false)) { running = false; break; }
                        continue;
                    }
                    {
                        int64_t tok64 = tok;
                        st.sp.apply_think_budget(st.in_think, st.think_tokens_generated, tok64);
                        tok = static_cast<int>(tok64);
                    }
                    if (st.has_grammar) st.grammar.advance(tok);
                    st.last_tok = tok;
                    st.emitted++;
                    st.token_counts[tok]++;
                    uint32_t tok_u32 = static_cast<uint32_t>(tok);
                    if (st.want_logprobs) {
                        zako_ipc::ZkipUdsClient::TokLogprobEntry lp_entry;
                        eng.compute_row_logprobs((int)bi, tok, st.top_logprobs, lp_entry);
                        if (!client.send_tok_with_logprobs(st.req_id, 0u, &tok_u32, &lp_entry, 1u)) { running = false; break; }
                    } else {
                        if (!client.send_tok(st.req_id, 0u, &tok_u32, 1u)) { running = false; break; }
                    }
                    bool hit_stop = false;
                    for (int sid : st.stop_ids) if (tok == sid) { hit_stop = true; break; }
                    if (hit_stop || st.emitted >= st.n_gen || (st.has_grammar && st.grammar.is_done())) {
                        if (!finish_slot(si, false)) { running = false; break; }
                    }
                }
            }
            return 0;
        }

        zako_ipc::ZkipHeader hdr{};
        std::vector<uint8_t> payload;
        while (client.recv_frame(hdr, payload)) {
            const auto op = static_cast<zako_ipc::Opcode>(hdr.msg_type);
            if (op == zako_ipc::Opcode::QUIT) break;
            if (op == zako_ipc::Opcode::PING) {
                if (!client.send_pong(hdr.req_id, payload.data(), static_cast<uint32_t>(payload.size()))) break;
                continue;
            }
            if (op == zako_ipc::Opcode::CANCEL) continue;
            if (op != zako_ipc::Opcode::ADD) {
                if (!client.send_err(hdr.req_id, 1u, "unsupported_opcode")) break;
                continue;
            }

            zako_ipc::ZkipAddReq areq;
            if (!zako_ipc::decode_add_payload(payload.data(), payload.size(), areq)) {
                if (!client.send_err(hdr.req_id, 2u, "bad_add_payload")) break;
                continue;
            }
            static constexpr int CONTEXT_SAFETY_MARGIN = 16;
            const int max_prompt_len = std::max(1, eng.cache.max_seq - CONTEXT_SAFETY_MARGIN);
            if (areq.prompt_ids.empty() || static_cast<int>(areq.prompt_ids.size()) >= max_prompt_len) {
                if (!client.send_err(hdr.req_id, 3u, "context_length_exceeded")) break;
                continue;
            }
            if (std::any_of(areq.prompt_ids.begin(), areq.prompt_ids.end(),
                            [](uint32_t id) { return id >= static_cast<uint32_t>(BlackwellLAMQEngine::VOCAB); })) {
                if (!client.send_err(hdr.req_id, 3u, "invalid_prompt_token")) break;
                continue;
            }

            std::vector<int64_t> pids;
            pids.reserve(areq.prompt_ids.size());
            for (uint32_t id : areq.prompt_ids) pids.push_back(static_cast<int64_t>(id));
            std::vector<int> stop_ids;
            stop_ids.reserve(areq.stop_ids.size());
            for (uint32_t id : areq.stop_ids) stop_ids.push_back(static_cast<int>(id));

            auto sp = default_sp;
            sp.temperature        = zako_ipc::sanitize_f32(areq.hdr.temperature, default_sp.temperature, 0.0f, 100.0f);
            sp.think_temperature  = std::isfinite(areq.hdr.think_temperature)
                ? (areq.hdr.think_temperature < 0.0f ? -1.0f : std::min(areq.hdr.think_temperature, 100.0f))
                : -1.0f;
            sp.top_p              = zako_ipc::sanitize_f32(areq.hdr.top_p, default_sp.top_p, 0.0f, 1.0f);
            sp.top_k              = zako_ipc::clamp_u32_to_i32(areq.hdr.top_k);
            sp.min_p              = zako_ipc::sanitize_f32(areq.hdr.min_p, default_sp.min_p, 0.0f, 1.0f);
            sp.presence_penalty   = zako_ipc::sanitize_f32(areq.hdr.presence_penalty, 0.0f, -10.0f, 10.0f);
            sp.frequency_penalty  = zako_ipc::sanitize_f32(areq.hdr.frequency_penalty, 0.0f, -10.0f, 10.0f);
            sp.repetition_penalty = zako_ipc::sanitize_f32(areq.hdr.repetition_penalty, 1.0f, 0.1f, 10.0f);
            sp.seed               = areq.hdr.seed;
            sp.start_in_think     = (hdr.flags & zako_ipc::FLAG_IN_THINK) ? 1 : -1;
            eng.shexp_lora.set_runtime_enabled((hdr.flags & zako_ipc::FLAG_DISABLE_LORA) == 0u, eng.stream);
            sp.thinking_token_budget = zako_ipc::clamp_u32_to_i32(areq.hdr.think_budget);
            sp.stop_on_eos        = !stop_ids.empty();

            std::string eff_mode = spec_mode;
            if (areq.hdr.mode_id == 1)      eff_mode = "nospec";
            else if (areq.hdr.mode_id == 2) eff_mode = "dflash2";
            else if (areq.hdr.mode_id == 3) eff_mode = "lookup";
            else if (areq.hdr.mode_id == 4) eff_mode = "hybrid";
            if (eff_mode == "dflash2" && !eng.dflash.enabled) {
                if (!client.send_err(hdr.req_id, 4u, "dflash_not_loaded")) break;
                continue;
            }

            zako_grammar::JsonGrammarMask* active_grammar = nullptr;
            if (areq.hdr.grammar_mode != 0) {
                if (!eng.ensure_grammar_ready()) {
                    if (!client.send_err(hdr.req_id, 5u, "grammar_vocab_load_failed")) break;
                    continue;
                }
                const auto gmode = zako_grammar::grammar_mode_from_u8(areq.hdr.grammar_mode);
                std::vector<std::string> schema_keys_vec;
                if (!areq.schema_keys.empty()) {
                    size_t pos = 0;
                    while (pos < areq.schema_keys.size()) {
                        size_t c = areq.schema_keys.find(',', pos);
                        if (c == std::string::npos) c = areq.schema_keys.size();
                        if (c > pos) schema_keys_vec.push_back(areq.schema_keys.substr(pos, c - pos));
                        if (c == areq.schema_keys.size()) break;
                        pos = c + 1;
                    }
                }
                eng.grammar_mask.reset(gmode, schema_keys_vec);
                active_grammar = &eng.grammar_mask;
                eff_mode = "nospec";
            }

            const int req_max_new = std::max(1, static_cast<int>(areq.hdr.max_new));
            const int n_gen = std::max(1, std::min(req_max_new, eng.cache.max_seq - static_cast<int>(pids.size())));
            std::unordered_map<int, int> token_counts;
            std::mt19937_64 rng(sp.seed);

            auto tp0 = std::chrono::steady_clock::now();
            int tok = eng.prefill(pids, sp, token_counts, rng, active_grammar);
            eng.adapt_hot_experts(20, 1, 0.20f, 1.05f);
            auto tp1 = std::chrono::steady_clock::now();
            if (tok < 0) {
                if (!client.send_err(hdr.req_id, 6u, "prefill_failed")) break;
                continue;
            }
            bool in_think = sp.detect_in_think_from_prompt(pids);
            int think_tokens_generated = 0;
            {
                int64_t tok64 = tok;
                sp.apply_think_budget(in_think, think_tokens_generated, tok64);
                tok = static_cast<int>(tok64);
            }
            if (active_grammar) active_grammar->advance(tok);
            const double pf_s = std::chrono::duration<double>(tp1 - tp0).count();
            const double pf_tps = static_cast<double>(pids.size()) / std::max(1e-6, pf_s);

            std::vector<int> out;
            out.reserve(n_gen);
            out.push_back(tok);
            token_counts[tok]++;
            uint32_t tok_u32 = static_cast<uint32_t>(tok);
            if (!client.send_tok(hdr.req_id, 0u, &tok_u32, 1u)) break;

            auto is_stop_id = [&](int t) {
                for (int sid : stop_ids) if (t == sid) return true;
                return false;
            };

            bool cancelled = false;
            bool quit_during_gen = false;
            bool send_ok = true;
            auto check_ipc_cancel = [&]() -> bool {
                if (!send_ok) {
                    cancelled = true;
                    quit_during_gen = true;
                    return true;
                }
                while (zako_ipc::poll_readable(client.fd(), 0)) {
                    zako_ipc::ZkipHeader chdr{};
                    std::vector<uint8_t> cpay;
                    if (!client.recv_frame(chdr, cpay)) {
                        cancelled = true;
                        quit_during_gen = true;
                        return true;
                    }
                    const auto cop = static_cast<zako_ipc::Opcode>(chdr.msg_type);
                    if (cop == zako_ipc::Opcode::PING) {
                        client.send_pong(chdr.req_id, cpay.data(), static_cast<uint32_t>(cpay.size()));
                    } else if (cop == zako_ipc::Opcode::CANCEL && (chdr.req_id == hdr.req_id || chdr.req_id == 0)) {
                        cancelled = true;
                        return true;
                    } else if (cop == zako_ipc::Opcode::QUIT) {
                        cancelled = true;
                        quit_during_gen = true;
                        return true;
                    }
                }
                return false;
            };

            auto td0 = std::chrono::steady_clock::now();
            double avg_acc = 1.0;
            if (!is_stop_id(tok) && !(active_grammar && active_grammar->is_done()) && n_gen > 1) {
                if (eff_mode != "nospec") {
                    BlackwellLAMQEngine::SpecStats sst;
                    std::vector<uint32_t> batch_u32;
                    auto on_toks = [&](const int* toks, int cnt) {
                        if (cnt <= 0 || !send_ok) return;
                        batch_u32.resize(static_cast<size_t>(cnt));
                        for (int i = 0; i < cnt; ++i) batch_u32[static_cast<size_t>(i)] = static_cast<uint32_t>(toks[i]);
                        if (!client.send_tok(hdr.req_id, 0u, batch_u32.data(), static_cast<uint16_t>(cnt))) {
                            send_ok = false;
                            cancelled = true;
                            quit_during_gen = true;
                        }
                    };
                    eng.run_spec_decode(pids, tok, n_gen, eff_mode, sp, token_counts, rng, stop_ids, out, sst, on_toks, structured_flag, check_ipc_cancel);
                    avg_acc = static_cast<double>(sst.total_emitted) / std::max(1, sst.steps);
                } else {
                    for (int s = 1; s < n_gen; ++s) {
                        if (check_ipc_cancel()) break;
                        tok = eng.decode_step(tok, sp, token_counts, rng, use_graph, in_think, active_grammar);
                        if (tok < 0) break;
                        {
                            int64_t tok64 = tok;
                            sp.apply_think_budget(in_think, think_tokens_generated, tok64);
                            tok = static_cast<int>(tok64);
                        }
                        if (active_grammar) active_grammar->advance(tok);
                        out.push_back(tok);
                        token_counts[tok]++;
                        tok_u32 = static_cast<uint32_t>(tok);
                        if (!client.send_tok(hdr.req_id, 0u, &tok_u32, 1u)) {
                            quit_during_gen = true;
                            break;
                        }
                        if (is_stop_id(tok) || (active_grammar && active_grammar->is_done())) break;
                    }
                }
            }
            auto td1 = std::chrono::steady_clock::now();
            const double dec_s = std::chrono::duration<double>(td1 - td0).count();
            const int dec_cnt = std::max(0, static_cast<int>(out.size()) - 1);
            const double dec_tps = (dec_cnt > 0) ? (static_cast<double>(dec_cnt) / std::max(1e-6, dec_s)) : 0.0;

            zako_ipc::ZkipDone done{};
            done.completion_tokens = static_cast<uint32_t>(out.size());
            done.cached_tokens     = eng.last_cached_tokens;
            done.prefill_tps       = static_cast<float>(pf_tps);
            done.decode_tps        = static_cast<float>(dec_tps);
            done.avg_accept        = static_cast<float>(avg_acc);
            done.prefix_hit_ns     = 0u;
            done.vram_mib          = static_cast<float>(static_cast<double>(lamq_alloc_ledger().vram_peak_bytes) / (1024.0 * 1024.0));
            done.think_loop_cuts   = static_cast<uint32_t>(std::max(0, sp.think_loop_guard.loop_cuts));
            const uint32_t done_flags = cancelled ? zako_ipc::FLAG_CANCELLED : 0u;
            if (!client.send_done(hdr.req_id, done_flags, done) || quit_during_gen) break;
        }
        return 0;
    }

    if (serve_stdin) {
        if (eng.spec_enabled && !eng.spec_graphs_ready) eng.capture_spec_graphs();
        if (use_graph && !eng.graph_ready) eng.capture_decode_graph();
        printf("READY\n");
        fflush(stdout);

        bw_contract::ServeSamplingParams serve_defaults{};
        serve_defaults.temperature        = default_sp.temperature;
        serve_defaults.think_temperature  = default_sp.think_temperature;
        serve_defaults.top_p              = default_sp.top_p;
        serve_defaults.top_k              = default_sp.top_k;
        serve_defaults.min_p              = default_sp.min_p;
        serve_defaults.presence_penalty   = default_sp.presence_penalty;
        serve_defaults.frequency_penalty  = default_sp.frequency_penalty;
        serve_defaults.repetition_penalty = default_sp.repetition_penalty;
        serve_defaults.seed               = default_sp.seed;
        serve_defaults.structured         = structured_flag;
        serve_defaults.start_in_think     = default_sp.start_in_think;
        serve_defaults.think_start_id     = default_sp.think_start_id;
        serve_defaults.think_end_id       = default_sp.think_end_id;

        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            if (line == "CANCEL" || line == "CANCEL\r") continue;

            bw_contract::ServeRequest sreq;
            bw_contract::ServeParseError perr = bw_contract::parse_serve_stdin_line(line, sreq, serve_defaults);
            if (perr != bw_contract::ServeParseError::OK) {
                printf("ERR %s\n", bw_contract::serve_parse_error_name(perr));
                fflush(stdout);
                continue;
            }
            if (sreq.kind == bw_contract::ServeCommandKind::EMPTY) continue;
            if (sreq.kind == bw_contract::ServeCommandKind::QUIT) break;
            if (sreq.kind == bw_contract::ServeCommandKind::PING) {
                if (sreq.ping_payload.empty()) printf("PONG\n");
                else printf("PONG %s\n", sreq.ping_payload.c_str());
                fflush(stdout);
                continue;
            }
            if (sreq.kind == bw_contract::ServeCommandKind::FREEZE_RESIDENCY) {
                eng.disable_adapt = sreq.freeze_residency;
                printf("OK\n");
                fflush(stdout);
                continue;
            }

            const std::vector<int64_t>& pids = sreq.prompt_ids;
            const int req_max_new = sreq.max_new;
            static constexpr int CONTEXT_SAFETY_MARGIN = 16;
            int max_prompt_len = std::max(1, eng.cache.max_seq - CONTEXT_SAFETY_MARGIN);
            if (pids.empty() || (int)pids.size() >= max_prompt_len) {
                printf("ERR context_length_exceeded prompt_len=%zu max_seq=%d safety_margin=%d\n",
                       pids.size(), eng.cache.max_seq, CONTEXT_SAFETY_MARGIN);
                fflush(stdout);
                continue;
            }
            if (std::any_of(pids.begin(), pids.end(),
                            [](int64_t id) { return id < 0 || id >= static_cast<int64_t>(BlackwellLAMQEngine::VOCAB); })) {
                printf("ERR invalid_prompt_token\n");
                fflush(stdout);
                continue;
            }
            std::vector<int> stop_ids;
            if (!sreq.use_default_stops) {
                stop_ids.reserve(sreq.stop_ids.size());
                for (int64_t v : sreq.stop_ids) stop_ids.push_back((int)v);
            }
            auto sp = default_sp;
            sp.temperature        = sreq.sampling.temperature;
            sp.think_temperature  = sreq.sampling.think_temperature;
            sp.top_p              = sreq.sampling.top_p;
            sp.top_k              = sreq.sampling.top_k;
            sp.min_p              = sreq.sampling.min_p;
            sp.presence_penalty   = sreq.sampling.presence_penalty;
            sp.frequency_penalty  = sreq.sampling.frequency_penalty;
            sp.repetition_penalty = sreq.sampling.repetition_penalty;
            sp.seed               = sreq.sampling.seed;
            sp.start_in_think     = sreq.sampling.start_in_think;
            sp.stop_on_eos        = !stop_ids.empty();
            const bool req_structured = sreq.sampling.structured;

            std::string eff_mode = (sreq.mode == "auto" || sreq.mode == "default") ? spec_mode : sreq.mode;
            if (eff_mode == "dflash") eff_mode = "dflash2";
            if (eff_mode != "nospec" && eff_mode != "dflash2" && eff_mode != "lookup" && eff_mode != "hybrid") {
                printf("ERR unsupported_spec_mode %s\n", eff_mode.c_str());
                fflush(stdout);
                continue;
            }
            if ((eff_mode == "dflash2") && !eng.dflash.enabled) {
                printf("ERR dflash_not_loaded\n");
                fflush(stdout);
                continue;
            }

            const zako_grammar::GrammarMode gmode =
                zako_grammar::parse_grammar_mode_str(sreq.sampling.grammar_mode);
            zako_grammar::JsonGrammarMask* active_grammar = nullptr;
            if (gmode != zako_grammar::GrammarMode::NONE) {
                if (!eng.ensure_grammar_ready()) {
                    printf("ERR grammar_vocab_load_failed\n");
                    fflush(stdout);
                    continue;
                }
                eng.grammar_mask.reset(gmode, sreq.sampling.schema_keys);
                active_grammar = &eng.grammar_mask;
                // Constrained decoding runs token-by-token through GPU-side Top-64 masking
                eff_mode = "nospec";
            }

            std::unordered_map<int, int> token_counts;
            std::mt19937_64 rng(sp.seed);
            int n_gen = std::max(1, std::min(req_max_new, eng.cache.max_seq - (int)pids.size()));
            auto tp0 = std::chrono::steady_clock::now();
            int tok = eng.prefill(pids, sp, token_counts, rng, active_grammar);
            auto tp1 = std::chrono::steady_clock::now();
            if (tok < 0) {
                printf("ERR prefill_failed\n");
                fflush(stdout);
                continue;
            }
            if (active_grammar) active_grammar->advance(tok);
            double pf_s = std::chrono::duration<double>(tp1 - tp0).count();
            double pf_tps = (double)pids.size() / std::max(1e-6, pf_s);
            std::vector<int> out;
            out.reserve(n_gen);
            out.push_back(tok);
            token_counts[tok]++;
            printf("T %d\n", tok);
            fflush(stdout);
            eng.adapt_hot_experts(20, 1, 0.20f, 1.05f);

            auto is_stop_id = [&](int t) {
                for (int sid : stop_ids) if (t == sid) return true;
                return false;
            };

            auto check_stdin_cancel = [&]() -> bool {
                struct pollfd pfd;
                pfd.fd = STDIN_FILENO;
                pfd.events = POLLIN;
                pfd.revents = 0;
                if (std::cin.rdbuf()->in_avail() > 0 || (poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN))) {
                    int ch = std::cin.peek();
                    if (ch == 'C') {
                        std::string cline;
                        std::getline(std::cin, cline);
                        if (cline == "CANCEL" || cline == "CANCEL\r") return true;
                    }
                }
                return false;
            };
            auto td0 = std::chrono::steady_clock::now();
            double avg_acc = 1.0;
            if (!is_stop_id(tok) && !(active_grammar && active_grammar->is_done()) && n_gen > 1) {
                if (eff_mode != "nospec") {
                    BlackwellLAMQEngine::SpecStats sst;
                    auto on_toks = [&](const int* toks, int cnt) {
                        printf("T ");
                        for (int i = 0; i < cnt; ++i) printf("%s%d", (i ? "," : ""), toks[i]);
                        printf("\n");
                        fflush(stdout);
                    };
                    eng.run_spec_decode(pids, tok, n_gen, eff_mode, sp, token_counts, rng, stop_ids, out, sst, on_toks, req_structured, check_stdin_cancel);
                    avg_acc = (double)sst.total_emitted / std::max(1, sst.steps);
                } else {
                    bool in_think = sp.detect_in_think_from_prompt(pids);
                    sp.update_think_state(in_think, tok);
                    for (int s = 1; s < n_gen; ++s) {
                        if (check_stdin_cancel()) break;
                        tok = eng.decode_step(tok, sp, token_counts, rng, use_graph, in_think, active_grammar);
                        if (tok < 0) break;
                        if (active_grammar) active_grammar->advance(tok);
                        sp.update_think_state(in_think, tok);
                        out.push_back(tok);
                        token_counts[tok]++;
                        printf("T %d\n", tok);
                        fflush(stdout);
                        if (is_stop_id(tok) || (active_grammar && active_grammar->is_done())) break;
                    }
                }
            }
            auto td1 = std::chrono::steady_clock::now();
            double dec_s = std::chrono::duration<double>(td1 - td0).count();
            int dec_cnt = std::max(0, (int)out.size() - 1);
            double dec_tps = (dec_cnt > 0) ? ((double)dec_cnt / std::max(1e-6, dec_s)) : 0.0;
            printf("DONE %zu %.2f %.2f %.3f vram_mib=%.1f cached_tokens=%u\n", out.size(), pf_tps, dec_tps, avg_acc, static_cast<double>(lamq_alloc_ledger().vram_peak_bytes) / (1024.0 * 1024.0), eng.last_cached_tokens);
            fflush(stdout);
        }
        return 0;
    }

    auto run_one = [&](const std::vector<int64_t>& pids, int n_gen, double p_ms, const BlackwellLAMQEngine::SamplingParams& sp) {
        static constexpr int CONTEXT_SAFETY_MARGIN = 16;
        int max_prompt_len = std::max(1, eng.cache.max_seq - CONTEXT_SAFETY_MARGIN);
        if (pids.empty() || (int)pids.size() >= max_prompt_len) {
            fprintf(stderr, "[FATAL] Context overflow: prompt_len=%zu >= max_seq-%d (%d)\n",
                    pids.size(), CONTEXT_SAFETY_MARGIN, max_prompt_len);
            std::exit(1);
        }
        std::unordered_map<int, int> token_counts;
        std::mt19937_64 rng(sp.seed);

        auto tp0 = std::chrono::steady_clock::now();
        int tok = eng.prefill(pids, sp, token_counts, rng);
        if (!eng.disable_adapt) eng.adapt_hot_experts(16);
        auto tp1 = std::chrono::steady_clock::now();
        if (tok < 0) std::exit(1);
        double prefill_s = std::chrono::duration<double>(tp1 - tp0).count();
        std::vector<int> out;
        out.reserve(n_gen);
        out.push_back(tok);
        token_counts[tok]++;

        if (do_profile) eng.profile_t1();
        bool use_spec = (spec_mode != "nospec");
        if (use_spec) {
            if (!eng.spec_graphs_ready) eng.capture_spec_graphs();
            if (use_graph && !eng.graph_ready) eng.capture_decode_graph();
        } else {
            if (use_graph && !eng.graph_ready) eng.capture_decode_graph();
        }
        double adapt_s = 0.0;
        auto td0 = std::chrono::steady_clock::now();
        auto tb0 = std::chrono::steady_clock::now();
        int actual_steps = 0;
        if (use_spec) {
            BlackwellLAMQEngine::SpecStats sst;
            std::vector<int> empty_stops;
            eng.run_spec_decode(pids, tok, n_gen, spec_mode, sp, token_counts, rng, empty_stops, out, sst, nullptr, structured_flag);
            adapt_s += sst.adapt_ms / 1000.0;
            actual_steps = (int)out.size() - 1;
            fprintf(stderr, "[SPEC %s%s] steps=%d emitted=%d avg_accept=%.3f (lookup=%d dflash=%d ar=%d) | draft=%.2fms emb=%.2fms ver=%.2fms com=%.2fms ar=%.2fms\n",
                    spec_mode.c_str(), sp.is_greedy_unpenalized() ? "" : "+sampled",
                    sst.steps, sst.total_emitted,
                    (double)sst.total_emitted / std::max(1, sst.steps),
                    sst.lookup_hits, sst.dflash_steps, sst.ar_steps,
                    sst.draft_ms / std::max(1, sst.steps),
                    sst.emb_ms / std::max(1, sst.steps),
                    sst.verify_ms / std::max(1, sst.steps),
                    sst.commit_ms / std::max(1, sst.steps),
                    sst.ar_ms / std::max(1, sst.ar_steps));
        } else if (!(sp.stop_on_eos && is_eos(tok))) {
            bool in_think = sp.detect_in_think_from_prompt(pids);
            sp.update_think_state(in_think, tok);
            for (int s = 1; s < n_gen; ++s) {
                tok = eng.decode_step(tok, sp, token_counts, rng, use_graph, in_think);
                if (tok < 0) break;
                sp.update_think_state(in_think, tok);
                out.push_back(tok);
                token_counts[tok]++;
                actual_steps++;
                if (sp.stop_on_eos && is_eos(tok)) break;
                if (s % 32 == 0) {
                    auto tb1 = std::chrono::steady_clock::now();
                    double ms = std::chrono::duration<double>(tb1 - tb0).count() * 1000.0 / 32.0;
                    fprintf(stderr, "[BUCKET s=%3d] %.2f ms/tok (%.2f tok/s)\n", s, ms, 1000.0 / ms);
                    tb0 = tb1;
                }
                bool do_adapt = (adapt_mode == 0 && (s == 16 || s == 48)) ||
                                (adapt_mode == 1 && s == 16) ||
                                (adapt_mode == 2 && s == 24);
                if (do_adapt) {
                    auto ta0 = std::chrono::steady_clock::now();
                    int sw = eng.adapt_hot_experts(adapt_max_swaps, (uint32_t)adapt_min_cnt);
                    auto ta1 = std::chrono::steady_clock::now();
                    adapt_s += std::chrono::duration<double>(ta1 - ta0).count();
                    fprintf(stderr, "[ADAPT s=%d] swapped=%d in %.1f ms\n", s, sw, std::chrono::duration<double>(ta1 - ta0).count() * 1000.0);
                }
                if (p_ms > 0.0) {
                    std::this_thread::sleep_for(std::chrono::microseconds((int)(p_ms * 1000.0)));
                }
            }
        }
        auto td1 = std::chrono::steady_clock::now();
        eng.print_moe_hit_stats("end");
        if (!dump_cme_trace_path.empty()) eng.dump_cme_trace(dump_cme_trace_path);
        fprintf(stderr, "[SPLIT] emb=%.3fms ple=%.3fms gpu=%.3fms (steps=%d)\n", eng.acc_emb_s*1000.0/std::max(1,eng.acc_steps), eng.acc_ple_s*1000.0/std::max(1,eng.acc_steps), eng.acc_gpu_s*1000.0/std::max(1,eng.acc_steps), eng.acc_steps);
        double decode_s = std::chrono::duration<double>(td1 - td0).count();
        fprintf(stderr, "[DECODE] total=%.3fs adapt=%.3fs pure=%.3fs (pure_tps=%.2f)\n",
                decode_s, adapt_s, decode_s - adapt_s,
                (double)actual_steps / std::max(1e-6, decode_s - adapt_s));
        double prefill_tps = (double)pids.size() / std::max(1e-6, prefill_s);
        double decode_tps = (actual_steps > 0) ? ((double)actual_steps / std::max(1e-6, decode_s)) : 0.0;

        printf("{\"prompt_len\":%zu,\"gen_len\":%zu,\"prefill_s\":%.4f,\"prefill_tps\":%.2f,\"decode_s\":%.4f,\"decode_tps\":%.2f,\"vram_mib\":%.1f,\"rss_gib\":%.2f,\"tokens\":[",
               pids.size(), out.size(), prefill_s, prefill_tps, decode_s, decode_tps, get_vram_used_mib(), get_rss_gib());
        for (size_t i = 0; i < out.size(); ++i) {
            printf("%s%d", (i ? "," : ""), out[i]);
        }
        printf("]}\n");
        fflush(stdout);
    };

    if (daemon_mode) {
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            auto req = JsonParser::parse(line);
            std::vector<int64_t> pids;
            const auto& id_arr = req.has("ids") ? req["ids"].arr : req["prompt_ids"].arr;
            for (auto& x : id_arr) pids.push_back(x.as_i64());
            int n_gen = req.has("max_tokens") ? req["max_tokens"].as_int() : max_tokens;
            double p_ms = req.has("pace_ms") ? req["pace_ms"].as_double() : pace_ms;
            auto sp = default_sp;
            if (req.has("temperature")) sp.temperature = (float)req["temperature"].as_double();
            if (req.has("think_temperature")) sp.think_temperature = (float)req["think_temperature"].as_double();
            if (req.has("in_think")) sp.start_in_think = req["in_think"].as_int();
            if (req.has("top_p")) sp.top_p = (float)req["top_p"].as_double();
            if (req.has("top_k")) sp.top_k = req["top_k"].as_int();
            if (req.has("min_p")) sp.min_p = (float)req["min_p"].as_double();
            if (req.has("presence_penalty")) sp.presence_penalty = (float)req["presence_penalty"].as_double();
            if (req.has("frequency_penalty")) sp.frequency_penalty = (float)req["frequency_penalty"].as_double();
            if (req.has("repetition_penalty")) sp.repetition_penalty = (float)req["repetition_penalty"].as_double();
            if (req.has("seed")) sp.seed = (uint64_t)req["seed"].as_i64();
            if (req.has("stop_on_eos")) sp.stop_on_eos = (req["stop_on_eos"].as_int() != 0);
            run_one(pids, n_gen, p_ms, sp);
        }
    } else {
        std::vector<int64_t> pids = parse_i64_csv(prompt_ids_str);
        run_one(pids, max_tokens, pace_ms, default_sp);
    }
    if (!save_routing_profile_path.empty()) {
        uint32_t counts[40][256];
        CUDA_CHECK(cudaMemcpy(counts, eng.d_exp_counts, sizeof(counts), cudaMemcpyDeviceToHost));
        if (FILE* f = fopen(save_routing_profile_path.c_str(), "wb")) {
            fwrite(counts, sizeof(uint32_t), 40 * 256, f);
            fclose(f);
            fprintf(stderr, "[zako-lamq] Saved routing profile (%s)\n", save_routing_profile_path.c_str());
        }
    }
    return 0;
}
