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
#include <map>
#include <sstream>
#include <iostream>
#include <algorithm>
#include <stdexcept>
#include <fstream>
#include <unistd.h>
#include <poll.h>

#include "safetensors_mmap.hpp"
#include "json_lite.hpp"
#include "lamq_kernels_sm120.cuh"
#include "lamq_extra_kernels_sm120.cuh"
#include "lamq_fast_dense_sm120.cuh"
#include "lamq_moe_ptr_sm120.cuh"
#include "qwen4_ops_sm120.cuh"
#include "ple_embed_cpu.hpp"
#include "lamq_alloc_ledger.hpp"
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

static constexpr int SAMPLE_CAND_CAP = 2048;

__global__ void qwen4_topk32_init_sm120_kernel(
    float* __restrict__ top_v,
    int* __restrict__ top_i,
    int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < T * 32) {
        top_v[idx] = -1e30f;
        top_i[idx] = 0;
    }
}

// Exact Fused L2-hot Tile Top-32 Update directly from cuBLAS [cm, T] tile (zero d_logits scatter!)
// Grid: (T), Block: (256)
__global__ void qwen4_logits_tile_topk32_update_sm120_kernel(
    const float* __restrict__ d_tile, // [cm, T] col-major
    const int* __restrict__ d_rows,   // [cm] vocab row IDs
    int cm,
    float* __restrict__ top_v,        // [T, 32] sorted descending
    int* __restrict__ top_i           // [T, 32]
) {
    int s = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const float* col = d_tile + (size_t)s * cm;

    __shared__ float s_top_v[32];
    __shared__ int   s_top_i[32];
    __shared__ float s_cand_v[2048];
    __shared__ int   s_cand_i[2048];
    __shared__ int   s_cnt;
    __shared__ int   s_done;
    __shared__ float s_wv[8];
    __shared__ int   s_wi[8];
    __shared__ int   s_wp[8];

    if (tid < 32) {
        s_top_v[tid] = top_v[s * 32 + tid];
        s_top_i[tid] = top_i[s * 32 + tid];
    }
    __syncthreads();

    for (int base = 0; base < cm; base += 2048) {
        int c_len = (cm - base < 2048) ? (cm - base) : 2048;
        int c_len_pad = (c_len + 255) & ~255;
        if (tid == 0) s_cnt = 0;
        __syncthreads();

        float thresh = s_top_v[31];
        for (int r = tid; r < c_len_pad; r += 256) {
            float v = (r < c_len) ? col[base + r] : -1e30f;
            bool pass = (r < c_len) && (v > thresh || (v == thresh && thresh > -1e29f));
            uint32_t mask = __ballot_sync(0xffffffffu, pass);
            if (mask) {
                int warp_base = 0;
                if (lane == 0) warp_base = atomicAdd(&s_cnt, __popc(mask));
                warp_base = __shfl_sync(0xffffffffu, warp_base, 0);
                if (pass) {
                    int p = warp_base + __popc(mask & ((1u << lane) - 1u));
                    s_cand_v[p] = v;
                    s_cand_i[p] = d_rows[base + r];
                }
            }
        }
        __syncthreads();

        int cnt = s_cnt;
        if (cnt > 0) {
            if (cnt <= 48) {
                if (tid == 0) {
                    for (int j = 0; j < cnt; ++j) {
                        float v = s_cand_v[j];
                        int id = s_cand_i[j];
                        if (v > s_top_v[31] || (v == s_top_v[31] && id < s_top_i[31])) {
                            int k = 31;
                            while (k > 0 && (v > s_top_v[k - 1] || (v == s_top_v[k - 1] && id < s_top_i[k - 1]))) {
                                s_top_v[k] = s_top_v[k - 1];
                                s_top_i[k] = s_top_i[k - 1];
                                --k;
                            }
                            s_top_v[k] = v;
                            s_top_i[k] = id;
                        }
                    }
                }
                __syncthreads();
            } else {
                if (tid == 0) s_done = 0;
                int n_pass = (cnt < 32) ? cnt : 32;
                for (int p = 0; p < n_pass; ++p) {
                    float bv = -1e30f;
                    int bi = 0x7fffffff;
                    int bp = -1;
                    for (int j = tid; j < cnt; j += 256) {
                        float v = s_cand_v[j];
                        int id = s_cand_i[j];
                        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; bp = j; }
                    }
                    #pragma unroll
                    for (int st = 16; st > 0; st >>= 1) {
                        float ov = __shfl_down_sync(0xffffffffu, bv, st);
                        int oi = __shfl_down_sync(0xffffffffu, bi, st);
                        int op = __shfl_down_sync(0xffffffffu, bp, st);
                        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
                    }
                    if (lane == 0) {
                        s_wv[wid] = bv;
                        s_wi[wid] = bi;
                        s_wp[wid] = bp;
                    }
                    __syncthreads();
                    if (wid == 0) {
                        float wv = (lane < 8) ? s_wv[lane] : -1e30f;
                        int wi = (lane < 8) ? s_wi[lane] : 0x7fffffff;
                        int wp = (lane < 8) ? s_wp[lane] : -1;
                        #pragma unroll
                        for (int st = 4; st > 0; st >>= 1) {
                            float ov = __shfl_down_sync(0xffffffffu, wv, st);
                            int oi = __shfl_down_sync(0xffffffffu, wi, st);
                            int op = __shfl_down_sync(0xffffffffu, wp, st);
                            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; wp = op; }
                        }
                        if (lane == 0) {
                            if (wp >= 0 && (wv > s_top_v[31] || (wv == s_top_v[31] && wi < s_top_i[31]))) {
                                int k = 31;
                                while (k > 0 && (wv > s_top_v[k - 1] || (wv == s_top_v[k - 1] && wi < s_top_i[k - 1]))) {
                                    s_top_v[k] = s_top_v[k - 1];
                                    s_top_i[k] = s_top_i[k - 1];
                                    --k;
                                }
                                s_top_v[k] = wv;
                                s_top_i[k] = wi;
                                s_cand_v[wp] = -1e30f;
                                s_cand_i[wp] = 0x7fffffff;
                            } else {
                                s_done = 1;
                            }
                        }
                    }
                    __syncthreads();
                    if (s_done) break;
                }
            }
        }
    }

    if (tid < 32) {
        top_v[s * 32 + tid] = s_top_v[tid];
        top_i[s * 32 + tid] = s_top_i[tid];
    }
}

__global__ void qwen4_filter_logits_kernel(
    const float* __restrict__ logits,
    int vocab,
    float cut_delta,
    float* __restrict__ out_vals,
    int* __restrict__ out_ids,
    int* __restrict__ out_cnt
) {
    int row = blockIdx.x;
    const float* row_l = logits + (size_t)row * vocab;
    int tid = threadIdx.x;
    float local_max = -1e30f;
    for (int i = tid; i < vocab; i += blockDim.x) {
        float v = row_l[i];
        if (v > local_max) local_max = v;
    }
    __shared__ float s_max[256];
    s_max[tid] = local_max;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
        __syncthreads();
    }
    float cut = s_max[0] - cut_delta;
    __shared__ int s_cnt;
    if (tid == 0) s_cnt = 0;
    __syncthreads();
    float* dst_v = out_vals + (size_t)row * SAMPLE_CAND_CAP;
    int* dst_i = out_ids + (size_t)row * SAMPLE_CAND_CAP;
    for (int i = tid; i < vocab; i += blockDim.x) {
        float v = row_l[i];
        if (v >= cut) {
            int pos = atomicAdd(&s_cnt, 1);
            if (pos < SAMPLE_CAND_CAP) {
                dst_v[pos] = v;
                dst_i[pos] = i;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        out_cnt[row] = (s_cnt <= SAMPLE_CAND_CAP) ? s_cnt : -1;
    }
}

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t st = (call); \
    if (st != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error at %s:%d: %d\n", __FILE__, __LINE__, (int)st); \
        exit(1); \
    } \
} while (0)

using namespace lamq;

// ============================================================================
// Helper: unpack bit-packed +/-1 signs uint8[cnt, n/8] -> int8[cnt, n]
// ============================================================================
static std::vector<int8_t> unpack_signs(const uint8_t* bits, int cnt, int n) {
    std::vector<int8_t> out((size_t)cnt * n);
    int bpr = n >> 3;
    for (int r = 0; r < cnt; ++r) {
        const uint8_t* br = bits + (size_t)r * bpr;
        int8_t* dst = out.data() + (size_t)r * n;
        for (int c = 0; c < n; ++c) {
            uint8_t bit = (br[c >> 3] >> (c & 7)) & 1u;
            dst[c] = bit ? (int8_t)1 : (int8_t)-1;
        }
    }
    return out;
}

static void* gpu_alloc_copy(const void* src, size_t nbytes, AllocCat cat = AllocCat::VRAM_DENSE) {
    void* p = nullptr;
    CUDA_CHECK(lamq_cuda_malloc(&p, nbytes, cat));
    if (src && nbytes > 0) CUDA_CHECK(cudaMemcpy(p, src, nbytes, cudaMemcpyHostToDevice));
    return p;
}

static void* gpu_alloc_zero(size_t nbytes, AllocCat cat = AllocCat::VRAM_SCRATCH) {
    void* p = nullptr;
    CUDA_CHECK(lamq_cuda_malloc(&p, nbytes, cat));
    CUDA_CHECK(cudaMemset(p, 0, nbytes));
    return p;
}

static double get_rss_gib() {
    std::ifstream f("/proc/self/statm");
    long size = 0, rss = 0;
    if (f >> size >> rss) {
        return (double)rss * (double)sysconf(_SC_PAGESIZE) / (1024.0 * 1024.0 * 1024.0);
    }
    return 0.0;
}

static double get_vram_used_mib() {
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    return (double)(total_b - free_b) / (1024.0 * 1024.0);
}

// ============================================================================
// Quantized Dense Linear (on GPU VRAM)
// ============================================================================
enum FmtId {
    FMT_LM4 = 0, FMT_LM5 = 1, FMT_LM6 = 2, FMT_LM8 = 3,
    FMT_RTR2 = 4, FMT_RTR3 = 5, FMT_RTR4 = 6, FMT_NVFP4R = 7, FMT_FP16 = 8
};

static FmtId parse_fmt(const std::string& s) {
    if (s == "lm4") return FMT_LM4;
    if (s == "lm5") return FMT_LM5;
    if (s == "lm6") return FMT_LM6;
    if (s == "lm8") return FMT_LM8;
    if (s == "rtr2") return FMT_RTR2;
    if (s == "rtr3") return FMT_RTR3;
    if (s == "rtr4") return FMT_RTR4;
    if (s == "nvfp4r") return FMT_NVFP4R;
    if (s == "fp16") return FMT_FP16;
    throw std::runtime_error("Unknown fmt: " + s);
}

struct DenseLinearGPU {
    FmtId fmt = FMT_LM8;
    int M = 0, N = 0;
    void* d_codes = nullptr;
    __half* d_scales = nullptr;      // [M] (for lm*/rtr*)
    uint8_t* d_bscales = nullptr;    // [M, N/16] (for nvfp4r)
    float* d_outer = nullptr;        // [1] (for nvfp4r)
    int8_t* d_s_in = nullptr;        // [N] (for lm*/rtr*) or [16] s_blk (for nvfp4r)
    const float* d_lut = nullptr;    // points into global LUT table
    __nv_bfloat16* d_dense = nullptr; // for fp16/bf16 bucket
};

struct MoESideGPU {
    int M = 0, N = 0; // gu: [1024, 2048], dn: [2048, 512]
    const uint32_t** d_codes_ptrs = nullptr;  // [256]
    const __half** d_scales_ptrs = nullptr;   // [256]
    uint8_t* d_kbits = nullptr;               // [256] (3 or 4)
    uint32_t* d_uva_mask = nullptr;           // [8] bitmask: bit set => UVA resident
    uint32_t h_uva_mask[8] = {};
    int8_t* d_s_in = nullptr;                 // gu: [2048], dn: [256, 512]
    int8_t* d_s_out = nullptr;                // gu: [256, 1024], dn: [256, 2048]
    // Host-side live pointer & residency table for Zero-VRAM Adaptive Swapping!
    uint8_t h_kbits[256] = {};
    bool h_in_vram[256] = {};
    size_t h_code_bytes[256] = {};
    size_t h_scale_bytes[256] = {};
    void* h_codes_dev_ptr[256] = {};  // device pointer (VRAM or cudaHostGetDevicePointer)
    void* h_scales_dev_ptr[256] = {};
    void* h_codes_host_ptr[256] = {}; // host pointer (only valid if !h_in_vram)
    void* h_scales_host_ptr[256] = {};
    // Backing slabs (VRAM or pinned host UVA)
    std::vector<void*> vram_slabs;
    std::vector<void*> uva_slabs;
};

struct GatedResidualGPU {
    __nv_bfloat16* d_hc_norm = nullptr;      // [8192]
    __nv_bfloat16* d_block_inject = nullptr; // [4, 8192] (null for final_mixer)
    bool is_bf16_weights = false;            // true for final_mixer
    __nv_bfloat16* d_down_bf16 = nullptr;    // [256, 8192]
    __nv_bfloat16* d_up_bf16 = nullptr;      // [8192, 256]
    DenseLinearGPU down_q;
    DenseLinearGPU up_q;
};

struct LayerGPU {
    int idx = 0;
    bool is_full_attn = false;
    bool has_ple = false;

    // PLE (only layer 1)
    DenseLinearGPU ple_key_proj;   // [8192, 2048]
    DenseLinearGPU ple_value_proj; // [2048, 2048]
    __nv_bfloat16* d_ple_norm_key = nullptr;   // [8192]
    __nv_bfloat16* d_ple_norm_query = nullptr; // [8192]
    __nv_bfloat16* d_ple_norm_conv = nullptr;  // [8192]
    __nv_bfloat16* d_ple_conv_w = nullptr;     // [8192, 4]

    // Hyper-Connections
    GatedResidualGPU attn_hc;
    GatedResidualGPU mlp_hc;

    // GDN (linear_attention)
    DenseLinearGPU gdn_qkv;      // [8192, 2048]
    DenseLinearGPU gdn_z;        // [4096, 2048]
    DenseLinearGPU gdn_out;      // [2048, 4096]
    __nv_bfloat16* d_in_proj_a = nullptr; // [32, 2048]
    __nv_bfloat16* d_in_proj_b = nullptr; // [32, 2048]
    __nv_bfloat16* d_conv_w = nullptr;    // [8192, 4]
    float* d_A_exp_neg = nullptr;         // [32]
    float* d_dt_bias = nullptr;           // [32]
    float* d_gdn_norm_w = nullptr;        // [128]

    // Full Attention (every 4th layer: 3, 7, ..., 39)
    int full_idx = -1; // 0..9
    DenseLinearGPU q_proj; // [8192, 2048]
    DenseLinearGPU k_proj; // [512, 2048]
    DenseLinearGPU v_proj; // [512, 2048]
    DenseLinearGPU o_proj; // [2048, 4096]
    __nv_bfloat16* d_q_norm = nullptr;     // [256]
    __nv_bfloat16* d_k_norm = nullptr;     // [256]
    __nv_bfloat16* d_idx_qk_w = nullptr;   // [640, 2048]
    __nv_bfloat16* d_idx_q_norm = nullptr; // [128]
    __nv_bfloat16* d_idx_k_norm = nullptr; // [128]

    // MoE
    __nv_bfloat16* d_router_w = nullptr;  // [256, 2048]
    __nv_bfloat16* d_sh_gate_w = nullptr; // [1, 2048]
    DenseLinearGPU sh_gate; // [512, 2048]
    DenseLinearGPU sh_up;   // [512, 2048]
    DenseLinearGPU sh_down; // [2048, 512]
    MoESideGPU gu;
    MoESideGPU dn;
};

struct LMHeadBucketGPU {
    DenseLinearGPU lin;
    int* d_rows = nullptr; // [M]
};

// ============================================================================
// KV & Recurrent Cache (host_q8 UVA for 256K support!)
// ============================================================================
struct EngineCache {
    int max_seq = 4096;
    int max_groups = 1024;
    int seen_tokens = 0;
    int kv_vram_cap = 0;
    int kv_uva_cap = 0;

    // GDN states (30 layers)
    std::vector<__nv_bfloat16*> gdn_conv; // [3, 8192]
    std::vector<float*> gdn_rec;          // [32, 128, 128]

    // PLE conv state (layer 1: st_len = 3 * 3 = 9)
    __nv_bfloat16* ple_conv = nullptr; // [9, 8192]

    // FullAttn KV (10 layers, Two-Tier: Tier 0 GDDR7 VRAM [0..kv_vram_cap) + Tier 1 Pinned Host UVA [kv_vram_cap..max_seq))
    std::vector<int8_t*> k_q8;      // [2, kv_vram_cap, 256] (VRAM)
    std::vector<__half*> k_sc;      // [2, kv_vram_cap, 8]
    std::vector<int8_t*> v_q8;      // [2, kv_vram_cap, 256]
    std::vector<__half*> v_sc;      // [2, kv_vram_cap, 8]
    std::vector<int8_t*> k_q8_uva;  // [2, kv_uva_cap, 256] (Pinned Host UVA)
    std::vector<__half*> k_sc_uva;
    std::vector<int8_t*> v_q8_uva;
    std::vector<__half*> v_sc_uva;
    std::vector<int8_t*> k_q8_uva_dev;
    std::vector<__half*> k_sc_uva_dev;
    std::vector<int8_t*> v_q8_uva_dev;
    std::vector<__half*> v_sc_uva_dev;

    // QSA indexer states (10 layers, GPU VRAM)
    std::vector<__nv_bfloat16*> qsa_k_raw; // [16, 128]
    std::vector<__nv_bfloat16*> qsa_k_cmp; // [max_groups, 128]

    void init(int cap) {
        max_seq = cap;
        max_groups = (cap + 3) / 4;
        seen_tokens = 0;
        gdn_conv.resize(40, nullptr);
        gdn_rec.resize(40, nullptr);
        for (int i = 0; i < 40; ++i) {
            if ((i % 4) != 3) {
                gdn_conv[i] = (__nv_bfloat16*)gpu_alloc_zero(3 * 8192 * 2);
                gdn_rec[i] = (float*)gpu_alloc_zero(32 * 128 * 128 * 4);
            }
        }
        ple_conv = (__nv_bfloat16*)gpu_alloc_zero(9 * 8192 * 2);

        k_q8.resize(10, nullptr); k_sc.resize(10, nullptr);
        v_q8.resize(10, nullptr); v_sc.resize(10, nullptr);
        k_q8_uva.resize(10, nullptr); k_sc_uva.resize(10, nullptr);
        v_q8_uva.resize(10, nullptr); v_sc_uva.resize(10, nullptr);
        k_q8_uva_dev.resize(10, nullptr); k_sc_uva_dev.resize(10, nullptr);
        v_q8_uva_dev.resize(10, nullptr); v_sc_uva_dev.resize(10, nullptr);
        qsa_k_raw.resize(10); qsa_k_cmp.resize(10);

        // Two-Tier KV Cache: keep first 65,536 positions in 896 GB/s GDDR7 VRAM (680 MiB), overflow [64K..max_seq) to pinned host UVA!
        // Keeps 0..64K prefill 100% in GDDR7 VRAM while reclaiming 680 MiB (+128 MiB RoPE = 808 MiB) to boost MoE residency 54.2% -> ~61%!
        int env_kv_cap = std::getenv("ZAKO_KV_VRAM_CAP") ? std::atoi(std::getenv("ZAKO_KV_VRAM_CAP")) : 16384;
        kv_vram_cap = std::min(max_seq, std::max(4096, env_kv_cap)) & ~3;
        kv_uva_cap = std::max(0, max_seq - kv_vram_cap);
        size_t kv_v_bytes = (size_t)2 * kv_vram_cap * 256;
        size_t sc_v_bytes = (size_t)2 * kv_vram_cap * 8 * 2;
        size_t kv_u_bytes = (size_t)2 * kv_uva_cap * 256;
        size_t sc_u_bytes = (size_t)2 * kv_uva_cap * 8 * 2;
        for (int fi = 0; fi < 10; ++fi) {
            if (kv_vram_cap > 0) {
                k_q8[fi] = (int8_t*)gpu_alloc_zero(kv_v_bytes, AllocCat::VRAM_KV);
                k_sc[fi] = (__half*)gpu_alloc_zero(sc_v_bytes, AllocCat::VRAM_KV);
                v_q8[fi] = (int8_t*)gpu_alloc_zero(kv_v_bytes, AllocCat::VRAM_KV);
                v_sc[fi] = (__half*)gpu_alloc_zero(sc_v_bytes, AllocCat::VRAM_KV);
            }
            if (kv_uva_cap > 0) {
                CUDA_CHECK(lamq_cuda_host_alloc((void**)&k_q8_uva[fi], kv_u_bytes, cudaHostAllocMapped, AllocCat::HOST_KV_UVA));
                CUDA_CHECK(lamq_cuda_host_alloc((void**)&k_sc_uva[fi], sc_u_bytes, cudaHostAllocMapped, AllocCat::HOST_KV_UVA));
                CUDA_CHECK(lamq_cuda_host_alloc((void**)&v_q8_uva[fi], kv_u_bytes, cudaHostAllocMapped, AllocCat::HOST_KV_UVA));
                CUDA_CHECK(lamq_cuda_host_alloc((void**)&v_sc_uva[fi], sc_u_bytes, cudaHostAllocMapped, AllocCat::HOST_KV_UVA));
                std::memset(k_q8_uva[fi], 0, kv_u_bytes);
                std::memset(k_sc_uva[fi], 0, sc_u_bytes);
                std::memset(v_q8_uva[fi], 0, kv_u_bytes);
                std::memset(v_sc_uva[fi], 0, sc_u_bytes);
                CUDA_CHECK(cudaHostGetDevicePointer(&k_q8_uva_dev[fi], k_q8_uva[fi], 0));
                CUDA_CHECK(cudaHostGetDevicePointer(&k_sc_uva_dev[fi], k_sc_uva[fi], 0));
                CUDA_CHECK(cudaHostGetDevicePointer(&v_q8_uva_dev[fi], v_q8_uva[fi], 0));
                CUDA_CHECK(cudaHostGetDevicePointer(&v_sc_uva_dev[fi], v_sc_uva[fi], 0));
            }
            qsa_k_raw[fi] = (__nv_bfloat16*)gpu_alloc_zero(128 * 128 * 2);
            qsa_k_cmp[fi] = (__nv_bfloat16*)gpu_alloc_zero((size_t)max_groups * 128 * 2);
        }
    }

    void reset() {
        seen_tokens = 0;
        for (int i = 0; i < 40; ++i) {
            if (gdn_conv[i]) CUDA_CHECK(cudaMemset(gdn_conv[i], 0, 3 * 8192 * 2));
            if (gdn_rec[i]) CUDA_CHECK(cudaMemset(gdn_rec[i], 0, 32 * 128 * 128 * 4));
        }
        CUDA_CHECK(cudaMemset(ple_conv, 0, 9 * 8192 * 2));
        for (int fi = 0; fi < 10; ++fi) {
            CUDA_CHECK(cudaMemset(qsa_k_raw[fi], 0, 128 * 128 * 2));
            CUDA_CHECK(cudaMemset(qsa_k_cmp[fi], 0, (size_t)max_groups * 128 * 2));
        }
    }
};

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

    ~BlackwellLAMQEngine() {
        if (lamq_alloc_ledger().vram_allocs > 0) {
            if (joint_miss_samples > 0) {
                fprintf(stderr, "[JOINT_SCHED shutdown] miss_samples=%llu last_post_swap_miss=%.3f last_live_miss=%.3f\n",
                        (unsigned long long)joint_miss_samples, last_post_swap_miss_rate, last_live_miss_rate);
            }
            lamq_alloc_ledger().print_summary("shutdown");
        }
    }

    // P1: Bounded cross-request two-tier prefix cache (0 VRAM, <= 1024 MiB Host RAM)
    struct PrefixCache {
        bool valid = false;
        int prefix_len = 0;
        std::vector<int64_t> tokens;
        int64_t ple_p1 = 0, ple_p2 = 0;
        std::vector<uint16_t> ple_conv;
        std::vector<uint16_t> gdn_conv[40];
        std::vector<float> gdn_rec[40];
        std::vector<int8_t> k_q8[10], v_q8[10];
        std::vector<__half> k_sc[10], v_sc[10];
        std::vector<__nv_bfloat16> qsa_k_raw[10], qsa_k_cmp[10];
        bool has_df = false;
        int df_ctx_len = 0;
        std::vector<uint16_t> df_k[DF_NUM_LAYERS], df_v[DF_NUM_LAYERS];
    } prefix_cache;
    bool prefix_cache_enabled = true;
    int prefix_cache_hits = 0;

    // Opt-in M4 DFlash2 training data dump (--dump-dflash-train <path>); nullptr = zero overhead
    FILE* dump_dflash_fp = nullptr;
    std::vector<uint16_t> dump_taps_host;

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
              const std::string& dflash_path = "", bool enable_spec = false) {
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
        if (vram_target_mib <= 0.0 || vram_target_mib > max_allowed_target) {
            fprintf(stderr, "[zako-lamq] Clamping vram_target_mib %.1f -> %.1f MiB (70%% NVML budget on %.0f MiB GPU)\n",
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
        cache.init(max_seq);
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

        int logits_rows = spec_enabled ? 16 : 1;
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
        fprintf(stderr, "[zako-lamq] Loaded 40L in %.2fs | VRAM=%.1f MiB (dense=%.1f, target=%.1f) | RSS=%.2f GiB | MoE sides: %d VRAM / %d UVA (%.1f%% VRAM)\n",
                dt, get_vram_used_mib(), vram_after_dense, vram_target_mib, rss_now,
                total_experts_vram, total_experts_uva,
                100.0 * total_experts_vram / std::max(1, total_experts_vram + total_experts_uva));
        if (rss_now >= 10.0) {
            fprintf(stderr, "[FATAL] Host RAM RSS %.2f GiB exceeded 10.0 GiB hardware budget!\n", rss_now);
            std::exit(1);
        }
    }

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

    void run_body(int T, int start_pos, const int* pos_dev, bool compute_logits, bool is_verify = false, bool prof_ver = false, int need_logits = 0, int df_tap_skip = -1, int df_tap_n = 0) {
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
                    qwen4_ple_conv_add_sm120_kernel<<<(CH + 255) / 256, 256, 0, stream>>>(
                        d_h, d_bf16_a, d_bf16_b, cache.ple_conv, L.d_ple_conv_w, T, CH, 3, 9);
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
                        qwen4_gdn_conv1d_prefill_2d_sm120_kernel<<<dim3((CH + 255) / 256, (T + 15) / 16), 256, 0, stream>>>(
                            cache.gdn_conv[li], d_bf16_b, L.d_conv_w, d_bf16_a, T, CH);
                        qwen4_gdn_recurrence_reg_prefill_sm120_kernel<<<dim3(4, 32), 128, 0, stream>>>(
                            d_bf16_a, d_b_p, d_a_p, L.d_A_exp_neg, L.d_dt_bias,
                            cache.gdn_rec[li], d_bf16_b, T);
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

                if (T == 1 && can_run_t1_on_stream2(L.k_proj) && can_run_t1_on_stream2(L.v_proj)) {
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
                    qwen4_kv_write_q8_sm120_kernel<<<2, 256, 0, stream>>>(
                        d_k_raw, d_v_raw, L.d_k_norm, d_cos_tbl, d_sin_tbl, pos_dev, start_pos,
                        k_q8_dev, k_sc_dev, v_q8_dev, v_sc_dev,
                        k_q8_u, k_sc_u, v_q8_u, v_sc_u, 1, cache.kv_vram_cap, cache.kv_uva_cap, EPS);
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
                    qwen4_kv_write_q8_sm120_kernel<<<T * 2, 256, 0, stream>>>(
                        d_k_raw, d_v_raw, L.d_k_norm, d_cos_tbl, d_sin_tbl, pos_dev, start_pos,
                        k_q8_dev, k_sc_dev, v_q8_dev, v_sc_dev,
                        k_q8_u, k_sc_u, v_q8_u, v_sc_u, T, cache.kv_vram_cap, cache.kv_uva_cap, EPS);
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
                    qwen4_kv_write_q8_sm120_kernel<<<T * 2, 256, 0, stream>>>(
                        d_k_raw, d_v_raw, L.d_k_norm, d_cos_tbl, d_sin_tbl, pos_dev, start_pos,
                        k_q8_dev, k_sc_dev, v_q8_dev, v_sc_dev,
                        k_q8_u, k_sc_u, v_q8_u, v_sc_u, T, cache.kv_vram_cap, cache.kv_uva_cap, EPS);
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
                for (int qt0 = 0; qt0 < T; qt0 += MAX_CHUNK) {
                    int nt = std::min(MAX_CHUNK, T - qt0);
                    const int* p_tile = pos_dev ? (pos_dev + qt0) : nullptr;
                    int sp_tile = start_pos + qt0;
                    int active_groups = (p_tile != nullptr) ? cache.max_groups : std::min(cache.max_groups, (sp_tile + nt + 3) / 4);
                    if (active_groups > 512 || p_tile != nullptr) {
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
                    qwen4_qsa_topk512_sm120_kernel<<<nt, 256, 0, stream>>>(
                        d_qsa_scores, p_tile, sp_tile, d_qsa_top_g, d_qsa_top_c, nt, cache.max_groups);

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
                        if (p_tile == nullptr && cache.kv_uva_cap > 0 && active_groups > vram_groups && cache.max_groups <= 65536) {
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
                                st_k_q8 = reinterpret_cast<int8_t*>(st_base + 327936);                      // 14.0 MiB
                                st_v_q8 = reinterpret_cast<int8_t*>(st_base + 327936 + 14680064);           // 14.0 MiB
                                st_k_sc = reinterpret_cast<__half*>(st_base + 327936 + 29360128);           // 0.875 MiB
                                st_v_sc = reinterpret_cast<__half*>(st_base + 327936 + 29360128 + 917504);  // 0.875 MiB
                            }
                            int n_uva_g = active_groups - vram_groups;
                            CUDA_CHECK(cudaMemsetAsync(d_uva_map + vram_groups, 0xFF, (size_t)n_uva_g * sizeof(int), stream));
                            CUDA_CHECK(cudaMemsetAsync(d_u_cnt, 0, sizeof(int), stream));
                            qwen4_qsa_collect_uva_groups_kernel<<<nt, 256, 0, stream>>>(
                                d_qsa_top_g, d_qsa_top_c, sp_tile, nt, vram_groups, active_groups, max_stage_g,
                                d_uva_map, d_unique_g, d_u_cnt);
                            qwen4_qsa_stage_uva_groups_kernel<<<dim3(2, 256), 128, 0, stream>>>(
                                k_q8_u, k_sc_u, v_q8_u, v_sc_u, d_unique_g, d_u_cnt,
                                cache.kv_vram_cap, cache.kv_uva_cap, max_stage_g,
                                st_k_q8, st_k_sc, st_v_q8, st_v_sc);
                            d_uva_map_arg = d_uva_map;
                            st_k_q8_arg = st_k_q8; st_k_sc_arg = st_k_sc;
                            st_v_q8_arg = st_v_q8; st_v_sc_arg = st_v_sc;
                            stage_g_arg = max_stage_g;
                        }
                        qwen4_qsa_attend_gqa8_direct_kernel<<<dim3(2, nt), 128, 0, stream>>>(
                            d_q + (size_t)qt0 * 4096, k_q8_dev, k_sc_dev, v_q8_dev, v_sc_dev,
                            k_q8_u, k_sc_u, v_q8_u, v_sc_u,
                            d_qsa_top_g, d_qsa_top_c, p_tile, sp_tile,
                            d_gate + (size_t)qt0 * 4096, d_bf16_d + (size_t)qt0 * 4096, nt, cache.kv_vram_cap, cache.kv_uva_cap,
                            d_uva_map_arg, st_k_q8_arg, st_k_sc_arg, st_v_q8_arg, st_v_sc_arg, stage_g_arg);
                    } else {
                        for (int q0 = 0; q0 < nt; q0 += 16) {
                            int nq = std::min(16, nt - q0);
                            int gq = qt0 + q0;
                            qwen4_qsa_attend_gqa8_splitk_kernel<<<dim3(2, QSA_SPLITS, nq), 128, 0, stream>>>(
                                d_q + (size_t)gq * 4096, k_q8_dev, k_sc_dev, v_q8_dev, v_sc_dev,
                                k_q8_u, k_sc_u, v_q8_u, v_sc_u,
                                d_qsa_top_g + (size_t)q0 * 512, d_qsa_top_c + q0,
                                (pos_dev ? (pos_dev + gq) : nullptr), start_pos + gq,
                                d_qsa_pm, d_qsa_pl, d_qsa_po, nq, cache.kv_vram_cap, cache.kv_uva_cap);
                            qwen4_qsa_splitk_reduce_kernel<<<dim3(16, nq), 256, 0, stream>>>(
                                d_qsa_pm, d_qsa_pl, d_qsa_po, d_gate + (size_t)gq * 4096, d_bf16_d + (size_t)gq * 4096, nq);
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
                bool sh_overlapped = (is_verify && T >= 2 && T <= 16);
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
                        } else {
                            qwen4_swiglu_pair_sm120_kernel<<<(T * 512 + 255) / 256, 256, 0, stream2>>>(d_bf16_c2, d_bf16_d2, d_bf16_c2, T * 512);
                            dispatch_dense_batched<float, 8>(L.sh_down, d_bf16_c2, d_f32_c, T, stream2, d_f32_a2);
                        }
                    } else {
                        dispatch_dense_batched<__nv_bfloat16, 16>(L.sh_gate, d_h_in, d_bf16_c2, T, stream2, d_f32_a2);
                        dispatch_dense_batched<__nv_bfloat16, 16>(L.sh_up, d_h_in, d_bf16_d2, T, stream2, d_f32_a2);
                        if (L.sh_down.fmt != FMT_NVFP4R) {
                            qwen4_sh_swiglu_fwht512_batched_sm120_kernel<float><<<T, 256, 0, stream2>>>(d_bf16_c2, d_bf16_d2, L.sh_down.d_s_in, d_f32_a2);
                            dispatch_dense_batched<float, 16>(L.sh_down, d_bf16_c2, d_f32_c, T, stream2, d_f32_a2, true);
                        } else {
                            qwen4_swiglu_pair_sm120_kernel<<<(T * 512 + 255) / 256, 256, 0, stream2>>>(d_bf16_c2, d_bf16_d2, d_bf16_c2, T * 512);
                            dispatch_dense_batched<float, 16>(L.sh_down, d_bf16_c2, d_f32_c, T, stream2, d_f32_a2);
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
                    } else {
                        qwen4_swiglu_pair_sm120_kernel<<<(T * 512 + 255) / 256, 256, 0, stream>>>(d_bf16_c, d_bf16_d, d_bf16_c, T * 512);
                        run_dense_f32out(L.sh_down, d_bf16_c, d_f32_c, T);
                    }
                    prof_end(ps_cur);
                }

                ps_cur = prof_begin(PC_RTR);
                if (T == 1) {
                    lamq_router_shgate_gemv_u4_kernel<<<257, 128, 0, stream>>>(d_h_in, L.d_router_w, L.d_sh_gate_w, d_f32_b, H);
                    qwen4_moe_softmax_topk_fast_kernel<<<1, 32, 0, stream>>>(d_f32_b, d_f32_b + 256, d_topk_idx, d_topk_w, d_sh_gate, d_exp_counts + li * 256, 1);
                } else if (is_verify) {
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
                if (is_verify) {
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

        if (is_verify) {
            ps_cur = prof_begin(PC_LM);
            run_hc(final_mixer, d_h, d_h_in, nullptr, T);
            static int lm_tc_min_t = std::getenv("ZAKO_TC_LM") ? std::atoi(std::getenv("ZAKO_TC_LM")) : 32;
            static int lm_tc_samp_min_t = std::getenv("ZAKO_TC_LM") ? std::atoi(std::getenv("ZAKO_TC_LM")) : 4;
            if (!apx_force_w4 && need_logits == 0 && T >= lm_tc_min_t) {
                run_lm_head_argmax_tc(d_h_in, d_out_tok, T);
            } else if (!apx_force_w4 && need_logits == 2 && T >= lm_tc_samp_min_t) {
                run_lm_head_topk32_tc(d_h_in, d_scand_v, d_scand_i, T);
            } else if (!apx_force_w4 && need_logits != 0 && T >= lm_tc_samp_min_t) {
                run_lm_head_scatter_tc(d_h_in, d_logits, nullptr, T);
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


    struct SamplingParams {
        float temperature = 0.0f;
        float think_temperature = -1.0f; // < 0 disables phase-split
        float top_p = 0.95f;
        int top_k = 20;
        float min_p = 0.0f;
        float presence_penalty = 0.0f;
        float frequency_penalty = 0.0f;
        float repetition_penalty = 1.0f;
        uint64_t seed = 42;
        bool stop_on_eos = false;
        int start_in_think = -1;         // -1 auto-detect from prompt, 0 false, 1 true
        int64_t think_start_id = 248068; // Qwen4 <think>
        int64_t think_end_id = 248069;   // Qwen4 </think>

        float effective_temperature(bool in_think) const {
            return (in_think && think_temperature >= 0.0f) ? think_temperature : temperature;
        }
        bool detect_in_think_from_prompt(const std::vector<int64_t>& prompt_ids) const {
            if (start_in_think >= 0) return start_in_think != 0;
            bool in_think = false;
            for (int64_t id : prompt_ids) {
                if (id == think_start_id) in_think = true;
                else if (id == think_end_id) in_think = false;
            }
            return in_think;
        }
        void update_think_state(bool& in_think, int64_t tok) const {
            if (tok == think_start_id) in_think = true;
            else if (tok == think_end_id) in_think = false;
        }
        bool has_penalties() const {
            return (presence_penalty != 0.0f) || (frequency_penalty != 0.0f) ||
                   (std::fabs(repetition_penalty - 1.0f) > 1e-6f);
        }
        bool is_greedy_unpenalized() const {
            const float max_t = (think_temperature >= 0.0f)
                ? std::max(temperature, think_temperature)
                : temperature;
            return (max_t <= 1e-6f) && !has_penalties();
        }
    };

    struct CandProb { int id; double p; };

    static void build_target_dist(
        float* logits,
        const SamplingParams& sp,
        const std::unordered_map<int, int>& token_counts,
        std::vector<CandProb>& out_dist,
        bool in_think = false
    ) {
        out_dist.clear();
        if (sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f || std::fabs(sp.repetition_penalty - 1.0f) > 1e-6f) {
            for (const auto& kv : token_counts) {
                int tid = kv.first;
                int cnt = kv.second;
                if (cnt <= 0 || tid < 0 || tid >= VOCAB) continue;
                float v = logits[tid];
                if (std::fabs(sp.repetition_penalty - 1.0f) > 1e-6f) {
                    v = (v > 0.0f) ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
                }
                v -= sp.presence_penalty;
                v -= sp.frequency_penalty * (float)cnt;
                logits[tid] = v;
            }
        }
        const float eff_temp = sp.effective_temperature(in_think);
        if (eff_temp <= 1e-6f) {
            int best_i = 0;
            float best_v = logits[0];
            for (int i = 1; i < VOCAB; ++i) {
                if (logits[i] > best_v) { best_v = logits[i]; best_i = i; }
            }
            out_dist.push_back({best_i, 1.0});
            return;
        }
        int k = (sp.top_k > 0 && sp.top_k < VOCAB) ? sp.top_k : 256;
        struct Cand { float v; int id; };
        float max_logit = -1e30f;
        for (int i = 0; i < VOCAB; ++i) {
            if (logits[i] > max_logit) max_logit = logits[i];
        }
        float cut = max_logit - 20.0f * eff_temp;
        std::vector<Cand> cands;
        cands.reserve(512);
        for (int i = 0; i < VOCAB; ++i) {
            float v = logits[i];
            if (v >= cut) cands.push_back({v, i});
        }
        auto cand_better = [](const Cand& a, const Cand& b) {
            return (a.v > b.v) || (a.v == b.v && a.id < b.id);
        };
        if ((int)cands.size() > k) {
            std::nth_element(cands.begin(), cands.begin() + k, cands.end(), cand_better);
            cands.resize(k);
        } else if (cands.empty()) {
            cands.push_back({max_logit, 0});
        }
        std::sort(cands.begin(), cands.end(), cand_better);

        float inv_t = 1.0f / eff_temp;
        float max_v = cands[0].v;
        std::vector<double> probs(cands.size());
        double sum_p = 0.0;
        for (size_t i = 0; i < cands.size(); ++i) {
            probs[i] = std::exp((double)(cands[i].v - max_v) * inv_t);
            sum_p += probs[i];
        }
        for (double& x : probs) x /= sum_p;

        size_t keep = cands.size();
        if (sp.min_p > 0.0f) {
            double thresh = (double)sp.min_p * probs[0];
            keep = 1;
            while (keep < cands.size() && probs[keep] >= thresh) ++keep;
        }
        if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
            double cum = 0.0;
            size_t np = 0;
            for (; np < keep; ++np) {
                cum += probs[np];
                if (cum >= (double)sp.top_p) { ++np; break; }
            }
            keep = std::max<size_t>(1, np);
        }
        double total = 0.0;
        for (size_t i = 0; i < keep; ++i) total += probs[i];
        out_dist.reserve(keep);
        for (size_t i = 0; i < keep; ++i) {
            out_dist.push_back({cands[i].id, probs[i] / total});
        }
    }


    static void build_target_dist_from_cands(
        const float* vals,
        const int* ids,
        int cnt,
        const SamplingParams& sp,
        std::vector<CandProb>& out_dist,
        bool in_think = false
    ) {
        out_dist.clear();
        struct Cand { float v; int id; };
        std::vector<Cand> cands;
        cands.reserve((size_t)std::max(1, cnt));
        for (int i = 0; i < cnt; ++i) cands.push_back({vals[i], ids[i]});
        int k = (sp.top_k > 0 && sp.top_k < VOCAB) ? sp.top_k : 256;
        if ((int)cands.size() > k) {
            std::nth_element(cands.begin(), cands.begin() + k, cands.end(),
                             [](const Cand& a, const Cand& b){ return a.v > b.v; });
            cands.resize(k);
        } else if (cands.empty()) {
            cands.push_back({0.0f, 0});
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b){ return a.v > b.v; });
        const float eff_temp = sp.effective_temperature(in_think);
        if (eff_temp <= 1e-6f) {
            out_dist.push_back({cands[0].id, 1.0});
            return;
        }
        float inv_t = 1.0f / eff_temp;
        float max_v = cands[0].v;
        std::vector<double> probs(cands.size());
        double sum_p = 0.0;
        for (size_t i = 0; i < cands.size(); ++i) {
            probs[i] = std::exp((double)(cands[i].v - max_v) * inv_t);
            sum_p += probs[i];
        }
        for (double& x : probs) x /= sum_p;
        size_t keep = cands.size();
        if (sp.min_p > 0.0f) {
            double thresh = (double)sp.min_p * probs[0];
            keep = 1;
            while (keep < cands.size() && probs[keep] >= thresh) ++keep;
        }
        if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
            double cum = 0.0;
            size_t np = 0;
            for (; np < keep; ++np) {
                cum += probs[np];
                if (cum >= (double)sp.top_p) { ++np; break; }
            }
            keep = std::max<size_t>(1, np);
        }
        double total = 0.0;
        for (size_t i = 0; i < keep; ++i) total += probs[i];
        out_dist.reserve(keep);
        for (size_t i = 0; i < keep; ++i) {
            out_dist.push_back({cands[i].id, probs[i] / total});
        }
    }

    bool can_use_gpu_topk64(const SamplingParams& sp, float eff_temp) const {
        return apx_gpu_topk
            && eff_temp > 1e-6f
            && sp.top_k > 0
            && sp.top_k <= lamq::kLamqTopKMax
            && sp.top_k < VOCAB
            && !sp.has_penalties();
    }

    static void build_dist_from_sorted_topk(
        const float* vals,
        const int32_t* ids,
        int K,
        const SamplingParams& sp,
        std::vector<CandProb>& out_dist,
        bool in_think = false
    ) {
        out_dist.clear();
        if (K <= 0) return;
        const float eff_temp = sp.effective_temperature(in_think);
        if (eff_temp <= 1e-6f) {
            out_dist.push_back({ids[0], 1.0});
            return;
        }
        const float max_v = vals[0];
        const float cut = max_v - 20.0f * eff_temp;
        int n_keep = 0;
        while (n_keep < K && vals[n_keep] >= cut) ++n_keep;
        if (n_keep == 0) n_keep = 1;

        const float inv_t = 1.0f / eff_temp;
        std::vector<double> probs((size_t)n_keep);
        double sum_p = 0.0;
        for (int i = 0; i < n_keep; ++i) {
            probs[i] = std::exp((double)(vals[i] - max_v) * inv_t);
            sum_p += probs[i];
        }
        for (double& x : probs) x /= sum_p;

        size_t keep = (size_t)n_keep;
        if (sp.min_p > 0.0f) {
            double thresh = (double)sp.min_p * probs[0];
            keep = 1;
            while (keep < (size_t)n_keep && probs[keep] >= thresh) ++keep;
        }
        if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
            double cum = 0.0;
            size_t np = 0;
            for (; np < keep; ++np) {
                cum += probs[np];
                if (cum >= (double)sp.top_p) { ++np; break; }
            }
            keep = std::max<size_t>(1, np);
        }
        double total = 0.0;
        for (size_t i = 0; i < keep; ++i) total += probs[i];
        out_dist.reserve(keep);
        for (size_t i = 0; i < keep; ++i) {
            out_dist.push_back({ids[i], probs[i] / total});
        }
    }

    void run_gpu_topk64_batch(int B, int K) {
        dim3 g1(lamq::kLamqTopKBlocks, B);
        lamq::lamq_topk64_stage1_kernel<<<g1, 256, 0, stream>>>(
            d_logits, d_topk64_stage1_v, d_topk64_stage1_i, VOCAB, K);
        lamq::lamq_topk64_stage2_kernel<<<B, 256, 0, stream>>>(
            d_topk64_stage1_v, d_topk64_stage1_i, d_scand_v, d_scand_i, K);
        const size_t total = (size_t)B * K;
        CUDA_CHECK(cudaMemcpyAsync(h_scand_v_pin, d_scand_v, total * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_scand_i_pin, d_scand_i, total * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    }

    void launch_filter_logits_gpu(int n_rows, float temperature) {
        qwen4_filter_logits_kernel<<<n_rows, 256, 0, stream>>>(
            d_logits, VOCAB, 20.0f * temperature, d_scand_v, d_scand_i, d_scand_cnt);
        CUDA_CHECK(cudaMemcpyAsync(h_scand_cnt_pin, d_scand_cnt, (size_t)n_rows * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_scand_v_pin, d_scand_v, (size_t)n_rows * SAMPLE_CAND_CAP * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_scand_i_pin, d_scand_i, (size_t)n_rows * SAMPLE_CAND_CAP * sizeof(int), cudaMemcpyDeviceToHost, stream));
    }

    void build_dist_from_gpu_row(
        int row,
        const SamplingParams& sp,
        const std::unordered_map<int, int>& token_counts,
        std::vector<CandProb>& out_dist,
        bool in_think = false
    ) {
        int cnt = h_scand_cnt_pin[row];
        if (cnt > 0 && cnt <= SAMPLE_CAND_CAP) {
            build_target_dist_from_cands(
                h_scand_v_pin + (size_t)row * SAMPLE_CAND_CAP,
                h_scand_i_pin + (size_t)row * SAMPLE_CAND_CAP,
                cnt, sp, out_dist, in_think);
            return;
        }
        // Exact overflow fallback: copy only this single row D2H
        CUDA_CHECK(cudaMemcpy(h_logits_pin, d_logits + (size_t)row * VOCAB, (size_t)VOCAB * sizeof(float), cudaMemcpyDeviceToHost));
        build_target_dist(h_logits_pin, sp, token_counts, out_dist, in_think);
    }

    static int sample_from_dist(const std::vector<CandProb>& dist, std::mt19937_64& rng) {
        double r = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
        double acc = 0.0;
        for (const auto& c : dist) {
            acc += c.p;
            if (r <= acc) return c.id;
        }
        return dist.back().id;
    }

    static double lookup_prob(const std::vector<CandProb>& dist, int tok_id) {
        for (const auto& c : dist) {
            if (c.id == tok_id) return c.p;
        }
        return 0.0;
    }

    static bool load_qwen_bytelevel_vocab(
        const std::string& vocab_path,
        int vocab_size,
        std::vector<std::string>& out_pieces
    ) {
        std::ifstream f(vocab_path, std::ios::binary);
        if (!f) return false;
        std::string buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (buf.empty()) return false;

        // Build inverse GPT-2/Qwen ByteLevel BPE unicode -> raw byte lookup table
        int16_t cp_to_byte[512];
        for (int i = 0; i < 512; ++i) cp_to_byte[i] = -1;
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        int next_cp = 256;
        for (int b = 0; b < 256; ++b) {
            if (direct[b]) cp_to_byte[b] = (int16_t)b;
            else cp_to_byte[next_cp++] = (int16_t)b;
        }

        auto append_utf8 = [](std::string& dst, uint32_t cp) {
            if (cp < 0x80u) {
                dst.push_back((char)cp);
            } else if (cp < 0x800u) {
                dst.push_back((char)(0xC0u | (cp >> 6)));
                dst.push_back((char)(0x80u | (cp & 0x3Fu)));
            } else if (cp < 0x10000u) {
                dst.push_back((char)(0xE0u | (cp >> 12)));
                dst.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
                dst.push_back((char)(0x80u | (cp & 0x3Fu)));
            } else {
                dst.push_back((char)(0xF0u | (cp >> 18)));
                dst.push_back((char)(0x80u | ((cp >> 12) & 0x3Fu)));
                dst.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
                dst.push_back((char)(0x80u | (cp & 0x3Fu)));
            }
        };

        auto parse_hex4 = [](const char* p, uint32_t& out) -> bool {
            uint32_t v = 0;
            for (int i = 0; i < 4; ++i) {
                unsigned char c = (unsigned char)p[i];
                uint32_t d = 0;
                if (c >= '0' && c <= '9') d = c - '0';
                else if (c >= 'a' && c <= 'f') d = 10 + (c - 'a');
                else if (c >= 'A' && c <= 'F') d = 10 + (c - 'A');
                else return false;
                v = (v << 4) | d;
            }
            out = v;
            return true;
        };

        auto decode_bytelevel = [&](const std::string& utf8_tok) -> std::string {
            std::string raw;
            raw.reserve(utf8_tok.size());
            size_t i = 0, n = utf8_tok.size();
            while (i < n) {
                unsigned char c0 = (unsigned char)utf8_tok[i];
                uint32_t cp = 0;
                size_t adv = 1;
                if (c0 < 0x80u) {
                    cp = c0;
                    adv = 1;
                } else if ((c0 & 0xE0u) == 0xC0u && i + 1 < n) {
                    cp = ((uint32_t)(c0 & 0x1Fu) << 6) | ((uint32_t)((unsigned char)utf8_tok[i + 1] & 0x3Fu));
                    adv = 2;
                } else if ((c0 & 0xF0u) == 0xE0u && i + 2 < n) {
                    cp = ((uint32_t)(c0 & 0x0Fu) << 12) |
                         ((uint32_t)((unsigned char)utf8_tok[i + 1] & 0x3Fu) << 6) |
                         ((uint32_t)((unsigned char)utf8_tok[i + 2] & 0x3Fu));
                    adv = 3;
                } else if ((c0 & 0xF8u) == 0xF0u && i + 3 < n) {
                    cp = ((uint32_t)(c0 & 0x07u) << 18) |
                         ((uint32_t)((unsigned char)utf8_tok[i + 1] & 0x3Fu) << 12) |
                         ((uint32_t)((unsigned char)utf8_tok[i + 2] & 0x3Fu) << 6) |
                         ((uint32_t)((unsigned char)utf8_tok[i + 3] & 0x3Fu));
                    adv = 4;
                } else {
                    raw.push_back((char)c0);
                    ++i;
                    continue;
                }
                if (cp < 512u && cp_to_byte[cp] >= 0) {
                    raw.push_back((char)cp_to_byte[cp]);
                } else {
                    raw.append(utf8_tok, i, adv);
                }
                i += adv;
            }
            return raw;
        };

        out_pieces.assign((size_t)vocab_size, std::string());
        const char* s = buf.data();
        const size_t n = buf.size();
        size_t p = 0;
        auto skip_ws = [&]() {
            while (p < n && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
        };
        skip_ws();
        if (p >= n || s[p] != '{') return false;
        ++p;

        int loaded = 0;
        while (p < n) {
            skip_ws();
            if (p >= n || s[p] == '}') break;
            if (s[p] == ',') { ++p; continue; }
            if (s[p] != '"') return false;
            ++p;
            std::string key_utf8;
            while (p < n && s[p] != '"') {
                if (s[p] == '\\') {
                    ++p;
                    if (p >= n) return false;
                    char esc = s[p++];
                    switch (esc) {
                        case '"':  key_utf8.push_back('"'); break;
                        case '\\': key_utf8.push_back('\\'); break;
                        case '/':  key_utf8.push_back('/'); break;
                        case 'b':  key_utf8.push_back('\b'); break;
                        case 'f':  key_utf8.push_back('\f'); break;
                        case 'n':  key_utf8.push_back('\n'); break;
                        case 'r':  key_utf8.push_back('\r'); break;
                        case 't':  key_utf8.push_back('\t'); break;
                        case 'u': {
                            if (p + 4 > n) return false;
                            uint32_t u1 = 0;
                            if (!parse_hex4(s + p, u1)) return false;
                            p += 4;
                            if (u1 >= 0xD800u && u1 <= 0xDBFFu && p + 6 <= n && s[p] == '\\' && s[p + 1] == 'u') {
                                uint32_t u2 = 0;
                                if (parse_hex4(s + p + 2, u2) && u2 >= 0xDC00u && u2 <= 0xDFFFu) {
                                    p += 6;
                                    uint32_t cp = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
                                    append_utf8(key_utf8, cp);
                                    break;
                                }
                            }
                            append_utf8(key_utf8, u1);
                            break;
                        }
                        default:
                            key_utf8.push_back(esc);
                            break;
                    }
                } else {
                    key_utf8.push_back(s[p++]);
                }
            }
            if (p >= n || s[p] != '"') return false;
            ++p;
            skip_ws();
            if (p >= n || s[p] != ':') return false;
            ++p;
            skip_ws();
            if (p >= n) return false;
            char* endp = nullptr;
            long long id = std::strtoll(s + p, &endp, 10);
            if (endp == s + p) return false;
            p = (size_t)(endp - s);
            if (id >= 0 && id < vocab_size) {
                out_pieces[(size_t)id] = decode_bytelevel(key_utf8);
                ++loaded;
            }
        }
        return loaded > 0;
    }

    bool ensure_grammar_ready() {
        if (!grammar_vocab_loaded) {
            std::vector<std::string> pieces;
            const std::string vocab_path = loaded_model_dir + "/vocab.json";
            if (!load_qwen_bytelevel_vocab(vocab_path, VOCAB, pieces)) {
                fprintf(stderr, "[GRAMMAR] Failed to load tokenizer vocab from %s\n", vocab_path.c_str());
                return false;
            }
            grammar_mask.init(pieces, {248046, 248044, 151645, 151643});
            grammar_vocab_loaded = true;
        }
        if (grammar_mask_buf.vocab_size() != VOCAB) {
            CUDA_CHECK(grammar_mask_buf.allocate(VOCAB, 1));
        }
        return true;
    }

    int sample_next_token(const SamplingParams& sp, const std::unordered_map<int, int>& token_counts, std::mt19937_64& rng, bool in_think = false, zako_grammar::JsonGrammarMask* grammar = nullptr) {
        const float eff_temp = sp.effective_temperature(in_think);
        const bool use_grammar = (grammar != nullptr && grammar->mode() != zako_grammar::GrammarMode::NONE);
        if (use_grammar) {
            if (grammar_mask_buf.vocab_size() != VOCAB) {
                CUDA_CHECK(grammar_mask_buf.allocate(VOCAB, 1));
            }
            const int n_allowed = grammar->build_bitmask(grammar_mask_buf.host_ptr(0));
            if (n_allowed <= 0) {
                CUDA_CHECK(cudaMemcpyAsync(h_out_tok_pin, d_out_tok, 4, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                return *h_out_tok_pin;
            }
            CUDA_CHECK(grammar_mask_buf.upload_async(0, stream));
            int K = zako_grammar::kConstrainedTopKMax;
            if (eff_temp <= 1e-6f && !sp.has_penalties()) {
                K = 1;
            } else if (!sp.has_penalties() && sp.top_k > 0 && sp.top_k <= zako_grammar::kConstrainedTopKMax) {
                K = sp.top_k;
            }
            CUDA_CHECK(zako_grammar::launch_topk64_constrained(
                d_logits,
                grammar_mask_buf.device_ptr(0),
                d_topk64_stage1_v,
                d_topk64_stage1_i,
                d_scand_v,
                d_scand_i,
                VOCAB,
                K,
                1,
                stream));
            CUDA_CHECK(cudaMemcpyAsync(h_scand_v_pin, d_scand_v, (size_t)K * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_scand_i_pin, d_scand_i, (size_t)K * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            float vals[zako_grammar::kConstrainedTopKMax];
            int32_t ids[zako_grammar::kConstrainedTopKMax];
            int valid_k = 0;
            for (int i = 0; i < K; ++i) {
                int32_t tid = h_scand_i_pin[i];
                float v = h_scand_v_pin[i];
                if (tid < 0 || tid >= VOCAB || !std::isfinite(v)) continue;
                vals[valid_k] = v;
                ids[valid_k] = tid;
                ++valid_k;
            }
            if (valid_k == 0) {
                CUDA_CHECK(cudaMemcpyAsync(h_out_tok_pin, d_out_tok, 4, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                return *h_out_tok_pin;
            }
            if (sp.has_penalties()) {
                struct Cand { float v; int32_t id; };
                Cand cands[zako_grammar::kConstrainedTopKMax];
                for (int i = 0; i < valid_k; ++i) {
                    float v = vals[i];
                    auto it = token_counts.find((int)ids[i]);
                    if (it != token_counts.end() && it->second > 0) {
                        if (std::fabs(sp.repetition_penalty - 1.0f) > 1e-6f) {
                            v = (v > 0.0f) ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
                        }
                        v -= sp.presence_penalty;
                        v -= sp.frequency_penalty * (float)it->second;
                    }
                    cands[i] = {v, ids[i]};
                }
                std::sort(cands, cands + valid_k, [](const Cand& a, const Cand& b) {
                    return (a.v > b.v) || (a.v == b.v && a.id < b.id);
                });
                if (sp.top_k > 0 && sp.top_k < valid_k) valid_k = sp.top_k;
                for (int i = 0; i < valid_k; ++i) {
                    vals[i] = cands[i].v;
                    ids[i] = cands[i].id;
                }
            }
            if (eff_temp <= 1e-6f) {
                return ids[0];
            }
            std::vector<CandProb> dist;
            build_dist_from_sorted_topk(vals, ids, valid_k, sp, dist, in_think);
            return sample_from_dist(dist, rng);
        }
        if (eff_temp <= 1e-6f && !sp.has_penalties()) {
            CUDA_CHECK(cudaMemcpyAsync(h_out_tok_pin, d_out_tok, 4, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            return *h_out_tok_pin;
        }
        std::vector<CandProb> dist;
        if (can_use_gpu_topk64(sp, eff_temp)) {
            run_gpu_topk64_batch(1, sp.top_k);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            build_dist_from_sorted_topk(h_scand_v_pin, h_scand_i_pin, sp.top_k, sp, dist, in_think);
        } else if (apx_gpu_topk && !sp.has_penalties() && eff_temp > 1e-6f) {
            launch_filter_logits_gpu(1, eff_temp);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            build_dist_from_gpu_row(0, sp, token_counts, dist, in_think);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(h_logits_pin, d_logits, (size_t)VOCAB * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            build_target_dist(h_logits_pin, sp, token_counts, dist, in_think);
        }
        return sample_from_dist(dist, rng);
    }

    bool prefix_cache_fits(int plen) const {
        if (plen < 64 || plen > cache.max_seq) return false;
        // Strict <= 1024 MiB host RAM budget (GDN ~62 MiB + DFlash ~10 MiB + KV/QSA ~11.5 KiB/tok -> up to ~86K tokens)
        size_t est_bytes = (size_t)72 * 1024 * 1024 + (size_t)plen * 11520;
        return est_bytes <= (size_t)1024 * 1024 * 1024;
    }

    void save_prefix_snapshot(const int64_t* toks, int plen) {
        if (!prefix_cache_enabled || !prefix_cache_fits(plen)) return;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        prefix_cache.valid = false;
        prefix_cache.prefix_len = plen;
        prefix_cache.tokens.assign(toks, toks + plen);
        // Compute PLE n-gram context deterministically at snap_boundary (plen >= 64)
        // to avoid racing with prefetch_thr which already advanced ple_cpu for the next chunk.
        prefix_cache.ple_p1 = toks[plen - 2];
        prefix_cache.ple_p2 = toks[plen - 1];

        prefix_cache.ple_conv.resize(9 * CH);
        CUDA_CHECK(cudaMemcpy(prefix_cache.ple_conv.data(), cache.ple_conv, 9 * CH * 2, cudaMemcpyDeviceToHost));
        for (int g = 0; g < 40; ++g) {
            if (!cache.gdn_conv[g]) continue;
            prefix_cache.gdn_conv[g].resize(3 * CH);
            prefix_cache.gdn_rec[g].resize((size_t)32 * 128 * 128);
            CUDA_CHECK(cudaMemcpy(prefix_cache.gdn_conv[g].data(), cache.gdn_conv[g], 3 * CH * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(prefix_cache.gdn_rec[g].data(), cache.gdn_rec[g], (size_t)32 * 128 * 128 * 4, cudaMemcpyDeviceToHost));
        }
        int n_grp = (plen + 3) / 4;
        int vram_len = std::min(plen, cache.kv_vram_cap);
        int uva_len  = std::max(0, plen - cache.kv_vram_cap);
        for (int f = 0; f < 10; ++f) {
            prefix_cache.k_q8[f].resize((size_t)2 * plen * 256);
            prefix_cache.v_q8[f].resize((size_t)2 * plen * 256);
            prefix_cache.k_sc[f].resize((size_t)2 * plen * 8);
            prefix_cache.v_sc[f].resize((size_t)2 * plen * 8);
            prefix_cache.qsa_k_raw[f].resize(128 * 128);
            prefix_cache.qsa_k_cmp[f].resize((size_t)n_grp * 128);
            for (int h = 0; h < 2; ++h) {
                if (vram_len > 0) {
                    CUDA_CHECK(cudaMemcpy(prefix_cache.k_q8[f].data() + (size_t)h * plen * 256,
                        cache.k_q8[f] + (size_t)h * cache.kv_vram_cap * 256, (size_t)vram_len * 256, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(prefix_cache.v_q8[f].data() + (size_t)h * plen * 256,
                        cache.v_q8[f] + (size_t)h * cache.kv_vram_cap * 256, (size_t)vram_len * 256, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(prefix_cache.k_sc[f].data() + (size_t)h * plen * 8,
                        cache.k_sc[f] + (size_t)h * cache.kv_vram_cap * 8, (size_t)vram_len * 8 * sizeof(__half), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(prefix_cache.v_sc[f].data() + (size_t)h * plen * 8,
                        cache.v_sc[f] + (size_t)h * cache.kv_vram_cap * 8, (size_t)vram_len * 8 * sizeof(__half), cudaMemcpyDeviceToHost));
                }
                if (uva_len > 0) {
                    std::memcpy(prefix_cache.k_q8[f].data() + ((size_t)h * plen + vram_len) * 256,
                        cache.k_q8_uva[f] + (size_t)h * cache.kv_uva_cap * 256, (size_t)uva_len * 256);
                    std::memcpy(prefix_cache.v_q8[f].data() + ((size_t)h * plen + vram_len) * 256,
                        cache.v_q8_uva[f] + (size_t)h * cache.kv_uva_cap * 256, (size_t)uva_len * 256);
                    std::memcpy(prefix_cache.k_sc[f].data() + ((size_t)h * plen + vram_len) * 8,
                        cache.k_sc_uva[f] + (size_t)h * cache.kv_uva_cap * 8, (size_t)uva_len * 8 * sizeof(__half));
                    std::memcpy(prefix_cache.v_sc[f].data() + ((size_t)h * plen + vram_len) * 8,
                        cache.v_sc_uva[f] + (size_t)h * cache.kv_uva_cap * 8, (size_t)uva_len * 8 * sizeof(__half));
                }
            }
            CUDA_CHECK(cudaMemcpy(prefix_cache.qsa_k_raw[f].data(), cache.qsa_k_raw[f], 128 * 128 * 2, cudaMemcpyDeviceToHost));
            if (n_grp > 0) {
                CUDA_CHECK(cudaMemcpy(prefix_cache.qsa_k_cmp[f].data(), cache.qsa_k_cmp[f], (size_t)n_grp * 128 * 2, cudaMemcpyDeviceToHost));
            }
        }
        prefix_cache.has_df = dflash.enabled;
        prefix_cache.df_ctx_len = dflash.enabled ? dflash.ctx_len : 0;
        if (dflash.enabled) {
            size_t df_n = (size_t)DF_SLIDING_WIN * DF_KV_HEADS * DF_HEAD_DIM;
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                prefix_cache.df_k[l].resize(df_n);
                prefix_cache.df_v[l].resize(df_n);
                CUDA_CHECK(cudaMemcpy(prefix_cache.df_k[l].data(), dflash.d_k_cache[l], df_n * 2, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(prefix_cache.df_v[l].data(), dflash.d_v_cache[l], df_n * 2, cudaMemcpyDeviceToHost));
            }
        }
        prefix_cache.valid = true;
    }

    void restore_prefix_snapshot() {
        int plen = prefix_cache.prefix_len;
        int vram_len = std::min(plen, cache.kv_vram_cap);
        int uva_len  = std::max(0, plen - cache.kv_vram_cap);
        if (uva_len > 0) CUDA_CHECK(cudaStreamSynchronize(stream));
        ple_cpu.set_ctx(prefix_cache.ple_p1, prefix_cache.ple_p2);
        CUDA_CHECK(cudaMemcpyAsync(cache.ple_conv, prefix_cache.ple_conv.data(), 9 * CH * 2, cudaMemcpyHostToDevice, stream));
        for (int g = 0; g < 40; ++g) {
            if (!cache.gdn_conv[g]) continue;
            CUDA_CHECK(cudaMemcpyAsync(cache.gdn_conv[g], prefix_cache.gdn_conv[g].data(), 3 * CH * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(cache.gdn_rec[g], prefix_cache.gdn_rec[g].data(), (size_t)32 * 128 * 128 * 4, cudaMemcpyHostToDevice, stream));
        }
        int n_grp = (plen + 3) / 4;
        for (int f = 0; f < 10; ++f) {
            for (int h = 0; h < 2; ++h) {
                if (vram_len > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(cache.k_q8[f] + (size_t)h * cache.kv_vram_cap * 256,
                        prefix_cache.k_q8[f].data() + (size_t)h * plen * 256, (size_t)vram_len * 256, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(cache.v_q8[f] + (size_t)h * cache.kv_vram_cap * 256,
                        prefix_cache.v_q8[f].data() + (size_t)h * plen * 256, (size_t)vram_len * 256, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(cache.k_sc[f] + (size_t)h * cache.kv_vram_cap * 8,
                        prefix_cache.k_sc[f].data() + (size_t)h * plen * 8, (size_t)vram_len * 8 * sizeof(__half), cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(cache.v_sc[f] + (size_t)h * cache.kv_vram_cap * 8,
                        prefix_cache.v_sc[f].data() + (size_t)h * plen * 8, (size_t)vram_len * 8 * sizeof(__half), cudaMemcpyHostToDevice, stream));
                }
                if (uva_len > 0) {
                    std::memcpy(cache.k_q8_uva[f] + (size_t)h * cache.kv_uva_cap * 256,
                        prefix_cache.k_q8[f].data() + ((size_t)h * plen + vram_len) * 256, (size_t)uva_len * 256);
                    std::memcpy(cache.v_q8_uva[f] + (size_t)h * cache.kv_uva_cap * 256,
                        prefix_cache.v_q8[f].data() + ((size_t)h * plen + vram_len) * 256, (size_t)uva_len * 256);
                    std::memcpy(cache.k_sc_uva[f] + (size_t)h * cache.kv_uva_cap * 8,
                        prefix_cache.k_sc[f].data() + ((size_t)h * plen + vram_len) * 8, (size_t)uva_len * 8 * sizeof(__half));
                    std::memcpy(cache.v_sc_uva[f] + (size_t)h * cache.kv_uva_cap * 8,
                        prefix_cache.v_sc[f].data() + ((size_t)h * plen + vram_len) * 8, (size_t)uva_len * 8 * sizeof(__half));
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(cache.qsa_k_raw[f], prefix_cache.qsa_k_raw[f].data(), 128 * 128 * 2, cudaMemcpyHostToDevice, stream));
            if (n_grp > 0) {
                CUDA_CHECK(cudaMemcpyAsync(cache.qsa_k_cmp[f], prefix_cache.qsa_k_cmp[f].data(), (size_t)n_grp * 128 * 2, cudaMemcpyHostToDevice, stream));
            }
            if (n_grp < cache.max_groups) {
                CUDA_CHECK(cudaMemsetAsync(cache.qsa_k_cmp[f] + (size_t)n_grp * 128, 0,
                    (size_t)(cache.max_groups - n_grp) * 128 * 2, stream));
            }
        }
        if (dflash.enabled && prefix_cache.has_df) {
            size_t df_n = (size_t)DF_SLIDING_WIN * DF_KV_HEADS * DF_HEAD_DIM;
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                CUDA_CHECK(cudaMemcpyAsync(dflash.d_k_cache[l], prefix_cache.df_k[l].data(), df_n * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(dflash.d_v_cache[l], prefix_cache.df_v[l].data(), df_n * 2, cudaMemcpyHostToDevice, stream));
            }
            dflash.ctx_len = prefix_cache.df_ctx_len;
        } else if (dflash.enabled) {
            dflash.reset(stream);
        }
        cache.seen_tokens = plen;
        prefix_cache_hits++;
    }

    int prefill(const std::vector<int64_t>& prompt_ids, const SamplingParams& sp, const std::unordered_map<int, int>& token_counts, std::mt19937_64& rng, zako_grammar::JsonGrammarMask* grammar = nullptr) {
        static constexpr int CONTEXT_SAFETY_MARGIN = 16;
        int max_prompt_len = std::max(1, cache.max_seq - CONTEXT_SAFETY_MARGIN);
        if (prompt_ids.empty() || (int)prompt_ids.size() >= max_prompt_len) {
            fprintf(stderr, "[ERROR] Context overflow: prompt_len=%zu >= max_seq-%d (%d)\n",
                    prompt_ids.size(), CONTEXT_SAFETY_MARGIN, max_prompt_len);
            return -1;
        }
        int total = (int)prompt_ids.size();
        int start_off = 0;
        bool cache_hit = false;
        if (prefix_cache_enabled && prefix_cache.valid && total > prefix_cache.prefix_len &&
            std::equal(prefix_cache.tokens.begin(), prefix_cache.tokens.end(), prompt_ids.begin())) {
            restore_prefix_snapshot();
            start_off = prefix_cache.prefix_len;
            cache_hit = true;
        } else {
            cache.reset();
            ple_cpu.reset_ctx();
            dflash.reset(stream);
        }
        CUDA_CHECK(cudaMemsetAsync(d_exp_counts, 0, 40 * 256 * 4, stream));
        exp_counts_pin_primed = false;

        bool want_snapshot = prefix_cache_enabled && prefix_cache_fits(total - 1) && (!cache_hit || (total - 1 - prefix_cache.prefix_len) >= 2048);
        int snap_boundary = want_snapshot
            ? ((total - 1 >= MAX_CHUNK) ? (((total - 1) / MAX_CHUNK) * MAX_CHUNK) : (total - 1))
            : total;
        if (dump_dflash_fp) dump_dflash_seq_start();
        int df_win_start = dump_dflash_fp ? 0 : std::max(0, total - DF_SLIDING_WIN);

        // Wave 10: Double-buffered async CPU embed/PLE thread overlapping 100% with GPU run_body
        // Wave 18: Streaming TC DFlash2 tap accumulation removes MAX_CHUNK=128 clamp for non-dump prefill!
        std::vector<std::pair<int,int>> chunks;
        for (int off = start_off; off < total; ) {
            int step_cap = pf_chunk;
            if (dflash.enabled && dump_dflash_fp) {
                if (off >= df_win_start) step_cap = MAX_CHUNK;
                else if (off + step_cap > df_win_start) step_cap = df_win_start - off;
            }
            if (want_snapshot && off < snap_boundary && off + step_cap > snap_boundary) {
                step_cap = snap_boundary - off;
            }
            int chunk = std::min(step_cap, total - off);
            chunks.push_back({off, chunk});
            off += chunk;
        }
        cudaEvent_t h2d_ev[2] = {nullptr, nullptr};
        if (chunks.size() > 1) {
            CUDA_CHECK(cudaEventCreateWithFlags(&h2d_ev[0], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&h2d_ev[1], cudaEventDisableTiming));
        }
        uint16_t* x_buf[2] = {h_x_emb_pin, h_x_emb_alt};
        uint16_t* p_buf[2] = {h_ple_emb_pin, h_ple_emb_alt};

        auto t_pf_all0 = std::chrono::steady_clock::now();
        double pf_cpu_s = 0.0;
        bool slot_in_use[2] = {false, false};
        std::thread prefetch_thr;

        if (!chunks.empty()) {
            auto tc0 = std::chrono::steady_clock::now();
            ple_cpu.lookup_bf16_overlapped(prompt_ids.data() + chunks[0].first, chunks[0].second, p_buf[0], [&]() {
                embed_cpu.lookup_bf16(prompt_ids.data() + chunks[0].first, chunks[0].second, x_buf[0]);
            });
            pf_cpu_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
        }
        for (size_t ci = 0; ci < chunks.size(); ++ci) {
            int off = chunks[ci].first;
            int chunk = chunks[ci].second;
            int slot = (int)(ci & 1);
            bool is_last = (ci + 1 == chunks.size());
            if (prefetch_thr.joinable()) {
                auto tw0 = std::chrono::steady_clock::now();
                prefetch_thr.join();
                pf_cpu_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
            }
            CUDA_CHECK(cudaMemcpyAsync(d_x_emb, x_buf[slot], (size_t)chunk * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, p_buf[slot], (size_t)chunk * H * 2, cudaMemcpyHostToDevice, stream));
            if (h2d_ev[slot]) {
                CUDA_CHECK(cudaEventRecord(h2d_ev[slot], stream));
                slot_in_use[slot] = true;
            }
            if (debug_norms && off == 0) {
                double xn = 0, pn = 0;
                for (int i = 0; i < H; ++i) {
                    double xv = bf16_to_f32_cpu(x_buf[slot][i]); xn += xv * xv;
                    double pv = bf16_to_f32_cpu(p_buf[slot][i]); pn += pv * pv;
                }
                fprintf(stderr, "DBG x_emb[0,:4]: [%.5f, %.5f, %.5f, %.5f] norm=%.5f\n",
                        bf16_to_f32_cpu(x_buf[slot][0]), bf16_to_f32_cpu(x_buf[slot][1]), bf16_to_f32_cpu(x_buf[slot][2]), bf16_to_f32_cpu(x_buf[slot][3]), std::sqrt(xn));
                fprintf(stderr, "DBG ple_emb[0,:4]: [%.5f, %.5f, %.5f, %.5f] norm=%.5f\n",
                        bf16_to_f32_cpu(p_buf[slot][0]), bf16_to_f32_cpu(p_buf[slot][1]), bf16_to_f32_cpu(p_buf[slot][2]), bf16_to_f32_cpu(p_buf[slot][3]), std::sqrt(pn));
            }
            if (ci + 1 < chunks.size()) {
                int next_off = chunks[ci + 1].first;
                int next_len = chunks[ci + 1].second;
                int next_slot = (int)((ci + 1) & 1);
                if (slot_in_use[next_slot]) {
                    CUDA_CHECK(cudaEventSynchronize(h2d_ev[next_slot]));
                }
                prefetch_thr = std::thread([this, &prompt_ids, next_off, next_len, xb = x_buf[next_slot], pb = p_buf[next_slot]]() {
                    ple_cpu.lookup_bf16_overlapped(prompt_ids.data() + next_off, next_len, pb, [&]() {
                        embed_cpu.lookup_bf16(prompt_ids.data() + next_off, next_len, xb);
                    });
                });
            }
            static bool prof_pf = (std::getenv("ZAKO_PROF_PF") != nullptr);
            bool use_df_tc = (dflash.enabled && !dump_dflash_fp && (off + chunk > df_win_start));
            int df_tap_skip = use_df_tc ? std::max(0, df_win_start - off) : -1;
            int df_tap_n    = use_df_tc ? (chunk - df_tap_skip) : 0;
            run_body(chunk, cache.seen_tokens, nullptr, is_last, false, prof_pf && ci == 0, 0, df_tap_skip, df_tap_n);
            if (use_df_tc) {
                // Committed inside run_body() before lm_head (d_df_ctx_f32 aliases d_logits with 0 extra VRAM)
            } else if (dflash.enabled && (off + chunk > df_win_start)) {
                dflash.commit_ctx(chunk, nullptr, cache.seen_tokens, stream, 0);
                if (dump_dflash_fp) dump_dflash_tokens(prompt_ids.data() + off, chunk, 1);
            }
            cache.seen_tokens += chunk;
            if (want_snapshot && cache.seen_tokens == snap_boundary) {
                save_prefix_snapshot(prompt_ids.data(), snap_boundary);
            }
        }
        if (prefetch_thr.joinable()) prefetch_thr.join();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        double pf_wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf_all0).count();
        if (h2d_ev[0]) { cudaEventDestroy(h2d_ev[0]); cudaEventDestroy(h2d_ev[1]); }
        if (total >= 256) fprintf(stderr, "[PREFILL %d] cache_hit=%d start=%d cpu_emb_ple=%.3fs wall=%.3fs (wall_tps=%.1f)\n", total, (int)cache_hit, start_off, pf_cpu_s, pf_wall_s, (double)total / std::max(1e-6, pf_wall_s));
        bool in_think = sp.detect_in_think_from_prompt(prompt_ids);
        return sample_next_token(sp, token_counts, rng, in_think, grammar);
    }

    void capture_decode_graph() {
        if (graph_ready) return;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, H * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, H * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, 4, cudaMemcpyHostToDevice, stream));
        run_body(1, 0, d_pos_t1, true);
        CUDA_CHECK(cudaMemcpyAsync(h_out_tok_pin, d_out_tok, 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamEndCapture(stream, &decode_graph));
        CUDA_CHECK(cudaGraphInstantiate(&decode_graph_exec, decode_graph, nullptr, nullptr, 0));
        graph_ready = true;
    }

    // Single-token decode step (100% CUDA-Graph accelerated — 1 single graph launch/tok!)
    double acc_emb_s = 0.0, acc_ple_s = 0.0, acc_gpu_s = 0.0;
    int acc_steps = 0;

    int decode_step(int64_t tok_id, const SamplingParams& sp, const std::unordered_map<int, int>& token_counts, std::mt19937_64& rng, bool use_graph = true, bool in_think = false, zako_grammar::JsonGrammarMask* grammar = nullptr) {
        if (cache.seen_tokens >= cache.max_seq) return -1;
        auto t0 = std::chrono::steady_clock::now();
        ple_cpu.lookup_bf16_overlapped(&tok_id, 1, h_ple_emb_pin, [&]() {
            embed_cpu.lookup_bf16(&tok_id, 1, h_x_emb_pin);
        });
        auto t1 = std::chrono::steady_clock::now();
        auto t2 = std::chrono::steady_clock::now();
        *h_pos_pin = cache.seen_tokens;

        int out_tok;
        const bool use_grammar = (grammar != nullptr && grammar->mode() != zako_grammar::GrammarMode::NONE);
        const bool raw_need_sample = !(sp.effective_temperature(in_think) <= 1e-6f && !sp.has_penalties());
        const bool need_sample = raw_need_sample || use_grammar;
        if (raw_need_sample && !spec_sample_graphs_ready) capture_spec_sample_graphs();
        if (use_graph) {
            if (!graph_ready) capture_decode_graph();
            CUDA_CHECK(cudaGraphLaunch(decode_graph_exec, stream));
            if (!need_sample) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                out_tok = *h_out_tok_pin;
            } else {
                out_tok = sample_next_token(sp, token_counts, rng, in_think, grammar);
            }
        } else {
            CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, 4, cudaMemcpyHostToDevice, stream));
            run_body(1, 0, d_pos_t1, true);
            out_tok = sample_next_token(sp, token_counts, rng, in_think, grammar);
        }
        auto t3 = std::chrono::steady_clock::now();
        acc_emb_s += std::chrono::duration<double>(t1 - t0).count();
        acc_ple_s += std::chrono::duration<double>(t2 - t1).count();
        acc_gpu_s += std::chrono::duration<double>(t3 - t2).count();
        acc_steps++;
        cache.seen_tokens += 1;
        return out_tok;
    }

    void commit_verify_body(int n_acc, const int* d_base_pos) {
        if (dflash.enabled) {
            // Wave 15A: Overlap DFlash2 ctx commit on stream2 behind PLE + 30 GDN commit kernels on stream!
            CUDA_CHECK(cudaEventRecord(ev1, stream));
            CUDA_CHECK(cudaStreamWaitEvent(stream2, ev1, 0));
            dflash.commit_ctx(n_acc, d_base_pos, 0, stream2, 0);
            CUDA_CHECK(cudaEventRecord(ev2, stream2));
        }
        qwen4_ple_conv_commit_sm120_kernel<<<(CH + 255) / 256, 256, 0, stream>>>(
            cache.ple_conv, d_ver_ple_gv_norm, n_acc, CH);
        for (int li = 0; li < 40; ++li) {
            if (layers[li].is_full_attn) continue;
            int gi = gdn_idx_of[li];
            const LayerGPU& L = layers[li];
            qwen4_gdn_conv1d_commit_sm120_kernel<<<(CH + 255) / 256, 256, 0, stream>>>(
                cache.gdn_conv[li], d_ver_gdn_qkv[gi], n_acc, CH);
            qwen4_gdn_recurrence_reg_commit_sm120_kernel<<<dim3(4, 32), 128, 0, stream>>>(
                d_ver_gdn_conv[gi],
                d_ver_gdn_ab[gi] + (size_t)MAX_VERIFY_T * 32,
                d_ver_gdn_ab[gi],
                L.d_A_exp_neg, L.d_dt_bias, cache.gdn_rec[li], n_acc);
        }
        if (dflash.enabled) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, ev2, 0));
        }
    }

    void capture_spec_graphs() {
        if (spec_graphs_ready) return;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto cap = [&](auto fn) -> cudaGraphExec_t {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ex = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            fn();
            CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            CUDA_CHECK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
            return ex;
        };

        // 0. Verify T=4 graph
        graph_ver_t4 = cap([&]() {
            CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, (size_t)4 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, (size_t)4 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, (size_t)4 * 4, cudaMemcpyHostToDevice, stream));
            run_body(4, 0, d_pos_t1, true, true);
            CUDA_CHECK(cudaMemcpyAsync(h_out_tok_pin, d_out_tok, (size_t)4 * 4, cudaMemcpyDeviceToHost, stream));
        });

        // 1. Verify T=8 graph
        graph_ver_t8 = cap([&]() {
            CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, (size_t)8 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, (size_t)8 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, (size_t)8 * 4, cudaMemcpyHostToDevice, stream));
            run_body(8, 0, d_pos_t1, true, true);
            CUDA_CHECK(cudaMemcpyAsync(h_out_tok_pin, d_out_tok, (size_t)8 * 4, cudaMemcpyDeviceToHost, stream));
        });

        // 1b. Verify T=12 graph (Wave 15A: 2-hop chained DFlash2 & fused suffix+DFlash2!)
        graph_ver_t12 = cap([&]() {
            CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, (size_t)12 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, (size_t)12 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, (size_t)12 * 4, cudaMemcpyHostToDevice, stream));
            run_body(12, 0, d_pos_t1, true, true);
            CUDA_CHECK(cudaMemcpyAsync(h_out_tok_pin, d_out_tok, (size_t)12 * 4, cudaMemcpyDeviceToHost, stream));
        });

        // 2. Verify T=16 graph
        graph_ver_t16 = cap([&]() {
            CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, (size_t)16 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, (size_t)16 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, (size_t)16 * 4, cudaMemcpyHostToDevice, stream));
            run_body(16, 0, d_pos_t1, true, true);
            CUDA_CHECK(cudaMemcpyAsync(h_out_tok_pin, d_out_tok, (size_t)16 * 4, cudaMemcpyDeviceToHost, stream));
        });

        // 2b-2d. Skip capturing unused T=32/64/128 verify graphs when MAX_VERIFY_T <= 16 (saves ~70 MiB VRAM!)
        if constexpr (MAX_VERIFY_T >= 32) {
            graph_ver_t32 = cap([&]() {
                CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, (size_t)32 * H * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, (size_t)32 * H * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, (size_t)32 * 4, cudaMemcpyHostToDevice, stream));
                run_body(32, 0, d_pos_t1, true, true);
                CUDA_CHECK(cudaMemcpyAsync(h_out_tok_pin, d_out_tok, (size_t)32 * 4, cudaMemcpyDeviceToHost, stream));
            });
        }
        if constexpr (MAX_VERIFY_T >= 64) {
            graph_ver_t64 = cap([&]() {
                CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, (size_t)64 * H * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, (size_t)64 * H * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, (size_t)64 * 4, cudaMemcpyHostToDevice, stream));
                run_body(64, 0, d_pos_t1, true, true);
                CUDA_CHECK(cudaMemcpyAsync(h_out_tok_pin, d_out_tok, (size_t)64 * 4, cudaMemcpyDeviceToHost, stream));
            });
        }
        if constexpr (MAX_VERIFY_T >= 128) {
            graph_ver_t128 = cap([&]() {
                CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, (size_t)128 * H * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, (size_t)128 * H * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, (size_t)128 * 4, cudaMemcpyHostToDevice, stream));
                run_body(128, 0, d_pos_t1, true, true);
                CUDA_CHECK(cudaMemcpyAsync(h_out_tok_pin, d_out_tok, (size_t)128 * 4, cudaMemcpyDeviceToHost, stream));
            });
        }

        // 3. DFlash2 Greedy Draft graphs (Wave 15A: fused L2-hot tile Top-16, zero d_logits traffic, pos_offset support!)
        if (dflash.enabled) {
            auto cap_df_greedy = [&](int n_draft) -> cudaGraphExec_t {
                return cap([&]() {
                    CUDA_CHECK(cudaMemcpyAsync(dflash.d_anchor_emb, dflash.h_anchor_emb_pin, H * 2, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(dflash.d_anchor_tok, dflash.h_anchor_tok_pin, 8, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(dflash.d_ctx_len, dflash.h_ctx_len_pin, 4, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(dflash.d_pos_off, dflash.h_pos_off_pin, 4, cudaMemcpyHostToDevice, stream));
                    dflash.run_transformer(dflash.d_ctx_len, 0, stream, dflash.d_pos_off, 0, n_draft + 1);
                    static int df_lm_tc = std::getenv("ZAKO_TC_LM") ? (std::atoi(std::getenv("ZAKO_TC_LM")) <= 7) : 1;
                    if (df_lm_tc) {
                        run_lm_head_topk16_tc(dflash.d_xn + H, dflash.d_top16_v, dflash.d_top16_i, n_draft);
                        dflash.finish_draft_from_top16(n_draft, stream);
                    } else {
                        run_lm_head_batched(dflash.d_xn + H, d_logits, n_draft);
                        dflash.finish_draft(d_logits, VOCAB, stream, n_draft);
                    }
                    CUDA_CHECK(cudaMemcpyAsync(dflash.h_out_block_pin, dflash.d_out_block, 8 * 8, cudaMemcpyDeviceToHost, stream));
                });
            };
            graph_df_draft    = cap_df_greedy(7);
            graph_df_draft_n4 = cap_df_greedy(4);
            graph_df_draft_t4 = cap_df_greedy(3);
        }

        // 4. Commit graphs for n_acc = 1..16
        for (int n_acc = 1; n_acc <= MAX_COMMIT_GRAPH; ++n_acc) {
            graph_commit[n_acc - 1] = cap([&]() {
                CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, 4, cudaMemcpyHostToDevice, stream));
                commit_verify_body(n_acc, d_pos_t1);
            });
        }
        if constexpr (MAX_VERIFY_T >= 32) {
            graph_commit_32 = cap([&]() {
                CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, 4, cudaMemcpyHostToDevice, stream));
                commit_verify_body(32, d_pos_t1);
            });
        }
        if constexpr (MAX_VERIFY_T >= 64) {
            graph_commit_64 = cap([&]() {
                CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, 4, cudaMemcpyHostToDevice, stream));
                commit_verify_body(64, d_pos_t1);
            });
        }
        if constexpr (MAX_VERIFY_T >= 128) {
            graph_commit_128 = cap([&]() {
                CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, 4, cudaMemcpyHostToDevice, stream));
                commit_verify_body(128, d_pos_t1);
            });
        }
        spec_graphs_ready = true;
        fprintf(stderr, "[zako-lamq] Captured CUDA Graphs: T=8 verify, T=16 verify%s, commit[1..%d]\n",
                dflash.enabled ? ", DFlash2 draft" : "", MAX_COMMIT_GRAPH);
    }

    void capture_spec_sample_graphs() {
        if (spec_sample_graphs_ready) return;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto cap = [&](auto fn) -> cudaGraphExec_t {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ex = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            fn();
            CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            CUDA_CHECK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
            return ex;
        };
        graph_ver_t4_logits = cap([&]() {
            CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, (size_t)4 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, (size_t)4 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, (size_t)4 * 4, cudaMemcpyHostToDevice, stream));
            run_body(4, 0, d_pos_t1, true, true, false, /*need_logits=*/1);
        });
        graph_ver_t8_logits = cap([&]() {
            CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, (size_t)8 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, (size_t)8 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, (size_t)8 * 4, cudaMemcpyHostToDevice, stream));
            run_body(8, 0, d_pos_t1, true, true, false, /*need_logits=*/1);
        });
        graph_ver_t4_topk32 = cap([&]() {
            CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, (size_t)4 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, (size_t)4 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, (size_t)4 * 4, cudaMemcpyHostToDevice, stream));
            run_body(4, 0, d_pos_t1, true, true, false, /*need_logits=*/2);
            CUDA_CHECK(cudaMemcpyAsync(h_scand_v_pin, d_scand_v, (size_t)4 * 32 * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_scand_i_pin, d_scand_i, (size_t)4 * 32 * sizeof(int), cudaMemcpyDeviceToHost, stream));
        });
        graph_ver_t8_topk32 = cap([&]() {
            CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, (size_t)8 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, (size_t)8 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, (size_t)8 * 4, cudaMemcpyHostToDevice, stream));
            run_body(8, 0, d_pos_t1, true, true, false, /*need_logits=*/2);
            CUDA_CHECK(cudaMemcpyAsync(h_scand_v_pin, d_scand_v, (size_t)8 * 32 * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_scand_i_pin, d_scand_i, (size_t)8 * 32 * sizeof(int), cudaMemcpyDeviceToHost, stream));
        });
        spec_sample_graphs_ready = true;
        fprintf(stderr, "[zako-lamq] Captured Sampled CUDA Graphs: T=4/8 Top-32 & logits verify (DFlash2 reuses fused Top-16 graph)\n");
    }

    // O(1) Generation-Stamped 4-Gram Hash Index (eliminates O(N) linear scan at 256K ctx + 32K output!)
    struct NgramIndex {
        static constexpr int BUCKETS = 1 << 18; // 262,144 buckets (~2 MiB, O(1) generation reset)
        static constexpr int MASK = BUCKETS - 1;
        std::vector<int32_t> head_pos;
        std::vector<uint32_t> head_gen;
        std::vector<int32_t> prev;
        uint32_t gen = 1;

        NgramIndex() : head_pos(BUCKETS, -1), head_gen(BUCKETS, 0) {}

        static inline uint32_t hash4(int64_t g0, int64_t g1, int64_t g2, int64_t g3) {
            uint64_t h = (uint64_t)g0 * 0x9e3779b97f4a7c15ULL;
            h ^= (uint64_t)g1 * 0xbf58476d1ce4e5b9ULL;
            h = (h ^ (h >> 30)) * 0x94d049bb133111ebULL;
            h ^= (uint64_t)g2 * 0x9e3779b97f4a7c15ULL;
            h = (h ^ (h >> 27)) * 0xbf58476d1ce4e5b9ULL;
            h ^= (uint64_t)g3;
            h ^= h >> 31;
            return (uint32_t)(h & MASK);
        }

        void reset_from(const std::vector<int64_t>& hist) {
            if (++gen == 0) {
                std::fill(head_gen.begin(), head_gen.end(), 0u);
                gen = 1;
            }
            prev.clear();
            prev.reserve(hist.size() + 4096);
            int n = (int)hist.size();
            for (int i = 0; i < n; ++i) {
                if (i >= 3) {
                    uint32_t b = hash4(hist[i - 3], hist[i - 2], hist[i - 1], hist[i]);
                    int32_t old = (head_gen[b] == gen) ? head_pos[b] : -1;
                    prev.push_back(old);
                    head_gen[b] = gen;
                    head_pos[b] = i;
                } else {
                    prev.push_back(-1);
                }
            }
        }

        inline void push(const std::vector<int64_t>& hist) {
            int i = (int)hist.size() - 1;
            if (i >= 3) {
                uint32_t b = hash4(hist[i - 3], hist[i - 2], hist[i - 1], hist[i]);
                int32_t old = (head_gen[b] == gen) ? head_pos[b] : -1;
                prev.push_back(old);
                head_gen[b] = gen;
                head_pos[b] = i;
            } else {
                prev.push_back(-1);
            }
        }
    } ngram_idx;

    // O(1) 4-gram Prompt Lookup with periodic/verbatim wrap (returns total block size 8..128, or 0 if no hit)
    static int lookup_ngram_draft(const std::vector<int64_t>& hist, const NgramIndex& idx, int64_t cur_tok, int64_t* out_draft, int max_T, int streak, int rem_new,
                                  int* out_ctx = nullptr, int* out_avail = nullptr, bool* out_periodic = nullptr) {
        int n = (int)hist.size();
        if (n < 8) return 0;
        int best_ctx = 0;
        int best_i = -1;
        int64_t g3 = hist[n - 1], g2 = hist[n - 2], g1 = hist[n - 3], g0 = hist[n - 4];
        uint32_t b = NgramIndex::hash4(g0, g1, g2, g3);
        int i = (idx.head_gen[b] == idx.gen) ? idx.head_pos[b] : -1;
        if (i == n - 1) i = idx.prev[i];
        int hops = 0;
        while (i >= 3 && hops < 64) {
            if (hist[i] == g3 && hist[i - 1] == g2 && hist[i - 2] == g1 && hist[i - 3] == g0) {
                int ctx = 4;
                int max_c = std::min(32, i + 1);
                while (ctx < max_c && hist[i - ctx] == hist[n - 1 - ctx]) ++ctx;
                if (ctx > best_ctx) {
                    best_ctx = ctx;
                    best_i = i;
                    if (best_ctx >= 24) break;
                }
            }
            i = idx.prev[i];
            ++hops;
        }
        if (best_i < 0) return 0;
        int avail = (n - 1) - best_i;
        if (avail <= 0) return 0;
        bool is_periodic = (best_ctx >= 6 && best_i + avail == n - 1);
        int target_T = 8;
        if (max_T >= 128 && best_ctx >= 6 && (avail >= 64 || is_periodic || streak >= 1) && rem_new >= 64) target_T = 128;
        else if (max_T >= 64 && best_ctx >= 6 && (avail >= 32 || is_periodic || streak >= 1) && rem_new >= 32) target_T = 64;
        else if (max_T >= 32 && best_ctx >= 5 && (avail >= 16 || is_periodic || streak >= 1) && rem_new >= 16) target_T = 32;
        else if (max_T >= 16 && (avail >= 11 || is_periodic || (avail >= 8 && streak >= 1)) && rem_new >= 10) target_T = 16;
        else if (max_T >= 12 && avail >= 8 && rem_new >= 8) target_T = 12;
        out_draft[0] = cur_tok;
        for (int k = 1; k < target_T; ++k) {
            out_draft[k] = (k <= avail) ? hist[best_i + k] : out_draft[k - avail];
        }
        if (out_ctx) *out_ctx = best_ctx;
        if (out_avail) *out_avail = avail;
        if (out_periodic) *out_periodic = is_periodic;
        return target_T;
    }

    struct SpecStats {
        int steps = 0;
        int total_emitted = 0;
        int lookup_hits = 0;
        int dflash_steps = 0;
        int ar_steps = 0;
        double draft_ms = 0.0;
        double emb_ms = 0.0;
        double verify_ms = 0.0;
        double commit_ms = 0.0;
        double ar_ms = 0.0;
        double adapt_ms = 0.0;
    };

    void run_spec_decode(
        const std::vector<int64_t>& prompt_ids,
        int first_tok, int n_gen,
        const std::string& spec_mode,
        const SamplingParams& sp,
        std::unordered_map<int, int>& token_counts,
        std::mt19937_64& rng,
        const std::vector<int>& stop_ids,
        std::vector<int>& out,
        SpecStats& st,
        std::function<void(const int*, int)> on_tokens = nullptr,
        bool force_structured = false,
        std::function<bool()> cancel_cb = nullptr
    ) {
        if (!spec_graphs_ready) capture_spec_graphs();
        if (!graph_ready) capture_decode_graph();
        if (!sp.is_greedy_unpenalized() && !spec_sample_graphs_ready) capture_spec_sample_graphs();
        auto is_stop = [&](int t) {
            if (!stop_ids.empty()) {
                for (int sid : stop_ids) if (t == sid) return true;
                return false;
            }
            return sp.stop_on_eos && (t == 248046 || t == 248044 || t == 151645 || t == 151643);
        };

        std::vector<int64_t> hist = prompt_ids;
        hist.push_back(first_tok);
        if (spec_mode == "hybrid" || spec_mode == "lookup") ngram_idx.reset_from(hist);
        int cur_tok = first_tok;
        bool use_lookup = (spec_mode == "hybrid" || spec_mode == "lookup");
        bool use_dflash = (spec_mode == "hybrid" || spec_mode == "dflash2") && dflash.enabled;
        bool need_sample = !sp.is_greedy_unpenalized();
        bool in_think = sp.detect_in_think_from_prompt(prompt_ids);
        sp.update_think_state(in_think, first_tok);
        const float filter_temp = (sp.think_temperature >= 0.0f)
            ? std::max(sp.temperature, sp.think_temperature)
            : sp.temperature;
        int64_t draft[MAX_VERIFY_T];
        int lookup_streak = 0;
        int ar_probe_fail_streak = 0;
        int prev_df_acc = 0;
        bool commit_pending = false;
        bool spec_adapted = false;
        static int env_chain_t = std::getenv("ZAKO_CHAIN_T") ? std::atoi(std::getenv("ZAKO_CHAIN_T")) : 8; // 8=default(1-hop+T16 lookup), 12=max12, 16=max16
        static int env_fuse_ngram = std::getenv("ZAKO_FUSE_NGRAM") ? std::atoi(std::getenv("ZAKO_FUSE_NGRAM")) : 1;
        bw_contract::AdaptiveSpecCostModel cost_model;
        if (!need_sample && env_chain_t != 8) {
            const int cw4[4] = {4, 8, 12, 16};
            const int cw3[3] = {4, 8, 12};
            if (env_chain_t == 12) {
                cost_model.init_for_profile(bw_contract::HardwareProfile::rtx5070ti_16gb(), /*is_lamq=*/true, /*sampled=*/false, cw3, 3);
            } else {
                cost_model.init_for_profile(bw_contract::HardwareProfile::rtx5070ti_16gb(), /*is_lamq=*/true, /*sampled=*/false, cw4, 4);
            }
        } else {
            cost_model.init_for_profile(bw_contract::HardwareProfile::rtx5070ti_16gb(), /*is_lamq=*/true, /*sampled=*/need_sample);
        }
        {
            int si = need_sample ? 1 : 0;
            double vram_frac = (double)total_experts_vram / std::max(1, total_experts_vram + total_experts_uva);
            float uva_excess = (float)std::max(0.0, 0.95 - vram_frac);
            // Context-length adjustment for FA/KV scan latency (including >16K UVA KV spill).
            float ctx_ar_add = std::min(7.0f, (float)std::max(0, cache.seen_tokens - 2048) * 0.00011f);
            float kv_uva_add = (cache.seen_tokens > cache.kv_vram_cap)
                ? std::min(8.0f, (float)(cache.seen_tokens - cache.kv_vram_cap) * 0.00018f) : 0.0f;
            if (hw_lat_init[si]) {
                cost_model.ar_ms = hw_ar_ms[si] + ctx_ar_add + 0.5f * kv_uva_add;
                cost_model.df_ms[1] = hw_df8_ms[si] + ctx_ar_add + kv_uva_add;
                cost_model.df_ms[0] = std::max(hw_df4_ms[si] + ctx_ar_add + 0.7f * kv_uva_add, cost_model.df_ms[1] * 0.82f);
                if (cost_model.num_widths >= 3) {
                    cost_model.df_ms[2] = (hw_df12_ms[si] > 1.0f ? hw_df12_ms[si] : hw_df8_ms[si] * 1.24f) + ctx_ar_add + 1.2f * kv_uva_add;
                }
                if (cost_model.num_widths >= 4) {
                    cost_model.df_ms[3] = (hw_df16_ms[si] > 1.0f ? hw_df16_ms[si] : hw_df8_ms[si] * 1.42f) + ctx_ar_add + 1.4f * kv_uva_add;
                }
                cost_model.lookup_ms_base = hw_lkp_base_ms[si] + ctx_ar_add + kv_uva_add;
            } else if (need_sample) {
                // Sampled decode uses CUDA-Graph AR (~12-13ms); do not inflate ar_ms prior or low-accept spec will never cut off.
                cost_model.ar_ms = 12.5f + ctx_ar_add + 0.5f * kv_uva_add;
                cost_model.df_ms[1] = cost_model.df_ms[1] * 0.88f + ctx_ar_add + kv_uva_add;
                cost_model.df_ms[0] = std::max(cost_model.df_ms[0] * 0.88f + ctx_ar_add + 0.7f * kv_uva_add, cost_model.df_ms[1] * 0.84f);
            } else if (uva_excess > 0.05f) {
                cost_model.ar_ms = cost_model.ar_ms * (1.0f + 0.70f * uva_excess) + ctx_ar_add;
                cost_model.df_ms[1] = cost_model.df_ms[1] * 0.88f * (1.0f + 1.10f * uva_excess) + ctx_ar_add;
                cost_model.df_ms[0] = std::max(cost_model.df_ms[0] * 0.88f * (1.0f + 1.50f * uva_excess) + ctx_ar_add, cost_model.df_ms[1] * 0.82f);
                if (cost_model.num_widths >= 3) cost_model.df_ms[2] = cost_model.df_ms[1] * 1.24f;
                if (cost_model.num_widths >= 4) cost_model.df_ms[3] = cost_model.df_ms[1] * 1.42f;
            } else {
                cost_model.df_ms[1] = cost_model.df_ms[1] * 0.88f + ctx_ar_add;
                cost_model.df_ms[0] = std::max(cost_model.df_ms[0] * 0.88f + ctx_ar_add, cost_model.df_ms[1] * 0.82f);
                if (cost_model.num_widths >= 3) cost_model.df_ms[2] = cost_model.df_ms[1] * 1.24f;
                if (cost_model.num_widths >= 4) cost_model.df_ms[3] = cost_model.df_ms[1] * 1.42f;
            }
            if (need_sample) {
                // Wave 17: calibrated for fused Top-32 verify graph (~24-25ms) so sampled DFlash2 does not prematurely abort to AR.
                cost_model.ar_hysteresis = 0.96f;
                cost_model.ar_probe_interval = 6;
            } else {
                // Wave 14A: calibrated for faster T=8 verify + emb/PLE overlap so greedy does not prematurely abort to AR.
                cost_model.ar_hysteresis = 0.98f;
                cost_model.ar_probe_interval = 6;
            }
            float est_miss = (last_post_swap_miss_rate >= 0.0f)
                ? std::max(0.02f, std::min(0.95f, last_post_swap_miss_rate))
                : std::max(0.08f, (float)(1.0 - vram_frac) * 0.50f);
            cost_model.expert_miss_rate_ema = est_miss;
            cost_model.base_miss_rate = est_miss;
        }

        std::vector<CandProb> draft_dists[8];
        std::vector<CandProb> p_dist;
        std::vector<CandProb> resid;
        p_dist.reserve(256);
        resid.reserve(256);

        if (need_sample && (int)out.size() < n_gen && cache.seen_tokens < cache.max_seq && !is_stop(cur_tok) && (n_gen - (int)out.size()) >= 8) {
            auto tar0 = std::chrono::steady_clock::now();
            int nt = decode_step(cur_tok, sp, token_counts, rng, graph_ready, in_think);
            if (nt >= 0) {
                sp.update_think_state(in_think, nt);
                if (dflash.enabled) {
                    dflash.commit_ctx(1, d_pos_t1, 0, stream, 0);
                    dflash.ctx_len = cache.seen_tokens;
                    if (dump_dflash_fp) { int64_t ct = cur_tok; dump_dflash_tokens(&ct, 1, 0); }
                }
                double ar_step_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - tar0).count() * 1000.0;
                cost_model.ar_ms = std::max(1.0f, std::min(500.0f, (float)ar_step_ms));
                cost_model.ar_steps_total = 1;
                out.push_back(nt);
                hist.push_back(nt); if (use_lookup) ngram_idx.push(hist);
                token_counts[nt]++;
                if (on_tokens) on_tokens(&nt, 1);
                cur_tok = nt;
                st.steps++;
                st.total_emitted++;
                st.ar_steps++;
                st.ar_ms += ar_step_ms;
            }
        }

        while ((int)out.size() < n_gen && cache.seen_tokens < cache.max_seq) {
            if (is_stop(cur_tok)) break;
            if (cancel_cb && cancel_cb()) break;

            int rem_ctx = cache.max_seq - cache.seen_tokens;
            int max_T_allowed = std::min(need_sample ? 8 : MAX_VERIFY_T, rem_ctx);
            if (max_T_allowed < 4) {
                if (commit_pending) { CUDA_CHECK(cudaStreamSynchronize(stream)); commit_pending = false; }
                int nt = decode_step(cur_tok, sp, token_counts, rng, graph_ready, in_think);
                if (nt < 0) break;
                sp.update_think_state(in_think, nt);
                out.push_back(nt);
                hist.push_back(nt); if (use_lookup) ngram_idx.push(hist);
                token_counts[nt]++;
                if (on_tokens) on_tokens(&nt, 1);
                cur_tok = nt;
                st.steps++;
                st.total_emitted++;
                continue;
            }

            // 1. Draft block (cost-model-gated lookup / DFlash2 / NOSPEC_AR)
            auto td0 = std::chrono::steady_clock::now();
            const int rem_new = n_gen - (int)out.size();
            const bool structured_out = force_structured || (!out.empty() &&
                (out[0] == 90 || out[0] == 58 || out[0] == 4913 || out[0] == 517 || out[0] == 73594 || out[0] == 4754));
            int T = 0;
            bool used_lookup = false;
            bool draft_has_q = false;
            int emb_done_cnt = 0;
            int64_t ple_p1_ov = 0, ple_p2_ov = 0;
            int lookup_ctx = 0, lookup_avail = 0;
            bool lookup_periodic = false;
            int partial_ngram_L = 0;
            if (use_lookup) {
                T = lookup_ngram_draft(hist, ngram_idx, cur_tok, draft, max_T_allowed, lookup_streak, rem_new,
                                       &lookup_ctx, &lookup_avail, &lookup_periodic);
                if (T > max_T_allowed) T = 0;
                if (T > 0) {
                    // Wave 15A: Pure suffix/n-gram when full match (avail >= 7) or periodic; partial (2..6) fuses with DFlash2!
                    bool is_partial_for_fuse = (!need_sample && env_fuse_ngram && use_dflash &&
                                                !lookup_periodic && lookup_avail >= 2 && lookup_avail <= 6 &&
                                                lookup_ctx >= 4 && max_T_allowed >= 8);
                    if (is_partial_for_fuse) {
                        partial_ngram_L = lookup_avail;
                        T = 0;
                        used_lookup = false;
                    } else if (cost_model.allow_lookup(rem_new, (int)out.size(), lookup_ctx, lookup_avail, lookup_periodic, structured_out)) {
                        used_lookup = true;
                    } else {
                        T = 0;
                        used_lookup = false;
                    }
                }
            }
            bw_contract::SpecDecision step_dec = cost_model.select_step(
                rem_new,
                use_dflash && (max_T_allowed >= 4),
                /*allow_ar_fallback=*/true,
                used_lookup,
                T,
                (lookup_avail > 0) ? lookup_avail : T);

            if (step_dec.action == bw_contract::SpecAction::NOSPEC_AR) {
                if (commit_pending) { CUDA_CHECK(cudaStreamSynchronize(stream)); commit_pending = false; }
                T = 0;
                used_lookup = false;
                auto tar0 = std::chrono::steady_clock::now();
                int nt = decode_step(cur_tok, sp, token_counts, rng, graph_ready, in_think);
                if (nt < 0) break;
                sp.update_think_state(in_think, nt);
                if (dflash.enabled) {
                    dflash.commit_ctx(1, d_pos_t1, 0, stream, 0);
                    dflash.ctx_len = cache.seen_tokens;
                    if (dump_dflash_fp) { int64_t ct = cur_tok; dump_dflash_tokens(&ct, 1, 0); }
                }
                double ar_step_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - tar0).count() * 1000.0;
                cost_model.observe_ar((float)ar_step_ms);
                lookup_streak = 0;
                prev_df_acc = 0;
                out.push_back(nt);
                hist.push_back(nt); if (use_lookup) ngram_idx.push(hist);
                token_counts[nt]++;
                if (on_tokens) on_tokens(&nt, 1);
                cur_tok = nt;
                st.steps++;
                st.total_emitted++;
                st.ar_steps++;
                st.ar_ms += ar_step_ms;
                continue;
            } else if (step_dec.action == bw_contract::SpecAction::DFLASH2 && use_dflash && max_T_allowed >= 4) {
                T = 0;
                used_lookup = false;
                static int env_df_t = std::getenv("ZAKO_DF_T") ? std::atoi(std::getenv("ZAKO_DF_T")) : 0;
                if (!need_sample && partial_ngram_L >= 2 && env_df_t == 0) {
                    // Wave 15A (Lever 4A): Fused Suffix/N-gram (L tokens) + DFlash2 extension in ONE verify pass!
                    int L = partial_ngram_L;
                    int want_T = (env_chain_t >= 12 && max_T_allowed >= 12 && L >= 4 && rem_new >= 10) ? 12 : 8;
                    int need_df = want_T - 1 - L; // 1..7 tokens needed from DFlash2
                    int64_t anchor_ext = draft[L];
                    embed_cpu.lookup_bf16(&anchor_ext, 1, dflash.h_anchor_emb_pin);
                    *dflash.h_anchor_tok_pin = anchor_ext;
                    *dflash.h_ctx_len_pin = cache.seen_tokens;
                    *dflash.h_pos_off_pin = L;
                    cudaGraphExec_t dg = (need_df <= 3) ? graph_df_draft_t4 : ((need_df <= 4) ? graph_df_draft_n4 : graph_df_draft);
                    CUDA_CHECK(cudaGraphLaunch(dg, stream));
                    // Overlap CPU embed + PLE lookup for draft[0..L] while GPU runs DFlash2 extension!
                    ple_cpu.get_ctx(ple_p1_ov, ple_p2_ov);
                    ple_cpu.lookup_bf16_overlapped(draft, L + 1, h_ple_emb_pin, [&]() {
                        embed_cpu.lookup_bf16(draft, L + 1, h_x_emb_pin);
                    });
                    emb_done_cnt = L + 1;
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    commit_pending = false;
                    for (int k = 1; k <= need_df; ++k) draft[L + k] = dflash.h_out_block_pin[k];
                    T = want_T;
                    st.dflash_steps++;
                } else {
                    int want_T = 8;
                    if (env_df_t == 4 || env_df_t == 8 || env_df_t == 12 || env_df_t == 16) {
                        want_T = env_df_t;
                    } else if (need_sample) {
                        want_T = (step_dec.verify_width >= 8 && max_T_allowed >= 8) ? 8 : 4;
                    } else {
                        want_T = step_dec.verify_width;
                        // Confidence-gate 2-hop chained DFlash2 (T=12 or T=16): require high streak or high acceptance EMA!
                        if (want_T >= 12) {
                            bool conf_ok = (prev_df_acc >= 6) || (cost_model.p_accept_ema >= 0.85f);
                            if (!conf_ok || rem_new < 10 || env_chain_t == 8) want_T = 8;
                            else if (want_T >= 16 && (max_T_allowed < 16 || rem_new < 14 || env_chain_t == 12)) want_T = 12;
                        }
                    }
                    if (want_T > max_T_allowed) want_T = (max_T_allowed >= 8) ? 8 : 4;

                    int64_t anchor = cur_tok;
                    embed_cpu.lookup_bf16(&anchor, 1, h_x_emb_pin);
                    std::memcpy(dflash.h_anchor_emb_pin, h_x_emb_pin, (size_t)H * 2);
                    *dflash.h_anchor_tok_pin = anchor;
                    *dflash.h_ctx_len_pin = cache.seen_tokens;
                    *dflash.h_pos_off_pin = 0;

                    if (need_sample) {
                        int n_draft = want_T - 1;
                        static int df_lm_tc_s = std::getenv("ZAKO_TC_LM") ? (std::atoi(std::getenv("ZAKO_TC_LM")) <= 7) : 1;
                        const bool use_top16_draft = (df_lm_tc_s && !sp.has_penalties() && filter_temp > 1e-6f && (want_T == 4 || want_T == 8));
                        if (use_top16_draft) {
                            // Leviathan rejection sampling is exact for ANY proposal q(x): reuse 4.1ms fused L2-hot Top-16 DFlash2 graph!
                            CUDA_CHECK(cudaGraphLaunch((want_T == 4) ? graph_df_draft_t4 : graph_df_draft, stream));
                            CUDA_CHECK(cudaMemcpyAsync(h_scand_v_pin, dflash.d_top16_v, (size_t)n_draft * 16 * sizeof(float), cudaMemcpyDeviceToHost, stream));
                            CUDA_CHECK(cudaMemcpyAsync(h_scand_i_pin, dflash.d_top16_i, (size_t)n_draft * 16 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                        } else {
                            CUDA_CHECK(cudaMemcpyAsync(dflash.d_anchor_emb, dflash.h_anchor_emb_pin, H * 2, cudaMemcpyHostToDevice, stream));
                            CUDA_CHECK(cudaMemcpyAsync(dflash.d_anchor_tok, dflash.h_anchor_tok_pin, 8, cudaMemcpyHostToDevice, stream));
                            CUDA_CHECK(cudaMemcpyAsync(dflash.d_ctx_len, dflash.h_ctx_len_pin, 4, cudaMemcpyHostToDevice, stream));
                            CUDA_CHECK(cudaMemcpyAsync(dflash.d_pos_off, dflash.h_pos_off_pin, 4, cudaMemcpyHostToDevice, stream));
                            dflash.run_transformer(dflash.d_ctx_len, 0, stream, dflash.d_pos_off, 0);
                            run_lm_head_scatter_tc(dflash.d_xn + H, d_logits, nullptr, n_draft);
                            CUDA_CHECK(cudaMemcpyAsync(h_logits_spec_pin, d_logits, (size_t)n_draft * VOCAB * sizeof(float), cudaMemcpyDeviceToHost, stream));
                        }
                        ple_cpu.get_ctx(ple_p1_ov, ple_p2_ov);
                        ple_cpu.lookup_bf16(&anchor, 1, h_ple_emb_pin);
                        emb_done_cnt = 1;
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        commit_pending = false;
                        draft[0] = cur_tok;
                        if (use_top16_draft) {
                            const int64_t* top16_i64 = reinterpret_cast<const int64_t*>(h_scand_i_pin);
                            int top16_i32[16];
                            bool draft_in_think = in_think;
                            for (int k = 0; k < n_draft; ++k) {
                                int cnt = 0;
                                float top16_v[16];
                                for (int j = 0; j < 16; ++j) {
                                    int64_t tid = top16_i64[k * 16 + j];
                                    if (tid >= 0 && tid < VOCAB) {
                                        top16_v[cnt] = h_scand_v_pin[k * 16 + j];
                                        top16_i32[cnt] = (int)tid;
                                        cnt++;
                                    }
                                }
                                if (cnt > 0) {
                                    build_target_dist_from_cands(top16_v, top16_i32, cnt, sp, draft_dists[k], draft_in_think);
                                    draft[k + 1] = sample_from_dist(draft_dists[k], rng);
                                } else {
                                    draft[k + 1] = dflash.h_out_block_pin[k + 1];
                                    draft_dists[k].assign(1, {(int)draft[k + 1], 1.0});
                                }
                                sp.update_think_state(draft_in_think, draft[k + 1]);
                            }
                        } else {
                            auto draft_counts = token_counts;
                            bool draft_in_think = in_think;
                            for (int k = 0; k < n_draft; ++k) {
                                build_target_dist(h_logits_spec_pin + (size_t)k * VOCAB, sp, draft_counts, draft_dists[k], draft_in_think);
                                int dk = sample_from_dist(draft_dists[k], rng);
                                draft[k + 1] = dk;
                                draft_counts[dk]++;
                                sp.update_think_state(draft_in_think, dk);
                            }
                        }
                        draft_has_q = true;
                        T = want_T;
                    } else if (want_T <= 8) {
                        CUDA_CHECK(cudaGraphLaunch((want_T == 4) ? graph_df_draft_t4 : graph_df_draft, stream));
                        ple_cpu.get_ctx(ple_p1_ov, ple_p2_ov);
                        ple_cpu.lookup_bf16(&anchor, 1, h_ple_emb_pin);
                        emb_done_cnt = 1;
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        commit_pending = false;
                        for (int k = 0; k < want_T; ++k) draft[k] = dflash.h_out_block_pin[k];
                        T = want_T;
                    } else {
                        // Wave 15A (Lever 4B): 2-Hop Chained DFlash2 (T=12 or T=16) with CPU embed/PLE overlap during Hop 2!
                        CUDA_CHECK(cudaGraphLaunch(graph_df_draft, stream));
                        ple_cpu.get_ctx(ple_p1_ov, ple_p2_ov);
                        ple_cpu.lookup_bf16(&anchor, 1, h_ple_emb_pin);
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        commit_pending = false;
                        for (int k = 0; k < 8; ++k) draft[k] = dflash.h_out_block_pin[k];

                        // Hop 2 anchored at draft[7] with exact RoPE pos_offset = 7
                        int64_t anchor2 = draft[7];
                        embed_cpu.lookup_bf16(&anchor2, 1, dflash.h_anchor_emb_pin);
                        *dflash.h_anchor_tok_pin = anchor2;
                        *dflash.h_ctx_len_pin = cache.seen_tokens;
                        *dflash.h_pos_off_pin = 7;
                        CUDA_CHECK(cudaGraphLaunch((want_T == 12) ? graph_df_draft_n4 : graph_df_draft, stream));
                        // Overlap CPU embed + PLE lookup for draft[1..7] while GPU executes Hop 2!
                        ple_cpu.lookup_bf16_overlapped(draft + 1, 7, h_ple_emb_pin + H, [&]() {
                            embed_cpu.lookup_bf16(draft + 1, 7, h_x_emb_pin + H);
                        });
                        emb_done_cnt = 8;
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        if (want_T == 12) {
                            for (int k = 1; k <= 4; ++k) draft[7 + k] = dflash.h_out_block_pin[k];
                        } else {
                            for (int k = 1; k <= 7; ++k) draft[7 + k] = dflash.h_out_block_pin[k];
                            draft[15] = draft[14];
                        }
                        T = want_T;
                    }
                    st.dflash_steps++;
                }
            } else if (used_lookup && T > 0) {
                st.lookup_hits++;
            } else {
                if (commit_pending) { CUDA_CHECK(cudaStreamSynchronize(stream)); commit_pending = false; }
                T = 0;
                used_lookup = false;
                auto tar0 = std::chrono::steady_clock::now();
                int nt = decode_step(cur_tok, sp, token_counts, rng, graph_ready, in_think);
                if (nt < 0) break;
                sp.update_think_state(in_think, nt);
                if (dflash.enabled) {
                    dflash.commit_ctx(1, d_pos_t1, 0, stream, 0);
                    dflash.ctx_len = cache.seen_tokens;
                    if (dump_dflash_fp) { int64_t ct = cur_tok; dump_dflash_tokens(&ct, 1, 0); }
                }
                double ar_step_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - tar0).count() * 1000.0;
                cost_model.observe_ar((float)ar_step_ms);
                lookup_streak = 0;
                prev_df_acc = 0;
                out.push_back(nt);
                hist.push_back(nt); if (use_lookup) ngram_idx.push(hist);
                token_counts[nt]++;
                if (on_tokens) on_tokens(&nt, 1);
                cur_tok = nt;
                st.steps++;
                st.total_emitted++;
                st.ar_steps++;
                st.ar_ms += ar_step_ms;
                continue;
            }
            auto td1 = std::chrono::steady_clock::now();
            double step_draft_ms = std::chrono::duration<double>(td1 - td0).count() * 1000.0;
            st.draft_ms += step_draft_ms;

            // 2. Embed + PLE lookup for remaining draft tokens (save PLE ctx for exact rollback!)
            auto te0 = std::chrono::steady_clock::now();
            int64_t ple_p1 = 0, ple_p2 = 0;
            if (emb_done_cnt > 0) {
                ple_p1 = ple_p1_ov;
                ple_p2 = ple_p2_ov;
                if (T > emb_done_cnt) {
                    int rem_e = T - emb_done_cnt;
                    ple_cpu.lookup_bf16_overlapped(draft + emb_done_cnt, rem_e, h_ple_emb_pin + (size_t)emb_done_cnt * H, [&]() {
                        embed_cpu.lookup_bf16(draft + emb_done_cnt, rem_e, h_x_emb_pin + (size_t)emb_done_cnt * H);
                    });
                }
            } else {
                ple_cpu.get_ctx(ple_p1, ple_p2);
                ple_cpu.lookup_bf16_overlapped(draft, T, h_ple_emb_pin, [&]() {
                    embed_cpu.lookup_bf16(draft, T, h_x_emb_pin);
                });
            }
            if (commit_pending) { CUDA_CHECK(cudaStreamSynchronize(stream)); commit_pending = false; }
            for (int t = 0; t < T; ++t) h_pos_pin[t] = cache.seen_tokens + t;
            auto te1 = std::chrono::steady_clock::now();
            double step_emb_ms = std::chrono::duration<double>(te1 - te0).count() * 1000.0;
            st.emb_ms += step_emb_ms;

            // 3. CUDA-Graphed Batched Verify (greedy skips d_logits scatter; sampled uses need_logits=true)
            auto tv0 = std::chrono::steady_clock::now();
            static bool prof_ver_env = (std::getenv("ZAKO_PROF_VER") != nullptr);
            const bool gpu_topk32_ver = (apx_gpu_topk && need_sample && !sp.has_penalties() && sp.top_k > 0 && sp.top_k <= 32 &&
                                         spec_sample_graphs_ready && (T == 4 || T == 8));
            const bool gpu_topk64_ver = (!gpu_topk32_ver && need_sample && can_use_gpu_topk64(sp, filter_temp));
            if (need_sample) {
                if (gpu_topk32_ver) {
                    CUDA_CHECK(cudaGraphLaunch((T == 4) ? graph_ver_t4_topk32 : graph_ver_t8_topk32, stream));
                } else {
                    if (spec_sample_graphs_ready && (T == 4 || T == 8)) {
                        CUDA_CHECK(cudaGraphLaunch((T == 4) ? graph_ver_t4_logits : graph_ver_t8_logits, stream));
                    } else {
                        CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, (size_t)T * H * 2, cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, (size_t)T * H * 2, cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, (size_t)T * 4, cudaMemcpyHostToDevice, stream));
                        run_body(T, 0, d_pos_t1, true, true, false, /*need_logits=*/1);
                    }
                    const bool gpu_fast_ver = (apx_gpu_topk && !gpu_topk64_ver && !sp.has_penalties() && filter_temp > 1e-6f);
                    if (gpu_topk64_ver) {
                        run_gpu_topk64_batch(T, sp.top_k);
                    } else if (gpu_fast_ver) {
                        launch_filter_logits_gpu(T, filter_temp);
                    } else {
                        CUDA_CHECK(cudaMemcpyAsync(h_logits_spec_pin, d_logits, (size_t)T * VOCAB * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    }
                }
            } else if (prof_ver_env && (T == 4 || T == 8 || T == 12 || T == 16 || T == 64 || T == 128)) {
                CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, (size_t)T * H * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, (size_t)T * H * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, (size_t)T * 4, cudaMemcpyHostToDevice, stream));
                run_body(T, 0, d_pos_t1, true, true, true, /*need_logits=*/0);
                CUDA_CHECK(cudaMemcpyAsync(h_out_tok_pin, d_out_tok, (size_t)T * 4, cudaMemcpyDeviceToHost, stream));
            } else {
                cudaGraphExec_t vg = (T == 128) ? graph_ver_t128 : (T == 64) ? graph_ver_t64 : (T == 32) ? graph_ver_t32 : (T == 16) ? graph_ver_t16 : (T == 12) ? graph_ver_t12 : (T == 4) ? graph_ver_t4 : graph_ver_t8;
                CUDA_CHECK(cudaGraphLaunch(vg, stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            auto tv1 = std::chrono::steady_clock::now();
            double step_ver_ms = std::chrono::duration<double>(tv1 - tv0).count() * 1000.0;
            st.verify_ms += step_ver_ms;

            // 4. Acceptance (Exact Lossless Greedy OR Exact Leviathan Distribution-Preserving Rejection Sampling!)
            int n_acc = 1;
            int next_tok = 0;
            if (!need_sample) {
                next_tok = h_out_tok_pin[0];
                while (n_acc < T && next_tok == (int)draft[n_acc]) {
                    next_tok = h_out_tok_pin[n_acc];
                    n_acc++;
                }
            } else {
                const bool gpu_fast_ver = (apx_gpu_topk && !gpu_topk32_ver && !gpu_topk64_ver && !sp.has_penalties() && filter_temp > 1e-6f);
                bool rejected = false;
                for (int t = 0; t < T - 1; ++t) {
                    if (gpu_topk32_ver) build_target_dist_from_cands(h_scand_v_pin + (size_t)t * 32, h_scand_i_pin + (size_t)t * 32, 32, sp, p_dist, in_think);
                    else if (gpu_topk64_ver) build_dist_from_sorted_topk(h_scand_v_pin + (size_t)t * sp.top_k, h_scand_i_pin + (size_t)t * sp.top_k, sp.top_k, sp, p_dist, in_think);
                    else if (gpu_fast_ver) build_dist_from_gpu_row(t, sp, token_counts, p_dist, in_think);
                    else build_target_dist(h_logits_spec_pin + (size_t)t * VOCAB, sp, token_counts, p_dist, in_think);
                    int x = (int)draft[t + 1];
                    double px = lookup_prob(p_dist, x);
                    double qx = draft_has_q ? lookup_prob(draft_dists[t], x) : 1.0;
                    double alpha = (qx > 0.0) ? std::min(1.0, px / qx) : 0.0;
                    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                    if (u < alpha) {
                        token_counts[x]++;
                        sp.update_think_state(in_think, x);
                        n_acc++;
                    } else {
                        resid.clear();
                        double rsum = 0.0;
                        for (const auto& cp : p_dist) {
                            double qy = draft_has_q ? lookup_prob(draft_dists[t], cp.id) : ((cp.id == x) ? 1.0 : 0.0);
                            double diff = cp.p - qy;
                            if (diff > 0.0) {
                                resid.push_back({cp.id, diff});
                                rsum += diff;
                            }
                        }
                        if (rsum > 1e-12) {
                            for (auto& rc : resid) rc.p /= rsum;
                            next_tok = sample_from_dist(resid, rng);
                        } else {
                            next_tok = x;
                        }
                        token_counts[next_tok]++;
                        sp.update_think_state(in_think, next_tok);
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    if (gpu_topk32_ver) build_target_dist_from_cands(h_scand_v_pin + (size_t)(T - 1) * 32, h_scand_i_pin + (size_t)(T - 1) * 32, 32, sp, p_dist, in_think);
                    else if (gpu_topk64_ver) build_dist_from_sorted_topk(h_scand_v_pin + (size_t)(T - 1) * sp.top_k, h_scand_i_pin + (size_t)(T - 1) * sp.top_k, sp.top_k, sp, p_dist, in_think);
                    else if (gpu_fast_ver) build_dist_from_gpu_row(T - 1, sp, token_counts, p_dist, in_think);
                    else build_target_dist(h_logits_spec_pin + (size_t)(T - 1) * VOCAB, sp, token_counts, p_dist, in_think);
                    next_tok = sample_from_dist(p_dist, rng);
                    token_counts[next_tok]++;
                    sp.update_think_state(in_think, next_tok);
                }
            }

            // 5. Exact State Commit (PLE CPU ctx + GPU PLE/GDN/DFlash2 commit graph)
            auto tc0 = std::chrono::steady_clock::now();
            ple_cpu.set_ctx(ple_p1, ple_p2);
            ple_cpu.advance_ctx(draft, n_acc);
            *h_pos_pin = cache.seen_tokens;
            if (n_acc <= MAX_COMMIT_GRAPH) {
                CUDA_CHECK(cudaGraphLaunch(graph_commit[n_acc - 1], stream));
            } else if (n_acc == 32) {
                CUDA_CHECK(cudaGraphLaunch(graph_commit_32, stream));
            } else if (n_acc == 64) {
                CUDA_CHECK(cudaGraphLaunch(graph_commit_64, stream));
            } else if (n_acc == 128) {
                CUDA_CHECK(cudaGraphLaunch(graph_commit_128, stream));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, 4, cudaMemcpyHostToDevice, stream));
                commit_verify_body(n_acc, d_pos_t1);
            }
            if (dump_dflash_fp) { CUDA_CHECK(cudaStreamSynchronize(stream)); dump_dflash_tokens(draft, n_acc, 0); }
            else { commit_pending = true; }
            if (used_lookup && n_acc >= T) lookup_streak++;
            else lookup_streak = 0;
            cache.seen_tokens += n_acc;
            if (dflash.enabled) dflash.ctx_len = cache.seen_tokens;
            auto tc1 = std::chrono::steady_clock::now();
            double step_com_ms = std::chrono::duration<double>(tc1 - tc0).count() * 1000.0;
            st.commit_ms += step_com_ms;

            double step_ms = std::chrono::duration<double>(tc1 - td0).count() * 1000.0;
            if (!disable_adapt && !spec_adapted && !preserve_exp_counts && n_gen >= 64 &&
                (st.total_emitted >= 24 || st.steps == 6)) {
                auto ta0 = std::chrono::steady_clock::now();
                int sw = adapt_hot_experts(4, 2);
                auto ta1 = std::chrono::steady_clock::now();
                st.adapt_ms += std::chrono::duration<double>(ta1 - ta0).count() * 1000.0;
                spec_adapted = true;
                if (sw > 0) {
                    fprintf(stderr, "[ADAPT spec s=%d emitted=%d] swapped=%d in %.1f ms\n",
                            st.steps, st.total_emitted, sw, st.adapt_ms);
                }
            }
            float live_miss = -1.0f;
            if (((st.steps & 7) == 7) && !preserve_exp_counts) {
                live_miss = sample_live_moe_miss_rate(n_acc, T, true);
            } else if (last_live_miss_rate >= 0.0f) {
                live_miss = last_live_miss_rate;
            }
            if (used_lookup) {
                cost_model.observe_lookup(T, n_acc, (float)step_ms);
                prev_df_acc = std::max(prev_df_acc, n_acc);
            } else {
                cost_model.observe_dflash(T, n_acc, (float)step_ms, live_miss);
                prev_df_acc = n_acc;
            }

            // 6. Emit accepted draft[1..n_acc-1] + bonus/corrected next_tok
            st.steps++;
            int emit_buf[MAX_VERIFY_T + 1];
            int n_emit = 0;
            bool stopped = false;
            for (int k = 1; k < n_acc && (int)out.size() < n_gen; ++k) {
                int tk = (int)draft[k];
                out.push_back(tk);
                hist.push_back(tk); if (use_lookup) ngram_idx.push(hist);
                emit_buf[n_emit++] = tk;
                st.total_emitted++;
                if (is_stop(tk)) { cur_tok = tk; stopped = true; break; }
            }
            if (!stopped && (int)out.size() < n_gen && !is_stop(cur_tok)) {
                out.push_back(next_tok);
                hist.push_back(next_tok); if (use_lookup) ngram_idx.push(hist);
                emit_buf[n_emit++] = next_tok;
                st.total_emitted++;
                cur_tok = next_tok;
            }
            if (on_tokens && n_emit > 0) on_tokens(emit_buf, n_emit);

            if (need_sample && !used_lookup) {
                float ar_tps = 1000.0f / std::max(1.0f, cost_model.ar_ms);
                float best_df_tps = 0.0f;
                for (int wi = 0; wi < cost_model.num_widths; ++wi) {
                    best_df_tps = std::max(best_df_tps, cost_model.predict_dflash_tps(wi));
                }
                if (best_df_tps < ar_tps * cost_model.ar_hysteresis) {
                    ar_probe_fail_streak++;
                    cost_model.ar_probe_interval = std::min(64, 16 << std::min(2, ar_probe_fail_streak));
                } else {
                    ar_probe_fail_streak = 0;
                    cost_model.ar_probe_interval = 16;
                }
            }
        }
        if (commit_pending) { CUDA_CHECK(cudaStreamSynchronize(stream)); commit_pending = false; }
        if (dump_dflash_fp) dump_dflash_seq_end(cur_tok);
        if (prompt_ids.size() <= 4096) {
            int si = need_sample ? 1 : 0;
            if (!hw_lat_init[si]) {
                hw_ar_ms[si] = cost_model.ar_ms;
                hw_df4_ms[si] = cost_model.df_ms[0];
                hw_df8_ms[si] = cost_model.df_ms[1];
                if (cost_model.num_widths >= 3) hw_df12_ms[si] = cost_model.df_ms[2];
                if (cost_model.num_widths >= 4) hw_df16_ms[si] = cost_model.df_ms[3];
                hw_lkp_base_ms[si] = cost_model.lookup_ms_base;
                hw_lat_init[si] = true;
            } else {
                if (cost_model.ar_steps_total > 0) hw_ar_ms[si] = 0.65f * hw_ar_ms[si] + 0.35f * cost_model.ar_ms;
                if (cost_model.df_width_obs[0] > 0) hw_df4_ms[si] = 0.65f * hw_df4_ms[si] + 0.35f * cost_model.df_ms[0];
                if (cost_model.df_width_obs[1] > 0) hw_df8_ms[si] = 0.65f * hw_df8_ms[si] + 0.35f * cost_model.df_ms[1];
                if (cost_model.num_widths >= 3 && cost_model.df_width_obs[2] > 0) hw_df12_ms[si] = 0.65f * hw_df12_ms[si] + 0.35f * cost_model.df_ms[2];
                if (cost_model.num_widths >= 4 && cost_model.df_width_obs[3] > 0) hw_df16_ms[si] = 0.65f * hw_df16_ms[si] + 0.35f * cost_model.df_ms[3];
                if (cost_model.lookup_steps_total > 0) hw_lkp_base_ms[si] = 0.65f * hw_lkp_base_ms[si] + 0.35f * cost_model.lookup_ms_base;
            }
        }
    }

    // P0.6: Verify actual GDN, PLE, and KV/QSA GPU state integrity after speculative rejection
    bool self_test_rollback(const std::vector<int64_t>& prompt_ids) {
        if (!spec_graphs_ready) capture_spec_graphs();
        SamplingParams gsp;
        std::unordered_map<int, int> dummy_cnt;
        std::mt19937_64 dummy_rng(42);

        // 1. Reference T=1 token sequence (18 steps)
        constexpr int N_REF = 18;
        int tok0 = prefill(prompt_ids, gsp, dummy_cnt, dummy_rng);
        if (tok0 < 0) return false;
        std::vector<int64_t> ref_seq;
        ref_seq.push_back(tok0);
        int cur = tok0;
        for (int i = 0; i < N_REF; ++i) {
            cur = decode_step(cur, gsp, dummy_cnt, dummy_rng, false);
            ref_seq.push_back(cur);
        }
        int ref_seen = cache.seen_tokens;
        int ref_groups = ref_seen / 4;

        auto run_spec_plan = [&](bool corrupt_tails, std::vector<int>& ver_toks) -> bool {
            int t0 = prefill(prompt_ids, gsp, dummy_cnt, dummy_rng);
            if (t0 != tok0) return false;
            const int acc_plan[] = {1, 2, 3, 5, 7}; // sum=18, crosses multiple 4-tok QSA group boundaries
            int offset = 0;
            ver_toks.clear();
            for (int n_acc : acc_plan) {
                int64_t draft[8];
                for (int k = 0; k < n_acc; ++k) draft[k] = ref_seq[offset + k];
                for (int k = n_acc; k < 8; ++k) {
                    draft[k] = corrupt_tails
                        ? ((ref_seq[std::min((int)ref_seq.size() - 1, offset + k)] + 137 + k) % 100000)
                        : ref_seq[std::min((int)ref_seq.size() - 1, offset + k)];
                }
                int64_t ple_p1 = 0, ple_p2 = 0;
                ple_cpu.get_ctx(ple_p1, ple_p2);
                embed_cpu.lookup_bf16(draft, 8, h_x_emb_pin);
                ple_cpu.lookup_bf16(draft, 8, h_ple_emb_pin);
                for (int t = 0; t < 8; ++t) h_pos_pin[t] = cache.seen_tokens + t;
                CUDA_CHECK(cudaGraphLaunch(graph_ver_t8, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                for (int k = 0; k < n_acc; ++k) ver_toks.push_back(h_out_tok_pin[k]);

                ple_cpu.set_ctx(ple_p1, ple_p2);
                ple_cpu.advance_ctx(draft, n_acc);
                *h_pos_pin = cache.seen_tokens;
                CUDA_CHECK(cudaGraphLaunch(graph_commit[n_acc - 1], stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                cache.seen_tokens += n_acc;
                offset += n_acc;
            }
            return true;
        };

        // 2. Clean speculative run (uncorrupted tails) -> snapshot EVERY GPU state tensor!
        std::vector<int> clean_toks, rej_toks;
        if (!run_spec_plan(false, clean_toks)) return false;
        int clean_seen = cache.seen_tokens;
        int64_t clean_ple_p1 = 0, clean_ple_p2 = 0;
        ple_cpu.get_ctx(clean_ple_p1, clean_ple_p2);

        std::vector<uint16_t> ref_ple_conv(9 * CH);
        CUDA_CHECK(cudaMemcpy(ref_ple_conv.data(), cache.ple_conv, 9 * CH * 2, cudaMemcpyDeviceToHost));
        std::vector<std::vector<uint16_t>> ref_gdn_conv(40);
        std::vector<std::vector<float>> ref_gdn_rec(40);
        for (int li = 0; li < 40; ++li) {
            if (layers[li].is_full_attn) continue;
            ref_gdn_conv[li].resize(3 * CH);
            ref_gdn_rec[li].resize(32 * 128 * 128);
            CUDA_CHECK(cudaMemcpy(ref_gdn_conv[li].data(), cache.gdn_conv[li], 3 * CH * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ref_gdn_rec[li].data(), cache.gdn_rec[li], 32 * 128 * 128 * 4, cudaMemcpyDeviceToHost));
        }
        std::vector<std::vector<int8_t>> ref_kq8(10), ref_vq8(10);
        std::vector<std::vector<uint16_t>> ref_ksc(10), ref_vsc(10), ref_qcmp(10);
        for (int fi = 0; fi < 10; ++fi) {
            ref_kq8[fi].resize((size_t)2 * ref_seen * 256);
            ref_vq8[fi].resize((size_t)2 * ref_seen * 256);
            ref_ksc[fi].resize((size_t)2 * ref_seen * 8);
            ref_vsc[fi].resize((size_t)2 * ref_seen * 8);
            ref_qcmp[fi].resize((size_t)ref_groups * 128);
            for (int h = 0; h < 2; ++h) {
                CUDA_CHECK(cudaMemcpy(ref_kq8[fi].data() + (size_t)h * ref_seen * 256,
                                      cache.k_q8[fi] + (size_t)h * cache.kv_vram_cap * 256, (size_t)ref_seen * 256, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(ref_vq8[fi].data() + (size_t)h * ref_seen * 256,
                                      cache.v_q8[fi] + (size_t)h * cache.kv_vram_cap * 256, (size_t)ref_seen * 256, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(ref_ksc[fi].data() + (size_t)h * ref_seen * 8,
                                      cache.k_sc[fi] + (size_t)h * cache.kv_vram_cap * 8, (size_t)ref_seen * 8 * 2, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(ref_vsc[fi].data() + (size_t)h * ref_seen * 8,
                                      cache.v_sc[fi] + (size_t)h * cache.kv_vram_cap * 8, (size_t)ref_seen * 8 * 2, cudaMemcpyDeviceToHost));
            }
            CUDA_CHECK(cudaMemcpy(ref_qcmp[fi].data(), cache.qsa_k_cmp[fi], (size_t)ref_groups * 128 * 2, cudaMemcpyDeviceToHost));
        }

        // 3. Corrupted-tail speculative run (forced rejections at n_acc={1,2,3,5,7}) -> MUST match BIT-FOR-BIT!
        if (!run_spec_plan(true, rej_toks)) return false;
        int rej_seen = cache.seen_tokens;
        int64_t rej_ple_p1 = 0, rej_ple_p2 = 0;
        ple_cpu.get_ctx(rej_ple_p1, rej_ple_p2);

        size_t ple_conv_diffs = 0, gdn_conv_diffs = 0, gdn_rec_diffs = 0, kv_diffs = 0, qsa_diffs = 0;
        std::vector<uint16_t> cur_ple_conv(9 * CH);
        CUDA_CHECK(cudaMemcpy(cur_ple_conv.data(), cache.ple_conv, 9 * CH * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < cur_ple_conv.size(); ++i) if (cur_ple_conv[i] != ref_ple_conv[i]) ple_conv_diffs++;

        for (int li = 0; li < 40; ++li) {
            if (layers[li].is_full_attn) continue;
            std::vector<uint16_t> gc(3 * CH);
            std::vector<float> gr(32 * 128 * 128);
            CUDA_CHECK(cudaMemcpy(gc.data(), cache.gdn_conv[li], 3 * CH * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(gr.data(), cache.gdn_rec[li], 32 * 128 * 128 * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < gc.size(); ++i) if (gc[i] != ref_gdn_conv[li][i]) gdn_conv_diffs++;
            for (size_t i = 0; i < gr.size(); ++i) if (gr[i] != ref_gdn_rec[li][i]) gdn_rec_diffs++;
        }
        for (int fi = 0; fi < 10; ++fi) {
            std::vector<int8_t> kq((size_t)2 * ref_seen * 256), vq((size_t)2 * ref_seen * 256);
            std::vector<uint16_t> ks((size_t)2 * ref_seen * 8), vs((size_t)2 * ref_seen * 8), qc((size_t)ref_groups * 128);
            for (int h = 0; h < 2; ++h) {
                CUDA_CHECK(cudaMemcpy(kq.data() + (size_t)h * ref_seen * 256,
                                      cache.k_q8[fi] + (size_t)h * cache.kv_vram_cap * 256, (size_t)ref_seen * 256, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(vq.data() + (size_t)h * ref_seen * 256,
                                      cache.v_q8[fi] + (size_t)h * cache.kv_vram_cap * 256, (size_t)ref_seen * 256, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(ks.data() + (size_t)h * ref_seen * 8,
                                      cache.k_sc[fi] + (size_t)h * cache.kv_vram_cap * 8, (size_t)ref_seen * 8 * 2, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(vs.data() + (size_t)h * ref_seen * 8,
                                      cache.v_sc[fi] + (size_t)h * cache.kv_vram_cap * 8, (size_t)ref_seen * 8 * 2, cudaMemcpyDeviceToHost));
            }
            CUDA_CHECK(cudaMemcpy(qc.data(), cache.qsa_k_cmp[fi], (size_t)ref_groups * 128 * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < kq.size(); ++i) if (kq[i] != ref_kq8[fi][i] || vq[i] != ref_vq8[fi][i]) kv_diffs++;
            for (size_t i = 0; i < ks.size(); ++i) if (ks[i] != ref_ksc[fi][i] || vs[i] != ref_vsc[fi][i]) kv_diffs++;
            for (size_t i = 0; i < qc.size(); ++i) if (qc[i] != ref_qcmp[fi][i]) qsa_diffs++;
        }

        int tok_diffs_t1 = 0;
        for (int i = 0; i < N_REF; ++i) if (rej_toks[i] != (int)ref_seq[i + 1]) tok_diffs_t1++;
        bool state_ok = (rej_seen == clean_seen) && (rej_seen == ref_seen) &&
                        (rej_ple_p1 == clean_ple_p1) && (rej_ple_p2 == clean_ple_p2) &&
                        (ple_conv_diffs == 0) && (gdn_conv_diffs == 0) && (gdn_rec_diffs == 0) &&
                        (kv_diffs == 0) && (qsa_diffs == 0) && (tok_diffs_t1 == 0) && (rej_toks == clean_toks);
        fprintf(stderr, "[SELFTEST ROLLBACK] %s | seen=%d/%d ple_ctx=(%lld,%lld) | bit-exact diffs: ple_conv=%zu gdn_conv=%zu gdn_rec=%zu kv_q8_sc=%zu qsa_cmp=%zu | t1_tok_diffs=%d/%d\n",
                state_ok ? "PASS" : "FAIL", rej_seen, ref_seen,
                (long long)rej_ple_p1, (long long)rej_ple_p2,
                ple_conv_diffs, gdn_conv_diffs, gdn_rec_diffs, kv_diffs, qsa_diffs, tok_diffs_t1, N_REF);
        return state_ok;
    }
};

// ============================================================================
// CLI Entrypoint
// ============================================================================
int main(int argc, char** argv) {
    std::string model_dir = "models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB";
    std::string prompt_ids_str = "9707";
    int max_tokens = 32;
    int max_seq = 4096;
    double vram_target_mib = 12280.0;
    double gu_ratio = 0.60;
    int adapt_min_cnt = 1;
    int adapt_max_swaps = 16;
    int adapt_mode = 0; // 0: s==16||48, 1: s==16 only, 2: s==24 only, 3: off
    double pace_ms = 0.0;
    bool use_graph = true;
    bool daemon_mode = false;
    bool serve_stdin = false;
    bool self_test_rollback = false;
    bool debug_norms = false;
    bool do_profile = false;
    std::string dflash_path = "";
    std::string spec_mode = "nospec";
    std::string dump_dflash_train_path = "";
    std::string dump_embed_head_dir = "";
    std::string routing_profile_path;
    std::string save_routing_profile_path;
    std::string dump_cme_trace_path;
    bool no_prefix_cache = false;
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
        else if (a == "--vram-target-mib" && i + 1 < argc) vram_target_mib = std::stod(argv[++i]);
        else if (a == "--gu-ratio" && i + 1 < argc) gu_ratio = std::stod(argv[++i]);
        else if (a == "--adapt-min-cnt" && i + 1 < argc) adapt_min_cnt = std::stoi(argv[++i]);
        else if (a == "--adapt-max-swaps" && i + 1 < argc) adapt_max_swaps = std::stoi(argv[++i]);
        else if (a == "--adapt-mode" && i + 1 < argc) adapt_mode = std::stoi(argv[++i]);
        else if (a == "--pace-ms" && i + 1 < argc) pace_ms = std::stod(argv[++i]);
        else if (a == "--temperature" && i + 1 < argc) default_sp.temperature = std::stof(argv[++i]);
        else if (a == "--think-temp" && i + 1 < argc) default_sp.think_temperature = std::stof(argv[++i]);
        else if (a == "--in-think" && i + 1 < argc) default_sp.start_in_think = std::stoi(argv[++i]);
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
        else if (a == "--self-test-rollback") self_test_rollback = true;
        else if (a == "--debug-norms") debug_norms = true;
        else if (a == "--profile") do_profile = true;
        else if (a == "--dflash" && i + 1 < argc) dflash_path = argv[++i];
        else if (a == "--dump-dflash-train" && i + 1 < argc) dump_dflash_train_path = argv[++i];
        else if (a == "--dump-embed-head" && i + 1 < argc) dump_embed_head_dir = argv[++i];
        else if (a == "--spec-mode" && i + 1 < argc) spec_mode = argv[++i];
        else if (a == "--routing-profile" && i + 1 < argc) routing_profile_path = argv[++i];
        else if (a == "--save-routing-profile" && i + 1 < argc) save_routing_profile_path = argv[++i];
        else if (a == "--dump-cme-trace" && i + 1 < argc) dump_cme_trace_path = argv[++i];
        else if (a == "--no-prefix-cache") no_prefix_cache = true;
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
    eng.load(model_dir, max_seq, vram_target_mib, gu_ratio, dflash_path, (spec_mode != "nospec") || serve_stdin || self_test_rollback);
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
            eng.adapt_hot_experts(20, 1, 0.20f, 1.05f);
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
            printf("DONE %zu %.2f %.2f %.3f vram_mib=%.1f\n", out.size(), pf_tps, dec_tps, avg_acc, static_cast<double>(lamq_alloc_ledger().vram_peak_bytes) / (1024.0 * 1024.0));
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
