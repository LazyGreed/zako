#pragma once
// Sampling/logits CUDA kernels, host/GPU allocation helpers, quantized weight/layer structs, and EngineCache.

#include <array>

static constexpr int SAMPLE_CAND_CAP = 2048;

struct EngineCacheResetArgs {
    void* gdn_conv[40];
    void* gdn_rec[40];
    void* ple_conv;
    void* qsa_k_raw[10];
    void* qsa_k_cmp[10];
    size_t qsa_cmp_bytes;
};

// Grid: (101), Block: (256). Fuses 81 separate cudaMemsetAsync launches into 1 launch.
// All allocations are cudaMalloc (256B aligned) and all sizes are multiples of 256B.
__global__ void lamq_reset_engine_cache_kernel(EngineCacheResetArgs args) {
    const int bid = blockIdx.x;
    void* dst = nullptr;
    size_t nbytes = 0;
    if (bid < 40) {
        dst = args.gdn_conv[bid];
        nbytes = 3ULL * 8192ULL * 2ULL;
    } else if (bid < 80) {
        dst = args.gdn_rec[bid - 40];
        nbytes = 32ULL * 128ULL * 128ULL * 4ULL;
    } else if (bid == 80) {
        dst = args.ple_conv;
        nbytes = 9ULL * 8192ULL * 2ULL;
    } else if (bid < 91) {
        dst = args.qsa_k_raw[bid - 81];
        nbytes = 128ULL * 128ULL * 2ULL;
    } else {
        dst = args.qsa_k_cmp[bid - 91];
        nbytes = args.qsa_cmp_bytes;
    }
    if (!dst || nbytes == 0) return;
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    const size_t n_vec4 = nbytes >> 4;
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    for (size_t i = threadIdx.x; i < n_vec4; i += blockDim.x) {
        dst4[i] = zero;
    }
}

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
    int kv_mode = 1; // 1=q8_0, 3=fp4
    bool keep_l0_k = false; // KeepL0 (arXiv:2612.38796): keep FullAttn layer 0 K in BF16 (512 B/head/tok)
    // Optional shared dynamic VRAM KV page table (ZAKO_DYNAMIC_KV=1 in multi-slot mode).
    // nullptr => legacy contiguous two-tier [0..kv_vram_cap) VRAM / [kv_vram_cap..max_seq) UVA.
    int32_t* d_vram_page_tbl = nullptr; // [kv_max_log_pages], phys_page or -1 (UVA spill)
    int kv_page_shift = 0;
    int kv_max_log_pages = 0;
    bool is_k_bf16(int fi) const { return keep_l0_k && fi == 0; }
    size_t kv_bpt_v() const { return kv_mode == 3 ? 128ULL : 256ULL; }
    size_t kv_bpt_k(int fi) const { return is_k_bf16(fi) ? 512ULL : kv_bpt_v(); }
    size_t kv_bpt() const { return kv_bpt_v(); }

    // GDN states (30 layers)
    std::array<__nv_bfloat16*, 40> gdn_conv{}; // [3, 8192]
    std::array<float*, 40> gdn_rec{};          // [32, 128, 128]

    // PLE conv state (layer 1: st_len = 3 * 3 = 9)
    __nv_bfloat16* ple_conv = nullptr; // [9, 8192]
    int64_t ple_p0 = 248044;
    int64_t ple_p1 = 248044;

    // FullAttn KV (10 layers, Two-Tier: Tier 0 GDDR7 VRAM [0..kv_vram_cap) + Tier 1 Pinned Host UVA [kv_vram_cap..max_seq))
    std::array<int8_t*, 10> k_q8{};      // [2, kv_vram_cap, 256] (VRAM)
    std::array<__half*, 10> k_sc{};      // [2, kv_vram_cap, 8]
    std::array<int8_t*, 10> v_q8{};      // [2, kv_vram_cap, 256]
    std::array<__half*, 10> v_sc{};      // [2, kv_vram_cap, 8]
    std::array<int8_t*, 10> k_q8_uva{};  // [2, kv_uva_cap, 256] (Pinned Host UVA)
    std::array<__half*, 10> k_sc_uva{};
    std::array<int8_t*, 10> v_q8_uva{};
    std::array<__half*, 10> v_sc_uva{};
    std::array<int8_t*, 10> k_q8_uva_dev{};
    std::array<__half*, 10> k_sc_uva_dev{};
    std::array<int8_t*, 10> v_q8_uva_dev{};
    std::array<__half*, 10> v_sc_uva_dev{};

    // QSA indexer states (10 layers, GPU VRAM)
    std::array<__nv_bfloat16*, 10> qsa_k_raw{}; // [16, 128]
    std::array<__nv_bfloat16*, 10> qsa_k_cmp{}; // [max_groups, 128]

    void init(int cap, int req_kv_mode = 1, int kv_vram_cap_override = -1, int kv_uva_cap_override = -1, bool req_keep_l0_k = false) {
        max_seq = cap;
        seen_tokens = 0;
        ple_p0 = 248044;
        ple_p1 = 248044;
        kv_mode = req_kv_mode;
        keep_l0_k = req_keep_l0_k;
        gdn_conv.fill(nullptr);
        gdn_rec.fill(nullptr);
        for (int i = 0; i < 40; ++i) {
            if ((i % 4) != 3) {
                gdn_conv[i] = (__nv_bfloat16*)gpu_alloc_zero(3 * 8192 * 2);
                gdn_rec[i] = (float*)gpu_alloc_zero(32 * 128 * 128 * 4);
            }
        }
        ple_conv = (__nv_bfloat16*)gpu_alloc_zero(9 * 8192 * 2);

        k_q8.fill(nullptr); k_sc.fill(nullptr);
        v_q8.fill(nullptr); v_sc.fill(nullptr);
        k_q8_uva.fill(nullptr); k_sc_uva.fill(nullptr);
        v_q8_uva.fill(nullptr); v_sc_uva.fill(nullptr);
        k_q8_uva_dev.fill(nullptr); k_sc_uva_dev.fill(nullptr);
        v_q8_uva_dev.fill(nullptr); v_sc_uva_dev.fill(nullptr);
        qsa_k_raw.fill(nullptr); qsa_k_cmp.fill(nullptr);

        // Two-Tier KV Cache: keep first 65,536 positions in 896 GB/s GDDR7 VRAM (680 MiB), overflow [64K..max_seq) to pinned host UVA!
        // Keeps 0..64K prefill 100% in GDDR7 VRAM while reclaiming 680 MiB (+128 MiB RoPE = 808 MiB) to boost MoE residency 54.2% -> ~61%!
        if (kv_vram_cap_override >= 0 || kv_uva_cap_override >= 0) {
            kv_vram_cap = std::max(0, kv_vram_cap_override) & ~3;
            kv_uva_cap = std::max(0, kv_uva_cap_override) & ~3;
            max_seq = std::max(64, kv_vram_cap + kv_uva_cap);
        } else {
            int default_kv_cap = (kv_mode == 3) ? 32768 : 16384;
            int env_kv_cap = std::getenv("ZAKO_KV_VRAM_CAP") ? std::atoi(std::getenv("ZAKO_KV_VRAM_CAP")) : default_kv_cap;
            kv_vram_cap = std::min(max_seq, std::max(4096, env_kv_cap)) & ~3;
            kv_uva_cap = std::max(0, max_seq - kv_vram_cap);
        }
        max_groups = (max_seq + 3) / 4;
        const size_t bpt_v = kv_bpt_v();
        size_t kv_v_v_bytes = (size_t)2 * kv_vram_cap * bpt_v;
        size_t sc_v_bytes = (size_t)2 * kv_vram_cap * 8 * 2;
        size_t kv_u_v_bytes = (size_t)2 * kv_uva_cap * bpt_v;
        size_t sc_u_bytes = (size_t)2 * kv_uva_cap * 8 * 2;
        for (int fi = 0; fi < 10; ++fi) {
            const size_t bpt_k = kv_bpt_k(fi);
            const size_t kv_v_k_bytes = (size_t)2 * kv_vram_cap * bpt_k;
            const size_t kv_u_k_bytes = (size_t)2 * kv_uva_cap * bpt_k;
            if (kv_vram_cap > 0) {
                k_q8[fi] = (int8_t*)gpu_alloc_zero(kv_v_k_bytes, AllocCat::VRAM_KV);
                k_sc[fi] = (__half*)gpu_alloc_zero(sc_v_bytes, AllocCat::VRAM_KV);
                v_q8[fi] = (int8_t*)gpu_alloc_zero(kv_v_v_bytes, AllocCat::VRAM_KV);
                v_sc[fi] = (__half*)gpu_alloc_zero(sc_v_bytes, AllocCat::VRAM_KV);
            }
            if (kv_uva_cap > 0) {
                CUDA_CHECK(lamq_cuda_host_alloc((void**)&k_q8_uva[fi], kv_u_k_bytes, cudaHostAllocMapped, AllocCat::HOST_KV_UVA));
                CUDA_CHECK(lamq_cuda_host_alloc((void**)&k_sc_uva[fi], sc_u_bytes, cudaHostAllocMapped, AllocCat::HOST_KV_UVA));
                CUDA_CHECK(lamq_cuda_host_alloc((void**)&v_q8_uva[fi], kv_u_v_bytes, cudaHostAllocMapped, AllocCat::HOST_KV_UVA));
                CUDA_CHECK(lamq_cuda_host_alloc((void**)&v_sc_uva[fi], sc_u_bytes, cudaHostAllocMapped, AllocCat::HOST_KV_UVA));
                std::memset(k_q8_uva[fi], 0, kv_u_k_bytes);
                std::memset(k_sc_uva[fi], 0, sc_u_bytes);
                std::memset(v_q8_uva[fi], 0, kv_u_v_bytes);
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

    void reset(cudaStream_t stream) {
        const int prev_seen_tokens = seen_tokens;
        seen_tokens = 0;
        ple_p0 = 248044;
        ple_p1 = 248044;
        const int cmp_groups = (prev_seen_tokens > 0)
            ? std::min(max_groups, (prev_seen_tokens + 3) / 4)
            : max_groups;
        EngineCacheResetArgs args{};
        for (int i = 0; i < 40; ++i) {
            args.gdn_conv[i] = gdn_conv[i];
            args.gdn_rec[i] = gdn_rec[i];
        }
        args.ple_conv = ple_conv;
        for (int fi = 0; fi < 10; ++fi) {
            args.qsa_k_raw[fi] = qsa_k_raw[fi];
            args.qsa_k_cmp[fi] = qsa_k_cmp[fi];
        }
        args.qsa_cmp_bytes = (size_t)cmp_groups * 128ULL * 2ULL;
        lamq_reset_engine_cache_kernel<<<101, 256, 0, stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
    }
};

