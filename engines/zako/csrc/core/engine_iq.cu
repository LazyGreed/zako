// qwen4_fast_iq: Multi-Arch C++17 + CUDA Engine for Qwen4-35B-A3B GSQ-RCO / GGUF
// Targets Ampere (sm_86 RTX 3090 24GB), Ada (sm_89 RTX 4070 12GB / 4090 24GB), and Blackwell (sm_120 RTX 5090 32GB).
//
// Build (multi-arch fatbin):
//   nvcc -O3 -std=c++17 --use_fast_math \
//     -gencode arch=compute_86,code=sm_86 \
//     -gencode arch=compute_89,code=sm_89 \
//     -gencode arch=compute_120,code=sm_120 \
//     csrc/engine_iq.cu -lcublas -o qwen4_fast_iq

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <fcntl.h>
#include <malloc.h>
#include <unistd.h>
#include <poll.h>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <array>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <random>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <thread>
#include <future>
#include <mutex>
#include <deque>
#include <atomic>
#ifdef _WIN32
#define fseeko _fseeki64
#define ftello _ftelli64
#endif
#ifdef __linux__
#include <sys/syscall.h>
#include <sys/mman.h>
#include <linux/io_uring.h>
static inline int zako_io_uring_setup(unsigned entries, struct io_uring_params* p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}
static inline int zako_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
    return (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, nullptr, 0);
}
#endif

#include "model_format_iq.hpp"
#include "kernels_iq_sm86.cuh"
#include "cpu_cold_moe.hpp"
#include "../include/kv_page_pool.hpp"
#include "lamq_rtr_common.hpp"
#include "cpu_cold_lamq.hpp"
#include "kernels_lamq_sm86.cuh"

__global__ void k_mirror_bf16_to_f32(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const __nv_bfloat16* s = src + (size_t)t * 2048;
    float* d = dst + (size_t)t * 2048;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int c = tid + i * 256;
        d[c] = __bfloat162float(s[c]);
    }
}
__global__ void k_qsa_tile_pos_offset(const int* __restrict__ base_pos, int offset, int* __restrict__ out_pos) {
    out_pos[0] = base_pos[0] + offset;
}
#include "engine_contracts.hpp"
#include "../include/expert_residency.hpp"

using namespace q4iq;

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while(0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "CUBLAS ERROR %s:%d: status=%d\n", __FILE__, __LINE__, (int)_s); \
        std::exit(1); \
    } \
} while(0)

static inline size_t align256(size_t x) { return (x + 255ULL) & ~255ULL; }

static inline double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

// ============================================================================
// .q4iq Flat Binary Reader (streaming / partial load so experts split cleanly!)
// ============================================================================
struct Q4IQFile {
    std::string path;
    FILE* fp = nullptr;
    Q4IQHeader hdr{};
    std::unordered_map<std::string, Q4IQTensorEntry> map;

    void open(const std::string& p) {
        path = p;
        fp = fopen(p.c_str(), "rb");
        if (!fp) { fprintf(stderr, "Cannot open %s\n", p.c_str()); std::exit(1); }
        if (fread(&hdr, sizeof(hdr), 1, fp) != 1 || hdr.magic != Q4IQ_MAGIC) {
            fprintf(stderr, "Invalid .q4iq header in %s\n", p.c_str()); std::exit(1);
        }
        std::vector<Q4IQTensorEntry> ents(hdr.n_tensors);
        if (fread(ents.data(), sizeof(Q4IQTensorEntry), hdr.n_tensors, fp) != hdr.n_tensors) {
            fprintf(stderr, "Truncated .q4iq table in %s\n", p.c_str()); std::exit(1);
        }
        for (const auto& e : ents) map[std::string(e.name)] = e;
    }

    const Q4IQTensorEntry& entry(const std::string& name) const {
        auto it = map.find(name);
        if (it == map.end()) {
            fprintf(stderr, "Missing tensor '%s' in %s\n", name.c_str(), path.c_str());
            std::exit(1);
        }
        return it->second;
    }

    bool has(const std::string& name) const { return map.find(name) != map.end(); }

    void read_slice(uint64_t file_off, void* dst, size_t nbytes) {
        fseeko(fp, (int64_t)file_off, SEEK_SET);
        size_t done = 0;
        uint8_t* p = reinterpret_cast<uint8_t*>(dst);
        while (done < nbytes) {
            size_t chunk = std::min<size_t>(nbytes - done, 64ULL << 20);
            size_t got = fread(p + done, 1, chunk, fp);
            if (got == 0) { fprintf(stderr, "Short read in %s\n", path.c_str()); std::exit(1); }
            done += got;
        }
    }

    void read_tensor_host(const std::string& name, void* dst) {
        const auto& e = entry(name);
        read_slice(e.offset, dst, e.nbytes);
    }

    void close() { if (fp) { fclose(fp); fp = nullptr; } }
};

// Lightweight tensor descriptor (device or zero-copy UVA pointer + GGML type + shape)
struct GMat {
    const uint8_t* ptr = nullptr;
    uint32_t gtype     = 0;
    int N              = 0;
    int K              = 0;
    size_t row_bytes   = 0;
    size_t nbytes      = 0;
    bool is_s8tc       = false;

    GMat slice_rows(int row0, int new_N) const {
        GMat m = *this;
        m.N = new_N;
        if (is_s8tc) {
            size_t tb = s8tc_tile_bytes_rt(gtype);
            m.ptr += (size_t)(row0 >> 4) * (size_t)(K >> 5) * tb;
            m.nbytes = (size_t)((new_N + 15) >> 4) * (size_t)(K >> 5) * tb;
        } else {
            m.ptr += (size_t)row0 * row_bytes;
            m.nbytes = (size_t)new_N * row_bytes;
        }
        return m;
    }
};

struct LayerWeightsIQ {
    // Hyper-connections
    const float *ahc_norm = nullptr, *mhc_norm = nullptr;
    GMat ahc_down_inj, ahc_up, mhc_down_inj, mhc_up;

    // GDN (l % 4 != 3)
    GMat gdn_qkvz, gdn_ba, gdn_out;
    const float *gdn_conv = nullptr, *gdn_neg_A = nullptr, *gdn_dt_bias = nullptr, *gdn_norm = nullptr;

    // QSA (l % 4 == 3)
    GMat attn_q, attn_k, attn_v, attn_o, attn_idx_qk;
    const float *attn_q_norm = nullptr, *attn_k_norm = nullptr, *attn_idx_qn = nullptr, *attn_idx_kn = nullptr;

    // MoE Router + Shared Expert
    GMat moe_router, moe_sh_g, moe_sh_u, moe_sh_d;
    const float* moe_sh_gate = nullptr;

    // MoE Routed Experts (256 unified VRAM-or-UVA pointers!)
    uint32_t gu_type = 0, dn_type = 0;
    size_t gu_row_bytes = 0, dn_row_bytes = 0, up_off = 0, dn_off = 0, blob_bytes = 0;
    const uint8_t** d_exp_ptrs = nullptr;        // device array [256] of VRAM/UVA pointers!
    const uint8_t** d_exp_ptrs_staged = nullptr; // device array [256] of VRAM/staged-VRAM pointers (Prefill)!
    size_t cold_uva_off = 0, cold_bytes = 0;     // contiguous cold slab in h_exp_uva for async H2D prefill!
    std::array<const uint8_t*, NUM_EXPERTS> h_ptrs{};
    std::array<const uint8_t*, NUM_EXPERTS> h_ptrs_staged{};
    std::array<const uint8_t*, NUM_EXPERTS> h_ptrs_gpu_only{};
    std::array<bool, NUM_EXPERTS> in_vram{};
    std::array<bool, NUM_EXPERTS> is_nvme{};
    std::array<size_t, NUM_EXPERTS> nvme_stage_off{};
    uint64_t exp_file_off = 0;
    const uint8_t** d_exp_ptrs_gpu_only = nullptr;
    std::array<const uint8_t*, NUM_EXPERTS> h_cold_host_ptrs{};
};

struct DFlashLayerIQ {
    const __nv_bfloat16 *in_norm, *post_norm, *q_norm, *k_norm;
    const __nv_bfloat16 *aconv_base, *aconv_proj, *mconv_base, *mconv_proj;
    GMat qkv, o, gu, dn;
};

// Lightweight GGUF v3 header probe: returns true iff the file contains a tensor with exact name `target_name`.
static bool gguf_has_tensor(const std::string& path, const std::string& target_name) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    bool ok = true;
    auto rd_u32 = [&]() -> uint32_t { uint32_t v = 0; if (!ok || fread(&v, 4, 1, f) != 1) { ok = false; return 0; } return v; };
    auto rd_u64 = [&]() -> uint64_t { uint64_t v = 0; if (!ok || fread(&v, 8, 1, f) != 1) { ok = false; return 0; } return v; };
    auto skip_str = [&]() { uint64_t l = rd_u64(); if (ok && fseeko(f, (int64_t)l, SEEK_CUR) != 0) ok = false; };
    std::function<void(uint32_t)> skip_val = [&](uint32_t vt) {
        if (!ok) return;
        if      (vt == 0 || vt == 1 || vt == 7)  { if (fseeko(f, 1, SEEK_CUR) != 0) ok = false; }
        else if (vt == 2 || vt == 3)             { if (fseeko(f, 2, SEEK_CUR) != 0) ok = false; }
        else if (vt == 4 || vt == 5 || vt == 6)  { if (fseeko(f, 4, SEEK_CUR) != 0) ok = false; }
        else if (vt == 10 || vt == 11 || vt == 12) { if (fseeko(f, 8, SEEK_CUR) != 0) ok = false; }
        else if (vt == 8) skip_str();
        else if (vt == 9) {
            uint32_t et = rd_u32();
            uint64_t n = rd_u64();
            if (!ok) return;
            if (et == 0 || et == 1 || et == 7)       { if (fseeko(f, (int64_t)n * 1, SEEK_CUR) != 0) ok = false; }
            else if (et == 2 || et == 3)             { if (fseeko(f, (int64_t)n * 2, SEEK_CUR) != 0) ok = false; }
            else if (et == 4 || et == 5 || et == 6)  { if (fseeko(f, (int64_t)n * 4, SEEK_CUR) != 0) ok = false; }
            else if (et == 10 || et == 11 || et == 12) { if (fseeko(f, (int64_t)n * 8, SEEK_CUR) != 0) ok = false; }
            else { for (uint64_t i = 0; i < n && ok; ++i) skip_val(et); }
        } else {
            ok = false;
        }
    };
    char magic[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) != 0) { fclose(f); return false; }
    (void)rd_u32(); // version
    uint64_t nt = rd_u64(), nkv = rd_u64();
    for (uint64_t i = 0; i < nkv && ok; ++i) {
        skip_str();
        uint32_t vt = rd_u32();
        skip_val(vt);
    }
    bool found = false;
    for (uint64_t i = 0; i < nt && ok; ++i) {
        uint64_t nl = rd_u64();
        if (!ok) break;
        if (nl == target_name.size()) {
            std::string tname(nl, '\0');
            if (fread(&tname[0], 1, nl, f) != nl) { ok = false; break; }
            if (tname == target_name) { found = true; break; }
        } else {
            if (fseeko(f, (int64_t)nl, SEEK_CUR) != 0) { ok = false; break; }
        }
        uint32_t nd = rd_u32();
        if (!ok || fseeko(f, (int64_t)nd * 8 + 12, SEEK_CUR) != 0) { ok = false; break; }
    }
    fclose(f);
    return ok && found;
}

// Parse GGUF header of PLE table (IQ4_NL or Q5_1) to locate raw tensor offset, byte size, and GGML type!
static uint64_t find_gguf_first_tensor_offset(const std::string& path, uint64_t& out_nbytes, uint32_t* out_gtype = nullptr) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "Cannot open PLE GGUF %s\n", path.c_str()); std::exit(1); }
    auto rd_u32 = [&]() { uint32_t v=0; if (fread(&v,4,1,f)!=1) exit(1); return v; };
    auto rd_u64 = [&]() { uint64_t v=0; if (fread(&v,8,1,f)!=1) exit(1); return v; };
    auto skip_str = [&]() { uint64_t l = rd_u64(); fseeko(f, (int64_t)l, SEEK_CUR); };
    std::function<void(uint32_t)> skip_val = [&](uint32_t vt) {
        if (vt==0||vt==1||vt==7) fseeko(f, 1, SEEK_CUR);
        else if (vt==2||vt==3)   fseeko(f, 2, SEEK_CUR);
        else if (vt==4||vt==5||vt==6) fseeko(f, 4, SEEK_CUR);
        else if (vt==10||vt==11||vt==12) fseeko(f, 8, SEEK_CUR);
        else if (vt==8) skip_str();
        else if (vt==9) {
            uint32_t et = rd_u32(); uint64_t n = rd_u64();
            for (uint64_t i=0; i<n; ++i) skip_val(et);
        }
    };
    char magic[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) != 0) {
        fprintf(stderr, "Not a valid GGUF: %s\n", path.c_str()); std::exit(1);
    }
    rd_u32(); // ver
    uint64_t nt = rd_u64(), nkv = rd_u64();
    uint64_t align = 32;
    for (uint64_t i = 0; i < nkv; ++i) {
        uint64_t kl = rd_u64();
        std::string k(kl, '\0');
        if (fread(&k[0], 1, kl, f) != kl) exit(1);
        uint32_t vt = rd_u32();
        if (k == "general.alignment" && vt == 4) align = rd_u32();
        else skip_val(vt);
    }
    uint64_t toff = 0, numel = 1;
    uint32_t tt = 0;
    bool found_ple = false;
    for (uint64_t i = 0; i < nt; ++i) {
        uint64_t nl = rd_u64();
        std::string tname(nl, '\0');
        if (fread(&tname[0], 1, nl, f) != nl) exit(1);
        uint32_t nd = rd_u32();
        uint64_t ne = 1;
        for (uint32_t d = 0; d < nd; ++d) ne *= rd_u64();
        uint32_t t = rd_u32();
        uint64_t o = rd_u64();
        if (tname == "per_layer_token_embd.weight" || (!found_ple && i == 0)) {
            toff = o; numel = ne; tt = t;
            if (tname == "per_layer_token_embd.weight") found_ple = true;
        }
    }
    uint64_t cur = (uint64_t)ftello(f);
    uint64_t data_start = (cur + align - 1) & ~(align - 1);
    fclose(f);
    if (out_gtype) *out_gtype = tt;
    const bw_contract::PleCodec ple_codec = bw_contract::PleCodec::from_ggml_type(tt);
    const size_t blk_sz = ple_codec.is_valid() ? ple_codec.block_elems : ggml_blck_size(tt);
    const size_t typ_sz = ple_codec.is_valid() ? ple_codec.block_bytes : ggml_type_size(tt);
    if (blk_sz == 0 || typ_sz == 0) {
        fprintf(stderr, "Unsupported PLE GGUF tensor type %u in %s\n", tt, path.c_str());
        std::exit(1);
    }
    out_nbytes = (numel / blk_sz) * typ_sz;
    return data_start + toff;
}

// ============================================================================
// Main Multi-Arch Qwen4 IQ Engine
// ============================================================================
struct StepIn { int pos; int df_ctx_len; int64_t anchor; };
struct StepOut { int64_t verify_ids[8]; int n_acc; int pad; };

__global__ void k_df_pack_step_res(
    const int64_t* __restrict__ out_ids,
    const int64_t* __restrict__ df_block,
    StepOut* __restrict__ h_out_dev,
    int verify_T
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int n_acc = 1;
        for (int k = 0; k < verify_T - 1; ++k) {
            if (out_ids[k] == df_block[k + 1]) n_acc++;
            else break;
        }
        for (int k = 0; k < verify_T; ++k) h_out_dev->verify_ids[k] = out_ids[k];
        h_out_dev->n_acc = n_acc;
    }
}

struct Qwen4IQEngine {
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas_h = nullptr;
    void* d_cublas_ws = nullptr;
    int max_seq = 262144;
    int max_groups = 65536;
    bool kv_in_uva = false;
    int kv_mode = 1; // 0=BF16, 1=INT8, 2=INT4
    int pf_chunk = 256;
    int max_verify_T = 8;
    int df_verify_T = 4;
    int idx_batch = 64;
    bool use_s8tc_packed = false;
    bool disable_wy = false;
    bool has_dflash = false;
    bool has_cvec   = false;
    float cvec_scale_mult = 1.0f;
    int df_vocab_limit = VOCAB_SIZE;
    int gpu_sm_count = 0;
    int gpu_sm_major = 0;

    // Weight storage slabs
    uint8_t* d_dense_slab   = nullptr;
    uint8_t* d_dense_s8tc   = nullptr; // Wave 4: 16x32 coalesced INT8-TC packed dense weights!
    uint8_t* d_df_lm_q4     = nullptr; // Wave 4: on-GPU Q4_0 s8tc_packed DFlash2 LM-head (272.8 MiB)
    uint8_t* d_exp_vram     = nullptr;
    uint8_t* h_exp_uva      = nullptr; // zero-copy UVA pinned RAM (cold experts on 12GB 4070)
    uint8_t* d_exp_uva_dev  = nullptr;
    uint8_t* d_exp_stage    = nullptr; // VRAM staging slab (prefill H2D stage + Wave 65 idle-slab decode hot-expert cache!)
    size_t   exp_stage_cap  = 0;
    struct StageCacheSlot { int layer; int exp; size_t off; };
    std::vector<StageCacheSlot> stage_cache_slots;
    std::vector<int> stage_slot_of = std::vector<int>(NUM_LAYERS * NUM_EXPERTS, -1);
    std::vector<std::pair<int, int>> stage_promo_q;
    size_t   stage_rr = 0;
    uint8_t* h_swap_bounce = nullptr;
    size_t   swap_bounce_cap = 0;
    std::vector<uint32_t> h_exp_short = std::vector<uint32_t>(NUM_LAYERS * NUM_EXPERTS, 0);
    uint64_t rebalance_epoch = 0;
    std::vector<std::pair<int, int>> expert_init_order;
    bool     stage_cache_active = false;
    bool     use_stage_decode_cache = true;
    cudaStream_t exp_copy_stream = nullptr;
    cudaEvent_t  ev_stage_done   = nullptr;
    cudaEvent_t  ev_moe_done     = nullptr;
    cudaEvent_t  ev_sh_done      = nullptr;
    cudaEvent_t  ev_pf_h2d_done[2]{};
    bool use_async_pf_stage      = true;
    bool use_dynamic_residency   = true;
    bool use_cpu_cold_moe        = true;
    bool use_adaptive_spec       = true;
    bool use_conf_spec           = true;
    std::vector<uint32_t> h_exp_hist = std::vector<uint32_t>(NUM_LAYERS * NUM_EXPERTS, 0);
    std::vector<float>    h_exp_ewma = std::vector<float>(NUM_LAYERS * NUM_EXPERTS, 0.0f);
    bw_contract::AllocationLedger alloc_ledger;

    template <typename T>
    void vram_alloc(T** ptr, size_t bytes, const char* tag) {
        char err[256] = {};
        if (!alloc_ledger.check_before_alloc(bytes, true, tag, err, sizeof(err))) {
            fprintf(stderr, "%s\n", err);
            alloc_ledger.print_summary(stderr);
            std::exit(1);
        }
        CUDA_CHECK(cudaMalloc(ptr, bytes));
        alloc_ledger.record_alloc((void*)(*ptr), bytes, true, tag);
    }

    void vram_free(void* ptr) {
        if (!ptr) return;
        alloc_ledger.record_free(ptr, true);
        CUDA_CHECK(cudaFree(ptr));
    }

    template <typename T>
    void pinned_alloc(T** ptr, size_t bytes, unsigned int flags, const char* tag) {
        char err[256] = {};
        if (!alloc_ledger.check_before_alloc(bytes, false, tag, err, sizeof(err))) {
            fprintf(stderr, "%s\n", err);
            alloc_ledger.print_summary(stderr);
            std::exit(1);
        }
        CUDA_CHECK(cudaHostAlloc(ptr, bytes, flags));
        alloc_ledger.record_alloc((void*)(*ptr), bytes, false, tag);
    }

    void pinned_free(void* ptr) {
        if (!ptr) return;
        alloc_ledger.record_free(ptr, false);
        CUDA_CHECK(cudaFreeHost(ptr));
    }
    bw_contract::HardwareProfile hw_profile = bw_contract::HardwareProfile::rtx3050_6gb();
    int  cpu_cold_threads        = bw_contract::MemoryBudgetContract::MAX_CPU_THREADS_HARD;
    int  gpu_cold_pct            = -1; // -1 = auto (35% when max_slots > 1, else 0%)
    int*         h_cold_topk_ids = nullptr; // [16 * 8]
    int*         d_cold_topk_ids = nullptr; // mapped device ptr
    float*       h_cold_topk_w   = nullptr; // [16 * 8]
    float*       d_cold_topk_w   = nullptr; // mapped device ptr
    block_q8_1*  h_cold_x_q8     = nullptr; // [16 * 64]
    block_q8_1*  d_cold_x_q8     = nullptr; // mapped device ptr
    float*       h_cold_part8    = nullptr; // [16 * 8 * 2048]
    float*       h_cold_packed   = nullptr; // [16 * 8 * 2048]
    float*       d_cold_packed   = nullptr; // [16 * 8 * 2048]
    int*         h_cold_dst_idx  = nullptr; // [16 * 8]
    int*         d_cold_dst_idx  = nullptr; // [16 * 8]
    float*       h_cold_x_f32    = nullptr; // [16 * 2048] for native LAMQ CPU cold
    float*       d_cold_x_f32    = nullptr; // mapped device ptr

    // Native LookAtMyQuant (LAMQ) rtr3/rtr4 + switchable router mode
    static constexpr int LAMQ_CHUNK_B = 2048;
    uint8_t* d_phase_arena = nullptr;
    size_t   phase_arena_bytes = 0;
    bool use_lamq = false;
    std::string lamq_experts_path;
    std::string lamq_meta_path;
    std::string lamq_router_mode = "sweetspot";
    std::vector<float> h_lamq_lut3, h_lamq_lut4, h_lamq_gu_s_in;
    std::vector<uint8_t> h_lamq_ram_mask;
    std::vector<lamq::LamqExpEntry> h_lamq_entries;
    size_t lamq_max_blob_bytes = 0;
    uint8_t* d_nvme_exp_data_dev = nullptr;
    const uint8_t** h_lamq_ptrs_pinned = nullptr;
    const uint8_t** d_lamq_miss_ptrs = nullptr;
    const uint8_t** h_lamq_miss_ptrs_pinned = nullptr;
    int h_lamq_miss_prev_eids[NUM_LAYERS][NUM_EXPERTS]{};
    int h_lamq_miss_prev_cnt[NUM_LAYERS]{};
    bool use_nvme_overlap = true;
    float *d_lamq_lut3 = nullptr, *d_lamq_lut4 = nullptr, *d_lamq_gu_s_in = nullptr;
    float *d_lamq_xr_gu = nullptr, *d_lamq_gu_y = nullptr, *d_lamq_xr_dn = nullptr, *d_lamq_dn_y = nullptr;
    int   *d_lamq_grp_eids = nullptr, *d_lamq_grp_counts = nullptr, *d_lamq_grp_slots = nullptr, *d_lamq_num_groups = nullptr;
    inline size_t exp_blob_bytes(int l, int e) const {
        return use_lamq ? (size_t)h_lamq_entries[(size_t)l * NUM_EXPERTS + e].nbytes : layers[l].blob_bytes;
    }

    // Wave 62 + Wave 115 + Wave 118: Multi-user continuous batching slots + Shared Two-Tier Paged KV Pool
    static constexpr int KV_PAGE_TOKENS = 256;
    static constexpr int kMaxPhysPages = 32768;
    int max_slots = 1;
    int max_parked_slots = 0;
    int total_slots = 1;
    int slot_max_seq = 262144;
    int cur_kv_base = 0;
    bool use_paged_kv = true;
    int kv_num_pages = 0;
    int cur_paged_slot = -1;
    int* h_kv_page_table_mapped = nullptr; // [total_slots * kv_num_pages] mapped pinned host ptr
    int* d_kv_page_table = nullptr;        // device alias of h_kv_page_table_mapped
    zako_kv::PagedKvPool kv_pool;
    zako_kv::ParkedSlotScheduler slot_scheduler;
    void**  h_k_page_ptrs[NUM_QSA_LAYERS]{};
    void**  h_v_page_ptrs[NUM_QSA_LAYERS]{};
    half**  h_ks_page_ptrs[NUM_QSA_LAYERS]{};
    half**  h_vs_page_ptrs[NUM_QSA_LAYERS]{};
    void**  d_k_page_ptrs[NUM_QSA_LAYERS]{};
    void**  d_v_page_ptrs[NUM_QSA_LAYERS]{};
    half**  d_ks_page_ptrs[NUM_QSA_LAYERS]{};
    half**  d_vs_page_ptrs[NUM_QSA_LAYERS]{};
    std::vector<void*> kv_host_slabs_owned;
    std::vector<int> slot_kv_reserved_pages;

    ~Qwen4IQEngine() {
        for (void* p : kv_host_slabs_owned) {
            if (p) cudaFreeHost(p);
        }
        kv_host_slabs_owned.clear();
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            if (h_k_page_ptrs[q])  { cudaFreeHost(h_k_page_ptrs[q]);  h_k_page_ptrs[q] = nullptr; }
            if (h_v_page_ptrs[q])  { cudaFreeHost(h_v_page_ptrs[q]);  h_v_page_ptrs[q] = nullptr; }
            if (h_ks_page_ptrs[q]) { cudaFreeHost(h_ks_page_ptrs[q]); h_ks_page_ptrs[q] = nullptr; }
            if (h_vs_page_ptrs[q]) { cudaFreeHost(h_vs_page_ptrs[q]); h_vs_page_ptrs[q] = nullptr; }
        }
        if (h_kv_page_table_mapped) {
            cudaFreeHost(h_kv_page_table_mapped);
            h_kv_page_table_mapped = nullptr;
            d_kv_page_table = nullptr;
        }
    }
    int64_t*       d_ple_prev_all = nullptr;
    __nv_bfloat16* d_ple_conv_state_all = nullptr;
    float*         d_gdn_state_all[30]{};
    float*         d_gdn_conv_state_all[30]{};
    int*           d_batch_slots   = nullptr; // [16]
    int*           d_batch_pos     = nullptr; // [16]
    int*           d_batch_kv_base = nullptr; // [16]
    size_t dyn_residency_steps   = 0;
    uint8_t* h_embed_uva    = nullptr; // zero-copy UVA pinned RAM for token_embd on <=16GB GPUs
    const __nv_bfloat16* d_embed = nullptr;
    // Wave 65B: On-demand embed_tokens (16 MiB hot-token cache, saves 0.95 GiB pinned RAM!)
    bool     embed_on_demand = true;
    int      embed_fd        = -1;
    uint64_t embed_file_off  = 0;
    size_t   embed_row_bytes = 0;
    uint32_t embed_gtype     = 0;
    static constexpr size_t EMB_CACHE_BITS  = 15; // Wave 85: 32,768 slots * 4,104 B = 128.0 MiB
    static constexpr size_t EMB_CACHE_SLOTS = (1ULL << EMB_CACHE_BITS);
    struct EmbCacheEntry { int64_t tok; __nv_bfloat16 vals[HIDDEN_SIZE]; };
    std::vector<EmbCacheEntry> emb_cache;
    __nv_bfloat16* h_embed_hyper_tmp = nullptr; // [512, 8192] pinned (8 MiB)
    __nv_bfloat16* h_embed_hyper_pf_alt = nullptr; // Wave 113: double-buffered prefill embed (8 MiB)
    __nv_bfloat16* h_df_anchor_emb   = nullptr; // [2048] pinned (4 KB)
    __nv_bfloat16* d_df_mask7        = nullptr; // [7, 2048] VRAM (28 KB)
    struct PinnedStepIO { StepIn in; StepOut out; int64_t draft_blk[256]; int64_t verify_ids[256]; float df_probs[8]; int64_t df_q_ids[7 * 16]; float df_q_probs[7 * 16]; float lm_top32_v[128 * 32]; int32_t lm_top32_i[128 * 32]; };
    float*   d_lm_top32_v = nullptr;
    int*     d_lm_top32_i = nullptr;
    PinnedStepIO* h_io = nullptr;
    StepIn*  d_step_in  = nullptr;
    StepOut* d_step_out = nullptr;
    uint8_t* d_df_slab      = nullptr;
    uint8_t* h_df_cb_uva    = nullptr; // zero-copy UVA for pred_cb + succ_cb (0 MiB VRAM!)
    const __nv_bfloat16 *d_df_pred_cb = nullptr, *d_df_succ_cb = nullptr;

    // Zero-copy UVA PLE IQ4_NL table (11.52 GB host pinned RAM)
    uint8_t* h_ple_uva      = nullptr;
    const block_iq4_nl* d_ple_tbl = nullptr;
    // Wave 65: Hard <= 15 GiB Host RAM cap via on-demand pread() PLE + hot-row cache (IQ4_NL & Q5_1)
    int      ram_cap_mb     = bw_contract::MemoryBudgetContract::MAX_RAM_CAP_MB_HARD;
    bool     ple_on_demand  = true;
    int      ple_fd         = -1;
    bool     ple_direct_io  = false;
    bool     embed_direct_io = false;
    uint64_t ple_file_off   = 0;
    uint64_t ple_file_bytes = 0;
    bw_contract::PleCodec ple_codec = bw_contract::PleCodec::iq4_nl();
    // Wave 66: Built-in per-layer critical-path profiler (BW_PROFILE_LAYERS=1)
    int      profile_layers = 0;
    FILE*    route_trace_fp = nullptr;
    FILE*    df_trace_fp    = nullptr;
    uint32_t route_trace_step = 0;
    bool     profile_roofline = false;
    uint64_t prof_steps = 0;
    double prof_embed_ms = 0, prof_ple_ms = 0, prof_attn_ms = 0, prof_router_ms = 0;
    double prof_gdn_ms = 0, prof_qsa_idx_ms = 0, prof_qsa_attn_ms = 0, prof_nvme_ms = 0;
    uint64_t prof_nvme_misses = 0;
    double prof_gpu_moe_ms = 0, prof_cold_d2h_ms = 0, prof_cold_avx_ms = 0, prof_cold_h2d_ms = 0;
    double prof_combine_ms = 0, prof_lm_ms = 0, prof_total_ms = 0;
    uint64_t prof_cold_exps_total = 0, prof_hot_exps_total = 0;
    uint64_t prof_uniq_cold_total = 0, prof_cold_bytes_total = 0;
    uint64_t step_uniq_cold = 0, step_cold_bytes = 0, step_cold_assign = 0, step_tot_assign = 0;

    static ssize_t pread_exact(int fd, void* dst, size_t len, uint64_t foff, bool use_dio) {
        if (!use_dio) return pread(fd, dst, len, (off_t)foff);
        constexpr uint64_t ALIGN = 4096;
        uint64_t a_off = foff & ~(ALIGN - 1);
        size_t head = (size_t)(foff - a_off);
        size_t a_len = (head + len + ALIGN - 1) & ~(ALIGN - 1);
        struct alignas(4096) DioBuf { uint8_t b[16384]; };
        static thread_local DioBuf dio_buf_s;
        uint8_t* dio_buf = dio_buf_s.b;
        if (a_len <= sizeof(dio_buf_s.b)) {
            ssize_t got = pread(fd, dio_buf, a_len, (off_t)a_off);
            if (got >= (ssize_t)(head + len)) {
                memcpy(dst, dio_buf + head, len);
                return (ssize_t)len;
            }
            return -1;
        }
        return pread(fd, dst, len, (off_t)foff);
    }
    int64_t  h_ple_mult[3]  = {};
    int64_t  h_ple_offs[16] = {};
    int64_t  h_ple_vsz[16]  = {};
    // Wave 73: Tier-4 NVMe O_DIRECT cold-expert offloading + 256-slot (432 MiB) aligned cache
    int      nvme_cold_pct  = -1; // -1 = dynamic RAM-budget auto-partitioning for <10 GiB host RAM
    int      exp_direct_fd  = -1;
    bool     exp_direct_io  = false;
    static constexpr size_t NVME_EXP_SETS  = 64;
    static constexpr size_t NVME_EXP_WAYS  = 8;
    static constexpr size_t NVME_EXP_SLOTS = NVME_EXP_SETS * NVME_EXP_WAYS; // 512 slots (~864 MiB), 8-way Clock
    std::array<uint8_t, NVME_EXP_SETS> nvme_set_rr{};
    struct NvmeExpSlot { int32_t layer = -1; int32_t exp = -1; uint8_t ref = 0; };
    std::vector<NvmeExpSlot> nvme_exp_slots;
    uint8_t* nvme_exp_data  = nullptr;
    size_t   nvme_slot_bytes = 0;
    uint8_t* nvme_dio_tmp   = nullptr;
    size_t   nvme_dio_cap   = 0;
    uint64_t nvme_exp_misses = 0;
    static constexpr size_t PLE_CACHE_BITS  = 21; // Wave 85: 2,097,152 slots * 104 B = 208.0 MiB (fits IQ4_NL & Q5_1)
    static constexpr size_t PLE_CACHE_SLOTS = (1ULL << PLE_CACHE_BITS);
    struct PleCacheEntry { int64_t row; uint8_t raw[bw_contract::PleCodec::MAX_ROW_BYTES]; };
    std::vector<PleCacheEntry> ple_cache;
    uint64_t ple_cache_misses = 0;
    int64_t*       h_ple_tok_tmp   = nullptr;
    int*           h_ple_slots_tmp = nullptr;
    int64_t*       h_ple_prev_tmp  = nullptr;
    __nv_bfloat16* h_ple_emb_tmp   = nullptr;
    __nv_bfloat16* h_ple_emb_pf_alt = nullptr; // Wave 113: double-buffered prefill PLE (2 MiB)

    // Global tensors
    GMat w_lm_head, w_out_hc_down, w_out_hc_up;
    const float* w_out_hc_norm = nullptr;
    const int64_t *d_ple_mult = nullptr, *d_ple_offs = nullptr, *d_ple_vsz = nullptr;
    GMat w_ple_key, w_ple_val;
    const float *w_ple_nk = nullptr, *w_ple_nq = nullptr, *w_ple_nc = nullptr;
    const __nv_bfloat16* w_ple_conv = nullptr;
    LayerWeightsIQ layers[NUM_LAYERS];

    // Control vector
    float* d_cvec_dirs   = nullptr; // [40, 2048]
    float  h_cvec_scales[NUM_LAYERS]{};

    // DFlash2 weights
    GMat df_fc;
    const __nv_bfloat16 *df_hnorm = nullptr, *df_norm = nullptr, *df_sel_hproj = nullptr;
    DFlashLayerIQ df_layers[DF_NUM_LAYERS];

    // Persistent States
    int64_t* d_ple_prev = nullptr;        // [2]
    __nv_bfloat16* d_ple_conv_state = nullptr; // [9, 8192]
    float* d_gdn_state[30]{};             // [32, 128, 128]
    float* d_gdn_conv_state[30]{};        // [3, 8192]
    __nv_bfloat16* d_gdn_preconv[30]{};   // [max_verify_T, 8192] BF16 (bit-exact!)
    float** d_gdn_conv_ptrs = nullptr;
    __nv_bfloat16** d_gdn_preconv_ptrs = nullptr;
    float* d_gdn_ba_save[30]{};           // [8, 64]
    __nv_bfloat16* d_gdn_qkvz_save[30]{}; // [8, 12288] post-conv for exact rollback replay

    // KV Cache (10 QSA layers)
    void* d_k_cache[NUM_QSA_LAYERS]{};
    void* d_v_cache[NUM_QSA_LAYERS]{};
    half* d_k_scales[NUM_QSA_LAYERS]{};
    half* d_v_scales[NUM_QSA_LAYERS]{};
    int8_t* d_idx_k_grp[NUM_QSA_LAYERS]{};
    float*  d_idx_k_sc[NUM_QSA_LAYERS]{};
    __nv_bfloat16* d_idx_tail[NUM_QSA_LAYERS]{};      // [3, 128]
    __nv_bfloat16* d_idx_raw_save[NUM_QSA_LAYERS]{};  // [8, 128]

    // DFlash2 KV Cache (circular window 2048)
    __nv_bfloat16* d_df_k_cache[DF_NUM_LAYERS]{};
    __nv_bfloat16* d_df_v_cache[DF_NUM_LAYERS]{};

    // Scratch / Activations (sized for pf_chunk = 256!)
    int64_t* d_tok_ids    = nullptr; // [pf_chunk]
    int64_t* d_out_ids    = nullptr; // [8]
    int*     d_pos        = nullptr; // [1]
    int*     d_df_ctx_len = nullptr; // [1]
    __nv_bfloat16 *d_hyper = nullptr, *d_normed = nullptr, *d_hc_down = nullptr, *d_hc_up = nullptr, *d_mixed = nullptr;
    float *d_hc_down_inj_f32 = nullptr, *d_inj_w = nullptr;
    block_q8_1 *d_q8_8192 = nullptr, *d_q8_256 = nullptr, *d_q8_2048 = nullptr, *d_q8_4096 = nullptr, *d_q8_512 = nullptr;

    __nv_bfloat16 *d_ple_emb = nullptr, *d_ple_k = nullptr, *d_ple_kn = nullptr, *d_ple_qn = nullptr, *d_ple_v = nullptr;
    __nv_bfloat16 *d_ple_gv = nullptr, *d_ple_gvn = nullptr;

    __nv_bfloat16 *d_gdn_qkvz = nullptr, *d_gdn_core = nullptr, *d_block_out = nullptr;
    float* d_gdn_ba_f32 = nullptr;

    __nv_bfloat16 *d_q_raw = nullptr, *d_k_raw = nullptr, *d_v_raw = nullptr, *d_idx_qk = nullptr;
    __nv_bfloat16 *d_q_rot = nullptr, *d_q_gate = nullptr, *d_attn_out = nullptr;
    int8_t* d_idx_q_s8 = nullptr;
    float*  d_idx_q_sc = nullptr;
    float*  d_qsa_scores = nullptr; // [max_b_scores, max_groups]
    int*    d_qsa_topk   = nullptr; // [pf_chunk, 512]
    // Wave 5: Zero-Extra-VRAM Union-KV Staging for UVA INT4 KV (carved from Phase 2b arena tail)
    bool     use_kv_stage      = true;
    int      kv_stage_max_groups = 0;
    int      kv_stage_max_qt   = 0;
    uint8_t* d_kv_stage_k      = nullptr;
    uint8_t* d_kv_stage_v      = nullptr;
    half*    d_kv_stage_ks     = nullptr;
    half*    d_kv_stage_vs     = nullptr;
    int*     d_kv_stage_glist  = nullptr;
    int*     d_kv_stage_topk   = nullptr;
    int*     d_kv_stage_gmap   = nullptr; // 256 KiB persistent map (-1 initialized)
    int*     d_kv_stage_num_u  = nullptr; // 4B persistent counter
    float *d_part_O = nullptr, *d_part_m = nullptr, *d_part_l = nullptr;

    float *d_router_logits = nullptr, *d_topk_w = nullptr, *d_moe_part8 = nullptr;
    int   *d_topk_ids = nullptr, *d_exp_cnt = nullptr, *d_exp_off = nullptr, *d_act_exp = nullptr, *d_n_act = nullptr;
    int   *d_sorted_tok = nullptr, *d_sorted_slot = nullptr;
    int   *d_tile_exp = nullptr, *d_tile_start = nullptr, *d_tile_cnt = nullptr, *d_n_tiles = nullptr;
    float *d_hc_part4 = nullptr;
    uint32_t* d_exp_hist = nullptr; // optional [40, 256] frequency profile recorder
    block_q8_1* d_moe_inter_q8 = nullptr;
    __nv_bfloat16 *d_sh_g = nullptr, *d_sh_u = nullptr, *d_sh_act = nullptr, *d_sh_out = nullptr;
    float* d_sh_gate_f32 = nullptr;

    float* d_lm_part_v = nullptr;
    int*   d_lm_part_i = nullptr;

    // Prefill cuBLAS workspace: W [12288, 2048] (48 MiB) + A_f16 [C, 4096] (8 MiB for 114-TFLOPS FP16-TC prefill!)
    __nv_bfloat16* d_pf_W_bf16 = nullptr;
    half* d_pf_A_f16 = nullptr;

    // Wave 4.5 Chunk-64 Schur-Complement WY Gated DeltaNet prefill workspace (~37.6 MiB at C=1024, 0 MiB on 12GB!)
    __nv_bfloat16 *d_wy_W = nullptr, *d_wy_U = nullptr, *d_wy_Q = nullptr, *d_wy_K = nullptr, *d_wy_Mqk = nullptr;
    float *d_wy_Glast = nullptr, *d_wy_halo = nullptr;

    // DFlash2 scratch
    __nv_bfloat16 *d_df_taps = nullptr, *d_df_ctx_h = nullptr, *d_df_ctx_kv = nullptr;
    __nv_bfloat16 *d_df_x = nullptr, *d_df_xn = nullptr, *d_df_c1 = nullptr, *d_df_coeffs = nullptr;
    __nv_bfloat16 *d_df_qkv = nullptr, *d_df_attn = nullptr, *d_df_o = nullptr, *d_df_gu = nullptr, *d_df_dn = nullptr;
    __nv_bfloat16 *d_df_hproj = nullptr;
    block_q8_1 *d_df_q8_10240 = nullptr, *d_df_q8_2048 = nullptr, *d_df_q8_6144 = nullptr;
    float *d_df_part_v = nullptr, *d_df_top16_v = nullptr;
    int   *d_df_part_i = nullptr;
    int64_t *d_df_top16_i = nullptr, *d_df_anchor = nullptr, *d_df_block = nullptr;
    float* d_df_probs = nullptr;
    int64_t* d_df_q_ids = nullptr;
    float* d_df_q_probs = nullptr;

    // CUDA Graphs (0 CPU launch overhead for T=1/8/16/32/64, DFlash2+Verify mega-graph, and commit[1..8]!)
    cudaGraphExec_t graph_t1_dense         = nullptr;
    cudaGraphExec_t graph_t1_sparse        = nullptr;
    cudaGraphExec_t graph_t1_ple_l0        = nullptr;
    cudaGraphExec_t graph_t1_ple_tail_dense  = nullptr;
    cudaGraphExec_t graph_t1_ple_tail_sparse = nullptr;
    cudaGraphExec_t graph_t1_ple_tail_topk32_dense  = nullptr;
    cudaGraphExec_t graph_t1_ple_tail_topk32_sparse = nullptr;
    static constexpr int TV_PLE_N = 5;
    static constexpr int TV_PLE_B[TV_PLE_N] = {4, 6, 8, 16, 32};
    cudaGraphExec_t graph_tv_ple_l0[TV_PLE_N]{};
    cudaGraphExec_t graph_tv_ple_tail_dense[TV_PLE_N]{};
    cudaGraphExec_t graph_tv_ple_tail_sparse[TV_PLE_N]{};
    cudaGraphExec_t graph_tv_ple_tail_topk32_dense[TV_PLE_N]{};
    cudaGraphExec_t graph_tv_ple_tail_topk32_sparse[TV_PLE_N]{};
    cudaGraphExec_t graph_t8_dense         = nullptr;
    cudaGraphExec_t graph_t8_sparse        = nullptr;
    cudaGraphExec_t graph_t16_dense        = nullptr;
    cudaGraphExec_t graph_t16_sparse       = nullptr;
    cudaGraphExec_t graph_t32_dense        = nullptr;
    cudaGraphExec_t graph_t32_sparse       = nullptr;
    cudaGraphExec_t graph_t64_dense        = nullptr;
    cudaGraphExec_t graph_t64_sparse       = nullptr;
    cudaGraphExec_t graph_t128_dense       = nullptr;
    cudaGraphExec_t graph_t128_sparse      = nullptr;
    cudaGraphExec_t graph_df_draft         = nullptr;
    cudaGraphExec_t graph_df_verify_dense  = nullptr;
    cudaGraphExec_t graph_df_verify_sparse = nullptr;
    cudaGraphExec_t graph_commit[8]{};
    // Wave 99/101: Per-layer CUDA Graphs for ALL hybrid decode/adaptive-verify batch sizes B in {1, 4, 6, 8}!
    // mb: 0=B1, 1=B4, 2=B6, 3=B8; gm = mb*2 + sparse (0..7); GDN layers share dense/sparse.
    cudaGraphExec_t g_l_pre[18][NUM_LAYERS]{};
    cudaGraphExec_t g_l_lamq_sh[9][NUM_LAYERS]{};
    cudaGraphExec_t g_l_moe[9][NUM_LAYERS]{};
    cudaGraphExec_t g_lamq_moe_miss[9]{};
    bool layer_graphs_captured = false;
    bool lamq_layer_graphs_captured = false;
    // Wave 114: Lazy-cached per-layer CUDA graphs for multi-slot continuous batching!
    static constexpr int MAX_MB_B = 16;
    cudaGraphExec_t g_mb_pre_cache[MAX_MB_B + 1][NUM_LAYERS]{};
    cudaGraphExec_t g_mb_moe_cache[MAX_MB_B + 1][NUM_LAYERS]{};
    bool g_mb_cached[MAX_MB_B + 1]{};
    std::vector<int> g_mb_lru;
    int  mb_graph_cache_max = 8;
    bool use_batch_graphs = true;
    bw_contract::MemoryBudgetContract budget_contract;
    bw_contract::SpeculativeStateGuard spec_guard;
    bw_contract::ColdSchedulePolicy cold_sched_policy;
    bool use_decode_ple_overlap = true;
    bool use_prefill_ple_pipe = true;
    bool graphs_captured = false;
    bool in_graph_capture = false;

    int cur_pos = 0;
    int df_ctx_len = 0;
    int vram_experts = 0;
    int total_experts = NUM_LAYERS * NUM_EXPERTS;

    // ========================================================================
    // Universal Matrix Multiply Dispatcher (Wave 4.5: s8tc_packed + BF16-TC + cuBLAS BF16-TC!)
    // ========================================================================
    void matmul_iq(
        const GMat& W,
        const __nv_bfloat16* X_bf16,
        const block_q8_1* X_q8,
        void* Y,
        int B, bool out_f32, bool allow_s8tc_drafter = false, bool exact_verify = false
    ) {
        bool use_exact = exact_verify || (B <= 64);
        if (W.gtype == GGML_TYPE_BF16 && use_exact) {
            if (W.N <= 128 && (W.K & 7) == 0) {
                // High-occupancy 1-row/block BF16 MMV for small-N (gdn.ba [64, 2048] -> 64 blocks = 78% SM!)
                if (B == 1) {
                    if (out_f32) k_bf16_mmv_1row_256<1, true> <<<dim3(W.N, 1), 256, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                    else         k_bf16_mmv_1row_256<1, false><<<dim3(W.N, 1), 256, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                } else {
                    dim3 g(W.N, (B + 7) / 8);
                    if (out_f32) k_bf16_mmv_1row_256<8, true> <<<g, 256, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                    else         k_bf16_mmv_1row_256<8, false><<<g, 256, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                }
                return;
            } else if (W.N <= 1024 && (W.K & 7) == 0) {
                // Small-N BF16 (e.g. mhc.down_inj 260x8192, attn.idx_qk 640x2048): use identical
                // 4-row uint4 MMV for both B=1 and B>1 so exact_path is 0-DIFF across B=1..128!
                if (B == 1) {
                    dim3 g((W.N + 3) / 4, 1);
                    if (out_f32) k_bf16_mmv_batched<1, true> <<<g, 128, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                    else         k_bf16_mmv_batched<1, false><<<g, 128, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                } else {
                    dim3 g((W.N + 3) / 4, (B + 7) / 8);
                    if (out_f32) k_bf16_mmv_batched<8, true> <<<g, 128, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                    else         k_bf16_mmv_batched<8, false><<<g, 128, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                }
                return;
            } else if ((W.K & 15) == 0) {
                // Native BF16 Tensor Core GEMV (100% 0-diff across B=1..128!)
                dim3 g((W.N + 15) / 16, (B + 7) / 8);
                if (out_f32) k_bf16_tc_16r_sk4<true> <<<g, 128, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                else         k_bf16_tc_16r_sk4<false><<<g, 128, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                return;
            } else if (B == 1) {
                dim3 g((W.N + 3) / 4, 1);
                if (out_f32) k_bf16_mmv_batched<1, true> <<<g, 128, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                else         k_bf16_mmv_batched<1, false><<<g, 128, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                return;
            } else {
                dim3 g((W.N + 3) / 4, (B + 7) / 8);
                if (out_f32) k_bf16_mmv_batched<8, true> <<<g, 128, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                else         k_bf16_mmv_batched<8, false><<<g, 128, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                return;
            }
        } else if (W.gtype == GGML_TYPE_F32 && use_exact) {
            if (B == 1) {
                dim3 g(W.N, 1);
                if (out_f32) k_f32_mmv_1row_256<1, true> <<<g, 256, 0, stream>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                else         k_f32_mmv_1row_256<1, false><<<g, 256, 0, stream>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                return;
            } else {
                dim3 g(W.N, (B + 7) / 8);
                if (out_f32) k_f32_mmv_1row_256<8, true> <<<g, 256, 0, stream>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, B);
                else         k_f32_mmv_1row_256<8, false><<<g, 256, 0, stream>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, B);
                return;
            }
        }

        // Wave 4.7: Coalesced 16x32 Tile-Major INT8-TC (guaranteed 0-diff across B=1, 8, 16, 32, 64, 128!)
        if (W.is_s8tc && X_q8 != nullptr && use_exact) {
            int n_tiles = (W.N + 15) >> 4;
            if (B == 1) {
                #define CALL_S8P_B1(GT) do { \
                    if (W.K == 256) { \
                        if (gpu_sm_major >= 12) { \
                            int g = (n_tiles + 1) / 2; \
                            if (out_f32) k_s8tc_packed_32r_b1<GT, true> <<<g, 64, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K); \
                            else         k_s8tc_packed_32r_b1<GT, false><<<g, 64, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K); \
                        } else { \
                            int g = (n_tiles + 3) / 4; \
                            if (out_f32) k_s8tc_packed_64r_b1<GT, true> <<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K); \
                            else         k_s8tc_packed_64r_b1<GT, false><<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K); \
                        } \
                    } else if ((W.N <= 512 && W.K >= 4096) || (W.N <= 128 && W.K >= 1024)) { \
                        if (out_f32) k_s8tc_packed_16r_sk8_b1<GT, true> <<<n_tiles, 256, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K); \
                        else         k_s8tc_packed_16r_sk8_b1<GT, false><<<n_tiles, 256, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K); \
                    } else { \
                        if (out_f32) k_s8tc_packed_16r_sk4_b1<GT, true> <<<n_tiles, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K); \
                        else         k_s8tc_packed_16r_sk4_b1<GT, false><<<n_tiles, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K); \
                    } \
                } while (0)
                DISPATCH_S8TC_TYPE(W.gtype, CALL_S8P_B1);
                #undef CALL_S8P_B1
                return;
            }
            auto launch_packed = [&](auto bt_tag) {
                constexpr int BT = decltype(bt_tag)::value;
                int gy = (B + BT * 8 - 1) / (BT * 8);
                #define CALL_S8P(GT) do { \
                    if (W.K == 256) { \
                        int g = (n_tiles + 3) / 4; \
                        if (out_f32) k_s8tc_packed_64r<GT, BT, true>     <<<dim3(g, gy), 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                        else         k_s8tc_packed_64r<GT, BT, false>    <<<dim3(g, gy), 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                    } else if ((W.N <= 512 && W.K >= 4096) || (W.N <= 128 && W.K >= 1024)) { \
                        if (out_f32) k_s8tc_packed_16r_sk8<GT, BT, true> <<<dim3(n_tiles, gy), 256, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                        else         k_s8tc_packed_16r_sk8<GT, BT, false><<<dim3(n_tiles, gy), 256, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                    } else { \
                        if (out_f32) k_s8tc_packed_16r_sk4<GT, BT, true> <<<dim3(n_tiles, gy), 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                        else         k_s8tc_packed_16r_sk4<GT, BT, false><<<dim3(n_tiles, gy), 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                    } \
                } while (0)
                DISPATCH_S8TC_TYPE(W.gtype, CALL_S8P);
                #undef CALL_S8P
            };
            if      (B <= 8)  launch_packed(std::integral_constant<int, 1>{});
            else if (B <= 16) launch_packed(std::integral_constant<int, 2>{});
            else              launch_packed(std::integral_constant<int, 4>{});
            return;
        }

        if (!W.is_s8tc && X_q8 != nullptr && B <= 8 && W.gtype != GGML_TYPE_BF16 && W.gtype != GGML_TYPE_F32) {
            if (allow_s8tc_drafter && B >= 2 && W.gtype == GGML_TYPE_Q4_0 && W.N >= 512 && W.K >= 512) {
                int g = (W.N + 15) / 16;
                if (out_f32) k_ggml_mmq_s8tc_b8_16r_sk4<GGML_TYPE_Q4_0, true> <<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B);
                else         k_ggml_mmq_s8tc_b8_16r_sk4<GGML_TYPE_Q4_0, false><<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B);
                return;
            }
            if (B >= 2 && W.K == 2048 && W.N >= 512) {
                #define CALL_MMVQ_SX(GT) do { \
                    int g = (W.N + 15) / 16; \
                    if (out_f32) k_ggml_mmvq_32_k2048_sx<GT, 8, 4, true> <<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.row_bytes, B); \
                    else         k_ggml_mmvq_32_k2048_sx<GT, 8, 4, false><<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.row_bytes, B); \
                } while (0)
                DISPATCH_GGML_TYPE(W.gtype, CALL_MMVQ_SX);
                #undef CALL_MMVQ_SX
                return;
            }
            auto launch_mmvq = [&](auto b_tag) {
                constexpr int BT = decltype(b_tag)::value;
                #define CALL_MMVQ(GT) do { \
                    if (W.K == 256) { \
                        int g = (W.N + 15) / 16; \
                        if (out_f32) k_ggml_mmvq_subwarp<GT, BT, 8, true><<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                        else         k_ggml_mmvq_subwarp<GT, BT, 8, false><<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    } else if (W.K == 512) { \
                        int g = (W.N + 7) / 8; \
                        if (out_f32) k_ggml_mmvq_subwarp<GT, BT, 16, true><<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                        else         k_ggml_mmvq_subwarp<GT, BT, 16, false><<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    } else if (W.N <= 512 && W.K >= 4096) { \
                        if (out_f32) k_ggml_mmvq_1row_256<GT, BT, true><<<W.N, 256, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                        else         k_ggml_mmvq_1row_256<GT, BT, false><<<W.N, 256, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    } else { \
                        int g = (W.N + 3) / 4; \
                        if (out_f32) k_ggml_mmvq_32<GT, BT, true><<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                        else         k_ggml_mmvq_32<GT, BT, false><<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    } \
                } while (0)
                DISPATCH_GGML_TYPE(W.gtype, CALL_MMVQ);
                #undef CALL_MMVQ
            };
            if (B == 1) launch_mmvq(std::integral_constant<int, 1>{});
            else        launch_mmvq(std::integral_constant<int, 8>{});
            return;
        }

        // Wave 4.6 Prefill (B > 64, or unpacked > 8):
        //   - out_f32==false & s8tc & K<=4096 -> 114-TFLOPS FP16-TC (CUBLAS_COMPUTE_16F, 1.8x faster on RTX 3090!)
        //   - out_f32==true (hc_down_inj, router, gdn.ba) or K>4096 -> exact FP32-accum BF16-TC (CUBLAS_COMPUTE_32F)!
        if ((gpu_sm_major < 12 || B < 512) && !out_f32 && W.is_s8tc && W.K <= 4096 && d_pf_A_f16 != nullptr) {
            size_t n_a = (size_t)B * W.K;
            k_bf16_to_half<<<(n_a + 1023) / 1024, 256, 0, stream>>>(X_bf16, d_pf_A_f16, n_a);
            int n_tiles = (W.N + 15) >> 4;
            int total_w = n_tiles * (W.K >> 5);
            half* W_h = reinterpret_cast<half*>(d_pf_W_bf16);
            #define CALL_DQ_S8H(GT) k_dequant_s8tc_to_half<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(W.ptr, W_h, W.N, W.K)
            DISPATCH_S8TC_TYPE(W.gtype, CALL_DQ_S8H);
            #undef CALL_DQ_S8H
            half al16 = __float2half(1.0f), be16 = __float2half(0.0f);
            CUBLAS_CHECK(cublasGemmEx(
                cublas_h,
                CUBLAS_OP_T, CUBLAS_OP_N,
                W.N, B, W.K,
                &al16,
                W_h,        CUDA_R_16F, W.K,
                d_pf_A_f16, CUDA_R_16F, W.K,
                &be16,
                Y,          CUDA_R_16F, W.N,
                CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            ));
            size_t n_y = (size_t)B * W.N;
            k_half_to_bf16_inplace<<<(n_y + 1023) / 1024, 256, 0, stream>>>(Y, n_y);
            return;
        }

        const __nv_bfloat16* W_bf = nullptr;
        int N_eff = W.N;
        if (W.gtype == GGML_TYPE_BF16) {
            W_bf = reinterpret_cast<const __nv_bfloat16*>(W.ptr);
        } else if (W.gtype == GGML_TYPE_F32) {
            size_t nw = (size_t)W.N * W.K;
            k_f32_to_bf16<<<(nw + 1023) / 1024, 256, 0, stream>>>(reinterpret_cast<const float*>(W.ptr), d_pf_W_bf16, nw);
            W_bf = d_pf_W_bf16;
        } else if (W.is_s8tc) {
            // Pad hc_down_inj N=260 -> 264 (multiple of 8) so cuBLAS hits BF16 Tensor Cores (3x faster!)
            if (W.N == 260 && out_f32) N_eff = 264;
            int n_tiles = (W.N + 15) >> 4;
            int total_w = n_tiles * (W.K >> 5);
            #define CALL_DQ_S8BF(GT) k_dequant_s8tc_to_bf16<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(W.ptr, d_pf_W_bf16, W.N, W.K, N_eff)
            DISPATCH_S8TC_TYPE(W.gtype, CALL_DQ_S8BF);
            #undef CALL_DQ_S8BF
            W_bf = d_pf_W_bf16;
        } else {
            int total_sb = W.N * (W.K >> 8);
            int dq_g = (total_sb + 3) / 4;
            half* W_h = reinterpret_cast<half*>(d_pf_W_bf16);
            #define CALL_DQ(GT) k_dequant_mat_to_half<GT><<<dq_g, 128, 0, stream>>>(W.ptr, W_h, W.N, W.K, W.row_bytes)
            DISPATCH_GGML_TYPE(W.gtype, CALL_DQ);
            #undef CALL_DQ
            size_t nw = (size_t)W.N * W.K;
            k_half_to_bf16_inplace<<<(nw + 1023) / 1024, 256, 0, stream>>>(d_pf_W_bf16, nw);
            W_bf = d_pf_W_bf16;
        }

        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(
            cublas_h,
            CUBLAS_OP_T, CUBLAS_OP_N,
            N_eff, B, W.K,
            &alpha,
            W_bf,   CUDA_R_16BF, W.K,
            X_bf16, CUDA_R_16BF, W.K,
            &beta,
            Y, out_f32 ? CUDA_R_32F : CUDA_R_16BF, N_eff,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ));
    }

    // ========================================================================
    // Init: Load Dense + Auto-Budget KV + Hot/Cold Expert Placement!
    // ========================================================================
    void init(
        const std::string& model_path,
        const std::string& ple_gguf_path,
        const std::string& dflash_path,
        const std::string& cvec_path,
        const std::string& exp_prof_path,
        int req_max_seq,
        int req_kv_mode,   // -1=auto, 0=bf16, 1=int8, 2=int4
        int vram_reserve_mb,
        int force_vram_mb, // >0 to simulate smaller VRAM card (e.g., 12288 for 4070!)
        float cvec_scale
    ) {
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaStreamCreateWithFlags(&exp_copy_stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_stage_done, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_moe_done, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_sh_done, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_pf_h2d_done[0], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_pf_h2d_done[1], cudaEventDisableTiming));
        // Wave 117: keep use_async_pf_stage enabled for max_slots > 1 (+2.19x multi-slot prefill + idle-slab decode cache!)
        if (const char* e = std::getenv("BW_ASYNC_PF_STAGE")) use_async_pf_stage = (atoi(e) != 0);
        if (const char* e = std::getenv("BW_DYNAMIC_RESIDENCY")) use_dynamic_residency = (atoi(e) != 0);
        if (const char* e = std::getenv("BW_VERIFY_T")) { int v = atoi(e); if (v >= 2 && v <= 8) df_verify_T = v; }
        if (const char* e = std::getenv("BW_CPU_COLD_MOE")) use_cpu_cold_moe = (atoi(e) != 0);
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
            char _hw_err[256] = {};
            const char* _zprof = std::getenv("ZAKO_PROFILE");
            if (!bw_contract::HardwareProfile::validate_hardware(
                    _prop.major, _prop.minor, _tb >> 20, _zprof, _hw_err, sizeof(_hw_err),
                    _is_integrated, _host_ram_mb)) {
                fprintf(stderr, "ERROR: %s\n", _hw_err);
                std::exit(2);
            }
            hw_profile = bw_contract::HardwareProfile::detect(
                _tb >> 20, _zprof, _prop.major, _prop.minor, _is_integrated);
            cpu_cold_threads = hw_profile.max_cpu_threads;
            alloc_ledger.configure_caps(hw_profile.max_vram_cap_mb, hw_profile.max_ram_cap_mb, hw_profile.unified_memory);
            ram_cap_mb = hw_profile.max_ram_cap_mb;
            if (hw_profile.unified_memory) {
                use_async_pf_stage = false;
                kv_in_uva = false;
            }
            printf("[zako] HardwareProfile=%s (sm_%d%d, integrated=%d, VRAM=%zu MiB, unified=%d, caps: <=%d threads, <=%d MiB RAM, <=%d MiB VRAM)\n",
                   hw_profile.name, _prop.major, _prop.minor, _is_integrated ? 1 : 0, _tb >> 20,
                   hw_profile.unified_memory ? 1 : 0, hw_profile.max_cpu_threads,
                   hw_profile.max_ram_cap_mb, hw_profile.max_vram_cap_mb);
        }
        if (const char* e = std::getenv("BW_RAM_CAP_MB")) {
            int req_ram = atoi(e);
            if (req_ram >= 2048) ram_cap_mb = std::min(req_ram, hw_profile.max_ram_cap_mb);
        }
        ple_on_demand = (ram_cap_mb <= 22000) || hw_profile.unified_memory;
        embed_on_demand = (ram_cap_mb <= 22000) && !hw_profile.unified_memory;
        if (const char* e = std::getenv("BW_EMBED_ON_DEMAND")) embed_on_demand = (atoi(e) != 0);
        if (const char* e = std::getenv("BW_PLE_ON_DEMAND")) {
            if (ram_cap_mb > 22000 && !hw_profile.unified_memory) ple_on_demand = (atoi(e) != 0);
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
        cpu_cold_threads = std::min(cpu_cold_threads, hw_profile.max_cpu_threads);
        if (const char* e = std::getenv("BW_CPU_THREADS")) { int v = atoi(e); if (v >= 1 && v <= hw_profile.max_cpu_threads) cpu_cold_threads = v; else if (v > hw_profile.max_cpu_threads) cpu_cold_threads = hw_profile.max_cpu_threads; }
        if (const char* e = std::getenv("BW_ADAPTIVE_SPEC")) use_adaptive_spec = (atoi(e) != 0);
        if (const char* e = std::getenv("BW_CONF_SPEC")) use_conf_spec = (atoi(e) != 0);
        if (const char* e = std::getenv("BW_COLD_SCHED_LPT")) cold_sched_policy.enabled = (atoi(e) != 0);
        if (const char* e = std::getenv("BW_DECODE_PLE_OVERLAP")) use_decode_ple_overlap = (atoi(e) != 0);
        if (const char* e = std::getenv("BW_PREFILL_PLE_PIPE"))   use_prefill_ple_pipe   = (atoi(e) != 0);
        if (const char* e = std::getenv("BW_BATCH_GRAPHS"))       use_batch_graphs       = (atoi(e) != 0);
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
        pinned_alloc(&h_cold_topk_w, 16 * 8 * sizeof(float), cudaHostAllocMapped, "h_cold_topk_w");
        CUDA_CHECK(cudaHostGetDevicePointer(&d_cold_topk_w, h_cold_topk_w, 0));
        pinned_alloc(&h_cold_x_q8, 16 * 64 * sizeof(block_q8_1), cudaHostAllocMapped, "h_cold_x_q8");
        CUDA_CHECK(cudaHostGetDevicePointer(&d_cold_x_q8, h_cold_x_q8, 0));
        pinned_alloc(&h_cold_x_f32, 16 * HIDDEN_SIZE * sizeof(float), cudaHostAllocMapped, "h_cold_x_f32");
        CUDA_CHECK(cudaHostGetDevicePointer(&d_cold_x_f32, h_cold_x_f32, 0));
        pinned_alloc(&h_cold_part8, 16 * 8 * 2048 * sizeof(float), cudaHostAllocDefault, "h_cold_part8");
        pinned_alloc(&h_cold_packed, 16 * 2048 * sizeof(float), cudaHostAllocMapped, "h_cold_packed");
        CUDA_CHECK(cudaHostGetDevicePointer(&d_cold_packed, h_cold_packed, 0));
        pinned_alloc(&h_cold_dst_idx, NUM_LAYERS * 16 * 8 * sizeof(int), cudaHostAllocMapped, "h_cold_dst_idx");
        CUDA_CHECK(cudaHostGetDevicePointer(&d_cold_dst_idx, h_cold_dst_idx, 0));
        vram_alloc(&d_batch_slots, 16 * sizeof(int), "d_batch_slots");
        vram_alloc(&d_batch_pos, 16 * sizeof(int), "d_batch_pos");
        vram_alloc(&d_batch_kv_base, 16 * sizeof(int), "d_batch_kv_base");
        CUBLAS_CHECK(cublasCreate(&cublas_h));
        CUBLAS_CHECK(cublasSetStream(cublas_h, stream));
        vram_alloc(&d_cublas_ws, 4ULL << 20, "d_cublas_ws");
        CUBLAS_CHECK(cublasSetWorkspace(cublas_h, d_cublas_ws, 4ULL << 20));
        cvec_scale_mult = cvec_scale;

        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        gpu_sm_count = prop.multiProcessorCount;
        gpu_sm_major = prop.major;
        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        double total_gib = (double)total_b / (1024.0 * 1024.0 * 1024.0);
        printf("GPU: %s (sm_%d%d, %d SMs, %.2f GiB VRAM)\n",
               prop.name, prop.major, prop.minor, prop.multiProcessorCount, total_gib);

        Q4IQFile mf;
        mf.open(model_path);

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
        if (eff_total_b >= (20ULL << 30))      pf_chunk = (req_max_seq <= 262144) ? 2048 : ((req_max_seq <= 524544) ? 1024 : 512);
        else if (eff_total_b >= (14ULL << 30)) pf_chunk = 512;
        else if (eff_total_b >= (10ULL << 30)) pf_chunk = 256;
        else                                   pf_chunk = (!lamq_meta_path.empty() ? 256 : 128);
        if (const char* e = std::getenv("QWEN4_PF_CHUNK")) { int v = atoi(e); if (v >= 64 && v <= 2048) pf_chunk = v; }
        if (const char* e = std::getenv("QWEN4_MAX_VERIFY_T")) { int v = atoi(e); if (v >= 8 && v <= 256) max_verify_T = v; }
        if (max_slots > max_verify_T) max_verify_T = max_slots;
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

            int64_t meta[7];
            mf.read_tensor_host(lp + "moe.meta", meta);
            lw.gu_type      = (uint32_t)meta[0];
            lw.dn_type      = (uint32_t)meta[1];
            lw.gu_row_bytes = (size_t)meta[2];
            lw.dn_row_bytes = (size_t)meta[3];
            lw.up_off       = (size_t)meta[4];
            lw.dn_off       = (size_t)meta[5];
            lw.blob_bytes   = (size_t)meta[6];
            total_exp_bytes += lw.blob_bytes * NUM_EXPERTS;
        }
        printf("Loaded dense weights (%.2f GiB raw + %.2f GiB s8tc_packed%s) in %.2fs\n",
               dense_slab_bytes / 1073741824.0, s8tc_slab_bytes / 1073741824.0,
               d_df_lm_q4 ? " + 0.27 GiB DF2-Q4 LM" : "", now_sec() - t0);

        // 2. Load DFlash2 (compact Q4_0/Q8_0 ~165 MiB VRAM, repacked IN-PLACE to s8tc_packed + 0-VRAM UVA codebooks!)
        if (!dflash_path.empty()) {
            Q4IQFile df;
            df.open(dflash_path);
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
                FILE* pf = fopen(ple_gguf_path.c_str(), "rb");
                fseeko(pf, (int64_t)ple_off, SEEK_SET);
                size_t done = 0;
                while (done < ple_bytes) {
                    size_t chunk = std::min<size_t>(ple_bytes - done, 256ULL << 20);
                    size_t got = fread(h_ple_uva + done, 1, chunk, pf);
                    if (got == 0) { fprintf(stderr, "Short PLE read\n"); std::exit(1); }
                    done += got;
                }
                posix_fadvise(fileno(pf), (off_t)ple_off, (off_t)ple_bytes, POSIX_FADV_DONTNEED);
                fclose(pf);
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
                                             : (2ULL * 128ULL * sizeof(uint8_t));
            size_t sc_row_b = (kv_mode == 0) ? 0ULL : (2ULL * 8ULL * sizeof(half));
            size_t total_kv_b = (size_t)NUM_QSA_LAYERS * 2ULL * (size_t)max_seq * (kv_row_b + sc_row_b);
            kv_in_uva = (!hw_profile.unified_memory) && (eff_total_b < (10ULL << 30)) && (total_kv_b >= (512ULL << 20));
            if (!hw_profile.unified_memory) {
                if (const char* e = std::getenv("ZAKO_KV_UVA")) kv_in_uva = (atoi(e) != 0);
            }
            if (kv_in_uva) {
                const char* km = (kv_mode == 0) ? "BF16" : (kv_mode == 1 ? "INT8" : "INT4");
                printf("  KV cache (%s, max_seq=%d, %.1f MiB) -> zero-copy pinned UVA RAM (frees %.1f MiB VRAM for hot experts!)\n",
                       km, max_seq, total_kv_b / 1048576.0, total_kv_b / 1048576.0);
            }
        }
        allocate_states_and_scratch(!disable_wy && (eff_total_b >= (14ULL << 30) || !lamq_meta_path.empty()));

        // 6. Auto-Resident Expert Placement (100% VRAM on 3090/4090/16GB/5090; Hot-VRAM + UVA RAM on 12GB 4070!)
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        size_t avail_for_exp = 0;
        size_t res_b = (size_t)vram_reserve_mb << 20;
        if (force_vram_mb > 0) {
            size_t used_now = total_b - free_b;
            size_t cap_b = (size_t)force_vram_mb << 20;
            avail_for_exp = (cap_b > used_now + res_b) ? (cap_b - used_now - res_b) : 0;
        } else {
            avail_for_exp = (free_b > res_b) ? (free_b - res_b) : 0;
        }
        {
            int hard_vcap_mb = hw_profile.unified_memory
                ? std::max(hw_profile.default_vram_mb, hw_profile.max_vram_cap_mb - 1024)
                : hw_profile.default_vram_mb;
            if (const char* e = std::getenv("BW_VRAM_CAP_MB")) {
                int req_v = atoi(e);
                if (req_v >= 1024) hard_vcap_mb = std::min(req_v, hw_profile.max_vram_cap_mb);
            }
            size_t cap_b = (size_t)hard_vcap_mb << 20;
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
            fread(h_lamq_lut3.data(), sizeof(float), lamq::LUT_SIZE, fm);
            fread(h_lamq_lut4.data(), sizeof(float), lamq::LUT_SIZE, fm);
            fread(h_lamq_gu_s_in.data(), sizeof(float), h_lamq_gu_s_in.size(), fm);
            fread(h_lamq_ram_mask.data(), 1, h_lamq_ram_mask.size(), fm);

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
                fread(sel_router.data(), sizeof(float), sel_router.size(), fm);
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
            fread(h_lamq_entries.data(), sizeof(lamq::LamqExpEntry), h_lamq_entries.size(), fm);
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
        int nvme_quota = 0;
        int forced_nvme_start = (nvme_cold_pct >= 0) ? (total_exp_all - (total_exp_all * nvme_cold_pct) / 100) : total_exp_all;
        int ord_idx = 0;
        for (const auto& le : order) {
            size_t bsz = align256(exp_blob_bytes(le.first, le.second));
            if (vram_exp_bytes + bsz <= eff_avail_exp) {
                in_vram[le.first * 256 + le.second] = true;
                vram_exp_bytes += bsz;
                vram_experts++;
            } else if ((nvme_cold_pct >= 0 && ord_idx >= forced_nvme_start) ||
                       (hw_profile.unified_memory
                            ? (vram_exp_bytes + uva_exp_bytes + bsz > uva_budget_bytes)
                            : (uva_exp_bytes + bsz > uva_budget_bytes))) {
                is_nvme_all[le.first * 256 + le.second] = true;
                nvme_quota++;
            } else {
                uva_exp_bytes += bsz;
            }
            ord_idx++;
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
                    CUDA_CHECK(cudaMemcpy(d_exp_vram + v_cur, src, bsz, cudaMemcpyHostToDevice));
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
        }
        expert_init_order = order;
        layer_buf.clear();
        layer_buf.shrink_to_fit();
        if (f_lamq_exp) fclose(f_lamq_exp);
        mf.close();
        malloc_trim(0);

        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        const char* kv_str = (kv_mode == 0) ? "BF16" : (kv_mode == 1 ? "INT8" : "INT4");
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

        // Warm up cuBLAS BF16-TC + FP16-TC kernels during init() so the very first cold prefill pays ZERO JIT overhead!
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
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        reset_state();
        capture_graphs();
    }

    void allocate_states_and_scratch(bool enable_wy) {
        max_slots = std::max(1, std::min(16, max_slots));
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
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            if (kv_mode == 0) {
                size_t kb = (size_t)max_seq * 2 * 256 * sizeof(__nv_bfloat16);
                alloc_kv_buf(&d_k_cache[q], kb);
                alloc_kv_buf(&d_v_cache[q], kb);
            } else if (kv_mode == 1) {
                size_t kb = (size_t)max_seq * 2 * 256 * sizeof(int8_t);
                size_t sb = (size_t)max_seq * 2 * 8 * sizeof(half);
                alloc_kv_buf(&d_k_cache[q], kb);
                alloc_kv_buf(&d_v_cache[q], kb);
                void *ks = nullptr, *vs = nullptr;
                alloc_kv_buf(&ks, sb); alloc_kv_buf(&vs, sb);
                d_k_scales[q] = reinterpret_cast<half*>(ks);
                d_v_scales[q] = reinterpret_cast<half*>(vs);
            } else {
                size_t kb = (size_t)max_seq * 2 * 128 * sizeof(uint8_t);
                size_t sb = (size_t)max_seq * 2 * 8 * sizeof(half);
                alloc_kv_buf(&d_k_cache[q], kb);
                alloc_kv_buf(&d_v_cache[q], kb);
                void *ks = nullptr, *vs = nullptr;
                alloc_kv_buf(&ks, sb); alloc_kv_buf(&vs, sb);
                d_k_scales[q] = reinterpret_cast<half*>(ks);
                d_v_scales[q] = reinterpret_cast<half*>(vs);
            }
            vram_alloc(&d_idx_k_grp[q], (size_t)max_groups * 128 * sizeof(int8_t), "d_idx_k_grp[q]");
            vram_alloc(&d_idx_k_sc[q], (size_t)max_groups * sizeof(float), "d_idx_k_sc[q]");
            vram_alloc(&d_idx_tail[q], 3 * 128 * sizeof(__nv_bfloat16), "d_idx_tail[q]");
            vram_alloc(&d_idx_raw_save[q], (size_t)max_verify_T * 128 * sizeof(__nv_bfloat16), "d_idx_raw_save[q]");
        }

        if (total_slots > 1 && use_paged_kv && kv_num_pages > 0) {
            init_kv_page_pool();
        }

        if (has_dflash) {
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                vram_alloc(&d_df_k_cache[l], (size_t)DF_SLIDING_WIN * 2 * 128 * sizeof(__nv_bfloat16), "d_df_k_cache[l]");
                vram_alloc(&d_df_v_cache[l], (size_t)DF_SLIDING_WIN * 2 * 128 * sizeof(__nv_bfloat16), "d_df_v_cache[l]");
            }
        }

        int C = pf_chunk;
        vram_alloc(&d_tok_ids, C * sizeof(int64_t), "d_tok_ids");
        vram_alloc(&d_out_ids, (size_t)max_verify_T * sizeof(int64_t), "d_out_ids");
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
        vram_alloc(&d_tile_exp, 1024 * sizeof(int), "d_tile_exp");
        vram_alloc(&d_tile_start, 1024 * sizeof(int), "d_tile_start");
        vram_alloc(&d_tile_cnt, 1024 * sizeof(int), "d_tile_cnt");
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
            size_t qsa_tail = (arena_bytes > off) ? (arena_bytes - off) : 0;
            if (use_kv_stage && kv_in_uva && kv_mode == 2 && qsa_tail >= (10ULL << 20)) {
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

        vram_alloc(&d_lm_part_v, (size_t)max_verify_T * 512 * sizeof(float), "d_lm_part_v");
        vram_alloc(&d_lm_part_i, (size_t)max_verify_T * 512 * sizeof(int), "d_lm_part_i");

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

    void reset_state() {
        cur_pos = 0;
        df_ctx_len = 0;
        spec_guard.reset(0);
        int64_t eos2[2] = {PLE_EOS_ID, PLE_EOS_ID};
        CUDA_CHECK(cudaMemcpyAsync(d_ple_prev, eos2, sizeof(eos2), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(d_ple_conv_state, 0, 9 * HC_DIM * sizeof(__nv_bfloat16), stream));
        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMemsetAsync(d_gdn_state[i], 0, 32 * 128 * 128 * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(d_gdn_conv_state[i], 0, 3 * GDN_QKV_DIM * sizeof(float), stream));
        }
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            CUDA_CHECK(cudaMemsetAsync(d_idx_tail[q], 0, 3 * 128 * sizeof(__nv_bfloat16), stream));
        }
        int z = 0;
        int64_t one = 1;
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &z, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &z, sizeof(int), cudaMemcpyHostToDevice, stream));
        if (has_dflash) {
            CUDA_CHECK(cudaMemcpyAsync(d_df_anchor, &one, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void bind_slot(int slot) {
        int lane = (slot >= 0 && slot < max_slots) ? slot : slot_scheduler.compute_lane(slot);
        if (lane < 0 || lane >= max_slots) lane = (slot >= 0) ? (slot % max_slots) : 0;
        d_ple_prev       = d_ple_prev_all + (size_t)lane * 2;
        d_ple_conv_state = d_ple_conv_state_all + (size_t)lane * 9 * HC_DIM;
        for (int i = 0; i < 30; ++i) {
            d_gdn_state[i]      = d_gdn_state_all[i] + (size_t)lane * (32ULL * 128ULL * 128ULL);
            d_gdn_conv_state[i] = d_gdn_conv_state_all[i] + (size_t)lane * (3ULL * GDN_QKV_DIM);
        }
        cur_kv_base = lane * slot_max_seq;
    }

    size_t kv_data_bytes_per_page() const {
        if (kv_mode == 0) return (size_t)KV_PAGE_TOKENS * 2 * 256 * sizeof(__nv_bfloat16);
        if (kv_mode == 1) return (size_t)KV_PAGE_TOKENS * 2 * 256 * sizeof(int8_t);
        return (size_t)KV_PAGE_TOKENS * 2 * 128 * sizeof(uint8_t);
    }

    size_t kv_scale_bytes_per_page() const {
        return (kv_mode == 0) ? 0ULL : ((size_t)KV_PAGE_TOKENS * 2 * 8 * sizeof(half));
    }

    size_t kv_bytes_per_page_all_layers() const {
        return (size_t)NUM_QSA_LAYERS * 2ULL * (kv_data_bytes_per_page() + kv_scale_bytes_per_page());
    }

    void sync_slot_kv_page_table(int slot) {
        if (!h_kv_page_table_mapped || slot < 0 || slot >= total_slots) return;
        const int32_t* row = kv_pool.slot_page_table_row(slot);
        if (!row) return;
        std::memcpy(h_kv_page_table_mapped + (size_t)slot * kv_num_pages,
                    row, (size_t)kv_num_pages * sizeof(int32_t));
    }

    void copy_kv_phys_page(int32_t dst_phys, int32_t src_phys) {
        if (dst_phys < 0 || src_phys < 0 || dst_phys >= kMaxPhysPages || src_phys >= kMaxPhysPages) return;
        const size_t data_b = kv_data_bytes_per_page();
        const size_t scale_b = kv_scale_bytes_per_page();
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            CUDA_CHECK(cudaMemcpyAsync(h_k_page_ptrs[q][dst_phys], h_k_page_ptrs[q][src_phys], data_b, cudaMemcpyDefault, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_v_page_ptrs[q][dst_phys], h_v_page_ptrs[q][src_phys], data_b, cudaMemcpyDefault, stream));
            if (scale_b > 0) {
                CUDA_CHECK(cudaMemcpyAsync(h_ks_page_ptrs[q][dst_phys], h_ks_page_ptrs[q][src_phys], scale_b, cudaMemcpyDefault, stream));
                CUDA_CHECK(cudaMemcpyAsync(h_vs_page_ptrs[q][dst_phys], h_vs_page_ptrs[q][src_phys], scale_b, cudaMemcpyDefault, stream));
            }
        }
    }

    bool prepare_slot_kv_write_page(int slot, int logical_pg) {
        if (!d_kv_page_table || slot < 0 || slot >= total_slots || logical_pg < 0 || logical_pg >= kv_num_pages) return true;
        const int32_t* row = kv_pool.slot_page_table_row(slot);
        if (!row) return false;
        const int32_t phys = row[logical_pg];
        if (phys < 0) return false;
        if (kv_pool.page_refcount(phys) <= 1U) return true;
        const int32_t writable = kv_pool.prepare_write_page(
            slot, logical_pg,
            [this](int32_t dst_phys, int32_t src_phys) { copy_kv_phys_page(dst_phys, src_phys); });
        if (writable < 0) return false;
        sync_slot_kv_page_table(slot);
        return true;
    }

    void init_kv_page_pool() {
        const size_t pt_bytes = (size_t)total_slots * kv_num_pages * sizeof(int);
        if (!h_kv_page_table_mapped) {
            CUDA_CHECK(cudaHostAlloc(&h_kv_page_table_mapped, pt_bytes, cudaHostAllocMapped));
            CUDA_CHECK(cudaHostGetDevicePointer(&d_kv_page_table, h_kv_page_table_mapped, 0));
        }
        const size_t data_b = kv_data_bytes_per_page();
        const size_t scale_b = kv_scale_bytes_per_page();
        const int vram_pages = std::min(kv_num_pages, kMaxPhysPages);
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            if (!h_k_page_ptrs[q]) {
                CUDA_CHECK(cudaHostAlloc(&h_k_page_ptrs[q], (size_t)kMaxPhysPages * sizeof(void*), cudaHostAllocMapped));
                CUDA_CHECK(cudaHostGetDevicePointer(&d_k_page_ptrs[q], h_k_page_ptrs[q], 0));
                std::memset(h_k_page_ptrs[q], 0, (size_t)kMaxPhysPages * sizeof(void*));
            }
            if (!h_v_page_ptrs[q]) {
                CUDA_CHECK(cudaHostAlloc(&h_v_page_ptrs[q], (size_t)kMaxPhysPages * sizeof(void*), cudaHostAllocMapped));
                CUDA_CHECK(cudaHostGetDevicePointer(&d_v_page_ptrs[q], h_v_page_ptrs[q], 0));
                std::memset(h_v_page_ptrs[q], 0, (size_t)kMaxPhysPages * sizeof(void*));
            }
            if (scale_b > 0) {
                if (!h_ks_page_ptrs[q]) {
                    CUDA_CHECK(cudaHostAlloc(&h_ks_page_ptrs[q], (size_t)kMaxPhysPages * sizeof(half*), cudaHostAllocMapped));
                    CUDA_CHECK(cudaHostGetDevicePointer(&d_ks_page_ptrs[q], h_ks_page_ptrs[q], 0));
                    std::memset(h_ks_page_ptrs[q], 0, (size_t)kMaxPhysPages * sizeof(half*));
                }
                if (!h_vs_page_ptrs[q]) {
                    CUDA_CHECK(cudaHostAlloc(&h_vs_page_ptrs[q], (size_t)kMaxPhysPages * sizeof(half*), cudaHostAllocMapped));
                    CUDA_CHECK(cudaHostGetDevicePointer(&d_vs_page_ptrs[q], h_vs_page_ptrs[q], 0));
                    std::memset(h_vs_page_ptrs[q], 0, (size_t)kMaxPhysPages * sizeof(half*));
                }
            }
            uint8_t* k_base = static_cast<uint8_t*>(d_k_cache[q]);
            uint8_t* v_base = static_cast<uint8_t*>(d_v_cache[q]);
            uint8_t* ks_base = (scale_b > 0) ? reinterpret_cast<uint8_t*>(d_k_scales[q]) : nullptr;
            uint8_t* vs_base = (scale_b > 0) ? reinterpret_cast<uint8_t*>(d_v_scales[q]) : nullptr;
            for (int p = 0; p < vram_pages; ++p) {
                h_k_page_ptrs[q][p] = k_base + (size_t)p * data_b;
                h_v_page_ptrs[q][p] = v_base + (size_t)p * data_b;
                if (scale_b > 0) {
                    h_ks_page_ptrs[q][p] = reinterpret_cast<half*>(ks_base + (size_t)p * scale_b);
                    h_vs_page_ptrs[q][p] = reinterpret_cast<half*>(vs_base + (size_t)p * scale_b);
                }
            }
        }

        auto on_alloc_host_slab = [this](int32_t first_phys, int32_t num_pages) -> bool {
            if (first_phys < 0 || num_pages <= 0 || first_phys + num_pages > kMaxPhysPages) {
                return false;
            }
            const size_t db = kv_data_bytes_per_page();
            const size_t sb = kv_scale_bytes_per_page();
            const size_t slab_data_bytes = (size_t)NUM_QSA_LAYERS * 2ULL * (size_t)num_pages * db;
            const size_t slab_scale_bytes = (size_t)NUM_QSA_LAYERS * 2ULL * (size_t)num_pages * sb;

            void* h_data = nullptr;
            void* d_data = nullptr;
            if (cudaHostAlloc(&h_data, slab_data_bytes, cudaHostAllocMapped) != cudaSuccess) {
                return false;
            }
            if (cudaHostGetDevicePointer(&d_data, h_data, 0) != cudaSuccess) {
                cudaFreeHost(h_data);
                return false;
            }

            void* h_scales = nullptr;
            void* d_scales = nullptr;
            if (slab_scale_bytes > 0) {
                if (cudaHostAlloc(&h_scales, slab_scale_bytes, cudaHostAllocMapped) != cudaSuccess) {
                    cudaFreeHost(h_data);
                    return false;
                }
                if (cudaHostGetDevicePointer(&d_scales, h_scales, 0) != cudaSuccess) {
                    cudaFreeHost(h_scales);
                    cudaFreeHost(h_data);
                    return false;
                }
            }

            kv_host_slabs_owned.push_back(h_data);
            if (h_scales) kv_host_slabs_owned.push_back(h_scales);

            uint8_t* d_data_u8 = static_cast<uint8_t*>(d_data);
            uint8_t* d_scales_u8 = static_cast<uint8_t*>(d_scales);
            const size_t layer_data_stride = (size_t)num_pages * db;
            const size_t layer_scale_stride = (size_t)num_pages * sb;

            for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
                uint8_t* dk_base = d_data_u8 + (size_t)(2 * q) * layer_data_stride;
                uint8_t* dv_base = d_data_u8 + (size_t)(2 * q + 1) * layer_data_stride;
                uint8_t* dks_base = d_scales_u8 ? (d_scales_u8 + (size_t)(2 * q) * layer_scale_stride) : nullptr;
                uint8_t* dvs_base = d_scales_u8 ? (d_scales_u8 + (size_t)(2 * q + 1) * layer_scale_stride) : nullptr;
                for (int32_t i = 0; i < num_pages; ++i) {
                    const int32_t p = first_phys + i;
                    h_k_page_ptrs[q][p] = dk_base + (size_t)i * db;
                    h_v_page_ptrs[q][p] = dv_base + (size_t)i * db;
                    if (sb > 0) {
                        h_ks_page_ptrs[q][p] = reinterpret_cast<half*>(dks_base + (size_t)i * sb);
                        h_vs_page_ptrs[q][p] = reinterpret_cast<half*>(dvs_base + (size_t)i * sb);
                    }
                }
            }
            return true;
        };

        kv_pool.mem_guard().refresh_from_env();
        kv_pool.init(
            KV_PAGE_TOKENS,
            total_slots,
            kv_num_pages,
            vram_pages,
            16,
            kv_bytes_per_page_all_layers(),
            std::move(on_alloc_host_slab));
        slot_kv_reserved_pages.assign((size_t)total_slots, 0);
        std::memcpy(h_kv_page_table_mapped, kv_pool.page_table_data(), pt_bytes);

        const size_t host_cap_mib = kv_pool.mem_guard().cap_bytes() / zako_kv::MemAvailableGuard::kMiB;
        printf("[zako-kv] paged_kv=1 slot_max_seq=%d vram_pages=%d host_kv_cap_mib=%zu parked_slots=%d\n",
               slot_max_seq, kv_pool.vram_pages(), host_cap_mib, max_parked_slots);
    }

    int kv_expandable_pages() const {
        if (!d_kv_page_table) return 0;
        const int avail_cap = std::max(0, kMaxPhysPages - (int)kv_pool.total_pages());
        return std::min(avail_cap, (int)kv_pool.max_expandable_pages());
    }

    int kv_total_capacity_pages() const {
        if (!d_kv_page_table) return kv_num_pages;
        return (int)kv_pool.total_pages() + kv_expandable_pages();
    }

    int kv_total_free_and_expandable_pages() const {
        if (!d_kv_page_table) return 0;
        return (int)kv_pool.total_free_count() + kv_expandable_pages();
    }

    int kv_free_tokens() const {
        return kv_total_free_and_expandable_pages() * KV_PAGE_TOKENS;
    }

    int kv_pages_needed_for(int tokens) const {
        return (tokens <= 0) ? 0 : ((tokens + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS);
    }

    int kv_total_reserved_pages() const {
        int tot = 0;
        for (int s = 0; s < (int)slot_kv_reserved_pages.size(); ++s) tot += slot_kv_reserved_pages[s];
        return tot;
    }

    int kv_unreserved_pages() const {
        return std::max(0, kv_total_capacity_pages() - kv_total_reserved_pages());
    }

    bool ensure_slot_kv_pages(int slot, int needed_tokens) {
        if (!d_kv_page_table || slot < 0 || slot >= total_slots) return true;
        if (!kv_pool.ensure_slot_pages(slot, needed_tokens)) return false;
        sync_slot_kv_page_table(slot);
        return true;
    }

    void release_slot_kv_pages(int slot) {
        if (!d_kv_page_table || slot < 0 || slot >= total_slots) return;
        if (slot < (int)slot_kv_reserved_pages.size()) slot_kv_reserved_pages[slot] = 0;
        kv_pool.release_slot(slot);
        sync_slot_kv_page_table(slot);
    }

    void reset_slot(int slot) {
        release_slot_kv_pages(slot);
        bind_slot(slot);
        int64_t eos2[2] = {PLE_EOS_ID, PLE_EOS_ID};
        CUDA_CHECK(cudaMemcpyAsync(d_ple_prev, eos2, sizeof(eos2), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(d_ple_conv_state, 0, 9 * HC_DIM * sizeof(__nv_bfloat16), stream));
        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMemsetAsync(d_gdn_state[i], 0, 32ULL * 128ULL * 128ULL * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(d_gdn_conv_state[i], 0, 3ULL * GDN_QKV_DIM * sizeof(float), stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Prefill a prompt into a specific slot (0..max_slots-1) and return its first generated token!
    int64_t prefill_slot(int slot, const std::vector<int64_t>& prompt_ids, int& out_pos, double& pf_sec) {
        reset_slot(slot);
        auto t0 = std::chrono::high_resolution_clock::now();
        int n = (int)prompt_ids.size();
        if (d_kv_page_table != nullptr) {
            if (!ensure_slot_kv_pages(slot, n + 1)) {
                fprintf(stderr, "[FATAL] Paged KV pool exhausted during prefill_slot(slot=%d, n=%d, free=%d)\n",
                        slot, n, kv_free_tokens());
                exit(1);
            }
            cur_paged_slot = slot;
        }
        int pos = 0;
        bool do_pf_pipe = (use_prefill_ple_pipe && (embed_on_demand || ple_on_demand) && pf_chunk <= 2048 && n > 0);
        __nv_bfloat16* emb_bufs[2] = {h_embed_hyper_tmp, h_embed_hyper_pf_alt};
        __nv_bfloat16* ple_bufs[2] = {h_ple_emb_tmp, h_ple_emb_pf_alt};
        bool ev_recorded[2] = {false, false};
        std::future<void> next_pf_fut;
        auto compute_chunk_host = [&](int p_off, int B_len, int buf_slot) {
            if (ev_recorded[buf_slot]) {
                CUDA_CHECK(cudaEventSynchronize(ev_pf_h2d_done[buf_slot]));
            }
            if (embed_on_demand) {
                cpu_embed_prefetch_range(prompt_ids.data() + p_off, B_len, emb_bufs[buf_slot]);
            }
            if (ple_on_demand) {
                int64_t prev0 = (p_off >= 2) ? prompt_ids[p_off - 2] : PLE_EOS_ID;
                int64_t prev1 = (p_off >= 1) ? prompt_ids[p_off - 1] : PLE_EOS_ID;
                cpu_ple_compute_range(prompt_ids.data() + p_off, B_len, prev0, prev1, ple_bufs[buf_slot]);
            }
        };
        if (do_pf_pipe) {
            compute_chunk_host(0, std::min(pf_chunk, n), 0);
        }
        int chunk_idx = 0;
        for (int off = 0; off < n; off += pf_chunk, ++chunk_idx) {
            int B = std::min(pf_chunk, n - off);
            bool is_last = (off + B == n);
            int cur_slot = chunk_idx & 1;
            if (do_pf_pipe && chunk_idx > 0 && next_pf_fut.valid()) {
                next_pf_fut.get();
            }
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, prompt_ids.data() + off, (size_t)B * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            if (do_pf_pipe && !is_last && B > 64) {
                int next_p = off + B;
                int next_B = std::min(pf_chunk, n - next_p);
                int next_slot = cur_slot ^ 1;
                next_pf_fut = std::async(std::launch::async, [&, next_p, next_B, next_slot]() {
                    compute_chunk_host(next_p, next_B, next_slot);
                });
            }
            forward_target_body(
                B, false, false, nullptr, pos, is_last, false,
                (do_pf_pipe && embed_on_demand) ? emb_bufs[cur_slot] : nullptr,
                (do_pf_pipe && ple_on_demand)   ? ple_bufs[cur_slot] : nullptr,
                do_pf_pipe ? ev_pf_h2d_done[cur_slot] : nullptr
            );
            if (do_pf_pipe) ev_recorded[cur_slot] = true;
            pos += B;
        }
        int64_t first_tok = 0;
        CUDA_CHECK(cudaMemcpyAsync(&first_tok, d_out_ids, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (d_kv_page_table != nullptr && n >= KV_PAGE_TOKENS) {
            const int full_pages = n / KV_PAGE_TOKENS;
            uint64_t prev_hash = 0ULL;
            int32_t page_toks[KV_PAGE_TOKENS];
            bool pt_dirty = false;
            for (int pg = 0; pg < full_pages; ++pg) {
                const int base = pg * KV_PAGE_TOKENS;
                for (int j = 0; j < KV_PAGE_TOKENS; ++j) {
                    page_toks[j] = static_cast<int32_t>(prompt_ids[base + j]);
                }
                const uint64_t h = zako_kv::hash_prefix_page(prev_hash, page_toks, KV_PAGE_TOKENS);
                if (kv_pool.attach_prefix_page(slot, pg, h)) {
                    pt_dirty = true;
                } else {
                    kv_pool.register_prefix_page(slot, pg, h);
                }
                prev_hash = h;
            }
            if (pt_dirty) sync_slot_kv_page_table(slot);
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        pf_sec = std::chrono::duration<double>(t1 - t0).count();
        out_pos = pos;
        cur_kv_base = 0;
        cur_paged_slot = -1;
        return first_tok;
    }

    // Lockstep Continuous Batched Decode for B (1..max_slots) concurrent users!
    void forward_batch_decode(int B, const int* h_slots, const int64_t* h_toks, const int* h_pos, int64_t* h_out_toks) {
        int h_kv_base[16];
        for (int b = 0; b < B; ++b) {
            h_kv_base[b] = h_slots[b] * slot_max_seq;
            if (d_kv_page_table != nullptr) {
                if (!ensure_slot_kv_pages(h_slots[b], h_pos[b] + 1) ||
                    !prepare_slot_kv_write_page(h_slots[b], h_pos[b] / KV_PAGE_TOKENS)) {
                    fprintf(stderr, "[FATAL] Paged KV pool exhausted in forward_batch_decode(slot=%d, pos=%d)\n",
                            h_slots[b], h_pos[b]);
                    exit(1);
                }
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids,       h_toks,    (size_t)B * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_batch_slots,   h_slots,   (size_t)B * sizeof(int),     cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_batch_pos,     h_pos,     (size_t)B * sizeof(int),     cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_batch_kv_base, h_kv_base, (size_t)B * sizeof(int),     cudaMemcpyHostToDevice, stream));
        forward_target_body(B, false, false, nullptr, 0, true, true);
        CUDA_CHECK(cudaMemcpyAsync(h_out_toks, d_out_ids, (size_t)B * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // ========================================================================
    // Core Target Forward Pass (B=1, B=8 verify, B<=256 prefill, or B<=16 multi-slot!)
    // ========================================================================
    static void dequant_embed_row_to_bf16(const uint8_t* raw, uint32_t gtype, int n_elems, __nv_bfloat16* dst) {
        if (gtype == GGML_TYPE_Q8_0) {
            const block_q8_0* blks = reinterpret_cast<const block_q8_0*>(raw);
            for (int bi = 0; bi < n_elems / 32; ++bi) {
                float d = __half2float(blks[bi].d);
                for (int j = 0; j < 32; ++j) dst[bi * 32 + j] = __float2bfloat16((float)blks[bi].qs[j] * d);
            }
        } else if (gtype == GGML_TYPE_Q5_K) {
            float tmp[HIDDEN_SIZE];
            bw_contract::dequant_q5_k_row_f32(raw, n_elems, tmp);
            for (int i = 0; i < n_elems; ++i) dst[i] = __float2bfloat16(tmp[i]);
        } else if (gtype == GGML_TYPE_IQ4_NL) {
            float tmp[32];
            for (int bi = 0; bi < n_elems / 32; ++bi) {
                bw_contract::PleCodec::dequant_block_iq4_nl(raw + (size_t)bi * 18, tmp);
                for (int j = 0; j < 32; ++j) dst[bi * 32 + j] = __float2bfloat16(tmp[j]);
            }
        } else if (gtype == GGML_TYPE_F16) {
            const uint16_t* src16 = reinterpret_cast<const uint16_t*>(raw);
            for (int i = 0; i < n_elems; ++i) dst[i] = __float2bfloat16(bw_contract::fp16_bits_to_f32(src16[i]));
        } else {
            memcpy(dst, raw, (size_t)n_elems * sizeof(__nv_bfloat16));
        }
    }

    // Wave 65B: CPU on-demand embed_tokens lookup (16 MiB direct-mapped hot-token cache)
    const __nv_bfloat16* cpu_get_embed_row(int64_t tok) {
        size_t ci = (size_t)(((uint64_t)tok * 11400714819323198485ULL) >> (64 - EMB_CACHE_BITS)) & (EMB_CACHE_SLOTS - 1);
        EmbCacheEntry& ent = emb_cache[ci];
        if (tok < 0 || tok >= VOCAB_SIZE) tok = 0;
        if (ent.tok != tok) {
            uint8_t raw[8192];
            ssize_t got = pread_exact(embed_fd, raw, embed_row_bytes, embed_file_off + (uint64_t)tok * embed_row_bytes, embed_direct_io);
            if (got == (ssize_t)embed_row_bytes) {
                dequant_embed_row_to_bf16(raw, embed_gtype, HIDDEN_SIZE, ent.vals);
            } else {
                memset(ent.vals, 0, sizeof(ent.vals));
            }
            ent.tok = tok;
        }
        return ent.vals;
    }

    void cpu_embed_widen_to_device(int B) {
        CUDA_CHECK(cudaMemcpyAsync(h_ple_tok_tmp, d_tok_ids, (size_t)B * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        // Wave 85: Parallel NVMe QD=B embed fetch for non-colliding misses
        int miss_idx[16];
        size_t miss_ci[16];
        int n_miss = 0;
        if (B > 1 && B <= 16) {
            for (int b = 0; b < B; ++b) {
                int64_t tok = h_ple_tok_tmp[b];
                if (tok < 0 || tok >= VOCAB_SIZE) tok = 0;
                size_t ci = (size_t)(((uint64_t)tok * 11400714819323198485ULL) >> (64 - EMB_CACHE_BITS)) & (EMB_CACHE_SLOTS - 1);
                if (emb_cache[ci].tok != tok) {
                    bool dup = false;
                    for (int j = 0; j < n_miss; ++j) if (miss_ci[j] == ci) { dup = true; break; }
                    if (!dup) { miss_idx[n_miss] = b; miss_ci[n_miss] = ci; n_miss++; }
                }
            }
            if (n_miss > 1) {
                using SelfT = std::remove_pointer_t<decltype(this)>;
                struct EmbCtx { SelfT* self; int* miss_idx; } ectx{this, miss_idx};
                auto ework = [](int i, void* p) {
                    auto* c = reinterpret_cast<EmbCtx*>(p);
                    c->self->cpu_get_embed_row(c->self->h_ple_tok_tmp[c->miss_idx[i]]);
                };
                cpu_parallel_for(n_miss, std::min(cpu_cold_threads, n_miss), ework, &ectx);
            }
        }
        for (int b = 0; b < B; ++b) {
            const __nv_bfloat16* row = cpu_get_embed_row(h_ple_tok_tmp[b]);
            __nv_bfloat16* dst = h_embed_hyper_tmp + (size_t)b * HC_DIM;
            memcpy(dst + 0 * HIDDEN_SIZE, row, HIDDEN_SIZE * sizeof(__nv_bfloat16));
            memcpy(dst + 1 * HIDDEN_SIZE, row, HIDDEN_SIZE * sizeof(__nv_bfloat16));
            memcpy(dst + 2 * HIDDEN_SIZE, row, HIDDEN_SIZE * sizeof(__nv_bfloat16));
            memcpy(dst + 3 * HIDDEN_SIZE, row, HIDDEN_SIZE * sizeof(__nv_bfloat16));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_hyper, h_embed_hyper_tmp, (size_t)B * HC_DIM * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    }

    void cpu_df_embed_anchor_to_device(int64_t anchor) {
        const __nv_bfloat16* row = cpu_get_embed_row(anchor);
        memcpy(h_df_anchor_emb, row, HIDDEN_SIZE * sizeof(__nv_bfloat16));
        CUDA_CHECK(cudaMemcpyAsync(d_df_x, h_df_anchor_emb, HIDDEN_SIZE * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_x + HIDDEN_SIZE, d_df_mask7, 7 * HIDDEN_SIZE * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    }

    // Wave 65B: 12-thread parallel per-head on-demand PLE IQ4_NL lookup (lock-free 16-bank 20 MiB hot-row cache, NVMe QD=12!)
    // Wave 105: Split PLE staging (before Layer 0, reusing embed sync) from host NVMe lookup + H2D commit!
    void cpu_ple_stage_inputs(int B, bool is_multi_slot, bool tok_already_staged) {
        if (!tok_already_staged) {
            CUDA_CHECK(cudaMemcpyAsync(h_ple_tok_tmp, d_tok_ids, (size_t)B * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
        }
        if (is_multi_slot) {
            CUDA_CHECK(cudaMemcpyAsync(h_ple_slots_tmp, d_batch_slots, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_ple_prev_tmp, d_ple_prev_all, (size_t)max_slots * 2 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
        } else {
            CUDA_CHECK(cudaMemcpyAsync(h_ple_prev_tmp, d_ple_prev, 2 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void cpu_ple_compute_host(int B, bool is_multi_slot) {

        using SelfT = std::remove_pointer_t<decltype(this)>;
        struct PleJobCtx {
            SelfT* self;
            int B;
            bool is_multi_slot;
            std::atomic<uint64_t> misses{0};
        } jctx{this, B, is_multi_slot, 0};

        auto worker = [](int h, void* pctx) {
            auto* ctx = reinterpret_cast<PleJobCtx*>(pctx);
            SelfT* s = ctx->self;
            const size_t row_bytes = s->ple_codec.row_bytes;
            constexpr size_t BANK_BITS = PLE_CACHE_BITS - 4; // 16,384 slots per head bank
            constexpr size_t BANK_SIZE = (1ULL << BANK_BITS);
            constexpr size_t BANK_MASK = BANK_SIZE - 1;
            PleCacheEntry* bank = s->ple_cache.data() + (size_t)h * BANK_SIZE;
            int64_t vs = s->h_ple_vsz[h];
            int64_t off_h = s->h_ple_offs[h];
            uint64_t local_misses = 0;
            float row_f32[PLE_HEAD_DIM];

            for (int b = 0; b < ctx->B; ++b) {
                int64_t t0 = s->h_ple_tok_tmp[b];
                int64_t t1, t2;
                if (ctx->is_multi_slot) {
                    int sl = s->h_ple_slots_tmp[b];
                    t1 = s->h_ple_prev_tmp[sl * 2 + 1];
                    t2 = s->h_ple_prev_tmp[sl * 2 + 0];
                } else {
                    t1 = (b >= 1) ? s->h_ple_tok_tmp[b - 1] : s->h_ple_prev_tmp[1];
                    t2 = (b >= 2) ? s->h_ple_tok_tmp[b - 2] : ((b == 1) ? s->h_ple_prev_tmp[1] : s->h_ple_prev_tmp[0]);
                }
                if (t1 == PLE_EOS_ID) t2 = PLE_EOS_ID;
                int64_t mixed = (t0 * s->h_ple_mult[0]) ^ (t1 * s->h_ple_mult[1]);
                if (h >= 8) mixed ^= (t2 * s->h_ple_mult[2]);
                int64_t rem = mixed % vs;
                if (rem < 0) rem += vs;
                int64_t row = rem + off_h;

                size_t ci = (size_t)(((uint64_t)row * 11400714819323198485ULL) >> (64 - BANK_BITS)) & BANK_MASK;
                PleCacheEntry& ent = bank[ci];
                if (ent.row != row) {
                    off_t foff = (off_t)(s->ple_file_off + (uint64_t)row * row_bytes);
                    ssize_t got = pread_exact(s->ple_fd, ent.raw, row_bytes, (uint64_t)foff, s->ple_direct_io);
                    if (got != (ssize_t)row_bytes) {
                        memset(ent.raw, 0, row_bytes);
                    }
                    ent.row = row;
                    local_misses++;
                }
                __nv_bfloat16* out_h = s->h_ple_emb_tmp + (size_t)b * PLE_IN_DIM + h * PLE_HEAD_DIM;
                s->ple_codec.dequant_row_f32(ent.raw, row_f32);
                for (int i = 0; i < PLE_HEAD_DIM; ++i) {
                    out_h[i] = __float2bfloat16(row_f32[i]);
                }
            }
            if (local_misses > 0) ctx->misses.fetch_add(local_misses, std::memory_order_relaxed);
        };

        cpu_parallel_for(16, cpu_cold_threads, worker, &jctx);
        uint64_t dm = jctx.misses.load(std::memory_order_relaxed);
        if (dm > 0) {
            uint64_t prev_bucket = ple_cache_misses >> 12;
            ple_cache_misses += dm;
            if ((ple_cache_misses >> 12) > prev_bucket) {
                posix_fadvise(ple_fd, (off_t)ple_file_off, (off_t)ple_file_bytes, POSIX_FADV_DONTNEED);
            }
        }
    }

    void cpu_ple_commit_h2d(int B) {
        CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_tmp, (size_t)B * PLE_IN_DIM * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    }

    // Wave 113: Parallel QD=12 host embed prefetch for arbitrary chunk B<=512 (zero GPU sync!)
    void cpu_embed_prefetch_range(const int64_t* toks, int B, __nv_bfloat16* out_hyper) {
        if (B > 1) {
            int miss_idx[512];
            size_t miss_ci[512];
            int n_miss = 0;
            for (int b = 0; b < B; ++b) {
                int64_t tok = toks[b];
                if (tok < 0 || tok >= VOCAB_SIZE) tok = 0;
                size_t ci = (size_t)(((uint64_t)tok * 11400714819323198485ULL) >> (64 - EMB_CACHE_BITS)) & (EMB_CACHE_SLOTS - 1);
                if (emb_cache[ci].tok != tok) {
                    bool dup = false;
                    for (int j = 0; j < n_miss; ++j) if (miss_ci[j] == ci) { dup = true; break; }
                    if (!dup && n_miss < 512) { miss_idx[n_miss] = b; miss_ci[n_miss] = ci; n_miss++; }
                }
            }
            if (n_miss > 1) {
                using SelfT = std::remove_pointer_t<decltype(this)>;
                struct EmbRangeCtx { SelfT* self; const int64_t* toks; int* miss_idx; } ectx{this, toks, miss_idx};
                auto ework = [](int i, void* p) {
                    auto* c = reinterpret_cast<EmbRangeCtx*>(p);
                    c->self->cpu_get_embed_row(c->toks[c->miss_idx[i]]);
                };
                cpu_parallel_for(n_miss, std::min(cpu_cold_threads, n_miss), ework, &ectx);
            }
        }
        for (int b = 0; b < B; ++b) {
            const __nv_bfloat16* row = cpu_get_embed_row(toks[b]);
            __nv_bfloat16* dst = out_hyper + (size_t)b * HC_DIM;
            memcpy(dst + 0 * HIDDEN_SIZE, row, HIDDEN_SIZE * sizeof(__nv_bfloat16));
            memcpy(dst + 1 * HIDDEN_SIZE, row, HIDDEN_SIZE * sizeof(__nv_bfloat16));
            memcpy(dst + 2 * HIDDEN_SIZE, row, HIDDEN_SIZE * sizeof(__nv_bfloat16));
            memcpy(dst + 3 * HIDDEN_SIZE, row, HIDDEN_SIZE * sizeof(__nv_bfloat16));
        }
    }

    // Wave 113: Lock-free 12T host PLE compute directly from host token slice (zero GPU sync!)
    void cpu_ple_compute_range(const int64_t* toks, int B, int64_t prev0, int64_t prev1, __nv_bfloat16* out_ple) {
        using SelfT = std::remove_pointer_t<decltype(this)>;
        struct PleRangeCtx {
            SelfT* self;
            const int64_t* toks;
            int B;
            int64_t prev0;
            int64_t prev1;
            __nv_bfloat16* out_ple;
            std::atomic<uint64_t> misses{0};
        } jctx{this, toks, B, prev0, prev1, out_ple, 0};

        auto worker = [](int h, void* pctx) {
            auto* ctx = reinterpret_cast<PleRangeCtx*>(pctx);
            SelfT* s = ctx->self;
            const size_t row_bytes = s->ple_codec.row_bytes;
            constexpr size_t BANK_BITS = PLE_CACHE_BITS - 4;
            constexpr size_t BANK_SIZE = (1ULL << BANK_BITS);
            constexpr size_t BANK_MASK = BANK_SIZE - 1;
            PleCacheEntry* bank = s->ple_cache.data() + (size_t)h * BANK_SIZE;
            int64_t vs = s->h_ple_vsz[h];
            int64_t off_h = s->h_ple_offs[h];
            uint64_t local_misses = 0;
            float row_f32[PLE_HEAD_DIM];

#ifdef __linux__
            // sm_120+/sm_121a: Batched O_DIRECT PLE reads via io_uring (QD=32/worker -> ~37x faster NVMe IOPS!).
            if (s->gpu_sm_major >= 12 && s->ple_direct_io && ctx->B >= 32 && row_bytes <= 4096) {
                constexpr int QD = 32;
                constexpr size_t SLOT_BYTES = 8192;
                struct io_uring_params up{};
                int rfd = zako_io_uring_setup(QD, &up);
                if (rfd >= 0) {
                    size_t sq_sz = up.sq_off.array + up.sq_entries * sizeof(unsigned);
                    size_t cq_sz = up.cq_off.cqes + up.cq_entries * sizeof(struct io_uring_cqe);
                    void* sq_ptr = mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQ_RING);
                    void* cq_ptr = mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_CQ_RING);
                    auto* sqes = (struct io_uring_sqe*)mmap(nullptr, up.sq_entries * sizeof(struct io_uring_sqe), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQES);
                    void* io_bufs = nullptr;
                    bool mem_ok = (sq_ptr != MAP_FAILED && cq_ptr != MAP_FAILED && sqes != MAP_FAILED &&
                                   posix_memalign(&io_bufs, 4096, QD * SLOT_BYTES) == 0 && io_bufs != nullptr);
                    if (mem_ok) {
                        unsigned* sq_tail = (unsigned*)((char*)sq_ptr + up.sq_off.tail);
                        unsigned* sq_mask = (unsigned*)((char*)sq_ptr + up.sq_off.ring_mask);
                        unsigned* sq_arr  = (unsigned*)((char*)sq_ptr + up.sq_off.array);
                        unsigned* cq_head = (unsigned*)((char*)cq_ptr + up.cq_off.head);
                        unsigned* cq_tail = (unsigned*)((char*)cq_ptr + up.cq_off.tail);
                        unsigned* cq_mask = (unsigned*)((char*)cq_ptr + up.cq_off.ring_mask);
                        auto* cqes = (struct io_uring_cqe*)((char*)cq_ptr + up.cq_off.cqes);

                        struct PendMiss { int b; size_t ci; int64_t row; size_t head; };
                        PendMiss pend[QD];
                        int n_pend = 0;

                        auto flush_pend = [&]() {
                            if (n_pend == 0) return;
                            unsigned tail = *sq_tail;
                            for (int i = 0; i < n_pend; ++i) {
                                uint64_t foff = s->ple_file_off + (uint64_t)pend[i].row * row_bytes;
                                uint64_t a_off = foff & ~4095ULL;
                                size_t hd = (size_t)(foff - a_off);
                                size_t a_len = (hd + row_bytes + 4095ULL) & ~4095ULL;
                                pend[i].head = hd;
                                unsigned idx = tail & *sq_mask;
                                struct io_uring_sqe* sqe = &sqes[idx];
                                memset(sqe, 0, sizeof(*sqe));
                                sqe->opcode = IORING_OP_READ;
                                sqe->fd = s->ple_fd;
                                sqe->off = a_off;
                                sqe->addr = (uint64_t)((uint8_t*)io_bufs + (size_t)i * SLOT_BYTES);
                                sqe->len = (uint32_t)a_len;
                                sqe->user_data = (uint64_t)i;
                                sq_arr[idx] = idx;
                                tail++;
                            }
                            __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
                            int got_c = 0;
                            int res_ok[QD];
                            for (int i = 0; i < n_pend; ++i) res_ok[i] = -1;
                            while (got_c < n_pend) {
                                int to_sub = (got_c == 0) ? n_pend : 0;
                                int r = zako_io_uring_enter(rfd, (unsigned)to_sub, (unsigned)(n_pend - got_c), IORING_ENTER_GETEVENTS);
                                if (r < 0 && errno == EINTR) continue;
                                unsigned ch = *cq_head;
                                unsigned ct = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
                                while (ch != ct) {
                                    struct io_uring_cqe* cqe = &cqes[ch & *cq_mask];
                                    int slot = (int)cqe->user_data;
                                    if (slot >= 0 && slot < n_pend) res_ok[slot] = cqe->res;
                                    ch++;
                                    got_c++;
                                }
                                __atomic_store_n(cq_head, ch, __ATOMIC_RELEASE);
                                if (r < 0) break;
                            }
                            for (int i = 0; i < n_pend; ++i) {
                                PleCacheEntry& ent = bank[pend[i].ci];
                                if (res_ok[i] >= (int)(pend[i].head + row_bytes)) {
                                    memcpy(ent.raw, (uint8_t*)io_bufs + (size_t)i * SLOT_BYTES + pend[i].head, row_bytes);
                                } else {
                                    memset(ent.raw, 0, row_bytes);
                                }
                                ent.row = pend[i].row;
                                local_misses++;
                                __nv_bfloat16* out_h = ctx->out_ple + (size_t)pend[i].b * PLE_IN_DIM + h * PLE_HEAD_DIM;
                                s->ple_codec.dequant_row_f32(ent.raw, row_f32);
                                for (int k = 0; k < PLE_HEAD_DIM; ++k) out_h[k] = __float2bfloat16(row_f32[k]);
                            }
                            n_pend = 0;
                        };

                        for (int b = 0; b < ctx->B; ++b) {
                            int64_t t0 = ctx->toks[b];
                            int64_t t1 = (b >= 1) ? ctx->toks[b - 1] : ctx->prev1;
                            int64_t t2 = (b >= 2) ? ctx->toks[b - 2] : ((b == 1) ? ctx->prev1 : ctx->prev0);
                            if (t1 == PLE_EOS_ID) t2 = PLE_EOS_ID;
                            int64_t mixed = (t0 * s->h_ple_mult[0]) ^ (t1 * s->h_ple_mult[1]);
                            if (h >= 8) mixed ^= (t2 * s->h_ple_mult[2]);
                            int64_t rem = mixed % vs;
                            if (rem < 0) rem += vs;
                            int64_t row = rem + off_h;

                            size_t ci = (size_t)(((uint64_t)row * 11400714819323198485ULL) >> (64 - BANK_BITS)) & BANK_MASK;
                            bool ci_pending = false;
                            for (int p = 0; p < n_pend; ++p) {
                                if (pend[p].ci == ci) { ci_pending = true; break; }
                            }
                            if (ci_pending) flush_pend();

                            PleCacheEntry& ent = bank[ci];
                            if (ent.row == row) {
                                __nv_bfloat16* out_h = ctx->out_ple + (size_t)b * PLE_IN_DIM + h * PLE_HEAD_DIM;
                                s->ple_codec.dequant_row_f32(ent.raw, row_f32);
                                for (int k = 0; k < PLE_HEAD_DIM; ++k) out_h[k] = __float2bfloat16(row_f32[k]);
                            } else {
                                pend[n_pend++] = {b, ci, row, 0};
                                if (n_pend == QD) flush_pend();
                            }
                        }
                        flush_pend();
                        free(io_bufs);
                        munmap(sqes, up.sq_entries * sizeof(struct io_uring_sqe));
                        munmap(cq_ptr, cq_sz);
                        munmap(sq_ptr, sq_sz);
                        close(rfd);
                        if (local_misses > 0) ctx->misses.fetch_add(local_misses, std::memory_order_relaxed);
                        return;
                    }
                    if (io_bufs) free(io_bufs);
                    if (sqes != MAP_FAILED) munmap(sqes, up.sq_entries * sizeof(struct io_uring_sqe));
                    if (cq_ptr != MAP_FAILED) munmap(cq_ptr, cq_sz);
                    if (sq_ptr != MAP_FAILED) munmap(sq_ptr, sq_sz);
                    close(rfd);
                }
            }
#endif

            for (int b = 0; b < ctx->B; ++b) {
                int64_t t0 = ctx->toks[b];
                int64_t t1 = (b >= 1) ? ctx->toks[b - 1] : ctx->prev1;
                int64_t t2 = (b >= 2) ? ctx->toks[b - 2] : ((b == 1) ? ctx->prev1 : ctx->prev0);
                if (t1 == PLE_EOS_ID) t2 = PLE_EOS_ID;
                int64_t mixed = (t0 * s->h_ple_mult[0]) ^ (t1 * s->h_ple_mult[1]);
                if (h >= 8) mixed ^= (t2 * s->h_ple_mult[2]);
                int64_t rem = mixed % vs;
                if (rem < 0) rem += vs;
                int64_t row = rem + off_h;

                size_t ci = (size_t)(((uint64_t)row * 11400714819323198485ULL) >> (64 - BANK_BITS)) & BANK_MASK;
                PleCacheEntry& ent = bank[ci];
                if (ent.row != row) {
                    off_t foff = (off_t)(s->ple_file_off + (uint64_t)row * row_bytes);
                    ssize_t got = pread_exact(s->ple_fd, ent.raw, row_bytes, (uint64_t)foff, s->ple_direct_io);
                    if (got != (ssize_t)row_bytes) {
                        memset(ent.raw, 0, row_bytes);
                    }
                    ent.row = row;
                    local_misses++;
                }
                __nv_bfloat16* out_h = ctx->out_ple + (size_t)b * PLE_IN_DIM + h * PLE_HEAD_DIM;
                s->ple_codec.dequant_row_f32(ent.raw, row_f32);
                for (int i = 0; i < PLE_HEAD_DIM; ++i) {
                    out_h[i] = __float2bfloat16(row_f32[i]);
                }
            }
            if (local_misses > 0) ctx->misses.fetch_add(local_misses, std::memory_order_relaxed);
        };

        cpu_parallel_for(16, cpu_cold_threads, worker, &jctx);
        uint64_t dm = jctx.misses.load(std::memory_order_relaxed);
        if (dm > 0) {
            uint64_t prev_bucket = ple_cache_misses >> 12;
            ple_cache_misses += dm;
            if ((ple_cache_misses >> 12) > prev_bucket) {
                posix_fadvise(ple_fd, (off_t)ple_file_off, (off_t)ple_file_bytes, POSIX_FADV_DONTNEED);
            }
        }
    }

    // Wave 65: Repurpose idle d_exp_stage slab (~332 MiB) during decode as dynamic hot-expert VRAM cache (0 extra VRAM!)
    uint8_t* alloc_nvme_slot(int l, int e, bool& hit, uint8_t* pin_mask = nullptr) {
        size_t set_idx = (((uint64_t)(l * NUM_EXPERTS + e) * 11400714819323198485ULL) >> 58) & (NVME_EXP_SETS - 1);
        size_t base = set_idx * NVME_EXP_WAYS;
        uint8_t pm = pin_mask ? *pin_mask : 0;
        for (size_t w = 0; w < NVME_EXP_WAYS; ++w) {
            auto& sl = nvme_exp_slots[base + w];
            if (sl.layer == l && sl.exp == e) {
                sl.ref = 1;
                if (pin_mask) *pin_mask |= (uint8_t)(1u << w);
                hit = true;
                return nvme_exp_data + (base + w) * nvme_slot_bytes;
            }
        }
        hit = false;
        size_t victim = 0;
        for (size_t w = 0; w < NVME_EXP_WAYS; ++w) {
            if ((pm & (1u << w)) == 0 && nvme_exp_slots[base + w].layer < 0) { victim = w; goto found_v; }
        }
        // Second-chance (Clock) replacement: protect recently hit & batch-pinned experts
        {
            size_t hand = nvme_set_rr[set_idx] % NVME_EXP_WAYS;
            for (size_t step = 0; step < NVME_EXP_WAYS * 2; ++step) {
                if ((pm & (1u << hand)) == 0) {
                    auto& cand = nvme_exp_slots[base + hand];
                    if (cand.ref == 0) {
                        victim = hand;
                        nvme_set_rr[set_idx] = (uint8_t)((hand + 1) % NVME_EXP_WAYS);
                        goto found_v;
                    }
                    cand.ref = 0;
                }
                hand = (hand + 1) % NVME_EXP_WAYS;
            }
            for (size_t w = 0; w < NVME_EXP_WAYS; ++w) {
                if ((pm & (1u << w)) == 0) { victim = w; goto found_v; }
            }
            victim = hand;
            nvme_set_rr[set_idx] = (uint8_t)((hand + 1) % NVME_EXP_WAYS);
        }
    found_v:
        size_t idx = base + victim;
        nvme_exp_slots[idx].layer = l;
        nvme_exp_slots[idx].exp = e;
        nvme_exp_slots[idx].ref = 1;
        if (pin_mask) *pin_mask |= (uint8_t)(1u << victim);
        return nvme_exp_data + idx * nvme_slot_bytes;
    }

    void read_nvme_blob(int l, int e, uint8_t* dst, uint8_t* dio_scratch) const {
        size_t bsz = exp_blob_bytes(l, e);
        uint64_t foff = use_lamq ? h_lamq_entries[(size_t)l * NUM_EXPERTS + e].file_off : (layers[l].exp_file_off + (uint64_t)e * bsz);
        auto pread_exact = [&](uint8_t* buf, size_t need, off_t off, size_t min_need) -> bool {
            size_t done = 0;
            while (done < need) {
                ssize_t r = pread(exp_direct_fd, buf + done, need - done, off + (off_t)done);
                if (r < 0) {
                    if (errno == EINTR) continue;
                    return false;
                }
                if (r == 0) return (done >= min_need);
                done += (size_t)r;
            }
            return true;
        };
        if (exp_direct_io) {
            constexpr uint64_t ALIGN = 4096;
            uint64_t a_off = foff & ~(ALIGN - 1);
            size_t head = (size_t)(foff - a_off);
            size_t a_len = (head + bsz + ALIGN - 1) & ~(ALIGN - 1);
            if (head == 0 && a_len <= nvme_slot_bytes) {
                if (!pread_exact(dst, a_len, (off_t)a_off, bsz)) {
                    fprintf(stderr, "[FATAL] O_DIRECT pread_exact(direct) failed (l=%d e=%d a_len=%zu a_off=%llu errno=%d)\n",
                            l, e, a_len, (unsigned long long)a_off, errno);
                    abort();
                }
            } else {
                if (!pread_exact(dio_scratch, a_len, (off_t)a_off, head + bsz)) {
                    fprintf(stderr, "[FATAL] O_DIRECT pread_exact failed (l=%d e=%d a_len=%zu a_off=%llu errno=%d)\n",
                            l, e, a_len, (unsigned long long)a_off, errno);
                    abort();
                }
                memcpy(dst, dio_scratch + head, bsz);
            }
        } else {
            if (!pread_exact(dst, bsz, (off_t)foff, bsz)) {
                fprintf(stderr, "[FATAL] buffered pread_exact failed (l=%d e=%d bsz=%zu foff=%llu errno=%d)\n",
                        l, e, bsz, (unsigned long long)foff, errno);
                abort();
            }
        }
    }

    const uint8_t* get_nvme_cold_expert(int l, int e) {
        bool hit = false;
        uint8_t* dst = alloc_nvme_slot(l, e, hit);
        if (hit) return dst;
        read_nvme_blob(l, e, dst, nvme_dio_tmp);
        nvme_exp_misses++;
        return dst;
    }

    // Parallel QD8 O_DIRECT fetch for a deduplicated list of NVMe experts in layer l.
    // Assigns cache slots sequentially (handling rare >4-way same-set collisions in waves),
    // then reads all misses concurrently across pinned CPU worker threads using thread_local 4K-aligned buffers.
    struct NvmeMissJob { int e; uint8_t* dst; };

    // Split Phase 1: check cache hits and allocate unpinned slots for misses without mutating on set overflow.
    bool plan_nvme_experts(int l, const int* eids, int n_eids, const uint8_t** hit_ptrs, uint8_t* is_hit, NvmeMissJob* jobs, int& n_jobs) {
        n_jobs = 0;
        if (n_eids <= 0) return true;
        uint8_t set_pin[NVME_EXP_SETS]{};
        uint8_t set_miss_cnt[NVME_EXP_SETS]{};
        for (int i = 0; i < n_eids; ++i) {
            is_hit[i] = 0;
            hit_ptrs[i] = nullptr;
            int e = eids[i];
            size_t set_idx = (((uint64_t)(l * NUM_EXPERTS + e) * 11400714819323198485ULL) >> 58) & (NVME_EXP_SETS - 1);
            size_t base = set_idx * NVME_EXP_WAYS;
            bool found = false;
            for (size_t w = 0; w < NVME_EXP_WAYS; ++w) {
                auto& sl = nvme_exp_slots[base + w];
                if (sl.layer == l && sl.exp == e) {
                    sl.ref = 1;
                    set_pin[set_idx] |= (uint8_t)(1u << w);
                    hit_ptrs[i] = nvme_exp_data + (base + w) * nvme_slot_bytes;
                    is_hit[i] = 1;
                    found = true;
                    break;
                }
            }
            if (!found) set_miss_cnt[set_idx]++;
        }
        for (size_t s = 0; s < NVME_EXP_SETS; ++s) {
            if (set_miss_cnt[s] > 0) {
                int pinned = __builtin_popcount((unsigned)set_pin[s]);
                if (pinned + (int)set_miss_cnt[s] > (int)NVME_EXP_WAYS) return false;
            }
        }
        for (int i = 0; i < n_eids; ++i) {
            if (is_hit[i]) continue;
            int e = eids[i];
            size_t set_idx = (((uint64_t)(l * NUM_EXPERTS + e) * 11400714819323198485ULL) >> 58) & (NVME_EXP_SETS - 1);
            bool h2 = false;
            uint8_t* dst = alloc_nvme_slot(l, e, h2, &set_pin[set_idx]);
            if (h2) {
                hit_ptrs[i] = dst;
                is_hit[i] = 1;
            } else {
                jobs[n_jobs++] = {e, dst};
            }
        }
        return true;
    }

    // Split Phase 2: execute planned O_DIRECT NVMe reads concurrently across pinned CPU threads.
    void exec_nvme_miss_jobs(int l, const NvmeMissJob* jobs, int n_jobs) {
        if (n_jobs <= 0) return;
        nvme_exp_misses += (uint64_t)n_jobs;
        if (n_jobs == 1 || cpu_cold_threads <= 1) {
            for (int j = 0; j < n_jobs; ++j) read_nvme_blob(l, jobs[j].e, jobs[j].dst, nvme_dio_tmp);
        } else {
            struct NvmeCtx { const Qwen4IQEngine* self; int l; const NvmeMissJob* jobs; size_t dio_cap; } nctx{this, l, jobs, nvme_dio_cap};
            auto nwork = [](int idx, void* p) {
                auto* c = reinterpret_cast<NvmeCtx*>(p);
                thread_local uint8_t* tls_dio = nullptr;
                thread_local size_t   tls_cap = 0;
                if (tls_cap < c->dio_cap) {
                    if (tls_dio) free(tls_dio);
                    tls_dio = reinterpret_cast<uint8_t*>(aligned_alloc(4096, c->dio_cap));
                    tls_cap = c->dio_cap;
                }
                c->self->read_nvme_blob(c->l, c->jobs[idx].e, c->jobs[idx].dst, tls_dio);
            };
            cpu_parallel_for(n_jobs, std::min(cpu_cold_threads, n_jobs), nwork, &nctx);
        }
    }

    void fetch_nvme_experts_parallel(int l, const int* eids, int n_eids, const uint8_t** out_ptrs) {
        if (n_eids <= 0) return;
        struct MissJob { int e; uint8_t* dst; };
        MissJob jobs[256];
        int n_jobs = 0;
        uint8_t set_pin[NVME_EXP_SETS]{};
        int overflow[256];
        int n_ov = 0;

        // Pass 1: pin all cache hits in this batch first so misses can NEVER evict a hit!
        uint8_t is_hit[256]{};
        for (int i = 0; i < n_eids; ++i) {
            int e = eids[i];
            size_t set_idx = (((uint64_t)(l * NUM_EXPERTS + e) * 11400714819323198485ULL) >> 58) & (NVME_EXP_SETS - 1);
            size_t base = set_idx * NVME_EXP_WAYS;
            for (size_t w = 0; w < NVME_EXP_WAYS; ++w) {
                auto& sl = nvme_exp_slots[base + w];
                if (sl.layer == l && sl.exp == e) {
                    sl.ref = 1;
                    set_pin[set_idx] |= (uint8_t)(1u << w);
                    out_ptrs[i] = nvme_exp_data + (base + w) * nvme_slot_bytes;
                    is_hit[i] = 1;
                    break;
                }
            }
        }
        // Pass 2: allocate unpinned victim slots for misses
        for (int i = 0; i < n_eids; ++i) {
            if (is_hit[i]) continue;
            int e = eids[i];
            size_t set_idx = (((uint64_t)(l * NUM_EXPERTS + e) * 11400714819323198485ULL) >> 58) & (NVME_EXP_SETS - 1);
            if (set_pin[set_idx] == 0xFFu) {
                overflow[n_ov++] = i;
                continue;
            }
            bool h2 = false;
            uint8_t* dst = alloc_nvme_slot(l, e, h2, &set_pin[set_idx]);
            out_ptrs[i] = dst;
            if (!h2) {
                jobs[n_jobs++] = {e, dst};
            }
        }
        if (n_jobs > 0) {
            nvme_exp_misses += (uint64_t)n_jobs;
            if (n_jobs == 1 || cpu_cold_threads <= 1) {
                for (int j = 0; j < n_jobs; ++j) read_nvme_blob(l, jobs[j].e, jobs[j].dst, nvme_dio_tmp);
            } else {
                struct NvmeCtx { const Qwen4IQEngine* self; int l; const MissJob* jobs; size_t dio_cap; } nctx{this, l, jobs, nvme_dio_cap};
                auto nwork = [](int idx, void* p) {
                    auto* c = reinterpret_cast<NvmeCtx*>(p);
                    thread_local uint8_t* tls_dio = nullptr;
                    thread_local size_t   tls_cap = 0;
                    if (tls_cap < c->dio_cap) {
                        if (tls_dio) free(tls_dio);
                        tls_dio = reinterpret_cast<uint8_t*>(aligned_alloc(4096, c->dio_cap));
                        tls_cap = c->dio_cap;
                    }
                    c->self->read_nvme_blob(c->l, c->jobs[idx].e, c->jobs[idx].dst, tls_dio);
                };
                cpu_parallel_for(n_jobs, std::min(cpu_cold_threads, n_jobs), nwork, &nctx);
            }
        }
        // Rare >4-way same-set overflow fallback (serial, safe)
        for (int k = 0; k < n_ov; ++k) {
            int i = overflow[k];
            out_ptrs[i] = get_nvme_cold_expert(l, eids[i]);
        }
    }

    void evict_stage_decode_cache() {
        if (!stage_cache_active) return;
        std::array<bool, NUM_LAYERS> dirty{};
        for (const auto& s : stage_cache_slots) {
            auto& lw = layers[s.layer];
            if (!lw.in_vram[s.exp] && !lw.is_nvme[s.exp]) {
                lw.h_cold_host_ptrs[s.exp] = h_exp_uva + (size_t)(lw.h_ptrs[s.exp] - d_exp_uva_dev);
                dirty[s.layer] = true;
            }
        }
        for (int l = 0; l < NUM_LAYERS; ++l) {
            if (!dirty[l] || !layers[l].d_exp_ptrs_gpu_only) continue;
            auto& lw = layers[l];
            std::array<const uint8_t*, NUM_EXPERTS> gpu_only{};
            for (int e = 0; e < NUM_EXPERTS; ++e) {
                gpu_only[e] = lw.in_vram[e] ? lw.h_ptrs[e] : nullptr;
            }
            CUDA_CHECK(cudaMemcpy(lw.d_exp_ptrs_gpu_only, gpu_only.data(), NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        }
        stage_cache_slots.clear();
        std::fill(stage_slot_of.begin(), stage_slot_of.end(), -1);
        stage_promo_q.clear();
        stage_cache_active = false;
    }

    void populate_stage_decode_cache() {
        if (!use_stage_decode_cache || stage_cache_active || d_exp_stage == nullptr || exp_stage_cap == 0) return;
        if (!use_cpu_cold_moe || vram_experts >= total_experts) return;
        uint64_t sum_h = 0;
        for (uint32_t c : h_exp_hist) sum_h += c;
        std::vector<std::pair<int, int>> cands;
        if (sum_h >= 64) {
            std::vector<std::pair<uint32_t, int>> ranked;
            ranked.reserve(total_experts - vram_experts);
            for (int l = 0; l < NUM_LAYERS; ++l) {
                for (int e = 0; e < NUM_EXPERTS; ++e) {
                    if (!layers[l].in_vram[e]) {
                        uint32_t c = h_exp_hist[(size_t)l * NUM_EXPERTS + e];
                        if (c > 0) ranked.push_back({c, l * NUM_EXPERTS + e});
                    }
                }
            }
            std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
            cands.reserve(ranked.size());
            for (const auto& r : ranked) cands.push_back({r.second / NUM_EXPERTS, r.second % NUM_EXPERTS});
        }
        if (cands.size() < 256) {
            std::vector<uint8_t> seen(NUM_LAYERS * NUM_EXPERTS, 0);
            for (const auto& p : cands) seen[p.first * NUM_EXPERTS + p.second] = 1;
            for (const auto& le : expert_init_order) {
                if (!layers[le.first].in_vram[le.second] && !layers[le.first].is_nvme[le.second] && !seen[le.first * NUM_EXPERTS + le.second]) {
                    cands.push_back(le);
                    seen[le.first * NUM_EXPERTS + le.second] = 1;
                    if (cands.size() >= 320) break;
                }
            }
        }
        size_t off = 0;
        std::array<bool, NUM_LAYERS> dirty{};
        for (int l = 0; l < NUM_LAYERS; ++l) {
            for (int e = 0; e < NUM_EXPERTS; ++e) {
                layers[l].h_ptrs_gpu_only[e] = (layers[l].in_vram[e] || (use_lamq && gpu_cold_pct == 100 && !layers[l].is_nvme[e])) ? layers[l].h_ptrs[e] : nullptr;
            }
        }
        for (const auto& le : cands) {
            auto& lw = layers[le.first];
            if (lw.in_vram[le.second] || lw.is_nvme[le.second]) continue;
            size_t bsz = exp_blob_bytes(le.first, le.second);
            size_t bsz_a = use_lamq ? lamq_max_blob_bytes : align256(bsz);
            if (off + bsz_a > exp_stage_cap) break;
            const uint8_t* hsrc = h_exp_uva + (size_t)(lw.h_ptrs[le.second] - d_exp_uva_dev);
            uint8_t* dst = d_exp_stage + off;
            CUDA_CHECK(cudaMemcpyAsync(dst, hsrc, bsz, cudaMemcpyHostToDevice, exp_copy_stream));
            lw.h_ptrs_gpu_only[le.second] = dst;
            lw.h_cold_host_ptrs[le.second] = nullptr;
            stage_slot_of[le.first * NUM_EXPERTS + le.second] = (int)stage_cache_slots.size();
            stage_cache_slots.push_back({le.first, le.second, off});
            dirty[le.first] = true;
            off += bsz_a;
        }
        if (!stage_cache_slots.empty()) {
            CUDA_CHECK(cudaEventRecord(ev_stage_done, exp_copy_stream));
            CUDA_CHECK(cudaStreamWaitEvent(stream, ev_stage_done, 0));
            for (int l = 0; l < NUM_LAYERS; ++l) {
                if (dirty[l] && layers[l].d_exp_ptrs_gpu_only) {
                    CUDA_CHECK(cudaMemcpyAsync(layers[l].d_exp_ptrs_gpu_only, layers[l].h_ptrs_gpu_only.data(), NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream));
                }
            }
            stage_cache_active = true;
        }
    }

    // Wave 70A: Incremental delta update of idle-slab GDDR7 decode cache (only copies changed slots!)
    void update_stage_decode_cache_incremental() {
        if (!use_stage_decode_cache || d_exp_stage == nullptr || exp_stage_cap == 0) return;
        if (!use_cpu_cold_moe || vram_experts >= total_experts) return;
        if (!stage_cache_active || stage_cache_slots.empty()) {
            populate_stage_decode_cache();
            return;
        }
        const int cap_slots = (int)stage_cache_slots.size();
        std::vector<std::pair<uint32_t, int>> ranked;
        ranked.reserve(total_experts - vram_experts);
        for (int l = 0; l < NUM_LAYERS; ++l) {
            for (int e = 0; e < NUM_EXPERTS; ++e) {
                if (!layers[l].in_vram[e]) {
                    uint32_t sc = h_exp_short[(size_t)l * NUM_EXPERTS + e] * 2u + (h_exp_hist[(size_t)l * NUM_EXPERTS + e] >> 3);
                    if (sc > 0) ranked.push_back({sc, l * NUM_EXPERTS + e});
                }
            }
        }
        if (ranked.empty()) return;
        int want_n = std::min(cap_slots, (int)ranked.size());
        std::partial_sort(ranked.begin(), ranked.begin() + want_n, ranked.end(),
                          [](const auto& a, const auto& b){ return a.first > b.first; });
        std::vector<uint8_t> in_top(NUM_LAYERS * NUM_EXPERTS, 0);
        for (int i = 0; i < want_n; ++i) in_top[ranked[i].second] = 1;

        std::vector<uint8_t> already_cached(NUM_LAYERS * NUM_EXPERTS, 0);
        std::vector<int> free_slots;
        std::array<bool, NUM_LAYERS> dirty{};
        for (int si = 0; si < cap_slots; ++si) {
            auto& sl = stage_cache_slots[si];
            int key = sl.layer * NUM_EXPERTS + sl.exp;
            if (sl.layer < 0 || layers[sl.layer].in_vram[sl.exp] || !in_top[key]) {
                if (sl.layer >= 0) stage_slot_of[key] = -1;
                if (sl.layer >= 0 && !layers[sl.layer].in_vram[sl.exp]) {
                    auto& lw = layers[sl.layer];
                    lw.h_cold_host_ptrs[sl.exp] = h_exp_uva + (size_t)(lw.h_ptrs[sl.exp] - d_exp_uva_dev);
                    dirty[sl.layer] = true;
                }
                free_slots.push_back(si);
            } else {
                already_cached[key] = 1;
            }
        }
        if (free_slots.empty()) return;

        int fi = 0, copied = 0;
        for (int i = 0; i < want_n && fi < (int)free_slots.size(); ++i) {
            int key = ranked[i].second;
            if (already_cached[key]) continue;
            int l = key / NUM_EXPERTS, e = key % NUM_EXPERTS;
            auto& lw = layers[l];
            if (lw.in_vram[e] || lw.is_nvme[e]) continue;
            int si = free_slots[fi++];
            size_t off = stage_cache_slots[si].off;
            if (off + lw.blob_bytes > exp_stage_cap) continue;
            const uint8_t* hsrc = h_exp_uva + (size_t)(lw.h_ptrs[e] - d_exp_uva_dev);
            CUDA_CHECK(cudaMemcpyAsync(d_exp_stage + off, hsrc, lw.blob_bytes, cudaMemcpyHostToDevice, exp_copy_stream));
            stage_cache_slots[si] = {l, e, off};
            stage_slot_of[key] = si;
            lw.h_cold_host_ptrs[e] = nullptr;
            dirty[l] = true;
            copied++;
        }
        if (copied > 0) {
            CUDA_CHECK(cudaEventRecord(ev_stage_done, exp_copy_stream));
            CUDA_CHECK(cudaStreamWaitEvent(stream, ev_stage_done, 0));
            for (int l = 0; l < NUM_LAYERS; ++l) {
                if (!dirty[l] || !layers[l].d_exp_ptrs_gpu_only) continue;
                auto& gpu_only = layers[l].h_ptrs_gpu_only;
                for (int e = 0; e < NUM_EXPERTS; ++e) {
                    gpu_only[e] = layers[l].in_vram[e] ? layers[l].h_ptrs[e] : nullptr;
                }
                for (const auto& sl : stage_cache_slots) {
                    if (sl.layer == l && !layers[l].in_vram[sl.exp]) {
                        gpu_only[sl.exp] = d_exp_stage + sl.off;
                    }
                }
                CUDA_CHECK(cudaMemcpyAsync(layers[l].d_exp_ptrs_gpu_only, gpu_only.data(), NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream));
            }
        }
    }

    // Wave 77: Per-step zero-D2H async MRU staging into idle-slab d_exp_stage (~196 slots)
    void promote_hot_cold_to_stage_async(int max_promos = 16) {
        if (stage_promo_q.empty() || !stage_cache_active || stage_cache_slots.empty() || !use_stage_decode_cache) {
            stage_promo_q.clear();
            return;
        }
        const int cap_slots = (int)stage_cache_slots.size();
        std::sort(stage_promo_q.begin(), stage_promo_q.end(), [&](const auto& a, const auto& b) {
            uint32_t sa = h_exp_short[(size_t)a.first * NUM_EXPERTS + a.second] * 2u + (h_exp_hist[(size_t)a.first * NUM_EXPERTS + a.second] >> 3);
            uint32_t sb = h_exp_short[(size_t)b.first * NUM_EXPERTS + b.second] * 2u + (h_exp_hist[(size_t)b.first * NUM_EXPERTS + b.second] >> 3);
            return sa > sb;
        });
        std::array<bool, NUM_LAYERS> dirty{};
        int copied = 0;
        for (const auto& le : stage_promo_q) {
            if (copied >= max_promos) break;
            int l = le.first, e = le.second;
            auto& lw = layers[l];
            if (lw.in_vram[e] || lw.is_nvme[e] || stage_slot_of[l * NUM_EXPERTS + e] >= 0) continue;
            uint32_t cand_sc = h_exp_short[(size_t)l * NUM_EXPERTS + e] * 2u + (h_exp_hist[(size_t)l * NUM_EXPERTS + e] >> 3);
            int si = -1;
            uint32_t min_sc = UINT32_MAX;
            for (int k = 0; k < cap_slots; ++k) {
                const auto& csl = stage_cache_slots[k];
                if (csl.off + lw.blob_bytes > exp_stage_cap) continue;
                uint32_t sc = (csl.layer < 0 || layers[csl.layer].in_vram[csl.exp])
                    ? 0u
                    : (h_exp_short[(size_t)csl.layer * NUM_EXPERTS + csl.exp] * 2u + (h_exp_hist[(size_t)csl.layer * NUM_EXPERTS + csl.exp] >> 3));
                if (sc < min_sc) {
                    min_sc = sc;
                    si = k;
                    if (min_sc == 0) break;
                }
            }
            if (si < 0 || min_sc >= cand_sc) break;
            auto& sl = stage_cache_slots[si];
            size_t promo_bsz = exp_blob_bytes(l, e);
            if (sl.off + promo_bsz > exp_stage_cap) continue;
            if (sl.layer >= 0) {
                stage_slot_of[sl.layer * NUM_EXPERTS + sl.exp] = -1;
                auto& olw = layers[sl.layer];
                bool uva_on_gpu = (use_lamq && gpu_cold_pct == 100);
                if (!uva_on_gpu && !olw.in_vram[sl.exp] && !olw.is_nvme[sl.exp]) {
                    olw.h_cold_host_ptrs[sl.exp] = h_exp_uva + (size_t)(olw.h_ptrs[sl.exp] - d_exp_uva_dev);
                }
                if (olw.d_exp_ptrs_gpu_only) {
                    olw.h_ptrs_gpu_only[sl.exp] = (olw.in_vram[sl.exp] || (uva_on_gpu && !olw.is_nvme[sl.exp])) ? olw.h_ptrs[sl.exp] : nullptr;
                }
                dirty[sl.layer] = true;
            }
            const uint8_t* hsrc = h_exp_uva + (size_t)(lw.h_ptrs[e] - d_exp_uva_dev);
            CUDA_CHECK(cudaMemcpyAsync(d_exp_stage + sl.off, hsrc, promo_bsz, cudaMemcpyHostToDevice, exp_copy_stream));
            sl.layer = l;
            sl.exp = e;
            stage_slot_of[l * NUM_EXPERTS + e] = si;
            lw.h_cold_host_ptrs[e] = nullptr;
            if (lw.d_exp_ptrs_gpu_only) {
                lw.h_ptrs_gpu_only[e] = d_exp_stage + sl.off;
            }
            dirty[l] = true;
            copied++;
        }
        stage_promo_q.clear();
        if (copied > 0) {
            CUDA_CHECK(cudaEventRecord(ev_stage_done, exp_copy_stream));
            CUDA_CHECK(cudaStreamWaitEvent(stream, ev_stage_done, 0));
            for (int l = 0; l < NUM_LAYERS; ++l) {
                if (!dirty[l] || !layers[l].d_exp_ptrs_gpu_only) continue;
                CUDA_CHECK(cudaMemcpyAsync(layers[l].d_exp_ptrs_gpu_only, layers[l].h_ptrs_gpu_only.data(),
                                           NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream));
            }
        }
    }

    // Wave 99: Per-layer CUDA Graph body helpers (100% identical kernels to eager decode/verify!)
    // Canonical single-source-of-truth layer execution helpers (called by BOTH eager path and CUDA Graph capture).
    void run_layer_hc_down_inj(const GMat& W, int B, bool exact_path, bool need_dense_q8) {
        if (exact_path && B <= std::max(max_verify_T, 64) && W.is_s8tc && (W.K & 127) == 0 && d_hc_part4 != nullptr) {
            int n_tiles = (W.N + 15) >> 4;
            if (B == 1) {
                #define CALL_HC_SK4_B1(GT) k_s8tc_packed_16r_sk4x8_part_b1<GT><<<dim3(n_tiles, 4), 256, 0, stream>>>(W.ptr, d_q8_8192, d_hc_part4, W.N, W.K)
                DISPATCH_S8TC_TYPE(W.gtype, CALL_HC_SK4_B1);
                #undef CALL_HC_SK4_B1
            } else {
                auto launch_sk4 = [&](auto bt_tag) {
                    constexpr int BT = decltype(bt_tag)::value;
                    int gz = (B + BT * 8 - 1) / (BT * 8);
                    #define CALL_HC_SK4(GT) k_s8tc_packed_16r_sk4x8_part<GT, BT><<<dim3(n_tiles, 4, gz), 256, 0, stream>>>(W.ptr, d_q8_8192, d_hc_part4, W.N, W.K, B)
                    DISPATCH_S8TC_TYPE(W.gtype, CALL_HC_SK4);
                    #undef CALL_HC_SK4
                };
                if      (B <= 8)  launch_sk4(std::integral_constant<int, 1>{});
                else if (B <= 16) launch_sk4(std::integral_constant<int, 2>{});
                else              launch_sk4(std::integral_constant<int, 4>{});
            }
            k_hc_down_silu_q8_inj_sk4<<<B, 256, 0, stream>>>(d_hc_part4, d_hc_down, d_q8_256, d_inj_w, B);
        } else {
            matmul_iq(W, d_normed, need_dense_q8 ? d_q8_8192 : nullptr, d_hc_down_inj_f32, B, true, false, exact_path);
            int in_stride = (!need_dense_q8 && W.is_s8tc && W.N == 260) ? 264 : W.N;
            k_hc_down_silu_q8_inj<<<B, 256, 0, stream>>>(d_hc_down_inj_f32, d_hc_down, need_dense_q8 ? d_q8_256 : nullptr, d_inj_w, in_stride);
        }
    }

    void run_layer_pre_canonical(
        int l, int B, bool is_verify, bool use_sparse,
        bool exact_path, bool need_dense_q8,
        const int* pos_ptr, int pos_imm, bool is_multi_slot,
        bool do_cpu_cold, bool mirror_on_main_stream,
        bool do_prof, double& pt0)
    {
        const auto& lw = layers[l];
        // Attention Hyper-Connection Input Mix
        run_layer_hc_down_inj(lw.ahc_down_inj, B, exact_path, need_dense_q8);
        if (gpu_sm_major >= 12 && B >= 512 && !need_dense_q8 && lw.ahc_up.is_s8tc && lw.ahc_up.N == HC_DIM && lw.ahc_up.K == 256) {
            int n_tiles = (lw.ahc_up.N + 15) >> 4;
            int total_w = n_tiles * (lw.ahc_up.K >> 5);
            #define CALL_DQ_HC(GT) k_dequant_s8tc_to_bf16<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(lw.ahc_up.ptr, d_pf_W_bf16, lw.ahc_up.N, lw.ahc_up.K, lw.ahc_up.N)
            DISPATCH_S8TC_TYPE(lw.ahc_up.gtype, CALL_DQ_HC);
            #undef CALL_DQ_HC
            k_hc_up_mix_finalize_bf16tc_pf<<<dim3((B + 63) / 64, 64), 128, 0, stream>>>(
                d_hc_down, d_pf_W_bf16, d_normed, d_mixed, nullptr, B);
        } else {
            matmul_iq(lw.ahc_up, d_hc_down, need_dense_q8 ? d_q8_256 : nullptr, d_hc_up, B, false, false, exact_path);
            k_hc_mix_finalize_q8<<<B, 256, 0, stream>>>(d_normed, d_hc_up, d_mixed, need_dense_q8 ? d_q8_2048 : nullptr);
        }

        // Capture DFlash2 target taps at layers {20, 24, 28, 32, 36}
        if (has_dflash && l >= 20 && l <= 36 && ((l - 20) % 4 == 0)) {
            k_df_capture_tap_iq<<<dim3(B, 8), 256, 0, stream>>>(d_mixed, d_df_taps, (l - 20) / 4);
        }

        // Attention / GDN Sub-Block
        if (l % 4 != 3) {
            int gi = l - (l >> 2);
            __nv_bfloat16* qkvz_buf = d_gdn_qkvz; // Wave 11: always use arena d_gdn_qkvz (commit replays from d_gdn_preconv!)
            float*         ba_buf   = is_verify ? d_gdn_ba_save[gi]   : d_gdn_ba_f32;
            matmul_iq(lw.gdn_qkvz, d_mixed, need_dense_q8 ? d_q8_2048 : nullptr, qkvz_buf, B, false, false, exact_path);
            matmul_iq(lw.gdn_ba,   d_mixed, need_dense_q8 ? d_q8_2048 : nullptr, ba_buf,   B, true,  false, exact_path);
            if (!is_verify && B >= 64 && d_wy_W != nullptr) {
                int n_ch  = (B + 63) / 64;
                int C_pad = n_ch * 64;
                k_pf_gdn_conv1d_save_halo_iq<<<dim3(64, n_ch + 1), 128, 0, stream>>>(
                    qkvz_buf, d_gdn_conv_state[gi], d_wy_halo, B, n_ch);
                if (gpu_sm_major >= 12) {
                    k_pf_gdn_conv1d_silu_par_v4_iq<<<dim3(16, n_ch), 128, 0, stream>>>(
                        qkvz_buf, lw.gdn_conv, d_wy_halo, d_gdn_conv_state[gi], B, n_ch);
                } else {
                    k_pf_gdn_conv1d_silu_par_iq<<<dim3(64, n_ch), 128, 0, stream>>>(
                        qkvz_buf, lw.gdn_conv, d_wy_halo, d_gdn_conv_state[gi], B, n_ch);
                }
                k_pf_gdn_wy_prep_iq<<<dim3(32, n_ch), 128, 0, stream>>>(
                    qkvz_buf, ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                    d_wy_W, d_wy_U, d_wy_Q, d_wy_K, d_wy_Mqk, d_wy_Glast, B, C_pad, n_ch);
                k_pf_gdn_wy_state_and_out_iq<<<dim3(32, 4), 256, 0, stream>>>(
                    d_wy_W, d_wy_U, d_wy_Q, d_wy_K, d_wy_Mqk, d_wy_Glast,
                    d_gdn_state[gi], d_gdn_state[gi], d_gdn_core, B, C_pad, n_ch);
            } else if (is_multi_slot) {
                k_gdn_conv1d_silu_batch_iq<<<dim3(64, B), 128, 0, stream>>>(
                    qkvz_buf, lw.gdn_conv, d_gdn_conv_state_all[gi], d_batch_slots);
                k_gdn_recurrence_batch_iq<<<dim3(32, 16, B), 128, 0, stream>>>(
                    qkvz_buf, ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                    d_gdn_state_all[gi], d_batch_slots, d_gdn_core);
            } else {
                k_gdn_conv1d_silu_fast_iq<<<64, 128, 0, stream>>>(
                    qkvz_buf, lw.gdn_conv, d_gdn_conv_state[gi],
                    is_verify ? d_gdn_preconv[gi] : nullptr, B, is_verify ? 0 : B);
                if (is_verify && B >= 64 && d_wy_W != nullptr) {
                    int n_ch  = (B + 63) / 64;
                    int C_pad = n_ch * 64;
                    k_pf_gdn_wy_prep_iq<<<dim3(32, n_ch), 128, 0, stream>>>(
                        qkvz_buf, ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                        d_wy_W, d_wy_U, d_wy_Q, d_wy_K, d_wy_Mqk, d_wy_Glast, B, C_pad, n_ch);
                    k_pf_gdn_wy_state_and_out_iq<<<dim3(32, 4), 256, 0, stream>>>(
                        d_wy_W, d_wy_U, d_wy_Q, d_wy_K, d_wy_Mqk, d_wy_Glast,
                        d_gdn_state[gi], nullptr, d_gdn_core, B, C_pad, n_ch);
                } else {
                    k_gdn_recurrence_iq<<<dim3(32, 16), 128, 0, stream>>>(
                        qkvz_buf, ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                        d_gdn_state[gi], is_verify ? nullptr : d_gdn_state[gi], nullptr,
                        d_gdn_core, B);
                }
            }
            if (gpu_sm_major >= 12 && !need_dense_q8 && B >= 64) {
                k_gdn_norm_gate_bf16_pf<<<dim3(B, 8), 128, 0, stream>>>(d_gdn_core, qkvz_buf, lw.gdn_norm);
            } else {
                k_gdn_norm_gate_q8<<<dim3(B, 32), 128, 0, stream>>>(d_gdn_core, qkvz_buf, lw.gdn_norm, need_dense_q8 ? d_q8_4096 : nullptr);
            }
            matmul_iq(lw.gdn_out, d_gdn_core, need_dense_q8 ? d_q8_4096 : nullptr, d_block_out, B, false, false, exact_path);
        } else {
            int qi = l >> 2;
            matmul_iq(lw.attn_q,      d_mixed, need_dense_q8 ? d_q8_2048 : nullptr, d_q_raw, B, false, false, exact_path);
            if (exact_path && B <= 128 && lw.attn_k.is_s8tc && lw.attn_v.is_s8tc &&
                lw.attn_k.gtype == lw.attn_v.gtype && lw.attn_k.N == lw.attn_v.N && lw.attn_k.K == lw.attn_v.K &&
                need_dense_q8 && d_q8_2048 != nullptr) {
                int kv_dual_g = ((lw.attn_k.N + 15) / 16) * 2;
                if (B == 1) {
                    #define CALL_KV_DUAL_B1(GT) k_s8tc_packed_dual_16r_sk4_b1<GT><<<kv_dual_g, 128, 0, stream>>>(lw.attn_k.ptr, lw.attn_v.ptr, d_q8_2048, d_k_raw, d_v_raw, lw.attn_k.N, lw.attn_k.K)
                    switch (lw.attn_k.gtype) {
                        case GGML_TYPE_Q8_0:   CALL_KV_DUAL_B1(GGML_TYPE_Q8_0); break;
                        case GGML_TYPE_IQ4_XS: CALL_KV_DUAL_B1(GGML_TYPE_IQ4_XS); break;
                        case GGML_TYPE_Q4_0:   CALL_KV_DUAL_B1(GGML_TYPE_Q4_0); break;
                        case GGML_TYPE_Q4_K:   CALL_KV_DUAL_B1(GGML_TYPE_Q4_K); break;
                        case GGML_TYPE_Q5_K:   CALL_KV_DUAL_B1(GGML_TYPE_Q5_K); break;
                        case GGML_TYPE_Q6_K:   CALL_KV_DUAL_B1(GGML_TYPE_Q6_K); break;
                        default:
                            matmul_iq(lw.attn_k, d_mixed, d_q8_2048, d_k_raw, B, false, false, exact_path);
                            matmul_iq(lw.attn_v, d_mixed, d_q8_2048, d_v_raw, B, false, false, exact_path);
                            break;
                    }
                    #undef CALL_KV_DUAL_B1
                } else {
                    int gy = (B + 31) / 32;
                    constexpr int BT = 4;
                    #define CALL_KV_DUAL(GT) k_s8tc_packed_dual_16r_sk4<GT, BT><<<dim3(kv_dual_g, gy), 128, 0, stream>>>(lw.attn_k.ptr, lw.attn_v.ptr, d_q8_2048, d_k_raw, d_v_raw, lw.attn_k.N, lw.attn_k.K, B)
                    switch (lw.attn_k.gtype) {
                        case GGML_TYPE_Q8_0:   CALL_KV_DUAL(GGML_TYPE_Q8_0); break;
                        case GGML_TYPE_IQ4_XS: CALL_KV_DUAL(GGML_TYPE_IQ4_XS); break;
                        case GGML_TYPE_Q4_0:   CALL_KV_DUAL(GGML_TYPE_Q4_0); break;
                        case GGML_TYPE_Q4_K:   CALL_KV_DUAL(GGML_TYPE_Q4_K); break;
                        case GGML_TYPE_Q5_K:   CALL_KV_DUAL(GGML_TYPE_Q5_K); break;
                        case GGML_TYPE_Q6_K:   CALL_KV_DUAL(GGML_TYPE_Q6_K); break;
                        default:
                            matmul_iq(lw.attn_k, d_mixed, d_q8_2048, d_k_raw, B, false, false, exact_path);
                            matmul_iq(lw.attn_v, d_mixed, d_q8_2048, d_v_raw, B, false, false, exact_path);
                            break;
                    }
                    #undef CALL_KV_DUAL
                }
            } else {
                matmul_iq(lw.attn_k,      d_mixed, need_dense_q8 ? d_q8_2048 : nullptr, d_k_raw, B, false, false, exact_path);
                matmul_iq(lw.attn_v,      d_mixed, need_dense_q8 ? d_q8_2048 : nullptr, d_v_raw, B, false, false, exact_path);
            }
            matmul_iq(lw.attn_idx_qk, d_mixed, need_dense_q8 ? d_q8_2048 : nullptr, d_idx_qk, B, false, false, exact_path);

            const int* kv_pt_arg = nullptr;
            int kv_pt_stride = 0;
            const int* kv_pt_slots = nullptr;
            if (d_kv_page_table != nullptr) {
                if (is_multi_slot) {
                    kv_pt_arg = d_kv_page_table;
                    kv_pt_stride = kv_num_pages;
                    kv_pt_slots = d_batch_slots;
                } else if (cur_paged_slot >= 0) {
                    kv_pt_arg = d_kv_page_table + (size_t)cur_paged_slot * kv_num_pages;
                    kv_pt_stride = kv_num_pages;
                    kv_pt_slots = nullptr;
                }
            }
            void* const* k_ptrs_arg  = (d_kv_page_table != nullptr) ? d_k_page_ptrs[qi]  : nullptr;
            void* const* v_ptrs_arg  = (d_kv_page_table != nullptr) ? d_v_page_ptrs[qi]  : nullptr;
            half* const* ks_ptrs_arg = (d_kv_page_table != nullptr) ? d_ks_page_ptrs[qi] : nullptr;
            half* const* vs_ptrs_arg = (d_kv_page_table != nullptr) ? d_vs_page_ptrs[qi] : nullptr;
            k_qsa_qkv_rope_store_kv_iq<<<dim3(B, 25), 256, 0, stream>>>(
                d_q_raw, d_k_raw, d_v_raw, d_idx_qk,
                lw.attn_q_norm, lw.attn_k_norm, lw.attn_idx_qn, lw.attn_idx_kn,
                d_idx_tail[qi], d_q_rot, d_q_gate, d_idx_q_s8, d_idx_q_sc,
                d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi],
                d_idx_k_grp[qi], d_idx_k_sc[qi],
                is_verify ? d_idx_raw_save[qi] : nullptr,
                pos_ptr, pos_imm, kv_mode,
                is_multi_slot ? d_batch_pos : nullptr,
                is_multi_slot ? d_batch_kv_base : nullptr,
                is_multi_slot ? 0 : cur_kv_base,
                kv_pt_arg, kv_pt_stride, kv_pt_slots,
                k_ptrs_arg, v_ptrs_arg, ks_ptrs_arg, vs_ptrs_arg);
            if (!is_verify && !is_multi_slot && cur_kv_base == 0 && kv_pt_arg == nullptr) {
                k_qsa_idx_tail_commit<<<1, 128, 0, stream>>>(
                    d_idx_tail[qi], d_idx_qk, 640, 512, pos_ptr, pos_imm, B);
            }

            const int* topk_arg = nullptr;
            if (use_sparse) {
                if (B == 1) {
                    k_qsa_idx_score_s8tc<1><<<256, 128, 0, stream>>>(
                        d_idx_q_s8, d_idx_q_sc, d_idx_k_grp[qi], d_idx_k_sc[qi],
                        d_qsa_scores, pos_ptr, pos_imm, max_groups, 1);
                    k_qsa_topk_512grp_iq<<<1, 512, 0, stream>>>(d_qsa_scores, d_qsa_topk, pos_ptr, pos_imm, max_groups);
                } else if (B <= 8) {
                    k_qsa_idx_score_s8tc<8><<<256, 128, 0, stream>>>(
                        d_idx_q_s8, d_idx_q_sc, d_idx_k_grp[qi], d_idx_k_sc[qi],
                        d_qsa_scores, pos_ptr, pos_imm, max_groups, B);
                    k_qsa_topk_512grp_iq<<<B, 512, 0, stream>>>(d_qsa_scores, d_qsa_topk, pos_ptr, pos_imm, max_groups);
                } else if (idx_batch >= 64) {
                    for (int q0 = 0; q0 < B; q0 += 64) {
                        int qb = std::min(64, B - q0);
                        k_qsa_idx_score_s8tc_b64<<<256, 256, 0, stream>>>(
                            d_idx_q_s8 + (size_t)q0 * 512, d_idx_q_sc + (size_t)q0 * 4,
                            d_idx_k_grp[qi], d_idx_k_sc[qi],
                            d_qsa_scores, pos_ptr, pos_imm + q0, max_groups, qb);
                        k_qsa_topk_512grp_iq<<<qb, 512, 0, stream>>>(
                            d_qsa_scores, d_qsa_topk + (size_t)q0 * 512, pos_ptr, pos_imm + q0, max_groups);
                    }
                } else {
                    for (int q0 = 0; q0 < B; q0 += 16) {
                        int qb = std::min(16, B - q0);
                        k_qsa_idx_score_s8tc<16><<<256, 128, 0, stream>>>(
                            d_idx_q_s8 + (size_t)q0 * 512, d_idx_q_sc + (size_t)q0 * 4,
                            d_idx_k_grp[qi], d_idx_k_sc[qi],
                            d_qsa_scores, pos_ptr, pos_imm + q0, max_groups, qb);
                        k_qsa_topk_512grp_iq<<<qb, 512, 0, stream>>>(
                            d_qsa_scores, d_qsa_topk + (size_t)q0 * 512, pos_ptr, pos_imm + q0, max_groups);
                    }
                }
                topk_arg = d_qsa_topk;
            }
            double tqsa_mid = 0.0;
            if (do_prof && profile_layers >= 2) { CUDA_CHECK(cudaStreamSynchronize(stream)); tqsa_mid = now_sec(); prof_qsa_idx_ms += (tqsa_mid - pt0) * 1e3; }

            static const bool qsa_verify_f16tc = (std::getenv("QWEN4_QSA_VERIFY_F16TC") && atoi(std::getenv("QWEN4_QSA_VERIFY_F16TC")) != 0);
            bool use_f16tc_gqa = ((!is_verify || qsa_verify_f16tc) && B >= 8 && !is_multi_slot && (cur_kv_base == 0 || (kv_pt_arg != nullptr && kv_pool.host_pages() == 0)));
            int n_splits = use_f16tc_gqa ? ((B >= 32) ? 1 : ((B >= 16) ? 2 : 4)) : ((is_verify || B == 1) ? 16 : 1);
            bool can_stage_kv = (use_kv_stage && kv_in_uva && kv_mode == 2 && d_kv_stage_k != nullptr &&
                                 !is_multi_slot && cur_kv_base == 0 && kv_pt_arg == nullptr && B >= (use_sparse ? 4 : 2));
            if (can_stage_kv) {
                const uint8_t* src_k = reinterpret_cast<const uint8_t*>(d_k_cache[qi]);
                const uint8_t* src_v = reinterpret_cast<const uint8_t*>(d_v_cache[qi]);
                if (!use_sparse) {
                    k_qsa_stage_contig_kv_int4_iq<<<80, 256, 0, stream>>>(
                        src_k, src_v, d_k_scales[qi], d_v_scales[qi],
                        d_kv_stage_k, d_kv_stage_v, d_kv_stage_ks, d_kv_stage_vs,
                        pos_ptr, pos_imm, B, kv_stage_max_groups * 4);
                    if (use_f16tc_gqa) {
                        k_qsa_gqa8_f16tc_iq<2><<<dim3(B, 2, n_splits), 128, 0, stream>>>(
                            d_q_rot, d_kv_stage_k, d_kv_stage_v, d_kv_stage_ks, d_kv_stage_vs, nullptr,
                            d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, nullptr);
                    } else {
                        k_qsa_splitkv_gqa8_iq<2><<<dim3(B, 2, n_splits), 256, 0, stream>>>(
                            d_q_rot, d_kv_stage_k, d_kv_stage_v, d_kv_stage_ks, d_kv_stage_vs, nullptr,
                            d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits,
                            nullptr, nullptr, 0, nullptr, 0, nullptr,
                            nullptr, nullptr, nullptr, nullptr,
                            nullptr, nullptr, nullptr, nullptr);
                    }
                } else {
                    int qt = (B <= kv_stage_max_qt) ? B : kv_stage_max_qt;
                    for (int q0 = 0; q0 < B; q0 += qt) {
                        int qb = std::min(qt, B - q0);
                        const int* tile_pos_ptr = pos_ptr;
                        if (pos_ptr != nullptr && q0 > 0) {
                            k_qsa_tile_pos_offset<<<1, 1, 0, stream>>>(pos_ptr, q0, d_kv_stage_num_u + 1);
                            tile_pos_ptr = d_kv_stage_num_u + 1;
                        }
                        k_qsa_union_mark_iq<<<qb, 256, 0, stream>>>(
                            d_qsa_topk + (size_t)q0 * 512, d_kv_stage_gmap, d_kv_stage_glist, d_kv_stage_num_u,
                            tile_pos_ptr, pos_imm + q0, max_groups);
                        k_qsa_union_remap_iq<<<qb, 256, 0, stream>>>(
                            d_qsa_topk + (size_t)q0 * 512, d_kv_stage_gmap, d_kv_stage_topk,
                            tile_pos_ptr, pos_imm + q0, max_groups);
                        k_qsa_gather_kv_int4_iq<<<80, 256, 0, stream>>>(
                            src_k, src_v, d_k_scales[qi], d_v_scales[qi],
                            d_kv_stage_k, d_kv_stage_v, d_kv_stage_ks, d_kv_stage_vs,
                            d_kv_stage_glist, d_kv_stage_num_u);
                        if (use_f16tc_gqa) {
                            k_qsa_gqa8_f16tc_iq<2><<<dim3(qb, 2, n_splits), 128, 0, stream>>>(
                                d_q_rot + (size_t)q0 * 16 * 256,
                                d_kv_stage_k, d_kv_stage_v, d_kv_stage_ks, d_kv_stage_vs, d_kv_stage_topk,
                                d_part_O + (size_t)q0 * 16 * n_splits * 256,
                                d_part_m + (size_t)q0 * 16 * n_splits,
                                d_part_l + (size_t)q0 * 16 * n_splits,
                                tile_pos_ptr, pos_imm + q0, n_splits, nullptr,
                                d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi]);
                        } else {
                            k_qsa_splitkv_gqa8_iq<2><<<dim3(qb, 2, n_splits), 256, 0, stream>>>(
                                d_q_rot + (size_t)q0 * 16 * 256,
                                d_kv_stage_k, d_kv_stage_v, d_kv_stage_ks, d_kv_stage_vs, d_kv_stage_topk,
                                d_part_O + (size_t)q0 * 16 * n_splits * 256,
                                d_part_m + (size_t)q0 * 16 * n_splits,
                                d_part_l + (size_t)q0 * 16 * n_splits,
                                tile_pos_ptr, pos_imm + q0, n_splits,
                                nullptr, nullptr, 0, nullptr, 0, nullptr,
                                d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi],
                                nullptr, nullptr, nullptr, nullptr);
                        }
                        k_qsa_union_clear_iq<<<1, 256, 0, stream>>>(
                            d_kv_stage_gmap, d_kv_stage_glist, d_kv_stage_num_u);
                    }
                }
            } else if (use_f16tc_gqa) {
                if (kv_mode == 0) {
                    k_qsa_gqa8_f16tc_iq<0><<<dim3(B, 2, n_splits), 128, 0, stream>>>(
                        d_q_rot, d_k_cache[qi], d_v_cache[qi], nullptr, nullptr, topk_arg,
                        d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, kv_pt_arg);
                } else if (kv_mode == 1) {
                    if (gpu_sm_major >= 12 && !is_verify && !use_sparse && topk_arg == nullptr && n_splits == 1 && B >= 64) {
                        k_qsa_gqa8_f16tc_qt_iq<1, 4><<<dim3((B + 3) / 4, 2, 1), 128, 0, stream>>>(
                            d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi],
                            d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, B, kv_pt_arg);
                    } else {
                        k_qsa_gqa8_f16tc_iq<1><<<dim3(B, 2, n_splits), 128, 0, stream>>>(
                            d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                            d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, kv_pt_arg);
                    }
                } else {
                    k_qsa_gqa8_f16tc_iq<2><<<dim3(B, 2, n_splits), 128, 0, stream>>>(
                        d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                        d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, kv_pt_arg);
                }
            } else {
                if (kv_mode == 0) {
                    k_qsa_splitkv_gqa8_iq<0><<<dim3(B, 2, n_splits), 256, 0, stream>>>(
                        d_q_rot, d_k_cache[qi], d_v_cache[qi], nullptr, nullptr, topk_arg,
                        d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits,
                        is_multi_slot ? d_batch_pos : nullptr,
                        is_multi_slot ? d_batch_kv_base : nullptr,
                        is_multi_slot ? 0 : cur_kv_base,
                        kv_pt_arg, kv_pt_stride, kv_pt_slots,
                        nullptr, nullptr, nullptr, nullptr,
                        k_ptrs_arg, v_ptrs_arg, nullptr, nullptr);
                } else if (kv_mode == 1) {
                    k_qsa_splitkv_gqa8_iq<1><<<dim3(B, 2, n_splits), 256, 0, stream>>>(
                        d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                        d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits,
                        is_multi_slot ? d_batch_pos : nullptr,
                        is_multi_slot ? d_batch_kv_base : nullptr,
                        is_multi_slot ? 0 : cur_kv_base,
                        kv_pt_arg, kv_pt_stride, kv_pt_slots,
                        nullptr, nullptr, nullptr, nullptr,
                        k_ptrs_arg, v_ptrs_arg, ks_ptrs_arg, vs_ptrs_arg);
                } else {
                    k_qsa_splitkv_gqa8_iq<2><<<dim3(B, 2, n_splits), 256, 0, stream>>>(
                        d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                        d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits,
                        is_multi_slot ? d_batch_pos : nullptr,
                        is_multi_slot ? d_batch_kv_base : nullptr,
                        is_multi_slot ? 0 : cur_kv_base,
                        kv_pt_arg, kv_pt_stride, kv_pt_slots,
                        nullptr, nullptr, nullptr, nullptr,
                        k_ptrs_arg, v_ptrs_arg, ks_ptrs_arg, vs_ptrs_arg);
                }
            }
            k_qsa_splitkv_stage2_gate_q8<<<dim3(B, 16), 256, 0, stream>>>(
                d_part_O, d_part_m, d_part_l, d_q_gate, d_attn_out, need_dense_q8 ? d_q8_4096 : nullptr, n_splits);
            matmul_iq(lw.attn_o, d_attn_out, need_dense_q8 ? d_q8_4096 : nullptr, d_block_out, B, false, false, exact_path);
            if (do_prof && profile_layers >= 2) { CUDA_CHECK(cudaStreamSynchronize(stream)); prof_qsa_attn_ms += (now_sec() - tqsa_mid) * 1e3; }
        }

        // Attn HC Combine + Next FFN HC Norm + Inline Q8_1
        if (gpu_sm_major >= 12 && B >= 64 && !need_dense_q8) {
            k_hc_combine_norm_bf16_pf<<<B, 256, 0, stream>>>(
                d_hyper, d_block_out, d_inj_w, lw.mhc_norm, d_normed);
        } else {
            k_hc_combine_cvec_norm_q8<<<dim3(B, 4), 256, 0, stream>>>(
                d_hyper, d_block_out, nullptr, nullptr, nullptr, d_inj_w,
                nullptr, 0.0f, lw.mhc_norm, d_normed, need_dense_q8 ? d_q8_8192 : nullptr);
        }

        // FFN Hyper-Connection Input Mix (emit d_q8_2048 only when needed; skip on B>64 LAMQ prefill!)
        run_layer_hc_down_inj(lw.mhc_down_inj, B, exact_path, need_dense_q8);
        if (gpu_sm_major >= 12 && B >= 512 && !need_dense_q8 && lw.mhc_up.is_s8tc && lw.mhc_up.N == HC_DIM && lw.mhc_up.K == 256) {
            int n_tiles = (lw.mhc_up.N + 15) >> 4;
            int total_w = n_tiles * (lw.mhc_up.K >> 5);
            #define CALL_DQ_HC(GT) k_dequant_s8tc_to_bf16<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(lw.mhc_up.ptr, d_pf_W_bf16, lw.mhc_up.N, lw.mhc_up.K, lw.mhc_up.N)
            DISPATCH_S8TC_TYPE(lw.mhc_up.gtype, CALL_DQ_HC);
            #undef CALL_DQ_HC
            k_hc_up_mix_finalize_bf16tc_pf<<<dim3((B + 63) / 64, 64), 128, 0, stream>>>(
                d_hc_down, d_pf_W_bf16, d_normed, d_mixed, !use_lamq ? d_q8_2048 : nullptr, B);
        } else {
            matmul_iq(lw.mhc_up, d_hc_down, need_dense_q8 ? d_q8_256 : nullptr, d_hc_up, B, false, false, exact_path);
            k_hc_mix_finalize_q8<<<B, 256, 0, stream>>>(d_normed, d_hc_up, d_mixed, (need_dense_q8 || !use_lamq) ? d_q8_2048 : nullptr);
        }
        if (do_prof) { CUDA_CHECK(cudaStreamSynchronize(stream)); double t = now_sec(); prof_attn_ms += (t - pt0) * 1e3; pt0 = t; }

        // MoE Router BEFORE Shared Expert so cold D2H overlaps Shared Expert
        matmul_iq(lw.moe_router, d_mixed, d_q8_2048, d_router_logits, B, true, false, exact_path);
        k_router_topk8_1bar_iq<<<B, 256, 0, stream>>>(d_router_logits, d_topk_ids, d_topk_w);
        if (d_exp_hist != nullptr && !is_verify) {
            launch_acc_exp_hist(l, B);
        }
        if (do_cpu_cold) {
            if (mirror_on_main_stream) {
                k_mirror_cold_d2h<<<B, 256, 0, stream>>>(d_q8_2048, d_topk_ids, d_topk_w, d_cold_x_q8, d_cold_topk_ids, d_cold_topk_w);
                // LAMQ runs 100% on GPU (VRAM + Stage + DDR5 UVA + GPU-mapped NVMe cache)
            } else {
                CUDA_CHECK(cudaEventRecord(ev_stage_done, stream));
                CUDA_CHECK(cudaStreamWaitEvent(exp_copy_stream, ev_stage_done, 0));
                if (use_lamq) {
                    // Wave 10: LAMQ only needs topk_ids on host for Tier-4 NVMe prefetch — avoid OOB mirror into 16-tok h_cold_x_q8/w & save 92 MiB/chunk D2H!
                    CUDA_CHECK(cudaMemcpyAsync(h_cold_topk_ids, d_topk_ids, (size_t)B * 8 * sizeof(int), cudaMemcpyDeviceToHost, exp_copy_stream));
                } else {
                    k_mirror_cold_d2h<<<B, 256, 0, exp_copy_stream>>>(d_q8_2048, d_topk_ids, d_topk_w, d_cold_x_q8, d_cold_topk_ids, d_cold_topk_w);
                }
            }
        }
        if (do_prof) { CUDA_CHECK(cudaStreamSynchronize(stream)); double t = now_sec(); prof_router_ms += (t - pt0) * 1e3; pt0 = t; }
    }

    void run_layer_shared_expert_canonical(
        int l, int B, bool exact_path, bool need_dense_q8, bool include_lamq_pre = true)
    {
        const auto& lw = layers[l];
        // Shared Expert (Q8_0) + Shared Gate (F32)
        k_sh_gate_dot_f32<<<B, 256, 0, stream>>>(lw.moe_sh_gate, d_mixed, d_sh_gate_f32);
        if (exact_path && lw.moe_sh_g.is_s8tc && lw.moe_sh_u.is_s8tc
            && lw.moe_sh_g.gtype == lw.moe_sh_u.gtype && lw.moe_sh_g.N == lw.moe_sh_u.N && lw.moe_sh_g.K == lw.moe_sh_u.K) {
            int dual_g = 2 * ((lw.moe_sh_g.N + 15) >> 4);
            if (B == 1) {
                #define CALL_SH_DUAL_B1(GT) k_s8tc_packed_dual_16r_sk4_b1<GT><<<dual_g, 128, 0, stream>>>(lw.moe_sh_g.ptr, lw.moe_sh_u.ptr, d_q8_2048, d_sh_g, d_sh_u, lw.moe_sh_g.N, lw.moe_sh_g.K)
                DISPATCH_S8TC_TYPE(lw.moe_sh_g.gtype, CALL_SH_DUAL_B1);
                #undef CALL_SH_DUAL_B1
            } else {
                auto launch_sh_dual = [&](auto bt_tag) {
                    constexpr int BT = decltype(bt_tag)::value;
                    int gy = (B + BT * 8 - 1) / (BT * 8);
                    #define CALL_SH_DUAL(GT) k_s8tc_packed_dual_16r_sk4<GT, BT><<<dim3(dual_g, gy), 128, 0, stream>>>(lw.moe_sh_g.ptr, lw.moe_sh_u.ptr, d_q8_2048, d_sh_g, d_sh_u, lw.moe_sh_g.N, lw.moe_sh_g.K, B)
                    DISPATCH_S8TC_TYPE(lw.moe_sh_g.gtype, CALL_SH_DUAL);
                    #undef CALL_SH_DUAL
                };
                if      (B <= 8)  launch_sh_dual(std::integral_constant<int, 1>{});
                else if (B <= 16) launch_sh_dual(std::integral_constant<int, 2>{});
                else              launch_sh_dual(std::integral_constant<int, 4>{});
            }
        } else {
            matmul_iq(lw.moe_sh_g, d_mixed, d_q8_2048, d_sh_g, B, false, false, exact_path);
            matmul_iq(lw.moe_sh_u, d_mixed, d_q8_2048, d_sh_u, B, false, false, exact_path);
        }
        k_swiglu_512_to_q8<<<dim3(B, 16), 32, 0, stream>>>(d_sh_g, d_sh_u, d_sh_act, need_dense_q8 ? d_q8_512 : nullptr);
        matmul_iq(lw.moe_sh_d, d_sh_act, need_dense_q8 ? d_q8_512 : nullptr, d_sh_out, B, false, false, exact_path);

        if (include_lamq_pre && use_lamq && B <= LAMQ_CHUNK_B) {
            k_lamq_rht_in_2048_rev<<<B, 256, 0, stream>>>(
                d_mixed, d_lamq_gu_s_in + (size_t)l * HIDDEN_SIZE, d_lamq_xr_gu, B);
            if (B > 1) {
                k_lamq_group_slots<<<1, 256, 0, stream>>>(
                    d_topk_ids, B * 8, d_lamq_grp_eids, d_lamq_grp_counts, d_lamq_grp_slots, d_lamq_num_groups);
            }
        }
    }

    void run_layer_routed_moe_canonical(
        int l, int B, bool exact_path, bool need_dense_q8,
        bool do_cpu_cold, bool stage_this_layer, bool& stage_busy, bool lamq_pre_done = false,
        const uint8_t** override_ptrs = nullptr)
    {
        const auto& lw = layers[l];
        // MoE Routed Experts (GPU Hot + concurrent 8-core AVX2 CPU Cold)
        const uint8_t** dec_ptrs = do_cpu_cold ? lw.d_exp_ptrs_gpu_only : lw.d_exp_ptrs;
        if (use_lamq) {
            const uint8_t** active_ptrs = override_ptrs ? override_ptrs : dec_ptrs;
            if (stage_this_layer) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, ev_stage_done, 0));
                active_ptrs = lw.d_exp_ptrs_staged;
            }
            for (int t0 = 0; t0 < B; t0 += LAMQ_CHUNK_B) {
                int cb = std::min(LAMQ_CHUNK_B, B - t0);
                // When override_ptrs is set (Pass 2 NVMe-miss overlap), place gu_y in the unused upper tail
                // of d_moe_part8 so it never aliases Pass 1's hit outputs in d_moe_part8[0..cb*8*2048)!
                float* gu_y_buf = (override_ptrs != nullptr) ? (d_moe_part8 + (size_t)cb * 8 * HIDDEN_SIZE) : d_lamq_gu_y;
                if (!(lamq_pre_done && t0 == 0 && B <= LAMQ_CHUNK_B)) {
                    k_lamq_rht_in_2048_rev<<<cb, 256, 0, stream>>>(
                        d_mixed + (size_t)t0 * HIDDEN_SIZE,
                        d_lamq_gu_s_in + (size_t)l * HIDDEN_SIZE,
                        d_lamq_xr_gu, cb);
                }
                if (cb == 1) {
                    k_moe_gu_lamq_sm86<<<dim3(1024 / 32, 8), 256, 0, stream>>>(
                        d_lamq_xr_gu, d_topk_ids + t0 * 8, active_ptrs,
                        d_lamq_lut3, d_lamq_lut4, gu_y_buf, 1);
                    k_moe_lamq_mid_rht<<<8, 256, 0, stream>>>(
                        gu_y_buf, d_topk_ids + t0 * 8, active_ptrs,
                        d_lamq_xr_dn, 1);
                    k_moe_dn_lamq_sm86<<<dim3(2048 / 32, 8), 256, 0, stream>>>(
                        d_lamq_xr_dn, d_topk_ids + t0 * 8, active_ptrs,
                        d_lamq_lut3, d_lamq_lut4, d_lamq_dn_y, 1);
                } else {
                    const int max_g = (cb <= 128) ? std::min(256, cb * 8) : std::min(512, 256 + (cb * 8) / 128);
                    if (!(lamq_pre_done && t0 == 0 && B <= LAMQ_CHUNK_B)) {
                        k_lamq_group_slots<<<1, 256, 0, stream>>>(
                            d_topk_ids + t0 * 8, cb * 8,
                            d_lamq_grp_eids, d_lamq_grp_counts, d_lamq_grp_slots, d_lamq_num_groups);
                    }
                    if (cb > 64) {
                        k_moe_lamq_tf32_coal_sm86<1024, 2048, true, 16><<<dim3(1024 / 64, max_g), 128, 0, stream>>>(
                            d_lamq_xr_gu, d_lamq_grp_eids, d_lamq_grp_counts, d_lamq_grp_slots, d_lamq_num_groups,
                            active_ptrs, d_lamq_lut3, d_lamq_lut4, gu_y_buf);
                        k_moe_lamq_mid_rht<<<cb * 8, 256, 0, stream>>>(
                            gu_y_buf, d_topk_ids + t0 * 8, active_ptrs,
                            d_lamq_xr_dn, cb);
                        k_moe_lamq_tf32_coal_sm86<2048, 512, false, 16><<<dim3(2048 / 64, max_g), 128, 0, stream>>>(
                            d_lamq_xr_dn, d_lamq_grp_eids, d_lamq_grp_counts, d_lamq_grp_slots, d_lamq_num_groups,
                            active_ptrs, d_lamq_lut3, d_lamq_lut4, d_lamq_dn_y);
                    } else if (cb >= 16) {
                        k_moe_lamq_tf32_coal_sm86<1024, 2048, true, 8><<<dim3(1024 / 64, max_g), 128, 0, stream>>>(
                            d_lamq_xr_gu, d_lamq_grp_eids, d_lamq_grp_counts, d_lamq_grp_slots, d_lamq_num_groups,
                            active_ptrs, d_lamq_lut3, d_lamq_lut4, gu_y_buf);
                        k_moe_lamq_mid_rht<<<cb * 8, 256, 0, stream>>>(
                            gu_y_buf, d_topk_ids + t0 * 8, active_ptrs,
                            d_lamq_xr_dn, cb);
                        k_moe_lamq_tf32_coal_sm86<2048, 512, false, 8><<<dim3(2048 / 64, max_g), 128, 0, stream>>>(
                            d_lamq_xr_dn, d_lamq_grp_eids, d_lamq_grp_counts, d_lamq_grp_slots, d_lamq_num_groups,
                            active_ptrs, d_lamq_lut3, d_lamq_lut4, d_lamq_dn_y);
                    } else {
                        k_moe_gu_lamq_grouped_sm86<<<dim3(1024 / 32, max_g), 256, 0, stream>>>(
                            d_lamq_xr_gu, d_lamq_grp_eids, d_lamq_grp_counts, d_lamq_grp_slots, d_lamq_num_groups,
                            active_ptrs, d_lamq_lut3, d_lamq_lut4, gu_y_buf);
                        k_moe_lamq_mid_rht<<<cb * 8, 256, 0, stream>>>(
                            gu_y_buf, d_topk_ids + t0 * 8, active_ptrs,
                            d_lamq_xr_dn, cb);
                        k_moe_dn_lamq_grouped_sm86<<<dim3(2048 / 32, max_g), 256, 0, stream>>>(
                            d_lamq_xr_dn, d_lamq_grp_eids, d_lamq_grp_counts, d_lamq_grp_slots, d_lamq_num_groups,
                            active_ptrs, d_lamq_lut3, d_lamq_lut4, d_lamq_dn_y);
                    }
                }
                k_moe_lamq_dn_out_rht<<<cb * 8, 256, 0, stream>>>(
                    d_lamq_dn_y, d_topk_ids + t0 * 8, d_topk_w + t0 * 8, active_ptrs,
                    d_moe_part8 + (size_t)t0 * 8 * HIDDEN_SIZE, cb);
            }
            if (stage_this_layer) {
                CUDA_CHECK(cudaEventRecord(ev_moe_done, stream));
                stage_busy = true;
            }
        } else if (B == 1) {
            #define CALL_MOE_GU_T1(GT) k_moe_gu_silu_q8_t1<GT><<<dim3(8, 16), 256, 0, stream>>>(dec_ptrs, d_topk_ids, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
            DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_T1);
            #undef CALL_MOE_GU_T1
            #define CALL_MOE_DN_T1(GT) k_moe_down_t1<GT><<<dim3(8, 256), 128, 0, stream>>>(dec_ptrs, d_topk_ids, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
            DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_T1);
            #undef CALL_MOE_DN_T1
        } else {
            bool use_wl = (!exact_path);
            k_moe_group_tokens_wl<<<1, 256, 0, stream>>>(
                d_topk_ids, B, d_exp_cnt, d_exp_off, d_act_exp, d_n_act, d_sorted_tok, d_sorted_slot,
                use_wl ? d_tile_exp : nullptr, use_wl ? d_tile_start : nullptr,
                use_wl ? d_tile_cnt : nullptr, use_wl ? d_n_tiles : nullptr);
            int max_exp_grid = std::min(256, B * 8);
            if (exact_path) {
                const uint8_t** exact_ptrs = dec_ptrs;
                if (stage_this_layer) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream, ev_stage_done, 0));
                    exact_ptrs = lw.d_exp_ptrs_staged;
                }
                if (B <= 16) {
                    #define CALL_MOE_GU_GRP(GT) k_moe_gu_silu_q8_grouped_v2<GT><<<dim3(max_exp_grid, 16), 256, 0, stream>>>(exact_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                    DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_GRP);
                    #undef CALL_MOE_GU_GRP
                } else {
                    #define CALL_MOE_GU_PF8(GT) k_moe_gu_silu_q8_pf<GT><<<dim3(max_exp_grid, 16), 256, 0, stream>>>(exact_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                    DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_PF8);
                    #undef CALL_MOE_GU_PF8
                }
                #define CALL_MOE_DN_GRP(GT) do { \
                    constexpr int RPHW = 2; \
                    k_moe_down_grouped_mr<GT, RPHW><<<dim3(max_exp_grid, HIDDEN_SIZE / (8 * RPHW)), 128, 0, stream>>>(exact_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off); \
                } while (0)
                DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_GRP);
                #undef CALL_MOE_DN_GRP
                if (stage_this_layer) {
                    CUDA_CHECK(cudaEventRecord(ev_moe_done, stream));
                    stage_busy = true;
                }
            } else {
                const uint8_t** pf_ptrs = lw.d_exp_ptrs;
                if (stage_this_layer) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream, ev_stage_done, 0));
                    pf_ptrs = lw.d_exp_ptrs_staged;
                }
                int wl_grid = (B <= 1024) ? 384 : 512;
                if (gtype_supports_moe_s8tc(lw.gu_type)) {
                    #define CALL_MOE_GU_WL(GT) k_moe_gu_silu_s8tc_pf_wl<GT><<<dim3(wl_grid, 16), 256, 0, stream>>>(pf_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                    DISPATCH_MOE_S8TC_TYPE(lw.gu_type, CALL_MOE_GU_WL);
                    #undef CALL_MOE_GU_WL
                } else {
                    #define CALL_MOE_GU_PF(GT) k_moe_gu_silu_q8_pf<GT><<<dim3(256, 16), 256, 0, stream>>>(pf_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                    DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_PF);
                    #undef CALL_MOE_GU_PF
                }
                if (gtype_supports_moe_s8tc(lw.dn_type)) {
                    #define CALL_MOE_DN_WL(GT) k_moe_down_s8tc_pf_wl<GT, true><<<dim3(wl_grid, 64), 256, 0, stream>>>(pf_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                    DISPATCH_MOE_S8TC_TYPE(lw.dn_type, CALL_MOE_DN_WL);
                    #undef CALL_MOE_DN_WL
                } else {
                    #define CALL_MOE_DN_PF(GT) k_moe_down_grouped<GT><<<dim3(256, 256), 128, 0, stream>>>(pf_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                    DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_PF);
                    #undef CALL_MOE_DN_PF
                }
                if (stage_this_layer) {
                    CUDA_CHECK(cudaEventRecord(ev_moe_done, stream));
                    stage_busy = true;
                }
            }
        }
    }

    void run_layer_moe_canonical(
        int l, int B, bool exact_path, bool need_dense_q8,
        bool do_cpu_cold, bool stage_this_layer, bool& stage_busy)
    {
        run_layer_shared_expert_canonical(l, B, exact_path, need_dense_q8);
        run_layer_routed_moe_canonical(l, B, exact_path, need_dense_q8, do_cpu_cold, stage_this_layer, stage_busy, use_lamq && B <= LAMQ_CHUNK_B);
    }

    void ensure_batch_layer_graphs(int B) {
        if (B < 1 || B > MAX_MB_B) return;
        if (g_mb_cached[B]) {
            auto it = std::find(g_mb_lru.begin(), g_mb_lru.end(), B);
            if (it != g_mb_lru.end()) {
                g_mb_lru.erase(it);
                g_mb_lru.push_back(B);
            }
            return;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        while ((int)g_mb_lru.size() >= mb_graph_cache_max) {
            int ev = g_mb_lru.front();
            g_mb_lru.erase(g_mb_lru.begin());
            for (int l = 0; l < NUM_LAYERS; ++l) {
                if (g_mb_pre_cache[ev][l]) { cudaGraphExecDestroy(g_mb_pre_cache[ev][l]); g_mb_pre_cache[ev][l] = nullptr; }
                if (g_mb_moe_cache[ev][l]) { cudaGraphExecDestroy(g_mb_moe_cache[ev][l]); g_mb_moe_cache[ev][l] = nullptr; }
            }
            g_mb_cached[ev] = false;
        }
        in_graph_capture = true;
        auto cap = [&](auto fn) -> cudaGraphExec_t {
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t ex = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            fn();
            CUDA_CHECK(cudaStreamEndCapture(stream, &gr));
            CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(gr));
            return ex;
        };
        for (int l = 0; l < NUM_LAYERS; ++l) {
            if (layers[l].gu_type != GGML_TYPE_Q4_K || layers[l].dn_type != GGML_TYPE_Q4_K) continue;
            g_mb_pre_cache[B][l] = cap([&, l, B]() {
                double dummy_pt0 = 0.0;
                run_layer_pre_canonical(l, B, false, false, true, true, nullptr, 0, true, true, true, false, dummy_pt0);
            });
            g_mb_moe_cache[B][l] = cap([&, l, B]() {
                bool dummy_busy = false;
                run_layer_moe_canonical(l, B, true, true, true, false, dummy_busy);
            });
        }
        in_graph_capture = false;
        g_mb_cached[B] = true;
        g_mb_lru.push_back(B);
    }

    void forward_target_body(int B, bool is_verify, bool use_sparse, const int* pos_ptr, int pos_imm, bool run_lm_head, bool is_multi_slot = false, const __nv_bfloat16* precomp_embed = nullptr, const __nv_bfloat16* precomp_ple = nullptr, cudaEvent_t ev_h2d_done = nullptr, int layer_begin = 0, int layer_end = NUM_LAYERS, bool lm_topk32 = false) {
        // Exact verify path (is_verify || B <= 64) guarantees 100% 0-DIFF across T=1, 8, 16, 32, 64, 128!
        // Prefill path (!is_verify && B > 64) uses 114-TFLOPS FP16-TC cuBLAS + Chunk-64 WY + 64-tok INT8-TC MoE!
        bool exact_path    = (is_verify || B <= 64);
        bool need_dense_q8 = exact_path;
        bool do_prof = ((profile_layers == 1 && !in_graph_capture && B <= 128) || (profile_layers >= 2 && !in_graph_capture));
        step_uniq_cold = 0; step_cold_bytes = 0; step_cold_assign = 0; step_tot_assign = 0;
        double pt_step0 = do_prof ? now_sec() : 0.0;
        double pt0 = pt_step0;

        // 1. Embed + widen to 4 streams [B, 8192]
        bool ple_staged_pre_l0 = false;
        std::future<void> ple_async_fut;
        if (layer_begin == 0) {
            if (embed_on_demand) {
                if (!in_graph_capture) {
                    if (precomp_embed) {
                        CUDA_CHECK(cudaMemcpyAsync(d_hyper, precomp_embed, (size_t)B * HC_DIM * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
                        if (!ple_on_demand && ev_h2d_done) CUDA_CHECK(cudaEventRecord(ev_h2d_done, stream));
                    } else {
                        cpu_embed_widen_to_device(B);
                    }
                }
            } else {
                k_embed_widen_iq<<<B, 256, 0, stream>>>(d_tok_ids, d_embed, d_hyper);
            }
            // Wave 105: Stage PLE inputs before Layer 0 (zero Layer-0 drain!); on prefill (B>16) overlap NVMe PLE with Layer 0 GPU!
            // Wave 113: If precomp_ple is provided, skip staging + Layer-0 async completely (already precomputed in host RAM)!
            if (ple_on_demand && !in_graph_capture && !precomp_ple) {
                cpu_ple_stage_inputs(B, is_multi_slot, embed_on_demand && !precomp_embed);
                ple_staged_pre_l0 = true;
                if (B > 16) {
                    ple_async_fut = std::async(std::launch::async, [this, B, is_multi_slot]() {
                        this->cpu_ple_compute_host(B, is_multi_slot);
                    });
                }
            }
            // Initial grouped RMSNorm for Layer 0 attn HC
            k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_hyper, layers[0].ahc_norm, d_normed, need_dense_q8 ? d_q8_8192 : nullptr);

            if (do_prof) { CUDA_CHECK(cudaStreamSynchronize(stream)); double t = now_sec(); prof_embed_ms += (t - pt0) * 1e3; pt0 = t; }
        }


        bool do_stage_prefill = (!exact_path || (!use_lamq && B > 16 && exp_direct_fd >= 0)) && use_async_pf_stage && d_exp_stage != nullptr;
        if (do_stage_prefill && stage_cache_active) {
            evict_stage_decode_cache();
        }
        bool batch_lg_ready = (use_batch_graphs && is_multi_slot && max_slots > 1 && B >= 1 && B <= 16
                               && use_cpu_cold_moe && !in_graph_capture && !do_prof
                               && vram_experts < total_experts);
        if (batch_lg_ready) {
            ensure_batch_layer_graphs(B);
        }
        bool ple_computed_l0 = false;
        bool stage_busy = false;
        for (int l = layer_begin; l < layer_end; ++l) {
            const auto& lw = layers[l];
            bool stage_this_layer = (do_stage_prefill && (lw.cold_bytes > 0 || exp_direct_fd >= 0));
            if (stage_this_layer) {
                if (stage_busy) {
                    CUDA_CHECK(cudaStreamWaitEvent(exp_copy_stream, ev_moe_done, 0));
                    if (exp_direct_fd >= 0) CUDA_CHECK(cudaEventSynchronize(ev_moe_done));
                }
                if (lw.cold_bytes > 0)
                    CUDA_CHECK(cudaMemcpyAsync(d_exp_stage, h_exp_uva + lw.cold_uva_off, lw.cold_bytes, cudaMemcpyHostToDevice, exp_copy_stream));
                if (exp_direct_fd < 0)
                    CUDA_CHECK(cudaEventRecord(ev_stage_done, exp_copy_stream));
            }

            // Layer 1 PLE (BEFORE layer 1's attn_hyper_connection!)
            if (l == 1) {
                if (ple_on_demand) {
                    if (!in_graph_capture) {
                        if (precomp_ple) {
                            CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, precomp_ple, (size_t)B * PLE_IN_DIM * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
                            if (ev_h2d_done) CUDA_CHECK(cudaEventRecord(ev_h2d_done, stream));
                        } else {
                            if (ple_async_fut.valid()) {
                                ple_async_fut.get();
                            } else if (!ple_computed_l0) {
                                if (!ple_staged_pre_l0) cpu_ple_stage_inputs(B, is_multi_slot, false);
                                cpu_ple_compute_host(B, is_multi_slot);
                            }
                            cpu_ple_commit_h2d(B);
                        }
                    }
                } else if (is_multi_slot) {
                    k_ple_iq4_nl_lookup_batch<<<dim3(B, 16), 128, 0, stream>>>(
                        d_tok_ids, d_batch_slots, d_ple_prev_all, d_ple_mult, d_ple_offs, d_ple_vsz, d_ple_tbl, d_ple_emb);
                } else {
                    k_ple_iq4_nl_lookup<<<dim3(B, 16), 128, 0, stream>>>(
                        d_tok_ids, d_ple_prev, d_ple_mult, d_ple_offs, d_ple_vsz, d_ple_tbl, d_ple_emb);
                }
                const block_q8_1* ple_q8_arg = nullptr;
                if (need_dense_q8 && d_q8_2048 != nullptr && (w_ple_key.is_s8tc || w_ple_val.is_s8tc)) {
                    k_quantize_bf16_to_q8_1<<<dim3(B, PLE_IN_DIM / 128), 128, 0, stream>>>(d_ple_emb, d_q8_2048, PLE_IN_DIM);
                    ple_q8_arg = d_q8_2048;
                }
                matmul_iq(w_ple_key, d_ple_emb, ple_q8_arg, d_ple_k, B, false, false, exact_path);
                matmul_iq(w_ple_val, d_ple_emb, ple_q8_arg, d_ple_v, B, false, false, exact_path);
                k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_ple_k, w_ple_nk, d_ple_kn, nullptr);
                k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_hyper, w_ple_nq, d_ple_qn, nullptr);
                k_ple_gate_streams_iq<<<dim3(B, 4), 256, 0, stream>>>(d_ple_kn, d_ple_qn, d_ple_v, w_ple_nc, d_ple_gv, d_ple_gvn);
                if (is_multi_slot) {
                    k_ple_dilated_conv_add_batch<<<dim3(32, B), 256, 0, stream>>>(
                        d_hyper, d_ple_gv, d_ple_gvn, w_ple_conv, d_ple_conv_state_all, d_batch_slots);
                    k_ple_prev_commit_batch<<<1, 32, 0, stream>>>(d_ple_prev_all, d_batch_slots, d_tok_ids, B);
                } else {
                    k_ple_dilated_conv_add_iq<<<32, 256, 0, stream>>>(
                        d_hyper, d_ple_gv, d_ple_gvn, w_ple_conv, d_ple_conv_state, B, is_verify ? 0 : B);
                    if (!is_verify) {
                        k_ple_prev_commit_iq<<<1, 32, 0, stream>>>(d_ple_prev, d_tok_ids, B);
                    }
                }
                // Re-norm hyper after PLE residual add before Layer 1 attn HC!
                k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_hyper, lw.ahc_norm, d_normed, need_dense_q8 ? d_q8_8192 : nullptr);
                if (do_prof) { CUDA_CHECK(cudaStreamSynchronize(stream)); double t = now_sec(); prof_ple_ms += (t - pt0) * 1e3; pt0 = t; }
            }

            int lg_mb = -1;
            if (B == 1 && !is_verify)      lg_mb = 0;
            else if (B == 2 && is_verify)  lg_mb = 1;
            else if (B == 4 && is_verify)  lg_mb = 2;
            else if (B == 6 && is_verify)  lg_mb = 3;
            else if (B == 8 && is_verify)  lg_mb = 4;
            else if (B == 16 && is_verify && use_lamq && max_verify_T >= 16) lg_mb = 5;
            else if (B == 32 && is_verify && use_lamq && max_verify_T >= 32) lg_mb = 6;
            else if (B == 64 && is_verify && use_lamq && max_verify_T >= 64) lg_mb = 7;
            else if (B == 128 && is_verify && use_lamq && max_verify_T >= 128) lg_mb = 8;
            bool do_lamq_lg = (lamq_layer_graphs_captured && use_lamq && lg_mb >= 0 && !in_graph_capture && !do_prof
                               && !is_multi_slot && cur_kv_base == 0 && pos_ptr == d_pos
                               && vram_experts < total_experts);
            bool do_cpu_cold_lg = (layer_graphs_captured && !use_lamq && lg_mb >= 0 && use_cpu_cold_moe && !in_graph_capture && !do_prof
                                   && !is_multi_slot && cur_kv_base == 0 && pos_ptr == d_pos
                                   && vram_experts < total_experts && lw.gu_type == GGML_TYPE_Q4_K && lw.dn_type == GGML_TYPE_Q4_K);
            bool do_batch_lg = (batch_lg_ready && g_mb_pre_cache[B][l] != nullptr && g_mb_moe_cache[B][l] != nullptr);
            bool do_cpu_cold = false;
            if (do_lamq_lg) {
                int mb = lg_mb;
                int gm = mb * 2 + (use_sparse ? 1 : 0);
                CUDA_CHECK(cudaGraphLaunch(g_l_pre[gm][l], stream));
                CUDA_CHECK(cudaEventRecord(ev_stage_done, stream));
                // Wave 6: Overlap VRAM Shared Expert on exp_copy_stream concurrently with PCIe-bound Routed MoE!
                CUDA_CHECK(cudaStreamWaitEvent(exp_copy_stream, ev_stage_done, 0));
                CUDA_CHECK(cudaGraphLaunch(g_l_lamq_sh[mb][l], exp_copy_stream));
                CUDA_CHECK(cudaEventRecord(ev_sh_done, exp_copy_stream));
                if (exp_direct_fd >= 0) {
                    CUDA_CHECK(cudaEventSynchronize(ev_stage_done));
                    uint32_t* lhist  = h_exp_hist.data()  + (size_t)l * NUM_EXPERTS;
                    uint32_t* lshort = h_exp_short.data() + (size_t)l * NUM_EXPERTS;
                    uint8_t step_seen[NUM_EXPERTS]{};
                    int nv_list[NUM_EXPERTS];
                    int n_nv = 0;
                    for (int t = 0; t < B; ++t) {
                        for (int sl = 0; sl < 8; ++sl) {
                            int eid = h_cold_topk_ids[t * 8 + sl];
                            if ((unsigned)eid < (unsigned)NUM_EXPERTS && !step_seen[eid]) {
                                step_seen[eid] = 1; lhist[eid]++; lshort[eid] += 4;
                                if (lw.is_nvme[eid]) nv_list[n_nv++] = eid;
                            }
                        }
                    }
                    if (n_nv > 0) {
                        auto& mlw = layers[l];
                        const uint8_t** pin_p = h_lamq_ptrs_pinned + (size_t)l * NUM_EXPERTS;
                        NvmeMissJob mjobs[NUM_EXPERTS];
                        const uint8_t* hit_p[NUM_EXPERTS];
                        uint8_t is_hit[NUM_EXPERTS]{};
                        int n_jobs = 0;
                        if (use_nvme_overlap && g_lamq_moe_miss[mb] != nullptr &&
                            plan_nvme_experts(l, nv_list, n_nv, hit_p, is_hit, mjobs, n_jobs)) {
                            bool ptrs_dirty = false;
                            for (int k = 0; k < n_nv; ++k) {
                                int eid = nv_list[k];
                                const uint8_t* new_p = is_hit[k] ? (d_nvme_exp_data_dev + (size_t)(hit_p[k] - nvme_exp_data)) : nullptr;
                                if (pin_p[eid] != new_p) {
                                    pin_p[eid] = new_p;
                                    mlw.h_ptrs_gpu_only[eid] = new_p;
                                    ptrs_dirty = true;
                                }
                            }
                            if (ptrs_dirty) {
                                CUDA_CHECK(cudaMemcpyAsync(mlw.d_exp_ptrs_gpu_only, pin_p,
                                                           NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream));
                            }
                            CUDA_CHECK(cudaGraphLaunch(g_l_moe[mb][l], stream));
                            if (n_jobs > 0) {
                                (void)cudaStreamQuery(stream);
                                uint64_t m0 = nvme_exp_misses;
                                double tnv0 = do_prof ? now_sec() : 0.0;
                                exec_nvme_miss_jobs(l, mjobs, n_jobs);
                                if (do_prof) { prof_nvme_ms += (now_sec() - tnv0) * 1e3; prof_nvme_misses += (nvme_exp_misses - m0); }
                                const uint8_t** miss_pin = h_lamq_miss_ptrs_pinned + (size_t)l * NUM_EXPERTS;
                                for (int k = 0; k < h_lamq_miss_prev_cnt[l]; ++k) {
                                    miss_pin[h_lamq_miss_prev_eids[l][k]] = nullptr;
                                }
                                for (int j = 0; j < n_jobs; ++j) {
                                    const uint8_t* dev_p = d_nvme_exp_data_dev + (size_t)(mjobs[j].dst - nvme_exp_data);
                                    miss_pin[mjobs[j].e] = dev_p;
                                    h_lamq_miss_prev_eids[l][j] = mjobs[j].e;
                                }
                                h_lamq_miss_prev_cnt[l] = n_jobs;
                                CUDA_CHECK(cudaMemcpyAsync(d_lamq_miss_ptrs, miss_pin,
                                                           NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream));
                                CUDA_CHECK(cudaGraphLaunch(g_lamq_moe_miss[mb], stream));
                            }
                        } else {
                            uint64_t m0 = nvme_exp_misses;
                            double tnv0 = do_prof ? now_sec() : 0.0;
                            const uint8_t* tmp_p[NUM_EXPERTS];
                            fetch_nvme_experts_parallel(l, nv_list, n_nv, tmp_p);
                            if (do_prof) { prof_nvme_ms += (now_sec() - tnv0) * 1e3; prof_nvme_misses += (nvme_exp_misses - m0); }
                            for (int k = 0; k < n_nv; ++k) {
                                const uint8_t* dev_p = d_nvme_exp_data_dev + (size_t)(tmp_p[k] - nvme_exp_data);
                                mlw.h_ptrs_gpu_only[nv_list[k]] = dev_p;
                                pin_p[nv_list[k]] = dev_p;
                            }
                            CUDA_CHECK(cudaMemcpyAsync(mlw.d_exp_ptrs_gpu_only, pin_p,
                                                       NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream));
                            CUDA_CHECK(cudaGraphLaunch(g_l_moe[mb][l], stream));
                        }
                    } else {
                        CUDA_CHECK(cudaGraphLaunch(g_l_moe[mb][l], stream));
                    }
                } else {
                    CUDA_CHECK(cudaGraphLaunch(g_l_moe[mb][l], stream));
                }
                CUDA_CHECK(cudaStreamWaitEvent(stream, ev_sh_done, 0));
            } else if (do_cpu_cold_lg) {
                do_cpu_cold = true;
                int mb = lg_mb;
                int gm = mb * 2 + (use_sparse ? 1 : 0);
                CUDA_CHECK(cudaGraphLaunch(g_l_pre[gm][l], stream));
                CUDA_CHECK(cudaEventRecord(ev_stage_done, stream));
                CUDA_CHECK(cudaGraphLaunch(g_l_moe[mb][l], stream));
            } else if (do_batch_lg) {
                do_cpu_cold = true;
                CUDA_CHECK(cudaGraphLaunch(g_mb_pre_cache[B][l], stream));
                CUDA_CHECK(cudaEventRecord(ev_stage_done, stream));
                CUDA_CHECK(cudaGraphLaunch(g_mb_moe_cache[B][l], stream));
            } else {
                bool do_lamq_gpu_nvme = (use_lamq && !in_graph_capture && !stage_this_layer && B <= LAMQ_CHUNK_B && vram_experts < total_experts && exp_direct_fd >= 0);
                do_cpu_cold = (!use_lamq && use_cpu_cold_moe && !in_graph_capture && exact_path && B <= 16
                               && vram_experts < total_experts && lw.gu_type == GGML_TYPE_Q4_K && lw.dn_type == GGML_TYPE_Q4_K);
                run_layer_pre_canonical(l, B, is_verify, use_sparse, exact_path, need_dense_q8,
                                        pos_ptr, pos_imm, is_multi_slot, do_cpu_cold || do_lamq_gpu_nvme, false, do_prof, pt0);
                if (do_lamq_gpu_nvme) {
                    run_layer_shared_expert_canonical(l, B, exact_path, need_dense_q8);

                    CUDA_CHECK(cudaStreamSynchronize(exp_copy_stream));
                    uint32_t* lhist  = h_exp_hist.data()  + (size_t)l * NUM_EXPERTS;
                    uint32_t* lshort = h_exp_short.data() + (size_t)l * NUM_EXPERTS;
                    uint8_t step_seen[NUM_EXPERTS]{};
                    int nv_list[NUM_EXPERTS];
                    int n_nv = 0;
                    for (int t = 0; t < B; ++t) {
                        for (int sl = 0; sl < 8; ++sl) {
                            int eid = h_cold_topk_ids[t * 8 + sl];
                            if ((unsigned)eid < (unsigned)NUM_EXPERTS && !step_seen[eid]) {
                                step_seen[eid] = 1; lhist[eid]++; lshort[eid] += 4;
                                if (lw.is_nvme[eid]) nv_list[n_nv++] = eid;
                            }
                        }
                    }
                    if (n_nv > 0) {
                        auto& mlw = layers[l];
                        const uint8_t** pin_p = h_lamq_ptrs_pinned + (size_t)l * NUM_EXPERTS;
                        NvmeMissJob mjobs[NUM_EXPERTS];
                        const uint8_t* hit_p[NUM_EXPERTS];
                        uint8_t is_hit[NUM_EXPERTS]{};
                        int n_jobs = 0;
                        if (use_nvme_overlap && !stage_this_layer && d_lamq_miss_ptrs != nullptr && B <= (2 * pf_chunk) / 3 &&
                            plan_nvme_experts(l, nv_list, n_nv, hit_p, is_hit, mjobs, n_jobs)) {
                            bool ptrs_dirty = false;
                            for (int k = 0; k < n_nv; ++k) {
                                int eid = nv_list[k];
                                const uint8_t* new_p = is_hit[k] ? (d_nvme_exp_data_dev + (size_t)(hit_p[k] - nvme_exp_data)) : nullptr;
                                if (pin_p[eid] != new_p) {
                                    pin_p[eid] = new_p;
                                    mlw.h_ptrs_gpu_only[eid] = new_p;
                                    ptrs_dirty = true;
                                }
                            }
                            if (ptrs_dirty) {
                                CUDA_CHECK(cudaMemcpyAsync(mlw.d_exp_ptrs_gpu_only, pin_p,
                                                           NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream));
                            }
                            run_layer_routed_moe_canonical(l, B, exact_path, need_dense_q8, true, false, stage_busy, B <= LAMQ_CHUNK_B);
                            if (n_jobs > 0) {
                                (void)cudaStreamQuery(stream);
                                uint64_t m0 = nvme_exp_misses;
                                double tnv0 = do_prof ? now_sec() : 0.0;
                                exec_nvme_miss_jobs(l, mjobs, n_jobs);
                                if (do_prof) { prof_nvme_ms += (now_sec() - tnv0) * 1e3; prof_nvme_misses += (nvme_exp_misses - m0); }
                                const uint8_t** miss_pin = h_lamq_miss_ptrs_pinned + (size_t)l * NUM_EXPERTS;
                                for (int k = 0; k < h_lamq_miss_prev_cnt[l]; ++k) {
                                    miss_pin[h_lamq_miss_prev_eids[l][k]] = nullptr;
                                }
                                for (int j = 0; j < n_jobs; ++j) {
                                    const uint8_t* dev_p = d_nvme_exp_data_dev + (size_t)(mjobs[j].dst - nvme_exp_data);
                                    miss_pin[mjobs[j].e] = dev_p;
                                    h_lamq_miss_prev_eids[l][j] = mjobs[j].e;
                                }
                                h_lamq_miss_prev_cnt[l] = n_jobs;
                                CUDA_CHECK(cudaMemcpyAsync(d_lamq_miss_ptrs, miss_pin,
                                                           NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream));
                                run_layer_routed_moe_canonical(l, B, exact_path, need_dense_q8, true, false, stage_busy, B <= LAMQ_CHUNK_B, d_lamq_miss_ptrs);
                            }
                        } else {
                            uint64_t m0 = nvme_exp_misses;
                            double tnv0 = do_prof ? now_sec() : 0.0;
                            const uint8_t* tmp_p[NUM_EXPERTS];
                            fetch_nvme_experts_parallel(l, nv_list, n_nv, tmp_p);
                            if (do_prof) { prof_nvme_ms += (now_sec() - tnv0) * 1e3; prof_nvme_misses += (nvme_exp_misses - m0); }
                            for (int k = 0; k < n_nv; ++k) {
                                const uint8_t* dev_p = d_nvme_exp_data_dev + (size_t)(tmp_p[k] - nvme_exp_data);
                                mlw.h_ptrs_gpu_only[nv_list[k]] = dev_p;
                                pin_p[nv_list[k]] = dev_p;
                            }
                            CUDA_CHECK(cudaMemcpyAsync(mlw.d_exp_ptrs_gpu_only, pin_p,
                                                       NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream));
                            run_layer_routed_moe_canonical(l, B, exact_path, need_dense_q8, true, stage_this_layer, stage_busy, B <= LAMQ_CHUNK_B);
                        }
                    } else {
                        run_layer_routed_moe_canonical(l, B, exact_path, need_dense_q8, true, stage_this_layer, stage_busy, B <= LAMQ_CHUNK_B);
                    }
                } else {
                    if (stage_this_layer && exp_direct_fd >= 0 && !do_cpu_cold) {
                        std::vector<int> h_pf_topk((size_t)B * TOP_K);
                        CUDA_CHECK(cudaMemcpyAsync(h_pf_topk.data(), d_topk_ids, h_pf_topk.size() * sizeof(int), cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        uint8_t seen_nv[NUM_EXPERTS]{};
                        int act_nv[NUM_EXPERTS];
                        int n_act_nv = 0;
                        for (int id : h_pf_topk) {
                            if ((unsigned)id < (unsigned)NUM_EXPERTS && lw.is_nvme[id] && !seen_nv[id]) {
                                seen_nv[id] = 1; act_nv[n_act_nv++] = id;
                            }
                        }
                        if (n_act_nv > 0) {
                            const uint8_t* nv_ptrs[NUM_EXPERTS];
                            fetch_nvme_experts_parallel(l, act_nv, n_act_nv, nv_ptrs);
                            for (int k = 0; k < n_act_nv; ++k) {
                                CUDA_CHECK(cudaMemcpyAsync(d_exp_stage + lw.nvme_stage_off[act_nv[k]], nv_ptrs[k], exp_blob_bytes(l, act_nv[k]), cudaMemcpyHostToDevice, exp_copy_stream));
                            }
                        }
                        CUDA_CHECK(cudaEventRecord(ev_stage_done, exp_copy_stream));
                    }
                    run_layer_moe_canonical(l, B, exact_path, need_dense_q8, do_cpu_cold || (use_lamq && vram_experts < total_experts), stage_this_layer, stage_busy);
                }
            } // end if (!do_lamq_lg && !do_cpu_cold_lg)

            if (l == 0 && ple_on_demand && !in_graph_capture && ple_staged_pre_l0 && !ple_async_fut.valid() && use_decode_ple_overlap) {
                // Wave 109: Overlap decode PLE lookup with Layer-0 GPU execution (g_l_pre[0] + g_l_moe[0])!
                cpu_ple_compute_host(B, is_multi_slot);
                ple_computed_l0 = true;
            }
            if (do_prof && !do_cpu_cold) { CUDA_CHECK(cudaStreamSynchronize(stream)); double t = now_sec(); prof_gpu_moe_ms += (t - pt0) * 1e3; pt0 = t; }
            uint64_t cold_mask_lo = 0, cold_mask_hi = 0;
            if (do_cpu_cold) {
                if (do_cpu_cold_lg || do_batch_lg) {
                    CUDA_CHECK(cudaEventSynchronize(ev_stage_done));
                } else {
                    CUDA_CHECK(cudaStreamSynchronize(exp_copy_stream));
                }
                double pt_cs = do_prof ? now_sec() : 0.0;
                if (do_prof) { prof_cold_d2h_ms += (pt_cs - pt0) * 1e3; pt0 = pt_cs; }
                ColdExpGroup cgroups[128];
                int n_cg = 0, n_cold = 0;
                int tok_cold_pi[16][8];
                int tok_cold_cnt[16] = {};
                int exp_map[NUM_EXPERTS];
                memset(exp_map, -1, sizeof(exp_map));
                uint32_t* lhist  = h_exp_hist.data()  + (size_t)l * NUM_EXPERTS;
                uint32_t* lshort = h_exp_short.data() + (size_t)l * NUM_EXPERTS;
                uint8_t step_seen[NUM_EXPERTS]{};
                if (route_trace_fp && B <= 16) {
                    uint32_t hdr[3] = {route_trace_step, (uint32_t)l, (uint32_t)B};
                    uint8_t eids[16 * 8];
                    for (int t = 0; t < B; ++t) {
                        for (int sl = 0; sl < 8; ++sl) {
                            eids[t * 8 + sl] = (uint8_t)h_cold_topk_ids[t * 8 + sl];
                        }
                    }
                    fwrite(hdr, sizeof(uint32_t), 3, route_trace_fp);
                    fwrite(eids, 1, (size_t)B * 8, route_trace_fp);
                }
                const uint8_t* dec_nv_ptrs[NUM_EXPERTS]{};
                if (exp_direct_fd >= 0) {
                    uint8_t nv_seen[NUM_EXPERTS]{};
                    int nv_list[NUM_EXPERTS];
                    int n_nv = 0;
                    for (int t = 0; t < B; ++t) {
                        for (int sl = 0; sl < 8; ++sl) {
                            int eid = h_cold_topk_ids[t * 8 + sl];
                            if ((unsigned)eid < (unsigned)NUM_EXPERTS && lw.is_nvme[eid] && !lw.h_cold_host_ptrs[eid] && !nv_seen[eid]) {
                                nv_seen[eid] = 1;
                                nv_list[n_nv++] = eid;
                            }
                        }
                    }
                    if (n_nv > 0) {
                        const uint8_t* tmp_p[NUM_EXPERTS];
                        fetch_nvme_experts_parallel(l, nv_list, n_nv, tmp_p);
                        for (int k = 0; k < n_nv; ++k) dec_nv_ptrs[nv_list[k]] = tmp_p[k];
                    }
                }
                for (int t = 0; t < B; ++t) {
                    for (int sl = 0; sl < 8; ++sl) {
                        int eid = h_cold_topk_ids[t * 8 + sl];
                        if ((unsigned)eid < (unsigned)NUM_EXPERTS && !step_seen[eid]) {
                            step_seen[eid] = 1; lhist[eid]++; lshort[eid] += 4;
                            if (use_dynamic_residency && stage_cache_active && !lw.in_vram[eid] && !lw.is_nvme[eid] &&
                                (use_lamq || lw.h_cold_host_ptrs[eid] != nullptr) && lshort[eid] >= 4 &&
                                stage_slot_of[l * NUM_EXPERTS + eid] < 0 && stage_promo_q.size() < 64) {
                                stage_promo_q.push_back({l, eid});
                            }
                        }
                        const uint8_t* cold_hp = lw.h_cold_host_ptrs[eid];
                        if (!cold_hp && lw.is_nvme[eid]) cold_hp = dec_nv_ptrs[eid];
                        if (cold_hp != nullptr) {
                            int gi = exp_map[eid];
                            if (gi < 0) {
                                gi = n_cg++;
                                exp_map[eid] = gi;
                                cgroups[gi].exp_id = eid;
                                cgroups[gi].host_base = cold_hp;
                                cgroups[gi].count = 0;
                            }
                            int c = cgroups[gi].count++;
                            int pi = n_cold++;
                            tok_cold_pi[t][tok_cold_cnt[t]++] = pi;
                            if (t < 8) cold_mask_lo |= (1ULL << (t * 8 + sl));
                            else       cold_mask_hi |= (1ULL << ((t - 8) * 8 + sl));
                            cgroups[gi].jobs[c] = {t, sl, pi, h_cold_topk_w[t * 8 + sl]};
                        }
                    }
                }
                step_uniq_cold   += (uint64_t)n_cg;
                step_cold_bytes  += (uint64_t)n_cg * lw.blob_bytes;
                step_cold_assign += (uint64_t)n_cold;
                step_tot_assign  += (uint64_t)(B * 8);
                if (do_prof) {
                    prof_cold_exps_total  += (uint64_t)n_cold;
                    prof_hot_exps_total   += (uint64_t)(B * 8 - n_cold);
                    prof_uniq_cold_total  += (uint64_t)n_cg;
                    prof_cold_bytes_total += (uint64_t)n_cg * lw.blob_bytes;
                }
                if (n_cg > 0) {
                    if (use_lamq) {
                        cpu_eval_cold_lamq_layer(
                            cgroups, n_cg,
                            h_cold_x_f32, B,
                            h_lamq_gu_s_in.data() + (size_t)l * HIDDEN_SIZE,
                            h_lamq_lut3.data(), h_lamq_lut4.data(),
                            h_cold_part8, cpu_cold_threads
                        );
                    } else {
                        cpu_eval_cold_q4k_layer(
                            cgroups, n_cg,
                            reinterpret_cast<const CpuBlockQ8_1*>(h_cold_x_q8), B,
                            lw.gu_row_bytes, lw.up_off, lw.dn_row_bytes, lw.dn_off,
                            h_cold_part8, cpu_cold_threads, cold_sched_policy
                        );
                    }
                    if (do_prof) { double t = now_sec(); prof_cold_avx_ms += (t - pt0) * 1e3; pt0 = t; }
                    cpu_reduce_cold_per_tok(h_cold_part8, h_cold_packed, tok_cold_pi, tok_cold_cnt, B);
                    if (do_prof) { double t = now_sec(); prof_cold_h2d_ms += (t - pt0) * 1e3; pt0 = t; }
                } else if (do_prof) {
                    CUDA_CHECK(cudaStreamSynchronize(stream)); double t = now_sec(); prof_gpu_moe_ms += (t - pt0) * 1e3; pt0 = t;
                }
            }

            // FFN HC Combine (+ fused optional --cvec projection!) + Next Layer Attn HC Norm!
            // Keep FP32 direct combine across ALL verify sizes (B<=64) for 100% 0-DIFF; use 1-read pre-reducer on prefill!
            const float* next_nw = (l + 1 < NUM_LAYERS) ? layers[l + 1].ahc_norm : w_out_hc_norm;
            const float* cvec_v  = (has_cvec && h_cvec_scales[l] != 0.0f) ? (d_cvec_dirs + (size_t)l * HIDDEN_SIZE) : nullptr;
            float cvec_s         = (cvec_v != nullptr) ? (h_cvec_scales[l] * cvec_scale_mult) : 0.0f;
            if (!is_verify && B > 64) {
                if (gpu_sm_major >= 12 && !use_lamq && gtype_supports_moe_s8tc(lw.dn_type)) {
                    k_moe_reduce8_bf16_hc_combine_norm_pf<<<B, 256, 0, stream>>>(
                        d_hyper, reinterpret_cast<const __nv_bfloat16*>(d_moe_part8),
                        d_sh_out, d_sh_gate_f32, d_inj_w, cvec_v, cvec_s, next_nw, d_normed);
                } else {
                    if (!use_lamq && gtype_supports_moe_s8tc(lw.dn_type)) {
                        k_moe_reduce8_shared_bf16_iq<<<B, 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(d_moe_part8), d_sh_out, d_sh_gate_f32, d_block_out);
                    } else {
                        k_moe_reduce8_shared_iq<<<B, 256, 0, stream>>>(d_moe_part8, d_sh_out, d_sh_gate_f32, d_block_out);
                    }
                    k_hc_combine_cvec_norm_q8<<<dim3(B, 4), 256, 0, stream>>>(
                        d_hyper, d_block_out, nullptr, nullptr, nullptr, d_inj_w,
                        cvec_v, cvec_s, next_nw, d_normed, nullptr);
                }
            } else {
                k_hc_combine_cvec_norm_q8<<<dim3(B, 4), 256, 0, stream>>>(
                    d_hyper, nullptr, d_moe_part8, d_sh_out, d_sh_gate_f32, d_inj_w,
                    cvec_v, cvec_s, next_nw, d_normed, (l + 1 < NUM_LAYERS) ? d_q8_8192 : nullptr,
                    (do_cpu_cold && (cold_mask_lo | cold_mask_hi)) ? d_cold_packed : nullptr,
                    cold_mask_lo, cold_mask_hi);
            }
            if (do_prof) { CUDA_CHECK(cudaStreamSynchronize(stream)); double t = now_sec(); prof_combine_ms += (t - pt0) * 1e3; pt0 = t; }
        }

        // Final Output HC Collapse (all B tokens on verify, or last 1 token on prefill/T=1!)
        if (run_lm_head && layer_end == NUM_LAYERS) {
            int lm_B = (is_verify || is_multi_slot) ? B : 1;
            const __nv_bfloat16* norm_src = d_normed + (size_t)(B - lm_B) * HC_DIM;
            if (lm_topk32 && w_lm_head.is_s8tc) launch_output_hc_and_lmhead_topk32(norm_src, lm_B);
            else                                launch_output_hc_and_lmhead(norm_src, lm_B);
        }
        if (do_prof) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            double t = now_sec();
            prof_lm_ms += (t - pt0) * 1e3;
            prof_total_ms += (t - pt_step0) * 1e3;
            prof_steps++;
            if (profile_layers >= 2) {
                fprintf(stderr,
                    "[PROF2 step=%llu B=%d pos=%d] total=%.2fms | embed=%.2f ple=%.2f attn=%.2f(qsa_idx=%.2f qsa_attn=%.2f) router=%.2f gpu_moe=%.2f(nvme=%.2f misses=%llu) comb=%.2f lm=%.2f\n",
                    (unsigned long long)prof_steps, B, pos_imm, prof_total_ms,
                    prof_embed_ms, prof_ple_ms, prof_attn_ms, prof_qsa_idx_ms, prof_qsa_attn_ms,
                    prof_router_ms, prof_gpu_moe_ms, prof_nvme_ms, (unsigned long long)prof_nvme_misses,
                    prof_combine_ms, prof_lm_ms);
                fflush(stderr);
                prof_embed_ms = prof_ple_ms = prof_attn_ms = prof_qsa_idx_ms = prof_qsa_attn_ms = 0;
                prof_router_ms = prof_gpu_moe_ms = prof_nvme_ms = prof_combine_ms = prof_lm_ms = prof_total_ms = 0;
                prof_nvme_misses = 0;
            } else if ((prof_steps % 32) == 0) {
                double inv = 1.0 / (double)prof_steps;
                double tot = prof_total_ms * inv;
                double sum = (prof_embed_ms + prof_ple_ms + prof_attn_ms + prof_router_ms + prof_gpu_moe_ms +
                              prof_cold_d2h_ms + prof_cold_avx_ms + prof_cold_h2d_ms + prof_combine_ms + prof_lm_ms) * inv;
                double cold_pct = 100.0 * (double)prof_cold_exps_total / std::max<double>(1.0, (double)(prof_cold_exps_total + prof_hot_exps_total));
                fprintf(stderr,
                    "[PROF steps=%llu B=%d] total=%.2fms accounted=%.1f%% | embed=%.2f ple=%.2f attn=%.2f router=%.2f gpu_moe=%.2f cold_d2h=%.2f cold_avx=%.2f cold_h2d=%.2f comb=%.2f lm=%.2f | cold_assign=%.1f%% uniq_exp=%.1f cold_MB=%.1f\n",
                    (unsigned long long)prof_steps, B, tot, 100.0 * sum / std::max(1e-6, tot),
                    prof_embed_ms*inv, prof_ple_ms*inv, prof_attn_ms*inv, prof_router_ms*inv, prof_gpu_moe_ms*inv,
                    prof_cold_d2h_ms*inv, prof_cold_avx_ms*inv, prof_cold_h2d_ms*inv, prof_combine_ms*inv, prof_lm_ms*inv,
                    cold_pct, (double)prof_uniq_cold_total * inv, (double)prof_cold_bytes_total * inv / (1024.0 * 1024.0));
                fflush(stderr);
            }
        }
        if (route_trace_fp && B <= 16) {
            route_trace_step++;
        }
    }

    // Defined right below in global scope (tiny 20-line kernel)
    void compute_output_hc_hidden(const __nv_bfloat16* norm_src, int lm_B, block_q8_1* out_q8);
    void launch_output_hc_and_lmhead(const __nv_bfloat16* norm_src, int lm_B);
    void run_lmhead_topk32_from_q8(int lm_B);
    void launch_output_hc_and_lmhead_topk32(const __nv_bfloat16* norm_src, int lm_B);
    void launch_acc_exp_hist(int layer, int B);
    void enable_expert_profiler() {
        if (!d_exp_hist) {
            vram_alloc(&d_exp_hist, NUM_LAYERS * NUM_EXPERTS * sizeof(uint32_t), "d_exp_hist");
            CUDA_CHECK(cudaMemset(d_exp_hist, 0, NUM_LAYERS * NUM_EXPERTS * sizeof(uint32_t)));
            // Re-capture T=1 graphs with profiler enabled!
            capture_graphs();
        }
    }
    // Wave 71A: Cross-layer global top-K utility allocation + batched 1-CPU-sync async migration!
    int rebalance_experts_online(int max_swaps_per_layer = 3) {
        if (!use_dynamic_residency || vram_experts >= total_experts || vram_experts == 0) return 0;
        struct SwapCand {
            uint32_t gain;
            int l;
            int he;
            int ve;
        };
        std::vector<SwapCand> cands;
        cands.reserve(NUM_LAYERS * max_swaps_per_layer);
        size_t max_bsz = 0;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            auto& lw = layers[l];
            std::vector<std::pair<uint32_t, int>> vram_list, host_list;
            vram_list.reserve(NUM_EXPERTS);
            host_list.reserve(NUM_EXPERTS);
            for (int e = 0; e < NUM_EXPERTS; ++e) {
                uint32_t sc = h_exp_short[(size_t)l * NUM_EXPERTS + e] * 2u + (h_exp_hist[(size_t)l * NUM_EXPERTS + e] >> 3);
                uint32_t min_sc = use_lamq ? 6u : 12u;
                if (lw.in_vram[e]) vram_list.push_back({sc, e});
                else if (!lw.is_nvme[e] && sc >= min_sc) host_list.push_back({sc, e});
            }
            if (vram_list.empty() || host_list.empty()) continue;
            std::sort(vram_list.begin(), vram_list.end());
            std::sort(host_list.begin(), host_list.end(), [](auto& a, auto& b){ return a.first > b.first; });
            if (!use_lamq) {
                int lim = std::min({max_swaps_per_layer, (int)vram_list.size(), (int)host_list.size()});
                for (int k = 0; k < lim; ++k) {
                    uint32_t hc = host_list[k].first, vc = vram_list[k].first;
                    if (hc < 12 || hc < (vc * 3) / 2 + 8) break;
                    cands.push_back({hc - vc, l, host_list[k].second, vram_list[k].second});
                    if (lw.blob_bytes > max_bsz) max_bsz = lw.blob_bytes;
                }
            } else {
                // Exact same-size-bucket 1-to-1 GDDR6<->UVA swaps for LAMQ (zero fragmentation, 0-DIFF!)
                std::vector<uint8_t> v_used(vram_list.size(), 0);
                int picked = 0;
                for (size_t hi = 0; hi < host_list.size() && picked < max_swaps_per_layer; ++hi) {
                    uint32_t hc = host_list[hi].first;
                    if (hc < 6) break;
                    int he = host_list[hi].second;
                    size_t bsz = exp_blob_bytes(l, he);
                    for (size_t vi = 0; vi < vram_list.size(); ++vi) {
                        if (v_used[vi]) continue;
                        uint32_t vc = vram_list[vi].first;
                        if (hc < (vc * 3) / 2 + 4) break;
                        int ve = vram_list[vi].second;
                        if (exp_blob_bytes(l, ve) == bsz) {
                            v_used[vi] = 1;
                            cands.push_back({hc - vc, l, he, ve});
                            if (bsz > max_bsz) max_bsz = bsz;
                            picked++;
                            break;
                        }
                    }
                }
            }
        }
        int total_swaps = 0;
        if (!cands.empty()) {
            std::sort(cands.begin(), cands.end(), [](const SwapCand& a, const SwapCand& b) {
                return a.gain > b.gain;
            });
            int max_global_swaps = use_lamq ? 48 : 32;
            int chunk_limit = use_lamq ? 24 : 32;
            int n_swaps = std::min((int)cands.size(), max_global_swaps);
            size_t need_cap = (size_t)std::min(n_swaps, chunk_limit) * max_bsz;
            if (need_cap > swap_bounce_cap) {
                if (h_swap_bounce) pinned_free(h_swap_bounce);
                swap_bounce_cap = need_cap;
                pinned_alloc(&h_swap_bounce, swap_bounce_cap, cudaHostAllocDefault, "h_swap_bounce");
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            struct ExecSwap {
                int l, he, ve;
                size_t bsz, host_off;
                uint8_t* vptr;
                uint8_t* hptr_host;
                uint8_t* bounce;
                const uint8_t* staged_ptr;
            };
            std::array<bool, NUM_LAYERS> dirty{};
            std::vector<ExecSwap> execs;
            execs.reserve(chunk_limit);
            for (int base = 0; base < n_swaps; base += chunk_limit) {
                int end = std::min(n_swaps, base + chunk_limit);
                execs.clear();
                for (int i = base; i < end; ++i) {
                    int l = cands[i].l, he = cands[i].he, ve = cands[i].ve;
                    auto& lw = layers[l];
                    if (lw.in_vram[he] || !lw.in_vram[ve]) continue;
                    uint8_t* vptr = const_cast<uint8_t*>(lw.h_ptrs[ve]);
                    size_t host_off = (size_t)(lw.h_ptrs[he] - d_exp_uva_dev);
                    uint8_t* hptr_host = h_exp_uva + host_off;
                    uint8_t* bounce = h_swap_bounce + (size_t)execs.size() * max_bsz;
                    size_t bsz = exp_blob_bytes(l, he);
                    CUDA_CHECK(cudaMemcpyAsync(bounce, vptr, bsz, cudaMemcpyDeviceToHost, exp_copy_stream));
                    execs.push_back({l, he, ve, bsz, host_off, vptr, hptr_host, bounce, lw.h_ptrs_staged[he]});
                    dirty[l] = true;
                }
                if (execs.empty()) continue;
                CUDA_CHECK(cudaStreamSynchronize(exp_copy_stream));
                for (const auto& sw : execs) {
                    CUDA_CHECK(cudaMemcpyAsync(sw.vptr, sw.hptr_host, sw.bsz, cudaMemcpyHostToDevice, exp_copy_stream));
                }
                CUDA_CHECK(cudaStreamSynchronize(exp_copy_stream));
                for (const auto& sw : execs) {
                    memcpy(sw.hptr_host, sw.bounce, sw.bsz);
                    auto& lw = layers[sw.l];
                    lw.h_ptrs[sw.he] = sw.vptr;
                    lw.h_ptrs_staged[sw.he] = sw.vptr;
                    lw.h_ptrs[sw.ve] = d_exp_uva_dev + sw.host_off;
                    lw.h_ptrs_staged[sw.ve] = sw.staged_ptr;
                    lw.in_vram[sw.he] = true;
                    lw.in_vram[sw.ve] = false;
                    total_swaps++;
                }
            }
            if (total_swaps > 0) {
                for (int l = 0; l < NUM_LAYERS; ++l) {
                    if (!dirty[l]) continue;
                    auto& lw = layers[l];
                    CUDA_CHECK(cudaMemcpyAsync(lw.d_exp_ptrs, lw.h_ptrs.data(), NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, exp_copy_stream));
                    CUDA_CHECK(cudaMemcpyAsync(lw.d_exp_ptrs_staged, lw.h_ptrs_staged.data(), NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, exp_copy_stream));
                    if (lw.d_exp_ptrs_gpu_only) {
                        auto& gpu_only = lw.h_ptrs_gpu_only;
                        for (int e = 0; e < NUM_EXPERTS; ++e) {
                            if (lw.in_vram[e] || (use_lamq && gpu_cold_pct == 100 && !lw.is_nvme[e])) {
                                gpu_only[e] = lw.h_ptrs[e];
                                lw.h_cold_host_ptrs[e] = nullptr;
                            } else if (!lw.is_nvme[e]) {
                                gpu_only[e] = nullptr;
                                lw.h_cold_host_ptrs[e] = h_exp_uva + (size_t)(lw.h_ptrs[e] - d_exp_uva_dev);
                            } else if (!use_lamq) {
                                gpu_only[e] = nullptr;
                                lw.h_cold_host_ptrs[e] = nullptr;
                            }
                        }
                        for (const auto& sl : stage_cache_slots) {
                            if (sl.layer == l && !lw.in_vram[sl.exp]) {
                                gpu_only[sl.exp] = d_exp_stage + sl.off;
                                lw.h_cold_host_ptrs[sl.exp] = nullptr;
                            }
                        }
                        if (use_lamq && h_lamq_ptrs_pinned) {
                            const uint8_t** pin_p = h_lamq_ptrs_pinned + (size_t)l * NUM_EXPERTS;
                            memcpy(pin_p, gpu_only.data(), NUM_EXPERTS * sizeof(uint8_t*));
                            CUDA_CHECK(cudaMemcpyAsync(lw.d_exp_ptrs_gpu_only, pin_p, NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, exp_copy_stream));
                        } else {
                            CUDA_CHECK(cudaMemcpyAsync(lw.d_exp_ptrs_gpu_only, gpu_only.data(), NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, exp_copy_stream));
                        }
                    }
                }
                static cudaEvent_t swap_done_evt = nullptr;
                if (!swap_done_evt) CUDA_CHECK(cudaEventCreateWithFlags(&swap_done_evt, cudaEventDisableTiming));
                CUDA_CHECK(cudaEventRecord(swap_done_evt, exp_copy_stream));
                CUDA_CHECK(cudaStreamWaitEvent(stream, swap_done_evt, 0));
                update_stage_decode_cache_incremental();
            }
        }
        rebalance_epoch++;
        for (auto& x : h_exp_short) x >>= 1;
        // Wave 77 (High #4): Dynamic Cross-Tier NVMe -> DDR5 promotion (0 SSD writes!)
        if (nvme_cold_pct > 0 && nvme_dio_tmp) {
            struct NvmeSwap { uint32_t gain; int l, ne, de; };
            std::vector<NvmeSwap> ncands;
            for (int l = 0; l < NUM_LAYERS; ++l) {
                auto& lw = layers[l];
                std::vector<std::pair<uint32_t, int>> nv_list, dd_list;
                for (int e = 0; e < NUM_EXPERTS; ++e) {
                    uint32_t sc = h_exp_short[(size_t)l * NUM_EXPERTS + e] * 2u + (h_exp_hist[(size_t)l * NUM_EXPERTS + e] >> 3);
                    if (lw.is_nvme[e] && sc >= 12) nv_list.push_back({sc, e});
                    else if (!lw.in_vram[e] && !lw.is_nvme[e] && stage_slot_of[l * NUM_EXPERTS + e] < 0) dd_list.push_back({sc, e});
                }
                if (nv_list.empty() || dd_list.empty()) continue;
                std::sort(dd_list.begin(), dd_list.end());
                std::sort(nv_list.begin(), nv_list.end(), [](auto& a, auto& b){ return a.first > b.first; });
                int lim = std::min({2, (int)nv_list.size(), (int)dd_list.size()});
                for (int k = 0; k < lim; ++k) {
                    if (nv_list[k].first < (dd_list[k].first * 3) / 2 + 8) break;
                    ncands.push_back({nv_list[k].first - dd_list[k].first, l, nv_list[k].second, dd_list[k].second});
                }
            }
            if (!ncands.empty()) {
                std::sort(ncands.begin(), ncands.end(), [](auto& a, auto& b){ return a.gain > b.gain; });
                int nlim = std::min(8, (int)ncands.size());
                for (int i = 0; i < nlim; ++i) {
                    int l = ncands[i].l, ne = ncands[i].ne, de = ncands[i].de;
                    auto& lw = layers[l];
                    if (!lw.is_nvme[ne] || lw.in_vram[de] || lw.is_nvme[de]) continue;
                    size_t host_off = (size_t)(lw.h_ptrs[de] - d_exp_uva_dev);
                    uint8_t* ddr5_ptr = h_exp_uva + host_off;
                    read_nvme_blob(l, ne, ddr5_ptr, nvme_dio_tmp);
                    lw.is_nvme[ne] = false;
                    lw.is_nvme[de] = true;
                    lw.h_ptrs[ne] = d_exp_uva_dev + host_off;
                    lw.h_ptrs[de] = nullptr;
                    lw.h_cold_host_ptrs[ne] = ddr5_ptr;
                    lw.h_cold_host_ptrs[de] = nullptr;
                }
            }
        }
        if (!use_lamq || total_swaps > 0) { for (auto& c : h_exp_short) c >>= 1; }
        if ((rebalance_epoch & 1) == 0) {
            for (auto& c : h_exp_hist) c >>= 1;
        }
        return total_swaps;
    }


    // Wave 12: Between-turn / post-prefill zero-extra-VRAM Normalized Per-Layer EWMA Dynamic Hot-Expert Residency!
    // Swaps hot UVA/NVMe LAMQ & Q4IQ experts into VRAM slots (same-size-bucket 1-to-1, 0-DIFF, zero mid-decode stalls).
    int adapt_hot_experts_ewma(int max_swaps_per_layer = 12, float ewma_decay = 0.25f,
                               float swap_margin = 1.10f, uint32_t min_cold_count = 1) {
        if (!use_dynamic_residency || vram_experts >= total_experts || vram_experts == 0) return 0;
        if (d_exp_hist == nullptr && h_exp_short.empty()) return 0;

        std::vector<uint32_t> counts(NUM_LAYERS * NUM_EXPERTS, 0);
        if (d_exp_hist != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(counts.data(), d_exp_hist, counts.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemsetAsync(d_exp_hist, 0, counts.size() * sizeof(uint32_t), stream));
        }
        // Fold any host-side short counts and clear them
        for (size_t i = 0; i < counts.size() && i < h_exp_short.size(); ++i) {
            counts[i] += h_exp_short[i];
            h_exp_short[i] = 0;
        }

        // 1. Update normalized per-layer EWMA routing frequencies (invariant to prompt length!)
        bool any_counts = false;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            double sum_c = 0.0;
            const size_t base = (size_t)l * NUM_EXPERTS;
            for (int e = 0; e < NUM_EXPERTS; ++e) sum_c += (double)counts[base + e];
            if (sum_c > 0.0) {
                any_counts = true;
                float inv_c = (float)((1.0 - (double)ewma_decay) / sum_c);
                for (int e = 0; e < NUM_EXPERTS; ++e) {
                    h_exp_ewma[base + e] = h_exp_ewma[base + e] * ewma_decay + (float)counts[base + e] * inv_c;
                }
            }
        }
        if (!any_counts) return 0;

        std::array<bool, NUM_LAYERS> dirty{};

        // 2. Safe same-size-bucket NVMe -> DDR5 (UVA) promotion (0 SSD writes, 0 buffer overflow!)
        if (nvme_cold_pct > 0 && nvme_dio_tmp) {
            struct NvmeSwap { float gain; int l, ne, de; };
            std::vector<NvmeSwap> ncands;
            for (int l = 0; l < NUM_LAYERS; ++l) {
                auto& lw = layers[l];
                const size_t base = (size_t)l * NUM_EXPERTS;
                std::vector<std::pair<float, int>> nv_list, dd_list;
                for (int e = 0; e < NUM_EXPERTS; ++e) {
                    float sc = h_exp_ewma[base + e];
                    if (lw.is_nvme[e] && counts[base + e] >= min_cold_count && sc > 1e-5f) {
                        nv_list.push_back({sc, e});
                    } else if (!lw.in_vram[e] && !lw.is_nvme[e] && stage_slot_of[l * NUM_EXPERTS + e] < 0) {
                        dd_list.push_back({sc, e});
                    }
                }
                if (nv_list.empty() || dd_list.empty()) continue;
                std::sort(dd_list.begin(), dd_list.end());
                std::sort(nv_list.begin(), nv_list.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
                std::vector<uint8_t> d_used(dd_list.size(), 0);
                int picked = 0;
                for (size_t ni = 0; ni < nv_list.size() && picked < 2; ++ni) {
                    int ne = nv_list[ni].second;
                    float ns = nv_list[ni].first;
                    size_t nsz = exp_blob_bytes(l, ne);
                    for (size_t di = 0; di < dd_list.size(); ++di) {
                        if (d_used[di]) continue;
                        float ds = dd_list[di].first;
                        if (ns <= ds * swap_margin + 1e-6f) break;
                        int de = dd_list[di].second;
                        if (!use_lamq || exp_blob_bytes(l, de) == nsz) {
                            d_used[di] = 1;
                            ncands.push_back({ns - ds, l, ne, de});
                            picked++;
                            break;
                        }
                    }
                }
            }
            if (!ncands.empty()) {
                std::sort(ncands.begin(), ncands.end(), [](const NvmeSwap& a, const NvmeSwap& b){ return a.gain > b.gain; });
                int nlim = std::min(8, (int)ncands.size());
                for (int i = 0; i < nlim; ++i) {
                    int l = ncands[i].l, ne = ncands[i].ne, de = ncands[i].de;
                    auto& lw = layers[l];
                    if (!lw.is_nvme[ne] || lw.in_vram[de] || lw.is_nvme[de]) continue;
                    size_t host_off = (size_t)(lw.h_ptrs[de] - d_exp_uva_dev);
                    uint8_t* ddr5_ptr = h_exp_uva + host_off;
                    read_nvme_blob(l, ne, ddr5_ptr, nvme_dio_tmp);
                    lw.is_nvme[ne] = false;
                    lw.is_nvme[de] = true;
                    lw.h_ptrs[ne] = d_exp_uva_dev + host_off;
                    lw.h_ptrs[de] = nullptr;
                    lw.h_ptrs_staged[ne] = d_exp_uva_dev + host_off;
                    lw.h_ptrs_staged[de] = nullptr;
                    lw.h_cold_host_ptrs[ne] = ddr5_ptr;
                    lw.h_cold_host_ptrs[de] = nullptr;
                    dirty[l] = true;
                }
            }
        }

        // 3. Same-size-bucket 1-to-1 VRAM <-> UVA swaps (ZERO extra VRAM, ZERO dynamic RAM alloc, 0-DIFF!)
        struct SwapCand { float gain; int l, he, ve; };
        std::vector<SwapCand> cands;
        cands.reserve(NUM_LAYERS * max_swaps_per_layer);
        size_t max_bsz = 0;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            auto& lw = layers[l];
            const size_t base = (size_t)l * NUM_EXPERTS;
            std::vector<std::pair<float, int>> vram_list, host_list;
            vram_list.reserve(NUM_EXPERTS);
            host_list.reserve(NUM_EXPERTS);
            for (int e = 0; e < NUM_EXPERTS; ++e) {
                float sc = h_exp_ewma[base + e];
                if (lw.in_vram[e]) {
                    vram_list.push_back({sc, e});
                } else if (!lw.is_nvme[e] && counts[base + e] >= min_cold_count && sc > 1e-5f) {
                    host_list.push_back({sc, e});
                }
            }
            if (vram_list.empty() || host_list.empty()) continue;
            std::sort(vram_list.begin(), vram_list.end());
            std::sort(host_list.begin(), host_list.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
            std::vector<uint8_t> v_used(vram_list.size(), 0);
            int picked = 0;
            for (size_t hi = 0; hi < host_list.size() && picked < max_swaps_per_layer; ++hi) {
                float hs = host_list[hi].first;
                int he = host_list[hi].second;
                size_t bsz = exp_blob_bytes(l, he);
                for (size_t vi = 0; vi < vram_list.size(); ++vi) {
                    if (v_used[vi]) continue;
                    float vs = vram_list[vi].first;
                    if (hs <= vs * swap_margin + 1e-6f) break;
                    int ve = vram_list[vi].second;
                    if (!use_lamq || exp_blob_bytes(l, ve) == bsz) {
                        v_used[vi] = 1;
                        cands.push_back({hs - vs, l, he, ve});
                        if (bsz > max_bsz) max_bsz = bsz;
                        picked++;
                        break;
                    }
                }
            }
        }

        int total_swaps = 0;
        if (!cands.empty() && h_swap_bounce && swap_bounce_cap >= max_bsz && max_bsz > 0) {
            std::sort(cands.begin(), cands.end(), [](const SwapCand& a, const SwapCand& b){ return a.gain > b.gain; });
            int max_global_swaps = use_lamq ? 48 : 32;
            int n_swaps = std::min((int)cands.size(), max_global_swaps);
            int chunk_limit = std::max(1, (int)(swap_bounce_cap / max_bsz));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            struct ExecSwap {
                int l, he, ve;
                size_t bsz, host_off;
                uint8_t* vptr;
                uint8_t* hptr_host;
                uint8_t* bounce;
                const uint8_t* staged_ptr;
            };
            std::vector<ExecSwap> execs;
            execs.reserve(chunk_limit);
            for (int base_i = 0; base_i < n_swaps; base_i += chunk_limit) {
                int end_i = std::min(n_swaps, base_i + chunk_limit);
                execs.clear();
                for (int i = base_i; i < end_i; ++i) {
                    int l = cands[i].l, he = cands[i].he, ve = cands[i].ve;
                    auto& lw = layers[l];
                    if (lw.in_vram[he] || lw.is_nvme[he] || !lw.in_vram[ve]) continue;
                    uint8_t* vptr = const_cast<uint8_t*>(lw.h_ptrs[ve]);
                    size_t host_off = (size_t)(lw.h_ptrs[he] - d_exp_uva_dev);
                    uint8_t* hptr_host = h_exp_uva + host_off;
                    uint8_t* bounce = h_swap_bounce + (size_t)execs.size() * max_bsz;
                    size_t bsz = exp_blob_bytes(l, he);
                    CUDA_CHECK(cudaMemcpyAsync(bounce, vptr, bsz, cudaMemcpyDeviceToHost, exp_copy_stream));
                    execs.push_back({l, he, ve, bsz, host_off, vptr, hptr_host, bounce, lw.h_ptrs_staged[he]});
                    dirty[l] = true;
                }
                if (execs.empty()) continue;
                CUDA_CHECK(cudaStreamSynchronize(exp_copy_stream));
                for (const auto& sw : execs) {
                    CUDA_CHECK(cudaMemcpyAsync(sw.vptr, sw.hptr_host, sw.bsz, cudaMemcpyHostToDevice, exp_copy_stream));
                }
                CUDA_CHECK(cudaStreamSynchronize(exp_copy_stream));
                for (const auto& sw : execs) {
                    memcpy(sw.hptr_host, sw.bounce, sw.bsz);
                    auto& lw = layers[sw.l];
                    lw.h_ptrs[sw.he] = sw.vptr;
                    lw.h_ptrs_staged[sw.he] = sw.vptr;
                    lw.h_ptrs[sw.ve] = d_exp_uva_dev + sw.host_off;
                    lw.h_ptrs_staged[sw.ve] = sw.staged_ptr;
                    lw.in_vram[sw.he] = true;
                    lw.in_vram[sw.ve] = false;
                    total_swaps++;
                }
            }
        }

        // 4. Upload updated pointer tables for any dirty layer (VRAM swaps or NVMe promotions)
        bool any_dirty = false;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            if (!dirty[l]) continue;
            any_dirty = true;
            auto& lw = layers[l];
            CUDA_CHECK(cudaMemcpyAsync(lw.d_exp_ptrs, lw.h_ptrs.data(), NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, exp_copy_stream));
            CUDA_CHECK(cudaMemcpyAsync(lw.d_exp_ptrs_staged, lw.h_ptrs_staged.data(), NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, exp_copy_stream));
            if (lw.d_exp_ptrs_gpu_only) {
                auto& gpu_only = lw.h_ptrs_gpu_only;
                for (int e = 0; e < NUM_EXPERTS; ++e) {
                    if (lw.in_vram[e] || (use_lamq && gpu_cold_pct == 100 && !lw.is_nvme[e])) {
                        gpu_only[e] = lw.h_ptrs[e];
                        lw.h_cold_host_ptrs[e] = nullptr;
                    } else if (!lw.is_nvme[e]) {
                        gpu_only[e] = nullptr;
                        lw.h_cold_host_ptrs[e] = h_exp_uva + (size_t)(lw.h_ptrs[e] - d_exp_uva_dev);
                    } else if (!use_lamq) {
                        gpu_only[e] = nullptr;
                        lw.h_cold_host_ptrs[e] = nullptr;
                    }
                }
                for (const auto& sl : stage_cache_slots) {
                    if (sl.layer == l && !lw.in_vram[sl.exp]) {
                        gpu_only[sl.exp] = d_exp_stage + sl.off;
                        lw.h_cold_host_ptrs[sl.exp] = nullptr;
                    }
                }
                if (use_lamq && h_lamq_ptrs_pinned) {
                    const uint8_t** pin_p = h_lamq_ptrs_pinned + (size_t)l * NUM_EXPERTS;
                    memcpy(pin_p, gpu_only.data(), NUM_EXPERTS * sizeof(uint8_t*));
                    CUDA_CHECK(cudaMemcpyAsync(lw.d_exp_ptrs_gpu_only, pin_p, NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, exp_copy_stream));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(lw.d_exp_ptrs_gpu_only, gpu_only.data(), NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, exp_copy_stream));
                }
            }
        }
        if (any_dirty) {
            static cudaEvent_t ewma_swap_done_evt = nullptr;
            if (!ewma_swap_done_evt) CUDA_CHECK(cudaEventCreateWithFlags(&ewma_swap_done_evt, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventRecord(ewma_swap_done_evt, exp_copy_stream));
            CUDA_CHECK(cudaStreamWaitEvent(stream, ewma_swap_done_evt, 0));
            update_stage_decode_cache_incremental();
        }
        rebalance_epoch++;
        return total_swaps;
    }

    // Online LFU/LRU expert residency promotion: swap hot host experts into VRAM between requests!
    int rebalance_experts(int max_swaps_per_layer = 6) {
        if (use_dynamic_residency && vram_experts < total_experts) return adapt_hot_experts_ewma(max_swaps_per_layer, 0.70f, 1.15f, 1);
        if (!use_dynamic_residency || d_exp_hist == nullptr || vram_experts >= total_experts || vram_experts == 0) return 0;
        std::vector<uint32_t> cnts(NUM_LAYERS * NUM_EXPERTS, 0);
        CUDA_CHECK(cudaMemcpy(cnts.data(), d_exp_hist, cnts.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        int total_swaps = 0;
        std::vector<uint8_t> tmp_buf;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            auto& lw = layers[l];
            std::vector<std::pair<uint32_t, int>> vram_list, host_list;
            for (int e = 0; e < NUM_EXPERTS; ++e) {
                uint32_t c = cnts[l * NUM_EXPERTS + e];
                if (lw.in_vram[e]) vram_list.push_back({c, e});
                else               host_list.push_back({c, e});
            }
            if (vram_list.empty() || host_list.empty()) continue;
            std::sort(vram_list.begin(), vram_list.end()); // ascending (coldest VRAM first)
            std::sort(host_list.begin(), host_list.end(), [](auto& a, auto& b){ return a.first > b.first; }); // descending (hottest host first)
            size_t bsz = lw.blob_bytes;
            if (tmp_buf.size() < bsz) tmp_buf.resize(bsz);
            int lim = std::min({max_swaps_per_layer, (int)vram_list.size(), (int)host_list.size()});
            bool layer_dirty = false;
            for (int k = 0; k < lim; ++k) {
                uint32_t hc = host_list[k].first, vc = vram_list[k].first;
                if (hc < 8 || hc < vc * 2 + 4) break;
                int he = host_list[k].second, ve = vram_list[k].second;
                // Swap bytes between d_exp_vram slot (ve) and h_exp_uva slot (he)
                uint8_t* vptr = const_cast<uint8_t*>(lw.h_ptrs[ve]);
                size_t host_off = (size_t)(lw.h_ptrs[he] - d_exp_uva_dev);
                uint8_t* hptr_host = h_exp_uva + host_off;
                const uint8_t* staged_ptr = lw.h_ptrs_staged[he];
                CUDA_CHECK(cudaMemcpy(tmp_buf.data(), vptr, bsz, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(vptr, hptr_host, bsz, cudaMemcpyHostToDevice));
                memcpy(hptr_host, tmp_buf.data(), bsz);
                // Update pointer tables
                lw.h_ptrs[he] = vptr;
                lw.h_ptrs_staged[he] = vptr;
                lw.h_ptrs[ve] = d_exp_uva_dev + host_off;
                lw.h_ptrs_staged[ve] = staged_ptr;
                lw.in_vram[he] = true;
                lw.in_vram[ve] = false;
                layer_dirty = true;
                total_swaps++;
            }
            if (layer_dirty) {
                CUDA_CHECK(cudaMemcpy(lw.d_exp_ptrs, lw.h_ptrs.data(), NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(lw.d_exp_ptrs_staged, lw.h_ptrs_staged.data(), NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice));
                if (lw.d_exp_ptrs_gpu_only) {
                    std::array<const uint8_t*, NUM_EXPERTS> gpu_only{};
                    for (int e = 0; e < NUM_EXPERTS; ++e) {
                        if (lw.in_vram[e]) {
                            gpu_only[e] = lw.h_ptrs[e];
                            lw.h_cold_host_ptrs[e] = nullptr;
                        } else if (!lw.is_nvme[e]) {
                            gpu_only[e] = nullptr;
                            lw.h_cold_host_ptrs[e] = h_exp_uva + (size_t)(lw.h_ptrs[e] - d_exp_uva_dev);
                        } else {
                            gpu_only[e] = nullptr;
                            lw.h_cold_host_ptrs[e] = nullptr;
                        }
                    }
                    CUDA_CHECK(cudaMemcpy(lw.d_exp_ptrs_gpu_only, gpu_only.data(), NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice));
                }
            }
        }
        if (total_swaps > 0) {
            // Invalidate captured CUDA graphs so next decode step uses updated expert pointers?
            // Actually d_exp_ptrs is dereferenced inside the kernel, so device pointer array address is unchanged!
            // Graphs remain 100% valid with ZERO recapture overhead!
        }
        return total_swaps;
    }

    void dump_expert_profile(const std::string& path) {
        if (!d_exp_hist) return;
        std::vector<uint32_t> h(NUM_LAYERS * NUM_EXPERTS);
        CUDA_CHECK(cudaMemcpy(h.data(), d_exp_hist, h.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        FILE* f = fopen(path.c_str(), "wb");
        if (!f) { fprintf(stderr, "Cannot write %s\n", path.c_str()); return; }
        uint32_t magic = 0x50453451u; // "Q4EP"
        fwrite(&magic, 4, 1, f);
        fwrite(h.data(), 4, h.size(), f);
        fclose(f);
        uint64_t tot = 0; for (auto c : h) tot += c;
        printf("Dumped measured expert profile (%s, total routing hits=%llu)\n", path.c_str(), (unsigned long long)tot);
    }
    void profile_step_latency() {
        auto bench = [&](const char* name, auto fn, int iters) {
            for (int i = 0; i < 3; ++i) fn();
            CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaEvent_t e0, e1;
            CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
            CUDA_CHECK(cudaEventRecord(e0, stream));
            for (int i = 0; i < iters; ++i) fn();
            CUDA_CHECK(cudaEventRecord(e1, stream));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
            printf("  [PROFILE] %-22s: %.3f ms\n", name, ms / iters);
        };
        int p0 = 64;
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &p0, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &p0, sizeof(int), cudaMemcpyHostToDevice, stream));
        if (graph_t1_dense) {
            bench("T=1 dense (graph)",  [&]() { CUDA_CHECK(cudaGraphLaunch(graph_t1_dense, stream)); }, 30);
        } else if (graph_t1_ple_l0 && graph_t1_ple_tail_dense) {
            bench("T=1 PLE-split (graph)", [&]() {
                CUDA_CHECK(cudaGraphLaunch(graph_t1_ple_l0, stream));
                CUDA_CHECK(cudaGraphLaunch(graph_t1_ple_tail_dense, stream));
            }, 30);
            for (int k = 0; k < TV_PLE_N; ++k) {
                if (graph_tv_ple_l0[k] && graph_tv_ple_tail_dense[k]) {
                    char lbl[48];
                    snprintf(lbl, sizeof(lbl), "T=%d verify PLE-split (graph)", TV_PLE_B[k]);
                    bench(lbl, [&, k]() {
                        CUDA_CHECK(cudaGraphLaunch(graph_tv_ple_l0[k], stream));
                        CUDA_CHECK(cudaGraphLaunch(graph_tv_ple_tail_dense[k], stream));
                    }, 20);
                }
            }
        } else {
            bench("T=1 dense (eager)",  [&]() { forward_target_body(1, false, false, d_pos, 0, true); }, 10);
        }
        if (graph_t8_dense) bench("T=8 verify (graph)", [&]() { CUDA_CHECK(cudaGraphLaunch(graph_t8_dense, stream)); }, 20);
        if (graph_t16_dense) bench("T=16 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t16_dense, stream)); }, 15);
        if (graph_t32_dense) bench("T=32 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t32_dense, stream)); }, 10);
        if (graph_t64_dense) bench("T=64 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t64_dense, stream)); }, 10);
        if (graph_t128_dense) bench("T=128 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t128_dense, stream)); }, 8);
        if (has_dflash) {
            bench("DFlash2 draft (graph)", [&]() { CUDA_CHECK(cudaGraphLaunch(graph_df_draft, stream)); }, 50);
            bench("DF+Verify mega (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_df_verify_dense, stream)); }, 20);
            bench("commit(acc=5, graph)",  [&]() { CUDA_CHECK(cudaGraphLaunch(graph_commit[4], stream)); }, 30);
        }
        reset_state();
    }

    // ========================================================================
    // DFlash2 Context Commit + Draft Block (165 MiB VRAM + 0-VRAM UVA codebooks!)
    // ========================================================================
    void dflash2_commit_ctx(int n_tok, const int* pos_ptr, int base_pos_imm, int taps_off = 0) {
        if (!has_dflash || n_tok <= 0) return;
        const __nv_bfloat16* taps_ptr = d_df_taps + (size_t)taps_off * 10240;
        bool need_q8 = (n_tok <= 64);
        if (need_q8) k_quantize_bf16_to_q8_1<<<dim3(n_tok, 10240 / 128), 128, 0, stream>>>(taps_ptr, d_df_q8_10240, 10240);
        matmul_iq(df_fc, taps_ptr, need_q8 ? d_df_q8_10240 : nullptr, d_df_ctx_h, n_tok, false);
        k_df_plain_rmsnorm_q8<<<n_tok, 256, 0, stream>>>(d_df_ctx_h, df_hnorm, d_df_ctx_h, need_q8 ? d_df_q8_2048 : nullptr);
        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            // Rows 2048..2560 of df_layers[l].qkv are K[256] + V[256] = 512 rows!
            GMat kv_m = df_layers[l].qkv.slice_rows(2048, 512);
            matmul_iq(kv_m, d_df_ctx_h, need_q8 ? d_df_q8_2048 : nullptr, d_df_ctx_kv, n_tok, false);
            k_df_store_ctx_kv<<<dim3(n_tok, 2), 128, 0, stream>>>(
                d_df_ctx_kv, df_layers[l].k_norm, d_df_k_cache[l], d_df_v_cache[l], pos_ptr, base_pos_imm);
        }
        if (pos_ptr == nullptr) df_ctx_len = base_pos_imm + n_tok;
    }

    void dflash2_draft_body(const int* ctx_len_ptr, int ctx_len_imm) {
        if (!embed_on_demand) {
            k_df_embed_block_iq<<<8, 256, 0, stream>>>(d_df_anchor, d_embed, d_df_x);
        }
        k_df_plain_rmsnorm_q8<<<8, 256, 0, stream>>>(d_df_x, df_layers[0].in_norm, d_df_xn, nullptr);

        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            const auto& dl = df_layers[l];
            GMat ac_m{reinterpret_cast<const uint8_t*>(dl.aconv_proj), GGML_TYPE_BF16, 512, 2048, 4096, 512*4096, false};
            matmul_iq(ac_m, d_df_xn, nullptr, d_df_coeffs, 8, false);
            k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_xn, d_df_coeffs, dl.aconv_base, d_df_c1, d_df_q8_2048, 0);

            matmul_iq(dl.qkv, d_df_c1, d_df_q8_2048, d_df_qkv, 8, false, true);
            k_df_attn_q8<<<dim3(8, 16), 128, 0, stream>>>(
                d_df_qkv, dl.q_norm, dl.k_norm, d_df_k_cache[l], d_df_v_cache[l], d_df_attn, ctx_len_ptr, ctx_len_imm);
            k_quantize_bf16_to_q8_1<<<dim3(8, 2048 / 128), 128, 0, stream>>>(d_df_attn, d_df_q8_2048, 2048);
            matmul_iq(dl.o, d_df_attn, d_df_q8_2048, d_df_o, 8, false, true);

            k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_o, d_df_coeffs, dl.aconv_base, d_df_c1, nullptr, 1);
            k_df_add_rmsnorm_q8<<<8, 256, 0, stream>>>(d_df_c1, d_df_x, dl.post_norm, d_df_xn, nullptr);

            GMat mc_m{reinterpret_cast<const uint8_t*>(dl.mconv_proj), GGML_TYPE_BF16, 512, 2048, 4096, 512*4096, false};
            matmul_iq(mc_m, d_df_xn, nullptr, d_df_coeffs, 8, false);
            k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_xn, d_df_coeffs, dl.mconv_base, d_df_c1, d_df_q8_2048, 0);
            matmul_iq(dl.gu, d_df_c1, d_df_q8_2048, d_df_gu, 8, false, true);
            k_df_swiglu_6144_q8<<<dim3(8, 192), 32, 0, stream>>>(d_df_gu, d_df_q8_6144);
            matmul_iq(dl.dn, nullptr, d_df_q8_6144, d_df_dn, 8, false, true);

            k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_dn, d_df_coeffs, dl.mconv_base, d_df_c1, nullptr, 1);
            const __nv_bfloat16* next_n = (l + 1 < DF_NUM_LAYERS) ? df_layers[l + 1].in_norm : df_norm;
            k_df_add_rmsnorm_q8<<<8, 256, 0, stream>>>(d_df_c1, d_df_x, next_n, d_df_xn, (l + 1 == DF_NUM_LAYERS) ? d_df_q8_2048 : nullptr);
        }

        // Wave 4: Coalesced INT8-TC DFlash2 Top-16 LM-Head (0.38 ms on Q4_0 copy, 0.58 ms on packed Q6_K!)
        if (d_df_lm_q4 != nullptr) {
            k_df_lmhead_topk16_stage1_packed<GGML_TYPE_Q4_0><<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(
                d_df_lm_q4, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, df_vocab_limit);
        } else if (w_lm_head.is_s8tc) {
            #define CALL_DFLM_P(GT) k_df_lmhead_topk16_stage1_packed<GT><<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, df_vocab_limit)
            DISPATCH_S8TC_TYPE(w_lm_head.gtype, CALL_DFLM_P);
            #undef CALL_DFLM_P
        } else {
            switch (w_lm_head.gtype) {
                case GGML_TYPE_Q6_K:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q6_K>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                case GGML_TYPE_Q8_0:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q8_0>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                case GGML_TYPE_Q4_K:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q4_K>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                case GGML_TYPE_Q5_K:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q5_K>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                case GGML_TYPE_IQ4_XS: k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_IQ4_XS><<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                default: fprintf(stderr, "Unsupported lm_head gtype %u\n", w_lm_head.gtype); std::exit(1);
            }
        }
        k_df_lmhead_topk16_stage2_iq<<<7, 128, 0, stream>>>(d_df_part_v, d_df_part_i, d_df_top16_v, d_df_top16_i);

        GMat hp_m{reinterpret_cast<const uint8_t*>(df_sel_hproj), GGML_TYPE_BF16, 256, 2048, 4096, 256*4096, false};
        matmul_iq(hp_m, d_df_xn + HIDDEN_SIZE, nullptr, d_df_hproj, 7, false);
        k_df_selector_greedy_iq<<<1, 512, 0, stream>>>(
            d_df_anchor, d_df_top16_i, d_df_top16_v, d_df_hproj, d_df_pred_cb, d_df_succ_cb, d_df_block, d_df_probs);
    }

    // ========================================================================
    // Capture CUDA Graphs for Zero-Overhead T=1/8/16/32/64 and DFlash2!
    // ========================================================================
    void capture_graphs() {
        auto clr = [](cudaGraphExec_t& g) { if (g) { cudaGraphExecDestroy(g); g = nullptr; } };
        clr(graph_t1_dense);         clr(graph_t1_sparse);
        clr(graph_t1_ple_l0);        clr(graph_t1_ple_tail_dense); clr(graph_t1_ple_tail_sparse);
        clr(graph_t1_ple_tail_topk32_dense); clr(graph_t1_ple_tail_topk32_sparse);
        for (int k = 0; k < TV_PLE_N; ++k) {
            clr(graph_tv_ple_l0[k]); clr(graph_tv_ple_tail_dense[k]); clr(graph_tv_ple_tail_sparse[k]);
            clr(graph_tv_ple_tail_topk32_dense[k]); clr(graph_tv_ple_tail_topk32_sparse[k]);
        }
        clr(graph_t8_dense);         clr(graph_t8_sparse);
        clr(graph_t16_dense);        clr(graph_t16_sparse);
        clr(graph_t32_dense);        clr(graph_t32_sparse);
        clr(graph_t64_dense);        clr(graph_t64_sparse);
        clr(graph_t128_dense);       clr(graph_t128_sparse);
        clr(graph_df_draft);
        clr(graph_df_verify_dense);  clr(graph_df_verify_sparse);
        for (int i = 0; i < 8; ++i) clr(graph_commit[i]);
        for (int l = 0; l < NUM_LAYERS; ++l) {
            if (l % 4 != 3) {
                for (int mb = 0; mb < 9; ++mb) g_l_pre[mb * 2 + 1][l] = nullptr;
            }
            for (int m = 0; m < 18; ++m) clr(g_l_pre[m][l]);
            for (int m = 0; m < 9; ++m) clr(g_l_lamq_sh[m][l]);
            for (int m = 0; m < 9; ++m) clr(g_l_moe[m][l]);
        }
        layer_graphs_captured = false;
        lamq_layer_graphs_captured = false;

        auto cap = [&](auto fn) -> cudaGraphExec_t {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ex = nullptr;
            in_graph_capture = true;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            fn();
            CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            in_graph_capture = false;
            CUDA_CHECK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
            return ex;
        };
        reset_state();
        int64_t dummy[256];
        for (int i = 0; i < 256; ++i) dummy[i] = 1;
        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, dummy, (size_t)max_verify_T * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        forward_target_body(1, false, false, d_pos, 0, true);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        reset_state();

        bool any_cpu_cold_layer = false;
        if (!use_lamq && use_cpu_cold_moe && vram_experts < total_experts) {
            for (int l = 0; l < NUM_LAYERS; ++l) {
                if (layers[l].gu_type == GGML_TYPE_Q4_K && layers[l].dn_type == GGML_TYPE_Q4_K) {
                    any_cpu_cold_layer = true;
                    break;
                }
            }
        }
        if (ple_on_demand && !embed_on_demand && !use_lamq && !any_cpu_cold_layer) {
            // GB10 / sm_121a split-graph decode & verify: L0 graph overlaps host PLE Q5_1 lookup,
            // then L1..39 + LM-Head run in a single zero-launch-overhead CUDA Graph!
            graph_t1_ple_l0          = cap([&]() { forward_target_body(1, false, false, d_pos, 0, false, false, nullptr, nullptr, nullptr, 0, 1); });
            graph_t1_ple_tail_dense  = cap([&]() { forward_target_body(1, false, false, d_pos, 0, true,  false, nullptr, nullptr, nullptr, 1, NUM_LAYERS); });
            graph_t1_ple_tail_sparse = cap([&]() { forward_target_body(1, false, true,  d_pos, 0, true,  false, nullptr, nullptr, nullptr, 1, NUM_LAYERS); });
            if (w_lm_head.is_s8tc) {
                graph_t1_ple_tail_topk32_dense  = cap([&]() { forward_target_body(1, false, false, d_pos, 0, true, false, nullptr, nullptr, nullptr, 1, NUM_LAYERS, true); });
                graph_t1_ple_tail_topk32_sparse = cap([&]() { forward_target_body(1, false, true,  d_pos, 0, true, false, nullptr, nullptr, nullptr, 1, NUM_LAYERS, true); });
            }
            for (int k = 0; k < TV_PLE_N; ++k) {
                int tb = TV_PLE_B[k];
                if (tb <= max_verify_T) {
                    graph_tv_ple_l0[k]          = cap([&, tb]() { forward_target_body(tb, true, false, d_pos, 0, false, false, nullptr, nullptr, nullptr, 0, 1); });
                    graph_tv_ple_tail_dense[k]  = cap([&, tb]() { forward_target_body(tb, true, false, d_pos, 0, true,  false, nullptr, nullptr, nullptr, 1, NUM_LAYERS); });
                    graph_tv_ple_tail_sparse[k] = cap([&, tb]() { forward_target_body(tb, true, true,  d_pos, 0, true,  false, nullptr, nullptr, nullptr, 1, NUM_LAYERS); });
                    if (w_lm_head.is_s8tc) {
                        graph_tv_ple_tail_topk32_dense[k]  = cap([&, tb]() { forward_target_body(tb, true, false, d_pos, 0, true, false, nullptr, nullptr, nullptr, 1, NUM_LAYERS, true); });
                        graph_tv_ple_tail_topk32_sparse[k] = cap([&, tb]() { forward_target_body(tb, true, true,  d_pos, 0, true, false, nullptr, nullptr, nullptr, 1, NUM_LAYERS, true); });
                    }
                }
            }
        }
        if (!ple_on_demand) {
            graph_t1_dense  = cap([&]() { forward_target_body(1, false, false, d_pos, 0, true); });
            graph_t1_sparse = cap([&]() { forward_target_body(1, false, true,  d_pos, 0, true); });
            graph_t8_dense  = cap([&]() { forward_target_body(8, true,  false, d_pos, 0, true); });
            graph_t8_sparse = cap([&]() { forward_target_body(8, true,  true,  d_pos, 0, true); });
            if (max_verify_T >= 16) {
                graph_t16_dense  = cap([&]() { forward_target_body(16, true, false, d_pos, 0, true); });
                graph_t16_sparse = cap([&]() { forward_target_body(16, true, true,  d_pos, 0, true); });
            }
            if (max_verify_T >= 32) {
                graph_t32_dense  = cap([&]() { forward_target_body(32, true, false, d_pos, 0, true); });
                graph_t32_sparse = cap([&]() { forward_target_body(32, true, true,  d_pos, 0, true); });
            }
            if (max_verify_T >= 64) {
                graph_t64_dense  = cap([&]() { forward_target_body(64, true, false, d_pos, 0, true); });
                graph_t64_sparse = cap([&]() { forward_target_body(64, true, true,  d_pos, 0, true); });
            }
            if (max_verify_T >= 128) {
                graph_t128_dense  = cap([&]() { forward_target_body(128, true, false, d_pos, 0, true); });
                graph_t128_sparse = cap([&]() { forward_target_body(128, true, true,  d_pos, 0, true); });
            }
        }
        if (has_dflash) {
            graph_df_draft = cap([&]() { dflash2_draft_body(d_df_ctx_len, 0); });
            int vt = df_verify_T;
            if (!ple_on_demand) {
            graph_df_verify_dense = cap([&, vt]() {
                dflash2_draft_body(d_df_ctx_len, 0);
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, d_df_block, vt * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
                forward_target_body(vt, true, false, d_pos, 0, true);
                k_df_pack_step_res<<<1, 32, 0, stream>>>(d_out_ids, d_df_block, d_step_out, vt);
            });
            graph_df_verify_sparse = cap([&, vt]() {
                dflash2_draft_body(d_df_ctx_len, 0);
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, d_df_block, vt * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
                forward_target_body(vt, true, true, d_pos, 0, true);
                k_df_pack_step_res<<<1, 32, 0, stream>>>(d_out_ids, d_df_block, d_step_out, vt);
            });
            }
        }
        for (int n_acc = 1; n_acc <= 8; ++n_acc) {
            graph_commit[n_acc - 1] = cap([&, n_acc]() { commit_verify_state_body(n_acc, d_pos, 0); });
        }
        if (!use_lamq && use_cpu_cold_moe && vram_experts < total_experts) {
            static constexpr int LG_B[5] = {1, 2, 4, 6, 8};
            for (int l = 0; l < NUM_LAYERS; ++l) {
                if (layers[l].gu_type != GGML_TYPE_Q4_K || layers[l].dn_type != GGML_TYPE_Q4_K) continue;
                for (int mb = 0; mb < 5; ++mb) {
                    int bsz = LG_B[mb];
                    bool isv = (bsz > 1);
                    g_l_pre[mb * 2 + 0][l] = cap([&, l, bsz, isv]() {
                        double dummy_pt0 = 0.0;
                        run_layer_pre_canonical(l, bsz, isv, false, true, true, d_pos, 0, false, true, true, false, dummy_pt0);
                    });
                    if (l % 4 == 3) {
                        g_l_pre[mb * 2 + 1][l] = cap([&, l, bsz, isv]() {
                            double dummy_pt0 = 0.0;
                            run_layer_pre_canonical(l, bsz, isv, true, true, true, d_pos, 0, false, true, true, false, dummy_pt0);
                        });
                    } else {
                        g_l_pre[mb * 2 + 1][l] = g_l_pre[mb * 2 + 0][l];
                    }
                    g_l_moe[mb][l] = cap([&, l, bsz]() {
                        bool dummy_busy = false;
                        run_layer_moe_canonical(l, bsz, true, true, true, false, dummy_busy);
                    });
                }
            }
            layer_graphs_captured = true;
        } else if (use_lamq && vram_experts < total_experts) {
            static constexpr int LG_B[9] = {1, 2, 4, 6, 8, 16, 32, 64, 128};
            const bool need_mirror = (exp_direct_fd >= 0);
            for (int l = 0; l < NUM_LAYERS; ++l) {
                for (int mb = 0; mb < 9; ++mb) {
                    int bsz = LG_B[mb];
                    if (bsz > max_verify_T) continue;
                    bool isv = (bsz > 1);
                    g_l_pre[mb * 2 + 0][l] = cap([&, l, bsz, isv, need_mirror]() {
                        double dummy_pt0 = 0.0;
                        run_layer_pre_canonical(l, bsz, isv, false, true, true, d_pos, 0, false, need_mirror, true, false, dummy_pt0);
                    });
                    if (l % 4 == 3) {
                        g_l_pre[mb * 2 + 1][l] = cap([&, l, bsz, isv, need_mirror]() {
                            double dummy_pt0 = 0.0;
                            run_layer_pre_canonical(l, bsz, isv, true, true, true, d_pos, 0, false, need_mirror, true, false, dummy_pt0);
                        });
                    } else {
                        g_l_pre[mb * 2 + 1][l] = g_l_pre[mb * 2 + 0][l];
                    }
                    g_l_lamq_sh[mb][l] = cap([&, l, bsz]() {
                        run_layer_shared_expert_canonical(l, bsz, true, true, false);
                    });
                    g_l_moe[mb][l] = cap([&, l, bsz]() {
                        bool dummy_busy = false;
                        run_layer_routed_moe_canonical(l, bsz, true, true, true, false, dummy_busy, false);
                    });
                }
            }
            if (d_lamq_miss_ptrs != nullptr) {
                for (int mb = 0; mb < 9; ++mb) {
                    int bsz = LG_B[mb];
                    if (bsz > max_verify_T) continue;
                    if (g_lamq_moe_miss[mb]) { cudaGraphExecDestroy(g_lamq_moe_miss[mb]); g_lamq_moe_miss[mb] = nullptr; }
                    g_lamq_moe_miss[mb] = cap([&, bsz]() {
                        bool dummy_busy = false;
                        run_layer_routed_moe_canonical(0, bsz, true, true, true, false, dummy_busy, true, d_lamq_miss_ptrs);
                    });
                }
            }
            lamq_layer_graphs_captured = true;
        }
        graphs_captured = true;
        printf("CUDA Graphs captured (T=1..%d dense+sparse, pf_chunk=%d, commit[1..8]%s, df_vocab=%d)!\n",
               max_verify_T, pf_chunk, has_dflash ? ", DFlash2+Verify mega" : "", df_vocab_limit);
    }

    // ========================================================================
    // P1: Bounded Cross-Request Prefix Cache (<= 128 MiB host RAM, 0 extra VRAM)
    // ========================================================================
    static constexpr size_t PREFIX_CACHE_MAX_BYTES = 128ULL << 20;
    struct PrefixCacheEntry {
        bool valid = false;
        std::vector<int64_t> tokens;
        int64_t next_tok = 0;
        int pos = 0;
        int df_ctx_len_saved = 0;
        size_t bytes = 0;
        int64_t ple_prev[2] = {PLE_EOS_ID, PLE_EOS_ID};
        std::vector<uint16_t> ple_conv;
        std::vector<float> gdn_state;
        std::vector<float> gdn_conv;
        std::vector<uint16_t> idx_tail;
        std::vector<uint8_t> k_cache, v_cache;
        std::vector<uint16_t> k_scales, v_scales;
        std::vector<int8_t> idx_k_grp;
        std::vector<float> idx_k_sc;
        std::vector<uint16_t> df_k, df_v;
        std::vector<uint16_t> last_mixed;
        std::vector<block_q8_1> last_q8_2048;
    };
    PrefixCacheEntry prefix_cache;
    bool use_prefix_cache = true;
    uint64_t prefix_cache_hits = 0;
    uint64_t prefix_cache_misses = 0;

    size_t kv_token_bytes_per_layer() const {
        if (kv_mode == 0) return 2ULL * 256ULL * sizeof(__nv_bfloat16);
        if (kv_mode == 1) return 2ULL * 256ULL * sizeof(int8_t);
        return 2ULL * 128ULL * sizeof(uint8_t);
    }

    size_t prefix_snapshot_bytes(int pos, int df_len) const {
        size_t b = 0;
        b += 9ULL * HC_DIM * sizeof(uint16_t);
        b += 30ULL * 32ULL * 128ULL * 128ULL * sizeof(float);
        b += 30ULL * 3ULL * GDN_QKV_DIM * sizeof(float);
        b += (size_t)NUM_QSA_LAYERS * 3ULL * 128ULL * sizeof(uint16_t);
        size_t kv_b = (size_t)pos * kv_token_bytes_per_layer();
        b += (size_t)NUM_QSA_LAYERS * 2ULL * kv_b;
        if (kv_mode != 0) {
            b += (size_t)NUM_QSA_LAYERS * 2ULL * (size_t)pos * 2ULL * 8ULL * sizeof(uint16_t);
        }
        size_t n_grp = (size_t)((pos + 3) / 4);
        b += (size_t)NUM_QSA_LAYERS * n_grp * (128ULL + sizeof(float));
        if (has_dflash) {
            size_t df_s = (size_t)std::min(df_len, DF_SLIDING_WIN);
            b += (size_t)DF_NUM_LAYERS * 2ULL * df_s * 2ULL * 128ULL * sizeof(uint16_t);
        }
        b += (size_t)HIDDEN_SIZE * sizeof(uint16_t);
        b += (size_t)(HIDDEN_SIZE / 32) * sizeof(block_q8_1);
        return b;
    }

    void save_prefix_cache(const std::vector<int64_t>& ids, int64_t next_tok) {
        int P = (int)ids.size();
        size_t need = prefix_snapshot_bytes(P, df_ctx_len);
        if (P < 64 || need > PREFIX_CACHE_MAX_BYTES) return;
        PrefixCacheEntry& c = prefix_cache;
        c.valid = false;
        c.tokens = ids;
        c.next_tok = next_tok;
        c.pos = cur_pos;
        c.df_ctx_len_saved = df_ctx_len;
        c.bytes = need;
        CUDA_CHECK(cudaMemcpyAsync(c.ple_prev, d_ple_prev, 2 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
        c.ple_conv.resize(9ULL * HC_DIM);
        CUDA_CHECK(cudaMemcpyAsync(c.ple_conv.data(), d_ple_conv_state, c.ple_conv.size() * 2, cudaMemcpyDeviceToHost, stream));
        constexpr size_t gdn_l = 32ULL * 128ULL * 128ULL;
        constexpr size_t conv_l = 3ULL * GDN_QKV_DIM;
        c.gdn_state.resize(30ULL * gdn_l);
        c.gdn_conv.resize(30ULL * conv_l);
        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMemcpyAsync(c.gdn_state.data() + i * gdn_l, d_gdn_state[i], gdn_l * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(c.gdn_conv.data() + i * conv_l, d_gdn_conv_state[i], conv_l * sizeof(float), cudaMemcpyDeviceToHost, stream));
        }
        c.idx_tail.resize((size_t)NUM_QSA_LAYERS * 3ULL * 128ULL);
        size_t kv_b = (size_t)P * kv_token_bytes_per_layer();
        c.k_cache.resize((size_t)NUM_QSA_LAYERS * kv_b);
        c.v_cache.resize((size_t)NUM_QSA_LAYERS * kv_b);
        size_t sc_elems = (kv_mode != 0) ? ((size_t)P * 2ULL * 8ULL) : 0ULL;
        c.k_scales.resize((size_t)NUM_QSA_LAYERS * sc_elems);
        c.v_scales.resize((size_t)NUM_QSA_LAYERS * sc_elems);
        size_t n_grp = (size_t)((P + 3) / 4);
        c.idx_k_grp.resize((size_t)NUM_QSA_LAYERS * n_grp * 128ULL);
        c.idx_k_sc.resize((size_t)NUM_QSA_LAYERS * n_grp);
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            CUDA_CHECK(cudaMemcpyAsync(c.idx_tail.data() + q * 3ULL * 128ULL, d_idx_tail[q], 3ULL * 128ULL * 2, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(c.k_cache.data() + q * kv_b, d_k_cache[q], kv_b, cudaMemcpyDefault, stream));
            CUDA_CHECK(cudaMemcpyAsync(c.v_cache.data() + q * kv_b, d_v_cache[q], kv_b, cudaMemcpyDefault, stream));
            if (sc_elems > 0) {
                CUDA_CHECK(cudaMemcpyAsync(c.k_scales.data() + q * sc_elems, d_k_scales[q], sc_elems * 2, cudaMemcpyDefault, stream));
                CUDA_CHECK(cudaMemcpyAsync(c.v_scales.data() + q * sc_elems, d_v_scales[q], sc_elems * 2, cudaMemcpyDefault, stream));
            }
            if (n_grp > 0) {
                CUDA_CHECK(cudaMemcpyAsync(c.idx_k_grp.data() + q * n_grp * 128ULL, d_idx_k_grp[q], n_grp * 128ULL, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(c.idx_k_sc.data() + q * n_grp, d_idx_k_sc[q], n_grp * sizeof(float), cudaMemcpyDeviceToHost, stream));
            }
        }
        if (has_dflash) {
            size_t df_s = (size_t)std::min(df_ctx_len, DF_SLIDING_WIN);
            size_t df_e = df_s * 2ULL * 128ULL;
            c.df_k.resize((size_t)DF_NUM_LAYERS * df_e);
            c.df_v.resize((size_t)DF_NUM_LAYERS * df_e);
            if (df_e > 0) {
                for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                    CUDA_CHECK(cudaMemcpyAsync(c.df_k.data() + l * df_e, d_df_k_cache[l], df_e * 2, cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(c.df_v.data() + l * df_e, d_df_v_cache[l], df_e * 2, cudaMemcpyDeviceToHost, stream));
                }
            }
        }
        c.last_mixed.resize(HIDDEN_SIZE);
        c.last_q8_2048.resize(HIDDEN_SIZE / 32);
        CUDA_CHECK(cudaMemcpyAsync(c.last_mixed.data(), d_mixed, HIDDEN_SIZE * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(c.last_q8_2048.data(), d_q8_2048, (HIDDEN_SIZE / 32) * sizeof(block_q8_1), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        c.valid = true;
    }

    void restore_prefix_cache() {
        const PrefixCacheEntry& c = prefix_cache;
        int P = c.pos;
        cur_pos = P;
        df_ctx_len = c.df_ctx_len_saved;
        spec_guard.reset(P);
        CUDA_CHECK(cudaMemcpyAsync(d_ple_prev, c.ple_prev, 2 * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_state, c.ple_conv.data(), c.ple_conv.size() * 2, cudaMemcpyHostToDevice, stream));
        constexpr size_t gdn_l = 32ULL * 128ULL * 128ULL;
        constexpr size_t conv_l = 3ULL * GDN_QKV_DIM;
        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMemcpyAsync(d_gdn_state[i], c.gdn_state.data() + i * gdn_l, gdn_l * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_gdn_conv_state[i], c.gdn_conv.data() + i * conv_l, conv_l * sizeof(float), cudaMemcpyHostToDevice, stream));
        }
        size_t kv_b = (size_t)P * kv_token_bytes_per_layer();
        size_t sc_elems = (kv_mode != 0) ? ((size_t)P * 2ULL * 8ULL) : 0ULL;
        size_t n_grp = (size_t)((P + 3) / 4);
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            CUDA_CHECK(cudaMemcpyAsync(d_idx_tail[q], c.idx_tail.data() + q * 3ULL * 128ULL, 3ULL * 128ULL * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_k_cache[q], c.k_cache.data() + q * kv_b, kv_b, cudaMemcpyDefault, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_v_cache[q], c.v_cache.data() + q * kv_b, kv_b, cudaMemcpyDefault, stream));
            if (sc_elems > 0) {
                CUDA_CHECK(cudaMemcpyAsync(d_k_scales[q], c.k_scales.data() + q * sc_elems, sc_elems * 2, cudaMemcpyDefault, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_v_scales[q], c.v_scales.data() + q * sc_elems, sc_elems * 2, cudaMemcpyDefault, stream));
            }
            if (n_grp > 0) {
                CUDA_CHECK(cudaMemcpyAsync(d_idx_k_grp[q], c.idx_k_grp.data() + q * n_grp * 128ULL, n_grp * 128ULL, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_idx_k_sc[q], c.idx_k_sc.data() + q * n_grp, n_grp * sizeof(float), cudaMemcpyHostToDevice, stream));
            }
        }
        if (has_dflash) {
            size_t df_s = (size_t)std::min(df_ctx_len, DF_SLIDING_WIN);
            size_t df_e = df_s * 2ULL * 128ULL;
            if (df_e > 0) {
                for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                    CUDA_CHECK(cudaMemcpyAsync(d_df_k_cache[l], c.df_k.data() + l * df_e, df_e * 2, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(d_df_v_cache[l], c.df_v.data() + l * df_e, df_e * 2, cudaMemcpyHostToDevice, stream));
                }
            }
        }
        if (c.last_mixed.size() == HIDDEN_SIZE) {
            CUDA_CHECK(cudaMemcpyAsync(d_mixed, c.last_mixed.data(), HIDDEN_SIZE * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
        }
        if (c.last_q8_2048.size() == (HIDDEN_SIZE / 32)) {
            CUDA_CHECK(cudaMemcpyAsync(d_q8_2048, c.last_q8_2048.data(), (HIDDEN_SIZE / 32) * sizeof(block_q8_1), cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_out_ids, &c.next_tok, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &cur_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &df_ctx_len, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // ========================================================================
    // High-Level Prefill & Generation Loops (nospec, dflash2, hybrid!)
    // ========================================================================
    int64_t prefill(const std::vector<int64_t>& ids) {
        if (const char* epc = std::getenv("ZAKO_PREFIX_CACHE")) use_prefix_cache = (atoi(epc) != 0);
        int N = (int)ids.size();
        int start_p = 0;
        if (use_prefix_cache && !df_trace_fp && prefix_cache.valid &&
            (int)prefix_cache.tokens.size() <= N && !prefix_cache.tokens.empty()) {
            int P = (int)prefix_cache.tokens.size();
            bool match = true;
            for (int i = 0; i < P; ++i) {
                if (prefix_cache.tokens[i] != ids[i]) { match = false; break; }
            }
            if (match) {
                restore_prefix_cache();
                prefix_cache_hits++;
                if (P == N) {
                    populate_stage_decode_cache();
                    return prefix_cache.next_tok;
                }
                start_p = P;
            }
        }
        if (start_p == 0) {
            reset_state();
            prefix_cache_misses++;
        }
        int df_win_start = std::max(0, N - DF_SLIDING_WIN);
        std::vector<uint16_t> df_taps_host, df_final_h_host;
        if (df_trace_fp && has_dflash) {
            df_taps_host.resize((size_t)N * 10240);
            df_final_h_host.resize((size_t)N * HIDDEN_SIZE);
        }
        bool do_pf_pipe = (use_prefill_ple_pipe && (embed_on_demand || ple_on_demand) && pf_chunk <= 2048 && N > 0);
        __nv_bfloat16* emb_bufs[2] = {h_embed_hyper_tmp, h_embed_hyper_pf_alt};
        __nv_bfloat16* ple_bufs[2] = {h_ple_emb_tmp, h_ple_emb_pf_alt};
        bool ev_recorded[2] = {false, false};
        std::future<void> next_pf_fut;
        auto compute_chunk_host = [&](int p_off, int B_len, int slot) {
            if (ev_recorded[slot]) {
                CUDA_CHECK(cudaEventSynchronize(ev_pf_h2d_done[slot]));
            }
            if (embed_on_demand) {
                cpu_embed_prefetch_range(ids.data() + p_off, B_len, emb_bufs[slot]);
            }
            if (ple_on_demand) {
                int64_t prev0 = (p_off >= 2) ? ids[p_off - 2] : PLE_EOS_ID;
                int64_t prev1 = (p_off >= 1) ? ids[p_off - 1] : PLE_EOS_ID;
                cpu_ple_compute_range(ids.data() + p_off, B_len, prev0, prev1, ple_bufs[slot]);
            }
        };
        if (do_pf_pipe && start_p < N) {
            compute_chunk_host(start_p, std::min(pf_chunk, N - start_p), 0);
        }
        int chunk_idx = 0;
        for (int p = start_p; p < N; p += pf_chunk, ++chunk_idx) {
            int B = std::min(pf_chunk, N - p);
            bool is_last = (p + B == N);
            bool sparse  = (p + B > 2051);
            int cur_slot = chunk_idx & 1;
            if (do_pf_pipe && chunk_idx > 0 && next_pf_fut.valid()) {
                next_pf_fut.get();
            }
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, ids.data() + p, B * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            if (do_pf_pipe && !is_last && B > 64) {
                // Launch chunk c+1 embed+PLE on CPU while GPU executes chunk c!
                int next_p = p + B;
                int next_B = std::min(pf_chunk, N - next_p);
                int next_slot = cur_slot ^ 1;
                next_pf_fut = std::async(std::launch::async, [&, next_p, next_B, next_slot]() {
                    compute_chunk_host(next_p, next_B, next_slot);
                });
            }
            forward_target_body(
                B, false, sparse, nullptr, p, is_last, false,
                (do_pf_pipe && embed_on_demand) ? emb_bufs[cur_slot] : nullptr,
                (do_pf_pipe && ple_on_demand)   ? ple_bufs[cur_slot] : nullptr,
                do_pf_pipe ? ev_pf_h2d_done[cur_slot] : nullptr
            );
            if (do_pf_pipe) ev_recorded[cur_slot] = true;
            if (df_trace_fp && has_dflash) {
                compute_output_hc_hidden(d_normed, B, nullptr);
                CUDA_CHECK(cudaMemcpyAsync(df_taps_host.data() + (size_t)p * 10240, d_df_taps,
                                           (size_t)B * 10240 * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(df_final_h_host.data() + (size_t)p * HIDDEN_SIZE, d_mixed,
                                           (size_t)B * HIDDEN_SIZE * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            if (has_dflash && p + B > df_win_start) {
                int skip = std::max(0, df_win_start - p);
                if (skip == 0) {
                    dflash2_commit_ctx(B, nullptr, p);
                } else {
                    int rem = B - skip;
                    dflash2_commit_ctx(rem, nullptr, p + skip, skip);
                }
            }
            cur_pos = p + B;
        }
        int64_t next_tok = 0;
        CUDA_CHECK(cudaMemcpyAsync(&next_tok, d_out_ids, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (df_trace_fp && has_dflash && N > 0) {
            uint32_t hdr[2] = {0x54524332u, (uint32_t)N};
            std::vector<int32_t> t32(N);
            for (int i = 0; i < N; ++i) t32[i] = (int32_t)ids[i];
            fwrite(hdr, sizeof(uint32_t), 2, df_trace_fp);
            fwrite(t32.data(), sizeof(int32_t), N, df_trace_fp);
            fwrite(df_taps_host.data(), sizeof(uint16_t), (size_t)N * 10240, df_trace_fp);
            fwrite(df_final_h_host.data(), sizeof(uint16_t), (size_t)N * HIDDEN_SIZE, df_trace_fp);
            fflush(df_trace_fp);
        }
        if (use_prefix_cache && !df_trace_fp && N >= 64) {
            save_prefix_cache(ids, next_tok);
        }
        populate_stage_decode_cache();
        return next_tok;
    }

    struct SamplingParams {
        float temperature;
        float think_temperature; // < 0 disables phase-split
        float top_p;
        int   top_k;
        float min_p;
        float presence_penalty;
        float frequency_penalty;
        float repetition_penalty;
        uint64_t seed;
        int   start_in_think;    // -1 auto-detect from prompt, 0 false, 1 true
        int64_t think_start_id;  // Qwen4 <think>
        int64_t think_end_id;    // Qwen4 </think>
        SamplingParams()
            : temperature(0.0f), think_temperature(-1.0f), top_p(1.0f), top_k(0),
              min_p(0.0f), presence_penalty(0.0f), frequency_penalty(0.0f),
              repetition_penalty(1.0f), seed(0), start_in_think(-1),
              think_start_id(248068), think_end_id(248069) {}
        float effective_temperature(bool in_think) const {
            return (in_think && think_temperature >= 0.0f) ? think_temperature : temperature;
        }
        bool detect_in_think_from_prompt(const std::vector<int64_t>& prompt_ids) const {
            if (start_in_think >= 0) return start_in_think != 0;
            bool in_think = false;
            for (int64_t id : prompt_ids) {
                if (id == think_start_id)    in_think = true;
                else if (id == think_end_id) in_think = false;
            }
            return in_think;
        }
        void update_think_state(bool& in_think, int64_t tok) const {
            if (tok == think_start_id)    in_think = true;
            else if (tok == think_end_id) in_think = false;
        }
        bool is_greedy() const {
            const float max_t = (think_temperature >= 0.0f)
                ? std::max(temperature, think_temperature)
                : temperature;
            return max_t <= 0.0f &&
                   presence_penalty == 0.0f &&
                   frequency_penalty == 0.0f &&
                   repetition_penalty == 1.0f;
        }
    };

    static std::pair<int64_t, bool> sample_from_lm_parts(
        const float* part_v,
        const int* part_i,
        int n_parts,
        const std::unordered_map<int64_t, int>& gen_counts,
        const std::unordered_set<int64_t>& recent_set,
        const SamplingParams& sp,
        std::mt19937_64& rng,
        int64_t draft_tok = -1,
        bool in_think = false
    ) {
        struct Cand { int id; float v; };
        std::vector<Cand> cands;
        cands.reserve(n_parts);
        const bool has_pres = (sp.presence_penalty != 0.0f);
        const bool has_freq = (sp.frequency_penalty != 0.0f);
        const bool has_rep  = (sp.repetition_penalty != 1.0f && sp.repetition_penalty > 0.0f);
        for (int p = 0; p < n_parts; ++p) {
            int id = part_i[p];
            float v = part_v[p];
            if (id < 0 || v <= -1e20f) continue;
            int cnt = 0;
            if (has_pres || has_freq || has_rep) {
                auto it = gen_counts.find((int64_t)id);
                if (it != gen_counts.end()) cnt = it->second;
            }
            if (has_pres && cnt > 0) v -= sp.presence_penalty;
            if (has_freq && cnt > 0) v -= sp.frequency_penalty * (float)cnt;
            if (has_rep && (cnt > 0 || recent_set.count((int64_t)id))) {
                v = (v > 0.0f) ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
            }
            cands.push_back({id, v});
        }
        if (cands.empty()) return {0, false};
        const float eff_temp = sp.effective_temperature(in_think);
        if (eff_temp <= 0.0f) {
            int best_id = cands[0].id;
            float best_v = cands[0].v;
            for (size_t i = 1; i < cands.size(); ++i) {
                if (cands[i].v > best_v || (cands[i].v == best_v && cands[i].id < best_id)) {
                    best_v = cands[i].v;
                    best_id = cands[i].id;
                }
            }
            return {(int64_t)best_id, (draft_tok >= 0 && (int64_t)best_id == draft_tok)};
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            return (a.v != b.v) ? (a.v > b.v) : (a.id < b.id);
        });
        size_t n = cands.size();
        if (sp.top_k > 0 && (size_t)sp.top_k < n) n = (size_t)sp.top_k;
        const float inv_t = 1.0f / eff_temp;
        const float max_v = cands[0].v;
        std::vector<double> probs(n);
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double p = std::exp((double)(cands[i].v - max_v) * (double)inv_t);
            probs[i] = p;
            sum += p;
        }
        if (sum <= 0.0) return {(int64_t)cands[0].id, (draft_tok >= 0 && (int64_t)cands[0].id == draft_tok)};
        for (size_t i = 0; i < n; ++i) probs[i] /= sum;
        if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
            const double min_p_thresh = (double)sp.min_p * probs[0];
            size_t keep = 1;
            while (keep < n && probs[keep] >= min_p_thresh) ++keep;
            if (keep < n) {
                n = keep;
                double new_sum = 0.0;
                for (size_t i = 0; i < n; ++i) new_sum += probs[i];
                if (new_sum > 0.0) {
                    for (size_t i = 0; i < n; ++i) probs[i] /= new_sum;
                }
            }
        }
        if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
            double cum = 0.0;
            size_t cut = n;
            for (size_t i = 0; i < n; ++i) {
                cum += probs[i];
                if (cum >= (double)sp.top_p) { cut = i + 1; break; }
            }
            if (cut < 1) cut = 1;
            n = cut;
            double new_sum = 0.0;
            for (size_t i = 0; i < n; ++i) new_sum += probs[i];
            if (new_sum > 0.0) {
                for (size_t i = 0; i < n; ++i) probs[i] /= new_sum;
            }
        }
        std::uniform_real_distribution<double> udist(0.0, 1.0);
        if (draft_tok >= 0) {
            int draft_idx = -1;
            double p_d = 0.0;
            for (size_t i = 0; i < n; ++i) {
                if ((int64_t)cands[i].id == draft_tok) {
                    draft_idx = (int)i;
                    p_d = probs[i];
                    break;
                }
            }
            if (udist(rng) < p_d) {
                return {draft_tok, true};
            }
            if (draft_idx >= 0) {
                probs[draft_idx] = 0.0;
                double rem_sum = 0.0;
                for (size_t i = 0; i < n; ++i) rem_sum += probs[i];
                if (rem_sum <= 1e-12) return {draft_tok, true};
                for (size_t i = 0; i < n; ++i) probs[i] /= rem_sum;
            }
        }
        double u = udist(rng);
        double acc = 0.0;
        for (size_t i = 0; i < n; ++i) {
            acc += probs[i];
            if (u <= acc) return {(int64_t)cands[i].id, false};
        }
        return {(int64_t)cands[n - 1].id, false};
    }

    // P0: Compute exact full-vocab [lm_B, VOCAB_SIZE] FP32 logits reusing d_phase_arena (0 extra VRAM).
    void compute_full_lm_logits(int lm_B, float* h_logits_out) {
        size_t row_bytes = (size_t)VOCAB_SIZE * sizeof(float);
        int chunk_max = std::max(1, (int)(phase_arena_bytes / row_bytes));
        float* d_logits = reinterpret_cast<float*>(d_phase_arena);
        for (int off = 0; off < lm_B; off += chunk_max) {
            int cur = std::min(chunk_max, lm_B - off);
            matmul_iq(w_lm_head,
                      d_mixed + (size_t)off * HIDDEN_SIZE,
                      d_q8_2048 + (size_t)off * (HIDDEN_SIZE / 32),
                      d_logits, cur, true, false, true);
            CUDA_CHECK(cudaMemcpyAsync(h_logits_out + (size_t)off * VOCAB_SIZE,
                                       d_logits, (size_t)cur * row_bytes,
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }

    // P0: Exact full-vocab distribution-preserving sampler & Leviathan et al. (2023) speculative rejection sampler.
    // Supports both stochastic drafters q(x) (accept w.p. min(1, p(x)/q(x)), residual (p - q)_+ / Z)
    // and deterministic drafters (Dirac delta q(d)=1, e.g. prompt lookup).
    static std::pair<int64_t, bool> sample_from_full_logits(
        float* logits,
        int vocab_size,
        const std::unordered_map<int64_t, int>& gen_counts,
        const std::unordered_set<int64_t>& recent_set,
        const SamplingParams& sp,
        std::mt19937_64& rng,
        int64_t draft_tok = -1,
        bool in_think = false,
        const int64_t* draft_q_ids = nullptr,
        const float* draft_q_probs = nullptr,
        int draft_q_n = 0
    ) {
        const bool has_pres = (sp.presence_penalty != 0.0f);
        const bool has_freq = (sp.frequency_penalty != 0.0f);
        const bool has_rep  = (sp.repetition_penalty != 1.0f && sp.repetition_penalty > 0.0f);
        if (has_pres || has_freq || has_rep) {
            for (const auto& kv : gen_counts) {
                int64_t id = kv.first;
                int cnt = kv.second;
                if (id < 0 || id >= vocab_size || cnt <= 0) continue;
                float v = logits[id];
                if (has_pres) v -= sp.presence_penalty;
                if (has_freq) v -= sp.frequency_penalty * (float)cnt;
                if (has_rep)  v = (v > 0.0f) ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
                logits[id] = v;
            }
            if (has_rep) {
                for (int64_t id : recent_set) {
                    if (id < 0 || id >= vocab_size) continue;
                    if (gen_counts.find(id) != gen_counts.end()) continue;
                    float v = logits[id];
                    logits[id] = (v > 0.0f) ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
                }
            }
        }
        const float eff_temp = sp.effective_temperature(in_think);
        if (eff_temp <= 0.0f) {
            int best_id = 0;
            float best_v = logits[0];
            for (int i = 1; i < vocab_size; ++i) {
                if (logits[i] > best_v) { best_v = logits[i]; best_id = i; }
            }
            return {(int64_t)best_id, (draft_tok >= 0 && (int64_t)best_id == draft_tok)};
        }

        struct Cand { int id; float v; };
        std::vector<Cand> cands;
        const double inv_t = 1.0 / (double)eff_temp;
        if (sp.top_k > 0 && sp.top_k < vocab_size) {
            const int K = sp.top_k;
            auto worse = [](const Cand& a, const Cand& b) {
                return (a.v != b.v) ? (a.v > b.v) : (a.id < b.id);
            };
            cands.reserve(K + 1);
            for (int i = 0; i < K; ++i) cands.push_back({i, logits[i]});
            std::make_heap(cands.begin(), cands.end(), worse);
            for (int i = K; i < vocab_size; ++i) {
                float v = logits[i];
                if (v > cands.front().v) {
                    std::pop_heap(cands.begin(), cands.end(), worse);
                    cands.back() = {i, v};
                    std::push_heap(cands.begin(), cands.end(), worse);
                }
            }
            std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
                return (a.v != b.v) ? (a.v > b.v) : (a.id < b.id);
            });
        } else {
            float max_v = logits[0];
            for (int i = 1; i < vocab_size; ++i) if (logits[i] > max_v) max_v = logits[i];
            const float thresh = max_v - (float)(28.0 * (double)eff_temp);
            cands.reserve(256);
            for (int i = 0; i < vocab_size; ++i) {
                if (logits[i] >= thresh) cands.push_back({i, logits[i]});
            }
            if (cands.empty()) cands.push_back({0, logits[0]});
            std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
                return (a.v != b.v) ? (a.v > b.v) : (a.id < b.id);
            });
        }

        size_t n = cands.size();
        const double max_v = (double)cands[0].v;
        std::vector<double> probs(n);
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double p = std::exp(((double)cands[i].v - max_v) * inv_t);
            probs[i] = p;
            sum += p;
        }
        if (sum <= 0.0) return {(int64_t)cands[0].id, (draft_tok >= 0 && (int64_t)cands[0].id == draft_tok)};
        for (size_t i = 0; i < n; ++i) probs[i] /= sum;

        if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
            const double min_p_thresh = (double)sp.min_p * probs[0];
            size_t keep = 1;
            while (keep < n && probs[keep] >= min_p_thresh) ++keep;
            if (keep < n) {
                n = keep;
                double new_sum = 0.0;
                for (size_t i = 0; i < n; ++i) new_sum += probs[i];
                if (new_sum > 0.0) {
                    for (size_t i = 0; i < n; ++i) probs[i] /= new_sum;
                }
            }
        }

        if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
            double cum = 0.0;
            size_t cut = n;
            for (size_t i = 0; i < n; ++i) {
                cum += probs[i];
                if (cum >= (double)sp.top_p) { cut = i + 1; break; }
            }
            if (cut < 1) cut = 1;
            n = cut;
            double new_sum = 0.0;
            for (size_t i = 0; i < n; ++i) new_sum += probs[i];
            if (new_sum > 0.0) {
                for (size_t i = 0; i < n; ++i) probs[i] /= new_sum;
            }
        }

        std::uniform_real_distribution<double> udist(0.0, 1.0);
        if (draft_tok >= 0) {
            int draft_idx = -1;
            double p_d = 0.0;
            for (size_t i = 0; i < n; ++i) {
                if ((int64_t)cands[i].id == draft_tok) {
                    draft_idx = (int)i;
                    p_d = probs[i];
                    break;
                }
            }
            if (draft_q_ids != nullptr && draft_q_probs != nullptr && draft_q_n > 0) {
                // General Leviathan et al. (2023) rejection sampling: accept w.p. min(1, p(x)/q(x)),
                // on reject sample from exact normalized residual (p - q)_+ / Z.
                double q_d = 0.0;
                for (int j = 0; j < draft_q_n; ++j) {
                    if (draft_q_ids[j] == draft_tok) {
                        q_d = (double)draft_q_probs[j];
                        break;
                    }
                }
                double accept_p = (q_d > 1e-12) ? std::min(1.0, p_d / q_d) : 0.0;
                if (accept_p >= 1.0 - 1e-12 || udist(rng) < accept_p) {
                    return {draft_tok, true};
                }
                double rem_sum = 0.0;
                for (size_t i = 0; i < n; ++i) {
                    double q_i = 0.0;
                    int64_t cid = (int64_t)cands[i].id;
                    for (int j = 0; j < draft_q_n; ++j) {
                        if (draft_q_ids[j] == cid) {
                            q_i = (double)draft_q_probs[j];
                            break;
                        }
                    }
                    double diff = probs[i] - q_i;
                    probs[i] = (diff > 0.0) ? diff : 0.0;
                    rem_sum += probs[i];
                }
                if (rem_sum <= 1e-12) return {draft_tok, true};
                for (size_t i = 0; i < n; ++i) probs[i] /= rem_sum;
            } else {
                // Deterministic drafter (Dirac delta q(d)=1): accept w.p. p(d), residual p(x)/(1-p(d)) for x != d.
                if (p_d >= 1.0 - 1e-12 || udist(rng) < p_d) {
                    return {draft_tok, true};
                }
                if (draft_idx >= 0) {
                    probs[draft_idx] = 0.0;
                    double rem_sum = 0.0;
                    for (size_t i = 0; i < n; ++i) rem_sum += probs[i];
                    if (rem_sum <= 1e-12) return {draft_tok, true};
                    for (size_t i = 0; i < n; ++i) probs[i] /= rem_sum;
                }
            }
        }
        double u = udist(rng);
        double acc = 0.0;
        for (size_t i = 0; i < n; ++i) {
            acc += probs[i];
            if (u <= acc) return {(int64_t)cands[i].id, false};
        }
        return {(int64_t)cands[n - 1].id, false};
    }

    // Fused GPU Top-32 distribution-preserving sampler & Leviathan et al. (2023) speculative rejection sampler.
    // Operates directly on the 32 GPU-extracted candidates (1 KB pinned D2H instead of 8 MB + 2M-float CPU scan).
    static std::pair<int64_t, bool> sample_from_topk(
        const float* top_vals,
        const int32_t* top_ids,
        int k_in,
        const std::unordered_map<int64_t, int>& gen_counts,
        const std::unordered_set<int64_t>& recent_set,
        const SamplingParams& sp,
        std::mt19937_64& rng,
        int64_t draft_tok = -1,
        bool in_think = false,
        const int64_t* draft_q_ids = nullptr,
        const float* draft_q_probs = nullptr,
        int draft_q_n = 0
    ) {
        const bool has_pres = (sp.presence_penalty != 0.0f);
        const bool has_freq = (sp.frequency_penalty != 0.0f);
        const bool has_rep  = (sp.repetition_penalty != 1.0f && sp.repetition_penalty > 0.0f);
        struct Cand { int id; float v; };
        Cand cands[32];
        int n_in = (k_in > 32) ? 32 : k_in;
        for (int i = 0; i < n_in; ++i) {
            int id = top_ids[i];
            float v = top_vals[i];
            if (has_pres || has_freq || has_rep) {
                auto it = gen_counts.find((int64_t)id);
                if (it != gen_counts.end() && it->second > 0) {
                    if (has_pres) v -= sp.presence_penalty;
                    if (has_freq) v -= sp.frequency_penalty * (float)it->second;
                    if (has_rep)  v = (v > 0.0f) ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
                } else if (has_rep && recent_set.find((int64_t)id) != recent_set.end()) {
                    v = (v > 0.0f) ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
                }
            }
            cands[i] = {id, v};
        }
        if (has_pres || has_freq || has_rep) {
            std::sort(cands, cands + n_in, [](const Cand& a, const Cand& b) {
                return (a.v != b.v) ? (a.v > b.v) : (a.id < b.id);
            });
        }
        const float eff_temp = sp.effective_temperature(in_think);
        if (eff_temp <= 0.0f) {
            return {(int64_t)cands[0].id, (draft_tok >= 0 && (int64_t)cands[0].id == draft_tok)};
        }
        int n = n_in;
        if (sp.top_k > 0 && sp.top_k < n) n = sp.top_k;

        const double inv_t = 1.0 / (double)eff_temp;
        const double max_v = (double)cands[0].v;
        double probs[32];
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            double p = std::exp(((double)cands[i].v - max_v) * inv_t);
            probs[i] = p;
            sum += p;
        }
        if (sum <= 0.0) return {(int64_t)cands[0].id, (draft_tok >= 0 && (int64_t)cands[0].id == draft_tok)};
        for (int i = 0; i < n; ++i) probs[i] /= sum;

        if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
            const double min_p_thresh = (double)sp.min_p * probs[0];
            int keep = 1;
            while (keep < n && probs[keep] >= min_p_thresh) ++keep;
            if (keep < n) {
                n = keep;
                double new_sum = 0.0;
                for (int i = 0; i < n; ++i) new_sum += probs[i];
                if (new_sum > 0.0) {
                    for (int i = 0; i < n; ++i) probs[i] /= new_sum;
                }
            }
        }
        if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
            double cum = 0.0;
            int cut = n;
            for (int i = 0; i < n; ++i) {
                cum += probs[i];
                if (cum >= (double)sp.top_p) { cut = i + 1; break; }
            }
            if (cut < 1) cut = 1;
            n = cut;
            double new_sum = 0.0;
            for (int i = 0; i < n; ++i) new_sum += probs[i];
            if (new_sum > 0.0) {
                for (int i = 0; i < n; ++i) probs[i] /= new_sum;
            }
        }

        std::uniform_real_distribution<double> udist(0.0, 1.0);
        if (draft_tok >= 0) {
            int draft_idx = -1;
            double p_d = 0.0;
            for (int i = 0; i < n; ++i) {
                if ((int64_t)cands[i].id == draft_tok) {
                    draft_idx = i;
                    p_d = probs[i];
                    break;
                }
            }
            if (draft_q_ids != nullptr && draft_q_probs != nullptr && draft_q_n > 0) {
                double q_d = 0.0;
                for (int j = 0; j < draft_q_n; ++j) {
                    if (draft_q_ids[j] == draft_tok) { q_d = (double)draft_q_probs[j]; break; }
                }
                double accept_p = (q_d > 1e-12) ? std::min(1.0, p_d / q_d) : 0.0;
                if (accept_p >= 1.0 - 1e-12 || udist(rng) < accept_p) {
                    return {draft_tok, true};
                }
                double rem_sum = 0.0;
                for (int i = 0; i < n; ++i) {
                    double q_i = 0.0;
                    int64_t cid = (int64_t)cands[i].id;
                    for (int j = 0; j < draft_q_n; ++j) {
                        if (draft_q_ids[j] == cid) { q_i = (double)draft_q_probs[j]; break; }
                    }
                    double diff = probs[i] - q_i;
                    probs[i] = (diff > 0.0) ? diff : 0.0;
                    rem_sum += probs[i];
                }
                if (rem_sum <= 1e-12) return {draft_tok, true};
                for (int i = 0; i < n; ++i) probs[i] /= rem_sum;
            } else {
                if (p_d >= 1.0 - 1e-12 || udist(rng) < p_d) {
                    return {draft_tok, true};
                }
                if (draft_idx >= 0) {
                    probs[draft_idx] = 0.0;
                    double rem_sum = 0.0;
                    for (int i = 0; i < n; ++i) rem_sum += probs[i];
                    if (rem_sum <= 1e-12) return {draft_tok, true};
                    for (int i = 0; i < n; ++i) probs[i] /= rem_sum;
                }
            }
        }
        double u = udist(rng);
        double acc = 0.0;
        for (int i = 0; i < n; ++i) {
            acc += probs[i];
            if (u <= acc) return {(int64_t)cands[i].id, false};
        }
        return {(int64_t)cands[n - 1].id, false};
    }

    static bool can_use_gpu_top32(bool use_sample, bool lm_is_s8tc, const SamplingParams& sp) {
        if (!use_sample || !lm_is_s8tc) return false;
        if (sp.top_k > 0 && sp.top_k <= 32) return true;
        if (sp.top_k == 0 && sp.top_p > 0.0f && sp.top_p <= 0.98f) return true;
        return false;
    }

    std::vector<int64_t> generate_nospec(
        const std::vector<int64_t>& prompt_ids, int max_new,
        const std::vector<int64_t>& stop_ids, double& pf_sec, double& dec_sec,
        bool stream_tokens = false,
        const SamplingParams& sp = SamplingParams{},
        const std::function<bool()>& check_cancel = nullptr
    ) {
        const bool use_sample = !sp.is_greedy();
        const bool use_gpu_top32 = can_use_gpu_top32(use_sample, w_lm_head.is_s8tc, sp);
        bool in_think = sp.detect_in_think_from_prompt(prompt_ids);
        std::mt19937_64 rng(sp.seed ? sp.seed : std::random_device{}());
        std::unordered_map<int64_t, int> gen_counts;
        std::unordered_set<int64_t> recent_set;
        std::vector<float> h_full_logits;
        if (use_sample) {
            if (!use_gpu_top32) h_full_logits.resize(VOCAB_SIZE);
            if (sp.repetition_penalty != 1.0f) {
                size_t start = (prompt_ids.size() > 256) ? (prompt_ids.size() - 256) : 0;
                for (size_t i = start; i < prompt_ids.size(); ++i) recent_set.insert(prompt_ids[i]);
            }
        }
        double t0 = now_sec();
        int64_t tok = prefill(prompt_ids);
        if (use_gpu_top32) {
            run_lmhead_topk32_from_q8(1);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            tok = sample_from_topk(h_io->lm_top32_v, h_io->lm_top32_i, 32, gen_counts, recent_set, sp, rng, -1, in_think).first;
        } else if (use_sample) {
            compute_full_lm_logits(1, h_full_logits.data());
            tok = sample_from_full_logits(h_full_logits.data(), VOCAB_SIZE, gen_counts, recent_set, sp, rng, -1, in_think).first;
        }
        sp.update_think_state(in_think, tok);
        if (use_dynamic_residency && vram_experts < total_experts) {
            adapt_hot_experts_ewma(12, 0.25f, 1.10f, 1);
        }
        pf_sec = now_sec() - t0;

        std::vector<int64_t> out;
        out.reserve(max_new);
        auto is_stop = [&](int64_t t) { return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end(); };
        out.push_back(tok);
        if (use_sample) { gen_counts[tok]++; recent_set.insert(tok); }
        if (stream_tokens) { printf("T %lld\n", (long long)tok); fflush(stdout); }
        if (is_stop(tok) || max_new <= 1) { dec_sec = 1e-9; return out; }

        int64_t host_ple_prev[2] = {
            (prompt_ids.size() >= 2) ? prompt_ids[prompt_ids.size() - 2] : PLE_EOS_ID,
            (!prompt_ids.empty())    ? prompt_ids.back()                 : PLE_EOS_ID
        };
        double td0 = now_sec();
        while ((int)out.size() < max_new && cur_pos + 1 < max_seq) {
            if (check_cancel && check_cancel()) break;
            int64_t cur_tok = tok;
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, &cur_tok, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos, &cur_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
            cudaGraphExec_t g = (cur_pos + 1 > 2051) ? graph_t1_sparse : graph_t1_dense;
            if (ple_on_demand && profile_layers == 0 && cur_kv_base == 0 && graph_t1_ple_l0 && graph_t1_ple_tail_dense) {
                h_ple_tok_tmp[0]  = cur_tok;
                h_ple_prev_tmp[0] = host_ple_prev[0];
                h_ple_prev_tmp[1] = host_ple_prev[1];
                CUDA_CHECK(cudaGraphLaunch(graph_t1_ple_l0, stream));
                cpu_ple_compute_host(1, false);
                cpu_ple_commit_h2d(1);
                cudaGraphExec_t gt = (use_gpu_top32 && graph_t1_ple_tail_topk32_dense)
                    ? ((cur_pos >= 2051) ? graph_t1_ple_tail_topk32_sparse : graph_t1_ple_tail_topk32_dense)
                    : ((cur_pos >= 2051) ? graph_t1_ple_tail_sparse        : graph_t1_ple_tail_dense);
                CUDA_CHECK(cudaGraphLaunch(gt, stream));
            } else if (use_gpu_top32 || ple_on_demand || (use_cpu_cold_moe && vram_experts < total_experts)) {
                forward_target_body(1, false, (cur_pos >= 2051), d_pos, 0, true, false, nullptr, nullptr, nullptr, 0, NUM_LAYERS, use_gpu_top32);
            } else {
                CUDA_CHECK(cudaGraphLaunch(g, stream));
            }
            if (use_gpu_top32) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                tok = sample_from_topk(h_io->lm_top32_v, h_io->lm_top32_i, 32, gen_counts, recent_set, sp, rng, -1, in_think).first;
                gen_counts[tok]++;
                recent_set.insert(tok);
            } else if (use_sample) {
                compute_full_lm_logits(1, h_full_logits.data());
                tok = sample_from_full_logits(h_full_logits.data(), VOCAB_SIZE, gen_counts, recent_set, sp, rng, -1, in_think).first;
                gen_counts[tok]++;
                recent_set.insert(tok);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(&tok, d_out_ids, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            host_ple_prev[0] = host_ple_prev[1];
            host_ple_prev[1] = cur_tok;
            sp.update_think_state(in_think, tok);
            cur_pos += 1;
            out.push_back(tok);
            if (stream_tokens) { printf("T %lld\n", (long long)tok); fflush(stdout); }
            if (is_stop(tok)) break;
            // Wave 12: Zero mid-decode stalls (residency swaps run post-prefill & between turns only)
        }
        dec_sec = now_sec() - td0;
        return out;
    }

    // Commit exactly n_acc (1..128) verified tokens (read-only verify -> exact in-place GDN/PLE/QSA/DFlash2 commit!)
    void commit_verify_state_body(int n_acc, const int* pos_ptr, int base_pos_imm) {
        if (n_acc >= 32 && d_wy_W != nullptr) {
            int n_ch = (n_acc + 63) / 64, C_pad = n_ch * 64;
            for (int gi = 0; gi < 30; ++gi) {
                int l = gi + gi / 3;
                k_gdn_conv1d_silu_replay_iq<<<GDN_QKV_DIM / 128, 128, 0, stream>>>(
                    d_gdn_preconv[gi], d_gdn_qkvz, layers[l].gdn_conv, d_gdn_conv_state[gi], n_acc);
                k_pf_gdn_wy_prep_iq<<<dim3(32, n_ch), 128, 0, stream>>>(
                    d_gdn_qkvz, d_gdn_ba_save[gi], layers[l].gdn_neg_A, layers[l].gdn_dt_bias,
                    d_wy_W, d_wy_U, d_wy_Q, d_wy_K, d_wy_Mqk, d_wy_Glast, n_acc, C_pad, n_ch);
                k_pf_gdn_wy_state_and_out_iq<<<dim3(32, 4), 256, 0, stream>>>(
                    d_wy_W, d_wy_U, d_wy_Q, d_wy_K, d_wy_Mqk, d_wy_Glast,
                    d_gdn_state[gi], d_gdn_state[gi], nullptr, n_acc, C_pad, n_ch);
            }
        } else {
            for (int gi = 0; gi < 30; ++gi) {
                int l = gi + gi / 3; // map 0..29 -> non-QSA layer index!
                k_gdn_conv1d_silu_replay_iq<<<GDN_QKV_DIM / 128, 128, 0, stream>>>(
                    d_gdn_preconv[gi], d_gdn_qkvz, layers[l].gdn_conv, d_gdn_conv_state[gi], n_acc);
                k_gdn_recurrence_iq<<<dim3(32, 16), 128, 0, stream>>>(
                    d_gdn_qkvz, d_gdn_ba_save[gi], layers[l].gdn_neg_A, layers[l].gdn_dt_bias,
                    d_gdn_state[gi], d_gdn_state[gi], nullptr, nullptr, n_acc);
            }
        }
        k_ple_dilated_conv_add_iq<<<32, 256, 0, stream>>>(nullptr, nullptr, d_ple_gvn, w_ple_conv, d_ple_conv_state, n_acc, n_acc);
        k_ple_prev_commit_iq<<<1, 32, 0, stream>>>(d_ple_prev, d_tok_ids, n_acc);
        for (int qi = 0; qi < NUM_QSA_LAYERS; ++qi) {
            k_qsa_idx_tail_commit<<<1, 128, 0, stream>>>(d_idx_tail[qi], d_idx_raw_save[qi], 128, 0, pos_ptr, base_pos_imm, n_acc);
        }
        if (has_dflash) dflash2_commit_ctx(n_acc, pos_ptr, base_pos_imm);
    }

    std::vector<int64_t> generate_spec(
        const std::vector<int64_t>& prompt_ids, int max_new,
        const std::vector<int64_t>& stop_ids, bool use_prompt_lookup,
        double& pf_sec, double& dec_sec, double& avg_accept,
        bool stream_tokens = false, bool strict_hybrid_copy = false,
        const SamplingParams& sp = SamplingParams{},
        bool allow_dflash = true,
        const std::function<bool()>& check_cancel = nullptr
    ) {
        const bool use_sample = !sp.is_greedy();
        const bool use_gpu_top32 = can_use_gpu_top32(use_sample, w_lm_head.is_s8tc, sp);
        bool in_think = sp.detect_in_think_from_prompt(prompt_ids);
        std::mt19937_64 rng(sp.seed ? sp.seed : std::random_device{}());
        std::unordered_map<int64_t, int> gen_counts;
        std::unordered_set<int64_t> recent_set;
        std::vector<float> h_full_logits;
        std::vector<int64_t> h_df_blk;
        if (use_sample) {
            if (!use_gpu_top32) h_full_logits.resize((size_t)max_verify_T * VOCAB_SIZE);
            h_df_blk.resize((size_t)max_verify_T);
            if (sp.repetition_penalty != 1.0f) {
                size_t start = (prompt_ids.size() > 256) ? (prompt_ids.size() - 256) : 0;
                for (size_t i = start; i < prompt_ids.size(); ++i) recent_set.insert(prompt_ids[i]);
            }
        }
        double t0 = now_sec();
        int64_t anchor = prefill(prompt_ids);
        if (use_gpu_top32) {
            run_lmhead_topk32_from_q8(1);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            anchor = sample_from_topk(h_io->lm_top32_v, h_io->lm_top32_i, 32, gen_counts, recent_set, sp, rng, -1, in_think).first;
        } else if (use_sample) {
            compute_full_lm_logits(1, h_full_logits.data());
            anchor = sample_from_full_logits(h_full_logits.data(), VOCAB_SIZE, gen_counts, recent_set, sp, rng, -1, in_think).first;
        }
        sp.update_think_state(in_think, anchor);
        if (use_dynamic_residency && vram_experts < total_experts) {
            adapt_hot_experts_ewma(12, 0.25f, 1.10f, 1);
        }
        pf_sec = now_sec() - t0;

        std::vector<int64_t> hist = prompt_ids;
        std::vector<int64_t> out;
        out.reserve(max_new);
        auto is_stop = [&](int64_t t) { return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end(); };
        out.push_back(anchor);
        hist.push_back(anchor);
        if (use_sample) { gen_counts[anchor]++; recent_set.insert(anchor); }
        if (stream_tokens) { printf("T %lld\n", (long long)anchor); fflush(stdout); }
        if (is_stop(anchor) || max_new <= 1) { dec_sec = 1e-9; avg_accept = 1.0; return out; }

        // Wave 4.5: 4-gram Multi-Slot Context Match + AIMD Adaptive Window (8 -> 16 -> 32 -> 64)!
        // Zero regression on Prose/Code/JSON (starts at T=8, no 3-gram false triggers); 1,100-1,600+ tok/s on Code Edits!
        struct PosRing { int p[4] = {-1, -1, -1, -1}; int n = 0; };
        std::unordered_map<uint64_t, PosRing> ngram4_pos;
        auto hash4 = [](int64_t a, int64_t b, int64_t c, int64_t d) -> uint64_t {
            uint64_t h = (uint64_t)a * 0x9E3779B97F4A7C15ULL;
            h ^= (uint64_t)b * 0xBF58476D1CE4E5B9ULL;
            h ^= (uint64_t)c * 0x94D049BB133111EBULL;
            h ^= (uint64_t)d * 0x517CC1B727220A95ULL;
            return h;
        };
        auto insert4 = [&](int idx) {
            if (idx < 3) return;
            auto& ring = ngram4_pos[hash4(hist[idx-3], hist[idx-2], hist[idx-1], hist[idx])];
            ring.p[ring.n & 3] = idx;
            ring.n++;
        };
        const char* env_vn = getenv("BW_VERBATIM_NGRAM");
        const bool use_verbatim_ngram = (!use_prompt_lookup && !strict_hybrid_copy && (env_vn && atoi(env_vn) == 1));
        const bool track_ngram = (use_prompt_lookup || use_verbatim_ngram) && !strict_hybrid_copy;
        if (track_ngram) {
            for (int i = 3; i < (int)hist.size() - 1; ++i) insert4(i);
        }

        int64_t host_ple_prev[2] = {
            (prompt_ids.size() >= 2) ? prompt_ids[prompt_ids.size() - 2] : PLE_EOS_ID,
            (!prompt_ids.empty())    ? prompt_ids.back()                 : PLE_EOS_ID
        };
        double td0 = now_sec();
        int steps = 0, total_acc = 0;
        int pl_win = 8; // AIMD adaptive lookup window (8 -> 16 -> 32 -> 64 -> 128 on full accept!)
        int pl_full_streak = 0; // Wave 14B: require 2 consecutive full accepts on cold_adaptive before B=16
        int ngram_cooldown = 0;
        const bool cold_adaptive = ((use_cpu_cold_moe || use_lamq) && vram_experts < total_experts && use_adaptive_spec);
        static constexpr int T_GRID[3] = {4, 6, 8}; // Wave 101: 100% graph-covered adaptive verify grid!
        // Wave 72: Drop B=3 (sub-optimal due to fixed cold-MoE base latency), start at B=8!
        // E[A_T(p)] = (1 - p^T) / (1 - p), L(T) = lat_base + lat_slope * (T - 1)
        float p_ema = 0.76f;
        float lat_base = 88.0f;
        float lat_slope = 1.2f;
        int cur_df_T = cold_adaptive ? 8 : df_verify_T;
        bw_contract::ConfidenceVerifyPolicy conf_policy;
        conf_policy.init_for_profile(hw_profile, use_lamq);
        bw_contract::AdaptiveSpecCostModel cost_model;
        cost_model.init_for_profile(hw_profile, use_lamq, use_sample);
        int64_t* draft_blk  = h_io->draft_blk;
        int64_t* verify_ids = h_io->verify_ids;
        uint64_t rf_steps[129]{}, rf_acc[129]{}, rf_uniq[129]{}, rf_bytes[129]{}, rf_cassign[129]{}, rf_tassign[129]{};
        double   rf_ms[129]{};

        while ((int)out.size() < max_new && cur_pos + 8 < max_seq) {
            if (check_cancel && check_cancel()) break;
            double step_t0 = (cold_adaptive || profile_roofline) ? now_sec() : 0.0;
            int used_B = 0;
            int T = 8;
            bool got_lookup = false;
            int lookup_ctx = 0;
            int lookup_avail = 0;
            bool lookup_periodic = false;
            if (strict_hybrid_copy && hist.size() >= 12) {
                const int64_t N = (int64_t)hist.size();
                const int64_t k0 = hist[N - 5], k1 = hist[N - 4], k2 = hist[N - 3],
                              k3 = hist[N - 2], k4 = hist[N - 1];
                const int64_t search_beg = std::max<int64_t>(0, N - 16384);
                const int64_t search_end = N - 6;
                int64_t match_pos = -1;
                for (int64_t j = search_end - 5; j >= search_beg; --j) {
                    if (hist[j + 4] == k4 && hist[j + 3] == k3 && hist[j + 2] == k2 &&
                        hist[j + 1] == k1 && hist[j] == k0) {
                        match_pos = j + 5;
                        break;
                    }
                }
                if (match_pos >= 0 && match_pos + 4 <= N) {
                    const int64_t avail = N - match_pos;
                    T = 8;
                    draft_blk[0] = anchor;
                    for (int k = 1; k < 8; ++k) {
                        draft_blk[k] = (k <= avail) ? hist[match_pos + k - 1]
                                                    : hist[match_pos + avail - 1];
                    }
                    got_lookup = true;
                }
            } else if (track_ngram && hist.size() >= 6 && ngram_cooldown == 0) {
                size_t hs = hist.size();
                int mpos = -1, best_ctx = -1, best_avail = 0;
                auto it4 = ngram4_pos.find(hash4(hist[hs-4], hist[hs-3], hist[hs-2], hist[hs-1]));
                if (it4 != ngram4_pos.end()) {
                    const auto& ring = it4->second;
                    int cnt = std::min(4, ring.n);
                    for (int r = 0; r < cnt; ++r) {
                        int cand = ring.p[(ring.n - 1 - r) & 3]; // most recent first
                        if (cand < 3 || cand >= (int)hs - 1) continue;
                        if (hist[cand-3] != hist[hs-4] || hist[cand-2] != hist[hs-3] ||
                            hist[cand-1] != hist[hs-2] || hist[cand]   != hist[hs-1]) continue;
                        int avail = (int)hs - 1 - cand;
                        if (avail < 1) continue;
                        int ctx = 4;
                        while (ctx < 16 && cand - ctx >= 0 && (int)hs - 1 - ctx >= 0 &&
                               hist[cand - ctx] == hist[hs - 1 - ctx]) ctx++;
                        if (avail < 4 && ctx < 4) continue;
                        if (ctx > best_ctx || (ctx == best_ctx && avail > best_avail && best_avail < pl_win)) {
                            best_ctx = ctx; best_avail = avail; mpos = cand;
                        }
                    }
                }
                int avail = (mpos >= 0) ? ((int)hs - 1 - mpos) : 0;
                const bool is_periodic = (mpos >= 0 && avail >= 1 && avail <= best_ctx && avail <= 64 && (best_ctx >= 6 || (avail <= 4 && best_ctx >= 4)));
                const int cold_cap_T = (!use_lamq && use_cpu_cold_moe && vram_experts < total_experts) ? 16 : max_verify_T;
                const int eff_max_T  = std::min(max_verify_T, cold_cap_T);
                int rem_new = max_new - (int)out.size();
                if (use_verbatim_ngram) {
                    // Wave 68 + LAMQ Wave 7: High-confidence verbatim/periodic block match -> T=128/64/32/16!
                    if (use_lamq && eff_max_T >= 256 && (best_ctx >= 6 || is_periodic) && (avail >= 128 || is_periodic) && rem_new >= 128 && cur_pos + 256 < max_seq) {
                        T = 256;
                        draft_blk[0] = anchor;
                        for (int k = 1; k < T; ++k) {
                            draft_blk[k] = (k <= avail) ? hist[mpos + k] : draft_blk[k - avail];
                        }
                        got_lookup = true;
                    } else if (use_lamq && (best_ctx >= 6 || is_periodic) && (avail >= 64 || is_periodic) && rem_new >= 64 && cur_pos + 128 < max_seq) {
                        T = std::min(128, eff_max_T);
                        draft_blk[0] = anchor;
                        for (int k = 1; k < T; ++k) {
                            draft_blk[k] = (k <= avail) ? hist[mpos + k] : draft_blk[k - avail];
                        }
                        got_lookup = true;
                    } else if (use_lamq && (best_ctx >= 6 || is_periodic) && (avail >= 32 || is_periodic) && rem_new >= 32 && cur_pos + 64 < max_seq) {
                        T = std::min(64, eff_max_T);
                        draft_blk[0] = anchor;
                        for (int k = 1; k < T; ++k) {
                            draft_blk[k] = (k <= avail) ? hist[mpos + k] : draft_blk[k - avail];
                        }
                        got_lookup = true;
                    } else if (use_lamq && best_ctx >= 6 && (avail >= 16 || is_periodic) && rem_new >= 16 && cur_pos + 32 < max_seq) {
                        T = std::min(32, eff_max_T);
                        draft_blk[0] = anchor;
                        for (int k = 1; k < T; ++k) {
                            draft_blk[k] = (k <= avail) ? hist[mpos + k] : draft_blk[k - avail];
                        }
                        got_lookup = true;
                    } else if (best_ctx >= 6 && (avail >= 12 || is_periodic) && rem_new >= 12 && cur_pos + 16 < max_seq) {
                        T = std::min((cold_adaptive && !is_periodic) ? 8 : 16, eff_max_T);
                        draft_blk[0] = anchor;
                        for (int k = 1; k < T; ++k) {
                            draft_blk[k] = (k <= avail) ? hist[mpos + k] : draft_blk[k - avail];
                        }
                        got_lookup = true;
                    }
                } else if ((!allow_dflash && (avail >= 4 || is_periodic)) || (allow_dflash && ((best_ctx >= 6 && avail >= 4) || is_periodic))) {
                    // Wave 14B: On cold-MoE (6GB PCIe-x8), probe unproven matches at T=8 first (~105ms vs ~195ms for B=16)
                    // and let AIMD (pl_win *= 2 on full 8/8 accept) or proven periodic matches escalate to T=16.
                    if (!cold_adaptive) {
                        if ((best_ctx >= 8 || is_periodic) && (avail >= 128 || is_periodic)) pl_win = std::max(pl_win, std::min(256, eff_max_T));
                        else if ((best_ctx >= 8 || is_periodic) && (avail >= 64 || is_periodic)) pl_win = std::max(pl_win, std::min(128, eff_max_T));
                        else if ((best_ctx >= 8 || is_periodic) && (avail >= 32 || is_periodic)) pl_win = std::max(pl_win, std::min(64, eff_max_T));
                    } else if (is_periodic && best_ctx >= 8) {
                        pl_win = std::max(pl_win, std::min(16, eff_max_T));
                    }
                    int cap_win = std::min(pl_win, eff_max_T);
                    if      (cap_win >= 256 && (avail >= 128 || is_periodic) && rem_new >= 128 && cur_pos + 256 < max_seq) T = 256;
                    else if (cap_win >= 128 && (avail >= 64 || is_periodic) && rem_new >= 64 && cur_pos + 128 < max_seq) T = 128;
                    else if (cap_win >= 64  && (avail >= 32 || is_periodic) && rem_new >= 32 && cur_pos + 64  < max_seq) T = 64;
                    else if (cap_win >= 32  && (avail >= 16 || is_periodic) && rem_new >= 16 && cur_pos + 32  < max_seq) T = 32;
                    else if (cap_win >= 16  && (avail >= 12 || is_periodic) && rem_new >= 12 && cur_pos + 16  < max_seq) T = 16;
                    else if (!cold_adaptive && avail < 7 && !is_periodic && graph_tv_ple_l0[0]) T = 4;
                    else T = 8;
                    draft_blk[0] = anchor;
                    for (int k = 1; k < T; ++k) {
                        draft_blk[k] = (k <= avail) ? hist[mpos + k] : draft_blk[k - avail];
                    }
                    got_lookup = true;
                    lookup_ctx = best_ctx;
                    lookup_avail = avail;
                    lookup_periodic = is_periodic;
                }
            }

            const int rem_step = max_new - (int)out.size();
            const bool structured_out = (!out.empty() &&
                (out[0] == 90 || out[0] == 58 || out[0] == 4754 || out[0] == 4913 || out[0] == 517 || out[0] == 73594));
            if (got_lookup && cold_adaptive && !strict_hybrid_copy) {
                int chk_ctx = (lookup_ctx > 0) ? lookup_ctx : 4;
                int chk_avail = (lookup_avail > 0) ? lookup_avail : T;
                if (!cost_model.allow_lookup(rem_step, (int)out.size(), chk_ctx, chk_avail, lookup_periodic, structured_out)) {
                    got_lookup = false;
                }
            }
            bw_contract::SpecDecision step_dec = cost_model.select_step(
                rem_step, (has_dflash && allow_dflash), cold_adaptive, got_lookup, T,
                (lookup_avail > 0 ? lookup_avail : T));
            bool force_ar_step = false;
            if (cold_adaptive) {
                if (step_dec.action == bw_contract::SpecAction::NOSPEC_AR) {
                    got_lookup = false;
                    force_ar_step = true;
                } else if (step_dec.action == bw_contract::SpecAction::DFLASH2) {
                    got_lookup = false;
                    cur_df_T = step_dec.verify_width;
                }
            }
            bool sparse = (cur_pos + T > 2051);
            int n_acc = 1;
            int used_vt = 0;
            bool already_committed = false;
            if (got_lookup) {
                used_B = T;
                h_io->in.pos = cur_pos;
                CUDA_CHECK(cudaMemcpyAsync(d_pos, &h_io->in.pos, sizeof(int), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, draft_blk, (size_t)T * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
                int tv_idx = (T == 4) ? 0 : ((T == 6) ? 1 : ((T == 8) ? 2 : ((T == 16) ? 3 : ((T == 32) ? 4 : -1))));
                if (ple_on_demand && profile_layers == 0 && cur_kv_base == 0 && tv_idx >= 0 &&
                    graph_tv_ple_l0[tv_idx] && graph_tv_ple_tail_dense[tv_idx]) {
                    for (int k = 0; k < T; ++k) h_ple_tok_tmp[k] = draft_blk[k];
                    h_ple_prev_tmp[0] = host_ple_prev[0];
                    h_ple_prev_tmp[1] = host_ple_prev[1];
                    CUDA_CHECK(cudaGraphLaunch(graph_tv_ple_l0[tv_idx], stream));
                    cpu_ple_compute_host(T, false);
                    cpu_ple_commit_h2d(T);
                    cudaGraphExec_t gt = (use_gpu_top32 && graph_tv_ple_tail_topk32_dense[tv_idx])
                        ? (sparse ? graph_tv_ple_tail_topk32_sparse[tv_idx] : graph_tv_ple_tail_topk32_dense[tv_idx])
                        : (sparse ? graph_tv_ple_tail_sparse[tv_idx]        : graph_tv_ple_tail_dense[tv_idx]);
                    CUDA_CHECK(cudaGraphLaunch(gt, stream));
                } else if (use_gpu_top32 || ple_on_demand || (use_cpu_cold_moe && vram_experts < total_experts)) {
                    forward_target_body(T, true, sparse, d_pos, 0, true, false, nullptr, nullptr, nullptr, 0, NUM_LAYERS, use_gpu_top32);
                } else {
                    cudaGraphExec_t g = nullptr;
                    if      (T > 128)  g = nullptr;
                    else if (T == 128) g = sparse ? graph_t128_sparse : graph_t128_dense;
                    else if (T == 64)  g = sparse ? graph_t64_sparse  : graph_t64_dense;
                    else if (T == 32)  g = sparse ? graph_t32_sparse  : graph_t32_dense;
                    else if (T == 16)  g = sparse ? graph_t16_sparse  : graph_t16_dense;
                    else               g = sparse ? graph_t8_sparse   : graph_t8_dense;
                    CUDA_CHECK(cudaGraphLaunch(g, stream));
                }
                if (use_gpu_top32) {
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    n_acc = 0;
                    bool step_in_think = in_think;
                    for (int k = 0; k < T; ++k) {
                        int64_t next_draft = (k + 1 < T) ? draft_blk[k + 1] : -1;
                        auto [tok, accepted] = sample_from_topk(
                            h_io->lm_top32_v + (size_t)k * 32, h_io->lm_top32_i + (size_t)k * 32, 32,
                            gen_counts, recent_set, sp, rng, next_draft, step_in_think);
                        verify_ids[k] = tok;
                        gen_counts[tok]++;
                        recent_set.insert(tok);
                        sp.update_think_state(step_in_think, tok);
                        n_acc = k + 1;
                        if (!accepted) break;
                    }
                } else if (use_sample) {
                    compute_full_lm_logits(T, h_full_logits.data());
                    n_acc = 0;
                    bool step_in_think = in_think;
                    for (int k = 0; k < T; ++k) {
                        int64_t next_draft = (k + 1 < T) ? draft_blk[k + 1] : -1;
                        auto [tok, accepted] = sample_from_full_logits(
                            h_full_logits.data() + (size_t)k * VOCAB_SIZE,
                            VOCAB_SIZE, gen_counts, recent_set, sp, rng, next_draft, step_in_think);
                        verify_ids[k] = tok;
                        gen_counts[tok]++;
                        recent_set.insert(tok);
                        sp.update_think_state(step_in_think, tok);
                        n_acc = k + 1;
                        if (!accepted) break;
                    }
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(verify_ids, d_out_ids, (size_t)T * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    for (int k = 0; k < T - 1; ++k) {
                        if (verify_ids[k] == draft_blk[k + 1]) n_acc++;
                        else break;
                    }
                }
            } else if (has_dflash && allow_dflash && !force_ar_step) {
                T = 8;
                h_io->in.pos = cur_pos;
                h_io->in.df_ctx_len = df_ctx_len;
                h_io->in.anchor = anchor;
                CUDA_CHECK(cudaMemcpyAsync(d_step_in, &h_io->in, sizeof(StepIn), cudaMemcpyHostToDevice, stream));
                int vt = cold_adaptive ? cur_df_T : (use_lamq && !std::getenv("BW_VERIFY_T") ? 8 : df_verify_T);
                const float draft_temp = sp.effective_temperature(in_think);
                const bool df_stochastic = use_sample && (draft_temp > 0.0f);
                if (use_sample || ple_on_demand || (use_cpu_cold_moe && vram_experts < total_experts)) {
                    if (embed_on_demand) cpu_df_embed_anchor_to_device(anchor);
                    CUDA_CHECK(cudaGraphLaunch(graph_df_draft, stream));
                    if (df_stochastic) {
                        uint64_t step_seed = rng();
                        k_df_selector_sample_iq<<<1, 512, 0, stream>>>(
                            d_df_anchor, d_df_top16_i, d_df_top16_v, d_df_hproj,
                            d_df_pred_cb, d_df_succ_cb,
                            draft_temp, sp.top_k, sp.top_p, sp.min_p, step_seed,
                            d_df_block, d_df_probs, d_df_q_ids, d_df_q_probs);
                    }
                    if (ple_on_demand) {
                        int max_copy_vt = (cold_adaptive && use_conf_spec) ? 8 : vt;
                        CUDA_CHECK(cudaMemcpyAsync(draft_blk, d_df_block, (size_t)max_copy_vt * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        if (cold_adaptive && use_conf_spec) {
                            vt = conf_policy.select_verify_width(h_io->df_probs);
                        }
                    } else if (cold_adaptive && use_conf_spec) {
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        vt = conf_policy.select_verify_width(h_io->df_probs);
                    }
                    CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, d_df_block, vt * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
                    int tv_idx = (vt == 4) ? 0 : ((vt == 6) ? 1 : ((vt == 8) ? 2 : ((vt == 16) ? 3 : ((vt == 32) ? 4 : -1))));
                    if (ple_on_demand && profile_layers == 0 && cur_kv_base == 0 &&
                        !(use_cpu_cold_moe && vram_experts < total_experts && !hw_profile.unified_memory) &&
                        tv_idx >= 0 && graph_tv_ple_l0[tv_idx] && graph_tv_ple_tail_dense[tv_idx]) {
                        for (int k = 0; k < vt; ++k) h_ple_tok_tmp[k] = draft_blk[k];
                        h_ple_prev_tmp[0] = host_ple_prev[0];
                        h_ple_prev_tmp[1] = host_ple_prev[1];
                        CUDA_CHECK(cudaGraphLaunch(graph_tv_ple_l0[tv_idx], stream));
                        cpu_ple_compute_host(vt, false);
                        cpu_ple_commit_h2d(vt);
                        cudaGraphExec_t gt = (use_gpu_top32 && graph_tv_ple_tail_topk32_dense[tv_idx])
                            ? (sparse ? graph_tv_ple_tail_topk32_sparse[tv_idx] : graph_tv_ple_tail_topk32_dense[tv_idx])
                            : (sparse ? graph_tv_ple_tail_sparse[tv_idx]        : graph_tv_ple_tail_dense[tv_idx]);
                        CUDA_CHECK(cudaGraphLaunch(gt, stream));
                    } else {
                        forward_target_body(vt, true, sparse, d_pos, 0, true, false, nullptr, nullptr, nullptr, 0, NUM_LAYERS, use_gpu_top32);
                    }
                    if (!use_sample) {
                        k_df_pack_step_res<<<1, 32, 0, stream>>>(d_out_ids, d_df_block, d_step_out, vt);
                    }
                } else {
                    CUDA_CHECK(cudaGraphLaunch(sparse ? graph_df_verify_sparse : graph_df_verify_dense, stream));
                }
                if (use_gpu_top32) {
                    CUDA_CHECK(cudaMemcpyAsync(h_df_blk.data(), d_df_block, (size_t)vt * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    used_B = vt;
                    used_vt = vt;
                    n_acc = 0;
                    bool step_in_think = in_think;
                    for (int k = 0; k < vt; ++k) {
                        int64_t next_draft = (k + 1 < vt) ? h_df_blk[k + 1] : -1;
                        const bool has_q = df_stochastic && (next_draft >= 0) && (k < 7);
                        auto [tok, accepted] = sample_from_topk(
                            h_io->lm_top32_v + (size_t)k * 32, h_io->lm_top32_i + (size_t)k * 32, 32,
                            gen_counts, recent_set, sp, rng, next_draft, step_in_think,
                            has_q ? (h_io->df_q_ids + k * 16) : nullptr,
                            has_q ? (h_io->df_q_probs + k * 16) : nullptr,
                            has_q ? 16 : 0);
                        verify_ids[k] = tok;
                        gen_counts[tok]++;
                        recent_set.insert(tok);
                        sp.update_think_state(step_in_think, tok);
                        n_acc = k + 1;
                        if (!accepted) break;
                    }
                } else if (use_sample) {
                    CUDA_CHECK(cudaMemcpyAsync(h_df_blk.data(), d_df_block,  (size_t)vt * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                    compute_full_lm_logits(vt, h_full_logits.data());
                    used_B = vt;
                    used_vt = vt;
                    n_acc = 0;
                    bool step_in_think = in_think;
                    for (int k = 0; k < vt; ++k) {
                        int64_t next_draft = (k + 1 < vt) ? h_df_blk[k + 1] : -1;
                        const bool has_q = df_stochastic && (next_draft >= 0) && (k < 7);
                        auto [tok, accepted] = sample_from_full_logits(
                            h_full_logits.data() + (size_t)k * VOCAB_SIZE,
                            VOCAB_SIZE, gen_counts, recent_set, sp, rng, next_draft, step_in_think,
                            has_q ? (h_io->df_q_ids + k * 16) : nullptr,
                            has_q ? (h_io->df_q_probs + k * 16) : nullptr,
                            has_q ? 16 : 0);
                        verify_ids[k] = tok;
                        gen_counts[tok]++;
                        recent_set.insert(tok);
                        sp.update_think_state(step_in_think, tok);
                        n_acc = k + 1;
                        if (!accepted) break;
                    }
                } else {
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    used_B = vt;
                    used_vt = vt;
                    n_acc = h_io->out.n_acc;
                    for (int k = 0; k < n_acc; ++k) verify_ids[k] = h_io->out.verify_ids[k];
                }
            } else {
                T = 1;
                used_B = 1;
                used_vt = 1;
                draft_blk[0] = anchor;
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, draft_blk, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_pos, &cur_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
                if (ple_on_demand && profile_layers == 0 && cur_kv_base == 0 && graph_t1_ple_l0 && graph_t1_ple_tail_dense) {
                    h_ple_tok_tmp[0]  = anchor;
                    h_ple_prev_tmp[0] = host_ple_prev[0];
                    h_ple_prev_tmp[1] = host_ple_prev[1];
                    CUDA_CHECK(cudaGraphLaunch(graph_t1_ple_l0, stream));
                    cpu_ple_compute_host(1, false);
                    cpu_ple_commit_h2d(1);
                    cudaGraphExec_t gt = (use_gpu_top32 && graph_t1_ple_tail_topk32_dense)
                        ? ((cur_pos >= 2051) ? graph_t1_ple_tail_topk32_sparse : graph_t1_ple_tail_topk32_dense)
                        : ((cur_pos >= 2051) ? graph_t1_ple_tail_sparse        : graph_t1_ple_tail_dense);
                    CUDA_CHECK(cudaGraphLaunch(gt, stream));
                    already_committed = true;
                } else {
                    forward_target_body(1, true, sparse, d_pos, 0, true, false, nullptr, nullptr, nullptr, 0, NUM_LAYERS, use_gpu_top32);
                }
                if (use_gpu_top32) {
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    auto [tok, _acc] = sample_from_topk(
                        h_io->lm_top32_v, h_io->lm_top32_i, 32, gen_counts, recent_set, sp, rng, -1, in_think);
                    verify_ids[0] = tok;
                    gen_counts[tok]++;
                    recent_set.insert(tok);
                } else if (use_sample) {
                    compute_full_lm_logits(1, h_full_logits.data());
                    auto [tok, _acc] = sample_from_full_logits(
                        h_full_logits.data(), VOCAB_SIZE, gen_counts, recent_set, sp, rng, -1, in_think);
                    verify_ids[0] = tok;
                    gen_counts[tok]++;
                    recent_set.insert(tok);
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(verify_ids, d_out_ids, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                }
                n_acc = 1;
            }
            if (got_lookup) {
                if (use_verbatim_ngram) {
                    if (n_acc < 8) ngram_cooldown = 4;
                } else {
                    if (n_acc == T) {
                        pl_full_streak++;
                        if (!cold_adaptive || pl_full_streak >= 2) {
                            pl_win = std::min(max_verify_T, pl_win * 2);
                        }
                    } else {
                        pl_full_streak = 0;
                        if (n_acc * 2 < T) pl_win = std::max(8, pl_win / 2);
                    }
                }
            } else {
                pl_win = 8;
                pl_full_streak = 0;
                if (ngram_cooldown > 0) ngram_cooldown--;
            }
            // P0: Never over-commit GPU state (GDN/PLE/KV/cur_pos) past max_new or stop_ids
            int rem_after = max_new - (int)out.size();
            int eff_acc = std::min(n_acc, std::max(1, rem_after));
            for (int k = 0; k < eff_acc; ++k) {
                if (is_stop(verify_ids[k])) { eff_acc = k + 1; break; }
            }
            n_acc = eff_acc;
            for (int k = 0; k < n_acc; ++k) sp.update_think_state(in_think, verify_ids[k]);
            spec_guard.reset(cur_pos);
            spec_guard.begin_verify(cur_pos, used_B);
            if (!already_committed) {
                if (n_acc <= 8) {
                    CUDA_CHECK(cudaGraphLaunch(graph_commit[n_acc - 1], stream));
                } else {
                    commit_verify_state_body(n_acc, d_pos, 0);
                }
            }
            if (n_acc >= 2) {
                host_ple_prev[0] = draft_blk[n_acc - 2];
                host_ple_prev[1] = draft_blk[n_acc - 1];
            } else {
                host_ple_prev[0] = host_ple_prev[1];
                host_ple_prev[1] = draft_blk[0];
            }
            spec_guard.commit_verify(n_acc);
            cur_pos = spec_guard.committed_pos;
            if (has_dflash) df_ctx_len = cur_pos;
            steps++;
            total_acc += n_acc;
            if (profile_roofline && used_B >= 1 && used_B <= 128) {
                double sms = (now_sec() - step_t0) * 1e3;
                rf_steps[used_B]++;
                rf_ms[used_B]      += sms;
                rf_acc[used_B]     += (uint64_t)n_acc;
                rf_uniq[used_B]    += step_uniq_cold;
                rf_bytes[used_B]   += step_cold_bytes;
                rf_cassign[used_B] += step_cold_assign;
                rf_tassign[used_B] += step_tot_assign;
            }
            // Wave 12: Zero mid-decode residency stalls (EWMA swaps run post-prefill & between turns only)
            if (cold_adaptive && step_t0 > 0.0) {
                float obs_ms = (float)((now_sec() - step_t0) * 1e3);
                if (got_lookup) {
                    cost_model.observe_lookup(used_B, n_acc, obs_ms);
                } else if (used_B == 1) {
                    cost_model.observe_ar(obs_ms);
                } else if (used_vt > 1) {
                    float miss_r = (step_tot_assign > 0)
                        ? ((float)step_cold_assign / (float)step_tot_assign)
                        : -1.0f;
                    cost_model.observe_dflash(used_vt, n_acc, obs_ms, miss_r);
                }
            }
            if (cold_adaptive && !got_lookup && used_vt > 1) {
                float step_ms = (float)((now_sec() - step_t0) * 1e3);
                if (use_conf_spec) {
                    conf_policy.observe_step(used_vt, n_acc, step_ms, h_io->df_probs);
                }
                if (step_ms < 5.0f) step_ms = 5.0f;
                if (step_ms > 200.0f) step_ms = 200.0f;
                int tested = std::min(n_acc, used_vt - 1);
                if (tested > 0) {
                    float obs_p = (float)(n_acc - 1) / (float)tested;
                    float alpha_p = (n_acc == used_vt) ? 0.30f : 0.22f;
                    p_ema = (1.0f - alpha_p) * p_ema + alpha_p * obs_p;
                    if (p_ema < 0.10f) p_ema = 0.10f;
                    if (p_ema > 0.985f) p_ema = 0.985f;
                }
                float x = (float)(used_vt - 1);
                float pred_ms = lat_base + lat_slope * x;
                float err_ms = step_ms - pred_ms;
                lat_base  += 0.14f * err_ms;
                lat_slope += 0.035f * err_ms * (x - 4.0f) / 4.0f;
                if (lat_base < 20.0f) lat_base = 20.0f;
                if (lat_base > 140.0f) lat_base = 140.0f;
                if (lat_slope < 0.5f) lat_slope = 0.5f;
                if (lat_slope > 8.0f) lat_slope = 8.0f;
                if (n_acc == used_vt) {
                    cur_df_T = 8;
                } else {
                    int best_T = 6;
                    float best_tps = -1.0f;
                    for (int i = 0; i < 3; ++i) {
                        int cand_T = T_GRID[i];
                        if (cand_T > 8) continue;
                        float ea = (1.0f - powf(p_ema, (float)cand_T)) / (1.0f - p_ema);
                        float el = lat_base + lat_slope * (float)(cand_T - 1);
                        float tps = ea / std::max(5.0f, el);
                        if (tps > best_tps) { best_tps = tps; best_T = cand_T; }
                    }
                    cur_df_T = best_T;
                }
            }

            bool stopped = false;
            size_t prev_sz = out.size();
            for (int k = 0; k < n_acc && (int)out.size() < max_new; ++k) {
                int64_t tok = verify_ids[k];
                out.push_back(tok);
                hist.push_back(tok);
                if (track_ngram && hist.size() >= 5) insert4((int)hist.size() - 2);
                if (is_stop(tok)) { stopped = true; break; }
            }
            if (stream_tokens && out.size() > prev_sz) {
                printf("T ");
                for (size_t k = prev_sz; k < out.size(); ++k)
                    printf("%s%lld", (k > prev_sz) ? "," : "", (long long)out[k]);
                printf("\n");
                fflush(stdout);
            }
            if (stopped) break;
            anchor = verify_ids[n_acc - 1];
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        dec_sec = now_sec() - td0;
        avg_accept = (steps > 0) ? ((double)total_acc / steps) : 1.0;
        if (profile_roofline) {
            uint64_t tot_bytes = 0, tot_acc_rf = 0, tot_uniq = 0, tot_st = 0;
            for (int b = 1; b <= 128; ++b) {
                if (!rf_steps[b]) continue;
                tot_bytes += rf_bytes[b]; tot_acc_rf += rf_acc[b]; tot_uniq += rf_uniq[b]; tot_st += rf_steps[b];
                double ms_s = rf_ms[b] / rf_steps[b];
                double acc_s = (double)rf_acc[b] / rf_steps[b];
                double mb_s = (double)rf_bytes[b] / rf_steps[b] / (1024.0 * 1024.0);
                double mb_tok = (double)rf_bytes[b] / std::max<double>(1.0, (double)rf_acc[b]) / (1024.0 * 1024.0);
                double cas_pct = 100.0 * (double)rf_cassign[b] / std::max<double>(1.0, (double)rf_tassign[b]);
                fprintf(stderr, "[ROOFLINE B=%d steps=%llu] ms/step=%.2f acc=%.2f TPS=%.1f | uniq_exp=%.1f cold_assign=%.1f%% cold_MB/step=%.1f cold_MB/tok=%.1f\n",
                        b, (unsigned long long)rf_steps[b], ms_s, acc_s, 1000.0 * acc_s / std::max(0.1, ms_s),
                        (double)rf_uniq[b] / rf_steps[b], cas_pct, mb_s, mb_tok);
            }
            if (tot_st > 0) {
                fprintf(stderr, "[ROOFLINE TOTAL steps=%llu] cold_MB/step=%.1f cold_MB/tok=%.1f uniq_exp/step=%.1f\n",
                        (unsigned long long)tot_st, (double)tot_bytes / tot_st / (1024.0*1024.0),
                        (double)tot_bytes / std::max<double>(1.0, (double)tot_acc_rf) / (1024.0*1024.0),
                        (double)tot_uniq / tot_st);
            }
            fflush(stderr);
        }
        return out;
    }
    // P0: Verify raw GPU GDN, PLE, and KV state integrity after speculative rejections (HYBRID vs NOSPEC).
    bool verify_state_rollback_integrity(const std::vector<int64_t>& prompt_ids, int gen_tokens) {
        struct StateSnap {
            int pos = 0;
            std::vector<int64_t> ple_prev;
            std::vector<uint16_t> ple_conv;
            std::vector<float> gdn_state;
            std::vector<float> gdn_conv;
            std::vector<uint16_t> idx_tail;
            std::vector<uint8_t> k_cache;
            std::vector<uint8_t> v_cache;
            std::vector<uint16_t> k_scales;
            std::vector<uint16_t> v_scales;
        };
        auto capture = [&]() {
            StateSnap s;
            CUDA_CHECK(cudaStreamSynchronize(stream));
            s.pos = cur_pos;
            s.ple_prev.resize(2);
            CUDA_CHECK(cudaMemcpy(s.ple_prev.data(), d_ple_prev, 2 * sizeof(int64_t), cudaMemcpyDeviceToHost));
            s.ple_conv.resize(9 * HC_DIM);
            CUDA_CHECK(cudaMemcpy(s.ple_conv.data(), d_ple_conv_state, 9 * HC_DIM * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            constexpr size_t gdn_elems = 32ULL * 128ULL * 128ULL;
            constexpr size_t conv_elems = 3ULL * GDN_QKV_DIM;
            s.gdn_state.resize(30 * gdn_elems);
            s.gdn_conv.resize(30 * conv_elems);
            for (int i = 0; i < 30; ++i) {
                CUDA_CHECK(cudaMemcpy(s.gdn_state.data() + (size_t)i * gdn_elems, d_gdn_state[i], gdn_elems * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(s.gdn_conv.data() + (size_t)i * conv_elems, d_gdn_conv_state[i], conv_elems * sizeof(float), cudaMemcpyDeviceToHost));
            }
            s.idx_tail.resize(NUM_QSA_LAYERS * 3 * 128);
            size_t kv_row_bytes = (kv_mode == 0) ? (2 * 256 * sizeof(uint16_t))
                                : (kv_mode == 1) ? (2 * 256 * sizeof(int8_t))
                                                 : (2 * 128 * sizeof(uint8_t));
            size_t kv_bytes_per_layer = (size_t)s.pos * kv_row_bytes;
            s.k_cache.resize(NUM_QSA_LAYERS * kv_bytes_per_layer);
            s.v_cache.resize(NUM_QSA_LAYERS * kv_bytes_per_layer);
            size_t sc_elems_per_layer = (kv_mode > 0) ? ((size_t)s.pos * 2 * 8) : 0;
            if (sc_elems_per_layer > 0) {
                s.k_scales.resize(NUM_QSA_LAYERS * sc_elems_per_layer);
                s.v_scales.resize(NUM_QSA_LAYERS * sc_elems_per_layer);
            }
            for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
                CUDA_CHECK(cudaMemcpy(s.idx_tail.data() + (size_t)q * 3 * 128, d_idx_tail[q], 3 * 128 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(s.k_cache.data() + (size_t)q * kv_bytes_per_layer, d_k_cache[q], kv_bytes_per_layer, cudaMemcpyDefault));
                CUDA_CHECK(cudaMemcpy(s.v_cache.data() + (size_t)q * kv_bytes_per_layer, d_v_cache[q], kv_bytes_per_layer, cudaMemcpyDefault));
                if (sc_elems_per_layer > 0) {
                    CUDA_CHECK(cudaMemcpy(s.k_scales.data() + (size_t)q * sc_elems_per_layer, d_k_scales[q], sc_elems_per_layer * sizeof(uint16_t), cudaMemcpyDefault));
                    CUDA_CHECK(cudaMemcpy(s.v_scales.data() + (size_t)q * sc_elems_per_layer, d_v_scales[q], sc_elems_per_layer * sizeof(uint16_t), cudaMemcpyDefault));
                }
            }
            return s;
        };

        double pf1 = 0, dec1 = 0, pf2 = 0, dec2 = 0, avg_acc = 1.0;
        auto ns_out = generate_nospec(prompt_ids, gen_tokens, {}, pf1, dec1);
        auto snap_ns = capture();
        auto sp_out = generate_spec(prompt_ids, gen_tokens, {}, true, pf2, dec2, avg_acc, false, false);
        auto snap_sp = capture();

        bool tok_ok = (ns_out == sp_out);
        bool pos_ok = (snap_ns.pos == snap_sp.pos);
        size_t ple_prev_diff = 0;
        for (size_t i = 0; i < snap_ns.ple_prev.size(); ++i)
            if (snap_ns.ple_prev[i] != snap_sp.ple_prev[i]) ple_prev_diff++;

        float ple_conv_max = 0.0f;
        for (size_t i = 0; i < snap_ns.ple_conv.size(); ++i) {
            __nv_bfloat16 a, b;
            memcpy(&a, &snap_ns.ple_conv[i], 2); memcpy(&b, &snap_sp.ple_conv[i], 2);
            ple_conv_max = std::max(ple_conv_max, std::fabs(__bfloat162float(a) - __bfloat162float(b)));
        }
        constexpr size_t gdn_l0_elems = 32ULL * 128ULL * 128ULL;
        constexpr size_t conv_l0_elems = 3ULL * GDN_QKV_DIM;
        double gdn_l0_max = 0.0, conv_l0_max = 0.0;
        double gdn_err2 = 0.0, gdn_ref2 = 0.0;
        for (size_t i = 0; i < snap_ns.gdn_state.size(); ++i) {
            double d = (double)snap_ns.gdn_state[i] - (double)snap_sp.gdn_state[i];
            if (i < gdn_l0_elems) gdn_l0_max = std::max(gdn_l0_max, std::fabs(d));
            gdn_err2 += d * d;
            gdn_ref2 += (double)snap_ns.gdn_state[i] * (double)snap_ns.gdn_state[i];
        }
        double gdn_rel_l2 = std::sqrt(gdn_err2 / std::max(1e-12, gdn_ref2));

        double conv_err2 = 0.0, conv_ref2 = 0.0;
        for (size_t i = 0; i < snap_ns.gdn_conv.size(); ++i) {
            double d = (double)snap_ns.gdn_conv[i] - (double)snap_sp.gdn_conv[i];
            if (i < conv_l0_elems) conv_l0_max = std::max(conv_l0_max, std::fabs(d));
            conv_err2 += d * d;
            conv_ref2 += (double)snap_ns.gdn_conv[i] * (double)snap_ns.gdn_conv[i];
        }
        double conv_rel_l2 = std::sqrt(conv_err2 / std::max(1e-12, conv_ref2));

        double idx_err2 = 0.0, idx_ref2 = 0.0;
        for (size_t i = 0; i < snap_ns.idx_tail.size(); ++i) {
            __nv_bfloat16 a, b;
            memcpy(&a, &snap_ns.idx_tail[i], 2); memcpy(&b, &snap_sp.idx_tail[i], 2);
            double fa = __bfloat162float(a), fb = __bfloat162float(b);
            idx_err2 += (fa - fb) * (fa - fb);
            idx_ref2 += fa * fa;
        }
        double idx_rel_l2 = std::sqrt(idx_err2 / std::max(1e-12, idx_ref2));

        // Verify post-rollback continuation: step 8 more tokens greedily from rolled-back GPU state
        // vs a fresh NOSPEC run of (gen_tokens + 8). Any corrupt GDN/PLE/KV state immediately diverges!
        std::vector<int64_t> cont_sp;
        int64_t cont_tok = sp_out.back();
        for (int c = 0; c < 8 && cur_pos + 1 < max_seq; ++c) {
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, &cont_tok, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos, &cur_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
            forward_target_body(1, false, (cur_pos >= 2051), d_pos, 0, true);
            CUDA_CHECK(cudaMemcpyAsync(&cont_tok, d_out_ids, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            cur_pos += 1;
            cont_sp.push_back(cont_tok);
        }
        double pf3 = 0, dec3 = 0;
        auto ns_ext = generate_nospec(prompt_ids, gen_tokens + 8, {}, pf3, dec3);
        int cont_match = 0;
        for (int c = 0; c < (int)cont_sp.size() && (size_t)(gen_tokens + c) < ns_ext.size(); ++c) {
            if (cont_sp[c] == ns_ext[gen_tokens + c]) cont_match++;
        }
        bool cont_ok = (cont_match == (int)cont_sp.size() && cont_sp.size() == 8);
        bool ok = tok_ok && pos_ok && cont_ok && ple_prev_diff == 0 && ple_conv_max <= 0.1f
               && gdn_l0_max <= 1e-3 && conv_l0_max <= 1e-2
               && gdn_rel_l2 <= 5e-2 && conv_rel_l2 <= 5e-2 && idx_rel_l2 <= 5e-2;
        printf("[VERIFY-ROLLBACK] %s | tokens=%s (%zu/%zu) | pos=%d/%d | avg_accept=%.3f | cont=%d/8 | "
               "ple_prev_diff=%zu | ple_conv_max=%.6g | l0_max=(gdn:%.4g,conv:%.4g) | "
               "rel_l2=(gdn:%.4g,conv:%.4g,idx:%.4g)\n",
               ok ? "PASS" : "FAIL", tok_ok ? "0-DIFF" : "DIFF",
               sp_out.size(), ns_out.size(), snap_sp.pos, snap_ns.pos, avg_acc, cont_match,
               ple_prev_diff, ple_conv_max, gdn_l0_max, conv_l0_max,
               gdn_rel_l2, conv_rel_l2, idx_rel_l2);
        fflush(stdout);
        return ok;
    }
};

__global__ void __launch_bounds__(256) k_acc_exp_hist(
    const int* __restrict__ topk_ids, int n, uint32_t* __restrict__ layer_hist
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) atomicAdd(&layer_hist[topk_ids[i]], 1u);
}

void Qwen4IQEngine::launch_acc_exp_hist(int layer, int B) {
    int n = B * TOP_K;
    k_acc_exp_hist<<<(n + 255) / 256, 256, 0, stream>>>(d_topk_ids, n, d_exp_hist + (size_t)layer * NUM_EXPERTS);
}

// Tiny exact stride-256 SiLU(x/4) helper for final output_hc collapse!
__global__ void __launch_bounds__(256) k_out_hc_silu_256(
    const float* __restrict__ in_f32,   // [B, 256]
    __nv_bfloat16* __restrict__ out_bf  // [B, 256]
) {
    int b = blockIdx.x, tid = threadIdx.x;
    out_bf[(size_t)b * 256 + tid] = __float2bfloat16(silu_f32(in_f32[(size_t)b * 256 + tid] * 0.25f));
}

void Qwen4IQEngine::compute_output_hc_hidden(const __nv_bfloat16* norm_src, int lm_B, block_q8_1* out_q8) {
    const bool can_q8 = (lm_B <= std::max(max_verify_T, 64));
    const block_q8_1* down_q8 = nullptr;
    if (can_q8 && d_q8_8192 != nullptr && w_out_hc_down.is_s8tc) {
        k_quantize_bf16_to_q8_1<<<dim3(lm_B, HC_DIM / 128), 128, 0, stream>>>(norm_src, d_q8_8192, HC_DIM);
        down_q8 = d_q8_8192;
    }
    matmul_iq(w_out_hc_down, norm_src, down_q8, d_hc_down_inj_f32, lm_B, true, false, true);
    k_out_hc_silu_256<<<lm_B, 256, 0, stream>>>(d_hc_down_inj_f32, d_hc_down);
    const block_q8_1* up_q8 = nullptr;
    if (can_q8 && d_q8_256 != nullptr && w_out_hc_up.is_s8tc) {
        k_quantize_bf16_to_q8_1<<<dim3(lm_B, HC_LOW_RANK / 128), 128, 0, stream>>>(d_hc_down, d_q8_256, HC_LOW_RANK);
        up_q8 = d_q8_256;
    }
    matmul_iq(w_out_hc_up, d_hc_down, up_q8, d_hc_up, lm_B, false, false, true);
    k_hc_mix_finalize_q8<<<lm_B, 256, 0, stream>>>(norm_src, d_hc_up, d_mixed, out_q8);
}

void Qwen4IQEngine::launch_output_hc_and_lmhead(const __nv_bfloat16* norm_src, int lm_B) {
    compute_output_hc_hidden(norm_src, lm_B, d_q8_2048);

    // Wave 4.7: 873 GB/s coalesced INT8-TC LM-Head Argmax (100% 0-DIFF across T=1, 8, 16, 32, 64, 128!)
    // Pick SM-aligned lm_parts (<= 512) maximizing vocab tile load-balance efficiency
    // (48-SM GB10: 432 = 9*48 gives 99.8% warp efficiency vs 89.8% at 480; 70-SM 5070 Ti: 490 = 7*70).
    int lm_parts = 490;
    if (gpu_sm_count > 0 && gpu_sm_count <= 512) {
        constexpr int lm_tiles = (VOCAB_SIZE + 15) >> 4;
        double best_eff = -1.0;
        int best_p = (512 / gpu_sm_count) * gpu_sm_count;
        for (int m = 512 / gpu_sm_count; m >= 4; --m) {
            int p = m * gpu_sm_count;
            int warps = p * 4;
            int iters = (lm_tiles + warps - 1) / warps;
            double eff = (double)lm_tiles / (double)(iters * warps);
            if (eff > best_eff + 1e-6) { best_eff = eff; best_p = p; }
        }
        lm_parts = best_p;
    }
    if (w_lm_head.is_s8tc) {
        if (lm_B == 1) {
            #define CALL_LMP_B1(GT) k_lmhead_packed_argmax_b1<GT><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i)
            DISPATCH_S8TC_TYPE(w_lm_head.gtype, CALL_LMP_B1);
            #undef CALL_LMP_B1
        } else {
            auto launch_lm_p = [&](auto bt_tag) {
                constexpr int BT = decltype(bt_tag)::value;
                int gy = (lm_B + BT * 8 - 1) / (BT * 8);
                #define CALL_LMP(GT) k_lmhead_packed_argmax<GT, BT><<<dim3(lm_parts, gy), 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, lm_B)
                DISPATCH_S8TC_TYPE(w_lm_head.gtype, CALL_LMP);
                #undef CALL_LMP
            };
            if      (lm_B <= 8)  launch_lm_p(std::integral_constant<int, 1>{});
            else if (lm_B <= 16) launch_lm_p(std::integral_constant<int, 2>{});
            else if (lm_B <= 32) launch_lm_p(std::integral_constant<int, 4>{});
            else                 launch_lm_p(std::integral_constant<int, 8>{});
        }
    } else if (lm_B == 1) {
        switch (w_lm_head.gtype) {
            case GGML_TYPE_Q6_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q6_K,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            case GGML_TYPE_Q8_0:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q8_0,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            case GGML_TYPE_Q4_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q4_K,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            case GGML_TYPE_Q5_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q5_K,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            case GGML_TYPE_IQ4_XS: k_lm_head_argmax_stage1_ggml<GGML_TYPE_IQ4_XS, 1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            default: fprintf(stderr, "Unsupported lm_head gtype %u\n", w_lm_head.gtype); std::exit(1);
        }
    } else {
        switch (w_lm_head.gtype) {
            case GGML_TYPE_Q6_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q6_K,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            case GGML_TYPE_Q8_0:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q8_0,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            case GGML_TYPE_Q4_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q4_K,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            case GGML_TYPE_Q5_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q5_K,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            case GGML_TYPE_IQ4_XS: k_lm_head_argmax_stage1_ggml<GGML_TYPE_IQ4_XS, 8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            default: fprintf(stderr, "Unsupported lm_head gtype %u\n", w_lm_head.gtype); std::exit(1);
        }
    }
    k_lm_head_argmax_stage2_iq<<<lm_B, 256, 0, stream>>>(d_lm_part_v, d_lm_part_i, d_out_ids, lm_parts);
}

void Qwen4IQEngine::run_lmhead_topk32_from_q8(int lm_B) {
    // SM-aligned lm_parts <= 192 (stage2 uses 32-bit used_mask, valid for lm_parts <= 256).
    int lm_parts = 144;
    if (gpu_sm_count > 0 && gpu_sm_count <= 192) {
        int m = std::max(1, 192 / gpu_sm_count);
        lm_parts = m * gpu_sm_count;
    }
    // Alias stage1 partial buffers onto dead d_phase_arena (0 extra VRAM!).
    size_t max_parts = phase_arena_bytes / ((size_t)lm_B * 32 * (sizeof(float) + sizeof(int)));
    if ((size_t)lm_parts > max_parts) lm_parts = std::max(1, (int)max_parts);
    float* part_v = reinterpret_cast<float*>(d_phase_arena);
    int*   part_i = reinterpret_cast<int*>(part_v + (size_t)lm_B * lm_parts * 32);
    int gy = (lm_B + 7) / 8;
    #define CALL_LMP_TOP32(GT) k_lmhead_packed_topk32_stage1<GT><<<dim3(lm_parts, gy), 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, part_v, part_i, lm_B)
    DISPATCH_S8TC_TYPE(w_lm_head.gtype, CALL_LMP_TOP32);
    #undef CALL_LMP_TOP32
    k_lmhead_topk32_stage2_iq<<<lm_B, 256, 0, stream>>>(part_v, part_i, d_lm_top32_v, d_lm_top32_i, lm_parts);
}

void Qwen4IQEngine::launch_output_hc_and_lmhead_topk32(const __nv_bfloat16* norm_src, int lm_B) {
    compute_output_hc_hidden(norm_src, lm_B, d_q8_2048);
    run_lmhead_topk32_from_q8(lm_B);
}

// ============================================================================
// CLI Driver
// ============================================================================
static std::vector<int64_t> parse_i64_csv(const std::string& s) {
    std::vector<int64_t> v;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) v.push_back(std::stoll(item));
    }
    return v;
}

int main(int argc, char** argv) {
    std::string model_path   = "/root/models/qwen4_iq.q4iq";
    std::string ple_path     = "/root/models/ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf";
    std::string dflash_path  = "";
    std::string cvec_path    = "";
    std::string exp_prof     = "";
    std::string dump_prof    = "";
    std::string dump_df_tr   = "";
    std::string mode         = "both";
    std::string lamq_experts, lamq_meta, router_mode = "sweetspot";
    std::string ids_str      = "151644,872,198,9707,151645,198,151644,77091,198";
    std::string ids_list_str = "";
    std::string ids_file     = "";
    std::string stop_str     = "248046,248044";
    int max_seq = 262144, max_new = 128, kv_mode = -1, vram_res = 256, force_vram = 0, df_vocab = VOCAB_SIZE;
    Qwen4IQEngine::SamplingParams cli_sp;
    float cvec_scale = 1.0f;
    bool profile_step = false;
    bool no_wy = false;
    bool ignore_eos = false;
    bool serve_stdin = false;
    bool serve_batch = false;
    int max_slots = 1;
    int max_parked_slots = 0;
    if (const char* env_ps = std::getenv("ZAKO_MAX_PARKED_SLOTS"); env_ps && env_ps[0] != '\0') {
        max_parked_slots = std::max(0, std::min(48, atoi(env_ps)));
    }
    int bench_batch = 0;
    std::string residency_policy_arg = "";
    bool residency_policy_explicit = false;
    if (const char* env_rp = std::getenv("ZAKO_RESIDENCY_POLICY"); env_rp && env_rp[0] != '\0') {
        residency_policy_arg = env_rp;
        residency_policy_explicit = true;
    }

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if      (a == "--model")           model_path   = next();
        else if (a == "--ple-gguf")        ple_path     = next();
        else if (a == "--dflash")          dflash_path  = next();
        else if (a == "--df-vocab")        df_vocab     = std::stoi(next());
        else if (a == "--cvec")            cvec_path    = next();
        else if (a == "--cvec-scale")      cvec_scale   = std::stof(next());
        else if (a == "--lamq-experts")    lamq_experts = next();
        else if (a == "--lamq-meta")       lamq_meta    = next();
        else if (a == "--router-mode")     router_mode  = next();
        else if (a == "--expert-profile")  exp_prof     = next();
        else if (a == "--dump-expert-profile") dump_prof = next();
        else if (a == "--dump-df-traces")      dump_df_tr = next();
        else if (a == "--profile-step")    profile_step = true;
        else if (a == "--no-wy")           no_wy        = true;
        else if (a == "--serve-stdin")     serve_stdin  = true;
        else if (a == "--serve-batch")     serve_batch  = true;
        else if (a == "--max-slots")       max_slots    = std::max(1, std::min(16, std::stoi(next())));
        else if (a == "--max-parked-slots") max_parked_slots = std::max(0, std::min(48, std::stoi(next())));
        else if (a == "--bench-batch")     bench_batch  = std::max(1, std::min(16, std::stoi(next())));
        else if (a == "--mode")            mode         = next();
        else if (a == "--ids")             ids_str      = next();
        else if (a == "--ids-list")        ids_list_str = next();
        else if (a == "--ids-file" || a == "--prompts-file") ids_file = next();
        else if (a == "--quiet")           { /* accepted for eval_accuracy.py compatibility */ }
        else if (a == "--stop-ids")        stop_str     = next();
        else if (a == "--ignore-eos")      ignore_eos   = true;
        else if (a == "--max-seq")         max_seq      = std::stoi(next());
        else if (a == "--max-new")         max_new      = std::stoi(next());
        else if (a == "--temp" || a == "--temperature") cli_sp.temperature = std::max(0.0f, std::stof(next()));
        else if (a == "--think-temp" || a == "--think-temperature") cli_sp.think_temperature = std::max(0.0f, std::stof(next()));
        else if (a == "--top-p")           cli_sp.top_p              = std::stof(next());
        else if (a == "--top-k")           cli_sp.top_k              = std::max(0, std::stoi(next()));
        else if (a == "--min-p")           cli_sp.min_p              = std::max(0.0f, std::min(1.0f, std::stof(next())));
        else if (a == "--presence-penalty")   cli_sp.presence_penalty   = std::stof(next());
        else if (a == "--frequency-penalty")  cli_sp.frequency_penalty  = std::stof(next());
        else if (a == "--repetition-penalty") cli_sp.repetition_penalty = std::stof(next());
        else if (a == "--seed")            cli_sp.seed               = std::stoull(next());
        else if (a == "--vram-reserve-mb") vram_res     = std::stoi(next());
        else if (a == "--force-vram-mb")   force_vram   = std::stoi(next());
        else if (a == "--residency-policy") { residency_policy_arg = next(); residency_policy_explicit = true; }
        else if (a == "--kv") {
            std::string km = next();
            if      (km == "bf16") kv_mode = 0;
            else if (km == "int8") kv_mode = 1;
            else if (km == "int4") kv_mode = 2;
            else                   kv_mode = -1;
        }
    }

    int saved_proto_stdout_fd = -1;
    if (serve_stdin || serve_batch) {
        fflush(stdout);
        saved_proto_stdout_fd = dup(STDOUT_FILENO);
        if (saved_proto_stdout_fd >= 0) {
            dup2(STDERR_FILENO, STDOUT_FILENO);
        }
    }
    Qwen4IQEngine eng;
    if (bench_batch > max_slots) max_slots = bench_batch;
    if (serve_batch && max_slots < 2) max_slots = 10;
    eng.max_slots = std::max(1, std::min(16, max_slots));
    eng.max_parked_slots = std::max(0, std::min(48, max_parked_slots));
    eng.total_slots = std::min(64, eng.max_slots + eng.max_parked_slots);
    eng.df_vocab_limit = df_vocab;
    eng.disable_wy = no_wy;
    // Auto-discover sibling LAMQ 5.3-bit expert bundle when not explicitly disabled (ZAKO_NO_LAMQ=1)
    if (lamq_meta.empty() && lamq_experts.empty() && !std::getenv("ZAKO_NO_LAMQ")) {
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path mroot = fs::path(model_path).parent_path().parent_path();
        if (!mroot.empty()) {
            fs::path cand_meta = mroot / "LookAtMyQuant-5.3-13.5GB" / "lamq_meta.bin";
            fs::path cand_exp  = mroot / "LookAtMyQuant-5.3-13.5GB" / "lamq_experts.bin";
            if (fs::is_regular_file(cand_meta, ec) && fs::is_regular_file(cand_exp, ec)) {
                lamq_meta = cand_meta.string();
                lamq_experts = cand_exp.string();
                fprintf(stderr, "[zako-core] Auto-discovered LAMQ bundle: %s\n", cand_meta.parent_path().c_str());
            }
        }
    }
    eng.lamq_experts_path = lamq_experts;
    eng.lamq_meta_path    = lamq_meta;
    eng.lamq_router_mode  = router_mode;
    // Auto-discover sibling PLE GGUF next to --model when default --ple-gguf path is absent:
    // scan .gguf headers in the model directory and pick the shard containing per_layer_token_embd.weight.
    if (access(ple_path.c_str(), R_OK) != 0) {
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path mdir = fs::path(model_path).parent_path();
        if (!mdir.empty() && fs::exists(mdir, ec)) {
            std::vector<fs::path> gguf_cands;
            for (const auto& ent : fs::directory_iterator(mdir, ec)) {
                if (!ent.is_regular_file(ec)) continue;
                auto ep = ent.path();
                if (ep.extension() == ".gguf") gguf_cands.push_back(ep);
            }
            std::sort(gguf_cands.begin(), gguf_cands.end());
            std::string matched_ple_gguf;
            std::string largest_gguf;
            uintmax_t best_sz = 0;
            for (const auto& ep : gguf_cands) {
                std::string sp = ep.string();
                if (matched_ple_gguf.empty() && gguf_has_tensor(sp, "per_layer_token_embd.weight")) {
                    matched_ple_gguf = sp;
                }
                uintmax_t sz = fs::file_size(ep, ec);
                if (!ec && sz > best_sz) { best_sz = sz; largest_gguf = sp; }
            }
            std::string chosen = !matched_ple_gguf.empty() ? matched_ple_gguf : largest_gguf;
            if (!chosen.empty()) {
                ple_path = chosen;
                fprintf(stderr, "[zako-core] Auto-discovered PLE GGUF: %s\n", ple_path.c_str());
            }
        }
    }
    eng.init(model_path, ple_path, dflash_path, cvec_path, exp_prof, max_seq, kv_mode, vram_res, force_vram, cvec_scale);
    bw_contract::ExpertResidencyManager residency_mgr;
    {
        bool policy_ok = true;
        auto req_pol = bw_contract::parse_residency_policy(residency_policy_arg.c_str(), &policy_ok);
        if (residency_policy_explicit && !policy_ok) {
            fprintf(stderr, "[zako-core][residency] Unknown policy '%s'; safely falling back to static\n",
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
        if (residency_mgr.active_policy() == bw_contract::ResidencyPolicy::STATIC_ROUTING_RANKED) {
            if (residency_policy_explicit || residency_mgr.fallback_triggered()) {
                eng.use_dynamic_residency = false;
            }
        }
        if (residency_policy_explicit || std::getenv("ZAKO_RESIDENCY_TELEMETRY")) {
            fprintf(stderr, "[RESIDENCY] %s\n", residency_mgr.to_json().c_str());
        }
    }
    if (!dump_prof.empty() || (eng.use_dynamic_residency && eng.vram_experts < eng.total_experts)) eng.enable_expert_profiler();
    if (!dump_df_tr.empty()) { eng.df_trace_fp = fopen(dump_df_tr.c_str(), "wb"); if (!eng.df_trace_fp) { fprintf(stderr, "Cannot open %s\n", dump_df_tr.c_str()); return 1; } }
    if (profile_step) eng.profile_step_latency();

    auto stop_ids = ignore_eos ? std::vector<int64_t>{} : parse_i64_csv(stop_str);

    if (bench_batch > 0) {
        int B = bench_batch;
        auto base_prompt = parse_i64_csv(ids_str);
        // Distinct prompts per concurrent user (append user-specific token variation)
        std::vector<std::vector<int64_t>> user_prompts(B, base_prompt);
        for (int u = 1; u < B; ++u) user_prompts[u].push_back(220 + u);
        // 1. Verify exact 0-DIFF parity of slot 0 against solo B=1 decode (32 tokens)
        double pf0 = 0.0, dec0 = 0.0;
        eng.bind_slot(0);
        auto solo_out = eng.generate_nospec(user_prompts[0], std::min(32, max_new), stop_ids, pf0, dec0, false);

        // 2. Prefill all B concurrent users into slots 0..B-1
        std::vector<int> slots(B), pos(B);
        std::vector<int64_t> cur_toks(B), next_toks(B);
        std::vector<std::vector<int64_t>> batch_outs(B);
        double total_pf_s = 0.0;
        size_t total_pf_toks = 0;
        for (int u = 0; u < B; ++u) {
            slots[u] = u;
            double pfs = 0.0;
            cur_toks[u] = eng.prefill_slot(u, user_prompts[u], pos[u], pfs);
            total_pf_s += pfs;
            total_pf_toks += user_prompts[u].size();
            batch_outs[u].push_back(cur_toks[u]);
        }

        // 3. Lockstep batched decode for max_new - 1 steps across ALL B concurrent users!
        auto t0 = std::chrono::high_resolution_clock::now();
        int steps = std::max(1, max_new - 1);
        for (int st = 0; st < steps; ++st) {
            eng.forward_batch_decode(B, slots.data(), cur_toks.data(), pos.data(), next_toks.data());
            for (int u = 0; u < B; ++u) {
                pos[u]++;
                cur_toks[u] = next_toks[u];
                batch_outs[u].push_back(cur_toks[u]);
            }
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double dec_s = std::chrono::duration<double>(t1 - t0).count();
        size_t total_dec_toks = (size_t)B * steps;
        double agg_tps = (double)total_dec_toks / dec_s;
        double per_user_tps = agg_tps / (double)B;
        int match_n = 0, cmp_n = std::min((int)solo_out.size(), (int)batch_outs[0].size());
        for (int i = 0; i < cmp_n; ++i) if (solo_out[i] == batch_outs[0][i]) match_n++;
        int eff_ctx_cap = (eng.d_kv_page_table != nullptr) ? eng.max_seq : eng.slot_max_seq;
        printf("BATCH_BENCH B=%d max_slots=%d slot_max_seq=%d paged_kv=%d pf_tps=%.1f agg_dec_tps=%.1f per_user_tps=%.1f step_ms=%.2f parity=%d/%d\n",
               B, eng.max_slots, eff_ctx_cap, (eng.d_kv_page_table != nullptr) ? 1 : 0,
               (double)total_pf_toks / std::max(1e-9, total_pf_s),
               agg_tps, per_user_tps, (dec_s * 1000.0) / steps, match_n, cmp_n);
        fflush(stdout);
        return 0;
    }

    if (serve_batch) {
        struct Req {
            std::string id;
            int slot = -1;
            int max_new = 512;
            int gen_cnt = 0;
            int pos = 0;
            int64_t cur_tok = 0;
            double pf_s = 0.0;
            std::chrono::high_resolution_clock::time_point t_dec0;
            std::vector<int64_t> prompt;
            std::vector<int64_t> stops;
        };
        std::mutex q_mtx;
        std::deque<Req> pending;
        std::atomic<bool> quit_flag{false};
        std::thread reader([&]() {
            std::string line;
            while (std::getline(std::cin, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty()) continue;
                if (line == "QUIT") { quit_flag.store(true); break; }
                std::istringstream iss(line);
                std::string cmd, req_id, req_stops_str, req_ids_str;
                int req_max_new = 512;
                if (!(iss >> cmd >> req_id >> req_max_new >> req_stops_str >> req_ids_str) || cmd != "ADD") {
                    printf("ERR %s bad_request\n", req_id.empty() ? "-" : req_id.c_str());
                    fflush(stdout);
                    continue;
                }
                Req r;
                r.id = req_id;
                r.stops = (req_stops_str == "-" || req_stops_str == "none") ? std::vector<int64_t>{} : parse_i64_csv(req_stops_str);
                r.prompt = parse_i64_csv(req_ids_str);
                int max_ctx_limit = (eng.d_kv_page_table != nullptr) ? eng.max_seq : eng.slot_max_seq;
                char ctx_err[256] = {};
                if (!bw_contract::HardwareProfile::validate_context_bounds((int)r.prompt.size(), req_max_new, max_ctx_limit, false, ctx_err, sizeof(ctx_err))) {
                    printf("ERR %s context_overflow %s\n", req_id.c_str(), ctx_err);
                    fflush(stdout);
                    continue;
                }
                int batch_avail = max_ctx_limit - (int)r.prompt.size() - 16;
                r.max_new = std::max(1, std::min(batch_avail, req_max_new));
                std::lock_guard<std::mutex> lk(q_mtx);
                pending.push_back(std::move(r));
            }
            quit_flag.store(true);
        });

        int max_ctx_limit = (eng.d_kv_page_table != nullptr) ? eng.max_seq : eng.slot_max_seq;
        if (saved_proto_stdout_fd >= 0) {
            fflush(stdout);
            dup2(saved_proto_stdout_fd, STDOUT_FILENO);
            close(saved_proto_stdout_fd);
            saved_proto_stdout_fd = -1;
        }
        printf("READY %d %d\n", eng.max_slots, max_ctx_limit);
        fflush(stdout);

        std::vector<Req> active;
        while (true) {
            // 1. Admit pending requests into free slots (KV-page-aware dynamic admission with host overflow & MemAvailable backpressure!)
            while ((int)active.size() < eng.max_slots) {
                Req next_r;
                bool kv_wait = false;
                bool kv_impossible = false;
                {
                    std::lock_guard<std::mutex> lk(q_mtx);
                    if (pending.empty()) break;
                    if (eng.d_kv_page_table != nullptr) {
                        const auto& cand = pending.front();
                        int peak_toks = std::min(max_ctx_limit, (int)cand.prompt.size() + cand.max_new + 1);
                        int res_pg = eng.kv_pages_needed_for(peak_toks);
                        int prompt_pg = eng.kv_pages_needed_for((int)cand.prompt.size() + 2);
                        int total_cap_pg = eng.kv_total_capacity_pages();
                        if (res_pg > eng.kv_num_pages || (active.empty() && res_pg > total_cap_pg)) {
                            next_r = std::move(pending.front());
                            pending.pop_front();
                            kv_impossible = true;
                        } else if (eng.kv_unreserved_pages() < res_pg || eng.kv_total_free_and_expandable_pages() < prompt_pg) {
                            kv_wait = true;
                        }
                    }
                    if (!kv_wait && !kv_impossible) {
                        next_r = std::move(pending.front());
                        pending.pop_front();
                    }
                }
                if (kv_impossible) {
                    printf("ERR %s oom_kv\n", next_r.id.c_str());
                    fflush(stdout);
                    continue;
                }
                if (kv_wait) break;
                int free_sl = eng.slot_scheduler.acquire_active();
                if (free_sl < 0) break;
                next_r.slot = free_sl;
                next_r.cur_tok = eng.prefill_slot(free_sl, next_r.prompt, next_r.pos, next_r.pf_s);
                if (eng.d_kv_page_table != nullptr) {
                    int peak_toks = std::min(max_ctx_limit, (int)next_r.prompt.size() + next_r.max_new + 1);
                    if (free_sl < (int)eng.slot_kv_reserved_pages.size()) {
                        eng.slot_kv_reserved_pages[free_sl] = eng.kv_pages_needed_for(peak_toks);
                    }
                }
                next_r.gen_cnt = 1;
                next_r.t_dec0 = std::chrono::high_resolution_clock::now();
                printf("TOK %s %lld\n", next_r.id.c_str(), (long long)next_r.cur_tok);
                bool hit_stop = false;
                for (auto st : next_r.stops) if (next_r.cur_tok == st) hit_stop = true;
                if (hit_stop || next_r.gen_cnt >= next_r.max_new || next_r.pos >= max_ctx_limit - 2) {
                    double pf_tps = (double)next_r.prompt.size() / std::max(1e-9, next_r.pf_s);
                    printf("DONE %s %d %.1f 0.0\n", next_r.id.c_str(), next_r.gen_cnt, pf_tps);
                    eng.release_slot_kv_pages(free_sl);
                    eng.slot_scheduler.release_slot(free_sl);
                } else {
                    active.push_back(std::move(next_r));
                }
                fflush(stdout);
            }

            if (active.empty()) {
                if (quit_flag.load()) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }

            // 1b. Pre-step dynamic KV page growth check (gracefully finish if shared pool is 100% full)
            if (eng.d_kv_page_table != nullptr) {
                std::vector<Req> runnable;
                runnable.reserve(active.size());
                auto t_chk = std::chrono::high_resolution_clock::now();
                bool freed_any = false;
                for (auto& r : active) {
                    if (!eng.ensure_slot_kv_pages(r.slot, r.pos + 1)) {
                        double dec_s = std::chrono::duration<double>(t_chk - r.t_dec0).count();
                        double pf_tps = (double)r.prompt.size() / std::max(1e-9, r.pf_s);
                        double dec_tps = (r.gen_cnt > 1 && dec_s > 0.0) ? ((double)(r.gen_cnt - 1) / dec_s) : 0.0;
                        printf("DONE %s %d %.1f %.1f\n", r.id.c_str(), r.gen_cnt, pf_tps, dec_tps);
                        eng.release_slot_kv_pages(r.slot);
                        eng.slot_scheduler.release_slot(r.slot);
                        freed_any = true;
                    } else {
                        runnable.push_back(std::move(r));
                    }
                }
                if (freed_any) fflush(stdout);
                active.swap(runnable);
                if (active.empty()) continue;
            }

            // 2. Step all active concurrent users in ONE batched forward pass!
            int B = (int)active.size();
            int slots[16], pos[16];
            int64_t toks[16], out_toks[16];
            for (int b = 0; b < B; ++b) {
                slots[b] = active[b].slot;
                pos[b]   = active[b].pos;
                toks[b]  = active[b].cur_tok;
            }
            eng.forward_batch_decode(B, slots, toks, pos, out_toks);

            std::vector<Req> still_active;
            still_active.reserve(B);
            auto t_now = std::chrono::high_resolution_clock::now();
            for (int b = 0; b < B; ++b) {
                auto& r = active[b];
                r.pos++;
                r.cur_tok = out_toks[b];
                r.gen_cnt++;
                printf("TOK %s %lld\n", r.id.c_str(), (long long)r.cur_tok);
                bool hit_stop = false;
                for (auto st : r.stops) if (r.cur_tok == st) hit_stop = true;
                if (hit_stop || r.gen_cnt >= r.max_new || r.pos >= max_ctx_limit - 2) {
                    double dec_s = std::chrono::duration<double>(t_now - r.t_dec0).count();
                    double pf_tps = (double)r.prompt.size() / std::max(1e-9, r.pf_s);
                    double dec_tps = (r.gen_cnt > 1 && dec_s > 0.0) ? ((double)(r.gen_cnt - 1) / dec_s) : 0.0;
                    printf("DONE %s %d %.1f %.1f\n", r.id.c_str(), r.gen_cnt, pf_tps, dec_tps);
                    eng.release_slot_kv_pages(r.slot);
                    eng.slot_scheduler.release_slot(r.slot);
                } else {
                    still_active.push_back(std::move(r));
                }
            }
            fflush(stdout);
            active.swap(still_active);
            if (active.empty()) eng.rebalance_experts(6);
        }
        if (reader.joinable()) reader.join();
        return 0;
    }

    if (serve_stdin) {
        std::vector<int64_t> w_ids = {9707, 1879};
        double wp = 0.0, wd = 0.0, wa = 1.0;
        eng.generate_nospec(w_ids, 4, stop_ids, wp, wd, false);
        if (eng.has_dflash) eng.generate_spec(w_ids, 8, stop_ids, true, wp, wd, wa, false);
        if (saved_proto_stdout_fd >= 0) {
            fflush(stdout);
            dup2(saved_proto_stdout_fd, STDOUT_FILENO);
            close(saved_proto_stdout_fd);
            saved_proto_stdout_fd = -1;
        }
        printf("READY\n");
        fflush(stdout);
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line == "QUIT") break;
            if (line == "CANCEL") continue;
            if (line.rfind("FREEZE_RESIDENCY ", 0) == 0) {
                bool fr = (atoi(line.c_str() + 17) != 0);
                eng.use_dynamic_residency = !fr;
                eng.use_stage_decode_cache = !fr;
                if (fr) eng.evict_stage_decode_cache();
                else    eng.populate_stage_decode_cache();
                printf("OK\n"); fflush(stdout);
                continue;
            }
            std::istringstream iss(line);
            std::string cmd, req_mode, req_stops_str, req_ids_str;
            int req_max_new = 512;
            if (!(iss >> cmd >> req_mode >> req_max_new >> req_stops_str >> req_ids_str) || cmd != "GEN") {
                printf("ERR bad_request\n");
                fflush(stdout);
                continue;
            }
            auto req_prompt = parse_i64_csv(req_ids_str);
            if (req_prompt.empty()) {
                printf("ERR empty_prompt\n");
                fflush(stdout);
                continue;
            }
            char ctx_err[256] = {};
            if (!bw_contract::HardwareProfile::validate_context_bounds((int)req_prompt.size(), req_max_new, eng.max_seq, false, ctx_err, sizeof(ctx_err))) {
                printf("ERR context_overflow %zu %d %s\n", req_prompt.size(), eng.max_seq, ctx_err);
                fflush(stdout);
                continue;
            }
            int avail = eng.max_seq - (int)req_prompt.size() - 16;
            if (req_max_new < 1) req_max_new = 1;
            if (req_max_new > avail) req_max_new = avail;
            auto req_stops = (req_stops_str == "-" || req_stops_str == "none") ? std::vector<int64_t>{} : parse_i64_csv(req_stops_str);
            Qwen4IQEngine::SamplingParams sp;
            std::string kv_tok;
            while (iss >> kv_tok) {
                auto eq = kv_tok.find('=');
                if (eq == std::string::npos) continue;
                std::string k = kv_tok.substr(0, eq);
                std::string v = kv_tok.substr(eq + 1);
                try {
                    if      (k == "temp")       sp.temperature        = std::max(0.0f, std::stof(v));
                    else if (k == "think_temp") sp.think_temperature  = std::max(0.0f, std::stof(v));
                    else if (k == "in_think")   sp.start_in_think     = (v == "1" || v == "true") ? 1 : 0;
                    else if (k == "top_p")      sp.top_p              = std::stof(v);
                    else if (k == "top_k")      sp.top_k              = std::max(0, std::stoi(v));
                    else if (k == "min_p")      sp.min_p              = std::max(0.0f, std::min(1.0f, std::stof(v)));
                    else if (k == "pres")  sp.presence_penalty   = std::stof(v);
                    else if (k == "freq")  sp.frequency_penalty  = std::stof(v);
                    else if (k == "rep")   sp.repetition_penalty = std::stof(v);
                    else if (k == "seed")  sp.seed               = std::stoull(v);
                } catch (...) {}
            }
            auto check_stdin_cancel = [&]() -> bool {
                bool has_data = (std::cin.rdbuf()->in_avail() > 0);
                if (!has_data) {
                    struct pollfd pfd;
                    pfd.fd = STDIN_FILENO;
                    pfd.events = POLLIN;
                    pfd.revents = 0;
                    has_data = (poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN));
                }
                if (has_data) {
                    int ch = std::cin.peek();
                    if (ch == 'C') {
                        std::string cline;
                        std::getline(std::cin, cline);
                        if (!cline.empty() && cline.back() == '\r') cline.pop_back();
                        if (cline == "CANCEL") return true;
                    }
                }
                return false;
            };
            double pf_s = 1e-9, dec_s = 1e-9, avg_acc = 1.0;
            std::vector<int64_t> out;
            if (req_mode == "nospec" || (req_mode != "lookup" && !eng.has_dflash)) {
                out = eng.generate_nospec(req_prompt, req_max_new, req_stops, pf_s, dec_s, true, sp, check_stdin_cancel);
            } else if (req_mode == "lookup") {
                out = eng.generate_spec(req_prompt, req_max_new, req_stops, true, pf_s, dec_s, avg_acc, true, false, sp, false, check_stdin_cancel);
            } else {
                bool use_pl = (req_mode == "hybrid");
                bool strict_hc = (req_mode == "hybrid-copy") || (std::getenv("QWEN4_HYBRID_COPY") != nullptr);
                out = eng.generate_spec(req_prompt, req_max_new, req_stops, use_pl, pf_s, dec_s, avg_acc, true, strict_hc, sp, true, check_stdin_cancel);
            }
            double pf_tps = (pf_s > 0.0) ? ((double)req_prompt.size() / pf_s) : 0.0;
            double dec_tps = (out.size() > 1 && dec_s > 0.0) ? ((double)(out.size() - 1) / dec_s) : 0.0;
            printf("DONE %zu %.1f %.1f %.3f\n", out.size(), pf_tps, dec_tps, avg_acc);
            fflush(stdout);
            eng.rebalance_experts(6);
        }
        return 0;
    }

    std::vector<std::vector<int64_t>> prompts;
    if (!ids_file.empty()) {
        std::ifstream ifs(ids_file);
        if (!ifs) { fprintf(stderr, "Cannot open ids-file %s\n", ids_file.c_str()); return 1; }
        std::string line;
        while (std::getline(ifs, line)) {
            if (!line.empty()) prompts.push_back(parse_i64_csv(line));
        }
    } else if (!ids_list_str.empty()) {
        std::stringstream ss(ids_list_str);
        std::string item;
        while (std::getline(ss, item, ';')) {
            if (!item.empty()) prompts.push_back(parse_i64_csv(item));
        }
    } else {
        prompts.push_back(parse_i64_csv(ids_str));
    }

    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        const auto& pr = prompts[pi];
        int eff_max_new = max_new;
        char ctx_err[256] = {};
        if (!bw_contract::HardwareProfile::validate_context_bounds((int)pr.size(), eff_max_new, eng.max_seq, false, ctx_err, sizeof(ctx_err))) {
            fprintf(stderr, "ERROR: context_overflow: %s\n", ctx_err);
            return 2;
        }
        int cli_avail = eng.max_seq - (int)pr.size() - 16;
        if (eff_max_new > cli_avail) eff_max_new = cli_avail;
        printf("=== PROMPT_IDX %zu (%zu tokens, max_new=%d) ===\n", pi, pr.size(), eff_max_new);
        if (mode == "verify-rollback") {
            bool ok = eng.verify_state_rollback_integrity(pr, eff_max_new);
            return ok ? 0 : 3;
        }
        std::vector<int64_t> ns_out, df_out;
        if (mode == "nospec" || mode == "both" || mode == "hybrid-both" || mode == "hybrid-copy-both") {
            double pf_s = 0, dec_s = 0;
            ns_out = eng.generate_nospec(pr, eff_max_new, stop_ids, pf_s, dec_s, false, cli_sp);
            double dec_tps = (ns_out.size() > 1) ? ((ns_out.size() - 1) / dec_s) : 0.0;
            printf("[NOSPEC]  %zu tokens | %.1f tok/s | prefill=%.1f tok/s (ttft=%.3fs) | first 16 ids:",
                   ns_out.size(), dec_tps, pr.size() / pf_s, pf_s);
            for (size_t k = 0; k < std::min<size_t>(16, ns_out.size()); ++k) printf(" %lld", (long long)ns_out[k]);
            printf("\nALL_NOSPEC_IDS:");
            for (size_t k = 0; k < ns_out.size(); ++k) printf("%s%lld", k ? "," : "", (long long)ns_out[k]);
            printf("\n");
        }
        if (mode == "lookup") {
            double pf_s = 0, dec_s = 0, avg_acc = 1.0;
            df_out = eng.generate_spec(pr, eff_max_new, stop_ids, true, pf_s, dec_s, avg_acc, false, false, cli_sp, false);
            double dec_tps = (df_out.size() > 1) ? ((df_out.size() - 1) / dec_s) : 0.0;
            printf("[LOOKUP] %zu tokens | %.1f tok/s | avg_accept=%.3f | prefill=%.1f tok/s (ttft=%.3fs) | first 16 ids:",
                   df_out.size(), dec_tps, avg_acc, pr.size() / pf_s, pf_s);
            for (size_t k = 0; k < std::min<size_t>(16, df_out.size()); ++k) printf(" %lld", (long long)df_out[k]);
            printf("\nALL_DFLASH2_IDS:");
            for (size_t k = 0; k < df_out.size(); ++k) printf("%s%lld", k ? "," : "", (long long)df_out[k]);
            printf("\n");
        }
        if ((mode == "dflash" || mode == "dflash2" || mode == "hybrid" || mode == "hybrid-copy" || mode == "both" || mode == "hybrid-both" || mode == "hybrid-copy-both") && eng.has_dflash) {
            double pf_s = 0, dec_s = 0, avg_acc = 1.0;
            bool use_pl = (mode == "hybrid" || mode == "hybrid-both");
            bool strict_hc = (mode == "hybrid-copy" || mode == "hybrid-copy-both");
            df_out = eng.generate_spec(pr, eff_max_new, stop_ids, use_pl, pf_s, dec_s, avg_acc, false, strict_hc, cli_sp, true);
            double dec_tps = (df_out.size() > 1) ? ((df_out.size() - 1) / dec_s) : 0.0;
            printf("[%s] %zu tokens | %.1f tok/s | avg_accept=%.3f | prefill=%.1f tok/s (ttft=%.3fs) | first 16 ids:",
                   strict_hc ? "HYBRID-COPY" : (use_pl ? "HYBRID" : "DFLASH2"), df_out.size(), dec_tps, avg_acc, pr.size() / pf_s, pf_s);
            for (size_t k = 0; k < std::min<size_t>(16, df_out.size()); ++k) printf(" %lld", (long long)df_out[k]);
            printf("\nALL_DFLASH2_IDS:");
            for (size_t k = 0; k < df_out.size(); ++k) printf("%s%lld", k ? "," : "", (long long)df_out[k]);
            printf("\n");
        }
        if ((mode == "both" || mode == "hybrid-both" || mode == "hybrid-copy-both") && !ns_out.empty() && !df_out.empty()) {
            size_t n = std::min(ns_out.size(), df_out.size());
            size_t match = 0;
            while (match < n && ns_out[match] == df_out[match]) match++;
            printf("[PARITY]  %zu/%zu exact match (%s)\n", match, n, (match == n && ns_out.size() == df_out.size()) ? "0-DIFF PASS" : "DIFF");
        }
        fflush(stdout);
    }
    if (!dump_prof.empty()) eng.dump_expert_profile(dump_prof);
    return 0;
}
