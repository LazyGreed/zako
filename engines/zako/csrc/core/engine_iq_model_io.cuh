#pragma once
// .q4iq binary reader, GMat/LayerWeights/DFlashLayer descriptors, GGUF helpers, and utility kernels.

#include <atomic>
#include "../include/parallel_slab_loader.hpp"

#if defined(__linux__)
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <fcntl.h>
#endif

__global__ void k_qsa_tile_pos_offset(const int* __restrict__ base_pos, int offset, int* __restrict__ out_pos) {
    out_pos[0] = base_pos[0] + offset;
}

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

    // Opt-in bounded single-buffer read-ahead. Disabled by default, so
    // read_slice keeps the synchronous 64 MiB loop. When enabled, one staging
    // buffer bounded by `readahead_cap` is reused: the next chunk is hinted to
    // the page cache before the current chunk is read. Cancellation is polled
    // between chunks and releases the staging buffer.
    size_t readahead_cap = 0;
    std::vector<uint8_t> readahead_staging;

    bool readahead_enabled() const { return readahead_cap != 0; }
    size_t readahead_staging_bytes() const { return readahead_staging.size(); }
    size_t readahead_staging_capacity() const { return readahead_staging.capacity(); }

    void release_readahead_staging() { std::vector<uint8_t>().swap(readahead_staging); }

    void enable_readahead(size_t cap_bytes) {
        readahead_cap = cap_bytes;
        if (cap_bytes == 0 || readahead_staging.capacity() > cap_bytes) release_readahead_staging();
    }

    void configure_readahead_from_env() {
        const char* e = std::getenv("BW_TENSOR_READAHEAD_MB");
        if (!e || !e[0]) return;
        const int mb = std::atoi(e);
        if (mb > 0) enable_readahead((size_t)mb << 20);
    }

    // Synchronous body; assumes fp is positioned at file_off.
    void read_slice_sync(void* dst, size_t nbytes) {
        size_t done = 0;
        uint8_t* p = reinterpret_cast<uint8_t*>(dst);
        while (done < nbytes) {
            size_t chunk = std::min<size_t>(nbytes - done, 64ULL << 20);
            size_t got = fread(p + done, 1, chunk, fp);
            if (got == 0) { fprintf(stderr, "Short read in %s\n", path.c_str()); std::exit(1); }
            done += got;
        }
    }

    // Cancelled is any callable returning true when the caller wants to stop.
    // Returns the bytes delivered; a cancelled read leaves the staging buffer
    // released and the file positioned after the last staged chunk.
    template <class Cancelled>
    size_t read_slice_buffered_until(uint64_t file_off, void* dst, size_t nbytes, Cancelled&& cancelled) {
        if (nbytes == 0) return 0;
        fseeko(fp, (int64_t)file_off, SEEK_SET);
        if (!readahead_enabled()) { read_slice_sync(dst, nbytes); return nbytes; }
        if (cancelled()) { release_readahead_staging(); return 0; } // pre-cancel frees staging
        const size_t chunk_cap = std::min(readahead_cap, nbytes);
        // High-water sizing: never shrink, so a small tensor between large ones
        // does not re-zero the buffer on the next resize. Reserve first: resize
        // alone may grow geometrically past chunk_cap and break the strict cap.
        if (readahead_staging.size() < chunk_cap) {
            readahead_staging.reserve(chunk_cap);
            readahead_staging.resize(chunk_cap);
        }
        uint8_t* p = reinterpret_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < nbytes) {
            const size_t chunk = std::min(nbytes - done, chunk_cap);
#if defined(__linux__)
            // Hint the next chunk before blocking on this one, so the kernel
            // fills the page cache during the read, not just the copy-out.
            if (done + chunk < nbytes)
                ::readahead(fileno(fp), (off_t)(file_off + done + chunk),
                            std::min(nbytes - done - chunk, chunk_cap));
#endif
            const size_t got = fread(readahead_staging.data(), 1, chunk, fp);
            if (got == 0) { fprintf(stderr, "Short read in %s\n", path.c_str()); std::exit(1); }
            memcpy(p + done, readahead_staging.data(), got);
            done += got;
            if (done < nbytes && cancelled()) { release_readahead_staging(); break; }
        }
        return done;
    }

    size_t read_slice_buffered(uint64_t file_off, void* dst, size_t nbytes, const std::atomic<bool>* cancel) {
        return read_slice_buffered_until(file_off, dst, nbytes,
                                         [cancel] { return cancel && cancel->load(std::memory_order_relaxed); });
    }

    void read_slice(uint64_t file_off, void* dst, size_t nbytes) {
        if (readahead_enabled()) {
            if (read_slice_buffered_until(file_off, dst, nbytes, [] { return false; }) != nbytes) {
                fprintf(stderr, "Short read in %s\n", path.c_str()); std::exit(1);
            }
        } else if (nbytes >= (8ULL << 20)) {
            if (!zako_io::parallel_pread(fileno(fp), dst, nbytes, file_off)) {
                fprintf(stderr, "Short parallel_pread in %s\n", path.c_str()); std::exit(1);
            }
        } else {
            fseeko(fp, (int64_t)file_off, SEEK_SET);
            read_slice_sync(dst, nbytes);
        }
    }

    void read_tensor_host(const std::string& name, void* dst) {
        const auto& e = entry(name);
        read_slice(e.offset, dst, e.nbytes);
    }

    void close() { if (fp) { fclose(fp); fp = nullptr; } release_readahead_staging(); }
};

// Host-only read-ahead tests compile just the reader above.
#ifndef ZAKO_TENSOR_READAHEAD_ONLY

// Lightweight tensor descriptor (device or zero-copy UVA pointer + GGML type + shape)
struct GMat {
    const uint8_t* ptr = nullptr;
    uint32_t gtype     = 0;
    int N              = 0;
    int K              = 0;
    size_t row_bytes   = 0;
    size_t nbytes      = 0;
    bool is_s8tc       = false;
    float fp8_scale    = 0.0f; // precomputed amax/448.0f for Blackwell FP8-TC prefill

    GMat slice_rows(int row0, int new_N) const {
        GMat m = *this;
        m.N = new_N;
        m.fp8_scale = 0.0f;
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
    MoeGateUpLayout moe_gu{};
    uint32_t gu_type = 0, dn_type = 0;
    size_t gu_row_bytes = 0, dn_row_bytes = 0, up_off = 0, dn_off = 0, blob_bytes = 0;

    inline bool is_pure_q4k_moe() const {
        return !moe_gu.is_split() && gu_type == GGML_TYPE_Q4_K && dn_type == GGML_TYPE_Q4_K;
    }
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
    uint32_t* d_uva_mask = nullptr;        // [8] 256-bit bitmask: 1 iff expert resides in pinned host UVA
    std::array<uint32_t, 8> h_uva_mask{};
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

#endif // ZAKO_TENSOR_READAHEAD_ONLY

