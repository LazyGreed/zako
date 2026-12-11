#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <map>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <stdexcept>
#include "safetensors_mmap.hpp"
#include "json_lite.hpp"

namespace lamq {

inline float fp16_to_f32_cpu(uint16_t h) {
    uint32_t s = (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            float v = std::ldexp((float)m, -24);
            return s ? -v : v;
        }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float bf16_to_f32_cpu(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16_cpu(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t r = 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)((u + r) >> 16);
}

// In-place FWHT on float[N], then multiply by s_in[i] / sqrt(N)
inline void fwht_inv_row_cpu(float* x, const int8_t* s_in, int N) {
    for (int len = 1; len < N; len <<= 1) {
        for (int i = 0; i < N; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    float inv_sq = 1.0f / std::sqrt((float)N);
    for (int i = 0; i < N; ++i) {
        x[i] = x[i] * inv_sq * (float)s_in[i];
    }
}

inline void decode_row_cpu(
    const std::string& fmt, const uint8_t* codes, float scale,
    const float* lut, const int8_t* s_in, float* out, int D
) {
    if (fmt == "lm8") {
        for (int c = 0; c < D; ++c) out[c] = lut[codes[c]] * scale;
    } else if (fmt == "lm6") {
        int n4 = D >> 2;
        for (int g = 0; g < n4; ++g) {
            uint32_t w = (uint32_t)codes[3*g] | ((uint32_t)codes[3*g+1] << 8) | ((uint32_t)codes[3*g+2] << 16);
            out[4*g + 0] = lut[w & 63u] * scale;
            out[4*g + 1] = lut[(w >> 6) & 63u] * scale;
            out[4*g + 2] = lut[(w >> 12) & 63u] * scale;
            out[4*g + 3] = lut[(w >> 18) & 63u] * scale;
        }
    } else if (fmt == "lm5") {
        const uint32_t* w = reinterpret_cast<const uint32_t*>(codes);
        int wpr = (D * 5 + 31) >> 5;
        for (int c = 0; c < D; ++c) {
            uint32_t bp = (uint32_t)c * 5u;
            uint32_t wi = bp >> 5, off = bp & 31u;
            uint64_t pair = (uint64_t)w[wi] | ((wi + 1 < (uint32_t)wpr) ? ((uint64_t)w[wi + 1] << 32) : 0ull);
            out[c] = lut[(pair >> off) & 31u] * scale;
        }
    } else if (fmt == "lm4") {
        for (int i = 0; i < (D >> 1); ++i) {
            uint8_t b = codes[i];
            out[2*i] = lut[b & 15u] * scale;
            out[2*i + 1] = lut[(b >> 4) & 15u] * scale;
        }
    } else if (fmt == "rtr2" || fmt == "rtr3" || fmt == "rtr4") {
        int k = (fmt == "rtr2") ? 2 : ((fmt == "rtr3") ? 3 : 4);
        const uint32_t* w = reinterpret_cast<const uint32_t*>(codes);
        int wpr = (D * k + 31) >> 5;
        for (int c = 0; c < D; ++c) {
            uint32_t bp = (uint32_t)(D - 1 - c) * (uint32_t)k;
            uint32_t wi = bp >> 5, off = bp & 31u;
            uint64_t pair = (uint64_t)w[wi] | ((wi + 1 < (uint32_t)wpr) ? ((uint64_t)w[wi + 1] << 32) : 0ull);
            out[c] = lut[(pair >> off) & 0xFFFu] * scale;
        }
    } else {
        throw std::runtime_error("Unsupported CPU row fmt: " + fmt);
    }
    fwht_inv_row_cpu(out, s_in, D);
}

// ============================================================================
// PackedQwen4EmbedCPU: mmap-backed bucketed embedding table (182 MB)
// ============================================================================
class PackedQwen4EmbedCPU {
    SafetensorsFile st;
    int V = 0, D = 0;
    const uint8_t* row_to_bucket_u8 = nullptr;
    const int32_t* row_to_bucket_i32 = nullptr;
    const int32_t* row_to_local = nullptr;

    struct Bucket {
        std::string fmt;
        const uint8_t* codes = nullptr;
        const uint16_t* dense = nullptr;
        bool dense_is_bf16 = false;
        const uint16_t* scales = nullptr;
        const int8_t* s_in = nullptr;
        const float* lut = nullptr;
        size_t row_code_bytes = 0;
    };
    std::vector<Bucket> buckets;

public:
    void open(const std::string& model_dir, const std::map<std::string, std::vector<float>>& luts) {
        auto meta = JsonParser::parse_file(model_dir + "/embed_meta.json");
        V = meta["shape"][0].as_int();
        D = meta["shape"][1].as_int();
        st.open(model_dir + "/embed_packed.safetensors");

        auto& rtb = st.get("row_to_bucket");
        if (rtb.dtype == "U8") row_to_bucket_u8 = reinterpret_cast<const uint8_t*>(st.tensor_ptr("row_to_bucket"));
        else row_to_bucket_i32 = reinterpret_cast<const int32_t*>(st.tensor_ptr("row_to_bucket"));
        row_to_local = reinterpret_cast<const int32_t*>(st.tensor_ptr("row_to_local"));

        auto& b_arr = meta["buckets"].arr;
        buckets.resize(b_arr.size());
        for (size_t i = 0; i < b_arr.size(); ++i) {
            int kb = b_arr[i]["bucket"].as_int();
            std::string fmt = b_arr[i]["fmt"].as_str();
            Bucket& b = buckets[kb];
            b.fmt = fmt;
            std::string p = "b" + std::to_string(kb) + ".";
            if (fmt == "fp16") {
                auto& ti = st.get(p + "dense");
                b.dense = reinterpret_cast<const uint16_t*>(st.tensor_ptr(p + "dense"));
                b.dense_is_bf16 = (ti.dtype == "BF16");
            } else {
                auto& ci = st.get(p + "codes");
                b.codes = reinterpret_cast<const uint8_t*>(st.tensor_ptr(p + "codes"));
                b.row_code_bytes = ci.nbytes / (size_t)ci.shape[0];
                b.scales = reinterpret_cast<const uint16_t*>(st.tensor_ptr(p + "scales"));
                b.s_in = reinterpret_cast<const int8_t*>(st.tensor_ptr(p + "s_in"));
                if (st.has(p + "lut")) b.lut = reinterpret_cast<const float*>(st.tensor_ptr(p + "lut"));
                else b.lut = luts.at(fmt).data();
            }
        }
    }

    // Lookup T tokens -> out_bf16[T * D]
    void lookup_bf16(const int64_t* token_ids, int T, uint16_t* out_bf16) const {
        std::vector<float> tmp(D);
        for (int t = 0; t < T; ++t) {
            int64_t tid = token_ids[t];
            int kb = row_to_bucket_u8 ? (int)row_to_bucket_u8[tid] : row_to_bucket_i32[tid];
            int loc = row_to_local[tid];
            const Bucket& b = buckets[kb];
            uint16_t* dst = out_bf16 + (size_t)t * D;
            if (b.fmt == "fp16") {
                const uint16_t* src = b.dense + (size_t)loc * D;
                if (b.dense_is_bf16) {
                    std::memcpy(dst, src, D * 2);
                } else {
                    for (int c = 0; c < D; ++c) dst[c] = f32_to_bf16_cpu(fp16_to_f32_cpu(src[c]));
                }
            } else {
                float sc = fp16_to_f32_cpu(b.scales[loc]);
                decode_row_cpu(b.fmt, b.codes + (size_t)loc * b.row_code_bytes, sc, b.lut, b.s_in, tmp.data(), D);
                for (int c = 0; c < D; ++c) dst[c] = f32_to_bf16_cpu(tmp[c]);
            }
        }
    }
};

// ============================================================================
// FlashPLENgramCPU: mmap index + pread ple_ngram.bin + exact 64-bit n-gram hash
// ============================================================================
class FlashPLENgramCPU {
    int bin_fd = -1;
    int idx_fd = -1;
    void* idx_mm = nullptr;
    size_t idx_size = 0;
    const uint8_t* bucket_ids = nullptr;
    const uint32_t* block_prefix = nullptr;
    int64_t num_rows = 0;
    int dim = 128;
    int block_rows = 4096;
    int n_buckets = 0;
    static constexpr int PLE_CACHE_SZ = 65536;
    mutable std::vector<int64_t> ple_cache_keys;
    mutable std::vector<uint16_t> ple_cache_vals;

    struct PLEBucket {
        std::string fmt;
        int row_bytes = 0;
        int64_t byte_offset = 0;
        std::vector<int8_t> s_in;
        std::vector<float> mean;
        const float* lut = nullptr;
    };
    std::vector<PLEBucket> buckets;

    int64_t mult[3] = {0, 0, 0};
    int64_t vsizes[16] = {};
    int64_t offsets[16] = {};
    int64_t eos_id = 248044;
    int64_t prev_ctx[2] = {248044, 248044};

public:
    ~FlashPLENgramCPU() {
        if (idx_mm && idx_mm != MAP_FAILED) munmap(idx_mm, idx_size);
        if (idx_fd >= 0) close(idx_fd);
        if (bin_fd >= 0) close(bin_fd);
    }

    void reset_ctx() { prev_ctx[0] = eos_id; prev_ctx[1] = eos_id; }
    void get_ctx(int64_t& p0, int64_t& p1) const { p0 = prev_ctx[0]; p1 = prev_ctx[1]; }
    void set_ctx(int64_t p0, int64_t p1) { prev_ctx[0] = p0; prev_ctx[1] = p1; }
    void advance_ctx(const int64_t* ids, int n) {
        for (int i = 0; i < n; ++i) {
            prev_ctx[0] = prev_ctx[1];
            prev_ctx[1] = ids[i];
        }
    }

    void open(
        const std::string& model_dir,
        const SafetensorsFile& steering,
        const std::map<std::string, std::vector<float>>& luts,
        int64_t eos_token_id
    ) {
        eos_id = eos_token_id;
        reset_ctx();

        std::memcpy(mult, steering.tensor_ptr("model.language_model.layers.1.ple.ple_embedding.layer_multipliers"), 3 * 8);
        std::memcpy(vsizes, steering.tensor_ptr("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"), 16 * 8);
        std::memcpy(offsets, steering.tensor_ptr("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets"), 16 * 8);

        auto meta = JsonParser::parse_file(model_dir + "/ple_ngram_meta.json");
        num_rows = meta["num_rows"].as_i64();
        dim = meta["dim"].as_int();
        block_rows = meta["block_rows"].as_int();
        n_buckets = meta["n_buckets"].as_int();

        SafetensorsFile meta_st;
        meta_st.open(model_dir + "/ple_ngram_meta.safetensors");

        buckets.resize(n_buckets);
        for (auto& bm : meta["buckets"].arr) {
            int kb = bm["bucket"].as_int();
            PLEBucket& b = buckets[kb];
            b.fmt = bm["fmt"].as_str();
            b.row_bytes = bm.has("row_bytes") ? bm["row_bytes"].as_int() : 0;
            b.byte_offset = bm.has("byte_offset") ? bm["byte_offset"].as_i64() : 0;
            std::string p = "b" + std::to_string(kb) + ".";
            if (meta_st.has(p + "s_in")) {
                const int8_t* sp = reinterpret_cast<const int8_t*>(meta_st.tensor_ptr(p + "s_in"));
                b.s_in.assign(sp, sp + dim);
            }
            if (meta_st.has(p + "mean")) {
                auto& ti = meta_st.get(p + "mean");
                b.mean.resize(dim);
                if (ti.dtype == "F32") {
                    std::memcpy(b.mean.data(), meta_st.tensor_ptr(p + "mean"), dim * 4);
                } else if (ti.dtype == "BF16") {
                    const uint16_t* bp = reinterpret_cast<const uint16_t*>(meta_st.tensor_ptr(p + "mean"));
                    for (int i = 0; i < dim; ++i) b.mean[i] = bf16_to_f32_cpu(bp[i]);
                } else {
                    const uint16_t* fp = reinterpret_cast<const uint16_t*>(meta_st.tensor_ptr(p + "mean"));
                    for (int i = 0; i < dim; ++i) b.mean[i] = fp16_to_f32_cpu(fp[i]);
                }
            }
            if (luts.count(b.fmt)) b.lut = luts.at(b.fmt).data();
        }

        idx_fd = ::open((model_dir + "/ple_ngram_index.bin").c_str(), O_RDONLY);
        if (idx_fd < 0) throw std::runtime_error("Cannot open ple_ngram_index.bin");
        struct stat st_buf;
        fstat(idx_fd, &st_buf);
        idx_size = (size_t)st_buf.st_size;
        idx_mm = mmap(nullptr, idx_size, PROT_READ, MAP_PRIVATE, idx_fd, 0);
        if (idx_mm == MAP_FAILED) throw std::runtime_error("mmap ple_ngram_index.bin failed");
        bucket_ids = reinterpret_cast<const uint8_t*>(idx_mm);
        block_prefix = reinterpret_cast<const uint32_t*>(bucket_ids + num_rows);

        ple_cache_keys.assign(PLE_CACHE_SZ, -1);
        ple_cache_vals.assign((size_t)PLE_CACHE_SZ * dim, 0);
        bin_fd = ::open((model_dir + "/ple_ngram.bin").c_str(), O_RDONLY);
        if (bin_fd < 0) throw std::runtime_error("Cannot open ple_ngram.bin");
    }

    // Exact Python/PyTorch modulo for signed int64 with positive divisor d: returns [0, d-1]
    static inline int64_t py_mod(int64_t a, int64_t d) {
        int64_t r = a % d;
        return (r < 0) ? (r + d) : r;
    }

    // Lookup T tokens -> out_bf16[T * 2048] (16 n-gram heads * 128 dim), advances prev_ctx
    void lookup_bf16(const int64_t* token_ids, int T, uint16_t* out_bf16) {
        std::vector<int64_t> hist(2 + T);
        hist[0] = prev_ctx[0];
        hist[1] = prev_ctx[1];
        for (int t = 0; t < T; ++t) hist[2 + t] = token_ids[t];
        prev_ctx[0] = hist[T];
        prev_ctx[1] = hist[T + 1];

        int S = 2 + T;
        std::vector<int64_t> prev_eos(S, -1);
        int64_t last_eos = -1;
        for (int p = 0; p < S; ++p) {
            prev_eos[p] = last_eos;
            if (hist[p] == eos_id) last_eos = p;
        }

        std::vector<uint8_t> raw_buf(256);
        std::vector<float> tmp(dim);

        for (int t = 0; t < T; ++t) {
            int p = 2 + t;
            int64_t pos_in_seg = p - (prev_eos[p] + 1);
            int64_t s0 = hist[p];
            int64_t s1 = (pos_in_seg >= 1 && p >= 1) ? hist[p - 1] : eos_id;
            int64_t s2 = (pos_in_seg >= 2 && p >= 2) ? hist[p - 2] : eos_id;

            int64_t m2 = (s0 * mult[0]) ^ (s1 * mult[1]);
            int64_t m3 = m2 ^ (s2 * mult[2]);

            for (int h = 0; h < 16; ++h) {
                int64_t mixed = (h < 8) ? m2 : m3;
                int64_t r_id = py_mod(mixed, vsizes[h]) + offsets[h];

                uint16_t* dst = out_bf16 + ((size_t)t * 16 + h) * dim;
                size_t cslot = (size_t)((uint64_t)r_id * 11400714819323198485ULL) & (PLE_CACHE_SZ - 1);
                if (ple_cache_keys[cslot] == r_id) {
                    std::memcpy(dst, ple_cache_vals.data() + cslot * dim, dim * 2);
                    continue;
                }
                int64_t bi = r_id >> 12;
                int kb = (int)bucket_ids[r_id];
                int64_t start = bi << 12;
                uint32_t prev = 0;
                for (int64_t k = start; k < r_id; ++k) prev += (bucket_ids[k] == (uint8_t)kb);
                int64_t loc = (int64_t)block_prefix[bi * n_buckets + kb] + prev;

                const PLEBucket& b = buckets[kb];
                if (b.fmt == "mean") {
                    for (int c = 0; c < dim; ++c) dst[c] = f32_to_bf16_cpu(b.mean[c]);
                } else if (b.fmt == "zero") {
                    std::memset(dst, 0, dim * 2);
                } else {
                    if ((int)raw_buf.size() < b.row_bytes) raw_buf.resize(b.row_bytes);
                    ssize_t got = ::pread(bin_fd, raw_buf.data(), b.row_bytes, b.byte_offset + loc * b.row_bytes);
                    if (got != b.row_bytes) throw std::runtime_error("pread ple_ngram.bin short read");
                    if (b.fmt == "fp16") {
                        // bf16 raw
                        std::memcpy(dst, raw_buf.data(), dim * 2);
                    } else {
                        uint16_t sc_h;
                        std::memcpy(&sc_h, raw_buf.data() + b.row_bytes - 2, 2);
                        float sc = fp16_to_f32_cpu(sc_h);
                        decode_row_cpu(b.fmt, raw_buf.data(), sc, b.lut, b.s_in.data(), tmp.data(), dim);
                        for (int c = 0; c < dim; ++c) dst[c] = f32_to_bf16_cpu(tmp[c]);
                    }
                }
                ple_cache_keys[cslot] = r_id;
                std::memcpy(ple_cache_vals.data() + cslot * dim, dst, dim * 2);
            }
        }
    }
};

} // namespace lamq
