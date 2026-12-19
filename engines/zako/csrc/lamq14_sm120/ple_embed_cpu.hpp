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
#include <cerrno>
#include <cstdlib>
#include <algorithm>
#include <exception>
#include <stdexcept>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#if defined(__AVX2__) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#include "safetensors_mmap.hpp"
#include "json_lite.hpp"

namespace lamq {

inline void pread_full(int fd, void* buf, size_t n, off_t off) {
    uint8_t* dst = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < n) {
        ssize_t got = ::pread(fd, dst + done, n - done, off + static_cast<off_t>(done));
        if (got < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("pread ple_ngram.bin failed: ") + std::strerror(errno));
        }
        if (got == 0) {
            throw std::runtime_error("pread ple_ngram.bin unexpected EOF");
        }
        done += static_cast<size_t>(got);
    }
}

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
// Uses explicit add/sub/mul (NO FMA) for bit-exact 0-DIFF FP32 rounding.
inline void fwht_inv_row_cpu(float* x, const int8_t* s_in, int N) {
#if defined(__AVX2__)
    if (N >= 8 && (N & 7) == 0) {
        // Fused len = 1, 2, 4 butterflies in registers (bit-exact with scalar u+v, u-v)
        for (int i = 0; i < N; i += 8) {
            __m256 v = _mm256_loadu_ps(x + i);
            // len = 1: pairs (0,1), (2,3), (4,5), (6,7)
            {
                __m256 ev = _mm256_moveldup_ps(v);
                __m256 od = _mm256_movehdup_ps(v);
                __m256 s = _mm256_add_ps(ev, od);
                __m256 d = _mm256_sub_ps(ev, od);
                v = _mm256_blend_ps(s, d, 0xAA);
            }
            // len = 2: pairs (0,2), (1,3), (4,6), (5,7)
            {
                __m256 u = _mm256_shuffle_ps(v, v, _MM_SHUFFLE(1, 0, 1, 0));
                __m256 w = _mm256_shuffle_ps(v, v, _MM_SHUFFLE(3, 2, 3, 2));
                __m256 s = _mm256_add_ps(u, w);
                __m256 d = _mm256_sub_ps(u, w);
                v = _mm256_blend_ps(s, d, 0xCC);
            }
            // len = 4: pairs (0..3, 4..7)
            {
                __m128 lo = _mm256_castps256_ps128(v);
                __m128 hi = _mm256_extractf128_ps(v, 1);
                __m128 s = _mm_add_ps(lo, hi);
                __m128 d = _mm_sub_ps(lo, hi);
                v = _mm256_insertf128_ps(_mm256_castps128_ps256(s), d, 1);
            }
            _mm256_storeu_ps(x + i, v);
        }
        for (int len = 8; len < N; len <<= 1) {
            for (int i = 0; i < N; i += (len << 1)) {
                for (int j = 0; j < len; j += 8) {
                    __m256 u = _mm256_loadu_ps(x + i + j);
                    __m256 v = _mm256_loadu_ps(x + i + j + len);
                    _mm256_storeu_ps(x + i + j, _mm256_add_ps(u, v));
                    _mm256_storeu_ps(x + i + j + len, _mm256_sub_ps(u, v));
                }
            }
        }
        float inv_sq = 1.0f / std::sqrt((float)N);
        __m256 v_inv_sq = _mm256_set1_ps(inv_sq);
        for (int i = 0; i < N; i += 8) {
            __m256 vx = _mm256_loadu_ps(x + i);
            vx = _mm256_mul_ps(vx, v_inv_sq);
            __m128i s8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(s_in + i));
            __m256 vs = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s8));
            vx = _mm256_mul_ps(vx, vs);
            _mm256_storeu_ps(x + i, vx);
        }
        return;
    }
#endif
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
        int c = 0;
#if defined(__AVX2__)
        __m256 vscale = _mm256_set1_ps(scale);
        for (; c + 8 <= D; c += 8) {
            __m256 v = _mm256_setr_ps(
                lut[codes[c + 0]], lut[codes[c + 1]], lut[codes[c + 2]], lut[codes[c + 3]],
                lut[codes[c + 4]], lut[codes[c + 5]], lut[codes[c + 6]], lut[codes[c + 7]]
            );
            _mm256_storeu_ps(out + c, _mm256_mul_ps(v, vscale));
        }
#endif
        for (; c < D; ++c) out[c] = lut[codes[c]] * scale;
    } else if (fmt == "lm6") {
        int n4 = D >> 2;
        int g = 0;
#if defined(__AVX2__)
        __m256 vscale = _mm256_set1_ps(scale);
        for (; g + 2 <= n4; g += 2) {
            const uint8_t* p0 = codes + 3 * g;
            uint32_t w0 = (uint32_t)p0[0] | ((uint32_t)p0[1] << 8) | ((uint32_t)p0[2] << 16);
            uint32_t w1 = (uint32_t)p0[3] | ((uint32_t)p0[4] << 8) | ((uint32_t)p0[5] << 16);
            __m256 v = _mm256_setr_ps(
                lut[w0 & 63u], lut[(w0 >> 6) & 63u], lut[(w0 >> 12) & 63u], lut[(w0 >> 18) & 63u],
                lut[w1 & 63u], lut[(w1 >> 6) & 63u], lut[(w1 >> 12) & 63u], lut[(w1 >> 18) & 63u]
            );
            _mm256_storeu_ps(out + 4 * g, _mm256_mul_ps(v, vscale));
        }
#endif
        for (; g < n4; ++g) {
            uint32_t w = (uint32_t)codes[3*g] | ((uint32_t)codes[3*g+1] << 8) | ((uint32_t)codes[3*g+2] << 16);
            out[4*g + 0] = lut[w & 63u] * scale;
            out[4*g + 1] = lut[(w >> 6) & 63u] * scale;
            out[4*g + 2] = lut[(w >> 12) & 63u] * scale;
            out[4*g + 3] = lut[(w >> 18) & 63u] * scale;
        }
    } else if (fmt == "lm5") {
        const uint32_t* w = reinterpret_cast<const uint32_t*>(codes);
        int wpr = (D * 5 + 31) >> 5;
        int c = 0;
#if defined(__AVX2__)
        __m256 vscale = _mm256_set1_ps(scale);
        auto get_lm5 = [&](int idx) -> float {
            uint32_t bp = (uint32_t)idx * 5u;
            uint32_t wi = bp >> 5, off = bp & 31u;
            uint64_t pair = (uint64_t)w[wi] | ((wi + 1 < (uint32_t)wpr) ? ((uint64_t)w[wi + 1] << 32) : 0ull);
            return lut[(pair >> off) & 31u];
        };
        for (; c + 8 <= D; c += 8) {
            __m256 v = _mm256_setr_ps(
                get_lm5(c + 0), get_lm5(c + 1), get_lm5(c + 2), get_lm5(c + 3),
                get_lm5(c + 4), get_lm5(c + 5), get_lm5(c + 6), get_lm5(c + 7)
            );
            _mm256_storeu_ps(out + c, _mm256_mul_ps(v, vscale));
        }
#endif
        for (; c < D; ++c) {
            uint32_t bp = (uint32_t)c * 5u;
            uint32_t wi = bp >> 5, off = bp & 31u;
            uint64_t pair = (uint64_t)w[wi] | ((wi + 1 < (uint32_t)wpr) ? ((uint64_t)w[wi + 1] << 32) : 0ull);
            out[c] = lut[(pair >> off) & 31u] * scale;
        }
    } else if (fmt == "lm4") {
        int n2 = D >> 1;
        int i = 0;
#if defined(__AVX2__)
        __m256 vscale = _mm256_set1_ps(scale);
        for (; i + 4 <= n2; i += 4) {
            uint8_t b0 = codes[i + 0], b1 = codes[i + 1], b2 = codes[i + 2], b3 = codes[i + 3];
            __m256 v = _mm256_setr_ps(
                lut[b0 & 15u], lut[(b0 >> 4) & 15u], lut[b1 & 15u], lut[(b1 >> 4) & 15u],
                lut[b2 & 15u], lut[(b2 >> 4) & 15u], lut[b3 & 15u], lut[(b3 >> 4) & 15u]
            );
            _mm256_storeu_ps(out + 2 * i, _mm256_mul_ps(v, vscale));
        }
#endif
        for (; i < n2; ++i) {
            uint8_t b = codes[i];
            out[2*i] = lut[b & 15u] * scale;
            out[2*i + 1] = lut[(b >> 4) & 15u] * scale;
        }
    } else if (fmt == "rtr2" || fmt == "rtr3" || fmt == "rtr4") {
        int k = (fmt == "rtr2") ? 2 : ((fmt == "rtr3") ? 3 : 4);
        const uint32_t* w = reinterpret_cast<const uint32_t*>(codes);
        int wpr = (D * k + 31) >> 5;
        int c = 0;
#if defined(__AVX2__)
        __m256 vscale = _mm256_set1_ps(scale);
        auto get_rtr = [&](int idx) -> float {
            uint32_t bp = (uint32_t)(D - 1 - idx) * (uint32_t)k;
            uint32_t wi = bp >> 5, off = bp & 31u;
            uint64_t pair = (uint64_t)w[wi] | ((wi + 1 < (uint32_t)wpr) ? ((uint64_t)w[wi + 1] << 32) : 0ull);
            return lut[(pair >> off) & 0xFFFu];
        };
        for (; c + 8 <= D; c += 8) {
            __m256 v = _mm256_setr_ps(
                get_rtr(c + 0), get_rtr(c + 1), get_rtr(c + 2), get_rtr(c + 3),
                get_rtr(c + 4), get_rtr(c + 5), get_rtr(c + 6), get_rtr(c + 7)
            );
            _mm256_storeu_ps(out + c, _mm256_mul_ps(v, vscale));
        }
#endif
        for (; c < D; ++c) {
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
    mutable std::vector<float> tmp_buf;

public:
    void open(const std::string& model_dir, const std::map<std::string, std::vector<float>>& luts) {
        auto meta = JsonParser::parse_file(model_dir + "/embed_meta.json");
        V = meta["shape"][0].as_int();
        D = meta["shape"][1].as_int();
        tmp_buf.resize(D);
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
        if ((int)tmp_buf.size() < D) tmp_buf.resize(D);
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
                decode_row_cpu(b.fmt, b.codes + (size_t)loc * b.row_code_bytes, sc, b.lut, b.s_in, tmp_buf.data(), D);
                for (int c = 0; c < D; ++c) dst[c] = f32_to_bf16_cpu(tmp_buf[c]);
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
    static constexpr int PLE_CACHE_SZ = 262144;

    static inline uint32_t count_bucket_eq(const uint8_t* ptr, int64_t start, int64_t end, uint8_t kb) {
        uint32_t prev = 0;
        int64_t k = start;
#ifdef __AVX2__
        __m256i vkb = _mm256_set1_epi8((char)kb);
        for (; k + 32 <= end; k += 32) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + k));
            uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vkb));
            prev += (uint32_t)__builtin_popcount(mask);
        }
#endif
        for (; k < end; ++k) prev += (ptr[k] == kb);
        return prev;
    }

    struct PLEMissJob {
        int64_t r_id;
        size_t cslot;
        uint16_t* dst;
        int64_t file_off;
        int kb;
    };

    struct PLEDupCopy {
        const uint16_t* src;
        uint16_t* dst;
    };

    struct PLEWorkerPool {
        static constexpr int SPIN_ITERS = 300;
        int n_threads = 0;
        std::vector<std::thread> workers;
        std::mutex mtx;
        std::condition_variable cv_start, cv_done;
        std::atomic<bool> stop{false};
        std::atomic<uint64_t> epoch{0};
        std::atomic<int> remaining{0};
        std::atomic<int> sleeping_workers{0};
        std::atomic<bool> caller_sleeping{false};
        const FlashPLENgramCPU* owner = nullptr;
        const PLEMissJob* jobs = nullptr;
        int n_jobs = 0;
        std::atomic<int> next_idx{0};
        std::atomic<bool> has_exc{false};
        std::exception_ptr first_exc = nullptr;
        std::vector<uint8_t> caller_raw_buf;
        std::vector<float> caller_tmp;

        static inline void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
            _mm_pause();
#elif defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#else
            std::this_thread::yield();
#endif
        }

        static int resolve_num_threads(int max_cpu_threads = 12) {
            unsigned hc = std::thread::hardware_concurrency();
            int hw_threads = (hc > 0u) ? (int)hc : 12;
            int hw_cap = std::min(12, hw_threads);
            int cap = (max_cpu_threads > 0) ? std::min(max_cpu_threads, hw_cap) : hw_cap;
            int target = cap;
            if (const char* env = std::getenv("ZAKO_THREADS")) {
                char* end = nullptr;
                long v = std::strtol(env, &end, 10);
                if (end != env) {
                    target = (v < 1L) ? 1 : (v > (long)cap ? cap : (int)v);
                }
            }
            return std::max(1, std::min(target, cap));
        }

        void ensure_init(int max_cpu_threads = 12) {
            if (n_threads > 0) return;
            n_threads = resolve_num_threads(max_cpu_threads);
            caller_raw_buf.resize(256);
            caller_tmp.resize(256);
            workers.reserve(n_threads);
            for (int w = 0; w < n_threads; ++w) {
                workers.emplace_back([this]() {
                    uint64_t my_epoch = 0;
                    std::vector<uint8_t> raw_buf(256);
                    std::vector<float> tmp(256);
                    while (true) {
                        bool woken = false;
                        for (int s = 0; s < SPIN_ITERS; ++s) {
                            if (stop.load(std::memory_order_acquire) ||
                                epoch.load(std::memory_order_acquire) != my_epoch) {
                                woken = true;
                                break;
                            }
                            cpu_pause();
                        }
                        if (!woken) {
                            std::unique_lock<std::mutex> lk(mtx);
                            sleeping_workers.fetch_add(1, std::memory_order_seq_cst);
                            cv_start.wait(lk, [&]() {
                                return stop.load(std::memory_order_seq_cst) ||
                                       epoch.load(std::memory_order_seq_cst) != my_epoch;
                            });
                            sleeping_workers.fetch_sub(1, std::memory_order_relaxed);
                        }
                        if (stop.load(std::memory_order_acquire)) return;
                        my_epoch = epoch.load(std::memory_order_acquire);

                        const FlashPLENgramCPU* self = owner;
                        const PLEMissJob* jarr = jobs;
                        int nj = n_jobs;
                        try {
                            while (true) {
                                int idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                                if (idx >= nj) break;
                                self->decode_single_row_resolved(
                                    jarr[idx].kb, jarr[idx].file_off, jarr[idx].dst, raw_buf, tmp);
                            }
                        } catch (...) {
                            std::lock_guard<std::mutex> lk(mtx);
                            if (!first_exc) first_exc = std::current_exception();
                            has_exc.store(true, std::memory_order_release);
                        }
                        if (remaining.fetch_sub(1, std::memory_order_seq_cst) == 1) {
                            if (caller_sleeping.load(std::memory_order_seq_cst)) {
                                std::lock_guard<std::mutex> lk(mtx);
                                cv_done.notify_one();
                            }
                        }
                    }
                });
            }
        }

        void start(const FlashPLENgramCPU* self, const PLEMissJob* jarr, int nj) {
            ensure_init();
            owner = self;
            jobs = jarr;
            n_jobs = nj;
            next_idx.store(0, std::memory_order_relaxed);
            first_exc = nullptr;
            has_exc.store(false, std::memory_order_relaxed);
            remaining.store(n_threads, std::memory_order_release);
            epoch.fetch_add(1, std::memory_order_seq_cst);
            if (sleeping_workers.load(std::memory_order_seq_cst) > 0) {
                std::lock_guard<std::mutex> lk(mtx);
                cv_start.notify_all();
            }
        }

        void help_and_wait() {
            const FlashPLENgramCPU* self = owner;
            const PLEMissJob* jarr = jobs;
            int nj = n_jobs;
            std::exception_ptr caller_exc = nullptr;
            if (next_idx.load(std::memory_order_relaxed) < nj) {
                try {
                    while (true) {
                        int idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= nj) break;
                        self->decode_single_row_resolved(
                            jarr[idx].kb, jarr[idx].file_off, jarr[idx].dst, caller_raw_buf, caller_tmp);
                    }
                } catch (...) {
                    caller_exc = std::current_exception();
                }
            }
            bool done = false;
            for (int s = 0; s < SPIN_ITERS; ++s) {
                if (remaining.load(std::memory_order_acquire) == 0) {
                    done = true;
                    break;
                }
                cpu_pause();
            }
            if (!done) {
                std::unique_lock<std::mutex> lk(mtx);
                caller_sleeping.store(true, std::memory_order_seq_cst);
                cv_done.wait(lk, [&]() { return remaining.load(std::memory_order_seq_cst) == 0; });
                caller_sleeping.store(false, std::memory_order_relaxed);
            }
            std::exception_ptr worker_exc = nullptr;
            if (has_exc.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> lk(mtx);
                worker_exc = first_exc;
                first_exc = nullptr;
                has_exc.store(false, std::memory_order_relaxed);
            }
            if (caller_exc) std::rethrow_exception(caller_exc);
            if (worker_exc) std::rethrow_exception(worker_exc);
        }

        void run(const FlashPLENgramCPU* self, const PLEMissJob* jarr, int nj) {
            start(self, jarr, nj);
            help_and_wait();
        }

        ~PLEWorkerPool() {
            if (n_threads <= 0) return;
            {
                std::lock_guard<std::mutex> lk(mtx);
                stop.store(true, std::memory_order_seq_cst);
            }
            cv_start.notify_all();
            for (auto& t : workers) if (t.joinable()) t.join();
        }
    };
    mutable PLEWorkerPool pool;
    int max_cpu_threads = 12;

    mutable std::vector<int64_t> scratch_hist;
    mutable std::vector<int64_t> scratch_prev_eos;
    mutable std::vector<PLEMissJob> scratch_misses;
    mutable std::vector<PLEMissJob> scratch_unique_jobs;
    mutable std::vector<PLEDupCopy> scratch_dup_copies;
    mutable std::vector<uint8_t> scratch_raw_buf;
    mutable std::vector<float> scratch_tmp;

    inline void resolve_row_location(int64_t r_id, int& out_kb, int64_t& out_file_off) const {
        int64_t bi = r_id >> 12;
        int kb = (int)bucket_ids[r_id];
        int64_t start = bi << 12;
        uint32_t prev = count_bucket_eq(bucket_ids, start, r_id, (uint8_t)kb);
        int64_t loc = (int64_t)block_prefix[bi * n_buckets + kb] + prev;
        const PLEBucket& b = buckets[kb];
        out_kb = kb;
        out_file_off = (b.fmt == "mean" || b.fmt == "zero")
            ? -1
            : (b.byte_offset + loc * (int64_t)b.row_bytes);
    }

    inline void decode_single_row_resolved(
        int kb, int64_t file_off, uint16_t* dst,
        std::vector<uint8_t>& raw_buf, std::vector<float>& tmp
    ) const {
        const PLEBucket& b = buckets[kb];
        if (b.fmt == "mean") {
            for (int c = 0; c < dim; ++c) dst[c] = f32_to_bf16_cpu(b.mean[c]);
        } else if (b.fmt == "zero") {
            std::memset(dst, 0, dim * 2);
        } else {
            if ((int)raw_buf.size() < b.row_bytes) raw_buf.resize(b.row_bytes);
            if ((int)tmp.size() < dim) tmp.resize(dim);
            pread_full(bin_fd, raw_buf.data(), (size_t)b.row_bytes, (off_t)file_off);
            if (b.fmt == "fp16") {
                std::memcpy(dst, raw_buf.data(), dim * 2);
            } else {
                uint16_t sc_h;
                std::memcpy(&sc_h, raw_buf.data() + b.row_bytes - 2, 2);
                float sc = fp16_to_f32_cpu(sc_h);
                decode_row_cpu(b.fmt, raw_buf.data(), sc, b.lut, b.s_in.data(), tmp.data(), dim);
                for (int c = 0; c < dim; ++c) dst[c] = f32_to_bf16_cpu(tmp[c]);
            }
        }
    }

    inline void decode_single_row(int64_t r_id, uint16_t* dst, std::vector<uint8_t>& raw_buf, std::vector<float>& tmp) const {
        int kb = 0;
        int64_t file_off = -1;
        resolve_row_location(r_id, kb, file_off);
        decode_single_row_resolved(kb, file_off, dst, raw_buf, tmp);
    }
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
        const bool want_populate = (std::getenv("ZAKO_MMAP_POPULATE") && std::atoi(std::getenv("ZAKO_MMAP_POPULATE")) != 0);
        int mmap_flags = MAP_PRIVATE;
#ifdef MAP_POPULATE
        if (want_populate) mmap_flags |= MAP_POPULATE;
#endif
        idx_mm = mmap(nullptr, idx_size, PROT_READ, mmap_flags, idx_fd, 0);
        if (idx_mm == MAP_FAILED) throw std::runtime_error("mmap ple_ngram_index.bin failed");
#ifdef MADV_RANDOM
        madvise(idx_mm, idx_size, want_populate ? MADV_WILLNEED : MADV_RANDOM);
#endif
        bucket_ids = reinterpret_cast<const uint8_t*>(idx_mm);
        block_prefix = reinterpret_cast<const uint32_t*>(bucket_ids + num_rows);

        ple_cache_keys.assign(PLE_CACHE_SZ, -1);
        ple_cache_vals.assign((size_t)PLE_CACHE_SZ * dim, 0);
        bin_fd = ::open((model_dir + "/ple_ngram.bin").c_str(), O_RDONLY);
        if (bin_fd < 0) throw std::runtime_error("Cannot open ple_ngram.bin");

        int max_row_bytes = 256;
        for (const auto& b : buckets) {
            if (b.row_bytes > max_row_bytes) max_row_bytes = b.row_bytes;
        }
        scratch_hist.reserve(514);
        scratch_prev_eos.reserve(514);
        scratch_misses.reserve(512 * 16);
        scratch_unique_jobs.reserve(512 * 16);
        scratch_dup_copies.reserve(512 * 16);
        scratch_raw_buf.resize(max_row_bytes);
        scratch_tmp.resize(std::max(256, dim));

        pool.ensure_init(max_cpu_threads);
    }

private:
    int prepare_unique_misses(const int64_t* token_ids, int T, uint16_t* out_bf16) {
        int S = 2 + T;
        scratch_hist.resize(S);
        scratch_hist[0] = prev_ctx[0];
        scratch_hist[1] = prev_ctx[1];
        for (int t = 0; t < T; ++t) scratch_hist[2 + t] = token_ids[t];
        prev_ctx[0] = scratch_hist[T];
        prev_ctx[1] = scratch_hist[T + 1];

        scratch_prev_eos.resize(S);
        int64_t last_eos = -1;
        for (int p = 0; p < S; ++p) {
            scratch_prev_eos[p] = last_eos;
            if (scratch_hist[p] == eos_id) last_eos = p;
        }

        scratch_misses.clear();
        scratch_unique_jobs.clear();
        scratch_dup_copies.clear();

        for (int t = 0; t < T; ++t) {
            int p = 2 + t;
            int64_t pos_in_seg = p - (scratch_prev_eos[p] + 1);
            int64_t s0 = scratch_hist[p];
            int64_t s1 = (pos_in_seg >= 1 && p >= 1) ? scratch_hist[p - 1] : eos_id;
            int64_t s2 = (pos_in_seg >= 2 && p >= 2) ? scratch_hist[p - 2] : eos_id;

            int64_t m2 = (s0 * mult[0]) ^ (s1 * mult[1]);
            int64_t m3 = m2 ^ (s2 * mult[2]);

            for (int h = 0; h < 16; ++h) {
                int64_t mixed = (h < 8) ? m2 : m3;
                int64_t r_id = py_mod(mixed, vsizes[h]) + offsets[h];
                uint16_t* dst = out_bf16 + ((size_t)t * 16 + h) * dim;
                size_t cslot = (size_t)((uint64_t)r_id * 11400714819323198485ULL) & (PLE_CACHE_SZ - 1);
                if (ple_cache_keys[cslot] == r_id) {
                    std::memcpy(dst, ple_cache_vals.data() + cslot * dim, dim * 2);
                } else {
                    scratch_misses.push_back({r_id, cslot, dst, -1, 0});
                }
            }
        }

        return finalize_unique_misses();
    }

    int finalize_unique_misses() {
        int n_miss = (int)scratch_misses.size();
        if (n_miss == 0) return 0;
        if (n_miss == 1) {
            auto& j = scratch_misses[0];
            resolve_row_location(j.r_id, j.kb, j.file_off);
            scratch_unique_jobs.push_back(j);
            return 1;
        }

        // Deduplicate by r_id, resolve file offsets once per unique r_id, then sort by file_off for NVMe locality
        std::sort(scratch_misses.begin(), scratch_misses.end(),
                  [](const PLEMissJob& a, const PLEMissJob& b) { return a.r_id < b.r_id; });

        int64_t prev_rid = -1;
        const uint16_t* prev_dst = nullptr;
        for (int i = 0; i < n_miss; ++i) {
            const auto& m = scratch_misses[i];
            if (i > 0 && m.r_id == prev_rid) {
                scratch_dup_copies.push_back({prev_dst, m.dst});
            } else {
                PLEMissJob uj = m;
                resolve_row_location(uj.r_id, uj.kb, uj.file_off);
                scratch_unique_jobs.push_back(uj);
                prev_rid = uj.r_id;
                prev_dst = uj.dst;
            }
        }

        if (scratch_unique_jobs.size() > 1) {
            std::sort(scratch_unique_jobs.begin(), scratch_unique_jobs.end(),
                      [](const PLEMissJob& a, const PLEMissJob& b) {
                          return (a.file_off != b.file_off) ? (a.file_off < b.file_off) : (a.r_id < b.r_id);
                      });
        }
        return (int)scratch_unique_jobs.size();
    }

    int prepare_unique_misses_batch_independent(
        const int64_t* token_ids,
        int B,
        int64_t* p0_arr,
        int64_t* p1_arr,
        uint16_t* out_bf16
    ) {
        scratch_misses.clear();
        scratch_unique_jobs.clear();
        scratch_dup_copies.clear();

        for (int b = 0; b < B; ++b) {
            const int64_t p0 = p0_arr[b];
            const int64_t p1 = p1_arr[b];
            const int64_t s0 = token_ids[b];
            const int64_t s1 = (p1 == eos_id) ? eos_id : p1;
            const int64_t s2 = (p1 == eos_id || p0 == eos_id) ? eos_id : p0;
            p0_arr[b] = p1;
            p1_arr[b] = s0;

            const int64_t m2 = (s0 * mult[0]) ^ (s1 * mult[1]);
            const int64_t m3 = m2 ^ (s2 * mult[2]);

            for (int h = 0; h < 16; ++h) {
                const int64_t mixed = (h < 8) ? m2 : m3;
                const int64_t r_id = py_mod(mixed, vsizes[h]) + offsets[h];
                uint16_t* dst = out_bf16 + ((size_t)b * 16 + h) * dim;
                const size_t cslot = (size_t)((uint64_t)r_id * 11400714819323198485ULL) & (PLE_CACHE_SZ - 1);
                if (ple_cache_keys[cslot] == r_id) {
                    std::memcpy(dst, ple_cache_vals.data() + cslot * dim, dim * 2);
                } else {
                    scratch_misses.push_back({r_id, cslot, dst, -1, 0});
                }
            }
        }
        return finalize_unique_misses();
    }

    void finish_unique_misses(int n_uniq) {
        for (const auto& cp : scratch_dup_copies) {
            std::memcpy(cp.dst, cp.src, (size_t)dim * 2);
        }
        for (int i = 0; i < n_uniq; ++i) {
            const auto& j = scratch_unique_jobs[i];
            ple_cache_keys[j.cslot] = j.r_id;
            std::memcpy(ple_cache_vals.data() + j.cslot * dim, j.dst, (size_t)dim * 2);
        }
    }

public:
private:
    template <typename OverlapFn>
    void run_unique_misses_overlapped(int n_uniq, OverlapFn&& overlap_fn) {
        if (n_uniq >= 4) {
            pool.start(this, scratch_unique_jobs.data(), n_uniq);
            try {
                overlap_fn();
            } catch (...) {
                try { pool.help_and_wait(); } catch (...) {}
                throw;
            }
            pool.help_and_wait();
        } else {
            overlap_fn();
            for (int i = 0; i < n_uniq; ++i) {
                const auto& j = scratch_unique_jobs[i];
                decode_single_row_resolved(j.kb, j.file_off, j.dst, scratch_raw_buf, scratch_tmp);
            }
        }
        if (n_uniq > 0) finish_unique_misses(n_uniq);
    }

public:
    template <typename OverlapFn>
    void lookup_bf16_overlapped(const int64_t* token_ids, int T, uint16_t* out_bf16, OverlapFn&& overlap_fn) {
        int n_uniq = prepare_unique_misses(token_ids, T, out_bf16);
        run_unique_misses_overlapped(n_uniq, std::forward<OverlapFn>(overlap_fn));
    }

    template <typename OverlapFn>
    void lookup_bf16_batch_independent_overlapped(
        const int64_t* token_ids,
        int B,
        int64_t* p0_arr,
        int64_t* p1_arr,
        uint16_t* out_bf16,
        OverlapFn&& overlap_fn
    ) {
        int n_uniq = prepare_unique_misses_batch_independent(token_ids, B, p0_arr, p1_arr, out_bf16);
        run_unique_misses_overlapped(n_uniq, std::forward<OverlapFn>(overlap_fn));
    }

    // Exact Python/PyTorch modulo for signed int64 with positive divisor d: returns [0, d-1]
    static inline int64_t py_mod(int64_t a, int64_t d) {
        int64_t r = a % d;
        return (r < 0) ? (r + d) : r;
    }

    // Lookup T tokens -> out_bf16[T * 2048] (16 n-gram heads * 128 dim), advances prev_ctx
    void lookup_bf16(const int64_t* token_ids, int T, uint16_t* out_bf16) {
        int n_uniq = prepare_unique_misses(token_ids, T, out_bf16);
        if (n_uniq >= 8) {
            pool.run(this, scratch_unique_jobs.data(), n_uniq);
        } else {
            for (int i = 0; i < n_uniq; ++i) {
                const auto& j = scratch_unique_jobs[i];
                decode_single_row_resolved(j.kb, j.file_off, j.dst, scratch_raw_buf, scratch_tmp);
            }
        }
        if (n_uniq > 0) finish_unique_misses(n_uniq);
    }
};

} // namespace lamq
