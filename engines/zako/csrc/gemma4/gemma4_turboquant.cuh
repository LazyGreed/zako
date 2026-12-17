#pragma once

// ============================================================================
// TurboQuant: WHT-Rotated 3-bit / 4-bit KV Cache for Gemma 4 (d=256, d=512)
//
// Mathematical Invariants:
//   - R = H * D, where D = diag(s_0, ..., s_{d-1}), s_i in {-1, +1} is a
//     deterministic Rademacher sign flip and H = (1/sqrt(d)) * H_d is the
//     normalized Sylvester Walsh-Hadamard matrix (H^T = H, H^2 = I).
//   - R is strictly orthogonal: R^T R = D H H D = I, R R^T = H D^2 H = I.
//   - Inner product invariance: <R q, R k> = <q, k>.
//   - Linear value aggregation: sum_t w_t (R v_t) = R (sum_t w_t v_t), so
//     O = R^T O' = D H O' is applied ONCE after attention reduction.
//
// Complexity (per head of dimension d in {256, 512}, sequence length L):
//   - FWHT (forward/inverse): O(d log d) ops, O(log d) warp depth, 0 B SMEM.
//   - KV write: O(d log d) once per (token, kv_head).
//   - Attention: O(d log d) once for Q' = R Q + O(L * d) with O(1) LUT
//     dequant per KV token + O(d log d) once for O = R^T O'.
//
// Storage Layout per (token, kv_head), 4-byte aligned:
//   - BF16   : 2 * d bytes           (512 B @ d=256, 1024 B @ d=512)
//   - FP8    : 1 * d bytes           (256 B @ d=256,  512 B @ d=512)
//   - TURBO4 : d/2 + 4 bytes         (132 B @ d=256,  260 B @ d=512)
//              [d/2 B packed 4-bit codes][2 B fp16 RMS scale][2 B pad]
//   - TURBO3 : 3*d/8 + 4 bytes       (100 B @ d=256,  196 B @ d=512)
//              [3*d/8 B packed 3-bit codes][2 B fp16 RMS scale][2 B pad]
// ============================================================================

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define TURBO_HD __host__ __device__ __forceinline__
#else
#define TURBO_HD inline
#endif

namespace gemma4 {

#ifndef GEMMA4_KV_PAGE_TOKENS_DEFINED
#define GEMMA4_KV_PAGE_TOKENS_DEFINED
static constexpr int kGemma4KvPageTokens = 512;
static constexpr int kGemma4KvPageShift  = 9;
static constexpr int kGemma4KvPageMask   = kGemma4KvPageTokens - 1;
#endif

enum class KvFormat : uint8_t {
    BF16   = 0,
    FP8    = 1,
    TURBO4 = 2,
    TURBO3 = 3,
};

TURBO_HD bool is_turbo_kv(KvFormat fmt) {
    return fmt == KvFormat::TURBO4 || fmt == KvFormat::TURBO3;
}

TURBO_HD int turbo_kv_bits(KvFormat fmt) {
    if (fmt == KvFormat::TURBO4) return 4;
    if (fmt == KvFormat::TURBO3) return 3;
    return 0;
}

inline const char* kv_format_name(KvFormat fmt) {
    switch (fmt) {
        case KvFormat::BF16:   return "bf16";
        case KvFormat::FP8:    return "fp8";
        case KvFormat::TURBO4: return "turbo4";
        case KvFormat::TURBO3: return "turbo3";
    }
    return "fp8";
}

inline bool parse_kv_format(const std::string& s, KvFormat& out) {
    if (s == "fp8") {
        out = KvFormat::FP8;
        return true;
    }
    if (s == "bf16" || s == "fp16") {
        out = KvFormat::BF16;
        return true;
    }
    if (s == "turbo4") {
        out = KvFormat::TURBO4;
        return true;
    }
    if (s == "turbo3") {
        out = KvFormat::TURBO3;
        return true;
    }
    return false;
}

struct TurboQuantConfig {
    static constexpr size_t kScalePadBytes = 4; // 2 B fp16 RMS scale + 2 B 4-byte alignment pad

    TURBO_HD static constexpr size_t code_bytes(KvFormat fmt, int head_dim) {
        switch (fmt) {
            case KvFormat::TURBO4: return static_cast<size_t>(head_dim) / 2;
            case KvFormat::TURBO3: return (static_cast<size_t>(head_dim) * 3) / 8;
            case KvFormat::FP8:    return static_cast<size_t>(head_dim);
            case KvFormat::BF16:   return static_cast<size_t>(head_dim) * 2;
        }
        return static_cast<size_t>(head_dim);
    }

    TURBO_HD static constexpr size_t head_bytes(KvFormat fmt, int head_dim) {
        switch (fmt) {
            case KvFormat::BF16:   return static_cast<size_t>(head_dim) * 2;
            case KvFormat::FP8:    return static_cast<size_t>(head_dim);
            case KvFormat::TURBO4: return static_cast<size_t>(head_dim) / 2 + kScalePadBytes;
            case KvFormat::TURBO3: return (static_cast<size_t>(head_dim) * 3) / 8 + kScalePadBytes;
        }
        return static_cast<size_t>(head_dim);
    }

    TURBO_HD static constexpr size_t token_tensor_bytes(KvFormat fmt, int n_kv_heads, int head_dim) {
        return static_cast<size_t>(n_kv_heads) * head_bytes(fmt, head_dim);
    }

    // Total K+V bytes for 1 token in 1 layer
    TURBO_HD static constexpr size_t token_layer_kv_bytes(KvFormat fmt, int n_kv_heads, int head_dim) {
        return 2ULL * token_tensor_bytes(fmt, n_kv_heads, head_dim);
    }

    TURBO_HD static constexpr double bytes_per_elem(KvFormat fmt, int head_dim) {
        return static_cast<double>(head_bytes(fmt, head_dim)) / static_cast<double>(head_dim);
    }
};

// Deterministic Rademacher sign flip s_i in {-1, +1} derived from (head_dim, dim_idx).
// Shared identically across Q, K, and V heads of the same head_dim (GQA-invariant).
TURBO_HD float turbo_rademacher_sign(int head_dim, int dim_idx) {
    uint32_t x = static_cast<uint32_t>(dim_idx) ^ (static_cast<uint32_t>(head_dim) * 0x9e3779b9u);
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    x *= 0xc2b2ae35u;
    x ^= x >> 16;
    return (x & 1u) ? -1.0f : 1.0f;
}

// ============================================================================
// Optimal Symmetric Lloyd-Max Centroids for N(0, 1) (Max, 1960)
//   - 4-bit (16 levels): MSE = 0.009497, SNR = 20.22 dB, cos_sim ~ 0.9952
//   - 3-bit ( 8 levels): MSE = 0.03454,  SNR = 14.62 dB, cos_sim ~ 0.9826
// ============================================================================

TURBO_HD float turbo4_dequant_centroid(uint8_t code) {
    constexpr float kCentroids[16] = {
        -2.7325920f, -2.0690159f, -1.6180477f, -1.2562256f,
        -0.9423426f, -0.6567577f, -0.3880447f, -0.1283978f,
         0.1283978f,  0.3880447f,  0.6567577f,  0.9423426f,
         1.2562256f,  1.6180477f,  2.0690159f,  2.7325920f
    };
    return kCentroids[code & 0x0Fu];
}

TURBO_HD float turbo3_dequant_centroid(uint8_t code) {
    constexpr float kCentroids[8] = {
        -2.1519457f, -1.3439093f, -0.7560054f, -0.2450942f,
         0.2450942f,  0.7560054f,  1.3439093f,  2.1519457f
    };
    return kCentroids[code & 0x07u];
}

TURBO_HD uint8_t turbo4_quantize_scalar(float x) {
    float ax = (x < 0.0f) ? -x : x;
    uint8_t mag = 0;
    if (ax < 1.0992841f) {
        if (ax < 0.5224012f) {
            mag = (ax < 0.2582213f) ? 0u : 1u;
        } else {
            mag = (ax < 0.7995501f) ? 2u : 3u;
        }
    } else {
        if (ax < 1.8435318f) {
            mag = (ax < 1.4371367f) ? 4u : 5u;
        } else {
            mag = (ax < 2.4008040f) ? 6u : 7u;
        }
    }
    return (x >= 0.0f) ? static_cast<uint8_t>(8u + mag) : static_cast<uint8_t>(7u - mag);
}

TURBO_HD uint8_t turbo3_quantize_scalar(float x) {
    float ax = (x < 0.0f) ? -x : x;
    uint8_t mag = 0;
    if (ax < 1.0499573f) {
        mag = (ax < 0.5005498f) ? 0u : 1u;
    } else {
        mag = (ax < 1.7479275f) ? 2u : 3u;
    }
    return (x >= 0.0f) ? static_cast<uint8_t>(4u + mag) : static_cast<uint8_t>(3u - mag);
}

// IEEE-754 float32 <-> float16 host helpers for bit-exact CPU/GPU parity in unit tests
inline uint16_t turbo_f32_to_fp16_bits_host(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(uint32_t));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t half_m = (mant + (1u << (shift - 1)) - 1u + ((mant >> shift) & 1u)) >> shift;
        return static_cast<uint16_t>(sign | half_m);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu); // clamp to max finite fp16
    }
    uint32_t round_m = mant + 0x00000FFFu + ((mant >> 13) & 1u);
    if (round_m & 0x00800000u) {
        round_m = 0;
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (round_m >> 13));
}

inline float turbo_fp16_bits_to_f32_host(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

// ============================================================================
// Host Reference FWHT & Pack/Unpack (exact mirror of device warp kernels)
// ============================================================================

template <int HEAD_DIM>
inline void turbo_fwht_host(float* x) {
    static_assert((HEAD_DIM & (HEAD_DIM - 1)) == 0 && HEAD_DIM >= 32, "HEAD_DIM must be power of 2 >= 32");
    for (int len = 1; len < HEAD_DIM; len <<= 1) {
        for (int i = 0; i < HEAD_DIM; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float a = x[i + j];
                float b = x[i + j + len];
                x[i + j]       = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));
    for (int i = 0; i < HEAD_DIM; ++i) {
        x[i] *= inv_sqrt_d;
    }
}

template <int HEAD_DIM>
inline void turbo_rotate_forward_host(float* x) {
    for (int i = 0; i < HEAD_DIM; ++i) {
        x[i] *= turbo_rademacher_sign(HEAD_DIM, i);
    }
    turbo_fwht_host<HEAD_DIM>(x);
}

template <int HEAD_DIM>
inline void turbo_rotate_inverse_host(float* x) {
    turbo_fwht_host<HEAD_DIM>(x);
    for (int i = 0; i < HEAD_DIM; ++i) {
        x[i] *= turbo_rademacher_sign(HEAD_DIM, i);
    }
}

template <int HEAD_DIM, int BITS>
inline void turbo_quantize_head_host(const float* x_in, uint8_t* dst) {
    static_assert(BITS == 3 || BITS == 4, "BITS must be 3 or 4");
    float buf[HEAD_DIM];
    for (int i = 0; i < HEAD_DIM; ++i) buf[i] = x_in[i];
    turbo_rotate_forward_host<HEAD_DIM>(buf);

    double sum_sq = 0.0;
    for (int i = 0; i < HEAD_DIM; ++i) sum_sq += static_cast<double>(buf[i]) * static_cast<double>(buf[i]);
    float sigma = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(HEAD_DIM)));
    uint16_t h_bits = turbo_f32_to_fp16_bits_host(sigma);
    float stored_sigma = turbo_fp16_bits_to_f32_host(h_bits);
    float inv_sigma = (stored_sigma > 1e-7f) ? (1.0f / stored_sigma) : 0.0f;

    if constexpr (BITS == 4) {
        constexpr size_t kCodeBytes = HEAD_DIM / 2;
        for (int i = 0; i < HEAD_DIM; i += 2) {
            uint8_t c0 = turbo4_quantize_scalar(buf[i] * inv_sigma);
            uint8_t c1 = turbo4_quantize_scalar(buf[i + 1] * inv_sigma);
            dst[i >> 1] = static_cast<uint8_t>((c0 & 0x0Fu) | ((c1 & 0x0Fu) << 4));
        }
        std::memcpy(dst + kCodeBytes, &h_bits, sizeof(uint16_t));
        dst[kCodeBytes + 2] = 0;
        dst[kCodeBytes + 3] = 0;
    } else {
        constexpr size_t kCodeBytes = (3 * HEAD_DIM) / 8;
        for (int g = 0; g < HEAD_DIM / 8; ++g) {
            uint32_t p24 = 0;
            for (int j = 0; j < 8; ++j) {
                uint8_t c = turbo3_quantize_scalar(buf[g * 8 + j] * inv_sigma);
                p24 |= (static_cast<uint32_t>(c & 0x07u) << (3 * j));
            }
            dst[g * 3 + 0] = static_cast<uint8_t>(p24 & 0xFFu);
            dst[g * 3 + 1] = static_cast<uint8_t>((p24 >> 8) & 0xFFu);
            dst[g * 3 + 2] = static_cast<uint8_t>((p24 >> 16) & 0xFFu);
        }
        std::memcpy(dst + kCodeBytes, &h_bits, sizeof(uint16_t));
        dst[kCodeBytes + 2] = 0;
        dst[kCodeBytes + 3] = 0;
    }
}

template <int HEAD_DIM, int BITS>
inline void turbo_dequantize_head_host(const uint8_t* src, float* dst_rotated) {
    static_assert(BITS == 3 || BITS == 4, "BITS must be 3 or 4");
    uint16_t h_bits = 0;
    if constexpr (BITS == 4) {
        constexpr size_t kCodeBytes = HEAD_DIM / 2;
        std::memcpy(&h_bits, src + kCodeBytes, sizeof(uint16_t));
        float sigma = turbo_fp16_bits_to_f32_host(h_bits);
        for (int i = 0; i < HEAD_DIM; i += 2) {
            uint8_t b = src[i >> 1];
            dst_rotated[i + 0] = turbo4_dequant_centroid(b & 0x0Fu) * sigma;
            dst_rotated[i + 1] = turbo4_dequant_centroid((b >> 4) & 0x0Fu) * sigma;
        }
    } else {
        constexpr size_t kCodeBytes = (3 * HEAD_DIM) / 8;
        std::memcpy(&h_bits, src + kCodeBytes, sizeof(uint16_t));
        float sigma = turbo_fp16_bits_to_f32_host(h_bits);
        for (int g = 0; g < HEAD_DIM / 8; ++g) {
            uint32_t p24 = static_cast<uint32_t>(src[g * 3 + 0])
                         | (static_cast<uint32_t>(src[g * 3 + 1]) << 8)
                         | (static_cast<uint32_t>(src[g * 3 + 2]) << 16);
            for (int j = 0; j < 8; ++j) {
                dst_rotated[g * 8 + j] = turbo3_dequant_centroid(static_cast<uint8_t>((p24 >> (3 * j)) & 0x07u)) * sigma;
            }
        }
    }
}

// ============================================================================
// CUDA Device Warp-Level FWHT & TurboQuant KV Kernels
// ============================================================================
#ifdef __CUDACC__

namespace turbo_detail {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

// In-register normalized FWHT across 32 warp lanes (0 B shared memory, 0 __syncthreads).
// Lane `lane` holds elements [lane * ELEMS .. (lane + 1) * ELEMS - 1].
// Time: O(d log d) total ops, O(log d) depth.
template <int HEAD_DIM>
__device__ __forceinline__ void fwht_warp_inplace(float reg[HEAD_DIM / 32], int lane) {
    static_assert(HEAD_DIM == 256 || HEAD_DIM == 512, "HEAD_DIM must be 256 or 512");
    constexpr int ELEMS = HEAD_DIM / 32; // 8 for 256, 16 for 512

    // Local in-register butterfly stages (stride 1, 2, 4 [, 8])
    #pragma unroll
    for (int len = 1; len < ELEMS; len <<= 1) {
        #pragma unroll
        for (int i = 0; i < ELEMS; i += (len << 1)) {
            #pragma unroll
            for (int j = 0; j < len; ++j) {
                float a = reg[i + j];
                float b = reg[i + j + len];
                reg[i + j]       = a + b;
                reg[i + j + len] = a - b;
            }
        }
    }

    // Cross-lane butterfly stages via warp XOR shuffles (5 stages for 32 lanes)
    #pragma unroll
    for (int xor_mask = 1; xor_mask < 32; xor_mask <<= 1) {
        const bool is_hi = (lane & xor_mask) != 0;
        #pragma unroll
        for (int i = 0; i < ELEMS; ++i) {
            float v    = reg[i];
            float peer = __shfl_xor_sync(0xffffffffu, v, xor_mask);
            reg[i]     = is_hi ? (peer - v) : (v + peer);
        }
    }

    constexpr float kInvSqrtD = (HEAD_DIM == 256) ? 0.0625f : 0.04419417382415922f;
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        reg[i] *= kInvSqrtD;
    }
}

template <int HEAD_DIM, bool INVERSE>
__device__ __forceinline__ void rotate_warp_inplace(float reg[HEAD_DIM / 32], int lane) {
    constexpr int ELEMS = HEAD_DIM / 32;
    const int d_base = lane * ELEMS;
    if constexpr (!INVERSE) {
        #pragma unroll
        for (int i = 0; i < ELEMS; ++i) {
            reg[i] *= turbo_rademacher_sign(HEAD_DIM, d_base + i);
        }
        fwht_warp_inplace<HEAD_DIM>(reg, lane);
    } else {
        fwht_warp_inplace<HEAD_DIM>(reg, lane);
        #pragma unroll
        for (int i = 0; i < ELEMS; ++i) {
            reg[i] *= turbo_rademacher_sign(HEAD_DIM, d_base + i);
        }
    }
}

template <int HEAD_DIM, int BITS>
__device__ __forceinline__ void quantize_and_store_head(
    float reg[HEAD_DIM / 32], uint8_t* __restrict__ head_dst, int lane)
{
    static_assert(BITS == 3 || BITS == 4, "BITS must be 3 or 4");
    constexpr int ELEMS = HEAD_DIM / 32;

    rotate_warp_inplace<HEAD_DIM, false>(reg, lane);

    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        sum_sq = fmaf(reg[i], reg[i], sum_sq);
    }
    sum_sq = warp_sum(sum_sq);
    sum_sq = __shfl_sync(0xffffffffu, sum_sq, 0);

    float sigma = sqrtf(sum_sq * (1.0f / static_cast<float>(HEAD_DIM)));
    __half h_scale = __float2half(sigma);
    float stored_sigma = __half2float(h_scale);
    float inv_sigma = (stored_sigma > 1e-7f) ? (1.0f / stored_sigma) : 0.0f;

    if constexpr (BITS == 4) {
        constexpr size_t kCodeBytes = HEAD_DIM / 2;
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(head_dst);
        if constexpr (HEAD_DIM == 256) {
            uint32_t w = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint8_t c = turbo4_quantize_scalar(reg[i] * inv_sigma);
                w |= (static_cast<uint32_t>(c) << (4 * i));
            }
            dst32[lane] = w;
        } else {
            uint32_t w0 = 0, w1 = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint8_t c0 = turbo4_quantize_scalar(reg[i] * inv_sigma);
                uint8_t c1 = turbo4_quantize_scalar(reg[8 + i] * inv_sigma);
                w0 |= (static_cast<uint32_t>(c0) << (4 * i));
                w1 |= (static_cast<uint32_t>(c1) << (4 * i));
            }
            dst32[lane * 2 + 0] = w0;
            dst32[lane * 2 + 1] = w1;
        }
        if (lane == 0) {
            *reinterpret_cast<__half*>(head_dst + kCodeBytes) = h_scale;
            head_dst[kCodeBytes + 2] = 0;
            head_dst[kCodeBytes + 3] = 0;
        }
    } else {
        constexpr size_t kCodeBytes = (3 * HEAD_DIM) / 8;
        if constexpr (HEAD_DIM == 256) {
            uint32_t p24 = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint8_t c = turbo3_quantize_scalar(reg[i] * inv_sigma);
                p24 |= (static_cast<uint32_t>(c) << (3 * i));
            }
            uint8_t* p = head_dst + lane * 3;
            p[0] = static_cast<uint8_t>(p24 & 0xFFu);
            p[1] = static_cast<uint8_t>((p24 >> 8) & 0xFFu);
            p[2] = static_cast<uint8_t>((p24 >> 16) & 0xFFu);
        } else {
            uint32_t p0 = 0, p1 = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint8_t c0 = turbo3_quantize_scalar(reg[i] * inv_sigma);
                uint8_t c1 = turbo3_quantize_scalar(reg[8 + i] * inv_sigma);
                p0 |= (static_cast<uint32_t>(c0) << (3 * i));
                p1 |= (static_cast<uint32_t>(c1) << (3 * i));
            }
            uint8_t* p = head_dst + lane * 6;
            p[0] = static_cast<uint8_t>(p0 & 0xFFu);
            p[1] = static_cast<uint8_t>((p0 >> 8) & 0xFFu);
            p[2] = static_cast<uint8_t>((p0 >> 16) & 0xFFu);
            p[3] = static_cast<uint8_t>(p1 & 0xFFu);
            p[4] = static_cast<uint8_t>((p1 >> 8) & 0xFFu);
            p[5] = static_cast<uint8_t>((p1 >> 16) & 0xFFu);
        }
        if (lane == 0) {
            *reinterpret_cast<__half*>(head_dst + kCodeBytes) = h_scale;
            head_dst[kCodeBytes + 2] = 0;
            head_dst[kCodeBytes + 3] = 0;
        }
    }
}

template <int HEAD_DIM, int BITS>
__device__ __forceinline__ float dot_turbo_head(
    const float q_r[HEAD_DIM / 32], const uint8_t* __restrict__ head_src, int lane)
{
    static_assert(BITS == 3 || BITS == 4, "BITS must be 3 or 4");
    float dot = 0.0f;
    if constexpr (BITS == 4) {
        constexpr size_t kCodeBytes = HEAD_DIM / 2;
        const float sigma = __half2float(__ldg(reinterpret_cast<const __half*>(head_src + kCodeBytes)));
        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(head_src);
        if constexpr (HEAD_DIM == 256) {
            uint32_t w = __ldg(src32 + lane);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot = fmaf(q_r[i], turbo4_dequant_centroid((w >> (4 * i)) & 0x0Fu), dot);
            }
        } else {
            uint32_t w0 = __ldg(src32 + lane * 2 + 0);
            uint32_t w1 = __ldg(src32 + lane * 2 + 1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot = fmaf(q_r[i],     turbo4_dequant_centroid((w0 >> (4 * i)) & 0x0Fu), dot);
                dot = fmaf(q_r[8 + i], turbo4_dequant_centroid((w1 >> (4 * i)) & 0x0Fu), dot);
            }
        }
        return dot * sigma;
    } else {
        constexpr size_t kCodeBytes = (3 * HEAD_DIM) / 8;
        const float sigma = __half2float(__ldg(reinterpret_cast<const __half*>(head_src + kCodeBytes)));
        if constexpr (HEAD_DIM == 256) {
            const uint8_t* p = head_src + lane * 3;
            uint32_t p24 = static_cast<uint32_t>(__ldg(p + 0))
                         | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
                         | (static_cast<uint32_t>(__ldg(p + 2)) << 16);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot = fmaf(q_r[i], turbo3_dequant_centroid((p24 >> (3 * i)) & 0x07u), dot);
            }
        } else {
            const uint8_t* p = head_src + lane * 6;
            uint32_t p0 = static_cast<uint32_t>(__ldg(p + 0))
                        | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
                        | (static_cast<uint32_t>(__ldg(p + 2)) << 16);
            uint32_t p1 = static_cast<uint32_t>(__ldg(p + 3))
                        | (static_cast<uint32_t>(__ldg(p + 4)) << 8)
                        | (static_cast<uint32_t>(__ldg(p + 5)) << 16);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot = fmaf(q_r[i],     turbo3_dequant_centroid((p0 >> (3 * i)) & 0x07u), dot);
                dot = fmaf(q_r[8 + i], turbo3_dequant_centroid((p1 >> (3 * i)) & 0x07u), dot);
            }
        }
        return dot * sigma;
    }
}

template <int HEAD_DIM, int BITS>
__device__ __forceinline__ void fma_turbo_head(
    float acc_r[HEAD_DIM / 32], float alpha, float p_weight,
    const uint8_t* __restrict__ head_src, int lane)
{
    static_assert(BITS == 3 || BITS == 4, "BITS must be 3 or 4");
    if constexpr (BITS == 4) {
        constexpr size_t kCodeBytes = HEAD_DIM / 2;
        const float pv = p_weight * __half2float(__ldg(reinterpret_cast<const __half*>(head_src + kCodeBytes)));
        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(head_src);
        if constexpr (HEAD_DIM == 256) {
            uint32_t w = __ldg(src32 + lane);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc_r[i] = fmaf(pv, turbo4_dequant_centroid((w >> (4 * i)) & 0x0Fu), acc_r[i] * alpha);
            }
        } else {
            uint32_t w0 = __ldg(src32 + lane * 2 + 0);
            uint32_t w1 = __ldg(src32 + lane * 2 + 1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc_r[i]     = fmaf(pv, turbo4_dequant_centroid((w0 >> (4 * i)) & 0x0Fu), acc_r[i] * alpha);
                acc_r[8 + i] = fmaf(pv, turbo4_dequant_centroid((w1 >> (4 * i)) & 0x0Fu), acc_r[8 + i] * alpha);
            }
        }
    } else {
        constexpr size_t kCodeBytes = (3 * HEAD_DIM) / 8;
        const float pv = p_weight * __half2float(__ldg(reinterpret_cast<const __half*>(head_src + kCodeBytes)));
        if constexpr (HEAD_DIM == 256) {
            const uint8_t* p = head_src + lane * 3;
            uint32_t p24 = static_cast<uint32_t>(__ldg(p + 0))
                         | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
                         | (static_cast<uint32_t>(__ldg(p + 2)) << 16);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc_r[i] = fmaf(pv, turbo3_dequant_centroid((p24 >> (3 * i)) & 0x07u), acc_r[i] * alpha);
            }
        } else {
            const uint8_t* p = head_src + lane * 6;
            uint32_t p0 = static_cast<uint32_t>(__ldg(p + 0))
                        | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
                        | (static_cast<uint32_t>(__ldg(p + 2)) << 16);
            uint32_t p1 = static_cast<uint32_t>(__ldg(p + 3))
                        | (static_cast<uint32_t>(__ldg(p + 4)) << 8)
                        | (static_cast<uint32_t>(__ldg(p + 5)) << 16);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc_r[i]     = fmaf(pv, turbo3_dequant_centroid((p0 >> (3 * i)) & 0x07u), acc_r[i] * alpha);
                acc_r[8 + i] = fmaf(pv, turbo3_dequant_centroid((p1 >> (3 * i)) & 0x07u), acc_r[8 + i] * alpha);
            }
        }
    }
}

template <int HEAD_DIM, int BITS>
__device__ __forceinline__ void dequant_turbo_head_to_bf16(
    const uint8_t* __restrict__ head_src, __nv_bfloat16* __restrict__ dst_bf16, int lane)
{
    static_assert(BITS == 3 || BITS == 4, "BITS must be 3 or 4");
    constexpr int ELEMS = HEAD_DIM / 32;
    const int d_base = lane * ELEMS;
    if constexpr (BITS == 4) {
        constexpr size_t kCodeBytes = HEAD_DIM / 2;
        const float sigma = __half2float(__ldg(reinterpret_cast<const __half*>(head_src + kCodeBytes)));
        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(head_src);
        if constexpr (HEAD_DIM == 256) {
            uint32_t w = __ldg(src32 + lane);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dst_bf16[d_base + i] = __float2bfloat16(turbo4_dequant_centroid((w >> (4 * i)) & 0x0Fu) * sigma);
            }
        } else {
            uint32_t w0 = __ldg(src32 + lane * 2 + 0);
            uint32_t w1 = __ldg(src32 + lane * 2 + 1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dst_bf16[d_base + i]     = __float2bfloat16(turbo4_dequant_centroid((w0 >> (4 * i)) & 0x0Fu) * sigma);
                dst_bf16[d_base + 8 + i] = __float2bfloat16(turbo4_dequant_centroid((w1 >> (4 * i)) & 0x0Fu) * sigma);
            }
        }
    } else {
        constexpr size_t kCodeBytes = (3 * HEAD_DIM) / 8;
        const float sigma = __half2float(__ldg(reinterpret_cast<const __half*>(head_src + kCodeBytes)));
        if constexpr (HEAD_DIM == 256) {
            const uint8_t* p = head_src + lane * 3;
            uint32_t p24 = static_cast<uint32_t>(__ldg(p + 0))
                         | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
                         | (static_cast<uint32_t>(__ldg(p + 2)) << 16);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dst_bf16[d_base + i] = __float2bfloat16(turbo3_dequant_centroid((p24 >> (3 * i)) & 0x07u) * sigma);
            }
        } else {
            const uint8_t* p = head_src + lane * 6;
            uint32_t p0 = static_cast<uint32_t>(__ldg(p + 0))
                        | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
                        | (static_cast<uint32_t>(__ldg(p + 2)) << 16);
            uint32_t p1 = static_cast<uint32_t>(__ldg(p + 3))
                        | (static_cast<uint32_t>(__ldg(p + 4)) << 8)
                        | (static_cast<uint32_t>(__ldg(p + 5)) << 16);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dst_bf16[d_base + i]     = __float2bfloat16(turbo3_dequant_centroid((p0 >> (3 * i)) & 0x07u) * sigma);
                dst_bf16[d_base + 8 + i] = __float2bfloat16(turbo3_dequant_centroid((p1 >> (3 * i)) & 0x07u) * sigma);
            }
        }
    }
}

} // namespace turbo_detail

// In-place forward (INVERSE=false: R = H D) or inverse (INVERSE=true: R^T = D H)
// WHT rotation across `total_heads` heads of dimension `HEAD_DIM`.
// Grid: ((total_heads + 7) / 8), Block: 256 (8 warps/block, 1 warp/head).
template <int HEAD_DIM, bool INVERSE>
__global__ void turbo_fwht_heads_kernel(float* __restrict__ data, int total_heads) {
    constexpr int ELEMS = HEAD_DIM / 32;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int head = blockIdx.x * 8 + wid;
    if (head >= total_heads) return;

    float* ptr = data + static_cast<int64_t>(head) * HEAD_DIM + lane * ELEMS;
    float reg[ELEMS];
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) reg[i] = ptr[i];

    turbo_detail::rotate_warp_inplace<HEAD_DIM, INVERSE>(reg, lane);

    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) ptr[i] = reg[i];
}

// TurboQuant KV Cache Write (single/contiguous/paged).
// Grid: ((B * n_kv_heads + 7) / 8), Block: 256 (8 warps/block, 1 warp per (b, kvh)).
template <int HEAD_DIM, int BITS>
__global__ void write_kv_cache_turbo_kernel(
    const float*   __restrict__ k_in,    // [B, n_kv_heads, HEAD_DIM]
    const float*   __restrict__ v_in,    // [B, n_kv_heads, HEAD_DIM]
    void*          __restrict__ k_cache,
    void*          __restrict__ v_cache,
    int B, int n_kv_heads,
    int pos_offset, int cache_cap, bool is_sliding,
    const int32_t* __restrict__ d_pos = nullptr,
    const int32_t* __restrict__ d_page_table = nullptr,
    void* const*   __restrict__ d_k_page_ptrs = nullptr,
    void* const*   __restrict__ d_v_page_ptrs = nullptr)
{
    constexpr int ELEMS = HEAD_DIM / 32;
    constexpr KvFormat kFmt = (BITS == 4) ? KvFormat::TURBO4 : KvFormat::TURBO3;
    constexpr size_t kHeadBytes = TurboQuantConfig::head_bytes(kFmt, HEAD_DIM);

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int bh   = blockIdx.x * 8 + wid;
    if (bh >= B * n_kv_heads) return;

    const int b   = bh / n_kv_heads;
    const int kvh = bh % n_kv_heads;
    const int p_off = (d_pos != nullptr) ? *d_pos : pos_offset;
    const int pos   = p_off + b;

    uint8_t* k_dst = nullptr;
    uint8_t* v_dst = nullptr;
    const size_t token_bytes = static_cast<size_t>(n_kv_heads) * kHeadBytes;
    const size_t head_off    = static_cast<size_t>(kvh) * kHeadBytes;

    if (!is_sliding && d_page_table != nullptr && d_k_page_ptrs != nullptr) {
        if (pos < 0 || (cache_cap > 0 && pos >= cache_cap)) return;
        int32_t phys_pg = d_page_table[pos >> kGemma4KvPageShift];
        if (phys_pg < 0) return;
        int in_pg = pos & kGemma4KvPageMask;
        size_t off = static_cast<size_t>(in_pg) * token_bytes + head_off;
        k_dst = static_cast<uint8_t*>(d_k_page_ptrs[phys_pg]) + off;
        void* v_pg = (d_v_page_ptrs != nullptr) ? d_v_page_ptrs[phys_pg] : d_k_page_ptrs[phys_pg];
        v_dst = static_cast<uint8_t*>(v_pg) + off;
    } else {
        int slot = is_sliding ? (pos % cache_cap) : pos;
        if (slot < 0 || slot >= cache_cap) return;
        size_t off = static_cast<size_t>(slot) * token_bytes + head_off;
        k_dst = static_cast<uint8_t*>(k_cache) + off;
        v_dst = static_cast<uint8_t*>(v_cache) + off;
    }

    const int64_t in_off = static_cast<int64_t>(bh) * HEAD_DIM + lane * ELEMS;
    float kr[ELEMS], vr[ELEMS];
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        kr[i] = k_in[in_off + i];
        vr[i] = v_in[in_off + i];
    }
    turbo_detail::quantize_and_store_head<HEAD_DIM, BITS>(kr, k_dst, lane);
    turbo_detail::quantize_and_store_head<HEAD_DIM, BITS>(vr, v_dst, lane);
}

// Batched TurboQuant KV Cache Write for B >= 2 independent (slot_b, pos_b).
template <int HEAD_DIM, int BITS>
__global__ void write_kv_cache_turbo_batched_kernel(
    const float*          __restrict__ k_in,               // [B, n_kv_heads, HEAD_DIM]
    const float*          __restrict__ v_in,               // [B, n_kv_heads, HEAD_DIM]
    void* const*          __restrict__ d_batch_k_sliding,  // [B]
    void* const*          __restrict__ d_batch_v_sliding,  // [B]
    const int32_t*        __restrict__ d_batch_pos,        // [B]
    int B, int n_kv_heads,
    int cache_cap, bool is_sliding,
    const int32_t* const* __restrict__ d_batch_page_tables = nullptr,
    void* const*          __restrict__ d_k_page_ptrs = nullptr,
    void* const*          __restrict__ d_v_page_ptrs = nullptr)
{
    constexpr int ELEMS = HEAD_DIM / 32;
    constexpr KvFormat kFmt = (BITS == 4) ? KvFormat::TURBO4 : KvFormat::TURBO3;
    constexpr size_t kHeadBytes = TurboQuantConfig::head_bytes(kFmt, HEAD_DIM);

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int bh   = blockIdx.x * 8 + wid;
    if (bh >= B * n_kv_heads) return;

    const int b   = bh / n_kv_heads;
    const int kvh = bh % n_kv_heads;
    const int pos = d_batch_pos[b];

    uint8_t* k_dst = nullptr;
    uint8_t* v_dst = nullptr;
    const size_t token_bytes = static_cast<size_t>(n_kv_heads) * kHeadBytes;
    const size_t head_off    = static_cast<size_t>(kvh) * kHeadBytes;

    const int32_t* pt = (!is_sliding && d_batch_page_tables != nullptr) ? d_batch_page_tables[b] : nullptr;
    if (!is_sliding && pt != nullptr && d_k_page_ptrs != nullptr) {
        if (pos < 0 || (cache_cap > 0 && pos >= cache_cap)) return;
        int32_t phys_pg = pt[pos >> kGemma4KvPageShift];
        if (phys_pg < 0) return;
        int in_pg = pos & kGemma4KvPageMask;
        size_t off = static_cast<size_t>(in_pg) * token_bytes + head_off;
        k_dst = static_cast<uint8_t*>(d_k_page_ptrs[phys_pg]) + off;
        void* v_pg = (d_v_page_ptrs != nullptr) ? d_v_page_ptrs[phys_pg] : d_k_page_ptrs[phys_pg];
        v_dst = static_cast<uint8_t*>(v_pg) + off;
    } else {
        int slot_pos = is_sliding ? (pos % cache_cap) : pos;
        if (slot_pos < 0 || slot_pos >= cache_cap) return;
        size_t off = static_cast<size_t>(slot_pos) * token_bytes + head_off;
        k_dst = static_cast<uint8_t*>(d_batch_k_sliding[b]) + off;
        v_dst = static_cast<uint8_t*>(d_batch_v_sliding[b]) + off;
    }

    const int64_t in_off = static_cast<int64_t>(bh) * HEAD_DIM + lane * ELEMS;
    float kr[ELEMS], vr[ELEMS];
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        kr[i] = k_in[in_off + i];
        vr[i] = v_in[in_off + i];
    }
    turbo_detail::quantize_and_store_head<HEAD_DIM, BITS>(kr, k_dst, lane);
    turbo_detail::quantize_and_store_head<HEAD_DIM, BITS>(vr, v_dst, lane);
}

// Prefill cuBLAS BF16 FlashAttention KV Gather for TurboQuant (stays in rotated domain).
// Grid: ((n_kv_heads * kb + 7) / 8), Block: 256 (8 warps/block, 1 warp per (kvh, ki)).
template <int HEAD_DIM, int BITS>
__global__ void fa_gather_kv_bf16_turbo_kernel(
    const void*    __restrict__ k_cache,
    const void*    __restrict__ v_cache,
    __nv_bfloat16* __restrict__ k_out,   // [n_kv_heads, kb, HEAD_DIM]
    __nv_bfloat16* __restrict__ v_out,   // [n_kv_heads, kb, HEAD_DIM]
    int k0, int kb, int n_kv_heads,
    int cache_cap, bool is_sliding,
    const int32_t* __restrict__ d_page_table = nullptr,
    void* const*   __restrict__ d_k_page_ptrs = nullptr,
    void* const*   __restrict__ d_v_page_ptrs = nullptr)
{
    constexpr int ELEMS = HEAD_DIM / 32;
    constexpr KvFormat kFmt = (BITS == 4) ? KvFormat::TURBO4 : KvFormat::TURBO3;
    constexpr size_t kHeadBytes = TurboQuantConfig::head_bytes(kFmt, HEAD_DIM);

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int idx  = blockIdx.x * 8 + wid;
    if (idx >= n_kv_heads * kb) return;

    const int kvh = idx / kb;
    const int ki  = idx % kb;
    const int t   = k0 + ki;

    __nv_bfloat16* kd = k_out + static_cast<int64_t>(idx) * HEAD_DIM;
    __nv_bfloat16* vd = v_out + static_cast<int64_t>(idx) * HEAD_DIM;

    const void* k_base = k_cache;
    const void* v_base = v_cache;
    int slot;
    if (!is_sliding && d_page_table != nullptr && d_k_page_ptrs != nullptr) {
        int32_t phys_pg = d_page_table[t >> kGemma4KvPageShift];
        if (phys_pg < 0) {
            const int d_base = lane * ELEMS;
            #pragma unroll
            for (int i = 0; i < ELEMS; ++i) {
                kd[d_base + i] = __float2bfloat16(0.0f);
                vd[d_base + i] = __float2bfloat16(0.0f);
            }
            return;
        }
        k_base = d_k_page_ptrs[phys_pg];
        v_base = (d_v_page_ptrs != nullptr) ? d_v_page_ptrs[phys_pg] : k_base;
        slot = t & kGemma4KvPageMask;
    } else {
        slot = is_sliding ? (t % cache_cap) : t;
    }

    const size_t token_bytes = static_cast<size_t>(n_kv_heads) * kHeadBytes;
    const size_t off = static_cast<size_t>(slot) * token_bytes + static_cast<size_t>(kvh) * kHeadBytes;
    turbo_detail::dequant_turbo_head_to_bf16<HEAD_DIM, BITS>(static_cast<const uint8_t*>(k_base) + off, kd, lane);
    turbo_detail::dequant_turbo_head_to_bf16<HEAD_DIM, BITS>(static_cast<const uint8_t*>(v_base) + off, vd, lane);
}

// Split-K Phase 1 Attention for TurboQuant (q is already rotated: Q' = R Q; output is O' = R O).
// CUDA-graph safe (supports d_pos, sliding ring buffer, linear global, paged global).
template <int HEAD_DIM, int BITS, int SPLIT_K>
__global__ void gemma4_attn_splitk_phase1_turbo_kernel(
    const float*   __restrict__ q,          // [B, n_q_heads, HEAD_DIM] (already rotated)
    const void*    __restrict__ k_cache,
    const void*    __restrict__ v_cache,
    float*         __restrict__ split_m,    // [B * n_q_heads, SPLIT_K]
    float*         __restrict__ split_l,    // [B * n_q_heads, SPLIT_K]
    float*         __restrict__ split_out,  // [B * n_q_heads, SPLIT_K, HEAD_DIM] (rotated domain)
    int B, int n_q_heads, int n_kv_heads,
    int pos_offset, int cache_cap, int sliding_window, bool is_sliding,
    float attn_scale,
    const int32_t* __restrict__ d_pos = nullptr,
    const int32_t* __restrict__ d_page_table = nullptr,
    void* const*   __restrict__ d_k_page_ptrs = nullptr,
    void* const*   __restrict__ d_v_page_ptrs = nullptr)
{
    constexpr KvFormat kFmt = (BITS == 4) ? KvFormat::TURBO4 : KvFormat::TURBO3;
    constexpr size_t kHeadBytes = TurboQuantConfig::head_bytes(kFmt, HEAD_DIM);

    const int bh = blockIdx.x;
    const int sp = blockIdx.y;
    const int b  = bh / n_q_heads;
    const int qh = bh % n_q_heads;
    if (b >= B || sp >= SPLIT_K) return;

    const int gqa   = n_q_heads / n_kv_heads;
    const int kvh   = qh / gqa;
    const int p_off = (d_pos != nullptr) ? *d_pos : pos_offset;
    const int q_pos = p_off + b;

    int start_pos = 0;
    if (is_sliding && q_pos >= sliding_window) {
        start_pos = q_pos - sliding_window + 1;
    }
    const int end_pos   = q_pos;
    const int total_len = end_pos - start_pos + 1;

    const int chunk = (total_len + SPLIT_K - 1) / SPLIT_K;
    const int t_beg = start_pos + sp * chunk;
    int t_end       = t_beg + chunk;
    if (t_end > end_pos + 1) t_end = end_pos + 1;

    const int64_t split_idx = static_cast<int64_t>(bh) * SPLIT_K + sp;
    if (t_beg >= t_end) {
        if (threadIdx.x == 0) {
            split_m[split_idx] = -1e30f;
            split_l[split_idx] = 0.0f;
        }
        return;
    }

    constexpr int ELEMS = HEAD_DIM / 32;
    const int lane   = threadIdx.x & 31;
    const int wid    = threadIdx.x >> 5;
    const int d_base = lane * ELEMS;

    const float* q_ptr = q + (static_cast<int64_t>(b) * n_q_heads + qh) * HEAD_DIM;
    float q_r[ELEMS];
    float acc_r[ELEMS];
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        q_r[i]   = q_ptr[d_base + i] * attn_scale;
        acc_r[i] = 0.0f;
    }

    float m_w = -1e30f;
    float l_w = 0.0f;
    const size_t token_bytes = static_cast<size_t>(n_kv_heads) * kHeadBytes;
    const size_t head_off    = static_cast<size_t>(kvh) * kHeadBytes;
    const bool use_paged     = (!is_sliding && d_page_table != nullptr && d_k_page_ptrs != nullptr);
    const uint8_t* k_u8      = static_cast<const uint8_t*>(k_cache);
    const uint8_t* v_u8      = static_cast<const uint8_t*>(v_cache);

    for (int t = t_beg + wid; t < t_end; t += 8) {
        const uint8_t* tk = k_u8;
        const uint8_t* tv = v_u8;
        int slot;
        if (use_paged) {
            int32_t phys_pg = d_page_table[t >> kGemma4KvPageShift];
            if (phys_pg < 0) continue;
            const void* kp = d_k_page_ptrs[phys_pg];
            const void* vp = (d_v_page_ptrs != nullptr) ? d_v_page_ptrs[phys_pg] : kp;
            tk   = static_cast<const uint8_t*>(kp);
            tv   = static_cast<const uint8_t*>(vp);
            slot = t & kGemma4KvPageMask;
        } else {
            slot = is_sliding ? (t % cache_cap) : t;
        }
        const size_t off = static_cast<size_t>(slot) * token_bytes + head_off;

        float dot = turbo_detail::dot_turbo_head<HEAD_DIM, BITS>(q_r, tk + off, lane);
        dot = turbo_detail::warp_sum(dot);
        float score = __shfl_sync(0xffffffffu, dot, 0);

        float m_new = fmaxf(m_w, score);
        float alpha = expf(m_w - m_new);
        float p     = expf(score - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;

        turbo_detail::fma_turbo_head<HEAD_DIM, BITS>(acc_r, alpha, p, tv + off, lane);
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8 * HEAD_DIM];

    if (lane == 0) {
        s_m[wid] = m_w;
        s_l[wid] = l_w;
    }
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        s_acc[wid * HEAD_DIM + d_base + i] = acc_r[i];
    }
    __syncthreads();

    if (wid == 0) {
        float m_g = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) m_g = fmaxf(m_g, s_m[w]);
        }
        float l_g = 0.0f;
        float scale_w[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float sc = (s_l[w] > 0.0f) ? expf(s_m[w] - m_g) : 0.0f;
            scale_w[w] = sc;
            l_g += s_l[w] * sc;
        }
        if (lane == 0) {
            split_m[split_idx] = m_g;
            split_l[split_idx] = l_g;
        }
        float* dst = split_out + split_idx * HEAD_DIM;
        #pragma unroll
        for (int i = 0; i < ELEMS; ++i) {
            int d = d_base + i;
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                sum += s_acc[w * HEAD_DIM + d] * scale_w[w];
            }
            dst[d] = sum;
        }
    }
}

// Batched Split-K Phase 1 Attention for TurboQuant (B >= 2 independent slots).
template <int HEAD_DIM, int BITS, int SPLIT_K>
__global__ void gemma4_attn_splitk_phase1_batched_turbo_kernel(
    const float*          __restrict__ q,                  // [B, n_q_heads, HEAD_DIM] (already rotated)
    void* const*          __restrict__ d_batch_k_sliding,  // [B]
    void* const*          __restrict__ d_batch_v_sliding,  // [B]
    const int32_t*        __restrict__ d_batch_pos,        // [B]
    float*                __restrict__ split_m,            // [B * n_q_heads, SPLIT_K]
    float*                __restrict__ split_l,            // [B * n_q_heads, SPLIT_K]
    float*                __restrict__ split_out,          // [B * n_q_heads, SPLIT_K, HEAD_DIM]
    int B, int n_q_heads, int n_kv_heads,
    int cache_cap, int sliding_window, bool is_sliding,
    float attn_scale,
    const int32_t* const* __restrict__ d_batch_page_tables = nullptr,
    void* const*          __restrict__ d_k_page_ptrs = nullptr,
    void* const*          __restrict__ d_v_page_ptrs = nullptr)
{
    constexpr KvFormat kFmt = (BITS == 4) ? KvFormat::TURBO4 : KvFormat::TURBO3;
    constexpr size_t kHeadBytes = TurboQuantConfig::head_bytes(kFmt, HEAD_DIM);

    const int bh = blockIdx.x;
    const int sp = blockIdx.y;
    const int b  = bh / n_q_heads;
    const int qh = bh % n_q_heads;
    if (b >= B || sp >= SPLIT_K) return;

    const int gqa   = n_q_heads / n_kv_heads;
    const int kvh   = qh / gqa;
    const int q_pos = d_batch_pos[b];

    int start_pos = 0;
    if (is_sliding && q_pos >= sliding_window) {
        start_pos = q_pos - sliding_window + 1;
    }
    const int end_pos   = q_pos;
    const int total_len = end_pos - start_pos + 1;

    const int chunk = (total_len + SPLIT_K - 1) / SPLIT_K;
    const int t_beg = start_pos + sp * chunk;
    int t_end       = t_beg + chunk;
    if (t_end > end_pos + 1) t_end = end_pos + 1;

    const int64_t split_idx = static_cast<int64_t>(bh) * SPLIT_K + sp;
    if (t_beg >= t_end) {
        if (threadIdx.x == 0) {
            split_m[split_idx] = -1e30f;
            split_l[split_idx] = 0.0f;
        }
        return;
    }

    constexpr int ELEMS = HEAD_DIM / 32;
    const int lane   = threadIdx.x & 31;
    const int wid    = threadIdx.x >> 5;
    const int d_base = lane * ELEMS;

    const float* q_ptr = q + (static_cast<int64_t>(b) * n_q_heads + qh) * HEAD_DIM;
    float q_r[ELEMS];
    float acc_r[ELEMS];
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        q_r[i]   = q_ptr[d_base + i] * attn_scale;
        acc_r[i] = 0.0f;
    }

    float m_w = -1e30f;
    float l_w = 0.0f;
    const size_t token_bytes = static_cast<size_t>(n_kv_heads) * kHeadBytes;
    const size_t head_off    = static_cast<size_t>(kvh) * kHeadBytes;

    const int32_t* pt     = (!is_sliding && d_batch_page_tables != nullptr) ? d_batch_page_tables[b] : nullptr;
    const bool use_paged  = (!is_sliding && pt != nullptr && d_k_page_ptrs != nullptr);
    const uint8_t* k_u8   = use_paged ? nullptr : static_cast<const uint8_t*>(d_batch_k_sliding[b]);
    const uint8_t* v_u8   = use_paged ? nullptr : static_cast<const uint8_t*>(d_batch_v_sliding[b]);

    for (int t = t_beg + wid; t < t_end; t += 8) {
        const uint8_t* tk = k_u8;
        const uint8_t* tv = v_u8;
        int slot;
        if (use_paged) {
            int32_t phys_pg = pt[t >> kGemma4KvPageShift];
            if (phys_pg < 0) continue;
            const void* kp = d_k_page_ptrs[phys_pg];
            const void* vp = (d_v_page_ptrs != nullptr) ? d_v_page_ptrs[phys_pg] : kp;
            tk   = static_cast<const uint8_t*>(kp);
            tv   = static_cast<const uint8_t*>(vp);
            slot = t & kGemma4KvPageMask;
        } else {
            slot = is_sliding ? (t % cache_cap) : t;
        }
        const size_t off = static_cast<size_t>(slot) * token_bytes + head_off;

        float dot = turbo_detail::dot_turbo_head<HEAD_DIM, BITS>(q_r, tk + off, lane);
        dot = turbo_detail::warp_sum(dot);
        float score = __shfl_sync(0xffffffffu, dot, 0);

        float m_new = fmaxf(m_w, score);
        float alpha = expf(m_w - m_new);
        float p     = expf(score - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;

        turbo_detail::fma_turbo_head<HEAD_DIM, BITS>(acc_r, alpha, p, tv + off, lane);
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8 * HEAD_DIM];

    if (lane == 0) {
        s_m[wid] = m_w;
        s_l[wid] = l_w;
    }
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        s_acc[wid * HEAD_DIM + d_base + i] = acc_r[i];
    }
    __syncthreads();

    if (wid == 0) {
        float m_g = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) m_g = fmaxf(m_g, s_m[w]);
        }
        float l_g = 0.0f;
        float scale_w[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float sc = (s_l[w] > 0.0f) ? expf(s_m[w] - m_g) : 0.0f;
            scale_w[w] = sc;
            l_g += s_l[w] * sc;
        }
        if (lane == 0) {
            split_m[split_idx] = m_g;
            split_l[split_idx] = l_g;
        }
        float* dst = split_out + split_idx * HEAD_DIM;
        #pragma unroll
        for (int i = 0; i < ELEMS; ++i) {
            int d = d_base + i;
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                sum += s_acc[w * HEAD_DIM + d] * scale_w[w];
            }
            dst[d] = sum;
        }
    }
}

#endif // __CUDACC__

} // namespace gemma4
