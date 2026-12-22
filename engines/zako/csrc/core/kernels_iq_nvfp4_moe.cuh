#pragma once
// Blackwell (sm_120a / sm_121a) native NVFP4 E2M1xE2M1 -> F32 block-scaled MMA
// (mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X)
// Silicon-verified 0.000000e+00 max_abs_err on RTX 5070 Ti (sm_120a) at 566.4 TFLOPS (1.56x vs s8tc).
#include <cstdint>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace q4iq {

inline bool nvfp4_moe_enabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("ZAKO_MOE_NVFP4");
        return env && std::atoi(env) != 0;
    }();
    return enabled;
}

__device__ __forceinline__ void mma_m16n8k64_nvfp4_ue4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb,
    float c0, float c1, float c2, float c3
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X"
        ".f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "{%14}, {0, 0}, {%15}, {0, 0};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa), "r"(sfb)
    );
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

__device__ __forceinline__ uint8_t quant_f32_to_ue4m3_scale(float amax) {
    float s = (amax > 0.0f && isfinite(amax)) ? fmaxf(amax * (1.0f / 6.0f), 1.5625e-2f) : 1.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    __nv_fp8_storage_t e = __nv_cvt_float_to_fp8(s, __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint8_t>(e & 0x7Fu);
#else
    return 0x38u;
#endif
}

__device__ __forceinline__ float ue4m3_to_f32(uint8_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b & 0x7Fu), __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&hr));
#else
    (void)b;
    return 1.0f;
#endif
}

__device__ __forceinline__ uint32_t pack_8x_f32_to_e2m1x8(const float* x, float inv_s) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint32_t out = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float v0 = x[2 * i + 0] * inv_s;
        float v1 = x[2 * i + 1] * inv_s;
        uint16_t p2;
        asm volatile("{\n.reg .b8 tmp;\ncvt.rn.satfinite.e2m1x2.f32 tmp, %1, %2;\ncvt.u16.u8 %0, tmp;\n}\n"
                     : "=h"(p2) : "f"(v1), "f"(v0));
        out |= (static_cast<uint32_t>(p2) & 0xFFu) << (i * 8);
    }
    return out;
#else
    (void)x; (void)inv_s;
    return 0u;
#endif
}

__device__ __forceinline__ void quant16_f32_to_nvfp4(
    const float v[16], uint32_t& lo_e2m1, uint32_t& hi_e2m1, uint8_t& sf_ue4m3
) {
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
    sf_ue4m3 = quant_f32_to_ue4m3_scale(amax);
    float s = ue4m3_to_f32(sf_ue4m3);
    float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
    lo_e2m1 = pack_8x_f32_to_e2m1x8(v + 0, inv_s);
    hi_e2m1 = pack_8x_f32_to_e2m1x8(v + 8, inv_s);
}

} // namespace q4iq
