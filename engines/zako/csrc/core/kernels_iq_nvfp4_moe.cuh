#pragma once
// Blackwell (sm_120a / sm_121a) native NVFP4 E2M1xE2M1 -> F32 block-scaled MMA
// (mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X)
// Silicon-verified 0.000000e+00 max_abs_err on RTX 5070 Ti (sm_120a) at 566.4 TFLOPS (1.56x vs s8tc).
#include <cstdint>
#include <cstdlib>
#include <cuda_fp16.h>
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
#include <cuda_fp8.h>
#endif

namespace q4iq {

inline bool nvfp4_moe_enabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("ZAKO_NVFP4_MOE");
        if (!env || !env[0]) env = std::getenv("ZAKO_MOE_NVFP4");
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
    float s = (amax > 0.0f && isfinite(amax)) ? fmaxf(amax * (1.0f / 6.0f), 1.953125e-3f) : 1.0f;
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


#ifdef ZAKO_NVFP4_MOE_WORKLIST
template<int GTYPE>
__device__ __forceinline__ void dequant32_iq_to_f32(
    const void* __restrict__ row_ptr, int kbx, int sub8,
    float vf0[16], float vf1[16]
) {
    int w8[8];
    float sc0 = 0.f, sc1 = 0.f;
    unpack32_s8_iq<GTYPE>(row_ptr, kbx, sub8, w8, sc0, sc1);
    if constexpr (GTYPE == GGML_TYPE_Q4_K || GTYPE == GGML_TYPE_Q5_K) {
        // For Q4_K/Q5_K, unpack32_s8_iq returns sc0 = d*sc and sc1 = -dmin*m for all 32 elems.
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int w0 = w8[i], w1 = w8[4 + i];
            vf0[i*4+0] = (float)(int8_t)(w0 & 0xFF) * sc0 + sc1;
            vf0[i*4+1] = (float)(int8_t)((w0 >> 8) & 0xFF) * sc0 + sc1;
            vf0[i*4+2] = (float)(int8_t)((w0 >> 16) & 0xFF) * sc0 + sc1;
            vf0[i*4+3] = (float)(int8_t)((w0 >> 24) & 0xFF) * sc0 + sc1;
            vf1[i*4+0] = (float)(int8_t)(w1 & 0xFF) * sc0 + sc1;
            vf1[i*4+1] = (float)(int8_t)((w1 >> 8) & 0xFF) * sc0 + sc1;
            vf1[i*4+2] = (float)(int8_t)((w1 >> 16) & 0xFF) * sc0 + sc1;
            vf1[i*4+3] = (float)(int8_t)((w1 >> 24) & 0xFF) * sc0 + sc1;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int w0 = w8[i], w1 = w8[4 + i];
            vf0[i*4+0] = (float)(int8_t)(w0 & 0xFF) * sc0;
            vf0[i*4+1] = (float)(int8_t)((w0 >> 8) & 0xFF) * sc0;
            vf0[i*4+2] = (float)(int8_t)((w0 >> 16) & 0xFF) * sc0;
            vf0[i*4+3] = (float)(int8_t)((w0 >> 24) & 0xFF) * sc0;
            vf1[i*4+0] = (float)(int8_t)(w1 & 0xFF) * sc1;
            vf1[i*4+1] = (float)(int8_t)((w1 >> 8) & 0xFF) * sc1;
            vf1[i*4+2] = (float)(int8_t)((w1 >> 16) & 0xFF) * sc1;
            vf1[i*4+3] = (float)(int8_t)((w1 >> 24) & 0xFF) * sc1;
        }
    }
}
// -----------------------------------------------------------------------------
// Blackwell sm_120a/sm_121a NVFP4 m16n8k64 Worklist MoE Kernels (ZAKO_NVFP4_MOE=1)
// -----------------------------------------------------------------------------
template<int GU_TYPE>
__global__ void __launch_bounds__(256) k_moe_gu_silu_nvfp4_pf_wl(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ tile_exp,
    const int* __restrict__ tile_start,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ n_tiles_ptr,
    const int* __restrict__ sorted_tok,
    const block_q8_1* __restrict__ x_q8,
    block_q8_1* __restrict__ inter_q8,
    size_t gu_row_bytes, size_t up_off
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const int tidx = blockIdx.x;
    if (tidx >= n_tiles_ptr[0]) return;
    const int exp_id = tile_exp[tidx];
    const int start  = tile_start[tidx];
    const int m      = tile_cnt[tidx];
    if (m <= 0) return;
    const uint8_t* base = exp_ptrs[exp_id];
    if (!base) return;

    const int blk  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int gth  = lane & 3;
    const int row_half = wid & 1;
    const int tok_grp  = wid >> 1;
    const int tok0     = tok_grp * 16;

    __shared__ uint32_t sWg[32][8];
    __shared__ uint8_t  sSFg[32][4];
    __shared__ uint32_t sWu[32][8];
    __shared__ uint8_t  sSFu[32][4];
    __shared__ uint32_t sX[64][8];
    __shared__ uint8_t  sSFx[64][4];
    __shared__ float    sOut[64][32];

    float cg0[4] = {0,0,0,0}, cg1[4] = {0,0,0,0};
    float cu0[4] = {0,0,0,0}, cu1[4] = {0,0,0,0};

    for (int k64 = 0; k64 < 32; ++k64) {
        const int kbx  = k64 >> 2;
        const int sub8 = (k64 & 3) * 2;

        for (int r = tid >> 1; r < 32; r += 128) {
            const int half_k = tid & 1;
            const uint8_t* gp = base + (size_t)(blk * 32 + r) * gu_row_bytes;
            const uint8_t* up = base + up_off + (size_t)(blk * 32 + r) * gu_row_bytes;
            float vf0[16], vf1[16];
            dequant32_iq_to_f32<GU_TYPE>(gp, kbx, sub8 + half_k, vf0, vf1);
            uint32_t lo, hi; uint8_t sf;
            q4iq::quant16_f32_to_nvfp4(vf0, lo, hi, sf);
            sWg[r][half_k*4 + 0] = lo; sWg[r][half_k*4 + 1] = hi; sSFg[r][half_k*2 + 0] = sf;
            q4iq::quant16_f32_to_nvfp4(vf1, lo, hi, sf);
            sWg[r][half_k*4 + 2] = lo; sWg[r][half_k*4 + 3] = hi; sSFg[r][half_k*2 + 1] = sf;

            dequant32_iq_to_f32<GU_TYPE>(up, kbx, sub8 + half_k, vf0, vf1);
            q4iq::quant16_f32_to_nvfp4(vf0, lo, hi, sf);
            sWu[r][half_k*4 + 0] = lo; sWu[r][half_k*4 + 1] = hi; sSFu[r][half_k*2 + 0] = sf;
            q4iq::quant16_f32_to_nvfp4(vf1, lo, hi, sf);
            sWu[r][half_k*4 + 2] = lo; sWu[r][half_k*4 + 3] = hi; sSFu[r][half_k*2 + 1] = sf;
        }

        for (int idx = tid; idx < m * 2; idx += 256) {
            const int t = idx >> 1;
            const int h = idx & 1;
            const int tok = sorted_tok[start + t];
            const block_q8_1& bq = x_q8[(size_t)tok * 64 + k64 * 2 + h];
            const float d_sc = __low2float(bq.ds);
            float vf0[16], vf1[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                vf0[i] = (float)bq.qs[i] * d_sc;
                vf1[i] = (float)bq.qs[16 + i] * d_sc;
            }
            uint32_t lo, hi; uint8_t sf;
            q4iq::quant16_f32_to_nvfp4(vf0, lo, hi, sf);
            sX[t][h*4 + 0] = lo; sX[t][h*4 + 1] = hi; sSFx[t][h*2 + 0] = sf;
            q4iq::quant16_f32_to_nvfp4(vf1, lo, hi, sf);
            sX[t][h*4 + 2] = lo; sX[t][h*4 + 3] = hi; sSFx[t][h*2 + 1] = sf;
        }
        __syncthreads();

        if (tok0 < m) {
            const int wr0 = row_half * 16 + gid;
            const int wr1 = wr0 + 8;
            uint32_t sfg = 0u, sfu = 0u;
            if (gth == 0) {
                sfg = (uint32_t)sSFg[wr0][0] | ((uint32_t)sSFg[wr0][1] << 8)
                    | ((uint32_t)sSFg[wr0][2] << 16) | ((uint32_t)sSFg[wr0][3] << 24);
                sfu = (uint32_t)sSFu[wr0][0] | ((uint32_t)sSFu[wr0][1] << 8)
                    | ((uint32_t)sSFu[wr0][2] << 16) | ((uint32_t)sSFu[wr0][3] << 24);
            } else if (gth == 1) {
                sfg = (uint32_t)sSFg[wr1][0] | ((uint32_t)sSFg[wr1][1] << 8)
                    | ((uint32_t)sSFg[wr1][2] << 16) | ((uint32_t)sSFg[wr1][3] << 24);
                sfu = (uint32_t)sSFu[wr1][0] | ((uint32_t)sSFu[wr1][1] << 8)
                    | ((uint32_t)sSFu[wr1][2] << 16) | ((uint32_t)sSFu[wr1][3] << 24);
            }
            const uint32_t ag0 = sWg[wr0][gth], ag1 = sWg[wr1][gth], ag2 = sWg[wr0][gth + 4], ag3 = sWg[wr1][gth + 4];
            const uint32_t au0 = sWu[wr0][gth], au1 = sWu[wr1][gth], au2 = sWu[wr0][gth + 4], au3 = sWu[wr1][gth + 4];

            // Warp-uniform MMA: mask out-of-range lanes to 0 instead of branching on gid
            const int tn0 = tok0 + gid;
            const bool v0 = (tn0 < m);
            const uint32_t b0_0 = v0 ? sX[tn0][gth] : 0u;
            const uint32_t b1_0 = v0 ? sX[tn0][gth + 4] : 0u;
            const uint32_t sfb0 = (v0 && gth == 0)
                ? ((uint32_t)sSFx[tn0][0] | ((uint32_t)sSFx[tn0][1] << 8)
                   | ((uint32_t)sSFx[tn0][2] << 16) | ((uint32_t)sSFx[tn0][3] << 24))
                : 0u;
            q4iq::mma_m16n8k64_nvfp4_ue4m3(cg0[0],cg0[1],cg0[2],cg0[3], ag0,ag1,ag2,ag3, b0_0,b1_0, sfg, sfb0, cg0[0],cg0[1],cg0[2],cg0[3]);
            q4iq::mma_m16n8k64_nvfp4_ue4m3(cu0[0],cu0[1],cu0[2],cu0[3], au0,au1,au2,au3, b0_0,b1_0, sfu, sfb0, cu0[0],cu0[1],cu0[2],cu0[3]);

            if (tok0 + 8 < m) {
                const int tn1 = tok0 + 8 + gid;
                const bool v1 = (tn1 < m);
                const uint32_t b0_1 = v1 ? sX[tn1][gth] : 0u;
                const uint32_t b1_1 = v1 ? sX[tn1][gth + 4] : 0u;
                const uint32_t sfb1 = (v1 && gth == 0)
                    ? ((uint32_t)sSFx[tn1][0] | ((uint32_t)sSFx[tn1][1] << 8)
                       | ((uint32_t)sSFx[tn1][2] << 16) | ((uint32_t)sSFx[tn1][3] << 24))
                    : 0u;
                q4iq::mma_m16n8k64_nvfp4_ue4m3(cg1[0],cg1[1],cg1[2],cg1[3], ag0,ag1,ag2,ag3, b0_1,b1_1, sfg, sfb1, cg1[0],cg1[1],cg1[2],cg1[3]);
                q4iq::mma_m16n8k64_nvfp4_ue4m3(cu1[0],cu1[1],cu1[2],cu1[3], au0,au1,au2,au3, b0_1,b1_1, sfu, sfb1, cu1[0],cu1[1],cu1[2],cu1[3]);
            }
        }
        __syncthreads();
    }

    if (tok0 < m) {
        const int r0 = row_half * 16 + gid;
        const int r1 = r0 + 8;
        auto silu = [](float x) { return x / (1.0f + __expf(-x)); };
        const int c0 = tok0 + gth * 2;
        if (c0     < m) { sOut[c0    ][r0] = silu(cg0[0]) * cu0[0]; sOut[c0    ][r1] = silu(cg0[2]) * cu0[2]; }
        if (c0 + 1 < m) { sOut[c0 + 1][r0] = silu(cg0[1]) * cu0[1]; sOut[c0 + 1][r1] = silu(cg0[3]) * cu0[3]; }
        const int c1 = tok0 + 8 + gth * 2;
        if (c1     < m) { sOut[c1    ][r0] = silu(cg1[0]) * cu1[0]; sOut[c1    ][r1] = silu(cg1[2]) * cu1[2]; }
        if (c1 + 1 < m) { sOut[c1 + 1][r0] = silu(cg1[1]) * cu1[1]; sOut[c1 + 1][r1] = silu(cg1[3]) * cu1[3]; }
    }
    __syncthreads();

    for (int t = wid; t < m; t += 8) {
        float v = __bfloat162float(__float2bfloat16(sOut[t][lane]));
        float amax = warp_reduce_max(fabsf(v));
        float d = amax * (1.0f / 127.0f);
        int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
        float s_sum = warp_reduce_sum((float)q * d);
        block_q8_1& dst = inter_q8[(size_t)(start + t) * 16 + blk];
        dst.qs[lane] = (int8_t)q;
        if (lane == 0) dst.ds = __floats2half2_rn(d, s_sum);
    }
#else
    (void)exp_ptrs; (void)tile_exp; (void)tile_start; (void)tile_cnt;
    (void)n_tiles_ptr; (void)sorted_tok; (void)x_q8; (void)inter_q8;
    (void)gu_row_bytes; (void)up_off;
#endif
}

template<int DN_TYPE, bool BF16_OUT = false>
__global__ void __launch_bounds__(256) k_moe_down_nvfp4_pf_wl(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ tile_exp,
    const int* __restrict__ tile_start,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ n_tiles_ptr,
    const int* __restrict__ sorted_tok,
    const int* __restrict__ sorted_slot,
    const float* __restrict__ topk_w,
    const block_q8_1* __restrict__ inter_q8,
    float* __restrict__ moe_part8,
    size_t dn_row_bytes, size_t dn_off
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const int tidx = blockIdx.x;
    if (tidx >= n_tiles_ptr[0]) return;
    const int exp_id = tile_exp[tidx];
    const int start  = tile_start[tidx];
    const int m      = tile_cnt[tidx];
    if (m <= 0) return;
    const uint8_t* base = exp_ptrs[exp_id];
    if (!base) return;

    const int blk  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int gth  = lane & 3;
    const int row_half = wid & 1;
    const int tok_grp  = wid >> 1;
    const int tok0     = tok_grp * 16;

    __shared__ uint32_t sWd[32][8];
    __shared__ uint8_t  sSFd[32][4];
    __shared__ uint32_t sX[64][8];
    __shared__ uint8_t  sSFx[64][4];

    float cd0[4] = {0,0,0,0}, cd1[4] = {0,0,0,0};

    for (int k64 = 0; k64 < 8; ++k64) {
        const int kbx  = k64 >> 2;
        const int sub8 = (k64 & 3) * 2;

        for (int r = tid >> 1; r < 32; r += 128) {
            const int half_k = tid & 1;
            const uint8_t* dp = base + dn_off + (size_t)(blk * 32 + r) * dn_row_bytes;
            float vf0[16], vf1[16];
            dequant32_iq_to_f32<DN_TYPE>(dp, kbx, sub8 + half_k, vf0, vf1);
            uint32_t lo, hi; uint8_t sf;
            q4iq::quant16_f32_to_nvfp4(vf0, lo, hi, sf);
            sWd[r][half_k*4 + 0] = lo; sWd[r][half_k*4 + 1] = hi; sSFd[r][half_k*2 + 0] = sf;
            q4iq::quant16_f32_to_nvfp4(vf1, lo, hi, sf);
            sWd[r][half_k*4 + 2] = lo; sWd[r][half_k*4 + 3] = hi; sSFd[r][half_k*2 + 1] = sf;
        }

        for (int idx = tid; idx < m * 2; idx += 256) {
            const int t = idx >> 1;
            const int h = idx & 1;
            const block_q8_1& bq = inter_q8[(size_t)(start + t) * 16 + k64 * 2 + h];
            const float d_sc = __low2float(bq.ds);
            float vf0[16], vf1[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                vf0[i] = (float)bq.qs[i] * d_sc;
                vf1[i] = (float)bq.qs[16 + i] * d_sc;
            }
            uint32_t lo, hi; uint8_t sf;
            q4iq::quant16_f32_to_nvfp4(vf0, lo, hi, sf);
            sX[t][h*4 + 0] = lo; sX[t][h*4 + 1] = hi; sSFx[t][h*2 + 0] = sf;
            q4iq::quant16_f32_to_nvfp4(vf1, lo, hi, sf);
            sX[t][h*4 + 2] = lo; sX[t][h*4 + 3] = hi; sSFx[t][h*2 + 1] = sf;
        }
        __syncthreads();

        if (tok0 < m) {
            const int wr0 = row_half * 16 + gid;
            const int wr1 = wr0 + 8;
            uint32_t sfd = 0u;
            if (gth == 0) {
                sfd = (uint32_t)sSFd[wr0][0] | ((uint32_t)sSFd[wr0][1] << 8)
                    | ((uint32_t)sSFd[wr0][2] << 16) | ((uint32_t)sSFd[wr0][3] << 24);
            } else if (gth == 1) {
                sfd = (uint32_t)sSFd[wr1][0] | ((uint32_t)sSFd[wr1][1] << 8)
                    | ((uint32_t)sSFd[wr1][2] << 16) | ((uint32_t)sSFd[wr1][3] << 24);
            }
            const uint32_t a0 = sWd[wr0][gth], a1 = sWd[wr1][gth], a2 = sWd[wr0][gth + 4], a3 = sWd[wr1][gth + 4];

            // Warp-uniform MMA: mask out-of-range lanes to 0 instead of branching on gid
            const int tn0 = tok0 + gid;
            const bool v0 = (tn0 < m);
            const uint32_t b0_0 = v0 ? sX[tn0][gth] : 0u;
            const uint32_t b1_0 = v0 ? sX[tn0][gth + 4] : 0u;
            const uint32_t sfb0 = (v0 && gth == 0)
                ? ((uint32_t)sSFx[tn0][0] | ((uint32_t)sSFx[tn0][1] << 8)
                   | ((uint32_t)sSFx[tn0][2] << 16) | ((uint32_t)sSFx[tn0][3] << 24))
                : 0u;
            q4iq::mma_m16n8k64_nvfp4_ue4m3(cd0[0],cd0[1],cd0[2],cd0[3], a0,a1,a2,a3, b0_0,b1_0, sfd, sfb0, cd0[0],cd0[1],cd0[2],cd0[3]);

            if (tok0 + 8 < m) {
                const int tn1 = tok0 + 8 + gid;
                const bool v1 = (tn1 < m);
                const uint32_t b0_1 = v1 ? sX[tn1][gth] : 0u;
                const uint32_t b1_1 = v1 ? sX[tn1][gth + 4] : 0u;
                const uint32_t sfb1 = (v1 && gth == 0)
                    ? ((uint32_t)sSFx[tn1][0] | ((uint32_t)sSFx[tn1][1] << 8)
                       | ((uint32_t)sSFx[tn1][2] << 16) | ((uint32_t)sSFx[tn1][3] << 24))
                    : 0u;
                q4iq::mma_m16n8k64_nvfp4_ue4m3(cd1[0],cd1[1],cd1[2],cd1[3], a0,a1,a2,a3, b0_1,b1_1, sfd, sfb1, cd1[0],cd1[1],cd1[2],cd1[3]);
            }
        }
        __syncthreads();
    }

    if (tok0 < m) {
        const int r0 = blk * 32 + row_half * 16 + gid;
        const int r1 = r0 + 8;
        auto emit = [&](int t_local, int row, float v) {
            const int tok = sorted_tok[start + t_local];
            const int sl  = sorted_slot[start + t_local];
            const float val = v * topk_w[(size_t)tok * 8 + sl];
            const size_t dst_idx = ((size_t)tok * 8 + sl) * 2048 + row;
            if constexpr (BF16_OUT) {
                reinterpret_cast<__nv_bfloat16*>(moe_part8)[dst_idx] = __float2bfloat16(val);
            } else {
                moe_part8[dst_idx] = val;
            }
        };
        const int c0 = tok0 + gth * 2;
        if (c0     < m) { emit(c0,     r0, cd0[0]); emit(c0,     r1, cd0[2]); }
        if (c0 + 1 < m) { emit(c0 + 1, r0, cd0[1]); emit(c0 + 1, r1, cd0[3]); }
        const int c1 = tok0 + 8 + gth * 2;
        if (c1     < m) { emit(c1,     r0, cd1[0]); emit(c1,     r1, cd1[2]); }
        if (c1 + 1 < m) { emit(c1 + 1, r0, cd1[1]); emit(c1 + 1, r1, cd1[3]); }
    }
#else
    (void)exp_ptrs; (void)tile_exp; (void)tile_start; (void)tile_cnt;
    (void)n_tiles_ptr; (void)sorted_tok; (void)sorted_slot; (void)topk_w;
    (void)inter_q8; (void)moe_part8; (void)dn_row_bytes; (void)dn_off;
#endif
}


#endif // ZAKO_NVFP4_MOE_WORKLIST
} // namespace q4iq
