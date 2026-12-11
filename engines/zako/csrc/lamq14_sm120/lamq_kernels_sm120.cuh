#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace lamq {

// ============================================================================
// 1. Native SM120 Fused Fast Walsh-Hadamard Transform (RHT_in / RHT_out)
//    Supports N in {256, 512, 1024, 2048, 4096, 8192} (all Qwen4 dims!).
//    1 block per row, 256 threads/block (8 warps):
//    - Stages 1..16 via warp __shfl_xor_sync (zero shared mem traffic!)
//    - Stages 32..N/2 via shared memory butterfly (single block sync per stage)
//    - RHT_in:  y = FWHT(x * s_in) / sqrt(N)
//    - RHT_out: y = FWHT(x) * s_out / sqrt(N)
// ============================================================================
template <int N, bool IS_OUT>
__global__ void fwht_rht_sm120_kernel(
    const float* __restrict__ x,      // [R, N]
    const int8_t* __restrict__ signs, // [N] (+1 / -1)
    float* __restrict__ y,            // [R, N]
    int rows
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    constexpr int THREADS = 256;
    constexpr int EPT = N / THREADS; // elements per thread: 1..32
    __shared__ float smem[N];

    const float* xr = x + (int64_t)row * N;
    float* yr = y + (int64_t)row * N;
    const float inv_sqrt = rsqrtf((float)N);

    // Load into smem (apply s_in if !IS_OUT)
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        int idx = threadIdx.x + i * THREADS;
        float v = xr[idx];
        if (!IS_OUT && signs != nullptr) v *= (float)signs[idx];
        smem[idx] = v;
    }
    __syncthreads();

    // First 5 stages (stride 1, 2, 4, 8, 16) in registers via warp shuffles!
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    constexpr int CHUNKS_PER_WARP = (N / 32) / 8; // N/256 chunks of 32 per warp
    #pragma unroll
    for (int c = 0; c < CHUNKS_PER_WARP; ++c) {
        int base = (warp + c * 8) * 32;
        float v = smem[base + lane];
        #pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
            float o = __shfl_xor_sync(0xffffffffu, v, s);
            v = (lane & s) ? (o - v) : (v + o);
        }
        smem[base + lane] = v;
    }
    __syncthreads();

    // Remaining stages: stride = 32, 64, ..., N/2
    for (int stride = 32; stride < N; stride <<= 1) {
        int step = stride << 1;
        for (int tid = threadIdx.x; tid < N / 2; tid += THREADS) {
            int grp = tid / stride;
            int off = tid % stride;
            int i0 = grp * step + off;
            int i1 = i0 + stride;
            float a = smem[i0];
            float b = smem[i1];
            smem[i0] = a + b;
            smem[i1] = a - b;
        }
        __syncthreads();
    }

    // Write output (apply s_out * inv_sqrt if IS_OUT, else inv_sqrt)
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        int idx = threadIdx.x + i * THREADS;
        float v = smem[idx] * inv_sqrt;
        if (IS_OUT && signs != nullptr) v *= (float)signs[idx];
        yr[idx] = v;
    }
}

inline void launch_fwht_rht_f32(
    const float* x, const int8_t* signs, float* y, int rows, int N, bool is_out, cudaStream_t stream
) {
    dim3 grid(rows), block(256);
    if (!is_out) {
        switch (N) {
            case 256:  fwht_rht_sm120_kernel<256,  false><<<grid, block, 0, stream>>>(x, signs, y, rows); break;
            case 512:  fwht_rht_sm120_kernel<512,  false><<<grid, block, 0, stream>>>(x, signs, y, rows); break;
            case 1024: fwht_rht_sm120_kernel<1024, false><<<grid, block, 0, stream>>>(x, signs, y, rows); break;
            case 2048: fwht_rht_sm120_kernel<2048, false><<<grid, block, 0, stream>>>(x, signs, y, rows); break;
            case 4096: fwht_rht_sm120_kernel<4096, false><<<grid, block, 0, stream>>>(x, signs, y, rows); break;
            case 8192: fwht_rht_sm120_kernel<8192, false><<<grid, block, 0, stream>>>(x, signs, y, rows); break;
        }
    } else {
        switch (N) {
            case 256:  fwht_rht_sm120_kernel<256,  true><<<grid, block, 0, stream>>>(x, signs, y, rows); break;
            case 512:  fwht_rht_sm120_kernel<512,  true><<<grid, block, 0, stream>>>(x, signs, y, rows); break;
            case 1024: fwht_rht_sm120_kernel<1024, true><<<grid, block, 0, stream>>>(x, signs, y, rows); break;
            case 2048: fwht_rht_sm120_kernel<2048, true><<<grid, block, 0, stream>>>(x, signs, y, rows); break;
            case 4096: fwht_rht_sm120_kernel<4096, true><<<grid, block, 0, stream>>>(x, signs, y, rows); break;
            case 8192: fwht_rht_sm120_kernel<8192, true><<<grid, block, 0, stream>>>(x, signs, y, rows); break;
        }
    }
}

// ============================================================================
// 2. Native SM120 RTR3 / RTR4 Trellis GEMV (Single-Matrix or MoE Top-K)
//    - Preloads the 16 KB LUT (float[4096]) into SM120 shared memory!
//    - Uses hardware __funnelshift_r for single-cycle 12-bit state extraction!
//    - 1 warp (32 threads) per output row, 4 warps (128 threads) per block!
//    - Works identically on GDDR7 VRAM and Pinned Host UVA pointers!
// ============================================================================
template <int BITS> // BITS = 3 (rtr3) or 4 (rtr4)
__global__ void lamq_rtr_gemv_sm120_kernel(
    const float* __restrict__ x_rot,    // [N] already RHT_in'd
    const uint32_t* __restrict__ codes, // [M, wpr] (VRAM or pinned UVA)
    const __half* __restrict__ scales,  // [M]
    const float* __restrict__ lut,      // [4096]
    float* __restrict__ y,              // [M]
    int M, int N
) {
    __shared__ float s_lut[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        s_lut[i] = lut[i];
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= M) return;

    int wpr = (N * BITS) >> 5;
    const uint32_t* crow = codes + (int64_t)row * wpr;

    float acc = 0.0f;
    // Process columns in reverse/forward — each thread handles lane, lane+32, ...
    for (int col = lane; col < N; col += 32) {
        int bp = (N - 1 - col) * BITS;
        int wi = bp >> 5;
        int off = bp & 31;
        uint32_t w0 = crow[wi];
        uint32_t w1 = (wi + 1 < wpr) ? crow[wi + 1] : 0u;
        uint32_t state = __funnelshift_r(w0, w1, off) & 0xFFFu;
        acc = fmaf(s_lut[state], x_rot[col], acc);
    }

    // Warp reduction
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, s);
    }
    if (lane == 0) {
        y[row] = acc * __half2float(scales[row]);
    }
}

// ============================================================================
// 3. Native SM120 Hybrid MoE Top-K RTR3/RTR4 GEMV (K=8 active experts in 1 launch!)
//    - Grid: (ceil(M / 4), K)
//    - Dispatches each expert e = expert_ids[k] via slab_of[e] & loc_of[e]
//      across up to 4 slabs (rtr3_vram, rtr3_uva, rtr4_vram, rtr4_uva)!
//    - Loads ONLY the needed 16 KB LUT (rtr3 or rtr4) into shared memory per block!
//    - ZERO PyTorch, ZERO Python, ZERO CPU sync, 100% CUDA-Graph safe!
// ============================================================================
struct HybridMoESlabDesc {
    const uint32_t* codes[4]; // up to 4 slabs
    const __half* scales[4];
    const float* luts[4];
    int bits[4];              // 3 or 4
};

__global__ void lamq_moe_rtr_topk_sm120_kernel(
    const float* __restrict__ x_rot,      // [N] (GU shared x_rot) OR [K, N] (DN per-expert x_rot)
    const int32_t* __restrict__ eids,     // [K]
    const int32_t* __restrict__ slab_of,  // [256]
    const int32_t* __restrict__ loc_of,   // [256]
    HybridMoESlabDesc desc,
    float* __restrict__ y,                // [K, M]
    int M, int N, int K, bool per_expert_x
) {
    int k = blockIdx.y;
    if (k >= K) return;
    int e = eids[k];
    int si = slab_of[e];
    int loc = loc_of[e];
    int bits = desc.bits[si];

    // 256 threads (8 warps), 32 rows/block (4 rows per warp) -> 8x fewer 16 KB LUT loads!
    // Also cache xr[N] (<= 8 KB for N<=2048) in shared memory!
    __shared__ float s_lut[4096];
    __shared__ float s_x[2048];
    const float* lut = desc.luts[si];
    const float* xr_g = per_expert_x ? (x_rot + (int64_t)k * N) : x_rot;

    #pragma unroll
    for (int i = threadIdx.x; i < 4096; i += 256) {
        s_lut[i] = lut[i];
    }
    if (N <= 2048) {
        for (int i = threadIdx.x; i < N; i += 256) {
            s_x[i] = xr_g[i];
        }
    }
    __syncthreads();

    const float* xr = (N <= 2048) ? s_x : xr_g;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wpr = (N * bits) >> 5;
    int row_base = blockIdx.x * 32 + warp * 4;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = row_base + r;
        if (row >= M) break;
        const uint32_t* crow = desc.codes[si] + ((int64_t)loc * M + row) * wpr;
        const __half sc = desc.scales[si][(int64_t)loc * M + row];
        float acc = 0.0f;
        if (bits == 3) {
            for (int col = lane; col < N; col += 32) {
                int bp = (N - 1 - col) * 3;
                int wi = bp >> 5;
                int off = bp & 31;
                uint32_t w0 = crow[wi];
                uint32_t w1 = (wi + 1 < wpr) ? crow[wi + 1] : 0u;
                uint32_t state = __funnelshift_r(w0, w1, off) & 0xFFFu;
                acc = fmaf(s_lut[state], xr[col], acc);
            }
        } else {
            for (int col = lane; col < N; col += 32) {
                int bp = (N - 1 - col) * 4;
                int wi = bp >> 5;
                int off = bp & 31;
                uint32_t w0 = crow[wi];
                uint32_t w1 = (wi + 1 < wpr) ? crow[wi + 1] : 0u;
                uint32_t state = __funnelshift_r(w0, w1, off) & 0xFFFu;
                acc = fmaf(s_lut[state], xr[col], acc);
            }
        }
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, s);
        }
        if (lane == 0) {
            y[(int64_t)k * M + row] = acc * __half2float(sc);
        }
    }
}

// ============================================================================
// 4. Native SM120 Lloyd-Max Dense GEMV (lm8, lm6, lm5, lm4)
//    - 4 warps (128 threads) per block, 1 warp per output row
//    - Preloads LUT (16..256 floats) into shared memory
//    - Vectorized uchar4 loads for lm8!
// ============================================================================
__global__ void lamq_lm8_gemv_sm120_kernel(
    const float* __restrict__ x_rot,   // [N]
    const uint8_t* __restrict__ codes, // [M, N]
    const __half* __restrict__ scales, // [M]
    const float* __restrict__ lut,     // [256]
    float* __restrict__ y,             // [M]
    int M, int N
) {
    __shared__ float s_lut[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) s_lut[i] = lut[i];
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= M) return;

    const uchar4* crow4 = reinterpret_cast<const uchar4*>(codes + (int64_t)row * N);
    const float4* xr4 = reinterpret_cast<const float4*>(x_rot);
    int n4 = N >> 2;
    float acc = 0.0f;
    for (int i = lane; i < n4; i += 32) {
        uchar4 c = crow4[i];
        float4 xv = xr4[i];
        acc = fmaf(s_lut[c.x], xv.x, acc);
        acc = fmaf(s_lut[c.y], xv.y, acc);
        acc = fmaf(s_lut[c.z], xv.z, acc);
        acc = fmaf(s_lut[c.w], xv.w, acc);
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (lane == 0) y[row] = acc * __half2float(scales[row]);
}

__global__ void lamq_lm5_gemv_sm120_kernel(
    const float* __restrict__ x_rot,    // [N]
    const uint32_t* __restrict__ codes, // [M, (N*5)/32]
    const __half* __restrict__ scales,  // [M]
    const float* __restrict__ lut,      // [32]
    float* __restrict__ y,              // [M]
    int M, int N
) {
    __shared__ float s_lut[32];
    if (threadIdx.x < 32) s_lut[threadIdx.x] = lut[threadIdx.x];
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= M) return;

    int wpr = (N * 5) >> 5;
    const uint32_t* crow = codes + (int64_t)row * wpr;
    float acc = 0.0f;
    for (int col = lane; col < N; col += 32) {
        int bp = col * 5;
        int wi = bp >> 5;
        int off = bp & 31;
        uint32_t w0 = crow[wi];
        uint32_t w1 = (wi + 1 < wpr) ? crow[wi + 1] : 0u;
        uint32_t idx = __funnelshift_r(w0, w1, off) & 31u;
        acc = fmaf(s_lut[idx], x_rot[col], acc);
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (lane == 0) y[row] = acc * __half2float(scales[row]);
}

__global__ void lamq_lm6_gemv_sm120_kernel(
    const float* __restrict__ x_rot,   // [N]
    const uint8_t* __restrict__ codes, // [M, (N*3)/4]
    const __half* __restrict__ scales, // [M]
    const float* __restrict__ lut,     // [64]
    float* __restrict__ y,             // [M]
    int M, int N
) {
    __shared__ float s_lut[64];
    if (threadIdx.x < 64) s_lut[threadIdx.x] = lut[threadIdx.x];
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= M) return;

    int bpr = (N * 3) >> 2;
    const uint8_t* crow = codes + (int64_t)row * bpr;
    const float4* xr4 = reinterpret_cast<const float4*>(x_rot);
    int n4 = N >> 2;
    float acc = 0.0f;
    for (int i = lane; i < n4; i += 32) {
        const uint8_t* p = crow + i * 3;
        uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
        float4 xv = xr4[i];
        acc = fmaf(s_lut[v & 63u], xv.x, acc);
        acc = fmaf(s_lut[(v >> 6) & 63u], xv.y, acc);
        acc = fmaf(s_lut[(v >> 12) & 63u], xv.z, acc);
        acc = fmaf(s_lut[(v >> 18) & 63u], xv.w, acc);
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (lane == 0) y[row] = acc * __half2float(scales[row]);
}

__global__ void lamq_lm4_gemv_sm120_kernel(
    const float* __restrict__ x_rot,   // [N]
    const uint8_t* __restrict__ codes, // [M, N/2]
    const __half* __restrict__ scales, // [M]
    const float* __restrict__ lut,     // [16]
    float* __restrict__ y,             // [M]
    int M, int N
) {
    __shared__ float s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = lut[threadIdx.x];
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= M) return;

    const uint8_t* crow = codes + (int64_t)row * (N >> 1);
    const float2* xr2 = reinterpret_cast<const float2*>(x_rot);
    int n2 = N >> 1;
    float acc = 0.0f;
    for (int i = lane; i < n2; i += 32) {
        uint8_t b = crow[i];
        float2 xv = xr2[i];
        acc = fmaf(s_lut[b & 15u], xv.x, acc);
        acc = fmaf(s_lut[(b >> 4) & 15u], xv.y, acc);
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (lane == 0) y[row] = acc * __half2float(scales[row]);
}

} // namespace lamq
