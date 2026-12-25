#pragma once
// Native Blackwell CUDA Vision Encoder for Muse Glimmer 1.5 (.glvis, BF16)
// Matches HuggingFace transformers `MuseGlimmerVisionModel` + `MuseGlimmerVisionAdapter`
// + `vision_projection` + weightless `perception_emb_norm` verbatim.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

#include "../gemma4/gemma4_format.hpp"
#include "../include/parallel_slab_loader.hpp"

namespace glimmer {

struct GlimmerVisionLayer {
    const __nv_bfloat16* norm1_w = nullptr;
    const __nv_bfloat16* norm1_b = nullptr;
    const __nv_bfloat16* norm2_w = nullptr;
    const __nv_bfloat16* norm2_b = nullptr;
    const __nv_bfloat16* q_w     = nullptr;
    const __nv_bfloat16* q_b     = nullptr;
    const __nv_bfloat16* k_w     = nullptr;
    const __nv_bfloat16* k_b     = nullptr;
    const __nv_bfloat16* v_w     = nullptr;
    const __nv_bfloat16* v_b     = nullptr;
    const __nv_bfloat16* proj_w  = nullptr;
    const __nv_bfloat16* proj_b  = nullptr;
    const __nv_bfloat16* fc1_w   = nullptr;
    const __nv_bfloat16* fc1_b   = nullptr;
    const __nv_bfloat16* fc2_w   = nullptr;
    const __nv_bfloat16* fc2_b   = nullptr;
};

struct ZkviImageDesc {
    uint32_t grid_h;
    uint32_t grid_w;
    uint32_t n_patches;
    uint32_t n_soft_tokens;
};

struct ZkviPayload {
    uint32_t patch_dim = 0;
    uint32_t flags     = 0;
    std::vector<ZkviImageDesc> grids;
    std::vector<__nv_bfloat16> patches_bf16;
};

inline bool read_zkvi_shm(const std::string& shm_name, ZkviPayload& out) {
    if (shm_name.empty() || shm_name.find('/') != std::string::npos ||
        shm_name.find("..") != std::string::npos ||
        shm_name.rfind("zako_vis_", 0) != 0) {
        return false;
    }
    std::string full_path = "/dev/shm/" + shm_name;
    int fd = ::open(full_path.c_str(), O_RDONLY | O_NOFOLLOW);
    if (fd < 0) return false;

    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 24) {
        ::close(fd);
        return false;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(st.st_size));
    size_t off = 0;
    while (off < buf.size()) {
        ssize_t n = ::read(fd, buf.data() + off, buf.size() - off);
        if (n <= 0) { ::close(fd); return false; }
        off += static_cast<size_t>(n);
    }
    ::close(fd);

    if (std::memcmp(buf.data(), "ZKVI", 4) != 0) return false;
    auto u32 = [&](size_t p) -> uint32_t {
        uint32_t v = 0;
        std::memcpy(&v, buf.data() + p, 4);
        return v;
    };
    uint32_t version       = u32(4);
    uint32_t n_images      = u32(8);
    uint32_t total_patches = u32(12);
    uint32_t patch_dim     = u32(16);
    uint32_t flags         = u32(20);
    if (version != 1 || n_images == 0 || patch_dim == 0) return false;

    size_t grid_off   = 24;
    size_t coords_off = grid_off + static_cast<size_t>(n_images) * 16;
    size_t patch_off  = coords_off + static_cast<size_t>(total_patches) * 8;
    size_t elem_bytes = (flags == 1) ? 2 : 4;
    size_t need       = patch_off + static_cast<size_t>(total_patches) * patch_dim * elem_bytes;
    if (buf.size() < need) return false;

    out.patch_dim = patch_dim;
    out.flags     = flags;
    out.grids.resize(n_images);
    for (uint32_t i = 0; i < n_images; ++i) {
        size_t p = grid_off + static_cast<size_t>(i) * 16;
        out.grids[i].grid_h        = u32(p + 0);
        out.grids[i].grid_w        = u32(p + 4);
        out.grids[i].n_patches     = u32(p + 8);
        out.grids[i].n_soft_tokens = u32(p + 12);
    }
    size_t n_elems = static_cast<size_t>(total_patches) * patch_dim;
    out.patches_bf16.resize(n_elems);
    if (flags == 1) {
        std::memcpy(out.patches_bf16.data(), buf.data() + patch_off, n_elems * 2);
    } else {
        const float* fp = reinterpret_cast<const float*>(buf.data() + patch_off);
        for (size_t i = 0; i < n_elems; ++i) {
            out.patches_bf16[i] = __float2bfloat16_rn(fp[i]);
        }
    }
    return true;
}

// ============================================================================
// Vision CUDA Kernels
// ============================================================================

__global__ void glimmer_vis_add_pos_emb_kernel(
    __nv_bfloat16*       __restrict__ x,          // [N, 1536]
    const __nv_bfloat16* __restrict__ pos_table,  // [32*32, 1536]
    int H_p, int W_p, int G, int D)
{
    int idx = blockIdx.x;
    int N = H_p * W_p;
    if (idx >= N) return;
    int h = idx / W_p;
    int w = idx % W_p;

    // Bilinear grid_sample(align_corners=False, padding_mode="zeros") with (w, h) swap
    float fy = (static_cast<float>(w) + 0.5f) * static_cast<float>(G) / static_cast<float>(W_p) - 0.5f;
    float fx = (static_cast<float>(h) + 0.5f) * static_cast<float>(G) / static_cast<float>(H_p) - 0.5f;
    int y0 = static_cast<int>(floorf(fy));
    int x0 = static_cast<int>(floorf(fx));
    int y1 = y0 + 1;
    int x1 = x0 + 1;
    float wy1 = fy - static_cast<float>(y0);
    float wx1 = fx - static_cast<float>(x0);
    float wy0 = 1.0f - wy1;
    float wx0 = 1.0f - wx1;

    float w00 = wy0 * wx0;
    float w01 = wy0 * wx1;
    float w10 = wy1 * wx0;
    float w11 = wy1 * wx1;

    auto sample = [&](int r, int c, int d) -> float {
        if (r < 0 || r >= G || c < 0 || c >= G) return 0.0f;
        return __bfloat162float(pos_table[(static_cast<int64_t>(r) * G + c) * D + d]);
    };

    __nv_bfloat16* row = x + static_cast<int64_t>(idx) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float pe = w00 * sample(y0, x0, d) +
                   w01 * sample(y0, x1, d) +
                   w10 * sample(y1, x0, d) +
                   w11 * sample(y1, x1, d);
        row[d] = __float2bfloat16_rn(__bfloat162float(row[d]) + pe);
    }
}

__global__ void glimmer_vis_layernorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16*       __restrict__ y,
    int N, int D, float eps)
{
    int row = blockIdx.x;
    if (row >= N) return;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(row) * D;
    __nv_bfloat16* yr       = y + static_cast<int64_t>(row) * D;

    float sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) sum += __bfloat162float(xr[d]);
    __shared__ float s_buf[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    if (lane == 0) s_buf[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_buf[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) s_buf[0] = v / static_cast<float>(D);
    }
    __syncthreads();
    float mean = s_buf[0];

    float var = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float diff = __bfloat162float(xr[d]) - mean;
        var += diff * diff;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(0xffffffffu, var, off);
    if (lane == 0) s_buf[warp] = var;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_buf[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) s_buf[0] = rsqrtf(v / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float inv_std = s_buf[0];

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = (__bfloat162float(xr[d]) - mean) * inv_std;
        v = v * __bfloat162float(w[d]) + __bfloat162float(b[d]);
        yr[d] = __float2bfloat16_rn(v);
    }
}

__global__ void glimmer_vis_permute_rows_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16*       __restrict__ dst,
    const int*           __restrict__ idx,
    int N, int D)
{
    int r = blockIdx.x;
    if (r >= N) return;
    int sr = idx[r];
    const __nv_bfloat16* srow = src + static_cast<int64_t>(sr) * D;
    __nv_bfloat16* drow       = dst + static_cast<int64_t>(r) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) drow[d] = srow[d];
}

__global__ void glimmer_vis_add_bias_kernel(
    __nv_bfloat16*       __restrict__ y,
    const __nv_bfloat16* __restrict__ bias,
    int N, int D)
{
    int64_t total = static_cast<int64_t>(N) * D;
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) {
        y[i] = __float2bfloat16_rn(__bfloat162float(y[i]) + __bfloat162float(bias[i % D]));
    }
}

__global__ void glimmer_vis_add_bias_gelu_kernel(
    __nv_bfloat16*       __restrict__ y,
    const __nv_bfloat16* __restrict__ bias, // nullable
    int N, int D)
{
    int64_t total = static_cast<int64_t>(N) * D;
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) {
        float v = __bfloat162float(y[i]);
        if (bias) v += __bfloat162float(bias[i % D]);
        float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
        y[i] = __float2bfloat16_rn(g);
    }
}

__global__ void glimmer_vis_add_residual_bias_kernel(
    __nv_bfloat16*       __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ bias,
    int N, int D)
{
    int64_t total = static_cast<int64_t>(N) * D;
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) {
        float v = __bfloat162float(x[i]) + __bfloat162float(delta[i]) + __bfloat162float(bias[i % D]);
        x[i] = __float2bfloat16_rn(v);
    }
}

// Axial 2D RoPE for MuseGlimmerVisionAttention (head_dim=96, spatial_dim=48, 24 freqs per axis)
// pos_wh: [N, 2] where pos_wh[2*i] = w+1, pos_wh[2*i+1] = h+1
__global__ void glimmer_vis_rope2d_kernel(
    __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ K,
    const int*     __restrict__ pos_wh,
    int N, int n_heads, int head_dim, float theta)
{
    int h = blockIdx.x;
    int n = blockIdx.y;
    if (h >= n_heads || n >= N) return;
    int tid = threadIdx.x; // 0..47 (head_dim/2)
    int half_d = head_dim >> 1; // 48
    int qtr_d  = head_dim >> 2; // 24
    if (tid >= half_d) return;

    int coord = (tid < qtr_d) ? pos_wh[2 * n + 0] : pos_wh[2 * n + 1];
    int k_idx = (tid < qtr_d) ? tid : (tid - qtr_d);
    float inv_freq = powf(theta, -static_cast<float>(2 * k_idx) / static_cast<float>(half_d));
    float angle = static_cast<float>(coord) * inv_freq;
    float s, c;
    __sincosf(angle, &s, &c);

    int64_t base = (static_cast<int64_t>(n) * n_heads + h) * head_dim;
    float q0 = __bfloat162float(Q[base + tid]);
    float q1 = __bfloat162float(Q[base + tid + half_d]);
    Q[base + tid]          = __float2bfloat16_rn(q0 * c - q1 * s);
    Q[base + tid + half_d] = __float2bfloat16_rn(q1 * c + q0 * s);

    float k0 = __bfloat162float(K[base + tid]);
    float k1 = __bfloat162float(K[base + tid + half_d]);
    K[base + tid]          = __float2bfloat16_rn(k0 * c - k1 * s);
    K[base + tid + half_d] = __float2bfloat16_rn(k1 * c + k0 * s);
}

// Bidirectional SDPA over variable-length windows [cu_seqlens[w], cu_seqlens[w+1])
// Grid: (n_heads, N), Block: 96 (1 thread per head_dim element)
__global__ void glimmer_vis_sdpa_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16*       __restrict__ Out,
    const int*           __restrict__ token_win_start,
    const int*           __restrict__ token_win_end,
    int N, int n_heads, int head_dim, float scale)
{
    int h = blockIdx.x;
    int q_idx = blockIdx.y;
    if (h >= n_heads || q_idx >= N) return;
    int d = threadIdx.x; // 0..95
    if (d >= head_dim) return;

    int w_start = token_win_start[q_idx];
    int w_end   = token_win_end[q_idx];

    int64_t q_base = (static_cast<int64_t>(q_idx) * n_heads + h) * head_dim;
    float qv = __bfloat162float(Q[q_base + d]) * scale;

    __shared__ float s_part[3]; // 3 warps (96 threads)
    int lane = d & 31;
    int warp = d >> 5;

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (int k_idx = w_start; k_idx < w_end; ++k_idx) {
        int64_t k_base = (static_cast<int64_t>(k_idx) * n_heads + h) * head_dim;
        float prod = qv * __bfloat162float(K[k_base + d]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xffffffffu, prod, off);
        if (lane == 0) s_part[warp] = prod;
        __syncthreads();
        float dot = s_part[0] + s_part[1] + s_part[2];
        __syncthreads();

        float m_new = fmaxf(m, dot);
        float e_old = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        float e_cur = expf(dot - m_new);
        acc = acc * e_old + e_cur * __bfloat162float(V[k_base + d]);
        l   = l * e_old + e_cur;
        m   = m_new;
    }

    Out[q_base + d] = __float2bfloat16_rn((l > 0.0f) ? (acc / l) : 0.0f);
}

// Pixel shuffle 2x2 spatial merge with `.view(-1, 4, 1536).permute(0, 2, 1).reshape(-1, 6144)`!
__global__ void glimmer_vis_pixel_shuffle_kernel(
    const __nv_bfloat16* __restrict__ x,   // [H_p * W_p, 1536]
    __nv_bfloat16*       __restrict__ out, // [(H_p/2)*(W_p/2), 6144]
    int H_p, int W_p, int D)
{
    int mh = H_p / 2;
    int mw = W_p / 2;
    int blk = blockIdx.x;
    if (blk >= mh * mw) return;
    int bh = blk / mw;
    int bw = blk % mw;

    int p0 = (2 * bh + 0) * W_p + (2 * bw + 0);
    int p1 = (2 * bh + 0) * W_p + (2 * bw + 1);
    int p2 = (2 * bh + 1) * W_p + (2 * bw + 0);
    int p3 = (2 * bh + 1) * W_p + (2 * bw + 1);

    const __nv_bfloat16* r0 = x + static_cast<int64_t>(p0) * D;
    const __nv_bfloat16* r1 = x + static_cast<int64_t>(p1) * D;
    const __nv_bfloat16* r2 = x + static_cast<int64_t>(p2) * D;
    const __nv_bfloat16* r3 = x + static_cast<int64_t>(p3) * D;
    __nv_bfloat16* dst = out + static_cast<int64_t>(blk) * (D * 4);

    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        dst[c * 4 + 0] = r0[c];
        dst[c * 4 + 1] = r1[c];
        dst[c * 4 + 2] = r2[c];
        dst[c * 4 + 3] = r3[c];
    }
}

// Weightless FP32 RMSNorm (perception_emb_norm): BF16 [M, 6656] -> FP32 [M, 6656]
__global__ void glimmer_vis_perception_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    float*               __restrict__ y,
    int M, int D, float eps)
{
    int row = blockIdx.x;
    if (row >= M) return;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(row) * D;
    float* yr               = y + static_cast<int64_t>(row) * D;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(xr[d]);
        sq += v * v;
    }
    __shared__ float s_buf[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if (lane == 0) s_buf[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_buf[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) s_buf[0] = rsqrtf(v / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float inv_rms = s_buf[0];

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        yr[d] = __bfloat162float(xr[d]) * inv_rms;
    }
}

// ============================================================================
// GlimmerVisionEncoder
// ============================================================================

// 2x2 spatial average pool over [H_m, W_m, D] -> [H_m/2, W_m/2, D] for Muse Glimmer video_compression_ratio=4
__global__ void glimmer_vis_video_pool2x2_kernel(
    const float* __restrict__ src,
    float*       __restrict__ dst,
    int H_m, int W_m, int D)
{
    int out_idx = blockIdx.x;
    int W_o = W_m >> 1;
    int oy = out_idx / W_o;
    int ox = out_idx % W_o;
    int r00 = (2 * oy)     * W_m + (2 * ox);
    int r01 = (2 * oy)     * W_m + (2 * ox + 1);
    int r10 = (2 * oy + 1) * W_m + (2 * ox);
    int r11 = (2 * oy + 1) * W_m + (2 * ox + 1);
    const float* s00 = src + static_cast<int64_t>(r00) * D;
    const float* s01 = src + static_cast<int64_t>(r01) * D;
    const float* s10 = src + static_cast<int64_t>(r10) * D;
    const float* s11 = src + static_cast<int64_t>(r11) * D;
    float* out = dst + static_cast<int64_t>(out_idx) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        out[d] = 0.25f * (s00[d] + s01[d] + s10[d] + s11[d]);
    }
}

class GlimmerVisionEncoder {
public:
    static constexpr int kNumLayers  = 50;
    static constexpr int kDim        = 1536;
    static constexpr int kHeads      = 16;
    static constexpr int kHeadDim    = 96;
    static constexpr int kMlpDim     = 8960;
    static constexpr int kPatchDim   = 1176;
    static constexpr int kPosGrid    = 32;
    static constexpr int kWinPatches = 32;
    static constexpr int kMergedDim  = 6144;
    static constexpr int kProjDim    = 4096;
    static constexpr int kTextDim    = 6656;
    static constexpr float kEps      = 1e-5f;
    static constexpr float kRopeTheta = 10000.0f;

    bool loaded = false;
    std::vector<void*> gpu_allocs;

    const __nv_bfloat16* patch_emb_w = nullptr; // [1536, 1176]
    const __nv_bfloat16* pos_table   = nullptr; // [1024, 1536]
    const __nv_bfloat16* ln_pre_w    = nullptr;
    const __nv_bfloat16* ln_pre_b    = nullptr;
    const __nv_bfloat16* ln_post_w   = nullptr;
    const __nv_bfloat16* ln_post_b   = nullptr;
    GlimmerVisionLayer   layers[kNumLayers];
    const __nv_bfloat16* adapter_fc1_w = nullptr; // [4096, 6144]
    const __nv_bfloat16* adapter_fc2_w = nullptr; // [4096, 4096]
    const __nv_bfloat16* proj_w        = nullptr; // [6656, 4096]

    // Scratch buffers (allocated dynamically up to cap_patches)
    int cap_patches = 0;
    __nv_bfloat16* d_patches  = nullptr;
    __nv_bfloat16* d_x        = nullptr;
    __nv_bfloat16* d_x_win    = nullptr;
    __nv_bfloat16* d_norm     = nullptr;
    __nv_bfloat16* d_q        = nullptr;
    __nv_bfloat16* d_k        = nullptr;
    __nv_bfloat16* d_v        = nullptr;
    __nv_bfloat16* d_attn     = nullptr;
    __nv_bfloat16* d_proj     = nullptr;
    __nv_bfloat16* d_mlp      = nullptr;
    __nv_bfloat16* d_merged   = nullptr;
    __nv_bfloat16* d_ad1      = nullptr;
    __nv_bfloat16* d_ad2      = nullptr;
    __nv_bfloat16* d_out_bf16     = nullptr;
    float*         d_out_unpooled = nullptr;
    int*           d_win_idx  = nullptr;
    int*           d_rev_idx  = nullptr;
    int*           d_pos_wh   = nullptr;
    int*           d_w_start  = nullptr;
    int*           d_w_end    = nullptr;
    int*           d_f_start  = nullptr;
    int*           d_f_end    = nullptr;
    std::vector<void*> scratch_allocs;

    ~GlimmerVisionEncoder() {
        for (void* p : scratch_allocs) if (p) cudaFree(p);
        for (void* p : gpu_allocs) if (p) cudaFree(p);
    }

    uint8_t* d_weight_slab = nullptr;

    const __nv_bfloat16* upload_bf16(const gemma4::G4MmapFile& f, const std::string& name) {
        auto tv = f.find(name);
        if (!tv.data) {
            std::fprintf(stderr, "[glimmer-vision] Missing tensor: %s\n", name.c_str());
            std::exit(1);
        }
        if (d_weight_slab != nullptr) {
            return reinterpret_cast<const __nv_bfloat16*>(d_weight_slab + tv.rel_offset);
        }
        void* ptr = nullptr;
        cudaError_t e = cudaMalloc(&ptr, tv.nbytes);
        if (e != cudaSuccess) {
            std::fprintf(stderr, "[glimmer-vision] cudaMalloc(%s, %zu) failed: %s\n",
                         name.c_str(), tv.nbytes, cudaGetErrorString(e));
            std::exit(1);
        }
        e = cudaMemcpy(ptr, tv.data, tv.nbytes, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            cudaFree(ptr);
            std::fprintf(stderr, "[glimmer-vision] cudaMemcpy(%s, %zu) failed: %s\n",
                         name.c_str(), tv.nbytes, cudaGetErrorString(e));
            std::exit(1);
        }
        gpu_allocs.push_back(ptr);
        return static_cast<const __nv_bfloat16*>(ptr);
    }

    void load(const std::string& path) {
        gemma4::G4MmapFile f;
        std::string err;
        if (!f.open_file(path, &err)) {
            std::fprintf(stderr, "[glimmer-vision] Failed to open %s: %s\n", path.c_str(), err.c_str());
            std::exit(1);
        }
        const uint64_t payload_sz = f.payload_size();
        if (payload_sz > 0) {
            cudaError_t e = cudaMalloc(&d_weight_slab, payload_sz);
            if (e != cudaSuccess) {
                std::fprintf(stderr, "[glimmer-vision] cudaMalloc(slab, %llu) failed: %s\n",
                             static_cast<unsigned long long>(payload_sz), cudaGetErrorString(e));
                std::exit(1);
            }
            gpu_allocs.push_back(d_weight_slab);
            if (!zako_io::stream_file_to_gpu(f.fd(), f.header().data_start, payload_sz,
                                             d_weight_slab, "glimmer-vision")) {
                std::exit(1);
            }
        }
        patch_emb_w   = upload_bf16(f, "model.vision_tower.patch_embedder.patch_embedding.weight");
        pos_table     = upload_bf16(f, "model.vision_tower.patch_embedder.position_embedding_table.weight");
        ln_pre_w      = upload_bf16(f, "model.vision_tower.ln_pre.weight");
        ln_pre_b      = upload_bf16(f, "model.vision_tower.ln_pre.bias");
        ln_post_w     = upload_bf16(f, "model.vision_tower.ln_post.weight");
        ln_post_b     = upload_bf16(f, "model.vision_tower.ln_post.bias");
        adapter_fc1_w = upload_bf16(f, "model.vision_adapter.fc1.weight");
        adapter_fc2_w = upload_bf16(f, "model.vision_adapter.fc2.weight");
        proj_w        = upload_bf16(f, "model.vision_projection.weight");

        for (int l = 0; l < kNumLayers; ++l) {
            std::string p = "model.vision_tower.layers." + std::to_string(l) + ".";
            auto& lw = layers[l];
            lw.norm1_w = upload_bf16(f, p + "norm1.weight");
            lw.norm1_b = upload_bf16(f, p + "norm1.bias");
            lw.norm2_w = upload_bf16(f, p + "norm2.weight");
            lw.norm2_b = upload_bf16(f, p + "norm2.bias");
            lw.q_w     = upload_bf16(f, p + "attn.q_proj.weight");
            lw.q_b     = upload_bf16(f, p + "attn.q_proj.bias");
            lw.k_w     = upload_bf16(f, p + "attn.k_proj.weight");
            lw.k_b     = upload_bf16(f, p + "attn.k_proj.bias");
            lw.v_w     = upload_bf16(f, p + "attn.v_proj.weight");
            lw.v_b     = upload_bf16(f, p + "attn.v_proj.bias");
            lw.proj_w  = upload_bf16(f, p + "attn.proj.weight");
            lw.proj_b  = upload_bf16(f, p + "attn.proj.bias");
            lw.fc1_w   = upload_bf16(f, p + "mlp.fc1.weight");
            lw.fc1_b   = upload_bf16(f, p + "mlp.fc1.bias");
            lw.fc2_w   = upload_bf16(f, p + "mlp.fc2.weight");
            lw.fc2_b   = upload_bf16(f, p + "mlp.fc2.bias");
        }
        loaded = true;
        std::fprintf(stderr, "[glimmer-vision] Loaded %u BF16 tensors from %s (%.2f GiB)\n",
                     f.header().n_tensors, path.c_str(),
                     static_cast<double>(f.file_size()) / (1024.0 * 1024.0 * 1024.0));
    }

    void ensure_scratch(int N) {
        if (N <= cap_patches) return;
        for (void* p : scratch_allocs) if (p) cudaFree(p);
        scratch_allocs.clear();
        cap_patches = std::max(N, 1024);
        int M = (cap_patches + 3) / 4;
        auto alloc = [&](size_t bytes) -> void* {
            void* p = nullptr;
            cudaError_t e = cudaMalloc(&p, bytes);
            if (e != cudaSuccess) {
                for (void* q : scratch_allocs) if (q) cudaFree(q);
                scratch_allocs.clear();
                cap_patches = 0;
                std::fprintf(stderr, "[glimmer-vision] scratch cudaMalloc(%zu) failed: %s\n",
                             bytes, cudaGetErrorString(e));
                std::exit(1);
            }
            scratch_allocs.push_back(p);
            return p;
        };
        d_patches  = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(cap_patches) * kPatchDim * 2));
        d_x        = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(cap_patches) * kDim * 2));
        d_x_win    = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(cap_patches) * kDim * 2));
        d_norm     = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(cap_patches) * kDim * 2));
        d_q        = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(cap_patches) * kDim * 2));
        d_k        = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(cap_patches) * kDim * 2));
        d_v        = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(cap_patches) * kDim * 2));
        d_attn     = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(cap_patches) * kDim * 2));
        d_proj     = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(cap_patches) * kDim * 2));
        d_mlp      = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(cap_patches) * kMlpDim * 2));
        d_merged   = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(M) * kMergedDim * 2));
        d_ad1      = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(M) * kProjDim * 2));
        d_ad2      = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(M) * kProjDim * 2));
        d_out_bf16 = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(M) * kTextDim * 2));
        d_out_unpooled = static_cast<float*>(alloc(static_cast<size_t>(M) * kTextDim * sizeof(float)));
        d_win_idx  = static_cast<int*>(alloc(static_cast<size_t>(cap_patches) * 4));
        d_rev_idx  = static_cast<int*>(alloc(static_cast<size_t>(cap_patches) * 4));
        d_pos_wh   = static_cast<int*>(alloc(static_cast<size_t>(cap_patches) * 2 * 4));
        d_w_start  = static_cast<int*>(alloc(static_cast<size_t>(cap_patches) * 4));
        d_w_end    = static_cast<int*>(alloc(static_cast<size_t>(cap_patches) * 4));
        d_f_start  = static_cast<int*>(alloc(static_cast<size_t>(cap_patches) * 4));
        d_f_end    = static_cast<int*>(alloc(static_cast<size_t>(cap_patches) * 4));
    }

    // Y[M, N] = X[M, K] @ W[N, K]^T (all row-major BF16)
    static void gemm_bf16(cublasHandle_t cublas, const __nv_bfloat16* X, const __nv_bfloat16* W,
                          __nv_bfloat16* Y, int M, int N, int K) {
        const float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            W, CUDA_R_16BF, K,
            X, CUDA_R_16BF, K,
            &beta,
            Y, CUDA_R_16BF, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }

    // Encode one image [H_p * W_p, 1176] BF16 -> [(H_p/2)*(W_p/2), 6656] FP32 in d_out_fp32
    void encode_image(const __nv_bfloat16* h_patches, int H_p, int W_p,
                      float* d_out_fp32, cublasHandle_t cublas, cudaStream_t stream,
                      int target_soft_tokens = -1) {
        int N = H_p * W_p;
        int M = (H_p / 2) * (W_p / 2);
        ensure_scratch(N);

        // Build window permutation + 2D RoPE coords (w+1, h+1)
        std::vector<int> win_idx;
        win_idx.reserve(N);
        std::vector<int> w_start(N), w_end(N), f_start(N, 0), f_end(N, N);
        int cur = 0;
        for (int wy = 0; wy < H_p; wy += kWinPatches) {
            int wy_end = std::min(H_p, wy + kWinPatches);
            for (int wx = 0; wx < W_p; wx += kWinPatches) {
                int wx_end = std::min(W_p, wx + kWinPatches);
                int s0 = cur;
                for (int h = wy; h < wy_end; ++h) {
                    for (int w = wx; w < wx_end; ++w) {
                        win_idx.push_back(h * W_p + w);
                        cur++;
                    }
                }
                for (int k = s0; k < cur; ++k) {
                    w_start[k] = s0;
                    w_end[k]   = cur;
                }
            }
        }
        std::vector<int> rev_idx(N);
        std::vector<int> pos_wh(2 * N);
        for (int i = 0; i < N; ++i) {
            int orig = win_idx[i];
            rev_idx[orig] = i;
            int h = orig / W_p;
            int w = orig % W_p;
            pos_wh[2 * i + 0] = w + 1;
            pos_wh[2 * i + 1] = h + 1;
        }

        cudaMemcpyAsync(d_patches, h_patches, static_cast<size_t>(N) * kPatchDim * 2, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_win_idx, win_idx.data(), N * 4, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_rev_idx, rev_idx.data(), N * 4, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_pos_wh,  pos_wh.data(),  2 * N * 4, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_w_start, w_start.data(), N * 4, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_w_end,   w_end.data(),   N * 4, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_f_start, f_start.data(), N * 4, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_f_end,   f_end.data(),   N * 4, cudaMemcpyHostToDevice, stream);

        // 1. Patch embedding + bilinear interpolated pos_emb + ln_pre
        gemm_bf16(cublas, d_patches, patch_emb_w, d_x, N, kDim, kPatchDim);
        glimmer_vis_add_pos_emb_kernel<<<N, 256, 0, stream>>>(d_x, pos_table, H_p, W_p, kPosGrid, kDim);
        glimmer_vis_layernorm_kernel<<<N, 256, 0, stream>>>(d_x, ln_pre_w, ln_pre_b, d_norm, N, kDim, kEps);
        glimmer_vis_permute_rows_kernel<<<N, 256, 0, stream>>>(d_norm, d_x_win, d_win_idx, N, kDim);

        // 2. 50 Vision Encoder Layers
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
        int blk_dim = (static_cast<int64_t>(N) * kDim + 255) / 256;
        int blk_mlp = (static_cast<int64_t>(N) * kMlpDim + 255) / 256;

        for (int l = 0; l < kNumLayers; ++l) {
            const auto& lw = layers[l];
            bool is_full = (l % 4 == 3) || (l == kNumLayers - 1);

            glimmer_vis_layernorm_kernel<<<N, 256, 0, stream>>>(d_x_win, lw.norm1_w, lw.norm1_b, d_norm, N, kDim, kEps);
            gemm_bf16(cublas, d_norm, lw.q_w, d_q, N, kDim, kDim);
            gemm_bf16(cublas, d_norm, lw.k_w, d_k, N, kDim, kDim);
            gemm_bf16(cublas, d_norm, lw.v_w, d_v, N, kDim, kDim);
            glimmer_vis_add_bias_kernel<<<blk_dim, 256, 0, stream>>>(d_q, lw.q_b, N, kDim);
            glimmer_vis_add_bias_kernel<<<blk_dim, 256, 0, stream>>>(d_k, lw.k_b, N, kDim);
            glimmer_vis_add_bias_kernel<<<blk_dim, 256, 0, stream>>>(d_v, lw.v_b, N, kDim);

            glimmer_vis_rope2d_kernel<<<dim3(kHeads, N), kHeadDim / 2, 0, stream>>>(
                d_q, d_k, d_pos_wh, N, kHeads, kHeadDim, kRopeTheta);

            glimmer_vis_sdpa_kernel<<<dim3(kHeads, N), kHeadDim, 0, stream>>>(
                d_q, d_k, d_v, d_attn,
                is_full ? d_f_start : d_w_start,
                is_full ? d_f_end   : d_w_end,
                N, kHeads, kHeadDim, attn_scale);

            gemm_bf16(cublas, d_attn, lw.proj_w, d_proj, N, kDim, kDim);
            glimmer_vis_add_residual_bias_kernel<<<blk_dim, 256, 0, stream>>>(d_x_win, d_proj, lw.proj_b, N, kDim);

            glimmer_vis_layernorm_kernel<<<N, 256, 0, stream>>>(d_x_win, lw.norm2_w, lw.norm2_b, d_norm, N, kDim, kEps);
            gemm_bf16(cublas, d_norm, lw.fc1_w, d_mlp, N, kMlpDim, kDim);
            glimmer_vis_add_bias_gelu_kernel<<<blk_mlp, 256, 0, stream>>>(d_mlp, lw.fc1_b, N, kMlpDim);
            gemm_bf16(cublas, d_mlp, lw.fc2_w, d_proj, N, kDim, kMlpDim);
            glimmer_vis_add_residual_bias_kernel<<<blk_dim, 256, 0, stream>>>(d_x_win, d_proj, lw.fc2_b, N, kDim);
        }

        // 3. Un-permute + ln_post + 2x2 pixel_shuffle (with .permute(0,2,1))
        glimmer_vis_permute_rows_kernel<<<N, 256, 0, stream>>>(d_x_win, d_x, d_rev_idx, N, kDim);
        glimmer_vis_layernorm_kernel<<<N, 256, 0, stream>>>(d_x, ln_post_w, ln_post_b, d_norm, N, kDim, kEps);
        glimmer_vis_pixel_shuffle_kernel<<<M, 256, 0, stream>>>(d_norm, d_merged, H_p, W_p, kDim);

        // 4. vision_adapter (fc1 -> GELU -> fc2 -> GELU) + vision_projection + perception_emb_norm
        int blk_ad = (static_cast<int64_t>(M) * kProjDim + 255) / 256;
        gemm_bf16(cublas, d_merged, adapter_fc1_w, d_ad1, M, kProjDim, kMergedDim);
        glimmer_vis_add_bias_gelu_kernel<<<blk_ad, 256, 0, stream>>>(d_ad1, nullptr, M, kProjDim);
        gemm_bf16(cublas, d_ad1, adapter_fc2_w, d_ad2, M, kProjDim, kProjDim);
        glimmer_vis_add_bias_gelu_kernel<<<blk_ad, 256, 0, stream>>>(d_ad2, nullptr, M, kProjDim);
        gemm_bf16(cublas, d_ad2, proj_w, d_out_bf16, M, kTextDim, kProjDim);

        if (target_soft_tokens > 0 && target_soft_tokens * 4 == M && (H_p % 4 == 0) && (W_p % 4 == 0)) {
            glimmer_vis_perception_rmsnorm_kernel<<<M, 256, 0, stream>>>(d_out_bf16, d_out_unpooled, M, kTextDim, kEps);
            glimmer_vis_video_pool2x2_kernel<<<target_soft_tokens, 256, 0, stream>>>(
                d_out_unpooled, d_out_fp32, H_p / 2, W_p / 2, kTextDim);
        } else {
            glimmer_vis_perception_rmsnorm_kernel<<<M, 256, 0, stream>>>(d_out_bf16, d_out_fp32, M, kTextDim, kEps);
        }
    }
};

} // namespace glimmer
