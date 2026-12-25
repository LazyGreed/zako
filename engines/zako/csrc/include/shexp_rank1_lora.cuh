#pragma once
// Shared-expert down_proj rank-1 GGUF LoRA hook (e.g., Qwen4-35B-A3B-Thinkingless).
// Zero-dependency GGUF v2/v3 parser + CUDA-Graph-safe rank-1 fused kernels for both
// zako-core (BF16 out) and zako-lamq14 (FP32 out).
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace zako_lora {

static constexpr int kMaxLayers     = 64;
static constexpr int kInDim         = 512;
static constexpr int kOutDim        = 2048;
static constexpr int kMaxBatchSlots = 64;

__device__ __forceinline__ float silu_f32_lora(float x) {
    return x / (1.0f + __expf(-x));
}

template <typename OutT>
__global__ void shexp_rank1_act_add_kernel(
    const __nv_bfloat16* __restrict__ act,  // [T, 512]
    const float* __restrict__ a,            // [512]
    const float* __restrict__ b,            // [2048]
    OutT* __restrict__ out,                 // [T, 2048]
    const float* __restrict__ d_scale,
    const int* __restrict__ d_stride
) {
    const int t   = blockIdx.x;
    const int idx = (*d_stride) ? (t < kMaxBatchSlots ? t : 0) : 0;
    const float scale = d_scale[idx];
    if (scale == 0.0f) return;
    const int tid = threadIdx.x; // 0..255
    const __nv_bfloat16* x = act + (size_t)t * kInDim;

    float v = __bfloat162float(x[tid]) * a[tid]
            + __bfloat162float(x[tid + 256]) * a[tid + 256];

    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, s);
    }
    __shared__ float warp_sums[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) warp_sums[warp] = v;
    __syncthreads();

    __shared__ float coeff_s;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += warp_sums[w];
        coeff_s = scale * tot;
    }
    __syncthreads();

    const float coeff = coeff_s;
    OutT* y = out + (size_t)t * kOutDim;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int j = tid + k * 256;
        if constexpr (sizeof(OutT) == 4) {
            y[j] += coeff * b[j];
        } else {
            y[j] = __float2bfloat16(__bfloat162float(y[j]) + coeff * b[j]);
        }
    }
}

__global__ void shexp_rank1_swiglu_add_f32_kernel(
    const __nv_bfloat16* __restrict__ gate, // [T, 512]
    const __nv_bfloat16* __restrict__ up,   // [T, 512]
    const float* __restrict__ a,            // [512]
    const float* __restrict__ b,            // [2048]
    float* __restrict__ out,                // [T, 2048]
    const float* __restrict__ d_scale,
    const int* __restrict__ d_stride
) {
    const int t   = blockIdx.x;
    const int idx = (*d_stride) ? (t < kMaxBatchSlots ? t : 0) : 0;
    const float scale = d_scale[idx];
    if (scale == 0.0f) return;
    const int tid = threadIdx.x; // 0..255
    const __nv_bfloat16* g = gate + (size_t)t * kInDim;
    const __nv_bfloat16* u = up   + (size_t)t * kInDim;

    float x0 = silu_f32_lora(__bfloat162float(g[tid])) * __bfloat162float(u[tid]);
    float x1 = silu_f32_lora(__bfloat162float(g[tid + 256])) * __bfloat162float(u[tid + 256]);
    float v  = x0 * a[tid] + x1 * a[tid + 256];

    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, s);
    }
    __shared__ float warp_sums[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) warp_sums[warp] = v;
    __syncthreads();

    __shared__ float coeff_s;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += warp_sums[w];
        coeff_s = scale * tot;
    }
    __syncthreads();

    const float coeff = coeff_s;
    float* y = out + (size_t)t * kOutDim;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int j = tid + k * 256;
        y[j] += coeff * b[j];
    }
}

struct ShExpRank1Lora {
    static constexpr int kPinRing = 4;

    float*      d_a_slab                 = nullptr; // [kMaxLayers, kInDim]
    float*      d_b_slab                 = nullptr; // [kMaxLayers, kOutDim]
    float*      d_eff_scale              = nullptr; // [kMaxBatchSlots] CUDA-Graph-safe per-slot scales
    int*        d_scale_stride           = nullptr; // [1] 0=broadcast d_eff_scale[0], 1=per-token d_eff_scale[t]
    float*      h_eff_scale_pin          = nullptr; // pinned host ring [kPinRing * kMaxBatchSlots]
    int*        h_stride_pin             = nullptr; // pinned host ring [kPinRing]
    cudaEvent_t h_pin_done[kPinRing]     = {};
    bool        h_pin_inflight[kPinRing] = {};
    int         h_pin_cursor             = 0;
    uint64_t    layer_mask               = 0;
    float       alpha                    = 1.0f;
    float       eff_scale                = 0.0f;
    float       cur_eff_scale            = 0.0f;
    int         cur_stride               = 0;
    int         num_layers               = 0;

    void release() {
        for (int i = 0; i < kPinRing; ++i) {
            if (h_pin_done[i]) { cudaEventDestroy(h_pin_done[i]); h_pin_done[i] = nullptr; }
            h_pin_inflight[i] = false;
        }
        h_pin_cursor = 0;
        if (d_a_slab)        { cudaFree(d_a_slab);            d_a_slab        = nullptr; }
        if (d_b_slab)        { cudaFree(d_b_slab);            d_b_slab        = nullptr; }
        if (d_eff_scale)     { cudaFree(d_eff_scale);         d_eff_scale     = nullptr; }
        if (d_scale_stride)  { cudaFree(d_scale_stride);      d_scale_stride  = nullptr; }
        if (h_eff_scale_pin) { cudaFreeHost(h_eff_scale_pin); h_eff_scale_pin = nullptr; }
        if (h_stride_pin)    { cudaFreeHost(h_stride_pin);    h_stride_pin    = nullptr; }
        layer_mask    = 0;
        eff_scale     = 0.0f;
        cur_eff_scale = 0.0f;
        cur_stride    = 0;
        num_layers    = 0;
    }

    int acquire_pin_slot() {
        const int idx = h_pin_cursor;
        h_pin_cursor = (h_pin_cursor + 1) % kPinRing;
        if (h_pin_inflight[idx] && h_pin_done[idx]) {
            cudaEventSynchronize(h_pin_done[idx]);
            h_pin_inflight[idx] = false;
        }
        return idx;
    }

    // CUDA-Graph-safe broadcast runtime enable/disable (ring-buffered async H2D on target stream).
    void set_runtime_enabled(bool enabled, cudaStream_t stream) {
        if (!d_eff_scale || !d_scale_stride || !h_eff_scale_pin || !h_stride_pin || !active()) return;
        const float target = enabled ? eff_scale : 0.0f;
        if (cur_stride == 0 && target == cur_eff_scale) return;
        cur_stride = 0;
        cur_eff_scale = target;
        const int slot = acquire_pin_slot();
        float* h_scale = h_eff_scale_pin + (size_t)slot * kMaxBatchSlots;
        int*   h_str   = h_stride_pin + slot;
        h_scale[0] = target;
        *h_str = 0;
        cudaMemcpyAsync(d_eff_scale, h_scale, sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_scale_stride, h_str, sizeof(int), cudaMemcpyHostToDevice, stream);
        if (h_pin_done[slot]) {
            cudaEventRecord(h_pin_done[slot], stream);
            h_pin_inflight[slot] = true;
        }
    }

    // CUDA-Graph-safe per-slot batch enable/disable for mixed-flag serve_batch decode steps.
    void set_batch_enabled(const bool* enabled_per_tok, int T, cudaStream_t stream) {
        if (!d_eff_scale || !d_scale_stride || !h_eff_scale_pin || !h_stride_pin || !active() || T <= 0) return;
        if (T > kMaxBatchSlots) {
            fprintf(stderr, "[shexp-lora] WARNING: batch T=%d exceeds kMaxBatchSlots=%d; clamping per-slot LoRA flags\n",
                    T, kMaxBatchSlots);
        }
        const int n = (T < kMaxBatchSlots) ? T : kMaxBatchSlots;
        bool all_same = true;
        for (int i = 1; i < n; ++i) {
            if (enabled_per_tok[i] != enabled_per_tok[0]) { all_same = false; break; }
        }
        if (all_same) {
            set_runtime_enabled(enabled_per_tok[0], stream);
            return;
        }
        cur_stride = 1;
        cur_eff_scale = -1.0f;
        const int slot = acquire_pin_slot();
        float* h_scale = h_eff_scale_pin + (size_t)slot * kMaxBatchSlots;
        int*   h_str   = h_stride_pin + slot;
        for (int i = 0; i < n; ++i) {
            h_scale[i] = enabled_per_tok[i] ? eff_scale : 0.0f;
        }
        *h_str = 1;
        cudaMemcpyAsync(d_eff_scale, h_scale, (size_t)n * sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_scale_stride, h_str, sizeof(int), cudaMemcpyHostToDevice, stream);
        if (h_pin_done[slot]) {
            cudaEventRecord(h_pin_done[slot], stream);
            h_pin_inflight[slot] = true;
        }
    }

    bool active() const { return layer_mask != 0 && eff_scale != 0.0f; }

    bool has_layer(int l) const {
        return active() && l >= 0 && l < kMaxLayers && ((layer_mask >> l) & 1ULL);
    }

    // Supports optional "path:scale" shorthand when user_scale <= 0 or overridden.
    bool load(const std::string& spec, float user_scale = 1.0f) {
        release();
        std::string path = spec;
        float scale = user_scale;
        auto colon = spec.rfind(':');
        if (colon != std::string::npos && colon + 1 < spec.size()) {
            char* endp = nullptr;
            float parsed = std::strtof(spec.c_str() + colon + 1, &endp);
            if (endp && *endp == '\0' && parsed > 0.0f) {
                path  = spec.substr(0, colon);
                scale = parsed;
            }
        }

        FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp) {
            fprintf(stderr, "[shexp-lora] Failed to open %s\n", path.c_str());
            return false;
        }
        std::fseek(fp, 0, SEEK_END);
        long fsz = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        if (fsz < 24) { std::fclose(fp); return false; }
        std::vector<uint8_t> buf(static_cast<size_t>(fsz));
        if (std::fread(buf.data(), 1, buf.size(), fp) != buf.size()) {
            std::fclose(fp);
            return false;
        }
        std::fclose(fp);

        if (std::memcmp(buf.data(), "GGUF", 4) != 0) {
            fprintf(stderr, "[shexp-lora] Invalid GGUF magic in %s\n", path.c_str());
            return false;
        }
        size_t off = 4;
        auto rd = [&](void* dst, size_t n) -> bool {
            if (off + n > buf.size()) return false;
            std::memcpy(dst, buf.data() + off, n);
            off += n;
            return true;
        };
        uint32_t ver = 0; uint64_t n_tensors = 0, n_kv = 0;
        if (!rd(&ver, 4) || !rd(&n_tensors, 8) || !rd(&n_kv, 8)) return false;

        auto rd_str = [&](std::string& out) -> bool {
            uint64_t len = 0;
            if (!rd(&len, 8) || off + len > buf.size()) return false;
            out.assign(reinterpret_cast<const char*>(buf.data() + off), static_cast<size_t>(len));
            off += static_cast<size_t>(len);
            return true;
        };

        auto skip_val = [&](uint32_t vt, auto& self) -> bool {
            switch (vt) {
                case 0: case 1: case 7: off += 1; return off <= buf.size();
                case 2: case 3:         off += 2; return off <= buf.size();
                case 4: case 5: case 6: off += 4; return off <= buf.size();
                case 10: case 11: case 12: off += 8; return off <= buf.size();
                case 8: { std::string tmp; return rd_str(tmp); }
                case 9: {
                    uint32_t et = 0; uint64_t ln = 0;
                    if (!rd(&et, 4) || !rd(&ln, 8)) return false;
                    for (uint64_t i = 0; i < ln; ++i) if (!self(et, self)) return false;
                    return true;
                }
                default: return false;
            }
        };

        uint64_t alignment = 32;
        alpha = 1.0f;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k; uint32_t vt = 0;
            if (!rd_str(k) || !rd(&vt, 4)) return false;
            if (k == "adapter.lora.alpha" && vt == 6) {
                if (!rd(&alpha, 4)) return false;
            } else if (k == "general.alignment" && vt == 4) {
                uint32_t al = 32;
                if (!rd(&al, 4)) return false;
                if (al > 0) alignment = al;
            } else {
                if (!skip_val(vt, skip_val)) return false;
            }
        }

        struct TInfo {
            std::string name;
            uint64_t    d0 = 0, d1 = 0;
            uint32_t    ttype = 0;
            uint64_t    toff = 0;
        };
        std::vector<TInfo> tinfos;
        tinfos.reserve(static_cast<size_t>(n_tensors));
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TInfo ti; uint32_t nd = 0;
            if (!rd_str(ti.name) || !rd(&nd, 4)) return false;
            for (uint32_t d = 0; d < nd; ++d) {
                uint64_t dv = 0;
                if (!rd(&dv, 8)) return false;
                if (d == 0) ti.d0 = dv;
                else if (d == 1) ti.d1 = dv;
            }
            if (!rd(&ti.ttype, 4) || !rd(&ti.toff, 8)) return false;
            tinfos.push_back(ti);
        }

        const size_t data_start = (off + alignment - 1) & ~(static_cast<size_t>(alignment) - 1);

        std::vector<float> h_a(static_cast<size_t>(kMaxLayers) * kInDim, 0.0f);
        std::vector<float> h_b(static_cast<size_t>(kMaxLayers) * kOutDim, 0.0f);
        uint64_t has_a = 0, has_b = 0;

        for (const auto& ti : tinfos) {
            if (ti.ttype != 0) continue; // FP32 only
            int l = -1;
            bool is_a = false, is_b = false;
            if (std::sscanf(ti.name.c_str(), "blk.%d.ffn_down_shexp.weight.lora_a", &l) == 1 &&
                ti.name.find(".lora_a") != std::string::npos) {
                is_a = true;
            } else if (std::sscanf(ti.name.c_str(), "blk.%d.ffn_down_shexp.weight.lora_b", &l) == 1 &&
                       ti.name.find(".lora_b") != std::string::npos) {
                is_b = true;
            }
            if (l < 0 || l >= kMaxLayers) continue;
            const size_t src_off = data_start + static_cast<size_t>(ti.toff);
            if (is_a && ti.d0 * (ti.d1 ? ti.d1 : 1) == kInDim) {
                if (src_off + kInDim * sizeof(float) > buf.size()) return false;
                std::memcpy(h_a.data() + (size_t)l * kInDim, buf.data() + src_off, kInDim * sizeof(float));
                has_a |= (1ULL << l);
            } else if (is_b && ti.d0 * (ti.d1 ? ti.d1 : 1) == kOutDim) {
                if (src_off + kOutDim * sizeof(float) > buf.size()) return false;
                std::memcpy(h_b.data() + (size_t)l * kOutDim, buf.data() + src_off, kOutDim * sizeof(float));
                has_b |= (1ULL << l);
            }
        }

        layer_mask = has_a & has_b;
        num_layers = __builtin_popcountll(layer_mask);
        if (num_layers == 0) {
            fprintf(stderr, "[shexp-lora] No matching ffn_down_shexp rank-1 tensors in %s\n", path.c_str());
            return false;
        }
        eff_scale = scale * alpha;

        if (cudaMalloc(&d_a_slab, h_a.size() * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_b_slab, h_b.size() * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_eff_scale, kMaxBatchSlots * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_scale_stride, sizeof(int)) != cudaSuccess ||
            cudaHostAlloc(&h_eff_scale_pin, (size_t)kPinRing * kMaxBatchSlots * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_stride_pin, (size_t)kPinRing * sizeof(int), cudaHostAllocDefault) != cudaSuccess) {
            release();
            return false;
        }
        for (int i = 0; i < kPinRing; ++i) {
            if (cudaEventCreateWithFlags(&h_pin_done[i], cudaEventDisableTiming) != cudaSuccess) {
                release();
                return false;
            }
            h_pin_inflight[i] = false;
        }
        cur_eff_scale = eff_scale;
        cur_stride = 0;
        for (int i = 0; i < kMaxBatchSlots; ++i) h_eff_scale_pin[i] = eff_scale;
        *h_stride_pin = 0;
        cudaMemcpy(d_a_slab, h_a.data(), h_a.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_b_slab, h_b.data(), h_b.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_eff_scale, h_eff_scale_pin, kMaxBatchSlots * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_scale_stride, h_stride_pin, sizeof(int), cudaMemcpyHostToDevice);

        fprintf(stderr, "[shexp-lora] Loaded %d rank-1 ffn_down_shexp layers (alpha=%.2f, scale=%.2f, eff=%.2f) from %s\n",
                num_layers, alpha, scale, eff_scale, path.c_str());
        return true;
    }

    void apply_act_bf16_to_bf16(int l, const __nv_bfloat16* act, __nv_bfloat16* out, int T, cudaStream_t stream) const {
        if (!has_layer(l) || T <= 0) return;
        shexp_rank1_act_add_kernel<__nv_bfloat16><<<T, 256, 0, stream>>>(
            act, d_a_slab + (size_t)l * kInDim, d_b_slab + (size_t)l * kOutDim, out, d_eff_scale, d_scale_stride);
    }

    void apply_act_bf16_to_f32(int l, const __nv_bfloat16* act, float* out, int T, cudaStream_t stream) const {
        if (!has_layer(l) || T <= 0) return;
        shexp_rank1_act_add_kernel<float><<<T, 256, 0, stream>>>(
            act, d_a_slab + (size_t)l * kInDim, d_b_slab + (size_t)l * kOutDim, out, d_eff_scale, d_scale_stride);
    }

    void apply_swiglu_bf16_to_f32(int l, const __nv_bfloat16* gate, const __nv_bfloat16* up, float* out, int T, cudaStream_t stream) const {
        if (!has_layer(l) || T <= 0) return;
        shexp_rank1_swiglu_add_f32_kernel<<<T, 256, 0, stream>>>(
            gate, up, d_a_slab + (size_t)l * kInDim, d_b_slab + (size_t)l * kOutDim, out, d_eff_scale, d_scale_stride);
    }
};

} // namespace zako_lora
