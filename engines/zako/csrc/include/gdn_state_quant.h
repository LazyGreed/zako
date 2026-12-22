#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace zako {

// StateTier-style per-value-channel symmetric INT8 quantization for GDN recurrent
// state tensors laid out as S[H, K, V] (row-major: h * K * V + k * V + v).
//
// In Gated DeltaNet, keys are L2-normalized while value channels exhibit large
// cross-channel variance. Computing one FP32 absmax scale per (head h, value v)
// across all K key positions isolates outlier value channels and cuts idle CPU
// prefix-cache checkpoint memory ~3.9x (e.g. 80 MiB -> 20.625 MiB for 40 layers)
// while keeping active GPU recurrence strictly FP32.
inline void gdn_quantize_per_v_f32_to_q8(
    const float* src,
    int8_t* dst_q8,
    float* dst_sc,
    int H,
    int K,
    int V
) {
    const size_t stride_h = static_cast<size_t>(K) * static_cast<size_t>(V);
    for (int h = 0; h < H; ++h) {
        const float* sh = src + static_cast<size_t>(h) * stride_h;
        int8_t* qh = dst_q8 + static_cast<size_t>(h) * stride_h;
        float* sch = dst_sc + static_cast<size_t>(h) * static_cast<size_t>(V);

        for (int v = 0; v < V; ++v) sch[v] = 0.0f;
        for (int k = 0; k < K; ++k) {
            const float* row = sh + static_cast<size_t>(k) * static_cast<size_t>(V);
            for (int v = 0; v < V; ++v) {
                const float a = std::fabs(row[v]);
                if (std::isfinite(a) && a > sch[v]) sch[v] = a;
            }
        }
        for (int v = 0; v < V; ++v) {
            sch[v] = (sch[v] > 0.0f) ? (sch[v] / 127.0f) : 0.0f;
        }
        for (int k = 0; k < K; ++k) {
            const float* row = sh + static_cast<size_t>(k) * static_cast<size_t>(V);
            int8_t* qrow = qh + static_cast<size_t>(k) * static_cast<size_t>(V);
            for (int v = 0; v < V; ++v) {
                const float sc = sch[v];
                if (sc == 0.0f || !std::isfinite(row[v])) {
                    qrow[v] = 0;
                } else {
                    const float q = std::nearbyintf(row[v] / sc);
                    if (!std::isfinite(q)) {
                        qrow[v] = 0;
                    } else {
                        const float clamped = std::max(-127.0f, std::min(127.0f, q));
                        qrow[v] = static_cast<int8_t>(clamped);
                    }
                }
            }
        }
    }
}

inline void gdn_dequantize_per_v_q8_to_f32(
    const int8_t* src_q8,
    const float* src_sc,
    float* dst,
    int H,
    int K,
    int V
) {
    const size_t stride_h = static_cast<size_t>(K) * static_cast<size_t>(V);
    for (int h = 0; h < H; ++h) {
        const int8_t* qh = src_q8 + static_cast<size_t>(h) * stride_h;
        const float* sch = src_sc + static_cast<size_t>(h) * static_cast<size_t>(V);
        float* dh = dst + static_cast<size_t>(h) * stride_h;
        for (int k = 0; k < K; ++k) {
            const int8_t* qrow = qh + static_cast<size_t>(k) * static_cast<size_t>(V);
            float* drow = dh + static_cast<size_t>(k) * static_cast<size_t>(V);
            for (int v = 0; v < V; ++v) {
                drow[v] = static_cast<float>(qrow[v]) * sch[v];
            }
        }
    }
}

} // namespace zako
