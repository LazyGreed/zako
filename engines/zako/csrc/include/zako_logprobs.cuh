#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
#include "zako_ipc_uds.hpp"

namespace zako_logprobs {

inline void compute_cpu(
    const float* row_ptr,
    int vocab,
    int chosen,
    uint8_t k,
    zako_ipc::ZkipUdsClient::TokLogprobEntry& out
) {
    out = {};
    if (!row_ptr || vocab <= 0) return;
    if (k > zako_ipc::MAX_TOP_LOGPROBS) k = zako_ipc::MAX_TOP_LOGPROBS;

    float rmax = -1e30f;
    for (int i = 0; i < vocab; ++i) {
        if (row_ptr[i] > rmax) rmax = row_ptr[i];
    }
    double sum = 0.0;
    const double dmax = static_cast<double>(rmax);
    for (int i = 0; i < vocab; ++i) {
        sum += std::exp(static_cast<double>(row_ptr[i]) - dmax);
    }
    const double lse = dmax + std::log(std::max(1e-30, sum));
    const int safe_chosen = (chosen >= 0 && chosen < vocab) ? chosen : 0;
    out.logprob = static_cast<float>(static_cast<double>(row_ptr[safe_chosen]) - lse);
    out.n_top = k;

    if (k == 0) return;
    float top_v[zako_ipc::MAX_TOP_LOGPROBS];
    uint32_t top_i[zako_ipc::MAX_TOP_LOGPROBS];
    uint8_t cnt = 0;
    for (int i = 0; i < vocab; ++i) {
        const float v = row_ptr[i];
        if (cnt < k || v > top_v[cnt - 1]) {
            uint8_t pos = (cnt < k) ? cnt++ : (cnt - 1);
            while (pos > 0 && (v > top_v[pos - 1] || (v == top_v[pos - 1] && static_cast<uint32_t>(i) < top_i[pos - 1]))) {
                top_v[pos] = top_v[pos - 1];
                top_i[pos] = top_i[pos - 1];
                --pos;
            }
            top_v[pos] = v;
            top_i[pos] = static_cast<uint32_t>(i);
        }
    }
    for (uint8_t j = 0; j < cnt; ++j) {
        out.top_ids[j] = top_i[j];
        out.top_lps[j] = static_cast<float>(static_cast<double>(top_v[j]) - lse);
    }
    out.n_top = cnt;
}

static __global__ void row_logprobs_kernel(
    const float* __restrict__ row_ptr,
    int vocab,
    int chosen,
    uint8_t k,
    zako_ipc::ZkipUdsClient::TokLogprobEntry* __restrict__ out
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_max[8];
    __shared__ double s_sum[8];
    __shared__ int s_idx[8];
    __shared__ float s_row_max;
    __shared__ double s_lse;
    __shared__ uint32_t s_top_i[zako_ipc::MAX_TOP_LOGPROBS];

    float lmax = -1e30f;
    for (int i = tid; i < vocab; i += blockDim.x) {
        float v = row_ptr[i];
        if (v > lmax) lmax = v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(0xffffffffu, lmax, off);
        if (o > lmax) lmax = o;
    }
    if (lane == 0) s_max[wid] = lmax;
    __syncthreads();
    if (tid == 0) {
        float m = s_max[0];
        for (int w = 1; w < 8; ++w) if (s_max[w] > m) m = s_max[w];
        s_row_max = m;
    }
    __syncthreads();

    const double rmax = static_cast<double>(s_row_max);
    double lsum = 0.0;
    for (int i = tid; i < vocab; i += blockDim.x) {
        lsum += exp(static_cast<double>(row_ptr[i]) - rmax);
    }
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_down_sync(0xffffffffu, lsum, off);
    }
    if (lane == 0) s_sum[wid] = lsum;
    __syncthreads();
    if (tid == 0) {
        double s = 0.0;
        for (int w = 0; w < 8; ++w) s += s_sum[w];
        s_lse = rmax + log(fmax(1e-30, s));
        const int safe_chosen = (chosen >= 0 && chosen < vocab) ? chosen : 0;
        out->logprob = static_cast<float>(static_cast<double>(row_ptr[safe_chosen]) - s_lse);
        out->n_top = k;
    }
    __syncthreads();

    for (uint8_t j = 0; j < k; ++j) {
        float bv = -1e30f;
        uint32_t bi = 0xffffffffu;
        for (int i = tid; i < vocab; i += blockDim.x) {
            bool skip = false;
            for (uint8_t p = 0; p < j; ++p) {
                if (static_cast<uint32_t>(i) == s_top_i[p]) { skip = true; break; }
            }
            if (skip) continue;
            float v = row_ptr[i];
            if (v > bv || (v == bv && static_cast<uint32_t>(i) < bi)) {
                bv = v;
                bi = static_cast<uint32_t>(i);
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, off);
            uint32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            s_max[wid] = bv;
            s_idx[wid] = static_cast<int>(bi);
        }
        __syncthreads();
        if (tid == 0) {
            float wv = s_max[0];
            uint32_t wi = static_cast<uint32_t>(s_idx[0]);
            for (int w = 1; w < 8; ++w) {
                float ov = s_max[w];
                uint32_t oi = static_cast<uint32_t>(s_idx[w]);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            s_top_i[j] = wi;
            out->top_ids[j] = wi;
            out->top_lps[j] = static_cast<float>(static_cast<double>(wv) - s_lse);
        }
        __syncthreads();
    }
}

inline void compute_gpu(
    const float* d_row_ptr,
    int vocab,
    int chosen,
    uint8_t k,
    zako_ipc::ZkipUdsClient::TokLogprobEntry* d_out,
    cudaStream_t stream,
    zako_ipc::ZkipUdsClient::TokLogprobEntry& h_out
) {
    h_out = {};
    if (!d_row_ptr || !d_out || vocab <= 0) return;
    if (k > zako_ipc::MAX_TOP_LOGPROBS) k = zako_ipc::MAX_TOP_LOGPROBS;
    row_logprobs_kernel<<<1, 256, 0, stream>>>(d_row_ptr, vocab, chosen, k, d_out);
    cudaMemcpyAsync(&h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
}

} // namespace zako_logprobs
