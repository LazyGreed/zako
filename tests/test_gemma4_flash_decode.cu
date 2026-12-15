#include "../engines/zako/csrc/gemma4/gemma4_kernels.cuh"
#include "../engines/zako/csrc/gemma4/gemma4_flash_decode.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err__ = (call);                                          \
        if (err__ != cudaSuccess) {                                          \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n",                \
                         __FILE__, __LINE__, cudaGetErrorString(err__));     \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

// Fast GPU fill kernels so 250K KV allocation + initialization takes milliseconds
__global__ void fill_fp8_kv_kernel(uint8_t* k, uint8_t* v, int64_t n, uint32_t seed) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t x = static_cast<uint32_t>(i) * 2654435761u ^ seed;
    x ^= x >> 13; x *= 1274126177u; x ^= x >> 16;
    float fk = (static_cast<float>(static_cast<int32_t>(x & 0xffffu) - 32768) / 32768.0f) * 0.25f;
    float fv = (static_cast<float>(static_cast<int32_t>((x >> 16) & 0xffffu) - 32768) / 32768.0f) * 0.5f;
    k[i] = gemma4::f32_to_fp8_e4m3(fk);
    v[i] = gemma4::f32_to_fp8_e4m3(fv);
}

__global__ void fill_bf16_kv_kernel(__nv_bfloat16* k, __nv_bfloat16* v, int64_t n, uint32_t seed) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t x = static_cast<uint32_t>(i) * 2654435761u ^ seed;
    x ^= x >> 13; x *= 1274126177u; x ^= x >> 16;
    float fk = (static_cast<float>(static_cast<int32_t>(x & 0xffffu) - 32768) / 32768.0f) * 0.25f;
    float fv = (static_cast<float>(static_cast<int32_t>((x >> 16) & 0xffffu) - 32768) / 32768.0f) * 0.5f;
    k[i] = __float2bfloat16(fk);
    v[i] = __float2bfloat16(fv);
}

// Plant a high-score "needle" at a specific token position to test sharp softmax peaks
__global__ void plant_needle_fp8_kernel(
    uint8_t* k, uint8_t* v, const float* q,
    int needle_pos, int n_kv_heads, int head_dim, int gqa, float k_scale, float v_scale)
{
    int d = threadIdx.x + blockIdx.x * blockDim.x;
    if (d >= head_dim) return;
    for (int kvh = 0; kvh < n_kv_heads; ++kvh) {
        int64_t off = (static_cast<int64_t>(needle_pos) * n_kv_heads + kvh) * head_dim + d;
        float qv = q[(kvh * gqa) * head_dim + d];
        k[off] = gemma4::f32_to_fp8_e4m3((qv * 1.5f) / k_scale);
        v[off] = gemma4::f32_to_fp8_e4m3((0.8f * sinf(0.1f * d + kvh)) / v_scale);
    }
}

__global__ void plant_needle_bf16_kernel(
    __nv_bfloat16* k, __nv_bfloat16* v, const float* q,
    int needle_pos, int n_kv_heads, int head_dim, int gqa)
{
    int d = threadIdx.x + blockIdx.x * blockDim.x;
    if (d >= head_dim) return;
    for (int kvh = 0; kvh < n_kv_heads; ++kvh) {
        int64_t off = (static_cast<int64_t>(needle_pos) * n_kv_heads + kvh) * head_dim + d;
        float qv = q[(kvh * gqa) * head_dim + d];
        k[off] = __float2bfloat16(qv * 1.5f);
        v[off] = __float2bfloat16(0.8f * sinf(0.1f * d + kvh));
    }
}

// Exact FP64-accumulating reference linear attention kernel (avoids FP32
// sequential summation drift over 250,000 near-uniform tokens)
template <bool USE_FP8_KV>
__global__ void ref_exact_attention_f64_kernel(
    const float* __restrict__ q,
    const void*  __restrict__ k_cache,
    const void*  __restrict__ v_cache,
    float*       __restrict__ out,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int pos_offset, int cache_cap, int sliding_window, bool is_sliding,
    float attn_scale, float k_scale, float v_scale,
    const int32_t* __restrict__ d_pos)
{
    int bh = blockIdx.x;
    int b  = bh / n_q_heads;
    int qh = bh % n_q_heads;
    if (b >= B) return;

    int gqa = n_q_heads / n_kv_heads;
    int kvh = qh / gqa;
    int p_off = (d_pos != nullptr) ? *d_pos : pos_offset;
    int q_pos = p_off + b;
    int start_pos = (is_sliding && q_pos >= sliding_window) ? (q_pos - sliding_window + 1) : 0;
    int end_pos = q_pos;

    extern __shared__ double smem_d[];
    double* q_sh   = smem_d;
    double* acc_sh = smem_d + head_dim;
    double* red_sh = smem_d + 2 * head_dim;

    const float* q_ptr = q + (static_cast<int64_t>(b) * n_q_heads + qh) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        q_sh[d]   = static_cast<double>(q_ptr[d]) * static_cast<double>(attn_scale);
        acc_sh[d] = 0.0;
    }
    __syncthreads();

    double m_i = -1e300;
    double l_i = 0.0;
    const int64_t kv_stride   = static_cast<int64_t>(n_kv_heads) * head_dim;
    const int64_t kv_head_off = static_cast<int64_t>(kvh) * head_dim;
    const uint8_t*       k_u8   = static_cast<const uint8_t*>(k_cache);
    const uint8_t*       v_u8   = static_cast<const uint8_t*>(v_cache);
    const __nv_bfloat16* k_bf16 = static_cast<const __nv_bfloat16*>(k_cache);
    const __nv_bfloat16* v_bf16 = static_cast<const __nv_bfloat16*>(v_cache);

    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;

    for (int t = start_pos; t <= end_pos; ++t) {
        int slot = is_sliding ? (t % cache_cap) : t;
        int64_t base = static_cast<int64_t>(slot) * kv_stride + kv_head_off;

        double dot = 0.0;
        if constexpr (USE_FP8_KV) {
            for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
                dot += q_sh[d] * (static_cast<double>(gemma4::fp8_e4m3_to_f32(k_u8[base + d])) * k_scale);
            }
        } else {
            for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
                dot += q_sh[d] * static_cast<double>(__bfloat162float(k_bf16[base + d]));
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
        if (lane == 0) red_sh[wid] = dot;
        __syncthreads();

        double score = (threadIdx.x < nwarps) ? red_sh[threadIdx.x] : 0.0;
        if (wid == 0) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) score += __shfl_down_sync(0xffffffffu, score, off);
        }
        if (threadIdx.x == 0) red_sh[0] = score;
        __syncthreads();
        score = red_sh[0];

        double m_new = fmax(m_i, score);
        double alpha = exp(m_i - m_new);
        double p     = exp(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        if constexpr (USE_FP8_KV) {
            double pv = p * static_cast<double>(v_scale);
            for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
                acc_sh[d] = acc_sh[d] * alpha + pv * static_cast<double>(gemma4::fp8_e4m3_to_f32(v_u8[base + d]));
            }
        } else {
            for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
                acc_sh[d] = acc_sh[d] * alpha + p * static_cast<double>(__bfloat162float(v_bf16[base + d]));
            }
        }
        __syncthreads();
    }

    double inv_l = (l_i > 0.0) ? (1.0 / l_i) : 0.0;
    float* out_ptr = out + (static_cast<int64_t>(b) * n_q_heads + qh) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        out_ptr[d] = static_cast<float>(acc_sh[d] * inv_l);
    }
}

struct AccuracyResult {
    float max_abs_err = 0.0f;
    float rmse        = 0.0f;
};

static AccuracyResult compare_host(const std::vector<float>& ref, const std::vector<float>& got) {
    AccuracyResult r;
    double sq = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        float d = std::fabs(ref[i] - got[i]);
        if (d > r.max_abs_err) r.max_abs_err = d;
        sq += static_cast<double>(d) * d;
    }
    r.rmse = static_cast<float>(std::sqrt(sq / ref.size()));
    return r;
}

static void run_accuracy_suite(
    int head_dim, int n_q_heads, int n_kv_heads, bool is_sliding, int sliding_window,
    bool use_fp8_kv, const std::vector<int>& seq_lens)
{
    const int max_seq = 250000;
    const int cache_cap = is_sliding ? 5120 : max_seq;
    const int B = 1;
    const int gqa = n_q_heads / n_kv_heads;
    const float attn_scale = 1.0f;
    const float k_scale = use_fp8_kv ? 0.37f : 1.0f;
    const float v_scale = use_fp8_kv ? 0.43f : 1.0f;

    float* d_q = nullptr;
    float* d_ref = nullptr;
    float* d_got = nullptr;
    int32_t* d_pos = nullptr;
    void* d_k = nullptr;
    void* d_v = nullptr;

    std::mt19937 rng(42 + head_dim + (use_fp8_kv ? 1 : 0));
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<float> h_q(B * n_q_heads * head_dim);
    for (auto& x : h_q) x = dist(rng);

    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref, h_q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_got, h_q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));

    int64_t kv_elems = static_cast<int64_t>(cache_cap) * n_kv_heads * head_dim;
    size_t elem_sz = use_fp8_kv ? sizeof(uint8_t) : sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMalloc(&d_k, kv_elems * elem_sz));
    CUDA_CHECK(cudaMalloc(&d_v, kv_elems * elem_sz));

    int fill_blocks = static_cast<int>((kv_elems + 255) / 256);
    if (use_fp8_kv) {
        fill_fp8_kv_kernel<<<fill_blocks, 256>>>(
            static_cast<uint8_t*>(d_k), static_cast<uint8_t*>(d_v), kv_elems, 1337u + head_dim);
    } else {
        fill_bf16_kv_kernel<<<fill_blocks, 256>>>(
            static_cast<__nv_bfloat16*>(d_k), static_cast<__nv_bfloat16*>(d_v), kv_elems, 1337u + head_dim);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    gemma4::FlashDecodeScratch scratch;
    CUDA_CHECK(scratch.allocate(B, n_q_heads, head_dim, 128, n_kv_heads, 0));

    std::vector<float> h_ref(h_q.size()), h_got(h_q.size());
    size_t ref_smem = (2 * head_dim + 32) * sizeof(double);

    for (int seq_len : seq_lens) {
        int pos = seq_len - 1;
        // Plant a needle inside the active window
        int needle_pos = is_sliding
            ? ((pos >= sliding_window ? (pos - sliding_window / 2) : (pos / 2)) % cache_cap)
            : (seq_len * 62 / 100);
        if (use_fp8_kv) {
            plant_needle_fp8_kernel<<<(head_dim + 255) / 256, 256>>>(
                static_cast<uint8_t*>(d_k), static_cast<uint8_t*>(d_v), d_q,
                needle_pos, n_kv_heads, head_dim, gqa, k_scale, v_scale);
        } else {
            plant_needle_bf16_kernel<<<(head_dim + 255) / 256, 256>>>(
                static_cast<__nv_bfloat16*>(d_k), static_cast<__nv_bfloat16*>(d_v), d_q,
                needle_pos, n_kv_heads, head_dim, gqa);
        }

        CUDA_CHECK(cudaMemcpy(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice));

        // Exact FP64-accumulating reference attention kernel
        if (use_fp8_kv) {
            ref_exact_attention_f64_kernel<true><<<B * n_q_heads, 256, ref_smem>>>(
                d_q, d_k, d_v, d_ref, B, n_q_heads, n_kv_heads, head_dim,
                0, cache_cap, sliding_window, is_sliding, attn_scale, k_scale, v_scale, d_pos);
        } else {
            ref_exact_attention_f64_kernel<false><<<B * n_q_heads, 256, ref_smem>>>(
                d_q, d_k, d_v, d_ref, B, n_q_heads, n_kv_heads, head_dim,
                0, cache_cap, sliding_window, is_sliding, attn_scale, 1.0f, 1.0f, d_pos);
        }

        // New GQA-grouped FlashDecoding
        CUDA_CHECK(gemma4::launch_gemma4_flash_decode(
            d_q, d_k, d_v, d_got, scratch,
            B, n_q_heads, n_kv_heads, head_dim,
            0, cache_cap, sliding_window, is_sliding, use_fp8_kv,
            attn_scale, k_scale, v_scale, d_pos, nullptr, 0, 0));
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_got, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));

        AccuracyResult res = compare_host(h_ref, h_got);
        std::printf("  [ACCURACY] HD=%3d %s %s seq=%6d | max_abs_err=%.3e rmse=%.3e %s\n",
                    head_dim, is_sliding ? "SLID" : "GLOB", use_fp8_kv ? "FP8 " : "BF16",
                    seq_len, res.max_abs_err, res.rmse,
                    (res.max_abs_err < 1e-3f) ? "PASS" : "FAIL");
        if (res.max_abs_err >= 1e-3f || std::isnan(res.max_abs_err)) {
            std::fprintf(stderr, "ACCURACY FAILURE: max_abs_err=%.6e >= 1e-3\n", res.max_abs_err);
            std::exit(1);
        }
    }

    // Verify CUDA graph capture & replay with dynamic d_pos_ptr
    if (!is_sliding && head_dim == 512 && use_fp8_kv) {
        cudaStream_t gstream;
        CUDA_CHECK(cudaStreamCreate(&gstream));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;

        CUDA_CHECK(cudaStreamBeginCapture(gstream, cudaStreamCaptureModeGlobal));
        CUDA_CHECK(gemma4::launch_gemma4_flash_decode(
            d_q, d_k, d_v, d_got, scratch,
            B, n_q_heads, n_kv_heads, head_dim,
            0, cache_cap, sliding_window, is_sliding, use_fp8_kv,
            attn_scale, k_scale, v_scale, d_pos, gstream, 64, 0));
        CUDA_CHECK(cudaStreamEndCapture(gstream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

        for (int test_seq : {512, 65536, 250000}) {
            int pos = test_seq - 1;
            CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, gstream));
            CUDA_CHECK(cudaGraphLaunch(graph_exec, gstream));
            ref_exact_attention_f64_kernel<true><<<B * n_q_heads, 256, ref_smem, gstream>>>(
                d_q, d_k, d_v, d_ref, B, n_q_heads, n_kv_heads, head_dim,
                0, cache_cap, sliding_window, is_sliding, attn_scale, k_scale, v_scale, d_pos);
            CUDA_CHECK(cudaStreamSynchronize(gstream));
            CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_got, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            AccuracyResult res = compare_host(h_ref, h_got);
            std::printf("  [CUDAGRAPH] HD=512 GLOB FP8  seq=%6d | max_abs_err=%.3e %s\n",
                        test_seq, res.max_abs_err, (res.max_abs_err < 1e-3f) ? "PASS" : "FAIL");
            if (res.max_abs_err >= 1e-3f) std::exit(1);
        }
        cudaGraphExecDestroy(graph_exec);
        cudaGraphDestroy(graph);
        cudaStreamDestroy(gstream);
    }

    scratch.destroy();
    cudaFree(d_q);
    cudaFree(d_ref);
    cudaFree(d_got);
    cudaFree(d_pos);
    cudaFree(d_k);
    cudaFree(d_v);
}

template <typename Fn>
static float time_ms(int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    return ms / iters;
}

static void run_benchmark_250k(bool use_fp8_kv) {
    const int seq_len    = 250000;
    const int pos        = seq_len - 1;
    const int B          = 1;
    const int n_q_heads  = 16;
    const int n_kv_heads = 2;
    const int head_dim   = 512;
    const float k_scale  = use_fp8_kv ? 0.37f : 1.0f;
    const float v_scale  = use_fp8_kv ? 0.43f : 1.0f;

    float* d_q = nullptr;
    float* d_out = nullptr;
    int32_t* d_pos = nullptr;
    void* d_k = nullptr;
    void* d_v = nullptr;

    CUDA_CHECK(cudaMalloc(&d_q, B * n_q_heads * head_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, B * n_q_heads * head_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice));

    int64_t kv_elems = static_cast<int64_t>(seq_len) * n_kv_heads * head_dim;
    size_t elem_sz = use_fp8_kv ? sizeof(uint8_t) : sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMalloc(&d_k, kv_elems * elem_sz));
    CUDA_CHECK(cudaMalloc(&d_v, kv_elems * elem_sz));

    int fill_blocks = static_cast<int>((kv_elems + 255) / 256);
    if (use_fp8_kv) {
        fill_fp8_kv_kernel<<<fill_blocks, 256>>>(
            static_cast<uint8_t*>(d_k), static_cast<uint8_t*>(d_v), kv_elems, 999u);
    } else {
        fill_bf16_kv_kernel<<<fill_blocks, 256>>>(
            static_cast<__nv_bfloat16*>(d_k), static_cast<__nv_bfloat16*>(d_v), kv_elems, 999u);
    }

    // Old splitk scratch (kSplitK = 16)
    constexpr int kOldSplitK = 16;
    float *d_old_m = nullptr, *d_old_l = nullptr, *d_old_o = nullptr;
    CUDA_CHECK(cudaMalloc(&d_old_m, n_q_heads * kOldSplitK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_old_l, n_q_heads * kOldSplitK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_old_o, n_q_heads * kOldSplitK * head_dim * sizeof(float)));

    gemma4::FlashDecodeScratch scratch;
    CUDA_CHECK(scratch.allocate(B, n_q_heads, head_dim, 128, n_kv_heads, seq_len));

    const double kv_bytes = 2.0 * static_cast<double>(kv_elems) * elem_sz; // K + V bytes
    const double kv_gb    = kv_bytes / 1e9;
    std::printf("\n=== 250K Global-Layer Benchmark (HD=512, Q=16, KV=2, GQA=8, %s, %.3f GB KV) ===\n",
                use_fp8_kv ? "FP8_KV" : "BF16_KV", kv_gb);

    // 1. Old gemma4_attention_kernel (only 3 iters because it's slow)
    size_t ref_smem = (2 * head_dim + 32) * sizeof(float);
    float old_linear_ms = time_ms(1, 3, [&]() {
        if (use_fp8_kv) {
            gemma4::gemma4_attention_kernel<true><<<n_q_heads, 256, ref_smem>>>(
                d_q, d_k, d_v, d_out, B, n_q_heads, n_kv_heads, head_dim,
                0, seq_len, 1024, false, 1.0f, k_scale, v_scale, d_pos);
        } else {
            gemma4::gemma4_attention_kernel<false><<<n_q_heads, 256, ref_smem>>>(
                d_q, d_k, d_v, d_out, B, n_q_heads, n_kv_heads, head_dim,
                0, seq_len, 1024, false, 1.0f, 1.0f, 1.0f, d_pos);
        }
    });
    std::printf("  old gemma4_attention_kernel     : %7.3f ms | eff BW = %6.1f GB/s\n",
                old_linear_ms, kv_gb / (old_linear_ms * 1e-3));

    // 2. Old gemma4_attn_splitk (kSplitK=16, per-Q-head CTAs)
    float old_splitk_ms = time_ms(3, 15, [&]() {
        dim3 g_p1(n_q_heads, kOldSplitK);
        if (use_fp8_kv) {
            gemma4::gemma4_attn_splitk_phase1_kernel<512, true, kOldSplitK><<<g_p1, 256>>>(
                d_q, d_k, d_v, d_old_m, d_old_l, d_old_o,
                B, n_q_heads, n_kv_heads, 0, seq_len, 1024, false, 1.0f, k_scale, v_scale, d_pos);
        } else {
            gemma4::gemma4_attn_splitk_phase1_kernel<512, false, kOldSplitK><<<g_p1, 256>>>(
                d_q, d_k, d_v, d_old_m, d_old_l, d_old_o,
                B, n_q_heads, n_kv_heads, 0, seq_len, 1024, false, 1.0f, 1.0f, 1.0f, d_pos);
        }
        gemma4::gemma4_attn_splitk_phase2_kernel<512, kOldSplitK><<<n_q_heads, 256>>>(
            d_old_m, d_old_l, d_old_o, d_out, n_q_heads);
    });
    std::printf("  old gemma4_attn_splitk (K=16)   : %7.3f ms | eff BW = %6.1f GB/s\n",
                old_splitk_ms, kv_gb / (old_splitk_ms * 1e-3));

    // 3. New GQA-grouped FlashDecoding across split counts
    float best_fd_ms = 1e9f;
    int   best_splits = 64;
    for (int splits : {32, 48, 64, 96, 128}) {
        float fd_ms = time_ms(5, 25, [&]() {
            gemma4::launch_gemma4_flash_decode(
                d_q, d_k, d_v, d_out, scratch,
                B, n_q_heads, n_kv_heads, head_dim,
                0, seq_len, 1024, false, use_fp8_kv,
                1.0f, k_scale, v_scale, d_pos, nullptr, splits, 0);
        });
        double bw = kv_gb / (fd_ms * 1e-3);
        std::printf("  NEW flash_decode (splits=%3d)   : %7.3f ms | eff BW = %6.1f GB/s | speedup vs old_splitk = %.2fx\n",
                    splits, fd_ms, bw, old_splitk_ms / fd_ms);
        if (fd_ms < best_fd_ms) { best_fd_ms = fd_ms; best_splits = splits; }
    }

    // 4. Optional Sparse Top-K mode (top-64 blocks + sink + recent ~= 5K tokens)
    float sparse_ms = time_ms(5, 25, [&]() {
        gemma4::launch_gemma4_flash_decode(
            d_q, d_k, d_v, d_out, scratch,
            B, n_q_heads, n_kv_heads, head_dim,
            0, seq_len, 1024, false, use_fp8_kv,
            1.0f, k_scale, v_scale, d_pos, nullptr, 32, 64);
    });
    std::printf("  NEW flash_decode (sparse K=64)  : %7.3f ms | speedup vs old_splitk = %.2fx\n",
                sparse_ms, old_splitk_ms / sparse_ms);

    if (use_fp8_kv) {
        // Project full-model tok/s: 5 global layers, baseline = 20.2 tok/s (49.505 ms/tok)
        double base_tok_ms = 1000.0 / 20.2;
        double saved_5_layers_ms = 5.0 * (old_splitk_ms - best_fd_ms);
        double proj_tok_ms = base_tok_ms - saved_5_layers_ms;
        double proj_tps = (proj_tok_ms > 0.0) ? (1000.0 / proj_tok_ms) : 0.0;
        std::printf("\n  [PROJECTION @ 250K FP8] best_splits=%d, 5 global layers: %.2f ms -> %.2f ms (saved %.2f ms/tok)\n",
                    best_splits, 5.0 * old_splitk_ms, 5.0 * best_fd_ms, saved_5_layers_ms);
        std::printf("  [PROJECTION @ 250K FP8] full model: 20.2 tok/s (%.2f ms) -> %.1f tok/s (%.2f ms)\n",
                    base_tok_ms, proj_tps, proj_tok_ms);
    }

    scratch.destroy();
    cudaFree(d_old_m);
    cudaFree(d_old_l);
    cudaFree(d_old_o);
    cudaFree(d_q);
    cudaFree(d_out);
    cudaFree(d_pos);
    cudaFree(d_k);
    cudaFree(d_v);
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s (sm_%d%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    std::vector<int> seq_lens = {128, 4096, 65536, 250000};
    std::printf("\n=== Accuracy Suite (vs exact gemma4_attention_kernel, tol < 1e-3) ===\n");
    run_accuracy_suite(512, 16, 2, false, 1024, true,  seq_lens);
    run_accuracy_suite(512, 16, 2, false, 1024, false, seq_lens);
    run_accuracy_suite(256, 16, 8, true,  1024, true,  seq_lens);
    run_accuracy_suite(256, 16, 8, true,  1024, false, seq_lens);

    run_benchmark_250k(true);
    run_benchmark_250k(false);

    std::printf("\nALL TESTS PASSED.\n");
    return 0;
}
