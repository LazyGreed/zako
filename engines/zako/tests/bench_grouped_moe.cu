// Grouped MoE tile benchmark: current production tiles vs candidate tiles.
//
// Per architecture it times the expert-grouped Gate+Up/SiLU/Q8 and Down tiles
// with CUDA events and decides tile acceptance from observable behavior:
//   * every tile must produce the same outputs as the reference tile,
//   * the expert grouping (expert IDs, offsets, sorted token/slot) must stay
//     byte-identical across tiles,
//   * all visible devices must report one architecture (no mixed-arch timing),
//   * the fastest correct tile must beat the generic production baseline.
//
// Routing workloads are opt-in and reproducible: --workload=default keeps the
// original uniform round-robin, while skewed and sparse stress imbalanced and
// low-coverage expert grouping with a fixed --seed. Every candidate is reported
// against both the generic baseline and the current production tile.
//
// Tiles are the real kernels from kernels_iq_sm86_moe_ops.cuh; no simulated
// copies. Runtime is skipped accurately when no CUDA device is available.
// --self-test exercises workload generation and the negative mismatch paths
// without touching a GPU.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <string>
#include <vector>

#include "model_format_iq.hpp"
#include "kernels_iq_sm86.cuh"

using namespace q4iq;

#define CHECK_CUDA(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

#define CHECK_TRUE(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        std::exit(1); \
    } \
} while (0)

namespace {

constexpr int N_TOKENS = 32;   // B: verify batch, > 4 so the SM121 group tile is the current one
constexpr int N_ACT_EXP = 32;  // experts actually routed to (of NUM_EXPERTS)
constexpr int N_ITER = 40;
constexpr uint32_t DEFAULT_SEED = 0xC0FFEE15u;
constexpr int SKEW_HOT_EXPERTS = 2;      // skewed: experts taking most assignments
constexpr int SKEW_HOT_PCT = 75;         // skewed: share of assignments to hot experts
constexpr int SPARSE_ACTIVE_EXPERTS = TOP_K; // sparse: experts with any assignment
static_assert(SPARSE_ACTIVE_EXPERTS >= TOP_K, "sparse routing must allow TOP_K distinct experts");

static inline uint32_t xorshift32(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

enum class Workload { Default, Skewed, Sparse };

static const char* workload_name(Workload w) {
    switch (w) {
        case Workload::Skewed: return "skewed";
        case Workload::Sparse: return "sparse";
        default: return "default";
    }
}

static bool parse_workload(const char* s, Workload& out) {
    if (std::strcmp(s, "default") == 0) { out = Workload::Default; return true; }
    if (std::strcmp(s, "skewed") == 0) { out = Workload::Skewed; return true; }
    if (std::strcmp(s, "sparse") == 0) { out = Workload::Sparse; return true; }
    return false;
}

// xorshift32 has an absorbing state at zero, so mix the seed instead of
// substituting the default: --seed=0 stays a valid, distinct seed.
static inline uint32_t seed_state(uint32_t seed) {
    return seed * 2654435761u + 0x9E3779B9u;
}

// Routing for one workload. Default reproduces the original round-robin exactly;
// skewed and sparse are deterministic in `seed`. Each token gets distinct expert
// ids: real top-k routing selects without replacement, and a repeated id would
// double-count one expert in the grouping.
static void fill_topk_ids(Workload w, uint32_t seed, int n_tokens, int topk, int n_exp,
                          std::vector<int>& ids) {
    ids.assign((size_t)n_tokens * topk, 0);
    if (w == Workload::Default) {
        for (int t = 0; t < n_tokens; ++t)
            for (int k = 0; k < topk; ++k) ids[(size_t)t * topk + k] = (k * 3 + t * 5) % n_exp;
        return;
    }
    const int sparse_n = std::min(SPARSE_ACTIVE_EXPERTS, n_exp);
    uint32_t rng = seed_state(seed);
    for (int t = 0; t < n_tokens; ++t) {
        int* row = ids.data() + (size_t)t * topk;
        for (int k = 0; k < topk; ++k) {
            int id = -1;
            for (int attempt = 0; attempt < 64 && id < 0; ++attempt) {
                int cand;
                if (w == Workload::Skewed && (xorshift32(rng) % 100u) < (uint32_t)SKEW_HOT_PCT)
                    cand = (int)(xorshift32(rng) % (uint32_t)SKEW_HOT_EXPERTS);
                else if (w == Workload::Sparse)
                    cand = (int)(xorshift32(rng) % (uint32_t)sparse_n);
                else
                    cand = (int)(xorshift32(rng) % (uint32_t)n_exp);
                if (std::find(row, row + k, cand) == row + k) id = cand;
            }
            if (id < 0) { // deterministic fallback; only reachable if topk > n_exp
                for (int e = 0; e < n_exp && id < 0; ++e)
                    if (std::find(row, row + k, e) == row + k) id = e;
            }
            row[k] = id;
        }
    }
}

struct RoutingStats {
    int total = 0;
    int active = 0;
    int max_count = 0;
};

static bool routing_stats(const std::vector<int>& ids, int n_exp, int topk, RoutingStats& s) {
    if (topk <= 0 || ids.empty() || ids.size() % (size_t)topk != 0) return false;
    std::vector<int> cnt((size_t)n_exp, 0);
    for (size_t base = 0; base < ids.size(); base += (size_t)topk) {
        for (int k = 0; k < topk; ++k) {
            int id = ids[base + (size_t)k];
            if (id < 0 || id >= n_exp) return false;
            for (int j = 0; j < k; ++j)
                if (ids[base + (size_t)j] == id) return false; // duplicate expert for one token
            ++cnt[id];
        }
    }
    s = {};
    s.total = (int)ids.size();
    for (int c : cnt) {
        if (c > 0) ++s.active;
        s.max_count = std::max(s.max_count, c);
    }
    return true;
}

// Shape each workload promises; a routing that violates it is a regression.
static bool workload_shape_ok(Workload w, const RoutingStats& s, int n_exp) {
    if (s.total <= 0 || s.active <= 0 || s.active > n_exp) return false;
    switch (w) {
        case Workload::Sparse: return s.active <= SPARSE_ACTIVE_EXPERTS;
        case Workload::Skewed: return s.active >= 8 && s.max_count * n_exp >= s.total * 2; // >=2x uniform
        default: return s.active == n_exp && s.max_count * n_exp == s.total;
    }
}

static void fill_synthetic_q4_K(block_q4_K* blks, int n_blks, uint32_t& rng) {
    for (int b = 0; b < n_blks; ++b) {
        float d    = 0.0008f + 0.0004f * ((xorshift32(rng) & 7u) / 7.0f);
        float dmin = 0.0005f + 0.0003f * ((xorshift32(rng) & 7u) / 7.0f);
        blks[b].dm = __floats2half2_rn(d, dmin);
        for (int i = 0; i < K_SCALE_SIZE; ++i) blks[b].scales[i] = (uint8_t)(xorshift32(rng) & 0x3Fu);
        for (int i = 0; i < QK_K / 2; ++i) blks[b].qs[i] = (uint8_t)(xorshift32(rng) & 0xFFu);
    }
}

static void fill_synthetic_q8_1(block_q8_1* blks, int n_blks, uint32_t& rng) {
    for (int b = 0; b < n_blks; ++b) {
        float d = 0.001f + 0.0005f * ((xorshift32(rng) & 7u) / 7.0f);
        int sum = 0;
        for (int i = 0; i < QK8_1; ++i) {
            int8_t q = (int8_t)((int)(xorshift32(rng) & 0x1Fu) - 16);
            blks[b].qs[i] = q;
            sum += q;
        }
        blks[b].ds = __floats2half2_rn(d, d * (float)sum);
    }
}

static const char* arch_name(int major, int minor) {
    if (major == 8 && minor == 6) return "sm_86 (Ampere)";
    if (major == 8 && minor == 9) return "sm_89 (Ada)";
    if (major == 12 && minor == 0) return "sm_120a (Blackwell)";
    if (major == 12 && minor == 1) return "sm_121a (GB10)";
    return "unknown";
}

static void print_arch() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        printf("SKIP: bench_grouped_moe (no CUDA device available)\n");
        return;
    }
    // Reject mixed architectures: timings from different architectures are not
    // comparable, so a multi-arch host is an error rather than a silent average.
    int ref_major = -1, ref_minor = -1;
    bool mixed = false;
    for (int d = 0; d < count; ++d) {
        cudaDeviceProp p{};
        CHECK_CUDA(cudaGetDeviceProperties(&p, d));
        if (ref_major < 0) { ref_major = p.major; ref_minor = p.minor; }
        else if (p.major != ref_major || p.minor != ref_minor) mixed = true;
    }
    if (mixed) {
        fprintf(stderr, "FAIL: mixed architectures across %d visible CUDA devices; "
                        "benchmark one architecture at a time via CUDA_VISIBLE_DEVICES\n", count);
        std::exit(1);
    }
    cudaDeviceProp p{};
    CHECK_CUDA(cudaGetDeviceProperties(&p, 0));
    printf("ARCH: %s (%d.%d) device 0: %s\n", arch_name(p.major, p.minor), p.major, p.minor, p.name);
}

static uint64_t fnv1a(const void* data, size_t bytes, uint64_t h = 1469598103934665603ull) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < bytes; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

struct Timer {
    cudaEvent_t start{}, stop{};
    Timer() { CHECK_CUDA(cudaEventCreate(&start)); CHECK_CUDA(cudaEventCreate(&stop)); }
    ~Timer() { cudaEventDestroy(start); cudaEventDestroy(stop); }
    template <class F>
    float median_ms(F launch) {
        for (int i = 0; i < 5; ++i) launch();
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> ms;
        ms.reserve(N_ITER);
        for (int i = 0; i < N_ITER; ++i) {
            CHECK_CUDA(cudaEventRecord(start));
            launch();
            CHECK_CUDA(cudaEventRecord(stop));
            CHECK_CUDA(cudaEventSynchronize(stop));
            float t = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&t, start, stop));
            ms.push_back(t);
        }
        std::sort(ms.begin(), ms.end());
        return ms[ms.size() / 2];
    }
};

struct TileResult {
    std::string name;
    bool current = false;
    float median_ms = 0.0f;
    bool outputs_match = false;
    bool ids_match = false;
};

// Comparison for quantized Gate+Up output. Tiles group tokens differently, so
// fp32 accumulation order may change the last bit of the int8 payload; compare
// dequantized values with the same 1e-3 tolerance the engine tests use, and
// reject NaN/Inf or permuted positions outright.
static bool same_inter_q8(const std::vector<block_q8_1>& a, const std::vector<block_q8_1>& b,
                          int* bad, float* max_abs_err) {
    *bad = 0;
    *max_abs_err = 0.0f;
    if (a.size() != b.size()) { *bad = -1; return false; }
    for (size_t i = 0; i < a.size(); ++i) {
        float ad = __low2float(a[i].ds), bd = __low2float(b[i].ds);
        if (!std::isfinite(ad) || !std::isfinite(bd)) { ++(*bad); continue; }
        for (int j = 0; j < QK8_1; ++j) {
            float err = std::fabs(ad * a[i].qs[j] - bd * b[i].qs[j]);
            *max_abs_err = std::max(*max_abs_err, err);
        }
    }
    return *bad == 0 && *max_abs_err < 1e-3f;
}

static bool same_part8(const std::vector<float>& a, const std::vector<float>& b, int* bad) {
    *bad = 0;
    if (a.size() != b.size()) { *bad = -1; return false; }
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { if (++(*bad) > 4) return false; continue; }
        if (std::fabs(a[i] - b[i]) > 1e-4f * std::max(1.0f, std::fabs(b[i]))) {
            if (++(*bad) > 4) return false;
        }
    }
    return *bad == 0;
}

// Expert grouping fingerprint: changed expert IDs (or a changed sort order)
// invalidates a tile even when the numerics happen to match.
static uint64_t group_hash(const std::vector<int>& exp_off, const std::vector<int>& act,
                           int n_act, const std::vector<int>& tok, const std::vector<int>& slot) {
    uint64_t h = fnv1a(exp_off.data(), exp_off.size() * sizeof(int));
    h = fnv1a(act.data(), (size_t)n_act * sizeof(int), h);
    h = fnv1a(tok.data(), tok.size() * sizeof(int), h);
    h = fnv1a(slot.data(), slot.size() * sizeof(int), h);
    return h;
}

// CPU-only regression checks for the opt-in workloads, including the negative
// mismatch paths. Run with --self-test before any CUDA device is touched.
static int run_self_test() {
    int checks = 0;
    auto expect = [&](bool cond, const char* what) {
        ++checks;
        if (!cond) { fprintf(stderr, "SELF-TEST FAIL: %s\n", what); std::exit(1); }
    };
    const int B = N_TOKENS, K = TOP_K, E = N_ACT_EXP;
    std::vector<int> a, b;

    // Default workload must stay byte-identical to the original formula.
    fill_topk_ids(Workload::Default, DEFAULT_SEED, B, K, E, a);
    bool same = true;
    for (int t = 0; t < B; ++t)
        for (int k = 0; k < K; ++k) same = same && a[(size_t)t * K + k] == (k * 3 + t * 5) % E;
    expect(same, "default workload changed");

    // Every workload, including seed 0, is reproducible, duplicate-free per
    // token, and keeps its promised shape.
    for (Workload w : {Workload::Default, Workload::Skewed, Workload::Sparse}) {
        for (uint32_t seed : {0u, 1234u}) {
            fill_topk_ids(w, seed, B, K, E, a);
            fill_topk_ids(w, seed, B, K, E, b);
            expect(a == b, "workload not reproducible for a fixed seed");
            RoutingStats s;
            expect(routing_stats(a, E, K, s), "workload has an out-of-range or duplicate expert id");
            expect(workload_shape_ok(w, s, E), "workload shape not honored");
        }
    }
    // Seed 0 must not silently alias the default seed.
    fill_topk_ids(Workload::Skewed, 0u, B, K, E, a);
    fill_topk_ids(Workload::Skewed, DEFAULT_SEED, B, K, E, b);
    expect(a != b, "seed 0 silently mapped to the default seed");

    // Negative: a routing that breaks the sparse shape, range or per-token
    // uniqueness is rejected.
    fill_topk_ids(Workload::Sparse, 1234u, B, K, E, a);
    RoutingStats s;
    b = a;
    for (size_t i = 0; i < b.size(); ++i) b[i] = (int)(i % (size_t)(SPARSE_ACTIVE_EXPERTS + 1));
    expect(routing_stats(b, E, K, s) && !workload_shape_ok(Workload::Sparse, s, E),
           "negative: non-sparse routing accepted");
    b = a;
    b[0] = E;
    expect(!routing_stats(b, E, K, s), "negative: out-of-range expert accepted");
    b = a;
    b[1] = b[0];
    expect(!routing_stats(b, E, K, s), "negative: duplicate expert id per token accepted");

    // Negative: changed expert ids must change the grouping fingerprint.
    std::vector<int> off = {0, 3, 6}, act = {1, 4}, tok = {0, 1, 2}, slot = {0, 0, 1};
    uint64_t h0 = group_hash(off, act, 2, tok, slot);
    act[0] = 2;
    expect(group_hash(off, act, 2, tok, slot) != h0, "negative: routing hash ignored changed expert");

    printf("SELF-TEST: PASS (%d checks)\n", checks);
    return 0;
}

void run_bench(Workload workload, uint32_t seed) {
    constexpr int B = N_TOKENS;
    constexpr int ASSIGN = B * TOP_K;
    constexpr int NKB = HIDDEN_SIZE / QK_K;                     // q4_K blocks per HIDDEN_SIZE row
    constexpr size_t G_RB = (size_t)NKB * sizeof(block_q4_K);   // gate/up row bytes
    constexpr size_t UP_OFF = (size_t)MOE_INTER * G_RB;
    constexpr size_t EXP_BYTES = UP_OFF + (size_t)MOE_INTER * G_RB;
    constexpr size_t DN_RB = (size_t)(MOE_INTER / QK_K) * sizeof(block_q4_K);
    constexpr size_t DN_EXP_BYTES = (size_t)HIDDEN_SIZE * DN_RB;

    uint32_t rng = DEFAULT_SEED;

    // Synthetic expert weights, deterministic and only for routed experts.
    std::vector<uint8_t> h_gu_blobs((size_t)N_ACT_EXP * EXP_BYTES, 0);
    std::vector<uint8_t> h_dn_blobs((size_t)N_ACT_EXP * DN_EXP_BYTES, 0);
    for (int e = 0; e < N_ACT_EXP; ++e) {
        uint8_t* base = h_gu_blobs.data() + (size_t)e * EXP_BYTES;
        for (int r = 0; r < MOE_INTER; ++r) {
            fill_synthetic_q4_K(reinterpret_cast<block_q4_K*>(base + (size_t)r * G_RB), NKB, rng);
            fill_synthetic_q4_K(reinterpret_cast<block_q4_K*>(base + UP_OFF + (size_t)r * G_RB), NKB, rng);
        }
        uint8_t* dn = h_dn_blobs.data() + (size_t)e * DN_EXP_BYTES;
        for (int r = 0; r < HIDDEN_SIZE; ++r) {
            fill_synthetic_q4_K(reinterpret_cast<block_q4_K*>(dn + (size_t)r * DN_RB),
                                (int)(DN_RB / sizeof(block_q4_K)), rng);
        }
    }

    std::vector<block_q8_1> h_x_q8(B * (HIDDEN_SIZE / QK8_1));
    for (int t = 0; t < B; ++t) fill_synthetic_q8_1(&h_x_q8[t * (HIDDEN_SIZE / QK8_1)], HIDDEN_SIZE / QK8_1, rng);

    std::vector<int> h_topk_ids;
    fill_topk_ids(workload, seed, B, TOP_K, N_ACT_EXP, h_topk_ids);
    RoutingStats route_stats;
    CHECK_TRUE(routing_stats(h_topk_ids, N_ACT_EXP, TOP_K, route_stats),
               "routing expert id out of range or duplicated per token");
    CHECK_TRUE(workload_shape_ok(workload, route_stats, N_ACT_EXP), "routing workload shape mismatch");
    printf("ROUTING: %s seed=0x%08x active=%d max=%d assignments=%d\n", workload_name(workload), seed,
           route_stats.active, route_stats.max_count, route_stats.total);

    std::vector<float> h_topk_w(ASSIGN);
    for (int i = 0; i < ASSIGN; ++i) h_topk_w[i] = 0.1f + 0.8f * ((xorshift32(rng) & 1023u) / 1023.0f);

    uint8_t *d_gu_blobs = nullptr, *d_dn_blobs = nullptr;
    const uint8_t **d_gu_ptrs = nullptr, **d_dn_ptrs = nullptr;
    block_q8_1 *d_x_q8 = nullptr, *d_inter = nullptr;
    int *d_topk_ids = nullptr, *d_exp_cnt = nullptr, *d_exp_off = nullptr;
    int *d_act = nullptr, *d_n_act = nullptr, *d_stok = nullptr, *d_slot = nullptr;
    float *d_topk_w = nullptr, *d_part8 = nullptr;

    CHECK_CUDA(cudaMalloc(&d_gu_blobs, h_gu_blobs.size()));
    CHECK_CUDA(cudaMalloc(&d_dn_blobs, h_dn_blobs.size()));
    CHECK_CUDA(cudaMemcpy(d_gu_blobs, h_gu_blobs.data(), h_gu_blobs.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dn_blobs, h_dn_blobs.data(), h_dn_blobs.size(), cudaMemcpyHostToDevice));

    std::vector<const uint8_t*> h_gu_ptrs(NUM_EXPERTS, nullptr), h_dn_ptrs(NUM_EXPERTS, nullptr);
    for (int e = 0; e < N_ACT_EXP; ++e) {
        h_gu_ptrs[e] = d_gu_blobs + (size_t)e * EXP_BYTES;
        h_dn_ptrs[e] = d_dn_blobs + (size_t)e * DN_EXP_BYTES;
    }
    CHECK_CUDA(cudaMalloc(&d_gu_ptrs, NUM_EXPERTS * sizeof(const uint8_t*)));
    CHECK_CUDA(cudaMalloc(&d_dn_ptrs, NUM_EXPERTS * sizeof(const uint8_t*)));
    CHECK_CUDA(cudaMemcpy(d_gu_ptrs, h_gu_ptrs.data(), NUM_EXPERTS * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dn_ptrs, h_dn_ptrs.data(), NUM_EXPERTS * sizeof(const uint8_t*), cudaMemcpyHostToDevice));

    CHECK_CUDA(cudaMalloc(&d_x_q8, h_x_q8.size() * sizeof(block_q8_1)));
    CHECK_CUDA(cudaMemcpy(d_x_q8, h_x_q8.data(), h_x_q8.size() * sizeof(block_q8_1), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_inter, (size_t)ASSIGN * 16 * sizeof(block_q8_1)));
    CHECK_CUDA(cudaMalloc(&d_part8, (size_t)ASSIGN * HIDDEN_SIZE * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_topk_ids, h_topk_ids.size() * sizeof(int)));
    CHECK_CUDA(cudaMemcpy(d_topk_ids, h_topk_ids.data(), h_topk_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_topk_w, h_topk_w.size() * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_topk_w, h_topk_w.data(), h_topk_w.size() * sizeof(float), cudaMemcpyHostToDevice));

    CHECK_CUDA(cudaMalloc(&d_exp_cnt, NUM_EXPERTS * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_exp_off, (NUM_EXPERTS + 1) * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_act, NUM_EXPERTS * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_n_act, sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_stok, ASSIGN * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_slot, ASSIGN * sizeof(int)));

    // Production grouping kernel establishes the expert-ID reference.
    k_moe_group_tokens<<<1, 256>>>(d_topk_ids, B, d_exp_cnt, d_exp_off, d_act, d_n_act, d_stok, d_slot);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<int> h_exp_off(NUM_EXPERTS + 1), h_act(NUM_EXPERTS), h_stok(ASSIGN), h_slot(ASSIGN), h_cnt(NUM_EXPERTS);
    int h_n_act = 0;
    CHECK_CUDA(cudaMemcpy(h_exp_off.data(), d_exp_off, h_exp_off.size() * sizeof(int), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_act.data(), d_act, h_act.size() * sizeof(int), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&h_n_act, d_n_act, sizeof(int), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_stok.data(), d_stok, ASSIGN * sizeof(int), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_slot.data(), d_slot, ASSIGN * sizeof(int), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_cnt.data(), d_exp_cnt, NUM_EXPERTS * sizeof(int), cudaMemcpyDeviceToHost));

    int total = 0;
    for (int e = 0; e < NUM_EXPERTS; ++e) {
        CHECK_TRUE(h_cnt[e] >= 0, "negative expert count");
        CHECK_TRUE(h_exp_off[e] == total, "expert offset mismatch");
        total += h_cnt[e];
    }
    CHECK_TRUE(total == ASSIGN, "expert counts must cover every assignment");
    CHECK_TRUE(h_exp_off[NUM_EXPERTS] == ASSIGN, "final expert offset mismatch");
    for (int i = 0; i < ASSIGN; ++i) {
        CHECK_TRUE(h_stok[i] >= 0 && h_stok[i] < B, "sorted token id out of range");
        CHECK_TRUE(h_slot[i] >= 0 && h_slot[i] < TOP_K, "sorted slot id out of range");
    }
    const uint64_t ref_group = group_hash(h_exp_off, h_act, h_n_act, h_stok, h_slot);
    printf("GROUP: B=%d assignments=%d active_experts=%d hash=0x%016llx\n",
           B, ASSIGN, h_n_act, (unsigned long long)ref_group);

    auto reread_and_check_ids = [&]() {
        std::vector<int> off(NUM_EXPERTS + 1), act(NUM_EXPERTS), st(ASSIGN), sl(ASSIGN);
        int n = 0;
        CHECK_CUDA(cudaMemcpy(off.data(), d_exp_off, off.size() * sizeof(int), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(act.data(), d_act, act.size() * sizeof(int), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&n, d_n_act, sizeof(int), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(st.data(), d_stok, ASSIGN * sizeof(int), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(sl.data(), d_slot, ASSIGN * sizeof(int), cudaMemcpyDeviceToHost));
        return group_hash(off, act, n, st, sl) == ref_group;
    };

    Timer timer;
    const int max_exp = std::min(256, ASSIGN);

    // ---- Gate+Up/SiLU/Q8 tiles ----
    std::vector<block_q8_1> ref_inter((size_t)ASSIGN * 16);
    std::vector<block_q8_1> h_inter((size_t)ASSIGN * 16);
    std::vector<TileResult> gu;
    auto run_gu = [&](const char* name, bool current, auto launch) {
        TileResult r; r.name = name; r.current = current;
        CHECK_CUDA(cudaMemset(d_inter, 0, h_inter.size() * sizeof(block_q8_1)));
        launch();
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_inter.data(), d_inter, h_inter.size() * sizeof(block_q8_1), cudaMemcpyDeviceToHost));
        int bad = 0;
        float err = 0.0f;
        r.outputs_match = gu.empty() ? true : same_inter_q8(h_inter, ref_inter, &bad, &err);
        if (gu.empty()) ref_inter = h_inter;
        r.ids_match = reread_and_check_ids();
        r.median_ms = timer.median_ms([&]() { launch(); });
        gu.push_back(r);
        printf("  GU %-34s median=%.4f ms  %s  outputs=%s(max_abs_err=%.2e) ids=%s\n", name, r.median_ms,
               r.current ? "(current)" : "", r.outputs_match ? "match" : "MISMATCH", err,
               r.ids_match ? "ok" : "CHANGED");
    };
    printf("GU tiles (B=%d, Q4_K, %d blocks/row):\n", B, NKB);
    run_gu("generic_gu_chunk4", false, [&]() {
        k_moe_gu_silu_q8_grouped<GGML_TYPE_Q4_K><<<dim3(max_exp, 16), 128>>>(
            d_gu_ptrs, d_act, d_n_act, d_exp_off, d_stok, d_x_q8, d_inter, G_RB, UP_OFF);
    });
    run_gu("v2_gu_chunk8", false, [&]() {
        k_moe_gu_silu_q8_grouped_v2<GGML_TYPE_Q4_K><<<dim3(max_exp, 16), 256>>>(
            d_gu_ptrs, d_act, d_n_act, d_exp_off, d_stok, d_x_q8, d_inter, G_RB, UP_OFF);
    });
    run_gu("sm121_gu_chunk32", true, [&]() {
        k_moe_gu_silu_q8_grouped_sm121<GGML_TYPE_Q4_K><<<dim3(max_exp, 16), 256>>>(
            d_gu_ptrs, d_act, d_n_act, d_exp_off, d_stok, d_x_q8, d_inter, G_RB, UP_OFF);
    });

    // ---- Down tiles ----
    std::vector<float> ref_part((size_t)ASSIGN * HIDDEN_SIZE);
    std::vector<float> h_part((size_t)ASSIGN * HIDDEN_SIZE);
    std::vector<TileResult> dn;
    auto run_dn = [&](const char* name, bool current, auto launch) {
        TileResult r; r.name = name; r.current = current;
        CHECK_CUDA(cudaMemset(d_part8, 0, h_part.size() * sizeof(float)));
        launch();
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_part.data(), d_part8, h_part.size() * sizeof(float), cudaMemcpyDeviceToHost));
        int bad = 0;
        r.outputs_match = dn.empty() ? true : same_part8(h_part, ref_part, &bad);
        if (dn.empty()) ref_part = h_part;
        r.ids_match = reread_and_check_ids();
        r.median_ms = timer.median_ms([&]() { launch(); });
        dn.push_back(r);
        printf("  DN %-34s median=%.4f ms  %s  outputs=%s ids=%s\n", name, r.median_ms,
               r.current ? "(current)" : "", r.outputs_match ? "match" : "MISMATCH",
               r.ids_match ? "ok" : "CHANGED");
    };
    printf("DN tiles (B=%d, Q4_K):\n", B);
    run_dn("generic_dn", false, [&]() {
        k_moe_down_grouped<GGML_TYPE_Q4_K><<<dim3(256, 256), 128>>>(
            d_dn_ptrs, d_act, d_n_act, d_exp_off, d_stok, d_slot, d_topk_w, d_inter, d_part8, DN_RB, 0);
    });
    run_dn("sm121_dn_rphw1", false, [&]() {
        k_moe_down_grouped_sm121<GGML_TYPE_Q4_K, 1><<<dim3(max_exp, HIDDEN_SIZE / (8 * 1)), 128>>>(
            d_dn_ptrs, d_act, d_n_act, d_exp_off, d_stok, d_slot, d_topk_w, d_inter, d_part8, DN_RB, 0);
    });
    run_dn("sm121_dn_rphw2", true, [&]() {
        k_moe_down_grouped_sm121<GGML_TYPE_Q4_K, 2><<<dim3(max_exp, HIDDEN_SIZE / (8 * 2)), 128>>>(
            d_dn_ptrs, d_act, d_n_act, d_exp_off, d_stok, d_slot, d_topk_w, d_inter, d_part8, DN_RB, 0);
    });
    run_dn("sm121_dn_rphw4", false, [&]() {
        k_moe_down_grouped_sm121<GGML_TYPE_Q4_K, 4><<<dim3(max_exp, HIDDEN_SIZE / (8 * 4)), 128>>>(
            d_dn_ptrs, d_act, d_n_act, d_exp_off, d_stok, d_slot, d_topk_w, d_inter, d_part8, DN_RB, 0);
    });

    // ---- Decision ----
    // A tile is ACCEPTED only when its outputs match and its median latency is
    // lower than the generic production baseline; every candidate is also
    // reported against the current production tile. The run itself is invalid
    // (exit 1) on any output or expert-grouping mismatch.
    bool ok = true;
    auto decide = [&](const std::vector<TileResult>& tiles, const char* op) {
        const TileResult* best = nullptr;
        const TileResult* baseline = nullptr;
        const TileResult* current = nullptr;
        for (const auto& r : tiles) {
            if (r.current) current = &r;
            if (r.name.find("generic") != std::string::npos) baseline = &r;
        }
        if (!current || !baseline) { ok = false; printf("%s: FAIL missing tile\n", op); return; }
        for (const auto& r : tiles) {
            if (!r.outputs_match || !r.ids_match) {
                printf("%s %-34s REJECT (%s)\n", op, r.name.c_str(),
                       !r.outputs_match ? "output mismatch" : "expert ids changed");
                ok = false;
                continue;
            }
            if (!best || r.median_ms < best->median_ms) best = &r;
            bool faster = r.median_ms < baseline->median_ms;
            double vs_generic = r.median_ms > 0 ? baseline->median_ms / r.median_ms : 0.0;
            double vs_current = r.median_ms > 0 ? current->median_ms / r.median_ms : 0.0;
            printf("%s %-34s %s (%s median=%.4f ms vs generic %.4f ms x%.2f, vs current %.4f ms x%.2f)\n",
                   op, r.name.c_str(), faster ? "ACCEPT" : "REJECT", faster ? "lower" : "not lower",
                   r.median_ms, baseline->median_ms, vs_generic, current->median_ms, vs_current);
        }
        printf("%s tuning: current=%s best=%s current_is_best=%s\n", op, current->name.c_str(),
               best ? best->name.c_str() : "none",
               (best && best->name == current->name) ? "yes" : "no");
    };
    decide(gu, "GU");
    decide(dn, "DN");

    printf("RESULT: %s\n", ok ? "PASS" : "FAIL");

    cudaFree(d_gu_blobs); cudaFree(d_dn_blobs); cudaFree(d_gu_ptrs); cudaFree(d_dn_ptrs);
    cudaFree(d_x_q8); cudaFree(d_inter); cudaFree(d_part8); cudaFree(d_topk_ids); cudaFree(d_topk_w);
    cudaFree(d_exp_cnt); cudaFree(d_exp_off); cudaFree(d_act); cudaFree(d_n_act);
    cudaFree(d_stok); cudaFree(d_slot);

    if (!ok) std::exit(1);
}

} // namespace

int main(int argc, char** argv) {
    Workload workload = Workload::Default;
    uint32_t seed = DEFAULT_SEED;
    bool self_test = false;
    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        if (std::strcmp(arg, "--self-test") == 0) {
            self_test = true;
        } else if (std::strncmp(arg, "--workload=", 11) == 0) {
            if (!parse_workload(arg + 11, workload)) {
                fprintf(stderr, "unknown workload '%s'\n", arg + 11);
                return 2;
            }
        } else if (std::strncmp(arg, "--seed=", 7) == 0) {
            seed = (uint32_t)strtoul(arg + 7, nullptr, 0);
        } else {
            fprintf(stderr, "usage: %s [--workload=default|skewed|sparse] [--seed=N] [--self-test]\n",
                    argv[0]);
            return 2;
        }
    }
    if (self_test) return run_self_test();

    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        printf("SKIP: bench_grouped_moe (no CUDA device available)\n");
        return 0;
    }
    print_arch();
    printf("WORKLOAD: %s seed=0x%08x\n", workload_name(workload), seed);
    run_bench(workload, seed);
    return 0;
}
