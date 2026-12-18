// Deferred CUDA-graph capture for Gemma4 speculative verification shapes.
//
// The production policy (gemma4::VerifyGraphShapeStats) is exercised directly;
// graph capture/replay runs against stable device buffers with a probe kernel
// standing in for forward_device, since a real Gemma4Engine needs model weights.

#include "../engines/zako/csrc/gemma4/zako_gemma4_types.cuh"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_TRUE(cond, msg)                                                    \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));\
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

using gemma4::VerifyGraphShapeStats;

static constexpr int kElems = 1024;

__global__ void shape_probe_kernel(const float* in, float* out, int n, int B) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] * 2.0f + static_cast<float>(B);
}

static void launch_probe(const float* d_in, float* d_out, int B, cudaStream_t stream) {
    shape_probe_kernel<<<kElems / 256, 256, 0, stream>>>(d_in, d_out, kElems, B);
}

// Mirrors forward_verify_batch: capture is requested only while no exec exists,
// and the policy decides whether a shape has earned instantiation.
struct ShapeGraphHarness {
    VerifyGraphShapeStats stats;
    cudaGraphExec_t        exec[9] = {};
    cudaStream_t           stream = nullptr;
    int                    captures  = 0;
    int                    eager_runs = 0;
    int                    replays   = 0;

    void run(int B, const float* d_in, float* d_out) {
        if (exec[B] == nullptr) {
            if (!stats.should_capture(B)) {
                launch_probe(d_in, d_out, B, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                ++eager_runs;
                return;
            }
            cudaGraph_t graph = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            launch_probe(d_in, d_out, B, stream);
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec[B], graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            ++captures;
        }
        CUDA_CHECK(cudaGraphLaunch(exec[B], stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        ++replays;
    }

    void destroy() {
        for (auto& g : exec) {
            if (g) cudaGraphExecDestroy(g);
            g = nullptr;
        }
    }
};

static void test_capture_policy() {
    std::printf("=== Test 1: deferred capture policy ===\n");
    VerifyGraphShapeStats stats;
    CHECK_TRUE(stats.capture_cap == VerifyGraphShapeStats::kMaxCaptures,
               "default cap preserves one graph per in-range shape");
    CHECK_TRUE(stats.should_capture(4), "default policy captures on first sighting");
    CHECK_TRUE(!stats.should_capture(4), "B=4 never requests a second capture");
    CHECK_TRUE(!stats.should_capture(1), "B=1 is not a graph shape");
    CHECK_TRUE(!stats.should_capture(9), "B=9 is not a graph shape");
    CHECK_TRUE(stats.captures == 1, "default policy counts the single capture");

    VerifyGraphShapeStats deferred;
    deferred.defer_capture = true;
    for (int B = 2; B <= 8; ++B) {
        CHECK_TRUE(!deferred.should_capture(B), "first sighting of every shape stays eager");
    }
    CHECK_TRUE(deferred.should_capture(4), "second sighting of common B=4 captures");
    for (int i = 0; i < 8; ++i) {
        CHECK_TRUE(!deferred.should_capture(4), "B=4 never requests a second capture");
    }
    CHECK_TRUE(!deferred.should_capture(1), "B=1 is not a graph shape");
    CHECK_TRUE(!deferred.should_capture(9), "B=9 is not a graph shape");
    CHECK_TRUE(deferred.sightings[4] == 2, "B=4 sightings stop after capture request");
}

static void test_capture_cap_policy() {
    std::printf("=== Test 2: capture cap bounds graph memory ===\n");
    VerifyGraphShapeStats capped;
    capped.defer_capture = true;
    capped.capture_cap   = 2;
    for (int B = 2; B <= 8; ++B) {
        CHECK_TRUE(!capped.should_capture(B), "first sighting stays eager under cap");
    }
    CHECK_TRUE(capped.should_capture(2), "B=2 captures within cap");
    CHECK_TRUE(capped.should_capture(3), "B=3 captures within cap");
    CHECK_TRUE(capped.captures == 2, "cap is reached exactly");
    for (int B = 4; B <= 8; ++B) {
        for (int i = 0; i < 3; ++i) {
            CHECK_TRUE(!capped.should_capture(B), "shape beyond cap falls back eagerly");
        }
        CHECK_TRUE(capped.sightings[B] == 1, "capped-out shape stops accumulating sightings");
    }
    CHECK_TRUE(!capped.should_capture(2), "captured shape never re-captures");
    CHECK_TRUE(capped.captures == 2, "cap is never exceeded");

    VerifyGraphShapeStats zero;
    zero.capture_cap = 0;
    CHECK_TRUE(!zero.should_capture(4), "zero cap allows no captures");
    CHECK_TRUE(zero.captures == 0, "zero cap keeps capture count at zero");
    CHECK_TRUE(zero.sightings[4] == 0, "zero cap does not accumulate sightings");

    VerifyGraphShapeStats misses;
    misses.defer_capture = true;
    misses.capture_cap   = 1;
    CHECK_TRUE(!misses.should_capture(1), "B=1 is not a graph shape");
    CHECK_TRUE(!misses.should_capture(9), "B=9 is not a graph shape");
    CHECK_TRUE(!misses.should_capture(2), "first B=2 sighting stays eager");
    CHECK_TRUE(misses.should_capture(2), "out-of-range misses did not consume the cap");
}

static void fill_host(std::vector<float>& v, unsigned seed) {
    unsigned x = seed;
    for (float& f : v) {
        x = x * 1664525u + 1013904223u;
        f = static_cast<float>(static_cast<int>(x >> 8) % 2001 - 1000) * 0.125f;
    }
}

static bool buffers_equal(const std::vector<float>& a, const std::vector<float>& b) {
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

static void test_common_shape_captures_once_and_replays(float* d_in, float* d_out, float* d_ref) {
    std::printf("=== Test 3: common B=4 captures once and replays ===\n");
    std::vector<float> h_in(kElems), h_out(kElems), h_ref(kElems);
    fill_host(h_in, 12345);
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), kElems * sizeof(float), cudaMemcpyHostToDevice));

    ShapeGraphHarness h;
    h.stats.defer_capture = true;
    CUDA_CHECK(cudaStreamCreate(&h.stream));
    launch_probe(d_in, d_ref, 4, h.stream);
    CUDA_CHECK(cudaStreamSynchronize(h.stream));
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, kElems * sizeof(float), cudaMemcpyDeviceToHost));

    h.run(4, d_in, d_out);
    CHECK_TRUE(h.captures == 0 && h.eager_runs == 1, "first B=4 stays eager");
    h.run(4, d_in, d_out);
    CHECK_TRUE(h.captures == 1 && h.replays == 1, "second B=4 captures once");
    for (int i = 0; i < 4; ++i) h.run(4, d_in, d_out);
    CHECK_TRUE(h.captures == 1 && h.replays == 5, "later B=4 calls replay, no extra captures");

    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, kElems * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_TRUE(buffers_equal(h_out, h_ref), "B=4 replay matches eager logits exactly");
    h.destroy();
    CUDA_CHECK(cudaStreamDestroy(h.stream));
}

static void test_rare_shape_stays_eager(float* d_in, float* d_out, float* d_ref) {
    std::printf("=== Test 4: first rare B=7 stays eager ===\n");
    std::vector<float> h_out(kElems), h_ref(kElems);
    ShapeGraphHarness h;
    h.stats.defer_capture = true;
    CUDA_CHECK(cudaStreamCreate(&h.stream));
    launch_probe(d_in, d_ref, 7, h.stream);
    CUDA_CHECK(cudaStreamSynchronize(h.stream));
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, kElems * sizeof(float), cudaMemcpyDeviceToHost));

    h.run(7, d_in, d_out);
    CHECK_TRUE(h.captures == 0 && h.replays == 0 && h.eager_runs == 1,
               "first B=7 executes eagerly with zero captures");
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, kElems * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_TRUE(buffers_equal(h_out, h_ref), "eager B=7 logits match reference exactly");

    h.run(7, d_in, d_out);
    CHECK_TRUE(h.captures == 1, "recurring B=7 captures exactly once");
    h.run(7, d_in, d_out);
    CHECK_TRUE(h.captures == 1 && h.replays == 2, "later B=7 calls replay, no extra captures");
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, kElems * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_TRUE(buffers_equal(h_out, h_ref), "B=7 replay has no logit drift");
    h.destroy();
    CUDA_CHECK(cudaStreamDestroy(h.stream));
}

static void test_capture_cap_falls_back_to_eager(float* d_in, float* d_out, float* d_ref) {
    std::printf("=== Test 5: cap exhaustion falls back to eager ===\n");
    std::vector<float> h_out(kElems), h_ref(kElems);
    ShapeGraphHarness h;
    h.stats.defer_capture = true;
    h.stats.capture_cap   = 1;
    CUDA_CHECK(cudaStreamCreate(&h.stream));

    h.run(5, d_in, d_out);
    CHECK_TRUE(h.captures == 0 && h.eager_runs == 1, "first B=5 stays eager");
    h.run(5, d_in, d_out);
    CHECK_TRUE(h.captures == 1, "B=5 captures and spends the only slot");

    h.run(6, d_in, d_out);
    h.run(6, d_in, d_out);
    h.run(6, d_in, d_out);
    CHECK_TRUE(h.captures == 1 && h.eager_runs == 4, "B=6 stays eager after cap");
    CHECK_TRUE(h.exec[6] == nullptr, "no graph allocated beyond cap");
    CHECK_TRUE(h.stats.captures == 1, "policy count never exceeds the cap");

    launch_probe(d_in, d_ref, 6, h.stream);
    CUDA_CHECK(cudaStreamSynchronize(h.stream));
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, kElems * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, kElems * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_TRUE(buffers_equal(h_out, h_ref), "fallback eager output matches reference exactly");

    h.run(5, d_in, d_out);
    CHECK_TRUE(h.captures == 1 && h.replays == 2, "captured shape still replays");
    h.destroy();
    CUDA_CHECK(cudaStreamDestroy(h.stream));
}

int main() {
    // Host-only policy assertions must run on GPU-less hosts too.
    test_capture_policy();
    test_capture_cap_policy();

    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("[SKIP] no CUDA device available\n");
        return 0;
    }
    CUDA_CHECK(cudaSetDevice(0));

    float* d_in  = nullptr;
    float* d_out = nullptr;
    float* d_ref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, kElems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, kElems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref, kElems * sizeof(float)));

    test_common_shape_captures_once_and_replays(d_in, d_out, d_ref);
    test_rare_shape_stays_eager(d_in, d_out, d_ref);
    test_capture_cap_falls_back_to_eager(d_in, d_out, d_ref);

    CUDA_CHECK(cudaFree(d_ref));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_in));
    std::printf("[PASS] gemma4 graph shapes\n");
    return 0;
}
