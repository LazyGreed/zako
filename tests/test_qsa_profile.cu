// Standalone GPU verification for the opt-in QSA phase event profiler
// (engines/zako/csrc/core/engine_iq_forward.cuh, ZAKO_QSA_PHASE_PROF=1).
// Build & Run:
//   nvcc -O2 -std=c++17 -arch=sm_121a tests/test_qsa_profile.cu -o /tmp/test_qsa_profile && /tmp/test_qsa_profile
//
// Covers: overlapped streams preserve per-phase IDs with finite non-negative times;
// missing phases and stale step bindings (drift) are rejected; overflow is distinguished
// from event errors; expected-phase masks name a silently skipped phase; disabled is inert.

#define ZAKO_QSA_PROFILE_STANDALONE 1
#include "../engines/zako/csrc/core/engine_iq_forward.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace q4iq;

#define CHECK(cond)                                                                 \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

static bool has_cuda_device() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        cudaGetLastError();
        return false;
    }
    return true;
}

// Indexer overlap shape: score/top-k run on the indexer stream while staging/attention
// run on the main stream, forked and joined with events exactly like the QSA path.
static void test_overlap() {
    cudaStream_t main_s = nullptr, idx_s = nullptr;
    CHECK(cudaStreamCreateWithFlags(&main_s, cudaStreamNonBlocking) == cudaSuccess);
    CHECK(cudaStreamCreateWithFlags(&idx_s, cudaStreamNonBlocking) == cudaSuccess);
    cudaEvent_t fork = nullptr, join = nullptr;
    CHECK(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming) == cudaSuccess);
    CHECK(cudaEventCreateWithFlags(&join, cudaEventDisableTiming) == cudaSuccess);

    QsaPhaseProfiler prof;
    prof.begin_step(41, true);
    CHECK(cudaEventRecord(fork, main_s) == cudaSuccess);
    CHECK(cudaStreamWaitEvent(idx_s, fork, 0) == cudaSuccess);

    prof.begin(QSA_PHASE_SCORE, idx_s);
    prof.end(QSA_PHASE_SCORE, idx_s);
    prof.begin(QSA_PHASE_STAGE, main_s);
    prof.end(QSA_PHASE_STAGE, main_s);
    prof.begin(QSA_PHASE_TOPK, idx_s);
    prof.end(QSA_PHASE_TOPK, idx_s);
    prof.begin(QSA_PHASE_ATTN, main_s);
    prof.end(QSA_PHASE_ATTN, main_s);

    CHECK(cudaEventRecord(join, idx_s) == cudaSuccess);
    CHECK(cudaStreamWaitEvent(main_s, join, 0) == cudaSuccess);
    CHECK(cudaStreamSynchronize(main_s) == cudaSuccess);
    CHECK(cudaStreamSynchronize(idx_s) == cudaSuccess);

    QsaProfileReport r = prof.collect(41);
    CHECK(r.status == QSA_PROFILE_OK);
    CHECK(r.step == 41);
    CHECK(r.n_samples == 4);
    const int expected[4] = {QSA_PHASE_SCORE, QSA_PHASE_STAGE, QSA_PHASE_TOPK, QSA_PHASE_ATTN};
    for (int i = 0; i < r.n_samples; ++i) {
        CHECK(r.samples[i].id == i);  // IDs preserved despite overlap
        CHECK(r.samples[i].phase == expected[i]);
        CHECK(r.samples[i].step == 41);
        CHECK(r.samples[i].valid);
        CHECK(std::isfinite(r.samples[i].ms));
        CHECK(r.samples[i].ms >= 0.0f);
    }
    for (int p = 0; p < QSA_PHASE_COUNT; ++p) {
        CHECK(r.totals[p].count == 1);
        CHECK(std::isfinite(r.totals[p].total_ms));
        CHECK(r.totals[p].total_ms >= 0.0f);
    }

    cudaEventDestroy(fork);
    cudaEventDestroy(join);
    cudaStreamDestroy(main_s);
    cudaStreamDestroy(idx_s);
}

// A started phase with no stop must be rejected by name.
static void test_missing_phase() {
    QsaPhaseProfiler prof;
    prof.begin_step(7, true);
    prof.begin(QSA_PHASE_SCORE, nullptr);
    prof.end(QSA_PHASE_SCORE, nullptr);
    prof.begin(QSA_PHASE_TOPK, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    QsaProfileReport r = prof.collect(7);
    CHECK(r.status == QSA_PROFILE_MISSING_PHASE);
    CHECK(r.phase != nullptr && std::strcmp(r.phase, "topk") == 0);
}

// A phase declared as expected but never recorded must be rejected by name.
static void test_expected_phase_missing() {
    QsaPhaseProfiler prof;
    prof.begin_step(9, true);
    prof.expect(QSA_PHASE_TOPK);
    prof.begin(QSA_PHASE_SCORE, nullptr);
    prof.end(QSA_PHASE_SCORE, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    QsaProfileReport r = prof.collect(9);
    CHECK(r.status == QSA_PROFILE_MISSING_PHASE);
    CHECK(r.phase != nullptr && std::strcmp(r.phase, "topk") == 0);
}

// Samples bound to another step must not be accepted as the current step.
static void test_drift() {
    QsaPhaseProfiler prof;
    prof.begin_step(5, true);
    prof.begin(QSA_PHASE_ATTN, nullptr);
    prof.end(QSA_PHASE_ATTN, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    QsaProfileReport r = prof.collect(6);
    CHECK(r.status == QSA_PROFILE_DRIFT);
    CHECK(r.phase != nullptr && std::strcmp(r.phase, "attention") == 0);
}

// Opt-in off: recording is inert and collection reports disabled.
static void test_disabled() {
    QsaPhaseProfiler prof;
    prof.begin_step(3, false);
    prof.begin(QSA_PHASE_SCORE, nullptr);
    prof.end(QSA_PHASE_SCORE, nullptr);
    QsaProfileReport r = prof.collect(3);
    CHECK(!prof.enabled());
    CHECK(r.status == QSA_PROFILE_DISABLED);
    CHECK(r.n_samples == 0);
}

// Negative control: a full sample buffer must report OVERFLOW even when the overflow also
// leaves a later stop unmatched (which would otherwise surface as EVENT_ERROR).
static void test_overflow_precedes_event_error() {
    QsaPhaseProfiler prof;
    prof.begin_step(11, true);
    for (int i = 0; i < QSA_PHASE_MAX_SAMPLES + 4; ++i) {
        prof.begin(QSA_PHASE_SCORE, nullptr);
        prof.end(QSA_PHASE_SCORE, nullptr);
    }
    prof.end(QSA_PHASE_TOPK, nullptr);  // unmatched stop sets the event-error flag
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    QsaProfileReport r = prof.collect(11);
    CHECK(r.status == QSA_PROFILE_OVERFLOW);
}

// Negative control: an unmatched stop without any matching begin is an event error.
static void test_unmatched_stop() {
    QsaPhaseProfiler prof;
    prof.begin_step(12, true);
    prof.end(QSA_PHASE_ATTN, nullptr);
    QsaProfileReport r = prof.collect(12);
    CHECK(r.status == QSA_PROFILE_EVENT_ERROR);
}

// Negative control: expected phases are tracked by mask, so the missing one is named even
// when another expected phase was recorded.
static void test_expected_mask_names_missing() {
    QsaPhaseProfiler prof;
    prof.begin_step(13, true);
    prof.expect(QSA_PHASE_STAGE);
    prof.expect(QSA_PHASE_ATTN);
    prof.begin(QSA_PHASE_STAGE, nullptr);
    prof.end(QSA_PHASE_STAGE, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    QsaProfileReport r = prof.collect(13);
    CHECK(r.status == QSA_PROFILE_MISSING_PHASE);
    CHECK(r.phase != nullptr && std::strcmp(r.phase, "attention") == 0);
}

// Negative control: expect() is inert while the profiler is disabled.
static void test_expect_disabled() {
    QsaPhaseProfiler prof;
    prof.begin_step(14, false);
    prof.expect(QSA_PHASE_SCORE);
    CHECK(!prof.enabled());
    QsaProfileReport r = prof.collect(14);
    CHECK(r.status == QSA_PROFILE_DISABLED);
}

int main() {
    if (!has_cuda_device()) {
        std::printf("SKIP: no CUDA device\n");
        return 0;
    }
    test_overlap();
    test_missing_phase();
    test_expected_phase_missing();
    test_drift();
    test_overflow_precedes_event_error();
    test_unmatched_stop();
    test_expected_mask_names_missing();
    test_expect_disabled();
    test_disabled();
    std::printf("PASS: qsa phase profile (overlap ids/times, missing phase, drift, overflow, disabled)\n");
    return 0;
}
