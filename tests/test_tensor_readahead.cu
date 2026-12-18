// Host-only test for the opt-in bounded single-buffer read-ahead in
// engines/zako/csrc/core/engine_iq_model_io.cuh.
// Build: nvcc -O2 -std=c++17 -arch=sm_86 tests/test_tensor_readahead.cu -o /tmp/test_tensor_readahead
//
// Covers M6c: the default synchronous reader is unchanged; an opted-in capped
// read delivers exactly the synchronous bytes while the staging buffer stays
// within the cap (capacity included, even when the cap is raised); a caller
// cancellation between chunks stops further reads and releases staging; an
// already-cancelled read delivers nothing and frees primed staging; a
// zero-length read stages nothing; a truncated data section still terminates
// through the short-read path in both modes.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "../engines/zako/csrc/core/model_format_iq.hpp"

using namespace q4iq;

#define ZAKO_TENSOR_READAHEAD_ONLY
#include "../engines/zako/csrc/core/engine_iq_model_io.cuh"

static int g_failures = 0;

static void expect(bool cond, const char* what) {
    if (!cond) { fprintf(stderr, "FAIL: %s\n", what); ++g_failures; }
}

// Tensor table claims payload.size(); the data section stores only `stored`
// bytes, so stored < payload.size() produces a short-read fixture.
static void write_fixture(const std::string& path, const std::vector<uint8_t>& payload, size_t stored) {
    FILE* f = fopen(path.c_str(), "wb");
    expect(f != nullptr, "create fixture");
    if (!f) return;
    Q4IQHeader hdr{};
    hdr.magic = Q4IQ_MAGIC;
    hdr.version = Q4IQ_VERSION;
    hdr.n_tensors = 1;
    hdr.data_offset = sizeof(Q4IQHeader) + sizeof(Q4IQTensorEntry);
    hdr.total_size = hdr.data_offset + payload.size();
    Q4IQTensorEntry ent{};
    memset(&ent, 0, sizeof(ent));
    strcpy(ent.name, "blob");
    ent.offset = hdr.data_offset;
    ent.nbytes = payload.size();
    ent.ggml_type = GGML_TYPE_BF16;
    ent.ndim = 1;
    ent.shape[0] = (int64_t)(payload.size() / 2);
    expect(fwrite(&hdr, sizeof(hdr), 1, f) == 1, "write header");
    expect(fwrite(&ent, sizeof(ent), 1, f) == 1, "write tensor table");
    expect(fwrite(payload.data(), 1, stored, f) == stored, "write payload");
    fclose(f);
}

#if defined(__linux__)
// The reader exits(1) on a short read, so run it in a child and inspect the
// status. The child returns 0 only if the read completed.
static int read_exit_code(const std::string& path, size_t nbytes, bool readahead) {
    fflush(nullptr);
    const pid_t pid = fork();
    if (pid == 0) {
        if (!freopen("/dev/null", "w", stderr)) _exit(2);
        Q4IQFile f;
        f.open(path);
        if (readahead) f.enable_readahead(4096);
        std::vector<uint8_t> out(nbytes, 0);
        f.read_tensor_host("blob", out.data());
        _exit(0);
    }
    if (pid < 0) return -1;
    int status = 0;
    if (waitpid(pid, &status, 0) != pid) return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}
#endif

int main() {
    const std::string path = "/tmp/zako_test_tensor_readahead.q4iq";
    const std::string short_path = "/tmp/zako_test_tensor_readahead_short.q4iq";
    const size_t payload_bytes = 10000;
    const size_t cap = 4096; // three chunks for this payload: 4096, 4096, 1808

    std::vector<uint8_t> payload(payload_bytes);
    for (size_t i = 0; i < payload.size(); ++i) payload[i] = (uint8_t)((i * 37u + 11u) & 0xFFu);
    write_fixture(path, payload, payload.size());
    write_fixture(short_path, payload, payload.size() - 100);

    // Default path: read-ahead stays off and the synchronous bytes are exact.
    {
        Q4IQFile f;
        f.open(path);
        std::vector<uint8_t> out(payload_bytes, 0);
        f.read_tensor_host("blob", out.data());
        expect(out == payload, "default synchronous read is exact");
        expect(!f.readahead_enabled(), "read-ahead is opt-in");
        expect(f.readahead_staging_bytes() == 0, "no staging without opt-in");
        f.close();
    }

    // Opted in: same bytes as synchronous, staging bounded by the cap.
    {
        Q4IQFile f;
        f.open(path);
        f.enable_readahead(cap);
        std::vector<uint8_t> out(payload_bytes, 0);
        f.read_tensor_host("blob", out.data());
        expect(out == payload, "capped read matches synchronous bytes");
        expect(f.readahead_staging_bytes() == cap, "staging bounded by cap");
        f.enable_readahead(payload_bytes * 2); // cap above the payload
        out.assign(payload_bytes, 0);
        f.read_tensor_host("blob", out.data());
        expect(out == payload, "cap above payload still exact");
        expect(f.readahead_staging_bytes() == payload_bytes, "single chunk when cap covers payload");
        f.close();
    }

    // Zero-length read: succeeds without touching the staging buffer.
    {
        Q4IQFile f;
        f.open(path);
        f.enable_readahead(cap);
        std::vector<uint8_t> out(1, 0xEE);
        const size_t got = f.read_slice_buffered_until(
            f.entry("blob").offset, out.data(), 0, [] { return false; });
        expect(got == 0, "zero-length read delivers nothing");
        expect(out[0] == 0xEE, "zero-length read leaves the destination alone");
        expect(f.readahead_staging_bytes() == 0, "zero-length read stages nothing");
        f.close();
    }

    // Mid-read cancellation: stops after the first chunk and frees staging.
    {
        Q4IQFile f;
        f.open(path);
        f.enable_readahead(cap);
        std::vector<uint8_t> out(payload_bytes, 0xEE);
        int polls = 0;
        const size_t got = f.read_slice_buffered_until(
            f.entry("blob").offset, out.data(), payload_bytes,
            [&polls] { return ++polls > 1; });
        expect(got == cap, "cancel after first chunk delivers one chunk");
        expect(polls == 2, "cancellation polled between chunks");
        expect(std::equal(out.begin(), out.begin() + (size_t)got, payload.begin()),
               "delivered prefix matches the file");
        expect(f.readahead_staging_bytes() == 0, "cancel frees staging");
        out.assign(payload_bytes, 0);
        f.read_tensor_host("blob", out.data());
        expect(out == payload, "reader recovers after cancellation");
        f.close();
    }

    // Cancellation after two chunks delivers exactly the two-chunk prefix.
    {
        Q4IQFile f;
        f.open(path);
        f.enable_readahead(cap);
        std::vector<uint8_t> out(payload_bytes, 0);
        int polls = 0;
        const size_t got = f.read_slice_buffered_until(
            f.entry("blob").offset, out.data(), payload_bytes,
            [&polls] { return ++polls > 2; });
        expect(got == 2 * cap, "cancel after two chunks delivers two chunks");
        expect(polls == 3, "cancellation polled once per chunk boundary");
        expect(std::equal(out.begin(), out.begin() + (size_t)got, payload.begin()),
               "two-chunk prefix matches the file");
        expect(f.readahead_staging_bytes() == 0, "two-chunk cancel frees staging");
        f.close();
    }

    // Strict cap: capacity never exceeds the configured cap, even when the
    // high-water size grows past the previous allocation.
    {
        Q4IQFile f;
        f.open(path);
        f.enable_readahead(cap);
        std::vector<uint8_t> out(payload_bytes, 0);
        f.read_tensor_host("blob", out.data());
        expect(f.readahead_staging_capacity() <= cap, "staging capacity bounded by cap");
        const size_t raised = cap + 1904; // a plain resize from 4096 would grow to 8192
        f.enable_readahead(raised);
        out.assign(payload_bytes, 0);
        f.read_tensor_host("blob", out.data());
        expect(out == payload, "raised-cap read is exact");
        expect(f.readahead_staging_bytes() == raised, "staging size follows the raised cap");
        expect(f.readahead_staging_capacity() <= raised, "raised cap strictly bounds capacity");
        f.close();
    }

    // Already-cancelled read delivers nothing and frees primed staging;
    // disabled opt-in is synchronous.
    {
        Q4IQFile f;
        f.open(path);
        f.enable_readahead(cap);
        std::vector<uint8_t> out(payload_bytes, 0);
        f.read_tensor_host("blob", out.data()); // prime staging
        expect(f.readahead_staging_bytes() == cap, "staging primed before pre-cancel");
        std::atomic<bool> cancel{true};
        const size_t got = f.read_slice_buffered(f.entry("blob").offset, out.data(), payload_bytes, &cancel);
        expect(got == 0, "pre-cancelled read delivers nothing");
        expect(f.readahead_staging_bytes() == 0, "pre-cancel frees primed staging");
        f.enable_readahead(0);
        f.read_tensor_host("blob", out.data());
        expect(out == payload, "disabling restores the synchronous reader");
        f.close();
    }

#if defined(__linux__)
    // Negative case: a truncated data section must still terminate through the
    // short-read path, synchronous and read-ahead alike, while intact reads
    // return normally.
    {
        expect(read_exit_code(short_path, payload_bytes, false) == 1, "sync short read exits 1");
        expect(read_exit_code(short_path, payload_bytes, true) == 1, "read-ahead short read exits 1");
        expect(read_exit_code(path, payload_bytes, false) == 0, "intact sync read returns");
        expect(read_exit_code(path, payload_bytes, true) == 0, "intact read-ahead read returns");
    }
#endif

    remove(path.c_str());
    remove(short_path.c_str());
    if (g_failures != 0) { fprintf(stderr, "%d failure(s)\n", g_failures); return 1; }
    printf("PASS: tensor read-ahead (bounded, opt-in, cancellable)\n");
    return 0;
}
