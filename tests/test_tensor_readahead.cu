// Host-only test for the opt-in bounded single-buffer read-ahead in
// engines/zako/csrc/core/engine_iq_model_io.cuh.
// Build: nvcc -O2 -std=c++17 -arch=sm_86 tests/test_tensor_readahead.cu -o /tmp/test_tensor_readahead
//
// Covers M6c: the default synchronous reader is unchanged; an opted-in capped
// read delivers exactly the synchronous bytes while the staging buffer stays
// within the cap; a caller cancellation between chunks stops further reads and
// releases staging; an already-cancelled read delivers nothing.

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

#include "../engines/zako/csrc/core/model_format_iq.hpp"

using namespace q4iq;

#define ZAKO_TENSOR_READAHEAD_ONLY
#include "../engines/zako/csrc/core/engine_iq_model_io.cuh"

static int g_failures = 0;

static void expect(bool cond, const char* what) {
    if (!cond) { fprintf(stderr, "FAIL: %s\n", what); ++g_failures; }
}

int main() {
    const std::string path = "/tmp/zako_test_tensor_readahead.q4iq";
    const size_t payload_bytes = 10000;
    const size_t cap = 4096; // three chunks for this payload

    std::vector<uint8_t> payload(payload_bytes);
    for (size_t i = 0; i < payload.size(); ++i) payload[i] = (uint8_t)((i * 37u + 11u) & 0xFFu);

    {
        FILE* f = fopen(path.c_str(), "wb");
        expect(f != nullptr, "create fixture");
        if (!f) return 1;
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
        expect(fwrite(payload.data(), 1, payload.size(), f) == payload.size(), "write payload");
        fclose(f);
    }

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

    // Already-cancelled read delivers nothing; disabled opt-in is synchronous.
    {
        Q4IQFile f;
        f.open(path);
        f.enable_readahead(cap);
        std::vector<uint8_t> out(payload_bytes, 0);
        std::atomic<bool> cancel{true};
        const size_t got = f.read_slice_buffered(f.entry("blob").offset, out.data(), payload_bytes, &cancel);
        expect(got == 0, "pre-cancelled read delivers nothing");
        expect(f.readahead_staging_bytes() == 0, "pre-cancel leaves no staging");
        f.enable_readahead(0);
        f.read_tensor_host("blob", out.data());
        expect(out == payload, "disabling restores the synchronous reader");
        f.close();
    }

    remove(path.c_str());
    if (g_failures != 0) { fprintf(stderr, "%d failure(s)\n", g_failures); return 1; }
    printf("PASS: tensor read-ahead (bounded, opt-in, cancellable)\n");
    return 0;
}
