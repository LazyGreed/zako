#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <unistd.h>
#include <vector>

#include "ple_embed_cpu.hpp"

namespace fs = std::filesystem;

namespace {

void write_bytes(const std::string& path, const void* data, size_t n) {
    std::ofstream ofs(path, std::ios::binary);
    assert(ofs.good());
    ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n));
    assert(ofs.good());
}

void write_safetensors(
    const std::string& path,
    const std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>>& tensors
) {
    std::string hdr = "{";
    size_t off = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& [name, dtype, shape, data] = tensors[i];
        if (i > 0) hdr += ",";
        hdr += "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
        for (size_t j = 0; j < shape.size(); ++j) {
            if (j > 0) hdr += ",";
            hdr += std::to_string(shape[j]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + data.size()) + "]}";
        off += data.size();
    }
    hdr += "}";

    std::ofstream ofs(path, std::ios::binary);
    assert(ofs.good());
    uint64_t hlen = static_cast<uint64_t>(hdr.size());
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& t : tensors) {
        const auto& data = std::get<3>(t);
        if (!data.empty()) {
            ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        }
    }
    assert(ofs.good());
}

struct TempDirGuard {
    std::string dir;
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

} // namespace

int main() {
    setenv("ZAKO_THREADS", "2", 1);
    const std::string tmpdir = "/dev/shm/zako_test_ple_cpu_" + std::to_string(getpid());
    fs::create_directories(tmpdir);
    TempDirGuard guard{tmpdir};

    constexpr int64_t kNumRows = 4096;
    constexpr int kDim = 128;
    constexpr int64_t kEosId = 999999;

    // 1. Steering safetensors: layer_multipliers[3], vocab_sizes[16], offsets[16]
    int64_t mult[3] = {1315423911LL, 2654435761LL, 97531LL};
    int64_t vsizes[16];
    int64_t offsets[16];
    for (int h = 0; h < 16; ++h) {
        vsizes[h] = 256;
        offsets[h] = static_cast<int64_t>(h) * 256;
    }
    auto to_u8 = [](const void* p, size_t n) {
        std::vector<uint8_t> v(n);
        std::memcpy(v.data(), p, n);
        return v;
    };
    write_safetensors(tmpdir + "/steering.safetensors", {
        {"model.language_model.layers.1.ple.ple_embedding.layer_multipliers", "I64", {3}, to_u8(mult, sizeof(mult))},
        {"model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes", "I64", {16}, to_u8(vsizes, sizeof(vsizes))},
        {"model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets", "I64", {16}, to_u8(offsets, sizeof(offsets))},
    });

    // 2. ple_ngram_meta.json + empty ple_ngram_meta.safetensors (single fp16 bucket)
    const std::string meta_json =
        "{\"num_rows\":4096,\"dim\":128,\"block_rows\":4096,\"n_buckets\":1,"
        "\"buckets\":[{\"bucket\":0,\"fmt\":\"fp16\",\"row_bytes\":256,\"byte_offset\":0}]}";
    write_bytes(tmpdir + "/ple_ngram_meta.json", meta_json.data(), meta_json.size());
    write_safetensors(tmpdir + "/ple_ngram_meta.safetensors", {});

    // 3. ple_ngram_index.bin: bucket_ids[4096] = 0, block_prefix[1] = 0
    std::vector<uint8_t> idx_bytes(kNumRows + 4, 0);
    write_bytes(tmpdir + "/ple_ngram_index.bin", idx_bytes.data(), idx_bytes.size());

    // 4. ple_ngram.bin: 4096 rows * 128 uint16_t with unique deterministic bit pattern per (row, col)
    std::vector<uint16_t> bin_rows(static_cast<size_t>(kNumRows) * kDim);
    for (int64_t r = 0; r < kNumRows; ++r) {
        for (int c = 0; c < kDim; ++c) {
            bin_rows[static_cast<size_t>(r) * kDim + c] =
                static_cast<uint16_t>(((r * 17 + c * 31 + 7) & 0x7FFFu) | 0x3C00u);
        }
    }
    write_bytes(tmpdir + "/ple_ngram.bin", bin_rows.data(), bin_rows.size() * sizeof(uint16_t));

    // Open two instances: one for sequential reference, one for batched independent lookup
    lamq::SafetensorsFile st_ref, st_bat;
    st_ref.open(tmpdir + "/steering.safetensors");
    st_bat.open(tmpdir + "/steering.safetensors");
    std::map<std::string, std::vector<float>> empty_luts;

    lamq::FlashPLENgramCPU ple_ref, ple_bat;
    ple_ref.open(tmpdir, st_ref, empty_luts, kEosId);
    ple_bat.open(tmpdir, st_bat, empty_luts, kEosId);

    constexpr int B = 4;
    constexpr int kSteps = 6;
    constexpr int kRowOut = 16 * kDim;

    // Distinct per-slot token sequences; slot 2 injects kEosId at step 2 to test boundary reset
    const int64_t seqs[B][kSteps] = {
        {101, 202, 303, 404, 505, 606},
        {777, 888, 999, 111, 222, 333},
        {42,  43,  kEosId, 44, 45, 46},
        {101, 202, 555, 666, 777, 888}, // shares initial prefix with slot 0 then diverges
    };

    int64_t p0[B], p1[B];
    int64_t ref_p0[B], ref_p1[B];
    for (int b = 0; b < B; ++b) {
        p0[b] = ref_p0[b] = kEosId;
        p1[b] = ref_p1[b] = kEosId;
    }

    std::vector<uint16_t> out_bat(static_cast<size_t>(B) * kRowOut);
    std::vector<uint16_t> out_ref(static_cast<size_t>(B) * kRowOut);

    for (int step = 0; step < kSteps; ++step) {
        int64_t step_toks[B];
        for (int b = 0; b < B; ++b) step_toks[b] = seqs[b][step];

        int overlap_calls = 0;
        ple_bat.lookup_bf16_batch_independent_overlapped(
            step_toks, B, p0, p1, out_bat.data(), [&]() { ++overlap_calls; });
        assert(overlap_calls == 1);

        for (int b = 0; b < B; ++b) {
            ple_ref.set_ctx(ref_p0[b], ref_p1[b]);
            ple_ref.lookup_bf16(&step_toks[b], 1, out_ref.data() + static_cast<size_t>(b) * kRowOut);
            ple_ref.get_ctx(ref_p0[b], ref_p1[b]);
            assert(p0[b] == ref_p0[b]);
            assert(p1[b] == ref_p1[b]);
        }

        // Bit-exact parity across every slot, head, and dim
        for (size_t i = 0; i < out_bat.size(); ++i) {
            assert(out_bat[i] == out_ref[i]);
        }
    }

    // Confirm slot 0 and slot 3 diverged cleanly at step 2+ (no cross-slot contamination)
    // and slot 2 reset cleanly on kEosId.
    assert(p0[2] == 45 && p1[2] == 46);
    assert(p0[0] == 505 && p1[0] == 606);
    assert(p0[3] == 777 && p1[3] == 888);

    std::printf("ALL_PLE_EMBED_CPU_TESTS_PASSED!\n");
    return 0;
}
