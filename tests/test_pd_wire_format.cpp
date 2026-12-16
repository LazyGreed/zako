#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "pd_wire_format.hpp"

using namespace zako_pd;

static zako_kv::RadixGdnCheckpoint make_synthetic_gdn(int pos, bool with_idx_tail) {
    zako_kv::RadixGdnCheckpoint ckpt{};
    ckpt.pos = pos;
    ckpt.has_next_tok = true;
    ckpt.next_tok = 151645;
    ckpt.ple_prev[0] = 4242;
    ckpt.ple_prev[1] = 9001;

    ckpt.gdn_state_q8.resize(1024);
    for (size_t i = 0; i < ckpt.gdn_state_q8.size(); ++i) {
        ckpt.gdn_state_q8[i] = static_cast<int8_t>((static_cast<int>(i * 17 + 3) % 255) - 127);
    }
    ckpt.gdn_state_sc.resize(64);
    for (size_t i = 0; i < ckpt.gdn_state_sc.size(); ++i) {
        ckpt.gdn_state_sc[i] = 0.015625f * static_cast<float>(i + 1);
    }
    ckpt.gdn_conv.resize(128);
    for (size_t i = 0; i < ckpt.gdn_conv.size(); ++i) {
        ckpt.gdn_conv[i] = -1.25f + 0.03125f * static_cast<float>(i);
    }
    ckpt.ple_conv.resize(96);
    for (size_t i = 0; i < ckpt.ple_conv.size(); ++i) {
        ckpt.ple_conv[i] = static_cast<uint16_t>(0x3C00U + (i * 7U));
    }
    if (with_idx_tail) {
        ckpt.idx_tail.resize(32);
        for (size_t i = 0; i < ckpt.idx_tail.size(); ++i) {
            ckpt.idx_tail[i] = static_cast<uint16_t>(0x4000U + (i * 13U));
        }
    }
    ckpt.bytes = ckpt.ple_conv.size() * 2 + ckpt.gdn_state_q8.size() +
                 ckpt.gdn_state_sc.size() * sizeof(float) +
                 ckpt.gdn_conv.size() * sizeof(float) +
                 ckpt.idx_tail.size() * 2;
    return ckpt;
}

static bool write_file(const std::string& path, const std::vector<uint8_t>& data) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    return static_cast<bool>(ofs);
}

static bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const std::streamsize sz = ifs.tellg();
    if (sz < 0) return false;
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(out.data()), sz));
}

static void run_unit_tests() {
    // 1. Verify Qwen4-35B-A3B exact page strides (page_tokens = 256, 10 QSA layers).
    assert(qwen4_kv_page_stride_bytes(PdKvMode::BF16) == 5242880ULL);   // 5.0 MiB
    assert(qwen4_kv_page_stride_bytes(PdKvMode::INT8) == 2785280ULL);   // 2.65625 MiB
    assert(qwen4_kv_page_stride_bytes(PdKvMode::NVFP4) == 1474560ULL);  // 1.40625 MiB
    assert(qwen4_kv_page_stride_bytes(PdKvMode::INT4) == 1474560ULL);   // 1.40625 MiB

    // 2. Round-trip across all KV modes with and without GDN checkpoint.
    const PdKvMode modes[] = {PdKvMode::BF16, PdKvMode::INT8, PdKvMode::NVFP4};
    for (PdKvMode mode : modes) {
        const uint32_t num_pages = 4;
        const uint32_t stride = 512;  // synthetic compact stride for fast unit check
        std::vector<uint64_t> hashes = {
            0x1111222233334444ULL, 0x5555666677778888ULL,
            0x9999AAAABBBBCCCCULL, 0xDDDDEEEEFFFF0001ULL
        };
        std::vector<uint8_t> kv(static_cast<size_t>(num_pages) * stride);
        for (size_t i = 0; i < kv.size(); ++i) {
            kv[i] = static_cast<uint8_t>((i * 31 + static_cast<uint8_t>(mode) * 19) & 0xFFU);
        }
        auto ckpt = make_synthetic_gdn(1024, mode != PdKvMode::BF16);

        PdFrameInput in{};
        in.model_hash = hash_model_id("qwen4-35b-a3b");
        in.seq_len = 1024;
        in.kv_mode = mode;
        in.page_tokens = 256;
        in.num_pages = num_pages;
        in.page_stride_bytes = stride;
        in.page_hashes = hashes.data();
        in.kv_pages = kv.data();
        in.gdn_ckpt = &ckpt;

        std::vector<uint8_t> wire;
        std::string err;
        assert(encode_frame(in, wire, &err));

        // Zero-copy view decode
        PdFrameView view{};
        assert(decode_frame_view(wire.data(), wire.size(), view, &err, true));
        assert(view.header.version == kPdWireVersion);
        assert(view.header.kv_mode == static_cast<uint8_t>(mode));
        assert(view.header.seq_len == 1024);
        assert(view.header.num_pages == num_pages);
        assert(view.header.page_stride_bytes == stride);
        assert(view.kv_pages_bytes == kv.size());
        assert(std::memcmp(view.page_hashes, hashes.data(), hashes.size() * sizeof(uint64_t)) == 0);
        assert(std::memcmp(view.kv_pages, kv.data(), kv.size()) == 0);
        assert(view.has_gdn_ckpt);
        assert(view.gdn_header.pos == 1024);
        assert(view.gdn_header.next_tok == 151645);
        assert(view.gdn_header.ple_prev[0] == 4242 && view.gdn_header.ple_prev[1] == 9001);

        // Owned decode
        PdFrameOwned owned{};
        assert(decode_frame_owned(wire.data(), wire.size(), owned, &err, true));
        assert(owned.page_hashes == hashes);
        assert(owned.kv_pages == kv);
        assert(owned.has_gdn_ckpt);
        assert(owned.gdn_ckpt.gdn_state_q8 == ckpt.gdn_state_q8);
        assert(owned.gdn_ckpt.gdn_state_sc == ckpt.gdn_state_sc);
        assert(owned.gdn_ckpt.gdn_conv == ckpt.gdn_conv);
        assert(owned.gdn_ckpt.ple_conv == ckpt.ple_conv);
        assert(owned.gdn_ckpt.idx_tail == ckpt.idx_tail);

        // Bit-flip corruption detection
        std::vector<uint8_t> bad = wire;
        bad[sizeof(PdFrameHeader) + 17] ^= 0x01U;
        PdFrameView bad_view{};
        assert(!decode_frame_view(bad.data(), bad.size(), bad_view, &err, true));
    }

    // 3. KV-only frame (no GDN checkpoint, e.g. Gemma 4 / pure attention).
    {
        std::vector<uint64_t> hashes = {0xCAFEBABE12345678ULL};
        std::vector<uint8_t> kv(256, 0xAB);
        PdFrameInput in{};
        in.model_hash = hash_model_id("gemma4-26b");
        in.seq_len = 256;
        in.kv_mode = PdKvMode::INT8;
        in.page_tokens = 256;
        in.num_pages = 1;
        in.page_stride_bytes = 256;
        in.page_hashes = hashes.data();
        in.kv_pages = kv.data();
        in.gdn_ckpt = nullptr;

        std::vector<uint8_t> wire;
        std::string err;
        assert(encode_frame(in, wire, &err));
        PdFrameView view{};
        assert(decode_frame_view(wire.data(), wire.size(), view, &err, true));
        assert(!view.has_gdn_ckpt);
        assert(view.header.gdn_ckpt_bytes == 0);
    }

    // 4. Full-scale Qwen4-35B-A3B GDN checkpoint + 1-page NVFP4 round-trip size check.
    {
        zako_kv::RadixGdnCheckpoint full_ckpt{};
        full_ckpt.pos = 8192;
        full_ckpt.has_next_tok = true;
        full_ckpt.next_tok = 777;
        full_ckpt.ple_prev[0] = 11;
        full_ckpt.ple_prev[1] = 22;
        constexpr size_t gdn_rows_l = 32ULL * 128ULL;
        constexpr size_t gdn_l = gdn_rows_l * 128ULL;
        constexpr size_t conv_l = 3ULL * kQwen4GdnQkvDim;
        full_ckpt.gdn_state_q8.assign(kQwen4NumGdnLayers * gdn_l, 7);
        full_ckpt.gdn_state_sc.assign(kQwen4NumGdnLayers * gdn_rows_l, 0.25f);
        full_ckpt.gdn_conv.assign(kQwen4NumGdnLayers * conv_l, 0.5f);
        full_ckpt.ple_conv.assign(9ULL * kQwen4HcDim, 0x3C00U);
        full_ckpt.idx_tail.assign(kQwen4NumQsaLayers * 3ULL * 128ULL, 0x3800U);

        const size_t gdn_rec_bytes = full_ckpt.gdn_state_q8.size() + full_ckpt.gdn_state_sc.size() * 4;
        assert(gdn_rec_bytes == 16220160ULL);  // 15.46875 MiB (~15.5 MiB)

        size_t gdn_wire_bytes = 0;
        assert(gdn_section_size(full_ckpt, gdn_wire_bytes));
        assert(gdn_wire_bytes == 64ULL + 19324416ULL);  // 18.43 MiB

        const uint32_t stride = static_cast<uint32_t>(qwen4_kv_page_stride_bytes(PdKvMode::NVFP4));
        std::vector<uint64_t> hashes = {0xA1B2C3D4E5F60708ULL};
        std::vector<uint8_t> kv(stride, 0x5A);

        PdFrameInput in{};
        in.model_hash = hash_model_id("qwen4-35b-a3b");
        in.seq_len = 8192;
        in.kv_mode = PdKvMode::NVFP4;
        in.page_tokens = 256;
        in.num_pages = 1;
        in.page_stride_bytes = stride;
        in.page_hashes = hashes.data();
        in.kv_pages = kv.data();
        in.gdn_ckpt = &full_ckpt;

        std::vector<uint8_t> wire;
        std::string err;
        assert(encode_frame(in, wire, &err));
        PdFrameView view{};
        assert(decode_frame_view(wire.data(), wire.size(), view, &err, true));
        assert(view.header.gdn_ckpt_bytes == gdn_wire_bytes);
        assert(view.kv_pages_bytes == stride);
    }

    std::printf("test_pd_wire_format: ALL C++ UNIT TESTS PASSED\n");
}

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--write") {
        const uint32_t num_pages = 3;
        const uint32_t stride = 1024;
        std::vector<uint64_t> hashes = {0x1020304050607080ULL, 0x8070605040302010ULL, 0xDEADBEEFCAFEBABEULL};
        std::vector<uint8_t> kv(static_cast<size_t>(num_pages) * stride);
        for (size_t i = 0; i < kv.size(); ++i) {
            kv[i] = static_cast<uint8_t>((i * 13 + 7) & 0xFFU);
        }
        auto ckpt = make_synthetic_gdn(768, true);

        PdFrameInput in{};
        in.model_hash = hash_model_id("qwen4-35b-a3b");
        in.seq_len = 768;
        in.kv_mode = PdKvMode::NVFP4;
        in.page_tokens = 256;
        in.num_pages = num_pages;
        in.page_stride_bytes = stride;
        in.page_hashes = hashes.data();
        in.kv_pages = kv.data();
        in.gdn_ckpt = &ckpt;

        std::vector<uint8_t> wire;
        std::string err;
        if (!encode_frame(in, wire, &err) || !write_file(argv[2], wire)) {
            std::fprintf(stderr, "write failed: %s\n", err.c_str());
            return 1;
        }
        return 0;
    }
    if (argc == 3 && std::string(argv[1]) == "--verify") {
        std::vector<uint8_t> wire;
        if (!read_file(argv[2], wire)) {
            std::fprintf(stderr, "read failed\n");
            return 1;
        }
        PdFrameOwned owned{};
        std::string err;
        if (!decode_frame_owned(wire.data(), wire.size(), owned, &err, true)) {
            std::fprintf(stderr, "decode failed: %s\n", err.c_str());
            return 1;
        }
        // Re-encode and ensure bit-exact match
        PdFrameInput in{};
        in.model_hash = owned.header.model_hash;
        in.seq_len = owned.header.seq_len;
        in.kv_mode = static_cast<PdKvMode>(owned.header.kv_mode);
        in.page_tokens = owned.header.page_tokens;
        in.num_pages = owned.header.num_pages;
        in.page_stride_bytes = owned.header.page_stride_bytes;
        in.page_hashes = owned.page_hashes.empty() ? nullptr : owned.page_hashes.data();
        in.kv_pages = owned.kv_pages.empty() ? nullptr : owned.kv_pages.data();
        in.gdn_ckpt = owned.has_gdn_ckpt ? &owned.gdn_ckpt : nullptr;

        std::vector<uint8_t> reencoded;
        if (!encode_frame(in, reencoded, &err)) {
            std::fprintf(stderr, "re-encode failed: %s\n", err.c_str());
            return 1;
        }
        if (reencoded != wire) {
            std::fprintf(stderr, "re-encoded bytes differ from input\n");
            return 1;
        }
        std::printf("OK seq_len=%u pages=%u stride=%u gdn=%llu crc32=0x%08x\n",
                    owned.header.seq_len,
                    owned.header.num_pages,
                    owned.header.page_stride_bytes,
                    static_cast<unsigned long long>(owned.header.gdn_ckpt_bytes),
                    owned.header.payload_crc32);
        return 0;
    }

    run_unit_tests();
    return 0;
}
