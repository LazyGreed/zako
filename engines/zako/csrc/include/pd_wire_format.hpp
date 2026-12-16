#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "radix_kv_tree.hpp"

namespace zako_pd {

static constexpr std::array<uint8_t, 4> kPdWireMagic = {'Z', 'K', 'P', 'D'};
static constexpr uint16_t kPdWireVersion = 1;
static constexpr uint32_t kDefaultPageTokens = 256;
static constexpr uint32_t kQwen4NumQsaLayers = 10;
static constexpr uint32_t kQwen4NumGdnLayers = 30;
static constexpr uint32_t kQwen4HcDim = 8192;
static constexpr uint32_t kQwen4GdnQkvDim = 8192;

static constexpr uint8_t kFlagHasGdnCkpt = 1U << 0;

// Matches Qwen4IQEngine::kv_mode in engines/zako/csrc/core/engine_iq_kv_cache.cuh
// and kernels_iq_sm86_attn.cuh: 0=BF16, 1=INT8 (block-32), 2=INT4 (block-32), 3=NVFP4 (block-32).
enum class PdKvMode : uint8_t {
    BF16 = 0,
    INT8 = 1,
    INT4 = 2,
    NVFP4 = 3,
};

inline bool is_valid_kv_mode(uint8_t mode) noexcept {
    return mode <= static_cast<uint8_t>(PdKvMode::NVFP4);
}

inline size_t qwen4_kv_data_bytes_per_page(PdKvMode mode, uint32_t page_tokens = kDefaultPageTokens) noexcept {
    const size_t pt = static_cast<size_t>(page_tokens);
    switch (mode) {
        case PdKvMode::BF16:  return pt * 2ULL * 256ULL * 2ULL;  // 256 KiB @ 256 tok
        case PdKvMode::INT8:  return pt * 2ULL * 256ULL * 1ULL;  // 128 KiB @ 256 tok
        case PdKvMode::INT4:
        case PdKvMode::NVFP4: return pt * 2ULL * 128ULL * 1ULL;  //  64 KiB @ 256 tok
    }
    return 0;
}

inline size_t qwen4_kv_scale_bytes_per_page(PdKvMode mode, uint32_t page_tokens = kDefaultPageTokens) noexcept {
    if (mode == PdKvMode::BF16) {
        return 0ULL;
    }
    // block-32 FP16 scales: 2 heads * (256 / 32) = 16 halfs per token
    return static_cast<size_t>(page_tokens) * 2ULL * 8ULL * 2ULL;  // 8 KiB @ 256 tok
}

inline size_t qwen4_kv_page_stride_bytes(
    PdKvMode mode,
    uint32_t page_tokens = kDefaultPageTokens,
    uint32_t num_qsa_layers = kQwen4NumQsaLayers
) noexcept {
    return static_cast<size_t>(num_qsa_layers) * 2ULL *
           (qwen4_kv_data_bytes_per_page(mode, page_tokens) +
            qwen4_kv_scale_bytes_per_page(mode, page_tokens));
}

// FNV-1a 64-bit hash (standard offset basis & prime).
inline uint64_t fnv1a64(const void* data, size_t len, uint64_t seed = 14695981039346656037ULL) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint64_t hash_model_id(const std::string& model_id) noexcept {
    return fnv1a64(model_id.data(), model_id.size());
}

// IEEE 802.3 CRC32 (matches Python zlib.crc32).
inline uint32_t crc32_ieee(const void* data, size_t len, uint32_t seed = 0U) noexcept {
    static const std::array<uint32_t, 256> kTable = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t crc = ~seed;
    for (size_t i = 0; i < len; ++i) {
        crc = kTable[(crc ^ p[i]) & 0xFFU] ^ (crc >> 8);
    }
    return ~crc;
}

// Fixed 64-byte little-endian frame header (naturally aligned, zero implicit padding).
struct PdFrameHeader {
    uint8_t magic[4] = {'Z', 'K', 'P', 'D'};
    uint16_t version = kPdWireVersion;
    uint8_t kv_mode = static_cast<uint8_t>(PdKvMode::INT8);
    uint8_t flags = 0;
    uint64_t model_hash = 0;
    uint32_t seq_len = 0;
    uint32_t page_tokens = kDefaultPageTokens;
    uint32_t num_pages = 0;
    uint32_t page_stride_bytes = 0;
    uint64_t gdn_ckpt_bytes = 0;
    uint64_t payload_fnv1a64 = 0;
    uint32_t payload_crc32 = 0;
    uint32_t reserved = 0;
    uint64_t total_payload_bytes = 0;
};
static_assert(sizeof(PdFrameHeader) == 64, "PdFrameHeader must be exactly 64 bytes");

// Fixed 64-byte little-endian GDN checkpoint section header.
struct PdGdnSectionHeader {
    int32_t pos = 0;
    uint8_t has_next_tok = 0;
    uint8_t pad[3] = {0, 0, 0};
    int64_t next_tok = 0;
    int64_t ple_prev[2] = {0, 0};
    uint32_t gdn_state_q8_len = 0;   // element count (int8_t)
    uint32_t gdn_state_sc_len = 0;   // element count (float)
    uint32_t gdn_conv_len = 0;       // element count (float)
    uint32_t ple_conv_len = 0;       // element count (uint16_t)
    uint32_t idx_tail_len = 0;       // element count (uint16_t)
    uint32_t reserved = 0;
    uint64_t host_bytes_hint = 0;    // RadixGdnCheckpoint::bytes
};
static_assert(sizeof(PdGdnSectionHeader) == 64, "PdGdnSectionHeader must be exactly 64 bytes");

inline bool gdn_section_size(const zako_kv::RadixGdnCheckpoint& ckpt, size_t& out_bytes) noexcept {
    constexpr uint64_t kMaxU32 = std::numeric_limits<uint32_t>::max();
    if (ckpt.gdn_state_q8.size() > kMaxU32 ||
        ckpt.gdn_state_sc.size() > kMaxU32 ||
        ckpt.gdn_conv.size() > kMaxU32 ||
        ckpt.ple_conv.size() > kMaxU32 ||
        ckpt.idx_tail.size() > kMaxU32) {
        return false;
    }
    const uint64_t b =
        sizeof(PdGdnSectionHeader) +
        static_cast<uint64_t>(ckpt.gdn_state_q8.size()) * sizeof(int8_t) +
        static_cast<uint64_t>(ckpt.gdn_state_sc.size()) * sizeof(float) +
        static_cast<uint64_t>(ckpt.gdn_conv.size()) * sizeof(float) +
        static_cast<uint64_t>(ckpt.ple_conv.size()) * sizeof(uint16_t) +
        static_cast<uint64_t>(ckpt.idx_tail.size()) * sizeof(uint16_t);
    if (b > std::numeric_limits<size_t>::max()) {
        return false;
    }
    out_bytes = static_cast<size_t>(b);
    return true;
}

struct PdFrameInput {
    uint64_t model_hash = 0;
    uint32_t seq_len = 0;
    PdKvMode kv_mode = PdKvMode::INT8;
    uint32_t page_tokens = kDefaultPageTokens;
    uint32_t num_pages = 0;
    uint32_t page_stride_bytes = 0;
    const uint64_t* page_hashes = nullptr;   // num_pages elements
    const uint8_t* kv_pages = nullptr;       // num_pages * page_stride_bytes bytes
    const zako_kv::RadixGdnCheckpoint* gdn_ckpt = nullptr;  // optional
};

// Zero-copy view into an encoded wire buffer. Pointers remain valid for buffer lifetime.
struct PdFrameView {
    PdFrameHeader header{};
    const uint64_t* page_hashes = nullptr;
    const uint8_t* kv_pages = nullptr;
    size_t kv_pages_bytes = 0;

    bool has_gdn_ckpt = false;
    PdGdnSectionHeader gdn_header{};
    const int8_t* gdn_state_q8 = nullptr;
    const float* gdn_state_sc = nullptr;
    const float* gdn_conv = nullptr;
    const uint16_t* ple_conv = nullptr;
    const uint16_t* idx_tail = nullptr;
};

struct PdFrameOwned {
    PdFrameHeader header{};
    std::vector<uint64_t> page_hashes;
    std::vector<uint8_t> kv_pages;
    bool has_gdn_ckpt = false;
    zako_kv::RadixGdnCheckpoint gdn_ckpt;
};

inline bool encoded_frame_size(const PdFrameInput& in, size_t& out_total_bytes) noexcept {
    const uint64_t hashes_bytes = static_cast<uint64_t>(in.num_pages) * sizeof(uint64_t);
    const uint64_t kv_bytes = static_cast<uint64_t>(in.num_pages) * static_cast<uint64_t>(in.page_stride_bytes);
    size_t gdn_bytes = 0;
    if (in.gdn_ckpt != nullptr) {
        if (!gdn_section_size(*in.gdn_ckpt, gdn_bytes)) {
            return false;
        }
    }
    const uint64_t payload = hashes_bytes + kv_bytes + static_cast<uint64_t>(gdn_bytes);
    if (payload < hashes_bytes || payload < kv_bytes) {
        return false;
    }
    const uint64_t total = sizeof(PdFrameHeader) + payload;
    if (total < payload || total > std::numeric_limits<size_t>::max()) {
        return false;
    }
    out_total_bytes = static_cast<size_t>(total);
    return true;
}

inline bool encode_frame_into(
    const PdFrameInput& in,
    uint8_t* dst,
    size_t dst_len,
    size_t* written_out = nullptr,
    std::string* err = nullptr
) {
    if (in.page_tokens == 0) {
        if (err) *err = "page_tokens must be > 0";
        return false;
    }
    if (in.num_pages > 0 && in.page_hashes == nullptr) {
        if (err) *err = "page_hashes is null for num_pages > 0";
        return false;
    }
    if (in.num_pages > 0 && in.page_stride_bytes > 0 && in.kv_pages == nullptr) {
        if (err) *err = "kv_pages is null for non-empty KV payload";
        return false;
    }
    size_t total_bytes = 0;
    if (!encoded_frame_size(in, total_bytes)) {
        if (err) *err = "frame size overflow";
        return false;
    }
    if (dst == nullptr || dst_len < total_bytes) {
        if (err) *err = "destination buffer too small";
        return false;
    }

    const size_t hashes_bytes = static_cast<size_t>(in.num_pages) * sizeof(uint64_t);
    const size_t kv_bytes = static_cast<size_t>(in.num_pages) * static_cast<size_t>(in.page_stride_bytes);
    size_t gdn_bytes = 0;
    if (in.gdn_ckpt != nullptr) {
        gdn_section_size(*in.gdn_ckpt, gdn_bytes);
    }

    uint8_t* payload_begin = dst + sizeof(PdFrameHeader);
    uint8_t* cur = payload_begin;

    if (hashes_bytes > 0) {
        std::memcpy(cur, in.page_hashes, hashes_bytes);
        cur += hashes_bytes;
    }
    if (kv_bytes > 0) {
        std::memcpy(cur, in.kv_pages, kv_bytes);
        cur += kv_bytes;
    }
    if (in.gdn_ckpt != nullptr) {
        const auto& c = *in.gdn_ckpt;
        PdGdnSectionHeader gh{};
        gh.pos = static_cast<int32_t>(c.pos);
        gh.has_next_tok = c.has_next_tok ? 1U : 0U;
        gh.next_tok = c.next_tok;
        gh.ple_prev[0] = c.ple_prev[0];
        gh.ple_prev[1] = c.ple_prev[1];
        gh.gdn_state_q8_len = static_cast<uint32_t>(c.gdn_state_q8.size());
        gh.gdn_state_sc_len = static_cast<uint32_t>(c.gdn_state_sc.size());
        gh.gdn_conv_len = static_cast<uint32_t>(c.gdn_conv.size());
        gh.ple_conv_len = static_cast<uint32_t>(c.ple_conv.size());
        gh.idx_tail_len = static_cast<uint32_t>(c.idx_tail.size());
        gh.host_bytes_hint = static_cast<uint64_t>(c.bytes);
        std::memcpy(cur, &gh, sizeof(gh));
        cur += sizeof(gh);

        auto copy_vec = [&cur](const void* src, size_t nbytes) {
            if (nbytes > 0) {
                std::memcpy(cur, src, nbytes);
                cur += nbytes;
            }
        };
        copy_vec(c.gdn_state_q8.data(), c.gdn_state_q8.size() * sizeof(int8_t));
        copy_vec(c.gdn_state_sc.data(), c.gdn_state_sc.size() * sizeof(float));
        copy_vec(c.gdn_conv.data(), c.gdn_conv.size() * sizeof(float));
        copy_vec(c.ple_conv.data(), c.ple_conv.size() * sizeof(uint16_t));
        copy_vec(c.idx_tail.data(), c.idx_tail.size() * sizeof(uint16_t));
    }

    const size_t payload_bytes = static_cast<size_t>(cur - payload_begin);

    PdFrameHeader hdr{};
    std::memcpy(hdr.magic, kPdWireMagic.data(), 4);
    hdr.version = kPdWireVersion;
    hdr.kv_mode = static_cast<uint8_t>(in.kv_mode);
    hdr.flags = (in.gdn_ckpt != nullptr) ? kFlagHasGdnCkpt : 0U;
    hdr.model_hash = in.model_hash;
    hdr.seq_len = in.seq_len;
    hdr.page_tokens = in.page_tokens;
    hdr.num_pages = in.num_pages;
    hdr.page_stride_bytes = in.page_stride_bytes;
    hdr.gdn_ckpt_bytes = static_cast<uint64_t>(gdn_bytes);
    hdr.payload_fnv1a64 = fnv1a64(payload_begin, payload_bytes);
    hdr.payload_crc32 = crc32_ieee(payload_begin, payload_bytes);
    hdr.reserved = 0;
    hdr.total_payload_bytes = static_cast<uint64_t>(payload_bytes);

    std::memcpy(dst, &hdr, sizeof(hdr));
    if (written_out != nullptr) {
        *written_out = total_bytes;
    }
    return true;
}

inline bool encode_frame(
    const PdFrameInput& in,
    std::vector<uint8_t>& out,
    std::string* err = nullptr
) {
    size_t total_bytes = 0;
    if (!encoded_frame_size(in, total_bytes)) {
        if (err) *err = "frame size overflow";
        return false;
    }
    out.resize(total_bytes);
    return encode_frame_into(in, out.data(), out.size(), nullptr, err);
}

inline bool decode_frame_view(
    const uint8_t* buf,
    size_t len,
    PdFrameView& out,
    std::string* err = nullptr,
    bool verify_checksum = true
) {
    out = PdFrameView{};
    if (buf == nullptr || len < sizeof(PdFrameHeader)) {
        if (err) *err = "buffer shorter than 64-byte PdFrameHeader";
        return false;
    }

    PdFrameHeader hdr{};
    std::memcpy(&hdr, buf, sizeof(hdr));

    if (std::memcmp(hdr.magic, kPdWireMagic.data(), 4) != 0) {
        if (err) *err = "invalid magic (expected ZKPD)";
        return false;
    }
    if (hdr.version != kPdWireVersion) {
        if (err) *err = "unsupported wire version";
        return false;
    }
    if (!is_valid_kv_mode(hdr.kv_mode)) {
        if (err) *err = "invalid kv_mode";
        return false;
    }
    if (hdr.page_tokens == 0) {
        if (err) *err = "invalid page_tokens == 0";
        return false;
    }

    const uint64_t avail_payload = static_cast<uint64_t>(len - sizeof(PdFrameHeader));
    if (hdr.total_payload_bytes != avail_payload) {
        if (err) *err = "total_payload_bytes mismatch with buffer length";
        return false;
    }

    const uint64_t hashes_bytes = static_cast<uint64_t>(hdr.num_pages) * sizeof(uint64_t);
    const uint64_t kv_bytes = static_cast<uint64_t>(hdr.num_pages) * static_cast<uint64_t>(hdr.page_stride_bytes);
    const bool has_gdn = (hdr.flags & kFlagHasGdnCkpt) != 0U;
    if (!has_gdn && hdr.gdn_ckpt_bytes != 0) {
        if (err) *err = "gdn_ckpt_bytes non-zero without kFlagHasGdnCkpt";
        return false;
    }
    if (has_gdn && hdr.gdn_ckpt_bytes < sizeof(PdGdnSectionHeader)) {
        if (err) *err = "gdn_ckpt_bytes smaller than PdGdnSectionHeader";
        return false;
    }

    const uint64_t expected_payload = hashes_bytes + kv_bytes + hdr.gdn_ckpt_bytes;
    if (expected_payload != hdr.total_payload_bytes) {
        if (err) *err = "section sizes do not sum to total_payload_bytes";
        return false;
    }

    const uint8_t* payload_begin = buf + sizeof(PdFrameHeader);
    if (verify_checksum) {
        const uint32_t got_crc = crc32_ieee(payload_begin, static_cast<size_t>(hdr.total_payload_bytes));
        if (got_crc != hdr.payload_crc32) {
            if (err) *err = "payload CRC32 mismatch";
            return false;
        }
        const uint64_t got_fnv = fnv1a64(payload_begin, static_cast<size_t>(hdr.total_payload_bytes));
        if (got_fnv != hdr.payload_fnv1a64) {
            if (err) *err = "payload FNV-1a 64-bit mismatch";
            return false;
        }
    }

    const uint8_t* cur = payload_begin;
    out.header = hdr;
    out.page_hashes = (hdr.num_pages > 0) ? reinterpret_cast<const uint64_t*>(cur) : nullptr;
    cur += static_cast<size_t>(hashes_bytes);

    out.kv_pages = (kv_bytes > 0) ? cur : nullptr;
    out.kv_pages_bytes = static_cast<size_t>(kv_bytes);
    cur += static_cast<size_t>(kv_bytes);

    out.has_gdn_ckpt = has_gdn;
    if (has_gdn) {
        PdGdnSectionHeader gh{};
        std::memcpy(&gh, cur, sizeof(gh));
        cur += sizeof(gh);

        const uint64_t b_q8 = static_cast<uint64_t>(gh.gdn_state_q8_len) * sizeof(int8_t);
        const uint64_t b_sc = static_cast<uint64_t>(gh.gdn_state_sc_len) * sizeof(float);
        const uint64_t b_cv = static_cast<uint64_t>(gh.gdn_conv_len) * sizeof(float);
        const uint64_t b_pl = static_cast<uint64_t>(gh.ple_conv_len) * sizeof(uint16_t);
        const uint64_t b_ix = static_cast<uint64_t>(gh.idx_tail_len) * sizeof(uint16_t);
        const uint64_t gdn_expected = sizeof(PdGdnSectionHeader) + b_q8 + b_sc + b_cv + b_pl + b_ix;
        if (gdn_expected != hdr.gdn_ckpt_bytes) {
            if (err) *err = "GDN section array lengths do not match gdn_ckpt_bytes";
            return false;
        }

        out.gdn_header = gh;
        out.gdn_state_q8 = (b_q8 > 0) ? reinterpret_cast<const int8_t*>(cur) : nullptr;
        cur += static_cast<size_t>(b_q8);
        out.gdn_state_sc = (b_sc > 0) ? reinterpret_cast<const float*>(cur) : nullptr;
        cur += static_cast<size_t>(b_sc);
        out.gdn_conv = (b_cv > 0) ? reinterpret_cast<const float*>(cur) : nullptr;
        cur += static_cast<size_t>(b_cv);
        out.ple_conv = (b_pl > 0) ? reinterpret_cast<const uint16_t*>(cur) : nullptr;
        cur += static_cast<size_t>(b_pl);
        out.idx_tail = (b_ix > 0) ? reinterpret_cast<const uint16_t*>(cur) : nullptr;
        cur += static_cast<size_t>(b_ix);
    }

    return true;
}

inline bool decode_frame_owned(
    const uint8_t* buf,
    size_t len,
    PdFrameOwned& out,
    std::string* err = nullptr,
    bool verify_checksum = true
) {
    PdFrameView view{};
    if (!decode_frame_view(buf, len, view, err, verify_checksum)) {
        return false;
    }
    out = PdFrameOwned{};
    out.header = view.header;
    if (view.header.num_pages > 0) {
        out.page_hashes.resize(view.header.num_pages);
        std::memcpy(out.page_hashes.data(), view.page_hashes,
                    static_cast<size_t>(view.header.num_pages) * sizeof(uint64_t));
    }
    if (view.kv_pages_bytes > 0) {
        out.kv_pages.resize(view.kv_pages_bytes);
        std::memcpy(out.kv_pages.data(), view.kv_pages, view.kv_pages_bytes);
    }
    out.has_gdn_ckpt = view.has_gdn_ckpt;
    if (view.has_gdn_ckpt) {
        auto& c = out.gdn_ckpt;
        const auto& gh = view.gdn_header;
        c.pos = gh.pos;
        c.has_next_tok = (gh.has_next_tok != 0);
        c.next_tok = gh.next_tok;
        c.ple_prev[0] = gh.ple_prev[0];
        c.ple_prev[1] = gh.ple_prev[1];
        c.bytes = static_cast<size_t>(gh.host_bytes_hint);

        c.gdn_state_q8.resize(gh.gdn_state_q8_len);
        if (gh.gdn_state_q8_len > 0) {
            std::memcpy(c.gdn_state_q8.data(), view.gdn_state_q8, gh.gdn_state_q8_len * sizeof(int8_t));
        }
        c.gdn_state_sc.resize(gh.gdn_state_sc_len);
        if (gh.gdn_state_sc_len > 0) {
            std::memcpy(c.gdn_state_sc.data(), view.gdn_state_sc, gh.gdn_state_sc_len * sizeof(float));
        }
        c.gdn_conv.resize(gh.gdn_conv_len);
        if (gh.gdn_conv_len > 0) {
            std::memcpy(c.gdn_conv.data(), view.gdn_conv, gh.gdn_conv_len * sizeof(float));
        }
        c.ple_conv.resize(gh.ple_conv_len);
        if (gh.ple_conv_len > 0) {
            std::memcpy(c.ple_conv.data(), view.ple_conv, gh.ple_conv_len * sizeof(uint16_t));
        }
        c.idx_tail.resize(gh.idx_tail_len);
        if (gh.idx_tail_len > 0) {
            std::memcpy(c.idx_tail.data(), view.idx_tail, gh.idx_tail_len * sizeof(uint16_t));
        }
    }
    return true;
}

}  // namespace zako_pd
