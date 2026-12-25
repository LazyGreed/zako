#pragma once
// Native Qwen4-35B-A3B Vision Encoder (27L ViT + 2x2 Spatial Merger) & 3D M-RoPE helpers.
// Consumes `.q4vis` (`Q4VS` v1) packed sidecars and `/dev/shm/zako_vis_*` (`ZKVI` v1) SHM payloads.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <list>
#include <string>
#include <unordered_map>
#include <vector>
#include <chrono>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#endif

namespace q4vis {

static constexpr int64_t QWEN4_BOI_TOKEN_ID   = 248053;
static constexpr int64_t QWEN4_EOI_TOKEN_ID   = 248054;
static constexpr int64_t QWEN4_IMAGE_TOKEN_ID = 248056;

static constexpr int Q4VIS_NUM_LAYERS  = 27;
static constexpr int Q4VIS_DIM         = 1152;
static constexpr int Q4VIS_FFN_DIM     = 4304;
static constexpr int Q4VIS_NUM_HEADS   = 16;
static constexpr int Q4VIS_HEAD_DIM    = 72;   // 1152 / 16
static constexpr int Q4VIS_PATCH_DIM   = 768;  // 16 * 16 * 3
static constexpr int Q4VIS_POS_GRID    = 48;   // 48 * 48 = 2304
static constexpr int Q4VIS_MERGE_DIM   = 4608; // 4 * 1152
static constexpr int Q4VIS_OUT_DIM     = 2048; // Qwen4 text hidden_size
static constexpr float Q4VIS_LN_EPS    = 1e-6f;

struct Q4VisTensorMeta {
    std::string name;
    std::vector<uint64_t> dims;
    std::string dtype; // "f32" or "bf16"
    uint64_t offset = 0;
    uint64_t nbytes = 0;
};

struct Q4VisHeader {
    uint64_t data_start = 0;
    int block_count = Q4VIS_NUM_LAYERS;
    int embedding_length = Q4VIS_DIM;
    int feed_forward_length = Q4VIS_FFN_DIM;
    int head_count = Q4VIS_NUM_HEADS;
    int projection_dim = Q4VIS_OUT_DIM;
    std::unordered_map<std::string, Q4VisTensorMeta> tensors;
};

struct ZkviImageDesc {
    uint32_t grid_h = 0;
    uint32_t grid_w = 0;
    uint32_t n_patches = 0;
    uint32_t n_soft_tokens = 0;
};

struct ZkviPayload {
    uint32_t n_images = 0;
    uint32_t total_patches = 0;
    uint32_t patch_dim = 0;
    uint32_t flags = 0;
    std::vector<ZkviImageDesc> grids;
    std::vector<int32_t> coords;     // [total_patches * 2] as (row, col)
    std::vector<float> patches_f32;  // [total_patches * patch_dim]
};

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

// Minimal deterministic JSON extractor for Q4VS v1 tensor directory (no external JSON dep).
inline bool parse_q4vis_header(const std::string& path, Q4VisHeader& out, std::string* err = nullptr) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (err) *err = "failed to open " + path;
        return false;
    }
    char magic[4] = {};
    uint32_t ver = 0;
    uint64_t hlen = 0;
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(&ver), 4);
    f.read(reinterpret_cast<char*>(&hlen), 8);
    if (!f || std::memcmp(magic, "Q4VS", 4) != 0 || ver != 1 || hlen == 0 || hlen > (64ULL << 20)) {
        if (err) *err = "invalid Q4VS header in " + path;
        return false;
    }
    std::string j(static_cast<size_t>(hlen), '\0');
    f.read(&j[0], static_cast<std::streamsize>(hlen));
    if (!f) {
        if (err) *err = "truncated Q4VS header JSON";
        return false;
    }
    out.data_start = ((16ULL + hlen) + 63ULL) & ~63ULL;
    out.tensors.clear();

    auto find_u64 = [](const std::string& s, size_t from, size_t to, const char* key, uint64_t& val) -> bool {
        size_t k = s.find(key, from);
        if (k == std::string::npos || k >= to) return false;
        k += std::strlen(key);
        while (k < to && (s[k] == ' ' || s[k] == ':')) ++k;
        if (k >= to || s[k] < '0' || s[k] > '9') return false;
        uint64_t v = 0;
        while (k < to && s[k] >= '0' && s[k] <= '9') {
            v = v * 10 + static_cast<uint64_t>(s[k] - '0');
            ++k;
        }
        val = v;
        return true;
    };
    auto find_str = [](const std::string& s, size_t from, size_t to, const char* key, std::string& val) -> bool {
        size_t k = s.find(key, from);
        if (k == std::string::npos || k >= to) return false;
        k += std::strlen(key);
        while (k < to && (s[k] == ' ' || s[k] == ':')) ++k;
        if (k >= to || s[k] != '"') return false;
        ++k;
        size_t end = s.find('"', k);
        if (end == std::string::npos || end >= to) return false;
        val = s.substr(k, end - k);
        return true;
    };

    size_t tpos = j.find("\"tensors\"");
    if (tpos == std::string::npos) {
        if (err) *err = "missing tensors array in Q4VS header";
        return false;
    }
    size_t arr_start = j.find('[', tpos);
    if (arr_start == std::string::npos) return false;

    size_t cur = arr_start + 1;
    while (cur < j.size()) {
        size_t obj_s = j.find('{', cur);
        if (obj_s == std::string::npos) break;
        size_t obj_e = j.find('}', obj_s);
        if (obj_e == std::string::npos) break;
        Q4VisTensorMeta m;
        if (find_str(j, obj_s, obj_e, "\"name\"", m.name) &&
            find_str(j, obj_s, obj_e, "\"dtype\"", m.dtype) &&
            find_u64(j, obj_s, obj_e, "\"offset\"", m.offset) &&
            find_u64(j, obj_s, obj_e, "\"nbytes\"", m.nbytes)) {
            size_t dpos = j.find("\"dims\"", obj_s);
            if (dpos != std::string::npos && dpos < obj_e) {
                size_t ds = j.find('[', dpos);
                size_t de = j.find(']', ds);
                if (ds != std::string::npos && de != std::string::npos && de < obj_e) {
                    size_t p = ds + 1;
                    while (p < de) {
                        while (p < de && (j[p] < '0' || j[p] > '9')) ++p;
                        if (p >= de) break;
                        uint64_t dv = 0;
                        while (p < de && j[p] >= '0' && j[p] <= '9') {
                            dv = dv * 10 + static_cast<uint64_t>(j[p] - '0');
                            ++p;
                        }
                        m.dims.push_back(dv);
                    }
                }
            }
            out.tensors.emplace(m.name, std::move(m));
        }
        cur = obj_e + 1;
    }
    if (out.tensors.empty()) {
        if (err) *err = "empty tensor directory in Q4VS header";
        return false;
    }
    return true;
}

inline bool read_zkvi_shm(const std::string& shm_name, ZkviPayload& out, std::string* err = nullptr,
                          const std::string& shm_dir = "/dev/shm") {
    // Handle combined "vis_shm|aud_shm" by taking the vision component.
    std::string vis_name = shm_name;
    size_t bar = vis_name.find('|');
    if (bar != std::string::npos) vis_name = vis_name.substr(0, bar);

    if (vis_name.rfind("zako_vis_", 0) != 0 || vis_name.find('/') != std::string::npos ||
        vis_name.find("..") != std::string::npos) {
        if (err) *err = "invalid vision shm name: " + vis_name;
        return false;
    }
    std::string full_path = shm_dir + "/" + vis_name;
    std::ifstream f(full_path, std::ios::binary);
    if (!f) {
        if (err) *err = "failed to open vision shm: " + full_path;
        return false;
    }
    char magic[4] = {};
    uint32_t ver = 0, n_img = 0, tot_p = 0, pdim = 0, flags = 0;
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(&ver), 4);
    f.read(reinterpret_cast<char*>(&n_img), 4);
    f.read(reinterpret_cast<char*>(&tot_p), 4);
    f.read(reinterpret_cast<char*>(&pdim), 4);
    f.read(reinterpret_cast<char*>(&flags), 4);
    if (!f || std::memcmp(magic, "ZKVI", 4) != 0 || ver != 1 || n_img == 0 || tot_p == 0 || pdim != Q4VIS_PATCH_DIM) {
        if (err) *err = "invalid ZKVI header";
        return false;
    }
    out.n_images = n_img;
    out.total_patches = tot_p;
    out.patch_dim = pdim;
    out.flags = flags;
    out.grids.resize(n_img);
    uint64_t sum_p = 0;
    for (uint32_t i = 0; i < n_img; ++i) {
        f.read(reinterpret_cast<char*>(&out.grids[i].grid_h), 4);
        f.read(reinterpret_cast<char*>(&out.grids[i].grid_w), 4);
        f.read(reinterpret_cast<char*>(&out.grids[i].n_patches), 4);
        f.read(reinterpret_cast<char*>(&out.grids[i].n_soft_tokens), 4);
        sum_p += out.grids[i].n_patches;
    }
    if (!f || sum_p != tot_p) {
        if (err) *err = "ZKVI grid patch count mismatch";
        return false;
    }
    out.coords.resize(static_cast<size_t>(tot_p) * 2);
    f.read(reinterpret_cast<char*>(out.coords.data()),
           static_cast<std::streamsize>(out.coords.size() * sizeof(int32_t)));
    if (!f) {
        if (err) *err = "truncated ZKVI coords";
        return false;
    }
    const size_t n_elems = static_cast<size_t>(tot_p) * pdim;
    out.patches_f32.resize(n_elems);
    if (flags == 0) {
        f.read(reinterpret_cast<char*>(out.patches_f32.data()),
               static_cast<std::streamsize>(n_elems * sizeof(float)));
    } else if (flags == 1) {
        std::vector<uint16_t> tmp(n_elems);
        f.read(reinterpret_cast<char*>(tmp.data()),
               static_cast<std::streamsize>(n_elems * sizeof(uint16_t)));
        for (size_t i = 0; i < n_elems; ++i) out.patches_f32[i] = bf16_bits_to_f32(tmp[i]);
    } else {
        if (err) *err = "unsupported ZKVI flags";
        return false;
    }
    if (!f) {
        if (err) *err = "truncated ZKVI patch payload";
        return false;
    }
    return true;
}

struct ImageSpan {
    int32_t token_start = 0;   // inclusive prompt index of first <|image_pad|>
    int32_t token_end   = 0;   // exclusive prompt index (token_start + n_soft_tokens)
    uint32_t patch_offset = 0; // starting patch index in ZkviPayload
    uint32_t soft_offset  = 0; // starting soft-token index in full embedding array
};

struct ActiveVisionPlan {
    std::vector<uint32_t> active_image_indices; // indices into payload.grids with token_end > cached_prefix_len
    std::vector<int32_t>  remapped_vis_map;     // [prompt_len], -1 for text or cached (< cached_prefix_len)
    int32_t total_active_soft = 0;              // sum of n_soft_tokens across active_image_indices
};

// Build per-token 3D M-RoPE (T, H, W) positions, visual token scatter map, and decode mrope_delta.
// For text-only prompts (grids.empty()), returns 1D (i, i, i), all -1 vis map, and delta = 0.
inline bool build_qwen4_multimodal_plan(
    const std::vector<int64_t>& prompt_ids,
    const std::vector<ZkviImageDesc>& grids,
    std::vector<std::array<int32_t, 3>>& out_mrope_pos,
    std::vector<int32_t>& out_vis_map,
    int32_t& out_mrope_delta,
    std::string* err = nullptr,
    std::vector<ImageSpan>* out_spans = nullptr
) {
    const size_t n = prompt_ids.size();
    out_mrope_pos.resize(n);
    out_vis_map.assign(n, -1);
    if (out_spans) {
        out_spans->clear();
        out_spans->reserve(grids.size());
    }

    size_t img_idx = 0;
    int32_t vis_cursor = 0;
    uint32_t patch_cursor = 0;
    int32_t cur_pos = 0;
    size_t i = 0;
    while (i < n) {
        if (prompt_ids[i] == QWEN4_IMAGE_TOKEN_ID) {
            if (img_idx >= grids.size()) {
                if (err) *err = "more image token runs in prompt than images in ZKVI";
                return false;
            }
            const auto& g = grids[img_idx++];
            const int32_t mh = static_cast<int32_t>(g.grid_h / 2);
            const int32_t mw = static_cast<int32_t>(g.grid_w / 2);
            const size_t expected = static_cast<size_t>(g.n_soft_tokens);
            if (static_cast<size_t>(mh) * static_cast<size_t>(mw) != expected || i + expected > n) {
                if (err) *err = "image soft token count mismatch";
                return false;
            }
            const uint32_t span_soft_off = static_cast<uint32_t>(vis_cursor);
            for (size_t k = 0; k < expected; ++k) {
                if (prompt_ids[i + k] != QWEN4_IMAGE_TOKEN_ID) {
                    if (err) *err = "non-contiguous image_pad token run";
                    return false;
                }
                int32_t by = static_cast<int32_t>(k / static_cast<size_t>(mw));
                int32_t bx = static_cast<int32_t>(k % static_cast<size_t>(mw));
                out_mrope_pos[i + k] = {cur_pos, cur_pos + by, cur_pos + bx};
                out_vis_map[i + k] = vis_cursor++;
            }
            if (out_spans) {
                out_spans->push_back(ImageSpan{
                    static_cast<int32_t>(i),
                    static_cast<int32_t>(i + expected),
                    patch_cursor,
                    span_soft_off
                });
            }
            patch_cursor += g.n_patches;
            cur_pos += std::max(mh, mw);
            i += expected;
        } else {
            out_mrope_pos[i] = {cur_pos, cur_pos, cur_pos};
            cur_pos += 1;
            i += 1;
        }
    }
    if (img_idx != grids.size()) {
        if (err) *err = "unused images in ZKVI payload";
        return false;
    }
    out_mrope_delta = cur_pos - static_cast<int32_t>(n);
    return true;
}

// Filter images to only those whose <|image_pad|> span overlaps the uncached suffix [cached_prefix_len, prompt_len).
// Any image with token_end <= cached_prefix_len is completely covered by the KV prefix cache and skipped.
// Partially cached images (token_start < cached_prefix_len < token_end) are still encoded as whole images
// (ViT attention is bidirectional over the image's patches), and only their uncached token positions
// [cached_prefix_len, token_end) are mapped into the compacted active embedding array.
inline bool build_active_vision_plan(
    const std::vector<ImageSpan>& spans,
    const std::vector<ZkviImageDesc>& grids,
    size_t prompt_len,
    int32_t cached_prefix_len,
    ActiveVisionPlan& out
) {
    if (spans.size() != grids.size()) return false;
    out.active_image_indices.clear();
    out.remapped_vis_map.assign(prompt_len, -1);
    out.total_active_soft = 0;
    const int32_t clamped_cached = std::max<int32_t>(0, cached_prefix_len);

    for (size_t idx = 0; idx < spans.size(); ++idx) {
        const auto& sp = spans[idx];
        const auto& g = grids[idx];
        const int32_t n_soft = static_cast<int32_t>(g.n_soft_tokens);
        if (sp.token_start < 0 || sp.token_end < sp.token_start ||
            static_cast<size_t>(sp.token_end) > prompt_len ||
            (sp.token_end - sp.token_start) != n_soft) {
            return false;
        }
        if (sp.token_end <= clamped_cached) {
            continue;
        }
        out.active_image_indices.push_back(static_cast<uint32_t>(idx));
        const int32_t base_soft = out.total_active_soft;
        const int32_t k_begin = (sp.token_start < clamped_cached) ? (clamped_cached - sp.token_start) : 0;
        for (int32_t k = k_begin; k < n_soft; ++k) {
            out.remapped_vis_map[static_cast<size_t>(sp.token_start + k)] = base_soft + k;
        }
        out.total_active_soft += n_soft;
    }
    return true;
}

// Synthetic 64-bit cache-key token IDs for <|image_pad|> positions:
// Bit 62 set, bit 63 clear => positive int64_t in [2^62, 2^63 - 1],
// completely disjoint from Qwen4 vocab [0..248319].
static constexpr int64_t QWEN4_VIS_CACHE_KEY_TAG = (1LL << 62);

inline void hash_zkvi_image_128(
    const ZkviPayload& payload,
    uint32_t img_idx,
    uint32_t patch_offset,
    uint64_t& out_h0,
    uint64_t& out_h1
) {
    const auto& g = payload.grids[img_idx];
    uint64_t h0 = 14695981039346656037ULL ^ (static_cast<uint64_t>(img_idx) * 0x9e3779b97f4a7c15ULL);
    uint64_t h1 = 0x243f6a8885a308d3ULL ^ (static_cast<uint64_t>(g.grid_h) << 32) ^ static_cast<uint64_t>(g.grid_w);
    auto mix64 = [&](uint64_t v) {
        h0 ^= v;
        h0 *= 1099511628211ULL;
        h1 ^= v + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2);
        h1 *= 0xbf58476d1ce4e5b9ULL;
    };
    mix64((static_cast<uint64_t>(g.grid_h) << 32) | static_cast<uint64_t>(g.grid_w));
    mix64((static_cast<uint64_t>(g.n_patches) << 32) | static_cast<uint64_t>(g.n_soft_tokens));
    const size_t coord_base = static_cast<size_t>(patch_offset) * 2;
    const size_t coord_end = std::min(payload.coords.size(), coord_base + static_cast<size_t>(g.n_patches) * 2);
    for (size_t i = coord_base; i + 1 < coord_end; i += 2) {
        uint64_t c = (static_cast<uint64_t>(static_cast<uint32_t>(payload.coords[i])) << 32) |
                     static_cast<uint64_t>(static_cast<uint32_t>(payload.coords[i + 1]));
        mix64(c);
    }
    const size_t p_base = static_cast<size_t>(patch_offset) * static_cast<size_t>(payload.patch_dim);
    const size_t p_len = static_cast<size_t>(g.n_patches) * static_cast<size_t>(payload.patch_dim);
    const size_t p_end = std::min(payload.patches_f32.size(), p_base + p_len);
    size_t i = p_base;
    for (; i + 1 < p_end; i += 2) {
        uint32_t u0 = 0, u1 = 0;
        float f0 = payload.patches_f32[i];
        float f1 = payload.patches_f32[i + 1];
        if (f0 == 0.0f) f0 = 0.0f;
        if (f1 == 0.0f) f1 = 0.0f;
        std::memcpy(&u0, &f0, sizeof(uint32_t));
        std::memcpy(&u1, &f1, sizeof(uint32_t));
        mix64((static_cast<uint64_t>(u0) << 32) | static_cast<uint64_t>(u1));
    }
    if (i < p_end) {
        uint32_t u0 = 0;
        float f0 = payload.patches_f32[i];
        if (f0 == 0.0f) f0 = 0.0f;
        std::memcpy(&u0, &f0, sizeof(uint32_t));
        mix64(static_cast<uint64_t>(u0));
    }
    out_h0 = h0;
    out_h1 = h1;
}

// Position-independent 128-bit content hash for a single image in ZkviPayload.
// Depends solely on (grid_h, grid_w, n_patches, n_soft_tokens, coords, patches_f32),
// NOT on img_idx, so identical images at different positions share ViT cache entries.
inline void hash_zkvi_image_content_128(
    const ZkviPayload& payload,
    uint32_t img_idx,
    uint32_t patch_offset,
    uint64_t& out_h0,
    uint64_t& out_h1
) {
    const auto& g = payload.grids[img_idx];
    uint64_t h0 = 14695981039346656037ULL;
    uint64_t h1 = 0x243f6a8885a308d3ULL ^ (static_cast<uint64_t>(g.grid_h) << 32) ^ static_cast<uint64_t>(g.grid_w);
    auto mix64 = [&](uint64_t v) {
        h0 ^= v;
        h0 *= 1099511628211ULL;
        h1 ^= v + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2);
        h1 *= 0xbf58476d1ce4e5b9ULL;
    };
    mix64((static_cast<uint64_t>(g.grid_h) << 32) | static_cast<uint64_t>(g.grid_w));
    mix64((static_cast<uint64_t>(g.n_patches) << 32) | static_cast<uint64_t>(g.n_soft_tokens));
    const size_t coord_base = static_cast<size_t>(patch_offset) * 2;
    const size_t coord_end = std::min(payload.coords.size(), coord_base + static_cast<size_t>(g.n_patches) * 2);
    for (size_t i = coord_base; i + 1 < coord_end; i += 2) {
        uint64_t c = (static_cast<uint64_t>(static_cast<uint32_t>(payload.coords[i])) << 32) |
                     static_cast<uint64_t>(static_cast<uint32_t>(payload.coords[i + 1]));
        mix64(c);
    }
    const size_t p_base = static_cast<size_t>(patch_offset) * static_cast<size_t>(payload.patch_dim);
    const size_t p_len = static_cast<size_t>(g.n_patches) * static_cast<size_t>(payload.patch_dim);
    const size_t p_end = std::min(payload.patches_f32.size(), p_base + p_len);
    size_t i = p_base;
    for (; i + 1 < p_end; i += 2) {
        uint32_t u0 = 0, u1 = 0;
        float f0 = payload.patches_f32[i];
        float f1 = payload.patches_f32[i + 1];
        if (f0 == 0.0f) f0 = 0.0f;
        if (f1 == 0.0f) f1 = 0.0f;
        std::memcpy(&u0, &f0, sizeof(uint32_t));
        std::memcpy(&u1, &f1, sizeof(uint32_t));
        mix64((static_cast<uint64_t>(u0) << 32) | static_cast<uint64_t>(u1));
    }
    if (i < p_end) {
        uint32_t u0 = 0;
        float f0 = payload.patches_f32[i];
        if (f0 == 0.0f) f0 = 0.0f;
        std::memcpy(&u0, &f0, sizeof(uint32_t));
        mix64(static_cast<uint64_t>(u0));
    }
    out_h0 = h0;
    out_h1 = h1;
}

struct ImageEmbCacheKey {
    uint64_t h0 = 0;
    uint64_t h1 = 0;
    uint32_t grid_h = 0;
    uint32_t grid_w = 0;
    uint32_t n_patches = 0;
    uint32_t n_soft_tokens = 0;

    bool operator==(const ImageEmbCacheKey& o) const {
        return h0 == o.h0 && h1 == o.h1 &&
               grid_h == o.grid_h && grid_w == o.grid_w &&
               n_patches == o.n_patches && n_soft_tokens == o.n_soft_tokens;
    }
};

struct ImageEmbCacheKeyHash {
    size_t operator()(const ImageEmbCacheKey& k) const {
        uint64_t x = k.h0 ^ (k.h1 * 0x9e3779b97f4a7c15ULL);
        x ^= (static_cast<uint64_t>(k.grid_h) << 32) | static_cast<uint64_t>(k.grid_w);
        x ^= (static_cast<uint64_t>(k.n_patches) << 16) ^ static_cast<uint64_t>(k.n_soft_tokens);
        return static_cast<size_t>(x ^ (x >> 33));
    }
};

// Bounded host-RAM LRU cache of ViT output embeddings ([n_soft_tokens, Q4VIS_OUT_DIM] BF16 as uint16_t).
class ImageEmbeddingCache {
public:
    explicit ImageEmbeddingCache(size_t max_bytes = 128ULL * 1024ULL * 1024ULL)
        : max_bytes_(max_bytes) {}

    void set_max_bytes(size_t max_bytes) {
        max_bytes_ = max_bytes;
        evict_to_budget();
    }

    size_t max_bytes() const { return max_bytes_; }

    void clear() {
        lru_.clear();
        index_.clear();
        cur_bytes_ = 0;
    }

    const std::vector<uint16_t>* lookup(const ImageEmbCacheKey& key) {
        if (max_bytes_ == 0) return nullptr;
        auto it = index_.find(key);
        if (it == index_.end()) {
            misses_++;
            return nullptr;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        hits_++;
        return &it->second->bf16_emb;
    }

    void insert(const ImageEmbCacheKey& key, std::vector<uint16_t> bf16_emb) {
        if (max_bytes_ == 0) return;
        const size_t bytes = bf16_emb.size() * sizeof(uint16_t);
        if (bytes == 0 || bytes > max_bytes_) return;
        auto it = index_.find(key);
        if (it != index_.end()) {
            cur_bytes_ -= it->second->bf16_emb.size() * sizeof(uint16_t);
            it->second->bf16_emb = std::move(bf16_emb);
            cur_bytes_ += bytes;
            lru_.splice(lru_.begin(), lru_, it->second);
            evict_to_budget();
            return;
        }
        lru_.push_front(Entry{key, std::move(bf16_emb)});
        index_.emplace(key, lru_.begin());
        cur_bytes_ += bytes;
        evict_to_budget();
    }

    size_t size() const { return lru_.size(); }
    size_t bytes() const { return cur_bytes_; }
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }

private:
    struct Entry {
        ImageEmbCacheKey key;
        std::vector<uint16_t> bf16_emb;
    };

    void evict_to_budget() {
        while (cur_bytes_ > max_bytes_ && !lru_.empty()) {
            const auto& back = lru_.back();
            cur_bytes_ -= back.bf16_emb.size() * sizeof(uint16_t);
            index_.erase(back.key);
            lru_.pop_back();
        }
    }

    size_t max_bytes_ = 0;
    size_t cur_bytes_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    std::list<Entry> lru_;
    std::unordered_map<ImageEmbCacheKey, std::list<Entry>::iterator, ImageEmbCacheKeyHash> index_;
};

inline bool build_qwen4_cache_key_ids(
    const std::vector<int64_t>& prompt_ids,
    const ZkviPayload& payload,
    std::vector<int64_t>& out_cache_key_ids,
    int& out_last_image_end,
    std::string* err = nullptr
) {
    out_cache_key_ids = prompt_ids;
    out_last_image_end = 0;
    const size_t n = prompt_ids.size();
    size_t img_idx = 0;
    uint32_t patch_offset = 0;
    size_t i = 0;
    while (i < n) {
        if (prompt_ids[i] == QWEN4_IMAGE_TOKEN_ID) {
            if (img_idx >= payload.grids.size()) {
                if (err) *err = "more image token runs in prompt than images in ZKVI";
                return false;
            }
            const auto& g = payload.grids[img_idx];
            const size_t expected = static_cast<size_t>(g.n_soft_tokens);
            if (i + expected > n) {
                if (err) *err = "image soft token count mismatch";
                return false;
            }
            uint64_t h0 = 0, h1 = 0;
            hash_zkvi_image_128(payload, static_cast<uint32_t>(img_idx), patch_offset, h0, h1);
            for (size_t k = 0; k < expected; ++k) {
                if (prompt_ids[i + k] != QWEN4_IMAGE_TOKEN_ID) {
                    if (err) *err = "non-contiguous image_pad token run";
                    return false;
                }
                uint64_t z = h0 ^ (h1 * 0x9e3779b97f4a7c15ULL + static_cast<uint64_t>(k) * 0xbf58476d1ce4e5b9ULL);
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                z = z ^ (z >> 31);
                out_cache_key_ids[i + k] = QWEN4_VIS_CACHE_KEY_TAG | static_cast<int64_t>(z & ((1ULL << 62) - 1ULL));
            }
            patch_offset += g.n_patches;
            img_idx++;
            i += expected;
            out_last_image_end = static_cast<int>(i);
        } else {
            i += 1;
        }
    }
    if (img_idx != payload.grids.size()) {
        if (err) *err = "unused images in ZKVI payload";
        return false;
    }
    return true;
}

#ifdef __CUDACC__

// ============================================================================
// CUDA Kernels for Qwen4-35B-A3B 27L ViT + 2x2 Spatial Merger
// ============================================================================

// Add patch_embd.bias + bilinearly interpolated 48x48 learned 2D position embedding.
// Grid: P, Block: 256 (covers D=1152 via stride 256)
__global__ void k_q4vis_add_bias_pos_embed(
    __nv_bfloat16* __restrict__ x,               // [P, 1152] in/out
    const float* __restrict__ patch_b,           // [1152]
    const float* __restrict__ pos_emb,           // [2304, 1152] (48x48 row-major)
    const int32_t* __restrict__ coords,          // [P, 2] as (py, px)
    int P, int grid_h, int grid_w
) {
    int p = blockIdx.x;
    if (p >= P) return;
    int py = coords[p * 2 + 0];
    int px = coords[p * 2 + 1];

    float fy = (grid_h > 1) ? (static_cast<float>(py) * (Q4VIS_POS_GRID - 1) / static_cast<float>(grid_h - 1)) : 0.0f;
    float fx = (grid_w > 1) ? (static_cast<float>(px) * (Q4VIS_POS_GRID - 1) / static_cast<float>(grid_w - 1)) : 0.0f;
    int y0 = static_cast<int>(floorf(fy));
    int x0 = static_cast<int>(floorf(fx));
    int y1 = min(y0 + 1, Q4VIS_POS_GRID - 1);
    int x1 = min(x0 + 1, Q4VIS_POS_GRID - 1);
    float wy = fy - static_cast<float>(y0);
    float wx = fx - static_cast<float>(x0);
    float w00 = (1.0f - wy) * (1.0f - wx);
    float w01 = (1.0f - wy) * wx;
    float w10 = wy * (1.0f - wx);
    float w11 = wy * wx;

    const float* p00 = pos_emb + (size_t)(y0 * Q4VIS_POS_GRID + x0) * Q4VIS_DIM;
    const float* p01 = pos_emb + (size_t)(y0 * Q4VIS_POS_GRID + x1) * Q4VIS_DIM;
    const float* p10 = pos_emb + (size_t)(y1 * Q4VIS_POS_GRID + x0) * Q4VIS_DIM;
    const float* p11 = pos_emb + (size_t)(y1 * Q4VIS_POS_GRID + x1) * Q4VIS_DIM;
    __nv_bfloat16* row = x + (size_t)p * Q4VIS_DIM;

    for (int d = threadIdx.x; d < Q4VIS_DIM; d += blockDim.x) {
        float v = __bfloat162float(row[d]) + patch_b[d]
                + w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
        row[d] = __float2bfloat16(v);
    }
}

// Standard LayerNorm [P, 1152] with FP32 weight & bias -> BF16 out.
// Grid: P, Block: 256
__global__ void k_q4vis_layernorm(
    const __nv_bfloat16* __restrict__ in,
    const float* __restrict__ w,
    const float* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int P
) {
    int p = blockIdx.x;
    if (p >= P) return;
    const __nv_bfloat16* src = in + (size_t)p * Q4VIS_DIM;
    __nv_bfloat16* dst = out + (size_t)p * Q4VIS_DIM;

    float sum = 0.0f;
    float sq = 0.0f;
    for (int d = threadIdx.x; d < Q4VIS_DIM; d += blockDim.x) {
        float v = __bfloat162float(src[d]);
        sum += v;
        sq += v * v;
    }
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    unsigned mask = 0xFFFFFFFFu;
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(mask, sum, off);
        sq  += __shfl_down_sync(mask, sq,  off);
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) { s_sum[warp] = sum; s_sq[warp] = sq; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float ts = 0.0f, tq = 0.0f;
        for (int i = 0; i < 8; ++i) { ts += s_sum[i]; tq += s_sq[i]; }
        float mean = ts * (1.0f / Q4VIS_DIM);
        float var = fmaxf(0.0f, tq * (1.0f / Q4VIS_DIM) - mean * mean);
        s_sum[0] = mean;
        s_sq[0] = rsqrtf(var + Q4VIS_LN_EPS);
    }
    __syncthreads();
    float mean = s_sum[0];
    float rstd = s_sq[0];
    for (int d = threadIdx.x; d < Q4VIS_DIM; d += blockDim.x) {
        float v = (__bfloat162float(src[d]) - mean) * rstd * w[d] + b[d];
        dst[d] = __float2bfloat16(v);
    }
}

// Split [P, 3456] QKV + bias into [16, P, 72] Q, K, V and apply 2D RoPE to Q and K.
// Grid: (P, 16), Block: 72
__global__ void k_q4vis_qkv_bias_rope2d(
    const __nv_bfloat16* __restrict__ qkv,       // [P, 3456]
    const float* __restrict__ qkv_b,             // [3456]
    const int32_t* __restrict__ coords,          // [P, 2] as (py, px)
    __nv_bfloat16* __restrict__ Q,               // [16, P, 72]
    __nv_bfloat16* __restrict__ K,               // [16, P, 72]
    __nv_bfloat16* __restrict__ V,               // [16, P, 72]
    int P
) {
    int p = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x; // 0..71
    if (p >= P || h >= Q4VIS_NUM_HEADS || d >= Q4VIS_HEAD_DIM) return;

    const int col = h * Q4VIS_HEAD_DIM + d;
    const __nv_bfloat16* row = qkv + (size_t)p * (3 * Q4VIS_DIM);

    __shared__ float sq[72];
    __shared__ float sk[72];
    sq[d] = __bfloat162float(row[col]) + qkv_b[col];
    sk[d] = __bfloat162float(row[Q4VIS_DIM + col]) + qkv_b[Q4VIS_DIM + col];
    float vv = __bfloat162float(row[2 * Q4VIS_DIM + col]) + qkv_b[2 * Q4VIS_DIM + col];
    __syncthreads();

    int py = coords[p * 2 + 0];
    int px = coords[p * 2 + 1];
    int j = (d < 36) ? d : (d - 36); // 0..35: 0..17 -> py, 18..35 -> px
    int k_idx = (j < 18) ? j : (j - 18);
    float pos = (j < 18) ? static_cast<float>(py) : static_cast<float>(px);
    float inv_freq = powf(10000.0f, -static_cast<float>(2 * k_idx) / 36.0f);
    float ang = pos * inv_freq;
    float cs, sn;
    sincosf(ang, &sn, &cs);

    float q_rot = (d < 36) ? (sq[d] * cs - sq[d + 36] * sn) : (sq[d] * cs + sq[d - 36] * sn);
    float k_rot = (d < 36) ? (sk[d] * cs - sk[d + 36] * sn) : (sk[d] * cs + sk[d - 36] * sn);

    size_t dst = ((size_t)h * P + p) * Q4VIS_HEAD_DIM + d;
    Q[dst] = __float2bfloat16(q_rot);
    K[dst] = __float2bfloat16(k_rot);
    V[dst] = __float2bfloat16(vv);
}

// Bidirectional FP32-accumulated online-softmax SDPA for Qwen4 ViT (H=16, D=72).
// Grid: (P, 16), Block: 128 (4 warps; each warp handles a tile of keys, reduced at end, or 72 threads for D=72).
// Using Block=72: each thread owns 1 output dim `d` of `Q[h, p, d]` and loops over keys in shared-memory tiles!
__global__ void __launch_bounds__(128) k_q4vis_sdpa(
    const __nv_bfloat16* __restrict__ Q,         // [16, P, 72]
    const __nv_bfloat16* __restrict__ K,         // [16, P, 72]
    const __nv_bfloat16* __restrict__ V,         // [16, P, 72]
    __nv_bfloat16* __restrict__ out,             // [P, 1152]
    int P
) {
    int p = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x; // 0..127
    if (p >= P || h >= Q4VIS_NUM_HEADS) return;

    const float scale = 1.0f / sqrtf(static_cast<float>(Q4VIS_HEAD_DIM));
    const __nv_bfloat16* q_ptr = Q + ((size_t)h * P + p) * Q4VIS_HEAD_DIM;
    const __nv_bfloat16* k_base = K + (size_t)h * P * Q4VIS_HEAD_DIM;
    const __nv_bfloat16* v_base = V + (size_t)h * P * Q4VIS_HEAD_DIM;

    __shared__ float s_q[72];
    if (tid < 72) s_q[tid] = __bfloat162float(q_ptr[tid]) * scale;
    __syncthreads();

    // Online softmax across 4 warps (each warp processes stride-4 keys, then combine across 4 warps).
    int warp = tid >> 5;
    int lane = tid & 31;
    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f; // lane owns d = lane, lane+32, lane+64 (if < 72)

    for (int kp = warp; kp < P; kp += 4) {
        const __nv_bfloat16* kp_ptr = k_base + (size_t)kp * Q4VIS_HEAD_DIM;
        float dot = s_q[lane] * __bfloat162float(kp_ptr[lane])
                  + s_q[lane + 32] * __bfloat162float(kp_ptr[lane + 32]);
        if (lane < 8) dot += s_q[lane + 64] * __bfloat162float(kp_ptr[lane + 64]);
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);

        float m_new = fmaxf(m_i, dot);
        float alpha = expf(m_i - m_new);
        float beta  = expf(dot - m_new);
        l_i = l_i * alpha + beta;
        m_i = m_new;

        const __nv_bfloat16* vp_ptr = v_base + (size_t)kp * Q4VIS_HEAD_DIM;
        acc0 = acc0 * alpha + beta * __bfloat162float(vp_ptr[lane]);
        acc1 = acc1 * alpha + beta * __bfloat162float(vp_ptr[lane + 32]);
        if (lane < 8) acc2 = acc2 * alpha + beta * __bfloat162float(vp_ptr[lane + 64]);
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][72];
    if (lane == 0) { s_m[warp] = m_i; s_l[warp] = l_i; }
    s_o[warp][lane] = acc0;
    s_o[warp][lane + 32] = acc1;
    if (lane < 8) s_o[warp][lane + 64] = acc2;
    __syncthreads();

    if (tid < 72) {
        float mg = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float w0 = expf(s_m[0] - mg);
        float w1 = expf(s_m[1] - mg);
        float w2 = expf(s_m[2] - mg);
        float w3 = expf(s_m[3] - mg);
        float denom = w0 * s_l[0] + w1 * s_l[1] + w2 * s_l[2] + w3 * s_l[3];
        float num = w0 * s_o[0][tid] + w1 * s_o[1][tid] + w2 * s_o[2][tid] + w3 * s_o[3][tid];
        out[(size_t)p * Q4VIS_DIM + h * Q4VIS_HEAD_DIM + tid] = __float2bfloat16(num / fmaxf(denom, 1e-12f));
    }
}

// Residual + bias: x[i] += y[i] + b[i % D]
__global__ void k_q4vis_add_bias_residual(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ y,
    const float* __restrict__ b,
    int rows, int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * D;
    if (idx >= total) return;
    int col = static_cast<int>(idx % D);
    float v = __bfloat162float(x[idx]) + __bfloat162float(y[idx]) + b[col];
    x[idx] = __float2bfloat16(v);
}

// In-place bias + gelu_pytorch_tanh
__global__ void k_q4vis_bias_gelu_tanh(
    __nv_bfloat16* __restrict__ x,
    const float* __restrict__ b,
    int rows, int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * D;
    if (idx >= total) return;
    int col = static_cast<int>(idx % D);
    float v = __bfloat162float(x[idx]) + b[col];
    const float k0 = 0.7978845608028654f; // sqrt(2/pi)
    float g = 0.5f * v * (1.0f + tanhf(k0 * (v + 0.044715f * v * v * v)));
    x[idx] = __float2bfloat16(g);
}

// In-place bias add: x[i] += b[i % D]
__global__ void k_q4vis_add_bias(
    __nv_bfloat16* __restrict__ x,
    const float* __restrict__ b,
    int rows, int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * D;
    if (idx >= total) return;
    int col = static_cast<int>(idx % D);
    x[idx] = __float2bfloat16(__bfloat162float(x[idx]) + b[col]);
}

// Scatter encoded visual embeddings [S_total, 2048] into d_hyper [B, 4 * 2048] for any token with vis_map[b] >= 0.
// Grid: B, Block: 256 (each thread copies uint4 = 8 BF16 elements -> 256 * 8 = 2048)
__global__ void __launch_bounds__(256) k_q4vis_scatter_hyper(
    const int32_t* __restrict__ vis_map,         // [B], -1 for text, >= 0 for visual token index
    const __nv_bfloat16* __restrict__ vis_emb,   // [S_total, 2048]
    __nv_bfloat16* __restrict__ hyper_out        // [B, 8192]
) {
    int b = blockIdx.x;
    int vi = vis_map[b];
    if (vi < 0) return;
    int tid = threadIdx.x;
    uint4 v = reinterpret_cast<const uint4*>(vis_emb + (size_t)vi * Q4VIS_OUT_DIM)[tid];
    uint4* dst = reinterpret_cast<uint4*>(hyper_out + (size_t)b * (4 * Q4VIS_OUT_DIM));
    dst[0 * 256 + tid] = v;
    dst[1 * 256 + tid] = v;
    dst[2 * 256 + tid] = v;
    dst[3 * 256 + tid] = v;
}

class Qwen4VisionEncoder {
public:
    struct BlockWeights {
        float* ln1_w = nullptr;
        float* ln1_b = nullptr;
        __nv_bfloat16* qkv_w = nullptr;
        float* qkv_b = nullptr;
        __nv_bfloat16* out_w = nullptr;
        float* out_b = nullptr;
        float* ln2_w = nullptr;
        float* ln2_b = nullptr;
        __nv_bfloat16* up_w = nullptr;
        float* up_b = nullptr;
        __nv_bfloat16* down_w = nullptr;
        float* down_b = nullptr;
    };

    bool loaded = false;
    __nv_bfloat16* d_patch_w = nullptr;
    float* d_patch_b = nullptr;
    float* d_pos_emb = nullptr;
    BlockWeights blk[Q4VIS_NUM_LAYERS];
    float* d_post_ln_w = nullptr;
    float* d_post_ln_b = nullptr;
    __nv_bfloat16* d_mm0_w = nullptr;
    float* d_mm0_b = nullptr;
    __nv_bfloat16* d_mm2_w = nullptr;
    float* d_mm2_b = nullptr;
    mutable ImageEmbeddingCache emb_cache;

    // Reusable high-water scratch buffers (avoids 12 cudaMalloc + 12 cudaFree per vision request).
    static constexpr int SCRATCH_MIN_CAP_P = 256;
    static constexpr int SCRATCH_KEEP_MAX_P = 4096;
    mutable int scratch_cap_P_ = 0;
    mutable __nv_bfloat16 *sc_patches_ = nullptr, *sc_x_ = nullptr, *sc_norm_ = nullptr, *sc_qkv_ = nullptr;
    mutable __nv_bfloat16 *sc_q_ = nullptr, *sc_k_ = nullptr, *sc_v_ = nullptr, *sc_attn_ = nullptr;
    mutable __nv_bfloat16 *sc_proj_ = nullptr, *sc_ffn_ = nullptr, *sc_mm_ = nullptr;
    mutable int32_t* sc_coords_ = nullptr;

    void free_scratch() const {
        auto cf = [](auto*& ptr) { if (ptr) { cudaFree(ptr); ptr = nullptr; } };
        cf(sc_patches_); cf(sc_x_); cf(sc_norm_); cf(sc_qkv_);
        cf(sc_q_); cf(sc_k_); cf(sc_v_); cf(sc_attn_);
        cf(sc_proj_); cf(sc_ffn_); cf(sc_mm_); cf(sc_coords_);
        scratch_cap_P_ = 0;
    }

    bool ensure_scratch(int req_P) const {
        if (req_P <= 0) return true;
        if (req_P <= scratch_cap_P_) return true;
        free_scratch();
        const int cap_P = std::max(req_P, SCRATCH_MIN_CAP_P);
        const int cap_S = std::max(1, (cap_P + 3) / 4);
        if (cudaMalloc(&sc_patches_, (size_t)cap_P * Q4VIS_PATCH_DIM * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&sc_x_,       (size_t)cap_P * Q4VIS_DIM * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&sc_norm_,    (size_t)cap_P * Q4VIS_DIM * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&sc_qkv_,     (size_t)cap_P * 3 * Q4VIS_DIM * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&sc_q_,       (size_t)cap_P * Q4VIS_DIM * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&sc_k_,       (size_t)cap_P * Q4VIS_DIM * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&sc_v_,       (size_t)cap_P * Q4VIS_DIM * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&sc_attn_,    (size_t)cap_P * Q4VIS_DIM * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&sc_proj_,    (size_t)cap_P * Q4VIS_DIM * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&sc_ffn_,     (size_t)cap_P * Q4VIS_FFN_DIM * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&sc_mm_,      (size_t)cap_S * Q4VIS_MERGE_DIM * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&sc_coords_,  (size_t)cap_P * 2 * sizeof(int32_t)) != cudaSuccess) {
            free_scratch();
            return false;
        }
        scratch_cap_P_ = cap_P;
        return true;
    }

    ~Qwen4VisionEncoder() { unload(); }

    void unload() {
        free_scratch();
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_patch_w); cf(d_patch_b); cf(d_pos_emb);
        for (int i = 0; i < Q4VIS_NUM_LAYERS; ++i) {
            cf(blk[i].ln1_w); cf(blk[i].ln1_b);
            cf(blk[i].qkv_w); cf(blk[i].qkv_b);
            cf(blk[i].out_w); cf(blk[i].out_b);
            cf(blk[i].ln2_w); cf(blk[i].ln2_b);
            cf(blk[i].up_w);  cf(blk[i].up_b);
            cf(blk[i].down_w); cf(blk[i].down_b);
        }
        cf(d_post_ln_w); cf(d_post_ln_b);
        cf(d_mm0_w); cf(d_mm0_b);
        cf(d_mm2_w); cf(d_mm2_b);
        emb_cache.clear();
        loaded = false;
    }

    // Pre-allocate baseline scratch and warm up all 6 BF16 cublasGemmEx shapes at load time
    // so the first live vision request never hits cold cuBLASLt heuristic/JIT latency.
    bool warmup(cublasHandle_t cublas, cudaStream_t stream) const {
        if (!loaded || cublas == nullptr) return false;
        auto t0 = std::chrono::steady_clock::now();
        constexpr int P = 4;
        constexpr int S = 1;
        if (!ensure_scratch(P)) {
            fprintf(stderr, "[q4vis] Warmup scratch alloc failed\n");
            return false;
        }
        __nv_bfloat16* d_tmp_out = nullptr;
        if (cudaMalloc(&d_tmp_out, (size_t)S * Q4VIS_OUT_DIM * sizeof(__nv_bfloat16)) != cudaSuccess) {
            fprintf(stderr, "[q4vis] Warmup output alloc failed\n");
            return false;
        }
        cublasSetStream(cublas, stream);
        const int32_t h_coords[P * 2] = {0, 0, 0, 1, 1, 0, 1, 1};
        cudaMemsetAsync(sc_patches_, 0, (size_t)P * Q4VIS_PATCH_DIM * sizeof(__nv_bfloat16), stream);
        cudaMemcpyAsync(sc_coords_, h_coords, sizeof(h_coords), cudaMemcpyHostToDevice, stream);

        bool ok = true;
        auto gemm_nt = [&](const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int M, int N, int K) {
            if (!ok) return;
            const float alpha = 1.0f, beta = 0.0f;
            cublasStatus_t st = cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                N, M, K,
                &alpha,
                B, CUDA_R_16BF, K,
                A, CUDA_R_16BF, K,
                &beta,
                C, CUDA_R_16BF, N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
            if (st != CUBLAS_STATUS_SUCCESS) {
                fprintf(stderr, "[q4vis] Warmup cublasGemmEx failed (status=%d M=%d N=%d K=%d)\n",
                        static_cast<int>(st), M, N, K);
                ok = false;
            }
        };

        // Cover all 6 distinct ViT + merger GEMM shapes once (patch, qkv, out, up, down, mm0, mm2)
        gemm_nt(sc_patches_, d_patch_w, sc_x_, P, Q4VIS_DIM, Q4VIS_PATCH_DIM);
        k_q4vis_add_bias_pos_embed<<<P, 256, 0, stream>>>(sc_x_, d_patch_b, d_pos_emb, sc_coords_, P, 2, 2);
        const auto& lw = blk[0];
        k_q4vis_layernorm<<<P, 256, 0, stream>>>(sc_x_, lw.ln1_w, lw.ln1_b, sc_norm_, P);
        gemm_nt(sc_norm_, lw.qkv_w, sc_qkv_, P, 3 * Q4VIS_DIM, Q4VIS_DIM);
        k_q4vis_qkv_bias_rope2d<<<dim3(P, Q4VIS_NUM_HEADS), Q4VIS_HEAD_DIM, 0, stream>>>(
            sc_qkv_, lw.qkv_b, sc_coords_, sc_q_, sc_k_, sc_v_, P);
        k_q4vis_sdpa<<<dim3(P, Q4VIS_NUM_HEADS), 128, 0, stream>>>(sc_q_, sc_k_, sc_v_, sc_attn_, P);
        gemm_nt(sc_attn_, lw.out_w, sc_proj_, P, Q4VIS_DIM, Q4VIS_DIM);
        k_q4vis_layernorm<<<P, 256, 0, stream>>>(sc_x_, lw.ln2_w, lw.ln2_b, sc_norm_, P);
        gemm_nt(sc_norm_, lw.up_w, sc_ffn_, P, Q4VIS_FFN_DIM, Q4VIS_DIM);
        gemm_nt(sc_ffn_, lw.down_w, sc_proj_, P, Q4VIS_DIM, Q4VIS_FFN_DIM);
        k_q4vis_layernorm<<<P, 256, 0, stream>>>(sc_x_, d_post_ln_w, d_post_ln_b, sc_norm_, P);
        gemm_nt(sc_norm_, d_mm0_w, sc_mm_, S, Q4VIS_MERGE_DIM, Q4VIS_MERGE_DIM);
        gemm_nt(sc_mm_, d_mm2_w, d_tmp_out, S, Q4VIS_OUT_DIM, Q4VIS_MERGE_DIM);

        cudaError_t sy = cudaStreamSynchronize(stream);
        cudaFree(d_tmp_out);
        if (sy != cudaSuccess) {
            fprintf(stderr, "[q4vis] Warmup cudaStreamSynchronize failed: %s\n", cudaGetErrorString(sy));
            ok = false;
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[q4vis] Warmup (P=%d, S=%d, scratch_cap_P=%d) %s in %.1f ms\n",
                P, S, scratch_cap_P_, ok ? "ok" : "FAILED", ms);
        return ok;
    }

    bool load(const std::string& q4vis_path) {
        unload();
        Q4VisHeader hdr;
        std::string err;
        if (!parse_q4vis_header(q4vis_path, hdr, &err)) {
            fprintf(stderr, "[q4vis] %s\n", err.c_str());
            return false;
        }
        std::ifstream f(q4vis_path, std::ios::binary);
        if (!f) return false;

        auto load_f32 = [&](const std::string& name, float*& dst, size_t expected_elems) -> bool {
            auto it = hdr.tensors.find(name);
            if (it == hdr.tensors.end()) {
                fprintf(stderr, "[q4vis] missing tensor %s\n", name.c_str());
                return false;
            }
            const auto& m = it->second;
            std::vector<float> buf(expected_elems);
            f.seekg(static_cast<std::streamoff>(hdr.data_start + m.offset));
            if (m.dtype == "f32" && m.nbytes == expected_elems * 4) {
                f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(m.nbytes));
            } else if (m.dtype == "bf16" && m.nbytes == expected_elems * 2) {
                std::vector<uint16_t> tmp(expected_elems);
                f.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(m.nbytes));
                for (size_t i = 0; i < expected_elems; ++i) buf[i] = bf16_bits_to_f32(tmp[i]);
            } else {
                fprintf(stderr, "[q4vis] bad size/dtype for %s (%s, %llu)\n", name.c_str(), m.dtype.c_str(), (unsigned long long)m.nbytes);
                return false;
            }
            if (!f) return false;
            if (cudaMalloc(&dst, expected_elems * sizeof(float)) != cudaSuccess) return false;
            if (cudaMemcpy(dst, buf.data(), expected_elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
            return true;
        };

        auto load_bf16 = [&](const std::string& name, __nv_bfloat16*& dst, size_t expected_elems) -> bool {
            auto it = hdr.tensors.find(name);
            if (it == hdr.tensors.end()) {
                fprintf(stderr, "[q4vis] missing tensor %s\n", name.c_str());
                return false;
            }
            const auto& m = it->second;
            std::vector<uint16_t> buf(expected_elems);
            f.seekg(static_cast<std::streamoff>(hdr.data_start + m.offset));
            if (m.dtype == "bf16" && m.nbytes == expected_elems * 2) {
                f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(m.nbytes));
            } else if (m.dtype == "f32" && m.nbytes == expected_elems * 4) {
                std::vector<float> tmp(expected_elems);
                f.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(m.nbytes));
                for (size_t i = 0; i < expected_elems; ++i) buf[i] = f32_to_bf16_bits(tmp[i]);
            } else {
                fprintf(stderr, "[q4vis] bad size/dtype for %s (%s, %llu)\n", name.c_str(), m.dtype.c_str(), (unsigned long long)m.nbytes);
                return false;
            }
            if (!f) return false;
            if (cudaMalloc(&dst, expected_elems * sizeof(__nv_bfloat16)) != cudaSuccess) return false;
            if (cudaMemcpy(dst, buf.data(), expected_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) != cudaSuccess) return false;
            return true;
        };

        bool ok = load_bf16("v.patch_embd.weight", d_patch_w, (size_t)Q4VIS_DIM * Q4VIS_PATCH_DIM)
               && load_f32 ("v.patch_embd.bias",   d_patch_b, Q4VIS_DIM)
               && load_f32 ("v.position_embd.weight", d_pos_emb, (size_t)Q4VIS_POS_GRID * Q4VIS_POS_GRID * Q4VIS_DIM);
        for (int i = 0; i < Q4VIS_NUM_LAYERS && ok; ++i) {
            std::string p = "v.blk." + std::to_string(i) + ".";
            ok = ok && load_f32 (p + "ln1.weight",      blk[i].ln1_w,  Q4VIS_DIM)
                    && load_f32 (p + "ln1.bias",        blk[i].ln1_b,  Q4VIS_DIM)
                    && load_bf16(p + "attn_qkv.weight", blk[i].qkv_w,  (size_t)3 * Q4VIS_DIM * Q4VIS_DIM)
                    && load_f32 (p + "attn_qkv.bias",   blk[i].qkv_b,  3 * Q4VIS_DIM)
                    && load_bf16(p + "attn_out.weight", blk[i].out_w,  (size_t)Q4VIS_DIM * Q4VIS_DIM)
                    && load_f32 (p + "attn_out.bias",   blk[i].out_b,  Q4VIS_DIM)
                    && load_f32 (p + "ln2.weight",      blk[i].ln2_w,  Q4VIS_DIM)
                    && load_f32 (p + "ln2.bias",        blk[i].ln2_b,  Q4VIS_DIM)
                    && load_bf16(p + "ffn_up.weight",   blk[i].up_w,   (size_t)Q4VIS_FFN_DIM * Q4VIS_DIM)
                    && load_f32 (p + "ffn_up.bias",     blk[i].up_b,   Q4VIS_FFN_DIM)
                    && load_bf16(p + "ffn_down.weight", blk[i].down_w, (size_t)Q4VIS_DIM * Q4VIS_FFN_DIM)
                    && load_f32 (p + "ffn_down.bias",   blk[i].down_b, Q4VIS_DIM);
        }
        ok = ok && load_f32 ("v.post_ln.weight", d_post_ln_w, Q4VIS_DIM)
                && load_f32 ("v.post_ln.bias",   d_post_ln_b, Q4VIS_DIM)
                && load_bf16("mm.0.weight",      d_mm0_w,     (size_t)Q4VIS_MERGE_DIM * Q4VIS_MERGE_DIM)
                && load_f32 ("mm.0.bias",        d_mm0_b,     Q4VIS_MERGE_DIM)
                && load_bf16("mm.2.weight",      d_mm2_w,     (size_t)Q4VIS_OUT_DIM * Q4VIS_MERGE_DIM)
                && load_f32 ("mm.2.bias",        d_mm2_b,     Q4VIS_OUT_DIM);
        if (!ok) {
            unload();
            return false;
        }
        loaded = true;
        if (const char* env_mb = std::getenv("ZAKO_VIT_CACHE_MB")) {
            long long mb = std::strtoll(env_mb, nullptr, 10);
            if (mb >= 0) emb_cache.set_max_bytes(static_cast<size_t>(mb) * 1024ULL * 1024ULL);
        }
        fprintf(stderr, "[q4vis] Loaded Qwen4 27L ViT + 2x2 merger from %s (%zu tensors, emb_cache=%zu MiB)\n",
                q4vis_path.c_str(), hdr.tensors.size(), static_cast<size_t>(emb_cache.max_bytes() / (1024ULL * 1024ULL)));
        return true;
    }

    // Encode a selected subset of images in `payload` (specified by `image_indices`) into newly allocated
    // device buffer `*d_out_emb` ([total_active_soft, 2048] BF16). Uses host-RAM LRU `emb_cache` keyed by
    // 128-bit image content hash to skip ViT compute on repeated/straddling images.
    // Caller owns `*d_out_emb` and must `cudaFree` it after prefill completes.
    bool encode_subset(
        const ZkviPayload& payload,
        const std::vector<uint32_t>& image_indices,
        cublasHandle_t cublas,
        cudaStream_t stream,
        __nv_bfloat16** d_out_emb,
        int* out_total_soft
    ) const {
        if (!loaded || payload.grids.empty() || image_indices.empty()) return false;

        std::vector<uint32_t> patch_offsets(payload.grids.size(), 0);
        uint32_t p_acc = 0;
        for (size_t i = 0; i < payload.grids.size(); ++i) {
            patch_offsets[i] = p_acc;
            p_acc += payload.grids[i].n_patches;
        }

        struct WorkItem {
            uint32_t img_idx = 0;
            uint32_t patch_off = 0;
            int soft_off = 0;
            ImageEmbCacheKey key{};
            const std::vector<uint16_t>* cached = nullptr;
        };
        std::vector<WorkItem> items;
        items.reserve(image_indices.size());

        int total_soft = 0;
        int max_miss_P = 0;
        for (uint32_t idx : image_indices) {
            if (idx >= payload.grids.size()) return false;
            const auto& g = payload.grids[idx];
            if (g.n_soft_tokens == 0 || g.n_patches == 0) return false;
            WorkItem wi;
            wi.img_idx = idx;
            wi.patch_off = patch_offsets[idx];
            wi.soft_off = total_soft;
            wi.key.grid_h = g.grid_h;
            wi.key.grid_w = g.grid_w;
            wi.key.n_patches = g.n_patches;
            wi.key.n_soft_tokens = g.n_soft_tokens;
            if (emb_cache.max_bytes() > 0) {
                hash_zkvi_image_content_128(payload, idx, wi.patch_off, wi.key.h0, wi.key.h1);
                wi.cached = emb_cache.lookup(wi.key);
            }
            if (!wi.cached) {
                max_miss_P = std::max(max_miss_P, static_cast<int>(g.n_patches));
            }
            total_soft += static_cast<int>(g.n_soft_tokens);
            items.push_back(wi);
        }
        if (total_soft <= 0) return false;

        const auto t_start = std::chrono::steady_clock::now();
        __nv_bfloat16* d_out = nullptr;
        if (cudaMalloc(&d_out, (size_t)total_soft * Q4VIS_OUT_DIM * sizeof(__nv_bfloat16)) != cudaSuccess) return false;

        if (max_miss_P > 0) {
            if (!ensure_scratch(max_miss_P)) {
                cudaFree(d_out);
                return false;
            }
            cublasSetStream(cublas, stream);
        }
        const auto t_alloc_done = std::chrono::steady_clock::now();

        __nv_bfloat16* d_patches = sc_patches_;
        __nv_bfloat16* d_x       = sc_x_;
        __nv_bfloat16* d_norm    = sc_norm_;
        __nv_bfloat16* d_qkv     = sc_qkv_;
        __nv_bfloat16* d_q       = sc_q_;
        __nv_bfloat16* d_k       = sc_k_;
        __nv_bfloat16* d_v       = sc_v_;
        __nv_bfloat16* d_attn    = sc_attn_;
        __nv_bfloat16* d_proj    = sc_proj_;
        __nv_bfloat16* d_ffn     = sc_ffn_;
        __nv_bfloat16* d_mm      = sc_mm_;
        int32_t*       d_coords  = sc_coords_;

        auto cleanup = [&]() {
            if (scratch_cap_P_ > SCRATCH_KEEP_MAX_P) {
                free_scratch();
            }
        };

        bool compute_ok = true;
        int miss_count = 0;
        // Row-major C[M, N] = A[M, K] @ B[N, K]^T  <=>  col-major C^T[N, M] = B^T[N, K] @ A^T[K, M]
        auto gemm_nt = [&](const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int M, int N, int K) {
            if (!compute_ok) return;
            const float alpha = 1.0f, beta = 0.0f;
            cublasStatus_t st = cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                N, M, K,
                &alpha,
                B, CUDA_R_16BF, K,
                A, CUDA_R_16BF, K,
                &beta,
                C, CUDA_R_16BF, N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
            if (st != CUBLAS_STATUS_SUCCESS) {
                fprintf(stderr, "[q4vis] cublasGemmEx failed (status=%d M=%d N=%d K=%d)\n",
                        static_cast<int>(st), M, N, K);
                compute_ok = false;
            }
        };

        struct PendingCacheInsert {
            ImageEmbCacheKey key;
            std::vector<uint16_t> host_bf16;
        };
        std::vector<PendingCacheInsert> pending_inserts;
        std::vector<uint16_t> h_bf16;

        for (const auto& wi : items) {
            const auto& g = payload.grids[wi.img_idx];
            const int P = static_cast<int>(g.n_patches);
            const int S = static_cast<int>(g.n_soft_tokens);
            __nv_bfloat16* dst_img = d_out + (size_t)wi.soft_off * Q4VIS_OUT_DIM;

            if (wi.cached) {
                cudaMemcpyAsync(dst_img, wi.cached->data(),
                                (size_t)S * Q4VIS_OUT_DIM * sizeof(uint16_t),
                                cudaMemcpyHostToDevice, stream);
                continue;
            }

            ++miss_count;
            const size_t n_pe = (size_t)P * Q4VIS_PATCH_DIM;
            h_bf16.resize(n_pe);
            const float* src_p = payload.patches_f32.data() + (size_t)wi.patch_off * Q4VIS_PATCH_DIM;
            for (size_t i = 0; i < n_pe; ++i) h_bf16[i] = f32_to_bf16_bits(src_p[i]);

            cudaMemcpyAsync(d_patches, h_bf16.data(), n_pe * sizeof(uint16_t), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_coords, payload.coords.data() + (size_t)wi.patch_off * 2,
                            (size_t)P * 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream);

            // 1. Patch embedding + 2D learned pos embed
            gemm_nt(d_patches, d_patch_w, d_x, P, Q4VIS_DIM, Q4VIS_PATCH_DIM);
            k_q4vis_add_bias_pos_embed<<<P, 256, 0, stream>>>(
                d_x, d_patch_b, d_pos_emb, d_coords, P, static_cast<int>(g.grid_h), static_cast<int>(g.grid_w));

            // 2. 27 ViT transformer blocks
            for (int l = 0; l < Q4VIS_NUM_LAYERS; ++l) {
                const auto& lw = blk[l];
                k_q4vis_layernorm<<<P, 256, 0, stream>>>(d_x, lw.ln1_w, lw.ln1_b, d_norm, P);
                gemm_nt(d_norm, lw.qkv_w, d_qkv, P, 3 * Q4VIS_DIM, Q4VIS_DIM);
                k_q4vis_qkv_bias_rope2d<<<dim3(P, Q4VIS_NUM_HEADS), Q4VIS_HEAD_DIM, 0, stream>>>(
                    d_qkv, lw.qkv_b, d_coords, d_q, d_k, d_v, P);
                k_q4vis_sdpa<<<dim3(P, Q4VIS_NUM_HEADS), 128, 0, stream>>>(d_q, d_k, d_v, d_attn, P);
                gemm_nt(d_attn, lw.out_w, d_proj, P, Q4VIS_DIM, Q4VIS_DIM);
                {
                    int tot = P * Q4VIS_DIM;
                    k_q4vis_add_bias_residual<<<(tot + 255) / 256, 256, 0, stream>>>(d_x, d_proj, lw.out_b, P, Q4VIS_DIM);
                }

                k_q4vis_layernorm<<<P, 256, 0, stream>>>(d_x, lw.ln2_w, lw.ln2_b, d_norm, P);
                gemm_nt(d_norm, lw.up_w, d_ffn, P, Q4VIS_FFN_DIM, Q4VIS_DIM);
                {
                    int tot = P * Q4VIS_FFN_DIM;
                    k_q4vis_bias_gelu_tanh<<<(tot + 255) / 256, 256, 0, stream>>>(d_ffn, lw.up_b, P, Q4VIS_FFN_DIM);
                }
                gemm_nt(d_ffn, lw.down_w, d_proj, P, Q4VIS_DIM, Q4VIS_FFN_DIM);
                {
                    int tot = P * Q4VIS_DIM;
                    k_q4vis_add_bias_residual<<<(tot + 255) / 256, 256, 0, stream>>>(d_x, d_proj, lw.down_b, P, Q4VIS_DIM);
                }
            }

            // 3. Post-LN + 2x2 Spatial Merger (patches already ordered in 2x2 merge blocks -> [S, 4608] directly!)
            k_q4vis_layernorm<<<P, 256, 0, stream>>>(d_x, d_post_ln_w, d_post_ln_b, d_norm, P);
            gemm_nt(d_norm, d_mm0_w, d_mm, S, Q4VIS_MERGE_DIM, Q4VIS_MERGE_DIM);
            {
                int tot = S * Q4VIS_MERGE_DIM;
                k_q4vis_bias_gelu_tanh<<<(tot + 255) / 256, 256, 0, stream>>>(d_mm, d_mm0_b, S, Q4VIS_MERGE_DIM);
            }
            gemm_nt(d_mm, d_mm2_w, dst_img, S, Q4VIS_OUT_DIM, Q4VIS_MERGE_DIM);
            {
                int tot = S * Q4VIS_OUT_DIM;
                k_q4vis_add_bias<<<(tot + 255) / 256, 256, 0, stream>>>(dst_img, d_mm2_b, S, Q4VIS_OUT_DIM);
            }

            const size_t emb_elems = (size_t)S * Q4VIS_OUT_DIM;
            if (emb_cache.max_bytes() >= emb_elems * sizeof(uint16_t)) {
                pending_inserts.push_back(PendingCacheInsert{wi.key, std::vector<uint16_t>(emb_elems)});
                cudaMemcpyAsync(pending_inserts.back().host_bf16.data(), dst_img,
                                emb_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream);
            }
        }

        const auto t_compute_done = std::chrono::steady_clock::now();
        cudaError_t sy = cudaStreamSynchronize(stream);
        const auto t_sync_done = std::chrono::steady_clock::now();
        if (sy != cudaSuccess) {
            fprintf(stderr, "[q4vis] encode cudaStreamSynchronize failed: %s\n", cudaGetErrorString(sy));
            compute_ok = false;
        }
        const double alloc_ms = std::chrono::duration<double, std::milli>(t_alloc_done - t_start).count();
        const double compute_ms = std::chrono::duration<double, std::milli>(t_compute_done - t_alloc_done).count();
        const double sync_ms = std::chrono::duration<double, std::milli>(t_sync_done - t_compute_done).count();
        const double total_ms = alloc_ms + compute_ms + sync_ms;
        if (!compute_ok || total_ms >= 500.0) {
            fprintf(stderr, "[q4vis] encode P_max=%d S_tot=%d miss=%d ok=%d alloc=%.1fms compute=%.1fms sync=%.1fms total=%.1fms\n",
                    max_miss_P, total_soft, miss_count, compute_ok ? 1 : 0, alloc_ms, compute_ms, sync_ms, total_ms);
        }
        if (!compute_ok) {
            cleanup();
            cudaFree(d_out);
            return false;
        }
        for (auto& ins : pending_inserts) {
            emb_cache.insert(ins.key, std::move(ins.host_bf16));
        }
        cleanup();
        *d_out_emb = d_out;
        *out_total_soft = total_soft;
        return true;
    }

    // Encode all images in `payload` into newly allocated device buffer `*d_out_emb` ([total_soft, 2048] BF16).
    // Caller owns `*d_out_emb` and must `cudaFree` it after prefill completes.
    bool encode(
        const ZkviPayload& payload,
        cublasHandle_t cublas,
        cudaStream_t stream,
        __nv_bfloat16** d_out_emb,
        int* out_total_soft
    ) const {
        std::vector<uint32_t> all_indices(payload.grids.size());
        for (size_t i = 0; i < payload.grids.size(); ++i) all_indices[i] = static_cast<uint32_t>(i);
        return encode_subset(payload, all_indices, cublas, stream, d_out_emb, out_total_soft);
    }
};

#endif // __CUDACC__

} // namespace q4vis
