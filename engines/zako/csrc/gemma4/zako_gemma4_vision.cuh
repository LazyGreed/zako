#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#ifdef __CUDACC__
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace gemma4 {

static constexpr char     ZKG4VIS_MAGIC[8]         = {'Z', 'K', 'G', '4', 'V', 'I', 'S', '1'};
static constexpr char     G4VIS_META_MAGIC[4]      = {'V', 'C', 'F', 'G'};
static constexpr char     G4VIS_UNIFIED_MAGIC[4]   = {'U', 'C', 'F', 'G'};
static constexpr char     ZKVI_SHM_MAGIC[4]        = {'Z', 'K', 'V', 'I'};
static constexpr char     ZKAU_SHM_MAGIC[4]        = {'Z', 'K', 'A', 'U'};
static constexpr uint32_t G4VIS_VERSION            = 1;
static constexpr uint32_t ZKVI_SHM_VERSION         = 1;
static constexpr uint32_t ZKAU_SHM_VERSION         = 1;
static constexpr uint64_t G4VIS_ALIGN        = 64;
static constexpr uint32_t G4VIS_DTYPE_F32    = 0;
static constexpr uint32_t G4VIS_DTYPE_BF16   = 2;

#pragma pack(push, 1)
struct G4VisFileHeader {
    char     magic[8];
    uint32_t version;
    uint32_t n_tensors;
    uint64_t data_offset;
    uint64_t total_size;
};

struct G4VisTensorEntry {
    char     name[128];
    uint64_t offset;
    uint64_t nbytes;
    uint32_t dtype;
    uint32_t ndim;
    int64_t  shape[4];
};

struct G4VisMetaBlock {
    char     meta_magic[4];
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_layers;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t patch_size;
    uint32_t pooling_kernel_size;
    uint32_t position_embedding_size;
    uint32_t proj_out_dim;
    uint32_t standardize;
    uint32_t image_token_id;
    float    rope_theta;
    float    rms_norm_eps;
    uint32_t default_output_length;
    uint32_t reserved;
};

struct G4UnifiedMetaBlock {
    char     meta_magic[4];         // "UCFG"
    uint32_t hidden_size;           // 3840
    uint32_t patch_in_dim;          // 6912
    uint32_t pos_emb_size;          // 1120
    uint32_t patch_size;            // 16
    uint32_t pooling_kernel_size;   // 3
    uint32_t proj_out_dim;          // 3840
    uint32_t image_token_id;        // 258880
    uint32_t has_audio;             // 0 or 1
    uint32_t audio_embed_dim;       // 640
    uint32_t audio_token_id;        // 258881
    float    rms_norm_eps;          // 1e-6
    float    ln_eps;                // 1e-5
    uint32_t default_output_length; // 280
    uint32_t reserved[2];           // 0, 0
};

struct VisionShmHeader {
    char     magic[4];       // "ZKVI"
    uint32_t version;        // 1
    uint32_t num_images;     // number of images in packet
    uint32_t total_patches;  // sum(grid_h * grid_w)
    uint32_t patch_dim;      // 768 (= 3 * 16 * 16)
    uint32_t flags;          // bit 0: 0=FP32 patches, 1=BF16 patches
};

struct AudioShmHeader {
    char     magic[4];       // "ZKAU"
    uint32_t version;        // 1
    uint32_t num_clips;      // number of audio clips in packet
    uint32_t total_tokens;   // total audio frame tokens T
    uint32_t frame_dim;      // 640 (16 kHz / 25 Hz = 640 samples/tok)
    uint32_t flags;          // bit 0: 0=FP32 frames, 1=BF16 frames
};

struct VisionImageEntryWire {
    uint32_t grid_h;         // patch rows (divisible by pooling_kernel_size)
    uint32_t grid_w;         // patch cols (divisible by pooling_kernel_size)
    uint32_t n_patches;      // grid_h * grid_w
    uint32_t n_soft_tokens;  // (grid_h / K) * (grid_w / K), or zero to infer
};

struct VisionPatchCoord {
    int32_t row;
    int32_t col;
};
#pragma pack(pop)

static_assert(sizeof(G4VisFileHeader) == 32, "G4VisFileHeader must be 32 bytes");
static_assert(sizeof(G4VisTensorEntry) == 184, "G4VisTensorEntry must be 184 bytes");
static_assert(sizeof(G4VisMetaBlock) == 64, "G4VisMetaBlock must be 64 bytes");
static_assert(sizeof(G4UnifiedMetaBlock) == 64, "G4UnifiedMetaBlock must be 64 bytes");
static_assert(sizeof(VisionShmHeader) == 24, "VisionShmHeader must be 24 bytes");
static_assert(sizeof(AudioShmHeader) == 24, "AudioShmHeader must be 24 bytes");
static_assert(sizeof(VisionImageEntryWire) == 16, "VisionImageEntryWire must be 16 bytes");
static_assert(sizeof(VisionPatchCoord) == 8, "VisionPatchCoord must be 8 bytes");

constexpr int kMaxImageTokens = 1120;

struct VisionImageGrid {
    int32_t h_patches    = 0;
    int32_t w_patches    = 0;
    int32_t patch_offset = 0;
    int32_t soft_tokens  = 0;

    int pooled_tokens(int k) const {
        if (k <= 0 || h_patches <= 0 || w_patches <= 0 || h_patches % k || w_patches % k)
            return -1;
        const int64_t count = int64_t(h_patches / k) * (w_patches / k);
        if (count > kMaxImageTokens || (soft_tokens != 0 && soft_tokens != count)) return -1;
        return static_cast<int>(count);
    }
};

struct Gemma4VisionConfig {
    bool  is_unified              = false;
    int   hidden_size             = 1152;
    int   intermediate_size       = 4304;
    int   num_layers              = 27;
    int   num_heads               = 16;
    int   head_dim                = 72;
    int   patch_size              = 16;
    int   patch_dim               = 768;
    int   patch_in_dim            = 6912;
    int   pooling_kernel_size     = 3;
    int   position_embedding_size = 10240;
    int   proj_out_dim            = 2816;
    int   default_output_length   = 280;
    int   image_token_id          = 258880;
    bool  standardize             = true;
    float rope_theta              = 100.0f;
    float rms_norm_eps            = 1e-6f;
    float ln_eps                  = 1e-5f;
    bool  has_audio               = false;
    int   audio_embed_dim         = 640;
    int   audio_token_id          = 258881;

    void apply_meta(const G4VisMetaBlock& m) {
        is_unified              = false;
        hidden_size             = static_cast<int>(m.hidden_size);
        intermediate_size       = static_cast<int>(m.intermediate_size);
        num_layers              = static_cast<int>(m.num_layers);
        num_heads               = static_cast<int>(m.num_heads);
        head_dim                = static_cast<int>(m.head_dim);
        patch_size              = static_cast<int>(m.patch_size);
        patch_dim               = 3 * patch_size * patch_size;
        pooling_kernel_size     = static_cast<int>(m.pooling_kernel_size);
        position_embedding_size = static_cast<int>(m.position_embedding_size);
        proj_out_dim            = static_cast<int>(m.proj_out_dim);
        standardize             = (m.standardize != 0);
        image_token_id          = static_cast<int>(m.image_token_id);
        rope_theta              = m.rope_theta;
        rms_norm_eps            = m.rms_norm_eps;
        default_output_length   = static_cast<int>(m.default_output_length);
        has_audio               = false;
    }

    void apply_unified_meta(const G4UnifiedMetaBlock& m) {
        is_unified              = true;
        hidden_size             = static_cast<int>(m.hidden_size);
        intermediate_size       = 0;
        num_layers              = 0;
        num_heads               = 0;
        head_dim                = 0;
        patch_size              = static_cast<int>(m.patch_size);
        patch_dim               = 3 * patch_size * patch_size;
        patch_in_dim            = static_cast<int>(m.patch_in_dim);
        pooling_kernel_size     = static_cast<int>(m.pooling_kernel_size);
        position_embedding_size = static_cast<int>(m.pos_emb_size);
        proj_out_dim            = static_cast<int>(m.proj_out_dim);
        standardize             = false;
        image_token_id          = static_cast<int>(m.image_token_id);
        has_audio               = (m.has_audio != 0);
        audio_embed_dim         = static_cast<int>(m.audio_embed_dim);
        audio_token_id          = static_cast<int>(m.audio_token_id);
        rms_norm_eps            = m.rms_norm_eps;
        ln_eps                  = m.ln_eps;
        default_output_length   = static_cast<int>(m.default_output_length);
    }
};

struct AudioShmPacket {
    uint32_t              version      = ZKAU_SHM_VERSION;
    uint32_t              num_clips    = 0;
    uint32_t              total_tokens = 0;
    uint32_t              frame_dim    = 640;
    uint32_t              flags        = 0;
    std::vector<uint16_t> frames_bf16; // [total_tokens * frame_dim], raw BF16 bits
};

struct VisionShmPacket {
    uint32_t                     version     = ZKVI_SHM_VERSION;
    uint32_t                     patch_dim   = 768;
    uint32_t                     patch_dtype = G4VIS_DTYPE_BF16;
    std::vector<VisionImageGrid> images;
    std::vector<int32_t>         pos_row;
    std::vector<int32_t>         pos_col;
    std::vector<uint16_t>        patches_bf16; // [total_patches * patch_dim], raw BF16 bits

    int total_patches() const { return static_cast<int>(pos_row.size()); }

    int total_soft_tokens(int pooling_kernel = 3) const {
        int total = 0;
        for (const auto& img : images) {
            const int count = img.pooled_tokens(pooling_kernel);
            if (count <= 0 || total > INT32_MAX - count) return -1;
            total += count;
        }
        return total;
    }
};

// Each contiguous run is one attention mask in build_vision_bidir_max_pos_kernel.
class VisionPrefillPlan {
    struct Span { int begin, end; };
    std::vector<Span> spans;
    int hard_cap = INT32_MAX;

public:
    bool prepare(const std::vector<int32_t>& ids, const VisionShmPacket& pkt,
                 const Gemma4VisionConfig& cfg, int max_seq, int chunk_cap) {
        spans.clear();
        hard_cap = chunk_cap;
        if (pkt.images.empty() || max_seq <= 0 || ids.size() >= static_cast<size_t>(max_seq))
            return false;
        int pos = 0;
        const int n = static_cast<int>(ids.size());
        for (const auto& img : pkt.images) {
            const int count = img.pooled_tokens(cfg.pooling_kernel_size);
            if (count <= 0 || count > chunk_cap) return false;
            while (pos < n && ids[pos] != cfg.image_token_id) ++pos;
            const int begin = pos;
            while (pos < n && ids[pos] == cfg.image_token_id) ++pos;
            if (pos - begin != count) return false;
            spans.push_back({begin, pos});
        }
        return std::find(ids.begin() + pos, ids.end(), cfg.image_token_id) == ids.end();
    }

    // Call only from a validated boundary. A front image may exceed the scheduler target.
    int step(int pos, int n, int target) const {
        const int end = pos + std::min(std::clamp(target, 1, hard_cap), n - pos);
        auto it = std::lower_bound(spans.begin(), spans.end(), end,
            [](const Span& span, int cut) { return span.end < cut; });
        if (it != spans.end() && it->begin < end && end < it->end)
            return (it->begin == pos ? it->end : it->begin) - pos;
        return end - pos;
    }
};

namespace vis_detail {

inline uint16_t f32_to_bf16_rne(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u); // quiet NaN
    }
    uint32_t lsb = (bits >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

inline std::string sanitize_shm_name(const std::string& raw) {
    size_t start = 0;
    while (start < raw.size() && raw[start] == '/') ++start;
    std::string clean = raw.substr(start);
    if (clean.empty() || clean.find('/') != std::string::npos ||
        clean.find("..") != std::string::npos) {
        return {};
    }
    return clean;
}

inline bool parse_g4vis_file_meta(
    const uint8_t* base,
    uint64_t file_size,
    G4VisFileHeader& hdr_out,
    Gemma4VisionConfig& cfg_out,
    std::unordered_map<std::string, G4VisTensorEntry>& index_out,
    std::string* err_out = nullptr)
{
    if (file_size < sizeof(G4VisFileHeader)) {
        if (err_out) *err_out = "g4vis file smaller than header";
        return false;
    }
    std::memcpy(&hdr_out, base, sizeof(G4VisFileHeader));
    if (std::memcmp(hdr_out.magic, ZKG4VIS_MAGIC, 8) != 0) {
        if (err_out) *err_out = "invalid ZKG4VIS1 magic";
        return false;
    }
    if (hdr_out.version != G4VIS_VERSION) {
        if (err_out) *err_out = "unsupported g4vis version";
        return false;
    }
    if ((hdr_out.data_offset % G4VIS_ALIGN) != 0 || hdr_out.data_offset > file_size) {
        if (err_out) *err_out = "invalid or unaligned g4vis data_offset";
        return false;
    }
    if (hdr_out.total_size != 0 && hdr_out.total_size > file_size) {
        if (err_out) *err_out = "truncated g4vis file";
        return false;
    }
    const uint64_t table_end = sizeof(G4VisFileHeader) +
                               static_cast<uint64_t>(hdr_out.n_tensors) * sizeof(G4VisTensorEntry);
    if (table_end > hdr_out.data_offset) {
        if (err_out) *err_out = "g4vis tensor table overlaps payload";
        return false;
    }

    // Optional 64B VCFG (SigLIP) or UCFG (Unified) metadata block immediately after tensor table
    if (hdr_out.data_offset >= table_end + sizeof(G4VisMetaBlock)) {
        char meta_magic[4];
        std::memcpy(meta_magic, base + table_end, 4);
        if (std::memcmp(meta_magic, G4VIS_META_MAGIC, 4) == 0) {
            G4VisMetaBlock meta{};
            std::memcpy(&meta, base + table_end, sizeof(G4VisMetaBlock));
            cfg_out.apply_meta(meta);
        } else if (std::memcmp(meta_magic, G4VIS_UNIFIED_MAGIC, 4) == 0) {
            G4UnifiedMetaBlock umeta{};
            std::memcpy(&umeta, base + table_end, sizeof(G4UnifiedMetaBlock));
            cfg_out.apply_unified_meta(umeta);
        }
    }

    index_out.clear();
    index_out.reserve(hdr_out.n_tensors * 2);
    const uint8_t* ent_ptr = base + sizeof(G4VisFileHeader);
    for (uint32_t i = 0; i < hdr_out.n_tensors; ++i) {
        G4VisTensorEntry e{};
        std::memcpy(&e, ent_ptr + static_cast<uint64_t>(i) * sizeof(G4VisTensorEntry), sizeof(G4VisTensorEntry));
        char name_buf[129];
        std::memcpy(name_buf, e.name, 128);
        name_buf[128] = '\0';
        if (e.offset < hdr_out.data_offset || e.offset > file_size || e.nbytes > file_size - e.offset) {
            if (err_out) *err_out = std::string("g4vis tensor out of bounds: ") + name_buf;
            return false;
        }
        if ((e.offset % G4VIS_ALIGN) != 0) {
            if (err_out) *err_out = std::string("g4vis tensor not 64B-aligned: ") + name_buf;
            return false;
        }
        index_out[std::string(name_buf)] = e;
    }
    return true;
}

} // namespace vis_detail

// Read a ZKVI vision patch packet from /dev/shm/<shm_name> and unlink it cleanly.
inline bool read_vis_shm(
    const std::string& shm_name,
    VisionShmPacket& out_pkt,
    std::string* err_out = nullptr, int pooling_kernel = 3)
{
    std::string clean = vis_detail::sanitize_shm_name(shm_name);
    if (clean.empty()) {
        if (err_out) *err_out = "invalid shm_name: " + shm_name;
        return false;
    }
    const std::string shm_path = "/dev/shm/" + clean;
    const std::string unlink_name = "/" + clean;

    int fd = ::open(shm_path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err_out) *err_out = "failed to open " + shm_path;
        return false;
    }

    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(VisionShmHeader))) {
        ::close(fd);
        ::shm_unlink(unlink_name.c_str());
        if (err_out) *err_out = "shm segment too small or fstat failed: " + shm_path;
        return false;
    }
    const uint64_t seg_size = static_cast<uint64_t>(st.st_size);
    void* mapped = ::mmap(nullptr, seg_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) {
        ::shm_unlink(unlink_name.c_str());
        if (err_out) *err_out = "mmap failed for " + shm_path;
        return false;
    }

    auto cleanup = [&]() {
        ::munmap(mapped, seg_size);
        ::shm_unlink(unlink_name.c_str());
    };

    const uint8_t* ptr = static_cast<const uint8_t*>(mapped);
    VisionShmHeader hdr{};
    std::memcpy(&hdr, ptr, sizeof(VisionShmHeader));

    if (std::memcmp(hdr.magic, ZKVI_SHM_MAGIC, 4) != 0) {
        cleanup();
        if (err_out) *err_out = "bad ZKVI magic in " + shm_path;
        return false;
    }
    if (hdr.version != ZKVI_SHM_VERSION) {
        cleanup();
        if (err_out) *err_out = "unsupported ZKVI version " + std::to_string(hdr.version);
        return false;
    }
    if (hdr.patch_dim != 768u) {
        cleanup();
        if (err_out) *err_out = "unexpected patch_dim " + std::to_string(hdr.patch_dim) + " (expected 768)";
        return false;
    }

    const bool     is_bf16     = (hdr.flags & 1u) != 0u;
    const uint64_t elem_bytes  = is_bf16 ? 2ull : 4ull;
    const uint64_t grids_off   = sizeof(VisionShmHeader);
    const uint64_t grids_bytes = static_cast<uint64_t>(hdr.num_images) * sizeof(VisionImageEntryWire);
    const uint64_t coord_off   = grids_off + grids_bytes;
    const uint64_t coord_bytes = static_cast<uint64_t>(hdr.total_patches) * sizeof(VisionPatchCoord);
    const uint64_t patch_off   = coord_off + coord_bytes;
    const uint64_t patch_elems = static_cast<uint64_t>(hdr.total_patches) * static_cast<uint64_t>(hdr.patch_dim);
    const uint64_t patch_bytes = patch_elems * elem_bytes;
    if (patch_off > seg_size || patch_bytes > seg_size - patch_off) {
        cleanup();
        if (err_out) *err_out = "truncated ZKVI payload in " + shm_path;
        return false;
    }

    out_pkt.version     = hdr.version;
    out_pkt.patch_dim   = hdr.patch_dim;
    out_pkt.patch_dtype = is_bf16 ? G4VIS_DTYPE_BF16 : G4VIS_DTYPE_F32;
    if (!hdr.num_images || hdr.num_images > hdr.total_patches || hdr.total_patches > INT32_MAX) {
        cleanup();
        if (err_out) *err_out = "invalid ZKVI image or patch count";
        return false;
    }
    out_pkt.images.resize(hdr.num_images);
    uint64_t running_off = 0;
    for (uint32_t i = 0; i < hdr.num_images; ++i) {
        VisionImageEntryWire w{};
        std::memcpy(&w, ptr + grids_off + static_cast<uint64_t>(i) * sizeof(VisionImageEntryWire),
                    sizeof(VisionImageEntryWire));
        if (w.grid_h == 0 || w.grid_w == 0 || w.n_patches != uint64_t(w.grid_h) * w.grid_w) {
            cleanup();
            if (err_out) *err_out = "invalid image grid dimensions in " + shm_path;
            return false;
        }
        if (running_off + w.n_patches > hdr.total_patches) {
            cleanup();
            if (err_out) *err_out = "image grid patch range exceeds total_patches";
            return false;
        }
        out_pkt.images[i] = VisionImageGrid{
            static_cast<int32_t>(w.grid_h),
            static_cast<int32_t>(w.grid_w),
            static_cast<int32_t>(running_off),
            static_cast<int32_t>(w.n_soft_tokens),
        };
        running_off += w.n_patches;
    }

    if (running_off != hdr.total_patches || out_pkt.total_soft_tokens(pooling_kernel) <= 0) {
        cleanup();
        if (err_out) *err_out = "ZKVI grids disagree with patch or pooled token counts";
        return false;
    }
    out_pkt.pos_row.resize(hdr.total_patches);
    out_pkt.pos_col.resize(hdr.total_patches);
    const auto* coords = reinterpret_cast<const VisionPatchCoord*>(ptr + coord_off);
    for (uint32_t i = 0; i < hdr.total_patches; ++i) {
        if (coords[i].row < 0 || coords[i].col < 0) {
            cleanup();
            if (err_out) *err_out = "negative patch coordinate in " + shm_path;
            return false;
        }
        out_pkt.pos_row[i] = coords[i].row;
        out_pkt.pos_col[i] = coords[i].col;
    }

    out_pkt.patches_bf16.resize(patch_elems);
    if (is_bf16) {
        if (patch_bytes > 0) {
            std::memcpy(out_pkt.patches_bf16.data(), ptr + patch_off, patch_bytes);
        }
    } else {
        const float* src_f32 = reinterpret_cast<const float*>(ptr + patch_off);
        for (uint64_t i = 0; i < patch_elems; ++i) {
            out_pkt.patches_bf16[i] = vis_detail::f32_to_bf16_rne(src_f32[i]);
        }
    }

    cleanup();
    return true;
}

// Read a ZKAU audio frame packet from /dev/shm/<shm_name> and unlink it cleanly.
inline bool read_aud_shm(
    const std::string& shm_name,
    AudioShmPacket& out_pkt,
    std::string* err_out = nullptr)
{
    std::string clean = vis_detail::sanitize_shm_name(shm_name);
    if (clean.empty()) {
        if (err_out) *err_out = "invalid audio shm_name: " + shm_name;
        return false;
    }
    const std::string shm_path = "/dev/shm/" + clean;
    const std::string unlink_name = "/" + clean;

    int fd = ::open(shm_path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err_out) *err_out = "failed to open " + shm_path;
        return false;
    }

    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(AudioShmHeader))) {
        ::close(fd);
        ::shm_unlink(unlink_name.c_str());
        if (err_out) *err_out = "audio shm segment too small or fstat failed: " + shm_path;
        return false;
    }
    const uint64_t seg_size = static_cast<uint64_t>(st.st_size);
    void* mapped = ::mmap(nullptr, seg_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) {
        ::shm_unlink(unlink_name.c_str());
        if (err_out) *err_out = "mmap failed for " + shm_path;
        return false;
    }

    auto cleanup = [&]() {
        ::munmap(mapped, seg_size);
        ::shm_unlink(unlink_name.c_str());
    };

    const uint8_t* ptr = static_cast<const uint8_t*>(mapped);
    AudioShmHeader hdr{};
    std::memcpy(&hdr, ptr, sizeof(AudioShmHeader));

    if (std::memcmp(hdr.magic, ZKAU_SHM_MAGIC, 4) != 0) {
        cleanup();
        if (err_out) *err_out = "bad ZKAU magic in " + shm_path;
        return false;
    }
    if (hdr.version != ZKAU_SHM_VERSION) {
        cleanup();
        if (err_out) *err_out = "unsupported ZKAU version " + std::to_string(hdr.version);
        return false;
    }
    if (hdr.frame_dim == 0u) {
        cleanup();
        if (err_out) *err_out = "invalid ZKAU frame_dim=0 in " + shm_path;
        return false;
    }

    const bool     is_bf16     = (hdr.flags & 1u) != 0u;
    const uint64_t elem_bytes  = is_bf16 ? 2ull : 4ull;
    const uint64_t data_off    = sizeof(AudioShmHeader);
    const uint64_t total_elems = static_cast<uint64_t>(hdr.total_tokens) * static_cast<uint64_t>(hdr.frame_dim);
    const uint64_t data_bytes  = total_elems * elem_bytes;
    if (data_off > seg_size || data_bytes > seg_size - data_off) {
        cleanup();
        if (err_out) *err_out = "truncated ZKAU payload in " + shm_path;
        return false;
    }

    out_pkt.version      = hdr.version;
    out_pkt.num_clips    = hdr.num_clips;
    out_pkt.total_tokens = hdr.total_tokens;
    out_pkt.frame_dim    = hdr.frame_dim;
    out_pkt.flags        = hdr.flags;
    out_pkt.frames_bf16.resize(total_elems);
    if (is_bf16) {
        if (data_bytes > 0) {
            std::memcpy(out_pkt.frames_bf16.data(), ptr + data_off, data_bytes);
        }
    } else {
        const float* src_f32 = reinterpret_cast<const float*>(ptr + data_off);
        for (uint64_t i = 0; i < total_elems; ++i) {
            out_pkt.frames_bf16[i] = vis_detail::f32_to_bf16_rne(src_f32[i]);
        }
    }

    cleanup();
    return true;
}

#ifdef __CUDACC__

struct Gemma4VisionLayerWeights {
    const __nv_bfloat16* input_layernorm            = nullptr; // [1152]
    const __nv_bfloat16* post_attention_layernorm   = nullptr; // [1152]
    const __nv_bfloat16* pre_feedforward_layernorm  = nullptr; // [1152]
    const __nv_bfloat16* post_feedforward_layernorm = nullptr; // [1152]
    const __nv_bfloat16* q_norm                     = nullptr; // [72]
    const __nv_bfloat16* k_norm                     = nullptr; // [72]
    const __nv_bfloat16* q_proj                     = nullptr; // [1152, 1152]
    const __nv_bfloat16* k_proj                     = nullptr; // [1152, 1152]
    const __nv_bfloat16* v_proj                     = nullptr; // [1152, 1152]
    const __nv_bfloat16* o_proj                     = nullptr; // [1152, 1152]
    const __nv_bfloat16* gate_proj                  = nullptr; // [4304, 1152]
    const __nv_bfloat16* up_proj                    = nullptr; // [4304, 1152]
    const __nv_bfloat16* down_proj                  = nullptr; // [1152, 4304]
};

struct Gemma4VisionWeights {
    uint8_t*                             d_slab          = nullptr;
    size_t                               slab_bytes      = 0;
    const __nv_bfloat16*                 patch_input_proj = nullptr; // [1152, 768] (VCFG)
    const __nv_bfloat16*                 pos_embed_table  = nullptr; // [2, 10240, 1152] (VCFG)
    const __nv_bfloat16*                 std_bias         = nullptr; // [1152] (VCFG)
    const __nv_bfloat16*                 std_scale        = nullptr; // [1152] (VCFG)
    const __nv_bfloat16*                 embed_proj       = nullptr; // [2816, 1152] or [3840, 3840]
    std::vector<Gemma4VisionLayerWeights> layers;

    // Unified Gemma 4 12B vision + audio weights (UCFG)
    const __nv_bfloat16*                 u_patch_ln1_w    = nullptr; // [6912]
    const __nv_bfloat16*                 u_patch_ln1_b    = nullptr; // [6912]
    const __nv_bfloat16*                 u_patch_dense_w  = nullptr; // [3840, 6912]
    const __nv_bfloat16*                 u_patch_dense_b  = nullptr; // [3840]
    const __nv_bfloat16*                 u_patch_ln2_w    = nullptr; // [3840]
    const __nv_bfloat16*                 u_patch_ln2_b    = nullptr; // [3840]
    const __nv_bfloat16*                 u_pos_embedding  = nullptr; // [1120, 2, 3840]
    const __nv_bfloat16*                 u_pos_norm_w     = nullptr; // [3840]
    const __nv_bfloat16*                 u_pos_norm_b     = nullptr; // [3840]
    const __nv_bfloat16*                 embed_audio_proj = nullptr; // [3840, 640] (optional)

    void release() {
        if (d_slab != nullptr) {
            cudaFree(d_slab);
            d_slab = nullptr;
        }
        slab_bytes       = 0;
        patch_input_proj = nullptr;
        pos_embed_table  = nullptr;
        std_bias         = nullptr;
        std_scale        = nullptr;
        embed_proj       = nullptr;
        layers.clear();
        u_patch_ln1_w    = nullptr;
        u_patch_ln1_b    = nullptr;
        u_patch_dense_w  = nullptr;
        u_patch_dense_b  = nullptr;
        u_patch_ln2_w    = nullptr;
        u_patch_ln2_b    = nullptr;
        u_pos_embedding  = nullptr;
        u_pos_norm_w     = nullptr;
        u_pos_norm_b     = nullptr;
        embed_audio_proj = nullptr;
    }
};

namespace vis_detail {

inline bool check_cuda(cudaError_t err, const char* file, int line, std::string* err_out = nullptr) {
    if (err == cudaSuccess) return true;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "[gemma4_vision] CUDA error at %s:%d: %s",
                  file, line, cudaGetErrorString(err));
    if (err_out) *err_out = buf;
    else std::fprintf(stderr, "%s\n", buf);
    return false;
}

inline bool check_cublas(cublasStatus_t st, const char* file, int line, std::string* err_out = nullptr) {
    if (st == CUBLAS_STATUS_SUCCESS) return true;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "[gemma4_vision] cuBLAS error at %s:%d: %d",
                  file, line, static_cast<int>(st));
    if (err_out) *err_out = buf;
    else std::fprintf(stderr, "%s\n", buf);
    return false;
}

__device__ __forceinline__ float vis_warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

// Scale pixel patches from [0, 1] to [-1, 1]: y = 2 * (x - 0.5) (HF Gemma4VisionPatchEmbedder)
__global__ void vis_scale_patches_bf16_kernel(
    __nv_bfloat16* __restrict__ patches,
    int64_t numel)
{
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= numel) return;
    float v = __bfloat162float(patches[i]);
    patches[i] = __float2bfloat16(2.0f * (v - 0.5f));
}

// Add 2D learned position embeddings: h[p, d] += table[0, col[p], d] + table[1, row[p], d]
// HF pixel_position_ids stores (x, y) = (col, row), so table[0] is x (col) and table[1] is y (row).
__global__ void vis_add_pos_embed_2d_kernel(
    __nv_bfloat16*       __restrict__ h,          // [N_p, D]
    const __nv_bfloat16* __restrict__ pos_table,  // [2, pos_size, D]
    const int32_t*       __restrict__ pos_row,    // [N_p]
    const int32_t*       __restrict__ pos_col,    // [N_p]
    int N_p, int D, int pos_size)
{
    int p = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= N_p || d >= D) return;
    int r = pos_row[p];
    int c = pos_col[p];
    if (r < 0) r = 0; else if (r >= pos_size) r = pos_size - 1;
    if (c < 0) c = 0; else if (c >= pos_size) c = pos_size - 1;
    const int64_t stride_dim = static_cast<int64_t>(pos_size) * D;
    float v  = __bfloat162float(h[static_cast<int64_t>(p) * D + d]);
    float pc = __bfloat162float(pos_table[static_cast<int64_t>(c) * D + d]);
    float pr = __bfloat162float(pos_table[stride_dim + static_cast<int64_t>(r) * D + d]);
    h[static_cast<int64_t>(p) * D + d] = __float2bfloat16(v + pc + pr);
}

// Gemma-4 RMSNorm on BF16 rows: y = x * rsqrt(mean(x^2) + eps) * w (or unit weight if w == nullptr)
__global__ void vis_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,  // [N, D]
    const __nv_bfloat16* __restrict__ w,  // [D] or nullptr
    __nv_bfloat16*       __restrict__ y,  // [N, D]
    int D, float eps)
{
    int row = blockIdx.x;
    const __nv_bfloat16* xrow = x + static_cast<int64_t>(row) * D;
    __nv_bfloat16*       yrow = y + static_cast<int64_t>(row) * D;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(xrow[i]);
        sum_sq += v * v;
    }
    sum_sq = vis_warp_reduce_sum(sum_sq);

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();

    int nwarps = (blockDim.x + 31) >> 5;
    float total = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) total = vis_warp_reduce_sum(total);
    if (threadIdx.x == 0) smem[0] = rsqrtf(total / static_cast<float>(D) + eps);
    __syncthreads();

    float inv_rms = smem[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(xrow[i]) * inv_rms;
        if (w != nullptr) v *= __bfloat162float(w[i]);
        yrow[i] = __float2bfloat16(v);
    }
}

// Fused post-norm + residual add: residual[r, i] += RMSNorm(x[r], w, eps)[i]
__global__ void vis_rmsnorm_residual_add_bf16_kernel(
    __nv_bfloat16*       __restrict__ residual, // [N, D] in/out
    const __nv_bfloat16* __restrict__ x,        // [N, D]
    const __nv_bfloat16* __restrict__ w,        // [D]
    int D, float eps)
{
    int row = blockIdx.x;
    const __nv_bfloat16* xrow = x + static_cast<int64_t>(row) * D;
    __nv_bfloat16*       rrow = residual + static_cast<int64_t>(row) * D;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(xrow[i]);
        sum_sq += v * v;
    }
    sum_sq = vis_warp_reduce_sum(sum_sq);

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();

    int nwarps = (blockDim.x + 31) >> 5;
    float total = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) total = vis_warp_reduce_sum(total);
    if (threadIdx.x == 0) smem[0] = rsqrtf(total / static_cast<float>(D) + eps);
    __syncthreads();

    float inv_rms = smem[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float nv = __bfloat162float(xrow[i]) * inv_rms * __bfloat162float(w[i]);
        float rv = __bfloat162float(rrow[i]);
        rrow[i] = __float2bfloat16(rv + nv);
    }
}

// Fused per-head Q/K RMSNorm (weighted) + V RMSNorm (scale-free) + 2D Axial RoPE (theta=100.0)
// Grid: (N_p, num_heads), Block: 128 threads (supports head_dim <= 128, e.g. 72)
__global__ void vis_qkv_norm_rope_2d_kernel(
    __nv_bfloat16*       __restrict__ q,       // [N_p, H * Dh]
    __nv_bfloat16*       __restrict__ k,       // [N_p, H * Dh]
    __nv_bfloat16*       __restrict__ v,       // [N_p, H * Dh]
    const __nv_bfloat16* __restrict__ q_norm,  // [Dh]
    const __nv_bfloat16* __restrict__ k_norm,  // [Dh]
    const int32_t*       __restrict__ pos_row, // [N_p]
    const int32_t*       __restrict__ pos_col, // [N_p]
    int num_heads, int head_dim, float eps, float rope_theta)
{
    const int p = blockIdx.x;
    const int h = blockIdx.y;
    const int t = threadIdx.x;
    const int64_t base = (static_cast<int64_t>(p) * num_heads + h) * head_dim;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_reduce[4];

    float qv = (t < head_dim) ? __bfloat162float(q[base + t]) : 0.0f;
    float kv = (t < head_dim) ? __bfloat162float(k[base + t]) : 0.0f;
    float vv = (t < head_dim) ? __bfloat162float(v[base + t]) : 0.0f;

    const int lane = t & 31;
    const int wid  = t >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;

    // Q RMSNorm
    float q_sq = vis_warp_reduce_sum(qv * qv);
    if (lane == 0) s_reduce[wid] = q_sq;
    __syncthreads();
    if (wid == 0) {
        float tot = (t < nwarps) ? s_reduce[t] : 0.0f;
        tot = vis_warp_reduce_sum(tot);
        if (t == 0) s_reduce[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    float q_inv = s_reduce[0];
    __syncthreads();

    // K RMSNorm
    float k_sq = vis_warp_reduce_sum(kv * kv);
    if (lane == 0) s_reduce[wid] = k_sq;
    __syncthreads();
    if (wid == 0) {
        float tot = (t < nwarps) ? s_reduce[t] : 0.0f;
        tot = vis_warp_reduce_sum(tot);
        if (t == 0) s_reduce[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    float k_inv = s_reduce[0];
    __syncthreads();

    // V scale-free RMSNorm
    float v_sq = vis_warp_reduce_sum(vv * vv);
    if (lane == 0) s_reduce[wid] = v_sq;
    __syncthreads();
    if (wid == 0) {
        float tot = (t < nwarps) ? s_reduce[t] : 0.0f;
        tot = vis_warp_reduce_sum(tot);
        if (t == 0) s_reduce[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    float v_inv = s_reduce[0];

    if (t < head_dim) {
        s_q[t] = qv * q_inv * __bfloat162float(q_norm[t]);
        s_k[t] = kv * k_inv * __bfloat162float(k_norm[t]);
        v[base + t] = __float2bfloat16(vv * v_inv);
    }
    __syncthreads();

    // 2D axial RoPE: split head_dim into two equal halves [0..D/2-1] (x=col) and [D/2..D-1] (y=row)
    // HF pixel_position_ids is (x, y) = (col, row); recomposition_frequencies concatenates [x, x, y, y].
    const int half_d = head_dim >> 1;      // 36 for Dh=72
    const int pairs  = half_d >> 1;        // 18 pairs per axis
    if (t < half_d) {
        const int axis = (t < pairs) ? 0 : 1;
        const int j    = (axis == 0) ? t : (t - pairs);
        const int idx0 = axis * half_d + j;
        const int idx1 = idx0 + pairs;
        const float pos = static_cast<float>(axis == 0 ? pos_col[p] : pos_row[p]);
        const float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(j) / static_cast<float>(half_d));
        const float angle = pos * inv_freq;
        float s, c;
        __sincosf(angle, &s, &c);

        float q0 = s_q[idx0], q1 = s_q[idx1];
        q[base + idx0] = __float2bfloat16(q0 * c - q1 * s);
        q[base + idx1] = __float2bfloat16(q1 * c + q0 * s);

        float k0 = s_k[idx0], k1 = s_k[idx1];
        k[base + idx0] = __float2bfloat16(k0 * c - k1 * s);
        k[base + idx1] = __float2bfloat16(k1 * c + k0 * s);
    }
}

// Tiled online-softmax full bidirectional scaled dot-product attention for one image.
// Grid: (N_img, num_heads), Block: 128 threads (head_dim <= 128).
// Zero N_img x N_img global memory allocation; O(N_img^2 * D) compute.
// Pack [n_img, H, Dh] -> [H, n_img, Dh] BF16 for batched cuBLAS attention
__global__ void vis_pack_qkv_hm_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ q_hm,
    __nv_bfloat16* __restrict__ k_hm,
    __nv_bfloat16* __restrict__ v_hm,
    int patch_offset,
    int n_img,
    int H,
    int Dh)
{
    const int total = n_img * H * Dh;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = idx % Dh;
    const int tmp = idx / Dh;
    const int h = tmp % H;
    const int p = tmp / H;
    const int src = ((patch_offset + p) * H + h) * Dh + d;
    const int dst = (h * n_img + p) * Dh + d;
    q_hm[dst] = q_in[src];
    k_hm[dst] = k_in[src];
    v_hm[dst] = v_in[src];
}

// Online-softmax update + O rescale per (h, qi) row for tiled bidirectional attention
__global__ void vis_tiled_online_softmax_kernel(
    const float* __restrict__ S_f32,   // [H, qb, kb]
    __nv_bfloat16* __restrict__ P_bf16,// [H, qb, kb]
    float* __restrict__ O_f32,         // [H, qb, Dh]
    float* __restrict__ m_buf,         // [H, qb]
    float* __restrict__ l_buf,         // [H, qb]
    int qb,
    int kb,
    int Dh,
    int is_first_tile)
{
    const int qi = blockIdx.x;
    const int h  = blockIdx.y;
    const int tid = threadIdx.x;
    const int row_idx = h * qb + qi;
    const float* s_row = S_f32 + static_cast<size_t>(row_idx) * kb;
    __nv_bfloat16* p_row = P_bf16 + static_cast<size_t>(row_idx) * kb;
    float* o_row = O_f32 + static_cast<size_t>(row_idx) * Dh;

    float local_max = -1e30f;
    for (int k = tid; k < kb; k += blockDim.x) {
        local_max = fmaxf(local_max, s_row[k]);
    }
    __shared__ float smem[4];
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, off));
    }
    if ((tid & 31) == 0) smem[tid >> 5] = local_max;
    __syncthreads();
    if (tid == 0) {
        float m = smem[0];
        for (int w = 1; w < (blockDim.x >> 5); ++w) m = fmaxf(m, smem[w]);
        smem[0] = m;
    }
    __syncthreads();
    const float tile_max = smem[0];
    const float m_old = is_first_tile ? -1e30f : m_buf[row_idx];
    const float l_old = is_first_tile ? 0.0f   : l_buf[row_idx];
    const float m_new = fmaxf(m_old, tile_max);
    const float alpha = is_first_tile ? 0.0f : __expf(m_old - m_new);

    if (is_first_tile) {
        for (int d = tid; d < Dh; d += blockDim.x) o_row[d] = 0.0f;
    } else if (alpha != 1.0f) {
        for (int d = tid; d < Dh; d += blockDim.x) o_row[d] *= alpha;
    }

    float local_sum = 0.0f;
    for (int k = tid; k < kb; k += blockDim.x) {
        float w = __expf(s_row[k] - m_new);
        p_row[k] = __float2bfloat16(w);
        local_sum += w;
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_xor_sync(0xffffffff, local_sum, off);
    }
    if ((tid & 31) == 0) smem[tid >> 5] = local_sum;
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) sum += smem[w];
        m_buf[row_idx] = m_new;
        l_buf[row_idx] = l_old * alpha + sum;
    }
}

// Unpack and normalize [H, qb, Dh] FP32 -> [patch_offset + q0 + qi, H, Dh] BF16
__global__ void vis_unpack_attn_out_kernel(
    const float* __restrict__ O_f32,
    const float* __restrict__ l_buf,
    __nv_bfloat16* __restrict__ out,
    int patch_offset,
    int q0,
    int qb,
    int H,
    int Dh)
{
    const int total = qb * H * Dh;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = idx % Dh;
    const int tmp = idx / Dh;
    const int h = tmp % H;
    const int qi = tmp / H;
    const int row_idx = h * qb + qi;
    const float inv_l = 1.0f / (l_buf[row_idx] + 1e-12f);
    const int dst = ((patch_offset + q0 + qi) * H + h) * Dh + d;
    out[dst] = __float2bfloat16(O_f32[static_cast<size_t>(row_idx) * Dh + d] * inv_l);
}

template <int TILE_KV = 32, int MAX_DH = 72>
__global__ void vis_bidirectional_attn_kernel(
    const __nv_bfloat16* __restrict__ q,   // [N_p, H * Dh]
    const __nv_bfloat16* __restrict__ k,   // [N_p, H * Dh]
    const __nv_bfloat16* __restrict__ v,   // [N_p, H * Dh]
    __nv_bfloat16*       __restrict__ out, // [N_p, H * Dh]
    int patch_offset, int N_img, int num_heads, int head_dim, float attn_scale)
{
    const int qi = blockIdx.x;
    const int h  = blockIdx.y;
    const int t  = threadIdx.x;
    const int lane = t & 31;
    const int wid  = t >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;

    const int64_t q_base = (static_cast<int64_t>(patch_offset + qi) * num_heads + h) * head_dim;
    const float q_val = (t < head_dim) ? (__bfloat162float(q[q_base + t]) * attn_scale) : 0.0f;

    __shared__ __nv_bfloat16 s_k[TILE_KV][MAX_DH];
    __shared__ __nv_bfloat16 s_v[TILE_KV][MAX_DH];
    __shared__ float s_dot[4];

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc = 0.0f;

    for (int tile_start = 0; tile_start < N_img; tile_start += TILE_KV) {
        const int tile_len = (tile_start + TILE_KV <= N_img) ? TILE_KV : (N_img - tile_start);
        const int total_elems = tile_len * head_dim;
        for (int idx = t; idx < total_elems; idx += blockDim.x) {
            int ki = idx / head_dim;
            int d  = idx - ki * head_dim;
            int64_t kv_base = (static_cast<int64_t>(patch_offset + tile_start + ki) * num_heads + h) * head_dim + d;
            s_k[ki][d] = k[kv_base];
            s_v[ki][d] = v[kv_base];
        }
        __syncthreads();

        for (int ki = 0; ki < tile_len; ++ki) {
            float prod = (t < head_dim) ? (q_val * __bfloat162float(s_k[ki][t])) : 0.0f;
            float wsum = vis_warp_reduce_sum(prod);
            if (lane == 0) s_dot[wid] = wsum;
            __syncthreads();
            if (wid == 0) {
                float tot = (t < nwarps) ? s_dot[t] : 0.0f;
                tot = vis_warp_reduce_sum(tot);
                if (t == 0) s_dot[0] = tot;
            }
            __syncthreads();

            const float score = s_dot[0];
            __syncthreads();
            const float m_new = fmaxf(m_i, score);
            const float alpha = __expf(m_i - m_new);
            const float p_val = __expf(score - m_new);
            l_i = l_i * alpha + p_val;
            if (t < head_dim) {
                acc = acc * alpha + p_val * __bfloat162float(s_v[ki][t]);
            }
            m_i = m_new;
        }
        __syncthreads();
    }

    if (t < head_dim) {
        out[q_base + t] = __float2bfloat16(acc / (l_i + 1e-12f));
    }
}

// Gated GELU (gelu_pytorch_tanh): gate[i] = gelu_tanh(gate[i]) * up[i]
__global__ void vis_geglu_pytorch_tanh_bf16_kernel(
    __nv_bfloat16*       __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    int64_t numel)
{
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= numel) return;
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    float g = __bfloat162float(gate[i]);
    float u = __bfloat162float(up[i]);
    float inner = kSqrt2OverPi * (g + 0.044715f * g * g * g);
    float act = 0.5f * g * (1.0f + tanhf(inner));
    gate[i] = __float2bfloat16(act * u);
}

// K x K spatial average pooling + sqrt(hidden_size) scaling + optional FP32 standardization per image
__global__ void vis_avg_pool_2d_kernel(
    const __nv_bfloat16* __restrict__ in_h,      // [N_p, D]
    __nv_bfloat16*       __restrict__ out_h,     // [N_vis, D]
    const __nv_bfloat16* __restrict__ std_bias,  // [D] or nullptr
    const __nv_bfloat16* __restrict__ std_scale, // [D] or nullptr
    int patch_offset, int vis_offset,
    int H_p, int W_p, int K, int D, float root_hidden_scale)
{
    const int H_out = H_p / K;
    const int W_out = W_p / K;
    const int out_idx = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (out_idx >= H_out * W_out || d >= D) return;

    const int oy = out_idx / W_out;
    const int ox = out_idx - oy * W_out;
    float sum = 0.0f;
    for (int ky = 0; ky < K; ++ky) {
        const int py = oy * K + ky;
        for (int kx = 0; kx < K; ++kx) {
            const int px = ox * K + kx;
            const int p = patch_offset + py * W_p + px;
            sum += __bfloat162float(in_h[static_cast<int64_t>(p) * D + d]);
        }
    }
    const float inv_area = 1.0f / static_cast<float>(K * K);
    float val = sum * inv_area * root_hidden_scale;
    if (std_bias != nullptr && std_scale != nullptr) {
        val = (val - __bfloat162float(std_bias[d])) * __bfloat162float(std_scale[d]);
    }
    out_h[static_cast<int64_t>(vis_offset + out_idx) * D + d] = __float2bfloat16(val);
}

// Gemma-4 vision standardization in FP32: h = (h - std_bias) * std_scale
__global__ void vis_standardize_bf16_kernel(
    __nv_bfloat16*       __restrict__ h,         // [N_vis, D]
    const __nv_bfloat16* __restrict__ std_bias,  // [D]
    const __nv_bfloat16* __restrict__ std_scale, // [D]
    int N_vis, int D)
{
    int row = blockIdx.y;
    int d   = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N_vis || d >= D) return;
    int64_t idx = static_cast<int64_t>(row) * D + d;
    float v = __bfloat162float(h[idx]);
    float b = __bfloat162float(std_bias[d]);
    float s = __bfloat162float(std_scale[d]);
    h[idx] = __float2bfloat16((v - b) * s);
}

// Unified Gemma-4 12B: merge K x K cells of P x P x 3 patches from ZKVI [N_p, 768]
// into row-major (K*P) x (K*P) x 3 vectors [N_vis, 6912] keeping raw [0, 1] range.
// Also records cell coords (row=cy, col=cx) for 2D pos embedding.
__global__ void vis_unified_merge_3x3_kernel(
    const __nv_bfloat16* __restrict__ patches,    // [N_p, patch_dim]
    __nv_bfloat16*       __restrict__ merged,     // [N_vis, patch_in_dim]
    int32_t*             __restrict__ cell_row,   // [N_vis]
    int32_t*             __restrict__ cell_col,   // [N_vis]
    int patch_offset, int vis_offset,
    int H_p, int W_p, int P, int K, int patch_dim, int patch_in_dim)
{
    const int H_out = H_p / K;
    const int W_out = W_p / K;
    const int out_idx = blockIdx.y;
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (out_idx >= H_out * W_out || e >= patch_in_dim) return;

    const int cy = out_idx / W_out;
    const int cx = out_idx - cy * W_out;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        cell_row[vis_offset + out_idx] = cy;
        cell_col[vis_offset + out_idx] = cx;
    }

    const int cell_side = K * P; // 48
    const int c   = e % 3;
    const int pix = e / 3;
    const int y48 = pix / cell_side;
    const int x48 = pix - y48 * cell_side;
    const int ky  = y48 / P;
    const int dy  = y48 - ky * P;
    const int kx  = x48 / P;
    const int dx  = x48 - kx * P;

    const int py = cy * K + ky;
    const int px = cx * K + kx;
    const int src_p = patch_offset + py * W_p + px;
    const int src_e = (dy * P + dx) * 3 + c;
    merged[static_cast<int64_t>(vis_offset + out_idx) * patch_in_dim + e] =
        patches[static_cast<int64_t>(src_p) * patch_dim + src_e];
}

// Standard LayerNorm in FP32 -> BF16: y = ((x - mean) / sqrt(var + eps)) * w + b
__global__ void vis_layernorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, // [N, D]
    const __nv_bfloat16* __restrict__ w, // [D]
    const __nv_bfloat16* __restrict__ b, // [D]
    __nv_bfloat16*       __restrict__ y, // [N, D]
    int D, float eps)
{
    const int row = blockIdx.x;
    const __nv_bfloat16* xrow = x + static_cast<int64_t>(row) * D;
    __nv_bfloat16*       yrow = y + static_cast<int64_t>(row) * D;

    const int lane   = threadIdx.x & 31;
    const int wid    = threadIdx.x >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    __shared__ float smem[32];

    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        sum += __bfloat162float(xrow[i]);
    }
    sum = vis_warp_reduce_sum(sum);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();

    float tot_sum = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) tot_sum = vis_warp_reduce_sum(tot_sum);
    if (threadIdx.x == 0) smem[0] = tot_sum / static_cast<float>(D);
    __syncthreads();
    const float mean = smem[0];

    float var_sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float diff = __bfloat162float(xrow[i]) - mean;
        var_sum += diff * diff;
    }
    var_sum = vis_warp_reduce_sum(var_sum);
    if (lane == 0) smem[wid] = var_sum;
    __syncthreads();

    float tot_var = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) tot_var = vis_warp_reduce_sum(tot_var);
    if (threadIdx.x == 0) smem[0] = rsqrtf(tot_var / static_cast<float>(D) + eps);
    __syncthreads();
    const float inv_std = smem[0];

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = (__bfloat162float(xrow[i]) - mean) * inv_std;
        v = v * __bfloat162float(w[i]) + __bfloat162float(b[i]);
        yrow[i] = __float2bfloat16(v);
    }
}

// Add 1D bias to BF16 matrix rows in FP32 -> BF16
__global__ void vis_add_bias_bf16_kernel(
    __nv_bfloat16*       __restrict__ h,    // [N, D]
    const __nv_bfloat16* __restrict__ bias, // [D]
    int N, int D)
{
    const int row = blockIdx.y;
    const int d   = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N || d >= D) return;
    const int64_t idx = static_cast<int64_t>(row) * D + d;
    float v = __bfloat162float(h[idx]) + __bfloat162float(bias[d]);
    h[idx] = __float2bfloat16(v);
}

// Unified Gemma-4 12B 2D position embedding addition:
// pos_emb has shape [pos_size, 2, D]; h[i, d] += pos_emb[cx, 0, d] + pos_emb[cy, 1, d]
__global__ void vis_unified_add_pos_embed_kernel(
    __nv_bfloat16*       __restrict__ h,        // [N_vis, D]
    const __nv_bfloat16* __restrict__ pos_emb,  // [pos_size, 2, D]
    const int32_t*       __restrict__ cell_row, // [N_vis]
    const int32_t*       __restrict__ cell_col, // [N_vis]
    int N_vis, int D, int pos_size)
{
    const int i = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N_vis || d >= D) return;
    int cx = cell_col[i];
    int cy = cell_row[i];
    if (cx < 0) cx = 0; else if (cx >= pos_size) cx = pos_size - 1;
    if (cy < 0) cy = 0; else if (cy >= pos_size) cy = pos_size - 1;
    const int64_t h_idx = static_cast<int64_t>(i) * D + d;
    const int64_t x_idx = (static_cast<int64_t>(cx) * 2 + 0) * D + d;
    const int64_t y_idx = (static_cast<int64_t>(cy) * 2 + 1) * D + d;
    float v = __bfloat162float(h[h_idx])
            + __bfloat162float(pos_emb[x_idx])
            + __bfloat162float(pos_emb[y_idx]);
    h[h_idx] = __float2bfloat16(v);
}

} // namespace vis_detail

// Scatter projected vision embeddings into text hidden states wherever d_tokens[i] == image_token_id (258880).
// Overload for FP32 text hidden state (zako_gemma4_forward.cuh native hidden dtype).
__global__ void scatter_vision_embeddings_kernel(
    float*               __restrict__ d_h,       // [seq_len, D_text]
    const __nv_bfloat16* __restrict__ d_vis_emb, // [n_vis, D_text]
    const int32_t*       __restrict__ d_tokens,  // [seq_len]
    int seq_len, int n_vis, int D_text, int image_token_id = 258880)
{
    const int i = blockIdx.x;
    if (i >= seq_len || d_tokens[i] != image_token_id) return;

    int local_cnt = 0;
    for (int j = threadIdx.x; j < i; j += blockDim.x) {
        if (d_tokens[j] == image_token_id) ++local_cnt;
    }
    // Warp + block reduction for ordinal vis_idx
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_cnt += __shfl_down_sync(0xffffffffu, local_cnt, offset);
    }
    __shared__ int s_cnt[32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    if (lane == 0) s_cnt[wid] = local_cnt;
    __syncthreads();

    const int nwarps = (blockDim.x + 31) >> 5;
    if (wid == 0) {
        int tot = (threadIdx.x < nwarps) ? s_cnt[threadIdx.x] : 0;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            tot += __shfl_down_sync(0xffffffffu, tot, offset);
        }
        if (threadIdx.x == 0) s_cnt[0] = tot;
    }
    __syncthreads();

    const int vis_idx = s_cnt[0];
    if (vis_idx >= n_vis) return;

    const __nv_bfloat16* src = d_vis_emb + static_cast<int64_t>(vis_idx) * D_text;
    float*               dst = d_h + static_cast<int64_t>(i) * D_text;
    for (int d = threadIdx.x; d < D_text; d += blockDim.x) {
        dst[d] = __bfloat162float(src[d]);
    }
}

// Overload for BF16 text hidden state.
__global__ void scatter_vision_embeddings_bf16_kernel(
    __nv_bfloat16*       __restrict__ d_h,       // [seq_len, D_text]
    const __nv_bfloat16* __restrict__ d_vis_emb, // [n_vis, D_text]
    const int32_t*       __restrict__ d_tokens,  // [seq_len]
    int seq_len, int n_vis, int D_text, int image_token_id = 258880)
{
    const int i = blockIdx.x;
    if (i >= seq_len || d_tokens[i] != image_token_id) return;

    int local_cnt = 0;
    for (int j = threadIdx.x; j < i; j += blockDim.x) {
        if (d_tokens[j] == image_token_id) ++local_cnt;
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_cnt += __shfl_down_sync(0xffffffffu, local_cnt, offset);
    }
    __shared__ int s_cnt[32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    if (lane == 0) s_cnt[wid] = local_cnt;
    __syncthreads();

    const int nwarps = (blockDim.x + 31) >> 5;
    if (wid == 0) {
        int tot = (threadIdx.x < nwarps) ? s_cnt[threadIdx.x] : 0;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            tot += __shfl_down_sync(0xffffffffu, tot, offset);
        }
        if (threadIdx.x == 0) s_cnt[0] = tot;
    }
    __syncthreads();

    const int vis_idx = s_cnt[0];
    if (vis_idx >= n_vis) return;

    const __nv_bfloat16* src = d_vis_emb + static_cast<int64_t>(vis_idx) * D_text;
    __nv_bfloat16*       dst = d_h + static_cast<int64_t>(i) * D_text;
    for (int d = threadIdx.x; d < D_text; d += blockDim.x) {
        dst[d] = src[d];
    }
}

class Gemma4VisionEncoder {
public:
    Gemma4VisionEncoder() = default;
    ~Gemma4VisionEncoder() { release(); }

    Gemma4VisionEncoder(const Gemma4VisionEncoder&) = delete;
    Gemma4VisionEncoder& operator=(const Gemma4VisionEncoder&) = delete;

    const Gemma4VisionConfig& config() const { return cfg_; }
    const Gemma4VisionWeights& weights() const { return weights_; }
    bool is_loaded() const { return loaded_; }
    bool is_unified() const { return cfg_.is_unified; }
    bool supports_audio() const {
        return loaded_ && cfg_.has_audio && weights_.embed_audio_proj != nullptr;
    }
    size_t gpu_weight_bytes() const { return weights_.slab_bytes; }

    void release() {
        free_scratch();
        weights_.release();
        if (cublas_ != nullptr) {
            cublasDestroy(cublas_);
            cublas_ = nullptr;
        }
        loaded_ = false;
    }

    bool load(const std::string& g4vis_path, cudaStream_t stream, std::string* err_out = nullptr) {
        release();

        int fd = ::open(g4vis_path.c_str(), O_RDONLY);
        if (fd < 0) {
            if (err_out) *err_out = "failed to open g4vis file: " + g4vis_path;
            return false;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(G4VisFileHeader))) {
            ::close(fd);
            if (err_out) *err_out = "fstat failed or file too small: " + g4vis_path;
            return false;
        }
        const uint64_t file_size = static_cast<uint64_t>(st.st_size);
        void* mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped == MAP_FAILED) {
            ::close(fd);
            if (err_out) *err_out = "mmap failed for: " + g4vis_path;
            return false;
        }
        auto unmap_file = [&]() {
            ::munmap(mapped, file_size);
            ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            ::close(fd);
        };

        const uint8_t* base = static_cast<const uint8_t*>(mapped);
        G4VisFileHeader hdr{};
        std::unordered_map<std::string, G4VisTensorEntry> index;
        cfg_ = Gemma4VisionConfig{};
        if (!vis_detail::parse_g4vis_file_meta(base, file_size, hdr, cfg_, index, err_out)) {
            unmap_file();
            return false;
        }

        const uint64_t end_off = (hdr.total_size != 0 && hdr.total_size <= file_size)
            ? hdr.total_size : file_size;
        const size_t payload_bytes = static_cast<size_t>(end_off - hdr.data_offset);

        if (!vis_detail::check_cuda(cudaMalloc(&weights_.d_slab, payload_bytes), __FILE__, __LINE__, err_out)) {
            unmap_file();
            return false;
        }
        weights_.slab_bytes = payload_bytes;

        if (!vis_detail::check_cuda(
                cudaMemcpyAsync(weights_.d_slab, base + hdr.data_offset, payload_bytes,
                                cudaMemcpyHostToDevice, stream),
                __FILE__, __LINE__, err_out) ||
            !vis_detail::check_cuda(cudaStreamSynchronize(stream), __FILE__, __LINE__, err_out)) {
            unmap_file();
            release();
            return false;
        }
        unmap_file();

        auto resolve = [&](const std::string& name, bool required) -> const __nv_bfloat16* {
            auto it = index.find(name);
            if (it == index.end()) {
                if (required && err_out) *err_out = "missing g4vis tensor: " + name;
                return nullptr;
            }
            if (it->second.dtype != G4VIS_DTYPE_BF16) {
                if (required && err_out) *err_out = "non-BF16 g4vis tensor: " + name;
                return nullptr;
            }
            const uint64_t rel = it->second.offset - hdr.data_offset;
            return reinterpret_cast<const __nv_bfloat16*>(weights_.d_slab + rel);
        };

        if (cfg_.is_unified) {
            weights_.u_patch_ln1_w   = resolve("vision_embedder.patch_ln1.weight", true);
            weights_.u_patch_ln1_b   = resolve("vision_embedder.patch_ln1.bias", true);
            weights_.u_patch_dense_w = resolve("vision_embedder.patch_dense.weight", true);
            weights_.u_patch_dense_b = resolve("vision_embedder.patch_dense.bias", true);
            weights_.u_patch_ln2_w   = resolve("vision_embedder.patch_ln2.weight", true);
            weights_.u_patch_ln2_b   = resolve("vision_embedder.patch_ln2.bias", true);
            weights_.u_pos_embedding = resolve("vision_embedder.pos_embedding", true);
            weights_.u_pos_norm_w    = resolve("vision_embedder.pos_norm.weight", true);
            weights_.u_pos_norm_b    = resolve("vision_embedder.pos_norm.bias", true);
            weights_.embed_proj      = resolve("embed_vision.embedding_projection", true);
            weights_.embed_audio_proj = resolve("embed_audio.embedding_projection", cfg_.has_audio);
            if (!weights_.u_patch_ln1_w || !weights_.u_patch_ln1_b ||
                !weights_.u_patch_dense_w || !weights_.u_patch_dense_b ||
                !weights_.u_patch_ln2_w || !weights_.u_patch_ln2_b ||
                !weights_.u_pos_embedding || !weights_.u_pos_norm_w ||
                !weights_.u_pos_norm_b || !weights_.embed_proj ||
                (cfg_.has_audio && !weights_.embed_audio_proj)) {
                release();
                return false;
            }
            if (weights_.embed_audio_proj != nullptr) {
                cfg_.has_audio = true;
            }
        } else {
            weights_.patch_input_proj = resolve("patch_embedder.input_proj", true);
            weights_.pos_embed_table  = resolve("patch_embedder.position_embedding_table", true);
            weights_.embed_proj       = resolve("embed_vision.embedding_projection", true);
            weights_.std_bias         = resolve("std_bias", false);
            weights_.std_scale        = resolve("std_scale", false);
            if (!weights_.patch_input_proj || !weights_.pos_embed_table || !weights_.embed_proj) {
                release();
                return false;
            }
            if (cfg_.standardize && (!weights_.std_bias || !weights_.std_scale)) {
                if (err_out) *err_out = "standardize=true but std_bias/std_scale missing";
                release();
                return false;
            }

            weights_.layers.resize(static_cast<size_t>(cfg_.num_layers));
            for (int l = 0; l < cfg_.num_layers; ++l) {
                const std::string p = "L" + std::to_string(l) + ".";
                auto& lw = weights_.layers[static_cast<size_t>(l)];
                lw.input_layernorm            = resolve(p + "input_layernorm", true);
                lw.post_attention_layernorm   = resolve(p + "post_attention_layernorm", true);
                lw.pre_feedforward_layernorm  = resolve(p + "pre_feedforward_layernorm", true);
                lw.post_feedforward_layernorm = resolve(p + "post_feedforward_layernorm", true);
                lw.q_norm                     = resolve(p + "attn.q_norm", true);
                lw.k_norm                     = resolve(p + "attn.k_norm", true);
                lw.q_proj                     = resolve(p + "attn.q_proj", true);
                lw.k_proj                     = resolve(p + "attn.k_proj", true);
                lw.v_proj                     = resolve(p + "attn.v_proj", true);
                lw.o_proj                     = resolve(p + "attn.o_proj", true);
                lw.gate_proj                  = resolve(p + "mlp.gate_proj", true);
                lw.up_proj                    = resolve(p + "mlp.up_proj", true);
                lw.down_proj                  = resolve(p + "mlp.down_proj", true);
                if (!lw.input_layernorm || !lw.post_attention_layernorm ||
                    !lw.pre_feedforward_layernorm || !lw.post_feedforward_layernorm ||
                    !lw.q_norm || !lw.k_norm || !lw.q_proj || !lw.k_proj ||
                    !lw.v_proj || !lw.o_proj || !lw.gate_proj || !lw.up_proj || !lw.down_proj) {
                    release();
                    return false;
                }
            }
        }

        if (!vis_detail::check_cublas(cublasCreate(&cublas_), __FILE__, __LINE__, err_out)) {
            release();
            return false;
        }
        // Warm up cuBLAS BF16/FP32 Tensor Core handle at startup to avoid ~5.8s first-vision JIT stall
        {
            __nv_bfloat16* d_wu = nullptr;
            if (cudaMalloc(&d_wu, 3 * 16 * 16 * sizeof(__nv_bfloat16)) == cudaSuccess) {
                const float alpha = 1.0f, beta = 0.0f;
                (void)cublasGemmEx(
                    cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                    16, 16, 16, &alpha,
                    d_wu, CUDA_R_16BF, 16,
                    d_wu + 256, CUDA_R_16BF, 16,
                    &beta, d_wu + 512, CUDA_R_16BF, 16,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                (void)cudaDeviceSynchronize();
                cudaFree(d_wu);
            }
        }
        loaded_ = true;
        return true;
    }

    bool read_vis_shm(
        const std::string& shm_name,
        VisionShmPacket& out_pkt,
        std::string* err_out = nullptr)
    {
        return ::gemma4::read_vis_shm(shm_name, out_pkt, err_out, cfg_.pooling_kernel_size);
    }

    static bool read_aud_shm(
        const std::string& shm_name,
        AudioShmPacket& out_pkt,
        std::string* err_out = nullptr)
    {
        return ::gemma4::read_aud_shm(shm_name, out_pkt, err_out);
    }

    bool encode(
        const VisionShmPacket& pkt,
        __nv_bfloat16* d_out_vis_emb,
        int& out_n_vis,
        cudaStream_t stream,
        std::string* err_out = nullptr)
    {
        out_n_vis = 0;
        if (!loaded_) {
            if (err_out) *err_out = "Gemma4VisionEncoder not loaded";
            return false;
        }
        const int N_p = pkt.total_patches();
        if (N_p <= 0 || pkt.images.empty()) {
            return true;
        }
        if (static_cast<int>(pkt.patch_dim) != cfg_.patch_dim) {
            if (err_out) *err_out = "packet patch_dim mismatch";
            return false;
        }

        if (cfg_.is_unified) {
            return encode_unified(pkt, d_out_vis_emb, out_n_vis, stream, err_out);
        }

        const int D  = cfg_.hidden_size;
        const int FF = cfg_.intermediate_size;
        const int H  = cfg_.num_heads;
        const int Dh = cfg_.head_dim;
        const int K  = cfg_.pooling_kernel_size;
        const int D_out = cfg_.proj_out_dim;

        const int total_vis = pkt.total_soft_tokens(K);
        if (total_vis <= 0) {
            if (err_out) *err_out = "invalid pooled image token count";
            return false;
        }
        if (!ensure_scratch(N_p, total_vis, err_out)) return false;
        if (!vis_detail::check_cublas(cublasSetStream(cublas_, stream), __FILE__, __LINE__, err_out)) {
            return false;
        }

        cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
        const bool timing_ok =
            (cudaEventCreate(&ev_start) == cudaSuccess) &&
            (cudaEventCreate(&ev_stop) == cudaSuccess);
        auto cleanup_events = [&]() {
            if (ev_start) cudaEventDestroy(ev_start);
            if (ev_stop)  cudaEventDestroy(ev_stop);
        };
        if (timing_ok) {
            cudaEventRecord(ev_start, stream);
        }

        // Upload patches + 2D coordinates
        if (!vis_detail::check_cuda(
                cudaMemcpyAsync(d_patches_, pkt.patches_bf16.data(),
                                static_cast<size_t>(N_p) * cfg_.patch_dim * sizeof(uint16_t),
                                cudaMemcpyHostToDevice, stream),
                __FILE__, __LINE__, err_out) ||
            !vis_detail::check_cuda(
                cudaMemcpyAsync(d_pos_row_, pkt.pos_row.data(),
                                static_cast<size_t>(N_p) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream),
                __FILE__, __LINE__, err_out) ||
            !vis_detail::check_cuda(
                cudaMemcpyAsync(d_pos_col_, pkt.pos_col.data(),
                                static_cast<size_t>(N_p) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream),
                __FILE__, __LINE__, err_out)) {
            cleanup_events();
            return false;
        }

        // 1. Scale patches [0, 1] -> [-1, 1], project [N_p, 768] @ input_proj[1152, 768]^T, add 2D pos embed
        {
            const int64_t patch_numel = static_cast<int64_t>(N_p) * cfg_.patch_dim;
            const int blocks = static_cast<int>((patch_numel + 255) / 256);
            vis_detail::vis_scale_patches_bf16_kernel<<<blocks, 256, 0, stream>>>(
                d_patches_, patch_numel);
        }
        if (!gemm_bf16(d_patches_, weights_.patch_input_proj, d_h_, N_p, D, cfg_.patch_dim, err_out)) {
            cleanup_events();
            return false;
        }
        {
            dim3 blk(256);
            dim3 grd((D + 255) / 256, N_p);
            vis_detail::vis_add_pos_embed_2d_kernel<<<grd, blk, 0, stream>>>(
                d_h_, weights_.pos_embed_table, d_pos_row_, d_pos_col_,
                N_p, D, cfg_.position_embedding_size);
        }

        // 2. 27x ViT encoder layers
        const int64_t mlp_numel = static_cast<int64_t>(N_p) * FF;
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const auto& lw = weights_.layers[static_cast<size_t>(l)];

            vis_detail::vis_rmsnorm_bf16_kernel<<<N_p, 256, 0, stream>>>(
                d_h_, lw.input_layernorm, d_norm_, D, cfg_.rms_norm_eps);

            if (!gemm_bf16(d_norm_, lw.q_proj, d_q_, N_p, D, D, err_out) ||
                !gemm_bf16(d_norm_, lw.k_proj, d_k_, N_p, D, D, err_out) ||
                !gemm_bf16(d_norm_, lw.v_proj, d_v_, N_p, D, D, err_out)) {
                return false;
            }

            {
                dim3 grd(N_p, H);
                vis_detail::vis_qkv_norm_rope_2d_kernel<<<grd, 128, 0, stream>>>(
                    d_q_, d_k_, d_v_, lw.q_norm, lw.k_norm,
                    d_pos_row_, d_pos_col_, H, Dh, cfg_.rms_norm_eps, cfg_.rope_theta);
            }

            // Full bidirectional scaled dot-product attention per image (Gemma 4 QK-norm scaling=1.0)
            for (const auto& img : pkt.images) {
                const int n_img = img.h_patches * img.w_patches;
                constexpr int Q_BLK = 256;
                constexpr int K_BLK = 256;
                const size_t gate_bytes = static_cast<size_t>(N_p) * FF * sizeof(__nv_bfloat16);
                const size_t up_bytes   = static_cast<size_t>(N_p) * FF * sizeof(__nv_bfloat16);
                const size_t qkv_hm_bytes = static_cast<size_t>(3) * H * n_img * Dh * sizeof(__nv_bfloat16);
                const size_t s_bytes = static_cast<size_t>(H) * Q_BLK * K_BLK * sizeof(float);
                const size_t p_bytes = static_cast<size_t>(H) * Q_BLK * K_BLK * sizeof(__nv_bfloat16);
                const size_t o_bytes = static_cast<size_t>(H) * Q_BLK * Dh * sizeof(float);
                const size_t ml_bytes = static_cast<size_t>(2) * H * Q_BLK * sizeof(float);
                const size_t need_up = s_bytes + p_bytes + o_bytes + ml_bytes + 1024;
                if (n_img >= 256 && gate_bytes >= qkv_hm_bytes && up_bytes >= need_up) {
                    // Alias idle d_mlp_gate_ (Q_hm, K_hm, V_hm) and d_mlp_up_ (S_f32, P_bf16, O_f32, m, l) — 0 extra VRAM
                    const size_t per_hm = static_cast<size_t>(H) * n_img * Dh;
                    __nv_bfloat16* q_hm = d_mlp_gate_;
                    __nv_bfloat16* k_hm = d_mlp_gate_ + per_hm;
                    __nv_bfloat16* v_hm = d_mlp_gate_ + 2 * per_hm;
                    {
                        const int total = n_img * H * Dh;
                        vis_detail::vis_pack_qkv_hm_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
                            d_q_, d_k_, d_v_, q_hm, k_hm, v_hm, img.patch_offset, n_img, H, Dh);
                    }
                    auto* up_raw = reinterpret_cast<uint8_t*>(d_mlp_up_);
                    float* s_f32 = reinterpret_cast<float*>(up_raw);
                    __nv_bfloat16* p_bf16 = reinterpret_cast<__nv_bfloat16*>(up_raw + s_bytes);
                    const size_t o_off = (s_bytes + p_bytes + 255) & ~static_cast<size_t>(255);
                    float* o_f32 = reinterpret_cast<float*>(up_raw + o_off);
                    float* m_buf = o_f32 + static_cast<size_t>(H) * Q_BLK * Dh;
                    float* l_buf = m_buf + static_cast<size_t>(H) * Q_BLK;
                    const float alpha = 1.0f;
                    const float beta0 = 0.0f;
                    const float beta1 = 1.0f;
                    const long long stride_hm = static_cast<long long>(n_img) * Dh;
                    for (int q0 = 0; q0 < n_img; q0 += Q_BLK) {
                        const int qb = std::min(Q_BLK, n_img - q0);
                        for (int k0 = 0; k0 < n_img; k0 += K_BLK) {
                            const int kb = std::min(K_BLK, n_img - k0);
                            if (!vis_detail::check_cublas(
                                    cublasGemmStridedBatchedEx(
                                        cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                                        kb, qb, Dh, &alpha,
                                        k_hm + static_cast<size_t>(k0) * Dh, CUDA_R_16BF, Dh, stride_hm,
                                        q_hm + static_cast<size_t>(q0) * Dh, CUDA_R_16BF, Dh, stride_hm,
                                        &beta0,
                                        s_f32, CUDA_R_32F, kb, static_cast<long long>(qb) * kb,
                                        H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                                    __FILE__, __LINE__, err_out)) {
                                return false;
                            }
                            {
                                dim3 grd(qb, H);
                                vis_detail::vis_tiled_online_softmax_kernel<<<grd, 128, 0, stream>>>(
                                    s_f32, p_bf16, o_f32, m_buf, l_buf, qb, kb, Dh, k0 == 0 ? 1 : 0);
                            }
                            if (!vis_detail::check_cublas(
                                    cublasGemmStridedBatchedEx(
                                        cublas_, CUBLAS_OP_N, CUBLAS_OP_N,
                                        Dh, qb, kb, &alpha,
                                        v_hm + static_cast<size_t>(k0) * Dh, CUDA_R_16BF, Dh, stride_hm,
                                        p_bf16, CUDA_R_16BF, kb, static_cast<long long>(qb) * kb,
                                        &beta1,
                                        o_f32, CUDA_R_32F, Dh, static_cast<long long>(qb) * Dh,
                                        H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                                    __FILE__, __LINE__, err_out)) {
                                return false;
                            }
                        }
                        {
                            const int total = qb * H * Dh;
                            vis_detail::vis_unpack_attn_out_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
                                o_f32, l_buf, d_attn_out_, img.patch_offset, q0, qb, H, Dh);
                        }
                    }
                } else {
                    dim3 grd(n_img, H);
                    vis_detail::vis_bidirectional_attn_kernel<32, 72><<<grd, 128, 0, stream>>>(
                        d_q_, d_k_, d_v_, d_attn_out_,
                        img.patch_offset, n_img, H, Dh, 1.0f);
                }
            }

            if (!gemm_bf16(d_attn_out_, lw.o_proj, d_norm_, N_p, D, D, err_out)) return false;

            vis_detail::vis_rmsnorm_residual_add_bf16_kernel<<<N_p, 256, 0, stream>>>(
                d_h_, d_norm_, lw.post_attention_layernorm, D, cfg_.rms_norm_eps);

            vis_detail::vis_rmsnorm_bf16_kernel<<<N_p, 256, 0, stream>>>(
                d_h_, lw.pre_feedforward_layernorm, d_norm_, D, cfg_.rms_norm_eps);

            if (!gemm_bf16(d_norm_, lw.gate_proj, d_mlp_gate_, N_p, FF, D, err_out) ||
                !gemm_bf16(d_norm_, lw.up_proj, d_mlp_up_, N_p, FF, D, err_out)) {
                return false;
            }

            {
                const int blocks = static_cast<int>((mlp_numel + 255) / 256);
                vis_detail::vis_geglu_pytorch_tanh_bf16_kernel<<<blocks, 256, 0, stream>>>(
                    d_mlp_gate_, d_mlp_up_, mlp_numel);
            }

            if (!gemm_bf16(d_mlp_gate_, lw.down_proj, d_norm_, N_p, D, FF, err_out)) return false;

            vis_detail::vis_rmsnorm_residual_add_bf16_kernel<<<N_p, 256, 0, stream>>>(
                d_h_, d_norm_, lw.post_feedforward_layernorm, D, cfg_.rms_norm_eps);
        }

        // 3. 3x3 spatial average pooling + sqrt(hidden_size) scaling + fused FP32 standardization per image
        const float root_hidden = std::sqrt(static_cast<float>(D));
        const __nv_bfloat16* std_b = (cfg_.standardize && weights_.std_bias != nullptr && weights_.std_scale != nullptr)
            ? weights_.std_bias : nullptr;
        const __nv_bfloat16* std_s = (std_b != nullptr) ? weights_.std_scale : nullptr;
        int vis_off = 0;
        for (const auto& img : pkt.images) {
            const int n_vis_img = (img.h_patches / K) * (img.w_patches / K);
            dim3 blk(256);
            dim3 grd((D + 255) / 256, n_vis_img);
            vis_detail::vis_avg_pool_2d_kernel<<<grd, blk, 0, stream>>>(
                d_h_, d_pooled_, std_b, std_s, img.patch_offset, vis_off,
                img.h_patches, img.w_patches, K, D, root_hidden);
            vis_off += n_vis_img;
        }

        // 4. Gemma4MultimodalEmbedder: scale-free RMSNorm + embedding_projection [2816, 1152]
        vis_detail::vis_rmsnorm_bf16_kernel<<<total_vis, 256, 0, stream>>>(
            d_pooled_, nullptr, d_pooled_norm_, D, cfg_.rms_norm_eps);

        if (!gemm_bf16(d_pooled_norm_, weights_.embed_proj, d_out_vis_emb,
                       total_vis, D_out, D, err_out)) {
            cleanup_events();
            return false;
        }

        if (timing_ok) {
            cudaEventRecord(ev_stop, stream);
            if (cudaEventSynchronize(ev_stop) == cudaSuccess) {
                float vis_ms = 0.0f;
                if (cudaEventElapsedTime(&vis_ms, ev_start, ev_stop) == cudaSuccess) {
                    std::fprintf(stderr, "[zako-gemma4] vision encode: %.3f ms (%d patches -> %d soft tokens)\n",
                                 vis_ms, N_p, total_vis);
                }
            }
        }
        cleanup_events();

        out_n_vis = total_vis;
        return vis_detail::check_cuda(cudaGetLastError(), __FILE__, __LINE__, err_out);
    }

    bool encode_audio(
        const AudioShmPacket& pkt,
        __nv_bfloat16* d_out_aud_emb,
        int& out_n_aud,
        cudaStream_t stream,
        std::string* err_out = nullptr)
    {
        out_n_aud = 0;
        if (!supports_audio()) {
            if (err_out) *err_out = "Gemma4 audio encoder not loaded";
            return false;
        }
        const int T = static_cast<int>(pkt.total_tokens);
        if (T <= 0) {
            return true;
        }
        if (static_cast<int>(pkt.frame_dim) != cfg_.audio_embed_dim) {
            if (err_out) *err_out = "audio packet frame_dim mismatch";
            return false;
        }
        if (!ensure_audio_scratch(T, err_out)) return false;
        if (!vis_detail::check_cublas(cublasSetStream(cublas_, stream), __FILE__, __LINE__, err_out)) {
            return false;
        }

        cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
        const bool timing_ok =
            (cudaEventCreate(&ev_start) == cudaSuccess) &&
            (cudaEventCreate(&ev_stop) == cudaSuccess);
        auto cleanup_events = [&]() {
            if (ev_start) cudaEventDestroy(ev_start);
            if (ev_stop)  cudaEventDestroy(ev_stop);
        };
        if (timing_ok) {
            cudaEventRecord(ev_start, stream);
        }

        const int D_aud = cfg_.audio_embed_dim;
        const int D_out = cfg_.proj_out_dim;
        if (!vis_detail::check_cuda(
                cudaMemcpyAsync(d_aud_in_, pkt.frames_bf16.data(),
                                static_cast<size_t>(T) * D_aud * sizeof(uint16_t),
                                cudaMemcpyHostToDevice, stream),
                __FILE__, __LINE__, err_out)) {
            cleanup_events();
            return false;
        }

        // Scale-free RMSNorm (eps=1e-6, FP32 -> BF16) + embed_audio projection [3840, 640]
        vis_detail::vis_rmsnorm_bf16_kernel<<<T, 256, 0, stream>>>(
            d_aud_in_, nullptr, d_aud_norm_, D_aud, cfg_.rms_norm_eps);

        if (!gemm_bf16(d_aud_norm_, weights_.embed_audio_proj, d_out_aud_emb,
                       T, D_out, D_aud, err_out)) {
            cleanup_events();
            return false;
        }

        if (timing_ok) {
            cudaEventRecord(ev_stop, stream);
            if (cudaEventSynchronize(ev_stop) == cudaSuccess) {
                float aud_ms = 0.0f;
                if (cudaEventElapsedTime(&aud_ms, ev_start, ev_stop) == cudaSuccess) {
                    std::fprintf(stderr, "[zako-gemma4] audio encode: %.3f ms (%d tokens)\n",
                                 aud_ms, T);
                }
            }
        }
        cleanup_events();

        out_n_aud = T;
        return vis_detail::check_cuda(cudaGetLastError(), __FILE__, __LINE__, err_out);
    }

    static void scatter_vision_embeddings(
        float* d_h,
        const __nv_bfloat16* d_vis_emb,
        const int32_t* d_tokens,
        int seq_len, int n_vis, int D_text,
        cudaStream_t stream,
        int image_token_id = 258880)
    {
        if (seq_len <= 0 || n_vis <= 0) return;
        scatter_vision_embeddings_kernel<<<seq_len, 256, 0, stream>>>(
            d_h, d_vis_emb, d_tokens, seq_len, n_vis, D_text, image_token_id);
    }

    static void scatter_vision_embeddings_bf16(
        __nv_bfloat16* d_h,
        const __nv_bfloat16* d_vis_emb,
        const int32_t* d_tokens,
        int seq_len, int n_vis, int D_text,
        cudaStream_t stream,
        int image_token_id = 258880)
    {
        if (seq_len <= 0 || n_vis <= 0) return;
        scatter_vision_embeddings_bf16_kernel<<<seq_len, 256, 0, stream>>>(
            d_h, d_vis_emb, d_tokens, seq_len, n_vis, D_text, image_token_id);
    }

private:
    bool gemm_bf16(
        const __nv_bfloat16* X, // [M, K] row-major
        const __nv_bfloat16* W, // [N, K] row-major
        __nv_bfloat16*       Y, // [M, N] row-major
        int M, int N, int K,
        std::string* err_out = nullptr)
    {
        const float alpha = 1.0f;
        const float beta  = 0.0f;
        return vis_detail::check_cublas(
            cublasGemmEx(
                cublas_,
                CUBLAS_OP_T, CUBLAS_OP_N,
                N, M, K,
                &alpha,
                W, CUDA_R_16BF, K,
                X, CUDA_R_16BF, K,
                &beta,
                Y, CUDA_R_16BF, N,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            __FILE__, __LINE__, err_out);
    }

    bool ensure_scratch(int N_p, int N_vis, std::string* err_out = nullptr) {
        if (N_p > cap_patches_) {
            free_patch_scratch();
            const size_t np  = static_cast<size_t>(N_p);
            const size_t d   = static_cast<size_t>(cfg_.hidden_size);
            const size_t ff  = static_cast<size_t>(cfg_.intermediate_size);
            const size_t pd  = static_cast<size_t>(cfg_.patch_dim);
            if (!vis_detail::check_cuda(cudaMalloc(&d_patches_,  np * pd * sizeof(__nv_bfloat16)), __FILE__, __LINE__, err_out) ||
                !vis_detail::check_cuda(cudaMalloc(&d_pos_row_,  np * sizeof(int32_t)),            __FILE__, __LINE__, err_out) ||
                !vis_detail::check_cuda(cudaMalloc(&d_pos_col_,  np * sizeof(int32_t)),            __FILE__, __LINE__, err_out) ||
                !vis_detail::check_cuda(cudaMalloc(&d_h_,        np * d  * sizeof(__nv_bfloat16)), __FILE__, __LINE__, err_out) ||
                !vis_detail::check_cuda(cudaMalloc(&d_norm_,     np * d  * sizeof(__nv_bfloat16)), __FILE__, __LINE__, err_out) ||
                !vis_detail::check_cuda(cudaMalloc(&d_q_,        np * d  * sizeof(__nv_bfloat16)), __FILE__, __LINE__, err_out) ||
                !vis_detail::check_cuda(cudaMalloc(&d_k_,        np * d  * sizeof(__nv_bfloat16)), __FILE__, __LINE__, err_out) ||
                !vis_detail::check_cuda(cudaMalloc(&d_v_,        np * d  * sizeof(__nv_bfloat16)), __FILE__, __LINE__, err_out) ||
                !vis_detail::check_cuda(cudaMalloc(&d_attn_out_, np * d  * sizeof(__nv_bfloat16)), __FILE__, __LINE__, err_out) ||
                !vis_detail::check_cuda(cudaMalloc(&d_mlp_gate_, np * ff * sizeof(__nv_bfloat16)), __FILE__, __LINE__, err_out) ||
                !vis_detail::check_cuda(cudaMalloc(&d_mlp_up_,   np * ff * sizeof(__nv_bfloat16)), __FILE__, __LINE__, err_out)) {
                free_patch_scratch();
                return false;
            }
            cap_patches_ = N_p;
        }
        if (N_vis > cap_vis_) {
            free_vis_scratch();
            const size_t nv = static_cast<size_t>(N_vis);
            const size_t d  = static_cast<size_t>(cfg_.hidden_size);
            if (!vis_detail::check_cuda(cudaMalloc(&d_pooled_,      nv * d * sizeof(__nv_bfloat16)), __FILE__, __LINE__, err_out) ||
                !vis_detail::check_cuda(cudaMalloc(&d_pooled_norm_, nv * d * sizeof(__nv_bfloat16)), __FILE__, __LINE__, err_out)) {
                free_vis_scratch();
                return false;
            }
            cap_vis_ = N_vis;
        }
        return true;
    }

    void free_patch_scratch() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_patches_); cf(d_pos_row_); cf(d_pos_col_);
        cf(d_h_); cf(d_norm_); cf(d_q_); cf(d_k_); cf(d_v_); cf(d_attn_out_);
        cf(d_mlp_gate_); cf(d_mlp_up_);
        cap_patches_ = 0;
    }

    void free_vis_scratch() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_pooled_); cf(d_pooled_norm_);
        cap_vis_ = 0;
    }

    bool encode_unified(
        const VisionShmPacket& pkt,
        __nv_bfloat16* d_out_vis_emb,
        int& out_n_vis,
        cudaStream_t stream,
        std::string* err_out = nullptr)
    {
        const int N_p   = pkt.total_patches();
        const int K     = cfg_.pooling_kernel_size;
        const int P     = cfg_.patch_size;
        const int D     = cfg_.hidden_size;
        const int D_in  = cfg_.patch_in_dim;
        const int D_out = cfg_.proj_out_dim;

        const int total_vis = pkt.total_soft_tokens(K);
        if (total_vis <= 0) {
            if (err_out) *err_out = "invalid pooled image token count";
            return false;
        }
        if (!ensure_unified_scratch(N_p, total_vis, err_out)) return false;
        if (!vis_detail::check_cublas(cublasSetStream(cublas_, stream), __FILE__, __LINE__, err_out)) {
            return false;
        }

        cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
        const bool timing_ok =
            (cudaEventCreate(&ev_start) == cudaSuccess) &&
            (cudaEventCreate(&ev_stop) == cudaSuccess);
        auto cleanup_events = [&]() {
            if (ev_start) cudaEventDestroy(ev_start);
            if (ev_stop)  cudaEventDestroy(ev_stop);
        };
        if (timing_ok) {
            cudaEventRecord(ev_start, stream);
        }

        // Upload raw [0, 1] patches [N_p, 768] (NO 2*(x-0.5) scaling for UCFG)
        if (!vis_detail::check_cuda(
                cudaMemcpyAsync(d_patches_, pkt.patches_bf16.data(),
                                static_cast<size_t>(N_p) * cfg_.patch_dim * sizeof(uint16_t),
                                cudaMemcpyHostToDevice, stream),
                __FILE__, __LINE__, err_out)) {
            cleanup_events();
            return false;
        }

        // 1. Merge 3x3 cells of 16x16x3 patches into [total_vis, 6912] + cell coords
        int vis_off = 0;
        for (const auto& img : pkt.images) {
            const int n_vis_img = (img.h_patches / K) * (img.w_patches / K);
            dim3 blk(256);
            dim3 grd((D_in + 255) / 256, n_vis_img);
            vis_detail::vis_unified_merge_3x3_kernel<<<grd, blk, 0, stream>>>(
                d_patches_, d_u_merged_, d_u_cell_row_, d_u_cell_col_,
                img.patch_offset, vis_off,
                img.h_patches, img.w_patches, P, K, cfg_.patch_dim, D_in);
            vis_off += n_vis_img;
        }

        // 2. h = LayerNorm(x [N, 6912], patch_ln1.w, patch_ln1.b, eps=1e-5)
        vis_detail::vis_layernorm_bf16_kernel<<<total_vis, 256, 0, stream>>>(
            d_u_merged_, weights_.u_patch_ln1_w, weights_.u_patch_ln1_b,
            d_u_merged_norm_, D_in, cfg_.ln_eps);

        // 3. h = h @ patch_dense.weight^T + patch_dense.bias -> [N, 3840]
        if (!gemm_bf16(d_u_merged_norm_, weights_.u_patch_dense_w, d_pooled_,
                       total_vis, D, D_in, err_out)) {
            cleanup_events();
            return false;
        }
        {
            dim3 blk(256);
            dim3 grd((D + 255) / 256, total_vis);
            vis_detail::vis_add_bias_bf16_kernel<<<grd, blk, 0, stream>>>(
                d_pooled_, weights_.u_patch_dense_b, total_vis, D);
        }

        // 4. h = LayerNorm(h, patch_ln2.w, patch_ln2.b, eps=1e-5)
        vis_detail::vis_layernorm_bf16_kernel<<<total_vis, 256, 0, stream>>>(
            d_pooled_, weights_.u_patch_ln2_w, weights_.u_patch_ln2_b,
            d_pooled_norm_, D, cfg_.ln_eps);

        // 5. h += pos_embedding[cx, 0, :] + pos_embedding[cy, 1, :]
        {
            dim3 blk(256);
            dim3 grd((D + 255) / 256, total_vis);
            vis_detail::vis_unified_add_pos_embed_kernel<<<grd, blk, 0, stream>>>(
                d_pooled_norm_, weights_.u_pos_embedding,
                d_u_cell_row_, d_u_cell_col_,
                total_vis, D, cfg_.position_embedding_size);
        }

        // 6. h = LayerNorm(h, pos_norm.w, pos_norm.b, eps=1e-5)
        vis_detail::vis_layernorm_bf16_kernel<<<total_vis, 256, 0, stream>>>(
            d_pooled_norm_, weights_.u_pos_norm_w, weights_.u_pos_norm_b,
            d_pooled_, D, cfg_.ln_eps);

        // 7. Scale-free RMSNorm (eps=1e-6, FP32 -> BF16) + embed_vision.embedding_projection^T
        vis_detail::vis_rmsnorm_bf16_kernel<<<total_vis, 256, 0, stream>>>(
            d_pooled_, nullptr, d_pooled_norm_, D, cfg_.rms_norm_eps);

        if (!gemm_bf16(d_pooled_norm_, weights_.embed_proj, d_out_vis_emb,
                       total_vis, D_out, D, err_out)) {
            cleanup_events();
            return false;
        }

        if (timing_ok) {
            cudaEventRecord(ev_stop, stream);
            if (cudaEventSynchronize(ev_stop) == cudaSuccess) {
                float vis_ms = 0.0f;
                if (cudaEventElapsedTime(&vis_ms, ev_start, ev_stop) == cudaSuccess) {
                    std::fprintf(stderr, "[zako-gemma4] unified vision encode: %.3f ms (%d patches -> %d soft tokens)\n",
                                 vis_ms, N_p, total_vis);
                }
            }
        }
        cleanup_events();

        out_n_vis = total_vis;
        return vis_detail::check_cuda(cudaGetLastError(), __FILE__, __LINE__, err_out);
    }

    bool ensure_unified_scratch(int N_p, int N_vis, std::string* err_out = nullptr) {
        if (N_p > cap_patches_) {
            if (d_patches_) { cudaFree(d_patches_); d_patches_ = nullptr; }
            const size_t np = static_cast<size_t>(N_p);
            const size_t pd = static_cast<size_t>(cfg_.patch_dim);
            if (!vis_detail::check_cuda(cudaMalloc(&d_patches_, np * pd * sizeof(__nv_bfloat16)), __FILE__, __LINE__, err_out)) {
                cap_patches_ = 0;
                return false;
            }
            cap_patches_ = N_p;
        }
        if (N_vis > cap_vis_) {
            free_vis_scratch();
            free_unified_scratch();
            const size_t nv   = static_cast<size_t>(N_vis);
            const size_t d    = static_cast<size_t>(cfg_.hidden_size);
            const size_t d_in = static_cast<size_t>(cfg_.patch_in_dim);
            if (!vis_detail::check_cuda(cudaMalloc(&d_pooled_,        nv * d    * sizeof(__nv_bfloat16)), __FILE__, __LINE__, err_out) ||
                !vis_detail::check_cuda(cudaMalloc(&d_pooled_norm_,   nv * d    * sizeof(__nv_bfloat16)), __FILE__, __LINE__, err_out) ||
                !vis_detail::check_cuda(cudaMalloc(&d_u_merged_,      nv * d_in * sizeof(__nv_bfloat16)), __FILE__, __LINE__, err_out) ||
                !vis_detail::check_cuda(cudaMalloc(&d_u_merged_norm_, nv * d_in * sizeof(__nv_bfloat16)), __FILE__, __LINE__, err_out) ||
                !vis_detail::check_cuda(cudaMalloc(&d_u_cell_row_,    nv * sizeof(int32_t)),              __FILE__, __LINE__, err_out) ||
                !vis_detail::check_cuda(cudaMalloc(&d_u_cell_col_,    nv * sizeof(int32_t)),              __FILE__, __LINE__, err_out)) {
                free_vis_scratch();
                free_unified_scratch();
                return false;
            }
            cap_vis_ = N_vis;
        }
        return true;
    }

    bool ensure_audio_scratch(int T, std::string* err_out = nullptr) {
        if (T > cap_aud_) {
            free_audio_scratch();
            const size_t t = static_cast<size_t>(T);
            const size_t d = static_cast<size_t>(cfg_.audio_embed_dim);
            if (!vis_detail::check_cuda(cudaMalloc(&d_aud_in_,   t * d * sizeof(__nv_bfloat16)), __FILE__, __LINE__, err_out) ||
                !vis_detail::check_cuda(cudaMalloc(&d_aud_norm_, t * d * sizeof(__nv_bfloat16)), __FILE__, __LINE__, err_out)) {
                free_audio_scratch();
                return false;
            }
            cap_aud_ = T;
        }
        return true;
    }

    void free_unified_scratch() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_u_merged_); cf(d_u_merged_norm_);
        cf(d_u_cell_row_); cf(d_u_cell_col_);
    }

    void free_audio_scratch() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_aud_in_); cf(d_aud_norm_);
        cap_aud_ = 0;
    }

    void free_scratch() {
        free_patch_scratch();
        free_vis_scratch();
        free_unified_scratch();
        free_audio_scratch();
    }

    Gemma4VisionConfig  cfg_{};
    Gemma4VisionWeights weights_{};
    cublasHandle_t      cublas_ = nullptr;
    bool                loaded_ = false;

    int            cap_patches_     = 0;
    int            cap_vis_         = 0;
    int            cap_aud_         = 0;
    __nv_bfloat16* d_patches_       = nullptr;
    int32_t*       d_pos_row_       = nullptr;
    int32_t*       d_pos_col_       = nullptr;
    __nv_bfloat16* d_h_             = nullptr;
    __nv_bfloat16* d_norm_          = nullptr;
    __nv_bfloat16* d_q_             = nullptr;
    __nv_bfloat16* d_k_             = nullptr;
    __nv_bfloat16* d_v_             = nullptr;
    __nv_bfloat16* d_attn_out_      = nullptr;
    __nv_bfloat16* d_mlp_gate_      = nullptr;
    __nv_bfloat16* d_mlp_up_        = nullptr;
    __nv_bfloat16* d_pooled_        = nullptr;
    __nv_bfloat16* d_pooled_norm_   = nullptr;
    __nv_bfloat16* d_u_merged_      = nullptr;
    __nv_bfloat16* d_u_merged_norm_ = nullptr;
    int32_t*       d_u_cell_row_    = nullptr;
    int32_t*       d_u_cell_col_    = nullptr;
    __nv_bfloat16* d_aud_in_        = nullptr;
    __nv_bfloat16* d_aud_norm_      = nullptr;
};

#endif // __CUDACC__

} // namespace gemma4
