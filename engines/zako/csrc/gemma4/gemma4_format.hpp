#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace gemma4 {

static constexpr char G4FP4_MAGIC[8]   = {'G', '4', 'F', 'P', '4', 'V', '1', '\0'};
static constexpr char G4AS_MAGIC[8]    = {'G', '4', 'A', 'S', 'V', '1', '\0', '\0'};
static constexpr char ZKG4FP4_MAGIC[8] = {'Z', 'K', 'G', '4', 'F', 'P', '4', '1'};
static constexpr char ZKG4AS_MAGIC[8]  = {'Z', 'K', 'G', '4', 'A', 'S', '0', '1'};
static constexpr char ZKGLFP4_MAGIC[8] = {'Z', 'K', 'G', 'L', 'F', 'P', '4', '1'};
static constexpr char ZKGLAS_MAGIC[8]  = {'Z', 'K', 'G', 'L', 'A', 'S', '0', '1'};
static constexpr char ZKGLVIS_MAGIC[8] = {'Z', 'K', 'G', 'L', 'V', 'I', 'S', '1'};
static constexpr uint32_t G4FP4_VERSION = 1;
static constexpr uint64_t G4_TENSOR_ALIGN = 64;

enum class G4DType : uint32_t {
    F32     = 0,
    F16     = 1,
    BF16    = 2,
    F8_E4M3 = 3,
    U8      = 4,  // Packed NVFP4 (E2M1x2 per byte) or raw uint8
    I8      = 5,
    I32     = 6,
    I64     = 7,
};

inline const char* g4_dtype_name(uint32_t dtype) {
    switch (static_cast<G4DType>(dtype)) {
        case G4DType::F32:     return "F32";
        case G4DType::F16:     return "F16";
        case G4DType::BF16:    return "BF16";
        case G4DType::F8_E4M3: return "F8_E4M3";
        case G4DType::U8:      return "U8";
        case G4DType::I8:      return "I8";
        case G4DType::I32:     return "I32";
        case G4DType::I64:     return "I64";
        default:               return "UNKNOWN";
    }
}

#pragma pack(push, 1)
struct G4FileHeader {
    char     magic[8];    // "G4FP4V1\0" (or "G4ASV1\0\0" for assistant checkpoints)
    uint32_t version;     // 1
    uint32_t n_tensors;   // number of G4TensorEntry records following header
    uint64_t data_start;  // 64B-aligned byte offset where tensor payload begins
    uint64_t total_size;  // total file size in bytes
};

struct G4TensorEntry {
    char     name[128];   // NUL-terminated tensor name
    uint64_t offset;      // byte offset relative to data_start (64B aligned)
    uint64_t nbytes;      // byte size of tensor payload
    uint32_t dtype;       // G4DType
    uint32_t ndim;        // 0..4
    int64_t  shape[4];    // dimensions (unused dims = 0 or 1)
};
#pragma pack(pop)

static_assert(sizeof(G4FileHeader) == 32, "G4FileHeader must be 32 bytes");
static_assert(sizeof(G4TensorEntry) == 184, "G4TensorEntry must be 184 bytes");

struct G4TensorView {
    const void*   data       = nullptr;
    uint64_t      abs_offset = 0; // absolute byte offset in file
    uint64_t      rel_offset = 0; // byte offset relative to header.data_start
    uint64_t      nbytes     = 0;
    uint32_t      dtype      = 0;
    uint32_t      ndim       = 0;
    int64_t       shape[4]   = {0, 0, 0, 0};

    bool valid() const { return data != nullptr; }
    int64_t numel() const {
        if (ndim == 0) return nbytes > 0 ? 1 : 0;
        int64_t n = 1;
        for (uint32_t i = 0; i < ndim && i < 4; ++i) n *= shape[i];
        return n;
    }
};

class G4MmapFile {
public:
    G4MmapFile() = default;
    ~G4MmapFile() { close_file(); }

    G4MmapFile(const G4MmapFile&) = delete;
    G4MmapFile& operator=(const G4MmapFile&) = delete;

    G4MmapFile(G4MmapFile&& other) noexcept { *this = std::move(other); }
    G4MmapFile& operator=(G4MmapFile&& other) noexcept {
        if (this != &other) {
            close_file();
            fd_         = other.fd_;
            base_       = other.base_;
            file_size_  = other.file_size_;
            header_     = other.header_;
            entries_    = std::move(other.entries_);
            index_      = std::move(other.index_);
            path_       = std::move(other.path_);
            other.fd_   = -1;
            other.base_ = nullptr;
            other.file_size_ = 0;
        }
        return *this;
    }

    bool open_file(const std::string& path, std::string* err_out = nullptr) {
        close_file();
        path_ = path;

        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            if (err_out) *err_out = "Failed to open file: " + path;
            return false;
        }

        struct stat st {};
        if (::fstat(fd_, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(G4FileHeader))) {
            if (err_out) *err_out = "File too small or fstat failed: " + path;
            close_file();
            return false;
        }
        file_size_ = static_cast<uint64_t>(st.st_size);

        void* ptr = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (ptr == MAP_FAILED) {
            if (err_out) *err_out = "mmap failed for: " + path;
            close_file();
            return false;
        }
        base_ = static_cast<const uint8_t*>(ptr);

        std::memcpy(&header_, base_, sizeof(G4FileHeader));
        bool magic_ok = (std::memcmp(header_.magic, G4FP4_MAGIC, 8) == 0) ||
                        (std::memcmp(header_.magic, G4AS_MAGIC, 8) == 0) ||
                        (std::memcmp(header_.magic, ZKG4FP4_MAGIC, 8) == 0) ||
                        (std::memcmp(header_.magic, ZKG4AS_MAGIC, 8) == 0) ||
                        (std::memcmp(header_.magic, ZKGLFP4_MAGIC, 8) == 0) ||
                        (std::memcmp(header_.magic, ZKGLAS_MAGIC, 8) == 0) ||
                        (std::memcmp(header_.magic, ZKGLVIS_MAGIC, 8) == 0);
        if (!magic_ok) {
            if (err_out) *err_out = "Invalid G4FP4/G4AS magic in: " + path;
            close_file();
            return false;
        }
        if (header_.version != G4FP4_VERSION) {
            if (err_out) *err_out = "Unsupported G4FP4 version " + std::to_string(header_.version);
            close_file();
            return false;
        }

        const uint64_t table_end = sizeof(G4FileHeader) +
                                   static_cast<uint64_t>(header_.n_tensors) * sizeof(G4TensorEntry);
        if (header_.data_start < table_end || header_.data_start > file_size_) {
            if (err_out) *err_out = "Corrupt data_start in header: " + path;
            close_file();
            return false;
        }
        if ((header_.data_start % G4_TENSOR_ALIGN) != 0) {
            if (err_out) *err_out = "Header data_start is not 64B-aligned: " + path;
            close_file();
            return false;
        }
        if (header_.total_size != 0 && header_.total_size > file_size_) {
            if (err_out) *err_out = "Truncated file (total_size > actual size): " + path;
            close_file();
            return false;
        }

        entries_.resize(header_.n_tensors);
        index_.reserve(header_.n_tensors * 2);

        const uint8_t* ent_ptr = base_ + sizeof(G4FileHeader);
        offsets_are_absolute_ = false;
        for (uint32_t i = 0; i < header_.n_tensors; ++i) {
            std::memcpy(&entries_[i], ent_ptr + i * sizeof(G4TensorEntry), sizeof(G4TensorEntry));
            if (i == 0 && entries_[0].offset >= header_.data_start) {
                offsets_are_absolute_ = true;
            }
            // Guarantee NUL termination
            char name_buf[129];
            std::memcpy(name_buf, entries_[i].name, 128);
            name_buf[128] = '\0';

            uint64_t abs_off = offsets_are_absolute_
                ? entries_[i].offset
                : (header_.data_start + entries_[i].offset);
            if (abs_off > file_size_ || entries_[i].nbytes > file_size_ - abs_off) {
                if (err_out) *err_out = std::string("Tensor out of bounds: ") + name_buf;
                close_file();
                return false;
            }
            index_[std::string(name_buf)] = i;
        }
        return true;
    }

    void close_file() {
        if (base_ != nullptr) {
            ::munmap(const_cast<uint8_t*>(base_), file_size_);
            base_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        file_size_ = 0;
        entries_.clear();
        index_.clear();
    }

    bool is_open() const { return base_ != nullptr; }
    int  fd() const { return fd_; }
    const G4FileHeader& header() const { return header_; }
    const std::string& path() const { return path_; }
    uint64_t file_size() const { return file_size_; }
    uint64_t payload_size() const {
        uint64_t end = (header_.total_size != 0 && header_.total_size <= file_size_) ? header_.total_size : file_size_;
        return (end > header_.data_start) ? (end - header_.data_start) : 0;
    }
    const std::vector<G4TensorEntry>& entries() const { return entries_; }

    bool has(const std::string& name) const {
        return index_.find(name) != index_.end();
    }

    G4TensorView find(const std::string& name) const {
        auto it = index_.find(name);
        if (it == index_.end()) return G4TensorView{};
        const G4TensorEntry& e = entries_[it->second];
        G4TensorView v;
        uint64_t abs_off = offsets_are_absolute_ ? e.offset : (header_.data_start + e.offset);
        v.data       = base_ + abs_off;
        v.abs_offset = abs_off;
        v.rel_offset = (abs_off >= header_.data_start) ? (abs_off - header_.data_start) : 0;
        v.nbytes     = e.nbytes;
        v.dtype      = e.dtype;
        v.ndim       = e.ndim;
        for (int i = 0; i < 4; ++i) v.shape[i] = e.shape[i];
        return v;
    }

    // Flexible lookup supporting both full HF prefix ("model.language_model.layers.0....")
    // and stripped prefix ("layers.0...." or "language_model.layers.0....").
    G4TensorView find_flex(const std::string& suffix) const {
        G4TensorView v = find(suffix);
        if (v.valid()) return v;
        v = find("model.language_model." + suffix);
        if (v.valid()) return v;
        v = find("language_model." + suffix);
        if (v.valid()) return v;
        v = find("model." + suffix);
        return v;
    }

private:
    int                                       fd_                   = -1;
    const uint8_t*                            base_                 = nullptr;
    uint64_t                                  file_size_            = 0;
    bool                                      offsets_are_absolute_ = false;
    G4FileHeader                              header_{};
    std::vector<G4TensorEntry>             entries_;
    std::unordered_map<std::string, uint32_t> index_;
    std::string                            path_;
};

// Default architecture constants for Gemma-4-26B-A4B-IT-NVFP4
struct Gemma4Config {
    int   vocab_size              = 262144;
    int   hidden_size             = 2816;
    int   num_hidden_layers       = 30;
    int   num_attention_heads     = 16;
    int   num_key_value_heads     = 8;     // sliding layers
    int   num_global_kv_heads     = 2;     // full/global layers (K==V)
    int   head_dim                = 256;   // sliding head_dim
    int   global_head_dim         = 512;   // global head_dim
    int   sliding_window          = 1024;
    int   intermediate_size       = 2112;  // shared MLP
    int   moe_intermediate_size   = 704;   // per-expert MLP
    int   num_experts             = 128;
    int   top_k_experts           = 8;
    float rms_norm_eps            = 1e-6f;
    float sliding_rope_theta      = 10000.0f;
    float global_rope_theta       = 1000000.0f;
    float global_partial_rotary   = 0.25f; // proportional-RoPE 0.25
    float final_logit_softcapping = 30.0f;
    int   bos_token_id            = 2;
    int   eos_token_id            = 1;
    int   eot_token_id            = 106;   // <turn|>

    bool is_global_layer(int layer_idx) const {
        return ((layer_idx % 6) == 5);
    }
};

} // namespace gemma4
