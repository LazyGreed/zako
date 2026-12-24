#pragma once

#include <cerrno>
#include <cstddef>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <poll.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <sys/un.h>
#include <unistd.h>

namespace zako_ipc {

constexpr uint8_t  ZKIP_MAGIC[4]     = {'Z', 'K', 'I', 'P'};
constexpr uint32_t ZKIP_MAGIC_LE     = 0x50494B5Au;
constexpr uint16_t ZKIP_VERSION      = 1u;
constexpr size_t   ZKIP_HEADER_LEN   = 24u;
constexpr uint32_t ZKIP_MAX_PAYLOAD  = 16u * 1024u * 1024u;
constexpr size_t   ADD_HEADER_LEN    = 64u;
constexpr size_t   READY_PAYLOAD_LEN = 12u;
constexpr size_t   DONE_PAYLOAD_LEN  = 32u;
constexpr size_t   DONE_PAYLOAD_LEN_EXT  = 36u;
constexpr size_t   KV_DELTA_HDR_LEN  = 12u;

// Header flags
constexpr uint32_t FLAG_CANCELLED   = 1u << 0;
constexpr uint32_t FLAG_HAS_VIS_SHM = 1u << 1;
constexpr uint32_t FLAG_HAS_GRAMMAR = 1u << 2;
constexpr uint32_t FLAG_IN_THINK    = 1u << 3;
constexpr uint32_t FLAG_LOGPROBS    = 1u << 4;
constexpr uint32_t FLAG_DISABLE_LORA = 1u << 5;
constexpr uint8_t  MAX_TOP_LOGPROBS = 20u;

// Opcodes (u16)
enum class Opcode : uint16_t {
    // Worker -> Engine
    ADD      = 0x01,
    CANCEL   = 0x02,
    PING     = 0x03,
    QUIT     = 0x04,
    PARK     = 0x05,
    RESUME   = 0x06,
    // Engine -> Worker
    READY    = 0x81,
    TOK      = 0x82,
    DONE     = 0x83,
    ERR      = 0x84,
    PONG     = 0x85,
    KV_DELTA = 0x86,
    PARKED   = 0x87,
    RESUMED  = 0x88,
};

inline bool is_valid_opcode(uint16_t op) {
    switch (static_cast<Opcode>(op)) {
        case Opcode::ADD:
        case Opcode::CANCEL:
        case Opcode::PING:
        case Opcode::QUIT:
        case Opcode::PARK:
        case Opcode::RESUME:
        case Opcode::READY:
        case Opcode::TOK:
        case Opcode::DONE:
        case Opcode::ERR:
        case Opcode::PONG:
        case Opcode::KV_DELTA:
        case Opcode::PARKED:
        case Opcode::RESUMED:
            return true;
        default:
            return false;
    }
}

// 24-byte LE fixed header
struct ZkipHeader {
    uint8_t  magic[4];
    uint16_t version;
    uint16_t msg_type;
    uint64_t req_id;
    uint32_t payload_len;
    uint32_t flags;
};

static_assert(sizeof(ZkipHeader) == 24, "ZkipHeader must be 24 bytes");
static_assert(offsetof(ZkipHeader, magic)       == 0,  "magic offset");
static_assert(offsetof(ZkipHeader, version)     == 4,  "version offset");
static_assert(offsetof(ZkipHeader, msg_type)    == 6,  "msg_type offset");
static_assert(offsetof(ZkipHeader, req_id)      == 8,  "req_id offset");
static_assert(offsetof(ZkipHeader, payload_len) == 16, "payload_len offset");
static_assert(offsetof(ZkipHeader, flags)       == 20, "flags offset");

// 64-byte LE fixed ADD payload header.
// Explicit _pad0 at offset 36..40 aligns seed on 8-byte boundary matching Rust #[repr(C)].
struct AddHeader {
    uint32_t max_new;
    float    temperature;
    float    think_temperature;
    float    top_p;
    float    min_p;
    uint32_t top_k;
    float    presence_penalty;
    float    frequency_penalty;
    float    repetition_penalty;
    uint32_t _pad0;
    uint64_t seed;
    uint32_t think_budget;
    uint16_t n_stops;
    uint8_t  grammar_mode;
    uint8_t  mode_id;
    uint32_t n_prompt;
    uint16_t vis_shm_len;
    uint16_t schema_keys_len;
};

static_assert(sizeof(AddHeader) == 64, "AddHeader must be 64 bytes");
static_assert(offsetof(AddHeader, _pad0)           == 36, "_pad0 offset");
static_assert(offsetof(AddHeader, seed)            == 40, "seed offset");
static_assert(offsetof(AddHeader, think_budget)    == 48, "think_budget offset");
static_assert(offsetof(AddHeader, n_stops)         == 52, "n_stops offset");
static_assert(offsetof(AddHeader, grammar_mode)    == 54, "grammar_mode offset");
static_assert(offsetof(AddHeader, mode_id)         == 55, "mode_id offset");
static_assert(offsetof(AddHeader, n_prompt)        == 56, "n_prompt offset");
static_assert(offsetof(AddHeader, vis_shm_len)     == 60, "vis_shm_len offset");
static_assert(offsetof(AddHeader, schema_keys_len) == 62, "schema_keys_len offset");

// Safe numeric sanitizers for wire-decoded sampling / budget fields
inline float sanitize_f32(float v, float fallback, float lo, float hi) {
    if (!std::isfinite(v)) return fallback;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

inline int clamp_u32_to_i32(uint32_t v) {
    return (v > static_cast<uint32_t>(INT_MAX)) ? INT_MAX : static_cast<int>(v);
}

// Little-endian wire helpers
inline void put_le16(uint8_t* dst, uint16_t v) {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

inline void put_le32(uint8_t* dst, uint32_t v) {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void put_le64(uint8_t* dst, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        dst[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
    }
}

inline void put_f32_le(uint8_t* dst, float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    put_le32(dst, bits);
}

inline uint16_t get_le16(const uint8_t* src) {
    return static_cast<uint16_t>(src[0]) | (static_cast<uint16_t>(src[1]) << 8);
}

inline uint32_t get_le32(const uint8_t* src) {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) |
           (static_cast<uint32_t>(src[3]) << 24);
}

inline uint64_t get_le64(const uint8_t* src) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(src[i]) << (i * 8);
    }
    return v;
}

inline float get_f32_le(const uint8_t* src) {
    uint32_t bits = get_le32(src);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline void encode_header(const ZkipHeader& h, uint8_t out[ZKIP_HEADER_LEN]) {
    std::memcpy(out, h.magic, 4);
    put_le16(out + 4, h.version);
    put_le16(out + 6, h.msg_type);
    put_le64(out + 8, h.req_id);
    put_le32(out + 16, h.payload_len);
    put_le32(out + 20, h.flags);
}

inline bool decode_header(const uint8_t in[ZKIP_HEADER_LEN], ZkipHeader& h) {
    if (std::memcmp(in, ZKIP_MAGIC, 4) != 0) return false;
    std::memcpy(h.magic, in, 4);
    h.version     = get_le16(in + 4);
    h.msg_type    = get_le16(in + 6);
    h.req_id      = get_le64(in + 8);
    h.payload_len = get_le32(in + 16);
    h.flags       = get_le32(in + 20);
    if (h.version != ZKIP_VERSION) return false;
    if (!is_valid_opcode(h.msg_type)) return false;
    if (h.payload_len > ZKIP_MAX_PAYLOAD) return false;
    return true;
}

inline void encode_add_header(const AddHeader& h, uint8_t out[ADD_HEADER_LEN]) {
    put_le32(out + 0,  h.max_new);
    put_f32_le(out + 4,  h.temperature);
    put_f32_le(out + 8,  h.think_temperature);
    put_f32_le(out + 12, h.top_p);
    put_f32_le(out + 16, h.min_p);
    put_le32(out + 20, h.top_k);
    put_f32_le(out + 24, h.presence_penalty);
    put_f32_le(out + 28, h.frequency_penalty);
    put_f32_le(out + 32, h.repetition_penalty);
    put_le32(out + 36, 0u);
    put_le64(out + 40, h.seed);
    put_le32(out + 48, h.think_budget);
    put_le16(out + 52, h.n_stops);
    out[54] = h.grammar_mode;
    out[55] = h.mode_id;
    put_le32(out + 56, h.n_prompt);
    put_le16(out + 60, h.vis_shm_len);
    put_le16(out + 62, h.schema_keys_len);
}

inline void decode_add_header(const uint8_t in[ADD_HEADER_LEN], AddHeader& h) {
    h.max_new            = get_le32(in + 0);
    h.temperature        = get_f32_le(in + 4);
    h.think_temperature  = get_f32_le(in + 8);
    h.top_p              = get_f32_le(in + 12);
    h.min_p              = get_f32_le(in + 16);
    h.top_k              = get_le32(in + 20);
    h.presence_penalty   = get_f32_le(in + 24);
    h.frequency_penalty  = get_f32_le(in + 28);
    h.repetition_penalty = get_f32_le(in + 32);
    h._pad0              = get_le32(in + 36);
    h.seed               = get_le64(in + 40);
    h.think_budget       = get_le32(in + 48);
    h.n_stops            = get_le16(in + 52);
    h.grammar_mode       = in[54];
    h.mode_id            = in[55];
    h.n_prompt           = get_le32(in + 56);
    h.vis_shm_len        = get_le16(in + 60);
    h.schema_keys_len    = get_le16(in + 62);
}

// Typed domain payloads
struct ZkipAddReq {
    AddHeader             hdr{};
    std::vector<uint32_t> stop_ids;
    std::vector<uint32_t> prompt_ids;
    std::string           vis_shm;
    std::string           schema_keys;
};

struct ZkipReady {
    uint32_t max_slots  = 0;
    uint32_t max_ctx    = 0;
    uint32_t caps_flags = 0;
};

struct ZkipDone {
    uint32_t completion_tokens = 0;
    uint32_t cached_tokens     = 0;
    float    prefill_tps       = 0.0f;
    float    decode_tps        = 0.0f;
    float    avg_accept        = 0.0f;
    uint64_t prefix_hit_ns     = 0;
    float    vram_mib          = 0.0f;
    uint32_t think_loop_cuts   = 0;
};

struct ZkipKvDelta {
    bool                  clear = false;
    std::vector<uint64_t> inserted;
    std::vector<uint64_t> evicted;
};

struct ZkipErr {
    uint16_t    code = 0;
    std::string message;
};

// Payload codecs
inline bool encode_add_payload(const ZkipAddReq& req, std::vector<uint8_t>& out) {
    if (req.stop_ids.size() > 0xFFFFu || req.vis_shm.size() > 0xFFFFu ||
        req.schema_keys.size() > 0xFFFFu || req.prompt_ids.size() > 0xFFFFFFFFu) {
        return false;
    }
    const uint64_t total = static_cast<uint64_t>(ADD_HEADER_LEN) +
                           static_cast<uint64_t>(req.stop_ids.size()) * 4u +
                           static_cast<uint64_t>(req.prompt_ids.size()) * 4u +
                           static_cast<uint64_t>(req.vis_shm.size()) +
                           static_cast<uint64_t>(req.schema_keys.size());
    if (total > ZKIP_MAX_PAYLOAD) return false;

    AddHeader hdr = req.hdr;
    hdr._pad0           = 0;
    hdr.n_stops         = static_cast<uint16_t>(req.stop_ids.size());
    hdr.n_prompt        = static_cast<uint32_t>(req.prompt_ids.size());
    hdr.vis_shm_len     = static_cast<uint16_t>(req.vis_shm.size());
    hdr.schema_keys_len = static_cast<uint16_t>(req.schema_keys.size());

    out.resize(static_cast<size_t>(total));
    encode_add_header(hdr, out.data());
    size_t off = ADD_HEADER_LEN;
    for (uint32_t s : req.stop_ids) {
        put_le32(out.data() + off, s);
        off += 4;
    }
    for (uint32_t p : req.prompt_ids) {
        put_le32(out.data() + off, p);
        off += 4;
    }
    if (!req.vis_shm.empty()) {
        std::memcpy(out.data() + off, req.vis_shm.data(), req.vis_shm.size());
        off += req.vis_shm.size();
    }
    if (!req.schema_keys.empty()) {
        std::memcpy(out.data() + off, req.schema_keys.data(), req.schema_keys.size());
        off += req.schema_keys.size();
    }
    return true;
}

inline bool decode_add_payload(const uint8_t* data, size_t len, ZkipAddReq& req) {
    if (len < ADD_HEADER_LEN) return false;
    decode_add_header(data, req.hdr);
    const uint64_t stops_bytes  = static_cast<uint64_t>(req.hdr.n_stops) * 4u;
    const uint64_t prompt_bytes = static_cast<uint64_t>(req.hdr.n_prompt) * 4u;
    const uint64_t total        = static_cast<uint64_t>(ADD_HEADER_LEN) + stops_bytes +
                                  prompt_bytes + req.hdr.vis_shm_len + req.hdr.schema_keys_len;
    if (total != len) return false;

    size_t off = ADD_HEADER_LEN;
    req.stop_ids.resize(req.hdr.n_stops);
    for (uint16_t i = 0; i < req.hdr.n_stops; ++i) {
        req.stop_ids[i] = get_le32(data + off);
        off += 4;
    }
    req.prompt_ids.resize(req.hdr.n_prompt);
    for (uint32_t i = 0; i < req.hdr.n_prompt; ++i) {
        req.prompt_ids[i] = get_le32(data + off);
        off += 4;
    }
    req.vis_shm.assign(reinterpret_cast<const char*>(data + off), req.hdr.vis_shm_len);
    off += req.hdr.vis_shm_len;
    req.schema_keys.assign(reinterpret_cast<const char*>(data + off), req.hdr.schema_keys_len);
    return true;
}

inline bool decode_ready_payload(const uint8_t* data, size_t len, ZkipReady& out) {
    if (len != READY_PAYLOAD_LEN) return false;
    out.max_slots  = get_le32(data + 0);
    out.max_ctx    = get_le32(data + 4);
    out.caps_flags = get_le32(data + 8);
    return true;
}

inline bool decode_tok_payload(const uint8_t* data, size_t len, std::vector<uint32_t>& out) {
    if (len < 4) return false;
    const uint16_t count = get_le16(data);
    if (len != 4u + static_cast<size_t>(count) * 4u) return false;
    out.resize(count);
    for (uint16_t i = 0; i < count; ++i) {
        out[i] = get_le32(data + 4u + static_cast<size_t>(i) * 4u);
    }
    return true;
}

inline bool decode_done_payload(const uint8_t* data, size_t len, ZkipDone& out) {
    if (len != DONE_PAYLOAD_LEN && len != DONE_PAYLOAD_LEN_EXT) return false;
    out.completion_tokens = get_le32(data + 0);
    out.cached_tokens     = get_le32(data + 4);
    out.prefill_tps       = get_f32_le(data + 8);
    out.decode_tps        = get_f32_le(data + 12);
    out.avg_accept        = get_f32_le(data + 16);
    out.prefix_hit_ns     = get_le64(data + 20);
    out.vram_mib          = get_f32_le(data + 28);
    out.think_loop_cuts   = (len == DONE_PAYLOAD_LEN_EXT) ? get_le32(data + 32) : 0u;
    return true;
}

inline bool decode_err_payload(const uint8_t* data, size_t len, ZkipErr& out) {
    if (len < 2) return false;
    out.code = get_le16(data);
    out.message.assign(reinterpret_cast<const char*>(data + 2), len - 2);
    return true;
}

inline bool decode_kv_delta_payload(const uint8_t* data, size_t len, ZkipKvDelta& out) {
    if (len < KV_DELTA_HDR_LEN) return false;
    out.clear              = data[0] != 0;
    const uint32_t n_ins   = get_le32(data + 4);
    const uint32_t n_evict = get_le32(data + 8);
    const uint64_t total   = static_cast<uint64_t>(KV_DELTA_HDR_LEN) +
                             (static_cast<uint64_t>(n_ins) + static_cast<uint64_t>(n_evict)) * 8u;
    if (total != len) return false;

    size_t off = KV_DELTA_HDR_LEN;
    out.inserted.resize(n_ins);
    for (uint32_t i = 0; i < n_ins; ++i) {
        out.inserted[i] = get_le64(data + off);
        off += 8;
    }
    out.evicted.resize(n_evict);
    for (uint32_t i = 0; i < n_evict; ++i) {
        out.evicted[i] = get_le64(data + off);
        off += 8;
    }
    return true;
}

// O(1) POSIX framed I/O helpers
inline bool read_exact(int fd, void* buf, size_t n) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::read(fd, p + got, n - got);
        if (r > 0) {
            got += static_cast<size_t>(r);
        } else if (r == 0) {
            return false; // EOF
        } else {
            if (errno == EINTR) continue;
            return false;
        }
    }
    return true;
}

inline bool writev_all(int fd, struct iovec* iov, int iovcnt) {
    int idx = 0;
    while (idx < iovcnt) {
        ssize_t w = ::writev(fd, iov + idx, iovcnt - idx);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        size_t rem = static_cast<size_t>(w);
        while (idx < iovcnt && rem >= iov[idx].iov_len) {
            rem -= iov[idx].iov_len;
            ++idx;
        }
        if (idx < iovcnt && rem > 0) {
            iov[idx].iov_base = static_cast<uint8_t*>(iov[idx].iov_base) + rem;
            iov[idx].iov_len -= rem;
        }
    }
    return true;
}

// Header-only POSIX AF_UNIX client (engine connects to worker-bound UDS socket)
class ZkipUdsClient {
public:
    ZkipUdsClient() = default;
    ~ZkipUdsClient() { close(); }

    ZkipUdsClient(const ZkipUdsClient&) = delete;
    ZkipUdsClient& operator=(const ZkipUdsClient&) = delete;

    ZkipUdsClient(ZkipUdsClient&& o) noexcept : fd_(o.fd_), scratch_(std::move(o.scratch_)) {
        o.fd_ = -1;
    }

    ZkipUdsClient& operator=(ZkipUdsClient&& o) noexcept {
        if (this != &o) {
            close();
            fd_      = o.fd_;
            scratch_ = std::move(o.scratch_);
            o.fd_    = -1;
        }
        return *this;
    }

    bool connect_path(const std::string& sock_path) {
        close();
        if (sock_path.size() >= sizeof(sockaddr_un::sun_path)) return false;
        int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (fd < 0) return false;

        struct sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::memcpy(addr.sun_path, sock_path.c_str(), sock_path.size() + 1);

        if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0) {
            ::close(fd);
            return false;
        }
        fd_ = fd;
        return true;
    }

    void attach_fd(int fd) {
        close();
        fd_ = fd;
    }

    void close() {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    bool is_open() const { return fd_ >= 0; }
    int  fd() const { return fd_; }

    // O(1) framing read: read_exact(24) + read_exact(payload_len)
    bool recv_frame(ZkipHeader& hdr, std::vector<uint8_t>& payload) {
        if (fd_ < 0) return false;
        uint8_t raw_hdr[ZKIP_HEADER_LEN];
        if (!read_exact(fd_, raw_hdr, ZKIP_HEADER_LEN)) return false;
        if (!decode_header(raw_hdr, hdr)) return false;
        payload.resize(hdr.payload_len);
        if (hdr.payload_len > 0) {
            if (!read_exact(fd_, payload.data(), hdr.payload_len)) return false;
        }
        return true;
    }

    // O(1) framing write: single writev(header, payload)
    bool send_frame(Opcode op, uint64_t req_id, uint32_t flags, const void* payload,
                    uint32_t payload_len) {
        if (fd_ < 0 || payload_len > ZKIP_MAX_PAYLOAD) return false;
        ZkipHeader hdr{};
        std::memcpy(hdr.magic, ZKIP_MAGIC, 4);
        hdr.version     = ZKIP_VERSION;
        hdr.msg_type    = static_cast<uint16_t>(op);
        hdr.req_id      = req_id;
        hdr.payload_len = payload_len;
        hdr.flags       = flags;

        uint8_t raw_hdr[ZKIP_HEADER_LEN];
        encode_header(hdr, raw_hdr);

        struct iovec iov[2];
        iov[0].iov_base = raw_hdr;
        iov[0].iov_len  = ZKIP_HEADER_LEN;
        int cnt         = 1;
        if (payload_len > 0 && payload != nullptr) {
            iov[1].iov_base = const_cast<void*>(payload);
            iov[1].iov_len  = payload_len;
            cnt             = 2;
        }
        return writev_all(fd_, iov, cnt);
    }

    // Engine -> Worker typed helpers
    bool send_ready(uint64_t req_id, uint32_t max_slots, uint32_t max_ctx, uint32_t caps_flags) {
        uint8_t buf[READY_PAYLOAD_LEN];
        put_le32(buf + 0, max_slots);
        put_le32(buf + 4, max_ctx);
        put_le32(buf + 8, caps_flags);
        return send_frame(Opcode::READY, req_id, 0, buf, READY_PAYLOAD_LEN);
    }

    bool send_tok(uint64_t req_id, uint32_t flags, const uint32_t* token_ids, uint16_t count) {
        const uint32_t len = 4u + static_cast<uint32_t>(count) * 4u;
        scratch_.resize(len);
        put_le16(scratch_.data() + 0, count);
        put_le16(scratch_.data() + 2, 0u);
        for (uint16_t i = 0; i < count; ++i) {
            put_le32(scratch_.data() + 4u + static_cast<size_t>(i) * 4u, token_ids[i]);
        }
        return send_frame(Opcode::TOK, req_id, flags, scratch_.data(), len);
    }

    struct TokLogprobEntry {
        float    logprob = 0.0f;
        uint8_t  n_top   = 0;
        uint32_t top_ids[MAX_TOP_LOGPROBS]{};
        float    top_lps[MAX_TOP_LOGPROBS]{};
    };

    bool send_tok_with_logprobs(
        uint64_t req_id,
        uint32_t flags,
        const uint32_t* token_ids,
        const TokLogprobEntry* logprobs,
        uint16_t count
    ) {
        if (!logprobs) {
            return send_tok(req_id, flags & ~FLAG_LOGPROBS, token_ids, count);
        }
        size_t len = 4u + static_cast<size_t>(count) * 4u;
        for (uint16_t i = 0; i < count; ++i) {
            uint8_t nt = logprobs[i].n_top > MAX_TOP_LOGPROBS ? MAX_TOP_LOGPROBS : logprobs[i].n_top;
            len += 5u + static_cast<size_t>(nt) * 8u;
        }
        if (len > ZKIP_MAX_PAYLOAD) return false;
        scratch_.resize(len);
        put_le16(scratch_.data() + 0, count);
        put_le16(scratch_.data() + 2, 0u);
        for (uint16_t i = 0; i < count; ++i) {
            put_le32(scratch_.data() + 4u + static_cast<size_t>(i) * 4u, token_ids[i]);
        }
        size_t off = 4u + static_cast<size_t>(count) * 4u;
        for (uint16_t i = 0; i < count; ++i) {
            uint8_t nt = logprobs[i].n_top > MAX_TOP_LOGPROBS ? MAX_TOP_LOGPROBS : logprobs[i].n_top;
            put_f32_le(scratch_.data() + off, logprobs[i].logprob);
            off += 4u;
            scratch_[off++] = nt;
            for (uint8_t j = 0; j < nt; ++j) {
                put_le32(scratch_.data() + off, logprobs[i].top_ids[j]);
                put_f32_le(scratch_.data() + off + 4u, logprobs[i].top_lps[j]);
                off += 8u;
            }
        }
        return send_frame(Opcode::TOK, req_id, flags | FLAG_LOGPROBS, scratch_.data(), static_cast<uint32_t>(len));
    }

    bool send_done(uint64_t req_id, uint32_t flags, const ZkipDone& done) {
        uint8_t buf[DONE_PAYLOAD_LEN_EXT];
        put_le32(buf + 0, done.completion_tokens);
        put_le32(buf + 4, done.cached_tokens);
        put_f32_le(buf + 8, done.prefill_tps);
        put_f32_le(buf + 12, done.decode_tps);
        put_f32_le(buf + 16, done.avg_accept);
        put_le64(buf + 20, done.prefix_hit_ns);
        put_f32_le(buf + 28, done.vram_mib);
        const bool ext = done.think_loop_cuts > 0u;
        if (ext) put_le32(buf + 32, done.think_loop_cuts);
        return send_frame(Opcode::DONE, req_id, flags, buf, ext ? DONE_PAYLOAD_LEN_EXT : DONE_PAYLOAD_LEN);
    }

    bool send_err(uint64_t req_id, uint16_t code, const std::string& msg) {
        const uint64_t len = 2u + msg.size();
        if (len > ZKIP_MAX_PAYLOAD) return false;
        scratch_.resize(static_cast<size_t>(len));
        put_le16(scratch_.data(), code);
        if (!msg.empty()) {
            std::memcpy(scratch_.data() + 2, msg.data(), msg.size());
        }
        return send_frame(Opcode::ERR, req_id, 0, scratch_.data(), static_cast<uint32_t>(len));
    }

    bool send_pong(uint64_t req_id, const void* data, uint32_t len) {
        return send_frame(Opcode::PONG, req_id, 0, data, len);
    }

    bool send_kv_delta(uint64_t req_id, bool clear, const uint64_t* inserted, uint32_t n_ins,
                       const uint64_t* evicted, uint32_t n_evict) {
        const uint64_t len = static_cast<uint64_t>(KV_DELTA_HDR_LEN) +
                             (static_cast<uint64_t>(n_ins) + static_cast<uint64_t>(n_evict)) * 8u;
        if (len > ZKIP_MAX_PAYLOAD) return false;
        scratch_.resize(static_cast<size_t>(len));
        scratch_[0] = clear ? 1u : 0u;
        scratch_[1] = 0u;
        scratch_[2] = 0u;
        scratch_[3] = 0u;
        put_le32(scratch_.data() + 4, n_ins);
        put_le32(scratch_.data() + 8, n_evict);
        size_t off = KV_DELTA_HDR_LEN;
        for (uint32_t i = 0; i < n_ins; ++i) {
            put_le64(scratch_.data() + off, inserted[i]);
            off += 8;
        }
        for (uint32_t i = 0; i < n_evict; ++i) {
            put_le64(scratch_.data() + off, evicted[i]);
            off += 8;
        }
        return send_frame(Opcode::KV_DELTA, req_id, 0, scratch_.data(), static_cast<uint32_t>(len));
    }

    bool send_parked(uint64_t req_id) { return send_frame(Opcode::PARKED, req_id, 0, nullptr, 0); }
    bool send_resumed(uint64_t req_id) {
        return send_frame(Opcode::RESUMED, req_id, 0, nullptr, 0);
    }

    // Worker -> Engine typed helpers (for tests & symmetric tooling)
    bool send_add(uint64_t req_id, uint32_t flags, const ZkipAddReq& req) {
        if (!encode_add_payload(req, scratch_)) return false;
        return send_frame(Opcode::ADD, req_id, flags, scratch_.data(),
                          static_cast<uint32_t>(scratch_.size()));
    }

    bool send_cancel(uint64_t req_id) {
        return send_frame(Opcode::CANCEL, req_id, FLAG_CANCELLED, nullptr, 0);
    }

    bool send_ping(uint64_t req_id, const void* data, uint32_t len) {
        return send_frame(Opcode::PING, req_id, 0, data, len);
    }

    bool send_quit(uint64_t req_id) { return send_frame(Opcode::QUIT, req_id, 0, nullptr, 0); }
    bool send_park(uint64_t req_id) { return send_frame(Opcode::PARK, req_id, 0, nullptr, 0); }
    bool send_resume(uint64_t req_id) { return send_frame(Opcode::RESUME, req_id, 0, nullptr, 0); }

private:
    int                  fd_ = -1;
    std::vector<uint8_t> scratch_;
};

// Non-blocking poll helper for UDS sockets (O(1)).
inline bool poll_readable(int fd, int timeout_ms = 0) {
    if (fd < 0) return false;
    struct pollfd pfd{};
    pfd.fd     = fd;
    pfd.events = POLLIN;
    int rc     = ::poll(&pfd, 1, timeout_ms);
    return rc > 0 && (pfd.revents & (POLLIN | POLLHUP | POLLERR)) != 0;
}

// Header-only POSIX AF_UNIX server (engine binds UDS socket and unlinks cleanly on exit)
class ZkipUdsServer {
public:
    ZkipUdsServer() = default;
    ~ZkipUdsServer() { close(); }

    ZkipUdsServer(const ZkipUdsServer&)            = delete;
    ZkipUdsServer& operator=(const ZkipUdsServer&) = delete;

    ZkipUdsServer(ZkipUdsServer&& o) noexcept
        : listen_fd_(o.listen_fd_), path_(std::move(o.path_)) {
        o.listen_fd_ = -1;
        o.path_.clear();
    }

    ZkipUdsServer& operator=(ZkipUdsServer&& o) noexcept {
        if (this != &o) {
            close();
            listen_fd_   = o.listen_fd_;
            path_        = std::move(o.path_);
            o.listen_fd_ = -1;
            o.path_.clear();
        }
        return *this;
    }

    bool listen_path(const std::string& sock_path, int backlog = 4) {
        close();
        if (sock_path.empty() || sock_path.size() >= sizeof(sockaddr_un::sun_path)) {
            return false;
        }
        int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (fd < 0) return false;

        ::unlink(sock_path.c_str());

        struct sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::memcpy(addr.sun_path, sock_path.c_str(), sock_path.size() + 1);

        if (::bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0) {
            ::close(fd);
            return false;
        }
        if (::listen(fd, backlog) < 0) {
            ::close(fd);
            ::unlink(sock_path.c_str());
            return false;
        }
        listen_fd_ = fd;
        path_      = sock_path;
        return true;
    }

    bool accept_client(ZkipUdsClient& client) {
        if (listen_fd_ < 0) return false;
        while (true) {
            int cfd = ::accept(listen_fd_, nullptr, nullptr);
            if (cfd >= 0) {
                client.attach_fd(cfd);
                return true;
            }
            if (errno == EINTR) continue;
            return false;
        }
    }

    void close() {
        if (listen_fd_ >= 0) {
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
        if (!path_.empty()) {
            ::unlink(path_.c_str());
            path_.clear();
        }
    }

    bool is_open() const { return listen_fd_ >= 0; }
    int  fd() const { return listen_fd_; }
    const std::string& path() const { return path_; }

private:
    int         listen_fd_ = -1;
    std::string path_;
};

} // namespace zako_ipc
