#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "engine_contracts.hpp"
#include "hw_detect.hpp"

namespace bw_contract {

// ============================================================================
// Self-contained SHA-256 for deterministic cross-language cache keys
// ============================================================================
namespace detail {

inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

inline std::string sha256_hex(const std::string& input) {
    static constexpr uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };

    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };

    std::vector<uint8_t> msg(input.begin(), input.end());
    uint64_t bit_len = static_cast<uint64_t>(msg.size()) * 8ULL;
    msg.push_back(0x80u);
    while ((msg.size() % 64) != 56) {
        msg.push_back(0x00u);
    }
    for (int i = 7; i >= 0; --i) {
        msg.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xffu));
    }

    for (size_t chunk = 0; chunk < msg.size(); chunk += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(msg[chunk + i * 4]) << 24) |
                   (static_cast<uint32_t>(msg[chunk + i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(msg[chunk + i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(msg[chunk + i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];

        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = hh + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;

            hh = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }

        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (int i = 0; i < 8; ++i) {
        oss << std::setw(8) << h[i];
    }
    return oss.str();
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

inline std::string to_lower_copy(const std::string& s) {
    std::string out = s;
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

// Minimal recursive-descent JSON extractor for flat/nested cache payloads.
struct MiniJsonParser {
    const std::string& s;
    size_t pos = 0;

    void skip_ws() {
        while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) {
            ++pos;
        }
    }

    bool consume(char ch) {
        skip_ws();
        if (pos < s.size() && s[pos] == ch) {
            ++pos;
            return true;
        }
        return false;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (pos >= s.size() || s[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < s.size()) {
            char c = s[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= s.size()) return false;
                char esc = s[pos++];
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    default:   return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_number(double& out) {
        skip_ws();
        size_t start = pos;
        if (pos < s.size() && (s[pos] == '-' || s[pos] == '+')) ++pos;
        bool has_digit = false;
        while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) {
            has_digit = true;
            ++pos;
        }
        if (pos < s.size() && s[pos] == '.') {
            ++pos;
            while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) {
                has_digit = true;
                ++pos;
            }
        }
        if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
            ++pos;
            if (pos < s.size() && (s[pos] == '-' || s[pos] == '+')) ++pos;
            while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) {
                ++pos;
            }
        }
        if (!has_digit) return false;
        char* endptr = nullptr;
        std::string sub = s.substr(start, pos - start);
        out = std::strtod(sub.c_str(), &endptr);
        return endptr != nullptr && *endptr == '\0';
    }

    bool parse_bool(bool& out) {
        skip_ws();
        if (s.compare(pos, 4, "true") == 0) {
            pos += 4;
            out = true;
            return true;
        }
        if (s.compare(pos, 5, "false") == 0) {
            pos += 5;
            out = false;
            return true;
        }
        return false;
    }

    bool skip_value() {
        skip_ws();
        if (pos >= s.size()) return false;
        char c = s[pos];
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{') {
            ++pos;
            if (consume('}')) return true;
            while (true) {
                std::string key;
                if (!parse_string(key) || !consume(':') || !skip_value()) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            ++pos;
            if (consume(']')) return true;
            while (true) {
                if (!skip_value()) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == 't' || c == 'f') {
            bool b = false;
            return parse_bool(b);
        }
        if (s.compare(pos, 4, "null") == 0) {
            pos += 4;
            return true;
        }
        double d = 0.0;
        return parse_number(d);
    }
};

} // namespace detail

// ============================================================================
// Autotune Identity & Deterministic Cache Key
// ============================================================================
struct AutotuneIdentity {
    static constexpr const char* kCurrentSchemaVersion = "1.0";

    // Hardware identity
    std::string gpu_name            = "unknown";
    std::string sm_arch             = "generic";
    int         vram_or_unified_mib = 0;
    bool        unified_memory      = false;

    // Model identity
    std::string model_name          = "unknown";
    std::string weights_hash        = "unknown";

    // Build identity
    std::string git_sha             = "unknown";
    std::string toolchain_version   = "unknown";

    // Schema version
    std::string schema_version      = kCurrentSchemaVersion;

    std::string canonical_string() const {
        std::ostringstream oss;
        oss << "schema=" << schema_version
            << "|gpu=" << gpu_name
            << "|sm=" << sm_arch
            << "|mem_mib=" << vram_or_unified_mib
            << "|unified=" << (unified_memory ? 1 : 0)
            << "|model=" << model_name
            << "|weights=" << weights_hash
            << "|git=" << git_sha
            << "|toolchain=" << toolchain_version;
        return oss.str();
    }

    std::string compute_cache_key() const {
        return detail::sha256_hex(canonical_string());
    }

    bool hardware_matches(const AutotuneIdentity& o) const {
        return gpu_name == o.gpu_name &&
               sm_arch == o.sm_arch &&
               vram_or_unified_mib == o.vram_or_unified_mib &&
               unified_memory == o.unified_memory;
    }

    bool model_matches(const AutotuneIdentity& o) const {
        return model_name == o.model_name &&
               weights_hash == o.weights_hash;
    }

    bool build_matches(const AutotuneIdentity& o) const {
        return git_sha == o.git_sha &&
               toolchain_version == o.toolchain_version;
    }

    bool matches(const AutotuneIdentity& o) const {
        return schema_version == o.schema_version &&
               schema_version == kCurrentSchemaVersion &&
               hardware_matches(o) &&
               model_matches(o) &&
               build_matches(o);
    }
};

// ============================================================================
// Autotune Candidate & Bounded Search Space
// ============================================================================
enum class GroupedMoeMode {
    SERIAL,
    GROUPED,
};

enum class TileShape {
    TILE_16x64,
    TILE_32x64,
    TILE_32x128,
    TILE_64x128,
};

enum class SpecMode {
    NOSPEC,
    LOOKUP,
    DFLASH,
    HYBRID,
};

inline const char* grouped_moe_mode_name(GroupedMoeMode m) {
    switch (m) {
        case GroupedMoeMode::SERIAL:  return "serial";
        case GroupedMoeMode::GROUPED: return "grouped";
    }
    return "serial";
}

inline bool parse_grouped_moe_mode(const std::string& s, GroupedMoeMode& out) {
    const std::string low = detail::to_lower_copy(s);
    if (low == "serial" || low == "0" || low == "false") {
        out = GroupedMoeMode::SERIAL;
        return true;
    }
    if (low == "grouped" || low == "1" || low == "true") {
        out = GroupedMoeMode::GROUPED;
        return true;
    }
    return false;
}

inline const char* tile_shape_name(TileShape t) {
    switch (t) {
        case TileShape::TILE_16x64:  return "16x64";
        case TileShape::TILE_32x64:  return "32x64";
        case TileShape::TILE_32x128: return "32x128";
        case TileShape::TILE_64x128: return "64x128";
    }
    return "16x64";
}

inline bool parse_tile_shape(const std::string& s, TileShape& out) {
    const std::string low = detail::to_lower_copy(s);
    if (low == "16x64")  { out = TileShape::TILE_16x64;  return true; }
    if (low == "32x64")  { out = TileShape::TILE_32x64;  return true; }
    if (low == "32x128") { out = TileShape::TILE_32x128; return true; }
    if (low == "64x128") { out = TileShape::TILE_64x128; return true; }
    return false;
}

inline const char* spec_mode_name(SpecMode m) {
    switch (m) {
        case SpecMode::NOSPEC: return "nospec";
        case SpecMode::LOOKUP: return "lookup";
        case SpecMode::DFLASH: return "dflash";
        case SpecMode::HYBRID: return "hybrid";
    }
    return "nospec";
}

inline bool parse_spec_mode(const std::string& s, SpecMode& out) {
    const std::string low = detail::to_lower_copy(s);
    if (low == "nospec" || low == "none" || low == "off") { out = SpecMode::NOSPEC; return true; }
    if (low == "lookup") { out = SpecMode::LOOKUP; return true; }
    if (low == "dflash") { out = SpecMode::DFLASH; return true; }
    if (low == "hybrid") { out = SpecMode::HYBRID; return true; }
    return false;
}

struct AutotuneCandidate {
    static constexpr int kMinPfChunk     = 128;
    static constexpr int kMaxPfChunk     = 2048;
    static constexpr int kMinVerifyWidth = 1;
    static constexpr int kMaxVerifyWidth = 16;

    int            pf_chunk          = 256;
    GroupedMoeMode grouped_moe_mode  = GroupedMoeMode::SERIAL;
    TileShape      tile_shape        = TileShape::TILE_16x64;
    int            verify_width      = 4;
    SpecMode       spec_mode         = SpecMode::LOOKUP;

    // Resource footprint & cap tracking
    int            cpu_threads       = 8;
    int            vram_budget_mb    = 5050;
    int            ram_budget_mb     = 10000;

    bool operator==(const AutotuneCandidate& o) const {
        return pf_chunk == o.pf_chunk &&
               grouped_moe_mode == o.grouped_moe_mode &&
               tile_shape == o.tile_shape &&
               verify_width == o.verify_width &&
               spec_mode == o.spec_mode &&
               cpu_threads == o.cpu_threads &&
               vram_budget_mb == o.vram_budget_mb &&
               ram_budget_mb == o.ram_budget_mb;
    }

    bool operator!=(const AutotuneCandidate& o) const {
        return !(*this == o);
    }

    std::string id_string() const {
        std::ostringstream oss;
        oss << "pf" << pf_chunk
            << "_" << grouped_moe_mode_name(grouped_moe_mode)
            << "_" << tile_shape_name(tile_shape)
            << "_vw" << verify_width
            << "_" << spec_mode_name(spec_mode);
        return oss.str();
    }
};

// Estimate workspace overhead (MiB) for a candidate's prefill chunk, grouped MoE, and tile shape.
inline int estimate_candidate_workspace_mb(const AutotuneCandidate& c) {
    int ws = (c.pf_chunk * 2) / 4; // ~0.5 MiB per token of scratch activations
    if (c.grouped_moe_mode == GroupedMoeMode::GROUPED) {
        ws += 384; // Grouped MoE staging / dispatch buffers
    }
    switch (c.tile_shape) {
        case TileShape::TILE_16x64:  ws += 32;  break;
        case TileShape::TILE_32x64:  ws += 64;  break;
        case TileShape::TILE_32x128: ws += 128; break;
        case TileShape::TILE_64x128: ws += 256; break;
    }
    ws += c.verify_width * 16;
    if (c.spec_mode == SpecMode::DFLASH || c.spec_mode == SpecMode::HYBRID) {
        ws += 256; // Drafter KV / verify buffers
    }
    return ws;
}

// Map BackendProfile to HardwareProfile from engine_contracts.hpp
inline HardwareProfile hardware_profile_for_backend(BackendProfile profile) {
    switch (profile) {
        case BackendProfile::AMPERE_SM86_DISCRETE:     return HardwareProfile::rtx3050_6gb();
        case BackendProfile::BLACKWELL_SM120_DISCRETE: return HardwareProfile::rtx5070ti_16gb();
        case BackendProfile::GB10_UNIFIED_MEMORY:      return HardwareProfile::gb10_30gb();
        case BackendProfile::GENERIC_CUDA:             return HardwareProfile::rtx3050_6gb();
    }
    return HardwareProfile::rtx3050_6gb();
}

// Effective hard caps combining HardwareCapabilityPlan + MemoryBudgetContract (strict min).
struct EffectiveContractCaps {
    int max_cpu_threads = 8;
    int max_vram_cap_mb = 5050;
    int max_ram_cap_mb  = 10000;
    int max_pf_chunk    = 512;
};

inline EffectiveContractCaps compute_effective_caps(
    const HardwareCapabilityPlan& plan,
    const MemoryBudgetContract& contract
) {
    EffectiveContractCaps caps{};
    caps.max_cpu_threads = std::max(1, std::min(plan.max_cpu_threads, contract.profile.max_cpu_threads));
    caps.max_vram_cap_mb = std::max(1024, std::min(plan.vram_cap_mb, contract.profile.max_vram_cap_mb));
    caps.max_ram_cap_mb  = std::max(2048, std::min(plan.ram_cap_mb, contract.profile.max_ram_cap_mb));
    if (caps.max_vram_cap_mb <= 6144) {
        caps.max_pf_chunk = 512;
    } else if (caps.max_vram_cap_mb <= 16384) {
        caps.max_pf_chunk = 1024;
    } else {
        caps.max_pf_chunk = 2048;
    }
    return caps;
}

// Validate candidate against engine_contracts.hpp + hw_detect.hpp hard caps.
inline bool validate_candidate_against_contract(
    const AutotuneCandidate& c,
    const HardwareCapabilityPlan& plan,
    const MemoryBudgetContract& contract,
    std::string* reason = nullptr
) {
    const EffectiveContractCaps caps = compute_effective_caps(plan, contract);
    if (c.pf_chunk < AutotuneCandidate::kMinPfChunk || c.pf_chunk > caps.max_pf_chunk) {
        if (reason) *reason = "pf_chunk exceeds profile/contract bounds";
        return false;
    }
    if (c.verify_width < AutotuneCandidate::kMinVerifyWidth ||
        c.verify_width > AutotuneCandidate::kMaxVerifyWidth) {
        if (reason) *reason = "verify_width out of [1, 16] bounds";
        return false;
    }
    if (c.spec_mode == SpecMode::NOSPEC && c.verify_width != 1) {
        if (reason) *reason = "nospec requires verify_width == 1";
        return false;
    }
    if (c.cpu_threads < 1 || c.cpu_threads > caps.max_cpu_threads) {
        if (reason) *reason = "cpu_threads exceeds contract cap";
        return false;
    }
    if (c.vram_budget_mb < 1024 || c.vram_budget_mb > caps.max_vram_cap_mb) {
        if (reason) *reason = "vram_budget_mb exceeds contract cap";
        return false;
    }
    if (c.ram_budget_mb < 2048 || c.ram_budget_mb > caps.max_ram_cap_mb) {
        if (reason) *reason = "ram_budget_mb exceeds contract cap";
        return false;
    }
    // Tight 6GB discrete profile disallows heavy 64x128 tile or large workspace spikes
    if (caps.max_vram_cap_mb <= 5500 && c.tile_shape == TileShape::TILE_64x128) {
        if (reason) *reason = "64x128 tile disallowed under <=5500 MiB VRAM cap";
        return false;
    }
    if (estimate_candidate_workspace_mb(c) > (caps.max_vram_cap_mb / 3)) {
        if (reason) *reason = "estimated scratch workspace exceeds 1/3 VRAM cap";
        return false;
    }
    return true;
}

// Clamp candidate knobs so it always respects engine_contracts.hpp hard caps.
inline AutotuneCandidate clamp_candidate_to_contract(
    AutotuneCandidate c,
    const HardwareCapabilityPlan& plan,
    const MemoryBudgetContract& contract
) {
    const EffectiveContractCaps caps = compute_effective_caps(plan, contract);
    c.pf_chunk       = std::max(AutotuneCandidate::kMinPfChunk, std::min(c.pf_chunk, caps.max_pf_chunk));
    c.verify_width   = std::max(AutotuneCandidate::kMinVerifyWidth, std::min(c.verify_width, AutotuneCandidate::kMaxVerifyWidth));
    if (c.spec_mode == SpecMode::NOSPEC) {
        c.verify_width = 1;
    }
    c.cpu_threads    = std::max(1, std::min(c.cpu_threads, caps.max_cpu_threads));
    c.vram_budget_mb = std::max(1024, std::min(c.vram_budget_mb, caps.max_vram_cap_mb));
    c.ram_budget_mb  = std::max(2048, std::min(c.ram_budget_mb, caps.max_ram_cap_mb));
    if (caps.max_vram_cap_mb <= 5500 && c.tile_shape == TileShape::TILE_64x128) {
        c.tile_shape = TileShape::TILE_32x64;
    }
    return c;
}

// Deterministic safe defaults per detected profile (sm_86, sm_120a, sm_121a, fallback).
inline AutotuneCandidate default_candidate_for_profile(
    BackendProfile profile,
    const HardwareCapabilityPlan& plan,
    const MemoryBudgetContract& contract
) {
    AutotuneCandidate c{};
    switch (profile) {
        case BackendProfile::AMPERE_SM86_DISCRETE:
            c.pf_chunk         = 256;
            c.grouped_moe_mode = GroupedMoeMode::SERIAL;
            c.tile_shape       = TileShape::TILE_16x64;
            c.verify_width     = 4;
            c.spec_mode        = SpecMode::LOOKUP;
            c.cpu_threads      = plan.max_cpu_threads;
            c.vram_budget_mb   = plan.default_vram_mb;
            c.ram_budget_mb    = plan.ram_cap_mb;
            break;
        case BackendProfile::BLACKWELL_SM120_DISCRETE:
            c.pf_chunk         = 512;
            c.grouped_moe_mode = GroupedMoeMode::GROUPED;
            c.tile_shape       = TileShape::TILE_32x128;
            c.verify_width     = 6;
            c.spec_mode        = SpecMode::HYBRID;
            c.cpu_threads      = plan.max_cpu_threads;
            c.vram_budget_mb   = plan.default_vram_mb;
            c.ram_budget_mb    = plan.ram_cap_mb;
            break;
        case BackendProfile::GB10_UNIFIED_MEMORY:
            c.pf_chunk         = 512;
            c.grouped_moe_mode = GroupedMoeMode::GROUPED;
            c.tile_shape       = TileShape::TILE_64x128;
            c.verify_width     = 8;
            c.spec_mode        = SpecMode::HYBRID;
            c.cpu_threads      = plan.max_cpu_threads;
            c.vram_budget_mb   = plan.default_vram_mb;
            c.ram_budget_mb    = plan.ram_cap_mb;
            break;
        case BackendProfile::GENERIC_CUDA:
            c.pf_chunk         = 256;
            c.grouped_moe_mode = GroupedMoeMode::SERIAL;
            c.tile_shape       = TileShape::TILE_16x64;
            c.verify_width     = 1;
            c.spec_mode        = SpecMode::NOSPEC;
            c.cpu_threads      = plan.max_cpu_threads;
            c.vram_budget_mb   = plan.default_vram_mb;
            c.ram_budget_mb    = plan.ram_cap_mb;
            break;
    }
    return clamp_candidate_to_contract(c, plan, contract);
}

// ============================================================================
// Bounded Warmup & Search Budget
// ============================================================================
struct AutotuneBudget {
    static constexpr int    kHardMaxCandidates  = 64;
    static constexpr double kHardMaxTuneSeconds = 600.0;

    int    warmup_iters     = 2;
    int    max_candidates   = 12;
    double max_tune_seconds = 60.0;

    void clamp() {
        warmup_iters     = std::max(0, std::min(warmup_iters, 16));
        max_candidates   = std::max(1, std::min(max_candidates, kHardMaxCandidates));
        if (max_tune_seconds <= 0.0) max_tune_seconds = 1.0;
        if (max_tune_seconds > kHardMaxTuneSeconds) max_tune_seconds = kHardMaxTuneSeconds;
    }

    bool exhausted(int evaluated_candidates, double elapsed_seconds) const {
        return evaluated_candidates >= max_candidates || elapsed_seconds >= max_tune_seconds;
    }
};

// Generate bounded, deduplicated, contract-compliant search candidates for a profile.
inline std::vector<AutotuneCandidate> generate_bounded_search_space(
    BackendProfile profile,
    const HardwareCapabilityPlan& plan,
    const MemoryBudgetContract& contract,
    AutotuneBudget budget = AutotuneBudget{}
) {
    budget.clamp();
    std::vector<AutotuneCandidate> out;
    auto push_if_valid = [&](const AutotuneCandidate& cand) {
        if (static_cast<int>(out.size()) >= budget.max_candidates) return;
        if (!validate_candidate_against_contract(cand, plan, contract)) return;
        for (const auto& existing : out) {
            if (existing == cand) return;
        }
        out.push_back(cand);
    };

    const AutotuneCandidate def = default_candidate_for_profile(profile, plan, contract);
    push_if_valid(def);

    std::vector<int> pf_chunks;
    std::vector<GroupedMoeMode> moe_modes;
    std::vector<TileShape> tiles;
    std::vector<std::pair<SpecMode, int>> spec_pairs;

    switch (profile) {
        case BackendProfile::AMPERE_SM86_DISCRETE:
            pf_chunks  = {256, 128, 512};
            moe_modes  = {GroupedMoeMode::SERIAL, GroupedMoeMode::GROUPED};
            tiles      = {TileShape::TILE_16x64, TileShape::TILE_32x64};
            spec_pairs = {
                {SpecMode::LOOKUP, 4},
                {SpecMode::HYBRID, 4},
                {SpecMode::DFLASH, 4},
                {SpecMode::LOOKUP, 6},
                {SpecMode::NOSPEC, 1},
            };
            break;
        case BackendProfile::BLACKWELL_SM120_DISCRETE:
            pf_chunks  = {512, 256, 1024};
            moe_modes  = {GroupedMoeMode::GROUPED, GroupedMoeMode::SERIAL};
            tiles      = {TileShape::TILE_32x128, TileShape::TILE_32x64, TileShape::TILE_64x128};
            spec_pairs = {
                {SpecMode::HYBRID, 6},
                {SpecMode::HYBRID, 8},
                {SpecMode::DFLASH, 6},
                {SpecMode::LOOKUP, 4},
                {SpecMode::NOSPEC, 1},
            };
            break;
        case BackendProfile::GB10_UNIFIED_MEMORY:
            pf_chunks  = {512, 1024, 256};
            moe_modes  = {GroupedMoeMode::GROUPED, GroupedMoeMode::SERIAL};
            tiles      = {TileShape::TILE_64x128, TileShape::TILE_32x128};
            spec_pairs = {
                {SpecMode::HYBRID, 8},
                {SpecMode::HYBRID, 6},
                {SpecMode::DFLASH, 8},
                {SpecMode::LOOKUP, 6},
                {SpecMode::NOSPEC, 1},
            };
            break;
        case BackendProfile::GENERIC_CUDA:
            pf_chunks  = {256, 128};
            moe_modes  = {GroupedMoeMode::SERIAL, GroupedMoeMode::GROUPED};
            tiles      = {TileShape::TILE_16x64, TileShape::TILE_32x64};
            spec_pairs = {
                {SpecMode::NOSPEC, 1},
                {SpecMode::LOOKUP, 4},
            };
            break;
    }

    // Coordinate-first exploration around default so bounded max_candidates covers all axes
    for (int pf : pf_chunks) {
        AutotuneCandidate c = def;
        c.pf_chunk = pf;
        push_if_valid(c);
    }
    for (GroupedMoeMode mm : moe_modes) {
        AutotuneCandidate c = def;
        c.grouped_moe_mode = mm;
        push_if_valid(c);
    }
    for (TileShape ts : tiles) {
        AutotuneCandidate c = def;
        c.tile_shape = ts;
        push_if_valid(c);
    }
    for (const auto& sp : spec_pairs) {
        AutotuneCandidate c = def;
        c.spec_mode = sp.first;
        c.verify_width = sp.second;
        push_if_valid(c);
    }
    // Cross-combinations until budget.max_candidates is reached
    for (int pf : pf_chunks) {
        for (GroupedMoeMode mm : moe_modes) {
            for (TileShape ts : tiles) {
                for (const auto& sp : spec_pairs) {
                    if (static_cast<int>(out.size()) >= budget.max_candidates) {
                        return out;
                    }
                    AutotuneCandidate c = def;
                    c.pf_chunk         = pf;
                    c.grouped_moe_mode = mm;
                    c.tile_shape       = ts;
                    c.spec_mode        = sp.first;
                    c.verify_width     = sp.second;
                    push_if_valid(c);
                }
            }
        }
    }
    return out;
}

// ============================================================================
// CLI / Env Override Rules (ZAKO_AUTOTUNE=0|1|force + explicit knob overrides)
// ============================================================================
enum class AutotuneMode {
    DISABLED, // ZAKO_AUTOTUNE=0
    ENABLED,  // ZAKO_AUTOTUNE=1 (default)
    FORCE,    // ZAKO_AUTOTUNE=force
};

inline const char* autotune_mode_name(AutotuneMode m) {
    switch (m) {
        case AutotuneMode::DISABLED: return "0";
        case AutotuneMode::ENABLED:  return "1";
        case AutotuneMode::FORCE:    return "force";
    }
    return "1";
}

inline AutotuneMode parse_autotune_mode(const char* env_val) {
    if (!env_val || env_val[0] == '\0') return AutotuneMode::ENABLED;
    const std::string low = detail::to_lower_copy(env_val);
    if (low == "0" || low == "off" || low == "false" || low == "disable" || low == "disabled") {
        return AutotuneMode::DISABLED;
    }
    if (low == "force" || low == "2" || low == "retune") {
        return AutotuneMode::FORCE;
    }
    return AutotuneMode::ENABLED;
}

struct AutotuneOverrides {
    std::optional<int>            pf_chunk;
    std::optional<GroupedMoeMode> grouped_moe_mode;
    std::optional<TileShape>      tile_shape;
    std::optional<int>            verify_width;
    std::optional<SpecMode>       spec_mode;
    std::optional<int>            cpu_threads;

    bool has_any() const {
        return pf_chunk.has_value() || grouped_moe_mode.has_value() ||
               tile_shape.has_value() || verify_width.has_value() ||
               spec_mode.has_value() || cpu_threads.has_value();
    }
};

// ============================================================================
// Regression-Rejection Gate
// ============================================================================
struct AutotuneEvalMetrics {
    double throughput_tps   = 0.0;
    double p95_latency_ms   = 0.0;
    bool   correctness_ok   = false;
    int    peak_vram_mb     = 0;
    int    peak_ram_mb      = 0;
    int    peak_cpu_threads = 0;
};

struct RegressionGateConfig {
    double max_p95_regression_pct        = 2.0; // Reject if p95 latency increases > 2%
    double max_throughput_regression_pct = 1.0; // Reject if throughput drops > 1%
    double min_net_gain_pct              = 0.0; // Optional min throughput gain over baseline
};

struct RegressionGateResult {
    bool        accepted              = false;
    double      throughput_delta_pct  = 0.0;
    double      p95_latency_delta_pct = 0.0;
    std::string reason;
};

inline RegressionGateResult evaluate_regression_gate(
    const AutotuneEvalMetrics& baseline,
    const AutotuneEvalMetrics& candidate,
    const HardwareCapabilityPlan& plan,
    const MemoryBudgetContract& contract,
    const RegressionGateConfig& cfg = RegressionGateConfig{}
) {
    RegressionGateResult res{};
    const EffectiveContractCaps caps = compute_effective_caps(plan, contract);

    if (baseline.throughput_tps > 0.0) {
        res.throughput_delta_pct =
            ((candidate.throughput_tps - baseline.throughput_tps) / baseline.throughput_tps) * 100.0;
    }
    if (baseline.p95_latency_ms > 0.0) {
        res.p95_latency_delta_pct =
            ((candidate.p95_latency_ms - baseline.p95_latency_ms) / baseline.p95_latency_ms) * 100.0;
    }

    if (!candidate.correctness_ok) {
        res.accepted = false;
        res.reason = "rejected: correctness gate failed (non-zero diff or task check failed)";
        return res;
    }
    if (candidate.peak_vram_mb > caps.max_vram_cap_mb) {
        res.accepted = false;
        res.reason = "rejected: peak_vram_mb exceeded hardware contract cap";
        return res;
    }
    if (candidate.peak_ram_mb > caps.max_ram_cap_mb) {
        res.accepted = false;
        res.reason = "rejected: peak_ram_mb exceeded hardware contract cap";
        return res;
    }
    if (candidate.peak_cpu_threads > caps.max_cpu_threads) {
        res.accepted = false;
        res.reason = "rejected: peak_cpu_threads exceeded hardware contract cap";
        return res;
    }
    if (candidate.throughput_tps <= 0.0 || candidate.p95_latency_ms <= 0.0) {
        res.accepted = false;
        res.reason = "rejected: invalid non-positive throughput or latency metric";
        return res;
    }
    if (baseline.p95_latency_ms > 0.0 && res.p95_latency_delta_pct > cfg.max_p95_regression_pct) {
        res.accepted = false;
        res.reason = "rejected: held-out p95 latency regression exceeded threshold";
        return res;
    }
    if (baseline.throughput_tps > 0.0 && (-res.throughput_delta_pct) > cfg.max_throughput_regression_pct) {
        res.accepted = false;
        res.reason = "rejected: held-out throughput regression exceeded threshold";
        return res;
    }
    if (baseline.throughput_tps > 0.0 && res.throughput_delta_pct < cfg.min_net_gain_pct) {
        res.accepted = false;
        res.reason = "rejected: held-out throughput gain below minimum threshold";
        return res;
    }

    res.accepted = true;
    res.reason = "accepted";
    return res;
}

// ============================================================================
// JSON Cache Entry, Load/Save, and Strict Invalidation
// ============================================================================
struct AutotuneCacheEntry {
    std::string         schema_version = AutotuneIdentity::kCurrentSchemaVersion;
    std::string         cache_key;
    AutotuneIdentity    identity;
    AutotuneCandidate   candidate;
    AutotuneEvalMetrics baseline_metrics;
    AutotuneEvalMetrics tuned_metrics;
    bool                accepted          = false;
    double              tune_wall_seconds = 0.0;
};

enum class CacheLoadStatus {
    HIT,
    NOT_FOUND,
    PARSE_ERROR,
    INVALIDATED_SCHEMA,
    INVALIDATED_HARDWARE,
    INVALIDATED_MODEL,
    INVALIDATED_BUILD,
    INVALIDATED_KEY,
    REJECTED_ENTRY,
};

inline const char* cache_load_status_name(CacheLoadStatus s) {
    switch (s) {
        case CacheLoadStatus::HIT:                  return "hit";
        case CacheLoadStatus::NOT_FOUND:            return "not_found";
        case CacheLoadStatus::PARSE_ERROR:          return "parse_error";
        case CacheLoadStatus::INVALIDATED_SCHEMA:   return "invalidated_schema";
        case CacheLoadStatus::INVALIDATED_HARDWARE: return "invalidated_hardware";
        case CacheLoadStatus::INVALIDATED_MODEL:    return "invalidated_model";
        case CacheLoadStatus::INVALIDATED_BUILD:    return "invalidated_build";
        case CacheLoadStatus::INVALIDATED_KEY:      return "invalidated_key";
        case CacheLoadStatus::REJECTED_ENTRY:       return "rejected_entry";
    }
    return "parse_error";
}

inline std::string serialize_cache_json(const AutotuneCacheEntry& entry) {
    const std::string key = entry.cache_key.empty() ? entry.identity.compute_cache_key() : entry.cache_key;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "{\n";
    oss << "  \"schema_version\": \"" << detail::json_escape(entry.schema_version) << "\",\n";
    oss << "  \"cache_key\": \"" << detail::json_escape(key) << "\",\n";
    oss << "  \"accepted\": " << (entry.accepted ? "true" : "false") << ",\n";
    oss << "  \"tune_wall_seconds\": " << entry.tune_wall_seconds << ",\n";
    oss << "  \"identity\": {\n";
    oss << "    \"schema_version\": \"" << detail::json_escape(entry.identity.schema_version) << "\",\n";
    oss << "    \"gpu_name\": \"" << detail::json_escape(entry.identity.gpu_name) << "\",\n";
    oss << "    \"sm_arch\": \"" << detail::json_escape(entry.identity.sm_arch) << "\",\n";
    oss << "    \"vram_or_unified_mib\": " << entry.identity.vram_or_unified_mib << ",\n";
    oss << "    \"unified_memory\": " << (entry.identity.unified_memory ? "true" : "false") << ",\n";
    oss << "    \"model_name\": \"" << detail::json_escape(entry.identity.model_name) << "\",\n";
    oss << "    \"weights_hash\": \"" << detail::json_escape(entry.identity.weights_hash) << "\",\n";
    oss << "    \"git_sha\": \"" << detail::json_escape(entry.identity.git_sha) << "\",\n";
    oss << "    \"toolchain_version\": \"" << detail::json_escape(entry.identity.toolchain_version) << "\"\n";
    oss << "  },\n";
    oss << "  \"candidate\": {\n";
    oss << "    \"pf_chunk\": " << entry.candidate.pf_chunk << ",\n";
    oss << "    \"grouped_moe_mode\": \"" << grouped_moe_mode_name(entry.candidate.grouped_moe_mode) << "\",\n";
    oss << "    \"tile_shape\": \"" << tile_shape_name(entry.candidate.tile_shape) << "\",\n";
    oss << "    \"verify_width\": " << entry.candidate.verify_width << ",\n";
    oss << "    \"spec_mode\": \"" << spec_mode_name(entry.candidate.spec_mode) << "\",\n";
    oss << "    \"cpu_threads\": " << entry.candidate.cpu_threads << ",\n";
    oss << "    \"vram_budget_mb\": " << entry.candidate.vram_budget_mb << ",\n";
    oss << "    \"ram_budget_mb\": " << entry.candidate.ram_budget_mb << "\n";
    oss << "  },\n";
    oss << "  \"baseline_metrics\": {\n";
    oss << "    \"throughput_tps\": " << entry.baseline_metrics.throughput_tps << ",\n";
    oss << "    \"p95_latency_ms\": " << entry.baseline_metrics.p95_latency_ms << ",\n";
    oss << "    \"correctness_ok\": " << (entry.baseline_metrics.correctness_ok ? "true" : "false") << ",\n";
    oss << "    \"peak_vram_mb\": " << entry.baseline_metrics.peak_vram_mb << ",\n";
    oss << "    \"peak_ram_mb\": " << entry.baseline_metrics.peak_ram_mb << ",\n";
    oss << "    \"peak_cpu_threads\": " << entry.baseline_metrics.peak_cpu_threads << "\n";
    oss << "  },\n";
    oss << "  \"tuned_metrics\": {\n";
    oss << "    \"throughput_tps\": " << entry.tuned_metrics.throughput_tps << ",\n";
    oss << "    \"p95_latency_ms\": " << entry.tuned_metrics.p95_latency_ms << ",\n";
    oss << "    \"correctness_ok\": " << (entry.tuned_metrics.correctness_ok ? "true" : "false") << ",\n";
    oss << "    \"peak_vram_mb\": " << entry.tuned_metrics.peak_vram_mb << ",\n";
    oss << "    \"peak_ram_mb\": " << entry.tuned_metrics.peak_ram_mb << ",\n";
    oss << "    \"peak_cpu_threads\": " << entry.tuned_metrics.peak_cpu_threads << "\n";
    oss << "  }\n";
    oss << "}\n";
    return oss.str();
}

namespace detail {

inline bool parse_metrics_obj(MiniJsonParser& p, AutotuneEvalMetrics& m) {
    if (!p.consume('{')) return false;
    if (p.consume('}')) return true;
    while (true) {
        std::string key;
        if (!p.parse_string(key) || !p.consume(':')) return false;
        double num = 0.0;
        bool b = false;
        if (key == "throughput_tps") {
            if (!p.parse_number(m.throughput_tps)) return false;
        } else if (key == "p95_latency_ms") {
            if (!p.parse_number(m.p95_latency_ms)) return false;
        } else if (key == "correctness_ok") {
            if (!p.parse_bool(b)) return false;
            m.correctness_ok = b;
        } else if (key == "peak_vram_mb") {
            if (!p.parse_number(num)) return false;
            m.peak_vram_mb = static_cast<int>(std::llround(num));
        } else if (key == "peak_ram_mb") {
            if (!p.parse_number(num)) return false;
            m.peak_ram_mb = static_cast<int>(std::llround(num));
        } else if (key == "peak_cpu_threads") {
            if (!p.parse_number(num)) return false;
            m.peak_cpu_threads = static_cast<int>(std::llround(num));
        } else {
            if (!p.skip_value()) return false;
        }
        if (p.consume('}')) return true;
        if (!p.consume(',')) return false;
    }
}

inline bool parse_identity_obj(MiniJsonParser& p, AutotuneIdentity& id) {
    if (!p.consume('{')) return false;
    if (p.consume('}')) return true;
    while (true) {
        std::string key;
        if (!p.parse_string(key) || !p.consume(':')) return false;
        double num = 0.0;
        bool b = false;
        if (key == "schema_version") {
            if (!p.parse_string(id.schema_version)) return false;
        } else if (key == "gpu_name") {
            if (!p.parse_string(id.gpu_name)) return false;
        } else if (key == "sm_arch") {
            if (!p.parse_string(id.sm_arch)) return false;
        } else if (key == "vram_or_unified_mib") {
            if (!p.parse_number(num)) return false;
            id.vram_or_unified_mib = static_cast<int>(std::llround(num));
        } else if (key == "unified_memory") {
            if (!p.parse_bool(b)) return false;
            id.unified_memory = b;
        } else if (key == "model_name") {
            if (!p.parse_string(id.model_name)) return false;
        } else if (key == "weights_hash") {
            if (!p.parse_string(id.weights_hash)) return false;
        } else if (key == "git_sha") {
            if (!p.parse_string(id.git_sha)) return false;
        } else if (key == "toolchain_version") {
            if (!p.parse_string(id.toolchain_version)) return false;
        } else {
            if (!p.skip_value()) return false;
        }
        if (p.consume('}')) return true;
        if (!p.consume(',')) return false;
    }
}

inline bool parse_candidate_obj(MiniJsonParser& p, AutotuneCandidate& c) {
    if (!p.consume('{')) return false;
    if (p.consume('}')) return true;
    while (true) {
        std::string key;
        if (!p.parse_string(key) || !p.consume(':')) return false;
        double num = 0.0;
        std::string str;
        if (key == "pf_chunk") {
            if (!p.parse_number(num)) return false;
            c.pf_chunk = static_cast<int>(std::llround(num));
        } else if (key == "grouped_moe_mode") {
            if (!p.parse_string(str) || !parse_grouped_moe_mode(str, c.grouped_moe_mode)) return false;
        } else if (key == "tile_shape") {
            if (!p.parse_string(str) || !parse_tile_shape(str, c.tile_shape)) return false;
        } else if (key == "verify_width") {
            if (!p.parse_number(num)) return false;
            c.verify_width = static_cast<int>(std::llround(num));
        } else if (key == "spec_mode") {
            if (!p.parse_string(str) || !parse_spec_mode(str, c.spec_mode)) return false;
        } else if (key == "cpu_threads") {
            if (!p.parse_number(num)) return false;
            c.cpu_threads = static_cast<int>(std::llround(num));
        } else if (key == "vram_budget_mb") {
            if (!p.parse_number(num)) return false;
            c.vram_budget_mb = static_cast<int>(std::llround(num));
        } else if (key == "ram_budget_mb") {
            if (!p.parse_number(num)) return false;
            c.ram_budget_mb = static_cast<int>(std::llround(num));
        } else {
            if (!p.skip_value()) return false;
        }
        if (p.consume('}')) return true;
        if (!p.consume(',')) return false;
    }
}

} // namespace detail

inline bool parse_cache_json(const std::string& json_text, AutotuneCacheEntry& out) {
    detail::MiniJsonParser p{json_text, 0};
    out = AutotuneCacheEntry{};
    if (!p.consume('{')) return false;
    bool has_identity = false;
    bool has_candidate = false;
    if (p.consume('}')) return false;
    while (true) {
        std::string key;
        if (!p.parse_string(key) || !p.consume(':')) return false;
        if (key == "schema_version") {
            if (!p.parse_string(out.schema_version)) return false;
        } else if (key == "cache_key") {
            if (!p.parse_string(out.cache_key)) return false;
        } else if (key == "accepted") {
            if (!p.parse_bool(out.accepted)) return false;
        } else if (key == "tune_wall_seconds") {
            if (!p.parse_number(out.tune_wall_seconds)) return false;
        } else if (key == "identity") {
            if (!detail::parse_identity_obj(p, out.identity)) return false;
            has_identity = true;
        } else if (key == "candidate") {
            if (!detail::parse_candidate_obj(p, out.candidate)) return false;
            has_candidate = true;
        } else if (key == "baseline_metrics") {
            if (!detail::parse_metrics_obj(p, out.baseline_metrics)) return false;
        } else if (key == "tuned_metrics") {
            if (!detail::parse_metrics_obj(p, out.tuned_metrics)) return false;
        } else {
            if (!p.skip_value()) return false;
        }
        if (p.consume('}')) break;
        if (!p.consume(',')) return false;
    }
    p.skip_ws();
    return has_identity && has_candidate && p.pos == json_text.size();
}

inline CacheLoadStatus validate_cache_entry(
    const AutotuneCacheEntry& entry,
    const AutotuneIdentity& expected_identity
) {
    if (entry.schema_version != AutotuneIdentity::kCurrentSchemaVersion ||
        entry.identity.schema_version != AutotuneIdentity::kCurrentSchemaVersion ||
        entry.identity.schema_version != expected_identity.schema_version) {
        return CacheLoadStatus::INVALIDATED_SCHEMA;
    }
    if (!entry.identity.hardware_matches(expected_identity)) {
        return CacheLoadStatus::INVALIDATED_HARDWARE;
    }
    if (!entry.identity.model_matches(expected_identity)) {
        return CacheLoadStatus::INVALIDATED_MODEL;
    }
    if (!entry.identity.build_matches(expected_identity)) {
        return CacheLoadStatus::INVALIDATED_BUILD;
    }
    const std::string expected_key = expected_identity.compute_cache_key();
    if (entry.cache_key != expected_key) {
        return CacheLoadStatus::INVALIDATED_KEY;
    }
    if (!entry.accepted) {
        return CacheLoadStatus::REJECTED_ENTRY;
    }
    return CacheLoadStatus::HIT;
}

inline bool save_cache_file(const std::string& path, AutotuneCacheEntry entry) {
    const char* env = std::getenv("ZAKO_NO_NVME_WRITES");
    if (env != nullptr && std::string(env) != "0") {
        const bool is_ramfs =
            (path.rfind("/dev/shm/", 0) == 0) || (path.rfind("/run/", 0) == 0);
        if (!is_ramfs) {
            return false;
        }
    }
    if (entry.cache_key.empty()) {
        entry.cache_key = entry.identity.compute_cache_key();
    }
    std::ofstream ofs(path, std::ios::out | std::ios::trunc);
    if (!ofs.is_open()) return false;
    ofs << serialize_cache_json(entry);
    return ofs.good();
}

inline bool load_cache_file(
    const std::string& path,
    const AutotuneIdentity& expected_identity,
    AutotuneCacheEntry& out_entry,
    CacheLoadStatus& out_status
) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        out_status = CacheLoadStatus::NOT_FOUND;
        return false;
    }
    std::ostringstream buffer;
    buffer << ifs.rdbuf();
    if (!parse_cache_json(buffer.str(), out_entry)) {
        out_status = CacheLoadStatus::PARSE_ERROR;
        return false;
    }
    out_status = validate_cache_entry(out_entry, expected_identity);
    return out_status == CacheLoadStatus::HIT;
}

// Resolve final candidate with strict precedence:
//   explicit overrides > valid cache (if ZAKO_AUTOTUNE=1) > deterministic safe defaults,
//   all clamped to engine_contracts.hpp + hw_detect.hpp hard caps.
inline AutotuneCandidate resolve_effective_candidate(
    AutotuneMode mode,
    BackendProfile profile,
    const HardwareCapabilityPlan& plan,
    const MemoryBudgetContract& contract,
    const AutotuneIdentity& identity,
    const AutotuneCacheEntry* cached_entry,
    const AutotuneOverrides& overrides,
    bool* used_cache = nullptr
) {
    if (used_cache) *used_cache = false;
    AutotuneCandidate c = default_candidate_for_profile(profile, plan, contract);

    if (mode == AutotuneMode::ENABLED && cached_entry != nullptr) {
        if (validate_cache_entry(*cached_entry, identity) == CacheLoadStatus::HIT &&
            validate_candidate_against_contract(cached_entry->candidate, plan, contract)) {
            c = cached_entry->candidate;
            if (used_cache) *used_cache = true;
        }
    }

    // Explicit knob overrides ALWAYS win over cache and defaults
    if (overrides.pf_chunk.has_value())         c.pf_chunk         = *overrides.pf_chunk;
    if (overrides.grouped_moe_mode.has_value()) c.grouped_moe_mode = *overrides.grouped_moe_mode;
    if (overrides.tile_shape.has_value())       c.tile_shape       = *overrides.tile_shape;
    if (overrides.spec_mode.has_value())        c.spec_mode        = *overrides.spec_mode;
    if (overrides.verify_width.has_value())     c.verify_width     = *overrides.verify_width;
    if (overrides.cpu_threads.has_value())      c.cpu_threads      = *overrides.cpu_threads;

    return clamp_candidate_to_contract(c, plan, contract);
}

} // namespace bw_contract
