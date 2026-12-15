#pragma once
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace bw_contract {

enum class ServeCommandKind {
    EMPTY,
    QUIT,
    PING,
    FREEZE_RESIDENCY,
    GEN,
};

enum class ServeParseError {
    OK = 0,
    UNKNOWN_COMMAND,
    MALFORMED_GEN,
    MALFORMED_FREEZE,
    INVALID_MAX_NEW,
    INVALID_STOPS_CSV,
    INVALID_PROMPT_CSV,
    EMPTY_PROMPT,
    INVALID_KV_PARAM,
};

inline const char* serve_parse_error_name(ServeParseError err) {
    switch (err) {
        case ServeParseError::OK:                 return "ok";
        case ServeParseError::UNKNOWN_COMMAND:    return "unknown_command";
        case ServeParseError::MALFORMED_GEN:      return "malformed_gen";
        case ServeParseError::MALFORMED_FREEZE:   return "malformed_freeze";
        case ServeParseError::INVALID_MAX_NEW:    return "invalid_max_new";
        case ServeParseError::INVALID_STOPS_CSV:  return "invalid_stops_csv";
        case ServeParseError::INVALID_PROMPT_CSV: return "invalid_prompt_csv";
        case ServeParseError::EMPTY_PROMPT:       return "empty_prompt";
        case ServeParseError::INVALID_KV_PARAM:   return "invalid_kv_param";
    }
    return "unknown";
}

struct ServeSamplingParams {
    float    temperature        = 0.0f;
    float    think_temperature  = -1.0f;   // < 0 disables phase-split
    float    top_p              = 1.0f;
    int      top_k              = 0;
    float    min_p              = 0.0f;
    float    presence_penalty   = 0.0f;
    float    frequency_penalty  = 0.0f;
    float    repetition_penalty = 1.0f;
    uint64_t seed               = 42ULL;
    bool     structured         = false;
    std::string grammar_mode    = "none";  // none | json_object | json_value
    std::vector<std::string> schema_keys;  // optional top-level JSON schema keys
    int      start_in_think     = -1;      // -1 auto-detect from prompt, 0 false, 1 true
    int64_t  think_start_id     = 248068;  // Qwen4 <think>
    int64_t  think_end_id       = 248069;  // Qwen4 </think>

    float effective_temperature(bool in_think) const {
        return (in_think && think_temperature >= 0.0f) ? think_temperature : temperature;
    }

    bool detect_in_think_from_prompt(const std::vector<int64_t>& prompt_ids) const {
        if (start_in_think >= 0) return start_in_think != 0;
        bool in_think = false;
        for (int64_t id : prompt_ids) {
            if (id == think_start_id)    in_think = true;
            else if (id == think_end_id) in_think = false;
        }
        return in_think;
    }

    void update_think_state(bool& in_think, int64_t tok) const {
        if (tok == think_start_id)    in_think = true;
        else if (tok == think_end_id) in_think = false;
    }
};

struct ServeRequest {
    ServeCommandKind     kind              = ServeCommandKind::EMPTY;
    std::string          mode;
    int                  max_new           = 0;
    bool                 use_default_stops = true;
    std::vector<int64_t> stop_ids;
    std::vector<int64_t> prompt_ids;
    ServeSamplingParams  sampling{};
    bool                 freeze_residency  = false;
    std::string          ping_payload;
};

namespace detail {

inline bool parse_strict_i64(const std::string& s, int64_t& out) {
    if (s.empty()) return false;
    if (std::isspace(static_cast<unsigned char>(s[0]))) return false;
    char* end = nullptr;
    errno = 0;
    long long v = std::strtoll(s.c_str(), &end, 10);
    if (errno == ERANGE || end == s.c_str() || *end != '\0') return false;
    out = static_cast<int64_t>(v);
    return true;
}

inline bool parse_strict_u64(const std::string& s, uint64_t& out) {
    if (s.empty() || s[0] == '-' || std::isspace(static_cast<unsigned char>(s[0]))) return false;
    char* end = nullptr;
    errno = 0;
    unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (errno == ERANGE || end == s.c_str() || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

inline bool parse_strict_float(const std::string& s, float& out) {
    if (s.empty() || std::isspace(static_cast<unsigned char>(s[0]))) return false;
    char* end = nullptr;
    errno = 0;
    float v = std::strtof(s.c_str(), &end);
    if (errno == ERANGE || end == s.c_str() || *end != '\0') return false;
    if (!std::isfinite(v)) return false;
    out = v;
    return true;
}

inline std::string trim_line(std::string line) {
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' ||
                             line.back() == ' '  || line.back() == '\t')) {
        line.pop_back();
    }
    size_t start = 0;
    while (start < line.size() && (line[start] == ' ' || line[start] == '\t')) {
        ++start;
    }
    if (start > 0) line.erase(0, start);
    return line;
}

} // namespace detail

// Strict CSV integer parser for prompt and stop token ID lists.
// Rejects empty items ("1,,2", ",1", "1,"), non-digits, and negative IDs (when allow_negative=false).
inline bool parse_i64_csv_strict(
    const std::string& csv,
    std::vector<int64_t>& out,
    bool allow_negative = false) {

    out.clear();
    if (csv.empty()) return false;

    size_t pos = 0;
    while (true) {
        size_t comma = csv.find(',', pos);
        std::string tok = (comma == std::string::npos)
            ? csv.substr(pos)
            : csv.substr(pos, comma - pos);
        int64_t val = 0;
        if (!detail::parse_strict_i64(tok, val)) {
            out.clear();
            return false;
        }
        if (!allow_negative && val < 0) {
            out.clear();
            return false;
        }
        out.push_back(val);
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return !out.empty();
}

// Normalize spec decoding mode across zako-core and zako-lamq14.
inline bool normalize_spec_mode(
    const std::string& raw_mode,
    const std::string& default_mode,
    std::string& normalized_out) {

    std::string m = (raw_mode == "auto" || raw_mode == "default") ? default_mode : raw_mode;
    if (m == "dflash") m = "dflash2";
    if (m == "nospec" || m == "dflash2" || m == "lookup" || m == "hybrid" || m == "hybrid-copy") {
        normalized_out = m;
        return true;
    }
    return false;
}

// Shared --serve-stdin line parser for both zako-core and zako-lamq14.
// Supports:
//   QUIT
//   PING [payload]
//   FREEZE_RESIDENCY <0|1>
//   GEN <mode> <max_new> <stops_csv|-> <prompt_csv> [temp=.. top_p=.. top_k=.. min_p=.. pres=.. freq=.. rep=.. seed=.. structured=0|1 grammar=none|json_object|json_value schema_keys=k1,k2]
inline ServeParseError parse_serve_stdin_line(
    const std::string& raw_line,
    ServeRequest& out,
    const ServeSamplingParams& defaults = ServeSamplingParams{},
    bool strict_kv = true) {

    out = ServeRequest{};
    out.sampling = defaults;

    const std::string line = detail::trim_line(raw_line);
    if (line.empty()) {
        out.kind = ServeCommandKind::EMPTY;
        return ServeParseError::OK;
    }

    std::istringstream iss(line);
    std::string cmd;
    if (!(iss >> cmd)) {
        out.kind = ServeCommandKind::EMPTY;
        return ServeParseError::OK;
    }

    if (cmd == "QUIT") {
        out.kind = ServeCommandKind::QUIT;
        return ServeParseError::OK;
    }

    if (cmd == "PING") {
        out.kind = ServeCommandKind::PING;
        std::string rest;
        std::getline(iss, rest);
        out.ping_payload = detail::trim_line(rest);
        return ServeParseError::OK;
    }

    if (cmd == "FREEZE_RESIDENCY") {
        std::string flag;
        std::string extra;
        if (!(iss >> flag) || (iss >> extra)) {
            return ServeParseError::MALFORMED_FREEZE;
        }
        if (flag == "0" || flag == "false") {
            out.kind = ServeCommandKind::FREEZE_RESIDENCY;
            out.freeze_residency = false;
            return ServeParseError::OK;
        }
        if (flag == "1" || flag == "true") {
            out.kind = ServeCommandKind::FREEZE_RESIDENCY;
            out.freeze_residency = true;
            return ServeParseError::OK;
        }
        return ServeParseError::MALFORMED_FREEZE;
    }

    if (cmd != "GEN") {
        return ServeParseError::UNKNOWN_COMMAND;
    }

    std::string req_mode, max_new_str, stops_csv, prompt_csv;
    if (!(iss >> req_mode >> max_new_str >> stops_csv >> prompt_csv)) {
        return ServeParseError::MALFORMED_GEN;
    }

    int64_t max_new_64 = 0;
    if (!detail::parse_strict_i64(max_new_str, max_new_64) ||
        max_new_64 < 1 || max_new_64 > std::numeric_limits<int>::max()) {
        return ServeParseError::INVALID_MAX_NEW;
    }

    out.kind    = ServeCommandKind::GEN;
    out.mode    = req_mode;
    out.max_new = static_cast<int>(max_new_64);

    if (stops_csv == "-") {
        out.use_default_stops = true;
        out.stop_ids.clear();
    } else {
        out.use_default_stops = false;
        if (!parse_i64_csv_strict(stops_csv, out.stop_ids, false)) {
            return ServeParseError::INVALID_STOPS_CSV;
        }
    }

    if (!parse_i64_csv_strict(prompt_csv, out.prompt_ids, false)) {
        return ServeParseError::INVALID_PROMPT_CSV;
    }
    if (out.prompt_ids.empty()) {
        return ServeParseError::EMPTY_PROMPT;
    }

    std::string kv;
    while (iss >> kv) {
        auto eq = kv.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 >= kv.size()) {
            if (strict_kv) return ServeParseError::INVALID_KV_PARAM;
            continue;
        }
        const std::string k = kv.substr(0, eq);
        const std::string v = kv.substr(eq + 1);

        if (k == "temp") {
            float f = 0.0f;
            if (!detail::parse_strict_float(v, f) || f < 0.0f) {
                if (strict_kv) return ServeParseError::INVALID_KV_PARAM;
            } else {
                out.sampling.temperature = f;
            }
        } else if (k == "think_temp") {
            float f = 0.0f;
            if (!detail::parse_strict_float(v, f) || f < 0.0f) {
                if (strict_kv) return ServeParseError::INVALID_KV_PARAM;
            } else {
                out.sampling.think_temperature = f;
            }
        } else if (k == "in_think") {
            if (v == "1" || v == "true") {
                out.sampling.start_in_think = 1;
            } else if (v == "0" || v == "false") {
                out.sampling.start_in_think = 0;
            } else if (strict_kv) {
                return ServeParseError::INVALID_KV_PARAM;
            }
        } else if (k == "top_p") {
            float f = 1.0f;
            if (!detail::parse_strict_float(v, f) || f <= 0.0f || f > 1.0f) {
                if (strict_kv) return ServeParseError::INVALID_KV_PARAM;
            } else {
                out.sampling.top_p = f;
            }
        } else if (k == "top_k") {
            int64_t iv = 0;
            if (!detail::parse_strict_i64(v, iv) || iv < 0 || iv > std::numeric_limits<int>::max()) {
                if (strict_kv) return ServeParseError::INVALID_KV_PARAM;
            } else {
                out.sampling.top_k = static_cast<int>(iv);
            }
        } else if (k == "min_p") {
            float f = 0.0f;
            if (!detail::parse_strict_float(v, f) || f < 0.0f || f > 1.0f) {
                if (strict_kv) return ServeParseError::INVALID_KV_PARAM;
            } else {
                out.sampling.min_p = f;
            }
        } else if (k == "pres") {
            float f = 0.0f;
            if (!detail::parse_strict_float(v, f)) {
                if (strict_kv) return ServeParseError::INVALID_KV_PARAM;
            } else {
                out.sampling.presence_penalty = f;
            }
        } else if (k == "freq") {
            float f = 0.0f;
            if (!detail::parse_strict_float(v, f)) {
                if (strict_kv) return ServeParseError::INVALID_KV_PARAM;
            } else {
                out.sampling.frequency_penalty = f;
            }
        } else if (k == "rep") {
            float f = 1.0f;
            if (!detail::parse_strict_float(v, f) || f <= 0.0f) {
                if (strict_kv) return ServeParseError::INVALID_KV_PARAM;
            } else {
                out.sampling.repetition_penalty = f;
            }
        } else if (k == "seed") {
            uint64_t sv = 0;
            if (!detail::parse_strict_u64(v, sv)) {
                if (strict_kv) return ServeParseError::INVALID_KV_PARAM;
            } else {
                out.sampling.seed = sv;
            }
        } else if (k == "structured") {
            if (v == "1" || v == "true") {
                out.sampling.structured = true;
            } else if (v == "0" || v == "false") {
                out.sampling.structured = false;
            } else if (strict_kv) {
                return ServeParseError::INVALID_KV_PARAM;
            }
        } else if (k == "grammar" || k == "grammar_mode") {
            if (v == "none" || v == "json_object" || v == "json_value") {
                out.sampling.grammar_mode = v;
            } else if (strict_kv) {
                return ServeParseError::INVALID_KV_PARAM;
            }
        } else if (k == "schema_keys") {
            out.sampling.schema_keys.clear();
            size_t pos = 0;
            bool ok = true;
            while (pos <= v.size()) {
                size_t comma = v.find(',', pos);
                std::string key = (comma == std::string::npos) ? v.substr(pos) : v.substr(pos, comma - pos);
                if (key.empty()) {
                    ok = false;
                    break;
                }
                out.sampling.schema_keys.push_back(key);
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
            if (!ok) {
                out.sampling.schema_keys.clear();
                if (strict_kv) return ServeParseError::INVALID_KV_PARAM;
            }
        } else {
            if (strict_kv) return ServeParseError::INVALID_KV_PARAM;
        }
    }

    return ServeParseError::OK;
}

} // namespace bw_contract
