#pragma once
// Verify-T override policy shared by init and adaptive decode updates.
// Precedence: explicit CLI value > ZAKO_DF_VERIFY_T > BW_VERIFY_T.
// Invalid or out-of-range values are ignored so built-in defaults stay unchanged.

#include <algorithm>
#include <cstdlib>
#include <optional>

namespace zako {

inline std::optional<int> parse_verify_T(const char* raw) {
    if (raw == nullptr || *raw == '\0') return std::nullopt;
    char* end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (end == raw) return std::nullopt;
    while (*end == ' ' || *end == '\t') ++end;
    if (*end != '\0' || v < 2 || v > 8) return std::nullopt;
    return static_cast<int>(v);
}

inline std::optional<int> explicit_verify_T(std::optional<int> cli,
                                           const char* zako_env,
                                           const char* bw_env) {
    if (cli && *cli >= 2 && *cli <= 8) return cli;
    if (const auto v = parse_verify_T(zako_env)) return v;
    return parse_verify_T(bw_env);
}

inline std::optional<int> explicit_verify_T(std::optional<int> cli = std::nullopt) {
    return explicit_verify_T(cli, std::getenv("ZAKO_DF_VERIFY_T"), std::getenv("BW_VERIFY_T"));
}

inline std::optional<int> explicit_verify_T(bool cli_explicit, int cli_value) {
    return explicit_verify_T(cli_explicit ? std::optional<int>(cli_value) : std::nullopt);
}

// Adaptive tuning may only change verify-T when no explicit override is set.
inline int adaptive_verify_T(std::optional<int> explicit_v, int recommended, int max_verify_T) {
    if (explicit_v) return *explicit_v;
    return std::clamp(recommended, 2, std::min(8, max_verify_T));
}

// Adaptive AR (zero draft) may suppress DFlash only when nothing explicit is set.
inline bool adaptive_zero_draft(std::optional<int> explicit_v, int recommended_k) {
    return !explicit_v && recommended_k == 0;
}

}  // namespace zako
