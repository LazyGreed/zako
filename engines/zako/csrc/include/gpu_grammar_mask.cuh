#pragma once
// GPU-side Constrained Top-64 Kernel, Incremental JSON Grammar State Machine,
// and 2-4 Slot Continuous Batching State Manager for Zako engines.

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "serve_protocol.hpp"

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace zako_grammar {

// ============================================================================
// 1. GPU-Side Constrained Top-64 Reduction Kernel
//    Hooks directly into Phase 1's 2-stage GPU Top-64 design: masks disallowed
//    vocabulary logits to -INFINITY BEFORE warp/block reduction so zero
//    full-vocab D2H transfer is ever required.
// ============================================================================
static constexpr int kConstrainedTopKMax    = 64;
static constexpr int kConstrainedTopKBlocks = 64;

#if defined(__CUDACC__)

__device__ __forceinline__ bool constrained_topk_better(
    float v1, int32_t i1, float v2, int32_t i2) {
    return (v1 > v2) || (v1 == v2 && i1 < i2);
}

// Grid: (kConstrainedTopKBlocks, B), Block: 256
// When allow_bitmask != nullptr, each row b has (vocab_size + 31) / 32 uint32 words.
// Disallowed tokens are masked to -INFINITY (with sentinel idx 0x7fffffff) before selection.
__global__ void topk64_constrained_stage1_kernel(
    const float*    __restrict__ logits,        // [B, vocab_size]
    const uint32_t* __restrict__ allow_bitmask, // nullptr or [B, (vocab_size + 31) / 32]
    float*          __restrict__ stage1_vals,   // [B, kConstrainedTopKBlocks * K]
    int32_t*        __restrict__ stage1_idxs,   // [B, kConstrainedTopKBlocks * K]
    int vocab_size,
    int K)
{
    const int b    = blockIdx.y;
    const int blk  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    const float* row = logits + static_cast<int64_t>(b) * vocab_size;
    const int mask_words = (vocab_size + 31) >> 5;
    const uint32_t* mask_row = allow_bitmask
        ? (allow_bitmask + static_cast<int64_t>(b) * mask_words)
        : nullptr;

    const int slice_len = (vocab_size + kConstrainedTopKBlocks - 1) / kConstrainedTopKBlocks;
    const int start = blk * slice_len;
    const int end   = min(vocab_size, start + slice_len);

    // Up to 24 registers/thread handles vocab_size up to 64 * 256 * 24 = 393,216
    // (Gemma 4 = 262,144 -> 16/thread; Qwen 4 = 248,320 -> 16/thread).
    constexpr int kMaxReg = 24;
    float   rv[kMaxReg];
    int32_t ri[kMaxReg];
    int count = 0;
    for (int idx = start + tid; idx < end && count < kMaxReg; idx += 256) {
        bool allowed = (mask_row == nullptr) ||
                       (((mask_row[idx >> 5] >> (idx & 31)) & 1u) != 0u);
        if (allowed) {
            rv[count] = row[idx];
            ri[count] = idx;
        } else {
            rv[count] = -INFINITY;
            ri[count] = 0x7fffffff;
        }
        count++;
    }

    __shared__ float   s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_win_idx;

    const int64_t out_base = (static_cast<int64_t>(b) * kConstrainedTopKBlocks + blk) * K;
    for (int k = 0; k < K; ++k) {
        float   bv    = -INFINITY;
        int32_t bi    = 0x7fffffff;
        int     bslot = -1;
        for (int r = 0; r < count; ++r) {
            if (constrained_topk_better(rv[r], ri[r], bv, bi)) {
                bv    = rv[r];
                bi    = ri[r];
                bslot = r;
            }
        }
        // Warp reduction
        for (int off = 16; off > 0; off >>= 1) {
            float   ov = __shfl_down_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (constrained_topk_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_wv[wid] = bv;
            s_wi[wid] = bi;
        }
        __syncthreads();

        if (wid == 0) {
            float   fv = (lane < 8) ? s_wv[lane] : -INFINITY;
            int32_t fi = (lane < 8) ? s_wi[lane] : 0x7fffffff;
            for (int off = 4; off > 0; off >>= 1) {
                float   ov = __shfl_down_sync(0xffffffffu, fv, off);
                int32_t oi = __shfl_down_sync(0xffffffffu, fi, off);
                if (constrained_topk_better(ov, oi, fv, fi)) {
                    fv = ov;
                    fi = oi;
                }
            }
            if (lane == 0) {
                stage1_vals[out_base + k] = fv;
                stage1_idxs[out_base + k] = fi;
                s_win_idx = fi;
            }
        }
        __syncthreads();

        if (bslot >= 0 && ri[bslot] == s_win_idx && s_win_idx != 0x7fffffff) {
            rv[bslot] = -INFINITY;
            ri[bslot] = 0x7fffffff;
        }
    }
}

// Grid: (B), Block: 256
// Merges kConstrainedTopKBlocks * K (<= 4096) candidates into exact sorted Top-K per row.
// Unfilled slots (when fewer than K tokens are allowed) emit val = -INFINITY, idx = -1.
__global__ void topk64_constrained_stage2_kernel(
    const float*   __restrict__ stage1_vals, // [B, kConstrainedTopKBlocks * K]
    const int32_t* __restrict__ stage1_idxs, // [B, kConstrainedTopKBlocks * K]
    float*         __restrict__ out_vals,    // [B, K]
    int32_t*       __restrict__ out_idxs,    // [B, K]
    int K)
{
    const int b    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int M    = kConstrainedTopKBlocks * K; // <= 4096 -> <= 16/thread

    const float*   sv = stage1_vals + static_cast<int64_t>(b) * M;
    const int32_t* si = stage1_idxs + static_cast<int64_t>(b) * M;

    constexpr int kMaxReg = 16;
    float   rv[kMaxReg];
    int32_t ri[kMaxReg];
    int count = 0;
    for (int idx = tid; idx < M && count < kMaxReg; idx += 256) {
        rv[count] = sv[idx];
        ri[count] = si[idx];
        count++;
    }

    __shared__ float   s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_win_idx;

    const int64_t out_base = static_cast<int64_t>(b) * K;
    for (int k = 0; k < K; ++k) {
        float   bv    = -INFINITY;
        int32_t bi    = 0x7fffffff;
        int     bslot = -1;
        for (int r = 0; r < count; ++r) {
            if (constrained_topk_better(rv[r], ri[r], bv, bi)) {
                bv    = rv[r];
                bi    = ri[r];
                bslot = r;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float   ov = __shfl_down_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (constrained_topk_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_wv[wid] = bv;
            s_wi[wid] = bi;
        }
        __syncthreads();

        if (wid == 0) {
            float   fv = (lane < 8) ? s_wv[lane] : -INFINITY;
            int32_t fi = (lane < 8) ? s_wi[lane] : 0x7fffffff;
            for (int off = 4; off > 0; off >>= 1) {
                float   ov = __shfl_down_sync(0xffffffffu, fv, off);
                int32_t oi = __shfl_down_sync(0xffffffffu, fi, off);
                if (constrained_topk_better(ov, oi, fv, fi)) {
                    fv = ov;
                    fi = oi;
                }
            }
            if (lane == 0) {
                out_vals[out_base + k] = fv;
                out_idxs[out_base + k] = (fi == 0x7fffffff) ? -1 : fi;
                s_win_idx = fi;
            }
        }
        __syncthreads();

        if (bslot >= 0 && ri[bslot] == s_win_idx && s_win_idx != 0x7fffffff) {
            rv[bslot] = -INFINITY;
            ri[bslot] = 0x7fffffff;
        }
    }
}

inline cudaError_t launch_topk64_constrained(
    const float*    d_logits,        // [batch_size, vocab_size]
    const uint32_t* d_allow_bitmask, // nullptr (unconstrained) or [batch_size, (vocab_size+31)/32]
    float*          d_stage1_vals,   // [batch_size, kConstrainedTopKBlocks * K]
    int32_t*        d_stage1_idxs,   // [batch_size, kConstrainedTopKBlocks * K]
    float*          d_out_vals,      // [batch_size, K]
    int32_t*        d_out_idxs,      // [batch_size, K]
    int vocab_size,
    int K = 64,
    int batch_size = 1,
    cudaStream_t stream = nullptr)
{
    if (vocab_size <= 0 || batch_size <= 0) return cudaErrorInvalidValue;
    if (K < 1) K = 1;
    if (K > kConstrainedTopKMax) K = kConstrainedTopKMax;

    dim3 grid1(kConstrainedTopKBlocks, static_cast<unsigned int>(batch_size));
    topk64_constrained_stage1_kernel<<<grid1, 256, 0, stream>>>(
        d_logits, d_allow_bitmask, d_stage1_vals, d_stage1_idxs, vocab_size, K);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    topk64_constrained_stage2_kernel<<<static_cast<unsigned int>(batch_size), 256, 0, stream>>>(
        d_stage1_vals, d_stage1_idxs, d_out_vals, d_out_idxs, K);
    return cudaGetLastError();
}

// Reusable pinned-host + device bitmask buffer helper (~32 KB per slot for 262K vocab)
class GpuGrammarMaskBuffer {
public:
    GpuGrammarMaskBuffer() = default;
    ~GpuGrammarMaskBuffer() { free_buffers(); }

    GpuGrammarMaskBuffer(const GpuGrammarMaskBuffer&) = delete;
    GpuGrammarMaskBuffer& operator=(const GpuGrammarMaskBuffer&) = delete;

    GpuGrammarMaskBuffer(GpuGrammarMaskBuffer&& o) noexcept
        : vocab_size_(o.vocab_size_),
          mask_words_(o.mask_words_),
          max_slots_(o.max_slots_),
          h_mask_(o.h_mask_),
          d_mask_(o.d_mask_) {
        o.vocab_size_ = 0;
        o.mask_words_ = 0;
        o.max_slots_  = 0;
        o.h_mask_     = nullptr;
        o.d_mask_     = nullptr;
    }

    GpuGrammarMaskBuffer& operator=(GpuGrammarMaskBuffer&& o) noexcept {
        if (this != &o) {
            free_buffers();
            vocab_size_ = o.vocab_size_;
            mask_words_ = o.mask_words_;
            max_slots_  = o.max_slots_;
            h_mask_     = o.h_mask_;
            d_mask_     = o.d_mask_;
            o.vocab_size_ = 0;
            o.mask_words_ = 0;
            o.max_slots_  = 0;
            o.h_mask_     = nullptr;
            o.d_mask_     = nullptr;
        }
        return *this;
    }

    cudaError_t allocate(int vocab_size, int max_slots = 1) {
        free_buffers();
        if (vocab_size <= 0 || max_slots <= 0) return cudaErrorInvalidValue;
        vocab_size_ = vocab_size;
        mask_words_ = (vocab_size + 31) >> 5;
        max_slots_  = max_slots;
        const size_t total_bytes = static_cast<size_t>(max_slots_) * mask_words_ * sizeof(uint32_t);
        cudaError_t err = cudaHostAlloc(&h_mask_, total_bytes, cudaHostAllocDefault);
        if (err != cudaSuccess) {
            free_buffers();
            return err;
        }
        err = cudaMalloc(&d_mask_, total_bytes);
        if (err != cudaSuccess) {
            free_buffers();
            return err;
        }
        std::memset(h_mask_, 0xFF, total_bytes);
        return cudaSuccess;
    }

    void free_buffers() {
        if (h_mask_) {
            cudaFreeHost(h_mask_);
            h_mask_ = nullptr;
        }
        if (d_mask_) {
            cudaFree(d_mask_);
            d_mask_ = nullptr;
        }
        vocab_size_ = 0;
        mask_words_ = 0;
        max_slots_  = 0;
    }

    uint32_t* host_ptr(int slot = 0) {
        return h_mask_ + static_cast<size_t>(slot) * mask_words_;
    }
    const uint32_t* host_ptr(int slot = 0) const {
        return h_mask_ + static_cast<size_t>(slot) * mask_words_;
    }
    uint32_t* device_ptr(int slot = 0) {
        return d_mask_ + static_cast<size_t>(slot) * mask_words_;
    }
    const uint32_t* device_ptr(int slot = 0) const {
        return d_mask_ + static_cast<size_t>(slot) * mask_words_;
    }

    int vocab_size() const { return vocab_size_; }
    int mask_words() const { return mask_words_; }
    int max_slots()  const { return max_slots_; }
    size_t slot_bytes() const { return static_cast<size_t>(mask_words_) * sizeof(uint32_t); }

    cudaError_t upload_async(int slot = 0, cudaStream_t stream = nullptr) {
        if (!h_mask_ || !d_mask_ || slot < 0 || slot >= max_slots_) {
            return cudaErrorInvalidValue;
        }
        return cudaMemcpyAsync(
            device_ptr(slot), host_ptr(slot), slot_bytes(), cudaMemcpyHostToDevice, stream);
    }

    cudaError_t upload_all_async(int num_slots, cudaStream_t stream = nullptr) {
        if (!h_mask_ || !d_mask_ || num_slots <= 0 || num_slots > max_slots_) {
            return cudaErrorInvalidValue;
        }
        return cudaMemcpyAsync(
            d_mask_, h_mask_, static_cast<size_t>(num_slots) * slot_bytes(),
            cudaMemcpyHostToDevice, stream);
    }

private:
    int       vocab_size_ = 0;
    int       mask_words_ = 0;
    int       max_slots_  = 0;
    uint32_t* h_mask_     = nullptr;
    uint32_t* d_mask_     = nullptr;
};

#endif // defined(__CUDACC__)

// ============================================================================
// 2. Fast Incremental JSON Grammar State Machine (JsonGrammarMask)
//    Header-only C++17 RFC 8259 JSON validator + subword bitmask generator.
// ============================================================================
enum class GrammarMode : int {
    NONE             = 0,
    JSON_OBJECT      = 1,
    JSON_VALUE       = 2,
    TOOL_CALL_GEMMA4 = 3,
    TOOL_CALL_QWEN   = 4,
};

inline bool is_tool_call_grammar(GrammarMode mode) {
    return mode == GrammarMode::TOOL_CALL_GEMMA4 || mode == GrammarMode::TOOL_CALL_QWEN;
}

inline GrammarMode grammar_mode_from_u8(uint8_t raw) {
    switch (raw) {
        case 1: return GrammarMode::JSON_OBJECT;
        case 2: return GrammarMode::JSON_VALUE;
        case 3: return GrammarMode::TOOL_CALL_GEMMA4;
        case 4: return GrammarMode::TOOL_CALL_QWEN;
        default: return GrammarMode::NONE;
    }
}

inline GrammarMode parse_grammar_mode_str(const std::string& raw) {
    if (raw == "json_object")      return GrammarMode::JSON_OBJECT;
    if (raw == "json_value")       return GrammarMode::JSON_VALUE;
    if (raw == "tool_call_gemma4") return GrammarMode::TOOL_CALL_GEMMA4;
    if (raw == "tool_call_qwen")   return GrammarMode::TOOL_CALL_QWEN;
    return GrammarMode::NONE;
}

enum class JsonState : uint8_t {
    OBJECT_START = 0,
    OBJECT_KEY,
    OBJECT_COLON,
    OBJECT_VALUE,
    OBJECT_COMMA_OR_END,
    ARRAY_VALUE_OR_END,
    ARRAY_COMMA_OR_END,
    STRING,
    STRING_ESCAPE,
    NUMBER,
    LITERAL,
    GEMMA_BARE_KEY,
    GEMMA_STR_OPEN,
    GEMMA_STR,
    DONE,
};

class JsonGrammarMask {
public:
    static constexpr int kMaxStackDepth = 64;

    struct ParserState {
        JsonState state = JsonState::OBJECT_START;
        // Tool-call wrapper phases (active only when is_tool_call_grammar(mode_)):
        //   0 = inside JSON arguments object
        //   1 = matching prefix literal ("<|call>call:" or "<tool_call>{\"name\":\"")
        //   2 = matching allowed tool name
        //   3 = matching mid literal (Qwen: ",\"arguments\":")
        //   4 = matching suffix literal ("<call|>" or "}</tool_call>")
        //   5 = complete (only EOS or trailing whitespace permitted)
        uint8_t     tool_phase = 0;
        std::string tool_buf;
        uint8_t   stack[kMaxStackDepth]{}; // 0 = object, 1 = array
        int       depth = 0;
        bool      can_close_container = false;
        bool      string_is_key = false;
        int       unicode_hex_remaining = 0;
        uint8_t   num_phase = 0; // 0:minus, 1:zero, 2:int, 3:dot_start, 4:frac, 5:exp_sign, 6:exp_digit_start, 7:exp_digit
        uint8_t   lit_kind  = 0; // 0:true, 1:false, 2:null
        uint8_t   lit_pos   = 0;
        uint8_t   ws_run    = 0; // consecutive structural whitespace bytes (anti-stall guard)
        std::string current_key;
        std::string active_tool;
        std::string active_param;
    };

    enum class ParamType : uint8_t {
        ANY = 0,
        STRING,
        NUMBER,
        BOOL,
        ARRAY,
        OBJECT,
    };
    static constexpr uint8_t kMaxWsRun = 16;

    JsonGrammarMask() = default;

    // Initialize vocabulary table and precompute first-byte buckets + string-safe bitmask.
    void init(const std::vector<std::string>& vocab, const std::vector<int32_t>& eos_token_ids = {}) {
        vocab_ = vocab;
        vocab_size_ = static_cast<int>(vocab_.size());
        mask_words_ = (vocab_size_ + 31) >> 5;
        eos_token_ids_ = eos_token_ids;

        for (auto& bucket : by_first_byte_) bucket.clear();
        string_safe_mask_.assign(static_cast<size_t>(mask_words_), 0u);
        string_special_tokens_.clear();
        is_eos_token_.assign(static_cast<size_t>(vocab_size_), 0u);

        for (int32_t eid : eos_token_ids_) {
            if (eid >= 0 && eid < vocab_size_) {
                is_eos_token_[static_cast<size_t>(eid)] = 1u;
            }
        }

        for (int32_t tid = 0; tid < vocab_size_; ++tid) {
            if (is_eos_token_[static_cast<size_t>(tid)]) {
                continue; // EOS tokens are handled explicitly when JSON is complete
            }
            const std::string& piece = vocab_[static_cast<size_t>(tid)];
            if (piece.empty()) continue;

            unsigned char b0 = static_cast<unsigned char>(piece[0]);
            by_first_byte_[b0].push_back(tid);

            bool simple_str_safe = true;
            for (unsigned char c : piece) {
                if (c < 0x20 || c == '"' || c == '\\') {
                    simple_str_safe = false;
                    break;
                }
            }
            if (simple_str_safe) {
                string_safe_mask_[static_cast<size_t>(tid >> 5)] |= (1u << (tid & 31));
            } else {
                string_special_tokens_.push_back(tid);
            }
        }
        reset(mode_, allowed_top_level_keys_);
    }

    void set_max_depth(int max_depth) {
        max_depth_ = std::max(1, std::min(max_depth, kMaxStackDepth));
    }

    void reset(GrammarMode mode, const std::vector<std::string>& allowed_top_level_keys = {}) {
        mode_ = mode;
        allowed_top_level_keys_.clear();
        tool_param_types_.clear();
        if (is_tool_call_grammar(mode)) {
            for (const auto& raw : allowed_top_level_keys) {
                size_t bar = raw.find('|');
                if (bar == std::string::npos) {
                    if (!raw.empty()) allowed_top_level_keys_.push_back(raw);
                } else {
                    std::string tname = raw.substr(0, bar);
                    if (tname.empty()) continue;
                    allowed_top_level_keys_.push_back(tname);
                    auto& pmap = tool_param_types_[tname];
                    size_t pos = bar + 1;
                    while (pos < raw.size()) {
                        size_t semi = raw.find(';', pos);
                        if (semi == std::string::npos) semi = raw.size();
                        size_t eq = raw.find('=', pos);
                        if (eq != std::string::npos && eq > pos && eq + 1 < semi) {
                            std::string pname = raw.substr(pos, eq - pos);
                            char tc = raw[eq + 1];
                            ParamType pt = ParamType::ANY;
                            if (tc == 's') pt = ParamType::STRING;
                            else if (tc == 'n') pt = ParamType::NUMBER;
                            else if (tc == 'b') pt = ParamType::BOOL;
                            else if (tc == 'a') pt = ParamType::ARRAY;
                            else if (tc == 'o') pt = ParamType::OBJECT;
                            if (pt != ParamType::ANY) pmap[pname] = pt;
                        }
                        if (semi == raw.size()) break;
                        pos = semi + 1;
                    }
                }
            }
        } else {
            allowed_top_level_keys_ = allowed_top_level_keys;
        }
        ps_ = ParserState{};
        if (mode_ == GrammarMode::JSON_OBJECT) {
            ps_.state = JsonState::OBJECT_START;
        } else if (mode_ == GrammarMode::JSON_VALUE) {
            ps_.state = JsonState::OBJECT_VALUE;
        } else if (is_tool_call_grammar(mode_)) {
            ps_.tool_phase = 1;
            ps_.state = JsonState::OBJECT_START;
        } else {
            ps_.state = JsonState::DONE;
        }
    }

    GrammarMode mode() const { return mode_; }
    JsonState   state() const { return ps_.state; }
    int         depth() const { return ps_.depth; }
    int         vocab_size() const { return vocab_size_; }
    int         mask_words() const { return mask_words_; }

    bool is_done() const {
        if (mode_ == GrammarMode::NONE) return false;
        if (is_tool_call_grammar(mode_)) return ps_.tool_phase == 5;
        return ps_.state == JsonState::DONE;
    }

    // True when EOS is legally permitted (JSON value or tool call is structurally complete).
    bool can_finish() const {
        if (mode_ == GrammarMode::NONE) return true;
        if (is_tool_call_grammar(mode_)) return ps_.tool_phase == 5;
        if (ps_.state == JsonState::DONE) return true;
        if (mode_ == GrammarMode::JSON_VALUE && ps_.depth == 0 && ps_.state == JsonState::NUMBER) {
            return ps_.num_phase == 1 || ps_.num_phase == 2 || ps_.num_phase == 4 || ps_.num_phase == 7;
        }
        return false;
    }

    bool can_accept_token(int32_t token_id) const {
        if (token_id < 0 || token_id >= vocab_size_) return false;
        if (mode_ == GrammarMode::NONE) return true;
        if (is_eos_token_[static_cast<size_t>(token_id)]) {
            return can_finish();
        }
        const std::string& piece = vocab_[static_cast<size_t>(token_id)];
        if (piece.empty()) return false;
        ParserState sim = ps_;
        return feed_bytes(sim, piece);
    }

    // Advance state machine by consuming token_id. Returns true if valid transition.
    bool advance(int32_t token_id) {
        if (mode_ == GrammarMode::NONE) return true;
        if (token_id < 0 || token_id >= vocab_size_) return false;
        if (is_eos_token_[static_cast<size_t>(token_id)]) {
            if (!can_finish()) return false;
            ps_.state = JsonState::DONE;
            if (is_tool_call_grammar(mode_)) ps_.tool_phase = 5;
            return true;
        }
        const std::string& piece = vocab_[static_cast<size_t>(token_id)];
        if (piece.empty()) return false;
        ParserState next = ps_;
        if (!feed_bytes(next, piece)) return false;
        ps_ = std::move(next);
        return true;
    }

    // Build exact uint32_t[(vocab_size + 31) / 32] allow-bitmask for current state.
    // Returns number of allowed tokens.
    int build_bitmask(uint32_t* out_mask) const {
        if (vocab_size_ <= 0 || out_mask == nullptr) return 0;

        if (mode_ == GrammarMode::NONE) {
            std::memset(out_mask, 0xFF, static_cast<size_t>(mask_words_) * sizeof(uint32_t));
            int rem = vocab_size_ & 31;
            if (rem != 0) {
                out_mask[mask_words_ - 1] = (1u << rem) - 1u;
            }
            return vocab_size_;
        }

        // Fast path: unconstrained STRING state (handles ~95% of 262K vocab in a single memcpy!)
        const bool key_restricted =
            mode_ == GrammarMode::JSON_OBJECT &&
            ps_.string_is_key && ps_.depth == 1 && !allowed_top_level_keys_.empty();
        if (ps_.tool_phase == 0 && ps_.state == JsonState::STRING && ps_.unicode_hex_remaining == 0 && !key_restricted) {
            std::memcpy(out_mask, string_safe_mask_.data(),
                        static_cast<size_t>(mask_words_) * sizeof(uint32_t));
            int allowed_count = 0;
            for (int w = 0; w < mask_words_; ++w) {
                allowed_count += __builtin_popcount(out_mask[w]);
            }
            for (int32_t tid : string_special_tokens_) {
                ParserState sim = ps_;
                if (feed_bytes(sim, vocab_[static_cast<size_t>(tid)])) {
                    out_mask[tid >> 5] |= (1u << (tid & 31));
                    allowed_count++;
                }
            }
            return allowed_count;
        }

        std::memset(out_mask, 0, static_cast<size_t>(mask_words_) * sizeof(uint32_t));
        int allowed_count = 0;

        std::array<uint8_t, 256> first_ok{};
        compute_allowed_first_bytes(ps_, first_ok);

        for (int b = 0; b < 256; ++b) {
            if (!first_ok[static_cast<size_t>(b)]) continue;
            const auto& bucket = by_first_byte_[static_cast<size_t>(b)];
            for (int32_t tid : bucket) {
                ParserState sim = ps_;
                if (feed_bytes(sim, vocab_[static_cast<size_t>(tid)])) {
                    out_mask[tid >> 5] |= (1u << (tid & 31));
                    allowed_count++;
                }
            }
        }

        if (can_finish()) {
            for (int32_t eid : eos_token_ids_) {
                if (eid >= 0 && eid < vocab_size_) {
                    uint32_t bit = (1u << (eid & 31));
                    if ((out_mask[eid >> 5] & bit) == 0u) {
                        out_mask[eid >> 5] |= bit;
                        allowed_count++;
                    }
                }
            }
        }
        return allowed_count;
    }

private:
    static inline bool is_ws(unsigned char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    }

    static inline bool is_hex(unsigned char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    }

    static inline bool is_ident_start(unsigned char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
    }

    static inline bool is_ident_char(unsigned char c) {
        return is_ident_start(c) || (c >= '0' && c <= '9') || c == '-';
    }

    inline const char* tool_prefix() const {
        return mode_ == GrammarMode::TOOL_CALL_GEMMA4
            ? "<|tool_call>call:"
            : "<tool_call>{\"name\":\"";
    }

    inline const char* tool_mid() const {
        return mode_ == GrammarMode::TOOL_CALL_QWEN ? ",\"arguments\":" : "";
    }

    inline const char* tool_suffix() const {
        return mode_ == GrammarMode::TOOL_CALL_GEMMA4 ? "<tool_call|>" : "}</tool_call>";
    }

    inline unsigned char tool_name_delim() const {
        return mode_ == GrammarMode::TOOL_CALL_GEMMA4 ? '{' : '"';
    }

    inline void after_value(ParserState& s) const {
        if (s.depth <= 0) {
            if (is_tool_call_grammar(mode_)) {
                s.tool_phase = 4;
                s.tool_buf.clear();
            } else {
                s.state = JsonState::DONE;
            }
        } else if (s.stack[s.depth - 1] == 0) {
            s.state = JsonState::OBJECT_COMMA_OR_END;
        } else {
            s.state = JsonState::ARRAY_COMMA_OR_END;
        }
    }

    bool key_prefix_allowed(const std::string& prefix) const {
        for (const auto& k : allowed_top_level_keys_) {
            if (k.size() >= prefix.size() && k.compare(0, prefix.size(), prefix) == 0) {
                return true;
            }
        }
        return false;
    }

    bool key_exact_allowed(const std::string& key) const {
        for (const auto& k : allowed_top_level_keys_) {
            if (k == key) return true;
        }
        return false;
    }

    ParamType expected_param_type(const ParserState& s) const {
        if (!is_tool_call_grammar(mode_) || s.state != JsonState::OBJECT_VALUE || s.depth != 1) {
            return ParamType::ANY;
        }
        if (s.active_tool.empty() || s.active_param.empty()) return ParamType::ANY;
        auto tit = tool_param_types_.find(s.active_tool);
        if (tit == tool_param_types_.end()) return ParamType::ANY;
        auto pit = tit->second.find(s.active_param);
        return (pit != tit->second.end()) ? pit->second : ParamType::ANY;
    }

    bool feed_bytes(ParserState& s, const std::string& piece) const {
        for (unsigned char c : piece) {
            if (!feed_byte(s, c)) return false;
        }
        return true;
    }

    bool feed_byte(ParserState& s, unsigned char c) const {
        if (is_tool_call_grammar(mode_) && s.tool_phase != 0) {
            if (s.tool_phase == 1) {
                const char* lit = tool_prefix();
                const size_t n = std::strlen(lit);
                if (s.tool_buf.size() >= n || static_cast<unsigned char>(lit[s.tool_buf.size()]) != c) {
                    return false;
                }
                s.tool_buf.push_back(static_cast<char>(c));
                if (s.tool_buf.size() == n) {
                    s.tool_phase = 2;
                    s.tool_buf.clear();
                }
                return true;
            }
            if (s.tool_phase == 2) {
                if (c == tool_name_delim()) {
                    bool exact = allowed_top_level_keys_.empty()
                        ? !s.tool_buf.empty()
                        : key_exact_allowed(s.tool_buf);
                    if (!exact) return false;
                    s.active_tool = s.tool_buf;
                    s.tool_buf.clear();
                    if (mode_ == GrammarMode::TOOL_CALL_GEMMA4) {
                        s.tool_phase = 0;
                        s.state = JsonState::OBJECT_START;
                        return feed_byte(s, '{');
                    } else {
                        s.tool_phase = 3;
                        return true;
                    }
                }
                if (c < 0x20 || c == '"' || c == '\\' || c == '{' || c == '}') return false;
                std::string candidate = s.tool_buf;
                candidate.push_back(static_cast<char>(c));
                if (!allowed_top_level_keys_.empty() && !key_prefix_allowed(candidate)) {
                    return false;
                }
                s.tool_buf = std::move(candidate);
                return true;
            }
            if (s.tool_phase == 3) {
                const char* lit = tool_mid();
                const size_t n = std::strlen(lit);
                if (s.tool_buf.size() >= n || static_cast<unsigned char>(lit[s.tool_buf.size()]) != c) {
                    return false;
                }
                s.tool_buf.push_back(static_cast<char>(c));
                if (s.tool_buf.size() == n) {
                    s.tool_phase = 0;
                    s.tool_buf.clear();
                    s.state = JsonState::OBJECT_START;
                }
                return true;
            }
            if (s.tool_phase == 4) {
                const char* lit = tool_suffix();
                const size_t n = std::strlen(lit);
                if (s.tool_buf.size() >= n || static_cast<unsigned char>(lit[s.tool_buf.size()]) != c) {
                    return false;
                }
                s.tool_buf.push_back(static_cast<char>(c));
                if (s.tool_buf.size() == n) {
                    s.tool_phase = 5;
                    s.tool_buf.clear();
                    s.state = JsonState::DONE;
                }
                return true;
            }
            // tool_phase == 5: done
            return is_ws(c);
        }
        if (s.state != JsonState::STRING && s.state != JsonState::STRING_ESCAPE) {
            if (!is_ws(c)) s.ws_run = 0;
        }
        switch (s.state) {
            case JsonState::OBJECT_START:
                if (c == '{') {
                    if (s.depth >= max_depth_) return false;
                    s.stack[s.depth++] = 0;
                    s.state = JsonState::OBJECT_KEY;
                    s.can_close_container = true;
                    return true;
                }
                return false;

            case JsonState::OBJECT_KEY:
                if (is_ws(c)) { if (s.ws_run >= kMaxWsRun) return false; s.ws_run++; return true; }
                if (c == '}') {
                    if (!s.can_close_container || s.depth <= 0 || s.stack[s.depth - 1] != 0) return false;
                    s.depth--;
                    after_value(s);
                    return true;
                }
                if (c == '"') {
                    s.state = JsonState::STRING;
                    s.string_is_key = true;
                    s.unicode_hex_remaining = 0;
                    s.current_key.clear();
                    if (s.depth == 1) s.active_param.clear();
                    return true;
                }
                if (mode_ == GrammarMode::TOOL_CALL_GEMMA4 && is_ident_start(c)) {
                    s.state = JsonState::GEMMA_BARE_KEY;
                    if (s.depth == 1) s.active_param.assign(1, static_cast<char>(c));
                    return true;
                }
                return false;

            case JsonState::OBJECT_COLON:
                if (is_ws(c)) { if (s.ws_run >= kMaxWsRun) return false; s.ws_run++; return true; }
                if (c == ':') {
                    s.state = JsonState::OBJECT_VALUE;
                    return true;
                }
                return false;

            case JsonState::OBJECT_VALUE:
            case JsonState::ARRAY_VALUE_OR_END: {
                if (is_ws(c)) { if (s.ws_run >= kMaxWsRun) return false; s.ws_run++; return true; }
                if (s.state == JsonState::ARRAY_VALUE_OR_END && c == ']') {
                    if (!s.can_close_container || s.depth <= 0 || s.stack[s.depth - 1] != 1) return false;
                    s.depth--;
                    after_value(s);
                    return true;
                }
                const ParamType ptype = expected_param_type(s);
                if (c == '{') {
                    if (ptype != ParamType::ANY && ptype != ParamType::OBJECT) return false;
                    if (s.depth >= max_depth_) return false;
                    s.stack[s.depth++] = 0;
                    s.state = JsonState::OBJECT_KEY;
                    s.can_close_container = true;
                    return true;
                }
                if (c == '[') {
                    if (ptype != ParamType::ANY && ptype != ParamType::ARRAY) return false;
                    if (s.depth >= max_depth_) return false;
                    s.stack[s.depth++] = 1;
                    s.state = JsonState::ARRAY_VALUE_OR_END;
                    s.can_close_container = true;
                    return true;
                }
                if (c == '"') {
                    if (ptype != ParamType::ANY && ptype != ParamType::STRING) return false;
                    s.state = JsonState::STRING;
                    s.string_is_key = false;
                    s.unicode_hex_remaining = 0;
                    return true;
                }
                if (mode_ == GrammarMode::TOOL_CALL_GEMMA4 && c == '<') {
                    if (ptype != ParamType::ANY && ptype != ParamType::STRING) return false;
                    s.state = JsonState::GEMMA_STR_OPEN;
                    s.lit_pos = 1;
                    return true;
                }
                if (c == '-') {
                    if (ptype != ParamType::ANY && ptype != ParamType::NUMBER) return false;
                    s.state = JsonState::NUMBER;
                    s.num_phase = 0;
                    return true;
                }
                if (c == '0') {
                    if (ptype != ParamType::ANY && ptype != ParamType::NUMBER) return false;
                    s.state = JsonState::NUMBER;
                    s.num_phase = 1;
                    return true;
                }
                if (c >= '1' && c <= '9') {
                    if (ptype != ParamType::ANY && ptype != ParamType::NUMBER) return false;
                    s.state = JsonState::NUMBER;
                    s.num_phase = 2;
                    return true;
                }
                if (c == 't') {
                    if (ptype != ParamType::ANY && ptype != ParamType::BOOL) return false;
                    s.state = JsonState::LITERAL;
                    s.lit_kind = 0;
                    s.lit_pos = 1;
                    return true;
                }
                if (c == 'f') {
                    if (ptype != ParamType::ANY && ptype != ParamType::BOOL) return false;
                    s.state = JsonState::LITERAL;
                    s.lit_kind = 1;
                    s.lit_pos = 1;
                    return true;
                }
                if (c == 'n') {
                    if (ptype != ParamType::ANY) return false;
                    s.state = JsonState::LITERAL;
                    s.lit_kind = 2;
                    s.lit_pos = 1;
                    return true;
                }
                return false;
            }

            case JsonState::OBJECT_COMMA_OR_END:
                if (is_ws(c)) { if (s.ws_run >= kMaxWsRun) return false; s.ws_run++; return true; }
                if (c == ',') {
                    s.state = JsonState::OBJECT_KEY;
                    s.can_close_container = false;
                    return true;
                }
                if (c == '}') {
                    if (s.depth <= 0 || s.stack[s.depth - 1] != 0) return false;
                    s.depth--;
                    after_value(s);
                    return true;
                }
                return false;

            case JsonState::ARRAY_COMMA_OR_END:
                if (is_ws(c)) { if (s.ws_run >= kMaxWsRun) return false; s.ws_run++; return true; }
                if (c == ',') {
                    s.state = JsonState::ARRAY_VALUE_OR_END;
                    s.can_close_container = false;
                    return true;
                }
                if (c == ']') {
                    if (s.depth <= 0 || s.stack[s.depth - 1] != 1) return false;
                    s.depth--;
                    after_value(s);
                    return true;
                }
                return false;

            case JsonState::STRING: {
                if (s.unicode_hex_remaining > 0) {
                    if (!is_hex(c)) return false;
                    s.unicode_hex_remaining--;
                    return true;
                }
                if (c < 0x20) return false;
                const bool key_restricted =
                    mode_ == GrammarMode::JSON_OBJECT &&
                    s.string_is_key && s.depth == 1 && !allowed_top_level_keys_.empty();
                if (c == '"') {
                    if (s.string_is_key) {
                        if (key_restricted && !key_exact_allowed(s.current_key)) return false;
                        s.state = JsonState::OBJECT_COLON;
                        s.string_is_key = false;
                        s.current_key.clear();
                    } else {
                        after_value(s);
                    }
                    return true;
                }
                if (c == '\\') {
                    if (key_restricted) return false;
                    s.state = JsonState::STRING_ESCAPE;
                    return true;
                }
                if (key_restricted) {
                    std::string next_key = s.current_key;
                    next_key.push_back(static_cast<char>(c));
                    if (!key_prefix_allowed(next_key)) return false;
                    s.current_key = std::move(next_key);
                } else if (is_tool_call_grammar(mode_) && s.string_is_key && s.depth == 1 && s.active_param.size() < 128) {
                    s.active_param.push_back(static_cast<char>(c));
                }
                return true;
            }

            case JsonState::STRING_ESCAPE:
                if (c == '"' || c == '\\' || c == '/' || c == 'b' ||
                    c == 'f' || c == 'n'  || c == 'r' || c == 't') {
                    s.state = JsonState::STRING;
                    return true;
                }
                if (c == 'u') {
                    s.state = JsonState::STRING;
                    s.unicode_hex_remaining = 4;
                    return true;
                }
                return false;

            case JsonState::NUMBER:
                switch (s.num_phase) {
                    case 0: // after '-'
                        if (c == '0') { s.num_phase = 1; return true; }
                        if (c >= '1' && c <= '9') { s.num_phase = 2; return true; }
                        return false;
                    case 1: // after leading '0'
                        if (c == '.') { s.num_phase = 3; return true; }
                        if (c == 'e' || c == 'E') { s.num_phase = 5; return true; }
                        if (is_ws(c) || c == ',' || c == '}' || c == ']') {
                            after_value(s);
                            return feed_byte(s, c);
                        }
                        return false;
                    case 2: // integer digits
                        if (c >= '0' && c <= '9') return true;
                        if (c == '.') { s.num_phase = 3; return true; }
                        if (c == 'e' || c == 'E') { s.num_phase = 5; return true; }
                        if (is_ws(c) || c == ',' || c == '}' || c == ']') {
                            after_value(s);
                            return feed_byte(s, c);
                        }
                        return false;
                    case 3: // after '.'
                        if (c >= '0' && c <= '9') { s.num_phase = 4; return true; }
                        return false;
                    case 4: // fractional digits
                        if (c >= '0' && c <= '9') return true;
                        if (c == 'e' || c == 'E') { s.num_phase = 5; return true; }
                        if (is_ws(c) || c == ',' || c == '}' || c == ']') {
                            after_value(s);
                            return feed_byte(s, c);
                        }
                        return false;
                    case 5: // after 'e'/'E'
                        if (c == '+' || c == '-') { s.num_phase = 6; return true; }
                        if (c >= '0' && c <= '9') { s.num_phase = 7; return true; }
                        return false;
                    case 6: // after 'e+'/'e-'
                        if (c >= '0' && c <= '9') { s.num_phase = 7; return true; }
                        return false;
                    case 7: // exponent digits
                        if (c >= '0' && c <= '9') return true;
                        if (is_ws(c) || c == ',' || c == '}' || c == ']') {
                            after_value(s);
                            return feed_byte(s, c);
                        }
                        return false;
                    default:
                        return false;
                }

            case JsonState::LITERAL: {
                static constexpr const char* kLits[3] = {"true", "false", "null"};
                static constexpr uint8_t     kLens[3] = {4, 5, 4};
                const char* target = kLits[s.lit_kind];
                if (c != static_cast<unsigned char>(target[s.lit_pos])) return false;
                s.lit_pos++;
                if (s.lit_pos >= kLens[s.lit_kind]) {
                    after_value(s);
                }
                return true;
            }

            case JsonState::GEMMA_BARE_KEY:
                if (is_ident_char(c)) {
                    if (s.depth == 1 && s.active_param.size() < 128) {
                        s.active_param.push_back(static_cast<char>(c));
                    }
                    return true;
                }
                if (c == ':') {
                    s.state = JsonState::OBJECT_VALUE;
                    return true;
                }
                if (is_ws(c)) {
                    s.state = JsonState::OBJECT_COLON;
                    s.ws_run = 1;
                    return true;
                }
                return false;

            case JsonState::GEMMA_STR_OPEN: {
                static constexpr const char* kGemmaQuote = "<|\"|>";
                if (c != static_cast<unsigned char>(kGemmaQuote[s.lit_pos])) return false;
                s.lit_pos++;
                if (s.lit_pos >= 5) {
                    s.state = JsonState::GEMMA_STR;
                    s.lit_pos = 0;
                }
                return true;
            }

            case JsonState::GEMMA_STR: {
                static constexpr const char* kGemmaQuote = "<|\"|>";
                if (c < 0x20 && c != '\n' && c != '\t' && c != '\r') return false;
                if (c == static_cast<unsigned char>(kGemmaQuote[s.lit_pos])) {
                    s.lit_pos++;
                    if (s.lit_pos >= 5) {
                        s.lit_pos = 0;
                        after_value(s);
                    }
                } else {
                    s.lit_pos = (c == '<') ? 1 : 0;
                }
                return true;
            }

            case JsonState::DONE:
                return is_ws(c);
        }
        return false;
    }

    void compute_allowed_first_bytes(const ParserState& s, std::array<uint8_t, 256>& ok) const {
        ok.fill(0);
        auto allow_ws = [&]() {
            if (s.ws_run < kMaxWsRun) {
                ok[' '] = ok['\t'] = ok['\n'] = ok['\r'] = 1;
            }
        };
        auto allow_digits = [&]() {
            for (int d = '0'; d <= '9'; ++d) ok[static_cast<size_t>(d)] = 1;
        };
        auto allow_hex = [&]() {
            allow_digits();
            for (int c = 'a'; c <= 'f'; ++c) ok[static_cast<size_t>(c)] = 1;
            for (int c = 'A'; c <= 'F'; ++c) ok[static_cast<size_t>(c)] = 1;
        };
        auto allow_after_value_delims = [&]() {
            allow_ws();
            if (s.depth > 0) {
                ok[','] = 1;
                if (s.stack[s.depth - 1] == 0) ok['}'] = 1;
                else ok[']'] = 1;
            }
        };

        if (is_tool_call_grammar(mode_) && s.tool_phase != 0) {
            if (s.tool_phase == 1) {
                const char* lit = tool_prefix();
                if (s.tool_buf.size() < std::strlen(lit)) {
                    ok[static_cast<unsigned char>(lit[s.tool_buf.size()])] = 1;
                }
            } else if (s.tool_phase == 2) {
                if (allowed_top_level_keys_.empty()) {
                    for (int c = 0x20; c < 127; ++c) {
                        if (c != '"' && c != '\\' && c != '{' && c != '}') ok[static_cast<size_t>(c)] = 1;
                    }
                    if (!s.tool_buf.empty()) ok[tool_name_delim()] = 1;
                } else {
                    if (key_exact_allowed(s.tool_buf)) ok[tool_name_delim()] = 1;
                    for (const auto& k : allowed_top_level_keys_) {
                        if (k.size() > s.tool_buf.size() &&
                            k.compare(0, s.tool_buf.size(), s.tool_buf) == 0) {
                            ok[static_cast<unsigned char>(k[s.tool_buf.size()])] = 1;
                        }
                    }
                }
            } else if (s.tool_phase == 3) {
                const char* lit = tool_mid();
                if (s.tool_buf.size() < std::strlen(lit)) {
                    ok[static_cast<unsigned char>(lit[s.tool_buf.size()])] = 1;
                }
            } else if (s.tool_phase == 4) {
                const char* lit = tool_suffix();
                if (s.tool_buf.size() < std::strlen(lit)) {
                    ok[static_cast<unsigned char>(lit[s.tool_buf.size()])] = 1;
                }
            } else {
                allow_ws();
            }
            return;
        }
        switch (s.state) {
            case JsonState::OBJECT_START:
                if (s.depth < max_depth_) ok['{'] = 1;
                break;
            case JsonState::OBJECT_KEY:
                allow_ws();
                ok['"'] = 1;
                if (mode_ == GrammarMode::TOOL_CALL_GEMMA4) {
                    for (int c = 'a'; c <= 'z'; ++c) ok[static_cast<size_t>(c)] = 1;
                    for (int c = 'A'; c <= 'Z'; ++c) ok[static_cast<size_t>(c)] = 1;
                    ok['_'] = 1;
                }
                if (s.can_close_container) ok['}'] = 1;
                break;
            case JsonState::OBJECT_COLON:
                allow_ws();
                ok[':'] = 1;
                break;
            case JsonState::OBJECT_VALUE:
            case JsonState::ARRAY_VALUE_OR_END: {
                allow_ws();
                if (s.state == JsonState::ARRAY_VALUE_OR_END && s.can_close_container) ok[']'] = 1;
                const ParamType ptype = expected_param_type(s);
                if (s.depth < max_depth_) {
                    if (ptype == ParamType::ANY || ptype == ParamType::OBJECT) ok['{'] = 1;
                    if (ptype == ParamType::ANY || ptype == ParamType::ARRAY) ok['['] = 1;
                }
                if (ptype == ParamType::ANY || ptype == ParamType::STRING) {
                    ok['"'] = 1;
                    if (mode_ == GrammarMode::TOOL_CALL_GEMMA4) ok['<'] = 1;
                }
                if (ptype == ParamType::ANY || ptype == ParamType::NUMBER) {
                    ok['-'] = 1;
                    allow_digits();
                }
                if (ptype == ParamType::ANY || ptype == ParamType::BOOL) {
                    ok['t'] = ok['f'] = 1;
                }
                if (ptype == ParamType::ANY) ok['n'] = 1;
                break;
            }
            case JsonState::OBJECT_COMMA_OR_END:
                allow_ws();
                ok[','] = 1;
                ok['}'] = 1;
                break;
            case JsonState::ARRAY_COMMA_OR_END:
                allow_ws();
                ok[','] = 1;
                ok[']'] = 1;
                break;
            case JsonState::STRING:
                if (s.unicode_hex_remaining > 0) {
                    allow_hex();
                } else if (mode_ == GrammarMode::JSON_OBJECT && s.string_is_key && s.depth == 1 && !allowed_top_level_keys_.empty()) {
                    if (key_exact_allowed(s.current_key)) ok['"'] = 1;
                    for (const auto& k : allowed_top_level_keys_) {
                        if (k.size() > s.current_key.size() &&
                            k.compare(0, s.current_key.size(), s.current_key) == 0) {
                            ok[static_cast<unsigned char>(k[s.current_key.size()])] = 1;
                        }
                    }
                } else {
                    for (int c = 0x20; c < 256; ++c) ok[static_cast<size_t>(c)] = 1;
                }
                break;
            case JsonState::STRING_ESCAPE:
                ok['"'] = ok['\\'] = ok['/'] = ok['b'] = ok['f'] = ok['n'] = ok['r'] = ok['t'] = ok['u'] = 1;
                break;
            case JsonState::NUMBER:
                switch (s.num_phase) {
                    case 0: allow_digits(); break;
                    case 1: ok['.'] = ok['e'] = ok['E'] = 1; allow_after_value_delims(); break;
                    case 2: allow_digits(); ok['.'] = ok['e'] = ok['E'] = 1; allow_after_value_delims(); break;
                    case 3: allow_digits(); break;
                    case 4: allow_digits(); ok['e'] = ok['E'] = 1; allow_after_value_delims(); break;
                    case 5: ok['+'] = ok['-'] = 1; allow_digits(); break;
                    case 6: allow_digits(); break;
                    case 7: allow_digits(); allow_after_value_delims(); break;
                    default: break;
                }
                break;
            case JsonState::LITERAL: {
                static constexpr const char* kLits[3] = {"true", "false", "null"};
                ok[static_cast<unsigned char>(kLits[s.lit_kind][s.lit_pos])] = 1;
                break;
            }
            case JsonState::GEMMA_BARE_KEY:
                for (int c = 'a'; c <= 'z'; ++c) ok[static_cast<size_t>(c)] = 1;
                for (int c = 'A'; c <= 'Z'; ++c) ok[static_cast<size_t>(c)] = 1;
                allow_digits();
                ok['_'] = ok['-'] = ok[':'] = 1;
                allow_ws();
                break;
            case JsonState::GEMMA_STR_OPEN: {
                static constexpr const char* kGemmaQuote = "<|\"|>";
                ok[static_cast<unsigned char>(kGemmaQuote[s.lit_pos])] = 1;
                break;
            }
            case JsonState::GEMMA_STR:
                for (int c = 0x20; c < 256; ++c) ok[static_cast<size_t>(c)] = 1;
                ok['\n'] = ok['\t'] = ok['\r'] = 1;
                break;
            case JsonState::DONE:
                allow_ws();
                break;
        }
    }

    GrammarMode              mode_       = GrammarMode::NONE;
    int                      vocab_size_ = 0;
    int                      mask_words_ = 0;
    int                      max_depth_  = 16;
    ParserState              ps_{};
    std::vector<std::string> vocab_;
    std::vector<int32_t>     eos_token_ids_;
    std::vector<uint8_t>     is_eos_token_;
    std::vector<std::string> allowed_top_level_keys_;
    std::unordered_map<std::string, std::unordered_map<std::string, ParamType>> tool_param_types_;
    std::array<std::vector<int32_t>, 256> by_first_byte_;
    std::vector<uint32_t>    string_safe_mask_;
    std::vector<int32_t>     string_special_tokens_;
};

// ============================================================================
// 3. 2-4 Slot Continuous Batching State Manager (ContinuousBatchSlots)
//    Shared slot scheduler for zako-gemma4 and zako-lamq14 concurrent decode.
// ============================================================================
enum class SlotStatus : uint8_t {
    IDLE = 0,
    PREFILL,
    DECODE,
    FINISHED,
};

struct BatchSlotState {
    int                             slot_id             = -1;
    SlotStatus                      status              = SlotStatus::IDLE;
    std::string                     request_id;
    int                             kv_slot_offset      = 0;
    int                             kv_len              = 0;
    int                             cached_prefix_len   = 0;
    int                             max_new_tokens      = 0;
    int                             generated_tokens    = 0;
    std::vector<int32_t>            prompt_tokens;
    std::vector<int32_t>            generated_history;
    std::vector<int32_t>            stop_tokens;
    bw_contract::ServeSamplingParams sampling{};
    JsonGrammarMask                 grammar;
    std::string                     finish_reason;

    bool is_active() const {
        return status == SlotStatus::PREFILL || status == SlotStatus::DECODE;
    }

    bool is_stop_token(int32_t tok) const {
        return std::find(stop_tokens.begin(), stop_tokens.end(), tok) != stop_tokens.end();
    }
};

class ContinuousBatchSlots {
public:
    static constexpr int kMinBatchSlots = 1;
    static constexpr int kMaxBatchSlots = 4;

    ContinuousBatchSlots() = default;

    void init(
        int max_slots,
        int max_seq_per_slot,
        const std::vector<std::string>* vocab = nullptr,
        const std::vector<int32_t>* eos_token_ids = nullptr)
    {
        max_slots_ = std::max(kMinBatchSlots, std::min(max_slots, kMaxBatchSlots));
        max_seq_per_slot_ = std::max(1, max_seq_per_slot);
        slots_.clear();
        slots_.resize(static_cast<size_t>(max_slots_));
        for (int i = 0; i < max_slots_; ++i) {
            slots_[static_cast<size_t>(i)].slot_id = i;
            slots_[static_cast<size_t>(i)].status = SlotStatus::IDLE;
            slots_[static_cast<size_t>(i)].kv_slot_offset = i * max_seq_per_slot_;
            if (vocab != nullptr) {
                static const std::vector<int32_t> kEmptyEos;
                slots_[static_cast<size_t>(i)].grammar.init(
                    *vocab, eos_token_ids ? *eos_token_ids : kEmptyEos);
            }
        }
    }

    int max_slots() const { return max_slots_; }
    int max_seq_per_slot() const { return max_seq_per_slot_; }

    int num_active() const {
        int n = 0;
        for (const auto& s : slots_) {
            if (s.is_active()) ++n;
        }
        return n;
    }

    int num_idle() const {
        int n = 0;
        for (const auto& s : slots_) {
            if (s.status == SlotStatus::IDLE) ++n;
        }
        return n;
    }

    bool has_free_slot() const { return num_idle() > 0; }

    std::vector<int> active_slot_ids() const {
        std::vector<int> ids;
        ids.reserve(static_cast<size_t>(max_slots_));
        for (const auto& s : slots_) {
            if (s.is_active()) ids.push_back(s.slot_id);
        }
        return ids;
    }

    std::vector<int> decode_slot_ids() const {
        std::vector<int> ids;
        ids.reserve(static_cast<size_t>(max_slots_));
        for (const auto& s : slots_) {
            if (s.status == SlotStatus::DECODE) ids.push_back(s.slot_id);
        }
        return ids;
    }

    // Admit a new request into the first IDLE slot. Returns slot_id [0..max_slots-1] or -1 if full.
    int admit(
        const std::string& request_id,
        const std::vector<int32_t>& prompt_tokens,
        int max_new_tokens,
        const std::vector<int32_t>& stop_tokens,
        const bw_contract::ServeSamplingParams& sampling = bw_contract::ServeSamplingParams{},
        GrammarMode grammar_mode = GrammarMode::NONE,
        const std::vector<std::string>& allowed_keys = {})
    {
        for (auto& s : slots_) {
            if (s.status != SlotStatus::IDLE) continue;
            s.status            = SlotStatus::PREFILL;
            s.request_id        = request_id;
            s.kv_len            = 0;
            s.cached_prefix_len = 0;
            s.max_new_tokens    = std::max(1, max_new_tokens);
            s.generated_tokens  = 0;
            s.prompt_tokens     = prompt_tokens;
            s.generated_history.clear();
            s.generated_history.reserve(static_cast<size_t>(std::min(max_new_tokens, 256)));
            s.stop_tokens       = stop_tokens;
            s.sampling          = sampling;
            s.finish_reason.clear();
            s.grammar.reset(grammar_mode, allowed_keys);
            return s.slot_id;
        }
        return -1;
    }

    bool mark_prefill_done(int slot_id, int cached_prefix_tokens = 0) {
        if (slot_id < 0 || slot_id >= max_slots_) return false;
        auto& s = slots_[static_cast<size_t>(slot_id)];
        if (s.status != SlotStatus::PREFILL) return false;
        s.cached_prefix_len = std::max(0, std::min(cached_prefix_tokens, static_cast<int>(s.prompt_tokens.size())));
        s.kv_len = static_cast<int>(s.prompt_tokens.size());
        s.status = SlotStatus::DECODE;
        return true;
    }

    // Record one sampled token for slot_id. Returns true if slot transitions to FINISHED.
    bool step_token(int slot_id, int32_t next_token) {
        if (slot_id < 0 || slot_id >= max_slots_) return true;
        auto& s = slots_[static_cast<size_t>(slot_id)];
        if (s.status != SlotStatus::DECODE) return true;

        s.generated_history.push_back(next_token);
        s.generated_tokens++;
        s.kv_len++;

        if (s.grammar.mode() != GrammarMode::NONE) {
            s.grammar.advance(next_token);
        }

        if (s.is_stop_token(next_token)) {
            s.status = SlotStatus::FINISHED;
            s.finish_reason = "stop";
            return true;
        }
        if (s.grammar.mode() != GrammarMode::NONE && s.grammar.is_done()) {
            s.status = SlotStatus::FINISHED;
            s.finish_reason = "grammar_done";
            return true;
        }
        if (s.generated_tokens >= s.max_new_tokens || s.kv_len >= max_seq_per_slot_) {
            s.status = SlotStatus::FINISHED;
            s.finish_reason = "length";
            return true;
        }
        return false;
    }

    void cancel(int slot_id) {
        if (slot_id < 0 || slot_id >= max_slots_) return;
        auto& s = slots_[static_cast<size_t>(slot_id)];
        s.status = SlotStatus::FINISHED;
        s.finish_reason = "cancelled";
    }

    void release(int slot_id) {
        if (slot_id < 0 || slot_id >= max_slots_) return;
        auto& s = slots_[static_cast<size_t>(slot_id)];
        s.status = SlotStatus::IDLE;
        s.request_id.clear();
        s.kv_len = 0;
        s.cached_prefix_len = 0;
        s.max_new_tokens = 0;
        s.generated_tokens = 0;
        s.prompt_tokens.clear();
        s.generated_history.clear();
        s.stop_tokens.clear();
        s.finish_reason.clear();
        s.grammar.reset(GrammarMode::NONE);
    }

    BatchSlotState& slot(int slot_id) { return slots_.at(static_cast<size_t>(slot_id)); }
    const BatchSlotState& slot(int slot_id) const { return slots_.at(static_cast<size_t>(slot_id)); }

private:
    int max_slots_ = 0;
    int max_seq_per_slot_ = 0;
    std::vector<BatchSlotState> slots_;
};

} // namespace zako_grammar
