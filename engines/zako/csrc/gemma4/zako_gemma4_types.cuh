#pragma once

#include "gemma4_format.hpp"
#include "gemma4_kernels.cuh"
#include "gemma4_assistant.cuh"
#include "gemma4_prefix_cache.hpp"
#include "gemma4_flash_decode.cuh"
#include "gemma4_uva_spill.cuh"
#include "zako_gemma4_vision.cuh"
#include "../core/engine_contracts.hpp"
#include "../include/gpu_grammar_mask.cuh"
#include "../include/serve_protocol.hpp"
#include "../include/kv_page_pool.hpp"

#include <cublas_v2.h>
#include <cublasLt.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <poll.h>
#include <unistd.h>
#include <deque>
#include <vector>

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "[zako-gemma4] CUDA error at %s:%d: %s\n",              \
                         __FILE__, __LINE__, cudaGetErrorString(err__));                 \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

#define CUBLAS_CHECK(call)                                                               \
    do {                                                                                 \
        cublasStatus_t st__ = (call);                                                    \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                             \
            std::fprintf(stderr, "[zako-gemma4] cuBLAS error at %s:%d: %d\n",            \
                         __FILE__, __LINE__, static_cast<int>(st__));                    \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

namespace zako_ipc { class ZkipUdsClient; }

namespace gemma4 {

static inline float bf16_bits_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static float read_scalar_tensor(const G4TensorView& tv, float fallback) {
    if (!tv.valid() || tv.nbytes == 0) return fallback;
    auto dt = static_cast<G4DType>(tv.dtype);
    if (dt == G4DType::F32 && tv.nbytes >= 4) {
        float v = fallback;
        std::memcpy(&v, tv.data, sizeof(float));
        return v;
    }
    if (dt == G4DType::BF16 && tv.nbytes >= 2) {
        uint16_t b = 0;
        std::memcpy(&b, tv.data, sizeof(uint16_t));
        return bf16_bits_to_f32(b);
    }
    if (dt == G4DType::F16 && tv.nbytes >= 2) {
        __half h;
        std::memcpy(&h, tv.data, sizeof(__half));
        return __half2float(h);
    }
    return fallback;
}

// Fast zero-dependency HuggingFace tokenizer.json vocab loader for GPU JSON grammar masking.
static void append_utf8_cp(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

static bool parse_json_hex4(const std::string& s, size_t pos, uint32_t& out) {
    if (pos + 4 > s.size()) return false;
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        char c = s[pos + i];
        uint32_t d = 0;
        if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(c - 'A' + 10);
        else return false;
        v = (v << 4) | d;
    }
    out = v;
    return true;
}

static bool parse_json_string_at(const std::string& s, size_t& pos, std::string& out) {
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < s.size()) {
        char c = s[pos++];
        if (c == '"') return true;
        if (c == '\\') {
            if (pos >= s.size()) return false;
            char e = s[pos++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_json_hex4(s, pos, cp)) return false;
                    pos += 4;
                    if (cp >= 0xD800u && cp <= 0xDBFFu && pos + 6 <= s.size() &&
                        s[pos] == '\\' && s[pos + 1] == 'u') {
                        uint32_t lo = 0;
                        if (parse_json_hex4(s, pos + 2, lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                            pos += 6;
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        }
                    }
                    append_utf8_cp(out, cp);
                    break;
                }
                default:
                    out.push_back(e);
                    break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

static std::string decode_gemma4_piece(const std::string& raw) {
    // ByteFallback token: <0xHH>
    if (raw.size() == 6 && raw[0] == '<' && raw[1] == '0' && raw[2] == 'x' && raw[5] == '>') {
        auto hex_nibble = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
        };
        int hi = hex_nibble(raw[3]);
        int lo = hex_nibble(raw[4]);
        if (hi >= 0 && lo >= 0) {
            return std::string(1, static_cast<char>((hi << 4) | lo));
        }
    }
    // Replace SentencePiece metaspace U+2581 (\xE2\x96\x81) with ASCII space ' '
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ) {
        if (i + 2 < raw.size() &&
            static_cast<unsigned char>(raw[i]) == 0xE2u &&
            static_cast<unsigned char>(raw[i + 1]) == 0x96u &&
            static_cast<unsigned char>(raw[i + 2]) == 0x81u) {
            out.push_back(' ');
            i += 3;
        } else {
            out.push_back(raw[i]);
            ++i;
        }
    }
    return out;
}

static bool load_hf_tokenizer_vocab(
    const std::string& tok_json_path,
    int vocab_size,
    std::vector<std::string>& vocab_out)
{
    std::ifstream ifs(tok_json_path, std::ios::binary);
    if (!ifs.is_open()) return false;
    std::string buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (buf.empty()) return false;

    vocab_out.assign(static_cast<size_t>(vocab_size), std::string{});
    std::vector<uint8_t> is_special(static_cast<size_t>(vocab_size), 0u);

    auto skip_ws = [&](size_t& p) {
        while (p < buf.size() && (buf[p] == ' ' || buf[p] == '\t' || buf[p] == '\n' || buf[p] == '\r')) ++p;
    };

    // 1) Mark special tokens from "added_tokens" array so they are excluded from JSON string bodies
    size_t at_pos = buf.find("\"added_tokens\"");
    if (at_pos != std::string::npos) {
        size_t p = buf.find('[', at_pos);
        if (p != std::string::npos) {
            ++p;
            int depth = 1;
            while (p < buf.size() && depth > 0) {
                skip_ws(p);
                if (p >= buf.size()) break;
                if (buf[p] == ']') { --depth; ++p; break; }
                if (buf[p] == '{') {
                    int obj_end = 1;
                    size_t obj_start = p++;
                    while (p < buf.size() && obj_end > 0) {
                        if (buf[p] == '"') {
                            std::string tmp;
                            if (!parse_json_string_at(buf, p, tmp)) break;
                        } else {
                            if (buf[p] == '{') ++obj_end;
                            else if (buf[p] == '}') --obj_end;
                            ++p;
                        }
                    }
                    std::string obj = buf.substr(obj_start, p - obj_start);
                    size_t id_k = obj.find("\"id\"");
                    size_t sp_k = obj.find("\"special\"");
                    if (id_k != std::string::npos && sp_k != std::string::npos) {
                        size_t colon = obj.find(':', id_k);
                        size_t sp_colon = obj.find(':', sp_k);
                        if (colon != std::string::npos && sp_colon != std::string::npos) {
                            long tid = std::strtol(obj.c_str() + colon + 1, nullptr, 10);
                            std::string sp_tail = obj.substr(sp_colon + 1, 16);
                            if (tid >= 0 && tid < vocab_size && sp_tail.find("true") != std::string::npos) {
                                is_special[static_cast<size_t>(tid)] = 1u;
                            }
                        }
                    }
                } else {
                    ++p;
                }
            }
        }
    }

    // 2) Parse "model" -> "vocab" object: { "piece": id, ... }
    size_t model_pos = buf.find("\"model\"");
    size_t search_from = (model_pos != std::string::npos) ? model_pos : 0;
    size_t vocab_key = buf.find("\"vocab\"", search_from);
    if (vocab_key == std::string::npos) return false;
    size_t p = buf.find('{', vocab_key);
    if (p == std::string::npos) return false;
    ++p;

    int loaded = 0;
    std::string piece;
    while (p < buf.size()) {
        skip_ws(p);
        if (p >= buf.size() || buf[p] == '}') break;
        if (buf[p] == ',') { ++p; continue; }
        if (!parse_json_string_at(buf, p, piece)) break;
        skip_ws(p);
        if (p >= buf.size() || buf[p] != ':') break;
        ++p;
        skip_ws(p);
        char* endp = nullptr;
        long tid = std::strtol(buf.c_str() + p, &endp, 10);
        if (!endp || endp == buf.c_str() + p) break;
        p = static_cast<size_t>(endp - buf.c_str());
        if (tid >= 0 && tid < vocab_size) {
            if (!is_special[static_cast<size_t>(tid)] &&
                !(piece.size() >= 9 && piece.compare(0, 7, "<unused") == 0 && piece.back() == '>')) {
                vocab_out[static_cast<size_t>(tid)] = decode_gemma4_piece(piece);
            }
            ++loaded;
        }
    }
    return loaded > 0;
}

struct DeviceLinearF8 {
    uint8_t*       weight = nullptr; // [N, K] F8_E4M3
    __nv_bfloat16* scale  = nullptr; // [N] BF16
    int N = 0;
    int K = 0;
};

struct DeviceLinearNVFP4 {
    uint8_t* weight_packed    = nullptr; // [N, K/2] U8
    uint8_t* weight_scale     = nullptr; // [N, K/16] F8_E4M3
    float    inv_global_scale = 1.0f;
    int N = 0;
    int K = 0;
};

struct DeviceExpert {
    DeviceLinearNVFP4 gate;
    DeviceLinearNVFP4 up;
    DeviceLinearNVFP4 down;
};

struct DeviceLayer {
    bool  is_global  = false;
    int   head_dim   = 256;
    int   n_kv_heads = 8;
    int   rotary_dim = 256;
    float rope_theta = 10000.0f;

    __nv_bfloat16* input_layernorm       = nullptr;
    __nv_bfloat16* post_attn_layernorm   = nullptr;
    __nv_bfloat16* pre_ff_layernorm      = nullptr;
    __nv_bfloat16* post_ff_layernorm_1   = nullptr;
    __nv_bfloat16* pre_ff_layernorm_2    = nullptr;
    __nv_bfloat16* post_ff_layernorm_2   = nullptr;
    __nv_bfloat16* post_ff_layernorm     = nullptr;
    float          layer_scalar          = 1.0f;

    __nv_bfloat16* q_norm                = nullptr;
    __nv_bfloat16* k_norm                = nullptr;

    DeviceLinearF8 q_proj;
    DeviceLinearF8 k_proj;
    DeviceLinearF8 v_proj; // nullptr on global K==V layers
    DeviceLinearF8 o_proj;
    float          k_scale = 1.0f;
    float          v_scale = 1.0f;

    DeviceLinearNVFP4 mlp_gate;
    DeviceLinearNVFP4 mlp_up;
    DeviceLinearNVFP4 mlp_down;

    __nv_bfloat16* router_scale            = nullptr; // [hidden]
    __nv_bfloat16* router_proj             = nullptr; // [num_experts, hidden]
    __nv_bfloat16* router_per_expert_scale = nullptr; // [num_experts]
    std::vector<DeviceExpert> experts;

    // Device pointer tables for zero-CPU-sync GPU MoE
    const uint8_t** d_exp_gate_p   = nullptr;
    const uint8_t** d_exp_gate_s   = nullptr;
    float*          d_exp_gate_igs = nullptr;
    const uint8_t** d_exp_up_p     = nullptr;
    const uint8_t** d_exp_up_s     = nullptr;
    float*          d_exp_up_igs   = nullptr;
    const uint8_t** d_exp_down_p   = nullptr;
    const uint8_t** d_exp_down_s   = nullptr;
    float*          d_exp_down_igs = nullptr;
};

struct LayerKVCache {
    void*          k_cache       = nullptr; // uint8_t* (FP8) or __nv_bfloat16* (BF16)
    void*          v_cache       = nullptr;
    int            cache_cap     = 0;
    bool           is_sliding    = true;
    const int32_t* d_page_table  = nullptr;
    void* const*   d_k_page_ptrs = nullptr;
    void* const*   d_v_page_ptrs = nullptr;
};

// Speculative verification usually revisits one batch shape, but the set of
// shapes a request hits is small and often each is used once. Deferring capture
// until a shape recurs avoids paying graph instantiation for shapes that never
// do. Deferral is opt-in (ZAKO_GEMMA4_VERIFY_GRAPH_DEFER=1); the default keeps
// capturing on first sighting.
//
// Every instantiated graph holds device memory, so capture is also bounded by
// capture_cap (default: one per in-range shape, i.e. unchanged behavior).
// Shapes beyond the cap execute eagerly instead of capturing.
struct VerifyGraphShapeStats {
    static constexpr int kMinB              = 2;
    static constexpr int kMaxB              = 8;
    static constexpr int kCaptureOnSighting = 2;
    static constexpr int kMaxCaptures       = kMaxB - kMinB + 1;

    int  sightings[kMaxB + 1]         = {};
    bool capture_requested[kMaxB + 1] = {};
    int  captures                    = 0;
    int  capture_cap                 = kMaxCaptures;
    bool defer_capture               = false;

    // True exactly once per in-range shape that earns a graph: on first
    // sighting by default, or on the kCaptureOnSighting-th call when deferral
    // is enabled. False once capture_cap graphs have been requested, leaving
    // the caller on its eager path.
    bool should_capture(int B) {
        if (B < kMinB || B > kMaxB) return false;
        if (capture_requested[B]) return false;
        if (captures >= capture_cap) return false;
        ++sightings[B];
        if (defer_capture && sightings[B] < kCaptureOnSighting) return false;
        capture_requested[B] = true;
        ++captures;
        return true;
    }
};

class Gemma4Engine {
public:
    Gemma4Config cfg;
    int          max_seq     = 8192;
    KvFormat     kv_format   = KvFormat::FP8;
    bool         use_fp8_kv  = true;
    bool         use_q4_lmhead = true;
    int          chunk_cap     = 4096;

    G4MmapFile             model_file;
    Gemma4AssistantDrafter assistant;
    bool                   has_assistant    = false;
    int                    logits_batch_cap = 1;

    cudaStream_t    stream            = nullptr;
    cublasHandle_t  cublas            = nullptr;
    cublasLtHandle_t     cublas_lt         = nullptr;
    cublasLtMatmulDesc_t lt_nvfp4_op_desc  = nullptr;
    cublasLtMatmulDesc_t lt_fp8_op_desc    = nullptr;
    bool                 apx_nvfp4_prefill = false;
    bool                 apx_fp8_prefill   = false;
    uint8_t*             d_w_scale_swiz    = nullptr;
    uint8_t*             d_x_scale_swiz    = nullptr;
    float*               d_exp_y_pad       = nullptr;
    float*               d_one_f32         = nullptr;
    float*               d_x_fp8_scale     = nullptr;
    uint32_t*            d_x_fp8_amax_u32  = nullptr;
    void*                d_lt_ws           = nullptr;
    static constexpr size_t kLtWsBytes = 32ULL << 20;
    std::unordered_map<uint64_t, cublasLtMatmulAlgo_t> lt_nvfp4_algo_cache;
    std::unordered_map<uint64_t, cublasLtMatmulAlgo_t> lt_fp8_algo_cache;
    cudaGraphExec_t decode_graph_exec = nullptr;

    // GPU allocations tracked for clean teardown
    std::vector<void*> gpu_allocs;
    std::vector<void*>   host_pinned_allocs;
    size_t             total_gpu_bytes = 0;
    uint8_t*           d_weight_slab = nullptr;

    // Wave 1: FlashDecoding Split-KV scratch (CUDA-graph safe)
    FlashDecodeScratch flash_decode_scratch;
    bool               use_flash_decode = true;

    // Wave 1: UVA cold-expert spill allocator (active when full model > vram_cap_bytes)
    Gemma4UvaAllocator uva_allocator;
    bool               uva_spill_active = false;
    size_t             vram_cap_bytes   = 0;

    // Wave 1: GPU-side JSON grammar mask & continuous batching (up to 16 active / 48 parked)
    zako_grammar::GpuGrammarMaskBuffer     grammar_mask_buf;
    zako_grammar::JsonGrammarMask          single_grammar;
    std::vector<std::string>               vocab_pieces;
    bool                                   vocab_loaded      = false;
    std::string                            tokenizer_path;
    int                                    max_batch_slots   = 1;
    int                                    max_parked_slots  = 0;
    int                                    total_kv_slots    = 1;
    zako_kv::ParkedSlotScheduler           slot_scheduler;
    std::vector<std::vector<LayerKVCache>> slot_kv_caches;
    std::vector<Gemma4PrefixCache>         slot_prefix_caches;
    std::vector<cudaGraphExec_t>           slot_decode_graphs;

    // Dynamic Paged KV (512 tok/page) for global layers (shared Tier-0 VRAM + lazy Tier-1 mapped host RAM)
    static constexpr int                   kMaxGlobalPhysPages = 16384;
    bool                                   use_paged_global_kv = false;
    bool                                   keep_l0_k           = false;

    KvFormat layer_kv_format(int layer_idx) const {
        if (keep_l0_k && layer_idx == 0 && kv_format != KvFormat::BF16) {
            return KvFormat::BF16;
        }
        return kv_format;
    }
    int                                    global_vram_pages   = 0;
    int                                    global_max_logical_pages = 0;
    std::vector<int>                       global_layer_indices;
    std::vector<size_t>                    global_layer_page_bytes;
    zako_kv::PagedKvPool                   global_kv_pool;
    int32_t*                               h_global_page_table = nullptr;
    int32_t*                               d_global_page_table = nullptr;
    std::vector<void**>                    h_k_page_ptrs;
    std::vector<void**>                    h_v_page_ptrs;
    std::vector<void* const*>              d_k_page_ptrs;
    std::vector<void* const*>              d_v_page_ptrs;
    struct DynamicKvSlab {
        std::vector<void*> ptrs;
        bool is_async_vram = false;
    };
    std::unordered_map<int32_t, DynamicKvSlab> dynamic_kv_slabs;
    bool                                       dynamic_kv_uses_async_pool = false;

    __nv_bfloat16* d_embed_tokens = nullptr;
    __nv_bfloat16* d_final_norm   = nullptr;
    std::vector<DeviceLayer>  layers;
    std::vector<LayerKVCache> kv_caches;
    Gemma4PrefixCache         prefix_cache;

    // Scratch buffers
    int32_t*       d_token_ids     = nullptr; // [chunk_cap]
    int32_t*       d_bidir_max_pos = nullptr; // [chunk_cap] vision bidirectional upper-bound key pos
    int32_t*       d_pos           = nullptr; // [1]
    float*         d_h            = nullptr; // [chunk_cap, hidden]
    float*         d_h_norm       = nullptr; // [chunk_cap, hidden]
    float*         d_q            = nullptr; // [chunk_cap, max_q_dim]
    float*         d_k            = nullptr; // [chunk_cap, max_kv_dim]
    float*         d_v            = nullptr; // [chunk_cap, max_kv_dim]
    float*         d_attn_out     = nullptr; // [chunk_cap, max_q_dim]
    float*         d_o_out        = nullptr; // [chunk_cap, hidden]
    float*         d_mlp_gate     = nullptr; // [chunk_cap, intermediate]
    float*         d_mlp_up       = nullptr; // [chunk_cap, intermediate]
    float*         d_mlp_act      = nullptr; // [chunk_cap, intermediate]
    float*         d_mlp_out      = nullptr; // [chunk_cap, hidden]
    float*         d_moe_out      = nullptr; // [chunk_cap, hidden]
    float*         d_exp_act      = nullptr; // [chunk_cap * top_k * moe_intermediate]
    float*         d_exp_down_out = nullptr; // [chunk_cap * top_k * hidden]
    int32_t*       d_exp_counts   = nullptr; // [num_experts]
    int32_t*       d_exp_offsets  = nullptr; // [num_experts]
    int32_t*       h_exp_counts_pinned  = nullptr; // pinned [num_experts]
    int32_t*       h_exp_offsets_pinned = nullptr; // pinned [num_experts]
    int32_t*       d_exp_slots    = nullptr; // [chunk_cap * top_k]
    int32_t*       d_exp_inv_slots = nullptr; // [chunk_cap * top_k]
    __nv_bfloat16* d_exp_x_bf16   = nullptr; // [chunk_cap * top_k * hidden]
    float*         d_exp_gate_buf = nullptr; // [chunk_cap * top_k * moe_intermediate]
    float*         d_exp_up_buf   = nullptr; // [chunk_cap * top_k * moe_intermediate]
    __nv_bfloat16* d_exp_act_bf16 = nullptr; // [chunk_cap * top_k * moe_intermediate]
    __nv_bfloat16* d_w_bf16       = nullptr; // reusable BF16 weight scratch for Tensor Core prefill
    __nv_bfloat16* d_x_bf16       = nullptr; // reusable BF16 activation scratch for Tensor Core prefill
    float*         d_router_logits = nullptr; // [chunk_cap, num_experts]
    int32_t*       d_topk_ids     = nullptr; // [chunk_cap, top_k]
    float*         d_topk_weights = nullptr; // [chunk_cap, top_k]
    float*         d_logits       = nullptr; // [vocab_size]
    float*         d_argmax_vals  = nullptr; // [256]
    int32_t*       d_argmax_idxs  = nullptr; // [256]
    int32_t*       d_argmax_out     = nullptr; // [1]
    float*         d_topk_stage1_vals = nullptr; // [logits_batch_cap * kTopKBlocks * kTopKMax]
    int32_t*       d_topk_stage1_idxs = nullptr; // [logits_batch_cap * kTopKBlocks * kTopKMax]
    float*         d_topk_out_vals    = nullptr; // [logits_batch_cap * kTopKMax]
    int32_t*       d_topk_out_idxs    = nullptr; // [logits_batch_cap * kTopKMax]
    std::vector<float>   h_topk_vals;
    std::vector<int32_t> h_topk_idxs;
    int32_t* h_am_pinned = nullptr;
    float*   h_topk_vals_pinned = nullptr;
    int32_t* h_topk_idxs_pinned = nullptr;
    int      h_sample_pin_cap = 0;
    int32_t*       d_pen_ids          = nullptr; // [pen_cap]
    int32_t*       d_pen_cnts         = nullptr; // [pen_cap]
    int32_t*       d_draft_ids        = nullptr; // [logits_batch_cap]
    int            pen_cap            = 0;
    std::vector<int32_t> h_pen_ids;
    std::vector<int32_t> h_pen_cnts;
    int32_t*       h_pen_ids_pinned   = nullptr; // pinned [pen_cap]
    int32_t*       h_pen_cnts_pinned  = nullptr; // pinned [pen_cap]
    int32_t*       h_draft_ids_pinned = nullptr; // pinned [logits_batch_cap]
    bool           apx_gpu_topk       = true;
    float*         d_attn_split_m   = nullptr; // [16 * 16 * 16]
    float*         d_attn_split_l   = nullptr; // [16 * 16 * 16]
    float*         d_attn_split_out = nullptr; // [16 * 16 * 16 * max_head_dim]
    cudaGraphExec_t verify_graph_exec[9] = {};   // CUDA graphs for B=2..8 spec verify
    VerifyGraphShapeStats verify_graph_shapes;  // capture-after-recurrence policy for B=2..8
    // Q4_0 quantized main lm_head (415 MB vs 1,476 MB BF16)
    uint8_t*       d_lm_head_q4    = nullptr;
    __half*        d_lm_head_scale = nullptr;
    // cuBLAS BF16 TensorCore Tiled FlashAttention scratch (~52 MB)
    static constexpr int kFaQBlk = 256;
    static constexpr int kFaKBlk = 1024;
    __nv_bfloat16* d_fa_q_bf16 = nullptr;
    __nv_bfloat16* d_fa_k_bf16 = nullptr;
    __nv_bfloat16* d_fa_v_bf16 = nullptr;
    float*         d_fa_s_f32  = nullptr;
    __nv_bfloat16* d_fa_p_bf16 = nullptr;
    float*         d_fa_o_f32  = nullptr;
    float*         d_fa_m_f32  = nullptr;
    float*         d_fa_l_f32  = nullptr;

    std::vector<float> h_logits;

    // Optional multimodal vision encoder (nullptr when --vision is omitted: 0 B extra VRAM)
    std::unique_ptr<Gemma4VisionEncoder> vision;
    // Active single-stream prefill vision/audio embeddings (--serve-stdin GEN; nullptr for text-only)
    const __nv_bfloat16* active_vis_emb    = nullptr;
    int                  active_vis_n      = 0;
    int                  active_vis_offset = 0;
    const __nv_bfloat16* active_aud_emb    = nullptr;
    int                  active_aud_n      = 0;
    int                  active_aud_offset = 0;


    // Sampling & generation result types
    struct SamplingParams {
        float    temp   = 0.0f;
        float    top_p  = 1.0f;
        int      top_k  = 0;
        float    min_p  = 0.0f;
        float    pres   = 0.0f;
        float    freq   = 0.0f;
        float    rep    = 1.0f;
        uint64_t seed   = 42ULL;
        bool     has_seed        = false;
        int      think_budget    = 0;
        bool     starts_in_think = false;
        zako_grammar::GrammarMode grammar_mode = zako_grammar::GrammarMode::NONE;
        std::vector<std::string>  schema_keys;

        bool has_penalties() const {
            return pres != 0.0f || freq != 0.0f || (rep != 1.0f && rep > 0.0f);
        }
        bool is_greedy() const {
            return temp <= 1e-6f && !has_penalties();
        }
        bool has_grammar() const {
            return grammar_mode != zako_grammar::GrammarMode::NONE;
        }
    };

    struct ProbCand {
        int32_t id;
        float   val;
    };

    struct GenStats {
        int    generated     = 0;
        int    cached_tokens = 0;
        double pf_tps        = 0.0;
        double dec_tps       = 0.0;
        double acc           = 1.0;
        double avg_accept    = 0.0;
        bool   cancelled     = false;
    };

    // Teardown & weight/residency loader (zako_gemma4_loader.cuh)
    ~Gemma4Engine();

    template <typename T>
    T* alloc_gpu(size_t count);

    template <typename T>
    T* upload_tensor(const G4TensorView& tv, bool required, const std::string& label);

    static bool is_moe_expert_tensor_name(const std::string& name);

    void load_weight_slab_streaming(
        size_t est_non_expert_weight_bytes,
        size_t est_kv_bytes,
        size_t est_scratch_bytes);

    G4TensorView find_any(const std::string& a, const std::string& b = "") const;

    DeviceLinearF8 load_linear_f8(
        const std::string& hf_prefix, const std::string& short_name, bool required);

    DeviceLinearNVFP4 load_linear_nvfp4(
        const std::string& hf_prefix, const std::string& short_base, bool required);

    bool load(const std::string& model_path, const std::string& assistant_path,
              int max_seq_in, KvFormat kv_fmt, bool q4_lmhead = true,
              int max_slots_in = 1, int max_parked_slots_in = 0, bool with_vision = false);

    // KV cache, paged global KV, COW prefix dedup & slot helpers (zako_gemma4_kv.cuh)
    Gemma4SharedKVView make_shared_kv_view(int layer_idx) const;
    void sync_global_page_table_row(int slot);
    void cow_copy_global_page(int32_t dst_phys, int32_t src_phys);
    bool ensure_global_kv_pages(int slot, int needed_tokens);
    bool prepare_global_write_range(int slot, int start_pos, int count);
    void dedup_or_register_cow_prefix_pages(int slot, const int32_t* tokens, int n_tokens);
    void release_global_kv_pages(int slot);
    void bind_slot_kv(int slot_id);
    bool ensure_vocab_loaded();

    // GEMM dispatch, FlashAttention prefill & Gemma4 forward pass (zako_gemma4_forward.cuh)
    bool gemm_f8_lt_blackwell(const float* X, const DeviceLinearF8& w, float* Y,
                              int B_valid, int B_pad, bool reuse_x_fp8);

    void gemm_f8_dispatch(const float* X, const DeviceLinearF8& w, float* Y,
                          int B, bool reuse_x_fp8 = false);

    template <typename ActT>
    bool gemm_nvfp4_lt_blackwell(const ActT* X, const DeviceLinearNVFP4& w, float* Y,
                                 int B_valid, int B_mult16, bool reuse_x_fp4 = false);

    bool gemm_nvfp4_dispatch(const float* X, const DeviceLinearNVFP4& w, float* Y, int B, bool reuse_x_fp4 = false);

    bool gemm_nvfp4_bf16in_dispatch(const __nv_bfloat16* X_bf16, const DeviceLinearNVFP4& w,
                                    float* Y, int B, bool reuse_x_fp4 = false);

    void flash_attention_prefill_cublas(
        const DeviceLayer& dl, const LayerKVCache& kv,
        int B, int n_q_heads, int pos_offset,
        const int32_t* bidir_max_pos = nullptr,
        KvFormat l_fmt = KvFormat::FP8);

    void forward_device(int B, int pos_offset, const int32_t* pos_ptr,
                        bool compute_logits, bool all_logits = false,
                        const __nv_bfloat16* d_vis_emb = nullptr,
                        int n_vis = 0, int vis_offset = 0,
                        const __nv_bfloat16* d_aud_emb = nullptr,
                        int n_aud = 0, int aud_offset = 0);

    void forward_chunk(const int32_t* ids, int B, int pos_offset,
                       bool compute_logits, bool all_logits = false,
                       const __nv_bfloat16* d_vis_emb = nullptr,
                       int n_vis = 0, int vis_offset = 0,
                       const __nv_bfloat16* d_aud_emb = nullptr,
                       int n_aud = 0, int aud_offset = 0);

    void argmax_batch(int B, int32_t* h_out_ids);
    void forward_decode_b1(int32_t tok, int pos);
    void forward_decode_b1_slot(int slot_id, int32_t tok, int pos);
    void forward_verify_batch(const int32_t* ids, int B, int pos);

    // Sampling, grammar masking & generation loop (zako_gemma4_sampling.cuh)
    static bool check_stdin_cancel(bool stream_protocol);

    static void apply_penalties(
        float* row,
        int vocab_size,
        const SamplingParams& sp,
        const std::unordered_map<int32_t, int>& counts);

    static void build_filtered_dist(
        float* row,
        int vocab_size,
        const SamplingParams& sp,
        const std::unordered_map<int32_t, int>& counts,
        std::vector<ProbCand>& out);

    static int32_t sample_from_dist(const std::vector<ProbCand>& dist, uint64_t& rng_state);
    bool can_use_gpu_topk(const SamplingParams& sp) const;

    static void build_dist_from_sorted_topk(
        const float* vals,
        const int32_t* idxs,
        int K,
        const SamplingParams& sp,
        std::vector<ProbCand>& out);

    void apply_gpu_penalties_and_suppress(
        float* d_logits_ptr,
        int B,
        const SamplingParams& sp,
        const std::unordered_map<int32_t, int>& counts,
        const int32_t* h_draft_ids = nullptr);

    void run_gpu_topk_batch(int B, int K);

    int32_t sample_token(
        const SamplingParams& sp,
        uint64_t& rng_state,
        const std::unordered_map<int32_t, int>& counts,
        std::vector<ProbCand>& scratch_dist);

    int32_t sample_token_with_grammar(
        const SamplingParams& sp,
        uint64_t& rng_state,
        const std::unordered_map<int32_t, int>& counts,
        std::vector<ProbCand>& scratch_dist,
        zako_grammar::JsonGrammarMask* grammar,
        int mask_slot = 0);

    static double next_rand01(uint64_t& rng_state);

    GenStats generate(
        const std::vector<int32_t>& prompt_ids,
        int max_new,
        const std::unordered_set<int32_t>& stops,
        const SamplingParams& sp,
        bool stream_protocol,
        const std::string& mode = "auto",
        int gamma = 4,
        const VisionPrefillPlan& plan = {});

    // Serve-batch protocol & helpers (zako_gemma4_serve.cuh)
    static zako_grammar::GrammarMode parse_grammar_mode_str(const std::string& s);
    static void parse_csv_strings(const std::string& csv, std::vector<std::string>& out);
    static bool parse_i32_csv_local(const std::string& csv, std::vector<int32_t>& out);
    int run_serve_batch(const SamplingParams& default_sp, zako_ipc::ZkipUdsClient* uds_client = nullptr);
};

} // namespace gemma4
