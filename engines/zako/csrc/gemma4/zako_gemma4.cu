#include "gemma4_format.hpp"
#include "gemma4_kernels.cuh"
#include "gemma4_assistant.cuh"
#include "gemma4_prefix_cache.hpp"
#include "gemma4_flash_decode.cuh"
#include "gemma4_uva_spill.cuh"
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

class Gemma4Engine {
public:
    Gemma4Config cfg;
    int          max_seq     = 8192;
    bool         use_fp8_kv    = true;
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

    __nv_bfloat16* d_embed_tokens = nullptr;
    __nv_bfloat16* d_final_norm   = nullptr;
    std::vector<DeviceLayer>  layers;
    std::vector<LayerKVCache> kv_caches;
    Gemma4PrefixCache         prefix_cache;

    // Scratch buffers
    int32_t*       d_token_ids    = nullptr; // [chunk_cap]
    int32_t*       d_pos          = nullptr; // [1]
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
    bool           apx_gpu_topk       = true;
    float*         d_attn_split_m   = nullptr; // [16 * 16 * 16]
    float*         d_attn_split_l   = nullptr; // [16 * 16 * 16]
    float*         d_attn_split_out = nullptr; // [16 * 16 * 16 * max_head_dim]
    cudaGraphExec_t verify_graph_exec[9] = {};   // CUDA graphs for B=2..8 spec verify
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

    ~Gemma4Engine() {
        if (decode_graph_exec) cudaGraphExecDestroy(decode_graph_exec);
        for (cudaGraphExec_t g : slot_decode_graphs) {
            if (g) cudaGraphExecDestroy(g);
        }
        for (int b = 0; b < 9; ++b) {
            if (verify_graph_exec[b]) cudaGraphExecDestroy(verify_graph_exec[b]);
        }
        flash_decode_scratch.destroy();
        grammar_mask_buf.free_buffers();
        uva_allocator.free_all();
        if (cublas) cublasDestroy(cublas);
        if (lt_nvfp4_op_desc) cublasLtMatmulDescDestroy(lt_nvfp4_op_desc);
        if (lt_fp8_op_desc) cublasLtMatmulDescDestroy(lt_fp8_op_desc);
        if (cublas_lt) cublasLtDestroy(cublas_lt);
        if (stream) cudaStreamDestroy(stream);
        for (void* p : gpu_allocs) {
            if (p) cudaFree(p);
        }
        for (void* p : host_pinned_allocs) cudaFreeHost(p);
    }

    template <typename T>
    T* alloc_gpu(size_t count) {
        T* ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
        total_gpu_bytes += count * sizeof(T);
        gpu_allocs.push_back(ptr);
        return ptr;
    }

    template <typename T>
    T* upload_tensor(const G4TensorView& tv, bool required, const std::string& label) {
        if (!tv.valid()) {
            if (required) {
                std::fprintf(stderr, "[zako-gemma4] Missing required tensor: %s\n", label.c_str());
                std::exit(1);
            }
            return nullptr;
        }
        if (d_weight_slab != nullptr) {
            return reinterpret_cast<T*>(d_weight_slab + tv.rel_offset);
        }
        void* d_ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ptr, tv.nbytes));
        CUDA_CHECK(cudaMemcpy(d_ptr, tv.data, tv.nbytes, cudaMemcpyHostToDevice));
        if (model_file.fd() >= 0 && tv.nbytes > 0) {
            ::posix_fadvise(model_file.fd(), static_cast<off_t>(tv.abs_offset),
                            static_cast<off_t>(tv.nbytes), POSIX_FADV_DONTNEED);
        }
        total_gpu_bytes += tv.nbytes;
        gpu_allocs.push_back(d_ptr);
        return static_cast<T*>(d_ptr);
    }

    static bool is_moe_expert_tensor_name(const std::string& name) {
        if (name.find(".exp.gate_packed") != std::string::npos ||
            name.find(".exp.gate_scale")  != std::string::npos ||
            name.find(".exp.up_packed")   != std::string::npos ||
            name.find(".exp.up_scale")    != std::string::npos ||
            name.find(".exp.down_packed") != std::string::npos ||
            name.find(".exp.down_scale")  != std::string::npos) {
            return true;
        }
        if (name.find(".experts.") != std::string::npos &&
            (name.find("packed") != std::string::npos || name.find("scale") != std::string::npos) &&
            name.find("global_scale") == std::string::npos &&
            name.find("_wgs") == std::string::npos) {
            return true;
        }
        return false;
    }

    void load_weight_slab_streaming(
        size_t est_non_expert_weight_bytes,
        size_t est_kv_bytes,
        size_t est_scratch_bytes)
    {
        const uint64_t payload_sz = model_file.payload_size();
        if (payload_sz == 0) return;

        vram_cap_bytes = Gemma4UvaSpillPlan::detect_vram_cap_bytes(0);
        const size_t assistant_bytes = has_assistant ? assistant.total_vram_bytes() : 0;
        const size_t full_vram_needed =
            static_cast<size_t>(payload_sz) + est_kv_bytes + est_scratch_bytes + assistant_bytes;

        if (full_vram_needed <= vram_cap_bytes) {
            // Fast full-VRAM slab path (e.g., DGX GB10 30 GiB cap) — zero overhead
            uva_spill_active = false;
            CUDA_CHECK(cudaMalloc(&d_weight_slab, payload_sz));
            total_gpu_bytes += static_cast<size_t>(payload_sz);
            gpu_allocs.push_back(d_weight_slab);

            constexpr size_t kChunk = 64ULL * 1024ULL * 1024ULL;
            void* h_stage = nullptr;
            CUDA_CHECK(cudaMallocHost(&h_stage, std::min<uint64_t>(kChunk, payload_sz)));

            const int fd = model_file.fd();
            const uint64_t data_start = model_file.header().data_start;
            uint64_t copied = 0;
            while (copied < payload_sz) {
                size_t to_read = static_cast<size_t>(std::min<uint64_t>(kChunk, payload_sz - copied));
                size_t got = 0;
                while (got < to_read) {
                    ssize_t r = ::pread(fd, static_cast<uint8_t*>(h_stage) + got,
                                        to_read - got, static_cast<off_t>(data_start + copied + got));
                    if (r <= 0) {
                        std::fprintf(stderr, "[zako-gemma4] pread failed at offset %llu\n",
                                     static_cast<unsigned long long>(data_start + copied + got));
                        cudaFreeHost(h_stage);
                        std::exit(1);
                    }
                    got += static_cast<size_t>(r);
                }
                CUDA_CHECK(cudaMemcpy(d_weight_slab + copied, h_stage, to_read, cudaMemcpyHostToDevice));
                ::posix_fadvise(fd, static_cast<off_t>(data_start + copied), static_cast<off_t>(to_read),
                                POSIX_FADV_DONTNEED);
                copied += to_read;
            }
            CUDA_CHECK(cudaFreeHost(h_stage));
            return;
        }

        // UVA cold-expert spill path (e.g., RTX 5070 Ti 16 GB / 11,412 MiB cap or ZAKO_VRAM_CAP_MIB override)
        uva_spill_active = true;
        d_weight_slab = nullptr;

        const size_t non_expert_vram_bytes =
            est_non_expert_weight_bytes + est_kv_bytes + est_scratch_bytes + assistant_bytes;
        Gemma4ExpertLayout expert_layout =
            Gemma4ExpertLayout::from_dims(cfg.hidden_size, cfg.moe_intermediate_size);

        Gemma4UvaSpillPlan spill_plan;
        spill_plan.num_layers            = cfg.num_hidden_layers;
        spill_plan.num_experts_per_layer = cfg.num_experts;
        if (const char* prof_path = std::getenv("ZAKO_GEMMA4_ROUTING_PROFILE")) {
            if (*prof_path) {
                std::string perr;
                if (!spill_plan.load_routing_profile(prof_path, &perr)) {
                    std::fprintf(stderr, "[zako-gemma4] Routing profile warning: %s\n", perr.c_str());
                }
            }
        }

        std::string plan_err;
        if (!spill_plan.build(
                cfg.num_hidden_layers, cfg.num_experts,
                expert_layout.total_expert_bytes,
                non_expert_vram_bytes, vram_cap_bytes,
                Gemma4UvaSpillPlan::kDefaultSafetyHeadroomBytes,
                false, &plan_err)) {
            std::fprintf(stderr, "[zako-gemma4] UVA spill plan failed: %s\n", plan_err.c_str());
            std::exit(1);
        }
        spill_plan.print_summary(stderr);

        std::string alloc_err;
        if (!uva_allocator.allocate(spill_plan, expert_layout, cudaHostAllocMapped, nullptr, &alloc_err)) {
            std::fprintf(stderr, "[zako-gemma4] UVA allocator failed: %s\n", alloc_err.c_str());
            std::exit(1);
        }
        total_gpu_bytes += uva_allocator.vram_bytes;

        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            for (int e = 0; e < cfg.num_experts; ++e) {
                std::string lerr;
                if (!uva_allocator.stream_load_expert_from_g4file(model_file, l, e, stream, &lerr)) {
                    std::fprintf(stderr, "[zako-gemma4] UVA expert stream load failed (L%d E%d): %s\n",
                                 l, e, lerr.c_str());
                    std::exit(1);
                }
            }
        }
        uva_allocator.release_staging_buffer();
    }

    G4TensorView find_any(const std::string& a, const std::string& b = "") const {
        G4TensorView v = model_file.find_flex(a);
        if (v.valid() || b.empty()) return v;
        return model_file.find_flex(b);
    }

    DeviceLinearF8 load_linear_f8(const std::string& hf_prefix, const std::string& short_name, bool required) {
        DeviceLinearF8 lin;
        G4TensorView wv = find_any(short_name, hf_prefix + ".weight");
        if (!wv.valid()) {
            if (required) {
                std::fprintf(stderr, "[zako-gemma4] Missing F8 linear weight: %s / %s.weight\n",
                             short_name.c_str(), hf_prefix.c_str());
                std::exit(1);
            }
            return lin;
        }
        lin.N = static_cast<int>(wv.shape[0]);
        lin.K = static_cast<int>(wv.shape[1]);
        lin.weight = upload_tensor<uint8_t>(wv, true, short_name);

        G4TensorView sv = find_any(short_name + ".weight_scale", hf_prefix + ".weight_scale");
        lin.scale = upload_tensor<__nv_bfloat16>(sv, false, short_name + ".weight_scale");
        return lin;
    }

    DeviceLinearNVFP4 load_linear_nvfp4(const std::string& hf_prefix, const std::string& short_base, bool required) {
        DeviceLinearNVFP4 lin;
        G4TensorView wv = find_any(short_base + "_packed", hf_prefix + ".weight_packed");
        if (!wv.valid()) {
            if (required) {
                std::fprintf(stderr, "[zako-gemma4] Missing NVFP4 weight_packed: %s / %s\n",
                             short_base.c_str(), hf_prefix.c_str());
                std::exit(1);
            }
            return lin;
        }
        lin.N = static_cast<int>(wv.shape[0]);
        lin.K = static_cast<int>(wv.shape[1]) * 2; // 2 E2M1 nibbles per byte
        lin.weight_packed = upload_tensor<uint8_t>(wv, true, short_base + "_packed");

        G4TensorView sv = find_any(short_base + "_scale", hf_prefix + ".weight_scale");
        lin.weight_scale = upload_tensor<uint8_t>(sv, true, short_base + "_scale");

        G4TensorView gv = find_any(short_base + "_wgs", hf_prefix + ".weight_global_scale");
        float gscale = read_scalar_tensor(gv, 1.0f);
        lin.inv_global_scale = (gscale > 0.0f) ? (1.0f / gscale) : 1.0f;
        return lin;
    }

    bool load(const std::string& model_path, const std::string& assistant_path,
              int max_seq_in, bool fp8_kv, bool q4_lmhead = true,
              int max_slots_in = 1, int max_parked_slots_in = 0) {
        max_seq          = std::max(64, max_seq_in);
        use_fp8_kv       = fp8_kv;
        use_q4_lmhead    = q4_lmhead;
        max_batch_slots  = std::max(1, std::min(max_slots_in, zako_kv::ParkedSlotScheduler::kMaxActiveSlots));
        max_parked_slots = std::max(0, std::min(max_parked_slots_in, zako_kv::ParkedSlotScheduler::kMaxParkedSlots));
        total_kv_slots   = std::min(zako_kv::ParkedSlotScheduler::kMaxTotalSlots, max_batch_slots + max_parked_slots);
        slot_scheduler.init(max_batch_slots, max_parked_slots);

        if (tokenizer_path.empty()) {
            size_t slash = model_path.find_last_of('/');
            std::string dir = (slash == std::string::npos) ? "." : model_path.substr(0, slash);
            tokenizer_path = dir + "/tokenizer.json";
        }
        if (const char* env_fd = std::getenv("ZAKO_GEMMA4_FLASH_DECODE")) {
            if (std::string(env_fd) == "0") use_flash_decode = false;
            else if (std::string(env_fd) == "1") use_flash_decode = true;
        }

        std::string err;
        if (!model_file.open_file(model_path, &err)) {
            std::fprintf(stderr, "[zako-gemma4] %s\n", err.c_str());
            return false;
        }

        if (!assistant_path.empty()) {
            std::string aerr;
            if (assistant.load(assistant_path, &aerr)) {
                has_assistant = true;
                std::fprintf(stderr, "[zako-gemma4] Loaded assistant: %s (%u tensors, %.2f MiB VRAM)\n",
                             assistant_path.c_str(), assistant.model_file.header().n_tensors,
                             static_cast<double>(assistant.total_vram_bytes()) / (1024.0 * 1024.0));
            } else {
                std::fprintf(stderr, "[zako-gemma4] Failed to load assistant %s: %s\n",
                             assistant_path.c_str(), aerr.c_str());
                return false;
            }
        }

        use_paged_global_kv = (!has_assistant || total_kv_slots > 1);
        if (const char* env_pkv = std::getenv("ZAKO_GEMMA4_PAGED_KV")) {
            if (std::string(env_pkv) == "0") use_paged_global_kv = false;
            else if (std::string(env_pkv) == "1") use_paged_global_kv = true;
        }

        CUDA_CHECK(cudaStreamCreate(&stream));
        CUBLAS_CHECK(cublasCreate(&cublas));
        CUBLAS_CHECK(cublasSetStream(cublas, stream));

        // Pre-scan mmap header metadata (zero GPU allocations) to size VRAM cap & UVA spill plan accurately
        G4TensorView emb_tv = find_any("embed_tokens", "embed_tokens.weight");
        if (!emb_tv.valid()) {
            std::fprintf(stderr, "[zako-gemma4] Missing embed_tokens in %s\n", model_path.c_str());
            return false;
        }
        if (emb_tv.ndim >= 2) {
            cfg.vocab_size  = static_cast<int>(emb_tv.shape[0]);
            cfg.hidden_size = static_cast<int>(emb_tv.shape[1]);
        }

        int detected_layers = 0;
        while (find_any("L" + std::to_string(detected_layers) + ".input_layernorm",
                        "layers." + std::to_string(detected_layers) + ".input_layernorm.weight").valid()) {
            ++detected_layers;
        }
        if (detected_layers > 0) cfg.num_hidden_layers = detected_layers;

        // Detect expert dimensions & pre-estimate KV + non-expert weights + scratch VRAM
        if (cfg.num_hidden_layers > 0) {
            G4TensorView r0 = find_any("L0.router.proj", "layers.0.router.proj.weight");
            if (r0.valid()) cfg.num_experts = static_cast<int>(r0.shape[0]);
            G4TensorView s_gp0 = model_file.find("L0.exp.gate_packed");
            if (s_gp0.valid()) {
                cfg.moe_intermediate_size = static_cast<int>(s_gp0.shape[1]);
            } else {
                G4TensorView e0 = find_any("layers.0.experts.0.gate_packed", "layers.0.experts.0.gate_proj.weight_packed");
                if (e0.valid()) cfg.moe_intermediate_size = static_cast<int>(e0.shape[0]);
            }
            G4TensorView m0 = find_any("L0.mlp.gate_packed", "layers.0.mlp.gate_proj.weight_packed");
            if (m0.valid()) cfg.intermediate_size = static_cast<int>(m0.shape[0]);
        }

        size_t est_non_expert_weight_bytes = 0;
        for (const auto& ent : model_file.entries()) {
            char nb[129];
            std::memcpy(nb, ent.name, 128);
            nb[128] = '\0';
            if (!is_moe_expert_tensor_name(std::string(nb))) {
                est_non_expert_weight_bytes += static_cast<size_t>(ent.nbytes);
            }
        }

        // Under tight VRAM caps (<= 12 GiB), cap prefill chunk_cap to 1024 to save ~830 MiB scratch for hot experts
        const size_t probe_cap = Gemma4UvaSpillPlan::detect_vram_cap_bytes(0);
        if (probe_cap <= (12ULL << 30)) {
            chunk_cap = std::min(chunk_cap, 1024);
        }

        size_t est_kv_bytes = 0;
        int est_max_q_dim = 0, est_max_kv_dim = 0, est_max_q_heads = 16, est_max_kv_heads = 8;
        const size_t kv_elem_sz = use_fp8_kv ? sizeof(uint8_t) : sizeof(__nv_bfloat16);
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            std::string lp = "layers." + std::to_string(l);
            std::string sp = "L" + std::to_string(l);
            G4TensorView qv = find_any(sp + ".attn.q_proj", lp + ".self_attn.q_proj.weight");
            G4TensorView kv = find_any(sp + ".attn.k_proj", lp + ".self_attn.k_proj.weight");
            G4TensorView vv = find_any(sp + ".attn.v_proj", lp + ".self_attn.v_proj.weight");
            bool is_glob = (!vv.valid()) || cfg.is_global_layer(l);
            int hd = is_glob ? cfg.global_head_dim : cfg.head_dim;
            int qn = qv.valid() ? static_cast<int>(qv.shape[0]) : (16 * hd);
            int kn = kv.valid() ? static_cast<int>(kv.shape[0]) : ((is_glob ? 2 : 8) * hd);
            int nkvh = kn / std::max(1, hd);
            est_max_q_dim    = std::max(est_max_q_dim, qn);
            est_max_kv_dim   = std::max(est_max_kv_dim, kn);
            est_max_q_heads  = std::max(est_max_q_heads, qn / std::max(1, hd));
            est_max_kv_heads = std::max(est_max_kv_heads, nkvh);
            if (is_glob && use_paged_global_kv) {
                const size_t vram_toks = static_cast<size_t>((max_seq + kGemma4KvPageTokens - 1) / kGemma4KvPageTokens)
                                       * static_cast<size_t>(kGemma4KvPageTokens);
                est_kv_bytes += 2ULL * vram_toks * nkvh * hd * kv_elem_sz;
            } else if (!is_glob) {
                int cap = std::min(max_seq, cfg.sliding_window + chunk_cap);
                const char* zev = std::getenv("ZAKO_ZERO_EXTRA_VRAM");
                bool use_uva_extra = (zev == nullptr || std::string(zev) != "0");
                size_t vram_slots = (total_kv_slots > 1 && use_uva_extra) ? 1ULL : static_cast<size_t>(total_kv_slots);
                est_kv_bytes += vram_slots * 2ULL * static_cast<size_t>(cap) * nkvh * hd * kv_elem_sz;
            } else {
                est_kv_bytes += 2ULL * static_cast<size_t>(max_seq) * nkvh * hd * kv_elem_sz;
            }
        }

        size_t est_scratch_bytes = 0;
        {
            const size_t cc = static_cast<size_t>(chunk_cap);
            const size_t D  = static_cast<size_t>(cfg.hidden_size);
            const size_t I  = static_cast<size_t>(cfg.intermediate_size);
            const size_t MI = static_cast<size_t>(cfg.moe_intermediate_size);
            const size_t TK = static_cast<size_t>(cfg.top_k_experts);
            const size_t max_w_elems = std::max({
                static_cast<size_t>(est_max_q_dim) * D,
                D * static_cast<size_t>(est_max_q_dim),
                I * D
            });
            const size_t max_x_dim = std::max({D, static_cast<size_t>(est_max_q_dim), I});
            est_scratch_bytes += cc * (5 * D + 2 * est_max_q_dim + 2 * est_max_kv_dim + 3 * I) * sizeof(float);
            est_scratch_bytes += cc * TK * (3 * MI + D) * sizeof(float) + cc * TK * (D + MI) * sizeof(__nv_bfloat16);
            est_scratch_bytes += (max_w_elems + cc * max_x_dim) * sizeof(__nv_bfloat16);
            est_scratch_bytes += static_cast<size_t>(has_assistant ? 16 : 1) * cfg.vocab_size * sizeof(float);
            est_scratch_bytes += (64ULL << 20); // cuBLASLt ws + FlashAttn + FlashDecode + topk + ptr tables
            if (use_q4_lmhead) {
                est_scratch_bytes += static_cast<size_t>(cfg.vocab_size) * (D / 2)
                                   + static_cast<size_t>(cfg.vocab_size) * (D >> 5) * sizeof(__half);
            }
        }

        auto t_load0 = std::chrono::steady_clock::now();
        load_weight_slab_streaming(est_non_expert_weight_bytes, est_kv_bytes, est_scratch_bytes);
        double load_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
        if (!uva_spill_active) {
            std::fprintf(stderr, "[zako-gemma4] Streamed %.2f GiB weight slab to GPU in %.2fs\n",
                         static_cast<double>(model_file.payload_size()) / (1024.0 * 1024.0 * 1024.0), load_sec);
        } else {
            std::fprintf(stderr, "[zako-gemma4] Streamed UVA-spilled MoE experts (VRAM=%.2f MiB, UVA=%.2f MiB) in %.2fs\n",
                         uva_allocator.vram_bytes / 1048576.0, uva_allocator.uva_host_bytes / 1048576.0, load_sec);
        }

        d_embed_tokens = upload_tensor<__nv_bfloat16>(emb_tv, true, "embed_tokens");
        d_final_norm   = upload_tensor<__nv_bfloat16>(find_any("norm", "norm.weight"), true, "norm");

        layers.resize(cfg.num_hidden_layers);
        kv_caches.resize(cfg.num_hidden_layers);
        slot_decode_graphs.assign(static_cast<size_t>(total_kv_slots), nullptr);
        if (total_kv_slots > 1) {
            slot_kv_caches.assign(static_cast<size_t>(total_kv_slots),
                                  std::vector<LayerKVCache>(cfg.num_hidden_layers));
        }

        global_layer_indices.clear();
        global_layer_page_bytes.clear();
        h_k_page_ptrs.clear();
        h_v_page_ptrs.clear();
        d_k_page_ptrs.clear();
        d_v_page_ptrs.clear();
        if (use_paged_global_kv) {
            global_vram_pages = (max_seq + kGemma4KvPageTokens - 1) / kGemma4KvPageTokens;
            global_max_logical_pages = global_vram_pages;
            const size_t pt_elems = static_cast<size_t>(total_kv_slots) * static_cast<size_t>(global_max_logical_pages);
            CUDA_CHECK(cudaHostAlloc(&h_global_page_table, pt_elems * sizeof(int32_t), cudaHostAllocMapped));
            CUDA_CHECK(cudaHostGetDevicePointer(&d_global_page_table, h_global_page_table, 0));
            host_pinned_allocs.push_back(h_global_page_table);
            for (size_t i = 0; i < pt_elems; ++i) {
                h_global_page_table[i] = -1;
            }
        }

        int max_q_dim  = 0;
        int max_kv_dim = 0;

        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            DeviceLayer& dl = layers[l];
            std::string lp = "layers." + std::to_string(l);
            std::string sp = "L" + std::to_string(l);

            dl.q_proj = load_linear_f8(lp + ".self_attn.q_proj", sp + ".attn.q_proj", true);
            dl.k_proj = load_linear_f8(lp + ".self_attn.k_proj", sp + ".attn.k_proj", true);
            dl.v_proj = load_linear_f8(lp + ".self_attn.v_proj", sp + ".attn.v_proj", false); // absent on global K==V layers
            dl.o_proj = load_linear_f8(lp + ".self_attn.o_proj", sp + ".attn.o_proj", true);

            // Global layer detection: either K==V (no v_proj) or config modulo 6 == 5
            dl.is_global  = (dl.v_proj.weight == nullptr) || cfg.is_global_layer(l);
            dl.head_dim   = dl.is_global ? cfg.global_head_dim : cfg.head_dim;
            dl.n_kv_heads = dl.k_proj.N / dl.head_dim;
            dl.rotary_dim = dl.is_global
                ? static_cast<int>(std::round(dl.head_dim * cfg.global_partial_rotary))
                : dl.head_dim;
            dl.rope_theta = dl.is_global ? cfg.global_rope_theta : cfg.sliding_rope_theta;

            max_q_dim  = std::max(max_q_dim,  dl.q_proj.N);
            max_kv_dim = std::max(max_kv_dim, dl.k_proj.N);

            dl.input_layernorm     = upload_tensor<__nv_bfloat16>(find_any(sp + ".input_layernorm", lp + ".input_layernorm.weight"), true, sp + ".input_layernorm");
            dl.post_attn_layernorm = upload_tensor<__nv_bfloat16>(find_any(sp + ".post_attention_layernorm", lp + ".post_attention_layernorm.weight"), true, sp + ".post_attention_layernorm");
            dl.pre_ff_layernorm    = upload_tensor<__nv_bfloat16>(find_any(sp + ".pre_feedforward_layernorm", lp + ".pre_feedforward_layernorm.weight"), true, sp + ".pre_feedforward_layernorm");
            dl.post_ff_layernorm_1 = upload_tensor<__nv_bfloat16>(find_any(sp + ".post_feedforward_layernorm_1", lp + ".post_feedforward_layernorm_1.weight"), false, sp + ".post_feedforward_layernorm_1");
            dl.pre_ff_layernorm_2  = upload_tensor<__nv_bfloat16>(find_any(sp + ".pre_feedforward_layernorm_2", lp + ".pre_feedforward_layernorm_2.weight"), false, sp + ".pre_feedforward_layernorm_2");
            dl.post_ff_layernorm_2 = upload_tensor<__nv_bfloat16>(find_any(sp + ".post_feedforward_layernorm_2", lp + ".post_feedforward_layernorm_2.weight"), false, sp + ".post_feedforward_layernorm_2");
            dl.post_ff_layernorm   = upload_tensor<__nv_bfloat16>(find_any(sp + ".post_feedforward_layernorm", lp + ".post_feedforward_layernorm.weight"), true, sp + ".post_feedforward_layernorm");

            dl.layer_scalar = read_scalar_tensor(find_any(sp + ".layer_scalar", lp + ".layer_scalar"), 1.0f);
            dl.q_norm       = upload_tensor<__nv_bfloat16>(find_any(sp + ".attn.q_norm", lp + ".self_attn.q_norm.weight"), false, sp + ".attn.q_norm");
            dl.k_norm       = upload_tensor<__nv_bfloat16>(find_any(sp + ".attn.k_norm", lp + ".self_attn.k_norm.weight"), false, sp + ".attn.k_norm");

            dl.k_scale = read_scalar_tensor(find_any(sp + ".attn.k_scale", lp + ".self_attn.k_scale"), 1.0f);
            dl.v_scale = read_scalar_tensor(find_any(sp + ".attn.v_scale", lp + ".self_attn.v_scale"), 1.0f);

            // Shared MLP (NVFP4)
            dl.mlp_gate = load_linear_nvfp4(lp + ".mlp.gate_proj", sp + ".mlp.gate", true);
            dl.mlp_up   = load_linear_nvfp4(lp + ".mlp.up_proj",   sp + ".mlp.up",   true);
            dl.mlp_down = load_linear_nvfp4(lp + ".mlp.down_proj", sp + ".mlp.down", true);
            cfg.intermediate_size = dl.mlp_gate.N;

            // MoE Router & 128 Experts (supports stacked 3D L{l}.exp.* and per-expert layers.{l}.experts.{e}.*)
            G4TensorView rproj = find_any(sp + ".router.proj", lp + ".router.proj.weight");
            if (rproj.valid()) {
                cfg.num_experts = static_cast<int>(rproj.shape[0]);
                dl.router_proj             = upload_tensor<__nv_bfloat16>(rproj, true, sp + ".router.proj");
                dl.router_scale            = upload_tensor<__nv_bfloat16>(find_any(sp + ".router.scale", lp + ".router.scale"), false, sp + ".router.scale");
                dl.router_per_expert_scale = upload_tensor<__nv_bfloat16>(find_any(sp + ".router.per_expert_scale", lp + ".router.per_expert_scale"), false, sp + ".router.per_expert_scale");

                dl.experts.resize(cfg.num_experts);
                G4TensorView s_gp = model_file.find(sp + ".exp.gate_packed");
                if (uva_spill_active) {
                    // UVA cold-expert spill active: bind device pointers directly from Gemma4UvaAllocator
                    int exp_inter = cfg.moe_intermediate_size;
                    int exp_k_in  = cfg.hidden_size;
                    int exp_d_out = cfg.hidden_size;
                    int exp_d_in  = cfg.moe_intermediate_size;
                    const float* h_gw = nullptr;
                    const float* h_uw = nullptr;
                    const float* h_dw = nullptr;
                    if (s_gp.valid()) {
                        G4TensorView s_gw = model_file.find(sp + ".exp.gate_wgs");
                        G4TensorView s_uw = model_file.find(sp + ".exp.up_wgs");
                        G4TensorView s_dw = model_file.find(sp + ".exp.down_wgs");
                        h_gw = static_cast<const float*>(s_gw.data);
                        h_uw = static_cast<const float*>(s_uw.data);
                        h_dw = static_cast<const float*>(s_dw.data);
                    }
                    for (int e = 0; e < cfg.num_experts; ++e) {
                        Gemma4ExpertDevicePtrs ep = uva_allocator.get_expert_ptrs(l, e);
                        float g_igs = 1.0f, u_igs = 1.0f, d_igs = 1.0f;
                        if (s_gp.valid()) {
                            g_igs = (h_gw && h_gw[e] > 0.0f) ? (1.0f / h_gw[e]) : 1.0f;
                            u_igs = (h_uw && h_uw[e] > 0.0f) ? (1.0f / h_uw[e]) : 1.0f;
                            d_igs = (h_dw && h_dw[e] > 0.0f) ? (1.0f / h_dw[e]) : 1.0f;
                        } else {
                            std::string ebase = lp + ".experts." + std::to_string(e);
                            float gs = read_scalar_tensor(find_any(ebase + ".gate_wgs", ebase + ".gate_proj.weight_global_scale"), 1.0f);
                            float us = read_scalar_tensor(find_any(ebase + ".up_wgs",   ebase + ".up_proj.weight_global_scale"), 1.0f);
                            float ds = read_scalar_tensor(find_any(ebase + ".down_wgs", ebase + ".down_proj.weight_global_scale"), 1.0f);
                            g_igs = (gs > 0.0f) ? (1.0f / gs) : 1.0f;
                            u_igs = (us > 0.0f) ? (1.0f / us) : 1.0f;
                            d_igs = (ds > 0.0f) ? (1.0f / ds) : 1.0f;
                        }
                        dl.experts[e].gate = {ep.gate_packed, ep.gate_scale, g_igs, exp_inter, exp_k_in};
                        dl.experts[e].up   = {ep.up_packed,   ep.up_scale,   u_igs, exp_inter, exp_k_in};
                        dl.experts[e].down = {ep.down_packed, ep.down_scale, d_igs, exp_d_out, exp_d_in};
                    }
                } else if (s_gp.valid()) {
                    // Fast stacked 3D expert tensors [num_experts, N, K/2]
                    G4TensorView s_gs  = model_file.find(sp + ".exp.gate_scale");
                    G4TensorView s_gw  = model_file.find(sp + ".exp.gate_wgs");
                    G4TensorView s_up  = model_file.find(sp + ".exp.up_packed");
                    G4TensorView s_us  = model_file.find(sp + ".exp.up_scale");
                    G4TensorView s_uw  = model_file.find(sp + ".exp.up_wgs");
                    G4TensorView s_dp  = model_file.find(sp + ".exp.down_packed");
                    G4TensorView s_ds  = model_file.find(sp + ".exp.down_scale");
                    G4TensorView s_dw  = model_file.find(sp + ".exp.down_wgs");

                    uint8_t* d_gp = upload_tensor<uint8_t>(s_gp, true, sp + ".exp.gate_packed");
                    uint8_t* d_gs = upload_tensor<uint8_t>(s_gs, true, sp + ".exp.gate_scale");
                    uint8_t* d_up = upload_tensor<uint8_t>(s_up, true, sp + ".exp.up_packed");
                    uint8_t* d_us = upload_tensor<uint8_t>(s_us, true, sp + ".exp.up_scale");
                    uint8_t* d_dp = upload_tensor<uint8_t>(s_dp, true, sp + ".exp.down_packed");
                    uint8_t* d_ds = upload_tensor<uint8_t>(s_ds, true, sp + ".exp.down_scale");

                    const float* h_gw = static_cast<const float*>(s_gw.data);
                    const float* h_uw = static_cast<const float*>(s_uw.data);
                    const float* h_dw = static_cast<const float*>(s_dw.data);

                    int exp_inter = static_cast<int>(s_gp.shape[1]);
                    int exp_k_in  = static_cast<int>(s_gp.shape[2]) * 2;
                    int exp_d_out = static_cast<int>(s_dp.shape[1]);
                    int exp_d_in  = static_cast<int>(s_dp.shape[2]) * 2;
                    if (l == 0) cfg.moe_intermediate_size = exp_inter;

                    size_t gp_stride = static_cast<size_t>(exp_inter) * (exp_k_in / 2);
                    size_t gs_stride = static_cast<size_t>(exp_inter) * (exp_k_in / 16);
                    size_t dp_stride = static_cast<size_t>(exp_d_out) * (exp_d_in / 2);
                    size_t ds_stride = static_cast<size_t>(exp_d_out) * (exp_d_in / 16);

                    for (int e = 0; e < cfg.num_experts; ++e) {
                        dl.experts[e].gate = {d_gp + e * gp_stride, d_gs + e * gs_stride, (h_gw && h_gw[e] > 0.0f) ? (1.0f / h_gw[e]) : 1.0f, exp_inter, exp_k_in};
                        dl.experts[e].up   = {d_up + e * gp_stride, d_us + e * gs_stride, (h_uw && h_uw[e] > 0.0f) ? (1.0f / h_uw[e]) : 1.0f, exp_inter, exp_k_in};
                        dl.experts[e].down = {d_dp + e * dp_stride, d_ds + e * ds_stride, (h_dw && h_dw[e] > 0.0f) ? (1.0f / h_dw[e]) : 1.0f, exp_d_out, exp_d_in};
                    }
                } else {
                    for (int e = 0; e < cfg.num_experts; ++e) {
                        std::string ep = lp + ".experts." + std::to_string(e);
                        dl.experts[e].gate = load_linear_nvfp4(ep + ".gate_proj", ep + ".gate", true);
                        dl.experts[e].up   = load_linear_nvfp4(ep + ".up_proj",   ep + ".up",   true);
                        dl.experts[e].down = load_linear_nvfp4(ep + ".down_proj", ep + ".down", true);
                        if (l == 0 && e == 0) cfg.moe_intermediate_size = dl.experts[e].gate.N;
                    }
                }

                // Upload device pointer tables for zero-CPU-sync GPU MoE
                int ne = cfg.num_experts;
                std::vector<const uint8_t*> h_gp(ne), h_gs(ne), h_up(ne), h_us(ne), h_dp(ne), h_ds(ne);
                std::vector<float> h_gigs(ne), h_uigs(ne), h_digs(ne);
                for (int e = 0; e < ne; ++e) {
                    h_gp[e]   = dl.experts[e].gate.weight_packed;
                    h_gs[e]   = dl.experts[e].gate.weight_scale;
                    h_gigs[e] = dl.experts[e].gate.inv_global_scale;
                    h_up[e]   = dl.experts[e].up.weight_packed;
                    h_us[e]   = dl.experts[e].up.weight_scale;
                    h_uigs[e] = dl.experts[e].up.inv_global_scale;
                    h_dp[e]   = dl.experts[e].down.weight_packed;
                    h_ds[e]   = dl.experts[e].down.weight_scale;
                    h_digs[e] = dl.experts[e].down.inv_global_scale;
                }
                dl.d_exp_gate_p   = alloc_gpu<const uint8_t*>(ne);
                dl.d_exp_gate_s   = alloc_gpu<const uint8_t*>(ne);
                dl.d_exp_gate_igs = alloc_gpu<float>(ne);
                dl.d_exp_up_p     = alloc_gpu<const uint8_t*>(ne);
                dl.d_exp_up_s     = alloc_gpu<const uint8_t*>(ne);
                dl.d_exp_up_igs   = alloc_gpu<float>(ne);
                dl.d_exp_down_p   = alloc_gpu<const uint8_t*>(ne);
                dl.d_exp_down_s   = alloc_gpu<const uint8_t*>(ne);
                dl.d_exp_down_igs = alloc_gpu<float>(ne);

                CUDA_CHECK(cudaMemcpy(dl.d_exp_gate_p,   h_gp.data(),   ne * sizeof(uint8_t*), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dl.d_exp_gate_s,   h_gs.data(),   ne * sizeof(uint8_t*), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dl.d_exp_gate_igs, h_gigs.data(), ne * sizeof(float),    cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dl.d_exp_up_p,     h_up.data(),   ne * sizeof(uint8_t*), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dl.d_exp_up_s,     h_us.data(),   ne * sizeof(uint8_t*), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dl.d_exp_up_igs,   h_uigs.data(), ne * sizeof(float),    cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dl.d_exp_down_p,   h_dp.data(),   ne * sizeof(uint8_t*), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dl.d_exp_down_s,   h_ds.data(),   ne * sizeof(uint8_t*), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dl.d_exp_down_igs, h_digs.data(), ne * sizeof(float),    cudaMemcpyHostToDevice));
            }

            // Allocate KV cache for this layer.
            // Global layers use Dynamic Paged KV (512 tok/page): ONE shared Tier-0 VRAM pool
            // (0 B extra VRAM vs max_slots==1) + lazy Tier-1 mapped pinned host RAM overflow.
            // Sliding-window layers remain contiguous ring buffers (slots >= 1 in mapped UVA host RAM).
            LayerKVCache& kv = kv_caches[l];
            kv.is_sliding    = !dl.is_global;
            kv.d_page_table  = nullptr;
            kv.d_k_page_ptrs = nullptr;
            kv.d_v_page_ptrs = nullptr;
            size_t elem_sz = use_fp8_kv ? sizeof(uint8_t) : sizeof(__nv_bfloat16);
            if (!kv.is_sliding && use_paged_global_kv) {
                kv.cache_cap = max_seq;
                const size_t page_elems = static_cast<size_t>(kGemma4KvPageTokens) * dl.n_kv_heads * dl.head_dim;
                const size_t page_bytes = page_elems * elem_sz;
                const size_t pool_bytes = static_cast<size_t>(global_vram_pages) * page_bytes;
                void* k_base = nullptr;
                void* v_base = nullptr;
                CUDA_CHECK(cudaMalloc(&k_base, pool_bytes));
                CUDA_CHECK(cudaMalloc(&v_base, pool_bytes));
                total_gpu_bytes += 2ULL * pool_bytes;
                gpu_allocs.push_back(k_base);
                gpu_allocs.push_back(v_base);

                void** hk_ptrs = nullptr;
                void** hv_ptrs = nullptr;
                void*  dk_ptrs_raw = nullptr;
                void*  dv_ptrs_raw = nullptr;
                CUDA_CHECK(cudaHostAlloc(&hk_ptrs, static_cast<size_t>(kMaxGlobalPhysPages) * sizeof(void*), cudaHostAllocMapped));
                CUDA_CHECK(cudaHostAlloc(&hv_ptrs, static_cast<size_t>(kMaxGlobalPhysPages) * sizeof(void*), cudaHostAllocMapped));
                CUDA_CHECK(cudaHostGetDevicePointer(&dk_ptrs_raw, hk_ptrs, 0));
                CUDA_CHECK(cudaHostGetDevicePointer(&dv_ptrs_raw, hv_ptrs, 0));
                host_pinned_allocs.push_back(hk_ptrs);
                host_pinned_allocs.push_back(hv_ptrs);
                std::memset(hk_ptrs, 0, static_cast<size_t>(kMaxGlobalPhysPages) * sizeof(void*));
                std::memset(hv_ptrs, 0, static_cast<size_t>(kMaxGlobalPhysPages) * sizeof(void*));
                for (int p = 0; p < global_vram_pages; ++p) {
                    hk_ptrs[p] = static_cast<uint8_t*>(k_base) + static_cast<size_t>(p) * page_bytes;
                    hv_ptrs[p] = static_cast<uint8_t*>(v_base) + static_cast<size_t>(p) * page_bytes;
                }

                global_layer_indices.push_back(l);
                global_layer_page_bytes.push_back(page_bytes);
                h_k_page_ptrs.push_back(hk_ptrs);
                h_v_page_ptrs.push_back(hv_ptrs);
                d_k_page_ptrs.push_back(reinterpret_cast<void* const*>(dk_ptrs_raw));
                d_v_page_ptrs.push_back(reinterpret_cast<void* const*>(dv_ptrs_raw));

                kv.k_cache       = k_base;
                kv.v_cache       = v_base;
                kv.d_page_table  = d_global_page_table;
                kv.d_k_page_ptrs = d_k_page_ptrs.back();
                kv.d_v_page_ptrs = d_v_page_ptrs.back();

                if (total_kv_slots > 1) {
                    for (int s = 0; s < total_kv_slots; ++s) {
                        LayerKVCache& skv = slot_kv_caches[static_cast<size_t>(s)][l];
                        skv.is_sliding    = false;
                        skv.cache_cap     = max_seq;
                        skv.k_cache       = k_base;
                        skv.v_cache       = v_base;
                        skv.d_page_table  = d_global_page_table
                                          + static_cast<size_t>(s) * static_cast<size_t>(global_max_logical_pages);
                        skv.d_k_page_ptrs = kv.d_k_page_ptrs;
                        skv.d_v_page_ptrs = kv.d_v_page_ptrs;
                    }
                }
            } else if (!kv.is_sliding && total_kv_slots > 1) {
                const int slot_global_cap = std::max(64, (max_seq / total_kv_slots) & ~15);
                kv.cache_cap = slot_global_cap;
                size_t slot_elems  = static_cast<size_t>(slot_global_cap) * dl.n_kv_heads * dl.head_dim;
                size_t total_elems = slot_elems * static_cast<size_t>(total_kv_slots);
                void* k_base = nullptr;
                void* v_base = nullptr;
                CUDA_CHECK(cudaMalloc(&k_base, total_elems * elem_sz));
                CUDA_CHECK(cudaMalloc(&v_base, total_elems * elem_sz));
                total_gpu_bytes += 2ULL * total_elems * elem_sz;
                gpu_allocs.push_back(k_base);
                gpu_allocs.push_back(v_base);
                kv.k_cache = k_base;
                kv.v_cache = v_base;
                for (int s = 0; s < total_kv_slots; ++s) {
                    LayerKVCache& skv = slot_kv_caches[static_cast<size_t>(s)][l];
                    skv.is_sliding    = false;
                    skv.cache_cap     = slot_global_cap;
                    skv.k_cache       = static_cast<uint8_t*>(k_base) + static_cast<size_t>(s) * slot_elems * elem_sz;
                    skv.v_cache       = static_cast<uint8_t*>(v_base) + static_cast<size_t>(s) * slot_elems * elem_sz;
                    skv.d_page_table  = nullptr;
                    skv.d_k_page_ptrs = nullptr;
                    skv.d_v_page_ptrs = nullptr;
                }
            } else {
                kv.cache_cap = kv.is_sliding ? std::min(max_seq, cfg.sliding_window + chunk_cap) : max_seq;
                size_t kv_elems = static_cast<size_t>(kv.cache_cap) * dl.n_kv_heads * dl.head_dim;
                CUDA_CHECK(cudaMalloc(&kv.k_cache, kv_elems * elem_sz));
                CUDA_CHECK(cudaMalloc(&kv.v_cache, kv_elems * elem_sz));
                total_gpu_bytes += 2ULL * kv_elems * elem_sz;
                gpu_allocs.push_back(kv.k_cache);
                gpu_allocs.push_back(kv.v_cache);
                if (total_kv_slots > 1) {
                    const char* zev = std::getenv("ZAKO_ZERO_EXTRA_VRAM");
                    bool use_uva_extra = (zev == nullptr || std::string(zev) != "0");
                    slot_kv_caches[0][l] = kv;
                    for (int s = 1; s < total_kv_slots; ++s) {
                        LayerKVCache& skv = slot_kv_caches[static_cast<size_t>(s)][l];
                        skv.is_sliding    = kv.is_sliding;
                        skv.cache_cap     = kv.cache_cap;
                        skv.d_page_table  = nullptr;
                        skv.d_k_page_ptrs = nullptr;
                        skv.d_v_page_ptrs = nullptr;
                        if (use_uva_extra) {
                            void* hk = nullptr;
                            void* hv = nullptr;
                            CUDA_CHECK(cudaHostAlloc(&hk, kv_elems * elem_sz, cudaHostAllocMapped));
                            CUDA_CHECK(cudaHostAlloc(&hv, kv_elems * elem_sz, cudaHostAllocMapped));
                            CUDA_CHECK(cudaHostGetDevicePointer(&skv.k_cache, hk, 0));
                            CUDA_CHECK(cudaHostGetDevicePointer(&skv.v_cache, hv, 0));
                            host_pinned_allocs.push_back(hk);
                            host_pinned_allocs.push_back(hv);
                        } else {
                            CUDA_CHECK(cudaMalloc(&skv.k_cache, kv_elems * elem_sz));
                            CUDA_CHECK(cudaMalloc(&skv.v_cache, kv_elems * elem_sz));
                            total_gpu_bytes += 2ULL * kv_elems * elem_sz;
                            gpu_allocs.push_back(skv.k_cache);
                            gpu_allocs.push_back(skv.v_cache);
                        }
                    }
                }
            }
        }

        if (use_paged_global_kv && !global_layer_indices.empty()) {
            size_t bytes_per_page_all_layers = 0;
            for (size_t pb : global_layer_page_bytes) {
                bytes_per_page_all_layers += 2ULL * pb;
            }
            global_kv_pool.init(
                kGemma4KvPageTokens,
                total_kv_slots,
                global_max_logical_pages,
                global_vram_pages,
                /*slab_pages=*/16,
                bytes_per_page_all_layers,
                [this](int32_t first_phys_page, int32_t num_pages) -> bool {
                    if (first_phys_page < 0 || num_pages <= 0 ||
                        first_phys_page + num_pages > kMaxGlobalPhysPages) {
                        return false;
                    }
                    const size_t n_gl = global_layer_indices.size();
                    std::vector<void*> newly_alloced;
                    newly_alloced.reserve(n_gl * 2);
                    for (size_t g = 0; g < n_gl; ++g) {
                        const size_t pb = global_layer_page_bytes[g];
                        const size_t slab_bytes = static_cast<size_t>(num_pages) * pb;
                        void* hk = nullptr;
                        void* hv = nullptr;
                        void* dk = nullptr;
                        void* dv = nullptr;
                        if (cudaHostAlloc(&hk, slab_bytes, cudaHostAllocMapped) != cudaSuccess) {
                            for (void* p : newly_alloced) cudaFreeHost(p);
                            return false;
                        }
                        newly_alloced.push_back(hk);
                        if (cudaHostAlloc(&hv, slab_bytes, cudaHostAllocMapped) != cudaSuccess) {
                            for (void* p : newly_alloced) cudaFreeHost(p);
                            return false;
                        }
                        newly_alloced.push_back(hv);
                        if (cudaHostGetDevicePointer(&dk, hk, 0) != cudaSuccess ||
                            cudaHostGetDevicePointer(&dv, hv, 0) != cudaSuccess) {
                            for (void* p : newly_alloced) cudaFreeHost(p);
                            return false;
                        }
                        for (int i = 0; i < num_pages; ++i) {
                            h_k_page_ptrs[g][first_phys_page + i] = static_cast<uint8_t*>(dk) + static_cast<size_t>(i) * pb;
                            h_v_page_ptrs[g][first_phys_page + i] = static_cast<uint8_t*>(dv) + static_cast<size_t>(i) * pb;
                        }
                    }
                    for (void* p : newly_alloced) {
                        host_pinned_allocs.push_back(p);
                    }
                    return true;
                });
        }

        // Configure in-place prefix KV cache (tracks sliding ring-buffer capacity)
        int sliding_cache_cap = std::min(max_seq, cfg.sliding_window + chunk_cap);
        prefix_cache.configure(cfg.sliding_window, sliding_cache_cap);
        prefix_cache.load_env_override();
        if (total_kv_slots > 1) {
            slot_prefix_caches.resize(static_cast<size_t>(total_kv_slots));
            for (int s = 0; s < total_kv_slots; ++s) {
                slot_prefix_caches[static_cast<size_t>(s)].configure(cfg.sliding_window, sliding_cache_cap);
                slot_prefix_caches[static_cast<size_t>(s)].load_env_override();
            }
        }

        // Scratch allocations
        d_token_ids    = alloc_gpu<int32_t>(chunk_cap);
        d_pos          = alloc_gpu<int32_t>(1);
        d_h            = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.hidden_size);
        d_h_norm       = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.hidden_size);
        d_q            = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * max_q_dim);
        d_k            = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * max_kv_dim);
        d_v            = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * max_kv_dim);
        d_attn_out     = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * max_q_dim);
        d_o_out        = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.hidden_size);
        d_mlp_gate     = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.intermediate_size);
        d_mlp_up       = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.intermediate_size);
        d_mlp_act      = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.intermediate_size);
        d_mlp_out      = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.hidden_size);
        d_moe_out      = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.hidden_size);
        d_exp_act      = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts * cfg.moe_intermediate_size);
        d_exp_down_out = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts * cfg.hidden_size);
        d_exp_counts   = alloc_gpu<int32_t>(cfg.num_experts);
        d_exp_offsets  = alloc_gpu<int32_t>(cfg.num_experts);
        d_exp_slots    = alloc_gpu<int32_t>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts);
        d_exp_inv_slots = alloc_gpu<int32_t>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts);
        d_exp_x_bf16   = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts * cfg.hidden_size);
        d_exp_gate_buf = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts * cfg.moe_intermediate_size);
        d_exp_up_buf   = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts * cfg.moe_intermediate_size);
        d_exp_act_bf16 = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts * cfg.moe_intermediate_size);

        size_t max_w_elems = std::max({
            static_cast<size_t>(max_q_dim) * cfg.hidden_size,
            static_cast<size_t>(cfg.hidden_size) * max_q_dim,
            static_cast<size_t>(cfg.intermediate_size) * cfg.hidden_size
        });
        size_t max_x_dim = std::max({cfg.hidden_size, max_q_dim, cfg.intermediate_size});
        d_w_bf16       = alloc_gpu<__nv_bfloat16>(max_w_elems);
        d_x_bf16       = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(chunk_cap) * max_x_dim);

        logits_batch_cap = has_assistant ? 16 : 1;
        d_router_logits  = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.num_experts);
        d_topk_ids       = alloc_gpu<int32_t>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts);
        d_topk_weights   = alloc_gpu<float>(static_cast<size_t>(chunk_cap) * cfg.top_k_experts);
        d_logits         = alloc_gpu<float>(static_cast<size_t>(logits_batch_cap) * cfg.vocab_size);
        d_argmax_vals    = alloc_gpu<float>(static_cast<size_t>(logits_batch_cap) * 256);
        d_argmax_idxs    = alloc_gpu<int32_t>(static_cast<size_t>(logits_batch_cap) * 256);
        d_argmax_out     = alloc_gpu<int32_t>(logits_batch_cap);
        d_topk_stage1_vals = alloc_gpu<float>(static_cast<size_t>(logits_batch_cap) * kTopKBlocks * kTopKMax);
        d_topk_stage1_idxs = alloc_gpu<int32_t>(static_cast<size_t>(logits_batch_cap) * kTopKBlocks * kTopKMax);
        d_topk_out_vals    = alloc_gpu<float>(static_cast<size_t>(logits_batch_cap) * kTopKMax);
        d_topk_out_idxs    = alloc_gpu<int32_t>(static_cast<size_t>(logits_batch_cap) * kTopKMax);
        if (const char* env_cpu_topk = std::getenv("ZAKO_GEMMA4_TOPK_CPU")) {
            if (std::string(env_cpu_topk) == "1") apx_gpu_topk = false;
        }
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
        {
            cudaDeviceProp dp{};
            CUDA_CHECK(cudaGetDeviceProperties(&dp, 0));
            const char* apx_force = std::getenv("ZAKO_APX_FORCE");
            auto hw_prof = bw_contract::HardwareProfile::detect(
                dp.totalGlobalMem >> 20, std::getenv("ZAKO_PROFILE"), dp.major, dp.minor, dp.integrated != 0);
            auto dense_p = bw_contract::select_apx_precision(
                hw_prof.tier, bw_contract::ApxOperator::DENSE_LINEAR, bw_contract::ApxPhase::PREFILL, 256, max_seq, apx_force);
            auto attn_p = bw_contract::select_apx_precision(
                hw_prof.tier, bw_contract::ApxOperator::ATTN_QKV_O, bw_contract::ApxPhase::PREFILL, 256, max_seq, apx_force);
            bool env_nvfp4_on = (dense_p == bw_contract::ApxPrecision::NVFP4_E2M1);
            if (const char* e = std::getenv("ZAKO_GEMMA4_APX_NVFP4")) {
                if (std::string(e) == "0") env_nvfp4_on = false;
                else if (std::string(e) == "1") env_nvfp4_on = true;
            }
            bool env_fp8_on = (attn_p == bw_contract::ApxPrecision::FP8_E4M3);
            if (const char* e = std::getenv("ZAKO_GEMMA4_APX_FP8")) {
                if (std::string(e) == "0") env_fp8_on = false;
                else if (std::string(e) == "1") env_fp8_on = true;
            }
            if (dp.major >= 10 && (env_nvfp4_on || env_fp8_on)) {
                if (cublasLtCreate(&cublas_lt) == CUBLAS_STATUS_SUCCESS) {
                    d_lt_ws = alloc_gpu<uint8_t>(kLtWsBytes);
                    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
                    if (env_nvfp4_on) {
                        size_t max_n_pad = ((std::max({cfg.hidden_size, cfg.intermediate_size, cfg.moe_intermediate_size}) + 127) / 128) * 128;
                        size_t max_k_pad = ((((std::max({cfg.hidden_size, cfg.intermediate_size, cfg.moe_intermediate_size}) / 16) + 3) / 4) * 4);
                        size_t max_b_pad = ((chunk_cap + 127) / 128) * 128;
                        d_w_scale_swiz = alloc_gpu<uint8_t>(max_n_pad * max_k_pad);
                        d_x_scale_swiz = alloc_gpu<uint8_t>(max_b_pad * max_k_pad);
                        size_t exp_y_rows = static_cast<size_t>((chunk_cap + 15) & ~15);
                        d_exp_y_pad    = alloc_gpu<float>(exp_y_rows * std::max(cfg.hidden_size, cfg.moe_intermediate_size));
                        if (cublasLtMatmulDescCreate(&lt_nvfp4_op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
                            cublasLtMatmulDescSetAttribute(lt_nvfp4_op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
                            cublasLtMatmulDescSetAttribute(lt_nvfp4_op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
                            cublasLtMatmulMatrixScale_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
                            cublasLtMatmulDescSetAttribute(lt_nvfp4_op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode));
                            cublasLtMatmulDescSetAttribute(lt_nvfp4_op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode));
                            cublasLtMatmulDescSetAttribute(lt_nvfp4_op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_w_scale_swiz, sizeof(d_w_scale_swiz));
                            cublasLtMatmulDescSetAttribute(lt_nvfp4_op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_x_scale_swiz, sizeof(d_x_scale_swiz));
                            apx_nvfp4_prefill = true;
                        }
                    }
                    if (env_fp8_on) {
                        d_one_f32        = alloc_gpu<float>(1);
                        d_x_fp8_scale    = alloc_gpu<float>(1);
                        d_x_fp8_amax_u32 = alloc_gpu<uint32_t>(1);
                        float one_val = 1.0f;
                        CUDA_CHECK(cudaMemcpy(d_one_f32, &one_val, sizeof(float), cudaMemcpyHostToDevice));
                        if (cublasLtMatmulDescCreate(&lt_fp8_op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
                            cublasLtMatmulDescSetAttribute(lt_fp8_op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
                            cublasLtMatmulDescSetAttribute(lt_fp8_op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
                            cublasLtMatmulDescSetAttribute(lt_fp8_op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_one_f32, sizeof(d_one_f32));
                            cublasLtMatmulDescSetAttribute(lt_fp8_op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_x_fp8_scale, sizeof(d_x_fp8_scale));
                            apx_fp8_prefill = true;
                        }
                    }
                }
            }
        }
#endif
        int max_q_heads  = 16;
        for (const auto& dl : layers) {
            max_q_heads = std::max(max_q_heads, dl.q_proj.N / std::max(1, dl.head_dim));
        }
        int split_bh_cap = 16 * max_q_heads;
        d_attn_split_m   = alloc_gpu<float>(static_cast<size_t>(split_bh_cap) * 16);
        d_attn_split_l   = alloc_gpu<float>(static_cast<size_t>(split_bh_cap) * 16);
        d_attn_split_out = alloc_gpu<float>(static_cast<size_t>(split_bh_cap) * 16 * cfg.global_head_dim);
        // cuBLAS BF16 TensorCore Tiled FlashAttention scratch
        int max_kv_heads = 1;
        for (const auto& dl : layers) max_kv_heads = std::max(max_kv_heads, dl.n_kv_heads);
        d_fa_q_bf16 = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(max_q_heads) * kFaQBlk * cfg.global_head_dim);
        d_fa_k_bf16 = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(max_kv_heads) * kFaKBlk * cfg.global_head_dim);
        d_fa_v_bf16 = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(max_kv_heads) * kFaKBlk * cfg.global_head_dim);
        d_fa_s_f32  = alloc_gpu<float>(static_cast<size_t>(max_q_heads) * kFaQBlk * kFaKBlk);
        d_fa_p_bf16 = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(max_q_heads) * kFaQBlk * kFaKBlk);
        d_fa_o_f32  = alloc_gpu<float>(static_cast<size_t>(max_q_heads) * kFaQBlk * cfg.global_head_dim);
        d_fa_m_f32  = alloc_gpu<float>(static_cast<size_t>(max_q_heads) * kFaQBlk);
        d_fa_l_f32  = alloc_gpu<float>(static_cast<size_t>(max_q_heads) * kFaQBlk);
        if (use_q4_lmhead) {
            int n_groups = cfg.hidden_size >> 5;
            d_lm_head_q4    = alloc_gpu<uint8_t>(static_cast<size_t>(cfg.vocab_size) * (cfg.hidden_size / 2));
            d_lm_head_scale = alloc_gpu<__half>(static_cast<size_t>(cfg.vocab_size) * n_groups);
            int64_t total_g = static_cast<int64_t>(cfg.vocab_size) * n_groups;
            int qblocks = static_cast<int>((total_g + 255) / 256);
            quantize_bf16_to_q4_kernel<<<qblocks, 256, 0, stream>>>(
                d_embed_tokens, d_lm_head_q4, d_lm_head_scale, cfg.vocab_size, cfg.hidden_size);
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        // Wave 1: Allocate FlashDecoding Split-KV scratch once at init (CUDA-graph safe, ~2.25 MiB)
        {
            constexpr int kFlashSplitsCap = 64;
            CUDA_CHECK(flash_decode_scratch.allocate(
                1, max_q_heads, cfg.global_head_dim, kFlashSplitsCap, max_kv_heads, max_seq));
            total_gpu_bytes += static_cast<size_t>(max_q_heads) * kFlashSplitsCap * cfg.global_head_dim * sizeof(float)
                             + static_cast<size_t>(max_q_heads) * kFlashSplitsCap * 2 * sizeof(float)
                             + static_cast<size_t>(max_kv_heads) * flash_decode_scratch.max_blocks * 8ULL;
        }
        // Wave 1: Allocate GPU grammar mask buffer (~32 KiB per slot)
        CUDA_CHECK(grammar_mask_buf.allocate(cfg.vocab_size, std::max(1, total_kv_slots)));
        total_gpu_bytes += static_cast<size_t>(grammar_mask_buf.max_slots()) * grammar_mask_buf.slot_bytes();

        size_t mem_free = 0, mem_total = 0;
        cudaMemGetInfo(&mem_free, &mem_total);
        double used_gib   = static_cast<double>(mem_total - mem_free) / (1024.0 * 1024.0 * 1024.0);
        double total_gib  = static_cast<double>(mem_total) / (1024.0 * 1024.0 * 1024.0);
        double engine_gib = static_cast<double>(total_gpu_bytes) / (1024.0 * 1024.0 * 1024.0);
        double engine_mib = static_cast<double>(total_gpu_bytes) / (1024.0 * 1024.0);
        size_t host_kv_cap_mib = use_paged_global_kv ? (global_kv_pool.mem_guard().cap_bytes() >> 20) : 0ULL;
        std::fprintf(stderr,
            "[zako-gemma4] Loaded %s: layers=%d hidden=%d vocab=%d experts=%d(top-%d) kv=%s max_seq=%d slots=%d parked=%d paged_kv=%d host_kv_cap_mib=%zu flash_decode=%d uva_spill=%d engine_vram=%.2fMiB(%.2fGiB) uva_host=%.2fMiB cap=%.2fMiB cuda_used=%.2f/%.2fGiB\n",
            model_path.c_str(), cfg.num_hidden_layers, cfg.hidden_size, cfg.vocab_size,
            cfg.num_experts, cfg.top_k_experts, use_fp8_kv ? "fp8" : "bf16", max_seq,
            max_batch_slots, max_parked_slots, use_paged_global_kv ? 1 : 0, host_kv_cap_mib,
            use_flash_decode ? 1 : 0, uva_spill_active ? 1 : 0,
            engine_mib, engine_gib,
            static_cast<double>(uva_allocator.uva_host_bytes) / (1024.0 * 1024.0),
            static_cast<double>(vram_cap_bytes) / (1024.0 * 1024.0),
            used_gib, total_gib);
        return true;
    }

    bool gemm_f8_lt_blackwell(const float* X, const DeviceLinearF8& w, float* Y, int B_valid, int B_pad, bool reuse_x_fp8) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
        if (!apx_fp8_prefill || !lt_fp8_op_desc || B_pad <= 0 || (B_pad & 15) != 0 || (w.N & 15) != 0 || (w.K & 15) != 0) {
            return false;
        }
        uint8_t* d_x_fp8 = reinterpret_cast<uint8_t*>(d_x_bf16);
        if (!reuse_x_fp8) {
            launch_quantize_f32_to_fp8(X, d_x_fp8, d_x_fp8_amax_u32, d_x_fp8_scale, B_valid, B_pad, w.K, stream);
        }

        cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
        cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_8F_E4M3, w.K, w.N, w.K);
        cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_8F_E4M3, w.K, B_pad, w.K);
        cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_32F, w.N, B_pad, w.N);

        uint64_t key = (static_cast<uint64_t>(w.N) << 40) | (static_cast<uint64_t>(B_pad) << 20) | static_cast<uint64_t>(w.K);
        auto it = lt_fp8_algo_cache.find(key);
        cublasLtMatmulAlgo_t algo{};
        bool have_algo = (it != lt_fp8_algo_cache.end());
        if (have_algo) {
            algo = it->second;
        } else {
            cublasLtMatmulPreference_t pref = nullptr;
            cublasLtMatmulPreferenceCreate(&pref);
            size_t ws = kLtWsBytes;
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
            cublasLtMatmulHeuristicResult_t heur{};
            int ret = 0;
            if (cublasLtMatmulAlgoGetHeuristic(cublas_lt, lt_fp8_op_desc, aDesc, bDesc, cDesc, cDesc, pref, 1, &heur, &ret) == CUBLAS_STATUS_SUCCESS && ret > 0) {
                algo = heur.algo;
                lt_fp8_algo_cache.emplace(key, algo);
                have_algo = true;
            }
            cublasLtMatmulPreferenceDestroy(pref);
        }

        bool ok = false;
        if (have_algo) {
            float alpha = 1.0f, beta = 0.0f;
            ok = (cublasLtMatmul(
                cublas_lt, lt_fp8_op_desc, &alpha,
                w.weight, aDesc, d_x_fp8, bDesc, &beta,
                Y, cDesc, Y, cDesc,
                &algo, d_lt_ws, kLtWsBytes, stream) == CUBLAS_STATUS_SUCCESS);
            if (ok) {
                launch_mul_col_bf16_scale(Y, w.scale, B_valid, w.N, stream);
            }
        }
        cublasLtMatrixLayoutDestroy(aDesc);
        cublasLtMatrixLayoutDestroy(bDesc);
        cublasLtMatrixLayoutDestroy(cDesc);
        return ok;
#else
        (void)X; (void)w; (void)Y; (void)B_valid; (void)B_pad; (void)reuse_x_fp8;
        return false;
#endif
    }

    void gemm_f8_dispatch(const float* X, const DeviceLinearF8& w, float* Y, int B, bool reuse_x_fp8 = false) {
        if (B >= 16) {
            int b_pad = (B + 15) & ~15;
            if (apx_fp8_prefill && B >= 64 && b_pad <= chunk_cap) {
                if (gemm_f8_lt_blackwell(X, w, Y, B, b_pad, reuse_x_fp8)) {
                    return;
                }
            }
            launch_f32_to_bf16(X, d_x_bf16, static_cast<int64_t>(B) * w.K, stream);
            launch_dequant_f8_to_bf16(w.weight, w.scale, d_w_bf16, w.N, w.K, stream);
            float alpha = 1.0f, beta = 0.0f;
            CUBLAS_CHECK(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                w.N, B, w.K,
                &alpha,
                d_w_bf16, CUDA_R_16BF, w.K,
                d_x_bf16, CUDA_R_16BF, w.K,
                &beta,
                Y, CUDA_R_32F, w.N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        } else {
            launch_gemm_f8(X, w.weight, w.scale, Y, B, w.N, w.K, stream);
        }
    }

    template <typename ActT>
    bool gemm_nvfp4_lt_blackwell(const ActT* X, const DeviceLinearNVFP4& w, float* Y, int B_valid, int B_mult16, bool reuse_x_fp4 = false) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
        if (!apx_nvfp4_prefill || !lt_nvfp4_op_desc || B_mult16 <= 0 || (B_mult16 & 15) != 0 || (w.N & 15) != 0 || (w.K & 63) != 0) {
            return false;
        }
        uint8_t* d_x_fp4 = reinterpret_cast<uint8_t*>(d_x_bf16);
        if (!reuse_x_fp4) {
            launch_quantize_to_nvfp4_swiz<ActT>(X, d_x_fp4, d_x_scale_swiz, B_valid, w.K, stream);
        }
        launch_swizzle_nvfp4_scales(w.weight_scale, d_w_scale_swiz, w.N, w.K >> 4, stream);

        cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
        cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_4F_E2M1, w.K, w.N, w.K);
        cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_4F_E2M1, w.K, B_mult16, w.K);
        cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_32F, w.N, B_mult16, w.N);

        uint64_t key = (static_cast<uint64_t>(w.N) << 40) | (static_cast<uint64_t>(B_mult16) << 20) | static_cast<uint64_t>(w.K);
        auto it = lt_nvfp4_algo_cache.find(key);
        cublasLtMatmulAlgo_t algo{};
        bool have_algo = (it != lt_nvfp4_algo_cache.end());
        if (have_algo) {
            algo = it->second;
        } else {
            cublasLtMatmulPreference_t pref = nullptr;
            cublasLtMatmulPreferenceCreate(&pref);
            size_t ws = kLtWsBytes;
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
            cublasLtMatmulHeuristicResult_t heur{};
            int ret = 0;
            if (cublasLtMatmulAlgoGetHeuristic(cublas_lt, lt_nvfp4_op_desc, aDesc, bDesc, cDesc, cDesc, pref, 1, &heur, &ret) == CUBLAS_STATUS_SUCCESS && ret > 0) {
                algo = heur.algo;
                lt_nvfp4_algo_cache.emplace(key, algo);
                have_algo = true;
            }
            cublasLtMatmulPreferenceDestroy(pref);
        }

        bool ok = false;
        if (have_algo) {
            float alpha = w.inv_global_scale, beta = 0.0f;
            ok = (cublasLtMatmul(
                cublas_lt, lt_nvfp4_op_desc, &alpha,
                w.weight_packed, aDesc, d_x_fp4, bDesc, &beta,
                Y, cDesc, Y, cDesc,
                &algo, d_lt_ws, kLtWsBytes, stream) == CUBLAS_STATUS_SUCCESS);
        }

        cublasLtMatrixLayoutDestroy(aDesc);
        cublasLtMatrixLayoutDestroy(bDesc);
        cublasLtMatrixLayoutDestroy(cDesc);
        return ok;
#else
        (void)X; (void)w; (void)Y; (void)B_valid; (void)B_mult16; (void)reuse_x_fp4;
        return false;
#endif
    }

    void gemm_nvfp4_dispatch(const float* X, const DeviceLinearNVFP4& w, float* Y, int B) {
        if (B >= 16) {
            int b_pad = (B + 15) & ~15;
            if (apx_nvfp4_prefill && B >= 64 && b_pad <= chunk_cap) {
                // Zero-remainder padded NVFP4 cublasLt: quantize_to_nvfp4_swiz handles B < b_pad via zero scales
                if (gemm_nvfp4_lt_blackwell<float>(X, w, Y, B, b_pad)) {
                    return;
                }
            }
            launch_f32_to_bf16(X, d_x_bf16, static_cast<int64_t>(B) * w.K, stream);
            launch_dequant_nvfp4_to_bf16(w.weight_packed, w.weight_scale, d_w_bf16, w.N, w.K, w.inv_global_scale, stream);
            float alpha = 1.0f, beta = 0.0f;
            CUBLAS_CHECK(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                w.N, B, w.K,
                &alpha,
                d_w_bf16, CUDA_R_16BF, w.K,
                d_x_bf16, CUDA_R_16BF, w.K,
                &beta,
                Y, CUDA_R_32F, w.N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        } else {
            launch_gemm_nvfp4(X, w.weight_packed, w.weight_scale, Y, B, w.N, w.K, w.inv_global_scale, 1.0f, false, stream);
        }
    }

    bool gemm_nvfp4_bf16in_dispatch(const __nv_bfloat16* X_bf16, const DeviceLinearNVFP4& w, float* Y, int B, bool reuse_x_fp4 = false) {
        int b_pad = (B + 15) & ~15;
        if (apx_nvfp4_prefill && B >= 32 && b_pad <= ((chunk_cap + 15) & ~15)) {
            float* dst = (b_pad == B) ? Y : d_exp_y_pad;
            if (gemm_nvfp4_lt_blackwell<__nv_bfloat16>(X_bf16, w, dst, B, b_pad, reuse_x_fp4)) {
                if (dst != Y) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        Y, dst, static_cast<size_t>(B) * w.N * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream));
                }
                return true;
            }
        }

        launch_dequant_nvfp4_to_bf16(w.weight_packed, w.weight_scale, d_w_bf16, w.N, w.K, w.inv_global_scale, stream);
        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            w.N, B, w.K,
            &alpha,
            d_w_bf16, CUDA_R_16BF, w.K,
            X_bf16, CUDA_R_16BF, w.K,
            &beta,
            Y, CUDA_R_32F, w.N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        return false;
    }

    Gemma4SharedKVView make_shared_kv_view(int layer_idx) const {
        Gemma4SharedKVView v{};
        if (layer_idx >= 0 && layer_idx < static_cast<int>(layers.size())) {
            v.k_cache    = kv_caches[layer_idx].k_cache;
            v.v_cache    = kv_caches[layer_idx].v_cache;
            v.cache_cap  = kv_caches[layer_idx].cache_cap;
            v.k_scale    = layers[layer_idx].k_scale;
            v.v_scale    = layers[layer_idx].v_scale;
            v.use_fp8_kv = use_fp8_kv;
        }
        return v;
    }

    void flash_attention_prefill_cublas(
        const DeviceLayer& dl, const LayerKVCache& kv,
        int B, int n_q_heads, int pos_offset)
    {
        const int HD  = dl.head_dim;
        const int gqa = n_q_heads / dl.n_kv_heads;
        const float one  = 1.0f;
        const float zero = 0.0f;

        for (int q0 = 0; q0 < B; q0 += kFaQBlk) {
            int qb  = std::min(kFaQBlk, B - q0);
            int M_q = gqa * qb;
            int total_rows = n_q_heads * qb;

            fa_pack_q_bf16_kernel<<<total_rows, 256, 0, stream>>>(
                d_q, d_fa_q_bf16, d_fa_o_f32, d_fa_m_f32, d_fa_l_f32,
                q0, qb, n_q_heads, dl.n_kv_heads, HD, 1.0f);

            int q_pos_min = pos_offset + q0;
            int q_pos_max = pos_offset + q0 + qb - 1;
            int k_start = (kv.is_sliding && q_pos_min >= cfg.sliding_window)
                ? (q_pos_min - cfg.sliding_window + 1) : 0;
            int k_end = q_pos_max;

            for (int k0 = k_start; k0 <= k_end; k0 += kFaKBlk) {
                int kb = std::min(kFaKBlk, k_end - k0 + 1);

                if (use_fp8_kv) {
                    fa_gather_kv_bf16_kernel<true><<<dl.n_kv_heads * kb, 256, 0, stream>>>(
                        kv.k_cache, kv.v_cache, d_fa_k_bf16, d_fa_v_bf16,
                        k0, kb, dl.n_kv_heads, HD, kv.cache_cap, kv.is_sliding,
                        dl.k_scale, dl.v_scale,
                        kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                } else {
                    fa_gather_kv_bf16_kernel<false><<<dl.n_kv_heads * kb, 256, 0, stream>>>(
                        kv.k_cache, kv.v_cache, d_fa_k_bf16, d_fa_v_bf16,
                        k0, kb, dl.n_kv_heads, HD, kv.cache_cap, kv.is_sliding,
                        1.0f, 1.0f,
                        kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                }

                // S[n_kv_heads, M_q, kb] = Q[n_kv_heads, M_q, HD] @ K[n_kv_heads, kb, HD]^T
                CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    kb, M_q, HD,
                    &one,
                    d_fa_k_bf16, CUDA_R_16BF, HD, static_cast<long long>(kb) * HD,
                    d_fa_q_bf16, CUDA_R_16BF, HD, static_cast<long long>(M_q) * HD,
                    &zero,
                    d_fa_s_f32,  CUDA_R_32F,  kb, static_cast<long long>(M_q) * kb,
                    dl.n_kv_heads,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

                // Online softmax + causal/sliding mask + O rescale
                fa_online_softmax_kernel<<<total_rows, 256, 0, stream>>>(
                    d_fa_s_f32, d_fa_p_bf16, d_fa_o_f32, d_fa_m_f32, d_fa_l_f32,
                    pos_offset, q0, qb, k0, kb, HD, cfg.sliding_window, kv.is_sliding);

                // O[n_kv_heads, M_q, HD] += P[n_kv_heads, M_q, kb] @ V[n_kv_heads, kb, HD]
                CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                    cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    HD, M_q, kb,
                    &one,
                    d_fa_v_bf16, CUDA_R_16BF, HD, static_cast<long long>(kb) * HD,
                    d_fa_p_bf16, CUDA_R_16BF, kb, static_cast<long long>(M_q) * kb,
                    &one,
                    d_fa_o_f32,  CUDA_R_32F,  HD, static_cast<long long>(M_q) * HD,
                    dl.n_kv_heads,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }

            fa_finalize_out_kernel<<<total_rows, 256, 0, stream>>>(
                d_fa_o_f32, d_fa_l_f32, d_attn_out,
                q0, qb, n_q_heads, dl.n_kv_heads, HD);
        }
    }

    void forward_device(int B, int pos_offset, const int32_t* pos_ptr, bool compute_logits, bool all_logits = false) {
        const int D = cfg.hidden_size;
        const float embed_scale = std::sqrt(static_cast<float>(D));
        const float inv_sqrt_d  = 1.0f / embed_scale;

        {
            dim3 block(256);
            dim3 grid((D + 255) / 256, B);
            embed_lookup_bf16_kernel<<<grid, block, 0, stream>>>(
                d_embed_tokens, d_token_ids, d_h, B, D, cfg.vocab_size, embed_scale);
        }

        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const DeviceLayer& dl = layers[l];
            const LayerKVCache& kv = kv_caches[l];
            const int n_q_heads = dl.q_proj.N / dl.head_dim;

            // 1) Input RMSNorm
            launch_rmsnorm(d_h, dl.input_layernorm, d_h_norm, B, D, cfg.rms_norm_eps, 1.0f, stream);

            // 2) Q, K, V projections (F8_E4M3; Tensor Core BF16 GEMM for B >= 16)
            gemm_f8_dispatch(d_h_norm, dl.q_proj, d_q, B, false);
            gemm_f8_dispatch(d_h_norm, dl.k_proj, d_k, B, true);
            if (dl.v_proj.weight != nullptr) {
                gemm_f8_dispatch(d_h_norm, dl.v_proj, d_v, B, true);
            } else {
                // Global K==V: copy un-normed K projection output into V before K-norm/RoPE
                CUDA_CHECK(cudaMemcpyAsync(
                    d_v, d_k, static_cast<size_t>(B) * dl.k_proj.N * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream));
            }

            // 3) Per-head Q-norm+RoPE, K-norm+RoPE, V-norm (unit RMSNorm, no RoPE)
            head_rmsnorm_rope_kernel<<<B * n_q_heads, 256, 0, stream>>>(
                d_q, dl.q_norm, B, n_q_heads, dl.head_dim, dl.rotary_dim,
                pos_offset, dl.rope_theta, cfg.rms_norm_eps, pos_ptr);
            head_rmsnorm_rope_kernel<<<B * dl.n_kv_heads, 256, 0, stream>>>(
                d_k, dl.k_norm, B, dl.n_kv_heads, dl.head_dim, dl.rotary_dim,
                pos_offset, dl.rope_theta, cfg.rms_norm_eps, pos_ptr);
            head_rmsnorm_rope_kernel<<<B * dl.n_kv_heads, 256, 0, stream>>>(
                d_v, nullptr, B, dl.n_kv_heads, dl.head_dim, 0,
                pos_offset, dl.rope_theta, cfg.rms_norm_eps, pos_ptr);

            // 4) Write K, V to cache (calibrated FP8 E4M3 or BF16)
            {
                int64_t total_kv = static_cast<int64_t>(B) * dl.n_kv_heads * dl.head_dim;
                int blocks = static_cast<int>((total_kv + 255) / 256);
                if (use_fp8_kv) {
                    float inv_ks = (dl.k_scale > 0.0f) ? (1.0f / dl.k_scale) : 1.0f;
                    float inv_vs = (dl.v_scale > 0.0f) ? (1.0f / dl.v_scale) : 1.0f;
                    write_kv_cache_fp8_kernel<<<blocks, 256, 0, stream>>>(
                        d_k, d_v,
                        static_cast<uint8_t*>(kv.k_cache),
                        static_cast<uint8_t*>(kv.v_cache),
                        B, dl.n_kv_heads, dl.head_dim,
                        pos_offset, kv.cache_cap, kv.is_sliding,
                        inv_ks, inv_vs, pos_ptr,
                        kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                } else {
                    write_kv_cache_bf16_kernel<<<blocks, 256, 0, stream>>>(
                        d_k, d_v,
                        static_cast<__nv_bfloat16*>(kv.k_cache),
                        static_cast<__nv_bfloat16*>(kv.v_cache),
                        B, dl.n_kv_heads, dl.head_dim,
                        pos_offset, kv.cache_cap, kv.is_sliding, pos_ptr,
                        kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                }
            }

            // 5) Attention (sliding W=1024 or global K==V, attn_scale = 1.0f for Gemma 4)
            if (B == 1 && !kv.is_sliding && dl.head_dim == 512 &&
                use_flash_decode && flash_decode_scratch.valid()) {
                CUDA_CHECK(launch_gemma4_flash_decode(
                    d_q, kv.k_cache, kv.v_cache, d_attn_out,
                    flash_decode_scratch,
                    B, n_q_heads, dl.n_kv_heads, dl.head_dim,
                    pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                    use_fp8_kv,
                    1.0f, dl.k_scale, dl.v_scale,
                    pos_ptr, stream, 0, -1,
                    kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs));
            } else if (B >= 16 && pos_ptr == nullptr && (dl.head_dim == 256 || dl.head_dim == 512)) {
                flash_attention_prefill_cublas(dl, kv, B, n_q_heads, pos_offset);
            } else if (B >= 16 && (dl.head_dim == 256 || dl.head_dim == 512)) {
                if (dl.head_dim == 256) {
                    int g_tiles = ((B + 7) / 8) * n_q_heads;
                    if (use_fp8_kv) {
                        gemma4_attention_prefill_tiled_kernel<256, true, 8><<<g_tiles, 256, 0, stream>>>(
                            d_q, kv.k_cache, kv.v_cache, d_attn_out,
                            B, n_q_heads, dl.n_kv_heads,
                            pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                            1.0f, dl.k_scale, dl.v_scale, pos_ptr,
                            kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                    } else {
                        gemma4_attention_prefill_tiled_kernel<256, false, 8><<<g_tiles, 256, 0, stream>>>(
                            d_q, kv.k_cache, kv.v_cache, d_attn_out,
                            B, n_q_heads, dl.n_kv_heads,
                            pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                            1.0f, 1.0f, 1.0f, pos_ptr,
                            kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                    }
                } else {
                    int g_tiles = ((B + 3) / 4) * n_q_heads;
                    if (use_fp8_kv) {
                        gemma4_attention_prefill_tiled_kernel<512, true, 4><<<g_tiles, 256, 0, stream>>>(
                            d_q, kv.k_cache, kv.v_cache, d_attn_out,
                            B, n_q_heads, dl.n_kv_heads,
                            pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                            1.0f, dl.k_scale, dl.v_scale, pos_ptr,
                            kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                    } else {
                        gemma4_attention_prefill_tiled_kernel<512, false, 4><<<g_tiles, 256, 0, stream>>>(
                            d_q, kv.k_cache, kv.v_cache, d_attn_out,
                            B, n_q_heads, dl.n_kv_heads,
                            pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                            1.0f, 1.0f, 1.0f, pos_ptr,
                            kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                    }
                }
            } else if (dl.head_dim == 256 || dl.head_dim == 512) {
                constexpr int kSplitK = 16;
                int total_bh = B * n_q_heads;
                dim3 g_p1(total_bh, kSplitK);
                if (dl.head_dim == 256) {
                    if (use_fp8_kv) {
                        gemma4_attn_splitk_phase1_kernel<256, true, kSplitK><<<g_p1, 256, 0, stream>>>(
                            d_q, kv.k_cache, kv.v_cache, d_attn_split_m, d_attn_split_l, d_attn_split_out,
                            B, n_q_heads, dl.n_kv_heads,
                            pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                            1.0f, dl.k_scale, dl.v_scale, pos_ptr,
                            kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                    } else {
                        gemma4_attn_splitk_phase1_kernel<256, false, kSplitK><<<g_p1, 256, 0, stream>>>(
                            d_q, kv.k_cache, kv.v_cache, d_attn_split_m, d_attn_split_l, d_attn_split_out,
                            B, n_q_heads, dl.n_kv_heads,
                            pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                            1.0f, 1.0f, 1.0f, pos_ptr,
                            kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                    }
                    gemma4_attn_splitk_phase2_kernel<256, kSplitK><<<total_bh, 256, 0, stream>>>(
                        d_attn_split_m, d_attn_split_l, d_attn_split_out, d_attn_out, total_bh);
                } else {
                    if (use_fp8_kv) {
                        gemma4_attn_splitk_phase1_kernel<512, true, kSplitK><<<g_p1, 256, 0, stream>>>(
                            d_q, kv.k_cache, kv.v_cache, d_attn_split_m, d_attn_split_l, d_attn_split_out,
                            B, n_q_heads, dl.n_kv_heads,
                            pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                            1.0f, dl.k_scale, dl.v_scale, pos_ptr,
                            kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                    } else {
                        gemma4_attn_splitk_phase1_kernel<512, false, kSplitK><<<g_p1, 256, 0, stream>>>(
                            d_q, kv.k_cache, kv.v_cache, d_attn_split_m, d_attn_split_l, d_attn_split_out,
                            B, n_q_heads, dl.n_kv_heads,
                            pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                            1.0f, 1.0f, 1.0f, pos_ptr,
                            kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                    }
                    gemma4_attn_splitk_phase2_kernel<512, kSplitK><<<total_bh, 256, 0, stream>>>(
                        d_attn_split_m, d_attn_split_l, d_attn_split_out, d_attn_out, total_bh);
                }
            } else {
                size_t smem_bytes = (2 * dl.head_dim + 32) * sizeof(float);
                if (use_fp8_kv) {
                    gemma4_attention_kernel<true><<<B * n_q_heads, 256, smem_bytes, stream>>>(
                        d_q, kv.k_cache, kv.v_cache, d_attn_out,
                        B, n_q_heads, dl.n_kv_heads, dl.head_dim,
                        pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                        1.0f, dl.k_scale, dl.v_scale, pos_ptr,
                        kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                } else {
                    gemma4_attention_kernel<false><<<B * n_q_heads, 256, smem_bytes, stream>>>(
                        d_q, kv.k_cache, kv.v_cache, d_attn_out,
                        B, n_q_heads, dl.n_kv_heads, dl.head_dim,
                        pos_offset, kv.cache_cap, cfg.sliding_window, kv.is_sliding,
                        1.0f, 1.0f, 1.0f, pos_ptr,
                        kv.d_page_table, kv.d_k_page_ptrs, kv.d_v_page_ptrs);
                }
            }

            // 6) Output projection + post_attention_layernorm + residual add
            gemm_f8_dispatch(d_attn_out, dl.o_proj, d_o_out, B);
            launch_rmsnorm(d_o_out, dl.post_attn_layernorm, d_o_out, B, D, cfg.rms_norm_eps, 1.0f, stream);
            {
                int total = B * D;
                residual_add_scale_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
                    d_h, d_h, d_o_out, total, 1.0f);
            }

            // 7) Shared MLP branch (NVFP4 GeGLU; Tensor Core BF16 GEMM for B >= 16)
            launch_rmsnorm(d_h, dl.pre_ff_layernorm, d_h_norm, B, D, cfg.rms_norm_eps, 1.0f, stream);
            gemm_nvfp4_dispatch(d_h_norm, dl.mlp_gate, d_mlp_gate, B);
            gemm_nvfp4_dispatch(d_h_norm, dl.mlp_up, d_mlp_up, B);
            {
                int n_act = B * dl.mlp_gate.N;
                geglu_tanh_kernel<<<(n_act + 255) / 256, 256, 0, stream>>>(
                    d_mlp_gate, d_mlp_up, d_mlp_act, n_act);
            }
            gemm_nvfp4_dispatch(d_mlp_act, dl.mlp_down, d_mlp_out, B);
            if (dl.post_ff_layernorm_1 != nullptr) {
                launch_rmsnorm(d_mlp_out, dl.post_ff_layernorm_1, d_mlp_out, B, D, cfg.rms_norm_eps, 1.0f, stream);
            }

            // 8) MoE branch (Zero-CPU-sync GPU-native top-8 of 128 NVFP4 experts)
            if (dl.router_proj != nullptr && !dl.experts.empty()) {
                launch_rmsnorm(d_h, dl.router_scale, d_h_norm, B, D, cfg.rms_norm_eps, inv_sqrt_d, stream);
                {
                    constexpr int kRouterWarps = 8;
                    dim3 g_r((cfg.num_experts + kRouterWarps - 1) / kRouterWarps, B);
                    moe_router_logits_parallel_kernel<<<g_r, kRouterWarps * 32, 0, stream>>>(
                        d_h_norm, dl.router_proj, d_router_logits, B, D, cfg.num_experts);
                    moe_router_select_top8_kernel<<<B, 128, 0, stream>>>(
                        d_router_logits, dl.router_per_expert_scale,
                        d_topk_ids, d_topk_weights, B, cfg.num_experts, cfg.top_k_experts);
                }

                launch_rmsnorm(d_h, dl.pre_ff_layernorm_2, d_h_norm, B, D, cfg.rms_norm_eps, 1.0f, stream);

                constexpr int kWarpsPerBlock = 8;
                if (B >= 128) {
                    const int total_pairs = B * cfg.top_k_experts;
                    moe_bucket_tokens_kernel<<<1, 256, 0, stream>>>(
                        d_topk_ids, d_exp_counts, d_exp_offsets, d_exp_slots, d_exp_inv_slots,
                        total_pairs, cfg.num_experts);
                    int gx = ((D >> 2) + 255) / 256;
                    moe_gather_bf16_kernel<<<dim3(gx, total_pairs), 256, 0, stream>>>(
                        d_h_norm, d_exp_slots, d_exp_x_bf16, total_pairs, cfg.top_k_experts, D);

                    std::vector<int32_t> h_exp_counts(cfg.num_experts);
                    std::vector<int32_t> h_exp_offsets(cfg.num_experts);
                    CUDA_CHECK(cudaMemcpyAsync(h_exp_counts.data(), d_exp_counts,
                        cfg.num_experts * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(h_exp_offsets.data(), d_exp_offsets,
                        cfg.num_experts * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));

                    for (int eid = 0; eid < cfg.num_experts; ++eid) {
                        int cnt = h_exp_counts[eid];
                        if (cnt <= 0) continue;
                        int off = h_exp_offsets[eid];
                        const auto& eg = dl.experts[eid].gate;
                        bool used_fp4 = gemm_nvfp4_bf16in_dispatch(
                            d_exp_x_bf16 + static_cast<int64_t>(off) * D, eg,
                            d_exp_gate_buf + static_cast<int64_t>(off) * eg.N, cnt, false);
                        const auto& eu = dl.experts[eid].up;
                        gemm_nvfp4_bf16in_dispatch(
                            d_exp_x_bf16 + static_cast<int64_t>(off) * D, eu,
                            d_exp_up_buf + static_cast<int64_t>(off) * eu.N, cnt, used_fp4);
                    }

                    int64_t n_exp_act = static_cast<int64_t>(total_pairs) * cfg.moe_intermediate_size;
                    geglu_tanh_to_bf16_kernel<<<(n_exp_act + 255) / 256, 256, 0, stream>>>(
                        d_exp_gate_buf, d_exp_up_buf, d_exp_act_bf16, n_exp_act);

                    for (int eid = 0; eid < cfg.num_experts; ++eid) {
                        int cnt = h_exp_counts[eid];
                        if (cnt <= 0) continue;
                        int off = h_exp_offsets[eid];
                        const auto& ed = dl.experts[eid].down;
                        gemm_nvfp4_bf16in_dispatch(
                            d_exp_act_bf16 + static_cast<int64_t>(off) * ed.K, ed,
                            d_exp_down_out + static_cast<int64_t>(off) * ed.N, cnt);
                    }

                    moe_scatter_reduce_topk_kernel<<<(B * D + 255) / 256, 256, 0, stream>>>(
                        d_exp_down_out, d_exp_inv_slots, d_topk_weights, d_moe_out,
                        B, cfg.top_k_experts, D);
                } else {
                    dim3 g_gu((cfg.moe_intermediate_size + kWarpsPerBlock - 1) / kWarpsPerBlock, B * cfg.top_k_experts);
                    moe_nvfp4_gate_up_geglu_kernel<<<g_gu, kWarpsPerBlock * 32, 0, stream>>>(
                        d_h_norm, d_topk_ids,
                        dl.d_exp_gate_p, dl.d_exp_gate_s, dl.d_exp_gate_igs,
                        dl.d_exp_up_p, dl.d_exp_up_s, dl.d_exp_up_igs,
                        d_exp_act, B, cfg.top_k_experts, cfg.num_experts, cfg.moe_intermediate_size, D);
                    dim3 g_dn((D + kWarpsPerBlock - 1) / kWarpsPerBlock, B);
                    moe_nvfp4_down_accum_kernel<<<g_dn, kWarpsPerBlock * 32, 0, stream>>>(
                        d_exp_act, d_topk_ids, d_topk_weights,
                        dl.d_exp_down_p, dl.d_exp_down_s, dl.d_exp_down_igs,
                        d_moe_out, B, cfg.top_k_experts, cfg.num_experts, D, cfg.moe_intermediate_size);
                }

                if (dl.post_ff_layernorm_2 != nullptr) {
                    launch_rmsnorm(d_moe_out, dl.post_ff_layernorm_2, d_moe_out, B, D, cfg.rms_norm_eps, 1.0f, stream);
                }

                // Combine shared MLP + MoE outputs
                int total = B * D;
                residual_add_scale_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
                    d_mlp_out, d_mlp_out, d_moe_out, total, 1.0f);
            }

            // 9) post_feedforward_layernorm + residual add + layer_scalar
            launch_rmsnorm(d_mlp_out, dl.post_ff_layernorm, d_mlp_out, B, D, cfg.rms_norm_eps, 1.0f, stream);
            {
                int total = B * D;
                residual_add_scale_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
                    d_h, d_h, d_mlp_out, total, dl.layer_scalar);
            }
        }

        if (compute_logits) {
            if (all_logits && B > 1) {
                if (B > logits_batch_cap) {
                    std::fprintf(stderr, "[zako-gemma4] Batch %d exceeds logits_batch_cap %d\n", B, logits_batch_cap);
                    std::exit(1);
                }
                launch_rmsnorm(d_h, d_final_norm, d_h_norm, B, D, cfg.rms_norm_eps, 1.0f, stream);
                constexpr int kWarpsPerBlock = 8;
                int grid = (cfg.vocab_size + kWarpsPerBlock - 1) / kWarpsPerBlock;
                if (B <= 8) {
                    if (use_q4_lmhead) {
                        lm_head_q4_softcap_batch_kernel<8><<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                            d_h_norm, d_lm_head_q4, d_lm_head_scale, d_logits,
                            B, cfg.vocab_size, D, cfg.final_logit_softcapping);
                    } else {
                        lm_head_bf16_softcap_batch_kernel<8><<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                            d_h_norm, d_embed_tokens, d_logits,
                            B, cfg.vocab_size, D, cfg.final_logit_softcapping);
                    }
                } else {
                    for (int b = 0; b < B; ++b) {
                        if (use_q4_lmhead) {
                            lm_head_q4_softcap_kernel<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                                d_h_norm + static_cast<int64_t>(b) * D,
                                d_lm_head_q4, d_lm_head_scale,
                                d_logits + static_cast<int64_t>(b) * cfg.vocab_size,
                                cfg.vocab_size, D, cfg.final_logit_softcapping);
                        } else {
                            lm_head_bf16_softcap_kernel<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                                d_h_norm + static_cast<int64_t>(b) * D,
                                d_embed_tokens,
                                d_logits + static_cast<int64_t>(b) * cfg.vocab_size,
                                cfg.vocab_size, D, cfg.final_logit_softcapping);
                        }
                    }
                }
            } else {
                const float* last_h = d_h + static_cast<int64_t>(B - 1) * D;
                launch_rmsnorm(last_h, d_final_norm, d_h_norm, 1, D, cfg.rms_norm_eps, 1.0f, stream);
                constexpr int kWarpsPerBlock = 8;
                int grid = (cfg.vocab_size + kWarpsPerBlock - 1) / kWarpsPerBlock;
                if (use_q4_lmhead) {
                    lm_head_q4_softcap_kernel<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                        d_h_norm, d_lm_head_q4, d_lm_head_scale, d_logits, cfg.vocab_size, D, cfg.final_logit_softcapping);
                } else {
                    lm_head_bf16_softcap_kernel<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                        d_h_norm, d_embed_tokens, d_logits, cfg.vocab_size, D, cfg.final_logit_softcapping);
                }
            }
        }
    }

    void forward_chunk(const int32_t* ids, int B, int pos_offset, bool compute_logits, bool all_logits = false) {
        CUDA_CHECK(cudaMemcpyAsync(d_token_ids, ids, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        forward_device(B, pos_offset, nullptr, compute_logits, all_logits);
    }

    void argmax_batch(int B, int32_t* h_out_ids) {
        for (int b = 0; b < B; ++b) {
            argmax_block_kernel<<<256, 256, 0, stream>>>(
                d_logits + static_cast<int64_t>(b) * cfg.vocab_size,
                d_argmax_vals + static_cast<int64_t>(b) * 256,
                d_argmax_idxs + static_cast<int64_t>(b) * 256,
                cfg.vocab_size);
            argmax_final_kernel<<<1, 256, 0, stream>>>(
                d_argmax_vals + static_cast<int64_t>(b) * 256,
                d_argmax_idxs + static_cast<int64_t>(b) * 256,
                d_argmax_out + b,
                256);
        }
        CUDA_CHECK(cudaMemcpyAsync(h_out_ids, d_argmax_out, B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void forward_decode_b1(int32_t tok, int pos) {
        if (decode_graph_exec == nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaGraph_t graph = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            forward_device(1, 0, d_pos, true);
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&decode_graph_exec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_token_ids, &tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaGraphLaunch(decode_graph_exec, stream));
    }

    void sync_global_page_table_row(int slot) {
        if (!use_paged_global_kv || h_global_page_table == nullptr) return;
        const int32_t* src = global_kv_pool.slot_page_table_row(slot);
        if (src == nullptr) return;
        int32_t* dst = h_global_page_table + static_cast<size_t>(slot) * static_cast<size_t>(global_max_logical_pages);
        std::memcpy(dst, src, static_cast<size_t>(global_max_logical_pages) * sizeof(int32_t));
    }

    void cow_copy_global_page(int32_t dst_phys, int32_t src_phys) {
        const size_t n_gl = global_layer_indices.size();
        for (size_t g = 0; g < n_gl; ++g) {
            const size_t pb = global_layer_page_bytes[g];
            CUDA_CHECK(cudaMemcpyAsync(
                h_k_page_ptrs[g][dst_phys], h_k_page_ptrs[g][src_phys],
                pb, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(
                h_v_page_ptrs[g][dst_phys], h_v_page_ptrs[g][src_phys],
                pb, cudaMemcpyDeviceToDevice, stream));
        }
    }

    bool ensure_global_kv_pages(int slot, int needed_tokens) {
        if (!use_paged_global_kv) return true;
        if (!global_kv_pool.ensure_slot_pages(slot, needed_tokens)) {
            return false;
        }
        sync_global_page_table_row(slot);
        return true;
    }

    bool prepare_global_write_range(int slot, int start_pos, int count) {
        if (!use_paged_global_kv || count <= 0) return true;
        const int needed_tokens = start_pos + count;
        if (!global_kv_pool.ensure_slot_pages(slot, needed_tokens)) {
            return false;
        }
        const int first_lg = std::max(0, start_pos >> kGemma4KvPageShift);
        const int last_lg  = std::max(first_lg, (needed_tokens - 1) >> kGemma4KvPageShift);
        bool synced_stream = false;
        const int32_t* row = global_kv_pool.slot_page_table_row(slot);
        for (int lg = first_lg; lg <= last_lg; ++lg) {
            const int32_t cur_phys = (row != nullptr) ? row[lg] : -1;
            if (cur_phys >= 0 && global_kv_pool.page_refcount(cur_phys) > 1U && !synced_stream) {
                if (stream) CUDA_CHECK(cudaStreamSynchronize(stream));
                synced_stream = true;
            }
            const int32_t w_phys = global_kv_pool.prepare_write_page(
                slot, lg, [this](int32_t dst_phys, int32_t src_phys) {
                    cow_copy_global_page(dst_phys, src_phys);
                });
            if (w_phys < 0) {
                sync_global_page_table_row(slot);
                return false;
            }
        }
        sync_global_page_table_row(slot);
        return true;
    }

    void dedup_or_register_cow_prefix_pages(int slot, const int32_t* tokens, int n_tokens) {
        if (!use_paged_global_kv || tokens == nullptr || n_tokens < kGemma4KvPageTokens) return;
        const int full_pages = n_tokens >> kGemma4KvPageShift;
        uint64_t h = 0ULL;
        bool table_changed = false;
        for (int lg = 0; lg < full_pages; ++lg) {
            h = zako_kv::hash_prefix_page(
                h, tokens + static_cast<size_t>(lg) * static_cast<size_t>(kGemma4KvPageTokens),
                static_cast<size_t>(kGemma4KvPageTokens));
            if (global_kv_pool.attach_prefix_page(slot, lg, h)) {
                table_changed = true;
            } else {
                global_kv_pool.register_prefix_page(slot, lg, h);
            }
        }
        if (table_changed) {
            sync_global_page_table_row(slot);
        }
    }

    void release_global_kv_pages(int slot) {
        if (!use_paged_global_kv) return;
        if (stream) CUDA_CHECK(cudaStreamSynchronize(stream));
        global_kv_pool.release_slot(slot);
        sync_global_page_table_row(slot);
    }

    void bind_slot_kv(int slot_id) {
        if (total_kv_slots > 1 && slot_id >= 0 && slot_id < total_kv_slots) {
            kv_caches = slot_kv_caches[static_cast<size_t>(slot_id)];
        }
    }

    void forward_decode_b1_slot(int slot_id, int32_t tok, int pos) {
        if (total_kv_slots <= 1 || slot_id < 0 || slot_id >= total_kv_slots) {
            forward_decode_b1(tok, pos);
            return;
        }
        bind_slot_kv(slot_id);
        cudaGraphExec_t& gexec = slot_decode_graphs[static_cast<size_t>(slot_id)];
        if (gexec == nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaGraph_t graph = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            forward_device(1, 0, d_pos, true);
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_token_ids, &tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaGraphLaunch(gexec, stream));
    }

    bool ensure_vocab_loaded() {
        if (vocab_loaded) return true;
        if (tokenizer_path.empty()) return false;
        auto t0 = std::chrono::steady_clock::now();
        if (!load_hf_tokenizer_vocab(tokenizer_path, cfg.vocab_size, vocab_pieces)) {
            std::fprintf(stderr, "[zako-gemma4] Failed to load tokenizer vocab from %s\n", tokenizer_path.c_str());
            return false;
        }
        std::vector<int32_t> eos_ids = {cfg.eos_token_id, cfg.eot_token_id};
        single_grammar.init(vocab_pieces, eos_ids);
        vocab_loaded = true;
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[zako-gemma4] Loaded %d tokenizer pieces for GPU JSON grammar in %.3fs\n",
                     cfg.vocab_size, sec);
        return true;
    }

    void forward_verify_batch(const int32_t* ids, int B, int pos) {
        if (B >= 2 && B <= 8) {
            if (verify_graph_exec[B] == nullptr) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                cudaGraph_t graph = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                forward_device(B, 0, d_pos, true, true);
                CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
                CUDA_CHECK(cudaGraphInstantiate(&verify_graph_exec[B], graph, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphDestroy(graph));
            }
            CUDA_CHECK(cudaMemcpyAsync(d_token_ids, ids, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaGraphLaunch(verify_graph_exec[B], stream));
        } else {
            forward_chunk(ids, B, pos, true, true);
        }
    }

    static bool check_stdin_cancel(bool stream_protocol) {
        if (!stream_protocol) return false;
        struct pollfd pfd{};
        pfd.fd = STDIN_FILENO;
        pfd.events = POLLIN;
        if (poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN)) {
            std::string cmd;
            if (std::getline(std::cin, cmd)) {
                while (!cmd.empty() && (cmd.back() == '\r' || cmd.back() == '\n' || cmd.back() == ' ')) {
                    cmd.pop_back();
                }
                if (cmd == "CANCEL") return true;
            }
        }
        return false;
    }

    struct SamplingParams {
        float    temp   = 0.0f;
        float    top_p  = 1.0f;
        int      top_k  = 0;
        float    min_p  = 0.0f;
        float    pres   = 0.0f;
        float    freq   = 0.0f;
        float    rep    = 1.0f;
        uint64_t seed   = 42ULL;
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

    static void apply_penalties(
        float* row,
        int vocab_size,
        const SamplingParams& sp,
        const std::unordered_map<int32_t, int>& counts)
    {
        if (!sp.has_penalties() || counts.empty()) return;
        for (const auto& kv : counts) {
            int32_t tid = kv.first;
            int c = kv.second;
            if (tid < 0 || tid >= vocab_size || c <= 0) continue;
            float l = row[tid];
            if (sp.rep != 1.0f && sp.rep > 0.0f) {
                l = (l > 0.0f) ? (l / sp.rep) : (l * sp.rep);
            }
            if (sp.pres != 0.0f) l -= sp.pres;
            if (sp.freq != 0.0f) l -= sp.freq * static_cast<float>(c);
            row[tid] = l;
        }
    }

    // Build filtered target probability distribution (top_k -> softmax -> min_p -> top_p).
    // Returns normalized candidates sorted by descending probability.
    static void build_filtered_dist(
        float* row,
        int vocab_size,
        const SamplingParams& sp,
        const std::unordered_map<int32_t, int>& counts,
        std::vector<ProbCand>& out)
    {
        out.clear();
        apply_penalties(row, vocab_size, sp, counts);

        if (sp.temp <= 1e-6f) {
            int32_t best_id = 0;
            float best_l = -1e30f;
            for (int i = 0; i < vocab_size; ++i) {
                if (row[i] > best_l) {
                    best_l = row[i];
                    best_id = i;
                }
            }
            out.push_back({best_id, 1.0f});
            return;
        }

        const int eff_k = (sp.top_k > 0 && sp.top_k < vocab_size) ? sp.top_k : 0;
        if (eff_k > 0) {
            // Fast O(V) min-heap of size eff_k (tie-break by smaller id to match GPU topk_better)
            out.reserve(eff_k);
            auto better = [](const ProbCand& a, const ProbCand& b) {
                return (a.val > b.val) || (a.val == b.val && a.id < b.id);
            };
            for (int i = 0; i < eff_k; ++i) {
                out.push_back({i, row[i]});
            }
            std::make_heap(out.begin(), out.end(), better);
            for (int i = eff_k; i < vocab_size; ++i) {
                ProbCand cand{i, row[i]};
                if (better(cand, out.front())) {
                    std::pop_heap(out.begin(), out.end(), better);
                    out.back() = cand;
                    std::push_heap(out.begin(), out.end(), better);
                }
            }
            std::sort(out.begin(), out.end(), better);
        } else {
            float max_l = -1e30f;
            for (int i = 0; i < vocab_size; ++i) {
                if (row[i] > max_l) max_l = row[i];
            }
            // Keep all logits within 20*T of max (exp(-20) ~ 2e-9)
            float cutoff = max_l - 20.0f * sp.temp;
            out.reserve(512);
            for (int i = 0; i < vocab_size; ++i) {
                if (row[i] >= cutoff) out.push_back({i, row[i]});
            }
            if (out.empty()) out.push_back({0, row[0]});
            std::sort(out.begin(), out.end(),
                      [](const ProbCand& a, const ProbCand& b) { return a.val > b.val; });
        }

        const float max_l = out[0].val;
        const float inv_t = 1.0f / sp.temp;
        double sum = 0.0;
        for (auto& c : out) {
            c.val = std::exp((c.val - max_l) * inv_t);
            sum += static_cast<double>(c.val);
        }
        if (sum <= 0.0) {
            out.resize(1);
            out[0].val = 1.0f;
            return;
        }
        const float inv_sum = static_cast<float>(1.0 / sum);
        for (auto& c : out) c.val *= inv_sum;

        // min_p filter (relative to top probability)
        if (sp.min_p > 0.0f && sp.min_p < 1.0f && out.size() > 1) {
            float p_cut = sp.min_p * out[0].val;
            size_t keep = 1;
            while (keep < out.size() && out[keep].val >= p_cut) keep++;
            out.resize(keep);
        }

        // top_p (nucleus) filter
        if (sp.top_p > 0.0f && sp.top_p < 1.0f && out.size() > 1) {
            double cum = 0.0;
            size_t keep = 0;
            for (size_t i = 0; i < out.size(); ++i) {
                cum += static_cast<double>(out[i].val);
                keep = i + 1;
                if (cum >= static_cast<double>(sp.top_p)) break;
            }
            out.resize(std::max<size_t>(1, keep));
        }

        // Renormalize surviving distribution
        double fsum = 0.0;
        for (const auto& c : out) fsum += static_cast<double>(c.val);
        if (fsum > 0.0) {
            float inv_f = static_cast<float>(1.0 / fsum);
            for (auto& c : out) c.val *= inv_f;
        } else {
            out.resize(1);
            out[0].val = 1.0f;
        }
    }

    static int32_t sample_from_dist(const std::vector<ProbCand>& dist, uint64_t& rng_state) {
        if (dist.size() <= 1) return dist.empty() ? 0 : dist[0].id;
        double target = next_rand01(rng_state);
        double cdf = 0.0;
        for (const auto& c : dist) {
            cdf += static_cast<double>(c.val);
            if (cdf >= target) return c.id;
        }
        return dist.back().id;
    }

    bool can_use_gpu_topk(const SamplingParams& sp) const {
        return apx_gpu_topk
            && sp.temp > 1e-6f
            && sp.top_k > 0
            && sp.top_k <= kTopKMax
            && sp.top_k < cfg.vocab_size
            && !sp.has_penalties();
    }

    static void build_dist_from_sorted_topk(
        const float* vals,
        const int32_t* idxs,
        int K,
        const SamplingParams& sp,
        std::vector<ProbCand>& out)
    {
        out.clear();
        out.reserve(K);
        for (int i = 0; i < K; ++i) {
            out.push_back({idxs[i], vals[i]});
        }
        if (out.empty()) return;

        const float max_l = out[0].val;
        const float inv_t = 1.0f / sp.temp;
        double sum = 0.0;
        for (auto& c : out) {
            c.val = std::exp((c.val - max_l) * inv_t);
            sum += static_cast<double>(c.val);
        }
        if (sum <= 0.0) {
            out.resize(1);
            out[0].val = 1.0f;
            return;
        }
        const float inv_sum = static_cast<float>(1.0 / sum);
        for (auto& c : out) c.val *= inv_sum;

        if (sp.min_p > 0.0f && sp.min_p < 1.0f && out.size() > 1) {
            float p_cut = sp.min_p * out[0].val;
            size_t keep = 1;
            while (keep < out.size() && out[keep].val >= p_cut) keep++;
            out.resize(keep);
        }

        if (sp.top_p > 0.0f && sp.top_p < 1.0f && out.size() > 1) {
            double cum = 0.0;
            size_t keep = 0;
            for (size_t i = 0; i < out.size(); ++i) {
                cum += static_cast<double>(out[i].val);
                keep = i + 1;
                if (cum >= static_cast<double>(sp.top_p)) break;
            }
            out.resize(std::max<size_t>(1, keep));
        }

        double fsum = 0.0;
        for (const auto& c : out) fsum += static_cast<double>(c.val);
        if (fsum > 0.0) {
            float inv_f = static_cast<float>(1.0 / fsum);
            for (auto& c : out) c.val *= inv_f;
        } else {
            out.resize(1);
            out[0].val = 1.0f;
        }
    }

    void run_gpu_topk_batch(int B, int K) {
        dim3 g1(kTopKBlocks, B);
        topk64_stage1_kernel<<<g1, 256, 0, stream>>>(
            d_logits, d_topk_stage1_vals, d_topk_stage1_idxs, cfg.vocab_size, K);
        topk64_stage2_kernel<<<B, 256, 0, stream>>>(
            d_topk_stage1_vals, d_topk_stage1_idxs, d_topk_out_vals, d_topk_out_idxs, K);
        const size_t total = static_cast<size_t>(B) * K;
        if (h_topk_vals.size() < total) {
            h_topk_vals.resize(total);
            h_topk_idxs.resize(total);
        }
        CUDA_CHECK(cudaMemcpyAsync(
            h_topk_vals.data(), d_topk_out_vals, total * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            h_topk_idxs.data(), d_topk_out_idxs, total * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    int32_t sample_token(
        const SamplingParams& sp,
        uint64_t& rng_state,
        const std::unordered_map<int32_t, int>& counts,
        std::vector<ProbCand>& scratch_dist)
    {
        if (sp.is_greedy()) {
            argmax_block_kernel<<<256, 256, 0, stream>>>(d_logits, d_argmax_vals, d_argmax_idxs, cfg.vocab_size);
            argmax_final_kernel<<<1, 256, 0, stream>>>(d_argmax_vals, d_argmax_idxs, d_argmax_out, 256);
            int32_t tok = 0;
            CUDA_CHECK(cudaMemcpyAsync(&tok, d_argmax_out, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            return tok;
        }

        if (can_use_gpu_topk(sp)) {
            run_gpu_topk_batch(1, sp.top_k);
            build_dist_from_sorted_topk(h_topk_vals.data(), h_topk_idxs.data(), sp.top_k, sp, scratch_dist);
            return sample_from_dist(scratch_dist, rng_state);
        }

        if (static_cast<int>(h_logits.size()) < cfg.vocab_size) {
            h_logits.resize(cfg.vocab_size);
        }
        CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), d_logits, cfg.vocab_size * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        build_filtered_dist(h_logits.data(), cfg.vocab_size, sp, counts, scratch_dist);
        return sample_from_dist(scratch_dist, rng_state);
    }

    int32_t sample_token_with_grammar(
        const SamplingParams& sp,
        uint64_t& rng_state,
        const std::unordered_map<int32_t, int>& counts,
        std::vector<ProbCand>& scratch_dist,
        zako_grammar::JsonGrammarMask* grammar,
        int mask_slot = 0)
    {
        if (grammar == nullptr || grammar->mode() == zako_grammar::GrammarMode::NONE) {
            return sample_token(sp, rng_state, counts, scratch_dist);
        }
        int allowed = grammar->build_bitmask(grammar_mask_buf.host_ptr(mask_slot));
        if (allowed <= 0) {
            return cfg.eos_token_id;
        }
        CUDA_CHECK(grammar_mask_buf.upload_async(mask_slot, stream));

        const int K = (sp.temp <= 1e-6f && !sp.has_penalties())
            ? 1
            : ((sp.top_k > 0 && sp.top_k <= zako_grammar::kConstrainedTopKMax)
                ? sp.top_k : zako_grammar::kConstrainedTopKMax);

        CUDA_CHECK(zako_grammar::launch_topk64_constrained(
            d_logits,
            grammar_mask_buf.device_ptr(mask_slot),
            d_topk_stage1_vals,
            d_topk_stage1_idxs,
            d_topk_out_vals,
            d_topk_out_idxs,
            cfg.vocab_size,
            K,
            1,
            stream));

        if (static_cast<int>(h_topk_vals.size()) < K) {
            h_topk_vals.resize(static_cast<size_t>(K));
            h_topk_idxs.resize(static_cast<size_t>(K));
        }
        CUDA_CHECK(cudaMemcpyAsync(
            h_topk_vals.data(), d_topk_out_vals, static_cast<size_t>(K) * sizeof(float),
            cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            h_topk_idxs.data(), d_topk_out_idxs, static_cast<size_t>(K) * sizeof(int32_t),
            cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        int valid_k = 0;
        for (int i = 0; i < K; ++i) {
            if (h_topk_idxs[i] >= 0 && std::isfinite(h_topk_vals[i])) {
                h_topk_vals[valid_k] = h_topk_vals[i];
                h_topk_idxs[valid_k] = h_topk_idxs[i];
                ++valid_k;
            }
        }
        if (valid_k == 0) {
            return cfg.eos_token_id;
        }
        if (sp.temp <= 1e-6f && !sp.has_penalties()) {
            return h_topk_idxs[0];
        }
        if (sp.has_penalties() && !counts.empty()) {
            std::vector<ProbCand> cands;
            cands.reserve(static_cast<size_t>(valid_k));
            for (int i = 0; i < valid_k; ++i) {
                int32_t tid = h_topk_idxs[i];
                float l = h_topk_vals[i];
                auto it = counts.find(tid);
                if (it != counts.end() && it->second > 0) {
                    if (sp.rep != 1.0f && sp.rep > 0.0f) {
                        l = (l > 0.0f) ? (l / sp.rep) : (l * sp.rep);
                    }
                    if (sp.pres != 0.0f) l -= sp.pres;
                    if (sp.freq != 0.0f) l -= sp.freq * static_cast<float>(it->second);
                }
                cands.push_back({tid, l});
            }
            std::sort(cands.begin(), cands.end(), [](const ProbCand& a, const ProbCand& b) {
                return (a.val > b.val) || (a.val == b.val && a.id < b.id);
            });
            for (int i = 0; i < valid_k; ++i) {
                h_topk_idxs[i] = cands[static_cast<size_t>(i)].id;
                h_topk_vals[i] = cands[static_cast<size_t>(i)].val;
            }
            if (sp.temp <= 1e-6f) {
                return h_topk_idxs[0];
            }
        }
        build_dist_from_sorted_topk(h_topk_vals.data(), h_topk_idxs.data(), valid_k, sp, scratch_dist);
        return sample_from_dist(scratch_dist, rng_state);
    }

    struct GenStats {
        int    generated     = 0;
        int    cached_tokens = 0;
        double pf_tps        = 0.0;
        double dec_tps       = 0.0;
        double acc           = 1.0;
        double avg_accept    = 0.0;
        bool   cancelled     = false;
    };

    static double next_rand01(uint64_t& rng_state) {
        rng_state ^= rng_state >> 12;
        rng_state ^= rng_state << 25;
        rng_state ^= rng_state >> 27;
        return static_cast<double>((rng_state * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
    }

    GenStats generate(
        const std::vector<int32_t>& prompt_ids,
        int max_new,
        const std::unordered_set<int32_t>& stops,
        const SamplingParams& sp,
        bool stream_protocol,
        const std::string& mode = "auto",
        int gamma = 4)
    {
        GenStats st{};
        if (prompt_ids.empty() || max_new <= 0) return st;

        prefix_cache.load_env_override();
        int n_prompt = static_cast<int>(prompt_ids.size());
        if (n_prompt >= max_seq) n_prompt = max_seq - 1;

        int reuse_len = prefix_cache.compute_reuse_len(prompt_ids, n_prompt);
        if (reuse_len == 0) {
            release_global_kv_pages(0);
        }
        st.cached_tokens = reuse_len;
        int pos = reuse_len;
        auto t_pf0 = std::chrono::steady_clock::now();

        while (pos < n_prompt) {
            if (check_stdin_cancel(stream_protocol)) {
                st.cancelled = true;
                prefix_cache.reset();
                release_global_kv_pages(0);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                return st;
            }
            int step = std::min(chunk_cap, n_prompt - pos);
            bool is_last = (pos + step == n_prompt);
            if (!prepare_global_write_range(0, pos, step)) {
                std::fprintf(stderr, "[zako-gemma4] OOM allocating global KV pages (pos=%d step=%d)\n", pos, step);
                prefix_cache.reset();
                release_global_kv_pages(0);
                return st;
            }
            forward_chunk(prompt_ids.data() + pos, step, pos, is_last, false);
            pos += step;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        prefix_cache.commit_prefill(prompt_ids.data(), reuse_len, n_prompt);
        dedup_or_register_cow_prefix_pages(0, prompt_ids.data(), n_prompt);
        auto t_pf1 = std::chrono::steady_clock::now();
        double pf_sec = std::chrono::duration<double>(t_pf1 - t_pf0).count();
        st.pf_tps = (pf_sec > 1e-9) ? (static_cast<double>(n_prompt) / pf_sec) : 0.0;

        uint64_t rng = sp.seed ? sp.seed : 42ULL;
        std::unordered_map<int32_t, int> token_counts;
        std::vector<ProbCand> scratch_dist;
        auto t_dec0 = std::chrono::steady_clock::now();

        auto emit_tok = [&](int32_t tok, bool is_last_tok) {
            if (stream_protocol) {
                std::printf("T %d\n", tok);
                std::fflush(stdout);
            } else {
                std::printf("%d%s", tok, is_last_tok ? "\n" : ",");
            }
        };

        zako_grammar::JsonGrammarMask* active_grammar = nullptr;
        if (sp.has_grammar()) {
            if (ensure_vocab_loaded()) {
                single_grammar.reset(sp.grammar_mode, sp.schema_keys);
                active_grammar = &single_grammar;
            } else {
                std::fprintf(stderr, "[zako-gemma4] Warning: grammar requested but tokenizer vocab unavailable; running unconstrained\n");
            }
        }

        const bool use_spec = has_assistant && (active_grammar == nullptr) &&
                              (mode != "nospec" && mode != "NOSPEC") && (gamma > 0);

        int32_t next_tok = sample_token_with_grammar(sp, rng, token_counts, scratch_dist, active_grammar, 0);
        if (!use_spec) {
            for (int step = 0; step < max_new && pos < max_seq; ++step) {
                emit_tok(next_tok, (step + 1 >= max_new));
                token_counts[next_tok]++;
                st.generated++;

                if (active_grammar != nullptr) {
                    active_grammar->advance(next_tok);
                    if (active_grammar->is_done()) break;
                }
                if (stops.find(next_tok) != stops.end()) break;
                if (step + 1 >= max_new || pos + 1 >= max_seq) break;
                if (check_stdin_cancel(stream_protocol)) {
                    st.cancelled = true;
                    break;
                }

                if (!prepare_global_write_range(0, pos, 1)) {
                    std::fprintf(stderr, "[zako-gemma4] OOM allocating global KV page at pos=%d\n", pos);
                    break;
                }
                forward_decode_b1(next_tok, pos);
                prefix_cache.append_token(next_tok);
                pos += 1;
                next_tok = sample_token_with_grammar(sp, rng, token_counts, scratch_dist, active_grammar, 0);
            }
            st.acc = 1.0;
        } else {
            const int max_g = std::min(gamma, logits_batch_cap - 1);
            const Gemma4SharedKVView sliding_kv = make_shared_kv_view(assistant.cfg.backbone_sliding_kv_layer);
            const Gemma4SharedKVView global_kv  = make_shared_kv_view(assistant.cfg.backbone_global_kv_layer);
            const float* h_backbone_ptr = d_h_norm;

            long total_drafted  = 0;
            long total_accepted = 0;
            long spec_rounds    = 0;
            double ema_acc      = 0.60;
            int  skip_rounds    = 0;

            std::vector<int32_t> verify_ids(1 + max_g);
            std::vector<int32_t> target_preds(1 + max_g);

            while (st.generated < max_new && pos < max_seq) {
                emit_tok(next_tok, (st.generated + 1 >= max_new));
                token_counts[next_tok]++;
                st.generated++;

                if (stops.find(next_tok) != stops.end()) break;
                if (st.generated >= max_new || pos + 1 >= max_seq) break;
                if (check_stdin_cancel(stream_protocol)) {
                    st.cancelled = true;
                    break;
                }

                int target_g = (spec_rounds >= 3 && ema_acc < 0.52) ? std::min(2, max_g) : max_g;
                int cur_gamma = std::min(target_g, std::min(max_new - st.generated, max_seq - pos - 1));
                if (skip_rounds > 0 || cur_gamma <= 0) {
                    if (skip_rounds > 0) skip_rounds--;
                    if (!prepare_global_write_range(0, pos, 1)) {
                        std::fprintf(stderr, "[zako-gemma4] OOM allocating global KV page at pos=%d\n", pos);
                        break;
                    }
                    forward_decode_b1(next_tok, pos);
                    prefix_cache.append_token(next_tok);
                    pos += 1;
                    next_tok = sample_token(sp, rng, token_counts, scratch_dist);
                    h_backbone_ptr = d_h_norm;
                    continue;
                }

                std::vector<int32_t> drafted = assistant.draft_tokens(
                    next_tok, h_backbone_ptr, d_embed_tokens,
                    sliding_kv, global_kv, pos, cur_gamma, stream);
                int d_len = static_cast<int>(drafted.size());
                total_drafted += d_len;
                spec_rounds++;

                verify_ids[0] = next_tok;
                for (int k = 0; k < d_len; ++k) {
                    verify_ids[1 + k] = drafted[k];
                }
                int B = 1 + d_len;
                if (!prepare_global_write_range(0, pos, B)) {
                    std::fprintf(stderr, "[zako-gemma4] OOM allocating global KV pages at pos=%d B=%d\n", pos, B);
                    break;
                }
                forward_verify_batch(verify_ids.data(), B, pos);

                int n_acc = 0;
                bool hit_stop = false;
                if (sp.is_greedy()) {
                    argmax_batch(B, target_preds.data());
                    for (int k = 0; k < d_len; ++k) {
                        if (drafted[k] == target_preds[k]) {
                            n_acc++;
                            emit_tok(drafted[k], (st.generated + 1 >= max_new));
                            token_counts[drafted[k]]++;
                            st.generated++;
                            if (stops.find(drafted[k]) != stops.end() || st.generated >= max_new) {
                                hit_stop = true;
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                    next_tok = target_preds[n_acc];
                } else {
                    // Lossless speculative rejection sampling over filtered (top_k/top_p/min_p/penalty) target dist
                    const bool use_gpu_topk = can_use_gpu_topk(sp);
                    if (use_gpu_topk) {
                        run_gpu_topk_batch(B, sp.top_k);
                    } else {
                        if (static_cast<int>(h_logits.size()) < B * cfg.vocab_size) {
                            h_logits.resize(static_cast<size_t>(B) * cfg.vocab_size);
                        }
                        CUDA_CHECK(cudaMemcpyAsync(
                            h_logits.data(), d_logits,
                            static_cast<size_t>(B) * cfg.vocab_size * sizeof(float),
                            cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                    }

                    int32_t bonus_or_resamp = 0;
                    for (int k = 0; k <= d_len; ++k) {
                        if (use_gpu_topk) {
                            const int64_t off = static_cast<int64_t>(k) * sp.top_k;
                            build_dist_from_sorted_topk(
                                h_topk_vals.data() + off, h_topk_idxs.data() + off,
                                sp.top_k, sp, scratch_dist);
                        } else {
                            float* row = h_logits.data() + static_cast<int64_t>(k) * cfg.vocab_size;
                            build_filtered_dist(row, cfg.vocab_size, sp, token_counts, scratch_dist);
                        }
                        if (k == d_len) {
                            bonus_or_resamp = sample_from_dist(scratch_dist, rng);
                            break;
                        }
                        int32_t d_tok = drafted[k];
                        double p_d = 0.0;
                        int d_idx = -1;
                        for (int ci = 0; ci < static_cast<int>(scratch_dist.size()); ++ci) {
                            if (scratch_dist[ci].id == d_tok) {
                                p_d = static_cast<double>(scratch_dist[ci].val);
                                d_idx = ci;
                                break;
                            }
                        }
                        if (p_d > 0.0 && next_rand01(rng) < p_d) {
                            n_acc++;
                            emit_tok(d_tok, (st.generated + 1 >= max_new));
                            token_counts[d_tok]++;
                            st.generated++;
                            if (stops.find(d_tok) != stops.end() || st.generated >= max_new) {
                                hit_stop = true;
                                break;
                            }
                        } else {
                            // Reject: sample from normalized (p_target - one_hot(d_tok))_+
                            double rem_sum = 1.0 - p_d;
                            if (d_idx >= 0) scratch_dist[d_idx].val = 0.0f;
                            if (rem_sum <= 1e-9) {
                                bonus_or_resamp = d_tok;
                            } else {
                                double target = next_rand01(rng) * rem_sum;
                                double cdf = 0.0;
                                bonus_or_resamp = scratch_dist.back().id;
                                for (const auto& c : scratch_dist) {
                                    cdf += static_cast<double>(c.val);
                                    if (cdf >= target) { bonus_or_resamp = c.id; break; }
                                }
                            }
                            break;
                        }
                    }
                    next_tok = bonus_or_resamp;
                }

                total_accepted += n_acc;
                if (d_len > 0) {
                    double r_acc = static_cast<double>(n_acc) / static_cast<double>(d_len);
                    ema_acc = 0.65 * ema_acc + 0.35 * r_acc;
                    if (spec_rounds >= 3 && ema_acc < 0.44) {
                        skip_rounds = 6;
                    }
                }
                prefix_cache.append_verified(verify_ids.data(), 1 + n_acc, B);
                pos += 1 + n_acc;

                if (hit_stop || pos >= max_seq) break;

                h_backbone_ptr = d_h_norm + static_cast<int64_t>(n_acc) * cfg.hidden_size;
            }

            st.acc        = (total_drafted > 0) ? (static_cast<double>(total_accepted) / static_cast<double>(total_drafted)) : 1.0;
            st.avg_accept = (spec_rounds > 0)   ? (static_cast<double>(total_accepted) / static_cast<double>(spec_rounds))   : 0.0;
        }

        auto t_dec1 = std::chrono::steady_clock::now();
        double dec_sec = std::chrono::duration<double>(t_dec1 - t_dec0).count();
        st.dec_tps = (dec_sec > 1e-9 && st.generated > 0)
            ? (static_cast<double>(st.generated) / dec_sec)
            : 0.0;
        return st;
    }

    static zako_grammar::GrammarMode parse_grammar_mode_str(const std::string& s) {
        if (s == "json_object" || s == "json" || s == "object") {
            return zako_grammar::GrammarMode::JSON_OBJECT;
        }
        if (s == "json_value" || s == "value") {
            return zako_grammar::GrammarMode::JSON_VALUE;
        }
        return zako_grammar::GrammarMode::NONE;
    }

    static void parse_csv_strings(const std::string& csv, std::vector<std::string>& out) {
        out.clear();
        if (csv.empty() || csv == "-") return;
        size_t pos = 0;
        while (pos < csv.size()) {
            size_t c = csv.find(',', pos);
            if (c == std::string::npos) c = csv.size();
            if (c > pos) out.push_back(csv.substr(pos, c - pos));
            if (c == csv.size()) break;
            pos = c + 1;
        }
    }

    static bool parse_i32_csv_local(const std::string& csv, std::vector<int32_t>& out) {
        out.clear();
        if (csv.empty()) return false;
        size_t pos = 0;
        while (pos < csv.size()) {
            size_t c = csv.find(',', pos);
            if (c == std::string::npos) c = csv.size();
            if (c == pos) return false;
            std::string tok = csv.substr(pos, c - pos);
            char* end = nullptr;
            long v = std::strtol(tok.c_str(), &end, 10);
            if (!end || *end != '\0') return false;
            out.push_back(static_cast<int32_t>(v));
            if (c == csv.size()) break;
            pos = c + 1;
        }
        return !out.empty();
    }

    int run_serve_batch(const SamplingParams& default_sp) {
        std::vector<int32_t> eos_ids = {cfg.eos_token_id, cfg.eot_token_id};
        const int slot_seq_cap = use_paged_global_kv
            ? max_seq
            : ((total_kv_slots > 1)
                ? std::max(64, (max_seq / total_kv_slots) & ~15)
                : max_seq);

        slot_scheduler.init(max_batch_slots, max_parked_slots);
        std::vector<zako_grammar::BatchSlotState> slots(static_cast<size_t>(total_kv_slots));
        for (int sid = 0; sid < total_kv_slots; ++sid) {
            auto& s = slots[static_cast<size_t>(sid)];
            s.slot_id        = sid;
            s.status         = zako_grammar::SlotStatus::IDLE;
            s.kv_slot_offset = sid * slot_seq_cap;
            if (vocab_loaded) {
                s.grammar.init(vocab_pieces, eos_ids);
            }
        }
        bool slot_grammars_inited = vocab_loaded;

        struct SlotRuntime {
            SamplingParams sp{};
            uint64_t rng = 42ULL;
            std::unordered_map<int32_t, int> token_counts;
            std::vector<ProbCand> scratch_dist;
            int32_t next_tok = 0;
            int pos = 0;
            double pf_tps = 0.0;
            std::chrono::steady_clock::time_point t_dec0{};
            bool has_next_tok = false;
        };
        std::vector<SlotRuntime> rt(static_cast<size_t>(total_kv_slots));

        struct PendingReq {
            std::string rid;
            int max_new = 64;
            std::vector<int32_t> prompt;
            std::vector<int32_t> stops;
            SamplingParams sp{};
        };
        std::deque<PendingReq> pending;

        auto ensure_slot_grammars = [&]() -> bool {
            if (slot_grammars_inited) return true;
            if (!ensure_vocab_loaded()) return false;
            for (int sid = 0; sid < total_kv_slots; ++sid) {
                slots[static_cast<size_t>(sid)].grammar.init(vocab_pieces, eos_ids);
            }
            slot_grammars_inited = true;
            return true;
        };

        auto release_batch_slot = [&](int sid) {
            if (sid < 0 || sid >= total_kv_slots) return;
            auto& s = slots[static_cast<size_t>(sid)];
            s.status = zako_grammar::SlotStatus::IDLE;
            s.request_id.clear();
            s.kv_len = 0;
            s.cached_prefix_len = 0;
            s.generated_tokens = 0;
            s.prompt_tokens.clear();
            s.generated_history.clear();
            s.stop_tokens.clear();
            s.finish_reason.clear();
            s.grammar.reset(zako_grammar::GrammarMode::NONE, {});
            slot_prefix_caches[static_cast<size_t>(sid)].reset();
            release_global_kv_pages(sid);
            slot_scheduler.release_slot(sid);
        };

        auto step_slot_token = [&](int sid, int32_t tok) -> bool {
            auto& s = slots[static_cast<size_t>(sid)];
            s.generated_history.push_back(tok);
            s.generated_tokens += 1;
            s.kv_len += 1;
            if (s.grammar.mode() != zako_grammar::GrammarMode::NONE) {
                s.grammar.advance(tok);
                if (s.grammar.is_done()) {
                    s.status = zako_grammar::SlotStatus::FINISHED;
                    s.finish_reason = "stop";
                    return true;
                }
            }
            if (s.is_stop_token(tok)) {
                s.status = zako_grammar::SlotStatus::FINISHED;
                s.finish_reason = "stop";
                return true;
            }
            if (s.generated_tokens >= s.max_new_tokens) {
                s.status = zako_grammar::SlotStatus::FINISHED;
                s.finish_reason = "length";
                return true;
            }
            if (s.kv_len >= slot_seq_cap) {
                s.status = zako_grammar::SlotStatus::FINISHED;
                s.finish_reason = "length";
                return true;
            }
            return false;
        };

        auto admit_pending = [&]() {
            while (!pending.empty() && slot_scheduler.active_count() < slot_scheduler.max_active()) {
                const PendingReq& front = pending.front();
                const int prompt_len = static_cast<int>(front.prompt.size());
                if (use_paged_global_kv && prompt_len > 0 && prompt_len < slot_seq_cap) {
                    const size_t needed_pages = static_cast<size_t>(
                        (prompt_len + kGemma4KvPageTokens - 1) >> kGemma4KvPageShift);
                    const size_t avail_pages =
                        global_kv_pool.total_free_count() + global_kv_pool.max_expandable_pages();
                    if (avail_pages < needed_pages) {
                        if (slot_scheduler.active_count() > 0 || slot_scheduler.parked_count() > 0) {
                            // Backpressure: wait for active/parked slots to finish and release pages
                            break;
                        }
                        std::printf("ERR %s kv_oom\n", front.rid.c_str());
                        std::fflush(stdout);
                        pending.pop_front();
                        continue;
                    }
                }

                int sid = slot_scheduler.acquire_active();
                if (sid < 0) break;

                PendingReq req = std::move(pending.front());
                pending.pop_front();
                zako_grammar::GrammarMode gm = req.sp.grammar_mode;
                if (gm != zako_grammar::GrammarMode::NONE) {
                    if (!ensure_slot_grammars()) {
                        std::fprintf(stderr, "[zako-gemma4] WARNING: grammar requested for rid=%s but tokenizer unavailable; falling back to NONE\n",
                                     req.rid.c_str());
                        gm = zako_grammar::GrammarMode::NONE;
                    }
                }
                auto& s = slots[static_cast<size_t>(sid)];
                s.status            = zako_grammar::SlotStatus::PREFILL;
                s.request_id        = std::move(req.rid);
                s.kv_len            = 0;
                s.cached_prefix_len = 0;
                s.max_new_tokens    = req.max_new;
                s.generated_tokens  = 0;
                s.prompt_tokens     = std::move(req.prompt);
                s.generated_history.clear();
                s.stop_tokens       = std::move(req.stops);
                s.finish_reason.clear();
                s.sampling.temperature        = req.sp.temp;
                s.sampling.top_p              = req.sp.top_p;
                s.sampling.top_k              = req.sp.top_k;
                s.sampling.min_p              = req.sp.min_p;
                s.sampling.presence_penalty   = req.sp.pres;
                s.sampling.frequency_penalty  = req.sp.freq;
                s.sampling.repetition_penalty = req.sp.rep;
                s.sampling.seed               = req.sp.seed;
                if (gm != zako_grammar::GrammarMode::NONE && slot_grammars_inited) {
                    s.grammar.reset(gm, req.sp.schema_keys);
                } else {
                    s.grammar.reset(zako_grammar::GrammarMode::NONE, {});
                }

                auto& r = rt[static_cast<size_t>(sid)];
                r.sp = req.sp;
                r.sp.grammar_mode = gm;
                r.rng = (req.sp.seed == 0ULL) ? 0x9e3779b97f4a7c15ULL : req.sp.seed;
                r.token_counts.clear();
                r.scratch_dist.clear();
                r.next_tok = 0;
                r.pos = 0;
                r.pf_tps = 0.0;
                r.has_next_tok = false;
            }
        };

        std::printf("READY\n");
        std::fflush(stdout);

        std::string stdin_buf;
        bool stdin_eof = false;
        bool quit_requested = false;

        auto process_line = [&](std::string line) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
                line.pop_back();
            }
            if (line.empty()) return;
            if (line == "QUIT") {
                quit_requested = true;
                return;
            }
            if (line == "STEP") {
                return;
            }
            if (line.rfind("PING", 0) == 0) {
                std::string payload = (line.size() > 5) ? line.substr(5) : "";
                if (payload.empty()) std::printf("PONG\n");
                else                 std::printf("PONG %s\n", payload.c_str());
                std::fflush(stdout);
                return;
            }
            std::istringstream iss(line);
            std::string cmd;
            if (!(iss >> cmd)) return;

            if (cmd == "PARK") {
                std::string rid;
                if (!(iss >> rid)) return;
                for (int sid = 0; sid < total_kv_slots; ++sid) {
                    auto& s = slots[static_cast<size_t>(sid)];
                    if (s.is_active() && s.request_id == rid) {
                        if (slot_scheduler.park_slot(sid)) {
                            std::printf("PARKED %s\n", rid.c_str());
                        } else {
                            std::printf("ERR %s park_failed\n", rid.c_str());
                        }
                        std::fflush(stdout);
                        return;
                    }
                }
                std::printf("ERR %s not_found\n", rid.c_str());
                std::fflush(stdout);
                return;
            }

            if (cmd == "RESUME") {
                std::string rid;
                if (!(iss >> rid)) return;
                for (int sid = 0; sid < total_kv_slots; ++sid) {
                    auto& s = slots[static_cast<size_t>(sid)];
                    if (s.is_active() && s.request_id == rid) {
                        if (slot_scheduler.resume_slot(sid)) {
                            std::printf("RESUMED %s\n", rid.c_str());
                        } else {
                            std::printf("ERR %s resume_failed\n", rid.c_str());
                        }
                        std::fflush(stdout);
                        return;
                    }
                }
                std::printf("ERR %s not_found\n", rid.c_str());
                std::fflush(stdout);
                return;
            }

            if (cmd == "CANCEL") {
                std::string rid;
                if (!(iss >> rid)) return;
                // Remove from pending queue first
                for (auto it = pending.begin(); it != pending.end(); ++it) {
                    if (it->rid == rid) {
                        std::printf("DONE %s 0 0.00 0.00 1.000 cached_tokens=0 cancelled=1\n", rid.c_str());
                        std::fflush(stdout);
                        pending.erase(it);
                        return;
                    }
                }
                for (int sid = 0; sid < total_kv_slots; ++sid) {
                    auto& s = slots[static_cast<size_t>(sid)];
                    if (s.is_active() && s.request_id == rid) {
                        auto& r = rt[static_cast<size_t>(sid)];
                        double dec_sec = r.has_next_tok
                            ? std::chrono::duration<double>(std::chrono::steady_clock::now() - r.t_dec0).count()
                            : 0.0;
                        double dec_tps = (dec_sec > 1e-9 && s.generated_tokens > 0)
                            ? (static_cast<double>(s.generated_tokens) / dec_sec) : 0.0;
                        std::printf("DONE %s %d %.2f %.2f 1.000 cached_tokens=%d cancelled=1\n",
                                    rid.c_str(), s.generated_tokens, r.pf_tps, dec_tps, s.cached_prefix_len);
                        std::fflush(stdout);
                        release_batch_slot(sid);
                        return;
                    }
                }
                return;
            }

            if (cmd == "ADD") {
                std::string rid, stops_csv, ids_csv;
                int req_max_new = 0;
                if (!(iss >> rid >> req_max_new >> stops_csv >> ids_csv)) {
                    std::printf("ERR %s bad_request\n", rid.empty() ? "-" : rid.c_str());
                    std::fflush(stdout);
                    return;
                }
                PendingReq req;
                req.rid = rid;
                req.max_new = std::max(1, req_max_new);
                req.sp = default_sp;
                std::string kv_tok;
                while (iss >> kv_tok) {
                    size_t eq = kv_tok.find('=');
                    if (eq == std::string::npos) continue;
                    std::string k = kv_tok.substr(0, eq);
                    std::string v = kv_tok.substr(eq + 1);
                    if (k == "temp" || k == "temperature") req.sp.temp = std::strtof(v.c_str(), nullptr);
                    else if (k == "top_p") req.sp.top_p = std::strtof(v.c_str(), nullptr);
                    else if (k == "top_k") req.sp.top_k = std::atoi(v.c_str());
                    else if (k == "min_p") req.sp.min_p = std::strtof(v.c_str(), nullptr);
                    else if (k == "pres" || k == "presence_penalty") req.sp.pres = std::strtof(v.c_str(), nullptr);
                    else if (k == "freq" || k == "frequency_penalty") req.sp.freq = std::strtof(v.c_str(), nullptr);
                    else if (k == "rep" || k == "repetition_penalty") req.sp.rep = std::strtof(v.c_str(), nullptr);
                    else if (k == "seed") req.sp.seed = std::strtoull(v.c_str(), nullptr, 10);
                    else if (k == "grammar") req.sp.grammar_mode = parse_grammar_mode_str(v);
                    else if (k == "schema_keys") parse_csv_strings(v, req.sp.schema_keys);
                }
                if (!parse_i32_csv_local(ids_csv, req.prompt)) {
                    std::printf("ERR %s invalid_prompt_ids\n", rid.c_str());
                    std::fflush(stdout);
                    return;
                }
                if (stops_csv == "-" || stops_csv == "default") {
                    req.stops = {cfg.eos_token_id, cfg.eot_token_id};
                } else {
                    parse_i32_csv_local(stops_csv, req.stops);
                }
                pending.push_back(std::move(req));
                return;
            }

            std::printf("ERR - bad_request\n");
            std::fflush(stdout);
        };

        while (!quit_requested) {
            bool has_work = (slot_scheduler.active_count() > 0) || !pending.empty();
            if (!stdin_eof) {
                struct pollfd pfd{};
                pfd.fd = STDIN_FILENO;
                pfd.events = POLLIN;
                int timeout_ms = has_work ? 0 : 20;
                int pr = ::poll(&pfd, 1, timeout_ms);
                if (pr > 0 && (pfd.revents & (POLLIN | POLLHUP))) {
                    char chunk[4096];
                    ssize_t nread = ::read(STDIN_FILENO, chunk, sizeof(chunk));
                    if (nread <= 0) {
                        stdin_eof = true;
                    } else {
                        stdin_buf.append(chunk, static_cast<size_t>(nread));
                        size_t nl = std::string::npos;
                        while ((nl = stdin_buf.find('\n')) != std::string::npos) {
                            std::string line = stdin_buf.substr(0, nl);
                            stdin_buf.erase(0, nl + 1);
                            process_line(std::move(line));
                            if (quit_requested) break;
                        }
                    }
                }
            }
            if (quit_requested) break;

            admit_pending();

            if (slot_scheduler.active_count() == 0) {
                if (stdin_eof && pending.empty()) {
                    if (!stdin_buf.empty()) {
                        std::string tail = std::move(stdin_buf);
                        stdin_buf.clear();
                        process_line(std::move(tail));
                        admit_pending();
                        if (slot_scheduler.active_count() == 0 && pending.empty()) break;
                    } else {
                        break;
                    }
                }
                continue;
            }

            // 1) Prefill any ACTIVE slots in PREFILL state
            for (int sid = 0; sid < total_kv_slots; ++sid) {
                if (slot_scheduler.slot_state(sid) != zako_kv::ParkedSlotScheduler::SlotState::ACTIVE) continue;
                auto& s = slots[static_cast<size_t>(sid)];
                if (s.status != zako_grammar::SlotStatus::PREFILL) continue;
                auto& r = rt[static_cast<size_t>(sid)];
                bind_slot_kv(sid);

                const int prompt_len = static_cast<int>(s.prompt_tokens.size());
                if (prompt_len <= 0 || prompt_len >= slot_seq_cap) {
                    std::printf("ERR %s prompt_too_long\n", s.request_id.c_str());
                    std::fflush(stdout);
                    release_batch_slot(sid);
                    continue;
                }

                auto& pcache = slot_prefix_caches[static_cast<size_t>(sid)];
                pcache.load_env_override();
                int cached_len = pcache.compute_reuse_len(s.prompt_tokens, prompt_len);
                if (cached_len > 0 && cached_len >= prompt_len) {
                    cached_len = prompt_len - 1;
                }
                if (cached_len == 0) {
                    release_global_kv_pages(sid);
                }
                int compute_tokens = prompt_len - cached_len;
                auto t_pf0 = std::chrono::steady_clock::now();
                int pos = cached_len;
                bool prefill_oom = false;
                while (pos < prompt_len) {
                    int c = std::min(chunk_cap, prompt_len - pos);
                    bool compute_last = (pos + c == prompt_len);
                    if (!prepare_global_write_range(sid, pos, c)) {
                        std::fprintf(stderr,
                            "[zako-gemma4-batch] KV OOM during prefill rid=%s slot=%d pos=%d c=%d\n",
                            s.request_id.c_str(), sid, pos, c);
                        std::printf("ERR %s kv_oom\n", s.request_id.c_str());
                        std::fflush(stdout);
                        release_batch_slot(sid);
                        prefill_oom = true;
                        break;
                    }
                    CUDA_CHECK(cudaMemcpyAsync(
                        d_token_ids, s.prompt_tokens.data() + pos,
                        static_cast<size_t>(c) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream));
                    forward_device(c, pos, nullptr, compute_last);
                    pos += c;
                }
                if (prefill_oom) continue;

                CUDA_CHECK(cudaStreamSynchronize(stream));
                double pf_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
                r.pf_tps = (pf_sec > 1e-9 && compute_tokens > 0)
                    ? (static_cast<double>(compute_tokens) / pf_sec) : 0.0;
                pcache.commit_prefill(s.prompt_tokens.data(), cached_len, prompt_len);
                dedup_or_register_cow_prefix_pages(sid, s.prompt_tokens.data(), prompt_len);
                r.pos = prompt_len;
                for (int32_t t : s.prompt_tokens) r.token_counts[t]++;

                s.cached_prefix_len = cached_len;
                s.kv_len            = prompt_len;
                s.status            = zako_grammar::SlotStatus::DECODE;
                zako_grammar::JsonGrammarMask* active_g =
                    (s.grammar.mode() != zako_grammar::GrammarMode::NONE) ? &s.grammar : nullptr;
                r.next_tok = sample_token_with_grammar(
                    r.sp, r.rng, r.token_counts, r.scratch_dist, active_g, sid);
                r.has_next_tok = true;
                r.t_dec0 = std::chrono::steady_clock::now();
            }

            // 2) One round-robin decode step across all ACTIVE DECODE slots
            for (int sid = 0; sid < total_kv_slots; ++sid) {
                if (slot_scheduler.slot_state(sid) != zako_kv::ParkedSlotScheduler::SlotState::ACTIVE) continue;
                auto& s = slots[static_cast<size_t>(sid)];
                if (s.status != zako_grammar::SlotStatus::DECODE) continue;
                auto& r = rt[static_cast<size_t>(sid)];
                int32_t tok = r.next_tok;

                std::printf("TOK %s %d\n", s.request_id.c_str(), tok);
                std::fflush(stdout);
                r.token_counts[tok]++;

                bool finished = step_slot_token(sid, tok);
                if (finished || r.pos + 1 >= slot_seq_cap) {
                    double dec_sec = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - r.t_dec0).count();
                    double dec_tps = (dec_sec > 1e-9 && s.generated_tokens > 0)
                        ? (static_cast<double>(s.generated_tokens) / dec_sec) : 0.0;
                    std::fprintf(stderr,
                        "[zako-gemma4-batch] DONE rid=%s slot=%d n=%d cached=%d pf=%.2f dec=%.2f reason=%s\n",
                        s.request_id.c_str(), sid, s.generated_tokens, s.cached_prefix_len,
                        r.pf_tps, dec_tps, s.finish_reason.c_str());
                    std::printf("DONE %s %d %.2f %.2f 1.000 cached_tokens=%d\n",
                                s.request_id.c_str(), s.generated_tokens, r.pf_tps, dec_tps,
                                s.cached_prefix_len);
                    std::fflush(stdout);
                    release_batch_slot(sid);
                    continue;
                }

                if (!prepare_global_write_range(sid, r.pos, 1)) {
                    double dec_sec = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - r.t_dec0).count();
                    double dec_tps = (dec_sec > 1e-9 && s.generated_tokens > 0)
                        ? (static_cast<double>(s.generated_tokens) / dec_sec) : 0.0;
                    std::fprintf(stderr,
                        "[zako-gemma4-batch] KV OOM backpressure rid=%s slot=%d pos=%d\n",
                        s.request_id.c_str(), sid, r.pos);
                    std::printf("DONE %s %d %.2f %.2f 1.000 cached_tokens=%d\n",
                                s.request_id.c_str(), s.generated_tokens, r.pf_tps, dec_tps,
                                s.cached_prefix_len);
                    std::fflush(stdout);
                    release_batch_slot(sid);
                    continue;
                }

                forward_decode_b1_slot(sid, tok, r.pos);
                slot_prefix_caches[static_cast<size_t>(sid)].append_token(tok);
                r.pos += 1;
                zako_grammar::JsonGrammarMask* active_g =
                    (s.grammar.mode() != zako_grammar::GrammarMode::NONE) ? &s.grammar : nullptr;
                r.next_tok = sample_token_with_grammar(
                    r.sp, r.rng, r.token_counts, r.scratch_dist, active_g, sid);
            }
        }
        return 0;
    }
};

static bool parse_i32_csv(const std::string& csv, std::vector<int32_t>& out) {
    out.clear();
    if (csv.empty()) return false;
    size_t pos = 0;
    while (pos < csv.size()) {
        size_t c = csv.find(',', pos);
        if (c == std::string::npos) c = csv.size();
        if (c == pos) return false;
        std::string tok = csv.substr(pos, c - pos);
        char* end = nullptr;
        long v = std::strtol(tok.c_str(), &end, 10);
        if (!end || *end != '\0') return false;
        out.push_back(static_cast<int32_t>(v));
        if (c == csv.size()) break;
        pos = c + 1;
    }
    return !out.empty();
}

static void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s --model <path.g4fp4> [options]\n"
        "  --model <path>       Path to .g4fp4 Gemma-4 checkpoint (required)\n"
        "  --assistant <path>   Optional .g4as speculative assistant checkpoint\n"
        "  --tokenizer <path>   Optional tokenizer.json path for GPU JSON grammar\n"
        "  --kv <fp8|bf16>      KV cache precision (default: fp8)\n"
        "  --max-seq <int>      Maximum sequence length (default: 8192)\n"
        "  --mode <str>         Decode mode: nospec|spec|auto (default: auto)\n"
        "  --gamma <int>        Speculative draft length (default: 4)\n"
        "  --temp <float>       Default sampling temperature (default: 0.0)\n"
        "  --grammar <mode>     Default grammar: none|json_object|json_value\n"
        "  --schema-keys <csv>  Optional allowed JSON object keys (comma-separated)\n"
        "  --serve-stdin        Run persistent READY/GEN/T/DONE/QUIT stdin server\n"
        "  --serve-batch        Run multi-slot ADD/TOK/DONE/CANCEL batch stdin server\n"
        "  --max-slots <int>    Concurrent active batch slots 1..16 for --serve-batch (default: 2)\n"
        "  --max-parked-slots <int> Optional parked slots 0..48 for --serve-batch (default: 0, env ZAKO_MAX_PARKED_SLOTS)\n"
        "  --prompt-ids <csv>   One-shot prompt token IDs (non-serve mode)\n"
        "  --max-new <int>      One-shot max generated tokens (default: 64)\n",
        prog);
}

} // namespace gemma4

int main(int argc, char** argv) {
    std::string model_path;
    std::string assistant_path;
    std::string tokenizer_arg;
    std::string kv_mode      = "fp8";
    std::string lm_head_mode = "q4";
    std::string default_mode = "auto";
    std::string prompt_csv;
    int         max_seq      = 8192;
    int         max_new      = 64;
    int         gamma        = 4;
    int         max_slots    = 1;
    bool        max_slots_set = false;
    int         max_parked_slots = 0;
    bool        max_parked_set = false;
    gemma4::Gemma4Engine::SamplingParams default_sp{};
    bool        serve_stdin  = false;
    bool        serve_batch  = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (a == "--assistant" && i + 1 < argc) {
            assistant_path = argv[++i];
        } else if (a == "--kv" && i + 1 < argc) {
            kv_mode = argv[++i];
        } else if (a == "--lm-head" && i + 1 < argc) {
            lm_head_mode = argv[++i];
        } else if (a == "--max-seq" && i + 1 < argc) {
            max_seq = std::atoi(argv[++i]);
        } else if (a == "--mode" && i + 1 < argc) {
            default_mode = argv[++i];
        } else if (a == "--gamma" && i + 1 < argc) {
            gamma = std::atoi(argv[++i]);
        } else if (a == "--temp" && i + 1 < argc) {
            default_sp.temp = std::strtof(argv[++i], nullptr);
        } else if (a == "--top-p" && i + 1 < argc) {
            default_sp.top_p = std::strtof(argv[++i], nullptr);
        } else if (a == "--top-k" && i + 1 < argc) {
            default_sp.top_k = std::atoi(argv[++i]);
        } else if (a == "--min-p" && i + 1 < argc) {
            default_sp.min_p = std::strtof(argv[++i], nullptr);
        } else if (a == "--pres" && i + 1 < argc) {
            default_sp.pres = std::strtof(argv[++i], nullptr);
        } else if (a == "--freq" && i + 1 < argc) {
            default_sp.freq = std::strtof(argv[++i], nullptr);
        } else if (a == "--rep" && i + 1 < argc) {
            default_sp.rep = std::strtof(argv[++i], nullptr);
        } else if (a == "--seed" && i + 1 < argc) {
            default_sp.seed = std::strtoull(argv[++i], nullptr, 10);
        } else if (a == "--tokenizer" && i + 1 < argc) {
            tokenizer_arg = argv[++i];
        } else if (a == "--grammar" && i + 1 < argc) {
            default_sp.grammar_mode = gemma4::Gemma4Engine::parse_grammar_mode_str(argv[++i]);
        } else if (a == "--schema-keys" && i + 1 < argc) {
            gemma4::Gemma4Engine::parse_csv_strings(argv[++i], default_sp.schema_keys);
        } else if (a == "--serve-stdin") {
            serve_stdin = true;
        } else if (a == "--serve-batch") {
            serve_batch = true;
        } else if (a == "--max-slots" && i + 1 < argc) {
            max_slots = std::atoi(argv[++i]);
            max_slots_set = true;
        } else if (a == "--max-parked-slots" && i + 1 < argc) {
            max_parked_slots = std::atoi(argv[++i]);
            max_parked_set = true;
        } else if (a == "--prompt-ids" && i + 1 < argc) {
            prompt_csv = argv[++i];
        } else if (a == "--max-new" && i + 1 < argc) {
            max_new = std::atoi(argv[++i]);
        } else if (a == "--help" || a == "-h") {
            gemma4::print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "[zako-gemma4] Unknown argument: %s\n", a.c_str());
            gemma4::print_usage(argv[0]);
            return 1;
        }
    }

    if (model_path.empty()) {
        gemma4::print_usage(argv[0]);
        return 1;
    }

    if (kv_mode != "fp8" && kv_mode != "bf16" && kv_mode != "fp16") {
        std::fprintf(stderr, "[zako-gemma4] Unsupported --kv mode: %s (expected fp8 or bf16)\n", kv_mode.c_str());
        return 1;
    }
    if (lm_head_mode != "q4" && lm_head_mode != "bf16") {
        std::fprintf(stderr, "[zako-gemma4] Unsupported --lm-head mode: %s (expected q4 or bf16)\n", lm_head_mode.c_str());
        return 1;
    }
    bool use_fp8_kv = (kv_mode == "fp8");
    bool use_q4_lmhead = (lm_head_mode == "q4");
    if (serve_batch && !max_slots_set) {
        max_slots = 2;
    }
    if (!max_parked_set) {
        if (const char* env_p = std::getenv("ZAKO_MAX_PARKED_SLOTS")) {
            max_parked_slots = std::atoi(env_p);
        }
    }
    max_slots = std::max(1, std::min(max_slots, zako_kv::ParkedSlotScheduler::kMaxActiveSlots));
    max_parked_slots = std::max(0, std::min(max_parked_slots, zako_kv::ParkedSlotScheduler::kMaxParkedSlots));

    gemma4::Gemma4Engine engine;
    if (!tokenizer_arg.empty()) {
        engine.tokenizer_path = tokenizer_arg;
    }
    if (!engine.load(model_path, assistant_path, max_seq, use_fp8_kv, use_q4_lmhead, max_slots, max_parked_slots)) {
        return 1;
    }

    if (serve_batch) {
        return engine.run_serve_batch(default_sp);
    }

    if (serve_stdin) {
        std::printf("READY\n");
        std::fflush(stdout);

        std::string line;
        while (std::getline(std::cin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
                line.pop_back();
            }
            if (line.empty()) continue;
            if (line == "QUIT") break;
            if (line.rfind("PING", 0) == 0) {
                std::string payload = (line.size() > 5) ? line.substr(5) : "";
                if (payload.empty()) std::printf("PONG\n");
                else                 std::printf("PONG %s\n", payload.c_str());
                std::fflush(stdout);
                continue;
            }

            std::istringstream iss(line);
            std::string cmd, req_mode, stops_csv, ids_csv;
            int req_max_new = 0;
            if (!(iss >> cmd >> req_mode >> req_max_new >> stops_csv >> ids_csv) || cmd != "GEN") {
                std::printf("ERR bad_request\n");
                std::fflush(stdout);
                continue;
            }

            gemma4::Gemma4Engine::SamplingParams req_sp = default_sp;
            std::string kv_tok;
            while (iss >> kv_tok) {
                size_t eq = kv_tok.find('=');
                if (eq == std::string::npos) continue;
                std::string k = kv_tok.substr(0, eq);
                std::string v = kv_tok.substr(eq + 1);
                if (k == "temp" || k == "temperature") req_sp.temp = std::strtof(v.c_str(), nullptr);
                else if (k == "top_p") req_sp.top_p = std::strtof(v.c_str(), nullptr);
                else if (k == "top_k") req_sp.top_k = std::atoi(v.c_str());
                else if (k == "min_p") req_sp.min_p = std::strtof(v.c_str(), nullptr);
                else if (k == "pres" || k == "presence_penalty") req_sp.pres = std::strtof(v.c_str(), nullptr);
                else if (k == "freq" || k == "frequency_penalty") req_sp.freq = std::strtof(v.c_str(), nullptr);
                else if (k == "rep" || k == "repetition_penalty") req_sp.rep = std::strtof(v.c_str(), nullptr);
                else if (k == "seed") req_sp.seed = std::strtoull(v.c_str(), nullptr, 10);
                else if (k == "grammar") req_sp.grammar_mode = gemma4::Gemma4Engine::parse_grammar_mode_str(v);
                else if (k == "schema_keys") gemma4::Gemma4Engine::parse_csv_strings(v, req_sp.schema_keys);
            }

            std::vector<int32_t> pids;
            if (!gemma4::parse_i32_csv(ids_csv, pids)) {
                std::printf("ERR invalid_prompt_ids\n");
                std::fflush(stdout);
                continue;
            }

            std::unordered_set<int32_t> stops;
            if (stops_csv == "-" || stops_csv == "default") {
                stops.insert(engine.cfg.eos_token_id);
                stops.insert(engine.cfg.eot_token_id);
            } else {
                std::vector<int32_t> sv;
                if (gemma4::parse_i32_csv(stops_csv, sv)) {
                    for (int32_t s : sv) stops.insert(s);
                }
            }

            std::string active_mode = (req_mode == "auto" || req_mode == "-" || req_mode.empty())
                ? default_mode
                : req_mode;
            auto st = engine.generate(pids, req_max_new, stops, req_sp, true, active_mode, gamma);
            std::fprintf(stderr, "[zako-gemma4] GEN mode=%s n=%d cached=%d pf=%.2f dec=%.2f acc=%.3f avg_accept=%.2f\n",
                         active_mode.c_str(), st.generated, st.cached_tokens, st.pf_tps, st.dec_tps, st.acc, st.avg_accept);
            std::printf("DONE %d %.2f %.2f %.3f cached_tokens=%d%s\n",
                        st.generated, st.pf_tps, st.dec_tps, st.acc,
                        st.cached_tokens, st.cancelled ? " cancelled=1" : "");
            std::fflush(stdout);
        }
        return 0;
    }

    // One-shot CLI mode
    std::vector<int32_t> pids;
    if (!prompt_csv.empty()) {
        if (!gemma4::parse_i32_csv(prompt_csv, pids)) {
            std::fprintf(stderr, "[zako-gemma4] Invalid --prompt-ids\n");
            return 1;
        }
    } else {
        pids = {engine.cfg.bos_token_id};
    }

    std::unordered_set<int32_t> stops = {engine.cfg.eos_token_id, engine.cfg.eot_token_id};
    auto st = engine.generate(pids, max_new, stops, default_sp, false, default_mode, gamma);
    std::fprintf(stderr, "[zako-gemma4] DONE n=%d pf=%.2f tok/s dec=%.2f tok/s acc=%.3f avg_accept=%.2f\n",
                 st.generated, st.pf_tps, st.dec_tps, st.acc, st.avg_accept);
    return 0;
}
