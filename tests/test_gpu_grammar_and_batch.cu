// CUDA unit & integration tests for GPU-side constrained Top-64,
// JsonGrammarMask, GpuGrammarMaskBuffer, serve_protocol grammar parsing,
// and ContinuousBatchSlots (2-4 slots).

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "gpu_grammar_mask.cuh"
#include "serve_protocol.hpp"

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err__ = (call);                                          \
        if (err__ != cudaSuccess) {                                          \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                 \
                         cudaGetErrorString(err__), __FILE__, __LINE__);     \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

#define CHECK(cond, msg)                                                     \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__); \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

namespace {

// Strict RFC 8259 recursive-descent JSON validator for end-to-end verification
class StrictJsonValidator {
public:
    explicit StrictJsonValidator(const std::string& s) : s_(s), i_(0) {}

    bool parse_root(bool require_object) {
        skip_ws();
        if (require_object && (i_ >= s_.size() || s_[i_] != '{')) return false;
        if (!parse_value()) return false;
        skip_ws();
        return i_ == s_.size();
    }

private:
    void skip_ws() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r')) {
            ++i_;
        }
    }

    bool parse_value() {
        skip_ws();
        if (i_ >= s_.size()) return false;
        char c = s_[i_];
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') return parse_string();
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        if (s_.compare(i_, 4, "true") == 0) { i_ += 4; return true; }
        if (s_.compare(i_, 5, "false") == 0) { i_ += 5; return true; }
        if (s_.compare(i_, 4, "null") == 0) { i_ += 4; return true; }
        return false;
    }

    bool parse_object() {
        if (s_[i_] != '{') return false;
        ++i_;
        skip_ws();
        if (i_ < s_.size() && s_[i_] == '}') { ++i_; return true; }
        while (true) {
            skip_ws();
            if (!parse_string()) return false;
            skip_ws();
            if (i_ >= s_.size() || s_[i_] != ':') return false;
            ++i_;
            if (!parse_value()) return false;
            skip_ws();
            if (i_ >= s_.size()) return false;
            if (s_[i_] == '}') { ++i_; return true; }
            if (s_[i_] == ',') { ++i_; continue; }
            return false;
        }
    }

    bool parse_array() {
        if (s_[i_] != '[') return false;
        ++i_;
        skip_ws();
        if (i_ < s_.size() && s_[i_] == ']') { ++i_; return true; }
        while (true) {
            if (!parse_value()) return false;
            skip_ws();
            if (i_ >= s_.size()) return false;
            if (s_[i_] == ']') { ++i_; return true; }
            if (s_[i_] == ',') { ++i_; continue; }
            return false;
        }
    }

    bool parse_string() {
        if (i_ >= s_.size() || s_[i_] != '"') return false;
        ++i_;
        while (i_ < s_.size()) {
            unsigned char c = static_cast<unsigned char>(s_[i_++]);
            if (c == '"') return true;
            if (c < 0x20) return false;
            if (c == '\\') {
                if (i_ >= s_.size()) return false;
                char e = s_[i_++];
                if (e == '"' || e == '\\' || e == '/' || e == 'b' || e == 'f' || e == 'n' || e == 'r' || e == 't') {
                    continue;
                }
                if (e == 'u') {
                    for (int k = 0; k < 4; ++k) {
                        if (i_ >= s_.size()) return false;
                        char h = s_[i_++];
                        bool hex = (h >= '0' && h <= '9') || (h >= 'a' && h <= 'f') || (h >= 'A' && h <= 'F');
                        if (!hex) return false;
                    }
                    continue;
                }
                return false;
            }
        }
        return false;
    }

    bool parse_number() {
        if (i_ < s_.size() && s_[i_] == '-') ++i_;
        if (i_ >= s_.size()) return false;
        if (s_[i_] == '0') {
            ++i_;
        } else if (s_[i_] >= '1' && s_[i_] <= '9') {
            while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') ++i_;
        } else {
            return false;
        }
        if (i_ < s_.size() && s_[i_] == '.') {
            ++i_;
            if (i_ >= s_.size() || s_[i_] < '0' || s_[i_] > '9') return false;
            while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') ++i_;
        }
        if (i_ < s_.size() && (s_[i_] == 'e' || s_[i_] == 'E')) {
            ++i_;
            if (i_ < s_.size() && (s_[i_] == '+' || s_[i_] == '-')) ++i_;
            if (i_ >= s_.size() || s_[i_] < '0' || s_[i_] > '9') return false;
            while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') ++i_;
        }
        return true;
    }

    const std::string& s_;
    size_t i_;
};

void cpu_reference_topk(
    const float* logits,
    const uint32_t* allow_bitmask,
    int vocab_size,
    int K,
    std::vector<float>& ref_vals,
    std::vector<int32_t>& ref_idxs)
{
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(vocab_size);
    for (int i = 0; i < vocab_size; ++i) {
        bool allowed = (allow_bitmask == nullptr) || (((allow_bitmask[i >> 5] >> (i & 31)) & 1u) != 0u);
        if (allowed) {
            cand.emplace_back(logits[i], i);
        }
    }
    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    ref_vals.assign(K, -INFINITY);
    ref_idxs.assign(K, -1);
    int n = std::min(K, static_cast<int>(cand.size()));
    for (int k = 0; k < n; ++k) {
        ref_vals[k] = cand[k].first;
        ref_idxs[k] = cand[k].second;
    }
}

void test_gpu_topk64_constrained_262k() {
    std::printf("[1/4] Testing topk64_constrained on 262,144 vocab (unconstrained, dense, sparse=5, batched B=4)...\n");
    constexpr int V = 262144;
    constexpr int K = 64;
    constexpr int B = 4;
    constexpr int mask_words = (V + 31) / 32;

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-25.0f, 25.0f);

    std::vector<float> h_logits(static_cast<size_t>(B) * V);
    for (float& x : h_logits) x = dist(rng);
    // Inject deliberate ties to test tie-breaking by smaller token id
    h_logits[100] = 30.0f;
    h_logits[50000] = 30.0f;
    h_logits[200000] = 30.0f;

    float* d_logits = nullptr;
    float* d_stage1_vals = nullptr;
    int32_t* d_stage1_idxs = nullptr;
    float* d_out_vals = nullptr;
    int32_t* d_out_idxs = nullptr;

    CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_stage1_vals, static_cast<size_t>(B) * zako_grammar::kConstrainedTopKBlocks * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_stage1_idxs, static_cast<size_t>(B) * zako_grammar::kConstrainedTopKBlocks * K * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_vals, static_cast<size_t>(B) * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_idxs, static_cast<size_t>(B) * K * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<float> h_out_vals(static_cast<size_t>(B) * K);
    std::vector<int32_t> h_out_idxs(static_cast<size_t>(B) * K);

    // Case A: Unconstrained (allow_bitmask == nullptr), B=1
    CUDA_CHECK(zako_grammar::launch_topk64_constrained(
        d_logits, nullptr, d_stage1_vals, d_stage1_idxs, d_out_vals, d_out_idxs, V, K, 1));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out_vals.data(), d_out_vals, K * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_idxs.data(), d_out_idxs, K * sizeof(int32_t), cudaMemcpyDeviceToHost));

    std::vector<float> ref_vals;
    std::vector<int32_t> ref_idxs;
    cpu_reference_topk(h_logits.data(), nullptr, V, K, ref_vals, ref_idxs);
    for (int k = 0; k < K; ++k) {
        CHECK(h_out_idxs[k] == ref_idxs[k], "unconstrained topk idx mismatch");
        CHECK(h_out_vals[k] == ref_vals[k], "unconstrained topk val mismatch");
    }

    // Case B: Batched B=4 with 4 distinct masks:
    //   row 0: ~50% random mask
    //   row 1: sparse mask with ONLY 5 tokens allowed
    //   row 2: sparse mask with ONLY 1 token allowed (very negative logit -24.5)
    //   row 3: ~10% random mask
    zako_grammar::GpuGrammarMaskBuffer mask_buf;
    CUDA_CHECK(mask_buf.allocate(V, B));

    // Row 0: ~50% random
    for (int w = 0; w < mask_words; ++w) {
        mask_buf.host_ptr(0)[w] = rng();
    }
    // Row 1: exact 5 tokens allowed across the 262K range
    std::memset(mask_buf.host_ptr(1), 0, mask_buf.slot_bytes());
    const int sparse5[5] = {7, 4096, 65537, 131071, 262140};
    for (int tid : sparse5) {
        mask_buf.host_ptr(1)[tid >> 5] |= (1u << (tid & 31));
    }
    // Row 2: single allowed token with negative logit
    std::memset(mask_buf.host_ptr(2), 0, mask_buf.slot_bytes());
    const int single_tid = 199999;
    h_logits[2 * V + single_tid] = -24.75f;
    CUDA_CHECK(cudaMemcpy(d_logits + 2 * V + single_tid, &h_logits[2 * V + single_tid], sizeof(float), cudaMemcpyHostToDevice));
    mask_buf.host_ptr(2)[single_tid >> 5] |= (1u << (single_tid & 31));

    // Row 3: ~10% random
    for (int w = 0; w < mask_words; ++w) {
        mask_buf.host_ptr(3)[w] = rng() & rng() & rng();
    }

    CUDA_CHECK(mask_buf.upload_all_async(B));
    CUDA_CHECK(zako_grammar::launch_topk64_constrained(
        d_logits, mask_buf.device_ptr(0), d_stage1_vals, d_stage1_idxs, d_out_vals, d_out_idxs, V, K, B));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out_vals.data(), d_out_vals, static_cast<size_t>(B) * K * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_idxs.data(), d_out_idxs, static_cast<size_t>(B) * K * sizeof(int32_t), cudaMemcpyDeviceToHost));

    for (int b = 0; b < B; ++b) {
        cpu_reference_topk(h_logits.data() + static_cast<size_t>(b) * V, mask_buf.host_ptr(b), V, K, ref_vals, ref_idxs);
        for (int k = 0; k < K; ++k) {
            CHECK(h_out_idxs[b * K + k] == ref_idxs[k], "batched constrained topk idx mismatch");
            if (ref_idxs[k] == -1) {
                CHECK(std::isinf(h_out_vals[b * K + k]) && h_out_vals[b * K + k] < 0.0f, "masked tail must be -INF");
            } else {
                CHECK(h_out_vals[b * K + k] == ref_vals[k], "batched constrained topk val mismatch");
            }
        }
    }
    // Verify row 1 has exactly 5 valid outputs and 59 sentinel -1 outputs
    for (int k = 0; k < 5; ++k) CHECK(h_out_idxs[1 * K + k] >= 0, "sparse5 top-5 must be valid");
    for (int k = 5; k < K; ++k) CHECK(h_out_idxs[1 * K + k] == -1, "sparse5 tail must be -1");

    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_stage1_vals));
    CUDA_CHECK(cudaFree(d_stage1_idxs));
    CUDA_CHECK(cudaFree(d_out_vals));
    CUDA_CHECK(cudaFree(d_out_idxs));
    std::printf("  PASS: topk64_constrained 100%% exact match vs CPU reference on 262,144 vocab!\n");
}

void test_json_grammar_with_gpu_topk64() {
    std::printf("[2/4] Testing JsonGrammarMask + GPU topk64_constrained end-to-end JSON generation...\n");

    // Build a rich subword vocab with multi-char JSON tokens + adversarial non-JSON junk tokens
    std::vector<std::string> vocab = {
        "<eos>",       // 0 (EOS)
        "{",           // 1
        "}",           // 2
        "[",           // 3
        "]",           // 4
        ":",           // 5
        ": ",          // 6
        ",",           // 7
        ", ",          // 8
        "\"",          // 9
        "{\"",         // 10
        "\": ",        // 11
        "\", \"",      // 12
        "true",        // 13
        "false",       // 14
        "null",        // 15
        "0",           // 16
        "42",          // 17
        "-3.14",       // 18
        "1e5",         // 19
        "name",        // 20
        "age",         // 21
        "active",      // 22
        "items",       // 23
        "hello",       // 24
        " world",      // 25
        "\\n",         // 26
        "\\u0041",     // 27
        " ",           // 28
        "\n",          // 29
        // Adversarial / invalid tokens that must NEVER produce invalid JSON:
        "INVALID_BARE", // 30
        "{{",           // 31
        ":}",           // 32
        "01",           // 33 (leading zero invalid in JSON)
        "1.",           // 34
        "\\x",          // 35 (invalid escape)
        "\"unclosed\n", // 36 (raw newline inside string)
        "tru",          // 37
        "e",            // 38
    };
    const int V = static_cast<int>(vocab.size());
    const int K = 16;
    const int eos_id = 0;

    zako_grammar::JsonGrammarMask grammar;
    grammar.init(vocab, {eos_id});
    grammar.set_max_depth(3);

    zako_grammar::GpuGrammarMaskBuffer mask_buf;
    CUDA_CHECK(mask_buf.allocate(V, 1));

    float* d_logits = nullptr;
    float* d_stage1_vals = nullptr;
    int32_t* d_stage1_idxs = nullptr;
    float* d_out_vals = nullptr;
    int32_t* d_out_idxs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits, V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_stage1_vals, zako_grammar::kConstrainedTopKBlocks * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_stage1_idxs, zako_grammar::kConstrainedTopKBlocks * K * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_vals, K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_idxs, K * sizeof(int32_t)));

    // Run 20 trials: greedy + randomized sampling with adversarial high logits on invalid tokens
    for (int trial = 0; trial < 20; ++trial) {
        std::mt19937 rng(1000 + trial);
        std::uniform_real_distribution<float> dist(-5.0f, 5.0f);

        const bool use_key_schema = (trial >= 10);
        if (use_key_schema) {
            grammar.reset(zako_grammar::GrammarMode::JSON_OBJECT, {"name", "age"});
        } else {
            grammar.reset(zako_grammar::GrammarMode::JSON_OBJECT);
        }

        std::string generated;
        bool hit_eos = false;
        for (int step = 0; step < 64; ++step) {
            int allowed = grammar.build_bitmask(mask_buf.host_ptr(0));
            CHECK(allowed > 0, "grammar deadlocked with 0 allowed tokens");
            CUDA_CHECK(mask_buf.upload_async(0));

            std::vector<float> h_logits(V);
            for (int i = 0; i < V; ++i) h_logits[i] = dist(rng);
            // Deliberately give adversarial invalid tokens huge logits (+100.0)
            h_logits[30] = 100.0f;
            h_logits[31] = 99.0f;
            h_logits[32] = 98.0f;
            h_logits[33] = 97.0f;
            h_logits[35] = 96.0f;
            h_logits[36] = 95.0f;
            // After 16 steps, bias closing/minimal-completion tokens above adversarial string-body tokens (+100)
            if (step > 16) {
                h_logits[0]  = 130.0f; // <eos>
                h_logits[9]  = 129.0f; // " (close open string before })
                h_logits[2]  = 128.0f; // }
                h_logits[4]  = 128.0f; // ]
                h_logits[5]  = 125.0f; // :
                h_logits[13] = 124.0f; // true
                h_logits[20] = 124.0f; // name
                h_logits[38] = 124.0f; // e (finish 'tru' -> 'true')
                h_logits[16] = 123.0f; // 0 (finish '1.' -> '1.0')
                h_logits[1]  = 122.0f; // { (leave OBJECT_START if stuck on whitespace)
            }

            CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), V * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(zako_grammar::launch_topk64_constrained(
                d_logits, mask_buf.device_ptr(0), d_stage1_vals, d_stage1_idxs, d_out_vals, d_out_idxs, V, K, 1));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<int32_t> top_idxs(K);
            CUDA_CHECK(cudaMemcpy(top_idxs.data(), d_out_idxs, K * sizeof(int32_t), cudaMemcpyDeviceToHost));

            int32_t chosen = -1;
            if (trial % 2 == 0 || step > 16) {
                // Greedy pick (or deterministic close-out after step 16)
                chosen = top_idxs[0];
            } else {
                // Random pick among valid top-4 candidates
                std::vector<int32_t> valid;
                for (int k = 0; k < 4 && k < K; ++k) {
                    if (top_idxs[k] >= 0) valid.push_back(top_idxs[k]);
                }
                CHECK(!valid.empty(), "GPU topk64 returned no valid token");
                chosen = valid[rng() % valid.size()];
            }
            CHECK(chosen >= 0 && chosen < V, "chosen token out of range");
            CHECK(grammar.advance(chosen), "grammar rejected GPU-masked token");
            if (chosen == eos_id) {
                hit_eos = true;
                break;
            }
            generated += vocab[static_cast<size_t>(chosen)];
            if (grammar.is_done()) break;
        }
        if (!(grammar.is_done() || hit_eos)) {
            std::fprintf(stderr, "NOT DONE on trial %d (state=%d depth=%d): %s\n",
                         trial, static_cast<int>(grammar.state()), grammar.depth(), generated.c_str());
            std::exit(1);
        }
        StrictJsonValidator validator(generated);
        if (!validator.parse_root(true)) {
            std::fprintf(stderr, "INVALID JSON generated on trial %d: %s\n", trial, generated.c_str());
            std::exit(1);
        }
        if (use_key_schema) {
            CHECK(generated.find("\"active\"") == std::string::npos, "disallowed key 'active' appeared");
            CHECK(generated.find("\"items\"") == std::string::npos, "disallowed key 'items' appeared");
        }
    }

    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_stage1_vals));
    CUDA_CHECK(cudaFree(d_stage1_idxs));
    CUDA_CHECK(cudaFree(d_out_vals));
    CUDA_CHECK(cudaFree(d_out_idxs));
    std::printf("  PASS: 20/20 GPU-constrained JSON generations 100%% valid RFC 8259 JSON (incl. schema key filtering)!\n");
}

void test_serve_protocol_grammar() {
    std::printf("[3/4] Testing serve_protocol.hpp grammar_mode & schema_keys parsing...\n");
    bw_contract::ServeRequest req;
    auto err = bw_contract::parse_serve_stdin_line(
        "GEN hybrid 64 1,106 10,20,30 temp=0.7 grammar=json_object schema_keys=name,age", req);
    CHECK(err == bw_contract::ServeParseError::OK, "valid grammar line failed to parse");
    CHECK(req.sampling.grammar_mode == "json_object", "grammar_mode should be json_object");
    CHECK(req.sampling.schema_keys.size() == 2 && req.sampling.schema_keys[0] == "name" && req.sampling.schema_keys[1] == "age",
          "schema_keys mismatch");

    // Backwards-compatibility: omitted grammar defaults to "none"
    err = bw_contract::parse_serve_stdin_line("GEN nospec 32 - 1,2,3", req);
    CHECK(err == bw_contract::ServeParseError::OK, "legacy GEN line failed to parse");
    CHECK(req.sampling.grammar_mode == "none", "default grammar_mode must be none");
    CHECK(req.sampling.schema_keys.empty(), "default schema_keys must be empty");

    // Invalid grammar rejected in strict_kv mode
    err = bw_contract::parse_serve_stdin_line("GEN nospec 32 - 1,2,3 grammar=xml_bogus", req);
    CHECK(err == bw_contract::ServeParseError::INVALID_KV_PARAM, "invalid grammar must be rejected");
    std::printf("  PASS: serve_protocol.hpp grammar parsing & backwards-compatibility verified!\n");
}

void test_continuous_batch_slots() {
    std::printf("[4/4] Testing ContinuousBatchSlots 4-slot admission, step, completion, and reuse...\n");
    std::vector<std::string> vocab = {"<eos>", "{", "\"a\"", ":", "1", "}"};
    zako_grammar::ContinuousBatchSlots batch;
    batch.init(4, 2048, &vocab, nullptr);
    CHECK(batch.max_slots() == 4, "max_slots must be 4");
    CHECK(batch.num_idle() == 4 && batch.num_active() == 0, "initial slots must be idle");

    // Admit 4 concurrent requests
    int s0 = batch.admit("req-0", {10, 11, 12}, 3, {0});
    int s1 = batch.admit("req-1", {20, 21}, 10, {0});
    int s2 = batch.admit("req-2", {30, 31, 32, 33}, 10, {0},
                         bw_contract::ServeSamplingParams{}, zako_grammar::GrammarMode::JSON_OBJECT);
    int s3 = batch.admit("req-3", {40}, 5, {0});
    CHECK(s0 == 0 && s1 == 1 && s2 == 2 && s3 == 3, "expected slots 0..3");
    CHECK(!batch.has_free_slot() && batch.num_active() == 4, "all 4 slots must be active");
    CHECK(batch.admit("req-overflow", {50}, 5, {0}) == -1, "5th admit must return -1");

    // Verify independent KV slot offsets
    CHECK(batch.slot(0).kv_slot_offset == 0, "slot 0 kv offset");
    CHECK(batch.slot(1).kv_slot_offset == 2048, "slot 1 kv offset");
    CHECK(batch.slot(2).kv_slot_offset == 4096, "slot 2 kv offset");
    CHECK(batch.slot(3).kv_slot_offset == 6144, "slot 3 kv offset");

    // Transition all to DECODE
    for (int i = 0; i < 4; ++i) {
        CHECK(batch.mark_prefill_done(i, i), "mark_prefill_done failed");
    }
    CHECK(batch.decode_slot_ids().size() == 4, "all 4 slots in DECODE");

    // Step slot 1 -> hits EOS stop token immediately
    CHECK(batch.step_token(s1, 0) == true, "slot 1 should finish on stop token");
    CHECK(batch.slot(s1).finish_reason == "stop", "slot 1 finish_reason=stop");
    batch.release(s1);
    CHECK(batch.num_idle() == 1 && batch.num_active() == 3, "slot 1 released");

    // Reuse freed slot 1 for req-4!
    int s4 = batch.admit("req-4", {99, 100}, 4, {0});
    CHECK(s4 == 1, "new request must reuse freed slot 1");
    CHECK(batch.mark_prefill_done(s4, 1), "slot 4 prefill done");
    CHECK(batch.slot(s4).cached_prefix_len == 1, "cached prefix tracked");

    // Step slot 0 to max_new_tokens=3 -> finishes with length
    CHECK(!batch.step_token(s0, 1), "slot 0 step 1");
    CHECK(!batch.step_token(s0, 2), "slot 0 step 2");
    CHECK(batch.step_token(s0, 3) == true, "slot 0 step 3 finish");
    CHECK(batch.slot(s0).finish_reason == "length", "slot 0 finish_reason=length");

    // Step slot 2 through valid JSON {"a":1} -> finishes with grammar_done
    CHECK(!batch.step_token(s2, 1), "slot 2 step {");
    CHECK(!batch.step_token(s2, 2), "slot 2 step \"a\"");
    CHECK(!batch.step_token(s2, 3), "slot 2 step :");
    CHECK(!batch.step_token(s2, 4), "slot 2 step 1");
    CHECK(batch.step_token(s2, 5) == true, "slot 2 step } finish");
    CHECK(batch.slot(s2).finish_reason == "grammar_done", "slot 2 finish_reason=grammar_done");

    // Cancel slot 3 and release all
    batch.cancel(s3);
    CHECK(batch.slot(s3).finish_reason == "cancelled", "slot 3 cancelled");
    for (int i = 0; i < 4; ++i) batch.release(i);
    CHECK(batch.num_idle() == 4 && batch.num_active() == 0, "all slots back to IDLE");
    std::printf("  PASS: ContinuousBatchSlots 4-slot lifecycle & reuse verified!\n");
}

} // namespace

int main() {
    test_gpu_topk64_constrained_262k();
    test_json_grammar_with_gpu_topk64();
    test_serve_protocol_grammar();
    test_continuous_batch_slots();
    std::printf("ALL GPU GRAMMAR + CONTINUOUS BATCH TESTS PASSED!\n");
    return 0;
}
