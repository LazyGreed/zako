#include <cstdarg>
// qwen4_fast_iq: Multi-Arch C++17 + CUDA Engine for Qwen4-35B-A3B GSQ-RCO / GGUF
// Targets Ampere (sm_86 RTX 3090 24GB), Ada (sm_89 RTX 4070 12GB / 4090 24GB), and Blackwell (sm_120 RTX 5090 32GB).
//
// Build (multi-arch fatbin):
//   nvcc -O3 -std=c++17 --use_fast_math \
//     -gencode arch=compute_86,code=sm_86 \
//     -gencode arch=compute_89,code=sm_89 \
//     -gencode arch=compute_120,code=sm_120 \
//     csrc/engine_iq.cu -lcublas -o qwen4_fast_iq

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
#include <cuda_fp8.h>
#endif
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cstdio>
#include <csignal>
#include <fcntl.h>
#include <malloc.h>
#include <unistd.h>
#include <poll.h>
#include <cstdlib>
#include "../include/zako_ipc_uds.hpp"
#include "../include/zako_think_guard.hpp"
#include "qwen_batch_ipc.hpp"
#include "../include/zako_logprobs.cuh"
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <array>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <random>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <thread>
#include <future>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <atomic>
#ifdef _WIN32
#define fseeko _fseeki64
#define ftello _ftelli64
#endif
#ifdef __linux__
#include <sys/syscall.h>
#include <sys/mman.h>
#include <linux/io_uring.h>
static inline int zako_io_uring_setup(unsigned entries, struct io_uring_params* p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}
static inline int zako_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
    return (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, nullptr, 0);
}
#endif

#include "model_format_iq.hpp"
#include "kernels_iq_sm86.cuh"
#include "cpu_cold_moe.hpp"
#include "../include/kv_page_pool.hpp"
#include "../include/radix_kv_tree.hpp"
#include "../include/adaptive_spec_controller.hpp"
#include "../include/verify_override.hpp"
#include "lamq_rtr_common.hpp"
#include "cpu_cold_lamq.hpp"
#include "kernels_lamq_sm86.cuh"

#include "engine_contracts.hpp"
#include "interactive_prefill.hpp"
#include "../include/expert_residency.hpp"

using namespace q4iq;

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while(0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "CUBLAS ERROR %s:%d: status=%d\n", __FILE__, __LINE__, (int)_s); \
        std::exit(1); \
    } \
} while(0)


// Submodule headers (single-responsibility components of Qwen4IQEngine)
#include "engine_iq_model_io.cuh"
#include "engine_iq_state.cuh"
#include "engine_iq_init.cuh"
#include "engine_iq_kv_cache.cuh"
#include "engine_iq_cpu_nvme.cuh"
#include "engine_iq_matmul_graphs.cuh"
#include "engine_iq_forward.cuh"
#include "engine_iq_rebalance.cuh"
#include "engine_iq_sampling.cuh"
#include "engine_iq_decode.cuh"

static bool can_use_dflash_tree_slot(
    const Qwen4IQEngine& eng,
    const Qwen4IQEngine::SamplingParams& sp,
    bool in_think,
    int vt
) {
    if (!eng.has_dflash || !eng.w_lm_head.is_s8tc) return false;
    if (vt < 2 || vt > q4iq::DF_TREE_MAX_N) return false;
    // GPU tree verifier applies exact (temp, top_k, top_p, min_p); fall back to linear path if penalties are active.
    if (sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f) return false;
    if (sp.repetition_penalty != 1.0f && sp.repetition_penalty > 0.0f) return false;
    const float eff_temp = sp.effective_temperature(in_think);
    // Auto-gate tree verification to T > 0 (sampling) unless ZAKO_DFLASH_TREE_FORCE_GREEDY=1.
    // Keeps T = 0 greedy requests on the exact linear path (0% regression, exact char parity).
    if (!eng.df_tree_force_greedy && eff_temp <= 0.0f) return false;
    if (eff_temp > 0.0f && !Qwen4IQEngine::can_use_gpu_top32(true, eng.w_lm_head.is_s8tc, sp)) {
        return false;
    }
    return true;
}

static int forward_slot_dflash_tree_step(
    Qwen4IQEngine& eng,
    int slot, int pos, int64_t anchor, int max_acc,
    const std::vector<int64_t>& stops,
    const Qwen4IQEngine::SamplingParams& sp,
    uint64_t& tree_rng_state,
    std::unordered_map<int64_t, int>& gen_counts,
    std::unordered_set<int64_t>& recent_set,
    bool& in_think, int& think_tokens_generated,
    int64_t* h_out_toks
) {
    if (!eng.has_dflash || max_acc <= 0) return 0;
    const int vt = eng.df_verify_T;
    if (vt < 2 || vt > q4iq::DF_TREE_MAX_N) return 0;
    if (eng.d_kv_page_table != nullptr) {
        if (!eng.ensure_slot_kv_pages(slot, pos + vt)) return 0;
        const int pg0 = pos / Qwen4IQEngine::KV_PAGE_TOKENS;
        const int pg1 = (pos + vt - 1) / Qwen4IQEngine::KV_PAGE_TOKENS;
        for (int pg = pg0; pg <= pg1; ++pg) {
            if (!eng.prepare_slot_kv_write_page(slot, pg)) return 0;
        }
        eng.cur_paged_slot = slot;
    }
    eng.ensure_dflash_tree_buffers();

    int lane = (slot >= 0 && slot < eng.max_slots) ? slot : eng.slot_scheduler.compute_lane(slot);
    if (lane < 0 || lane >= eng.max_slots) lane = 0;
    eng.bind_slot(slot);
    eng.ensure_slot_gdn_fp32(lane);
    eng.h_io->in.pos = pos;
    eng.h_io->in.df_ctx_len = eng.slot_df_ctx_len[lane];
    eng.h_io->in.anchor = anchor;
    eng.h_tree_slot_base_pos[0] = pos;
    eng.h_tree_slot_kv_base[0]  = eng.cur_kv_base;
    eng.h_tree_rng[0]           = tree_rng_state;
    CUDA_CHECK(cudaMemcpyAsync(eng.d_step_in, &eng.h_io->in, sizeof(eng.h_io->in), cudaMemcpyHostToDevice, eng.stream));
    CUDA_CHECK(cudaMemcpyAsync(eng.d_tree_slot_base_pos, eng.h_tree_slot_base_pos, sizeof(int32_t), cudaMemcpyHostToDevice, eng.stream));
    CUDA_CHECK(cudaMemcpyAsync(eng.d_tree_slot_kv_base,  eng.h_tree_slot_kv_base,  sizeof(int32_t), cudaMemcpyHostToDevice, eng.stream));
    CUDA_CHECK(cudaMemcpyAsync(eng.d_tree_rng,           eng.h_tree_rng,           sizeof(uint64_t), cudaMemcpyHostToDevice, eng.stream));
    if (eng.embed_on_demand) eng.cpu_df_embed_anchor_to_device(anchor);

    // 1. Draft + build iso-budget branching tree directly on GPU (no redundant greedy selector!)
    cudaGraphExec_t g_df = eng.ensure_df_draft_graph(lane, /*tree_mode=*/true, vt);
    if (g_df) CUDA_CHECK(cudaGraphLaunch(g_df, eng.stream));
    else      eng.dflash2_draft_body(eng.d_df_ctx_len, 0, /*tree_mode=*/true, vt);

    // 2. Target verify pass under tree attention mask / ancestry (T=0 skips top-32 sort!)
    const float eff_temp = sp.effective_temperature(in_think);
    const bool use_topk32 = (eff_temp > 0.0f);
    const bool prev_tree = eng.tree_verify_active;
    eng.tree_verify_active = true;
    eng.forward_target_body(
        vt, /*is_verify=*/true, /*use_sparse=*/false, eng.d_pos, 0,
        /*run_lm_head=*/true, /*is_multi_slot=*/false,
        nullptr, nullptr, nullptr, 0, NUM_LAYERS, /*lm_topk32=*/use_topk32
    );
    eng.tree_verify_active = prev_tree;

    if (!use_topk32) {
        k_i64_to_i32_iq<<<1, 32, 0, eng.stream>>>(eng.d_out_ids, eng.d_tree_argmax_i32, vt);
    }

    q4iq::DFlashTreeVerifyParams vp{};
    vp.temp  = eff_temp;
    vp.top_k = sp.top_k;
    vp.top_p = sp.top_p;
    vp.min_p = sp.min_p;

    q4iq::k_df_tree_verify_lossless_batch_iq<<<1, 32, 0, eng.stream>>>(
        eng.d_tree_plans,
        use_topk32 ? eng.d_lm_top32_v : nullptr,
        use_topk32 ? eng.d_lm_top32_i : nullptr,
        /*slot_params=*/nullptr,
        vp,
        eng.d_tree_rng,
        eng.d_tree_acc_nodes,
        eng.d_tree_acc_toks,
        eng.d_tree_n_acc,
        /*B_slots=*/1,
        /*tree_stride=*/vt,
        /*topk_k=*/32,
        /*out_stride=*/vt,
        !use_topk32 ? eng.d_tree_argmax_i32 : nullptr,
        nullptr
    );
    CUDA_CHECK(cudaMemcpyAsync(eng.h_tree_n_acc,    eng.d_tree_n_acc,    sizeof(int32_t), cudaMemcpyDeviceToHost, eng.stream));
    CUDA_CHECK(cudaMemcpyAsync(eng.h_tree_acc_toks, eng.d_tree_acc_toks, (size_t)vt * sizeof(int64_t), cudaMemcpyDeviceToHost, eng.stream));
    CUDA_CHECK(cudaMemcpyAsync(eng.h_tree_rng,      eng.d_tree_rng,      sizeof(uint64_t), cudaMemcpyDeviceToHost, eng.stream));
    CUDA_CHECK(cudaStreamSynchronize(eng.stream));
    tree_rng_state = eng.h_tree_rng[0];

    const int raw_n_acc = std::clamp((int)eng.h_tree_n_acc[0], 1, std::min(vt, max_acc));
    int n_acc = 0;
    for (int k = 0; k < raw_n_acc; ++k) {
        int64_t tok = eng.h_tree_acc_toks[k];
        const bool forced_end = sp.apply_think_budget(in_think, think_tokens_generated, tok);
        h_out_toks[k] = tok;
        gen_counts[tok]++;
        recent_set.insert(tok);
        n_acc = k + 1;
        bool hit_stop = false;
        for (auto st : stops) {
            if (tok == st) { hit_stop = true; break; }
        }
        if (hit_stop || forced_end) break;
    }
    if (n_acc < 1) n_acc = 1;
    if (n_acc != (int)eng.h_tree_n_acc[0]) {
        eng.h_tree_n_acc[0] = n_acc;
        CUDA_CHECK(cudaMemcpyAsync(eng.d_tree_n_acc, eng.h_tree_n_acc, sizeof(int32_t), cudaMemcpyHostToDevice, eng.stream));
    }

    eng.commit_verify_state_body(n_acc, eng.d_pos, 0, eng.d_tree_acc_nodes, vt);
    eng.slot_gdn_fp32_dirty[lane] = true;
    eng.slot_gdn_bf16_dirty[lane] = false;
    eng.df_ctx_len = pos + n_acc;
    eng.slot_df_ctx_len[lane] = pos + n_acc;
    eng.slot_df_valid[lane] = true;
    eng.cur_kv_base = 0;
    eng.cur_paged_slot = -1;
    return n_acc;
}

// ============================================================================
// CLI Driver
// ============================================================================
static std::vector<int64_t> parse_i64_csv(const std::string& s) {
    std::vector<int64_t> v;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) v.push_back(std::stoll(item));
    }
    return v;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    std::string model_path   = "models/qwen4_iq.q4iq";
    std::string ple_path     = "models/ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf";
    std::string dflash_path  = "";
    std::string cvec_path    = "";
    std::string exp_prof     = "";
    std::string dump_prof    = "";
    std::string dump_df_tr   = "";
    std::string mode         = "both";
    std::string lamq_experts, lamq_meta, router_mode = "sweetspot";
    std::string ids_str      = "151644,872,198,9707,151645,198,151644,77091,198";
    std::string ids_list_str = "";
    std::string ids_file     = "";
    std::string stop_str     = "248046,248044";
    int max_seq = 262144, max_new = 128, kv_mode = -1, vram_res = 256, force_vram = 0, vram_budget = 0, df_vocab = VOCAB_SIZE;
    int df_verify_t_cli = 0;
    Qwen4IQEngine::SamplingParams cli_sp;
    float cvec_scale = 1.0f;
    bool profile_step = false;
    bool no_wy = false;
    bool keep_l0_k = false;
    bool ignore_eos = false;
    bool serve_stdin = false;
    bool serve_batch = false;
    bool ipc_batch = false;
    bool ipc_mux = false;
    std::string ipc_uds_path = "";
    std::string vision_path  = "";
    std::string lora_path    = "";
    float lora_scale         = 1.0f;
    int max_slots = 1;
    int max_parked_slots = 0;
    if (const char* env_ps = std::getenv("ZAKO_MAX_PARKED_SLOTS"); env_ps && env_ps[0] != '\0') {
        max_parked_slots = std::max(0, std::min(48, atoi(env_ps)));
    }
    int bench_batch = 0;
    std::string residency_policy_arg = "";
    bool residency_policy_explicit = false;
    if (const char* env_rp = std::getenv("ZAKO_RESIDENCY_POLICY"); env_rp && env_rp[0] != '\0') {
        residency_policy_arg = env_rp;
        residency_policy_explicit = true;
    }

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if      (a == "--model")           model_path   = next();
        else if (a == "--ple-gguf")        ple_path     = next();
        else if (a == "--dflash")          dflash_path  = next();
        else if (a == "--df-vocab")        df_vocab     = std::stoi(next());
        else if (a == "--df-verify-t")     df_verify_t_cli = std::max(2, std::min(8, std::stoi(next())));
        else if (a == "--cvec")            cvec_path    = next();
        else if (a == "--cvec-scale")      cvec_scale   = std::stof(next());
        else if (a == "--lamq-experts")    lamq_experts = next();
        else if (a == "--lamq-meta")       lamq_meta    = next();
        else if (a == "--router-mode")     router_mode  = next();
        else if (a == "--expert-profile")  exp_prof     = next();
        else if (a == "--dump-expert-profile") dump_prof = next();
        else if (a == "--dump-df-traces")      dump_df_tr = next();
        else if (a == "--profile-step")    profile_step = true;
        else if (a == "--no-wy")           no_wy        = true;
        else if (a == "--serve-stdin")     serve_stdin  = true;
        else if (a == "--serve-batch")     serve_batch  = true;
        else if (a == "--ipc-batch")       ipc_batch = true;
        else if (a == "--ipc-uds")         ipc_uds_path = next();
        else if (a == "--vision")          vision_path  = next();
        else if (a == "--lora")            lora_path    = next();
        else if (a == "--lora-scale")      lora_scale   = std::stof(next());
        else if (a == "--max-slots")       max_slots    = std::max(1, std::min(Qwen4IQEngine::MAX_BATCH_SLOTS, std::stoi(next())));
        else if (a == "--max-parked-slots") max_parked_slots = std::max(0, std::min(48, std::stoi(next())));
        else if (a == "--bench-batch")     bench_batch  = std::max(1, std::min(Qwen4IQEngine::MAX_BATCH_SLOTS, std::stoi(next())));
        else if (a == "--mode")            mode         = next();
        else if (a == "--ids")             ids_str      = next();
        else if (a == "--ids-list")        ids_list_str = next();
        else if (a == "--ids-file" || a == "--prompts-file") ids_file = next();
        else if (a == "--quiet")           { /* accepted for eval_accuracy.py compatibility */ }
        else if (a == "--stop-ids")        stop_str     = next();
        else if (a == "--ignore-eos")      ignore_eos   = true;
        else if (a == "--max-seq")         max_seq      = std::stoi(next());
        else if (a == "--max-new")         max_new      = std::stoi(next());
        else if (a == "--temp" || a == "--temperature") cli_sp.temperature = std::max(0.0f, std::stof(next()));
        else if (a == "--think-temp" || a == "--think-temperature") cli_sp.think_temperature = std::max(0.0f, std::stof(next()));
        else if (a == "--think-budget" || a == "--thinking-token-budget") cli_sp.thinking_token_budget = std::max(0, std::stoi(next()));
        else if (a == "--top-p")           cli_sp.top_p              = std::stof(next());
        else if (a == "--top-k")           cli_sp.top_k              = std::max(0, std::stoi(next()));
        else if (a == "--min-p")           cli_sp.min_p              = std::max(0.0f, std::min(1.0f, std::stof(next())));
        else if (a == "--presence-penalty")   cli_sp.presence_penalty   = std::stof(next());
        else if (a == "--frequency-penalty")  cli_sp.frequency_penalty  = std::stof(next());
        else if (a == "--repetition-penalty") cli_sp.repetition_penalty = std::stof(next());
        else if (a == "--seed")            cli_sp.seed               = std::stoull(next());
        else if (a == "--vram-reserve-mb") vram_res     = std::stoi(next());
        else if (a == "--force-vram-mb")   force_vram   = std::stoi(next());
        else if (a == "--vram-budget" || a == "--vram-target-mib") vram_budget = (int)std::lround(std::stod(next()));
        else if (a == "--residency-policy") { residency_policy_arg = next(); residency_policy_explicit = true; }
        else if (a == "--kv") {
            std::string km = next();
            if      (km == "bf16") kv_mode = 0;
            else if (km == "int8") kv_mode = 1;
            else if (km == "int4") kv_mode = 2;
            else if (km == "fp4" || km == "nvfp4" || km == "e2m1") kv_mode = 3;
            else if (km == "turbo4") kv_mode = 4;
            else if (km == "turbo3") kv_mode = 5;
            else                   kv_mode = -1;
        }
        else if (a == "--keep-l0-k")       keep_l0_k    = true;
    }

    if (ipc_batch) {
        if (ipc_uds_path.empty() || max_slots != 2 || serve_stdin || bench_batch) {
            fprintf(stderr, "--ipc-batch requires --ipc-uds and --max-slots 2\n");
            return 1;
        }
        setenv("BW_PAGED_KV", "0", 1);
        serve_batch = true;
    } else if (!ipc_uds_path.empty() && max_slots > 1 && !serve_stdin && !bench_batch) {
        ipc_mux = true;
        serve_batch = true;
    }
    const bool ipc_any = ipc_batch || ipc_mux;
    int saved_proto_stdout_fd = -1;
    if (serve_stdin || serve_batch) {
        fflush(stdout);
        saved_proto_stdout_fd = dup(STDOUT_FILENO);
        if (saved_proto_stdout_fd >= 0) {
            dup2(STDERR_FILENO, STDOUT_FILENO);
        }
    }
    Qwen4IQEngine eng;
    if (bench_batch > max_slots) max_slots = bench_batch;
    if (serve_batch && max_slots < 2) max_slots = 10;
    eng.max_slots = std::max(1, std::min(Qwen4IQEngine::MAX_BATCH_SLOTS, max_slots));
    eng.max_parked_slots = std::max(0, std::min(48, max_parked_slots));
    eng.total_slots = std::min(64, eng.max_slots + eng.max_parked_slots);
    eng.df_vocab_limit = df_vocab;
    if (df_verify_t_cli >= 2 && df_verify_t_cli <= 8) {
        eng.df_verify_T = df_verify_t_cli;
        eng.df_verify_T_explicit = true;
    }
    eng.disable_wy = no_wy;
    // Auto-discover sibling LAMQ 5.3-bit expert bundle when not explicitly disabled (ZAKO_NO_LAMQ=1)
    if (lamq_meta.empty() && lamq_experts.empty() && !std::getenv("ZAKO_NO_LAMQ")) {
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path mroot = fs::path(model_path).parent_path().parent_path();
        if (!mroot.empty()) {
            fs::path cand_meta = mroot / "LookAtMyQuant-5.3-13.5GB" / "lamq_meta.bin";
            fs::path cand_exp  = mroot / "LookAtMyQuant-5.3-13.5GB" / "lamq_experts.bin";
            if (fs::is_regular_file(cand_meta, ec) && fs::is_regular_file(cand_exp, ec)) {
                lamq_meta = cand_meta.string();
                lamq_experts = cand_exp.string();
                fprintf(stderr, "[zako-core] Auto-discovered LAMQ bundle: %s\n", cand_meta.parent_path().c_str());
            }
        }
    }
    eng.lamq_experts_path = lamq_experts;
    eng.lamq_meta_path    = lamq_meta;
    eng.lamq_router_mode  = router_mode;
    eng.vram_budget_mb    = vram_budget;
    // Auto-discover sibling PLE GGUF next to --model when default --ple-gguf path is absent:
    // scan .gguf headers in the model directory and pick the shard containing per_layer_token_embd.weight.
    if (access(ple_path.c_str(), R_OK) != 0) {
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path mdir = fs::path(model_path).parent_path();
        if (!mdir.empty() && fs::exists(mdir, ec)) {
            std::vector<fs::path> gguf_cands;
            for (const auto& ent : fs::directory_iterator(mdir, ec)) {
                if (!ent.is_regular_file(ec)) continue;
                auto ep = ent.path();
                if (ep.extension() == ".gguf") gguf_cands.push_back(ep);
            }
            std::sort(gguf_cands.begin(), gguf_cands.end());
            std::string matched_ple_gguf;
            std::string largest_gguf;
            uintmax_t best_sz = 0;
            for (const auto& ep : gguf_cands) {
                std::string sp = ep.string();
                if (matched_ple_gguf.empty() && gguf_has_tensor(sp, "per_layer_token_embd.weight")) {
                    matched_ple_gguf = sp;
                }
                uintmax_t sz = fs::file_size(ep, ec);
                if (!ec && sz > best_sz) { best_sz = sz; largest_gguf = sp; }
            }
            std::string chosen = !matched_ple_gguf.empty() ? matched_ple_gguf : largest_gguf;
            if (!chosen.empty()) {
                ple_path = chosen;
                fprintf(stderr, "[zako-core] Auto-discovered PLE GGUF: %s\n", ple_path.c_str());
            }
        }
    }
    if (!lora_path.empty()) {
        if (!eng.shexp_lora.load(lora_path, lora_scale)) {
            fprintf(stderr, "[zako-core] Failed to load --lora %s\n", lora_path.c_str());
            return 1;
        }
    }
    eng.keep_l0_k = keep_l0_k;
    eng.init(model_path, ple_path, dflash_path, cvec_path, exp_prof, max_seq, kv_mode, vram_res, force_vram, cvec_scale);
    bw_contract::ExpertResidencyManager residency_mgr;
    {
        bool policy_ok = true;
        auto req_pol = bw_contract::parse_residency_policy(residency_policy_arg.c_str(), &policy_ok);
        if (residency_policy_explicit && !policy_ok) {
            fprintf(stderr, "[zako-core][residency] Unknown policy '%s'; safely falling back to static\n",
                    residency_policy_arg.c_str());
        }
        bw_contract::GpuProperties gprops{};
        bw_contract::HardwareCapabilityPlan hplan{};
        if (bw_contract::query_cuda_gpu_properties(0, gprops)) {
            hplan = bw_contract::build_hardware_capability_plan(gprops);
        }
        auto rcfg = bw_contract::ResidencyConfig::from_hardware_plan(hplan, req_pol);
        residency_mgr.init(rcfg);
        size_t free_b = 0, total_b = 0;
        uint64_t obs_vram = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b >= free_b) {
            obs_vram = static_cast<uint64_t>(total_b - free_b);
        }
        residency_mgr.sample_external_memory(obs_vram);
        if (residency_mgr.active_policy() == bw_contract::ResidencyPolicy::STATIC_ROUTING_RANKED) {
            if (residency_policy_explicit || residency_mgr.fallback_triggered()) {
                eng.use_dynamic_residency = false;
            }
        }
        if (residency_policy_explicit || std::getenv("ZAKO_RESIDENCY_TELEMETRY")) {
            fprintf(stderr, "[RESIDENCY] %s\n", residency_mgr.to_json().c_str());
        }
    }
    if (!dump_prof.empty() || (eng.use_dynamic_residency && eng.vram_experts < eng.total_experts)) eng.enable_expert_profiler();
    if (!dump_df_tr.empty()) { eng.df_trace_fp = fopen(dump_df_tr.c_str(), "wb"); if (!eng.df_trace_fp) { fprintf(stderr, "Cannot open %s\n", dump_df_tr.c_str()); return 1; } }
    if (!vision_path.empty()) {
        if (!eng.vision_enc.load(vision_path)) {
            fprintf(stderr, "[zako-core] Failed to load --vision %s\n", vision_path.c_str());
            return 1;
        }
        eng.vision_enc.warmup(eng.cublas_h, eng.stream);
    }
    if (profile_step) eng.profile_step_latency();

    auto stop_ids = ignore_eos ? std::vector<int64_t>{} : parse_i64_csv(stop_str);

    if (bench_batch > 0) {
        int B = bench_batch;
        auto base_prompt = parse_i64_csv(ids_str);
        // Distinct prompts per concurrent user (append user-specific token variation)
        std::vector<std::vector<int64_t>> user_prompts(B, base_prompt);
        for (int u = 1; u < B; ++u) user_prompts[u].push_back(220 + u);
        // 1. Verify exact 0-DIFF parity of slot 0 against solo B=1 decode (32 tokens)
        double pf0 = 0.0, dec0 = 0.0;
        eng.bind_slot(0);
        auto solo_out = eng.generate_nospec(user_prompts[0], std::min(32, max_new), stop_ids, pf0, dec0, false);

        // 2. Prefill all B concurrent users into slots 0..B-1
        std::vector<int> slots(B), pos(B);
        std::vector<int64_t> cur_toks(B), next_toks(B);
        std::vector<std::vector<int64_t>> batch_outs(B);
        double total_pf_s = 0.0;
        size_t total_pf_toks = 0;
        for (int u = 0; u < B; ++u) {
            slots[u] = u;
            double pfs = 0.0;
            cur_toks[u] = eng.prefill_slot(u, user_prompts[u], pos[u], pfs);
            total_pf_s += pfs;
            total_pf_toks += user_prompts[u].size();
            batch_outs[u].push_back(cur_toks[u]);
        }

        // 3. Lockstep batched decode for max_new - 1 steps across ALL B concurrent users!
        auto t0 = std::chrono::high_resolution_clock::now();
        int steps = std::max(1, max_new - 1);
        for (int st = 0; st < steps; ++st) {
            eng.forward_batch_decode(B, slots.data(), cur_toks.data(), pos.data(), next_toks.data());
            for (int u = 0; u < B; ++u) {
                pos[u]++;
                cur_toks[u] = next_toks[u];
                batch_outs[u].push_back(cur_toks[u]);
            }
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double dec_s = std::chrono::duration<double>(t1 - t0).count();
        size_t total_dec_toks = (size_t)B * steps;
        double agg_tps = (double)total_dec_toks / dec_s;
        double per_user_tps = agg_tps / (double)B;
        int match_n = 0, cmp_n = std::min((int)solo_out.size(), (int)batch_outs[0].size());
        for (int i = 0; i < cmp_n; ++i) if (solo_out[i] == batch_outs[0][i]) match_n++;
        int eff_ctx_cap = (eng.d_kv_page_table != nullptr) ? eng.max_seq : eng.slot_max_seq;
        printf("BATCH_BENCH B=%d max_slots=%d slot_max_seq=%d paged_kv=%d pf_tps=%.1f agg_dec_tps=%.1f per_user_tps=%.1f step_ms=%.2f parity=%d/%d\n",
               B, eng.max_slots, eff_ctx_cap, (eng.d_kv_page_table != nullptr) ? 1 : 0,
               (double)total_pf_toks / std::max(1e-9, total_pf_s),
               agg_tps, per_user_tps, (dec_s * 1000.0) / steps, match_n, cmp_n);
        fflush(stdout);
        return 0;
    }

    if (!ipc_any && !ipc_uds_path.empty()) {
        std::vector<int64_t> w_ids = {9707, 1879};
        double wp = 0.0, wd = 0.0, wa = 1.0;
        eng.generate_nospec(w_ids, 4, stop_ids, wp, wd, false);
        if (eng.has_dflash) eng.generate_spec(w_ids, 8, stop_ids, true, wp, wd, wa, false);

        // Let writev report a disconnected client through the send result.
        std::signal(SIGPIPE, SIG_IGN);
        zako_ipc::ZkipUdsServer server;
        if (!server.listen_path(ipc_uds_path)) {
            fprintf(stderr, "[zako-core] Failed to bind --ipc-uds %s\n", ipc_uds_path.c_str());
            return 1;
        }
        fprintf(stderr, "[zako-core] ZKIP v1 UDS listening: %s\n", ipc_uds_path.c_str());
        zako_ipc::ZkipUdsClient client;
        if (!server.accept_client(client)) {
            fprintf(stderr, "[zako-core] Failed to accept on --ipc-uds %s\n", ipc_uds_path.c_str());
            return 1;
        }
        const uint32_t caps = eng.has_dflash ? 1u : 0u;
        if (!client.send_ready(0, 1u, static_cast<uint32_t>(eng.max_seq), caps)) {
            return 1;
        }

        zako_ipc::ZkipHeader hdr{};
        std::vector<uint8_t> payload;
        while (client.recv_frame(hdr, payload)) {
            const auto op = static_cast<zako_ipc::Opcode>(hdr.msg_type);
            if (op == zako_ipc::Opcode::QUIT) break;
            if (op == zako_ipc::Opcode::PING) {
                if (!client.send_pong(hdr.req_id, payload.data(), static_cast<uint32_t>(payload.size()))) break;
                continue;
            }
            if (op == zako_ipc::Opcode::CANCEL) continue;
            if (op != zako_ipc::Opcode::ADD) {
                if (!client.send_err(hdr.req_id, 1u, "unsupported_opcode")) break;
                continue;
            }

            zako_ipc::ZkipAddReq areq;
            if (!zako_ipc::decode_add_payload(payload.data(), payload.size(), areq)) {
                if (!client.send_err(hdr.req_id, 2u, "bad_add_payload")) break;
                continue;
            }
            if (areq.prompt_ids.empty()) {
                if (!client.send_err(hdr.req_id, 3u, "empty_prompt")) break;
                continue;
            }
            int req_max_new = std::max(1, static_cast<int>(areq.hdr.max_new));
            char ctx_err[256] = {};
            if (!bw_contract::HardwareProfile::validate_context_bounds(
                    static_cast<int>(areq.prompt_ids.size()), req_max_new, eng.max_seq, false, ctx_err, sizeof(ctx_err))) {
                if (!client.send_err(hdr.req_id, 4u, std::string("context_overflow: ") + ctx_err)) break;
                continue;
            }
            const int avail = eng.max_seq - static_cast<int>(areq.prompt_ids.size()) - 16;
            if (req_max_new > avail) req_max_new = std::max(1, avail);

            if (std::any_of(areq.prompt_ids.begin(), areq.prompt_ids.end(),
                            [](uint32_t id) { return id >= static_cast<uint32_t>(VOCAB_SIZE); })) {
                if (!client.send_err(hdr.req_id, 3u, "invalid_prompt_token")) break;
                continue;
            }
            std::vector<int64_t> req_prompt;
            req_prompt.reserve(areq.prompt_ids.size());
            for (uint32_t id : areq.prompt_ids) req_prompt.push_back(static_cast<int64_t>(id));
            std::vector<int64_t> req_stops;
            req_stops.reserve(areq.stop_ids.size());
            for (uint32_t id : areq.stop_ids) req_stops.push_back(static_cast<int64_t>(id));

            Qwen4IQEngine::SamplingParams sp = cli_sp;
            sp.temperature           = zako_ipc::sanitize_f32(areq.hdr.temperature, cli_sp.temperature, 0.0f, 100.0f);
            sp.think_temperature     = std::isfinite(areq.hdr.think_temperature)
                ? (areq.hdr.think_temperature < 0.0f ? -1.0f : std::min(areq.hdr.think_temperature, 100.0f))
                : -1.0f;
            sp.top_p                 = zako_ipc::sanitize_f32(areq.hdr.top_p, cli_sp.top_p, 0.0f, 1.0f);
            sp.top_k                 = zako_ipc::clamp_u32_to_i32(areq.hdr.top_k);
            sp.min_p                 = zako_ipc::sanitize_f32(areq.hdr.min_p, cli_sp.min_p, 0.0f, 1.0f);
            sp.presence_penalty      = zako_ipc::sanitize_f32(areq.hdr.presence_penalty, 0.0f, -10.0f, 10.0f);
            sp.frequency_penalty     = zako_ipc::sanitize_f32(areq.hdr.frequency_penalty, 0.0f, -10.0f, 10.0f);
            sp.repetition_penalty    = zako_ipc::sanitize_f32(areq.hdr.repetition_penalty, 1.0f, 0.1f, 10.0f);
            sp.seed                  = areq.hdr.seed;
            sp.thinking_token_budget = zako_ipc::clamp_u32_to_i32(areq.hdr.think_budget);
            sp.start_in_think        = (hdr.flags & zako_ipc::FLAG_IN_THINK) ? 1 : -1;
            eng.shexp_lora.set_runtime_enabled((hdr.flags & zako_ipc::FLAG_DISABLE_LORA) == 0u, eng.stream);

            std::string eff_mode = mode;
            if (areq.hdr.mode_id == 1)      eff_mode = "nospec";
            else if (areq.hdr.mode_id == 2) eff_mode = "dflash2";
            else if (areq.hdr.mode_id == 3) eff_mode = "lookup";
            else if (areq.hdr.mode_id == 4) eff_mode = "hybrid";

            bool send_ok = true;
            std::vector<uint32_t> tok_buf;
            auto send_tokens = [&](const int64_t* ids, size_t count) {
                tok_buf.assign(ids, ids + count);
                for (size_t off = 0; off < count && send_ok; off += 65535u) {
                    const uint16_t cnt = static_cast<uint16_t>(std::min<size_t>(65535u, count - off));
                    send_ok = client.send_tok(hdr.req_id, 0u, tok_buf.data() + off, cnt);
                }
            };
            bool cancelled = false;
            bool quit_during_gen = false;
            auto check_ipc_cancel = [&]() -> bool {
                if (!send_ok) return true;
                while (zako_ipc::poll_readable(client.fd(), 0)) {
                    zako_ipc::ZkipHeader chdr{};
                    std::vector<uint8_t> cpay;
                    if (!client.recv_frame(chdr, cpay)) {
                        cancelled = true;
                        quit_during_gen = true;
                        return true;
                    }
                    const auto cop = static_cast<zako_ipc::Opcode>(chdr.msg_type);
                    if (cop == zako_ipc::Opcode::PING) {
                        send_ok = client.send_pong(chdr.req_id, cpay.data(), static_cast<uint32_t>(cpay.size()));
                        if (!send_ok) return true;
                    } else if (cop == zako_ipc::Opcode::CANCEL && (chdr.req_id == hdr.req_id || chdr.req_id == 0)) {
                        cancelled = true;
                        return true;
                    } else if (cop == zako_ipc::Opcode::QUIT) {
                        cancelled = true;
                        quit_during_gen = true;
                        return true;
                    }
                }
                return false;
            };

            eng.free_active_vision_buffers();
            eng.cur_mrope_delta = 0;
            if (!areq.vis_shm.empty()) {
                std::string vis_err;
                int vis_delta = 0;
                if (!eng.prepare_vision_buffers(
                        areq.vis_shm, req_prompt,
                        &eng.d_active_vis_emb, &eng.d_active_vis_map, &eng.d_active_mrope_pos,
                        &vis_delta, &vis_err)) {
                    if (!client.send_err(hdr.req_id, 6u, std::string("vision_error: ") + vis_err)) break;
                    continue;
                }
                eng.cur_mrope_delta = vis_delta;
            }
            double pf_s = 1e-9, dec_s = 1e-9, avg_acc = 1.0;
            std::vector<int64_t> out;
            if (eff_mode == "nospec" || (eff_mode != "lookup" && !eng.has_dflash)) {
                out = eng.generate_nospec(req_prompt, req_max_new, req_stops, pf_s, dec_s, false, sp, check_ipc_cancel, send_tokens);
            } else if (eff_mode == "lookup") {
                out = eng.generate_spec(req_prompt, req_max_new, req_stops, true, pf_s, dec_s, avg_acc, false, false, sp, false, check_ipc_cancel, send_tokens);
            } else {
                const bool use_pl = (eff_mode == "hybrid");
                const bool strict_hc = (eff_mode == "hybrid-copy") || (std::getenv("QWEN4_HYBRID_COPY") != nullptr);
                out = eng.generate_spec(req_prompt, req_max_new, req_stops, use_pl, pf_s, dec_s, avg_acc, false, strict_hc, sp, true, check_ipc_cancel, send_tokens);
            }

            eng.free_active_vision_buffers();
            eng.cur_mrope_delta = 0;
            if (!send_ok) break;

            const double pf_tps = (pf_s > 0.0) ? (static_cast<double>(req_prompt.size()) / pf_s) : 0.0;
            const double dec_tps = (out.size() > 1 && dec_s > 0.0) ? (static_cast<double>(out.size() - 1) / dec_s) : 0.0;
            zako_ipc::ZkipDone done{};
            done.completion_tokens = static_cast<uint32_t>(out.size());
            done.cached_tokens     = eng.last_cached_tokens;
            done.prefill_tps       = static_cast<float>(pf_tps);
            done.decode_tps        = static_cast<float>(dec_tps);
            done.avg_accept        = static_cast<float>(avg_acc);
            done.prefix_hit_ns     = 0u;
            done.vram_mib          = 0.0f;
            done.think_loop_cuts   = static_cast<uint32_t>(std::max(0, sp.think_loop_guard.loop_cuts));
            const uint32_t done_flags = cancelled ? zako_ipc::FLAG_CANCELLED : 0u;
            if (!client.send_done(hdr.req_id, done_flags, done) || quit_during_gen) break;
            eng.rebalance_experts(6);
        }
        return 0;
    }

    if (serve_batch) {
        struct Req {
            std::string id;
            std::string vis_shm;
            __nv_bfloat16* d_vis_emb = nullptr;
            int32_t* d_vis_map = nullptr;
            int3* d_mrope_pos = nullptr;
            int mrope_delta = 0;
            int last_image_end = 0;
            std::vector<int64_t> cache_key_ids;
            void free_vision() {
                if (d_vis_emb)   { cudaFree(d_vis_emb);   d_vis_emb = nullptr; }
                if (d_vis_map)   { cudaFree(d_vis_map);   d_vis_map = nullptr; }
                if (d_mrope_pos) { cudaFree(d_mrope_pos); d_mrope_pos = nullptr; }
            }
            int slot = -1;
            int max_new = 512;
            int gen_cnt = 0;
            int pos = 0;
            int pf_off = 0;
            zako_prefill::Progress pf_progress;
            int cached_tokens = 0;
            int pf_wait_chunks = 0;
            int matched_prefix_idx = -1;
            bool pop_df = false;
            int df_steps = 0;
            int df_acc_sum = 0;
            int64_t cur_tok = 0;
            int start_in_think = -1;
            bool in_think = false;
            bool emit_think = false;
            int think_tokens_generated = 0;
            int think_budget = Qwen4IQEngine::SamplingParams::default_thinking_token_budget();
            bool want_logprobs = false;
            bool disable_lora = false;
            uint8_t top_logprobs = 0;
            zako_ipc::ZkipUdsClient::TokLogprobEntry last_lp{};
            Qwen4IQEngine::SamplingParams sp;
            std::mt19937_64 rng;
            uint64_t tree_rng_state = 0;
            std::unordered_map<int64_t, int> gen_counts;
            std::unordered_set<int64_t> recent_set;
            double pf_s = 0.0;
            uint64_t enqueue_seq = 0;
            int admit_skips = 0;
            std::chrono::steady_clock::time_point enqueued_at{};
            std::chrono::high_resolution_clock::time_point t_dec0;
            std::vector<int64_t> prompt;
            std::vector<int64_t> stops;
        };
        // Zero-bubble async protocol stdout writer: overlaps fwrite/fflush syscalls with GPU kernels
        // while preserving strict FIFO ordering across reader-thread ERR lines and decode TOK/DONE batches.
        struct AsyncProtoWriter {
            std::mutex mtx;
            std::condition_variable cv;
            std::deque<std::string> q;
            bool ready = false;
            bool stop = false;
            std::thread th;

            AsyncProtoWriter() {
                th = std::thread([this]() {
                    while (true) {
                        std::deque<std::string> local;
                        {
                            std::unique_lock<std::mutex> lk(mtx);
                            cv.wait(lk, [this]() { return ready && (!q.empty() || stop); });
                            if (q.empty() && stop) break;
                            local.swap(q);
                        }
                        for (const auto& chunk : local) {
                            if (!chunk.empty()) fwrite(chunk.data(), 1, chunk.size(), stdout);
                        }
                        fflush(stdout);
                    }
                });
            }
            void start_after_dup2() {
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    ready = true;
                }
                cv.notify_one();
            }
            void push(std::string s) {
                if (s.empty()) return;
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    q.push_back(std::move(s));
                }
                cv.notify_one();
            }
            void shutdown() {
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    ready = true;
                    stop = true;
                }
                cv.notify_all();
                if (th.joinable()) th.join();
            }
            ~AsyncProtoWriter() { shutdown(); }
        };
        AsyncProtoWriter proto_writer;
        auto fmt_proto = [](const char* fmt, ...) -> std::string {
            char buf[512];
            va_list ap;
            va_start(ap, fmt);
            int n = vsnprintf(buf, sizeof(buf), fmt, ap);
            va_end(ap);
            if (n <= 0) return {};
            if ((size_t)n < sizeof(buf)) return std::string(buf, (size_t)n);
            std::string out((size_t)n, '\0');
            va_start(ap, fmt);
            vsnprintf(&out[0], (size_t)n + 1, fmt, ap);
            va_end(ap);
            return out;
        };

        std::mutex q_mtx;
        std::condition_variable q_cv;
        std::deque<Req> pending;
        uint64_t next_enqueue_seq = 0;
        // A CANCEL only covers ADDs already read, even if the ID is immediately reused.
        std::unordered_map<std::string, uint64_t> cancel_before;
        std::atomic<bool> cancel_pending{false};
        std::atomic<int> pending_count{0};
        std::atomic<bool> quit_flag{false};
        zako_ipc::BatchBridge bridge;
        zako_ipc::MuxBatchBridge mux_bridge;
        auto ipc_token = [&](const std::string& id, uint32_t tok, bool thinking,
                             const zako_ipc::ZkipUdsClient::TokLogprobEntry* lp = nullptr) {
            if (ipc_mux) mux_bridge.token(id, tok, thinking, lp);
            else bridge.token(id, tok, thinking, lp);
        };
        auto ipc_done = [&](const std::string& id, int count, int cached, double pf, double dec, double avg, bool is_cancelled = false) {
            if (ipc_mux) mux_bridge.done(id, count, cached, pf, dec, avg, is_cancelled);
            else bridge.done(id, count, cached, pf, dec, avg, is_cancelled);
        };
        auto ipc_error = [&](const std::string& id, const std::string& msg) {
            if (ipc_mux) mux_bridge.error(id, msg);
            else bridge.error(id, msg);
        };
        auto enqueue = [&](Req r, int req_max_new) {
            r.sp.thinking_token_budget = r.think_budget;
            r.sp.start_in_think = r.start_in_think;
            r.in_think = r.sp.detect_in_think_from_prompt(r.prompt);
            r.emit_think = r.in_think;
            {
                uint64_t seed_val = r.sp.seed;
                if (seed_val == 0) {
                    uint64_t ts = (uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count();
                    uint64_t h  = (uint64_t)std::hash<std::string>{}(r.id);
                    seed_val = ts ^ (h * 0x9e3779b97f4a7c15ULL);
                    if (seed_val == 0) seed_val = 0x5a6b7c8d9e0f1234ULL;
                }
                r.rng.seed(seed_val);
                r.tree_rng_state = r.rng();
                if (r.sp.repetition_penalty != 1.0f && r.sp.repetition_penalty > 0.0f) {
                    size_t start_i = (r.prompt.size() > 64) ? (r.prompt.size() - 64) : 0;
                    for (size_t i = start_i; i < r.prompt.size(); ++i) r.recent_set.insert(r.prompt[i]);
                }
            }
            int max_ctx_limit = (eng.d_kv_page_table != nullptr) ? eng.max_seq : eng.slot_max_seq;
            char ctx_err[256] = {};
            if (!bw_contract::HardwareProfile::validate_context_bounds((int)r.prompt.size(), req_max_new, max_ctx_limit, false, ctx_err, sizeof(ctx_err))) {
                if (ipc_any) ipc_error(r.id, std::string("context_overflow: ") + ctx_err);
                else proto_writer.push(fmt_proto("ERR %s context_overflow %s\n", r.id.c_str(), ctx_err));
                return;
            }
            int batch_avail = max_ctx_limit - (int)r.prompt.size() - 16;
            r.max_new = std::max(1, std::min(batch_avail, req_max_new));
            {
                std::lock_guard<std::mutex> lk(q_mtx);
                r.enqueue_seq = next_enqueue_seq++;
                r.enqueued_at = std::chrono::steady_clock::now();
                pending.push_back(std::move(r));
                pending_count.fetch_add(1, std::memory_order_release);
            }
            q_cv.notify_one();
        };
        auto cancel_request = [&](const std::string& id) {
            {
                std::lock_guard<std::mutex> lk(q_mtx);
                cancel_before[id] = next_enqueue_seq;
                cancel_pending.store(true);
            }
            q_cv.notify_one();
        };
        auto quit = [&]() {
            {
                std::lock_guard<std::mutex> lk(q_mtx);
                quit_flag.store(true);
            }
            q_cv.notify_all();
        };
        int max_ctx_limit = (eng.d_kv_page_table != nullptr) ? eng.max_seq : eng.slot_max_seq;
        std::thread reader;
        if (ipc_any) {
            auto add = [enqueue, ipc_error](const std::string& id, uint32_t flags, const zako_ipc::ZkipAddReq& req) {
                if (std::any_of(req.prompt_ids.begin(), req.prompt_ids.end(),
                                [](uint32_t token) { return token >= VOCAB_SIZE; })) {
                    ipc_error(id, "invalid_prompt_token");
                    return;
                }
                Req r;
                r.id = id;
                r.prompt.assign(req.prompt_ids.begin(), req.prompt_ids.end());
                r.vis_shm = req.vis_shm;
                r.stops.assign(req.stop_ids.begin(), req.stop_ids.end());
                const auto& h = req.hdr;
                r.sp.temperature = zako_ipc::sanitize_f32(h.temperature, r.sp.temperature, 0.0f, 100.0f);
                r.sp.think_temperature = std::isfinite(h.think_temperature)
                    ? (h.think_temperature < 0.0f ? -1.0f : std::min(h.think_temperature, 100.0f))
                    : -1.0f;
                r.sp.top_p = zako_ipc::sanitize_f32(h.top_p, r.sp.top_p, 0.0f, 1.0f);
                r.sp.top_k = zako_ipc::clamp_u32_to_i32(h.top_k);
                r.sp.min_p = zako_ipc::sanitize_f32(h.min_p, r.sp.min_p, 0.0f, 1.0f);
                r.sp.presence_penalty = zako_ipc::sanitize_f32(h.presence_penalty, 0.0f, -10.0f, 10.0f);
                r.sp.frequency_penalty = zako_ipc::sanitize_f32(h.frequency_penalty, 0.0f, -10.0f, 10.0f);
                r.sp.repetition_penalty = zako_ipc::sanitize_f32(h.repetition_penalty, 1.0f, 0.1f, 10.0f);
                r.sp.seed = h.seed;
                r.think_budget = zako_ipc::clamp_u32_to_i32(h.think_budget);
                r.want_logprobs = (flags & zako_ipc::FLAG_LOGPROBS) != 0u;
                r.disable_lora  = (flags & zako_ipc::FLAG_DISABLE_LORA) != 0u;
                r.top_logprobs  = static_cast<uint8_t>(std::min<uint32_t>(h._pad0 & 0xFFu, zako_ipc::MAX_TOP_LOGPROBS));
                r.start_in_think = (flags & zako_ipc::FLAG_IN_THINK) ? 1 : -1;
                enqueue(std::move(r), std::max(1, zako_ipc::clamp_u32_to_i32(h.max_new)));
            };
            if (ipc_mux) {
                fprintf(stderr, "[zako-core] ZKIP v1 mux UDS listening: %s (max_slots=%d, max_ctx=%d)\n",
                        ipc_uds_path.c_str(), eng.max_slots, max_ctx_limit);
                if (!mux_bridge.start(ipc_uds_path, static_cast<uint32_t>(eng.max_slots),
                                      static_cast<uint32_t>(max_ctx_limit),
                                      eng.has_dflash ? 1u : 0u, add, cancel_request, quit)) return 1;
            } else {
                if (eng.use_paged_kv || eng.d_kv_page_table || !bridge.start(ipc_uds_path, max_ctx_limit, eng.has_dflash ? 1u : 0u,
                                                         add, cancel_request, quit)) return 1;
            }
        } else reader = std::thread([&]() {
            std::string line;
            while (std::getline(std::cin, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty()) continue;
                if (line == "QUIT") { { std::lock_guard<std::mutex> lk(q_mtx); quit_flag.store(true); } q_cv.notify_all(); break; }
                std::istringstream iss(line);
                std::string cmd, req_id, req_stops_str, req_ids_str;
                int req_max_new = 512;
                iss >> cmd >> req_id;
                if (cmd == "CANCEL" && !req_id.empty() && (iss >> std::ws).eof()) {
                    cancel_request(req_id);
                    continue;
                }
                if (cmd != "ADD" || !(iss >> req_max_new >> req_stops_str >> req_ids_str)) {
                    proto_writer.push(fmt_proto("ERR %s bad_request\n", req_id.empty() ? "-" : req_id.c_str()));
                    continue;
                }
                Req r;
                r.id = req_id;
                r.stops = (req_stops_str == "-" || req_stops_str == "none") ? std::vector<int64_t>{} : parse_i64_csv(req_stops_str);
                r.prompt = parse_i64_csv(req_ids_str);
                std::string kv_tok;
                while (iss >> kv_tok) {
                    auto eq = kv_tok.find('=');
                    if (eq == std::string::npos) continue;
                    std::string k = kv_tok.substr(0, eq);
                    std::string v = kv_tok.substr(eq + 1);
                    try {
                        if      (k == "temp" || k == "temperature") r.sp.temperature        = std::stof(v);
                        else if (k == "think_temp")                 r.sp.think_temperature  = std::stof(v);
                        else if (k == "top_p")                      r.sp.top_p              = std::stof(v);
                        else if (k == "top_k")                      r.sp.top_k              = std::stoi(v);
                        else if (k == "min_p")                      r.sp.min_p              = std::stof(v);
                        else if (k == "pres")                       r.sp.presence_penalty   = std::stof(v);
                        else if (k == "freq")                       r.sp.frequency_penalty  = std::stof(v);
                        else if (k == "rep")                        r.sp.repetition_penalty = std::stof(v);
                        else if (k == "seed")                       r.sp.seed               = std::stoull(v);
                        else if (k == "think_budget") {
                            r.think_budget = std::max(0, std::stoi(v));
                            r.sp.thinking_token_budget = r.think_budget;
                        }
                        else if (k == "in_think") {
                            r.start_in_think = (v == "1" || v == "true") ? 1 : 0;
                            r.sp.start_in_think = r.start_in_think;
                        }
                    } catch (...) {}
                }
                enqueue(std::move(r), req_max_new);
            }
            quit();
        });

        if (saved_proto_stdout_fd >= 0) {
            fflush(stdout);
            dup2(saved_proto_stdout_fd, STDOUT_FILENO);
            close(saved_proto_stdout_fd);
            saved_proto_stdout_fd = -1;
        }
        proto_writer.start_after_dup2();
        if (!ipc_any) proto_writer.push(fmt_proto("READY %d %d\n", eng.max_slots, max_ctx_limit));
        {
            bool radix_telemetry = true;
            if (const char* env_rt = std::getenv("ZAKO_RADIX_TELEMETRY")) {
                radix_telemetry = (std::atoi(env_rt) != 0);
            }
            if (ipc_any) radix_telemetry = false;
            eng.radix_telemetry_enabled = radix_telemetry;
            eng.radix_kv.set_delta_tracking(radix_telemetry);
        }

        const bool allow_batch_dflash = eng.has_dflash && (mode != "nospec" && mode != "lookup");
        zako::DynamicSpecCutoff spec_cutoff(zako::DynamicSpecCutoffConfig::from_env());
        if (allow_batch_dflash) {
            fprintf(stderr, "[zako-core] DFlash2 dynamic cutoff: max_batch=%d (0=unlimited) min_accept=%.2f window=%d probe_interval=%d\n",
                    spec_cutoff.config().max_batch,
                    spec_cutoff.config().min_mean_accepted_draft,
                    spec_cutoff.config().accept_window,
                    spec_cutoff.config().probe_interval);
        }
        if (const char* env_dft = std::getenv("ZAKO_DFLASH_TREE"); env_dft && env_dft[0] != '\0') {
            eng.use_dflash_tree = (std::atoi(env_dft) != 0);
        }
        if (const char* env_fg = std::getenv("ZAKO_DFLASH_TREE_FORCE_GREEDY"); env_fg && env_fg[0] != '\0') {
            eng.df_tree_force_greedy = (std::atoi(env_fg) != 0);
        }
        if (const char* env_br = std::getenv("ZAKO_DFLASH_TREE_BRANCH_ROOT"); env_br && env_br[0] != '\0') {
            int v = std::atoi(env_br);
            if (v >= 1 && v <= 8) eng.df_tree_branch_root = v;
        }
        if (const char* env_bi = std::getenv("ZAKO_DFLASH_TREE_BRANCH_INNER"); env_bi && env_bi[0] != '\0') {
            int v = std::atoi(env_bi);
            if (v >= 1 && v <= 8) eng.df_tree_branch_inner = v;
        }
        if (const char* env_tt = std::getenv("ZAKO_DFLASH_TREE_TEMP"); env_tt && env_tt[0] != '\0') {
            float v = (float)std::atof(env_tt);
            if (v > 0.0f && v <= 10.0f) eng.df_tree_temp = v;
        }
        if (eng.use_dflash_tree) {
            eng.ensure_dflash_tree_buffers();
            fprintf(stderr, "[zako-core] ZAKO_DFLASH_TREE=1 enabled (branch_root=%d branch_inner=%d tree_temp=%.2f B=1+batched %s)\n",
                    eng.df_tree_branch_root, eng.df_tree_branch_inner, eng.df_tree_temp,
                    eng.df_tree_force_greedy ? "force_greedy=1" : "t>0 auto-gated");
        }
        int kv_admit_headroom = 2048;
        if (const char* env_hr = std::getenv("ZAKO_KV_ADMIT_HEADROOM")) {
            int v = std::atoi(env_hr);
            if (v >= 64 && v <= max_ctx_limit) kv_admit_headroom = v;
        }
        const char* fair_env = std::getenv("ZAKO_BATCH_FAIR_PREFILL");
        const bool fair_prefill = fair_env && std::strcmp(fair_env, "1") == 0;
        int pf_interleave_chunk = 1024;
        bool pf_interleave_user_set = false;
        if (const char* env_pfc = std::getenv("ZAKO_CHUNKED_PREFILL_TOKENS")) {
            int v = std::atoi(env_pfc);
            if (v >= 64 && v <= 32768) {
                pf_interleave_chunk = v;
                pf_interleave_user_set = true;
            }
        }
        const bool interactive_prefill = zako_prefill::enabled(
            std::getenv("ZAKO_BATCH_INTERACTIVE_PREFILL"), fair_prefill, pf_interleave_user_set, eng.max_slots);
        // Time bounds for one interactive prefill round (0 disables a bound).
        // Default to disabled so enabling interactive prefill never silently
        // caps prefill throughput; latency bounds are opt-in via env.
        double pf_slice_ms = 0.0;
        double pf_decode_ms = 0.0;
        if (const char* e = std::getenv("ZAKO_BATCH_INTERACTIVE_PREFILL_SLICE_MS")) {
            double v = std::atof(e);
            if (v >= 0.0 && v <= 600000.0) pf_slice_ms = v;
        }
        if (const char* e = std::getenv("ZAKO_BATCH_INTERACTIVE_PREFILL_DECODE_MS")) {
            double v = std::atof(e);
            if (v >= 0.0 && v <= 600000.0) pf_decode_ms = v;
        }
        const zako_prefill::Deadline pf_deadline{pf_slice_ms / 1000.0, pf_decode_ms / 1000.0};
        if (const char* epc = std::getenv("ZAKO_PREFIX_CACHE")) {
            eng.use_prefix_cache = (std::atoi(epc) != 0);
        }
        bool prefix_sched_enabled = true;
        if (const char* eps = std::getenv("ZAKO_PREFIX_SCHED")) {
            prefix_sched_enabled = (std::atoi(eps) != 0);
        }
        int prefix_sched_max_wait_ms = 2000;
        if (const char* emw = std::getenv("ZAKO_PREFIX_SCHED_MAX_WAIT_MS")) {
            int v = std::atoi(emw);
            if (v >= 0 && v <= 600000) prefix_sched_max_wait_ms = v;
        }
        int prefix_sched_max_skips = 8;
        if (const char* ems = std::getenv("ZAKO_PREFIX_SCHED_MAX_SKIPS")) {
            int v = std::atoi(ems);
            if (v >= 1 && v <= 256) prefix_sched_max_skips = v;
        }
        double prefix_sched_age_tps = 512.0;
        if (const char* eat = std::getenv("ZAKO_PREFIX_SCHED_AGE_TOKS_PER_SEC")) {
            double v = std::atof(eat);
            if (v >= 0.0 && v <= 1e6) prefix_sched_age_tps = v;
        }
        const int ckpt_iv = Qwen4IQEngine::gdn_checkpoint_interval();
        std::vector<Req> active;
        std::deque<Req> prefilling;
        std::vector<float> h_batch_logits;
        auto cancelled = [&](const Req& r) {
            if (!cancel_pending.load()) return false;
            std::lock_guard<std::mutex> lk(q_mtx);
            auto it = cancel_before.find(r.id);
            return it != cancel_before.end() && r.enqueue_seq < it->second;
        };
        auto emit_token = [&](Req& r) -> std::string {
            if (!ipc_any) return fmt_proto("TOK %s %lld\n", r.id.c_str(), (long long)r.cur_tok);
            // A speculative step can cross a think boundary before its tokens are emitted.
            r.sp.update_think_state(r.emit_think, r.cur_tok);
            ipc_token(r.id, r.cur_tok, r.emit_think, r.want_logprobs ? &r.last_lp : nullptr);
            return {};
        };
        auto finish_cancel = [&](const Req& r) {
            if (r.slot >= 0) {
                eng.release_slot_kv_pages(r.slot);
                eng.slot_df_valid[r.slot] = false;
                eng.slot_df_ctx_len[r.slot] = 0;
                eng.slot_scheduler.release_slot(r.slot);
            }
            if (ipc_any) ipc_done(r.id, r.gen_cnt, r.cached_tokens, 0, 0, 1, true);
            else proto_writer.push(fmt_proto("DONE %s %d 0.0 0.0 1.0 cached_tokens=%d cancelled=1\n",
                                        r.id.c_str(), r.gen_cnt, r.cached_tokens));
        };
        bool inflight_batch = false;
        bool inflight_topk32 = false;
        auto last_decode_tp = std::chrono::steady_clock::now();
        while (true) {
            if (!inflight_batch) {
            if (ipc_any && quit_flag.load()) break;
            // Keep the launch row mapping intact until forward_batch_decode_sync retires it.
            if (cancel_pending.load()) {
                std::lock_guard<std::mutex> lk(q_mtx);
                auto retire = [&](auto& requests) {
                    requests.erase(std::remove_if(requests.begin(), requests.end(), [&](const Req& r) {
                        auto it = cancel_before.find(r.id);
                        if (it == cancel_before.end() || r.enqueue_seq >= it->second) return false;
                        finish_cancel(r);
                        return true;
                    }), requests.end());
                };
                retire(active);
                retire(prefilling);
                retire(pending);
                pending_count.store((int)pending.size());
                cancel_before.clear();
                cancel_pending.store(false);
            }
            // 1. Admit pending requests into free slots (prefix-clustered admission w/ anti-starvation + headroom-bounded KV!)
            while (pending_count.load(std::memory_order_acquire) > 0 && (int)(active.size() + prefilling.size()) < eng.max_slots) {
                Req next_r;
                bool kv_wait = false;
                bool kv_impossible = false;
                {
                    std::lock_guard<std::mutex> lk(q_mtx);
                    if (pending.empty() || cancel_pending.load()) break;

                    // Prefix-Clustered Pending Queue Selection with hard anti-starvation ceiling:
                    //   - Starved requests (wait_ms >= max_wait_ms OR admit_skips >= max_skips) win unconditionally in FIFO order.
                    //   - Otherwise score by restorable RadixKvTree prefix tokens (+0.25x uncheckpointed warm pages) + smooth age boost.
                    size_t chosen_idx = 0;
                    if (pending.size() > 1 && prefix_sched_enabled && eng.use_prefix_cache) {
                        const auto now_tp = std::chrono::steady_clock::now();
                        const size_t scan_lim = std::min<size_t>(pending.size(), 64);
                        bool found_starved = false;
                        size_t starved_idx = 0;
                        uint64_t starved_seq = UINT64_MAX;
                        double best_score = -1.0;
                        uint64_t best_seq = UINT64_MAX;

                        for (size_t i = 0; i < scan_lim; ++i) {
                            const auto& c = pending[i];
                            const double wait_ms = std::chrono::duration<double, std::milli>(now_tp - c.enqueued_at).count();
                            const bool is_starved = (wait_ms >= (double)prefix_sched_max_wait_ms) || (c.admit_skips >= prefix_sched_max_skips);
                            if (is_starved) {
                                if (!found_starved || c.enqueue_seq < starved_seq) {
                                    found_starved = true;
                                    starved_idx = i;
                                    starved_seq = c.enqueue_seq;
                                }
                                continue;
                            }
                            if (found_starved) continue;

                            double cache_score = 0.0;
                            if (eng.d_kv_page_table != nullptr) {
                                auto pk = eng.radix_kv.peek_prefix(c.prompt);
                                cache_score = (double)pk.ckpt_tokens + 0.25 * (double)std::max(0, pk.matched_tokens - pk.ckpt_tokens);
                            } else {
                                int mi = eng.find_best_prefix_cache(c.prompt, Qwen4IQEngine::PrefixLayout::BatchSlot);
                                if (mi >= 0) cache_score = (double)eng.prefix_cache_pool[mi].tokens.size();
                            }
                            const double score = cache_score + (wait_ms * 1e-3) * prefix_sched_age_tps;
                            if (score > best_score + 1e-6 || (std::abs(score - best_score) <= 1e-6 && c.enqueue_seq < best_seq)) {
                                best_score = score;
                                best_seq = c.enqueue_seq;
                                chosen_idx = i;
                            }
                        }
                        if (found_starved) chosen_idx = starved_idx;
                    }

                    if (eng.d_kv_page_table != nullptr) {
                        const auto& cand = pending[chosen_idx];
                        const int spec_headroom = allow_batch_dflash ? std::max(0, eng.df_verify_T - 1) : 0;
                        int peak_toks = std::min(max_ctx_limit, (int)cand.prompt.size() + std::min(cand.max_new, kv_admit_headroom) + 1 + spec_headroom);
                        int res_pg = eng.kv_pages_needed_for(peak_toks);
                        int prompt_pg = eng.kv_pages_needed_for((int)cand.prompt.size() + 2);
                        int total_cap_pg = eng.kv_total_capacity_pages();
                        bw_contract::AllocationLedger::JointAdmissionInputs jai{};
                        jai.kv_reserve_pages             = res_pg;
                        jai.kv_prompt_pages              = prompt_pg;
                        jai.kv_slot_page_limit           = eng.kv_num_pages;
                        jai.kv_total_capacity_pages      = total_cap_pg;
                        jai.kv_unreserved_pages          = eng.kv_unreserved_pages();
                        jai.kv_free_and_expandable_pages = eng.kv_total_free_and_expandable_pages();
                        jai.occupied_state_slots        = (int)(active.size() + prefilling.size());
                        int state_cap = eng.max_slots;
                        if (eng.replayssm_ready()) state_cap = std::min(state_cap, eng.replayssm_ring.max_slots);
                        jai.allocated_state_slots       = state_cap;
                        const auto decision = bw_contract::AllocationLedger::check_joint_admission(jai);
                        if (decision == bw_contract::AllocationLedger::JointAdmission::IMPOSSIBLE) {
                            next_r = std::move(pending[chosen_idx]);
                            pending.erase(pending.begin() + (ptrdiff_t)chosen_idx);
                            pending_count.fetch_sub(1, std::memory_order_release);
                            kv_impossible = true;
                        } else if (decision == bw_contract::AllocationLedger::JointAdmission::WAIT) {
                            kv_wait = true;
                        }
                    }
                    if (!kv_wait && !kv_impossible) {
                        for (size_t i = 0; i < chosen_idx; ++i) {
                            pending[i].admit_skips++;
                        }
                        next_r = std::move(pending[chosen_idx]);
                        pending.erase(pending.begin() + (ptrdiff_t)chosen_idx);
                        pending_count.fetch_sub(1, std::memory_order_release);
                    }
                }
                if (kv_impossible) {
                    const auto& mg = eng.kv_pool.mem_guard();
                    const size_t avail_mib = zako_kv::MemAvailableGuard::read_system_mem_available_bytes() / (size_t(1024) * 1024);
                    fprintf(stderr,
                            "[zako-kv] oom_kv (admission) req=%s prompt_toks=%zu vram_pages=%d cap_pages=%d "
                            "avail_mib=%zu headroom_mib=%zu host_alloc_mib=%zu host_cap_mib=%zu\n",
                            next_r.id.c_str(), next_r.prompt.size(),
                            eng.kv_pool.vram_pages(), eng.kv_total_capacity_pages(),
                            avail_mib, mg.headroom_bytes() / (size_t(1024) * 1024),
                            mg.host_allocated_bytes() / (size_t(1024) * 1024),
                            mg.cap_bytes() / (size_t(1024) * 1024));
                    if (ipc_any) ipc_error(next_r.id, "oom_kv");
                    else proto_writer.push(fmt_proto("ERR %s oom_kv\n", next_r.id.c_str()));
                    continue;
                }
                if (kv_wait) break;
                int free_sl = eng.slot_scheduler.acquire_active();
                if (free_sl < 0) {
                    {
                        std::lock_guard<std::mutex> lk(q_mtx);
                        pending.push_front(std::move(next_r));
                        pending_count.fetch_add(1, std::memory_order_release);
                    }
                    break;
                }
                next_r.slot = free_sl;
                next_r.pop_df = allow_batch_dflash;
                if (free_sl >= 0 && free_sl < Qwen4IQEngine::MAX_BATCH_SLOTS) eng.slot_mrope_delta[free_sl] = 0;

                q4vis::ZkviPayload vis_payload;
                std::vector<std::array<int32_t, 3>> vis_mrope_pos;
                std::vector<int32_t> vis_map;
                std::vector<q4vis::ImageSpan> vis_spans;
                if (!next_r.vis_shm.empty()) {
                    std::string vis_err;
                    if (!eng.prepare_vision_plan_cpu(
                            next_r.vis_shm, next_r.prompt,
                            vis_payload, vis_mrope_pos, vis_map, next_r.cache_key_ids,
                            next_r.mrope_delta, next_r.last_image_end, &vis_err, &vis_spans)) {
                        if (ipc_any) ipc_error(next_r.id, std::string("vision_error: ") + vis_err);
                        else proto_writer.push(fmt_proto("ERR %s vision_error %s\n", next_r.id.c_str(), vis_err.c_str()));
                        eng.slot_scheduler.release_slot(free_sl);
                        continue;
                    }
                    if (free_sl >= 0 && free_sl < Qwen4IQEngine::MAX_BATCH_SLOTS) eng.slot_mrope_delta[free_sl] = next_r.mrope_delta;
                }

                const std::vector<int64_t>& lookup_keys = next_r.cache_key_ids.empty() ? next_r.prompt : next_r.cache_key_ids;
                auto t_admit0 = std::chrono::high_resolution_clock::now();
                bool exact_hit_done = false;
                bool radix_restored = false;
                if (eng.use_prefix_cache && eng.d_kv_page_table != nullptr) {
                    int radix_toks = 0;
                    bool radix_has_next = false;
                    int64_t radix_next = 0;
                    bool radix_has_dflash = false;
                    if (eng.restore_slot_radix_prefix(free_sl, lookup_keys, radix_toks, &radix_has_next, &radix_next, &radix_has_dflash) && radix_toks > 0) {
                        eng.prefix_cache_hits++;
                        next_r.pf_off = radix_toks;
                        next_r.cached_tokens = radix_toks;
                        next_r.matched_prefix_idx = -1;
                        const int N = (int)next_r.prompt.size();
                        next_r.pop_df = allow_batch_dflash && (N > radix_toks);
                        if (next_r.pop_df && !radix_has_dflash && (N - radix_toks) < DF_SLIDING_WIN) {
                            next_r.pop_df = false;
                        }
                        if (free_sl >= 0 && free_sl < Qwen4IQEngine::MAX_BATCH_SLOTS) {
                            eng.slot_df_valid[free_sl] = radix_has_dflash;
                        }
                        next_r.pf_s += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_admit0).count();
                        if (radix_toks == (int)next_r.prompt.size() && radix_has_next) {
                            next_r.pos = radix_toks;
                            next_r.cur_tok = radix_next;
                            exact_hit_done = true;
                        }
                        radix_restored = true;
                    }
                }
                int matched_idx = (!radix_restored && eng.use_prefix_cache && eng.d_kv_page_table == nullptr)
                    ? eng.find_best_prefix_cache(lookup_keys, Qwen4IQEngine::PrefixLayout::BatchSlot) : -1;
                if (radix_restored) {
                    // Zero-copy Radix KV pages + boundary GDN checkpoint already attached!
                } else if (matched_idx >= 0) {
                    const auto& pe = eng.prefix_cache_pool[matched_idx];
                    const int P = (int)pe.tokens.size();
                    const int N = (int)next_r.prompt.size();
                    const int64_t cached_next = pe.next_tok;
                    const bool cached_has_next = pe.has_next_tok;
                    if (next_r.pop_df && !pe.has_dflash_saved && (N - P) < DF_SLIDING_WIN) {
                        next_r.pop_df = false;
                    }
                    if (eng.restore_prefix_cache_slot(Qwen4IQEngine::PrefixLayout::BatchSlot, free_sl, matched_idx, next_r.pop_df)) {
                        eng.prefix_cache_hits++;
                        next_r.pf_off = P;
                        next_r.cached_tokens = P;
                        next_r.matched_prefix_idx = matched_idx;
                        next_r.pf_s += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_admit0).count();
                        if (P == N && cached_has_next) {
                            eng.register_slot_prefix_pages(free_sl, lookup_keys);
                            next_r.pos = N;
                            next_r.cur_tok = cached_next;
                            exact_hit_done = true;
                        }
                    } else {
                        eng.reset_slot(free_sl);
                        eng.prefix_cache_misses++;
                        next_r.pf_off = 0;
                        next_r.matched_prefix_idx = -1;
                    }
                } else {
                    eng.reset_slot(free_sl);
                    eng.prefix_cache_misses++;
                    next_r.pf_off = 0;
                    next_r.matched_prefix_idx = -1;
                }

                // Only run the 27L ViT encoder on images whose token spans extend past the matched KV prefix (img_end > pf_off).
                if (!next_r.vis_shm.empty() && next_r.pf_off < next_r.last_image_end) {
                    std::string vis_err;
                    if (!eng.upload_and_encode_vision(
                            vis_payload, vis_mrope_pos, vis_map,
                            &next_r.d_vis_emb, &next_r.d_vis_map, &next_r.d_mrope_pos, &vis_err,
                            next_r.pf_off, &vis_spans)) {
                        if (ipc_any) ipc_error(next_r.id, std::string("vision_error: ") + vis_err);
                        else proto_writer.push(fmt_proto("ERR %s vision_error %s\n", next_r.id.c_str(), vis_err.c_str()));
                        eng.release_slot_kv_pages(free_sl);
                        eng.slot_scheduler.release_slot(free_sl);
                        continue;
                    }
                }

                // reset_slot (also used by radix restore) clears the previous reservation.
                if (eng.d_kv_page_table != nullptr) {
                    const int spec_headroom = allow_batch_dflash ? std::max(0, eng.df_verify_T - 1) : 0;
                    int peak_toks = std::min(max_ctx_limit, (int)next_r.prompt.size() + std::min(next_r.max_new, kv_admit_headroom) + 1 + spec_headroom);
                    if (free_sl < (int)eng.slot_kv_reserved_pages.size()) {
                        eng.slot_kv_reserved_pages[free_sl] = eng.kv_pages_needed_for(peak_toks);
                    }
                }

                if (cancelled(next_r)) {
                    finish_cancel(next_r);
                } else if (exact_hit_done) {
                    next_r.sp.apply_think_budget(next_r.in_think, next_r.think_tokens_generated, next_r.cur_tok);
                    next_r.gen_counts[next_r.cur_tok]++;
                    next_r.recent_set.insert(next_r.cur_tok);
                    next_r.gen_cnt = 1;
                    next_r.t_dec0 = std::chrono::high_resolution_clock::now();
                    std::string out_msg = emit_token(next_r);
                    bool hit_stop = false;
                    for (auto st : next_r.stops) if (next_r.cur_tok == st) hit_stop = true;
                    if (hit_stop || next_r.gen_cnt >= next_r.max_new || next_r.pos >= max_ctx_limit - 2) {
                        double pf_tps = (double)next_r.prompt.size() / std::max(1e-9, next_r.pf_s);
                        if (ipc_any) ipc_done(next_r.id, next_r.gen_cnt, next_r.cached_tokens, pf_tps, 0, 1);
                        else out_msg += fmt_proto("DONE %s %d %.1f 0.0 cached_tokens=%d\n", next_r.id.c_str(), next_r.gen_cnt, pf_tps, next_r.cached_tokens);
                        eng.release_slot_kv_pages(free_sl);
                        eng.slot_scheduler.release_slot(free_sl);
                        if (free_sl >= 0 && free_sl < Qwen4IQEngine::MAX_BATCH_SLOTS) eng.slot_df_valid[free_sl] = false;
                    } else {
                        active.push_back(std::move(next_r));
                    }
                    proto_writer.push(std::move(out_msg));
                } else {
                    prefilling.push_back(std::move(next_r));
                }
            }
            eng.flush_radix_telemetry_stdout([&](std::string line) { proto_writer.push(std::move(line)); });

            if (active.empty() && prefilling.empty()) {
                std::unique_lock<std::mutex> lk(q_mtx);
                q_cv.wait(lk, [&]() { return !pending.empty() || cancel_pending.load() || quit_flag.load(); });
                if (pending.empty() && quit_flag.load()) break;
                continue;
            }

            // 1a. Piggyback Prefill/Decode Co-Scheduling: spend up to one chunk_cap budget across
            //     short/warm-prefix prefilling suffixes so they finish together and immediately join
            //     the upcoming active decode step without stalling ITL on long prefills!
            if (!prefilling.empty()) {
                const auto prefill_cap = [&]() {
                    // Legacy scheduling only interleaves when decode is already active.
                    if (active.empty() && !fair_prefill) return eng.pf_chunk;
                    if (pf_interleave_user_set) return pf_interleave_chunk;
                    if (active.empty() && prefilling.size() == 1) return eng.pf_chunk;
                    if (active.size() >= 5) return 256;
                    if (active.size() >= 3 || prefilling.size() >= 2) return 512;
                    return 1024;
                };
                int pf_budget = std::min(eng.pf_chunk, prefill_cap());
                const auto pf_slice_tp = std::chrono::steady_clock::now();
                const auto pf_time_left = [&]() {
                    if (!interactive_prefill) return true;
                    const auto now_tp = std::chrono::steady_clock::now();
                    const double now_s = std::chrono::duration<double>(now_tp - pf_slice_tp).count();
                    const double dec_s = std::chrono::duration<double>(now_tp - last_decode_tp).count();
                    return zako_prefill::may_dispatch(now_s, 0.0, dec_s, !active.empty(), pf_deadline);
                };
                if (interactive_prefill) {
                    pf_budget = pf_time_left() ? zako_prefill::begin_round(prefilling, pf_budget) : 0;
                }
                const int srpt_max_wait = []() {
                    if (const char* env = std::getenv("ZAKO_CORE_SRPT_MAX_WAIT_CHUNKS")) {
                        int v = std::atoi(env);
                        if (v >= 0) return v;
                    }
                    return 4;
                }();
                while (!prefilling.empty() && pf_budget > 0 && !cancel_pending.load()) {
                    if (interactive_prefill && !pf_time_left()) break;
                    if (prefilling.size() > 1) {
                        size_t best_idx = 0;
                        bool best_starved = (prefilling[0].pf_wait_chunks >= srpt_max_wait);
                        int best_rem = (int)prefilling[0].prompt.size() - prefilling[0].pf_off;
                        for (size_t i = 1; i < prefilling.size(); ++i) {
                            const bool i_starved = (prefilling[i].pf_wait_chunks >= srpt_max_wait);
                            const int i_rem = (int)prefilling[i].prompt.size() - prefilling[i].pf_off;
                            if (i_starved != best_starved) {
                                if (i_starved) {
                                    best_idx = i; best_starved = true; best_rem = i_rem;
                                }
                            } else if (i_starved) {
                                if (prefilling[i].pf_wait_chunks > prefilling[best_idx].pf_wait_chunks ||
                                    (prefilling[i].pf_wait_chunks == prefilling[best_idx].pf_wait_chunks && i_rem < best_rem)) {
                                    best_idx = i; best_rem = i_rem;
                                }
                            } else if (i_rem < best_rem) {
                                best_idx = i; best_rem = i_rem;
                            }
                        }
                        if (best_idx != 0) std::swap(prefilling[0], prefilling[best_idx]);
                    }
                    auto& pr = prefilling.front();
                    pr.pf_wait_chunks = 0;
                    for (size_t i = 1; i < prefilling.size(); ++i) {
                        prefilling[i].pf_wait_chunks++;
                    }
                    const int n = (int)pr.prompt.size();
                    // Size a fair chunk as if the peer started with a fresh round budget.
                    int cap = fair_prefill ? std::min(eng.pf_chunk, prefill_cap()) : pf_budget;
                    if (interactive_prefill) cap = zako_prefill::quantum(pr.pf_progress, cap);
                    int B = std::min(cap, n - pr.pf_off);
                    if (ckpt_iv > 0) {
                        int next_ckpt = ((pr.pf_off / ckpt_iv) + 1) * ckpt_iv;
                        if (pr.pf_off + B > next_ckpt && next_ckpt < n) {
                            B = next_ckpt - pr.pf_off;
                        }
                    }
                    if (B > pf_budget) break;
                    if (interactive_prefill) pr.pf_progress = {cap, false};
                    const bool is_last = (pr.pf_off + B == n);
                    const bool do_df = pr.pop_df;
                    int64_t first_tok = 0;
                    auto t_pf0 = std::chrono::high_resolution_clock::now();
                    eng.d_active_vis_emb = pr.d_vis_emb;
                    eng.d_active_vis_map = pr.d_vis_map;
                    eng.d_active_mrope_pos = pr.d_mrope_pos;
                    eng.cur_mrope_delta = (pr.d_mrope_pos == nullptr) ? pr.mrope_delta : 0;
                    eng.shexp_lora.set_runtime_enabled(!pr.disable_lora, eng.stream);
                    bool pf_ok = eng.prefill_slot_chunk(
                        pr.slot, pr.prompt, pr.pf_off, B, is_last, do_df, &first_tok, pr.matched_prefix_idx,
                        pr.cache_key_ids.empty() ? nullptr : &pr.cache_key_ids);
                    eng.d_active_vis_emb = nullptr;
                    eng.d_active_vis_map = nullptr;
                    eng.d_active_mrope_pos = nullptr;
                    eng.cur_mrope_delta = 0;
                    pr.pf_s += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_pf0).count();
                    pf_budget -= B;
                    if (cancelled(pr)) {
                        pr.free_vision();
                        finish_cancel(pr);
                        prefilling.pop_front();
                        continue;
                    }
                    if (!pf_ok) {
                        const auto& mg = eng.kv_pool.mem_guard();
                        const size_t avail_mib = zako_kv::MemAvailableGuard::read_system_mem_available_bytes() / (size_t(1024) * 1024);
                        fprintf(stderr,
                                "[zako-kv] oom_kv (prefill) req=%s off=%d B=%d n=%d vram_pages=%d cap_pages=%d "
                                "avail_mib=%zu headroom_mib=%zu host_alloc_mib=%zu host_cap_mib=%zu\n",
                                pr.id.c_str(), pr.pf_off, B, n,
                                eng.kv_pool.vram_pages(), eng.kv_total_capacity_pages(),
                                avail_mib, mg.headroom_bytes() / (size_t(1024) * 1024),
                                mg.host_allocated_bytes() / (size_t(1024) * 1024),
                                mg.cap_bytes() / (size_t(1024) * 1024));
                        pr.free_vision();
                        if (ipc_any) ipc_error(pr.id, "oom_kv");
                        else proto_writer.push(fmt_proto("ERR %s oom_kv\n", pr.id.c_str()));
                        eng.release_slot_kv_pages(pr.slot);
                        eng.slot_scheduler.release_slot(pr.slot);
                        if (pr.slot >= 0 && pr.slot < Qwen4IQEngine::MAX_BATCH_SLOTS) {
                            eng.slot_df_valid[pr.slot] = false;
                            eng.slot_df_ctx_len[pr.slot] = 0;
                            eng.slot_mrope_delta[pr.slot] = 0;
                        }
                        prefilling.pop_front();
                        continue;
                    }
                    pr.pf_off += B;
                    if (is_last) {
                        pr.free_vision();
                        Req done_pf = std::move(pr);
                        prefilling.pop_front();
                        done_pf.pos = n;
                        if (done_pf.want_logprobs || done_pf.sp.needs_sampling(done_pf.in_think)) {
                            if (h_batch_logits.size() < (size_t)VOCAB_SIZE) h_batch_logits.resize((size_t)VOCAB_SIZE);
                            eng.compute_full_lm_logits(1, h_batch_logits.data());
                            if (done_pf.sp.needs_sampling(done_pf.in_think)) {
                                first_tok = eng.sample_from_full_logits(
                                    h_batch_logits.data(), VOCAB_SIZE,
                                    done_pf.gen_counts, done_pf.recent_set,
                                    done_pf.sp, done_pf.rng, -1, done_pf.in_think
                                ).first;
                            }
                            if (done_pf.want_logprobs) {
                                zako_logprobs::compute_cpu(
                                    h_batch_logits.data(), VOCAB_SIZE,
                                    static_cast<int>(first_tok), done_pf.top_logprobs, done_pf.last_lp);
                            }
                        }
                        done_pf.cur_tok = first_tok;
                        done_pf.sp.apply_think_budget(done_pf.in_think, done_pf.think_tokens_generated, done_pf.cur_tok);
                        done_pf.gen_counts[done_pf.cur_tok]++;
                        done_pf.recent_set.insert(done_pf.cur_tok);
                        done_pf.gen_cnt = 1;
                        done_pf.t_dec0 = std::chrono::high_resolution_clock::now();
                        std::string out_msg = emit_token(done_pf);
                        bool hit_stop = false;
                        for (auto st : done_pf.stops) if (done_pf.cur_tok == st) hit_stop = true;
                        if (hit_stop || done_pf.gen_cnt >= done_pf.max_new || done_pf.pos >= max_ctx_limit - 2) {
                            double pf_tps = (double)done_pf.prompt.size() / std::max(1e-9, done_pf.pf_s);
                            if (ipc_any) ipc_done(done_pf.id, done_pf.gen_cnt, done_pf.cached_tokens, pf_tps, 0, 1);
                            else out_msg += fmt_proto("DONE %s %d %.1f 0.0 cached_tokens=%d\n", done_pf.id.c_str(), done_pf.gen_cnt, pf_tps, done_pf.cached_tokens);
                            eng.release_slot_kv_pages(done_pf.slot);
                            eng.slot_scheduler.release_slot(done_pf.slot);
                            if (done_pf.slot >= 0 && done_pf.slot < Qwen4IQEngine::MAX_BATCH_SLOTS) eng.slot_df_valid[done_pf.slot] = false;
                        } else {
                            active.push_back(std::move(done_pf));
                            if (fair_prefill) pf_budget = std::min(pf_budget, prefill_cap());
                        }
                        proto_writer.push(std::move(out_msg));
                    } else {
                        if (fair_prefill && prefilling.size() > 1) {
                            prefilling.push_back(std::move(pr));
                            prefilling.pop_front();
                        }
                        break;
                    }
                }
                eng.flush_radix_telemetry_stdout([&](std::string line) { proto_writer.push(std::move(line)); });
                if (active.empty()) continue;
            }

            if (cancel_pending.load()) continue;
            // 1b. Pre-step dynamic KV page growth check (gracefully finish if shared pool is 100% full)
            if (eng.d_kv_page_table != nullptr) {
                std::vector<Req> runnable;
                runnable.reserve(active.size());
                auto t_chk = std::chrono::high_resolution_clock::now();
                std::string freed_msg;
                for (auto& r : active) {
                    if (!eng.ensure_slot_kv_pages(r.slot, r.pos + 1)) {
                        double dec_s = std::chrono::duration<double>(t_chk - r.t_dec0).count();
                        double pf_tps = (double)r.prompt.size() / std::max(1e-9, r.pf_s);
                        double dec_tps = (r.gen_cnt > 1 && dec_s > 0.0) ? ((double)(r.gen_cnt - 1) / dec_s) : 0.0;
                        if (ipc_any) ipc_done(r.id, r.gen_cnt, r.cached_tokens, pf_tps, dec_tps, 1);
                        else freed_msg += fmt_proto("DONE %s %d %.1f %.1f cached_tokens=%d\n", r.id.c_str(), r.gen_cnt, pf_tps, dec_tps, r.cached_tokens);
                        eng.release_slot_kv_pages(r.slot);
                        eng.slot_scheduler.release_slot(r.slot);
                        if (r.slot >= 0 && r.slot < Qwen4IQEngine::MAX_BATCH_SLOTS) eng.slot_df_valid[r.slot] = false;
                    } else {
                        if (r.slot >= 0 && r.slot < (int)eng.slot_kv_reserved_pages.size()) {
                            int cur_pg = eng.kv_pages_needed_for(r.pos + 1);
                            if (cur_pg > eng.slot_kv_reserved_pages[r.slot]) {
                                eng.slot_kv_reserved_pages[r.slot] = cur_pg;
                            }
                        }
                        runnable.push_back(std::move(r));
                    }
                }
                if (!freed_msg.empty()) proto_writer.push(std::move(freed_msg));
                eng.flush_radix_telemetry_stdout([&](std::string line) { proto_writer.push(std::move(line)); });
                active.swap(runnable);
                if (active.empty()) continue;
            }

            // 2a. DFlash2 Speculative Decode fast path: Single-slot (B=1) AND Batched Multi-Slot (B=2..max_slots)!
            if (allow_batch_dflash && active.size() == 1 && prefilling.empty()) {
                auto& r0 = active[0];
                bool pending_empty = true;
                if (r0.slot >= 0 && r0.slot < Qwen4IQEngine::MAX_BATCH_SLOTS && eng.slot_df_valid[r0.slot]) {
                    std::lock_guard<std::mutex> lk(q_mtx);
                    pending_empty = pending.empty();
                }
                bool hs_allow_df = spec_cutoff.should_spec(1);
                if (hs_allow_df && eng.use_hybridspec_adaptive) {
                    int ak = eng.adaptive_spec_ctrl.recommended_draft_k(1);
                    const auto verify_T_override =
                        zako::explicit_verify_T(eng.df_verify_T_explicit, eng.df_verify_T);
                    if (zako::adaptive_zero_draft(verify_T_override, ak)) {
                        hs_allow_df = false;
                    } else if (ak > 0) {
                        eng.df_verify_T = zako::adaptive_verify_T(verify_T_override, ak + 1, eng.max_verify_T);
                    }
                }
                const bool df_use_sample = r0.sp.needs_sampling(r0.in_think);
                const bool df_budget_safe = df_use_sample || !(r0.think_budget > 0 &&
                    (r0.in_think
                        ? (r0.think_tokens_generated + eng.df_verify_T > r0.think_budget)
                        : (r0.think_budget < eng.df_verify_T)));
                if (hs_allow_df && !r0.want_logprobs && r0.slot >= 0 && r0.slot < Qwen4IQEngine::MAX_BATCH_SLOTS && eng.slot_df_valid[r0.slot] && pending_empty &&
                    df_budget_safe && r0.pos + eng.df_verify_T < max_ctx_limit - 2 && r0.gen_cnt < r0.max_new) {
                    int64_t df_toks[Qwen4IQEngine::MAX_BATCH_SLOTS];
                    int max_acc = std::min(r0.max_new - r0.gen_cnt, max_ctx_limit - 2 - r0.pos);
                    const int used_vt_sb = eng.df_verify_T;
                    const bool run_df_tree = eng.use_dflash_tree && can_use_dflash_tree_slot(eng, r0.sp, r0.in_think, used_vt_sb);
                    auto t_df0 = std::chrono::high_resolution_clock::now();
                    int n_acc = run_df_tree
                        ? forward_slot_dflash_tree_step(
                            eng,
                            r0.slot, r0.pos, r0.cur_tok, max_acc, r0.stops,
                            r0.sp, r0.tree_rng_state, r0.gen_counts, r0.recent_set,
                            r0.in_think, r0.think_tokens_generated, df_toks)
                        : (df_use_sample
                            ? eng.forward_slot_dflash_step_sampled(
                                r0.slot, r0.pos, r0.cur_tok, max_acc, r0.stops,
                                r0.sp, r0.rng, r0.gen_counts, r0.recent_set,
                                r0.in_think, r0.think_tokens_generated, h_batch_logits, df_toks)
                            : eng.forward_slot_dflash_step(r0.slot, r0.pos, r0.cur_tok, max_acc, r0.stops, df_toks));
                    last_decode_tp = std::chrono::steady_clock::now();
                    if (cancelled(r0)) continue;
                    if (n_acc > 0) {
                        auto t_now = std::chrono::high_resolution_clock::now();
                        spec_cutoff.observe_spec(1, static_cast<float>(std::max(0, n_acc - 1)));
                        if (eng.use_hybridspec_adaptive) {
                            double df_ms = std::chrono::duration<double, std::milli>(t_now - t_df0).count();
                            eng.adaptive_spec_ctrl.observe(1, used_vt_sb - 1, n_acc, df_ms);
                        }
                        bool hit_stop = false;
                        r0.sp.thinking_token_budget = r0.think_budget;
                        const bool df_state_updated = run_df_tree || df_use_sample;
                        for (int k = 0; k < n_acc; ++k) {
                            r0.pos++;
                            r0.cur_tok = df_toks[k];
                            if (!df_state_updated) {
                                r0.sp.apply_think_budget(r0.in_think, r0.think_tokens_generated, r0.cur_tok);
                                r0.gen_counts[r0.cur_tok]++;
                                r0.recent_set.insert(r0.cur_tok);
                            }
                            r0.gen_cnt++;
                            proto_writer.push(emit_token(r0));
                            for (auto st : r0.stops) if (r0.cur_tok == st) hit_stop = true;
                        }
                        r0.df_steps++;
                        r0.df_acc_sum += n_acc;
                        if (hit_stop || r0.gen_cnt >= r0.max_new || r0.pos >= max_ctx_limit - 2) {
                            double dec_s = std::chrono::duration<double>(t_now - r0.t_dec0).count();
                            double pf_tps = (double)r0.prompt.size() / std::max(1e-9, r0.pf_s);
                            double dec_tps = (r0.gen_cnt > 1 && dec_s > 0.0) ? ((double)(r0.gen_cnt - 1) / dec_s) : 0.0;
                            double avg_acc = (r0.df_steps > 0) ? ((double)r0.df_acc_sum / (double)r0.df_steps) : 1.0;
                            if (ipc_any) ipc_done(r0.id, r0.gen_cnt, r0.cached_tokens, pf_tps, dec_tps, avg_acc);
                            else proto_writer.push(fmt_proto("DONE %s %d %.1f %.1f %.3f cached_tokens=%d\n", r0.id.c_str(), r0.gen_cnt, pf_tps, dec_tps, avg_acc, r0.cached_tokens));
                            eng.release_slot_kv_pages(r0.slot);
                            eng.slot_scheduler.release_slot(r0.slot);
                            eng.slot_df_valid[r0.slot] = false;
                            active.clear();
                            eng.rebalance_experts(6);
                        }
                            continue;
                    }
                }
            } else if (allow_batch_dflash && active.size() >= 2 && active.size() <= (size_t)eng.max_slots) {
                const int B_df = (int)active.size();
                bool hs_allow_df = spec_cutoff.should_spec(B_df);
                static const bool batch_invariant = []() {
                    const char* e = std::getenv("ZAKO_BATCH_INVARIANT");
                    return e && std::string(e) == "1";
                }();
                if (hs_allow_df && eng.use_hybridspec_adaptive && !batch_invariant) {
                    int ak = eng.adaptive_spec_ctrl.recommended_draft_k(B_df);
                    const auto verify_T_override =
                        zako::explicit_verify_T(eng.df_verify_T_explicit, eng.df_verify_T);
                    if (zako::adaptive_zero_draft(verify_T_override, ak)) {
                        hs_allow_df = false;
                    } else if (ak > 0) {
                        eng.df_verify_T = zako::adaptive_verify_T(verify_T_override, ak + 1, eng.max_verify_T);
                    }
                }
                const int vt = eng.df_verify_T;
                bool all_df_ready = hs_allow_df && (B_df * vt <= eng.max_verify_T) && (B_df * vt <= 256);
                for (int b = 0; b < B_df && all_df_ready; ++b) {
                    const auto& rb = active[b];
                    if (rb.slot < 0 || rb.slot >= Qwen4IQEngine::MAX_BATCH_SLOTS || !eng.slot_df_valid[rb.slot] ||
                        rb.pos + vt >= max_ctx_limit - 2 || rb.gen_cnt >= rb.max_new ||
                        rb.disable_lora != active[0].disable_lora) {
                        all_df_ready = false;
                    }
                }
                if (all_df_ready) {
                    int b_slots[Qwen4IQEngine::MAX_BATCH_SLOTS], b_pos[Qwen4IQEngine::MAX_BATCH_SLOTS], b_max_acc[Qwen4IQEngine::MAX_BATCH_SLOTS], b_n_acc[Qwen4IQEngine::MAX_BATCH_SLOTS];
                    int64_t b_anchors[Qwen4IQEngine::MAX_BATCH_SLOTS], b_out_toks[Qwen4IQEngine::MAX_BATCH_SLOTS * 8];
                    const std::vector<int64_t>* b_stops[Qwen4IQEngine::MAX_BATCH_SLOTS];
                    const Qwen4IQEngine::SamplingParams* b_sps[Qwen4IQEngine::MAX_BATCH_SLOTS];
                    std::mt19937_64* b_rngs[Qwen4IQEngine::MAX_BATCH_SLOTS];
                    std::unordered_map<int64_t, int>* b_gc[Qwen4IQEngine::MAX_BATCH_SLOTS];
                    std::unordered_set<int64_t>* b_rs[Qwen4IQEngine::MAX_BATCH_SLOTS];
                    bool* b_in_th[Qwen4IQEngine::MAX_BATCH_SLOTS];
                    int* b_th_gen[Qwen4IQEngine::MAX_BATCH_SLOTS];
                    uint64_t* b_tree_rngs[Qwen4IQEngine::MAX_BATCH_SLOTS];
                    for (int b = 0; b < B_df; ++b) {
                        auto& rb = active[b];
                        b_slots[b]     = rb.slot;
                        b_pos[b]       = rb.pos;
                        b_anchors[b]   = rb.cur_tok;
                        b_max_acc[b]   = std::min(rb.max_new - rb.gen_cnt, max_ctx_limit - 2 - rb.pos);
                        b_stops[b]     = &rb.stops;
                        b_sps[b]       = &rb.sp;
                        b_rngs[b]      = &rb.rng;
                        b_gc[b]        = &rb.gen_counts;
                        b_rs[b]        = &rb.recent_set;
                        b_in_th[b]     = &rb.in_think;
                        b_th_gen[b]    = &rb.think_tokens_generated;
                        b_tree_rngs[b] = &rb.tree_rng_state;
                    }
                    eng.shexp_lora.set_runtime_enabled(!active[0].disable_lora, eng.stream);
                    auto t_df0 = std::chrono::high_resolution_clock::now();
                    if (eng.forward_batch_dflash_step(
                            B_df, b_slots, b_pos, b_anchors, b_max_acc,
                            b_stops, b_sps, b_rngs, b_gc, b_rs, b_in_th, b_th_gen,
                            h_batch_logits, b_n_acc, b_out_toks, b_tree_rngs)) {
                        last_decode_tp = std::chrono::steady_clock::now();
                        std::vector<Req> still_active;
                        still_active.reserve(B_df);
                        auto t_now = std::chrono::high_resolution_clock::now();
                        {
                            int sum_acc = 0;
                            for (int b = 0; b < B_df; ++b) sum_acc += b_n_acc[b];
                            const float mean_draft_acc = std::max(0.0f, static_cast<float>(sum_acc) / static_cast<float>(B_df) - 1.0f);
                            spec_cutoff.observe_spec(B_df, mean_draft_acc);
                            if (eng.use_hybridspec_adaptive) {
                                int avg_acc_int = std::max(1, (sum_acc + B_df / 2) / B_df);
                                double df_ms = std::chrono::duration<double, std::milli>(t_now - t_df0).count();
                                eng.adaptive_spec_ctrl.observe(B_df, vt - 1, avg_acc_int, df_ms);
                            }
                        }
                        for (int b = 0; b < B_df; ++b) {
                            auto& rb = active[b];
                            if (cancelled(rb)) {
                                finish_cancel(rb);
                                continue;
                            }
                            int na = b_n_acc[b];
                            bool hit_stop = false;
                            for (int k = 0; k < na; ++k) {
                                rb.pos++;
                                rb.cur_tok = b_out_toks[(size_t)b * 8 + k];
                                rb.gen_cnt++;
                                proto_writer.push(emit_token(rb));
                                for (auto st : rb.stops) if (rb.cur_tok == st) hit_stop = true;
                            }
                            rb.df_steps++;
                            rb.df_acc_sum += na;
                            if (hit_stop || rb.gen_cnt >= rb.max_new || rb.pos >= max_ctx_limit - 2) {
                                double dec_s = std::chrono::duration<double>(t_now - rb.t_dec0).count();
                                double pf_tps = (double)rb.prompt.size() / std::max(1e-9, rb.pf_s);
                                double dec_tps = (rb.gen_cnt > 1 && dec_s > 0.0) ? ((double)(rb.gen_cnt - 1) / dec_s) : 0.0;
                                double avg_acc = (rb.df_steps > 0) ? ((double)rb.df_acc_sum / (double)rb.df_steps) : 1.0;
                                if (ipc_any) ipc_done(rb.id, rb.gen_cnt, rb.cached_tokens, pf_tps, dec_tps, avg_acc);
                                else proto_writer.push(fmt_proto("DONE %s %d %.1f %.1f %.3f cached_tokens=%d\n", rb.id.c_str(), rb.gen_cnt, pf_tps, dec_tps, avg_acc, rb.cached_tokens));
                                eng.release_slot_kv_pages(rb.slot);
                                eng.slot_scheduler.release_slot(rb.slot);
                                if (rb.slot >= 0 && rb.slot < Qwen4IQEngine::MAX_BATCH_SLOTS) eng.slot_df_valid[rb.slot] = false;
                            } else {
                                still_active.push_back(std::move(rb));
                            }
                        }
                            active.swap(still_active);
                        if (active.empty() && prefilling.empty()) eng.rebalance_experts(6);
                        continue;
                    }
                }
            }

            } // end if (!inflight_batch)

            // 2b. Zero-bubble batched decode: harvest in-flight step (or launch fresh), then immediately
            // pre-launch next GPU step BEFORE updating gen_counts/recent_set and pushing async stdout!
            auto t_ar0 = std::chrono::high_resolution_clock::now();
            int B = (int)active.size();
            int slots[Qwen4IQEngine::MAX_BATCH_SLOTS], pos[Qwen4IQEngine::MAX_BATCH_SLOTS];
            int64_t toks[Qwen4IQEngine::MAX_BATCH_SLOTS], out_toks[Qwen4IQEngine::MAX_BATCH_SLOTS];
            for (int b = 0; b < B; ++b) {
                slots[b] = active[b].slot;
                pos[b]   = active[b].pos;
                toks[b]  = active[b].cur_tok;
            }
            const bool harvested_decode = inflight_batch;
            if (inflight_batch) {
                eng.forward_batch_decode_sync();
                if (inflight_topk32) {
                    for (int b = 0; b < B; ++b) {
                        auto& r = active[b];
                        const float* tv = eng.h_io->lm_top32_v + (size_t)b * 32;
                        const int32_t* ti = eng.h_io->lm_top32_i + (size_t)b * 32;
                        if (r.sp.needs_sampling(r.in_think)) {
                            out_toks[b] = Qwen4IQEngine::sample_from_topk(
                                tv, ti, 32, r.gen_counts, r.recent_set, r.sp, r.rng, -1, r.in_think
                            ).first;
                        } else {
                            int best_j = 0;
                            for (int j = 1; j < 32; ++j) if (tv[j] > tv[best_j]) best_j = j;
                            out_toks[b] = (int64_t)ti[best_j];
                        }
                    }
                } else {
                    std::memcpy(out_toks, eng.h_io->batch_out_ids, (size_t)B * sizeof(int64_t));
                }
                inflight_batch = false;
                inflight_topk32 = false;
            } else {
                bool any_sample = false;
                bool all_gpu_top32 = eng.w_lm_head.is_s8tc;
                for (int b = 0; b < B; ++b) {
                    const bool need = active[b].want_logprobs || active[b].sp.needs_sampling(active[b].in_think);
                    if (need) {
                        any_sample = true;
                        if (active[b].want_logprobs || !Qwen4IQEngine::can_use_gpu_top32(true, eng.w_lm_head.is_s8tc, active[b].sp)) {
                            all_gpu_top32 = false;
                        }
                    }
                }
                {
                    bool b_lora_en[zako_lora::kMaxBatchSlots];
                    const int n_lora = std::min(B, zako_lora::kMaxBatchSlots);
                    for (int b = 0; b < n_lora; ++b) b_lora_en[b] = !active[b].disable_lora;
                    eng.shexp_lora.set_batch_enabled(b_lora_en, n_lora, eng.stream);
                }
                if (any_sample && all_gpu_top32) {
                    eng.forward_batch_decode_topk32(B, slots, toks, pos);
                    for (int b = 0; b < B; ++b) {
                        auto& r = active[b];
                        const float* tv = eng.h_io->lm_top32_v + (size_t)b * 32;
                        const int32_t* ti = eng.h_io->lm_top32_i + (size_t)b * 32;
                        if (r.sp.needs_sampling(r.in_think)) {
                            out_toks[b] = Qwen4IQEngine::sample_from_topk(
                                tv, ti, 32, r.gen_counts, r.recent_set, r.sp, r.rng, -1, r.in_think
                            ).first;
                        } else {
                            int best_j = 0;
                            for (int j = 1; j < 32; ++j) if (tv[j] > tv[best_j]) best_j = j;
                            out_toks[b] = (int64_t)ti[best_j];
                        }
                    }
                } else if (any_sample) {
                    if (h_batch_logits.size() < (size_t)B * (size_t)VOCAB_SIZE) {
                        h_batch_logits.resize((size_t)B * (size_t)VOCAB_SIZE);
                    }
                    eng.forward_batch_decode_logits(B, slots, toks, pos, h_batch_logits.data());
                    if (B > 1) {
                        std::vector<std::future<int64_t>> futs;
                        futs.reserve(B);
                        for (int b = 0; b < B; ++b) {
                            futs.push_back(std::async(std::launch::async, [&, b]() -> int64_t {
                                auto& r = active[b];
                                return eng.sample_from_full_logits(
                                    h_batch_logits.data() + (size_t)b * (size_t)VOCAB_SIZE,
                                    VOCAB_SIZE, r.gen_counts, r.recent_set, r.sp, r.rng, -1, r.in_think
                                ).first;
                            }));
                        }
                        for (int b = 0; b < B; ++b) out_toks[b] = futs[b].get();
                    } else {
                        auto& r = active[0];
                        out_toks[0] = eng.sample_from_full_logits(
                            h_batch_logits.data(), VOCAB_SIZE,
                            r.gen_counts, r.recent_set, r.sp, r.rng, -1, r.in_think
                        ).first;
                    }
                    for (int b = 0; b < B; ++b) {
                        if (active[b].want_logprobs) {
                            zako_logprobs::compute_cpu(
                                h_batch_logits.data() + (size_t)b * (size_t)VOCAB_SIZE,
                                VOCAB_SIZE, static_cast<int>(out_toks[b]),
                                active[b].top_logprobs, active[b].last_lp);
                        }
                    }
                } else {
                    eng.forward_batch_decode(B, slots, toks, pos, out_toks);
                }
            }
            // Refresh the decode origin only when this iteration retired a decode
            // step (harvested in-flight work or ran one synchronously); a launch
            // with no completed decode must not restart the decode bound.
            if (harvested_decode || B > 0) last_decode_tp = std::chrono::steady_clock::now();
            if (allow_batch_dflash) {
                eng.commit_batch_decode_dflash_taps(B, slots, pos);
            }

            // Fast state advance & stop detection (defer gen_counts/recent_set + stdout formatting until AFTER next GPU launch!)
            struct EmitRec {
                std::string id;
                int64_t tok = 0;
                bool is_done = false;
                bool in_think = false;
                bool has_lp = false;
                zako_ipc::ZkipUdsClient::TokLogprobEntry lp{};
                int gen_cnt = 0;
                int cached_tokens = 0;
                double pf_tps = 0.0;
                double dec_tps = 0.0;
                double avg_acc = 1.0;
            };
            std::vector<EmitRec> emit_recs;
            emit_recs.reserve(B);
            std::vector<Req> still_active;
            still_active.reserve(B);
            auto t_now = std::chrono::high_resolution_clock::now();
            if (allow_batch_dflash) {
                spec_cutoff.observe_ar(B);
            }
            if (eng.use_hybridspec_adaptive) {
                double ar_ms = std::chrono::duration<double, std::milli>(t_now - t_ar0).count();
                eng.adaptive_spec_ctrl.observe_ar(B, ar_ms);
            }
            for (int b = 0; b < B; ++b) {
                auto& r = active[b];
                if (cancelled(r)) {
                    finish_cancel(r);
                    continue;
                }
                r.pos++;
                r.cur_tok = out_toks[b];
                r.sp.apply_think_budget(r.in_think, r.think_tokens_generated, r.cur_tok);
                r.gen_cnt++;
                EmitRec er;
                er.id = r.id;
                er.tok = r.cur_tok;
                er.in_think = r.emit_think = r.in_think;
                er.has_lp = r.want_logprobs;
                if (r.want_logprobs) er.lp = r.last_lp;
                bool hit_stop = false;
                for (auto st : r.stops) if (r.cur_tok == st) hit_stop = true;
                if (hit_stop || r.gen_cnt >= r.max_new || r.pos >= max_ctx_limit - 2) {
                    double dec_s = std::chrono::duration<double>(t_now - r.t_dec0).count();
                    er.is_done = true;
                    er.gen_cnt = r.gen_cnt;
                    er.cached_tokens = r.cached_tokens;
                    er.pf_tps  = (double)r.prompt.size() / std::max(1e-9, r.pf_s);
                    er.dec_tps = (r.gen_cnt > 1 && dec_s > 0.0) ? ((double)(r.gen_cnt - 1) / dec_s) : 0.0;
                    er.avg_acc = (r.df_steps > 0) ? ((double)r.df_acc_sum / (double)r.df_steps) : 1.0;
                    eng.release_slot_kv_pages(r.slot);
                    eng.slot_scheduler.release_slot(r.slot);
                    if (r.slot >= 0 && r.slot < Qwen4IQEngine::MAX_BATCH_SLOTS) eng.slot_df_valid[r.slot] = false;
                } else {
                    still_active.push_back(std::move(r));
                }
                emit_recs.push_back(std::move(er));
            }
            active.swap(still_active);

            // Pre-launch next GPU decode step immediately when no arrivals/prefills/KV-pressure block us!
            if (!(ipc_any && quit_flag.load()) && !active.empty() && prefilling.empty() &&
                !cancel_pending.load() && pending_count.load(std::memory_order_acquire) == 0) {
                const int next_B = (int)active.size();
                const bool next_wants_spec = allow_batch_dflash && spec_cutoff.should_spec(next_B);
                bool kv_safe = !next_wants_spec && ((eng.d_kv_page_table == nullptr) || (eng.kv_total_free_and_expandable_pages() >= next_B));
                bool next_any_sample = false;
                bool next_all_gpu_top32 = eng.w_lm_head.is_s8tc;
                for (int b = 0; b < next_B; ++b) {
                    const bool need = active[b].want_logprobs || active[b].sp.needs_sampling(active[b].in_think);
                    if (need) {
                        next_any_sample = true;
                        if (active[b].want_logprobs || !Qwen4IQEngine::can_use_gpu_top32(true, eng.w_lm_head.is_s8tc, active[b].sp)) {
                            next_all_gpu_top32 = false;
                        }
                    }
                }
                if (kv_safe && (!next_any_sample || next_all_gpu_top32)) {
                    int next_slots[Qwen4IQEngine::MAX_BATCH_SLOTS], next_pos[Qwen4IQEngine::MAX_BATCH_SLOTS];
                    int64_t next_toks[Qwen4IQEngine::MAX_BATCH_SLOTS];
                    for (int b = 0; b < next_B; ++b) {
                        next_slots[b] = active[b].slot;
                        next_pos[b]   = active[b].pos;
                        next_toks[b]  = active[b].cur_tok;
                        if (eng.d_kv_page_table != nullptr && active[b].slot >= 0 &&
                            active[b].slot < (int)eng.slot_kv_reserved_pages.size()) {
                            int cur_pg = eng.kv_pages_needed_for(active[b].pos + 1);
                            if (cur_pg > eng.slot_kv_reserved_pages[active[b].slot]) {
                                eng.slot_kv_reserved_pages[active[b].slot] = cur_pg;
                            }
                        }
                    }
                    const bool next_topk32 = (next_any_sample && next_all_gpu_top32);
                    {
                        bool next_lora_en[zako_lora::kMaxBatchSlots];
                        const int n_lora = std::min(next_B, zako_lora::kMaxBatchSlots);
                        for (int b = 0; b < n_lora; ++b) next_lora_en[b] = !active[b].disable_lora;
                        eng.shexp_lora.set_batch_enabled(next_lora_en, n_lora, eng.stream);
                    }
                    eng.forward_batch_decode_launch(next_B, next_slots, next_toks, next_pos, next_topk32);
                    inflight_batch = true;
                    inflight_topk32 = next_topk32;
                }
            }

            // Overlapped CPU bookkeeping (executes concurrently with in-flight GPU step t+1!)
            for (auto& r : active) {
                r.gen_counts[r.cur_tok]++;
                r.recent_set.insert(r.cur_tok);
            }
            std::string proto_batch;
            proto_batch.reserve(emit_recs.size() * 48);
            for (const auto& er : emit_recs) {
                if (ipc_any) {
                    ipc_token(er.id, er.tok, er.in_think, er.has_lp ? &er.lp : nullptr);
                    if (er.is_done) ipc_done(er.id, er.gen_cnt, er.cached_tokens, er.pf_tps, er.dec_tps, er.avg_acc);
                    continue;
                }
                proto_batch += fmt_proto("TOK %s %lld\n", er.id.c_str(), (long long)er.tok);
                if (er.is_done) {
                    proto_batch += fmt_proto("DONE %s %d %.1f %.1f %.3f cached_tokens=%d\n",
                                             er.id.c_str(), er.gen_cnt, er.pf_tps, er.dec_tps, er.avg_acc, er.cached_tokens);
                }
            }
            proto_writer.push(std::move(proto_batch));
            if (!inflight_batch && active.empty() && prefilling.empty()) eng.rebalance_experts(6);
        }
        if (reader.joinable()) reader.join();
        proto_writer.shutdown();
        return 0;
    }

    if (serve_stdin) {
        std::vector<int64_t> w_ids = {9707, 1879};
        double wp = 0.0, wd = 0.0, wa = 1.0;
        eng.generate_nospec(w_ids, 4, stop_ids, wp, wd, false);
        if (eng.has_dflash) eng.generate_spec(w_ids, 8, stop_ids, true, wp, wd, wa, false);
        if (saved_proto_stdout_fd >= 0) {
            fflush(stdout);
            dup2(saved_proto_stdout_fd, STDOUT_FILENO);
            close(saved_proto_stdout_fd);
            saved_proto_stdout_fd = -1;
        }
        printf("READY\n");
        fflush(stdout);
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line == "QUIT") break;
            if (line == "CANCEL") continue;
            if (line.rfind("FREEZE_RESIDENCY ", 0) == 0) {
                bool fr = (atoi(line.c_str() + 17) != 0);
                eng.use_dynamic_residency = !fr;
                eng.use_stage_decode_cache = !fr;
                if (fr) eng.evict_stage_decode_cache();
                else    eng.populate_stage_decode_cache();
                printf("OK\n"); fflush(stdout);
                continue;
            }
            std::istringstream iss(line);
            std::string cmd, req_mode, req_stops_str, req_ids_str;
            int req_max_new = 512;
            if (!(iss >> cmd >> req_mode >> req_max_new >> req_stops_str >> req_ids_str) || cmd != "GEN") {
                printf("ERR bad_request\n");
                fflush(stdout);
                continue;
            }
            auto req_prompt = parse_i64_csv(req_ids_str);
            if (req_prompt.empty()) {
                printf("ERR empty_prompt\n");
                fflush(stdout);
                continue;
            }
            char ctx_err[256] = {};
            if (!bw_contract::HardwareProfile::validate_context_bounds((int)req_prompt.size(), req_max_new, eng.max_seq, false, ctx_err, sizeof(ctx_err))) {
                printf("ERR context_overflow %zu %d %s\n", req_prompt.size(), eng.max_seq, ctx_err);
                fflush(stdout);
                continue;
            }
            int avail = eng.max_seq - (int)req_prompt.size() - 16;
            if (req_max_new < 1) req_max_new = 1;
            if (req_max_new > avail) req_max_new = avail;
            auto req_stops = (req_stops_str == "-" || req_stops_str == "none") ? std::vector<int64_t>{} : parse_i64_csv(req_stops_str);
            Qwen4IQEngine::SamplingParams sp;
            std::string kv_tok;
            while (iss >> kv_tok) {
                auto eq = kv_tok.find('=');
                if (eq == std::string::npos) continue;
                std::string k = kv_tok.substr(0, eq);
                std::string v = kv_tok.substr(eq + 1);
                try {
                    if      (k == "temp")       sp.temperature        = std::max(0.0f, std::stof(v));
                    else if (k == "think_temp")   { float tv = std::stof(v); sp.think_temperature = std::isnan(tv) ? -1.0f : tv; }
                    else if (k == "in_think")     sp.start_in_think        = (v == "1" || v == "true") ? 1 : 0;
                    else if (k == "think_budget") sp.thinking_token_budget = std::max(0, std::stoi(v));
                    else if (k == "top_p")      sp.top_p              = std::stof(v);
                    else if (k == "top_k")      sp.top_k              = std::max(0, std::stoi(v));
                    else if (k == "min_p")      sp.min_p              = std::max(0.0f, std::min(1.0f, std::stof(v)));
                    else if (k == "pres")  sp.presence_penalty   = std::stof(v);
                    else if (k == "freq")  sp.frequency_penalty  = std::stof(v);
                    else if (k == "rep")   sp.repetition_penalty = std::stof(v);
                    else if (k == "seed")  sp.seed               = std::stoull(v);
                } catch (...) {}
            }
            auto check_stdin_cancel = [&]() -> bool {
                bool has_data = (std::cin.rdbuf()->in_avail() > 0);
                if (!has_data) {
                    struct pollfd pfd;
                    pfd.fd = STDIN_FILENO;
                    pfd.events = POLLIN;
                    pfd.revents = 0;
                    has_data = (poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN));
                }
                if (has_data) {
                    int ch = std::cin.peek();
                    if (ch == 'C') {
                        std::string cline;
                        std::getline(std::cin, cline);
                        if (!cline.empty() && cline.back() == '\r') cline.pop_back();
                        if (cline == "CANCEL") return true;
                    }
                }
                return false;
            };
            double pf_s = 1e-9, dec_s = 1e-9, avg_acc = 1.0;
            std::vector<int64_t> out;
            if (req_mode == "nospec" || (req_mode != "lookup" && !eng.has_dflash)) {
                out = eng.generate_nospec(req_prompt, req_max_new, req_stops, pf_s, dec_s, true, sp, check_stdin_cancel);
            } else if (req_mode == "lookup") {
                out = eng.generate_spec(req_prompt, req_max_new, req_stops, true, pf_s, dec_s, avg_acc, true, false, sp, false, check_stdin_cancel);
            } else {
                bool use_pl = (req_mode == "hybrid");
                bool strict_hc = (req_mode == "hybrid-copy") || (std::getenv("QWEN4_HYBRID_COPY") != nullptr);
                out = eng.generate_spec(req_prompt, req_max_new, req_stops, use_pl, pf_s, dec_s, avg_acc, true, strict_hc, sp, true, check_stdin_cancel);
            }
            double pf_tps = (pf_s > 0.0) ? ((double)req_prompt.size() / pf_s) : 0.0;
            double dec_tps = (out.size() > 1 && dec_s > 0.0) ? ((double)(out.size() - 1) / dec_s) : 0.0;
            printf("DONE %zu %.1f %.1f %.3f cached_tokens=%u\n", out.size(), pf_tps, dec_tps, avg_acc, eng.last_cached_tokens);
            fflush(stdout);
            eng.rebalance_experts(6);
        }
        return 0;
    }

    std::vector<std::vector<int64_t>> prompts;
    if (!ids_file.empty()) {
        std::ifstream ifs(ids_file);
        if (!ifs) { fprintf(stderr, "Cannot open ids-file %s\n", ids_file.c_str()); return 1; }
        std::string line;
        while (std::getline(ifs, line)) {
            if (!line.empty()) prompts.push_back(parse_i64_csv(line));
        }
    } else if (!ids_list_str.empty()) {
        std::stringstream ss(ids_list_str);
        std::string item;
        while (std::getline(ss, item, ';')) {
            if (!item.empty()) prompts.push_back(parse_i64_csv(item));
        }
    } else {
        prompts.push_back(parse_i64_csv(ids_str));
    }

    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        const auto& pr = prompts[pi];
        int eff_max_new = max_new;
        char ctx_err[256] = {};
        if (!bw_contract::HardwareProfile::validate_context_bounds((int)pr.size(), eff_max_new, eng.max_seq, false, ctx_err, sizeof(ctx_err))) {
            fprintf(stderr, "ERROR: context_overflow: %s\n", ctx_err);
            return 2;
        }
        int cli_avail = eng.max_seq - (int)pr.size() - 16;
        if (eff_max_new > cli_avail) eff_max_new = cli_avail;
        printf("=== PROMPT_IDX %zu (%zu tokens, max_new=%d) ===\n", pi, pr.size(), eff_max_new);
        if (mode == "verify-rollback") {
            bool ok = eng.verify_state_rollback_integrity(pr, eff_max_new);
            return ok ? 0 : 3;
        }
        std::vector<int64_t> ns_out, df_out;
        if (mode == "nospec" || mode == "both" || mode == "hybrid-both" || mode == "hybrid-copy-both") {
            double pf_s = 0, dec_s = 0;
            ns_out = eng.generate_nospec(pr, eff_max_new, stop_ids, pf_s, dec_s, false, cli_sp);
            double dec_tps = (ns_out.size() > 1) ? ((ns_out.size() - 1) / dec_s) : 0.0;
            printf("[NOSPEC]  %zu tokens | %.1f tok/s | prefill=%.1f tok/s (ttft=%.3fs) | first 16 ids:",
                   ns_out.size(), dec_tps, pr.size() / pf_s, pf_s);
            for (size_t k = 0; k < std::min<size_t>(16, ns_out.size()); ++k) printf(" %lld", (long long)ns_out[k]);
            printf("\nALL_NOSPEC_IDS:");
            for (size_t k = 0; k < ns_out.size(); ++k) printf("%s%lld", k ? "," : "", (long long)ns_out[k]);
            printf("\n");
        }
        if (mode == "lookup") {
            double pf_s = 0, dec_s = 0, avg_acc = 1.0;
            df_out = eng.generate_spec(pr, eff_max_new, stop_ids, true, pf_s, dec_s, avg_acc, false, false, cli_sp, false);
            double dec_tps = (df_out.size() > 1) ? ((df_out.size() - 1) / dec_s) : 0.0;
            printf("[LOOKUP] %zu tokens | %.1f tok/s | avg_accept=%.3f | prefill=%.1f tok/s (ttft=%.3fs) | first 16 ids:",
                   df_out.size(), dec_tps, avg_acc, pr.size() / pf_s, pf_s);
            for (size_t k = 0; k < std::min<size_t>(16, df_out.size()); ++k) printf(" %lld", (long long)df_out[k]);
            printf("\nALL_DFLASH2_IDS:");
            for (size_t k = 0; k < df_out.size(); ++k) printf("%s%lld", k ? "," : "", (long long)df_out[k]);
            printf("\n");
        }
        if ((mode == "dflash" || mode == "dflash2" || mode == "hybrid" || mode == "hybrid-copy" || mode == "both" || mode == "hybrid-both" || mode == "hybrid-copy-both") && eng.has_dflash) {
            double pf_s = 0, dec_s = 0, avg_acc = 1.0;
            bool use_pl = (mode == "hybrid" || mode == "hybrid-both");
            bool strict_hc = (mode == "hybrid-copy" || mode == "hybrid-copy-both");
            df_out = eng.generate_spec(pr, eff_max_new, stop_ids, use_pl, pf_s, dec_s, avg_acc, false, strict_hc, cli_sp, true);
            double dec_tps = (df_out.size() > 1) ? ((df_out.size() - 1) / dec_s) : 0.0;
            printf("[%s] %zu tokens | %.1f tok/s | avg_accept=%.3f | prefill=%.1f tok/s (ttft=%.3fs) | first 16 ids:",
                   strict_hc ? "HYBRID-COPY" : (use_pl ? "HYBRID" : "DFLASH2"), df_out.size(), dec_tps, avg_acc, pr.size() / pf_s, pf_s);
            for (size_t k = 0; k < std::min<size_t>(16, df_out.size()); ++k) printf(" %lld", (long long)df_out[k]);
            printf("\nALL_DFLASH2_IDS:");
            for (size_t k = 0; k < df_out.size(); ++k) printf("%s%lld", k ? "," : "", (long long)df_out[k]);
            printf("\n");
        }
        if ((mode == "both" || mode == "hybrid-both" || mode == "hybrid-copy-both") && !ns_out.empty() && !df_out.empty()) {
            size_t n = std::min(ns_out.size(), df_out.size());
            size_t match = 0;
            while (match < n && ns_out[match] == df_out[match]) match++;
            printf("[PARITY]  %zu/%zu exact match (%s)\n", match, n, (match == n && ns_out.size() == df_out.size()) ? "0-DIFF PASS" : "DIFF");
        }
        fflush(stdout);
    }
    if (!dump_prof.empty()) eng.dump_expert_profile(dump_prof);
    return 0;
}
