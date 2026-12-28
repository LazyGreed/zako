#include "zako_gemma4_types.cuh"
#include "zako_gemma4_loader.cuh"
#include "zako_gemma4_kv.cuh"
#include "zako_gemma4_forward.cuh"
#include "zako_gemma4_sampling.cuh"
#include "zako_gemma4_serve.cuh"
#include "../include/zako_ipc_uds.hpp"

namespace gemma4 {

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
        "  --vision <path>      Optional .g4vis multimodal vision encoder checkpoint\n"
        "  --tokenizer <path>   Optional tokenizer.json path for GPU JSON grammar\n"
        "  --kv <fp8|bf16|turbo4|turbo3> KV cache precision (default: fp8)\n"
        "  --keep-l0-k          Keep layer 0 KV in BF16 when quantized (KeepL0, no-op in bf16)\n"
        "  --max-seq <int>      Maximum sequence length (default: 8192)\n"
        "  --mode <str>         Decode mode: nospec|spec|auto (default: auto)\n"
        "  --gamma <int>        Speculative draft length (default: 4)\n"
        "  --temp <float>       Default sampling temperature (default: 0.0)\n"
        "  --grammar <mode>     Default grammar: none|json_object|json_value\n"
        "  --schema-keys <csv>  Optional allowed JSON object keys (comma-separated)\n"
        "  --serve-stdin        Run persistent READY/GEN/T/DONE/QUIT stdin server\n"
        "  --serve-batch        Run multi-slot ADD/TOK/DONE/CANCEL batch stdin server\n"
        "  --ipc-uds <path>     Run binary ZKIP v1 Unix Domain Socket server\n"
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
    std::string vision_path;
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
    bool        keep_l0_k    = false;
    std::string ipc_uds_path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (a == "--assistant" && i + 1 < argc) {
            assistant_path = argv[++i];
        } else if (a == "--vision" && i + 1 < argc) {
            vision_path = argv[++i];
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
            default_sp.has_seed = true;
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
        } else if (a == "--ipc-uds" && i + 1 < argc) {
            ipc_uds_path = argv[++i];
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
        } else if (a == "--keep-l0-k") {
            keep_l0_k = true;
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

    gemma4::KvFormat kv_fmt = gemma4::KvFormat::FP8;
    if (!gemma4::parse_kv_format(kv_mode, kv_fmt)) {
        std::fprintf(stderr, "[zako-gemma4] Unsupported --kv mode: %s (expected fp8, bf16, turbo4, or turbo3)\n", kv_mode.c_str());
        return 1;
    }
    if (lm_head_mode != "q4" && lm_head_mode != "bf16") {
        std::fprintf(stderr, "[zako-gemma4] Unsupported --lm-head mode: %s (expected q4 or bf16)\n", lm_head_mode.c_str());
        return 1;
    }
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
    engine.keep_l0_k = keep_l0_k && (kv_fmt != gemma4::KvFormat::BF16);
    if (!tokenizer_arg.empty()) {
        engine.tokenizer_path = tokenizer_arg;
    }
    if (!engine.load(model_path, assistant_path, max_seq, kv_fmt, use_q4_lmhead,
                     max_slots, max_parked_slots, !vision_path.empty())) {
        return 1;
    }

    if (!vision_path.empty()) {
        auto vis = std::make_unique<gemma4::Gemma4VisionEncoder>();
        std::string vis_err;
        if (!vis->load(vision_path, engine.stream, &vis_err)) {
            std::fprintf(stderr, "[zako-gemma4] Failed to load --vision %s: %s\n",
                         vision_path.c_str(), vis_err.c_str());
            return 1;
        }
        if (vis->config().proj_out_dim != engine.cfg.hidden_size) {
            std::fprintf(stderr,
                         "[zako-gemma4] Vision proj_out_dim (%d) != text hidden_size (%d)\n",
                         vis->config().proj_out_dim, engine.cfg.hidden_size);
            return 1;
        }
        std::fprintf(stderr,
                     "[zako-gemma4] Vision encoder loaded: %s (%.2f MiB, unified=%d, layers=%d, proj_out=%d, img_tok=%d, supports_audio=%d)\n",
                     vision_path.c_str(),
                     static_cast<double>(vis->gpu_weight_bytes()) / (1024.0 * 1024.0),
                     vis->is_unified() ? 1 : 0,
                     vis->config().num_layers,
                     vis->config().proj_out_dim,
                     vis->config().image_token_id,
                     vis->supports_audio() ? 1 : 0);
        engine.vision = std::move(vis);
    }

    if (!ipc_uds_path.empty()) {
        zako_ipc::ZkipUdsServer server;
        if (!server.listen_path(ipc_uds_path)) {
            std::fprintf(stderr, "[zako-gemma4] Failed to bind --ipc-uds %s\n", ipc_uds_path.c_str());
            return 1;
        }
        std::fprintf(stderr, "[zako-gemma4] ZKIP v1 UDS listening: %s\n", ipc_uds_path.c_str());
        zako_ipc::ZkipUdsClient client;
        if (!server.accept_client(client)) {
            std::fprintf(stderr, "[zako-gemma4] Failed to accept on --ipc-uds %s\n", ipc_uds_path.c_str());
            return 1;
        }
        uint32_t caps = 0u;
        if (engine.has_assistant) caps |= 1u;
        if (engine.vision && engine.vision->is_loaded()) caps |= 2u;
        if (engine.max_batch_slots > 1) {
            if (!client.send_ready(0, static_cast<uint32_t>(engine.max_batch_slots),
                                   static_cast<uint32_t>(engine.max_seq), caps)) {
                return 1;
            }
            return engine.run_serve_batch(default_sp, &client);
        }
        if (!client.send_ready(0, 1u, static_cast<uint32_t>(engine.max_seq), caps)) {
            return 1;
        }

        auto unlink_vis_shm_safe = [](const std::string& raw) {
            std::string clean = gemma4::vis_detail::sanitize_shm_name(raw);
            if (!clean.empty()) {
                std::string unlink_name = "/" + clean;
                ::shm_unlink(unlink_name.c_str());
            }
        };
        auto unlink_shm_list = [&](const std::string& raw_list) {
            size_t start = 0;
            while (start <= raw_list.size()) {
                size_t bar = raw_list.find('|', start);
                std::string tok = (bar == std::string::npos)
                    ? raw_list.substr(start)
                    : raw_list.substr(start, bar - start);
                if (!tok.empty()) unlink_vis_shm_safe(tok);
                if (bar == std::string::npos) break;
                start = bar + 1;
            }
        };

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
            if (areq.prompt_ids.empty() || static_cast<int>(areq.prompt_ids.size()) >= engine.max_seq) {
                if (!areq.vis_shm.empty()) unlink_shm_list(areq.vis_shm);
                if (!client.send_err(hdr.req_id, 3u, "invalid_prompt_length")) break;
                continue;
            }
            if (std::any_of(areq.prompt_ids.begin(), areq.prompt_ids.end(),
                            [&](uint32_t id) { return id >= static_cast<uint32_t>(engine.cfg.vocab_size); })) {
                if (!areq.vis_shm.empty()) unlink_shm_list(areq.vis_shm);
                if (!client.send_err(hdr.req_id, 3u, "invalid_prompt_token")) break;
                continue;
            }

            std::vector<int32_t> pids;
            pids.reserve(areq.prompt_ids.size());
            for (uint32_t id : areq.prompt_ids) pids.push_back(static_cast<int32_t>(id));
            std::unordered_set<int32_t> stops;
            if (areq.stop_ids.empty()) {
                stops.insert(engine.cfg.eos_token_id);
                stops.insert(engine.cfg.eot_token_id);
            } else {
                for (uint32_t id : areq.stop_ids) stops.insert(static_cast<int32_t>(id));
            }

            gemma4::Gemma4Engine::SamplingParams req_sp = default_sp;
            req_sp.temp  = areq.hdr.temperature;
            req_sp.top_p = areq.hdr.top_p;
            req_sp.top_k = static_cast<int>(areq.hdr.top_k);
            req_sp.min_p = areq.hdr.min_p;
            req_sp.pres  = areq.hdr.presence_penalty;
            req_sp.freq  = areq.hdr.frequency_penalty;
            req_sp.rep             = areq.hdr.repetition_penalty;
            req_sp.seed            = areq.hdr.seed;
            req_sp.has_seed        = (areq.hdr.seed != 0ULL);
            req_sp.think_budget    = static_cast<int>(areq.hdr.think_budget);
            req_sp.starts_in_think = (hdr.flags & zako_ipc::FLAG_IN_THINK) != 0u;
            req_sp.grammar_mode = zako_grammar::grammar_mode_from_u8(areq.hdr.grammar_mode);
            if (!areq.schema_keys.empty()) {
                gemma4::Gemma4Engine::parse_csv_strings(areq.schema_keys, req_sp.schema_keys);
            }

            std::string ipc_vis_shm;
            std::string ipc_aud_shm;
            if (!areq.vis_shm.empty()) {
                size_t start = 0;
                while (start <= areq.vis_shm.size()) {
                    size_t bar = areq.vis_shm.find('|', start);
                    std::string tok = (bar == std::string::npos)
                        ? areq.vis_shm.substr(start)
                        : areq.vis_shm.substr(start, bar - start);
                    if (!tok.empty()) {
                        std::string clean = gemma4::vis_detail::sanitize_shm_name(tok);
                        if (clean.rfind("zako_aud_", 0) == 0) {
                            ipc_aud_shm = tok;
                        } else {
                            ipc_vis_shm = tok;
                        }
                    }
                    if (bar == std::string::npos) break;
                    start = bar + 1;
                }
            }

            __nv_bfloat16* d_vis_emb = nullptr;
            int n_vis = 0;
            gemma4::VisionPrefillPlan plan;
            const bool has_vision = !ipc_vis_shm.empty();
            if (has_vision) {
                if (!engine.vision || !engine.vision->is_loaded()) {
                    unlink_vis_shm_safe(ipc_vis_shm);
                    if (!ipc_aud_shm.empty()) unlink_vis_shm_safe(ipc_aud_shm);
                    if (!client.send_err(hdr.req_id, 4u, "vision_not_loaded")) break;
                    continue;
                }
                gemma4::VisionShmPacket vis_pkt;
                std::string vis_err;
                if (!engine.vision->read_vis_shm(ipc_vis_shm, vis_pkt, &vis_err)) {
                    if (!ipc_aud_shm.empty()) unlink_vis_shm_safe(ipc_aud_shm);
                    std::fprintf(stderr, "[zako-gemma4] read_vis_shm failed: %s\n", vis_err.c_str());
                    if (!client.send_err(hdr.req_id, 5u, "vision_shm_error")) break;
                    continue;
                }
                if (!plan.prepare(pids, vis_pkt, engine.vision->config(), engine.max_seq, engine.chunk_cap)) {
                    if (!ipc_aud_shm.empty()) unlink_vis_shm_safe(ipc_aud_shm);
                    if (!client.send_err(hdr.req_id, 5u, "invalid_vision_span")) break;
                    continue;
                }
                const int est_vis = vis_pkt.total_soft_tokens(engine.vision->config().pooling_kernel_size);
                if (est_vis > 0) {
                    const size_t vis_bytes = static_cast<size_t>(est_vis) *
                                             static_cast<size_t>(engine.cfg.hidden_size) * sizeof(__nv_bfloat16);
                    if (cudaMalloc(&d_vis_emb, vis_bytes) != cudaSuccess) {
                        if (!ipc_aud_shm.empty()) unlink_vis_shm_safe(ipc_aud_shm);
                        if (!client.send_err(hdr.req_id, 6u, "vision_oom")) break;
                        continue;
                    }
                    if (!engine.vision->encode(vis_pkt, d_vis_emb, n_vis, engine.stream, &vis_err)) {
                        cudaFree(d_vis_emb);
                        d_vis_emb = nullptr;
                        if (!ipc_aud_shm.empty()) unlink_vis_shm_safe(ipc_aud_shm);
                        std::fprintf(stderr, "[zako-gemma4] vision encode failed: %s\n", vis_err.c_str());
                        if (!client.send_err(hdr.req_id, 7u, "vision_encode_failed")) break;
                        continue;
                    }
                }
                engine.active_vis_emb    = d_vis_emb;
                engine.active_vis_n      = n_vis;
                engine.active_vis_offset = 0;
            }

            __nv_bfloat16* d_aud_emb = nullptr;
            int n_aud = 0;
            const bool has_audio = !ipc_aud_shm.empty();
            if (has_audio) {
                auto drop_vis_on_err = [&]() {
                    if (d_vis_emb != nullptr) {
                        CUDA_CHECK(cudaStreamSynchronize(engine.stream));
                        cudaFree(d_vis_emb);
                        d_vis_emb = nullptr;
                    }
                    engine.active_vis_emb    = nullptr;
                    engine.active_vis_n      = 0;
                    engine.active_vis_offset = 0;
                };
                if (!engine.vision || !engine.vision->supports_audio()) {
                    unlink_vis_shm_safe(ipc_aud_shm);
                    drop_vis_on_err();
                    if (!client.send_err(hdr.req_id, 8u, "audio_not_loaded")) break;
                    continue;
                }
                gemma4::AudioShmPacket aud_pkt;
                std::string aud_err;
                if (!engine.vision->read_aud_shm(ipc_aud_shm, aud_pkt, &aud_err)) {
                    drop_vis_on_err();
                    std::fprintf(stderr, "[zako-gemma4] read_aud_shm failed: %s\n", aud_err.c_str());
                    if (!client.send_err(hdr.req_id, 9u, "audio_shm_error")) break;
                    continue;
                }
                const int est_aud = aud_pkt.total_tokens;
                if (est_aud > 0) {
                    const size_t aud_bytes = static_cast<size_t>(est_aud) *
                                             static_cast<size_t>(engine.cfg.hidden_size) * sizeof(__nv_bfloat16);
                    if (cudaMalloc(&d_aud_emb, aud_bytes) != cudaSuccess) {
                        drop_vis_on_err();
                        if (!client.send_err(hdr.req_id, 10u, "audio_oom")) break;
                        continue;
                    }
                    if (!engine.vision->encode_audio(aud_pkt, d_aud_emb, n_aud, engine.stream, &aud_err)) {
                        cudaFree(d_aud_emb);
                        d_aud_emb = nullptr;
                        drop_vis_on_err();
                        std::fprintf(stderr, "[zako-gemma4] audio encode failed: %s\n", aud_err.c_str());
                        if (!client.send_err(hdr.req_id, 11u, "audio_encode_failed")) break;
                        continue;
                    }
                }
                engine.active_aud_emb    = d_aud_emb;
                engine.active_aud_n      = n_aud;
                engine.active_aud_offset = 0;
            }

            auto cleanup_vision = [&]() {
                if (has_vision || has_audio) {
                    engine.active_vis_emb    = nullptr;
                    engine.active_vis_n      = 0;
                    engine.active_vis_offset = 0;
                    engine.active_aud_emb    = nullptr;
                    engine.active_aud_n      = 0;
                    engine.active_aud_offset = 0;
                    if (d_vis_emb != nullptr || d_aud_emb != nullptr) {
                        CUDA_CHECK(cudaStreamSynchronize(engine.stream));
                    }
                    if (d_vis_emb != nullptr) {
                        cudaFree(d_vis_emb);
                        d_vis_emb = nullptr;
                    }
                    if (d_aud_emb != nullptr) {
                        cudaFree(d_aud_emb);
                        d_aud_emb = nullptr;
                    }
                    engine.prefix_cache.reset();
                    engine.release_global_kv_pages(0);
                }
            };

            bool cancelled = false;
            bool quit_during_gen = false;
            auto check_ipc_cancel = [&]() -> bool {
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
                        client.send_pong(chdr.req_id, cpay.data(), static_cast<uint32_t>(cpay.size()));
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

            auto* cache = engine.prefix_cache.begin_request(has_vision || has_audio);
            int n_prompt = static_cast<int>(pids.size());
            if (n_prompt >= engine.max_seq) n_prompt = engine.max_seq - 1;
            const int reuse_len = cache ? cache->compute_reuse_len(pids, n_prompt) : 0;
            if (reuse_len == 0) engine.release_global_kv_pages(0);
            int pos = reuse_len;
            auto t_pf0 = std::chrono::steady_clock::now();
            bool kv_oom = false;
            while (pos < n_prompt) {
                if (check_ipc_cancel()) break;
                const int step = plan.step(pos, n_prompt, engine.chunk_cap);
                const bool is_last = (pos + step == n_prompt);
                if (!engine.prepare_global_write_range(0, pos, step)) {
                    kv_oom = true;
                    break;
                }
                engine.forward_chunk(pids.data() + pos, step, pos, is_last, false);
                pos += step;
            }
            if (kv_oom) {
                engine.prefix_cache.reset();
                engine.release_global_kv_pages(0);
                cleanup_vision();
                if (!client.send_err(hdr.req_id, 8u, "kv_oom")) break;
                continue;
            }
            CUDA_CHECK(cudaStreamSynchronize(engine.stream));
            if (cancelled) {
                engine.prefix_cache.reset();
                engine.release_global_kv_pages(0);
                cleanup_vision();
                zako_ipc::ZkipDone done{};
                done.cached_tokens = static_cast<uint32_t>(reuse_len);
                if (!client.send_done(hdr.req_id, zako_ipc::FLAG_CANCELLED, done) || quit_during_gen) break;
                continue;
            }

            if (cache) {
                cache->commit_prefill(pids.data(), reuse_len, n_prompt);
                engine.dedup_or_register_cow_prefix_pages(0, pids.data(), n_prompt);
            }
            auto t_pf1 = std::chrono::steady_clock::now();
            const double pf_sec = std::chrono::duration<double>(t_pf1 - t_pf0).count();
            const double pf_tps = (pf_sec > 1e-9) ? (static_cast<double>(n_prompt) / pf_sec) : 0.0;

            zako_grammar::JsonGrammarMask* active_grammar = nullptr;
            if (req_sp.has_grammar() && engine.ensure_vocab_loaded()) {
                engine.single_grammar.reset(req_sp.grammar_mode, req_sp.schema_keys);
                active_grammar = &engine.single_grammar;
            }

            uint64_t rng = req_sp.has_seed ? req_sp.seed : gemma4::mix_unseeded_rng(hdr.req_id);
            std::unordered_map<int32_t, int> token_counts;
            std::vector<gemma4::Gemma4Engine::ProbCand> scratch_dist;
            const int req_max_new = std::max(1, static_cast<int>(areq.hdr.max_new));
            bool in_think = req_sp.starts_in_think;
            int think_tokens = 0;
            bool force_close_think = false;
            std::vector<int32_t> generated_history;
            generated_history.reserve(static_cast<size_t>(std::min(req_max_new, 4096)));
            auto t_dec0 = std::chrono::steady_clock::now();
            int generated = 0;

            const bool want_logprobs = (hdr.flags & zako_ipc::FLAG_LOGPROBS) != 0u;
            const uint8_t top_logprobs = static_cast<uint8_t>(std::min<uint32_t>(areq.hdr._pad0 & 0xFFu, zako_ipc::MAX_TOP_LOGPROBS));
            int32_t next_tok = engine.sample_token_with_grammar(req_sp, rng, token_counts, scratch_dist, active_grammar, 0);
            for (int step = 0; step < req_max_new && pos < engine.max_seq; ++step) {
                const uint32_t tok_flags =
                    (in_think || next_tok == gemma4::kGemma4StartChannelTok) ? zako_ipc::FLAG_IN_THINK : 0u;
                uint32_t tok_u32 = static_cast<uint32_t>(next_tok);
                bool send_ok = false;
                if (want_logprobs) {
                    zako_ipc::ZkipUdsClient::TokLogprobEntry lp_entry;
                    gemma4::compute_logits_logprobs(engine, engine.d_logits, next_tok, top_logprobs, lp_entry);
                    send_ok = client.send_tok_with_logprobs(hdr.req_id, tok_flags, &tok_u32, &lp_entry, 1u);
                } else {
                    send_ok = client.send_tok(hdr.req_id, tok_flags, &tok_u32, 1u);
                }
                if (!send_ok) {
                    quit_during_gen = true;
                    break;
                }
                token_counts[next_tok]++;
                generated++;
                generated_history.push_back(next_tok);
                if (active_grammar != nullptr) {
                    active_grammar->advance(next_tok);
                    if (active_grammar->is_done()) break;
                }
                if (stops.find(next_tok) != stops.end()) break;
                if (next_tok == gemma4::kGemma4StartChannelTok) {
                    in_think = true;
                    think_tokens = 0;
                    force_close_think = false;
                } else if (next_tok == gemma4::kGemma4EndChannelTok) {
                    in_think = false;
                    force_close_think = false;
                } else if (in_think) {
                    think_tokens += 1;
                    if ((req_sp.think_budget > 0 && think_tokens >= req_sp.think_budget) ||
                        gemma4::detect_exact_repeat_loop(generated_history)) {
                        force_close_think = true;
                    }
                } else if (gemma4::detect_exact_repeat_loop(generated_history)) {
                    break;
                }
                if (step + 1 >= req_max_new || pos + 1 >= engine.max_seq) break;
                if (check_ipc_cancel()) break;
                if (!engine.prepare_global_write_range(0, pos, 1)) break;
                engine.forward_decode_b1(next_tok, pos);
                if (cache) cache->append_token(next_tok);
                pos += 1;
                if (force_close_think) {
                    next_tok = gemma4::kGemma4EndChannelTok;
                    force_close_think = false;
                } else {
                    next_tok = engine.sample_token_with_grammar(req_sp, rng, token_counts, scratch_dist, active_grammar, 0);
                }
            }
            auto t_dec1 = std::chrono::steady_clock::now();
            const double dec_sec = std::chrono::duration<double>(t_dec1 - t_dec0).count();
            const double dec_tps = (generated > 1 && dec_sec > 1e-9)
                ? (static_cast<double>(generated - 1) / dec_sec) : 0.0;

            cleanup_vision();

            zako_ipc::ZkipDone done{};
            done.completion_tokens = static_cast<uint32_t>(generated);
            done.cached_tokens     = static_cast<uint32_t>(reuse_len);
            done.prefill_tps       = static_cast<float>(pf_tps);
            done.decode_tps        = static_cast<float>(dec_tps);
            done.avg_accept        = 1.0f;
            done.prefix_hit_ns     = 0u;
            done.vram_mib          = 0.0f;
            const uint32_t done_flags = cancelled ? zako_ipc::FLAG_CANCELLED : 0u;
            if (!client.send_done(hdr.req_id, done_flags, done) || quit_during_gen) break;
        }
        return 0;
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
            std::string vis_shm;
            std::string aud_shm;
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
                else if (k == "seed") { req_sp.seed = std::strtoull(v.c_str(), nullptr, 10); req_sp.has_seed = true; }
                else if (k == "grammar") req_sp.grammar_mode = gemma4::Gemma4Engine::parse_grammar_mode_str(v);
                else if (k == "schema_keys") gemma4::Gemma4Engine::parse_csv_strings(v, req_sp.schema_keys);
                else if (k == "vis_shm") vis_shm = v;
                else if (k == "aud_shm") aud_shm = v;
            }

            auto unlink_vis_shm_safe = [](const std::string& raw) {
                std::string clean = gemma4::vis_detail::sanitize_shm_name(raw);
                if (!clean.empty()) {
                    std::string unlink_name = "/" + clean;
                    ::shm_unlink(unlink_name.c_str());
                }
            };

            std::vector<int32_t> pids;
            if (!gemma4::parse_i32_csv(ids_csv, pids) ||
                std::any_of(pids.begin(), pids.end(),
                            [&](int32_t id) { return id < 0 || id >= engine.cfg.vocab_size; })) {
                if (!vis_shm.empty()) unlink_vis_shm_safe(vis_shm);
                if (!aud_shm.empty()) unlink_vis_shm_safe(aud_shm);
                std::printf("ERR invalid_prompt_ids\n");
                std::fflush(stdout);
                continue;
            }

            __nv_bfloat16* d_vis_emb = nullptr;
            int n_vis = 0;
            gemma4::VisionShmPacket vis_pkt;
            gemma4::VisionPrefillPlan plan;
            const bool has_vision = !vis_shm.empty();
            if (has_vision) {
                if (!engine.vision || !engine.vision->is_loaded()) {
                    unlink_vis_shm_safe(vis_shm);
                    if (!aud_shm.empty()) unlink_vis_shm_safe(aud_shm);
                    std::printf("ERR vision_not_loaded\n");
                    std::fflush(stdout);
                    continue;
                }
                std::string vis_err;
                if (!engine.vision->read_vis_shm(vis_shm, vis_pkt, &vis_err)) {
                    if (!aud_shm.empty()) unlink_vis_shm_safe(aud_shm);
                    std::fprintf(stderr, "[zako-gemma4] read_vis_shm failed: %s\n", vis_err.c_str());
                    std::printf("ERR vision_shm_error\n");
                    std::fflush(stdout);
                    continue;
                }
                if (!plan.prepare(pids, vis_pkt, engine.vision->config(), engine.max_seq, engine.chunk_cap)) {
                    if (!aud_shm.empty()) unlink_vis_shm_safe(aud_shm);
                    std::printf("ERR invalid_vision_span\n");
                    std::fflush(stdout);
                    continue;
                }
                const int est_vis = vis_pkt.total_soft_tokens(engine.vision->config().pooling_kernel_size);
                if (est_vis > 0) {
                    const size_t vis_bytes = static_cast<size_t>(est_vis) *
                                             static_cast<size_t>(engine.cfg.hidden_size) * sizeof(__nv_bfloat16);
                    cudaError_t alloc_err = cudaMalloc(&d_vis_emb, vis_bytes);
                    if (alloc_err != cudaSuccess) {
                        if (!aud_shm.empty()) unlink_vis_shm_safe(aud_shm);
                        std::fprintf(stderr, "[zako-gemma4] vision alloc failed: %s\n",
                                     cudaGetErrorString(alloc_err));
                        std::printf("ERR vision_oom\n");
                        std::fflush(stdout);
                        continue;
                    }
                    if (!engine.vision->encode(vis_pkt, d_vis_emb, n_vis, engine.stream, &vis_err)) {
                        cudaFree(d_vis_emb);
                        d_vis_emb = nullptr;
                        if (!aud_shm.empty()) unlink_vis_shm_safe(aud_shm);
                        std::fprintf(stderr, "[zako-gemma4] vision encode failed: %s\n", vis_err.c_str());
                        std::printf("ERR vision_encode_failed\n");
                        std::fflush(stdout);
                        continue;
                    }
                }
                engine.active_vis_emb    = d_vis_emb;
                engine.active_vis_n      = n_vis;
                engine.active_vis_offset = 0;
            }

            __nv_bfloat16* d_aud_emb = nullptr;
            int n_aud = 0;
            gemma4::AudioShmPacket aud_pkt;
            const bool has_audio = !aud_shm.empty();
            if (has_audio) {
                if (!engine.vision || !engine.vision->supports_audio()) {
                    unlink_vis_shm_safe(aud_shm);
                    if (d_vis_emb != nullptr) {
                        CUDA_CHECK(cudaStreamSynchronize(engine.stream));
                        cudaFree(d_vis_emb);
                        d_vis_emb = nullptr;
                    }
                    engine.active_vis_emb = nullptr;
                    engine.active_vis_n = 0;
                    engine.active_vis_offset = 0;
                    std::printf("ERR audio_not_loaded\n");
                    std::fflush(stdout);
                    continue;
                }
                std::string aud_err;
                if (!engine.vision->read_aud_shm(aud_shm, aud_pkt, &aud_err)) {
                    if (d_vis_emb != nullptr) {
                        CUDA_CHECK(cudaStreamSynchronize(engine.stream));
                        cudaFree(d_vis_emb);
                        d_vis_emb = nullptr;
                    }
                    engine.active_vis_emb = nullptr;
                    engine.active_vis_n = 0;
                    engine.active_vis_offset = 0;
                    std::fprintf(stderr, "[zako-gemma4] read_aud_shm failed: %s\n", aud_err.c_str());
                    std::printf("ERR audio_shm_error\n");
                    std::fflush(stdout);
                    continue;
                }
                const int est_aud = aud_pkt.total_tokens;
                if (est_aud > 0) {
                    const size_t aud_bytes = static_cast<size_t>(est_aud) *
                                             static_cast<size_t>(engine.cfg.hidden_size) * sizeof(__nv_bfloat16);
                    cudaError_t alloc_err = cudaMalloc(&d_aud_emb, aud_bytes);
                    if (alloc_err != cudaSuccess) {
                        if (d_vis_emb != nullptr) {
                            CUDA_CHECK(cudaStreamSynchronize(engine.stream));
                            cudaFree(d_vis_emb);
                            d_vis_emb = nullptr;
                        }
                        engine.active_vis_emb = nullptr;
                        engine.active_vis_n = 0;
                        engine.active_vis_offset = 0;
                        std::fprintf(stderr, "[zako-gemma4] audio alloc failed: %s\n",
                                     cudaGetErrorString(alloc_err));
                        std::printf("ERR audio_oom\n");
                        std::fflush(stdout);
                        continue;
                    }
                    if (!engine.vision->encode_audio(aud_pkt, d_aud_emb, n_aud, engine.stream, &aud_err)) {
                        cudaFree(d_aud_emb);
                        d_aud_emb = nullptr;
                        if (d_vis_emb != nullptr) {
                            CUDA_CHECK(cudaStreamSynchronize(engine.stream));
                            cudaFree(d_vis_emb);
                            d_vis_emb = nullptr;
                        }
                        engine.active_vis_emb = nullptr;
                        engine.active_vis_n = 0;
                        engine.active_vis_offset = 0;
                        std::fprintf(stderr, "[zako-gemma4] audio encode failed: %s\n", aud_err.c_str());
                        std::printf("ERR audio_encode_failed\n");
                        std::fflush(stdout);
                        continue;
                    }
                }
                engine.active_aud_emb    = d_aud_emb;
                engine.active_aud_n      = n_aud;
                engine.active_aud_offset = 0;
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
            auto st = engine.generate(pids, req_max_new, stops, req_sp, true, active_mode, gamma, plan);
            if (has_vision || has_audio) {
                engine.active_vis_emb    = nullptr;
                engine.active_vis_n      = 0;
                engine.active_vis_offset = 0;
                engine.active_aud_emb    = nullptr;
                engine.active_aud_n      = 0;
                engine.active_aud_offset = 0;
                if (d_vis_emb != nullptr || d_aud_emb != nullptr) {
                    CUDA_CHECK(cudaStreamSynchronize(engine.stream));
                    if (d_vis_emb != nullptr) {
                        cudaFree(d_vis_emb);
                        d_vis_emb = nullptr;
                    }
                    if (d_aud_emb != nullptr) {
                        cudaFree(d_aud_emb);
                        d_aud_emb = nullptr;
                    }
                }
                // Disable prefix-cache retention for image/audio-bearing prompts
                engine.prefix_cache.reset();
                engine.release_global_kv_pages(0);
            }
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
