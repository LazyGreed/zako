#include "zako_gemma4_types.cuh"
#include "zako_gemma4_loader.cuh"
#include "zako_gemma4_kv.cuh"
#include "zako_gemma4_forward.cuh"
#include "zako_gemma4_sampling.cuh"
#include "zako_gemma4_serve.cuh"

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
        "  --tokenizer <path>   Optional tokenizer.json path for GPU JSON grammar\n"
        "  --kv <fp8|bf16|turbo4|turbo3> KV cache precision (default: fp8)\n"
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
    if (!tokenizer_arg.empty()) {
        engine.tokenizer_path = tokenizer_arg;
    }
    if (!engine.load(model_path, assistant_path, max_seq, kv_fmt, use_q4_lmhead, max_slots, max_parked_slots)) {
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
