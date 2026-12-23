// zako — Unified Multi-Arch Native C++/CUDA Engine Dispatcher (sm_86 Ampere + sm_120a Blackwell)
// Dispatches to:
//   - zako-core   : Cyber Q4_K_M + LookAtMyQuant-5.3-13.5GB (rtr3/rtr4, 4 routers, DFlash2, 131K) [sm_86 & sm_120a]
//   - zako-lamq14 : LookAtMyQuant-14.7GB standalone 262K safetensors mmap engine [sm_120a only]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>
#include <unistd.h>

namespace fs = std::filesystem;

static bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

static void print_usage() {
    fprintf(stderr,
        "zako — Unified Native C++/CUDA Engine for Qwen4-35B-A3B (sm_86 + sm_120a)\n"
        "Usage:\n"
        "  zako --model <model.q4iq | lamq14_dir_with_manifest.json> [options...]\n"
        "  zako --backend <core|cyber|lamq13|lamq14|gemma4|glimmer> [options...]\n"
        "\nBackends:\n"
        "  core / cyber / lamq13  -> zako-core    (Cyber Q4_K_M + LAMQ 5.3-13.5GB rtr3/rtr4, sm_86 & sm_120a)\n"
        "  gemma4 / gemma         -> zako-gemma4  (Gemma 4 NVFP4)\n"
        "  glimmer / muse         -> zako-glimmer (Muse Glimmer 1.5 NVFP4)\n"
        "  lamq14 / lamq          -> zako-lamq14  (LAMQ 14.7GB 262K safetensors mmap, sm_120a Blackwell)\n"
    );
}

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }

    std::string backend;
    std::string model_path;
    bool has_lamq_experts = false;
    bool has_ple_gguf = false;
    bool has_expert_profile = false;
    std::vector<std::string> raw_args;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            print_usage();
            return 0;
        }
        if (a == "--backend" && i + 1 < argc) {
            backend = argv[++i];
            continue;
        }
        if ((a == "--model" || a == "--model-dir") && i + 1 < argc) {
            model_path = argv[++i];
            raw_args.push_back(a);
            raw_args.push_back(model_path);
            continue;
        }
        if (a == "--lamq-experts") has_lamq_experts = true;
        if (a == "--ple-gguf") has_ple_gguf = true;
        if (a == "--expert-profile") has_expert_profile = true;
        raw_args.push_back(a);
    }

    if (backend.empty()) {
        if (has_lamq_experts) {
            backend = "core";
        } else if (!model_path.empty()) {
            if (ends_with(model_path, ".g4fp4")) {
                backend = "gemma4";
            } else if (ends_with(model_path, ".q4iq") || ends_with(model_path, ".gguf") ||
                fs::is_regular_file(model_path)) {
                backend = "core";
            } else if (fs::is_directory(model_path) && fs::exists(fs::path(model_path) / "manifest.json")) {
                backend = "lamq14";
            } else {
                backend = "core";
            }
        } else {
            backend = "core";
        }
    }

    const bool use_lamq14 = (backend == "lamq14" || backend == "lamq");
    const bool use_gemma4 = (backend == "gemma4" || backend == "gemma");
    const bool use_glimmer = (backend == "glimmer" || backend == "muse");
    const bool use_core = (backend == "core" || backend == "cyber" || backend == "lamq13");
    if (!use_lamq14 && !use_gemma4 && !use_glimmer && !use_core) {
        fprintf(stderr, "[zako] Unknown backend: %s\n", backend.c_str());
        return 2;
    }
    fs::path self_dir = fs::canonical("/proc/self/exe").parent_path();
    fs::path bin_path = self_dir / (use_lamq14 ? "zako-lamq14"
                                    : use_gemma4 ? "zako-gemma4"
                                    : use_glimmer ? "zako-glimmer"
                                    : "zako-core");

    if (!fs::exists(bin_path)) {
        fprintf(stderr,
            "[zako] ERROR: backend binary '%s' not found.\n"
            "  Hint: %s\n",
            bin_path.c_str(),
            use_lamq14 ? "zako-lamq14 requires Blackwell sm_120a (`make -C engines/zako lamq14 ARCH=sm_120a`)."
                       : use_glimmer ? "zako-glimmer requires Blackwell sm_120*/sm_121* (`make -C engines/zako glimmer`)."
                       : "Build with `make -C engines/zako`.");
        return 127;
    }

    std::vector<std::string> exec_args;
    exec_args.push_back(bin_path.string());

    for (size_t i = 0; i < raw_args.size(); ++i) {
        const std::string& a = raw_args[i];
        if (use_gemma4 || use_glimmer) {
            if (a == "--model-dir") { exec_args.push_back("--model"); continue; }
            if (a == "--ids") { exec_args.push_back("--prompt-ids"); continue; }
            if (a == "--max-tokens") { exec_args.push_back("--max-new"); continue; }
        }
        if (use_core) {
            // Map unified flags to zako-core conventions
            if (a == "--model-dir") { exec_args.push_back("--model"); continue; }
            if (a == "--prompt-ids") { exec_args.push_back("--ids"); continue; }
            if (a == "--max-tokens") { exec_args.push_back("--max-new"); continue; }
        }
        exec_args.push_back(a);
    }

    // Auto-discover sibling PLE .gguf for Cyber Q4_K_M when omitted
    if (use_core && !has_ple_gguf && !model_path.empty() && ends_with(model_path, ".q4iq")) {
        fs::path mp(model_path);
        fs::path dir = mp.parent_path();
        if (fs::exists(dir)) {
            for (const auto& entry : fs::directory_iterator(dir)) {
                if (entry.is_regular_file() && ends_with(entry.path().string(), ".gguf")) {
                    exec_args.push_back("--ple-gguf");
                    exec_args.push_back(entry.path().string());
                    break;
                }
            }
        }
    }
    (void)has_expert_profile;

    std::vector<char*> c_argv;
    c_argv.reserve(exec_args.size() + 1);
    for (auto& s : exec_args) c_argv.push_back(const_cast<char*>(s.c_str()));
    c_argv.push_back(nullptr);

    execv(bin_path.c_str(), c_argv.data());
    perror("[zako] execv failed");
    return 126;
}
