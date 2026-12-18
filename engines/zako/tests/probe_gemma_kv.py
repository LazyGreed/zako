#!/usr/bin/env python3
"""Emit an instrumented TEMP copy of engines/zako/csrc for Gemma KV probes.

Test-only. The generated tree applies a KV quantize/dequantize round trip
before the BF16 cache write and can dump one-shot prefill next-token logits.

Usage:
    python3 engines/zako/tests/probe_gemma_kv.py /scratch/probe-run

Then build the generated tree (see the printed nvcc line) and run, e.g.:
    PROBE_KV=t3 PROBE_OUT=/scratch/probe-run/logits.bin \
      /scratch/probe-run/zako-gemma4 --model model.g4fp4 --kv bf16 \
      --prompt-ids 1,2,3 --max-new 1
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

KV_MARKER = "        // 4) Write K, V to cache (TurboQuant 3/4-bit, calibrated FP8 E4M3, or BF16)\n"
INC_MARKER = "#include <cstdlib>\n"
LOGITS_MARKER = "    }\n}\n\ninline void Gemma4Engine::forward_chunk("

INCLUDES = """#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>
"""

KV_HOOK = r"""        {
            const char* probe_mode_env = std::getenv("PROBE_KV");
            if (probe_mode_env != nullptr) {
                if (kv_format != KvFormat::BF16) {
                    std::fprintf(stderr, "[probe] FATAL: PROBE_KV requires --kv bf16 underneath\n");
                    std::exit(2);
                }
                const std::string probe_mode(probe_mode_env);
                int probe_k_code = 0; // 0 none, 8 Q8, 3 TQ3, 4 TQ4
                int probe_v_code = 0;
                const bool probe_edge = (l == 0 || l == cfg.num_hidden_layers - 1);
                if (probe_mode == "ref") {
                } else if (probe_mode == "t3") {
                    probe_k_code = 3; probe_v_code = 3;
                } else if (probe_mode == "t4") {
                    probe_k_code = 4; probe_v_code = 4;
                } else if (probe_mode == "k4v3") {
                    probe_k_code = 4; probe_v_code = 3;
                } else if (probe_mode == "k8v3") {
                    probe_k_code = 8; probe_v_code = 3;
                } else if (probe_mode == "protected") {
                    probe_k_code = probe_edge ? 8 : 8; probe_v_code = probe_edge ? 8 : 3;
                } else if (probe_mode == "boundary3") {
                    probe_k_code = probe_edge ? 8 : 3; probe_v_code = probe_edge ? 8 : 3;
                } else {
                    std::fprintf(stderr, "[probe] FATAL: unknown PROBE_KV=%s\n", probe_mode_env);
                    std::exit(2);
                }

                const int probe_hd = dl.head_dim;
                const int probe_nh = dl.n_kv_heads;
                if (probe_hd != 256 && probe_hd != 512) {
                    std::fprintf(stderr, "[probe] FATAL: unsupported head_dim %d\n", probe_hd);
                    std::exit(2);
                }
                if (probe_nh <= 0 || dl.q_proj.N % probe_hd != 0) {
                    std::fprintf(stderr, "[probe] FATAL: bad query/KV shape qN=%d hd=%d nh=%d\n",
                                 dl.q_proj.N, probe_hd, probe_nh);
                    std::exit(2);
                }
                const int probe_stride = dl.k_proj.N;
                const size_t probe_row = static_cast<size_t>(probe_nh) * probe_hd;
                if (probe_stride != static_cast<int>(probe_row) || d_k == nullptr || d_v == nullptr) {
                    std::fprintf(stderr, "[probe] FATAL: bad KV buffers stride=%d row=%zu\n",
                                 probe_stride, probe_row);
                    std::exit(2);
                }

                auto probe_q8 = [](float* x, int n) {
                    float amax = 0.0f;
                    for (int i = 0; i < n; ++i) {
                        const float a = std::fabs(x[i]);
                        if (a > amax) amax = a;
                    }
                    if (amax <= 0.0f) return;
                    const float scale = turbo_fp16_bits_to_f32_host(
                        turbo_f32_to_fp16_bits_host(amax / 127.0f));
                    if (scale <= 0.0f) return;
                    for (int i = 0; i < n; ++i) {
                        float q = std::nearbyint(x[i] / scale);
                        if (q > 127.0f) q = 127.0f;
                        if (q < -127.0f) q = -127.0f;
                        x[i] = q * scale;
                    }
                };
                auto probe_turbo = [&](float* x, int bits, auto hd_tag) {
                    constexpr int HD = decltype(hd_tag)::value;
                    const KvFormat fmt = (bits == 4) ? KvFormat::TURBO4 : KvFormat::TURBO3;
                    std::vector<uint8_t> packed(TurboQuantConfig::head_bytes(fmt, HD), 0);
                    std::vector<float> tmp(HD, 0.0f);
                    if (bits == 4) {
                        turbo_quantize_head_host<HD, 4>(x, packed.data());
                        turbo_dequantize_head_host<HD, 4>(packed.data(), tmp.data());
                    } else {
                        turbo_quantize_head_host<HD, 3>(x, packed.data());
                        turbo_dequantize_head_host<HD, 3>(packed.data(), tmp.data());
                    }
                    turbo_rotate_inverse_host<HD>(tmp.data());
                    std::memcpy(x, tmp.data(), static_cast<size_t>(HD) * sizeof(float));
                };
                auto probe_apply = [&](float* x, int code) {
                    if (code == 8) {
                        probe_q8(x, probe_hd);
                    } else if (code == 3 || code == 4) {
                        if (probe_hd == 256) {
                            probe_turbo(x, code, std::integral_constant<int, 256>{});
                        } else {
                            probe_turbo(x, code, std::integral_constant<int, 512>{});
                        }
                    }
                };

                const size_t probe_count = static_cast<size_t>(B) * probe_row;
                std::vector<float> probe_hk(probe_count);
                std::vector<float> probe_hv(probe_count);
                CUDA_CHECK(cudaMemcpyAsync(probe_hk.data(), d_k, probe_count * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(probe_hv.data(), d_v, probe_count * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                for (int b = 0; b < B; ++b) {
                    for (int h = 0; h < probe_nh; ++h) {
                        float* kp = probe_hk.data() + (static_cast<size_t>(b) * probe_nh + h) * probe_hd;
                        float* vp = probe_hv.data() + (static_cast<size_t>(b) * probe_nh + h) * probe_hd;
                        probe_apply(kp, probe_k_code);
                        probe_apply(vp, probe_v_code);
                    }
                }
                CUDA_CHECK(cudaMemcpyAsync(d_k, probe_hk.data(), probe_count * sizeof(float),
                                           cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_v, probe_hv.data(), probe_count * sizeof(float),
                                           cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
        }

"""

LOGITS_HOOK = r"""    {
        const char* probe_out = std::getenv("PROBE_OUT");
        struct ProbeGuard {
            bool armed = false;
            bool done = false;
            ~ProbeGuard() {
                if (armed && !done) {
                    std::fprintf(stderr, "[probe] FATAL: PROBE_OUT set but logits were not captured\n");
                    std::_Exit(6);
                }
            }
        };
        static ProbeGuard probe_guard;
        if (probe_out != nullptr) probe_guard.armed = true;
        if (probe_out != nullptr && !probe_guard.done && compute_logits && !all_logits && B > 1) {
            const char* probe_expect_env = std::getenv("PROBE_EXPECT_B");
            const int probe_expect_b = (probe_expect_env != nullptr) ? std::atoi(probe_expect_env) : -1;
            if (probe_expect_b < 0 || probe_expect_b == B) {
                probe_guard.done = true;
                std::vector<float> probe_host_logits(static_cast<size_t>(cfg.vocab_size));
                CUDA_CHECK(cudaMemcpyAsync(probe_host_logits.data(), d_logits,
                                           probe_host_logits.size() * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                for (size_t i = 0; i < probe_host_logits.size(); ++i) {
                    if (!std::isfinite(probe_host_logits[i])) {
                        std::fprintf(stderr, "[probe] FATAL: non-finite logit at %zu\n", i);
                        std::exit(3);
                    }
                }
                std::FILE* probe_fp = std::fopen(probe_out, "wbx");
                if (probe_fp == nullptr) {
                    std::fprintf(stderr, "[probe] FATAL: cannot create %s (exists?)\n", probe_out);
                    std::exit(4);
                }
                const size_t probe_nbytes = probe_host_logits.size() * sizeof(float);
                if (std::fwrite(probe_host_logits.data(), 1, probe_nbytes, probe_fp) != probe_nbytes) {
                    std::fclose(probe_fp);
                    std::fprintf(stderr, "[probe] FATAL: short write to %s\n", probe_out);
                    std::exit(5);
                }
                std::fclose(probe_fp);
                const std::string probe_meta = std::string(probe_out) + ".meta";
                if (std::FILE* mf = std::fopen(probe_meta.c_str(), "w")) {
                    std::fprintf(mf, "B %d\npos %d\nvocab %d\n", B, pos_offset, cfg.vocab_size);
                    std::fclose(mf);
                }
            }
        }
    }
"""


def replace_once(text: str, marker: str, replacement: str, label: str) -> str:
    count = text.count(marker)
    if count != 1:
        raise SystemExit(f"[probe] FATAL: {label} anchor count={count}, expected 1")
    return text.replace(marker, replacement, 1)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(f"usage: {argv[0]} <output-scratch-dir>", file=sys.stderr)
        return 2
    outdir = Path(argv[1]).resolve()
    here = Path(__file__).resolve()
    csrc = here.parents[1] / "csrc"
    if not (csrc / "gemma4" / "zako_gemma4_forward.cuh").is_file():
        raise SystemExit(f"[probe] FATAL: csrc not found at {csrc}")

    outdir.mkdir(parents=True, exist_ok=True)
    dst = outdir / "src"
    if dst.exists():
        raise SystemExit(f"[probe] FATAL: {dst} already exists; refusing to delete it")
    shutil.copytree(csrc, dst)

    fwd = dst / "gemma4" / "zako_gemma4_forward.cuh"
    text = fwd.read_text()
    text = replace_once(text, INC_MARKER, INC_MARKER + INCLUDES, "include")
    text = replace_once(text, KV_MARKER, KV_HOOK + KV_MARKER, "KV")
    text = replace_once(
        text,
        LOGITS_MARKER,
        "    }\n" + LOGITS_HOOK + "}\n\ninline void Gemma4Engine::forward_chunk(",
        "logits",
    )
    if text.count(INCLUDES) != 1 or text.count(KV_HOOK) != 1 or text.count(LOGITS_HOOK) != 1:
        raise SystemExit("[probe] FATAL: hook sanity check failed")
    fwd.write_text(text)

    print(f"[probe] instrumented tree: {dst}")
    print("[probe] build (adjust -arch to your GPU):")
    print(
        f"  nvcc -O3 -std=c++17 -arch=sm_120a -diag-suppress 177 "
        f"-Xcompiler '-O3 -std=c++17 -march=native -pthread' "
        f"-o {outdir}/zako-gemma4 {dst}/gemma4/zako_gemma4.cu -lcublas -lcublasLt -lpthread"
    )
    print("[probe] one-shot run (PROBE_KV=ref|t3|t4|k4v3|k8v3|protected|boundary3):")
    print(
        f"  PROBE_KV=t3 PROBE_OUT={outdir}/logits.bin {outdir}/zako-gemma4 "
        "--model model.g4fp4 --kv bf16 --prompt-ids 1,2,3 --max-new 1"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
