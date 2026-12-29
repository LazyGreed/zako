CXXSTD ?= c++20
NVCC ?= $(shell command -v nvcc 2>/dev/null || ([ -x /opt/cuda/bin/nvcc ] && echo /opt/cuda/bin/nvcc) || echo /usr/local/cuda/bin/nvcc)
CXX  ?= g++

# Auto-detect GPU compute capability (e.g. 8.6 -> sm_86, 12.0 -> sm_120a, 12.1 -> sm_121a); override with ARCH=sm_86|sm_120a|sm_121a
DETECTED_CC := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '[:space:]')
ifeq ($(DETECTED_CC),12.0)
  DEFAULT_ARCH := sm_120a
else ifeq ($(DETECTED_CC),12.1)
  DEFAULT_ARCH := sm_121a
else ifneq ($(DETECTED_CC),)
  DEFAULT_ARCH := sm_$(subst .,,$(DETECTED_CC))
else
  DEFAULT_ARCH := sm_86
endif
ARCH ?= $(DEFAULT_ARCH)

# Detect host CPU architecture and x86_64 AVX-VNNI support cleanly
HOST_ARCH := $(shell uname -m)
ifeq ($(HOST_ARCH),x86_64)
  HAS_AVXVNNI := $(shell grep -qw avx_vnni /proc/cpuinfo 2>/dev/null && echo 1 || echo 0)
  VNNI_FLAG   := $(if $(filter 1,$(HAS_AVXVNNI)),-mavxvnni,)
  CXXFLAGS_CORE ?= -O3 -std=$(CXXSTD) -march=native -mavx2 -mfma -mf16c $(VNNI_FLAG) -pthread
else
  HAS_AVXVNNI := 0
  VNNI_FLAG   :=
  CXXFLAGS_CORE ?= -O3 -std=$(CXXSTD) -march=native -pthread
endif
CXXFLAGS_LAMQ14 ?= -O3 -std=$(CXXSTD) -march=native -pthread

CORE_DEPS := csrc/core/engine_iq.cu csrc/include/parallel_slab_loader.hpp $(wildcard csrc/core/engine_iq_*.cuh) $(wildcard csrc/core/kernels_iq_*.cuh) \
             csrc/core/engine_contracts.hpp csrc/include/shexp_rank1_lora.cuh \
             csrc/core/fp8_weight_cache.hpp \
             csrc/core/interactive_prefill.hpp csrc/core/qwen_batch_ipc.hpp \
             csrc/core/cpu_cold_moe.hpp \
             csrc/core/cpu_cold_lamq.hpp \
             csrc/core/lamq_rtr_common.hpp \
             csrc/core/kernels_iq_sm86.cuh \
             csrc/core/kernels_iq_w4.cuh \
             csrc/core/kernels_lamq_sm86.cuh \
             csrc/core/ggml_iq_common.cuh \
             csrc/core/ggml_iq_tables.cuh \
             csrc/core/model_format_iq.hpp \
             csrc/include/kv_page_pool.hpp \
             csrc/include/adaptive_spec_controller.hpp

LAMQ14_DEPS := csrc/include/gdn_state_quant.h csrc/lamq14_sm120/zako_lamq.cu $(wildcard csrc/lamq14_sm120/zako_lamq_*.cuh) \
               csrc/core/engine_contracts.hpp csrc/include/shexp_rank1_lora.cuh \
               csrc/lamq14_sm120/lamq_kernels_sm120.cuh \
               csrc/lamq14_sm120/lamq_extra_kernels_sm120.cuh \
               csrc/lamq14_sm120/lamq_fast_dense_sm120.cuh \
               csrc/lamq14_sm120/lamq_moe_ptr_sm120.cuh \
               csrc/lamq14_sm120/qwen4_ops_sm120.cuh \
               csrc/lamq14_sm120/ple_embed_cpu.hpp \
               csrc/lamq14_sm120/safetensors_mmap.hpp \
               csrc/lamq14_sm120/json_lite.hpp

GEMMA4_DEPS := csrc/gemma4/zako_gemma4.cu csrc/include/parallel_slab_loader.hpp $(wildcard csrc/gemma4/zako_gemma4_*.cuh) \
               csrc/gemma4/gemma4_format.hpp \
               csrc/gemma4/gemma4_kernels.cuh \
               csrc/gemma4/gemma4_turboquant.cuh \
               csrc/gemma4/gemma4_assistant.cuh \
               csrc/gemma4/gemma4_prefix_cache.hpp \
               csrc/gemma4/gemma4_flash_decode.cuh \
               csrc/gemma4/gemma4_uva_spill.cuh \
               csrc/include/gpu_grammar_mask.cuh \
               csrc/include/serve_protocol.hpp \
               csrc/include/kv_page_pool.hpp

# Build zako-lamq14, zako-gemma4, and zako-glimmer automatically on Blackwell (sm_120*, sm_121*)
TARGETS := zako zako-core
ifneq ($(filter sm_120% sm_121%,$(ARCH)),)
  TARGETS += zako-lamq14 zako-gemma4 zako-glimmer
endif

.PHONY: all core core-sm120a lamq14 gemma4 glimmer test test_expert_residency test-gpu check-docs clean info

all: $(TARGETS)

info:
	@echo "HOST_ARCH=$(HOST_ARCH) DETECTED_CC=$(DETECTED_CC) ARCH=$(ARCH) HAS_AVXVNNI=$(HAS_AVXVNNI) TARGETS=$(TARGETS)"

zako: csrc/zako_main.cpp
	$(CXX) -O3 -std=$(CXXSTD) -o $@ $<

zako-core: $(CORE_DEPS)
	$(NVCC) -O3 -std=$(CXXSTD) -gencode arch=$(subst sm_,compute_,$(ARCH)),code=$(ARCH) --use_fast_math -diag-suppress 177 -Xcompiler "$(CXXFLAGS_CORE)" -o $@ csrc/core/engine_iq.cu -lcublas -lcublasLt -lpthread

zako-lamq14: $(LAMQ14_DEPS)
	$(NVCC) -O3 -std=$(CXXSTD) -arch=$(ARCH) --use_fast_math -diag-suppress 177 -Xcompiler "$(CXXFLAGS_LAMQ14)" -o $@ csrc/lamq14_sm120/zako_lamq.cu -lcublas -lpthread

GLIMMER_DEPS := csrc/glimmer/zako_glimmer.cu csrc/include/parallel_slab_loader.hpp csrc/glimmer/glimmer_kernels.cuh csrc/glimmer/glimmer_dflash2.cuh \
                csrc/glimmer/glimmer_vision.cuh \
                csrc/gemma4/gemma4_format.hpp csrc/gemma4/gemma4_kernels.cuh \
                csrc/include/zako_ipc_uds.hpp csrc/include/zako_think_guard.hpp

zako-gemma4: $(GEMMA4_DEPS) csrc/core/kernels_iq_nvfp4_moe.cuh
	$(NVCC) -O3 -std=$(CXXSTD) -gencode arch=$(subst sm_,compute_,$(ARCH)),code=$(ARCH) --use_fast_math -diag-suppress 177 -Xcompiler "$(CXXFLAGS_LAMQ14)" -o $@ csrc/gemma4/zako_gemma4.cu -lcublas -lcublasLt -lpthread

zako-glimmer: $(GLIMMER_DEPS) csrc/core/kernels_iq_nvfp4_moe.cuh
	$(NVCC) -O3 -std=$(CXXSTD) -gencode arch=$(subst sm_,compute_,$(ARCH)),code=$(ARCH) --use_fast_math -diag-suppress 177 -Xcompiler "$(CXXFLAGS_LAMQ14)" -o $@ csrc/glimmer/zako_glimmer.cu -lcublas -lcublasLt -lpthread

gemma4: zako-gemma4
glimmer: zako-glimmer

zako-apx-bench: csrc/apx/bench_apx_gemm.cu
	$(NVCC) -O3 -std=$(CXXSTD) -arch=$(ARCH) -diag-suppress 177 -Xcompiler "$(CXXFLAGS_LAMQ14)" -o $@ csrc/apx/bench_apx_gemm.cu -lcublas -lcublasLt

core: zako zako-core
core-sm120a:
	$(MAKE) ARCH=sm_120a zako zako-core
lamq14: zako zako-lamq14

TEST_TMP := $(or $(TMPDIR),/dev/shm)

test:
	$(CXX) -O2 -std=$(CXXSTD) -I csrc/core ../../tests/test_contracts.cpp -o $(TEST_TMP)/zako_test_contracts && $(TEST_TMP)/zako_test_contracts
	$(CXX) -O2 -std=$(CXXSTD) -I csrc/include -I csrc/core ../../tests/test_hw_detect.cpp -o $(TEST_TMP)/zako_test_hw_detect && $(TEST_TMP)/zako_test_hw_detect
	$(CXX) $(CXXFLAGS_CORE) -I csrc/core ../../tests/test_cold_moe.cpp -o $(TEST_TMP)/zako_test_cold_moe && $(TEST_TMP)/zako_test_cold_moe
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -I csrc/include -I csrc/core tests/test_gb10_and_ledger.cpp -o $(TEST_TMP)/zako_test_gb10_and_ledger && $(TEST_TMP)/zako_test_gb10_and_ledger
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -I csrc/include -I csrc/core ../../tests/test_kv_page_pool.cpp -o $(TEST_TMP)/zako_test_kv_page_pool && $(TEST_TMP)/zako_test_kv_page_pool
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -I csrc/include tests/test_dynamic_kv_pool.cpp -o $(TEST_TMP)/zako_test_dynamic_kv_pool && $(TEST_TMP)/zako_test_dynamic_kv_pool
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -I csrc/include tests/test_expert_backup_ring.cpp -o $(TEST_TMP)/zako_test_expert_backup_ring && $(TEST_TMP)/zako_test_expert_backup_ring
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -I csrc/include tests/test_dflash_active_vocab.cpp -o $(TEST_TMP)/zako_test_dflash_active_vocab && $(TEST_TMP)/zako_test_dflash_active_vocab
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -I csrc/include tests/test_kv_prefetch_parity.cpp -o $(TEST_TMP)/zako_test_kv_prefetch_parity && $(TEST_TMP)/zako_test_kv_prefetch_parity
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -I csrc/gemma4 tests/test_turboquant.cpp -o $(TEST_TMP)/zako_test_turboquant && $(TEST_TMP)/zako_test_turboquant
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -pthread -I csrc/core -I csrc/include ../../tests/test_qwen_batch_ipc.cpp -o $(TEST_TMP)/zako_test_qwen_batch_ipc && $(TEST_TMP)/zako_test_qwen_batch_ipc
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra ../../tests/test_fp8_weight_cache.cpp -o $(TEST_TMP)/zako_test_fp8_weight_cache && $(TEST_TMP)/zako_test_fp8_weight_cache
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -I csrc/core ../../tests/test_interactive_prefill.cpp -o $(TEST_TMP)/zako_test_interactive_prefill && $(TEST_TMP)/zako_test_interactive_prefill
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -I csrc/gemma4 ../../tests/test_gemma4_prefix_cache.cpp -o $(TEST_TMP)/zako_test_gemma4_prefix_cache && $(TEST_TMP)/zako_test_gemma4_prefix_cache
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -I csrc/include ../../tests/test_radix_kv_tree.cpp -o $(TEST_TMP)/zako_test_radix_kv_tree && $(TEST_TMP)/zako_test_radix_kv_tree
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -I csrc/include -I csrc/core ../../tests/test_expert_residency.cpp -o $(TEST_TMP)/zako_test_expert_residency && $(TEST_TMP)/zako_test_expert_residency
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -I csrc/core tests/test_qwen4_vision.cpp -o $(TEST_TMP)/zako_test_qwen4_vision && $(TEST_TMP)/zako_test_qwen4_vision
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -pthread -I csrc/include tests/test_ipc_uds.cpp -o $(TEST_TMP)/zako_test_ipc_uds && $(TEST_TMP)/zako_test_ipc_uds
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -I csrc/include tests/test_think_guard.cpp -o $(TEST_TMP)/zako_test_think_guard && $(TEST_TMP)/zako_test_think_guard
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -I csrc/include tests/test_glimmer_think_guard.cpp -o $(TEST_TMP)/zako_test_glimmer_think_guard && $(TEST_TMP)/zako_test_glimmer_think_guard
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra tests/test_adaptive_spec.cpp -o $(TEST_TMP)/zako_test_adaptive_spec && $(TEST_TMP)/zako_test_adaptive_spec
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -I csrc/include tests/test_gdn_state_quant.cpp -o $(TEST_TMP)/zako_test_gdn_state_quant && $(TEST_TMP)/zako_test_gdn_state_quant
	@if command -v $(NVCC) >/dev/null 2>&1 || [ -x "$(NVCC)" ]; then \
		$(NVCC) -O3 -std=$(CXXSTD) -gencode arch=$(subst sm_,compute_,$(ARCH)),code=$(ARCH) --use_fast_math -diag-suppress 177 -I csrc/core tests/test_split_moe_gu.cu -o $(TEST_TMP)/zako_test_split_moe_gu && $(TEST_TMP)/zako_test_split_moe_gu; \
	else \
		echo "SKIP: test_split_moe_gu (nvcc not available)"; \
	fi
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -I csrc/gemma4 tests/test_gemma4_vision.cpp -lrt -o $(TEST_TMP)/zako_test_gemma4_vision && $(TEST_TMP)/zako_test_gemma4_vision
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -I csrc/include tests/test_verify_override.cpp -o $(TEST_TMP)/zako_test_verify_override && $(TEST_TMP)/zako_test_verify_override
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -I csrc/core tests/interactive_prefill_deadline.cpp -o $(TEST_TMP)/zako_test_interactive_prefill_deadline && $(TEST_TMP)/zako_test_interactive_prefill_deadline
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -I csrc/include -I csrc/core ../../tests/test_pd_wire_format.cpp -o $(TEST_TMP)/zako_test_pd_wire_format && $(TEST_TMP)/zako_test_pd_wire_format
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -I csrc/include -I csrc/core ../../tests/test_autotune.cpp -o $(TEST_TMP)/zako_test_autotune && $(TEST_TMP)/zako_test_autotune; rc=$$?; rm -f $(TEST_TMP)/zako_test_autotune /dev/shm/test_zako_autotune_cache.json; exit $$rc
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -pthread -I csrc/lamq14_sm120 -I csrc/include ../../tests/test_ple_embed_cpu.cpp -o $(TEST_TMP)/zako_test_ple_embed_cpu && $(TEST_TMP)/zako_test_ple_embed_cpu
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -I csrc/include tests/test_class_lru.cpp -o $(TEST_TMP)/zako_test_class_lru && $(TEST_TMP)/zako_test_class_lru
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -I csrc/gemma4 tests/test_turboquant_core.cpp -o $(TEST_TMP)/zako_test_turboquant_core && $(TEST_TMP)/zako_test_turboquant_core
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -I csrc/lamq14_sm120 csrc/tests/test_lamq_shared_kv_pool.cpp -o $(TEST_TMP)/zako_test_lamq_shared_kv_pool && $(TEST_TMP)/zako_test_lamq_shared_kv_pool
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -I csrc/include csrc/tests/test_spec_cutoff.cpp -o $(TEST_TMP)/zako_test_spec_cutoff && $(TEST_TMP)/zako_test_spec_cutoff
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -I csrc/include csrc/tests/test_tool_choice_grammar.cpp -o $(TEST_TMP)/zako_test_tool_choice_grammar && $(TEST_TMP)/zako_test_tool_choice_grammar
	@rm -f $(TEST_TMP)/zako_test_contracts $(TEST_TMP)/zako_test_hw_detect $(TEST_TMP)/zako_test_cold_moe $(TEST_TMP)/zako_test_gb10_and_ledger $(TEST_TMP)/zako_test_kv_page_pool $(TEST_TMP)/zako_test_dynamic_kv_pool $(TEST_TMP)/zako_test_expert_backup_ring $(TEST_TMP)/zako_test_dflash_active_vocab $(TEST_TMP)/zako_test_kv_prefetch_parity $(TEST_TMP)/zako_test_turboquant $(TEST_TMP)/zako_test_qwen_batch_ipc $(TEST_TMP)/zako_test_fp8_weight_cache $(TEST_TMP)/zako_test_interactive_prefill $(TEST_TMP)/zako_test_gemma4_prefix_cache $(TEST_TMP)/zako_test_radix_kv_tree $(TEST_TMP)/zako_test_expert_residency $(TEST_TMP)/zako_test_ipc_uds $(TEST_TMP)/zako_test_adaptive_spec $(TEST_TMP)/zako_test_gdn_state_quant $(TEST_TMP)/zako_test_split_moe_gu $(TEST_TMP)/zako_test_gemma4_vision $(TEST_TMP)/zako_test_verify_override $(TEST_TMP)/zako_test_interactive_prefill_deadline $(TEST_TMP)/zako_test_pd_wire_format $(TEST_TMP)/zako_test_autotune $(TEST_TMP)/zako_test_ple_embed_cpu $(TEST_TMP)/zako_test_think_guard $(TEST_TMP)/zako_test_glimmer_think_guard $(TEST_TMP)/zako_test_qwen4_vision $(TEST_TMP)/zako_test_class_lru $(TEST_TMP)/zako_test_turboquant_core $(TEST_TMP)/zako_test_lamq_shared_kv_pool $(TEST_TMP)/zako_test_spec_cutoff $(TEST_TMP)/zako_test_tool_choice_grammar /dev/shm/test_zako_autotune_cache.json

test-gpu: lamq14
	../../tests/test_lamq14_gpu.sh

clean:
	rm -f zako zako-core zako-lamq14 zako-gemma4 zako-glimmer zako-apx-bench

test_expert_residency:
	@echo "=== Running expert residency unit tests ==="
	$(CXX) -O2 -std=$(CXXSTD) -Wall -Wextra -I csrc/include -I csrc/core ../../tests/test_expert_residency.cpp -o $(TEST_TMP)/zako_test_expert_residency && $(TEST_TMP)/zako_test_expert_residency
	rm -f $(TEST_TMP)/zako_test_expert_residency

check-docs:
	python3 ../../scripts/sync_docs.py --check
	python3 ../../scripts/build_console_docs.py --check
