#pragma once

#include "gemma4_format.hpp"
#include "../core/engine_contracts.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace gemma4 {

static inline size_t align_up_64(size_t n) {
    return (n + 63ULL) & ~63ULL;
}

// Byte layout of a single NVFP4 MoE expert (gate, up, down packed weights + FP8 E4M3 scales).
// Every sub-tensor offset is 64-byte aligned for vectorized uint2/uint4 loads and G4_TENSOR_ALIGN.
struct Gemma4ExpertLayout {
    int hidden_size           = 2816;
    int moe_intermediate_size = 704;

    size_t gate_packed_bytes = 0;
    size_t gate_scale_bytes  = 0;
    size_t up_packed_bytes   = 0;
    size_t up_scale_bytes    = 0;
    size_t down_packed_bytes = 0;
    size_t down_scale_bytes  = 0;

    size_t gate_packed_off = 0;
    size_t gate_scale_off  = 0;
    size_t up_packed_off   = 0;
    size_t up_scale_off    = 0;
    size_t down_packed_off = 0;
    size_t down_scale_off  = 0;

    size_t total_expert_bytes = 0;

    static Gemma4ExpertLayout from_dims(int hidden, int moe_inter) {
        Gemma4ExpertLayout lay;
        lay.hidden_size           = hidden;
        lay.moe_intermediate_size = moe_inter;

        lay.gate_packed_bytes = static_cast<size_t>(moe_inter) * static_cast<size_t>(hidden / 2);
        lay.gate_scale_bytes  = static_cast<size_t>(moe_inter) * static_cast<size_t>(hidden / 16);
        lay.up_packed_bytes   = static_cast<size_t>(moe_inter) * static_cast<size_t>(hidden / 2);
        lay.up_scale_bytes    = static_cast<size_t>(moe_inter) * static_cast<size_t>(hidden / 16);
        lay.down_packed_bytes = static_cast<size_t>(hidden) * static_cast<size_t>(moe_inter / 2);
        lay.down_scale_bytes  = static_cast<size_t>(hidden) * static_cast<size_t>(moe_inter / 16);

        size_t off = 0;
        lay.gate_packed_off = off; off = align_up_64(off + lay.gate_packed_bytes);
        lay.gate_scale_off  = off; off = align_up_64(off + lay.gate_scale_bytes);
        lay.up_packed_off   = off; off = align_up_64(off + lay.up_packed_bytes);
        lay.up_scale_off    = off; off = align_up_64(off + lay.up_scale_bytes);
        lay.down_packed_off = off; off = align_up_64(off + lay.down_packed_bytes);
        lay.down_scale_off  = off; off = align_up_64(off + lay.down_scale_bytes);
        lay.total_expert_bytes = off;
        return lay;
    }

    static Gemma4ExpertLayout gemma4_26b_a4b() {
        return from_dims(2816, 704);
    }
};

// Absolute byte offsets inside a .g4fp4 file for one expert's 6 NVFP4 tensors.
struct Gemma4ExpertFileOffsets {
    uint64_t gate_packed_abs = 0;
    uint64_t gate_scale_abs  = 0;
    uint64_t up_packed_abs   = 0;
    uint64_t up_scale_abs    = 0;
    uint64_t down_packed_abs = 0;
    uint64_t down_scale_abs  = 0;
};

// Device pointers for a single expert (either in GDDR7 VRAM or PCIe UVA pinned-mapped host memory).
// Existing NVFP4 kernels (moe_nvfp4_gate_up_geglu_kernel, moe_nvfp4_down_accum_kernel,
// moe_nvfp4_grouped_*) dereference these pointers transparently with zero extra copy.
struct Gemma4ExpertDevicePtrs {
    uint8_t* gate_packed = nullptr;
    uint8_t* gate_scale  = nullptr;
    uint8_t* up_packed   = nullptr;
    uint8_t* up_scale    = nullptr;
    uint8_t* down_packed = nullptr;
    uint8_t* down_scale  = nullptr;
    uint8_t* host_base   = nullptr; // Non-null only when UVA-resident
    bool     in_vram     = false;
};

// Computes exact VRAM vs. UVA cold-expert residency plan under a hard VRAM cap.
struct Gemma4UvaSpillPlan {
    static constexpr size_t kDefaultSafetyHeadroomBytes = 512ULL << 20; // 512 MiB

    // Inputs
    int    num_layers            = 30;
    int    num_experts_per_layer = 128;
    size_t expert_bytes          = 3345408; // Gemma 4 26B-A4B exact NVFP4 expert size
    size_t non_expert_vram_bytes = 0;       // dense + attention + embeddings + KV cache + scratch
    size_t vram_cap_bytes        = 0;       // auto-detected or ZAKO_VRAM_CAP_MIB override
    size_t safety_headroom_bytes = kDefaultSafetyHeadroomBytes;
    bool   force_uniform_layers  = false;   // if true, every layer gets identical hot_experts_per_layer

    // Optional per-layer expert ranking (hottest-first: layer_expert_ranking[l][0] is hottest).
    std::vector<std::vector<int>> layer_expert_ranking;

    // Computed plan outputs
    int    total_experts             = 0;
    int    hot_experts_per_layer     = 0; // floor(total_vram_experts / num_layers)
    int    extra_hot_experts         = 0; // remainder distributed 1 per layer when !force_uniform_layers
    int    total_vram_experts        = 0;
    int    total_uva_experts         = 0;
    size_t planned_vram_expert_bytes = 0;
    size_t planned_uva_expert_bytes  = 0;
    size_t planned_total_vram_bytes  = 0; // non_expert_vram_bytes + planned_vram_expert_bytes + safety_headroom_bytes
    bool   spill_active              = false;

    std::vector<int>     vram_experts_in_layer; // [num_layers]
    std::vector<int>     uva_experts_in_layer;  // [num_layers]
    std::vector<uint8_t> is_vram_resident;      // [num_layers * num_experts_per_layer]
    std::vector<int32_t> slab_slot;             // [num_layers * num_experts_per_layer]

    // Auto-detect VRAM cap from ZAKO_VRAM_CAP_MIB override or HardwareProfile::detect().
    // On RTX 5070 Ti 16 GB, HardwareProfile::rtx5070ti_16gb().max_vram_cap_mb == 11412 MiB.
    static size_t detect_vram_cap_bytes(
        int device_id = 0,
        const char* profile_env = nullptr,
        const char* cap_env_override = nullptr
    ) {
        const char* env_cap = cap_env_override ? cap_env_override : std::getenv("ZAKO_VRAM_CAP_MIB");
        if (env_cap && env_cap[0] != '\0') {
            char* endp = nullptr;
            double mib = std::strtod(env_cap, &endp);
            if (endp != env_cap && mib > 0.0) {
                return static_cast<size_t>(mib * 1024.0 * 1024.0);
            }
        }

        const char* env_prof = profile_env ? profile_env : std::getenv("ZAKO_PROFILE");
        cudaDeviceProp dp{};
        if (cudaGetDeviceProperties(&dp, device_id) == cudaSuccess) {
            auto prof = bw_contract::HardwareProfile::detect(
                dp.totalGlobalMem >> 20,
                env_prof,
                dp.major,
                dp.minor,
                dp.integrated != 0
            );
            return static_cast<size_t>(prof.max_vram_cap_mb) << 20;
        }
        // Fallback when called without an active CUDA context: respect ZAKO_PROFILE or default RTX 5070 Ti cap.
        if (env_prof && env_prof[0] != '\0') {
            auto prof = bw_contract::HardwareProfile::detect(16303, env_prof, 12, 0, false);
            return static_cast<size_t>(prof.max_vram_cap_mb) << 20;
        }
        return static_cast<size_t>(bw_contract::HardwareProfile::rtx5070ti_16gb().max_vram_cap_mb) << 20;
    }

    // Set explicit hot-to-cold expert ranking for a layer (higher score = hotter = kept in VRAM).
    void set_layer_scores(int layer, const std::vector<float>& scores) {
        if (layer < 0 || layer >= num_layers) return;
        if (static_cast<int>(scores.size()) != num_experts_per_layer) return;
        if (static_cast<int>(layer_expert_ranking.size()) != num_layers) {
            layer_expert_ranking.assign(num_layers, {});
        }
        std::vector<int> order(num_experts_per_layer);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return scores[a] > scores[b];
        });
        layer_expert_ranking[layer] = std::move(order);
    }

    // Load optional routing frequency profile from a text file.
    // Supported formats:
    //   Format A: `num_layers` lines, each with `num_experts_per_layer` whitespace/comma-separated floats.
    //   Format B: triplet lines `layer_idx expert_idx score` (comments starting with '#' ignored).
    bool load_routing_profile(const std::string& path, std::string* err_out = nullptr) {
        std::ifstream ifs(path);
        if (!ifs.is_open()) {
            if (err_out) *err_out = "Failed to open routing profile: " + path;
            return false;
        }
        std::vector<std::vector<float>> scores(
            num_layers, std::vector<float>(num_experts_per_layer, 0.0f));
        int dense_row = 0;
        int parsed_entries = 0;
        std::string line;
        while (std::getline(ifs, line)) {
            auto hash = line.find('#');
            if (hash != std::string::npos) line.resize(hash);
            for (char& c : line) {
                if (c == ',' || c == ';') c = ' ';
            }
            std::istringstream iss(line);
            std::vector<float> vals;
            float v = 0.0f;
            while (iss >> v) vals.push_back(v);
            if (vals.empty()) continue;

            if (static_cast<int>(vals.size()) == num_experts_per_layer && dense_row < num_layers) {
                scores[dense_row++] = std::move(vals);
                parsed_entries += num_experts_per_layer;
            } else if (vals.size() == 3) {
                int l = static_cast<int>(vals[0]);
                int e = static_cast<int>(vals[1]);
                if (l >= 0 && l < num_layers && e >= 0 && e < num_experts_per_layer) {
                    scores[l][e] = vals[2];
                    ++parsed_entries;
                }
            }
        }
        if (parsed_entries == 0) {
            if (err_out) *err_out = "No valid routing scores found in: " + path;
            return false;
        }
        for (int l = 0; l < num_layers; ++l) {
            set_layer_scores(l, scores[l]);
        }
        return true;
    }

    // Build the residency plan. Returns false only if inputs are invalid or non-expert VRAM alone
    // exceeds vram_cap_bytes (even with 0 VRAM experts).
    bool build(
        int layers,
        int experts_per_layer,
        size_t bytes_per_expert,
        size_t non_expert_bytes,
        size_t cap_bytes = 0,
        size_t headroom_bytes = kDefaultSafetyHeadroomBytes,
        bool uniform_only = false,
        std::string* err_out = nullptr
    ) {
        if (layers <= 0 || experts_per_layer <= 0 || bytes_per_expert == 0) {
            if (err_out) *err_out = "Invalid model dimensions for Gemma4UvaSpillPlan";
            return false;
        }
        num_layers            = layers;
        num_experts_per_layer = experts_per_layer;
        expert_bytes          = bytes_per_expert;
        non_expert_vram_bytes = non_expert_bytes;
        vram_cap_bytes        = (cap_bytes > 0) ? cap_bytes : detect_vram_cap_bytes();
        safety_headroom_bytes = headroom_bytes;
        force_uniform_layers  = uniform_only;

        total_experts = num_layers * num_experts_per_layer;

        const size_t fixed_vram = non_expert_vram_bytes + safety_headroom_bytes;
        size_t avail_for_experts = 0;
        if (vram_cap_bytes > fixed_vram) {
            avail_for_experts = vram_cap_bytes - fixed_vram;
        } else if (vram_cap_bytes < non_expert_vram_bytes) {
            if (err_out) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "Non-expert VRAM (%.2f MiB) exceeds vram_cap_bytes (%.2f MiB)",
                              non_expert_vram_bytes / 1048576.0, vram_cap_bytes / 1048576.0);
                *err_out = buf;
            }
            return false;
        }

        const size_t max_vram_experts = std::min<size_t>(
            static_cast<size_t>(total_experts),
            avail_for_experts / expert_bytes
        );

        hot_experts_per_layer = static_cast<int>(max_vram_experts / static_cast<size_t>(num_layers));
        extra_hot_experts     = force_uniform_layers
            ? 0
            : static_cast<int>(max_vram_experts % static_cast<size_t>(num_layers));

        vram_experts_in_layer.assign(num_layers, 0);
        uva_experts_in_layer.assign(num_layers, 0);
        is_vram_resident.assign(static_cast<size_t>(total_experts), 0);
        slab_slot.assign(static_cast<size_t>(total_experts), -1);

        int32_t next_vram_slot = 0;
        int32_t next_uva_slot  = 0;

        for (int l = 0; l < num_layers; ++l) {
            const int n_hot = std::min(
                num_experts_per_layer,
                hot_experts_per_layer + (l < extra_hot_experts ? 1 : 0)
            );
            const int n_cold = num_experts_per_layer - n_hot;
            vram_experts_in_layer[l] = n_hot;
            uva_experts_in_layer[l]  = n_cold;

            const bool has_rank = (l < static_cast<int>(layer_expert_ranking.size())) &&
                                  (static_cast<int>(layer_expert_ranking[l].size()) == num_experts_per_layer);

            for (int r = 0; r < num_experts_per_layer; ++r) {
                const int e = has_rank ? layer_expert_ranking[l][r] : r;
                const size_t flat = static_cast<size_t>(l) * num_experts_per_layer + e;
                if (r < n_hot) {
                    is_vram_resident[flat] = 1;
                    slab_slot[flat]        = next_vram_slot++;
                } else {
                    is_vram_resident[flat] = 0;
                    slab_slot[flat]        = next_uva_slot++;
                }
            }
        }

        total_vram_experts        = next_vram_slot;
        total_uva_experts         = next_uva_slot;
        planned_vram_expert_bytes = static_cast<size_t>(total_vram_experts) * expert_bytes;
        planned_uva_expert_bytes  = static_cast<size_t>(total_uva_experts) * expert_bytes;
        planned_total_vram_bytes  = non_expert_vram_bytes + planned_vram_expert_bytes + safety_headroom_bytes;
        spill_active              = (total_uva_experts > 0);
        return true;
    }

    bool is_expert_in_vram(int layer, int expert) const {
        const size_t flat = static_cast<size_t>(layer) * num_experts_per_layer + expert;
        return (flat < is_vram_resident.size()) && (is_vram_resident[flat] != 0);
    }

    int32_t expert_slot(int layer, int expert) const {
        const size_t flat = static_cast<size_t>(layer) * num_experts_per_layer + expert;
        return (flat < slab_slot.size()) ? slab_slot[flat] : -1;
    }

    double vram_residency_pct() const {
        return (total_experts > 0)
            ? (100.0 * static_cast<double>(total_vram_experts) / static_cast<double>(total_experts))
            : 0.0;
    }

    double uva_spill_pct() const {
        return (total_experts > 0)
            ? (100.0 * static_cast<double>(total_uva_experts) / static_cast<double>(total_experts))
            : 0.0;
    }

    double planned_vram_mib() const { return static_cast<double>(planned_total_vram_bytes) / 1048576.0; }
    double vram_cap_mib() const     { return static_cast<double>(vram_cap_bytes) / 1048576.0; }
    double uva_host_mib() const     { return static_cast<double>(planned_uva_expert_bytes) / 1048576.0; }

    void print_summary(FILE* out = stderr) const {
        if (!out) out = stderr;
        std::fprintf(
            out,
            "[gemma4-uva-spill] Plan: %d/%d experts in VRAM (%.2f%%, %d+%d/layer, %.2f MiB) | "
            "%d/%d in UVA (%.2f%%, %.2f MiB) | "
            "Planned VRAM: %.2f / %.2f MiB (non-exp %.2f + exp %.2f + headroom %.2f MiB)\n",
            total_vram_experts, total_experts, vram_residency_pct(),
            hot_experts_per_layer, extra_hot_experts > 0 ? 1 : 0,
            planned_vram_expert_bytes / 1048576.0,
            total_uva_experts, total_experts, uva_spill_pct(),
            planned_uva_expert_bytes / 1048576.0,
            planned_vram_mib(), vram_cap_mib(),
            non_expert_vram_bytes / 1048576.0,
            planned_vram_expert_bytes / 1048576.0,
            safety_headroom_bytes / 1048576.0
        );
    }
};

// Contiguous VRAM + Pinned-Mapped Host (UVA) slab allocator for Gemma 4 NVFP4 experts.
struct Gemma4UvaAllocator {
    uint8_t* d_vram_slab     = nullptr; // Single contiguous GDDR7 VRAM slab for hot experts
    uint8_t* h_uva_slab      = nullptr; // Single contiguous cudaHostAllocMapped slab for cold experts
    uint8_t* d_uva_slab_dev  = nullptr; // Device pointer via cudaHostGetDevicePointer(h_uva_slab)
    uint8_t* h_stage_buf     = nullptr; // Reusable single-expert pinned staging buffer for disk->VRAM streaming
    size_t   stage_buf_bytes = 0;

    size_t vram_bytes     = 0;
    size_t uva_host_bytes = 0;

    Gemma4UvaSpillPlan plan;
    Gemma4ExpertLayout layout;

    bw_contract::AllocationLedger* ledger = nullptr;

    Gemma4UvaAllocator() = default;
    ~Gemma4UvaAllocator() { free_all(); }

    Gemma4UvaAllocator(const Gemma4UvaAllocator&) = delete;
    Gemma4UvaAllocator& operator=(const Gemma4UvaAllocator&) = delete;

    Gemma4UvaAllocator(Gemma4UvaAllocator&& other) noexcept { *this = std::move(other); }
    Gemma4UvaAllocator& operator=(Gemma4UvaAllocator&& other) noexcept {
        if (this != &other) {
            free_all();
            d_vram_slab     = other.d_vram_slab;
            h_uva_slab      = other.h_uva_slab;
            d_uva_slab_dev  = other.d_uva_slab_dev;
            h_stage_buf     = other.h_stage_buf;
            stage_buf_bytes = other.stage_buf_bytes;
            vram_bytes      = other.vram_bytes;
            uva_host_bytes  = other.uva_host_bytes;
            plan            = std::move(other.plan);
            layout          = other.layout;
            ledger          = other.ledger;

            other.d_vram_slab     = nullptr;
            other.h_uva_slab      = nullptr;
            other.d_uva_slab_dev  = nullptr;
            other.h_stage_buf     = nullptr;
            other.stage_buf_bytes = 0;
            other.vram_bytes      = 0;
            other.uva_host_bytes  = 0;
            other.ledger          = nullptr;
        }
        return *this;
    }

    // Allocate the single contiguous VRAM slab and single contiguous pinned-mapped UVA host slab.
    // host_alloc_flags defaults to cudaHostAllocMapped (can pass cudaHostAllocMapped | cudaHostAllocWriteCombined).
    bool allocate(
        const Gemma4UvaSpillPlan& spill_plan,
        const Gemma4ExpertLayout& expert_layout,
        unsigned int host_alloc_flags = cudaHostAllocMapped,
        bw_contract::AllocationLedger* alloc_ledger = nullptr,
        std::string* err_out = nullptr
    ) {
        free_all();
        plan   = spill_plan;
        layout = expert_layout;
        ledger = alloc_ledger;

        if (plan.expert_bytes < layout.total_expert_bytes) {
            if (err_out) *err_out = "Spill plan expert_bytes < Gemma4ExpertLayout::total_expert_bytes";
            return false;
        }

        const size_t need_vram = plan.planned_vram_expert_bytes;
        const size_t need_uva  = plan.planned_uva_expert_bytes;

        if (need_uva > 0) {
            int dev = 0;
            cudaDeviceProp dp{};
            cudaError_t ce = cudaGetDevice(&dev);
            if (ce == cudaSuccess) ce = cudaGetDeviceProperties(&dp, dev);
            if (ce != cudaSuccess || !dp.canMapHostMemory) {
                if (err_out) *err_out = "Active CUDA device does not support mapped host memory (UVA)";
                return false;
            }
        }

        if (ledger) {
            char lerr[256] = {};
            if (need_vram > 0 && !ledger->check_before_alloc(need_vram, true, "gemma4_hot_experts_vram", lerr, sizeof(lerr))) {
                if (err_out) *err_out = lerr;
                return false;
            }
            if (need_uva > 0 && !ledger->check_before_alloc(need_uva, false, "gemma4_cold_experts_uva", lerr, sizeof(lerr))) {
                if (err_out) *err_out = lerr;
                return false;
            }
        }

        if (need_vram > 0) {
            cudaError_t err = cudaMalloc(&d_vram_slab, need_vram);
            if (err != cudaSuccess) {
                if (err_out) *err_out = std::string("cudaMalloc(hot_experts_vram) failed: ") + cudaGetErrorString(err);
                free_all();
                return false;
            }
            vram_bytes = need_vram;
            if (ledger) ledger->record_alloc(d_vram_slab, vram_bytes, true, "gemma4_hot_experts_vram");
        }

        if (need_uva > 0) {
            unsigned int flags = host_alloc_flags | cudaHostAllocMapped;
            cudaError_t err = cudaHostAlloc(&h_uva_slab, need_uva, flags);
            if (err != cudaSuccess) {
                if (err_out) *err_out = std::string("cudaHostAlloc(cold_experts_uva) failed: ") + cudaGetErrorString(err);
                free_all();
                return false;
            }
            err = cudaHostGetDevicePointer(&d_uva_slab_dev, h_uva_slab, 0);
            if (err != cudaSuccess) {
                if (err_out) *err_out = std::string("cudaHostGetDevicePointer(cold_experts_uva) failed: ") + cudaGetErrorString(err);
                free_all();
                return false;
            }
            uva_host_bytes = need_uva;
            if (ledger) ledger->record_alloc(h_uva_slab, uva_host_bytes, false, "gemma4_cold_experts_uva");
        }

        return true;
    }

    void free_all() {
        if (h_stage_buf) {
            cudaFreeHost(h_stage_buf);
            h_stage_buf     = nullptr;
            stage_buf_bytes = 0;
        }
        if (h_uva_slab) {
            if (ledger) ledger->record_free(h_uva_slab, false);
            cudaFreeHost(h_uva_slab);
            h_uva_slab     = nullptr;
            d_uva_slab_dev = nullptr;
        }
        if (d_vram_slab) {
            if (ledger) ledger->record_free(d_vram_slab, true);
            cudaFree(d_vram_slab);
            d_vram_slab = nullptr;
        }
        vram_bytes     = 0;
        uva_host_bytes = 0;
        ledger         = nullptr;
    }

    // Return transparent device pointers for (layer, expert) — either GDDR7 VRAM or PCIe UVA.
    Gemma4ExpertDevicePtrs get_expert_ptrs(int layer, int expert) const {
        Gemma4ExpertDevicePtrs out;
        const int32_t slot = plan.expert_slot(layer, expert);
        if (slot < 0) return out;

        const bool in_vram = plan.is_expert_in_vram(layer, expert);
        const size_t byte_off = static_cast<size_t>(slot) * plan.expert_bytes;
        uint8_t* dev_base = in_vram
            ? (d_vram_slab ? (d_vram_slab + byte_off) : nullptr)
            : (d_uva_slab_dev ? (d_uva_slab_dev + byte_off) : nullptr);
        if (!dev_base) return out;

        out.in_vram     = in_vram;
        out.host_base   = (!in_vram && h_uva_slab) ? (h_uva_slab + byte_off) : nullptr;
        out.gate_packed = dev_base + layout.gate_packed_off;
        out.gate_scale  = dev_base + layout.gate_scale_off;
        out.up_packed   = dev_base + layout.up_packed_off;
        out.up_scale    = dev_base + layout.up_scale_off;
        out.down_packed = dev_base + layout.down_packed_off;
        out.down_scale  = dev_base + layout.down_scale_off;
        return out;
    }

    // Direct host pointer for a UVA-resident expert (nullptr if VRAM-resident).
    uint8_t* get_expert_host_ptr(int layer, int expert) const {
        if (plan.is_expert_in_vram(layer, expert) || !h_uva_slab) return nullptr;
        const int32_t slot = plan.expert_slot(layer, expert);
        if (slot < 0) return nullptr;
        return h_uva_slab + static_cast<size_t>(slot) * plan.expert_bytes;
    }

    // Copy an expert from host buffers into either VRAM (cudaMemcpy/Async) or UVA host slab (std::memcpy).
    bool upload_expert_from_host(
        int layer,
        int expert,
        const void* gate_p,
        const void* gate_s,
        const void* up_p,
        const void* up_s,
        const void* down_p,
        const void* down_s,
        cudaStream_t stream = nullptr,
        std::string* err_out = nullptr
    ) {
        const int32_t slot = plan.expert_slot(layer, expert);
        if (slot < 0) {
            if (err_out) *err_out = "Invalid (layer, expert) slot";
            return false;
        }
        const size_t byte_off = static_cast<size_t>(slot) * plan.expert_bytes;

        if (!plan.is_expert_in_vram(layer, expert)) {
            if (!h_uva_slab) {
                if (err_out) *err_out = "UVA host slab not allocated";
                return false;
            }
            uint8_t* dst = h_uva_slab + byte_off;
            std::memcpy(dst + layout.gate_packed_off, gate_p, layout.gate_packed_bytes);
            std::memcpy(dst + layout.gate_scale_off,  gate_s, layout.gate_scale_bytes);
            std::memcpy(dst + layout.up_packed_off,   up_p,   layout.up_packed_bytes);
            std::memcpy(dst + layout.up_scale_off,    up_s,   layout.up_scale_bytes);
            std::memcpy(dst + layout.down_packed_off, down_p, layout.down_packed_bytes);
            std::memcpy(dst + layout.down_scale_off,  down_s, layout.down_scale_bytes);
            return true;
        }

        if (!d_vram_slab) {
            if (err_out) *err_out = "VRAM slab not allocated";
            return false;
        }
        uint8_t* dst = d_vram_slab + byte_off;
        auto copy_h2d = [&](size_t off, const void* src, size_t nbytes) -> cudaError_t {
            if (stream) return cudaMemcpyAsync(dst + off, src, nbytes, cudaMemcpyHostToDevice, stream);
            return cudaMemcpy(dst + off, src, nbytes, cudaMemcpyHostToDevice);
        };
        cudaError_t e = cudaSuccess;
        if ((e = copy_h2d(layout.gate_packed_off, gate_p, layout.gate_packed_bytes)) != cudaSuccess ||
            (e = copy_h2d(layout.gate_scale_off,  gate_s, layout.gate_scale_bytes))  != cudaSuccess ||
            (e = copy_h2d(layout.up_packed_off,   up_p,   layout.up_packed_bytes))   != cudaSuccess ||
            (e = copy_h2d(layout.up_scale_off,    up_s,   layout.up_scale_bytes))    != cudaSuccess ||
            (e = copy_h2d(layout.down_packed_off, down_p, layout.down_packed_bytes)) != cudaSuccess ||
            (e = copy_h2d(layout.down_scale_off,  down_s, layout.down_scale_bytes))  != cudaSuccess) {
            if (err_out) *err_out = std::string("cudaMemcpy(expert) failed: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }

    // Stream-load a single expert's 6 NVFP4 tensors directly from an open .g4fp4 fd:
    //   - Cold (UVA) expert: pread directly into h_uva_slab (zero GPU memory, zero staging copy).
    //   - Hot (VRAM) expert: pread into a small reusable pinned staging buffer (~3.19 MiB) + H2D memcpy.
    bool stream_load_expert_to_slab(
        int fd,
        int layer,
        int expert,
        const Gemma4ExpertFileOffsets& file_offs,
        cudaStream_t stream = nullptr,
        std::string* err_out = nullptr
    ) {
        if (fd < 0) {
            if (err_out) *err_out = "Invalid file descriptor";
            return false;
        }
        const int32_t slot = plan.expert_slot(layer, expert);
        if (slot < 0) {
            if (err_out) *err_out = "Invalid (layer, expert) slot";
            return false;
        }

        auto pread_exact = [&](uint8_t* dst, size_t nbytes, uint64_t abs_off) -> bool {
            size_t got = 0;
            while (got < nbytes) {
                ssize_t r = ::pread(fd, dst + got, nbytes - got, static_cast<off_t>(abs_off + got));
                if (r < 0 && errno == EINTR) continue;
                if (r <= 0) {
                    if (err_out) *err_out = "pread failed at offset " + std::to_string(abs_off + got);
                    return false;
                }
                got += static_cast<size_t>(r);
            }
            ::posix_fadvise(fd, static_cast<off_t>(abs_off), static_cast<off_t>(nbytes), POSIX_FADV_DONTNEED);
            return true;
        };

        const size_t byte_off = static_cast<size_t>(slot) * plan.expert_bytes;

        if (!plan.is_expert_in_vram(layer, expert)) {
            if (!h_uva_slab) {
                if (err_out) *err_out = "UVA host slab not allocated";
                return false;
            }
            uint8_t* dst = h_uva_slab + byte_off;
            if (!pread_exact(dst + layout.gate_packed_off, layout.gate_packed_bytes, file_offs.gate_packed_abs)) return false;
            if (!pread_exact(dst + layout.gate_scale_off,  layout.gate_scale_bytes,  file_offs.gate_scale_abs))  return false;
            if (!pread_exact(dst + layout.up_packed_off,   layout.up_packed_bytes,   file_offs.up_packed_abs))   return false;
            if (!pread_exact(dst + layout.up_scale_off,    layout.up_scale_bytes,    file_offs.up_scale_abs))    return false;
            if (!pread_exact(dst + layout.down_packed_off, layout.down_packed_bytes, file_offs.down_packed_abs)) return false;
            if (!pread_exact(dst + layout.down_scale_off,  layout.down_scale_bytes,  file_offs.down_scale_abs))  return false;
            return true;
        }

        if (!d_vram_slab) {
            if (err_out) *err_out = "VRAM slab not allocated";
            return false;
        }
        if (!h_stage_buf || stage_buf_bytes < layout.total_expert_bytes) {
            if (h_stage_buf) {
                cudaFreeHost(h_stage_buf);
                h_stage_buf = nullptr;
            }
            cudaError_t ce = cudaMallocHost(&h_stage_buf, layout.total_expert_bytes);
            if (ce != cudaSuccess) {
                if (err_out) *err_out = std::string("cudaMallocHost(stage_buf) failed: ") + cudaGetErrorString(ce);
                return false;
            }
            stage_buf_bytes = layout.total_expert_bytes;
        }

        if (!pread_exact(h_stage_buf + layout.gate_packed_off, layout.gate_packed_bytes, file_offs.gate_packed_abs)) return false;
        if (!pread_exact(h_stage_buf + layout.gate_scale_off,  layout.gate_scale_bytes,  file_offs.gate_scale_abs))  return false;
        if (!pread_exact(h_stage_buf + layout.up_packed_off,   layout.up_packed_bytes,   file_offs.up_packed_abs))   return false;
        if (!pread_exact(h_stage_buf + layout.up_scale_off,    layout.up_scale_bytes,    file_offs.up_scale_abs))    return false;
        if (!pread_exact(h_stage_buf + layout.down_packed_off, layout.down_packed_bytes, file_offs.down_packed_abs)) return false;
        if (!pread_exact(h_stage_buf + layout.down_scale_off,  layout.down_scale_bytes,  file_offs.down_scale_abs))  return false;

        uint8_t* dst = d_vram_slab + byte_off;
        cudaError_t ce = stream
            ? cudaMemcpyAsync(dst, h_stage_buf, layout.total_expert_bytes, cudaMemcpyHostToDevice, stream)
            : cudaMemcpy(dst, h_stage_buf, layout.total_expert_bytes, cudaMemcpyHostToDevice);
        if (ce != cudaSuccess) {
            if (err_out) *err_out = std::string("cudaMemcpy(stage->VRAM) failed: ") + cudaGetErrorString(ce);
            return false;
        }
        if (stream) {
            // Ensure staging buffer is safe to reuse on the next expert load.
            ce = cudaStreamSynchronize(stream);
            if (ce != cudaSuccess) {
                if (err_out) *err_out = std::string("cudaStreamSynchronize failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        return true;
    }

    // Convenience helper: resolve stacked 3D (L{l}.exp.*) or per-expert (layers.{l}.experts.{e}.*)
    // offsets from a G4MmapFile and stream-load into the appropriate VRAM or UVA slab.
    bool stream_load_expert_from_g4file(
        const G4MmapFile& file,
        int layer,
        int expert,
        cudaStream_t stream = nullptr,
        std::string* err_out = nullptr
    ) {
        if (!file.is_open()) {
            if (err_out) *err_out = "G4MmapFile is not open";
            return false;
        }
        const std::string sp = "L" + std::to_string(layer);
        const std::string lp = "layers." + std::to_string(layer);
        Gemma4ExpertFileOffsets offs{};

        G4TensorView s_gp = file.find(sp + ".exp.gate_packed");
        if (s_gp.valid()) {
            G4TensorView s_gs = file.find(sp + ".exp.gate_scale");
            G4TensorView s_up = file.find(sp + ".exp.up_packed");
            G4TensorView s_us = file.find(sp + ".exp.up_scale");
            G4TensorView s_dp = file.find(sp + ".exp.down_packed");
            G4TensorView s_ds = file.find(sp + ".exp.down_scale");
            if (!s_gs.valid() || !s_up.valid() || !s_us.valid() || !s_dp.valid() || !s_ds.valid()) {
                if (err_out) *err_out = "Missing stacked expert tensors for " + sp;
                return false;
            }
            offs.gate_packed_abs = s_gp.abs_offset + static_cast<uint64_t>(expert) * layout.gate_packed_bytes;
            offs.gate_scale_abs  = s_gs.abs_offset + static_cast<uint64_t>(expert) * layout.gate_scale_bytes;
            offs.up_packed_abs   = s_up.abs_offset + static_cast<uint64_t>(expert) * layout.up_packed_bytes;
            offs.up_scale_abs    = s_us.abs_offset + static_cast<uint64_t>(expert) * layout.up_scale_bytes;
            offs.down_packed_abs = s_dp.abs_offset + static_cast<uint64_t>(expert) * layout.down_packed_bytes;
            offs.down_scale_abs  = s_ds.abs_offset + static_cast<uint64_t>(expert) * layout.down_scale_bytes;
        } else {
            const std::string ep = lp + ".experts." + std::to_string(expert);
            auto find_one = [&](const std::string& a, const std::string& b) -> G4TensorView {
                G4TensorView v = file.find_flex(a);
                return v.valid() ? v : file.find_flex(b);
            };
            G4TensorView gp = find_one(ep + ".gate_packed", ep + ".gate_proj.weight_packed");
            G4TensorView gs = find_one(ep + ".gate_scale",  ep + ".gate_proj.weight_scale");
            G4TensorView up = find_one(ep + ".up_packed",   ep + ".up_proj.weight_packed");
            G4TensorView us = find_one(ep + ".up_scale",    ep + ".up_proj.weight_scale");
            G4TensorView dp = find_one(ep + ".down_packed", ep + ".down_proj.weight_packed");
            G4TensorView ds = find_one(ep + ".down_scale",  ep + ".down_proj.weight_scale");
            if (!gp.valid() || !gs.valid() || !up.valid() || !us.valid() || !dp.valid() || !ds.valid()) {
                if (err_out) *err_out = "Missing per-expert tensors for " + ep;
                return false;
            }
            offs.gate_packed_abs = gp.abs_offset;
            offs.gate_scale_abs  = gs.abs_offset;
            offs.up_packed_abs   = up.abs_offset;
            offs.up_scale_abs    = us.abs_offset;
            offs.down_packed_abs = dp.abs_offset;
            offs.down_scale_abs  = ds.abs_offset;
        }

        return stream_load_expert_to_slab(file.fd(), layer, expert, offs, stream, err_out);
    }

    // Release the temporary staging buffer once all experts have finished loading.
    void release_staging_buffer() {
        if (h_stage_buf) {
            cudaFreeHost(h_stage_buf);
            h_stage_buf     = nullptr;
            stage_buf_bytes = 0;
        }
    }
};

} // namespace gemma4
