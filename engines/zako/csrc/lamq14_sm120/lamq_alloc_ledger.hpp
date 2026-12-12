#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <unistd.h>

enum class AllocCat : int {
    VRAM_DENSE = 0,
    VRAM_MOE = 1,
    VRAM_KV = 2,
    VRAM_DFLASH = 3,
    VRAM_SCRATCH = 4,
    HOST_MOE_UVA = 5,
    HOST_KV_UVA = 6,
    HOST_DFLASH = 7,
    HOST_MISC = 8,
};

struct LamqAllocLedger {
    uint64_t vram_bytes = 0;
    uint64_t vram_peak_bytes = 0;
    uint64_t vram_allocs = 0;
    uint64_t host_bytes = 0;
    uint64_t host_peak_bytes = 0;
    uint64_t host_allocs = 0;
    uint64_t cat_bytes[9] = {};
    double vram_cap_mib = 11412.0;
    double host_cap_mib = 10000.0;
    bool strict_cap = false;
    bool cap_warned_vram = false;
    bool cap_warned_host = false;

    void configure_caps(double vram_target_mib) {
        const char* ev = std::getenv("ZAKO_VRAM_CAP_MIB");
        const char* er = std::getenv("ZAKO_RAM_CAP_MIB");
        const char* es = std::getenv("ZAKO_STRICT_ALLOC_CAP");
        vram_cap_mib = ev ? std::atof(ev) : std::max(11412.0, vram_target_mib);
        host_cap_mib = er ? std::atof(er) : 10000.0;
        strict_cap = (es && std::atoi(es) != 0);
    }

    static double current_rss_mib() {
        std::ifstream f("/proc/self/statm");
        long sz = 0, rss = 0;
        if (f >> sz >> rss) {
            return (double)rss * (double)sysconf(_SC_PAGESIZE) / (1024.0 * 1024.0);
        }
        return 0.0;
    }

    static double current_cuda_used_mib() {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            return (double)(total_b - free_b) / (1024.0 * 1024.0);
        }
        return 0.0;
    }

    void record_vram(size_t nbytes, AllocCat cat) {
        vram_bytes += (uint64_t)nbytes;
        if (vram_bytes > vram_peak_bytes) vram_peak_bytes = vram_bytes;
        vram_allocs++;
        int ci = (int)cat;
        if (ci >= 0 && ci < 9) cat_bytes[ci] += (uint64_t)nbytes;
        double cur_mib = (double)vram_bytes / (1024.0 * 1024.0);
        if (vram_cap_mib > 0.0 && cur_mib > vram_cap_mib) {
            if (!cap_warned_vram) {
                fprintf(stderr, "[ALLOC_CAP_WARN] Tracked VRAM %.1f MiB exceeded cap %.1f MiB (alloc=%zu B)\n",
                        cur_mib, vram_cap_mib, nbytes);
                cap_warned_vram = true;
            }
            if (strict_cap) {
                fprintf(stderr, "[ALLOC_CAP_FATAL] Aborting due to ZAKO_STRICT_ALLOC_CAP=1\n");
                std::exit(2);
            }
        }
    }

    void record_host(size_t nbytes, AllocCat cat) {
        host_bytes += (uint64_t)nbytes;
        if (host_bytes > host_peak_bytes) host_peak_bytes = host_bytes;
        host_allocs++;
        int ci = (int)cat;
        if (ci >= 0 && ci < 9) cat_bytes[ci] += (uint64_t)nbytes;
        double cur_mib = (double)host_bytes / (1024.0 * 1024.0);
        if (host_cap_mib > 0.0 && cur_mib > host_cap_mib) {
            if (!cap_warned_host) {
                fprintf(stderr, "[ALLOC_CAP_WARN] Tracked host pinned %.1f MiB exceeded cap %.1f MiB (alloc=%zu B)\n",
                        cur_mib, host_cap_mib, nbytes);
                cap_warned_host = true;
            }
            if (strict_cap) {
                fprintf(stderr, "[ALLOC_CAP_FATAL] Aborting due to ZAKO_STRICT_ALLOC_CAP=1\n");
                std::exit(2);
            }
        }
    }

    void print_summary(const char* phase) const {
        auto mib = [](uint64_t b) { return (double)b / (1024.0 * 1024.0); };
        double v_trk = mib(vram_bytes);
        double v_pk  = mib(vram_peak_bytes);
        double h_trk = mib(host_bytes);
        double h_pk  = mib(host_peak_bytes);
        double cuda_used = current_cuda_used_mib();
        double rss   = current_rss_mib();
        bool ok = (vram_cap_mib <= 0.0 || v_pk <= vram_cap_mib) && (host_cap_mib <= 0.0 || h_pk <= host_cap_mib);
        fprintf(stderr,
                "[ALLOC_SUMMARY %s] vram_tracked=%.1f MiB (peak=%.1f, dense=%.1f, moe=%.1f, kv=%.1f, dflash=%.1f, scratch=%.1f, allocs=%llu) cuda_used=%.1f MiB | "
                "host_pinned=%.1f MiB (peak=%.1f, moe_uva=%.1f, kv_uva=%.1f, dflash=%.1f, misc=%.1f, allocs=%llu) rss=%.1f MiB | "
                "caps=(vram<=%.0f, ram<=%.0f) status=%s\n",
                phase,
                v_trk, v_pk,
                mib(cat_bytes[(int)AllocCat::VRAM_DENSE]),
                mib(cat_bytes[(int)AllocCat::VRAM_MOE]),
                mib(cat_bytes[(int)AllocCat::VRAM_KV]),
                mib(cat_bytes[(int)AllocCat::VRAM_DFLASH]),
                mib(cat_bytes[(int)AllocCat::VRAM_SCRATCH]),
                (unsigned long long)vram_allocs, cuda_used,
                h_trk, h_pk,
                mib(cat_bytes[(int)AllocCat::HOST_MOE_UVA]),
                mib(cat_bytes[(int)AllocCat::HOST_KV_UVA]),
                mib(cat_bytes[(int)AllocCat::HOST_DFLASH]),
                mib(cat_bytes[(int)AllocCat::HOST_MISC]),
                (unsigned long long)host_allocs, rss,
                vram_cap_mib, host_cap_mib,
                ok ? "OK" : "OVER_CAP");
    }
};

inline LamqAllocLedger& lamq_alloc_ledger() {
    static LamqAllocLedger g;
    return g;
}

inline cudaError_t lamq_cuda_malloc(void** ptr, size_t nbytes, AllocCat cat = AllocCat::VRAM_SCRATCH) {
    cudaError_t e = cudaMalloc(ptr, nbytes);
    if (e == cudaSuccess && nbytes > 0) lamq_alloc_ledger().record_vram(nbytes, cat);
    return e;
}

inline cudaError_t lamq_cuda_host_alloc(void** ptr, size_t nbytes, unsigned int flags, AllocCat cat = AllocCat::HOST_MISC) {
    cudaError_t e = cudaHostAlloc(ptr, nbytes, flags);
    if (e == cudaSuccess && nbytes > 0) lamq_alloc_ledger().record_host(nbytes, cat);
    return e;
}
