#pragma once
// Shared multi-threaded pread + double-buffered pinned-H2D slab loader
// for Blackwell sm_120a / sm_121a inference engines (zako-core, zako-gemma4, zako-glimmer).

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(__CUDACC__) || defined(__CUDA_RUNTIME_H__)
#include <cuda_runtime.h>
#endif

namespace zako_io {

inline int default_io_threads() {
    if (const char* env = std::getenv("ZAKO_IO_THREADS")) {
        int v = std::atoi(env);
        if (v >= 1 && v <= 32) return v;
    }
    return 8;
}

inline bool pread_exact(int fd, uint8_t* dst, size_t nbytes, uint64_t file_off,
                        int* err_out = nullptr) {
    size_t got = 0;
    while (got < nbytes) {
        ssize_t r = ::pread(fd, dst + got, nbytes - got,
                            static_cast<off_t>(file_off + got));
        if (r < 0 && errno == EINTR) continue;
        if (r < 0) {
            if (err_out) *err_out = errno;
            return false;
        }
        if (r == 0) {
            if (err_out) *err_out = EIO; // unexpected EOF
            return false;
        }
        got += static_cast<size_t>(r);
    }
    return true;
}

// Multi-threaded pread into host buffer `dst` for large slices (>= 8 MiB).
// Falls back to single-threaded pread for small reads to avoid thread spawn overhead.
inline bool parallel_pread(int fd, void* dst, size_t nbytes, uint64_t file_off,
                           int nthreads = 0, int* err_out = nullptr) {
    if (err_out) *err_out = 0;
    if (nbytes == 0) return true;
    uint8_t* out = static_cast<uint8_t*>(dst);
    int nt = (nthreads > 0) ? nthreads : default_io_threads();
    constexpr size_t kMinParallelBytes = 8ULL * 1024ULL * 1024ULL;
    if (nt <= 1 || nbytes < kMinParallelBytes) {
        return pread_exact(fd, out, nbytes, file_off, err_out);
    }
    // Cap threads so each worker reads at least 2 MiB
    int max_nt = static_cast<int>(nbytes / (2ULL * 1024ULL * 1024ULL));
    if (max_nt < 1) max_nt = 1;
    if (nt > max_nt) nt = max_nt;
    if (nt <= 1) return pread_exact(fd, out, nbytes, file_off, err_out);

    std::atomic<bool> ok{true};
    std::atomic<int> first_err{0};
    constexpr size_t kAlign = 4096ULL;
    size_t stripe = ((nbytes + static_cast<size_t>(nt) - 1) / static_cast<size_t>(nt));
    stripe = (stripe + kAlign - 1) & ~(kAlign - 1);

    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nt));
    for (int t = 0; t < nt; ++t) {
        size_t off = static_cast<size_t>(t) * stripe;
        if (off >= nbytes) break;
        size_t len = std::min(stripe, nbytes - off);
        workers.emplace_back([fd, out, file_off, off, len, &ok, &first_err]() {
            int werr = 0;
            if (!pread_exact(fd, out + off, len, file_off + off, &werr)) {
                int expected = 0;
                first_err.compare_exchange_strong(expected, werr ? werr : EIO,
                                                  std::memory_order_relaxed);
                ok.store(false, std::memory_order_relaxed);
            }
        });
    }
    for (auto& w : workers) w.join();
    if (!ok.load(std::memory_order_relaxed)) {
        if (err_out) *err_out = first_err.load(std::memory_order_relaxed);
        return false;
    }
    return true;
}

#if defined(__CUDACC__) || defined(__CUDA_RUNTIME_H__)
// Double-buffered pinned-host + multi-threaded pread + async H2D streamer.
// Overlaps NVMe parallel pread with cudaMemcpyAsync and drops page cache behind.
inline bool stream_file_to_gpu(int fd, uint64_t file_off, uint64_t nbytes,
                               uint8_t* d_dst, const char* tag,
                               int nthreads = 0) {
    if (nbytes == 0) return true;
    constexpr uint64_t kChunk = 64ULL * 1024ULL * 1024ULL;
    const size_t stage_bytes = static_cast<size_t>(std::min<uint64_t>(kChunk, nbytes));

    void* h_stage[2] = {nullptr, nullptr};
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t buf_done[2] = {nullptr, nullptr};
    bool buf_in_flight[2] = {false, false};

    auto cleanup = [&]() {
        if (copy_stream) {
            cudaStreamSynchronize(copy_stream);
            cudaStreamDestroy(copy_stream);
        }
        for (int i = 0; i < 2; ++i) {
            if (buf_done[i]) cudaEventDestroy(buf_done[i]);
            if (h_stage[i]) cudaFreeHost(h_stage[i]);
        }
    };

    if (cudaMallocHost(&h_stage[0], stage_bytes) != cudaSuccess ||
        cudaMallocHost(&h_stage[1], stage_bytes) != cudaSuccess ||
        cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&buf_done[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&buf_done[1], cudaEventDisableTiming) != cudaSuccess) {
        std::fprintf(stderr, "[%s] stream_file_to_gpu CUDA resource alloc failed\n", tag);
        cleanup();
        return false;
    }

    ::posix_fadvise(fd, static_cast<off_t>(file_off),
                    static_cast<off_t>(std::min<uint64_t>(2ULL * kChunk, nbytes)),
                    POSIX_FADV_WILLNEED);

    uint64_t copied = 0;
    int cur = 0;
    while (copied < nbytes) {
        if (buf_in_flight[cur]) {
            if (cudaEventSynchronize(buf_done[cur]) != cudaSuccess) {
                std::fprintf(stderr, "[%s] stream_file_to_gpu cudaEventSynchronize failed\n", tag);
                cleanup();
                return false;
            }
            buf_in_flight[cur] = false;
        }
        const size_t to_read = static_cast<size_t>(std::min<uint64_t>(kChunk, nbytes - copied));
        if (copied + to_read < nbytes) {
            const uint64_t next_off = file_off + copied + to_read;
            const size_t next_len = static_cast<size_t>(std::min<uint64_t>(kChunk, nbytes - copied - to_read));
            ::posix_fadvise(fd, static_cast<off_t>(next_off), static_cast<off_t>(next_len),
                            POSIX_FADV_WILLNEED);
        }
        int io_err = 0;
        if (!parallel_pread(fd, h_stage[cur], to_read, file_off + copied, nthreads, &io_err)) {
            std::fprintf(stderr, "[%s] parallel_pread failed at offset %llu (errno=%d)\n",
                         tag, static_cast<unsigned long long>(file_off + copied), io_err);
            cleanup();
            return false;
        }
        if (cudaMemcpyAsync(d_dst + copied, h_stage[cur], to_read,
                            cudaMemcpyHostToDevice, copy_stream) != cudaSuccess ||
            cudaEventRecord(buf_done[cur], copy_stream) != cudaSuccess) {
            std::fprintf(stderr, "[%s] cudaMemcpyAsync/EventRecord failed at offset %llu\n",
                         tag, static_cast<unsigned long long>(copied));
            cleanup();
            return false;
        }
        buf_in_flight[cur] = true;
        ::posix_fadvise(fd, static_cast<off_t>(file_off + copied), static_cast<off_t>(to_read),
                        POSIX_FADV_DONTNEED);
        copied += to_read;
        cur ^= 1;
    }

    cudaError_t se = cudaStreamSynchronize(copy_stream);
    cleanup();
    if (se != cudaSuccess) {
        std::fprintf(stderr, "[%s] stream_file_to_gpu final sync failed: %s\n",
                     tag, cudaGetErrorString(se));
        return false;
    }
    return true;
}
#endif

} // namespace zako_io
