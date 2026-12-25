#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>

#include "../csrc/include/parallel_slab_loader.hpp"

int main() {
    const std::string path = "/dev/shm/test_zako_parallel_pread.bin";
    constexpr size_t kSize = 12ULL * 1024ULL * 1024ULL + 137; // > 8 MiB, non-aligned tail
    std::vector<uint8_t> src(kSize);
    for (size_t i = 0; i < kSize; ++i) {
        src[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }
    int wfd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
    assert(wfd >= 0);
    size_t written = 0;
    while (written < kSize) {
        ssize_t w = ::write(wfd, src.data() + written, kSize - written);
        assert(w > 0);
        written += static_cast<size_t>(w);
    }
    ::close(wfd);

    int rfd = ::open(path.c_str(), O_RDONLY);
    assert(rfd >= 0);

    // Case 1: Small slice (< 8 MiB, single-thread path)
    std::vector<uint8_t> small_out(4096 + 77, 0);
    assert(zako_io::parallel_pread(rfd, small_out.data(), small_out.size(), 123, 8));
    for (size_t i = 0; i < small_out.size(); ++i) {
        assert(small_out[i] == src[123 + i]);
    }

    // Case 2: Large slice (>= 8 MiB, 8-thread parallel path with non-aligned offset & tail)
    const uint64_t off = 513;
    const size_t len = kSize - off;
    std::vector<uint8_t> big_out(len, 0);
    assert(zako_io::parallel_pread(rfd, big_out.data(), big_out.size(), off, 8));
    for (size_t i = 0; i < len; ++i) {
        assert(big_out[i] == src[off + i]);
    }

    ::close(rfd);
    ::unlink(path.c_str());
    {
        std::vector<uint8_t> dummy(8ULL * 1024ULL * 1024ULL);
        int werr = 0;
        bool ok_bad = zako_io::parallel_pread(-1, dummy.data(), dummy.size(), 0, 4, &werr);
        assert(!ok_bad && werr == EBADF);
    }
    std::printf("test_parallel_slab_loader: ALL CHECKS PASSED\n");
    return 0;
}
