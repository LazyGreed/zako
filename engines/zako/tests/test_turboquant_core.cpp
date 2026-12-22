#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>
#include "gemma4_turboquant.cuh"

int main() {
    constexpr int D = 256;
    std::vector<float> src(D), dq4(D), dq3(D);
    for (int i = 0; i < D; ++i) {
        src[i] = sinf(i * 0.21f) + ((i % 31 == 0) ? 4.5f : 0.0f);
    }
    std::vector<uint8_t> buf4(132);
    std::vector<uint8_t> buf3(100);
    assert(buf4.size() == 132);
    assert(buf3.size() == 100);

    gemma4::turbo_quantize_head_host<D, 4>(src.data(), buf4.data());
    gemma4::turbo_dequantize_head_host<D, 4>(buf4.data(), dq4.data());
    gemma4::turbo_rotate_inverse_host<D>(dq4.data());
    gemma4::turbo_quantize_head_host<D, 3>(src.data(), buf3.data());
    gemma4::turbo_dequantize_head_host<D, 3>(buf3.data(), dq3.data());
    gemma4::turbo_rotate_inverse_host<D>(dq3.data());

    auto cos_sim = [](const std::vector<float>& a, const std::vector<float>& b) {
        double dot = 0, na = 0, nb = 0;
        for (size_t i = 0; i < a.size(); ++i) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
        return dot / sqrt(na * nb);
    };
    double c4 = cos_sim(src, dq4), c3 = cos_sim(src, dq3);
    assert(c4 > 0.990);
    assert(c3 > 0.970);
    printf("PASS: test_turboquant_core (d=256: turbo4_cos=%.5f 132B/hd, turbo3_cos=%.5f 100B/hd)\n", c4, c3);
    return 0;
}
