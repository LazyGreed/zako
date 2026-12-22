#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include "kernels_iq_nvfp4_moe.cuh"

__global__ void k_test_nvfp4_mma(const float* A, const float* B, float* D, float* A_dq, float* B_dq) {
    int lane = threadIdx.x;
    int gid = lane >> 2;
    int gth = lane & 3;
    __shared__ uint32_t sA[16][8], sB[8][8];
    __shared__ uint8_t  sSFA[16][4], sSFB[8][4];
    const float lut[16] = {0.f,0.5f,1.f,1.5f,2.f,3.f,4.f,6.f, -0.f,-0.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f};

    if (lane < 16) {
        int r = lane;
        for (int g = 0; g < 4; ++g) {
            float v[16];
            for (int i = 0; i < 16; ++i) v[i] = A[r * 64 + g * 16 + i];
            uint32_t lo, hi; uint8_t sf;
            q4iq::quant16_f32_to_nvfp4(v, lo, hi, sf);
            sSFA[r][g] = sf; sA[r][g * 2] = lo; sA[r][g * 2 + 1] = hi;
            float s = q4iq::ue4m3_to_f32(sf);
            for (int i = 0; i < 8; ++i) {
                A_dq[r * 64 + g * 16 + i]     = lut[(lo >> (4 * i)) & 0xF] * s;
                A_dq[r * 64 + g * 16 + 8 + i] = lut[(hi >> (4 * i)) & 0xF] * s;
            }
        }
    }
    if (lane < 8) {
        int c = lane;
        for (int g = 0; g < 4; ++g) {
            float v[16];
            for (int i = 0; i < 16; ++i) v[i] = B[c * 64 + g * 16 + i];
            uint32_t lo, hi; uint8_t sf;
            q4iq::quant16_f32_to_nvfp4(v, lo, hi, sf);
            sSFB[c][g] = sf; sB[c][g * 2] = lo; sB[c][g * 2 + 1] = hi;
            float s = q4iq::ue4m3_to_f32(sf);
            for (int i = 0; i < 8; ++i) {
                B_dq[c * 64 + g * 16 + i]     = lut[(lo >> (4 * i)) & 0xF] * s;
                B_dq[c * 64 + g * 16 + 8 + i] = lut[(hi >> (4 * i)) & 0xF] * s;
            }
        }
    }
    __syncthreads();

    uint32_t sfa = 0, sfb = 0;
    if (gth == 0) {
        sfa = (uint32_t)sSFA[gid][0] | ((uint32_t)sSFA[gid][1] << 8)
            | ((uint32_t)sSFA[gid][2] << 16) | ((uint32_t)sSFA[gid][3] << 24);
        sfb = (uint32_t)sSFB[gid][0] | ((uint32_t)sSFB[gid][1] << 8)
            | ((uint32_t)sSFB[gid][2] << 16) | ((uint32_t)sSFB[gid][3] << 24);
    } else if (gth == 1) {
        sfa = (uint32_t)sSFA[gid + 8][0] | ((uint32_t)sSFA[gid + 8][1] << 8)
            | ((uint32_t)sSFA[gid + 8][2] << 16) | ((uint32_t)sSFA[gid + 8][3] << 24);
    }

    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    q4iq::mma_m16n8k64_nvfp4_ue4m3(
        d0, d1, d2, d3,
        sA[gid][gth], sA[gid + 8][gth], sA[gid][gth + 4], sA[gid + 8][gth + 4],
        sB[gid][gth], sB[gid][gth + 4], sfa, sfb, 0, 0, 0, 0);
    D[(gid + 0) * 8 + gth * 2 + 0] = d0;
    D[(gid + 0) * 8 + gth * 2 + 1] = d1;
    D[(gid + 8) * 8 + gth * 2 + 0] = d2;
    D[(gid + 8) * 8 + gth * 2 + 1] = d3;
}

int main() {
    std::vector<float> hA(16 * 64), hB(8 * 64), hD(16 * 8), hAdq(16 * 64), hBdq(8 * 64);
    for (int i = 0; i < 16 * 64; ++i) hA[i] = sinf(i * 0.37f) * (1.0f + 0.5f * ((i / 16) % 4));
    for (int i = 0; i < 8 * 64; ++i)  hB[i] = cosf(i * 0.53f) * (1.0f + 0.5f * ((i / 16) % 4));
    float *dA, *dB, *dD, *dAdq, *dBdq;
    cudaMalloc(&dA, hA.size() * 4); cudaMalloc(&dB, hB.size() * 4); cudaMalloc(&dD, hD.size() * 4);
    cudaMalloc(&dAdq, hAdq.size() * 4); cudaMalloc(&dBdq, hBdq.size() * 4);
    cudaMemcpy(dA, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB.data(), hB.size() * 4, cudaMemcpyHostToDevice);
    k_test_nvfp4_mma<<<1, 32>>>(dA, dB, dD, dAdq, dBdq);
    if (cudaDeviceSynchronize() != cudaSuccess) return 1;
    cudaMemcpy(hD.data(), dD, hD.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hAdq.data(), dAdq, hAdq.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hBdq.data(), dBdq, hBdq.size() * 4, cudaMemcpyDeviceToHost);
    float max_err = 0.0f;
    for (int r = 0; r < 16; ++r)
        for (int c = 0; c < 8; ++c) {
            float ref = 0.0f;
            for (int k = 0; k < 64; ++k) ref += hAdq[r * 64 + k] * hBdq[c * 64 + k];
            if (!std::isfinite(hD[r * 8 + c])) return 2;
            max_err = fmaxf(max_err, fabsf(hD[r * 8 + c] - ref));
        }
    printf("PASS: test_nvfp4_moe_mma (max_abs_err=%.6e)\n", max_err);
    return (max_err < 1e-3f) ? 0 : 3;
}
