#pragma once
#include <cstdint>
#include <cstddef>

namespace lamq {

static constexpr uint64_t LAMQ_META_MAGIC = 0x31514D414C4E434EULL; // "NCNLAMQ1"
static constexpr int NUM_LAYERS  = 40;
static constexpr int NUM_EXPERTS = 256;
static constexpr int HIDDEN_DIM  = 2048;
static constexpr int INTER_DIM   = 512;
static constexpr int LUT_SIZE    = 4096;

struct __attribute__((packed)) LamqMetaHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t num_layers;
    uint32_t num_experts;
};
static_assert(sizeof(LamqMetaHeader) == 20, "LamqMetaHeader must be 20 bytes");

struct LamqExpEntry {
    uint64_t file_off;
    uint32_t nbytes;
    uint32_t gu_k;
    uint32_t dn_k;
    uint32_t is_hot;
    uint32_t gu_codes_off;
    uint32_t gu_scales_off;
    uint32_t gu_sout_off;
    uint32_t dn_codes_off;
    uint32_t dn_scales_off;
    uint32_t dn_sin_off;
    uint32_t dn_sout_off;
    uint32_t pad;
};
static_assert(sizeof(LamqExpEntry) == 56, "LamqExpEntry must be 56 bytes");

struct LamqBlobHeader {
    uint32_t gu_k;
    uint32_t dn_k;
    uint32_t gu_codes_off;
    uint32_t gu_scales_off;
    uint32_t gu_sout_off;
    uint32_t dn_codes_off;
    uint32_t dn_scales_off;
    uint32_t dn_sin_off;
    uint32_t dn_sout_off;
    uint32_t total_bytes;
};

} // namespace lamq
