// src/models/mistral5/tp_flash_mxfp4_test.cpp - host-only, CPU-only synthetic regression test for the Mistral-5-Flash
// routed-expert MXFP4 (GGML type 39) layout and scalar kernels in the repository's ggml_quants.c.
//
// SYNTHETIC TEST DATA ONLY: this is NOT a live pack parity test and does not read model weights.  It validates:
//   - the Flash expert geometry: up [7168 x 1536] and down [1536 x 7168], 32 values per 17-byte block,
//     5,849,088 bytes per projection and 11,698,176 bytes per expert blob;
//   - MXFP4 nibble packing (byte j: low nibble = value j, high nibble = value j + 16) and E8M0 scales against an
//     independent OCP E2M1 + E8M0 decoder, including both signs, -0 code, min/max finite scales, boundaries and zero;
//   - real ggml_quants scalar packing/dequantization/dot products for both matrix directions at their full widths.
//
// Every check reports a failure and returns a nonzero section exit code even when asserts are compiled out (release).

#define GGML_COMMON_DECL_CPP
#include "basalt/ggml/ggml_common.h"
#include "basalt/ggml/ggml.h"

#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <vector>

namespace {

constexpr int64_t kLatent = 1536;  // expert latent width: up columns, down rows
constexpr int64_t kFf = 7168;      // expert intermediate width: up rows, down columns
constexpr int kBlock = 32;
constexpr size_t kBlockBytes = 17;
constexpr size_t kUpBytes = 5849088;
constexpr size_t kDownBytes = 5849088;
constexpr size_t kBlobBytes = 11698176;

// Exit codes are section-tagged so a release-mode failure is meaningful without asserts or a debugger.
constexpr int kExitGeometry = 1;
constexpr int kExitDecode = 2;
constexpr int kExitPack = 3;
constexpr int kExitDot = 4;
constexpr int kExitAlloc = 5;

int g_failures = 0;
int g_exit_code = 0;

void report_fail(int code, const char* file, int line, const char* fmt, ...) {
    ++g_failures;
    if (g_exit_code == 0) g_exit_code = code;
    std::printf("FAIL[%d] %s:%d: ", code, file, line);
    va_list ap;
    va_start(ap, fmt);
    std::vprintf(fmt, ap);
    va_end(ap);
    std::printf("\n");
}

#define CHECK(code, cond)                                                                              \
    do {                                                                                               \
        if (!(cond)) report_fail((code), __FILE__, __LINE__, "%s", #cond);                             \
    } while (0)

#define CHECKF(code, cond, ...)                                                                        \
    do {                                                                                               \
        if (!(cond)) report_fail((code), __FILE__, __LINE__, __VA_ARGS__);                             \
    } while (0)

// ---------------------------------------------------------------------------------------------------------------------
// Independent OCP MXFP4 decoder and helpers.  Deliberately does not use ggml's kvalues_mxfp4 or E8M0 helper.

constexpr uint8_t kNibbleAll[16] = {
    0xF0, 0xE1, 0xD2, 0xC3, 0xB4, 0xA5, 0x96, 0x87,
    0x78, 0x69, 0x5A, 0x4B, 0x3C, 0x2D, 0x1E, 0x0F,
};  // low nibbles 0..15, high nibbles 15..0 (all codes, signs, zero/negative-zero, +/-6)

constexpr uint8_t kBoundary[16] = {
    0x00, 0xFF, 0x0F, 0xF0, 0x78, 0x87, 0x08, 0x80,
    0x7F, 0xF7, 0x11, 0xEE, 0x23, 0xCD, 0x45, 0xBA,
};  // bytes at nibble/word boundaries: 0x00, 0xFF, nibble swaps, sign-bit-only high/low, 0x80

double independent_e2m1(uint8_t code) {
    static constexpr double kMag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double v = kMag[code & 7u];
    return (code & 8u) && v != 0.0 ? -v : v;  // code 8 (-0) is treated as +0, matching ggml's integer 0
}

double independent_e8m0_scale(uint8_t e) {
    // UE8M0 byte e encodes 2^(e - 127).  ggml stores doubled E2M1 codes and halves the scale; the product is equal.
    return std::ldexp(1.0, static_cast<int>(e) - 127);
}

const uint8_t* raw_bytes(const block_mxfp4& b) { return reinterpret_cast<const uint8_t*>(&b); }

uint8_t independent_nibble(const uint8_t* raw17, int index) {
    // Layout under test: byte 0 is e, bytes 1..16 are nibble pairs; low nibble -> index j, high nibble -> j + 16.
    const uint8_t byte = raw17[1 + (index & 15)];
    return index < 16 ? static_cast<uint8_t>(byte & 0x0Fu) : static_cast<uint8_t>(byte >> 4);
}

float independent_decode_at(const uint8_t* raw17, int index) {
    return static_cast<float>(independent_e2m1(independent_nibble(raw17, index)) *
                              independent_e8m0_scale(raw17[0]));
}

// Independent IEEE binary16 -> float (used for Q8_0 block scales in the independent dot reference).
float independent_fp16_to_fp32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            uint32_t shift = 0;
            while ((man & 0x0400u) == 0) {
                man <<= 1;
                ++shift;
            }
            const uint32_t out_exp = 113u - shift;
            bits = sign | (out_exp << 23) | ((man & 0x03FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof out);
    return out;
}

double independent_dot(int n, const block_mxfp4* w, const block_q8_0* a) {
    double total = 0.0;
    const int nb = n / kBlock;
    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t* raw = raw_bytes(w[ib]);
        const double scale = independent_e8m0_scale(raw[0]);
        const double ad = independent_fp16_to_fp32(a[ib].d);
        double block_sum = 0.0;
        for (int i = 0; i < kBlock; ++i) {
            block_sum += static_cast<double>(a[ib].qs[i]) * independent_e2m1(independent_nibble(raw, i));
        }
        total += ad * scale * block_sum;
    }
    return total;
}

void check_decode_match(const block_mxfp4* blocks, int nblocks, const float* got, const char* label) {
    for (int ib = 0; ib < nblocks; ++ib) {
        const uint8_t* raw = raw_bytes(blocks[ib]);
        for (int i = 0; i < kBlock; ++i) {
            const float expect = independent_decode_at(raw, i);
            const float actual = got[ib * kBlock + i];
            if (!(actual == expect)) {
                report_fail(kExitDecode, __FILE__, __LINE__,
                            "%s: block %d elem %d mismatch: got %.9g expected %.9g (e=%u byte=0x%02x)",
                            label, ib, i, static_cast<double>(actual), static_cast<double>(expect),
                            static_cast<unsigned>(raw[0]), static_cast<unsigned>(raw[1 + (i & 15)]));
                return;
            }
        }
    }
}

struct Lcg {
    uint32_t state;
    uint32_t next() {
        state = state * 1664525u + 1013904223u;
        return state;
    }
    double unit() { return static_cast<double>(next() >> 8) * (1.0 / 16777216.0); }  // [0, 1)
};

void fill_block(block_mxfp4& b, uint8_t e, const uint8_t qs[16]) {
    b.e = e;
    std::memcpy(b.qs, qs, sizeof b.qs);
}

void fill_deterministic_row(std::vector<block_mxfp4>& row, uint32_t seed) {
    static constexpr uint8_t kScales[8] = {127, 128, 126, 133, 122, 0, 1, 130};
    Lcg rng{seed};
    for (size_t ib = 0; ib < row.size(); ++ib) {
        block_mxfp4& b = row[ib];
        b.e = kScales[ib % 8];
        for (int j = 0; j < 16; ++j) {
            uint8_t byte;
            if (ib == 0) {
                byte = kBoundary[j];
            } else if (ib == 1) {
                byte = kNibbleAll[j];
            } else {
                byte = static_cast<uint8_t>(rng.next() >> 24);
                if (((ib + static_cast<size_t>(j)) % 19) == 0) byte = kBoundary[(j + ib) % 16];
            }
            b.qs[j] = byte;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Section 1: API metadata and Flash up/down byte geometry.

void test_geometry() {
    const int before = g_failures;
    const ggml_type_traits* tr = ggml_get_type_traits(GGML_TYPE_MXFP4);
    CHECK(kExitGeometry, tr != nullptr);
    if (tr != nullptr) {
        CHECK(kExitGeometry, tr->blck_size == kBlock);
        CHECK(kExitGeometry, tr->type_size == kBlockBytes);
        CHECK(kExitGeometry, tr->to_float != nullptr);
        CHECK(kExitGeometry, tr->from_float_ref != nullptr);
        CHECK(kExitGeometry, tr->type_name != nullptr && std::strcmp(tr->type_name, "mxfp4") == 0);
    }
    CHECK(kExitGeometry, static_cast<int>(GGML_TYPE_MXFP4) == 39);
    CHECK(kExitGeometry, ggml_blck_size(GGML_TYPE_MXFP4) == kBlock);
    CHECK(kExitGeometry, ggml_type_size(GGML_TYPE_MXFP4) == kBlockBytes);
    const char* type_name = ggml_type_name(GGML_TYPE_MXFP4);
    CHECK(kExitGeometry, type_name != nullptr && std::strcmp(type_name, "mxfp4") == 0);
    CHECK(kExitGeometry, static_cast<int64_t>(QK_MXFP4) == kBlock);
    CHECK(kExitGeometry, static_cast<int64_t>(QK8_0) == kBlock);
    CHECK(kExitGeometry, sizeof(block_mxfp4) == kBlockBytes);
    CHECK(kExitGeometry, offsetof(block_mxfp4, e) == 0);
    CHECK(kExitGeometry, offsetof(block_mxfp4, qs) == 1);
    CHECK(kExitGeometry, sizeof(block_q8_0) == 34);
    CHECK(kExitGeometry, kLatent % kBlock == 0);
    CHECK(kExitGeometry, kFf % kBlock == 0);

    const size_t row_n1536 = ggml_row_size(GGML_TYPE_MXFP4, kLatent);
    const size_t row_n7168 = ggml_row_size(GGML_TYPE_MXFP4, kFf);
    CHECKF(kExitGeometry, row_n1536 == 48u * kBlockBytes, "row_size(1536)=%zu expected %zu", row_n1536, 48u * kBlockBytes);
    CHECKF(kExitGeometry, row_n7168 == 224u * kBlockBytes, "row_size(7168)=%zu expected %zu", row_n7168, 224u * kBlockBytes);

    const uint64_t up = static_cast<uint64_t>(kFf) * static_cast<uint64_t>(row_n1536);       // up: [7168 x 1536]
    const uint64_t down = static_cast<uint64_t>(kLatent) * static_cast<uint64_t>(row_n7168);  // down: [1536 x 7168]
    const uint64_t blob = up + down;
    CHECKF(kExitGeometry, up == kUpBytes, "up projection bytes=%llu expected %zu", static_cast<unsigned long long>(up), kUpBytes);
    CHECKF(kExitGeometry, down == kDownBytes, "down projection bytes=%llu expected %zu", static_cast<unsigned long long>(down), kDownBytes);
    CHECKF(kExitGeometry, blob == kBlobBytes, "expert blob bytes=%llu expected %zu", static_cast<unsigned long long>(blob), kBlobBytes);

    if (g_failures == before) {
        std::printf("PASS geometry/API (synthetic): up [7168x1536]=%llu B, down [1536x7168]=%llu B, blob=%llu B\n",
                    static_cast<unsigned long long>(up), static_cast<unsigned long long>(down),
                    static_cast<unsigned long long>(blob));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Section 2: independent E2M1 + E8M0 decoding against ggml's dequantizer, with signs, scales, nibble positions,
// boundaries and zero blocks.

void test_decode() {
    const int before = g_failures;
    const ggml_type_traits* tr = ggml_get_type_traits(GGML_TYPE_MXFP4);
    if (tr == nullptr || tr->to_float == nullptr) {
        CHECKF(kExitDecode, false, "MXFP4 dequantizer traits unavailable");
        return;
    }

    // Hand-checked nibble positions and boundary codes at e = 127 (scale 2^0 = 1, so value = E2M1 code).
    {
        block_mxfp4 b{};
        b.e = 127;
        b.qs[0] = 0x21;   // low code 1 (+0.5) -> elem 0, high code 2 (+1.0) -> elem 16
        b.qs[1] = 0x98;   // low code 8 (-0) -> elem 1, high code 9 (-0.5) -> elem 17
        b.qs[15] = 0x7F;  // low code 15 (-6) -> elem 15, high code 7 (+6) -> elem 31
        float y[32] = {};
        tr->to_float(&b, y, kBlock);
        CHECKF(kExitDecode, y[0] == 0.5f, "low nibble position: y[0]=%.9g expected 0.5", static_cast<double>(y[0]));
        CHECKF(kExitDecode, y[16] == 1.0f, "high nibble position: y[16]=%.9g expected 1.0", static_cast<double>(y[16]));
        CHECKF(kExitDecode, y[1] == 0.0f, "negative-zero code 8: y[1]=%.9g expected 0", static_cast<double>(y[1]));
        CHECKF(kExitDecode, y[17] == -0.5f, "negative half: y[17]=%.9g expected -0.5", static_cast<double>(y[17]));
        CHECKF(kExitDecode, y[15] == -6.0f, "low boundary -6: y[15]=%.9g expected -6", static_cast<double>(y[15]));
        CHECKF(kExitDecode, y[31] == 6.0f, "high boundary +6: y[31]=%.9g expected 6", static_cast<double>(y[31]));
        check_decode_match(&b, 1, y, "hand-checked block");
    }

    // Representative scales: E8M0 zeros/subnormals, mid-range, and the largest finite scale that does not overflow
    // with code +/-6 (e = 252 -> 6 * 2^125).  Each scale gets an all-codes block and a boundary-byte block.
    static constexpr uint8_t kScales[] = {0, 1, 2, 126, 127, 128, 252};
    for (size_t si = 0; si < sizeof kScales / sizeof kScales[0]; ++si) {
        const uint8_t e = kScales[si];
        block_mxfp4 blocks[2]{};
        fill_block(blocks[0], e, kNibbleAll);
        fill_block(blocks[1], e, kBoundary);
        float y[2 * kBlock] = {};
        tr->to_float(blocks, y, 2 * kBlock);
        char label[64];
        std::snprintf(label, sizeof label, "scale sweep e=%u", static_cast<unsigned>(e));
        check_decode_match(blocks, 2, y, label);
    }

    // Zero blocks: E8M0 e = 0 and e = 127 with all-zero nibbles decode to +0 everywhere.
    static constexpr uint8_t kZeroScales[] = {0, 127};
    for (size_t si = 0; si < sizeof kZeroScales / sizeof kZeroScales[0]; ++si) {
        block_mxfp4 z{};
        z.e = kZeroScales[si];
        float y[kBlock];
        for (float& v : y) v = -1.0f;
        tr->to_float(&z, y, kBlock);
        for (int i = 0; i < kBlock; ++i) {
            CHECKF(kExitDecode, y[i] == 0.0f, "zero block e=%u elem %d decoded %.9g expected 0",
                   static_cast<unsigned>(z.e), i, static_cast<double>(y[i]));
        }
        check_decode_match(&z, 1, y, "zero block");
    }

    // Mixed three-block row checks block stride (17 bytes) and distinct scales together.
    {
        block_mxfp4 row[3]{};
        fill_block(row[0], 0, kBoundary);
        fill_block(row[1], 127, kNibbleAll);
        fill_block(row[2], 128, kBoundary);
        float y[3 * kBlock] = {};
        tr->to_float(row, y, 3 * kBlock);
        check_decode_match(row, 3, y, "mixed 3-block row");
    }

    if (g_failures == before) {
        std::printf("PASS independent E2M1+E8M0 decode: nibble positions, signs, scales {0,1,2,126,127,128,252}, zero\n");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Section 3: MXFP4 packing via ggml_quants (quantizer table entry and ggml_quantize_chunk) at 1536 and 7168 widths.

void test_pack() {
    const int before = g_failures;
    const ggml_type_traits* tr = ggml_get_type_traits(GGML_TYPE_MXFP4);
    if (tr == nullptr || tr->from_float_ref == nullptr || tr->to_float == nullptr) {
        CHECKF(kExitPack, false, "MXFP4 quantizer traits unavailable");
        return;
    }

    // Exact 32-value block: all 16 nibble codes in both halves with asymmetric ordering (low nibbles 0..15,
    // high nibbles 15..0), so every position's low and high expected codes differ and a low/high nibble swap
    // cannot alias.  Values are exact E2M1 values, amax = 6 so e = floor(log2(6)) - 2 + 127 = 127.
    // Code 8 (-0) canonicalizes to code 0 on quantization; expected codes account for that.
    {
        float src[kBlock];
        uint8_t expect_code[kBlock];
        for (int i = 0; i < kBlock; ++i) {
            const int code = i < 16 ? i : 31 - i;
            src[i] = static_cast<float>(independent_e2m1(static_cast<uint8_t>(code)));
            expect_code[i] = code == 8 ? 0 : static_cast<uint8_t>(code);
        }
        for (int j = 0; j < 16; ++j) {
            CHECKF(kExitPack, expect_code[j] != expect_code[j + 16],
                   "exact block positions %d must be asymmetric: low=%u high=%u", j,
                   static_cast<unsigned>(expect_code[j]), static_cast<unsigned>(expect_code[j + 16]));
        }
        block_mxfp4 packed{};
        std::memset(&packed, 0xA5, sizeof packed);
        tr->from_float_ref(src, &packed, kBlock);
        const uint8_t* raw = raw_bytes(packed);
        CHECKF(kExitPack, raw[0] == 127, "exact block e=%u expected 127", static_cast<unsigned>(raw[0]));
        for (int j = 0; j < 16; ++j) {
            const uint8_t lo = static_cast<uint8_t>(raw[1 + j] & 0x0Fu);
            const uint8_t hi = static_cast<uint8_t>(raw[1 + j] >> 4);
            CHECKF(kExitPack, lo == expect_code[j], "exact block byte %d low nibble=%u expected %u",
                   j, static_cast<unsigned>(lo), static_cast<unsigned>(expect_code[j]));
            CHECKF(kExitPack, hi == expect_code[j + 16], "exact block byte %d high nibble=%u expected %u",
                   j, static_cast<unsigned>(hi), static_cast<unsigned>(expect_code[j + 16]));
        }
        float out[kBlock] = {};
        tr->to_float(&packed, out, kBlock);
        for (int i = 0; i < kBlock; ++i) {
            const float expect = static_cast<float>(independent_e2m1(expect_code[i]));
            CHECKF(kExitPack, out[i] == expect, "exact block round-trip elem %d got %.9g expected %.9g",
                   i, static_cast<double>(out[i]), static_cast<double>(expect));
        }
    }

    // Zero block: e = 0, all qs bytes 0, dequantizes to +0 everywhere.
    {
        float zeros[kBlock] = {};
        block_mxfp4 z{};
        std::memset(&z, 0xA5, sizeof z);
        tr->from_float_ref(zeros, &z, kBlock);
        const uint8_t* raw = raw_bytes(z);
        CHECKF(kExitPack, raw[0] == 0, "zero block e=%u expected 0", static_cast<unsigned>(raw[0]));
        for (int j = 0; j < 16; ++j) {
            CHECKF(kExitPack, raw[1 + j] == 0, "zero block qs byte %d = 0x%02x expected 0", j,
                   static_cast<unsigned>(raw[1 + j]));
        }
        float out[kBlock];
        for (float& v : out) v = -1.0f;
        tr->to_float(&z, out, kBlock);
        for (int i = 0; i < kBlock; ++i) {
            CHECKF(kExitPack, out[i] == 0.0f, "zero block dequant elem %d = %.9g expected 0", i,
                   static_cast<double>(out[i]));
        }
    }

    // Full-width row packing with ggml_quantize_chunk: two rows at 1536 columns (an up projection row) and two at
    // 7168 columns (a down projection row).  Values are deterministic synthetic floats in [-6, 6).
    const auto check_rows = [&](int64_t cols, size_t row_bytes, uint32_t seed, const char* label) {
        constexpr int kRows = 2;
        const int64_t nb = cols / kBlock;
        std::vector<float> src(static_cast<size_t>(kRows) * static_cast<size_t>(cols));
        Lcg rng{seed};
        for (float& v : src) v = static_cast<float>(-6.0 + 12.0 * rng.unit());
        std::vector<block_mxfp4> packed(static_cast<size_t>(kRows) * static_cast<size_t>(nb));
        const size_t written = ggml_quantize_chunk(GGML_TYPE_MXFP4, src.data(), packed.data(), 0, kRows, cols);
        CHECKF(kExitPack, written == static_cast<size_t>(kRows) * row_bytes, "%s: ggml_quantize_chunk wrote %zu B expected %zu B",
               label, written, static_cast<size_t>(kRows) * row_bytes);
        CHECKF(kExitPack, ggml_row_size(GGML_TYPE_MXFP4, cols) == row_bytes, "%s: row_size=%zu expected %zu",
               label, ggml_row_size(GGML_TYPE_MXFP4, cols), row_bytes);
        std::vector<float> out(static_cast<size_t>(kRows) * static_cast<size_t>(cols));
        for (int r = 0; r < kRows; ++r) {
            tr->to_float(packed.data() + static_cast<size_t>(r) * static_cast<size_t>(nb),
                         out.data() + static_cast<size_t>(r) * static_cast<size_t>(cols), cols);
            for (int64_t i = 0; i < cols; ++i) {
                const block_mxfp4& b = packed[static_cast<size_t>(r) * static_cast<size_t>(nb) + static_cast<size_t>(i / kBlock)];
                const uint8_t* raw = raw_bytes(b);
                const float expect = independent_decode_at(raw, static_cast<int>(i % kBlock));
                const float actual = out[static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(i)];
                if (!(actual == expect)) {
                    report_fail(kExitPack, __FILE__, __LINE__,
                                "%s: row %d elem %lld dequant %.9g != independent %.9g",
                                label, r, static_cast<long long>(i), static_cast<double>(actual),
                                static_cast<double>(expect));
                    return;
                }
                const float err = std::fabs(actual - src[static_cast<size_t>(r) * static_cast<size_t>(cols) +
                                                               static_cast<size_t>(i)]);
                if (!(err <= 1.0001f)) {
                    report_fail(kExitPack, __FILE__, __LINE__,
                                "%s: row %d elem %lld round-trip error %.9g exceeds 1.0001 (got %.9g)",
                                label, r, static_cast<long long>(i), static_cast<double>(err),
                                static_cast<double>(actual));
                    return;
                }
            }
        }
    };
    check_rows(kLatent, 48u * kBlockBytes, 0x13579BDFu, "up rows cols=1536");
    check_rows(kFf, 224u * kBlockBytes, 0x2468ACE0u, "down rows cols=7168");

    if (g_failures == before) {
        std::printf("PASS packing via ggml_quants: exact 32-code block, zero block, 2 rows x 1536 and 2 rows x 7168\n");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Section 4: real scalar MXFP4 x Q8_0 dots in both Flash directions.

double run_full_dot(const ggml_type_traits* q8, int64_t cols, uint32_t seed, float* got) {
    const size_t nb = static_cast<size_t>(cols / kBlock);
    std::vector<block_mxfp4> w(nb);
    fill_deterministic_row(w, seed);
    std::vector<float> act_f(static_cast<size_t>(cols));
    Lcg rng{seed ^ 0x9E3779B9u};
    for (float& v : act_f) v = static_cast<float>(-3.0 + 6.0 * rng.unit());
    std::vector<block_q8_0> act(nb);
    q8->from_float_ref(act_f.data(), act.data(), cols);
    *got = 0.0f;
    ggml_vec_dot_mxfp4_q8_0_ref(static_cast<int>(cols), got, w.data(), act.data());
    return independent_dot(static_cast<int>(cols), w.data(), act.data());
}

void test_dots() {
    const int before = g_failures;
    const ggml_type_traits* mm = ggml_get_type_traits(GGML_TYPE_MXFP4);
    const ggml_type_traits* q8 = ggml_get_type_traits(GGML_TYPE_Q8_0);
    if (mm == nullptr || q8 == nullptr || q8->from_float_ref == nullptr) {
        CHECKF(kExitDot, false, "MXFP4 or Q8_0 traits unavailable");
        return;
    }

    // Exact uniform blocks: e=127 all code 7 -> weight 6.0; Q8_0 d=1.0 (0x3C00), qs=1 -> 192 per 32-block.
    const auto run_uniform = [&](int64_t cols, float expected_exact, const char* label) {
        const size_t nb = static_cast<size_t>(cols / kBlock);
        std::vector<block_mxfp4> w(nb);
        for (block_mxfp4& b : w) {
            b.e = 127;
            std::memset(b.qs, 0x77, sizeof b.qs);  // low and high nibble code 7 (+6)
        }
        std::vector<block_q8_0> a(nb);
        for (block_q8_0& b : a) {
            b.d = 0x3C00;  // fp16 1.0
            for (int j = 0; j < kBlock; ++j) b.qs[j] = 1;
        }
        float dot = -12345.0f;
        ggml_vec_dot_mxfp4_q8_0_ref(static_cast<int>(cols), &dot, w.data(), a.data());
        CHECKF(kExitDot, dot == expected_exact, "%s uniform dot got %.9g expected %.9g",
               label, static_cast<double>(dot), static_cast<double>(expected_exact));

        std::vector<block_mxfp4> zero_w(nb);
        float zero_dot = -12345.0f;
        ggml_vec_dot_mxfp4_q8_0_ref(static_cast<int>(cols), &zero_dot, zero_w.data(), a.data());
        CHECKF(kExitDot, zero_dot == 0.0f, "%s zero-row dot got %.9g expected 0", label,
               static_cast<double>(zero_dot));
    };
    run_uniform(kLatent, 9216.0f, "up [7168x1536]");   // 48 blocks * 192
    run_uniform(kFf, 43008.0f, "down [1536x7168]");    // 224 blocks * 192

    // Deterministic full-width rows with boundary nibbles, many scales, both signs, and ggml-quantized Q8_0
    // activations, compared with an independent double-precision E2M1/E8M0/Q8_0 scalar reference.
    const auto check_full = [&](int64_t cols, uint32_t seed, const char* label, double* out_expected) {
        float dot = 0.0f;
        const double expected = run_full_dot(q8, cols, seed, &dot);
        *out_expected = expected;
        const double tol = 2e-5 * (std::fabs(expected) > 1.0 ? std::fabs(expected) : 1.0);
        CHECKF(kExitDot, std::isfinite(static_cast<double>(dot)), "%s dot is not finite: %.9g",
               label, static_cast<double>(dot));
        CHECKF(kExitDot, expected != 0.0, "%s dot is trivially zero", label);
        CHECKF(kExitDot, std::fabs(static_cast<double>(dot) - expected) <= tol,
               "%s dot %.9g differs from independent double reference %.12g (tol %.3g)",
               label, static_cast<double>(dot), expected, tol);
        return dot;
    };
    double up_expected = 0.0;
    double down_expected = 0.0;
    const float up_dot = check_full(kLatent, 0x12345678u, "up [7168x1536]", &up_expected);
    const float down_dot = check_full(kFf, 0x9ABCDEF0u, "down [1536x7168]", &down_expected);

    if (g_failures == before) {
        std::printf("PASS scalar dots: exact up=9216 down=43008; synthetic full-row up=%.6g (ref %.12g), down=%.6g (ref %.12g)\n",
                    static_cast<double>(up_dot), up_expected, static_cast<double>(down_dot), down_expected);
    }
}

}  // namespace

int main() {
    std::printf("mistral5_tp_flash_mxfp4_test: SYNTHETIC CPU-only MXFP4 regression (NOT live pack parity)\n");
    try {
        test_geometry();
        test_decode();
        test_pack();
        test_dots();
    } catch (const std::bad_alloc&) {
        std::printf("FAIL[%d] out of memory in synthetic MXFP4 test\n", kExitAlloc);
        return kExitAlloc;
    } catch (...) {
        std::printf("FAIL[%d] unexpected exception in synthetic MXFP4 test\n", kExitAlloc);
        return kExitAlloc;
    }
    if (g_failures != 0) {
        std::printf("mistral5_tp_flash_mxfp4_test: FAIL (%d failed check(s), exit code %d)\n", g_failures,
                    g_exit_code);
        return g_exit_code;
    }
    std::printf("mistral5_tp_flash_mxfp4_test: PASS\n");
    return 0;
}
