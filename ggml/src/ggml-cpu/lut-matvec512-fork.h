// fork: IQ1_S x Q8_K rows from lookup tables on AVX-512 (F, BW, VL, VBMI, VNNI), 64 rows a zmm: the kernel pick's variants z2, z4, z8
// (lut-matvec-fork.h's LUT_N_VAR) beside the AVX2 kernels of that file. The 4 ternary weights of a group are ONE 7-bit code (3^4 = 81 values), so a
// group's value comes from one 128-entry table (vpermi2b, two zmm) where the AVX2 kernel looks its + and - planes up in 16-entry tables: 2 lookups
// and 2 adds per 4 weights and 64 rows against 4 and 4 per 32 rows. vpermi2b reads bits 0-6 of an index byte: bit 7 carries the row's scale code
// (4 bits a sub-block in 4 of its 8 index bytes), so the copy is 66 bytes per 256 weights (AVX2 copy 70, IQ1_S itself 50) and a group of 64 rows is
// one cache line. The scale step is one vpdpwssd per 16 rows (VNNI). Bit-identical to lut1_dot: the same int32 per row and block, the same float
// steps (tests/test-lut-matvec-fork.cpp).
// Measured, W10 (Ryzen 9 8945HS, Zen 4: 512-bit instructions run as two halves), one thread, rows in cache: 1.5 ns per 256 weights against 2.4 for
// the AVX2 tables; the plain port of the AVX2 kernel to zmm (vpshufb on the same copy) took 3.3 and is not here, a VNNI dot on gathered grid rows
// 15.3 against 10.1 for the AVX2 dot. From RAM (bench of 2026-12-20): 2 threads 104 us an op against 151, 16 threads both at what RAM gives (100).
#pragma once

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VBMI__) && defined(__AVX512VNNI__) && defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#define LUT_MATVEC512 1

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#if !defined(GGML_COMMON_DECL)
#define GGML_COMMON_DECL_CPP
#endif
#if !defined(GGML_COMMON_IMPL)
#define GGML_COMMON_IMPL_CPP
#endif
#include "../ggml-common.h"   // block types and grids (static const, one copy per TU: every function here is static)

struct lutz1_block {          // 64 rows of one block of 256 weights
    uint8_t  idx[64][64];     // [group of 4 weights][row]: bits 0-6 the ternary code t0 + 3 t1 + 9 t2 + 27 t3 (trit 0: 0, 1: +1, 2: -1);
                              // bit 7 of groups 8 sb + j, j = 0..3: bit j of the row's code of sub-block sb (3-bit scale | delta sign << 3)
    uint16_t d[64];           // fp16 d; position 16 i + 4 j + m holds row 16 j + 4 i + m (the order the kernel's int32 lanes come in)
};
static_assert(sizeof(lutz1_block) == 66 * 64, "lutz1_block is 66 cache lines");
static const size_t lutz1_tab_bytes = 64 * 256;   // per block of 256 activations: per group lo[128] (v & 31) and hi[128] (v >> 5)

// a grid entry's two codes (weights 0-3, 4-7), built once from ggml's grid
static const uint16_t * lutz1_code_tab() {
    static const uint16_t * const tab = [] {
        static uint16_t t[2048];
        for (int i = 0; i < 2048; ++i) {
            const int8_t * grid = (const int8_t *) (iq1s_grid + i);
            int c[2] = { 0, 0 };
            for (int h = 0; h < 2; ++h) { for (int j = 0, p = 1; j < 4; ++j, p *= 3) { c[h] += (grid[4 * h + j] == 1 ? 1 : grid[4 * h + j] == -1 ? 2 : 0) * p; } }
            t[i] = (uint16_t) (c[0] | c[1] << 8);
        }
        return t;
    }();
    return tab;
}

// 64 IQ1_S rows of row_blocks blocks each (row r block b at x[r * row_blocks + b]) -> row_blocks lutz1_blocks
static void lutz1_repack(const block_iq1_s * x, int row_blocks, lutz1_block * out) {
    const uint16_t * T = lutz1_code_tab();
    for (int b = 0; b < row_blocks; ++b) {
        lutz1_block & o = out[b];
        for (int r = 0; r < 64; ++r) {
            const block_iq1_s & xb = x[(size_t) r * row_blocks + b];
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t qh = xb.qh[ib];
                for (int l = 0; l < 4; ++l) {
                    const uint16_t c = T[xb.qs[4 * ib + l] | (((qh >> 3 * l) & 7) << 8)];
                    const uint32_t s0 = l < 2 ? ((qh >> (12 + 2 * l)) & 1) << 7 : 0, s1 = l < 2 ? ((qh >> (13 + 2 * l)) & 1) << 7 : 0;
                    o.idx[8 * ib + 2 * l][r]     = (uint8_t) ((c & 255) | s0);
                    o.idx[8 * ib + 2 * l + 1][r] = (uint8_t) ((c >> 8) | s1);
                }
            }
            o.d[16 * ((r >> 2) & 3) + 4 * (r >> 4) + (r & 3)] = xb.d;
        }
    }
}

// The tables of blocks [b0, b1) at tab + lutz1_tab_bytes * b: for every code the group's sum v = sum of +-activations, as v & 31 and v >> 5.
// |v| <= 4 * 127, so v >> 5 is in -16..15 and 8 groups add up in a signed byte (an activation of -128, which quantize_row_q8_K never gives, could
// reach 16). 16 codes a vpdpbusd: (activation + 128 as u8) x (trit as s8), the bias term is the accumulator's start.
struct lutz1_consts { alignas(64) int8_t w[6][64]; alignas(64) int32_t bias[6][16]; };
static const lutz1_consts * lutz1_k() {
    static const lutz1_consts * const p = [] {
        static lutz1_consts k;
        memset(&k, 0, sizeof(k));
        for (int c = 0; c < 81; ++c) {
            int s = 0;
            for (int j = 0, q = c; j < 4; ++j, q /= 3) { const int wv = q % 3 == 1 ? 1 : q % 3 == 2 ? -1 : 0; k.w[c / 16][4 * (c % 16) + j] = (int8_t) wv; s += wv; }
            k.bias[c / 16][c % 16] = -128 * s;
        }
        return &k;
    }();
    return p;
}
static void lutz1_tables(const block_q8_K * y, int b0, int b1, uint8_t * tab) {
    const lutz1_consts * K = lutz1_k();
    __m512i W[6], B[6];
    for (int j = 0; j < 6; ++j) { W[j] = _mm512_load_si512(K->w[j]); B[j] = _mm512_load_si512(K->bias[j]); }
    const __m512i m31 = _mm512_set1_epi32(31), flip = _mm512_set1_epi32((int) 0x80808080);
    for (int b = b0; b < b1; ++b) {
        for (int g = 0; g < 64; ++g) {
            int32_t a4;
            memcpy(&a4, y[b].qs + 4 * g, 4);
            const __m512i a = _mm512_xor_si512(_mm512_set1_epi32(a4), flip);
            uint8_t * t = tab + 256 * ((size_t) 64 * b + g);
            for (int j = 0; j < 6; ++j) {   // codes 16 j .. 16 j + 15 (81..95: 0); bytes 96..127 of both parts are never indexed
                const __m512i v = _mm512_dpbusd_epi32(B[j], a, W[j]);
                _mm_storeu_si128((__m128i *) (t + 16 * j), _mm512_cvtepi32_epi8(_mm512_and_si512(v, m31)));
                _mm_storeu_si128((__m128i *) (t + 128 + 16 * j), _mm512_cvtepi32_epi8(_mm512_srai_epi32(v, 5)));
            }
        }
    }
}

// scale code -> dword [8 (2s+1) | +-(2s+1) << 16]: the multipliers of the pair (the sub-block's sum, the activations' sum)
struct lutz_sc { alignas(64) uint32_t t[16]; alignas(64) uint8_t shz[4][64]; };
static const lutz_sc * lutz_sc_k() {
    static const lutz_sc * const p = [] {
        static lutz_sc k;
        for (int c = 0; c < 16; ++c) { const int ls = 2 * (c & 7) + 1; k.t[c] = (uint32_t) (8 * ls) | (uint32_t) (uint16_t) (int16_t) (c & 8 ? -ls : ls) << 16; }
        for (int i = 0; i < 4; ++i) { for (int l = 0; l < 64; ++l) { k.shz[i][l] = l % 4 == 0 ? (uint8_t) (4 * i + (l % 16) / 4) : 0x80; } }   // byte 4i+m of a lane -> its dword m
        return &k;
    }();
    return p;
}

// One sub-block's step for 64 rows: lo (sums of v & 31, u8), hi (sums of v >> 5, s8), the rows' scale codes c (a byte each), bs the activations' sum
// (int16 in every word): acc[i] lane 4 j + m (row 16 j + 4 i + m) += 8 ls (lo + 32 hi) + (+-ls) bs. The table and the shuffles stay memory operands:
// a kernel of 8 batches has no register to spare (24 hold its byte sums).
static inline void lutz_scale(__m512i lo, __m512i hi, __m512i c, __m512i bs, const lutz_sc * K, __m512i * acc) {
    const __m512i c32 = _mm512_set1_epi8(32), c1 = _mm512_set1_epi8(1);
    const __m512i s0 = _mm512_maddubs_epi16(_mm512_unpacklo_epi8(lo, c32), _mm512_unpacklo_epi8(c1, hi));   // rows 16 j + 0..7: lo * 1 + 32 * hi
    const __m512i s1 = _mm512_maddubs_epi16(_mm512_unpackhi_epi8(lo, c32), _mm512_unpackhi_epi8(c1, hi));   // rows 16 j + 8..15
    acc[0] = _mm512_dpwssd_epi32(acc[0], _mm512_unpacklo_epi16(s0, bs), _mm512_permutexvar_epi32(_mm512_shuffle_epi8(c, _mm512_load_si512(K->shz[0])), _mm512_load_si512(K->t)));
    acc[1] = _mm512_dpwssd_epi32(acc[1], _mm512_unpackhi_epi16(s0, bs), _mm512_permutexvar_epi32(_mm512_shuffle_epi8(c, _mm512_load_si512(K->shz[1])), _mm512_load_si512(K->t)));
    acc[2] = _mm512_dpwssd_epi32(acc[2], _mm512_unpacklo_epi16(s1, bs), _mm512_permutexvar_epi32(_mm512_shuffle_epi8(c, _mm512_load_si512(K->shz[2])), _mm512_load_si512(K->t)));
    acc[3] = _mm512_dpwssd_epi32(acc[3], _mm512_unpackhi_epi16(s1, bs), _mm512_permutexvar_epi32(_mm512_shuffle_epi8(c, _mm512_load_si512(K->shz[3])), _mm512_load_si512(K->t)));
}
// the 64 rows of accf[0..3] (lane 4 j + m of accf[i]: row 16 j + 4 i + m) to out
static inline void lutz_out64(const __m512 * accf, float * out) {
    alignas(64) float tmp[64];
    for (int i = 0; i < 4; ++i) { _mm512_store_ps(tmp + 16 * i, accf[i]); }
    for (int i = 0; i < 4; ++i) { for (int j = 0; j < 4; ++j) { for (int m = 0; m < 4; ++m) { out[16 * j + 4 * i + m] = tmp[16 * i + 4 * j + m]; } } }
}

// NT batches of 64 rows at once (batch k at w + k * nb): a group's four table lines are loaded once for the NT batches (the tables, 16 KiB a block,
// come from L2: 4 lines a group against the one line of weights a batch reads; W10, Ryzen 8945HS, 2 threads from RAM: 128 rows a call 160 us an
// op of 8 matrices of 2048 x 1024, 256 rows 119, 512 rows 104, the AVX2 tables 151). Asking for the weights ahead (prefetch) was slower there.
template <int NT>
static inline void lutz1_dot(const lutz1_block * w, int nb, const block_q8_K * y, const uint8_t * tab, float * out) {
    const lutz_sc * K = lutz_sc_k();
    const __m512i cbit[4] = { _mm512_set1_epi8(1), _mm512_set1_epi8(2), _mm512_set1_epi8(4), _mm512_set1_epi8(8) };
    __m512 accf[NT][4];
    for (int k = 0; k < NT; ++k) { for (int i = 0; i < 4; ++i) { accf[k][i] = _mm512_setzero_ps(); } }
    for (int b = 0; b < nb; ++b) {
        __m512i acc[NT][4];
        for (int k = 0; k < NT; ++k) { for (int i = 0; i < 4; ++i) { acc[k][i] = _mm512_setzero_si512(); } }
        for (int sb = 0; sb < 8; ++sb) {
            __m512i lo[NT], hi[NT], c[NT];   // c: the rows' scale codes, a byte each, from bit 7 of the first four groups
            _Pragma("GCC unroll 8")
            for (int g = 0; g < 8; ++g) {
                const uint8_t * t = tab + 256 * ((size_t) 64 * b + 8 * sb + g);
                const __m512i tla = _mm512_loadu_si512(t), tlb = _mm512_loadu_si512(t + 64), tha = _mm512_loadu_si512(t + 128), thb = _mm512_loadu_si512(t + 192);
                _Pragma("GCC unroll 8")
                for (int k = 0; k < NT; ++k) {
                    const uint8_t * ip = w[(size_t) k * nb + b].idx[8 * sb + g];
                    const __m512i ix = _mm512_loadu_si512(ip);
                    if (g < 4) { const __mmask64 m = _mm512_movepi8_mask(ix); c[k] = g ? _mm512_mask_add_epi8(c[k], m, c[k], cbit[g]) : _mm512_maskz_mov_epi8(m, cbit[0]); }
                    const __m512i l = _mm512_permutex2var_epi8(tla, ix, tlb), h = _mm512_permutex2var_epi8(tha, ix, thb);
                    lo[k] = g ? _mm512_add_epi8(lo[k], l) : l;
                    hi[k] = g ? _mm512_add_epi8(hi[k], h) : h;
                }
            }
            const __m512i bs = _mm512_set1_epi16((short) (y[b].bsums[2 * sb] + y[b].bsums[2 * sb + 1]));
            _Pragma("GCC unroll 8")
            for (int k = 0; k < NT; ++k) { lutz_scale(lo[k], hi[k], c[k], bs, K, acc[k]); }
        }
        const __m512 dy = _mm512_set1_ps(y[b].d * 0.125f);
        for (int k = 0; k < NT; ++k) {
            for (int i = 0; i < 4; ++i) {
                const __m512 dx = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (w[(size_t) k * nb + b].d + 16 * i)));
                accf[k][i] = _mm512_fmadd_ps(_mm512_mul_ps(dx, dy), _mm512_cvtepi32_ps(acc[k][i]), accf[k][i]);
            }
        }
    }
    for (int k = 0; k < NT; ++k) { lutz_out64(accf[k], out + 64 * k); }
}

#endif // AVX-512 F, BW, VL, VBMI, VNNI
