// fork: IQ1_S x Q8_K rows from lookup tables on AVX-512 (F, BW, VL, VBMI, VNNI), 64 rows a zmm: the kernel pick's variants z2, z4, z8
// (lut-matvec-fork.h's LUT_N_VAR) beside the AVX2 kernels of that file. The 4 ternary weights of a group are ONE 7-bit code (3^4 = 81 values), so a
// group's value comes from one 128-entry table (vpermi2b, two zmm) where the AVX2 kernel looks its + and - planes up in 16-entry tables: 2 lookups
// and 2 adds per 4 weights and 64 rows against 4 and 4 per 32 rows. vpermi2b reads bits 0-6 of an index byte: bit 7 carries the row's scale code
// (4 bits a sub-block in 4 of its 8 index bytes), so the copy is 66 bytes per 256 weights (AVX2 copy 70, IQ1_S itself 50) and a group of 64 rows is
// one cache line. The scale step is one vpdpwssd per 16 rows (VNNI). Bit-identical to lut1_dot: the same int32 per row and block, the same float
// steps (tests/test-lut-matvec-fork.cpp).
// Measured, the 8 GB laptop (Ryzen 9 8945HS, Zen 4: 512-bit instructions run as two halves), one thread, rows in cache: 1.16 ns per 256 weights against 2.3 for
// the AVX2 tables; the plain port of the AVX2 kernel to zmm (vpshufb on the same copy) took 3.3 and is not here, a VNNI dot on gathered grid rows
// 15.3 against 10.1 for the AVX2 dot. From RAM (bench): 2 threads 104 us an op against 151, 16 threads both at what RAM gives (100).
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
#include "lut-matvec-fork.h"  // the AVX2 kernels: the IQ2 types' codes and scales come from their repack (lutc_block)

// Which loops are unrolled, measured (the 8 GB laptop, clang 22, rows in cache, ns per 256 weights, IQ1_S): the 8 groups of a sub-block kept a loop and only the
// batches unrolled 1.16 (256 rows a call); everything unrolled 1.41: the unrolled body holds more values than the 32 registers and spills them.
#if defined(__clang__)
#define LUT512_KEEP_LOOP _Pragma("clang loop unroll(disable)")
#else
#define LUT512_KEEP_LOOP _Pragma("GCC unroll 1")
#endif
#define LUT512_UNROLL _Pragma("GCC unroll 8")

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
// come from L2: 4 lines a group against the one line of weights a batch reads; the 8 GB laptop, Ryzen 8945HS, 2 threads from RAM: 128 rows a call 160 us an
// op of 8 matrices of 2048 x 1024, 256 rows 119, 512 rows 104, the AVX2 tables 151). Asking for the weights ahead (prefetch) was slower there.
template <int NT>
static inline void lutz1_dot(const lutz1_block * w, int nb, const block_q8_K * y, const uint8_t * tab, float * out) {
    // 8 batches: 24 byte sums and 4 table lines are more than the registers: the rows' scale codes are then built at the scale step, from the 4 index
    // lines again (in L1 by then; 1.24 ns per 256 weights against 1.50 with the codes summed in the loop; 2 and 4 batches are quicker with them in it)
    enum { RC = NT > 4 };
    const lutz_sc * K = lutz_sc_k();
    const __m512i cbit[4] = { _mm512_set1_epi8(1), _mm512_set1_epi8(2), _mm512_set1_epi8(4), _mm512_set1_epi8(8) }, c80 = _mm512_set1_epi8((char) 0x80);
    __m512 accf[NT][4];
    for (int k = 0; k < NT; ++k) { for (int i = 0; i < 4; ++i) { accf[k][i] = _mm512_setzero_ps(); } }
    for (int b = 0; b < nb; ++b) {
        __m512i acc[NT][4];
        for (int k = 0; k < NT; ++k) { for (int i = 0; i < 4; ++i) { acc[k][i] = _mm512_setzero_si512(); } }
        for (int sb = 0; sb < 8; ++sb) {
            __m512i lo[NT], hi[NT], c[NT];   // c: the rows' scale codes, a byte each, from bit 7 of the first four groups
            for (int k = 0; k < NT; ++k) { lo[k] = hi[k] = c[k] = _mm512_setzero_si512(); }
            LUT512_KEEP_LOOP
            for (int g = 0; g < 8; ++g) {
                const uint8_t * t = tab + 256 * ((size_t) 64 * b + 8 * sb + g);
                const __m512i tla = _mm512_loadu_si512(t), tlb = _mm512_loadu_si512(t + 64), tha = _mm512_loadu_si512(t + 128), thb = _mm512_loadu_si512(t + 192);
                LUT512_UNROLL
                for (int k = 0; k < NT; ++k) {
                    const __m512i ix = _mm512_loadu_si512(w[(size_t) k * nb + b].idx[8 * sb + g]);
                    if (!RC && g < 4) { c[k] = _mm512_mask_add_epi8(c[k], _mm512_movepi8_mask(ix), c[k], cbit[g]); }
                    lo[k] = _mm512_add_epi8(lo[k], _mm512_permutex2var_epi8(tla, ix, tlb));
                    hi[k] = _mm512_add_epi8(hi[k], _mm512_permutex2var_epi8(tha, ix, thb));
                }
            }
            const __m512i bs = _mm512_set1_epi16((short) (y[b].bsums[2 * sb] + y[b].bsums[2 * sb + 1]));
            LUT512_UNROLL
            for (int k = 0; k < NT; ++k) {
                if (RC) {
                    const uint8_t * ip = w[(size_t) k * nb + b].idx[8 * sb];
                    c[k] = _mm512_maskz_mov_epi8(_mm512_test_epi8_mask(c80, _mm512_loadu_si512(ip)), cbit[0]);
                    for (int g = 1; g < 4; ++g) { c[k] = _mm512_mask_add_epi8(c[k], _mm512_test_epi8_mask(c80, _mm512_loadu_si512(ip + 64 * g)), c[k], cbit[g]); }
                }
                lutz_scale(lo[k], hi[k], c[k], bs, K, acc[k]);
            }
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

// ================= IQ2_XXS, IQ2_XS, IQ2_S: a weight is +-8, +-25 or +-43 (6 values) times a scale 2 l + 1 per 32 (XXS) or 16 weights. Two weights are
// ONE code of 36 and a table entry is the pair's sum of products v (|v| <= 2 * 43 * 128), as its low byte and its high byte: one vpermi2b looks a part
// up for 32 rows x 2 pairs (two tables of 64 entries a zmm), vpmaddubsw adds a row's two pairs into its int16, and per scale one vpdpwssd takes
// (low, high) x (s, 256 s) into the row's int32: the same int32 per row and block as lutc_dot, the same float steps. The AVX2 kernel looks ONE weight
// up per vpshufb, in 3 parts, for 32 rows.
// The codes are 6 bits and stored packed: 96 bytes per 256 weights where the AVX2 copy's 4-bit codes take 128 (102 against 134 for IQ2_XXS with scales
// and d, 106 against 138 for XS and S; the types themselves 66, 74, 82). vpermb and vpmultishiftqb unpack 64 codes a zmm (VBMI). At many threads the
// bytes read decide (the 8 GB laptop: RAM gives 50 GB/s), so the smaller copy is the point as much as the lookups.
template <int NS> struct lutq2_block {    // 32 rows of one block of 256 weights; NS scales a block (8 or 16)
    uint8_t  pk[64][48];   // [pair of pairs j]: the codes of pairs 2 j and 2 j + 1 for 32 rows: code 2 r + slot at bits 6 (2 r + slot) .. + 5
    uint8_t  sc[NS][16];   // scale code of row r for scale i: nibble r % 2 of byte r / 2 (as lutc_block)
    uint16_t d[32];        // fp16 d: [i] row 2 i, [16 + i] row 2 i + 1 (the order the kernel's int32 lanes come in)
};
static_assert(sizeof(lutq2_block<8>) == 51 * 64 && sizeof(lutq2_block<16>) == 53 * 64, "lutq2_block is whole cache lines");
static const size_t lutq2_tab_bytes = 64 * 256;   // per block of 256 activations: per pair of pairs lo[128] (pair 2 j: 64 entries, pair 2 j + 1: 64), hi[128]

struct lutq2_consts {
    alignas(64) uint8_t  spread[4][64];   // chunk t of a group of 4 (192 bytes = 3 cache lines): its 48 bytes -> 6 a qword
    alignas(64) uint8_t  msh[64], slot[64];
    alignas(64) uint32_t tsc[16];         // scale code l -> s | 256 s << 16, s = 2 l + 1
    alignas(64) uint16_t ce[32], co[32];  // (L, H) of the even rows, of the odd rows
    alignas(64) int16_t  w0[2][32], w1[2][32];   // code c = 32 h + i: its first and second weight
    alignas(64) int32_t  oe[16], oo[16];  // the rows back in order
    uint8_t code[256];                    // a byte of two 4-bit codes (magnitude 0..2 | sign << 3) -> the pair's code
};
static const lutq2_consts * lutq2_k() {
    static const lutq2_consts * const p = [] {
        static lutq2_consts k;
        memset(&k, 0, sizeof(k));
        static const int base[4] = { 0, 48, 32, 16 }, mag[3] = { 8, 25, 43 };
        for (int t = 0; t < 4; ++t) { for (int q = 0; q < 8; ++q) { for (int i = 0; i < 6; ++i) { k.spread[t][8 * q + i] = (uint8_t) (base[t] + 6 * q + i); } } }
        for (int i = 0; i < 64; ++i) { k.msh[i] = (uint8_t) (6 * (i % 8)); k.slot[i] = (uint8_t) (64 * (i % 2)); }
        for (int l = 0; l < 16; ++l) { k.tsc[l] = (uint32_t) (2 * l + 1) * 0x01000001u; }
        for (int i = 0; i < 16; ++i) {
            k.ce[2 * i] = (uint16_t) (2 * i); k.ce[2 * i + 1] = (uint16_t) (32 + 2 * i); k.co[2 * i] = (uint16_t) (2 * i + 1); k.co[2 * i + 1] = (uint16_t) (32 + 2 * i + 1);
            k.oe[i] = i % 2 ? 16 + i / 2 : i / 2; k.oo[i] = i % 2 ? 24 + i / 2 : 8 + i / 2;
        }
        const auto wv = [](int c6) { return (c6 >= 3 ? -1 : 1) * mag[c6 % 3]; };
        for (int c = 0; c < 36; ++c) { k.w0[c / 32][c % 32] = (int16_t) wv(c % 6); k.w1[c / 32][c % 32] = (int16_t) wv(c / 6); }
        for (int v = 0; v < 256; ++v) { const int a = v & 15, b = v >> 4; k.code[v] = (uint8_t) (((a & 3) + 3 * (a >> 3)) + 6 * ((b & 3) + 3 * (b >> 3))); }
        return &k;
    }();
    return p;
}

// The AVX2 copy of 32 rows (its repack knows the three types) -> the packed pair codes, the same scale nibbles, d by even and odd rows
template <int NS, typename C> static void lutq2_from_lutc(const lutc_block<C> * in, int row_blocks, lutq2_block<NS> * out) {
    const uint8_t * T = lutq2_k()->code;
    for (int b = 0; b < row_blocks; ++b) {
        const lutc_block<C> & i = in[b];
        lutq2_block<NS> & o = out[b];
        for (int j = 0; j < 64; ++j) {
            for (int q = 0; q < 8; ++q) {   // 4 rows x 2 pairs: 8 codes are 6 bytes
                uint64_t v = 0;
                for (int k = 0; k < 8; ++k) { v |= (uint64_t) T[i.idx[2 * j + (k & 1)][4 * q + (k >> 1)]] << (6 * k); }
                memcpy(o.pk[j] + 6 * q, &v, 6);
            }
        }
        memcpy(o.sc, i.sc, sizeof(o.sc));
        for (int l = 0; l < 32; ++l) { const int r = lane_row[l]; o.d[16 * (r & 1) + (r >> 1)] = i.d[l]; }
    }
}
// shortcut: through the AVX2 copy on a scratch block per row block (two passes over 4 KB); pack straight from the weights if the repack time shows
template <int NS, typename BLK> static void lutq2_repack(const BLK * x, int row_blocks, lutq2_block<NS> * out, void (*rp)(const BLK *, int, lutc_block<lutc_iq2<NS, 5, 3, 8, 16, false>> *)) {
    typedef lutc_iq2<NS, 5, 3, 8, 16, false> C;
    static thread_local std::vector<lutc_block<C>> tmp;
    if ((int) tmp.size() < row_blocks) { tmp.resize(row_blocks); }
    rp(x, row_blocks, tmp.data());
    lutq2_from_lutc<NS, C>(tmp.data(), row_blocks, out);
}

// The tables of blocks [b0, b1) at tab + lutq2_tab_bytes * b: per pair its 36 sums (the codes up to 63 written, the rest unused), low and high byte
static void lutq2_tables(const block_q8_K * y, int b0, int b1, uint8_t * tab) {
    const lutq2_consts * K = lutq2_k();
    const __m512i w0a = _mm512_load_si512(K->w0[0]), w0b = _mm512_load_si512(K->w0[1]), w1a = _mm512_load_si512(K->w1[0]), w1b = _mm512_load_si512(K->w1[1]);
    for (int b = b0; b < b1; ++b) {
        const int8_t * q = y[b].qs;
        uint8_t * tb = tab + lutq2_tab_bytes * (size_t) b;
        for (int p = 0; p < 128; ++p) {
            const __m512i y0 = _mm512_set1_epi16(q[2 * p]), y1 = _mm512_set1_epi16(q[2 * p + 1]);
            const __m512i va = _mm512_add_epi16(_mm512_mullo_epi16(w0a, y0), _mm512_mullo_epi16(w1a, y1)), vb = _mm512_add_epi16(_mm512_mullo_epi16(w0b, y0), _mm512_mullo_epi16(w1b, y1));
            uint8_t * t = tb + 256 * (p / 2) + 64 * (p % 2);
            _mm256_storeu_si256((__m256i *) t, _mm512_cvtepi16_epi8(va));
            _mm256_storeu_si256((__m256i *) (t + 32), _mm512_cvtepi16_epi8(vb));
            _mm256_storeu_si256((__m256i *) (t + 128), _mm512_cvtepi16_epi8(_mm512_srai_epi16(va, 8)));
            _mm256_storeu_si256((__m256i *) (t + 160), _mm512_cvtepi16_epi8(_mm512_srai_epi16(vb, 8)));
        }
    }
}

// the 64 index bytes (code + 64 slot) of chunk t of the group of 4 chunks at ln (192 bytes)
static inline __m512i lutq2_idx(const uint8_t * ln, int t, __m512i ctl, __m512i msh, __m512i m3f, __m512i slot) {
    const __mmask64 k6 = 0x3f3f3f3f3f3f3f3full;
    const __m512i x = t == 0 ? _mm512_maskz_permutexvar_epi8(k6, ctl, _mm512_loadu_si512(ln))
                    : t == 3 ? _mm512_maskz_permutexvar_epi8(k6, ctl, _mm512_loadu_si512(ln + 128))
                             : _mm512_maskz_permutex2var_epi8(k6, _mm512_loadu_si512(ln + 64 * (t - 1)), ctl, _mm512_loadu_si512(ln + 64 * t));
    return _mm512_ternarylogic_epi32(_mm512_multishift_epi64_epi8(msh, x), m3f, slot, 0xEA);   // (x & 63) | 64 slot
}

// NT batches of 64 rows = 2 NT groups of 32 (group g: the copy blocks w + g * nb): out[32 g + r]
template <int NS, int NT>
static inline void lutq2_dot(const lutq2_block<NS> * w, int nb, const block_q8_K * y, const uint8_t * tab, float * out) {
    enum { G = 2 * NT, M4 = 16 / NS };   // M4: groups of 4 chunks per scale (2: 32 weights, 1: 16)
    const lutq2_consts * K = lutq2_k();
    const __m512i msh = _mm512_load_si512(K->msh), m3f = _mm512_set1_epi8(0x3f), slot = _mm512_load_si512(K->slot), ones = _mm512_set1_epi8(1);
    const __m512i tsc = _mm512_load_si512(K->tsc), ce = _mm512_load_si512(K->ce), co = _mm512_load_si512(K->co);
    __m512 accf[G][2];
    for (int g = 0; g < G; ++g) { accf[g][0] = accf[g][1] = _mm512_setzero_ps(); }
    for (int b = 0; b < nb; ++b) {
        __m512i acc[G][2];
        for (int g = 0; g < G; ++g) { acc[g][0] = acc[g][1] = _mm512_setzero_si512(); }
        for (int s = 0; s < NS; ++s) {
            __m512i L[G], H[G];   // per row (a word) the low bytes' and the high bytes' sum over the scale's pairs: <= 8 * 510, |.| <= 8 * 86
            for (int g = 0; g < G; ++g) { L[g] = H[g] = _mm512_setzero_si512(); }
            LUT512_KEEP_LOOP
            for (int m = 0; m < M4; ++m) {
                const int j0 = 4 * (M4 * s + m);
                LUT512_UNROLL
                for (int t4 = 0; t4 < 4; ++t4) {
                    const uint8_t * t = tab + lutq2_tab_bytes * (size_t) b + 256 * (j0 + t4);
                    const __m512i la = _mm512_loadu_si512(t), lb = _mm512_loadu_si512(t + 64), ha = _mm512_loadu_si512(t + 128), hb = _mm512_loadu_si512(t + 192);
                    const __m512i ctl = _mm512_load_si512(K->spread[t4]);
                    LUT512_UNROLL
                    for (int g = 0; g < G; ++g) {
                        const __m512i ix = lutq2_idx(w[(size_t) g * nb + b].pk[j0], t4, ctl, msh, m3f, slot);
                        L[g] = _mm512_add_epi16(L[g], _mm512_maddubs_epi16(_mm512_permutex2var_epi8(la, ix, lb), ones));
                        H[g] = _mm512_add_epi16(H[g], _mm512_maddubs_epi16(ones, _mm512_permutex2var_epi8(ha, ix, hb)));
                    }
                }
            }
            LUT512_UNROLL
            for (int g = 0; g < G; ++g) {
                const __m512i sb = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) w[(size_t) g * nb + b].sc[s]));   // a dword = two rows' nibbles
                acc[g][0] = _mm512_dpwssd_epi32(acc[g][0], _mm512_permutex2var_epi16(L[g], ce, H[g]), _mm512_permutexvar_epi32(sb, tsc));
                acc[g][1] = _mm512_dpwssd_epi32(acc[g][1], _mm512_permutex2var_epi16(L[g], co, H[g]), _mm512_permutexvar_epi32(_mm512_srli_epi32(sb, 4), tsc));
            }
        }
        const __m512 dy = _mm512_set1_ps(y[b].d * 0.125f);
        for (int g = 0; g < G; ++g) {
            for (int h = 0; h < 2; ++h) {
                const __m512 dx = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (w[(size_t) g * nb + b].d + 16 * h)));
                accf[g][h] = _mm512_fmadd_ps(_mm512_mul_ps(dx, dy), _mm512_cvtepi32_ps(acc[g][h]), accf[g][h]);
            }
        }
    }
    const __m512i oe = _mm512_load_si512(K->oe), oo = _mm512_load_si512(K->oo);
    for (int g = 0; g < G; ++g) {
        _mm512_storeu_ps(out + 32 * g, _mm512_permutex2var_ps(accf[g][0], oe, accf[g][1]));
        _mm512_storeu_ps(out + 32 * g + 16, _mm512_permutex2var_ps(accf[g][0], oo, accf[g][1]));
    }
}

#endif // AVX-512 F, BW, VL, VBMI, VNNI
