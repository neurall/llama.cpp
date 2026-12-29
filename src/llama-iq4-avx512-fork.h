// IQ4_XS x Q8_K dot product on AVX-512 (F, BW, VNNI) for the bell pool's CPU experts (src/llama-bellpool-fork.h), a drop-in for ggml's vec_dot.
// Bit-identical to the AVX2 form in llama-iq4-avx2-fork.h (and so to ggml_vec_dot_iq4_xs_q8_K's AVX2 branch): the same int32 lanes, the same float order.
// Two sub-blocks (64 values) a step in one zmm: its 256-bit halves are the AVX2 form's sum[0] and sum[1], added at the block's end into the 8 lanes
// the AVX2 form converts, then the same fmadd into a ymm accumulator and ggml's hsum_float_8.
//   values: the 32 nibble bytes of the two sub-blocks as 128-bit lanes (low nibbles b0-15, high b0-15, low b16-31, high b16-31), one vpshufb;
//   products: AVX-512 has no psignb: |k| and q negated where k < 0 under a mask (q = -128 stays -128, as psignb; k = 0 gives |k| = 0), vpmaddubsw
//     (no saturation: |pair| <= 2 * 127 * 128, as the AVX2 form);
//   scale and sum: vpdpwssd with the sub-blocks' two 6-bit scales (the AVX2 form's vpmaddwd + vpaddd).
// 9 vector instructions per 64 values of a row against the AVX2 form's 22. Weights streamed from RAM bound the bell pool's rows on the 8 GB laptop (8945HS:
// the same time a layer with 4, 6, 8 and 12 workers, 28-30 GB/s of expert bytes), so the gain there is what the instruction count leaves
// of a memory-bound row; the engine times it on real rows against the kernel it would run otherwise and takes it only when quicker (bell_dot1_pick).
// Needs AVX-512 F + BW + VNNI, AVX2, FMA and F16C at run time (llama-belldots-avx512-fork.cpp asks the CPU).
// Test: tests/test-iq4-avx512-fork.cpp (against the AVX2 form, on a CPU that has it: no such CPU among the Linux test machines, run on the 8 GB laptop).
#pragma once

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__) && defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)

#include "llama-iq4-avx2-fork.h"   // the tables, f16, hsum, prefetch

namespace llama_iq4_fork {

// the 64 codebook values of two sub-blocks from their 32 nibble bytes, each sub-block in ggml's order (low nibbles, then high nibbles)
static inline __m512i xs_values512(__m512i book, const uint8_t * qs) {
    const __m512i v = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) qs));
    __m512i z = _mm512_shuffle_i64x2(v, v, 0x50);          // lanes b0-15, b0-15, b16-31, b16-31
    z = _mm512_mask_srli_epi16(z, 0xFF00FF00u, z, 4);     // lanes 1 and 3: the high nibbles
    return _mm512_shuffle_epi8(book, _mm512_and_si512(z, _mm512_set1_epi8(0x0F)));
}

template <int R>
static inline void xs_dot512(int n, float * const * s, const block_iq4_xs * const * x, const block_q8_K * y) {
    const __m512i book = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) kvalues_iq4nl));
    __m256 acc[R];
    for (int r = 0; r < R; ++r) { acc[r] = _mm256_setzero_ps(); }
    for (int i = 0; i < n / QK_K; ++i) {
        __m512i sum[R];
        uint32_t l[R], h[R];
        for (int r = 0; r < R; ++r) {
            prefetch<R>(x[r] + i);
            prefetch<R>((const char *) (x[r] + i) + 64);
            prefetch<R>((const char *) (x[r] + i) + 128);   // 136-byte blocks: three lines
            sum[r] = _mm512_setzero_si512();
            memcpy(&l[r], x[r][i].scales_l, 4);
            h[r] = x[r][i].scales_h;
        }
        const int8_t * q8 = y[i].qs;
        for (int j = 0; j < 4; ++j) {   // sub-blocks 2j (low half), 2j+1 (high half): |sum lane| <= 4 * 32 * 2 * 32512 < 2^31
            const __m512i q = _mm512_loadu_si512((const void *) (q8 + 64 * j));
            for (int r = 0; r < R; ++r) {
                const int16_t * s0 = tables.ls[(l[r] & 15) | ((h[r] & 3) << 4)];
                const int16_t * s1 = tables.ls[((l[r] >> 4) & 15) | ((h[r] & 12) << 2)];
                l[r] >>= 8;
                h[r] >>= 4;
                const __m512i ls = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_load_si256((const __m256i *) s0)), _mm256_load_si256((const __m256i *) s1), 1);
                const __m512i k  = xs_values512(book, x[r][i].qs + 32 * j);
                const __m512i sq = _mm512_mask_sub_epi8(q, _mm512_movepi8_mask(k), _mm512_setzero_si512(), q);   // psignb(q, k) where it counts
                sum[r] = _mm512_dpwssd_epi32(sum[r], _mm512_maddubs_epi16(_mm512_abs_epi8(k), sq), ls);
            }
        }
        for (int r = 0; r < R; ++r) {
            const __m256i s8 = _mm256_add_epi32(_mm512_castsi512_si256(sum[r]), _mm512_extracti64x4_epi64(sum[r], 1));
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(f16(x[r][i].d) * y[i].d), _mm256_cvtepi32_ps(s8), acc[r]);
        }
    }
    for (int r = 0; r < R; ++r) { *s[r] = hsum(acc[r]); }
}

} // namespace llama_iq4_fork

// ggml_vec_dot_t: s[0] = row vx (n IQ4_XS values) . vy (n Q8_K values); nrc == 1
static inline void llama_dot_iq4_xs_q8_K_avx512(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc) {
    namespace f = llama_iq4_fork;
    assert(n % QK_K == 0 && nrc == 1);
    (void) bs; (void) bx; (void) by; (void) nrc;
    const block_iq4_xs * x[1] = { (const block_iq4_xs *) vx };
    float * out[1] = { s };
    f::xs_dot512<1>(n, out, x, (const block_q8_K *) vy);
}

// two rows against the same Q8_K input in one pass: bit-identical to two single calls
static inline void llama_dot2_iq4_xs_q8_K_avx512(int n, float * s_a, float * s_b, const void * vxa, const void * vxb, const void * vy) {
    namespace f = llama_iq4_fork;
    assert(n % QK_K == 0);
    const block_iq4_xs * x[2] = { (const block_iq4_xs *) vxa, (const block_iq4_xs *) vxb };
    float * out[2] = { s_a, s_b };
    f::xs_dot512<2>(n, out, x, (const block_q8_K *) vy);
}

#endif // AVX-512 F + BW + VNNI
