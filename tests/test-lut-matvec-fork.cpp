// Prototype: lookup-table matvec for IQ1_S x Q8_K on AVX2 (the T-MAC idea: tables on the activation side, vpshufb on the weight side), against ggml's vec_dot.
//
// A token's activations are fixed for all rows of a matrix, so the sums a row needs can be tabulated once per token: for every group of 4 activations the
// 16 sums of its subsets. A row then needs, per 4 weights, one 4-bit index per bit plane and a table lookup instead of 4 multiplies. vpshufb looks up 32
// indices in one 16-entry table at once, so the 32 indices have to belong to the SAME group of activations: 32 rows are processed together and the weights
// are repacked (once, when a matrix is loaded) column by column.
//   IQ1_S weights are -1, 0, +1 times a per-32 scale (2s+1) plus a per-32 shift of +-1/8: two planes (weight is +1, weight is -1), byte = pos | neg << 4.
//   A subset sum v of 4 int8 is in -508..508 and does not fit a byte: it is split as v = v0 + 32*v1 with v0 = v & 31 (0..31) and v1 = v >> 5 (-16..15).
//   Both parts stay in bytes for the 8 groups of a 32-weight sub-block (8*31 = 248, 8*16 = 128: no overflow, no widening per lookup), then are widened
//   once, joined, and multiplied by the row's scale with one vpmaddwd that also adds the row's shift times the activation sum of the sub-block.
// Result per row = sum over blocks of d_x * d_y * (sum_sb ls*lsum + 1/8 * sum_sb ls*delta*bsum), the integers exactly those of ggml's reference; only the
// order of the float additions over blocks differs.
// Repacked size: 2 bits per weight for the planes + 16 bits per 32 weights for the scale pair + 32 bits per 256 for d = 2.6 bits per weight (IQ1_S: 1.56).
//
// Build and run (CPU build of this tree in build-cpu):
//   g++ -std=c++17 -O3 -march=native -fopenmp -I ggml/include -I ggml/src tests/test-lut-matvec-fork.cpp -o /tmp/test-lut-matvec-fork \
//       -L build-cpu/bin -Wl,--no-as-needed -lggml -lggml-cpu -lggml-base -Wl,-rpath,$PWD/build-cpu/bin && /tmp/test-lut-matvec-fork
#include <immintrin.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

extern "C" void ggml_cpu_init(void);
extern "C" void ggml_vec_dot_iq1_s_q8_K_avx2(int, float *, size_t, const void *, size_t, const void *, size_t, int);      // the form the tuner picks on Zen 2
extern "C" void ggml_vec_dot_iq1_s_q8_K_generic(int, float *, size_t, const void *, size_t, const void *, size_t, int);

// ---- activation tables: per group of 4 activations 32 bytes, T0[16] = v & 31, T1[16] = v >> 5, v = the sum of the subset the index names
static void lut_tables(const block_q8_K * y, int nb, uint8_t * tab) {
    __m256i mask[4];
    for (int k = 0; k < 4; ++k) {
        int16_t m[16];
        for (int e = 0; e < 16; ++e) { m[e] = (e >> k) & 1 ? -1 : 0; }
        mask[k] = _mm256_loadu_si256((const __m256i *) m);
    }
    for (int b = 0; b < nb; ++b) {
        for (int g = 0; g < 64; ++g) {
            const int8_t * a = y[b].qs + 4 * g;
            __m256i v = _mm256_and_si256(_mm256_set1_epi16(a[0]), mask[0]);
            v = _mm256_add_epi16(v, _mm256_and_si256(_mm256_set1_epi16(a[1]), mask[1]));
            v = _mm256_add_epi16(v, _mm256_and_si256(_mm256_set1_epi16(a[2]), mask[2]));
            v = _mm256_add_epi16(v, _mm256_and_si256(_mm256_set1_epi16(a[3]), mask[3]));
            const __m256i p = _mm256_packs_epi16(_mm256_and_si256(v, _mm256_set1_epi16(31)), _mm256_srai_epi16(v, 5));
            _mm256_storeu_si256((__m256i *) (tab + 32 * (64 * b + g)), _mm256_permute4x64_epi64(p, 0xD8));
        }
    }
}

// ---- repacked weights: 32 rows together. Lane l of the four int32 / float vectors holds row lane_row[l] (the order the byte and word unpacks leave)
static const int lane_row[32] = { 0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23, 8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31 };
struct lut_block {
    uint8_t idx[64][32];    // group g, row r: plane +1 in the low nibble, plane -1 in the high one
    int8_t  sc[8][64];      // sub-block, lane l: { 8 * ls, ls * delta } of row lane_row[l]
    float   d[32];          // lane l: fp16 d of row lane_row[l]
};

// rows [r0, r0 + 32) of a matrix of IQ1_S rows (row_blocks blocks each) -> row_blocks lut_blocks
static void lut_repack_iq1_s(const block_iq1_s * x, int row_blocks, lut_block * out) {
    for (int b = 0; b < row_blocks; ++b) {
        lut_block & o = out[b];
        for (int r = 0; r < 32; ++r) {
            const block_iq1_s & xb = x[(size_t) r * row_blocks + b];
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t qh = xb.qh[ib];
                for (int l = 0; l < 4; ++l) {
                    const int8_t * grid = (const int8_t *) (iq1s_grid + (xb.qs[4 * ib + l] | (((qh >> 3 * l) & 7) << 8)));
                    for (int h = 0; h < 2; ++h) {
                        int pos = 0, neg = 0;
                        for (int j = 0; j < 4; ++j) { pos |= (grid[4 * h + j] == 1) << j; neg |= (grid[4 * h + j] == -1) << j; }
                        o.idx[8 * ib + 2 * l + h][r] = (uint8_t) (pos | neg << 4);
                    }
                }
            }
        }
        for (int l = 0; l < 32; ++l) {
            const block_iq1_s & xb = x[(size_t) lane_row[l] * row_blocks + b];
            o.d[l] = _cvtsh_ss(xb.d);
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = 2 * ((xb.qh[ib] >> 12) & 7) + 1;
                o.sc[ib][2 * l]     = (int8_t) (8 * ls);
                o.sc[ib][2 * l + 1] = (int8_t) (xb.qh[ib] & 0x8000 ? -ls : ls);
            }
        }
    }
}

// out[0..31] = the 32 rows of w (nb blocks) . y
static void lut_dot32_iq1_s(const lut_block * w, int nb, const block_q8_K * y, const uint8_t * tab, float * out) {
    const __m256i nib = _mm256_set1_epi8(15);
    __m256 accf[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
    for (int b = 0; b < nb; ++b) {
        const lut_block & wb = w[b];
        __m256i acc[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
        for (int sb = 0; sb < 8; ++sb) {
            __m256i p0 = _mm256_setzero_si256(), p1 = p0, n0 = p0, n1 = p0;
            for (int g = 0; g < 8; ++g) {
                const uint8_t * t = tab + 32 * (64 * b + 8 * sb + g);
                const __m256i t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) t));
                const __m256i t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (t + 16)));
                const __m256i ix = _mm256_loadu_si256((const __m256i *) wb.idx[8 * sb + g]);
                const __m256i ip = _mm256_and_si256(ix, nib), in = _mm256_and_si256(_mm256_srli_epi16(ix, 4), nib);
                p0 = _mm256_add_epi8(p0, _mm256_shuffle_epi8(t0, ip));
                p1 = _mm256_add_epi8(p1, _mm256_shuffle_epi8(t1, ip));
                n0 = _mm256_add_epi8(n0, _mm256_shuffle_epi8(t0, in));
                n1 = _mm256_add_epi8(n1, _mm256_shuffle_epi8(t1, in));
            }
            // lsum = (p0 - n0) + 32 * (p1 - n1) per row, as int16: p0, n0 unsigned bytes, p1, n1 signed
            const __m256i z = _mm256_setzero_si256();
            const __m256i lo = _mm256_sub_epi16(_mm256_unpacklo_epi8(p0, z), _mm256_unpacklo_epi8(n0, z));   // rows 0-7, 16-23
            const __m256i hi = _mm256_sub_epi16(_mm256_unpackhi_epi8(p0, z), _mm256_unpackhi_epi8(n0, z));   // rows 8-15, 24-31
            const __m256i lo1 = _mm256_sub_epi16(_mm256_srai_epi16(_mm256_unpacklo_epi8(z, p1), 8), _mm256_srai_epi16(_mm256_unpacklo_epi8(z, n1), 8));
            const __m256i hi1 = _mm256_sub_epi16(_mm256_srai_epi16(_mm256_unpackhi_epi8(z, p1), 8), _mm256_srai_epi16(_mm256_unpackhi_epi8(z, n1), 8));
            const __m256i sl = _mm256_add_epi16(lo, _mm256_slli_epi16(lo1, 5));
            const __m256i sh = _mm256_add_epi16(hi, _mm256_slli_epi16(hi1, 5));
            // pairs (lsum, bsum) x (8 ls, ls delta): lanes in lane_row order
            const __m256i bs = _mm256_set1_epi16((short) (y[b].bsums[2 * sb] + y[b].bsums[2 * sb + 1]));
            const int8_t * sc = wb.sc[sb];
            acc[0] = _mm256_add_epi32(acc[0], _mm256_madd_epi16(_mm256_unpacklo_epi16(sl, bs), _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) (sc +  0)))));   // rows 0-3, 16-19
            acc[1] = _mm256_add_epi32(acc[1], _mm256_madd_epi16(_mm256_unpackhi_epi16(sl, bs), _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) (sc + 16)))));   // rows 4-7, 20-23
            acc[2] = _mm256_add_epi32(acc[2], _mm256_madd_epi16(_mm256_unpacklo_epi16(sh, bs), _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) (sc + 32)))));   // rows 8-11, 24-27
            acc[3] = _mm256_add_epi32(acc[3], _mm256_madd_epi16(_mm256_unpackhi_epi16(sh, bs), _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) (sc + 48)))));   // rows 12-15, 28-31
        }
        const __m256 dy = _mm256_set1_ps(y[b].d * 0.125f);
        for (int k = 0; k < 4; ++k) {
            accf[k] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(wb.d + 8 * k), dy), _mm256_cvtepi32_ps(acc[k]), accf[k]);
        }
    }
    float tmp[32];
    for (int k = 0; k < 4; ++k) { _mm256_storeu_ps(tmp + 8 * k, accf[k]); }
    for (int l = 0; l < 32; ++l) { out[lane_row[l]] = tmp[l]; }
}

static uint64_t rng = 88172645463325252ull;
static inline uint64_t xs() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

template <typename F> static double best_us(int rounds, int iters, F f) {
    double best = 1e30;
    for (int r = 0; r < rounds; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) { f(); }
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters);
    }
    return best;
}

int main() {
    ggml_cpu_init();
    const int M = 4096, NB = 14336 / QK_K, N = NB * QK_K;
    std::vector<block_iq1_s> X((size_t) M * NB);
    std::vector<block_q8_K> Y(NB);
    for (size_t i = 0; i < X.size() * sizeof(block_iq1_s); ++i) { ((uint8_t *) X.data())[i] = (uint8_t) xs(); }
    for (auto & b : X) { b.d = _cvtss_sh(0.01f + 1e-4f * (float) (xs() % 1000), 0); }
    for (auto & b : Y) {
        b.d = (0.001f * (float) (1 + xs() % 1000)) * ((xs() & 1) ? -1.0f : 1.0f);
        for (int k = 0; k < QK_K; ++k) { b.qs[k] = (int8_t) ((int) (xs() % 255) - 127); }
        for (int j = 0; j < 16; ++j) { int s = 0; for (int k = 0; k < 16; ++k) { s += b.qs[16 * j + k]; } b.bsums[j] = (int16_t) s; }
    }
    std::vector<lut_block> W((size_t) (M / 32) * NB);
    const double us_repack = best_us(1, 1, [&]() { for (int r = 0; r < M; r += 32) { lut_repack_iq1_s(&X[(size_t) r * NB], NB, &W[(size_t) (r / 32) * NB]); } });
    std::vector<uint8_t> tab((size_t) 32 * 64 * NB);
    std::vector<float> ref(M), cur(M), lut(M);

    for (int r = 0; r < M; ++r) { ggml_vec_dot_iq1_s_q8_K_generic(N, &ref[r], 0, &X[(size_t) r * NB], 0, Y.data(), 0, 1); }
    lut_tables(Y.data(), NB, tab.data());
    for (int r = 0; r < M; r += 32) { lut_dot32_iq1_s(&W[(size_t) (r / 32) * NB], NB, Y.data(), tab.data(), &lut[r]); }
    for (int r = 0; r < M; ++r) { ggml_vec_dot_iq1_s_q8_K_avx2(N, &cur[r], 0, &X[(size_t) r * NB], 0, Y.data(), 0, 1); }
    double mag = 0, e_lut = 0, e_cur = 0;
    for (int r = 0; r < M; ++r) { mag += std::fabs(ref[r]); }
    mag /= M;
    for (int r = 0; r < M; ++r) { e_lut = std::max(e_lut, std::fabs((double) lut[r] - ref[r]) / mag); e_cur = std::max(e_cur, std::fabs((double) cur[r] - ref[r]) / mag); }
    printf("accuracy against ggml_vec_dot_iq1_s_q8_K_generic, %d rows of %d weights, largest |difference| / mean |result|: lut %.3g, ggml avx2 %.3g\n", M, N, e_lut, e_cur);
    const bool ok = e_lut < 1e-4;

    const double blocks = (double) M * NB;
    for (int pass = 1; pass <= 2; ++pass) {
        const double t_tab = best_us(9, 20, [&]() { lut_tables(Y.data(), NB, tab.data()); });
        const double t_cur1 = best_us(5, 1, [&]() { for (int r = 0; r < M; ++r) { ggml_vec_dot_iq1_s_q8_K_avx2(N, &cur[r], 0, &X[(size_t) r * NB], 0, Y.data(), 0, 1); } });
        const double t_lut1 = best_us(5, 1, [&]() { for (int r = 0; r < M; r += 32) { lut_dot32_iq1_s(&W[(size_t) (r / 32) * NB], NB, Y.data(), tab.data(), &lut[r]); } });
        const int MC = 64;   // 64 rows: both forms inside L2
        const double c_cur = best_us(9, 20, [&]() { for (int r = 0; r < MC; ++r) { ggml_vec_dot_iq1_s_q8_K_avx2(N, &cur[r], 0, &X[(size_t) r * NB], 0, Y.data(), 0, 1); } });
        const double c_lut = best_us(9, 20, [&]() { for (int r = 0; r < MC; r += 32) { lut_dot32_iq1_s(&W[(size_t) (r / 32) * NB], NB, Y.data(), tab.data(), &lut[r]); } });
        printf("pass %d, 64 rows (in L2), one thread: ggml avx2 %.2f ns per 256 weights, lut %.2f\n", pass, 1e3 * c_cur / (MC * NB), 1e3 * c_lut / (MC * NB));
        const double t_curN = best_us(9, 50, [&]() {
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < M; ++r) { ggml_vec_dot_iq1_s_q8_K_avx2(N, &cur[r], 0, &X[(size_t) r * NB], 0, Y.data(), 0, 1); }
        });
        const double t_lutN = best_us(9, 50, [&]() {
            lut_tables(Y.data(), NB, tab.data());   // one thread, inside the timing
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < M; r += 32) { lut_dot32_iq1_s(&W[(size_t) (r / 32) * NB], NB, Y.data(), tab.data(), &lut[r]); }
        });
        printf("pass %d, m=%d k=%d n=1: all 4096 rows one thread ggml avx2 %.2f ns per 256 weights, lut %.2f; tables %.1f us per token; all threads ggml avx2 %.1f us per matvec, lut with tables %.1f\n",
               pass, M, N, 1e3 * t_cur1 / blocks, 1e3 * t_lut1 / blocks, t_tab, t_curN, t_lutN);
    }
    printf("repack of the %d rows: %.0f ms once; repacked %.2f bits per weight (IQ1_S %.2f)\n", M, us_repack / 1e3, 8.0 * sizeof(lut_block) / (32.0 * QK_K), 8.0 * sizeof(block_iq1_s) / QK_K);
    printf("%s\n", ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}
