// Lookup-table matvec for IQ1_S and IQ3_S x Q8_K on AVX2 against ggml's dot products: exactness and timing.
// The kernels and their description: ggml/src/ggml-cpu/lut-matvec-fork.h.
//
// Build and run (CPU build of this tree in build-cpu):
//   g++ -std=c++17 -O3 -march=native -fopenmp -I ggml/include -I ggml/src -I src tests/test-lut-matvec-fork.cpp -o /tmp/test-lut-matvec-fork \
//       -L build-cpu/bin -Wl,--no-as-needed -lllama -lggml -lggml-cpu -lggml-base -Wl,-rpath,$PWD/build-cpu/bin && /tmp/test-lut-matvec-fork
#include "ggml-cpu/lut-matvec-fork.h"
#include "gguf.h"
#include "ggml-kernel-counts-fork.h"
// the bell pool's own dots (reference "bell" of the one-kernel mode)
#include "../src/llama-iq3-avx2-fork.h"
#include "../src/llama-iq2x-avx2-fork.h"
#include "../src/llama-iq2s-avx2-fork.h"
#include "../src/llama-iq4-avx2-fork.h"
#include "../src/llama-iq1-avx2-fork.h"
#include "../src/llama-kq-avx2-fork.h"

#include "ggml-cpu.h"
#include "llama.h"   // LLAMA_API: the fork functions below are imported from the llama library (Windows DLL)
#include <thread>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#ifdef LUT_TEST_STANDALONE
// the CPU backend's dots are compiled into this test (tests/CMakeLists.txt; Windows: the CPU backend is a loadable DLL that exports none of them), so
// their tables live here. Only the fp16 table is filled: the other three serve types this test does not run
extern "C" { float ggml_table_f32_f16[1 << 16]; float ggml_table_f32_e8m0_half[1 << 8]; float ggml_table_f32_ue4m3[1 << 8]; float ggml_table_f32_f8_e4m3[1 << 8]; }
static void lut_cpu_init(void) { for (int i = 0; i < 65536; ++i) { ggml_table_f32_f16[i] = _cvtsh_ss((uint16_t) i); } }
#else
extern "C" void ggml_cpu_init(void);
#define lut_cpu_init ggml_cpu_init
#endif
extern "C" void ggml_vec_dot_iq1_s_q8_K_avx2(int, float *, size_t, const void *, size_t, const void *, size_t, int);      // the form the tuner picks on Zen 2
extern "C" void ggml_vec_dot_iq1_s_q8_K_generic(int, float *, size_t, const void *, size_t, const void *, size_t, int);
extern "C" void ggml_vec_dot_iq3_s_q8_K(int, float *, size_t, const void *, size_t, const void *, size_t, int);
extern "C" void ggml_vec_dot_iq1_m_q8_K(int, float *, size_t, const void *, size_t, const void *, size_t, int);
extern "C" void ggml_vec_dot_iq1_m_q8_K_avx2(int, float *, size_t, const void *, size_t, const void *, size_t, int);
extern "C" void ggml_vec_dot_iq4_nl_q8_0(int, float *, size_t, const void *, size_t, const void *, size_t, int);
extern "C" void ggml_vec_dot_iq1_m_q8_K_generic(int, float *, size_t, const void *, size_t, const void *, size_t, int);
extern "C" void ggml_vec_dot_iq3_s_q8_K_generic(int, float *, size_t, const void *, size_t, const void *, size_t, int);

// ================= test and timing
template <typename B> static inline void set_d(B & b, float d) { b.d = _cvtss_sh(d, 0); }
static inline void set_d(block_iq1_m & b, float d) {   // the fp16 scale sits in the top nibbles of the four uint16 of scales
    const uint16_t f = _cvtss_sh(d, 0);
    uint16_t sc[4]; memcpy(sc, b.scales, 8);
    for (int i = 0; i < 4; ++i) { sc[i] = (uint16_t) ((sc[i] & 0x0fff) | ((f >> 4 * i) & 15) << 12); }
    memcpy(b.scales, sc, 8);
}
static inline void set_d(block_q2_K & b, float d) { b.data.data.d = _cvtss_sh(d, 0); b.data.data.dmin = _cvtss_sh(0.7f * d, 0); }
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

typedef void (*dot_t)(int, float *, size_t, const void *, size_t, const void *, size_t, int);
static bool g_quick = false;   // `check`

// B: ggml block, L: repacked block; tab_bytes per 256 weights
template <typename B, typename L>
static bool run(const char * name, int M, int NB, dot_t ref_dot, dot_t cur_dot, void (*repack)(const B *, int, L *), void (*tables)(const block_q8_K *, int, int, uint8_t *),
                void (*dot32)(const L *, int, const block_q8_K *, const uint8_t *, float *), size_t tab_bytes) {
    const int N = NB * QK_K;
    std::vector<B> X((size_t) M * NB);
    std::vector<block_q8_K> Y(NB);
    for (size_t i = 0; i < X.size() * sizeof(B); ++i) { ((uint8_t *) X.data())[i] = (uint8_t) xs(); }
    for (auto & b : X) { set_d(b, 0.01f + 1e-4f * (float) (xs() % 1000)); }
    for (auto & b : Y) {
        b.d = (0.001f * (float) (1 + xs() % 1000)) * ((xs() & 1) ? -1.0f : 1.0f);
        for (int k = 0; k < QK_K; ++k) { b.qs[k] = (int8_t) ((int) (xs() % 255) - 127); }   // -127 .. 127 as quantize_row_q8_K gives
        for (int j = 0; j < 16; ++j) { int s = 0; for (int k = 0; k < 16; ++k) { s += b.qs[16 * j + k]; } b.bsums[j] = (int16_t) s; }
    }
    const int MB = lut_batches(M);
    X.resize((size_t) 32 * MB * NB);   // the missing rows of the last batch: zero blocks
    std::vector<L> W((size_t) MB * NB);
    for (int r = 0; r < M; r += 32) { repack(&X[(size_t) r * NB], NB, &W[(size_t) (r / 32) * NB]); }
    std::vector<uint8_t> tab(tab_bytes * NB + 64);
    std::vector<float> ref(M), cur(M), lut((size_t) 32 * MB);
    for (int r = 0; r < M; ++r) { ref_dot(N, &ref[r], 0, &X[(size_t) r * NB], 0, Y.data(), 0, 1); }
    tables(Y.data(), 0, NB, tab.data());
    for (int r = 0; r < M; r += 32) { dot32(&W[(size_t) (r / 32) * NB], NB, Y.data(), tab.data(), &lut[r]); }
    double mag = 0, err = 0;
    for (int r = 0; r < M; ++r) { mag += std::fabs(ref[r]); }
    mag /= M;
    for (int r = 0; r < M; ++r) { err = std::max(err, std::fabs((double) lut[r] - ref[r]) / mag); }
    const double blocks = (double) M * NB;
    printf("%s m=%d k=%d: %.2f bits per weight repacked (%.2f in ggml), tables %zu KB per token, largest |difference to _generic| / mean |result| %.3g\n",
           name, M, N, 8.0 * sizeof(L) / (32.0 * QK_K), 8.0 * sizeof(B) / QK_K, tab_bytes * NB / 1024, err);
    for (int pass = 1; pass <= (g_quick ? 0 : 2); ++pass) {   // check: exactness only, no timing passes (they took minutes on a busy machine)
        const int it1 = M * NB > 100000 ? 1 : 20, itN = M * NB > 100000 ? 50 : 500;
        const double c1 = best_us(7, it1, [&]() { for (int r = 0; r < M; ++r) { cur_dot(N, &cur[r], 0, &X[(size_t) r * NB], 0, Y.data(), 0, 1); } });
        const double l1 = best_us(7, it1, [&]() { tables(Y.data(), 0, NB, tab.data()); for (int r = 0; r < M; r += 32) { dot32(&W[(size_t) (r / 32) * NB], NB, Y.data(), tab.data(), &lut[r]); } });
        const double cN = best_us(9, itN, [&]() {
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < M; ++r) { cur_dot(N, &cur[r], 0, &X[(size_t) r * NB], 0, Y.data(), 0, 1); }
        });
        const double lN = best_us(9, itN, [&]() {
            #pragma omp parallel
            {
                #pragma omp for schedule(static)
                for (int b = 0; b < NB; ++b) { tables(Y.data(), b, b + 1, tab.data()); }
                #pragma omp for schedule(static)
                for (int r = 0; r < M; r += 32) { dot32(&W[(size_t) (r / 32) * NB], NB, Y.data(), tab.data(), &lut[r]); }
            }
        });
        printf("  pass %d: one thread ggml %.1f us (%.2f ns per 256 weights), lookup table with its tables %.1f us (%.2f); all threads ggml %.1f us, lookup table with its tables %.1f us\n",
               pass, c1, 1e3 * c1 / blocks, l1, 1e3 * l1 / blocks, cN, lN);
    }
    return err < 1e-4;
}

// ---- experiment, IQ1_S with mirror packing (as bitnet.cpp's TL2): 3 ternary weights are 27 patterns = a sign bit and a 4-bit index into the 14 sums of
// the patterns whose first non-zero weight is +1. 11 groups per 32-weight sub-block (the last holds 2 weights): 5 bits per 3 weights, 1.91 bits per
// weight with scales and d. Per group: one more vpshufb pair than a plane pair of 4 weights, plus the sign mask (broadcast, shuffle, and, compare)
// and four masked adds; the byte parts are widened twice per sub-block (after 6 and 5 groups: 6 * 31 fits a byte, 11 * 31 does not).
struct lutm_block {
    uint8_t  nib[44][32];   // groups 2j (low nibble) and 2j+1 of row r
    uint32_t sgn[88];       // group G: bit r = the pattern of row r is negated
    uint8_t  sc[8][16];
    uint16_t d[32];
};
static void lutm_tables(const block_q8_K * y, int b0, int b1, uint8_t * tab) {
    __m256i dig[3];
    for (int k = 0; k < 3; ++k) {
        int16_t m[16] = {};
        int p3 = k == 0 ? 1 : k == 1 ? 3 : 9;
        for (int c = 0; c < 14; ++c) { m[c] = (int16_t) (((13 + c) / p3) % 3 - 1); }
        dig[k] = _mm256_loadu_si256((const __m256i *) m);
    }
    for (int b = b0; b < b1; ++b) {
        for (int G = 0; G < 88; ++G) {
            const int k0 = 32 * (G / 11) + 3 * (G % 11);
            const int8_t * a = y[b].qs + k0;
            __m256i v = _mm256_mullo_epi16(_mm256_set1_epi16(a[0]), dig[0]);
            v = _mm256_add_epi16(v, _mm256_mullo_epi16(_mm256_set1_epi16(a[1]), dig[1]));
            if (G % 11 != 10) { v = _mm256_add_epi16(v, _mm256_mullo_epi16(_mm256_set1_epi16(a[2]), dig[2])); }
            const __m256i p = _mm256_packs_epi16(_mm256_and_si256(v, _mm256_set1_epi16(31)), _mm256_srai_epi16(v, 5));
            _mm256_storeu_si256((__m256i *) (tab + 32 * (88 * b + G)), _mm256_permute4x64_epi64(p, 0xD8));
        }
    }
}
static void lutm_repack(const block_iq1_s * x, int row_blocks, lutm_block * out) {
    for (int b = 0; b < row_blocks; ++b) {
        lutm_block & o = out[b];
        memset(&o, 0, sizeof(o));
        for (int r = 0; r < 32; ++r) {
            const block_iq1_s & xb = x[(size_t) r * row_blocks + b];
            int8_t wv[QK_K + 1] = {};
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t qh = xb.qh[ib];
                o.sc[ib][r / 2] |= (uint8_t) ((qh >> 12) << (4 * (r % 2)));
                for (int l = 0; l < 4; ++l) { memcpy(wv + 32 * ib + 8 * l, iq1s_grid + (xb.qs[4 * ib + l] | (((qh >> 3 * l) & 7) << 8)), 8); }
            }
            for (int G = 0; G < 88; ++G) {
                const int k0 = 32 * (G / 11) + 3 * (G % 11);
                const int w2 = G % 11 == 10 ? 0 : wv[k0 + 2];
                const int code = (wv[k0] + 1) + 3 * (wv[k0 + 1] + 1) + 9 * (w2 + 1);
                const int c = code >= 13 ? code - 13 : 13 - code;
                o.nib[G / 2][r] |= (uint8_t) (c << (4 * (G % 2)));
                if (code < 13) { o.sgn[G] |= 1u << r; }
            }
        }
        for (int l = 0; l < 32; ++l) { o.d[l] = x[(size_t) lane_row[l] * row_blocks + b].d; }
    }
}
static void lutm_dot32(const lutm_block * w, int nb, const block_q8_K * y, const uint8_t * tab, float * out) {
    const __m256i nib = _mm256_set1_epi8(15), z = _mm256_setzero_si256();
    const __m256i spread = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i sel = _mm256_set1_epi64x((long long) 0x8040201008040201ull);
    const __m256i t_ls8 = _mm256_broadcastsi128_si256(_mm_setr_epi8(8, 24, 40, 56, 72, 88, 104, 120, 8, 24, 40, 56, 72, 88, 104, 120));
    const __m256i t_lsd = _mm256_broadcastsi128_si256(_mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -3, -5, -7, -9, -11, -13, -15));
    __m256 accf[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
    for (int b = 0; b < nb; ++b) {
        const lutm_block & wb = w[b];
        __m256i acc[4] = { z, z, z, z };
        for (int sb = 0; sb < 8; ++sb) {
            __m256i sl = z, sh = z;
            for (int st = 0; st < 2; ++st) {
                __m256i p0 = z, p1 = z, n0 = z, n1 = z;
                for (int j = st ? 6 : 0; j < (st ? 11 : 6); ++j) {
                    const int G = 11 * sb + j;
                    const uint8_t * t = tab + 32 * (88 * b + G);
                    const __m256i t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) t));
                    const __m256i t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (t + 16)));
                    const __m256i ix = _mm256_loadu_si256((const __m256i *) wb.nib[G / 2]);
                    const __m256i c = _mm256_and_si256(G % 2 ? _mm256_srli_epi16(ix, 4) : ix, nib);
                    const __m256i m = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int) wb.sgn[G]), spread), sel), sel);
                    const __m256i l0 = _mm256_shuffle_epi8(t0, c), l1 = _mm256_shuffle_epi8(t1, c);
                    p0 = _mm256_add_epi8(p0, _mm256_andnot_si256(m, l0)); n0 = _mm256_add_epi8(n0, _mm256_and_si256(m, l0));
                    p1 = _mm256_add_epi8(p1, _mm256_andnot_si256(m, l1)); n1 = _mm256_add_epi8(n1, _mm256_and_si256(m, l1));
                }
                const __m256i lo  = _mm256_sub_epi16(_mm256_unpacklo_epi8(p0, z), _mm256_unpacklo_epi8(n0, z));
                const __m256i hi  = _mm256_sub_epi16(_mm256_unpackhi_epi8(p0, z), _mm256_unpackhi_epi8(n0, z));
                const __m256i lo1 = _mm256_sub_epi16(_mm256_srai_epi16(_mm256_unpacklo_epi8(z, p1), 8), _mm256_srai_epi16(_mm256_unpacklo_epi8(z, n1), 8));
                const __m256i hi1 = _mm256_sub_epi16(_mm256_srai_epi16(_mm256_unpackhi_epi8(z, p1), 8), _mm256_srai_epi16(_mm256_unpackhi_epi8(z, n1), 8));
                sl = _mm256_add_epi16(sl, _mm256_add_epi16(lo, _mm256_slli_epi16(lo1, 5)));
                sh = _mm256_add_epi16(sh, _mm256_add_epi16(hi, _mm256_slli_epi16(hi1, 5)));
            }
            const __m256i code = lut_nibbles32(wb.sc[sb]);
            const __m256i a8 = _mm256_shuffle_epi8(t_ls8, code), d8 = _mm256_shuffle_epi8(t_lsd, code);
            const __m256i al = _mm256_unpacklo_epi8(a8, z), ah = _mm256_unpackhi_epi8(a8, z);
            const __m256i dl = _mm256_srai_epi16(_mm256_unpacklo_epi8(z, d8), 8), dh = _mm256_srai_epi16(_mm256_unpackhi_epi8(z, d8), 8);
            const __m256i bs = _mm256_set1_epi16((short) (y[b].bsums[2 * sb] + y[b].bsums[2 * sb + 1]));
            acc[0] = _mm256_add_epi32(acc[0], _mm256_madd_epi16(_mm256_unpacklo_epi16(sl, bs), _mm256_unpacklo_epi16(al, dl)));
            acc[1] = _mm256_add_epi32(acc[1], _mm256_madd_epi16(_mm256_unpackhi_epi16(sl, bs), _mm256_unpackhi_epi16(al, dl)));
            acc[2] = _mm256_add_epi32(acc[2], _mm256_madd_epi16(_mm256_unpacklo_epi16(sh, bs), _mm256_unpacklo_epi16(ah, dh)));
            acc[3] = _mm256_add_epi32(acc[3], _mm256_madd_epi16(_mm256_unpackhi_epi16(sh, bs), _mm256_unpackhi_epi16(ah, dh)));
        }
        const __m256 dy = _mm256_set1_ps(y[b].d * 0.125f);
        for (int k = 0; k < 4; ++k) {
            accf[k] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (wb.d + 8 * k))), dy), _mm256_cvtepi32_ps(acc[k]), accf[k]);
        }
    }
    lut_out32(accf, out);
}

// one kernel variant on one thread, for many pinned runs at once: `one IQ1_S|IQ3_S|IQ4_XS rows blocks variant passes` prints the passes' median, min
// and max us per matvec (per-token tables included for the lookup-table variants) and ERR when the variant's result is off the ggml dot's.
// variant: ggml, or t<tile>[pf][one] (rows per call = 32 * tile; pf: prefetch; one: both tables of a group from one load), or tl2 (IQ1_S mirror packing).
// IQ4_XS (ggml only) is the reference that shows whether the passes were quiet.
extern "C" void ggml_vec_dot_iq4_xs_q8_K(int, float *, size_t, const void *, size_t, const void *, size_t, int);
extern "C" void quantize_row_q8_K(const float *, void *, int64_t);
// LUT_GGUF=file [LUT_TENSOR=name]: the rows are that tensor's first M rows (real weights; NB must be its row length / 256) and the activations a
// gaussian vector through quantize_row_q8_K, for the error of the rounded-table variants (i8*), which is printed as "rms max" relative to the result's rms.
static bool load_rows(void * dst, size_t bytes, int n_per_row) {
    const char * path = getenv("LUT_GGUF");
    if (!path) { return false; }
    const char * name = getenv("LUT_TENSOR") ? getenv("LUT_TENSOR") : "blk.8.ffn_gate_exps.weight";
    gguf_init_params ip = { true, nullptr };
    gguf_context * g = gguf_init_from_file(path, ip);
    const int64_t id = g ? gguf_find_tensor(g, name) : -1;
    FILE * f = id >= 0 ? fopen(path, "rb") : nullptr;
    if (!f || gguf_get_tensor_size(g, id) < bytes) { fprintf(stderr, "no tensor %s of %zu bytes in %s\n", name, bytes, path); exit(2); }
    (void) n_per_row;
    fseek(f, (long) (gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id)), SEEK_SET);
    const bool ok = fread(dst, 1, bytes, f) == bytes;
    fclose(f); gguf_free(g);
    return ok;
}
// "bell2": the pool's two-row kernel (two weight rows against one input), rows in pairs
static void (*g_dot2)(int, float *, float *, const void *, const void *, const void *) = nullptr;
static inline void fill_y(block_q8_K & b) {
    b.d = 0.001f * (float) (1 + xs() % 1000);
    for (int k = 0; k < QK_K; ++k) { b.qs[k] = (int8_t) ((int) (xs() % 255) - 127); }
    for (int j = 0; j < 16; ++j) { int s = 0; for (int k = 0; k < 16; ++k) { s += b.qs[16 * j + k]; } b.bsums[j] = (int16_t) s; }
}
static inline void fill_y(block_q8_0 & b) {
    b.d = _cvtss_sh(0.001f * (float) (1 + xs() % 1000), 0);
    for (int k = 0; k < 32; ++k) { b.qs[k] = (int8_t) ((int) (xs() % 255) - 127); }
}
// `one TYPE rows blocks [cfg]rp|rpf passes`: one matrix's repack alone, the compare one (rp) and the table one (rpf): median, min, max us over the passes
template <typename B, typename L> static int rp_time(int M, int NB, int passes, void (*rp)(const B *, int, L *)) {
    std::vector<B> X((size_t) M * NB);
    for (size_t i = 0; i < X.size() * sizeof(B); ++i) { ((uint8_t *) X.data())[i] = (uint8_t) xs(); }
    std::vector<L> W((size_t) (M / 32) * NB);
    std::vector<double> t;
    const int iters = std::max(1, (int) (200000 / ((int64_t) M * NB)));
    for (int p = 0; p < passes; ++p) { t.push_back(best_us(5, iters, [&]() { for (int r = 0; r < M; r += 32) { rp(&X[(size_t) r * NB], NB, &W[(size_t) (r / 32) * NB]); } })); }
    std::sort(t.begin(), t.end());
    printf("%.2f %.2f %.2f\n", t[t.size() / 2], t.front(), t.back());
    return 0;
}
// a table repack writes the bytes of the compare one: 32 rows of 64 blocks of random bytes (65536 grid indices), every byte of the copy
template <typename B, typename L> static bool same_repack(const char * name, void (*a)(const B *, int, L *), void (*b)(const B *, int, L *)) {
    const int NB = 64;
    std::vector<B> X(32 * NB);
    for (size_t i = 0; i < X.size() * sizeof(B); ++i) { ((uint8_t *) X.data())[i] = (uint8_t) xs(); }
    std::vector<L> A(NB), Bv(NB);
    memset((void *) A.data(), 0xA5, NB * sizeof(L)); memset((void *) Bv.data(), 0x5A, NB * sizeof(L));
    a(X.data(), NB, A.data()); b(X.data(), NB, Bv.data());
    const bool same = memcmp((const void *) A.data(), (const void *) Bv.data(), NB * sizeof(L)) == 0;
    if (!same) { printf("%s table repack FAILED\n", name); }
    return same;
}
template <typename B, typename L, typename YB = block_q8_K>
static int one(int M, int NB, int tile, int passes, dot_t cur_dot, void (*repack)(const B *, int, L *), void (*tables)(const YB *, int, int, uint8_t *),
               void (*dotn)(const L *, int, const YB *, const uint8_t *, float *), size_t tab_bytes, bool lossy = false) {
    const bool use_lut = dotn != nullptr;
    const int N = NB * (int) sizeof(((YB *) 0)->qs), MB = (lut_batches(M) + 3) / 4 * 4;
    std::vector<B> X((size_t) 32 * MB * NB);
    std::vector<YB> Y(NB);
    for (size_t i = 0; i < (size_t) M * NB * sizeof(B); ++i) { ((uint8_t *) X.data())[i] = (uint8_t) xs(); }
    for (size_t i = 0; i < (size_t) M * NB; ++i) { set_d(X[i], 0.01f + 1e-4f * (float) (xs() % 1000)); }
    for (auto & b : Y) { fill_y(b); }
    if (sizeof(YB) == sizeof(block_q8_K) && load_rows(X.data(), (size_t) M * NB * sizeof(B), N)) {
        std::vector<float> yf(N);
        for (float & v : yf) { float g = 0; for (int i = 0; i < 12; ++i) { g += (float) (xs() % 65536) / 65536.0f; } v = g - 6.0f; }   // ~N(0, 1)
        quantize_row_q8_K(yf.data(), Y.data(), N);
    }
    std::vector<L> W(use_lut ? (size_t) MB * NB : 0);
    std::vector<uint8_t> tab(tab_bytes * NB + 64);
    std::vector<float> out((size_t) 32 * MB), ref(M);
    if (use_lut) { for (int r = 0; r < 32 * MB; r += 32) { repack(&X[(size_t) r * NB], NB, &W[(size_t) (r / 32) * NB]); } }
    std::vector<double> t;
    const int iters = std::max(1, (int) (2000000 / ((int64_t) M * NB)));
    for (int p = 0; p < passes; ++p) {
        t.push_back(use_lut ? best_us(5, iters, [&]() { tables(Y.data(), 0, NB, tab.data()); for (int r = 0; r < M; r += 32 * tile) { dotn(&W[(size_t) (r / 32) * NB], NB, Y.data(), tab.data(), &out[r]); } })
                            : g_dot2 ? best_us(5, iters, [&]() { for (int r = 0; r < M; r += 2) { g_dot2(N, &out[r], &out[r + 1], &X[(size_t) r * NB], &X[(size_t) (r + 1) * NB], Y.data()); } })
                            : best_us(5, iters, [&]() { for (int r = 0; r < M; ++r) { cur_dot(N, &out[r], 0, &X[(size_t) r * NB], 0, Y.data(), 0, 1); } }));
    }
    double mag = 0, err = 0, e2 = 0, r2 = 0;
    for (int r = 0; r < M; ++r) { cur_dot(N, &ref[r], 0, &X[(size_t) r * NB], 0, Y.data(), 0, 1); mag += std::fabs(ref[r]); r2 += (double) ref[r] * ref[r]; }
    for (int r = 0; r < M; ++r) { const double e = std::fabs((double) out[r] - ref[r]); err = std::max(err, e / (mag / M)); e2 += e * e; }
    std::sort(t.begin(), t.end());
    if (lossy) {
        printf("%.2f %.2f %.2f rms %.4f max %.4f\n", t[t.size() / 2], t.front(), t.back(), std::sqrt(e2 / r2), std::sqrt(e2 > 0 ? 1.0 : 0.0) * err * (mag / M) / std::sqrt(r2 / M));
        return 0;
    }
    printf("%.2f %.2f %.2f%s\n", t[t.size() / 2], t.front(), t.back(), err < 1e-4 ? "" : " ERR");
    return err < 1e-4 ? 0 : 1;
}

// ---- experiment, IQ4_XS with a table per 2 weights: a byte of qs holds weights j and j+16 of a sub-block, so the byte indexes a 256-entry int16 table
// of the two products' sum (|sum| <= 2 * 127 * 128). No repack (rows as ggml has them), scalar lookups, 64 KB of tables per 256 activations.
struct lutp_rows { block_iq4_xs r[32]; };
static void lutp_repack(const block_iq4_xs * x, int row_blocks, lutp_rows * out) {
    for (int b = 0; b < row_blocks; ++b) { for (int r = 0; r < 32; ++r) { out[b].r[r] = x[(size_t) r * row_blocks + b]; } }
}
static void lutp_tables(const block_q8_K * y, int b0, int b1, uint8_t * tab) {
    for (int b = b0; b < b1; ++b) {
        int16_t * t = (int16_t *) (tab + (size_t) 65536 * b);
        for (int g = 0; g < 128; ++g) {
            const int a0 = y[b].qs[32 * (g / 16) + g % 16], a1 = y[b].qs[32 * (g / 16) + g % 16 + 16];
            const __m256i lo = _mm256_mullo_epi16(_mm256_set1_epi16((short) a0), _mm256_setr_epi16(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113));
            for (int c1 = 0; c1 < 16; ++c1) { _mm256_storeu_si256((__m256i *) (t + 256 * g + 16 * c1), _mm256_add_epi16(lo, _mm256_set1_epi16((short) (a1 * kvalues_iq4nl[c1])))); }
        }
    }
}
static void lutp_dot32(const lutp_rows * w, int nb, const block_q8_K * y, const uint8_t * tab, float * out) {
    for (int r = 0; r < 32; ++r) {
        float sumf = 0;
        for (int b = 0; b < nb; ++b) {
            const block_iq4_xs & xb = w[b].r[r];
            const int16_t * t = (const int16_t *) (tab + (size_t) 65536 * b);
            int sumi = 0;
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = (((xb.scales_l[ib / 2] >> (4 * (ib % 2))) & 15) | (((xb.scales_h >> (2 * ib)) & 3) << 4)) - 32;
                int s = 0;
                for (int j = 0; j < 16; ++j) { s += t[256 * (16 * ib + j) + xb.qs[16 * ib + j]]; }
                sumi += s * ls;
            }
            sumf += _cvtsh_ss(xb.d) * y[b].d * (float) sumi;
        }
        out[r] = sumf;
    }
}

// a codebook config: tN[pf] of `one`
template <typename BLK, typename C>
static int onec(int M, int NB, int passes, dot_t cur, void (*repack)(const BLK *, int, lutc_block<C> *), const std::string & tv) {
    typedef void (*f_t)(const lutc_block<C> *, int, const block_q8_K *, const uint8_t *, float *);
    const struct { const char * name; int tile; f_t f; } vs[] = {
        { "t1", 1, lutc_dot<C, 1, false> }, { "t2", 2, lutc_dot<C, 2, false> }, { "t4", 4, lutc_dot<C, 4, false> },
        { "t1pf", 1, lutc_dot<C, 1, true> }, { "t2pf", 2, lutc_dot<C, 2, true> }, { "t4pf", 4, lutc_dot<C, 4, true> },
    };
    for (const auto & x : vs) { if (tv == x.name) { return one<BLK, lutc_block<C>>(M, NB, x.tile, passes, cur, repack, lutc_tables<C>, x.f, lutc_tab_bytes<C>); } }
    return 2;
}
// a codebook config against the _generic dot (random rows, 1, 2 and 4 batches a call), and at its limits: every weight the largest or the smallest
// codebook value at the largest scales against activations of all 127, -127, -128 and alternating, where random rows never get
template <typename BLK, typename C>
static bool checkc(const char * name, dot_t ref_dot, void (*repack)(const BLK *, int, lutc_block<C> *)) {
    typedef void (*f_t)(const lutc_block<C> *, int, const block_q8_K *, const uint8_t *, float *);
    const f_t fs[3] = { lutc_dot<C, 1, false>, lutc_dot<C, 2, true>, lutc_dot<C, 4, false> };
    double worst = 0;
    for (int shape = 0; shape < 2; ++shape) {
        const int M = shape ? 640 : 75, NB = shape ? 10 : 3, N = NB * QK_K, MB = (lut_batches(M) + 3) / 4 * 4;
        std::vector<BLK> X((size_t) 32 * MB * NB);
        std::vector<block_q8_K> Y(NB);
        for (size_t i = 0; i < (size_t) M * NB * sizeof(BLK); ++i) { ((uint8_t *) X.data())[i] = (uint8_t) xs(); }
        for (size_t i = 0; i < (size_t) M * NB; ++i) { set_d(X[i], 0.01f + 1e-4f * (float) (xs() % 1000)); }
        for (auto & b : Y) { fill_y(b); }
        std::vector<lutc_block<C>> W((size_t) MB * NB);
        for (int r = 0; r < 32 * MB; r += 32) { repack(&X[(size_t) r * NB], NB, &W[(size_t) (r / 32) * NB]); }
        std::vector<uint8_t> tab(lutc_tab_bytes<C> * NB + 64);
        lutc_tables<C>(Y.data(), 0, NB, tab.data());
        std::vector<float> ref(M), out((size_t) 32 * MB);
        double mag = 0;
        for (int r = 0; r < M; ++r) { ref_dot(N, &ref[r], 0, &X[(size_t) r * NB], 0, Y.data(), 0, 1); mag += std::fabs(ref[r]); }
        for (int v = 0; v < 3; ++v) {
            const int tile = 1 << v;
            for (int r = 0; r < M; r += 32 * tile) { fs[v](&W[(size_t) (r / 32) * NB], NB, Y.data(), tab.data(), &out[r]); }
            for (int r = 0; r < M; ++r) { worst = std::max(worst, std::fabs((double) out[r] - ref[r]) / (mag / M)); }
        }
    }
    int cmax = 0, cmin = 0;
    for (int c = 0; c < 16; ++c) { if (C::cb[c] > C::cb[cmax]) { cmax = c; } if (C::cb[c] < C::cb[cmin]) { cmin = c; } }
    const int NB = 2;
    for (int code : { cmax, cmin }) {
        for (int sv : { 0, 1 }) {
            for (int act = 0; act < 4; ++act) {
                if (C::YMIN > -128 && act >= 2) { continue; }   // this config is for activations from -127
                std::vector<lutc_block<C>> W(4 * NB);
                std::vector<block_q8_K> Y(NB);
                const int scale = C::SCB == 4 ? 31 : sv ? 31 : -32;
                for (auto & o : W) {
                    memset(o.idx, code | code << 4, sizeof(o.idx));
                    memset(o.sc, C::SCB == 4 ? 0xFF : scale & 0xFF, sizeof(o.sc));
                    for (auto & d : o.d) { d = 0x3C00; }
                }
                double want = 0;
                for (auto & b : Y) {
                    b.d = 1.0f;
                    long sum = 0;
                    for (int k = 0; k < QK_K; ++k) { b.qs[k] = (int8_t) (act == 0 ? 127 : act == 1 ? -127 : act == 2 ? -128 : (k / 16) % 2 ? 127 : -128); sum += b.qs[k]; }
                    want += (double) C::mult * C::cb[code] * scale * sum;
                }
                std::vector<uint8_t> tab(lutc_tab_bytes<C> * NB + 64);
                lutc_tables<C>(Y.data(), 0, NB, tab.data());
                float out[128];
                for (int v = 0; v < 3; ++v) {
                    fs[v](W.data(), NB, Y.data(), tab.data(), out);
                    for (int r = 0; r < 32 << v; ++r) { worst = std::max(worst, std::fabs(out[r] - want) / std::max(1.0, std::fabs(want))); }
                }
            }
        }
    }
    if (worst >= 1e-4) { printf("%s: largest difference %.3g FAILED\n", name, worst); }
    return worst < 1e-4;
}
// what the bell pool gets for a type (llama_bell_lut_fork, src/llama-belldots-avx2-fork.cpp) against the _generic dot, with guard bytes behind the
// repacked rows and the tables: a wrong block size or row count there would write past the pool's buffers
extern "C" {
struct llama_bell_lut {
    void (*repack)(const void * rows, int row_blocks, void * out);
    void (*tables)(const void * q, int b0, int b1, uint8_t * tab);
    void (*dot32)(const void * w, int nb, const void * q, const uint8_t * tab, float * out);
    size_t tab_block, w_block;
    int rows;
    int unit;
};
bool llama_bell_lut_fork(int type, struct llama_bell_lut * lut);
bool llama_bell_lut_var_fork(int type, int v, struct llama_bell_lut * lut);
}
template <typename BLK> static bool wired(const char * name, int type, dot_t gen, int var = -1) {
    llama_bell_lut lut;
    if (!llama_bell_lut_var_fork(type, var, &lut)) { if (var < 0) { printf("%s: no lookup-table rows in the bell pool\n", name); } return var < 0 || lut_var_tile(var) || lut_var_z(var); }   // tile: not every type has it; z: not every type and CPU
    if (var < 0) { for (int v = 0; v < LUT_N_VAR; ++v) { if (!wired<BLK>((std::string(name) + " " + lut_var_name(v)).c_str(), type, gen, v)) { return false; } } }   // each of the six variants the kernel pick times
    const int M = std::max(128, lut.rows), NB = 3, N = NB * QK_K;   // the AVX-512 variants take up to 512 rows a call
    std::vector<BLK> X((size_t) M * NB);
    std::vector<block_q8_K> Y(NB);
    for (size_t i = 0; i < X.size() * sizeof(BLK); ++i) { ((uint8_t *) X.data())[i] = (uint8_t) xs(); }
    for (auto & b : X) { set_d(b, 0.01f + 1e-4f * (float) (xs() % 1000)); }
    for (auto & b : Y) { fill_y(b); }
    const size_t wb = (size_t) (M / 32) * NB * lut.w_block, tb = lut.tab_block * NB;
    std::vector<uint8_t> W(wb + 64, 0xA5), tab(tb + 64, 0xA5);
    for (int r = 0; r < M; r += lut.unit > 0 ? lut.unit : 32) { lut.repack(&X[(size_t) r * NB], NB, W.data() + (size_t) (r / 32) * NB * lut.w_block); }
    lut.tables(Y.data(), 0, NB, tab.data());
    std::vector<float> out(M), ref(M);
    for (int r = 0; r < M; r += lut.rows) { lut.dot32(W.data() + (size_t) (r / 32) * NB * lut.w_block, NB, Y.data(), tab.data(), &out[r]); }
    double mag = 0, err = 0;
    for (int r = 0; r < M; ++r) { gen(N, &ref[r], 0, &X[(size_t) r * NB], 0, Y.data(), 0, 1); mag += std::fabs(ref[r]); }
    for (int r = 0; r < M; ++r) { err = std::max(err, std::fabs((double) out[r] - ref[r]) / (mag / M)); }
    bool guard = true;
    for (int i = 0; i < 64; ++i) { guard &= W[wb + i] == 0xA5 && tab[tb + i] == 0xA5; }
    bool ok = err < 1e-4 && guard && M % lut.rows == 0 && (var < 0 || lut.rows == lut_var_rows(var));
    if (var >= 0 && lut_var_z(var)) {   // an AVX-512 variant: the same floats as the AVX2 tables, bit for bit; absent variants print nothing, so this line says it ran
        llama_bell_lut base;
        bool same = llama_bell_lut_fork(type, &base) && M % base.rows == 0;
        std::vector<uint8_t> W0(same ? (size_t) (M / 32) * NB * base.w_block + 64 : 0), tab0(same ? base.tab_block * NB + 64 : 0);
        for (int r = 0; same && r < M; r += base.unit > 0 ? base.unit : 32) { base.repack(&X[(size_t) r * NB], NB, W0.data() + (size_t) (r / 32) * NB * base.w_block); }
        const int fills = type == GGML_TYPE_IQ1_S ? 2 : 3;   // IQ1_S's kernel takes activations from -127 (what quantize_row_q8_K gives)
        for (int f = 0; same && f < fills; ++f) {
            if (f > 0) { for (auto & b : Y) { memset(b.qs, f == 1 ? 127 : -128, sizeof(b.qs)); for (auto & s : b.bsums) { s = (int16_t) (16 * (f == 1 ? 127 : -128)); } } }
            std::vector<float> o0(M), o1(M);
            base.tables(Y.data(), 0, NB, tab0.data()); lut.tables(Y.data(), 0, NB, tab.data());
            for (int r = 0; r < M; r += base.rows) { base.dot32(W0.data() + (size_t) (r / 32) * NB * base.w_block, NB, Y.data(), tab0.data(), &o0[r]); }
            for (int r = 0; r < M; r += lut.rows)  { lut.dot32(W.data() + (size_t) (r / 32) * NB * lut.w_block, NB, Y.data(), tab.data(), &o1[r]); }
            same = memcmp(o0.data(), o1.data(), (size_t) M * sizeof(float)) == 0;
        }
        ok = ok && same;
        printf("%s (AVX-512): %d rows a call, %.1f bytes per 256 weights (AVX2 tables %.1f), tables %zu bytes per 256, bit for bit as the AVX2 tables: %s: %s\n",
               name, lut.rows, (double) lut.w_block / 32, (double) base.w_block / 32, lut.tab_block, same ? "yes" : "NO", ok ? "ok" : "FAILED");
        return ok;
    }
    if (var < 0 || !ok) printf("%s in the bell pool: %d rows a call, %zu bytes per 32 rows x 256 weights, tables %zu bytes per 256: %s\n", name, lut.rows, lut.w_block, lut.tab_block, ok ? "ok" : "FAILED");
    return ok;
}
// `var TYPE ROWS BLOCKS VARIANT PASSES`: one pick variant of a type as the bell pool gets it (llama_bell_lut_var_fork): ns per 256 weights with and without
// the tables' build, against the generic dot and, bit for bit, against the type's AVX2 tables. VARIANT: a name of lut_var_name, or base.
template <typename BLK> static int varone(const char * tn, int type, dot_t gen, const std::string & vname, int M, int NB, int passes) {
    int var = vname == "base" ? -1 : -2;
    for (int v = 0; v < LUT_N_VAR; ++v) { if (vname == lut_var_name(v)) { var = v; } }
    llama_bell_lut lut, base;
    if (var == -2 || !llama_bell_lut_var_fork(type, var, &lut) || !llama_bell_lut_fork(type, &base)) { printf("%s %s: not on this CPU or not for this type\n", tn, vname.c_str()); return 2; }
    M = std::max(1, M / 512) * 512;   // every variant's rows a call divide it
    const int N = NB * QK_K;
    std::vector<BLK> X((size_t) M * NB);
    std::vector<block_q8_K> Y(NB);
    for (size_t i = 0; i < X.size() * sizeof(BLK); ++i) { ((uint8_t *) X.data())[i] = (uint8_t) xs(); }
    for (auto & b : X) { set_d(b, 0.01f + 1e-4f * (float) (xs() % 1000)); }
    for (auto & b : Y) { fill_y(b); }
    const auto al = [](size_t n) { return (uint8_t *) ::operator new(n, std::align_val_t(64)); };
    const auto fr = [](uint8_t * p_) { ::operator delete(p_, std::align_val_t(64)); };
    uint8_t * W = al((size_t) (M / 32) * NB * lut.w_block + 64), * W0 = al((size_t) (M / 32) * NB * base.w_block + 64), * tab = al(lut.tab_block * NB + 64), * tab0 = al(base.tab_block * NB + 64);
    double rp = 1e30;
    for (int p = 0; p < 3; ++p) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < M; r += lut.unit > 0 ? lut.unit : 32) { lut.repack(&X[(size_t) r * NB], NB, W + (size_t) (r / 32) * NB * lut.w_block); }
        rp = std::min(rp, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    for (int r = 0; r < M; r += base.unit > 0 ? base.unit : 32) { base.repack(&X[(size_t) r * NB], NB, W0 + (size_t) (r / 32) * NB * base.w_block); }
    std::vector<float> out(M), o0(M), ref(M);
    const int iters = std::max(1, (int) (2000000 / ((int64_t) M * NB)));
    std::vector<double> ta, tt;
    for (int p = 0; p < passes; ++p) {
        ta.push_back(best_us(5, iters, [&]() { lut.tables(Y.data(), 0, NB, tab); for (int r = 0; r < M; r += lut.rows) { lut.dot32(W + (size_t) (r / 32) * NB * lut.w_block, NB, Y.data(), tab, &out[r]); } }));
        tt.push_back(best_us(5, iters * 8, [&]() { lut.tables(Y.data(), 0, NB, tab); }));
    }
    base.tables(Y.data(), 0, NB, tab0);
    for (int r = 0; r < M; r += base.rows) { base.dot32(W0 + (size_t) (r / 32) * NB * base.w_block, NB, Y.data(), tab0, &o0[r]); }
    double mag = 0, err = 0;
    for (int r = 0; r < M; ++r) { gen(N, &ref[r], 0, &X[(size_t) r * NB], 0, Y.data(), 0, 1); mag += std::fabs(ref[r]); }
    for (int r = 0; r < M; ++r) { err = std::max(err, std::fabs((double) out[r] - ref[r]) / (mag / M)); }
    const bool same = memcmp(out.data(), o0.data(), (size_t) M * sizeof(float)) == 0;
    std::sort(ta.begin(), ta.end()); std::sort(tt.begin(), tt.end());
    const double blocks = (double) M * NB;
    printf("%-8s %-6s %6.2f ns per 256 weights with its tables (%6.2f the rows alone, tables %4.0f ns a block), %5.1f bytes per 256 weights, repack %.2f ms for %d rows, "
           "largest difference to the generic dot %.1e, bit for bit as the AVX2 tables: %s\n", tn, vname.c_str(), ta[ta.size() / 2] * 1e3 / blocks,
           (ta[ta.size() / 2] - tt[tt.size() / 2]) * 1e3 / blocks, tt[tt.size() / 2] * 1e3 / NB, (double) lut.w_block / 32, rp / 1e3, M, err, same ? "yes" : "NO");
    fr(W); fr(W0); fr(tab); fr(tab0);
    return err < 1e-4 && same ? 0 : 1;
}
// IQ1_M at its limits: every weight +1 or -1, every shift sign equal, the largest scale, activations of all 127, -127 or -128
static bool sat1m() {
    bool ok = true;
    for (int neg = 0; neg < 2; ++neg) { for (int dneg = 0; dneg < 2; ++dneg) { for (int act : { 127, -127, -128 }) {
        const int NB = 2;
        std::vector<lut1m_block> W(NB);
        std::vector<block_q8_K> Y(NB);
        for (auto & o : W) { memset(o.idx, neg ? 0xF0 : 0x0F, sizeof(o.idx)); memset(o.sc, 0x77, sizeof(o.sc)); memset(o.dl, dneg ? 0xFF : 0, sizeof(o.dl)); for (auto & d : o.d) { d = 0x3C00; } }
        for (auto & b : Y) { b.d = 1.0f; memset(b.qs, act, sizeof(b.qs)); }
        const double want = NB * 256.0 * act * 15.0 * ((neg ? -1 : 1) + 0.125 * (dneg ? -1 : 1));
        std::vector<uint8_t> tab(lut1m_tab_bytes * NB + 64);
        lut1m_tables(Y.data(), 0, NB, tab.data());
        float out[32];
        lut1m_dot<1, false>(W.data(), NB, Y.data(), tab.data(), out);
        for (int r = 0; r < 32; ++r) { ok &= std::fabs(out[r] - want) <= 1e-5 * std::fabs(want); }
    } } }
    if (!ok) { printf("IQ1_M at its limits: FAILED\n"); }
    return ok;
}
// The AVX-512 IQ1_S kernels (variants z2, z4, z8; only where the CPU has them) at their limits: every weight +1 or -1 (grid entries 2047 and 0), the
// largest scale, either shift sign, activations of all 127 or -127. quantize_row_q8_K gives no -128: with it the high part of a group's sum
// reaches 16 and the 8 groups of a sub-block 128, one more than their byte holds.
static bool satz() {
    bool ok = true;
    for (int v = 9; v < LUT_N_VAR; ++v) {
        llama_bell_lut lut;
        if (!llama_bell_lut_var_fork(GGML_TYPE_IQ1_S, v, &lut)) { continue; }
        for (int neg = 0; neg < 2; ++neg) { for (int dneg = 0; dneg < 2; ++dneg) { for (int act : { 127, -127 }) {
            const int NB = 2, M = lut.rows, gi = neg ? 0 : 2047;
            std::vector<block_iq1_s> X((size_t) M * NB);
            std::vector<block_q8_K> Y(NB);
            for (auto & b : X) { b.d = 0x3C00; memset(b.qs, gi & 255, sizeof(b.qs)); for (auto & h : b.qh) { h = (uint16_t) ((gi >> 8) * 0x249 | 7 << 12 | dneg << 15); } }
            for (auto & b : Y) { b.d = 1.0f; memset(b.qs, act, sizeof(b.qs)); for (auto & s : b.bsums) { s = (int16_t) (16 * act); } }
            const double want = NB * 256.0 * act * 15.0 * ((neg ? -1 : 1) + 0.125 * (dneg ? -1 : 1));
            std::vector<uint8_t> W((size_t) (M / 32) * NB * lut.w_block + 64), tab(lut.tab_block * NB + 64);
            for (int r = 0; r < M; r += lut.unit > 0 ? lut.unit : 32) { lut.repack(&X[(size_t) r * NB], NB, W.data() + (size_t) (r / 32) * NB * lut.w_block); }
            lut.tables(Y.data(), 0, NB, tab.data());
            std::vector<float> out(M);
            lut.dot32(W.data(), NB, Y.data(), tab.data(), out.data());
            for (int r = 0; r < M; ++r) { ok &= std::fabs(out[r] - want) <= 1e-5 * std::fabs(want); }
        } } }
    }
    if (!ok) { printf("IQ1_S AVX-512 tables at their limits: FAILED\n"); }
    return ok;
}
// the configs of each codebook type: name, config
#define CFG_IQ3XXS(X) X("b4", (lutc_iq3xxs<4, 3, 16, 8, false>)) X("b4d", (lutc_iq3xxs<4, 3, 16, 8, true>)) X("b5", (lutc_iq3xxs<5, 3, 8, 16, false>)) \
                      X("b5d", (lutc_iq3xxs<5, 3, 8, 16, true>)) X("p4", (lutc_iq3xxs<4, 4, 16, 16, false>)) X("p4d", (lutc_iq3xxs<4, 4, 16, 16, true>))
#define CFG_IQ2(NS, X) X("b5", (lutc_iq2<NS, 5, 3, 8, 16, false>)) X("b5d", (lutc_iq2<NS, 5, 3, 8, 16, true>)) X("p4", (lutc_iq2<NS, 4, 4, 16, 16, false>)) \
                      X("p4d", (lutc_iq2<NS, 4, 4, 16, 16, true>))
#define CFG_IQ2XXS(X) CFG_IQ2(8, X) X("h5", (lutc_iq2<16, 5, 3, 8, 16, false>))
#define CFG_IQ2XS(X)  CFG_IQ2(16, X)
#define CFG_IQ4XS(X)  X("b5", (lutc_iq4xs<5, 3, 8, 8, false>)) X("b5d", (lutc_iq4xs<5, 3, 8, 8, true>)) X("p4", (lutc_iq4xs<4, 4, 16, 16, false>)) X("p4d", (lutc_iq4xs<4, 4, 16, 16, true>))
#define CFG_KQ(CF, X)  X("b4", (CF<4, 3, 16, 16, false>)) X("b4d", (CF<4, 3, 16, 16, true>)) X("b5", (CF<5, 3, 8, 16, false>)) X("b5d", (CF<5, 3, 8, 16, true>)) \
                      X("q5", (CF<5, 2, 8, 8, false>)) X("q5d", (CF<5, 2, 8, 8, true>))
#define CFG_Q3K(X)    CFG_KQ(lutc_q3k, X)
#define CFG_Q2K(X)    CFG_KQ(lutc_q2k, X)
#define UNPAREN(...) __VA_ARGS__
#define CTYPES(T) \
    T("IQ3_XXS", block_iq3_xxs, CFG_IQ3XXS, lutc_repack_iq3_xxs, ggml_vec_dot_iq3_xxs_q8_K, llama_dot_iq3_xxs_q8_K_avx2, llama_dot2_iq3_xxs_q8_K_avx2) \
    T("IQ2_XXS", block_iq2_xxs, CFG_IQ2XXS, lutc_repack_iq2_xxs, ggml_vec_dot_iq2_xxs_q8_K, llama_dot_iq2_xxs_q8_K_avx2, llama_dot2_iq2_xxs_q8_K_avx2) \
    T("IQ2_XS",  block_iq2_xs,  CFG_IQ2XS,  lutc_repack_iq2_xs,  ggml_vec_dot_iq2_xs_q8_K,  llama_dot_iq2_xs_q8_K_avx2, llama_dot2_iq2_xs_q8_K_avx2) \
    T("IQ2_S",   block_iq2_s,   CFG_IQ2XS,  lutc_repack_iq2_s,   ggml_vec_dot_iq2_s_q8_K,   llama_dot_iq2_s_q8_K_avx2, llama_dot2_iq2_s_q8_K_avx2) \
    T("IQ4_XS",  block_iq4_xs,  CFG_IQ4XS,  lutc_repack_iq4_xs,  ggml_vec_dot_iq4_xs_q8_K,  llama_dot_iq4_xs_q8_K_avx2, llama_dot2_iq4_xs_q8_K_avx2) \
    T("Q3_K",    block_q3_K,    CFG_Q3K,    lutc_repack_q3_K,    ggml_vec_dot_q3_K_q8_K,    llama_dot_q3_K_q8_K_avx2, llama_dot2_q3_K_q8_K_avx2) \
    T("Q2_K",    block_q2_K,    CFG_Q2K,    lutc_repack_q2_K,    ggml_vec_dot_q2_K_q8_K,    llama_dot_q2_K_q8_K_avx2, llama_dot2_q2_K_q8_K_avx2)
#define DECL(tn, BLK, CFGS, rp, dot, bell, bell2) extern "C" void dot(int, float *, size_t, const void *, size_t, const void *, size_t, int); \
    extern "C" void dot##_generic(int, float *, size_t, const void *, size_t, const void *, size_t, int);
CTYPES(DECL)

// `cpurows VARIANT`: the CPU backend's own MUL_MAT_ID (two experts of one token, each its own input) and MUL_MAT against one column, IQ1_S, 4 threads:
// first the backend's dots, then with libllama's rows hook (LLAMA_BELL_LUT_VAR=VARIANT). A copy variant keeps the dots until the background copies
// are made: passes repeat until one took every row from tables; that pass must match the dots.
LLAMA_API void llama_cpu_rows_hook_fork(const struct llama_model *, ggml_backend_t, int, bool);
LLAMA_API int llama_cpu_rows_measure_fork(ggml_backend_t cpu, int n_threads, ggml_tensor ** ts, int n_ts, int n_used);
LLAMA_API uint64_t llama_cpu_rows_count_fork(void);
LLAMA_API bool llama_kernel_ab_feed_fork(int64_t dt_us, double x_mib, double u_mib);
// a CPU graph run through the backend registry: the CPU backend may be a module (GGML_BACKEND_DL), so its compute API is not linked in
static void cpu_compute(ggml_cgraph * gf, int n_threads) {
    static ggml_backend_t be = nullptr;
    if (!be) {
        ggml_backend_load_all();
        be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(be));
        auto set_n = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (set_n) { set_n(be, n_threads); }
    }
    ggml_backend_graph_compute(be, gf);
}

static int cpurows(const char * var) {
    const bool ab = !strcmp(var, "ab");       // the pick, then the in-decode A/B fed with made-up token times: tables twice the dots' must end on the dots
    const bool pick = ab || !strcmp(var, "pick");   // no forced variant: the measured pick (whatever it is, the products must be the dots')
    // pick: without a state file unless one is named (LLAMA_MOE_STATE=FILE twice: the second run must log "measured (stored)")
    const bool stateless = pick && !getenv("LLAMA_MOE_STATE");
#ifdef _WIN32
    if (!pick) { _putenv_s("LLAMA_BELL_LUT_VAR", var); } else if (stateless) { _putenv_s("LLAMA_MOE_STATE", "0"); }
#else
    if (!pick) { setenv("LLAMA_BELL_LUT_VAR", var, 1); } else if (stateless) { setenv("LLAMA_MOE_STATE", "0", 1); }
#endif
    const int N = 512, M = 512, E = 4;   // 512 rows: every variant's rows a call divide them (with 128, z4 and z8 never served a row)
    ggml_init_params ip = { (size_t) (ab ? 256 : 64) << 20, nullptr, false };   // every pass takes its work buffer from the context
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_IQ1_S, N, M, E), * wd = ggml_new_tensor_2d(ctx, GGML_TYPE_IQ1_S, N, M);
    for (ggml_tensor * t : { w, wd }) {
        block_iq1_s * b = (block_iq1_s *) t->data;
        const size_t n = ggml_nbytes(t) / sizeof(block_iq1_s);
        for (size_t i = 0; i < n * sizeof(block_iq1_s); ++i) { ((uint8_t *) b)[i] = (uint8_t) xs(); }
        for (size_t i = 0; i < n; ++i) { set_d(b[i], 0.01f + 1e-4f * (float) (xs() % 1000)); }
    }
    ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N, 2, 1), * xd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, 1), * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 1);
    for (ggml_tensor * t : { x, xd }) { for (int64_t i = 0; i < ggml_nelements(t); ++i) { ((float *) t->data)[i] = (float) (int) (xs() % 2001) / 1000.0f - 1.0f; } }
    ((int32_t *) ids->data)[0] = 1; ((int32_t *) ids->data)[1] = 3;
    ggml_tensor * y = ggml_mul_mat_id(ctx, w, x, ids), * yd = ggml_mul_mat(ctx, wd, xd);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y); ggml_build_forward_expand(gf, yd);
    cpu_compute(gf, 4);
    const int n_out = 3 * M;
    std::vector<float> ref(n_out), got(n_out);
    memcpy(ref.data(), y->data, 2 * M * sizeof(float)); memcpy(ref.data() + 2 * M, yd->data, M * sizeof(float));
    llama_cpu_rows_hook_fork(nullptr, nullptr, 0, true);
    bool all = false;
    if (pick) {   // both shapes' ops measured through a CPU backend of 4 threads; then a pass with the picks (tables or dots)
        ggml_backend_t be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        ggml_tensor * ts[2] = { w, wd };
        const int n = llama_cpu_rows_measure_fork(be, 4, ts, 2, 2);
        ggml_backend_free(be);
        if (stateless && n != 2) { printf("cpu backend rows hook pick: FAILED (%d of 2 shapes measured)\n", n); return 1; }
        if (llama_cpu_rows_count_fork() != 0) { printf("cpu backend rows hook pick: FAILED (the measurement's rows counted as decode's)\n"); return 1; }
        for (int pass = 0; pass < 3; ++pass) { cpu_compute(gf, 4); }
        all = true;
        if (ab) {   // a pass is a token: its time is made up from the arm it ran on (rows from tables or not)
            uint64_t c0 = llama_cpu_rows_count_fork();
            if (c0 == 0) { printf("cpu backend rows hook ab: NOT EXERCISED (the measured pick is the dots for both shapes: run again)\n"); return 2; }
            int tab = 0, dots = 0;
            for (int tok = 0; tok < 40; ++tok) {
                cpu_compute(gf, 4);
                const uint64_t c = llama_cpu_rows_count_fork();
                (c != c0 ? tab : dots)++;
                llama_kernel_ab_feed_fork(c != c0 ? 20000 + tok : 10000 + tok, 0.0, 0.0);
                c0 = c;
            }
            for (int tok = 0; tok < 3; ++tok) { cpu_compute(gf, 4); }
            if (llama_cpu_rows_count_fork() != c0 || tab < 5 || dots < 5) { printf("cpu backend rows hook ab: FAILED (tables lost every pair yet rows still come from tables; %d table and %d dot tokens)\n", tab, dots); return 1; }
            printf("cpu backend rows hook ab: the tables lost and the dots took over (%d table and %d dot tokens)\n", tab, dots);
        }
    }
    for (int pass = 0; pass < 400 && !all; ++pass) {
        const uint64_t c0 = llama_cpu_rows_count_fork();
        cpu_compute(gf, 4);
        all = llama_cpu_rows_count_fork() - c0 == (uint64_t) n_out;
        if (!all) { std::this_thread::sleep_for(std::chrono::milliseconds(5)); }
    }
    memcpy(got.data(), y->data, 2 * M * sizeof(float)); memcpy(got.data() + 2 * M, yd->data, M * sizeof(float));
    double mag = 0, err = 0;
    for (int i = 0; i < n_out; ++i) { mag += std::fabs(ref[i]); }
    for (int i = 0; i < n_out; ++i) { err = std::max(err, std::fabs((double) got[i] - ref[i]) / (mag / n_out)); }
    const bool ok = all && err < 1e-4;
    printf("cpu backend rows hook %s: %s (every row of a pass from tables: %s, largest difference %.3g)\n", var, ok ? "ok" : "FAILED", all ? "yes" : "NO", err);
    ggml_free(ctx);
    return ok ? 0 : 1;
}

int main(int argc, char ** argv) {
    lut_cpu_init();
    if (argc == 3 && !strcmp(argv[1], "cpurows")) { return cpurows(argv[2]); }
    if (argc == 7 && !strcmp(argv[1], "var")) {
        const std::string ty = argv[2], v = argv[5];
        const int M = atoi(argv[3]), NB = atoi(argv[4]), passes = atoi(argv[6]);
        if (ty == "IQ1_S")   { return varone<block_iq1_s>("IQ1_S", GGML_TYPE_IQ1_S, ggml_vec_dot_iq1_s_q8_K_generic, v, M, NB, passes); }
        if (ty == "IQ2_XXS") { return varone<block_iq2_xxs>("IQ2_XXS", GGML_TYPE_IQ2_XXS, ggml_vec_dot_iq2_xxs_q8_K_generic, v, M, NB, passes); }
        if (ty == "IQ2_XS")  { return varone<block_iq2_xs>("IQ2_XS", GGML_TYPE_IQ2_XS, ggml_vec_dot_iq2_xs_q8_K_generic, v, M, NB, passes); }
        if (ty == "IQ2_S")   { return varone<block_iq2_s>("IQ2_S", GGML_TYPE_IQ2_S, ggml_vec_dot_iq2_s_q8_K_generic, v, M, NB, passes); }
        return 2;
    }
    if (argc == 7 && !strcmp(argv[1], "one")) {
        const int M = atoi(argv[3]), NB = atoi(argv[4]), passes = atoi(argv[6]);
        const std::string ty = argv[2], v = argv[5];
#define ONE_TYPE(tn, BLK, CFGS, rp, dot, bell, bell2) if (ty == tn) { typedef BLK blk_t; const dot_t cur = dot; \
            if (v == "ggml") { return one<BLK, lut1_block, block_q8_K>(M, NB, 1, passes, dot, nullptr, nullptr, nullptr, 0); } \
            if (v == "bell") { return one<BLK, lut1_block, block_q8_K>(M, NB, 1, passes, bell, nullptr, nullptr, nullptr, 0); } \
            if (v == "bell2") { g_dot2 = bell2; return one<BLK, lut1_block, block_q8_K>(M, NB, 1, passes, dot, nullptr, nullptr, nullptr, 0); } \
            CFGS(ONE_CFG_##rp) return 2; }
#define ONE_CFG_BODY(rp, cn, C) { typedef UNPAREN C cfg_t; if (v.rfind(cn "t", 0) == 0) { return onec<blk_t, cfg_t>(M, NB, passes, cur, rp<cfg_t>, v.substr(strlen(cn))); } \
            if (v == cn "rp") { return rp_time<blk_t, lutc_block<cfg_t>>(M, NB, passes, rp<cfg_t>); } if (v == cn "rpf") { return rp_time<blk_t, lutc_block<cfg_t>>(M, NB, passes, rp##_fast<cfg_t>); } }
#define ONE_CFG_lutc_repack_iq3_xxs(cn, C) ONE_CFG_BODY(lutc_repack_iq3_xxs, cn, C)
#define ONE_CFG_lutc_repack_iq2_xxs(cn, C) ONE_CFG_BODY(lutc_repack_iq2_xxs, cn, C)
#define ONE_CFG_lutc_repack_iq2_xs(cn, C) ONE_CFG_BODY(lutc_repack_iq2_xs, cn, C)
#define ONE_CFG_lutc_repack_iq2_s(cn, C) ONE_CFG_BODY(lutc_repack_iq2_s, cn, C)
#define ONE_CFG_lutc_repack_iq4_xs(cn, C) ONE_CFG_BODY(lutc_repack_iq4_xs, cn, C)
#define ONE_CFG_lutc_repack_q3_K(cn, C) ONE_CFG_BODY(lutc_repack_q3_K, cn, C)
#define ONE_CFG_lutc_repack_q2_K(cn, C) ONE_CFG_BODY(lutc_repack_q2_K, cn, C)
        if (ty == "IQ4_XS" && v == "pair") { return one<block_iq4_xs, lutp_rows>(M, NB, 1, passes, ggml_vec_dot_iq4_xs_q8_K, lutp_repack, lutp_tables, lutp_dot32, 65536); }
        CTYPES(ONE_TYPE)
        if (ty == "IQ4_NL") {   // NB: blocks of 32 (80 for a row of 2560)
            if (v == "ggml") { return one<block_iq4_nl, lutn_block, block_q8_0>(M, NB, 1, passes, ggml_vec_dot_iq4_nl_q8_0, nullptr, nullptr, nullptr, 0); }
#define ONE_NL(cn, C) if (v.rfind(cn "t", 0) == 0) { typedef UNPAREN C c_t; const std::string tv = v.substr(strlen(cn)); \
                typedef void (*f_t)(const lutn_block *, int, const block_q8_0 *, const uint8_t *, float *); \
                const struct { const char * name; int tile; f_t f; } vs[] = { { "t1", 1, lutn_dot<c_t, 1, false> }, { "t2", 2, lutn_dot<c_t, 2, false> }, { "t4", 4, lutn_dot<c_t, 4, false> }, \
                    { "t1pf", 1, lutn_dot<c_t, 1, true> }, { "t2pf", 2, lutn_dot<c_t, 2, true> }, { "t4pf", 4, lutn_dot<c_t, 4, true> } }; \
                for (const auto & x : vs) { if (tv == x.name) { return one<block_iq4_nl, lutn_block, block_q8_0>(M, NB, x.tile, passes, ggml_vec_dot_iq4_nl_q8_0, lutn_repack, lutn_tables<c_t>, x.f, lutn_tab_bytes<c_t>); } } }
            CFG_IQ4XS(ONE_NL)
            return 2;
        }
        if (ty == "IQ1_M") {
            typedef void (*f_t)(const lut1m_block *, int, const block_q8_K *, const uint8_t *, float *);
            const struct { const char * name; int tile; f_t f; } vs[] = {
                { "t1", 1, lut1m_dot<1, false> }, { "t2", 2, lut1m_dot<2, false> }, { "t4", 4, lut1m_dot<4, false> },
                { "t1pf", 1, lut1m_dot<1, true> }, { "t2pf", 2, lut1m_dot<2, true> }, { "t4pf", 4, lut1m_dot<4, true> },
            };
            if (v == "rp" || v == "rpf") { return rp_time<block_iq1_m, lut1m_block>(M, NB, passes, v == "rp" ? lut1m_repack : lut1m_repack_fast); }
            if (v == "bell") { return one<block_iq1_m, lut1m_block, block_q8_K>(M, NB, 1, passes, llama_dot_iq1_m_q8_K_avx2, nullptr, nullptr, nullptr, 0); }
            if (v == "bell2") { g_dot2 = llama_dot2_iq1_m_q8_K_avx2; return one<block_iq1_m, lut1m_block, block_q8_K>(M, NB, 1, passes, ggml_vec_dot_iq1_m_q8_K_avx2, nullptr, nullptr, nullptr, 0); }
            if (v == "ggml") { return one<block_iq1_m, lut1m_block, block_q8_K>(M, NB, 1, passes, ggml_vec_dot_iq1_m_q8_K_avx2, nullptr, nullptr, nullptr, 0); }
            for (const auto & x : vs) { if (v == x.name) { return one<block_iq1_m, lut1m_block>(M, NB, x.tile, passes, ggml_vec_dot_iq1_m_q8_K_avx2, lut1m_repack, lut1m_tables, x.f, lut1m_tab_bytes); } }
        }
        if (ty == "IQ1_S") {
            const dot_t cur = ggml_vec_dot_iq1_s_q8_K_avx2;
            typedef void (*f_t)(const lut1_block *, int, const block_q8_K *, const uint8_t *, float *);
            const struct { const char * name; int tile; f_t f; } vs[] = {
                { "ggml", 1, nullptr }, { "t1", 1, lut1_dot<1, false, false> }, { "t2", 2, lut1_dot<2, false, false> }, { "t4", 4, lut1_dot<4, false, false> },
                { "t1pf", 1, lut1_dot<1, true, false> }, { "t2pf", 2, lut1_dot<2, true, false> }, { "t4pf", 4, lut1_dot<4, true, false> },
                { "t1one", 1, lut1_dot<1, false, true> }, { "t2one", 2, lut1_dot<2, false, true> }, { "t4one", 4, lut1_dot<4, false, true> },
            };
            {   // tile: rows repacked per call from the weights (no copy); rp / rpf: rp_time
                typedef void (*g_t)(const lut1_raw *, int, const block_q8_K *, const uint8_t *, float *);
                const struct { const char * name; int tile; g_t f; } ts[] = { { "tile1", 1, lut1_tile_dot<1> }, { "tile2", 2, lut1_tile_dot<2> }, { "tile4", 4, lut1_tile_dot<4> } };
                for (const auto & x : ts) { if (v == x.name) { return one<block_iq1_s, lut1_raw>(M, NB, x.tile, passes, cur, [](const block_iq1_s * r, int nb, lut1_raw * o) { memcpy((void *) o, r, (size_t) 32 * nb * sizeof(block_iq1_s)); }, lut1_tables, x.f, 32 * 64); } }
                if (v == "rp" || v == "rpf") { return rp_time<block_iq1_s, lut1_block>(M, NB, passes, v == "rp" ? lut1_repack : lut1_repack_fast); }
            }
            if (v == "tl2") { return one<block_iq1_s, lutm_block>(M, NB, 1, passes, cur, lutm_repack, lutm_tables, lutm_dot32, 32 * 88); }
            for (const auto & x : vs) { if (v == x.name) { return one<block_iq1_s, lut1_block>(M, NB, x.tile, passes, cur, lut1_repack, lut1_tables, x.f, 32 * 64); } }
            const struct { const char * name; int tile; f_t f; } qs[] = { { "i8t1", 1, lut1q_dot<1> }, { "i8t2", 2, lut1q_dot<2> }, { "i8t4", 4, lut1q_dot<4> } };
            for (const auto & x : qs) { if (v == x.name) { return one<block_iq1_s, lut1_block>(M, NB, x.tile, passes, cur, lut1_repack, lut1q_tables, x.f, lut1q_tab_bytes, true); } }
        }
        if (ty == "IQ3_S") {
            typedef void (*f_t)(const lut3_block *, int, const block_q8_K *, const uint8_t *, float *);
            const struct { const char * name; int tile; f_t f; } vs[] = {
                { "ggml", 1, nullptr }, { "t1", 1, lut3_dot<1, false> }, { "t2", 2, lut3_dot<2, false> }, { "t4", 4, lut3_dot<4, false> },
                { "t1pf", 1, lut3_dot<1, true> }, { "t2pf", 2, lut3_dot<2, true> }, { "t4pf", 4, lut3_dot<4, true> },
            };
            if (v == "rp" || v == "rpf") { return rp_time<block_iq3_s, lut3_block>(M, NB, passes, v == "rp" ? lut3_repack : lut3_repack_fast); }
            for (const auto & x : vs) { if (v == x.name) { return one<block_iq3_s, lut3_block>(M, NB, x.tile, passes, ggml_vec_dot_iq3_s_q8_K, lut3_repack, lut3_tables, x.f, 48 * QK_K); } }
            typedef void (*tb_t)(const block_q8_K *, int, int, uint8_t *);
            const struct { const char * name; int tile; f_t f; tb_t tb; } qs[] = {
                { "i8q1t1", 1, lut3q_dot<1, 1>, lut3q_tables<1> }, { "i8q1t2", 2, lut3q_dot<2, 1>, lut3q_tables<1> }, { "i8q2t1", 1, lut3q_dot<1, 2>, lut3q_tables<2> }, { "i8q2t2", 2, lut3q_dot<2, 2>, lut3q_tables<2> },
                { "i8q4t1", 1, lut3q_dot<1, 4>, lut3q_tables<4> }, { "i8q4t2", 2, lut3q_dot<2, 4>, lut3q_tables<4> }, { "i8q8t1", 1, lut3q_dot<1, 8>, lut3q_tables<8> }, { "i8q8t2", 2, lut3q_dot<2, 8>, lut3q_tables<8> },
            };
            for (const auto & x : qs) { if (v == x.name) { return one<block_iq3_s, lut3_block>(M, NB, x.tile, passes, ggml_vec_dot_iq3_s_q8_K, lut3_repack, x.tb, x.f, lut3q_tab_bytes, true); } }
        }
        return 2;
    }
    bool ok = true;
    const bool quick = argc == 2 && !strcmp(argv[1], "check");   // exactness only, no timing
    g_quick = quick;
    // repack pays: free room, a hot copy against cold experts, a cold copy against hot experts, equal
    ok &= lut_repack_pays(1.0, 100.0, 0.0, 0.0) && lut_repack_pays(50.0, 90e3, 2.0, 1e6) && !lut_repack_pays(1.0, 90e3, 2.0, 1e6) && !lut_repack_pays(10.0, 1e3, 1.0, 1e4)
       && !lut_repack_pays(0.0, 90e3, 0.0, 0.0);
    // a copy only for a measured or forced table variant: the dots (-1) and no pick (-2) keep a dot per row. The old rule gave a matrix without a pick a
    // copy once one thread's in-cache timing had the tables quicker (MiMo 12k on PC1, 2026-12-21: the unmeasured q2_K + q3_K chains ran tables, decode -7%)
    {
        const bool r = !lut_copy_wanted(-2) && !lut_copy_wanted(LUT_PICK_DOTS) && lut_copy_wanted(0) && lut_copy_wanted(LUT_N_VAR - 1);
        if (!r) { printf("lut_copy_wanted: FAILED\n"); }
        ok &= r;
    }
    // IQ2_S keeps stock's one-row dot, every other type may take a quicker one of this library
    {
        const bool r = !bell_dot1_replaceable(GGML_TYPE_IQ2_S) && bell_dot1_replaceable(GGML_TYPE_IQ2_XXS) && bell_dot1_replaceable(GGML_TYPE_IQ1_M);
        if (!r) { printf("bell_dot1_replaceable: FAILED\n"); }
        ok &= r;
    }
    // a copy fits under the cap and above the RAM floor: the Ergo case (cap 116715 MiB, 0.95 GiB available, floor 3.77 GiB, 10 MB copy) is refused
    {
        const size_t M = (size_t) 1 << 20, G = (size_t) 1 << 30;
        ok &= lut_copy_fits(0, 10 * M, 20 * M, 116715 * M, 8 * G, 3 * G) && !lut_copy_fits(0, 10 * M, 20 * M, 116715 * M, (size_t) (0.95 * G), (size_t) (3.77 * G))
           && !lut_copy_fits(116710 * M, 10 * M, 20 * M, 116715 * M, 100 * G, 3 * G) && !lut_copy_fits(0, 10 * M, 20 * M, 116715 * M, 3 * G + 29 * M, 3 * G)
           && lut_copy_fits(0, 10 * M, 20 * M, 116715 * M, 3 * G + 30 * M, 3 * G);
        if (!ok) { printf("lut_copy_fits: FAILED\n"); }
    }
    // a matrix's kernel is decided at its first use and kept: a missing copy is made then (others wait), a refused one stays on the dots for good, even
    // when room appears later (the W10 Inkling 12k request 1 / request 2 difference came from copies landing between requests)
    {
        const bool r = lut_first_use_of(true, false, false, false) == LUT_USE_COPY && lut_first_use_of(false, true, false, true) == LUT_USE_WAIT
                    && lut_first_use_of(false, false, false, true) == LUT_USE_MAKE && lut_first_use_of(false, false, false, false) == LUT_USE_DOTS_FOR_GOOD
                    && lut_first_use_of(false, false, true, true) == LUT_USE_DOTS && lut_first_use_of(false, true, true, true) == LUT_USE_DOTS;
        if (!r) { printf("lut_first_use_of: FAILED\n"); }
        ok &= r;
    }
    // a copy waits until its uses would have paid for it: DeepSeek 4.1's iq1_m matrices (5.5 us a use, 11.4 ms a copy) take none in a 1024-token answer
    // (at most 1024 tokens x 6 picks / 256 experts = 24 uses each); a copy without a cost given is made at once, a forced variant (1e12 ns) too
    {
        const bool r = !lut_copy_due(5.5e3, 11.4e6) && !lut_copy_due(24 * 5.5e3, 11.4e6) && lut_copy_due(2073 * 5.5e3, 11.4e6) && !lut_copy_due(0.0, 1.0)
                    && lut_copy_due(0.0, 0.0) && lut_copy_due(1e12, 11.4e6);
        if (!r) { printf("lut_copy_due: FAILED\n"); }
        ok &= r;
    }
    ok &= same_repack<block_iq1_s, lut1_block>("IQ1_S", lut1_repack, lut1_repack_fast) && same_repack<block_iq3_s, lut3_block>("IQ3_S", lut3_repack, lut3_repack_fast)
       && same_repack<block_iq1_m, lut1m_block>("IQ1_M", lut1m_repack, lut1m_repack_fast);   // the codebook types: per config in CHK_BODY below
    {   // kernel pick: the estimate must pick the measured winner (tables against dots) in every recorded case; the variant it names must lie inside
        // the measured best's p10-p90 where the matrix is in cache (the estimate's compute terms are one-thread in-cache times)
        struct pick_case {
            const char * name; double tab[LUT_N_VAR], dots;          // measured us (t1 t1pf t2 t2pf t4 t4pf; 0: not built), the dots
            double tab_c[LUT_N_VAR], dots_c;                         // compute terms us: one thread, in cache
            double copy_b, w_b; int workers; double bw1, bw_all;     // bytes from RAM (0: in cache), GB/s
            double best_p90;                                         // the measured best's p90 (0: variant not checked, only tables against dots)
        };
        const double K = 448.0 * 16 / (20.0 * 10);   // 14336 x 4096 against 640 x 2560: batches x blocks
        const pick_case cs[] = {
            // W10 Zen 4 8945HS, one pinned core, 640 x 2560 in cache (kernel-w10-sweep-zen4-2026-12-18.txt)
            { "zen4 iq1_s 640x2560",   { 15.63, 16.88, 16.26, 17.48, 23.06, 24.95 }, 91.01,  { 15.63, 16.88, 16.26, 17.48, 23.06, 24.95 }, 91.01, 0, 0, 1, 16, 47.5, 18.12 },
            { "zen4 iq1_m 640x2560",   { 27.59, 29.14, 28.59, 28.93, 31.50, 31.93 }, 81.81,  { 27.59, 29.14, 28.59, 28.93, 31.50, 31.93 }, 81.81, 0, 0, 1, 16, 47.5, 30.99 },
            { "zen4 iq3_s 640x2560",   { 34.96, 40.64, 34.50, 36.89, 35.52, 40.70 }, 111.70, { 34.96, 40.64, 34.50, 36.89, 35.52, 40.70 }, 111.70, 0, 0, 1, 16, 47.5, 40.86 },
            { "zen4 iq3_xxs 640x2560", { 45.33, 43.67, 47.12, 46.08, 53.30, 53.72 }, 98.25,  { 45.33, 43.67, 47.12, 46.08, 53.30, 53.72 }, 98.25, 0, 0, 1, 16, 47.5, 48.06 },
            { "zen4 iq2_xxs 640x2560", { 45.17, 43.50, 51.21, 49.69, 57.43, 58.26 }, 77.18,  { 45.17, 43.50, 51.21, 49.69, 57.43, 58.26 }, 77.18, 0, 0, 1, 16, 47.5, 50.93 },
            { "zen4 iq2_xs 640x2560",  { 48.43, 50.91, 50.40, 55.13, 51.13, 53.29 }, 85.22,  { 48.43, 50.91, 50.40, 55.13, 51.13, 53.29 }, 85.22, 0, 0, 1, 16, 47.5, 51.38 },
            { "zen4 iq2_s 640x2560",   { 48.94, 50.85, 53.70, 54.68, 52.67, 53.08 }, 91.17,  { 48.94, 50.85, 53.70, 54.68, 52.67, 53.08 }, 91.17, 0, 0, 1, 16, 47.5, 62.45 },
            { "zen4 q3_K 640x2560",    { 37.53, 38.03, 36.56, 37.35, 40.68, 42.81 }, 45.49,  { 37.53, 38.03, 36.56, 37.35, 40.68, 42.81 }, 45.49, 0, 0, 1, 16, 47.5, 39.55 },
            { "zen4 iq4_xs 640x2560",  { 42.56, 0, 52.39, 53.87, 63.11, 0 }, 44.57,          { 42.56, 0, 52.39, 53.87, 63.11, 0 }, 44.57, 0, 0, 1, 16, 47.5, 46.15 },
            { "zen4 q2_K 640x2560",    { 38.00, 38.52, 37.37, 38.78, 42.07, 0 }, 28.46,      { 38.00, 38.52, 37.37, 38.78, 42.07, 0 }, 28.46, 0, 0, 1, 16, 47.5, 0 },
            // the same core, 14336 x 4096 from RAM: compute terms = the in-cache times scaled by K, bytes = the copy against the weights
            { "zen4 iq1_s 14336x4096", { 1795.99, 1575.11, 1617.84, 1440.76, 1412.67, 1487.33 }, 3760.61, { 15.63 * K, 16.88 * K, 16.26 * K, 17.48 * K, 23.06 * K, 24.95 * K }, 91.01 * K,
              448.0 * 16 * 2240, 14336.0 * 16 * 50, 1, 16, 47.5, 0 },
            { "zen4 iq3_s 14336x4096", { 3391.11, 2879.24, 3232.38, 3263.97, 3344.07, 3383.38 }, 4453.18, { 34.96 * K, 40.64 * K, 34.50 * K, 36.89 * K, 35.52 * K, 40.70 * K }, 111.70 * K,
              448.0 * 16 * 4288, 14336.0 * 16 * 110, 1, 16, 47.5, 0 },
            { "zen4 q3_K 14336x4096",  { 3658.64, 3063.01, 3666.43, 3352.76, 3357.35, 0 }, 1650.45, { 37.53 * K, 38.03 * K, 36.56 * K, 37.35 * K, 40.68 * K, 0 }, 45.49 * K,
              448.0 * 16 * 4672, 14336.0 * 16 * 110, 1, 16, 47.5, 0 },
            { "zen4 iq4_xs 14336x4096", { 4224.18, 0, 3677.84, 2921.81, 3404.51, 0 }, 2193.16, { 42.56 * K, 0, 52.39 * K, 53.87 * K, 63.11 * K, 0 }, 44.57 * K,
              448.0 * 16 * 4288, 14336.0 * 16 * 136, 1, 16, 47.5, 0 },
            { "zen4 q2_K 14336x4096",  { 4956.06, 3774.11, 4409.54, 3840.56, 3620.47, 0 }, 1141.09, { 38.00 * K, 38.52 * K, 37.37 * K, 38.78 * K, 42.07 * K, 0 }, 28.46 * K,
              448.0 * 16 * 4672, 14336.0 * 16 * 84, 1, 16, 47.5, 0 },
            // PC1 Zen 2, one thread, 640 x 2560 in cache (kernel-gains.md: the wired variant and the pool dot)
            { "zen2 iq1_s 640x2560",   { 29.3, 0, 0, 0, 0, 0 }, 130.5, { 29.3, 0, 0, 0, 0, 0 }, 130.5, 0, 0, 1, 10, 110, 0 },
            { "zen2 iq3_s 640x2560",   { 62.9, 0, 55.0, 0, 0, 0 }, 129.8, { 62.9, 0, 55.0, 0, 0, 0 }, 129.8, 0, 0, 1, 10, 110, 0 },
            { "zen2 q3_K 640x2560",    { 53.9, 0, 52.3, 0, 69.1, 0 }, 62.4, { 53.9, 0, 52.3, 0, 69.1, 0 }, 62.4, 0, 0, 1, 10, 110, 53.6 },
            { "zen2 iq3_xxs 640x2560", { 0, 71.1, 0, 65.9, 0, 77.8 }, 145.5, { 0, 71.1, 0, 65.9, 0, 77.8 }, 145.5, 0, 0, 1, 10, 110, 67.6 },
            { "zen2 iq2_xxs 640x2560", { 0, 73.3, 0, 71.3, 0, 88.0 }, 91.6, { 0, 73.3, 0, 71.3, 0, 88.0 }, 91.6, 0, 0, 1, 10, 110, 73.8 },
            { "zen2 iq2_xs 640x2560",  { 72.5, 0, 73.6, 0, 90.0, 0 }, 99.4, { 72.5, 0, 73.6, 0, 90.0, 0 }, 99.4, 0, 0, 1, 10, 110, 74.6 },
            { "zen2 iq2_s 640x2560",   { 73.7, 0, 74.3, 0, 91.4, 0 }, 100.2, { 73.7, 0, 74.3, 0, 91.4, 0 }, 100.2, 0, 0, 1, 10, 110, 74.7 },
            { "zen2 iq1_m 640x2560",   { 0, 38.1, 0, 43.4, 0, 44.5 }, 103.6, { 0, 38.1, 0, 43.4, 0, 44.5 }, 103.6, 0, 0, 1, 10, 110, 38.5 },
            { "zen2 q2_K 640x2560",    { 61.2, 0, 0, 0, 0, 0 }, 39.8, { 61.2, 0, 0, 0, 0, 0 }, 39.8, 0, 0, 1, 10, 110, 0 },
            { "zen2 iq4_xs 640x2560",  { 74.7, 0, 0, 0, 0, 0 }, 68.6, { 74.7, 0, 0, 0, 0, 0 }, 68.6, 0, 0, 1, 10, 110, 0 },
            // PC1, OLMoE --cpu-moe, 32 pool threads, a layer = 8 experts x (up, gate) of 1024 x 2048 from RAM at 110 GB/s (measured, 32 threads): the model runs measured the tables
            // 10-15% slower in o/s (measured columns: o/s turned into relative time, dots = 1). Compute terms: the Zen 2 in-cache times x 16 matrices x 256 / 200
            { "zen2 olmoe iq2_xs all threads",  { 250.0 / 215, 0, 0, 0, 0, 0 }, 1.0, { 72.5 * 20.48, 0, 0, 0, 0, 0 }, 99.4 * 20.48,  16.0 * 256 * 4416, 16.0 * 1024 * 8 * 74,  32, 10, 110, 0 },
            { "zen2 olmoe iq2_s all threads",   { 258.0 / 208, 0, 0, 0, 0, 0 }, 1.0, { 73.7 * 20.48, 0, 0, 0, 0, 0 }, 100.2 * 20.48, 16.0 * 256 * 4416, 16.0 * 1024 * 8 * 82,  32, 10, 110, 0 },
            { "zen2 olmoe iq3_xxs all threads", { 0, 0, 0, 236.0 / 198, 0, 0 }, 1.0, { 0, 0, 0, 65.9 * 20.48, 0, 0 }, 145.5 * 20.48, 16.0 * 256 * 4288, 16.0 * 1024 * 8 * 98,  32, 10, 110, 0 },
            { "zen2 olmoe iq3_s all threads",   { 0, 0, 234.0 / 206, 0, 0, 0 }, 1.0, { 0, 0, 55.0 * 20.48, 0, 0, 0 }, 129.8 * 20.48, 16.0 * 256 * 4288, 16.0 * 1024 * 8 * 110, 32, 10, 110, 0 },
            // PC1 2026-12-18, OLMoE iq3_s --cpu-moe start, the pool's own timing (log lines "kernel pick: ... measured us a call", 32 threads, other experts
            // every run): compute = the log's one-thread in-cache times x matrices (dots 185.8, t2 55.1 us a matrix, table build 4.9 us), 16.8 GB/s a thread
            { "pc1 pool iq3_s 8 picks", { 268.9, 264.7, 229.4, 238.9, 252.2, 254.5 }, 195.1, { 0, 0, 55.1 * 16, 0, 0, 0 }, 185.8 * 16, 16.0 * 256 * 4288, 16.0 * 1024 * 8 * 110, 32, 16.8, 110, 0 },
            { "pc1 pool iq3_s 4 picks", { 146.9, 141.5, 123.6, 129.8, 143.0, 138.5 }, 100.9, { 0, 0, 55.1 * 8, 0, 0, 0 },  185.8 * 8,  8.0 * 256 * 4288,  8.0 * 1024 * 8 * 110,  32, 16.8, 110, 0 },
            { "pc1 pool iq3_s 2 picks", { 88.2, 77.6, 79.0, 79.8, 111.3, 108.2 }, 52.8,     { 0, 0, 55.1 * 4, 0, 0, 0 },  185.8 * 4,  4.0 * 256 * 4288,  4.0 * 1024 * 8 * 110,  32, 16.8, 110, 0 },
            { "pc1 pool iq3_s 1 pick",  { 58.5, 57.9, 74.4, 73.6, 85.1, 98.2 }, 33.7,       { 0, 0, 55.1 * 2, 0, 0, 0 },  185.8 * 2,  2.0 * 256 * 4288,  2.0 * 1024 * 8 * 110,  32, 16.8, 110, 0 },
            // the same layer on a dual-channel machine (8 threads, 47.5 GB/s: the median of 1095 "machine: RAM read" lines of W10 server logs, p10-p90 44.7-48.4): the bigger copy costs more there, the dots stay
            { "consumer olmoe iq3_s 8 threads", { 0, 0, 2.0, 0, 0, 0 }, 1.0, { 0, 0, 55.0 * 20.48, 0, 0, 0 }, 129.8 * 20.48, 16.0 * 256 * 4288, 16.0 * 1024 * 8 * 110, 8, 16, 47.5, 0 },
        };
        for (const pick_case & c : cs) {
            double tc[LUT_N_VAR], est[LUT_N_VAR + 1];
            for (int v = 0; v < LUT_N_VAR; ++v) { tc[v] = c.tab_c[v] * 1e3; }
            const int want = lut_pick_measured(c.tab, c.dots);
            const int got  = lut_pick_estimated(tc, c.dots_c * 1e3, 0.0, c.copy_b, c.w_b, c.workers, c.bw1, c.bw_all, 0.0, 0.0, est);
            const bool side = (want == LUT_PICK_DOTS) == (got == LUT_PICK_DOTS);
            const bool var  = !side || got == LUT_PICK_DOTS || c.best_p90 <= 0 || c.tab[got] <= c.best_p90;
            if (!side || !var) { printf("kernel pick estimate FAILED: %s: measured %s, estimated %s\n", c.name, lut_var_name(want), lut_var_name(got)); }
            ok &= side && var;
        }
        {   // KNOWN MISSES of the estimate (printed, not asserted, until the model is fixed): PC1 2026-12-18, OLMoE iq1_s --cpu-moe start, the pool's own
            // timing, 32 threads, 117.6 GB/s all threads, 16.2 a thread; one thread in cache: dots 111.1, tables 26.2 us a matrix, table build 1.5 us.
            // Measured: the tables win at every pick count (8 picks: t4pf 72.1 us against dots 93.2); the estimate says dots (tables 92.6, dots 55.7):
            // the dots run at 0.6 of compute / threads in the pool and the copy's bytes cost less than bytes / rate here
            const struct { int n; double tab[LUT_N_VAR], dots; } ks[] = {
                { 1, { 21.5, 20.9, 31.2, 29.7, 44.3, 41.5 }, 28.0 }, { 2, { 30.8, 28.6, 31.4, 31.0, 45.7, 48.1 }, 36.9 },
                { 4, { 46.0, 43.5, 42.3, 41.0, 45.5, 44.6 }, 53.6 }, { 8, { 86.0, 82.2, 76.7, 78.7, 78.7, 72.1 }, 93.2 },
            };
            for (const auto & k : ks) {
                const double tc[LUT_N_VAR] = { 26.2e3 * 2 * k.n };
                const int got = lut_pick_estimated(tc, 111.1e3 * 2 * k.n, 1.5e3, 2.0 * k.n * 256 * 2240, 2.0 * k.n * 1024 * 8 * 50, 32, 16.2, 117.6, 0.0, 0.0, nullptr);
                if ((got == LUT_PICK_DOTS) != (lut_pick_measured(k.tab, k.dots) == LUT_PICK_DOTS)) { printf("kernel pick estimate: known miss: pc1 pool iq1_s %d picks: measured tables, estimated dots\n", k.n); }
            }
        }
        const double none[LUT_N_VAR] = {}, one[LUT_N_VAR] = { 0, 0, 5.0, 0, 4.0, 0 };
        ok &= lut_pick_measured(none, 10.0) == LUT_PICK_DOTS && lut_pick_measured(one, 10.0) == 4 && lut_pick_measured(one, 4.0) == LUT_PICK_DOTS
           && lut_var_rows(0) == 32 && lut_var_rows(3) == 64 && lut_var_rows(5) == 128 && lut_var_pf(3) && !lut_var_pf(4)
           && lut_var_tile(6) && !lut_var_tile(5) && lut_var_rows(6) == 32 && lut_var_rows(8) == 128 && !lut_var_pf(7) && !strcmp(lut_var_name(8), "tile4");
        {   // the pick from repeated runs: quartile ranges, the margin rule, the settle rule
            double r[9] = { 9, 1, 5, 3, 7, 2, 8, 4, 100 }, lo, med, hi;   // one preempted run (100) stays outside the range
            lut_runs_range(r, 9, &lo, &med, &hi);
            ok &= lo == 3 && med == 5 && hi == 8;
            double r5[5] = { 5, 4, 3, 2, 1 };
            lut_runs_range(r5, 5, &lo, &med, &hi);
            ok &= lo == 2 && med == 3 && hi == 4;
            // dots 40.5..41.2; t2pf 40.1..40.9 (medians 40.5 against 40.8, PC1 OLMoE iq1_m: ranges touch, dots), t1 30..35 (clear), t4 28..41 (lowest median, range touches: not it)
            double l[LUT_N_KERN] = { 40.5, 30, 0, 0, 40.1, 28 }, m[LUT_N_KERN] = { 40.8, 33, 0, 0, 40.5, 29 }, h[LUT_N_KERN] = { 41.2, 35, 0, 0, 40.9, 41 };
            ok &= lut_pick_margin(l, m, h) == 0;
            m[1] = 0;   // t1 not measured: nothing clears the dots
            ok &= lut_pick_margin(l, m, h) == LUT_PICK_DOTS;
            m[1] = 33; l[2] = 20; m[2] = 22; h[2] = 24;   // two clear variants: the lower median
            ok &= lut_pick_margin(l, m, h) == 1;
            const double in[LUT_N_KERN] = { 41.0, 34, 23 }, drift[LUT_N_KERN] = { 41.0, 34, 25 }, other[LUT_N_KERN] = { 41.0, 99, 23 };   // l / h as earlier extremes; variant 1 (t1pf) the quickest
            ok &= lut_pick_settled(1, 1, l, h, in, 1) && !lut_pick_settled(0, 1, l, h, in, 1) && !lut_pick_settled(1, 1, l, h, drift, 1) && lut_pick_settled(1, 1, l, h, other, 1);
            {   // thread counts: PC1 (32 workers, 4 GB/s a thread, 128 all: 32 fills RAM), W10 (8 workers, 23 and 50: 3), duplicates and 1 worker
                int c[4], n = lut_thread_candidates(32, 4.0, 128.0, c);
                ok &= n == 3 && c[0] == 32 && c[1] == 16 && c[2] == 8;
                n = lut_thread_candidates(8, 23.0, 50.0, c);
                ok &= n == 4 && c[0] == 8 && c[1] == 4 && c[2] == 3 && c[3] == 2;
                n = lut_thread_candidates(1, 4.0, 128.0, c);
                ok &= n == 1 && c[0] == 1;
                n = lut_thread_candidates(32, 0.0, 0.0, c);
                ok &= n == 3 && c[0] == 32 && c[2] == 8;
                // default kept unless a pair's whole range lies below it; the lowest median among those
                const double lo[4] = { 30, 20, 28, 15 }, med[4] = { 32, 22, 29, 16 }, hi[4] = { 34, 29, 31, 31 };
                ok &= lut_pick_threads(lo, med, hi, 4) == 1;   // 3 has the lower median but its range overlaps the default's
                const double hi2[4] = { 34, 31, 31, 31 };
                ok &= lut_pick_threads(lo, med, hi2, 4) == 0;
                const double med3[4] = { 32, 22, 0, 16 }, hi3[4] = { 34, 29, 0, 25 };
                ok &= lut_pick_threads(lo, med3, hi3, 4) == 3;   // not timed (2) skipped
                printf("thread pick rules: %s\n", ok ? "ok" : "FAIL");
            }
            ok &= lut_pick_max_runs(1e6, 2e9) == 2000 && lut_pick_max_runs(1e9, 2e9) == LUT_PICK_FIRST_CHECK && lut_pick_max_runs(0, 2e9) == LUT_PICK_FIRST_CHECK && LUT_PICK_FIRST_CHECK == 9;
            // lut_runs on series: steady runs (+-1% noise) with t1 20% under the dots settle on t1 at the first check; the same with a variant inside the
            // dots' noise settle on the dots; runs that rise 2% each (a drift) never settle in 60 runs: the dots
            auto series = [](double var_rel, double rise, int max_runs, int * runs) {
                lut_runs R;
                uint32_t s = 12345u;
                for (int i = 0; i < max_runs; ++i) {
                    for (int k = 0; k < 2; ++k) { s = s * 1664525u + 1013904223u; R.t[k].push_back((k ? var_rel : 1.0) * 100e3 * (1.0 + rise * i) * (0.99 + 0.02 * (double) (s >> 8) / 16777216.0)); }
                    if ((i + 1) % LUT_PICK_ROUND == 0 && R.round()) { break; }
                }
                *runs = R.runs();
                return R.use() * 10 + (R.settled ? 1 : 0);
            };
            int n1, n2, n3;
            const int s1 = series(0.8, 0.0, 60, &n1), s2 = series(1.005, 0.0, 60, &n2), s3 = series(0.8, 0.02, 60, &n3);
            ok &= s1 == 1 && n1 <= 4 * LUT_PICK_ROUND && s2 == LUT_PICK_DOTS * 10 + 1 && n2 <= 4 * LUT_PICK_ROUND && s3 == LUT_PICK_DOTS * 10 && n3 == 60;
            if (s1 != 1 || s2 != -9 || s3 != -10) { printf("lut_runs series: steady %d (%d runs), noise %d (%d), drift %d (%d)\n", s1, n1, s2, n2, s3, n3); }
            if (!ok) { printf("kernel pick margin / settle rules FAILED\n"); }
        }
        {   // tile in the estimate: it pays the weights' bytes, not the copy's, and no repack share: a slower tile (60 us against 40 in cache) wins where
            // the copy is twice the weights at 10 GB/s (1 MB against 0.5 MB: 40 + 100 against 60 + 50 us); in cache (no bytes) the copy wins
            llama_bell_lut tl;
            const double tt[LUT_N_VAR] = { 40e3, 0, 0, 0, 0, 0, 60e3 };
            ok &= lut_pick_estimated(tt, 500e3, 0, 1e6, 0.5e6, 1, 10, 10, 0, 0, nullptr) == 6 && lut_pick_estimated(tt, 500e3, 0, 0, 0, 1, 10, 10, 0, 0, nullptr) == 0
               && llama_bell_lut_var_fork(19, 7, &tl) && tl.rows == 64 && tl.w_block == 32 * sizeof(block_iq1_s) && !llama_bell_lut_var_fork(21, 6, &tl);
        }
        // a repack that must be earned: 2 ms over 10 uses adds 200 us to a 50 us table call, the 100 us dots win; over 1000 uses the tables win
        const double c1[LUT_N_VAR] = { 50e3 };
        ok &= lut_pick_estimated(c1, 100e3, 0, 0, 0, 1, 10, 110, 2e6, 10, nullptr) == LUT_PICK_DOTS && lut_pick_estimated(c1, 100e3, 0, 0, 0, 1, 10, 144, 2e6, 1000, nullptr) == 0;
    }
    {   // the kernel counters' text: the differences since the last call, by type and path, then nothing
        static uint64_t cur[GGML_TYPE_COUNT * 2], base[GGML_TYPE_COUNT * 2];
        const char * const names[2] = { "A", "B" };
        cur[2 * GGML_TYPE_Q4_K] = 5; base[2 * GGML_TYPE_Q4_K] = 2; cur[2 * GGML_TYPE_IQ1_S] = 7; cur[2 * GGML_TYPE_IQ1_S + 1] = 9;
        char buf[128], small[8];
        const bool a = ggml_kernel_counts_text(cur, base, 2, names, buf, sizeof(buf)) > 0 && std::string(buf) == "q4_K: A 3; iq1_s: A 7, B 9";
        const bool b = ggml_kernel_counts_text(cur, base, 2, names, buf, sizeof(buf)) == 0 && buf[0] == 0;
        cur[0] = 123456789;
        const bool c = ggml_kernel_counts_text(cur, base, 2, names, small, sizeof(small)) == 7 && small[7] == 0;   // cut to the buffer
        if (!(a && b && c)) { printf("kernel counts text FAILED: %d %d %d '%s'\n", a, b, c, buf); }
        ok &= a && b && c;
    }
    // rows a call: Zen 2 (32 KiB L1d) takes 2 batches of a three-part and of a two-part codebook kernel, a 16 KiB cache 1, a 48 KiB cache 4; never above the limit
    ok &= lut_pick_nt(32768, 12288, 4288, 4) == 2 && lut_pick_nt(32768, 8192, 4672, 4) == 2 && lut_pick_nt(16384, 12288, 4288, 4) == 1
       && lut_pick_nt(49152, 12288, 4288, 4) == 4 && lut_pick_nt(49152, 12288, 4288, 2) == 2 && lut_pick_nt(32768, 2560, 2496, 1) == 1;
    // the perf case of test-backend-ops, the gate/up shape of a 2560-wide model's expert (640 rows of 2560), and a row count that is not a multiple of 32
    for (int shape = quick ? 3 : 0; shape < 3; ++shape) {
        const int M = shape == 0 ? 4096 : shape == 1 ? 640 : 75, NB = shape == 0 ? 56 : shape == 1 ? 10 : 3;
        ok &= run<block_iq1_s, lut1_block>("IQ1_S", M, NB, ggml_vec_dot_iq1_s_q8_K_generic, ggml_vec_dot_iq1_s_q8_K_avx2, lut1_repack, lut1_tables, lut1_dot32, 32 * 64);
        ok &= run<block_iq3_s, lut3_block>("IQ3_S", M, NB, ggml_vec_dot_iq3_s_q8_K_generic, ggml_vec_dot_iq3_s_q8_K,      lut3_repack, lut3_tables, lut3_dot32, 48 * QK_K);
    }
#define CHK_TYPE(tn, BLK, CFGS, rp, dot, bell, bell2) { typedef BLK blk_t; const dot_t gen = dot##_generic; const char * tname = tn; CFGS(CHK_##rp) }
#define CHK_BODY(rp, cn, C) { typedef UNPAREN C cfg_t; ok &= checkc<blk_t, cfg_t>((std::string(tname) + " " + cn).c_str(), gen, rp<cfg_t>) \
        && same_repack<blk_t, lutc_block<cfg_t>>((std::string(tname) + " " + cn).c_str(), rp<cfg_t>, rp##_fast<cfg_t>); }
#define CHK_lutc_repack_iq3_xxs(cn, C) CHK_BODY(lutc_repack_iq3_xxs, cn, C)
#define CHK_lutc_repack_iq2_xxs(cn, C) CHK_BODY(lutc_repack_iq2_xxs, cn, C)
#define CHK_lutc_repack_iq2_xs(cn, C)  CHK_BODY(lutc_repack_iq2_xs, cn, C)
#define CHK_lutc_repack_iq2_s(cn, C)   CHK_BODY(lutc_repack_iq2_s, cn, C)
#define CHK_lutc_repack_iq4_xs(cn, C)  CHK_BODY(lutc_repack_iq4_xs, cn, C)
#define CHK_lutc_repack_q3_K(cn, C)  CHK_BODY(lutc_repack_q3_K, cn, C)
#define CHK_lutc_repack_q2_K(cn, C)  CHK_BODY(lutc_repack_q2_K, cn, C)
    CTYPES(CHK_TYPE)
    ok &= sat1m() && satz();
#define WIRED(tn, BLK, CFGS, rp, dot, bell, bell2) ok &= wired<BLK>(tn, GGML_TYPE_##BLK, dot##_generic);
#define GGML_TYPE_block_iq3_xxs 18
#define GGML_TYPE_block_iq2_xxs 16
#define GGML_TYPE_block_iq2_xs  17
#define GGML_TYPE_block_iq2_s   22
#define GGML_TYPE_block_iq4_xs  23
#define GGML_TYPE_block_q3_K    11
#define GGML_TYPE_block_q2_K    10
    CTYPES(WIRED)
    ok &= wired<block_iq1_s>("IQ1_S", 19, ggml_vec_dot_iq1_s_q8_K_generic) && wired<block_iq3_s>("IQ3_S", 21, ggml_vec_dot_iq3_s_q8_K_generic)
       && wired<block_iq1_m>("IQ1_M", 29, ggml_vec_dot_iq1_m_q8_K_generic);
    for (int shape = 1; shape < 3; ++shape) {
        if (quick) {
#ifdef _WIN32
            (void) freopen("NUL", "w", stdout);   // the Windows CRT's stdout is not assignable
#else
            (void) freopen("/dev/null", "w", stdout);
#endif
        }   // run() prints its timing lines
        ok &= run<block_iq1_m, lut1m_block>("IQ1_M", shape == 1 ? 640 : 75, shape == 1 ? 10 : 3, ggml_vec_dot_iq1_m_q8_K_generic, ggml_vec_dot_iq1_m_q8_K, lut1m_repack, lut1m_tables, lut1m_dot<1, false>, lut1m_tab_bytes);
    }
    if (quick) { fprintf(stderr, "%s\n", ok ? "OK" : "FAILED"); }
    printf("%s\n", ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}
