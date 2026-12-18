// Lookup-table matvec for IQ1_S and IQ3_S x Q8_K on AVX2 against ggml's dot products: exactness and timing.
// The kernels and their description: ggml/src/ggml-cpu/lut-matvec-fork.h.
//
// Build and run (CPU build of this tree in build-cpu):
//   g++ -std=c++17 -O3 -march=native -fopenmp -I ggml/include -I ggml/src tests/test-lut-matvec-fork.cpp -o /tmp/test-lut-matvec-fork \
//       -L build-cpu/bin -Wl,--no-as-needed -lggml -lggml-cpu -lggml-base -Wl,-rpath,$PWD/build-cpu/bin && /tmp/test-lut-matvec-fork
#include "ggml-cpu/lut-matvec-fork.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern "C" void ggml_cpu_init(void);
extern "C" void ggml_vec_dot_iq1_s_q8_K_avx2(int, float *, size_t, const void *, size_t, const void *, size_t, int);      // the form the tuner picks on Zen 2
extern "C" void ggml_vec_dot_iq1_s_q8_K_generic(int, float *, size_t, const void *, size_t, const void *, size_t, int);
extern "C" void ggml_vec_dot_iq3_s_q8_K(int, float *, size_t, const void *, size_t, const void *, size_t, int);
extern "C" void ggml_vec_dot_iq3_s_q8_K_generic(int, float *, size_t, const void *, size_t, const void *, size_t, int);

// ================= test and timing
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

// B: ggml block, L: repacked block; tab_bytes per 256 weights
template <typename B, typename L>
static bool run(const char * name, int M, int NB, dot_t ref_dot, dot_t cur_dot, void (*repack)(const B *, int, L *), void (*tables)(const block_q8_K *, int, int, uint8_t *),
                void (*dot32)(const L *, int, const block_q8_K *, const uint8_t *, float *), size_t tab_bytes) {
    const int N = NB * QK_K;
    std::vector<B> X((size_t) M * NB);
    std::vector<block_q8_K> Y(NB);
    for (size_t i = 0; i < X.size() * sizeof(B); ++i) { ((uint8_t *) X.data())[i] = (uint8_t) xs(); }
    for (auto & b : X) { b.d = _cvtss_sh(0.01f + 1e-4f * (float) (xs() % 1000), 0); }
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
    for (int pass = 1; pass <= 2; ++pass) {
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

int main() {
    ggml_cpu_init();
    bool ok = true;
    // repack pays: free room, a hot copy against cold experts, a cold copy against hot experts, equal
    ok &= lut_repack_pays(1.0, 100.0, 0.0, 0.0) && lut_repack_pays(50.0, 90e3, 2.0, 1e6) && !lut_repack_pays(1.0, 90e3, 2.0, 1e6) && !lut_repack_pays(10.0, 1e3, 1.0, 1e4)
       && !lut_repack_pays(0.0, 90e3, 0.0, 0.0);
    // the perf case of test-backend-ops, the gate/up shape of a 2560-wide model's expert (640 rows of 2560), and a row count that is not a multiple of 32
    for (int shape = 0; shape < 3; ++shape) {
        const int M = shape == 0 ? 4096 : shape == 1 ? 640 : 75, NB = shape == 0 ? 56 : shape == 1 ? 10 : 3;
        ok &= run<block_iq1_s, lut1_block>("IQ1_S", M, NB, ggml_vec_dot_iq1_s_q8_K_generic, ggml_vec_dot_iq1_s_q8_K_avx2, lut1_repack, lut1_tables, lut1_dot32, 32 * 64);
        ok &= run<block_iq3_s, lut3_block>("IQ3_S", M, NB, ggml_vec_dot_iq3_s_q8_K_generic, ggml_vec_dot_iq3_s_q8_K,      lut3_repack, lut3_tables, lut3_dot32, 48 * QK_K);
    }
    printf("%s\n", ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}
