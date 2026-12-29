// fork: src/llama-iq4-avx512-fork.h, the AVX-512 VNNI IQ4_XS x Q8_K dot against the AVX2 form (bit for bit), one row and two rows.
// Standalone (needs a CPU with AVX-512 F, BW, VNNI: none among the Linux test machines; the 8 GB laptop's 8945HS has them):
//   clang++ -std=c++17 -O2 -mavx512f -mavx512bw -mavx512vl -mavx512vnni -mavx2 -mfma -mf16c -Isrc -Iggml/include -Iggml/src tests/test-iq4-avx512-fork.cpp
//   "bench": ns a row of both forms, rows in cache and rows streamed from RAM
#include "../src/llama-iq4-avx512-fork.h"

#include <cpuid.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
int main(int argc, char ** argv) {
    unsigned ca = 0, cb = 0, cc = 0, cd = 0;   // cpuid itself: clang's Windows link has no __cpu_model for __builtin_cpu_supports
    if (!__get_cpuid_count(7, 0, &ca, &cb, &cc, &cd) || !((cb >> 16) & 1) || !((cb >> 30) & 1) || !((cc >> 11) & 1)) {   // AVX-512 F, BW, VNNI
        printf("test-iq4-avx512-fork: skipped, this CPU has no AVX-512 VNNI\n");
        return 0;
    }
    std::mt19937 rng(7);
    const int n = 2048, nb = n / QK_K;
    const size_t n_rows = argc > 1 && !strcmp(argv[1], "bench") ? 200000 : 512;   // bench: 218 MB of rows, beyond the caches
    std::vector<block_iq4_xs> w(n_rows * nb);
    std::vector<block_q8_K> y(nb);
    for (auto & b : w) {   // every bit pattern is a valid block: random scales, nibbles and fp16 d (finite)
        for (size_t k = 0; k < sizeof(b); ++k) { ((uint8_t *) &b)[k] = (uint8_t) rng(); }
        b.d = (ggml_half) (0x3000 + (rng() & 0x0FFF));
    }
    for (auto & b : y) {
        for (int k = 0; k < QK_K; ++k) { b.qs[k] = (int8_t) (rng() % 256 - 128); }   // -128 included: the psignb case
        b.d = 0.01f * (float) (1 + rng() % 100);
    }
    y[0].qs[3] = -128; y[1].qs[40] = -128;
    int bad = 0;
    for (size_t r = 0; r + 1 < 512; r += 2) {
        float a0, a1, b0, b1, c0, c1;
        llama_dot_iq4_xs_q8_K_avx2(n, &a0, 0, &w[r * nb], 0, y.data(), 0, 1);
        llama_dot_iq4_xs_q8_K_avx2(n, &a1, 0, &w[(r + 1) * nb], 0, y.data(), 0, 1);
        llama_dot_iq4_xs_q8_K_avx512(n, &b0, 0, &w[r * nb], 0, y.data(), 0, 1);
        llama_dot_iq4_xs_q8_K_avx512(n, &b1, 0, &w[(r + 1) * nb], 0, y.data(), 0, 1);
        llama_dot2_iq4_xs_q8_K_avx512(n, &c0, &c1, &w[r * nb], &w[(r + 1) * nb], y.data());
        if (memcmp(&a0, &b0, 4) || memcmp(&a1, &b1, 4) || memcmp(&a0, &c0, 4) || memcmp(&a1, &c1, 4)) {
            if (bad++ < 4) { printf("row %zu: avx2 %a %a, avx512 %a %a, pair %a %a\n", r, a0, a1, b0, b1, c0, c1); }
        }
    }
    printf("test-iq4-avx512-fork: %s (512 rows of %d, one row and pairs against the AVX2 form)\n", bad ? "FAIL" : "ok", n);
    if (n_rows > 512) {
        auto ns = [&](int form, size_t rows) {
            double best = 1e30; float s = 0, t = 0;
            for (int round = 0; round < 5; ++round) {
                const auto t0 = std::chrono::steady_clock::now();
                for (size_t r = 0; r + 1 < rows; r += 2) {
                    if (form == 0)      { llama_dot_iq4_xs_q8_K_avx2(n, &s, 0, &w[r * nb], 0, y.data(), 0, 1); llama_dot_iq4_xs_q8_K_avx2(n, &t, 0, &w[(r + 1) * nb], 0, y.data(), 0, 1); }
                    else if (form == 1) { llama_dot_iq4_xs_q8_K_avx512(n, &s, 0, &w[r * nb], 0, y.data(), 0, 1); llama_dot_iq4_xs_q8_K_avx512(n, &t, 0, &w[(r + 1) * nb], 0, y.data(), 0, 1); }
                    else                { llama_dot2_iq4_xs_q8_K_avx512(n, &s, &t, &w[r * nb], &w[(r + 1) * nb], y.data()); }
                }
                best = std::min(best, std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / (double) rows);
            }
            return best;
        };
        printf("ns a row, rows of %d: in cache (64 rows) AVX2 %.1f, AVX-512 %.1f, AVX-512 pairs %.1f; streamed from RAM (%zu rows) AVX2 %.1f, AVX-512 %.1f, AVX-512 pairs %.1f\n",
               n, ns(0, 64), ns(1, 64), ns(2, 64), n_rows, ns(0, n_rows), ns(1, n_rows), ns(2, n_rows));
    }
    return bad ? 1 : 0;
}
#else
int main() { printf("test-iq4-avx512-fork: skipped, built without AVX-512 VNNI\n"); return 0; }
#endif
