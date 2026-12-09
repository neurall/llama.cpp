// fork: TBQ3_0 (ggml/src/ggml-tbq-fork.h): round trip error on Gaussian and Student-t(6) data against a uniform 3-bit grid at the same bits,
// the cell thresholds against a search over all levels, zero and constant blocks, the int8 levels against the float ones.
#include "../ggml/src/ggml-tbq-fork.h"

#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static double mse_tbq3(const std::vector<float> & x) {
    double e = 0.0;
    for (size_t b = 0; b < x.size(); b += QK_TBQ3) {
        uint8_t qs[8], qh[4]; float y[QK_TBQ3];
        const float d = tbq3_quantize_block(&x[b], qs, qh);
        tbq3_dequantize_block(d, qs, qh, y);
        for (int j = 0; j < QK_TBQ3; ++j) { e += (x[b+j] - y[j])*(x[b+j] - y[j]); }
    }
    return e / x.size();
}

static double mse_uniform3(const std::vector<float> & x) {   // 8 levels at (i + 0.5) * amax / 4, i = -4 .. 3: the plain grid at the same 3 bits + scale
    double e = 0.0;
    for (size_t b = 0; b < x.size(); b += QK_TBQ3) {
        float a = 0.0f;
        for (int j = 0; j < QK_TBQ3; ++j) { a = std::max(a, std::fabs(x[b+j])); }
        const float d = a / 4.0f;
        for (int j = 0; j < QK_TBQ3; ++j) {
            const float i = d > 0 ? std::fmin(std::fmax(std::round(x[b+j]/d - 0.5f), -4.0f), 3.0f) : 0.0f;
            const float y = (i + 0.5f) * d;
            e += (x[b+j] - y)*(x[b+j] - y);
        }
    }
    return e / x.size();
}

int main() {
    std::mt19937 rng(1);
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::student_t_distribution<float> t(6.0f);
    const size_t n = 32*20000;
    std::vector<float> xg(n), xt(n);
    for (size_t i = 0; i < n; ++i) { xg[i] = g(rng); xt[i] = t(rng) / std::sqrt(6.0f/4.0f); }

    // the cell of a value is the level nearest to it
    for (int k = -3000; k <= 3000; ++k) {
        const float x = k * 0.001f;
        int best = 0;
        for (int i = 1; i < 8; ++i) { if (std::fabs(x - tbq3_level(i)) < std::fabs(x - tbq3_level(best))) { best = i; } }
        const int c = tbq3_cell(x);
        CHECK(std::fabs(std::fabs(x - tbq3_level(c)) - std::fabs(x - tbq3_level(best))) < 1e-6f, "cell of %f: %d, nearest %d", x, c, best);
    }

    const double eg = mse_tbq3(xg), ug = mse_uniform3(xg), et = mse_tbq3(xt), ut = mse_uniform3(xt);
    printf("Gaussian: TBQ3 MSE %.4f, uniform 3-bit %.4f; Student-t(6): TBQ3 %.4f, uniform %.4f\n", eg, ug, et, ut);
    CHECK(eg < 0.028 && eg < ug, "Gaussian MSE %.4f (uniform %.4f)", eg, ug);   // the probe measured 0.0258
    CHECK(et < 0.041 && et < ut, "Student-t MSE %.4f (uniform %.4f)", et, ut);   // 0.0381

    // zero and constant blocks
    {
        float z[QK_TBQ3] = {}, y[QK_TBQ3]; uint8_t qs[8], qh[4];
        const float d = tbq3_quantize_block(z, qs, qh); tbq3_dequantize_block(d, qs, qh, y);
        for (int j = 0; j < QK_TBQ3; ++j) { CHECK(y[j] == 0.0f, "zero block -> %f", y[j]); }
        float c[QK_TBQ3]; for (float & v : c) { v = 0.5f; }
        const float dc = tbq3_quantize_block(c, qs, qh); tbq3_dequantize_block(dc, qs, qh, y);
        for (int j = 0; j < QK_TBQ3; ++j) { CHECK(std::fabs(y[j] - 0.5f) < 0.5f*0.25f, "constant block 0.5 -> %f", y[j]); }
    }

    // the int8 levels for int8 Q·K: within 0.5 % of the float levels
    const int l8[8] = TBQ3_LEVELS_I8;
    for (int i = 0; i < 8; ++i) {
        CHECK(std::fabs(l8[i]*TBQ3_I8_UNIT - tbq3_level(i)) <= 0.005f*std::fabs(tbq3_level(i)), "int8 level %d: %f vs %f", i, l8[i]*TBQ3_I8_UNIT, tbq3_level(i));
    }

    printf(fails ? "test-tbq-fork: %d FAILED\n" : "test-tbq-fork: all passed\n", fails);
    return fails ? 1 : 0;
}
