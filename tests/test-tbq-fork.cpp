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
        uint8_t qs[QK_TBQ3/4], qh[QK_TBQ3/8]; float y[QK_TBQ3];
        const float d = tbq3_quantize_block(&x[b], qs, qh);
        tbq3_dequantize_block(d, qs, qh, y);
        for (int j = 0; j < QK_TBQ3; ++j) { e += (x[b+j] - y[j])*(x[b+j] - y[j]); }
    }
    return e / x.size();
}

// the same scan and cells with one scale per n values (n = 32: the old block): the MSE the 64-value block gives up against it
static double mse_scale_per(const std::vector<float> & x, const int n) {
    double e = 0.0;
    for (size_t b = 0; b < x.size(); b += n) {
        float ss = 0.0f;
        for (int j = 0; j < n; ++j) { ss += x[b+j]*x[b+j]; }
        const float rms = std::sqrt(ss / n);
        double best = INFINITY;
        for (int s = 0; s < 13; ++s) {
            const float d = rms * (0.70f + 0.05f*s);
            double es = 0.0;
            for (int j = 0; j < n; ++j) { const float r = x[b+j] - d*tbq3_level(tbq3_cell(x[b+j]/d)); es += r*r; }
            best = std::min(best, es);
        }
        e += best;
    }
    return e / x.size();
}

// inner-product error of one scale per n values (the same scan and cells) on Gaussian rows of 128 against random queries: sqrt(E (q.x - q.y)^2 / E (q.x)^2)
static double ip_err_scale_per(const int n, const int nrows) {
    std::mt19937 rng(2);
    std::normal_distribution<float> g(0.0f, 1.0f);
    const int D = 128;
    double sxx = 0.0, sdd = 0.0;
    std::vector<float> x(D), q(D);
    for (int r = 0; r < nrows; ++r) {
        for (float & v : x) { v = g(rng); }
        for (float & v : q) { v = g(rng); }
        double ix = 0.0, iy = 0.0;
        for (int b = 0; b < D; b += n) {
            float ss = 0.0f;
            for (int j = 0; j < n; ++j) { ss += x[b+j]*x[b+j]; }
            const float rms = std::sqrt(ss / n);
            float best_d = 0.0f; double best = INFINITY;
            for (int s = 0; s < 13; ++s) {
                const float d = rms * (0.70f + 0.05f*s);
                double es = 0.0;
                for (int j = 0; j < n; ++j) { const float e = x[b+j] - d*tbq3_level(tbq3_cell(x[b+j]/d)); es += e*e; }
                if (es < best) { best = es; best_d = d; }
            }
            for (int j = 0; j < n; ++j) { ix += q[b+j]*x[b+j]; iy += q[b+j]*best_d*tbq3_level(tbq3_cell(x[b+j]/best_d)); }
        }
        sxx += ix*ix; sdd += (ix - iy)*(ix - iy);
    }
    return std::sqrt(sdd / sxx);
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
    const size_t n = 128*10000;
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
    CHECK(eg >= 0.0255 && eg < 0.032 && eg < ug, "Gaussian MSE %.4f (uniform %.4f)", eg, ug);   // per 32: 0.0258, per 64: 0.0294, per 128: 0.031
    CHECK(et < 0.055 && et < ut, "Student-t MSE %.4f (uniform %.4f)", et, ut);   // per 32: 0.0381, per 64: 0.0468, per 128: 0.0523

    // the block rule equals the reference scan with one scale per QK_TBQ3 values (f32 scale here, no f16 rounding); per 64 against the old per 32:
    // MSE +14 % (0.0258 -> 0.0294, measured 2026-12-09), the price of 3.25 bits instead of 3.5
    const double e32 = mse_scale_per(xg, 32), e64 = mse_scale_per(xg, 64), eq = mse_scale_per(xg, QK_TBQ3);
    printf("Gaussian: scale per 32 MSE %.5f, per 64 %.5f (%+.1f %%), block %d %.5f\n", e32, e64, 100.0*(e64/e32 - 1.0), QK_TBQ3, eg);
    CHECK(e64 < 1.16*e32, "scale per 64 MSE %.5f vs per 32 %.5f", e64, e32);
    // what attention sees: the inner-product error grows by about half the MSE's ratio (sqrt), within 7 %
    const double ip32 = ip_err_scale_per(32, 20000), ip64 = ip_err_scale_per(64, 20000);
    printf("Gaussian: inner-product error scale per 32 %.4f, per 64 %.4f (%+.1f %%)\n", ip32, ip64, 100.0*(ip64/ip32 - 1.0));
    CHECK(ip64 < 1.07*ip32, "scale per 64 inner-product error %.4f vs per 32 %.4f", ip64, ip32);
    CHECK(TBQ3_NORM_FIX || std::fabs(eg - eq) < 1e-3, "block MSE %.5f vs reference per %d %.5f", eg, QK_TBQ3, eq);

    // the scale rules on Gaussian rows of 128 against random queries: inner-product slope (bias) and error, least squares vs norm kept (TBQ3_NORM_FIX)
    {
        const int D = 128, N = 4000;
        double sxx = 0.0, sxy[2] = {}, sdd[2] = {}, se[2] = {};
        std::vector<float> x(D), q(D), y(D);
        for (int n = 0; n < N; ++n) {
            for (float & v : x) { v = g(rng); }
            for (float & v : q) { v = g(rng); }
            double ix = 0.0;
            for (int j = 0; j < D; ++j) { ix += q[j]*x[j]; }
            sxx += ix*ix;
            for (int r = 0; r < 2; ++r) {
                for (int b = 0; b < D; b += QK_TBQ3) {
                    uint8_t qs[QK_TBQ3/4], qh[QK_TBQ3/8];
                    float d = tbq3_quantize_block(&x[b], qs, qh);
                    d = r ? tbq3_norm_scale(&x[b], qs, qh) : d;   // the indices are the same for both rules
                    tbq3_dequantize_block(d, qs, qh, &y[b]);
                }
                double iy = 0.0;
                for (int j = 0; j < D; ++j) { iy += q[j]*y[j]; se[r] += (x[j] - y[j])*(x[j] - y[j]); }
                sxy[r] += ix*iy; sdd[r] += (ix - iy)*(ix - iy);
            }
        }
        const double sl0 = sxy[0]/sxx - 1.0, sl1 = sxy[1]/sxx - 1.0;
        printf("scale rule (block scale%s): slope %+.4f / norm kept %+.4f, inner-product error %.4f / %.4f, MSE %.5f / %.5f\n", TBQ3_NORM_FIX ? " = norm kept" : " = least squares",
               sl0, sl1, std::sqrt(sdd[0]/sxx), std::sqrt(sdd[1]/sxx), se[0]/((double) N*D), se[1]/((double) N*D));
        CHECK(std::fabs(sl1) < 0.7*std::fabs(sl0) || TBQ3_NORM_FIX, "norm-kept slope %+.4f vs least squares %+.4f", sl1, sl0);
        CHECK(std::fabs(sl1) < 0.025, "norm-kept slope %+.4f", sl1);
        CHECK(se[1] < 1.02*se[0] || TBQ3_NORM_FIX, "norm-kept MSE %.5f vs least squares %.5f", se[1]/((double) N*D), se[0]/((double) N*D));
        // with TBQ3_NORM_FIX the block already returns the norm-kept scale: both rows equal
        CHECK(!TBQ3_NORM_FIX || std::fabs(sl0 - sl1) < 1e-6, "TBQ3_NORM_FIX: block scale is not the norm-kept one");
    }

    // zero and constant blocks
    {
        float z[QK_TBQ3] = {}, y[QK_TBQ3]; uint8_t qs[QK_TBQ3/4], qh[QK_TBQ3/8];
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
