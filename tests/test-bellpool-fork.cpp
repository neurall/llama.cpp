// bell CPU expert pool (src/llama-bellpool-fork.h): pure, float weights against a naive reference.
//   clang++ -std=c++17 -O2 -pthread -mavx2 -mfma -mf16c -I src tests/test-bellpool-fork.cpp -o test-bellpool-fork && ./test-bellpool-fork
#include "llama-bellpool-fork.h"
#include "../ggml/src/ggml-cpu/lut-matvec-fork.h"   // lookup-table rows (needs -mavx2 -mfma -mf16c; without them that part of the test is left out)

#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <random>
#include <atomic>
#include <thread>

static std::thread::id g_main_id;
static void dot_f32(int n, float * s, size_t, const void * x, size_t, const void * y, size_t, int) {
    const float * a = (const float *) x, * b = (const float *) y;
    double acc = 0;
    for (int i = 0; i < n; ++i) { acc += (double) a[i] * b[i]; }
    *s = (float) acc;
}

// a "quantized" input that is a scaled float copy: proves the pool quantizes once and the dot reads the quantized form
// a worker on a shared core: the dots of one pool thread take 200 us more each
static std::atomic<std::thread::id> g_slow_id{};
static void dot_f32_one_slow(int n, float * s, size_t a, const void * x, size_t b, const void * y, size_t c, int d) {
    std::thread::id none{}, me = std::this_thread::get_id();
    if (me != g_main_id) { g_slow_id.compare_exchange_strong(none, me); }
    if (me == g_slow_id.load()) { std::this_thread::sleep_for(std::chrono::microseconds(200)); }
    dot_f32(n, s, a, x, b, y, c, d);
}

static void quant_x2(const float * x, void * y, int64_t n) { float * o = (float *) y; for (int64_t i = 0; i < n; ++i) { o[i] = 2.0f * x[i]; } }

#if defined(__AVX2__)
// IQ1_S rows through the pool: the scalar dot of ggml's reference, a Q8_K quantizer with its block sums, and the lookup-table kernels
static void dot_iq1_s_ref(int n, float * s, size_t, const void * vx, size_t, const void * vy, size_t, int) {
    const block_iq1_s * x = (const block_iq1_s *) vx;
    const block_q8_K * y = (const block_q8_K *) vy;
    float sumf = 0;
    for (int i = 0; i < n / QK_K; ++i) {
        const int8_t * q8 = y[i].qs;
        int sumi = 0, sumi1 = 0;
        for (int ib = 0; ib < 8; ++ib) {
            const uint16_t qh = x[i].qh[ib];
            const int ls = 2 * ((qh >> 12) & 7) + 1, delta = qh & 0x8000 ? -1 : 1;
            int lsum = 0;
            for (int l = 0; l < 4; ++l) {
                const int8_t * grid = (const int8_t *) (iq1s_grid + (x[i].qs[4 * ib + l] | (((qh >> 3 * l) & 7) << 8)));
                for (int j = 0; j < 8; ++j) { lsum += q8[j] * grid[j]; }
                q8 += 8;
            }
            sumi += ls * lsum;
            sumi1 += ls * delta * (y[i].bsums[2 * ib] + y[i].bsums[2 * ib + 1]);
        }
        sumf += _cvtsh_ss(x[i].d) * y[i].d * (sumi + 0.125f * sumi1);
    }
    *s = sumf;
}
static void quant_q8_K(const float * x, void * vy, int64_t n) {
    block_q8_K * y = (block_q8_K *) vy;
    for (int64_t i = 0; i < n / QK_K; ++i, x += QK_K) {
        float amax = 0;
        for (int k = 0; k < QK_K; ++k) { amax = std::max(amax, std::fabs(x[k])); }
        y[i].d = amax / 127.0f;
        for (int k = 0; k < QK_K; ++k) { y[i].qs[k] = (int8_t) std::lround(amax > 0 ? x[k] * 127.0f / amax : 0.0f); }
        for (int j = 0; j < 16; ++j) { int sum = 0; for (int k = 0; k < 16; ++k) { sum += y[i].qs[16 * j + k]; } y[i].bsums[j] = (int16_t) sum; }
    }
}
static void lut1_tables_v(const void * q, int b0, int b1, uint8_t * tab) { lut1_tables((const block_q8_K *) q, b0, b1, tab); }
static void lut1_dot32_v(const void * w, int nb, const void * q, const uint8_t * tab, float * out) { lut1_dot32((const lut1_block *) w, nb, (const block_q8_K *) q, tab, out); }
// IQ3_S: ggml's reference dot
static void dot_iq3_s_ref(int n, float * s, size_t, const void * vx, size_t, const void * vy, size_t, int) {
    const block_iq3_s * x = (const block_iq3_s *) vx;
    const block_q8_K * y = (const block_q8_K *) vy;
    float sumf = 0;
    for (int i = 0; i < n / QK_K; ++i) {
        int bsum = 0;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = 2 * ((x[i].scales[ib / 2] >> (4 * (ib % 2))) & 15) + 1;
            int sumi = 0;
            for (int k = 32 * ib; k < 32 * ib + 32; ++k) {
                const int gi = x[i].qs[k / 4] | (((x[i].qh[k / 32] >> ((k / 4) % 8)) & 1) << 8);
                const int mag = (iq3s_grid[gi] >> (8 * (k % 4))) & 255;
                sumi += mag * y[i].qs[k] * ((x[i].signs[k / 8] >> (k % 8)) & 1 ? -1 : 1);
            }
            bsum += sumi * ls;
        }
        sumf += _cvtsh_ss(x[i].d) * y[i].d * bsum;
    }
    *s = sumf;
}
static void lut3_tables_v(const void * q, int b0, int b1, uint8_t * tab) { lut3_tables((const block_q8_K *) q, b0, b1, tab); }
static void lut3_dot64_v(const void * w, int nb, const void * q, const uint8_t * tab, float * out) { lut3_dot<2, false>((const lut3_block *) w, nb, (const block_q8_K *) q, tab, out); }

// 3 picks over 2 tokens, 64 rows of 512, up and gate of block type B: the layer with dots is the reference. Tables for up and gate, for up only, and
// one pick without a repacked copy of up (the layer keeps its up dots)
template <typename B, typename P>
static void lut_layer_case(bellpool_dot_t ref_dot, void (*repack)(const B *, int, P *), const bellpool_lut & lut) {
    const int n_embd = 512, n_ff = 64, n = 3, nb = n_embd / QK_K;
    std::mt19937 rng(7);
    std::vector<float> x((size_t) 2 * n_embd), wd((size_t) n_embd * n_ff);
    for (float & v : x) { v = (float) ((int) (rng() % 2001) - 1000) * 1e-3f; }
    for (float & v : wd) { v = (float) ((int) (rng() % 2001) - 1000) * 1e-4f; }
    std::vector<std::vector<B>> wu(n), wg(n);
    std::vector<std::vector<P>> pu(n), pg(n);
    for (int e = 0; e < n; ++e) {
        for (auto * w : { &wu[e], &wg[e] }) {
            w->resize((size_t) n_ff * nb);
            for (size_t i = 0; i < w->size() * sizeof(B); ++i) { ((uint8_t *) w->data())[i] = (uint8_t) rng(); }
            for (auto & b : *w) { b.d = _cvtss_sh(0.01f + 1e-4f * (float) (rng() % 100), 0); }
        }
        pu[e].resize((size_t) (n_ff / 32) * nb); pg[e].resize((size_t) (n_ff / 32) * nb);
        for (int b = 0; b < n_ff / 32; ++b) {
            repack(&wu[e][(size_t) b * 32 * nb], nb, &pu[e][(size_t) b * nb]);
            repack(&wg[e][(size_t) b * 32 * nb], nb, &pg[e][(size_t) b * nb]);
        }
    }
    for (int workers : { 1, 4 }) {
        bellpool pool(workers);
        std::vector<std::vector<float>> o_ref(n, std::vector<float>(n_embd)), o(n, std::vector<float>(n_embd));
        bellpool_layer L; L.n_embd = n_embd; L.n_ff = n_ff; L.n = n; L.x = x.data(); L.n_x = 2;
        L.up = L.gate = { ref_dot, quant_q8_K, (size_t) nb * sizeof(block_q8_K), (size_t) nb * sizeof(B) };
        L.down = { dot_f32, nullptr, (size_t) n_ff * 4, (size_t) n_ff * 4 };
        for (int e = 0; e < n; ++e) {
            L.w_up[e] = (const char *) wu[e].data(); L.w_gate[e] = (const char *) wg[e].data(); L.w_down[e] = (const char *) wd.data();
            L.out[e] = o_ref[e].data(); L.xi[e] = (uint8_t) (e % 2);
        }
        pool.run(L);   // dots
        float mag = 0;
        for (int e = 0; e < n; ++e) { for (float v : o_ref[e]) { mag = std::max(mag, std::fabs(v)); } }
        assert(mag > 0);
        for (int mode = 0; mode < 3; ++mode) {
            L.lut_up = lut; L.lut_gate = mode == 1 ? bellpool_lut() : lut;
            for (int e = 0; e < n; ++e) {
                L.p_up[e] = mode == 2 && e == 1 ? nullptr : (const char *) pu[e].data();
                L.p_gate[e] = mode == 1 ? nullptr : (const char *) pg[e].data();
                L.out[e] = o[e].data();
                std::fill(o[e].begin(), o[e].end(), -7.0f);
            }
            pool.run(L);
            float worst = 0;
            for (int e = 0; e < n; ++e) { for (int r = 0; r < n_embd; ++r) { worst = std::max(worst, std::fabs(o[e][r] - o_ref[e][r])); } }
            assert(worst <= 2e-5f * mag);   // the same integers, another order of the float sums over blocks
        }
    }
}
#endif

int main() {
    // split covers every row once, sizes differ by at most one
    for (int total = 0; total < 200; total += 7) {
        for (int n = 1; n < 9; ++n) {
            int64_t covered = 0, prev_hi = 0, mn = 1 << 30, mx = 0;
            for (int w = 0; w < n; ++w) { int64_t lo, hi; bellpool_split(total, n, w, lo, hi); assert(lo == prev_hi); prev_hi = hi; covered += hi - lo; mn = std::min(mn, hi - lo); mx = std::max(mx, hi - lo); }
            assert(covered == total && prev_hi == total && mx - mn <= 1);
        }
    }
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.0f, 0.3f);
    const int n_embd = 96, n_ff = 40;
    for (int workers : {1, 3, 8}) {
        bellpool pool(workers);
        for (int round = 0; round < 50; ++round) {
            const int n = 1 + (int) (rng() % 4);
            std::vector<std::vector<float>> up(n), gate(n), down(n), out(n, std::vector<float>(n_embd, -1.0f));
            std::vector<float> x(n_embd);
            for (auto & v : x) { v = nd(rng); }
            bellpool_layer L;
            L.n_embd = n_embd; L.n_ff = n_ff; L.n = n; L.x = x.data();
            const bool q = round % 2 == 1;
            L.up   = { dot_f32, q ? quant_x2 : nullptr, (size_t) n_embd * 4, (size_t) n_embd * 4 };
            L.gate = { dot_f32, q ? quant_x2 : nullptr, (size_t) n_embd * 4, (size_t) n_embd * 4 };
            L.down = { dot_f32, q ? quant_x2 : nullptr, (size_t) n_ff * 4,   (size_t) n_ff * 4 };
            for (int e = 0; e < n; ++e) {
                up[e].resize((size_t) n_ff * n_embd); gate[e].resize((size_t) n_ff * n_embd); down[e].resize((size_t) n_embd * n_ff);
                for (auto & v : up[e]) { v = nd(rng); } for (auto & v : gate[e]) { v = nd(rng); } for (auto & v : down[e]) { v = nd(rng); }
                L.w_up[e] = (const char *) up[e].data(); L.w_gate[e] = (const char *) gate[e].data(); L.w_down[e] = (const char *) down[e].data();
                L.out[e] = out[e].data();
            }
            pool.run(L);
            const float k = q ? 2.0f : 1.0f;   // the quantized input is twice the float one
            for (int e = 0; e < n; ++e) {
                std::vector<float> h(n_ff);
                for (int r = 0; r < n_ff; ++r) {
                    double u = 0, g = 0;
                    for (int i = 0; i < n_embd; ++i) { u += (double) up[e][(size_t) r * n_embd + i] * k * x[i]; g += (double) gate[e][(size_t) r * n_embd + i] * k * x[i]; }
                    h[r] = (float) (g / (1.0 + std::exp(-g)) * u);
                }
                for (int r = 0; r < n_embd; ++r) {
                    double d = 0;
                    for (int i = 0; i < n_ff; ++i) { d += (double) down[e][(size_t) r * n_ff + i] * k * h[i]; }
                    assert(std::fabs(out[e][r] - (float) d) < 1e-3f * (1.0f + std::fabs((float) d)));
                }
            }
        }
        // idle past the spin: the workers sleep and still wake for the next layer
        pool.spin_us = 1000;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        bellpool_layer L; std::vector<float> x(n_embd, 0.1f), w((size_t) n_ff * n_embd, 0.01f), wd((size_t) n_embd * n_ff, 0.01f), o(n_embd, -1.0f);
        L.n_embd = n_embd; L.n_ff = n_ff; L.n = 1; L.x = x.data();
        L.up = L.gate = { dot_f32, nullptr, (size_t) n_embd * 4, (size_t) n_embd * 4 }; L.down = { dot_f32, nullptr, (size_t) n_ff * 4, (size_t) n_ff * 4 };
        L.w_up[0] = L.w_gate[0] = (const char *) w.data(); L.w_down[0] = (const char *) wd.data(); L.out[0] = o.data();
        pool.run(L);
        assert(o[0] != -1.0f);
    }
    {   // up and gate rows in one pass give what two dots give (float input shared, and a quantized input shared)
        const int n_embd = 64, n_ff = 48;
        std::mt19937 rng(11);
        std::uniform_real_distribution<float> U(-1.0f, 1.0f);
        std::vector<float> x(n_embd), wu((size_t) n_ff * n_embd), wg((size_t) n_ff * n_embd), wd((size_t) n_embd * n_ff), a(n_embd), b(n_embd);
        for (auto * v : { &x, &wu, &wg, &wd }) { for (float & f : *v) { f = U(rng); } }
        for (int quantized = 0; quantized < 2; ++quantized) {
            for (int two = 0; two < 2; ++two) {
                bellpool pool(3);
                bellpool_layer L;
                L.n_embd = n_embd; L.n_ff = n_ff; L.n = 1; L.x = x.data();
                L.up = L.gate = { dot_f32, quantized ? quant_x2 : nullptr, (size_t) n_embd * 4, (size_t) n_embd * 4 };
                L.down = { dot_f32, nullptr, (size_t) n_ff * 4, (size_t) n_ff * 4 };
                if (two) { L.upgate2 = [](int n, float * s_a, float * s_b, const void * xa, const void * xb, const void * y) { dot_f32(n, s_a, 0, xa, 0, y, 0, 1); dot_f32(n, s_b, 0, xb, 0, y, 0, 1); }; }
                L.w_up[0] = (const char *) wu.data(); L.w_gate[0] = (const char *) wg.data(); L.w_down[0] = (const char *) wd.data();
                L.out[0] = two ? b.data() : a.data();
                pool.run(L);
            }
            for (int i = 0; i < n_embd; ++i) { assert(a[i] == b[i]); }
        }
    }
    {   // two neighbouring down rows in one pass give what two dots give: odd row count, two experts, shares that end inside a pair
        const int n_embd = 63, n_ff = 48;
        std::mt19937 rng(12);
        std::uniform_real_distribution<float> U(-1.0f, 1.0f);
        std::vector<float> x(n_embd), wu((size_t) n_ff * n_embd), wg((size_t) n_ff * n_embd), wd[2], a[2], b[2];
        for (auto * v : { &x, &wu, &wg }) { for (float & f : *v) { f = U(rng); } }
        for (auto & v : wd) { v.resize((size_t) n_embd * n_ff); for (float & f : v) { f = U(rng); } }
        static std::atomic<int> pairs; static size_t row_bytes; row_bytes = (size_t) n_ff * 4;
        for (int workers : { 1, 3, 4 }) {
            for (int two = 0; two < 2; ++two) {
                bellpool pool(workers);
                bellpool_layer L;
                L.n_embd = n_embd; L.n_ff = n_ff; L.n = 2; L.x = x.data();
                L.up = L.gate = { dot_f32, nullptr, (size_t) n_embd * 4, (size_t) n_embd * 4 };
                L.down = { dot_f32, quant_x2, (size_t) n_ff * 4, (size_t) n_ff * 4 };
                if (two) {
                    pairs = 0;
                    L.down2 = [](int n, float * s_a, float * s_b, const void * xa, const void * xb, const void * y) {
                        assert((const char *) xb == (const char *) xa + row_bytes && s_b == s_a + 1);   // the next row of the same matrix, the next output
                        pairs++; dot_f32(n, s_a, 0, xa, 0, y, 0, 1); dot_f32(n, s_b, 0, xb, 0, y, 0, 1);
                    };
                }
                for (int e = 0; e < 2; ++e) {
                    (two ? b : a)[e].assign(n_embd, -7.0f);
                    L.w_up[e] = (const char *) wu.data(); L.w_gate[e] = (const char *) wg.data(); L.w_down[e] = (const char *) wd[e].data(); L.out[e] = (two ? b : a)[e].data();
                }
                pool.run(L);
                if (two) { assert(pairs.load() >= 2 * (n_embd / 2) - workers); }   // at most one unpaired row a share beyond the experts' odd ends
            }
            for (int e = 0; e < 2; ++e) { for (int i = 0; i < n_embd; ++i) { assert(a[e][i] == b[e][i] && a[e][i] != -7.0f); } }
        }
    }
    {   // GLM 5.3 Flash and DeepSeek 4.1 clamp their SwiGLU (ggml_swiglu_clamp): min(gate, limit) and clamp(up, -limit, limit) before the silu product, bit
        // for bit as ggml_compute_forward_swiglu_clamp_f32. Without it the pool refused their chains and every missed expert ran the CPU graph (2026-11-20)
        const int n_embd = 32, n_ff = 24;
        std::mt19937 rng(21);
        std::uniform_real_distribution<float> U(-1.0f, 1.0f);
        std::vector<float> x(n_embd), wu((size_t) n_ff * n_embd), wg((size_t) n_ff * n_embd), wd((size_t) n_embd * n_ff, 0.0f), o(n_embd, -9.0f);
        for (auto * v : { &x, &wu, &wg }) { for (float & f : *v) { f = U(rng); } }
        for (int r = 0; r < n_ff; ++r) { wd[(size_t) r * n_ff + r] = 1.0f; }   // down row r picks hidden value r: out[r] = h[r] exactly
        const float limit = 0.4f;
        bellpool pool(3);
        bellpool_layer L;
        L.n_embd = n_embd; L.n_ff = n_ff; L.n = 1; L.x = x.data(); L.limit = limit;
        L.up = L.gate = { dot_f32, nullptr, (size_t) n_embd * 4, (size_t) n_embd * 4 };
        L.down = { dot_f32, nullptr, (size_t) n_ff * 4, (size_t) n_ff * 4 };
        L.w_up[0] = (const char *) wu.data(); L.w_gate[0] = (const char *) wg.data(); L.w_down[0] = (const char *) wd.data(); L.out[0] = o.data();
        pool.run(L);
        int clamped = 0;
        for (int r = 0; r < n_ff; ++r) {
            float u = 0, g = 0;
            dot_f32(n_embd, &u, 0, wu.data() + (size_t) r * n_embd, 0, x.data(), 0, 1);
            dot_f32(n_embd, &g, 0, wg.data() + (size_t) r * n_embd, 0, x.data(), 0, 1);
            clamped += g > limit || std::fabs(u) > limit;
            const float gc = std::min(g, limit), uc = std::clamp(u, -limit, limit);
            assert(o[r] == gc / (1.f + expf(-gc)) * uc);
        }
        assert(clamped > n_ff / 4);   // the case clamps for real
    }
    for (int with_u = 0; with_u < 2; ++with_u) {   // Kimi K3/K3.1 SITU: beta*tanh(g/beta) * sigmoid(g) * (lb*tanh(u/lb) or u), op by op as the CPU graph computes it
        const int n_embd = 32, n_ff = 24;
        std::mt19937 rng(31 + with_u);
        std::uniform_real_distribution<float> U(-2.0f, 2.0f);
        std::vector<float> x(n_embd), wu((size_t) n_ff * n_embd), wg((size_t) n_ff * n_embd), wd((size_t) n_embd * n_ff, 0.0f), o(n_embd, -9.0f);
        for (auto * v : { &x, &wu, &wg }) { for (float & f : *v) { f = U(rng); } }
        for (int r = 0; r < n_ff; ++r) { wd[(size_t) r * n_ff + r] = 1.0f; }
        const float beta = 2.5f, lb = 1.5f;
        bellpool pool(3);
        bellpool_layer L;
        L.n_embd = n_embd; L.n_ff = n_ff; L.n = 1; L.x = x.data();
        L.act = 1; L.situ[0] = 1.0f / beta; L.situ[1] = beta; L.situ[2] = 1.0f / lb; L.situ[3] = lb; L.situ_u = with_u != 0;
        L.up = L.gate = { dot_f32, nullptr, (size_t) n_embd * 4, (size_t) n_embd * 4 };
        L.down = { dot_f32, nullptr, (size_t) n_ff * 4, (size_t) n_ff * 4 };
        L.w_up[0] = (const char *) wu.data(); L.w_gate[0] = (const char *) wg.data(); L.w_down[0] = (const char *) wd.data(); L.out[0] = o.data();
        pool.run(L);
        for (int r = 0; r < n_ff; ++r) {
            float u = 0, g = 0;
            dot_f32(n_embd, &u, 0, wu.data() + (size_t) r * n_embd, 0, x.data(), 0, 1);
            dot_f32(n_embd, &g, 0, wg.data() + (size_t) r * n_embd, 0, x.data(), 0, 1);
            float a = g * (1.0f / beta); a = tanhf(a); a = a * beta;   // ggml_scale, ggml_tanh, ggml_scale
            const float sg = 1.f / (1.f + expf(-g));                   // ggml_sigmoid
            a = a * sg;                                                 // ggml_mul
            float uu = u;
            if (with_u) { uu = u * (1.0f / lb); uu = tanhf(uu); uu = uu * lb; }
            assert(o[r] == a * uu);
        }
    }
    // per-expert scales (NVFP4's second scale, Inkling 2): up and gate products scaled before the activation (SITU here), down rows after, per expert
    {
        std::uniform_real_distribution<float> U(-1.0f, 1.0f), S(0.25f, 3.0f);
        const int n = 3;
        std::vector<float> x(n_embd);
        for (float & f : x) { f = U(rng); }
        std::vector<std::vector<float>> wu(n), wg(n), wd(n), o(n, std::vector<float>(n_embd, -9.0f));
        bellpool pool(3);
        bellpool_layer L;
        L.n_embd = n_embd; L.n_ff = n_ff; L.n = n; L.x = x.data();
        L.act = 1; L.situ[0] = 1.0f / 2.5f; L.situ[1] = 2.5f; L.situ_u = false;
        L.up = L.gate = { dot_f32, nullptr, (size_t) n_embd * 4, (size_t) n_embd * 4 };
        L.down = { dot_f32, nullptr, (size_t) n_ff * 4, (size_t) n_ff * 4 };
        L.scaled = true;
        for (int e = 0; e < n; ++e) {
            wu[e].resize((size_t) n_ff * n_embd); wg[e].resize((size_t) n_ff * n_embd); wd[e].resize((size_t) n_embd * n_ff);
            for (auto * v : { &wu[e], &wg[e], &wd[e] }) { for (float & f : *v) { f = U(rng); } }
            L.w_up[e] = (const char *) wu[e].data(); L.w_gate[e] = (const char *) wg[e].data(); L.w_down[e] = (const char *) wd[e].data(); L.out[e] = o[e].data();
            L.s_up[e] = S(rng); L.s_gate[e] = L.s_up[e]; L.s_down[e] = S(rng);   // Inkling: gate and up share the fused tensor's scale
        }
        pool.run(L);
        for (int e = 0; e < n; ++e) {
            std::vector<float> h(n_ff);
            for (int r = 0; r < n_ff; ++r) {
                float u = 0, g = 0;
                dot_f32(n_embd, &u, 0, wu[e].data() + (size_t) r * n_embd, 0, x.data(), 0, 1);
                dot_f32(n_embd, &g, 0, wg[e].data() + (size_t) r * n_embd, 0, x.data(), 0, 1);
                u *= L.s_up[e]; g *= L.s_gate[e];
                float a = tanhf(g * (1.0f / 2.5f)) * 2.5f;
                h[r] = (a * (1.f / (1.f + expf(-g)))) * u;
            }
            for (int r = 0; r < n_embd; ++r) {
                float d = 0;
                dot_f32(n_ff, &d, 0, wd[e].data() + (size_t) r * n_ff, 0, h.data(), 0, 1);
                assert(std::fabs(o[e][r] - d * L.s_down[e]) <= 1e-4f * (1.0f + std::fabs(d * L.s_down[e])));
            }
        }
    }
    {   // an exchange of several tokens (an MTP verify call): each missing pick reads its own token's input; two tokens may miss the same expert. Until
        // 2026-11-28 the pool took one token's input and such a call ran the CPU graph: the card waited 221 us a layer against 47 (Qwen3.8 Flash Next, 2 tokens)
        const int n_embd = 80, n_ff = 56, n_tok = 3;
        std::mt19937 rng(31);
        std::uniform_real_distribution<float> U(-1.0f, 1.0f);
        std::vector<float> x((size_t) n_tok * n_embd);
        for (float & f : x) { f = U(rng); }
        const int n_exp = 4;
        std::vector<std::vector<float>> wu(n_exp), wg(n_exp), wd(n_exp);
        for (int e = 0; e < n_exp; ++e) {
            wu[e].resize((size_t) n_ff * n_embd); wg[e].resize((size_t) n_ff * n_embd); wd[e].resize((size_t) n_embd * n_ff);
            for (auto * v : { &wu[e], &wg[e], &wd[e] }) { for (float & f : *v) { f = U(rng); } }
        }
        // the missing picks: (expert, token); expert 1 is missed by tokens 0 and 2, token 1 misses two experts
        const int pick_e[] = { 1, 3, 0, 2, 1 }, pick_t[] = { 0, 0, 1, 1, 2 };
        const int n = 5;
        for (int workers : { 1, 3, 8 }) {
            for (int quantized = 0; quantized < 2; ++quantized) {
                for (int two = 0; two < 2; ++two) {
                    std::vector<std::vector<float>> o(n, std::vector<float>(n_embd, -9.0f));
                    bellpool pool(workers);
                    bellpool_layer L;
                    L.n_embd = n_embd; L.n_ff = n_ff; L.n = n; L.x = x.data(); L.n_x = n_tok;
                    L.up = L.gate = { dot_f32, quantized ? quant_x2 : nullptr, (size_t) n_embd * 4, (size_t) n_embd * 4 };
                    L.down = { dot_f32, nullptr, (size_t) n_ff * 4, (size_t) n_ff * 4 };
                    if (two) { L.upgate2 = [](int n, float * s_a, float * s_b, const void * xa, const void * xb, const void * y) { dot_f32(n, s_a, 0, xa, 0, y, 0, 1); dot_f32(n, s_b, 0, xb, 0, y, 0, 1); }; }
                    for (int i = 0; i < n; ++i) {
                        L.w_up[i] = (const char *) wu[pick_e[i]].data(); L.w_gate[i] = (const char *) wg[pick_e[i]].data(); L.w_down[i] = (const char *) wd[pick_e[i]].data();
                        L.out[i] = o[i].data(); L.xi[i] = (uint8_t) pick_t[i];
                    }
                    pool.run(L);
                    const float k = quantized ? 2.0f : 1.0f;
                    for (int i = 0; i < n; ++i) {
                        const float * xt = x.data() + (size_t) pick_t[i] * n_embd;
                        std::vector<float> h(n_ff);
                        for (int r = 0; r < n_ff; ++r) {
                            double u = 0, g = 0;
                            for (int j = 0; j < n_embd; ++j) { u += (double) wu[pick_e[i]][(size_t) r * n_embd + j] * k * xt[j]; g += (double) wg[pick_e[i]][(size_t) r * n_embd + j] * k * xt[j]; }
                            h[r] = (float) (g / (1.0 + std::exp(-g)) * u);
                        }
                        for (int r = 0; r < n_embd; ++r) {
                            double d = 0;
                            for (int j = 0; j < n_ff; ++j) { d += (double) wd[pick_e[i]][(size_t) r * n_ff + j] * h[j]; }
                            assert(std::fabs(o[i][r] - (float) d) < 1e-3f * (1.0f + std::fabs((float) d)));
                        }
                    }
                    // the same expert for two tokens gives two different rows (each its own input)
                    assert(o[0] != o[4]);
                }
            }
        }
        // the layer holds every pick of the largest exchange
        bellpool_layer L;
        assert(sizeof(L.w_up) / sizeof(L.w_up[0]) >= 64 && sizeof(L.out) / sizeof(L.out[0]) >= 64 && sizeof(L.xi) / sizeof(L.xi[0]) >= 64);
    }
    {   // one slow worker holds only its last claim, not a share fixed ahead: 160 up/gate rows and 384 down rows over 8 workers; split ahead,
        // the slow worker's 20 + 48 rows took >= 13.6 ms
        g_main_id = std::this_thread::get_id();
        const int n_embd = 96, n_ff = 40, n = 4;
        bellpool pool(8);
        std::vector<float> x(n_embd, 0.1f), w((size_t) n_ff * n_embd, 0.01f), wd((size_t) n_embd * n_ff, 0.01f);
        std::vector<std::vector<float>> o(n, std::vector<float>(n_embd, -1.0f));
        bellpool_layer L; L.n_embd = n_embd; L.n_ff = n_ff; L.n = n; L.x = x.data();
        L.up = L.gate = { dot_f32_one_slow, nullptr, (size_t) n_embd * 4, (size_t) n_embd * 4 }; L.down = { dot_f32_one_slow, nullptr, (size_t) n_ff * 4, (size_t) n_ff * 4 };
        for (int e = 0; e < n; ++e) { L.w_up[e] = L.w_gate[e] = (const char *) w.data(); L.w_down[e] = (const char *) wd.data(); L.out[e] = o[e].data(); }
        pool.run(L);   // the first layer names the slow worker
        const auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < 5; ++k) { pool.run(L); }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 5;
        printf("one slow worker of 8: %.2f ms a layer\n", ms);
        assert(ms < 4.0);
        for (int e = 0; e < n; ++e) { for (float v : o[e]) { assert(std::fabs(v - (float) (n_ff * 0.01 * (0.01 * n_embd * 0.1) / (1.0 + std::exp(-(0.01 * n_embd * 0.1))) * (0.01 * n_embd * 0.1))) < 1e-4f); } }
    }
#if defined(__AVX2__)
    lut_layer_case<block_iq1_s, lut1_block>(dot_iq1_s_ref, lut1_repack, { lut1_tables_v, lut1_dot32_v, 32 * 64, sizeof(lut1_block), 32 });
    lut_layer_case<block_iq3_s, lut3_block>(dot_iq3_s_ref, lut3_repack, { lut3_tables_v, lut3_dot64_v, 48 * 256, sizeof(lut3_block), 64 });
#endif
    printf("ok: bell pool, 1/3/8 workers, 50 layers each, float and quantized input, wake after sleep, up and gate in one pass, down rows in pairs, clamped SwiGLU, SITU, per-expert scales, several tokens an exchange, IQ1_S and IQ3_S rows from lookup tables\n");
    return 0;
}
