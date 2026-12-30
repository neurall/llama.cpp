// Unit tests of the dense split planner's layer model and search (src/llama-splitplan-fork.h): how many tokens the helper card takes (s), how many of each layer's experts
// move to it (f; 0 = the experts are skipped on the helper, the offload card computes them all), and whether splitting beats one card. Per-layer numbers in, plan out;
// no GPU and no model.
//
// build: cmake --build <dir> --target test-split-fork;  run: ctest -R test-split-fork   or   test-split-fork [iterations] [seed]
#include "../src/llama-splitplan-fork.h"
#include "../src/llama-jobplan-fork.h"
#include "llama-fork.h"   // fork API
#include "../src/llama-rls-fork.h"

#include <cmath>
#include <filesystem>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

static int  n_failed = 0;
static long g_iters  = 300;
static unsigned long g_seed = 1;

static std::string fmt(const char * f, ...) __attribute__((format(printf, 1, 2)));
static std::string fmt(const char * f, ...) {
    char b[512]; va_list a; va_start(a, f); vsnprintf(b, sizeof b, f, a); va_end(a); return b;
}
static void report(const char * what, bool ok, const std::string & why = "") {
    printf("  %-62s %s%s%s\n", what, ok ? "OK" : "FAILED", why.empty() ? "" : "  ", why.c_str());
    if (!ok) { n_failed++; }
}

// a model of L layers, the first n_dense_first of them dense (no experts); GLM-like sizes: 800 MB of experts per MoE layer, 5 ms of compute per 1k tokens per layer
static dsx_in model(int64_t T, int L = 40, int n_dense_first = 3, double Bm = 24.0, double Bh = 6.0, double rel = 1.0) {
    dsx_in in;
    in.T = T; in.L = L; in.Bm = Bm; in.Bh = Bh; in.rel = rel;
    in.w.assign(L, 1.0); in.xf.assign(L, 0.6); in.E.assign(L, 800e6); in.kv_b.assign(L, 0.0); in.att_w.assign(L, 1.0 / L);
    in.held_m.assign(L, 0.0); in.held_h.assign(L, 0.0);
    for (int il = 0; il < n_dense_first; ++il) { in.E[il] = 0.0; in.xf[il] = 0.0; }
    in.w_sum = L; in.c_base = 5.0; in.att_tok = 0.0;   // us per token for the whole model share of a layer = c_base * w / w_sum
    in.c_base = 5.0 * L;
    in.b_in = in.b_out = 6144.0 * 2.0;
    return in;
}

static void test_plan_shape() {
    printf("Testing the dense split plan:\n");
    std::mt19937_64 rng(g_seed);
    long bad = 0, n_f = 0; std::string first;
    auto fail = [&](const std::string & s) { if (bad++ == 0) { first = s; } };
    for (long it = 0; it < g_iters; ++it) {
        auto in = model(256 + (int64_t) (rng() % 30000), 8 + (int) (rng() % 60), (int) (rng() % 6), 4.0 + (double) (rng() % 300) / 10.0, 2.0 + (double) (rng() % 300) / 10.0, 0.3 + (double) (rng() % 200) / 100.0);
        for (int il = 0; il < in.L; ++il) { in.held_m[il] = (double) (rng() % 100) / 100.0; in.held_h[il] = (double) (rng() % 100) / 100.0; in.kv_b[il] = (double) (rng() % 50) * 1e6; }
        const dsx_out o = dsx_plan(in);
        if (!(o.t_one > 0.0 && o.best_split > 0.0)) { fail("non-positive time"); continue; }
        if (o.best_s < 0.2 - 1e-9 || o.best_s > 0.8 + 1e-9) { fail(fmt("helper token share %.3f outside 0.2..0.8", o.best_s)); }
        if ((int) o.best_f.size() != in.L) { fail("f per layer"); continue; }
        for (int il = 0; il < in.L; ++il) {
            const double f = o.best_f[il];
            if (f < 0.0 || f > 1.0) { fail(fmt("layer %d: f %.2f", il, f)); }
            if (std::fabs(f * 20.0 - std::round(f * 20.0)) > 1e-9) { fail(fmt("layer %d: f %.3f is not a step of 5%%", il, f)); }
            if (in.E[il] <= 0.0 && f != 0.0) { fail(fmt("dense layer %d: the helper was given %.2f of its (no) experts", il, f)); }
            if (f > 0.0) {   // experts move only for a clear win (10% of the layer)
                n_f++;
                if (!(dsx_layer_us(in, il, o.best_s, f) < 0.90 * dsx_layer_us(in, il, o.best_s, 0.0))) { fail(fmt("layer %d: f %.2f is not a 10%% win", il, f)); }
            }
        }
    }
    report("s in 0.2..0.8; f in steps of 5%; dense layers f = 0; f > 0 only for a 10% win", bad == 0, first);
    report("the run had layers that took experts (not vacuous)", n_f > 100, fmt("%ld layer plans", n_f));
}

static void test_behaviour() {
    printf("Testing what the plan does when the cards differ (the experts are skipped on a slow helper):\n");
    {   // a helper behind a very slow link takes no experts, and splitting is no gain
        auto in = model(8000, 40, 3, 24.0, 0.05);
        const dsx_out o = dsx_plan(in);
        double fsum = 0.0; for (double f : o.best_f) { fsum += f; }
        report("helper link 0.05 GB/s: no experts on the helper", fsum == 0.0, fmt("sum f %.2f", fsum));
        report("helper link 0.05 GB/s: the split is slower than one card", o.best_split >= o.t_one, fmt("%.0f vs %.0f ms", o.best_split / 1e3, o.t_one / 1e3));
    }
    {   // experts already resident on a fast helper, compute-bound pass: it takes a share of them
        auto in = model(16000, 40, 3, 24.0, 24.0);
        in.c_base *= 6.0;
        for (int il = 0; il < in.L; ++il) { in.held_h[il] = 1.0; }
        const dsx_out o = dsx_plan(in);
        double fsum = 0.0; for (double f : o.best_f) { fsum += f; }
        report("fast helper that holds the experts: it computes some of them", fsum > 0.0, fmt("sum f %.2f", fsum));
    }
    {   // equal cards, no hops, no experts: the tokens split in half
        auto in = model(4000, 20, 20, 24.0, 24.0);
        in.b_in = in.b_out = 0.0;
        const dsx_out o = dsx_plan(in);
        report("equal cards, dense work only: half the tokens each", std::fabs(o.best_s - 0.5) < 0.021, fmt("s %.2f", o.best_s));
        report("equal cards, dense work only: the split beats one card by ~2x", o.best_split < 0.6 * o.t_one, fmt("%.0f vs %.0f ms", o.best_split / 1e3, o.t_one / 1e3));
    }
    {   // a faster helper takes more tokens
        auto a = dsx_plan(model(8000, 40, 40, 24.0, 24.0, 1.0)), b = dsx_plan(model(8000, 40, 40, 24.0, 24.0, 2.0));
        report("a helper twice as fast takes a larger share of the tokens", b.best_s >= a.best_s, fmt("%.2f vs %.2f", b.best_s, a.best_s));
    }
    {   // [the first model: 80-85% of the tokens on the helper, measured best 77%/less] the hand-in keeps the helper's share moderate for equal cards
        auto in = model(8800, 40, 3, 24.0, 24.0);
        const dsx_out o = dsx_plan(in);
        report("equal cards with experts: the helper never holds most of the tokens", o.best_s <= 0.6, fmt("s %.2f", o.best_s));
    }
    {   // time grows with the pass length
        bool mono = true; double p1 = 0, p2 = 0;
        for (int64_t T : { 512, 1024, 4096, 16384 }) { const dsx_out o = dsx_plan(model(T)); mono &= o.t_one > p1 && o.best_split > p2; p1 = o.t_one; p2 = o.best_split; }
        report("one-card and split times grow with the tokens", mono);
    }
    {   // the KV of a long context read over the helper's link makes the helper's range dearer
        auto a = model(8000, 40, 40, 24.0, 6.0), b = a;
        for (auto & x : b.kv_b) { x = 2e9; }
        report("a KV cache the helper must read over its link raises the split's time", dsx_plan(b).best_split > dsx_plan(a).best_split);
    }
}

// ---- any number of cards: the balance's shares, the token counts, the live loop and the N-card planner ----------------------------------------------------

static double card_time(const dsb_card & c, double s, double T) { return c.k + s * T * c.a; }

static void test_nc_target() {
    printf("Testing the N-card shares (equal time per card):\n");
    for (int n = 2; n <= 6; ++n) {   // equal cards: an equal share each
        std::vector<dsb_card> c(n, dsb_card{ 10.0, 0.0 });
        const auto s = dsb_target(c, 8000, 0.02, n - 1);
        bool ok = true; for (double v : s) { ok &= std::fabs(v - 1.0 / n) < 1e-9; }
        report(fmt("%d equal cards: 1/%d each", n, n).c_str(), ok);
    }
    {   // a card half as fast: half the share of each of the others
        const auto s = dsb_target({ { 20.0, 0.0 }, { 10.0, 0.0 }, { 10.0, 0.0 } }, 8000, 0.02, 2);
        report("3 cards, one twice as slow: 20/40/40%", std::fabs(s[0] - 0.2) < 1e-9 && std::fabs(s[1] - 0.4) < 1e-9 && std::fabs(s[2] - 0.4) < 1e-9,
               fmt("%.3f %.3f %.3f", s[0], s[1], s[2]));
    }
    {   // hand-offs over a slow link make a card of the same compute take fewer tokens (the x4 card of 2x RTX 3090: 45%, not 50%)
        const auto s = dsb_target({ { 30.0 + 7.6, 0.0 }, { 30.0, 0.0 } }, 8000, 0.02, 1);
        report("2 equal GPUs, the helper's hand-offs 25% of its compute: about 44% for it", std::fabs(s[0] - 30.0 / 67.6) < 1e-9, fmt("%.3f", s[0]));
    }
    std::mt19937_64 rng(g_seed);
    long bad = 0; std::string first;
    for (long it = 0; it < g_iters; ++it) {   // random cards: every card with a share takes the same time, the shares add up to 1, the expert card keeps one
        const int n = 2 + (int) (rng() % 7), x = (int) (rng() % n);
        const double T = 256 + (double) (rng() % 60000);
        std::vector<dsb_card> c(n);
        for (auto & ci : c) { ci.a = 1.0 + (double) (rng() % 2000) / 10.0; ci.k = (double) (rng() % 4) == 0 ? (double) (rng() % 500000) : 0.0; }
        const double min_share = 0.02;
        const auto s = dsb_target(c, T, min_share, x);
        // the expert card held at its minimum share (its fixed cost alone is longer than the others' time) is outside the comparison: the others end together
        const bool x_min = s[x] <= min_share * 1.0001;
        double sum = 0.0, tmax = 0.0;
        for (int i = 0; i < n; ++i) {
            sum += s[i];
            if (s[i] < 0.0) { if (bad++ == 0) { first = fmt("negative share %.3f", s[i]); } }
            if (s[i] > 0.0 && !(i == x && x_min)) { tmax = std::max(tmax, card_time(c[i], s[i], T)); }
        }
        if (std::fabs(sum - 1.0) > 1e-9) { if (bad++ == 0) { first = fmt("shares add up to %.6f", sum); } }
        if (s[x] <= 0.0) { if (bad++ == 0) { first = "the expert card lost its range"; } }
        // every card with a share ends at the same time, except: the expert card held at its minimum, and at most one card that joined at the jump (it takes
        // what is left, at most min_share, and ends early)
        int early = 0;
        for (int i = 0; i < n; ++i) {
            if (s[i] <= 0.0 || card_time(c[i], s[i], T) >= tmax * (1.0 - 1e-6)) { continue; }
            if (i == x && x_min) { continue; }
            if (i != x && s[i] <= min_share * 1.0001) { ++early; continue; }
            if (bad++ == 0) { first = fmt("card %d ends at %.1f us, the others at %.1f", i, card_time(c[i], s[i], T), tmax); }
        }
        if (early > 1) { if (bad++ == 0) { first = fmt("%d cards end early", early); } }
        for (int i = 0; i < n; ++i) {   // a card left out would be the slowest even with the minimum share
            if (i != x && s[i] == 0.0 && c[i].a > 0.0 && card_time(c[i], min_share, T) < tmax * (1.0 - 1e-6)) {
                if (bad++ == 0) { first = fmt("card %d left out although %.0f%% of the tokens would take it %.1f us < %.1f", i, 100 * min_share, card_time(c[i], min_share, T), tmax); }
            }
        }
    }
    report("random cards: equal ends, shares add up to 1, nobody left out who would help", bad == 0, first);
    {   // a very slow card is left out; a card whose fixed cost alone is longer than the rest is left out
        const auto s1 = dsb_target({ { 1000.0, 0.0 }, { 10.0, 0.0 }, { 10.0, 0.0 } }, 8000, 0.02, 2);
        report("a card 100x slower than the others gets no tokens", s1[0] == 0.0 && std::fabs(s1[1] - 0.5) < 1e-9, fmt("%.3f %.3f %.3f", s1[0], s1[1], s1[2]));
        const auto s2 = dsb_target({ { 10.0, 1e9 }, { 10.0, 0.0 } }, 8000, 0.02, 1);
        report("a card whose KV reads alone take longer than the whole pass gets no tokens", s2[0] == 0.0 && s2[1] == 1.0, fmt("%.3f %.3f", s2[0], s2[1]));
    }
    {   // memory: a card takes no more than it holds, the others take the rest by their speeds (tokens of a pass and parts of a matrix alike)
        const auto s1 = dsb_target({ { 10.0, 0.0, 0.3 }, { 10.0, 0.0 } }, 8000, 0.02, -1);
        report("2 equal cards, one holds 30% of the job: 30/70%", s1.size() == 2 && std::fabs(s1[0] - 0.3) < 1e-9 && std::fabs(s1[1] - 0.7) < 1e-9);
        const auto s2 = dsb_target({ { 10.0, 0.0, 0.2 }, { 10.0, 0.0, 0.3 }, { 10.0, 0.0 } }, 8000, 0.02, -1);
        report("3 equal cards holding 20%, 30%, all: 20/30/50%", s2.size() == 3 && std::fabs(s2[0] - 0.2) < 1e-9 && std::fabs(s2[1] - 0.3) < 1e-9 && std::fabs(s2[2] - 0.5) < 1e-9);
        const auto s3 = dsb_target({ { 10.0, 0.0, 0.8 }, { 30.0, 0.0, 0.9 } }, 8000, 0.02, -1);
        report("memory that does not bind changes nothing: a 3x slower card takes 25%", s3.size() == 2 && std::fabs(s3[1] - 0.25) < 1e-9);
        report("cards that hold 40% and 50% and may not upload: the job does not fit, no shares", dsb_target({ { 10.0, 0.0, 0.4 }, { 10.0, 0.0, 0.5 } }, 8000, 0.02, -1).empty());
        report("a card that holds less than the smallest share and may not upload takes nothing", dsb_target({ { 10.0, 0.0, 0.01 }, { 10.0, 0.0 } }, 8000, 0.02, -1)[0] == 0.0);
    }
    {   // what it cannot hold comes over its link while the job runs
        const double T = 8000;
        const std::vector<dsb_card> hard = { { 10.0, 0.0, 0.25 }, { 20.0, 0.0 } };
        std::vector<dsb_card> fast = hard, slow = hard;
        fast[0].up = 2.0 * T;    // the whole job over the link in a fifth of the fast card's compute
        slow[0].up = 40.0 * T;   // ... in four times its compute
        const auto sh = dsb_target(hard, T, 0.02, -1), sf = dsb_target(fast, T, 0.02, -1), ss = dsb_target(slow, T, 0.02, -1);
        report("twice as fast, holds 25%, no upload: 25%, the pass takes the slow card's 75%", std::fabs(sh[0] - 0.25) < 1e-9);
        report("... a fast link: 2/3 as if it held everything (uploads end before its compute)", std::fabs(sf[0] - 2.0 / 3.0) < 1e-9, fmt("%.4f", sf[0]));
        report("... a slow link: 50%, it ends when its upload does, as late as the other card", std::fabs(ss[0] - 0.5) < 1e-9 &&
               std::fabs((ss[0] - 0.25) * slow[0].up - card_time(slow[1], ss[1], T)) < 1e-6 * T, fmt("%.4f", ss[0]));
        const double th = card_time(hard[1], sh[1], T), ts = card_time(slow[1], ss[1], T), tf = card_time(fast[1], sf[1], T);
        report("the pass: fast link < slow link < no upload", tf < ts && ts < th, fmt("%.0f %.0f %.0f us", tf, ts, th));
    }
    {   // a link at a quarter of the other card's
        const double T = 8000;
        std::vector<dsb_card> c = { { 10.0, 0.0, 0.0, 30.0 * T }, { 10.0, 0.0, 0.0, 120.0 * T } };   // equal compute, nothing held: every part comes over the link
        const auto s = dsb_target(c, T, 0.02, -1);
        report("equal cards that hold nothing, one link a quarter of the other: its part is a quarter of the other's (20/80%)", std::fabs(s[1] - 0.2) < 1e-9, fmt("%.3f", s[1]));
        c[0].up = c[1].up = 0.0; c[0].cap = c[1].cap = 1.0;
        const auto r = dsb_target(c, T, 0.02, -1);
        report("the same cards holding their parts: the link moves nothing, 50/50", std::fabs(r[1] - 0.5) < 1e-9);
    }
    {   // the matrices of a model cut over the cards (the joint device)
        report("matrix shares, two cards 2% apart: equal", dsb_matrix_shares({ 100.0, 102.0 }, {}, 0.01) == std::vector<double>({ 0.5, 0.5 }));
        const auto m1 = dsb_matrix_shares({ 100.0, 300.0 }, {}, 0.01);
        report("matrix shares, a card 3x slower: a quarter", std::fabs(m1[1] - 0.25) < 1e-9);
        const auto m2 = dsb_matrix_shares({ 100.0, 100.0 }, { 0.35, 1.0 }, 0.01);
        report("matrix shares, equal cards, one holds 35% of the model: 35/65", std::fabs(m2[0] - 0.35) < 1e-9 && std::fabs(m2[1] - 0.65) < 1e-9);
        const auto m3 = dsb_matrix_shares({ 100.0, 200.0, 0.0, 400.0 }, {}, 0.01);
        report("matrix shares, four cards, one not measured: 4/7, 2/7, 0, 1/7", std::fabs(m3[0] - 4.0 / 7) < 1e-9 && std::fabs(m3[1] - 2.0 / 7) < 1e-9 && m3[2] == 0.0 && std::fabs(m3[3] - 1.0 / 7) < 1e-9);
        report("matrix shares, cards that hold 40% and 45%: no cut", dsb_matrix_shares({ 100.0, 100.0 }, { 0.4, 0.45 }, 0.01).empty());
    }
}

static void test_nc_counts() {
    printf("Testing the token counts per card:\n");
    std::mt19937_64 rng(g_seed + 7);
    long bad = 0; std::string first;
    for (long it = 0; it < g_iters * 10; ++it) {
        const int n = 1 + (int) (rng() % 8), x = (int) (rng() % n);
        const int64_t T = 1 + (int64_t) (rng() % 40000), min_tok = 1 + (int64_t) (rng() % 600);
        std::vector<double> s(n);
        for (auto & v : s) { v = (rng() % 5) == 0 ? 0.0 : (double) (rng() % 1000) / 1000.0; }
        const auto c = dsb_counts(T, s, min_tok, x);
        int64_t sum = 0;
        for (int i = 0; i < n; ++i) {
            sum += c[i];
            if (c[i] < 0) { if (bad++ == 0) { first = "negative count"; } }
            if (i != x && c[i] > 0 && c[i] < min_tok) { if (bad++ == 0) { first = fmt("card %d: %lld tokens < %lld", i, (long long) c[i], (long long) min_tok); } }
        }
        if (sum != T) { if (bad++ == 0) { first = fmt("counts add up to %lld of %lld", (long long) sum, (long long) T); } }
        if (c[x] < std::min<int64_t>(min_tok, T)) { if (bad++ == 0) { first = fmt("expert card %lld tokens", (long long) c[x]); } }
    }
    report("counts add up to T, every range at least min_tok, the expert card one", bad == 0, first);
    const auto c = dsb_counts(10000, { 0.45, 0.55 }, 512, 1);
    report("45/55% of 10000 tokens: 4500 + 5500", c[0] == 4500 && c[1] == 5500, fmt("%lld %lld", (long long) c[0], (long long) c[1]));
    {   // whole steps: the pass of Qwen3.8 27B on two equal cards whose exact cut swung around the even one (us a token of CUDA1 and CUDA0 as measured)
        const double seen[3][2] = { { 617.4, 651.9 }, { 638.4, 612.2 }, { 619.5, 646.7 } };
        bool even = true, swung = false;
        for (const auto & m : seen) {
            const std::vector<double> sp = { 1.0 / m[0], 1.0 / m[1] };
            const auto q = dsb_counts_step(4096, sp, 512, 1, 128);
            even  = even && q[0] == 2048 && q[1] == 2048;
            swung = swung || dsb_counts(4096, sp, 512, 1)[0] != 2048;
        }
        report("equal cards, 4096 tokens in steps of 128: 2048 + 2048 from each of the three measured pairs", even && swung);
        const auto odd = dsb_counts_step(3226, { 1.0, 1.0 }, 512, 1, 128);
        report("3226 tokens: one card holds the odd rest, the cards at most a step apart", odd[0] + odd[1] == 3226 && (odd[0] % 128 == 0 || odd[1] % 128 == 0) && std::llabs(odd[0] - odd[1]) <= 128,
               fmt("%lld %lld", (long long) odd[0], (long long) odd[1]));
        const auto slow = dsb_counts_step(4096, { 1.0, 2.6 }, 512, 1, 128);
        report("a card 2.6 times slower (a power limit): 1152 + 2944", slow[0] == 1152 && slow[1] == 2944, fmt("%lld %lld", (long long) slow[0], (long long) slow[1]));
        const auto three = dsb_counts_step(4096, { 1.0, 1.0, 2.0 }, 512, 2, 128);
        report("three cards, one twice as fast: 1024 + 1024 + 2048", three[0] == 1024 && three[1] == 1024 && three[2] == 2048);
    }
    long late = 0; std::string which;
    bad = 0; first.clear();
    for (long it = 0; it < g_iters * 10; ++it) {   // any cards, any pass: no cut in whole steps with the same cards is done earlier
        const int n = 2 + (int) (rng() % 3), x = n - 1;
        const int64_t step = 2 + (int64_t) (rng() % 256), T = 1 + (int64_t) (rng() % 20000), min_tok = step * (1 + (int64_t) (rng() % 4));   // the minimum in whole steps, as in use (512 of 128)
        std::vector<double> sp(n);
        for (auto & v : sp) { v = 0.2 + (double) (rng() % 1000) / 1000.0; }
        const auto e = dsb_counts(T, sp, min_tok, x), q = dsb_counts_step(T, sp, min_tok, x, step);
        int64_t sum = 0;
        double t_q = 0.0;
        for (int i = 0; i < n; ++i) {
            sum += q[i];
            t_q = std::max(t_q, (double) q[i] / sp[i]);
            if ((e[i] == 0) != (q[i] == 0) || (i != x && q[i] > 0 && q[i] < min_tok)) { if (bad++ == 0) { first = fmt("card %d: %lld tokens, exact %lld, at least %lld", i, (long long) q[i], (long long) e[i], (long long) min_tok); } }
        }
        if (sum != T) { if (bad++ == 0) { first = fmt("%lld of %lld tokens", (long long) sum, (long long) T); } }
        for (int i = 0; i < n; ++i) {   // moving one step from any card to any other must not be done earlier
            for (int j = 0; j < n; ++j) {
                if (i == j || q[i] < step + min_tok || q[j] == 0) { continue; }   // every card keeps its minimum, the expert card too
                double t = 0.0;
                for (int k = 0; k < n; ++k) { t = std::max(t, (double) (q[k] + (k == j ? step : k == i ? -step : 0)) / sp[k]); }
                if (t < t_q * (1.0 - 1e-9)) { if (late++ == 0) { which = fmt("%d cards, %lld tokens, step %lld: %.1f, one step moved %.1f", n, (long long) T, (long long) step, t_q, t); } }
            }
        }
    }
    report("whole steps: the counts add up to T, the same cards take part, each its minimum", bad == 0, first);
    report("whole steps: no step moved to another card ends the pass earlier", late == 0, which);
}

// The live loop against made-up cards whose true per-token costs the balance does not know: it sees each pass's times (with noise) and moves the shares.
static void test_nc_loop() {
    printf("Testing the live balance loop (unknown cards, noisy times):\n");
    std::mt19937_64 rng(g_seed + 11);
    std::normal_distribution<double> noise(0.0, 0.01);
    long bad = 0, n_runs = 0; std::string first;
    for (long it = 0; it < g_iters; ++it) {
        const int n = 2 + (int) (rng() % 5), x = n - 1;
        const double T = 2000 + (double) (rng() % 30000);
        std::vector<double> c(n), hop(n, 0.0), k(n, 0.0);
        for (int i = 0; i < n; ++i) {
            c[i] = 400.0 + (double) (rng() % 1200);                                   // dense us per token, any card any speed
            if (i != x) { hop[i] = (double) (rng() % 300); k[i] = (double) (rng() % 3) == 0 ? (double) (rng() % 200000) : 0.0; }   // its link
        }
        std::vector<double> s(n, 1.0 / n);   // the start: an equal share per card
        double gap = 1.0;
        int passes = 0;
        for (int p = 0; p < 8; ++p) {
            const auto cnt = dsb_counts((int64_t) T, s, 64, x);
            std::vector<dsb_card> meas(n);
            std::vector<double> t(n, 0.0), sr(n, 0.0);
            for (int i = 0; i < n; ++i) {
                sr[i] = (double) cnt[i] / T;
                const double ci = c[i] * (1.0 + noise(rng));                          // what the stamps say: dense time over its tokens
                meas[i] = { ci + hop[i], k[i] };                                          // + the link costs the engine models from the probed rates
                t[i] = cnt[i] > 0 ? k[i] + (double) cnt[i] * (c[i] + hop[i]) : 0.0;    // the true time of the card in this pass
            }
            const auto target = dsb_target(meas, T, 0.02, x);
            s = sr;
            gap = dsb_step(s, target, t, p == 0, 0.03);
            ++passes;
            if (p >= 1 && gap < 0.03) { break; }
        }
        ++n_runs;
        if (gap >= 0.05) { if (bad++ == 0) { first = fmt("%d cards: still %.1f%% apart after %d passes", n, 100 * gap, passes); } }
    }
    report("any 2..6 cards: within 5% after at most 8 passes (the first jumps)", bad == 0, first);
    (void) n_runs;
}

static dsxn_in model_n(int64_t T, int n, int L = 40, int n_dense_first = 3) {
    dsxn_in in;
    in.T = T; in.L = L; in.x = n - 1;
    in.w.assign(L, 1.0); in.xf.assign(L, 0.6); in.E.assign(L, 800e6); in.kv_b.assign(L, 0.0); in.att_w.assign(L, 1.0 / L);
    in.lcard.assign(L, n - 1); in.lB.assign(L, 24.0);
    for (int il = 0; il < n_dense_first; ++il) { in.E[il] = 0.0; in.xf[il] = 0.0; }
    in.w_sum = L; in.c_base = 5.0 * L; in.att_tok = 0.0;
    in.b_in = in.b_out = 6144.0 * 4.0;
    in.rel.assign(n, 1.0); in.B.assign(n, 24.0);
    in.held.assign(n, std::vector<double>(L, 0.0));
    return in;
}

static void test_nc_plan() {
    printf("Testing the N-card planner:\n");
    {   // dense work only, no hand-offs: n equal cards take 1/n of one card's time
        bool ok = true; std::string why;
        for (int n = 2; n <= 6; ++n) {
            auto in = model_n(8000, n, 20, 20);
            in.b_in = in.b_out = 0.0;
            const auto o = dsxn_plan(in);
            ok &= std::fabs(o.t_split * n / o.t_one - 1.0) < 1e-6;
            if (!ok && why.empty()) { why = fmt("%d cards: %.0f vs %.0f / %d", n, o.t_split, o.t_one, n); }
        }
        report("n equal cards, dense work only: 1/n of one card's time", ok, why);
    }
    {   // the dense split alone in its two forms, half of the layers homed on a card of 0.43 the speed (DeepSeek V4, 280 + 100 W): a short pass is bound by the uploads and runs at home, where
        // a part of the experts lies already; a long one by the compute and runs on the faster card. The price is the chosen form's
        auto in = model_n(441, 2);
        in.rel = { 0.43, 1.0 };
        std::vector<int> home(in.L, 1);
        for (int il = 0; il < in.L; ++il) { if (il % 2 == 0) { home[il] = 0; } in.held[home[il]][il] = 0.3; }
        const auto t_of = [&](const std::vector<int> & h) { auto q = in; q.home = h; const auto f = dsxn_att_pos(q, { 0.3, 0.7 }); double t = 0.0; for (int il = 0; il < q.L; ++il) { t += dsxn_layer_us(q, il, { 0.3, 0.7 }, f); } return t; };
        double t = 0.0;
        bool ok = dsxn_split_home(in, home, { 0.3, 0.7 }, t) && std::fabs(t - t_of(home)) < 1e-6 && t < 0.9 * t_of({});
        in.T = 200000;
        ok &= !dsxn_split_home(in, home, { 0.3, 0.7 }, t) && std::fabs(t - t_of({})) < 1e-3 && t < t_of(home);
        ok &= !dsxn_split_home(in, std::vector<int>(in.L, 1), { 0.3, 0.7 }, t);   // every layer at home on the expert card: one form
        report("the dense split alone: experts at home in short passes, on the expert card in long ones", ok);
    }
    {   // an unsplit pass runs each layer on the card that holds it: half of them on a card of a third of the speed (NemoChonk Flash 12.7k at 280 + 100 W:
        // planned at 5.1 s against the split's 6.2, measured 23.3 against 12.0). Timed, its compute per token holds the slow card's layers already
        auto in = model_n(12707, 2);
        in.rel = { 0.34, 1.0 };
        for (int il = 0; il < in.L; il += 2) { in.lcard[il] = 0; }
        const auto o = dsxn_plan(in);
        const double one = in.c_base * (double) in.T, want = 0.5 * one + 0.5 * one / 0.34;
        report("an unsplit pass: each layer at the speed of its own card", std::fabs(o.t_one / want - 1.0) < 1e-6 && o.t_split < o.t_one, fmt("one %.0f, wanted %.0f, split %.0f", o.t_one, want, o.t_split));
        auto t = in;
        dsxn_timed_compute(t, want / (double) in.T, 0.0, false);
        const auto ot = dsxn_plan(t);
        report("a timed unsplit pass gives the same plan", std::fabs(ot.t_one / o.t_one - 1.0) < 1e-6 && std::fabs(ot.t_split / o.t_split - 1.0) < 1e-6, fmt("one %.0f, split %.0f", ot.t_one, ot.t_split));
        auto e = in;
        e.rel = { 1.0, 1.0 };
        const double c0 = e.c_base;
        dsxn_timed_compute(e, c0, 0.0, true);
        report("equal cards: the timed compute stays", std::fabs(e.c_base / c0 - 1.0) < 1e-9);
    }
    {   // more equal cards never make the split slower
        bool mono = true; double prev = 1e300;
        for (int n = 2; n <= 6; ++n) { const auto o = dsxn_plan(model_n(8000, n)); mono &= o.t_split <= prev * (1.0 + 1e-9); prev = o.t_split; }
        report("one more equal card never makes the split slower", mono);
    }
    {   // a card on a slow link takes fewer tokens than one of the same compute on a fast link; the expert card (no hand-offs) the most
        auto in = model_n(8000, 3);
        in.B = { 6.0, 24.0, 24.0 };
        const auto o = dsxn_plan(in);
        report("3 cards, one on a 4x slower link: fewer tokens than its twin", o.s[0] < o.s[1] && o.s[1] < o.s[2], fmt("%.3f %.3f %.3f", o.s[0], o.s[1], o.s[2]));
    }
    {   // a faster card takes more tokens than its twin on the same link
        auto in = model_n(8000, 3);
        in.rel = { 2.0, 1.0, 1.0 };
        const auto o = dsxn_plan(in);
        report("3 cards, one twice as fast: more tokens than its twin", o.s[0] > o.s[1], fmt("%.3f %.3f %.3f", o.s[0], o.s[1], o.s[2]));
    }
    {   // a card with almost no compute gets no tokens and the split is no slower than without it
        auto in = model_n(8000, 3);
        in.rel = { 0.001, 1.0, 1.0 };
        const auto o = dsxn_plan(in), o2 = dsxn_plan(model_n(8000, 2));
        report("a card 1000x slower is left out: same time as the other two alone", o.s[0] == 0.0 && std::fabs(o.t_split / o2.t_split - 1.0) < 1e-6,
               fmt("%.3f, %.0f vs %.0f", o.s[0], o.t_split, o2.t_split));
    }
    {   // dense split + experts (dsxn_layer_x_us): every expert on the expert card is the dense split alone
        auto in = model_n(8000, 2);
        const auto o = dsxn_plan(in);
        const double t0 = dsxn_split_x_us(in, o.s, { 0.0, 1.0 });
        report("experts all on the expert card: the dense split alone's time", std::fabs(t0 / o.t_split - 1.0) < 1e-9, fmt("%.0f vs %.0f", t0, o.t_split));
    }
    {   // two equal cards, experts held on both (no uploads), cheap hand-offs: half the experts on the helper cuts the pass; the shares are even
        auto in = model_n(8000, 2);
        in.held.assign(2, std::vector<double>(in.L, 1.0));
        in.b_in = in.b_out = 0.0;
        const auto o = dsxn_plan(in);
        const auto fx = dsxn_expert_shares(in);
        const double tx = dsxn_split_x_us(in, o.s, fx);
        report("equal cards, experts held on both: even shares, the pass faster than the dense split alone", std::fabs(fx[0] - 0.5) < 1e-9 && tx < 0.9 * o.t_split && dsxn_split_best_us(in, o) == tx,   // the pass planner's price is the split as it runs
              
               fmt("fx %.2f, %.0f vs %.0f", fx[0], tx, o.t_split));
    }
    {   // the helper holds none of the experts and its link is slow: its share is small and the experts on it gain nothing worth a mode
        auto in = model_n(2000, 2);
        in.held[1].assign(in.L, 1.0);
        in.B = { 2.0, 24.0 };
        const auto o = dsxn_plan(in);
        const auto fx = dsxn_expert_shares(in);
        const double tx = dsxn_split_x_us(in, o.s, fx);
        report("helper on a slow link without the experts: small share, no real gain", fx[0] < 0.2 && tx > 0.95 * o.t_split && dsxn_split_best_us(in, o) == std::min(tx, o.t_split), fmt("fx %.2f, %.0f vs %.0f", fx[0], tx, o.t_split));
    }
    {   // whole layers: the helper holds the experts of half the layers, a slow link: it takes those (no uploads), not the others
        auto in = model_n(8000, 2);
        in.b_in = in.b_out = 0.0;
        // each card holds the experts of every other layer (the residency the user recalled: "stickier to cards"); a layer stays on the card that holds it.
        // The pass runs its layers in order, so a layer moved gains only what its card would upload or compute slower, not overlap.
        in.held.assign(2, std::vector<double>(in.L, 0.0));
        for (int il = 0; il < in.L; ++il) { in.held[0][il] = il % 2 ? 1.0 : 0.0; in.held[1][il] = il % 2 ? 0.0 : 1.0; }
        in.B = { 0.5, 24.0 };
        const auto o = dsxn_plan(in);
        const auto lo = dsxn_split_layers_us(in, o.s);
        bool only_held = lo.K > 0;
        for (int k = 0; k < lo.K; ++k) { only_held = only_held && in.held[0][lo.order[k]] == 1.0; }
        report("whole layers on a slow link: the helper takes only layers it holds, and the pass is faster", only_held && lo.t < o.t_split,
               fmt("K %d, %.0f vs %.0f", lo.K, lo.t, o.t_split));
        const auto l0 = dsxn_split_layers_us(model_n(8000, 2), dsxn_plan(model_n(8000, 2)).s);
        report("whole layers, the helper holds nothing on its link: never slower than the dense split alone", l0.t <= dsxn_plan(model_n(8000, 2)).t_split + 1e-6,
               fmt("K %d", l0.K));
    }
    {   // which split mode a call runs (dsf_split_mode): modes alone / + experts fraction / + experts whole layers. GLM-5.3 12k: 981 us/token alone, 788 fraction
        bool ok = true; std::string why;
        auto chk = [&](const char * name, int got, int want) { if (got != want) { ok = false; if (why.empty()) { why = fmt("%s: got %d", name, got); } } };
        const std::vector<bool> all = { true, true, true }, nox = { true, false, false };
        chk("nothing measured, ratios 1 / 0.80 / 0.75: layers",     dsf_split_mode({ -1, -1, -1 }, { 0, 0, 0 }, { 1, 0.80, 0.75 }, all).mode, 2);
        chk("nothing measured, ratios 1 / 1.1 / 1.2: alone",        dsf_split_mode({ -1, -1, -1 }, { 0, 0, 0 }, { 1, 1.1, 1.2 }, all).mode, 0);
        chk("modes not allowed: alone",                             dsf_split_mode({ -1, -1, -1 }, { 0, 0, 0 }, { 1, 0.80, 0.75 }, nox).mode, 0);
        chk("alone measured 12.2 s, ratio 0.80: fraction",          dsf_split_mode({ 12.2e6, -1, -1 }, { 1e10, 0, 0 }, { 1, 0.80, -1 }, all).mode, 1);
        chk("fraction measured slower than alone: alone",           dsf_split_mode({ 10e6, 11e6, -1 }, { 1e10, 1e10, 0 }, { 1, 0.80, -1 }, all).mode, 0);
        chk("fraction measured 9 s, layers never, ratio 0.70: layers", dsf_split_mode({ 12e6, 9e6, -1 }, { 1e10, 1e10, 0 }, { 1, 0.80, 0.70 }, all).mode, 2);
        chk("only fraction measured, 12 s, ratio 1.2: alone",       dsf_split_mode({ -1, 12e6, -1 }, { 0, 1e10, 0 }, { 1, 1.20, -1 }, all).mode, 0);
        const dsf_xmode m = dsf_split_mode({ 12.2e6, -1, -1 }, { 1e10, 0, 0 }, { 1, 0.80, -1 }, all);
        chk("the unmeasured mode is the measured one x the ratio",  std::fabs(m.mu[1] - 9.76e6) < 1.0, true);
        report("split mode pick over the combinations, from the models and the plan's ratios", ok, why);
    }
    {   // the KV of a long context read over the links raises the split's time
        auto a = model_n(8000, 2), b = a;
        b.lcard.assign(b.L, 0);
        for (auto & v : b.kv_b) { v = 2e9; }
        report("KV caches read over the links raise the split's time", dsxn_plan(b).t_split > dsxn_plan(a).t_split);
    }
    {   // two cards: the same shape as the two-card search (a helper on a 4x slower link takes under half)
        auto in = model_n(8000, 2);
        in.B = { 6.0, 24.0 };
        const auto o = dsxn_plan(in);
        report("2 cards, the helper on a 4x slower link: under half of the tokens", o.s[0] < 0.5 && o.s[0] > 0.0, fmt("%.3f", o.s[0]));
    }
    {   // hand-offs that block the host (ggml's fallback copy drains both cards, Vulkan between two devices): each crossing costs its measured time on top,
        // nothing overlaps it. MiMo 11k on two Vulkan cards: split 13.5-16.5 s against one card 11.0 s; priced in stream order the split was 0.91 x one
        auto a = model_n(11011, 2, 48);
        const auto oa = dsxn_plan(a);
        auto b = a;
        b.xb_a = 20000.0; b.xb_b = 1.0 / 4e3;   // 20 ms a crossing, 4 GB/s through the host
        const auto ob = dsxn_plan(b);
        report("hand-offs in stream order: the split beats one card", oa.t_split < oa.t_one, fmt("%.0f vs %.0f", oa.t_split, oa.t_one));
        report("blocking hand-offs: the split is slower than one card", ob.t_split > ob.t_one, fmt("%.0f vs %.0f", ob.t_split, ob.t_one));
        report("blocking hand-offs leave one card's time alone", ob.t_one == oa.t_one);
        auto c = b;
        c.xb_a = 0.0; c.xb_b = 0.0;
        report("no blocking measured: the plan of a pair in stream order", dsxn_plan(c).t_split == oa.t_split && dsxn_plan(c).s == oa.s);
    }
    {   // a blocking hand-off drains the expert card, and with it the expert uploads queued for the layers ahead (they share its backend,
        // llama_moe_cache_link_backends_fork): the uploads stop running ahead of the compute and add to the layer. Two Vulkan cards, split minus
        // one card against the stream's upload: MiMo 11k 4.2 / 4.0 s, GLM 12k 4-5 / 4.0, qni4 2.3 / 1.7, qni3 2.2 / 1.3 (the copies' bytes alone left GLM at 0.77)
        auto a = model_n(12434, 2, 48);
        for (auto & h : a.held) { for (auto & v : h) { v = 0.5; } }   // half of every layer's experts held: 400 MB a layer to upload
        auto b = a;
        b.xb_b = 1.0 / 40e3;   // copies that block but cost little (40 GB/s)
        const auto oa = dsxn_plan(a), ob = dsxn_plan(b);
        double U = 0.0;
        for (int il = 0; il < a.L; ++il) { U += a.E[il] * (1.0 - a.held[a.x][il]) / (a.B[a.x] * 1e3); }
        report("blocking hand-offs: the split pays its expert uploads on top", ob.t_split >= oa.t_split + 0.9 * U, fmt("%.0f vs %.0f + %.0f", ob.t_split, oa.t_split, U));
        report("blocking hand-offs and uploads: one card is faster", ob.t_split > ob.t_one && oa.t_split < oa.t_one, fmt("%.0f / %.0f / %.0f", oa.t_split, ob.t_split, ob.t_one));
        auto c = b;
        for (auto & h : c.held) { for (auto & v : h) { v = 1.0; } }   // every expert held: nothing to upload
        const auto oc = dsxn_plan(c);
        report("blocking hand-offs, nothing to upload: the split still pays", oc.t_split < oc.t_one, fmt("%.0f vs %.0f", oc.t_split, oc.t_one));
    }
    {   // causal attention: a token attends to the cells before it, so a pass's later tokens cost more. The ranges go in card order with the expert card last
        // (llama-dsplit-fork.cpp g_card_order), its range is the costliest; priced at the pass's average the shares were even and the split looked faster
        // (GLM 12k on two Vulkan cards: attention 74% of the compute, the plan said split 0.98 x one card, measured 1.19)
        auto a = model_n(8000, 2);
        a.c_base = 1.0 * a.L; a.att_tok = 400.0;   // attention-bound: 400 us a token at the pass's middle against 40 of matmuls
        for (auto & h : a.held) { for (auto & v : h) { v = 1.0; } }   // nothing to upload: the compute decides
        auto b = a;
        b.c0 = 0.0;   // a fresh prompt: the first token sees no cells, the last 8000
        const auto oa = dsxn_plan(a), ob = dsxn_plan(b);
        report("attention by position: the last range (the expert card) takes fewer tokens", ob.s[1] < oa.s[1] - 0.05, fmt("%.3f vs %.3f", ob.s[1], oa.s[1]));
        report("attention by position: the split costs more than at the pass's average", ob.t_split > oa.t_split, fmt("%.0f vs %.0f", ob.t_split, oa.t_split));
        report("attention by position: one card's time is the same", ob.t_one == oa.t_one);
        auto c = b;
        c.c0 = 1e9;   // a pass at the end of a long context: every token sees about the same cells
        const auto oc = dsxn_plan(c);
        report("attention by position, long context: the shares of the average", std::fabs(oc.s[1] - oa.s[1]) < 1e-3, fmt("%.4f vs %.4f", oc.s[1], oa.s[1]));
    }
}

// The expert shares of a pass-size bucket with nothing stored yet (qni4-i -19%): the four readers of the per-bucket shares each had their own
// default for a missing bucket; three read 0 (every expert on the expert card, the helper idle) while a new bucket starts from the expert trial's shares in
// force. A read before the bucket exists must give what the bucket is created with: one function for both (llama_dsplit_f_fresh_fork), one reader in the
// engine (dsplit_f_of); the source check below keeps new per-pass lookups from adding a default of their own.
static void test_f_fresh() {
    printf("expert shares of a bucket with nothing stored:\n");
    const auto eq = [](const std::vector<double> & a, const std::vector<double> & b) {
        if (a.size() != b.size()) { return false; }
        for (size_t i = 0; i < a.size(); ++i) { if (std::fabs(a[i] - b[i]) > 1e-12) { return false; } }
        return true;
    };
    report("3 cards, trial shares 0.2 and 0.1: the expert card takes the rest", eq(llama_dsplit_f_fresh_fork(3, { 0.2, 0.1 }), { 0.2, 0.1, 0.7 }));
    report("2 cards, no trial yet: every expert on the expert card", eq(llama_dsplit_f_fresh_fork(2, {}), { 0.0, 1.0 }));
    report("2 cards, trial shares for 3 cards: not used", eq(llama_dsplit_f_fresh_fork(2, { 0.3, 0.1 }), { 0.0, 1.0 }));
    report("no cards: nothing", llama_dsplit_f_fresh_fork(0, { 0.3 }).empty());
    std::mt19937 rng(g_seed);
    bool ok = true;
    for (long it = 0; it < g_iters && ok; ++it) {   // any trial: shares sum to 1, each in [0, 1], the helpers' as the trial's
        const size_t n = 2 + rng() % 4;
        std::vector<double> t(n - 1);
        double sum = 0.0;
        for (auto & x : t) { x = (rng() % 1000) / 1000.0 / (double) n; sum += x; }
        const auto f = llama_dsplit_f_fresh_fork(n, t);
        double fs = 0.0;
        for (size_t i = 0; i < n; ++i) { fs += f[i]; ok = ok && f[i] >= 0.0 && f[i] <= 1.0 && (i + 1 == n || f[i] == t[i]); }
        ok = ok && std::fabs(fs - 1.0) < 1e-9;
    }
    report("any trial: shares sum to 1, helpers keep the trial's", ok);
    // the engine: every per-pass lookup of the shares goes through dsplit_f_of (a lookup of its own brings a default of its own)
    std::string src;
    {
        std::string path = __FILE__;
        path = path.substr(0, path.rfind('/') + 1) + "../src/llama-dsplit-fork.cpp";
        FILE * fp = fopen(path.c_str(), "r");
        if (fp) { char buf[65536]; size_t n; while ((n = fread(buf, 1, sizeof buf, fp)) > 0) { src.append(buf, n); } fclose(fp); }
    }
    int bad = 0;
    std::string fn, where;
    for (size_t pos = 0, nl; pos < src.size(); pos = nl + 1) {
        nl = src.find('\n', pos);
        if (nl == std::string::npos) { nl = src.size(); }
        const std::string line = src.substr(pos, nl - pos);
        if (!line.empty() && line[0] != ' ' && line[0] != '}' && line[0] != '/' && line.find('(') != std::string::npos) { fn = line; }
        if (line.find("g_bal.find(dsplit_bucket_of(n_tokens))") != std::string::npos && fn.find("dsplit_f_of(") == std::string::npos) {
            bad++; where += "\n      in " + fn.substr(0, 90);
        }
    }
    report("source read", !src.empty());
    report("no per-pass share lookup outside dsplit_f_of", bad == 0, fmt("%d%s", bad, where.c_str()));
    // bug-log 52 class (a fork feature that reads its switch past the --fork off gate): the dense split's switch has one reader, dsplit_opt, and it answers
    // "0" under --fork off (the off mode skips the per-call hooks that place the copies: copies laid out at load stayed without memory)
    {
        int n_raw = 0; size_t at_raw = std::string::npos;
        for (size_t at = src.find("llama_moe_get_opt(\"dense-split\")"); at != std::string::npos; at = src.find("llama_moe_get_opt(\"dense-split\")", at + 1)) { n_raw++; at_raw = at; }
        const size_t f0 = src.find("const char * dsplit_opt() {");
        const size_t f1 = f0 == std::string::npos ? f0 : src.find("\n}\n", f0);
        const bool in_gate = n_raw == 1 && f0 != std::string::npos && at_raw > f0 && at_raw < f1;
        const bool off_first = f0 != std::string::npos && src.substr(f0, f1 - f0).find("\"fork-off\"") != std::string::npos &&
                               src.substr(f0, f1 - f0).find("\"fork-off\"") < src.substr(f0, f1 - f0).find("\"dense-split\"");
        report("the dense-split switch is read in dsplit_opt only (one reader), and --fork off answers there first", in_gate && off_first,
               fmt("%d raw reads, in the gate %d, fork-off first %d", n_raw, (int) in_gate, (int) off_first));
    }
}

// --moe staging=0: the dense split takes a prompt call from its one-card path only when the call streams into the cache's blocks (its experts come from that stream).
// Qwen3.8 IQ3_S, 2442 tokens, 2 x 3090: it took a prompt chain call, its experts became plain graph inputs, every expert of every layer was copied when its
// layer came up (50 GB at 15.9 GB/s): 3.0 s against the chain's 2.45 (742 against 997 prompt t/s).
// The planner considers the split only for a context whose graph can take token ranges.
// Qwen4 16k with the MTP draft, 2 x 3090 (bug-log 60, rows 46029/46030): the context keeps recurrent state per sequence for the draft's rollback, the
// builder refuses ranges for it, the planner did not know: it chose the split (predicted 0.80 s), filled the copies, streamed 8.29 GB of experts to the expert
// card, and the graph ran without ranges: 3.6-3.8 s a pass against 2.6 s on one card, on every request.
static void test_ctx_can_range() {
    printf("the split is planned only for a context that can take ranges:\n");
    report("a plain context: yes", llama_dsplit_ctx_refusal_fork(0, 0, false) == nullptr);
    report("recurrent state kept per sequence (an MTP draft's rollback): no (the failure)", llama_dsplit_ctx_refusal_fork(1, 0, false) != nullptr);
    report("an adapter loaded: no", llama_dsplit_ctx_refusal_fork(0, 1, false) != nullptr);
    // the state count planner and builder weigh (llama_dsplit_rs_seq_fork): DeepSeek-V4.1 with DSpark was refused although its compressors run
    // joined on the layer's card
    report("replay rollback, recurrent parts joined (Qwen4 / Qwen3.5 MoE with MTP): yes", llama_dsplit_ctx_refusal_fork(llama_dsplit_rs_seq_fork(8, true, true, false), 0, false) == nullptr);
    report("replay rollback, a builder that does not join them: no", llama_dsplit_ctx_refusal_fork(llama_dsplit_rs_seq_fork(8, true, false, false), 0, false) != nullptr);
    report("snapshot rollback, state only in the joined attention (DeepSeek-V4.1 with DSpark): yes", llama_dsplit_ctx_refusal_fork(llama_dsplit_rs_seq_fork(8, false, false, true), 0, false) == nullptr);
    report("snapshot rollback, state only in the joined attention and output convs (Inkling 2 with copying, 2026-12-27): yes", llama_dsplit_ctx_refusal_fork(llama_dsplit_rs_seq_fork(16, false, false, true), 0, false) == nullptr);
    report("snapshot rollback, any other builder: no", llama_dsplit_ctx_refusal_fork(llama_dsplit_rs_seq_fork(8, false, true, false), 0, false) != nullptr);
    report("the attention in parts on several cards: no", llama_dsplit_ctx_refusal_fork(0, 0, true) != nullptr);
    std::string dsp, gr;
    for (auto pr : { std::make_pair("../src/llama-dsplit-fork.cpp", &dsp), std::make_pair("../src/llama-graph.cpp", &gr) }) {
        std::string path = __FILE__;
        path = path.substr(0, path.rfind('/') + 1) + pr.first;
        if (FILE * f = fopen(path.c_str(), "rb")) { char buf[65536]; size_t n; while ((n = fread(buf, 1, sizeof buf, f)) > 0) { pr.second->append(buf, n); } fclose(f); }
    }
    report("the planner asks it before its pick (llama_dsplit_decide_fork)", dsp.find("llama_dsplit_ctx_refusal_fork(") != std::string::npos);
    report("the graph builder asks the same rule (ds_plan)", gr.find("llama_dsplit_ctx_refusal_fork(") != std::string::npos);
}

// llm_arch_caps_fork (llama-arch.cpp) against the graph files: a builder with token ranges (ds_plan) or a layer window (llama_lm_window_fork) is in the table and a
// builder without them is not.: two kept-by-hand lists left NemoChonk out, the planner still planned a split for it and nothing said so.
static std::string read_src(const std::string & rel) {
    std::string path = __FILE__, out;
    path = path.substr(0, path.rfind('/') + 1) + rel;
    if (FILE * f = fopen(path.c_str(), "rb")) { char buf[65536]; size_t n; while ((n = fread(buf, 1, sizeof buf, f)) > 0) { out.append(buf, n); } fclose(f); }
    return out;
}

static void test_arch_caps() {
    printf("the split table says what the graph files have:\n");
    const std::string arch = read_src("../src/llama-arch.cpp"), model = read_src("../src/llama-model.cpp"), dsp = read_src("../src/llama-dsplit-fork.cpp");
    const size_t t0 = arch.find("uint32_t llm_arch_caps_fork("), t1 = arch.find("\n}\n", t0);
    report("the table is there", t0 != std::string::npos && t1 != std::string::npos);
    if (t0 == std::string::npos || t1 == std::string::npos) { return; }
    const std::string table = arch.substr(t0, t1 - t0);
    const size_t both_end = table.find("FORK_CAP_RANGES | FORK_CAP_LAYERS");
    int n_files = 0;
    const std::string dir = std::string(__FILE__).substr(0, std::string(__FILE__).rfind('/') + 1) + "../src/models";
    for (const auto & e : std::filesystem::directory_iterator(dir)) {
        if (e.path().extension() != ".cpp") { continue; }
        std::string src = read_src("../src/models/" + e.path().filename().string());
        if (e.path().filename() == "inkling2-loop.cpp") { src += read_src("../src/models/inkling2.cpp"); }   // its graph derives from that file's
        if (e.path().filename() == "qwen35.cpp" && src.find("std::make_unique<llama_model_qwen35moe::graph>(params)") != std::string::npos) { src += read_src("../src/models/qwen35moe.cpp"); }   // its split graph is that file's
        // the declaration line has "(int n_layer": only a call counts
        const bool ranges = src.find("ds_plan(") != std::string::npos;
        bool layers = false;
        for (size_t p = 0; (p = src.find("llama_lm_window_fork(", p)) != std::string::npos; p += 21) { layers = layers || src.compare(p + 21, 4, "int ") != 0; }
        // the model's struct from its loader, its architectures from the switch in llama-model.cpp
        const size_t m0 = src.find("void llama_model_");
        if (m0 == std::string::npos) { continue; }
        const std::string cls = src.substr(m0 + 5, src.find("::", m0) - m0 - 5);
        const size_t at = model.find("return new " + cls + "(params);");
        if (at == std::string::npos) { continue; }
        const size_t c = model.rfind("case LLM_ARCH_", at);
        const std::string name = model.substr(c + 5, model.find(':', c) - c - 5);
        const size_t in = std::min(table.find(name + ":"), table.size());
        const bool t_ranges = in < table.size(), t_layers = in < both_end;
        // a window in the graph file that the table leaves off needs its reason on the line (OLMoE: wrong answers)
        const bool said = t_ranges && table.substr(in, table.find('\n', in) - in).find("//") != std::string::npos;
        n_files++;
        if (ranges != t_ranges || (layers != t_layers && !said)) {
            report((name + ": the table and " + e.path().filename().string()).c_str(), false, fmt("file ranges %d layers %d, table %d %d", ranges, layers, t_ranges, t_layers));
        }
    }
    report("Gemma 4 31B splits; the 26B (128 experts), E4B (per-layer embeddings, 18 of 42 layers read another's KV) do not",
           llama_dsplit_gemma4_ranges_fork(0, 0, 60, 60) && !llama_dsplit_gemma4_ranges_fork(128, 0, 30, 30) && !llama_dsplit_gemma4_ranges_fork(0, 256, 24, 42) &&
           !llama_dsplit_gemma4_ranges_fork(0, 0, 24, 42));
    report("graph files compared with the table", n_files > 100, fmt("%d files", n_files));
    const size_t b0 = dsp.find("void llama_dsplit_mirror_build_fork("), g0 = dsp.find("g_sets[&model]", b0), c0 = dsp.find("!(caps & 1)) {\n        return;", b0);
    report("no planner entry before the table is asked", b0 != std::string::npos && c0 != std::string::npos && c0 < g0);
    const size_t rot = model.find("\n    load_tensors_hadamard();"), cop = model.find("\n    llama_dsplit_mirror_build_fork(*this);");
    report("the rotations are loaded before the copies take them over (Bonsai 27B split: perplexity 99196 for 1.577)", rot != std::string::npos && cop != std::string::npos && rot < cop);
    const size_t G = (size_t) 1 << 30;
    {   // GLM 5.4 on two cards, 12k prompts, the passes as they ran: context, tokens, us a token on the second and on the expert card
        const double X[5] = { 2496, 5696, 9406, 3200, 9406 }, T[5] = { 4992, 1408, 6012, 6400, 6012 }, c1[5] = { 7489, 8351, 9707, 8409, 10104 }, c0[5] = { 1744, 2330, 2919, 1965, 3038 };
        std::vector<dsb_cost_pt> a, b;
        double lag = 0.0, pos = 0.0;
        for (int i = 0; i < 5; ++i) {
            const double best = c0[i] / (c0[i] + c1[i]);
            if (i > 2) {
                const double ca = dsb_cost_at(a, X[i], 0.0), cb = dsb_cost_at(b, X[i], 0.0);
                lag = std::max(lag, std::fabs(c0[i - 1] / (c0[i - 1] + c1[i - 1]) - best)); pos = std::max(pos, std::fabs(cb / (ca + cb) - best));
            }
            a.push_back({ X[i], c1[i], T[i] }); b.push_back({ X[i], c0[i], T[i] });
        }
        report("the token share at the pass's own position: the second request's passes within 1.5 points of their best, the last pass's share misses by over 4 (GLM 5.4)", pos < 0.015 && lag > 0.04);
        report("one pass measured: the probe's slope carries its cost along the prompt; no slope: the cost stays", std::fabs(dsb_cost_at({ { 2496, 1744, 4992 } }, 9406, 0.2) - 3126.0) < 1.0 &&
               dsb_cost_at({ { 2496, 1744, 4992 } }, 9406, 0.0) == 1744.0 && dsb_cost_at({}, 100, 1.0) == 0.0);
    }
    {   // a window of 128 cells beside a full-attention layer: us a token
        const auto us_at = [](int64_t p) { return 2.0 * (double) std::min<int64_t>(p, 128) + 0.01 * (double) p; };
        att_sums A; A.grow(512, us_at);
        double by_hand = 0.0; for (int64_t p = 0; p < 256; ++p) { by_hand += us_at(p); }
        report("attention summed token by token: exact over the bend, where the price at the mean position is over 25% high", std::fabs(A.us(0, 256) - by_hand) < 1e-6 && 256.0 * us_at(128) > 1.25 * by_hand &&
               std::fabs(A.us(0, 100) + A.us(100, 512) - A.us(0, 512)) < 1e-6 && A.us(300, 300) == 0.0);
    }
    report("a dense model's copies of 7 in a pool of 12 GiB: with a pass of 2 yes, with one of 6 no", split_copies_fit_fork(7*G, 12*G, true, 2*G, 2) && !split_copies_fit_fork(7*G, 12*G, true, 6*G, 2));
    report("copies beside experts, no fixed share of the pool: GLM 5.4 on two 24 GB cards may split (7722 MiB, room 12660, pass 4382), Ergo's copies do not fit (10466, room 7090)",
           split_copies_fit_fork(7722, 12660, false, 4382, 2) && split_copies_fit_fork(6910, 12461, false, 4634, 2) && !split_copies_fit_fork(10466, 7090, false, 4000, 2));
    report("copies beside experts that leave less than an nth of the largest pass on n cards cannot win", split_copies_fit_fork(7, 12, false, 10, 2) && !split_copies_fit_fork(8, 12, false, 10, 2) && split_copies_fit_fork(8, 12, false, 10, 3));
    bool old_ok = true;   // what half of the pool allowed is allowed still, whatever the pass: longer than the card holds (a small card), or not measured (0)
    for (size_t cap = 2; cap <= 40; ++cap) { for (size_t b = 1; b <= cap / 2; ++b) { for (size_t pass = 0; pass <= 3 * cap; ++pass) { old_ok = old_ok && split_copies_fit_fork(b, cap, false, pass, 2); } } }
    report("copies up to half of the pool fit as before, with a pass longer than the pool or not measured too", old_ok && !split_copies_fit_fork(7, 12, false, 0, 2) && !split_copies_fit_fork(7, 12, false, 30, 2));
    report("a rotated weight's copy gets its rotation (Bonsai 27B: wrong answers without)", dsp.find("model.hdmd.rot[pr.second] = t;") != std::string::npos);
    report("a model without the code is told so at load", dsp.find("the two-card split is not implemented for") != std::string::npos);
}

static void test_may_take_call() {
    printf("the split takes a call from its one-card path:\n");
    report("staged: any call", llama_dsplit_may_take_call_fork(false, false) && llama_dsplit_may_take_call_fork(false, true));
    report("staging=0, a stream call: yes", llama_dsplit_may_take_call_fork(true, true));
    report("staging=0, a chain or decode chain call: no (the failure)", !llama_dsplit_may_take_call_fork(true, false));
    std::string src;
    {
        std::string path = __FILE__;
        path = path.substr(0, path.rfind('/') + 1) + "../src/llama-moecache-fork.cpp";
        FILE * fp = fopen(path.c_str(), "r");
        if (fp) { char buf[65536]; size_t n; while ((n = fread(buf, 1, sizeof buf, fp)) > 0) { src.append(buf, n); } fclose(fp); }
    }
    const size_t a = src.find("\nbool llama_moe_cache_pp_yield_fork(");
    const size_t b = a == std::string::npos ? a : src.find("\n}\n", a);
    report("the engine's yield asks it", b != std::string::npos && src.substr(a, b - a).find("llama_dsplit_may_take_call_fork(") != std::string::npos);
}

// The first shares are calculated, no factor in front of them: a fixed 0.75 held Qwen3.8 27B at 57:43 in every pass.
// the preheat's search: 1% noise on each card's time and a part of it that no tokens change; ends within six passes; request 1 loses less than a tenth of what the even
// cut loses, and the pass after it, cut from request 1's own times, is within the two cards' noise of the best
static void test_ratio_search() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> noise(0.99, 1.01);
    bool ok = true;
    double loss = 0.0, even = 0.0;
    for (int it = 0; it < 300; ++it) {
        const double c0 = 100.0 + rng() % 400, c1 = 100.0 + rng() % 400, a0 = rng() % 50000, a1 = rng() % 50000;
        dsb_ratio_search q;
        q.T = 1024; q.T_max = 16384; q.grain = 128;
        std::vector<double> s = { 0.5, 0.5 };
        for (bool more = true; more; ) {
            const auto n = dsb_counts(q.T, s, 1, 1);
            const auto next = dsb_shares_after_pass({ (a0 / (double) n[0] + c0) * noise(rng), (a1 / (double) n[1] + c1) * noise(rng) }, {});
            more = q.step({ (double) n[0] / (double) q.T, (double) n[1] / (double) q.T }, next);
            s = next;
        }
        const auto   t = [&](double n0) { return std::max(a0 + c0 * n0, a1 + c1 * (13696.0 - n0)); };   // request 1's pass
        const double n0 = (a1 + c1 * 13696.0 - a0) / (c0 + c1);
        ok &= q.passes <= 6;
        loss += t(13696.0 * s[0]) / t(n0) - 1.0;
        even += t(13696.0 * 0.5) / t(n0) - 1.0;
        const double k = 13696.0 * s[0];
        const auto   y = dsb_shares_after_pass({ (a0 / k + c0) * noise(rng), (a1 / (13696.0 - k) + c1) * noise(rng) }, {});
        ok &= t(13696.0 * y[0]) <= t(n0) * 1.02;
    }
    ok &= loss < 0.1 * even;
    {   // MiMo V2.6 at 280 + 100 W, two starts of one build: the cuts asked for, 4096 and 16384 tokens at the end before
        for (const std::vector<double> & ask : { std::vector<double>{ 0.195, 0.2025, 0.1755, 0.164, 0.227, 0.145 }, std::vector<double>{ 0.195, 0.1875, 0.183, 0.183 } }) {
            dsb_ratio_search m;
            m.T = 1024; m.T_max = 16384; m.grain = 128;
            double ran = 0.25;
            for (double a : ask) {
                if (!m.step({ ran, 1.0 - ran }, { a, 1.0 - a })) { break; }
                ran = std::round(a * (double) m.T / 128.0) * 128.0 / (double) m.T;
            }
            ok &= m.passes == 4 && m.T == 4096;
        }
    }
    dsb_ratio_search q;   // a cut that stands: two lengths, the second twice
    q.T = 1024; q.T_max = 16384;
    ok &= q.step({ 0.5, 0.5 }, { 0.5, 0.5 }) && q.T == 2048 && q.step({ 0.5, 0.5 }, { 0.5, 0.5 }) && q.T == 2048 && !q.step({ 0.5, 0.5 }, { 0.5, 0.5 }) && q.passes == 3;
    // GLM 5.4: 8192 tokens asked for, the pools took 4096 at a time: that pass's times stand and the search ends
    dsb_ratio_search c;
    c.T = 4096; c.T_max = 8192;
    ok &= c.step({ 0.5, 0.5 }, { 0.4, 0.6 }) && c.T == 8192;
    c.ran(4096);
    ok &= c.T == 4096 && !c.step({ 0.4, 0.6 }, { 0.39, 0.61 }) && c.passes == 2;
    c.ran(8192);
    ok &= c.T == 4096;
    report("the ratio search ends near equal finish in a few passes", ok);
}
// a layer's experts in parts: what a card computes for the others leaves it once, however many parts
static void test_part_sums_join() {
    bool ok = true;
    std::string why;
    for (int cards = 1; cards <= 3; ++cards) {
        for (int parts = 1; parts <= 8; ++parts) {
            for (int ranges = 0; ranges < 2; ++ranges) {
                std::vector<int> card;
                for (int c = 0; c < cards; ++c) { card.insert(card.end(), (size_t) parts, c); }   // helpers first, the owner last
                for (int owner = cards - 1; owner <= cards; ++owner) {   // the last card, or one that computes no expert (Ergo: a layer of the other card)
                    const auto join = part_sums_join(card, owner, ranges != 0);
                    int sums = 0, own = 0;
                    for (size_t i = 0; i < card.size(); ++i) { (card[i] == owner && !ranges ? own : sums) += !join[i]; }
                    const int want = ranges || owner == cards ? cards : cards - 1;
                    if (sums != want || own != (owner == cards || ranges ? 0 : parts) || join.back()) { ok = false; why = fmt("%d cards, %d parts each, owner %d: %d sums cross, %d expected", cards, parts, owner, sums, want); }
                }
            }
        }
    }
    report("a card's parts add up there: one sum of a card crosses, with 1 part or 8", ok, why);
}
// the shares from each layer's times: never slower than equal totals, the best of all cuts, and equal totals where every layer has the same ratio
static void test_shares_by_layer() {
    std::mt19937 rng(5);
    bool ok = true;
    for (int it = 0; it < 200; ++it) {
        std::vector<std::vector<double>> seg(2);
        for (int l = 0; l < 45; ++l) { for (auto & c : seg) { c.push_back(1.0 + rng() % 400); } }
        const std::vector<double> hop = { (double) (rng() % 40), 0.0 };
        const auto s = dsb_shares_by_layer(seg, hop);
        double best = 1e99;
        for (int k = 0; k <= 1000; ++k) { best = std::min(best, dsb_layers_us(seg, hop, { k / 1000.0, 1.0 - k / 1000.0 })); }
        ok &= s.size() == 2 && std::fabs(s[0] + s[1] - 1.0) < 1e-9 && dsb_layers_us(seg, hop, s) <= best + 1e-6;
    }
    // full-attention layers slow on card 0, the others slow on card 1: equal totals leave a wait in both kinds
    std::vector<std::vector<double>> two(2);
    for (int l = 0; l < 44; ++l) { two[0].push_back(l % 4 == 3 ? 40.0 : 5.0); two[1].push_back(l % 4 == 3 ? 12.0 : 9.0); }
    const auto e = dsb_shares_after_pass({ 605.0, 429.0 }, {}), s = dsb_shares_by_layer(two, {});
    ok &= s.size() == 2 && dsb_layers_us(two, {}, s) < 0.95 * dsb_layers_us(two, {}, e);
    const auto same = dsb_shares_by_layer({ { 2.0, 4.0 }, { 3.0, 6.0 } }, {});
    ok &= same.size() == 2 && std::fabs(same[0] - 0.6) < 1e-6;
    const auto three = dsb_shares_by_layer({ { 2.0, 4.0 }, { 2.0, 4.0 }, { 4.0, 8.0 } }, {});
    ok &= three.size() == 3 && std::fabs(three[0] - 0.4) < 1e-6 && std::fabs(three[2] - 0.2) < 1e-6;
    ok &= dsb_shares_by_layer({ { 1.0, 2.0 }, { 1.0 } }, {}).empty() && dsb_shares_by_layer({ { 0.0 }, { 1.0 } }, {}).empty();
    report("the shares by layer have the shortest dense time", ok);
}
// measured on GLM 5.3 (3203, 2317, 270 tokens) and MiMo: the split's stream over both links against the prompt chain
static void test_shared_stream() {
    bool ok = dsx_shared_stream_takes(0.0, 2.1e6, 0.0, 3.9e6) && dsx_shared_stream_takes(2.7e6, 5.0e6, 6.1e6, 3.9e6) && dsx_shared_stream_takes(2.65e6, 0.0, 3.9e6, 0.0);
    ok &= !dsx_shared_stream_takes(2.8e6, 1.0e6, 0.4e6, 0.0) && !dsx_shared_stream_takes(0.0, -1.0, 0.0, 3.9e6) && !dsx_shared_stream_takes(0.0, 2.0e6, 0.0, 0.0);
    report("a call leaves the prompt chain for both links only where that is faster, measured before calculated", ok);
}
// the experts' shares after a measured pass end the cards' experts together (Flash-Next: 48% took 1245 ms, 52% 1567)
static void test_own_one_card() {
    const bool ok = !rls_own_one_card(3.31e6, 0.28e12, 37e12, 12450.0, 4096.0) && rls_own_one_card(3.5e6, 0.02e12, 4e12, 3205.0, 4096.0) &&
                    !rls_own_one_card(3.5e6, 5e12, 4e12, 3205.0, 4096.0) && !rls_own_one_card(12.6e6, 0.3e12, 340e12, 12450.0, 0.0) &&
                    rls_untaught_floor(4.89e6, 9.66e6, 12450.0, 4096.0) == 9.66e6 && rls_untaught_floor(3.3e6, 9.9e6, 3207.0, 4096.0) == 3.3e6 && rls_untaught_floor(11.7e6, 9.66e6, 12450.0, 4096.0) == 11.7e6 && rls_untaught_floor(-1.0, 6e6, 12450.0, 4096.0) == -1.0;
    report("the one-card model of short passes does not price a longer one", ok);
}
static void test_expert_shares_after_pass() {
    const std::vector<double> f = { 0.48, 0.52 }, m = { 1245.0, 1567.0 };
    const auto t = dsb_expert_shares_after_pass(f, m, { 0.0, 0.0 }, 500.0);
    bool ok = t.size() == 2 && std::fabs(t[0] + t[1] - 1.0) < 1e-9 && std::fabs(t[0] * m[0] / f[0] - t[1] * m[1] / f[1]) < 1e-3 && t[0] > f[0];   // no uploads: the compute ends together
    // GLM 5.3, 1012 and 2317 tokens, one card at 100 W: the uploads bound the pass, both links load as much (compute alone gave 25 %: 3.7 s against 2.8)
    const auto g = dsb_expert_shares_after_pass({ 0.51, 0.49 }, { 960.0, 314.0 }, { 4100.0, 4100.0 }, 396.0), h = dsb_expert_shares_after_pass({ 0.50, 0.50 }, { 1454.0, 490.0 }, { 4100.0, 4100.0 }, 876.0);
    ok &= g.size() == 2 && std::fabs(g[0] - 0.5) < 0.01 && h.size() == 2 && h[0] > 0.38 && h[0] <= 0.5;
    const auto l = dsb_expert_shares_after_pass({ 0.5, 0.5 }, { 100.0, 100.0 }, { 8000.0, 2000.0 }, 100.0);   // a link four times slower: a fifth of the experts
    ok &= l.size() == 2 && std::fabs(l[0] - 0.2) < 0.01;
    // never worse than any other cut
    std::mt19937 rng(5);
    for (int it = 0; it < 300; ++it) {
        const std::vector<double> a = { 0.3, 0.7 }, w = { 50.0 + rng() % 3000, 50.0 + rng() % 3000 }, u = { (double) (rng() % 5000), (double) (rng() % 5000) };
        const double d = rng() % 2000;
        const auto end = [&](double x) { return std::max({ x * u[0], (1.0 - x) * u[1], d + x * w[0] / a[0], d + (1.0 - x) * w[1] / a[1] }); };
        const auto r = dsb_expert_shares_after_pass(a, w, u, d);
        double best = 1e99;
        for (int k = 0; k <= 1000; ++k) { best = std::min(best, end(k / 1000.0)); }
        ok &= r.size() == 2 && end(r[0]) <= best * 1.001;
    }
    ok &= dsb_expert_shares_after_pass({ 0.0, 1.0 }, m, { 0.0, 0.0 }, 0.0).empty() && dsb_expert_shares_after_pass(f, { 0.0, 5.0 }, { 0.0, 0.0 }, 0.0).empty() && dsb_expert_shares_after_pass(f, m, {}, 0.0).empty();
    report("the experts' shares after a pass end the slowest card first, uploads and compute weighed", ok);
}
// the passes after the first request follow the cards' speeds and stay near equal finish, whatever share a pass had (64 of 13696 tokens)
static void test_shares_after_pass() {
    std::mt19937 rng(11);
    bool ok = true;
    for (int it = 0; it < 300; ++it) {
        const double c0 = 100.0 + rng() % 400, c1 = 100.0 + rng() % 400, a0 = rng() % 100000, a1 = rng() % 100000, drift = 0.8 + (rng() % 41) / 100.0;
        const int64_t T = 13696;
        const auto worst = [&](int64_t n) { return std::max(a0 + c0 * drift * (double) n, a1 + c1 * (double) (T - n)); };
        double best = 1e99;
        for (int64_t n = 64; n < T; n += 64) { best = std::min(best, worst(n)); }
        std::vector<int64_t> k = { 64 + (int64_t) (rng() % 13000), 0 };   // any cut before
        k[1] = T - k[0];
        for (int pass = 0; pass < 6; ++pass) {
            const auto s = dsb_shares_after_pass({ a0 / (double) k[0] + c0 * drift, a1 / (double) k[1] + c1 }, {});
            ok &= s.size() == 2;
            if (s.size() != 2) { break; }
            k = dsb_counts_step(T, s, 1, 1, 128);
        }
        ok &= worst(k[0]) <= best * 1.02 && k[0] + k[1] == T;
    }
    ok &= dsb_shares_after_pass({ 0.0, 5.0 }, {}).empty();   // no time: no answer, the shares before stand
    report("the shares after a pass do not run away from a small cut", ok);
    std::string src;
    {
        std::string path = __FILE__;
        path = path.substr(0, path.rfind('/') + 1) + "../common/common.cpp";
        FILE * fp = fopen(path.c_str(), "r");
        if (fp) { char buf[65536]; size_t m; while ((m = fread(buf, 1, sizeof buf, fp)) > 0) { src.append(buf, m); } fclose(fp); }
    }
    const size_t a = src.find("split_time(false);"), b = src.find("llama_split_ratio_pass_fork(lctx, true, false)"), e = b == std::string::npos ? b : src.find("\n}\n", b);
    report("the ratio search runs behind the matrix timing, with its kernels", a != std::string::npos && e != std::string::npos && a < b && src.substr(a, e - a).find("preheat_quiet_fork(") == std::string::npos);
}
static void test_no_start_factor() {
    printf("the first token shares:\n");
    std::string src;
    {
        std::string path = __FILE__;
        path = path.substr(0, path.rfind('/') + 1) + "../src/llama-dsplit-fork.cpp";
        FILE * fp = fopen(path.c_str(), "r");
        if (fp) { char buf[65536]; size_t n; while ((n = fread(buf, 1, sizeof buf, fp)) > 0) { src.append(buf, n); } fclose(fp); }
    }
    const size_t a = src.find("\nstd::vector<double> dsplit_zw_shares(");
    const size_t b = a == std::string::npos ? a : src.find("\n}\n", a);
    const std::string body = b == std::string::npos ? "" : src.substr(a, b - a);
    report("they are the calculated or measured speeds over their sum", body.find("= g_zw.k;") != std::string::npos && body.find("0.75") == std::string::npos && src.find("g_zw.f") == std::string::npos);
}

// staging=0's uploads into the cache's blocks (cs_copy) count in the pass statistics like the staged uploads: Qwen3.8 IQ4_XS 12k, the split balance line
// said "link GB: experts 0.00, link busy 21 ms" on the expert card while about 48 GB went up, so a slow upload and an upload started late looked alike.
static void test_cs_bytes_counted() {
    printf("staging=0 uploads in the pass statistics:\n");
    std::string src;
    {
        std::string path = __FILE__;
        path = path.substr(0, path.rfind('/') + 1) + "../src/llama-moecache-fork.cpp";
        FILE * fp = fopen(path.c_str(), "r");
        if (fp) { char buf[65536]; size_t n; while ((n = fread(buf, 1, sizeof buf, fp)) > 0) { src.append(buf, n); } fclose(fp); }
    }
    const size_t a = src.find("\nstatic void cs_copy(");
    const size_t b = a == std::string::npos ? a : src.find("\n}\n", a);
    report("cs_copy adds its bytes to the card's uploads", b != std::string::npos && src.substr(a, b - a).find("ggml_backend_sched_upload_add_fork(") != std::string::npos);
}

// The split's hand-off blocks (pinned host memory between two cards, ggml_cuda_xstage_copy) grow inside a pass when a bigger tensor crosses. Freeing the old block there
// (cudaHostUnregister) drains the cards' queues: Qwen3.8 IQ4_XS 12k, request 2 (the expert trial), nsys: 9 calls of 72-150 ms on the scheduler thread, both
// cards idle 56 and 72 ms. The old block is retired and freed at a card's synchronize instead.
static void test_xstage_no_free_in_pass() {
    printf("hand-off blocks are not freed inside a pass:\n");
    std::string src;
    {
        std::string path = __FILE__;
        path = path.substr(0, path.rfind('/') + 1) + "../ggml/src/ggml-cuda/ggml-cuda.cu";
        FILE * fp = fopen(path.c_str(), "r");
        if (fp) { char buf[65536]; size_t n; while ((n = fread(buf, 1, sizeof buf, fp)) > 0) { src.append(buf, n); } fclose(fp); }
    }
    const size_t a = src.find("\nstatic bool ggml_cuda_xstage_copy(");
    const size_t b = a == std::string::npos ? a : src.find("\n}\n", a);
    const std::string body = b != std::string::npos ? src.substr(a, b - a) : std::string();
    report("the copy never unregisters or frees a block", !body.empty() && body.find("cudaHostUnregister") == std::string::npos && body.find("cudaFreeHost") == std::string::npos);
    const size_t c = src.find("\nstatic void ggml_backend_cuda_synchronize(");
    const size_t d = c == std::string::npos ? c : src.find("\n}\n", c);
    report("a card's synchronize frees the retired blocks", d != std::string::npos && src.substr(c, d - c).find("ggml_cuda_xstage_reap(") != std::string::npos);
}

// one card under two backends: the stored pass times are per card key, and with one key a Vulkan run read the split time CUDA measured on the same cards
// (MiMo 11k: split 7.7 s planned, 15.5 s on Vulkan, where one Vulkan card ran the pass in 11.0 s)
static void test_card_key_backend() {
    const std::string cu = dsplit_card_key("CUDA", "10de2204", "41:00.0", 4, "16", true);
    const std::string vk = dsplit_card_key("Vulkan", "10de2204", "41:00.0", 4, "16", true);
    report("one card has a key per backend", cu != vk, cu + " / " + vk);
    report("a card's key is the same at every start", cu == dsplit_card_key("CUDA", "10de2204", "41:00.0", 4, "16", true));
    report("the run-time check leaves out the link generation (an idle link drops it)",
           dsplit_card_key("CUDA", "10de2204", "41:00.0", 4, "16", false) == dsplit_card_key("CUDA", "10de2204", "41:00.0", 1, "16", false));
    report("two slots are two keys", cu != dsplit_card_key("CUDA", "10de2204", "61:00.0", 4, "16", true));
}

// One GPU or two on a server's first prompt (nothing ran on these cards): the pick as the engine forms it (llama-dsplit-fork.cpp dsf_plan): the plan (dsxn_plan)
// prices the split against one card, dsf_prior_ratio turns that into the split prior's ratio, and dsf_pick decides over the one card's prior and the upload.
// The cases are the first requests of the vkgain
// cells on the two-card machine (2 x 3090), CUDA and Vulkan: compute per token (weights over the matmul rate, attention), the pass's upload (the plan line's "split prior = max(upload
// X s", llama_moe_cache_pass_upload_ms_fork: the expert card's missing experts), the expert card's link, the hand-off
// probe, the one-card prior and the fill as the server logs printed them; layers, width and full-attention layers from the GGUFs, xf (the experts' share of
// a layer's matmuls) estimated from the GGUF shapes. Truth is the arm that ran faster: on Vulkan one card for all four (request 2 one card against request 1
// split, handoff_ratio1_vk: GLM 427 / 390 t/s, MiMo 944 / 703, qni4 1464 / 1177, qni3 1520 / 1226); on CUDA the split (MiMo 1267-1462 t/s against one card 801,
// qni3 2253-2616 against at most 1673; GLM and qni4 ran the split on every build, one card unmeasured at these sizes now)
struct first_case { const char * name; bool vk; int64_t T; int L, dense_first, n_full, n_embd; double xf, W_mb, R, att_us, U_ms, B, xb_gbs, one_s, one_sd, fill_s; int truth; };

static dsf_pick_out first_pick(const first_case & k, double * ratio, dsxn_out * plan) {
    dsxn_in in;
    in.T = k.T; in.L = k.L; in.x = 1;
    const int n_moe = k.L - k.dense_first;
    const double up_l = k.U_ms * 1e3 / n_moe;   // us a layer: the pass's upload over the expert layers, nothing held (the upload counts only what is missing)
    in.w.assign(k.L, 1.0); in.w_sum = k.L; in.xf.assign(k.L, k.xf); in.E.assign(k.L, up_l * k.B * 1e3); in.kv_b.assign(k.L, 0.0);   // a fresh prompt: no cells to read
    in.att_w.assign(k.L, 0.0); in.lcard.assign(k.L, 1); in.lB.assign(k.L, k.B);
    for (int il = 0; il < k.dense_first; ++il) { in.E[il] = 0.0; in.xf[il] = 0.0; }
    for (int j = 0; j < k.n_full; ++j) { in.att_w[k.L - 1 - j * k.L / k.n_full] = 1.0 / k.n_full; }   // spread over the stack, the last layer one of them
    in.c_base = k.W_mb / k.R * 1e3; in.att_tok = k.att_us;
    in.b_in = in.b_out = 2.0 * k.n_embd;   // the default hand-off: f16 both ways (llama_dsplit_hop_mode_range_fork)
    in.rel.assign(2, 1.0); in.B.assign(2, k.B);
    in.held.assign(2, std::vector<double>(k.L, 0.0));
    in.xb_a = 0.0; in.xb_b = k.vk ? 1.0 / (k.xb_gbs * 1e3) : 0.0;   // the probe: Vulkan blocks at its copy rate, CUDA copies in stream order
    in.c0 = 0.0;   // a fresh prompt ("pass of N tokens at 0k cells")
    *plan = dsxn_plan(in);
    *ratio = dsf_prior_ratio(plan->t_split, plan->t_one, in.xb_a > 0.0 || in.xb_b > 0.0);
    dsf_arm_pass p; p.T = (double) k.T; p.U = k.U_ms * 1e3; p.mu1 = k.one_s * 1e6; p.v1 = k.one_sd * k.one_sd * 1e12; p.kn1 = false; p.n1 = 0;
    dsf_call c; c.ratio = *ratio; c.blocks = in.xb_a > 0.0 || in.xb_b > 0.0; c.split_prior = true; c.c_one_bench = plan->t_one / (double) k.T; c.f_mu = k.fill_s * 1e6; c.f_v = k.fill_s * k.fill_s * 1e12; c.seen_before = 0;
    return dsf_pick({ p }, c);
}

static void test_first_pick() {
    printf("one GPU or two on the first prompt, CUDA and Vulkan (two-card box 2 x 3090, 2026-11-17):\n");
    const first_case K[] = {
        //  name          vk     T     L  df full embd   xf     W MB      R GB*t/s  att us  U ms  B GB/s  probe  one s  sd    fill  truth
        { "Vulkan GLM 12k",  true,  12434, 45, 3, 11, 4096, 0.64, 11911, 53114.3, 638.5, 3950, 13.9, 4.21, 11.68, 4.20, 0.22, 0 },
        { "Vulkan MiMo 11k", true,  11011, 48, 1,  9, 4096, 0.73,  8585, 40805.4, 123.1, 4000, 13.9, 5.52,  4.44, 1.60, 0.12, 0 },
        { "Vulkan qni4 14k", true,  13782, 48, 0, 12, 2560, 0.66,  5310, 37121.0,  32.8, 1690,  9.2, 5.73,  2.67, 0.96, 0.10, 0 },
        { "Vulkan qni3 14k", true,  13782, 48, 0, 12, 2560, 0.66,  4624, 51293.4,  32.0, 1270,  9.7, 5.16,  2.07, 0.75, 0.09, 0 },
        { "CUDA GLM 12k",    false, 12434, 45, 3, 11, 4096, 0.64, 11911, 51130.6, 163.6, 3300, 25.2, 0.0,   5.39, 1.94, 0.18, 1 },
        { "CUDA MiMo 11k",   false, 11011, 48, 1,  9, 4096, 0.73,  8585, 50055.6, 158.1, 3360, 25.3, 0.0,   4.00, 1.44, 0.10, 1 },
        { "CUDA qni4 14k",   false, 13782, 48, 0, 12, 2560, 0.66,  5310, 50184.0,  39.1, 1410, 21.8, 0.0,   2.27, 0.82, 0.08, 1 },
        { "CUDA qni3 14k",   false, 13782, 48, 0, 12, 2560, 0.66,  4624, 58996.8,  39.1, 1050, 21.0, 0.0,   1.93, 0.69, 0.07, 1 },
    };
    for (const first_case & k : K) {
        double ratio = 0.0; dsxn_out plan;
        const dsf_pick_out o = first_pick(k, &ratio, &plan);
        const std::string what = std::string(k.name) + (k.truth ? ": the split" : ": one card");
        report(what.c_str(), o.choice == k.truth && !(k.truth == 0 && o.trial),
               fmt("plan one %.2f s, split %.2f s, ratio %.2f; picked %s%s (one %.2f, split+fill %.2f s)", plan.t_one / 1e6, plan.t_split / 1e6, ratio,
                   o.choice ? "the split" : "one card", o.trial ? " as a trial" : "", o.am[0] / 1e6, o.am[1] / 1e6));
    }
}

// ---- the planner for every job that GPUs can share (src/llama-jobplan-fork.h), in GB and seconds ---------------------------------------------------------------

static job_way one_gpu(double weights, double work) {
    job_way w;
    w.name   = "one GPU";
    w.costs  = [](const std::vector<double> & t) { std::vector<dsb_card> c(t.size()); c[0].a = t[0]; return c; };
    w.report = [=](const std::vector<double> & t, std::vector<int> &) {
        std::vector<gpu_share> s(t.size());
        s[0].compute = t[0];
        s[0].weights = weights;
        s[0].work    = work;
        return s;
    };
    return w;
}
// each GPU has all weights and does some of the pieces; state, work: of all pieces
static job_way pieces_of(double weights, double state, double work, int sends = 1, double crosses = 0.0) {
    job_way w;
    w.name   = "pieces";
    w.costs  = [](const std::vector<double> & t) { std::vector<dsb_card> c(t.size()); for (size_t j = 0; j < t.size(); j++) { c[j].a = t[j]; } return c; };
    w.report = [=](const std::vector<double> & t, std::vector<int> & to) {
        std::vector<gpu_share> s(t.size());
        for (size_t j = 0; j < t.size(); j++) {
            const double own = (to[j] - (j == 0 ? 0 : to[j - 1])) / (double) to.back();
            if (own > 0.0) {
                s[j].compute = t[j] * own;
                s[j].weights = weights;
                s[j].state   = state * own;
                s[j].work    = work * own;
                s[j].sends   = sends;
                s[j].crosses = crosses;
            }
        }
        return s;
    };
    w.split = [](const std::vector<int> &) { return true; };
    return w;
}
static std::string pieces_say(const job_division & d) {
    std::string s = fmt("%.4f s:", d.seconds);
    for (size_t j = 0; j < d.to.size(); j++) { s += fmt(" %d", d.pieces(j)); }
    return s;
}

static void test_job_divide() {
    printf("the planner divides a job over any number of GPUs\n");
    {
        bool ok = true;
        for (int n = 1; n <= 8; n++) {
            const auto d = job_divide(pieces_of(6, 1, 1), 840, std::vector<double>(n, 2.0), std::vector<gpu_now>(n, { "", 26, 24 }), true);
            for (int j = 0; j < n; j++) { ok = ok && d.pieces(j) == 840 / n; }
            ok = ok && std::fabs(d.seconds - 2.0 / n) < 1e-9;
        }
        report("1 to 8 equal GPUs: each the same, 1/n of the time", ok);
    }
    const std::vector<gpu_now> three(3, { "", 26, 24 });
    {
        const auto a = job_divide(pieces_of(6, 1, 1), 100, { 1, 100, 1 }, three, true), b = job_divide(pieces_of(6, 1, 1), 100, { 200, 1, 1 }, three, true);
        report("a GPU 100 times slower gets nothing, the way itself stays", a.pieces(0) == 50 && a.pieces(1) == 0 && a.pieces(2) == 50, pieces_say(a));
        report("... also when it is the first one", b.pieces(0) == 0 && b.pieces(1) == 50 && b.pieces(2) == 50, pieces_say(b));
        const auto c = job_divide(pieces_of(6, 1, 1), 100, { 1, 0, 3 }, three, true);
        report("a GPU that cannot run it gets nothing", c.pieces(0) == 75 && c.pieces(1) == 0 && c.pieces(2) == 25, pieces_say(c));
    }
    {
        // 12 GB for all pieces beside no weights: a third is 4 GB
        const auto a = job_divide(pieces_of(0, 6, 6), 120, { 1, 1, 1 }, { { "", 26, 24 }, { "", 26, 24 }, { "", 26, 2 } }, true);
        report("a GPU with 2 of 24 GB left gets what it has room for, the others share the rest", a.pieces(2) == 20 && a.pieces(0) == 50 && a.pieces(1) == 50, pieces_say(a));
        const auto b = job_divide(pieces_of(0, 6, 6), 120, { 1, 1, 1 }, { { "", 26, 24 }, { "", 26, 24 }, { "", 26, 0.05 } }, true);
        report("a full GPU gets nothing", b.pieces(2) == 0 && b.pieces(0) == 60, pieces_say(b));
        const auto c = job_divide(pieces_of(0, 6, 6), 120, { 1, 1, 1 }, { { "", 26, 3 }, { "", 26, 3 }, { "", 26, 2 } }, true);
        report("no room for all pieces on all GPUs together: no way", std::isinf(c.seconds));
    }
    {
        const auto a = job_divide(one_gpu(6.27, 0), 1, { 0.26 }, { { "", 26.7, 1.3 } }, true), b = job_divide(one_gpu(6.27, 0), 1, { 0.26 }, { { "", 6.5, 1.3 } }, true);
        report("weights without room are sent while the GPU computes: the longer of both", std::fabs(a.seconds - 0.26) < 1e-9, fmt("%.4f", a.seconds));
        report("... a slow link: it waits for them", std::fabs(b.seconds - (0.26 * 1.3 / 6.27 + (6.27 - 1.3) / 6.5)) < 1e-9, fmt("%.4f", b.seconds));
        const auto c = job_divide(one_gpu(6.27, 0), 1, { 0.26 }, { { "", 6.5, 1.3 } }, false);
        report("... nothing sent ahead: one after the other", std::fabs(c.seconds - (0.26 + (6.27 - 1.3) / 6.5)) < 1e-9, fmt("%.4f", c.seconds));
        const auto d = job_divide(pieces_of(6.27, 0, 1, /* sends */ 0), 10, { 1, 1 }, { { "", 26, 24 }, { "", 26, 3 } }, true);
        report("a job that cannot send its weights: only GPUs that hold them", d.pieces(0) == 10 && d.pieces(1) == 0, pieces_say(d));
    }
    {
        auto turns = pieces_of(0, 0, 0);
        const auto inner = turns.report;
        turns.report = [inner](const std::vector<double> & t, std::vector<int> & to) { auto s = inner(t, to); for (size_t j = 1; j < s.size(); j++) { s[j].waits = s[j - 1].waits + s[j - 1].compute; } return s; };
        const auto d = job_divide(turns, 30, { 1, 1, 1 }, three, true);
        report("GPUs that work one after the other: no time won", std::fabs(d.seconds - 1.0) < 1e-9, pieces_say(d));
        const auto e = job_divide(pieces_of(0, 0, 0, 1, 2.6), 2, { 1, 1 }, { { "", 26, 24 }, { "", 26, 24 } }, true);
        report("what crosses the links costs its time", std::fabs(e.seconds - 0.6) < 1e-9, pieces_say(e));
    }
    {
        // random GPUs: all pieces are given, each part has room, and no GPU that takes part ends long after another one that could take more
        std::mt19937 rng(g_seed);
        std::uniform_real_distribution<double> u(0.0, 1.0);
        long bad = 0; std::string first;
        for (long it = 0; it < g_iters; it++) {
            const int n = 1 + (int) (rng() % 8);
            std::vector<double> t; std::vector<gpu_now> g;
            for (int j = 0; j < n; j++) { t.push_back(u(rng) < 0.1 ? 0.0 : 0.1 + 3.0 * u(rng)); g.push_back({ "", 1.0 + 30.0 * u(rng), 24.0 * u(rng) }); }
            const double weights = 8.0 * u(rng), state = 4.0 * u(rng), work = 0.1 + 4.0 * u(rng);
            const int sends = (int) (rng() % 3);
            const auto d = job_divide(pieces_of(weights, state, work, sends), 500, t, g, true);
            if (std::isinf(d.seconds)) { continue; }
            int sum = 0; bool ok = true; double last = 0.0;
            for (int j = 0; j < n; j++) {
                const int own = d.pieces(j);
                sum += own;
                ok = ok && own >= 0 && (own == 0 || (t[j] > 0.0 && d.shares[j].fits(g[j])));
                last = own > 0 ? std::max(last, d.shares[j].end(g[j], true)) : last;
            }
            if (!ok || sum != 500 || std::fabs(last - d.seconds) > 1e-12) { bad++; if (first.empty()) { first = fmt("%d GPUs, ", n) + pieces_say(d); } }
        }
        report("random GPUs: all pieces given, every part has room", bad == 0, first);
    }
}

static void test_layer_need() {
    printf("how many layers a GPU needs (MiB, seconds)\n");
    const double link = 26.5e9 / 1048576.0;
    const layer_need wan = { 275.3, 40, 446.2, 0.0, 1991.0 }, text = { 238.0, 65, 500.0, 0.0, 300.0 };
    report("Wan 2.2 14B: 11 ms to send a layer, 228 ms to compute one: two layers", wan.stay(9.1, link) == 2 && std::fabs(wan.bytes(9.1, link) - 2541.6) < 0.1, fmt("%.1f MiB", wan.bytes(9.1, link)));
    report("a text answer, one token: every layer stays", text.stay(0.03, link) == 65 && std::fabs(text.bytes(0.03, link) - (65 * 238.0 + 800.0)) < 0.1);
    const layer_need even = { 100.0, 10, 0.0, 0.0, 0.0 };
    report("sending takes as long as computing: offload", even.offload(10.0, 100.0));
    report("... a little longer: all stay", !even.offload(9.99, 100.0) && even.stay(9.99, 100.0) == 10);
    report("unknown speeds: all stay", !even.offload(0.0, 100.0) && !even.offload(10.0, 0.0));
    const layer_need outer = { 100.0, 10, 50.0, 0.0, 0.0 };
    report("outside weights that take 5 % of a run stay", outer.bytes(10.0, 100.0) == 250.0);

    gpu_share s;
    s.weights = 11000.0; s.in_ram = 10000.0; s.work = 1000.0; s.compute = 9.0;
    const gpu_now big = { "", 1000.0, 24000.0 }, small = { "", 1000.0, 1500.0 };
    report("layers that wait by decision are sent, whatever room there is", s.lacks(big) == 10000.0 && s.lacks(small) == 10500.0);
    s.sends = 0; // the decoder beside them: the network's layers are none of its weights
    report("a job that sends nothing does not miss them", s.fits(big) && s.lacks(big) == 0.0 && !s.fits(small));
}

static void test_gpu_planner() {
    printf("the planner times the GPUs, picks a way and keeps its plan\n");
    double now = 0.0;
    auto planner = [&now]() { gpu_planner p; p.clock = [&now]() { return now; }; return p; };
    std::vector<int> asked;
    auto job_of = [&](int runs, double seconds, double took, double load) {
        gpu_job j;
        j.name = "a step"; j.key = fmt("%d runs", runs); j.size = j.pieces = 1000; j.runs = runs;
        j.time = [&, seconds, took](const std::vector<size_t> & gpus) { asked.insert(asked.end(), gpus.begin(), gpus.end()); now += took; return std::vector<double>(gpus.size(), seconds); };
        j.ways = { one_gpu(6.27, 0.1), pieces_of(6.27, 0, 0.1) };
        j.ways[1].once = load;
        return j;
    };
    const std::vector<gpu_now> two(2, { "", 26.7, 24 });
    // measured: 1.2 s to time a GPU, 0.24 s to load the picture network
    auto timed = [&](int runs, double seconds, double took, double load, bool waits, std::vector<gpu_now> gpus) { auto p = planner(); asked.clear(); now = 0.0; p.plan(job_of(runs, seconds, took, load), gpus, true, waits); return asked.size(); };
    report("20 steps of a picture: the second GPU is timed", timed(20, 0.49, 1.2, 0.24, true, two) == 2);
    report("4 steps: over before that", timed(4, 0.49, 1.2, 0.24, true, two) == 1);
    report("... at the start no request waits: timed", timed(4, 0.49, 1.2, 0.24, false, two) == 2);
    report("... all of them at the same time", now == 1.2, fmt("%.1f s", now));
    report("4 steps on slow links, the weights sent in each: timed", timed(4, 0.49, 1.2, 0.05, true, std::vector<gpu_now>(2, { "", 4, 1.8 })) == 2);
    report("eight GPUs: the seven others are timed at once, that is worth 10 steps", timed(10, 0.49, 1.2, 0.24, true, std::vector<gpu_now>(8, { "", 26.7, 24 })) == 8);
    {
        auto p = planner(); asked.clear();
        const auto & a = p.plan(job_of(20, 0.49, 1.2, 0.24), two, true, true);
        report("the pieces win: half each", a.way == 1 && a.taken().pieces(0) == 500 && std::fabs(a.taken().seconds - 0.245) < 1e-9 && a.used == 1, pieces_say(a.taken()));
        const auto & b = p.plan(job_of(20, 0.49, 1.2, 0.24), two, true, true);
        report("the same request again: the same plan, nothing is timed", &a == &b && b.used == 2 && asked.size() == 2);
        std::vector<gpu_now> less = two;
        less[1].room = 0.0;
        const auto & c = p.plan(job_of(20, 0.49, 1.2, 0.24), less, true, true);
        report("another model took the second GPU's memory: planned again from what is left", c.way == 0 && c.used == 1 && asked.size() == 2, fmt("way %zu", c.way));
        auto big = job_of(20, 0.49, 1.2, 0.24);
        big.key = "larger"; big.size = 2000;
        report("a larger request: from the same times", std::fabs(p.plan(big, two, true, true).taken().seconds - 0.49) < 1e-9 && asked.size() == 2);
        gpu_job other;
        other.name = "a decoder"; other.pieces = 52; other.ways = { one_gpu(1, 1), pieces_of(1, 1, 1, 0) };
        const auto & d = p.plan(other, two, true, true);
        report("a job without a clock: the GPUs are as fast against each other as in the one that was timed", !d.timed && d.way == 1 && d.taken().pieces(0) == 26, pieces_say(d.taken()));
        p.forget("a step");
        report("forgotten: planned again, the times stay", p.plan(job_of(20, 0.49, 1.2, 0.24), two, true, true).used == 1 && asked.size() == 2);
        auto three = job_of(20, 0.49, 1.2, 0.24);
        three.ways.push_back(three.ways[1]);
        three.ways[1].name = "matrices"; three.ways[2].name = "rows"; three.ways[2].once = 1.0;
        auto q = planner();
        const int first = (int) q.plan(three, two, true, false).way;
        q.ran(three.name, "matrices", three.size, 0.6);
        three.key = "in its places";
        const int second = (int) q.plan(three, two, true, false).way;
        q.ran(three.name, "rows", three.size, 0.5);
        report("a way that kept no promise: the next best, then one GPU", first == 1 && second == 2 && q.plan(three, two, true, false).way == 0, fmt("%d %d", first, second));
    }
    {
        auto p = planner();
        auto j = job_of(20, 0.49, 0, 0);
        j.ways[1] = pieces_of(6.27, 0, 0.1, 1, 0.24 * 26.7);
        report("a way that is 1 % faster is not worth it", p.plan(j, two, true, true).way == 0);
        j.share = true; j.key = "any gain counts";
        report("... unless any gain counts", p.plan(j, two, true, false).way == 1);
        j.ways[1] = pieces_of(6.27, 0, 0.1, 1, 0.26 * 26.7); j.key = "slow link";
        report("... and a loss of 3 % is none", p.plan(j, two, true, false).way == 0);
        report("the log names every GPU", job_say(j, p.plan(j, two, true, true), { { "A", 26.7, 24 }, { "B", 26.7, 24 } }).find("B with") != std::string::npos);
    }
    {
        auto p = planner();
        auto j = job_of(20, 0.49, 0, 0);
        j.time = [](const std::vector<size_t> &) { return std::vector<double>{ 0.5, 0.0, 0.25 }; };
        const auto & a = p.plan(j, { { "", 26, 24 }, { "", 26, 24 }, { "", 26, 24 } }, true, false);
        report("three GPUs, one cannot run it, one is twice as fast: 1/3, 0, 2/3", a.way == 1 && a.taken().pieces(0) == 333 && a.taken().pieces(1) == 0 && a.taken().pieces(2) == 667, pieces_say(a.taken()));
    }
}

// 94 GB of experts over two links of 26 GB/s, half each: 1.81 s, but 2.61 s where the RAM gives 36 GB/s in all; a RAM of 140 GB/s changes nothing
static bool test_ram_shared() {
    dsxn_in in;
    in.T = 512; in.L = 1; in.w = { 1.0 }; in.xf = { 1.0 }; in.E = { 94e9 }; in.kv_b = { 0.0 }; in.att_w = { 0.0 }; in.lcard = { 0 }; in.lB = { 26.0 };
    in.w_sum = 1.0; in.c_base = 1.0; in.rel = { 1.0, 1.0 }; in.B = { 26.0, 26.0 }; in.held = { { 0.0 }, { 0.0 } }; in.x = 1;
    const auto t = [&](double ram) { in.ram = ram; return dsxn_layer_x_us(in, 0, { 0.5, 0.5 }, { 1.0, 1.0 }, { 0.5, 0.5 }) / 1e6; };
    const bool ok = std::fabs(t(0.0) - 1.808) < 0.01 && std::fabs(t(140.0) - 1.808) < 0.01 && std::fabs(t(36.0) - 2.611) < 0.01;
    printf("the cards' uploads share the RAM: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

// what each card does by the calculation (the PASSPARTS line of a pass that ran): whatever the shares, the parts of equal cards add up to the whole pass's compute and uploads, a pass that
// is not cut is all on the card that holds the layers, and a card twice as fast needs half the time for the same share
static bool test_pass_parts_add_up() {
    printf("Testing the parts of a pass per card:\n");
    bool ok = true; std::string why;
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(0.05, 1.0);
    for (int it = 0; it < 200; ++it) {
        const int n = 2 + it % 4;
        dsxn_in in = model_n(4096, n);
        in.att_tok = 30.0 * u(rng);   // c0 stays unknown: every token at the pass's average, so the attention adds up too
        std::vector<double> s(n), fx(n); double a = 0.0, b = 0.0;
        for (int i = 0; i < n; ++i) { s[i] = u(rng); fx[i] = u(rng); a += s[i]; b += fx[i]; }
        for (int i = 0; i < n; ++i) { s[i] /= a; fx[i] /= b; }
        double dense = 0.0, experts = 0.0, up = 0.0;
        for (int il = 0; il < in.L; ++il) {
            const double c = in.c_base * (double) in.T * in.w[il] / in.w_sum;
            dense += c * (1.0 - in.xf[il]) + in.att_tok * in.att_w[il] * (double) in.T; experts += c * in.xf[il]; up += in.E[il] / (24.0 * 1e3);
        }
        auto sum = [&](const std::vector<dsxn_part> & c, const char * what) {
            dsxn_part t;
            for (const auto & q : c) { t.dense += q.dense; t.experts += q.experts; t.up += q.up; }
            const bool good = std::fabs(t.dense / dense - 1.0) < 1e-9 && std::fabs(t.experts / experts - 1.0) < 1e-9 && std::fabs(t.up / up - 1.0) < 1e-9;
            if (!good) { ok = false; if (why.empty()) { why = fmt("%s, %d cards: dense %.0f of %.0f us", what, n, t.dense, dense); } }
        };
        const auto cut = dsxn_parts(in, s, fx), whole = dsxn_parts(in, {}, {});
        sum(cut, "cut"); sum(whole, "whole");
        // the dense split alone: every layer's experts on one card, the expert card or the one that holds them
        const auto alone = dsxn_parts(in, s, {});
        sum(alone, "dense split alone");
        if (alone[n - 1].fx != 1.0) { ok = false; why = "dense split alone: experts beside the expert card"; }
        dsxn_in h = in;
        for (int il = 0; il < h.L; ++il) { h.home.push_back(il % n); }
        const auto at_home = dsxn_parts(h, s, {});
        sum(at_home, "dense split alone, experts at home");
        if (!(at_home[0].fx > 0.0) || at_home[n - 1].fx > 0.99) { ok = false; why = "experts at home: all on the expert card"; }
        // the time of a cut with given shares is the plan's own where the shares are the plan's
        const auto o = dsxn_plan(in);
        if (std::fabs(dsxn_cut_us(in, o.s, {}) / o.t_split - 1.0) > 1e-9) { ok = false; why = fmt("dense split with the plan's shares: %.0f us, the plan %.0f", dsxn_cut_us(in, o.s, {}), o.t_split); }
        for (int i = 0; i < n - 1; ++i) { if (whole[i].dense != 0.0 || whole[i].experts != 0.0) { ok = false; why = "whole: work on a card that holds nothing"; } }
        in.rel[0] = 2.0;
        const auto fast = dsxn_parts(in, s, fx);
        if (std::fabs(2.0 * fast[0].dense / cut[0].dense - 1.0) > 1e-9 || std::fabs(2.0 * fast[0].experts / cut[0].experts - 1.0) > 1e-9 || fast[1].dense != cut[1].dense) { ok = false; why = "a card twice as fast"; }
    }
    report("the cards' parts add up to the pass, 200 random cuts over 2 to 5 cards", ok, why);
    {   // a recorded pass calculates again to the same times
        dsxn_in in = model_n(4096, 3);
        in.att_tok = 31.25; in.c0 = 8192; in.ram = 134.9;
        for (int il = 0; il < in.L; ++il) { in.w[il] = u(rng); in.att_w[il] = u(rng); in.kv_b[il] = 1e6 * il; in.lcard[il] = il % 3; in.home.push_back(il % 7 == 0 ? -1 : il % 3); for (auto & h : in.held) { h[il] = il % 5 ? 0.0 : u(rng); } }
        in.w_sum = 0.0; for (double v : in.w) { in.w_sum += v; }
        in.rel = { 0.41, 0.73, 1.0 }; in.B = { 6.5, 26.0, 13.0 };
        const std::string l = dsxn_save(in);
        const dsxn_in b = dsxn_load("PASSIN way=2 us=1 calc=5 card0=CUDA1,0.5 " + l);
        const auto o = dsxn_plan(in), p = dsxn_plan(b);
        const std::vector<double> fx = dsxn_expert_shares(in);
        const bool same = dsxn_save(b) == l && std::fabs(p.t_one / o.t_one - 1.0) < 1e-7 && std::fabs(p.t_split / o.t_split - 1.0) < 1e-7 && std::fabs(dsxn_split_x_us(b, o.s, fx) / dsxn_split_x_us(in, o.s, fx) - 1.0) < 1e-7;
        report("a pass's inputs written to the log and read back give the same times", same, fmt("%.0f and %.0f us", o.t_split, p.t_split)); ok &= same;
    }
    return ok;
}

int main(int argc, char ** argv) {
    if (!test_ram_shared()) { return 1; }
    if (!test_pass_parts_add_up()) { return 1; }
    if (argc > 1) { g_iters = atol(argv[1]); }
    if (argc > 2) { g_seed  = (unsigned long) atol(argv[2]); }
    test_plan_shape();
    test_behaviour();
    test_nc_target();
    test_nc_counts();
    test_nc_loop();
    test_nc_plan();
    test_f_fresh();
    test_may_take_call();
    test_ctx_can_range();
    test_arch_caps();
    test_ratio_search();
    test_shared_stream();
    test_own_one_card();
    test_expert_shares_after_pass();
    test_part_sums_join();
    test_shares_by_layer();
    test_shares_after_pass();
    test_no_start_factor();
    test_cs_bytes_counted();
    test_xstage_no_free_in_pass();
    test_card_key_backend();
    test_first_pick();
    test_job_divide();
    test_layer_need();
    test_gpu_planner();
    if (n_failed > 0) {
        printf("%d tests failed\n", n_failed);
        return 1;
    }
    printf("All tests passed (seed %lu, %ld iterations)\n", g_seed, g_iters);
    return 0;
}
