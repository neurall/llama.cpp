// the shared pass planner (src/llama-passbalance-fork.h) over the split model (src/llama-splitplan-fork.h): dense and expert models through the same search
#include "../src/llama-passbalance-fork.h"
#include "../src/llama-passplan-fork.h"
#include "../src/llama-splitplan-fork.h"
#include <cstdio>
#include <cstdlib>
#define CHECK(x) do { if (!(x)) { printf("FAILED line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

struct model { double c_us, expert_b, xf; std::vector<double> rel, B; std::vector<ppx_att_kind> att; int L = 40; };
static plx_pass pass_cost(const model & m, double c0, uint32_t p) {
    dsxn_in in;
    in.T = p; in.L = m.L; in.w_sum = m.L; in.c_base = m.c_us; in.b_in = in.b_out = 8192; in.c0 = c0;
    for (const auto & a : m.att) { in.att_tok += a.us_cell * ppx_att_rows(a, p, c0 + p); }
    in.w.assign(m.L, 1.0); in.xf.assign(m.L, m.xf); in.E.assign(m.L, m.expert_b / m.L); in.kv_b.assign(m.L, 0.0); in.att_w.assign(m.L, 1.0 / m.L);
    in.lcard.assign(m.L, 0); in.lB.assign(m.L, 25.0); in.rel = m.rel; in.B = m.B;
    in.held.assign(m.rel.size(), std::vector<double>(m.L, 0.0));
    const dsxn_out o = dsxn_plan(in);
    plx_pass r; r.n = p;
    if (o.t_one <= o.t_split || m.rel.size() < 2) { r.us = o.t_one; r.s.assign(m.rel.size(), 0.0); r.s[0] = 1.0; } else { r.us = o.t_split; r.s = o.s; }
    return r;
}
static std::vector<plx_pass> plan(const model & m, uint32_t n, uint32_t fit, uint32_t step = 1) { return plx_schedule(n, fit, 64, step, 0.0, [&](uint32_t d, uint32_t p) { return pass_cost(m, d, p); }); }
// the search before 2026-12-26, whose borders lay anywhere: with a step of 1 today's must give the same passes
template <class F>
static inline std::vector<plx_pass> plx_schedule_old(uint32_t n, uint32_t fit, uint32_t least, double back_us_tok, F && cost) {
    std::vector<plx_pass> best;
    if (n == 0 || fit == 0) { return best; }
    const uint32_t k0 = (n + fit - 1) / fit;
    uint32_t m = std::max<uint32_t>(2, (48 + k0 - 1) / k0);   // steps in the longest pass: the grid's fineness, not a limit on the lengths
    while (m > 1 && n / (k0 * m) < least) { m--; }
    const uint32_t G = k0 * m;
    const auto node = [&](uint32_t i) { return (uint32_t) (((uint64_t) i * n + G - 1) / G); };
    std::vector<std::vector<plx_pass>> c(G);   // c[i][d - 1]: the pass from node i over d steps
    for (uint32_t i = 0; i < G; ++i) {
        for (uint32_t d = 1; d <= m && i + d <= G; ++d) {
            const uint32_t p = node(i + d) - node(i);
            plx_pass e = cost(node(i), p);
            e.n = p;
            c[i].push_back(std::move(e));
        }
    }
    double best_us = -1.0;
    for (uint32_t cap = m; cap >= 1; --cap) {   // the largest pass of the plan: back_us_tok is paid for it once
        std::vector<double>   t(G + 1, -1.0);
        std::vector<uint32_t> from(G + 1, 0), cnt(G + 1, 0);
        t[0] = 0.0;
        for (uint32_t j = 1; j <= G; ++j) {
            for (uint32_t d = std::min(cap, j); d >= 1; --d) {   // a tie (a millionth: rounding) keeps the fewer passes
                const double v = t[j - d] + c[j - d][d - 1].us, tie = 1e-6 * v;
                const uint32_t k = cnt[j - d] + 1;
                if (t[j] < 0.0 || v < t[j] - tie || (v <= t[j] + tie && k < cnt[j])) { t[j] = v; from[j] = j - d; cnt[j] = k; }
            }
        }
        std::vector<plx_pass> v;
        uint32_t top = 0;
        for (uint32_t j = G; j > 0; j = from[j]) { v.push_back(c[from[j]][j - from[j] - 1]); top = std::max(top, v.back().n); }
        const double us = t[G] + back_us_tok * (double) top;
        if (best_us < 0.0 || us < best_us) { best_us = us; std::reverse(v.begin(), v.end()); best = std::move(v); }
    }
    return best;
}
static void show(const char * what, const std::vector<plx_pass> & v) {
    printf("%s: %zu passes, %.1f ms:", what, v.size(), plx_total_us(v) / 1e3);
    for (const auto & p : v) { printf(" %u", p.n); if (p.s.size() > 1) { printf("(%.2f)", p.s[1]); } }
    printf("\n");
}
int main() {
    const uint32_t n = 32000, fit = 16000;
    // attention that grows up to a sparse gate at 8k: short passes before it, the longest after it
    model gate { 100.0, 20e9, 0.5, { 1.0 }, { 25.0 }, { { 0.08, 8192.0, 0.0 } } };
    model full = gate; full.att[0].until = 0.0;
    model recr = gate; recr.att.clear();
    for (model * m : { &gate, &full, &recr }) {
        const auto v = plan(*m, n, fit);
        show(m == &gate ? "sparse gate" : m == &full ? "full attention" : "recurrent", v);
        uint32_t sum = 0; for (const auto & p : v) { sum += p.n; CHECK(p.n <= fit && p.n >= 64); }
        CHECK(sum == n);
        for (uint32_t k = 2; k <= 48; k *= 2) {   // never worse than equal passes
            double eq = 0.0; for (uint32_t i = 0; i < k; ++i) { eq += pass_cost(*m, (double) n / k * i, n / k).us; }
            CHECK(plx_total_us(v) <= eq * 1.0001);
        }
    }
    const auto g = plan(gate, n, fit);
    uint32_t before = 0, after = 0, at = 0;                  // a schedule: short before the gate, long after it
    for (const auto & p : g) { uint32_t & m = at < 8192 ? before : after; m = std::max(m, p.n); at += p.n; }
    CHECK(before * 2 <= after);
    CHECK(plan(recr, n, fit).size() == 2);                   // flat compute, uploads every pass: the fewest
    CHECK(plan(full, n, fit).size() > plan(recr, n, fit).size());
    // uploads longer than compute (Kimi): the largest passes
    model slow_link = full; slow_link.expert_b = 500e9; slow_link.att[0].us_cell = 0.008;
    CHECK(plan(slow_link, n, fit).size() == 2);
    // dense on two cards, the second 3x slower: about a quarter of the tokens
    model dense { 700.0, 0.0, 0.0, { 1.0, 1.0 / 3.0 }, { 25.0, 25.0 }, { { 0.002, 0.0, 0.0 } } };
    const auto d = plan(dense, 12000, 12000);
    show("dense, second card 3x slower", d);
    for (const auto & p : d) { CHECK(p.s[1] > 0.15 && p.s[1] < 0.30); }
    // the borders on multiples of 128 (the kernels' tiles), whatever the model, the prompt and the largest pass; with a step of 1 the old borders
    int off = 0, longer = 0, sums = 0, differ = 0, few = 0, plans = 0;
    for (const model * m : { &gate, &full, &recr, &slow_link, &dense }) {
        for (uint32_t t : { 700u, 2406u, 11457u, 12685u, 15795u, 32768u, 60000u }) {
            for (uint32_t f : { 512u, 2048u, 4096u, 16384u }) {
                const auto v = plan(*m, t, f, 128), one = plan(*m, t, f, 1);
                const auto old = plx_schedule_old(t, f, 64, 0.0, [&](uint32_t d, uint32_t p) { return pass_cost(*m, d, p); });
                uint32_t at = 0;
                for (size_t i = 0; i < v.size(); ++i) { at += v[i].n; off += i + 1 < v.size() && at % 128 != 0; longer += v[i].n > f; few += v[i].n == 0; }
                sums += at != t;
                bool same = one.size() == old.size();
                for (size_t i = 0; same && i < one.size(); ++i) { same = one[i].n == old[i].n && one[i].us == old[i].us && one[i].s == old[i].s; }
                differ += !same; plans++;
            }
        }
    }
    printf("a step of 128, %d plans: %d borders off the step, %d passes longer than the largest, %d empty, %d wrong sums; a step of 1: %d plans differ from the old ones\n", plans, off, longer, few, sums, differ);
    CHECK(off == 0 && longer == 0 && few == 0 && sums == 0 && differ == 0);
    for (uint32_t f : { 1u, 100u, 128u, 200u, 1000u, 3000u }) {   // a largest pass that is no multiple of the step, or shorter than it
        for (uint32_t t = 1; t < 9000; t += 37) {
            const auto v = plx_schedule(t, f, 64, 128, 0.0, [&](uint32_t, uint32_t p) { plx_pass e; e.us = 1.0 + p; return e; });
            uint32_t at = 0;
            for (size_t i = 0; i < v.size(); ++i) { at += v[i].n; CHECK(v[i].n > 0 && v[i].n <= f && (f < 128 || i + 1 == v.size() || at % 128 == 0)); }
            CHECK(at == t && (t > f || v.size() == 1));
        }
    }
    printf("all passed\n");
}
