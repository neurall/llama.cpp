// the shared pass planner (src/llama-passbalance-fork.h) over the split model (src/llama-splitplan-fork.h): dense and expert models through the same search
#include "../src/llama-passbalance-fork.h"
#include "../src/llama-passplan-fork.h"
#include "../src/llama-splitplan-fork.h"
#include <cstdio>
#include <cstdlib>
#define CHECK(x) do { if (!(x)) { printf("FAILED line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

struct model { double c_us, expert_b, xf; std::vector<double> rel, B; std::vector<ppx_att_kind> att; int L = 40; };
static plx_pass pass_cost(const model & m, double c0, uint32_t p, const std::vector<plx_card_fix> & fix = {}) {
    dsxn_in in;
    in.T = p; in.L = m.L; in.w_sum = m.L; in.c_base = m.c_us; in.b_in = in.b_out = 8192; in.c0 = c0;
    for (const auto & a : m.att) { in.att_tok += a.us_cell * ppx_att_rows(a, p, c0 + p); }
    in.w.assign(m.L, 1.0); in.xf.assign(m.L, m.xf); in.E.assign(m.L, m.expert_b / m.L); in.kv_b.assign(m.L, 0.0); in.att_w.assign(m.L, 1.0 / m.L);
    in.lcard.assign(m.L, 0); in.lB.assign(m.L, 25.0); in.rel = m.rel; in.B = m.B;
    for (size_t i = 0; i < fix.size(); ++i) { in.rel[i] /= fix[i].comp; in.B[i] /= fix[i].link; }
    in.held.assign(m.rel.size(), std::vector<double>(m.L, 0.0));
    const dsxn_out o = dsxn_plan(in);
    plx_pass r; r.n = p;
    if (o.t_one <= o.t_split || m.rel.size() < 2) { r.us = o.t_one; r.s.assign(m.rel.size(), 0.0); r.s[0] = 1.0; } else { r.us = o.t_split; r.s = o.s; }
    return r;
}
static std::vector<plx_pass> plan(const model & m, uint32_t n, uint32_t fit) { return plx_schedule(n, fit, 64, 0.0, [&](uint32_t d, uint32_t p) { return pass_cost(m, d, p); }); }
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
    // feedback: planned as equal cards, the second is 3x slower; the measured times bring the shares there
    model wrong = dense; wrong.rel[1] = 1.0;
    std::vector<plx_card_fix> fix(2);
    std::vector<double> sh;
    for (int i = 0; i < 4; ++i) {
        sh = pass_cost(wrong, 0, 2000, fix).s;
        for (int c = 0; c < 2; ++c) { plx_learn(fix[c], sh[c] * fix[c].comp / wrong.rel[c], sh[c] / dense.rel[c], false); }
    }
    printf("learned share of the slow card %.3f, planned with its true speed %.3f\n", sh[1], pass_cost(dense, 0, 2000).s[1]);
    CHECK(std::fabs(sh[1] - pass_cost(dense, 0, 2000).s[1]) < 0.01);
    printf("all passed\n");
}
