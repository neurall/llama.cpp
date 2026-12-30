// the shared pass planner (src/llama-passbalance-fork.h) over the split model (src/llama-splitplan-fork.h): dense and expert models through the same search
#include "../src/llama-passbalance-fork.h"
#include "../src/llama-passprice-fork.h"
#include "../src/llama-passplan-fork.h"
#include "../src/llama-splitplan-fork.h"
#include <cmath>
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
// the search before, whose borders lay anywhere: with a step of 1 today's must give the same passes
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
// Two models with the planner's own inputs, priced as llama_dsplit_pass_cost_fork prices a pass: one card, or the dense split x 1.25 (g_split_calib as it starts) where
// that is under 0.80 of one card, plus every weight read once and the graph's build. Where the numbers come from: "log" is the server log in the run logs of build
// ernie_index_mask_filled_by_all_threads, line numbers in brackets; "file" is the model file's header (weights a layer, experts used of all, bytes of experts)
struct real_model { bool timed = true; const char * name; int L; double comp_us, att_us, rel, link, held_x, held_h, read_us, graph_us, win; std::vector<double> dense, act, E, row; std::vector<int> on; std::vector<char> swa; std::vector<ppx_att_kind> att; };
static real_model glm53() {   // GLM 5.3 Flash 3.0bit, log ...-glm-5.3-flash-12k-60-records
    real_model m { true, "GLM 5.3 Flash", 45, 1538.494, 168.7, 464.6 / 1611.3, 26.5,       // compute a token [638], attention in it [405], the second card's speed: dense us a token of the two [641], link [14, 16]
                   1.0 - 3311114.0 / 4044158.0, (3311114.0 - 2578961.0) / 4044158.0,   // the experts each card holds: all uploads [334] against what is left, with and without the other card [638]
                   11911e6 / 1910e9 * 1e6, 84424.0, 0.0, {}, {}, {}, {}, {}, {},       // weights a token [405] at the read rate [113], graph build and launch (dec_f) [638]
                   { { 0.0641, 9145.0, 0.0 } } };                                      // attention [415]
    for (int i = 0; i < m.L; ++i) {
        const bool at = i % 4 == 3;                                                    // 11 attention layers of 45, the others are linear: file
        m.dense.push_back(i < 3 ? 2.895e8 : at ? 1.520e8 : 1.649e8); m.act.push_back(i < 3 ? 0.0 : 2.013e8);               // file
        m.E.push_back(i < 3 ? 0.0 : i < 6 ? 4.0769e9 : i < 9 ? 3.1143e9 : 2.3782e9);                                      // file: 107.19e9 bytes together
        m.row.push_back(at ? 512.0 : 0.0); m.swa.push_back(0); m.on.push_back(i <= 22);                                   // K row: file; layers 0-22 on the first card [78]
    }
    return m;
}
static real_model mimo26() {   // MiMo V2.6 Flash 3bit, log ...-mimo-v2.6-flash-32k-prompt-256-answer, its second prompt
    real_model m { true, "MiMo V2.6", 48, 634.678, 512.9, 222.4 / 696.9, 26.5,              // [772], [458], [799], [14, 16]
                   1.0 - 3333863.0 / 4117304.0, (3333863.0 - 2565302.0) / 4117304.0, 8585e6 / 1229e9 * 1e6, 52419.0, 128.0, {}, {}, {}, {}, {}, {},   // [387, 772], [458, 113], [772], [114]
                   { { 0.0101, 0.0, 0.0 }, { 0.0441, 128.0, 256.0 } } };               // [776]
    for (int i = 0; i < m.L; ++i) {
        const bool at = i % 6 == 5 || i == 0 || i == 47;                               // the 9 layers that see the whole context: file
        m.dense.push_back(i == 0 ? 2.905e8 : at ? 9.018e7 : 9.542e7); m.act.push_back(i == 0 ? 0.0 : 2.013e8);            // file
        m.E.push_back(i == 0 ? 0.0 : 109169344512.0 / 47.0);                           // file: the sum; a layer has 2.11e9 to 2.77e9
        m.row.push_back((at ? 4.0 : 8.0) * 320.0); m.swa.push_back(!at); m.on.push_back(i <= 24);                         // file; [77]
    }
    return m;
}
static real_model deepseek4(bool blocks) {   // DeepSeek V4 Flash IQ2_XXS, log ...-deepseek-v4-flash-32k-prompt-256-answer; blocks false: its window layers read their whole pass, both cards
                                             // at 280 W, log planner_expert_passes_by_attention_and_upload-deepseek-v4-flash-32k-prompt-calculated-passes
    real_model m { true, "DeepSeek V4", 43, 151.333 + 1940.1, 1940.1, blocks ? 542.4 / 1622.3 : 722.7 / 941.2, 26.5,   // compute a token, attention in it [417], the cards' dense us a token [528; 524], link
                   1.0 - 2394998.0 / 3161868.0, (2394998.0 - 1648525.0) / 3161868.0, 8354e6 / 200e9 * 1e6, 39296.0, 128.0, {}, {}, {}, {}, {}, {},   // [294, 522], [417, 106], [522]
                   blocks ? std::vector<ppx_att_kind> { { 0.1075, 128.0, 256.0 }, { 0.1106, 4096.0, 0.0 } } : std::vector<ppx_att_kind> { { 0.1013, 128.0, 1e18 } } };   // [427]; [420]
    for (int i = 0; i < m.L; ++i) {
        m.dense.push_back(i < 2 ? 1.347e8 : i % 2 ? 1.382e8 : 1.531e8); m.act.push_back(6442450944.0 * 6.0 / 256.0);   // file
        m.E.push_back(i == 26 ? 2516582400.0 : i == 42 ? 2248146944.0 : 1929379840.0);                                  // file: 83.87e9 bytes together
        m.row.push_back(1024.0); m.swa.push_back(1); m.on.push_back(i <= 21);                                          // file; [76]
    }
    return m;
}
// every way's time by the plan's own calculation, no pass measured (llama_dsplit_prices_fork): one card, the dense split alone, the experts shared too; sh: each card's share of the tokens
static ppw_times real_calc(const real_model & m, double skip, double c0, uint32_t p, std::vector<double> * sh = nullptr) {
    dsxn_in in;
    in.T = p; in.L = m.L; in.c0 = c0; in.c_base = m.comp_us - m.att_us; in.b_in = in.b_out = 4096 * 4.0; in.x = 1; in.rel = { m.rel, 1.0 }; in.B = { m.link, m.link };
    for (ppx_att_kind a : m.att) { a.skip = skip; in.att_tok += a.us_cell * ppx_att_rows(a, p, c0 + p); }
    in.held = { std::vector<double>(m.L, m.held_h), std::vector<double>(m.L, m.held_x) };
    in.E = m.E; in.lB.assign(m.L, m.link); in.w_sum = 0.0;
    int n_att = 0; for (double r : m.row) { n_att += r > 0.0; }
    for (int i = 0; i < m.L; ++i) {
        in.w.push_back(m.dense[i] + m.act[i]); in.xf.push_back(m.act[i] / in.w[i]); in.w_sum += in.w[i];
        in.lcard.push_back(m.on[i]); in.att_w.push_back(m.row[i] > 0.0 ? 1.0 / n_att : 0.0);
        in.kv_b.push_back((m.swa[i] ? std::min(c0 + p, m.win + p) : c0 + p) * m.row[i] * 2.0);
    }
    if (m.timed) { const double att = in.att_tok; dsxn_timed_compute(in, m.comp_us, m.att_us, false); in.att_tok = att; }   // the pass's own attention stays (llama_dsplit_prices_fork)
    const dsxn_out o = dsxn_plan(in);
    if (sh) { *sh = o.s; }
    const double add = m.read_us + m.graph_us;
    return { o.t_one + add, o.t_split + add, dsxn_split_x_us(in, o.s, dsxn_expert_shares(in)) + add, -1.0 };
}
typedef ppw_prices<std::function<ppw_times(const ppw_place &)>> real_prices;
static real_prices real_at(const real_model & m, double skip, const ppw_book & ran = {}) { return real_prices(ran, [&m, skip](const ppw_place & q) { return real_calc(m, skip, q.c0, q.n); }); }
static plx_pass real_cost(const real_model & m, double skip, double c0, uint32_t p, const ppw_book & ran = {}) {
    plx_pass r; r.n = p;
    const ppw_times t = real_at(m, skip, ran).at({ c0, p });
    const int w = ppw_pick(t, 0.03);
    (void) real_calc(m, skip, c0, p, &r.s);
    if (w == PPW_ONE) { r.s = { 0.0, 1.0 }; }
    r.us = t[w];
    return r;
}
static std::vector<plx_pass> real_plan(const real_model & m, double skip, uint32_t n, uint32_t fit, const ppw_book & ran = {}) {
    return plx_schedule(n, fit, 64, 128, 0.0, [&](uint32_t d, uint32_t p) { return real_cost(m, skip, d, p, ran); });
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
    // the passes when the price counts the cells the kernel reads (skip 1024) and when it counts them all (0)
    {
        const real_model glm = glm53(), mimo = mimo26();
        const auto g0 = real_plan(glm, 0.0, 11457, 16384), g1 = real_plan(glm, 1024.0, 11457, 16384);
        const auto m0 = real_plan(mimo, 0.0, 32768, 16384), m1 = real_plan(mimo, 1024.0, 32768, 16384);
        show("GLM 5.3 Flash, 11457 tokens, all cells", g0); show("GLM 5.3 Flash, 11457 tokens, cells read", g1);
        show("MiMo V2.6, 32768 tokens, all cells", m0); show("MiMo V2.6, 32768 tokens, cells read", m1);
        // One pass is the fastest for GLM (925.8 prompt tokens a second against 757.5 in three), and the calculation says so before any pass ran
        const double one = real_cost(glm, 1024.0, 0.0, 11457).us, one0 = real_cost(glm, 0.0, 0.0, 11457).us;
        printf("GLM 5.3 Flash, 11457 tokens in one pass: %.1f ms, %.2f %% above the plan\n", one / 1e3, 100.0 * (one / plx_total_us(g1) - 1.0));
        CHECK(g1.size() == 1);
        CHECK(one0 / plx_total_us(g0) > one / plx_total_us(g1) && m0.size() >= m1.size());   // counting all cells speaks for more passes
        CHECK(m1.size() == 2);
        // Attention that grows without end gives no reason for more passes than none at all, where no pass is under 1024 tokens: the sum of p x (cells before + p / 2 + 256)
        // is the same for every cut. Checked by time, not by count: the search takes a third pass here for a rounding error of 3e-8 us (its loop over the largest pass
        // has no tie rule). Under 512 tokens a pass reads fewer cells (its own p against p / 2 + 256), so the limit of 1024 is part of the statement
        model f = full; f.att[0].skip = 1024.0;
        const auto fewest_costs = [&](const model & m) {   // the fewest passes' time over the best plan's
            const double few = pass_cost(m, 0, n / 2).us + pass_cost(m, n / 2, n / 2).us;
            return few / plx_total_us(plx_schedule(n, fit, 1024, 1, 0.0, [&](uint32_t d, uint32_t p) { return pass_cost(m, d, p); }));
        };
        printf("full attention, 2 passes against the best plan of 1024 tokens and more: x %.4f counting all cells, x %.4f counting the cells read\n", fewest_costs(full), fewest_costs(f));
        CHECK(fewest_costs(full) > 1.05);
        CHECK(fewest_costs(f) < 1.0 + 1e-6 && fewest_costs(recr) < 1.0 + 1e-6);
    }
    // The passes that ran, each under its way, and the plans they lead to (kernel times, uploads and places from the logs). The calculation alone hides every upload behind the
    // compute and makes one pass and two of GLM's prompt equal within a percent; the pass that ran says what a pass costs whatever its tokens
    {
        const real_model glm = glm53(), blocks = deepseek4(true), whole = deepseek4(false);
        real_model glm32 = glm53();   // the 32k prompt's server: its compute was calculated, 222.95 us a token and 678.1 of attention; launch 28.5 ms (log planner_expert_passes_...-glm-5.3-flash-3bit-32k-prompt-default-passes [412, 464])
        glm32.comp_us = 222.951 + 678.1; glm32.att_us = 678.1; glm32.graph_us = 28468.0; glm32.timed = false;
        const auto ran = [](ppw_book b, ppw_way way, double c0, uint32_t n, double us, double k0, double k1, double up) {
            const double k[2] = { k0, k1 };
            ppw_pass p; p.c0 = c0; p.n = n; p.us = us; p.wait_us = ppx_card_wait_us(us, k, 2, way != PPW_ONE); p.up_us = up;
            b.add(way, p);
            return b;
        };
        const auto total = [](const real_model & m, double skip, const ppw_book & b, std::vector<uint32_t> lens) { double us = 0.0, c = 0.0; for (uint32_t p : lens) { us += real_cost(m, skip, c, p, b).us; c += p; } return us / 1e6; };
        const auto said = [](const char * what, const real_model & m, double skip, ppw_way way, double c0, uint32_t n, double took) {
            const double c = real_calc(m, skip, c0, n)[way];
            printf("%-62s calculated %6.2f s, took %6.2f s: %+5.1f %%\n", what, c / 1e6, took, 100.0 * (c / 1e6 / took - 1.0));
        };
        printf("the calculation alone against the pass that ran:\n");
        said("GLM 5.3, 11457 tokens, one card after the other", glm, 1024.0, PPW_ONE, 0.0, 11457, 17.699);
        said("GLM 5.3, 11457 tokens, dense split", glm, 1024.0, PPW_DENSE, 0.0, 11457, 11.888);
        said("GLM 5.3, 16339 tokens after 16340, experts shared", glm32, 1024.0, PPW_SHARED, 16340.0, 16339, 13.475);
        said("DeepSeek V4, 11949 tokens after 23900, dense split", blocks, 1024.0, PPW_DENSE, 23900.0, 11949, 10.035);
        said("DeepSeek V4, 5974 tokens after 29875, experts shared", whole, 0.0, PPW_SHARED, 29875.0, 5974, 7.420);
        const ppw_book b1 = ran({}, PPW_ONE, 0.0, 11457, 17698597.0, 4890.0e3, 12551.24e3, 3311114.0), b2 = ran(b1, PPW_DENSE, 0.0, 11457, 11888333.0, 7845.49e3, 7772.88e3, 3311114.0);
        const ppw_book bd = ran({}, PPW_DENSE, 23900.0, 11949, 10035.0e3, 9191.0e3, 5739.0e3, 2394998.0), bo = ran({}, PPW_SHARED, 29875.0, 5974, 7420.0e3, 3806.0e3, 3608.0e3, 2376443.0);
        const ppw_book b32 = ran({}, PPW_SHARED, 16340.0, 16339, 13475.0e3, 9755.0e3, 9000.0e3, 3320453.0);
        printf("GLM 11457 tokens: 3 passes %.2f s, 1 pass %.2f s; measured 14.67 and 11.89 s\n", total(glm, 1024.0, b2, { 3456, 3228, 4773 }), total(glm, 1024.0, b2, { 11457 }));
        const auto o = real_plan(glm, 1024.0, 11457, 16384), a = real_plan(glm, 1024.0, 11457, 16384, b1), b = real_plan(glm, 1024.0, 11457, 16384, b2);
        show("GLM 11457 tokens, nothing ran", o); show("GLM 11457 tokens, one card ran", a); show("GLM 11457 tokens, one card and a cut ran", b);
        // the first request's one-card pass says nothing about a cut: it once added its own wait to the cut's price
        CHECK(a.size() == o.size() && std::fabs(plx_total_us(a) / plx_total_us(o) - 1.0) < 1e-9);
        CHECK(b.size() == 1);
        const auto do_ = real_plan(blocks, 1024.0, 35849, 16384), d = real_plan(blocks, 1024.0, 35849, 16384, bd), wh0 = real_plan(whole, 0.0, 35849, 16384), wh = real_plan(whole, 0.0, 35849, 16384, bo);
        show("DeepSeek 35849 tokens, nothing ran", do_); show("DeepSeek 35849 tokens", d); show("DeepSeek 35849 tokens, windows over the whole pass, nothing ran", wh0); show("DeepSeek 35849 tokens, windows over the whole pass", wh);
        CHECK(d.size() >= 3 && wh.size() > 3);                                                                                // 3 is the fewest that fit; there 6 passes measured 42.1 s, 3 passes 52.0
        const auto g0 = real_plan(glm32, 1024.0, 32679, 16384), g = real_plan(glm32, 1024.0, 32679, 16384, b32);
        show("GLM 32679 tokens, nothing ran", g0); show("GLM 32679 tokens", g);
        CHECK(g0.size() >= g.size() && g.size() == 2);
        real_model even = glm; even.rel = 1.0;                                                                                 // two equal cards
        const double e1 = real_cost(even, 1024.0, 0.0, 11457).us / plx_total_us(real_plan(even, 1024.0, 11457, 16384));   // no pass of such a machine is recorded, so nothing is checked: the calculation alone
        printf("two equal cards, GLM 11457 tokens: one pass takes %.4f of the plan's time\n", e1);
    }
    // every kind's pick at the ends of its sections beside the best equal passes of a multiple of 128 tokens under the same price: the search finds its price's optimum.
    // For a look beside measured sweeps
    {
        const uint32_t t = 32768, f = 16384;
        model win = gate; win.att[0] = { 0.08, 1024.0, 512.0 };
        struct kind { const char * name; model m; double until; };
        printf("kind          cells before   picked passes: first, longest (tokens), time (ms)   best equal pass (tokens), passes, time (ms)\n");
        for (kind k : { kind { "full", full, 0.0 }, kind { "window", win, 1024.0 }, kind { "sparse gate", gate, 8192.0 }, kind { "recurrent", recr, 0.0 } }) {
            for (auto & a : k.m.att) { a.skip = 1024.0; }
            for (double c0 : k.until > 0.0 ? std::vector<double> { 0.0, k.until, 262144.0 } : std::vector<double> { 0.0, 262144.0 }) {   // a kind without an `until` has one section
                const auto cost = [&](uint32_t d, uint32_t p) { return pass_cost(k.m, c0 + d, p); };
                const auto v = plx_schedule(t, f, 64, 128, 0.0, cost);
                double best = -1.0; uint32_t at = 0;
                for (uint32_t p = f; p >= 128; p -= 128) {   // of equal times the longest pass
                    double us = 0.0;
                    for (uint32_t d = 0; d < t; d += p) { us += cost(d, std::min(p, t - d)).us; }
                    if (best < 0.0 || us < best * (1.0 - 1e-9)) { best = us; at = p; }
                }
                uint32_t top = 0; for (const auto & p : v) { top = std::max(top, p.n); }
                printf("%-13s %12.0f   %6zu: %5u, %5u, %10.1f %31u, %4u, %10.1f\n", k.name, c0, v.size(), v[0].n, top, plx_total_us(v) / 1e3, at, (t + at - 1) / at, best / 1e3);
                CHECK(plx_total_us(v) <= best * 1.001);   // the search's grid is a 48th of this prompt, 683 tokens: deep in the context passes of 128 win by 0.07 %
            }
        }
    }
    printf("all passed\n");
}
