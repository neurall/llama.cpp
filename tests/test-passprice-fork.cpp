// The price of a prompt pass by the way it runs (src/llama-passprice-fork.h), against the whole class of planner faults where a number measured in one situation was used
// in another: random machines, random orders of passes, and what must hold after every one of them. The old rules are kept here to show that these checks catch them.
#include "../src/llama-passprice-fork.h"
#include <cstdio>
#include <random>

static int n_bad = 0;
static void report(const char * what, bool ok) { printf("%-118s %s\n", what, ok ? "ok" : "FAIL"); n_bad += !ok; }
static bool near(double a, double b, double rel) { return std::fabs(a - b) <= rel * std::max(std::fabs(a), std::fabs(b)); }

// A machine: what each way really takes, and the calculation the planner has of it. The calculation knows uploads and compute with rates that are off, and no waits
struct machine {
    double up_s, tok_us, att_us, sat;          // a pass's uploads (us), compute and attention a token (us), the cells where attention stops growing
    double share[PPW_WAYS];                    // each way's part of the compute (one card 1)
    double upart[PPW_WAYS];                    // and of the upload
    double miss[PPW_WAYS], wait[PPW_WAYS];     // what the calculation misses: a factor on the pass and a wait that comes back with every pass
    double rate_tok = 1.0;                     // the calculation's error in the compute a token; a pass that measures it sets it to 1
    double part(int w, double c0, double n, double r) const {
        const double att = att_us * std::min(sat, c0 + 0.5 * n) / 1000.0;
        return std::max(up_s * upart[w], n * (tok_us * r + att) * share[w]);
    }
    double calc(int w, double c0, double n) const { return part(w, c0, n, rate_tok); }
    double took(int w, double c0, double n) const { return part(w, c0, n, 1.0) * miss[w] + wait[w]; }
    ppw_times calc_all(double c0, uint32_t n) const { ppw_times t; for (int w = 0; w < PPW_WAYS; ++w) { t[w] = calc(w, c0, n); } return t; }
    ppw_pass pass(int w, double c0, uint32_t n) const {
        ppw_pass p; p.c0 = c0; p.n = n; p.us = took(w, c0, n); p.up_us = up_s * upart[w];
        p.wait_us = std::max(0.0, p.us - n * (tok_us + att_us * std::min(sat, c0 + 0.5 * n) / 1000.0) * share[w]);   // no kernel ran in the rest
        return p;
    }
};
typedef std::mt19937 rng_t;
static double uni(rng_t & r, double a, double b) { return a + (b - a) * (double) r() / 4294967295.0; }
static machine random_machine(rng_t & r) {
    machine m;
    m.up_s = uni(r, 0.5e6, 10e6); m.tok_us = uni(r, 50, 3000); m.att_us = uni(r, 0, 300); m.sat = uni(r, 0, 1) < 0.5 ? uni(r, 1000, 8000) : 1e9;
    const double s = uni(r, 0.5, 0.9);
    const double sh[PPW_WAYS] = { 1.0, s, s * uni(r, 0.7, 1.0), s * uni(r, 0.8, 1.0) }, up[PPW_WAYS] = { 1.0, 1.0, uni(r, 0.5, 0.7), uni(r, 0.5, 1.0) };
    for (int w = 0; w < PPW_WAYS; ++w) { m.share[w] = sh[w]; m.upart[w] = up[w]; m.miss[w] = uni(r, 0.9, w == PPW_ONE ? 1.3 : 2.5); m.wait[w] = uni(r, 0, 0.3) * m.up_s; }
    m.rate_tok = uni(r, 0.7, 1.4);
    return m;
}
static uint32_t some_len(rng_t & r) { return 128u * (1u + r() % 64u); }
static double some_pos(rng_t & r) { return 512.0 * (r() % 40u); }

// The planner's old bookkeeping: the last pass's wait added to every way's price, a start value on every cut's price that nothing replaced
struct old_rule {
    double wait = 0.0;
    void add(int, const ppw_pass & p) { wait = std::min(p.wait_us, p.up_us); }
    ppw_times at(const machine & m, double c0, uint32_t n) const {
        ppw_times t = m.calc_all(c0, n);
        for (int w = 0; w < PPW_WAYS; ++w) { t[w] = t[w] * (w == PPW_ONE ? 1.0 : 1.25) + wait; }
        return t;
    }
};
struct new_rule {
    ppw_book b;
    void add(int w, const ppw_pass & p) { b.add((ppw_way) w, p); }
    ppw_times at(const machine & m, double c0, uint32_t n) const { return ppw_prices(b, [&](const ppw_place & q) { return m.calc_all(q.c0, q.n); }).at({ c0, n }); }
};

struct verdict { int own = 0, cross = 0, twice = 0, again = 0, picks = 0, wrong = 0; double lost = 0.0; };   // again: picked once more although its measured time was above another way's price
// What must hold after every measured pass, whatever machine and order
template <class Rule> static verdict class_check(int machines, unsigned seed) {
    verdict v;
    rng_t r(seed);
    for (int k = 0; k < machines; ++k) {
        machine m = random_machine(r);
        Rule R;
        bool ran[PPW_WAYS] = {};
        for (int i = 0; i < 24; ++i) {
            const int w = (int) (r() % PPW_WAYS);
            const uint32_t n = some_len(r);
            const double c0 = some_pos(r);
            const double qc = some_pos(r); const uint32_t qn = some_len(r);
            const ppw_times before = R.at(m, qc, qn);
            const ppw_pass p = m.pass(w, c0, n);
            R.add(w, p);
            // 1. the pass just measured costs what it took: nothing of it missing, nothing counted twice
            v.own += !near(R.at(m, c0, n)[w], p.us, 1e-9);
            // 2. the other ways that ran before keep their price: a pass says nothing about a way it did not run
            const ppw_times after = R.at(m, qc, qn);
            for (int o = 0; o < PPW_WAYS; ++o) { v.cross += o != w && ran[o] && after[o] != before[o]; }
            ran[w] = true;
            // 3. a rate measured since goes into the calculation; the pass still costs what it took
            const double old_rate = m.rate_tok;
            m.rate_tok = i % 3 == 2 ? 1.0 : old_rate;
            v.twice += !near(R.at(m, c0, n)[w], p.us, 1e-9);
        }
        // 4. a place planned again and again: a way that took longer than another one is priced is not picked there again
        for (int i = 0; i < 6; ++i) {
            const uint32_t n = some_len(r); const double c0 = some_pos(r);
            int last = -1; double last_took = 0.0;
            for (int t = 0; t < 4; ++t) {
                const ppw_times q = R.at(m, c0, n);
                const int w = ppw_pick(q, 0.0);
                if (w == last) { for (int o = 0; o < PPW_WAYS; ++o) { if (q[o] < last_took * (1.0 - 1e-9)) { v.again++; break; } } }
                int best = 0; for (int o = 1; o < PPW_WAYS; ++o) { if (m.took(o, c0, n) < m.took(best, c0, n)) { best = o; } }
                const double took = m.took(w, c0, n), least = m.took(best, c0, n);
                v.picks++; v.wrong += took > least * (1.0 + 1e-9); v.lost += took / least - 1.0;
                R.add(w, m.pass(w, c0, n));
                last = w; last_took = took;
            }
        }
    }
    return v;
}

int main() {
    const verdict o = class_check<old_rule>(400, 1), n = class_check<new_rule>(400, 1);
    printf("400 random machines, 24 passes each in random ways, then 6 places picked 4 times\n");
    printf("%-10s %22s %22s %22s %22s %14s %16s\n", "rule", "own time missed", "moved another way", "counted twice", "same mistake twice", "wrong picks", "time lost, mean");
    for (const auto & x : { std::make_pair("old", o), std::make_pair("new", n) }) {
        printf("%-10s %22d %22d %22d %22d %8d/%d %15.1f%%\n", x.first, x.second.own, x.second.cross, x.second.twice, x.second.again, x.second.wrong, x.second.picks, 100.0 * x.second.lost / x.second.picks);
    }
    report("a measured pass costs what it took, whatever ran before it", n.own == 0);
    report("a pass moves no other way's price", n.cross == 0);
    report("a rate measured since is not in the calculation and in the correction", n.twice == 0);
    report("a way that took longer than another one is priced is not picked there again", n.again == 0);
    report("the picks lose under a twentieth of what the old rules lost", n.lost < 0.05 * o.lost);
    report("the old rules fail the first two checks: the test sees this class", o.own > 0 && o.cross > 0);

    {   // no start value; an untried cut takes what the tried one missed
        const auto calc = [](const ppw_place & q) { return ppw_times { 2000.0 * q.n, 1000.0 * q.n, 800.0 * q.n, -1.0 }; };
        ppw_book b;
        const ppw_times t0 = ppw_prices(b, calc).at({ 0.0, 1000 });
        ppw_pass p; p.n = 1000; p.us = 1600.0e3; p.wait_us = 0.0;
        b.add(PPW_SHARED, p);
        const ppw_times t1 = ppw_prices(b, calc).at({ 0.0, 2000 });
        report("before any pass: every way as calculated, no start value; a way that cannot run stays out", t0[0] == 2.0e6 && t0[1] == 1.0e6 && t0[2] == 0.8e6 && t0[3] < 0.0);
        report("after one shared pass that took twice its calculation: both cuts twice theirs, one card as it was", near(t1[2], 3.2e6, 1e-12) && near(t1[1], 4.0e6, 1e-12) && t1[0] == 4.0e6);
        report("ppw_pick: one card unless a cut beats it by the least win", ppw_pick({ 100.0, 98.0, 99.0, -1.0 }, 0.03) == PPW_ONE && ppw_pick({ 100.0, 98.0, 96.0, -1.0 }, 0.03) == PPW_SHARED && ppw_pick({ 100.0, -1.0, -1.0, -1.0 }, 0.0) == PPW_ONE);
    }
    {   // the wait comes back with every pass, so it decides how many passes: 12,000 tokens, 6 s of compute, 3 s of upload of which every pass waited 2 s
        const auto calc = [](const ppw_place & q) { const double t = std::max(3.0e6, 500.0 * q.n); return ppw_times { t, -1.0, -1.0, -1.0 }; };
        ppw_book b;
        ppw_pass p; p.n = 12000; p.us = 8.0e6; p.wait_us = 2.0e6; p.up_us = 3.0e6;
        b.add(PPW_ONE, p);
        const auto P = ppw_prices(b, calc);
        report("one pass 8 s, two passes 10 s: the wait is an amount a pass, not a factor", near(P.at({ 0.0, 12000 })[0], 8.0e6, 1e-12) && near(P.at({ 0.0, 6000 })[0] + P.at({ 6000.0, 6000 })[0], 10.0e6, 1e-12));
    }
    {   // GLM 5.4 IQ2_XXS, two RTX 3090, the first request of a server. The shared split's calculation as the run's log printed it, the times as measured (s); that log has no
        // calculation of one card, so its column holds what one card takes at these lengths. The fitted formula that decided until now priced the shared split at 12.8 and 19.0 s at
        // 4,096 and 8,192 cells, its attention growing with every cell, and one card ran both passes
        struct at { double c0; uint32_t n; double one, shared; };
        const at A[] = { { 0, 1024, 9.6, 5.09 }, { 0, 2048, 9.9, 5.23 }, { 0, 4096, 13.9, 7.60 }, { 4096, 4096, 14.4, 9.23 }, { 8192, 4096, 14.4, 9.23 } };
        const auto calc = [&](const ppw_place & q) { ppw_times t = { -1.0, -1.0, -1.0, -1.0 }; for (const at & a : A) { if (a.c0 == q.c0 && a.n == q.n) { t[PPW_ONE] = 1e6 * a.one; t[PPW_SHARED] = 1e6 * a.shared; } } return t; };
        ppw_book b;
        const auto ran = [&](ppw_way w, double c0, uint32_t k, double s) { ppw_pass p; p.c0 = c0; p.n = k; p.us = 1e6 * s; b.add(w, p); };
        ran(PPW_SHARED, 0, 1024, 5.20); ran(PPW_SHARED, 0, 2048, 5.36); ran(PPW_ONE, 0, 2048, 9.73); ran(PPW_SHARED, 0, 4096, 7.47);
        const auto P = ppw_prices(b, calc);
        const ppw_times t4 = P.at({ 4096, 4096 }), t8 = P.at({ 8192, 4096 });
        printf("GLM 5.4, 4,096 tokens at 4,096 and 8,192 cells: one card %.1f, %.1f s; shared %.1f, %.1f s; took 13.7, 14.9 s on one card, 8.2 s shared\n", t4[0] / 1e6, t8[0] / 1e6, t4[2] / 1e6, t8[2] / 1e6);
        report("GLM 5.4: both passes cut over the cards, priced within 15 % of what they take", ppw_pick(t4, 0.03) == PPW_SHARED && ppw_pick(t8, 0.03) == PPW_SHARED && near(t4[2], 8.2e6, 0.15) && near(t4[0], 13.7e6, 0.15));
    }
    {   // A decision can be overruled: a fixed share of the experts, experts that found no room on the other cards. MiMo, 4,096 tokens: one card 3.40 s, dense split 3.46, experts shared
        // 2.15. Filed under the decided way (the rule before) such a pass gave the dense split's price the shared split's time, 2.14 s, and the next pick took it
        const ppw_times takes = { 3.40e6, 3.46e6, 2.15e6, 2.60e6 };
        const auto calc = [&](const ppw_place &) { return takes; };
        int wrong_ran = 0, wrong_decided = 0;
        for (int decided = PPW_DENSE; decided < PPW_WAYS; ++decided) {
            for (const bool hold : { false, true }) {
                for (const bool layers : { false, true }) {
                    const ppw_way ran = ppw_ran(true, hold, layers);
                    ppw_pass p; p.n = 4096; p.us = takes[ran]; p.wait_us = 0.0;
                    ppw_book r, d; r.add(ran, p); d.add((ppw_way) decided, p);
                    const ppw_times tr = ppw_prices(r, calc).at({ 4096.0, 4096 }), td = ppw_prices(d, calc).at({ 4096.0, 4096 });
                    for (int w = 0; w < PPW_WAYS; ++w) { wrong_ran += !near(tr[w], takes[w], 1e-9); wrong_decided += !near(td[w], takes[w], 1e-9); }
                }
            }
        }
        printf("a pass that ran another way than decided: %d prices wrong when filed under the way it ran, %d when filed under the decision\n", wrong_ran, wrong_decided);
        report("a pass is filed under the way it ran, whatever was decided", wrong_ran == 0 && wrong_decided > 0 && ppw_ran(false, true, true) == PPW_ONE && ppw_ran(true, false, true) == PPW_DENSE);
    }
    {   // A cut pass the pool refused. Ling 3.3, 13,163 tokens, two RTX 3090: one card 15.25 s, the cut 9.57 s and 126 MiB short of room, two cuts of half the tokens 9.87 s.
        // Until now it ran whole on one card. Where the experts' upload is most of a pass, two cuts cost more than one card and it stays there
        const auto at = [](double up) { return ppw_price_fn([up](const ppw_place & q, ppw_times *, std::vector<double> *) {
            return ppw_times { 1e6 * (up + q.n * 12.0 / 13163), -1.0, q.n < 2048 ? -1.0 : 1e6 * (up / 10 + q.n * 9.27 / 13163), -1.0 }; }); };
        const auto dear = ppw_price_fn([](const ppw_place & q, ppw_times *, std::vector<double> *) { return ppw_times { 1e6 * (8.0 + q.n * 1e-4), -1.0, 1e6 * (6.0 + q.n * 1e-4), -1.0 }; });
        report("a refused cut runs as two cuts where they beat one card", ppw_cut_in_two(at(3.25), { 0.0, 13163, 13163.0 }, 0.03));
        report("two cuts that take longer than one card: one card", !ppw_cut_in_two(dear, { 0.0, 13163, 13163.0 }, 0.03));
        report("halves too short to cut: one card", !ppw_cut_in_two(at(3.25), { 0.0, 3000, 3000.0 }, 0.03));
        report("no price known: one card, as before", !ppw_cut_in_two(ppw_price_fn(), { 0.0, 13163, 13163.0 }, 0.03));
    }
    printf("%s\n", n_bad ? "FAILED" : "all passed");
    return n_bad != 0;
}
