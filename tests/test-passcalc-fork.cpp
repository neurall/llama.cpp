// Recorded prompt passes calculated again without the cards (src/llama-passcalc-fork.h). A recorded pass is a PASSIN line of a token debugger's log: everything the calculation read, how the
// pass ran, what it took, what each card did.
//   test-passcalc-fork                 a pass written and read back calculates to the same time; the recorded passes below calculate as the engine did
//   test-passcalc-fork NAME=LOG ...    how far the calculation is from what the passes of these logs took, per model and way (the work on the formulas)
#include "../src/llama-passcalc-fork.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <random>

static int n_bad = 0;
static void report(const char * what, bool ok) { printf("%-118s %s\n", what, ok ? "ok" : "FAIL"); n_bad += !ok; }

struct miss { std::vector<double> v; void add(double x) { v.push_back(x); }
    double at(double q) const { if (v.empty()) { return 0.0; } auto w = v; std::sort(w.begin(), w.end()); return w[std::min(w.size() - 1, (size_t) (q * (double) w.size()))]; }
    double mean_abs() const { double a = 0.0; for (double x : v) { a += std::fabs(x); } return v.empty() ? 0.0 : a / (double) v.size(); }
    double worst() const { double b = 0.0; for (double x : v) { if (std::fabs(x) > std::fabs(b)) { b = x; } } return b; } };

static std::vector<passcalc_ran> read_log(const char * path) {
    std::ifstream f(path);
    std::vector<passcalc_ran> r;
    for (std::string l; std::getline(f, l);) {
        l.erase(std::remove(l.begin(), l.end(), '\0'), l.end());
        const size_t p = l.find("PASSIN ");
        if (p != std::string::npos) { r.push_back(passcalc_load(l.substr(p + 7))); }
    }
    return r;
}

// the calculation with the shares the pass ran with, not its own best ones: what is left is the calculation's own miss
static double with_its_shares(const passcalc_ran & r) {
    if (r.way == PPW_ONE) { const ppw_times t = passcalc(r.p); return t[PPW_ONE]; }
    std::vector<double> s, fx;
    for (const auto & c : r.cards) { s.push_back(c.tok); if (r.way == PPW_SHARED) { fx.push_back(c.fx); } }
    return r.p.fixed + dsxn_cut_us(r.p.in, s, fx);
}

static void logs(int argc, char ** argv) {
    printf("%-18s %-34s %6s | %-31s | %-31s | %s\n", "", "", "", "calculated / took - 1 (%)", "with the shares that ran (%)", "each card: calculated / ran - 1 (%), median: dense, experts");
    printf("%-18s %-34s %6s | %7s %7s %7s %7s | %7s %7s %7s %7s |\n", "model", "way", "passes", "median", "mean", "worst", "9 of 10", "median", "mean", "worst", "9 of 10");
    std::map<int, miss> all;
    for (int a = 1; a < argc; ++a) {
        const char * eq = strchr(argv[a], '=');
        const std::string name = eq ? std::string(argv[a], eq - argv[a]) : argv[a];
        const auto R = read_log(eq ? eq + 1 : argv[a]);
        for (int w = 0; w < PPW_WAYS; ++w) {
            miss m, ms, ab, abs_s; std::vector<miss> d(8), x(8);
            size_t n_cards = 0;
            for (const auto & r : R) {
                if (r.way != w || !(r.us > 0.0)) { continue; }
                const ppw_times t = passcalc(r.p);
                if (t[w] > 0.0) { const double e = 100.0 * (t[w] / r.us - 1.0); m.add(e); ab.add(std::fabs(e)); all[w].add(e); }
                const double e = 100.0 * (with_its_shares(r) / r.us - 1.0); ms.add(e); abs_s.add(std::fabs(e));
                std::vector<double> s, fx;
                if (w != PPW_ONE) { for (const auto & c : r.cards) { s.push_back(c.tok); if (w == PPW_SHARED) { fx.push_back(c.fx); } } }
                const auto c = dsxn_parts(r.p.in, s, fx);
                n_cards = std::max(n_cards, c.size());
                for (size_t i = 0; i < c.size() && i < r.cards.size() && i < 8; ++i) {
                    if (r.cards[i].dense_us > 2e4 && c[i].dense > 0.0)     { d[i].add(100.0 * (c[i].dense / r.cards[i].dense_us - 1.0)); }
                    if (r.cards[i].experts_us > 2e4 && c[i].experts > 0.0) { x[i].add(100.0 * (c[i].experts / r.cards[i].experts_us - 1.0)); }
                }
            }
            if (ms.v.empty()) { continue; }
            printf("%-18s %-34s %6zu | %+7.1f %7.1f %+7.1f %7.1f | %+7.1f %7.1f %+7.1f %7.1f |", name.c_str(), ppw_name(w), ms.v.size(), m.at(0.5), m.mean_abs(), m.worst(), ab.at(0.9), ms.at(0.5), ms.mean_abs(), ms.worst(), abs_s.at(0.9));
            for (size_t i = 0; i < n_cards && i < 8; ++i) { printf(" %+.0f, %+.0f;", d[i].at(0.5), x[i].at(0.5)); }
            printf("\n");
        }
    }
    for (auto & e : all) { printf("%-18s %-34s %6zu | %+7.1f %7.1f %+7.1f\n", "all", ppw_name(e.first), e.second.v.size(), e.second.at(0.5), e.second.mean_abs(), e.second.worst()); }
}

int main(int argc, char ** argv) {
    if (argc > 1) { logs(argc, argv); return 0; }
    {   // written and read back: the same calculation, whatever the pass
        std::mt19937 rng(11);
        std::uniform_real_distribution<double> u(0.05, 1.0);
        bool same = true;
        for (int it = 0; it < 300; ++it) {
            passcalc_ran r;
            dsxn_in & in = r.p.in;
            const int n = 1 + it % 4;
            in.L = 20 + it % 50; in.T = 128 * (1 + it % 64); in.x = n - 1; in.c0 = 128.0 * (it % 90);
            for (int il = 0; il < in.L; ++il) {
                in.w.push_back(u(rng)); in.xf.push_back(il < 3 ? 0.0 : u(rng)); in.E.push_back(il < 3 ? 0.0 : 1e9 * u(rng)); in.kv_b.push_back(1e7 * u(rng)); in.att_w.push_back(1.0 / in.L);
                in.lcard.push_back(il % n); in.lB.push_back(24.0); in.w_sum += in.w.back();
            }
            in.c_base = 900.0 * u(rng); in.att_tok = 400.0 * u(rng); in.b_in = in.b_out = 16384.0;
            for (int i = 0; i < n; ++i) { in.rel.push_back(i + 1 < n ? u(rng) : 1.0); in.B.push_back(26.0 * u(rng)); in.held.push_back(std::vector<double>(in.L, 0.3 * u(rng))); }
            r.p.fixed = 1e5 * u(rng); r.p.n_exp = 256; r.p.end = in.c0 + (double) in.T + 5000.0; r.p.ways = n > 1 ? 15u : 1u;
            if (it % 3 == 0) { r.p.pr = { 11, in.L, 512 }; }
            r.way = it % PPW_WAYS; r.us = 1e6; r.calc_us = 9e5;
            for (int i = 0; i < n; ++i) { r.cards.push_back({ 1.0 / n, 1.0 / n, 1e5, 2e5, 0, 0, 3e4, 0, 9e5 }); }
            const std::string l = passcalc_save(r);
            const passcalc_ran b = passcalc_load("12.34.567 W PASSIN " + l);
            const ppw_times t = passcalc(r.p), q = passcalc(b.p);
            for (int w = 0; w < PPW_WAYS; ++w) { same = same && std::fabs(t[w] - q[w]) <= 1e-6 * std::fabs(t[w]); }
            same = same && passcalc_save(b) == l && b.cards.size() == r.cards.size() && b.way == r.way;
        }
        report("300 random passes written as a log line and read back calculate to the same times, every way", same);
    }
    printf("%s\n", n_bad ? "FAILED" : "all passed");
    return n_bad != 0;
}
