// What a prompt pass takes each way it can run, calculated from its inputs alone: the engine's price (llama-dsplit-fork.cpp), the replay of recorded passes and the work on the formulas
// without the cards (tests/test-passcalc-fork.cpp) all run this one function. No state, no GPU, no model.
#pragma once
#include "llama-dsv41-prune-fork.h"
#include "llama-passprice-fork.h"
#include "llama-splitplan-fork.h"

struct passcalc_prune { int pl = -1, nl = 0; int64_t kw = 0; };   // a one-card pass of a model that prunes its prompt (DeepSeek 4.1, llama-dsv41-prune-fork.h): from which layer, of how many, the rows kept
struct passcalc_in {
    dsxn_in  in;             // the cards, the layers, the pass's tokens and place, what each card's pool holds
    double   fixed = 0.0;    // us of every pass: its weights read once by the kernels, the graph's build and launch, what it sends besides the experts
    double   n_exp = 0.0;    // experts of a layer
    double   end = 0.0;      // the last cell of its request
    unsigned ways = 0;       // bit w: it can run way w (ppw_way)
    passcalc_prune pr;
};
// The PASSIN line of a token debugger's log: what a pass that ran was calculated from, how it ran and what every card did
struct passcalc_ran {
    passcalc_in p;
    int    way = 0;
    double us = 0.0, wait_us = -1.0, up_us = 0.0, calc_us = 0.0;   // calc_us: what the engine calculated then
    struct card { double tok = 0.0, fx = 0.0, dense_us = 0.0, experts_us = 0.0, upwait_us = 0.0, xwait_us = 0.0, host_us = 0.0, link_us = 0.0, span_us = 0.0; };
    std::vector<card> cards;   // tok, fx: its shares of the tokens and the experts
};
static inline std::string passcalc_save(const passcalc_ran & r) {
    dsxn_writer f;
    double way = r.way, us = r.us, wait = r.wait_us, up = r.up_us, end = r.p.end, fixed = r.p.fixed, n_exp = r.p.n_exp, ways = r.p.ways, calc = r.calc_us;
    f.num("way", way); f.num("us", us); f.num("wait", wait); f.num("up", up); f.num("end", end); f.num("fixed", fixed); f.num("n_exp", n_exp); f.num("ways", ways); f.num("calc", calc);
    std::vector<double> pr = { (double) r.p.pr.pl, (double) r.p.pr.nl, (double) r.p.pr.kw };
    f.list("prune", pr);
    for (size_t i = 0; i < r.cards.size(); ++i) {
        const auto & c = r.cards[i];
        std::vector<double> v = { c.tok, c.fx, c.dense_us, c.experts_us, c.upwait_us, c.xwait_us, c.host_us, c.link_us, c.span_us };
        f.list(("card" + std::to_string(i)).c_str(), v);
    }
    return f.o + " " + dsxn_save(r.p.in);
}
static inline passcalc_ran passcalc_load(const std::string & line) {
    dsxn_reader f { line };
    passcalc_ran r;
    f.num("way", r.way); f.num("us", r.us); f.num("wait", r.wait_us); f.num("up", r.up_us); f.num("end", r.p.end); f.num("fixed", r.p.fixed); f.num("n_exp", r.p.n_exp); f.num("ways", r.p.ways); f.num("calc", r.calc_us);
    std::vector<double> pr;
    f.list("prune", pr);
    if (pr.size() == 3) { r.p.pr.pl = (int) pr[0]; r.p.pr.nl = (int) pr[1]; r.p.pr.kw = (int64_t) pr[2]; }
    for (int i = 0; i < 16; ++i) {
        std::vector<double> v;
        f.list(("card" + std::to_string(i)).c_str(), v);
        if (v.size() != 9) { break; }
        r.cards.push_back({ v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8] });
    }
    r.p.in = dsxn_load(line);
    return r;
}
// s (if asked): each card's share of the tokens in a cut
static inline ppw_times passcalc(const passcalc_in & p, std::vector<double> * s = nullptr) {
    const dsxn_in & in = p.in;
    const dsxn_out o = dsxn_plan(in);
    ppw_times t = { -1.0, -1.0, -1.0, -1.0 };
    const auto can = [&](int w) { return (p.ways >> w & 1u) != 0; };
    if (can(PPW_ONE) && o.t_one > 0.0) {
        double up = 0.0;   // a pruning model computes less in a one-card pass, its uploads stay
        for (int il = 0; il < in.L; ++il) { const int i = in.lcard[il] >= 0 ? in.lcard[il] : in.x; up += in.E[il] * (1.0 - in.held[i][il]) / (in.B[i] * 1e3); }
        t[PPW_ONE] = p.fixed + std::max(up, o.t_one * dsv41_pass_work_share_fork(p.pr.pl, p.pr.nl, (int64_t) in.c0, (int64_t) in.T, (int64_t) p.end - 1, p.pr.kw));
    }
    if (o.t_split > 0.0) {
        if (can(PPW_DENSE)) { t[PPW_DENSE] = p.fixed + o.t_split; }
        if (can(PPW_SHARED)) {
            const std::vector<double> fx = dsxn_expert_shares(in);
            if ((1.0 - fx[in.x]) * p.n_exp >= 1.0) { t[PPW_SHARED] = p.fixed + dsxn_split_x_us(in, o.s, fx); }   // the other cards hold at least one expert of a layer, else it is the dense split
        }
        if (can(PPW_LAYERS)) { const dsxn_layers_out lo = dsxn_split_layers_us(in, o.s); if (lo.K > 0) { t[PPW_LAYERS] = p.fixed + lo.t; } }
    }
    if (s) { *s = o.s; }
    return t;
}
