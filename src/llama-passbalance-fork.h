// The shared pass planner of dense and expert models: a prompt call's passes, first to last, each with its length and every card's share. Pure functions, no GPU and
// no model (tests/test-passbalance-fork.cpp). The time of one pass comes from the caller (dsxn_plan for a split pass: the longer of compute and upload, per card);
// this file only searches the lengths, so both model kinds run the same search.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

struct plx_pass { uint32_t n = 0; double us = 0.0; std::vector<double> s; };   // tokens, time, each card's share of the tokens

// The lengths with the least total time, n tokens in passes of at most `fit` (what the pools lend) and at least `least`. cost(done, p): the pass of p tokens after
// `done` tokens of the call. back_us_tok: once a call, per token of its largest pass (the weights its graph pushed off the card come back for the answer).
// Lengths may differ along the prompt: attention that grows wants short passes up to its sparse gate or full window and the longest after it. The pass borders lie
// on a grid of G steps, a multiple of the fewest passes that fit, so the plan with the fewest equal passes is always among those compared.
// step: every border but the prompt's end is a multiple of it, the kernels' tiles (128 tokens; until 2026-12-26 a border lay anywhere: 3342 + 3342 + 4773 of 11457
// tokens). A largest pass off the step counts as the multiple below it, but a prompt that fits in one pass stays one, whatever its length. The last
// pass is the rest and may be shorter than `least` where a pass costs nothing fixed (every real price holds a fixed part). 1: any border.
template <class F>
static inline std::vector<plx_pass> plx_schedule(uint32_t n, uint32_t fit, uint32_t least, uint32_t step, double back_us_tok, F && cost) {
    std::vector<plx_pass> best;
    if (n == 0 || fit == 0) { return best; }
    if (step == 0 || fit < step) { step = 1; }
    const uint32_t most = fit / step * step;                       // the longest pass that fits, on the step
    const uint32_t k0 = n <= fit ? 1 : (n + most - 1) / most;
    uint32_t m = std::max<uint32_t>(2, (48 + k0 - 1) / k0);   // steps in the longest pass: the grid's fineness, not a limit on the lengths
    while (m > 1 && n / (k0 * m) < std::max(least, step)) { m--; }
    const uint32_t G = k0 * m;
    // no two nodes coincide: a grid step is at least `step` long, or (m = 1, most = step) more than step x (k0 - 1) / k0 long: node i is then i x step
    const auto node = [&](uint32_t i) { return i >= G ? n : (uint32_t) std::min<uint64_t>(n, ((uint64_t) i * n + (uint64_t) G * step - 1) / ((uint64_t) G * step) * step); };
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
static inline double plx_total_us(const std::vector<plx_pass> & v) { double t = 0.0; for (const auto & p : v) { t += p.us; } return t; }
