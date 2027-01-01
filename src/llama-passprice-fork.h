// What a prompt pass costs, by the way it runs: one price for the planner that cuts a prompt into passes and for the one that puts a pass on one card or cuts it over the
// cards. A price is a calculation (dsxn_plan: every layer's uploads and compute) corrected by a measured pass.
// A measured pass speaks for the way it ran and for nothing else, so its numbers are private here and leave only as the price of a named way. As bare numbers they were
// used for whatever stood next to them: a one-card pass's wait was added to the split's price, a start value stayed on every price, a rate and a factor learned from the
// same pass were both applied, a limit was read as a time. Pure functions, no GPU and no model (tests/test-passprice-fork.cpp).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

enum ppw_way { PPW_ONE = 0,      // no cut: each layer runs where it sits
               PPW_DENSE = 1,    // the tokens cut over the cards, every expert on the expert card
               PPW_SHARED = 2,   // the same, every layer's experts shared over the cards
               PPW_LAYERS = 3,   // the same, whole layers of experts on the other cards
               PPW_WAYS = 4 };
static inline const char * ppw_name(int w) {
    static const char * const n[PPW_WAYS] = { "one card", "dense split", "dense split + experts shared", "dense split + whole expert layers" };
    return w >= 0 && w < PPW_WAYS ? n[w] : "?";
}
// the way a pass ran, by what its graph was built with, not by the decision: a fixed option or experts that found no room on the other cards overrule that one, and a pass filed under
// another way teaches that way's price a time it never took
static inline ppw_way ppw_ran(bool cut, bool others_hold_experts, bool whole_layers) {
    return !cut ? PPW_ONE : !others_hold_experts ? PPW_DENSE : whole_layers ? PPW_LAYERS : PPW_SHARED;
}
typedef std::array<double, PPW_WAYS> ppw_times;   // a pass's time each way (us); <= 0: it cannot run that way

struct ppw_place { double c0 = 0.0; uint32_t n = 0; double end = 0.0; };   // the cells before a pass, its tokens, the last cell of its request (a model that prunes its prompt computes less far from it)
struct ppw_pass : ppw_place {   // a pass that ran
    double   us = 0.0;          // what it took, without one-off work (the fill of the weight copies)
    double   wait_us = -1.0;    // how long its cards stood without a kernel; < 0: not stamped
    double   up_us = 0.0;       // its expert upload alone: the most of that wait that comes back with every pass (the rest is hand-offs, which grow with the tokens)
};

class ppw_book {
    std::vector<ppw_pass> seen[PPW_WAYS];   // the newest last
    template <class Calc> friend class ppw_prices;
public:
    void add(ppw_way w, const ppw_pass & p) {
        if (w < 0 || w >= PPW_WAYS || p.n == 0 || !(p.us > 0.0)) { return; }
        auto & v = seen[w];
        // the same length at the same place again: the new time replaces the old one, so a state that is over (a draft loaded, a card's power) does not stay in the price
        v.erase(std::remove_if(v.begin(), v.end(), [&](const ppw_pass & q) { return q.n == p.n && q.c0 == p.c0 && q.end == p.end; }), v.end());
        if (v.size() >= 32) { v.erase(v.begin()); }   // memory only: a request has fewer lengths
        v.push_back(p);
    }
    int  count(int w) const { return w >= 0 && w < PPW_WAYS ? (int) seen[w].size() : 0; }
    void clear() { for (auto & v : seen) { v.clear(); } }
};

// The prices of one planning step. Every recorded pass is calculated again with what is known now: a rate measured since is in the calculation already, so only what the
// calculation still misses is left for the correction, and no measurement counts twice. calc(ppw_place) -> ppw_times
template <class Calc> class ppw_prices {
    struct rec { ppw_pass p; double own; };
    Calc             calc;
    std::vector<rec> seen[PPW_WAYS];

    // the recorded pass nearest in length, then in place, then the newest
    const rec * nearest(int w, double c0, uint32_t n) const {
        const rec * b = nullptr;
        double bl = 0.0, bc = 0.0;
        for (auto r = seen[w].rbegin(); r != seen[w].rend(); ++r) {
            const double l = std::fabs(std::log((double) n / (double) r->p.n)), c = std::fabs(c0 - r->p.c0);
            if (!b || l < bl || (l == bl && c < bc)) { b = &*r; bl = l; bc = c; }
        }
        return b;
    }
    double corrected(int w, double c0, uint32_t n, double us) const {
        const rec * r = nearest(w, c0, n);
        // A cut that never ran takes what the calculation missed on another cut: they share the hand-offs and the attention, and an untried way priced without the miss
        // the others showed always looks the fastest. No cut ran: the calculation as it stands, from the rates this machine measured at its start. No start value: it
        // was one number for every model and every machine, and it stayed
        for (int o = PPW_DENSE; !r && w != PPW_ONE && o < PPW_WAYS; ++o) { r = nearest(o, c0, n); }
        if (!r) { return us; }
        const double add = std::min({ std::max(0.0, r->p.wait_us), std::max(0.0, r->p.up_us), std::max(0.0, r->p.us - r->own) });   // once a pass, whatever its length: it decides how many passes
        return us * (r->p.us - add) / r->own + add;
    }
public:
    ppw_prices(const ppw_book & b, Calc c) : calc(std::move(c)) {
        for (int w = 0; w < PPW_WAYS; ++w) {
            for (const ppw_pass & p : b.seen[w]) { const double own = calc(p)[w]; if (own > 0.0) { seen[w].push_back({ p, own }); } }
        }
    }
    // the corrected times; bare (if asked): the calculation alone. The difference is what the calculation does not know yet, and the log names it
    ppw_times at(const ppw_place & q, ppw_times * bare = nullptr) const {
        ppw_times t = calc(q);
        if (bare) { *bare = t; }
        for (int w = 0; w < PPW_WAYS; ++w) { if (t[w] > 0.0) { t[w] = corrected(w, q.c0, q.n, t[w]); } }
        return t;
    }
};

typedef std::function<ppw_times(const ppw_place & q, ppw_times * bare, std::vector<double> * s)> ppw_price_fn;   // one planning step's prices; s (if asked): each card's share of a cut's tokens
// The fastest cut, -1: none can run
static inline int ppw_cut(const ppw_times & t) {
    int c = -1;
    for (int w = PPW_DENSE; w < PPW_WAYS; ++w) { if (t[w] > 0.0 && (c < 0 || t[w] < t[c])) { c = w; } }
    return c;
}
// The way a pass runs: the fastest cut where it beats one card by more than min_win of its time (the second card serves something else, or saves its power), else one card
static inline int ppw_pick(const ppw_times & t, double min_win) {
    const int c = ppw_cut(t);
    return c > 0 && (!(t[PPW_ONE] > 0.0) || t[c] < (1.0 - min_win) * t[PPW_ONE]) ? c : PPW_ONE;
}
// A cut pass the pool refused: two cut passes of half the tokens, or the whole on one card? The same margin as above. A refusal of the half asks again at its own length
static inline bool ppw_cut_in_two(const ppw_price_fn & price, const ppw_place & q, double min_win) {
    if (!price || q.n < 2) { return false; }
    const uint32_t a = q.n - q.n / 2;
    const ppw_times one = price(q, nullptr, nullptr), t1 = price({ q.c0, a, q.end }, nullptr, nullptr), t2 = price({ q.c0 + a, q.n - a, q.end }, nullptr, nullptr);
    const int c1 = ppw_cut(t1), c2 = ppw_cut(t2);
    return c1 > 0 && c2 > 0 && (!(one[PPW_ONE] > 0.0) || t1[c1] + t2[c2] < (1.0 - min_win) * one[PPW_ONE]);
}
