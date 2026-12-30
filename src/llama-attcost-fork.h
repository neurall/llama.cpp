#pragma once
// What the attention of a pass costs on one card, from the attention nodes of the built graph: one predictor per type, summed. A node says its type, how often it runs and where
// its cost turns flat; the card says the time per query and per cell. Nothing here knows a model. Layers that take turns (full, window, full, window) are counted per type.
// A recurrent layer has no attention node: its cost does not depend on the position.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

enum att_type {
    ATT_FULL,     // reads every cell up to the query: rises with the position
    ATT_WINDOW,   // blocks of queries over the cells of their window: flat once the window is full
    ATT_SELECT,   // reads everything until the cache holds `flat` cells, then only its picks: flat from there on
    ATT_JOINED,   // reads the whole cache of an earlier visit and its own window's cells in one call: rises
    ATT_SCORE,    // scores every cell to find the picks: rises
};
struct att_node {
    att_type type  = ATT_FULL;
    int      n     = 0;      // calls a pass, all layers of this kind together
    int64_t  flat  = 0;      // ATT_SELECT: cells of the cache from which on it reads its picks only
    int64_t  heads = 64;
    int64_t  block = 256;    // ATT_WINDOW: queries a block
    double   other = 1.0;    // ATT_JOINED: cells of the other cache per cell of context (1: all of it, 0.25: rows that stand for four)
    double ns_query = 0.0, ns_cell = 0.0, ns_picked = 0.0;   // measured on the card: a query, a query and cell, a query that reads its picks only
};
struct att_card {
    int64_t units    = 82;     // the units the kernel's output tiles are dealt to
    int64_t tile     = 64;     // queries (x heads) a tile
    int64_t cut_from = 1024;   // queries from which on a call leaves out the cells after each tile's last query
    int64_t stretch  = 256;    // cells are read in stretches
};
static inline int64_t att_up(const att_card & c, int64_t x) { return (x + c.stretch - 1) / c.stretch * c.stretch; }
// the last wave of tiles leaves units idle: the share of them that works
static inline double att_fill(const att_card & c, int64_t T, int64_t heads) {
    const double w = (double) T * heads / c.tile / c.units;
    return w > 0.0 ? w / std::ceil(w) : 1.0;
}
// query-cells of a call over `before` cells every query reads whole and then the pass's own, [0, p + T) of them
static inline double att_masked(const att_card & c, int64_t before, int64_t p, int64_t T) {
    if (T < c.cut_from) { return (double) T * (before + att_up(c, p + T)); }
    double s = 0.0;
    for (int64_t i = 0; i < T; i += c.tile) { s += (double) std::min(c.tile, T - i) * (before + att_up(c, std::min(p + T, p + i + c.tile))); }
    return s;
}
// ns of one node kind for the tokens [p, p + T)
static inline double att_node_ns(const att_card & c, const att_node & a, int64_t p, int64_t T) {
    if (T <= 0 || a.n <= 0) { return 0.0; }
    const int64_t cells = att_up(c, p + T);
    double q = a.ns_query, r = 0.0;
    switch (a.type) {
        case ATT_FULL:   r = att_masked(c, 0, p, T) / att_fill(c, T, a.heads); break;
        case ATT_SELECT: if (cells >= a.flat) { q = a.ns_picked; } else { r = att_masked(c, 0, p, T) / att_fill(c, T, a.heads); } break;
        case ATT_WINDOW: r = (double) a.block * c.stretch * (2 * ((T + a.block - 1) / a.block) + (p > 0)); break;   // the cache is a ring: its last block meets one stretch more after the first pass
        case ATT_JOINED: r = (att_masked(c, att_up(c, (int64_t) std::ceil(a.other * (p + T))), 0, T) + (p > 0 ? (double) T * c.stretch : 0.0)) / att_fill(c, T, a.heads); break;
        case ATT_SCORE:  r = (double) T * cells; break;
    }
    return a.n * (T * q + r * a.ns_cell);
}
static inline double att_pass_ns(const att_card & c, const std::vector<att_node> & nodes, int64_t p, int64_t T) {
    double s = 0.0;
    for (const auto & a : nodes) { s += att_node_ns(c, a, p, T); }
    return s;
}

// A pass on one card, layer by layer: the uploads run beside the compute, so a layer takes the longer of the two. What it uploads does not depend on the pass's length,
// so a short pass waits for its uploads and its attention costs nothing on top; a long one computes all the time.
struct att_pass {
    int    layers = 1;       // all of them, also those without attention
    double up_ns = 0.0;      // the pass's uploads (bytes over the link's rate)
    double fixed_ns = 0.0;   // compute besides attention, whatever the length
    double tok_ns   = 0.0;   // and a token
};
// The sizes of the passes a prompt is best cut into from position p on. A cut may fall on any step and right before the point where a type turns flat.
struct att_plan { std::vector<int64_t> size; double ns = 0.0; };
static inline double att_total_ns(const att_card & c, const std::vector<att_node> & nodes, const att_pass & m, int64_t p, int64_t T) {
    const double L = std::max(1, m.layers), up = m.up_ns / L, own = (m.fixed_ns + m.tok_ns * T) / L;
    double score = 0.0, calls = 0.0, s = 0.0;
    int attend = 0;
    for (const auto & a : nodes) { if (a.type == ATT_SCORE) { score += att_node_ns(c, a, p, T); } else if (a.type == ATT_SELECT) { calls += a.n; } if (a.type != ATT_SCORE) { attend += a.n; } }
    for (const auto & a : nodes) {
        if (a.type == ATT_SCORE || a.n <= 0) { continue; }
        const double t = att_node_ns(c, a, p, T) / a.n + (a.type == ATT_SELECT && calls > 0.0 ? score / calls : 0.0);   // the scoring belongs to the layers that select
        s += a.n * std::max(up, own + t);
    }
    return s + std::max(0.0, L - attend) * std::max(up, own);
}
static inline att_plan att_pass_plan(const att_card & c, const std::vector<att_node> & nodes, const att_pass & m, int64_t p, int64_t left, int64_t most) {
    att_plan o;
    if (left <= 0 || most <= 0) { return o; }
    const int64_t step = att_up(c, std::max<int64_t>(1, left / 64));   // the search grows with the square of the steps
    std::vector<int64_t> at = { 0 };
    for (int64_t x = step; x < left; x += step) { at.push_back(x); }
    for (const auto & a : nodes) {
        if (a.type != ATT_SELECT) { continue; }
        const int64_t x = (a.flat - 1) / c.stretch * c.stretch - p;   // the last length that still reads fewer cells than the switch
        if (x > 0 && x < left) { at.push_back(x); }
    }
    at.push_back(left);
    std::sort(at.begin(), at.end());
    at.erase(std::unique(at.begin(), at.end()), at.end());
    const size_t n = at.size();
    std::vector<double> best(n, 0.0);
    std::vector<size_t> next(n, 0);
    for (size_t i = n - 1; i-- > 0;) {
        best[i] = -1.0;
        for (size_t j = i + 1; j < n && (at[j] - at[i] <= most || j == i + 1); ++j) {
            const double t = att_total_ns(c, nodes, m, p + at[i], at[j] - at[i]) + best[j];
            if (best[i] < 0.0 || t < best[i]) { best[i] = t; next[i] = j; }
        }
    }
    o.ns = best[0];
    for (size_t i = 0; i + 1 < n; i = next[i]) {   // a step longer than `most` goes in pieces
        for (int64_t l = at[next[i]] - at[i]; l > 0; l -= most) { o.size.push_back(std::min(l, most)); }
    }
    return o;
}
