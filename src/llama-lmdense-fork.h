// Dense streaming (--moe lm-dense-stream=1, default off; llama-moecache-fork.cpp, llama-context.cpp). A card's dense weights (every tensor the loader put in
// its weight buffers) live in a region R of the expert pool, just in front of its tail area, with a pinned host copy as the truth. RESIDENT (decode, token-major
// calls): R holds the whole set at the layout below, owner POOLX_DENSE, so decode sees the layout and the pointers it always had. STREAMING (a layer-major call):
// R is expert room but for two slots and the non-layer tensors at its top; the walk points each layer's tensors into slot (il & 1) and uploads them from the host
// copy when it reaches the layer before (lm_dense_fetch_plan: a layer's graphs read the next layer's router). Pure rules: tests/test-layermajor-fork.cpp.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

struct lm_dense_range {   // [lo, hi) bytes
    size_t lo = 0, hi = 0;
    bool empty() const { return hi <= lo; }
};
static inline bool lm_dense_meet(lm_dense_range a, lm_dense_range b) { return !a.empty() && !b.empty() && a.lo < b.hi && b.lo < a.hi; }
static inline bool lm_dense_holds(lm_dense_range a, lm_dense_range b) { return !b.empty() && a.lo <= b.lo && b.hi <= a.hi; }   // b inside a

struct lm_dense_t { int il = -1; size_t size = 0; size_t off = 0; };   // in: a tensor's layer (< 0: none, kept at the top) and bytes; out: its offset in R

struct lm_dense_plan_t {
    size_t R        = 0;   // the region's bytes (the resident layout)
    size_t glob_lo  = 0;   // the tensors of no layer: [glob_lo, R), in place in both states
    size_t slot     = 0;   // the largest layer's run: each slot's bytes
    size_t slots_lo = 0;   // STREAMING: slot s is [slots_lo + s * slot, + slot) under glob_lo; [0, slots_lo) is expert room
    std::vector<lm_dense_range> layer;   // a layer's resident run (empty: none of it on this card)
};

static inline size_t lm_dense_align(size_t x, size_t a) { return a > 1 ? (x + a - 1) / a * a : x; }

// the resident layout: the layers' tensors by ascending layer from R's start (a layer's tensors one run, in their order), each on `align`, then the tensors of
// no layer at the top. False (no streaming on this card) when nothing is a layer's or the two slots do not fit under the top (less than two layers' worth).
static inline bool lm_dense_plan(std::vector<lm_dense_t> & ts, size_t align, lm_dense_plan_t & p) {
    p = lm_dense_plan_t{};
    int n_layer = 0;
    for (const auto & t : ts) { n_layer = std::max(n_layer, t.il + 1); }
    if (n_layer == 0) { return false; }
    p.layer.assign((size_t) n_layer, lm_dense_range{});
    std::vector<size_t> ord(ts.size());
    for (size_t i = 0; i < ord.size(); ++i) { ord[i] = i; }
    std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
        const int la = ts[a].il < 0 ? n_layer : ts[a].il, lb = ts[b].il < 0 ? n_layer : ts[b].il;
        return la < lb;
    });
    size_t at = 0;
    for (size_t i : ord) {
        lm_dense_t & t = ts[i];
        at = lm_dense_align(at, align);
        if (t.il >= 0) {
            lm_dense_range & r = p.layer[(size_t) t.il];
            if (r.empty()) { r.lo = at; }
        } else if (p.glob_lo == 0 && at > 0) {
            p.glob_lo = at;
        }
        t.off = at;
        at += t.size;
        if (t.il >= 0) { p.layer[(size_t) t.il].hi = at; }
    }
    p.R = lm_dense_align(at, align);
    if (p.glob_lo == 0) { p.glob_lo = p.R; }   // no tensor of no layer
    for (const auto & r : p.layer) { p.slot = std::max(p.slot, lm_dense_align(r.hi - r.lo, align)); }
    if (p.slot == 0 || 2 * p.slot > p.glob_lo) { return false; }
    p.slots_lo = (p.glob_lo - 2 * p.slot) / std::max<size_t>(align, 1) * std::max<size_t>(align, 1);
    return true;
}

// STREAMING: where a tensor of layer il at resident offset off sits (its slot plus its offset in the layer's run)
static inline size_t lm_dense_slot_at(const lm_dense_plan_t & p, int il, size_t off) {
    return p.slots_lo + (size_t) (il & 1) * p.slot + (off - p.layer[(size_t) il].lo);
}

static inline bool lm_dense_has(const lm_dense_plan_t & p, int il) { return il >= 0 && (size_t) il < p.layer.size() && !p.layer[(size_t) il].empty(); }

// the walk reaches layer il (STREAMING): il and the layer after it must be in their slots (il's graphs read the next layer's router). held[s]: the layer slot s
// holds (-1 none), updated. up: the layers to upload now (at most 2, il's first). Layers not on this card are skipped.
static inline int lm_dense_fetch_plan(const lm_dense_plan_t & p, int il, int held[2], int up[2]) {
    int n = 0;
    for (int l : { il, il + 1 }) {
        if (!lm_dense_has(p, l) || held[l & 1] == l) { continue; }
        held[l & 1] = l;
        up[n++] = l;
    }
    return n;
}

// a STREAMING graph may read tensor (il, resident off) only from what the slots hold or the top (the choke point: anything else makes the set RESIDENT)
static inline bool lm_dense_readable(const lm_dense_plan_t & p, const int held[2], int il) {
    return il < 0 || (lm_dense_has(p, il) && held[il & 1] == il);
}
