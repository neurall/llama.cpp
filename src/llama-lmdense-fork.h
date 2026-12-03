// Layer-major prompt, compute in the dense weight buffer (--moe lm-dense, llama-context.cpp). A card's weight buffer holds the dense weights of all its layers,
// but a layer-major call reads one group's at a time. Two windows of C bytes, one at each end of the buffer, take the call's graphs in turn instead of the
// expert pool: a group computes in the window its own weights leave free. Weights a graph overwrote are stale: a group uploads its own stale bytes from a
// pinned host copy of the two windows before its first graph (an island: valid again until the window is computed in again), and the call's end restores the
// rest, so decode finds every byte as loaded and no pointer ever changes. Pure functions: tests/test-layermajor-fork.cpp.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

struct lm_dense_range {   // [lo, hi) bytes of the weight buffer
    size_t lo = 0, hi = 0;
    bool empty() const { return hi <= lo; }
};
static inline bool lm_dense_meet(lm_dense_range a, lm_dense_range b) { return !a.empty() && !b.empty() && a.lo < b.hi && b.lo < a.hi; }
static inline bool lm_dense_holds(lm_dense_range a, lm_dense_range b) { return !b.empty() && a.lo <= b.lo && b.hi <= a.hi; }   // b inside a

struct lm_dense_state {
    lm_dense_range w[2];               // the windows: [0, C) and [top - C, top)
    bool           dirty[2] = {};      // a graph computed in it since its last restore: its bytes are stale but for the island
    lm_dense_range island[2];          // the part of a dirty window uploaded again (a group's own weights)
    int            cur = -1;           // the window the graphs use now; -1: none (the pool)
};

// the windows of a buffer of D bytes: C rounded down to align, the second ending on the last aligned byte; false (no windows) when C is 0 or they would meet
static inline bool lm_dense_windows(size_t D, size_t C, size_t align, lm_dense_state & st) {
    st = lm_dense_state{};
    align = std::max<size_t>(align, 1);
    C = C / align * align;
    const size_t top = D / align * align;
    if (C == 0 || C > top / 2) { return false; }
    st.w[0] = { 0, C };
    st.w[1] = { top - C, top };
    return true;
}

// the window a group whose weights lie in s leaves free: the one in use when s misses it (no flip), else the other; -1: s reaches into both
static inline int lm_dense_pick(const lm_dense_state & st, lm_dense_range s) {
    const bool f0 = !lm_dense_meet(st.w[0], s), f1 = !lm_dense_meet(st.w[1], s);
    if (st.cur == 0 && f0) { return 0; }
    if (st.cur == 1 && f1) { return 1; }
    return f0 ? 0 : f1 ? 1 : -1;
}

// a group whose weights lie in s starts. up[0..n_up): the parts of s to upload from the host copy before its first graph (stale: in a dirty window, not its
// island). Returns the window its graphs use (marked dirty, its island gone: the graphs may write anywhere in it), or -1: s reaches into both, its graphs
// stay in the pool (the windows keep their state; s is uploaded all the same, the graphs read it wherever they run).
static inline int lm_dense_begin(lm_dense_state & st, lm_dense_range s, lm_dense_range up[2], int & n_up) {
    n_up = 0;
    for (int i = 0; i < 2; ++i) {
        if (!st.dirty[i] || !lm_dense_meet(st.w[i], s)) { continue; }
        const lm_dense_range part = { std::max(st.w[i].lo, s.lo), std::min(st.w[i].hi, s.hi) };
        if (lm_dense_holds(st.island[i], part)) { continue; }
        up[n_up++] = part;
        st.island[i] = part;
    }
    const int k = lm_dense_pick(st, s);
    if (k >= 0) {
        st.dirty[k]  = true;
        st.island[k] = {};
    }
    st.cur = k;
    return k;
}

// a weight [a, b) a graph of the group reads is valid now: not in the window in use, and its part in a dirty window inside that window's island (a weight
// may straddle a window's edge: the part outside it was never overwritten)
static inline bool lm_dense_leaf_ok(const lm_dense_state & st, lm_dense_range t) {
    if (st.cur >= 0 && lm_dense_meet(st.w[st.cur], t)) { return false; }
    for (int i = 0; i < 2; ++i) {
        if (!st.dirty[i] || !lm_dense_meet(st.w[i], t)) { continue; }
        const lm_dense_range part = { std::max(st.w[i].lo, t.lo), std::min(st.w[i].hi, t.hi) };
        if (!lm_dense_holds(st.island[i], part)) { return false; }
    }
    return true;
}

// the call's end: out[0..n): the stale bytes to restore (each dirty window but its island, up to two ranges a window); the state is clean after
static inline int lm_dense_end(lm_dense_state & st, lm_dense_range out[4]) {
    int n = 0;
    for (int i = 0; i < 2; ++i) {
        if (!st.dirty[i]) { continue; }
        const lm_dense_range w = st.w[i], is = st.island[i];
        if (is.empty() || !lm_dense_meet(w, is)) {
            out[n++] = w;
        } else {
            if (w.lo < is.lo) { out[n++] = { w.lo, is.lo }; }
            if (is.hi < w.hi) { out[n++] = { is.hi, w.hi }; }
        }
        st.dirty[i]  = false;
        st.island[i] = {};
    }
    st.cur = -1;
    return n;
}

// where a byte of window i lies in the host copy (window 0 then window 1, C bytes each)
static inline size_t lm_dense_host_off(const lm_dense_state & st, int i, size_t at) { return (i == 0 ? 0 : st.w[0].hi) + (at - st.w[i].lo); }
