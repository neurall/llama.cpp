// fork: the pool heap (user 2026-12-05: "make all allocs even small ones grow from mini heap ... by eating from pool start", "redir to pool heap phalloc
// and phfree and phcalloc"). One contiguous range at the start of the pool's reserved address space: [base, top) carved, [top, lim) granted and unused.
// Boundary tags: a 16-byte head before each block's user bytes (size | in use | previous in use), a free block keeps its size at its end and sits in a bin.
// Growth asks the grow callback for more bytes at lim (before the pool: fresh pages; after: the pool's lowest blocks, their experts moved or dropped).
// Not thread-safe by itself: the caller holds the lock (ggml-malloc-track-fork.cpp).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ph {
constexpr size_t INUSE = 1, PINUSE = 2, FLAGS = 15, MIN = 48, ALIGNED_TAG = 0xA11C0DEC0FFEE00Cull;   // the tag's low nibble 0xC never occurs in a head
constexpr int NB = 256;
constexpr int WALK_MAX = 8;   // find(): list steps in the own range bin before the wilderness serves

struct heap {
    char * base = nullptr, * top = nullptr, * lim = nullptr;
    size_t (*grow)(char * at, size_t want, void * ud) = nullptr;   // bytes made usable at `at` (a contiguous prefix of want), 0: none
    void * ud = nullptr;
    void (*on_free)(char * lo, char * hi) = nullptr;   // a free range of at least 4 MiB formed (its pages may go back to the system)
    char * bin[NB] = {};
    uint64_t map[NB / 64] = {};
    size_t used = 0, n_grow = 0;
    size_t n_walk = 0;   // list steps find() took past a smaller block (a test's measure of the search cost)
    size_t step = 0;   // the least one growth asks for (the owner's measure of a request's demand, 0: what the block needs): fewer, bigger takes of the pool's blocks
};

inline size_t & hd(char * b) { return *(size_t *) b; }
inline size_t bsize(char * b) { return hd(b) & ~FLAGS; }
inline char *& nxt(char * b) { return *(char **) (b + 16); }
inline char *& prv(char * b) { return *(char **) (b + 24); }
inline void foot(char * b) { *(size_t *) (b + bsize(b) - 8) = bsize(b); }

inline int bin_of(size_t s) {
    if (s < 1024) { return (int) (s / 16); }   // 3..63: exact
    int l = 63 - __builtin_clzll(s);           // 10..
    int i = 64 + (l - 10) * 4 + (int) ((s >> (l - 2)) & 3);
    return i < NB ? i : NB - 1;
}
inline void link(heap & h, char * b) {
    const int i = bin_of(bsize(b));
    nxt(b) = h.bin[i]; prv(b) = nullptr;
    if (h.bin[i]) { prv(h.bin[i]) = b; }
    h.bin[i] = b; h.map[i / 64] |= 1ull << (i % 64);
}
inline void unlink(heap & h, char * b) {
    const int i = bin_of(bsize(b));
    if (prv(b)) { nxt(prv(b)) = nxt(b); } else { h.bin[i] = nxt(b); }
    if (nxt(b)) { prv(nxt(b)) = prv(b); }
    if (!h.bin[i]) { h.map[i / 64] &= ~(1ull << (i % 64)); }
}
// Good fit (as TLSF): the own bin's head when it fits (always so in an exact bin, under 1024), else the head of the next non-empty higher bin (bin_of
// is monotonic: every block there is larger than need; found by the bitmap, no list walk), else a walk of the own range bin. The old first fit walked
// every smaller block of a range bin on each call: 8% of the decode CPU, ~15 ms a token for Inkling (531cc753c, 62 -> 40 o/s).
inline char * find(heap & h, size_t need) {
    const int i0 = bin_of(need);
    const bool own = h.map[i0 / 64] >> (i0 % 64) & 1;
    if (own && bsize(h.bin[i0]) >= need) { return h.bin[i0]; }
    for (int w = (i0 + 1) / 64; w < NB / 64; ++w) {
        uint64_t m = h.map[w];
        if (w == (i0 + 1) / 64) { m &= ~0ull << ((i0 + 1) % 64); }
        if (m) { return h.bin[w * 64 + __builtin_ctzll(m)]; }
    }
    if (own) {   // a few steps only: a bin full of smaller blocks costs no more than this; a skipped one serves a smaller request later
        int k = 0;
        for (char * b = nxt(h.bin[i0]); b && k < WALK_MAX; b = nxt(b), ++k) { h.n_walk++; if (bsize(b) >= need) { return b; } }
    }
    return nullptr;
}
// a block of at least `need` bytes (head included), in use; nullptr: no room and no growth
inline char * take(heap & h, size_t need) {
    if (char * b = find(h, need)) {
        unlink(h, b);
        const size_t s = bsize(b);
        if (s - need >= MIN) {
            char * r = b + need;
            hd(r) = (s - need) | PINUSE; foot(r); link(h, r);
            hd(b) = need | INUSE | (hd(b) & PINUSE);
        } else {
            hd(b) |= INUSE;
            char * n = b + s;
            if (n < h.top) { hd(n) |= PINUSE; }
        }
        h.used += bsize(b);
        return b;
    }
    if ((size_t) (h.lim - h.top) < need) {
        if (!h.grow) { return nullptr; }
        const size_t short_b = need - (size_t) (h.lim - h.top);
        size_t got = h.grow(h.lim, short_b > h.step ? short_b : h.step, h.ud);   // the step's part past the need may stop short (a block in use): the need is what counts
        if (got < short_b && h.step > short_b) { got += h.grow(h.lim + got, short_b - got, h.ud); }   // a grow that gave nothing of a big ask: once more for the need alone
        h.lim += got; h.n_grow += got > 0;
        if ((size_t) (h.lim - h.top) < need) { return nullptr; }
    }
    char * b = h.top;
    hd(b) = need | INUSE | PINUSE;   // the wilderness's previous block is always in use (a free one merges into it)
    h.top += need;
    h.used += need;
    return b;
}
inline void give(heap & h, char * b) {
    size_t s = bsize(b);
    h.used -= s;
    if (!(hd(b) & PINUSE)) {   // merge with the free block before
        const size_t ps = *(size_t *) (b - 8);
        b -= ps; unlink(h, b); s += ps;
    }
    char * n = b + s;
    if (n == h.top) { h.top = b; if (h.on_free && (size_t) (h.lim - b) >= ((size_t) 4 << 20)) { h.on_free(b, h.lim); } return; }   // into the wilderness
    if (!(hd(n) & INUSE)) { unlink(h, n); s += bsize(n); }
    else { hd(n) &= ~PINUSE; }
    hd(b) = s | PINUSE;
    foot(b);
    link(h, b);
    if (h.on_free && s >= ((size_t) 4 << 20)) { h.on_free(b, b + s); }
}
inline bool owns(const heap & h, const void * p) { return (const char *) p >= h.base && (const char *) p < h.top; }
// user pointer -> block (an aligned allocation has a tag before its pointer)
inline char * block_of(void * p) {
    char * u = (char *) p;
    if (*(size_t *) (u - 16) == ALIGNED_TAG) { return u - *(size_t *) (u - 8); }
    return u - 16;
}
inline void * alloc(heap & h, size_t n, size_t al = 16) {
    if (al <= 16) {
        const size_t need = n + 16 < MIN ? MIN : (n + 16 + 15) & ~(size_t) 15;
        if (need < n) { return nullptr; }
        char * b = take(h, need);
        return b ? b + 16 : nullptr;
    }
    const size_t need = (n + 32 + al + 15) & ~(size_t) 15;
    if (need < n) { return nullptr; }
    char * b = take(h, need);
    if (!b) { return nullptr; }
    char * u = (char *) (((uintptr_t) b + 16 + al - 1) & ~(uintptr_t) (al - 1));
    if (u != b + 16) {
        if (u < b + 32) { u += al; }
        *(size_t *) (u - 16) = ALIGNED_TAG; *(size_t *) (u - 8) = (size_t) (u - b);
    }
    return u;
}
inline void * calloc(heap & h, size_t a, size_t b) {   // phcalloc: a recycled block holds old bytes, so always zeroed
    size_t n;
    if (__builtin_mul_overflow(a, b, &n)) { return nullptr; }
    void * p = alloc(h, n);
    if (p) { memset(p, 0, n); }
    return p;
}
inline size_t usable(void * p) { char * b = block_of(p); return (size_t) (b + bsize(b) - (char *) p); }
inline void release(heap & h, void * p) { give(h, block_of(p)); }
// at least `bytes` granted and unused at the top (a quiet time's growth: no allocation waits for it); returns the bytes granted and unused after it
inline size_t reserve(heap & h, size_t bytes) {
    if (h.grow && (size_t) (h.lim - h.top) < bytes) { const size_t got = h.grow(h.lim, bytes - (size_t) (h.lim - h.top), h.ud); h.lim += got; h.n_grow += got > 0; }
    return (size_t) (h.lim - h.top);
}
}
