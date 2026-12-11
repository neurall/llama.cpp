// fork: small-object slabs on top of the pool heap (user 2026-12-10: "optimize the heap more", "make sota heap. use space efficiently", "not only space
// perf too", "is mutex needed?", "mutexes per block size so there is no narrow chokepoint").
// Every allocation of up to 32 KiB goes to a size class (16-byte steps to 128, then 8 classes per doubling: at most 12.5% of a block unused) and is served
// from a page of its class owned by the calling thread: no head per object (the pool heap's is 16 bytes and its least block 48: a 16-byte malloc took 48),
// no lock on the owner's malloc and free (a list pop / push). A free by another thread pushes onto the page's atomic list (one CAS); into a page that was
// full it goes instead onto its owner's atomic delayed stack (the block stays live there, so nothing dangles), and the owner frees it itself, which puts
// the page back on its avail list: the owner never walks its full pages. Pages are 4 KiB granules carved from 256 KiB
// segments the pool heap serves (one heap block each, ~0.4% for the alignment); an empty page goes back to its segment, an empty segment back to the heap.
// A thread's exit leaves its pages to the next thread that needs a page of that class (adoption).
// Locks, none on the hot path: segments (seg_lock: a page taken or given, once per 16-250 objects), abandoned pages one spinlock a class, the heap's own
// lock only inside raw_alloc / raw_free (a segment, once per 1 MiB).
// A byte per 4 KiB granule of the heap's range (map) tells a slab object from a heap block: 1 + the granules back to its page's start, 0 for the heap.
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <new>

namespace slab {
constexpr int    NC   = 72;
constexpr size_t G    = 4096;          // granule: the map's unit, a page is whole granules
constexpr int    SEGG = 256;           // granules a segment (1 MiB)
constexpr int    SEGW = SEGG / 64;     // words of its granule bitmap
constexpr size_t SEG  = SEGG * G;
constexpr size_t MAXS = 32768;         // larger: the heap (its 16-byte head is under 0.05% there; such blocks are rare per token)
constexpr size_t HDR  = 128;           // the page's head at its start; objects follow (16-aligned)

constexpr uint32_t size_of_class(int c) { return c < 8 ? 16u * (uint32_t) (c + 1) : (128u << ((c - 8) / 8)) / 8u * (uint32_t) (8 + (c - 8) % 8 + 1); }
constexpr int class_of_calc(size_t n) {   // the least class holding n (1 <= n <= MAXS)
    if (n <= 128) { return n <= 16 ? 0 : (int) ((n - 1) / 16); }
    const int l = 63 - __builtin_clzll(n - 1);          // 7.. : 2^l < n <= 2^(l+1)
    const size_t step = ((size_t) 1 << l) / 8;
    return 8 + (l - 7) * 8 + (int) ((n - 1 - ((size_t) 1 << l)) / step);
}
static_assert(size_of_class(NC - 1) == MAXS, "classes end at MAXS");
struct class_table { uint8_t c[MAXS / 16 + 1] = {}; constexpr class_table() { for (size_t i = 0; i <= MAXS / 16; ++i) { c[i] = (uint8_t) class_of_calc(i ? i * 16 : 1); } } };
inline constexpr class_table g_class_table{};   // built at compile time: malloc runs before any constructor (a constructor-filled table was all zeros there, every size class 0: ls crashed with the hook preloaded). Every class boundary is a multiple of 16: one table entry a 16 bytes
inline int class_of(size_t n) { return g_class_table.c[(n + 15) >> 4]; }
static_assert(g_class_table.c[(472 + 15) >> 4] == class_of_calc(472) && g_class_table.c[MAXS / 16] == NC - 1, "the class table is filled at compile time");

struct spin {
    std::atomic<bool> f{false};
    void lock() { while (f.exchange(true, std::memory_order_acquire)) { while (f.load(std::memory_order_relaxed)) { __builtin_ia32_pause(); } } }
    void unlock() { f.store(false, std::memory_order_release); }
};
struct tstate;
struct seg { char * base; void * raw; uint64_t used[SEGW]; int nused; seg * next, * prev; };   // used: a bit a granule
struct page {
    std::atomic<void *>   tfree{nullptr};    // frees by other threads
    std::atomic<tstate *> owner{nullptr};    // nullptr: abandoned
    std::atomic<uint8_t>  full{0};           // 1: on the owner's full list, the next foreign free goes to the owner's delayed stack (exchange to 0)
    void *   free = nullptr;                 // the owner's free list
    page *   next = nullptr, * prev = nullptr;
    seg *    sg = nullptr;
    uint32_t used = 0, cap = 0, bump = 0;    // objects handed out (frees by others count when taken back), objects in the page, objects never handed out yet
    uint16_t cls = 0, ngran = 0;
    uint8_t  where = 0;                      // owner only: 0 avail list, 1 full list, 2 none
};
static_assert(sizeof(page) <= HDR, "page head");

struct tstate {
    page * avail[NC] = {};                   // head: the class's current page
    page * full[NC]  = {};
    std::atomic<void *> delayed{nullptr};    // blocks of full pages freed by other threads, freed by the owner (a late one on an ended thread's state: by its next user)
    tstate * nfree = nullptr;                // on env.tfree once its thread ended (reused)
    uint64_t n_alloc[NC] = {};               // allocations a class (counted only with env.stats; added to env.n_class when the thread ends)
};

struct env {
    char *    base = nullptr;                // the heap range's start (the map's granule 0)
    uint8_t * map  = nullptr;                // a byte a granule of the range
    size_t    ngr  = 0;                      // granules the map covers
    void * (*raw_alloc)(size_t) = nullptr;   // takes the heap's own lock
    void   (*raw_free)(void *)  = nullptr;
    spin   seg_lock;
    seg *  segs = nullptr;                   // segments with a free granule, under seg_lock
    spin   ab_lock[NC];
    page * aband[NC] = {};                   // abandoned pages a class, under ab_lock[c]
    spin   ts_lock;
    tstate * tfree = nullptr;                // states of ended threads, reused
    std::atomic<size_t> n_pages{0}, n_segs{0}, n_adopt{0};
    bool stats = false;                      // count allocations a class
    std::atomic<uint64_t> n_class[NC] = {};  // of ended threads (stats)
};

inline page * page_of(const env & e, const void * p) {   // nullptr: not a slab object
    const size_t g = (size_t) ((const char *) p - e.base) / G;
    if (g >= e.ngr) { return nullptr; }
    const uint8_t m = e.map[g];
    return m ? (page *) (e.base + (g - (size_t) (m - 1)) * G) : nullptr;
}
inline uint16_t gran_for(int c) {   // up to 1 KiB at least 16 objects; larger about 64 KiB, at least 4 objects (a 32 KiB class: 33 granules)
    const size_t sz = size_of_class(c);
    const size_t b = HDR + (sz <= 1024 ? 16 * sz : (4 * sz > 65536 ? 4 * sz : 65536 / sz * sz));
    return (uint16_t) ((b + G - 1) / G);
}
inline bool seg_bit(const seg * s, int i) { return s->used[i / 64] >> (i % 64) & 1; }
inline void seg_set(seg * s, int at, int ng, bool on) {
    for (int i = at; i < at + ng; ++i) { if (on) { s->used[i / 64] |= 1ull << (i % 64); } else { s->used[i / 64] &= ~(1ull << (i % 64)); } }
    s->nused += on ? ng : -ng;
}
inline int seg_find(const seg * s, int ng) {   // the first run of ng free granules, -1: none
    int run = 0;
    for (int i = 0; i < SEGG; ++i) {
        if (!(i % 64) && s->used[i / 64] == ~0ull) { run = 0; i += 63; continue; }
        run = seg_bit(s, i) ? 0 : run + 1;
        if (run == ng) { return i - ng + 1; }
    }
    return -1;
}
inline void seg_unlink(env & e, seg * s) {
    if (s->prev) { s->prev->next = s->next; } else { e.segs = s->next; }
    if (s->next) { s->next->prev = s->prev; }
    s->next = s->prev = nullptr;
}
inline void seg_link(env & e, seg * s) { s->prev = nullptr; s->next = e.segs; if (e.segs) { e.segs->prev = s; } e.segs = s; }

// a fresh page of class c: ng granules from a segment with room (the list holds only those), else a new segment from the heap
inline page * page_new(env & e, int c) {
    const int ng = gran_for(c);
    char * pb = nullptr;
    seg * s = nullptr;
    e.seg_lock.lock();
    for (s = e.segs; s; s = s->next) {
        if (SEGG - s->nused < ng) { continue; }
        const int i = seg_find(s, ng);
        if (i >= 0) { pb = s->base + (size_t) i * G; seg_set(s, i, ng, true); break; }
    }
    if (pb && s->nused == SEGG) { seg_unlink(e, s); }
    e.seg_lock.unlock();
    if (!pb) {
        void * raw = e.raw_alloc(SEG + G + sizeof(seg) + 16);
        if (!raw) { return nullptr; }
        char * base = (char *) (((uintptr_t) raw + G - 1) & ~(uintptr_t) (G - 1));
        s = (seg *) (base + SEG);
        s->base = base; s->raw = raw; memset(s->used, 0, sizeof(s->used)); s->nused = 0; s->next = s->prev = nullptr;
        seg_set(s, 0, ng, true);
        pb = base;
        e.n_segs++;
        e.seg_lock.lock(); if (s->nused < SEGG) { seg_link(e, s); } e.seg_lock.unlock();
    }
    const size_t g0 = (size_t) (pb - e.base) / G;
    for (int k = 0; k < ng; ++k) { e.map[g0 + k] = (uint8_t) (k + 1); }
    page * pg = new (pb) page();
    pg->sg = s; pg->cls = (uint16_t) c; pg->ngran = (uint16_t) ng;
    pg->cap = (uint32_t) (((size_t) ng * G - HDR) / size_of_class(c));
    e.n_pages++;
    return pg;
}
// an empty page back to its segment, an empty segment back to the heap
inline void page_drop(env & e, page * pg) {
    seg * s = pg->sg;
    const size_t g0 = (size_t) ((char *) pg - e.base) / G;
    const int at = (int) (((char *) pg - s->base) / G), ng = pg->ngran;
    for (int k = 0; k < ng; ++k) { e.map[g0 + k] = 0; }
    e.n_pages--;
    e.seg_lock.lock();
    const bool was_full = s->nused == SEGG;
    seg_set(s, at, ng, false);
    const bool empty = s->nused == 0;
    if (empty) { if (!was_full) { seg_unlink(e, s); } }
    else if (was_full) { seg_link(e, s); }
    e.seg_lock.unlock();
    if (empty) { e.raw_free(s->raw); e.n_segs--; }
}
inline void list_del(page *& head, page * pg) {
    if (pg->prev) { pg->prev->next = pg->next; } else { head = pg->next; }
    if (pg->next) { pg->next->prev = pg->prev; }
    pg->next = pg->prev = nullptr;
}
inline void list_push(page *& head, page * pg) { pg->prev = nullptr; pg->next = head; if (head) { head->prev = pg; } head = pg; }
inline void collect(page * pg) {   // the owner takes back the frees of other threads
    void * l = pg->tfree.exchange(nullptr, std::memory_order_acquire);
    while (l) { void * n = *(void **) l; *(void **) l = pg->free; pg->free = l; pg->used--; l = n; }
}
inline bool has_room(const page * pg) { return pg->free || pg->bump < pg->cap; }
inline void to_avail(tstate & t, page * pg) {   // owner: wherever it is, to the avail list's head
    if (pg->where == 0) { list_del(t.avail[pg->cls], pg); } else if (pg->where == 1) { list_del(t.full[pg->cls], pg); }
    list_push(t.avail[pg->cls], pg); pg->where = 0;
}
inline void to_full(tstate & t, page * pg) {    // owner: off the avail list; a foreign free after this announces it
    list_del(t.avail[pg->cls], pg); list_push(t.full[pg->cls], pg); pg->where = 1;
    pg->full.store(1, std::memory_order_seq_cst);
    if (pg->tfree.load(std::memory_order_seq_cst) && pg->full.exchange(0) == 1) { collect(pg); to_avail(t, pg); }   // freed before the flag showed: no announcement came
}
inline void release(env & e, tstate * t, void * p, page * pg);
inline void release(env & e, tstate * t, void * p) { release(e, t, p, page_of(e, p)); }
inline void drain_delayed(env & e, tstate & t) {
    void * l = t.delayed.exchange(nullptr, std::memory_order_acquire);
    while (l) { void * n = *(void **) l; release(e, &t, l); l = n; }   // ours: back to its page (to the avail list); a page since adopted by another: its tfree
}
// a page of class c with room for the thread: announced full pages first, then its avail pages (full ones move aside), an abandoned one, a new one
inline page * refill(env & e, tstate & t, int c) {
    drain_delayed(e, t);
    if (t.avail[c] && has_room(t.avail[c])) { return t.avail[c]; }
    while (page * pg = t.avail[c]) {
        collect(pg);
        if (has_room(pg)) { return pg; }
        to_full(t, pg);
        if (t.avail[c] && has_room(t.avail[c])) { return t.avail[c]; }
    }
    page * pg = nullptr;
    e.ab_lock[c].lock();
    while ((pg = e.aband[c])) {
        list_del(e.aband[c], pg);
        e.ab_lock[c].unlock();
        pg->owner.store(&t, std::memory_order_release);
        collect(pg);
        e.n_adopt++;
        if (pg->used == 0) { page_drop(e, pg); }                                   // emptied since it was left: give it back
        else if (has_room(pg)) { list_push(t.avail[c], pg); pg->where = 0; return pg; }
        else { list_push(t.avail[c], pg); pg->where = 0; to_full(t, pg); }        // full: the thread owns it now (its frees come back to it)
        e.ab_lock[c].lock();
    }
    e.ab_lock[c].unlock();
    pg = page_new(e, c);
    if (!pg) { return nullptr; }
    pg->owner.store(&t, std::memory_order_release);
    list_push(t.avail[c], pg); pg->where = 0;
    return pg;
}
inline void * alloc(env & e, tstate & t, size_t n) {
    const int c = class_of(n ? n : 1);
    if (e.stats) { t.n_alloc[c]++; }
    page * pg = t.avail[c];
    if (!pg || !has_room(pg)) { pg = refill(e, t, c); if (!pg) { return nullptr; } }
    void * p;
    if (pg->free) { p = pg->free; pg->free = *(void **) p; }
    else { p = (char *) pg + HDR + (size_t) pg->bump++ * size_of_class(c); }
    pg->used++;
    return p;
}
inline size_t usable(const env & e, const void * p) { return size_of_class(page_of(e, p)->cls); }
inline void release(env & e, tstate * t, void * p, page * pg) {   // pg: page_of(e, p), the caller's lookup
    if (t && pg->owner.load(std::memory_order_acquire) == t) {
        *(void **) p = pg->free; pg->free = p;
        if (pg->where == 1) { pg->full.store(0, std::memory_order_relaxed); to_avail(*t, pg); }
        if (--pg->used == 0 && pg != t->avail[pg->cls]) {   // empty and not the class's current page: back to its segment
            collect(pg);
            if (pg->used == 0) { list_del(t->avail[pg->cls], pg); pg->where = 2; pg->owner.store(nullptr, std::memory_order_relaxed); page_drop(e, pg); }
        }
        return;
    }
    if (pg->full.load(std::memory_order_seq_cst) && pg->full.exchange(0) == 1) {   // it was full: the block to the owner (once a full spell), who frees it
        if (tstate * o = pg->owner.load(std::memory_order_acquire)) {
            void * h = o->delayed.load(std::memory_order_relaxed);
            do { *(void **) p = h; } while (!o->delayed.compare_exchange_weak(h, p, std::memory_order_release, std::memory_order_relaxed));
            return;
        }
    }
    void * h = pg->tfree.load(std::memory_order_relaxed);
    do { *(void **) p = h; } while (!pg->tfree.compare_exchange_weak(h, p, std::memory_order_seq_cst, std::memory_order_relaxed));
}
// a state for a new thread (an ended thread's when there is one); nullptr: no memory
inline tstate * thread_start(env & e) {
    e.ts_lock.lock();
    tstate * t = e.tfree;
    if (t) { e.tfree = t->nfree; }
    e.ts_lock.unlock();
    if (!t) { void * m = e.raw_alloc(sizeof(tstate)); if (!m) { return nullptr; } t = new (m) tstate(); }
    else { t->nfree = nullptr; }
    return t;   // blocks left on its delayed stack: freed at its first refill
}
// the thread ends: its empty pages go back, the rest wait for another thread of their class; the state is kept for reuse (a late notify may still land)
inline void thread_done(env & e, tstate * t) {
    drain_delayed(e, *t);
    if (e.stats) { for (int c = 0; c < NC; ++c) { e.n_class[c] += t->n_alloc[c]; t->n_alloc[c] = 0; } }
    for (int c = 0; c < NC; ++c) {
        for (page ** lst : { &t->avail[c], &t->full[c] }) {
            while (page * pg = *lst) {
                list_del(*lst, pg);
                pg->full.store(0);
                pg->owner.store(nullptr, std::memory_order_seq_cst);
                collect(pg);   // a free that raced the store went to tfree: collected here or by the adopter
                pg->where = 0;
                if (pg->used == 0) { page_drop(e, pg); continue; }
                e.ab_lock[c].lock(); list_push(e.aband[c], pg); e.ab_lock[c].unlock();
            }
        }
    }
    e.ts_lock.lock(); t->nfree = e.tfree; e.tfree = t; e.ts_lock.unlock();
}
}
