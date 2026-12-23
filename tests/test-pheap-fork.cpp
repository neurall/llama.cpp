#undef NDEBUG   // a release build keeps the asserts
#include "ggml-pheap-fork.h"
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>
#include <sys/mman.h>
static size_t g_cap;
static size_t grow(char * at, size_t want, void * ud) { char * base = (char *) ud; size_t s = (want + 4095) & ~(size_t) 4095; if ((size_t) (at - base) + s > g_cap) { return 0; } return s; }
int main() {
    g_cap = (size_t) 1 << 30;
    char * mem = (char *) mmap(nullptr, g_cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    ph::heap h; h.base = h.top = h.lim = mem; h.grow = grow; h.ud = mem;
    std::mt19937_64 rng(1);
    struct a { unsigned char * p; size_t n; unsigned char v; };
    std::vector<a> live;
    for (int it = 0; it < 400000; ++it) {
        if (live.empty() || rng() % 100 < 50) {
            size_t n = rng() % 8 == 0 ? rng() % (1 << 20) : rng() % 300;
            size_t al = rng() % 6 == 0 ? (size_t) 1 << (5 + rng() % 8) : 16;
            if (al > 16 && rng() % 2) {} unsigned char * p = (unsigned char *) (al == 16 && rng() % 5 == 0 ? ph::calloc(h, 1, n) : ph::alloc(h, n, al));
            if (!(p && ((uintptr_t) p % al) == 0 && ph::owns(h, p) && ph::usable(p) >= n)) { printf("it %d n %zu al %zu p %p own %d us %zu top-base %zu\n", it, n, al, (void*)p, p?ph::owns(h,p):0, p?ph::usable(p):0, (size_t)(h.top-h.base)); return 1; }
            for (size_t i = 0; i < n; ++i) { if (i < 64 || i + 64 > n) { if (rng() % 5 == 4) {} } }
            unsigned char v = (unsigned char) rng();
            memset(p, v, n);
            live.push_back({ p, n, v });
        } else {
            size_t i = rng() % live.size();
            a x = live[i];
            for (size_t k = 0; k < x.n; k += 97) { assert(x.p[k] == x.v); }
            if (x.n) { assert(x.p[x.n - 1] == x.v); }
            ph::release(h, x.p);
            live[i] = live.back(); live.pop_back();
        }
    }
    for (auto & x : live) { ph::release(h, x.p); }
    assert(h.used == 0 && h.top == h.base);   // everything merged back into the wilderness
    unsigned char * z = (unsigned char *) ph::alloc(h, 1000); memset(z, 7, 1000); ph::release(h, z);
    z = (unsigned char *) ph::calloc(h, 10, 100); for (int i = 0; i < 1000; ++i) { assert(z[i] == 0); }
    assert(ph::calloc(h, SIZE_MAX / 2, 3) == nullptr);
    {   // the step: one growth of the measured demand serves the request's allocations; a growth that stops short past the need still serves it
        ph::heap g; g.base = g.top = g.lim = mem; g.grow = grow; g.ud = mem;
        const size_t MiB = (size_t) 1 << 20;
        std::vector<void *> v;
        for (int i = 0; i < 64; ++i) { v.push_back(ph::alloc(g, MiB)); }
        const size_t grows_nostep = g.n_grow;
        for (void * q : v) { ph::release(g, q); }
        ph::heap s2; s2.base = s2.top = s2.lim = mem; s2.grow = grow; s2.ud = mem; s2.step = 64 * (MiB + 64);
        assert(ph::reserve(s2, s2.step) >= s2.step);
        const size_t grows_reserved = s2.n_grow;
        v.clear();
        for (int i = 0; i < 64; ++i) { v.push_back(ph::alloc(s2, MiB)); assert(v.back()); }
        assert(s2.n_grow == grows_reserved);   // nothing grew inside the "request": the reserve covered it
        assert(grows_nostep >= 32);            // block by block without a step
        for (void * q : v) { ph::release(s2, q); }
        // a step bigger than the room: the need is still served (the grow gives a prefix)
        g_cap = (size_t) (s2.lim - mem) + 4 * MiB;
        s2.step = (size_t) 1 << 29;
        void * big = ph::alloc(s2, (size_t) (s2.lim - s2.top) + 2 * MiB);
        assert(big != nullptr);
        ph::release(s2, big);
        g_cap = (size_t) 1 << 30;
        printf("ok: step: %zu grows block by block, 0 inside the request after one reserve\n", grows_nostep);
    }
    printf("ok: 400k random allocs/frees (aligned, calloc), contents intact, all merged back, peak lim %zu MiB, grows %zu\n", (size_t) (h.lim - h.base) >> 20, h.n_grow);
    {   // search cost (531cc753c: first fit walked every smaller block of a range bin on each call, 15 ms a decode token): 2000 free blocks of 4100 B
        // in the 4096..5119 bin, kept apart by small blocks in use, then 2000 requests of 5000 B (same bin): each walks at most WALK_MAX steps
        ph::heap s; s.base = s.top = s.lim = mem; s.grow = grow; s.ud = mem;
        std::vector<void *> holes, seps, got;
        for (int i = 0; i < 2000; ++i) { holes.push_back(ph::alloc(s, 4100 - 16)); seps.push_back(ph::alloc(s, 32)); }
        for (void * q : holes) { ph::release(s, q); }
        assert(ph::bin_of(4100) == ph::bin_of(5024));   // 5000 bytes + the 16-byte head, rounded to 16
        s.n_walk = 0;
        for (int i = 0; i < 2000; ++i) { void * q = ph::alloc(s, 5000); assert(q && ph::usable(q) >= 5000); memset(q, 1, 5000); got.push_back(q); }
        const size_t walk_big = s.n_walk;
        assert(walk_big <= (size_t) 2000 * ph::WALK_MAX);         // first fit: 2000 * 2000 / 2 steps
        s.n_walk = 0;
        for (int i = 0; i < 2000; ++i) { void * q = ph::alloc(s, 4000); assert(q && ph::usable(q) >= 4000); got.push_back(q); }   // the holes serve smaller requests
        assert(s.top - s.base < (ptrdiff_t) (2000 * (4100 + 48) + 2000 * 5024 + (1 << 20)));   // they were used, not left behind the wilderness
        for (void * q : got) { ph::release(s, q); }
        for (void * q : seps) { ph::release(s, q); }
        assert(s.used == 0 && s.top == s.base);
        printf("ok: search: 2000 requests past 2000 smaller blocks in their bin took %zu list steps (cap %d each), the smaller blocks served later\n", walk_big, ph::WALK_MAX);
    }
}
