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
    printf("ok: 400k random allocs/frees (aligned, calloc), contents intact, all merged back, peak lim %zu MiB, grows %zu\n", (size_t) (h.lim - h.base) >> 20, h.n_grow);
}
