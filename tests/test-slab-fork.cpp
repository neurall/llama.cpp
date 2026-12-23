// fork: ggml-slab-fork.h on the pool heap (ggml-pheap-fork.h): threads allocate, free their own objects and each other's, end and leave pages that others
// adopt; every object's bytes stay its own; at the end every page and segment is back in the heap. Then single-thread speed and bytes against the heap alone.
#undef NDEBUG   // a release build keeps the asserts
#include "../ggml/src/ggml-pheap-fork.h"
#include "../ggml/src/ggml-slab-fork.h"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <random>
#include <thread>
#include <vector>
#include <sys/mman.h>

static size_t g_cap;
static size_t grow(char * at, size_t want, void * ud) { char * base = (char *) ud; size_t s = (want + 4095) & ~(size_t) 4095; if ((size_t) (at - base) + s > g_cap) { return 0; } return s; }
static ph::heap   g_h;
static std::mutex g_mu;
static slab::env  g_e;
static thread_local slab::tstate * t_s = nullptr;
static slab::tstate & ts() { if (!t_s) { t_s = slab::thread_start(g_e); } return *t_s; }
static void tdone() { if (t_s) { slab::thread_done(g_e, t_s); t_s = nullptr; } }

static void * raw_alloc(size_t n) { std::lock_guard<std::mutex> g(g_mu); return ph::alloc(g_h, n); }
static void   raw_free(void * p) { std::lock_guard<std::mutex> g(g_mu); ph::release(g_h, p); }

struct obj { unsigned char * p; size_t n; unsigned char v; };
static void check(const obj & o) { for (size_t i = 0; i < o.n; ++i) { if (o.p[i] != o.v) { fprintf(stderr, "object %p byte %zu: %u not %u\n", (void *) o.p, i, o.p[i], o.v); assert(false); } } }

int main() {
    // classes: monotonic, 16-aligned, waste at most 1/8 past 128
    for (int c = 0; c < slab::NC; ++c) {
        assert(slab::size_of_class(c) % 16 == 0);
        if (c) { assert(slab::size_of_class(c) > slab::size_of_class(c - 1)); }
    }
    for (size_t n = 1; n <= slab::MAXS; ++n) {
        const int c = slab::class_of(n);
        assert(c >= 0 && c < slab::NC && slab::size_of_class(c) >= n);
        assert(c == 0 || slab::size_of_class(c - 1) < n);
        if (n > 128) { assert((slab::size_of_class(c) - n) * 8 <= n); }
    }

    g_cap = (size_t) 1 << 32;
    char * mem = (char *) mmap(nullptr, g_cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    g_h.base = g_h.top = g_h.lim = mem; g_h.grow = grow; g_h.ud = mem;
    g_e.base = mem; g_e.ngr = g_cap / slab::G;
    g_e.map = (uint8_t *) mmap(nullptr, g_e.ngr, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    g_e.raw_alloc = raw_alloc; g_e.raw_free = raw_free;

    // threads: own frees, frees of others' objects (a shared exchange), exits with live objects (abandoned pages adopted later)
    std::mutex xmu;
    std::vector<obj> exch;
    auto work = [&](int id, int iters) {
        std::mt19937_64 rng(id * 7919 + 1);
        std::vector<obj> live;
        for (int it = 0; it < iters; ++it) {
            const unsigned r = rng() % 100;
            if (r < 52 || live.empty()) {
                const size_t n = 1 + rng() % (rng() % 4 ? 128 : slab::MAXS);
                obj o{ (unsigned char *) slab::alloc(g_e, ts(), n), n, (unsigned char) rng() };
                assert(o.p && ((uintptr_t) o.p & 15) == 0 && slab::page_of(g_e, o.p) && slab::usable(g_e, o.p) >= n);
                memset(o.p, o.v, n);
                live.push_back(o);
            } else if (r < 92) {
                const size_t k = rng() % live.size();
                check(live[k]); slab::release(g_e, &ts(), live[k].p); live[k] = live.back(); live.pop_back();
            } else if (r < 96) {   // hand one to another thread
                const size_t k = rng() % live.size();
                std::lock_guard<std::mutex> g(xmu); exch.push_back(live[k]); live[k] = live.back(); live.pop_back();
            } else {               // free one another thread made
                obj o{};
                { std::lock_guard<std::mutex> g(xmu); if (exch.empty()) { continue; } o = exch.back(); exch.pop_back(); }
                check(o); slab::release(g_e, &ts(), o.p);
            }
        }
        // leave a third alive past the thread's end (its pages are abandoned), hand them over to be freed by later threads
        for (size_t k = 0; k < live.size(); ++k) {
            if (k % 3 == 0) { std::lock_guard<std::mutex> g(xmu); exch.push_back(live[k]); }
            else { check(live[k]); slab::release(g_e, &ts(), live[k].p); }
        }
        tdone();
    };
    for (int round = 0; round < 3; ++round) {
        std::vector<std::thread> th;
        for (int i = 0; i < 8; ++i) { th.emplace_back(work, round * 8 + i, 200000); }
        for (auto & t : th) { t.join(); }
        printf("round %d: %zu pages, %zu segments, %zu adopted, %zu objects handed over\n", round, g_e.n_pages.load(), g_e.n_segs.load(), g_e.n_adopt.load(), exch.size());
    }
    // the last thread frees what is left and ends: every page (abandoned ones adopted on the way) and segment goes back
    std::thread([&] {
        for (auto & o : exch) { check(o); slab::release(g_e, &ts(), o.p); }
        exch.clear();
        for (int c = 0; c < slab::NC; ++c) { void * p = slab::alloc(g_e, ts(), slab::size_of_class(c)); slab::release(g_e, &ts(), p); }   // adopts each class's abandoned pages
        tdone();
    }).join();
    {
        for (int c = 0; c < slab::NC; ++c) {   // abandoned with only foreign frees pending: an adopter takes them back
            while (slab::page * pg = g_e.aband[c]) { slab::list_del(g_e.aband[c], pg); slab::collect(pg); assert(pg->used == 0); slab::page_drop(g_e, pg); }
        }
    }
    printf("end: %zu pages, %zu segments, heap used %zu bytes\n", g_e.n_pages.load(), g_e.n_segs.load(), g_h.used);
    // ended threads' states stay for reuse (a block freed late onto one waits for its next thread): they are the heap's only bytes left
    size_t nts = 0; for (slab::tstate * t = g_e.tfree; t; t = t->nfree) { nts++; }
    printf("thread states kept: %zu (%zu bytes)\n", nts, nts * sizeof(slab::tstate));
    assert(g_e.n_pages == 0 && g_e.n_segs == 0 && g_h.used <= nts * (sizeof(slab::tstate) + 64));

    // speed and bytes, one thread: 1M objects of 8..256 bytes live, then freed, heap alone vs slabs
    {
        const int N = 1000000;
        std::vector<void *> v(N);
        std::mt19937_64 rng(5);
        std::vector<size_t> sz(N);
        for (auto & s : sz) { s = 8 + rng() % 249; }
        size_t want = 0; for (auto s : sz) { want += s; }
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < N; ++i) { std::lock_guard<std::mutex> g(g_mu); v[i] = ph::alloc(g_h, sz[i]); }
        const size_t heap_bytes = g_h.used;
        for (int i = 0; i < N; ++i) { std::lock_guard<std::mutex> g(g_mu); ph::release(g_h, v[i]); }
        auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < N; ++i) { v[i] = slab::alloc(g_e, ts(), sz[i]); }
        const size_t slab_bytes = g_h.used;
        for (int i = 0; i < N; ++i) { slab::release(g_e, &ts(), v[i]); }
        auto t2 = std::chrono::steady_clock::now();
        const double h_ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / N, s_ns = std::chrono::duration<double, std::nano>(t2 - t1).count() / N;
        printf("1M objects 8-256 B (%zu bytes asked): heap %zu bytes, %.1f ns an alloc+free; slabs %zu bytes, %.1f ns\n", want, heap_bytes, h_ns, slab_bytes, s_ns);
        assert(slab_bytes < heap_bytes);
        tdone();
    }
    printf("ok\n");
    return 0;
}
