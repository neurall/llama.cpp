// fork: the process's malloc goes through here (user 2026-12-05: "redir malloc to our func so we catch all allocs that we didnt redir to pool yet").
// libggml-base defines malloc & co., so the dynamic linker binds every caller in the process to these, and they forward to glibc's __libc_* entry points.
// LLAMA_MALLOC_TRACK=1: every live allocation of at least 1 MiB (LLAMA_MALLOC_TRACK_MIN bytes) is kept with its call stack; ggml_malloc_track_report_fork() names
// the callers by bytes still held. Off: one flag test per call. Linux/glibc only; elsewhere nothing is replaced.
#include <cstddef>   // defines __GLIBC__ for the test below
#if defined(__linux__) && defined(__GLIBC__)
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <execinfo.h>
#include <malloc.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/statfs.h>
#include <unistd.h>
#include "ggml-pheap-fork.h"
#include "ggml-slab-fork.h"
#include "ggml-outside-fork.h"
#include <cxxabi.h>
#include <cstdarg>
#include <sys/syscall.h>

extern "C" {
void * __libc_malloc(size_t);
void   __libc_free(void *);
void * __libc_calloc(size_t, size_t);
void * __libc_realloc(void *, size_t);
void * __libc_memalign(size_t, size_t);
}

// the file's own mappings go straight to the kernel: the mmap hook below counts the process's anonymous maps outside the pool
static inline void * sys_mmap(void * a, size_t n, int prot, int fl, int fd, off_t off) { return (void *) syscall(SYS_mmap, a, n, prot, fl, fd, off); }
static inline int sys_munmap(void * a, size_t n) { return (int) syscall(SYS_munmap, a, n); }
namespace {
constexpr int    MT_DEPTH = 8;
constexpr size_t MT_SLOTS = 1 << 16;
struct mt_rec { void * p; size_t n; void * st[MT_DEPTH]; int d; };
mt_rec               g_tab[MT_SLOTS];
std::atomic_flag     g_lock = ATOMIC_FLAG_INIT;
int                  g_on = -1;          // -1: env not read yet
size_t               g_min = (size_t) 1 << 20;
__attribute__((tls_model("initial-exec"))) thread_local bool t_in = false;   // inside the hook (backtrace may allocate); initial-exec: a TLS access never allocates

bool mt_on() {
    if (g_on < 0) {
        const char * v = getenv("LLAMA_MALLOC_TRACK");
        const char * m = getenv("LLAMA_MALLOC_TRACK_MIN");
        if (m) { g_min = (size_t) strtoull(m, nullptr, 10); }
        g_on = v && atoi(v) != 0;
    }
    return g_on == 1;
}
struct mt_guard { mt_guard() { while (g_lock.test_and_set(std::memory_order_acquire)) {} } ~mt_guard() { g_lock.clear(std::memory_order_release); } };
size_t mt_h(const void * p) { return ((uintptr_t) p >> 4) * 0x9E3779B97F4A7C15ull >> 48; }

}
// a debugger's breakpoint target (user 2026-12-05: "put dbg bpx to it run from dbg"): every allocation of at least 1 MiB calls it, tracking on or off.
// gdb: break ggml_malloc_big_fork, commands: bt 12, continue
extern "C" __attribute__((noinline, visibility("default"))) void ggml_malloc_big_fork(void * p, size_t n) { asm volatile("" :: "r"(p), "r"(n) : "memory"); }
namespace {
void mt_add(void * p, size_t n) {
    if (p && n >= ((size_t) 1 << 20) && !t_in) { ggml_malloc_big_fork(p, n); }
    if (!p || n < g_min || t_in || !mt_on()) { return; }
    t_in = true;
    void * st[MT_DEPTH + 2];
    const int d = backtrace(st, MT_DEPTH + 2);
    {
        mt_guard g;
        for (size_t i = mt_h(p), k = 0; k < MT_SLOTS; ++k, i = (i + 1) & (MT_SLOTS - 1)) {
            if (g_tab[i].p && g_tab[i].p != (void *) 1) { continue; }
            g_tab[i].p = p; g_tab[i].n = n; g_tab[i].d = d > 2 ? d - 2 : 0;
            memcpy(g_tab[i].st, st + 2, sizeof(void *) * (size_t) g_tab[i].d);   // past this hook and its caller wrapper
            break;
        }
    }
    t_in = false;
}
void mt_del(void * p) {
    if (!p || g_on != 1) { return; }
    mt_guard g;
    for (size_t i = mt_h(p), k = 0; k < MT_SLOTS; ++k, i = (i + 1) & (MT_SLOTS - 1)) {
        if (!g_tab[i].p) { return; }
        if (g_tab[i].p == p) { g_tab[i].p = (void *) 1; return; }   // a tombstone keeps the probe chain
    }
}
}

// ---- the pool heap (ggml-pheap-fork.h): every malloc of the process, from its first one, at the start of the pool's address range ----
// The range is reserved once (no memory behind it, as large as RAM). The heap grows up from its start: fresh pages until the pool maps its first chunk right
// after the heap's end, then the pool's blocks (ggml_rampool_heap_take_fork moves or drops the expert of each block it gives). Pool chunks are mapped after
// the heap (ggml_pheap_chunk_map_fork). A free inside the heap goes back to it, any older pointer to glibc. LLAMA_PHEAP=0: glibc serves all, the range still
// holds the pool's chunks.
namespace {
ph::heap          g_ph;
pthread_mutex_t   g_ph_mu = PTHREAD_MUTEX_INITIALIZER;
int               g_ph_state = 0;        // 0 not set up, 1 on, 2 off
__attribute__((tls_model("initial-exec"))) thread_local bool t_ph = false;   // inside the heap: an allocation from there goes to glibc
char *            g_va = nullptr;
size_t            g_va_size = 0;
char *            g_fence = nullptr;     // the first pool chunk's start: the heap grows past it only through the pool
char *            g_ph_limit = nullptr;  // the heap's end inside the pool: the unpinned room the pool left it (ggml_pheap_limit_fork); nullptr: none
size_t            g_ph_fallback = 0, g_ph_fallback_b = 0;   // allocations the heap could not serve (lock busy, no block)
std::atomic<size_t> g_out_min{0};      // 0: not counting (before the fill, no pool, the heap off)
size_t            g_req_take = 0, g_req_fb = 0;   // this request: the pool's blocks the heap took, the bytes of a pool block or more glibc served instead (the heap's demand)
size_t (*g_ph_take)(char * at, size_t want, int * why) = nullptr;   // the pool gives its blocks at `at` (ggml_pheap_take_fn_fork); why: outside::why of a stop
int               g_ph_why = 0;          // why the heap's last growth stopped short (outside::why), under g_ph_mu
struct ph_chunk { char * p; size_t n; };
ph_chunk          g_chunks[8192];
int               g_n_chunks = 0;
std::pair<size_t, size_t> g_holes[1024];   // (offset, bytes) of given-back chunk places
int               g_n_holes = 0;
size_t            g_va_top = 0;          // the chunk cursor (offset from g_va)
// the areas: pinned buffers (weights of a picture model, compute buffers, copies between cards), each registered with the driver as one piece, so no copy crosses
// two registrations. They lie in the range's second half, as large as RAM again (addresses only), where neither the heap nor a chunk grows into them
constexpr int     N_AREAS = 4096;
struct ph_area { char * p; size_t n, used; };
ph_area           g_areas[N_AREAS];      // sorted by address
int               g_n_areas = 0;
size_t            g_area_b = 0, g_area_most = 0;   // bytes now, the most so far
inline size_t r2m(size_t n) { return (n + ((size_t) 2 << 20) - 1) & ~(((size_t) 2 << 20) - 1); }

bool va_setup() {   // under g_ph_mu
    if (g_va) { return true; }
    const size_t sz = r2m((size_t) sysconf(_SC_PHYS_PAGES) * (size_t) sysconf(_SC_PAGE_SIZE) + ((size_t) 4 << 20));
    void * r = sys_mmap(nullptr, 2 * sz, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (r == MAP_FAILED) { return false; }
    g_va = (char *) r2m((uintptr_t) r); g_va_size = sz - (size_t) (g_va - (char *) r) - ((size_t) 2 << 20);
    g_fence = g_va + g_va_size;
    g_ph.base = g_ph.top = g_ph.lim = g_va;
    return true;
}
bool fresh(char * at, size_t n) { return sys_mmap(at, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) != MAP_FAILED; }
// more heap at `at`: fresh pages up to the pool, then the pool's blocks; the gap between two chunks gets fresh pages
size_t ph_grow(char * at, size_t want, void *) {
    size_t got = 0;
    while (got < want) {
        char * a = at + got;
        if (a >= g_va + g_va_size) { g_ph_why = outside::W_END; break; }
        if (a >= g_fence && (!g_ph_limit || a >= g_ph_limit)) { g_ph_why = g_ph_take ? outside::W_ROOM : outside::W_NOTAKE; break; }   // past the room the pool left unpinned: glibc serves it (a copy into memory across two pinned pieces fails)
        if (a < g_fence) {
            const size_t n = std::min(r2m(want - got), (size_t) (g_fence - a));
            if (!fresh(a, n)) { g_ph_why = outside::W_FRESH; break; }
            got += n; continue;
        }
        int k = -1;
        char * next = g_va + g_va_size;
        for (int i = 0; i < g_n_chunks; ++i) {
            if (a >= g_chunks[i].p && a < g_chunks[i].p + g_chunks[i].n) { k = i; break; }
            if (g_chunks[i].p > a && g_chunks[i].p < next) { next = g_chunks[i].p; }
        }
        if (k < 0) {   // a gap (a 2 MiB step's tail, a chunk given back)
            if (next == g_va + g_va_size) { g_ph_why = outside::W_END; break; }   // nothing after: the pool is all heap
            if (!fresh(a, (size_t) (next - a))) { g_ph_why = outside::W_FRESH; break; }
            got += (size_t) (next - a); continue;
        }
        if (!g_ph_take) { g_ph_why = outside::W_NOTAKE; break; }
        int tw = 0;
        const size_t t = g_ph_take(a, std::min(want - got, (size_t) (g_chunks[k].p + g_chunks[k].n - a)), &tw);
        if (t == 0) { g_ph_why = tw ? tw : outside::W_INUSE; break; }
        got += t;
        g_req_take += t;
    }
    return got;
}
// a big free range before the pool: its pages go back to the system (the heap's head and links at its start, the footer at its end stay). The pool's part is
// pinned and locked: it stays (its blocks are the pool's, taken back by a later shrink of the heap).
void ph_on_free(char * lo, char * hi) {
    if (hi > g_fence) { hi = g_fence; }
    char * a = (char *) (((uintptr_t) lo + 4096 + 4095) & ~(uintptr_t) 4095), * e = (char *) (((uintptr_t) hi - 4096) & ~(uintptr_t) 4095);
    if (e > a) { (void) madvise(a, (size_t) (e - a), MADV_DONTNEED); }
}
void sl_setup();   // the slabs (below), set up with the heap
bool ph_on() {
    if (g_ph_state == 0) {
        const char * v = getenv("LLAMA_PHEAP");
        g_ph_state = (v && v[0] == '0') ? 2 : 1;
        if (!va_setup()) { g_ph_state = 2; }
        g_ph.grow = ph_grow;
        g_ph.on_free = ph_on_free;
        if (g_ph_state == 1) { sl_setup(); }
    }
    return g_ph_state == 1;
}
inline bool ph_owns(const void * p) { return g_va && (const char *) p >= g_ph.base && (const char *) p < __atomic_load_n(&g_ph.lim, __ATOMIC_ACQUIRE); }
// LLAMA_SLAB_STATS=1: the heap's allocations by power of two and how often its lock was busy, the slabs' a class; printed at exit (sl_stats_print)
bool g_st = false;
std::atomic<uint64_t> g_st_heap[64] = {}, g_st_busy{0}, g_st_heap_free{0};
inline void ph_lock() {
    if (g_st && pthread_mutex_trylock(&g_ph_mu) == 0) { return; }
    if (g_st) { g_st_busy.fetch_add(1, std::memory_order_relaxed); }
    pthread_mutex_lock(&g_ph_mu);
}
void * ph_alloc(size_t n, size_t al, int * why = nullptr) {
    if (t_ph) { if (why) { *why = outside::W_NESTED; } return nullptr; }
    if (__atomic_load_n(&g_ph_state, __ATOMIC_ACQUIRE) == 2) { if (why) { *why = outside::W_OFF; } return nullptr; }   // off (LLAMA_PHEAP=0): glibc, no lock
    if (g_st) { g_st_heap[n ? 63 - __builtin_clzll(n) : 0].fetch_add(1, std::memory_order_relaxed); }
    t_ph = true;
    ph_lock();
    g_ph_why = 0;
    void * p = ph_on() ? ph::alloc(g_ph, n, al) : nullptr;
    if (!p && g_ph_state == 1) { g_ph_fallback++; g_ph_fallback_b += n; if (n >= g_out_min.load(std::memory_order_relaxed) && g_out_min.load(std::memory_order_relaxed) > 0) { g_req_fb += n; } }
    if (!p && why) { *why = g_ph_state != 1 ? outside::W_OFF : g_ph_why ? g_ph_why : outside::W_END; }
    pthread_mutex_unlock(&g_ph_mu);
    t_ph = false;
    return p;
}
void ph_free(void * p) {
    if (g_st) { g_st_heap_free.fetch_add(1, std::memory_order_relaxed); }
    ph_lock();
    ph::release(g_ph, p);
    pthread_mutex_unlock(&g_ph_mu);
}
// ---- small objects (ggml-slab-fork.h): up to 32 KiB (slab::MAXS) from per-thread pages in segments the heap serves; no lock on the owner's malloc / free ----
// LLAMA_SLAB=0: every size from the heap as before.
slab::env g_sl;
std::atomic<bool> g_sl_on{false};
pthread_key_t g_sl_key;
slab::tstate * const SL_DEAD = (slab::tstate *) 1;
__attribute__((tls_model("initial-exec"))) thread_local slab::tstate * t_sl = nullptr;   // nullptr: not started, SL_DEAD: the thread ended (its late frees go remote)
void * sl_raw_alloc(size_t n) { return ph_alloc(n, 16); }
void   sl_raw_free(void * p) { ph_free(p); }
void   sl_thread_end(void * v) { if (v && v != (void *) SL_DEAD) { slab::thread_done(g_sl, (slab::tstate *) v); } t_sl = SL_DEAD; }
// call sites (LLAMA_SLAB_STATS=1): every 1024th malloc / calloc of a thread records its stack; at exit the sites by count with their sizes
int frame_name(void * a, char * b, int cap);
constexpr int ST_D = 12;   // frames kept a site, after repeats (recursion) are dropped
struct st_site { void * st[ST_D]; int d; uint64_t n, bytes; size_t nmin, nmax; };
constexpr int ST_SITES = 1024;
st_site g_sites[ST_SITES];
std::atomic_flag g_sites_lk = ATOMIC_FLAG_INIT;
__attribute__((tls_model("initial-exec"))) thread_local unsigned t_st_cnt = 0;
__attribute__((tls_model("initial-exec"))) thread_local bool t_st_in = false;
__attribute__((noinline)) void st_sample_slow(size_t n) {
    t_st_in = true;
    void * raw[64];
    const int dr = backtrace(raw, 64);
    void * st[2 + ST_D]; int d = 0;   // st[2..]: the callers, a frame seen in the last 4 kept ones dropped (a recursive std::set copy filled every frame)
    for (int f = 2; f < dr && d < ST_D; ++f) {
        bool rep = false;
        for (int k = d - 1; k >= 0 && k >= d - 4; --k) { if (st[2 + k] == raw[f]) { rep = true; } }
        if (!rep) { st[2 + d++] = raw[f]; }
    }
    if (d > 0) {
        uint64_t h = 1469598103934665603ull;
        for (int f = 0; f < d; ++f) { h = (h ^ (uintptr_t) st[2 + f]) * 1099511628211ull; }
        while (g_sites_lk.test_and_set(std::memory_order_acquire)) {}
        for (int i = (int) (h % ST_SITES), k = 0; k < ST_SITES; ++k, i = (i + 1) % ST_SITES) {
            st_site & z = g_sites[i];
            const int dd = d;
            if (z.n && (z.d != dd || memcmp(z.st, st + 2, sizeof(void *) * (size_t) dd) != 0)) { continue; }
            if (!z.n) { z.d = dd; memcpy(z.st, st + 2, sizeof(void *) * (size_t) dd); z.nmin = n; z.nmax = n; }
            z.n += 1024; z.bytes += (uint64_t) n * 1024; if (n < z.nmin) { z.nmin = n; } if (n > z.nmax) { z.nmax = n; }
            break;
        }
        g_sites_lk.clear(std::memory_order_release);
    }
    t_st_in = false;
}
inline void st_sample(size_t n) { if (__builtin_expect(g_st, 0) && (++t_st_cnt & 1023) == 0 && !t_st_in) { st_sample_slow(n); } }
void st_print() {
    int idx[ST_SITES], m = 0;
    for (int i = 0; i < ST_SITES; ++i) { if (g_sites[i].n) { idx[m++] = i; } }
    std::sort(idx, idx + m, [](int a, int b) { return g_sites[a].n > g_sites[b].n; });
    fprintf(stderr, "slab stats: call sites (sampled 1 in 1024 a thread), by allocations:\n");
    for (int k = 0; k < m && k < 30; ++k) {
        const st_site & z = g_sites[idx[k]];
        fprintf(stderr, "slab stats: site %2d: ~%llu allocations, %zu..%zu B (mean %llu)\n", k, (unsigned long long) z.n, z.nmin, z.nmax, (unsigned long long) (z.bytes / z.n));
        for (int f = 0; f < z.d; ++f) { char b[400]; frame_name(z.st[f], b, sizeof(b)); fprintf(stderr, "slab stats:     %s\n", b); }
    }
}
void sl_stats_print() {
    uint64_t tot = 0, cls[slab::NC];
    for (int c = 0; c < slab::NC; ++c) { cls[c] = g_sl.n_class[c].load(); tot += cls[c]; }
    if (slab::tstate * t = t_sl; t && t != SL_DEAD) { for (int c = 0; c < slab::NC; ++c) { cls[c] += t->n_alloc[c]; tot += t->n_alloc[c]; } }
    fprintf(stderr, "slab stats: %llu slab allocations (threads still running not counted, but this one)\n", (unsigned long long) tot);
    for (int c = 0; c < slab::NC; ++c) { if (cls[c] * 1000 >= tot && cls[c]) { fprintf(stderr, "slab stats:   class %5u B: %llu\n", slab::size_of_class(c), (unsigned long long) cls[c]); } }
    uint64_t ht = 0; for (int i = 0; i < 64; ++i) { ht += g_st_heap[i].load(); }
    fprintf(stderr, "slab stats: %llu heap allocations, %llu heap frees, lock busy %llu times\n", (unsigned long long) ht, (unsigned long long) g_st_heap_free.load(), (unsigned long long) g_st_busy.load());
    for (int i = 0; i < 64; ++i) { if (uint64_t k = g_st_heap[i].load()) { fprintf(stderr, "slab stats:   heap %llu..%llu B: %llu\n", 1ull << i, (2ull << i) - 1, (unsigned long long) k); } }
    st_print();
}
void sl_setup() {   // under g_ph_mu, once the heap is on
    if (const char * st = getenv("LLAMA_SLAB_STATS"); st && atoi(st) != 0) { g_st = true; g_sl.stats = true; atexit(sl_stats_print); }
    const char * v = getenv("LLAMA_SLAB");
    if (v && v[0] == '0') { return; }
    const size_t ngr = g_va_size / slab::G;
    void * m = sys_mmap(nullptr, ngr, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);   // a byte a 4 KiB granule, touched where slabs are
    if (m == MAP_FAILED || pthread_key_create(&g_sl_key, sl_thread_end) != 0) { return; }
    g_sl.base = g_va; g_sl.map = (uint8_t *) m; g_sl.ngr = ngr; g_sl.raw_alloc = sl_raw_alloc; g_sl.raw_free = sl_raw_free;
    g_sl_on.store(true, std::memory_order_release);
}
inline slab::tstate * sl_thread() {   // this thread's state; nullptr: no slabs here (off, nested in the heap, the thread ended)
    slab::tstate * t = t_sl;
    if (__builtin_expect(t != nullptr && t != SL_DEAD, 1)) { return t; }
    if (t == SL_DEAD || t_ph || !g_sl_on.load(std::memory_order_acquire)) { return nullptr; }
    t_sl = SL_DEAD;                       // while starting: a nested malloc (pthread_setspecific's own) goes to the heap
    t = slab::thread_start(g_sl);
    if (!t) { t_sl = nullptr; return nullptr; }
    t_sl = t;
    pthread_setspecific(g_sl_key, t);     // its end gives the pages back (sl_thread_end)
    return t;
}
inline void * sl_alloc(size_t n) {   // nullptr: not a slab size or no slabs here
    if (n > slab::MAXS) { return nullptr; }
    if (slab::tstate * t = sl_thread()) { return slab::alloc(g_sl, *t, n); }
    return nullptr;
}
inline slab::page * sl_page(const void * p) { return g_sl_on.load(std::memory_order_relaxed) ? slab::page_of(g_sl, p) : nullptr; }   // one map byte (p outside the range: nullptr)
inline void sl_free(void * p, slab::page * pg) { slab::tstate * t = t_sl; slab::release(g_sl, t == SL_DEAD ? nullptr : t, p, pg); }
size_t libc_usable(void * p) { const size_t h = ((size_t *) p)[-1]; return (h & ~(size_t) 7) - ((h & 2) ? 16 : 8); }   // glibc's chunk head: size | flags, bit 1 = mmapped

// ---- outside the RAM pool (ggml-outside-fork.h; bug-log 30, user 2026-12-07: "spot allocs outside so we can catch and prevent or redir") ----
// From the pool's fill on (ggml_pheap_outside_on_fork: the pool's smallest block, an expert slice of the model) every allocation of at least that size
// the pool heap did not serve, and every anonymous mmap, is kept with its call stack. A caller's first one is named at once on stderr (the server log:
// size, why the heap did not take it, the caller); the request's end names the live ones (ggml_pheap_outside_report_fork) and llama-moecache-fork.cpp
// fails the cell on what is still live outside the pool's account (INV pool-owner). Allocations made while the pool has given their bytes first
// (ggml_pheap_lent_fork(true) ... (false) around them, on the allocating thread) are kept apart: inside the account.
// Why these layers and not the syscalls (user 2026-12-07: "or common syscall if faster and simpler"): glibc maps its arenas and big chunks through its own
// internal mmap and brk, which no interposed symbol sees, and a seccomp trap on them costs a signal a call. Every glibc allocation passes the malloc hooks
// above (the pool heap needs them anyway, and glibc's own functions call them), other code's mappings pass mmap and munmap, and the driver's pinned pages
// (cudaHostAlloc, mapped from its device file) are told by ggml-cuda (ggml_pheap_outside_note_fork).
outside::ledger     g_out;
std::atomic_flag    g_out_lock = ATOMIC_FLAG_INIT;
std::atomic<size_t> g_out_n{0};        // allocations it holds: a free looks it up only while there are some
__attribute__((tls_model("initial-exec"))) thread_local bool t_lent = false;   // this thread's allocations now: the pool gave their bytes first
struct out_guard { out_guard() { while (g_out_lock.test_and_set(std::memory_order_acquire)) {} } ~out_guard() { g_out_lock.clear(std::memory_order_release); } };

// a frame as "function+offset [library+offset]" (demangled, without its argument list) or "library+offset": dladdr names the nearest exported symbol
// below the address, which for a hidden function is another one; the library offset is what addr2line reads (that build's .so)
int frame_name(void * a, char * b, int cap) {
    Dl_info di;
    if (dladdr(a, &di) && di.dli_sname) {
        const char * lib = di.dli_fname ? strrchr(di.dli_fname, '/') : nullptr;
        int st = 0;
        char * dm = abi::__cxa_demangle(di.dli_sname, nullptr, nullptr, &st);
        const char * nm = st == 0 && dm ? dm : di.dli_sname;
        int len = (int) strlen(nm);
        for (int i = 0, depth = 0; i < len; ++i) {   // the argument list starts at the first '(' outside a template
            if (nm[i] == '<') { depth++; } else if (nm[i] == '>') { depth--; }
            else if (nm[i] == '(' && depth == 0 && i > 0 && strncmp(nm + (i >= 8 ? i - 8 : 0), "operator", i >= 8 ? 8 : 0) != 0) { len = i; break; }
        }
        const int o = snprintf(b, (size_t) cap, "%.*s+%#lx [%s+%#lx]", len > 120 ? 120 : len, nm, (unsigned long) ((char *) a - (char *) di.dli_saddr),
                               lib ? lib + 1 : "?", (unsigned long) ((char *) a - (char *) di.dli_fbase));
        free(dm);
        return o < cap ? o : cap - 1;
    }
    const char * f = di.dli_fname ? strrchr(di.dli_fname, '/') : nullptr;
    const int o = snprintf(b, (size_t) cap, "%s+%#lx", f ? f + 1 : "?", (unsigned long) ((char *) a - (char *) di.dli_fbase));
    return o < cap ? o : cap - 1;
}
int site_frames(const outside::site & x, char * b, int cap) {
    int o = 0;
    for (int f = 0; f < x.d && o < cap - 64; ++f) {
        if (f) { o += snprintf(b + o, (size_t) (cap - o), " < "); }
        o += frame_name(x.st[f], b + o, cap - o);
    }
    if (o >= cap) { o = cap - 1; }
    return o;
}
// a caller's first allocation outside the pool, named at once (write(2): no stdio lock inside malloc)
void out_tell(int s, size_t n, int why, bool lent, size_t live) {
    char line[2048];
    int o = snprintf(line, sizeof line, "pool heap: %s: %.1f MiB %s (%s), %.2f GiB live outside the pool's account now; caller: ",
                     lent ? "asked of the RAM pool first" : "OUTSIDE the RAM pool", n / 1048576.0,
                     why == outside::W_MMAP || why == outside::W_SHM ? "mapped" : why == outside::W_DRIVER ? "pinned" : "from glibc", outside::why_name(why), live / 1073741824.0);
    outside::site x;
    { out_guard g; x = g_out.sites[s]; }
    o += site_frames(x, line + o, (int) sizeof line - o - 2);
    line[o++] = '\n';
    ssize_t w = write(2, line, (size_t) o); (void) w;
}
__attribute__((noinline)) void out_add(void * p, size_t n, int why) {   // not inlined: its frame and its caller's (the hook) are the 2 skipped
    const size_t mn = g_out_min.load(std::memory_order_relaxed);
    if (!p || p == MAP_FAILED || mn == 0 || n < mn || t_in) { return; }
    t_in = true;
    const bool lent = t_lent;   // the pool gave these bytes before (ggml_pheap_lent_fork)
    void * st[64];
    int d = backtrace(st, why == outside::W_MMAP ? 64 : outside::D + 2);
    int k0 = 2;
    if (why == outside::W_MMAP && d > outside::D + 2) {   // a mapping inside a driver call: past the driver's own frames to the caller (outside::keep_from)
        bool v[64];
        for (int f = 2; f < d; ++f) { Dl_info di; const char * fn = dladdr(st[f], &di) && di.dli_fname ? strrchr(di.dli_fname, '/') : nullptr; v[f - 2] = outside::vendor_lib(fn ? fn + 1 : nullptr); }
        k0 = 2 + outside::keep_from(v, d - 2, outside::D);
    }
    if (d > k0 + outside::D) { d = k0 + outside::D; }
    bool fresh = false;
    int s;
    size_t live;
    {
        out_guard g;
        s = outside::add(g_out, p, n, st + k0, d > k0 ? d - k0 : 0, why, lent, &fresh);
        live = outside::outside_live(g_out);
        g_out_n.store(g_out.live_n, std::memory_order_relaxed);
    }
    if (fresh && s >= 0) { out_tell(s, n, why, lent, live); }
    t_in = false;
}
void out_del(void * p) {
    if (!p || g_out_n.load(std::memory_order_relaxed) == 0) { return; }
    out_guard g;
    outside::del(g_out, p);
    g_out_n.store(g_out.live_n, std::memory_order_relaxed);
}
size_t out_unmap(void * p, size_t n) {   // munmap: the bytes of every mapping inside [p, p + n) go
    if (!p || g_out_n.load(std::memory_order_relaxed) == 0) { return 0; }
    out_guard g;
    const size_t k = outside::unmap(g_out, p, n);
    g_out_n.store(g_out.live_n, std::memory_order_relaxed);
    return k;
}
// RAM a mapping holds: anonymous memory, or a shared file on tmpfs (memfd, /dev/shm); a regular file's pages are the page cache, hugetlbfs pages come
// from the huge page pool, a PROT_NONE reservation holds nothing
bool out_ram_map(int prot, int fl, int fd) {
    if (prot == PROT_NONE) { return false; }
    if (fl & MAP_ANONYMOUS) { return true; }
    if (!(fl & MAP_SHARED) || fd < 0 || g_out_min.load(std::memory_order_relaxed) == 0) { return false; }
    struct statfs sf;
    return fstatfs(fd, &sf) == 0 && (unsigned long) sf.f_type == 0x01021994ul;   // TMPFS_MAGIC
}
}

#define MT_EXP __attribute__((visibility("default")))   // ggml builds with hidden visibility: a hidden malloc interposes nothing
extern "C" {
MT_EXP void * malloc(size_t n) { st_sample(n); if (void * q = sl_alloc(n)) { mt_add(q, n); return q; } int w = 0; void * p = ph_alloc(n, 16, &w); if (!p) { p = __libc_malloc(n); out_add(p, n, w); } mt_add(p, n); return p; }
MT_EXP void   free(void * p) {
    if (!p) { return; }
    mt_del(p);
    if (slab::page * pg = sl_page(p)) { sl_free(p, pg); return; }   // the common case first: one map byte, no lock
    if (ph_owns(p)) { ph_free(p); return; }
    if (g_out_n.load(std::memory_order_relaxed) && libc_usable(p) >= g_out_min.load(std::memory_order_relaxed)) { out_del(p); }   // only a chunk the ledger could hold
    __libc_free(p);
}
MT_EXP void * calloc(size_t a, size_t b) {   // phcalloc
    size_t n;
    if (__builtin_mul_overflow(a, b, &n)) { return nullptr; }
    st_sample(n);
    if (void * q = sl_alloc(n)) { memset(q, 0, n); mt_add(q, n); return q; }
    int w = 0;
    void * p = ph_alloc(n, 16, &w);
    if (p) { memset(p, 0, n); } else { p = __libc_calloc(a, b); out_add(p, n, w); }
    mt_add(p, n);
    return p;
}
MT_EXP void * memalign(size_t al, size_t n) { if (al <= 16) { if (void * q = sl_alloc(n)) { mt_add(q, n); return q; } } int w = 0; void * p = ph_alloc(n, al, &w); if (!p) { p = __libc_memalign(al, n); out_add(p, n, w); } mt_add(p, n); return p; }
MT_EXP void * aligned_alloc(size_t al, size_t n) { return memalign(al, n); }
MT_EXP int    posix_memalign(void ** out, size_t al, size_t n) { void * p = memalign(al, n); if (!p) { return 12; } *out = p; return 0; }
MT_EXP void * valloc(size_t n) { return memalign(4096, n); }
MT_EXP void * pvalloc(size_t n) { return memalign(4096, (n + 4095) & ~(size_t) 4095); }
MT_EXP size_t malloc_usable_size(void * p) { return !p ? 0 : ph_owns(p) ? (sl_page(p) ? slab::usable(g_sl, p) : ph::usable(p)) : libc_usable(p); }
MT_EXP void * realloc(void * q, size_t n) {
    if (!q) { return malloc(n); }
    if (n == 0) { free(q); return nullptr; }
    if (!ph_owns(q)) { mt_del(q); out_del(q); void * p = __libc_realloc(q, n); out_add(p, n, outside::W_OLD); mt_add(p, n); return p; }   // an old glibc block stays there
    const size_t have = sl_page(q) ? slab::usable(g_sl, q) : ph::usable(q);
    if (n <= have) { return q; }
    void * p = malloc(n);
    if (!p) { return nullptr; }
    memcpy(p, q, have);
    free(q);
    return p;
}
MT_EXP void * reallocarray(void * q, size_t a, size_t b) { size_t n; if (__builtin_mul_overflow(a, b, &n)) { return nullptr; } return realloc(q, n); }
// anonymous mappings of the process (CUDA's host allocations, libraries, our own buffers): kept like a glibc fallback from the fill on (outside::W_MMAP);
// file mappings and PROT_NONE reservations hold no RAM of their own and are not kept. The file's own maps go through sys_mmap (above), never through these.
MT_EXP void * mmap(void * a, size_t n, int prot, int fl, int fd, off_t off) {
    void * r = sys_mmap(a, n, prot, fl, fd, off);
    if (r == MAP_FAILED) { return r; }
    if (fl & MAP_FIXED) { out_unmap(r, n); }   // over an older mapping: what it held there is gone
    if (out_ram_map(prot, fl, fd)) { out_add(r, n, (fl & MAP_ANONYMOUS) ? outside::W_MMAP : outside::W_SHM); }
    return r;
}
MT_EXP void * mmap64(void * a, size_t n, int prot, int fl, int fd, off_t off) { return mmap(a, n, prot, fl, fd, off); }
MT_EXP int munmap(void * a, size_t n) { out_unmap(a, n); return sys_munmap(a, n); }
MT_EXP void * mremap(void * old, size_t old_n, size_t new_n, int fl, ...) {
    void * na = nullptr;
    if (fl & MREMAP_FIXED) { va_list ap; va_start(ap, fl); na = va_arg(ap, void *); va_end(ap); }
    void * r = (void *) syscall(SYS_mremap, old, old_n, new_n, fl, na);
    if (r != MAP_FAILED && out_unmap(old, old_n) > 0) { out_add(r, new_n, outside::W_MMAP); }   // a kept mapping moved or grew: kept at its new place
    return r;
}

// the pool's chunks: in the reserved range after the heap (llama-moecache-fork.cpp rp_alloc). The first one fixes the fence: the heap grows past it only
// through the pool. MAP_FAILED: no room.
MT_EXP void * ggml_pheap_chunk_map_fork(size_t bytes) {
    pthread_mutex_lock(&g_ph_mu);
    t_ph = true;
    void * r = MAP_FAILED;
    ph_on();
    if (g_va && g_n_chunks < (int) (sizeof g_chunks / sizeof g_chunks[0])) {
        if (g_fence == g_va + g_va_size) { g_fence = g_va + r2m((size_t) (g_ph.lim - g_va)); g_va_top = (size_t) (g_fence - g_va); }
        const size_t n = r2m(bytes);
        size_t off = SIZE_MAX;
        for (int i = 0; i < g_n_holes; ++i) {
            if (g_holes[i].second < n) { continue; }
            off = g_holes[i].first;
            if (g_holes[i].second == n) { g_holes[i] = g_holes[--g_n_holes]; } else { g_holes[i].first += n; g_holes[i].second -= n; }
            break;
        }
        if (off == SIZE_MAX && g_va_top + n <= g_va_size) { off = g_va_top; g_va_top += n; }
        if (off != SIZE_MAX) {
            void * m = sys_mmap(g_va + off, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
            if (m != MAP_FAILED) { g_chunks[g_n_chunks++] = { (char *) m, bytes }; r = m; }
        }
    }
    t_ph = false;
    pthread_mutex_unlock(&g_ph_mu);
    return r != MAP_FAILED ? r : sys_mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);   // outside the range: a mapping of its own
}
// a chunk the pool gives back; false: the heap holds part of it (it stays mapped)
MT_EXP bool ggml_pheap_chunk_unmap_fork(void * p, size_t bytes) {
    char * c = (char *) p;
    if (!g_va || c < g_va || c >= g_va + g_va_size) { sys_munmap(p, bytes); return true; }
    pthread_mutex_lock(&g_ph_mu);
    bool ok = c >= g_ph.lim;
    if (ok) {
        (void) sys_mmap(c, r2m(bytes), PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0);   // the memory goes back, the range stays reserved
        for (int i = 0; i < g_n_chunks; ++i) { if (g_chunks[i].p == c) { g_chunks[i] = g_chunks[--g_n_chunks]; break; } }
        const size_t off = (size_t) (c - g_va);
        if (off + r2m(bytes) == g_va_top) { g_va_top = off; } else if (g_n_holes < 1024) { g_holes[g_n_holes++] = { off, r2m(bytes) }; }
    }
    pthread_mutex_unlock(&g_ph_mu);
    return ok;
}
// an area of the pool's range for one pinned buffer, `align` a power of two; nullptr: no room, or `bytes` is 0. used: the bytes the buffer fills (the rest is
// address room for a last huge page), what the totals count
MT_EXP void * ggml_pheap_area_map_fork(size_t bytes, size_t align, size_t used) {
    const size_t n = (bytes + 4095) & ~(size_t) 4095;
    align = align < 4096 ? 4096 : align;
    pthread_mutex_lock(&g_ph_mu);
    t_ph = true;
    ph_on();
    void * r = nullptr;
    if (g_va && n > 0 && n >= bytes && g_n_areas < N_AREAS) {
        const auto up = [&](const char * p) { return (char *) (((uintptr_t) p + align - 1) & ~(uintptr_t) (align - 1)); };
        char * const end = g_va + 2 * g_va_size;
        char * at = up(g_va + g_va_size);
        int i = 0;
        for (; i < g_n_areas && (at > g_areas[i].p || (size_t) (g_areas[i].p - at) < n); ++i) { at = up(g_areas[i].p + g_areas[i].n); }   // the first gap that holds it
        if (at < end && (size_t) (end - at) >= n && fresh(at, n)) {
            memmove(g_areas + i + 1, g_areas + i, (size_t) (g_n_areas - i) * sizeof g_areas[0]);
            g_areas[i] = { at, n, used };
            ++g_n_areas;
            g_area_b += used;
            if (g_area_b > g_area_most) { g_area_most = g_area_b; }
            r = at;
        }
    }
    t_ph = false;
    pthread_mutex_unlock(&g_ph_mu);
    return r;
}
// the memory goes back to the system, the range stays reserved; false: p is no area
MT_EXP bool ggml_pheap_area_unmap_fork(void * p) {
    pthread_mutex_lock(&g_ph_mu);
    int i = 0;
    while (i < g_n_areas && g_areas[i].p != p) { ++i; }
    const bool ok = i < g_n_areas;
    if (ok) {
        (void) sys_mmap(p, g_areas[i].n, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0);
        g_area_b -= g_areas[i].used;
        memmove(g_areas + i, g_areas + i + 1, (size_t) (g_n_areas - i - 1) * sizeof g_areas[0]);
        --g_n_areas;
    }
    pthread_mutex_unlock(&g_ph_mu);
    return ok;
}
MT_EXP void ggml_pheap_areas_fork(size_t * now, size_t * most) { pthread_mutex_lock(&g_ph_mu); *now = g_area_b; *most = g_area_most; pthread_mutex_unlock(&g_ph_mu); }
MT_EXP void ggml_pheap_limit_fork(void * lim) { pthread_mutex_lock(&g_ph_mu); g_ph_limit = (char *) lim; pthread_mutex_unlock(&g_ph_mu); }
MT_EXP void * ggml_pheap_fence_fork(void) { pthread_mutex_lock(&g_ph_mu); void * f = g_fence; pthread_mutex_unlock(&g_ph_mu); return f; }
MT_EXP bool ggml_pheap_on_fork(void) { pthread_mutex_lock(&g_ph_mu); const bool on = ph_on(); pthread_mutex_unlock(&g_ph_mu); return on; }
MT_EXP void ggml_pheap_take_fn_fork(size_t (*take)(char * at, size_t want, int * why)) { pthread_mutex_lock(&g_ph_mu); g_ph_take = take; pthread_mutex_unlock(&g_ph_mu); }
// from the RAM pool's fill on: allocations of at least min_bytes (the pool's smallest block) outside it are kept (0: no more)
MT_EXP void ggml_pheap_outside_on_fork(size_t min_bytes) { pthread_mutex_lock(&g_ph_mu); const bool on = ph_on(); pthread_mutex_unlock(&g_ph_mu); g_out_min.store(on ? min_bytes : 0); }
// on: the RAM pool gave the bytes of this thread's next allocations first (rp_give, a pin's shrink): they are kept as lent, inside the pool's account; off after them
MT_EXP void ggml_pheap_lent_fork(bool on) { t_lent = on; }
MT_EXP bool ggml_pheap_lent_is_fork(void) { return t_lent; }
// a request starts (no graph runs: the pool's lowest blocks may go): the heap's step becomes the last request's demand (the pool blocks it took and the
// allocations of a pool block or more glibc served instead), and that much is granted now in one growth, not taken block by block under the request's
// graphs (a block a graph reads stops a growth, and the allocation goes to glibc outside the pool: 1.07 GiB on Kimi K3.1 32k, t12). The jump is measured,
// never a fixed size; the first request has none. Returns the bytes granted and unused at the heap's top; *step: the step.
MT_EXP size_t ggml_pheap_request_fork(size_t * step) {
    pthread_mutex_lock(&g_ph_mu);
    size_t room = 0, st = 0;
    if (ph_on()) {
        st = g_req_take + g_req_fb;
        g_ph.step = st;
        t_ph = true;   // the grow runs the pool's take: nothing it allocates comes back here
        room = ph::reserve(g_ph, st);
        t_ph = false;
        g_req_take = g_req_fb = 0;   // after the reserve: its own take is not the next request's demand
    }
    pthread_mutex_unlock(&g_ph_mu);
    if (step) { *step = st; }
    return room;
}   // the mark is on: the caller asked the pool already (ggml_backend_buft_alloc_buffer asks once)
// memory no hook sees: the GPU driver's pinned pages (cudaHostAlloc maps them from its device file). bytes 0: freed
MT_EXP void ggml_pheap_outside_note_fork(void * p, size_t bytes) {
    if (bytes > 0) { out_add(p, bytes, outside::W_DRIVER); } else { out_del(p); }
}
// the ledger's totals: live bytes outside the account, live allocations, this request's peak, the size kept from (0: off)
MT_EXP void ggml_pheap_outside_fork(size_t * live_b, size_t * live_n, size_t * req_peak_b, size_t * min_b) {
    out_guard g;
    *live_b = outside::outside_live(g_out); *live_n = g_out.live_n; *req_peak_b = g_out.req_peak_b; *min_b = g_out_min.load();
}
// the request's end: totals and the callers by live bytes, then by this request's peak (new_request: the peaks start again)
MT_EXP void ggml_pheap_outside_report_fork(void (*out)(const char * line), bool new_request) {
    if (!out || g_out_min.load() == 0) { return; }
    t_in = true;
    static outside::ledger L;   // a copy: symbols are looked up without the lock
    { out_guard g; L = g_out; if (new_request) { outside::new_request(g_out); } }
    char line[2048];
    int o = snprintf(line, sizeof line, "pool heap: outside the RAM pool's account: %.2f GiB live in %zu allocations (%.2f GiB more asked of the pool first), peak this request %.2f GiB; "
                     "since the fill %zu allocations, %.2f GiB; why:", outside::outside_live(L) / 1073741824.0, L.live_n, L.lent_live_b / 1073741824.0, L.req_peak_b / 1073741824.0,
                     L.all_n, L.all_b / 1073741824.0);
    const auto clamp = [&] { if (o < 0) { o = 0; } if (o > (int) sizeof line - 1) { o = (int) sizeof line - 1; } };   // a cut line never writes past the buffer
    clamp();
    for (int w = 0; w < outside::W_N; ++w) { if (L.by_why[w]) { o += snprintf(line + o, sizeof line - (size_t) o, " %s %zu,", outside::why_name(w), L.by_why[w]); clamp(); } }
    if (L.lost_n) { o += snprintf(line + o, sizeof line - (size_t) o, " %zu not kept (tables full)", L.lost_n); clamp(); }
    out(line);
    static bool done[outside::NSITE];
    memset(done, 0, sizeof done);
    for (int k = 0; k < 8; ++k) {
        const int s = outside::top_site(L, done);
        if (s < 0) { break; }
        done[s] = true;
        const outside::site & x = L.sites[s];
        o = snprintf(line, sizeof line, "pool heap:   %.3f GiB live in %zu (%.3f asked first), peak %.3f GiB this request, %zu since the fill; why:", x.live_b / 1073741824.0, x.live_n,
                     x.lent_live_b / 1073741824.0, x.req_peak_b / 1073741824.0, x.all_n);
        clamp();
        for (int w = 0; w < outside::W_N; ++w) { if (x.by_why[w]) { o += snprintf(line + o, sizeof line - (size_t) o, " %s %zu,", outside::why_name(w), x.by_why[w]); clamp(); } }
        o += snprintf(line + o, sizeof line - (size_t) o, " caller: ");
        clamp();
        if ((int) sizeof line - o > 1) { site_frames(x, line + o, (int) sizeof line - o); }
        out(line);
    }
    t_in = false;
}
// the request's end: the GPU driver's own memory (and what glibc served while the pool's lock was busy) outside the account (outside::driver_site: lazily loaded kernel modules, the BLAS library's tables) is
// settled: the ledger counts it inside, and the caller has the pool give that many bytes (ggml_backend_host_pin_ask_fork). Memory with any frame of ours
// stays outside and fails the request's check (INV pool-owner). out: one line per settled site. Returns the bytes settled now
MT_EXP size_t ggml_pheap_outside_settle_driver_fork(void (*out)(const char * line)) {
    if (g_out_min.load() == 0) { return 0; }
    t_in = true;
    static outside::site S[outside::NSITE];   // a copy: symbols are looked up without the lock
    int n = 0;
    { out_guard g; n = g_out.n_sites; for (int i = 0; i < n; ++i) { S[i] = g_out.sites[i]; } }
    size_t total = 0;
    for (int i = 0; i < n; ++i) {
        if (S[i].live_b <= S[i].lent_live_b) { continue; }
        const char * lib[outside::D]; const char * sym[outside::D];
        for (int f = 0; f < S[i].d; ++f) {
            Dl_info di;
            const bool ok = dladdr(S[i].st[f], &di) != 0;
            const char * fn = ok && di.dli_fname ? strrchr(di.dli_fname, '/') : nullptr;
            lib[f] = ok && di.dli_fname ? (fn ? fn + 1 : di.dli_fname) : nullptr;
            sym[f] = ok ? di.dli_sname : nullptr;
        }
        if (!outside::driver_site(lib, sym, S[i].d)) { continue; }
        size_t got;
        { out_guard g; got = outside::settle(g_out, i); }
        total += got;
        if (out && got) {
            char line[2048];
            int o = snprintf(line, sizeof line, "pool heap: settled %.1f MiB the GPU driver made for itself (%zu since the fill): the pool gives those bytes now; caller: ",
                             got / 1048576.0, S[i].all_n);
            if (o > 0 && o < (int) sizeof line - 1) { site_frames(S[i], line + o, (int) sizeof line - o); }
            out(line);
        }
    }
    // the allocations glibc served only because the pool's lock was busy (the fill's pin threads held it): pool-heap allocations that lost a race, settled
    // the same way; every other reason stays outside (outside::settle_why, bug-log 40)
    size_t busy;
    { out_guard g; busy = outside::settle_why(g_out, outside::W_LOCK); }
    total += busy;
    if (out && busy) {
        char line[256];
        snprintf(line, sizeof line, "pool heap: settled %.1f MiB served by glibc while the pool's lock was busy: inside the pool's account now", busy / 1048576.0);
        out(line);
    }
    t_in = false;
    return total;
}
MT_EXP void ggml_pheap_stats_fork(size_t * heap, size_t * used, size_t * fallback_n, size_t * fallback_b) {
    pthread_mutex_lock(&g_ph_mu);
    *heap = (size_t) (g_ph.lim - g_ph.base); *used = g_ph.used; *fallback_n = g_ph_fallback; *fallback_b = g_ph_fallback_b;
    pthread_mutex_unlock(&g_ph_mu);
}

// the live allocations >= the threshold by call stack, the largest first, into the log (llama-moecache-fork.cpp calls it at each request's end)
MT_EXP void ggml_malloc_track_report_fork(void (*out)(const char * line)) {
    if (g_on != 1 || !out) { return; }
    t_in = true;
    struct grp { void * st[MT_DEPTH]; int d; size_t n, k; };
    static grp gs[512];
    int ng = 0;
    size_t tot = 0;
    {
        mt_guard g;
        for (size_t i = 0; i < MT_SLOTS; ++i) {
            const mt_rec & r = g_tab[i];
            if (!r.p || r.p == (void *) 1) { continue; }
            tot += r.n;
            int j = 0;
            for (; j < ng; ++j) { if (gs[j].d == r.d && memcmp(gs[j].st, r.st, sizeof(void *) * (size_t) r.d) == 0) { break; } }
            if (j == ng) { if (ng == 512) { continue; } gs[ng].d = r.d; memcpy(gs[ng].st, r.st, sizeof(void *) * (size_t) r.d); gs[ng].n = 0; gs[ng].k = 0; ng++; }
            gs[j].n += r.n; gs[j].k++;
        }
    }
    char line[2048];
    snprintf(line, sizeof line, "malloc-track: %.2f GiB live in allocations >= %zu bytes, %d call stacks; the largest:", tot / 1073741824.0, g_min, ng);
    out(line);
    for (int s = 0; s < 12 && s < ng; ++s) {
        int b = s;
        for (int j = s + 1; j < ng; ++j) { if (gs[j].n > gs[b].n) { b = j; } }
        grp t = gs[s]; gs[s] = gs[b]; gs[b] = t;
        int o = snprintf(line, sizeof line, "malloc-track:   %.3f GiB in %zu:", gs[s].n / 1073741824.0, gs[s].k);
        for (int f = 0; f < gs[s].d && o < (int) sizeof line - 200; ++f) {
            Dl_info di;
            if (dladdr(gs[s].st[f], &di) && di.dli_sname) { o += snprintf(line + o, sizeof line - (size_t) o, " %s", di.dli_sname); }
            else { o += snprintf(line + o, sizeof line - (size_t) o, " %s+%#lx", di.dli_fname ? strrchr(di.dli_fname, '/') + 1 : "?", (unsigned long) ((char *) gs[s].st[f] - (char *) (di.dli_fbase))); }
        }
        out(line);
    }
    t_in = false;
}
}
#else
#include <cstdlib>
#include "ggml.h"
#define MT_EXP GGML_API   // dllexport on Windows (the Linux branch's visibility attribute exports nothing there)
extern "C" {
MT_EXP void ggml_malloc_track_report_fork(void (*)(const char *)) {}
MT_EXP void * ggml_pheap_chunk_map_fork(size_t bytes) { return malloc(bytes); }   // shortcut: no range on other systems, a plain allocation
MT_EXP bool ggml_pheap_chunk_unmap_fork(void * p, size_t) { free(p); return true; }
MT_EXP void * ggml_pheap_area_map_fork(size_t, size_t, size_t) { return nullptr; }   // the caller takes the driver's own pinned memory
MT_EXP bool ggml_pheap_area_unmap_fork(void *) { return false; }
MT_EXP void ggml_pheap_areas_fork(size_t * now, size_t * most) { *now = *most = 0; }
MT_EXP void ggml_pheap_take_fn_fork(size_t (*)(char *, size_t, int *)) {}
MT_EXP void ggml_pheap_outside_on_fork(size_t) {}
MT_EXP void ggml_pheap_lent_fork(bool) {}
MT_EXP bool ggml_pheap_lent_is_fork(void) { return false; }
MT_EXP size_t ggml_pheap_request_fork(size_t * step) { if (step) { *step = 0; } return 0; }
MT_EXP void ggml_pheap_outside_note_fork(void *, size_t) {}
MT_EXP void ggml_pheap_outside_fork(size_t * a, size_t * b, size_t * c, size_t * d) { *a = *b = *c = *d = 0; }
MT_EXP void ggml_pheap_outside_report_fork(void (*)(const char *), bool) {}
MT_EXP bool ggml_pheap_on_fork(void) { return false; }
MT_EXP void ggml_pheap_limit_fork(void *) {}
MT_EXP void * ggml_pheap_fence_fork(void) { return nullptr; }
MT_EXP void ggml_pheap_stats_fork(size_t * a, size_t * b, size_t * c, size_t * d) { *a = *b = *c = *d = 0; }
MT_EXP size_t ggml_pheap_outside_settle_driver_fork(void (*)(const char *)) { return 0; }
}
#endif
