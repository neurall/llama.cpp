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
#include <unistd.h>
#include "ggml-pheap-fork.h"

extern "C" {
void * __libc_malloc(size_t);
void   __libc_free(void *);
void * __libc_calloc(size_t, size_t);
void * __libc_realloc(void *, size_t);
void * __libc_memalign(size_t, size_t);
}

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
size_t (*g_ph_take)(char * at, size_t want) = nullptr;   // the pool gives its blocks at `at` (ggml_pheap_take_fn_fork)
struct ph_chunk { char * p; size_t n; };
ph_chunk          g_chunks[8192];
int               g_n_chunks = 0;
std::pair<size_t, size_t> g_holes[1024];   // (offset, bytes) of given-back chunk places
int               g_n_holes = 0;
size_t            g_va_top = 0;          // the chunk cursor (offset from g_va)
inline size_t r2m(size_t n) { return (n + ((size_t) 2 << 20) - 1) & ~(((size_t) 2 << 20) - 1); }

bool va_setup() {   // under g_ph_mu
    if (g_va) { return true; }
    const size_t sz = r2m((size_t) sysconf(_SC_PHYS_PAGES) * (size_t) sysconf(_SC_PAGE_SIZE) + ((size_t) 4 << 20));
    void * r = mmap(nullptr, sz, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (r == MAP_FAILED) { return false; }
    g_va = (char *) r2m((uintptr_t) r); g_va_size = sz - (size_t) (g_va - (char *) r) - ((size_t) 2 << 20);
    g_fence = g_va + g_va_size;
    g_ph.base = g_ph.top = g_ph.lim = g_va;
    return true;
}
bool fresh(char * at, size_t n) { return mmap(at, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) != MAP_FAILED; }
// more heap at `at`: fresh pages up to the pool, then the pool's blocks; the gap between two chunks gets fresh pages
size_t ph_grow(char * at, size_t want, void *) {
    size_t got = 0;
    while (got < want) {
        char * a = at + got;
        if (a >= g_va + g_va_size) { break; }
        if (a >= g_fence && (!g_ph_limit || a >= g_ph_limit)) { break; }   // past the room the pool left unpinned: glibc serves it (a copy into memory across two pinned pieces fails)
        if (a < g_fence) {
            const size_t n = std::min(r2m(want - got), (size_t) (g_fence - a));
            if (!fresh(a, n)) { break; }
            got += n; continue;
        }
        int k = -1;
        char * next = g_va + g_va_size;
        for (int i = 0; i < g_n_chunks; ++i) {
            if (a >= g_chunks[i].p && a < g_chunks[i].p + g_chunks[i].n) { k = i; break; }
            if (g_chunks[i].p > a && g_chunks[i].p < next) { next = g_chunks[i].p; }
        }
        if (k < 0) {   // a gap (a 2 MiB step's tail, a chunk given back)
            if (next == g_va + g_va_size) { break; }   // nothing after: the pool is all heap
            if (!fresh(a, (size_t) (next - a))) { break; }
            got += (size_t) (next - a); continue;
        }
        if (!g_ph_take) { break; }
        const size_t t = g_ph_take(a, std::min(want - got, (size_t) (g_chunks[k].p + g_chunks[k].n - a)));
        if (t == 0) { break; }
        got += t;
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
bool ph_on() {
    if (g_ph_state == 0) {
        const char * v = getenv("LLAMA_PHEAP");
        g_ph_state = (v && v[0] == '0') ? 2 : 1;
        if (!va_setup()) { g_ph_state = 2; }
        g_ph.grow = ph_grow;
        g_ph.on_free = ph_on_free;
    }
    return g_ph_state == 1;
}
inline bool ph_owns(const void * p) { return g_va && (const char *) p >= g_ph.base && (const char *) p < __atomic_load_n(&g_ph.lim, __ATOMIC_ACQUIRE); }
void * ph_alloc(size_t n, size_t al) {
    if (t_ph) { return nullptr; }
    t_ph = true;
    pthread_mutex_lock(&g_ph_mu);
    void * p = ph_on() ? ph::alloc(g_ph, n, al) : nullptr;
    if (!p && g_ph_state == 1) { g_ph_fallback++; g_ph_fallback_b += n; }
    pthread_mutex_unlock(&g_ph_mu);
    t_ph = false;
    return p;
}
void ph_free(void * p) {
    pthread_mutex_lock(&g_ph_mu);
    ph::release(g_ph, p);
    pthread_mutex_unlock(&g_ph_mu);
}
size_t libc_usable(void * p) { const size_t h = ((size_t *) p)[-1]; return (h & ~(size_t) 7) - ((h & 2) ? 16 : 8); }   // glibc's chunk head: size | flags, bit 1 = mmapped
}

#define MT_EXP __attribute__((visibility("default")))   // ggml builds with hidden visibility: a hidden malloc interposes nothing
extern "C" {
MT_EXP void * malloc(size_t n) { void * p = ph_alloc(n, 16); if (!p) { p = __libc_malloc(n); } mt_add(p, n); return p; }
MT_EXP void   free(void * p) { if (!p) { return; } mt_del(p); if (ph_owns(p)) { ph_free(p); } else { __libc_free(p); } }
MT_EXP void * calloc(size_t a, size_t b) {   // phcalloc
    size_t n;
    if (__builtin_mul_overflow(a, b, &n)) { return nullptr; }
    void * p = ph_alloc(n, 16);
    if (p) { memset(p, 0, n); } else { p = __libc_calloc(a, b); }
    mt_add(p, n);
    return p;
}
MT_EXP void * memalign(size_t al, size_t n) { void * p = ph_alloc(n, al); if (!p) { p = __libc_memalign(al, n); } mt_add(p, n); return p; }
MT_EXP void * aligned_alloc(size_t al, size_t n) { return memalign(al, n); }
MT_EXP int    posix_memalign(void ** out, size_t al, size_t n) { void * p = memalign(al, n); if (!p) { return 12; } *out = p; return 0; }
MT_EXP void * valloc(size_t n) { return memalign(4096, n); }
MT_EXP void * pvalloc(size_t n) { return memalign(4096, (n + 4095) & ~(size_t) 4095); }
MT_EXP size_t malloc_usable_size(void * p) { return !p ? 0 : ph_owns(p) ? ph::usable(p) : libc_usable(p); }
MT_EXP void * realloc(void * q, size_t n) {
    if (!q) { return malloc(n); }
    if (n == 0) { free(q); return nullptr; }
    if (!ph_owns(q)) { mt_del(q); void * p = __libc_realloc(q, n); mt_add(p, n); return p; }   // an old glibc block stays there
    const size_t have = ph::usable(q);
    if (n <= have) { return q; }
    void * p = malloc(n);
    if (!p) { return nullptr; }
    memcpy(p, q, have);
    free(q);
    return p;
}
MT_EXP void * reallocarray(void * q, size_t a, size_t b) { size_t n; if (__builtin_mul_overflow(a, b, &n)) { return nullptr; } return realloc(q, n); }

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
            void * m = mmap(g_va + off, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
            if (m != MAP_FAILED) { g_chunks[g_n_chunks++] = { (char *) m, bytes }; r = m; }
        }
    }
    t_ph = false;
    pthread_mutex_unlock(&g_ph_mu);
    return r != MAP_FAILED ? r : mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);   // outside the range: a mapping of its own
}
// a chunk the pool gives back; false: the heap holds part of it (it stays mapped)
MT_EXP bool ggml_pheap_chunk_unmap_fork(void * p, size_t bytes) {
    char * c = (char *) p;
    if (!g_va || c < g_va || c >= g_va + g_va_size) { munmap(p, bytes); return true; }
    pthread_mutex_lock(&g_ph_mu);
    bool ok = c >= g_ph.lim;
    if (ok) {
        (void) mmap(c, r2m(bytes), PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0);   // the memory goes back, the range stays reserved
        for (int i = 0; i < g_n_chunks; ++i) { if (g_chunks[i].p == c) { g_chunks[i] = g_chunks[--g_n_chunks]; break; } }
        const size_t off = (size_t) (c - g_va);
        if (off + r2m(bytes) == g_va_top) { g_va_top = off; } else if (g_n_holes < 1024) { g_holes[g_n_holes++] = { off, r2m(bytes) }; }
    }
    pthread_mutex_unlock(&g_ph_mu);
    return ok;
}
MT_EXP void ggml_pheap_limit_fork(void * lim) { pthread_mutex_lock(&g_ph_mu); g_ph_limit = (char *) lim; pthread_mutex_unlock(&g_ph_mu); }
MT_EXP void * ggml_pheap_fence_fork(void) { pthread_mutex_lock(&g_ph_mu); void * f = g_fence; pthread_mutex_unlock(&g_ph_mu); return f; }
MT_EXP bool ggml_pheap_on_fork(void) { pthread_mutex_lock(&g_ph_mu); const bool on = ph_on(); pthread_mutex_unlock(&g_ph_mu); return on; }
MT_EXP void ggml_pheap_take_fn_fork(size_t (*take)(char * at, size_t want)) { pthread_mutex_lock(&g_ph_mu); g_ph_take = take; pthread_mutex_unlock(&g_ph_mu); }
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
    snprintf(line, sizeof line, "malloc-track: %.2f GiB live in allocations >= %zu bytes, %d call stacks; the largest:", tot / 1073741824.0, g_min);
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
MT_EXP void ggml_pheap_take_fn_fork(size_t (*)(char *, size_t)) {}
MT_EXP bool ggml_pheap_on_fork(void) { return false; }
MT_EXP void ggml_pheap_limit_fork(void *) {}
MT_EXP void * ggml_pheap_fence_fork(void) { return nullptr; }
MT_EXP void ggml_pheap_stats_fork(size_t * a, size_t * b, size_t * c, size_t * d) { *a = *b = *c = *d = 0; }
}
#endif
