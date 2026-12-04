// fork: the process's malloc goes through here (user 2026-12-05: "redir malloc to our func so we catch all allocs that we didnt redir to pool yet").
// libggml-base defines malloc & co., so the dynamic linker binds every caller in the process to these, and they forward to glibc's __libc_* entry points.
// LLAMA_MALLOC_TRACK=1: every live allocation of at least 1 MiB (LLAMA_MALLOC_TRACK_MIN bytes) is kept with its call stack; ggml_malloc_track_report_fork() names
// the callers by bytes still held. Off: one flag test per call. Linux/glibc only; elsewhere nothing is replaced.
#include <cstddef>   // defines __GLIBC__ for the test below
#if defined(__linux__) && defined(__GLIBC__)
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <execinfo.h>
#include <malloc.h>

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
thread_local bool    t_in = false;       // inside the hook (backtrace may allocate)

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

#define MT_EXP __attribute__((visibility("default")))   // ggml builds with hidden visibility: a hidden malloc interposes nothing
extern "C" {
MT_EXP void * malloc(size_t n) { void * p = __libc_malloc(n); mt_add(p, n); return p; }
MT_EXP void   free(void * p) { mt_del(p); __libc_free(p); }
MT_EXP void * calloc(size_t a, size_t b) { void * p = __libc_calloc(a, b); mt_add(p, a * b); return p; }
MT_EXP void * realloc(void * q, size_t n) { mt_del(q); void * p = __libc_realloc(q, n); mt_add(p, n); return p; }
MT_EXP void * memalign(size_t al, size_t n) { void * p = __libc_memalign(al, n); mt_add(p, n); return p; }
MT_EXP void * aligned_alloc(size_t al, size_t n) { return memalign(al, n); }
MT_EXP int    posix_memalign(void ** out, size_t al, size_t n) { void * p = __libc_memalign(al, n); if (!p) { return 12; } mt_add(p, n); *out = p; return 0; }
MT_EXP void * valloc(size_t n) { return memalign(4096, n); }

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
extern "C" __attribute__((visibility("default"))) void ggml_malloc_track_report_fork(void (*)(const char *)) {}
#endif
