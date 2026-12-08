// fork: the ledger of memory taken outside the RAM pool after its fill (user 2026-12-07: "spot allocs outside so we can catch and prevent or redir",
// "glibc all alloc free funcs hooks to capture and identify all callers"; bug-log 30: Kimi K3.1's layer-major carried rows, 6.98 GiB in 8 vector
// resizes, were served by glibc beside the pool and RAM fell under the floor with nothing to name them).
// ggml-malloc-track-fork.cpp feeds it from every malloc the pool heap could not serve and every anonymous mmap; each caller (call stack) is a site with
// its live bytes, its peak and why the pool heap did not take it. Fixed arrays only: it runs inside malloc. Not thread-safe by itself: the caller locks.
// Pure logic: tests/test-outside-fork.cpp.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace outside {
constexpr int D = 10;            // frames kept per site
constexpr int NSITE = 512;       // callers
constexpr size_t NPTR = 8192;    // live allocations (open addressing, a power of two)

// why the pool heap did not serve it (ph_grow's stop, the pool's take)
enum why : int { W_NONE = 0, W_NESTED, W_OFF, W_ROOM, W_LOCK, W_INUSE, W_HEAPBLK, W_ALIGN, W_FRESH, W_END, W_NOTAKE, W_OLD, W_MMAP, W_SHM, W_DRIVER, W_N };
inline const char * why_name(int w) {
    static const char * n[W_N] = { "unknown", "an allocation inside the heap's own code", "the pool heap is off", "past the room the pool left unpinned",
                                   "the pool's lock was busy", "a block a graph reads", "the next block is the heap's already", "not at a block start",
                                   "no fresh pages", "the end of the pool's range", "no pool to take from yet", "an older glibc block grew", "an anonymous mmap",
                                   "a shared memory mapping (tmpfs, memfd)", "pinned by the GPU driver" };
    return w >= 0 && w < W_N ? n[w] : n[0];
}

struct site {
    void * st[D]; int d = 0;
    size_t live_b = 0, live_n = 0, peak_b = 0, req_peak_b = 0, all_n = 0, all_b = 0;
    size_t lent_live_b = 0;          // live bytes of it the pool gave first
    size_t by_why[W_N] = {};
};
// p == (void *) 1: a tombstone. [p, e): the span it was given (a mapping's, whose parts may be unmapped one by one); n: its bytes still mapped
struct ptr { void * p = nullptr; uintptr_t e = 0; size_t n = 0; int s = -1; bool lent = false; int8_t w = 0; };   // w: why the pool heap did not serve it
struct ledger {
    site sites[NSITE]; int n_sites = 0;
    ptr ptrs[NPTR];
    size_t live_b = 0, live_n = 0, peak_b = 0, req_peak_b = 0, all_n = 0, all_b = 0, lost_n = 0, lost_b = 0;
    size_t lent_live_b = 0;          // live bytes the pool gave for them first (ggml_pheap_lent_fork): inside its account
    size_t by_why[W_N] = {};
};

inline size_t h_of(const void * p) { return (size_t) (((uintptr_t) p >> 4) * 0x9E3779B97F4A7C15ull >> 40) & (NPTR - 1); }

// one allocation: its site (found or added) and its pointer. lent: the pool gave its bytes before it (not outside the account).
// Returns the site, -1 when the tables are full (counted in lost_*); *fresh: the site is new (the caller names it once, at once).
inline int add(ledger & L, void * p, size_t n, void * const * st, int d, int w, bool lent, bool * fresh) {
    if (fresh) { *fresh = false; }
    if (!p || p == (void *) 1) { return -1; }
    if (d > D) { d = D; }
    if (d < 0) { d = 0; }
    int s = -1;
    for (int i = 0; i < L.n_sites; ++i) { if (L.sites[i].d == d && memcmp(L.sites[i].st, st, sizeof(void *) * (size_t) d) == 0) { s = i; break; } }
    if (s < 0) {
        if (L.n_sites == NSITE) { L.lost_n++; L.lost_b += n; return -1; }
        s = L.n_sites++;
        site & x = L.sites[s];
        x = site{};
        memcpy(x.st, st, sizeof(void *) * (size_t) d); x.d = d;
        if (fresh) { *fresh = true; }
    }
    size_t i = h_of(p), k = 0, tomb = SIZE_MAX;
    for (; k < NPTR; ++k, i = (i + 1) & (NPTR - 1)) {
        if (L.ptrs[i].p == p) { break; }   // a stale entry (its free was not seen): replaced
        if (L.ptrs[i].p == (void *) 1) { if (tomb == SIZE_MAX) { tomb = i; } continue; }
        if (L.ptrs[i].p == nullptr) { break; }
    }
    if (k == NPTR && tomb == SIZE_MAX) { L.lost_n++; L.lost_b += n; return s; }
    if (L.ptrs[i].p == p) {   // the old record goes first
        ptr & o = L.ptrs[i];
        if (o.s >= 0) { site & y = L.sites[o.s]; y.live_b -= o.n; y.live_n--; if (o.lent) { y.lent_live_b -= o.n; } }
        L.live_b -= o.n; L.live_n--;
        if (o.lent) { L.lent_live_b -= o.n; }
    } else if (tomb != SIZE_MAX) { i = tomb; }
    L.ptrs[i] = ptr{ p, (uintptr_t) p + n, n, s, lent, (int8_t) (w >= 0 && w < W_N ? w : 0) };
    site & x = L.sites[s];
    x.live_b += n; x.live_n++; x.all_n++; x.all_b += n; x.by_why[w >= 0 && w < W_N ? w : 0]++;
    if (lent) { x.lent_live_b += n; L.lent_live_b += n; }
    if (x.live_b > x.peak_b) { x.peak_b = x.live_b; }
    if (x.live_b > x.req_peak_b) { x.req_peak_b = x.live_b; }
    L.live_b += n; L.live_n++; L.all_n++; L.all_b += n; L.by_why[w >= 0 && w < W_N ? w : 0]++;
    if (L.live_b > L.peak_b) { L.peak_b = L.live_b; }
    if (L.live_b > L.req_peak_b) { L.req_peak_b = L.live_b; }
    return s;
}
// a pointer it holds goes; false: not one of them
inline bool del(ledger & L, void * p, size_t * n_out = nullptr) {
    if (!p || L.live_n == 0) { return false; }
    for (size_t i = h_of(p), k = 0; k < NPTR; ++k, i = (i + 1) & (NPTR - 1)) {
        ptr & o = L.ptrs[i];
        if (o.p == nullptr) { return false; }
        if (o.p != p) { continue; }
        if (o.s >= 0) { site & y = L.sites[o.s]; y.live_b -= o.n; y.live_n--; if (o.lent) { y.lent_live_b -= o.n; } }
        L.live_b -= o.n; L.live_n--;
        if (o.lent) { L.lent_live_b -= o.n; }
        if (n_out) { *n_out = o.n; }
        o = ptr{}; o.p = (void *) 1;
        return true;
    }
    return false;
}
// munmap of [a, a + n): every mapping loses the bytes of its span inside the range (a head or tail trim, a hole, the whole), and goes when none are left.
// A range unmapped twice (the kernel allows it) can take a mapping's bytes twice: the count stops at zero. Returns the bytes taken.
inline size_t unmap(ledger & L, void * a, size_t n) {
    if (!a || n == 0 || L.live_n == 0) { return 0; }
    const uintptr_t lo = (uintptr_t) a, hi = lo + n;
    size_t got = 0;
    for (size_t i = 0; i < NPTR && L.live_n > 0; ++i) {
        ptr & o = L.ptrs[i];
        if (o.p == nullptr || o.p == (void *) 1) { continue; }
        const uintptr_t q = (uintptr_t) o.p, b = q > lo ? q : lo, c = o.e < hi ? o.e : hi;
        if (c <= b) { continue; }
        const size_t k = (size_t) (c - b) < o.n ? (size_t) (c - b) : o.n;
        if (o.s >= 0) { site & y = L.sites[o.s]; y.live_b -= k; if (o.lent) { y.lent_live_b -= k; } if (o.n == k) { y.live_n--; } }
        L.live_b -= k;
        if (o.lent) { L.lent_live_b -= k; }
        got += k;
        o.n -= k;
        if (o.n == 0) { L.live_n--; o = ptr{}; o.p = (void *) 1; }
    }
    return got;
}
// the live bytes outside the pool's account (not lent)
inline size_t outside_live(const ledger & L) { return L.live_b - L.lent_live_b; }
// a vendor runtime library (the GPU driver, its runtime and BLAS): by file name
inline bool vendor_lib(const char * lib) {
    static const char * const vendor[] = { "libcuda.so", "libcudart.so", "libcublas", "libnvrtc", "libnvJitLink", "libnvidia-", "libamdhip64", "libhsa-runtime",
                                           "librocblas", "libhipblas", "libamd_comgr", "libvulkan", nullptr };
    if (!lib) { return false; }
    for (int k = 0; vendor[k]; ++k) { if (strncmp(lib, vendor[k], strlen(vendor[k])) == 0) { return true; } }
    return false;
}
// a pinned-memory call: memory our code asked the driver for (it asks the pool itself, or it is a bug)
inline bool pin_call(const char * sym) {
    static const char * const pin[] = { "cuMemHostAlloc", "cuMemAllocHost", "cuMemHostRegister", "cudaHostAlloc", "cudaMallocHost", "cudaHostRegister",
                                        "hipHostMalloc", "hipHostRegister", "hipMallocHost", nullptr };
    if (!sym) { return false; }
    for (int k = 0; pin[k]; ++k) { if (strncmp(sym, pin[k], strlen(pin[k])) == 0) { return true; } }
    return false;
}
// a site the GPU driver made for itself while serving a call (lazily loaded kernel modules, the BLAS library's tables, its own pinned staging for a copy from
// pageable memory): its first kept frame lies in a vendor library, and the call our code made into it (the last vendor frame before the first of ours) is
// not a pinned-memory call; a pinned allocation is our request. Frames inside the driver may carry a pin symbol's name (dladdr names the nearest export:
// "cuMemHostAlloc+0x20" inside a pageable copy's staging, t26): only the entry counts. All frames the driver's: any pin name makes it ours (no entry seen).
// An unknown frame past the driver's is not taken for ours. lib: each frame's library file name (nullptr: unknown), sym: its symbol (nullptr: none)
inline bool driver_site(const char * const * lib, const char * const * sym, int d) {
    if (d <= 0 || !vendor_lib(lib[0])) { return false; }
    int f = 0;
    while (f < d && vendor_lib(lib[f])) { ++f; }
    if (f == d) { for (int k = 0; k < d; ++k) { if (pin_call(sym[k])) { return false; } } return true; }
    return lib[f] != nullptr && !pin_call(sym[f - 1]);
}
// the frames a site keeps out of a deep stack (d frames): from the start, unless the first D are all in vendor libraries (the driver's mapping inside
// cuMemHostAlloc names only libcuda in 10 frames, t26): then from the last vendor frame before the first of ours, so the entry point and our caller show.
// vendor[f]: frame f lies in a vendor library. Returns the first frame kept
inline int keep_from(const bool * vendor, int d, int D) {
    int f = 0;
    while (f < d && vendor[f]) { ++f; }
    if (f < D || f >= d) { return 0; }   // one of ours within the first D, or none at all: as captured
    return f - 1;
}
// a site's live allocations not lent yet become lent: the pool gave their bytes after the fact (the GPU driver's own memory, settled at a request's end by
// ggml_pheap_outside_settle_driver_fork); later frees and unmaps take them from the lent bytes as for any lent one. Returns the bytes settled
inline size_t settle(ledger & L, int s) {
    if (s < 0 || s >= L.n_sites) { return 0; }
    size_t got = 0;
    for (size_t i = 0; i < NPTR; ++i) {
        ptr & o = L.ptrs[i];
        if (o.p == nullptr || o.p == (void *) 1 || o.s != s || o.lent) { continue; }
        o.lent = true; got += o.n;
    }
    L.sites[s].lent_live_b += got; L.lent_live_b += got;
    return got;
}
// the live allocations not lent yet that the pool heap refused for reason w become lent (bug-log 40, t30: the pool's lock was busy while the fill pinned,
// ggml_backend_sched_new's 4 MiB went to glibc and failed every request's check). Only that reason: an allocation refused for any other stays outside.
// Returns the bytes settled
inline size_t settle_why(ledger & L, int w) {
    size_t got = 0;
    for (size_t i = 0; i < NPTR; ++i) {
        ptr & o = L.ptrs[i];
        if (o.p == nullptr || o.p == (void *) 1 || o.lent || o.w != w) { continue; }
        o.lent = true; got += o.n;
        if (o.s >= 0) { L.sites[o.s].lent_live_b += o.n; }
    }
    L.lent_live_b += got;
    return got;
}
// a request's peaks start again (the report at its end)
inline void new_request(ledger & L) { L.req_peak_b = L.live_b; for (int i = 0; i < L.n_sites; ++i) { L.sites[i].req_peak_b = L.sites[i].live_b; } }
// the site with the most live bytes outside the account, then the highest peak this request; -1: none
inline int top_site(const ledger & L, const bool * skip = nullptr) {
    int b = -1;
    for (int i = 0; i < L.n_sites; ++i) {
        if (skip && skip[i]) { continue; }
        const site & x = L.sites[i];
        if (x.req_peak_b == 0 && x.live_b == 0) { continue; }
        if (b < 0 || x.live_b - x.lent_live_b > L.sites[b].live_b - L.sites[b].lent_live_b ||
            (x.live_b - x.lent_live_b == L.sites[b].live_b - L.sites[b].lent_live_b && x.req_peak_b > L.sites[b].req_peak_b)) { b = i; }
    }
    return b;
}
}
