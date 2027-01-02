#include "ggml-fork-api.h"   // fork: GGML_FORK_API
// Note: porting this file to C++ is a work in progress

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

#if defined(__linux__)
#include <dlfcn.h>
#include <unistd.h>
#endif

#include "ggml-evlog-fork.h"
#include "ggml-alloc-fork.h"   // fork API
#include "ggml-backend-fork.h"   // fork API
#include "ggml-sim-fork.h"
#include "ggml-backend.h"
#include "ggml-splithead-fork.h"   // fork: split identity independent of a reorder
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-rampool-fork.h"
#include "ggml-sched-fork.h"
#include "ggml-sched-reset-fork.h"
#include "ggml-bell-fork.h"
#include "ggml-span-fork.h"
#include "ggml-fence-ledger-fork.h"
#include "ggml-dense-ring-fork.h"
#include "ggml-hazard-fork.h"
#include "ggml-order-check-fork.h"
#include "ggml-impl.h"
#include "ggml-op-slots-fork.h"   // the fork's MUL_MAT_ID src slots
#include "ggml-rotpair-fork.h"     // the rotation pair check of every computed graph

#include <assert.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cmath>
#include <map>
#include <set>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <thread>
#include <vector>
#include <string>

#ifdef __APPLE__
#include <sys/types.h>
#include <sys/sysctl.h>
#endif
#if defined(__linux__) && defined(__GLIBC__)
#include <execinfo.h>   // vram_guard_check: the allocating caller
#endif


// backend buffer type

const char * ggml_backend_buft_name(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_name(buft);
}

// fork: --moe sim-vram=MB (GGML_SIM_VRAM_MB, test runs on a smaller card): every GPU reports MB MiB free from its first reading after the option is set
// (common_hog takes it before any size is read) and less as memory is used, and a buffer past that fails as on the small card. Nothing is held.
// shortcut: cuBLAS workspaces and CUDA graphs are not refused past it, only buffers and the
// CUDA memory pool (ggml-cuda.cu); upgrade if a sim row's real VRAM (runs.db vram_mib) goes past the simulated card.
// GGML_SIM_SHARED (ggml-sim-fork.h): this process's own VRAM on the card, from NVML (Linux, NVIDIA); SIZE_MAX when unknown (the plain sim then)
static size_t ggml_backend_sim_own_vram(ggml_backend_dev_t dev) {
#if defined(__linux__)
    typedef int (*init_t)(void);
    typedef int (*by_bus_t)(const char *, void **);
    struct proc_t { unsigned int pid; unsigned long long used; unsigned int gi, ci; };
    typedef int (*procs_t)(void *, unsigned int *, proc_t *);
    static by_bus_t by_bus = nullptr;
    static procs_t  procs  = nullptr;
    static bool     tried  = false;
    if (!tried) {
        tried = true;
        // the system copy second: LD_LIBRARY_PATH may name another driver's userspace (the two-card machine PERF_LD_EXTRA: 595 beside the 580 kernel, nvmlInit 18 = version mismatch)
        const char * derr = nullptr;
        void * h = nullptr;
        int ir = -1;
        for (const char * name : { "libnvidia-ml.so.1", "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1" }) {
            h = dlopen(name, RTLD_NOW | RTLD_LOCAL);
            if (!h) { derr = dlerror(); continue; }
            init_t init = (init_t) dlsym(h, "nvmlInit_v2");
            ir = init ? init() : -1;
            if (ir == 0) { break; }
        }
        if (ir == 0) {
            by_bus = (by_bus_t) dlsym(h, "nvmlDeviceGetHandleByPciBusId_v2");
            procs  = (procs_t)  dlsym(h, "nvmlDeviceGetComputeRunningProcesses_v3");
        }
        if (!by_bus || !procs) {
            GGML_LOG_WARN("%s: GGML_SIM_SHARED: no NVML per-process memory (%s, init %d), the plain sim-vram (siblings' VRAM counts)\n", __func__, derr ? derr : "loaded", ir);
        }
    }
    ggml_backend_dev_props props = {};
    dev->iface.get_props(dev, &props);
    void * nd = nullptr;
    if (!by_bus || !procs || !props.device_id || by_bus(props.device_id, &nd) != 0) {
        return SIZE_MAX;
    }
    proc_t p[128];
    unsigned int n = 128;
    if (procs(nd, &n, p) != 0) {
        return SIZE_MAX;
    }
    const unsigned int me = (unsigned int) getpid();
    for (unsigned int i = 0; i < n; i++) {
        if (p[i].pid == me) { return (size_t) p[i].used; }
    }
    return 0;   // no context on the card yet
#else
    (void) dev;
    return SIZE_MAX;
#endif
}

// "8000": every card, "8000,16000": card 0 and card 1, the last one for those behind it
GGML_FORK_API double ggml_sim_vram_mb_fork(ggml_backend_dev_t dev) {
    const char * e = getenv("GGML_SIM_VRAM_MB");
    if (!e) { return 0.0; }
    const std::string name = dev->iface.get_name(dev);
    const size_t digits = name.find_last_not_of("0123456789") + 1;
    for (int i = digits < name.size() ? atoi(name.c_str() + digits) : 0; i > 0 && strchr(e, ','); i--) { e = strchr(e, ',') + 1; }
    return atof(e);
}

static size_t ggml_backend_sim_vram_off(ggml_backend_dev_t dev, size_t free_now) {
    const char * e = getenv("GGML_SIM_VRAM_MB");
    if (!e || (dev->iface.get_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU && dev->iface.get_type(dev) != GGML_BACKEND_DEVICE_TYPE_IGPU)) {
        return 0;
    }
    static std::mutex mtx;
    static std::map<ggml_backend_dev_t, size_t> off;
    static std::map<ggml_backend_dev_t, size_t> own0;   // GGML_SIM_SHARED: this process's VRAM at the first reading
    std::lock_guard<std::mutex> lock(mtx);
    if (ggml_sim_shared_fork()) {
        const size_t own = ggml_backend_sim_own_vram(dev);
        if (own != SIZE_MAX) {
            const size_t keep = (size_t) (ggml_sim_vram_mb_fork(dev) * 1048576.0);
            auto o = own0.find(dev);
            if (o == own0.end()) { o = own0.emplace(dev, own).first; }
            return free_now - ggml_sim_shared_free_fork(keep, o->second, own, free_now);
        }
    }
    auto it = off.find(dev);
    if (it == off.end()) {
        const size_t keep = (size_t) (ggml_sim_vram_mb_fork(dev) * 1048576.0);
        it = off.emplace(dev, free_now > keep ? free_now - keep : 0).first;
    }
    return it->second;
}

// fork: VRAM guard. The MoE cache arms it once its block pool holds the
// cards' VRAM (ggml_backend_vram_guard_fork): every later device buffer is named with its size, the first ones with their backtrace (mode 1), or aborts (mode 2).
// The pool's own buffers are allocated before it is armed; host buffers (pinned or not) are not VRAM.
static std::atomic<int>      g_vram_guard{0};
static std::atomic<uint64_t> g_vram_out_n{0}, g_vram_out_b{0};
GGML_FORK_API void * ggml_lazy_alloc_fork(size_t n);   // committed on first touch (defined before ggml_backend_sched_free)
GGML_FORK_API void   ggml_lazy_free_fork(void * p);
GGML_FORK_API void ggml_backend_vram_guard_fork(int mode) { g_vram_guard.store(mode); }
GGML_FORK_API int  ggml_backend_vram_guard_mode_fork(void) { return g_vram_guard.load(); }   // >0: the pool owns the cards, a device buffer outside it is a bug
GGML_FORK_API void ggml_backend_vram_guard_stats_fork(uint64_t * n, uint64_t * bytes) { *n = g_vram_out_n.load(); *bytes = g_vram_out_b.load(); }

static void vram_guard_report(int mode, const char * what, size_t size) {
    const uint64_t n = ++g_vram_out_n;
    g_vram_out_b += size;
    if (n <= 64 || (n & (n - 1)) == 0 || mode >= 2) {   // a buffer allocated per call would flood the log: the first 64, then powers of two
        GGML_LOG_ERROR("%s: VRAM outside the block pool: %s %.2f MiB (allocation %llu, %.1f MiB so far; the pool owns this card: move it into the pool)\n", __func__,
                what, size / 1048576.0, (unsigned long long) n, g_vram_out_b.load() / 1048576.0);
    }
    if (mode >= 2) {
        GGML_ABORT("VRAM outside the block pool (--moe vram-guard=2)");
    }
    if (n <= 16) {   // who allocated, in microseconds: ggml_print_backtrace attaches gdb, 0.35 s a call (6 s added to a K3 start)
#if defined(__linux__) && defined(__GLIBC__)
        void * tr[12];
        backtrace_symbols_fd(tr, backtrace(tr, 12), 2);
#endif
    }
}

static void vram_guard_check(ggml_backend_buffer_type_t buft, size_t size) {
    const int mode = g_vram_guard.load(std::memory_order_relaxed);
    if (mode <= 0 || ggml_backend_buft_is_host(buft)) {
        return;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    const enum ggml_backend_dev_type type = dev ? ggml_backend_dev_type(dev) : GGML_BACKEND_DEVICE_TYPE_CPU;
    if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
        return;
    }
    vram_guard_report(mode, ggml_backend_buft_name(buft), size);
}

// fork: the pool is open before the first weight is read.
// From then on a device buffer is a part of its card's pool, whoever asks: the loader, a KV, the scheduler's graphs, a draft, the joint device for each of
// its cards. The pool's owner (src/llama-moecache-fork.cpp, llama_pool_open_fork) sets the three calls; without them nothing here changes.
//   take: room in the pool of buft's card as a buffer: for a set of tensors (each gets its address) or, without tensors, for `size` bytes. NULL: that card has no open
//         pool, the set is not one the pool places, or no free run is that long (said there)
//   give: a part goes away: its blocks go back once the card has ended its work on them (as freeing device memory waits)
//   left: the longest free run of the card's pool, bytes: room for a buffer, so ggml_backend_dev_memory counts it as free
typedef ggml_backend_buffer_t (*ggml_pool_take_t)(ggml_backend_buffer_type_t buft, size_t size, struct ggml_tensor ** tensors, int n_tensors);
typedef void   (*ggml_pool_give_t)(ggml_backend_buffer_t buffer);
typedef size_t (*ggml_pool_left_t)(ggml_backend_dev_t dev);
static std::atomic<ggml_pool_take_t> g_pool_take{nullptr};
static std::atomic<ggml_pool_give_t> g_pool_give{nullptr};
static std::atomic<ggml_pool_left_t> g_pool_left{nullptr};
GGML_FORK_API void ggml_backend_pool_calls_fork(ggml_pool_take_t take, ggml_pool_give_t give, ggml_pool_left_t left) { g_pool_give.store(give); g_pool_left.store(left); g_pool_take.store(take); }
GGML_FORK_API size_t ggml_backend_pool_left_fork(ggml_backend_dev_t dev) { const ggml_pool_left_t f = g_pool_left.load(std::memory_order_relaxed); return f && dev ? f(dev) : 0; }

// a backend's own device memory that no buffer type allocates (Vulkan's temporaries, ggml_vk_preallocate_buffers): before the guard never saw them
GGML_FORK_API void ggml_backend_vram_guard_note_fork(const char * what, size_t size) {
    const int mode = g_vram_guard.load(std::memory_order_relaxed);
    if (mode > 0 && size > 0) {
        vram_guard_report(mode, what, size);
    }
}

// fork: GGML_SIM_COMMIT_MB (tests, Linux): Windows' commit limit on this box, so the 8 GB laptop's no-page-file failures reproduce on the two-card machine.
// Committed = the process's anonymous + shared RSS (pinned memory included) + every GPU's used VRAM (WDDM commits VRAM
// allocations too). SIZE_MAX: no limit set, or not Linux. shortcut: RSS counts touched pages only (Windows commits at allocation); the allocation check below adds
// the asked bytes, so a buffer is charged in full at its allocation.
GGML_FORK_API size_t ggml_sim_commit_left_fork(void) {
    static const size_t lim = [] { const char * e = getenv("GGML_SIM_COMMIT_MB"); return e ? (size_t) strtoull(e, nullptr, 10) << 20 : SIZE_MAX; }();
    if (lim == SIZE_MAX) { return SIZE_MAX; }
#if !defined(__linux__)
    return SIZE_MAX;   // Linux-only emulation; the device registry is in ggml.dll, not ggml-base (the 8 GB laptop r1f_w10 link: undefined ggml_backend_dev_count)
#else
    size_t used = 0;
    if (FILE * f = fopen("/proc/self/status", "r")) {
        char line[256]; size_t kb = 0;
        while (fgets(line, sizeof line, f)) {
            if (sscanf(line, "RssAnon: %zu kB", &kb) == 1 || sscanf(line, "RssShmem: %zu kB", &kb) == 1) { used += kb << 10; }
        }
        fclose(f);
    }
    // the VRAM this process took: free at the first reading less free now (total - free counted the real card past --moe sim-vram's: a 24 GiB 3090 at
    // sim-vram 8 GiB read 16 GiB used before any allocation, the pin got 0 of a 20 GiB commit, Inkling rel_q5i 12-05)
    static size_t base[64] = {};
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = 0; i < ggml_backend_dev_count() && i < 64; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU) { continue; }
        size_t fr = 0, tot = 0;
        ggml_backend_dev_memory(d, &fr, &tot);
        fr -= std::min(fr, ggml_backend_pool_left_fork(d));   // an open pool's free blocks are committed all the same
        if (base[i] == 0) { base[i] = fr; }
        used += base[i] > fr ? base[i] - fr : 0;
    }
    return lim > used ? lim - used : 0;
#endif
}

// fork: host memory refused (the commit limit, Windows or GGML_SIM_COMMIT_MB): the expert cache's RAM pool gives bytes back through this hook and the
// allocation is tried once more. The pool grows into all the commit it is allowed; every later host buffer then failed (Ergo 8g: the bell's
// host chains, 63 MiB, "no memory for the host chains"; the cstream snapshots, 0.2 MiB, an assert; the 8 GB laptop: an uncaught throw at the first decode)
static size_t (*g_host_room_hook)(size_t) = nullptr;
GGML_FORK_API void ggml_backend_host_room_hook_fork(size_t (*f)(size_t)) { g_host_room_hook = f; }
// fork: pinned host memory a backend takes outside any buffer (the CUDA cross-card staging blocks, ggml_cuda_xstage_copy) asks the RAM pool for its bytes first:
// a pin beside a pool sized to the RAM left drops the free RAM by the pin (Ergo two cards: 13 staging blocks, 10 GiB outside the pool, the RAM guard
// killed the run). The expert cache sets the hook (a shrink that keeps the blocks this graph and the one before read); 0 without a pool.
static size_t (*g_host_pin_hook)(size_t) = nullptr;
// fork: the server's stored prompts give RAM first, before any expert (server-slot-sched.cpp): asked for bytes, returns the bytes freed
static size_t (*g_host_prompts_hook)(size_t) = nullptr;
GGML_FORK_API void   ggml_backend_host_prompts_hook_fork(size_t (*f)(size_t)) { g_host_prompts_hook = f; }
GGML_FORK_API size_t ggml_backend_host_prompts_ask_fork(size_t bytes) { return g_host_prompts_hook != nullptr && bytes > 0 ? g_host_prompts_hook(bytes) : 0; }
GGML_FORK_API void   ggml_backend_host_pin_hook_fork(size_t (*f)(size_t)) { g_host_pin_hook = f; }
GGML_FORK_API size_t ggml_backend_host_pin_ask_fork(size_t bytes) { return g_host_pin_hook != nullptr && bytes > 0 ? g_host_pin_hook(bytes) : 0; }
// RAM available over the floor, for pins that size themselves (the CUDA cross-card staging, xstage-piece-fork.h); set by the RAM pool's owner
static size_t (*g_host_over_floor_hook)(void) = nullptr;
GGML_FORK_API void   ggml_backend_host_over_floor_hook_fork(size_t (*f)(void)) { g_host_over_floor_hook = f; }
// fork: cross-card staging counters (ggml-cuda's xstage copies; the backend is a module, the counters live here). Summed per request and printed by
// the expert cache at the request's end under its debug log letter h; trace: one line per copy that crossed in pieces (heavily changed
// hot paths perf monitored, talkative in dbg mode)
static std::atomic<uint64_t> g_xs_n{0}, g_xs_pieced{0}, g_xs_pieces{0}, g_xs_bytes{0}, g_xs_peer{0}, g_xs_us{0};
static std::atomic<int> g_xs_trace{0};
GGML_FORK_API void ggml_xstage_count_fork(size_t bytes, size_t pieces, uint64_t issue_us, int ok) {
    g_xs_n.fetch_add(1, std::memory_order_relaxed); g_xs_bytes.fetch_add(bytes, std::memory_order_relaxed); g_xs_us.fetch_add(issue_us, std::memory_order_relaxed);
    if (pieces > 1) { g_xs_pieced.fetch_add(1, std::memory_order_relaxed); g_xs_pieces.fetch_add(pieces, std::memory_order_relaxed); }
    if (!ok) { g_xs_peer.fetch_add(1, std::memory_order_relaxed); }
}
// out: copies, copies in pieces, pieces, bytes, copies that fell back to the peer copy, host issue microseconds; reset: zero them after the read
GGML_FORK_API void ggml_xstage_stats_fork(uint64_t out[6], int reset) {
    std::atomic<uint64_t> * v[6] = { &g_xs_n, &g_xs_pieced, &g_xs_pieces, &g_xs_bytes, &g_xs_peer, &g_xs_us };
    for (int i = 0; i < 6; ++i) { out[i] = reset ? v[i]->exchange(0) : v[i]->load(); }
}
GGML_FORK_API void ggml_xstage_trace_set_fork(int on) { g_xs_trace.store(on, std::memory_order_relaxed); }
GGML_FORK_API int  ggml_xstage_trace_fork(void) { return g_xs_trace.load(std::memory_order_relaxed); }
GGML_FORK_API size_t ggml_backend_host_over_floor_fork(void) { return g_host_over_floor_hook != nullptr ? g_host_over_floor_hook() : SIZE_MAX; }
static ggml_backend_buffer_t buft_alloc_once(ggml_backend_buffer_type_t buft, size_t size);
GGML_FORK_API void ggml_pheap_lent_fork(bool on);   // ggml-malloc-track-fork.cpp: this thread's next allocations were asked of the RAM pool first
GGML_FORK_API bool ggml_pheap_lent_is_fork(void);
GGML_FORK_API size_t ggml_rampool_block_min_fork(void);   // ggml-rampool-fork.cpp

// fork: the RAM pool's ask for host memory of `size` bytes (the door below, and host memory taken outside a buffer: the server's saved prompt states): the pool
// gives the part the RAM over the floor does not cover, and this thread's next allocations are marked as asked (inside the pool's account). true: marked, the
// caller clears the mark (ggml_pheap_lent_fork(false)) after its allocation. false: nothing to ask (no pool yet, a small size, or the caller asked already)
// any_size: the caller's memory is mapped by a driver in units of its own (cudaHostAlloc: a mapping of 2 MiB for a record of 40 bytes), and the outside ledger
// counts the mapping, not the bytes asked: marked whatever the size. *gave: the bytes the pool gave for it (0: the RAM over the floor covered it)
static bool host_ask(size_t size, bool any_size, size_t * gave) {
    if (gave) { *gave = 0; }
    if (g_host_pin_hook == nullptr || ggml_pheap_lent_is_fork()) { return false; }   // the mark first: the pool's own chunks are allocated under its lock
    const size_t m = ggml_rampool_block_min_fork();
    if (m == 0 || (size < m && !any_size)) { return false; }
    const size_t over = ggml_backend_host_over_floor_fork();
    // shortcut: stored prompts go before the pool's idle blocks too; when a pool with many idle blocks is seen to cost prompts: ask for those blocks first
    const size_t less = size > over ? ggml_backend_host_prompts_ask_fork(size - over) : 0;
    const size_t got = size > over && less < size - over ? g_host_pin_hook(size - over - less) : 0;
    if (gave) { *gave = got; }
    ggml_pheap_lent_fork(true);
    return true;
}
GGML_FORK_API bool ggml_backend_host_ask_fork(size_t size) { return host_ask(size, false, nullptr); }
// fork: the same door for pinned memory a backend's driver maps outside any buffer (a bell's mapped memory, a request slot, a cross-card staging block;
// bug-log 40: 14 bells were 14 mappings of 2 MiB outside the account). The ask stays the caller's bytes: what the driver maps beyond them shows in the
// available RAM the pool's resize reads at the request's end
GGML_FORK_API bool ggml_backend_host_ask_pinned_fork(size_t size, size_t * gave) { return host_ask(size, true, gave); }

ggml_backend_buffer_t ggml_backend_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    GGML_ASSERT(buft);
    if (size > 0) {
        const ggml_pool_take_t take = g_pool_take.load(std::memory_order_relaxed);
        if (ggml_backend_buffer_t part = take ? take(buft, size, NULL, 0) : NULL) { return part; }   // fork: a part of the card's open pool
        vram_guard_check(buft, size);
    }
    if (size == 0) {
        // return a dummy buffer for zero-sized allocations
        return ggml_backend_buffer_init(buft, {}, NULL, 0);
    }
    // fork: every host buffer asks the RAM pool first, here, for the part the RAM over the floor does not cover, and is marked as asked for the outside
    // ledger (ggml-outside-fork.h). One rule for every caller (bug-log 30 class pool-owner: the scheduler regrew a 3 GiB pinned compute buffer inside a
    // Kimi K3.1 32k layer-major call while only the first one was asked; the state rows and the carried rows each had an ask of their own). A caller that
    // asked already (the mark is on: the state rows, the RAM pool's own chunks) is passed by, so nothing is asked twice
    const bool host = ggml_backend_buft_is_host(buft) && !strstr(ggml_backend_buft_name(buft), "NoAccess");
    // only from the pool's fill on and from its smallest block up (0 before the fill): what the outside ledger keeps, so small buffers skip the RAM reading.
    // The mark first: the pool's own chunks (mark on) are allocated under its lock
    const bool ask = host && ggml_backend_host_ask_fork(size);
    ggml_backend_buffer_t b = buft_alloc_once(buft, size);
    static thread_local bool in_hook = false;
    if (!b && g_host_room_hook && !in_hook && host) {
        in_hook = true;
        const size_t got = g_host_room_hook(size + ((size_t) 64 << 20));
        in_hook = false;
        if (got > 0) {
            GGML_LOG_WARN("%s: %s refused %.1f MiB: the RAM pool gave back %.1f MiB, trying again\n", __func__, ggml_backend_buft_name(buft), size / 1048576.0, got / 1048576.0);
            b = buft_alloc_once(buft, size);
        }
    }
    if (ask) { ggml_pheap_lent_fork(false); }
    return b;
}

static ggml_backend_buffer_t buft_alloc_once(ggml_backend_buffer_type_t buft, size_t size) {
    if (const size_t left = ggml_sim_commit_left_fork(); size > left && !strstr(ggml_backend_buft_name(buft), "NoAccess")) {   // GGML_SIM_COMMIT_MB: refused as Windows refuses past its commit limit (a no-access range is reserved address space, no commit)
        GGML_LOG_WARN("%s: sim-commit: %s refuses %.1f MiB, %.1f MiB of commit left\n", __func__, ggml_backend_buft_name(buft), size / 1048576.0, left / 1048576.0);
        return NULL;
    }
    if (getenv("GGML_SIM_VRAM_MB") && !ggml_backend_buft_is_host(buft)) {   // --moe sim-vram: the simulated card has no room for it
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        const enum ggml_backend_dev_type type = dev ? ggml_backend_dev_type(dev) : GGML_BACKEND_DEVICE_TYPE_CPU;
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(dev, &free, &total);
            free -= std::min(free, ggml_backend_pool_left_fork(dev));   // the open pool's free blocks are no room for a buffer beside it
            if (size > free) {
                GGML_LOG_WARN("%s: sim-vram: %s refuses %.1f MiB, %.1f MiB free on the simulated card\n", __func__, ggml_backend_dev_name(dev), size / 1048576.0, free / 1048576.0);
                return NULL;
            }
        }
    }
    return buft->iface.alloc_buffer(buft, size);
}

// shared planning logic for allocating a list of tensors into one or more buffers of the given type
struct ggml_backend_buft_alloc_buffer_n_plan_item {
    size_t size;  // total bytes for this buffer
    int    first; // first tensor index (inclusive)
    int    last;  // last tensor index (exclusive)
};

using ggml_backend_buft_alloc_buffer_n_plan_t = std::vector<ggml_backend_buft_alloc_buffer_n_plan_item>;

// fork: phase layout. The loader reads host weights with O_DIRECT straight into their buffer (one DMA from the SSD, no page cache copy); O_DIRECT needs the
// buffer address and the file offset on the same 4096-byte grid, so a host tensor is placed at (page boundary + its file offset mod 4096). The gap in front
// of a tensor is at least its phase: the head block of its read lands there. Set per allocation by llama-model.cpp; SIZE_MAX from the function = no phase.
typedef size_t (*ggml_backend_alloc_phase_fn_t)(const struct ggml_tensor * t, void * user_data);
static ggml_backend_alloc_phase_fn_t g_alloc_phase_fn = NULL;
static void *                        g_alloc_phase_ud = NULL;
extern "C" {
    GGML_API void ggml_backend_set_alloc_phase_fn_fork(ggml_backend_alloc_phase_fn_t fn, void * user_data);
}
void ggml_backend_set_alloc_phase_fn_fork(ggml_backend_alloc_phase_fn_t fn, void * user_data) {
    g_alloc_phase_fn = fn;
    g_alloc_phase_ud = user_data;
}
// the offset a tensor starts at when `cur` bytes of the buffer are used: cur, or the next 4096 boundary plus the tensor's phase
static bool ggml_backend_alloc_phase_on(ggml_backend_buffer_type_t buft) { return g_alloc_phase_fn != NULL && ggml_backend_buft_is_host(buft); }
static size_t ggml_backend_alloc_phase_start(ggml_backend_buffer_type_t buft, const struct ggml_tensor * t, size_t cur) {
    if (!ggml_backend_alloc_phase_on(buft)) { return cur; }
    const size_t ph = g_alloc_phase_fn(t, g_alloc_phase_ud);
    if (ph == SIZE_MAX) { return cur; }
    return GGML_PAD(cur, 4096) + ph;
}

static ggml_backend_buft_alloc_buffer_n_plan_t ggml_backend_buft_alloc_buffer_n_plan(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    ggml_backend_buft_alloc_buffer_n_plan_t plan;

    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    const size_t max_size  = ggml_backend_buft_get_max_size(buft);

    size_t cur_buf_size = 0;
    int    first        = 0;
    const size_t tail_pad = ggml_backend_alloc_phase_on(buft) ? 4096 : 1;   // fork: the last tensor's O_DIRECT read ends on the next 4096 boundary: the buffer owns that tail

    for (int i = 0; i < n_tensors; i++) {
        size_t this_size = 0;
        struct ggml_tensor * t = tensors[i];
        if (t->data == NULL && t->view_src == NULL) {
            this_size = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), alignment);
            this_size += ggml_backend_alloc_phase_start(buft, t, cur_buf_size) - cur_buf_size;   // fork: the gap in front (phase layout)
        }

        // flush the current buffer if adding this tensor would exceed max_size
        if (this_size > 0 && cur_buf_size > 0 && (cur_buf_size + this_size) > max_size) {
            plan.push_back({ GGML_PAD(cur_buf_size, tail_pad), first, i });
            cur_buf_size = this_size;
            first        = i;
        } else {
            cur_buf_size += this_size;
        }
    }

    if (cur_buf_size > 0) {
        plan.push_back({ GGML_PAD(cur_buf_size, tail_pad), first, n_tensors });
    }

    return plan;
}

// default implementation of alloc_buffer_n
// allocates tensors from a list into one or more buffers of the given type
static ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_n_default(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_buft_alloc_buffer_n_plan_t plan = ggml_backend_buft_alloc_buffer_n_plan(buft, tensors, n_tensors);

    std::vector<ggml_backend_buffer_t> buffers;
    buffers.reserve(plan.size());

    for (const ggml_backend_buft_alloc_buffer_n_plan_item & item : plan) {
        ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, item.size);
        if (buffer == NULL) {
            GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(buft), item.size);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            return NULL;
        }

        struct ggml_tallocr tallocr = ggml_tallocr_new(buffer);

        // allocate tensors in the current buffer
        struct ggml_tensor * t_failed = NULL;
        for (int j = item.first; j < item.last; j++) {
            struct ggml_tensor * t = tensors[j];
            if (t->data == NULL) {
                if (t->view_src == NULL) {
                    tallocr.offset = ggml_backend_alloc_phase_start(buft, t, tallocr.offset);   // fork: phase layout (the plan counted this gap)
                    if (ggml_tallocr_alloc(&tallocr, t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                } else if (t->buffer == NULL) {
                    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                }
            } else {
                if (t->view_src != NULL && t->buffer == NULL) {
                    // view of a pre-allocated tensor
                    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                }
            }
        }
        if (t_failed != NULL) {
            GGML_LOG_ERROR("%s: failed to initialize tensor %s\n", __func__, t_failed->name);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            ggml_backend_buffer_free(buffer);
            return NULL;
        }

        buffers.push_back(buffer);
    }

    if (buffers.empty()) {
        return NULL;
    }

    if (buffers.size() == 1) {
        return buffers[0];
    }

    return ggml_backend_multi_buffer_alloc_buffer(buffers.data(), buffers.size());
}

// default implementation of get_alloc_size_n
// returns the total size that alloc_buffer_n_default would allocate for the given tensors
static size_t ggml_backend_buft_get_alloc_size_n_default(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_buft_alloc_buffer_n_plan_t plan = ggml_backend_buft_alloc_buffer_n_plan(buft, tensors, n_tensors);

    size_t total = 0;
    for (const ggml_backend_buft_alloc_buffer_n_plan_item & item : plan) {
        total += item.size;
    }
    return total;
}

ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_n(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    GGML_ASSERT(buft);
    if (buft->iface.alloc_buffer_n) {   // the joint device: it asks here again for each of its cards
        return buft->iface.alloc_buffer_n(buft, tensors, n_tensors);
    }
    const ggml_pool_take_t take = g_pool_take.load(std::memory_order_relaxed);
    if (ggml_backend_buffer_t part = take ? take(buft, 0, tensors, n_tensors) : NULL) { return part; }   // fork: the card's open pool places the weights by size
    return ggml_backend_buft_alloc_buffer_n_default(buft, tensors, n_tensors);
}

size_t ggml_backend_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_alignment(buft);
}

size_t ggml_backend_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    // get_max_size is optional, defaults to SIZE_MAX
    if (buft->iface.get_max_size) {
        return buft->iface.get_max_size(buft);
    }
    return SIZE_MAX;
}

size_t ggml_backend_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    GGML_ASSERT(buft);
    // get_alloc_size is optional, defaults to ggml_nbytes
    if (buft->iface.get_alloc_size) {
        size_t size = buft->iface.get_alloc_size(buft, tensor);
        assert(size >= ggml_nbytes(tensor));

        // [TAG_ALLOC_SIZE_EXPAND]
        // if you hit this assert, update ggml_backend_op_alloc_size_may_expand() accordingly
        GGML_ASSERT(size <= ggml_nbytes(tensor) ||
                    ggml_op_is_empty(tensor->op) ||
                    ggml_is_quantized(tensor->type) || // [TAG_ALLOC_SIZE_EXPAND]
                    ggml_op_alloc_size_may_expand(tensor->op));

        return size;
    }
    return ggml_nbytes(tensor);
}

size_t ggml_backend_buft_get_alloc_size_n(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    GGML_ASSERT(buft);
    if (buft->iface.get_alloc_size_n) {
        return buft->iface.get_alloc_size_n(buft, tensors, n_tensors);
    }
    return ggml_backend_buft_get_alloc_size_n_default(buft, tensors, n_tensors);
}

bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    if (buft->iface.is_host) {
        return buft->iface.is_host(buft);
    }
    return false;
}

ggml_backend_dev_t ggml_backend_buft_get_device(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->device;
}

// backend buffer

ggml_backend_buffer_t ggml_backend_buffer_init(
               ggml_backend_buffer_type_t buft,
        struct ggml_backend_buffer_i      iface,
               void *                     context,
               size_t                     size) {
    ggml_backend_buffer_t buffer = new ggml_backend_buffer {
        /* .interface = */ iface,
        /* .buft      = */ buft,
        /* .context   = */ context,
        /* .size      = */ size,
        /* .usage     = */ GGML_BACKEND_BUFFER_USAGE_ANY
    };

    return buffer;
}

// fork: a part of a buffer as a buffer of its own, on any backend: the parent's calls and context (they reach the memory through a tensor's address) with a start and a
// size of its own. What an open pool hands out: it never owns the memory. NULL: past the parent's end, or a backend that keeps state per buffer (reset) or cannot fill
struct ggml_backend_buffer_part : ggml_backend_buffer { uint8_t * base = nullptr; };
static void * part_get_base(ggml_backend_buffer_t buffer) { return static_cast<ggml_backend_buffer_part *>(buffer)->base; }
static void part_clear(ggml_backend_buffer_t buffer, uint8_t value) {   // the parent's own clear would run from the parent's start
    ggml_tensor t = {};
    t.type = GGML_TYPE_I8;
    t.buffer = buffer;
    t.data = part_get_base(buffer);
    t.ne[0] = (int64_t) buffer->size; t.ne[1] = t.ne[2] = t.ne[3] = 1;
    t.nb[0] = 1; t.nb[1] = t.nb[2] = t.nb[3] = buffer->size;
    buffer->iface.memset_tensor(buffer, &t, value, 0, buffer->size);
}
GGML_FORK_API ggml_backend_buffer_t ggml_backend_buffer_part_fork(ggml_backend_buffer_t parent, size_t off, size_t size) {
    if (!parent || size == 0 || off > parent->size || size > parent->size - off || parent->iface.reset || !parent->iface.memset_tensor) { return NULL; }
    ggml_backend_buffer_part * p = new ggml_backend_buffer_part();
    p->iface   = parent->iface;
    p->iface.get_base = part_get_base;
    p->iface.clear    = part_clear;
    p->buft    = parent->buft;
    p->context = parent->context;
    p->size    = size;
    p->usage   = GGML_BACKEND_BUFFER_USAGE_ANY;
    p->base    = (uint8_t *) ggml_backend_buffer_get_base(parent) + off;
    return p;
}

// the part is `size` bytes long from now on, its start stays: its owner has the blocks behind it
GGML_FORK_API void ggml_backend_buffer_part_size_fork(ggml_backend_buffer_t part, size_t size) {
    GGML_ASSERT(part && part->iface.get_base == part_get_base);
    part->size = size;
}

// copies the object `src` to `dst`, which has room for a pointer behind it (ggml-alloc.c, struct ext_twin): a part keeps its address there
static_assert(sizeof(ggml_backend_buffer_part) <= sizeof(ggml_backend_buffer) + sizeof(void *), "struct ext_twin holds a part");
extern "C" void ggml_backend_buffer_twin_fork(ggml_backend_buffer * dst, const ggml_backend_buffer * src);
void ggml_backend_buffer_twin_fork(ggml_backend_buffer * dst, const ggml_backend_buffer * src) {
    if (src->iface.get_base == part_get_base) { *static_cast<ggml_backend_buffer_part *>(dst) = *static_cast<const ggml_backend_buffer_part *>(src); } else { *dst = *src; }
}

const char * ggml_backend_buffer_name(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_name(ggml_backend_buffer_get_type(buffer));
}

GGML_FORK_API void ggml_backend_host_touch_fork(const void * p, size_t len, int write);   // fork: the host hazard map (below)

// fork: the order check's glue (ggml-order-check-fork.h). GGML_ORDER_CHECK=1 or ggml_backend_order_check_fork(1): every access to a card's memory that goes through this file is
// held against those before it; two of different queues over the same bytes, one a write, with no fence between them are named, whether or not the timing was lucky.
// shortcut: kernels' scratch memory and queues that talk to the driver themselves (the expert cache's own copies) are not seen; add ggml_oc_touch there when one is suspected
static std::mutex        g_oc_mu;
static order_check       g_oc;
static std::atomic<bool> g_oc_on{getenv("GGML_ORDER_CHECK") && atoi(getenv("GGML_ORDER_CHECK")) != 0};
static int64_t           g_oc_bad = 0;
#define GGML_OC(call) do { if (g_oc_on.load(std::memory_order_relaxed)) { std::lock_guard<std::mutex> oc_lk(g_oc_mu); g_oc.call; } } while (0)

void ggml_backend_buffer_free(ggml_backend_buffer_t buffer) {
    if (buffer == NULL) {
        return;
    }

    if (buffer->size > 0 && buffer->iface.get_base != NULL && ggml_backend_buffer_is_host(buffer)) {   // fork: no copy in flight over host memory that goes away
        ggml_backend_host_touch_fork(buffer->iface.get_base(buffer), buffer->size, 1);
    }
    if (buffer->iface.get_base == part_get_base) {   // fork: a part of an open pool: its blocks go back, the memory is the pool's
        if (const ggml_pool_give_t give = g_pool_give.load(std::memory_order_relaxed)) { give(buffer); }
        delete static_cast<ggml_backend_buffer_part *>(buffer);
        return;
    }
    if (buffer->iface.free_buffer != NULL) {
        if (g_oc_on.load() && buffer->size > 0 && buffer->iface.get_base != NULL) { GGML_OC(forget((uintptr_t) buffer->iface.get_base(buffer), buffer->size)); }
        buffer->iface.free_buffer(buffer);
    }
    delete buffer;
}

size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->size;
}

void * ggml_backend_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    // get_base is optional if the buffer is zero-sized
    if (!ggml_backend_buffer_is_meta(buffer) && buffer->size == 0) {
        return NULL;
    }

    // FIXME JG: a multi_buffer has a non-zero size, according to the above comment get_base is not optional,
    //     I don't know whether the above comment is correct
    if (!buffer->iface.get_base) {
        return NULL;
    }

    void * base = buffer->iface.get_base(buffer);

    GGML_ASSERT(base != NULL && "backend buffer base cannot be NULL");

    return base;
}

enum ggml_status ggml_backend_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    GGML_ASSERT(buffer);
    // init_tensor is optional
    if (buffer->iface.init_tensor) {
        return buffer->iface.init_tensor(buffer, tensor);
    }
    return GGML_STATUS_SUCCESS;
}

void ggml_backend_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    // clear is optional if the buffer is zero-sized
    if (buffer->size == 0) {
        return;
    }

    buffer->iface.clear(buffer, value);
}

size_t ggml_backend_buffer_get_alignment(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_alignment(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_max_size(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_max_size(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_alloc_size(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor) {
    return ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(buffer), tensor);
}

bool ggml_backend_buffer_is_host(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_is_host(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    buffer->usage = usage;

    // FIXME: add a generic callback to the buffer interface
    if (ggml_backend_buffer_is_multi_buffer(buffer)) {
        ggml_backend_multi_buffer_set_usage(buffer, usage);
    } else if (ggml_backend_buffer_is_meta(buffer)) {
        ggml_backend_meta_buffer_set_usage(buffer, usage);
    }
}

enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->usage;
}

ggml_backend_buffer_type_t ggml_backend_buffer_get_type(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->buft;
}

void ggml_backend_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    if (buffer->iface.reset) {
        buffer->iface.reset(buffer);
    }
}

bool ggml_backend_buffer_copy_tensor(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    ggml_backend_buffer_t dst_buf = dst->view_src ? dst->view_src->buffer : dst->buffer;
    if (dst_buf->iface.cpy_tensor) {
        return dst_buf->iface.cpy_tensor(dst_buf, src, dst);
    }
    return false;
}

// backend

ggml_guid_t ggml_backend_guid(ggml_backend_t backend) {
    if (backend == NULL) {
        return NULL;
    }
    return backend->guid;
}

const char * ggml_backend_name(ggml_backend_t backend) {
    if (backend == NULL) {
        return "NULL";
    }
    return backend->iface.get_name(backend);
}

// a queue is a backend (its compute stream), or one of the two streams of its card for what crosses beside the kernels (ggml_backend_sched_crossings)
static const void * ggml_oc_out(ggml_backend_t be) { return (const char *) be + 1; }
static const void * ggml_oc_in (ggml_backend_t be) { return (const char *) be + 2; }
static std::string ggml_oc_name(const void * q) {
    const uintptr_t lane = (uintptr_t) q & 3;
    return q ? std::string(ggml_backend_name((ggml_backend_t) ((uintptr_t) q - lane))) + (lane == 1 ? " (copies out)" : lane == 2 ? " (copies in)" : "") : "the host";
}
static void ggml_oc_touch(const void * be, const void * p, size_t n, bool write, const char * who) {   // be NULL: the host itself, now
    if (!g_oc_on.load(std::memory_order_relaxed) || n == 0 || p == NULL) { return; }
    std::lock_guard<std::mutex> lk(g_oc_mu);
    order_check::access old;
    if (g_oc.touch(be, (uintptr_t) p, (uintptr_t) p + n, write, who, &old) && ++g_oc_bad <= 16) {
        GGML_LOG_ERROR("order check: VIOLATION: %s %s [%p, %p) on %s while %s of \"%s\" on %s over [%p, %p) may still run: no fence between them\n", who, write ? "writes" : "reads",
                p, (const void *) ((const char *) p + n), ggml_oc_name(be).c_str(), old.write ? "the write" : "the read", old.who.c_str(),
                ggml_oc_name(old.q).c_str(), (void *) old.lo, (void *) old.hi);
    }
}
static bool ggml_oc_card(const struct ggml_tensor * t) {
    ggml_backend_buffer_t b = t->view_src ? t->view_src->buffer : t->buffer;
    return b != NULL && t->data != NULL && !ggml_backend_buffer_is_host(b);
}
static void ggml_oc_tensor(const void * be, const struct ggml_tensor * t, size_t off, size_t n, bool write, const char * who) {
    if (g_oc_on.load(std::memory_order_relaxed) && ggml_oc_card(t)) { ggml_oc_touch(be, (const char *) t->data + off, n, write, who); }
}
static void ggml_oc_graph(ggml_backend_t be, const struct ggml_cgraph * g) {
    if (!g_oc_on.load(std::memory_order_relaxed) || be->device == NULL || ggml_backend_dev_type(be->device) == GGML_BACKEND_DEVICE_TYPE_CPU || ggml_backend_is_meta(be)) { return; }
    for (int i = 0; i < g->n_nodes; i++) {
        const struct ggml_tensor * t = g->nodes[i];
        if (t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) { continue; }
        for (int j = 0; j < GGML_MAX_SRC; j++) { if (t->src[j]) { ggml_oc_tensor(be, t->src[j], 0, ggml_nbytes(t->src[j]), false, t->name); } }
        ggml_oc_tensor(be, t, 0, ggml_nbytes(t), true, t->name);
    }
}
// on: 1 / 0 switches it, -1 leaves it. Returns the violations since the last call
GGML_FORK_API int64_t ggml_backend_order_check_fork(int on) {
    std::lock_guard<std::mutex> lk(g_oc_mu);
    if (on >= 0) { g_oc_on.store(on != 0); g_oc = order_check(); }
    const int64_t n = g_oc_bad;
    g_oc_bad = 0;
    return n;
}

// fork: the host hazard map's glue (ggml-hazard-fork.h; bug-log 29 class). Agent = a backend (its stream). Every async copy between host memory and a card
// enters the map inside the copy functions below (ggml_hz_op), every blocking copy and every host write or read through a raw pointer asks first
// (ggml_backend_host_touch_fork) and waits for the fences of the copies in flight over its bytes. One event per agent, recorded again behind each batch of copies:
// a wait for it covers every batch before. GGML_HAZARD_CHECK=1: uploads' sources are summed at the call and when their fence passed (a host write that did not
// ask aborts, named), and a download's destination holds 0xFF bytes until the copy landed (a read that did not ask sees NaN).
// Every event recorded on a backend (ggml_backend_event_record) ends the agent's batch, and every host wait for it (ggml_backend_event_synchronize) retires the
// copies before it: the fences the code already has keep the map short, no call site changed.
struct ggml_hz_state {
    hazard_map m;
    std::mutex ev_mu;
    std::map<ggml_backend_t, ggml_backend_event_t> ev;                               // the map's own event per agent
    std::map<ggml_backend_event_t, std::pair<ggml_backend_t, uint64_t>> at;          // every recorded event: its backend and the batch it closed
    bool check = false;
};
// never destroyed: backends are freed from static destructors too
static ggml_hz_state & ggml_hz() {
    static ggml_hz_state * h = []() { ggml_hz_state * x = new ggml_hz_state(); x->check = x->m.check = getenv("GGML_HAZARD_CHECK") && atoi(getenv("GGML_HAZARD_CHECK")) == 1; return x; }();
    return *h;
}
#define g_hz       (ggml_hz().m)
#define g_hz_check (ggml_hz().check)
#define g_hz_ev_mu (ggml_hz().ev_mu)
#define g_hz_ev    (ggml_hz().ev)
static std::atomic<int64_t> g_hz_wait_n{0}, g_hz_wait_us{0};
static ggml_backend_event_t ggml_hz_event(ggml_backend_t be) {
    std::lock_guard<std::mutex> lk(g_hz_ev_mu);
    auto it = g_hz_ev.find(be);
    if (it != g_hz_ev.end()) { return it->second; }
    ggml_backend_event_t ev = NULL;
    ggml_backend_dev_t dev = ggml_backend_get_device(be);
    if (dev != NULL && be->iface.event_record != NULL) {
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        if (props.caps.events) { ev = ggml_backend_event_new(dev); }
    }
    g_hz_ev[be] = ev;   // NULL: a backend without events, a waiter drains it
    return ev;
}
static void ggml_hz_report() {
    if (!g_hz_check) { return; }
    const std::vector<hazard_map::bad> bad = g_hz.verify();
    for (const hazard_map::bad & b : bad) {
        GGML_LOG_ERROR("hazard: host bytes [%p, %p) (%zu) were rewritten while their upload to %s was still queued: the writer did not ask (ggml_backend_host_touch_fork)\n",
                (void *) b.lo, (void *) b.hi, (size_t) (b.hi - b.lo), ggml_backend_name((ggml_backend_t) b.ag));
    }
    if (!bad.empty()) { abort(); }
}
// a batch of copies is queued (a split's inputs): the agent's event goes in behind them, once
static void ggml_hz_record(ggml_backend_t be) {
    if (g_hz.n.load(std::memory_order_acquire) == 0 || !g_hz.dirty(be)) { return; }
    ggml_backend_event_t ev = ggml_hz_event(be);
    if (ev == NULL) { return; }
    const uint64_t s = g_hz.close(be);
    be->iface.event_record(be, ev);   // the interface itself: the map's own event is not in the table of the code's events
    GGML_OC(record(ev, be));
    g_hz.recorded(be, s);
}
static void ggml_hz_wait(const hazard_map::need & nd) {
    ggml_backend_t be = (ggml_backend_t) nd.ag;
    const int64_t t0 = ggml_time_us();
    bool waited = false;
    for (int st; (st = g_hz.state(be, nd.seq)) != 0; waited = true) {
        ggml_backend_event_t ev = ggml_hz_event(be);
        if (ev == NULL) {
            const uint64_t s = g_hz.close(be);
            if (be->iface.synchronize != NULL) { be->iface.synchronize(be); }
            GGML_OC(join(NULL, be));
            g_hz.passed(be, s);
            continue;
        }
        if (st == 2) { const uint64_t s = g_hz.close(be); be->iface.event_record(be, ev); GGML_OC(record(ev, be)); g_hz.recorded(be, s); }
        const uint64_t r = g_hz.rec_of(be);
        ev->device->iface.event_synchronize(ev->device, ev);
        GGML_OC(wait(NULL, ev));
        g_hz.passed(be, r);
    }
    if (waited) { g_hz_wait_n.fetch_add(1, std::memory_order_relaxed); g_hz_wait_us.fetch_add(ggml_time_us() - t0, std::memory_order_relaxed); ggml_hz_report(); }
}
// before a host thread reads (write 0) or writes (write 1) [p, p + len): the async copies in flight over those bytes that conflict have run. No copy in flight: one load
GGML_FORK_API void ggml_backend_host_touch_fork(const void * p, size_t len, int write) {
    if (len == 0 || p == NULL || g_hz.n.load(std::memory_order_acquire) == 0) { return; }
    std::vector<hazard_map::need> nd;
    g_hz.begin(NULL, (uintptr_t) p, (uintptr_t) p + len, write != 0, nd);
    for (const hazard_map::need & d : nd) { ggml_hz_wait(d); }
}
// touches that waited and the microseconds they waited (the measuring line); reset: zero them after the read
GGML_FORK_API void ggml_backend_host_touch_stats_fork(int64_t out[2], int reset) {
    out[0] = reset ? g_hz_wait_n.exchange(0) : g_hz_wait_n.load();
    out[1] = reset ? g_hz_wait_us.exchange(0) : g_hz_wait_us.load();
}
GGML_FORK_API int64_t ggml_backend_host_map_peak_fork(void) { return (int64_t) g_hz.peak.load(std::memory_order_relaxed); }   // the most copies in the map at once
// one async copy of backend be over host bytes [p, p + len) (w: the copy writes them, a download): in the map from before it is queued until its fence passed
struct ggml_hz_op {
    ggml_backend_t be = NULL; uintptr_t lo = 0, hi = 0; bool w = false; uint64_t sum = 0;
    ggml_hz_op(ggml_backend_t be_, const void * p, size_t len, bool w_) {
        // a split (meta) backend queues nothing itself: its parts enter the map through these same doors, and an entry of its own over the same bytes, still
        // marked as being queued, made each part wait on it forever (test-llama-archs -s hung in hazard_map::begin)
        if (be_ == NULL || p == NULL || len == 0 || ggml_backend_is_meta(be_)) { return; }
        be = be_; lo = (uintptr_t) p; hi = lo + len; w = w_;
        std::vector<hazard_map::need> nd;
        g_hz.begin(be, lo, hi, w, nd);
        for (const hazard_map::need & d : nd) { ggml_hz_wait(d); }
        if (g_hz_check) { if (w) { memset((void *) p, 0xFF, len); } else { sum = hazard_map::sum_of(p, len); } }
    }
    void cancel() { if (be != NULL) { g_hz.cancel(be, lo, hi, w); be = NULL; } }
    ~ggml_hz_op() { if (be != NULL) { g_hz.armed(be, lo, hi, w, sum); ggml_hz_report(); } }
};

void ggml_backend_free(ggml_backend_t backend) {
    if (backend == NULL) {
        return;
    }
    {   // fork: out of the hazard map (its owner drained it)
        g_hz.forget(backend);
        ggml_backend_event_t own = NULL;
        {
            std::lock_guard<std::mutex> lk(g_hz_ev_mu);
            auto it = g_hz_ev.find(backend);
            if (it != g_hz_ev.end()) { own = it->second; g_hz_ev.erase(it); }
            for (auto a = ggml_hz().at.begin(); a != ggml_hz().at.end(); ) { if (a->second.first == backend) { a = ggml_hz().at.erase(a); } else { ++a; } }
        }
        ggml_backend_event_free(own);
    }

    backend->iface.free(backend);
}

ggml_backend_buffer_type_t ggml_backend_get_default_buffer_type(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_buffer_type(backend->device);
}

ggml_backend_buffer_t ggml_backend_alloc_buffer(ggml_backend_t backend, size_t size) {
    return ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), size);
}

size_t ggml_backend_get_alignment(ggml_backend_t backend) {
    return ggml_backend_buft_get_alignment(ggml_backend_get_default_buffer_type(backend));
}

size_t ggml_backend_get_max_size(ggml_backend_t backend) {
    return ggml_backend_buft_get_max_size(ggml_backend_get_default_buffer_type(backend));
}

template <typename cb_get_buffer>
static void ggml_backend_tensor_buft_groups(size_t n_tensors, cb_get_buffer && get_buffer, std::vector<std::vector<size_t>> & groups) {
    std::unordered_map<ggml_backend_buffer_type_t, size_t> buft_idx;
    groups.clear();
    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t buf = get_buffer(i);
        auto it = buft_idx.find(buf->buft);
        if (it == buft_idx.end()) {
            buft_idx[buf->buft] = groups.size();
            groups.emplace_back();
        }
        groups[buft_idx[buf->buft]].push_back(i);
    }
}

// fork: how many entries from i on make one 2D transfer (same tensor and size, offsets and data offsets each a fixed stride apart), at least 1. The fallback of
// get_n / set_n ran one transfer per entry unless the whole batch was one such run: the KV state's save in the token-major layout (one entry per cell, layer and
// K/V) was ~1M blocking transfers for a 12k MiMo state on Vulkan, which has no get/set_tensor_n (tests/test-vk-gappy-copy-fork.cpp).
#include "ggml-run2d-fork.h"   // fork: ggml_backend_tensor_run_2d (tests/test-run2d-fork.cpp)

// fork: the parts of a get_n batch that lie close together in one allocation, copied as one span each through a host landing buffer and spread to their places
// with memcpy (ggml-span-fork.h: the rule and the case, Inkling's 51264-part prompt save). Parts of host buffers, large parts and parts far apart are left out.
// set (set_n): the parts gathered into the landing buffer and written as one span, only where they tile it exactly (no byte outside them is written).
// true: every part copied (the parts outside the spans through ggml_backend_tensor_get_n / set_n); false: nothing copied, no span pays off.
static bool ggml_backend_tensor_spans_fork(bool set, struct ggml_tensor * const * tensors, void * data, const size_t * offsets, const size_t * sizes,
        const size_t * data_offsets, size_t n) {
    if (n < 2) {
        return false;
    }
    size_t n_runs = 0, payload = 0;
    for (size_t i = 0, k, st, sd; i < n; i += k) { k = ggml_backend_tensor_run_2d(tensors, offsets, sizes, data_offsets, i, n, &st, &sd); n_runs++; }
    for (size_t i = 0; i < n; i++) { payload += sizes[i]; }
    if (!ggml_span_worth_fork(n_runs, payload, GGML_SPAN_CALL_BYTES_FORK)) {
        return false;
    }
    std::vector<ggml_span_part_fork> parts(n);
    for (size_t i = 0; i < n; i++) {
        const ggml_tensor * r = tensors[i]->view_src ? tensors[i]->view_src : tensors[i];
        const char * p = (const char *) tensors[i]->data + offsets[i];
        const bool ok = !ggml_backend_buffer_is_host(r->buffer) && p >= (const char *) r->data && p + sizes[i] <= (const char *) r->data + ggml_nbytes(r);
        parts[i] = { (uintptr_t) r, ok ? (size_t) (p - (const char *) r->data) : 0, ok ? sizes[i] : 0 };   // size 0: in no span
    }
    const std::vector<ggml_span_fork> spans = ggml_span_plan_fork(parts, GGML_SPAN_CALL_BYTES_FORK, set);
    if (spans.empty()) {
        return false;
    }
    static thread_local std::vector<uint8_t> landing;
    const int64_t t0 = ggml_time_us();
    size_t span_bytes = 0, n_in = 0;
    std::vector<char> in_span(n, 0);
    for (const ggml_span_fork & s : spans) {
        ggml_tensor * r = (ggml_tensor *) s.key;
        for (size_t off = s.begin; off < s.end; off += GGML_SPAN_LANDING_FORK) {
            const size_t len = std::min(GGML_SPAN_LANDING_FORK, s.end - off);
            if (landing.size() < len) { landing.resize(len); }
            if (!set) {
                ggml_backend_tensor_get(r, landing.data(), off, len);
            }
            for (size_t i : s.parts) {
                const size_t lo = std::max(off, parts[i].dev), hi = std::min(off + len, parts[i].dev + parts[i].size);
                if (lo < hi && set)  { memcpy(landing.data() + (lo - off), (const char *) data + data_offsets[i] + (lo - parts[i].dev), hi - lo); }
                if (lo < hi && !set) { memcpy((char *) data + data_offsets[i] + (lo - parts[i].dev), landing.data() + (lo - off), hi - lo); }
            }
            if (set) {
                ggml_backend_tensor_set(r, landing.data(), off, len);   // the pool guard sees the span there, the parts' bytes exactly
            }
        }
        for (size_t i : s.parts) { in_span[i] = 1; }
        span_bytes += s.end - s.begin;
        n_in       += s.parts.size();
    }
    GGML_LOG_WARN("%s: %s %zu of %zu parts as %zu spans, %.1f MiB, %.1f ms (the other parts follow on the old path)\n", __func__, set ? "set" : "get",
                  n_in, n, spans.size(), span_bytes / 1048576.0, (ggml_time_us() - t0) / 1e3);
    std::vector<ggml_tensor *> r_tensors;
    std::vector<size_t> r_offsets, r_sizes, r_data_offsets;
    for (size_t i = 0; i < n; i++) {
        if (!in_span[i]) { r_tensors.push_back(tensors[i]); r_offsets.push_back(offsets[i]); r_sizes.push_back(sizes[i]); r_data_offsets.push_back(data_offsets[i]); }
    }
    if (set) {
        ggml_backend_tensor_set_n(r_tensors.data(), data, r_offsets.data(), r_sizes.data(), r_data_offsets.data(), r_tensors.size());
    } else {
        std::vector<const ggml_tensor *> c_tensors(r_tensors.begin(), r_tensors.end());
        ggml_backend_tensor_get_n(c_tensors.data(), data, r_offsets.data(), r_sizes.data(), r_data_offsets.data(), c_tensors.size());
    }
    return true;
}

// fork: the pool guard (--moe guard, registered by llama-moecache-fork.cpp). Writes into device memory that ggml makes on its own (tensor set, memset and copy,
// CUDA's init_tensor padding clear, the matmuls' padding clear) pass through here first, so a write into bytes another owner holds right now is named where it
// happens (init_tensor zeroed row padding inside cached experts, which no check of ours could see). NULL: off, one pointer test per call.
static void (*g_pool_access_fork)(const struct ggml_tensor * t, const void * ptr, size_t len, const char * op) = NULL;
GGML_FORK_API void ggml_backend_fork_set_pool_access(void (*fn)(const struct ggml_tensor *, const void *, size_t, const char *)) { g_pool_access_fork = fn; }
GGML_FORK_API void ggml_backend_fork_pool_access(const struct ggml_tensor * t, const void * ptr, size_t len, const char * op) {
    if (g_pool_access_fork != NULL && len > 0) { g_pool_access_fork(t, ptr, len, op); }
}
// fork: two handles over the same memory (a buffer and the gallocr twin copied from it share its context). The guard and the ledger place a tensor in a pool by
// this, never by its address alone: every Vulkan buffer's addresses start at the same fake base (a compute buffer outside the pool read as the KV zone).
GGML_FORK_API bool ggml_backend_buffer_same_memory_fork(ggml_backend_buffer_t a, ggml_backend_buffer_t b) {
    return a == b || (a != NULL && b != NULL && a->context != NULL && a->context == b->context && a->buft == b->buft);
}

// fork: a graph's own inputs (positions, masks, row indices, what the CPU computed), queued on the card's stream. A card has one queue for uploads, first in, first out,
// and the cache's workers fill it with the next layers' experts: a copy of 50 KB stood behind 0.5 to 1.9 GB of them, both cards idle for 24 to 92 ms in front of every
// sparse attention layer (GLM 5.3, 12k prompt, 2 x 3090). A backend whose cards can read host memory in a kernel registers that here (CUDA: as the copies
// between cards); false: this memory is not mapped for the card, the copy is queued as before. --moe inputs-direct=0: always the copy.
// Both ways go through ggml_backend_tensor_set_queued: the bytes are read when the stream gets there, and a writer of the source waits for that only if the read is in the
// hazard map. The driver's copy takes up to 64 KB at the call and hid a missing entry; the card's own read does not (7 models, wrong logits in the build's test)
typedef bool (*ggml_backend_read_host_fn_t)(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);
static ggml_backend_read_host_fn_t g_read_host_fn = NULL;
static std::atomic<bool> g_inputs_direct{true};
extern "C" {
    GGML_API void ggml_backend_sched_set_read_host_fn(ggml_backend_read_host_fn_t fn);
    GGML_API void ggml_backend_sched_inputs_direct_fork(bool on);
    GGML_API void ggml_backend_tensor_set_input_fork(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);
}
void ggml_backend_sched_set_read_host_fn(ggml_backend_read_host_fn_t fn) { g_read_host_fn = fn; }
void ggml_backend_sched_inputs_direct_fork(bool on) { g_inputs_direct.store(on, std::memory_order_relaxed); }

static void ggml_backend_tensor_set_queued(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size, bool direct) {
    GGML_EV_SCOPE(GGML_EV_COPY, "set_async", (int64_t) size);
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    ggml_backend_fork_pool_access(tensor, (const char *) tensor->data + offset, size, "tensor_set_async");
    if (backend->iface.set_tensor_async != NULL) { ggml_oc_tensor(backend, tensor, offset, size, true, tensor->name); }

    if (backend->iface.set_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_set(tensor, data, offset, size);
    } else {
        ggml_hz_op hz(backend, data, size, false);   // fork: the upload reads these host bytes when the stream gets there
        if (direct && size > 0 && g_read_host_fn != NULL && g_inputs_direct.load(std::memory_order_relaxed) && g_read_host_fn(backend, tensor, data, offset, size)) { return; }
        backend->iface.set_tensor_async(backend, tensor, data, offset, size);
    }
}
void ggml_backend_tensor_set_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_tensor_set_queued(backend, tensor, data, offset, size, false);
}
void ggml_backend_tensor_set_input_fork(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_tensor_set_queued(backend, tensor, data, offset, size, true);
}

void ggml_backend_tensor_get_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_EV_SCOPE(GGML_EV_COPY, "get_async", (int64_t) size);
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    if (backend->iface.get_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(tensor, data, offset, size);
    } else {
        ggml_oc_tensor(backend, tensor, offset, size, false, tensor->name);
        ggml_hz_op hz(backend, data, size, true);   // fork: the download writes these host bytes when the stream gets there
        backend->iface.get_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_set_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.set_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set_async(backend, tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    ggml_oc_tensor(backend, tensor, offset, (n_copies-1)*stride_tensor + size, true, tensor->name);
    ggml_hz_op hz(backend, data, (n_copies-1)*stride_data + size, false);
    backend->iface.set_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.get_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get_async(backend, tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");
    ggml_oc_tensor(backend, tensor, offset, (n_copies-1)*stride_tensor + size, false, tensor->name);
    ggml_hz_op hz(backend, data, (n_copies-1)*stride_data + size, true);
    backend->iface.get_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

// fork: between _begin and _end the calling thread's ggml_backend_tensor_set calls of up to 64 KiB into device buffers are gathered and sent as one batch
// (ggml_backend_tensor_set_n: one wait a buffer type, not one a tensor). A decode graph sets about 20 inputs, each a blocking transfer on CUDA: 116 us a
// token on Qwen3.8 while the card waits for the graph (LLAMA_STEP_TIME). The bytes are copied at the call: callers pass temporaries.
struct ggml_set_batch_fork {
    bool on = false;
    int  depth = 0;   // a batch opened inside a batch joins it: the outer end sends everything
    std::vector<struct ggml_tensor *> tensors;
    std::vector<size_t> offsets, sizes, data_offsets;
    std::vector<uint8_t> bytes;
};
static thread_local ggml_set_batch_fork g_set_batch_fork;
extern "C" {
    GGML_API void ggml_backend_tensor_set_batch_begin_fork(void);
    GGML_API void ggml_backend_tensor_set_batch_end_fork(void);
}
void ggml_backend_tensor_set_batch_begin_fork(void) {
    ggml_set_batch_fork & b = g_set_batch_fork;
    if (b.depth++ > 0) { return; }
    b.on = true;
    b.tensors.clear(); b.offsets.clear(); b.sizes.clear(); b.data_offsets.clear(); b.bytes.clear();
}
void ggml_backend_tensor_set_batch_end_fork(void) {
    ggml_set_batch_fork & b = g_set_batch_fork;
    if (b.depth <= 0 || --b.depth > 0) { return; }
    b.on = false;
    if (!b.tensors.empty()) {
        ggml_backend_tensor_set_n(b.tensors.data(), b.bytes.data(), b.offsets.data(), b.sizes.data(), b.data_offsets.data(), b.tensors.size());
        b.tensors.clear();
    }
}

void ggml_backend_tensor_set(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_EV_SCOPE(GGML_EV_COPY, "set", (int64_t) size);
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    if (buf == NULL) {   // fork: name the input the scheduler never placed (Inkling DSpark probe decode)
        GGML_LOG_ERROR("%s: tensor '%s' (%s, ne %lld x %lld) has no buffer, %zu bytes to set\n", __func__, tensor->name, ggml_op_desc(tensor),
                       (long long) tensor->ne[0], (long long) tensor->ne[1], size);
    }
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    if (g_hz.n.load(std::memory_order_acquire) != 0) {   // fork (hazard map): copies in flight
        ggml_backend_host_touch_fork(data, size, 0);   // a download still in flight into the source
        if (ggml_backend_buffer_is_host(buf)) { ggml_backend_host_touch_fork((const char *) tensor->data + offset, size, 1); }   // an upload in flight still reads this host tensor (bug-log 29)
    }
    {   // fork: see ggml_backend_tensor_set_batch_begin_fork
        ggml_set_batch_fork & b = g_set_batch_fork;
        if (b.on && size <= ((size_t) 64 << 10) && buf->iface.set_tensor_n != NULL && !ggml_backend_buffer_is_host(buf)) {
            b.tensors.push_back(tensor); b.offsets.push_back(offset); b.sizes.push_back(size); b.data_offsets.push_back(b.bytes.size());
            b.bytes.insert(b.bytes.end(), (const uint8_t *) data, (const uint8_t *) data + size);
            return;
        }
    }
    ggml_backend_fork_pool_access(tensor, (const char *) tensor->data + offset, size, "tensor_set");
    ggml_oc_tensor(NULL, tensor, offset, size, true, tensor->name);

    buf->iface.set_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_get(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_EV_SCOPE(GGML_EV_COPY, "get", (int64_t) size);
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");
    if (g_hz.n.load(std::memory_order_acquire) != 0) {   // fork (hazard map): copies in flight
        if (ggml_backend_buffer_is_host(buf)) { ggml_backend_host_touch_fork((const char *) tensor->data + offset, size, 0); }   // a download in flight into this host tensor
        ggml_backend_host_touch_fork(data, size, 1);   // an upload in flight still reads the destination
    }

    buf->iface.get_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_set_2d(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.set_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set(tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    for (size_t i = 0; i < n_copies; i++) {   // fork: the pool guard sees each row, as the loop above passes it through tensor_set
        ggml_backend_fork_pool_access(tensor, (const char *) tensor->data + offset + i*stride_tensor, size, "tensor_set_2d");
    }
    ggml_backend_host_touch_fork(data, (n_copies-1)*stride_data + size, 0);   // fork (hazard map)
    if (ggml_backend_buffer_is_host(buf)) { ggml_backend_host_touch_fork((const char *) tensor->data + offset, (n_copies-1)*stride_tensor + size, 1); }
    buf->iface.set_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.get_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get(tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");
    if (ggml_backend_buffer_is_host(buf)) { ggml_backend_host_touch_fork((const char *) tensor->data + offset, (n_copies-1)*stride_tensor + size, 0); }   // fork (hazard map)
    ggml_backend_host_touch_fork(data, (n_copies-1)*stride_data + size, 1);

    buf->iface.get_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_set_n(struct ggml_tensor * const * tensors, const void * data,
        const size_t * offsets, const size_t * sizes, const size_t * data_offsets, size_t n_tensors) {
    if (n_tensors == 0) {
        return;
    }

    std::vector<const void *> data_ptrs(n_tensors);
    for (size_t i = 0; i < n_tensors; i++) {
        data_ptrs[i] = (const char *) data + data_offsets[i];
        ggml_backend_host_touch_fork(data_ptrs[i], sizes[i], 0);   // fork (hazard map): the sources, and a host tensor an upload in flight still reads
        ggml_backend_buffer_t hb = tensors[i] == NULL ? NULL : tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        if (hb != NULL && tensors[i]->data != NULL && ggml_backend_buffer_is_host(hb)) { ggml_backend_host_touch_fork((const char *) tensors[i]->data + offsets[i], sizes[i], 1); }
    }

    ggml_backend_buffer_t buf = NULL;
    bool same_buft = true;

    for (size_t i = 0; i < n_tensors; i++) {
        GGML_ASSERT(tensors[i] != NULL);
        ggml_backend_buffer_t tensor_buf = tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        GGML_ASSERT(tensor_buf != NULL && "tensor buffer not set");
        GGML_ASSERT(tensors[i]->data != NULL && "tensor not allocated");
        GGML_ASSERT(offsets[i] + sizes[i] <= ggml_nbytes(tensors[i]) && "tensor write out of bounds");

        if (buf == NULL) {
            buf = tensor_buf;
        } else if (buf->buft != tensor_buf->buft) {
            same_buft = false;
        }
    }

    if (ggml_backend_tensor_spans_fork(true, tensors, const_cast<void *>(data), offsets, sizes, data_offsets, n_tensors)) {
        return;
    }

    if (same_buft && buf->iface.set_tensor_n != NULL) {
        for (size_t i = 0; i < n_tensors; i++) {   // fork: the pool guard sees these writes as it sees tensor_set's (the state file's load came through tensor_set)
            ggml_backend_fork_pool_access(tensors[i], (const char *) tensors[i]->data + offsets[i], sizes[i], "tensor_set_n");
            ggml_oc_tensor(NULL, tensors[i], offsets[i], sizes[i], true, tensors[i]->name);
        }
        buf->iface.set_tensor_n(buf, tensors, data_ptrs.data(), offsets, sizes, n_tensors);
        return;
    }

    if (!same_buft) {
        std::vector<std::vector<size_t>> groups;
        ggml_backend_tensor_buft_groups(n_tensors, [&](size_t i) {
            return tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        }, groups);

        for (size_t g = 0; g < groups.size(); g++) {
            std::vector<ggml_tensor *> g_tensors;
            std::vector<size_t> g_offsets;
            std::vector<size_t> g_sizes;
            std::vector<size_t> g_data_offsets;
            g_tensors.reserve(groups[g].size());
            g_offsets.reserve(groups[g].size());
            g_sizes.reserve(groups[g].size());
            g_data_offsets.reserve(groups[g].size());

            for (size_t i : groups[g]) {
                g_tensors.push_back(tensors[i]);
                g_offsets.push_back(offsets[i]);
                g_sizes.push_back(sizes[i]);
                g_data_offsets.push_back(data_offsets[i]);
            }

            ggml_backend_tensor_set_n(g_tensors.data(), data, g_offsets.data(), g_sizes.data(), g_data_offsets.data(), g_tensors.size());
        }
        return;
    }

    for (size_t i = 0, k; i < n_tensors; i += k) {
        size_t stride_tensor, stride_data;
        k = ggml_backend_tensor_run_2d(tensors, offsets, sizes, data_offsets, i, n_tensors, &stride_tensor, &stride_data);
        ggml_backend_tensor_set_2d(tensors[i], data_ptrs[i], offsets[i], sizes[i], k, stride_tensor, stride_data);
    }
}

void ggml_backend_tensor_get_n(const struct ggml_tensor * const * tensors, void * data,
        const size_t * offsets, const size_t * sizes, const size_t * data_offsets, size_t n_tensors) {
    if (n_tensors == 0) {
        return;
    }

    std::vector<void *> data_ptrs(n_tensors);
    for (size_t i = 0; i < n_tensors; i++) {
        data_ptrs[i] = (char *) data + data_offsets[i];
        ggml_backend_host_touch_fork(data_ptrs[i], sizes[i], 1);   // fork (hazard map): the destinations, and a host tensor a download in flight still writes
        ggml_backend_buffer_t hb = tensors[i] == NULL ? NULL : tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        if (hb != NULL && tensors[i]->data != NULL && ggml_backend_buffer_is_host(hb)) { ggml_backend_host_touch_fork((const char *) tensors[i]->data + offsets[i], sizes[i], 0); }
    }

    ggml_backend_buffer_t buf = NULL;
    bool same_buft = true;

    for (size_t i = 0; i < n_tensors; i++) {
        GGML_ASSERT(tensors[i] != NULL);
        ggml_backend_buffer_t tensor_buf = tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        GGML_ASSERT(tensor_buf != NULL && "tensor buffer not set");
        GGML_ASSERT(tensors[i]->data != NULL && "tensor not allocated");
        GGML_ASSERT(offsets[i] + sizes[i] <= ggml_nbytes(tensors[i]) && "tensor read out of bounds");

        if (buf == NULL) {
            buf = tensor_buf;
        } else if (buf->buft != tensor_buf->buft) {
            same_buft = false;
        }
    }

    if (ggml_backend_tensor_spans_fork(false, const_cast<ggml_tensor * const *>(tensors), data, offsets, sizes, data_offsets, n_tensors)) {
        return;
    }

    if (same_buft && buf->iface.get_tensor_n != NULL) {
        buf->iface.get_tensor_n(buf, tensors, data_ptrs.data(), offsets, sizes, n_tensors);
        return;
    }

    if (!same_buft) {
        std::vector<std::vector<size_t>> groups;
        ggml_backend_tensor_buft_groups(n_tensors, [&](size_t i) {
            return tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        }, groups);

        for (size_t g = 0; g < groups.size(); g++) {
            std::vector<const ggml_tensor *> g_tensors;
            std::vector<size_t> g_offsets;
            std::vector<size_t> g_sizes;
            std::vector<size_t> g_data_offsets;
            g_tensors.reserve(groups[g].size());
            g_offsets.reserve(groups[g].size());
            g_sizes.reserve(groups[g].size());
            g_data_offsets.reserve(groups[g].size());

            for (size_t i : groups[g]) {
                g_tensors.push_back(tensors[i]);
                g_offsets.push_back(offsets[i]);
                g_sizes.push_back(sizes[i]);
                g_data_offsets.push_back(data_offsets[i]);
            }

            ggml_backend_tensor_get_n(g_tensors.data(), data, g_offsets.data(), g_sizes.data(), g_data_offsets.data(), g_tensors.size());
        }
        return;
    }

    for (size_t i = 0, k; i < n_tensors; i += k) {
        size_t stride_tensor, stride_data;
        k = ggml_backend_tensor_run_2d(tensors, offsets, sizes, data_offsets, i, n_tensors, &stride_tensor, &stride_data);
        ggml_backend_tensor_get_2d(tensors[i], data_ptrs[i], offsets[i], sizes[i], k, stride_tensor, stride_data);
    }
}

void ggml_backend_tensor_memset(struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    if (size == 0) {
        return;
    }

    GGML_ASSERT(buf != NULL && "tensor buffer not set");
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    ggml_backend_fork_pool_access(tensor, (const char *) tensor->data + offset, size, "tensor_memset");
    ggml_oc_tensor(NULL, tensor, offset, size, true, tensor->name);
    if (ggml_backend_buffer_is_host(buf)) { ggml_backend_host_touch_fork((const char *) tensor->data + offset, size, 1); }   // fork (hazard map)

    if (buf->iface.memset_tensor == NULL) {
        GGML_ASSERT(buf->iface.set_tensor != NULL && "memset not implemented by backend buffer");

        // fallback: write the value in chunks with set_tensor
        const std::vector<uint8_t> chunk(std::min(size, (size_t) 1024*1024), value);
        for (size_t chunk_offset = 0; chunk_offset < size; chunk_offset += chunk.size()) {
            ggml_backend_tensor_set(tensor, chunk.data(), offset + chunk_offset, std::min(size - chunk_offset, chunk.size()));
        }
        return;
    }

    buf->iface.memset_tensor(buf, tensor, value, offset, size);
}

void ggml_backend_synchronize(ggml_backend_t backend) {
    GGML_EV_SCOPE(GGML_EV_SYNC, "synchronize");
    GGML_ASSERT(backend);
    if (backend->iface.synchronize == NULL) {
        return;
    }

    // fork (hazard map): everything queued on this backend up to here has run when the drain returns: its copies leave the map
    const bool hz = g_hz.n.load(std::memory_order_acquire) != 0;
    const uint64_t hz_seq = hz ? g_hz.close(backend) : 0;
    backend->iface.synchronize(backend);
    GGML_OC(join(NULL, backend));
    if (hz) { g_hz.passed(backend, hz_seq); ggml_hz_report(); }
}

ggml_backend_graph_plan_t ggml_backend_graph_plan_create(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_create != NULL);

    return backend->iface.graph_plan_create(backend, cgraph);
}

void ggml_backend_graph_plan_free(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_free != NULL);

    backend->iface.graph_plan_free(backend, plan);
}

enum ggml_status ggml_backend_graph_plan_compute(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_compute != NULL);

    return backend->iface.graph_plan_compute(backend, plan);
}

enum ggml_status ggml_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    enum ggml_status err = ggml_backend_graph_compute_async(backend, cgraph);
    ggml_backend_synchronize(backend);
    return err;
}

// fork: the preheat's dry calls. While on, a GPU backend records its graph's kernels
// without running them (CUDA: a stream capture loads each kernel it records and is thrown away) and a CPU backend computes nothing, so no data moves and the
// state after the preheat is the state before it. Set with the expert cache's preheat switch (llama_moe_preheat_quiet_fork); declared where used.
static std::atomic<bool> g_backend_dry_fork{false};
extern "C" GGML_API void ggml_backend_dry_set_fork(bool on) { g_backend_dry_fork.store(on); }
extern "C" GGML_API bool ggml_backend_dry_fork(void) { return g_backend_dry_fork.load(std::memory_order_relaxed); }

enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_EV_SCOPE(GGML_EV_GRAPH, "graph_compute_async", cgraph->n_nodes);
    GGML_ASSERT(backend);
    if (ggml_backend_dry_fork() && backend->device != nullptr && ggml_backend_dev_type(backend->device) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        return GGML_STATUS_SUCCESS;   // fork: dry call, the CPU's part loads no kernel
    }
    ggml_oc_graph(backend, cgraph);
    return backend->iface.graph_compute(backend, cgraph);
}

bool ggml_backend_supports_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_op(backend->device, op);
}

bool ggml_backend_supports_buft(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_buft(backend->device, buft);
}

bool ggml_backend_offload_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_offload_op(backend->device, op);
}

ggml_backend_dev_t ggml_backend_get_device(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return backend->device;
}

// backend copy

// rows of a gappy view into a compact tensor of the same shape (fork; the layout of the token-major KV cache). The source's leading dims without a gap make one run,
// the largest dim above them one 2D read (one submission on Vulkan, cudaMemcpy2D on CUDA), the dims left a loop; then one write of the whole destination. The
// scheduler makes this copy where the backends cannot copy between themselves (Vulkan to another card): one transfer per row, a fence wait each, took MiMo V2.6's
// K and V of an 11k prompt ~16 s per layer on two Vulkan cards (tests/test-vk-gappy-copy-fork.cpp).
static bool ggml_backend_tensor_copy_rows(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    if (src->type != dst->type || !ggml_are_same_shape(src, dst) || src->nb[0] != dst->nb[0] || !ggml_is_contiguous(dst)) { return false; }
    size_t run = ggml_row_size(src->type, src->ne[0]);   // bytes of a row (whole blocks for a quantized type), then of the leading dims without a gap
    int g = 1;
    for (; g < GGML_MAX_DIMS && (src->ne[g] == 1 || src->nb[g] == run); ++g) { run *= src->ne[g]; }
    int c = g;   // the 2D read's dim (none when the source has no gap)
    for (int d = g + 1; d < GGML_MAX_DIMS; ++d) { if (src->ne[d] > src->ne[c] && src->nb[d] >= run) { c = d; } }
    if (c < GGML_MAX_DIMS && src->nb[c] < run) { c = GGML_MAX_DIMS; }   // a 2D read needs its pitch at least the run (cudaMemcpy2D): else the loop reads run by run
    int64_t nl[GGML_MAX_DIMS] = { 1, 1, 1, 1 };   // the loop's dims
    for (int d = g; d < GGML_MAX_DIMS; ++d) { nl[d] = d == c ? 1 : src->ne[d]; }
    char * tmp = (char *) malloc(ggml_nbytes(dst));
    GGML_ASSERT(tmp != NULL);
    for (int64_t i3 = 0; i3 < nl[3]; i3++) { for (int64_t i2 = 0; i2 < nl[2]; i2++) { for (int64_t i1 = 0; i1 < nl[1]; i1++) {
        const size_t so = i3*src->nb[3] + i2*src->nb[2] + i1*src->nb[1], dof = i3*dst->nb[3] + i2*dst->nb[2] + i1*dst->nb[1];
        if (c < GGML_MAX_DIMS) {
            ggml_backend_tensor_get_2d(src, tmp + dof, so, run, src->ne[c], src->nb[c], dst->nb[c]);
        } else {
            ggml_backend_tensor_get(src, tmp + dof, so, run);
        }
    } } }
    ggml_backend_tensor_set(dst, tmp, 0, ggml_nbytes(dst));
    free(tmp);
    return true;
}

void ggml_backend_tensor_copy(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_EV_SCOPE(GGML_EV_COPY, "tensor_copy", (int64_t) ggml_nbytes(src));
    if (!ggml_are_same_layout(src, dst) && ggml_backend_tensor_copy_rows(src, dst)) {
        return;
    }
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    if (!ggml_backend_buffer_is_host(src->buffer) && !ggml_backend_buffer_is_host(dst->buffer)) {
        ggml_backend_fork_pool_access(dst, dst->data, ggml_nbytes(dst), "tensor_copy");   // device to device (a host source goes through tensor_set)
    }
    if (ggml_backend_buffer_is_host(src->buffer)) {
        ggml_backend_tensor_set(dst, src->data, 0, ggml_nbytes(src));
    } else if (ggml_backend_buffer_is_host(dst->buffer)) {
        ggml_backend_tensor_get(src, dst->data, 0, ggml_nbytes(src));
    } else if (!ggml_backend_buffer_copy_tensor(src, dst)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: warning: slow copy from %s to %s\n", __func__, ggml_backend_buffer_name(src->buffer), ggml_backend_buffer_name(dst->buffer));
#endif // NDEBUG
        size_t nbytes = ggml_nbytes(src);
        void * data = malloc(nbytes);
        ggml_backend_tensor_get(src, data, 0, nbytes);
        ggml_backend_tensor_set(dst, data, 0, nbytes);
        free(data);
    }
}

static ggml_backend_moe_src_cb_t g_moe_src_cb = NULL;
static void *                    g_moe_src_ud = NULL;

void ggml_backend_set_moe_src_callback(ggml_backend_moe_src_cb_t cb, void * user_data) {
    g_moe_src_cb = cb;
    g_moe_src_ud = user_data;
}

static ggml_backend_moe_fill_cb_t g_moe_fill_cb = NULL;
static void *                     g_moe_fill_ud = NULL;

// fork: which experts of a staged range a card already holds (the expert cache's blocks on that card), for the prompt pass's staging fill (the prefetch upload
// in graph_compute_async): those are copied on the card instead of crossing the link again. Without it every pass uploaded every expert of every layer, also
// the ones the card's pool held (Qwen3.8-Flash-Next, 3k tokens: 49 GB per pass on the x16 card while its pool held about 40% of the experts). The query has no
// side effects (ggml_backend_moe_src counts a use per call); an expert whose block is still being uploaded counts as missing. Returns how many of [lo, hi) the
// card holds, data[id - lo] = the expert's bytes on the card or NULL, *buffer = the buffer they are in. Declared locally (no shared header, see g_xcopy_dst_ordered).
typedef int (*ggml_backend_moe_where_fn_t)(const struct ggml_tensor * weight, int32_t lo, int32_t hi, ggml_backend_dev_t dev, const void ** data,
                                           ggml_backend_buffer_t * buffer, void * user_data);
// fork: bytes of a host weight straight from its file (--moe read-direct, the expert cache sets it): a weight that stayed mapped reads as page faults and 128 KiB readahead on
// the thread that issues the upload, with every byte through the page cache. Returns where the n bytes at off start, inside dst (cap bytes), or NULL; dst NULL only asks whether this
// weight can be read that way. Declared locally (no shared header, see g_xcopy_dst_ordered).
typedef const void * (*ggml_backend_moe_read_fn_t)(const struct ggml_tensor * weight, size_t off, size_t n, void * dst, size_t cap, void * user_data);
static ggml_backend_moe_read_fn_t g_moe_read_fn = NULL;
// fork (--moe dense-gpu, default 1): a layer's dense weight in pinned host memory runs on the card when the backend would offload the op (CUDA: 32 tokens or more)
static int g_sched_dense_gpu = 1;
GGML_API void ggml_backend_sched_dense_gpu_fork(int on) { g_sched_dense_gpu = on; }
static void *                     g_moe_read_ud = NULL;
extern "C" {
    GGML_API void ggml_backend_set_moe_read_fn_fork(ggml_backend_moe_read_fn_t fn, void * user_data);
}
void ggml_backend_set_moe_read_fn_fork(ggml_backend_moe_read_fn_t fn, void * user_data) {
    g_moe_read_fn = fn;
    g_moe_read_ud = user_data;
}
// the one caller of g_moe_read_fn: NULL when no reader is set (mode=stock, --fork off: nothing sets it). bug-log 52: the pageable fallback called the hook unguarded
// when the read ring was missing, and the ring is missing exactly when there is no hook: a call through a null pointer at the first prompt
static const void * ggml_moe_read(const struct ggml_tensor * w, size_t off, size_t n, void * dst, size_t cap) {
    return g_moe_read_fn ? g_moe_read_fn(w, off, n, dst, cap, g_moe_read_ud) : NULL;
}
// this weight's bytes can be read from its file
static bool ggml_moe_read_serves(const struct ggml_tensor * w) { return ggml_moe_read(w, 0, 0, NULL, 0) != NULL; }
// the registered weight whose file bytes hold t, and where t starts in it: t itself, or the base of a view (GLM 5.3 reads blk.N.hc_attn_base in three parts: a part
// has no file place of its own, and its copy read the no-access space at the load probe on 6 GB VRAM / 16 GB RAM). NULL: not in a file
static const struct ggml_tensor * ggml_moe_read_base(const struct ggml_tensor * t, size_t * offs) {
    *offs = 0;
    if (!g_moe_read_fn) { return NULL; }
    if (ggml_moe_read_serves(t)) { return t; }
    if (!t->view_src || t->view_src->ne[2] > 1 || !ggml_is_contiguous(t) || !ggml_moe_read_serves(t->view_src)) { return NULL; }
    *offs = t->view_offs;
    return t->view_src;
}
// fork: --moe batch-reads (SSD streaming only, the expert cache sets it): all file runs of one weight in ONE call, read as one queue (32 x 1 MiB in flight across the
// runs, full from the first to the last). dst_of(i, bytes, cb_ud) right before run i's first read: a 4 KiB aligned place for it (may wait for a ring chunk), NULL: not
// read there; done(i, got, cb_ud) once per run as it completes: got = its first byte, NULL = read it another way. Returns how many were read.
typedef void * (*ggml_backend_moe_read_dst_fn_t)(int i, size_t bytes, void * cb_ud);
typedef void   (*ggml_backend_moe_read_done_fn_t)(int i, const void * got, void * cb_ud);
typedef int (*ggml_backend_moe_read_batch_fn_t)(const struct ggml_tensor * weight, int n, const size_t * offs, const size_t * lens, ggml_backend_moe_read_dst_fn_t dst_of,
                                                ggml_backend_moe_read_done_fn_t done, void * cb_ud, void * user_data);
static ggml_backend_moe_read_batch_fn_t g_moe_read_batch_fn = NULL;
static void *                           g_moe_read_batch_ud = NULL;
extern "C" {
    GGML_API void ggml_backend_set_moe_read_batch_fn_fork(ggml_backend_moe_read_batch_fn_t fn, void * user_data);
    GGML_API bool ggml_backend_sched_batch_reads_fork(void);
}
void ggml_backend_set_moe_read_batch_fn_fork(ggml_backend_moe_read_batch_fn_t fn, void * user_data) {
    g_moe_read_batch_fn = fn;
    g_moe_read_batch_ud = user_data;
}
bool ggml_backend_sched_batch_reads_fork(void) { return g_moe_read_batch_fn != NULL; }
// fork: where a prompt pass's weight uploads come from and what the scheduler thread waits for (read by the expert cache for its call record): bytes from the RAM pool's pinned
// blocks, from host memory, from the file; the file reads, the time they held the thread, the time it waited for a ring slot's last upload
static std::atomic<uint64_t> g_up_stat[6];   // pool bytes, host bytes, file bytes, file reads, read us, slot wait us
static std::atomic<int>      g_moe_read_threads{1};   // --moe side-reads: the scattered file runs of a pool tensor read that many at a time (the probe's reader count); 1 = one run at a time
extern "C" {
    GGML_API void ggml_backend_upload_stats_fork(uint64_t * out6, bool reset);
    GGML_API void ggml_backend_set_moe_read_threads_fork(int n);
}
void ggml_backend_upload_stats_fork(uint64_t * out6, bool reset) {
    for (int i = 0; i < 6; i++) { out6[i] = reset ? g_up_stat[i].exchange(0) : g_up_stat[i].load(); }
}
void ggml_backend_set_moe_read_threads_fork(int n) { g_moe_read_threads.store(n < 1 ? 1 : n); }
static ggml_backend_moe_where_fn_t g_moe_where_fn = NULL;
static void *                      g_moe_where_ud = NULL;
extern "C" {
    GGML_API void ggml_backend_set_moe_where_fn_fork(ggml_backend_moe_where_fn_t fn, void * user_data);
}
void ggml_backend_set_moe_where_fn_fork(ggml_backend_moe_where_fn_t fn, void * user_data) {
    g_moe_where_fn = fn;
    g_moe_where_ud = user_data;
}

// fork: the upload rate of every card's link (GB/s), set by the expert cache at the start of a prompt call: the oversampling of the predicted staging sends what fits in the time
// a layer leaves. 0 = not known.
// fork: predicted staging of the passes to come, set per prompt call (llama_moe_cache_pp_decide_fork): q1 takes a token's picks, q2 ranks up to m x picks; 0 = none. GGML_PRED_K (--moe pp-k) fixes it.
static std::atomic<double> g_pred_m{0.0};
extern "C" {
    GGML_API void   ggml_backend_pred_set_fork(double m);
    GGML_API double ggml_backend_pred_get_fork();
}
void   ggml_backend_pred_set_fork(double m) { g_pred_m.store(m, std::memory_order_relaxed); }
double ggml_backend_pred_get_fork() { return g_pred_m.load(std::memory_order_relaxed); }
static std::mutex g_pf_rate_mu;
static std::map<ggml_backend_dev_t, double> g_pf_rate;
extern "C" {
    GGML_API void ggml_backend_set_link_rate_fork(ggml_backend_dev_t dev, double gbs);
}
void ggml_backend_set_link_rate_fork(ggml_backend_dev_t dev, double gbs) {
    std::lock_guard<std::mutex> lk(g_pf_rate_mu);
    g_pf_rate[dev] = gbs;
}
static double ggml_backend_sched_pf_rate(ggml_backend_dev_t dev) {   // bytes per us
    std::lock_guard<std::mutex> lk(g_pf_rate_mu);
    const auto it = g_pf_rate.find(dev);
    return it != g_pf_rate.end() ? it->second * 1e3 : 0.0;
}

// fork: bytes each card received from host memory for its expert matmuls (the staging fill's uploads, the range uploads of unstaged splits, the copy callback's
// runs), for the dense split's pass statistics: the balance turns them into the card's upload time (bytes / its measured link rate), and the run display shows
// stall = pass - compute - upload per card. Read and reset once per pass (ggml_backend_sched_upload_bytes_fork); any number of cards.
// All of a card's link traffic the scheduler issues, by kind (the x4 card received 6-7 GB/s in parts of a pass that has no expert on it;
// what was it?): inputs from host memory (masks, positions, KV row indices: in_host), other cards' results (hand-offs, KV rows: in_card), its own results
// sent to other cards (out_card). Read and reset with the expert uploads, once per pass (ggml_backend_sched_link_bytes_fork).
struct sched_link_bytes { uint64_t up = 0, in_host = 0, in_card = 0, out_card = 0; };
// GGML_SCHED_PASS_STATS=1 (debugging and measurement runs only; run.py sets it unless -ns): the pass report's breakdown of every card's time (upload, wait, stall
// stamps) and link bytes. Off, none of it is recorded: no extra stream stamps, no counters; the card stamps the live balance needs stay (split start and end).
static bool ggml_backend_sched_pass_detail(void) {
    static const bool on = getenv("GGML_SCHED_PASS_STATS") && atoi(getenv("GGML_SCHED_PASS_STATS")) == 1;
    return on;
}
static std::mutex g_upb_mu;
static std::map<ggml_backend_dev_t, sched_link_bytes> g_upb;
static void ggml_backend_sched_upload_add(ggml_backend_dev_t dev, uint64_t n) {
    if (!ggml_backend_sched_pass_detail()) { return; }
    std::lock_guard<std::mutex> lk(g_upb_mu);
    g_upb[dev].up += n;
}
static void ggml_backend_sched_link_add(ggml_backend_dev_t dst, ggml_backend_dev_t src, uint64_t n) {   // src NULL: host memory
    if (!ggml_backend_sched_pass_detail()) { return; }
    std::lock_guard<std::mutex> lk(g_upb_mu);
    if (src == NULL) { g_upb[dst].in_host += n; return; }
    g_upb[dst].in_card += n;
    g_upb[src].out_card += n;
}
extern "C" {
    GGML_API uint64_t ggml_backend_sched_upload_bytes_fork(ggml_backend_dev_t dev);
    GGML_API void     ggml_backend_sched_upload_add_fork(ggml_backend_dev_t dev, uint64_t n);
    GGML_API void     ggml_backend_sched_link_bytes_fork(ggml_backend_dev_t dev, uint64_t * in_host, uint64_t * in_card, uint64_t * out_card);
    GGML_API void     ggml_backend_sched_link_add_fork(ggml_backend_dev_t dst, ggml_backend_dev_t src, uint64_t n);
}
void ggml_backend_sched_link_add_fork(ggml_backend_dev_t dst, ggml_backend_dev_t src, uint64_t n) { ggml_backend_sched_link_add(dst, src, n); }
uint64_t ggml_backend_sched_upload_bytes_fork(ggml_backend_dev_t dev) {
    std::lock_guard<std::mutex> lk(g_upb_mu);
    auto it = g_upb.find(dev);
    if (it == g_upb.end()) { return 0; }
    const uint64_t v = it->second.up;
    it->second.up = 0;
    return v;
}
void ggml_backend_sched_link_bytes_fork(ggml_backend_dev_t dev, uint64_t * in_host, uint64_t * in_card, uint64_t * out_card) {
    std::lock_guard<std::mutex> lk(g_upb_mu);
    sched_link_bytes & b = g_upb[dev];
    *in_host = b.in_host; *in_card = b.in_card; *out_card = b.out_card;
    b.in_host = b.in_card = b.out_card = 0;
}
void ggml_backend_sched_upload_add_fork(ggml_backend_dev_t dev, uint64_t n) { ggml_backend_sched_upload_add(dev, n); }

// fork: time spent pinning new staging blocks for card-to-card copies (ggml_cuda_xstage_copy), never reset. It lives here, not in ggml-cuda.cu: with
// GGML_BACKEND_DL the CUDA backend is dlopen'ed and libllama cannot link a symbol of it; both sides declare these locally (no header edit).
// llama_context::moe_mirror_fill reads it around a fill so the learned per-prompt fill cost excludes the once-per-process pins (rampool.md, fill cost spec).
static std::atomic<uint64_t> g_xstage_pin_us{0};
extern "C" {
    GGML_API void     ggml_backend_xstage_pin_add_fork(uint64_t us);
    GGML_API uint64_t ggml_cuda_xstage_pin_us_fork(void);
}
void     ggml_backend_xstage_pin_add_fork(uint64_t us) { g_xstage_pin_us.fetch_add(us, std::memory_order_relaxed); }
uint64_t ggml_cuda_xstage_pin_us_fork(void) { return g_xstage_pin_us.load(std::memory_order_relaxed); }

static ggml_backend_split_cb_t g_split_cb = NULL;
static void *                  g_split_ud = NULL;

// fork: a backend tells the scheduler that its copy between two of its devices (cpy_tensor_async) writes the destination tensor on the DESTINATION's own stream,
// i.e. in stream order behind everything queued on that card before. Such a copy needs no wait for the destination card at all (see ggml_backend_sched_copy_input:
// the stock code drains the destination on the host, the fork made the SOURCE stream wait for the destination's tail on the device, which parked the source card's
// compute behind the other card). Declared locally by the backend that sets it (no shared header: a header edit rebuilds every CUDA source).
typedef bool (*ggml_backend_xcopy_dst_ordered_t)(ggml_backend_t src, ggml_backend_t dst);
static ggml_backend_xcopy_dst_ordered_t g_xcopy_dst_ordered = NULL;
extern "C" {
    GGML_API void ggml_backend_sched_set_xcopy_dst_ordered(ggml_backend_xcopy_dst_ordered_t fn);
}
void ggml_backend_sched_set_xcopy_dst_ordered(ggml_backend_xcopy_dst_ordered_t fn) {
    g_xcopy_dst_ordered = fn;
}
// fork: a backend that copies in two halves offers to queue them before the reader asks, beside the cards' kernels (ggml_backend_cuda_xcopy_ahead). cpy NULL: the read half, right behind the split
// that made t. Else the write half into cpy, the reader's copy, whose memory is free from here on. t NULL: forget what nobody asked for. False: not queued, the copy at the reader does all of it
typedef bool (*ggml_backend_xcopy_ahead_t)(ggml_backend_t src, ggml_backend_t dst, const struct ggml_tensor * t, struct ggml_tensor * cpy);
static ggml_backend_xcopy_ahead_t g_xcopy_ahead = NULL;
static std::atomic<bool> g_send_early{true};
extern "C" {
    GGML_API ggml_backend_xcopy_ahead_t ggml_backend_sched_set_xcopy_ahead(ggml_backend_xcopy_ahead_t fn);   // the one before
    GGML_API void ggml_backend_sched_send_early_fork(bool on);   // --moe send-early
    GGML_API void ggml_backend_sched_land_ahead_fork(ggml_backend_sched_t sched, bool on);
}
ggml_backend_xcopy_ahead_t ggml_backend_sched_set_xcopy_ahead(ggml_backend_xcopy_ahead_t fn) { std::swap(g_xcopy_ahead, fn); return fn; }
void ggml_backend_sched_send_early_fork(bool on) { g_send_early.store(on, std::memory_order_relaxed); }

// fork: device-time stamps of the expert chains of the multi-GPU prompt split, the measurement behind the share controller (llama_split_ctl in llama-graph.cpp).
// The host thread issues work several layers ahead of the cards, so nothing the host can time says when a card reached a point. A backend that can run a host
// function in stream order (CUDA: cudaLaunchHostFunc) registers g_stamp_fn; the function writes the wall clock into *dst when the card's stream gets there.
// Per layer and card, three stamps:
//     t_start  in front of the card's first expert matmul of the layer (its inputs have arrived)
//     t_end    behind its last one
//     t_out    behind its half of the copy that hands its partial sum to another card (0 for the card that keeps the result: the layer's owner)
// A helper is late by t_out(helper) - t_end(owner): positive, the owner waits for it; negative, the helper finished early and could hold more experts.
// One measurement at a time, of the last prompt graph issued; it is complete when every t_end has been written, and then becomes readable through
// ggml_backend_sched_chain_stats. A graph issued while the previous measurement is still running on the cards is not measured (nothing here ever waits).
struct ggml_sched_chain_stat {
    int            layer;
    ggml_backend_t backend;
    int            lo, hi;       // the expert ids this card holds in this layer: [lo, hi)
    int64_t        t_start, t_end, t_out;   // microseconds, ggml_time_us(); written from the driver's callback thread (aligned 64-bit stores)
    int64_t        n_tokens;
};
typedef void (*ggml_backend_stamp_fn_t)(ggml_backend_t backend, int64_t * dst);
static ggml_backend_stamp_fn_t g_stamp_fn = NULL;
#define GGML_SCHED_MAX_CHAIN_STATS 2048
static struct ggml_sched_chain_stat g_chain_buf[2][GGML_SCHED_MAX_CHAIN_STATS];
static int        g_chain_n[2]   = { 0, 0 };
static int        g_chain_live   = -1;   // index of the measurement still running on the cards, -1 none
static int        g_chain_done   = -1;   // index of the last complete one
static long       g_chain_gen    = 0;    // counts complete measurements
static std::mutex g_chain_mu;
extern "C" {
    GGML_API void ggml_backend_sched_set_stamp_fn(ggml_backend_stamp_fn_t fn);
    GGML_API int  ggml_backend_sched_chain_stats(struct ggml_sched_chain_stat * out, int cap, long * gen);
    GGML_API void ggml_backend_stamp_fork(ggml_backend_t backend, int64_t * dst);
}
void ggml_backend_sched_set_stamp_fn(ggml_backend_stamp_fn_t fn) {
    g_stamp_fn = fn;
}
// the same stamp for code outside the scheduler (the joint device's pieces and merges, ggml-backend-meta.cpp); a backend without one writes nothing
void ggml_backend_stamp_fork(ggml_backend_t backend, int64_t * dst) {
    if (g_stamp_fn != NULL) { g_stamp_fn(backend, dst); }
}
// the measurement that is still running becomes the readable one once all its chains have ended
static void ggml_backend_sched_chain_roll(void) {
    if (g_chain_live < 0) { return; }
    for (int i = 0; i < g_chain_n[g_chain_live]; i++) {
        if (g_chain_buf[g_chain_live][i].t_end == 0) { return; }
    }
    g_chain_done = g_chain_live;
    g_chain_live = -1;
    g_chain_gen++;
}
// Copies the last complete measurement (returns the number of entries, 0 when there is none) and its generation: a caller that remembers the generation
// sees each measurement once.
int ggml_backend_sched_chain_stats(struct ggml_sched_chain_stat * out, int cap, long * gen) {
    std::lock_guard<std::mutex> lk(g_chain_mu);
    ggml_backend_sched_chain_roll();
    if (gen) { *gen = g_chain_gen; }
    if (g_chain_done < 0 || out == NULL) { return 0; }
    const int n = std::min(cap, g_chain_n[g_chain_done]);
    for (int i = 0; i < n; i++) { out[i] = g_chain_buf[g_chain_done][i]; }
    return n;
}

// fork: the busy time of every card in a measured prompt pass, from the same stream-order stamps (g_stamp_fn), one in front of and one behind every split:
// the expert chains (a MUL_MAT_ID split with an expert range: the MoE part) and everything else (the dense part) apart. The front stamp is queued after the
// copies that bring the split's inputs from other cards, so a card's busy time leaves out the time it waits for another card; it keeps the waits for its
// own expert uploads (queued behind the stamp). The dense split balances its two ratios on these (llama-dsplit-fork.cpp): the share of the tokens on the
// cards' dense times, the share of the experts on their MoE times. Measured together with the expert chains (the same passes); GGML_SCHED_CARD_STATS=0
// turns it off (two host functions per split: GLM-5.3-Flash has about 2000 splits in a split pass).
// t0: front stamp (behind the split's input copies), tw: behind the wait for the split's staged experts (0 when nothing was staged for it), t1: behind the
// split. xin: the split reads a tensor another GPU computed (a hand-off); upin: one of its host weights is uploaded on the card's own compute stream (not
// staged). ut0 / ut1: the staging upload of this split's experts on the card's upload stream (the ring), from its start to its end (0 when not staged).
// nf / nl / ni / nn (debugging, GGML_SCHED_PASS_TRACE only): the names of the split's first and last op and of the first tensor it reads from another GPU, and its op
// count, copied here because the graph is gone when the timeline is printed. th: when the host queued the front stamp (a card that starts right then waited for the host). They show what each split computes and what the next card waits for.
struct ggml_sched_card_stamp { int backend_id; int moe; int xin; int upin; int64_t t0, tw, t1, ut0, ut1, up_host_us, th; int nn; char nf[40], nl[40], ni[40]; char ops[400]; };
// Every upload from host memory into a card's compute stream: the
// user inputs (the attention mask and the KV row indices of a range: hundreds of MB at long context), expert ranges uploaded on the stream itself, the copy
// callback's work. Stream stamps around each one of at least 1 MiB (an upload that blocks the host is timed on the host: up_host_us), each against the
// split it feeds: they run in the gap in front of that split, and that much of the gap is the card's upload time, not a wait.
struct ggml_sched_up_stamp { int entry; int64_t t0, t1; };
#define GGML_SCHED_MAX_UP_STAMPS 32768
static struct ggml_sched_up_stamp g_up_buf[2][GGML_SCHED_MAX_UP_STAMPS];
static int g_up_n[2] = { 0, 0 };
static int g_cs_cur_set = -1, g_cs_cur_entry = -1;   // the measurement and the card stamp entry of the split whose inputs are being copied now
// wait_dense_us / wait_moe_us: the card's idle time: the gap between the end of its previous
// split and the front stamp of a dense / an expert split, summed. The front stamp is queued behind the copies that bring the split's inputs from the other
// cards, so the gap is the time the card sat idle for another card's result (plus that copy itself, plus any lag of the host issuing work); max_wait_us is
// the longest single gap. Balanced cards wait only for the hand-off copies; a card that waits much more than the others is the one with too few tokens.
// The same time by cause (the x4 card's 13.9 s of 18 s were the expert card computing; every part measured, the
// parts add up to the pass): dense_us + moe_us are kernel time only (from tw, the wait for the staged experts left out); up_wait_us is the card waiting for
// its expert uploads (t0 -> tw of a staged split, and the gap before a split whose experts are uploaded on the compute stream itself); xwait_us the gaps
// before a split that reads another GPU's result (the card waits for that card, the hand-off copy included); host_us the other gaps (nothing queued: the
// host had not issued the work yet). link_us: the time the card's upload stream spent on staging uploads (ut0 -> ut1; it overlaps the compute).
struct ggml_sched_card_stat  { ggml_backend_t backend; int64_t dense_us, moe_us, first_us, last_us; int n_dense, n_moe; int64_t wait_dense_us, wait_moe_us, max_wait_us;
                               int64_t up_wait_us, xwait_us, host_us, link_us; };
#define GGML_SCHED_MAX_CARD_STAMPS 16384
#define GGML_SCHED_CARD_MAX_BE     16
static struct ggml_sched_card_stamp g_card_buf[2][GGML_SCHED_MAX_CARD_STAMPS];
// an expert split of a pass that streams into the cache's blocks: it starts at the layer's table read (llama-graph.cpp, "ffn_moe_cs_slots-<layer>[-s<shadow>]")
static bool ggml_sched_cs_split(const struct ggml_tensor * n0) { return ggml_sched_cs_split_name(n0->name); }
static ggml_backend_t g_card_be[2][GGML_SCHED_CARD_MAX_BE];
static int  g_card_n[2]  = { 0, 0 };
static int  g_card_live  = -1;
static int  g_card_done  = -1;
static long g_card_gen   = 0;
static std::vector<int64_t> g_card_dense[GGML_SCHED_CARD_MAX_BE];   // of the measurement last summed: each card's dense us between its expert parts, layer by layer (under g_chain_mu)
extern "C" {
    GGML_API int ggml_backend_sched_card_stats(struct ggml_sched_card_stat * out, int cap, long * gen);
    GGML_API int ggml_backend_sched_card_dense_fork(ggml_backend_t backend, int64_t * out, int cap);
}
// The passes of a prompt call that overlap over the cards (the pipeline, n_copies > 1). The measurement above holds one pass at a time and never sees them: the next
// pass is launched before the last one ended. A pass its caller marks gets one record: per card the stamp in front of its first split, behind the copies of its
// inputs, and the one behind its last. A card runs the passes in stream order, so the time from its end of one pass to its start of the next is the time it stood still.
struct ggml_sched_pipe_pass { int64_t id, n_tokens, cells; int first, n_be; ggml_backend_t be[GGML_SCHED_CARD_MAX_BE]; int64_t t0[GGML_SCHED_CARD_MAX_BE], t1[GGML_SCHED_CARD_MAX_BE]; };
#define GGML_SCHED_PIPE_PASSES 512   // a ring: a reader has this many passes' time to come
static struct ggml_sched_pipe_pass g_pipe_ring[GGML_SCHED_PIPE_PASSES];
static std::atomic<int64_t> g_pipe_n{0};   // passes recorded so far, the id of the next one
static thread_local struct { int64_t n_tokens = 0, cells = 0; int first = 0; } g_pipe_mark;   // of the graph this thread computes next; n_tokens 0: no such pass
extern "C" {
    GGML_API void ggml_backend_sched_pipe_mark_fork(int64_t n_tokens, int64_t cells, int first);
    GGML_API int  ggml_backend_sched_pipe_passes_fork(struct ggml_sched_pipe_pass * out, int cap, int64_t from, int64_t * n_all);
}
void ggml_backend_sched_pipe_mark_fork(int64_t n_tokens, int64_t cells, int first) { g_pipe_mark.n_tokens = n_tokens; g_pipe_mark.cells = cells; g_pipe_mark.first = first; }
// the passes from id `from` on that have ended on every card, in order; n_all: how many were recorded (a failed pass has n_be 0)
int ggml_backend_sched_pipe_passes_fork(struct ggml_sched_pipe_pass * out, int cap, int64_t from, int64_t * n_all) {
    const int64_t all = g_pipe_n.load(std::memory_order_acquire);
    if (n_all) { *n_all = all; }
    int n = 0;
    for (int64_t id = std::max(from, all - GGML_SCHED_PIPE_PASSES); id < all && n < cap; id++) {
        out[n] = g_pipe_ring[id % GGML_SCHED_PIPE_PASSES];
        for (int i = 0; i < out[n].n_be; i++) { if (out[n].t0[i] == 0 || out[n].t1[i] == 0) { return n; } }
        n++;
    }
    return n;
}
// one upload of at least 1 MiB into card b's stream, for the split being fed now (see ggml_sched_up_stamp): the front stamp now, the slot of the end stamp
// returned (NULL: not measured); ggml_backend_sched_up_end stamps the end behind the upload
static int64_t * ggml_backend_sched_up_begin(ggml_backend_t b, size_t nbytes) {
    const int s = g_cs_cur_set;
    if (s < 0 || g_cs_cur_entry < 0 || g_stamp_fn == NULL || nbytes < ((size_t) 1 << 20) || g_up_n[s] >= GGML_SCHED_MAX_UP_STAMPS) { return NULL; }
    struct ggml_sched_up_stamp & u = g_up_buf[s][g_up_n[s]++];
    u.entry = g_cs_cur_entry; u.t0 = 0; u.t1 = 0;
    g_stamp_fn(b, &u.t0);
    return &u.t1;
}
static void ggml_backend_sched_up_end(ggml_backend_t b, int64_t * t1) {
    if (t1 != NULL && g_stamp_fn != NULL) { g_stamp_fn(b, t1); }   // t1 comes from up_begin, which tests the hook; tested here too (test-hooks-fork)
}
static void ggml_backend_sched_up_host(int64_t us) {   // an upload that blocked the host (the card's stream was drained before it)
    if (g_cs_cur_set >= 0 && g_cs_cur_entry >= 0) { g_card_buf[g_cs_cur_set][g_cs_cur_entry].up_host_us += us; }
}
// card's dense us per layer of the measurement ggml_backend_sched_card_stats summed last; returns how many (more than cap: only cap written)
int ggml_backend_sched_card_dense_fork(ggml_backend_t backend, int64_t * out, int cap) {
    std::lock_guard<std::mutex> lk(g_chain_mu);
    for (int b = 0; g_card_done >= 0 && b < GGML_SCHED_CARD_MAX_BE; b++) {
        if (g_card_be[g_card_done][b] != backend) { continue; }
        for (int i = 0; i < cap && i < (int) g_card_dense[b].size(); i++) { out[i] = g_card_dense[b][i]; }
        return (int) g_card_dense[b].size();
    }
    return 0;
}
// fork: where every card stands in the measured pass under way, into the log: for a pass that does not end (GET /moe/stats?standing=1). Asked from another thread than the one that
// computes, which may stand inside a copy or a launch: nothing here waits for it. Per card the first split that has not ended and what it waits for by its stamps; then what the
// card's backend can tell (hook ggml_backend_fork_standing_fork)
GGML_FORK_API void ggml_backend_sched_standing_fork(void) {
    const int s = g_card_live;
    if (s < 0) { GGML_LOG_WARN("standing: no measured pass is under way\n"); return; }
    const int64_t now = ggml_time_us();
    for (int b = 0; b < GGML_SCHED_CARD_MAX_BE; b++) {
        int n = 0, queued = 0, ended = 0, at = -1;
        int64_t t_end = 0;
        for (int i = 0; i < g_card_n[s]; i++) {
            const struct ggml_sched_card_stamp & c = g_card_buf[s][i];
            if (c.backend_id != b) { continue; }
            n++; queued += c.th != 0; ended += c.t1 != 0;
            t_end = std::max(t_end, c.t1);
            if (c.t1 == 0 && at < 0) { at = i; }
        }
        if (at < 0) { continue; }
        const struct ggml_sched_card_stamp & c = g_card_buf[s][at];
        GGML_LOG_WARN("standing: %s: %d of %d splits ended, %d queued; the next, %s .. %s: %s (the last end %.1f ms ago)\n", ggml_backend_name(g_card_be[s][b]), ended, n, queued, c.nf, c.nl,
                      c.th == 0 ? "not queued yet" : c.t0 == 0 ? "queued, its start not reached: the copies of its inputs wait for another card" :
                      c.tw == 0 && strstr(c.nf, "ffn_moe_cs_slots-") ? "waits for the upload of its experts" : "its kernels run", t_end ? (now - t_end) / 1e3 : 0.0);
    }
    for (int b = 0; b < GGML_SCHED_CARD_MAX_BE; b++) {
        ggml_backend_t be = g_card_be[s][b];
        ggml_backend_dev_t dev = be ? ggml_backend_get_device(be) : NULL;
        if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) { continue; }
        const auto fn = (void (*)(ggml_backend_t)) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_fork_standing_fork");
        if (fn) { fn(be); }
    }
}
static void ggml_backend_sched_card_roll(void) {   // under g_chain_mu
    if (g_card_live < 0) { return; }
    for (int i = 0; i < g_card_n[g_card_live]; i++) {
        if (g_card_buf[g_card_live][i].t1 == 0) { return; }
    }
    g_card_done = g_card_live;
    g_card_live = -1;
    g_card_gen++;
}
// The last complete measurement summed per card (returns the number of cards, 0 when there is none) and its generation.
static std::atomic<bool> g_card_all{false};
extern "C" { GGML_API void ggml_backend_sched_card_stats_all(bool on); }
void ggml_backend_sched_card_stats_all(bool on) { g_card_all.store(on, std::memory_order_relaxed); }
int ggml_backend_sched_card_stats(struct ggml_sched_card_stat * out, int cap, long * gen) {
    std::lock_guard<std::mutex> lk(g_chain_mu);
    ggml_backend_sched_card_roll();
    if (gen) { *gen = g_card_gen; }
    if (g_card_done < 0 || out == NULL) { return 0; }
    struct ggml_sched_card_stat acc[GGML_SCHED_CARD_MAX_BE] = {};
    bool in_moe[GGML_SCHED_CARD_MAX_BE] = {};
    for (auto & d : g_card_dense) { d.assign(1, 0); }
    int64_t prev_t1[GGML_SCHED_CARD_MAX_BE] = {};   // the end of the card's previous split (stamps are in issue order, which is each stream's execution order)
    // the uploads in front of each split (stream-stamped ones by their entry, plus the host-timed ones on the entry itself), and where the first one started
    std::vector<int64_t> upe(g_card_n[g_card_done], 0), up0(g_card_n[g_card_done], 0);
    for (int i = 0; i < g_up_n[g_card_done]; i++) {
        const struct ggml_sched_up_stamp & u = g_up_buf[g_card_done][i];
        if (u.entry < 0 || u.entry >= g_card_n[g_card_done] || u.t0 <= 0 || u.t1 < u.t0) { continue; }
        upe[u.entry] += u.t1 - u.t0;
        up0[u.entry]  = up0[u.entry] == 0 ? u.t0 : std::min(up0[u.entry], u.t0);
    }
    for (int i = 0; i < g_card_n[g_card_done]; i++) {
        const struct ggml_sched_card_stamp & c = g_card_buf[g_card_done][i];
        if (c.backend_id < 0 || c.backend_id >= GGML_SCHED_CARD_MAX_BE || c.t0 == 0 || c.t1 < c.t0) { continue; }
        struct ggml_sched_card_stat & a = acc[c.backend_id];
        const int64_t up_in = upe[i] + c.up_host_us;   // uploads that ran in the gap in front of this split
        if (prev_t1[c.backend_id] > 0 && c.t0 > prev_t1[c.backend_id]) {
            const int64_t gap = c.t0 - prev_t1[c.backend_id];
            (c.moe ? a.wait_moe_us : a.wait_dense_us) += gap;
            a.max_wait_us = std::max(a.max_wait_us, gap);
            // the gap by cause: its uploads (measured), then a wait for another card's result if the split reads one, else nothing was queued (host)
            const int64_t u = std::min(up_in, gap);
            a.up_wait_us += u;
            a.link_us    += u;
            (c.xin ? a.xwait_us : a.host_us) += gap - u;
        } else if (prev_t1[c.backend_id] == 0 && up_in > 0) {
            // the card's first split of the pass: its uploads ran before it, from the first of them (part of the pass, not of the time before the card started)
            const int64_t start = up0[i] > 0 ? std::min(up0[i], c.t0) : c.t0 - up_in;
            const int64_t u = std::min(up_in, c.t0 - start);
            a.up_wait_us += u;
            a.link_us    += u;
            a.first_us = a.first_us == 0 ? start : std::min(a.first_us, start);
        }
        prev_t1[c.backend_id] = c.t1;
        const int64_t tw = c.tw >= c.t0 && c.tw <= c.t1 ? c.tw : c.t0;   // no stamp: nothing was staged for this split
        a.up_wait_us += tw - c.t0;
        if (c.ut1 > c.ut0 && c.ut0 > 0) { a.link_us += c.ut1 - c.ut0; }
        if (!c.moe && in_moe[c.backend_id]) { g_card_dense[c.backend_id].push_back(0); }
        in_moe[c.backend_id] = c.moe;
        if (!c.moe) { g_card_dense[c.backend_id].back() += c.t1 - tw; }
        if (c.moe) { a.moe_us += c.t1 - tw; a.n_moe++; } else { a.dense_us += c.t1 - tw; a.n_dense++; }
        a.first_us = a.first_us == 0 ? c.t0 : std::min(a.first_us, c.t0);
        a.last_us  = std::max(a.last_us, c.t1);
    }
    // GGML_SCHED_PASS_TRACE=1 (debugging, needs the pass statistics): the timeline of 120 consecutive splits from the middle of every pass longer than those before (2: of all its splits), one line per
    // split: which card ran it, dense or expert, whether it read another card's result, when it started and ended (ms from the pass's first split) and how long the card
    // had been idle before it. It shows whether the cards run side by side or in turn, which the per-card totals cannot (the expert card waited
    // 29-36% of every pass for the helper whatever the shares).
    static int trace_left = -1;
    static long traced_gen = -1;
    static int64_t traced_us = 0;   // the longest pass shown so far
    static std::string traced_opt;
    {   // read at every pass: switched on while the server runs, the next pass is shown, whatever its length
        const char * e = getenv("GGML_SCHED_PASS_TRACE");
        const std::string o = e ? e : "";
        if (trace_left < 0 || o != traced_opt) { traced_opt = o; trace_left = atoi(o.c_str()); traced_us = 0; }
    }
    int64_t tf = 0, tl = 0;   // the pass's first split start and last split end
    for (int i = 0; trace_left > 0 && i < g_card_n[g_card_done]; i++) {
        const struct ggml_sched_card_stamp & c = g_card_buf[g_card_done][i];
        if (c.t0 > 0 && c.t1 >= c.t0) { tf = tf == 0 ? c.t0 : std::min(tf, c.t0); tl = std::max(tl, c.t1); }
    }
    if (trace_left > 0 && g_card_gen != traced_gen && g_card_n[g_card_done] > 200 && tl - tf > traced_us) {   // each pass longer than every one before it: the start's calibration and small passes come first
        traced_gen = g_card_gen;
        traced_us  = tl - tf;
        const int ne = g_card_n[g_card_done];
        int64_t pv[GGML_SCHED_CARD_MAX_BE] = {};
        const int a0 = trace_left > 1 ? 0 : ne / 2, a1 = trace_left > 1 ? ne : std::min(ne, a0 + 120);   // 2: the whole pass
        GGML_LOG_WARN("split timeline: %d splits, entries %d-%d, ms from the first split\n", ne, a0, a1 - 1);
        for (int i = 0; i < a1; i++) {
            const struct ggml_sched_card_stamp & c = g_card_buf[g_card_done][i];
            if (c.backend_id < 0 || c.backend_id >= GGML_SCHED_CARD_MAX_BE || c.t0 == 0 || c.t1 < c.t0) { continue; }
            if (i >= a0) {
                ggml_backend_dev_t d = g_card_be[g_card_done][c.backend_id] ? ggml_backend_get_device(g_card_be[g_card_done][c.backend_id]) : NULL;
                GGML_LOG_WARN("  #%d %s %s%s %.1f-%.1f (%.1f ms) idle before %.1f, queued %.1f before | %d ops: %s .. %s | reads %s\n", i, d ? ggml_backend_dev_name(d) : "?", c.moe ? "experts" : "dense", c.xin ? " (reads another card)" : "",
                        (c.t0 - tf) / 1e3, (c.t1 - tf) / 1e3, (c.t1 - c.t0) / 1e3, pv[c.backend_id] > 0 && c.t0 > pv[c.backend_id] ? (c.t0 - pv[c.backend_id]) / 1e3 : 0.0, c.th > 0 ? (c.t0 - c.th) / 1e3 : 0.0, c.nn, c.nf, c.nl, c.ni);
                if (c.ops[0]) { GGML_LOG_WARN("        ops: %s\n", c.ops); }
            }
            pv[c.backend_id] = c.t1;
        }
    }
    // GGML_SCHED_LAYER_TIME=1 (dev): each big pass's (5 s or more) expert kernel time per layer and card, from the layer number its splits' first op names carry
    // ("ffn_moe_gate-40"): which layers grow between two arms (Qwen4 14k with the MTP draft spent 8.3 s in expert kernels against 6.55 s without)
    static const bool lt_on = getenv("GGML_SCHED_LAYER_TIME") != NULL;
    static long lt_gen = -1;
    if (lt_on && g_card_gen != lt_gen) {
        int64_t f0 = 0, f1 = 0;
        for (int b = 0; b < GGML_SCHED_CARD_MAX_BE; b++) { if (acc[b].n_moe) { f0 = f0 ? std::min(f0, acc[b].first_us) : acc[b].first_us; f1 = std::max(f1, acc[b].last_us); } }
        if (f1 - f0 > 5000000) {
            lt_gen = g_card_gen;
            for (int b = 0; b < GGML_SCHED_CARD_MAX_BE; b++) {
                if (!acc[b].n_moe) { continue; }
                double ms[160] = {};
                int top = -1;
                for (int i = 0; i < g_card_n[g_card_done]; i++) {
                    const struct ggml_sched_card_stamp & c = g_card_buf[g_card_done][i];
                    if (c.backend_id != b || !c.moe || c.t0 == 0 || c.t1 < c.t0) { continue; }
                    const char * d = strrchr(c.nf, '-');
                    const int l = d ? atoi(d + 1) : -1;
                    if (l < 0 || l >= 160) { continue; }
                    const int64_t tw = c.tw >= c.t0 && c.tw <= c.t1 ? c.tw : c.t0;
                    ms[l] += (c.t1 - tw) / 1e3;
                    top = std::max(top, l);
                }
                std::string line;
                char buf[32];
                for (int l = 0; l <= top; l++) { snprintf(buf, sizeof buf, " %d:%.0f", l, ms[l]); line += buf; }
                ggml_backend_dev_t dv = g_card_be[g_card_done][b] ? ggml_backend_get_device(g_card_be[g_card_done][b]) : NULL;
                GGML_LOG_WARN("layer time %s: expert kernels per layer, ms (pass of %.1f s):%s\n", dv ? ggml_backend_dev_name(dv) : "?", (f1 - f0) / 1e6, line.c_str());
            }
        }
    }
    int n = 0;
    for (int b = 0; b < GGML_SCHED_CARD_MAX_BE && n < cap; b++) {
        if (acc[b].n_dense + acc[b].n_moe == 0) { continue; }
        acc[b].backend = g_card_be[g_card_done][b];
        out[n++] = acc[b];
    }
    return n;
}

void ggml_backend_set_split_callback(ggml_backend_split_cb_t cb, void * user_data) {
    g_split_cb = cb;
    g_split_ud = user_data;
}

// fork: the decode bell. The bells of a split are served on this thread, which gets the split before its graph is launched; the launching thread waits for it
// behind the launch. Not by the launching thread behind the launch: a kernel that waits for the host holds its stream, a CUDA stream queues 1022 calls behind a
// running kernel and the next call blocks until that kernel ends (fork/bench/launchblock.cu). A graph's first call is launched kernel by kernel (its CUDA graph
// is captured from the second call on): Qwen3.8 UD-IQ4_XS, about 1500 kernels a card, stood in cuLaunchKernel behind the first rows kernel with a missing
// pick, whose rows were to come once that launch had returned (OLMoE's 500 kernels a card fitted the queue, so its rows never showed it).
// The thread sleeps between splits: it is woken before the launch, and the first bell rings only after the launch and the layer's attention.
static ggml_backend_split_bell_cb_t g_split_bell_cb = NULL;
static void *                       g_split_bell_ud = NULL;
static ggml_backend_split_bell_cb_t g_split_bell_arm_cb = NULL;   // fork: on this thread, before the launch of a split with bells (llama-moecache-fork.cpp bell_split_arm)

// fork: where the scheduler thread's time goes in big graphs (one line every 8 of them, the decode's 1000-split graphs): launches, waits for the bell thread
static int64_t g_sched_tl_fork = 0, g_sched_tb_fork = 0;
struct ggml_sched_bell_thread {
    std::thread             thread;
    std::mutex              mu;
    std::condition_variable cv;
    uint32_t                posted = 0;        // splits handed over (under mu)
    std::atomic<uint32_t>   done{0};           // splits served
    bool                    quit   = false;
    ggml_backend_t          backend = nullptr; // the split handed over last
    struct ggml_cgraph *    graph   = nullptr;

    void run() {
        for (uint32_t seen = 0; ; ) {
            ggml_backend_t b; struct ggml_cgraph * g;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return posted != seen || quit; });
                if (quit) { return; }
                b = backend; g = graph;
            }
            seen++;
            g_split_bell_cb(b, g, g_split_bell_ud);
            done.store(seen);
        }
    }
    void post(ggml_backend_t b, struct ggml_cgraph * g) {
        {
            std::lock_guard<std::mutex> lk(mu);
            backend = b; graph = g; posted++;
        }
        cv.notify_one();
    }
    void wait() const { while (done.load() != posted) { GGML_BELL_PAUSE(); } }   // only the posting thread calls it: posted is its own
};
static ggml_sched_bell_thread * g_bell_thread = nullptr;
// fork: the launch of the split the bell thread serves failed, and what it had launched has ended: no further bell of it rings (the host's wait reads it,
// src/llama-bellwait-fork.h). Set and cleared by the thread that launches, around its wait for the bell thread.
static std::atomic<int> g_bell_cancel_fork{0};
GGML_FORK_API void ggml_backend_set_split_bell_arm_callback_fork(ggml_backend_split_bell_cb_t cb) { g_split_bell_arm_cb = cb; }
GGML_FORK_API int ggml_backend_sched_bell_cancelled_fork(void) { return g_bell_cancel_fork.load(std::memory_order_relaxed); }

static bool ggml_sched_split_has_bell(const struct ggml_cgraph * g) {
    for (int i = 0; i < g->n_nodes; ++i) { if (g->nodes[i]->op == GGML_OP_MOE_BELL) { return true; } }
    return false;
}

// fork: what is done around a card's graph for the expert cache, one path for the scheduler's split and for a piece of a matrix split
// (ggml-matrix-split-fork.cpp). The steps asked for run in this order:
//   1  the cache's tables are flushed and its uploads published before the card's graph (g_split_cb)
//   2  a graph with bells: the host's ring counts start and the bell thread gets the graph, before the launch
//   4  the launch
//   8  the caller launched the graph itself, with the status given in `launched`
//   16 every bell of the graph is served
// A failed launch (4 or 8) of a graph with bells: what it had launched ends, then the bell thread is told to stop waiting; it stays told until step 16.
// Returns the launch's status.
GGML_FORK_API enum ggml_status ggml_backend_split_steps_fork(ggml_backend_t backend, struct ggml_cgraph * graph, int steps, enum ggml_status launched) {
    if ((steps & 1) && g_split_cb && ggml_backend_dev_type(ggml_backend_get_device(backend)) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        g_split_cb(backend, g_split_ud);
    }
    const bool bells = (steps & (2 | 4 | 8)) && g_split_bell_cb && ggml_sched_split_has_bell(graph);
    if ((steps & 2) && bells) {
        if (!g_bell_thread) { g_bell_thread = new ggml_sched_bell_thread; g_bell_thread->thread = std::thread([] { g_bell_thread->run(); }); }
        if (g_split_bell_arm_cb) { g_split_bell_arm_cb(backend, graph, g_split_bell_ud); }   // nothing of the split has rung: the host's ring counts start here
        g_bell_thread->post(backend, graph);
    }
    if (steps & 4) {
        const int64_t tl0 = ggml_time_us();
        launched = ggml_backend_graph_compute_async(backend, graph);
        g_sched_tl_fork += ggml_time_us() - tl0;
    }
    if ((steps & (4 | 8)) && bells && launched != GGML_STATUS_SUCCESS) {
        // fork: the launch failed: the bells behind the point where it stopped never ring. What it had launched ends first (the bell thread serves
        // those layers meanwhile), then the bell thread is told to stop waiting. It waited its 10 s for layer 0 and aborted the process ("bell: a
        // layer never rang") where the caller was to grow CUDA's room and run the call again: the CUDA backend's guard for a kernel that loads on
        // its first use had found 13 MiB free before a 4-token verify graph (Qwen3.8 Flash Next with its MTP draft at depth 3)
        ggml_backend_synchronize(backend);
        g_bell_cancel_fork.store(1);
    }
    if ((steps & 16) && g_bell_thread) {
        const int64_t tw0 = ggml_time_us();
        g_bell_thread->wait();
        g_sched_tb_fork += ggml_time_us() - tw0;
        g_bell_cancel_fork.store(0);
    }
    return launched;
}

void ggml_backend_set_split_bell_callback(ggml_backend_split_bell_cb_t cb, void * user_data) {
    if (!cb && g_bell_thread) {   // no split is under way here
        { std::lock_guard<std::mutex> lk(g_bell_thread->mu); g_bell_thread->quit = true; }
        g_bell_thread->cv.notify_one();
        g_bell_thread->thread.join();
        delete g_bell_thread;
        g_bell_thread = nullptr;
    }
    g_split_bell_cb = cb;
    g_split_bell_ud = user_data;
}

void ggml_backend_set_moe_fill_callback(ggml_backend_moe_fill_cb_t cb, void * user_data) {
    g_moe_fill_cb = cb;
    g_moe_fill_ud = user_data;
}

// the expert-copy code (sched_copy_experts in llama-context.cpp) asks the registered MoE cache through these
bool ggml_backend_moe_src(const struct ggml_tensor * weight, int32_t expert, ggml_backend_dev_t dev, const void ** data, ggml_backend_buffer_t * buffer) {
    return g_moe_src_cb && g_moe_src_cb(weight, expert, dev, data, buffer, g_moe_src_ud);
}

bool ggml_backend_moe_fill(const struct ggml_tensor * weight, int32_t expert, ggml_backend_dev_t dev, void ** data, ggml_backend_buffer_t * buffer) {
    return g_moe_fill_cb && g_moe_fill_cb(weight, expert, dev, data, buffer, g_moe_fill_ud);
}

void ggml_backend_tensor_copy_n(const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    if (n_tensors == 0) {
        return;
    }

    for (size_t i = 0; i < n_tensors; ++i) {
        GGML_ASSERT(ggml_are_same_layout(srcs[i], dsts[i]) && "cannot copy tensors with different layouts");
    }

    ggml_backend_buffer_t buf = dsts[0]->view_src ? dsts[0]->view_src->buffer : dsts[0]->buffer;
    bool same_buft = true;
    for (size_t i = 0; i < n_tensors; ++i) {
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        if (dst_buf->buft != buf->buft) {
            same_buft = false;
            break;
        }
    }

    // if cpy_tensor_n returns false, it must not have performed any copies
    if (same_buft && buf->iface.cpy_tensor_n != NULL) {
        if (buf->iface.cpy_tensor_n(buf, srcs, dsts, n_tensors)) {
            return;
        }
    }

    if (!same_buft) {
        std::vector<std::vector<size_t>> groups;
        ggml_backend_tensor_buft_groups(n_tensors, [&](size_t i) {
            return dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        }, groups);

        for (size_t g = 0; g < groups.size(); g++) {
            std::vector<const ggml_tensor *> g_srcs;
            std::vector<ggml_tensor *> g_dsts;
            g_srcs.reserve(groups[g].size());
            g_dsts.reserve(groups[g].size());

            for (size_t i : groups[g]) {
                g_srcs.push_back(srcs[i]);
                g_dsts.push_back(dsts[i]);
            }

            ggml_backend_tensor_copy_n(g_srcs.data(), g_dsts.data(), g_srcs.size());
        }
        return;
    }

    for (size_t i = 0; i < n_tensors; ++i) {
        ggml_backend_tensor_copy(srcs[i], dsts[i]);
    }
}

// fork: the one door to a backend's async tensor copy. One side in host memory: the device side's stream reads or writes those bytes later (hazard map).
// false: nothing was queued, the caller copies blocking
static bool ggml_backend_cpy_tensor_async_hz(ggml_backend_t backend_src, ggml_backend_t backend_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    if (backend_dst->iface.cpy_tensor_async == NULL) { return false; }
    const bool hs = src->buffer && ggml_backend_buffer_is_host(src->buffer), hd = dst->buffer && ggml_backend_buffer_is_host(dst->buffer);
    ggml_hz_op hz_s(hs && !hd ? backend_dst : NULL, src->data, ggml_nbytes(src), false);
    ggml_hz_op hz_d(hd && !hs ? backend_src : NULL, dst->data, ggml_nbytes(dst), true);
    if (backend_dst->iface.cpy_tensor_async(backend_src, backend_dst, src, dst)) {
        ggml_oc_tensor(backend_src, src, 0, ggml_nbytes(src), false, src->name);
        GGML_OC(join(backend_dst, backend_src));   // a copy between two queues carries its own fence
        ggml_oc_tensor(backend_dst, dst, 0, ggml_nbytes(dst), true, dst->name);
        return true;
    }
    hz_s.cancel(); hz_d.cancel();
    return false;
}

void ggml_backend_tensor_copy_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_EV_SCOPE(GGML_EV_COPY, "tensor_copy_async", (int64_t) ggml_nbytes(src));
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    GGML_ASSERT(backend_dst);
    ggml_backend_fork_pool_access(dst, dst->data, ggml_nbytes(dst), "tensor_copy_async");
    if (ggml_backend_cpy_tensor_async_hz(backend_src, backend_dst, src, dst)) {
        return;
    }

    // an async copy would normally happen after all the queued operations on both backends are completed
    // to simulate the same behavior, we need to synchronize both backends first, and do a blocking copy
    ggml_backend_synchronize(backend_src);
    ggml_backend_synchronize(backend_dst);
    ggml_backend_tensor_copy(src, dst);
}

// events

ggml_backend_event_t ggml_backend_event_new(ggml_backend_dev_t device) {
    // null device is allowed for the transition period to the device interface
    if (device == NULL || device->iface.event_new == NULL) {
        return NULL;
    }
    return device->iface.event_new(device);
}

void ggml_backend_event_free(ggml_backend_event_t event) {
    if (event == NULL) {
        return;
    }
    { std::lock_guard<std::mutex> lk(g_hz_ev_mu); ggml_hz().at.erase(event); }   // fork (hazard map)
    GGML_OC(forget_event(event));
    event->device->iface.event_free(event->device, event);
}

void ggml_backend_event_record(ggml_backend_event_t event, ggml_backend_t backend) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_record != NULL);

    // fork (hazard map): the event ends the backend's batch of copies; a host wait for it later says they ran
    const uint64_t hz_seq = g_hz.close(backend);
    backend->iface.event_record(backend, event);
    GGML_OC(record(event, backend));
    { std::lock_guard<std::mutex> lk(g_hz_ev_mu); ggml_hz().at[event] = { backend, hz_seq }; }
}

void ggml_backend_event_synchronize(ggml_backend_event_t event) {
    GGML_ASSERT(event);
    GGML_ASSERT(event->device->iface.event_synchronize);

    // fork (hazard map): what was queued on the event's backend before its record has run: those copies leave the map
    std::pair<ggml_backend_t, uint64_t> hz_at = { NULL, 0 };
    if (g_hz.n.load(std::memory_order_acquire) != 0) {
        std::lock_guard<std::mutex> lk(g_hz_ev_mu);
        auto it = ggml_hz().at.find(event);
        if (it != ggml_hz().at.end()) { hz_at = it->second; }
    }
    event->device->iface.event_synchronize(event->device, event);
    GGML_OC(wait(NULL, event));
    if (hz_at.first != NULL) { g_hz.passed(hz_at.first, hz_at.second); }
}

void ggml_backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_wait != NULL);

    backend->iface.event_wait(backend, event);
    GGML_OC(wait(backend, event));
}

static void ggml_backend_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * cgraph, struct ggml_backend_graph_optimize_params * params) {
    GGML_ASSERT(backend);
    if (backend->iface.graph_optimize != NULL) {
        backend->iface.graph_optimize(backend, cgraph, params);
    }
}

// Backend device

const char * ggml_backend_dev_name(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_name(device);
}

const char * ggml_backend_dev_description(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_description(device);
}

static void (*g_nan_hook_fork)(void) = nullptr;
extern "C" { GGML_API void ggml_sched_set_nan_hook_fork(void (*fn)(void)) { g_nan_hook_fork = fn; } }
// --moe ledger=2 (led_split_cb in llama-moecache-fork.cpp): each split's graph right before it runs, for a line per pool range a node reads or writes
static void (*g_split_hook_fork)(ggml_backend_t, struct ggml_cgraph *, int, int, uint64_t) = nullptr;
// fork, --moe ledger: every copy the CUDA backend queues into a card, when its stream reaches it and when it ends (ggml_cuda_dma, led_dma in llama-moecache-fork.cpp)
extern "C" {
    typedef void (*ggml_backend_dma_hook_t)(int device, const void * dst, size_t bytes, const char * who, int done);
    GGML_API void ggml_backend_set_dma_hook_fork(ggml_backend_dma_hook_t fn);
    GGML_API ggml_backend_dma_hook_t ggml_backend_dma_hook_fork(void);
}
static std::atomic<ggml_backend_dma_hook_t> g_dma_hook{nullptr};
void ggml_backend_set_dma_hook_fork(ggml_backend_dma_hook_t fn) { g_dma_hook.store(fn); }
ggml_backend_dma_hook_t ggml_backend_dma_hook_fork(void) { return g_dma_hook.load(std::memory_order_relaxed); }
extern "C" { GGML_API void ggml_sched_set_split_hook_fork(void (*fn)(ggml_backend_t, struct ggml_cgraph *, int, int, uint64_t)) { g_split_hook_fork = fn; } }   // the block form: GGML_API may expand to "extern", invalid after extern "C" on the same declaration

void ggml_backend_dev_memory(ggml_backend_dev_t device, size_t * free, size_t * total) {
    GGML_ASSERT(device);
    device->iface.get_memory(device, free, total);
    *free -= std::min(*free, ggml_backend_sim_vram_off(device, *free));   // --moe sim-vram: what the simulated card has free
    *free += ggml_backend_pool_left_fork(device);   // fork: the free run of the card's open pool is room for the next buffer
}

enum ggml_backend_dev_type ggml_backend_dev_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_type(device);
}

void ggml_backend_dev_get_props(ggml_backend_dev_t device, struct ggml_backend_dev_props * props) {
    GGML_ASSERT(device);
    memset(props, 0, sizeof(*props));
    device->iface.get_props(device, props);
}

ggml_backend_reg_t ggml_backend_dev_backend_reg(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->reg;
}

ggml_backend_t ggml_backend_dev_init(ggml_backend_dev_t device, const char * params) {
    GGML_ASSERT(device);
    return device->iface.init_backend(device, params);
}

ggml_backend_buffer_type_t ggml_backend_dev_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_buffer_type(device);
}

ggml_backend_buffer_type_t ggml_backend_dev_host_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    if (device->iface.get_host_buffer_type == NULL) {
        return NULL;
    }

    return device->iface.get_host_buffer_type(device);
}

ggml_backend_buffer_t ggml_backend_dev_buffer_from_host_ptr(ggml_backend_dev_t device, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_ASSERT(device);
    return device->iface.buffer_from_host_ptr(device, ptr, size, max_tensor_size);
}

bool ggml_backend_dev_supports_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    return device->iface.supports_op(device, op);
}

bool ggml_backend_dev_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(device);
    return device->iface.supports_buft(device, buft);
}

bool ggml_backend_dev_offload_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    if (device->iface.offload_op != NULL) {
        return device->iface.offload_op(device, op);
    }

    return false;
}

// Backend (reg)

const char * ggml_backend_reg_name(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_name(reg);
}

size_t ggml_backend_reg_dev_count(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_device_count(reg);
}

ggml_backend_dev_t ggml_backend_reg_dev_get(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(reg);
    return reg->iface.get_device(reg, index);
}

void * ggml_backend_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_ASSERT(reg);
    if (!reg->iface.get_proc_address) {
        return NULL;
    }
    return reg->iface.get_proc_address(reg, name);
}

// multi-buffer buffer

struct ggml_backend_multi_buffer_context {
    ggml_backend_buffer_t * buffers;
    size_t n_buffers;
};

static void ggml_backend_multi_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_free(ctx->buffers[i]);
    }

    free(ctx->buffers);
    free(ctx);
}

static void ggml_backend_multi_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_clear(ctx->buffers[i], value);
    }
}

static const struct ggml_backend_buffer_i ggml_backend_multi_buffer_i = {
    /* .free_buffer     = */ ggml_backend_multi_buffer_free_buffer,
    /* .get_base        = */ NULL,
    /* .init_tensor     = */ NULL,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ NULL,
    /* .get_tensor      = */ NULL,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_multi_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

ggml_backend_buffer_t ggml_backend_multi_buffer_alloc_buffer(ggml_backend_buffer_t * buffers, size_t n_buffers) {
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) malloc(sizeof(struct ggml_backend_multi_buffer_context));
    ctx->n_buffers = n_buffers;
    ctx->buffers = (ggml_backend_buffer_t *) malloc(n_buffers * sizeof(ggml_backend_buffer_t));

    GGML_ASSERT(ctx->buffers != NULL);

    size_t total_size = 0;
    for (size_t i = 0; i < n_buffers; i++) {
        ctx->buffers[i] = buffers[i];
        total_size += ggml_backend_buffer_get_size(buffers[i]);
    }

    return ggml_backend_buffer_init(buffers[0]->buft, ggml_backend_multi_buffer_i, ctx, total_size);
}

bool ggml_backend_buffer_is_multi_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->iface.free_buffer == ggml_backend_multi_buffer_free_buffer;
}

void ggml_backend_multi_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    GGML_ASSERT(ggml_backend_buffer_is_multi_buffer(buffer));
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_set_usage(ctx->buffers[i], usage);
    }
}

// a view whose rows sit far apart (a layer's K or V inside the token-major KV record: one row per cell, the other layers' rows in between): its byte span is several times
// the bytes it holds. Copying such a view with its own strides moves, and allocates on the other card, the whole span.
static bool ggml_backend_tensor_is_gappy(const struct ggml_tensor * t) {
    if (ggml_is_contiguous(t) || t->nb[0] != ggml_type_size(t->type)) { return false; }
    return ggml_nbytes(t) > 2*ggml_row_size(t->type, t->ne[0])*ggml_nrows(t);
}

// creates a copy of the tensor with the same memory layout (a compact one, rows only, for a gappy view: the consumers read the copy through its own strides)
static struct ggml_tensor * ggml_dup_tensor_layout(struct ggml_context * ctx, const struct ggml_tensor * tensor) {
    struct ggml_tensor * dup = ggml_dup_tensor(ctx, tensor);
    if (ggml_backend_tensor_is_gappy(tensor)) {
        return dup;
    }
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        dup->nb[i] = tensor->nb[i];
    }
    return dup;
}

static bool ggml_is_view_op(enum ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

// scheduler

#ifndef GGML_SCHED_MAX_BACKENDS
#define GGML_SCHED_MAX_BACKENDS 16
#endif

#ifndef GGML_SCHED_MAX_SPLIT_INPUTS
#define GGML_SCHED_MAX_SPLIT_INPUTS 30
#endif

#ifndef GGML_SCHED_MAX_COPIES
#define GGML_SCHED_MAX_COPIES 4
#endif

struct ggml_backend_sched_split {
    int backend_id;
    int i_start;
    int i_end;
    struct ggml_tensor ** inputs;
    int n_inputs;
    int inputs_capacity;
    // graph view of this split
    struct ggml_cgraph graph;
    // fork: the node the split was cut at (its first node before any backend's graph_optimize). Every scheduler lookup that names a split (the cstream upload
    // wait, the staged MUL_MAT_ID upload, its id range, the traces) reads this, never the graph's current first node: a reorder moved that one and the
    // wait for the layer's expert uploads was skipped (NaN, Qwen3.8 at 8 GB, b18685)
    struct ggml_tensor * head;
    // fork: ggml_backend_sched_node_max_dev's values for this split, valid while the split keeps the uid they were computed for: the most scratch its nodes
    // take on its own card, and per source backend the most the copy of one of its inputs takes there
    uint64_t node_max_uid;
    void   * node_max_fn;
    size_t   node_max_val;
    uint64_t copy_max_uid;
    void   * copy_max_fn;
    size_t   copy_max_val[GGML_SCHED_MAX_BACKENDS];
};

#ifndef GGML_SCHED_MAX_PREFETCH_SLOTS
// fork: the most staging slots a ring can have (pf-slots up to 15 = five layers of three expert tensors). The limit is only the size of the tables: 4
// silently capped pf-slots=6. Two layers (6) is what the tests use; a deeper ring was tried because in the multi-GPU prompt split a card's slots are
// released only behind its hand-offs (nsys, Qwen3.8-Flash-Next 3k tokens, dense split: the x16's copy engine busy 30 of every 42 ms, waiting on slot
// releases) and LOST on x16 + x4: pf-slots=12 gave 1201-1279 prompt tokens/s against 1290-1394 with 6 (four passes each; the extra slots are pool blocks
// that otherwise hold experts the staging fill copies on the card). Left open for links where the upload is not what a pass waits for.
#define GGML_SCHED_MAX_PREFETCH_SLOTS 16
#endif

#ifndef GGML_SCHED_MAX_PF_RINGS
#define GGML_SCHED_MAX_PF_RINGS 4
#endif
// Prefetch state of ONE card: expert tensors of its splits are uploaded on `backend` (a second instance of the card, its own stream) into `n_slots` staging slots
// while the card computes the previous split. Each card that computes expert matmuls has its own ring: the multi-GPU prompt split gives every card a half of
// the experts, and a ring for one card only left the other card's half on the slow path (read ids, sync, copy, compute, strictly in turn).
// fork: the pinned chunks a direct read lands in, one set per card. An upload from pinned memory is queued and returns, so a chunk is taken again only when its event says the copy is done.
#define GGML_SCHED_RD_CHUNKS 16
#define GGML_SCHED_RD_CHUNK  ((size_t) 32 << 20)
#define GGML_SCHED_RD_SLOT   (GGML_SCHED_RD_CHUNK + 3*4096)   // the block grid on both sides, and the alignment of the start
struct sched_rd_ring {
    ggml_backend_dev_t    dev;
    ggml_backend_buffer_t buf;
    ggml_backend_event_t  ev[GGML_SCHED_RD_CHUNKS];
    bool                  used[GGML_SCHED_RD_CHUNKS];
    int                   next;
    int                   n;      // chunks it has: GGML_SCHED_RD_CHUNKS, fewer when host memory was short at its first read
};

struct sched_pf_ring {
    ggml_backend_dev_t      dev;
    int                     n_slots;                 // 0 = off for this card
    int                     cur;
    ggml_backend_t          backend;
    ggml_backend_event_t    ready[GGML_SCHED_MAX_PREFETCH_SLOTS];   // upload done
    ggml_backend_event_t    free [GGML_SCHED_MAX_PREFETCH_SLOTS];   // compute that read the slot done
    ggml_backend_event_t    rows;                    // the rows of other cards that the split launched last reads have arrived (dense weights go behind them)
    ggml_backend_buffer_t   buf  [GGML_SCHED_MAX_PREFETCH_SLOTS];   // slot buffers the scheduler owns
    size_t                  buf_size;
    ggml_backend_buffer_t   region_buf;              // host-provided region: slot i = region_off + i * region_slot
    size_t                  region_off;
    size_t                  region_cap;
    bool                    region_only;             // staging slots only from the region: no region that fits = no prefetch for this card
};

struct ggml_backend_sched {
    bool is_reset; // true if the scheduler has been reset since the last graph split
    bool is_alloc;

    // fork: prefetch overlap (--prefetch-experts-slots): while split i computes, the full expert tensor of split i+1 (+lookahead) is uploaded into a
    // staging slot on a second stream of the same device, so a streamed prompt pass costs max(upload, compute) per layer instead of their sum.
    // Slots are buffers the scheduler allocates, or, when the host sets a region (ggml_backend_sched_set_prefetch_region), ranges inside a buffer it owns
    // (the expert cache lends them). Removed by the #29943 merge, ported back here onto the callback-copy loop.
    struct sched_pf_ring    prefetch_ring[GGML_SCHED_MAX_PF_RINGS];   // one staging ring per card that runs expert matmuls (its own stream, events, slots, lent region)
    int                     prefetch_n_rings;
    struct sched_rd_ring    rd_ring[GGML_SCHED_MAX_PF_RINGS];   // fork: --moe read-direct, ggml_backend_sched_upload_weight
    int                     rd_n_rings;
    bool                    dense_pf;                // fork: the rings stage dense weights too (--moe dense-prefetch)
    bool                    dense_guess;             // fork: a card's buffer for them was taken before its seconds were known (ggml_backend_sched_dense_known_fork)
    bool                    land_ahead;              // fork: what a card reads from another one lands beside its kernels, for memory that is taken one or two splits longer
    bool                    land_placed;             // the placed graph has that memory
    int                     prefetch_n_slots;        // configured number of slots per ring (0 = off); a ring drops to fewer when memory is short
    size_t                  prefetch_slot_bytes;     // largest staged expert tensor (padded), set while splits are scanned
    int n_backends;

    ggml_backend_t backends[GGML_SCHED_MAX_BACKENDS];
    ggml_backend_buffer_type_t bufts[GGML_SCHED_MAX_BACKENDS];
    ggml_gallocr_t galloc;

    // hash map of the nodes in the graph
    struct ggml_hash_set  hash_set;
    int                 * hv_tensor_backend_ids; // [hash_set.size]
    struct ggml_tensor ** hv_tensor_copies;      // [hash_set.size][n_backends][n_copies]
    bool                * hv_tensor_used;        // [hash_set.size] read across backends by a node that is computed

    int * node_backend_ids; // [graph_size]
    int * leaf_backend_ids; // [graph_size]

    int * prev_node_backend_ids; // [graph_size]
    int * prev_leaf_backend_ids; // [graph_size]

    // copy of the graph with modified inputs
    struct ggml_cgraph graph;

    // graph splits
    struct ggml_backend_sched_split * splits;
    int n_splits;
    int splits_capacity;
    size_t max_splits;       // bound the context and id arrays were sized for (see ggml_backend_sched_new)

    // pipeline parallelism support
    int n_copies;
    int cur_copy;
    int next_copy;
    ggml_backend_event_t events[GGML_SCHED_MAX_BACKENDS][GGML_SCHED_MAX_COPIES];
    ggml_backend_event_t h2d_ev[GGML_SCHED_MAX_BACKENDS];    // fork: per backend, the point of its stream right behind the last upload from the CPU's graph memory (h2d_pending): a CPU split waits for it, not for the whole card
    ggml_backend_event_t tail_ev[GGML_SCHED_MAX_BACKENDS];   // fork: per backend, marks the tail of its stream for a device-side wait before a cross-card input copy (see ggml_backend_sched_copy_input)
    uint32_t xcopy_touched;                                  // fork: bit b = a copy between two GPUs was just queued with backend b as its source or destination (read and cleared by the split loop)
    uint32_t xcopy_src;                                      // fork: the same, source cards only (the stamp behind a card's hand-off, see ggml_sched_chain_stat)
    uint32_t h2d_pending;                                    // fork: bit b = an upload from the CPU's graph memory is queued on backend b's stream and may not have run yet (ggml_backend_sched_copy_input); the next CPU split waits for it
    // fork (bug-log 29): the host ranges of the inputs this scheduler uploaded async (host memory the caller writes: positions, the layer-major state rows, masks,
    // a CPU split's outputs). The caller's next set of inputs asks the hazard map about exactly these (ggml_backend_sched_inputs_settle_fork). NULL until the first
    std::vector<std::pair<const void *, size_t>> * in_host;
    bool     replan_nosync;                                  // fork: this graph was placed by a re-plan without a drain (bug-log 65): its input copies may sit on bytes the cards' previous graph still uses
    int      prev_copy;                                      // fork: the copy index of the graph before (its last split's event on a card is that card's tail of it)
    uint32_t prev_waited;                                    // fork: bit b = this graph has host-waited for card b's previous graph (a blocking write after a re-plan without a drain)
    uint32_t ev_waited;                                      // fork: bit b = this graph has host-waited for events[b][cur_copy] (pipeline): the user inputs of b's later splits go in without a wait (ggml_backend_sched_first_wait)
    // fork: the fence ledger (ggml-fence-ledger-fork.h): this scheduler's placement per backend (ggml_backend_sched_set_external_buffer) and the event behind
    // its last graph there; fl_claimed: the backends this graph claimed (their fence is recorded at its end)
    ggml_backend_buffer_t fl_buf[GGML_SCHED_MAX_BACKENDS];
    size_t                fl_off[GGML_SCHED_MAX_BACKENDS];
    size_t                fl_cap[GGML_SCHED_MAX_BACKENDS];
    ggml_backend_event_t  fl_ev[GGML_SCHED_MAX_BACKENDS];
    uint32_t              fl_claimed;
    struct ggml_tensor ** graph_inputs;
    int n_graph_inputs;
    int graph_inputs_capacity;

    struct ggml_context * ctx;

    ggml_backend_sched_eval_callback callback_eval;
    void * callback_eval_user_data;

    ggml_backend_sched_copy_callback callback_copy;
    void * callback_copy_user_data;

    ggml_backend_sched_realloc_callback callback_realloc;
    void * callback_realloc_user_data;

    char * context_buffer;
    size_t context_buffer_size;

    bool op_offload;

    int debug;

    // graph size of the current and the previous scheduling, used by the realloc callback and for debugging
    // graph reallocations [GGML_SCHED_DEBUG_REALLOC]
    // ref: https://github.com/ggml-org/llama.cpp/pull/17617
    int graph_size;
    int prev_graph_size;

    size_t nodes_capacity; // size of node_backend_ids, leaf_backend_ids and their prev_ copies

    int debug_realloc;

    // inputs of the next split read from the backend of the current split before it computes, see ggml_backend_sched_prefetch_inputs
    ggml_backend_event_t prefetch_events[GGML_SCHED_MAX_BACKENDS]; // created on first use, NULL if the backend has no events
    bool                 prefetch_tried [GGML_SCHED_MAX_BACKENDS];

    // backends that take host inputs with set_tensor_async, see ggml_backend_dev_caps
    // fork: not read. ggml_backend_sched_copy_input queues host inputs on the card's own stream itself (user inputs, h2d_pending) and does not drain the card after a split's copies
    bool fast_async_host_input[GGML_SCHED_MAX_BACKENDS];
    struct ggml_tensor * prefetched[GGML_SCHED_MAX_SPLIT_INPUTS];
    int n_prefetched;
    int prefetch_split;     // the split that reads the prefetched inputs
    int prefetch_backend_id; // the backend that copies them
};

#define hash_id(tensor) ggml_hash_find_or_insert(&sched->hash_set, tensor)
#define tensor_backend_id(tensor) sched->hv_tensor_backend_ids[hash_id(tensor)]
#define tensor_id_copy(id, backend_id, copy_id) sched->hv_tensor_copies[(id) * sched->n_backends * sched->n_copies + (backend_id) * sched->n_copies + (copy_id)]
#define tensor_copy(tensor, backend_id, copy_id) tensor_id_copy(hash_id(tensor), backend_id, copy_id)

static void ggml_backend_sched_split_inputs_grow(struct ggml_backend_sched_split * split) {
    int new_cap = GGML_SCHED_MAX_SPLIT_INPUTS;
    if (split->inputs_capacity > 0) {
        new_cap = 2*split->inputs_capacity;
        GGML_LOG_DEBUG("%s: increasing split inputs capacity from %d to %d\n", __func__, split->inputs_capacity, new_cap);
    }
    auto * pnew = (struct ggml_tensor **) realloc((void *) split->inputs, new_cap * sizeof(struct ggml_tensor *));
    if (pnew == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, new_cap * sizeof(struct ggml_tensor *));
        GGML_ABORT("failed to grow split inputs container");
    }
    split->inputs = pnew;
    split->inputs_capacity = new_cap;
}

static void ggml_backend_sched_graph_inputs_grow(ggml_backend_sched_t sched) {
    int new_cap = GGML_SCHED_MAX_SPLIT_INPUTS;
    if (sched->graph_inputs_capacity > 0) {
        new_cap = 2*sched->graph_inputs_capacity;
        GGML_LOG_DEBUG("%s: increasing graph inputs capacity from %d to %d\n", __func__, sched->graph_inputs_capacity, new_cap);
    }
    auto * pnew = (struct ggml_tensor **) realloc((void *) sched->graph_inputs, new_cap * sizeof(struct ggml_tensor *));
    if (pnew == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, new_cap * sizeof(struct ggml_tensor *));
        GGML_ABORT("failed to grow graph inputs container");
    }
    sched->graph_inputs = pnew;
    sched->graph_inputs_capacity = new_cap;
}

// returns the priority of the backend, lower id is higher priority
static int ggml_backend_sched_backend_id(ggml_backend_sched_t sched, ggml_backend_t backend) {
    for (int i = 0; i < sched->n_backends; i++) {
        if (sched->backends[i] == backend) {
            return i;
        }
    }
    return -1;
}

static int ggml_backend_sched_backend_from_buffer(ggml_backend_sched_t sched, const struct ggml_tensor * tensor, const struct ggml_tensor * op) {
    ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    if (buffer == NULL) {
        return -1;
    }

    // find highest prio backend that supports the buffer type and the op
    for (int i = 0; i < sched->n_backends; i++) {
        if (ggml_backend_supports_buft(sched->backends[i], buffer->buft) &&
            ggml_backend_supports_op(sched->backends[i], op)) {
            return i;
        }
    }

#ifndef NDEBUG
    GGML_LOG_DEBUG("%s: warning: no backend supports op %s with a weight with buffer type %s used in tensor %s, the weight will need to be copied\n",
        __func__, ggml_op_desc(tensor), ggml_backend_buffer_name(buffer), tensor->name);
#endif

    return -1;
}

#if 0
#define GGML_SCHED_MAX_SPLITS_DEBUG 4096
static char causes[GGML_DEFAULT_GRAPH_SIZE*16 + GGML_SCHED_MAX_SPLITS_DEBUG*GGML_SCHED_MAX_SPLIT_INPUTS][128]; // debug only
#define SET_CAUSE(node, ...) sprintf(causes[hash_id(node)], __VA_ARGS__)
#define GET_CAUSE(node) causes[hash_id(node)]
#else
#define SET_CAUSE(node, ...)
#define GET_CAUSE(node) ""
#endif

// returns the backend that should be used for the node based on the current locations
// fork: a graph input as the scheduler must treat it: the tensor flagged GGML_TENSOR_FLAG_INPUT, or a view of one, through any chain of views. The dense split cuts
// the attention mask and the KV row indices per card with views (ds_rows in llama-graph.cpp); the flag lives only on the original, so the checks that read the
// flag alone took every slice for a computed tensor: its copy drained the destination card on the host (16 drains of ~240 ms in one 12k-token pass of
// Qwen3.8-Flash-Next, 3.85 s of 8.2 s) while the one-card graph, reading the flagged tensor itself, never did. Every check of the flag goes through here.
// fork (bug-log 29, class: an async upload whose host source the caller rewrites): an async upload of an input from host memory was queued. The copy itself is in
// the hazard map (ggml_backend_tensor_set_async); the scheduler keeps the range so the caller's next set of inputs, written through raw pointers, asks about it
static void ggml_backend_sched_in_mark(ggml_backend_sched_t sched, const struct ggml_tensor * input) {
    if (sched->in_host == NULL) { sched->in_host = new std::vector<std::pair<const void *, size_t>>(); }
    for (const auto & r : *sched->in_host) { if (r.first == input->data && r.second == ggml_nbytes(input)) { return; } }
    sched->in_host->push_back({ input->data, ggml_nbytes(input) });
}
// the split's input copies are queued: one event per backend behind the copies it got (the fence a writer of their host sources waits for)
static void ggml_backend_sched_in_record(ggml_backend_sched_t sched) {
    for (int b = 0; b < sched->n_backends; b++) { ggml_hz_record(sched->backends[b]); }
}
static std::atomic<int64_t> g_in_settle_n{0}, g_in_settle_us{0};
// before the caller writes a graph's inputs (llm_graph_result::set_inputs): every input upload queued for an earlier graph has read its host source. The
// wait ends when that upload ran: behind the graph before it on the card's stream, so the graph queued last keeps running while its successor is prepared
GGML_FORK_API void ggml_backend_sched_inputs_settle_fork(ggml_backend_sched_t sched) {
    if (sched == NULL || sched->in_host == NULL || sched->in_host->empty()) { return; }
    int64_t w0[2], w1[2];
    ggml_backend_host_touch_stats_fork(w0, 0);
    for (const auto & r : *sched->in_host) { ggml_backend_host_touch_fork(r.first, r.second, 1); }
    sched->in_host->clear();
    ggml_backend_host_touch_stats_fork(w1, 0);
    if (w1[0] != w0[0]) { g_in_settle_n.fetch_add(1, std::memory_order_relaxed); g_in_settle_us.fetch_add(w1[1] - w0[1], std::memory_order_relaxed); }
}
// settles that waited, and the microseconds they waited (the measuring line of the fix); reset: zero them after the read
GGML_FORK_API void ggml_backend_sched_inputs_settle_stats_fork(int64_t out[2], int reset) {
    out[0] = reset ? g_in_settle_n.exchange(0) : g_in_settle_n.load();
    out[1] = reset ? g_in_settle_us.exchange(0) : g_in_settle_us.load();
}

static bool ggml_backend_sched_is_user_input(const struct ggml_tensor * t) {
    for (; t != NULL; t = t->view_src) {
        if (t->flags & GGML_TENSOR_FLAG_INPUT) { return true; }
    }
    return false;
}
// fork: the user-input copies already filled in the graph being computed (cleared at the start of ggml_backend_sched_compute_splits; see
// ggml_backend_sched_copy_input). Per thread: a scheduler computes on the thread that called it.
static thread_local std::unordered_set<const struct ggml_tensor *> g_in_done;

static int ggml_backend_sched_backend_id_from_cur(ggml_backend_sched_t sched, struct ggml_tensor * tensor) {
    // assign pre-allocated nodes to their backend
    int cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor, tensor);
    if (cur_backend_id != -1) {
        SET_CAUSE(tensor, "1.dst");
        return cur_backend_id;
    }

    // view_src
    if (tensor->view_src != NULL) {
        cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor->view_src, tensor);
        if (cur_backend_id != -1) {
            SET_CAUSE(tensor, "1.vsrc");
            return cur_backend_id;
        }
    }

    if (tensor->buffer || (tensor->view_src && tensor->view_src->buffer)) {
        // since the tensor is pre-allocated, it cannot be moved to another backend
        ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        GGML_ABORT("pre-allocated tensor (%s) in a buffer (%s) that cannot run the operation (%s)", tensor->name, ggml_backend_buffer_name(buffer), ggml_op_name(tensor->op));
    }

    // graph input
    if (ggml_backend_sched_is_user_input(tensor)) {
        cur_backend_id = sched->n_backends - 1; // last backend (assumed CPU)
        SET_CAUSE(tensor, "1.inp");
        return cur_backend_id;
    }

    // operations with weights are preferably run on the same backend as the weights
    // TODO: there are exceptions (see below) - not an ideal solution
    bool allow = true;

    // skip ROPE since the rope freqs tensor is too small to choose a backend based on it
    allow = allow && tensor->op != GGML_OP_ROPE;

    // skip FLASH_ATTN_EXT since the sinks tensor is too small to choose a based based on it
    allow = allow && tensor->op != GGML_OP_FLASH_ATTN_EXT;

    if (allow) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            const struct ggml_tensor * src = tensor->src[i];
            if (src == NULL) {
                continue;
            }
            if (src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                int src_backend_id = ggml_backend_sched_backend_from_buffer(sched, src, tensor);
                // fork: a dense weight streamed from its file (no host copy: its data is no-access) runs on the first GPU that can, whatever the batch
                size_t src_offs;
                if (src_backend_id == sched->n_backends - 1 && tensor->op != GGML_OP_MUL_MAT_ID && tensor->op != GGML_OP_GET_ROWS && src->ne[2] <= 1 && g_moe_read_fn &&   // GET_ROWS: rows from the file on the CPU (a card would upload the whole table)
                        ggml_moe_read_base(src, &src_offs)) {
                    for (int b = 0; b < src_backend_id; b++) {
                        if (ggml_backend_supports_op(sched->backends[b], tensor)) { SET_CAUSE(tensor, "1.strm"); return b; }
                    }
                }
                // fork (--moe dense-gpu=1, default): a prompt pass uploads a layer's pinned dense weight at the link rate instead of computing it on the CPU, whatever
                // op_offload says (it is off when the output weight's copy does not fit). Ergo 8g p1h: layer 0's dense FFN on the CPU took 7.4 s a 1440-token chunk,
                // GPUs 0-8% busy. Decode (1 token) and the output weight (not blk.) stay on the CPU
                if (g_sched_dense_gpu && src_backend_id == sched->n_backends - 1 && tensor->op == GGML_OP_MUL_MAT && src->ne[2] <= 1 &&
                        ggml_backend_buffer_is_host(src->buffer) && strncmp(src->name, "blk.", 4) == 0) {
                    for (int b = 0; b < src_backend_id; b++) {
                        if (ggml_backend_supports_op(sched->backends[b], tensor) && ggml_backend_offload_op(sched->backends[b], tensor)) { SET_CAUSE(tensor, "1.dgpu"); return b; }
                    }
                }
                // fork: a norm, bias or scale in RAM is too small to choose a backend by: the operation runs where its neighbours do. The card's rule counts rows, one token's
                // query has a row a head: each layer in RAM sent that multiplication to the card and took it back (3-6 % of an answer on an 8 GB card)
                if (sched->op_offload && src_backend_id == sched->n_backends - 1 && (tensor->op == GGML_OP_MUL || tensor->op == GGML_OP_ADD) && ggml_nelements(src) < ggml_nelements(tensor)) { return -1; }
                // check if a backend with higher prio wants to offload the op
                if (sched->op_offload && src_backend_id == sched->n_backends - 1 && ggml_backend_buffer_is_host(src->buffer)) {
                    for (int b = 0; b < src_backend_id; b++) {
                        if (ggml_backend_supports_op(sched->backends[b], tensor) && ggml_backend_offload_op(sched->backends[b], tensor)) {
                            SET_CAUSE(tensor, "1.off");
                            return b;
                        }
                    }
                }
                SET_CAUSE(tensor, "1.wgt%d", i);
                return src_backend_id;
            }
        }
    }

    return -1;
}

static char * fmt_size(size_t size) {
    static char buffer[128];
    if (size >= 1024*1024) {
        snprintf(buffer, sizeof(buffer), "%zuM", size/1024/1024);
    } else {
        snprintf(buffer, sizeof(buffer), "%zuK", size/1024);
    }
    return buffer;
}

static void ggml_backend_sched_print_assignments(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    int cur_split = 0;
    for (int i = 0; i < graph->n_nodes; i++) {
        if (cur_split < sched->n_splits && i == sched->splits[cur_split].i_start) {
            ggml_backend_t split_backend = sched->backends[sched->splits[cur_split].backend_id];
            GGML_LOG_DEBUG("\n## SPLIT #%d: %s # %d inputs", cur_split, ggml_backend_name(split_backend),
                sched->splits[cur_split].n_inputs);
            for (int j = 0; j < sched->splits[cur_split].n_inputs; j++) {
                if (j == 0) {
                    GGML_LOG_DEBUG(": ");
                }
                GGML_LOG_DEBUG("[%s (%5.5s)] ", sched->splits[cur_split].inputs[j]->name,
                    fmt_size(ggml_nbytes(sched->splits[cur_split].inputs[j])));
            }
            GGML_LOG_DEBUG("\n");
            cur_split++;
        }
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        if (sched->debug > 1) {
            ggml_backend_t tensor_backend = ggml_backend_sched_get_tensor_backend(sched, node);
            GGML_LOG_DEBUG("node #%3d (%10.10s): %20.20s (%5.5s) [%5.5s %8.8s] use=%d,c=%d:", i, ggml_op_desc(node), node->name,
                fmt_size(ggml_nbytes(node)), tensor_backend ? ggml_backend_name(tensor_backend) : "NULL", GET_CAUSE(node),
                graph->use_counts[ggml_hash_find(&graph->visited_hash_set, node)], node->flags & GGML_TENSOR_FLAG_COMPUTE ? 1 : 0);
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                ggml_backend_t src_backend = ggml_backend_sched_get_tensor_backend(sched, src);
                GGML_LOG_DEBUG(" %20.20s (%5.5s) [%5.5s %8.8s]", src->name,
                    fmt_size(ggml_nbytes(src)), src_backend ? ggml_backend_name(src_backend) : "NULL", GET_CAUSE(src));
            }
            GGML_LOG_DEBUG("\n");
        }
    }
}

static bool ggml_backend_sched_buffer_supported(ggml_backend_sched_t sched, struct ggml_tensor * t, int backend_id) {
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    ggml_backend_buffer_type_t buft = NULL;

    if (buf) {
        // the tensor is already allocated
        buft = buf->buft;
    } else {
        // see if the tensor already has a backend assigned, and use the buffer type of that backend
        int tensor_backend_id = tensor_backend_id(t);
        if (tensor_backend_id == -1 && t->view_src) {
            tensor_backend_id = tensor_backend_id(t->view_src);
        }
        if (tensor_backend_id != -1) {
            buft = sched->bufts[tensor_backend_id];
        }
    }

    return buft != NULL && ggml_backend_supports_buft(sched->backends[backend_id], buft);
}

static void ggml_backend_sched_set_if_supported(ggml_backend_sched_t sched, struct ggml_tensor * node, int cur_backend_id, int * node_backend_id) {
    if (ggml_backend_supports_op(sched->backends[cur_backend_id], node)) {
        *node_backend_id = cur_backend_id;
        SET_CAUSE(node, "2.sup");
    }
}

// fork: the big tensors that one card of a graph makes and another one reads later than in the next split. `send`: by the split behind which they leave their card, the last one that writes them;
// `land`: by the split in front of which their copy gets its memory, the first one of the reader's card behind that. Only tensors of the graph itself: a view of the KV is written again by later
// splits, a decode graph has none this big
struct sched_crossing  { struct ggml_tensor * t; int from, to; };   // to and from: backends
struct sched_crossings { std::vector<std::vector<sched_crossing>> send, land; };
static struct sched_crossings ggml_backend_sched_crossings(ggml_backend_sched_t sched) {
    sched_crossings res;
    if (g_xcopy_ahead == NULL || !g_send_early.load(std::memory_order_relaxed) || sched->callback_eval || sched->n_copies != 1 || sched->n_splits <= 2) { return res; }
    const struct ggml_backend_sched_split * splits = sched->splits;
    struct want { struct ggml_tensor * t; int reader, from; };
    std::unordered_map<const struct ggml_tensor *, std::vector<want>> roots;
    for (int j = 2; j < sched->n_splits; j++) {
        if (ggml_backend_dev_type(ggml_backend_get_device(sched->backends[splits[j].backend_id])) != GGML_BACKEND_DEVICE_TYPE_GPU) { continue; }
        for (int i = 0; i < splits[j].n_inputs; i++) {
            struct ggml_tensor * in = splits[j].inputs[i], * root = in->view_src ? in->view_src : in;
            if (ggml_nbytes(in) <= ((size_t) 1 << 20) || root->op == GGML_OP_NONE || !ggml_is_contiguous(in)) { continue; }
            roots[root].push_back({ in, j, -1 });
        }
    }
    if (roots.empty()) { return res; }
    for (int k = 0; k < sched->n_splits; k++) {
        for (int q = 0; q < splits[k].graph.n_nodes; q++) {
            const struct ggml_tensor * nd = splits[k].graph.nodes[q];
            const auto it = roots.find(nd->view_src ? nd->view_src : nd);
            if (it == roots.end() || (ggml_is_view_op(nd->op) && nd != it->first)) { continue; }
            for (want & w : it->second) { if (k < w.reader) { w.from = k; } }   // the last split that writes it before it is read
        }
    }
    res.send.resize(sched->n_splits);
    if (sched->land_ahead) { res.land.resize(sched->n_splits); }
    for (const auto & r : roots) {
        for (const want & w : r.second) {
            if (w.from < 0 || w.reader <= w.from + 1 || splits[w.from].backend_id == splits[w.reader].backend_id) { continue; }
            const sched_crossing c = { w.t, splits[w.from].backend_id, splits[w.reader].backend_id };
            res.send[w.from].push_back(c);
            int next = w.from + 1;
            while (splits[next].backend_id != c.to) { next++; }   // ends at the reader
            if (sched->land_ahead && next < w.reader) { res.land[next].push_back(c); }
        }
    }
    return res;
}

// fork: every layer of a graph cuts its own view of what all layers read (a card's rows of the attention mask), and a copy is made per tensor: the same bytes went to a card once per
// layer (MiniMax M3.1, a pass of 4096 tokens at 12k cells on two cards: 60 x 100 MB of mask from card to card and 60 x 100 MB from host memory to each card). So views of one tensor with
// the same place and shape take one copy, the first one's. Only of the graph's inputs and of what it computes, and of a tensor no node writes into (a layer's rows stored in the KV cache):
// there each view is read at its own time.
struct sched_same_views {
    std::unordered_set<const struct ggml_tensor *> written;
    std::map<std::array<int64_t, 12>, struct ggml_tensor *> first;
    explicit sched_same_views(const struct ggml_cgraph * graph) {
        for (int i = 0; i < graph->n_nodes; i++) {
            const struct ggml_tensor * n = graph->nodes[i];
            if (n->view_src && !ggml_is_view_op(n->op)) { written.insert(n->view_src); }
        }
    }
    struct ggml_tensor * of(struct ggml_tensor * t, int backend_id) {
        const struct ggml_tensor * root = t->view_src;
        if (!root || written.count(root) || (root->buffer && !(root->flags & GGML_TENSOR_FLAG_INPUT))) { return t; }
        const std::array<int64_t, 12> key = { (int64_t) (intptr_t) root, (int64_t) t->view_offs, t->type, backend_id, t->ne[0], t->ne[1], t->ne[2], t->ne[3],
                                              (int64_t) t->nb[0], (int64_t) t->nb[1], (int64_t) t->nb[2], (int64_t) t->nb[3] };
        return first.insert({ key, t }).first->second;
    }
};

// assigns backends to ops and splits the graph into subgraphs that can be computed on the same backend
void ggml_backend_sched_split_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    // reset splits
    sched->n_splits = 0;
    sched->n_graph_inputs = 0;
    sched->is_reset = false;

    struct ggml_init_params params = {
        /* .mem_size =   */ sched->context_buffer_size,
        /* .mem_buffer = */ sched->context_buffer,
        /* .no_alloc =   */ true
    };

    ggml_free(sched->ctx);

    sched->ctx = ggml_init(params);
    if (sched->ctx == NULL) {
        GGML_ABORT("%s: failed to initialize context\n", __func__);
    }

    graph->uid = ggml_graph_next_uid();

    // pass 1: assign backends to ops with pre-allocated inputs
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        int * leaf_backend_id = &tensor_backend_id(leaf);
        // do not overwrite user assignments
        if (*leaf_backend_id == -1) {
            *leaf_backend_id = ggml_backend_sched_backend_id_from_cur(sched, leaf);
        }
    }

    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * node_backend_id = &tensor_backend_id(node);
        // do not overwrite user assignments
        if (*node_backend_id == -1) {
            *node_backend_id = ggml_backend_sched_backend_id_from_cur(sched, node);

#if 0
            // src
            if (node->op == GGML_OP_NONE) {
                continue;
            }

            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                int * src_backend_id = &tensor_backend_id(src);
                if (*src_backend_id == -1) {
                    *src_backend_id = ggml_backend_sched_backend_id_from_cur(sched, src);
                }
            }
#endif
        }
    }

    // pass 2: expand current backend assignments
    // assign the same backend to adjacent nodes
    // expand gpu backends (i.e. non last prio) up and down, ignoring cpu (the lowest priority backend)
    // thus, cpu will never be used unless weights are on cpu, or there are no gpu ops between cpu ops
    // ops unsupported by the backend being expanded will be left unassigned so that they can be assigned later when the locations of its inputs are known
    // expand gpu down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand gpu up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }

    // pass 3: upgrade nodes to higher prio backends with compatible buffer types
    // if the tensor is already in the same buffer type (*) as another higher priority backend, we should move it there
    // however, we also need to verify that the sources are in compatible buffer types
    // (*) the actual requirement is more relaxed, the buffer type of the backend should be supported by all the users of this tensor further down the graph
    // however, this is slow to verify, so we have a more strict requirement that the buffer type is the same
    // this is not uncommon since multiple backends can use host memory, with the same buffer type (eg. BLAS and CPU)
    // additionally, set remaining unassigned nodes to the backend with the most supported inputs
    // only nodes that could not be assigned during expansion due to the backend not supporting the op should be unassigned at this point
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        int * node_backend_id = &tensor_backend_id(node);
        if (*node_backend_id == -1) {
            // unassigned node: find the backend with the most supported inputs
            int n_supported_best = -1;
            for (int b = 0; b < sched->n_backends; b++) {
                if (ggml_backend_supports_op(sched->backends[b], node)) {
                    int n_supported = 0;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if ((tensor_backend_id(src) != -1 || tensor_backend_id(src->view_src) != -1) && ggml_backend_sched_buffer_supported(sched, src, b)) {
                            n_supported++;
                        }
                    }
                    if (n_supported > n_supported_best) {
                        n_supported_best = n_supported;
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.best");
                    }
                }
            }
        } else {
            // assigned node: upgrade to higher prio backend if possible
            for (int b = 0; b < *node_backend_id; b++) {
                if (sched->bufts[b] == sched->bufts[*node_backend_id] && ggml_backend_supports_op(sched->backends[b], node)) {
                    bool supported = true;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if (!ggml_backend_sched_buffer_supported(sched, src, b)) {
                            supported = false;
                            break;
                        }
                    }
                    if (supported) {
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.upg");
                        break;
                    }
                }
            }
        }
    }

    // pass 4: assign backends to remaining src from dst and view_src
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * cur_backend_id = &tensor_backend_id(node);
        if (node->view_src != NULL) {
            const int view_backend_id = tensor_backend_id(node->view_src);
            if (view_backend_id != -1 && (*cur_backend_id == -1 || !ggml_backend_sched_buffer_supported(sched, node->view_src, *cur_backend_id))) {
                // An in-place result must be written to the original buffer even if the scheduler copies its inputs.
                *cur_backend_id = -1;
                ggml_backend_sched_set_if_supported(sched, node, view_backend_id, cur_backend_id);
                for (int b = 0; b < sched->n_backends && *cur_backend_id == -1; b++) {
                    if (ggml_backend_sched_buffer_supported(sched, node->view_src, b)) {
                        ggml_backend_sched_set_if_supported(sched, node, b, cur_backend_id);
                    }
                }
                GGML_ASSERT(*cur_backend_id != -1);
                SET_CAUSE(node, "4.vsrc");
            }
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            int * src_backend_id = &tensor_backend_id(src);
            if (*src_backend_id == -1) {
                if (src->view_src != NULL) {
                    // views are always on the same backend as the source
                    *src_backend_id = tensor_backend_id(src->view_src);
                    SET_CAUSE(src, "4.vsrc");
                } else {
                    *src_backend_id = *cur_backend_id;
                    SET_CAUSE(src, "4.cur");
                }
            }
        }
        // if the node is still unassigned, assign it to the first backend that supports it
        for (int b = 0; b < sched->n_backends && *cur_backend_id == -1; b++) {
            ggml_backend_sched_set_if_supported(sched, node, b, cur_backend_id);
        }
        GGML_ASSERT(*cur_backend_id != -1);
    }

    // pass 5: split graph, find tensors that need to be copied
    std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> views_left;   // fork: node -> the views whose copy it no longer reads (sched_same_views)
    {
        std::unordered_set<const struct ggml_tensor *> left;
        sched_same_views same_views(graph);
        int i_split = 0;
        struct ggml_backend_sched_split * split = &sched->splits[0];
        // find the backend of the first split, skipping view ops
        int i = 0;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (!ggml_is_view_op(node->op)) {
                split->backend_id = tensor_backend_id(node);
                break;
            }
        }
        split->i_start = 0;
        split->n_inputs = 0;
        int cur_backend_id = split->backend_id;
        bool split_has_nodes = false;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];

            if (ggml_is_view_op(node->op)) {
                continue;
            }

            const int node_backend_id = tensor_backend_id(node);

            GGML_ASSERT(node_backend_id != -1); // all nodes should be assigned by now, this can happen if there is no CPU fallback

            // check if we should start a new split based on the sources of the current node
            // this also applies to a split without inputs, e.g. one that follows a split that only writes to a host buffer
            bool need_new_split = false;
            // fork: the concat of an attention whose KV heads lie on several cards (--moe attn-split, llm_graph_context::build_attn): its inputs must not be copied at the start of the split
            // that runs the home card's own part, that would wait for the other cards first and the parts would run one after the other
            if (node->op == GGML_OP_CONCAT && strcmp(node->name, "attn_parts_merge") == 0) { need_new_split = true; }
            // fork: --moe pp-path=cstream: a layer's read of its expert table starts a split, the hook in front of it (llama-moecache-fork.cpp cs_split_cb) makes the compute
            // stream wait there for the uploads of that layer's experts into the cache's blocks, which run on the card's upload stream while the layers before it compute
            if (node->op == GGML_OP_GET_ROWS && i > split->i_start && strncmp(node->name, "ffn_moe_cs_slots", 16) == 0) { need_new_split = true; }
            // fork: and so does the sum behind that layer's (or chunk's) three expert matmuls: its hook frees the blocks they read for the next uploads (cs_release)
            if (i > split->i_start && strncmp(node->name, "ffn_moe_cs_rel", 14) == 0) { need_new_split = true; }
            // fork: an expert matmul on host weights always starts a split, also behind a split without inputs yet: a split's inputs are copied before its first node runs,
            // so in one split with its router the expert upload (staging, or the copy callback) would come before the ids it needs. Moving the early router's nodes in
            // build_moe_ffn made that happen (Qwen3.6, blk.20.ffn_gate_exps behind ffn_moe_logits-20: logits off by 0.05 on one prompt in 8, whatever K).
            if (node_backend_id == cur_backend_id && (split->n_inputs > 0 || ((node->op == GGML_OP_MUL_MAT_ID || (node->op == GGML_OP_MUL_MAT && sched->dense_pf)) && i > split->i_start))) {
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    struct ggml_tensor * src = node->src[j];
                    if (src == NULL) {
                        continue;
                    }
                    // check if a weight is on a different and incompatible backend
                    // by starting a new split, the memory of the previously offloaded weights can be reused
                    if (src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                        int src_backend_id = tensor_backend_id(src);
                        if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
                            need_new_split = true;
                            break;
                        }
                    }
                }
            }

            // fork: inside an expert matmul split of the multi-GPU prompt split (first node a MUL_MAT_ID with an id range, op_params 8 and 9), a node that reads a tensor
            // computed on ANOTHER GPU and not yet copied to this card starts a new split. A split's inputs are copied before its first node runs, so without this the
            // matmul waited for an input only a later node reads: the layer owner's `down` matmul for the helper card's partial sum (read by the add behind it), a
            // helper's `down` matmul for the router weights (read by the mul behind it). nsys, OLMoE 3.4k tokens, x16 owner + x4 helper: the owner idle 8 ms per layer
            // in front of its own `down`. Any number of cards: every add of another card's partial sum becomes its own wait point on the owner. GGML_SCHED_XSPLIT=0 turns off.
            static const bool xsplit = !(getenv("GGML_SCHED_XSPLIT") && atoi(getenv("GGML_SCHED_XSPLIT")) == 0);
            if (xsplit && !need_new_split && node_backend_id == cur_backend_id && i > split->i_start &&
                    ggml_backend_dev_type(ggml_backend_get_device(sched->backends[cur_backend_id])) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                const struct ggml_tensor * first = graph->nodes[split->i_start];
                // The same cut in dense splits (Qwen3.8 60k, x4 + x16: 1698 -> 1766 t/s; GGML_SCHED_XSPLIT_DENSE=0 / --moe xsplit-dense=0 turns off). The pass trace of the Qwen3.8 prompt split showed the
                // helper's own norm and QKV matmul (12 ms, independent) held back until the expert card's 24 ms split had produced the conv tail that only the LAST
                // node of the helper's split reads.
                static const bool xdense = !(getenv("GGML_SCHED_XSPLIT_DENSE") && atoi(getenv("GGML_SCHED_XSPLIT_DENSE")) == 0);   // on; --moe xsplit-dense=0 turns off
                if (xdense || (first->op == GGML_OP_MUL_MAT_ID && ggml_fork_mmid_range_hi(first) > ggml_fork_mmid_range_lo(first))) {
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL || (src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS)) {
                            continue;
                        }
                        const int src_backend_id = tensor_backend_id(src);
                        if (src_backend_id != -1 && src_backend_id != cur_backend_id && tensor_id_copy(hash_id(same_views.of(src, src_backend_id)), cur_backend_id, 0) == NULL &&
                                ggml_backend_dev_type(ggml_backend_get_device(sched->backends[src_backend_id])) == GGML_BACKEND_DEVICE_TYPE_GPU &&
                                !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
                            need_new_split = true;
                            break;
                        }
                    }
                }
            }

            if (node_backend_id != cur_backend_id || need_new_split) {
                split->i_end = i;
                i_split++;
                GGML_ASSERT((size_t) i_split < sched->max_splits && "more graph splits than the scheduler reserved room for (ggml_backend_sched_new caps them at 16384)");
                if (i_split >= sched->splits_capacity) {
                    int old_cap = sched->splits_capacity;
                    sched->splits_capacity *= 2;
                    sched->splits = (ggml_backend_sched_split *)
                        realloc(sched->splits, sched->splits_capacity * sizeof(struct ggml_backend_sched_split));
                    GGML_ASSERT(sched->splits != NULL);
                    for (int k = old_cap; k < sched->splits_capacity; k++) {
                        memset(&sched->splits[k], 0, sizeof(struct ggml_backend_sched_split));
                    }
                }
                split = &sched->splits[i_split];
                split->backend_id = node_backend_id;
                split->i_start = i;
                split->n_inputs = 0;
                cur_backend_id = node_backend_id;
            }
            split_has_nodes = true;

            // find inputs that are not on the same backend
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }

                size_t src_id = hash_id(src);
                const int src_backend_id = sched->hv_tensor_backend_ids[src_id];
                GGML_ASSERT(src_backend_id != -1); // all inputs should be assigned by now

                if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
                    struct ggml_tensor * shared = same_views.of(src, src_backend_id);
                    if (shared != src && left.insert(src).second) { views_left[node].push_back(src); }   // no node reads this view any more: without a last reader it holds its tensor to the graph's end
                    src    = shared;
                    src_id = hash_id(src);
                    // create a copy of the input in the split's backend
                    if (tensor_id_copy(src_id, cur_backend_id, 0) == NULL) {
                        ggml_backend_t backend = sched->backends[cur_backend_id];
                        for (int c = 0; c < sched->n_copies; c++) {
                            struct ggml_tensor * tensor_copy = ggml_dup_tensor_layout(sched->ctx, src);
                            ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), src->name, c);
                            if (sched->n_copies > 1) {
                                ggml_set_input(tensor_copy);
                                ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                            }
                            tensor_id_copy(src_id, cur_backend_id, c) = tensor_copy;
                            SET_CAUSE(tensor_copy, "4.cpy");
                        }
                        int n_inputs = split->n_inputs++;
                        if (n_inputs >= split->inputs_capacity) {
                            ggml_backend_sched_split_inputs_grow(split);
                        }
                        split->inputs[n_inputs] = src;
                    }
                    // inputs of nodes that are not computed (e.g. the unselected branches of ggml_build_forward_select)
                    // stay in the split so that the allocation does not change, but they do not need to be copied
                    if (node->flags & GGML_TENSOR_FLAG_COMPUTE) {
                        sched->hv_tensor_used[src_id] = true;
                    }
                    node->src[j] = tensor_id_copy(src_id, cur_backend_id, sched->cur_copy);
                }
            }
        }
        split->i_end = graph->n_nodes;
        sched->n_splits = i_split + 1;
    }

    if (sched->debug) {
        ggml_backend_sched_print_assignments(sched, graph);
    }

    // pass 6: collect all input tensors into graph_inputs
    //         this includes inputs not consumed by any node (e.g. the embeddings input of a text-only batch) so that
    //         the graph composition does not depend on which inputs are used, which would otherwise cause graph
    //         reallocations when switching between different types of batches [GGML_SCHED_DEBUG_REALLOC]
    if (sched->n_copies > 1) {
        for (int i = 0; i < graph->n_leafs; i++) {
            struct ggml_tensor * leaf = graph->leafs[i];
            if (!ggml_backend_sched_is_user_input(leaf)) {
                continue;
            }

            const size_t leaf_id = hash_id(leaf);
            const int leaf_backend_id = tensor_backend_id(leaf);
            GGML_ASSERT(leaf_backend_id != -1); // all leafs should be assigned by now

            if (tensor_id_copy(leaf_id, leaf_backend_id, 0) == NULL) {
                ggml_backend_t backend = sched->backends[leaf_backend_id];
                for (int c = 0; c < sched->n_copies; c++) {
                    struct ggml_tensor * tensor_copy;
                    if (c == sched->cur_copy) {
                        tensor_copy = leaf; // use the original tensor as the current copy
                    } else {
                        tensor_copy = ggml_dup_tensor_layout(sched->ctx, leaf);
                        ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), leaf->name, c);
                    }
                    ggml_set_input(tensor_copy);
                    ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                    tensor_id_copy(leaf_id, leaf_backend_id, c) = tensor_copy;
                    SET_CAUSE(tensor_copy, "6.cpy");
                }
            }

            int n_graph_inputs = sched->n_graph_inputs++;
            if (n_graph_inputs >= sched->graph_inputs_capacity) {
                ggml_backend_sched_graph_inputs_grow(sched);
            }
            sched->graph_inputs[n_graph_inputs] = leaf;
        }
    }

    // swap node_backend_ids and leaf _backend_ids with prevs
    {
        int * tmp = sched->node_backend_ids;
        sched->node_backend_ids = sched->prev_node_backend_ids;
        sched->prev_node_backend_ids = tmp;

        tmp = sched->leaf_backend_ids;
        sched->leaf_backend_ids = sched->prev_leaf_backend_ids;
        sched->prev_leaf_backend_ids = tmp;
    }

    // optimize the split graphs and collect the allocation dependencies and scratch tensors added by the backends
    // this needs to happen before we make graph_copy, so they are in sync
    // TODO: this may create many small allocations in the scheduler, restructure to use a flat array
    struct optimize_state {
        ggml_context * ctx;
        // node -> tensors kept allocated until the node has been computed
        std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> alloc_deps;
        // node -> scratch tensors allocated before the node is computed
        std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> scratch;
    } opt_state;
    opt_state.ctx = sched->ctx;

    struct ggml_backend_graph_optimize_params opt_params = {
        /* .add_alloc_dep = */ [](void * user_data, ggml_tensor * tensor, ggml_tensor * until) {
            auto & state = *(optimize_state *) user_data;
            std::vector<ggml_tensor *> & keep = state.alloc_deps[until];
            if (std::find(keep.begin(), keep.end(), tensor) == keep.end()) {
                keep.push_back(tensor);
            }
        },
        /* .add_scratch   = */ [](void * user_data, size_t nbytes, ggml_tensor * first, ggml_tensor * last) {
            auto & state = *(optimize_state *) user_data;
            GGML_ASSERT(nbytes > 0);
            ggml_tensor * t = ggml_new_tensor_1d(state.ctx, GGML_TYPE_I8, (int64_t) nbytes);
            std::vector<ggml_tensor *> & first_scratch = state.scratch[first];
            ggml_format_name(t, "scratch-%zu (%s)", first_scratch.size(), first->name);
            first_scratch.push_back(t);
            // the scratch tensor has no other users, the dep at `last` is what frees it
            state.alloc_deps[last].push_back(t);
            return t;
        },
        /* .user_data     = */ &opt_state,
    };

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        split->graph = ggml_graph_view(graph, split->i_start, split->i_end);
        split->head  = split->graph.n_nodes > 0 ? split->graph.nodes[0] : NULL;

        // fork: the scheduler reads split->head; readers outside it (the split hooks, a backend's copy_experts callback) still take the graph's first node, so a
        // backend's reorder must not move it: a CUDA view hoist did, and the matmul read expert blocks still being uploaded (NaN, Qwen3.8 at 8 GB, b18685).
        // Put back, said once. Legal for any reorder: the cut node was first, so nothing in the split comes before it
        ggml_tensor * n0 = split->head;
        ggml_backend_graph_optimize(sched->backends[split->backend_id], &split->graph, &opt_params);
        const int moved = ggml_split_keep_head_fork(split->graph.nodes, split->graph.n_nodes, n0);
        if (moved != 0) {
            static bool said = false;
            if (!said) {
                said = true;
                GGML_LOG_WARN("%s: %s's graph optimize %s split %d's first node %s%s\n", __func__, ggml_backend_name(sched->backends[split->backend_id]),
                              moved > 0 ? "moved" : "dropped", i, n0->name, moved > 0 ? ": put back first" : "");
            }
        }
    }

    for (const auto & [node, views] : views_left) {
        std::vector<ggml_tensor *> & keep = opt_state.alloc_deps[node];
        keep.insert(keep.end(), views.begin(), views.end());
    }
    const auto & alloc_deps = opt_state.alloc_deps;

    // each dep is added to graph_copy as a GGML_OP_NONE node with the kept tensors as srcs
    int n_dep_nodes = 0;
    for (const auto & it : alloc_deps) {
        n_dep_nodes += (it.second.size() + GGML_MAX_SRC - 1) / GGML_MAX_SRC;
    }

    // each scratch tensor is added to graph_copy as a GGML_OP_NONE node right before its first user
    // scratch tensors not yet added to graph_copy
    std::unordered_set<ggml_tensor *> scratch_pending;
    for (const auto & it : opt_state.scratch) {
        scratch_pending.insert(it.second.begin(), it.second.end());
    }
    const int n_scratch_nodes = (int) scratch_pending.size();

    int total_inputs = sched->n_graph_inputs;
    for (int i = 0; i < sched->n_splits; i++) {
        total_inputs += sched->splits[i].n_inputs;
    }
    int graph_size = std::max(graph->n_nodes, graph->n_leafs) + total_inputs * 2 * sched->n_copies + n_dep_nodes + n_scratch_nodes;

    // remember the actual graph_size for performing reallocation checks later
    sched->prev_graph_size = sched->graph_size;
    sched->graph_size = graph_size;

    if (sched->graph.size < graph_size) {
        sched->graph.size = graph_size;
        sched->graph.nodes = (ggml_tensor **) realloc(sched->graph.nodes, graph_size * sizeof(struct ggml_tensor *));
        sched->graph.leafs = (ggml_tensor **) realloc(sched->graph.leafs, graph_size * sizeof(struct ggml_tensor *));
        GGML_ASSERT(sched->graph.nodes != NULL);
        GGML_ASSERT(sched->graph.leafs != NULL);
    }
    sched->graph.n_nodes = 0;
    sched->graph.n_leafs = 0;

    struct ggml_cgraph * graph_copy = &sched->graph;

    int n_dep_nodes_added = 0;

    const struct sched_crossings cross = ggml_backend_sched_crossings(sched);
    sched->land_placed = !cross.land.empty();
    std::unordered_set<const struct ggml_tensor *> landed;   // the copies that have their memory before the split that reads them

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];

        for (size_t j = 0; sched->land_placed && j < cross.land[i].size(); j++) {
            assert(graph_copy->size > graph_copy->n_nodes);
            struct ggml_tensor * input_cpy = tensor_copy(cross.land[i][j].t, split->backend_id, sched->cur_copy);
            sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
            graph_copy->nodes[graph_copy->n_nodes++] = input_cpy;
            landed.insert(input_cpy);
        }

        // add inputs to the graph copy so that they are allocated by ggml-alloc at the start of the split
        for (int j = 0; j < split->n_inputs; j++) {
            assert(graph_copy->size > (graph_copy->n_nodes + 1));

            struct ggml_tensor * input = split->inputs[j];
            const size_t input_id = hash_id(input);
            struct ggml_tensor * input_cpy = tensor_id_copy(input_id, split->backend_id, sched->cur_copy);

            // add a dependency to the input source so that it is not freed before the copy is done
            struct ggml_tensor * input_dep = ggml_view_tensor(sched->ctx, input);
            input_dep->src[0] = input;
            sched->node_backend_ids[graph_copy->n_nodes] = sched->hv_tensor_backend_ids[input_id];
            graph_copy->nodes[graph_copy->n_nodes++] = input_dep;
            if (landed.count(input_cpy)) {
                continue;
            }

            // add a dependency to the input copy so that it is allocated at the start of the split
            sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
            graph_copy->nodes[graph_copy->n_nodes++] = input_cpy;
        }

        for (int j = split->i_start; j < split->i_end; j++) {
            // add the scratch tensors first so that they are allocated before this node is computed
            if (!scratch_pending.empty()) {
                auto it = opt_state.scratch.find(graph->nodes[j]);
                if (it != opt_state.scratch.end()) {
                    for (ggml_tensor * t : it->second) {
                        assert(graph_copy->size > graph_copy->n_nodes);
                        sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
                        graph_copy->nodes[graph_copy->n_nodes++] = t;
                        scratch_pending.erase(t);
                    }
                }
            }

            assert(graph_copy->size > graph_copy->n_nodes);
            sched->node_backend_ids[graph_copy->n_nodes] = tensor_backend_id(graph->nodes[j]);
            graph_copy->nodes[graph_copy->n_nodes++] = graph->nodes[j];

            if (alloc_deps.empty()) {
                continue;
            }

            // add a dependency node so that the kept tensors are not freed before this node is computed
            auto it = alloc_deps.find(graph->nodes[j]);
            if (it != alloc_deps.end()) {
                const std::vector<ggml_tensor *> & keep = it->second;
                for (size_t k = 0; k < keep.size(); k += GGML_MAX_SRC) {
                    struct ggml_tensor * dep = ggml_view_tensor(sched->ctx, keep[k]);
                    for (size_t s = 0; s < GGML_MAX_SRC && k + s < keep.size(); s++) {
                        // a scratch tensor freed before it was allocated: its `last` comes before its `first`
                        GGML_ASSERT(scratch_pending.count(keep[k + s]) == 0 && "add_scratch: last is before first");
                        dep->src[s] = keep[k + s];
                    }
                    assert(graph_copy->size > graph_copy->n_nodes);
                    sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
                    graph_copy->nodes[graph_copy->n_nodes++] = dep;
                    n_dep_nodes_added++;
                }
            }
        }
    }

    // a mismatch means a backend added a dep with an `until` tensor that is not a node of the optimized graph
    GGML_ASSERT(n_dep_nodes_added == n_dep_nodes);
    // a scratch tensor left over means a backend passed a `first` tensor that is not a node of the optimized graph
    GGML_ASSERT(scratch_pending.empty() && "add_scratch: first is not a node of the graph");

    if (sched->n_copies > 1) {
        // add input copies as leafs so that they are allocated first
        for (int i = 0; i < sched->n_graph_inputs; i++) {
            struct ggml_tensor * input = sched->graph_inputs[i];
            size_t id = hash_id(input);
            int backend_id = tensor_backend_id(input);
            for (int c = 0; c < sched->n_copies; c++) {
                struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                assert(graph_copy->size > graph_copy->n_leafs);
                graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
            }
        }

        for (int i = 0; i < sched->n_splits; i++) {
            struct ggml_backend_sched_split * split = &sched->splits[i];
            int backend_id = split->backend_id;
            for (int j = 0; j < split->n_inputs; j++) {
                struct ggml_tensor * input = split->inputs[j];
                size_t id = hash_id(input);
                for (int c = 0; c < sched->n_copies; c++) {
                    struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                    sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                    assert(graph_copy->size > graph_copy->n_leafs);
                    graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
                }
            }
        }
    }

    // add leafs from the original graph
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        sched->leaf_backend_ids[graph_copy->n_leafs] = tensor_backend_id(leaf);
        assert(graph_copy->size > graph_copy->n_leafs);
        graph_copy->leafs[graph_copy->n_leafs++] = leaf;
    }

    // set ids for all splits
    for (int i = 0; i < sched->n_splits; ++i) {
        sched->splits[i].graph.uid = ggml_graph_next_uid();
        sched->splits[i].node_max_uid = 0;   // fork: new nodes and inputs, ggml_backend_sched_node_max_dev computes again
        sched->splits[i].copy_max_uid = 0;
    }
}

// fork: reallocations of the scheduler's graphs (count, us waiting for the backends, us re-planning), read by llama-context's layer-major line
static int64_t g_sched_realloc_fork[4] = {};   // + [3] graphs placed by a kept plan
void ggml_backend_sched_realloc_stats_fork(int64_t out[4], bool reset) { for (int i = 0; i < 4; ++i) { out[i] = g_sched_realloc_fork[i]; if (reset) { g_sched_realloc_fork[i] = 0; } } }

extern "C" void ggml_gallocr_hold_grow_fork(int on);   // ggml-alloc.c: a reserve that would free a buffer to grow it fails instead
static void ggml_backend_sched_on_realloc(ggml_backend_sched_t sched, bool backend_ids_changed, bool graph_size_changed) {
    if (sched->callback_realloc != NULL) {
        sched->callback_realloc(sched, &sched->graph, backend_ids_changed, graph_size_changed, sched->callback_realloc_user_data);
    }

    if (sched->debug_realloc > 0) {
        // we are interested only in situations where the graph was reallocated even though its size remained the same [GGML_SCHED_DEBUG_REALLOC]
        // example: https://github.com/ggml-org/llama.cpp/pull/17143
        const bool unexpected = !backend_ids_changed && !graph_size_changed;

        if (unexpected || sched->debug_realloc > 1) {
            GGML_ABORT("%s: unexpected graph reallocation (graph size = %d, nodes = %d, leafs = %d), debug_realloc = %d\n", __func__,
                    sched->graph_size, sched->graph.n_nodes, sched->graph.n_leafs, sched->debug_realloc);
        }
    }
}

static size_t ggml_backend_sched_get_buffers_size(ggml_backend_sched_t sched) {
    size_t size = 0;
    for (int i = 0; i < sched->n_backends; i++) {
        size += ggml_gallocr_get_buffer_size(sched->galloc, i);
    }
    return size;
}

static bool ggml_backend_sched_alloc_splits(ggml_backend_sched_t sched) {
    bool backend_ids_changed = false;
    for (int i = 0; i < sched->graph.n_nodes; i++) {
        if (sched->node_backend_ids[i] != sched->prev_node_backend_ids[i] &&
            sched->bufts[sched->node_backend_ids[i]] != sched->bufts[sched->prev_node_backend_ids[i]]) {
            backend_ids_changed = true;
            break;
        }
    }
    if (!backend_ids_changed) {
        for (int i = 0; i < sched->graph.n_leafs; i++) {
            if (sched->leaf_backend_ids[i] != sched->prev_leaf_backend_ids[i] &&
                sched->bufts[sched->leaf_backend_ids[i]] != sched->bufts[sched->prev_leaf_backend_ids[i]]) {
                backend_ids_changed = true;
                break;
            }
        }
    }

    // allocate graph
    if (backend_ids_changed || !ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
        // fork: a graph of a shape planned before is placed by that plan: no synchronisation, no planning (GGML_GALLOC_PLANS=0: off)
        if (ggml_gallocr_plan_load_fork(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids) &&
            ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
            g_sched_realloc_fork[3]++;
            sched->replan_nosync = sched->n_copies > 1;   // another layout without a drain, as a re-plan (bug-log 65): the first input writes wait for the graph before
            return true;
        }
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: failed to allocate graph, reserving (backend_ids_changed = %d)\n", __func__, backend_ids_changed);
#endif

        // a reallocation with an unchanged graph size means that the previous reservation was not sufficient
        const bool graph_size_changed = sched->prev_graph_size != sched->graph_size;

        // a scheduler that shares its buffers plans each new graph in buffers sized for the graphs of all its users,
        // so only a growth of the buffers is a reallocation
        const bool shared = ggml_gallocr_buf_pool_shared(sched->galloc);
        if (!shared) {
            ggml_backend_sched_on_realloc(sched, backend_ids_changed, graph_size_changed);
        }

        // fork: the pipeline (n_copies > 1) re-plans a graph of a new shape without a sync when no buffer has to grow. Every write into a card's graph memory
        // is queued on that card's stream (user inputs too, see ggml_backend_sched_copy_input; a cross-card copy waits for its destination's stream), so the
        // tensors may move; only freeing memory a card still runs on needs the drain. Each prompt pass of a new length was a new shape: the sync held the
        // cards in step, request 1 of Qwen4 16k on two cards ran ~5000 t/s a pass against ~7000 once the shapes had stored plans.
        static const bool replan_nosync = !(getenv("GGML_SCHED_REPLAN_NOSYNC") && atoi(getenv("GGML_SCHED_REPLAN_NOSYNC")) == 0);   // 0: drain first (bug-log 65 bisect)
        if (sched->n_copies > 1 && replan_nosync) {
            ggml_gallocr_hold_grow_fork(1);
            const bool ok = ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids);
            ggml_gallocr_hold_grow_fork(0);
            if (ok) {
                g_sched_realloc_fork[0]++;
                sched->replan_nosync = true;
                ggml_gallocr_plan_store_fork(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids);
                if (ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) { return true; }
            }
        }

        // the re-allocation may cause the split inputs to be moved to a different address
        // synchronize without ggml_backend_sched_synchronize to avoid changing cur_copy
        const int64_t t_s0 = ggml_time_us();
        for (int i = 0; i < sched->n_backends; i++) {
            ggml_backend_synchronize(sched->backends[i]);
        }
        const int64_t t_s1 = ggml_time_us();

        const size_t size_prev = shared ? ggml_backend_sched_get_buffers_size(sched) : 0;

        if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
            GGML_LOG_ERROR("%s: failed to reserve graph buffers\n", __func__);
            return false;
        }
        g_sched_realloc_fork[0]++; g_sched_realloc_fork[1] += t_s1 - t_s0; g_sched_realloc_fork[2] += ggml_time_us() - t_s1;
        ggml_gallocr_plan_store_fork(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids);

        if (shared && ggml_backend_sched_get_buffers_size(sched) > size_prev) {
            ggml_backend_sched_on_realloc(sched, backend_ids_changed, graph_size_changed);
        }
        if (!ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
            GGML_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            return false;
        }
    }

    return true;
}

static bool ggml_backend_sched_is_host_weight(const struct ggml_tensor * t) {
    return t->buffer != NULL &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

static void ggml_backend_sched_upload_weight_file(ggml_backend_sched_t sched, ggml_backend_t backend, const struct ggml_tensor * input, struct ggml_tensor * input_cpy, size_t off, size_t n, size_t src_offs = 0);
// the card's ring of pinned read chunks (made at the first read), NULL when this weight cannot be read from its file or the ring cannot be had
static struct sched_rd_ring * ggml_backend_sched_rd_ring(ggml_backend_sched_t sched, ggml_backend_t backend, const struct ggml_tensor * input) {
    if (!ggml_moe_read_serves(input)) { return NULL; }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    struct sched_rd_ring * R = NULL;
    for (int r = 0; r < sched->rd_n_rings; r++) {
        if (sched->rd_ring[r].dev == dev) { R = &sched->rd_ring[r]; }
    }
    if (!R && sched->rd_n_rings < GGML_SCHED_MAX_PF_RINGS) {
        ggml_backend_buffer_type_t hb = ggml_backend_dev_host_buffer_type(dev);
        // fewer chunks when the host is short (a commit limit: the 8 GB laptop without a page file, GGML_SIM_COMMIT_MB): 4 at least, so a batch read's 32 MiB in flight
        // never reaches the chunk being filled (Ergo 8g p1i: 512 MiB refused with 140 MiB of commit left, the copy then read the weight's no-access space)
        ggml_backend_buffer_t b = NULL;
        int nc = GGML_SCHED_RD_CHUNKS;
        for (; hb && !b && nc >= 4; nc /= 2) { b = ggml_backend_buft_alloc_buffer(hb, GGML_SCHED_RD_SLOT*(size_t) nc); if (b) { break; } }
        if (b) {
            if (nc < GGML_SCHED_RD_CHUNKS) { GGML_LOG_WARN("%s: the read ring of %s has %d chunks of %d MiB, not %d (host memory short)\n", __func__, ggml_backend_dev_name(dev), nc, (int) (GGML_SCHED_RD_CHUNK >> 20), GGML_SCHED_RD_CHUNKS); }
            R = &sched->rd_ring[sched->rd_n_rings++];
            R->dev = dev;
            R->buf = b;
            R->n   = nc;
            for (int i = 0; i < nc; i++) { R->ev[i] = ggml_backend_event_new(dev); }
        }
    }
    return R;
}
// the ring's next chunk, free: waits for the upload that last read from it. -1: no events on this backend
static int ggml_backend_sched_rd_slot(struct sched_rd_ring * R) {
    const int i = R->next;
    if (!R->ev[i]) { return -1; }
    R->next = (i + 1) % R->n;
    if (R->used[i]) {
        const int64_t t0 = ggml_time_us();
        ggml_backend_event_synchronize(R->ev[i]);
        R->used[i] = false;
        g_up_stat[5] += (uint64_t) (ggml_time_us() - t0);
    }
    return i;
}
// fork: an expert tensor in the RAM pool (--moe rampool=1, ggml-rampool-fork.h): the experts the pool holds go straight from their pinned blocks (runs that lie behind each other
// in the pool as one copy), the rest and the bytes past the last whole expert from the file.
// --moe side-reads=1: the file runs read side by side, packed into half the ring per round, the probe's reader count at a time. Off by default: on DeepSeek 12k it gave nothing
// (424 / 456 t/s against 455 / 515; reads were 10 s of a 30 s pass, 23.6 GB in 6600 reads at 2.4 GB/s). Back for Kimi K3.1, whose 995-token pass is 80.8 s of reads in about 90 s:
// 351 GB in 87557 runs of about 4 MB at 4.35 GB/s, one at a time, on a drive that gives 6.25 at queue depth 8.
// --moe batch-reads: the ring chunks of one weight's read queue. Runs take ring places in the order the reader asks; a chunk's event goes in after the copies
// of all its runs (the chunk the reader still fills waits until it moves on), so the chunk is taken again only when the card has read it.
struct sched_rd_stream {
    ggml_backend_sched_t       sched;
    ggml_backend_t             backend;
    const struct ggml_tensor * input;
    struct ggml_tensor       * input_cpy;
    struct sched_rd_ring     * R;
    const size_t             * offs, * lens;
    std::vector<int>           slot;          // per run: its chunk, -1 none
    int                        cur = -1;      // the chunk being filled
    size_t                     pos = 0;
    int                        pending[GGML_SCHED_RD_CHUNKS] = {0};   // runs placed in a chunk and not done yet
    int64_t                    excl_us = 0;   // time in the call that is not reading: chunk waits, reads done alone
};
static void ggml_backend_sched_rd_stream_close(struct sched_rd_stream & s, int c) {
    if (c >= 0 && s.pending[c] == 0) {
        ggml_backend_event_record(s.R->ev[c], s.backend);
        s.R->used[c] = true;
    }
}
static void * ggml_backend_sched_rd_stream_dst(int i, size_t bytes, void * ud) {
    struct sched_rd_stream & s = *(struct sched_rd_stream *) ud;
    if (bytes > GGML_SCHED_RD_SLOT) { return NULL; }
    if (s.cur < 0 || s.pos + bytes > GGML_SCHED_RD_SLOT) {
        const int old = s.cur;
        const int64_t t0 = ggml_time_us();
        s.cur = ggml_backend_sched_rd_slot(s.R);
        s.excl_us += ggml_time_us() - t0;
        s.pos = 0;
        ggml_backend_sched_rd_stream_close(s, old);   // after cur moved: a chunk with runs still out is closed by its last done
        if (s.cur < 0) { return NULL; }
        GGML_ASSERT(s.pending[s.cur] == 0);   // 32 MiB in flight never spans the whole ring
    }
    s.slot[i] = s.cur;
    s.pending[s.cur]++;
    char * d = (char *) ggml_backend_buffer_get_base(s.R->buf) + (size_t) s.cur*GGML_SCHED_RD_SLOT + s.pos;
    s.pos += bytes;
    return d;
}
static void ggml_backend_sched_rd_stream_done(int i, const void * got, void * ud) {
    struct sched_rd_stream & s = *(struct sched_rd_stream *) ud;
    if (got) {
        ggml_backend_tensor_set_async(s.backend, s.input_cpy, got, s.offs[i], s.lens[i]);
        g_up_stat[2] += s.lens[i]; g_up_stat[3] += 1;
    } else {
        const int64_t t0 = ggml_time_us();
        ggml_backend_sched_upload_weight_file(s.sched, s.backend, s.input, s.input_cpy, s.offs[i], s.lens[i]);
        s.excl_us += ggml_time_us() - t0;
    }
    const int c = s.slot[i];
    if (c >= 0 && --s.pending[c] == 0 && c != s.cur) { ggml_backend_sched_rd_stream_close(s, c); }
}
// the ranges [offs[r], offs[r] + lens[r]) of one weight, in rising order (a single range: ggml_backend_sched_upload_weight). --moe batch-reads: all their file runs go to
// the reader as one queue, and a file run that ends where the next range's file bytes start (a run's MMQ pad behind its last expert) joins it
// fork: bytes of host weights the scheduler copied to cards (decode's misses on the cache path go here, not through the expert cache's own uploads); read by the decode traffic line
static std::atomic<uint64_t> g_sched_wup_bytes{0};
GGML_FORK_API uint64_t ggml_backend_sched_weight_up_bytes_fork(void);
uint64_t ggml_backend_sched_weight_up_bytes_fork(void) { return g_sched_wup_bytes.load(std::memory_order_relaxed); }

// the RAM pool's door for async readers (ggml-rampool-fork.cpp): a block an async copy reads is held until the event sealed behind the copies has passed
GGML_FORK_API const char * ggml_rampool_async_src_fork(const void * key, int64_t e, ggml_backend_t backend, bool use);
GGML_FORK_API void ggml_rampool_async_flush_fork(void);
static void ggml_backend_sched_upload_weight_ranges(ggml_backend_sched_t sched, ggml_backend_t backend, const struct ggml_tensor * input, struct ggml_tensor * input_cpy,
                                                    const size_t * offs, const size_t * lens, int n_ranges) {
    for (int i = 0; i < n_ranges; ++i) { g_sched_wup_bytes.fetch_add(lens[i], std::memory_order_relaxed); }
    const size_t esz = input->nb[2];
    const bool batch = g_moe_read_batch_fn != NULL;
    const bool side  = batch || g_moe_read_threads.load() > 1;
    struct file_run { size_t off, n; int slot; size_t pos; const void * got; };
    std::vector<file_run> fr;
    const auto add_file = [&](size_t o, size_t len) {
        if (!side) { ggml_backend_sched_upload_weight_file(sched, backend, input, input_cpy, o, len); return; }
        if (batch) {
            if (!fr.empty() && fr.back().off + fr.back().n == o && fr.back().n + len <= GGML_SCHED_RD_CHUNK) { fr.back().n += len; return; }
            for (size_t d = 0; d < len; d += GGML_SCHED_RD_CHUNK) { fr.push_back({ o + d, std::min(GGML_SCHED_RD_CHUNK, len - d), -1, 0, NULL }); }
            return;
        }
        fr.push_back({ o, len, -1, 0, NULL });
    };
    for (int r = 0; r < n_ranges; ++r) {
        const size_t off = offs[r], n = lens[r];
        if (esz == 0 || off % esz != 0 || n < esz || ggml_rampool_table_fork(input) == NULL) {
            static std::atomic<int> raw_log{ [] { const char * e = getenv("GGML_SCHED_RUN_LOG"); return e ? atoi(e) : 0; }() };
            if (raw_log.load(std::memory_order_relaxed) > 0 && raw_log.fetch_sub(1) > 0) {
                GGML_LOG_WARN("%s: run log %s bytes [%zu, %zu) of %zu without a pool table: one file range\n", __func__, input->name, off, off + n, ggml_nbytes(input));
            }
            if (batch) { add_file(off, n); } else { ggml_backend_sched_upload_weight_file(sched, backend, input, input_cpy, off, n); }
            continue;
        }
        const int64_t e0 = (int64_t) (off / esz), ne = (int64_t) (n / esz);
        std::vector<const char *> ps((size_t) ne);
        for (int64_t i = 0; i < ne; ++i) { ps[i] = ggml_rampool_async_src_fork(input, e0 + i, backend, true); }   // held until the async copies below land (the flush after the graph)
        static std::atomic<int> run_log{ [] { const char * e = getenv("GGML_SCHED_RUN_LOG"); return e ? atoi(e) : 0; }() };   // debug: what splits a stream's file reads
        if (run_log.load(std::memory_order_relaxed) > 0 && run_log.fetch_sub(1) > 0) {
            std::string sl;
            int np = 0, nf = 0;
            for (int64_t i = 0; i < ne; ) {
                int64_t j = i + 1;
                while (j < ne && (ps[j] != nullptr) == (ps[i] != nullptr)) { ++j; }
                if (ps[i]) { np++; } else { nf++; if (sl.size() < 240) { sl += std::to_string(j - i) + " "; } }
                i = j;
            }
            GGML_LOG_WARN("%s: run log %s experts [%lld, %lld) of %lld: %d pool runs, %d file runs, file run lengths in experts: %s\n", __func__, input->name,
                    (long long) e0, (long long) (e0 + ne), (long long) input->ne[2], np, nf, sl.c_str());
        }
        for (int64_t i = 0; i < ne; ) {
            int64_t j = i + 1;
            if (ps[i]) {
                while (j < ne && ps[j] == ps[i] + (size_t) (j - i) * esz) { ++j; }
                ggml_backend_tensor_set_async(backend, input_cpy, ps[i], (size_t) (e0 + i) * esz, (size_t) (j - i) * esz);
                g_up_stat[0] += (uint64_t) (j - i) * esz;
            } else {
                while (j < ne && !ps[j]) { ++j; }
                add_file((size_t) (e0 + i) * esz, (size_t) (j - i) * esz);
            }
            i = j;
        }
        if (n > (size_t) ne * esz) {
            add_file(off + (size_t) ne * esz, n - (size_t) ne * esz);
        }
    }
    if (batch && !fr.empty()) {   // --moe batch-reads: every file run of this weight in one read queue
        struct sched_rd_ring * R = ggml_backend_sched_rd_ring(sched, backend, input);
        std::vector<size_t> bo(fr.size()), bl(fr.size());
        for (size_t q = 0; q < fr.size(); q++) { bo[q] = fr[q].off; bl[q] = fr[q].n; }
        if (!R) {
            for (size_t q = 0; q < fr.size(); q++) { ggml_backend_sched_upload_weight_file(sched, backend, input, input_cpy, bo[q], bl[q]); }
            return;
        }
        struct sched_rd_stream st;
        st.sched = sched; st.backend = backend; st.input = input; st.input_cpy = input_cpy; st.R = R; st.offs = bo.data(); st.lens = bl.data();
        st.slot.assign(fr.size(), -1);
        const int64_t t0 = ggml_time_us();
        g_moe_read_batch_fn(input, (int) fr.size(), bo.data(), bl.data(), ggml_backend_sched_rd_stream_dst, ggml_backend_sched_rd_stream_done, &st, g_moe_read_batch_ud);
        const int last = st.cur;
        st.cur = -1;
        ggml_backend_sched_rd_stream_close(st, last);
        g_up_stat[4] += (uint64_t) std::max<int64_t>(0, ggml_time_us() - t0 - st.excl_us);
        return;
    }
    const size_t slack = 3*4096;   // as GGML_SCHED_RD_SLOT: the block grid on both sides of a read and the alignment of its start
    struct sched_rd_ring * R = fr.size() > 1 ? ggml_backend_sched_rd_ring(sched, backend, input) : NULL;
    for (size_t k = 0; k < fr.size(); ) {
        // one round: the next runs that fit half the ring, several to a chunk
        size_t k1 = k;
        int n_slots = 0, slot = -1;
        size_t pos = GGML_SCHED_RD_SLOT;
        while (R && k1 < fr.size() && fr[k1].n <= GGML_SCHED_RD_CHUNK) {
            const size_t need = ((fr[k1].n + 4095) & ~(size_t) 4095) + slack;
            if (pos + need > GGML_SCHED_RD_SLOT) {
                if (n_slots == R->n/2) { break; }
                slot = ggml_backend_sched_rd_slot(R);
                if (slot < 0) { break; }
                n_slots++; pos = 0;
            }
            fr[k1].slot = slot; fr[k1].pos = pos;
            pos += need; k1++;
        }
        if (k1 - k < 2) {   // a long run, a single one, or no ring: the chunked read
            ggml_backend_sched_upload_weight_file(sched, backend, input, input_cpy, fr[k].off, fr[k].n);
            if (k1 > k) { R->used[fr[k].slot] = false; }
            k++;
            continue;
        }
        const int64_t t0 = ggml_time_us();
        char * base = (char *) ggml_backend_buffer_get_base(R->buf);
        std::atomic<size_t> next{k};
        auto work = [&]() {
            for (;;) {
                const size_t q = next.fetch_add(1);
                if (q >= k1) { return; }
                fr[q].got = ggml_moe_read(input, fr[q].off, fr[q].n, base + (size_t) fr[q].slot*GGML_SCHED_RD_SLOT + fr[q].pos, ((fr[q].n + 4095) & ~(size_t) 4095) + slack);
            }
        };
        const int n_th = (int) std::min<size_t>((size_t) g_moe_read_threads.load(), k1 - k);
        std::vector<std::thread> th;
        th.reserve((size_t) n_th);
        for (int t = 1; t < n_th; t++) { th.emplace_back(work); }
        work();
        for (auto & x : th) { x.join(); }
        g_up_stat[4] += (uint64_t) (ggml_time_us() - t0);
        for (size_t q = k; q < k1; q++) {
            if (fr[q].got) {
                ggml_backend_tensor_set_async(backend, input_cpy, fr[q].got, fr[q].off, fr[q].n);
                g_up_stat[2] += fr[q].n; g_up_stat[3] += 1;
            } else {
                ggml_backend_sched_upload_weight_file(sched, backend, input, input_cpy, fr[q].off, fr[q].n);
            }
            if (q + 1 == k1 || fr[q + 1].slot != fr[q].slot) {   // the chunk's last copy: its event frees the chunk
                ggml_backend_event_record(R->ev[fr[q].slot], backend);
                R->used[fr[q].slot] = true;
            }
        }
        k = k1;
    }
}
static void ggml_backend_sched_upload_weight(ggml_backend_sched_t sched, ggml_backend_t backend, const struct ggml_tensor * input, struct ggml_tensor * input_cpy, size_t off, size_t n) {
    ggml_backend_sched_upload_weight_ranges(sched, backend, input, input_cpy, &off, &n, 1);
}

// fork: [off, off + n) of a host weight into its copy on the card, on this backend's stream. Weights the expert cache can read direct (--moe read-direct: they stayed mapped) go from
// the file into pinned chunks at the SSD's queue depth; all others from their host memory, as ever. A failed read leaves the rest to the mapping.
// src_offs: where input_cpy's first byte lies in input (a view's part of its weight)
static void ggml_backend_sched_upload_weight_file(ggml_backend_sched_t sched, ggml_backend_t backend, const struct ggml_tensor * input, struct ggml_tensor * input_cpy, size_t off, size_t n, size_t src_offs) {
    size_t done = 0;
    struct sched_rd_ring * R = ggml_backend_sched_rd_ring(sched, backend, input);
    while (R && done < n) {
        const int i = ggml_backend_sched_rd_slot(R);
        if (i < 0) { break; }
        const size_t len = std::min(GGML_SCHED_RD_CHUNK, n - done);
        const int64_t t0 = ggml_time_us();
        const void * got = ggml_moe_read(input, src_offs + off + done, len, (char *) ggml_backend_buffer_get_base(R->buf) + (size_t) i*GGML_SCHED_RD_SLOT, GGML_SCHED_RD_SLOT);
        g_up_stat[4] += (uint64_t) (ggml_time_us() - t0);
        if (!got) { break; }
        ggml_backend_tensor_set_async(backend, input_cpy, got, off + done, len);
        ggml_backend_event_record(R->ev[i], backend);
        R->used[i] = true;
        g_up_stat[2] += len; g_up_stat[3] += 1;
        done += len;
    }
    if (done < n && !R && ggml_moe_read_serves(input)) {
        // no ring at all: a pageable chunk, one read and one copy at a time. Never input->data: a weight its file serves may have no bytes there (no-access space)
        static bool said = false;
        if (!said) { said = true; GGML_LOG_WARN("%s: no pinned read ring: %s and the file weights after it go through a pageable %d MiB chunk, one at a time\n", __func__, input->name, (int) (GGML_SCHED_RD_CHUNK >> 20)); }
        std::vector<char> tmp(GGML_SCHED_RD_SLOT);
        ggml_backend_synchronize(backend);   // the splits before may still read input_cpy
        while (done < n) {
            const size_t len = std::min(GGML_SCHED_RD_CHUNK, n - done);
            const void * got = ggml_moe_read(input, src_offs + off + done, len, tmp.data(), tmp.size());
            if (!got) { break; }
            ggml_backend_tensor_set(input_cpy, got, off + done, len);   // synchronous: tmp is free again on return
            g_up_stat[2] += len; g_up_stat[3] += 1;
            done += len;
        }
    }
    if (done < n) {
        ggml_backend_tensor_set_async(backend, input_cpy, (const char *) input->data + src_offs + off + done, off + done, n - done);
        g_up_stat[1] += n - done;
    }
}

// fork: the same upload for llama_context's copy callback (sched_copy_experts: the experts a chain or predicted pass uses that no card holds). It uploaded from
// input->data, the file mapping where the experts stayed mapped (DeepSeek, --moe map-guard: blk.0.ffn_gate_exps read through the mapping by cudaMemcpyAsync
// in a 117-token decode chain call and in the stream with predicted staging; page cache next to the RAM pool and 3-5 MiB of readahead per page fault).
GGML_FORK_API void ggml_backend_sched_upload_weight_fork(ggml_backend_sched_t sched, ggml_backend_t backend, const struct ggml_tensor * input, struct ggml_tensor * input_cpy, size_t off, size_t n);
void ggml_backend_sched_upload_weight_fork(ggml_backend_sched_t sched, ggml_backend_t backend, const struct ggml_tensor * input, struct ggml_tensor * input_cpy, size_t off, size_t n) {
    ggml_backend_sched_upload_weight(sched, backend, input, input_cpy, off, n);
}
// --moe batch-reads: the copy callback's runs of one weight in one call (one read queue per round instead of one read per run)
GGML_FORK_API void ggml_backend_sched_upload_runs_fork(ggml_backend_sched_t sched, ggml_backend_t backend, const struct ggml_tensor * input, struct ggml_tensor * input_cpy,
                                                             int n, const size_t * offs, const size_t * lens);
void ggml_backend_sched_upload_runs_fork(ggml_backend_sched_t sched, ggml_backend_t backend, const struct ggml_tensor * input, struct ggml_tensor * input_cpy,
                                         int n, const size_t * offs, const size_t * lens) {
    ggml_backend_sched_upload_weight_ranges(sched, backend, input, input_cpy, offs, lens, n);
}

// NVTX ranges (GGML_NVTX=1): the scheduler thread names what it is doing, Nsight Systems shows it with the CUDA calls it contains. Function pointers from the CUDA backend.
static void (*g_nvtx_push)(const char *) = NULL;
static void (*g_nvtx_pop)(void) = NULL;
static bool g_nvtx_on = false;
// The CUDA backend's range functions (GGML_NVTX=1, nsys timelines) are handed in by the library that can look the backend up (llama_context: ggml_backend_reg_by_name lives in
// the ggml library, not in ggml-base: a call from here is an unresolved symbol when ggml-base is linked as a DLL on Windows, and the Windows build failed on it).
GGML_API void ggml_backend_nvtx_set_fork(void (*push)(const char *), void (*pop)(void)) {
    g_nvtx_push = push;
    g_nvtx_pop  = pop;
    g_nvtx_on   = push && pop;
}
static void ggml_backend_nvtx_init() {}
// fork: each NVTX range is also a span of the dev event log (ggml-evlog-fork.h), named by its format string (the WAIT ranges go in as 'sync' spans by SYNC_TIMED)
struct ev_nvtx_frame { const char * name; uint64_t t0; };
static thread_local ev_nvtx_frame g_ev_nvtx[16];
static thread_local int g_ev_nvtx_n = 0;
#define EV_NVTX_FIRST(a, ...) a
static inline void ev_nvtx_push(const char * fmt) {
    if (g_ev_nvtx_n < 16) { g_ev_nvtx[g_ev_nvtx_n] = { strncmp(fmt, "WAIT", 4) == 0 ? nullptr : fmt, ggml_evlog_now() }; }
    g_ev_nvtx_n++;
}
static inline void ev_nvtx_pop() {
    if (g_ev_nvtx_n <= 0) { return; }
    g_ev_nvtx_n--;
    if (g_ev_nvtx_n < 16 && g_ev_nvtx[g_ev_nvtx_n].name) { ggml_evlog_rec(GGML_EV_SCHED, g_ev_nvtx[g_ev_nvtx_n].name, g_ev_nvtx[g_ev_nvtx_n].t0, ggml_evlog_now(), 0, 0); }
}
#define NVTX_PUSH(...) do { if (g_nvtx_on) { char _b[200]; snprintf(_b, sizeof _b, __VA_ARGS__); g_nvtx_push(_b); } if (GGML_EV_ON(GGML_EV_SCHED)) { ev_nvtx_push(EV_NVTX_FIRST(__VA_ARGS__, 0)); } } while (0)
#define NVTX_POP() do { if (g_nvtx_on) { g_nvtx_pop(); } if (GGML_EV_ON(GGML_EV_SCHED)) { ev_nvtx_pop(); } } while (0)
struct nvtx_scope { bool on; explicit nvtx_scope(const char * n) : on(g_nvtx_on) { if (on) { g_nvtx_push(n); } } ~nvtx_scope() { if (on) { g_nvtx_pop(); } } };   // a range that ends with the scope (also on early returns)

// Time the host thread spends in the blocking calls of the split loop, by call site (GGML_PF_STATS=1 prints them per big graph). Sites: 1 copy_input waits for the split's own
// card, 2 copy_input synchronous cross-card fallback, 3 the expert copy callback reading the router ids (llama_context::sched_copy_experts), 4 D2H fetches before a split,
// 5 the previous card before a split without inputs, 6 copy-ahead of the next split's inputs, 7 tracing, 8 end of an eval-callback split.
static std::atomic<long long> g_sync_us[10], g_sync_n[10];
void ggml_backend_sched_sync_stat_add(int site, long long us) {
    if (site >= 0 && site < 10) { g_sync_us[site].fetch_add(us); g_sync_n[site].fetch_add(1); }
}
#define SYNC_TIMED(site, call) do { NVTX_PUSH("WAIT site%d", site); const uint64_t _e0 = GGML_EV_ON(GGML_EV_SYNC) ? ggml_evlog_now() : 0; const int64_t _t = ggml_time_us(); call; NVTX_POP(); ggml_backend_sched_sync_stat_add(site, ggml_time_us() - _t); if (_e0) { ggml_evlog_rec(GGML_EV_SYNC, "sched wait", _e0, ggml_evlog_now(), site, 0); } } while (0)
// same, and with GGML_PF_STATS=2 the tensor and the backends of every wait over 1 ms are logged (which input makes the scheduler thread wait, and for whom)
#define SYNC_TIMED_NAMED(site, call, tname, sb, db) do { NVTX_PUSH("WAIT site%d %s %s->%s", site, tname, sb, db); const uint64_t _e0 = GGML_EV_ON(GGML_EV_SYNC) ? ggml_evlog_now() : 0; const int64_t _t = ggml_time_us(); call; NVTX_POP(); const int64_t _d = ggml_time_us() - _t; ggml_backend_sched_sync_stat_add(site, _d); \
    if (_e0) { ggml_evlog_rec(GGML_EV_SYNC, "sched wait named", _e0, ggml_evlog_now(), site, 0); } \
    static const bool _v = getenv("GGML_PF_STATS") && atoi(getenv("GGML_PF_STATS")) >= 2; \
    if (_v && _d > 1000) { GGML_LOG_WARN("sync-wait %lld us at site %d: input %s, from %s to %s abs %lld\n", (long long) _d, site, tname, sb, db, (long long) _t); } } while (0)

// fork: see the definitions below (the row padding behind the last expert of a copied expert tensor)
extern "C" {
    GGML_API void ggml_backend_tensor_zero_tail_fork(ggml_backend_t backend, struct ggml_tensor * tensor);
}
static size_t ggml_backend_sched_expert_pad(ggml_backend_sched_t sched, int backend_id, const struct ggml_tensor * in);

// fork: with the pipeline (n_copies > 1) a card's input copies of this copy index are free once the graph that used them before has finished on that card:
// one host wait for its event at the card's FIRST split of the graph. The event is recorded again behind every split, so the stock wait at the split that
// copies a user input waited for this graph's own earlier splits on the card wherever that split was not the card's first: the host followed the card split
// by split and the cards never overlapped (cache path, Qwen3.6 on two cards: inp_pos at the first full-attention layer, out_ids at the last layer; 18 waits
// of ~490 ms in one 12k request, nsys). Called before a split's input copies and before the copy-ahead of the next split.
// blocking_write: the caller writes the card's memory from the host outside its stream order (a synchronous copy); after a re-plan without a drain that
// write also waits for the graph before (bug-log 65). Writes queued on the card's stream need only the copy index's event (stream order does the rest).
static void ggml_backend_sched_first_wait(ggml_backend_sched_t sched, int backend_id, bool blocking_write = false) {
    if (sched->n_copies <= 1) { return; }
    int w[2];
    const int n = ggml_backend_sched_first_wait_copies_fork(sched->n_copies, sched->cur_copy, sched->prev_copy, sched->replan_nosync && blocking_write, w);
    for (int k = 0; k < n; k++) {
        uint32_t & done = k == 0 ? sched->ev_waited : sched->prev_waited;
        if (done >> backend_id & 1) { continue; }
        done |= 1u << backend_id;
        if (sched->events[backend_id][w[k]] != NULL) {
            SYNC_TIMED(1, ggml_backend_event_synchronize(sched->events[backend_id][w[k]]));
        }
    }
}

// the uploads from the CPU's graph memory queued on card b have read their source: the event right behind the last one (h2d_ev), else the whole card.
// Under the pipeline the card still runs the graph before: a whole-card drain waited for all of it and for this graph's splits queued since.
static void ggml_backend_sched_h2d_done(ggml_backend_sched_t sched, int b) {
    if (sched->h2d_ev[b] != NULL) { ggml_backend_event_synchronize(sched->h2d_ev[b]); } else { ggml_backend_synchronize(sched->backends[b]); }
}

static void ggml_backend_sched_copy_input(ggml_backend_sched_t sched, struct ggml_backend_sched_split * split, struct ggml_tensor * input, std::vector<ggml_backend_t> & d2h_pending) {
    // fork: nothing to copy (the output rows of a pass without outputs): no copy and no wait. The cache path's last layer sends its output rows' router picks to
    // the CPU: a host drain of the card at the end of every prompt pass, for 0 bytes (Qwen3.6 two cards, ffn_moe_topk-39 CUDA1 -> CPU, 33-52 ms a pass)
    if (ggml_nbytes(input) == 0) {
        return;
    }
    const int split_backend_id = split->backend_id;
    ggml_backend_t split_backend = sched->backends[split_backend_id];
    ggml_backend_t input_backend = ggml_backend_sched_get_tensor_backend(sched, input);
    struct ggml_tensor * input_cpy = tensor_copy(input, split_backend_id, sched->cur_copy);

    // fork: a VIEW of a user input is a user input too. The dense split hands every card its slice of the attention mask and of the KV row indices (ds_rows in
    // llama-graph.cpp); a slice lives in the same host buffer, written before the graph, but has no flag of its own, so it took the generic path below, which for a
    // CPU source drains the destination card on the host: 16 drains of ~240 ms in one 12k-token split pass of Qwen3.8-Flash-Next (attn_inp_kq_mask, 3.85 s of an
    // 8.2 s pass; nsys: the scheduler thread 5.2 s in cudaStreamSynchronize). The scheduler stood still, neither card got new work: the cards of the
    // dense split ran in turn, the x4 card idle 75-80% of every pass. The one-card graph reads the whole mask (flagged) and never took that path.
    const bool user_input = ggml_backend_sched_is_user_input(input);
    // fork: a user input goes to a card ONCE per graph. Every split that reads it gets it as an input, and all of them on one card share the same copy
    // (tensor_copy: one per input, card and copy index; it stays allocated until its last reader). The host data does not change while the graph runs, and the
    // first copy is ordered before the later readers on the card's stream, so the later copies only repeated the same bytes. Measured before
    // (Qwen3.8-Flash-Next 60k prompt, dense split x16 + x4): the attention mask rows went to each card once per attention layer, 12.5 times per pass, 24 GB per
    // pass into the x4 card at 63k cells (its 3.8 s upload wait of a 22.5 s pass) and the same 24 GB into the x16. Grows with tokens x cells.
    if (user_input && !g_in_done.insert(input_cpy).second) {
        return;
    }
    if (user_input && ggml_backend_dev_type(ggml_backend_get_device(split_backend)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
        ggml_backend_sched_link_add(ggml_backend_get_device(split_backend), NULL, ggml_nbytes(input));   // see sched_link_bytes
    }
    if (user_input) {
        // fork: a user input already sitting in host memory (positions, masks, output ids) is queued as an async upload on the destination card's own stream. Stream order puts
        // it after everything queued there before, which is what the drain below protects, and the host buffer is not rewritten before the next graph (the caller synchronizes
        // before setting new inputs). Measured (nsys + NVTX, OLMoE split over two cards): the drain before inp_pos held the scheduler thread 247 ms of a 396 ms pass.
        // GGML_SCHED_DRAIN=1 keeps the drain.
        static const bool drain_in = getenv("GGML_SCHED_DRAIN") && atoi(getenv("GGML_SCHED_DRAIN")) == 1;
        // fork: with the pipeline (events, n_copies > 1) too. The stock synchronous copy below writes the copy index's slot from the host, outside the card's
        // stream order; that is safe only while every graph keeps one layout. A stored plan (ggml_gallocr_plan_load_fork) places a graph of a new shape without a
        // sync, so the slot can hold tensors of the graph the card still runs: Qwen4 16k two cards, --moe pipe-stock=1, request 2: NaN logits or an
        // illegal address on CUDA1 at pass 2 (GGML_GALLOC_PLANS=0 passes). Queued on the card's stream, the write lands behind that graph.
        if (!drain_in && input->buffer && ggml_backend_buffer_is_host(input->buffer) &&
                split_backend->iface.set_tensor_async != NULL && ggml_is_contiguous(input) && ggml_is_contiguous(input_cpy) &&
                ggml_backend_dev_type(ggml_backend_get_device(split_backend)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            NVTX_PUSH("ASYNC user input %s -> %s", input->name, ggml_backend_name(split_backend));
            int64_t * ue = ggml_backend_sched_up_begin(split_backend, ggml_nbytes(input));   // the card's upload time (see ggml_sched_up_stamp)
            ggml_backend_tensor_set_input_fork(split_backend, input_cpy, input->data, 0, ggml_nbytes(input));
            ggml_backend_sched_up_end(split_backend, ue);
            // the host buffer is read when the copy runs, behind what the stream holds: the caller may not write it again before (bug-log 29: a layer-major chunk
            // got the next chunk's state rows, written by that chunk's set_inputs while this upload still waited behind the chunk before)
            ggml_backend_sched_in_mark(sched, input);
            NVTX_POP();
            return;
        }
        // inputs from the user must be copied immediately to prevent the user overwriting the data before the copy is done
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_sched_first_wait(sched, split_backend_id, true);   // once per graph and card, at its first split (the split loop): no wait for this graph's own splits
        } else {
            SYNC_TIMED_NAMED(1, ggml_backend_synchronize(split_backend), input->name, ggml_backend_name(input_backend), ggml_backend_name(split_backend));
        }
        NVTX_PUSH("TENSOR_COPY user input %s", input->name);
        const int64_t t_c = ggml_time_us();
        ggml_backend_tensor_copy(input, input_cpy);
        ggml_backend_sched_up_host(ggml_time_us() - t_c);
        NVTX_POP();
        return;
    }

    // fork: the experts of a range matmul of the multi-GPU prompt split that got no staging slot (no memory for the ring on this card). The stock path drains the
    // card on the HOST and then lets the copy callback read the router ids, again with a host wait: the scheduler thread stands still until this card is idle and
    // issues nothing for the other cards meanwhile (nsys, GLM 8k, x16 owner + x4 helper: the x16's own expert chain started 123 ms late in every layer). A big
    // batch uses every expert of the range, so the whole range is queued as one upload on the card's own compute stream: stream order puts it behind everything
    // that may still read that memory, and nothing waits on the host. The expert cache does not see these experts (as with the staging ring).
    // GGML_SCHED_RANGE_ASYNC=0 restores the callback.
    if (ggml_backend_sched_is_host_weight(input) && split->graph.n_nodes > 0 && split_backend->iface.set_tensor_async != NULL &&
            sched->events[split_backend_id][sched->cur_copy] == NULL &&
            ggml_backend_dev_type(ggml_backend_get_device(split_backend)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
        static const bool range_async = !(getenv("GGML_SCHED_RANGE_ASYNC") && atoi(getenv("GGML_SCHED_RANGE_ASYNC")) == 0);
        const struct ggml_tensor * n0 = split->head;
        if (range_async && n0->op == GGML_OP_MUL_MAT_ID && ggml_fork_mmid_range_hi(n0) > ggml_fork_mmid_range_lo(n0) && n0->src[0] == input_cpy && input->ne[2] > 0 &&
                ggml_is_contiguous(input) && ggml_is_contiguous(input_cpy)) {
            const int64_t lo = ggml_fork_mmid_range_lo(n0), hi = std::min<int64_t>(ggml_fork_mmid_range_hi(n0), input->ne[2]);
            if (hi > lo) {
                const size_t esz = input->nb[2];
                const size_t off = (size_t) lo*esz;
                const size_t pad = hi < input->ne[2] ? ggml_backend_sched_expert_pad(sched, split_backend_id, input) : 0;
                NVTX_PUSH("ASYNC expert range %s [%d,%d) -> %s", input->name, (int) lo, (int) hi, ggml_backend_name(split_backend));
                int64_t * ue = ggml_backend_sched_up_begin(split_backend, (size_t) (hi - lo)*esz + pad);
                ggml_backend_sched_upload_weight(sched, split_backend, input, input_cpy, off, (size_t) (hi - lo)*esz + pad);
                ggml_backend_sched_upload_add(ggml_backend_get_device(split_backend), (uint64_t) (hi - lo)*esz);
                if (hi == input->ne[2]) {
                    ggml_backend_tensor_zero_tail_fork(split_backend, input_cpy);
                }
                ggml_backend_sched_up_end(split_backend, ue);
                NVTX_POP();
                return;
            }
        }
    }

    // fork: a whole weight in host memory is queued on the card's own stream too, on a scheduler without the expert cache's copy callback (the picture and sound
    // encoders, their weights wait in RAM): stream order puts it behind everything that may still read that memory, and a weight's host bytes never change. The
    // path below drains the card and copies on the host once per weight: 334 times a picture of Qwen4's encoder, 0.07 s against the 0.03 s of its 0.9 GB on the
    // link (ten 2048x1536 pictures). GGML_SCHED_WEIGHT_ASYNC=0 restores it.
    if (sched->callback_copy == NULL && ggml_backend_sched_is_host_weight(input) && split_backend->iface.set_tensor_async != NULL &&
            sched->events[split_backend_id][sched->cur_copy] == NULL && !ggml_moe_read_serves(input) && !(input->view_src && ggml_moe_read_serves(input->view_src)) &&
            ggml_backend_dev_type(ggml_backend_get_device(split_backend)) == GGML_BACKEND_DEVICE_TYPE_GPU && ggml_is_contiguous(input) && ggml_is_contiguous(input_cpy)) {
        static const bool weight_async = !(getenv("GGML_SCHED_WEIGHT_ASYNC") && atoi(getenv("GGML_SCHED_WEIGHT_ASYNC")) == 0);
        if (weight_async) {
            ggml_backend_sched_link_add(ggml_backend_get_device(split_backend), NULL, ggml_nbytes(input));
            int64_t * ue = ggml_backend_sched_up_begin(split_backend, ggml_nbytes(input));
            ggml_backend_tensor_set_async(split_backend, input_cpy, input->data, 0, ggml_nbytes(input));
            if (ggml_is_quantized(input_cpy->type)) { ggml_backend_tensor_zero_tail_fork(split_backend, input_cpy); }
            ggml_backend_sched_up_end(split_backend, ue);
            return;
        }
    }

    // fork: a tensor a CPU split computed goes to its card as an upload queued on that card's own stream, as a user input does above: stream order puts it behind
    // everything queued there before, which is all the drain below protects, and the host waits for nothing. Its source is the CPU's graph memory, which a later
    // CPU split may write again: that split waits for the upload first (h2d_pending, the split loop). With the drain the host stood still until the layer's cache
    // chain had ended, and the card then idled for the copy and the next launch, once per layer: Qwen3.8 IQ3_S decode on 2 x 3090, GGML_SCHED_PROF=1, 2.67 ms of a
    // 15.1 ms graph in "wait before GPU". GGML_SCHED_H2D_ASYNC=0 keeps the drain.
    static const bool h2d_async = !(getenv("GGML_SCHED_H2D_ASYNC") && atoi(getenv("GGML_SCHED_H2D_ASYNC")) == 0);
    if (h2d_async && !ggml_backend_sched_is_host_weight(input) &&
            split_backend->iface.set_tensor_async != NULL && input->buffer && ggml_backend_buffer_is_host(input->buffer) &&
            ggml_backend_dev_type(ggml_backend_get_device(input_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU &&
            ggml_backend_dev_type(ggml_backend_get_device(split_backend)) == GGML_BACKEND_DEVICE_TYPE_GPU &&
            ggml_is_contiguous(input) && ggml_is_contiguous(input_cpy) && !ggml_is_quantized(input_cpy->type)) {
        ggml_backend_sched_link_add(ggml_backend_get_device(split_backend), NULL, ggml_nbytes(input));   // see sched_link_bytes
        int64_t * ue = ggml_backend_sched_up_begin(split_backend, ggml_nbytes(input));
        ggml_backend_tensor_set_input_fork(split_backend, input_cpy, input->data, 0, ggml_nbytes(input));
        ggml_backend_sched_up_end(split_backend, ue);
        sched->h2d_pending |= 1u << split_backend_id;
        if (sched->h2d_ev[split_backend_id] == NULL) {
            ggml_backend_dev_props props;
            ggml_backend_dev_get_props(ggml_backend_get_device(split_backend), &props);
            if (props.caps.events) { sched->h2d_ev[split_backend_id] = ggml_backend_event_new(ggml_backend_get_device(split_backend)); }
        }
        if (sched->h2d_ev[split_backend_id] != NULL) { ggml_backend_event_record(sched->h2d_ev[split_backend_id], split_backend); }
        ggml_backend_sched_in_mark(sched, input);   // bug-log 29: the caller's next input writes wait for it too (one door for every async upload from host memory)
        return;
    }

    // wait for the split backend to finish using the input before overwriting it
    if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
        ggml_backend_event_wait(split_backend, sched->events[split_backend_id][sched->cur_copy]);
    } else {
        // No copy events (one input copy: no pipeline parallelism, e.g. experts in host memory). The copy must not overwrite input_cpy before the destination card has finished
        // everything queued on it so far. The stock code drains the destination stream on the HOST here, which stops the scheduler thread until that card is idle: nothing else
        // gets queued meanwhile, on either card. Measured (nsys + NVTX, OLMoE 3.4k-token prompt, expert split over two cards): 271 ms of a 415 ms pass in these drains, for the
        // router ids, the normed hidden state, the router weights and the layer output crossing the cards.
        // Same ordering on the GPU instead: an event at the tail of the destination stream, and the SOURCE stream (where the async peer copy runs) waits for it. Only for an
        // input coming from another GPU backend with events; anything else (CPU inputs, backends without events) keeps the drain. GGML_SCHED_DRAIN=1 restores the drain everywhere.
        static const bool drain = getenv("GGML_SCHED_DRAIN") && atoi(getenv("GGML_SCHED_DRAIN")) == 1;
        bool waited = false;
        // Third form, the one used when the backend offers it (g_xcopy_dst_ordered): the copy runs in two halves through pinned host memory, the read on the source
        // stream and the WRITE on the destination's own stream. Stream order on the destination is then the whole protection, nobody waits for anybody here, and the
        // source card's compute is never parked behind the destination card. nsys, OLMoE 3.4k tokens, x16 owner + x4 helper, with the tail wait: the 110 KB router
        // weights for the x4's `down` sat in the x16's compute stream until the x4 had finished `gate` and `up` and one of its own expert uploads, about 11 ms per layer
        // with no kernel on the x16; the hidden state itself held the x16's stream for the 5.8 ms the x4's link needs to take it.
        if (!drain && input_backend != split_backend && split_backend->iface.cpy_tensor_async != NULL &&
                g_xcopy_dst_ordered != NULL && g_xcopy_dst_ordered(input_backend, split_backend)) {
            waited = true;
        }
        // An event belongs to its backend: a CUDA stream cannot wait on a Vulkan event (CUDA + Vulkan split, b15807: abort "invalid device context",
        // tests/test-sched-mixed-fork.cpp). Cards of two backends keep the drain.
        if (!waited && !drain && input_backend != split_backend && split_backend->iface.cpy_tensor_async != NULL &&
                ggml_backend_dev_type(ggml_backend_get_device(input_backend)) == GGML_BACKEND_DEVICE_TYPE_GPU &&
                ggml_backend_dev_type(ggml_backend_get_device(split_backend)) == GGML_BACKEND_DEVICE_TYPE_GPU &&
                ggml_backend_dev_backend_reg(ggml_backend_get_device(input_backend)) == ggml_backend_dev_backend_reg(ggml_backend_get_device(split_backend))) {
            if (sched->tail_ev[split_backend_id] == NULL) {
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(ggml_backend_get_device(split_backend), &props);
                if (props.caps.events) { sched->tail_ev[split_backend_id] = ggml_backend_event_new(ggml_backend_get_device(split_backend)); }
            }
            if (sched->tail_ev[split_backend_id] != NULL) {
                NVTX_PUSH("DEVICE-WAIT %s: %s waits for the tail of %s", input->name, ggml_backend_name(input_backend), ggml_backend_name(split_backend));
                ggml_backend_event_record(sched->tail_ev[split_backend_id], split_backend);
                ggml_backend_event_wait(input_backend, sched->tail_ev[split_backend_id]);
                NVTX_POP();
                waited = true;
            }
        }
        if (!waited) {
            SYNC_TIMED_NAMED(9, ggml_backend_synchronize(split_backend), input->name, ggml_backend_name(input_backend), ggml_backend_name(split_backend));
        }
    }

    if (sched->callback_copy != NULL && ggml_backend_sched_is_host_weight(input)) {
        int64_t * ue = ggml_backend_sched_up_begin(split_backend, ggml_nbytes(input));   // the experts the callback uploads (and copies from the card's cache)
        const bool done = sched->callback_copy(split_backend, input, input_cpy, &split->graph, sched->callback_copy_user_data);
        ggml_backend_sched_up_end(split_backend, ue);
        if (done) {
            return;
        }
    }

    // fork: a dense weight streamed from its file (the loader left it in the no-access space; the expert cache registered its file place, ggml_backend_set_moe_read_fn_fork):
    // read from the file into the card's pinned ring and uploaded on the split's stream; nothing reads input->data (dense beyond VRAM and RAM is seek-read)
    // a view of a streamed weight, whole (K3.1: ggml_reshape_3d(ssm_a)) or a part, reads its base's file bytes
    size_t wsrc_offs;
    const struct ggml_tensor * wsrc = ggml_moe_read_base(input, &wsrc_offs);
    if (ggml_backend_sched_is_host_weight(input) && wsrc && wsrc->ne[2] <= 1 &&
            ggml_backend_dev_type(ggml_backend_get_device(split_backend)) == GGML_BACKEND_DEVICE_TYPE_GPU && ggml_is_contiguous(input) && ggml_is_contiguous(input_cpy)) {
        int64_t * ue = ggml_backend_sched_up_begin(split_backend, ggml_nbytes(input));
        ggml_backend_sched_upload_weight_file(sched, split_backend, wsrc, input_cpy, 0, ggml_nbytes(input), wsrc_offs);
        if (ggml_is_quantized(input_cpy->type)) { ggml_backend_tensor_zero_tail_fork(split_backend, input_cpy); }
        ggml_backend_sched_up_end(split_backend, ue);
        return;
    }

    // GGML_SCHED_D2H_ASYNC=0 turns off: a CPU split's inputs from a GPU are fetched async (ordered after their producers on that
    // GPU's stream) and each source backend is synced once after all inputs, instead of a synchronous copy + sync per input tensor
    static const bool d2h_async = !(getenv("GGML_SCHED_D2H_ASYNC") && atoi(getenv("GGML_SCHED_D2H_ASYNC")) == 0);
    if (d2h_async && input_cpy->buffer && ggml_backend_buffer_is_host(input_cpy->buffer) &&
            ggml_backend_dev_type(ggml_backend_get_device(split_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU &&
            input_backend->iface.get_tensor_async && ggml_is_contiguous(input) && ggml_is_contiguous(input_cpy)) {
        ggml_backend_tensor_get_async(input_backend, input, input_cpy->data, 0, ggml_nbytes(input));
        if (std::find(d2h_pending.begin(), d2h_pending.end(), input_backend) == d2h_pending.end()) {
            d2h_pending.push_back(input_backend);
        }
        return;
    }

    {   // link traffic (see sched_link_bytes): a card's input from another card, or from host memory (a tensor computed on the CPU, a weight copied whole)
        ggml_backend_dev_t dd = ggml_backend_get_device(split_backend), sd = ggml_backend_get_device(input_backend);
        if (ggml_backend_dev_type(dd) == GGML_BACKEND_DEVICE_TYPE_GPU && dd != sd) {
            // the copy's bytes: a layer's rows inside the KV record span every layer's, but only its own cross (MiniMax M3.1 counted 94 GB a pass, 3 GB crossed)
            ggml_backend_sched_link_add(dd, ggml_backend_dev_type(sd) == GGML_BACKEND_DEVICE_TYPE_GPU ? sd : NULL, ggml_nbytes(input_cpy));
        }
    }
    // try async copy, but if not possible, we can still use a sync copy without synchronizing the dst backend, since we handle the synchronization here with multiple copies and events
    // TODO: add public function to facilitate this, since applications do not have direct access to the backend interface
    // fork: a copy between two GPUs is a hand-off on both cards' links; the split loop releases the cards' staging slots behind it (see "release of a staging slot")
    if (input_backend != split_backend && ggml_backend_dev_type(ggml_backend_get_device(input_backend)) == GGML_BACKEND_DEVICE_TYPE_GPU &&
            ggml_backend_dev_type(ggml_backend_get_device(split_backend)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
        for (int b = 0; b < sched->n_backends; b++) {
            if (sched->backends[b] == input_backend || sched->backends[b] == split_backend) { sched->xcopy_touched |= 1u << b; }
            if (sched->backends[b] == input_backend) { sched->xcopy_src |= 1u << b; }
        }
    }
    GGML_OC(wait(input_backend, (const char *) input + 1));   // the copy waits for its halves that are on their way (ggml_backend_sched_crossings)
    GGML_OC(wait(split_backend, (const char *) input + 2));
    if (!ggml_backend_cpy_tensor_async_hz(input_backend, split_backend, input, input_cpy)) {
        SYNC_TIMED_NAMED(2, ggml_backend_synchronize(input_backend), input->name, ggml_backend_name(input_backend), ggml_backend_name(split_backend));
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_sched_first_wait(sched, split_backend_id, true);   // the copy index is free once per graph (the card's first split), as for a user input
        } else {
            SYNC_TIMED_NAMED(2, ggml_backend_synchronize(split_backend), input->name, ggml_backend_name(input_backend), ggml_backend_name(split_backend));
        }
        NVTX_PUSH("TENSOR_COPY sync-copy %s %s->%s", input->name, ggml_backend_name(input_backend), ggml_backend_name(split_backend)); const int64_t _tc = ggml_time_us(); ggml_backend_tensor_copy(input, input_cpy); NVTX_POP(); ggml_backend_sched_sync_stat_add(2, ggml_time_us() - _tc);
        if (ggml_backend_dev_type(ggml_backend_get_device(input_backend)) != GGML_BACKEND_DEVICE_TYPE_GPU) { ggml_backend_sched_up_host(ggml_time_us() - _tc); }   // from host memory: the card's upload time
    }
    // fork: a quantized tensor copied whole into this graph's memory (a dense weight one card reads from another card in a split graph) gets zeros behind it,
    // on the destination's stream before any matmul there reads past its last row (see ggml_backend_tensor_zero_tail_fork). The graph memory is not a COMPUTE
    // buffer any more (the compute alias places it in the expert pool, a WEIGHTS buffer), so the matmuls' own clear of a temporary tensor's padding is skipped.
    // Measured (GGML_SCHED_NAN_CHECK=1): Qwen3.8-Flash-Next, dense split after a 40k prompt, CUDA0's copy of blk.5.ffn_down_shexp [640, 2560]
    // IQ4_NL: NaN in the last element of every output row, then '!!!!'; the bytes behind the copy were what an expert upload or another tensor had left there.
    if (ggml_is_quantized(input_cpy->type) && ggml_backend_dev_type(ggml_backend_get_device(split_backend)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
        ggml_backend_tensor_zero_tail_fork(split_backend, input_cpy);
    }
}



// the staging ring of card `dev`; created on first use with the configured slot count (NULL when the table of rings is full)
// fork: the fence ledger of every scheduler in the process (ggml_backend_sched_fence_claim)
static std::mutex   g_fl_mu;
static fence_ledger g_fl;
static int64_t      g_fl_waits = 0, g_fl_host = 0, g_fl_host_us = 0;   // guarded by g_fl_mu

static struct sched_pf_ring * ggml_backend_sched_pf_ring_for(ggml_backend_sched_t sched, ggml_backend_dev_t dev) {
    for (int r = 0; r < sched->prefetch_n_rings; r++) {
        if (sched->prefetch_ring[r].dev == dev) {
            return &sched->prefetch_ring[r];
        }
    }
    if (sched->prefetch_n_rings >= GGML_SCHED_MAX_PF_RINGS) {
        return NULL;
    }
    struct sched_pf_ring * R = &sched->prefetch_ring[sched->prefetch_n_rings++];
    R->dev     = dev;
    R->n_slots = sched->prefetch_n_slots;
    return R;
}

// ---- prefetch overlap helpers ----------------------------------------------------------------------------------------------------------------
// The split whose first node is a MUL_MAT_ID over a host-resident weight and a batch large enough that nearly every expert is used (ids >= 2 x
// experts): its full expert tensor is staged on a second stream while the previous split computes.
// fork: --moe dense-prefetch (default on, 0: off): a matmul over a dense weight that waits in RAM is staged the same way (a layer that left the card for a long prompt, a layer of the
// CPU whose prompt passes the card computes): the next matrix crosses the link while the card computes this one, instead of at the start of its own split.
extern "C" GGML_API void ggml_backend_sched_set_dense_pf_fork(ggml_backend_sched_t sched, bool on);
void ggml_backend_sched_land_ahead_fork(ggml_backend_sched_t sched, bool on) { sched->land_ahead = on; }
void ggml_backend_sched_set_dense_pf_fork(ggml_backend_sched_t sched, bool on) { sched->dense_pf = on; }   // models without experts only: the rings of the others hold experts
// the id range of an expert matmul; none (0, 0) for a dense one: these op slots mean nothing there (ggml-op-slots-fork.h)
static int64_t ggml_backend_sched_range_lo(const struct ggml_tensor * n) { return n->op == GGML_OP_MUL_MAT_ID ? ggml_fork_mmid_range_lo(n) : 0; }
static int64_t ggml_backend_sched_range_hi(const struct ggml_tensor * n) { return n->op == GGML_OP_MUL_MAT_ID ? ggml_fork_mmid_range_hi(n) : 0; }
// a node of the split looks into the copy through a view: the view took its address when the graph was placed, so the copy cannot point at a slot
static bool ggml_backend_sched_copy_viewed(const struct ggml_backend_sched_split * s, const struct ggml_tensor * cpy) {
    for (int i = 0; i < s->graph.n_nodes; i++) {
        if (s->graph.nodes[i]->view_src == cpy) { return true; }
        for (int k = 0; k < GGML_MAX_SRC; k++) { if (s->graph.nodes[i]->src[k] && s->graph.nodes[i]->src[k]->view_src == cpy) { return true; } }
    }
    return false;
}

static bool ggml_backend_sched_prefetch_target(ggml_backend_sched_t sched, struct ggml_backend_sched_split * s, ggml_tensor ** input, ggml_tensor ** input_cpy, int * why = nullptr) {
    // why (GGML_PF_STATS): 1 split has no inputs, 2 its first node is not a MUL_MAT_ID, 3 its weight is not one of its inputs, 4 the weight is not host-resident, 5 few ids
    int dummy; if (!why) { why = &dummy; }
    if (s->graph.n_nodes == 0 || s->n_inputs == 0) {
        *why = 1;
        return false;
    }
    ggml_tensor * node = s->head;
    const bool dense = node->op == GGML_OP_MUL_MAT && sched->dense_pf &&
        ggml_backend_dev_type(ggml_backend_get_device(sched->backends[s->backend_id])) == GGML_BACKEND_DEVICE_TYPE_GPU;
    if (node->op != GGML_OP_MUL_MAT_ID && !dense) {
        *why = 2;
        return false;
    }
    // The expert matmuls of the multi-GPU prompt split (each card an id range [lo, hi), op_params 8 and 9) are staged ahead like any other (per-card rings and lookahead).
    // GGML_PF_SPLIT=0 keeps them out: their copies are then the layer's own transfer, issued for both cards together by the copy-ahead before either chain is launched.
    // Measured (nsys, GLM 8k, 25% on the x4 card): without the staging the x16's upload of the layer (1 GB, 38 ms) ran in front of its compute, 229 gaps over 5 ms
    // with no kernel on either card, 8.4 s in all, the pass 20.75 s against 17.4 s with it.
    static const bool pf_split = !(getenv("GGML_PF_SPLIT") && atoi(getenv("GGML_PF_SPLIT")) == 0);
    if (!pf_split && ggml_backend_sched_range_hi(node) > ggml_backend_sched_range_lo(node)) {
        *why = 6;
        return false;
    }
    for (int i = 0; i < s->n_inputs; i++) {
        ggml_tensor * cand = s->inputs[i];
        if (ggml_backend_sched_is_user_input(cand)) {
            continue;
        }
        ggml_tensor * cand_cpy = tensor_copy(cand, s->backend_id, sched->cur_copy);
        if (node->src[0] != cand_cpy) {
            continue;
        }
        if (!ggml_backend_sched_is_host_weight(cand)) {
            *why = 4;
            return false;
        }
        if (dense) {
            if (!ggml_is_contiguous(cand) || cand->ne[2] != 1 || cand->ne[3] != 1 || ggml_backend_sched_copy_viewed(s, cand_cpy)) {
                *why = 6;
                return false;
            }
            *input = cand;
            *input_cpy = cand_cpy;
            return true;
        }
        const ggml_tensor * ids = node->src[2];
        // few ids: the pass needs a part of the experts, so the copy callback uploads just those once the router's ids are known. GGML_PF_FEW = ids per expert below which that holds.
        static const int64_t pf_few = getenv("GGML_PF_FEW") ? atoll(getenv("GGML_PF_FEW")) : 2;
        if (ids->ne[0]*ids->ne[1] < pf_few*cand->ne[2]) {
            *why = 5;
            return false;
        }
        *input = cand;
        *input_cpy = cand_cpy;
        return true;
    }
    *why = 3;
    return false;
}

// fork: the row padding behind the last expert of a copied expert tensor.
// A quantized matmul on the device reads whole tiles of a row (512 values). For a row whose length is not a multiple of the tile it reads past the row's end:
// into the next row, for the last row of an expert into the next expert, and for the last row of the LAST expert past the end of the tensor, into the padding
// the buffer type adds to the allocation for exactly this. What is read there is multiplied by zeros, so only a NaN or an infinity matters (0 x NaN = NaN in
// the row's sum). A weights buffer zeroes that padding when the tensor is created. A copy made for one graph does not: a staging slot of the upload ring or
// the tensor's copy in the compute buffer holds whatever was there before.
// Measured: Qwen3.8-Flash-Next, `down` tensors [640, 2560, 512] IQ4_NL (640 is not a multiple of 512). While every pass staged the same ranges, the bytes
// behind a staged tensor were the tail of the same kind of tensor and decoded to finite numbers. After the cards' expert shares had changed between two
// passes (other slot sizes, other places) they decoded to NaN: 5 values of layer 11's output, the last row for the tokens routed to the last expert, and
// every later token through the recurrent layers (perplexity NaN in the second chunk, 5 runs of 6). The same hole is in every path that copies a tensor up
// to its end: each of them now writes zeros behind it (ggml_backend_tensor_zero_tail_fork).
void ggml_backend_tensor_zero_tail_fork(ggml_backend_t backend, struct ggml_tensor * tensor) {
    if (tensor == NULL || tensor->buffer == NULL || tensor->data == NULL) { return; }
    const size_t nb   = ggml_nbytes(tensor);
    const size_t full = ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(tensor->buffer), tensor);
    if (full <= nb) { return; }   // no padding: the rows are whole tiles, or the type is not quantized
    static const std::vector<uint8_t> zeros(16384, 0);
    const size_t n = std::min(full - nb, zeros.size());
    struct ggml_tensor t = {};
    t.type   = GGML_TYPE_I8;
    t.buffer = tensor->buffer;
    t.data   = (char *) tensor->data + nb;
    t.ne[0] = (int64_t) n; t.ne[1] = t.ne[2] = t.ne[3] = 1;
    t.nb[0] = 1; t.nb[1] = t.nb[2] = t.nb[3] = n;
    ggml_backend_tensor_set_async(backend, &t, zeros.data(), 0, n);
}

// what the device may read behind the last expert of a range that does not end at the tensor's end: the same row padding, taken from the next expert
static size_t ggml_backend_sched_expert_pad(ggml_backend_sched_t sched, int backend_id, const struct ggml_tensor * in) {
    const size_t full = ggml_backend_buft_get_alloc_size(ggml_backend_get_default_buffer_type(sched->backends[backend_id]), in);
    const size_t tail = full > ggml_nbytes(in) ? full - ggml_nbytes(in) : 0;
    return std::min<size_t>(in->nb[2], std::max<size_t>(512, tail));
}

// Bytes a staging slot needs for the expert matmul that is the first node of split `s` and reads the host tensor `in`: the whole tensor as the device reads it
// (padded rows), or, for a matmul that owns an id range [lo, hi) (multi-GPU prompt split), only that range with the same tail padding. Sized for the whole
// tensor, the slots of a card that holds 30% of the experts were 3.3 times too large: on GLM-5.3-Flash (789 MB per expert tensor, 6 slots) the card on the slow
// link needed 4.7 GB of lent blocks, got none, and ran without the upload ring (nsys: its uploads inside its compute stream, the other card idle 123 ms per
// layer). GGML_PF_COMPACT=0 restores whole-tensor slots.
static size_t ggml_backend_sched_prefetch_bytes(ggml_backend_sched_t sched, const struct ggml_backend_sched_split * s, const struct ggml_tensor * in) {
    static const bool compact = !(getenv("GGML_PF_COMPACT") && atoi(getenv("GGML_PF_COMPACT")) == 0);
    const size_t full = ggml_backend_buft_get_alloc_size(ggml_backend_get_default_buffer_type(sched->backends[s->backend_id]), in);
    const struct ggml_tensor * node = s->head;
    if (compact && ggml_backend_sched_range_hi(node) > ggml_backend_sched_range_lo(node) && in->ne[2] > 0) {
        const int64_t lo = ggml_backend_sched_range_lo(node), hi = std::min<int64_t>(ggml_backend_sched_range_hi(node), in->ne[2]);
        const size_t tail = full > ggml_nbytes(in) ? full - ggml_nbytes(in) : 0;
        if (hi > lo) { return std::min(full, (size_t) (hi - lo)*in->nb[2] + std::max<size_t>(512, tail) + 512); }
    }
    return full;
}

// fork: dense weights staged ahead since the last read (their bytes and count), and the bytes and count of all that the current graph could stage on card `dev`
static std::atomic<uint64_t> g_dense_pf_b { 0 }, g_dense_pf_n { 0 };
extern "C" GGML_API void ggml_backend_sched_dense_pf_took_fork(uint64_t * bytes, uint64_t * n);
void ggml_backend_sched_dense_pf_took_fork(uint64_t * bytes, uint64_t * n) { *bytes = g_dense_pf_b.exchange(0); *n = g_dense_pf_n.exchange(0); }
// The passes that were timed on their card, by the graph: the same weights read by the same splits. A schedule of its own for every picture or prompt finds them here. One for each length that is
// half as long again; never freed, the card writes into them
struct dense_timed { ggml_backend_dev_t dev; uint64_t graph; dense_clock c; };
static std::mutex g_dense_mu;
static std::vector<std::unique_ptr<dense_timed>> g_dense_timed;
static std::map<ggml_backend_dev_t, double> g_dense_link;   // bytes a second to a card, as ggml_backend_sched_dense_ring_fork got it
static const dense_clock * ggml_backend_sched_dense_clock(ggml_backend_dev_t dev, uint64_t graph, double rows, bool done) {   // of the length nearest to this one, NULL: none. Under g_dense_mu
    const dense_clock * best = NULL;
    for (const auto & t : g_dense_timed) {
        if (t->dev == dev && t->graph == graph && (!done || t->c.done()) && (best == NULL || t->c.off(rows) < best->off(rows))) { best = &t->c; }
    }
    return best;
}
// the dense weights that the current graph can send ahead to card `dev`: who reads them, and how long its splits compute (ggml-dense-ring-fork.h): timed, else from rate, the card's weight bytes x
// rows a second. rows: of a product, on average
struct dense_graph { dense_ring r; uint64_t key = 14695981039346656037u; double rows = 0.0; bool timed = false; };
static dense_graph ggml_backend_sched_dense_graph(ggml_backend_sched_t sched, ggml_backend_dev_t dev, double rate) {
    dense_graph g;
    dense_ring & r = g.r;
    if (!sched->dense_pf) { return g; }
    r.s.assign(sched->n_splits, 0.0);
    r.x.assign(sched->n_splits, 0.0);
    std::unordered_map<const ggml_tensor *, size_t> at;   // copy -> its number in r.it
    double work = 0.0, read = 0.0;
    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * s = &sched->splits[i];
        if (s->graph.n_nodes == 0 || ggml_backend_get_device(sched->backends[s->backend_id]) != dev) { continue; }
        for (int j = 0; j < s->n_inputs; j++) {
            const ggml_backend_t from = ggml_backend_sched_get_tensor_backend(sched, s->inputs[j]);
            if (from && ggml_backend_get_device(from) != dev && ggml_backend_dev_type(ggml_backend_get_device(from)) == GGML_BACKEND_DEVICE_TYPE_GPU) { r.x[i] += (double) ggml_nbytes(s->inputs[j]); }
        }
        ggml_tensor * in = NULL, * cpy = NULL;
        if (s->head->op == GGML_OP_MUL_MAT && ggml_backend_sched_prefetch_target(sched, s, &in, &cpy) && at.emplace(cpy, r.it.size()).second) {
            r.it.push_back({ i, i, GGML_PAD(ggml_backend_sched_prefetch_bytes(sched, s, in), 256) });
        }
        for (int k = 0; k < s->graph.n_nodes && !at.empty(); k++) {
            const ggml_tensor * n = s->graph.nodes[k];
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                const auto it = n->src[j] ? at.find(n->src[j]) : at.end();
                if (it == at.end()) { continue; }
                r.it[it->second].last = i;
                if (n->op == GGML_OP_MUL_MAT && j == 0) {
                    r.s[i] += (double) ggml_nbytes(n->src[0]) * (double) ggml_nrows(n->src[1]);
                    read   += (double) ggml_nbytes(n->src[0]);
                }
            }
        }
        work += r.s[i];
    }
    if (r.it.empty() || read <= 0.0) { return g; }
    g.rows = work / read;
    const auto mix = [&](uint64_t v) { g.key = (g.key ^ v) * 1099511628211u; };
    mix((uint64_t) sched->n_splits);
    for (const dense_ring::item & x : r.it) { mix((uint64_t) x.first); mix((uint64_t) x.last); mix(x.b); }
    std::lock_guard<std::mutex> lk(g_dense_mu);
    const dense_clock * c = ggml_backend_sched_dense_clock(dev, g.key, g.rows, true);
    if (c) {
        r.s     = c->seconds(g.rows);
        g.timed = true;
    } else {
        for (double & v : r.s) { v /= rate; }
    }
    return g;
}
// bytes of the buffer for them, at most `room`, 0: none. link: bytes a second to the card; it and rate 0: not known. hand > 0: the weight that is read and the next `hand` ones.
// send_b: what the graph sends; rows: of a product, on average; wait_s: how long the card waits for uploads all the same, -1: its speed is not known yet, -2: nor the link's
extern "C" GGML_API size_t ggml_backend_sched_dense_ring_fork(ggml_backend_sched_t sched, ggml_backend_dev_t dev, size_t room, double link, double rate, int hand, size_t * send_b, double * rows, double * wait_s);
size_t ggml_backend_sched_dense_ring_fork(ggml_backend_sched_t sched, ggml_backend_dev_t dev, size_t room, double link, double rate, int hand, size_t * send_b, double * rows, double * wait_s) {
    const dense_graph g = ggml_backend_sched_dense_graph(sched, dev, rate > 0.0 ? rate : 1.0);
    const bool known = link > 0.0 && (g.timed || rate > 0.0);
    *send_b = 0;
    for (const dense_ring::item & x : g.r.it) { *send_b += x.b; }
    *rows = g.rows;
    const size_t b = g.r.size(room, known ? link : 0.0, GGML_SCHED_MAX_PREFETCH_SLOTS, hand);
    *wait_s = *send_b == 0 ? 0.0 : known ? g.r.wait(g.r.plan(b, GGML_SCHED_MAX_PREFETCH_SLOTS, link), link) : link > 0.0 ? -1.0 : -2.0;
    if (b > 0 && !known && link > 0.0) { sched->dense_guess = true; }
    std::lock_guard<std::mutex> lk(g_dense_mu);
    g_dense_link[dev] = link;
    return b;
}
// the buffer of the placed graph was taken before its seconds were known, and a pass has timed them since: who keeps the graph from step to step places it once more
extern "C" GGML_API bool ggml_backend_sched_dense_known_fork(ggml_backend_sched_t sched);
bool ggml_backend_sched_dense_known_fork(ggml_backend_sched_t sched) {
    if (!sched->dense_guess) { return false; }
    for (int r = 0; r < sched->prefetch_n_rings; r++) {
        if (sched->prefetch_ring[r].region_buf == NULL) { continue; }
        const dense_graph g = ggml_backend_sched_dense_graph(sched, sched->prefetch_ring[r].dev, 1.0);
        if (!g.r.it.empty() && !g.timed) { return false; }
    }
    sched->dense_guess = false;
    return true;
}

// bytes of the largest staged expert tensor (as the device reads it: padded rows; a card's own id range in the multi-GPU prompt split)
static size_t ggml_backend_sched_prefetch_scan(ggml_backend_sched_t sched, int backend_id) {
    size_t max_size = 0;
    for (int split_id = 0; split_id < sched->n_splits; split_id++) {
        struct ggml_backend_sched_split * s = &sched->splits[split_id];
        if (backend_id >= 0 && s->backend_id != backend_id) {
            continue;
        }
        ggml_tensor * in = NULL, * cpy = NULL;
        if (ggml_backend_sched_prefetch_target(sched, s, &in, &cpy)) {
            max_size = std::max(max_size, ggml_backend_sched_prefetch_bytes(sched, s, in));
        }
    }
    return max_size;
}

static void ggml_backend_sched_prefetch_disable(ggml_backend_sched_t sched, struct sched_pf_ring * R, ggml_backend_t split_backend) {
    GGML_UNUSED(sched);
    R->n_slots = 0;
    if (R->backend) {
        ggml_backend_synchronize(split_backend);
        ggml_backend_synchronize(R->backend);
    }
    for (int i = 0; i < GGML_SCHED_MAX_PREFETCH_SLOTS; i++) {
        if (R->buf[i]) {
            ggml_backend_buffer_free(R->buf[i]);
            R->buf[i] = NULL;
        }
    }
}

// the ring's own stream and its events, made at its first use. false: this card has none
static bool ggml_backend_sched_ring_open(struct sched_pf_ring * R, ggml_backend_dev_t dev) {
    if (R->backend == NULL) {
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        if (!props.caps.async || !props.caps.events) {
            R->n_slots = 0;
            return false;
        }
        R->backend = ggml_backend_dev_init(dev, NULL);
        if (R->backend == NULL) {
            R->n_slots = 0;
            return false;
        }
        R->rows = ggml_backend_event_new(dev);
        for (int i = 0; i < GGML_SCHED_MAX_PREFETCH_SLOTS; i++) {
            R->ready[i] = ggml_backend_event_new(dev);
            R->free[i]  = ggml_backend_event_new(dev);
            if (R->rows == NULL || R->ready[i] == NULL || R->free[i] == NULL) {
                R->n_slots = 0;
                return false;
            }
        }
    }
    return R->n_slots >= 2;
}

// make n slots of at least `size` bytes available; fills slot_buf / slot_data of every slot. false: prefetch is off (no memory, no async events)
static bool ggml_backend_sched_prefetch_prepare(ggml_backend_sched_t sched, struct sched_pf_ring * R, ggml_backend_t split_backend, size_t size, int n,
        ggml_backend_buffer_t * slot_buf, uint8_t ** slot_data) {
    if (!ggml_backend_sched_ring_open(R, split_backend->device)) { return false; }
    {
        int bid = -1;
        for (int b = 0; b < sched->n_backends; b++) { if (sched->backends[b] == split_backend) { bid = b; } }
        size = GGML_PAD(std::max(size, ggml_backend_sched_prefetch_scan(sched, bid)), 256);   // this card's largest staged range
    }
    sched->prefetch_slot_bytes = std::max(sched->prefetch_slot_bytes, size);

    // slots inside a buffer the host owns (the expert cache lends the blocks): no allocation here. As many slots as the lent region holds, up to the
    // configured number: the region is what the pool could lend next to THIS graph, so a big micro-batch gets fewer slots instead of the micro-batch
    // being cut down to make room for all of them (MiMo-V2.6-Flash 3-bit, 4k prompt: 6 slots forced 512-token passes, 127 prompt tokens/s; one pass
    // of 4k without slots ran 544). At least 3: fewer cannot keep an upload in flight safely (fire_ahead keeps up to n_slots - 1 per card).
    if (R->region_buf != NULL && size > 0) {
        const int fit = (int) std::min<size_t>((size_t) sched->prefetch_n_slots, R->region_cap / size);
        if (fit >= 3) {
            if (R->n_slots != fit) {
                R->n_slots = fit;
                R->cur %= fit;
            }
            uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(R->region_buf) + R->region_off;
            for (int i = 0; i < fit; i++) {
                slot_buf[i]  = R->region_buf;
                slot_data[i] = base + (size_t) i * size;
            }
            return true;
        }
    }

    if (R->region_only) {
        return false;   // the host lends the staging memory and none is available for this graph: no prefetch, no allocation
    }

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(split_backend);
    for (int i = 0; i < n; i++) {
        if (R->buf[i] == NULL || ggml_backend_buffer_get_size(R->buf[i]) < size) {
            ggml_backend_buffer_t nb = ggml_backend_buft_alloc_buffer(buft, size);
            if (nb == NULL) {
                if (i >= 2 && R->buf[0] != NULL && ggml_backend_buffer_get_size(R->buf[0]) >= size) {
                    R->n_slots = i;   // fewer slots, still overlapping
                    R->cur = 0;
                    break;
                }
                ggml_backend_sched_prefetch_disable(sched, R, split_backend);
                return false;
            }
            if (R->buf[i] != NULL) {
                ggml_backend_synchronize(split_backend);
                ggml_backend_synchronize(R->backend);
                ggml_backend_buffer_free(R->buf[i]);
            }
            R->buf[i]  = nb;
        }
    }
    for (int i = 0; i < R->n_slots; i++) {
        slot_buf[i]  = R->buf[i];
        slot_data[i] = (uint8_t *) ggml_backend_buffer_get_base(R->buf[i]);
    }
    return R->n_slots > 0;
}

// The ring writes on a stream of its own, so nothing but a fence orders its uploads behind whoever used the slot's bytes last: this slot's own last reader, a slot of another
// pass size, the graph before (a kept plan drains nothing), another scheduler, copies card -> RAM the pool let the compute stream wait for (prefetch_renew). The ledger knows
// them by their bytes. A slot that stayed where it was has one fence, its own (tests/test-weight-view-fork.cpp, tests/test-fence-ledger-fork.cpp)
static void ggml_backend_sched_slot_take(ggml_backend_sched_t sched, struct sched_pf_ring * R, int slot, ggml_backend_t split_backend, ggml_backend_buffer_t buf, const uint8_t * data, size_t n) {
    static thread_local std::vector<fence_ledger::hit> w;
    w.clear();
    {
        std::lock_guard<std::mutex> lk(g_fl_mu);
        g_fl.claim(ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf)), (uintptr_t) data, (uintptr_t) data + n, &R->free[slot],
                   { (void *) R->free[slot], (void *) split_backend }, w, sched, true);
    }
    for (const fence_ledger::hit & h : w) {
        if (h.f.ev != NULL) { ggml_backend_event_wait(R->backend, (ggml_backend_event_t) h.f.ev); } else { ggml_backend_synchronize((ggml_backend_t) h.f.be); }
    }
    ggml_oc_touch(R->backend, data, n, true, "staging slot");
}

// GGML_SCHED_NAN_CHECK=1 (debug, slow): after every split of a big graph its card is drained and the float tensors the split leaves behind are read back: those
// a later split reads (as a node input or as a copied input) and the split's last node. The others are skipped: their memory may already hold a later tensor of
// the same split, of another type (read as floats, an id tensor looks like NaNs). The first tensor that holds a NaN is reported once per graph, for up to
// GGML_SCHED_NAN_CHECK_REPORTS graphs (16; once per process before: the warm-up's report hid the request's NaN, NemoChonk MTP):
// graph number, split, card, node, operation, name, shape, how many values are bad and where the first one sits, and for each of its inputs whether that input
// holds bad values now. The drains change the timing: a fault that comes from two streams racing may not show.
// how many graphs get a NaN report (each its first bad tensor): GGML_SCHED_NAN_CHECK_REPORTS, 16 by default
static bool ggml_sched_nan_report_skip(long graph_no, long * last, int * n) {
    static const int lim = getenv("GGML_SCHED_NAN_CHECK_REPORTS") ? atoi(getenv("GGML_SCHED_NAN_CHECK_REPORTS")) : 16;
    return *n >= lim || *last == graph_no;
}

static void ggml_backend_sched_nan_check(ggml_backend_sched_t sched, int split_id, long graph_no) {
    static long rep_graph = -1; static int rep_n = 0;
    if (ggml_sched_nan_report_skip(graph_no, &rep_graph, &rep_n)) { return; }
    struct ggml_backend_sched_split * split = &sched->splits[split_id];
    ggml_backend_t be = sched->backends[split->backend_id];
    ggml_backend_synchronize(be);
    static std::unordered_map<const struct ggml_tensor *, int> split_of;   // node -> its split
    static std::unordered_map<const struct ggml_tensor *, int> read_by;    // tensor -> the last split that reads it
    if (split_id == 0) {
        split_of.clear(); read_by.clear();
        for (int si = 0; si < sched->n_splits; si++) {
            const struct ggml_backend_sched_split * sp = &sched->splits[si];
            for (int j = 0; j < sp->graph.n_nodes; j++) { split_of[sp->graph.nodes[j]] = si; }
        }
        for (int si = 0; si < sched->n_splits; si++) {
            const struct ggml_backend_sched_split * sp = &sched->splits[si];
            for (int i = 0; i < sp->n_inputs; i++) {
                for (const struct ggml_tensor * t = sp->inputs[i]; t != NULL; t = t->view_src) { read_by[t] = si; }
            }
            for (int j = 0; j < sp->graph.n_nodes; j++) {
                for (int k = 0; k < GGML_MAX_SRC; k++) {
                    for (const struct ggml_tensor * t = sp->graph.nodes[j]->src[k]; t != NULL; t = t->view_src) { read_by[t] = si; }
                }
            }
        }
    }
    static std::vector<uint8_t> buf;
    const auto count_bad = [&](const struct ggml_tensor * t, int64_t * first) -> int64_t {
        if ((t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16) || t->buffer == NULL || t->data == NULL || !ggml_is_contiguous(t)) { return -1; }
        // a gated delta net's new state follows its token rows; the state-cache fusion writes it to the cache and leaves these bytes unwritten, so only the rows count
        const size_t nb = t->op == GGML_OP_GATED_DELTA_NET ? (size_t) ggml_nelements(t->src[2]) * ggml_type_size(t->type) : ggml_nbytes(t);
        if (nb == 0 || nb > ((size_t) 3 << 30)) { return -1; }
        buf.resize(nb);
        ggml_backend_tensor_get(t, buf.data(), 0, nb);
        int64_t bad = 0;
        *first = -1;
        if (t->type == GGML_TYPE_F32) {
            const uint32_t * v = (const uint32_t *) buf.data();
            for (size_t i = 0; i < nb / 4; i++) { if ((v[i] & 0x7f800000u) == 0x7f800000u && (v[i] & 0x007fffffu) != 0) { if (bad++ == 0) { *first = (int64_t) i; } } }
        } else {
            const uint16_t * v = (const uint16_t *) buf.data();
            for (size_t i = 0; i < nb / 2; i++) { if ((v[i] & 0x7c00u) == 0x7c00u && (v[i] & 0x03ffu) != 0) { if (bad++ == 0) { *first = (int64_t) i; } } }
        }
        return bad;
    };
    for (int j = 0; j < split->graph.n_nodes; j++) {
        const struct ggml_tensor * t = split->graph.nodes[j];
        if (ggml_is_view_op(t->op) || t->view_src != NULL) { continue; }
        if ((t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) { continue; }   // a branch ggml_build_forward_select did not pick (the mixed-token embeddings): never computed, its bytes are stale
        {
            auto rb = read_by.find(t);
            if (j != split->graph.n_nodes - 1 && (rb == read_by.end() || rb->second <= split_id)) { continue; }   // nothing after this split reads it
        }
        int64_t first = -1;
        const int64_t bad = count_bad(t, &first);
        if (bad <= 0) { continue; }
        rep_graph = graph_no; rep_n++;
        const int64_t n = ggml_nelements(t);
        {   // --moe poison=3 leaves the name of the filling code (4 letters) and the serial of its fill call in a few words: the ones inside the bad tensor say who filled its bytes
            std::string who;
            for (size_t i = 0; i + 8 <= buf.size(); i += 4) {
                bool up = true; for (int k = 0; k < 4; ++k) { up = up && buf[i + k] >= 'A' && buf[i + k] <= 'Z'; }
                if (!up) { continue; }
                uint32_t sv; memcpy(&sv, &buf[i + 4], 4);
                const std::string tg((const char *) &buf[i], 4);
                if (who.find(tg) == std::string::npos) { who += " " + tg + "@" + std::to_string(sv); }
            }
            if (!who.empty()) { GGML_LOG_WARN("nan-check: poison writers inside %s (tag@fill serial):%s\n", t->name, who.c_str()); }
            std::string addrs; int na = 0;   // poison=4: 8-byte call-site addresses of the filling code (high word 0x5000..0x7fff); resolve with the ledger's "fill" lines (ra, anchor)
            for (size_t i = 0; i + 8 <= buf.size() && na < 6; i += 4) {
                uint32_t a0, a1; memcpy(&a0, &buf[i], 4); memcpy(&a1, &buf[i + 4], 4);
                if (a1 >= 0x5000 && a1 <= 0x7fff) { char b[40]; snprintf(b, sizeof b, " 0x%llx", (unsigned long long) (((uint64_t) a1 << 32) | a0)); if (addrs.find(b) == std::string::npos) { addrs += b; na++; } }
            }
            if (!addrs.empty()) { GGML_LOG_WARN("nan-check: poison call sites inside %s:%s\n", t->name, addrs.c_str()); }
        }
        GGML_LOG_WARN("nan-check: graph %ld, split %d of %d on %s, node %d of %d: %s %s [%lld,%lld,%lld,%lld] %s holds %lld bad values of %lld, the first at element %lld (row %lld of dim 1, %lld of dim 2)\n",
                graph_no, split_id, sched->n_splits, ggml_backend_name(be), j, split->graph.n_nodes, ggml_op_name(t->op), t->name,
                (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], ggml_type_name(t->type), (long long) bad, (long long) n,
                (long long) first, (long long) (t->ne[0] > 0 ? (first / t->ne[0]) % std::max<int64_t>(1, t->ne[1]) : 0),
                (long long) (t->ne[0] * t->ne[1] > 0 ? first / (t->ne[0] * t->ne[1]) : 0));
        GGML_LOG_WARN("nan-check: op_params %d %d .. range [%d,%d); first node of the split: %s %s\n", (int) t->op_params[0], (int) t->op_params[1],
                (int) ggml_fork_mmid_range_lo(t), (int) ggml_fork_mmid_range_hi(t), ggml_op_name(split->head->op), split->head->name);
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            const struct ggml_tensor * src = t->src[k];
            if (src == NULL) { continue; }
            int64_t f2 = -1;
            const int64_t b2 = count_bad(src->view_src && !ggml_is_contiguous(src) ? src->view_src : src, &f2);
            GGML_LOG_WARN("nan-check:   input %d: %s %s [%lld,%lld,%lld,%lld] %s, buffer %s: %s\n", k, ggml_op_name(src->op), src->name,
                    (long long) src->ne[0], (long long) src->ne[1], (long long) src->ne[2], (long long) src->ne[3], ggml_type_name(src->type),
                    src->buffer ? ggml_backend_buffer_name(src->buffer) : "-",
                    b2 < 0 ? "not checked (not a contiguous float tensor)" : b2 == 0 ? "no bad values" : "holds bad values");
            if (src->buffer) { GGML_LOG_WARN("nan-check:     input %d sits in a buffer of %zu bytes at offset %zu (data %p)\n", k, ggml_backend_buffer_get_size(src->buffer), (size_t) ((const char *) src->data - (const char *) ggml_backend_buffer_get_base(src->buffer)), (const void *) src->data); }
        }
        if (g_nan_hook_fork) { g_nan_hook_fork(); }   // --moe poison: dump the pool while the bad bytes are still there (after the report above: the hook exits the process)
        return;
    }
}

// The NaN checks cover graphs of at least this many splits (the big graphs of a model whose layers run on several cards and the CPU); GGML_SCHED_NAN_CHECK_MIN_SPLITS=1
// takes every graph, the small ones of a draft model too
static int ggml_sched_nan_min_splits() {
    static const int n = getenv("GGML_SCHED_NAN_CHECK_MIN_SPLITS") ? atoi(getenv("GGML_SCHED_NAN_CHECK_MIN_SPLITS")) : 30;
    return n;
}

// GGML_SCHED_NAN_CHECK=2: the node launched last (scheduler, graph, split, card, node, operation, name, shape), printed when a CUDA error aborts the process.
// Every node runs on its own and its card is drained after it, so an illegal memory access is reported at the drain right after the node that made it
// (DSpark draft on DeepSeek 4.1: the error came 10-30 ms after the draft's graph with no node to name). The callback hands on to the one before.
static char                  g_trace_last[512] = "none yet";
static ggml_abort_callback_t g_trace_prev_abort = NULL;
static void ggml_sched_trace_abort(const char * msg) {
    fprintf(stderr, "nan-node: the last node launched before the abort: %s\n", g_trace_last);
    if (g_trace_prev_abort) {
        g_trace_prev_abort(msg);
    } else {
        fprintf(stderr, "%s\n", msg);
    }
}
static void ggml_sched_trace_install() {
    static bool done = false;
    if (!done) {
        done = true;
        g_trace_prev_abort = ggml_set_abort_callback(ggml_sched_trace_abort);
    }
}
static void ggml_sched_trace_note(ggml_backend_sched_t sched, int split_id, int j, long graph_no) {
    const struct ggml_backend_sched_split * split = &sched->splits[split_id];
    const struct ggml_tensor * t = split->graph.nodes[j];
    snprintf(g_trace_last, sizeof(g_trace_last), "scheduler %p graph %ld, split %d of %d on %s, node %d of %d: %s '%s' [%lld,%lld,%lld,%lld] %s",
            (void *) sched, graph_no, split_id, sched->n_splits, ggml_backend_name(sched->backends[split->backend_id]), j, split->graph.n_nodes, ggml_op_name(t->op), t->name,
            (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], ggml_type_name(t->type));
}

// GGML_SCHED_NAN_CHECK=2 (debug, very slow): every node of a big graph is run on its own and its output is read back before any later node can reuse memory.
// The first float output that holds a NaN is reported (an infinity is a legitimate value: masked scores) with the state of each of its inputs at that moment: bad values in a float input, the
// smallest and largest value of an integer input (an expert id outside the tensor reads memory that is not an expert). One report per process.
// GGML_SCHED_DUMP=DIR (with GGML_SCHED_NAN_CHECK=2): the output of every node run on its own, up to 1 MiB, of the first GGML_SCHED_DUMP_GRAPHS (default 6) graphs
// that have such nodes, appended to DIR/<backend>-g<graph>.bin (per node: name[64], type int32, ne int64[4], bytes uint64, data). One prompt on two backends then
// compares node by node (fork/node_dump_cmp.py): the first node that differs names the kernel or the input that went wrong (the KV tail's decode on
// Vulkan went wrong from layer 1 on while its stored rows matched CUDA's).
static void ggml_sched_node_dump(ggml_backend_sched_t sched, int split_id, int j, long graph_no) {
    static const char * dir = getenv("GGML_SCHED_DUMP");
    if (!dir) { return; }
    static const long max_graphs = getenv("GGML_SCHED_DUMP_GRAPHS") ? atol(getenv("GGML_SCHED_DUMP_GRAPHS")) : 6;
    static long last_graph = -1, n_graphs = 0;
    struct ggml_backend_sched_split * split = &sched->splits[split_id];
    const struct ggml_tensor * t = split->graph.nodes[j];
    if ((t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16) || t->buffer == NULL || t->data == NULL || !ggml_is_contiguous(t) || ggml_is_view_op(t->op)) { return; }
    const size_t nb = ggml_nbytes(t);
    if (nb == 0 || nb > ((size_t) 1 << 20)) { return; }
    if (graph_no != last_graph) {
        if (n_graphs >= max_graphs) { return; }
        last_graph = graph_no;
        n_graphs++;
    }
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s-g%ld.bin", dir, ggml_backend_name(sched->backends[split->backend_id]), graph_no);
    FILE * f = fopen(path, "ab");
    if (!f) { return; }
    const auto put = [&](const char * nm, int32_t type, const int64_t * ne, const std::vector<uint8_t> & b) {
        char name[64] = {0};
        strncpy(name, nm, sizeof(name) - 1);
        const uint64_t n64 = b.size();
        fwrite(name, 1, sizeof(name), f); fwrite(&type, sizeof(type), 1, f); fwrite(ne, sizeof(int64_t), 4, f); fwrite(&n64, sizeof(n64), 1, f); fwrite(b.data(), 1, b.size(), f);
    };
    // the first one-token flash attention of a graph: what it read, as it lay when it ran (q, the mask, and the raw bytes from the first K/V byte to the last, pad rows
    // included), so a wrong attention splits into wrong inputs (rows written over, pads not zero, a mask) and a wrong kernel
    static long fa_graph = -1;
    if (t->op == GGML_OP_FLASH_ATTN_EXT && t->src[0] && t->src[0]->ne[1] == 1 && fa_graph != graph_no && t->src[1] && t->src[2]) {
        fa_graph = graph_no;
        const struct ggml_tensor * q = t->src[0], * k = t->src[1], * v = t->src[2], * m = t->src[3];
        const auto raw = [](const struct ggml_tensor * x, std::vector<uint8_t> & out) {
            out.resize(ggml_nbytes(x));
            ggml_tensor z = *x;   // the same bytes as one contiguous run (a strided view's extent)
            z.view_src = x->view_src; z.ne[0] = (int64_t) out.size(); z.ne[1] = z.ne[2] = z.ne[3] = 1; z.type = GGML_TYPE_I8; z.nb[0] = 1; z.nb[1] = z.nb[2] = z.nb[3] = out.size();
            ggml_backend_tensor_get(&z, out.data(), 0, out.size());
        };
        std::vector<uint8_t> rb;
        if (ggml_is_contiguous(q)) { raw(q, rb); put("fa_q", (int32_t) q->type, q->ne, rb); }
        if (m && ggml_is_contiguous(m)) { raw(m, rb); put("fa_mask", (int32_t) m->type, m->ne, rb); }
        const int64_t kne[4] = { (int64_t) ggml_nbytes(k) / 2, (int64_t) k->nb[1], (int64_t) k->nb[2], (int64_t) ggml_nbytes(k) };
        raw(k, rb); put("fa_k_extent", (int32_t) GGML_TYPE_F16, kne, rb);
        const int64_t vne[4] = { (int64_t) ggml_nbytes(v) / 2, (int64_t) v->nb[1], (int64_t) v->nb[2], (int64_t) ggml_nbytes(v) };
        raw(v, rb); put("fa_v_extent", (int32_t) GGML_TYPE_F16, vne, rb);
    }
    std::vector<uint8_t> b(nb);
    ggml_backend_tensor_get(t, b.data(), 0, nb);   // the node ran on its own and its card was synchronized
    put(t->name, (int32_t) t->type, t->ne, b);
    fclose(f);
}

static bool ggml_backend_sched_nan_check_node(ggml_backend_sched_t sched, int split_id, int j, long graph_no) {
    static long rep_graph = -1; static int rep_n = 0;
    if (ggml_sched_nan_report_skip(graph_no, &rep_graph, &rep_n)) { return true; }
    struct ggml_backend_sched_split * split = &sched->splits[split_id];
    ggml_backend_t be = sched->backends[split->backend_id];
    const struct ggml_tensor * t = split->graph.nodes[j];
    ggml_backend_synchronize(be);
    if ((t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16) || t->buffer == NULL || t->data == NULL || !ggml_is_contiguous(t) || ggml_is_view_op(t->op)) { return false; }
    static std::vector<uint8_t> buf;
    const auto read = [&](const struct ggml_tensor * x) -> bool {
        const size_t nb = ggml_nbytes(x);
        if (x->buffer == NULL || x->data == NULL || !ggml_is_contiguous(x) || nb == 0 || nb > ((size_t) 3 << 30)) { return false; }
        buf.resize(nb);
        ggml_backend_tensor_get(x, buf.data(), 0, nb);
        return true;
    };
    // GGML_SCHED_NAN_CHECK_INF=1: infinite values count too (off: a mask holds them by design). A NaN in one node is often an infinity of a node before it
    static const bool inf_too = getenv("GGML_SCHED_NAN_CHECK_INF") && atoi(getenv("GGML_SCHED_NAN_CHECK_INF")) != 0;
    const auto count_bad = [&](const struct ggml_tensor * x, int64_t * first) -> int64_t {
        const size_t nb = ggml_nbytes(x);
        int64_t bad = 0; *first = -1;
        if (x->type == GGML_TYPE_F32) {
            const uint32_t * v = (const uint32_t *) buf.data();
            for (size_t i = 0; i < nb / 4; i++) { if ((v[i] & 0x7f800000u) == 0x7f800000u && (inf_too || (v[i] & 0x007fffffu) != 0)) { if (bad++ == 0) { *first = (int64_t) i; } } }
        } else {
            const uint16_t * v = (const uint16_t *) buf.data();
            for (size_t i = 0; i < nb / 2; i++) { if ((v[i] & 0x7c00u) == 0x7c00u && (inf_too || (v[i] & 0x03ffu) != 0)) { if (bad++ == 0) { *first = (int64_t) i; } } }
        }
        return bad;
    };
    if (!read(t)) { return false; }
    int64_t first = -1;
    const int64_t bad = count_bad(t, &first);
    if (bad <= 0) { return false; }
    rep_graph = graph_no; rep_n++;
    const int64_t per2 = t->ne[0] * t->ne[1];
    GGML_LOG_WARN("nan-node: graph %ld, split %d of %d on %s, node %d of %d: %s %s [%lld,%lld,%lld,%lld] %s holds %lld bad values of %lld, the first at element %lld (index %lld of dim 2, %lld of dim 1)\n",
            graph_no, split_id, sched->n_splits, ggml_backend_name(be), j, split->graph.n_nodes, ggml_op_name(t->op), t->name,
            (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], ggml_type_name(t->type), (long long) bad, (long long) ggml_nelements(t),
            (long long) first, (long long) (per2 > 0 ? first / per2 : 0), (long long) (t->ne[0] > 0 ? (first / t->ne[0]) % (t->ne[1] > 0 ? t->ne[1] : 1) : 0));
    GGML_LOG_WARN("nan-node:   op_params %d %d, expert range [%d,%d); first node of the split: %s %s\n", (int) t->op_params[0], (int) t->op_params[1],
            (int) ggml_fork_mmid_range_lo(t), (int) ggml_fork_mmid_range_hi(t), ggml_op_name(split->head->op), split->head->name);
    if (t->op == GGML_OP_MUL_MAT_ID && t->type == GGML_TYPE_F32) {
        // which experts gave the bad values: an output row is (token, the token's n-th expert); with an expert cache's chain GGML_FORK_MMID_SRC_TABLE holds the ids, GGML_FORK_MMID_SRC_AUX the table id -> block
        const int64_t nc = t->ne[0], ns = t->ne[1];
        std::vector<int64_t> where;
        std::map<int64_t, int64_t> per_col;
        {
            const uint32_t * v = (const uint32_t *) buf.data();
            const size_t n = ggml_nbytes(t) / 4;
            for (size_t i = 0; i < n; i++) {
                if ((v[i] & 0x7f800000u) == 0x7f800000u && (v[i] & 0x007fffffu) != 0) {
                    if (where.size() < 4096) { where.push_back((int64_t) i); }
                    per_col[(int64_t) i % nc]++;
                }
            }
        }
        std::string cols;
        for (const auto & c : per_col) { if (cols.size() < 160) { cols += " " + std::to_string(c.first) + ":" + std::to_string(c.second); } }
        GGML_LOG_WARN("nan-node:   bad values per column (column:count):%s\n", cols.c_str());
        const struct ggml_tensor * ids_t = t->src[GGML_FORK_MMID_SRC_AUX] ? t->src[GGML_FORK_MMID_SRC_TABLE] : t->src[2];
        std::vector<uint8_t> ids_b;
        if (ids_t && ids_t->data && ids_t->buffer) {   // a view with a stride: its whole span, read through its own strides below
            ids_b.resize(ggml_nbytes(ids_t));
            ggml_backend_tensor_get(ids_t, ids_b.data(), 0, ids_b.size());
        }
        if (!ids_b.empty()) {
            std::vector<uint8_t> table_b;
            if (t->src[GGML_FORK_MMID_SRC_AUX] && read(t->src[GGML_FORK_MMID_SRC_AUX])) { table_b = buf; }
            std::map<int32_t, int64_t> per_expert;
            for (int64_t w : where) {
                const int64_t row = w / nc, slot = row % ns, tok = row / ns;
                per_expert[*(const int32_t *) (ids_b.data() + (size_t) (tok * ids_t->nb[1] + slot * ids_t->nb[0]))]++;
            }
            int said = 0;
            for (const auto & pe : per_expert) {
                const int32_t block = table_b.empty() || pe.first < 0 || (size_t) (pe.first + 1) * 4 > table_b.size() ? pe.first : ((const int32_t *) table_b.data())[pe.first];
                const size_t off = block >= 0 ? (size_t) ((const char *) t->src[0]->data - (const char *) ggml_backend_buffer_get_base(t->src[0]->buffer)) + (size_t) block * t->src[0]->nb[2] : 0;
                if (said++ < 24) { GGML_LOG_WARN("nan-node:   expert %d (%lld bad values of the first %zu): block %d, the weight's slice at byte %zu of its buffer, row bytes %zu\n", pe.first, (long long) pe.second, where.size(), block, off, t->src[0]->nb[1]); }
            }
        }
        read(t);   // the shared buffer back to this tensor for what follows
    }
    for (int k = 0; k < GGML_MAX_SRC; k++) {
        const struct ggml_tensor * src = t->src[k];
        if (src == NULL) { continue; }
        char what[160] = "not read (quantized, not contiguous or too big)";
        if (src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_F16) {
            if (read(src)) { int64_t f2 = -1; const int64_t b2 = count_bad(src, &f2); 
                double most = 0.0; int64_t i_most = -1, n_inf = 0;
                for (int64_t i = 0; i < ggml_nelements(src); i++) {
                    const double v = std::fabs(src->type == GGML_TYPE_F32 ? ((const float *) buf.data())[i] : ggml_fp16_to_fp32(((const ggml_fp16_t *) buf.data())[i]));
                    if (std::isinf(v)) { n_inf++; } else if (v > most) { most = v; i_most = i; }
                }
                snprintf(what, sizeof what, "%lld bad values (first at element %lld), %lld infinite, the largest other one %g at element %lld", (long long) b2, (long long) f2, (long long) n_inf, most, (long long) i_most); }
        } else if (src->type == GGML_TYPE_I32) {
            if (read(src)) {
                const int32_t * v = (const int32_t *) buf.data(); const size_t n = ggml_nbytes(src) / 4;
                int32_t mn = n ? v[0] : 0, mx = n ? v[0] : 0; size_t n_neg = 0;
                for (size_t i = 0; i < n; i++) { mn = v[i] < mn ? v[i] : mn; mx = v[i] > mx ? v[i] : mx; n_neg += v[i] < 0; }
                snprintf(what, sizeof what, "values %d .. %d, %zu of %zu negative", mn, mx, n_neg, n);
            }
        }
        GGML_LOG_WARN("nan-node:   input %d: %s %s [%lld,%lld,%lld,%lld] %s at %p, buffer %s: %s\n", k, ggml_op_name(src->op), src->name,
                (long long) src->ne[0], (long long) src->ne[1], (long long) src->ne[2], (long long) src->ne[3], ggml_type_name(src->type), (void *) src->data,
                src->buffer ? ggml_backend_buffer_name(src->buffer) : "-", what);
    }
    return true;
}

static void ggml_backend_sched_pf_verify(ggml_backend_sched_t sched, int split_id, int ring, int slot, const struct ggml_tensor * input, struct ggml_tensor * input_cpy,
        int64_t lo, int64_t hi, const char * when) {
    static int reported = 0;
    if (reported >= 6) { return; }
    struct ggml_backend_sched_split * split = &sched->splits[split_id];
    ggml_backend_t be = sched->backends[split->backend_id];
    if (sched->prefetch_ring[ring].backend) { ggml_backend_synchronize(sched->prefetch_ring[ring].backend); }
    ggml_backend_synchronize(be);
    const size_t esz = input->nb[2];
    const size_t n   = (size_t) (hi - lo) * esz;
    static std::vector<uint8_t> tmp;
    tmp.resize(n);
    ggml_backend_tensor_get(input_cpy, tmp.data(), (size_t) lo * esz, n);   // input_cpy points at the slot (moved back by lo experts for a range slot)
    const uint8_t * ref = (const uint8_t *) input->data + (size_t) lo * esz;
    if (memcmp(tmp.data(), ref, n) == 0) { return; }
    size_t first = 0, n_diff = 0, last = 0;
    for (size_t i = 0; i < n; i++) { if (tmp[i] != ref[i]) { if (n_diff++ == 0) { first = i; } last = i; } }
    reported++;
    const char * base = sched->prefetch_ring[ring].region_buf ? (const char *) ggml_backend_buffer_get_base(sched->prefetch_ring[ring].region_buf) : NULL;
    const char * at   = (const char *) input_cpy->data + (size_t) lo * esz;
    GGML_LOG_WARN("pf-verify: %s split %d on %s: %s experts [%lld,%lld) in slot %d: %zu of %zu bytes differ from the host tensor, from byte %zu (expert %lld + %zu) to byte %zu (expert %lld); "
            "slot at %.1f MiB of its buffer, %.1f MiB long\n", when, split_id, ggml_backend_name(be), input->name, (long long) lo, (long long) hi, slot, n_diff, n, first,
            (long long) (lo + (int64_t) (first / esz)), first % esz, last, (long long) (lo + (int64_t) (last / esz)),
            base ? (double) (at - base) / 1048576.0 : -1.0, (double) n / 1048576.0);
    char hex[160] = ""; char hex2[160] = "";
    for (size_t i = 0; i < 24 && first + i < n; i++) { snprintf(hex + 3*i, 4, "%02x ", tmp[first + i]); snprintf(hex2 + 3*i, 4, "%02x ", ref[first + i]); }
    GGML_LOG_WARN("pf-verify:   slot bytes there: %s\npf-verify:   host bytes:       %s\n", hex, hex2);
}

// fork: the splits of the running compute on a device other than the CPU that were issued; a call that failed before any of them is taken back as never run
// (llama_context::decode: no state moved, a DeepSeek V4 cache gives back its cells without a snapshot)
static thread_local int g_sched_gpu_ran_fork = 0;
GGML_FORK_API int ggml_backend_sched_gpu_ran_fork(void) { return g_sched_gpu_ran_fork; }
// fork: the splits of the running compute, on any device, that wrote into a tensor outside the graph (a cache's or a recurrent state's cells: a node that
// is a view of a leaf with its own data); counted only while no GPU split ran, as a call taken back as never run needs that count at 0
static thread_local int g_sched_state_ran_fork = 0;
GGML_FORK_API int ggml_backend_sched_state_ran_fork(void) { return g_sched_state_ran_fork; }
static bool ggml_sched_split_writes_state_fork(const struct ggml_cgraph * g) {
    for (int i = 0; i < g->n_nodes; ++i) {
        const ggml_tensor * n = g->nodes[i];
        if (!n->view_src || n->view_src->op != GGML_OP_NONE) { continue; }
        if (n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_PERMUTE || n->op == GGML_OP_TRANSPOSE) { continue; }
        return true;
    }
    return false;
}

// Test aid (test-llama-archs --token-ranges): what a card computes for another card and then keeps back behind its own attention. A piece of work (a split) is launched
// whole and its small results are handed over when it has ended, so the other card's attention starts when this one's is over: GLM 5.3, 12k prompt, 372 instead of 262 ms
// a sparse attention layer; Qwen3.8 Flash-Next had the same. A graph builder issues the other cards' ranges first (llama_dsplit_attn_order_fork).
// Counted where the other card has all it needs from this one and an attention still runs before it gets it, and where it has not waited for a later result of this one already
static struct { std::atomic<bool> on{false}; int n = 0; std::string names; int64_t att[GGML_SCHED_MAX_BACKENDS] = {}; int64_t q = 0; } g_late;
GGML_FORK_API void ggml_backend_sched_late_note_fork(bool on);
GGML_FORK_API int  ggml_backend_sched_late_fork(const char ** names, int64_t out[3]);   // since switched on: results kept back; out: the attentions on the first two backends, the most queries of one
void ggml_backend_sched_late_note_fork(bool on) {
    g_late.n = 0; g_late.names.clear(); g_late.q = 0; std::fill(std::begin(g_late.att), std::end(g_late.att), 0);
    g_late.on.store(on);
}
int ggml_backend_sched_late_fork(const char ** names, int64_t out[3]) {
    *names = g_late.names.c_str(); out[0] = g_late.att[0]; out[1] = g_late.att[1]; out[2] = g_late.q;
    return g_late.n;
}
static void ggml_backend_sched_late_note(ggml_backend_sched_t sched) {
    // the queries of an attention, 0: something else (a softmax without a mask pools or gates)
    const auto queries = [](const struct ggml_tensor * t) -> int64_t {
        return t->op == GGML_OP_FLASH_ATTN_EXT ? t->src[0]->ne[1] : t->op == GGML_OP_LIGHTNING_INDEXER ? t->src[0]->ne[2] : t->op == GGML_OP_SOFT_MAX && t->src[1] != NULL ? t->ne[1] : 0;
    };
    const auto gpu = [&](int b) { return ggml_backend_dev_type(ggml_backend_get_device(sched->backends[b])) == GGML_BACKEND_DEVICE_TYPE_GPU; };
    std::unordered_map<const struct ggml_tensor *, std::pair<int, int>> at;   // a result, or the memory a node writes into: the piece of work and its place there
    std::pair<int, int> had[GGML_SCHED_MAX_BACKENDS];   // the last piece of another card's work each card has waited for
    std::fill(std::begin(had), std::end(had), std::pair<int, int>(-1, -1));
    for (int s = 0; s < sched->n_splits; ++s) {
        const struct ggml_backend_sched_split & sp = sched->splits[s];
        std::pair<int, int> last = { -1, -1 };   // what this piece needs last from another card
        const struct ggml_tensor * what = NULL;
        for (int j = 0; j < sp.n_inputs && gpu(sp.backend_id); ++j) {
            auto it = at.find(sp.inputs[j]);
            if (it == at.end() && sp.inputs[j]->view_src) { it = at.find(sp.inputs[j]->view_src); }
            if (it == at.end() || it->second < last) { continue; }
            const int b = sched->splits[it->second.first].backend_id;
            if (b != sp.backend_id && gpu(b)) { last = it->second; what = sp.inputs[j]; }
        }
        if (last.first <= had[sp.backend_id].first) { what = NULL; } else { had[sp.backend_id] = last; }   // that piece of work has ended for this card
        for (int i = last.second + 1; what != NULL && i < sched->splits[last.first].graph.n_nodes; ++i) {
            const struct ggml_tensor * t = sched->splits[last.first].graph.nodes[i];
            if (queries(t) == 0) { continue; }
            if (g_late.n++ < 4) { g_late.names += std::string(g_late.names.empty() ? "" : ", ") + what->name + " behind " + t->name; }
            break;
        }
        for (int i = 0; i < sp.graph.n_nodes; ++i) {
            const struct ggml_tensor * t = sp.graph.nodes[i];
            if (ggml_is_view_op(t->op) || t->op == GGML_OP_NONE) { continue; }
            at[t] = { s, i };
            if (t->view_src) { at[t->view_src] = { s, i }; }
            const int64_t q = queries(t);
            g_late.att[sp.backend_id] += q > 0;
            g_late.q = std::max(g_late.q, q);
        }
    }
}

static enum ggml_status ggml_backend_sched_compute_splits(ggml_backend_sched_t sched) {
    if (g_late.on.load(std::memory_order_relaxed)) { ggml_backend_sched_late_note(sched); }
    GGML_ASSERT(sched);
    ggml_backend_nvtx_init();
    g_sched_gpu_ran_fork = 0;
    g_sched_state_ran_fork = 0;
    struct ggml_backend_sched_split * splits = sched->splits;
    g_in_done.clear();   // a new graph: its user inputs are copied again, once per card (ggml_backend_sched_copy_input)
    sched->prev_waited = 0;
    sched->ev_waited = 0;   // a new graph: each card's first split waits for its copy index's event again (ggml_backend_sched_first_wait)

    int prev_backend_id = -1;

    // GGML_SCHED_PROF=1: host-side time per graph averaged over 64 graphs (ported from the fork's scheduler, same line as before the #29943 merge)
    static const bool prof = getenv("GGML_SCHED_PROF") != NULL;
    static int64_t pw_cpu = 0, pw_gpu = 0, pc_cpu = 0, pl_gpu = 0, p_total = 0, p_n = 0, p_splits = 0;
    static int64_t pb_cpu = 0, pb_gpu = 0, pc_tiny = 0, n_tiny = 0;
    const int64_t p_graph_t0 = prof ? ggml_time_us() : 0;

    // GGML_SCHED_TRACE=<file>: one CSV row per split of every prompt-sized graph (GGML_SCHED_TRACE_ALL=1: every graph), research. Where a pass spends its time,
    // split by split, in four parts that are separated by synchronising the card after each of them (so the numbers add up, at the price of serialising the
    // overlap of uploads and compute): gap_us = host time since the previous split ended (launch and scheduling overhead), barrier_us = waiting for the previous
    // card before the inputs may be touched, copy_us = send and receive: the input copies to this card (activations from the previous card, K/V, weights that
    // live in host memory, uploads), compute_us = this card's kernels. Columns: graph,split,backend,tokens,nodes,first,last,inputs,in_bytes,host_w_bytes,gap_us,
    // barrier_us,copy_us,compute_us (first/last = names of the first and last node of the split, which says which layer it is).
    static FILE * tr_file = [] () -> FILE * {
        const char * f = getenv("GGML_SCHED_TRACE");
        if (!f || !*f) { return NULL; }
        FILE * fp = fopen(f, "a");
        if (fp && ftell(fp) == 0) { fprintf(fp, "graph,split,backend,tokens,nodes,first,last,inputs,in_bytes,host_w_bytes,gap_us,barrier_us,copy_us,compute_us\n"); }
        return fp;
    }();
    static const bool tr_all = getenv("GGML_SCHED_TRACE_ALL") != NULL;
    static long tr_graph = 0;
    int64_t tr_tokens = 0;
    if (tr_file && sched->n_splits > 0) {
        const struct ggml_cgraph & lg = splits[sched->n_splits - 1].graph;
        tr_tokens = lg.n_nodes > 0 ? lg.nodes[lg.n_nodes - 1]->ne[1] : 0;
    }
    const bool tracing = tr_file && (tr_all || tr_tokens > 1);
    int64_t tr_prev_end = 0;
    if (tracing) { tr_graph++; }

    // prefetch overlap: a staged expert tensor of a future split (see ggml_backend_sched_prefetch_target). LOOKAHEAD splits ahead of the one
    // computing, so by the time the consumer starts the upload is done and its wait is a no-op; the slot count must exceed the lookahead.
    static const int LOOKAHEAD = 1;
    struct prefetch_pending {
        int            slot       = -1;
        int            ring       = 0;     // index of the card's ring in sched->prefetch_ring
        ggml_tensor *  input      = NULL;
        ggml_tensor *  input_cpy  = NULL;
        ggml_backend_buffer_t saved_buffer = NULL;
        void *         saved_data = NULL;
        ggml_backend_buffer_t slot_buf = NULL;
        int64_t        lo         = 0;     // expert range staged: [lo, hi); hi = n_expert when the node owns them all
        int64_t        hi         = 0;
        bool           redirected = false; // input_cpy points at the slot: from the fire to the launch of its last reader
        int            last_reader = -1;   // the last split that reads input_cpy (this split, or a later one: see cpy_last)
        // fork (GGML_PRED_K): the slot holds only the experts the early router predicted plus the ones the card's cache holds. filled[id - lo] says which; the
        // experts the layer's real ids use and the slot lacks are uploaded right before the matmul (late_fix). Empty and !partial: every expert is staged.
        std::vector<uint8_t> filled;
        bool           partial    = false;
        int            layer      = -1;
        std::vector<uint8_t> remote;          // the prompt mix: experts another card computes, this slot never holds them
        int            look       = 0;     // how many layers before the nearest ranking this slot was last staged from: each nearer ranking tops it up, 0 = nothing left to add
    };
    std::vector<prefetch_pending> lookahead;
    ggml_backend_buffer_t pf_slot_buf [GGML_SCHED_MAX_PF_RINGS][GGML_SCHED_MAX_PREFETCH_SLOTS] = {};
    uint8_t *             pf_slot_data[GGML_SCHED_MAX_PF_RINGS][GGML_SCHED_MAX_PREFETCH_SLOTS] = {};
    const bool pf_on = sched->prefetch_n_slots >= 2 && !sched->callback_eval && sched->n_splits > 1;
    if (pf_on) {
        lookahead.resize(sched->n_splits);
    }
    // fork: the last split that reads each staged copy. Two splits can read one weight through one copy tensor: --moe split-pieces runs a layer's expert
    // matmuls once per token range (one range per card), and the scheduler copies a host weight once per card, for the FIRST split that reads it; the later
    // ones read the same copy and do not list the weight among their inputs, so nothing stages or uploads it for them. The staging slot that fills the copy
    // must stay in place until the last of them has been launched: given back after the first, the later matmul read the copy's own memory in the graph
    // buffer, which nothing had filled (NaN, '!!!!' answers: Qwen3.8-Flash-Next 12k and 60k, every run with split-pieces=1). The slot is then
    // held across the splits in between (held_n: fire_ahead counts it as in flight, so the ring never hands it to another upload before it is released).
    std::unordered_map<const ggml_tensor *, int> cpy_last;
    std::unordered_map<int, std::vector<int>>    held_by;   // reader split -> the staged splits whose slots it releases at its launch
    std::vector<int> held_n(sched->n_backends, 0);
    if (pf_on) {
        for (int j = 0; j < sched->n_splits; j++) {
            ggml_tensor * in = NULL, * cpy = NULL;
            if (ggml_backend_sched_prefetch_target(sched, &splits[j], &in, &cpy)) { cpy_last[cpy] = j; }
        }
        if (!cpy_last.empty()) {   // decode graphs stage nothing: no scan
            for (int j = 0; j < sched->n_splits; j++) {
                const struct ggml_cgraph & g = splits[j].graph;
                for (int k = 0; k < g.n_nodes; k++) {
                    for (int s = 0; s < GGML_MAX_SRC; s++) {
                        const ggml_tensor * src = g.nodes[k]->src[s];
                        if (src == NULL) { continue; }
                        auto it = cpy_last.find(src);
                        if (it != cpy_last.end() && it->second < j) { it->second = j; }
                    }
                }
            }
        }
    }
    // fork (GGML_PRED_K=K): predicted staging. The graph carries the ranking of all experts per token for layer T, computed from layer T-1's expert input with
    // layer T's router (moe_pred_ids-T, see build_moe_ffn). Once the split that computes it has been launched, its rows are copied to pinned host memory and an
    // event is recorded; fire_prefetch of layer T's expert tensors waits for that event on the host (the GPU keeps running) and stages only the experts in the
    // first K ranks of any token, plus the ones the card's cache holds (copied on the card). The rest is uploaded late (late_fix) when the real ids are known.
    static const int pred_k_env = getenv("GGML_PRED_K") ? atoi(getenv("GGML_PRED_K")) : 0;
    const double pred_m = pred_k_env > 0 ? 0.0 : ggml_backend_pred_get_fork();
    const int pred_k = pred_k_env > 0 ? pred_k_env : pred_m > 0.0 ? 1 : 0;
    struct pred_entry { int prod = -1; ggml_tensor * node = NULL; bool queued = false; int64_t ne0 = 0, ne1 = 0; size_t off = 0; ggml_backend_event_t ev = NULL; };
    std::vector<pred_entry> pred;
    std::vector<pred_entry> predx[2];   // GGML_PRED_DEPTH: the rankings of the same layers made one and two layers earlier (moe_pred2_ids / moe_pred3_ids)
    std::vector<std::vector<int>> pred_in_split;   // lag * 4096 + layer
    const auto pred_at = [&](int code) -> pred_entry & { const int lag = code >> 12; return lag == 0 ? pred[code & 4095] : predx[lag - 1][code & 4095]; };
    static ggml_backend_buffer_t pred_hbuf = NULL;
    static size_t                pred_hsize = 0;   // pinned host staging for the rankings: grows, never shrinks
    uint8_t * pred_hbase = NULL;
    double pfs_pred_exp = 0, pfs_pred_up = 0, pfs_late = 0, pfs_late_b = 0, pfs_used = 0;
    int64_t pfs_late_us = 0, pfs_ntok = 0;   // host time in the late-fix block (ids read-back wait + upload issue) and the tokens of the pass (rows of the ids)
    long long pfs_vn = 0, pfs_vbad = 0, pfs_vpad = 0;
    int                  late_layer = -1;
    const ggml_tensor *  late_ids   = NULL;
    std::vector<int32_t> late_hid;
    std::vector<uint8_t> late_used;
    int    pfs_pred_t = 0, pfs_late_t = 0;
    // The time a ring has: the nearest layer first, q1, a token's n picks, always, q2, the oversampling up to n x multiplier, as far as the time before that layer's matmuls
    // allows. What the time leaves goes to the layers behind it (pp-depth), which are ranked again at every step and mostly wrong from far: same 16 uploads per token, one look at l+1 found 93.9% of
    // the picks, looks at l+3 and l+2 alone 87.7 (Qwen 3.6, 21 requests). Each look adds n x multiplier experts that cost an upload, so a layer collects them as it comes closer. Time left = the last
    // layer's measured time, less what passed since it started, less what the ring still has to send (issued bytes over the link's rate).
    static const int pred_depth = std::max(1, std::min(3, getenv("GGML_PRED_DEPTH") ? atoi(getenv("GGML_PRED_DEPTH")) : 1));
    static double pf_layer_us = 0.0;   // the last layer's time, kept for the first layers of the next pass
    static double pred_q1     = 0.0;   // experts the last layer's q1 sent: what the next q1 will take
    int     pf_cur_l = -1;
    int64_t pf_cur_t = 0;
    double  pfu_free[GGML_SCHED_MAX_PF_RINGS] = {};   // when the ring's stream ends what it was given (us)
    std::vector<double>  pred_S;     // per layer: bytes of one expert over the layer's staged tensors
    std::vector<int64_t> pred_cap;   // per layer: experts q1 and q2 may send together, -1 = not decided (the first tensor decides, the other two stage the same set)
    if (pred_k > 0 && pf_on && !cpy_last.empty()) {
        pred_in_split.assign(sched->n_splits, {});
        size_t total = 0;
        ggml_backend_dev_t pdev0 = NULL;
        for (int j = 0; j < sched->n_splits; j++) {
            const struct ggml_cgraph & g = splits[j].graph;
            for (int k = 0; k < g.n_nodes; k++) {
                int lag = -1, nl = 0;
                if (strncmp(g.nodes[k]->name, "moe_pred_ids-", 13) == 0) { lag = 0; nl = 13; }
                else if (strncmp(g.nodes[k]->name, "moe_pred2_ids-", 14) == 0) { lag = 1; nl = 14; }
                else if (strncmp(g.nodes[k]->name, "moe_pred3_ids-", 14) == 0) { lag = 2; nl = 14; }
                if (lag < 0) { continue; }
                const int T = atoi(g.nodes[k]->name + nl);
                if (T < 0 || T >= 4096) { continue; }
                std::vector<pred_entry> & pv = lag == 0 ? pred : predx[lag - 1];
                if ((int) pv.size() <= T) { pv.resize(T + 1); }
                pv[T].prod = j; pv[T].node = g.nodes[k]; pv[T].ne0 = g.nodes[k]->ne[0]; pv[T].ne1 = g.nodes[k]->ne[1]; pv[T].off = total;
                total += GGML_PAD(ggml_nbytes(g.nodes[k]), 256);
                pred_in_split[j].push_back(lag * 4096 + T);
                if (lag > 0 && (int) pred.size() <= T) { pred.resize(T + 1); }
                pdev0 = sched->backends[splits[j].backend_id]->device;
            }
        }
        if (total > pred_hsize && pdev0) {
            if (pred_hbuf) { ggml_backend_buffer_free(pred_hbuf); pred_hbuf = NULL; pred_hsize = 0; }
            ggml_backend_buffer_type_t ht = ggml_backend_dev_host_buffer_type(pdev0);
            pred_hbuf = ht ? ggml_backend_buft_alloc_buffer(ht, total) : NULL;
            pred_hsize = pred_hbuf ? total : 0;
        }
        if (getenv("GGML_PF_STATS")) {
            // the lead the graph gives: split of each ranking against the first expert split of its own layer and of the one before
            static int pred_order_left = 2;
            if (pred_order_left-- > 0) {
                std::vector<int> first_read(pred.size() + 1, -1);
                for (int j = 0; j < sched->n_splits; j++) {
                    const struct ggml_cgraph & g = splits[j].graph;
                    if (g.n_nodes == 0 || splits[j].head->op != GGML_OP_MUL_MAT_ID) { continue; }
                    const char * nm = strstr(splits[j].head->src[0]->name, "blk.");
                    int L = -1;
                    if (nm && sscanf(nm, "blk.%d.", &L) == 1 && L >= 0 && L < (int) first_read.size() && first_read[L] < 0) { first_read[L] = j; }
                }
                for (int j = 0; j < sched->n_splits; j++) {
                    const struct ggml_cgraph & g = splits[j].graph;
                    for (int k = 1; k < g.n_nodes; k++) {
                        if (g.nodes[k]->op == GGML_OP_MUL_MAT_ID) {
                            GGML_LOG_WARN("pred-order: split %d starts with %s %s, its expert matmul %s is node %d of %d\n", j, ggml_op_name(splits[j].head->op), splits[j].head->name, g.nodes[k]->src[0]->name, k, g.n_nodes);
                            break;
                        }
                    }
                }
                for (size_t T = 1; T < pred.size() && T < 8; T++) {
                    GGML_LOG_WARN("pred-order: layer %zu ranking in split %d, first expert split of layer %zu is %d, of layer %zu is %d\n", T, pred[T].prod, T - 1, first_read[T - 1], T, first_read[T]);
                }
            }
            GGML_LOG_WARN("pred-setup: %zu layers with a ranking in %d splits, %zu bytes pinned (have %zu)\n", pred.size(), sched->n_splits, total, pred_hsize);
        }
        if (total == 0 || !pred_hbuf) { pred.clear(); predx[0].clear(); predx[1].clear(); pred_in_split.clear(); }
        else { pred_hbase = (uint8_t *) ggml_backend_buffer_get_base(pred_hbuf); }
        for (auto & v : pred_in_split) { std::sort(v.begin(), v.end()); }   // the nearest ranking first: its layer spends the link before the ones behind it
        pred_S.assign(pred.size(), 0.0);
        pred_cap.assign(pred.size(), -1);
        for (int j = 0; j < sched->n_splits; j++) {
            const struct ggml_cgraph & g = splits[j].graph;
            if (g.n_nodes == 0 || splits[j].head->op != GGML_OP_MUL_MAT_ID) { continue; }
            const char * nm = strstr(splits[j].head->src[0]->name, "blk.");
            int L = -1;
            if (nm && sscanf(nm, "blk.%d.", &L) == 1 && L >= 0 && L < (int) pred_S.size()) { pred_S[L] += (double) splits[j].head->src[0]->nb[2]; }
        }
    }
    // the split that computes layer T's ranking has been launched: copy the rows to the host, behind it on its card's stream, and record the event
    const auto pred_queue = [&](int j) {
        for (int code : pred_in_split[j]) {
            pred_entry & e = pred_at(code);
            ggml_backend_t b = sched->backends[splits[j].backend_id];
            ggml_backend_tensor_get_async(b, e.node, pred_hbase + e.off, 0, ggml_nbytes(e.node));
            if (e.ev == NULL) { e.ev = ggml_backend_event_new(b->device); }
            if (e.ev) { ggml_backend_event_record(e.ev, b); }
            e.queued = true;
        }
    };
    // us ring ri has left before layer T's matmuls launch, behind what it was given; < 0: not known yet
    const auto pf_time_left = [&](int ri, int T) -> double {
        if (pf_layer_us <= 0.0 || pf_cur_l < 0) { return -1.0; }
        const double now = (double) ggml_time_us();
        const double lead = pf_layer_us * (double) (T - pf_cur_l) - (now - (double) pf_cur_t);
        return std::max(0.0, lead - std::max(0.0, pfu_free[ri] - now));
    };
    const auto pf_issued = [&](int ri, double bytes, double rate) {
        if (rate > 0.0) { pfu_free[ri] = std::max(pfu_free[ri], (double) ggml_time_us()) + bytes / rate; }
    };
    // What layer T stages for tensor `input` from its newest ranking, the one a nearer layer made knows better. held(id) = no upload (on the card, computed by another, already in the slot).
    // q1, always: a token's first k1 ranks. q2, as far as cap_new allows: per token the next ranks that cost an upload, what the card holds takes no place, until the token sent k2
    // (a link that cannot carry them sends fewer). Round by round, so the cap drops the worst ranks of all tokens. Returns the experts q1 sends.
    // GGML_PRED_KM=m (default: GGML_PRED_K experts): k1 = m x (experts a token uses); GGML_PRED_KM2=m2: k2 = m2 x. GGML_PRED_BUDGET=b caps the staged count at b x (experts a token uses).
    const auto pred_pick = [&](int T, const ggml_tensor * input, int n_used, int64_t cap_new, auto && held, std::vector<uint8_t> & wanted) -> int64_t {
        static const double km  = getenv("GGML_PRED_KM")     ? atof(getenv("GGML_PRED_KM"))     : 0;
        static const double km2 = getenv("GGML_PRED_KM2")    ? atof(getenv("GGML_PRED_KM2"))    : 0;
        static const double bud = getenv("GGML_PRED_BUDGET") ? atof(getenv("GGML_PRED_BUDGET")) : 0;
        const int64_t k1 = pred_m > 0.0 ? (int64_t) n_used : km  > 0 ? (int64_t) (km *n_used + 0.5) : pred_k;
        const int64_t k2 = std::max(k1, pred_m > 0.0 ? (int64_t) (pred_m*n_used + 0.5) : km2 > 0 ? (int64_t) (km2*n_used + 0.5) : k1);
        const int64_t cap = bud > 0 ? (int64_t) (bud*n_used + 0.5) : INT64_MAX;
        wanted.assign((size_t) input->ne[2], 0);
        const pred_entry * e = NULL;
        for (int lag = 2; lag >= 0; --lag) {
            const std::vector<pred_entry> & pv = lag == 0 ? pred : predx[lag - 1];
            if (T < (int) pv.size() && pv[T].prod >= 0 && pv[T].queued) { e = &pv[T]; }
        }
        if (e == NULL) { return 0; }
        if (e->ev) { ggml_backend_event_synchronize(e->ev); }
        const int32_t * rk = (const int32_t *) (pred_hbase + e->off);
        std::vector<int64_t> at((size_t) e->ne1, 0), sent((size_t) e->ne1, 0);   // per token: the next rank to read, the experts it sent
        int64_t n_want = 0, n_new = 0, n_q1 = 0;
        for (int64_t round = 0; round < k1 + k2 && n_want < cap && (round < k1 || n_new < cap_new); ++round) {
            for (int64_t t = 0; t < e->ne1 && n_want < cap && (round < k1 || n_new < cap_new); ++t) {
                while (at[t] < e->ne0 && sent[t] < k2) {
                    const int32_t id = rk[t*e->ne0 + at[t]++];
                    const bool none = id < 0 || id >= input->ne[2] || held((int64_t) id);
                    if (!none) {
                        if (!wanted[id]) { wanted[id] = 1; n_want++; n_new++; }
                        sent[t]++;
                    }
                    if (!none || round < k1) { break; }
                }
            }
            if (round + 1 == k1) { n_q1 = n_new; }
        }
        return n_q1;
    };
    // the experts of `want` the slot lacks, in runs, on the ring's stream, each with the padding behind it when the next expert is empty. Returns the bytes.
    const auto pf_fill = [&](prefetch_pending & q, int backend_id, const std::vector<uint8_t> & want, int * n_out) -> double {
        struct sched_pf_ring * LR = &sched->prefetch_ring[q.ring];
        const size_t esz = q.input->nb[2];
        const size_t padE = q.hi < q.input->ne[2] ? ggml_backend_sched_expert_pad(sched, backend_id, q.input) : 0;
        const size_t ipad = ggml_backend_sched_expert_pad(sched, backend_id, q.input);
        int n = 0;
        double bytes = 0.0;
        int64_t run0 = -1;
        for (int64_t id = q.lo; id <= q.hi; ++id) {
            const bool need = id < q.hi && want[id] && !q.filled[(size_t) (id - q.lo)] && (q.remote.empty() || !q.remote[id]);
            if (need) {
                if (run0 < 0) { run0 = id; }
                q.filled[(size_t) (id - q.lo)] = 1;
                n++;
                continue;
            }
            if (run0 >= 0) {
                const bool next_empty = id < q.hi && !q.filled[(size_t) (id - q.lo)];
                const size_t o = (size_t) run0*esz;
                const size_t len = (size_t) (id - run0)*esz + (id == q.hi ? padE : (next_empty ? ipad : 0));
                ggml_backend_sched_upload_weight(sched, LR->backend, q.input, q.input_cpy, o, len);
                bytes += (double) (id - run0)*esz;
                ggml_backend_sched_upload_add(sched->backends[backend_id]->device, (uint64_t) (id - run0)*esz);
                run0 = -1;
            }
        }
        if (q.hi == q.input->ne[2] && n > 0) { ggml_backend_tensor_zero_tail_fork(LR->backend, q.input_cpy); }
        if (n > 0) { ggml_backend_event_record(LR->ready[q.slot], LR->backend); }
        *n_out = n;
        return bytes;
    };
    // GGML_PF_STATS=1: one line per prompt graph on stderr, how many splits were staged by the prefetch ring and why the others were not (see prefetch_target for 1..5)
    static const bool pf_stats = getenv("GGML_PF_STATS") != NULL;
    int pfs_fired = 0, pfs_why[7] = {0}, pfs_card = 0, pfs_dev = 0, pfs_prep = 0;
    double pfs_res_b = 0.0, pfs_up_b = 0.0;   // staged bytes copied on the card from its expert cache / uploaded from host memory
    // GGML_PF_TRACE=1: for graphs of 300+ splits, one line per staged copy (split, card, expert range, microseconds since the graph started, the split being launched at that moment)
    // and one per launched split (card, first node), to read the issue order of both cards' copies against an nsys timeline.
    static const bool pf_trace = getenv("GGML_PF_TRACE") && atoi(getenv("GGML_PF_TRACE")) == 1;
    const int64_t pft_t0 = ggml_time_us();
    int pft_cur = -1;
    // Release of a staging slot. A slot may be overwritten once the matmul that read it has finished: an event recorded on the card's compute stream behind that
    // split, which the next upload into the slot waits for. Recorded right behind the split, the upload started the moment the matmul ended, and at the end of a
    // card's expert chain that is exactly when the layer's hand-off needs the same link: the copies of one card run one after the other, so the helper's partial sum
    // stood behind the owner's own upload (nsys, OLMoE 3.4k tokens, x16 owner + x4 helper: 2.0 ms per layer with no kernel on the owner, and the three uploads of a
    // layer were three pieces spread over 20 ms). Rule, for any number of cards: if a copy between GPUs that touches this card (as source or destination) comes
    // later in the graph, the slot is released behind THAT copy, together with the card's other slots waiting for it. The uploads of a layer's three tensors then
    // run as one block right after the hand-off (for the owner: under its dense part; for a helper: while it has nothing to compute), and never in front of it.
    // A card without a later hand-off (one GPU, the last layer) releases behind the split as before. GGML_PF_RELEASE=split restores that everywhere.
    static const bool pf_release_env = getenv("GGML_PF_RELEASE") && strcmp(getenv("GGML_PF_RELEASE"), "split") == 0;
    const bool pf_release_split = pf_release_env || sched->dense_pf;   // dense weights: their plan counts on the bytes from the last reader on
    struct pend_free { int ring; int slot; };
    std::vector<std::vector<pend_free>> pf_pend(sched->n_backends);
    std::vector<std::vector<int>> xnext;   // xnext[b][j]: the first split >= j whose input copies cross between GPUs and touch backend b; n_splits when none
    int  pft_issued  = -1;                 // the last split whose input copies have been queued
    bool pf_deferred = false;              // set by fire_prefetch: the upload waits for a hand-off that releases its slot
    sched->xcopy_touched = 0;
    if (pf_on && !pf_release_split) {
        const auto is_gpu = [&](int b) { return ggml_backend_dev_type(ggml_backend_get_device(sched->backends[b])) == GGML_BACKEND_DEVICE_TYPE_GPU; };
        std::vector<uint32_t> xm(sched->n_splits, 0);
        for (int j = 0; j < sched->n_splits; j++) {
            const struct ggml_backend_sched_split * sj = &splits[j];
            for (int i = 0; i < sj->n_inputs; i++) {
                struct ggml_tensor * in = sj->inputs[i];
                if (ggml_backend_sched_is_user_input(in) || ggml_backend_sched_is_host_weight(in)) { continue; }
                const int sb = tensor_backend_id(in);
                if (sb >= 0 && sb != sj->backend_id && is_gpu(sb) && is_gpu(sj->backend_id)) { xm[j] |= (1u << sb) | (1u << sj->backend_id); }
            }
        }
        xnext.assign(sched->n_backends, std::vector<int>(sched->n_splits + 2, sched->n_splits));
        for (int b = 0; b < sched->n_backends; b++) {
            for (int j = sched->n_splits - 1; j >= 0; j--) { xnext[b][j] = (xm[j] >> b & 1) ? j : xnext[b][j + 1]; }
        }
    }
    const auto release_slots = [&](int b) {
        for (const pend_free & q : pf_pend[b]) { ggml_backend_event_record(sched->prefetch_ring[q.ring].free[q.slot], sched->backends[b]); }
        pf_pend[b].clear();
    };
    // the slot of staged split j is given back: its last reader, split `at` on card b, has been launched (the kernels captured the slot's address); the copy
    // tensor points at its own memory again
    const auto pf_finish = [&](int j, int at, int b) {
        prefetch_pending & q = lookahead[j];
        if (pf_release_split || xnext.empty() || xnext[b][at + 1] >= sched->n_splits) {
            ggml_backend_event_record(sched->prefetch_ring[q.ring].free[q.slot], sched->backends[b]);
        } else {
            pf_pend[b].push_back({ q.ring, q.slot });   // behind this card's next hand-off, see "release of a staging slot"
        }
        q.input_cpy->buffer = q.saved_buffer;
        q.input_cpy->data   = q.saved_data;
        q.redirected = false;
    };
    // card stamps (see ggml_sched_card_stat): the passes whose expert chains are measured, every split on a GPU; set up below, before the first staging
    // upload is issued (fire_prefetch stamps the upload stream too)
    int cs_set = -1;
    std::vector<int> cs_idx(sched->n_splits, -1);
    // dense weights: which go ahead of their product on each card, where and when is known before the graph starts (ggml-dense-ring-fork.h)
    struct dense_run { struct sched_pf_ring * R; dense_ring r; std::vector<dense_ring::place> at; size_t next; };
    std::vector<dense_run> dense_runs;
    bool dense_cross = false;   // what other cards computed comes over the same link
    std::vector<dense_clock *> dense_clk(sched->n_backends, NULL);   // this pass is timed on these cards
    for (int r = 0; pf_on && sched->dense_pf && r < sched->prefetch_n_rings; r++) {
        struct sched_pf_ring * R = &sched->prefetch_ring[r];
        if (R->region_buf == NULL) { continue; }   // their buffer comes from the pool only
        dense_graph d = ggml_backend_sched_dense_graph(sched, R->dev, 1.0);
        if (d.r.it.empty() || !ggml_backend_sched_ring_open(R, R->dev)) { continue; }
        for (double b : d.r.x) { dense_cross = dense_cross || b > 0.0; }
        if (g_stamp_fn != NULL && !sched->callback_eval && d.rows > 0.0) {
            std::lock_guard<std::mutex> lk(g_dense_mu);
            const dense_clock * c = ggml_backend_sched_dense_clock(R->dev, d.key, d.rows, false);
            if (c == NULL || c->off(d.rows) > std::log(1.5)) {
                g_dense_timed.emplace_back(new dense_timed{ R->dev, d.key, {} });
                dense_clock & n = g_dense_timed.back()->c;
                n.rows = d.rows;
                n.at.resize(sched->n_splits);
                n.own.assign(sched->n_splits, 0);
                int b = -1;
                for (int j = sched->n_splits - 1; j >= 0; j--) {
                    if (splits[j].graph.n_nodes == 0 || ggml_backend_get_device(sched->backends[splits[j].backend_id]) != R->dev) { continue; }
                    b = splits[j].backend_id;
                    n.own[j] = 1;
                }
                dense_clk[b] = &n;
                g_stamp_fn(sched->backends[b], &n.start);
            }
        }
        double link = 0.0;
        if (d.timed) {
            std::lock_guard<std::mutex> lk(g_dense_mu);
            link = g_dense_link[R->dev];
        }
        std::vector<dense_ring::place> at = d.r.plan(R->region_cap, GGML_SCHED_MAX_PREFETCH_SLOTS, link);
        dense_runs.push_back({ R, std::move(d.r), std::move(at), 0 });
    }
    // dense_slot, dense_off: a dense weight's fences and its place in the lent region
    const auto fire_prefetch = [&](int target_id, int dense_slot = -1, size_t dense_off = 0) {
        char nvtx_pf[120] = "";
        if (g_nvtx_on) { snprintf(nvtx_pf, sizeof nvtx_pf, "PREFETCH issue split %d %s", target_id, target_id < sched->n_splits ? ggml_backend_name(sched->backends[splits[target_id].backend_id]) : "-"); }
        nvtx_scope nvtx_pfs(nvtx_pf);
        if (!pf_on || target_id >= sched->n_splits || lookahead[target_id].slot != -1 || sched->prefetch_n_slots < 2) {
            return;
        }
        struct ggml_backend_sched_split * s = &splits[target_id];
        ggml_tensor * input = NULL, * input_cpy = NULL;
        int why = 0;
        if (!ggml_backend_sched_prefetch_target(sched, s, &input, &input_cpy, &why)) {
            pfs_why[why]++;
            static const bool pf_dump = getenv("GGML_PF_STATS") && atoi(getenv("GGML_PF_STATS")) >= 2;
            static int dumped = 0;
            if (pf_dump && (why == 2 || why == 3) && s->graph.n_nodes > 2 && dumped < 14 && sched->n_splits > 100 && sched->n_splits < 160) {
                dumped++;
                GGML_LOG_WARN("pf-dump: split %d on %s, why %d, %d nodes, %d inputs; nodes:", target_id, ggml_backend_name(sched->backends[s->backend_id]), why, s->graph.n_nodes, s->n_inputs);
                for (int i = 0; i < s->graph.n_nodes && i < 6; i++) {
                    GGML_LOG_WARN(" [%s %s]", ggml_op_name(s->graph.nodes[i]->op), s->graph.nodes[i]->name);
                }
                GGML_LOG_WARN(" inputs:");
                for (int i = 0; i < s->n_inputs && i < 6; i++) {
                    GGML_LOG_WARN(" [%s]", s->inputs[i]->name);
                }
                GGML_LOG_WARN("\n");
            }
            return;
        }
        // fork: two splits that read the same weight through the same copy tensor (the expert matmul of every token range of a dense split pass, --moe
        // split-pieces) are never staged at the same time. The copy's data pointer points at the slot from the fire to the split's launch, and a second fire in
        // between moved it under the first: that split ran on the other's slot while it was still being uploaded, the other on the unstaged buffer ('!!!!'
        // answers, Qwen3.8-Flash-Next 60k). The later split is fired once the earlier one has launched (fire_ahead runs after every launch).
        for (int j = 0; j < target_id; ++j) {
            if (lookahead[j].redirected && lookahead[j].input_cpy == input_cpy) {
                return;
            }
        }
        // fork (GGML_PRED_K): this layer's ranking is not on its way yet: the upload is issued after the launch that queues it (fire_ahead comes back after every
        // launch, and nothing of this card overtakes a deferred upload)
        int pred_T = -1;
        int pred_look = 0;
        const bool dense = s->head->op == GGML_OP_MUL_MAT;
        if (pred_k > 0 && !pred.empty() && !dense) {
            int T = -1;
            if (sscanf(input->name, "blk.%d.", &T) == 1 && T >= 0 && T < (int) pred.size() && pred[T].prod >= 0) {
                if (!pred[T].queued) {
                    // --moe pp-depth: a ranking made earlier is there, and its q1 fits in what the nearer layers leave of the time to the next layer's start: it goes now, each nearer ranking tops the slot up
                    for (int lag = 1; lag < pred_depth && pred_look == 0; ++lag) {
                        if (T < (int) predx[lag - 1].size() && predx[lag - 1][T].prod >= 0 && predx[lag - 1][T].queued) { pred_look = lag; }
                    }
                    const struct sched_pf_ring * Rf = ggml_backend_sched_pf_ring_for(sched, sched->backends[s->backend_id]->device);
                    const double left = Rf && pred_look > 0 ? pf_time_left((int) (Rf - sched->prefetch_ring), T - pred_look) : -1.0;
                    const double rt   = ggml_backend_sched_pf_rate(sched->backends[s->backend_id]->device);
                    const bool far_ok = left >= 0.0 && rt > 0.0 && pred_q1 * pred_S[T] / rt <= left;
                    if (!far_ok) { pf_deferred = true; return; }
                }
                pred_T = T;
            }
        }
        ggml_backend_t s_backend = sched->backends[s->backend_id];
        // The ring of this split's card (created on first use): its own stream, events and slots, and the staging blocks the expert cache lent on THIS card.
        struct sched_pf_ring * R = ggml_backend_sched_pf_ring_for(sched, s_backend->device);
        if (R == NULL || R->n_slots < 2 || (dense && dense_slot < 0)) {
            pfs_dev++;
            return;
        }
        const int ri = (int) (R - sched->prefetch_ring);
        const size_t need = ggml_backend_sched_prefetch_bytes(sched, s, input);
        if (dense) {
            pf_slot_buf [ri][dense_slot] = R->region_buf;
            pf_slot_data[ri][dense_slot] = (uint8_t *) ggml_backend_buffer_get_base(R->region_buf) + R->region_off + dense_off;
        } else if (!ggml_backend_sched_prefetch_prepare(sched, R, s_backend, need, R->n_slots, pf_slot_buf[ri], pf_slot_data[ri])) {
            pfs_prep++;
            return;
        }
        {
            // the slot this upload would take is still waiting for its release behind a hand-off of this card: the upload is issued then (fire_ahead comes back
            // after every launch). No hand-off before the target split needs the slot: released now, behind everything queued on the card so far.
            bool waiting = false;
            for (const pend_free & q : pf_pend[s->backend_id]) { if (q.ring == ri && q.slot == R->cur) { waiting = true; } }
            if (waiting) {
                if (!xnext.empty() && xnext[s->backend_id][pft_issued + 1] < target_id) { pf_deferred = true; return; }
                release_slots(s->backend_id);
            }
        }
        pfs_fired++;
        if (pf_trace && sched->n_splits > 300) {
            const ggml_tensor * mmn = s->head;
            GGML_LOG_WARN("pf-trace: staged split %d card %s experts [%d,%d) issued at %lld us while launching split %d\n", target_id, ggml_backend_name(s_backend),
                    (int) ggml_backend_sched_range_lo(mmn), (int) ggml_backend_sched_range_hi(mmn), (long long) (ggml_time_us() - pft_t0), pft_cur);
        }
        const int slot = dense ? dense_slot : R->cur;
        if (!dense) { R->cur = (R->cur + 1) % R->n_slots; }
        ggml_backend_sched_slot_take(sched, R, slot, s_backend, pf_slot_buf[ri][slot], pf_slot_data[ri][slot], need);   // whoever used these bytes last has finished
        // card stats: the upload stream's own time for this split's experts, from behind the slot's release to the ready event (link_us)
        int64_t * ut1_dst = NULL;
        if (cs_set >= 0 && cs_idx[target_id] >= 0 && ggml_backend_sched_pass_detail()) {
            g_stamp_fn(R->backend, &g_card_buf[cs_set][cs_idx[target_id]].ut0);
            ut1_dst = &g_card_buf[cs_set][cs_idx[target_id]].ut1;
        }
        prefetch_pending & p = lookahead[target_id];
        p.slot = slot; p.ring = ri; p.input = input; p.input_cpy = input_cpy; p.slot_buf = pf_slot_buf[ri][slot];
        p.saved_buffer = input_cpy->buffer;
        p.saved_data   = input_cpy->data;
        p.redirected   = true;
        {
            const auto it = cpy_last.find(input_cpy);
            p.last_reader = it != cpy_last.end() ? std::max(it->second, target_id) : target_id;
        }
        input_cpy->buffer = pf_slot_buf[ri][slot];
        input_cpy->data   = pf_slot_data[ri][slot];
        // The slot rotates from graph to graph (ring cursor), so a reused graph's split may read its weights from another slot than at its capture. A new uid
        // makes the CUDA graph cache compare the split's nodes (the uid fast path compares nothing) and capture again when the address changed; a replay would
        // otherwise read the slot of an earlier pass, which by now holds another layer's experts (the same kind of stale address as the scratch region of).
        // Prompt passes only: decode graphs stage nothing.
        for (int j = target_id; j <= p.last_reader; j++) {   // the later splits that read the same copy too
            if (splits[j].backend_id == s->backend_id) { splits[j].graph.uid = ggml_graph_next_uid(); }
        }
        // Only the experts this MUL_MAT_ID owns (--moe prefill-split gives each card an id range, op_params 8 and 9; 0 is the precision, 1 the skip flag, 3 the src1 precision): one copy of that contiguous range,
        // not the whole tensor. The padding after the range is the MMQ rule of sched_copy_experts: the next expert's first bytes must not hold NaNs.
        const ggml_tensor * mm_node = s->head;
        p.lo = 0; p.hi = input->ne[2];
        if (ggml_backend_sched_range_hi(mm_node) > ggml_backend_sched_range_lo(mm_node)) { p.lo = ggml_backend_sched_range_lo(mm_node); p.hi = std::min<int64_t>(ggml_backend_sched_range_hi(mm_node), input->ne[2]); }
        // A slot that holds only the range (see ggml_backend_sched_prefetch_bytes) starts with expert `lo`: the tensor's data pointer is moved back by lo experts,
        // so expert id still sits at data + id x expert size. The matmul reads only ids in [lo, hi) (the others are -1), so it never leaves the slot.
        if (p.lo > 0 && need < ggml_backend_buft_get_alloc_size(ggml_backend_get_default_buffer_type(s_backend), input)) {
            input_cpy->data = pf_slot_data[ri][slot] - (size_t) p.lo*input->nb[2];
        }
        {
            const size_t esz = input->nb[2];
            const size_t off = (size_t) p.lo*esz;
            const size_t pad = p.hi < input->ne[2] ? ggml_backend_sched_expert_pad(sched, s->backend_id, input) : 0;
            // Staging fill from what the card already holds. The card's expert cache keeps experts for generation in its pool (Qwen3.8-Flash-Next on the x16
            // card: 19 GB, about 40% of all experts); a prompt pass used to upload every expert of the range from host memory anyway, those included. Now the
            // experts the cache holds on this card are copied on the card (one kernel for all of them, CUDA: ggml_backend_cuda_copy_slices_fork, else one copy
            // each) and only the runs of missing ones cross the link. Both go on the ring's own stream, so the ready event below covers them, as before. The
            // MMQ padding rule stays: the bytes after the range come from host memory (the run that reaches `hi` carries them), and the tensor's end is zeroed.
            // --moe pf-resident=0 (no query registered) is the old single upload.
            std::vector<const void *> where;
            ggml_backend_buffer_t where_buf = NULL;
            int n_res = 0;
            where.assign((size_t) (p.hi - p.lo), NULL);
            if (g_moe_where_fn && !dense) {
                n_res = g_moe_where_fn(input, (int32_t) p.lo, (int32_t) p.hi, s_backend->device, where.data(), &where_buf, g_moe_where_ud);
            }
            // the prompt mix: another card computes these experts from its own blocks, no id of this card's matmul reads them (1 = neither copied nor uploaded)
            for (int64_t id = p.lo; id < p.hi; ++id) {
                if (where[(size_t) (id - p.lo)] != (const void *) 1) { continue; }
                where[(size_t) (id - p.lo)] = NULL;
                if (p.remote.empty()) { p.remote.assign((size_t) input->ne[2], 0); }
                p.remote[id] = 1;
            }
            // fork (GGML_PRED_K): the experts to stage by prediction; empty = all of them
            std::vector<uint8_t> wanted;
            const double pf_rt = pred_T >= 0 ? ggml_backend_sched_pf_rate(s_backend->device) : 0.0;
            const double up_b0 = pfs_up_b;
            if (pred_T >= 0) {
                const int n_used = s->graph.n_nodes > 0 && s->head->src[2] ? (int) s->head->src[2]->ne[0] : 8;
                const bool first_of_layer = pred_cap[pred_T] < 0;
                if (first_of_layer) {
                    const double left = pf_time_left(ri, pred_T - pred_look), S = pred_S[pred_T];
                    pred_cap[pred_T] = left >= 0.0 && pf_rt > 0.0 && S > 0.0 ? (int64_t) (left * pf_rt / S) : INT64_MAX;
                }
                const auto held = [&](int64_t id) { return id < p.lo || id >= p.hi || where[(size_t) (id - p.lo)] != NULL || (!p.remote.empty() && p.remote[id]); };
                const int64_t n_q1 = pred_pick(pred_T, input, n_used, pred_cap[pred_T], held, wanted);
                if (first_of_layer) { pred_q1 = (double) n_q1; }
                p.partial = true;
                p.layer   = pred_T;
                p.look    = pred_look;
                p.filled.assign((size_t) (p.hi - p.lo), 0);
                for (int64_t id = p.lo; id < p.hi; ++id) { pfs_pred_exp += wanted[id]; }
                pfs_pred_t++;
            }
            if (!p.remote.empty()) {
                if (wanted.empty()) { wanted.assign((size_t) input->ne[2], 1); p.filled.assign((size_t) (p.hi - p.lo), 0); }
                for (int64_t id = p.lo; id < p.hi; ++id) { if (p.remote[id]) { wanted[id] = 0; } }
            }
            if ((n_res <= 0 || where_buf == NULL) && wanted.empty()) {
                // a card's uploads run one after the other: a big weight in one piece held up the rows from the other card behind it for 4 ms, in every layer (FLUX.2 on two RTX 3090)
                const size_t len = (size_t) (p.hi - p.lo)*esz + pad;
                const size_t piece = dense_cross && dense && ggml_rampool_table_fork(input) == NULL && !ggml_moe_read_serves(input) ? (size_t) 4 << 20 : len;
                for (size_t o = 0; o < len; o += piece) { ggml_backend_sched_upload_weight(sched, R->backend, input, input_cpy, off + o, std::min(piece, len - o)); }
                pfs_up_b += (double) (p.hi - p.lo)*esz;
                if (dense) { g_dense_pf_b.fetch_add((uint64_t) (p.hi - p.lo)*esz, std::memory_order_relaxed); g_dense_pf_n.fetch_add(1, std::memory_order_relaxed); }
                ggml_backend_sched_upload_add(s_backend->device, (uint64_t) (p.hi - p.lo)*esz);
            } else {
                typedef bool (*copy_slices_t)(ggml_backend_t, const void * const *, void * const *, size_t, size_t);
                static std::mutex slices_mu;
                static ggml_backend_dev_t slices_dev[16] = {};
                static copy_slices_t      slices_fn [16] = {};
                copy_slices_t copy_slices = NULL;
                {
                    std::lock_guard<std::mutex> lk(slices_mu);
                    int k = 0;
                    while (k < 16 && slices_dev[k] != NULL && slices_dev[k] != s_backend->device) { k++; }
                    if (k < 16 && slices_dev[k] == NULL) {
                        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(s_backend->device);
                        slices_dev[k] = s_backend->device;
                        slices_fn[k]  = reg ? (copy_slices_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fork_copy_slices_fork") : NULL;
                    }
                    copy_slices = k < 16 ? slices_fn[k] : NULL;
                }
                // GGML_PF_SLICES=1 (test): the one-launch slice kernel. Off by default: it takes its pointer arrays from the backend's CUDA pool, and with the
                // compute alias that pool is served from lent blocks the compute stream uses at the same time (Qwen3.8-Flash-Next perplexity, chunk 2: illegal
                // memory access). One device copy per expert instead (a few microseconds of host time each).
                static const bool use_slices = getenv("GGML_PF_SLICES") && atoi(getenv("GGML_PF_SLICES")) == 1;
                if (!use_slices) { copy_slices = NULL; }
                std::vector<const void *> srcs;
                std::vector<void *> dsts;
                int64_t run0 = -1;
                const size_t ipad = wanted.empty() ? 0 : ggml_backend_sched_expert_pad(sched, s->backend_id, input);   // behind a run that a skipped expert follows
                for (int64_t id = p.lo; id <= p.hi; ++id) {
                    const bool res  = id < p.hi && where[(size_t) (id - p.lo)] != NULL;
                    const bool skip = id < p.hi && !res && !wanted.empty() && !wanted[id];   // neither predicted nor on the card: uploaded late if the real ids need it
                    if (id < p.hi && !res && !skip) {
                        if (run0 < 0) { run0 = id; }
                        if (!wanted.empty()) { p.filled[(size_t) (id - p.lo)] = 1; pfs_pred_up += 1; }
                        continue;
                    }
                    if (id < p.hi && res && !wanted.empty()) { p.filled[(size_t) (id - p.lo)] = 1; }
                    if (run0 >= 0) {   // a run of missing experts ends here: one upload (with the padding when it reaches the range's end, or a skipped expert follows)
                        const size_t o = (size_t) run0*esz;
                        const size_t n = (size_t) (id - run0)*esz + (id == p.hi ? pad : (skip ? ipad : 0));
                        ggml_backend_sched_upload_weight(sched, R->backend, input, input_cpy, o, n);
                        pfs_up_b += (double) (id - run0)*esz;
                        ggml_backend_sched_upload_add(s_backend->device, (uint64_t) (id - run0)*esz);
                        run0 = -1;
                    } else if (skip && id > p.lo && where[(size_t) (id - 1 - p.lo)] != NULL) {   // a skipped expert behind a resident one: its first bytes are the resident one's padding
                        ggml_backend_sched_upload_weight(sched, R->backend, input, input_cpy, (size_t) id*esz, ipad);
                    } else if (id == p.hi && pad > 0) {   // the range ended with a resident expert: the padding bytes still come from host memory
                        ggml_backend_sched_upload_weight(sched, R->backend, input, input_cpy, (size_t) p.hi*esz, pad);
                    }
                    if (res) {
                        srcs.push_back(where[(size_t) (id - p.lo)]);
                        dsts.push_back((uint8_t *) input_cpy->data + (size_t) id*esz);
                    }
                }
                if (!srcs.empty() && !(copy_slices && copy_slices(R->backend, srcs.data(), dsts.data(), srcs.size(), esz))) {
                    for (size_t i = 0; i < srcs.size(); ++i) {
                        ggml_tensor sv = {}, dv = {};
                        sv.type = GGML_TYPE_I8; sv.buffer = where_buf; sv.data = (void *) srcs[i];
                        sv.ne[0] = (int64_t) esz; sv.ne[1] = sv.ne[2] = sv.ne[3] = 1; sv.nb[0] = 1; sv.nb[1] = sv.nb[2] = sv.nb[3] = esz;
                        dv = sv; dv.buffer = input_cpy->buffer; dv.data = dsts[i];
                        ggml_backend_tensor_copy_async(R->backend, R->backend, &sv, &dv);
                    }
                }
                pfs_res_b += (double) srcs.size()*esz;
            }
            if (p.hi == input->ne[2]) {
                ggml_backend_tensor_zero_tail_fork(R->backend, input_cpy);   // the range ends at the tensor's end: zeros behind it (see there)
            }
            if (pred_T >= 0) { pf_issued(ri, pfs_up_b - up_b0, pf_rt); }
        }
        if (ut1_dst) { g_stamp_fn(R->backend, ut1_dst); }
        ggml_backend_event_record(R->ready[slot], R->backend);
    };
    // The lookahead is counted PER CARD, not in splits: after split k is launched, every card keeps its next PF_PER_CARD staged expert splits in flight (fired, not yet
    // launched). Counted in splits (LOOKAHEAD) it fired only split k+2, and in the multi-GPU prompt split, where the splits of a layer alternate between the cards, the
    // other card's upload for the coming layer was issued only when the scheduler reached that card's split: nsys, GLM 8k, split: the x4 card's upload started 60-110 ms after
    // the x16's and its compute waited for it (copy, then compute, no overlap), the cards' kernels ran at the same time for 0.47 s of 17 s. With one card the two rules
    // are the same (k+1 was fired earlier, k+2 now). PF_WINDOW bounds the scan for splits that are no prefetch target.
    // In flight per card: one less than the card's staging slots (a slot is reused only when the matmul that read it has finished), at least LOOKAHEAD + 1. With 3 slots
    // that is 2, fewer than one layer's 3 expert tensors (gate, up, down): the next layer's copies could start only when the current layer's matmuls ran, which on the slow
    // card is at the end of the layer (nsys, OLMoE split: the x4 card prefetched nothing ahead). With 6 slots (two layers) the next layer's copies start right after the
    // current layer's, limited by the copy engine only. PF_WINDOW: the scan reaches over a whole layer of splits in the multi-GPU split (about 10 per layer).
    const int PF_PER_CARD = std::max(LOOKAHEAD + 1, sched->prefetch_n_slots - 1);
    static const int PF_WINDOW = 64;
    const auto fire_ahead = [&](int k) {
        if (sched->dense_pf) {
            for (dense_run & d : dense_runs) {
                for (; d.next < d.r.it.size(); d.next++) {
                    if (!d.r.ahead(d.at, d.next)) { continue; }
                    if (d.at[d.next].after > k) { break; }
                    if (d.at[d.next].rows) { ggml_backend_event_wait(d.R->backend, d.R->rows); }
                    fire_prefetch(d.r.it[d.next].first, (int) (d.next % GGML_SCHED_MAX_PREFETCH_SLOTS), d.at[d.next].off);
                }
            }
            return;
        }
        std::vector<int> pend(held_n);   // slots held for a later reader of their copy are in flight too
        std::vector<char> held(sched->n_backends, 0);   // this card's next upload waits for a slot release: nothing later of the card may overtake it (the ring is first in, first out)
        for (int j = k + 1; j < sched->n_splits && j <= k + PF_WINDOW; j++) {
            const int b = splits[j].backend_id;
            if (lookahead[j].slot != -1) { pend[b]++; continue; }
            // a card whose ring got fewer slots for this graph (the lent region holds fewer, see prefetch_prepare) keeps fewer uploads in flight: one less than its slots,
            // or the ring would hand an upload the slot of a split that has not run yet
            const struct sched_pf_ring * Rb = ggml_backend_sched_pf_ring_for(sched, sched->backends[b]->device);
            const int lim = Rb ? std::min(PF_PER_CARD, std::max(LOOKAHEAD + 1, Rb->n_slots - 1)) : PF_PER_CARD;
            if (pend[b] >= lim || held[b]) { continue; }
            pf_deferred = false;
            fire_prefetch(j);
            if (pf_deferred) { held[b] = 1; }
            if (lookahead[j].slot != -1) { pend[b]++; }
        }
    };
    // Stamps of the expert chains (see ggml_sched_chain_stat): the expert matmul splits of the multi-GPU prompt split are grouped by (layer, card); the layer is
    // the number at the end of the MUL_MAT_ID's name ("ffn_moe_gate-12"). Only when the previous measurement has left the cards.
    int ch_set = -1, ch_n = 0, ch_ended = 0;
    std::vector<int>  ch_first(sched->n_splits, -1), ch_last(sched->n_splits, -1);
    std::vector<int>  ch_tail(sched->n_backends, -1);   // the chain that ended last on this card, until anything else is launched on it
    std::vector<char> ch_out;
    sched->xcopy_src = 0;
    if (g_stamp_fn != NULL && !sched->callback_eval && sched->n_splits > 1) {
        std::vector<struct ggml_sched_chain_stat> found;
        std::vector<int> found_last;
        for (int j = 0; j < sched->n_splits; j++) {
            const struct ggml_backend_sched_split * sj = &splits[j];
            if (sj->graph.n_nodes == 0) { continue; }
            const struct ggml_tensor * n0 = sj->head;
            if (n0->op != GGML_OP_MUL_MAT_ID || !(ggml_fork_mmid_range_hi(n0) > ggml_fork_mmid_range_lo(n0))) { continue; }
            const char * dash = strrchr(n0->name, '-');
            if (dash == NULL || dash[1] < '0' || dash[1] > '9') { continue; }
            const int layer = atoi(dash + 1);
            int idx = -1;
            for (size_t i = 0; i < found.size(); i++) {
                if (found[i].layer == layer && found[i].backend == sched->backends[sj->backend_id] && found[i].lo == ggml_fork_mmid_range_lo(n0)) { idx = (int) i; }
            }
            if (idx < 0) {
                struct ggml_sched_chain_stat e = {};
                e.layer = layer; e.backend = sched->backends[sj->backend_id]; e.lo = ggml_fork_mmid_range_lo(n0); e.hi = ggml_fork_mmid_range_hi(n0);
                e.n_tokens = n0->src[2] ? n0->src[2]->ne[1] : 0;
                idx = (int) found.size();
                found.push_back(e); found_last.push_back(j);
                ch_first[j] = idx;
            }
            found_last[idx] = j;
        }
        if (!found.empty() && found.size() <= GGML_SCHED_MAX_CHAIN_STATS) {
            std::lock_guard<std::mutex> lk(g_chain_mu);
            ggml_backend_sched_chain_roll();
            if (g_chain_live < 0) {
                ch_set = g_chain_done == 0 ? 1 : 0;
                ch_n   = (int) found.size();
                for (int i = 0; i < ch_n; i++) { g_chain_buf[ch_set][i] = found[i]; ch_last[found_last[i]] = i; }
                g_chain_n[ch_set] = ch_n;
                g_chain_live = ch_set;
                ch_out.assign(ch_n, 0);
            }
        }
        if (ch_set < 0) { std::fill(ch_first.begin(), ch_first.end(), -1); }
    }
    // card stamps (see ggml_sched_card_stat): the passes whose expert chains are measured, every split on a GPU
    static const bool card_stats = !(getenv("GGML_SCHED_CARD_STATS") && atoi(getenv("GGML_SCHED_CARD_STATS")) == 0);
    // A pass that streams into the cache's blocks (--moe staging=0) has no chain stamps: its expert splits start at the table read, not at a MUL_MAT_ID with an id
    // range. Without card stamps the dense split's balance saw no pass at all: no balance line, the token shares stayed where they started (GLM 3.0 12k)
    bool cs_pass = false;
    // every multi-split pass of a prompt call while the caller asks for it (--moe pp-parts-all=1, ggml_backend_sched_card_stats_all): the planner's estimate
    // replay needs each pass's kernel times, also of the stream from RAM and of passes with every expert on the card
    // shortcut: those stamps reach the dense split's balance as well; a diagnostic switch for the planner lists, not for timed A/Bs
    const bool all_pass = g_card_all.load(std::memory_order_relaxed) && ch_set < 0 && g_stamp_fn != NULL && !sched->callback_eval && sched->n_splits > 1;
    if (ch_set < 0 && g_stamp_fn != NULL && !sched->callback_eval && sched->n_splits > 1) {
        for (int j = 0; j < sched->n_splits && !cs_pass; j++) { cs_pass = splits[j].graph.n_nodes > 0 && ggml_sched_cs_split(splits[j].head); }
    }
    if (card_stats && (ch_set >= 0 || cs_pass || all_pass) && sched->n_splits <= GGML_SCHED_MAX_CARD_STAMPS && sched->n_backends <= GGML_SCHED_CARD_MAX_BE) {
        std::lock_guard<std::mutex> lk(g_chain_mu);
        ggml_backend_sched_card_roll();
        if (g_card_live < 0) {
            cs_set = g_card_done == 0 ? 1 : 0;
            int n = 0;
            for (int j = 0; j < sched->n_splits; j++) {
                const struct ggml_backend_sched_split * sj = &splits[j];
                if (sj->graph.n_nodes == 0) { continue; }
                if (ggml_backend_dev_type(ggml_backend_get_device(sched->backends[sj->backend_id])) != GGML_BACKEND_DEVICE_TYPE_GPU) { continue; }   // the stamp is a GPU stream function
                const struct ggml_tensor * n0 = sj->head;
                struct ggml_sched_card_stamp & c = g_card_buf[cs_set][n];
                c.backend_id = sj->backend_id;
                // (a stream pass: the layer's chain on a card that is not the router's starts a split of its own at its first MUL_MAT_ID, behind the copy of the
                // hidden state: counted as dense, GLM 3.0's helper read 1247 us per token of dense where it computes 690, and its token share fell to a third)
                c.moe = ggml_sched_split_moe_nodes(sj->graph.nodes, sj->graph.n_nodes, cs_pass, n0->name) ? 1 : 0;
                c.xin = 0; c.upin = 0;
                c.nn = sj->graph.n_nodes;
                snprintf(c.nf, sizeof c.nf, "%s", ggml_op_name(n0->op)); snprintf(c.nl, sizeof c.nl, "%s", ggml_op_name(sj->graph.nodes[sj->graph.n_nodes - 1]->op)); c.ni[0] = 0;
                { size_t l = strlen(c.nf); snprintf(c.nf + l, sizeof c.nf - l, " %s", n0->name); }
                { const struct ggml_tensor * t = sj->graph.nodes[sj->graph.n_nodes - 1]; size_t l = strlen(c.nl); snprintf(c.nl + l, sizeof c.nl - l, " %s", t->name); }
                // GGML_SCHED_PASS_TRACE_OPS=1: every op of the split, as the name of the tensor it computes (cut to what fits), printed under its timeline line
                c.ops[0] = 0;
                if (getenv("GGML_SCHED_PASS_TRACE_OPS")) {
                    size_t l = 0;
                    for (int k = 0; k < sj->graph.n_nodes && l + 24 < sizeof c.ops; k++) {
                        const struct ggml_tensor * t = sj->graph.nodes[k];
                        const char * nm = t->name[0] ? t->name : ggml_op_name(t->op);
                        l += snprintf(c.ops + l, sizeof c.ops - l, "%.*s ", 22, nm);
                    }
                }
                c.t0 = 0; c.tw = 0; c.t1 = 0; c.ut0 = 0; c.ut1 = 0; c.up_host_us = 0; c.th = 0;
                cs_idx[j] = n++;
            }
            for (int b = 0; b < sched->n_backends; b++) { g_card_be[cs_set][b] = sched->backends[b]; }
            g_card_n[cs_set] = n;
            g_up_n[cs_set]   = 0;
            g_card_live = n > 0 ? cs_set : -1;
            if (n == 0) { cs_set = -1; }
        }
    }
    // a marked pass of the pipeline (ggml_sched_pipe_pass): each card's first and last split get a stamp
    struct ggml_sched_pipe_pass * pipe_rec = NULL;
    int pipe_first[GGML_SCHED_CARD_MAX_BE], pipe_last[GGML_SCHED_CARD_MAX_BE];
    if (g_pipe_mark.n_tokens > 0 && g_stamp_fn != NULL && !sched->callback_eval && sched->n_backends <= GGML_SCHED_CARD_MAX_BE) {
        const int64_t id = g_pipe_n.load(std::memory_order_relaxed);
        pipe_rec = &g_pipe_ring[id % GGML_SCHED_PIPE_PASSES];
        *pipe_rec = {};
        pipe_rec->id = id; pipe_rec->n_tokens = g_pipe_mark.n_tokens; pipe_rec->cells = g_pipe_mark.cells; pipe_rec->first = g_pipe_mark.first;
        for (int j = 0; j < sched->n_splits; j++) {
            const int b = splits[j].backend_id;
            if (splits[j].graph.n_nodes == 0 || ggml_backend_dev_type(ggml_backend_get_device(sched->backends[b])) != GGML_BACKEND_DEVICE_TYPE_GPU) { continue; }
            int k = 0;
            while (k < pipe_rec->n_be && pipe_rec->be[k] != sched->backends[b]) { k++; }
            if (k == pipe_rec->n_be) { pipe_rec->be[pipe_rec->n_be++] = sched->backends[b]; pipe_first[k] = j; }
            pipe_last[k] = j;
        }
        g_pipe_n.store(id + 1, std::memory_order_release);
    }
    g_pipe_mark.n_tokens = 0;
    if (pf_on) {
        fire_ahead(-1);   // after the card stamps are set up: the first staging uploads are measured too
    }

    // GGML_SCHED_COPY_AHEAD=0 turns off. Inputs (not weights) of split i+1 that come from other cards are copied BEFORE split i is launched, when split i+1 is on
    // another GPU and does not consume anything split i computes. A cross-card copy waits for an event recorded on the SOURCE card at the moment of the copy, i.e.
    // behind everything queued there by then: the two expert chains of the multi-GPU prompt split (both fed by the same hidden state and id masks from the
    // attention part) were serialised by it, whichever went first (nsys, GLM 8k: the second chain started when the first ended, plus the hop). Copied before the
    // first chain is launched, the event sits right after the attention part and both chains start together.
    static const bool copy_ahead = !(getenv("GGML_SCHED_COPY_AHEAD") && atoi(getenv("GGML_SCHED_COPY_AHEAD")) == 0);
    std::vector<char> ahead_done(sched->n_splits, 0);
    std::vector<char> ahead_w_done(sched->n_splits, 0);   // the same for the host-weight inputs (expert copy callback), see below
    // fork: the bell thread's wait is deferred to the next split that needs it (one with bells: the thread serves one split at a time; one on the CPU: it may
    // use the host) or to the graph's end. With the wait right after the launch, the scheduler thread read no streamed dense weight while the bell of the
    // layer before was served: the 8 GB laptop Ergo decode 12.2 s a token = 6.6 s of dense reads + the bells, one after the other. GGML_SCHED_BELL_DEFER=0: the old wait.
    // Off by default: the 8 GB laptop r1zd Ergo decode 13.1 s a token with it against 11.7-12.0 without (bell 64 against 56 ms a layer): the dense reads and the bell's
    // reads then share the drive, both slow down, and the scheduler still waits on the card at the read ring. GGML_SCHED_BELL_DEFER=1 turns it on.
    // Measured per machine, live: the 8 GB laptop Ergo decode 13.1 s a token with it against 11.7-12.0 without (its drive shared by the two read streams); the two-card machine may differ
    // (its drive is faster). So the decode graphs (bells, 300+ splits) try both, in turns, and keep the faster: after 2 graphs to settle, 6 of each alternating,
    // then the pick for 512 graphs and a new probe (the hit rate and the drive change). GGML_SCHED_BELL_DEFER=0/1 fixes it.
    static const int bell_defer_env = getenv("GGML_SCHED_BELL_DEFER") ? atoi(getenv("GGML_SCHED_BELL_DEFER")) : 0;   // the live probe (-1) only on request until a machine shows deferred winning
    static struct { int64_t sum[2] = {0, 0}; int cnt[2] = {0, 0}; int skip = 2; int pick = -1; int left = 0; } dt;
    const bool big = sched->n_splits >= 300;
    bool bell_defer = bell_defer_env > 0;
    int dt_arm = -1;
    if (bell_defer_env < 0 && big) {
        if (dt.pick >= 0 && dt.left > 0) { bell_defer = dt.pick == 1; dt.left--; }
        else {
            if (dt.pick >= 0) { dt = {}; dt.skip = 0; }   // a new probe
            dt_arm = dt.skip > 0 ? 0 : ((dt.cnt[0] + dt.cnt[1]) & 1);
            bell_defer = dt_arm == 1;
        }
    }
    const int64_t tg0 = ggml_time_us();
    bool graph_bells = false;   // a split of this graph had bells (the defer probe counts only such graphs)
    struct graph_time_t {
        int64_t t0; int n; int arm; bool * bells; decltype(dt) * d;
        ~graph_time_t() {
            static int64_t s_wall = 0, s_l = 0, s_b = 0, s_n = 0;
            if (n < 300) { return; }
            const int64_t wall = ggml_time_us() - t0;
            if (arm >= 0 && *bells) {   // the defer probe (above): only graphs that served bells count
                if (d->skip > 0) { d->skip--; }
                else {
                    d->sum[arm] += wall; d->cnt[arm]++;
                    if (d->cnt[0] >= 6 && d->cnt[1] >= 6) {
                        const double m0 = d->sum[0] / 1e3 / d->cnt[0], m1 = d->sum[1] / 1e3 / d->cnt[1];
                        d->pick = m1 < m0 ? 1 : 0; d->left = 512;
                        GGML_LOG_WARN("DECISION bell_defer: %s (graphs of %d splits: waits right after the launch %.1f ms, deferred %.1f ms, 6 each)\n",
                                d->pick ? "deferred" : "after the launch", n, m0, m1);
                    }
                }
            }
            s_wall += wall; s_l += g_sched_tl_fork; s_b += g_sched_tb_fork; s_n++;
            if (s_n == 8) {
                GGML_LOG_WARN("sched time: %lld graphs of %d splits, %.1f ms a graph on the scheduler thread: launches %.1f, waits for the bell thread %.1f, the rest (input copies, weight reads) %.1f\n",
                        (long long) s_n, n, s_wall/1e3/s_n, s_l/1e3/s_n, s_b/1e3/s_n, (s_wall - s_l - s_b)/1e3/s_n);
                s_wall = s_l = s_b = s_n = 0;
            }
            g_sched_tl_fork = g_sched_tb_fork = 0;
        }
    } graph_time{ tg0, sched->n_splits, dt_arm, &graph_bells, &dt };
    struct bell_pending_t {
        bool on = false;
        void wait() { if (on) { ggml_backend_split_steps_fork(nullptr, nullptr, 16, GGML_STATUS_SUCCESS); on = false; } }
        ~bell_pending_t() { wait(); }   // every way out of the loop, the failed launches' returns included
    } bell_pending;
    // fork: the pipeline (n_copies > 1): every card's user inputs are queued on its stream before any split, so on a later card they run behind that card's
    // previous graph, not behind its wait for this graph's activations from the card before. The next graph's input writes wait for these uploads
    // (ggml_backend_sched_inputs_settle_fork); queued at the split they waited for the first card to finish this graph, and the host fed that card nothing
    // meanwhile: Qwen4 16k two cards, passes of 4096, ~190 ms a pass with the first card idle (CUPTI)
    if (sched->n_copies > 1) {
        std::vector<ggml_backend_t> d2h_up;
        for (int j = 0; j < sched->n_splits; j++) {
            struct ggml_backend_sched_split * sp = &splits[j];
            if (ggml_backend_dev_type(ggml_backend_get_device(sched->backends[sp->backend_id])) != GGML_BACKEND_DEVICE_TYPE_GPU) { continue; }
            for (int i = 0; i < sp->n_inputs; i++) {
                struct ggml_tensor * in = sp->inputs[i];
                if (ggml_backend_sched_is_user_input(in) && sched->hv_tensor_used[hash_id(in)]) { ggml_backend_sched_copy_input(sched, sp, in, d2h_up); }
            }
        }
        ggml_backend_sched_in_record(sched);   // the event behind these uploads (bug-log 29)
    }
    // fork: what crosses beside the kernels. A graph that ends early leaves what nobody asked for: forgotten on every way out, the next graph's tensors may lie at the same addresses
    struct crossed_t {
        bool on = false;
        ~crossed_t() { if (on) { g_xcopy_ahead(NULL, NULL, NULL, NULL); } }
    } crossed;
    const struct sched_crossings cross = ggml_backend_sched_crossings(sched);
    for (int split_id = 0; split_id < sched->n_splits; split_id++) {
        struct ggml_backend_sched_split * split = &splits[split_id];
        int split_backend_id = split->backend_id;
        ggml_backend_t split_backend = sched->backends[split_backend_id];
        for (size_t j = 0; split_id > 0 && !cross.send.empty() && j < cross.send[split_id - 1].size(); j++) {
            const struct sched_crossing & c = cross.send[split_id - 1][j];
            ggml_backend_t from = sched->backends[c.from];
            if (sched->hv_tensor_used[hash_id(c.t)] && g_xcopy_ahead(from, sched->backends[c.to], c.t, NULL)) {
                crossed.on = true;
                GGML_OC(join(ggml_oc_out(from), from));
                ggml_oc_tensor(ggml_oc_out(from), c.t, 0, ggml_nbytes(c.t), false, c.t->name);
                GGML_OC(record((const char *) c.t + 1, ggml_oc_out(from)));
            }
        }
        if (bell_pending.on && (ggml_sched_split_has_bell(&split->graph) || ggml_backend_dev_type(ggml_backend_get_device(split_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU)) {
            bell_pending.wait();
        }
        pft_cur = split_id;
        char nvtx_name[200] = "";
        if (g_nvtx_on && split->graph.n_nodes > 0) { snprintf(nvtx_name, sizeof nvtx_name, "SPLIT %d %s %s %s", split_id, ggml_backend_name(split_backend), ggml_op_name(split->head->op), split->head->name); }
        nvtx_scope nvtx_split(nvtx_name);
        static const bool pf_trace_all = getenv("GGML_PF_TRACE") && atoi(getenv("GGML_PF_TRACE")) == 2;
        if (pf_trace_all && sched->n_splits >= 40 && split->graph.n_nodes > 0) {   // GGML_PF_TRACE=2: every split launch, to find the splits that take the host long
            const ggml_tensor * n0 = split->head;
            GGML_LOG_WARN("launch-trace: split %d/%d card %s nodes %d first %s %s inputs %d at %lld us abs %lld\n", split_id, sched->n_splits, ggml_backend_name(split_backend), split->graph.n_nodes,
                    ggml_op_name(n0->op), n0->name, split->n_inputs, (long long) (ggml_time_us() - pft_t0), (long long) ggml_time_us());
        }
        if (pf_trace && sched->n_splits > 300 && split->graph.n_nodes > 0 && split->head->op == GGML_OP_MUL_MAT_ID) {
            GGML_LOG_WARN("pf-trace: launch split %d card %s MUL_MAT_ID at %lld us (staged %s)\n", split_id, ggml_backend_name(split_backend), (long long) (ggml_time_us() - pft_t0),
                    (pf_on && lookahead[split_id].slot != -1) ? "yes" : "no");
        }
        const int64_t p_t0 = prof ? ggml_time_us() : 0;
        const int64_t tr_t0 = tracing ? ggml_time_us() : 0;
        const prefetch_pending * pf = (pf_on && lookahead[split_id].slot != -1) ? &lookahead[split_id] : NULL;
        const bool    p_is_cpu = prof && ggml_backend_dev_type(ggml_backend_get_device(split_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU;
        ggml_backend_sched_first_wait(sched, split_backend_id);   // the card's first split of this graph: before its event is recorded again

        // ensure the previous split's async work has completed before we start
        // this split, the allocator may have reused buffer regions across splits.
        // The regions this split can overwrite are those of its own backend's compute buffer (sched->bufts[split_backend_id]), where the
        // allocator may have reused memory the previous split's asynchronous copies are still reading. If no input of the previous split lives in
        // a buffer of that type, nothing it reads can be overwritten here: no barrier. (The #29943 merge took the unconditional barrier, which made
        // every CPU split after a GPU split wait for the GPU: +6.6 ms per GLM decode graph, OLMoE -16% on the RTX 4060 laptop.)
        const auto prev_reads_buffer_of_split_backend = [&]() {
            const struct ggml_backend_sched_split * prev = &splits[split_id - 1];
            // fork: a copy between two GPUs reads its source on the SOURCE card's own stream (CUDA: the read half of the staged copy, or the peer copy, both queued
            // on the source stream; g_xcopy_dst_ordered says so), so this split's kernels on that card are queued behind the read and cannot overwrite the tensor
            // before it has been read: no barrier for such inputs. With the dense split (token ranges on two cards, splits alternating between them) the barrier
            // held the scheduler thread 42.8 s over 746 calls in two GLM-5.3-Flash 8k passes (pf-stats site 5) and made the cards run one after the other.
            const bool ordered = g_xcopy_dst_ordered != NULL && g_xcopy_dst_ordered(sched->backends[split_backend_id], sched->backends[prev->backend_id]);
            for (int j = 0; j < prev->n_inputs; j++) {
                const struct ggml_tensor * in = prev->inputs[j];
                ggml_backend_buffer_t buf = in->view_src ? in->view_src->buffer : in->buffer;
                if (!buf || ggml_backend_buffer_get_type(buf) == sched->bufts[split_backend_id]) {
                    if (buf && ordered) {
                        // GGML_SCHED_XORDER_CHECK=1: does the shortcut ever skip a barrier that matters? A barrier matters when a node of THIS split writes into the
                        // region that the previous split's copy reads (the allocator reused it). Counted and the first few named; no effect on the schedule.
                        static const bool chk = [] { const char * e = getenv("GGML_SCHED_XORDER_CHECK"); return e && atoi(e) != 0; }();
                        if (chk) {
                            static std::atomic<int> n_skipped{0}, n_overlap{0};
                            const uint8_t * a0 = (const uint8_t *) in->data, * a1 = a0 + ggml_nbytes(in);
                            n_skipped++;
                            for (int k = 0; k < split->graph.n_nodes; k++) {
                                const struct ggml_tensor * w = split->graph.nodes[k];
                                const uint8_t * b0 = (const uint8_t *) w->data, * b1 = b0 + ggml_nbytes(w);
                                if (w->data && a0 && a0 < b1 && b0 < a1 && w->buffer == in->buffer) {
                                    if (n_overlap++ < 8) {
                                        GGML_LOG_WARN("sched-check: split %d node %s (%s) overwrites the region of %s that split %d's copy reads (%d of %d skipped barriers overlap)\n",
                                            split_id, w->name, ggml_op_name(w->op), in->name, split_id - 1, n_overlap.load(), n_skipped.load());
                                    }
                                    break;
                                }
                            }
                            if (n_skipped % 2000 == 0) {
                                GGML_LOG_WARN("sched-check: %d skipped barriers, %d with an overlapping write\n", n_skipped.load(), n_overlap.load());
                            }
                        }
                        continue;
                    }
                    return true;
                }
            }
            return false;
        };
        if (split->n_inputs == 0 && prev_backend_id >= 0 && prev_backend_id != split_backend_id && prev_reads_buffer_of_split_backend()) {
            if (sched->events[prev_backend_id][sched->cur_copy] != NULL) {
                SYNC_TIMED(5, ggml_backend_event_synchronize(sched->events[prev_backend_id][sched->cur_copy]));
            } else {
                SYNC_TIMED(5, ggml_backend_synchronize(sched->backends[prev_backend_id]));
            }
        }

        // fork: an upload queued from the CPU's graph memory (h2d_pending) must have read its source before this CPU split writes there. The split's own input
        // copies from that card are queued behind the upload on the card's stream; a copy from another card is not, so the card is drained first then.
        const bool h2d_wait = sched->h2d_pending != 0 && ggml_backend_dev_type(ggml_backend_get_device(split_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU;
        for (int b = 0; h2d_wait && b < sched->n_backends; b++) {
            if (!(sched->h2d_pending >> b & 1)) { continue; }
            for (int i = 0; i < split->n_inputs; i++) {
                const int ib = tensor_backend_id(split->inputs[i]);
                if (ib >= 0 && ib != b && ib != split_backend_id) { SYNC_TIMED(5, ggml_backend_sched_h2d_done(sched, b)); break; }
            }
        }

        const int64_t p_tb = prof ? ggml_time_us() : 0;
        const int64_t tr_tb = tracing ? ggml_time_us() : 0;
        if (prof) {
            (p_is_cpu ? pb_cpu : pb_gpu) += p_tb - p_t0;
        }

        for (size_t j = 0; sched->land_placed && !cross.land.empty() && j < cross.land[split_id].size(); j++) {
            const struct sched_crossing & c = cross.land[split_id][j];
            struct ggml_tensor * cpy = tensor_copy(c.t, c.to, sched->cur_copy);
            if (sched->hv_tensor_used[hash_id(c.t)] && g_xcopy_ahead(sched->backends[c.from], split_backend, c.t, cpy)) {
                GGML_OC(join(ggml_oc_in(split_backend), split_backend));
                GGML_OC(wait(ggml_oc_in(split_backend), (const char *) c.t + 1));
                ggml_oc_tensor(ggml_oc_in(split_backend), cpy, 0, ggml_nbytes(cpy), true, cpy->name);
                GGML_OC(record((const char *) c.t + 2, ggml_oc_in(split_backend)));
            }
        }

        // copy the input tensors to the split backend
        // the weights in host memory are copied last, so that the copy callback can read the other inputs of the split
        // (--moe pass-stats: their uploads are measured against this split's card stamp entry, see ggml_sched_up_stamp)
        g_cs_cur_set   = cs_set >= 0 && ggml_backend_sched_pass_detail() ? cs_set : -1;
        g_cs_cur_entry = g_cs_cur_set >= 0 ? cs_idx[split_id] : -1;
        std::vector<ggml_backend_t> d2h_pending;
        NVTX_PUSH("COPY inputs (not weights)");
        for (int input_id = 0; input_id < split->n_inputs && !ahead_done[split_id]; input_id++) {
            if (pf && split->inputs[input_id] == pf->input) {
                continue;   // staged by the prefetch
            }
            if (!ggml_backend_sched_is_host_weight(split->inputs[input_id]) && sched->hv_tensor_used[hash_id(split->inputs[input_id])]) {
                ggml_backend_sched_copy_input(sched, split, split->inputs[input_id], d2h_pending);
            }
        }
        NVTX_POP();
        for (dense_run & d : dense_runs) {
            if (d.r.x[split_id] > 0.0 && d.R->dev == split_backend->device) { ggml_backend_event_record(d.R->rows, split_backend); }   // weights that go behind these rows wait for it (fire_ahead)
        }
        dense_clock::mark * clk = dense_clk[split_backend_id] ? &dense_clk[split_backend_id]->at[split_id] : NULL;   // this split is timed
        bool clk_from = false;   // its wait for a weight has begun
        NVTX_PUSH("COPY weights (expert copy callback)");
        for (int input_id = 0; input_id < split->n_inputs && !ahead_w_done[split_id]; input_id++) {
            if (pf && split->inputs[input_id] == pf->input) {
                continue;
            }
            if (ggml_backend_sched_is_host_weight(split->inputs[input_id]) && sched->hv_tensor_used[hash_id(split->inputs[input_id])]) {
                const bool timed = clk && ggml_nbytes(split->inputs[input_id]) > ((size_t) 1 << 20);
                if (timed && !clk_from) { g_stamp_fn(split_backend, &clk->from); clk_from = true; }
                ggml_backend_sched_copy_input(sched, split, split->inputs[input_id], d2h_pending);
                if (timed) { g_stamp_fn(split_backend, &clk->to); }
            }
        }
        NVTX_POP();
        for (ggml_backend_t b : d2h_pending) {
            SYNC_TIMED(4, ggml_backend_synchronize(b));
        }
        ggml_backend_sched_in_record(sched);   // fork (bug-log 29): the event behind this split's user-input uploads
        if (h2d_wait) {   // the cards this split read nothing from; one it read from is idle here already
            for (int b = 0; b < sched->n_backends; b++) {
                if (sched->h2d_pending >> b & 1) { SYNC_TIMED(5, ggml_backend_sched_h2d_done(sched, b)); }
            }
            sched->h2d_pending = 0;
        }
        if (copy_ahead && !sched->callback_eval && split_id + 1 < sched->n_splits && ggml_backend_dev_type(ggml_backend_get_device(split_backend)) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            struct ggml_backend_sched_split * nx = &splits[split_id + 1];
            ggml_backend_t nx_backend = sched->backends[nx->backend_id];
            if (nx->backend_id != split_backend_id && !ahead_done[split_id + 1] &&
                    ggml_backend_dev_type(ggml_backend_get_device(nx_backend)) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                // Does the next split read something this split computes? An input can be a VIEW of such a tensor (a slice of this split's K handed to the next
                // split's cache write, a reshaped state): the view is another tensor, and its node can lie in the next split's own range, so the tensor it
                // looks into is checked too. Compared by the input alone, such a copy was issued before this split had run and the other card read what the
                // memory held before: Qwen3.8-Flash-Next with the dense split, perplexity 32.9 where one card gives 1.125 (1.126 with this check, and with
                // GGML_SCHED_COPY_AHEAD=0).
                bool dep = false;
                for (int i = 0; i < nx->n_inputs && !dep; i++) {
                    const struct ggml_tensor * in  = nx->inputs[i];
                    const struct ggml_tensor * src = in->view_src;
                    for (int j = 0; j < split->graph.n_nodes; j++) {
                        const struct ggml_tensor * nd = split->graph.nodes[j];
                        if (nd == in || (src != NULL && (nd == src || nd->view_src == src))) { dep = true; break; }
                    }
                }
                if (!dep) {
                    ggml_backend_sched_first_wait(sched, nx->backend_id);   // its card's first split of this graph: the copies below may go into its copy index
                    g_cs_cur_entry = g_cs_cur_set >= 0 ? cs_idx[split_id + 1] : -1;   // these copies feed the next split
                    std::vector<ggml_backend_t> nx_d2h;
                    for (int i = 0; i < nx->n_inputs; i++) {
                        if (!ggml_backend_sched_is_host_weight(nx->inputs[i]) && sched->hv_tensor_used[hash_id(nx->inputs[i])]) {
                            ggml_backend_sched_copy_input(sched, nx, nx->inputs[i], nx_d2h);
                        }
                    }
                    for (ggml_backend_t b2 : nx_d2h) { SYNC_TIMED(6, ggml_backend_synchronize(b2)); }
                    ahead_done[split_id + 1] = 1;
                    // The host-weight inputs of the next split (the experts: the copy callback reads the split's ids, which are copied above, and queues the copies of the
                    // experts it uses on THAT card's stream) are issued now too, before this split is launched. Left to the next split's own turn, the two cards' expert
                    // copies of a layer were issued one after the other (nsys, GLM 8k, split: the x4's copy ended and only then its compute began, 60-110 ms after the x16's
                    // upload started). A split staged by the prefetch ring keeps that path. GGML_SCHED_COPY_AHEAD_W=0 turns this part off.
                    static const bool ahead_w = !(getenv("GGML_SCHED_COPY_AHEAD_W") && atoi(getenv("GGML_SCHED_COPY_AHEAD_W")) == 0);
                    if (ahead_w && !(pf_on && lookahead[split_id + 1].slot != -1)) {
                        for (int i = 0; i < nx->n_inputs; i++) {
                            if (ggml_backend_sched_is_host_weight(nx->inputs[i]) && sched->hv_tensor_used[hash_id(nx->inputs[i])]) {
                                ggml_backend_sched_copy_input(sched, nx, nx->inputs[i], nx_d2h);
                            }
                        }
                        for (ggml_backend_t b2 : nx_d2h) { SYNC_TIMED(6, ggml_backend_synchronize(b2)); }
                        ahead_w_done[split_id + 1] = 1;
                    }
                    g_cs_cur_entry = g_cs_cur_set >= 0 ? cs_idx[split_id] : -1;
                    ggml_backend_sched_in_record(sched);   // fork (bug-log 29): the next split's user-input uploads issued ahead
                }
            }
        }
        {
            // t_out: this card's half of a copy between GPUs was just queued right behind its expert chain: its partial sum leaves for the layer's owner
            const uint32_t xsrc = sched->xcopy_src;
            sched->xcopy_src = 0;
            for (int b = 0; b < sched->n_backends && ch_set >= 0; b++) {
                if ((xsrc >> b & 1) && ch_tail[b] >= 0 && !ch_out[ch_tail[b]]) {
                    g_stamp_fn(sched->backends[b], &g_chain_buf[ch_set][ch_tail[b]].t_out);
                    ch_out[ch_tail[b]] = 1;
                }
            }
        }
        if (pf_on && !pf_release_split) {
            pft_issued = std::max(pft_issued, split_id + ((split_id + 1 < sched->n_splits && ahead_done[split_id + 1]) ? 1 : 0));
            const uint32_t touched = sched->xcopy_touched;
            sched->xcopy_touched = 0;
            for (int b = 0; b < sched->n_backends; b++) {
                // Released behind the LAST copy of a run INTO this card: the adds of several helpers' partial sums follow each other on the owner, each its own
                // split with one incoming copy. A hand-off of the next layer is no such run (this card's dense part or idle time lies in between): the release
                // must not wait for it, or the uploads would start with the next expert phase instead of under the dense part.
                const int nj = pft_issued + 1;
                const bool run_on = nj < sched->n_splits && splits[nj].backend_id == b && xnext[b][nj] == nj;
                if ((touched >> b & 1) && !pf_pend[b].empty() && !run_on) { release_slots(b); }
            }
        }
        if (tracing) { SYNC_TIMED(7, ggml_backend_synchronize(split_backend)); }   // the copies have arrived
        const int64_t p_t1 = prof ? ggml_time_us() : 0;
        const int64_t tr_tc = tracing ? ggml_time_us() : 0;

        ggml_backend_split_steps_fork(split_backend, &split->graph, 1, GGML_STATUS_SUCCESS);
        ch_tail[split_backend_id] = -1;
        if (ch_set >= 0 && ch_first[split_id] >= 0) {
            g_stamp_fn(split_backend, &g_chain_buf[ch_set][ch_first[split_id]].t_start);
        }
        for (int k = 0; pipe_rec != NULL && k < pipe_rec->n_be; k++) { if (pipe_first[k] == split_id) { g_stamp_fn(split_backend, &pipe_rec->t0[k]); } }
        if (cs_set >= 0 && cs_idx[split_id] >= 0) {
            // what the gap in front of this split waits for (see ggml_sched_card_stat): another GPU's result, or a host weight uploaded on this stream
            struct ggml_sched_card_stamp & cst = g_card_buf[cs_set][cs_idx[split_id]];
            for (int i = 0; i < split->n_inputs && ggml_backend_sched_pass_detail(); i++) {
                ggml_tensor * in = split->inputs[i];
                if (ggml_backend_sched_is_user_input(in)) { continue; }
                if (ggml_backend_sched_is_host_weight(in)) { cst.upin |= !(pf && in == pf->input); continue; }
                const int ib = tensor_backend_id(in);
                if (ib >= 0 && ib != split_backend_id &&
                        ggml_backend_dev_type(ggml_backend_get_device(sched->backends[ib])) == GGML_BACKEND_DEVICE_TYPE_GPU) { if (!cst.xin) { snprintf(cst.ni, sizeof cst.ni, "%s", in->name); } cst.xin = 1; }
            }
            cst.th = ggml_time_us();
            g_stamp_fn(split_backend, &cst.t0);
        }
        if (pf && pf->partial) {
            // fork (GGML_PRED_K): the experts the layer's real ids use and the slot lacks (not predicted, not on the card) are uploaded now, behind the predicted
            // ones on the ring's stream; the ready event is recorded again behind them. The ids are read once per layer (gate, up and down share them).
            prefetch_pending & q = lookahead[split_id];
            const ggml_tensor * ids = split->head->src[2];
            const int64_t n_exp = q.input->ne[2];
            const int64_t t_late0 = ggml_time_us();
            pfs_ntok = std::max<int64_t>(pfs_ntok, ids->ne[1]);
            if (late_layer != q.layer || late_ids != ids) {
                late_hid.resize(ggml_nbytes(ids) / sizeof(int32_t));
                ggml_backend_tensor_get_async(split_backend, (ggml_tensor *) ids, late_hid.data(), 0, ggml_nbytes(ids));
                ggml_backend_synchronize(split_backend);   // the router has run
                late_used.assign((size_t) n_exp, 0);
                for (int64_t i1 = 0; i1 < ids->ne[1]; ++i1) {
                    for (int64_t i0 = 0; i0 < ids->ne[0]; ++i0) {
                        const int32_t id = late_hid[(i1*ids->nb[1] + i0*ids->nb[0]) / sizeof(int32_t)];
                        if (id >= 0 && id < n_exp) { late_used[id] = 1; }
                    }
                }
                late_layer = q.layer; late_ids = ids;
                // GGML_PRED_DUMP=file (study): the true picks of every layer of the pass, appended as layer, ids per token, tokens, then the ids
                static const char * pred_dump = getenv("GGML_PRED_DUMP");
                if (pred_dump) {
                    FILE * fp = fopen(pred_dump, "ab");
                    if (fp) {
                        const int32_t h[3] = { (int32_t) q.layer, (int32_t) ids->ne[0], (int32_t) ids->ne[1] };
                        fwrite(h, sizeof(int32_t), 3, fp);
                        fwrite(late_hid.data(), sizeof(int32_t), late_hid.size(), fp);
                        fclose(fp);
                    }
                }
            }
            const size_t esz = q.input->nb[2];
            const size_t ipad = ggml_backend_sched_expert_pad(sched, split_backend_id, q.input);
            int n_late = 0;
            const double late_b = pf_fill(q, split_backend_id, late_used, &n_late);
            pfs_late_b += late_b;
            pf_issued(q.ring, late_b, ggml_backend_sched_pf_rate(sched->backends[split_backend_id]->device));
            if (n_late > 0) { pfs_late_t++; }
            pfs_late_us += ggml_time_us() - t_late0;
            // GGML_PRED_VERIFY=1 (test): every expert the real ids use, read back from the slot with the padding behind it, against the host's bytes
            static const bool pred_verify = getenv("GGML_PRED_VERIFY") != NULL;
            if (pred_verify) {
                ggml_backend_synchronize(sched->prefetch_ring[q.ring].backend);
                std::vector<uint8_t> back(esz + ipad);
                for (int64_t id = q.lo; id < q.hi; ++id) {
                    if (!late_used[id]) { continue; }
                    const size_t n = esz + (id + 1 < q.input->ne[2] ? ipad : 0);
                    ggml_backend_tensor_get(q.input_cpy, back.data(), (size_t) id*esz, n);
                    pfs_vn += 1;
                    if (memcmp(back.data(), (const uint8_t *) q.input->data + (size_t) id*esz, esz) != 0) {
                        if (pfs_vbad++ < 8) { GGML_LOG_WARN("pred-verify: %s expert %lld of layer %d differs from the host, filled %d\n", q.input->name, (long long) id, q.layer, (int) q.filled[(size_t) (id - q.lo)]); }
                    } else if (n > esz && memcmp(back.data() + esz, (const uint8_t *) q.input->data + (size_t) (id + 1)*esz, ipad) != 0) {
                        pfs_vpad += 1;
                    }
                }
            }
            pfs_late += n_late;
            for (int64_t id = q.lo; id < q.hi; ++id) { pfs_used += late_used[id]; }
        }
        if (pf) {
            // the staged tensor is uploaded when the second stream's event has fired; the compute stream waits for it on the device, not the host
            if (clk && !clk_from) { g_stamp_fn(split_backend, &clk->from); }
            ggml_backend_event_wait(split_backend, sched->prefetch_ring[pf->ring].ready[pf->slot]);
            if (clk) { g_stamp_fn(split_backend, &clk->to); }
            if (cs_set >= 0 && cs_idx[split_id] >= 0 && ggml_backend_sched_pass_detail()) { g_stamp_fn(split_backend, &g_card_buf[cs_set][cs_idx[split_id]].tw); }   // the wait for the upload ends here
            // GGML_PF_VERIFY=1 (debug, slow): both streams are drained and the staged range is read back and compared with the host tensor, before the split
            // runs (did the upload arrive whole, did anything write into the slot since) and again after it. The first difference is reported: split, card,
            // tensor, range, slot, the expert and the byte in it, and the slot's place in its buffer.
            static const bool pf_verify = getenv("GGML_PF_VERIFY") != NULL;
            if (pf_verify) {
                ggml_backend_sched_pf_verify(sched, split_id, pf->ring, pf->slot, pf->input, pf->input_cpy, pf->lo, pf->hi, "before");
            }
            // let the expert cache see (count) the experts of this batch and keep some of them, device to device from the staged copy
            // (queued after the wait, on the compute stream); every expert is staged, the callbacks decide which ones are worth a block
            ggml_backend_dev_t pdev = ggml_backend_get_device(split_backend);
            // The expert cache's preheat from the prompt (usage counts and the adoption copies of the staged experts) is optional and costs host time per expert and tensor and a
            // device-to-device copy of every adopted expert (GLM 8k: 24 GB of D2D copies in a pass). It is OFF here for now; GGML_PF_COUNT=1 turns it back on (measured: +11.4 decode
            // hit points on GLM 12k with all slots adopting).
            static const bool pf_count = getenv("GGML_PF_COUNT") && atoi(getenv("GGML_PF_COUNT")) == 1;
            const int64_t n_exp = pf_count ? pf->hi : pf->lo;   // the staged range; nothing when the preheat is off
            const size_t  exp_sz = pf->input->nb[2];
            for (int64_t id = pf->lo; id < n_exp; ++id) {
                const void * dd = NULL; ggml_backend_buffer_t db = NULL;
                (void) ggml_backend_moe_src(pf->input, (int32_t) id, pdev, &dd, &db);   // counts the use; the staged copy already has the expert
                void * dst_data = NULL; ggml_backend_buffer_t dst_buf = NULL;
                if (ggml_backend_moe_fill(pf->input, (int32_t) id, pdev, &dst_data, &dst_buf)) {
                    ggml_tensor s = {}, d = {};
                    s.type = GGML_TYPE_I8; s.buffer = pf->slot_buf; s.data = (uint8_t *) pf->input_cpy->data + (size_t) id*exp_sz;
                    s.ne[0] = (int64_t) exp_sz; s.ne[1] = s.ne[2] = s.ne[3] = 1; s.nb[0] = 1; s.nb[1] = s.nb[2] = s.nb[3] = exp_sz;
                    d = s; d.buffer = dst_buf; d.data = dst_data;
                    ggml_backend_tensor_copy_async(split_backend, split_backend, &s, &d);
                }
            }
        }
        if (g_split_hook_fork) { g_split_hook_fork(split_backend, &split->graph, split_id, sched->n_splits, split->graph.uid); }
        // the stream into the cache's blocks: the hook queued the wait for this layer's experts on the compute stream (an event), so the wait for the upload ends here.
        // Always stamped (not only with the pass statistics): the prompt planner's compute per token is the cards' kernel share, which without this stamp counts the
        // waits for the uploads as kernel time (llama_dsplit_kernel_share_fork)
        if (cs_set >= 0 && cs_idx[split_id] >= 0 && split->graph.n_nodes > 0 && ggml_sched_cs_split(split->head)) {
            g_stamp_fn(split_backend, &g_card_buf[cs_set][cs_idx[split_id]].tw);
        }
        if (!sched->callback_eval) {
            static const int nan_mode = getenv("GGML_SCHED_NAN_CHECK") ? atoi(getenv("GGML_SCHED_NAN_CHECK")) : 0;
            static long nan_graph2 = 0;
            enum ggml_status ec = GGML_STATUS_SUCCESS;
            // GGML_SCHED_NAN_CHECK_ONLY=word: only the splits whose first node's name holds the word run node by node, the rest at full speed: an input that holds NaN by design
            // (Qwen Next's inp_mixed_embd under poison) cannot take the one report, and a pass that a NaN check of every node would take minutes for stays short
            static const char * const nan_only = getenv("GGML_SCHED_NAN_CHECK_ONLY");
            if (split_id == 0 && nan_mode == 2) { nan_graph2++; }
            // fork: the decode bell: this split's bells are served from here on, on the bell thread (before the launch, see ggml_sched_bell_thread)
            const bool bells = g_split_bell_cb && ggml_sched_split_has_bell(&split->graph);
            if (nan_mode == 2 && sched->n_splits >= ggml_sched_nan_min_splits() &&
                    (!nan_only || (split->graph.n_nodes > 0 && strstr(split->head->name, nan_only)))) {
                ggml_sched_trace_install();
                ggml_backend_split_steps_fork(split_backend, &split->graph, 2, GGML_STATUS_SUCCESS);
                for (int nj = 0; nj < split->graph.n_nodes && ec == GGML_STATUS_SUCCESS; nj++) {
                    ggml_sched_trace_note(sched, split_id, nj, nan_graph2);
                    struct ggml_cgraph gv = ggml_graph_view(&split->graph, nj, nj + 1);
                    ec = ggml_backend_graph_compute_async(split_backend, &gv);
                    ggml_backend_synchronize(split_backend);   // a fault of this node is reported here, while it is the node noted (the NaN check below stops draining after its first report)
                    ggml_backend_sched_nan_check_node(sched, split_id, nj, nan_graph2);
                    ggml_sched_node_dump(sched, split_id, nj, nan_graph2);
                }
                ec = ggml_backend_split_steps_fork(split_backend, &split->graph, 8, ec);
            } else {
                NVTX_PUSH("LAUNCH graph_compute_async"); ec = ggml_backend_split_steps_fork(split_backend, &split->graph, 2 | 4, GGML_STATUS_SUCCESS); NVTX_POP();
            }
            if (ec == GGML_STATUS_SUCCESS && g_sched_gpu_ran_fork == 0 && ggml_sched_split_writes_state_fork(&split->graph)) { g_sched_state_ran_fork++; }
            if (ec == GGML_STATUS_SUCCESS && ggml_backend_dev_type(ggml_backend_get_device(split_backend)) != GGML_BACKEND_DEVICE_TYPE_CPU) { g_sched_gpu_ran_fork++; }
            if (bells) {   // every bell of the split is served before the next split that may use the host (see bell_pending)
                graph_bells = true;
                bell_pending.on = true;
                if (!bell_defer || ec != GGML_STATUS_SUCCESS) { bell_pending.wait(); }
            }
            if (clk && ec == GGML_STATUS_SUCCESS) { g_stamp_fn(split_backend, &clk->end); }   // a failed pass stays without its end: nobody reads it
            if (cs_set >= 0 && cs_idx[split_id] >= 0) {
                if (ec == GGML_STATUS_SUCCESS) {
                    g_stamp_fn(split_backend, &g_card_buf[cs_set][cs_idx[split_id]].t1);
                } else {
                    std::lock_guard<std::mutex> lk(g_chain_mu);
                    if (g_card_live == cs_set) { g_card_live = -1; }   // a failed pass is never complete: drop it, or no later pass would be measured
                    cs_set = -1;
                }
            }
            if (pipe_rec != NULL && ec != GGML_STATUS_SUCCESS) { pipe_rec->n_be = 0; pipe_rec = NULL; }   // a failed pass: no measurement, and no later one waits for it
            for (int k = 0; pipe_rec != NULL && k < pipe_rec->n_be; k++) { if (pipe_last[k] == split_id) { g_stamp_fn(split_backend, &pipe_rec->t1[k]); } }
            if (ch_set >= 0 && ch_last[split_id] >= 0 && ec == GGML_STATUS_SUCCESS) {
                g_stamp_fn(split_backend, &g_chain_buf[ch_set][ch_last[split_id]].t_end);
                ch_tail[split_backend_id] = ch_last[split_id];
                ch_ended++;
            }
            if (pf && getenv("GGML_PF_VERIFY") != NULL) {
                ggml_backend_sched_pf_verify(sched, split_id, pf->ring, pf->slot, pf->input, pf->input_cpy, pf->lo, pf->hi, "after");
            }
            if (pf) {
                // the kernels have captured the slot address at launch: the staging copy may point back, the slot is free once this split is done; unless a
                // later split reads the same copy (see cpy_last): then both stay until that split has been launched
                if (pf->last_reader > split_id) {
                    held_by[pf->last_reader].push_back(split_id);
                    held_n[split_backend_id]++;
                } else {
                    pf_finish(split_id, split_id, split_backend_id);
                }
            }
            if (!held_by.empty()) {
                auto it = held_by.find(split_id);
                if (it != held_by.end()) {   // this split was the last reader of earlier staged copies
                    for (int j : it->second) { pf_finish(j, split_id, split_backend_id); held_n[split_backend_id]--; }
                    held_by.erase(it);
                }
            }
            if (pf && pf->layer >= 0 && pf->layer != pf_cur_l) {   // this layer's first staged matmul has been launched: the last layer's time
                const int64_t now = ggml_time_us();
                if (pf_cur_l >= 0) { pf_layer_us = (double) (now - pf_cur_t) / (double) std::max(1, pf->layer - pf_cur_l); }
                pf_cur_l = pf->layer;
                pf_cur_t = now;
            }
            if (!pred_in_split.empty() && !pred_in_split[split_id].empty()) {
                pred_queue(split_id);
                // a nearer ranking: the slots staged from a farther one take what this one adds, the nearest layer first, in this look's time (pred_in_split is sorted by lag)
                for (int code : pred_in_split[split_id]) {
                    const int lag = code >> 12, T = code & 4095;
                    bool first_of_layer = true;
                    for (int j = split_id + 1; j < sched->n_splits; j++) {
                        prefetch_pending & q = lookahead[j];
                        if (q.slot < 0 || !q.partial || q.look <= lag || q.layer != T) { continue; }
                        const double rt = ggml_backend_sched_pf_rate(sched->backends[splits[j].backend_id]->device);
                        if (first_of_layer) {
                            const double left = pf_time_left(q.ring, T - lag);
                            pred_cap[T] = left >= 0.0 && rt > 0.0 && pred_S[T] > 0.0 ? (int64_t) (left * rt / pred_S[T]) : INT64_MAX;
                            first_of_layer = false;
                        }
                        const int n_used = splits[j].head->src[2] ? (int) splits[j].head->src[2]->ne[0] : 8;
                        std::vector<uint8_t> want;
                        const auto held = [&](int64_t id) { return id < q.lo || id >= q.hi || q.filled[(size_t) (id - q.lo)] || (!q.remote.empty() && q.remote[id]); };
                        pred_pick(T, q.input, n_used, pred_cap[T], held, want);
                        int n_top = 0;
                        const double b = pf_fill(q, splits[j].backend_id, want, &n_top);
                        pfs_up_b += b;
                        pf_issued(q.ring, b, rt);
                        q.look = lag;
                    }
                }
            }
            if (pf_on) {
                NVTX_PUSH("FIRE_AHEAD prefetch for next splits");
                fire_ahead(split_id);
                NVTX_POP();
            }
            if (ec != GGML_STATUS_SUCCESS) {
                for (auto & kv : held_by) { for (int j : kv.second) { pf_finish(j, split_id, splits[j].backend_id); } }
                held_by.clear();
                for (int b = 0; b < sched->n_backends; b++) { release_slots(b); }
                // fork: a failed pass (a CUDA out-of-memory the backend caught, which the caller runs again) is no measurement: its expert chains never end,
                // and a live set that never completes would stop every later pass from being measured (its card stamps are dropped above)
                g_cs_cur_set = -1; g_cs_cur_entry = -1;
                if (ch_set >= 0) {
                    std::lock_guard<std::mutex> lk(g_chain_mu);
                    if (g_chain_live == ch_set) { g_chain_live = -1; }
                }
                return ec;
            }
            {
                static const bool nan_check = getenv("GGML_SCHED_NAN_CHECK") && atoi(getenv("GGML_SCHED_NAN_CHECK")) == 1;
                static long nan_graph = 0;
                if (nan_check && sched->n_splits >= ggml_sched_nan_min_splits()) {
                    if (split_id == 0) { nan_graph++; }
                    ggml_backend_sched_nan_check(sched, split_id, nan_graph);
                }
            }
        } else {
            // similar to ggml_backend_compare_graph_backend
            for (int j0 = 0; j0 < split->graph.n_nodes; j0++) {
                struct ggml_tensor * t = split->graph.nodes[j0];

                // check if the user needs data from this node
                bool need = sched->callback_eval(t, true, sched->callback_eval_user_data);

                int j1 = j0;

                // determine the range [j0, j1] of nodes that can be computed together
                while (!need && j1 < split->graph.n_nodes - 1) {
                    t = split->graph.nodes[++j1];
                    need = sched->callback_eval(t, true, sched->callback_eval_user_data);
                }

                struct ggml_cgraph gv = ggml_graph_view(&split->graph, j0, j1 + 1);

                enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &gv);
                if (ec != GGML_STATUS_SUCCESS) {
                    return ec;
                }
                if (g_sched_gpu_ran_fork == 0 && ggml_sched_split_writes_state_fork(&gv)) { g_sched_state_ran_fork++; }
                if (ggml_backend_dev_type(ggml_backend_get_device(split_backend)) != GGML_BACKEND_DEVICE_TYPE_CPU) { g_sched_gpu_ran_fork++; }

                // TODO: pass backend to the callback, then the user can decide if they want to synchronize
                ggml_backend_synchronize(split_backend);

                if (need && !sched->callback_eval(t, false, sched->callback_eval_user_data)) {
                    break;
                }

                j0 = j1;
            }
        }

        if (tracing) {
            SYNC_TIMED(8, ggml_backend_synchronize(split_backend));   // the kernels are done
            const int64_t tr_td = ggml_time_us();
            size_t in_bytes = 0, hw_bytes = 0;
            for (int input_id = 0; input_id < split->n_inputs; input_id++) {
                (ggml_backend_sched_is_host_weight(split->inputs[input_id]) ? hw_bytes : in_bytes) += ggml_nbytes(split->inputs[input_id]);
            }
            const struct ggml_cgraph & g = split->graph;
            fprintf(tr_file, "%ld,%d,%s,%lld,%d,%s,%s,%d,%zu,%zu,%lld,%lld,%lld,%lld\n", tr_graph, split_id, ggml_backend_name(split_backend), (long long) tr_tokens, g.n_nodes,
                    g.n_nodes > 0 ? split->head->name : "", g.n_nodes > 0 ? g.nodes[g.n_nodes - 1]->name : "", split->n_inputs, in_bytes, hw_bytes,
                    (long long) (tr_prev_end ? tr_t0 - tr_prev_end : 0), (long long) (tr_tb - tr_t0), (long long) (tr_tc - tr_tb), (long long) (tr_td - tr_tc));
            fflush(tr_file);
            tr_prev_end = tr_td;
        }

        // record the event of this split
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_record(sched->events[split_backend_id][sched->cur_copy], split_backend);
        }

        if (prof) {
            const int64_t p_t2 = ggml_time_us();
            (p_is_cpu ? pw_cpu : pw_gpu) += p_t1 - p_t0;
            (p_is_cpu ? pc_cpu : pl_gpu) += p_t2 - p_t1;
            if (p_is_cpu && split->graph.n_nodes <= 2) {
                pc_tiny += p_t2 - p_t1;
                n_tiny++;
            }
        }

        prev_backend_id = split_backend_id;
    }

    if (prof && sched->n_splits > 8) {
        p_total  += ggml_time_us() - p_graph_t0;
        p_splits += sched->n_splits;
        if (++p_n == 64) {
            GGML_LOG_WARN("sched-prof: per graph %.2f ms (%.0f splits): wait before CPU %.2f (barrier %.2f, input copy %.2f), CPU compute %.2f (tiny splits %.1f x %.1f us), wait before GPU %.2f (barrier %.2f, input copy %.2f), GPU launch %.2f ms\n",
                    p_total/1e3/p_n, (double) p_splits/p_n,
                    pw_cpu/1e3/p_n, pb_cpu/1e3/p_n, (pw_cpu - pb_cpu)/1e3/p_n,
                    pc_cpu/1e3/p_n, (double) n_tiny/p_n, n_tiny ? (double) pc_tiny/n_tiny : 0.0,
                    pw_gpu/1e3/p_n, pb_gpu/1e3/p_n, (pw_gpu - pb_gpu)/1e3/p_n, pl_gpu/1e3/p_n);
            pw_cpu = pw_gpu = pc_cpu = pl_gpu = p_total = p_n = p_splits = 0;
            pb_cpu = pb_gpu = pc_tiny = n_tiny = 0;
        }
    }

    for (pred_entry & e : pred) { if (e.ev) { ggml_backend_event_free(e.ev); e.ev = NULL; } }
    for (auto & pv : predx) { for (pred_entry & e : pv) { if (e.ev) { ggml_backend_event_free(e.ev); e.ev = NULL; } } }
    for (auto & kv : held_by) {   // a held slot whose reader never ran (cannot happen: every reader is a split of this graph): given back behind its card's work
        for (int j : kv.second) { pf_finish(j, sched->n_splits - 1, splits[j].backend_id); }
    }
    held_by.clear();
    g_cs_cur_set = -1;
    for (int b = 0; b < sched->n_backends; b++) { release_slots(b); }   // slots still waiting for a release (the next graph waits for these events)
    if (ch_set >= 0 && ch_ended != ch_n) {
        std::lock_guard<std::mutex> lk(g_chain_mu);
        if (g_chain_live == ch_set) { g_chain_live = -1; }
    }

    if (pf_stats && sched->n_splits >= 30) {
        const struct ggml_cgraph & lg = splits[sched->n_splits - 1].graph;
        const long long n_tok = lg.n_nodes > 0 ? (long long) lg.nodes[lg.n_nodes - 1]->ne[1] : 0;
        GGML_LOG_WARN("pf-stats (%lld tokens): staged %.2f GB, %.2f GB of it copied on the card from its expert cache, %.2f GB uploaded\n", n_tok,
                (pfs_res_b + pfs_up_b) / 1e9, pfs_res_b / 1e9, pfs_up_b / 1e9);
        GGML_LOG_WARN("pf-stats (%lld tokens, %d slots, prefetch %s): %d splits, prefetch fired for %d; not staged: no inputs %d, first node not MUL_MAT_ID %d, weight not an input %d, "
                "weight not host-resident %d, few ids %d, range part of the card split %d, region on another card %d, staging stream on another card %d, no slots %d\n",
                n_tok, sched->prefetch_n_slots, pf_on ? "on" : "OFF", sched->n_splits, pfs_fired, pfs_why[1], pfs_why[2], pfs_why[3], pfs_why[4], pfs_why[5], pfs_why[6],
                pfs_card, pfs_dev, pfs_prep);
        if (pred_k > 0) {
            GGML_LOG_WARN("pred-stats (%lld tokens, K %d): %d staged tensors by prediction, %.0f experts predicted, %.0f of them uploaded, %.0f late experts in %d tensors (%.2f GB), %.0f experts used, late-fix host time %.1f ms\n",
                    (long long) pfs_ntok, pred_k, pfs_pred_t, pfs_pred_exp, pfs_pred_up, pfs_late, pfs_late_t, pfs_late_b / 1e9, pfs_used, pfs_late_us / 1000.0);
            if (pfs_vn > 0) { GGML_LOG_WARN("pred-verify: %lld used experts read back, %lld differ, %lld only in the padding\n", pfs_vn, pfs_vbad, pfs_vpad); }
        }
        GGML_LOG_WARN("pf-stats sync (cumulative host ms / calls): copy_input-own-card %lld/%lld, cross-card-fallback %lld/%lld, expert-ids-read %lld/%lld, d2h %lld/%lld, prev-card %lld/%lld, copy-ahead %lld/%lld, trace %lld/%lld, eval-cb %lld/%lld\n",
                g_sync_us[1].load()/1000, g_sync_n[1].load(), g_sync_us[2].load()/1000, g_sync_n[2].load(), g_sync_us[3].load()/1000, g_sync_n[3].load(), g_sync_us[4].load()/1000, g_sync_n[4].load(),
                g_sync_us[5].load()/1000, g_sync_n[5].load(), g_sync_us[6].load()/1000, g_sync_n[6].load(), g_sync_us[7].load()/1000, g_sync_n[7].load(), g_sync_us[8].load()/1000, g_sync_n[8].load());
    }

    return GGML_STATUS_SUCCESS;
}

// the tensors already in the hash table keep their backend assignment (e.g. ggml_backend_sched_set_tensor_backend) and the backend ids of the previous graph are kept
// the tensor copies are not kept, the ones created by the split live in the context buffer freed below
static void ggml_backend_sched_set_graph_size(ggml_backend_sched_t sched, size_t graph_size) {
    const size_t n_copies = sched->n_backends * sched->n_copies;

    // fork: the hash set and the three per-slot arrays are asked of the RAM pool as one (bug-log 63: 32 + 96 + 16 + 4 MiB of a scheduler made
    // inside a request were plain mallocs the pool heap could not serve, outside the pool's account: INV pool-owner)
    const size_t hs_slots = ggml_hash_size(graph_size);
    const bool   hs_asked = host_ask(hs_slots * (sizeof(struct ggml_tensor *) + sizeof(int) + sizeof(bool) + 1 + n_copies * sizeof(struct ggml_tensor *)), false, nullptr);

    struct ggml_hash_set hash_set = ggml_hash_set_new(graph_size);

    int                 * backend_ids = (int *) malloc(hash_set.size * sizeof(int));
    struct ggml_tensor ** copies      = (ggml_tensor **) malloc(hash_set.size * n_copies * sizeof(struct ggml_tensor *));
    bool                * used        = (bool *) malloc(hash_set.size * sizeof(bool));
    GGML_ASSERT(backend_ids != NULL && copies != NULL && used != NULL);
    if (hs_asked) { ggml_pheap_lent_fork(false); }   // the mark covered these arrays only

    // fork: cleared whole here; between graphs only the slots a graph marked (ggml_backend_sched_reset, ggml-sched-reset-fork.h)
    memset(backend_ids, -1, hash_set.size * sizeof(int));
    memset(copies,       0, hash_set.size * n_copies * sizeof(struct ggml_tensor *));
    memset(used,         0, hash_set.size * sizeof(bool));

    if (sched->hash_set.size > 0) {
        for (size_t i = 0; i < sched->hash_set.size; i++) {
            if (!ggml_bitset_get(sched->hash_set.used, i)) {
                continue;
            }
            const size_t j = ggml_hash_insert(&hash_set, sched->hash_set.keys[i]);
            backend_ids[j] = sched->hv_tensor_backend_ids[i];
            used[j]        = sched->hv_tensor_used[i];
        }
        ggml_hash_set_free(&sched->hash_set);
    }
    free(sched->hv_tensor_backend_ids);
    free(sched->hv_tensor_copies);
    free(sched->hv_tensor_used);

    sched->hash_set              = hash_set;
    sched->hv_tensor_backend_ids = backend_ids;
    sched->hv_tensor_copies      = copies;
    sched->hv_tensor_used        = used;

    // At most one split per node is the proof-safe bound, but it costs ~21 KB per node (30 inputs x 2 tensors per split, plus the id arrays): at the 575k-node graph
    // of a 14336-token micro-batch that is 12 GB, committed at once. Linux overcommits it unseen; Windows refuses ("GGML_ASSERT(ctx->mem_buffer != NULL)" in ggml_init
    // right after the weights loaded, an 8 GB laptop with 15 GiB of RAM left, any micro-batch from ~12000 tokens). Real graphs have a few hundred to a few thousand
    // splits (one per backend change), so the bound is capped and checked where a split is added.
    const size_t ggml_sched_max_splits = std::min<size_t>(graph_size, 16384);
    sched->max_splits = ggml_sched_max_splits;
    const size_t nodes_size = graph_size + ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2;
    int ** ids[] = { &sched->node_backend_ids, &sched->leaf_backend_ids, &sched->prev_node_backend_ids, &sched->prev_leaf_backend_ids };
    for (int ** p : ids) {
        // fork: committed when touched (ggml_lazy_alloc_fork, zero-filled); the old ids are kept as upstream's realloc keeps them
        int * n = (int *) ggml_lazy_alloc_fork(nodes_size * sizeof(int));
        GGML_ASSERT(n != NULL);
        if (*p) {
            memcpy(n, *p, std::min(sched->nodes_capacity, nodes_size) * sizeof(int));
            ggml_lazy_free_fork(*p);
        }
        *p = n;
    }
    sched->nodes_capacity = nodes_size;

    ggml_lazy_free_fork(sched->context_buffer);
    sched->context_buffer_size = ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2*sizeof(struct ggml_tensor) + ggml_graph_overhead_custom(graph_size, false);
    sched->context_buffer = (char *) ggml_lazy_alloc_fork(sched->context_buffer_size);   // fork: committed when touched
    GGML_ASSERT(sched->context_buffer != NULL);
}

static void ggml_backend_sched_fit_graph(ggml_backend_sched_t sched, const struct ggml_cgraph * graph) {
    const size_t n = graph->n_nodes + graph->n_leafs;
    if (sched->hash_set.size >= n) {
        return;
    }
    // the previous graph may still use the split inputs in the context buffer
    // synchronize without ggml_backend_sched_synchronize to avoid changing cur_copy
    for (int i = 0; i < sched->n_backends; i++) {
        ggml_backend_synchronize(sched->backends[i]);
    }
    // twice the size keeps the hash table at most half full, as the hash table of a graph
    ggml_backend_sched_set_graph_size(sched, 2*n);
}

ggml_backend_sched_t ggml_backend_sched_new(
        ggml_backend_t * backends,
        ggml_backend_buffer_type_t * bufts,
        int n_backends,
        size_t graph_size,
        bool parallel,
        bool op_offload) {
    GGML_ASSERT(n_backends > 0);
    GGML_ASSERT(n_backends <= GGML_SCHED_MAX_BACKENDS);
    GGML_ASSERT(ggml_backend_dev_type(ggml_backend_get_device(backends[n_backends - 1])) == GGML_BACKEND_DEVICE_TYPE_CPU);

    struct ggml_backend_sched * sched = (ggml_backend_sched *) calloc(1, sizeof(struct ggml_backend_sched));

    const char * GGML_SCHED_DEBUG = getenv("GGML_SCHED_DEBUG");
    sched->debug = GGML_SCHED_DEBUG ? atoi(GGML_SCHED_DEBUG) : 0;

    sched->debug_realloc = 0;
#ifdef GGML_SCHED_NO_REALLOC
    sched->debug_realloc = 1;
#endif
    const char * GGML_SCHED_DEBUG_REALLOC = getenv("GGML_SCHED_DEBUG_REALLOC");
    sched->debug_realloc = GGML_SCHED_DEBUG_REALLOC ? atoi(GGML_SCHED_DEBUG_REALLOC) : sched->debug_realloc;

    sched->n_backends = n_backends;
    // fork: one copy of the split inputs per pipeline stage (the GPU backends), not always GGML_SCHED_MAX_COPIES: a micro-batch reuses the copy of the one
    // n stages before it, which has left every card by then. Four copies on two cards held twice the inputs (Llama 4 dense split: 64.5 GB at 16384 tokens)
    int n_gpu = 0;
    for (int i = 0; i < n_backends; ++i) {
        const enum ggml_backend_dev_type t = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
        n_gpu += t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU;
    }
    sched->n_copies = parallel ? std::min(GGML_SCHED_MAX_COPIES, std::max(2, n_gpu)) : 1;

    ggml_backend_sched_set_graph_size(sched, graph_size);

    sched->graph_size      = 0;
    sched->prev_graph_size = 0;

    const int initial_splits_capacity = 16;
    sched->splits = (ggml_backend_sched_split *) calloc(initial_splits_capacity, sizeof(sched->splits[0]));
    sched->splits_capacity = initial_splits_capacity;

    sched->graph_inputs_capacity = GGML_SCHED_MAX_SPLIT_INPUTS;
    sched->graph_inputs = (struct ggml_tensor **) calloc(sched->graph_inputs_capacity, sizeof(struct ggml_tensor *));

    for (int b = 0; b < n_backends; b++) {
        sched->backends[b] = backends[b];
        sched->bufts[b] = bufts ? bufts[b] : ggml_backend_get_default_buffer_type(backends[b]);
        GGML_ASSERT(ggml_backend_supports_buft(backends[b], sched->bufts[b]));

        struct ggml_backend_dev_props props;
        ggml_backend_dev_get_props(ggml_backend_get_device(backends[b]), &props);
        sched->fast_async_host_input[b] = props.caps.fast_async_host_input && backends[b]->iface.set_tensor_async != NULL && !ggml_backend_is_meta(backends[b]);

        if (sched->n_copies > 1) {
            for (int c = 0; c < sched->n_copies; c++) {
                sched->events[b][c] = ggml_backend_event_new(backends[b]->device);
            }
        }
    }

    sched->galloc = ggml_gallocr_new_n(sched->bufts, n_backends);
    sched->op_offload = op_offload;

    ggml_backend_sched_reset(sched);

    return sched;
}


// fork: memory committed on first touch (Windows). Graph bookkeeping is sized for the worst case of a node budget (the graph results' meta buffers, the
// scheduler's split context and id arrays: max_nodes x ~400 B, 2.6M nodes at a 16384-token micro-batch with the expert cache's chain term) and a graph
// touches a small part of it. Linux overcommits untouched malloc; Windows charges the whole size to the commit at once, and without a page file the
// commit is the RAM: the 8 GB laptop Qwen4 lost 3.7 GiB of commit, working set +0.03 GiB, at its first prompt reserve, and the RAM pool stopped at 6.5 of
// the 11.7 GiB its experts need (25-29 o/s against 35-38 with a page file). Here the range is only reserved; a vectored exception handler commits the
// touched pages (zero-filled, as calloc) when the first access faults. Elsewhere: calloc. Pairs with ggml_lazy_free_fork.
#if defined(__linux__)
#include <sys/mman.h>
// fork: Linux's lazy buffers (graph meta, the scheduler's node arrays): a mapping of their own, asked of the RAM pool first (bug-log 30 class pool-owner:
// the graph meta buffer of a 12k pass, 928 MiB, was a calloc the pool heap could not grow to past a block a graph reads, and glibc served it outside the
// pool's account). The pages commit when touched, as on Windows; the ask keeps the RAM over the floor for them
struct lazy_map { std::atomic<uintptr_t> a{0}; std::atomic<size_t> n{0}; };
static lazy_map g_lazy_lx[256];
#endif
#ifdef _WIN32
namespace {
struct lazy_range { std::atomic<uintptr_t> a{0}; std::atomic<uintptr_t> b{0}; };
static lazy_range g_lazy[256];
static std::once_flag g_lazy_once;
static LONG CALLBACK lazy_veh(PEXCEPTION_POINTERS ep) {
    const EXCEPTION_RECORD * er = ep->ExceptionRecord;
    if (er->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || er->NumberParameters < 2) { return EXCEPTION_CONTINUE_SEARCH; }
    const uintptr_t x = (uintptr_t) er->ExceptionInformation[1];
    for (auto & r : g_lazy) {
        const uintptr_t a = r.a.load(std::memory_order_acquire), b = r.b.load(std::memory_order_acquire);
        if (a == 0 || x < a || x >= b) { continue; }
        const uintptr_t step = (uintptr_t) 1 << 20;   // commit a 1 MiB step: the allocators behind these buffers fill them front to back
        const uintptr_t lo = std::max(a, x & ~(step - 1)), hi = std::min(b, lo + step);
        return VirtualAlloc((void *) lo, hi - lo, MEM_COMMIT, PAGE_READWRITE) ? EXCEPTION_CONTINUE_EXECUTION : EXCEPTION_CONTINUE_SEARCH;
    }
    return EXCEPTION_CONTINUE_SEARCH;
}
}
#endif
GGML_FORK_API void * ggml_lazy_alloc_fork(size_t n) {
#ifdef _WIN32
    if (n >= ((size_t) 16 << 20)) {   // small buffers: the heap (a range per buffer would be wasted on them)
        std::call_once(g_lazy_once, [] { AddVectoredExceptionHandler(1, lazy_veh); });
        void * p = VirtualAlloc(nullptr, n, MEM_RESERVE, PAGE_READWRITE);
        if (p) {
            for (auto & r : g_lazy) {
                uintptr_t z = 0;
                if (r.a.load() == 0 && r.b.compare_exchange_strong(z, (uintptr_t) p + n)) { r.a.store((uintptr_t) p, std::memory_order_release); return p; }
            }
            VirtualFree(p, 0, MEM_RELEASE);   // no free slot: committed at once, as before
        }
        void * q = VirtualAlloc(nullptr, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (q) { return q; }
    }
#endif
#if defined(__linux__)
    // a mapping from the pool's block size on (what the outside ledger counts: three node arrays of 13.8 MiB of one scheduler stayed on the heap, bug-log 63);
    // no pool: from 16 MiB
    const size_t lazy_min = ggml_rampool_block_min_fork() ? ggml_rampool_block_min_fork() : ((size_t) 16 << 20);
    if (n >= lazy_min) {   // small buffers: the heap
        const bool asked = host_ask(n, false, nullptr);   // the pool gives what the RAM over the floor does not cover; the mapping counts as lent
        void * p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (asked) { ggml_pheap_lent_fork(false); }
        if (p != MAP_FAILED) {
            for (auto & r : g_lazy_lx) {
                uintptr_t z = 0;
                if (r.a.compare_exchange_strong(z, (uintptr_t) p)) { r.n.store(n, std::memory_order_release); return p; }
            }
            munmap(p, n);   // no free slot: the heap, as before
        }
    }
#endif
    return calloc(1, n ? n : 1);
}
GGML_FORK_API void ggml_lazy_free_fork(void * p) {
    if (p == nullptr) { return; }
#if defined(__linux__)
    for (auto & r : g_lazy_lx) {
        if (r.a.load(std::memory_order_acquire) == (uintptr_t) p) { const size_t n = r.n.exchange(0); r.a.store(0, std::memory_order_release); munmap(p, n); return; }
    }
#endif
#ifdef _WIN32
    MEMORY_BASIC_INFORMATION mi = {};
    // a range of its own (VirtualAlloc above): its base is an allocation base; a heap block never is (the heap's header lies in front of it)
    if (VirtualQuery(p, &mi, sizeof(mi)) && mi.AllocationBase == p && mi.Type == MEM_PRIVATE && mi.State != MEM_FREE) {
        for (auto & r : g_lazy) {
            if (r.a.load() == (uintptr_t) p) { r.a.store(0, std::memory_order_release); r.b.store(0, std::memory_order_release); break; }
        }
        VirtualFree(p, 0, MEM_RELEASE);
        return;
    }
#endif
    free(p);
}

// fork: the pass measurements above name backends, and a context frees its backends right after its schedulers: the ones that name this scheduler's are forgotten. Read
// after the free they crashed the first prompt call of the next model in the process (test-llama-archs --token-ranges)
static void ggml_backend_sched_stats_forget(ggml_backend_sched_t sched) {
    const auto mine = [&](ggml_backend_t b) { return b != NULL && std::find(sched->backends, sched->backends + sched->n_backends, b) != sched->backends + sched->n_backends; };
    std::lock_guard<std::mutex> lk(g_chain_mu);
    for (int s = 0; s < 2; s++) {
        if (std::any_of(g_card_be[s], g_card_be[s] + GGML_SCHED_CARD_MAX_BE, mine)) {
            std::fill(g_card_be[s], g_card_be[s] + GGML_SCHED_CARD_MAX_BE, (ggml_backend_t) NULL);
            if (g_card_done == s) { g_card_done = -1; }
            if (g_card_live == s) { g_card_live = -1; }
        }
        if (std::any_of(g_chain_buf[s], g_chain_buf[s] + g_chain_n[s], [&](const struct ggml_sched_chain_stat & c) { return mine(c.backend); })) {
            g_chain_n[s] = 0;
            if (g_chain_done == s) { g_chain_done = -1; }
            if (g_chain_live == s) { g_chain_live = -1; }
        }
    }
    for (struct ggml_sched_pipe_pass & p : g_pipe_ring) { if (std::any_of(p.be, p.be + p.n_be, mine)) { p.n_be = 0; } }
}

void ggml_backend_sched_free(ggml_backend_sched_t sched) {
    if (sched == NULL) {
        return;
    }
    ggml_backend_sched_stats_forget(sched);
    // fork: the fence ledger: this scheduler's graphs end before the ledger forgets its ranges (another scheduler may place its graph there next)
    for (int b = 0; b < sched->n_backends; b++) {
        if (sched->fl_ev[b] != NULL) { ggml_backend_event_synchronize(sched->fl_ev[b]); }
    }
    {
        std::lock_guard<std::mutex> lk(g_fl_mu);
        g_fl.release(sched);
    }
    for (int b = 0; b < sched->n_backends; b++) {
        if (sched->fl_ev[b] != NULL) { ggml_backend_event_free(sched->fl_ev[b]); sched->fl_ev[b] = NULL; }
    }
    for (int b = 0; b < sched->n_backends; b++) {   // fork: the user-input upload events (bug-log 29)
    }
    for (int b = 0; b < sched->n_backends; b++) {
        for (int c = 0; c < sched->n_copies; c++) {
            ggml_backend_event_free(sched->events[b][c]);
        }
        if (sched->h2d_ev[b]) {
            ggml_backend_event_free(sched->h2d_ev[b]);
        }
        if (sched->tail_ev[b]) {
            ggml_backend_event_free(sched->tail_ev[b]);
        }
    }
    for (int r = 0; r < sched->prefetch_n_rings; r++) {
        struct sched_pf_ring * R = &sched->prefetch_ring[r];
        if (R->backend) {
            ggml_backend_synchronize(R->backend);
        }
        ggml_backend_event_free(R->rows);
        for (int i = 0; i < GGML_SCHED_MAX_PREFETCH_SLOTS; i++) {
            ggml_backend_event_free(R->ready[i]);
            ggml_backend_event_free(R->free[i]);
            if (R->buf[i]) {
                ggml_backend_buffer_free(R->buf[i]);
            }
        }
        if (R->backend) {
            ggml_backend_free(R->backend);
        }
    }
    for (int r = 0; r < sched->rd_n_rings; r++) {   // every stream was synchronized above: no copy reads these chunks now
        for (int i = 0; i < sched->rd_ring[r].n; i++) { ggml_backend_event_free(sched->rd_ring[r].ev[i]); }
        ggml_backend_buffer_free(sched->rd_ring[r].buf);
    }
    ggml_gallocr_free(sched->galloc);
    ggml_free(sched->ctx);
    ggml_hash_set_free(&sched->hash_set);
    for (int i = 0; i < sched->splits_capacity; i++) {
        free(sched->splits[i].inputs);
    }
    free(sched->splits);
    free(sched->graph_inputs);
    free(sched->hv_tensor_backend_ids);
    free(sched->hv_tensor_copies);
    free(sched->hv_tensor_used);
    ggml_lazy_free_fork(sched->node_backend_ids);
    ggml_lazy_free_fork(sched->leaf_backend_ids);
    ggml_lazy_free_fork(sched->prev_node_backend_ids);
    ggml_lazy_free_fork(sched->prev_leaf_backend_ids);
    ggml_lazy_free_fork(sched->context_buffer);
    free(sched->graph.nodes);
    free(sched->graph.leafs);
    delete sched->in_host;
    free(sched);
}

// fork: prefetch overlap. n_slots >= 2 turns the staging of full expert tensors (during prompt batches, while the previous split computes) on; 0 = off
void ggml_backend_sched_set_prefetch_experts_slots(ggml_backend_sched_t sched, int n_slots) {
    sched->prefetch_n_slots = std::max(0, std::min(n_slots, GGML_SCHED_MAX_PREFETCH_SLOTS));
    for (int r = 0; r < sched->prefetch_n_rings; r++) {
        sched->prefetch_ring[r].n_slots = sched->prefetch_n_slots;
        sched->prefetch_ring[r].cur = 0;
    }
}

int ggml_backend_sched_get_prefetch_experts_slots(ggml_backend_sched_t sched) {
    return sched->prefetch_n_slots;
}

// fork: bytes of one staging slot for the current graph (the largest staged expert tensor, padded), 0 when nothing is staged
size_t ggml_backend_sched_prefetch_slot_bytes(ggml_backend_sched_t sched) {
    if (sched->prefetch_n_slots < 2) {
        return 0;
    }
    return GGML_PAD(ggml_backend_sched_prefetch_scan(sched, -1), 256);
}

size_t ggml_backend_sched_prefetch_slot_bytes_dev(ggml_backend_sched_t sched, ggml_backend_dev_t dev) {
    if (sched->prefetch_n_slots < 2) {
        return 0;
    }
    size_t best = 0;
    for (int i = 0; i < sched->n_backends; i++) {
        if (ggml_backend_get_device(sched->backends[i]) == dev) {
            best = std::max(best, ggml_backend_sched_prefetch_scan(sched, i));
        }
    }
    return best ? GGML_PAD(best, 256) : 0;
}

// fork: the CUDA scratch the graph in the scheduler takes on card `dev`, the largest of: fn(user, nodes, n) over the splits that run on `dev` (fn gets a split's
// nodes at once and returns the most any of them takes), and copy_fn(src backend, dst backend, input, copy) over the inputs that other splits copy FROM `dev`
// (a gappy view is gathered into a compact block on its source card first). Nothing else is alive in the card's pool during an input copy, so the largest of
// them is what the card needs. The expert-cache pool asks the CUDA backend (ggml_backend_cuda_nodes_scratch_fork, ggml_backend_cuda_copy_scratch_fork),
// from the node's own shapes, so a card that computes a share of the tokens (the dense split) is lent the scratch of its share, not of the whole batch.
// Declared where it is used (llama-moecache-fork.cpp): the public header stays as it is.
// The values are kept per split until the scheduler splits again: a split keeps its nodes, inputs and their shapes until then, and every split gets a new uid
// each time (ggml_graph_next_uid, the rule the CUDA graph cache relies on too). A reused graph (every decode step after the first) then costs no call: the
// DeepSeek 4.1 decode step asks ~1000 nodes on two cards, 0.37 ms per step. So fn(user, ...) must depend on the nodes and on dev only.
GGML_API size_t ggml_backend_sched_node_max_dev(ggml_backend_sched_t sched, ggml_backend_dev_t dev, size_t (*fn)(void * user, struct ggml_tensor * const * nodes, int n),
        size_t (*copy_fn)(ggml_backend_t src_backend, ggml_backend_t dst_backend, const struct ggml_tensor * src, const struct ggml_tensor * dst), void * user);
size_t ggml_backend_sched_node_max_dev(ggml_backend_sched_t sched, ggml_backend_dev_t dev, size_t (*fn)(void * user, struct ggml_tensor * const * nodes, int n),
        size_t (*copy_fn)(ggml_backend_t src_backend, ggml_backend_t dst_backend, const struct ggml_tensor * src, const struct ggml_tensor * dst), void * user) {
    bool on_dev[GGML_SCHED_MAX_BACKENDS] = { false };
    for (int b = 0; b < sched->n_backends; b++) {
        on_dev[b] = ggml_backend_get_device(sched->backends[b]) == dev;
    }
    size_t best = 0;
    for (int s = 0; s < sched->n_splits; s++) {
        struct ggml_backend_sched_split * split = &sched->splits[s];
        const uint64_t uid = split->graph.uid;
        if (on_dev[split->backend_id]) {
            if (uid == 0 || split->node_max_uid != uid || split->node_max_fn != (void *) fn) {
                split->node_max_val = fn(user, split->graph.nodes, split->graph.n_nodes);
                split->node_max_uid = uid;
                split->node_max_fn  = (void *) fn;
            }
            best = std::max(best, split->node_max_val);
        }
        if (copy_fn == NULL) {
            continue;
        }
        if (uid == 0 || split->copy_max_uid != uid || split->copy_max_fn != (void *) copy_fn) {
            memset(split->copy_max_val, 0, sizeof(split->copy_max_val));
            for (int j = 0; j < split->n_inputs; j++) {
                struct ggml_tensor * input = split->inputs[j];
                const int ib = tensor_backend_id(input);
                if (ib < 0 || ib == split->backend_id) {
                    continue;
                }
                struct ggml_tensor * input_cpy = tensor_copy(input, split->backend_id, sched->cur_copy);
                split->copy_max_val[ib] = std::max(split->copy_max_val[ib], copy_fn(sched->backends[ib], sched->backends[split->backend_id], input, input_cpy));
            }
            split->copy_max_uid = uid;
            split->copy_max_fn  = (void *) copy_fn;
        }
        for (int b = 0; b < sched->n_backends; b++) {
            if (on_dev[b]) {
                best = std::max(best, split->copy_max_val[b]);
            }
        }
    }
    return best;
}

// fork: the staging slots of the card `dev` are ranges of `buffer` the host owns, from offset, capacity bytes (the expert cache lends the blocks of that card's pool);
// NULL buffer = allocate. One call per card; the ring of the card is created here if it does not exist yet.
void ggml_backend_sched_set_prefetch_region_dev(ggml_backend_sched_t sched, ggml_backend_dev_t dev, ggml_backend_buffer_t buffer, size_t offset, size_t capacity, bool only) {
    struct sched_pf_ring * R = ggml_backend_sched_pf_ring_for(sched, dev);
    if (R == NULL) { return; }
    R->region_buf  = buffer;
    R->region_off  = offset;
    R->region_cap  = buffer ? capacity : 0;
    R->region_only = only;
}

// fork: the pool took bytes of the card's region from another owner for the coming graph, and let the card's compute stream wait for the copies that still read them: the region is
// the scheduler's from here on, its fence behind those waits. The ring's uploads into it find that fence (ggml_backend_sched_slot_take)
static void ggml_backend_sched_fence_take(ggml_backend_sched_t sched, const std::vector<std::pair<int, std::pair<uintptr_t, uintptr_t>>> & r);
extern "C" GGML_API void ggml_backend_sched_prefetch_renew_fork(ggml_backend_sched_t sched, ggml_backend_dev_t dev);
void ggml_backend_sched_prefetch_renew_fork(ggml_backend_sched_t sched, ggml_backend_dev_t dev) {
    for (int k = 0; k < sched->prefetch_n_rings; k++) {
        const struct sched_pf_ring & R = sched->prefetch_ring[k];
        if (R.dev != dev || R.region_buf == NULL || R.region_cap == 0) { continue; }
        const uintptr_t lo = (uintptr_t) ggml_backend_buffer_get_base(R.region_buf) + R.region_off;
        for (int b = 0; b < sched->n_backends; b++) {
            if (ggml_backend_get_device(sched->backends[b]) != dev || sched->fl_buf[b] == NULL) { continue; }
            ggml_backend_sched_fence_take(sched, { { b, { lo, lo + R.region_cap } } });
            if (sched->fl_ev[b] != NULL) { ggml_backend_event_record(sched->fl_ev[b], sched->backends[b]); }
        }
    }
}

// the former single-card call: the region goes to the ring of the buffer's own device (every ring when the buffer is NULL)
void ggml_backend_sched_set_prefetch_region(ggml_backend_sched_t sched, ggml_backend_buffer_t buffer, size_t offset, size_t capacity, bool only) {
    if (buffer == NULL) {
        for (int r = 0; r < sched->prefetch_n_rings; r++) {
            sched->prefetch_ring[r].region_buf = NULL; sched->prefetch_ring[r].region_cap = 0; sched->prefetch_ring[r].region_only = only;
        }
        return;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buffer));
    ggml_backend_sched_set_prefetch_region_dev(sched, dev, buffer, offset, capacity, only);
}

// fork: the compute graphs of `backend` are placed in `buffer` (from offset, at most capacity bytes) instead of a buffer the scheduler owns;
// its own buffer is freed now. Used to put the compute buffer inside the expert-cache pool (the blocks it covers are blocked while it is in use)
void ggml_backend_sched_set_external_buffer(ggml_backend_sched_t sched, ggml_backend_t backend, ggml_backend_buffer_t buffer, size_t offset, size_t capacity) {
    for (int i = 0; i < sched->n_backends; i++) {
        if (sched->backends[i] == backend) {
            // the fence ledger claims this range at each graph (ggml_backend_sched_fence_claim); the old range stays recorded as this scheduler's until another takes it
            sched->fl_buf[i] = buffer;
            sched->fl_off[i] = buffer ? offset : 0;
            sched->fl_cap[i] = buffer ? capacity : 0;
            ggml_gallocr_set_external_buffer(sched->galloc, i, buffer, offset, capacity);
            return;
        }
    }
}

// fork (no header edit): the backend's graphs are planned by the caller's allocator in its external buffer (ggml_gallocr_set_external_heap)
extern "C" void ggml_gallocr_set_external_heap(ggml_gallocr_t galloc, int buffer_id, size_t (*alloc)(void *, size_t, const struct ggml_tensor *), void (*freef)(void *, size_t, size_t),
                                               void (*reset)(void *), void * ud);
GGML_FORK_API void ggml_backend_sched_set_external_heap(ggml_backend_sched_t sched, ggml_backend_t backend, size_t (*alloc)(void *, size_t, const struct ggml_tensor *),
                                                              void (*freef)(void *, size_t, size_t), void (*reset)(void *), void * ud) {
    for (int i = 0; i < sched->n_backends; i++) {
        if (sched->backends[i] == backend) {
            ggml_gallocr_set_external_heap(sched->galloc, i, alloc, freef, reset, ud);
            return;
        }
    }
}

// fork: bytes of the backend's compute buffer the current graph uses (what the graph allocator placed, from the start of the buffer)
size_t ggml_backend_sched_graph_peak(ggml_backend_sched_t sched, ggml_backend_t backend) {
    for (int i = 0; i < sched->n_backends; i++) {
        if (sched->backends[i] == backend) {
            return ggml_gallocr_get_graph_peak(sched->galloc, i);
        }
    }
    return 0;
}

void ggml_backend_sched_reset(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    // reset state for the next run
    if (!sched->is_reset) {
        // fork: only the slots the last graph marked, then the marks (the whole tables were 11 ms of memset before every rebuilt decode graph)
        ggml_sched_reset_used_fork(sched->hash_set.used, sched->hash_set.size, sched->hv_tensor_backend_ids, (void **) sched->hv_tensor_copies,
                (size_t) sched->n_backends * sched->n_copies, sched->hv_tensor_used);
        sched->is_reset = true;
    }
    sched->is_alloc = false;
}

static void ggml_backend_sched_reserve_size_impl(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, size_t * sizes, bool reset) {
    GGML_ASSERT(sched);
    GGML_ASSERT(sizes);
    ggml_backend_sched_fit_graph(sched, measure_graph);

    if (reset) { ggml_backend_sched_reset(sched); }

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    ggml_gallocr_reserve_n_size(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids, sizes);
}

void ggml_backend_sched_reserve_size(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, size_t * sizes) {
    ggml_backend_sched_reserve_size_impl(sched, measure_graph, sizes, true);
}

// fork: the same for a graph whose builder placed nodes on backends (ggml_backend_sched_set_tensor_backend). The reset above forgets those places: token rows over two cards were measured
// as if one card computed them all, found no room when they were laid out, and the run went on with one card. The caller resets before it builds
extern "C" GGML_API void ggml_backend_sched_reserve_size_placed_fork(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, size_t * sizes);
void ggml_backend_sched_reserve_size_placed_fork(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, size_t * sizes) {
    ggml_backend_sched_reserve_size_impl(sched, measure_graph, sizes, false);
}

bool ggml_backend_sched_reserve(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph) {
    GGML_ASSERT(sched);
    ggml_backend_sched_fit_graph(sched, measure_graph);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
        return false;
    }

    ggml_backend_sched_reset(sched);

    return true;
}

ggml_backend_sched_t ggml_backend_sched_new_child(
        ggml_backend_sched_t parent,
        ggml_backend_t * backends,
        ggml_backend_buffer_type_t * bufts,
        int n_backends,
        size_t graph_size,
        bool parallel,
        bool op_offload) {
    GGML_ASSERT(parent && n_backends == parent->n_backends);

    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, n_backends, graph_size, parallel, op_offload);

    for (int i = 0; i < n_backends; i++) {
        GGML_ASSERT(ggml_backend_get_device(sched->backends[i]) == ggml_backend_get_device(parent->backends[i]));
        GGML_ASSERT(sched->bufts[i] == parent->bufts[i]);
    }

    ggml_gallocr_free(sched->galloc);
    sched->galloc = ggml_gallocr_new_child(parent->galloc);

    return sched;
}

bool ggml_backend_sched_can_reuse(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->is_alloc && ggml_gallocr_can_reuse(sched->galloc);
}

bool ggml_backend_sched_alloc_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    ggml_backend_sched_fit_graph(sched, graph);
    GGML_ASSERT(!sched->is_alloc);

    sched->prev_copy = sched->cur_copy;
    sched->replan_nosync = false;
    sched->cur_copy = sched->next_copy;
    sched->next_copy = (sched->next_copy + 1) % sched->n_copies;

    ggml_backend_sched_split_graph(sched, graph);

    if (!ggml_backend_sched_alloc_splits(sched)) {
        return false;
    }

    sched->is_alloc = true;

    return true;
}

enum ggml_status ggml_backend_sched_graph_compute(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    enum ggml_status err = ggml_backend_sched_graph_compute_async(sched, graph);
    ggml_backend_sched_synchronize(sched);
    return err;
}

// fork: the fence ledger (ggml-fence-ledger-fork.h). Each scheduler's external placement on a card is a range of the card's pool; a graph claims it before its
// first write there and records its fence (an event on the card's stream) behind its last work there. Where another scheduler's graph used the bytes last,
// this graph waits for that one's fence first: on the host when this scheduler copies user inputs on the host (the micro-batch pipeline, n_copies > 1: the
// copy runs outside the card's stream), else on the streams of all its GPU backends (a cross-card copy into this card runs on the source card's stream). A
// scheduler that only reuses its own bytes never waits (its own stream order and copy events order its graphs). GGML_SCHED_FENCE=0: off (A/B).
// shortcut: inputs pinned to a GPU backend and written by set_input before the graph would be written before the claim; none are today (inputs live on the CPU)

static bool ggml_backend_sched_fence_on(void) {
    static const bool on = !(getenv("GGML_SCHED_FENCE") != NULL && atoi(getenv("GGML_SCHED_FENCE")) == 0);
    return on;
}

// the ranges r (backend, [lo, hi)) become this scheduler's; its GPU streams (the host under the pipeline) wait for the last graphs of others there
static void ggml_backend_sched_fence_take(ggml_backend_sched_t sched, const std::vector<std::pair<int, std::pair<uintptr_t, uintptr_t>>> & r) {
    if (!ggml_backend_sched_fence_on()) { return; }
    std::vector<std::pair<int, fence_ledger::hit>> todo;
    {
        std::lock_guard<std::mutex> lk(g_fl_mu);
        std::vector<fence_ledger::hit> w;
        for (const auto & x : r) {
            const int b = x.first;
            if (sched->fl_ev[b] == NULL) {
                sched->fl_ev[b] = ggml_backend_event_new(ggml_backend_get_device(sched->backends[b]));
                if (sched->fl_ev[b] != NULL) { ggml_backend_event_record(sched->fl_ev[b], sched->backends[b]); }   // recorded once before anyone can wait for it
            }
            w.clear();
            g_fl.claim(ggml_backend_buft_get_device(ggml_backend_buffer_get_type(sched->fl_buf[b])), x.second.first, x.second.second, sched,
                       { (void *) sched->fl_ev[b], (void *) sched->backends[b] }, w);
            for (const fence_ledger::hit & h : w) { todo.push_back({ b, h }); }
        }
    }
    if (todo.empty()) { return; }
    const bool host_side = sched->n_copies > 1;
    for (const auto & bh : todo) {
        const int b = bh.first;
        const fence_ledger::hit & h = bh.second;
        ggml_backend_event_t ev = (ggml_backend_event_t) h.f.ev;
        // a stream wait needs the event's own backend kind on every GPU backend of this scheduler; otherwise (and for host copies) the host waits
        bool same_kind = ev != NULL;
        for (int g = 0; same_kind && g < sched->n_backends; g++) {
            ggml_backend_dev_t gd = ggml_backend_get_device(sched->backends[g]);
            if (ggml_backend_dev_type(gd) != GGML_BACKEND_DEVICE_TYPE_CPU && ggml_backend_dev_backend_reg(gd) != ggml_backend_dev_backend_reg(ev->device)) { same_kind = false; }
        }
        const int64_t t0 = ggml_time_us();
        bool on_host = true;
        if (ev == NULL) {
            ggml_backend_synchronize((ggml_backend_t) h.f.be);
        } else if (host_side || !same_kind) {
            ggml_backend_event_synchronize(ev);
        } else {
            for (int g = 0; g < sched->n_backends; g++) {
                if (ggml_backend_dev_type(ggml_backend_get_device(sched->backends[g])) != GGML_BACKEND_DEVICE_TYPE_CPU) { ggml_backend_event_wait(sched->backends[g], ev); }
            }
            on_host = false;
        }
        const int64_t dt = ggml_time_us() - t0;
        std::lock_guard<std::mutex> lk(g_fl_mu);
        g_fl_waits++;
        if (on_host) { g_fl_host++; g_fl_host_us += dt; }
        static std::set<std::pair<const void *, const void *>> logged;
        if (logged.insert({ (const void *) sched, h.owner }).second || (g_fl_waits & 1023) == 0) {
            GGML_LOG_WARN("fence ledger: a graph of scheduler %p on %s starts on %.1f MiB that scheduler %p's last graph used (from %.1f MiB of the pool): "
                    "waits for its fence %s (%lld us); %lld such waits so far, %lld on the host (%.1f ms)\n",
                    (const void *) sched, ggml_backend_name(sched->backends[b]), (h.hi - h.lo) / 1048576.0, h.owner,
                    (h.lo - (uintptr_t) ggml_backend_buffer_get_base(sched->fl_buf[b])) / 1048576.0, on_host ? "on the host" : "on its streams",
                    (long long) dt, (long long) g_fl_waits, (long long) g_fl_host, g_fl_host_us / 1000.0);
        }
    }
}

static void ggml_backend_sched_fence_claim(ggml_backend_sched_t sched) {
    std::vector<std::pair<int, std::pair<uintptr_t, uintptr_t>>> r;
    for (int b = 0; b < sched->n_backends; b++) {
        ggml_backend_buffer_t buf = sched->fl_buf[b];
        if (buf == NULL || sched->fl_cap[b] == 0) { continue; }
        const uintptr_t base = (uintptr_t) ggml_backend_buffer_get_base(buf), lo = base + sched->fl_off[b], hi = lo + sched->fl_cap[b];
        // the staging slots' bytes are theirs, claimed slot by slot when an upload goes there: they keep the fences of their own last readers
        uintptr_t c = hi, d = hi;
        for (int k = 0; k < sched->prefetch_n_rings; k++) {
            const struct sched_pf_ring & R = sched->prefetch_ring[k];
            if (R.region_buf == buf && R.dev == ggml_backend_get_device(sched->backends[b]) && R.region_cap > 0) {
                c = std::min(hi, std::max(lo, base + R.region_off)); d = std::min(hi, base + R.region_off + R.region_cap);
            }
        }
        if (c > lo) { r.push_back({ b, { lo, c } }); }
        if (d > c && hi > d) { r.push_back({ b, { d, hi } }); }
        sched->fl_claimed |= 1u << b;
    }
    if (!r.empty()) { ggml_backend_sched_fence_take(sched, r); }
}

static void ggml_backend_sched_fence_record(ggml_backend_sched_t sched) {
    for (int b = 0; b < sched->n_backends; b++) {
        if ((sched->fl_claimed >> b & 1) && sched->fl_ev[b] != NULL) { ggml_backend_event_record(sched->fl_ev[b], sched->backends[b]); }
    }
    sched->fl_claimed = 0;
}

enum ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    if (!sched->is_reset && !sched->is_alloc) {
        ggml_backend_sched_reset(sched);
    }

    if (!sched->is_alloc) {
        if (!ggml_backend_sched_alloc_graph(sched, graph)) {
            return GGML_STATUS_ALLOC_FAILED;
        }
    }

    {   // fork: rotation trace. Counts the Hadamard rotations (matmuls hinted GGML_HINT_SRC0_IS_HADAMARD) each computed graph runs, reused graphs too.
        // Logged at warning level (the server log keeps warnings, with timestamps) at graph 1, 2, 4, 8, ... and whenever the count changes (first 64 changes),
        // so a run shows whether and from when its K/V rows are read rotated, and how many rotations ran in total.
        static std::atomic<uint64_t> n_graphs{0}, n_rot_total{0};
        static std::atomic<int64_t> last{-1};
        static std::atomic<int> n_changes{0};
        // Pairs (ggml-rotpair-fork.h): each write, key read and value read against how the cache stores its rows; a mismatch would answer garbage
        ggml_rot_copies cps;   // each split input's copies -> the input: the scheduler swapped them into the nodes' sources
        for (int i = 0; i < sched->n_splits; ++i) {
            const struct ggml_backend_sched_split * sp = &sched->splits[i];
            for (int j = 0; j < sp->n_inputs; ++j) {
                for (int c = 0; c < sched->n_copies; ++c) {
                    const ggml_tensor * cp = tensor_copy(sp->inputs[j], sp->backend_id, c);
                    if (cp && cp != sp->inputs[j]) { cps[cp] = sp->inputs[j]; }
                }
            }
        }
        const ggml_rot_pairs rp = ggml_rot_pairs_check(graph, &cps);
        const int64_t n_rot = rp.n_rot;
        static std::atomic<int> n_bad{0};
        if (!rp.ok() && n_bad.fetch_add(1) < 4) {   // logged, not fatal: run.py fails the row on this line (ENGINE_CHECK) and the answer and perplexity judge
            // the output; the check once aborted a right graph it did not model (Inkling 2 query blocks)
            GGML_LOG_ERROR("rotation trace: graph %llu: %lld K-only attentions (%lld unpaired, %lld turned back after a matmul), %lld of %lld cache writes and "
                    "%lld of %lld cache reads disagree with how the cache stores its rows:\n%s", (unsigned long long) (n_graphs.load() + 1), (long long) rp.n_konly,
                    (long long) rp.n_unpaired, (long long) rp.n_mm_between, (long long) rp.n_bad_write, (long long) rp.n_writes, (long long) rp.n_bad_read,
                    (long long) rp.n_reads, rp.err.c_str());
        }
        const uint64_t g = n_graphs.fetch_add(1) + 1;
        const uint64_t tot = n_rot_total.fetch_add((uint64_t) n_rot) + (uint64_t) n_rot;
        const bool changed = last.exchange(n_rot) != n_rot;
        if ((g & (g - 1)) == 0 || (changed && n_changes.fetch_add(1) < 64)) {
            GGML_LOG_WARN("rotation trace: graph %llu runs %lld Hadamard rotations (%s), %llu rotations run in total; %lld attentions over a K-only cache, %lld with q rotated, %lld rotated back, %lld cache writes (of %lld row writes) and %lld reads checked\n",
                    (unsigned long long) g, (long long) n_rot, changed ? "count changed" : "same count", (unsigned long long) tot, (long long) rp.n_konly,
                    (long long) rp.n_q_rot, (long long) rp.n_out_rot, (long long) rp.n_writes, (long long) rp.n_set_rows, (long long) rp.n_reads);
        }
    }
    ggml_backend_sched_fence_claim(sched);   // before the graph's first write into its placement: another scheduler's last graph there ends first
    const enum ggml_status st = ggml_backend_sched_compute_splits(sched);
    ggml_backend_sched_fence_record(sched);  // every return of the split loop: what it queued is behind this fence
    ggml_rampool_async_flush_fork();         // the RAM pool blocks this graph's uploads read (its hooks, the weight uploads) are held until one event per card passes
    return st;
}

void ggml_backend_sched_synchronize(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    for (int i = 0; i < sched->n_backends; i++) {
        ggml_backend_synchronize(sched->backends[i]);
    }
    if (sched->in_host != NULL) { sched->in_host->clear(); }   // fork: every queued upload ran (the drains above took them out of the hazard map)
    if (!sched->is_alloc) {
        // if the graph is not already allocated, always use copy 0 after a synchronization
        // this ensures that during generation the same copy is used every time,
        // which avoids changes in the graph that could cause CUDA or other graphs to be disabled
        sched->next_copy = 0;
    }
}

void ggml_backend_sched_set_eval_callback(ggml_backend_sched_t sched, ggml_backend_sched_eval_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_eval = callback;
    sched->callback_eval_user_data = user_data;
}

void ggml_backend_sched_set_copy_callback(ggml_backend_sched_t sched, ggml_backend_sched_copy_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_copy = callback;
    sched->callback_copy_user_data = user_data;
}

void ggml_backend_sched_set_realloc_callback(ggml_backend_sched_t sched, ggml_backend_sched_realloc_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_realloc = callback;
    sched->callback_realloc_user_data = user_data;
}

// fork: the splits' shape in one line, for the decode graph's log (which backend each split runs on, its first node): "G:attn_norm-0 C:wqkv-0 G:..." up to cap chars
GGML_FORK_API void ggml_backend_sched_splits_desc_fork(ggml_backend_sched_t sched, char * out, size_t cap) {
    size_t n = 0;
    if (cap) { out[0] = 0; }
    for (int i = 0; i < sched->n_splits && n + 48 < cap; i++) {
        const struct ggml_backend_sched_split & sp = sched->splits[i];
        const bool gpu = ggml_backend_dev_type(ggml_backend_get_device(sched->backends[sp.backend_id])) == GGML_BACKEND_DEVICE_TYPE_GPU;
        const char * first = sp.graph.n_nodes > 0 ? sp.head->name : "-";
        n += (size_t) snprintf(out + n, cap - n, "%s%c:%.24s/%d", i ? " " : "", gpu ? 'G' : 'C', first, sp.n_inputs);
    }
}
int ggml_backend_sched_get_n_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_splits;
}

int ggml_backend_sched_get_n_copies(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_copies;
}

int ggml_backend_sched_get_n_backends(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_backends;
}

ggml_backend_t ggml_backend_sched_get_backend(ggml_backend_sched_t sched, int i) {
    GGML_ASSERT(sched);
    GGML_ASSERT(i >= 0 && i < sched->n_backends);
    return sched->backends[i];
}

ggml_backend_buffer_type_t ggml_backend_sched_get_buffer_type(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return sched->bufts[backend_index];
}

size_t ggml_backend_sched_get_buffer_size(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return ggml_gallocr_get_buffer_size(sched->galloc, backend_index);
}

void ggml_backend_sched_set_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);
    tensor_backend_id(node) = backend_index;
    SET_CAUSE(node, "usr");
    sched->is_reset = false;
}

ggml_backend_t ggml_backend_sched_get_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node) {
    GGML_ASSERT(sched);
    int backend_index = tensor_backend_id(node);
    if (backend_index == -1) {
        return NULL;
    }
    return sched->backends[backend_index];
}

// utils

bool ggml_op_alloc_size_may_expand(enum ggml_op op) {
    switch (op) {
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_CUMSUM:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_ARGMAX:
        case GGML_OP_CONV_2D:
            return true;
        default:
            return false;
    }
}

enum ggml_status ggml_backend_view_init(struct ggml_tensor * tensor) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->view_src != NULL);
    GGML_ASSERT(tensor->view_src->buffer != NULL);
    GGML_ASSERT(tensor->view_src->data != NULL);

    tensor->buffer = tensor->view_src->buffer;
    tensor->data = (char *)tensor->view_src->data + tensor->view_offs;
    return ggml_backend_buffer_init_tensor(tensor->buffer, tensor);
}

enum ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, void * addr) {
    GGML_ASSERT(tensor);
    if (tensor->buffer != NULL) { GGML_LOG_ERROR("%s: tensor '%s' (op %s, data %p) already has a buffer (%s)\n", __func__, tensor->name, ggml_op_name(tensor->op), tensor->data, ggml_backend_buffer_name(tensor->buffer)); }
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->data == NULL);
    GGML_ASSERT(tensor->view_src == NULL);
    GGML_ASSERT(addr >= ggml_backend_buffer_get_base(buffer));
    if (!ggml_backend_buffer_is_meta(buffer) && (char *) addr + ggml_backend_buffer_get_alloc_size(buffer, tensor) > (char *) ggml_backend_buffer_get_base(buffer) + ggml_backend_buffer_get_size(buffer)) {
        // fork: name what is placed past the end (layer-major FFN half on the 8 GB laptop)
        GGML_LOG_ERROR("%s: tensor '%s' (op %s, %zu bytes) at offset %zu of buffer %s (%zu bytes): ends %zu bytes past it\n", __func__, tensor->name, ggml_op_name(tensor->op),
            ggml_backend_buffer_get_alloc_size(buffer, tensor), (size_t) ((char *) addr - (char *) ggml_backend_buffer_get_base(buffer)), ggml_backend_buffer_name(buffer),
            ggml_backend_buffer_get_size(buffer), (size_t) ((char *) addr + ggml_backend_buffer_get_alloc_size(buffer, tensor) - (char *) ggml_backend_buffer_get_base(buffer)) - ggml_backend_buffer_get_size(buffer));
    }
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer) ||
        (char *) addr + ggml_backend_buffer_get_alloc_size(buffer, tensor) <=
        (char *) ggml_backend_buffer_get_base(buffer) + ggml_backend_buffer_get_size(buffer));

    tensor->buffer = buffer;
    tensor->data = addr;
    return ggml_backend_buffer_init_tensor(buffer, tensor);
}

static struct ggml_tensor * graph_copy_dup_tensor(struct ggml_hash_set hash_set, struct ggml_tensor ** node_copies,
    struct ggml_context * ctx_allocated, struct ggml_context * ctx_unallocated, struct ggml_tensor * src) {

    GGML_ASSERT(src != NULL);
    GGML_ASSERT(src->data && "graph must be allocated");

    size_t id = ggml_hash_insert(&hash_set, src);
    if (id == GGML_HASHSET_ALREADY_EXISTS) {
        return node_copies[ggml_hash_find(&hash_set, src)];
    }

    struct ggml_tensor * dst = ggml_dup_tensor_layout(src->data && !src->view_src ? ctx_allocated : ctx_unallocated, src);
    // fork: ggml_dup_tensor_layout gathers a gappy tensor (the scheduler's copies between cards). This copy keeps the source's memory layout: a view shares its parent's bytes, and
    // without its strides the unit tests' CPU reference read a stridden id view as contiguous (360 false failures of MUL_MAT_ID with n_used < n_mats).
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        dst->nb[i] = src->nb[i];
    }
    if (src->view_src != NULL) {
        dst->view_src = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, src->view_src);
        dst->view_offs = src->view_offs;
    }
    dst->op = src->op;
    dst->flags = src->flags;
    memcpy(dst->op_params, src->op_params, sizeof(dst->op_params));
    ggml_set_name(dst, src->name);

    // copy src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        dst->src[i] = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, s);
    }

    node_copies[id] = dst;
    return dst;
}

static void graph_copy_init_tensor(struct ggml_hash_set * hash_set, struct ggml_tensor ** node_copies, bool * node_init, struct ggml_tensor * src) {
    size_t id = ggml_hash_find(hash_set, src);
    if (node_init[id]) {
        return;
    }
    node_init[id] = true;

    struct ggml_tensor * dst = node_copies[id];
    if (dst->view_src != NULL) {
        graph_copy_init_tensor(hash_set, node_copies, node_init, src->view_src);
        enum ggml_status status = ggml_backend_view_init(dst);
        GGML_ASSERT(status == GGML_STATUS_SUCCESS);
    }
    else {
        ggml_backend_tensor_copy(src, dst);
    }

    // init src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        graph_copy_init_tensor(hash_set, node_copies, node_init, s);
    }
}

struct ggml_backend_graph_copy ggml_backend_graph_copy(ggml_backend_t backend, struct ggml_cgraph * graph) {
    GGML_ASSERT(graph);
    struct ggml_hash_set hash_set = ggml_hash_set_new(graph->visited_hash_set.size);
    struct ggml_tensor ** node_copies = (ggml_tensor **) calloc(hash_set.size, sizeof(node_copies[0])); // NOLINT
    bool * node_init = (bool *) calloc(hash_set.size, sizeof(node_init[0]));

    struct ggml_init_params params = {
        /* .mem_size   = */ ggml_tensor_overhead()*hash_set.size + ggml_graph_overhead_custom(graph->size, false),
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ true
    };

    struct ggml_context * ctx_allocated = ggml_init(params);
    struct ggml_context * ctx_unallocated = ggml_init(params);

    if (ctx_allocated == NULL || ctx_unallocated == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate context for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    // dup nodes
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, node);
    }

    // allocate nodes
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx_allocated, backend);
    if (buffer == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    //printf("copy buffer size: %zu MB\n", ggml_backend_buffer_get_size(buffer) / 1024 / 1024);

    // copy data and init views
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_init_tensor(&hash_set, node_copies, node_init, node);
    }

    // build graph copy
    struct ggml_cgraph * graph_copy = ggml_new_graph_custom(ctx_allocated, graph->size, false);
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct ggml_tensor * node_copy = node_copies[ggml_hash_find(&hash_set, node)];
        graph_copy->nodes[i] = node_copy;
    }
    graph_copy->n_nodes = graph->n_nodes;

    ggml_hash_set_free(&hash_set);
    free(node_copies);
    free(node_init);

    return {
        /* .buffer           = */ buffer,
        /* .ctx_allocated    = */ ctx_allocated,
        /* .ctx_unallocated  = */ ctx_unallocated,
        /* .graph            = */ graph_copy,
    };
}

void ggml_backend_graph_copy_free(struct ggml_backend_graph_copy copy) {
    ggml_backend_buffer_free(copy.buffer);
    ggml_free(copy.ctx_allocated);
    ggml_free(copy.ctx_unallocated);
}

bool ggml_backend_compare_graph_backend(ggml_backend_t backend1, ggml_backend_t backend2, struct ggml_cgraph * graph, ggml_backend_eval_callback callback, void * user_data, struct ggml_tensor const * const * test_nodes, size_t num_test_nodes) {
    struct ggml_backend_graph_copy copy = ggml_backend_graph_copy(backend2, graph);
    if (copy.buffer == NULL) {
        return false;
    }

    struct ggml_cgraph * g1 = graph;
    struct ggml_cgraph * g2 = copy.graph;

    assert(g1->n_nodes == g2->n_nodes);

    if (num_test_nodes != 0) {
        GGML_ASSERT(test_nodes);
        // Compute the whole graph and only test the output for specific tensors
        ggml_backend_graph_compute(backend1, g1);
        ggml_backend_graph_compute(backend2, g2);

        bool verified = false;
        for (int i = 0; i < g1->n_nodes; i++) {
            for (size_t j = 0; j < num_test_nodes; ++j) {
                if (g1->nodes[i] == test_nodes[j]) {
                    callback(i, g1->nodes[i], g2->nodes[i], user_data);
                    verified = true;
                }
            }
        }
        GGML_ASSERT(verified);
    } else {
        for (int i = 0; i < g1->n_nodes; i++) {
            struct ggml_tensor * t1 = g1->nodes[i];
            struct ggml_tensor * t2 = g2->nodes[i];

            assert(t1->op == t2->op && ggml_are_same_layout(t1, t2));

            struct ggml_cgraph g1v = ggml_graph_view(g1, i, i + 1);
            struct ggml_cgraph g2v = ggml_graph_view(g2, i, i + 1);

            ggml_backend_graph_compute(backend1, &g1v);
            ggml_backend_graph_compute(backend2, &g2v);

            if (ggml_is_view_op(t1->op)) {
                continue;
            }

            // compare results, calculate rms etc
            if (!callback(i, t1, t2, user_data)) {
                break;
            }
        }
    }
    ggml_backend_graph_copy_free(copy);

    return true;
}

// CPU backend - buffer

static void * ggml_backend_cpu_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    uintptr_t data = (uintptr_t)buffer->context;

    // align the buffer
    if (data % TENSOR_ALIGNMENT != 0) {
        data = GGML_PAD(data, TENSOR_ALIGNMENT);
    }

    return (void *)data;
}

static void ggml_backend_cpu_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_aligned_free(buffer->context, buffer->size);
}

static void ggml_backend_cpu_buffer_memset_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memset((char *)tensor->data + offset, value, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy((char *)tensor->data + offset, data, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy(data, (const char *)tensor->data + offset, size);

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cpu_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(src);
    if (ggml_backend_buffer_is_host(src->buffer)) {
        memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    memset(buffer->context, value, buffer->size);
}

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_i = {
    /* .free_buffer     = */ ggml_backend_cpu_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_from_ptr_i = {
    /* .free_buffer     = */ NULL, // ptr is not owned by the buffer, so it does not need to be freed
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

// CPU backend buffer type

// this buffer type is defined here to make it available to all backends

static const char * ggml_backend_cpu_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_cpu_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * data = ggml_aligned_malloc(size);

    if (data == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer of size %zu\n", __func__, size);
        return NULL;
    }

    return ggml_backend_buffer_init(buft, ggml_backend_cpu_buffer_i, data, size);
}

static size_t ggml_backend_cpu_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return TENSOR_ALIGNMENT;

    GGML_UNUSED(buft);
}

static bool ggml_backend_cpu_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return true;

    GGML_UNUSED(buft);
}

ggml_backend_buffer_type_t ggml_backend_cpu_buffer_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name            = */ ggml_backend_cpu_buffer_type_get_name,
            /* .alloc_buffer        = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size      = */ NULL, // defaults to ggml_nbytes
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

static const char * ggml_backend_cpu_buffer_from_ptr_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU_Mapped";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_t ggml_backend_cpu_buffer_from_ptr_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name            = */ ggml_backend_cpu_buffer_from_ptr_type_get_name,
            /* .alloc_buffer        = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size      = */ NULL, // defaults to ggml_nbytes
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

ggml_backend_buffer_t ggml_backend_cpu_buffer_from_ptr(void * ptr, size_t size) {
    GGML_ASSERT((uintptr_t)ptr % TENSOR_ALIGNMENT == 0 && "buffer pointer must be aligned");
    return ggml_backend_buffer_init(ggml_backend_cpu_buffer_from_ptr_type(), ggml_backend_cpu_buffer_from_ptr_i, ptr, size);
}
