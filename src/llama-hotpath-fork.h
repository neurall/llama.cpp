#pragma once
// fork: slow OS calls counted when they run inside a decode layer's host work (the bell thread's bell_serve, a bell pool worker's rows).,
// the 8 GB laptop Qwen4 14k: a read of the commit left (host_room_fork: GlobalMemoryStatusEx, a job query, a registry read, FindFirstFileA on the page
// file, GetDiskFreeSpaceExA) and a std::thread a miss sat in bell_pool_serve, 25-30 layers a token: host chain 366 us a layer against 81-188 us without
// them, decode 40 o/s against 48-53. On Linux the same read is one /proc/meminfo parse and the two-card machine has few misses, so no row there showed it.
// hot_scope: this thread is inside a layer's host work. hot_slow(name): a slow call is about to run; counted when in a scope, and with
// --moe hot-strict=1 the process ends there with the call's name (a row that sets it fails). hot_exempt: a slow call that belongs there (a miss whose
// weights come from the drive: the read costs milliseconds), counted apart.
// shortcut: only calls that carry a hot_slow() tag are seen (host_room_fork, mem_available_bytes, the bell's fetch threads and file reads); a new OS
// call needs its tag. Upgrade to a syscall count per layer (ETW / perf) if an untagged one ever costs a row again.
// test: tests/test-hotpath-fork.cpp

#include <atomic>
#include <cstdio>
#include <cstdlib>

struct hot_state_fork { int depth = 0; int exempt = 0; };
inline thread_local hot_state_fork t_hot_fork;
inline std::atomic<long long>    g_hot_slow_fork{0};      // slow calls inside a scope, not exempt
inline std::atomic<long long>    g_hot_exempt_fork{0};    // slow calls inside an exempt scope
inline std::atomic<const char *> g_hot_first_fork{nullptr};   // the first counted call's name
inline std::atomic<bool>         g_hot_strict_fork{false};

struct hot_scope  { hot_scope()  { ++t_hot_fork.depth; }  ~hot_scope()  { --t_hot_fork.depth; } };
struct hot_exempt { const bool on; explicit hot_exempt(bool b = true) : on(b) { if (on) { ++t_hot_fork.exempt; } } ~hot_exempt() { if (on) { --t_hot_fork.exempt; } } };

// true: this call was counted (inside a scope, not exempt)
inline bool hot_slow(const char * what) {
    if (t_hot_fork.depth <= 0) { return false; }
    if (t_hot_fork.exempt > 0) { g_hot_exempt_fork.fetch_add(1, std::memory_order_relaxed); return false; }
    g_hot_slow_fork.fetch_add(1, std::memory_order_relaxed);
    const char * none = nullptr;
    g_hot_first_fork.compare_exchange_strong(none, what);
    if (g_hot_strict_fork.load(std::memory_order_relaxed)) {
        fprintf(stderr, "hot path: %s called inside a decode layer's host work (--moe hot-strict=1)\n", what);
        fflush(stderr);
        abort();
    }
    return true;
}
