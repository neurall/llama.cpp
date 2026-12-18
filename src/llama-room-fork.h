#pragma once
// fork: CUDA's room before anything can load a kernel (src/llama-moecache-fork.cpp: the pool's start, "CUDA's room from the start", and room_lend at a lend).
// A kernel loads on its first use (lazy loading): at a graph's first run, and before that already when its scratch is planned (alias_scratch: the backend
// picks each node's kernel and queries it as a real call does; flash attention: cudaFuncSetAttribute, cudaOccupancyMaxActiveBlocksPerMultiprocessor).
// The plan runs outside a graph, where an out-of-memory aborts (ggml_cuda_error), and a load that fails breaks its kernel for good anyway. So the VRAM a
// load takes comes from the pool, lent before: CUDA gets the whole tail area (what every kernel of the build takes, measured by the probe processes, plus
// the page tables of the pins still to come: the area was sized from both) at the pool's start, where nothing is seen yet, and again at the lend of a
// shape class not seen yet, before its plan; the free VRAM beside the pool is never counted on. Until 2026-11-26 the start gave the pins' share only and
// the lend grew the room after the plan: Hy4's first call (the 2-token warmup) planned its flash attention with what the pins had left (4 MiB beside the
// pool) and aborted, "CUDA error: out of memory" at cudaFuncSetAttribute, at every micro-batch the start retried. 11-24 ran because that kernel fit then.
// test: tests/test-room-fork.cpp

#include "llama-poolalloc-fork.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>

// The room's first byte before a step that may load kernels: the block edge at or below tail_real - room_max (the whole tail area) for a shape class not
// seen yet, else what is asked already (want). A room that is enough already gets no extra block; the room only grows here (a call gives back what CUDA
// did not take, llama_moe_cache_vram_watch_fork).
static inline size_t room_lo_before_plan(size_t want, bool seen, size_t vol_lo, size_t tail_real, size_t room_max, size_t base, size_t step) {
    if (seen || room_max == 0) { return want; }
    return std::min(want, poolx_room_edge_down(tail_real - std::min(tail_real, room_max), vol_lo, tail_real, base, step));
}

// The tail area after the preheat (the real calls of every shape the run uses, before request 1): what CUDA holds once their kernels and CUDA graphs are
// loaded, plus the most one shape's first run grew CUDA's use (a shape the preheat did not cover is as large again at most), at least one block, in whole
// blocks of `step`, never more than the area the probe gave. The probe's area is every kernel of the build (W10 Qwen3.8: 961 MiB kept, CUDA held 38,
// 2026-12-15); the rest goes back to the lend, the KV zone and the cache. step 0 (no blocks): the area stays.
static inline size_t room_area_after_preheat(size_t held, size_t grow_max, size_t area, size_t step) {
    if (step == 0) { return area; }
    return std::min(area, poolx_up(held + std::max(grow_max, step), step));
}

// The least prompt shape: the first token count whose class (poolx_room_class) lies past the classes up to 128 (exact, then steps of 8).
static inline int64_t room_least_prompt_n() { int64_t n = 1; while (poolx_room_class(n) <= 128) { ++n; } return n; }
// The preheat's call sizes, each twice (a class is seen after two calls, poolx_room_after_call): the least prompt shape when the micro-batch reaches it,
// then 2 tokens (the probe decode ran it once) and 1. Ends on a decode call: the VRAM watch shrinks the tail area after a decode call.
static inline std::vector<int32_t> room_preheat_sizes(uint32_t n_ubatch) {
    std::vector<int32_t> v;
    const int64_t p = room_least_prompt_n();
    if (p <= (int64_t) n_ubatch) { v.insert(v.end(), { (int32_t) p, (int32_t) p }); }
    v.insert(v.end(), { 2, 1, 1 });
    return v;
}
// The tail area may shrink once every class the preheat ran is seen (each twice: kernels and CUDA graphs loaded); classes met later do not hold it back.
static inline bool room_preheat_ready(const std::vector<int64_t> & preheat, const std::vector<int64_t> & seen) {
    return !preheat.empty() && std::all_of(preheat.begin(), preheat.end(), [&](int64_t c) { return std::find(seen.begin(), seen.end(), c) != seen.end(); });
}

// The RAM pool's size has one owner (llama-moecache-fork.cpp rp_size_change: every grow, repay, loan, give and shrink holds mu). The resize between requests
// grows on a thread of its own: it first waits for card room for its page tables (a lend on the decode thread applies it), then pins holding mu. A prompt
// pass's give or a repay takes mu: a grow that pins makes it wait (it ends on its own), a grow still waiting for room is told to pin nothing (want 0).
// Was flags (a phase atomic, a "growing" flag spun on, checked and then acted on): the floor guard, the bell room and two hooks shrank beside a pinning grow.
struct rp_owner {
    std::mutex              mu;
    std::condition_variable cv;              // a grow thread's end
    std::atomic<size_t>     want{0};         // bytes the grow thread may still pin (written under mu)
    std::atomic<bool>       growing{false};  // a grow thread exists (written under mu; read without it only by checks that skip work)
};
// a resize starts a grow thread of `want` bytes: false when one runs already
static inline bool rp_owner_grow_start(rp_owner & o, size_t want) {
    std::lock_guard<std::mutex> lk(o.mu);
    if (o.growing.load()) { return false; }
    o.want.store(want); o.growing.store(true);
    return true;
}
// the grow thread after its room wait: mu taken (held while it pins); what it may pin, 0 when a give or a repay took the RAM first
static inline size_t rp_owner_grow_pin(rp_owner & o, std::unique_lock<std::mutex> & lk) { lk = std::unique_lock<std::mutex>(o.mu); return o.want.load(); }
// a grow pins in steps of one chunk (mu held for one chunk's pin, then let go: a give or a repay waits at most that long, the hooks and the floor guard skip
// at most that long): after a step that added `added` bytes, what it may still pin (0: done, or a give took the RAM meanwhile); mu let go
static inline void rp_owner_grow_took(rp_owner & o, std::unique_lock<std::mutex> & lk, size_t added) {
    const size_t w = o.want.load();
    o.want.store(added >= w ? 0 : w - added);
    lk.unlock();
}
static inline void rp_owner_grow_end(rp_owner & o, std::unique_lock<std::mutex> & lk) { o.want.store(0); o.growing.store(false); lk.unlock(); o.cv.notify_all(); }
// a give or a repay: mu, after any pinning grow ended; *cancelled: a grow waiting for room was told to pin nothing
static inline std::unique_lock<std::mutex> rp_owner_take(rp_owner & o, bool * cancelled = nullptr) {
    std::unique_lock<std::mutex> lk(o.mu);
    const bool c = o.growing.load() && o.want.exchange(0) > 0;
    if (cancelled) { *cancelled = c; }
    return lk;
}
static inline void rp_owner_join(rp_owner & o) { std::unique_lock<std::mutex> lk(o.mu); o.cv.wait(lk, [&o] { return !o.growing.load(); }); }
