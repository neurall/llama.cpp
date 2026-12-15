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

// The RAM pool's threaded grow (llama-moecache-fork.cpp, the resize between requests) against a prompt pass's give (llama_moe_cache_rp_give_fork): the grow
// first waits for card room for its page tables (a lend on the decode thread applies it), then pins. A give used to return nothing while any grow ran (W10
// Qwen3.8 14k request 2: a pass cut from 3776 to 32 tokens for 20 minutes). Phases: none, waiting for room, pinning, cancelled. The give cancels a grow that
// waits for room (nothing pinned yet) and waits for one that pins (it ends on its own); exactly one of the two transitions out of "waiting for room" wins.
enum { RP_GROW_NONE = 0, RP_GROW_ROOM = 1, RP_GROW_PIN = 2, RP_GROW_CANCEL = 3 };
static inline bool rp_grow_begin_pin(std::atomic<int> & st) { int w = RP_GROW_ROOM; return st.compare_exchange_strong(w, RP_GROW_PIN); }   // the grow thread, after its room wait
static inline bool rp_grow_cancel(std::atomic<int> & st)    { int w = RP_GROW_ROOM; return st.compare_exchange_strong(w, RP_GROW_CANCEL); }   // the give
