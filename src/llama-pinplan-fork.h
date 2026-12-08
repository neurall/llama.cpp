#pragma once
// fork: which expert tensors the loader leaves to the RAM pool (--moe rampool, llama-model-loader.cpp) and which it pins. On this line the pool takes the
// experts of a model past the pin budget (rampool && model > budget); fc42c5a96e's pin plan (the pool for every MoE model) is not here.
// test: tests/test-pinplan-fork.cpp
#include <cstring>

// does the loader leave this tensor to the RAM pool (read by the pool from the file), or pin it? pool: the pool takes the experts (rampool on, the model
// past the budget). Every expert tensor goes to the pool, except a fused gate_up expert tensor that fits the pin budget: the expert cache splits its rows
// into gate and up halves in place (gate_up_split_layer), and a mapped tensor cannot be written, so with the pool it ran with no cache at all (Inkling 2
// Mini on W10: 30 i/s, 13 o/s instead of 55 i/s, 20+ o/s, 2026-11-27).
// 2026-11-30: a fused gate_up goes to the pool too. The cache splits a mapped one into gate and up views of the file (gate_up_split_layer: each half's
// experts read from the file by stride 2 x half, the RAM pool keyed the same way), so pinning it in tensor order is no longer needed. It took 8.68 GiB
// of an Inkling W10 pin budget of 8.4-12.7 and left the pool 0.05-4 GiB: the hot experts by heat lost to the fused tensor by position (user: no mmap reads).
// only the expert weight tensors: their small companions (Inkling 2's per-expert ".scale", 512 B) are read whole as host bytes (the cache's device copy,
// the bell pool's CPU misses); with no mapping a pooled one had no bytes and the cache's start segfaulted reading it (2026-11-30)
static inline bool pin_plan_fork_pool_tensor(const char * name, bool pool, bool fits_pin) {
    (void) fits_pin;
    const char * e = strstr(name, "_exps");
    return pool && e != nullptr && strstr(e, ".scale") == nullptr && strstr(e, "_scale") == nullptr;
}

// how the pin budget splits between the loader and the RAM pool: the loader's walk (llama-model-loader.cpp, select buft) over the host tensors in tensor
// order, with the rule above; the pool gets the rest (rp_start_want: pin budget - pinned by the loader). model: the model file's bytes
struct pin_plan_fork_split_t { size_t loader, pool; };
static inline pin_plan_fork_split_t pin_plan_fork_split(const char * const * names, const size_t * bytes, int n, bool rampool, size_t model, size_t budget) {
    size_t used = 0;
    for (int i = 0; i < n; ++i) {
        const bool fits = used + bytes[i] <= budget;
        if (!pin_plan_fork_pool_tensor(names[i], rampool && model > budget, fits) && fits) { used += bytes[i]; }
    }
    return { used, budget - used };
}

// The loader's freeze guard (llama-model-loader.cpp): pinned memory above RAM - keep froze a 125 GiB machine. It cuts what the loader itself pins. With the
// RAM pool on, the pool starts at min(the budget less what the loader pinned, RAM available less the floor) and every grow checks RAM available again
// (rp_start_pick, rp_grow_cap): measured, so the guard's cut must not reach it. It did: the budget option was rewritten, and under --moe sim-ram the
// guard's RAM is the machine's less the hold, a hold taken from PC1's RAM available at the start (page cache, other processes): Qwen4 8 GB pool start
// 15.6 GiB on one run, 14.3 GiB on the next (bug-log 49), request 2 decode 85 against 70 o/s. Returns the cut for the loader's own pin (*opt_out: the
// budget the option keeps; the asked one when the pool sizes itself).
static inline size_t pin_plan_fork_guard(size_t budget, size_t total, size_t keep, bool pool_sizes, size_t * opt_out) {
    const size_t cut = total > keep && budget > total - keep ? total - keep : budget;
    if (opt_out) { *opt_out = pool_sizes ? budget : cut; }
    return cut;
}
