#pragma once
// fork: who holds the pool bytes a write reaches, for the pool guard (--moe guard=1|2, debug: guard_dma, guard_split_cb and guard_owners in
// src/llama-moecache-fork.cpp). Pure, over the pool types and owner codes of llama-poolalloc-fork.h. test: tests/test-pool-fork.cpp (test_regress_guard_owner)
#include "llama-poolalloc-fork.h"

// The block that holds the bytes at pool offset `at` now. A class's grid runs from its home on over the next classes' bytes (--moe staging=0, the ring), and a byte
// has one holder at a time: of the classes whose grid covers it, the one whose block there is not -4 (a claim, a lend or the zone makes every other class's block
// over its bytes -4, poolx_take_bytes). segs: one per class (pcls, base, B; their n is the home only), grid_n(class): the blocks of its grid, owner(class, block):
// its owner now. pcls -1: no grid covers `at`; own -4: no class holds the bytes (the first block over them is returned).
// Until 2026-11-30 the guard looked in the homes only: layer 2's ring uploads into the class 1 grid blocks it had claimed over class 0's home were judged by class
// 0's blocks there (-4, and their ends): "writes into expert block 947 of class 0, which is of no layer", "across the end of expert block 947" (bootbatch-s8-f16-full).
struct poolg_hit { int32_t pcls = -1, b = -1, own = -4; size_t lo = 0, hi = 0; };   // block b of class pcls, its bytes [lo, hi), its owner
template <class SEGS, class GN, class OWN> static poolg_hit poolg_block_at(const SEGS & segs, GN grid_n, OWN owner, size_t at) {
    poolg_hit h;
    for (const auto & sg : segs) {
        if (sg.B == 0 || at < sg.base || (at - sg.base) / sg.B >= (size_t) grid_n(sg.pcls)) { continue; }
        const int32_t b = (int32_t) ((at - sg.base) / sg.B), o = owner(sg.pcls, b);
        if (h.pcls < 0 || o != -4) { h = { sg.pcls, b, o, sg.base + (size_t) b * sg.B, sg.base + (size_t) (b + 1) * sg.B }; }
        if (o != -4) { break; }
    }
    return h;
}
// A block an upload may write: a layer's (>= 0) or a stream shadow's (<= POOLX_SHADOW0: a layer's chunk or an expert split's part, for one pass; its copies go
// through a same-class layer's views and carry that layer's name). Until 2026-11-30 a shadow's block counted as no layer's: the chunk shadows' copies read
// "moe_cache_up.0 writes into expert block 801 of class 0, which is of no layer" (bootbatch-s8-f16-sim, a layer in 4 chunks).
static inline bool poolg_expert_owner(int32_t own) { return own >= 0 || own <= POOLX_SHADOW0; }
