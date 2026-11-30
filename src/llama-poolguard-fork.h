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
// A ring copy (cs_copy) of the entry at pass position q of pass `pass` begins on the card after the host queued it, and the host does not wait for it: once the host has
// marked that entry done (q below the link's done mark of the same pass, or its pass is over), the ring may have handed its blocks on (cls_claimable: a done entry's
// blocks go to a later entry, whose copies queue behind this one on the ring stream and wait for the entry's done event), so the owners the host has by then say nothing
// about this copy; cs_copy checked them when it queued it. Until then its blocks stay in flight and must still be its own.
// W10 4060 Qwen3.8 14k, 2026-11-30: a class 0 entry's slices (layer 0's views) began 9-43 ms after their queueing, when layer 2's entry already held class 1 grid blocks over them
// ("across the end of expert block 270 of class 1 ... L2 e24", "another class's bytes"), 64 lines with no INV line (no claim took a block still in flight).
static inline bool poolg_ring_handed_on(uint32_t pass, size_t q, uint32_t pass_now, size_t done_now) { return pass != pass_now || q < done_now; }
// What is wrong with a copy into [lo, hi) outside the lend and the zone, h: the block that holds lo now. A handed-on ring copy: only a lend, the zone or CUDA's room
// over its bytes is not the ring's own hand-off (a later entry's block, or no holder: both queue behind it).
enum poolg_why { POOLG_OK, POOLG_NO_BLOCK, POOLG_NOT_EXPERT, POOLG_PAST_END };
static inline poolg_why poolg_copy_why(const poolg_hit & h, size_t hi, bool handed_on) {
    if (h.pcls < 0)                 { return POOLG_NO_BLOCK; }
    if (handed_on)                  { return h.own == -2 || h.own == -3 || h.own == POOLX_ROOM ? POOLG_NOT_EXPERT : POOLG_OK; }
    if (!poolg_expert_owner(h.own)) { return POOLG_NOT_EXPERT; }
    return hi > h.hi ? POOLG_PAST_END : POOLG_OK;
}
