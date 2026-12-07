#pragma once
// fork: the size a big cross-card copy crosses in (ggml_cuda_xstage_copy). Pure: tests/test-xstage-piece-fork.cpp.
// bug-log #470 (class pool-owner, host side): each ring slot grew to the largest hand-off (Kimi K3.1 13k: 462 -> 924 MiB, Ergo: 1984 MiB blocks, 10 GiB
// pinned in all) beside a RAM pool that holds the rest of the RAM; run.py's RAM guard killed the servers. The rule:
//   no RAM pool (unit 0)            : the whole tensor, as before (the RAM is not held by a pool: nothing to protect)
//   every slot's block fits it      : the whole tensor (no new pin)
//   else                            : a new pin takes at most the RAM left over the floor, split over the ring's slots of the pair, never below
//                                     the pool's block (an expert slice of this model) nor below what every slot holds already
// n: bytes of the tensor, ring_max: the smallest block over the ring's slots (0: a slot holds none; the ring turns slots, a busy block is not borrowed), unit: the RAM pool's largest block (0: no pool), room: RAM available over the
// floor, slots: blocks of the pair's rings (both directions). Returns the piece (n: no split).
#include <algorithm>
#include <cstddef>
static inline size_t xstage_piece(size_t n, size_t ring_max, size_t unit, size_t room, size_t slots) {
    if (unit == 0 || n <= ring_max) { return n; }
    const size_t cap = std::max({ unit, ring_max, room / std::max<size_t>(1, slots) });
    return std::min(n, cap);
}
