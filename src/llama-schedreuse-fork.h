#pragma once
// fork: may a re-reserve keep the context's scheduler? A new scheduler drops its compute buffers, and the CPU one is pinned host memory: Muse Glimmer
// 1.5 (two cards, pipeline parallel, no expert cache) freed and pinned 3.1 + 1.0 GiB again at its first request's reserve, 0.85 s of a 1.0 s prompt
// (2026-12-19, gdb: decode -> sched_reserve -> sched_new). A kept scheduler keeps its buffers; the allocator grows one only when a graph needs more.
// It must be rebuilt when its shape changes: the pipeline copies (parallel), op offload, or a graph larger than its hash set (max_nodes).
// tests/test-sched-reuse-fork.cpp
#include <cstddef>

static inline bool sched_reusable(bool have, bool parallel_old, bool parallel_new, bool offload_old, bool offload_new, size_t nodes_old, size_t nodes_new) {
    return have && parallel_old == parallel_new && offload_old == offload_new && nodes_new <= nodes_old;
}
