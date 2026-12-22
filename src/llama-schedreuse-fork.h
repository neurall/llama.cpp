#pragma once
// fork: may a re-reserve keep the context's scheduler? A new scheduler drops its compute buffers, and the CPU one is pinned host memory: Muse Glimmer
// 1.5 (two cards, pipeline parallel, no expert cache) freed and pinned 3.1 + 1.0 GiB again at its first request's reserve, 0.85 s of a 1.0 s prompt
// (2026-12-19, gdb: decode -> sched_reserve -> sched_new). A kept scheduler keeps its buffers; the allocator grows one only when a graph needs more.
// It must be rebuilt only when its shape changes: the pipeline copies (parallel) or op offload. A larger graph is no reason: the scheduler grows its
// hash set and node arrays itself (ggml_backend_sched_fit_graph). Rebuilding for one aborted every draft that shares the target's compute buffers
// (LLAMA_SHARE_COMPUTE_BUFFERS=1: a scheduler with children may not be replaced, GGML_ASSERT in sched_new), Qwen3.8 DSpark and Qwen4 MTP, 2026-12-19.
// tests/test-sched-reuse-fork.cpp

static inline bool sched_reusable(bool have, bool parallel_old, bool parallel_new, bool offload_old, bool offload_new) {
    return have && parallel_old == parallel_new && offload_old == offload_new;
}
