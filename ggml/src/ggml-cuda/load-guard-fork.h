#pragma once
// fork: when the kernel-load guard stops a graph (ggml-cuda.cu ggml_cuda_kernel_load_guard_fork). Pure, unit-tested in tests/test-oomretry-fork.cpp.
// It stops a graph only before any non-CPU split of the call ran: the call then goes back as never run. Once a split ran, the call cannot be taken
// back on a memory that cannot remove part of a call (a recurrent or short-conv state): Inkling on W10, a 4-token call stopped at a later split
// failed with "Compute error" (HTTP 500). There the graph runs on; a real out-of-memory still comes back as CUDA's own memory (fit -1).
#include <cstddef>
#include <cstdint>
#include <vector>

static inline bool ggml_cuda_load_guard_trips(size_t free_b, size_t need_b, int trips_before, int splits_ran) {
    return free_b < need_b && trips_before < 4 && splits_ran == 0;
}

// The recorded CUDA graph to drop next while the card is short of memory: the one unused for the longest time. used_at: a time for each graph, -1: not to be
// dropped (the graph about to run, or one without executables). -1: enough is free, or none is left
static inline int ggml_cuda_graph_drop_pick(size_t free_b, size_t want_b, const std::vector<int64_t> & used_at) {
    if (free_b >= want_b) { return -1; }
    int best = -1;
    for (int i = 0; i < (int) used_at.size(); ++i) {
        if (used_at[i] >= 0 && (best < 0 || used_at[i] < used_at[best])) { best = i; }
    }
    return best;
}
