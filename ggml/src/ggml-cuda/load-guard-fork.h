#pragma once
// fork: when the kernel-load guard stops a graph (ggml-cuda.cu ggml_cuda_kernel_load_guard_fork). Pure, unit-tested in tests/test-oomretry-fork.cpp.
// It stops a graph only before any non-CPU split of the call ran: the call then goes back as never run. Once a split ran, the call cannot be taken
// back on a memory that cannot remove part of a call (a recurrent or short-conv state): Inkling on W10, a 4-token call stopped at a later split
// failed with "Compute error" (HTTP 500). There the graph runs on; a real out-of-memory still comes back as CUDA's own memory (fit -1).
#include <cstddef>

static inline bool ggml_cuda_load_guard_trips(size_t free_b, size_t need_b, int trips_before, int splits_ran) {
    return free_b < need_b && trips_before < 4 && splits_ran == 0;
}
