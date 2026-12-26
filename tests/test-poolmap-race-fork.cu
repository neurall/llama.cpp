// fork: the pool map's alloc kernel with a delay behind every barrier: some warps run on at once, others wait up to some thousand cycles. A shared value that is
// read behind a barrier and written by a faster thread before a slow one has read it (a missing barrier) then goes wrong in every run. Without the delay
// test-poolmap-cuda-fork saw it only while other programs used the card (red 37 times, green alone, 2026-12-26): four barriers were missing.
// Compiled with the kernel's source, not against the library: the delay is in its barriers
#include <cuda_runtime.h>
#include <cub/cub.cuh>
static __device__ __forceinline__ void pm_sync_then_delay() {
    __syncthreads();
    const unsigned t0 = (unsigned) clock(), h = ((threadIdx.x >> 5) + 1u) * 2654435761u ^ (t0 * 40503u);
    if ((h >> 13 & 7u) == 0) { const unsigned d = 500u + (h >> 17 & 2047u); while ((unsigned) clock() - t0 < d) { } }
}
#define __syncthreads() pm_sync_then_delay()
#define main pm_reference_test
#include "test-poolmap-cuda-standalone.cu"
#undef main

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { printf("no CUDA card: skipped\n"); return 0; }
    int bad = 0;
    for (int sizes : { 3, 5 }) {               // every size with a list, and more sizes than lists
        for (const char * scan : { "", "1" }) {   // the size lists (the server's path), and the scan for every request
            if (*scan) { setenv("PM_NO_SORT", scan, 1); } else { unsetenv("PM_NO_SORT"); }
            g_sizes = sizes;
            printf("== %d sizes, %s\n", sizes, *scan ? "scan" : "lists");
            bad += pm_reference_test();
        }
    }
    return bad != 0;
}
