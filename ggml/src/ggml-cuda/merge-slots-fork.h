// The merges of a recorded token (ggml_cuda_ar_merge_recorded_fork): two cards add their halves of a tensor through pinned RAM. A replay repeats every argument of a kernel, so each
// card counts its merges itself: merge t of one card belongs to merge t of the other, both run the same ones in the same order. Tested by tests/test-merge-slots-fork.cpp (no GPU).
#pragma once

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP__)
#define GGML_MERGE_FN_FORK __host__ __device__
#else
#define GGML_MERGE_FN_FORK
#endif

// the data slot of merge t: two in turn. A card writes merge t + 2 over merge t only after it saw t + 1 of the other card, which had read t before it raised that
GGML_MERGE_FN_FORK static inline int ggml_cuda_merge_slot(int t) { return t & 1; }

// has the other card written merge t? One word a block serves every merge: the other card may have raised t + 1 before this one looked, so "equal" would wait for ever
GGML_MERGE_FN_FORK static inline bool ggml_cuda_merge_there(int arrived, int t) { return (int) ((unsigned) arrived - (unsigned) t) >= 0; }
