#pragma once
// fork: a fused gate_up expert tensor (ggml [n_embd, 2*n_ff, n_expert]: each expert's slab holds its gate rows, then its up rows; Inkling 2) de-interleaved
// in place into [every expert's gate rows][every expert's up rows]. Both halves are then contiguous tensors with a per-expert stride of one half, the layout
// the expert cache copies, uploads and sizes its slots by (nb[2]). src is a copy of the tensor's bytes, dst the tensor; half = one expert's gate (= up) bytes.
// Used by llama_moe_cache_init_fork (gate_up_split_layer). test: tests/test-gate-up-split-fork.cpp
#include <cstddef>
#include <cstdint>
#include <cstring>

static inline void gate_up_deinterleave_fork(uint8_t * dst, const uint8_t * src, int64_t n_expert, size_t half) {
    for (int64_t e = 0; e < n_expert; ++e) {
        memcpy(dst + (size_t) e * half,              src + (size_t) e * 2 * half,        half);   // gate rows of expert e
        memcpy(dst + (size_t) (n_expert + e) * half, src + (size_t) e * 2 * half + half, half);   // up rows of expert e, behind every gate
    }
}
