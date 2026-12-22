#pragma once
// fork: checks on the size of a pass's graph, pure (tests/test-graphcheck-fork.cpp).

#include <cstddef>
#include <cstdint>

// A pass-size probe that asks for far more per token than the context's first reserve (the plain call's graph, which also holds the staged experts as inputs, so
// a prompt pass's graph is no bigger) holds a tensor that lives too long: 2026-11-14, GLM two-card dense split, first reserve 8201 MiB at 16384 tokens on CUDA0,
// the probe 58347 MiB at the same size (every expert layer's card chain in the graph with no reader); passes were capped at 3776 tokens.
// The first reserve's bytes scale through the origin (as the free-VRAM cut reads them); 512 MiB of slack keeps small passes with their fixed part clear.
inline bool llama_graph_jump_fork(size_t base_bytes, uint32_t base_tokens, size_t probe_bytes, uint32_t probe_tokens) {
    if (base_bytes == 0 || base_tokens == 0 || probe_tokens == 0) {
        return false;   // no first reserve to hold it against
    }
    // a pass no larger than the first reserve's may hold all of its bytes as a fixed part (through the origin would flag a graph with a big fixed part:
    // Llama 4 dense split, CUDA0, 14048 MiB at 512 tokens against 33831 MiB at 16384, 2026-12-19), plus its own tokens' share once more: the first
    // reserve runs before the expert cache starts, and a probe after it also holds the cache's expert-split shadow (GLM-5.3 3.5-bit, CUDA0: 7011 MiB
    // against 6336 MiB at 16384 tokens, the same in every build since 12-18). At the reserve's own size both rules give twice its bytes.
    const double at = (double) base_bytes * probe_tokens / base_tokens;
    if (probe_tokens <= base_tokens) {
        return (double) probe_bytes > (double) base_bytes + at + 512.0 * 1048576.0;
    }
    return (double) probe_bytes > 2.0 * at + 512.0 * 1048576.0;
}
