// The first CUDA-graph chunks of a ggml graph are short: the card starts sooner. Tested by tests/test-chunk-ramp-fork.cpp (no GPU).
//
// cuGraphLaunch returns when every kernel of its chunk is queued, and the card starts the chunk's first kernel only then. A first chunk of 512 nodes
// kept the card idle for 0.56 ms at the start of every decode call (CUPTI, Qwen3.8 + MTP draft, 2 x 3090, 2026-11-29: a launch call took 93 us and
// 2.85 us more a kernel launch, about 0.32 launches a node; from the first launch call to the first kernel 561 us; streams off: 401 us). Later chunks
// are launched while the card runs the chunk before them, so only the first ones cost idle time. A ramp of chunks that double up to the chunk size
// starts the card after one short launch and hides each next launch behind the chunk before it.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

struct ggml_cuda_ramp_cost {   // us
    double launch_base;       // a launch call, whatever its chunk holds
    double launch_per_node;   // more per ggml node of the chunk
    double run_per_node;      // the card's time per ggml node
};

// shortcut: the costs are the ones measured above, not this machine's, measure them per device (the launch calls' own times) when another card or driver shows a different best ramp
static inline ggml_cuda_ramp_cost ggml_cuda_ramp_cost_default() { return { 93.0, 2.85 * 0.32, 2.3 }; }

// nodes of chunk k (from 0) of a ramp that starts with `first` nodes: first, first, 2 first, 4 first ... up to chunk_size, so the ramp's chunks add up to
// one whole chunk and every later chunk starts where it would without the ramp. The stream plan is made per chunk (ggml-cuda.cu sp_chunk): chunks that
// doubled from the first (first, 2 first, 4 first: 128, 384, 896 ...) moved every later boundary by 128 nodes into other layers, and the Qwen4 8 GB decode
// lost the side-stream overlap of its hc kernels (27.9 against 28.6 o/s, rel_b18871, 2026-12-21)
static inline int ggml_cuda_ramp_len(int k, int first, int chunk_size) {
    if (chunk_size <= 0) { return 0; }
    int64_t len = std::max(1, std::min(first, chunk_size));
    for (int j = 1; j < k && len < chunk_size; ++j) { len *= 2; }
    return (int) std::min<int64_t>(len, chunk_size);
}

// when the card is done with a graph of n_nodes launched with that ramp (us from the first launch call): a chunk starts once its launch call is back
// and the chunk before it is done
static inline double ggml_cuda_ramp_finish(int first, int chunk_size, int n_nodes, const ggml_cuda_ramp_cost & c) {
    double host = 0.0, card = 0.0;
    for (int k = 0, at = 0; at < n_nodes; ++k) {
        const int len = std::min(ggml_cuda_ramp_len(k, first, chunk_size), n_nodes - at);
        if (len <= 0) { break; }
        host += c.launch_base + c.launch_per_node * len;
        card  = std::max(card, host) + c.run_per_node * len;
        at   += len;
    }
    return card;
}

// the first chunk's nodes: the power-of-two part of chunk_size with the earliest finish; a gain under 1 us is none, the longer first chunk (fewer
// CUDA graphs) stays. chunk_size itself: no ramp.
static inline int ggml_cuda_ramp_first(int chunk_size, int n_nodes, const ggml_cuda_ramp_cost & c) {
    if (chunk_size <= 0) { return chunk_size; }
    int    best   = chunk_size;
    double t_best = ggml_cuda_ramp_finish(chunk_size, chunk_size, n_nodes, c);
    for (int f = chunk_size / 2; f >= 16; f /= 2) {
        const double t = ggml_cuda_ramp_finish(f, chunk_size, n_nodes, c);
        if (t < t_best - 1.0) { best = f; t_best = t; }
    }
    return best;
}

// the chunks of a graph made of pieces that stay whole (a card's nodes between two merges with the other card): the number of pieces up to each chunk's end. A chunk ends with the
// first piece that reaches the ramp's length
static inline std::vector<int> ggml_cuda_ramp_cuts(const std::vector<int> & nodes, int first, int chunk_size) {
    std::vector<int> cuts;
    int64_t len = 0;
    for (size_t i = 0; i < nodes.size(); ++i) {
        len += nodes[i];
        const int want = ggml_cuda_ramp_len((int) cuts.size(), first, chunk_size);
        if (i + 1 == nodes.size() || (want > 0 && len >= want)) { cuts.push_back((int) i + 1); len = 0; }
    }
    return cuts;
}
