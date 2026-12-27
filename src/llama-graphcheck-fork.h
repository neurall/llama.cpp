#pragma once
// fork: checks on the size of a pass's graph, pure (tests/test-graphcheck-fork.cpp).

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <unordered_set>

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

// The rows of the output tokens are taken once: what is left holds only them, and the same row numbers read past its end or the wrong rows, without an error on a card.
// Qwen3.8 Flash-Next with its prompt split over two cards, 2026-12-26: perplexity 18 million against 1.22, while answers (one row, the last) read well.
// The second take in the graph (a GET_ROWS by "out_ids" whose rows come from another one, through any ops between), nullptr: none
inline const ggml_tensor * llama_rows_twice_fork(ggml_cgraph * gf) {
    std::unordered_set<const ggml_tensor *> cut;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * t = ggml_graph_node(gf, i);
        const bool takes = t->op == GGML_OP_GET_ROWS && t->src[1] && strcmp(t->src[1]->name, "out_ids") == 0;
        if (takes && cut.count(t->src[0])) { return t; }
        bool of = takes;
        // a lookup's rows are its table's: the row numbers in src[1] may come from cut rows (Qwen4's own draft layer embeds the token picked from the output row
        // into a full batch and takes the output rows of that batch, once: refused at load 2026-12-27)
        const int n_src = t->op == GGML_OP_GET_ROWS ? 1 : GGML_MAX_SRC;
        if (!cut.empty()) { for (int j = 0; j < n_src && !of; ++j) { of = t->src[j] && cut.count(t->src[j]); } }
        if (of) { cut.insert(t); }
    }
    return nullptr;
}
