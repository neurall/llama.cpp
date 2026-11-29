// The router behind an expert selection the model computed itself. Tested by tests/test-router-fork.cpp.
#pragma once
#include "ggml.h"

// The weights of the router behind a selection: the first product above it, its weights taken through their views. A layer handed to build_moe_ffn with its
// own selection has no gate_inp there, and its scores are no single product (ERNIE 5.5: a top-k over the sum of two sigmoids of products with the two halves
// of one tensor), so the layer's home card was unknown and the layer could not meet the host through its bell (llama-graph.cpp, mc_bell).
// nullptr: no product within reach, or weights without a buffer.
static inline ggml_tensor * llm_router_weights_fork(ggml_tensor * t, int depth = 0) {
    if (!t || depth > 8) { return nullptr; }
    if (t->op == GGML_OP_MUL_MAT && t->src[0]) {
        ggml_tensor * w = t->src[0];
        while (w->view_src) { w = w->view_src; }
        return w->buffer ? w : nullptr;
    }
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        if (ggml_tensor * r = llm_router_weights_fork(t->src[j], depth + 1)) { return r; }
    }
    return nullptr;
}
