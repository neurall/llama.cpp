#pragma once

// fork (layer-major prompt, --moe lm-experts, fork/docs/layer-major-prompt.md): what the builders share for the FFN half of one layer, run over a
// super-chunk of the call's tokens so each expert of the layer is uploaded once for all of them. The decode loop (llama-context.cpp) keeps the residual
// stream in host rows between the halves and hands them over in ubatch.embd_state.

#include "llama-graph.h"
#include "llama.h"

#include <algorithm>
#include <cstdlib>
#include <memory>

extern "C" int64_t llama_lm_sub_fork(void);

// the state rows of a pass, from ubatch.embd_state; w floats a token (hc x n_embd for hyper-connection models, n_embd otherwise)
class llm_graph_input_lm_rows_fork : public llm_graph_input_i {
public:
    explicit llm_graph_input_lm_rows_fork(int64_t w) : w(w) {}
    void set_input(const llama_ubatch * ub) override {
        GGML_ASSERT(ub->embd_state && h->ne[0] == w && "layer-major: a pass carries no state rows");
        ggml_backend_tensor_set(h, ub->embd_state, 0, (size_t) ub->n_tokens * (size_t) w * sizeof(float));
    }
    ggml_tensor * h = nullptr;   // F32 [w, n_tokens]
    const int64_t w;
};

// the state rows as the graph's input, F32 [w, n_tokens]
static inline ggml_tensor * lm_rows_input_fork(llm_graph_context & g, int64_t w) {
    auto si = std::make_unique<llm_graph_input_lm_rows_fork>(w);
    si->h = ggml_new_tensor_2d(g.ctx0, GGML_TYPE_F32, w, g.n_tokens);
    ggml_set_input(si->h);
    ggml_set_name(si->h, "lm_state_in");
    ggml_tensor * h = si->h;
    g.res->add_input(std::move(si));
    return h;
}

// the FFN half: the state rows in, step(x, nt) on each sub-chunk (x: F32 [w, nt] rows, returns the new rows [w, nt]), the rows out as the graph's embd.
// Sub-chunks (--moe lm-sub, default 2048 tokens): the experts' intermediates (f32 gate, up, activation, down rows of the k experts) exist for one sub-chunk at a
// time and the allocator reuses them for the next; only the state rows grow with the super-chunk. The state is a copy on the device, each sub-chunk reads its
// rows and writes the result back in place.
template <class F>
static inline void lm_ffn_half_fork(llm_graph_context & g, int64_t w, F && step) {
    const int64_t lm_sub = std::max<int64_t>(1, llama_lm_sub_fork());   // the call's sub-chunk (lm_ffn_super, llama-context.cpp)
    ggml_context * ctx0 = g.ctx0;
    ggml_tensor * h = lm_rows_input_fork(g, w);
    const int64_t n = g.n_tokens;
    ggml_tensor * out;
    if (n > lm_sub) {
        out = ggml_dup(ctx0, h);
        ggml_build_forward_expand(g.gf, out);
        for (int64_t t0 = 0; t0 < n; t0 += lm_sub) {
            const int64_t nt = std::min<int64_t>(lm_sub, n - t0);
            ggml_tensor * xv = ggml_view_2d(ctx0, out, w, nt, out->nb[1], (size_t) t0 * out->nb[1]);
            ggml_tensor * y = step(xv, nt);
            ggml_build_forward_expand(g.gf, ggml_cpy(ctx0, ggml_reshape_2d(ctx0, y, w, nt), xv));
        }
    } else {
        out = ggml_reshape_2d(ctx0, step(h, n), w, n);
        ggml_build_forward_expand(g.gf, out);
    }
    ggml_set_output(out);
    g.cb(out, "lm_state_out", -1);
    g.res->t_embd = out;
}
