// The router behind a selection the model computed itself (src/llama-router-fork.h). CPU backend, no model.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "../src/llama-router-fork.h"

#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

int main() {
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    CHECK(cpu);
    // the weights: two routers of 8 experts over 16 features in one tensor (ERNIE 5.5), a selection bias, a plain router; in a buffer, as a model's are
    ggml_init_params wp = { ggml_tensor_overhead() * 8, nullptr, true };
    ggml_context * wctx = ggml_init(wp);
    ggml_tensor * gate  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, 16, 2 * 8);
    ggml_tensor * bias  = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, 8);
    ggml_tensor * plain = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, 16, 8);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(wctx, cpu);
    CHECK(buf && gate->buffer);

    ggml_init_params gp = { ggml_tensor_overhead() * 64, nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 1);
    ggml_tensor * r0 = ggml_view_2d(ctx, gate, 16, 8, gate->nb[1], 0);
    ggml_tensor * r1 = ggml_view_2d(ctx, gate, 16, 8, gate->nb[1], 8 * gate->nb[1]);
    ggml_tensor * probs = ggml_add(ctx, ggml_sigmoid(ctx, ggml_mul_mat(ctx, r0, x)), ggml_sigmoid(ctx, ggml_mul_mat(ctx, r1, x)));
    ggml_tensor * sel   = ggml_argsort_top_k(ctx, ggml_add(ctx, probs, bias), 3);

    // the rule until 2026-11-29 (build_moe_ffn: gate_inp, else the product that probs_in is): nothing for this layer, it kept the scheduler's host steps
    ggml_tensor * gate_inp = nullptr;
    ggml_tensor * old_rule = gate_inp ? gate_inp : probs->op == GGML_OP_MUL_MAT ? probs->src[0] : nullptr;
    CHECK(old_rule == nullptr);
    // the weights behind the selection, through the view of their half
    CHECK(llm_router_weights_fork(sel) == gate);
    // a plain router: the product's own weights
    ggml_tensor * sel_p = ggml_argsort_top_k(ctx, ggml_mul_mat(ctx, plain, x), 3);
    CHECK(llm_router_weights_fork(sel_p) == plain);
    // no product behind the selection (ids handed in as an input), weights without a buffer, no selection: nothing
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, 1);
    CHECK(llm_router_weights_fork(ids) == nullptr);
    ggml_tensor * loose = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 8);
    CHECK(llm_router_weights_fork(ggml_argsort_top_k(ctx, ggml_mul_mat(ctx, loose, x), 3)) == nullptr);
    CHECK(llm_router_weights_fork(nullptr) == nullptr);

    ggml_free(ctx);
    ggml_backend_buffer_free(buf);
    ggml_free(wctx);
    ggml_backend_free(cpu);
    printf("ok: the router behind a model's own selection\n");
    return 0;
}
