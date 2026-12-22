// fork: the preheat's dry switch (ggml_backend_dry_set_fork, ggml-backend.cpp). While on, a CPU backend computes nothing: the preheat's calls leave no data
// behind (real calls left qni4 12k 37% slower on every later request, 2026-12-15). Off again, the same graph computes as before.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cstdio>

extern "C" GGML_API void ggml_backend_dry_set_fork(bool on);   // ggml-backend.cpp (declared where used)

int main() {
    ggml_backend_load_all();   // the CPU backend may be a module (GGML_BACKEND_DL): reached through the registry
    ggml_backend_t be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!be) { printf("FAIL  no CPU backend\n"); return 1; }
    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    ggml_tensor * c = ggml_add(ctx, a, b);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, c);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    const float va[4] = {1, 2, 3, 4}, vb[4] = {10, 20, 30, 40}, mark[4] = {-7, -7, -7, -7};
    ggml_backend_tensor_set(a, va, 0, sizeof va);
    ggml_backend_tensor_set(b, vb, 0, sizeof vb);
    ggml_backend_tensor_set(c, mark, 0, sizeof mark);
    int fail = 0;
    float out[4];

    ggml_backend_dry_set_fork(true);
    ggml_backend_graph_compute(be, gf);
    ggml_backend_tensor_get(c, out, 0, sizeof out);
    for (int i = 0; i < 4; ++i) { if (out[i] != -7) { fail++; } }
    printf("%s  dry: the CPU computes nothing (c[0] = %g, untouched -7)\n", fail ? "FAIL" : "OK  ", out[0]);

    ggml_backend_dry_set_fork(false);
    ggml_backend_graph_compute(be, gf);
    ggml_backend_tensor_get(c, out, 0, sizeof out);
    int f2 = 0;
    for (int i = 0; i < 4; ++i) { if (out[i] != va[i] + vb[i]) { f2++; } }
    printf("%s  off again: the same graph computes (c[0] = %g, want 11)\n", f2 ? "FAIL" : "OK  ", out[0]);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(be);
    return fail + f2 ? 1 : 0;
}
