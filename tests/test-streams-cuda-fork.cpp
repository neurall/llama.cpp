// GPU test: the stream plan of a decode graph (ggml-streams-fork.h) keeps a launch out of the q8_1 copy that a norm writes for its matvecs
// ([TAG_CONVERT_SCRATCH], upstream #34122). The copy is no output and no source of a node: a plan that did not know it ran the shared expert's product beside
// the norm whose copy lay in the same memory (free by the product's turn in graph order), and NemoChonk with MTP gave NaN (2026-12-21). The layer here has the
// same shape: norm, up, softcap, relu^2, down, and a product beside that chain which the allocator puts on the copy. The first call runs node by node on one
// stream and is the reference for the captured calls after it.
// build: cmake --build <dir> --target test-streams-cuda-fork;  run: test-streams-cuda-fork [calls]   (no CUDA card: skipped, exit 0)
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

static bool overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data, * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

int main(int argc, char ** argv) {
    const int calls = argc > 1 ? atoi(argv[1]) : 200;
#ifdef _WIN32
    _putenv_s("GGML_CUDA_NORM_Q8", "0");
#else
    setenv("GGML_CUDA_NORM_Q8", "0", 1);   // the norm that writes upstream's copy, not the fork's own q8 slot
#endif
    ggml_backend_load_all();
    ggml_backend_t gpu = ggml_backend_init_by_name("CUDA0", nullptr);
    if (!gpu) { printf("no CUDA card: skipped\n"); return 0; }
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);

    const int64_t n_embd = 4096, n_ff = 8192, rows = 2;
    const int n_layer = 4;   // 4 x 12 nodes: a graph under 32 nodes gets no plan
    ggml_init_params wp = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * wctx = ggml_init(wp);
    ggml_tensor * up   = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, n_embd, n_ff);
    ggml_tensor * down = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, n_ff, n_embd);
    ggml_tensor * side = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, n_embd, n_embd);
    ggml_tensor * w    = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, n_embd);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, gpu);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    for (ggml_tensor * t : { up, down, side }) {
        std::vector<float> f(ggml_nelements(t));
        for (float & v : f) { v = uni(rng) / std::sqrt((float) t->ne[0]); }
        std::vector<uint8_t> q(ggml_nbytes(t));
        ggml_quantize_chunk(t->type, f.data(), q.data(), 0, t->ne[1], t->ne[0], nullptr);
        ggml_backend_tensor_set(t, q.data(), 0, q.size());
    }
    std::vector<float> x(n_embd * rows), wv(n_embd);
    for (float & v : x)  { v = uni(rng); }
    for (float & v : wv) { v = 1.0f + 0.5f * uni(rng); }
    ggml_backend_tensor_set(w, wv.data(), 0, ggml_nbytes(w));

    ggml_init_params ip = { 256 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, rows);
    ggml_set_input(in);
    ggml_tensor * cur = in, * norm[n_layer], * prod[n_layer];
    for (int il = 0; il < n_layer; ++il) {
        norm[il] = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_scale(ctx, cur, 2.0f), 1e-6f), w);
        ggml_tensor * h = ggml_mul_mat(ctx, up, norm[il]);
        h = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, h, 1.0f / 30)), 30.0f);
        h = ggml_mul_mat(ctx, down, ggml_sqr(ctx, ggml_relu(ctx, h)));
        prod[il] = ggml_mul_mat(ctx, side, ggml_scale(ctx, cur, 0.5f));
        ggml_set_output(prod[il]);   // not fused with the add: the product is a launch of its own, which the plan can move
        cur = ggml_add(ctx, h, prod[il]);
    }
    ggml_set_output(cur);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, cur);

    ggml_backend_t backends[2] = { gpu, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 2048, false, true);
    CHECK(ggml_backend_sched_alloc_graph(sched, gf));
    int on_copy = 0;   // products the allocator put on the copy of their layer's norm: without one the test proves nothing
    for (int il = 0; il < n_layer; ++il) {
        const ggml_tensor * copy = (const ggml_tensor *) norm[il]->extra;
        on_copy += copy && copy->data && overlap(copy, prod[il]);
    }
    printf("%d of %d products lie on their layer's q8_1 copy, %d nodes\n", on_copy, n_layer, ggml_graph_n_nodes(gf));
    CHECK(on_copy > 0);

    std::vector<float> ref(n_embd * rows), out(n_embd * rows);
    int bad = 0;
    double worst = 0;
    for (int c = 0; c < calls && !g_fail; ++c) {
        ggml_backend_tensor_set(in, x.data(), 0, ggml_nbytes(in));
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(cur, c ? out.data() : ref.data(), 0, ggml_nbytes(cur));
        if (c == 0) { continue; }
        double err = 0, nrm = 0;
        for (size_t i = 0; i < out.size(); ++i) { err += (out[i] - ref[i]) * (double) (out[i] - ref[i]); nrm += ref[i] * (double) ref[i]; }
        const double nmse = err / nrm;
        if (!(nmse < 1e-6)) { bad++; }   // a NaN is bad too
        if (!(nmse <= worst)) { worst = nmse; }
    }
    printf("%d of %d captured calls differ from the first call, worst nmse %.2e\n", bad, calls - 1, worst);
    CHECK(bad == 0);

    ggml_backend_sched_free(sched);
    ggml_free(ctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(gpu); ggml_backend_free(cpu);
    printf("test-streams-cuda-fork: %s (%d failures)\n", g_fail ? "FAILED" : "OK", g_fail);
    return g_fail ? 1 : 0;
}
