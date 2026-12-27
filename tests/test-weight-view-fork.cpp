// A weight that lies only in its file (no bytes in RAM) and is read by the graph in parts, as GLM 5.3 reads blk.N.hc_attn_base: every part must come from the file, at its
// own place in the weight. Before the fix only a view of the whole weight did; a part was copied from the weight's no-access space (crash at the load probe, 6 GB VRAM /
// 16 GB RAM, 2026-12-27). Here the weight's RAM holds wrong bytes instead of none, so the old rule gives a wrong sum. Needs a GPU, skips without.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstring>
#include <vector>

typedef const void * (*read_fn_t)(const ggml_tensor * weight, size_t off, size_t n, void * dst, size_t cap, void * ud);
extern "C" {
    GGML_API void ggml_backend_set_moe_read_fn_fork(read_fn_t fn, void * user_data);   // ggml-backend.cpp (no shared header)
}

static const ggml_tensor * g_w = nullptr;
static std::vector<float>  g_file;

static const void * read_file(const ggml_tensor * w, size_t off, size_t n, void * dst, size_t cap, void *) {
    if (w != g_w) { return nullptr; }   // a view has no file place of its own
    if (!dst) { return g_file.data(); }
    if (n > cap || off + n > g_file.size()*sizeof(float)) { return nullptr; }
    memcpy(dst, (const char *) g_file.data() + off, n);
    return dst;
}

// Weights in host memory read by a graph on the card, one after the other through the same card memory (the picture encoder with its weights in RAM): each copy is
// queued behind the step that read the one before, nothing waits on the host. A copy that overtook its reader gives a wrong sum.
static int host_weights_in_turn(ggml_backend_t gpu, ggml_backend_t cpu) {
    const int n_w = 40;
    const int64_t n = 1 << 20;
    ggml_init_params ip = { ggml_tensor_overhead()*(4*n_w + 8) + ggml_graph_overhead(), nullptr, true };
    ggml_context * wctx = ggml_init(ip), * ctx = ggml_init(ip);
    std::vector<ggml_tensor *> w;
    for (int i = 0; i < n_w; i++) { w.push_back(ggml_new_tensor_1d(wctx, GGML_TYPE_F32, n)); }
    ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(gpu));
    ggml_backend_buffer_t wb = ggml_backend_alloc_ctx_tensors_from_buft(wctx, host ? host : ggml_backend_cpu_buffer_type());
    ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    float want = 1.0f;
    for (int i = 0; i < n_w; i++) {
        std::vector<float> v(n, (float) (i + 1));
        ggml_backend_tensor_set(w[i], v.data(), 0, n*sizeof(float));
        want = -(want + (float) (i + 1));
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n), * y = x;
    ggml_set_input(x);
    for (int i = 0; i < n_w; i++) { y = ggml_neg(ctx, ggml_add(ctx, y, w[i])); }
    ggml_set_output(y);
    ggml_build_forward_expand(gf, y);
    ggml_backend_t be[2] = { gpu, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(be, nullptr, 2, 256, false, true);
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) { ggml_backend_sched_set_tensor_backend(sched, ggml_graph_node(gf, i), gpu); }
    int bad = 0;
    for (int run = 0; run < 3; run++) {
        ggml_backend_sched_reset(sched);
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) { ggml_backend_sched_set_tensor_backend(sched, ggml_graph_node(gf, i), gpu); }
        if (!ggml_backend_sched_alloc_graph(sched, gf)) { printf("FAIL: no memory\n"); return 1; }
        std::vector<float> v(n, 1.0f);
        ggml_backend_tensor_set(x, v.data(), 0, n*sizeof(float));
        const int64_t t0 = ggml_time_us();
        if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) { printf("FAIL: compute\n"); return 1; }
        const int64_t us = ggml_time_us() - t0;
        ggml_backend_tensor_get(y, v.data(), 0, n*sizeof(float));
        int b = 0;
        for (float f : v) { b += f != want; }
        printf("%s  %d host weights in turn: %d of %lld values wrong (first %.1f, expected %.1f), %lld us\n", b ? "FAIL" : "OK  ", n_w, b, (long long) n, v[0], want, (long long) us);
        bad += b != 0;
    }
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(wb);
    ggml_free(ctx); ggml_free(wctx);
    return bad;
}

int main(int argc, char ** argv) {
    if (argc > 1) { ggml_backend_load_all_from_path(argv[1]); } else { ggml_backend_load_all(); }
    ggml_backend_dev_t gdev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!gdev) { printf("SKIP: no GPU\n"); return 0; }
    ggml_backend_t gpu = ggml_backend_dev_init(gdev, nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);

    const int hc = 4, n = hc*hc + 2*hc;   // the weight's parts: hc, hc, hc*hc values
    const int first[3] = { 0, hc, 2*hc }, len[3] = { hc, hc, hc*hc };
    for (int i = 0; i < n; i++) { g_file.push_back(100.0f + i); }

    ggml_init_params ip = { ggml_tensor_overhead()*32 + ggml_graph_overhead(), nullptr, true };
    ggml_context * wctx = ggml_init(ip), * ctx = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, n);
    ggml_set_name(w, "w");
    ggml_backend_buffer_t wb = ggml_backend_alloc_ctx_tensors_from_buft(wctx, ggml_backend_cpu_buffer_type());
    ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<float> wrong(n, -1.0f);
    ggml_backend_tensor_set(w, wrong.data(), 0, n*sizeof(float));
    g_w = w;
    ggml_backend_set_moe_read_fn_fork(read_file, nullptr);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_tensor * x[3], * y[3];
    for (int k = 0; k < 3; k++) {
        x[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, len[k]);
        ggml_set_input(x[k]);
        y[k] = ggml_add(ctx, x[k], ggml_view_1d(ctx, w, len[k], first[k]*sizeof(float)));
        ggml_set_output(y[k]);
        ggml_build_forward_expand(gf, y[k]);
    }
    ggml_backend_t be[2] = { gpu, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(be, nullptr, 2, 64, false, false);
    int fail = host_weights_in_turn(gpu, cpu);
    for (int k = 0; k < 3; k++) { ggml_backend_sched_set_tensor_backend(sched, y[k], gpu); }   // as in the model: the step before it runs on the card
    if (!ggml_backend_sched_alloc_graph(sched, gf)) { printf("FAIL: no memory\n"); return 1; }
    for (int k = 0; k < 3; k++) {
        if (ggml_backend_sched_get_tensor_backend(sched, y[k]) != gpu) { printf("FAIL: part %d is not computed on the card\n", k); fail++; }
        std::vector<float> one(len[k], 1.0f);
        ggml_backend_tensor_set(x[k], one.data(), 0, len[k]*sizeof(float));
    }
    if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) { printf("FAIL: compute\n"); return 1; }
    for (int k = 0; k < 3; k++) {
        std::vector<float> r(len[k]);
        ggml_backend_tensor_get(y[k], r.data(), 0, len[k]*sizeof(float));
        int bad = 0;
        for (int i = 0; i < len[k]; i++) { bad += r[i] != g_file[first[k] + i] + 1.0f; }
        printf("%s  part %d: %d of %d values wrong (first %.1f, file %.1f + 1)\n", bad ? "FAIL" : "OK  ", k, bad, len[k], r[0], g_file[first[k]]);
        fail += bad != 0;
    }
    ggml_backend_set_moe_read_fn_fork(nullptr, nullptr);
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(wb);
    ggml_free(ctx); ggml_free(wctx);
    ggml_backend_free(gpu); ggml_backend_free(cpu);
    return fail ? 1 : 0;
}
