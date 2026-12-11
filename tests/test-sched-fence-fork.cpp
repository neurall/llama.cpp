// The 2-card MTP draft crash at the ggml level, no model (2026-12-02): two schedulers place their graphs in ONE external buffer, as the draft's per-shape
// schedulers do in the draft area. A runs a long chain that reads its input x at every step; B, in pipeline mode (n_copies > 1: user inputs are copied on
// the host, outside the card's stream), starts right behind it and copies its own input into the same bytes. Without the fence ledger
// (ggml-fence-ledger-fork.h) B's copy lands while A still reads x and A's sum is wrong; with it B waits for A's fence first. Needs a GPU, any power limit.
// Run: test-sched-fence-fork [backend dir]   (exit 0: A's result is right). GGML_SCHED_FENCE=0 turns the ledger off: the old behaviour.
#include "ggml.h"
#include "ggml-backend-fork.h"   // fork API
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

static const int64_t N  = 4 << 20;   // floats in x (16 MiB)
static const int     K  = 400;       // adds in the chain, each reads x again
static const size_t  GS = 2048;      // graph size

struct side {
    ggml_context * ctx = nullptr;
    ggml_cgraph  * gf  = nullptr;
    ggml_tensor  * x   = nullptr;
    ggml_tensor  * y   = nullptr;
    ggml_backend_sched_t sched = nullptr;
};

static void build(side & s, ggml_backend_t gpu, ggml_backend_t cpu, ggml_backend_buffer_t area, size_t cap) {
    ggml_init_params ip = { ggml_tensor_overhead() * (K + 16) + ggml_graph_overhead_custom(GS, false), nullptr, true };
    s.ctx = ggml_init(ip);
    s.x = ggml_new_tensor_1d(s.ctx, GGML_TYPE_F32, N);
    ggml_set_name(s.x, "x");
    ggml_set_input(s.x);
    ggml_tensor * y = s.x;
    for (int i = 0; i < K; i++) { y = ggml_add(s.ctx, y, s.x); }
    ggml_set_output(y);
    s.y = y;
    s.gf = ggml_new_graph_custom(s.ctx, GS, false);
    ggml_build_forward_expand(s.gf, y);
    ggml_backend_t be[2] = { gpu, cpu };
    s.sched = ggml_backend_sched_new(be, nullptr, 2, GS, /*parallel =*/ true, /*op_offload =*/ false);
    ggml_backend_sched_set_external_buffer(s.sched, gpu, area, 0, cap);
    ggml_backend_sched_reset(s.sched);
    for (int i = 0; i < ggml_graph_n_nodes(s.gf); i++) { ggml_backend_sched_set_tensor_backend(s.sched, ggml_graph_node(s.gf, i), gpu); }
}

int main(int argc, char ** argv) {
    if (argc > 1) { ggml_backend_load_all_from_path(argv[1]); } else { ggml_backend_load_all(); }
    ggml_backend_dev_t gdev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!gdev) { printf("SKIP: no GPU\n"); return 0; }
    ggml_backend_t gpu = ggml_backend_dev_init(gdev, nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    const size_t cap = 256u << 20;
    ggml_backend_buffer_t area = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(gpu), cap);
    ggml_backend_buffer_t outb = ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(gdev), N * sizeof(float));   // pinned: the read-back stays async
    if (!area || !outb) { printf("FAIL: no memory\n"); return 1; }
    float * out = (float *) ggml_backend_buffer_get_base(outb);

    side a, b;
    build(a, gpu, cpu, area, cap);
    build(b, gpu, cpu, area, cap);
    if (!ggml_backend_sched_alloc_graph(a.sched, a.gf) || !ggml_backend_sched_alloc_graph(b.sched, b.gf)) { printf("FAIL: alloc\n"); return 1; }
    printf("x on %s, A's sum on %s, A's and B's sum at the same bytes: %s\n", ggml_backend_buffer_name(a.x->buffer), ggml_backend_buffer_name(a.y->buffer),
           a.y->data == b.y->data ? "yes" : "no");
    std::vector<float> one(N, 1.0f), big(N, 1000.0f);
    ggml_backend_tensor_set(a.x, one.data(), 0, N * sizeof(float));
    ggml_backend_tensor_set(b.x, big.data(), 0, N * sizeof(float));

    const int64_t t0 = ggml_time_us();
    ggml_backend_sched_graph_compute_async(a.sched, a.gf);                  // A: K adds over x = 1, queued
    ggml_backend_tensor_get_async(gpu, a.y, out, 0, N * sizeof(float));     // A's sum read back behind A, before any of B's kernels (one stream)
    ggml_backend_sched_graph_compute_async(b.sched, b.gf);                  // B: its input x = 1000 copied into the same bytes, on the host
    ggml_backend_synchronize(gpu);
    const int64_t t1 = ggml_time_us();

    int64_t bad = 0;
    for (int64_t i = 0; i < N; i++) { if (out[i] != (float) (K + 1)) { bad++; } }
    printf("%s: A's sum %s in %lld of %lld values (want %d, first %.0f, last %.0f), both graphs %.1f ms\n", bad ? "FAIL" : "ok", bad ? "wrong" : "right",
           (long long) (bad ? bad : N), (long long) N, K + 1, out[0], out[N - 1], (t1 - t0) / 1000.0);

    ggml_backend_sched_free(a.sched);
    ggml_backend_sched_free(b.sched);
    ggml_free(a.ctx);
    ggml_free(b.ctx);
    ggml_backend_buffer_free(outb);
    ggml_backend_buffer_free(area);
    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
    return bad ? 1 : 0;
}
