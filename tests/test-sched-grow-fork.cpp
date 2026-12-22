// The scheduler grows its hash set in place when a graph is larger than the size it was made for (ggml-backend.cpp ggml_backend_sched_set_graph_size,
// upstream's "scheduler grows in place" merged in CP3): the entries already in the table, such as a backend set with ggml_backend_sched_set_tensor_backend,
// move to the new table, and the node id arrays keep their old values. CPU only, no model.
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

int main() {
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    CHECK(cpu);
    const size_t small = 16, n_add = 100;   // the graph below has n_add + 2 nodes and leafs: far above the table made for 16
    ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu, nullptr, 1, small, false, false);
    CHECK(sched);

    ggml_init_params ip = { ggml_graph_overhead_custom(4 * n_add, false) + (n_add + 8) * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    ggml_set_input(x);
    ggml_tensor * cur = x;
    ggml_tensor * first = nullptr;
    for (size_t i = 0; i < n_add; i++) {
        cur = ggml_add(ctx, cur, x);
        if (!first) { first = cur; }
    }
    ggml_set_output(cur);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4 * n_add, false);
    ggml_build_forward_expand(gf, cur);
    CHECK((size_t) (ggml_graph_n_nodes(gf)) > small);

    ggml_backend_sched_set_tensor_backend(sched, first, cpu);   // an entry in the table before it grows
    CHECK(ggml_backend_sched_alloc_graph(sched, gf));           // grows the table: the entry must move with it
    CHECK(ggml_backend_sched_get_tensor_backend(sched, first) == cpu);

    const float one[4] = { 1, 1, 1, 1 };
    ggml_backend_tensor_set(x, one, 0, sizeof(one));
    CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
    float out[4];
    ggml_backend_tensor_get(cur, out, 0, sizeof(out));
    for (float v : out) { CHECK(v == (float) (n_add + 1)); }

    ggml_backend_sched_reset(sched);   // a second graph on the grown table: no further growth, same result
    CHECK(ggml_backend_sched_alloc_graph(sched, gf));
    CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(cur, out, 0, sizeof(out));
    for (float v : out) { CHECK(v == (float) (n_add + 1)); }

    ggml_free(ctx);
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
    printf("test-sched-grow-fork: ok\n");
    return 0;
}
