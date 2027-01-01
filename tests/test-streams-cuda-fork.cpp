// GPU test: the stream plan of a decode graph (ggml-streams-fork.h) keeps a launch out of the q8_1 copy that a norm writes for its matvecs
// ([TAG_CONVERT_SCRATCH], upstream #34122). The copy is no output and no source of a node: a plan that did not know it ran the shared expert's product beside
// the norm whose copy lay in the same memory (free by the product's turn in graph order), and NemoChonk with MTP gave NaN. The layer here has the
// same shape: norm, up, softcap, relu^2, down, and a product beside that chain which the allocator puts on the copy. The first call runs node by node on one
// stream and is the reference for the captured calls after it.
// build: cmake --build <dir> --target test-streams-cuda-fork;  run: test-streams-cuda-fork [calls]   (no CUDA card: skipped, exit 0)
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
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

// the same copy and a launch that runs later nodes ahead of their turn (multimove-fork.cu): a gather in front of the norm takes a later gather with it, whose output the
// allocator put on the copy once its last matvec had run. The matvecs then read the gathered rows as their input: GLM 5.3 Flash with its draft gave NaN. The CPU is the reference
static void moved_ahead(ggml_backend_t gpu, ggml_backend_t cpu) {
    const int64_t n_embd = 4096, rows = 2, n_out = 1024, n_state = 4096;
    const int n_layer = 4;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::vector<float> ref, x(n_embd * rows), wv(n_embd), sv(n_state * 8), mv(n_embd * n_out);
    for (float & v : x)  { v = uni(rng); }
    for (float & v : wv) { v = 1.0f + 0.5f * uni(rng); }
    for (float & v : sv) { v = 100.0f * uni(rng); }
    for (float & v : mv) { v = uni(rng) / std::sqrt((float) n_embd); }
    const int32_t ids[2] = { 5, 2 };
    for (ggml_backend_t dev : { cpu, gpu }) {
        ggml_context * wctx = ggml_init({ 8 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * q = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, n_embd, n_out), * k = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, n_embd, n_out);
        ggml_tensor * w = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, n_embd), * state = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, n_state, 8);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, dev);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::vector<uint8_t> qv(ggml_nbytes(q));
        ggml_quantize_chunk(q->type, mv.data(), qv.data(), 0, n_out, n_embd, nullptr);
        ggml_backend_tensor_set(q, qv.data(), 0, qv.size());
        ggml_backend_tensor_set(k, qv.data(), 0, qv.size());
        ggml_backend_tensor_set(w, wv.data(), 0, ggml_nbytes(w));
        ggml_backend_tensor_set(state, sv.data(), 0, ggml_nbytes(state));

        ggml_context * ctx = ggml_init({ 256 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_tensor * in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, rows), * at = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows);
        ggml_set_input(in);
        ggml_set_input(at);
        ggml_tensor * norm[n_layer], * late[n_layer], * sum = nullptr;
        for (int il = 0; il < n_layer; ++il) {
            ggml_tensor * early = ggml_get_rows(ctx, state, at);
            ggml_build_forward_expand(gf, early);
            norm[il] = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_scale(ctx, in, 2.0f + il), 1e-6f), w);
            ggml_tensor * a = ggml_mul_mat(ctx, q, norm[il]), * b = ggml_mul_mat(ctx, k, norm[il]);
            ggml_build_forward_expand(gf, a);
            ggml_build_forward_expand(gf, b);
            ggml_tensor * r = ggml_mul(ctx, ggml_soft_max(ctx, a), ggml_soft_max(ctx, b));
            for (int k2 = 0; k2 < 8; ++k2) { r = ggml_soft_max(ctx, r); }   // the copy stays allocated for the 8 nodes behind its last reader that depend on it
            ggml_build_forward_expand(gf, r);
            late[il] = ggml_get_rows(ctx, state, at);
            ggml_build_forward_expand(gf, late[il]);
            r   = ggml_add(ctx, a, ggml_add(ctx, r, ggml_view_2d(ctx, ggml_sub(ctx, late[il], early), n_out, rows, n_state * sizeof(float), 0)));
            r   = ggml_add(ctx, r, ggml_view_2d(ctx, norm[il], n_out, rows, n_embd * sizeof(float), 0));   // the norm itself stays allocated: only its copy's memory is free for the gather
            sum = sum ? ggml_add(ctx, sum, r) : r;
            ggml_build_forward_expand(gf, sum);
        }
        ggml_set_output(sum);
        ggml_backend_t backends[2] = { gpu, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(dev == cpu ? &backends[1] : backends, nullptr, dev == cpu ? 1 : 2, 2048, false, true);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
        ggml_backend_tensor_set(in, x.data(), 0, ggml_nbytes(in));
        ggml_backend_tensor_set(at, ids, 0, sizeof(ids));
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        std::vector<float> out(ggml_nelements(sum));
        ggml_backend_tensor_get(sum, out.data(), 0, ggml_nbytes(sum));
        if (dev == cpu) {
            ref = out;
        } else {
            int on_copy = 0;
            for (int il = 0; il < n_layer; ++il) {
                const ggml_tensor * copy = (const ggml_tensor *) norm[il]->extra;
                on_copy += copy && copy->data && overlap(copy, late[il]);
            }
            double err = 0, nrm = 0;
            for (size_t i = 0; i < out.size(); ++i) { err += (out[i] - ref[i]) * (double) (out[i] - ref[i]); nrm += ref[i] * (double) ref[i]; }
            printf("moved ahead: %d of %d later gathers lie on their layer's q8_1 copy, nmse against the CPU %.2e\n", on_copy, n_layer, err / nrm);
            CHECK(on_copy > 0);
            CHECK(err / nrm < 1e-3);
        }
        ggml_backend_sched_free(sched);
        ggml_free(ctx);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    }
}

// a product whose first input the graph computes itself, in memory marked as weights (the expert pool lends a graph such memory): the plan left the first input of every product in
// such a buffer out of its reads, so the product ran beside the kernel that writes it. MiniMax M3.1 scores its attention blocks this way.
// The input's memory is filled with NaN before every call
static void computed_first_input(ggml_backend_t gpu, ggml_backend_t cpu, int calls) {
    const int64_t n = 1000, rows = 64;
    const int n_layer = 12;   // a graph under 32 nodes gets no plan
    ggml_context * ctx = ggml_init({ 256 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_tensor * big = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n), * in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, rows);
    ggml_set_input(big);
    ggml_set_input(in);
    ggml_tensor * key[n_layer], * cur = in;
    for (int il = 0; il < n_layer; ++il) {
        ggml_tensor * a = ggml_mul_mat(ctx, big, cur);
        ggml_build_forward_expand(gf, a);
        key[il] = ggml_scale(ctx, big, 1.0f + il);
        ggml_build_forward_expand(gf, key[il]);
        ggml_tensor * p = ggml_mul_mat(ctx, key[il], cur);
        ggml_set_output(p);
        cur = ggml_rms_norm(ctx, ggml_add(ctx, a, p), 1e-6f);
        ggml_build_forward_expand(gf, cur);
    }
    ggml_set_output(cur);
    ggml_backend_t backends[2] = { gpu, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 2048, false, true);
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) { ggml_backend_sched_set_tensor_backend(sched, ggml_graph_node(gf, i), gpu); }   // no weights here: nothing else ties it to the card
    CHECK(ggml_backend_sched_alloc_graph(sched, gf));
    ggml_backend_buffer_set_usage(key[0]->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::vector<float> bv(n * n), x(n * rows), nan(n * n, NAN), ref(n * rows), out(n * rows);
    for (float & v : bv) { v = uni(rng) / std::sqrt((float) n); }
    for (float & v : x)  { v = uni(rng); }
    int bad = 0;
    for (int c = 0; c < calls; ++c) {
        for (ggml_tensor * k : key) { ggml_backend_tensor_set(k, nan.data(), 0, ggml_nbytes(k)); }
        ggml_backend_tensor_set(big, bv.data(), 0, ggml_nbytes(big));
        ggml_backend_tensor_set(in, x.data(), 0, ggml_nbytes(in));
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(cur, c ? out.data() : ref.data(), 0, ggml_nbytes(cur));
        double err = 0, nrm = 0;
        for (size_t i = 0; i < out.size(); ++i) { const double d = c ? out[i] - ref[i] : 0.0; err += d * d; nrm += ref[i] * (double) ref[i]; }
        if (!(nrm > 0 && err / nrm < 1e-6)) { bad++; }   // a NaN is bad too
    }
    printf("computed first input: %d of %d calls wrong, %d nodes\n", bad, calls, ggml_graph_n_nodes(gf));
    CHECK(bad == 0);
    ggml_backend_sched_free(sched);
    ggml_free(ctx);
}

// a routed product whose experts are a copy the scheduler made for the split: the copy lies in the graph's memory and is free once the product has run, so a later node's output
// is put on it. The plan left the experts of every routed product out of its reads and ran that node beside the product. MiniMax M3.1: the shared expert's
// products wrote into the experts of the layer, NaN in the pass that recorded the graph. The first call runs on one stream and is the reference
static void experts_in_graph_memory(ggml_backend_t gpu, ggml_backend_t cpu, int calls) {
    const int64_t n = 2048, rows = 64, n_expert = 4;
    const int n_layer = 3, n_tail = 34;   // a split under 32 nodes gets no plan
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::vector<float> fv(n * n * n_expert), bv(n * n), x(n * rows), ref(n * rows), out(n * rows);
    for (float & v : fv) { v = uni(rng) / std::sqrt((float) n); }
    for (float & v : bv) { v = uni(rng) / std::sqrt((float) n); }
    for (float & v : x)  { v = uni(rng); }
    ggml_context * wctx = ggml_init({ 8 * ggml_tensor_overhead(), nullptr, true });
    ggml_tensor * experts[n_layer];
    for (ggml_tensor *& e : experts) { e = ggml_new_tensor_3d(wctx, GGML_TYPE_Q8_0, n, n, n_expert); }
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cpu);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<uint8_t> qv(ggml_nbytes(experts[0]));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, fv.data(), qv.data(), 0, n * n_expert, n, nullptr);
    for (ggml_tensor * e : experts) { ggml_backend_tensor_set(e, qv.data(), 0, qv.size()); }

    ggml_context * ctx = ggml_init({ 512 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_tensor * big = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n), * in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, rows), * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, rows);
    for (ggml_tensor * t : { big, in, ids }) { ggml_set_input(t); }
    ggml_tensor * route[n_layer], * side[n_layer], * cur = in;
    for (int il = 0; il < n_layer; ++il) {
        route[il] = ggml_mul_mat_id(ctx, experts[il], ggml_reshape_3d(ctx, cur, n, 1, rows), ids);
        ggml_build_forward_expand(gf, route[il]);
        side[il] = ggml_mul_mat(ctx, big, cur);
        ggml_build_forward_expand(gf, side[il]);
        cur = ggml_rms_norm(ctx, ggml_add(ctx, ggml_reshape_2d(ctx, route[il], n, rows), side[il]), 1e-6f);
        for (int k = 0; k < n_tail; ++k) { cur = ggml_scale(ctx, cur, k % 2 ? 2.0f : 0.5f); }
        ggml_build_forward_expand(gf, cur);
    }
    ggml_set_output(cur);
    ggml_backend_t backends[2] = { gpu, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 2048, false, true);
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) { ggml_backend_sched_set_tensor_backend(sched, ggml_graph_node(gf, i), gpu); }
    CHECK(ggml_backend_sched_alloc_graph(sched, gf));
    int under = 0, bad = 0;   // layers whose side product was put on the experts' copy: none, and the test shows nothing
    for (int il = 0; il < n_layer; ++il) { under += route[il]->src[0] != experts[il] && overlap(side[il], route[il]->src[0]); }
    std::vector<int32_t> iv(rows);
    for (int64_t i = 0; i < rows; ++i) { iv[i] = (int32_t) (i % n_expert); }
    for (int c = 0; c < calls; ++c) {
        ggml_backend_tensor_set(big, bv.data(), 0, ggml_nbytes(big));
        ggml_backend_tensor_set(in, x.data(), 0, ggml_nbytes(in));
        ggml_backend_tensor_set(ids, iv.data(), 0, ggml_nbytes(ids));
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(cur, c ? out.data() : ref.data(), 0, ggml_nbytes(cur));
        double err = 0, nrm = 0;
        for (size_t i = 0; i < out.size(); ++i) { const double d = c ? out[i] - ref[i] : 0.0; err += d * d; nrm += ref[i] * (double) ref[i]; }
        if (!(nrm > 0 && err / nrm < 1e-6)) { bad++; }
    }
    printf("experts in the graph's memory: %d of %d calls wrong, %d of %d layers write on their experts' copy, %d splits\n", bad, calls, under, n_layer, ggml_backend_sched_get_n_splits(sched));
    CHECK(under > 0);
    CHECK(bad == 0);
    ggml_backend_sched_free(sched);
    ggml_free(ctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
}

// a fused kernel that takes nodes from far behind its first one: the conv step joins a state with a new column, stores the last columns back and convolves, and runs at the join. Here
// more than 16 other nodes lie in between. The note for the plan looked only 16 nodes ahead and missed the store, so the copy that reads the state afterwards ran beside it
// (Kimi K3.1: answers slightly off from the second token on). The same nodes on the CPU are the reference, step by step, because the state goes on
static void nodes_far_behind(ggml_backend_t gpu, ggml_backend_t cpu, int calls) {
    const int64_t C = 1024, n_conv = 4, n_far = 8;   // 8 pairs of other nodes, the most the conv step runs ahead of; views lie between too
    const int n_layer = 4;
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::vector<float> wv(n_conv * C), x(C), ref, big(2048 * 2048);
    for (float & v : wv) { v = uni(rng); }
    for (float & v : x)  { v = uni(rng); }
    for (float & v : big) { v = uni(rng) / 45.0f; }
    for (ggml_backend_t dev : { cpu, gpu }) {
        ggml_context * wctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * w = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, n_conv, C), * state[n_layer];
        for (ggml_tensor *& st : state) { st = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, (n_conv - 1) * C, 1); }
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, dev);
        ggml_backend_buffer_clear(wbuf, 0);
        ggml_backend_tensor_set(w, wv.data(), 0, ggml_nbytes(w));

        ggml_context * ctx = ggml_init({ 1024 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_tensor * in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, C), * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 2048), * mx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 1);
        for (ggml_tensor * t : { in, m, mx }) { ggml_set_input(t); }
        ggml_tensor * sum = nullptr;
        int apart = 0;
        for (int il = 0; il < n_layer; ++il) {
            ggml_tensor * past = ggml_reshape_3d(ctx, state[il], n_conv - 1, C, 1);
            ggml_tensor * join = ggml_concat(ctx, past, ggml_reshape_3d(ctx, ggml_scale(ctx, in, 1.0f + il), 1, C, 1), 0);
            ggml_build_forward_expand(gf, join);
            const int at = ggml_graph_n_nodes(gf);
            ggml_tensor * other = nullptr;
            for (int k = 0; k < n_far; ++k) { other = ggml_rms_norm(ctx, ggml_mul_mat(ctx, m, other ? other : mx), 1e-6f); ggml_build_forward_expand(gf, other); }
            ggml_tensor * store = ggml_cpy(ctx, ggml_view_3d(ctx, join, n_conv - 1, C, 1, join->nb[1], join->nb[2], sizeof(float)), ggml_view_2d(ctx, state[il], (n_conv - 1) * C, 1, state[il]->nb[1], 0));
            ggml_build_forward_expand(gf, store);
            apart = std::max(apart, ggml_graph_n_nodes(gf) - at);
            ggml_tensor * conv = ggml_ssm_conv(ctx, join, w);
            ggml_build_forward_expand(gf, conv);
            ggml_tensor * seen = ggml_scale(ctx, ggml_view_2d(ctx, state[il], C, 1, state[il]->nb[1], 0), 3.0f);   // reads what the store wrote
            ggml_tensor * r = ggml_add(ctx, ggml_add(ctx, ggml_reshape_2d(ctx, conv, C, 1), seen), ggml_view_2d(ctx, other, C, 1, other->nb[1], 0));
            sum = sum ? ggml_add(ctx, sum, r) : r;
            ggml_build_forward_expand(gf, sum);
        }
        ggml_set_output(sum);
        ggml_backend_t backends[2] = { gpu, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(dev == cpu ? &backends[1] : backends, nullptr, dev == cpu ? 1 : 2, 2048, false, true);
        for (int i = 0; dev != cpu && i < ggml_graph_n_nodes(gf); ++i) { ggml_backend_sched_set_tensor_backend(sched, ggml_graph_node(gf, i), gpu); }
        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
        int bad = 0;
        std::vector<float> out(C), xs(C), mv(2048, 1.0f);
        for (int c = 0; c < calls; ++c) {
            for (int64_t i = 0; i < C; ++i) { xs[i] = x[(i + 37 * c) % C]; }   // another column for every step
            ggml_backend_tensor_set(in, xs.data(), 0, ggml_nbytes(in));
            ggml_backend_tensor_set(m, big.data(), 0, ggml_nbytes(m));
            ggml_backend_tensor_set(mx, mv.data(), 0, ggml_nbytes(mx));
            CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(sum, out.data(), 0, ggml_nbytes(sum));
            if (dev == cpu) { ref.insert(ref.end(), out.begin(), out.end()); continue; }
            double err = 0, nrm = 0;
            for (int64_t i = 0; i < C; ++i) { const double d = out[i] - ref[c * C + i]; err += d * d; nrm += ref[c * C + i] * (double) ref[c * C + i]; }
            if (!(nrm > 0 && err / nrm < 1e-6)) { bad++; }
        }
        if (dev != cpu) {
            printf("nodes far behind: %d of %d calls wrong, the store lies %d nodes behind its join\n", bad, calls, apart);
            CHECK(apart > 16);
            CHECK(bad == 0);
        }
        ggml_backend_sched_free(sched);
        ggml_free(ctx);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    }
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

    moved_ahead(gpu, cpu);
    computed_first_input(gpu, cpu, 20);
    experts_in_graph_memory(gpu, cpu, 20);
    nodes_far_behind(gpu, cpu, 20);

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
