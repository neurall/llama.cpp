// A weight that lies only in its file (no bytes in RAM) and is read by the graph in parts, as GLM 5.3 reads blk.N.hc_attn_base: every part must come from the file, at its
// own place in the weight. Before the fix only a view of the whole weight did; a part was copied from the weight's no-access space (crash at the load probe, 6 GB VRAM /
// 16 GB RAM, 2026-12-27). Here the weight's RAM holds wrong bytes instead of none, so the old rule gives a wrong sum. Needs a GPU, skips without.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-fork.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

typedef const void * (*read_fn_t)(const ggml_tensor * weight, size_t off, size_t n, void * dst, size_t cap, void * ud);
extern "C" {
    GGML_API void ggml_backend_set_moe_read_fn_fork(read_fn_t fn, void * user_data);   // ggml-backend.cpp (no shared header)
    GGML_API void ggml_backend_sched_set_dense_pf_fork(ggml_backend_sched_t sched, bool on);
    GGML_API int64_t ggml_backend_order_check_fork(int on);
    GGML_API void ggml_backend_sched_prefetch_renew_fork(ggml_backend_sched_t sched, ggml_backend_dev_t dev);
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

// Matrices in RAM go to the card ahead of their matmul, on a stream of their own (the staging ring). Where its places lie, the pass before may still compute, or somebody else's
// bytes are still being read: the first copy has to wait for the card's compute stream then. Gemma 4 31B, 2026-12-27: a prompt's last pass was smaller than the pass before it
// and placed by a kept plan, which drains nothing; the first copies ran over memory that pass was still using, garbage in 2 of 3 second answers.
static int copies_ahead_wait_for_the_card(ggml_backend_t gpu, ggml_backend_t cpu) {
    ggml_backend_dev_t dev = ggml_backend_get_device(gpu);
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev, &props);
    if (!props.caps.async || !props.caps.events) { printf("SKIP  copies ahead: the card has no events\n"); return 0; }
    const int64_t n = 2048, cols[2] = { 4096, 1024 };   // the tokens of the pass before, and of the smaller one after it
    const int n_w = 8, n_tail = 16;
    const float val = 3.0f, other = 5.0f;
    ggml_init_params ip = { ggml_tensor_overhead()*160 + ggml_graph_overhead(), nullptr, true };
    ggml_context * wctx = ggml_init(ip), * gctx = ggml_init(ip), * tctx = ggml_init(ip);
    std::vector<ggml_tensor *> w;
    for (int i = 0; i < n_w; i++) { w.push_back(ggml_new_tensor_2d(wctx, GGML_TYPE_F32, n, n)); }
    ggml_tensor * one = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n, n), * keep = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n, cols[0]), * read = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n, 3*n);
    ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(dev);
    ggml_backend_buffer_t wb = ggml_backend_alloc_ctx_tensors_from_buft(wctx, host ? host : ggml_backend_cpu_buffer_type());
    ggml_backend_buffer_t gb = ggml_backend_alloc_ctx_tensors(gctx, gpu);
    ggml_backend_buffer_t pool = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(gpu), (size_t) 256 << 20);
    if (!wb || !gb || !pool) { printf("FAIL: no memory\n"); return 1; }
    ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<float> v(n*n);
    const auto diag = [&](ggml_tensor * t, float d) { for (int64_t i = 0; i < n*n; i++) { v[i] = i % (n + 1) == 0 ? d : 0.0f; } ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t)); };
    for (int i = 0; i < n_w; i++) { diag(w[i], i % 2 ? 0.5f : 2.0f); }
    diag(one, 1.0f);

    ggml_backend_t be[2] = { gpu, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(be, nullptr, 2, 256, false, true);
    ggml_backend_sched_set_dense_pf_fork(sched, true);
    ggml_backend_sched_set_prefetch_experts_slots(sched, 3);
    ggml_backend_sched_set_external_buffer(sched, gpu, pool, 0, ggml_backend_buffer_get_size(pool));
    std::vector<ggml_context *> ctxs;
    size_t at = 0, slot = 0;
    // a pass: the matrices from RAM one after the other; the first pass goes on computing behind them and writes its result down (as a pass writes the KV)
    const auto pass = [&](int k) {
        ggml_context * ctx = ggml_init(ip);
        ctxs.push_back(ctx);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, cols[k]), * y = x;
        ggml_set_input(x);
        for (int i = 0; i < n_w; i++) { y = ggml_mul_mat(ctx, w[i], y); }
        if (k == 0) { for (int i = 0; i < n_tail; i++) { y = ggml_mul_mat(ctx, one, y); } y = ggml_cpy(ctx, y, keep); } else { ggml_set_output(y); }
        ggml_build_forward_expand(gf, y);
        ggml_backend_sched_reset(sched);
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) { ggml_backend_sched_set_tensor_backend(sched, ggml_graph_node(gf, i), gpu); }
        if (!ggml_backend_sched_alloc_graph(sched, gf)) { return false; }
        slot = ggml_backend_sched_prefetch_slot_bytes_dev(sched, dev);
        at   = GGML_PAD(ggml_backend_sched_graph_peak(sched, gpu), 256);
        if (slot == 0 || at + 3*slot > ggml_backend_buffer_get_size(pool)) { return false; }
        ggml_backend_sched_set_prefetch_region_dev(sched, dev, pool, at, 3*slot, true);
        std::vector<float> in(n*cols[k], val);
        ggml_backend_tensor_set(x, in.data(), 0, ggml_nbytes(x));
        return ggml_backend_sched_graph_compute_async(sched, gf) == GGML_STATUS_SUCCESS;
    };
    const auto wrong = [&](const ggml_tensor * t, float want) {
        std::vector<float> r(ggml_nelements(t));
        ggml_backend_tensor_get(t, r.data(), 0, ggml_nbytes(t));
        size_t b = 0;
        for (float f : r) { b += f != want; }
        return b;
    };
    int bad = 0;
    const bool no_rule = getenv("GGML_SCHED_FENCE") && atoi(getenv("GGML_SCHED_FENCE")) == 0;   // the rule switched off: the order check has to name it every time
    const auto order = [&](const char * what) {
        const int64_t v = ggml_backend_order_check_fork(-1);
        printf("%s  %s: %lld uses of the same bytes with no fence between them\n", (v != 0) == no_rule ? "OK  " : "FAIL", what, (long long) v);
        bad += (v != 0) != no_rule;
    };
    ggml_backend_order_check_fork(1);
    for (int run = 0; run < 4; run++) {
        int64_t st[4];
        ggml_backend_sched_realloc_stats_fork(st, true);
        ggml_backend_tensor_memset(keep, 0, 0, ggml_nbytes(keep));
        if (!pass(0) || !pass(1)) { printf("FAIL: copies ahead: no memory or no compute\n"); return 1; }
        ggml_backend_sched_synchronize(sched);
        ggml_backend_sched_realloc_stats_fork(st, true);
        const size_t b = wrong(keep, val);
        printf("%s  copies ahead of a smaller pass, its graph placed by %s: %zu of %lld values of the pass before wrong\n", b ? "FAIL" : "OK  ", st[3] > 0 ? "a kept plan" : "a new plan (drained)",
               b, (long long) ggml_nelements(keep));
        bad += b != 0 && !no_rule;
        if (run > 0 && st[3] == 0) { printf("FAIL: no kept plan: this run shows nothing\n"); bad++; }
    }
    order("copies ahead of a smaller pass");
    // the same place, but its bytes went to somebody else since: the card's compute stream holds their last reader (the pool lets it wait for its copies card -> RAM)
    ggml_tensor * old = ggml_new_tensor_2d(tctx, GGML_TYPE_F32, n, 3*n);
    if (ggml_nbytes(old) > 3*slot || ggml_backend_tensor_alloc(pool, old, (char *) ggml_backend_buffer_get_base(pool) + at) != GGML_STATUS_SUCCESS) { printf("FAIL: copies ahead: no place\n"); return 1; }
    ggml_cgraph * tail = ggml_new_graph(tctx);
    ggml_tensor * y = keep;
    for (int i = 0; i < n_tail; i++) { y = ggml_mul_mat(tctx, one, y); }
    ggml_build_forward_expand(tail, y);
    ggml_build_forward_expand(tail, ggml_cpy(tctx, old, read));
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
    if (!ggml_gallocr_alloc_graph(ga, tail)) { printf("FAIL: copies ahead: no memory\n"); return 1; }
    for (int run = 0; run < 3; run++) {
        std::vector<float> in(ggml_nelements(old), other);
        ggml_backend_tensor_set(old, in.data(), 0, ggml_nbytes(old));
        ggml_backend_graph_compute_async(gpu, tail);
        ggml_backend_sched_prefetch_renew_fork(sched, dev);
        if (!pass(1)) { printf("FAIL: copies ahead: no compute\n"); return 1; }
        ggml_backend_sched_synchronize(sched);
        const size_t b = wrong(read, other);
        printf("%s  copies ahead into bytes another owner still reads: %zu of %lld values read wrong\n", b ? "FAIL" : "OK  ", b, (long long) ggml_nelements(read));
        bad += b != 0 && !no_rule;
    }
    order("copies ahead into another owner's bytes");
    {   // another scheduler with a queue of its own (a draft, a picture encoder) computed there since: nobody tells the ring, the bytes do
        ggml_backend_t gpu2 = ggml_backend_dev_init(dev, nullptr);
        ggml_backend_t be2[2] = { gpu2, cpu };
        ggml_backend_sched_t s2 = ggml_backend_sched_new(be2, nullptr, 2, 256, false, true);
        ggml_backend_sched_set_external_buffer(s2, gpu2, pool, at, 3*slot);
        for (int run = 0; run < 3; run++) {
            ggml_context * ctx = ggml_init(ip);
            ctxs.push_back(ctx);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_tensor * h = ggml_mul_mat(ctx, one, ggml_view_2d(ctx, keep, n, cols[1], keep->nb[1], 0));
            for (int i = 0; i < 6*n_tail; i++) { h = ggml_mul_mat(ctx, one, h); }
            ggml_build_forward_expand(gf, ggml_cpy(ctx, h, ggml_view_2d(ctx, read, n, cols[1], read->nb[1], 0)));
            ggml_backend_tensor_set(keep, std::vector<float>(n*cols[0], val).data(), 0, ggml_nbytes(keep));
            ggml_backend_sched_reset(s2);
            for (int i = 0; i < ggml_graph_n_nodes(gf); i++) { ggml_backend_sched_set_tensor_backend(s2, ggml_graph_node(gf, i), gpu2); }
            if (!ggml_backend_sched_alloc_graph(s2, gf) || ggml_backend_sched_graph_compute_async(s2, gf) != GGML_STATUS_SUCCESS || !pass(1)) { printf("FAIL: copies ahead: second scheduler\n"); return 1; }
            ggml_backend_sched_synchronize(sched);
            ggml_backend_sched_synchronize(s2);
            std::vector<float> r(n*cols[1]);
            ggml_backend_tensor_get(read, r.data(), 0, r.size()*sizeof(float));
            size_t b = 0;
            for (float f : r) { b += f != val; }
            printf("%s  copies ahead into bytes another scheduler computes in: %zu of %zu values wrong\n", b ? "FAIL" : "OK  ", b, r.size());
            bad += b != 0 && !no_rule;
        }
        order("copies ahead where another scheduler computes");
        ggml_backend_sched_free(s2);
        ggml_backend_free(gpu2);
    }
    ggml_backend_order_check_fork(0);
    ggml_backend_sched_free(sched);
    ggml_gallocr_free(ga);
    ggml_backend_buffer_free(pool); ggml_backend_buffer_free(gb); ggml_backend_buffer_free(wb);
    for (auto * c : ctxs) { ggml_free(c); }
    ggml_free(tctx); ggml_free(gctx); ggml_free(wctx);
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
    fail += copies_ahead_wait_for_the_card(gpu, cpu);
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
