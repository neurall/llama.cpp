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
    GGML_API size_t ggml_backend_sched_dense_ring_fork(ggml_backend_sched_t sched, ggml_backend_dev_t dev, size_t room, double link, double rate, int hand, size_t * send_b, double * rows, double * wait_s);
    GGML_API void ggml_backend_sched_dense_pf_took_fork(uint64_t * bytes, uint64_t * n);
    GGML_API int64_t ggml_backend_order_check_fork(int on);
    GGML_API void ggml_backend_sched_prefetch_renew_fork(ggml_backend_sched_t sched, ggml_backend_dev_t dev);
    typedef bool (*xcopy_ahead_t)(ggml_backend_t src, ggml_backend_t dst, const ggml_tensor * t, ggml_tensor * cpy);
    GGML_API xcopy_ahead_t ggml_backend_sched_set_xcopy_ahead(xcopy_ahead_t fn);
    GGML_API void ggml_backend_sched_land_ahead_fork(ggml_backend_sched_t sched, bool on);
    GGML_API void ggml_backend_sched_send_early_fork(bool on);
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
static int copies_ahead_wait_for_the_card(ggml_backend_t gpu, ggml_backend_t cpu, int places) {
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
    ggml_tensor * one = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n, n), * keep = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n, cols[0]), * read = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n, places*n);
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
    ggml_backend_sched_set_prefetch_experts_slots(sched, places);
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
        if (slot == 0 || at + places*slot > ggml_backend_buffer_get_size(pool)) { return false; }
        ggml_backend_sched_set_prefetch_region_dev(sched, dev, pool, at, places*slot, true);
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
    ggml_tensor * old = ggml_new_tensor_2d(tctx, GGML_TYPE_F32, n, places*n);
    if (ggml_nbytes(old) > places*slot || ggml_backend_tensor_alloc(pool, old, (char *) ggml_backend_buffer_get_base(pool) + at) != GGML_STATUS_SUCCESS) { printf("FAIL: copies ahead: no place\n"); return 1; }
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
        ggml_backend_sched_set_external_buffer(s2, gpu2, pool, at, places*slot);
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

// Two cards that hold one half of the rows each read the other one's half in every layer (a video network cut by tokens): the copies run beside the cards' kernels, into memory taken before the
// split that reads them. And one card that feeds the other, slower one: it makes new rows faster than they leave, so it needs their memory again before they are sent, and they arrive while the
// slow card still reads what lay in their place. Same bits as when the reader fetches them itself, and no two uses of the same bytes without a fence between them.
static xcopy_ahead_t g_ahead = nullptr;
static int g_sent = 0, g_landed = 0;
static bool count_ahead(ggml_backend_t src, ggml_backend_t dst, const ggml_tensor * t, ggml_tensor * cpy) {
    const bool ok = g_ahead(src, dst, t, cpy);
    if (t && ok) { (cpy ? g_landed : g_sent)++; }
    return ok;
}
static int rows_cross_beside_the_kernels(ggml_backend_t card0, ggml_backend_t card1, ggml_backend_t cpu) {
    g_ahead = ggml_backend_sched_set_xcopy_ahead(count_ahead);
    if (!g_ahead) { ggml_backend_sched_set_xcopy_ahead(nullptr); printf("SKIP  rows beside the kernels: these cards do not send ahead\n"); return 0; }
    const int64_t n = 1024, rows = 3000;
    const int n_layer = 12;
    ggml_backend_t be[3] = { card0, card1, cpu };
    ggml_init_params ip = { ggml_tensor_overhead()*(40*n_layer + 8) + ggml_graph_overhead(), nullptr, true };
    ggml_context * wctx[2] = { ggml_init(ip), ggml_init(ip) };
    ggml_backend_buffer_t wb[2];
    std::vector<ggml_tensor *> w[2];   // keys, values, queries of each layer, the same on both cards; the last one only turns the sign: what goes through it many times keeps its size
    for (int j = 0; j < 2; j++) {
        for (int i = 0; i < 3*n_layer + 1; i++) { w[j].push_back(ggml_new_tensor_2d(wctx[j], GGML_TYPE_F32, n, n)); }
        wb[j] = ggml_backend_alloc_ctx_tensors(wctx[j], be[j]);
        if (!wb[j]) { printf("FAIL: rows beside the kernels: no memory\n"); return 1; }
        ggml_backend_buffer_set_usage(wb[j], GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        uint32_t r = 1;
        std::vector<float> v(n*n);
        for (auto * t : w[j]) { for (float & f : v) { r = r*1664525 + 1013904223; f = ((int) (r >> 16) % 1001 - 500)/20000.0f; } ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t)); }
        for (int64_t i = 0; i < n*n; i++) { v[i] = i % (n + 1) == 0 ? -1.0f : 0.0f; }
        ggml_backend_tensor_set(w[j].back(), v.data(), 0, ggml_nbytes(w[j].back()));
    }
    int bad = 0;
    std::vector<float> want, v(2*n*rows);
    for (int way = 0; way < 6; way++) {   // the reader fetches; sent ahead; sent and landed ahead
        const bool feed = way > 2;
        const int  most = feed ? n_layer - 1 : 4*n_layer;
        if (way == 3) { want.clear(); }
        ggml_backend_sched_t sched = ggml_backend_sched_new(be, nullptr, 3, 1024, false, true);
        ggml_backend_sched_send_early_fork(way%3 > 0);
        ggml_backend_sched_land_ahead_fork(sched, way%3 == 2);
        ggml_backend_order_check_fork(1);
        for (int run = 0; run < 3; run++) {
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            std::vector<std::pair<ggml_tensor *, int>> at;   // who computes what
            ggml_tensor * in[2], * x[2];
            for (int j = 0; j < 2; j++) { in[j] = x[j] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, rows); ggml_set_input(in[j]); }
            for (int l = 0; feed && l < n_layer; l++) {
                ggml_tensor * before = x[0];
                at.push_back({ x[0] = ggml_scale(ctx, x[0], -0.875f), 0 });   // other values every time: old bytes in a used place show
                ggml_build_forward_expand(gf, x[0]);
                for (int i = 0; i < 20; i++) { at.push_back({ x[1] = ggml_mul_mat(ctx, w[1].back(), x[1]), 1 }); }
                at.push_back({ x[1] = ggml_add(ctx, x[1], before), 1 });
                ggml_build_forward_expand(gf, x[1]);
            }
            for (int l = 0; !feed && l < n_layer; l++) {
                ggml_tensor * part[3][2];
                for (int i = 0; i < 3; i++) { for (int j = 0; j < 2; j++) { at.push_back({ part[i][j] = ggml_mul_mat(ctx, w[j][3*l + i], x[j]), j }); ggml_build_forward_expand(gf, part[i][j]); } }
                for (int j = 0; j < 2; j++) {
                    x[j] = part[2][j];
                    for (int i = 0; i < 2; i++) {
                        ggml_tensor * both = ggml_concat(ctx, part[i][0], part[i][1], 1);
                        at.push_back({ both, j });
                        at.push_back({ x[j] = ggml_add(ctx, x[j], ggml_view_2d(ctx, both, n, rows, both->nb[1], j ? 0 : rows*both->nb[1])), j });
                    }
                    ggml_build_forward_expand(gf, x[j]);
                }
            }
            for (int j = 0; j < 2; j++) { ggml_set_output(x[j]); }
            g_sent = g_landed = 0;
            ggml_backend_sched_reset(sched);
            for (auto & p : at) { ggml_backend_sched_set_tensor_backend(sched, p.first, be[p.second]); }
            if (!ggml_backend_sched_alloc_graph(sched, gf)) { printf("FAIL: rows beside the kernels: no memory\n"); return 1; }
            for (size_t i = 0; i < v.size(); i++) { v[i] = (float) (i % 977)/977.0f - 0.5f; }
            for (int j = 0; j < 2; j++) { ggml_backend_tensor_set(in[j], v.data() + j*n*rows, 0, ggml_nbytes(in[j])); }
            if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) { printf("FAIL: rows beside the kernels: compute\n"); return 1; }
            for (int j = 0; j < 2; j++) { ggml_backend_tensor_get(x[j], v.data() + j*n*rows, 0, ggml_nbytes(x[j])); }
            ggml_free(ctx);
            if (want.empty()) { want = v; }
            size_t b = 0;
            for (size_t i = 0; i < v.size(); i++) { b += !(v[i] == want[i]); }
            const bool all = way%3 == 0 ? g_sent == 0 && g_landed == 0 : run == 0 || (g_sent == most && g_landed == (way%3 == 2 ? most : 0));   // the first run makes the blocks they go through
            printf("%s  rows that cross%s, %s: %d sent ahead, %d landed ahead, %zu of %zu values differ\n", b || !all ? "FAIL" : "OK  ", feed ? " to a slower card" : "",
                   way%3 == 0 ? "fetched by the reader" : way%3 == 1 ? "sent beside the kernels" : "sent and landed beside the kernels", g_sent, g_landed, b, v.size());
            bad += b != 0 || !all;
        }
        const int64_t races = ggml_backend_order_check_fork(0);
        printf("%s  rows that cross: %lld uses of the same bytes with no fence between them\n", races ? "FAIL" : "OK  ", (long long) races);
        bad += races != 0;
        ggml_backend_sched_free(sched);
    }
    {   // sent and never asked for, as by a graph that ends early: forgetting it waits for the copy, or the next one through the same block meets it there
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, rows);
        for (int i = 0; i < 60; i++) { x = ggml_mul_mat(ctx, w[0].back(), x); }
        ggml_build_forward_expand(gf, x);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, card0);
        const int64_t t0 = ggml_time_us();
        ggml_backend_graph_compute_async(card0, gf);
        const bool sent = g_ahead(card0, card1, x, nullptr);
        g_ahead(nullptr, nullptr, nullptr, nullptr);
        const int64_t t1 = ggml_time_us();
        ggml_backend_synchronize(card0);
        const int64_t left = ggml_time_us() - t1;
        const bool ok = sent && 4*left < t1 - t0;
        printf("%s  rows that cross, never asked for: forgotten after %lld us, %lld us of the card's work were left then\n", ok ? "OK  " : "FAIL", (long long) (t1 - t0), (long long) left);
        bad += !ok;
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_sched_send_early_fork(true);
    ggml_backend_sched_set_xcopy_ahead(g_ahead);
    for (int j = 0; j < 2; j++) { ggml_backend_buffer_free(wb[j]); ggml_free(wctx[j]); }
    return bad;
}

// A graph whose inputs lie on the card: the first matrix in RAM is behind other nodes of a split without inputs. It starts a split of its own like the others, only then it goes ahead
static int first_matrix_goes_ahead(ggml_backend_t gpu, ggml_backend_t cpu) {
    const int n_w = 4;
    const int64_t n = 256;
    ggml_init_params ip = { ggml_tensor_overhead()*32 + ggml_graph_overhead(), nullptr, true };
    ggml_context * wctx = ggml_init(ip), * ctx = ggml_init(ip);
    std::vector<ggml_tensor *> w;
    for (int i = 0; i < n_w; i++) { w.push_back(ggml_new_tensor_2d(wctx, GGML_TYPE_F32, n, n)); }
    ggml_backend_dev_t dev = ggml_backend_get_device(gpu);
    ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(dev);
    ggml_backend_buffer_t wb = ggml_backend_alloc_ctx_tensors_from_buft(wctx, host ? host : ggml_backend_cpu_buffer_type());
    ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_t be[2] = { gpu, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(be, nullptr, 2, 64, false, true);
    ggml_backend_sched_set_dense_pf_fork(sched, true);
    ggml_backend_sched_set_prefetch_experts_slots(sched, 3);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, 8);
    ggml_set_input(x);
    ggml_tensor * y = ggml_scale(ctx, x, 2.0f);
    for (int i = 0; i < n_w; i++) { y = ggml_mul_mat(ctx, w[i], y); }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_backend_sched_set_tensor_backend(sched, x, gpu);
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) { ggml_backend_sched_set_tensor_backend(sched, ggml_graph_node(gf, i), gpu); }
    double rows = 0.0, wait = 0.0;
    size_t ahead = 0;
    const bool ok = ggml_backend_sched_alloc_graph(sched, gf);
    const size_t all = n_w*ggml_nbytes(w[0]), room = 100*all, buf = ggml_backend_sched_dense_ring_fork(sched, dev, room, 0.0, 0.0, 1, &ahead, &rows, &wait);
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(wb);
    ggml_free(ctx);
    ggml_free(wctx);
    if (!ok || ahead != all) { printf("FAIL: %zu of %zu bytes can go ahead of a graph with its inputs on the card\n", ahead, all); return 1; }
    if (buf != 2*ggml_nbytes(w[0]) || rows != 8.0) { printf("FAIL: a buffer of %zu bytes for matrices of %zu read once over %.0f rows, two of them are enough\n", buf, ggml_nbytes(w[0]), rows); return 1; }
    printf("ok: every matrix can go ahead of a graph with its inputs on the card\n");
    return 0;
}

// A layer in pieces reads its matrices once per piece: the first one is read again behind the others. Its place is not free before that, however few places there are
static int a_matrix_read_again_keeps_its_place(ggml_backend_t gpu, ggml_backend_t cpu, int places) {
    ggml_backend_dev_t dev = ggml_backend_get_device(gpu);
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev, &props);
    if (!props.caps.async || !props.caps.events) { return 0; }
    const int64_t n = 1024;
    const float by[5] = { 2.0f, 3.0f, 5.0f, 7.0f, 11.0f };
    ggml_init_params ip = { ggml_tensor_overhead()*32 + ggml_graph_overhead(), nullptr, true };
    ggml_context * wctx = ggml_init(ip), * ctx = ggml_init(ip);
    std::vector<ggml_tensor *> w;
    for (int i = 0; i < 5; i++) { w.push_back(ggml_new_tensor_2d(wctx, GGML_TYPE_F32, n, n)); }
    ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(dev);
    ggml_backend_buffer_t wb   = ggml_backend_alloc_ctx_tensors_from_buft(wctx, host ? host : ggml_backend_cpu_buffer_type());
    ggml_backend_buffer_t pool = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(gpu), (size_t) 64 << 20);
    if (!wb || !pool) { printf("FAIL: no memory\n"); return 1; }
    ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (int k = 0; k < 5; k++) {
        std::vector<float> v(n*n, 0.0f);
        for (int64_t i = 0; i < n; i++) { v[i*(n + 1)] = by[k]; }
        ggml_backend_tensor_set(w[k], v.data(), 0, ggml_nbytes(w[k]));
    }
    ggml_backend_t be[2] = { gpu, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(be, nullptr, 2, 64, false, true);
    ggml_backend_sched_set_dense_pf_fork(sched, true);
    ggml_backend_sched_set_prefetch_experts_slots(sched, places);
    ggml_backend_sched_set_external_buffer(sched, gpu, pool, 0, ggml_backend_buffer_get_size(pool));
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, 64), * y = x;
    ggml_set_input(x);
    float want = 1.0f;
    for (int k : { 0, 1, 2, 3, 4, 0 }) { y = ggml_mul_mat(ctx, w[k], y); want *= by[k]; }
    ggml_set_output(y);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) { ggml_backend_sched_set_tensor_backend(sched, ggml_graph_node(gf, i), gpu); }
    size_t b = 1, slot = 0, need = 0, send = 0;
    double rows = 0.0, wait = 0.0, before = 0.0;
    if (ggml_backend_sched_alloc_graph(sched, gf)) {
        slot = ggml_backend_sched_prefetch_slot_bytes_dev(sched, dev);
        need = ggml_backend_sched_dense_ring_fork(sched, dev, ggml_backend_buffer_get_size(pool), 0.0, 0.0, 1, &send, &rows, &wait);
        before = wait;
        const size_t at = GGML_PAD(ggml_backend_sched_graph_peak(sched, gpu), 256);
        ggml_backend_sched_set_prefetch_region_dev(sched, dev, pool, at, places*slot, true);
        std::vector<float> r(n*64, 1.0f);
        ggml_backend_tensor_set(x, r.data(), 0, ggml_nbytes(x));
        if (at + places*slot <= ggml_backend_buffer_get_size(pool) && ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS) {
            ggml_backend_tensor_get(y, r.data(), 0, ggml_nbytes(y));
            b = 0;
            for (float f : r) { b += f != want; }
            ggml_backend_sched_synchronize(sched);
            size_t s = 0;
            ggml_backend_sched_dense_ring_fork(sched, dev, ggml_backend_buffer_get_size(pool), 25e9, 0.0, 0, &s, &rows, &wait);
        }
    }
    if (wait < 0.0) { printf("FAIL: the pass was not timed on the card (%.0f before it, %.0f after)\n", before, wait); b = 1; }
    uint64_t sent = 0, sent_n = 0;
    ggml_backend_sched_dense_pf_took_fork(&sent, &sent_n);
    const bool ok = b == 0 && sent_n >= 2 && need == 3*slot && send == 5*slot;   // the one read again, the one read now, the next
    printf("%s  a matrix read again, room for %d: %zu values wrong, %llu matrices went ahead, a buffer of %zu bytes for matrices of %zu\n", ok ? "OK  " : "FAIL", places, b, (unsigned long long) sent_n, need, slot);
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(wb);
    ggml_backend_buffer_free(pool);
    ggml_free(ctx);
    ggml_free(wctx);
    return ok ? 0 : 1;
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
    for (int places : { 3, 2 }) { printf("%d places\n", places); fail += copies_ahead_wait_for_the_card(gpu, cpu, places); }
    for (int places : { 3, 2 }) { fail += a_matrix_read_again_keeps_its_place(gpu, cpu, places); }
    fail += first_matrix_goes_ahead(gpu, cpu);
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {   // a second card of the same kind
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (dev == gdev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU || ggml_backend_dev_backend_reg(dev) != ggml_backend_dev_backend_reg(gdev)) { continue; }
        ggml_backend_t gpu2 = ggml_backend_dev_init(dev, nullptr);
        fail += rows_cross_beside_the_kernels(gpu, gpu2, cpu);
        ggml_backend_free(gpu2);
        break;
    }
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
