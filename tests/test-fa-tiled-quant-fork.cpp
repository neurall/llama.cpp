// CPU flash attention over a quantized K/V cache: the tiled path (64 queries or more, ggml-cpu/ops.cpp, upstream's quantized tiled FA merged in CP3)
// against the vec path the same queries take in slices of 32, both against the f32 cache. The vec path quantizes the queries to the cache's dot type,
// the tiled one turns the cache rows to f32: the tiled error must be finite and no larger than the vec path's. CPU only, no model.
#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); g_fail++; } } while (0)
static int g_fail = 0;

// one case: n_q queries over n_kv cells; returns the largest |tiled - sliced| and counts non-finite outputs
static void run(ggml_backend_t cpu, ggml_type kv_type, int64_t D, int64_t n_q, int64_t n_kv, int64_t n_head, float scale, bool causal) {
    ggml_init_params ip = { 256 * ggml_tensor_overhead() + ggml_graph_overhead_custom(1024, false), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * q  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n_q, n_head);
    ggml_tensor * kf = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n_kv, n_head);
    ggml_tensor * vf = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n_kv, n_head);
    ggml_tensor * m  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, n_q);
    for (ggml_tensor * t : { q, kf, vf, m }) { ggml_set_input(t); }
    ggml_tensor * k = ggml_cpy(ctx, kf, ggml_new_tensor_3d(ctx, kv_type, D, n_kv, n_head));
    ggml_tensor * v = ggml_cpy(ctx, vf, ggml_new_tensor_3d(ctx, kv_type, D, n_kv, n_head));
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 1024, false);
    ggml_tensor * full = ggml_flash_attn_ext(ctx, q, k, v, m, scale, 0.0f, 0.0f);   // [D, n_head, n_q]
    ggml_set_output(full);
    ggml_build_forward_expand(gf, full);
    ggml_tensor * ref = ggml_flash_attn_ext(ctx, q, kf, vf, m, scale, 0.0f, 0.0f);   // the f32 cache
    ggml_set_output(ref);
    ggml_build_forward_expand(gf, ref);
    std::vector<ggml_tensor *> parts;
    const int64_t sl = 32;
    for (int64_t t0 = 0; t0 < n_q; t0 += sl) {
        const int64_t nt = std::min(sl, n_q - t0);
        ggml_tensor * qs = ggml_view_3d(ctx, q, D, nt, n_head, q->nb[1], q->nb[2], t0 * q->nb[1]);
        ggml_tensor * ms = ggml_view_2d(ctx, m, n_kv, nt, m->nb[1], t0 * m->nb[1]);
        ggml_tensor * o  = ggml_flash_attn_ext(ctx, qs, k, v, ms, scale, 0.0f, 0.0f);
        ggml_set_output(o);
        ggml_build_forward_expand(gf, o);
        parts.push_back(o);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    CHECK(buf);

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto fill = [&](ggml_tensor * t, float s) { std::vector<float> d(ggml_nelements(t)); for (float & x : d) { x = s * nd(rng); } ggml_backend_tensor_set(t, d.data(), 0, d.size() * sizeof(float)); };
    fill(q, 1.0f); fill(kf, 1.0f); fill(vf, 1.0f);
    std::vector<ggml_fp16_t> md(n_kv * n_q);
    for (int64_t i = 0; i < n_q; ++i) {
        for (int64_t j = 0; j < n_kv; ++j) { md[i * n_kv + j] = ggml_fp32_to_fp16(causal && j > (n_kv - n_q) + i ? -INFINITY : 0.0f); }
    }
    ggml_backend_tensor_set(m, md.data(), 0, md.size() * sizeof(ggml_fp16_t));
    CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);

    std::vector<float> a(ggml_nelements(full)), r(ggml_nelements(ref));
    ggml_backend_tensor_get(full, a.data(), 0, a.size() * sizeof(float));
    ggml_backend_tensor_get(ref, r.data(), 0, r.size() * sizeof(float));
    double e_tiled = 0.0, e_vec = 0.0;
    int64_t n_bad = 0;
    for (size_t p = 0; p < parts.size(); ++p) {
        std::vector<float> b(ggml_nelements(parts[p]));
        ggml_backend_tensor_get(parts[p], b.data(), 0, b.size() * sizeof(float));
        const int64_t t0 = (int64_t) p * sl, nt = parts[p]->ne[2];
        for (int64_t t = 0; t < nt; ++t) {
            for (int64_t h = 0; h < n_head; ++h) {
                for (int64_t d = 0; d < D; ++d) {
                    const size_t i = ((t0 + t) * n_head + h) * D + d;
                    const float x = a[i], y = b[(t * n_head + h) * D + d];
                    if (!std::isfinite(x) || !std::isfinite(y)) { n_bad++; continue; }
                    e_tiled += (x - r[i]) * (double) (x - r[i]);
                    e_vec   += (y - r[i]) * (double) (y - r[i]);
                }
            }
        }
    }
    const bool ok = n_bad == 0 && e_tiled <= 1.5 * e_vec + 1e-6;   // f16 rows: both near zero
    if (!ok) { g_fail++; }
    printf("%s %s D=%lld n_q=%lld n_kv=%lld heads=%lld scale=%g: squared error against f32, tiled %.3e, vec %.3e, non-finite %lld\n", ok ? "ok  " : "FAIL",
           ggml_type_name(kv_type), (long long) D, (long long) n_q, (long long) n_kv, (long long) n_head, scale, e_tiled, e_vec, (long long) n_bad);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main() {
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!cpu) { fprintf(stderr, "no CPU backend\n"); return 1; }
    for (ggml_type t : { GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
        for (int64_t n_q : { (int64_t) 64, (int64_t) 200 }) {
            for (float s : { 1.0f, 0.125f }) {
                run(cpu, t, 64, n_q, 256, 2, s, true);
            }
        }
    }
    ggml_backend_free(cpu);
    printf("test-fa-tiled-quant-fork: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
