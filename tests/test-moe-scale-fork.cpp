// fork: a cache chain's per-expert scale (src/llama-moe-scale-fork.h) on the CPU backend. The chain reads blocks by slot ids (a pool whose blocks hold the
// experts in another order), its products are scaled by the picks' expert ids: the result must equal the plain chain (the expert tensor by expert ids, each
// product times its expert's scale), computed here by a loop. Gathered by the slot ids instead, the same ops must differ (the test can fail). No scale: m as it is.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "../src/llama-moe-scale-fork.h"

#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    ggml_backend_load_all();
    ggml_backend_t be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!be) { printf("test-moe-scale-fork: no CPU backend: FAILED\n"); return 1; }

    const int E = 6, K = 32, N = 8, U = 3, T = 5;
    const int perm[E] = { 4, 0, 5, 2, 1, 3 };   // block b holds expert perm[b]
    int table[E];
    for (int b = 0; b < E; ++b) { table[perm[b]] = b; }
    auto w_at = [](int e, int n, int k) { return 0.01f * (float) ((e * 37 + n * 11 + k * 5) % 23) - 0.1f; };
    std::vector<float> w((size_t) E * N * K), pool((size_t) E * N * K), x((size_t) T * K), s(E);
    for (int e = 0; e < E; ++e) {
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
                w[((size_t) e * N + n) * K + k]          = w_at(e, n, k);
                pool[((size_t) table[e] * N + n) * K + k] = w_at(e, n, k);
            }
        }
        s[e] = 1e-4f * (float) (e + 1);   // as Inkling 2's: about 1e-4, a different one per expert
    }
    for (int t = 0; t < T; ++t) { for (int k = 0; k < K; ++k) { x[(size_t) t * K + k] = 0.1f * (float) ((t * 7 + k * 3) % 13) - 0.6f; } }
    std::vector<int32_t> ids((size_t) T * U), slots((size_t) T * U);
    for (int t = 0; t < T; ++t) {
        for (int u = 0; u < U; ++u) { ids[(size_t) t * U + u] = (t + 2 * u) % E; slots[(size_t) t * U + u] = table[ids[(size_t) t * U + u]]; }
    }

    ggml_init_params ip = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tp  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, N, E); ggml_set_input(tp);
    ggml_tensor * tx  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, T); ggml_set_input(tx);
    ggml_tensor * tid = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, U, T);    ggml_set_input(tid);
    ggml_tensor * tsl = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, U, T);    ggml_set_input(tsl);
    ggml_tensor * ts  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);       ggml_set_input(ts);
    int n_pin = 0;
    auto pin = [&](ggml_tensor * t) { n_pin++; return t; };
    ggml_tensor * m_slots = ggml_mul_mat_id(ctx, tp, tx, tsl);
    ggml_tensor * good = moe_expert_scale_fork(ctx, m_slots, ts, tid, pin);   // the rule: blocks by slots, scales by experts
    ggml_tensor * bad  = moe_expert_scale_fork(ctx, ggml_mul_mat_id(ctx, tp, tx, tsl), ts, tsl, pin);   // scales by slots: wrong
    ggml_tensor * none = moe_expert_scale_fork(ctx, m_slots, nullptr, tid, pin);
    ggml_set_output(good); ggml_set_output(bad);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, good);
    ggml_build_forward_expand(gf, bad);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    if (!ggml_gallocr_alloc_graph(ga, gf)) { printf("test-moe-scale-fork: graph allocation: FAILED\n"); return 1; }
    ggml_backend_tensor_set(tp,  pool.data(),  0, ggml_nbytes(tp));
    ggml_backend_tensor_set(tx,  x.data(),     0, ggml_nbytes(tx));
    ggml_backend_tensor_set(tid, ids.data(),   0, ggml_nbytes(tid));
    ggml_backend_tensor_set(tsl, slots.data(), 0, ggml_nbytes(tsl));
    ggml_backend_tensor_set(ts,  s.data(),     0, ggml_nbytes(ts));
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) { printf("test-moe-scale-fork: compute: FAILED\n"); return 1; }
    std::vector<float> og((size_t) T * U * N), ob(og.size());
    ggml_backend_tensor_get(good, og.data(), 0, ggml_nbytes(good));
    ggml_backend_tensor_get(bad,  ob.data(), 0, ggml_nbytes(bad));

    int n_bad = 0, n_diff = 0;
    for (int t = 0; t < T; ++t) {
        for (int u = 0; u < U; ++u) {
            const int e = ids[(size_t) t * U + u];
            for (int n = 0; n < N; ++n) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) { ref += (double) w[((size_t) e * N + n) * K + k] * x[(size_t) t * K + k]; }
                ref *= s[e];
                const size_t o = ((size_t) t * U + u) * N + n;
                const double tol = 1e-3 * std::fabs(ref) + 1e-9;
                n_bad  += std::fabs(og[o] - ref) > tol;
                n_diff += std::fabs(ob[o] - ref) > tol;
            }
        }
    }
    n_bad += n_diff == 0;      // the slot-gathered scales must miss somewhere, or the test proves nothing
    n_bad += none != m_slots;  // no scale: the product as it is, no op added
    n_bad += n_pin != 6;       // each scaled product: its repeat, gather and multiply placed by the caller
    printf("test-moe-scale-fork: %d bad (%d of %d values off when the scales follow the slots)\n", n_bad, n_diff, T * U * N);
    ggml_gallocr_free(ga);
    ggml_free(ctx);
    ggml_backend_free(be);
    return n_bad == 0 ? 0 : 1;
}
