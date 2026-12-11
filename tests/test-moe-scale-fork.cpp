// fork: a cache chain's per-expert scale (src/llama-moe-scale-fork.h) on the CPU backend. The chain reads blocks by slot ids (a pool whose blocks hold the
// experts in another order), its products are scaled by the picks' expert ids: the result must equal the plain chain (the expert tensor by expert ids, each
// product times its expert's scale), computed here by a loop. Gathered by the slot ids instead, the same ops must differ (the test can fail). No scale: m as it is.
// The host product of a decode chain (build_lora_mm_id's scaled form, expert ids): the skip table on moe_scaled_product_fork's node zeroes the picks the card
// holds and leaves the others right; the same table on the scale's multiply (the old placement) skips nothing, the CPU computes the card's picks too.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "../src/llama-moe-scale-fork.h"
#include "../ggml/src/ggml-op-slots-fork.h"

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

    const int32_t dummy = 99;   // the cache-absent slot (ggml_fork_mmid_set_cache_absent): the table's "not on the card"
    std::vector<int32_t> tbl(E);
    for (int e = 0; e < E; ++e) { tbl[e] = e % 2 == 0 ? table[e] : dummy; }   // experts 0, 2, 4 on the card

    ggml_init_params ip = { ggml_tensor_overhead() * 96 + ggml_graph_overhead(), nullptr, true };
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
    ggml_tensor * tw  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, N, E); ggml_set_input(tw);    // the host weights, expert order
    ggml_tensor * ttb = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, E);       ggml_set_input(ttb);
    ggml_tensor * tv  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N, 1, 1); ggml_set_input(tv);
    auto host_product = [&](bool on_product) {
        ggml_tensor * mm = ggml_mul_mat_id(ctx, tw, tx, tid);
        ggml_tensor * r  = moe_expert_scale_fork(ctx, mm, ts, tid, [](ggml_tensor * t) { return t; });
        ggml_tensor * p  = on_product ? moe_scaled_product_fork(r) : r;
        n_pin += p != (on_product ? mm : r);   // the helper must find the product under the scale
        p->src[GGML_FORK_MMID_SRC_TABLE] = ttb;
        ggml_fork_mmid_set_cache_absent(p, dummy);
        return r;
    };
    ggml_tensor * h_new = host_product(true);
    ggml_tensor * h_old = host_product(false);
    // the other shapes upstream's loader takes: [1] one scale for the tensor, [N, E] one per output channel and expert (expert ids, host weights)
    ggml_tensor * ts1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);    ggml_set_input(ts1);
    ggml_tensor * ts2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, E); ggml_set_input(ts2);
    ggml_tensor * mm1 = ggml_mul_mat_id(ctx, tw, tx, tid);
    ggml_tensor * mm2 = ggml_mul_mat_id(ctx, tw, tx, tid);
    ggml_tensor * p1  = moe_expert_scale_fork(ctx, mm1, ts1, tid, pin);   // its multiply
    ggml_tensor * p2  = moe_expert_scale_fork(ctx, mm2, ts2, tid, pin);   // its gather and multiply (the ids are contiguous: no copy)
    n_pin += moe_scaled_product_fork(p1) != mm1;
    n_pin += moe_scaled_product_fork(p2) != mm2;
    // a weight type that needs a scale (F8_E4M3; NVFP4 alike): ggml_mul_mat_id aborts on it. The fork's product (moe_mul_mat_id_fork) scaled after it must
    // equal upstream's in-op scale (ggml_mul_mat_id_ext), and carry no scale source of its own
    ggml_tensor * tw8 = ggml_new_tensor_3d(ctx, GGML_TYPE_F8_E4M3, K, N, E); ggml_set_input(tw8);
    ggml_tensor * mm8 = moe_mul_mat_id_fork(ctx, tw8, tx, tid);
    n_pin += mm8->src[3] != nullptr || mm8->src[4] != nullptr;
    ggml_tensor * f8_fork = moe_expert_scale_fork(ctx, mm8, ts, tid, [](ggml_tensor * t) { return t; });
    ggml_tensor * f8_ext  = ggml_mul_mat_id_ext(ctx, tw8, tx, tid, ts, nullptr);
    ggml_tensor * mm0   = ggml_mul_mat_id(ctx, tw, tx, tid);
    n_pin += moe_scaled_product_fork(mm0) != mm0;                                     // no scale: the product itself
    n_pin += moe_scaled_product_fork(ggml_mul(ctx, mm0, tv)) == mm0;                 // another multiply (not a gather by ids): itself
    n_pin += moe_scaled_product_fork(nullptr) != nullptr;
    ggml_set_output(good); ggml_set_output(bad); ggml_set_output(h_new); ggml_set_output(h_old); ggml_set_output(p1); ggml_set_output(p2);
    ggml_set_output(f8_fork); ggml_set_output(f8_ext);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, good);
    ggml_build_forward_expand(gf, bad);
    ggml_build_forward_expand(gf, h_new);
    ggml_build_forward_expand(gf, h_old);
    ggml_build_forward_expand(gf, p1);
    ggml_build_forward_expand(gf, p2);
    ggml_build_forward_expand(gf, f8_fork);
    ggml_build_forward_expand(gf, f8_ext);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    if (!ggml_gallocr_alloc_graph(ga, gf)) { printf("test-moe-scale-fork: graph allocation: FAILED\n"); return 1; }
    ggml_backend_tensor_set(tp,  pool.data(),  0, ggml_nbytes(tp));
    ggml_backend_tensor_set(tx,  x.data(),     0, ggml_nbytes(tx));
    ggml_backend_tensor_set(tid, ids.data(),   0, ggml_nbytes(tid));
    ggml_backend_tensor_set(tsl, slots.data(), 0, ggml_nbytes(tsl));
    ggml_backend_tensor_set(ts,  s.data(),     0, ggml_nbytes(ts));
    ggml_backend_tensor_set(tw,  w.data(),     0, ggml_nbytes(tw));
    ggml_backend_tensor_set(ttb, tbl.data(),   0, ggml_nbytes(ttb));
    std::vector<uint8_t> w8(ggml_nbytes(tw8));
    ggml_quantize_chunk(GGML_TYPE_F8_E4M3, w.data(), w8.data(), 0, (int64_t) E * N, K, nullptr);
    ggml_backend_tensor_set(tw8, w8.data(), 0, w8.size());
    const float s1 = 3e-4f;
    std::vector<float> s2((size_t) N * E);
    for (int e = 0; e < E; ++e) { for (int n = 0; n < N; ++n) { s2[(size_t) e * N + n] = 1e-4f * (float) (1 + (e * 5 + n * 3) % 11); } }
    ggml_backend_tensor_set(ts1, &s1,       0, ggml_nbytes(ts1));
    ggml_backend_tensor_set(ts2, s2.data(), 0, ggml_nbytes(ts2));
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) { printf("test-moe-scale-fork: compute: FAILED\n"); return 1; }
    std::vector<float> og((size_t) T * U * N), ob(og.size());
    ggml_backend_tensor_get(good, og.data(), 0, ggml_nbytes(good));
    ggml_backend_tensor_get(bad,  ob.data(), 0, ggml_nbytes(bad));
    std::vector<float> hn(og.size()), ho(og.size());
    ggml_backend_tensor_get(h_new, hn.data(), 0, ggml_nbytes(h_new));
    ggml_backend_tensor_get(h_old, ho.data(), 0, ggml_nbytes(h_old));
    std::vector<float> o1(og.size()), o2(og.size());
    ggml_backend_tensor_get(p1, o1.data(), 0, ggml_nbytes(p1));
    ggml_backend_tensor_get(p2, o2.data(), 0, ggml_nbytes(p2));
    std::vector<float> f8a(og.size()), f8b(og.size());
    ggml_backend_tensor_get(f8_fork, f8a.data(), 0, ggml_nbytes(f8_fork));
    ggml_backend_tensor_get(f8_ext,  f8b.data(), 0, ggml_nbytes(f8_ext));
    int n_f8 = 0;
    for (size_t o = 0; o < f8a.size(); ++o) { n_f8 += std::fabs(f8a[o] - f8b[o]) > 1e-5 * std::fabs(f8b[o]) + 1e-12; }

    int n_bad = 0, n_diff = 0, n_old = 0;
    for (int t = 0; t < T; ++t) {
        for (int u = 0; u < U; ++u) {
            const int e = ids[(size_t) t * U + u];
            for (int n = 0; n < N; ++n) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) { ref += (double) w[((size_t) e * N + n) * K + k] * x[(size_t) t * K + k]; }
                const size_t o = ((size_t) t * U + u) * N + n;
                const double r1 = ref * s1, r2 = ref * s2[(size_t) e * N + n];
                n_bad += std::fabs(o1[o] - r1) > 1e-3 * std::fabs(r1) + 1e-9;
                n_bad += std::fabs(o2[o] - r2) > 1e-3 * std::fabs(r2) + 1e-9;
                ref *= s[e];
                const double tol = 1e-3 * std::fabs(ref) + 1e-9;
                n_bad  += std::fabs(og[o] - ref) > tol;
                n_diff += std::fabs(ob[o] - ref) > tol;
                const bool on_card = tbl[e] != dummy;
                n_bad += on_card ? hn[o] != 0.0f : std::fabs(hn[o] - ref) > tol;   // the card's picks zero, the host's right
                n_old += on_card && ho[o] != 0.0f;                                 // the old placement: the card's picks computed again
            }
        }
    }
    n_bad += n_diff == 0;      // the slot-gathered scales must miss somewhere, or the test proves nothing
    n_bad += none != m_slots;  // no scale: the product as it is, no op added
    n_bad += n_pin != 9;       // per expert: repeat, gather, multiply; [1]: multiply; [N, E]: gather, multiply; placed by the caller; the helper finds each product
    n_bad += n_old == 0;       // the table on the multiply must fail somewhere, or the placement check proves nothing
    n_bad += n_f8;             // F8_E4M3: the fork's product times the scale equals upstream's in-op scale
    printf("test-moe-scale-fork: %d bad (%d of %d values off when the scales follow the slots, %d computed again with the table on the multiply, "
           "%d F8 values off upstream's in-op scale)\n", n_bad, n_diff, T * U * N, n_old, n_f8);
    ggml_gallocr_free(ga);
    ggml_free(ctx);
    ggml_backend_free(be);
    return n_bad == 0 ? 0 : 1;
}
