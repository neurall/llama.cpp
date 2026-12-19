// fork: the rotation pair check (ggml/src/ggml-rotpair-fork.h), on small graphs built by hand (no compute, no model). Each case is a graph shape the
// models build, right or with one of the bugs found on 2026-12-19: v_mla applied before the output is turned back, queries left plain against rotated
// keys, plain rows written into a cache that stores rotated ones, and the cases the check must not judge (a separate plain V cache, a concat write,
// attention without flash attention reading V through the softmax, a cache tensor with no tag).

#include "ggml.h"
#include "../ggml/src/ggml-rotpair-fork.h"

#include <cstdio>

static int g_fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fails; } } while (0)

enum { D = 64, DV = 32, NKV = 128, NT = 4, NH = 2 };

struct fixture {
    ggml_context * ctx;
    ggml_tensor  * rot;   // the Hadamard matrix (any [D, D] tensor: only the hint makes it a rotation)
    fixture() {
        ggml_init_params p = { 64u*1024*1024, nullptr, true };
        ctx = ggml_init(p);
        rot = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, D);
    }
    ~fixture() { ggml_free(ctx); }
    ggml_tensor * rotate(ggml_tensor * x) {   // as llama_mul_mat_hadamard
        ggml_tensor * r = ggml_mul_mat(ctx, rot, ggml_reshape_2d(ctx, ggml_cont(ctx, x), D, ggml_nelements(x)/D));
        ggml_mul_mat_set_hint(r, GGML_HINT_SRC0_IS_HADAMARD);
        return ggml_reshape_4d(ctx, r, x->ne[0], x->ne[1], x->ne[2], x->ne[3]);
    }
    ggml_tensor * cache(int tag, const char * name) {   // a layer tensor as the KV cache tags it (0: no tag)
        ggml_tensor * c = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, D, NKV);
        c->op_params[GGML_FORK_SLOT_KV_ROT] = tag;
        ggml_set_name(c, name);
        return c;
    }
    ggml_tensor * q() { return ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, NT, NH, 1); }
    ggml_tensor * keys(ggml_tensor * c) { return ggml_view_4d(ctx, c, D, NKV, 1, 1, c->nb[1], c->nb[1]*NKV, c->nb[1]*NKV, 0); }
    ggml_tensor * vals_konly(ggml_tensor * c, int64_t dv) { return ggml_view_4d(ctx, c, dv, NKV, 1, 1, c->nb[1], c->nb[1]*NKV, c->nb[1]*NKV, 0); }
    ggml_tensor * fa(ggml_tensor * q, ggml_tensor * k, ggml_tensor * v) {
        ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, NKV, NT);
        return ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f, 0.0f, 0.0f);   // [dv, NH, NT, 1]
    }
    ggml_rot_pairs check(ggml_tensor * out) {
        ggml_cgraph * g = ggml_new_graph(ctx);
        ggml_build_forward_expand(g, out);
        return ggml_rot_pairs_check(g);
    }
};

// K-only (MLA) cache stored rotated: q rotated, the output turned back, then v_mla (the fixed order)
static void konly_right_order() {
    fixture f;
    ggml_tensor * c = f.cache(2, "cache_k_l0");
    ggml_tensor * o = f.fa(f.rotate(f.q()), f.keys(c), f.vals_konly(c, D));
    o = f.rotate(o);
    ggml_tensor * v_mla = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, D, DV);
    o = ggml_mul_mat(f.ctx, v_mla, ggml_reshape_2d(f.ctx, o, D, NH*NT));
    const auto r = f.check(o);
    CHECK(r.ok()); CHECK(r.n_konly == 1); CHECK(r.n_q_rot == 1); CHECK(r.n_out_rot == 1); CHECK(r.n_reads == 1);
    if (!r.ok()) { fprintf(stderr, "%s", r.err.c_str()); }
}

// the old order (Hy4 window layers, glm5-next, kimi-k31): v_mla multiplied into the still rotated latent, then turned back
static void konly_v_mla_before_turn_back() {
    fixture f;
    ggml_tensor * c = f.cache(2, "cache_k_l0");
    ggml_tensor * o = f.fa(f.rotate(f.q()), f.keys(c), f.vals_konly(c, D));
    ggml_tensor * v_mla = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, D, D);
    o = ggml_mul_mat(f.ctx, v_mla, ggml_reshape_2d(f.ctx, o, D, NH*NT));
    o = f.rotate(o);
    const auto r = f.check(o);
    CHECK(!r.ok()); CHECK(r.n_mm_between == 1); CHECK(r.n_unpaired == 0);
}

// q rotated, output never turned back
static void konly_unpaired() {
    fixture f;
    ggml_tensor * c = f.cache(2, "cache_k_l0");
    const auto r = f.check(f.fa(f.rotate(f.q()), f.keys(c), f.vals_konly(c, D)));
    CHECK(!r.ok()); CHECK(r.n_unpaired == 1);
}

// DeepSeek V2/V3 after an in-place conversion: rows rotated, the graph neither rotates q nor turns the output back
static void konly_rotated_rows_plain_graph() {
    fixture f;
    ggml_tensor * c = f.cache(2, "cache_k_l0");
    const auto r = f.check(f.fa(f.q(), f.keys(c), f.vals_konly(c, D)));
    CHECK(!r.ok()); CHECK(r.n_bad_read == 1); CHECK(r.n_unpaired == 0);
    CHECK(r.err.find("rotated keys") != std::string::npos);
}

// plain K-only cache, plain graph: nothing to pair
static void konly_plain() {
    fixture f;
    ggml_tensor * c = f.cache(1, "cache_k_l0");
    const auto r = f.check(f.fa(f.q(), f.keys(c), f.vals_konly(c, D)));
    CHECK(r.ok()); CHECK(r.n_konly == 1); CHECK(r.n_reads == 1);
}

// separate caches, K rotated and V plain (-ctk q8_0 -ctv f16): q rotated, the output stays as is. Turning it back would be wrong.
static void separate_v_plain() {
    fixture f;
    ggml_tensor * k = f.cache(2, "cache_k_l0");
    ggml_tensor * v = f.cache(3, "cache_v_l0");
    ggml_tensor * o = f.fa(f.rotate(f.q()), f.keys(k), f.keys(v));
    auto r = f.check(o);
    CHECK(r.ok()); CHECK(r.n_konly == 0); CHECK(r.n_reads == 2);

    fixture g;
    k = g.cache(2, "cache_k_l0");
    v = g.cache(3, "cache_v_l0");
    r = g.check(g.rotate(g.fa(g.rotate(g.q()), g.keys(k), g.keys(v))));
    CHECK(!r.ok()); CHECK(r.n_bad_read == 1);
}

// separate caches, V rotated: the output must be turned back
static void separate_v_rotated() {
    fixture f;
    ggml_tensor * k = f.cache(2, "cache_k_l0");
    ggml_tensor * v = f.cache(4, "cache_v_l0");
    auto r = f.check(f.rotate(f.fa(f.rotate(f.q()), f.keys(k), f.keys(v))));
    CHECK(r.ok());

    fixture g;
    k = g.cache(2, "cache_k_l0");
    v = g.cache(4, "cache_v_l0");
    r = g.check(g.fa(g.rotate(g.q()), g.keys(k), g.keys(v)));
    CHECK(!r.ok()); CHECK(r.n_bad_read == 1);
}

// query blocks (Inkling 2): each block's attention reads the rotated V, the outputs are joined by concats along the tokens, then turned back once
static void separate_v_rotated_blocks() {
    fixture f;
    ggml_tensor * k = f.cache(2, "cache_k_l0");
    ggml_tensor * v = f.cache(4, "cache_v_l0");
    ggml_tensor * q = f.rotate(f.q());
    ggml_tensor * o[3];
    for (auto & x : o) { x = f.fa(q, f.keys(k), f.keys(v)); }
    auto r = f.check(f.rotate(ggml_concat(f.ctx, ggml_concat(f.ctx, o[0], o[1], 2), o[2], 2)));
    CHECK(r.ok()); CHECK(r.n_out_rot == 3);

    fixture g;   // the same blocks without the turn back
    k = g.cache(2, "cache_k_l0");
    v = g.cache(4, "cache_v_l0");
    q = g.rotate(g.q());
    for (auto & x : o) { x = g.fa(q, g.keys(k), g.keys(v)); }
    r = g.check(ggml_concat(g.ctx, ggml_concat(g.ctx, o[0], o[1], 2), o[2], 2));
    CHECK(!r.ok()); CHECK(r.n_bad_read == 3);

    fixture d;   // joined along the rows: the turn back would mix head rows, so it does not count
    k = d.cache(2, "cache_k_l0");
    v = d.cache(4, "cache_v_l0");
    q = d.rotate(d.q());
    ggml_tensor * a = d.fa(q, d.keys(k), d.keys(v));
    ggml_tensor * b = d.fa(q, d.keys(k), d.keys(v));
    ggml_tensor * j = ggml_concat(d.ctx, a, b, 0);
    r = d.check(d.rotate(ggml_view_4d(d.ctx, j, D, j->ne[1], j->ne[2], j->ne[3], j->nb[1], j->nb[2], j->nb[3], 0)));
    CHECK(!r.ok()); CHECK(r.n_bad_read == 2);
}

// a row rotated on one card and written into the cache on another: the scheduler swaps its input copy (a leaf) into the write's source
static void write_through_sched_copy() {
    fixture f;
    ggml_tensor * c   = f.cache(2, "cache_k_l0");
    ggml_tensor * idx = ggml_new_tensor_1d(f.ctx, GGML_TYPE_I64, NT);
    ggml_tensor * rot = f.rotate(ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, D, NT));
    ggml_tensor * cpy = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, D, NT);   // CUDA0#...#0: no op, no source
    ggml_tensor * w   = ggml_set_rows(f.ctx, c, cpy, idx);
    ggml_cgraph * g = ggml_new_graph(f.ctx);
    ggml_build_forward_expand(g, w);
    ggml_build_forward_expand(g, rot);
    const ggml_rot_copies cps = { { cpy, rot } };
    auto r = ggml_rot_pairs_check(g, &cps);
    CHECK(r.ok()); CHECK(r.n_writes == 1);
    r = ggml_rot_pairs_check(g);   // without the map the copy reads as plain rows
    CHECK(!r.ok()); CHECK(r.n_bad_write == 1);
}

// writes: rotated rows into a rotated cache pass, plain ones fail; a concat of parts is not judged; an untagged destination is not judged
static void writes() {
    fixture f;
    ggml_tensor * c   = f.cache(2, "cache_idx_k_l0");
    ggml_tensor * idx = ggml_new_tensor_1d(f.ctx, GGML_TYPE_I64, NT);
    ggml_tensor * k   = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, D, NT);
    auto r = f.check(ggml_set_rows(f.ctx, c, f.rotate(k), idx));
    CHECK(r.ok()); CHECK(r.n_writes == 1); CHECK(r.n_set_rows == 1);

    fixture g;
    c   = g.cache(2, "cache_idx_k_l0");
    idx = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I64, NT);
    k   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, D, NT);
    r = g.check(ggml_set_rows(g.ctx, c, k, idx));
    CHECK(!r.ok()); CHECK(r.n_bad_write == 1);

    fixture h;
    c   = h.cache(2, "cache_k_l0");
    idx = ggml_new_tensor_1d(h.ctx, GGML_TYPE_I64, NT);
    ggml_tensor * a = ggml_new_tensor_2d(h.ctx, GGML_TYPE_F32, D/2, NT);
    ggml_tensor * b = ggml_new_tensor_2d(h.ctx, GGML_TYPE_F32, D/2, NT);
    r = h.check(ggml_set_rows(h.ctx, c, ggml_concat(h.ctx, a, b, 0), idx));
    CHECK(r.ok()); CHECK(r.n_writes == 1);

    fixture u;
    c   = u.cache(0, "not_a_cache");
    idx = ggml_new_tensor_1d(u.ctx, GGML_TYPE_I64, NT);
    k   = ggml_new_tensor_2d(u.ctx, GGML_TYPE_F32, D, NT);
    r = u.check(ggml_set_rows(u.ctx, c, k, idx));
    CHECK(r.ok()); CHECK(r.n_writes == 0); CHECK(r.n_set_rows == 1);
}

// a key score by matmul (indexers, attention without flash attention): q must be in the keys' space; a matmul fed by the softmax reads V, not keys
static void key_scores() {
    fixture f;
    ggml_tensor * c = f.cache(2, "cache_idx_k_l0");
    ggml_tensor * q = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, D, NT);
    auto r = f.check(ggml_mul_mat(f.ctx, f.keys(c), q));
    CHECK(!r.ok()); CHECK(r.n_bad_read == 1);

    fixture g;
    c = g.cache(2, "cache_idx_k_l0");
    q = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, D, NT);
    r = g.check(ggml_mul_mat(g.ctx, g.keys(c), g.rotate(q)));
    CHECK(r.ok()); CHECK(r.n_reads == 1);

    fixture h;   // K-only without flash attention: kqv = V(view of K)^T x softmax(kq)
    c = h.cache(2, "cache_k_l0");
    ggml_tensor * kq = ggml_soft_max(h.ctx, ggml_new_tensor_2d(h.ctx, GGML_TYPE_F32, NKV, NT));
    ggml_tensor * vt = ggml_cont(h.ctx, ggml_transpose(h.ctx, ggml_view_2d(h.ctx, c, DV, NKV, c->nb[1], 0)));
    r = h.check(ggml_mul_mat(h.ctx, vt, kq));
    CHECK(r.ok()); CHECK(r.n_reads == 0);
}

// kv-tail: the layer tensor is a VIEW of the card's record, and it (not the record) carries the tag
static void kv_tail_layer_view() {
    fixture f;
    ggml_tensor * rec = ggml_new_tensor_1d(f.ctx, GGML_TYPE_Q8_0, D*NKV*4);
    ggml_tensor * c = ggml_view_2d(f.ctx, rec, D, NKV, ggml_row_size(GGML_TYPE_Q8_0, D), 0);
    c->op_params[GGML_FORK_SLOT_KV_ROT] = 2;
    ggml_set_name(c, "cache_k_l0");
    const auto r = f.check(f.fa(f.q(), f.keys(c), f.vals_konly(c, D)));
    CHECK(!r.ok()); CHECK(r.n_bad_read == 1);
}

int main() {
    konly_right_order();
    separate_v_rotated_blocks();
    write_through_sched_copy();
    konly_v_mla_before_turn_back();
    konly_unpaired();
    konly_rotated_rows_plain_graph();
    konly_plain();
    separate_v_plain();
    separate_v_rotated();
    writes();
    key_scores();
    kv_tail_layer_view();
    fprintf(stderr, "test-rotpair-fork: %s (%d failed checks)\n", g_fails ? "FAIL" : "OK", g_fails);
    return g_fails ? 1 : 0;
}
