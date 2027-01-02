#include <algorithm>
// fork: matrix split of our own (ggml/src/ggml-matrix-split-fork.cpp) against the same graph run whole. The cards are CPU backends: 1 to 4 of them, with
// equal and unequal rows per card and with a card that holds nothing. No GPU, no model: a token table on the host, two layers of attention and feed-forward
// with their matrices cut as the planner orders them (query, key, value and up by output rows; out and down by input columns; the vocabulary matrix by rows).
// With device names as the argument the cards are those devices, of one make or mixed: test-matrix-split-fork CUDA0,CUDA1 | CUDA0,Vulkan1 | Vulkan0,Vulkan1
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "../ggml/src/ggml-matrix-split-fork.h"
#include "../ggml/src/ggml-bell-fork.h"
#include "../ggml/src/ggml-op-slots-fork.h"
#include "../src/llama-halves-fork.h"
#include "../src/llama-passplan-fork.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

// 20 tokens: up to 16 the CUDA backend multiplies F32 weights whose width is a multiple of 32 on tensor cores in TF32 (10 bits of mantissa), and which
// kernel a matrix gets follows its shape, so the whole graph and its parts would not share their arithmetic (measured: 3.6e-03 apart, 1e-06 with 20)
const int N_EMBD = 32, N_HEAD = 4, D_HEAD = 64, N_FF = 64, N_VOCAB = 40, N_TOK = 20, N_LAYER = 2;
const int N_CELL = 48, CELL_0 = 7;   // the KV of the layers with the fused attention, and the cell the pass's first token is written to
const int N_EXP = 8, N_EXP_USED = 3, N_FF_EXP = 16;   // the routed experts of an expert layer

struct weights {
    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;
    std::map<std::string, ggml_tensor *> t;
};

bool is_kv(const std::string & name) { return name[0] == 'c'; }

struct graph {
    ggml_context_ptr ctx;
    ggml_cgraph *    gf     = nullptr;
    ggml_tensor *    tokens = nullptr;
    ggml_tensor *    hidden = nullptr;
    ggml_tensor *    wide   = nullptr;    // a result that is a view of a node that is none (Flash-Next's state for its draft: aborted)
    ggml_tensor *    logits = nullptr;
    ggml_tensor *    best   = nullptr;    // a sampler's steps behind the logits: they read whole rows of a result cut by vocabulary (aborted: Qwen3.8 27B)
    ggml_tensor *    out_ids = nullptr;   // the rows of the hidden state the logits are wanted of; none: of all
    ggml_tensor *    cells = nullptr;     // the cells of the KV the tokens are written to
};

// shared_rows: the KV as it lies in the pool: one record of rows, a row holds a cell of every layer of the card, and a layer's K and V are views of it.
// quant: the matrices cut by rows in q8_0, whose products take scratch memory on a card
weights make_weights(ggml_backend_t host, bool shared_rows = false, bool quant = false) {
    weights w;
    ggml_init_params ip = { 96 * ggml_tensor_overhead(), nullptr, true };
    w.ctx.reset(ggml_init(ip));
    const auto add = [&](const std::string & name, int64_t n0, int64_t n1) {
        const bool by_rows = name[0] == 'u' || (name[0] == 'w' && name[1] != 'o');
        ggml_tensor * t = n1 > 0 ? ggml_new_tensor_2d(w.ctx.get(), quant && by_rows ? GGML_TYPE_Q8_0 : GGML_TYPE_F32, n0, n1) : ggml_new_tensor_1d(w.ctx.get(), GGML_TYPE_F32, n0);
        ggml_set_name(t, name.c_str());
        w.t[name] = t;
    };
    add("emb", N_EMBD, N_VOCAB);
    for (int l = 0; l < N_LAYER; l++) {
        const std::string s = "." + std::to_string(l);
        add("norm1" + s, N_EMBD, 0);
        add("wq" + s, N_EMBD, N_HEAD * D_HEAD);
        add("wk" + s, N_EMBD, N_HEAD * D_HEAD);
        add("wv" + s, N_EMBD, N_HEAD * D_HEAD);
        add("wo" + s, N_HEAD * D_HEAD, N_EMBD);
        add("norm2" + s, N_EMBD, 0);
        add("up" + s, N_EMBD, N_FF);
        add("down" + s, N_FF, N_EMBD);
        for (const char * k : { "ck", "cv" }) {
            if (l % 2 == 0) { continue; }
            if (shared_rows) {
                const size_t own = N_HEAD * D_HEAD * sizeof(ggml_fp16_t), before = 96, row = before + 2 * own + 160;
                static ggml_tensor * record = nullptr;
                if (k[1] == 'k') { record = ggml_new_tensor_2d(w.ctx.get(), GGML_TYPE_F16, row / sizeof(ggml_fp16_t), N_CELL); ggml_set_name(record, "record"); }
                w.t[k + s] = ggml_view_2d(w.ctx.get(), record, N_HEAD * D_HEAD, N_CELL, row, before + (k[1] == 'k' ? 0 : own));
            } else {
                w.t[k + s] = ggml_new_tensor_2d(w.ctx.get(), GGML_TYPE_F16, N_HEAD * D_HEAD, N_CELL);
            }
            ggml_set_name(w.t[k + s], (k + s).c_str());
        }
        // an expert layer: the router, the experts in the order of their slots, and the table that says which slot holds an expert
        add("router" + s, N_EMBD, N_EXP);
        w.t["exp_up" + s]   = ggml_new_tensor_3d(w.ctx.get(), GGML_TYPE_F32, N_EMBD, N_FF_EXP, N_EXP);
        w.t["exp_down" + s] = ggml_new_tensor_3d(w.ctx.get(), GGML_TYPE_F32, N_FF_EXP, N_EMBD, N_EXP);
        // in shared rows: memory that lies whole on one card and is a view, as the sparse index's keys in the pool (Qwen4 35B: asked for as its own base without end)
        w.t["exp_slots" + s] = shared_rows ? ggml_view_2d(w.ctx.get(), ggml_new_tensor_2d(w.ctx.get(), GGML_TYPE_I32, 1, 2 * N_EXP), 1, N_EXP, sizeof(int32_t), N_EXP * sizeof(int32_t))
                                           : ggml_new_tensor_2d(w.ctx.get(), GGML_TYPE_I32, 1, N_EXP);
        for (const char * n : { "exp_up", "exp_down", "exp_slots" }) { ggml_set_name(w.t[n + s], (n + s).c_str()); }
    }
    add("norm_f", N_EMBD, 0);
    add("out", N_EMBD, N_VOCAB);
    w.buf.reset(ggml_backend_alloc_ctx_tensors(w.ctx.get(), host));
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> d(-0.5f, 0.5f);
    for (auto & kv : w.t) {
        if (kv.second->type == GGML_TYPE_I32) {
            for (int i = 0; i < N_EXP; i++) { ((int32_t *) kv.second->data)[i] = (3 * i + 1) % N_EXP; }
            continue;
        }
        if (is_kv(kv.first)) { memset(kv.second->data, 0, ggml_nbytes(kv.second)); continue; }
        std::vector<float> f(ggml_nelements(kv.second));
        const bool norm = kv.first.compare(0, 4, "norm") == 0;
        for (float & v : f) { v = norm ? 1.0f + 0.2f * d(rng) : d(rng); }
        ggml_quantize_chunk(kv.second->type, f.data(), kv.second->data, 0, ggml_nrows(kv.second), kv.second->ne[0], nullptr);
    }
    return w;
}

// the same weights on a card: the whole graph runs there, so both sides share the card's arithmetic (the CPU's GELU is a table of f16 values)
weights copy_weights(const weights & w, ggml_backend_t card) {
    weights c;
    ggml_init_params ip = { 96 * ggml_tensor_overhead(), nullptr, true };
    c.ctx.reset(ggml_init(ip));
    for (const auto & kv : w.t) {
        c.t[kv.first] = ggml_dup_tensor(c.ctx.get(), kv.second);
        ggml_set_name(c.t[kv.first], kv.first.c_str());
    }
    c.buf.reset(ggml_backend_alloc_ctx_tensors(c.ctx.get(), card));
    for (const auto & kv : w.t) {
        ggml_tensor * t = c.t[kv.first];
        const std::vector<char> empty(ggml_nbytes(t));   // a KV
        ggml_backend_tensor_set(t, is_kv(kv.first) ? empty.data() : kv.second->data, 0, ggml_nbytes(t));
    }
    return c;
}

// big: the graph's first node is larger than 4 MiB, as those of a long pass
// a bell's memory, mapped for the card that runs it (as llama-moecache-fork.cpp takes it): a card refuses a bell it does not know
void * bell_of(ggml_backend_t card, size_t size) {
    static std::map<ggml_backend_dev_t, void *> of;
    const ggml_backend_dev_t dev = ggml_backend_get_device(card);
    if (void * p = of[dev]) { return p; }
    const auto alloc = (void * (*)(ggml_backend_dev_t, size_t)) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_bell_alloc");
    return of[dev] = alloc ? alloc(dev, size) : calloc(1, size);
}

// bell_card: the card that has the experts of the odd layer
graph make_graph(const weights & w, ggml_backend_t bell_card, int n_out = -1, int n_deep = 0, bool big = false, bool experts = false) {
    graph g;
    ggml_init_params ip = { (512 + n_deep) * ggml_tensor_overhead() + ggml_graph_overhead_custom(2048 + n_deep, false), nullptr, true };
    g.ctx.reset(ggml_init(ip));
    ggml_context * c = g.ctx.get();
    const auto W = [&](const std::string & name) { return w.t.at(name); };
    g.tokens = ggml_new_tensor_1d(c, GGML_TYPE_I32, N_TOK);
    ggml_set_name(g.tokens, "tokens");
    ggml_set_input(g.tokens);
    g.cells = ggml_new_tensor_1d(c, GGML_TYPE_I32, N_TOK);
    ggml_set_name(g.cells, "cells");
    ggml_set_input(g.cells);
    g.gf = ggml_new_graph_custom(c, 2048 + n_deep, false);
    // the pass's rows written into a KV tensor, then the cells of the pass read back out of it, as a model's graph does: heads in dimension 1, cells in 2. K by the numbers of its cells,
    // V in one block, both are ways a model writes
    const auto through_kv = [&](ggml_tensor * cache, ggml_tensor * cur) {
        cur = ggml_reshape_2d(c, cur, D_HEAD * N_HEAD, N_TOK);
        ggml_build_forward_expand(g.gf, cache->name[1] == 'k' ? ggml_set_rows(c, cache, cur, g.cells) :
            ggml_cpy(c, cur, ggml_view_2d(c, cache, D_HEAD * N_HEAD, N_TOK, cache->nb[1], CELL_0 * cache->nb[1])));
        return ggml_view_3d(c, cache, D_HEAD, N_HEAD, N_TOK, ggml_row_size(cache->type, D_HEAD), cache->nb[1], CELL_0 * cache->nb[1]);
    };
    ggml_tensor * x = ggml_scale(c, ggml_get_rows(c, W("emb"), g.tokens), 2.0f);
    if (big) {
        x = ggml_repeat_4d(c, x, N_EMBD, N_TOK, 2048, 1);
        x = ggml_scale(c, ggml_view_2d(c, x, N_EMBD, N_TOK, x->nb[1], 0), 1.0f);
    }
    for (int l = 0; l < N_LAYER; l++) {
        const std::string s = "." + std::to_string(l);
        ggml_tensor * xn = ggml_mul(c, ggml_rms_norm(c, x, 1e-6f), W("norm1" + s));
        ggml_tensor * q = ggml_reshape_3d(c, ggml_mul_mat(c, W("wq" + s), xn), D_HEAD, N_HEAD, N_TOK);
        ggml_tensor * k = ggml_reshape_3d(c, ggml_mul_mat(c, W("wk" + s), xn), D_HEAD, N_HEAD, N_TOK);
        ggml_tensor * v = ggml_reshape_3d(c, ggml_mul_mat(c, W("wv" + s), xn), D_HEAD, N_HEAD, N_TOK);
        if (l % 2 == 1) { k = through_kv(W("ck" + s), k); v = through_kv(W("cv" + s), v); }
        q = ggml_permute(c, q, 0, 2, 1, 3);
        k = ggml_permute(c, k, 0, 2, 1, 3);
        v = ggml_permute(c, v, 0, 2, 1, 3);
        ggml_tensor * o;
        if (l % 2 == 1) {   // the fused attention, as the models run it
            o = ggml_flash_attn_ext(c, ggml_cont(c, q), k, v, nullptr, 1.0f / std::sqrt((float) D_HEAD), 0.0f, 0.0f);
            o = ggml_reshape_2d(c, o, D_HEAD * N_HEAD, N_TOK);
        } else {
            ggml_tensor * kq = ggml_soft_max(c, ggml_scale(c, ggml_mul_mat(c, k, q), 1.0f / std::sqrt((float) D_HEAD)));
            v = ggml_cont(c, ggml_transpose(c, v));
            o = ggml_permute(c, ggml_mul_mat(c, v, kq), 0, 2, 1, 3);
            o = ggml_cont_2d(c, o, D_HEAD * N_HEAD, N_TOK);
        }
        o = ggml_mul_mat(c, W("wo" + s), o);
        ggml_format_name(o, "attn_out.%d", l);
        x = ggml_add(c, o, x);
        xn = ggml_mul(c, ggml_rms_norm(c, x, 1e-6f), W("norm2" + s));
        ggml_tensor * f = ggml_mul_mat(c, W("down" + s), ggml_gelu(c, ggml_mul_mat(c, W("up" + s), xn)));
        ggml_format_name(f, "ffn_out.%d", l);
        if (experts) {   // the routed experts beside the dense feed-forward, which is then the layer's shared expert
            ggml_tensor * probs = ggml_soft_max(c, ggml_mul_mat(c, W("router" + s), xn));
            ggml_tensor * picks = ggml_argsort_top_k(c, probs, N_EXP_USED);
            ggml_tensor * share = ggml_get_rows(c, ggml_reshape_3d(c, probs, 1, N_EXP, N_TOK), picks);
            ggml_build_forward_expand(g.gf, share);   // the router's nodes stand together, as in a model's graph
            ggml_tensor * flat  = ggml_reshape_1d(c, ggml_cont(c, picks), N_EXP_USED * N_TOK);
            ggml_tensor * slots = nullptr;
            if (l % 2 == 0) {
                slots = ggml_get_rows(c, W("exp_slots" + s), flat);
            } else {   // as an answer of the expert cache reads them (Qwen3.6 35B aborted at this op)
                void * bell = bell_of(bell_card, ggml_bell_size_t(N_EXP_USED, N_EMBD, N_TOK));
                slots = ggml_moe_bell(c, flat, W("exp_slots" + s), xn, ggml_bell_init_t(bell, N_EXP_USED, N_EMBD, N_TOK));
                slots->op_params[GGML_FORK_SLOT_BELL_COUNT_ONLY] = 1;
            }
            slots = ggml_reshape_2d(c, slots, N_EXP_USED, N_TOK);
            ggml_tensor * e = ggml_gelu(c, ggml_mul_mat_id(c, W("exp_up" + s), ggml_reshape_3d(c, xn, N_EMBD, 1, N_TOK), slots));
            e = ggml_mul(c, ggml_mul_mat_id(c, W("exp_down" + s), e, slots), share);
            ggml_tensor * sum = nullptr;
            for (int k = 0; k < N_EXP_USED; k++) {
                ggml_tensor * one = ggml_view_2d(c, e, N_EMBD, N_TOK, e->nb[2], k * e->nb[1]);
                sum = sum ? ggml_add(c, sum, one) : one;
            }
            sum = ggml_mul(c, ggml_rms_norm(c, sum, 1e-6f), W("norm2" + s));   // a norm behind the experts: no sum of parts can be made later than it
            ggml_format_name(sum, "exp_out.%d", l);
            f = ggml_add(c, sum, f);
        }
        x = ggml_add(c, f, x);
    }
    for (int i = 0; i < n_deep; i++) { x = ggml_scale(c, x, 1.0f); }   // a graph as deep as a large model's
    g.wide = ggml_reshape_3d(c, x, x->ne[0]/2, 2, x->ne[1]);
    ggml_set_name(g.wide, "wide");
    ggml_set_output(g.wide);
    ggml_build_forward_expand(g.gf, g.wide);
    g.hidden = ggml_mul(c, ggml_rms_norm(c, x, 1e-6f), W("norm_f"));
    ggml_set_name(g.hidden, "hidden");
    ggml_set_output(g.hidden);
    ggml_tensor * rows = g.hidden;
    if (n_out >= 0) {   // as an answer pass does: the logits of the wanted rows only, and of none when a pass wants no output
        g.out_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_out);
        ggml_set_name(g.out_ids, "out_ids");
        ggml_set_input(g.out_ids);
        rows = ggml_get_rows(c, g.hidden, g.out_ids);
    }
    g.logits = ggml_mul_mat(c, W("out"), rows);
    ggml_set_name(g.logits, "logits");
    ggml_set_output(g.logits);
    ggml_build_forward_expand(g.gf, g.logits);
    if (n_out != 0) {
        g.best = ggml_argmax(c, ggml_scale(c, ggml_view_2d(c, g.logits, g.logits->ne[0], 1, g.logits->nb[1], 0), 0.5f));
        ggml_set_name(g.best, "best");
        ggml_set_output(g.best);
        ggml_build_forward_expand(g.gf, g.best);
    }
    return g;
}

// the planner's order of one case: per card the heads, the feed-forward rows and the vocabulary rows it holds
struct order {
    size_t n = 0;
    std::vector<int> head, ff, vocab;
    int lone = -1;   // a layer whose heads all lie on the last card (matrix split keeps the attention of a layer whole whose KV a draft reads)
    bool gaps = false;   // the KV's parts lie in rows as long as the whole KV's (src/llama-halves-fork.h)
    std::vector<ggml_context_ptr>        ctx;
    std::vector<ggml_backend_buffer_ptr> buf;
    std::map<std::pair<const ggml_tensor *, size_t>, ggml_tensor *> part;
};

ggml_msplit_state state_of(const order & o, const ggml_tensor * t) {
    ggml_msplit_state st = { GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1 };
    const std::string name = t->name;
    const auto is = [&](const char * p) { return name.compare(0, strlen(p), p) == 0; };
    const std::vector<int> * share = nullptr;
    int unit = 1;
    if (is("wq.") || is("wk.") || is("wv.")) { st.axis = GGML_BACKEND_SPLIT_AXIS_1; share = &o.head; unit = D_HEAD; }
    else if (is("wo.") || is("ck.") || is("cv.")) { st.axis = GGML_BACKEND_SPLIT_AXIS_0; share = &o.head; unit = D_HEAD; }
    else if (is("up."))                      { st.axis = GGML_BACKEND_SPLIT_AXIS_1; share = &o.ff; }
    else if (is("down."))                    { st.axis = GGML_BACKEND_SPLIT_AXIS_0; share = &o.ff; }
    else if (is("out"))                      { st.axis = GGML_BACKEND_SPLIT_AXIS_1; share = &o.vocab; }
    if (share) { for (size_t j = 0; j < o.n; j++) { st.ne[j] = (int64_t) (*share)[j] * unit; } }
    if (is("exp_")) {
        st.axis = GGML_BACKEND_SPLIT_AXIS_NONE;
        st.ne[name.back() == '0' ? 0 : o.n - 1] = 1;
    }
    if (share == &o.head && o.lone >= 0 && name.compare(3, std::string::npos, std::to_string(o.lone)) == 0) {
        for (size_t j = 0; j < o.n; j++) { st.ne[j] = j + 1 == o.n ? N_HEAD * D_HEAD : 0; }
    }
    return st;
}

ggml_msplit_state leaf_cb(const ggml_tensor * t, void * ud) { return state_of(*(const order *) ud, t); }
ggml_tensor *     part_cb(const ggml_tensor * t, size_t j, void * ud) {
    const order & o = *(const order *) ud;
    const auto it = o.part.find({ t, j });
    return it == o.part.end() ? nullptr : it->second;
}

// every cut weight's part on every card, its values copied out of the whole matrix
void make_parts(order & o, const weights & w, const std::vector<ggml_backend_t> & cards) {
    o.ctx.resize(o.n);
    o.buf.resize(o.n);
    for (size_t j = 0; j < o.n; j++) {
        ggml_init_params ip = { 96 * ggml_tensor_overhead(), nullptr, true };
        o.ctx[j].reset(ggml_init(ip));
        for (const auto & kv : w.t) {
            const ggml_msplit_state st = state_of(o, kv.second);
            if (st.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) { continue; }
            if (st.axis == GGML_BACKEND_SPLIT_AXIS_NONE && st.ne[j] == 0) { continue; }   // whole on another card: no part here
            ggml_tensor * p = ggml_msplit_part_shape(o.ctx[j].get(), kv.second, &st, o.n, j);
            if (o.gaps && kv.first[0] == 'c' && p->ne[0] > 0) { std::copy(kv.second->nb, kv.second->nb + GGML_MAX_DIMS, p->nb); }
            if (!o.gaps && is_kv(kv.first) && kv.second->view_src != nullptr && p->ne[0] > 0) {   // in the rows of another record: that card holds other layers
                p->nb[1] = kv.second->nb[1] + 64 * (j + 1);
                p->nb[2] = p->nb[3] = p->nb[1] * N_CELL;
            }
            o.part[{ kv.second, j }] = p;
        }
        o.buf[j].reset(ggml_backend_alloc_ctx_tensors(o.ctx[j].get(), cards[j]));
    }
    std::vector<char> part;   // a part's values on the host, then to its card (a card's memory is not the host's)
    for (const auto & kv : w.t) {
        const ggml_tensor * t = kv.second;
        const ggml_msplit_state st = state_of(o, t);
        if (st.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) { continue; }
        int64_t at = 0;   // the card's first row or column
        for (size_t j = 0; j < o.n; j++) {
            if (st.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                if (st.ne[j] != 0) { ggml_backend_tensor_set(o.part.at({ t, j }), t->data, 0, ggml_nbytes(t)); }
                continue;
            }
            ggml_tensor * p = o.part.at({ t, j });
            const int64_t cnt = st.ne[j];
            part.assign(ggml_nbytes(p), 0);
            if (cnt > 0 && st.axis == GGML_BACKEND_SPLIT_AXIS_1) {
                memcpy(part.data(), (const char *) t->data + at * t->nb[1], (size_t) cnt * t->nb[1]);
            } else if (cnt > 0) {
                for (int64_t r = 0; r < t->ne[1]; r++) {
                    memcpy(part.data() + r * p->nb[1], (const char *) t->data + r * t->nb[1] + at * t->nb[0], (size_t) cnt * t->nb[0]);
                }
            }
            if (cnt > 0) { ggml_backend_tensor_set(p, part.data(), 0, part.size()); }
            at += cnt;
        }
    }
}

int fails = 0;
std::map<size_t, size_t> scratch;   // what the cut graph of the last case takes beside its nodes, by card
// how far a value of the cut graph may lie from the whole graph's. The CPU reads GELU from a table of f16 values: an input that falls beside a table step on
// one side gives the next entry, half an f16 step (2^-11) away; a card computes GELU, so there only the order of the sums differs
double tolerance = std::ldexp(1.0, -10);   // one step of an f16 value: the fused attention reads keys and values as f16, and a sum of parts may round to the next one

void check(const char * what, const std::vector<float> & want, const ggml_tensor * got, const std::string & of) {
    const float * g = (const float *) got->data;
    double worst = 0.0;
    for (size_t i = 0; i < want.size(); i++) { worst = std::max(worst, (double) std::fabs(want[i] - g[i]) / (1.0 + std::fabs(want[i]))); }
    const bool ok = worst < tolerance;
    printf("  %-6s %s: %s (largest difference %.2e)\n", what, of.c_str(), ok ? "equal" : "DIFFERENT", worst);
    fails += ok ? 0 : 1;
}

void run_case(ggml_backend_t host, const std::vector<ggml_backend_t> & all_cards, const weights & w, const std::vector<int> & head, const std::vector<int> & ff,
              const std::vector<int> & vocab, int n_out = -1, int lone = -1, int n_deep = 0, bool big = false, bool gaps = false, bool experts = false) {
    if (head.size() > all_cards.size()) { return; }   // more cards than were given
    order o;
    o.n = head.size(); o.head = head; o.ff = ff; o.vocab = vocab; o.lone = lone; o.gaps = gaps;
    std::vector<ggml_backend_t> cards(all_cards.begin(), all_cards.begin() + o.n);
    std::string of = std::to_string(o.n) + " cards, heads";
    for (int h : head) { of += " " + std::to_string(h); }
    of += ", rows";
    for (int r : ff) { of += " " + std::to_string(r); }
    if (n_out >= 0) { of += ", logits of " + std::to_string(n_out) + " rows"; }
    if (n_deep > 0) { of += ", " + std::to_string(n_deep) + " more nodes"; }
    if (ggml_is_quantized(w.t.at("wq.0")->type)) { of += ", q8_0 matrices"; }
    if (big) { of += ", a node over 4 MiB"; }
    if (experts) { of += ", expert layers"; }
    if (lone >= 0) { of += ", the heads of layer " + std::to_string(lone) + " on the last card"; }
    if (w.t.at("ck.1")->view_src != nullptr) { of += ", the KV in rows it shares with other layers"; }
    if (gaps) { of += ", the KV's parts in rows of the whole KV's length"; }
    make_parts(o, w, cards);

    const weights w0 = copy_weights(w, cards[0]);
    graph whole = make_graph(w0, cards[0], n_out, n_deep, big, experts), cut = make_graph(w, cards.back(), n_out, n_deep, big, experts);
    // as a model's pass runs: the scheduler keeps what a kernel for several nodes reads
    ggml_backend_t both[] = { cards[0], host };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(both, nullptr, 2, 4096 + n_deep, false, false));
    if (!ggml_backend_sched_alloc_graph(sched.get(), whole.gf)) { printf("  no memory for the whole graph\n"); fails++; return; }

    ggml_msplit * m = ggml_msplit_new(cards.data(), cards.size(), host, leaf_cb, part_cb, &o);
    if (!ggml_msplit_cut(m, cut.gf)) { printf("  %s: the cut failed\n", of.c_str()); fails++; ggml_msplit_free(m); return; }
    // the cards' nodes in a part of the caller's buffer (the pool): exactly the bytes the graph says it takes, one less is refused. Behind them what the card's kernels
    // say they take beside the nodes, as the pool lends it (llama_moe_cache_alias_cut_fork)
    typedef size_t (*scratch_t)(int, ggml_backend_buffer_t, size_t, size_t, ggml_backend_t);
    std::vector<ggml_backend_buffer_ptr> pool;
    std::vector<size_t> need, scr(o.n), used(o.n);
    std::vector<scratch_t> scr_fn(o.n);
    std::vector<int> index(o.n);
    const size_t off = 8192, behind = 4096;
    const auto lend = [&](bool on) {
        for (size_t j = 0; j < o.n; j++) {
            if (!scr_fn[j]) { continue; }
            const size_t took = scr_fn[j](index[j], on ? pool[j].get() : nullptr, on ? off + GGML_PAD(need[j], 256) : 0, on ? scr[j] : 0, on ? cards[j] : nullptr);
            if (!on) { used[j] = std::max(used[j], took); }
        }
    };
    for (size_t j = 0; gaps && j < o.n; j++) {
        need.push_back(ggml_msplit_peak(m, j));
        const ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(cards[j]));
        while (ggml_backend_reg_dev_get(reg, index[j]) != ggml_backend_get_device(cards[j])) { index[j]++; }
        scr[j] = ggml_msplit_scratch(m, j);
        scratch[j] = scr[j];
        if (scr[j] > 0) { scr_fn[j] = (scratch_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fork_scratch_fork"); }
        pool.emplace_back(ggml_backend_alloc_buffer(cards[j], off + GGML_PAD(need[j], 256) + scr[j] + behind));
        ggml_backend_buffer_clear(pool[j].get(), 0x5a);
        ggml_msplit_place(m, j, pool[j].get(), off, need[j]);
    }
    if (gaps) {
        ggml_msplit_place(m, 0, pool[0].get(), off, need[0] - 1);
        if (ggml_msplit_cut(m, cut.gf)) { printf("  %s: a graph larger than its place was not refused\n", of.c_str()); fails++; }
        if (ggml_msplit_short(m) != 0) { printf("  %s: card %d is named as the one without room, not card 0\n", of.c_str(), ggml_msplit_short(m)); fails++; }
        ggml_msplit_place(m, 0, pool[0].get(), off, need[0]);
        if (!ggml_msplit_cut(m, cut.gf)) { printf("  %s: the cut failed in a place of the size it asked for\n", of.c_str()); fails++; ggml_msplit_free(m); return; }
        if (ggml_msplit_short(m) != -1) { printf("  %s: a cut with room names card %d as short\n", of.c_str(), ggml_msplit_short(m)); fails++; }
    }
    const int n_sums = ggml_msplit_n_sums(m), want_sums = 2 * N_LAYER;
    if (n_sums != want_sums) { printf("  %s: %d sums, %d expected (one behind each attention and each feed-forward)\n", of.c_str(), n_sums, want_sums); fails++; }

    for (int pass = 0; pass < 3; pass++) {   // the cut runs again with other tokens: on two CUDA cards the second run records every piece and sum, the third replays them
        const std::string nth = pass == 0 ? "" : pass == 1 ? ", again" : ", a third time";
        std::vector<int32_t> tok(N_TOK);
        for (int i = 0; i < N_TOK; i++) { tok[i] = (7 * i + 3 + 11 * pass) % N_VOCAB; }
        ggml_backend_tensor_set(whole.tokens, tok.data(), 0, ggml_nbytes(whole.tokens));
        ggml_backend_tensor_set(cut.tokens,   tok.data(), 0, ggml_nbytes(cut.tokens));
        for (int i = 0; i < N_TOK; i++) { tok[i] = CELL_0 + i; }
        ggml_backend_tensor_set(whole.cells, tok.data(), 0, ggml_nbytes(whole.cells));
        ggml_backend_tensor_set(cut.cells,   tok.data(), 0, ggml_nbytes(cut.cells));
        if (n_out > 0) {   // the last rows
            std::vector<int32_t> ids(n_out);
            for (int i = 0; i < n_out; i++) { ids[i] = N_TOK - n_out + i; }
            ggml_backend_tensor_set(whole.out_ids, ids.data(), 0, ggml_nbytes(whole.out_ids));
            ggml_backend_tensor_set(cut.out_ids,   ids.data(), 0, ggml_nbytes(cut.out_ids));
        }
        if (ggml_backend_sched_graph_compute(sched.get(), whole.gf) != GGML_STATUS_SUCCESS) { printf("  the whole graph did not run\n"); fails++; break; }
        std::vector<float> hid(ggml_nelements(whole.hidden)), wide(ggml_nelements(whole.wide)), log(ggml_nelements(whole.logits));
        ggml_backend_tensor_get(whole.hidden, hid.data(), 0, ggml_nbytes(whole.hidden));
        ggml_backend_tensor_get(whole.wide, wide.data(), 0, ggml_nbytes(whole.wide));
        ggml_backend_tensor_get(whole.logits, log.data(), 0, ggml_nbytes(whole.logits));
        lend(true);
        const ggml_status ran = ggml_msplit_run(m);
        lend(false);
        if (ran != GGML_STATUS_SUCCESS) { printf("  %s: the cut graph did not run\n", of.c_str()); fails++; break; }
        check("hidden", hid, cut.hidden, of + nth);
        {   // before the norm: in units of its own size, as the norm behind it takes it
            std::vector<float> got((const float *) cut.wide->data, (const float *) cut.wide->data + wide.size());
            double sq = 0.0;
            for (float v : wide) { sq += (double) v * v; }
            const float size = (float) std::sqrt(sq / wide.size());
            for (size_t i = 0; i < wide.size(); i++) { wide[i] /= size; got[i] /= size; }
            ggml_tensor t = *cut.wide;
            t.data = got.data();
            check("wide", wide, &t, of + nth);
        }
        if (!log.empty()) { check("logits", log, cut.logits, of + nth); }
        if (cut.best != nullptr) {
            int32_t got = -1;
            ggml_backend_tensor_get(cut.best, &got, 0, sizeof(got));
            const int32_t want = (int32_t) (std::max_element(log.begin(), log.begin() + whole.logits->ne[0]) - log.begin());
            if (got != want) { printf("  %s: the sampler behind the logits picked %d, not %d\n", (of + nth).c_str(), got, want); fails++; }
        }
    }
    ggml_msplit_free(m);
    for (size_t j = 0; j < pool.size(); j++) {
        std::vector<uint8_t> b(ggml_backend_buffer_get_size(pool[j].get()));
        ggml_tensor t = {};
        t.type = GGML_TYPE_I8; t.buffer = pool[j].get(); t.data = ggml_backend_buffer_get_base(t.buffer);
        t.ne[0] = (int64_t) b.size(); t.ne[1] = t.ne[2] = t.ne[3] = 1; t.nb[0] = 1; t.nb[1] = t.nb[2] = t.nb[3] = b.size();
        ggml_backend_tensor_get(&t, b.data(), 0, b.size());
        const auto end = b.begin() + off + (scr[j] > 0 ? GGML_PAD(need[j], 256) + scr[j] : need[j]);
        const bool ok = std::all_of(b.begin(), b.begin() + off, [](uint8_t v) { return v == 0x5a; }) && std::all_of(end, b.end(), [](uint8_t v) { return v == 0x5a; });
        if (!ok) { printf("  %s: card %zu wrote outside the place of its nodes\n", of.c_str(), j); fails++; }
        if (scr[j] > 0) { printf("  scratch %s: card %zu took %zu of %zu bytes\n", of.c_str(), j, used[j], scr[j]); }
        if (used[j] > scr[j]) { printf("  %s: card %zu's kernels took more scratch than they said (%zu, not %zu)\n", of.c_str(), j, used[j], scr[j]); fails++; }
    }
    // the KV's rows lie where the parts say, and nothing was written between them (other layers' cells in the pool)
    bool kv_ok = true;
    for (const char * k : { "ck.1", "cv.1" }) {
        const ggml_tensor * all = w0.t.at(k);
        std::vector<ggml_fp16_t> want(ggml_nelements(all));
        ggml_backend_tensor_get(all, want.data(), 0, ggml_nbytes(all));
        int64_t first = 0;   // the card's first column
        for (size_t j = 0; j < o.n; j++) {
            const ggml_tensor * p = o.part.at({ w.t.at(k), j });
            if (ggml_nelements(p) == 0) { continue; }
            std::vector<ggml_fp16_t> got(ggml_nbytes(p) / sizeof(ggml_fp16_t));
            ggml_backend_tensor_get(p, got.data(), 0, ggml_nbytes(p));
            const int64_t row = p->nb[1] / sizeof(ggml_fp16_t);
            for (int64_t i = 0; i < (int64_t) got.size(); i++) {
                const float f = i % row < p->ne[0] ? ggml_fp16_to_fp32(want[i / row * all->ne[0] + first + i % row]) : 0.0f;
                kv_ok = kv_ok && std::fabs(ggml_fp16_to_fp32(got[i]) - f) < tolerance * (1.0 + std::fabs(f));
            }
            first += p->ne[0];
        }
    }
    printf("  KV     %s: %s\n", of.c_str(), kv_ok ? "equal (every row in its place, nothing between them)" : "DIFFERENT");
    fails += !kv_ok;
    if (!gaps) { run_case(host, all_cards, w, head, ff, vocab, n_out, lone, n_deep, big, true, experts); }
}

// The model's side of the change of mode (src/llama-halves-fork.h): tensors whole on their cards, then in parts in the same memory, then whole again. Cards are byte arrays here. late: a
// step's writes land after the reads of the step behind it, as they may on a card
void halves_case(size_t n, size_t most, bool late) {
    std::mt19937 rng(7);
    std::vector<halves_group> gs;
    std::vector<std::vector<uint8_t>> mem;   // the tensors
    std::vector<size_t> home;                // and the card of each
    const auto add = [&](size_t rows, size_t row_b, bool columns, bool gaps, size_t use, size_t apart = 0) {   // apart: card j's rows lie row_b + (j + 1) * apart bytes apart
        halves_group g;
        g.rows = rows; g.row_b = row_b; g.columns = columns; g.gaps = gaps; g.use = use;
        for (size_t j = 0; j < n; ++j) {
            if (apart) { g.stride.push_back(row_b + (j + 1) * apart); }
            g.t.push_back((int) mem.size()); home.push_back(j); mem.emplace_back(rows * halves_stride(g, j));
            for (uint8_t & b : mem.back()) { b = (uint8_t) rng(); }
        }
        gs.push_back(g);
    };
    add(12 * n, 40, false, false, 0); add(7, 24 * n, true, false, 0); add(3 * n, 200, false, false, 0); add(9, 24 * n, true, false, 0); add(9, 24 * n, true, false, 0);
    add(50, 16 * n, true, true, 33);  add(50, 8 * n, true, true, 0);
    add(50, 16 * n, true, true, 41, 12);   // a KV in a pool: a card's rows hold the cells of all its layers, so the next row of one layer is farther on the card with more of them
    halves_sort(gs);
    const std::vector<std::vector<uint8_t>> whole = mem;
    std::vector<std::vector<uint8_t>> spare(n, std::vector<uint8_t>(halves_spare(gs)));
    bool ok = halves_spare(gs) == 9 * 24 * n;
    const auto at = [&](size_t card, int area) -> std::vector<uint8_t> & { ok = ok && (area == HALVES_SPARE || home[area] == card); return area == HALVES_SPARE ? spare[card] : mem[area]; };
    using landed = std::vector<std::vector<uint8_t>>;
    const auto go = [&](bool to_parts) {
        const auto steps = halves_steps(gs, most, to_parts);
        const auto write = [&](const std::vector<halves_copy> & s, const landed & l) {
            for (size_t i = 0; i < s.size(); ++i) { for (size_t r = 0; r < s[i].n; ++r) { memcpy(&at(s[i].to, s[i].to_area).at(s[i].to_at + r * s[i].to_row), &l[i][r * s[i].width], s[i].width); } }
        };
        landed before;
        for (size_t i = 0; i < steps.size(); ++i) {
            if (!late && i > 0) { write(steps[i - 1], before); }
            landed now;
            size_t b = 0;
            for (const halves_copy & c : steps[i]) {
                now.emplace_back(c.n * c.width);
                for (size_t r = 0; r < c.n; ++r) { memcpy(&now.back()[r * c.width], &at(c.from, c.from_area).at(c.from_at + r * c.from_row), c.width); }
                b += c.n * c.width;
            }
            ok = ok && b <= std::max({ most, 24 * n * n, (size_t) 400 });   // or a row of every tensor in the step
            if (late && i > 0) { write(steps[i - 1], before); }
            before = std::move(now);
        }
        if (!steps.empty()) { write(steps.back(), before); }
    };
    go(true);
    for (size_t g = 0; g < gs.size(); ++g) {
        const halves_group & G = gs[g];
        for (size_t j = 0; j < n; ++j) {
            for (size_t k = 0; k < n; ++k) {
                const halves_place p = halves_part(gs, g, j, k);
                const size_t rows = G.columns ? (G.gaps ? G.use : G.rows) : G.rows / n, w = G.columns ? G.row_b / n : G.row_b, first = G.columns ? j * w : j * rows * w;
                for (size_t r = 0; r < rows; ++r) { ok = ok && memcmp(&at(j, p.area).at(p.at + r * p.row_b), &whole[G.t[k]].at(first + r * halves_stride(G, k)), w) == 0; }
            }
        }
    }
    printf("%s   halves in the memory of the whole tensors, %zu cards, %zu bytes a step%s: every part in its place\n", ok ? "ok  " : "FAIL", n, most, late ? ", late writes" : "");
    fails += !ok;
    go(false);
    ok = mem == whole;
    printf("%s   ... and whole again\n", ok ? "ok  " : "FAIL");
    fails += !ok;
}

// A tensor cut inside its blocks (the states of recurrent layers), whole on card `home`: to its parts beside it and back, in steps of at most `most` bytes. It went whole through ordinary RAM
// with a wait at every copy: 150 MiB in 110 ms (Qwen3.8 27B)
void blocks_case(size_t n, size_t home, size_t most) {
    const size_t unit = 4, count = 5;
    std::vector<int64_t>  ne;   // two kinds of blocks: 3 of 6 units a card (the first card one more), 2 of 1 unit a card
    const uint32_t nr[2] = { 3, 2 };
    size_t run = 0;
    for (int g = 0; g < 2; ++g) { for (size_t j = 0; j < n; ++j) { ne.push_back(g == 0 ? 6 + (j == 0) : 1); run += nr[g] * ne.back() * unit; } }
    std::mt19937 rng(11);
    std::vector<uint8_t> whole(count * run);
    for (uint8_t & b : whole) { b = (uint8_t) rng(); }
    std::vector<std::vector<uint8_t>> part, mem;   // a part as it has to be, byte by byte; and the memory the steps work on: the whole tensor, then the parts
    std::vector<msplit_cut> cut;
    for (size_t j = 0; j < n; ++j) {
        cut.push_back(msplit_part_cut(whole.size(), run, unit, 1, ne.data(), nr, 2, n, j));
        part.emplace_back();
        size_t o = 0;
        for (size_t c = 0; c < count; ++c) {
            for (int g = 0; g < 2; ++g) { for (uint32_t i = 0; i < nr[g]; ++i) { for (size_t k = 0; k < n; ++k) { for (size_t b = 0; b < ne[g * n + k] * unit; ++b, ++o) { if (k == j) { part[j].push_back(whole[o]); } } } } }
        }
    }
    bool ok = true;
    const auto go = [&](bool to_parts) {
        std::vector<halves_copy> copies;
        for (size_t j = 0; j < n; ++j) { halves_blocks(cut[j], home, j, 0, (int) j + 1, to_parts, copies); }
        for (const auto & s : halves_pack(copies, most)) {
            size_t b = 0;
            for (const halves_copy & c : s) {
                const size_t j = (size_t) std::max(c.from_area, c.to_area) - 1;
                ok = ok && c.from == (to_parts ? home : j) && c.to == (to_parts ? j : home);
                for (size_t r = 0; r < c.n; ++r) { for (size_t i = 0; i < c.width; ++i) { mem[c.to_area].at(c.to_at + r * c.to_row + i) = mem[c.from_area].at(c.from_at + r * c.from_row + i); } }
                b += c.n * c.width;
            }
            ok = ok && b > 0 && b <= most;
        }
    };
    mem.push_back(whole);
    for (size_t j = 0; j < n; ++j) { mem.emplace_back(part[j].size()); }
    go(true);
    for (size_t j = 0; j < n; ++j) { ok = ok && mem[j + 1] == part[j]; }
    std::fill(mem[0].begin(), mem[0].end(), 0);
    go(false);
    ok = ok && mem[0] == whole;
    printf("%s   a tensor cut inside blocks, whole on card %zu of %zu, %zu bytes a step: to its parts and back\n", ok ? "ok  " : "FAIL", home, n, most);
    fails += !ok;
}

}   // namespace

// the cards' own sum of two tensors, where their backend has one: sizes that rise (the CUDA backend's memory for them grows with the largest that came), one that falls,
// and one above the most it takes, which goes in slices. Odd counts too: the CUDA backend stopped at a sum whose bytes are no multiple of 16 (Wan on
// two cards)
void sums_case(const std::vector<ggml_backend_t> & cards) {
    const ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(cards[0]));
    const auto init = (ggml_backend_comm_init_t)             ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_init");
    const auto sum  = (ggml_backend_comm_allreduce_tensor_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allreduce_tensor");
    const auto done = (ggml_backend_comm_free_t)             ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_free");
    if (!init || !sum || !done || cards.size() < 2 || ggml_backend_dev_backend_reg(ggml_backend_get_device(cards[1])) != reg) { return; }
    ggml_backend_t two[2] = { cards[0], cards[1] };
    void * comm = init(two, 2);
    if (!comm) { return; }
    for (const int64_t n : { 1000, 1001, 300000, 300003, 700000, 300000, 9000000, 9000001 }) {
        ggml_context_ptr ctx(ggml_init({ 4 * ggml_tensor_overhead(), nullptr, true }));
        ggml_tensor * t[2];
        ggml_backend_buffer_ptr buf[2];
        std::vector<float> v(n);
        for (int j = 0; j < 2; j++) {
            t[j] = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n);
            t[j]->flags |= GGML_TENSOR_FLAG_COMPUTE;
            buf[j].reset(ggml_backend_alloc_buffer(two[j], ggml_nbytes(t[j]) + 4096));
            ggml_backend_tensor_alloc(buf[j].get(), t[j], ggml_backend_buffer_get_base(buf[j].get()));
            for (int64_t i = 0; i < n; i++) { v[i] = j == 0 ? float(i % 1024) : float(2 * (i % 511)); }
            ggml_backend_tensor_set(t[j], v.data(), 0, ggml_nbytes(t[j]));
        }
        bool ok = sum(comm, t);
        for (int j = 0; j < 2; j++) {
            ggml_backend_synchronize(two[j]);
            ggml_backend_tensor_get(t[j], v.data(), 0, ggml_nbytes(t[j]));
            for (int64_t i = 0; i < n; i++) { ok = ok && v[i] == float(i % 1024 + 2 * (i % 511)); }
        }
        printf("  sum of %lld values on two cards: %s\n", (long long) n, ok ? "equal" : "DIFFERENT");
        fails += !ok;
    }
    done(comm);
}

// a variable of the environment, unless the caller set it
void env_default(const char * name, const char * value) {
#ifdef _WIN32
    if (!getenv(name)) { _putenv_s(name, value); }
#else
    setenv(name, value, 0);
#endif
}

// the rows of a table come with the call, as an input (Qwen4's second token table, read from the file), in a type a CUDA card looks up only in rows of 256 values:
// the lookup is the host's. Sent to the cards it ended the server at its first token (Qwen4 35B, row 57866)
void input_table_case(ggml_backend_t host, std::vector<ggml_backend_t> cards) {
    const int64_t n = 128, rows = 6;
    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr c(ggml_init(ip));
    ggml_tensor * tab = ggml_new_tensor_2d(c.get(), GGML_TYPE_IQ4_NL, n, rows);
    ggml_tensor * ids = ggml_new_tensor_1d(c.get(), GGML_TYPE_I32, rows);
    ggml_set_name(tab, "tab"); ggml_set_input(tab);
    ggml_set_name(ids, "ids"); ggml_set_input(ids);
    ggml_tensor * out = ggml_scale(c.get(), ggml_get_rows(c.get(), tab, ids), 2.0f);
    ggml_set_output(out);
    ggml_cgraph * gf = ggml_new_graph(c.get());
    ggml_build_forward_expand(gf, out);
    ggml_msplit * m = ggml_msplit_new(cards.data(), cards.size(), host,
        [](const ggml_tensor *, void *) { ggml_msplit_state s = {}; s.axis = GGML_BACKEND_SPLIT_AXIS_UNKNOWN; s.nr[0] = 1; s.n_segments = 1; return s; },
        [](const ggml_tensor *, size_t, void *) -> ggml_tensor * { return nullptr; }, nullptr);
    if (!ggml_msplit_cut(m, gf)) { printf("  a table that comes with the call: the cut failed\n"); fails++; ggml_msplit_free(m); return; }
    std::vector<float>   f(n * rows), back(n * rows), want(n * rows);
    std::vector<char>    q(ggml_nbytes(tab));
    std::vector<int32_t> pick(rows);
    for (size_t i = 0; i < f.size(); i++) { f[i] = std::sin(0.37f * (float) i); }
    ggml_quantize_chunk(tab->type, f.data(), q.data(), 0, rows, n, nullptr);
    ggml_get_type_traits(tab->type)->to_float(q.data(), back.data(), n * rows);
    for (int64_t r = 0; r < rows; r++) {
        pick[r] = (int32_t) (rows - 1 - r);
        for (int64_t i = 0; i < n; i++) { want[r * n + i] = 2.0f * back[pick[r] * n + i]; }
    }
    ggml_backend_tensor_set(tab, q.data(), 0, q.size());
    ggml_backend_tensor_set(ids, pick.data(), 0, ggml_nbytes(ids));
    if (ggml_msplit_run(m) != GGML_STATUS_SUCCESS) { printf("  a table that comes with the call: it did not run\n"); fails++; }
    else { check("rows", want, out, "a table that comes with the call"); }
    ggml_msplit_free(m);
}

// a layer whose KV lies whole on card 0: the other card's part has no elements and no memory. The part serves every cut, so a cut must not give it an address inside its
// own memory: that cut went, and the next one made a view of memory that was gone (Gemma 4 31B with its draft and two users, rows 58947, 58950 and 58958)
void empty_part_case(ggml_backend_t host, const std::vector<ggml_backend_t> & all_cards) {
    std::vector<ggml_backend_t> cards(all_cards.begin(), all_cards.begin() + 2);
    ggml_init_params ip = { 32 * ggml_tensor_overhead() + 2 * ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ck(ggml_init(ip)), cp(ggml_init(ip));
    struct one { ggml_tensor * kv; ggml_tensor * part[2]; ggml_msplit_state st; } o = {};
    o.kv = ggml_new_tensor_2d(ck.get(), GGML_TYPE_F32, 8, 4);
    ggml_set_name(o.kv, "kv");
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ck.get(), cards[0]));
    o.st.axis = GGML_BACKEND_SPLIT_AXIS_0; o.st.ne[0] = 8; o.st.ne[1] = 0; o.st.nr[0] = 1; o.st.n_segments = 1;
    for (size_t j = 0; j < 2; j++) { o.part[j] = ggml_msplit_part_shape(cp.get(), o.kv, &o.st, 2, j); }
    o.part[0]->buffer = o.kv->buffer; o.part[0]->data = o.kv->data;
    std::vector<float> v(32);
    for (size_t i = 0; i < v.size(); i++) { v[i] = 0.5f + (float) i; }
    ggml_backend_tensor_set(o.kv, v.data(), 0, ggml_nbytes(o.kv));
    for (int round = 0; round < 2; round++) {
        ggml_context_ptr c(ggml_init(ip));
        ggml_tensor * add = ggml_new_tensor_1d(c.get(), GGML_TYPE_F32, 1);
        ggml_set_name(add, "add"); ggml_set_input(add);
        ggml_tensor * out = ggml_mul(c.get(), ggml_view_2d(c.get(), o.kv, 8, 2, o.kv->nb[1], o.kv->nb[1]), add);
        ggml_set_output(out);
        ggml_cgraph * gf = ggml_new_graph(c.get());
        ggml_build_forward_expand(gf, out);
        ggml_msplit * m = ggml_msplit_new(cards.data(), cards.size(), host,
            [](const ggml_tensor * t, void * ud) {
                if (t == ((one *) ud)->kv) { return ((one *) ud)->st; }
                ggml_msplit_state s = {}; s.axis = GGML_BACKEND_SPLIT_AXIS_UNKNOWN; s.nr[0] = 1; s.n_segments = 1; return s; },
            [](const ggml_tensor * t, size_t j, void * ud) -> ggml_tensor * { return t == ((one *) ud)->kv ? ((one *) ud)->part[j] : nullptr; }, &o);
        if (!ggml_msplit_cut(m, gf)) { printf("  an empty part: the cut failed\n"); fails++; ggml_msplit_free(m); return; }
        const float two = 2.0f;
        ggml_backend_tensor_set(add, &two, 0, sizeof two);
        if (ggml_msplit_run(m) != GGML_STATUS_SUCCESS) { printf("  an empty part: it did not run\n"); fails++; }
        std::vector<float> want(16);
        for (size_t i = 0; i < want.size(); i++) { want[i] = 2.0f * v[8 + i]; }
        check("rows", want, out, "a KV whole on one card");
        if (o.part[1]->buffer || o.part[1]->data) { printf("  an empty part: the cut gave the shared part an address of its own memory\n"); fails++; ggml_msplit_free(m); return; }
        ggml_msplit_free(m);
    }
}

int main(int argc, char ** argv) {
    for (size_t n : { 2, 3, 4 }) { for (size_t most : { 100, 5000 }) { for (bool late : { false, true }) { halves_case(n, most, late); } } }
    for (size_t n : { 2, 3 }) { for (size_t most : { 10, 100, 5000 }) { blocks_case(n, n - 1, most); } }
    // the comparison is of the cut, not of a card's number formats: NVIDIA's library multiplies F32 in TF32 where a shape suits it, and the CUDA backend's
    // sum of two cards sends F32 as BF16. Both off, the parts equal the whole graph to 1e-06 on two RTX 3090 (with them 1.5e-02)
    env_default("NVIDIA_TF32_OVERRIDE", "0");
    env_default("GGML_CUDA_AR_BF16_THRESHOLD", "0");
    ggml_backend_load_all();
    ggml_backend_ptr host(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    std::vector<ggml_backend_ptr> owned;
    std::vector<ggml_backend_t>   cards;
    std::string names = argc > 1 ? argv[1] : "";
    for (int j = 0; names.empty() ? j < 4 : !names.empty(); j++) {
        if (argc > 1) {
            const size_t      c    = names.find(',');
            const std::string name = names.substr(0, c);
            names = c == std::string::npos ? "" : names.substr(c + 1);
            ggml_backend_dev_t dev = ggml_backend_dev_by_name(name.c_str());
            if (!dev) { printf("no device %s\n", name.c_str()); return 1; }
            owned.emplace_back(ggml_backend_dev_init(dev, nullptr));
        } else {
            owned.emplace_back(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
        }
        cards.push_back(owned.back().get());
        if (argc > 1 && names.empty()) { break; }
    }
    if (!host || !cards.back()) { printf("no backend\n"); return 1; }
    const weights w = make_weights(host.get());
    if (cards.size() > 1) { empty_part_case(host.get(), cards); }

    printf("matrix split of our own against the whole graph, %zu cards (%s):\n", cards.size(), argc > 1 ? argv[1] : "CPU backends");
    run_case(host.get(), cards, w, { 4 },          { 64 },             { 40 });
    run_case(host.get(), cards, w, { 2, 2 },       { 32, 32 },         { 20, 20 });
    run_case(host.get(), cards, w, { 3, 1 },       { 40, 24 },         { 25, 15 });   // unequal cards
    run_case(host.get(), cards, w, { 2, 1, 1 },    { 24, 24, 16 },     { 10, 20, 10 });
    run_case(host.get(), cards, w, { 2, 2, 0 },    { 32, 32, 0 },      { 20, 20, 0 });   // a card that holds nothing
    run_case(host.get(), cards, w, { 1, 1, 1, 1 }, { 16, 16, 16, 16 }, { 10, 10, 10, 10 });
    // as an answer pass: the logits of the last row only, and a pass that wants no output (the cut aborted on its empty row list: Gemma 4 31B)
    run_case(host.get(), cards, w, { 2, 2 },       { 32, 32 },         { 20, 20 }, 1);
    run_case(host.get(), cards, w, { 3, 1 },       { 40, 24 },         { 25, 15 }, 0);
    // a layer whose attention is not cut, between cut ones
    run_case(host.get(), cards, w, { 2, 2 },       { 32, 32 },         { 20, 20 }, 1, 1);
    run_case(host.get(), cards, w, { 2, 2 },       { 32, 32 },         { 20, 20 }, 1, 0);
    // the KV in the pool
    const weights ws = make_weights(host.get(), true);
    run_case(host.get(), cards, ws, { 2, 2 },      { 32, 32 },         { 20, 20 }, 1, -1, 0, false, false, true);
    run_case(host.get(), cards, ws, { 4 },          { 64 },             { 40 });
    run_case(host.get(), cards, ws, { 2, 2 },       { 32, 32 },         { 20, 20 });
    run_case(host.get(), cards, ws, { 3, 1 },       { 40, 24 },         { 25, 15 }, 1);
    run_case(host.get(), cards, ws, { 2, 1, 1 },    { 24, 24, 16 },     { 10, 20, 10 });
    run_case(host.get(), cards, ws, { 2, 2, 0 },    { 32, 32, 0 },      { 20, 20, 0 });
    run_case(host.get(), cards, ws, { 2, 2 },       { 32, 32 },         { 20, 20 }, 1, 1);
    // expert layers: the experts whole on one card (layer 0's on the first, layer 1's on the last), every other matrix cut over all cards
    run_case(host.get(), cards, w, { 2, 2 },       { 32, 32 },         { 20, 20 }, 1, -1, 0, false, false, true);
    run_case(host.get(), cards, w, { 2, 1, 1 },    { 24, 24, 16 },     { 10, 20, 10 }, 1, -1, 0, false, false, true);
    run_case(host.get(), cards, w, { 1, 1, 1, 1 }, { 16, 16, 16, 16 }, { 10, 10, 10, 10 }, -1, -1, 0, false, false, true);
    // a deep graph (the cut ran out of stack: Qwen3.8 27B, 64 layers)
    run_case(host.get(), cards, w, { 2, 2 },       { 32, 32 },         { 20, 20 }, 1, -1, 8000);
    // the scratch of a cut graph was planned for all of a card's nodes together. One over 4 MiB among them says no side streams, but the pieces without it ran some and took more than was
    // lent (Gemma 4 31B, 128 tokens: 18298880 bytes, 12095488 planned). A card rounds these matrices' input to 8 bits: where the order of a sum moves a value
    // over the edge of a step, the product moves by a step (2^-7 of the largest value) times a weight (at most a half)
    tolerance = std::ldexp(1.0, -8);
    const weights wq = make_weights(host.get(), true, true);
    run_case(host.get(), cards, wq, { 2, 2 },      { 32, 32 },         { 20, 20 }, 1);
    const std::map<size_t, size_t> without = scratch;
    run_case(host.get(), cards, wq, { 2, 2 },      { 32, 32 },         { 20, 20 }, 1, -1, 0, true);
    for (const auto & c : without) {
        const bool ok = scratch[c.first] >= c.second;
        printf("  scratch of card %zu with a node over 4 MiB in one piece: %zu bytes, without it %zu: %s\n", c.first, scratch[c.first], c.second, ok ? "ok" : "the other pieces lack it");
        fails += !ok;
    }
    sums_case(cards);
    input_table_case(host.get(), cards);
    printf("%s\n", fails ? "FAILED" : "all equal");
    return fails ? 1 : 0;
}
