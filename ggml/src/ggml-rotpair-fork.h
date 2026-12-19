#pragma once
// fork: the rotation pair check over a graph (ggml-backend.cpp runs it on every computed graph; tests/test-rotpair-fork.cpp).
//
// A KV cache stores its rows plain or Hadamard rotated; every layer tensor carries which in op_params slot GGML_FORK_SLOT_KV_ROT (set by the cache's
// get_k / get_v / cpy_k / cpy_v: K 1 plain, 2 rotated; V 3 plain, 4 rotated). The rotation is its own inverse, so the graph must:
//   write   : rotate the new rows exactly when the cache stores rotated rows (SET_ROWS: src[0] the rows, src[2] the destination)
//   read K  : rotate q exactly when the keys are stored rotated (FLASH_ATTN_EXT, a key score MUL_MAT, LIGHTNING_INDEXER)
//   read V  : turn the output back exactly when the values are stored rotated; for a K-only cache (V a view of the K rows) q and the output pair,
//             with only shape ops between the attention and the turn back (a matmul there applied v_mla to the still rotated latent).
// A rotation is a MUL_MAT hinted GGML_HINT_SRC0_IS_HADAMARD (llama_mul_mat_hadamard). Unknown cases are not judged: a written value made by a
// concat of parts, a read of a concat of caches, a tensor that is not a cache.

#include "ggml.h"
#include "ggml-op-slots-fork.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

struct ggml_rot_pairs {
    int64_t n_rot       = 0;   // rotations in the graph
    int64_t n_konly     = 0;   // attentions over a K-only cache
    int64_t n_q_rot     = 0;   // attentions with q rotated
    int64_t n_out_rot   = 0;   // attentions with the output turned back
    int64_t n_unpaired  = 0;   // K-only: q rotated xor output turned back
    int64_t n_mm_between = 0;  // K-only: output turned back after a matmul
    int64_t n_writes    = 0;   // cache writes judged
    int64_t n_bad_write = 0;
    int64_t n_reads     = 0;   // cache reads judged
    int64_t n_bad_read  = 0;
    int64_t n_set_rows  = 0;   // all row writes
    std::string err;           // the first few mismatches, one per line

    bool ok() const { return !n_unpaired && !n_mm_between && !n_bad_write && !n_bad_read; }
};

static inline bool ggml_rot_is_rot(const ggml_tensor * t) {
    return t->op == GGML_OP_MUL_MAT && t->op_params[1] == GGML_HINT_SRC0_IS_HADAMARD;   // op-slot: MUL_MAT slot 1, upstream's hint (ggml_mul_mat_set_hint)
}

static inline bool ggml_rot_is_shape(const ggml_tensor * t) {
    return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_CONT || t->op == GGML_OP_CPY;
}

// a scheduler's input copy -> the tensor it copies (the scheduler puts its copies into the nodes' sources: a row rotated on one card and copied to the
// card of its cache write is a leaf there; MiMo after kv-fit's conversion, 2026-12-19)
typedef std::unordered_map<const ggml_tensor *, const ggml_tensor *> ggml_rot_copies;

// back through shape ops and scheduler copies; with n_mm, also through plain matmuls (via src[1], counted)
static inline const ggml_tensor * ggml_rot_back(const ggml_tensor * t, int * n_mm, const ggml_rot_copies * cp = nullptr) {
    for (int k = 0; t && k < 64; ++k) {
        if (cp) { const auto it = cp->find(t); if (it != cp->end()) { t = it->second; continue; } }
        if (ggml_rot_is_shape(t)) { t = t->src[0]; continue; }
        if (n_mm && t->op == GGML_OP_MUL_MAT && !ggml_rot_is_rot(t)) { ++*n_mm; t = t->src[1]; continue; }
        return t;
    }
    return t;
}

// the cache layer tensor behind a node's views (kv-tail: the layer tensor is itself a VIEW of its record), or null
static inline const ggml_tensor * ggml_rot_leaf(const ggml_tensor * x, const ggml_rot_copies * cp = nullptr) {
    for (int k = 0; x && k < 64; ++k) {
        if (cp) { const auto it = cp->find(x); if (it != cp->end()) { x = it->second; continue; } }
        if ((x->op == GGML_OP_NONE || x->op == GGML_OP_VIEW) && x->op_params[GGML_FORK_SLOT_KV_ROT]) { return x; }   // op-slot: NONE / VIEW
        if (x->op == GGML_OP_NONE || !ggml_rot_is_shape(x)) { return nullptr; }
        x = x->src[0];
    }
    return nullptr;
}

static inline int ggml_rot_tag(const ggml_tensor * x) { return x ? x->op_params[GGML_FORK_SLOT_KV_ROT] : 0; }   // op-slot: NONE / VIEW

static inline ggml_rot_pairs ggml_rot_pairs_check(ggml_cgraph * g, const ggml_rot_copies * cp = nullptr) {
    ggml_rot_pairs r;
    int n_err = 0;
    auto say = [&](const std::string & s) { if (n_err++ < 8) { r.err += s + "\n"; } };
    auto nm  = [](const ggml_tensor * t) { return std::string(t ? t->name : "?"); };
    auto rotated_in = [cp](const ggml_tensor * x) { const ggml_tensor * b = ggml_rot_back(x, nullptr, cp); return b && ggml_rot_is_rot(b); };

    const int n = ggml_graph_n_nodes(g);
    std::unordered_map<const ggml_tensor *, int> out_rot;   // attention -> 1 turned back directly, 2 turned back after a matmul
    for (int i = 0; i < n; ++i) {
        const ggml_tensor * h = ggml_graph_node(g, i);
        if (!ggml_rot_is_rot(h)) { continue; }
        ++r.n_rot;
        // the attentions behind it; a query-block loop joins its blocks' outputs by concats along the tokens before the one turn back (Inkling 2,
        // build_attn_iswa_impl), so both parts of such a concat are followed. A concat along the rows (dim 0) mixes the rotated head rows: not followed
        std::vector<std::pair<const ggml_tensor *, int>> st = { { h->src[1], 0 } };
        for (int k = 0; !st.empty() && k < 4096; ++k) {
            int n_mm = st.back().second;
            const ggml_tensor * a = ggml_rot_back(st.back().first, &n_mm, cp);
            st.pop_back();
            if (a && a->op == GGML_OP_FLASH_ATTN_EXT) { out_rot[a] = n_mm ? 2 : 1; }
            else if (a && a->op == GGML_OP_CONCAT && a->op_params[0] != 0) { st.push_back({ a->src[0], n_mm }); st.push_back({ a->src[1], n_mm }); }
        }
    }
    for (int i = 0; i < n; ++i) {
        const ggml_tensor * t = ggml_graph_node(g, i);
        if (t->op == GGML_OP_SET_ROWS) {
            ++r.n_set_rows;
            const int tg = ggml_rot_tag(ggml_rot_leaf(t->src[2], cp));
            if (!tg) { continue; }
            ++r.n_writes;
            const ggml_tensor * b = ggml_rot_back(t->src[0], nullptr, cp);
            const bool rot_in = b && ggml_rot_is_rot(b);
            const bool want = tg == 2 || tg == 4;
            if (rot_in != want && (rot_in || b == nullptr || b->op != GGML_OP_CONCAT)) {   // plain parts joined by a concat may hold rotated ones: unknown
                ++r.n_bad_write;
                say("write of " + nm(t->src[0]) + " into " + nm(t->src[2]) + " (stored " + (want ? "rotated" : "plain") + ") from " + (rot_in ? "rotated" : "plain") + " rows");
            }
            continue;
        }
        if ((t->op == GGML_OP_MUL_MAT && !ggml_rot_is_rot(t)) || t->op == GGML_OP_LIGHTNING_INDEXER) {   // a score against cached keys
            const bool li = t->op == GGML_OP_LIGHTNING_INDEXER;   // its q in src[0], keys in src[1]; a matmul has the keys in src[0]
            const int tg = ggml_rot_tag(ggml_rot_leaf(t->src[li ? 1 : 0], cp));
            if (tg != 1 && tg != 2) { continue; }
            if (!li) {   // attention without flash attention over a K-only cache reads V (a view of the K rows) by the softmax: not a key score
                const ggml_tensor * b1 = ggml_rot_back(t->src[1], nullptr, cp);
                if (b1 && b1->op == GGML_OP_SOFT_MAX) { continue; }
            }
            ++r.n_reads;
            if (rotated_in(t->src[li ? 0 : 1]) != (tg == 2)) {
                ++r.n_bad_read;
                say(nm(t) + " scores " + nm(t->src[li ? 1 : 0]) + " against " + (tg == 2 ? "rotated" : "plain") + " keys with " + (tg == 2 ? "plain" : "rotated") + " queries");
            }
            continue;
        }
        if (t->op != GGML_OP_FLASH_ATTN_EXT) { continue; }
        const ggml_tensor * lk = ggml_rot_leaf(t->src[1], cp);
        const ggml_tensor * lv = ggml_rot_leaf(t->src[2], cp);
        const int tk = ggml_rot_tag(lk), tv = ggml_rot_tag(lv);
        const auto it = out_rot.find(t);
        const bool q_rot = rotated_in(t->src[0]);
        const bool o_rot = it != out_rot.end();
        r.n_q_rot += q_rot; r.n_out_rot += o_rot;
        if (tk) {
            ++r.n_reads;
            if (q_rot != (tk == 2)) {
                ++r.n_bad_read;
                say(nm(t) + " reads " + (tk == 2 ? "rotated" : "plain") + " keys (" + nm(lk) + ") with " + (q_rot ? "rotated" : "plain") + " queries");
            }
        }
        if (lk && lk == lv) {   // K-only cache
            ++r.n_konly;
            if (q_rot != o_rot) { ++r.n_unpaired;   say(nm(t) + ": q " + (q_rot ? "rotated" : "plain") + ", output " + (o_rot ? "turned back" : "not turned back")); }
            if (o_rot && it->second == 2) { ++r.n_mm_between; say(nm(t) + ": output turned back after a matmul (wrong order)"); }
        } else if (tv) {        // separate V cache
            ++r.n_reads;
            if (o_rot != (tv == 4) || (o_rot && it->second == 2)) {
                ++r.n_bad_read;
                say(nm(t) + " reads " + (tv == 4 ? "rotated" : "plain") + " values (" + nm(lv) + "), output " + (!o_rot ? "not turned back" : it->second == 2 ? "turned back after a matmul" : "turned back"));
            }
        }
    }
    return r;
}
