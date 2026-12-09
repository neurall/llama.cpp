#pragma once
// fork: the K/V gather of MiniMax's block-sparse attention (MSA) decode path. The cells of a cache may be strided rows (the growing record of --moe kv-tail:
// one cell's heads side by side, the stride between cells the record's own, nb[2]). A view merging (head, cell) into one row index read the wrong rows there
// (MiniMax M3.1 2026-12-01: garbage with kv-token-major). The gather takes whole cells by cell number, then each group's own head of them.
#include "ggml.h"

// c: the cache view [D, HKV, n_kv, ns] (nb[1] = one head's row, nb[2] = the stride of a cell, nb[3] = a stream); tokc: I32 [per*Hd, ns], the cell of every
// column, ordered (t, k, group) with the group outermost, per = blk*K columns a group; HKV == Hd (one indexer head per GQA group).
// Returns F32 [D, per*Hd, ns]: column j of group g is the head g row of cell tokc[j].
static inline ggml_tensor * llama_msa_gather_group_heads_fork(ggml_context * ctx0, ggml_tensor * c, int64_t D, int64_t HKV, int64_t n_kv, int64_t ns,
                                                              ggml_tensor * tokc, int64_t per, int64_t Hd) {
    GGML_ASSERT(c->nb[1] == ggml_row_size(c->type, D) && "MSA: the heads of a cell sit side by side");
    ggml_tensor * rows  = ggml_view_3d(ctx0, c, D*HKV, n_kv, ns, c->nb[2], c->nb[3], 0);
    ggml_tensor * cells = ggml_get_rows(ctx0, rows, tokc);   // [D*HKV, per*Hd, ns]
    ggml_tensor * out = nullptr;
    for (int64_t g = 0; g < Hd; ++g) {
        ggml_tensor * pg = ggml_view_3d(ctx0, cells, D, per, ns, cells->nb[1], cells->nb[2], g*per*cells->nb[1] + g*(int64_t) ggml_row_size(cells->type, D));
        out = out ? ggml_concat(ctx0, out, pg, 1) : pg;
    }
    return ggml_cont(ctx0, out);
}
