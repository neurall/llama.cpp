#pragma once
// test: tests/test-rows-copy-fork.cpp (no GPU)
#include "ggml.h"
#include "../ggml-impl.h"   // ggml_are_same_layout

// fork: a gappy source view copied as rows (one 2D copy a plane) into a compact destination. The source pitch is nb[1], except for a single row,
// whose nb[1] can be anything: cudaMemcpy2D rejects a pitch below the row width ("invalid pitch argument", Inkling 2 + DSpark draft on 2 cards,
// 2026-11-26), so one row uses its own width; rows that overlap (pitch below the width) are no rows copy, the scheduler copies them plainly
static inline size_t ggml_cuda_rows_pitch(const ggml_tensor * src) {
    return src->ne[1] > 1 ? src->nb[1] : ggml_row_size(src->type, src->ne[0]);
}

static inline bool ggml_cuda_rows_copy_ok(const ggml_tensor * src, const ggml_tensor * dst) {
    return !ggml_are_same_layout(src, dst) && src->type == dst->type && ggml_are_same_shape(src, dst) &&
           src->nb[0] == dst->nb[0] && ggml_is_contiguous(dst) && ggml_cuda_rows_pitch(src) >= ggml_row_size(src->type, src->ne[0]);
}

// The fewest 2D copies that gather such a view: n[0] x n[1] of them, `rows` rows of `width` bytes, `pitch` bytes apart in the source and dst_pitch in the compact destination.
// The dims that follow each other without a gap are one row; of the others the longest goes through the copy's rows. A K view is [head dim, heads, cells]: one copy a head's plane
// was one a cell, and the thread that hands both cards their work spent 30 to 60 ms a layer on them (DeepSeek V4 Flash, 12k prompt on two cards, 2026-12-26)
struct ggml_cuda_rows_plan { size_t width = 0, pitch = 0, dst_pitch = 0; int64_t rows = 1, n[2] = { 1, 1 }; size_t src_step[2] = { 0, 0 }, dst_step[2] = { 0, 0 }; };
static inline ggml_cuda_rows_plan ggml_cuda_rows_plan_of(const ggml_tensor * src) {
    ggml_cuda_rows_plan p;
    p.width = ggml_row_size(src->type, src->ne[0]);
    int d = 1;
    while (d < GGML_MAX_DIMS && (src->ne[d] == 1 || src->nb[d] == p.width)) { p.width *= (size_t) src->ne[d++]; }
    int r = -1;   // the dim of the copy's rows
    for (int i = d; i < GGML_MAX_DIMS; ++i) { if (src->nb[i] >= p.width && src->ne[i] > 1 && (r < 0 || src->ne[i] > src->ne[r])) { r = i; } }
    p.pitch = p.dst_pitch = p.width;
    size_t at = p.width;   // the step of dim i in the compact destination
    for (int i = d, k = 0; i < GGML_MAX_DIMS; at *= (size_t) src->ne[i++]) {
        if (i == r)               { p.rows = src->ne[i]; p.pitch = src->nb[i]; p.dst_pitch = at; }
        else if (src->ne[i] > 1)  { p.n[k] = src->ne[i]; p.src_step[k] = src->nb[i]; p.dst_step[k++] = at; }
    }
    return p;
}
