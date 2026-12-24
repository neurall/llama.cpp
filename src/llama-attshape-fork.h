#pragma once
// fork: the distinct attention shapes of a model's layers, for the load probes that time the attention (llama-dsplit-fork.cpp: dsplit_att_bench, dsplit_att_kv_bench).
// A probe times one flash-attention op, and what that op costs depends on its heads and head sizes. One probed layer stood for every attention layer until
// 2026-12-24; Gemma 4 31B has 10 full-attention layers with 512-wide heads and 50 sliding-window layers (window 1024) with 256-wide heads, and its answer tokens
// measured (per-kernel recording, RTX 3090) 174 us for a full layer at 16384 cells (0.011 us a cell) and 41 us for a window layer at 1536 cells (0.017 to
// 0.027 us a cell): the probe is run once per distinct shape and each layer is priced from its own.
// Pure: no model or backend types. A recurrent layer reads no cells and has no shape.
#include <algorithm>
#include <cstdint>
#include <vector>

struct att_layer {
    bool recr = false, swa = false;   // recurrent (no context term); sliding-window
    int  n_head = 0, n_head_kv = 0, head_k = 0, head_v = 0;   // query heads, KV heads, the width of a K head and of a V head
    int  card = 0;   // the card the layer is on (an index the caller chooses), for the counts per card
};
// Whether a layer is sliding-window is no part of the shape (the op is the same, the layer reads fewer cells); it is counted per shape.
struct att_shape {
    int n_head = 0, n_head_kv = 0, head_k = 0, head_v = 0;
    int first = -1, first_full = -1;   // the first layer with this shape, and the first of them that sees the whole context (-1: none)
    int n_full = 0, n_swa = 0;         // its layers that see the whole context, and its sliding-window layers
    std::vector<int> on_card;          // its layers per card index
    int n() const { return n_full + n_swa; }
    int layer() const { return first_full >= 0 ? first_full : first; }   // the layer to probe: a full one where the shape has one (what the one-layer probe took)
};
// The shapes in the order of their first layer; of (if asked): each layer's index into them, -1 for a recurrent layer.
// per_shape false (--moe att-shapes=0): the rule until 2026-12-24, one shape for all: that of the first full-attention layer, else of the first attention layer.
static inline std::vector<att_shape> att_shapes(const std::vector<att_layer> & layers, std::vector<int> * of = nullptr, bool per_shape = true) {
    std::vector<att_shape> out;
    if (of) { of->assign(layers.size(), -1); }
    for (size_t i = 0; i < layers.size(); ++i) {
        const att_layer & l = layers[i];
        if (l.recr) { continue; }
        size_t s = 0;
        while (per_shape && s < out.size() && (out[s].n_head != l.n_head || out[s].n_head_kv != l.n_head_kv || out[s].head_k != l.head_k || out[s].head_v != l.head_v)) { s++; }
        if (s == out.size()) { att_shape n; n.n_head = l.n_head; n.n_head_kv = l.n_head_kv; n.head_k = l.head_k; n.head_v = l.head_v; n.first = (int) i; out.push_back(n); }
        att_shape & a = out[s];
        if (l.swa) { a.n_swa++; } else { a.n_full++; if (a.first_full < 0) { a.first_full = (int) i; } }
        if (l.card >= 0) { if ((size_t) l.card >= a.on_card.size()) { a.on_card.resize((size_t) l.card + 1, 0); } a.on_card[(size_t) l.card]++; }
        if (of) { (*of)[i] = (int) s; }
    }
    if (!per_shape && !out.empty()) { const att_layer & l = layers[(size_t) out[0].layer()]; out[0].n_head = l.n_head; out[0].n_head_kv = l.n_head_kv; out[0].head_k = l.head_k; out[0].head_v = l.head_v; }
    return out;
}
// The cell counts the KV probe times one shape at, from its ladder of counts (rising). The probe's record holds row_bytes a cell and may take limit_bytes.
// A shape with a layer that sees the whole context (window false): the ladder up to most cells (the context), ending before the first count whose record is
// above the limit, as the probe always did. A shape of sliding-window layers only (window true) reads no more than its window plus a pass (most): the ladder up
// to that, then that count itself, or the most cells the limit holds where that is less; a single count gets one a ladder step below it, for a slope.
// Gemma 4 31B on two cards (2026-12-24): one record of all 31 layers of card 0 at the full layers' 512-wide heads was 507904 B a cell, 4.2 GiB at 8192 cells
// against the limit of 1.5 GiB: one point, no curve, no result for any user of the probe.
// Every count is a whole number of `stride` cells: a flash-attention kernel reads the cells a stride at a time (FATTN_KQ_STRIDE, ggml-cuda/fattn-common.cuh) and
// the cache rounds every cell count up to it, so a count between two strides would be read past its end (the limit's 3780 cells of Gemma's window record: 3584).
static const int64_t ATT_CELL_STRIDE = 256;
static inline std::vector<int64_t> att_probe_cells(const std::vector<int64_t> & ladder, int64_t most, int64_t row_bytes, int64_t limit_bytes, bool window,
                                                   int64_t stride = ATT_CELL_STRIDE) {
    std::vector<int64_t> out;
    const int64_t g = stride > 0 ? stride : 1;
    const int64_t fit = limit_bytes / (row_bytes > 0 ? row_bytes : 1) / g * g, top = window ? std::min(fit, (most + g - 1) / g * g) : most;
    for (int64_t c : ladder) { if (c > top || c > fit) { break; } out.push_back(c); }
    if (!window) { return out; }
    if (top > 0 && (out.empty() || out.back() < top)) { out.push_back(top); }
    const int64_t step = ladder.size() >= 2 && ladder[0] > 0 ? ladder[1] / ladder[0] : 0;
    if (out.size() == 1 && step > 1 && out[0] / step / g * g >= g) { out.insert(out.begin(), out[0] / step / g * g); }
    return out;
}
