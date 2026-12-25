// multidevice (fork): one matrix cut into parts over any cards, the parts' results merged as each arrives (user 2026-12-25: "do matrix splitting and merging
// there", "nowhere in design assume 2 equal 3090"). The cut points come from the caller: the estimators give each card's share from its speed, its memory and
// its link (src/llama-splitplan-fork.h, dsb_target), the planner only picks the mode. Parts may be unequal, a card may have none, and the cards may be of
// different vendors: everything here goes through the calls every backend has. The distribute and the merge code are copies of the pieces of
// ggml-backend-meta.cpp this job needs (its buffer set_tensor for AXIS_0 and AXIS_1, its generic allreduce), kept here so that file stays as upstream has it.
//
// A layer's pair of cut matrices and what crosses the cards:
//   up    W1 [n_in, n_hid]   cut by outputs (axis 1): a card holds whole rows and computes its slice of the hidden values from the whole input; nothing crosses
//   down  W2 [n_hid, n_out]  cut by inputs (axis 0) at the same points: a card multiplies its slice and gets a partial sum of the whole output
//   merge                    the sum of the cards' partial sums, which every card needs whole for the next matrix
#pragma once
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

// Each card's elements of the n along a cut axis: by its share (any scale; a share of 0: none), in whole steps (a block of the weight's type, a head). A border is
// the step nearest to the shares' running sum, so no card is more than half a step from its share; the last card with a share ends at n. Empty: n is not whole
// steps, or no card has a share.
static inline std::vector<int64_t> ggml_multi_cut(int64_t n, int64_t step, const std::vector<double> & share) {
    double sum  = 0.0;
    int    last = -1;
    for (size_t j = 0; j < share.size(); ++j) { if (share[j] > 0.0) { sum += share[j]; last = (int) j; } }
    if (n <= 0 || step <= 0 || n % step != 0 || last < 0) { return {}; }
    std::vector<int64_t> ne(share.size(), 0);
    double  run = 0.0;
    int64_t low = 0;
    for (int j = 0; j <= last; ++j) {
        if (!(share[j] > 0.0)) { continue; }
        run += share[j];
        const int64_t high = j == last ? n : std::min(n, std::max(low, (int64_t) std::llround(run / sum * (double) n / (double) step) * step));
        ne[j] = high - low;
        low   = high;
    }
    return ne;
}

// A card's part of a matrix: the whole's type and shape with ne elements along the cut axis. Its data comes from ggml_multi_distribute.
static inline ggml_tensor * ggml_multi_part(ggml_context * ctx, const ggml_tensor * whole, int axis, int64_t ne) {
    int64_t dims[GGML_MAX_DIMS];
    for (int i = 0; i < GGML_MAX_DIMS; ++i) { dims[i] = whole->ne[i]; }
    dims[axis] = ne;
    return ggml_new_tensor(ctx, whole->type, std::max(ggml_n_dims(whole), axis + 1), dims);
}

// The whole matrix's data (host memory, as the model file has it) into the cards' parts, in card order along the axis; a null part or one without elements is
// skipped. By inputs (axis 0) every row gives each card its run of whole blocks, by outputs (axis 1) each card takes a run of whole rows. false: the parts do not
// make up the whole (nothing may be used then).
static inline bool ggml_multi_distribute(const ggml_tensor * whole, const void * data, int axis, ggml_tensor * const * part, size_t n_part) {
    if ((axis != 0 && axis != 1) || whole->ne[2] != 1 || whole->ne[3] != 1) { return false; }
    const int64_t blck = ggml_blck_size(whole->type);
    const size_t  row  = whole->nb[1];
    int64_t sum = 0;
    for (size_t j = 0; j < n_part; ++j) {
        const ggml_tensor * p = part[j];
        if (p == nullptr || p->ne[axis] == 0) { continue; }
        if (p->type != whole->type || p->ne[1 - axis] != whole->ne[1 - axis] || (axis == 0 && p->ne[0] % blck != 0)) { return false; }
        sum += p->ne[axis];
    }
    if (sum != whole->ne[axis]) { return false; }
    size_t off = 0;   // bytes into a row (axis 0) or into the data (axis 1)
    for (size_t j = 0; j < n_part; ++j) {
        ggml_tensor * p = part[j];
        if (p == nullptr || p->ne[axis] == 0) { continue; }
        if (axis == 0) {
            const size_t nb = (size_t) (p->ne[0] / blck) * ggml_type_size(whole->type);
            ggml_backend_tensor_set_2d(p, (const char *) data + off, 0, nb, (size_t) whole->ne[1], p->nb[1], row);
            off += nb;
        } else {
            const size_t nb = (size_t) p->ne[1] * row;
            ggml_backend_tensor_set(p, (const char *) data + off, 0, nb);
            off += nb;
        }
    }
    return true;
}

// The sum of the cards' partial results on one card. The card's own partial is where the sum grows; every other card's partial lands in a slot here and is added
// when it arrives, in whatever order the cards finish; the arrival that leaves none to come completes the sum, and the card may go on. The copy and the add are
// the generic ones every backend has (copy to a temporary on the receiver, add in place); a pair of cards with a faster way of its own replaces those two calls
// and nothing else. Rule for the caller: a card sends its partial before the first arrival is added to it.
// shortcut: every card sends to every other, N (N - 1) copies a merge; sum over a tree when a rig has more than a handful of cards
struct ggml_multi_merge {
    ggml_backend_t             backend = nullptr;   // the card that holds this sum
    ggml_context *             ctx     = nullptr;   // the tensors below
    ggml_backend_buffer_t      buf     = nullptr;   // the slots' memory
    ggml_tensor *              own     = nullptr;   // the card's own partial, in the end the sum (the memory of the node its graph computes)
    std::vector<ggml_tensor *> slot;                // where the other cards' partials arrive
    std::vector<ggml_cgraph *> add;                 // own += slot[i]
    int                        left    = 0;         // partials still to come
};
static inline void ggml_multi_merge_free(ggml_multi_merge & m) {
    if (m.buf) { ggml_backend_buffer_free(m.buf); }
    if (m.ctx) { ggml_free(m.ctx); }
    m = ggml_multi_merge();
}
// like: a tensor of the partials' type and shape
static inline bool ggml_multi_merge_init(ggml_multi_merge & m, ggml_backend_t backend, const ggml_tensor * like, int n_others) {
    m = ggml_multi_merge();
    m.backend = backend;
    const size_t n = (size_t) std::max(0, n_others);
    ggml_init_params ip = { ggml_tensor_overhead() * (2 * n + 2) + ggml_graph_overhead_custom(8, false) * n, nullptr, true };
    m.ctx = ggml_init(ip);
    if (m.ctx == nullptr) { return false; }
    for (size_t i = 0; i < n; ++i) { m.slot.push_back(ggml_dup_tensor(m.ctx, like)); }
    if (n > 0) {
        m.buf = ggml_backend_alloc_ctx_tensors(m.ctx, backend);   // the slots only: what follows has no memory of its own
        if (m.buf == nullptr) { ggml_multi_merge_free(m); return false; }
    }
    m.own = ggml_dup_tensor(m.ctx, like);
    for (size_t i = 0; i < n; ++i) {
        ggml_cgraph * g = ggml_new_graph_custom(m.ctx, 8, false);
        ggml_build_forward_expand(g, ggml_add_inplace(m.ctx, m.own, m.slot[i]));
        m.add.push_back(g);
    }
    return true;
}
// A new sum: the card's own partial (the node of its graph, its memory set) and all the others still to come
static inline void ggml_multi_merge_begin(ggml_multi_merge & m, const ggml_tensor * own) {
    m.own->buffer = own->buffer;
    m.own->data   = own->data;
    for (ggml_cgraph * g : m.add) {
        ggml_tensor * s = ggml_graph_node(g, 0);
        s->buffer = own->buffer;
        s->data   = own->data;
    }
    m.left = (int) m.slot.size();
}
// card `from` sends its partial to slot i of the sum on another card
static inline void ggml_multi_send(ggml_backend_t from, const ggml_tensor * partial, ggml_multi_merge & to, int i) {
    ggml_backend_tensor_copy_async(from, to.backend, partial, to.slot[i]);
}
// Slot i has arrived (on a backend with queues: is on its way, the add waits for it): add it. Returns the partials still to come, 0: the sum is whole, -1: the
// add failed.
static inline int ggml_multi_arrive(ggml_multi_merge & m, int i) {
    if (ggml_backend_graph_compute_async(m.backend, m.add[i]) != GGML_STATUS_SUCCESS) { return -1; }
    return --m.left;
}
