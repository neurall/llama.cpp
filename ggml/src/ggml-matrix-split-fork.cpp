// fork: matrix split of our own, see ggml-matrix-split-fork.h.
//
// Copied from the joint device's file (ggml-backend-meta.cpp), so that they work on a plain graph and on the cards' plain backends:
//   msplit_state_of          how an operation's result is cut when its sources are (the rule of every operation)
//   msplit_shape and the view and source part of msplit_card_tensor    the shape of a card's part
//   get_i_delayed* in ggml_msplit_cut    where a sum of the cards' parts may be made later
//   msplit_sum               the sum by copy and ADD, for cards of any make
// Nothing here calls that file: no device, backend, buffer type or table of it is used.
#include "ggml-matrix-split-fork.h"

#include "ggml-alloc-fork.h"
#include "ggml-cpp.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

extern "C" void ggml_backend_tensor_set_input_fork(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);   // ggml-backend.cpp: a graph's input, not behind the uploads
// ggml-backend.cpp: what the scheduler does around a card's split for the expert cache. Steps: 1 the cache's tables and uploads, 2 the graph's bells go
// to the bell thread, 4 the launch (a failed one stops the bell thread's wait), 16 every bell is served
extern "C" enum ggml_status ggml_backend_split_steps_fork(ggml_backend_t backend, struct ggml_cgraph * graph, int steps, enum ggml_status launched);

typedef struct ggml_backend_meta_split_state msplit_state;   // the public struct of ggml-backend.h
typedef enum ggml_backend_meta_split_axis    msplit_axis;

struct msplit_rules {
    size_t             n    = 0;         // cards
    ggml_msplit_leaf_t leaf = nullptr;   // the planner's order for a weight or a KV tensor
    void *             ud   = nullptr;
    std::set<const ggml_tensor *> host;  // made on the host and sent to every card: the same on all
    std::set<const ggml_tensor *> handed;   // made whole on one card and wanted by all: zeros on the other cards, and the sum of the parts hands it over
    std::map<std::pair<const ggml_tensor *, bool>, msplit_state> cache;   // of the graph being cut
};

// bytes spanned by all dims except skip_dim
static size_t msplit_inner_extent(const struct ggml_tensor * tensor, int skip_dim) {
    size_t extent = 0;
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if (i != skip_dim && tensor->ne[i] > 1) {
            extent += (size_t) (tensor->ne[i] - 1) * tensor->nb[i];
        }
    }
    return extent;
}

// the view dim that holds the split axis of src, or -1
// all other dims of src and view must stay inside one slab of that axis
static int msplit_view_slab_dim(const struct ggml_tensor * view, const struct ggml_tensor * src, int axis) {
    const size_t slab = src->nb[axis];
    if (msplit_inner_extent(src, axis) >= slab) {
        return -1;
    }
    for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
        if (view->ne[dim] == src->ne[axis] && view->nb[dim] == slab) {
            return msplit_inner_extent(view, dim) < slab ? dim : -1;
        }
    }
    return -1;
}

// memory the planner may know: a tensor of its own, or a view made straight on one (a layer's K or V in the rows that all layers of a card share: one row holds a cell of every layer)
static bool msplit_memory(const struct ggml_tensor * t) {
    return t->buffer != nullptr && (t->flags & GGML_TENSOR_FLAG_INPUT) == 0 &&
           (t->op == GGML_OP_NONE || (t->op == GGML_OP_VIEW && t->src[0] == t->view_src && t->view_src->op == GGML_OP_NONE));
}

// the planner's view that a view of the graph begins with. Such a view names the shared rows as its view_src, the layer only as a source. Null: no view of the planner's is in between
static const struct ggml_tensor * msplit_base(const msplit_rules & R, const struct ggml_tensor * t) {
    while (t->view_src != nullptr) {
        if (msplit_memory(t) && R.leaf(t, R.ud).axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {
            return t;
        }
        const struct ggml_tensor * of = t->src[t->op == GGML_OP_CPY ? 1 : t->op == GGML_OP_SET_ROWS ? 2 : 0];   // where the operation writes, or what it looks at
        if (of == nullptr || of == t || (of != t->view_src && of->view_src != t->view_src)) {
            break;
        }
        t = of;
    }
    return nullptr;
}

// How a tensor of a graph is cut over the cards: a weight or a KV tensor as the planner ordered, anything else by the rule of its operation and the cuts
// of what it is made of. assume_sync: a sum of the cards' parts counts as made (the same on every card), else as still in parts on each card.
static msplit_state msplit_state_of(msplit_rules & R, const struct ggml_tensor * tensor, bool assume_sync) {
    const size_t n_bufs = R.n;

    auto split_states_equal = [&](const msplit_state & a, const msplit_state & b) -> bool {
        if (a.axis != b.axis) {
            return false;
        }
        if (a.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
            for (size_t j = 0; j < n_bufs; j++) {
                if ((a.ne[j] == 0) != (b.ne[j] == 0)) {
                    return false;
                }
            }
            return true;
        }
        for (size_t j = 0; j < n_bufs; j++) {
            int64_t sum_a = 0;
            for (size_t s = 0; s < a.n_segments; s++) {
                sum_a += a.ne[s*n_bufs + j] * a.nr[s];
            }
            int64_t sum_b = 0;
            for (size_t s = 0; s < b.n_segments; s++) {
                sum_b += b.ne[s*n_bufs + j] * b.nr[s];
            }
            if (sum_a != sum_b) {
                return false;
            }
        }
        return true;
    };

    auto handle_generic = [&](const std::vector<msplit_state> & src_ss, bool scalar_only) -> msplit_state {
        msplit_state ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            // The first valid source sets the split state from the UNKNOWN default:
            if (ret.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {
                ret = src_ss[i];
                continue;
            }
            // If after the first source there is an inconsistency, restore the UNKNOWN default and terminate the loop:
            if (!split_states_equal(src_ss[i], ret)) {
                ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
                break;
            }
        }
        if (scalar_only && ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
            ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        }
        if (ret.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {
            // name the op and its sources' split axes: an arch's own ops need a rule, this says which
            GGML_LOG_ERROR("%s: no split rule for %s '%s':", __func__, ggml_op_desc(tensor), tensor->name);
            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i]) { GGML_LOG_ERROR(" src%zu '%s' axis %d", i, tensor->src[i]->name, (int) src_ss[i].axis); }
            }
            GGML_LOG_ERROR("\n");
        }
        GGML_ASSERT(ret.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
        return ret;
    };

    // Some ops process data on a per-row bases:
    auto handle_per_row = [&](const std::vector<msplit_state> & src_ss) -> msplit_state {
        GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0);
        return src_ss[0];
    };

    // Some ops broadcast the src1 data across src0:
    auto handle_bin_bcast = [&](const std::vector<msplit_state> & src_ss) -> msplit_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS &&
                tensor->src[1]->ne[src_ss[0].axis] == 1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        if (src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && (src_ss[0].axis == src_ss[1].axis ||
           (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL)))) {
            return src_ss[0]; // GGML_OP_ADD_ID
        }
        GGML_ASSERT(tensor->src[2] == nullptr || src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_concat = [&](const std::vector<msplit_state> & src_ss) -> msplit_state {
        const msplit_axis concat_axis = msplit_axis(ggml_get_op_params_i32(tensor, 0));
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis >= 0 && src_ss[1].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(concat_axis != src_ss[1].axis);
            return src_ss[1];
        }
        if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(concat_axis != src_ss[0].axis);
            return src_ss[0];
        }
        if (src_ss[0].axis == src_ss[1].axis && src_ss[0].axis != concat_axis) {
            return src_ss[0];
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto handle_mul_mat = [&](const std::vector<msplit_state> & src_ss) -> msplit_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            msplit_state ret = src_ss[0];
            ret.axis = GGML_BACKEND_SPLIT_AXIS_0;
            ret.nr[0] = 1;
            ret.n_segments = 1;
            return ret;
        }
        if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[1];
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
            return {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
        }
        if (src_ss[0].axis == src_ss[1].axis && src_ss[0].axis >= GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
            return src_ss[0];
        }
        // batched matmul with the batches split across devices and a replicated activation
        if (src_ss[0].axis >= GGML_BACKEND_SPLIT_AXIS_2 && src_ss[0].axis < GGML_MAX_DIMS &&
                src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        GGML_ABORT("unsupported mul_mat split states: node=%s src0=%s axis=%d src1=%s axis=%d",
            tensor->name, tensor->src[0]->name, (int) src_ss[0].axis, tensor->src[1]->name, (int) src_ss[1].axis);
        //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    };

    auto handle_reshape = [&](const std::vector<msplit_state> & src_ss) -> msplit_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1:
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3: {
                int64_t base_ne_in = 1;
                for (int dim = 0; dim <= src_ss[0].axis; dim++) {
                    base_ne_in *= tensor->src[0]->ne[dim];
                }
                if (src_ss[0].n_segments == 1) {
                    base_ne_in /= src_ss[0].nr[0];
                    if (src_ss[0].axis == ggml_n_dims(tensor->src[0]) - 1 && src_ss[0].nr[0] == 1) {
                        return {msplit_axis(ggml_n_dims(tensor) - 1), {0}, {1}, 1};
                    }
                    if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && tensor->ne[0] == tensor->src[0]->ne[0] &&
                            tensor->ne[1] == 1 && src_ss[0].nr[0] == 1) {
                        bool complete_rows = true;
                        for (size_t j = 0; j < n_bufs; j++) {
                            const int64_t ne = src_ss[0].ne[j];
                            complete_rows = complete_rows && (ne == 0 || ne == tensor->src[0]->ne[0]);
                        }
                        if (complete_rows) {
                            // Move a complete dim-0 split to the following singleton dimension.
                            return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
                        }
                    }
                }
                // Reshape outputs use one segment; split-state propagation merges source segments.
                int64_t base_ne_out = 1;
                for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                    base_ne_out *= tensor->ne[dim];
                    if (base_ne_out % base_ne_in == 0) {
                        return {msplit_axis(dim), {0}, {uint32_t(base_ne_out/base_ne_in)}, 1};
                    }
                    if (base_ne_out > base_ne_in) {
                        GGML_ASSERT(src_ss[0].n_segments == 1);
                        GGML_ASSERT(src_ss[0].nr[0]      == 1);
                        return {msplit_axis(dim), {0}, {1}, 1};
                    }
                }
                GGML_ABORT("shape mismatch for %s", ggml_op_name(tensor->op));
            }
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_cpy = [&](const std::vector<msplit_state> & src_ss) -> msplit_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            return handle_reshape(src_ss);
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_view = [&](const std::vector<msplit_state> & src_ss) -> msplit_state {
        const int axis = src_ss[0].axis;
        {
            // Keep the split axis when strides match; reshape is ambiguous across singleton dimensions.
            bool all_strides_the_same = true;
            for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                if (tensor->ne[dim] == 1 && tensor->src[0]->ne[dim] == 1) {
                    continue;
                }
                if (tensor->nb[dim] != tensor->src[0]->nb[dim]) {
                    all_strides_the_same = false;
                    break;
                }
            }
            if (all_strides_the_same) {
                return src_ss[0];
            }
        }
        if (ggml_is_contiguous(tensor) && ggml_is_contiguous(tensor->src[0])) {
            return handle_reshape(src_ss);
        }
        if (!ggml_is_permuted(tensor) && !ggml_is_permuted(tensor->src[0]) && axis >= 0 && axis < GGML_MAX_DIMS-1) {
            for (int dim = 0; dim < GGML_MAX_DIMS-1; dim++) {
                if (tensor->nb[dim+1] == tensor->src[0]->nb[axis+1]) {
                    return {msplit_axis(dim), {0}, {1}, 1};
                }
            }
            GGML_ABORT("fatal error");
        }
        // permuted view: split the view dim that spans the src split axis, other dims must be inside one element of it or outside the span
        if (ggml_is_permuted(tensor) && !ggml_is_permuted(tensor->src[0]) && axis >= 0 && axis < GGML_MAX_DIMS-1) {
            const size_t nb_axis = tensor->src[0]->nb[axis];
            const size_t nb_next = tensor->src[0]->nb[axis+1];
            for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                if (tensor->ne[dim] == 1 || tensor->nb[dim] < nb_axis || tensor->nb[dim]*tensor->ne[dim] != nb_next) {
                    continue;
                }
                bool others_ok = true;
                for (int i = 0; i < GGML_MAX_DIMS; i++) {
                    if (i == dim || tensor->ne[i] == 1) {
                        continue;
                    }
                    others_ok = others_ok && (tensor->nb[i]*tensor->ne[i] <= tensor->nb[dim] || tensor->nb[i] % nb_next == 0);
                }
                if (others_ok) {
                    return {msplit_axis(dim), {0}, {1}, 1};
                }
            }
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
            return src_ss[0];
        }
        // a view that only regroups dims inside one slab of the split axis keeps the split,
        // the per-device strides are only rescaled above nb[axis] (e.g. the KV streams of a permuted q)
        if (axis >= 0 && axis < GGML_MAX_DIMS && tensor->view_offs == tensor->src[0]->view_offs) {
            const int dim = msplit_view_slab_dim(tensor, tensor->src[0], axis);
            if (dim >= 0) {
                msplit_state ret = src_ss[0];
                ret.axis = msplit_axis(dim);
                return ret;
            }
        }
        GGML_ABORT("view of permuted tensor not implemented");
        //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    };

    auto handle_permute = [&](const std::vector<msplit_state> & src_ss) -> msplit_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1:
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3: {
                GGML_ASSERT(src_ss[0].n_segments == 1 || src_ss[0].nr[0] == 1);
                return {msplit_axis(tensor->op_params[src_ss[0].axis]), {0}, {src_ss[0].nr[0]}, 1};
            }
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_transpose = [&](const std::vector<msplit_state> & src_ss) -> msplit_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1: {
                GGML_ASSERT(src_ss[0].n_segments == 1 || src_ss[0].nr[0] == 1);
                return {msplit_axis(int(src_ss[0].axis) ^ 1), {0}, {src_ss[0].nr[0]}, 1};
            }
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3:
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_get_rows = [&](const std::vector<msplit_state> & src_ss) -> msplit_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto handle_set_rows = [&](const std::vector<msplit_state> & src_ss) -> msplit_state {
        GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        GGML_ASSERT(split_states_equal(src_ss[0], src_ss[2]));
        return src_ss[0];
    };

    auto handle_rope = [&](const std::vector<msplit_state> & src_ss) -> msplit_state {
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        return src_ss[0];
    };

    auto handle_pad = [&](const std::vector<msplit_state> & src_ss) -> msplit_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(tensor->op_params[2*src_ss[0].axis + 0] == 0);
            GGML_ASSERT(tensor->op_params[2*src_ss[0].axis + 1] == 0);
        }
        return src_ss[0];
    };

    auto handle_flash_attn_ext = [&](const std::vector<msplit_state> & src_ss) -> msplit_state {
        GGML_ASSERT(tensor->src[3] == nullptr || src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        // every device reads its K/V heads through the full row lists
        GGML_ASSERT(tensor->src[5] == nullptr || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }

        GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2);
        const bool kv_split = src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_2;
        const bool kv_mirrored = src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED;
        GGML_ASSERT(kv_split || kv_mirrored);
        GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_0);
        return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
    };

    auto handle_lightning_indexer = [&](
            const std::vector<msplit_state> & src_ss) -> msplit_state {
        for (size_t i = 0; i < (tensor->src[4] ? 5u : 4u); i++) {
            GGML_ASSERT(src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
    };

    auto handle_ssm_conv = [&](const std::vector<msplit_state> & src_ss) -> msplit_state {
        if (src_ss[0].axis == src_ss[1].axis) {
            if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0) {
                return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
            }
            if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1) {
                return {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
            }
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_gated_delta_net = [&](const std::vector<msplit_state> & src_ss) -> msplit_state {
        // replay (src 6..9): the pending k, v and gates/betas are split by heads like k, v and g, n_rep is per seq
        const bool replay = tensor->src[6] != nullptr;
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            for (int i = 6; replay && i < 10; i++) {
                GGML_ASSERT(src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            return src_ss[0];
        }
        if (replay) {
            GGML_ASSERT(src_ss[6].axis == GGML_BACKEND_SPLIT_AXIS_1);
            GGML_ASSERT(src_ss[7].axis == GGML_BACKEND_SPLIT_AXIS_1);
            GGML_ASSERT(src_ss[8].axis == GGML_BACKEND_SPLIT_AXIS_1);
            GGML_ASSERT(src_ss[9].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_1);
        // state shape is [S_v, S_v, H_v, n_seqs] (s0 only); the heads dim is its own axis 2,
        // so a head-aligned split on the input cache lands on axis 2 here.
        GGML_ASSERT(src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_2 || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_1 || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_0);
        return {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
    };

    auto calculate_split_state = [&]() -> msplit_state {
        if (ggml_nelements(tensor) == 0) {
            return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        }
        if (R.host.count(tensor) != 0) {   // made on the host and sent to every card
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
        msplit_state ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        if (msplit_memory(tensor)) {
            ret = R.leaf(tensor, R.ud);
            if (ret.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN && tensor->view_src == nullptr) {   // the planner does not cut it
                return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
            }
        }
        if (ret.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {
            if (ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
                const int64_t granularity = ret.axis == GGML_BACKEND_SPLIT_AXIS_0 ? ggml_blck_size(tensor->type) : 1;
                int64_t ne_sum = 0;
                int64_t ne_dev[GGML_BACKEND_META_MAX_DEVICES] = {0};
                for (size_t s = 0; s < ret.n_segments; s++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        GGML_ASSERT(ret.ne[s*n_bufs + j] % granularity == 0);
                        const int64_t ne_sj = ret.ne[s*n_bufs + j] * ret.nr[s];
                        ne_sum += ne_sj;
                        ne_dev[j] += ne_sj;
                    }
                }
                GGML_ASSERT(ne_sum == tensor->ne[ret.axis]);
                // override split state with NONE if all data is on the same device:
                if (n_bufs > 1) {
                    size_t n_active_devs = 0;
                    size_t j_single = 0;
                    for (size_t j = 0; j < n_bufs; j++) {
                        if (ne_dev[j] > 0) {
                            n_active_devs++;
                            j_single = j;
                        }
                    }
                    if (n_active_devs == 1) {
                        ret.axis = GGML_BACKEND_SPLIT_AXIS_NONE;
                        memset(ret.ne, 0, sizeof(ret.ne));
                        ret.ne[j_single] = 1;
                        ret.nr[0] = 1;
                        ret.n_segments = 1;
                    }
                }
            } else if (ret.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || ret.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL || ret.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                GGML_ASSERT(ret.n_segments == 1);
                GGML_ASSERT(ret.nr[0] == 1);
            }
            return ret;
        }

        std::vector<msplit_state> src_ss(GGML_MAX_SRC, {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1});
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            src_ss[i] = msplit_state_of(R, tensor->src[i], /*assume_sync =*/ true);
            GGML_ASSERT(src_ss[i].axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
        }

        bool has_none_axis = false;
        bool all_axes_none_or_mirrored = true;
        msplit_state single_dev_ss = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            if (src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                if (!has_none_axis) {
                    single_dev_ss = src_ss[i];
                    has_none_axis = true;
                } else if (!split_states_equal(src_ss[i], single_dev_ss)) {
                    all_axes_none_or_mirrored = false;
                    break;
                }
            } else if (src_ss[i].axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                all_axes_none_or_mirrored = false;
                break;
            }
        }
        if (has_none_axis) {
            // if at least one NONE, then all other sources must be NONE with same dev or MIRRORED:
            GGML_ASSERT(all_axes_none_or_mirrored);
            if (tensor->op == GGML_OP_MUL_MAT || tensor->op == GGML_OP_MUL_MAT_ID) {
                // the synchronization pattern is to sync and restore MIRRORED after 2 matrix multiplications,
                //   therefore if src1 is already NONE, then we should transition back to PARTIAL/MIRRORED
                // a product per head (keys with queries, values with their weights) is no end of such a pair: it stays on its card
                // a product per expert neither: the experts' chain stays on its card up to the layer's result (msplit_hand_source says where it ends)
                if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_NONE && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_NONE &&
                        tensor->op == GGML_OP_MUL_MAT && tensor->src[0]->ne[2] == 1) {
                    return {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
                }
            } else if (tensor->op == GGML_OP_CPY) {
                GGML_ASSERT(tensor->src[1] == tensor || src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_NONE);   // a cast names itself as its target
            } else if (tensor->op == GGML_OP_SET_ROWS) {
                GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_NONE);
            } else if (tensor->op == GGML_OP_SET || tensor->op == GGML_OP_ACC) {
                GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_NONE);
            }
            if (R.handed.count(tensor) != 0) {
                return {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
            }
            return single_dev_ss;
        }

        msplit_state split_state;
        switch (tensor->op) {
            case GGML_OP_NONE: {
                if (tensor->view_src != nullptr) {
                    // full-tensor view created with ggml_view_tensor, transparent for the split state
                    split_state = msplit_state_of(R, tensor->view_src, assume_sync);
                } else {
                    split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
                }
            } break;
            case GGML_OP_DUP: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ADD:
            case GGML_OP_ADD_ID: {
                split_state = handle_bin_bcast(src_ss);
            } break;
            case GGML_OP_ACC: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SUB:
            case GGML_OP_MUL:
            case GGML_OP_DIV: {
                split_state = handle_bin_bcast(src_ss);
            } break;
            case GGML_OP_SQR:
            case GGML_OP_SQRT:
            case GGML_OP_LOG:
            case GGML_OP_SIN:
            case GGML_OP_COS: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_SUM: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SUM_ROWS:
            case GGML_OP_CUMSUM:
            case GGML_OP_MEAN:
            case GGML_OP_ARGMAX:
            case GGML_OP_COUNT_EQUAL: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_REPEAT:
            case GGML_OP_REPEAT_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_CONCAT: {
                split_state = handle_concat(src_ss);
            } break;
            case GGML_OP_SILU_BACK:
            case GGML_OP_SIGMOID_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_NORM:
            case GGML_OP_RMS_NORM:
            case GGML_OP_RMS_NORM_BACK:
            case GGML_OP_GROUP_NORM:
            case GGML_OP_L2_NORM: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_MUL_MAT:
            case GGML_OP_MUL_MAT_ID: {
                split_state = handle_mul_mat(src_ss);
            } break;
            case GGML_OP_OUT_PROD: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SCALE: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_SET: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_CPY: {
                split_state = handle_cpy(src_ss);
            } break;
            case GGML_OP_CONT:
            case GGML_OP_RESHAPE: {
                split_state = handle_reshape(src_ss);
            } break;
            case GGML_OP_VIEW: {
                split_state = handle_view(src_ss);
            } break;
            case GGML_OP_PERMUTE: {
                split_state = handle_permute(src_ss);
            } break;
            case GGML_OP_TRANSPOSE: {
                split_state = handle_transpose(src_ss);
            } break;
            case GGML_OP_GET_ROWS: {
                split_state = handle_get_rows(src_ss);
            } break;
            case GGML_OP_GET_ROWS_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SET_ROWS: {
                if (!split_states_equal(src_ss[0], src_ss[2])) {
                    GGML_LOG_ERROR("matrix split: the rows %s (axis %d: %lld %lld) and their place %s (axis %d: %lld %lld) are not cut the same way\n",
                            tensor->src[0]->name, (int) src_ss[0].axis, (long long) src_ss[0].ne[0], (long long) src_ss[0].ne[1],
                            tensor->src[2]->name, (int) src_ss[2].axis, (long long) src_ss[2].ne[0], (long long) src_ss[2].ne[1]);
                }
                split_state = handle_set_rows(src_ss);
            } break;
            case GGML_OP_DIAG: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SOFT_MAX:
            case GGML_OP_SOFT_MAX_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_ROPE: {
                split_state = handle_rope(src_ss);
            } break;
            case GGML_OP_ROPE_BACK: {
                split_state = handle_rope(src_ss);
            } break;
            case GGML_OP_CLAMP: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_CONV_TRANSPOSE_1D:
            case GGML_OP_IM2COL:
            case GGML_OP_IM2COL_BACK:
            case GGML_OP_IM2COL_3D:
            case GGML_OP_CONV_2D:
            case GGML_OP_CONV_3D:
            case GGML_OP_CONV_2D_DW:
            case GGML_OP_CONV_TRANSPOSE_2D:
            case GGML_OP_POOL_1D:
            case GGML_OP_POOL_2D:
            case GGML_OP_POOL_2D_BACK:
            case GGML_OP_UPSCALE: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_PAD: {
                split_state = handle_pad(src_ss);
            } break;
            case GGML_OP_PAD_REFLECT_1D:
            case GGML_OP_ROLL: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ARANGE: {
                // no sources, every device computes the full range
                split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
            } break;
            case GGML_OP_TIMESTEP_EMBEDDING: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ARGSORT:
            case GGML_OP_TOP_K: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_LEAKY_RELU: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_TRI: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_FILL: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_FLASH_ATTN_EXT: {
                split_state = handle_flash_attn_ext(src_ss);
            } break;
            case GGML_OP_FLASH_ATTN_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SSM_CONV: {
                split_state = handle_ssm_conv(src_ss);
            } break;
            case GGML_OP_SSM_SCAN:
            case GGML_OP_WIN_PART:
            case GGML_OP_WIN_UNPART:
            case GGML_OP_GET_REL_POS:
            case GGML_OP_ADD_REL_POS:
            case GGML_OP_RWKV_WKV6:
            case GGML_OP_GATED_LINEAR_ATTN:
            case GGML_OP_RWKV_WKV7:
            case GGML_OP_SOLVE_TRI: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_GATED_DELTA_NET: {
                split_state = handle_gated_delta_net(src_ss);
            } break;
            case GGML_OP_LIGHTNING_INDEXER: {
                split_state = handle_lightning_indexer(src_ss);
            } break;
            case GGML_OP_DSV4_HC_COMB:
            case GGML_OP_DSV4_HC_PRE:
            case GGML_OP_DSV4_HC_POST:
            case GGML_OP_TOP_K_MASK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_UNARY: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_MAP_CUSTOM1:
            case GGML_OP_MAP_CUSTOM2:
            case GGML_OP_MAP_CUSTOM3:
            case GGML_OP_CUSTOM: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_CROSS_ENTROPY_LOSS:
            case GGML_OP_CROSS_ENTROPY_LOSS_BACK: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_OPT_STEP_ADAMW:
            case GGML_OP_OPT_STEP_SGD:
            case GGML_OP_REL_BIAS_MASK:   // fork (Inkling 2): the mask follows its sources (mirrored with the attention, split with the heads)
            case GGML_OP_GLU: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            default: {
                GGML_ABORT("ggml op not implemented: %s", ggml_op_name(tensor->op));
                split_state = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            } break;
        }
        if (split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS) {
            bool first_src_split_by_axis = true;

            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || src_ss[i].axis < 0 || src_ss[i].axis >= GGML_MAX_DIMS) {
                    continue;
                }
                if (first_src_split_by_axis) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        // Take over ratio from src:
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            split_state.ne[s*n_bufs + j] = 0;
                        }
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            split_state.ne[j] += src_ss[i].ne[s*n_bufs + j] * src_ss[i].nr[s];
                        }
                        split_state.ne[j] *= tensor->ne[split_state.axis];
                        if (split_state.ne[j] != 0 || tensor->src[i]->ne[src_ss[i].axis] != 0) {
                            const int64_t div = tensor->src[i]->ne[src_ss[i].axis] * split_state.nr[0];
                            GGML_ASSERT(split_state.ne[j] % div == 0);
                            split_state.ne[j] /= div;
                        }
                    }
                } else {
                    GGML_ASSERT(split_state.n_segments == 1);
                    for (size_t j = 0; j < n_bufs; j++) {
                        // Assert that ratio is consistent:
                        int64_t sum = 0;
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            sum += src_ss[i].ne[s*n_bufs + j] * src_ss[i].nr[s];
                        }
                        GGML_ASSERT(split_state.ne[j]*split_state.nr[0] * tensor->src[i]->ne[src_ss[i].axis]
                                                                 == sum * tensor->ne[split_state.axis]);
                    }
                }
                first_src_split_by_axis = false;
            }
            GGML_ASSERT(!first_src_split_by_axis);
        }
        return split_state;
    };

    const std::pair<const ggml_tensor *, bool> key = std::make_pair(tensor, assume_sync);
    auto it = R.cache.find(key);
    if (it == R.cache.end()) {
        it = R.cache.emplace(key, calculate_split_state()).first;
    }
    msplit_state ret = it->second;
#ifndef NDEBUG
    if (ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
        int64_t ne_ret = 0;
        for (size_t s = 0; s < ret.n_segments; s++) {
            for (size_t j = 0; j < n_bufs; j++) {
                ne_ret += ret.ne[s*n_bufs + j] * ret.nr[s];
            }
        }
        assert(ne_ret == tensor->ne[int(ret.axis)]);
    }
#endif // NDEBUG
    return ret;
}

// The source of a node that lies whole on one card and that every card must get, or null. A node made of such a source and of nothing else but sources
// that every card holds stays whole on that card (an expert layer: the slot table, the products per expert, what is made of them). The value must go to
// every card where it is read together with a source that is cut or in parts, or one that lies whole on another card, and where it is added to a value
// the cards computed (the experts' result meets the hidden state).
static const ggml_tensor * msplit_hand_source(msplit_rules & R, const ggml_tensor * node) {
    const ggml_tensor * lone   = nullptr;
    msplit_state        lone_st = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    bool                wanted = false;
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        const ggml_tensor * s = node->src[i];
        if (s == nullptr || s == node) {
            continue;
        }
        const msplit_state st = msplit_state_of(R, s, /*assume_sync =*/ true);
        if (st.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
            if (lone == nullptr) {
                lone    = s;
                lone_st = st;
            } else {
                for (size_t j = 0; j < R.n; j++) {
                    wanted = wanted || (st.ne[j] == 0) != (lone_st.ne[j] == 0);
                }
            }
        } else if (st.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            wanted = wanted || ((node->op == GGML_OP_ADD || node->op == GGML_OP_SUB) && s->op != GGML_OP_NONE);
        } else {
            wanted = wanted || ggml_nelements(s) != 0;
        }
    }
    return wanted ? lone : nullptr;
}

// ---- the cut of a graph, its run and the sums ----

struct ggml_msplit {
    size_t                      n = 0;
    std::vector<ggml_backend_t> cards;
    ggml_backend_t              host = nullptr;
    msplit_rules                R;
    ggml_msplit_part_t          part = nullptr;

    // the sum the cards' own backend offers for them (CUDA: two cards meet in mapped pinned memory, inside the kernel); none: msplit_sum
    void *                               comm_ctx  = nullptr;
    ggml_backend_comm_allreduce_tensor_t comm_sum  = nullptr;
    ggml_backend_comm_free_t             comm_free = nullptr;
    // every piece of every card and the sums between them in one call, for a cut that runs again (CUDA: recorded once, replayed); false: nothing ran
    bool (*comm_all)(void * comm_ctx, ggml_cgraph ** graphs, size_t n_pieces, uint64_t uid) = nullptr;
    // the same with what this split sends from host memory between the pieces (msplit_sends)
    bool (*comm_all_sends)(void * comm_ctx, ggml_cgraph ** graphs, size_t n_pieces, uint64_t uid, void (*between)(void * ud, size_t i, int step), void * ud) = nullptr;
    std::vector<ggml_cgraph *> flat;         // card j's piece p at [j * n_pieces + p]; empty: a card has a piece without a node, piece by piece
    uint64_t                   uid = 0;      // of the cut
    bool                       ran = false;  // the cut ran once, piece by piece

    // of the graph cut last
    ggml_cgraph *                                             gf = nullptr;
    std::vector<ggml_context_ptr>                             tctx;       // per card: its tensors
    size_t                                                    tctx_cap = 0;
    ggml_context_ptr                                          gctx;       // the cards' graphs and what the sums need
    std::vector<std::map<const ggml_tensor *, ggml_tensor *>> of;         // per card: a tensor of gf, its tensor on the card
    std::vector<std::vector<ggml_tensor *>>                   leafs;      // per card: its tensors that no node of its graph makes
    std::vector<ggml_gallocr_ptr>                             ga;         // per card: the memory of its nodes
    std::vector<ggml_cgraph *>                                full;       // per card: all its nodes
    struct place_t { ggml_backend_buffer_t buf = nullptr; size_t off = 0, cap = 0; };
    std::vector<place_t>                                      place;      // per card: where the caller wants them (no buffer: ga takes memory of its own)
    std::vector<std::vector<ggml_cgraph *>>                   piece;      // per card, per piece
    std::vector<std::vector<char>>                            bell;       // per card, per piece: it rings for the host (an expert layer whose experts stream)
    std::vector<int>                                          last;       // per sum: the node of gf whose parts are summed; a piece ends there
    std::vector<const ggml_tensor *>                          up;         // sent from the host to every card at each run
    struct late_t { const ggml_tensor * whole; ggml_tensor * part; msplit_state st; };
    bool                                                      late_on = false;    // ggml_msplit_late
    std::vector<std::vector<late_t>>                          late;       // per card: its parts of weights that wait in host memory
    std::vector<std::vector<std::vector<size_t>>>             late_at;    // per card, per piece: the ones it is the first to read
    bool                                                      ahead_on = true;    // ggml_msplit_late_ahead
    int                                                       short_card = -1;    // ggml_msplit_short
    bool                                                      ahead = false;      // of the graph cut last: they are sent while the piece before computes
    struct side_t { ggml_backend_ptr queue; ggml_backend_event_ptr room, sent; }; // room: the piece before last has ended, its memory can be written
    std::vector<side_t>                                       side;               // per card: what sends them
    std::vector<const ggml_tensor *>                          out;        // gathered to the host at the end of a run
    ggml_cgraph *                                             hgraph = nullptr;   // what the host makes
    ggml_cgraph *                                             after = nullptr;    // what the host makes of the results, once the cards have ended
    ggml_backend_buffer_ptr                                   hbuf;       // host memory: inputs, the host's nodes, the results
    // msplit_sum
    size_t                                                    n_steps = 0, tmp_size = 0;
    std::vector<std::vector<ggml_backend_buffer_ptr>>         tmp;        // per card, per step of a sum: where another card's part lands
    std::vector<ggml_tensor *>                                aux_t;
    std::vector<ggml_cgraph *>                                aux_g;
    size_t                                                    i_aux_t = 0, i_aux_g = 0;
};

// the shape of card j's part of a tensor cut as st says
static void msplit_shape(const ggml_tensor * tensor, const msplit_state & st, size_t n, size_t j, int64_t * ne, size_t * nb) {
    for (int k = 0; k < GGML_MAX_DIMS; k++) {
        ne[k] = tensor->ne[k];
        nb[k] = tensor->nb[k];
    }
    const int d = st.axis;
    if (d >= 0 && d < GGML_MAX_DIMS) {
        ne[d] = 0;
        for (size_t s = 0; s < st.n_segments; s++) {
            ne[d] += st.ne[s*n + j] * st.nr[s];
        }
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            if (tensor->nb[i] > tensor->nb[d]) {
                nb[i] = tensor->nb[i] * ne[d]/tensor->ne[d];
            }
        }
    } else if (d == GGML_BACKEND_SPLIT_AXIS_NONE && st.ne[j] == 0) {
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            ne[i] = 0;
            nb[i] = 0;
        }
    }
}

struct ggml_tensor * ggml_msplit_part_shape(struct ggml_context * ctx, const struct ggml_tensor * t, const ggml_msplit_state * st, size_t n_cards, size_t j) {
    int64_t ne[GGML_MAX_DIMS];
    size_t  nb[GGML_MAX_DIMS];
    msplit_shape(t, *st, n_cards, j, ne, nb);
    ggml_tensor * p = ggml_new_tensor(ctx, t->type, GGML_MAX_DIMS, ne);
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        p->nb[i] = nb[i];
    }
    ggml_set_name(p, t->name);
    return p;
}

// the tensor of card j that stands for a tensor of the graph: a weight's or a KV tensor's part, an input's copy, or a node of the card's own graph
static ggml_tensor * msplit_card_tensor(ggml_msplit & m, const ggml_tensor * tensor, size_t j) {
    auto & of = m.of[j];
    const auto found = of.find(tensor);
    if (found != of.end()) {
        return found->second;
    }
    // The planner's memory is a leaf wherever it lies: a tensor of its own, or a layer's view of the rows the pool's layers share (it is its own base). As a view it was none, and where its card's
    // part was "nothing, it lies whole on another card" it was asked for as its own base without end (the sparse index's keys of Qwen4 35B)
    const ggml_tensor * base = msplit_base(m.R, tensor);
    const bool leaf      = base == tensor || (tensor->op == GGML_OP_NONE && tensor->view_src == nullptr);
    const bool host_made = m.R.host.count(tensor) != 0;
    if (leaf) { base = nullptr; }
    if (msplit_memory(tensor) && m.part != nullptr) {
        if (ggml_tensor * p = m.part(tensor, j, m.R.ud)) {
            if (p->buffer == nullptr && p->data == nullptr && ggml_nbytes(p) == 0) {   // nothing of it on this card and no memory: this cut would give it an address inside its own
                // memory, and the planner's part outlives the cut. A tensor of the cut's own in its place
                ggml_tensor * own = ggml_dup_tensor(m.tctx[j].get(), p);
                std::copy(p->nb, p->nb + GGML_MAX_DIMS, own->nb);
                ggml_set_name(own, p->name);
                p = own;
            }
            of[tensor] = p;
            m.leafs[j].push_back(p);
            return p;
        }
    }

    const msplit_state st = msplit_state_of(m.R, tensor, /*assume_sync =*/ true);
    GGML_ASSERT(ggml_nelements(tensor) == 0 || st.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
    GGML_ASSERT(st.n_segments <= 16);
    const int d = st.axis;
    int64_t ne[GGML_MAX_DIMS];
    size_t  nb[GGML_MAX_DIMS];
    msplit_shape(tensor, st, m.n, j, ne, nb);

    // a view of rows that a card's layers share: the card's part has its own distance from row to row (its rows hold other layers), so the view's rows are counted in the
    // planner's tensor and laid out again in the part. Inside a row nothing moves
    ggml_tensor *       basej = base != nullptr ? msplit_card_tensor(m, base, j) : nullptr;
    size_t              base_offs = 0;
    if (base != nullptr && ggml_nelements(basej) != 0 && std::all_of(ne, ne + GGML_MAX_DIMS, [](int64_t e) { return e != 0; })) {
        const size_t row = base->nb[1], row_j = basej->nb[1], from = tensor->view_offs - base->view_offs;
        GGML_ASSERT(from % row == 0 || d == GGML_BACKEND_SPLIT_AXIS_NONE);   // a view that begins inside a cut row: no card's columns are known to begin there
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            GGML_ASSERT(tensor->nb[i] < row || tensor->nb[i] % row == 0);
            nb[i] = tensor->nb[i] < row ? tensor->nb[i] : tensor->nb[i] / row * row_j;
        }
        base_offs = from / row * row_j + from % row;
    }

    // a part may lie in rows of the whole tensor's length, the other cards' columns between its own (a KV whose halves changed place): its views keep the whole tensor's
    // strides and offsets
    bool gaps = false;
    if (base == nullptr && !leaf && tensor->view_src != nullptr && d >= 0 && d < GGML_MAX_DIMS) {
        const ggml_tensor * src = tensor->view_src;
        const ggml_tensor * p   = msplit_card_tensor(m, src, j);
        for (int i = 0; i + 1 < GGML_MAX_DIMS; i++) {
            gaps = gaps || (p->ne[i] != src->ne[i] && p->nb[i + 1] == src->nb[i + 1]);
        }
        if (gaps) {
            std::copy(tensor->nb, tensor->nb + GGML_MAX_DIMS, nb);
        }
    }

    ggml_tensor * t = ggml_new_tensor(m.tctx[j].get(), tensor->type, GGML_MAX_DIMS, ne);
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        t->nb[i] = nb[i];
    }
    t->flags = tensor->flags;
    memcpy(t->op_params, tensor->op_params, sizeof(tensor->op_params));
    ggml_set_name(t, tensor->name);
    of[tensor] = t;

    if (leaf && d == GGML_BACKEND_SPLIT_AXIS_NONE && st.ne[j] == 0) {   // whole on another card: nothing of it here, and no part is asked of the planner
        t->op     = GGML_OP_NONE;
        t->flags &= ~(GGML_TENSOR_FLAG_COMPUTE | GGML_TENSOR_FLAG_OUTPUT);
        return t;
    }
    if (leaf && m.late_on && tensor->buffer != nullptr && ggml_backend_buffer_get_usage(tensor->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
            ggml_backend_buffer_is_host(tensor->buffer)) {   // no input: its place is a node's, from the piece that reads it first to its last reader
        t->op     = GGML_OP_NONE;
        t->flags &= ~(GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_PARAM | GGML_TENSOR_FLAG_COMPUTE | GGML_TENSOR_FLAG_OUTPUT);
        m.late[j].push_back({tensor, t, st});
        return t;
    }
    if (leaf || host_made) {   // its values come from the host at each run
        if (d != GGML_BACKEND_SPLIT_AXIS_MIRRORED && ggml_nelements(tensor) != 0) {   // a tensor without elements has no state: an input of no rows
            GGML_ABORT("matrix split: '%s' is cut over the cards but no card holds a part of it", tensor->name);
        }
        if (leaf && tensor->buffer != nullptr && !ggml_backend_buffer_is_host(tensor->buffer)) {
            GGML_ABORT("matrix split: '%s' lies on a card and the planner gave no part of it", tensor->name);
        }
        t->op    = GGML_OP_NONE;
        t->flags = (t->flags | GGML_TENSOR_FLAG_INPUT) & ~(GGML_TENSOR_FLAG_COMPUTE | GGML_TENSOR_FLAG_OUTPUT);
        m.leafs[j].push_back(t);
        if (j == 0) {
            m.up.push_back(tensor);
        }
        return t;
    }

    t->op = tensor->op;
    if (base != nullptr) {
        t->view_src  = basej;
        t->view_offs = base_offs;
    } else if (tensor->view_src != nullptr) {
        t->view_src  = msplit_card_tensor(m, tensor->view_src, j);
        t->view_offs = tensor->view_offs;
        if (t->view_offs > 0 && d >= 0 && d < GGML_MAX_DIMS && !gaps) {
            GGML_ASSERT(tensor->ne[d] != 0);
            const int d_src = msplit_state_of(m.R, tensor->view_src, /*assume_sync =*/ true).axis;
            GGML_ASSERT(d_src >= 0 && d_src < GGML_MAX_DIMS);

            // The offset can be internal to the data split, in those cases the view offset should not be scaled.
            // If however, the offset is larger than the data split then it needs to be scaled proportionally.
            // An offset shorter than one step along the cut axis is inside a step (the second part of a head, rotated by another position: the video network of Wan).
            bool split_internal_offset = t->view_offs <= tensor->view_src->nb[d_src] || t->view_offs < tensor->nb[d];
            for (int i = 0; i < GGML_MAX_DIMS; i++) {
                const size_t dim_size = tensor->ne[i] * tensor->nb[i];
                if (tensor->view_offs <= dim_size && dim_size < tensor->nb[d]) {
                    split_internal_offset = true;
                    break;
                }
            }
            if (!split_internal_offset) {
                t->view_offs = t->view_offs * ne[d]/tensor->ne[d];
            }
        }
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i] != nullptr) {
            t->src[i] = tensor->src[i] == tensor ? t : msplit_card_tensor(m, tensor->src[i], j);
        }
    }

    // nothing to compute where the card holds nothing of the tensor, or nothing of one it is made of
    const int32_t flags_whole = t->flags;
    if (st.axis == GGML_BACKEND_SPLIT_AXIS_NONE && st.ne[j] == 0) {
        t->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i] == nullptr) {
            continue;
        }
        const msplit_state ss = msplit_state_of(m.R, tensor->src[i], /*assume_sync =*/ true);
        if (ss.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
            if (ss.ne[j] == 0) {
                t->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
            }
            continue;
        }
        if (ss.axis < 0 || ss.axis >= GGML_MAX_DIMS) {
            continue;
        }
        int64_t ne_sum = 0;
        for (size_t s = 0; s < ss.n_segments; s++) {
            ne_sum += ss.ne[s*m.n + j] * ss.nr[s];
        }
        if (ne_sum == 0) {
            t->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
        }
    }
    // no operation at all where the result has no elements on this card: a backend picks its kernels from the sizes before it looks at the flag
    // (CUDA's attention divided by the 0 KV heads)
    if ((t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 && t->view_src == nullptr && ggml_nelements(t) == 0) {
        t->op = GGML_OP_NONE;
        std::fill(t->src, t->src + GGML_MAX_SRC, nullptr);
    }
    // a value another card makes whole and hands to all: zeros here, written as a step of this card, so that the sum can be made as late as that of any
    // other parts (with the shared expert's: one sum behind the feed-forward)
    if (t->flags != flags_whole && m.R.handed.count(tensor) != 0) {
        t->op    = GGML_OP_FILL;
        t->flags = flags_whole;
        std::fill(t->src, t->src + GGML_MAX_SRC, nullptr);
        t->src[0] = t;   // read for its type only
        memset(t->op_params, 0, sizeof(t->op_params));
    }
    return t;
}

struct ggml_msplit * ggml_msplit_new(ggml_backend_t * cards, size_t n_cards, ggml_backend_t host, ggml_msplit_leaf_t leaf, ggml_msplit_part_t part, void * ud) {
    GGML_ASSERT(n_cards >= 1 && n_cards <= GGML_BACKEND_META_MAX_DEVICES && host != nullptr && leaf != nullptr);
    ggml_msplit * m = new ggml_msplit;
    m->n = n_cards;
    m->cards.assign(cards, cards + n_cards);
    m->host    = host;
    m->R.n     = n_cards;
    m->R.leaf  = leaf;
    m->R.ud    = ud;
    m->part    = part;
    m->n_steps = (size_t) std::ceil(std::log2((double) n_cards));
    m->tctx.resize(n_cards);
    m->of.resize(n_cards);
    m->leafs.resize(n_cards);
    m->piece.resize(n_cards);
    m->bell.resize(n_cards);
    m->tmp.resize(n_cards);
    m->full.resize(n_cards);
    m->place.resize(n_cards);
    m->late.resize(n_cards);
    m->late_at.resize(n_cards);
    for (size_t j = 0; j < n_cards; j++) {
        m->ga.emplace_back(ggml_gallocr_new(ggml_backend_get_default_buffer_type(cards[j])));
        m->tmp[j].resize(m->n_steps);
    }
    if (n_cards > 1) {   // the cards' own sum: only where all cards are one backend's and it has one for them
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(cards[0]));
        bool one = reg != nullptr;
        for (size_t j = 1; j < n_cards; j++) {
            one = one && ggml_backend_dev_backend_reg(ggml_backend_get_device(cards[j])) == reg;
        }
        ggml_backend_comm_init_t init = one ? (ggml_backend_comm_init_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_init") : nullptr;
        if (init != nullptr) {
            m->comm_ctx = init(m->cards.data(), n_cards);
        }
        if (m->comm_ctx != nullptr) {
            m->comm_sum  = (ggml_backend_comm_allreduce_tensor_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allreduce_tensor");
            m->comm_free = (ggml_backend_comm_free_t)             ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_free");
            GGML_ASSERT(m->comm_sum != nullptr && m->comm_free != nullptr);
            static const bool one_call = getenv("GGML_MSPLIT_ONE_CALL") == nullptr || atoi(getenv("GGML_MSPLIT_ONE_CALL")) != 0;   // =0: every run piece by piece
            if (one_call) {
                m->comm_all = (decltype(m->comm_all)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_graphs_fork");
                m->comm_all_sends = (decltype(m->comm_all_sends)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_graphs_between_fork");
            }
        }
    }
    return m;
}

void ggml_msplit_free(struct ggml_msplit * m) {
    if (m == nullptr) {
        return;
    }
    if (m->comm_ctx != nullptr) {
        m->comm_free(m->comm_ctx);
    }
    delete m;
}

void ggml_msplit_place(struct ggml_msplit * m, size_t card, ggml_backend_buffer_t buf, size_t off, size_t cap) {
    ggml_msplit::place_t & p = m->place[card];
    if (p.buf != buf || p.off != off || p.cap != cap) {
        p = {buf, off, cap};
        ggml_gallocr_set_external_buffer(m->ga[card].get(), 0, buf, off, cap);
    }
}

void ggml_msplit_late(struct ggml_msplit * m, bool on) { m->late_on = on; }
void ggml_msplit_late_ahead(struct ggml_msplit * m, bool on) { m->ahead_on = on; }
int  ggml_msplit_short(const struct ggml_msplit * m) { return m->short_card; }

// a second queue and two events for every card. A CPU computes at once and needs none: there only the places are those of sending ahead (the unit test)
static bool msplit_side_ready(ggml_msplit & m) {
    if (!m.side.empty()) { return true; }
    std::vector<ggml_msplit::side_t> side(m.n);
    for (size_t j = 0; j < m.n; j++) {
        ggml_backend_dev_t dev = ggml_backend_get_device(m.cards[j]);
        side[j].queue.reset(ggml_backend_dev_init(dev, nullptr));
        if (!side[j].queue) { return false; }
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) { continue; }
        side[j].room.reset(ggml_backend_event_new(dev));
        side[j].sent.reset(ggml_backend_event_new(dev));
        if (!side[j].room || !side[j].sent) { return false; }
    }
    m.side = std::move(side);
    return true;
}

size_t ggml_msplit_late_bytes(const struct ggml_msplit * m, size_t card) {
    size_t sum = 0;
    for (const auto & l : m->late[card]) { sum += ggml_nbytes(l.part); }
    return sum;
}

// a card's part of a weight that waits in host memory goes up, in the order of the card's own work: behind the pieces launched before, ahead of the next one
static void msplit_late_send(ggml_msplit & m, size_t j, const ggml_msplit::late_t & l, ggml_backend_t queue) {
    const ggml_tensor * t = l.whole;
    const char * data = (const char *) t->data;
    const int d = l.st.axis;
    if (ggml_nelements(l.part) == 0) { return; }
    if (d < 0 || d >= GGML_MAX_DIMS) {   // the same on every card
        ggml_backend_tensor_set_async(queue, l.part, data, 0, ggml_nbytes(t));
        return;
    }
    const int64_t blck = d == 0 ? ggml_blck_size(t->type) : 1;
    size_t rows = 1;   // stretches of the cut axis, one behind the other
    for (int i = d + 1; i < GGML_MAX_DIMS; i++) { rows *= t->ne[i]; }
    const size_t row_t = t->nb[d] * (t->ne[d] / blck), row_p = l.part->nb[d] * (l.part->ne[d] / blck);
    size_t from = 0, to = 0;
    for (size_t s = 0; s < l.st.n_segments; s++) {
        for (size_t r = 0; r < l.st.nr[s]; r++) {
            for (size_t c = 0; c < m.n; c++) {
                GGML_ASSERT(l.st.ne[s*m.n + c] % blck == 0);
                const size_t len = l.st.ne[s*m.n + c] / blck * t->nb[d];
                if (c == j && len > 0) {
                    if (rows == 1) { ggml_backend_tensor_set_async   (queue, l.part, data + from, to, len); }
                    else           { ggml_backend_tensor_set_2d_async(queue, l.part, data + from, to, len, rows, row_p, row_t); }
                    to += len;
                }
                from += len;
            }
        }
    }
}

// what goes up from host memory around piece p. step 0: before it, its own parts and the next piece's beside it. 1: the same, the first piece of a recording: what the pieces before
// sent has arrived. 2: behind piece p, the last one of a recording: what was sent for the next piece has to arrive in it
static void msplit_sends(ggml_msplit & m, size_t p, int step) {
    for (size_t j = 0; j < m.n; j++) {
        const bool next = m.ahead && p + 1 < m.late_at[j].size() && !m.late_at[j][p + 1].empty();
        if (step == 2) {
            if (next && m.side[j].sent) { ggml_backend_event_wait(m.cards[j], m.side[j].sent.get()); }
            continue;
        }
        const auto & now = m.late_at[j][p];
        if (p == 0 || !m.ahead) {
            for (const size_t k : now) { msplit_late_send(m, j, m.late[j][k], m.cards[j]); }
        } else if (!now.empty() && m.side[j].sent && step == 0) {
            ggml_backend_event_wait(m.cards[j], m.side[j].sent.get());
        }
        if (next) {
            auto & s = m.side[j];
            if (s.room) {
                ggml_backend_event_record(s.room.get(), m.cards[j]);
                ggml_backend_event_wait(s.queue.get(), s.room.get());
            }
            for (const size_t k : m.late_at[j][p + 1]) { msplit_late_send(m, j, m.late[j][k], s.queue.get()); }
            if (s.sent) { ggml_backend_event_record(s.sent.get(), s.queue.get()); }
        }
    }
}

void ggml_msplit_send_part(struct ggml_msplit * m, size_t card, const struct ggml_tensor * t, struct ggml_tensor * p, const ggml_msplit_state * st) {
    msplit_late_send(*m, card, {t, p, *st}, m->cards[card]);
}

// the places msplit_sum copies the other cards' parts to, behind a card's nodes where the caller placed those
static size_t msplit_tmp_at(const ggml_msplit & m, size_t j, size_t i_step) {
    const size_t align = ggml_backend_get_alignment(m.cards[j]);
    return GGML_PAD(ggml_gallocr_get_graph_peak(m.ga[j].get(), 0), align) + i_step * GGML_PAD(m.tmp_size, align);
}

size_t ggml_msplit_peak(const struct ggml_msplit * m, size_t card) {
    return msplit_tmp_at(*m, card, m->comm_ctx != nullptr || m->last.empty() ? 0 : m->n_steps);
}

size_t ggml_msplit_scratch(const struct ggml_msplit * m, size_t card) {
    const ggml_backend_dev_t dev = ggml_backend_get_device(m->cards[card]);
    const ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    const auto fn = (size_t (*)(int, const ggml_tensor * const *, int)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fork_nodes_scratch_fork");
    int index = 0;
    while (fn && ggml_backend_reg_dev_get(reg, index) != dev) { index++; }
    size_t most = 0;   // of the pieces, each for itself: a kernel's side streams are planned for the graph that runs. All nodes of the card together gave too little
    for (const ggml_cgraph * g : m->piece[card]) {
        if (fn && g->n_nodes > 0) { most = std::max(most, fn(index, g->nodes, g->n_nodes)); }
    }
    return most;
}

int ggml_msplit_n_pieces(const struct ggml_msplit * m) { return m->gf ? (int) m->last.size() + 1 : 0; }
int ggml_msplit_n_sums(const struct ggml_msplit * m)   { return m->gf ? (int) m->last.size() : 0; }
size_t ggml_msplit_sum_bytes(const struct ggml_msplit * m) {
    size_t sum = 0;
    for (int i : m->last) { sum += m->gf ? ggml_nbytes(m->gf->nodes[i]) : 0; }
    return sum;
}

bool ggml_msplit_cut(struct ggml_msplit * mp, struct ggml_cgraph * gf) {
    ggml_msplit & m = *mp;
    GGML_ASSERT(gf->grads == nullptr);
    ggml_cgraph * cgraph     = gf;     // the copied rules below name them so
    const size_t  n_backends = m.n;
    m.gf = nullptr;
    m.R.cache.clear();
    m.R.host.clear();
    m.R.handed.clear();
    m.up.clear();
    for (auto & l : m.late) { l.clear(); }
    m.out.clear();
    m.last.clear();

    // The scheduler's graph_optimize never sees these graphs: the matvecs of one input side by side, so that a card runs them in one launch. Before any index below is taken
    if (ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(m.cards[0]))) {
        if (const auto group = (void (*)(ggml_backend_t, ggml_cgraph *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fork_group_matvecs_fork")) {
            group(m.cards[0], gf);
        }
    }
    // what one kernel for several nodes reads stays until its last node is done: node -> the nodes it keeps. Else the sum of the experts lands on their weights, and runs op by op
    std::map<int, std::vector<int>> keeps;
    size_t n_keeps = 0;
    if (ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(m.cards[0]))) {
        typedef void (*keep_t)(void *, ggml_tensor *, ggml_tensor *);
        if (const auto sums = (void (*)(ggml_cgraph *, keep_t, void *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fork_keep_sums_fork")) {
            std::vector<std::pair<ggml_tensor *, ggml_tensor *>> found;
            sums(gf, [](void * ud, ggml_tensor * t, ggml_tensor * until) { ((decltype(found) *) ud)->push_back({ t, until }); }, &found);
            std::map<const ggml_tensor *, int> at;
            for (int i = 0; i < gf->n_nodes && !found.empty(); i++) { at[gf->nodes[i]] = i; }
            for (const auto & [t, until] : found) { if (at.count(t)) { keeps[at[until]].push_back(at[t]); n_keeps++; } }
        }
    }

    // 1. What the host makes: a node that reads a weight lying in RAM (a token table) or that a card cannot run, and beside it nothing but inputs and other such nodes. Its result
    //    goes to every card. A node that only reads what the host made runs on the cards.
    std::vector<char>          on_host(gf->n_nodes, 0);
    std::vector<ggml_tensor *> host_nodes;
    {
        const auto input = [](const ggml_tensor * t) {
            return t->op == GGML_OP_NONE && t->view_src == nullptr && ((t->flags & GGML_TENSOR_FLAG_INPUT) != 0 || t->buffer == nullptr);
        };
        const auto ram_weight = [&](const ggml_tensor * t) {
            if (t->op != GGML_OP_NONE || t->view_src != nullptr || input(t) || !ggml_backend_buffer_is_host(t->buffer) || (m.part != nullptr && m.part(t, 0, m.R.ud) != nullptr)) {
                return false;
            }
            if (m.late_on) {   // a cut weight is sent to the cards, also where only inputs meet it (EXAONE 4's first layer reads the token rows without a norm before)
                const int axis = m.R.leaf(t, m.R.ud).axis;
                if (axis >= 0 && axis < GGML_MAX_DIMS) { return false; }
            }
            return true;
        };
        for (int i = 0; i < gf->n_nodes; i++) {
            ggml_tensor * node = gf->nodes[i];
            bool any = false, all = true;
            const auto see = [&](const ggml_tensor * s) {
                if (ram_weight(s)) {
                    any = true;
                } else if (!input(s) && m.R.host.count(s) == 0) {
                    all = false;
                }
            };
            for (int s = 0; s < GGML_MAX_SRC; s++) {
                if (node->src[s] != nullptr) {
                    see(node->src[s]);
                }
            }
            if (node->view_src != nullptr) {
                see(node->view_src);
            }
            // rows of a table that comes with each call (read from the file: Qwen4's second token table, IQ4_NL rows of 128) in a type or shape the cards do not look up
            any = any || (all && node->view_src == nullptr && !std::all_of(m.cards.begin(), m.cards.end(), [&](ggml_backend_t b) { return ggml_backend_supports_op(b, node); }));
            if (any && all && msplit_base(m.R, node) != node) {   // a layer's K or V is memory, not a result, wherever its rows lie
                m.R.host.insert(node);
                host_nodes.push_back(node);
                on_host[i] = 1;
            }
        }
    }

    //    And behind the cards: what reads a result that is cut (the sampler's steps over the vocabulary) runs on the host, where the result is whole.
    std::vector<ggml_tensor *> after_nodes;
    {
        std::set<const ggml_tensor *> after;
        const auto cut_result = [&](const ggml_tensor * t) {
            if (t->op == GGML_OP_NONE || (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 || m.R.host.count(t) != 0) {
                return false;
            }
            const int axis = msplit_state_of(m.R, t, /*assume_sync =*/ true).axis;
            return axis >= 0 && axis < GGML_MAX_DIMS;
        };
        for (int i = 0; i < gf->n_nodes; i++) {
            ggml_tensor * node = gf->nodes[i];
            if (on_host[i]) {
                continue;
            }
            std::vector<const ggml_tensor *> from;
            for (int s = 0; s < GGML_MAX_SRC; s++) {
                if (node->src[s] != nullptr && node->src[s] != node) {
                    from.push_back(node->src[s]);
                }
            }
            if (node->view_src != nullptr) {
                from.push_back(node->view_src);
            }
            if (std::none_of(from.begin(), from.end(), [&](const ggml_tensor * t) { return after.count(t) != 0 || cut_result(t); })) {
                if (const ggml_tensor * lone = msplit_hand_source(m.R, node)) {
                    // the memory of a value is its own or that of what it is a view of: that is what the cards sum. Its state changes, and with it the
                    // states of what was made of it up to this node: asked again from there
                    const ggml_tensor * root = lone->view_src != nullptr ? lone->view_src : lone;
                    int at = i;
                    while (at >= 0 && gf->nodes[at] != root) {
                        at--;
                    }
                    if (at < 0 || !m.R.handed.insert(root).second) {
                        GGML_ABORT("matrix split: '%s' reads '%s', which lies whole on one card and cannot be handed to the others", node->name, lone->name);
                    }
                    for (int k = at; k < i; k++) {
                        m.R.cache.erase(std::make_pair((const ggml_tensor *) gf->nodes[k], true));
                        if (after.erase(gf->nodes[k]) != 0) {
                            on_host[k] = 0;
                            after_nodes.erase(std::find(after_nodes.begin(), after_nodes.end(), gf->nodes[k]));
                        }
                    }
                    i = at - 1;
                    continue;
                }
                (void) msplit_state_of(m.R, node, /*assume_sync =*/ true);   // in the graph's order: asked for a late node first, the rules recurse through every node before it
                continue;
            }
            for (const ggml_tensor * t : from) {
                const bool leaf = t->op == GGML_OP_NONE && t->view_src == nullptr;
                if (leaf ? t->buffer != nullptr && !ggml_backend_buffer_is_host(t->buffer) : after.count(t) == 0 && m.R.host.count(t) == 0 && (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                    GGML_ABORT("matrix split: '%s' runs on the host behind the cards and reads '%s', which only the cards hold", node->name, t->name);
                }
            }
            after.insert(node);
            after_nodes.push_back(node);
            on_host[i] = 1;
        }
    }
    std::vector<ggml_tensor *> host_all = host_nodes;
    host_all.insert(host_all.end(), after_nodes.begin(), after_nodes.end());

    // 2. Every card's tensors, node for node.
    const size_t cap = (size_t) gf->n_nodes + (size_t) gf->n_leafs + 256;
    for (size_t j = 0; j < m.n; j++) {
        if (cap > m.tctx_cap) {
            const ggml_init_params ip = { cap * ggml_tensor_overhead(), nullptr, true };
            m.tctx[j].reset(ggml_init(ip));
        } else {
            ggml_reset(m.tctx[j].get());
        }
    }
    m.tctx_cap = std::max(m.tctx_cap, cap);
    std::vector<std::vector<ggml_tensor *>> nodes(m.n, std::vector<ggml_tensor *>(gf->n_nodes, nullptr));
    for (size_t j = 0; j < m.n; j++) {
        m.of[j].clear();
        m.leafs[j].clear();
        for (int i = 0; i < gf->n_nodes; i++) {
            if (!on_host[i]) {
                nodes[j][i] = msplit_card_tensor(m, gf->nodes[i], j);
            }
        }
    }

    // 3. The pieces. A piece ends at a node whose value is the sum of the cards' parts; where the rules below allow it, the sum is made later.
    // For MoE models it may make sense to delay the AllReduce in order to reduce I/O:
    auto get_i_delayed_branch = [&](const int i) -> int {
        int id = i; // i_delayed
        int idr = i; // i_delayed return, last safe return value

        ggml_tensor * node = cgraph->nodes[id];
        int32_t n_used = ggml_node_get_use_count(cgraph, id);

        // Skip MIRRORED nodes that don't consume node
        auto skip_unrelated = [&]() {
            while (id + 1 < cgraph->n_nodes) {
                ggml_tensor * next = cgraph->nodes[id+1];
                if (msplit_state_of(m.R, next, false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                    break;
                }
                bool safe = true;
                for (int s = 0; s < GGML_MAX_SRC; s++) {
                    if (next->src[s] == nullptr) {
                        continue;
                    }
                    if (next->src[s] == node) {
                        safe = false;
                        break;
                    }
                    if (msplit_state_of(m.R, next->src[s], false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        safe = false;
                        break;
                    }
                }
                if (!safe) {
                    break;
                }
                id++;
            }
        };

        // Chain of MULs with MIRRORED src[1], returns false at the end of the graph
        auto absorb_muls = [&]() -> bool {
            while (true) {
                skip_unrelated();
                if (id + 1 >= cgraph->n_nodes) {
                    return false;
                }
                ggml_tensor * next = cgraph->nodes[id+1];
                if (next->op == GGML_OP_MUL && next->src[0] == node &&
                        msplit_state_of(m.R, next->src[1], false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                    node = next;
                    id++;
                    idr = id;
                    n_used = ggml_node_get_use_count(cgraph, id);
                } else {
                    return true;
                }
            }
        };

        // MULs before the PARTIAL bias (e.g. a per-expert weight scale): sum_j(s*p_j + b/n) == s*sum_j(p_j) + b
        if (!absorb_muls()) {
            return idr;
        }
        {
            ggml_tensor * next = cgraph->nodes[id+1];
            if (next->op == GGML_OP_ADD_ID && next->src[0] == node &&
                    msplit_state_of(m.R, next->src[1], false).axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL &&
                    msplit_state_of(m.R, next->src[2], false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                node = next;
                id++;
                idr = id;
                n_used = ggml_node_get_use_count(cgraph, id);
            }
        }
        if (!absorb_muls()) {
            return idr;
        }

        if (n_used != node->ne[1] || id + 2*n_used-1 >= cgraph->n_nodes) {
            return idr;
        }
        for (int32_t k = 0; k < n_used; k++) {
            ggml_tensor * next = cgraph->nodes[id+1];
            if (next->op != GGML_OP_VIEW || next->view_src != node || next->view_offs != k*node->nb[1] ||
                    next->ne[0] != node->ne[0] || next->ne[1] != node->ne[2] || next->nb[1] != node->nb[2] ||
                    ggml_node_get_use_count(cgraph, id+1) != 1) {
                return idr;
            }
            id++;
        }
        {
            ggml_tensor * next = cgraph->nodes[id+1];
            if (next->op != GGML_OP_ADD || next->src[0] != cgraph->nodes[id - (n_used-1)] ||
                    next->src[1] != cgraph->nodes[id - (n_used-2)] || ggml_node_get_use_count(cgraph, id+1) != 1) {
                return idr;
            }
            id++;
        }
        for (int32_t k = 0; k < n_used - 2; k++) {
            ggml_tensor * next = cgraph->nodes[id+1];
            if (next->op != GGML_OP_ADD || next->src[0] != cgraph->nodes[id] ||
                    next->src[1] != cgraph->nodes[id - (n_used-2)] || ggml_node_get_use_count(cgraph, id+1) != 1) {
                return idr;
            }
            id++;
        }
        idr = id;
        return idr;
    };

    // AllReduce(a) + AllReduce(b) == AllReduce(a + b) for independent partial branches.
    auto get_i_delayed = [&](const int i) -> int {
        const int i_delayed = get_i_delayed_branch(i);
        ggml_tensor * node = cgraph->nodes[i_delayed];

        if (ggml_node_get_use_count(cgraph, i_delayed) != 1) {
            return i_delayed;
        }

        for (int id = i_delayed + 1; id < cgraph->n_nodes; id++) {
            ggml_tensor * next = cgraph->nodes[id];
            if (next->view_src == node) {
                return i_delayed;
            }
            for (int s = 0; s < GGML_MAX_SRC; s++) {
                if (next->src[s] == node) {
                    return i_delayed;
                }
            }

            if (on_host[id]) {   // made on the host: no part of any sum
                continue;
            }
            if (msplit_state_of(m.R, next, false).axis != GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                continue;
            }

            const int i_other = id;
            const int i_other_delayed = get_i_delayed_branch(i_other);
            ggml_tensor * other = cgraph->nodes[i_other_delayed];
            if (ggml_node_get_use_count(cgraph, i_other_delayed) != 1 || i_other_delayed + 1 >= cgraph->n_nodes) {
                return i_delayed;
            }

            ggml_tensor * sum = cgraph->nodes[i_other_delayed + 1];
            if (sum->op != GGML_OP_ADD ||
                    !ggml_are_same_shape(node, other) || node->type != other->type || sum->type != node->type ||
                    !((sum->src[0] == node && sum->src[1] == other) ||
                      (sum->src[0] == other && sum->src[1] == node)) ||
                    msplit_state_of(m.R, sum, false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                return i_delayed;
            }

            for (size_t j = 0; j < n_backends; j++) {
                const std::vector<ggml_tensor *> & nodes_j = nodes[j];
                const bool compute       = nodes_j[i]->flags       & GGML_TENSOR_FLAG_COMPUTE;
                const bool compute_other = nodes_j[i_other]->flags & GGML_TENSOR_FLAG_COMPUTE;
                if (compute != compute_other) {
                    return i_delayed;
                }
            }
            return i_other_delayed + 1;
        }
        return i_delayed;
    };

    size_t max_tmp = 0;
    for (int i = 0; i < gf->n_nodes; i++) {
        if (on_host[i]) {
            continue;
        }
        if (msplit_state_of(m.R, gf->nodes[i], /*assume_sync =*/ false).axis != GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
            continue;
        }
        max_tmp = std::max(max_tmp, ggml_nbytes(gf->nodes[i]));
        const int i_delayed = get_i_delayed(i);

        // If we can delay the AllReduce we need to consider the interaction with zero-sized tensor slices.
        // A backend with such a slice would normally have valid data after participating in the AllReduce with a node that has
        //     its compute flag disabled and thus gets its data zeroed out.
        // If the AllReduce is delayed then the nodes until that point also need to have their compute flag disabled.
        if (i_delayed > i) {
            for (size_t j = 0; j < m.n; j++) {
                if ((nodes[j][i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    for (int ii = i + 1; ii <= i_delayed; ii++) {
                        if (nodes[j][ii] != nullptr) {
                            nodes[j][ii]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                        }
                    }
                }
            }
        }
        i = i_delayed;
        if (i + 1 < gf->n_nodes) {   // a graph that ends in parts is read in parts: no sum
            GGML_ASSERT(!on_host[i] && ggml_is_contiguous(gf->nodes[i]));
            m.last.push_back(i);
        }
    }
    m.tmp_size = std::max(m.tmp_size, max_tmp);

    // 4. Host memory: the inputs, what the host makes, and the results.
    {
        ggml_backend_buffer_type_t pinned = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(m.cards[0]));   // a card reads other memory at a tenth of the link's speed
        ggml_backend_buffer_type_t buft   = pinned ? pinned : ggml_backend_get_default_buffer_type(m.host);
        const size_t               align = ggml_backend_buft_get_alignment(buft);
        std::vector<ggml_tensor *> want, views;   // views: results that lie in the memory of another node
        const auto mine = [&](ggml_tensor * t) {   // placed by a cut of this graph before: placed anew
            if (m.hbuf && t->buffer == m.hbuf.get()) {
                t->buffer = nullptr;
                t->data   = nullptr;
            }
        };
        for (int i = 0; i < gf->n_leafs; i++) {
            ggml_tensor * t = gf->leafs[i];
            mine(t);
            if (t->view_src == nullptr && t->buffer == nullptr && t->data == nullptr) {
                want.push_back(t);
            }
        }
        for (ggml_tensor * t : host_all) {
            if (t->view_src != nullptr) {
                t->buffer = nullptr;
                t->data   = nullptr;
                continue;
            }
            mine(t);
            GGML_ASSERT(t->buffer == nullptr && "a node of this graph has memory of another run");
            want.push_back(t);
        }
        for (int i = 0; i < gf->n_nodes; i++) {
            ggml_tensor * t = gf->nodes[i];
            if (on_host[i] || (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                continue;
            }
            if (ggml_tensor * of = t->view_src) {   // the memory is that of the node it is a view of (the wide state Flash-Next's draft reads: a reshape)
                GGML_ASSERT(of->op != GGML_OP_NONE && "a result that is a view of a tensor no node makes");
                if (std::find(want.begin(), want.end(), of) == want.end()) {
                    mine(of);
                    GGML_ASSERT(of->buffer == nullptr && "a node of this graph has memory of another run");
                    want.push_back(of);
                }
                t->buffer = nullptr;
                t->data   = nullptr;
                views.push_back(t);
                m.out.push_back(t);
                continue;
            }
            mine(t);
            if (std::find(want.begin(), want.end(), t) != want.end()) {   // a view of it came before it
                m.out.push_back(t);
                continue;
            }
            GGML_ASSERT(t->buffer == nullptr && "a node of this graph has memory of another run");
            want.push_back(t);
            m.out.push_back(t);
        }
        size_t total = 0;
        for (const ggml_tensor * t : want) {
            total += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), align);
        }
        if (!m.hbuf || ggml_backend_buffer_get_size(m.hbuf.get()) < total) {
            m.hbuf.reset(ggml_backend_buft_alloc_buffer(buft, std::max<size_t>(total, align)));
            if (!m.hbuf) {
                GGML_LOG_ERROR("%s: no host memory for the inputs and results (%zu bytes)\n", __func__, total);
                return false;
            }
        }
        char * at = (char *) ggml_backend_buffer_get_base(m.hbuf.get());
        for (ggml_tensor * t : want) {
            t->buffer = m.hbuf.get();
            t->data   = at;
            at += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), align);
        }
        for (ggml_tensor * t : views) {
            ggml_backend_view_init(t);
        }
        for (ggml_tensor * t : host_all) {
            if (t->view_src != nullptr) {
                ggml_backend_view_init(t);
            }
        }
        for (const ggml_tensor * t : m.up) {
            GGML_ASSERT(t->data != nullptr && ggml_backend_buffer_is_host(t->buffer) && ggml_is_contiguous(t));
        }
    }

    // 5. The cards' graphs: one whole for the card's memory, and the pieces that run.
    const size_t n_sums = m.last.size(), n_pieces = n_sums + 1, steps = std::max<size_t>(m.n_steps, 1);
    size_t max_leafs = 0;
    for (size_t j = 0; j < m.n; j++) {
        max_leafs = std::max(max_leafs, m.leafs[j].size());
    }
    size_t max_late = 0;
    for (const auto & l : m.late) { max_late = std::max(max_late, l.size()); }
    const size_t full_cap = std::max<size_t>(gf->n_nodes + max_late + n_keeps, max_leafs) + 8;
    {
        size_t mem = 0;
        int    a   = 0;
        for (size_t p = 0; p < n_pieces; p++) {
            const int b = p < n_sums ? m.last[p] + 1 : gf->n_nodes;
            mem += ggml_graph_overhead_custom(std::max(1, b - a), false);
            a = b;
        }
        mem += ggml_graph_overhead_custom(full_cap, false) + n_keeps * ggml_tensor_overhead();
        mem += n_sums * steps * (3 * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(1, false));
        mem *= m.n;
        mem += ggml_graph_overhead_custom(host_nodes.size() + 1, false) + ggml_graph_overhead_custom(after_nodes.size() + 1, false);
        const ggml_init_params ip = { mem + mem / 8 + 4096, nullptr, true };
        m.gctx.reset(ggml_init(ip));
    }
    m.ahead = m.ahead_on && max_late > 0 && msplit_side_ready(m);
    m.short_card = -1;
    for (size_t j = 0; j < m.n; j++) {
        ggml_cgraph * full = m.full[j] = ggml_new_graph_custom(m.gctx.get(), full_cap, false);
        // a part from host memory takes its place where the piece begins that reads it first, or the piece before it (m.ahead): it is sent before or beside that
        // piece, so nothing of the piece may lie there
        std::map<const ggml_tensor *, size_t> waits;
        for (size_t k = 0; k < m.late[j].size(); k++) { waits[m.late[j][k].part] = k; }
        m.late_at[j].assign(n_pieces, {});
        const auto place_late = [&](size_t p) {
            for (const size_t k : m.late_at[j][p]) { full->nodes[full->n_nodes++] = m.late[j][k].part; }
        };
        for (size_t p = 0, a = 0; p < n_pieces; p++) {
            const size_t b = p < n_sums ? m.last[p] + 1 : gf->n_nodes;
            for (size_t i = a; i < b && !waits.empty(); i++) {
                for (int k = 0; nodes[j][i] != nullptr && k < GGML_MAX_SRC; k++) {
                    const ggml_tensor * src = nodes[j][i]->src[k];
                    while (src != nullptr && src->view_src != nullptr) { src = src->view_src; }
                    if (const auto it = waits.find(src); it != waits.end()) {
                        m.late_at[j][p].push_back(it->second);
                        waits.erase(it);
                    }
                }
            }
            a = b;
        }
        for (size_t p = 0, a = 0; p < n_pieces; p++) {
            const size_t b = p < n_sums ? m.last[p] + 1 : gf->n_nodes;
            if (p == 0 || !m.ahead)              { place_late(p); }
            if (m.ahead && p + 1 < n_pieces)     { place_late(p + 1); }
            for (size_t i = a; i < b; i++) {
                if (nodes[j][i] != nullptr) {
                    full->nodes[full->n_nodes++] = nodes[j][i];
                }
                if (const auto it = keeps.find((int) i); it != keeps.end()) {   // in the memory's graph alone: a reader that computes nothing
                    for (const int k : it->second) {
                        if (nodes[j][i] == nullptr || nodes[j][k] == nullptr) { continue; }
                        ggml_tensor * dep = ggml_view_tensor(m.gctx.get(), nodes[j][k]);
                        dep->op     = GGML_OP_NONE;
                        dep->src[0] = nodes[j][k];
                        full->nodes[full->n_nodes++] = dep;
                    }
                }
            }
            a = b;
        }
        for (ggml_tensor * t : m.leafs[j]) {
            full->leafs[full->n_leafs++] = t;
        }
        const bool fits = ggml_gallocr_alloc_graph(m.ga[j].get(), full) && (m.place[j].buf == nullptr || ggml_msplit_peak(&m, j) <= m.place[j].cap);
        if (!fits && m.ahead) {   // two pieces' parts at a time are too much: again with those of one
            m.ahead_on = false;
            const bool ok = ggml_msplit_cut(mp, gf);
            m.ahead_on = true;
            if (ok) { m.short_card = (int) j; }
            return ok;
        }
        if (!fits) {
            m.short_card = (int) j;
            GGML_LOG_ERROR("%s: card %zu (%s) has no memory for its part of the graph\n", __func__, j, ggml_backend_name(m.cards[j]));
            return false;
        }
        m.piece[j].clear();
        m.bell[j].assign(n_pieces, 0);
        int a = 0;
        for (size_t p = 0; p < n_pieces; p++) {
            const int b = p < n_sums ? m.last[p] + 1 : gf->n_nodes;
            ggml_cgraph * pg = ggml_new_graph_custom(m.gctx.get(), std::max(1, b - a), false);
            for (int i = a; i < b; i++) {
                ggml_tensor * t = nodes[j][i];
                if (t == nullptr) {
                    continue;
                }
                pg->nodes[pg->n_nodes++] = t;
                m.bell[j][p] = m.bell[j][p] || t->op == GGML_OP_MOE_BELL;
                const size_t h0 = ggml_hash_find(&gf->visited_hash_set, gf->nodes[i]);
                const size_t h1 = ggml_hash_insert(&pg->visited_hash_set, t);
                pg->use_counts[h1] = gf->use_counts[h0];
            }
            pg->uid = ggml_graph_next_uid();
            m.piece[j].push_back(pg);
            a = b;
        }
    }
    // each piece ends with the node that is summed: what the backend's one call expects
    m.flat.clear();
    bool every = m.n > 1 && n_sums > 0 && (max_late == 0 || m.comm_all_sends != nullptr);
    for (size_t j = 0; j < m.n; j++) {
        for (size_t p = 0; p < n_pieces; p++) {
            // shortcut: a cut with a bell runs piece by piece at every run, the one call records kernels only; record it when the bell's wait can be replayed
            every = every && m.piece[j][p]->n_nodes > 0 && !m.bell[j][p];
            m.flat.push_back(m.piece[j][p]);
        }
    }
    if (!every) {
        m.flat.clear();
    }
    m.uid = ggml_graph_next_uid();
    m.ran = false;
    m.aux_t.assign(m.n * n_sums * steps * 3, nullptr);
    for (ggml_tensor * & t : m.aux_t) {
        t = ggml_new_tensor_1d(m.gctx.get(), GGML_TYPE_F32, 1);
    }
    m.aux_g.assign(m.n * n_sums * steps * 2, nullptr);
    for (ggml_cgraph * & g : m.aux_g) {
        g = ggml_new_graph_custom(m.gctx.get(), 1, false);
    }
    const auto host_graph = [&](const std::vector<ggml_tensor *> & of) -> ggml_cgraph * {
        if (of.empty()) {
            return nullptr;
        }
        ggml_cgraph * g = ggml_new_graph_custom(m.gctx.get(), of.size(), false);
        for (ggml_tensor * t : of) {
            g->nodes[g->n_nodes++] = t;
            const size_t h0 = ggml_hash_find(&gf->visited_hash_set, t);
            const size_t h1 = ggml_hash_insert(&g->visited_hash_set, t);
            g->use_counts[h1] = gf->use_counts[h0];
        }
        g->uid = ggml_graph_next_uid();
        return g;
    };
    m.hgraph = host_graph(host_nodes);
    m.after  = host_graph(after_nodes);
    m.gf = gf;
    return true;
}

// The sum of the cards' parts of a node, on every card, for cards of any make: a card's part is copied to another card and added there (in steps of
// pairs, so that n cards take about log2(n) steps).
static enum ggml_status msplit_sum(ggml_msplit & m, const std::vector<ggml_tensor *> & node) {
    const size_t n_backends = m.n;
    std::vector<ggml_cgraph *> step_cgraphs(n_backends, nullptr);

    const auto get_node_aux = [&](const ggml_tensor * t) -> ggml_tensor * {
        GGML_ASSERT(m.i_aux_t < m.aux_t.size());
        ggml_tensor * ret = m.aux_t[m.i_aux_t++];
        memset(ret, 0, sizeof(ggml_tensor));
        ret->op   = GGML_OP_NONE;
        ret->type = t->type;
        for (size_t k = 0; k < GGML_MAX_DIMS; k++) {
            ret->ne[k] = t->ne[k];
            ret->nb[k] = t->nb[k];
        }
        return ret;
    };
    const auto set_tmp_data = [&](ggml_tensor * tensor, const size_t j, const size_t i_buf) {
        if (m.place[j].buf != nullptr && m.comm_ctx == nullptr) {   // with a merge of the cards' own (comm_sum) that refused a sum, the place has no room for it
            tensor->buffer = m.place[j].buf;
            tensor->data   = (char *) ggml_backend_buffer_get_base(m.place[j].buf) + m.place[j].off + msplit_tmp_at(m, j, i_buf);
            return;
        }
        ggml_backend_buffer_ptr & buf_ptr = m.tmp[j][i_buf];
        if (!buf_ptr || ggml_backend_buffer_get_size(buf_ptr.get()) < m.tmp_size) {
            buf_ptr.reset(ggml_backend_alloc_buffer(m.cards[j], m.tmp_size));
        }
        tensor->buffer = buf_ptr.get();
        tensor->data   = ggml_backend_buffer_get_base(buf_ptr.get());
    };
    const auto get_cgraph_aux = [&]() -> ggml_cgraph * {
        GGML_ASSERT(m.i_aux_g < m.aux_g.size());
        return m.aux_g[m.i_aux_g++];
    };

    // Zero out nodes that were disabled due to having a zero-sized slice:
    for (size_t j = 0; j < n_backends; j++) {
        if (node[j]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            continue;
        }
        if (ggml_nelements(node[j]) > 0) {
            ggml_tensor * node_zero = get_node_aux(node[j]);
            node_zero->op = GGML_OP_FILL;
            node_zero->src[0] = node[j]; // only used for the shape, the data is not read
            ggml_set_op_params_f32(node_zero, 0, 0.0f);
            node_zero->data = node[j]->data;
            node_zero->buffer = node[j]->buffer;
            node_zero->flags |= GGML_TENSOR_FLAG_COMPUTE;

            step_cgraphs[j] = get_cgraph_aux();
            step_cgraphs[j]->nodes[0] = node_zero;
            step_cgraphs[j]->n_nodes = 1;
            const ggml_status status = ggml_backend_graph_compute_async(m.cards[j], step_cgraphs[j]);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
        }
    }
    std::fill(step_cgraphs.begin(), step_cgraphs.end(), nullptr);

    auto push_data = [&](const size_t j_src, const size_t j_dst, const size_t i_buf) {
        assert(step_cgraphs[j_dst] == nullptr);
        ggml_tensor * node_src = node[j_src];
        ggml_tensor * node_dst = node[j_dst];
        GGML_ASSERT(ggml_is_contiguous(node_src));
        GGML_ASSERT(ggml_is_contiguous(node_dst));

        ggml_tensor * node_tmp = get_node_aux(node_dst);
        set_tmp_data(node_tmp, j_dst, i_buf);

        ggml_backend_tensor_copy_async(m.cards[j_src], m.cards[j_dst], node_src, node_tmp);

        ggml_tensor * node_red = get_node_aux(node_dst);
        node_red->view_src = node_dst->view_src == nullptr ? node_dst : node_dst->view_src;
        node_red->view_offs = node_dst->view_offs;
        node_red->op = GGML_OP_ADD;
        node_red->src[0] = node_dst;
        node_red->src[1] = node_tmp;
        node_red->flags |= GGML_TENSOR_FLAG_COMPUTE;
        ggml_backend_view_init(node_red);

        ggml_cgraph * cgraph_aux = get_cgraph_aux();
        cgraph_aux->nodes[0] = node_red;
        cgraph_aux->n_nodes = 1;
        step_cgraphs[j_dst] = cgraph_aux;
    };

    size_t offset_j = n_backends/2;
    while ((offset_j & (offset_j - 1)) != 0) {
        offset_j--;
    }
    const size_t offset_j_max = offset_j;
    size_t i_buf = 0;

    // If n_backends is not a power of 2, fold in the excess prior to butterfly reduction:
    for (size_t j_src = 2*offset_j_max; j_src < n_backends; j_src++) {
        const size_t j_dst = j_src - 2*offset_j_max;
        push_data(j_src, j_dst, i_buf);
        const ggml_status status = ggml_backend_graph_compute_async(m.cards[j_dst], step_cgraphs[j_dst]);
        if (status != GGML_STATUS_SUCCESS) {
            return status;
        }
        step_cgraphs[j_dst] = nullptr;
        i_buf = 1;
    }

    // Butterfly reduction:
    for (; offset_j >= 1; offset_j /= 2) {
        std::fill(step_cgraphs.begin(), step_cgraphs.end(), nullptr);

        for (size_t j = 0; j < 2*offset_j_max; j++) {
            const size_t j_other = j ^ offset_j;
            if (j_other >= n_backends) {
                continue;
            }
            push_data(j, j_other, i_buf);
        }

        for (size_t j = 0; j < 2*offset_j_max; j++) {
            if (step_cgraphs[j] == nullptr) {
                continue;
            }
            const ggml_status status = ggml_backend_graph_compute_async(m.cards[j], step_cgraphs[j]);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
        }
        i_buf++;
    }
    assert(i_buf == m.n_steps);

    // If n_backends is not a power of 2, copy back the reduced tensors to the excess:
    for (size_t j = 2*offset_j_max; j < n_backends; j++) {
        ggml_backend_tensor_copy_async(m.cards[j - 2*offset_j_max], m.cards[j], node[j - 2*offset_j_max], node[j]);
    }

    return GGML_STATUS_SUCCESS;
}

// a result's values, from the cards' parts into the host memory of the graph's own tensor
static void msplit_gather(ggml_msplit & m, const ggml_tensor * tensor) {
    if (ggml_nelements(tensor) == 0) {   // a result of no rows (a pass that wants no output)
        return;
    }
    GGML_ASSERT(ggml_is_contiguous(tensor));
    const msplit_state st = msplit_state_of(m.R, tensor, /*assume_sync =*/ false);
    GGML_ASSERT(st.n_segments == 1);
    GGML_ASSERT(st.nr[0]      == 1);
    const size_t size = ggml_nbytes(tensor);

    switch (st.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[st.axis + 1];
            GGML_ASSERT(size % chunk_size_full == 0);
            size_t offset_j = 0;
            for (size_t j = 0; j < m.n; j++) {
                const ggml_tensor * part = m.of[j].at(tensor);
                const size_t chunk_size_j = part->nb[st.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                ggml_backend_tensor_get_2d_async(m.cards[j], part, (char *) tensor->data + offset_j, 0, chunk_size_j,
                    size/chunk_size_full, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            ggml_backend_tensor_get_async(m.cards[0], m.of[0].at(tensor), tensor->data, 0, size);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < m.n; j++) {
                if (st.ne[j] != 0) {
                    ggml_backend_tensor_get_async(m.cards[j], m.of[j].at(tensor), tensor->data, 0, size);
                    break;
                }
            }
        } break;
        default: {
            GGML_ABORT("matrix split: the result '%s' is still in parts on the cards", tensor->name);
        }
    }
}

enum ggml_status ggml_msplit_run(struct ggml_msplit * mp) {
    ggml_msplit & m = *mp;
    GGML_ASSERT(m.gf != nullptr && "no graph was cut");
    if (m.hgraph != nullptr) {
        const ggml_status status = ggml_backend_graph_compute(m.host, m.hgraph);
        if (status != GGML_STATUS_SUCCESS) {
            return status;
        }
    }
    for (const ggml_tensor * t : m.up) {
        const size_t nb = ggml_nbytes(t);
        for (size_t j = 0; j < m.n && nb > 0; j++) {
            ggml_backend_tensor_set_input_fork(m.cards[j], m.of[j].at(t), t->data, 0, nb);
        }
    }
    m.i_aux_t = 0;
    m.i_aux_g = 0;
    const size_t n_pieces = m.last.size() + 1;
    std::vector<ggml_tensor *> parts(m.n);
    const bool again = m.ran;   // the first run of a cut goes piece by piece
    m.ran = true;
    const bool late = std::any_of(m.late.begin(), m.late.end(), [](const auto & l) { return !l.empty(); });
    const bool all = again && !m.flat.empty() && (late ? m.comm_all_sends(m.comm_ctx, m.flat.data(), n_pieces, m.uid, [](void * ud, size_t p, int step) { msplit_sends(*(ggml_msplit *) ud, p, step); }, &m) :
                                                         m.comm_all != nullptr && m.comm_all(m.comm_ctx, m.flat.data(), n_pieces, m.uid));
    for (size_t p = 0; p < n_pieces && !all; p++) {
        msplit_sends(m, p, 0);
        // a piece that rings is launched behind the other cards' pieces, and its bells are served before anything else is launched: the bell thread
        // serves one graph at a time, and the cards without the experts compute meanwhile
        for (size_t k = 0; k < 2 * m.n; k++) {
            const size_t j = k % m.n;
            if (m.piece[j][p]->n_nodes == 0 || (m.bell[j][p] != 0) != (k >= m.n)) {
                continue;
            }
            const ggml_status status = ggml_backend_split_steps_fork(m.cards[j], m.piece[j][p], 1 | 2 | 4 | (m.bell[j][p] ? 16 : 0), GGML_STATUS_SUCCESS);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
        }
        if (m.n > 1 && p + 1 < n_pieces) {
            for (size_t j = 0; j < m.n; j++) {
                parts[j] = m.of[j].at(m.gf->nodes[m.last[p]]);
            }
            if (m.comm_sum == nullptr || !m.comm_sum(m.comm_ctx, parts.data())) {
                const ggml_status status = msplit_sum(m, parts);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
        }
    }
    for (const ggml_tensor * t : m.out) {
        msplit_gather(m, t);
    }
    for (size_t j = 0; j < m.n; j++) {   // the results are read from host memory after this call: every card has ended before it returns
        ggml_backend_synchronize(m.cards[j]);
    }
    return m.after != nullptr ? ggml_backend_graph_compute(m.host, m.after) : GGML_STATUS_SUCCESS;
}
