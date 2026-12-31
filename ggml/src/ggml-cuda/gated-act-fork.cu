// fork: the gated activation of MAGI 2's experts in one kernel: gate and value stand behind each other in a row of x,
//   out = g * sigmoid(s0 * g + b0) * (s1 * clamp(value) + b1), g = clamp(gate)
// As single nodes (CONT CLAMP SCALE SIGMOID MUL, CONT CLAMP SCALE MUL) it was eight kernels that read and wrote the values again and again: 3.8 ms for 2048
// rows of 8 experts on an RTX 3090, more than the matrix before it, 35 % of a step. One kernel reads x once and writes the result once.
// Matched at the first CONT; any other shape keeps the graph's kernels. GGML_CUDA_GATED_ACT=0 turns it off.
#include "common.cuh"
#include "common-context.cuh"
#include "common-math.cuh"
#include "ew-epi-fork.cuh"   // ggml_det_sigmoid, the sigmoid of the single kernels
#include "fusion.cuh"
#include "graph.cuh"
#include "ggml-impl.h"

#include <cstdlib>
#include <cstring>

struct gact_prog { float gate_min, gate_max, s0, b0, val_min, val_max, s1, b1; };

static __global__ void gated_act_f32(const float * __restrict__ gate, const float * __restrict__ value, float * __restrict__ dst, int64_t k, int64_t n, int64_t row, const gact_prog P) {
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;
    if (i >= k) { return; }
    const int64_t j = (i / n) * row + i % n;
    const float g = fminf(fmaxf(gate[j], P.gate_min), P.gate_max), v = fminf(fmaxf(value[j], P.val_min), P.val_max);
    dst[i] = g * ggml_det_sigmoid(P.s0 * g + P.b0) * (P.s1 * v + P.b1);
}

// the group that begins at node i: its nodes, false when it is another one
static bool gact_match(const ggml_cgraph * cgraph, int i, int idx[9]) {
    static const ggml_op ops[9] = { GGML_OP_CONT, GGML_OP_CLAMP, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_CONT, GGML_OP_CLAMP, GGML_OP_SCALE, GGML_OP_MUL };
    int n = 0;
    for (int j = i; n < 9 && j < cgraph->n_nodes; j++) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (n > 0 && ggml_cuda_is_view_or_noop(t)) { continue; }
        if (t->op != ops[n] || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) { return false; }
        idx[n++] = j;
    }
    if (n < 9) { return false; }
    const ggml_tensor * t[9];
    for (int j = 0; j < 9; j++) { t[j] = cgraph->nodes[idx[j]]; }
    const ggml_tensor * a = t[0]->src[0], * b = t[5]->src[0];
    const bool wired = t[1]->src[0] == t[0] && t[2]->src[0] == t[1] && t[3]->src[0] == t[2] && ggml_get_unary_op(t[3]) == GGML_UNARY_OP_SIGMOID && t[4]->src[0] == t[1] && t[4]->src[1] == t[3] &&
        t[6]->src[0] == t[5] && t[7]->src[0] == t[6] && t[8]->src[0] == t[4] && t[8]->src[1] == t[7];
    if (!wired || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || !a->view_src || a->view_src != b->view_src || !ggml_is_contiguous_1(a) || !ggml_is_contiguous_1(b) || a->nb[1] != b->nb[1] ||
        a->nb[1] % sizeof(float) != 0 || !ggml_are_same_shape(a, b)) { return false; }
    for (const ggml_tensor * x : t) {
        if (!ggml_are_same_shape(x, a)) { return false; }
    }
    return ggml_can_fuse_subgraph_ext(cgraph, idx, 9, ops, &idx[8], 1);
}

// graph_optimize: what the kernel reads has to stay until its result is written. The last node of the group, -1: none begins at i
int ggml_cuda_gated_act_keep_fork(const ggml_cgraph * cgraph, int i, const ggml_tensor ** keep) {
    int idx[9];
    if (cgraph->nodes[i]->op != GGML_OP_CONT || !gact_match(cgraph, i, idx)) { return -1; }
    *keep = cgraph->nodes[i]->src[0]->view_src;
    return idx[8];
}

// returns the nodes to skip after i (0: no match)
int ggml_cuda_try_fuse_gated_act_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool on = !getenv("GGML_CUDA_GATED_ACT") || atoi(getenv("GGML_CUDA_GATED_ACT")) != 0;
    int idx[9];
    if (!on || !ctx.stream_context().concurrent_events.empty() || !gact_match(cgraph, i, idx)) { return 0; }   // nodes on several streams at once: one launch would join them
    const ggml_tensor * gate = cgraph->nodes[idx[0]]->src[0], * value = cgraph->nodes[idx[5]]->src[0], * dst = cgraph->nodes[idx[8]];
    if (ggml_cuda_tensors_overlap(gate->view_src, dst)) { return 0; }   // the graph was placed without graph_optimize: the single kernels
    gact_prog P;
    auto two = [&](int j, float & x, float & y) {
        std::memcpy(&x, (const float *) cgraph->nodes[idx[j]]->op_params, sizeof(float));
        std::memcpy(&y, (const float *) cgraph->nodes[idx[j]]->op_params + 1, sizeof(float));
    };
    two(1, P.gate_min, P.gate_max);
    two(2, P.s0, P.b0);
    two(6, P.val_min, P.val_max);
    two(7, P.s1, P.b1);
    const int64_t k = ggml_nelements(dst), block = 256;
    gated_act_f32<<<(int) ((k + block - 1) / block), (int) block, 0, ctx.stream()>>>((const float *) gate->data, (const float *) value->data, (float *) dst->data, k, dst->ne[0], gate->nb[1] / sizeof(float), P);
    static const bool said = [&] { GGML_LOG_INFO("%s: gate, value and their product run in one kernel, %lld values\n", __func__, (long long) k); return true; }();
    (void) said;
    return idx[8] - i;
}
