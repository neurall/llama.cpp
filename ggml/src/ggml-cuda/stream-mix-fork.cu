// fork: the stream mixing of MAGI 2 in one kernel. A row of x is n_in = 4 streams behind each other; each stream of the result is the sum of all of them, each times a factor of its own, plus a
// result of the layer times a factor:
//   out[i] = x[0]*f[4i] + x[1]*f[4i+1] + x[2]*f[4i+2] + x[3]*f[4i+3] + add * back[i]
// As single nodes it was 36 multiplications and additions and 3 concats, each over the whole of a stream or more: 12 ms for 3700 rows on an RTX 3090, a tenth of a step. One kernel reads x
// once and writes the result once. The sum alone (7 nodes, what a layer reads) is the same kernel with one stream and no `add`.
// The rounding of the single kernels stays: no fused multiply-add. Any other shape keeps the graph's kernels. GGML_CUDA_STREAM_MIX=0 turns it off.
#include "common.cuh"
#include "common-context.cuh"
#include "fusion.cuh"
#include "graph.cuh"
#include "ggml-impl.h"

#include <cstdlib>

static constexpr int SMIX_IN = 4, SMIX_SUM = 2 * SMIX_IN - 1, SMIX_ALL = SMIX_IN * (SMIX_SUM + 2) + SMIX_IN - 1;

struct smix_args {
    const float * x, * f, * add, * back;   // add: nullptr for the sum alone
    float * dst;
    int64_t row_x, row_f, row_add, row_back, row_dst, n_rows;   // floats from a row to the next
    int width, n_out;
};

static __global__ void stream_mix_f32(const smix_args P) {
    const int blocks = (P.width + (int) blockDim.x - 1) / (int) blockDim.x;   // of a row
    const int64_t r = blockIdx.x / blocks;
    const int w = (int) (blockIdx.x % blocks) * (int) blockDim.x + (int) threadIdx.x;
    if (w >= P.width) { return; }
    const float * x = P.x + r * P.row_x + w, * f = P.f + r * P.row_f;
    float v[SMIX_IN];
    for (int j = 0; j < SMIX_IN; ++j) { v[j] = x[(int64_t) j * P.width]; }
    const float a = P.add ? P.add[r * P.row_add + w] : 0.0f;
    for (int i = 0; i < P.n_out; ++i) {
        float sum = __fmul_rn(v[0], f[i * SMIX_IN]);
        for (int j = 1; j < SMIX_IN; ++j) { sum = __fadd_rn(sum, __fmul_rn(v[j], f[i * SMIX_IN + j])); }
        if (P.add) { sum = __fadd_rn(sum, __fmul_rn(a, P.back[r * P.row_back + i])); }
        P.dst[r * P.row_dst + (int64_t) i * P.width + w] = sum;
    }
}

struct smix_match {
    const ggml_tensor * x = nullptr, * f = nullptr, * add = nullptr, * back = nullptr, * dst = nullptr;   // x, f, back: the views of the first stream or factor
    int last = -1, n_out = 0;
};

static bool smix_plain(const ggml_tensor * t) { return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->nb[1] % sizeof(float) == 0 && t->ne[2] == 1 && t->ne[3] == 1; }

// t is `first` moved on by n floats in the same tensor
static bool smix_beside(const ggml_tensor * t, const ggml_tensor * first, int64_t n) {
    return t->view_src && t->view_src == first->view_src && t->view_offs == first->view_offs + n * sizeof(float) && t->nb[1] == first->nb[1] && ggml_are_same_shape(t, first) && smix_plain(t);
}

// the group that begins at node i, with all streams or the sum alone
static bool smix_match_at(const ggml_cgraph * cgraph, int i, bool all, smix_match & m) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_MUL || node->type != GGML_TYPE_F32 || !node->src[0]->view_src || !node->src[1]->view_src || node->src[1]->ne[0] != 1) { return false; }
    const int count = all ? SMIX_ALL : SMIX_SUM;
    int idx[SMIX_ALL];
    ggml_op ops[SMIX_ALL];
    int n = 0;
    for (int j = i; n < count && j < cgraph->n_nodes; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (n > 0 && ggml_cuda_is_view_or_noop(t)) { continue; }
        if ((t->op != GGML_OP_MUL && t->op != GGML_OP_ADD && t->op != GGML_OP_CONCAT) || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) { return false; }
        ops[n]   = t->op;
        idx[n++] = j;
    }
    if (n < count) { return false; }
    m = {};
    m.x = node->src[0];
    m.f = node->src[1];
    m.n_out = all ? SMIX_IN : 1;
    const int64_t width = m.x->ne[0];
    if (!smix_plain(m.x) || !smix_plain(m.f) || m.f->ne[1] != m.x->ne[1]) { return false; }
    int at = 0;
    auto next = [&](ggml_op op) { const ggml_tensor * t = cgraph->nodes[idx[at++]]; return t->op == op ? t : nullptr; };
    const ggml_tensor * joined = nullptr;
    for (int s = 0; s < m.n_out; ++s) {
        const ggml_tensor * sum = nullptr;
        for (int j = 0; j < SMIX_IN; ++j) {
            const ggml_tensor * y = next(GGML_OP_MUL);
            if (!y || !smix_beside(y->src[0], m.x, j * width) || !smix_beside(y->src[1], m.f, s * SMIX_IN + j)) { return false; }
            if (j == 0) { sum = y; continue; }
            const ggml_tensor * both = next(GGML_OP_ADD);
            if (!both || both->src[0] != sum || both->src[1] != y) { return false; }
            sum = both;
        }
        if (!all) { joined = sum; break; }
        const ggml_tensor * y = next(GGML_OP_MUL);
        if (!y) { return false; }
        if (s == 0) {
            m.add  = y->src[0];
            m.back = y->src[1];
            if (!m.back->view_src || !smix_plain(m.add) || !smix_plain(m.back) || !ggml_are_same_shape(m.add, m.x) || !ggml_are_same_shape(m.back, m.f)) { return false; }
        }
        if (y->src[0] != m.add || !smix_beside(y->src[1], m.back, s)) { return false; }
        const ggml_tensor * out = next(GGML_OP_ADD);
        if (!out || out->src[0] != sum || out->src[1] != y) { return false; }
        if (s == 0) { joined = out; continue; }
        const ggml_tensor * c = next(GGML_OP_CONCAT);
        if (!c || c->src[0] != joined || c->src[1] != out || ggml_get_op_params_i32(c, 0) != 0) { return false; }
        joined = c;
    }
    m.dst  = joined;
    m.last = idx[count - 1];
    return ggml_can_fuse_subgraph_ext(cgraph, idx, count, ops, &m.last, 1);
}

static bool smix_find(const ggml_cgraph * cgraph, int i, smix_match & m) {
    static const bool on = !getenv("GGML_CUDA_STREAM_MIX") || atoi(getenv("GGML_CUDA_STREAM_MIX")) != 0;
    return on && (smix_match_at(cgraph, i, true, m) || smix_match_at(cgraph, i, false, m));
}

static int smix_reads(const smix_match & m, const ggml_tensor ** reads) {
    int n = 0;
    for (const ggml_tensor * t : { m.x, m.f, m.add, m.back }) {
        if (t) { reads[n++] = t->view_src ? t->view_src : t; }
    }
    return n;
}

// graph_optimize: what the kernel reads (up to 4 tensors) has to stay until its result is written. The last node of the group, -1: none begins at i
int ggml_cuda_stream_mix_keep_fork(const ggml_cgraph * cgraph, int i, const ggml_tensor ** keep, int * n_keep) {
    smix_match m;
    if (!smix_find(cgraph, i, m)) { return -1; }
    *n_keep = smix_reads(m, keep);
    return m.last;
}

// returns the nodes to skip after i (0: no match)
int ggml_cuda_try_fuse_stream_mix_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    smix_match m;
    if (!ctx.stream_context().concurrent_events.empty() || !smix_find(cgraph, i, m)) { return 0; }   // nodes on several streams at once: one launch would join them
    const ggml_tensor * reads[4];
    for (int k = 0, n = smix_reads(m, reads); k < n; ++k) {
        if (ggml_cuda_tensors_overlap(reads[k], m.dst)) { return 0; }   // the graph was placed without graph_optimize: the single kernels
    }
    auto row = [](const ggml_tensor * t) { return t ? (int64_t) (t->nb[1] / sizeof(float)) : 0; };
    auto data = [](const ggml_tensor * t) { return t ? (const float *) t->data : nullptr; };
    smix_args P = { data(m.x), data(m.f), data(m.add), data(m.back), (float *) m.dst->data, row(m.x), row(m.f), row(m.add), row(m.back), row(m.dst), m.x->ne[1], (int) m.x->ne[0], m.n_out };
    const int block = 256;
    const int64_t grid = P.n_rows * ((P.width + block - 1) / block);
    if (grid > INT32_MAX) { return 0; }
    stream_mix_f32<<<(int) grid, block, 0, ctx.stream()>>>(P);
    static bool said[2] = { false, false };
    if (!said[m.n_out > 1]) {
        said[m.n_out > 1] = true;
        GGML_LOG_INFO("%s: %d streams of %d values, %s in one kernel\n", __func__, SMIX_IN, P.width, m.n_out > 1 ? "mixed with the layer's result" : "their sum");
    }
    return m.last - i;
}
