// fork: a GLU (swiglu, geglu) read by a later quantized matvec also writes that matvec's q8_1 input, so its quantize kernel does not run.
// One thread an element, a warp 32 consecutive elements = one q8_1 block (rows a multiple of the matvec's padding, so no padding blocks).
#include "common.cuh"
#include "unary.cuh"
#include "q8-store-fork.cuh"
#include "fusion-fork.cuh"

template <int OP>
static __global__ void glu_q8_fork(const float * x, const float * g, float * dst, const int64_t k, const int64_t n,   // no restrict: dst can be x or g (ggml_op_can_inplace)
                                   const int64_t o0, const int64_t o1, block_q8_1 * __restrict__ q8) {
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;
    if (i >= k) {   // k % 32 == 0: whole warps leave
        return;
    }
    const int64_t j0 = (i / n) * o0 + (i % n);
    const int64_t j1 = (i / n) * o1 + (i % n);
    const float a = x[j0];
    const float v = (OP == 0 ? ggml_cuda_op_silu_single(a) : OP == 1 ? ggml_cuda_op_gelu_single(a) : 1.0f/(1.0f + expf(-a))) * g[j1];
    dst[i] = v;
    q8_store_warp_fork(v, q8 + i / QK8_1, threadIdx.x % 32);
}

void * ggml_cuda_q8_producer_slot_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int first, int last, const ggml_tensor * out, int * ne_pad_out,
                                       bool ids_reader);   // fusion.cu

// node i: a GLU whose output a later quantized matvec reads. Returns -1 when it ran here (the node is done), 0 when not taken.
// GGML_CUDA_GLU_Q8=0 turns it off.
int ggml_cuda_try_glu_q8_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool on = !getenv("GGML_CUDA_GLU_Q8") || atoi(getenv("GGML_CUDA_GLU_Q8")) != 0;
    const ggml_tensor * dst = cgraph->nodes[i];
    if (!on || dst->op != GGML_OP_GLU) {
        return 0;
    }
    const ggml_glu_op gop = ggml_get_glu_op(dst);
    if (gop != GGML_GLU_OP_SWIGLU && gop != GGML_GLU_OP_GEGLU) {
        return 0;
    }
    const ggml_tensor * src0 = dst->src[0], * src1 = dst->src[1];
    const int64_t nc = dst->ne[0];
    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || (src1 && src1->type != GGML_TYPE_F32) || !ggml_is_contiguous(dst) ||
            !ggml_is_contiguous_1(src0) || src0->nb[0] != sizeof(float) || (src1 && (!ggml_is_contiguous_1(src1) || src1->nb[0] != sizeof(float))) ||
            nc % MATRIX_ROW_PADDING != 0 || ggml_nrows(dst) != ggml_nrows(src0)) {
        return 0;
    }
    int ne_pad = 0;
    void * slot = ggml_cuda_q8_producer_slot_fork(ctx, cgraph, i, i, dst, &ne_pad, false);
    if (slot == nullptr) {
        return 0;
    }
    GGML_ASSERT(ne_pad == nc);
    const int32_t swapped = ((const int32_t *) dst->op_params)[1];
    const float * x = (const float *) src0->data;
    const float * g = src1 ? (const float *) src1->data : x;
    if (!src1) { x += swapped ? nc : 0; g += swapped ? 0 : nc; }
    const int64_t o0 = src0->nb[1] / sizeof(float), o1 = (src1 ? src1->nb[1] : src0->nb[1]) / sizeof(float);
    const int64_t k = ggml_nelements(dst);
    const int nb = (int) ((k + 255) / 256);
    if (gop == GGML_GLU_OP_SWIGLU) {
        glu_q8_fork<0><<<nb, 256, 0, ctx.stream()>>>(x, g, (float *) dst->data, k, nc, o0, o1, (block_q8_1 *) slot);
    } else {
        glu_q8_fork<1><<<nb, 256, 0, ctx.stream()>>>(x, g, (float *) dst->data, k, nc, o0, o1, (block_q8_1 *) slot);
    }
    CUDA_CHECK(cudaGetLastError());
    g_q8r_revive.device = -1;   // one node, nothing skipped after it: the claim stands (a stale revive would re-claim it after later writes)
    return -1;
}

// node i: UNARY (silu, sigmoid) whose output only the MUL at i + 1 reads (the caller checked the pair fuses), the MUL read by a later quantized matvec:
// one kernel writes the MUL's f32 output and the matvec's q8_1 (attention output gate). Returns 1 (the MUL is done too) or 0. GGML_CUDA_UNARY_MUL_Q8=0: off.
int ggml_cuda_try_unary_mul_q8_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool on = !getenv("GGML_CUDA_UNARY_MUL_Q8") || atoi(getenv("GGML_CUDA_UNARY_MUL_Q8")) != 0;
    const ggml_tensor * u = cgraph->nodes[i], * mul = cgraph->nodes[i + 1];
    const int uop = ggml_get_unary_op(u);
    if (!on || (uop != GGML_UNARY_OP_SILU && uop != GGML_UNARY_OP_SIGMOID)) {
        return 0;
    }
    const ggml_tensor * x = u->src[0], * g = mul->src[0] == u ? mul->src[1] : mul->src[0];
    // rows of ne[0] floats at one stride (nb[1]) through every higher dim: a 3D view of heads, like the per-head gate of a packed q/gate projection
    // (upstream #35118 dropped its cont: [head, n_head, tokens] read in place), is rows of a head at the packed stride
    const auto rows_1 = [](const ggml_tensor * t) {
        return t->nb[0] == sizeof(float) && t->nb[2] == t->ne[1] * t->nb[1] && t->nb[3] == t->ne[2] * t->nb[2];
    };
    // the q8_1 slot is looked up on the rows the reading matvec takes: a 3D MUL reshaped to 2D behind it is read as rows of ne[0]*ne[1] (one token
    // in decode: [head, n_head, 1], so the shape alone does not tell), the row length its src1 has
    ggml_tensor flat = *mul;
    for (int k = i + 2; k < cgraph->n_nodes && k <= i + 64; ++k) {
        const ggml_tensor * b = cgraph->nodes[k]->op == GGML_OP_MUL_MAT ? cgraph->nodes[k]->src[1] : nullptr;
        if (b && b->data == mul->data && ggml_nbytes(b) == ggml_nbytes(mul) && b->ne[0] != mul->ne[0] && b->ne[0] % mul->ne[0] == 0) {
            flat.ne[0] = b->ne[0]; flat.ne[1] = ggml_nelements(mul) / b->ne[0]; flat.ne[2] = flat.ne[3] = 1;
            flat.nb[1] = flat.ne[0] * sizeof(float); flat.nb[2] = flat.nb[3] = flat.nb[1] * flat.ne[1];
            break;
        }
    }
    const int64_t nc = flat.ne[0], n = x->ne[0];
    if (x->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) ||
            !rows_1(x) || !rows_1(g) || !ggml_are_same_shape(x, g) || !ggml_are_same_shape(x, mul) || nc % MATRIX_ROW_PADDING != 0) {
        return 0;
    }
    int ne_pad = 0;
    void * slot = ggml_cuda_q8_producer_slot_fork(ctx, cgraph, i, i + 1, &flat, &ne_pad, false);
    if (slot == nullptr) {
        return 0;
    }
    GGML_ASSERT(ne_pad == nc);
    const int64_t k = ggml_nelements(mul), o0 = x->nb[1] / sizeof(float), o1 = g->nb[1] / sizeof(float);
    const int nb = (int) ((k + 255) / 256);
    if (uop == GGML_UNARY_OP_SILU) {
        glu_q8_fork<0><<<nb, 256, 0, ctx.stream()>>>((const float *) x->data, (const float *) g->data, (float *) mul->data, k, n, o0, o1, (block_q8_1 *) slot);
    } else {
        glu_q8_fork<2><<<nb, 256, 0, ctx.stream()>>>((const float *) x->data, (const float *) g->data, (float *) mul->data, k, n, o0, o1, (block_q8_1 *) slot);
    }
    CUDA_CHECK(cudaGetLastError());
    return 1;   // the node loop marks the MUL written (drops the claim), then revives it (ggml_cuda_q8_revive_fork)
}

// fork: the mean of kp gathered rows per output row: out[n, d] = (sum_i src0[ids[n*kp + i], d]) * s + b. Grid (n, ceil(D / 128)), block 128
template <typename T>
static __global__ void pool_mean_rows_fork(const T * __restrict__ src0, const size_t nb01, const int32_t * __restrict__ ids, const int kp,
                                           float * __restrict__ dst, const int64_t D, const float s, const float b) {
    const int n = blockIdx.x;
    const int64_t d = (int64_t) blockIdx.y*blockDim.x + threadIdx.x;
    if (d >= D) { return; }
    float acc = 0.0f;
    for (int i = 0; i < kp; ++i) {
        acc += (float) ((const T *) ((const char *) src0 + (int64_t) ids[n*kp + i]*nb01))[d];
    }
    dst[n*D + d] = acc*s + b;
}

// the view chain of t reaches r (t is r or a view of a view ... of r)
static bool pm_reaches(const ggml_tensor * t, const ggml_tensor * r) {
    while (t && t != r) { t = t->view_src == r ? r : (ggml_cuda_is_view_or_noop(t) ? t->src[0] : nullptr); }
    return t == r;
}

// node i: GET_ROWS [D, kp*n] of a 2-D f16/f32 table, then (views of it as kp slices) CONT(slice 0), ADD(prev, slice j) for j = 1..kp-1, SCALE: the pool mean
// of the indexer's raw keys (qwen4exp, glm5-next pools). One kernel writes the SCALE's output; the gathered rows and the partial sums are not written.
// Returns the nodes to skip, 0 when not taken. GGML_CUDA_POOL_MEAN=0 turns it off.
// GGML_CUDA_POOL_MEAN_WHY=1: log the line of the first reject of a gather that has the pool's shape (dev)
static int pm_no_fork(int line, const ggml_tensor * gr) {
    static const bool why = getenv("GGML_CUDA_POOL_MEAN_WHY") != nullptr;
    static int said = 0;
    if (why && said < 400) { ++said; GGML_LOG_WARN("pool-mean: rejected at glu-q8-fork.cu:%d gather [%lld,%lld] src0 %s [%lld,%lld,%lld] ids [%lld] nxt %s\n", line, (long long) gr->ne[0], (long long) gr->ne[1], ggml_type_name(gr->src[0]->type), (long long) gr->src[0]->ne[0], (long long) gr->src[0]->ne[1], (long long) gr->src[0]->ne[2], (long long) gr->src[1]->ne[0], gr->view_src ? "view" : "-"); }
    return 0;
}

int ggml_cuda_try_pool_mean_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool on = !getenv("GGML_CUDA_POOL_MEAN") || atoi(getenv("GGML_CUDA_POOL_MEAN")) != 0;
    const ggml_tensor * gr = cgraph->nodes[i];
    if (!on || gr->op != GGML_OP_GET_ROWS) {
        return 0;
    }
    const ggml_tensor * src0 = gr->src[0], * ids = gr->src[1];
    if ((src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_F32) || ids->type != GGML_TYPE_I32 || gr->type != GGML_TYPE_F32 || !ggml_is_contiguous(gr) ||
            src0->nb[0] != ggml_type_size(src0->type) || src0->ne[2] != 1 || src0->ne[3] != 1 || ggml_nrows(ids) != 1 || ids->nb[0] != sizeof(int32_t) ||
            gr->ne[1] != ids->ne[0] || ggml_nrows(gr) != gr->ne[1]) {
        return pm_no_fork(__LINE__, gr);
    }
    const int64_t D = gr->ne[0];
    // the chain: the non-view nodes after the gather, in order
    const ggml_tensor * prev = nullptr;
    int kp = 0, last = -1;
    int64_t n_out = 0;
    for (int j = i + 1; j < cgraph->n_nodes && j <= i + 64; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(t)) { continue; }
        // slice kp: a view of the gather holding rows kp, kp + K, ... (K = the pool size, known at the end): offset kp rows, row stride a multiple of a row
        const auto slice_ok = [&](const ggml_tensor * v, int at) {
            return v && v->type == GGML_TYPE_F32 && pm_reaches(v, gr) && v->data == (const char *) gr->data + (size_t) at*gr->nb[1] &&
                   v->ne[0] == D && v->nb[0] == sizeof(float) && v->ne[2] == 1 && v->ne[3] == 1;
        };
        if (kp == 0) {
            if (t->op != GGML_OP_CONT || !slice_ok(t->src[0], 0) || t->type != GGML_TYPE_F32) { return pm_no_fork(__LINE__, gr); }
            n_out = t->ne[1]; prev = t; kp = 1;
        } else if (t->op == GGML_OP_ADD && t->src[0] == prev && slice_ok(t->src[1], kp) && ggml_are_same_shape(t, prev) && ggml_is_contiguous(t)) {
            prev = t; ++kp;
        } else if (t->op == GGML_OP_SCALE && (t->src[0] == prev || (t->src[0]->op == GGML_OP_RESHAPE && t->src[0]->src[0] == prev && ggml_is_contiguous(prev))) && kp > 1 && ggml_is_contiguous(t) && t->type == GGML_TYPE_F32) {
            prev = t; last = j;
            break;
        } else {
            if (getenv("GGML_CUDA_POOL_MEAN_WHY") && gr->ne[0] == 128) {
                GGML_LOG_WARN("pool-mean: chain break at node +%d kp=%d op %s name %s src0==prev %d (src0 %s %s prev %s %s) src1 op %s data-ok %d same-shape %d contig %d\n", j - i, kp, ggml_op_name(t->op), t->name, (int) (t->src[0] == prev), ggml_op_name(t->src[0]->op), t->src[0]->name, ggml_op_name(prev->op), prev->name,
                              t->src[1] ? ggml_op_name(t->src[1]->op) : "-", t->src[1] ? (int) (t->src[1]->data == (const char *) gr->data + (size_t) kp*gr->nb[1]) : -1, (int) ggml_are_same_shape(t, prev), (int) ggml_is_contiguous(t));
            }
            return pm_no_fork(__LINE__, gr);
        }
    }
    if (last < 0 || n_out*kp != gr->ne[1]) {
        return pm_no_fork(__LINE__, gr);
    }
    // every slice is rows j, j + kp, ...: row stride kp rows; nothing else reads the gather or the partial sums
    for (int j = i + 1; j <= last; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_ADD && t->src[1]->nb[1] != (size_t) kp*gr->nb[1]) { return pm_no_fork(__LINE__, gr); }
        if (t->op == GGML_OP_CONT && t->src[0]->nb[1] != (size_t) kp*gr->nb[1]) { return pm_no_fork(__LINE__, gr); }
        if (j < last && !ggml_cuda_is_view_or_noop(t) && (ggml_node_get_use_count(cgraph, j) != 1 || (t->flags & GGML_TENSOR_FLAG_OUTPUT))) { return pm_no_fork(__LINE__, gr); }
    }
    for (int j = last + 1; j < cgraph->n_nodes; ++j) {   // no later node reads the gather (or a view of it)
        for (int s = 0; s < GGML_MAX_SRC && cgraph->nodes[j]->src[s]; ++s) {
            if (pm_reaches(cgraph->nodes[j]->src[s], gr)) { return pm_no_fork(__LINE__, gr); }
        }
    }
    if (gr->flags & GGML_TENSOR_FLAG_OUTPUT) { return pm_no_fork(__LINE__, gr); }
    float sc, bi;
    memcpy(&sc, (const float *) prev->op_params + 0, sizeof(float));
    memcpy(&bi, (const float *) prev->op_params + 1, sizeof(float));
    const dim3 grid((unsigned) n_out, (unsigned) ((D + 127) / 128));
    if (src0->type == GGML_TYPE_F16) {
        pool_mean_rows_fork<half><<<grid, 128, 0, ctx.stream()>>>((const half *) src0->data, src0->nb[1], (const int32_t *) ids->data, kp, (float *) prev->data, D, sc, bi);
    } else {
        pool_mean_rows_fork<float><<<grid, 128, 0, ctx.stream()>>>((const float *) src0->data, src0->nb[1], (const int32_t *) ids->data, kp, (float *) prev->data, D, sc, bi);
    }
    CUDA_CHECK(cudaGetLastError());
    static bool said = false;
    if (!said) { said = true; GGML_LOG_WARN("pool mean fuse: %s D=%lld pools=%lld kp=%d: 1 kernel for %d\n", gr->name, (long long) D, (long long) n_out, kp, kp + 2); }
    return last - i;
}

// fork: get_rows (an embedding row, f16 or f32) read by a later quantized matvec also writes that matvec's q8_1 input. Grid (rows, ne00 / 256).
template <typename T>
static __global__ void get_rows_q8_fork(const T * __restrict__ src0, const size_t nb01, const int32_t * __restrict__ ids, const int64_t s10,
                                        float * __restrict__ dst, const int64_t ne00, block_q8_1 * __restrict__ q8) {
    const int r = blockIdx.x;
    const int64_t c = int64_t(blockIdx.y)*blockDim.x + threadIdx.x;   // ne00 % 256 == 0
    const T * row = (const T *) ((const char *) src0 + (int64_t) ids[r*s10]*nb01);
    const float v = (float) row[c];
    dst[r*ne00 + c] = v;
    q8_store_warp_fork(v, q8 + (r*ne00 + c) / QK8_1, threadIdx.x % 32);
}

// node i: GET_ROWS of a 2-D f16/f32 table with a 1-D id list into a contiguous f32 output that a later quantized matvec reads.
// Returns -1 when it ran here, 0 when not taken. GGML_CUDA_GETROWS_Q8=0 turns it off.
int ggml_cuda_try_get_rows_q8_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool on = !getenv("GGML_CUDA_GETROWS_Q8") || atoi(getenv("GGML_CUDA_GETROWS_Q8")) != 0;
    const ggml_tensor * dst = cgraph->nodes[i];
    if (!on || dst->op != GGML_OP_GET_ROWS) {
        return 0;
    }
    const ggml_tensor * src0 = dst->src[0], * src1 = dst->src[1];
    if ((src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_F32) || src1->type != GGML_TYPE_I32 || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
            src0->nb[0] != ggml_type_size(src0->type) || src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            dst->ne[0] % MATRIX_ROW_PADDING != 0 || dst->ne[1] != src1->ne[0] || ggml_nrows(dst) != src1->ne[0]) {
        return 0;
    }
    int ne_pad = 0;
    void * slot = ggml_cuda_q8_producer_slot_fork(ctx, cgraph, i, i, dst, &ne_pad, false);
    if (slot == nullptr) {
        return 0;
    }
    GGML_ASSERT(ne_pad == dst->ne[0]);
    const dim3 grid((unsigned) src1->ne[0], (unsigned) (dst->ne[0] / 256));
    const int64_t s10 = src1->nb[0] / sizeof(int32_t);
    if (src0->type == GGML_TYPE_F16) {
        get_rows_q8_fork<half><<<grid, 256, 0, ctx.stream()>>>((const half *) src0->data, src0->nb[1], (const int32_t *) src1->data, s10, (float *) dst->data, dst->ne[0],
                                                               (block_q8_1 *) slot);
    } else {
        get_rows_q8_fork<float><<<grid, 256, 0, ctx.stream()>>>((const float *) src0->data, src0->nb[1], (const int32_t *) src1->data, s10, (float *) dst->data, dst->ne[0],
                                                                (block_q8_1 *) slot);
    }
    CUDA_CHECK(cudaGetLastError());
    g_q8r_revive.device = -1;   // one node, nothing skipped after it: the claim stands (a stale revive would re-claim it after later writes)
    return -1;
}
