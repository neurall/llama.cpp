// fork: a GLU (swiglu, geglu) read by a later quantized matvec also writes that matvec's q8_1 input, so its quantize kernel does not run.
// One thread an element, a warp 32 consecutive elements = one q8_1 block (rows a multiple of the matvec's padding, so no padding blocks).
#include "common.cuh"
#include "unary.cuh"
#include "q8-store-fork.cuh"
#include "fusion-fork.cuh"

template <int OP>
static __global__ void glu_q8_fork(const float * __restrict__ x, const float * __restrict__ g, float * __restrict__ dst, const int64_t k, const int64_t n,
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
    const int64_t nc = mul->ne[0];
    if (x->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) ||
            !ggml_is_contiguous_1(x) || x->nb[0] != sizeof(float) || !ggml_is_contiguous_1(g) || g->nb[0] != sizeof(float) ||
            !ggml_are_same_shape(x, g) || !ggml_are_same_shape(x, mul) || x->ne[0] != nc || nc % MATRIX_ROW_PADDING != 0) {
        return 0;
    }
    int ne_pad = 0;
    void * slot = ggml_cuda_q8_producer_slot_fork(ctx, cgraph, i, i + 1, mul, &ne_pad, false);
    if (slot == nullptr) {
        return 0;
    }
    GGML_ASSERT(ne_pad == nc);
    const int64_t k = ggml_nelements(mul), o0 = x->nb[1] / sizeof(float), o1 = g->nb[1] / sizeof(float);
    const int nb = (int) ((k + 255) / 256);
    if (uop == GGML_UNARY_OP_SILU) {
        glu_q8_fork<0><<<nb, 256, 0, ctx.stream()>>>((const float *) x->data, (const float *) g->data, (float *) mul->data, k, nc, o0, o1, (block_q8_1 *) slot);
    } else {
        glu_q8_fork<2><<<nb, 256, 0, ctx.stream()>>>((const float *) x->data, (const float *) g->data, (float *) mul->data, k, nc, o0, o1, (block_q8_1 *) slot);
    }
    CUDA_CHECK(cudaGetLastError());
    return 1;   // the node loop marks the MUL written (drops the claim), then revives it (ggml_cuda_q8_revive_fork)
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
