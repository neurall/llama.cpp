// fork: a gated residual add in one kernel: out = base + x * sigmoid(w . v), with w . v an F32 matvec of one output row (a scalar gate per token).
// The Qwen family's shared-expert gate (qwen4exp, Qwen3.8, Qwen3-Next: ffn_gate_inp_shexp [n_embd, 1], sigmoid, mul into the shared expert's output, add to
// the routed experts' sum) ran as 4 kernels: mmvf [1, nt], sigmoid, mul, add (fuse-why, Qwen4 MTP decode 2026-12-12: 21 such runs a card a graph).
// Matched at the MUL_MAT; any other shape keeps the graph's kernels. GGML_CUDA_GATED_ADD=0 turns it off.
#include "common.cuh"
#include "ggml-impl.h"

#include <cstdlib>

// grid (ceil(N / 256), nt), block 256: each block computes its token's gate (K floats, L2) and writes 256 outputs
static __global__ void gated_add_f32(const float * __restrict__ w, const float * __restrict__ v, int64_t v_nb1, int K,
                                     const float * __restrict__ x, int64_t x_nb1, const float * __restrict__ base, int64_t b_nb1,
                                     float * __restrict__ dst, int64_t d_nb1, int N) {
    const int t = blockIdx.y;
    const float * vt = (const float *) ((const char *) v + t * v_nb1);
    float s = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) { s += w[k] * vt[k]; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { s += ggml_cuda_shfl_xor(s, o, 32); }
    __shared__ float red[32];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (lane == 0) { red[warp] = s; }
    __syncthreads();
    s = 0.0f;
    for (int k = 0; k < (int) blockDim.x / 32; ++k) { s += red[k]; }
    const float g = 1.0f / (1.0f + expf(-s));
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < N) {
        const float xv = ((const float *) ((const char *) x + t * x_nb1))[r];
        const float bv = ((const float *) ((const char *) base + t * b_nb1))[r];
        ((float *) ((char *) dst + t * d_nb1))[r] = bv + xv * g;
    }
}

static bool ga_rows_ok(const ggml_tensor * t, int64_t N, int64_t nt) {   // [N, nt] f32, rows contiguous
    return t->type == GGML_TYPE_F32 && t->ne[0] == N && t->ne[1] == nt && t->ne[2] == 1 && t->ne[3] == 1 && t->nb[0] == sizeof(float);
}

// returns the nodes to skip after i (0: no match)
int ggml_cuda_try_fuse_gated_add_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool on = !getenv("GGML_CUDA_GATED_ADD") || atoi(getenv("GGML_CUDA_GATED_ADD")) != 0;
    const ggml_tensor * mm = cgraph->nodes[i];
    if (!on || mm->op != GGML_OP_MUL_MAT || mm->src[0]->type != GGML_TYPE_F32 || mm->src[1]->type != GGML_TYPE_F32 || mm->ne[0] != 1 ||
        mm->ne[2] != 1 || mm->ne[3] != 1 || !ggml_is_contiguous(mm->src[0]) || mm->src[1]->nb[0] != sizeof(float) || ggml_get_src_scale(mm, 0)) {
        return 0;
    }
    const int64_t nt = mm->ne[1], K = mm->src[0]->ne[0];
    int idx[3];
    for (int k = 0, j = i + 1; k < 3; ++j) {
        if (j >= cgraph->n_nodes) { return 0; }
        if (ggml_cuda_is_view_or_noop(cgraph->nodes[j])) { continue; }
        idx[k++] = j;
    }
    const ggml_tensor * sg  = cgraph->nodes[idx[0]];
    const ggml_tensor * mul = cgraph->nodes[idx[1]];
    const ggml_tensor * add = cgraph->nodes[idx[2]];
    if (sg->op != GGML_OP_UNARY || ggml_get_unary_op(sg) != GGML_UNARY_OP_SIGMOID || sg->src[0] != mm || mul->op != GGML_OP_MUL || add->op != GGML_OP_ADD) {
        return 0;
    }
    const ggml_tensor * x    = mul->src[0] == sg ? mul->src[1] : mul->src[1] == sg ? mul->src[0] : nullptr;
    const ggml_tensor * base = add->src[0] == mul ? add->src[1] : add->src[1] == mul ? add->src[0] : nullptr;
    if (!x || !base || x == sg || base == mul) {
        return 0;
    }
    const int64_t N = x->ne[0];
    if (mm->src[1]->ne[1] != nt || mm->src[1]->ne[0] != K || !ga_rows_ok(x, N, nt) || !ga_rows_ok(base, N, nt) || !ga_rows_ok(mul, N, nt) ||
        !ga_rows_ok(add, N, nt) || N > INT32_MAX || K > INT32_MAX) {
        return 0;
    }
    // the gate, its sigmoid and the product are not written: one reader each, not outputs
    for (const int j : { i, idx[0], idx[1] }) {
        if ((cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, j) != 1) { return 0; }
    }
    // the views skipped between them must not be views of the unwritten nodes read later
    for (int j = i + 1; j < idx[2]; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (j != idx[0] && j != idx[1] && t->view_src && (t->view_src == mm || t->view_src == sg || t->view_src == mul)) { return 0; }
    }
    static bool said = false;
    if (!said) {
        said = true;
        GGML_LOG_WARN("gated add fuse: %s K=%lld N=%lld tokens=%lld: 1 kernel for 4\n", mm->name, (long long) K, (long long) N, (long long) nt);
    }
    gated_add_f32<<<dim3((unsigned) ((N + 255) / 256), (unsigned) nt), 256, 0, ctx.stream()>>>(
        (const float *) mm->src[0]->data, (const float *) mm->src[1]->data, mm->src[1]->nb[1], (int) K,
        (const float *) x->data, x->nb[1], (const float *) base->data, base->nb[1], (float *) add->data, add->nb[1], (int) N);
    CUDA_CHECK(cudaGetLastError());
    return idx[2] - i;
}
