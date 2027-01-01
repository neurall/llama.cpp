// fork: a gated residual add in one kernel: out = base + x * f(w . v), with w . v an F32 matvec of 1 to 8 output rows (gates tiled over x's rows),
// f one of sigmoid, silu, gelu, tanh, relu, exp, softplus; without the add the chain ends at the product.
// The Qwen family's shared-expert gate (qwen4exp, Qwen3.8, Qwen3-Next: ffn_gate_inp_shexp [n_embd, 1], sigmoid, mul into the shared expert's output, add to
// the routed experts' sum) ran as 4 kernels: mmvf [1, nt], sigmoid, mul, add (fuse-why, Qwen4 MTP decode 2026-12-12: 21 such runs a card a graph).
// Matched at the MUL_MAT; any other shape keeps the graph's kernels. GGML_CUDA_GATED_ADD=0 turns it off.
#include "common.cuh"
#include "common-context.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"   // ggml_cuda_cast (f16 / bf16 gate weights)
#include "ggml-impl.h"
#include "vecdotq.cuh"   // get_int_b2 / get_int_b4, ggml_cuda_dp4a (the folded down matvec)
#include "quantize.cuh"
#include "fusion-fork.cuh"   // ggml_cuda_q8_reuse_fork

#include <cstdlib>

constexpr int GA_MAX_G = 8;   // gate rows: the MUL tiles them over x's rows (ggml broadcast), row r reads gate r % G

static __device__ __forceinline__ float ga_unary(int op, float v) {
    switch (op) {
        case GGML_UNARY_OP_SIGMOID: return 1.0f / (1.0f + expf(-v));
        case GGML_UNARY_OP_SILU:    return v / (1.0f + expf(-v));
        case GGML_UNARY_OP_GELU:    return 0.5f * v * (1.0f + tanhf(0.7978845608f * v * (1.0f + 0.044715f * v * v)));
        case GGML_UNARY_OP_TANH:    return tanhf(v);
        case GGML_UNARY_OP_RELU:    return fmaxf(v, 0.0f);
        case GGML_UNARY_OP_EXP:     return expf(v);
        default:                    return v > 20.0f ? v : log1pf(expf(v));   // GGML_UNARY_OP_SOFTPLUS
    }
}

static bool ga_unary_ok(ggml_unary_op op) {
    return op == GGML_UNARY_OP_SIGMOID || op == GGML_UNARY_OP_SILU || op == GGML_UNARY_OP_GELU || op == GGML_UNARY_OP_TANH ||
           op == GGML_UNARY_OP_RELU || op == GGML_UNARY_OP_EXP || op == GGML_UNARY_OP_SOFTPLUS;
}

// grid (ceil(N / 256), nt), block 256: each block computes its token's G gates (G x K floats, L2) and writes 256 outputs; base null: no add
// fork: the base as the routed experts' weighted sum (moe_weighted_reduction's math, deferred into this kernel): ex [N, n_exp, nt], exw/exs [n_exp, nt]
struct ga_wr_fork { const float * ex = nullptr; const float * exs = nullptr; const float * exw = nullptr; int n_exp = 0; const void * dst = nullptr; };
static thread_local ga_wr_fork g_ga_wr;
static thread_local bool g_ga_dry = false;   // match only: the reduction's look-ahead asks whether the chain at a node fuses
// what the last dry match found (the folded down matvec reads it: its product must be the chain's x)
struct ga_info_fork { const ggml_tensor * mm = nullptr, * sg = nullptr, * x = nullptr, * base = nullptr, * out = nullptr; int last = 0; int64_t G = 0, K = 0, N = 0, nt = 0; };
static thread_local ga_info_fork g_ga_info;

static thread_local std::vector<int> g_ga_wr_nodes;   // the reduction's nodes that read the experts' rows and weights
extern std::vector<int> g_stream_also_fork;            // ggml-cuda.cu: the stream note of the launch under way

void ggml_cuda_gated_add_defer_wr_fork(const float * ex, const float * exs, const float * exw, int n_exp, const void * dst, std::vector<int> nodes) {
    g_ga_wr = { ex, exs, exw, n_exp, dst };
    g_ga_wr_nodes = std::move(nodes);
}

// the deferred weighted sum when base is it: the launch that takes it computes it (the reduction never ran) and reads what the reduction's nodes name
static thread_local std::pair<ga_wr_fork, std::vector<int>> g_ga_taken;   // test: the sum taken last, for a launch that runs a second time (touch-check-fork.h)
void ggml_cuda_gated_add_again_fork() { g_ga_wr = g_ga_taken.first; g_ga_wr_nodes = g_ga_taken.second; }

static ga_wr_fork ga_take_wr(const ggml_tensor * base) {
    ga_wr_fork wr;
    if (g_ga_wr.dst && base && base->data == g_ga_wr.dst) {
        std::swap(wr, g_ga_wr);
        g_stream_also_fork = std::move(g_ga_wr_nodes);
        g_ga_taken = { wr, g_stream_also_fork };
    }
    return wr;
}

template <typename W>   // the gate weights: f32, f16 or bf16 (Qwen3.8's shared-expert gate is bf16)
static __global__ void gated_add_f32(const W * __restrict__ w, int64_t w_nb1, int G, int op, const float * __restrict__ v, int64_t v_nb1, int K,
                                     const float * __restrict__ x, int64_t x_nb1, const float * __restrict__ base, int64_t b_nb1,
                                     float * __restrict__ dst, int64_t d_nb1, int N, const ga_wr_fork wr) {
    const int t = blockIdx.y;
    const float * vt = (const float *) ((const char *) v + t * v_nb1);
    __shared__ float red[32][GA_MAX_G];
    __shared__ float gate[GA_MAX_G];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int gi = 0; gi < G; ++gi) {
        const W * wg = (const W *) ((const char *) w + gi * w_nb1);
        float s = 0.0f;
        for (int k = threadIdx.x; k < K; k += blockDim.x) { s += ggml_cuda_cast<float>(wg[k]) * vt[k]; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { s += ggml_cuda_shfl_xor(s, o, 32); }
        if (lane == 0) { red[warp][gi] = s; }
    }
    __syncthreads();
    if (threadIdx.x < G) {
        float s = 0.0f;
        for (int k = 0; k < (int) blockDim.x / 32; ++k) { s += red[k][threadIdx.x]; }
        gate[threadIdx.x] = ga_unary(op, s);
    }
    __syncthreads();
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < N) {
        const float xv = ((const float *) ((const char *) x + t * x_nb1))[r] * gate[r % G];
        float b = 0.0f;
        if (wr.ex) {
            for (int e = 0; e < wr.n_exp; ++e) {
                const int64_t row = (int64_t) t * wr.n_exp + e;
                b += (wr.ex[row * N + r] * (wr.exs ? wr.exs[row] : 1.0f)) * wr.exw[row];
            }
        } else if (base) {
            b = ((const float *) ((const char *) base + t * b_nb1))[r];
        }
        ((float *) ((char *) dst + t * d_nb1))[r] = b + xv;
    }
}

static bool ga_rows_ok(const ggml_tensor * t, int64_t N, int64_t nt) {   // [N, nt] f32, rows contiguous
    return t->type == GGML_TYPE_F32 && t->ne[0] == N && t->ne[1] == nt && t->ne[2] == 1 && t->ne[3] == 1 && t->nb[0] == sizeof(float);
}

// returns the nodes to skip after i (0: no match)
int ggml_cuda_try_fuse_gated_add_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool on = !getenv("GGML_CUDA_GATED_ADD") || atoi(getenv("GGML_CUDA_GATED_ADD")) != 0;
    const ggml_tensor * mm = cgraph->nodes[i];
    if (!on || mm->op != GGML_OP_MUL_MAT || (mm->src[0]->type != GGML_TYPE_F32 && mm->src[0]->type != GGML_TYPE_F16 && mm->src[0]->type != GGML_TYPE_BF16) ||
        mm->src[1]->type != GGML_TYPE_F32 || mm->ne[0] < 1 || mm->ne[0] > GA_MAX_G ||
        mm->ne[2] != 1 || mm->ne[3] != 1 || !ggml_is_contiguous(mm->src[0]) || mm->src[1]->nb[0] != sizeof(float) || ggml_get_src_scale(mm, 0)) {
        return 0;
    }
    const int64_t nt = mm->ne[1], K = mm->src[0]->ne[0], G = mm->ne[0];
    int idx[3] = { -1, -1, -1 };
    for (int k = 0, j = i + 1; k < 3 && j < cgraph->n_nodes; ++j) {
        if (ggml_cuda_is_view_or_noop(cgraph->nodes[j])) { continue; }
        idx[k++] = j;
    }
    if (idx[1] < 0) { return 0; }
    const ggml_tensor * sg  = cgraph->nodes[idx[0]];
    const ggml_tensor * mul = cgraph->nodes[idx[1]];
    if (sg->op != GGML_OP_UNARY || !ga_unary_ok(ggml_get_unary_op(sg)) || sg->src[0] != mm || mul->op != GGML_OP_MUL) {
        return 0;
    }
    const ggml_tensor * x = mul->src[0] == sg ? mul->src[1] : mul->src[1] == sg ? mul->src[0] : nullptr;
    if (!x || x == sg) {
        return 0;
    }
    // the add after it is taken when it reads the product (else the chain ends at the product, which is then written)
    const ggml_tensor * add  = idx[2] >= 0 ? cgraph->nodes[idx[2]] : nullptr;
    const ggml_tensor * base = add && add->op == GGML_OP_ADD ? (add->src[0] == mul ? add->src[1] : add->src[1] == mul ? add->src[0] : nullptr) : nullptr;
    if (!base || base == mul || ggml_node_get_use_count(cgraph, idx[1]) != 1 || (mul->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        add = nullptr; base = nullptr;
    }
    const ggml_tensor * out = add ? add : mul;
    const int last = add ? idx[2] : idx[1];
    const int64_t N = x->ne[0];
    if (mm->src[1]->ne[1] != nt || mm->src[1]->ne[0] != K || !ga_rows_ok(x, N, nt) || (base && !ga_rows_ok(base, N, nt)) || !ga_rows_ok(mul, N, nt) ||
        !ga_rows_ok(out, N, nt) || N > INT32_MAX || K > INT32_MAX || N % G != 0 || sg->ne[0] != G) {
        return 0;
    }
    // the gate and its activation are not written (the product neither when the add is taken): one reader each, not outputs
    for (const int j : { i, idx[0] }) {
        if ((cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, j) != 1) { return 0; }
    }
    // the views skipped between them must not be views of the unwritten nodes read later
    for (int j = i + 1; j < last; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (j != idx[0] && j != idx[1] && t->view_src && (t->view_src == mm || t->view_src == sg || (add && t->view_src == mul))) { return 0; }
    }
    if (g_ga_dry) {
        g_ga_info = { mm, sg, x, base, out, last, G, K, N, nt };
        return last - i;
    }
    const ga_wr_fork wr = ga_take_wr(base);
    static bool said = false;
    if (!said) {
        said = true;
        GGML_LOG_WARN("gated add fuse: %s K=%lld N=%lld gates=%lld %s tokens=%lld: 1 kernel for %d\n", mm->name, (long long) K, (long long) N, (long long) G,
                      ggml_unary_op_name(ggml_get_unary_op(sg)), (long long) nt, add ? 4 : 3);
    }
    const auto launch = [&](auto kernel, const auto * w) {
        kernel<<<dim3((unsigned) ((N + 255) / 256), (unsigned) nt), 256, 0, ctx.stream()>>>(
            w, mm->src[0]->nb[1], (int) G, (int) ggml_get_unary_op(sg), (const float *) mm->src[1]->data, mm->src[1]->nb[1], (int) K,
            (const float *) x->data, x->nb[1], base ? (const float *) base->data : nullptr, base ? base->nb[1] : 0, (float *) out->data, out->nb[1], (int) N, wr);
    };
    switch (mm->src[0]->type) {
        case GGML_TYPE_F16:  launch(gated_add_f32<half>,          (const half *)          mm->src[0]->data); break;
        case GGML_TYPE_BF16: launch(gated_add_f32<nv_bfloat16>,   (const nv_bfloat16 *)   mm->src[0]->data); break;
        default:             launch(gated_add_f32<float>,         (const float *)         mm->src[0]->data); break;
    }
    CUDA_CHECK(cudaGetLastError());
    return last - i;
}

// fork: would the gated add chain at node k fuse with its add reading base? Returns its add's node index or -1 (no launch)
int ggml_cuda_gated_add_probe_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int k, const ggml_tensor * base) {
    g_ga_dry = true;
    const int n = ggml_cuda_try_fuse_gated_add_fork(ctx, cgraph, k);
    g_ga_dry = false;
    if (n <= 0) { return -1; }
    const ggml_tensor * add = cgraph->nodes[k + n];
    return add->op == GGML_OP_ADD && (add->src[0] == base || add->src[1] == base) ? k + n : -1;
}

// fork: the shared expert's down matvec (Q8_0 weights [512, N] times the q8_1 copy of its SwiGLU output, one token) folded into the gated add kernel:
// out = base + (down . act) * f(w . v). The down matvec was a launch of its own (~10 us a layer, Qwen4 decode, one launch beside the gate matvec's chain);
// here a block of 128 threads computes the gate (as above) and 8 rows of the down matvec (16 lanes a row, a lane a 32-value block), and writes the sum.
// One to 4 tokens (a draft's verify call), blockIdx.y the token.
// Matched at the down matvec: its only reader is the chain's MUL, the nodes between are views, the chain fuses as above. GGML_CUDA_GATED_ADD_DOWN=0 turns it off.
constexpr int GAD_NB = 16;   // q8_0 blocks a row: K = 512

// A block of 256 threads takes GAD_ROWS rows: 64 blocks for N = 2048 (32 left most SMs idle and lost 2 o/s on Qwen4 decode). 16 lanes a row,
// GAD_ROWS / 16 rows a thread, the gate matvec once a block. The down sums go to shared memory; then every warp takes experts of the deferred
// routed sum for all GAD_ROWS rows (lane = row: coalesced reads), and one warp adds base + down * gate.
constexpr int GAD_ROWS = 32;
constexpr int GAD_THREADS = 256;

template <typename W>
static __global__ void __launch_bounds__(GAD_THREADS) gated_add_down_q8_0(const block_q8_0 * __restrict__ dw, int64_t dw_nb1_blocks, const block_q8_1 * __restrict__ y, int64_t y_row_blocks,
                                           const W * __restrict__ w, int64_t w_nb1, int G, int op, const float * __restrict__ v, int64_t v_nb1, int K,
                                           const float * __restrict__ base, int64_t b_nb1, float * __restrict__ dst, int64_t d_nb1, int N, const ga_wr_fork wr) {
    static_assert(GAD_ROWS == 32, "the last step maps lane to row");
    constexpr int NW = GAD_THREADS / 32, PASSES = GAD_ROWS / (GAD_THREADS / 16);
    const int t = blockIdx.y;
    v    = (const float *) ((const char *) v + t * v_nb1);
    y   += t * y_row_blocks;
    base = (const float *) ((const char *) base + t * b_nb1);
    dst  = (float *) ((char *) dst + t * d_nb1);
    __shared__ float red[NW][GA_MAX_G];
    __shared__ float gate[GA_MAX_G];
    __shared__ float down[GAD_ROWS];
    __shared__ float part[NW][GAD_ROWS];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int r0 = blockIdx.x * GAD_ROWS;
    // the down matvec: pass p, row r, lane l of 16 takes block l
    const int b = lane % 16;
#pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int lr = p * (GAD_THREADS / 16) + warp * 2 + lane / 16;
        const int r = r0 + lr;
        float sum = 0.0f;
        if (r < N) {
            const block_q8_0 * wb = dw + (int64_t) r * dw_nb1_blocks + b;
            const block_q8_1 * yb = y + b;
            int sumi = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) { sumi = ggml_cuda_dp4a(get_int_b2(wb->qs, i), get_int_b4(yb->qs, i), sumi); }
            sum = (float) wb->d * (float) __low2half(yb->ds) * (float) sumi;
        }
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) { sum += ggml_cuda_shfl_xor(sum, o, 32); }
        if (b == 0) { down[lr] = sum; }
    }
    for (int gi = 0; gi < G; ++gi) {
        const W * wg = (const W *) ((const char *) w + gi * w_nb1);
        float s = 0.0f;
        for (int k = threadIdx.x; k < K; k += GAD_THREADS) { s += ggml_cuda_cast<float>(wg[k]) * v[k]; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { s += ggml_cuda_shfl_xor(s, o, 32); }
        if (lane == 0) { red[warp][gi] = s; }
    }
    // the deferred routed sum: warp takes experts warp, warp + NW, ..., lane takes row r0 + lane
    const int r = r0 + lane;
    float bs = 0.0f;
    if (r < N) {
        if (wr.ex) {
            for (int e = warp; e < wr.n_exp; e += NW) {
                const int64_t row = (int64_t) t * wr.n_exp + e;
                bs += (wr.ex[row * N + r] * (wr.exs ? wr.exs[row] : 1.0f)) * wr.exw[row];
            }
        } else if (base && warp == 0) {
            bs = base[r];
        }
    }
    part[warp][lane] = bs;
    __syncthreads();
    if (threadIdx.x < G) {
        float s = 0.0f;
        for (int k = 0; k < NW; ++k) { s += red[k][threadIdx.x]; }
        gate[threadIdx.x] = ga_unary(op, s);
    }
    __syncthreads();
    if (warp != 0 || r >= N) { return; }
    float o = 0.0f;
#pragma unroll
    for (int k = 0; k < NW; ++k) { o += part[k][lane]; }
    dst[r] = o + down[lane] * gate[r % G];
}

// returns the nodes to skip after i (0: no match); i is the down matvec
int ggml_cuda_try_fuse_gated_add_down_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, bool no_events) {
    static const bool on = !getenv("GGML_CUDA_GATED_ADD_DOWN") || atoi(getenv("GGML_CUDA_GATED_ADD_DOWN")) != 0;
    const ggml_tensor * D = cgraph->nodes[i];
    if (!on || !no_events || D->op != GGML_OP_MUL_MAT || D->src[0]->type != GGML_TYPE_Q8_0 || D->src[1]->type != GGML_TYPE_F32 || ggml_get_src_scale(D, 0) ||
        D->ne[1] < 1 || D->ne[1] > 4 || D->ne[2] != 1 || D->ne[3] != 1 || D->src[0]->ne[0] != 32 * GAD_NB || D->src[0]->ne[2] != 1 || D->src[0]->ne[3] != 1 ||
        !ggml_is_contiguous(D->src[1]) || D->src[1]->ne[0] != 32 * GAD_NB || D->src[1]->ne[1] != D->ne[1] || D->src[1]->ne[2] != 1 || D->src[1]->ne[3] != 1 ||
        D->src[0]->nb[0] != sizeof(block_q8_0) || D->src[0]->nb[1] % sizeof(block_q8_0) != 0 || D->ne[0] % 8 != 0 ||
        (D->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, i) != 1) {
        return 0;
    }
    int j = i + 1;
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) { ++j; }
    if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_MUL_MAT) { return 0; }
    g_ga_dry = true;
    const int n = ggml_cuda_try_fuse_gated_add_fork(ctx, cgraph, j);
    g_ga_dry = false;
    const ga_info_fork f = g_ga_info;
    const ggml_tensor * mm = cgraph->nodes[j];
    if (n <= 0 || f.mm != mm || f.x != D || f.nt != D->ne[1] || f.N != D->ne[0] || f.K > INT32_MAX || f.base == nullptr) { return 0; }
    if (mm->src[0]->type != GGML_TYPE_F32 && mm->src[0]->type != GGML_TYPE_F16 && mm->src[0]->type != GGML_TYPE_BF16) { return 0; }
    cudaStream_t stream = ctx.stream();
    // the q8_1 copy of the SwiGLU output: in the reuse slot the gate/up kernel wrote it to, else quantized into that slot here (the key mmvq.cu builds
    // for this input). No slot (reuse off): no fold, the plain path runs (no pool memory taken here)
    const ggml_tensor * act = D->src[1];
    const int64_t ne10 = act->ne[0], ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t q8_bytes = act->ne[1] * ne10_padded * sizeof(block_q8_1) / QK8_1;
    const int64_t s11 = act->nb[1] / sizeof(float), nt = act->ne[1];   // contiguous: keyed as mmvq.cu keys a flat input (q8_flat)
    const int64_t q8_ne[4] = { ne10, nt, 1, 1 };
    const int64_t q8_s[3]  = { s11, s11*nt, s11*nt };
    bool hit = false;
    char * q8 = (char *) ggml_cuda_q8_reuse_fork(ctx.device, ctx.curr_stream_no, act->data, q8_ne, q8_s, ggml_nbytes(act), q8_bytes, &hit);
    if (q8 == nullptr) { return 0; }
    const ga_wr_fork wr = ga_take_wr(f.base);
    if (!hit) { quantize_row_q8_1_cuda((const float *) act->data, act->type, q8, ne10, s11, s11*nt, s11*nt, ne10_padded, nt, 1, 1, stream); }
    static bool said = false;
    if (!said) {
        said = true;
        GGML_LOG_WARN("gated add + down fold: %s (Q8_0 K=%lld N=%lld) with %s: 1 kernel for %d\n", D->name, (long long) ne10, (long long) D->ne[0], mm->name, f.last - i + 1);
    }
    const dim3 grid((unsigned) ((D->ne[0] + GAD_ROWS - 1) / GAD_ROWS), (unsigned) nt);
    const auto launch = [&](auto kernel, const auto * w) {
        kernel<<<grid, GAD_THREADS, 0, stream>>>((const block_q8_0 *) D->src[0]->data, (int64_t) (D->src[0]->nb[1] / sizeof(block_q8_0)), (const block_q8_1 *) q8,
            (int64_t) (ne10_padded / QK8_1), w, mm->src[0]->nb[1], (int) f.G, (int) ggml_get_unary_op(f.sg), (const float *) mm->src[1]->data, mm->src[1]->nb[1],
            (int) f.K, (const float *) f.base->data, f.base->nb[1], (float *) f.out->data, f.out->nb[1], (int) D->ne[0], wr);
    };
    switch (mm->src[0]->type) {
        case GGML_TYPE_F16:  launch(gated_add_down_q8_0<half>,        (const half *)        mm->src[0]->data); break;
        case GGML_TYPE_BF16: launch(gated_add_down_q8_0<nv_bfloat16>, (const nv_bfloat16 *) mm->src[0]->data); break;
        default:             launch(gated_add_down_q8_0<float>,       (const float *)       mm->src[0]->data); break;
    }
    CUDA_CHECK(cudaGetLastError());
    return f.last - i;
}
