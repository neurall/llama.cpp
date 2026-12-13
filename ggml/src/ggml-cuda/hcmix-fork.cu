// fork: one token's hyper-connection mix in two kernels instead of seven (Qwen3.8 / qwen4exp, build_hc_mix).
//
// The graph: lo = silu(scale * (W_down . xn)); gate = W_up . lo; mixed[d] = pre_scale * sum_c xn[c, d] * sigmoid(gate[c, d]).
// Unfused (trace 2026-11-19, RTX 3090): quantize, mmvq down, scale, silu, quantize, mmvq up, hc_pre = 7 launches, ~19.7 us a mix, 97 mixes a token.
// The weights are 2 x 3.3 MB, ~7 us at the card's bandwidth: the rest is launch gaps and two small kernels each too short to fill the card.
//
// Here:
//   hc_down: grid (row groups, K splits); each block holds its K slice of xn in shared memory and writes partial sums part[ks][r]
//   hc_up:   every block sums the partials of all rows (L2, a few KB), applies scale + silu, then its rows of W_up, the sigmoid gate and the stream mean
// The input stays f32 (no q8_1 quantize): the dot reads Q8_0 weights against f32 activations.
// Matched in ggml_cuda_try_fuse on the MUL_MAT of W_down (on by default, GGML_CUDA_HC_FUSE=0 turns it off; decode perplexity against unquantized HC weights -0.16 +- 0.03%, the unfused graph -0.51 +- 0.08%: f32 activations stay closer than q8_1 ones; 9 us a layer less, 2026-11-19); any other shape or type runs the graph as before.
#include "common.cuh"
#include "q8-store-fork.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <cstdlib>

// Weight loads first: every lane loads all its Q8_0 words of RPW rows x S steps into registers before the block stages its input
// and syncs, so the weight latency hides behind the staging (the first version loaded after the sync: 350-410 GB/s).
// Lanes 8b..8b+7 read one Q8_0 block, 4 values each: a warp step covers 4 consecutive blocks (136 contiguous bytes) of a row.
static __device__ __forceinline__ uint32_t hcf_ld16(const uint8_t * p) { return *(const uint16_t *) p; }

// grid (R / (NW*RPW), K / (128*S)), block (32, NW); x: K floats; part[kc][R]
template <int RPW, int S>
static __global__ void hcf_down(const uint8_t * __restrict__ w, int64_t row_bytes, const float * __restrict__ x, int R, float * __restrict__ part) {
    constexpr int KC = 128 * S;
    __shared__ __align__(16) float xs[KC];
    const int lane = threadIdx.x, warp = threadIdx.y, sub = lane & 7, bl = lane >> 3;
    const int kc = blockIdx.y;
    const int row0 = (blockIdx.x * blockDim.y + warp) * RPW;
    uint32_t q[RPW][S];
    float dq[RPW][S];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const uint8_t * row = w + (int64_t) min(row0 + r, R - 1) * row_bytes + (int64_t) kc * (KC / 32) * 34;
#pragma unroll
        for (int st = 0; st < S; ++st) {
            const uint8_t * blk = row + (4 * st + bl) * 34;
            dq[r][st] = __half2float(__ushort_as_half((unsigned short) hcf_ld16(blk)));
            q[r][st]  = hcf_ld16(blk + 2 + 4 * sub) | hcf_ld16(blk + 4 + 4 * sub) << 16;
        }
    }
    const int tid = warp * 32 + lane, nthr = 32 * blockDim.y;
    for (int i = tid; i < KC / 4; i += nthr) {
        *(float4 *) &xs[4 * i] = *(const float4 *) &x[(int64_t) kc * KC + 4 * i];
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float acc = 0.0f;
#pragma unroll
        for (int st = 0; st < S; ++st) {
            const float4 xv = *(const float4 *) &xs[32 * (4 * st + bl) + 4 * sub];
            const uint32_t v = q[r][st];
            acc += dq[r][st] * ((float) (int8_t) (v & 255u) * xv.x + (float) (int8_t) ((v >> 8) & 255u) * xv.y +
                                (float) (int8_t) ((v >> 16) & 255u) * xv.z + (float) (int8_t) (v >> 24) * xv.w);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { acc += ggml_cuda_shfl_xor(acc, o, 32); }
        if (lane == 0 && row0 + r < R) { part[(int64_t) kc * R + row0 + r] = acc; }
    }
}

// grid n_embd / D with D*hc = NW*RPW rows a block (row j: stream j / D, column d0 + j % D), block (32, NW); K_up = R = 32*NB
template <int RPW, int NB>
static __global__ void hcf_up(const uint8_t * __restrict__ w, int64_t row_bytes, const float * __restrict__ part, int KS, int R,
                              float sc, float bi, const float * __restrict__ xn, float * __restrict__ dst, int n_embd, int hc, int D, float pre_scale) {
    constexpr int S = (NB + 3) / 4;
    extern __shared__ __align__(16) float sh[];
    float * lo   = sh;               // 128*S (zero past R)
    float * gate = sh + 128 * S;     // D*hc
    const int lane = threadIdx.x, warp = threadIdx.y, sub = lane & 7, bl = lane >> 3;
    const int d0 = blockIdx.x * D;
    uint32_t q[RPW][S];
    float dq[RPW][S];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int j = warp * RPW + r, c = j / D, d = min(d0 + j % D, n_embd - 1);
        const uint8_t * row = w + (int64_t) (c * n_embd + d) * row_bytes;
#pragma unroll
        for (int st = 0; st < S; ++st) {
            const int b = 4 * st + bl;
            const uint8_t * blk = row + min(b, NB - 1) * 34;
            dq[r][st] = b < NB ? __half2float(__ushort_as_half((unsigned short) hcf_ld16(blk))) : 0.0f;
            q[r][st]  = hcf_ld16(blk + 2 + 4 * sub) | hcf_ld16(blk + 4 + 4 * sub) << 16;
        }
    }
    const int tid = warp * 32 + lane, nthr = 32 * blockDim.y;
    for (int r = tid; r < 128 * S; r += nthr) {
        float v = 0.0f;
        if (r < R) {
            for (int k = 0; k < KS; ++k) { v += part[k * R + r]; }
            v = v * sc + bi;
            v = v / (1.0f + expf(-v));
        }
        lo[r] = v;
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float acc = 0.0f;
#pragma unroll
        for (int st = 0; st < S; ++st) {
            const float4 xv = *(const float4 *) &lo[32 * (4 * st + bl) + 4 * sub];
            const uint32_t v = q[r][st];
            acc += dq[r][st] * ((float) (int8_t) (v & 255u) * xv.x + (float) (int8_t) ((v >> 8) & 255u) * xv.y +
                                (float) (int8_t) ((v >> 16) & 255u) * xv.z + (float) (int8_t) (v >> 24) * xv.w);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { acc += ggml_cuda_shfl_xor(acc, o, 32); }
        if (lane == 0) { gate[warp * RPW + r] = acc; }
    }
    __syncthreads();
    for (int dd = tid; dd < D; dd += nthr) {
        const int d = d0 + dd;
        if (d >= n_embd) { continue; }
        float s = 0.0f;
        for (int c = 0; c < hc; ++c) {
            s += xn[c * n_embd + d] / (1.0f + expf(-gate[c * D + dd]));
        }
        dst[d] = pre_scale * s;
    }
}

// fork: the second compiled form, for a merged down + inject matmul (Qwen4: hc_*_down_inject Q8_0 [8192, 260], the last hc rows are the scatter weights)
// and a Q6_K up matrix (hc_*_up [256, 8192]), at 1 to HCF2_NT tokens (one token, a draft's verify call). The scale node's whole output is written
// (all R rows, so the inject view and any other reader of it see the graph's values); silu and the up matmul stay in registers / shared memory.
constexpr int HCF2_NT = 4, HCF2_S = 4, HCF2_RMAX = 512;   // S 4: K 8192 in 16 slices, 144 down blocks on Qwen4

// grid (ceil(R / (NW*RPW)), K / (128*S)), block (32, NW); x: [K, nt] floats; part[(kc*nt + t)*R + r]
template <int RPW, int S>
// The last block to finish sums the K slices once (deterministic order), writes the scale output whole (sout) and silu of the first KU rows (lo):
// with each up block summing the slices itself, 256 blocks read ~8 MB from L2 a mix (13.5 us up kernel, Qwen4 2026-12-12).
static __global__ void hcf2_down(const uint8_t * __restrict__ w, int64_t row_bytes, const float * __restrict__ x, int64_t x_nb1, int K, int R, int nt,
                                 float * __restrict__ part, unsigned * __restrict__ done, float sc, float bi, float * __restrict__ sout,
                                 float * __restrict__ lo, int KU,
                                 const float * __restrict__ xr, const float * __restrict__ wn, float eps, int n_embd, float * __restrict__ xn_out) {
    constexpr int KC = 128 * S;
    __shared__ __align__(16) float xs[HCF2_NT][KC];
    const int lane = threadIdx.x, warp = threadIdx.y, sub = lane & 7, bl = lane >> 3;
    const int kc = blockIdx.y;
    const int row0 = (blockIdx.x * blockDim.y + warp) * RPW;
    uint32_t q[RPW][S];
    float dq[RPW][S];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const uint8_t * row = w + (int64_t) min(row0 + r, R - 1) * row_bytes + (int64_t) kc * (KC / 32) * 34;
#pragma unroll
        for (int st = 0; st < S; ++st) {
            const uint8_t * blk = row + (4 * st + bl) * 34;
            dq[r][st] = __half2float(__ushort_as_half((unsigned short) hcf_ld16(blk)));
            q[r][st]  = hcf_ld16(blk + 2 + 4 * sub) | hcf_ld16(blk + 4 + 4 * sub) << 16;
        }
    }
    const int tid = warp * 32 + lane, nthr = 32 * blockDim.y;
    if (xr) {
        // the norm in front (hcf_try2 from RMS_NORM): this slice lies in one stream; every block sums that stream's squares itself (8 KB from L2), the
        // first block column writes the normalized slice for the other readers (hc_pre)
        __shared__ float red[32];
        const int c0 = kc * KC / n_embd;
        for (int t = 0; t < nt; ++t) {
            const float * xrt = (const float *) ((const char *) xr + t * x_nb1);
            const float4 * xst = (const float4 *) (xrt + (int64_t) c0 * n_embd);
            float ss = 0.0f;
            for (int i = tid; i < n_embd / 4; i += nthr) {
                const float4 v = xst[i];
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) { ss += ggml_cuda_shfl_xor(ss, o, 32); }
            if (lane == 0) { red[warp] = ss; }
            __syncthreads();
            ss = 0.0f;
            for (int k = 0; k < (int) blockDim.y; ++k) { ss += red[k]; }
            const float rs = rsqrtf(ss / n_embd + eps);
            float * xo = (float *) ((char *) xn_out + t * x_nb1);
            for (int i = tid; i < KC / 4; i += nthr) {
                const int64_t e = (int64_t) kc * KC + 4 * i;
                const float4 v = *(const float4 *) &xrt[e];
                const float4 g = *(const float4 *) &wn[e];
                const float4 o = make_float4(v.x * rs * g.x, v.y * rs * g.y, v.z * rs * g.z, v.w * rs * g.w);
                *(float4 *) &xs[t][4 * i] = o;
                if (blockIdx.x == 0) { *(float4 *) &xo[e] = o; }
            }
            __syncthreads();   // red is read again for the next token
        }
    } else {
        for (int t = 0; t < nt; ++t) {
            const float * xt = (const float *) ((const char *) x + t * x_nb1) + (int64_t) kc * KC;
            for (int i = tid; i < KC / 4; i += nthr) {
                *(float4 *) &xs[t][4 * i] = *(const float4 *) &xt[4 * i];
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float acc[HCF2_NT] = {};
#pragma unroll
        for (int st = 0; st < S; ++st) {
            const uint32_t v = q[r][st];
            const float a = (float) (int8_t) (v & 255u), b = (float) (int8_t) ((v >> 8) & 255u), c = (float) (int8_t) ((v >> 16) & 255u), d = (float) (int8_t) (v >> 24);
#pragma unroll
            for (int t = 0; t < HCF2_NT; ++t) {
                if (t < nt) {
                    const float4 xv = *(const float4 *) &xs[t][32 * (4 * st + bl) + 4 * sub];
                    acc[t] += dq[r][st] * (a * xv.x + b * xv.y + c * xv.z + d * xv.w);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < HCF2_NT; ++t) {
            if (t < nt) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) { acc[t] += ggml_cuda_shfl_xor(acc[t], o, 32); }
                if (lane == 0 && row0 + r < R) { part[((int64_t) kc * nt + t) * R + row0 + r] = acc[t]; }
            }
        }
    }
    // the last block of this row group (blockIdx.x) sums its rows' K slices: all slices loaded at once into shared memory, then summed in slice order
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (tid == 0) { last = atomicAdd(&done[blockIdx.x], 1u) == gridDim.y - 1; }
    __syncthreads();
    if (!last) { return; }
    __threadfence();
    const int KS = gridDim.y, rg = blockDim.y * RPW, rbase = blockIdx.x * rg;
    float * sl = &xs[0][0];   // HCF2_NT*KC floats >= nt*rg*KS (checked on the host)
    for (int e = tid; e < nt * rg * KS; e += nthr) {
        const int k = e % KS, tr = e / KS, t = tr / rg, r = rbase + tr % rg;
        sl[e] = r < R ? __ldcg(&part[((int64_t) k * nt + t) * R + r]) : 0.0f;
    }
    __syncthreads();
    for (int e = tid; e < nt * rg; e += nthr) {
        const int t = e / rg, r = rbase + e % rg;
        if (r >= R) { continue; }
        float v = 0.0f;
        for (int k = 0; k < KS; ++k) { v += sl[e * KS + k]; }
        v = v * sc + bi;
        sout[(int64_t) t * R + r] = v;
        if (r < KU) { lo[t * KU + r] = v / (1.0f + expf(-v)); }
    }
    if (tid == 0) { done[blockIdx.x] = 0; }
}

// grid n_embd / D with D*hc = NW*RPW rows a block (row j: stream j / D, column d0 + j % D), block (32, NW); up: Q6_K, K_up = 256 (one super-block a row)
// sout: the scale node's output [R, nt] (written by block 0); xn [hc*n_embd, nt]; dst [n_embd, nt]
template <int RPW>
static __global__ void hcf2_up_q6k(const uint8_t * __restrict__ w, int64_t row_bytes, const float * __restrict__ lo_g, int nt, const float * __restrict__ xn, int64_t xn_nb1,
                                   float * __restrict__ dst, int64_t dst_nb1, int n_embd, int hc, int D, float pre_scale,
                                   block_q8_1 * __restrict__ q8, int q8_row_blocks, unsigned * __restrict__ q8_cnt) {
    constexpr int KU = 256;
    __shared__ __align__(16) float lo[HCF2_NT][KU];
    extern __shared__ __align__(16) float gate[];   // [nt][D*hc]
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int d0 = blockIdx.x * D;
    // weights first (see hcf_down): lane l holds q values l, l+32, l+64, l+96 of each 128-half
    uint8_t ql[RPW][4], qh[RPW][2];
    int8_t  scl[RPW][8];
    float   dw[RPW];
    const int is = lane / 16;
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int j = warp * RPW + r, c = j / D, d = min(d0 + j % D, n_embd - 1);
        const block_q6_K * b = (const block_q6_K *) (w + (int64_t) (c * n_embd + d) * row_bytes);
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            ql[r][2 * n + 0] = b->ql[64 * n + lane];
            ql[r][2 * n + 1] = b->ql[64 * n + lane + 32];
            qh[r][n]         = b->qh[32 * n + lane];
#pragma unroll
            for (int m = 0; m < 4; ++m) { scl[r][4 * n + m] = b->scales[8 * n + is + 2 * m]; }
        }
        dw[r] = __half2float(b->d);
    }
    const int tid = warp * 32 + lane, nthr = 32 * blockDim.y;
    for (int e = tid; e < nt * KU; e += nthr) {
        lo[e / KU][e % KU] = lo_g[e];
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float acc[HCF2_NT] = {};
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int h = qh[r][n];
            const float q1 = (float) ((int) ((ql[r][2 * n] & 0xF)     | ((h >> 0) & 3) << 4) - 32) * scl[r][4 * n + 0];
            const float q2 = (float) ((int) ((ql[r][2 * n + 1] & 0xF) | ((h >> 2) & 3) << 4) - 32) * scl[r][4 * n + 1];
            const float q3 = (float) ((int) ((ql[r][2 * n] >> 4)      | ((h >> 4) & 3) << 4) - 32) * scl[r][4 * n + 2];
            const float q4 = (float) ((int) ((ql[r][2 * n + 1] >> 4)  | ((h >> 6) & 3) << 4) - 32) * scl[r][4 * n + 3];
            const int y = 128 * n + lane;
#pragma unroll
            for (int t = 0; t < HCF2_NT; ++t) {
                if (t < nt) { acc[t] += q1 * lo[t][y] + q2 * lo[t][y + 32] + q3 * lo[t][y + 64] + q4 * lo[t][y + 96]; }
            }
        }
#pragma unroll
        for (int t = 0; t < HCF2_NT; ++t) {
            if (t < nt) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) { acc[t] += ggml_cuda_shfl_xor(acc[t], o, 32); }
                if (lane == 0) { gate[t * D * hc + warp * RPW + r] = dw[r] * acc[t]; }
            }
        }
    }
    __syncthreads();
    for (int e = tid; e < nt * D; e += nthr) {
        const int t = e / D, dd = e % D, d = d0 + dd;
        if (d >= n_embd) { continue; }
        const float * xt = (const float *) ((const char *) xn + t * xn_nb1);
        float s = 0.0f;
        for (int c = 0; c < hc; ++c) {
            s += xt[c * n_embd + d] / (1.0f + expf(-gate[t * D * hc + c * D + dd]));
        }
        ((float *) ((char *) dst + t * dst_nb1))[d] = pre_scale * s;
    }
    // producer writes q8 (q8-store-fork.cuh): a q8_1 block spans 32 / D blocks' columns; the last block of each group to finish quantizes it
    // (D divides 32, checked by the caller), and resets its counter for the next call
    if (q8) {
        __shared__ int last[HCF2_NT];
        __threadfence();
        __syncthreads();
        const int per = 32 / D, g = d0 / 32;
        if (tid < nt) {
            last[tid] = atomicAdd(&q8_cnt[tid * (n_embd / 32) + g], 1u) == (unsigned) (per - 1);
        }
        __syncthreads();
        if (warp < nt && last[warp]) {
            __threadfence();
            const float y = __ldcg((const float *) ((const char *) dst + warp * dst_nb1) + g * 32 + lane);
            q8_store_warp_fork(y, q8 + (int64_t) warp * q8_row_blocks + g, lane);
            if (lane == 0) { q8_cnt[warp * (n_embd / 32) + g] = 0; }
        }
    }
}

void * ggml_cuda_q8_producer_slot_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int first, int last, const ggml_tensor * out, int * ne_pad_out, bool ids_reader);   // fusion.cu

static bool hcf_is_view(ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

static bool hcf_reaches(const ggml_tensor * t, const ggml_tensor * target) {   // t is target or a chain of views of it
    for (; t; t = t->view_src) {
        if (t == target) { return true; }
        if (!hcf_is_view(t->op)) { return false; }
    }
    return false;
}

// returns the nodes to skip after i (0: no match)
constexpr int HCF_NW = 8, HCF_RPW = 4, HCF_S = 5, HCF_NB = 10;   // the one compiled shape (ggml_cuda_try_fuse_hc_mix_fork)

static bool hcf_on() {
    static const bool on = !getenv("GGML_CUDA_HC_FUSE") || atoi(getenv("GGML_CUDA_HC_FUSE")) != 0;   // on unless GGML_CUDA_HC_FUSE=0 (see the top)
    return on;
}

// fork (bug-log 53): the scratch the fused hc mix takes (part, below) when `node` can be its down matmul, else 0; added to the pool's lend
// (ggml_backend_cuda_nodes_scratch_fork). Counted from the node alone: a q8_0 matvec of the compiled shape that does not fuse is lent the same bytes.
static size_t hcf1_scratch(const ggml_tensor * node);
static size_t hcf2_scratch(const ggml_tensor * node);

size_t ggml_cuda_hc_mix_scratch_fork(const ggml_tensor * node) {
    return hcf_on() ? std::max(hcf1_scratch(node), hcf2_scratch(node)) : 0;
}

static size_t hcf1_scratch(const ggml_tensor * node) {
    if (node->op != GGML_OP_MUL_MAT || node->src[0]->type != GGML_TYPE_Q8_0 || node->src[1]->type != GGML_TYPE_F32 || node->ne[1] != 1) {
        return 0;
    }
    const int64_t K = node->src[0]->ne[0], R = node->src[0]->ne[1];
    if (K % (128 * HCF_S) != 0 || R != 32 * HCF_NB || R % (HCF_NW * HCF_RPW) != 0) {
        return 0;
    }
    return (size_t) (K / (128 * HCF_S) * R) * sizeof(float);
}

// the second form's scratch (hcf_try2): any q8_0 matvec of at most HCF2_NT columns, K a multiple of 128*HCF2_S and at most HCF2_RMAX rows
static size_t hcf2_scratch(const ggml_tensor * node) {
    if (node->op != GGML_OP_MUL_MAT || node->src[0]->type != GGML_TYPE_Q8_0 || node->src[1]->type != GGML_TYPE_F32 || node->ne[1] > HCF2_NT ||
        node->ne[2] != 1 || node->ne[3] != 1) {
        return 0;
    }
    const int64_t K = node->src[0]->ne[0], R = node->src[0]->ne[1];
    if (K % (128 * HCF2_S) != 0 || R > HCF2_RMAX) {
        return 0;
    }
    return (size_t) (K / (128 * HCF2_S) * R * node->ne[1] + 256 * node->ne[1] + 64 + K / 32 * node->ne[1]) * sizeof(float);   // slices, lo, the done counter, q8 counters (hcf_try2)
}

static int hcf_try2(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

static int hcf_try1(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * down = cgraph->nodes[i];
    // a matmul with a weight scale (ggml_mul_mat_ext, upstream a38695013): the fused kernel runs it itself, without the scale pass of ggml_cuda_compute_forward
    if (down->op != GGML_OP_MUL_MAT || down->src[0]->type != GGML_TYPE_Q8_0 || down->src[1]->type != GGML_TYPE_F32 || down->ne[1] != 1 || ggml_nrows(down->src[1]) != 1 ||
        ggml_get_src_scale(down, 0)) {
        return 0;
    }
    int idx[4];
    for (int k = 0, j = i + 1; k < 4; ++j) {
        if (j >= cgraph->n_nodes) { return 0; }
        const ggml_op op = cgraph->nodes[j]->op;
        if (hcf_is_view(op)) { continue; }
        idx[k++] = j;
    }
    const ggml_tensor * scale = cgraph->nodes[idx[0]];
    const ggml_tensor * silu  = cgraph->nodes[idx[1]];
    const ggml_tensor * up    = cgraph->nodes[idx[2]];
    const ggml_tensor * pre   = cgraph->nodes[idx[3]];
    if (scale->op != GGML_OP_SCALE || scale->src[0] != down || silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != scale ||
        up->op != GGML_OP_MUL_MAT || up->src[1] != silu || up->src[0]->type != GGML_TYPE_Q8_0 || ggml_get_src_scale(up, 0) || pre->op != GGML_OP_DSV4_HC_PRE ||
        !hcf_reaches(pre->src[1], up) || pre->src[0]->data != down->src[1]->data) {
        return 0;
    }
    const ggml_tensor * xs = pre->src[0];
    const int n_embd = (int) xs->ne[0], hc = (int) xs->ne[1];
    if (xs->ne[2] != 1 || ggml_get_op_params_i32(pre, 1) == 0 || !ggml_is_contiguous(xs) || !ggml_is_contiguous(down->src[1]) || !ggml_is_contiguous(pre) ||
        (int64_t) n_embd * hc != up->ne[0] || down->ne[0] != up->src[0]->ne[0] || up->src[0]->ne[0] % 32 != 0 || down->src[0]->ne[0] % 32 != 0) {
        return 0;
    }
    // each intermediate feeds only the next node of the chain (the views between them included)
    for (int j = i; j < idx[3]; ++j) {
        if (cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_OUTPUT) { return 0; }
        if (ggml_node_get_use_count(cgraph, j) != 1) { return 0; }
    }
    const int K = (int) down->src[0]->ne[0], R = (int) down->src[0]->ne[1];
    constexpr int NW = HCF_NW, RPW = HCF_RPW, S = HCF_S, NB = HCF_NB;   // shortcut: one shape (KC 640, K_up 320) compiled; other shapes keep the unfused graph until tuned shapes are added
    const int rows_up = NW * RPW, D = rows_up / hc;
    if (K % (128 * S) != 0 || R % (NW * RPW) != 0 || R != 32 * NB || rows_up % hc != 0 || n_embd % D != 0 ||
        down->src[0]->nb[1] != (size_t) (K / 32) * 34 || up->src[0]->nb[1] != (size_t) NB * 34) {
        return 0;
    }
    const int KS = K / (128 * S);
    static bool said = false;
    if (!said) {
        said = true;
        GGML_LOG_WARN("hc fuse: %s K=%d R=%d n_embd=%d hc=%d: down grid %dx%d, up grid %d of %d columns, 2 kernels for 7\n",
                      down->name, K, R, n_embd, hc, R / (NW * RPW), KS, n_embd / D, D);
    }
    cudaStream_t st = ctx.stream();
    ggml_cuda_pool_alloc<float> part(ctx.pool(), (size_t) KS * R);
    float sc, bi;
    memcpy(&sc, (const float *) scale->op_params + 0, sizeof(float));
    memcpy(&bi, (const float *) scale->op_params + 1, sizeof(float));
    const float pre_scale = ggml_get_op_params_f32(pre, 0);
    hcf_down<RPW, S><<<dim3(R / (NW * RPW), KS), dim3(32, NW), 0, st>>>(
        (const uint8_t *) down->src[0]->data, down->src[0]->nb[1], (const float *) down->src[1]->data, R, part.get());
    const size_t sh_up = (128 * ((NB + 3) / 4) + (size_t) D * hc) * sizeof(float);
    hcf_up<RPW, NB><<<n_embd / D, dim3(32, NW), sh_up, st>>>(
        (const uint8_t *) up->src[0]->data, up->src[0]->nb[1], part.get(), KS, R, sc, bi, (const float *) xs->data, (float *) pre->data, n_embd, hc, D, pre_scale);
    CUDA_CHECK(cudaGetLastError());
    return idx[3] - i;
}

// the second form (see hcf2_down): down = MUL_MAT(Q8_0 [K, R], xn [K, nt]); SCALE (any number of readers: its output is written whole); a view of its
// first K_up rows -> SILU -> up = MUL_MAT(Q6_K [K_up = 256, hc*n_embd]) -> (views) -> DSV4_HC_PRE gated over xn
static int hcf_try2(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    // from the stream norm in front (RMS_NORM, MUL by the [n_embd, hc] gamma, views) when it feeds the down matmul: the down kernel normalizes its slice
    const int first = i;
    const ggml_tensor * rms = nullptr, * nmul = nullptr;
    if (cgraph->nodes[i]->op == GGML_OP_RMS_NORM) {
        rms = cgraph->nodes[i];
        int j = i + 1;
        while (j < cgraph->n_nodes && hcf_is_view(cgraph->nodes[j]->op)) { ++j; }
        if (j >= cgraph->n_nodes) { return 0; }
        nmul = cgraph->nodes[j];
        ++j;
        while (j < cgraph->n_nodes && hcf_is_view(cgraph->nodes[j]->op)) { ++j; }
        if (j >= cgraph->n_nodes || nmul->op != GGML_OP_MUL || nmul->src[0] != rms || rms->type != GGML_TYPE_F32 || rms->src[0]->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(rms->src[0]) || !ggml_is_contiguous(nmul) || nmul->type != GGML_TYPE_F32 || nmul->src[1]->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(nmul->src[1]) || !ggml_are_same_shape(nmul, rms) || nmul->src[1]->ne[0] != rms->ne[0] || nmul->src[1]->ne[1] != rms->ne[1] ||
            ggml_nrows(nmul->src[1]) != rms->ne[1] || (rms->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, i) != 1 ||
            cgraph->nodes[j]->op != GGML_OP_MUL_MAT || cgraph->nodes[j]->src[1]->data != nmul->data) {
            return 0;
        }
        i = j;
    }
    const ggml_tensor * down = cgraph->nodes[i];
    if (down->op != GGML_OP_MUL_MAT || down->src[0]->type != GGML_TYPE_Q8_0 || down->src[1]->type != GGML_TYPE_F32 || ggml_get_src_scale(down, 0) ||
        down->ne[1] < 1 || down->ne[1] > HCF2_NT || down->ne[2] != 1 || down->ne[3] != 1 || !ggml_is_contiguous(down->src[1]) || !ggml_is_contiguous(down)) {
        return 0;
    }
    int idx[4];
    for (int k = 0, j = i + 1; k < 4; ++j) {
        if (j >= cgraph->n_nodes) { return 0; }
        if (hcf_is_view(cgraph->nodes[j]->op)) { continue; }
        idx[k++] = j;
    }
    const ggml_tensor * scale = cgraph->nodes[idx[0]];
    const ggml_tensor * silu  = cgraph->nodes[idx[1]];
    const ggml_tensor * up    = cgraph->nodes[idx[2]];
    const ggml_tensor * pre   = cgraph->nodes[idx[3]];
    if (scale->op != GGML_OP_SCALE || scale->src[0] != down || !ggml_is_contiguous(scale) || silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU ||
        !hcf_reaches(silu->src[0], scale) || up->op != GGML_OP_MUL_MAT || up->src[1] != silu || up->src[0]->type != GGML_TYPE_Q6_K || ggml_get_src_scale(up, 0) ||
        pre->op != GGML_OP_DSV4_HC_PRE || !hcf_reaches(pre->src[1], up) || pre->src[0]->data != down->src[1]->data) {
        return 0;
    }
    // silu reads the first K_up rows of each column of the scale output
    const ggml_tensor * lo = silu->src[0];
    const int nt = (int) down->ne[1];
    const int K = (int) down->src[0]->ne[0], R = (int) down->src[0]->ne[1], KU = (int) up->src[0]->ne[0];
    if (lo->data != scale->data || lo->ne[0] != KU || lo->ne[1] != nt || lo->nb[1] != scale->nb[1] || KU != 256 || R < KU || R > HCF2_RMAX ||
        K % (128 * HCF2_S) != 0 || up->ne[1] != nt || silu->ne[1] != nt) {
        return 0;
    }
    const ggml_tensor * xs = pre->src[0];
    const int n_embd = (int) xs->ne[0], hc = (int) xs->ne[1];
    if (xs->type != GGML_TYPE_F32 || pre->type != GGML_TYPE_F32 || xs->ne[2] != nt || ggml_get_op_params_i32(pre, 1) == 0 || !ggml_is_contiguous(xs) || !ggml_is_contiguous(pre) || pre->ne[1] != nt ||
        (int64_t) n_embd * hc != up->ne[0] || (int64_t) n_embd * hc != K || up->src[0]->nb[1] != sizeof(block_q6_K) || down->src[0]->nb[1] != (size_t) (K / 32) * 34) {
        return 0;
    }
    if (rms && (rms->ne[0] != n_embd || rms->ne[1] != hc || rms->ne[2] != nt || n_embd % (128 * HCF2_S) != 0 || n_embd % 4 != 0 || ggml_nbytes(nmul) != ggml_nbytes(down->src[1]))) {
        return 0;
    }
    // down, silu and up are not written: no other reader, not graph outputs; the views of up on its way to pre neither
    for (const ggml_tensor * t : { down, silu, up }) {
        if (t->flags & GGML_TENSOR_FLAG_OUTPUT) { return 0; }
    }
    for (int j = first; j < idx[3]; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        const bool unwritten = t == rms || t == down || t == silu || t == up || (hcf_is_view(t->op) && hcf_reaches(t, up));
        if (unwritten && ((t->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, j) != 1)) { return 0; }
    }
    constexpr int NW = 8, RPW = 4;
    const int rows_up = NW * RPW, D = rows_up / hc;
    if (rows_up % hc != 0 || n_embd % D != 0) {
        return 0;
    }
    const int KS = K / (128 * HCF2_S);
    if (nt * rows_up * KS > HCF2_NT * 128 * HCF2_S || (R + rows_up - 1) / rows_up > 64) {   // the reduce stages the slices in the down block's xs
        return 0;
    }
    static bool said[2] = {};
    if (!said[rms != nullptr]) {
        said[rms != nullptr] = true;
        GGML_LOG_WARN("hc fuse (merged inject, q6_K up%s): %s K=%d R=%d K_up=%d n_embd=%d hc=%d tokens=%d: down grid %dx%d, up grid %d, 2 kernels for %d\n",
                      rms ? ", norm in front" : "", down->name, K, R, KU, n_embd, hc, nt, (R + rows_up - 1) / rows_up, KS, n_embd / D, rms ? 8 : 7);
    }
    cudaStream_t st = ctx.stream();
    ggml_cuda_pool_alloc<float> part(ctx.pool(), (size_t) KS * R * nt + 256 * nt + 64 + (size_t) K / 32 * nt);   // as hcf2_scratch
    float    * lo_g = part.get() + (size_t) KS * R * nt;
    unsigned * done = (unsigned *) (lo_g + 256 * nt);
    unsigned * q8_cnt = done + 64;   // one counter a q8_1 block of pre (n_embd / 32 a token, K / 32 >= that)
    // producer writes q8: pre's q8_1 copy into the slot of the matvec that reads it next (the layer's input), so it runs without its quantize
    int q8_pad = 0;
    void * q8 = (32 % D == 0 && n_embd % MATRIX_ROW_PADDING == 0) ? ggml_cuda_q8_producer_slot_fork(ctx, cgraph, first, idx[3], pre, &q8_pad, false) : nullptr;
    CUDA_CHECK(cudaMemsetAsync(done, 0, (64 + (q8 ? (size_t) n_embd / 32 * nt : 0)) * sizeof(float), ctx.stream()));   // a counter a row group (R <= HCF2_RMAX: at most 16), the q8 ones
    float sc, bi;
    memcpy(&sc, (const float *) scale->op_params + 0, sizeof(float));
    memcpy(&bi, (const float *) scale->op_params + 1, sizeof(float));
    const float pre_scale = ggml_get_op_params_f32(pre, 0);
    hcf2_down<RPW, HCF2_S><<<dim3((R + rows_up - 1) / rows_up, KS), dim3(32, NW), 0, st>>>(
        (const uint8_t *) down->src[0]->data, down->src[0]->nb[1], (const float *) down->src[1]->data, down->src[1]->nb[1], K, R, nt, part.get(), done, sc, bi, (float *) scale->data, lo_g, KU,
        rms ? (const float *) rms->src[0]->data : nullptr, nmul ? (const float *) nmul->src[1]->data : nullptr, rms ? ggml_get_op_params_f32(rms, 0) : 0.0f, n_embd,
        nmul ? (float *) nmul->data : nullptr);
    const size_t sh_up = (size_t) nt * D * hc * sizeof(float);
    hcf2_up_q6k<RPW><<<n_embd / D, dim3(32, NW), sh_up, st>>>(
        (const uint8_t *) up->src[0]->data, up->src[0]->nb[1], lo_g, nt, (const float *) xs->data, xs->nb[2], (float *) pre->data, pre->nb[1], n_embd, hc, D, pre_scale,
        (block_q8_1 *) q8, q8_pad / QK8_1, q8_cnt);
    CUDA_CHECK(cudaGetLastError());
    return idx[3] - first;
}

int ggml_cuda_try_fuse_hc_mix_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (!hcf_on()) {
        return 0;
    }
    if (const int n = hcf_try1(ctx, cgraph, i)) {
        return n;
    }
    return hcf_try2(ctx, cgraph, i);
}
