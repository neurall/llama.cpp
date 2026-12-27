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
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "q8-store-fork.cuh"
#include "cp-async.cuh"
#include "hcmix-pick-fork.h"
#include "vecdotq.cuh"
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
constexpr int HCF2_NT = 4, HCF2_RMAX = 512;

// grid (ceil(R / 8), K / KB), block 256: warp w owns row blockIdx.x*8 + w over the block's K slice [ks*KB, (ks+1)*KB) and writes its partial dot
// part[ks][t][row]; the up kernel sums the slices (264 blocks of 256 threads on Qwen4, no cross-block wait).
// Before (2026-12-12, bug-log 67): (1) the last block of a row group summed the slices behind an atomic counter and two fences (~6 dependent memory
// round trips, 13.7 us a call for 2.2 MB, ~160 GB/s); (2) one block of 16 warps per 2-4 rows over all of K: 65-130 blocks, lanes reading 2-byte words
// from global memory, loads 75% of the kernel, no faster.
// Weights: each warp copies its row slice (KB/32 Q8_0 blocks, 16-byte aligned: checked in hcf_try2) into shared memory with 16-byte loads, then decodes.
// x: the block stages its K slice of every token in shared memory. xr != null: the norm in front, deferred (the matvec is linear, rs is one number a stream
// and token): x = xr * gamma unnormalized, and row group 0 writes the slice's sum of squares ssq[ks][t] for the up kernel to form rs.
// px != null: the stream tensor is the gated hc_post in front (identity comb): xr[c][t] = px[t] * p_out*sigmoid(p_in*pp[c][t]) + xr_residual[c][t],
// formed here; row group 0 writes it to pdst (the post's output, read by hc_pre and the next layer)
constexpr int HCF2_RB = 8;   // rows a down block (a warp a row) the slice is picked with
// RB: rows a block (8, 16, 32; a warp a row). Every block stages its K slice of x (with the deferred norm and the gated post: three loads, the gate and
// the sum of squares an element) whatever its rows: 32 rows a block stage it once where four blocks of 8 rows staged it four times
// (hcf2_pick_down_rows_fork picks by the bytes the busiest SM moves). The same threads stage the same elements and a warp sums its row as before: same values.
template <int KB, bool WREG, int RB = HCF2_RB>   // KB: the K slice of a block (256, 512, 1024); WREG: weights straight into registers, else via shared memory
static __global__ void __launch_bounds__(32 * RB, 1024 / (32 * RB)) hcf2_down(const uint8_t * __restrict__ w, int64_t row_bytes, const float * __restrict__ x, int64_t x_nb1, int R, int nt,
                                 float * __restrict__ part, int det, float * __restrict__ ssq,
                                 const float * __restrict__ xr, const float * __restrict__ wn, int n_embd,
                                 const float * __restrict__ px, int64_t px_nb1, const float * __restrict__ pp, int64_t pp_s0, int64_t pp_s1, float p_in, float p_out,
                                 float * __restrict__ pdst, unsigned * __restrict__ zc, int nzc, int dbg) {
    if (dbg & 1) { return; }   // dev stage timing (GGML_CUDA_HCF_DBG, hcf_try2): launch only
    constexpr int SB = KB / 32 * 34;
    __shared__ __align__(16) uint8_t sw[WREG ? 1 : RB][WREG ? 16 : SB];
    extern __shared__ __align__(16) float xs[];   // [nt][KB]: sized by the tokens (a [4][KB] array cut the blocks an SM to 3)
    __shared__ float red[HCF2_NT][RB];
    constexpr int nthr = 32 * RB;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, tid = threadIdx.x;
    const int ks = blockIdx.y, row = min((int) blockIdx.x * RB + wp, R - 1);
    const int64_t k0 = (int64_t) ks * KB;
    // lanes 8b..8b+7 read one Q8_0 block, 4 values each: a warp step covers 4 blocks (128 values)
    const int sub = lane & 7, bl = lane >> 3;
    uint32_t qr[WREG ? KB / 128 : 1];
    float    dr[WREG ? KB / 128 : 1];
    if constexpr (WREG) {   // weights first, into registers: the loads stay in flight while x is staged (no shared copy, no wait)
        const uint8_t * rw = w + (int64_t) row * row_bytes + (int64_t) ks * SB;
#pragma unroll
        for (int st = 0; st < KB / 128; ++st) {
            const uint8_t * blk = rw + (4 * st + bl) * 34;
            dr[st] = __half2float(__ushort_as_half((unsigned short) hcf_ld16(blk)));
            qr[st] = hcf_ld16(blk + 2 + 4 * sub) | hcf_ld16(blk + 4 + 4 * sub) << 16;
        }
    } else {   // weights first, copied to shared memory in the background (cp.async, sm_80+) while x is staged
        const uint8_t * src = w + (int64_t) row * row_bytes + (int64_t) ks * SB;
#ifdef CP_ASYNC_AVAILABLE
        const unsigned dst = ggml_cuda_cvta_generic_to_shared(sw[wp]);
        for (int i = lane; i < SB / 16; i += 32) { cp_async_cg_16<256>(dst + 16 * i, src + 16 * i); }
#else
        for (int i = lane; i < SB / 16; i += 32) { ((int4 *) sw[wp])[i] = __ldg((const int4 *) src + i); }
#endif
    }
    const int c0 = xr ? (int) (k0 / n_embd) : 0;
    for (int t = 0; t < nt; ++t) {
        float ss = 0.0f;
        const float pg = px && 4 * tid < KB ? p_out / (1.0f + expf(-p_in * pp[c0 * pp_s0 + t * pp_s1])) : 0.0f;   // the threads that stage
        for (int e = 4 * tid; e < KB; e += 4 * nthr) {
            float4 v;
            if (xr) {
                v = *(const float4 *) ((const float *) ((const char *) xr + t * x_nb1) + k0 + e);
                if (px) {
                    const float4 a = *(const float4 *) (px + t * px_nb1 + k0 + e - (int64_t) c0 * n_embd);
                    v = make_float4(a.x * pg + v.x, a.y * pg + v.y, a.z * pg + v.z, a.w * pg + v.w);
                    if (blockIdx.x == 0) { *(float4 *) ((float *) ((char *) pdst + t * x_nb1) + k0 + e) = v; }
                }
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                const float4 g = *(const float4 *) &wn[k0 + e];
                v = make_float4(v.x * g.x, v.y * g.y, v.z * g.z, v.w * g.w);
            } else {
                v = *(const float4 *) ((const float *) ((const char *) x + t * x_nb1) + k0 + e);
            }
            *(float4 *) &xs[t * KB + e] = v;
        }
        if (xr && blockIdx.x == 0) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) { ss += ggml_cuda_shfl_xor(ss, o, 32); }
            if (lane == 0) { red[t][wp] = ss; }
        }
    }
#ifdef CP_ASYNC_AVAILABLE
    if constexpr (!WREG) { cp_async_wait_all(); }
#endif
    __syncthreads();
    if (zc && blockIdx.x == 0 && blockIdx.y == 0) {   // the up kernel's q8 counters, zeroed here (up runs after this kernel on the stream): no memset node
        for (int i = tid; i < nzc; i += nthr) { zc[i] = 0; }
    }
    if (xr && blockIdx.x == 0 && tid < nt) {
        float v = 0.0f;
        for (int i = 0; i < RB; ++i) { v += red[tid][i]; }   // warps past KB / 128 staged nothing: their sums are +0
        ssq[ks * nt + tid] = v;
    }
    if (dbg & 2) { return; }   // weights and x staged, no dot products
    float acc[HCF2_NT] = {};
#pragma unroll
    for (int st = 0; st < KB / 128; ++st) {
        float dq; uint32_t v;
        if constexpr (WREG) { dq = dr[st]; v = qr[st]; } else {
            const uint8_t * blk = sw[wp] + (4 * st + bl) * 34;
            dq = __half2float(__ushort_as_half((unsigned short) hcf_ld16(blk)));
            v = hcf_ld16(blk + 2 + 4 * sub) | hcf_ld16(blk + 4 + 4 * sub) << 16;
        }
        const float a = (float) (int8_t) (v & 255u), b = (float) (int8_t) ((v >> 8) & 255u), c = (float) (int8_t) ((v >> 16) & 255u), d = (float) (int8_t) (v >> 24);
        const int e = 32 * (4 * st + bl) + 4 * sub;
#pragma unroll
        for (int t = 0; t < HCF2_NT; ++t) {
            if (t < nt) {
                const float4 xv = *(const float4 *) &xs[t * KB + e];
                acc[t] += dq * (a * xv.x + b * xv.y + c * xv.z + d * xv.w);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < HCF2_NT; ++t) {
        if (t < nt) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) { acc[t] += ggml_cuda_shfl_xor(acc[t], o, 32); }
            if (lane == 0 && (int) blockIdx.x * RB + wp < R) {
                if (det) { part[((int64_t) ks * nt + t) * R + row] = acc[t]; }   // GGML_CUDA_HCF_DET=1: per slice, summed in slice order by the up kernel (bit-exact)
                else { atomicAdd(&part[((int64_t) (xr ? k0 / n_embd : 0) * nt + t) * R + row], acc[t]); }   // default: one sum a stream (the norm's rs is per stream), zeroed by hcf_try2's memset
            }
        }
    }
}

// grid n_embd / D with D*hc = NW*RPW rows a block (row j: stream j / D, column d0 + j % D), block (32, NW); up: Q6_K, K_up = 256 (one super-block a row)
// sout: the scale node's output [R, nt] (written by block 0); xn [hc*n_embd, nt]; dst [n_embd, nt]
// NWB: warps a block (8, 16, 32): NWB*RPW rows = D columns of every stream. Each block sums the down kernel's slices and quantizes silu(lo) for itself,
// whatever its size: a block of 32 warps does that once for the columns four blocks of 8 warps did it four times for, with four times the threads
// (hcf2_pick_up_warps_fork picks by the bytes the busiest SM moves). At D = 32 the block also holds whole q8_1 blocks of its output (see the end).
template <int RPW, bool UPQ8, int NWB = 8>   // UPQ8: integer dots against silu(lo) as q8_1, else float dots against silu(lo)
static __global__ void __launch_bounds__(32 * NWB, 1024 / (32 * NWB)) hcf2_up_q6k(const uint8_t * __restrict__ w, int64_t row_bytes, const float * __restrict__ part, int det, int KSD, int R, float sc, float bi,
                                   float * __restrict__ sout, const float * __restrict__ ssq, float eps, int nt, const float * __restrict__ xn, int64_t xn_nb1,
                                   float * __restrict__ dst, int64_t dst_nb1, int n_embd, int hc, int D, float pre_scale,
                                   block_q8_1 * __restrict__ q8, int q8_row_blocks, unsigned * __restrict__ q8_cnt,
                                   const float * __restrict__ wn, float * __restrict__ xn_out, int dbg) {
    if (dbg & 8) { return; }   // launch only
    // ssq != null (the deferred norm of hcf2_down): xn is the stream source (post output or residual) times rs[t][c] times gamma, formed here and
    // written to xn_out (the norm's MUL output, the graph value hc_pre reads)
    constexpr int KU = 256;
    __shared__ __align__(16) float lo[HCF2_NT][KU];
    extern __shared__ __align__(16) float gate[];   // [nt][D*hc]
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int d0 = blockIdx.x * D;
    // weights first: the block's rows are hc runs of D consecutive Q6_K rows (D*210 bytes, 16-byte aligned: D % 8 == 0, checked in hcf_try2), copied to
    // shared memory with 16-byte cp.async while the prologue below sums the down kernel's slices (lanes reading single bytes from global memory got ~185 GB/s)
    constexpr int RB = (int) sizeof(block_q6_K);
    __shared__ __align__(16) uint8_t swu[NWB * RPW * RB];   // NWB*RPW = D*hc rows
    const int tid = warp * 32 + lane, nthr = 32 * blockDim.y;
    // everything else this block reads exists at launch (the down kernel is done): its sums, the stream inputs and the norm weights of its D columns. All
    // copied in the background at the start, small group first, so the prologue waits one memory trip instead of the prologue, the gated pre and the
    // weights each waiting their own (dependent phases were most of the kernel, 2026-12-12 ncu)
    const int ns = ssq ? hc : 1;   // the down kernel's sums a token (one a stream with the deferred norm)
    float * ps = gate + nt * D * hc;              // [nt][ns][KU] (atomic mode)
    float * xg = ps + (det ? 0 : nt * ns * KU);   // [nt][hc][D]: the stream inputs of this block's columns
    float * wg = xg + nt * hc * D;                // [hc][D]: the norm weights of them
#ifdef CP_ASYNC_AVAILABLE
    {
        const int pq = KU / 4, xq = D / 4;   // 16-byte pieces of a sum row, of a column run
        const int n_ps = det ? 0 : nt * ns * pq, n_xg = nt * hc * xq, n_wg = ssq ? hc * xq : 0;
        for (int i = tid; i < n_ps + n_xg + n_wg; i += nthr) {
            if (i < n_ps) {
                const int tc = i / pq, q = i % pq, t = tc / ns, c = tc % ns;
                cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(ps + tc * KU + 4 * q), part + ((int64_t) c * nt + t) * R + 4 * q);
            } else if (i < n_ps + n_xg) {
                const int j = i - n_ps, tc = j / xq, q = j % xq, t = tc / hc, c = tc % hc;
                cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(xg + tc * D + 4 * q), (const float *) ((const char *) xn + t * xn_nb1) + c * n_embd + d0 + 4 * q);
            } else {
                const int j = i - n_ps - n_xg, c = j / xq, q = j % xq;
                cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(wg + c * D + 4 * q), wn + c * n_embd + d0 + 4 * q);
            }
        }
        cp_async_commit_group();
    }
#else
    for (int i = tid; i < (det ? 0 : nt * ns * KU); i += nthr) { const int tc = i / KU, t = tc / ns, c = tc % ns; ps[i] = part[((int64_t) c * nt + t) * R + i % KU]; }
    for (int i = tid; i < nt * hc * D; i += nthr) { const int tc = i / D, t = tc / hc, c = tc % hc; xg[i] = ((const float *) ((const char *) xn + t * xn_nb1))[c * n_embd + d0 + i % D]; }
    for (int i = tid; i < (ssq ? hc * D : 0); i += nthr) { wg[i] = wn[(i / D) * n_embd + d0 + i % D]; }
#endif
    {
        const int per = D * RB / 16;   // 16-byte pieces a run
        for (int i = tid; i < hc * per; i += nthr) {
            const int c = i / per, o = 16 * (i % per);
            const uint8_t * src = w + (int64_t) (c * n_embd + d0) * row_bytes + o;
#ifdef CP_ASYNC_AVAILABLE
            cp_async_cg_16<256>(ggml_cuda_cvta_generic_to_shared(swu + c * D * RB + o), src);
#else
            *(int4 *) (swu + c * D * RB + o) = __ldg((const int4 *) src);
#endif
        }
#ifdef CP_ASYNC_AVAILABLE
        cp_async_commit_group();
#endif
    }
    if (dbg & 128) {   // copies done only
#ifdef CP_ASYNC_AVAILABLE
        cp_async_wait_all();
#endif
        return;
    }
    // rs from the slices' sums of squares: loaded while the copies above are in flight, one barrier for both
    __shared__ float rs[HCF2_NT][16];
    const int kps = KSD / hc;
    if (ssq && tid < nt * hc) {
        const int t = tid / hc, c = tid % hc;
        float v = 0.0f;
        for (int k = c * kps; k < (c + 1) * kps; ++k) { v += ssq[k * nt + t]; }
        rs[t][c] = rsqrtf(v / n_embd + eps);
    }
#ifdef CP_ASYNC_AVAILABLE
    cp_async_wait_group<1>();   // the small group (sums, inputs, norm weights); the weights may still be in flight
#endif
    __syncthreads();
    // the down kernel's K slices summed here (its blocks never wait for each other): ssq != null, the deferred norm: rs[t][c] from the slices' sums of
    // squares (stream c = slices c*kps .. c*kps+kps-1), each slice's partial scaled by its stream's rs. Then scale, bias, silu. Block 0 writes the scale
    // node's whole output (all R rows: the inject view and any other reader see the graph's values)
    for (int e = tid; e < nt * (blockIdx.x == 0 ? R : KU); e += nthr) {
        const int t = e / (blockIdx.x == 0 ? R : KU), r = e % (blockIdx.x == 0 ? R : KU);
        float v = 0.0f;
        if (det) {
#pragma unroll 8
            for (int k = 0; k < KSD; ++k) { v += __ldcg(&part[((int64_t) k * nt + t) * R + r]) * (ssq ? rs[t][k / kps] : 1.0f); }   // unrolled: all slices in flight (a rolled loop waited 8 L2 trips in a row)
        } else {
#pragma unroll 4
            for (int c = 0; c < ns; ++c) { v += (r < KU ? ps[(t * ns + c) * KU + r] : __ldcg(&part[((int64_t) c * nt + t) * R + r])) * (ssq ? rs[t][c] : 1.0f); }   // rows past KU: block 0 only (the inject rows)
        }
        v = v * sc + bi;
        if (blockIdx.x == 0) { sout[(int64_t) t * R + r] = v; }
        if (r < KU) { lo[t][r] = v / (1.0f + expf(-v)); }
    }
#ifdef CP_ASYNC_AVAILABLE
    cp_async_wait_all();
#endif
    __syncthreads();
    if (dbg & 256) { return; }   // weights staged and the prologue, no dots
    if constexpr (UPQ8) {
        // integer dots: silu(lo) quantized to q8_1 here (8 blocks a token), each row of Q6_K against it with the backend's own Q6_K x q8_1 dot
        // (vec_dot_q6_K_q8_1, as the generic matvec): 16 lanes a row, 2 ints of the row a lane
        __shared__ block_q8_1 loq[HCF2_NT][KU / QK8_1];
        for (int kb = warp; kb < nt * (KU / QK8_1); kb += blockDim.y) {
            const int t = kb / (KU / QK8_1), b = kb % (KU / QK8_1);
            const float x = lo[t][b * QK8_1 + lane];
            float amax = fabsf(x), sum = x;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) { amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, o, 32)); sum += ggml_cuda_shfl_xor(sum, o, 32); }
            const float d = __fdiv_rn(amax, 127.0f);   // the IEEE division of quantize_q8_1 (30e6fc8981)
            loq[t][b].qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(__fdiv_rn(x, d));
            if (lane == 0) { loq[t][b].ds = make_half2(d, sum); }
        }
        __syncthreads();
        const int half = lane / 16, iqs = 2 * (lane % 16);   // VDR_Q6_K_Q8_1_MMVQ = 2 ints a call, QI6_K = 32 ints a row
#pragma unroll
        for (int r0 = 0; r0 < RPW; r0 += 2) {
            const int j = warp * RPW + r0 + half;
            const void * row = swu + j * RB;
#pragma unroll
            for (int t = 0; t < HCF2_NT; ++t) {
                if (t >= nt) { continue; }
                float v = vec_dot_q6_K_q8_1(row, loq[t], 0, iqs);
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) { v += ggml_cuda_shfl_xor(v, o, 32); }
                if (lane % 16 == 0) { gate[t * D * hc + j] = v; }
            }
        }
    } else {
    // lane l holds q values l, l+32, l+64, l+96 of each 128-half
        uint8_t ql[RPW][4], qh[RPW][2];
        int8_t  scl[RPW][8];
        float   dw[RPW];
        const int is = lane / 16;
    #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const block_q6_K * b = (const block_q6_K *) (swu + (warp * RPW + r) * RB);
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
    }
    __syncthreads();
    if (dbg & 16) { return; }   // no gated pre, no q8
    float y_own = 0.0f;   // D = 32: thread (warp t, lane dd) writes column d0 + dd of token t (nt * D <= nthr)
    for (int e = tid; e < nt * D; e += nthr) {
        const int t = e / D, dd = e % D, d = d0 + dd;
        if (d >= n_embd) { continue; }
        float s = 0.0f;
        for (int c = 0; c < hc; ++c) {
            float xv = xg[(t * hc + c) * D + dd];
            if (ssq) {
                xv *= rs[t][c] * wg[c * D + dd];
                if (xn_out) { ((float *) ((char *) xn_out + t * xn_nb1))[c * n_embd + d] = xv; }
            }
            s += xv / (1.0f + expf(-gate[t * D * hc + c * D + dd]));
        }
        y_own = pre_scale * s;
        ((float *) ((char *) dst + t * dst_nb1))[d] = y_own;
    }
    // producer writes q8 (q8-store-fork.cuh). D = 32: the block's columns are one q8_1 block a token and warp t holds token t's 32 values: quantized
    // here from registers. No counter, no fence, no reload from global memory (that chain cost a q8_0 matvec 9.1 us a call at 100 W, 2026-12-13)
    if (q8 && !(dbg & 32) && D == QK8_1) {
        if (warp < nt) { q8_store_warp_fork(y_own, q8 + (int64_t) warp * q8_row_blocks + d0 / QK8_1, lane); }
    } else if (q8 && !(dbg & 32)) {
        // D < 32: a q8_1 block spans 32 / D blocks' columns; the last block of each group to finish quantizes it (D divides 32, checked by the
        // caller), and resets its counter for the next call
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

// the second form's scratch (hcf_try2): any q8_0 matvec of at most HCF2_NT columns, K a multiple of 256 and at most HCF2_RMAX rows
static size_t hcf2_scratch(const ggml_tensor * node) {
    if (node->op != GGML_OP_MUL_MAT || node->src[0]->type != GGML_TYPE_Q8_0 || node->src[1]->type != GGML_TYPE_F32 || node->ne[1] > HCF2_NT ||
        node->ne[2] != 1 || node->ne[3] != 1) {
        return 0;
    }
    const int64_t K = node->src[0]->ne[0], R = node->src[0]->ne[1];
    if (K % 256 != 0 || R > HCF2_RMAX) {
        return 0;
    }
    return (size_t) (K / 256 * (R + 1) + K / 32) * node->ne[1] * sizeof(float);   // slice partials and sums of squares at the smallest slice (256), q8 counters (hcf_try2)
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
    // the gated hc_post in front (qwen4exp build_hc_combine: sigmoid(inject), scale, DSV4_HC_POST with identity comb) when the stream norm reads it:
    // the down kernel forms the post's output from x and the residual and writes it (block column 0)
    const ggml_tensor * hpost = nullptr, * hsig = nullptr, * hsc = nullptr;
    if (cgraph->nodes[i]->op == GGML_OP_UNARY) {
        hsig = cgraph->nodes[i];
        int j = i + 1;
        if (j + 1 >= cgraph->n_nodes || ggml_get_unary_op(hsig) != GGML_UNARY_OP_SIGMOID) { return 0; }
        hsc = cgraph->nodes[j]; hpost = cgraph->nodes[j + 1];
        if (hsc->op != GGML_OP_SCALE || hsc->src[0] != hsig || ggml_get_op_params_f32(hsc, 1) != 0.0f || hpost->op != GGML_OP_DSV4_HC_POST || hpost->src[2] != hsc ||
            hpost->src[3] != nullptr || ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, j) != 1 ||
            (hsig->flags & GGML_TENSOR_FLAG_OUTPUT) || (hsc->flags & GGML_TENSOR_FLAG_OUTPUT) || hsig->type != GGML_TYPE_F32 || hsc->type != GGML_TYPE_F32) {
            return 0;
        }
        const ggml_tensor * px = hpost->src[0], * pr = hpost->src[1], * pw = hsig->src[0];
        const int64_t ne0 = hpost->ne[0], hcn = hpost->ne[1], ntk = hpost->ne[2];
        if (hpost->type != GGML_TYPE_F32 || px->type != GGML_TYPE_F32 || pr->type != GGML_TYPE_F32 || pw->type != GGML_TYPE_F32 || !ggml_is_contiguous(hpost) ||
            !ggml_is_contiguous(pr) || !ggml_are_same_shape(pr, hpost) || px->ne[0] != ne0 || px->ne[1] != ntk || px->nb[0] != 4 || px->nb[1] % 16 != 0 ||
            (uintptr_t) px->data % 16 != 0 || hsig->ne[0] != hcn || hsig->ne[1] != ntk || pw->nb[0] % 4 != 0 || pw->nb[1] % 4 != 0) {
            return 0;
        }
        const char * d0 = (const char *) hpost->data, * d1 = d0 + ggml_nbytes(hpost);
        for (const ggml_tensor * t : { px, pr, pw }) {   // the post's output is written while other blocks read its inputs: no overlap
            const char * a0 = (const char *) t->data, * a1 = a0 + ggml_nbytes(t);
            if (a0 < d1 && d0 < a1) { return 0; }
        }
        j += 2;
        while (j < cgraph->n_nodes && hcf_is_view(cgraph->nodes[j]->op)) { ++j; }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_RMS_NORM || cgraph->nodes[j]->src[0] != hpost) { return 0; }
        i = j;
    }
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
        K % 256 != 0 || up->ne[1] != nt || silu->ne[1] != nt) {
        return 0;
    }
    const ggml_tensor * xs = pre->src[0];
    const int n_embd = (int) xs->ne[0], hc = (int) xs->ne[1];
    if (xs->type != GGML_TYPE_F32 || pre->type != GGML_TYPE_F32 || xs->ne[2] != nt || ggml_get_op_params_i32(pre, 1) == 0 || !ggml_is_contiguous(xs) || !ggml_is_contiguous(pre) || pre->ne[1] != nt ||
        (int64_t) n_embd * hc != up->ne[0] || (int64_t) n_embd * hc != K || up->src[0]->nb[1] != sizeof(block_q6_K) || down->src[0]->nb[1] != (size_t) (K / 32) * 34) {
        return 0;
    }
    if (rms && (rms->ne[0] != n_embd || rms->ne[1] != hc || rms->ne[2] != nt || n_embd % 256 != 0 || n_embd % 4 != 0 || ggml_nbytes(nmul) != ggml_nbytes(down->src[1]))) {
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
    // the norm's output: written only when a node past the fused group (or the graph's caller) reads it; down and pre read it inside the kernels.
    // GGML_CUDA_HCF_XN=1 always writes it (dev, W2 of fuser-accounting.md)
    bool xn_read = false;
    if (nmul) {
        static const bool xn_always = getenv("GGML_CUDA_HCF_XN") && atoi(getenv("GGML_CUDA_HCF_XN")) != 0;
        xn_read = xn_always || (nmul->flags & GGML_TENSOR_FLAG_OUTPUT);
        for (int j = idx[3] + 1; j < cgraph->n_nodes && !xn_read; ++j) {
            const ggml_tensor * t = cgraph->nodes[j];
            for (int k = 0; k < GGML_MAX_SRC && !xn_read; ++k) {
                const ggml_tensor * s0 = t->src[k];
                xn_read = s0 && (s0 == nmul || s0->data == nmul->data || (s0->view_src && s0->view_src->data == nmul->data));
            }
        }
    }
    constexpr int RPW = 4;
    // slice reduce: default atomic sums in the down kernel (one a stream: hc x R x nt floats); GGML_CUDA_HCF_DET=1 keeps every slice's partial and sums them in
    // order in the up kernel (bit-exact between runs, more L2 reads: each up block reads all KSD x R x nt)
    // default: every slice's partial, summed in order by the up kernel (bit-exact, no zeroing). GGML_CUDA_HCF_ATOMIC=1:
    // atomic sums a stream in the down kernel, which need a memset before every call (a graph node and its gap, 80 a Qwen4 token)
    static const int det = !(getenv("GGML_CUDA_HCF_ATOMIC") && atoi(getenv("GGML_CUDA_HCF_ATOMIC")) != 0);
    // K slice of a down block: estimated per shape and card (hcmix-pick-fork.h): bytes a busiest SM moves plus a memory latency a wave of blocks.
    // Card numbers from the driver: SMs, memory bandwidth (clock x 2 x bus width). HCF2_LAT_S: DRAM load latency of the cards measured (~0.6 us on a 3090).
    // GGML_CUDA_HCF_KB 256|512|1024 forces a slice (dev, to check the estimate)
    constexpr double HCF2_LAT_S = 0.6e-6;
    static double bw[GGML_CUDA_MAX_DEVICES] = {};
    if (bw[ctx.device] == 0.0) {
        int clk_khz = 0, bus_bits = 0;
        const int card = ggml_cuda_info().devices[ctx.device].physical_device;
        CUDA_CHECK(cudaDeviceGetAttribute(&clk_khz, cudaDevAttrMemoryClockRate, card));
        CUDA_CHECK(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, card));
        bw[ctx.device] = 2.0 * clk_khz * 1e3 * bus_bits / 8;
    }
    // block slots of each kernel on this card (SMs x resident blocks, CUDA occupancy API): a block past the slots waits a whole wave
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    auto occ = [&](const void * k, size_t sh, int threads) { int n = 0; CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k, threads, sh)); return n; };
    auto slots = [&](const void * k, size_t sh) { return nsm * std::max(occ(k, sh, 256), 1); };
    // down weights: straight into registers (default) or via shared memory (GGML_CUDA_HCF_DREG=0)
    static const bool wreg = !(getenv("GGML_CUDA_HCF_DREG") && atoi(getenv("GGML_CUDA_HCF_DREG")) == 0);
    const int slots_down[3] = { slots(wreg ? (const void *) hcf2_down<256, true> : (const void *) hcf2_down<256, false>, (size_t) nt * 256 * 4),
                                slots(wreg ? (const void *) hcf2_down<512, true> : (const void *) hcf2_down<512, false>, (size_t) nt * 512 * 4),
                                slots(wreg ? (const void *) hcf2_down<1024, true> : (const void *) hcf2_down<1024, false>, (size_t) nt * 1024 * 4) };
    // up dots: integer (silu(lo) as q8_1, the backend's Q6_K dot; default) or float (GGML_CUDA_HCF_UPQ8=0)
    static const bool upq8 = !(getenv("GGML_CUDA_HCF_UPQ8") && atoi(getenv("GGML_CUDA_HCF_UPQ8")) == 0);
    // up: the same block for every slice (det reads the partials from L2: staging them in shared memory cut the blocks an SM, +1348 us a Qwen4 token, 2026-12-12)
    // its columns a block (D = warps x RPW / hc: 8, 16 or 32 warps), each candidate with its own slots; the slice is picked with the 8-warp block as before,
    // then the block by the bytes the busiest SM moves (hcmix-pick-fork.h). GGML_CUDA_HCF_UPW 8|16|32 forces the warps (dev, to check the estimate)
    const auto up_sh = [&](int Dc) { return (size_t) (nt * Dc * hc + (det ? 0 : nt * (rms ? hc : 1) * KU) + nt * hc * Dc + hc * Dc) * sizeof(float); };
    const auto up_ok = [&](int nwb) {   // whole columns, runs of D Q6_K rows in 16-byte pieces, whole q8_1 blocks from 32 / D blocks
        const int Dc = nwb * RPW / hc;
        return nwb * RPW % hc == 0 && Dc % 8 == 0 && 32 % Dc == 0 && n_embd % Dc == 0;
    };
    // the driver's own count (0: the block does not fit an SM, e.g. 32 warps at more registers a thread than a full SM holds: never launched)
    const int up_slots[3] = {
        up_ok(8)  ? nsm * occ(upq8 ? (const void *) hcf2_up_q6k<RPW, true, 8>  : (const void *) hcf2_up_q6k<RPW, false, 8>,  up_sh(8 * RPW / hc),  256)  : 0,
        up_ok(16) ? nsm * occ(upq8 ? (const void *) hcf2_up_q6k<RPW, true, 16> : (const void *) hcf2_up_q6k<RPW, false, 16>, up_sh(16 * RPW / hc), 512)  : 0,
        up_ok(32) ? nsm * occ(upq8 ? (const void *) hcf2_up_q6k<RPW, true, 32> : (const void *) hcf2_up_q6k<RPW, false, 32>, up_sh(32 * RPW / hc), 1024) : 0 };
    const int su = up_slots[0] > 0 ? up_slots[0] : up_slots[1] > 0 ? up_slots[1] : up_slots[2];
    if (su <= 0) {
        return 0;
    }
    const int slots_up[3] = { su, su, su };
    const int D8 = (up_slots[0] > 0 ? 8 : up_slots[1] > 0 ? 16 : 32) * RPW / hc;
    const hcf2_pick_fork pick = hcf2_pick_kb_fork(K, R, nt, n_embd, rms != nullptr, n_embd / D8, rms ? hc : 1, det, slots_down, slots_up, HCF2_LAT_S * bw[ctx.device] / nsm);
    static const int kb_env = getenv("GGML_CUDA_HCF_KB") ? atoi(getenv("GGML_CUDA_HCF_KB")) : 0;
    const int KB = kb_env == 256 || kb_env == 512 || kb_env == 1024 ? kb_env : pick.kb;
    static const int upw_env = getenv("GGML_CUDA_HCF_UPW") ? atoi(getenv("GGML_CUDA_HCF_UPW")) : 0;
    const double up_sums = KB > 0 ? (double) (det ? K / KB : (rms ? hc : 1)) * R * nt * sizeof(float) : 0.0;   // what every up block reads of the down kernel
    const hcf2_pick_up_fork upick = hcf2_pick_up_warps_fork(n_embd, hc, RPW, up_sums, up_slots, nsm, HCF2_LAT_S * bw[ctx.device] / nsm);
    const int NW = (upw_env == 8 || upw_env == 16 || upw_env == 32) && up_slots[upw_env == 8 ? 0 : upw_env == 16 ? 1 : 2] > 0 ? upw_env : upick.warps;
    if (NW == 0) {
        return 0;
    }
    const int D = NW * RPW / hc;
    if (D % 8 != 0 || (uintptr_t) up->src[0]->data % 16 != 0) { return 0; }   // the up kernel copies runs of D Q6_K rows (D*210 bytes) in 16-byte pieces
    {   // ... and the down sums (rows of R floats), its stream inputs and norm weights (runs of D floats) in 16-byte pieces
        const ggml_tensor * xin = rms ? (hpost ? hpost : rms->src[0]) : xs;
        if (R % 4 != 0 || (uintptr_t) xin->data % 16 != 0 || xs->nb[2] % 16 != 0 || (nmul && (uintptr_t) nmul->src[1]->data % 16 != 0)) { return 0; }
    }
    if (KB == 0 || nt > HCF2_NT || hc > 16 || K % KB != 0 || (rms && n_embd % KB != 0) || (uintptr_t) down->src[0]->data % 16 != 0) {   // rs of 16 streams in shared memory (up)
        return 0;
    }
    const int KSD = K / KB;
    // rows a down block (a warp a row), for the slice picked: by the bytes the busiest SM moves (hcmix-pick-fork.h), each candidate with the driver's own
    // slots (0: does not fit). GGML_CUDA_HCF_DRB 8|16|32 forces the rows (dev, to check the estimate)
    const auto down_fn = [&](int rb) -> const void * {
        #define HCF2_DOWN_K(RBX) (wreg ? (KB == 256 ? (const void *) hcf2_down<256, true, RBX> : KB == 512 ? (const void *) hcf2_down<512, true, RBX> : (const void *) hcf2_down<1024, true, RBX>) \
                                       : (KB == 256 ? (const void *) hcf2_down<256, false, RBX> : KB == 512 ? (const void *) hcf2_down<512, false, RBX> : (const void *) hcf2_down<1024, false, RBX>))
        return rb == 8 ? HCF2_DOWN_K(8) : rb == 16 ? HCF2_DOWN_K(16) : HCF2_DOWN_K(32);
        #undef HCF2_DOWN_K
    };
    const int down_slots[3] = { nsm * occ(down_fn(8), (size_t) nt * KB * 4, 256), nsm * occ(down_fn(16), (size_t) nt * KB * 4, 512), nsm * occ(down_fn(32), (size_t) nt * KB * 4, 1024) };
    // measured 12-13 (Qwen4, 3090, night): 8 rows 39.3 us a call, 16 rows 39.6, 32 rows 42.4: the byte estimate prefers 32 and is wrong for the down kernel, so 8 is the default
    // until the estimate is fixed; GGML_CUDA_HCF_DRB=0 gives the estimate's pick
    static const int drb_env = getenv("GGML_CUDA_HCF_DRB") ? atoi(getenv("GGML_CUDA_HCF_DRB")) : 8;
    const hcf2_pick_down_fork dpick = hcf2_pick_down_rows_fork(K, R, nt, KB, down_slots, nsm, HCF2_LAT_S * bw[ctx.device] / nsm);
    const int RB = (drb_env == 8 || drb_env == 16 || drb_env == 32) && down_slots[drb_env == 8 ? 0 : drb_env == 16 ? 1 : 2] > 0 ? drb_env : dpick.rows;
    if (RB == 0) {
        return 0;
    }
    static bool said[3] = {};
    const int form = hpost ? 2 : rms != nullptr;
    if (!said[form]) {
        said[form] = true;
        GGML_LOG_WARN("hc fuse (merged inject, q6_K up%s): %s K=%d R=%d K_up=%d n_embd=%d hc=%d tokens=%d: down grid %dx%d of %d rows (K slice %d: est. down %.0f + up %.0f bytes a wave; slots at 8/16/32 rows: %d/%d/%d, est. %.0f bytes a busiest SM), up grid %d of %d warps (slots at 8/16/32 warps: %d/%d/%d, est. %.0f bytes a busiest SM), 2 kernels for %d\n",
                      hpost ? ", gated hc_post and norm in front" : rms ? ", norm in front" : "", down->name, K, R, KU, n_embd, hc, nt, (R + RB - 1) / RB, KSD, RB,
                      KB, pick.est_down, pick.est_up, down_slots[0], down_slots[1], down_slots[2], dpick.est, n_embd / D, NW, up_slots[0], up_slots[1], up_slots[2], upick.est, hpost ? 11 : rms ? 8 : 7);
    }
    cudaStream_t st = ctx.stream();
    // layout: q8 counters, then the sums (zeroed together by one memset), then the slices' sums of squares
    ggml_cuda_pool_alloc<float> buf(ctx.pool(), (size_t) (K / 32 + KSD * R + KSD) * nt);   // within hcf2_scratch (KB >= 256)
    unsigned * q8_cnt = (unsigned *) buf.get();   // the q8 tail's counters (n_embd / 32 a token): zeroed by the down kernel, or by the atomic mode's memset
    float    * part   = buf.get() + (size_t) K / 32 * nt;
    float    * ssq    = part + (size_t) KSD * R * nt;   // the down slices' sums of squares (deferred norm)
    // producer writes q8: pre's q8_1 copy into the slot of the matvec that reads it next (the layer's input), so it runs without its quantize
    int q8_pad = 0;
    void * q8 = (32 % D == 0 && n_embd % MATRIX_ROW_PADDING == 0) ? ggml_cuda_q8_producer_slot_fork(ctx, cgraph, first, idx[3], pre, &q8_pad, false) : nullptr;
    // the q8 tail's counters: this call's buffer, zeroed by the down kernel (no memset node, no shared per-graph region to clear)
    // dev stage timing: bits 1 down launch only, 2 down no dots, 128 up weights only, 256 up no dots, 8 up launch only, 16 up no pre, 32 up no q8, 64 no counter memset (wrong values: timing only)
    static const int dbg = getenv("GGML_CUDA_HCF_DBG") ? atoi(getenv("GGML_CUDA_HCF_DBG")) : 0;
    if (!(dbg & 64) && !det) {   // atomic mode: the down kernel's sums (after the unused counter words, one memset)
        CUDA_CHECK(cudaMemsetAsync(q8_cnt, 0, (size_t) (K / 32 + (rms ? hc : 1) * R) * nt * sizeof(float), ctx.stream()));
    }
    float sc, bi;
    memcpy(&sc, (const float *) scale->op_params + 0, sizeof(float));
    memcpy(&bi, (const float *) scale->op_params + 1, sizeof(float));
    const float pre_scale = ggml_get_op_params_f32(pre, 0);
    #define HCF2_DOWN_K(RBX) (wreg ? (KB == 256 ? hcf2_down<256, true, RBX> : KB == 512 ? hcf2_down<512, true, RBX> : hcf2_down<1024, true, RBX>) \
                                   : (KB == 256 ? hcf2_down<256, false, RBX> : KB == 512 ? hcf2_down<512, false, RBX> : hcf2_down<1024, false, RBX>))
    auto down_k = RB == 8 ? HCF2_DOWN_K(8) : RB == 16 ? HCF2_DOWN_K(16) : HCF2_DOWN_K(32);
    #undef HCF2_DOWN_K
    down_k<<<dim3((R + RB - 1) / RB, KSD), 32 * RB, (size_t) nt * KB * sizeof(float), st>>>(
        (const uint8_t *) down->src[0]->data, down->src[0]->nb[1], (const float *) down->src[1]->data, down->src[1]->nb[1], R, nt, part, det, ssq,
        rms ? (const float *) (hpost ? hpost->src[1]->data : rms->src[0]->data) : nullptr, nmul ? (const float *) nmul->src[1]->data : nullptr, n_embd,
        hpost ? (const float *) hpost->src[0]->data : nullptr, hpost ? (int64_t) (hpost->src[0]->nb[1] / 4) : 0,
        hpost ? (const float *) hsig->src[0]->data : nullptr, hpost ? (int64_t) (hsig->src[0]->nb[0] / 4) : 0, hpost ? (int64_t) (hsig->src[0]->nb[1] / 4) : 0,
        1.0f, hpost ? ggml_get_op_params_f32(hsc, 0) : 0.0f, hpost ? (float *) hpost->data : nullptr,
        q8 && det && D != QK8_1 ? q8_cnt : nullptr, n_embd / 32 * nt, dbg);   // D = 32: the up block quantizes its own columns, no counters
    const size_t sh_up = up_sh(D);   // gate, sums, inputs, norm weights (hcf2_up_q6k)
    auto up_k = NW == 8  ? (upq8 ? hcf2_up_q6k<RPW, true, 8>  : hcf2_up_q6k<RPW, false, 8>)
              : NW == 16 ? (upq8 ? hcf2_up_q6k<RPW, true, 16> : hcf2_up_q6k<RPW, false, 16>)
                         : (upq8 ? hcf2_up_q6k<RPW, true, 32> : hcf2_up_q6k<RPW, false, 32>);
    up_k<<<n_embd / D, dim3(32, NW), sh_up, st>>>(
        (const uint8_t *) up->src[0]->data, up->src[0]->nb[1], part, det, KSD, R, sc, bi, (float *) scale->data, rms ? ssq : nullptr,
        rms ? ggml_get_op_params_f32(rms, 0) : 0.0f, nt,
        rms ? (const float *) (hpost ? hpost->data : rms->src[0]->data) : (const float *) xs->data, xs->nb[2], (float *) pre->data, pre->nb[1], n_embd, hc, D, pre_scale,
        (block_q8_1 *) q8, q8_pad / QK8_1, q8_cnt, nmul ? (const float *) nmul->src[1]->data : nullptr, xn_read ? (float *) nmul->data : nullptr, dbg);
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
