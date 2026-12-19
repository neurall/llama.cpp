// fork: producer writes q8. A producer kernel that writes a matvec's f32 input also writes its q8_1 copy into the matvec's reuse slot
// (ggml_cuda_q8_producer_slot_fork, fusion.cu), so the matvec runs without its quantize kernel. The math is quantize_q8_1's (quantize.cu) bit for bit.
#pragma once

#include "common.cuh"
#include "common-reduce.cuh"

// one full warp holds the 32 values of one q8_1 block (lane i: value i), writes block b
static __device__ __forceinline__ void q8_store_warp_fork(const float y, block_q8_1 * b, const int lane) {
    const float  amax = warp_reduce_max(fabsf(y));
    const float  d    = __fdiv_rn(amax, 127.0f);
    const int8_t q    = amax == 0.0f ? 0 : roundf(__fdiv_rn(y, d));
    const int    sum  = warp_reduce_sum((int) q);
    b->qs[lane] = q;
    if (lane == 0) {
        b->ds = make_half2(d, d * sum);
    }
}

// a kernel whose blocks each write rows [r0, r0 + nr) of ncols f32 columns (dst + c*col_stride) also writes their q8_1 copy: the last block to finish
// a 32-row group quantizes it (one warp a column). cnt: one zeroed counter a group a column, reset here for the next call. Call from every thread
// of the block after its dst writes; needs blockDim.x == 32 (one warp a column, the columns looped over the block's warps). Rows past the
// matrix end must be padding the caller zeroes itself: here every group holds 32 rows.
static __device__ __forceinline__ void q8_tail_fork(const float * dst, const int64_t col_stride, const int r0, const int nr, const int ncols,
                                                    block_q8_1 * q8, const int64_t q8_col_blocks, unsigned * cnt) {
    __shared__ unsigned q8_last_mask;   // bit g - g0: this block finished group g
    const int g0 = r0 / 32, g1 = (r0 + nr - 1) / 32;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x, nw = blockDim.y;
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        unsigned m = 0;
        for (int g = g0; g <= g1; ++g) {
            const int lo = max(r0, g * 32), hi = min(r0 + nr, g * 32 + 32);
            if (atomicAdd(&cnt[g], (unsigned) (hi - lo)) + (unsigned) (hi - lo) == 32u) { m |= 1u << (g - g0); }
        }
        q8_last_mask = m;
    }
    __syncthreads();
    const unsigned m = q8_last_mask;
    if (m == 0) {
        return;
    }
    __threadfence();
    for (int g = g0; g <= g1; ++g) {
        if (!(m >> (g - g0) & 1u)) { continue; }
        for (int c = threadIdx.y; c < ncols; c += nw) {
            const float y = __ldcg(dst + c * col_stride + g * 32 + threadIdx.x);
            q8_store_warp_fork(y, q8 + c * q8_col_blocks + g, threadIdx.x);
        }
        if (tid == 0) { cnt[g] = 0; }
    }
}

// q8_tail_fork for a kernel where one warp of the block holds the finished rows (dense mmvq: its other warps have left). Same counters and math.
static __device__ __forceinline__ void q8_tail_warp_fork(const float * dst, const int64_t col_stride, const int r0, const int nr, const int ncols,
                                                         block_q8_1 * q8, const int64_t q8_col_blocks, unsigned * cnt) {
    const int lane = threadIdx.x;
    const int g0 = r0 / 32, g1 = (r0 + nr - 1) / 32;
    __threadfence();
    __syncwarp();
    unsigned m = 0;
    if (lane == 0) {
        for (int g = g0; g <= g1; ++g) {
            const int lo = max(r0, g * 32), hi = min(r0 + nr, g * 32 + 32);
            if (atomicAdd(&cnt[g], (unsigned) (hi - lo)) + (unsigned) (hi - lo) == 32u) { m |= 1u << (g - g0); }
        }
    }
    m = __shfl_sync(0xffffffffu, m, 0);
    if (m == 0) {
        return;
    }
    __threadfence();
    for (int g = g0; g <= g1; ++g) {
        if (!(m >> (g - g0) & 1u)) { continue; }
        for (int c = 0; c < ncols; ++c) {
            const float y = __ldcg(dst + c * col_stride + g * 32 + lane);
            q8_store_warp_fork(y, q8 + c * q8_col_blocks + g, lane);
        }
        if (lane == 0) { cnt[g] = 0; }
    }
}
