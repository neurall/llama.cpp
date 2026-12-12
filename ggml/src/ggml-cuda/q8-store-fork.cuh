// fork: producer writes q8. A producer kernel that writes a matvec's f32 input also writes its q8_1 copy into the matvec's reuse slot
// (ggml_cuda_q8_producer_slot_fork, fusion.cu), so the matvec runs without its quantize kernel. The math is quantize_q8_1's (quantize.cu) bit for bit.
#pragma once

#include "common.cuh"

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

