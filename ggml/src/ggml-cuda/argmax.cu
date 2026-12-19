#include <algorithm>
#include <cstdint>

#include "argmax.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "sum.cuh"

static __global__ void argmax_f32(
        const float * __restrict__ x, int32_t * __restrict__ dst,
        const int32_t ncols, const int64_t s00, const int64_t s01) {
    const int64_t row = blockIdx.x;

    float maxval = -INFINITY;
    int   argmax = -1;
    const float * rowx = x + row * s01;

    const auto take = [&](const float val, const int col) {
        if (val > maxval || (argmax < 0 && val == maxval)) {
            maxval = val;
            argmax = col;
        }
    };
    // fork: one block reads the whole row, so a vocabulary row (248k logits, 1 MB) was bound by one load in flight per
    // thread: 80 us a call on the decode's critical path. Four 16-byte loads in flight per thread; columns stay in
    // increasing order per thread, so the first maximum still wins.
    if (s00 == 1 && ncols % 4 == 0 && (reinterpret_cast<uintptr_t>(rowx) % 16) == 0) {   // upstream: rows may be strided (s00 > 1)
        const float4 * rowv = reinterpret_cast<const float4 *>(rowx);
        const int64_t nv = ncols / 4;
        constexpr int unroll = 4;
        int64_t i = threadIdx.x;
        for (; i + (unroll - 1) * blockDim.x < nv; i += unroll * blockDim.x) {
            float4 v[unroll];
#pragma unroll
            for (int u = 0; u < unroll; ++u) {
                v[u] = rowv[i + u * blockDim.x];
            }
#pragma unroll
            for (int u = 0; u < unroll; ++u) {
                const int c = 4 * (int) (i + u * blockDim.x);
                take(v[u].x, c); take(v[u].y, c + 1); take(v[u].z, c + 2); take(v[u].w, c + 3);
            }
        }
        for (; i < nv; i += blockDim.x) {
            const float4 v = rowv[i];
            const int c = 4 * (int) i;
            take(v.x, c); take(v.y, c + 1); take(v.z, c + 2); take(v.w, c + 3);
        }
    } else {
        for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
            take(rowx[col * s00], col);
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int    max_warps = 1024 / WARP_SIZE;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }

        __syncthreads();

        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];
                argmax = shared_argmax[lane_id];
            }
#pragma unroll
            for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
                const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
                const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
                if (val > maxval) {
                    maxval = val;
                    argmax = col;
                }
            }
        }
    }

    if (warp_id == 0 && lane_id == 0) {
        // a row with no value above -FLT_MAX (all NaN or all -inf) found no column: answer 0 like the CPU op, not -1,
        // because the result is used as a row index (DSpark markov head: get_rows(markov_w1, argmax) read one row
        // before the weight and faulted with "illegal memory access")
        dst[row] = argmax < 0 ? 0 : argmax;
    }
}

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);

    GGML_ASSERT(ggml_is_matrix(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    const float * src0_d = (const float *) src0->data;
    int32_t     * dst_d  = (int32_t     *) dst->data;

    cudaStream_t stream = ctx.stream();

    const int64_t num_blocks = nrows;
    const int64_t num_threads = std::min<int64_t>(1024, (ne00 + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE);
    GGML_ASSERT(ne00 <= INT32_MAX - num_threads);
    const dim3 blocks_dim(num_threads, 1, 1);
    const dim3 blocks_num(num_blocks, 1, 1);

    argmax_f32<<<blocks_num, blocks_dim, 0, stream>>>(
        src0_d, dst_d, ne00, src0->nb[0] / sizeof(float), src0->nb[1] / sizeof(float));
}
