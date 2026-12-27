#include "common-context.cuh"
#include "common-reduce.cuh"
#include "argsort.cuh"
#include "top-k.cuh"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

// fork: false on a card under Turing: its kernels come from CUDA 12 (13 cannot build them), whose CUB names its own kernels differently from the CUB in this
// host code: none of CUB's launches finds its kernel there, so the paths without CUB run
#ifdef GGML_CUDA_USE_CUB
bool ggml_cuda_cub_fork();   // ggml-cuda.cu
#else
static bool ggml_cuda_cub_fork() { return false; }
#endif  // GGML_CUDA_USE_CUB

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

// fork: one row in one block, the radix select above in a single launch. Decode in sparse attention picks the top blocks of one row per layer
// (Qwen3.8, 12 layers a token): the CUB sort below 4096 columns took 20 us a row and the radix path above (11 launches) 32 us; one block reads the row
// from L2 five times instead (2026-11-20 trace, one card: 243 and 390 us a token at 4k and 14k cells). Same selection as the radix path: every key above the
// k-th, then that many of the keys equal to it; the order is not defined. A histogram per warp: the first passes put most keys in a few bins.
#ifndef GGML_CUDA_TOP_K_ONE_BLOCK_MAX
#    define GGML_CUDA_TOP_K_ONE_BLOCK_MAX 16384
#endif // GGML_CUDA_TOP_K_ONE_BLOCK_MAX

template<int NT>
static __global__ void top_k_one_block(const float * __restrict__ src, int * __restrict__ dst, const int ncols, const int k) {
    constexpr int NBINS = 256;
    constexpr int NW    = NT / WARP_SIZE;
    __shared__ int      hist[NW][NBINS];
    __shared__ int      tot[NBINS];
    __shared__ int      scan[NBINS];
    __shared__ uint32_t s_prefix, s_mask;
    __shared__ int      s_rank, s_gt, s_eq;

    const int tid = threadIdx.x;
    const int w   = tid / WARP_SIZE;
    if (tid == 0) { s_prefix = 0; s_mask = 0; s_rank = k; s_gt = 0; s_eq = 0; }
    for (int shift = 32 - 8; shift >= 0; shift -= 8) {
        for (int i = tid; i < NW * NBINS; i += NT) { (&hist[0][0])[i] = 0; }
        __syncthreads();
        const uint32_t prefix = s_prefix, mask = s_mask;
        for (int c = tid; c < ncols; c += NT) {
            const uint32_t key = top_k_float_to_ordered(src[c]);
            if ((key & mask) == prefix) { atomicAdd(&hist[w][(key >> shift) & (NBINS - 1)], 1); }
        }
        __syncthreads();
        for (int b = tid; b < NBINS; b += NT) {
            int n = 0;
            for (int j = 0; j < NW; ++j) { n += hist[j][b]; }
            tot[b] = n;
        }
        __syncthreads();   // every bin's total before a thread reads another thread's bin below
        // the bin of the rank-th largest key, as top_k_radix_select's walk from the top bin, but as a scan: thread t holds bin NBINS-1-t and the keys in
        // the bins above it (one thread walking 256 bins took ~16 of a row's 20 us). Exactly one thread finds its bin; the walk stops at bin 0 as before
        const int rank0 = s_rank;
        if (tid < NBINS) { scan[tid] = tot[NBINS - 1 - tid]; }
        __syncthreads();
        for (int o = 1; o < NBINS; o <<= 1) {
            const int v = tid < NBINS && tid >= o ? scan[tid - o] : 0;
            __syncthreads();
            if (tid < NBINS) { scan[tid] += v; }
            __syncthreads();
        }
        if (tid < NBINS) {
            const int incl = scan[tid];
            const int excl = incl - tot[NBINS - 1 - tid];
            if (excl < rank0 && (incl >= rank0 || tid == NBINS - 1)) {
                s_rank   = rank0 - excl;
                s_prefix = prefix | ((uint32_t) (NBINS - 1 - tid) << shift);
                s_mask   = mask | ((uint32_t) (NBINS - 1) << shift);
            }
        }
        __syncthreads();
    }
    const uint32_t kth  = s_prefix;
    const int      rank = s_rank;
    for (int c = tid; c < ncols; c += NT) {   // as top_k_radix_gather
        const uint32_t key = top_k_float_to_ordered(src[c]);
        if (key > kth) {
            dst[atomicAdd(&s_gt, 1)] = c;
        } else if (key == kth) {
            const int pos = atomicAdd(&s_eq, 1);
            if (pos < rank) { dst[k - rank + pos] = c; }
        }
    }
}

static bool top_k_one_block_fits(const int64_t ncols, const int64_t nrows) {
    return nrows == 1 && ncols > GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC && ncols <= GGML_CUDA_TOP_K_ONE_BLOCK_MAX;
}

// fork: shared with the scratch mirror below (ggml_cuda_top_k_scratch_fork)
static constexpr int TOP_K_RADIX_BITS = 8;
static int top_k_radix_blocks_per_row(const int ncols) {
    return (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = TOP_K_RADIX_BITS;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = top_k_radix_blocks_per_row(ncols);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (top_k_one_block_fits(ncols, nrows)) {
        top_k_one_block<512><<<1, 512, 0, stream>>>(src0_d, dst_d, (int) ncols, (int) k);
        return;
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

    if (!ggml_cuda_cub_fork()) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}

// fork: the scratch the expert-cache pool lends a graph is computed per node before the graph runs (ggml_backend_cuda_node_scratch_fork, ggml-cuda.cu). This
// mirrors ggml_cuda_op_top_k: the same path tests, the pool allocations of the path in the same order, each from a multiple of 256 (as ggml_cuda_pool_scratch
// places them), added to `top`; CUB's temporary storage from CUB's own size query. tests/test-scratch-fork.cpp runs the op and checks the bytes.
#ifdef GGML_CUDA_USE_CUB
size_t ggml_cuda_argsort_cub_scratch_fork(const int ncols, const int nrows, const ggml_sort_order order, size_t top);   // argsort.cu
#endif  // GGML_CUDA_USE_CUB

static void top_k_take_fork(size_t & top, const size_t n) {
    if (n > 0) { top = GGML_PAD(top, 256) + n; }
}

// top_k_argsort_cuda: the sorted indices of a chunk of rows; under CUB the sort's own buffers on top, per chunk (freed after it): a full chunk or the last one
static size_t top_k_argsort_scratch_fork(const int64_t ncols, const int64_t nrows, const bool use_cub, size_t top) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);
    top_k_take_fork(top, (size_t) ncols * chunk_nrows * sizeof(int));
#ifdef GGML_CUDA_USE_CUB
    if (use_cub) {
        size_t need = ggml_cuda_argsort_cub_scratch_fork((int) ncols, (int) chunk_nrows, GGML_SORT_ORDER_DESC, top);
        if (nrows % chunk_nrows != 0) {
            need = std::max(need, ggml_cuda_argsort_cub_scratch_fork((int) ncols, (int) (nrows % chunk_nrows), GGML_SORT_ORDER_DESC, top));
        }
        return need;
    }
#else
    GGML_UNUSED(use_cub);
#endif  // GGML_CUDA_USE_CUB
    return top;
}

// top_k_radix_cuda: the row states and the block histograms of a chunk of rows
static size_t top_k_radix_scratch_fork(const int ncols, const int64_t nrows, size_t top) {
    constexpr int NBINS = 1 << TOP_K_RADIX_BITS;
    const int blocks_per_row = top_k_radix_blocks_per_row(ncols);
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);
    top_k_take_fork(top, (size_t) chunk_nrows * sizeof(top_k_radix_state));
    top_k_take_fork(top, (size_t) chunk_nrows * blocks_per_row * NBINS * sizeof(int));
    return top;
}

size_t ggml_cuda_top_k_scratch_fork(const ggml_tensor * dst, size_t top) {
    const ggml_tensor * src0  = dst->src[0];
    const int64_t       ncols = src0->ne[0];
    const int64_t       nrows = ggml_nrows(src0);
    const int64_t       k     = dst->ne[0];
    const int           device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;
    if (bitonic_short || bitonic_few_rows) {
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            return top_k_argsort_scratch_fork(ncols, nrows, false, top);
        }
    }
    if (top_k_one_block_fits(ncols, nrows)) {
        return top;   // no pool memory
    }
    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        return top_k_radix_scratch_fork((int) ncols, nrows, top);
    }
    if (!ggml_cuda_cub_fork()) {
        return top_k_radix_scratch_fork((int) ncols, nrows, top);
    }
#ifdef CUB_TOP_K_AVAILABLE
    {   // one DeviceTopK per row, one after another (each frees its storage)
        auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                     cuda::execution::output_ordering::unsorted);
        auto stream_env   = cuda::stream_ref{ (cudaStream_t) nullptr };
        auto env          = cuda::std::execution::env{ stream_env, requirements };
        auto indexes_in   = cuda::make_counting_iterator(0);
        size_t temp_storage_bytes = 0;
        CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, (const float *) nullptr, cuda::discard_iterator(), indexes_in, (int *) nullptr,
                             (int) ncols, (int) k, env));
        top_k_take_fork(top, temp_storage_bytes);
        return top;
    }
#elif defined(GGML_CUDA_USE_CUB)
    GGML_UNUSED(k);
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        return top_k_argsort_scratch_fork(ncols, nrows, true, top);
    }
    return top_k_radix_scratch_fork((int) ncols, nrows, top);
#else
    GGML_UNUSED(k);
    return top_k_radix_scratch_fork((int) ncols, nrows, top);
#endif  // CUB_TOP_K_AVAILABLE
}
