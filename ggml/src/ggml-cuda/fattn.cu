#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "ggml-fork.h"   // fork API
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-mma-f16-cases-fork.cuh"
#include "fattn-tile.cuh"
#include "fattn-vec.cuh"
#include "fattn.cuh"
#include "ggml-op-slots-fork.h"

#include <mutex>
#include <unordered_set>

thread_local size_t * ggml_cuda_fattn_plan_fork = nullptr;   // fork: launch_fattn plans instead of running (fattn-common.cuh)
bool ggml_cuda_fattn_f16_scratch_fork[GGML_CUDA_MAX_DEVICES] = {};   // fork: see fattn-common.cuh
int  ggml_cuda_fattn_force_fork = 0;   // fork: --moe fattn-kernel, a BEST_FATTN_KERNEL_* value (0: the rules of ggml_cuda_get_best_fattn_kernel)
bool ggml_cuda_fattn_rows_fork = true;   // fork: --moe fattn-rows=0: a gather over quantized K/V converts all of them (launch_fattn)

template <int ncols1>
__launch_bounds__(FATTN_KQ_STRIDE/2, 1)
static __global__ void flash_attn_mask_to_KV_max(
        const half2 * mask_ptr, int * KV_max_ptr, const int ne30, const int64_t s31, const uint3 ne33, const int64_t s33, const int k0_mask, const int n_rows) {
    const half2 * GGML_CUDA_RESTRICT mask   = mask_ptr;
    int         * GGML_CUDA_RESTRICT KV_max = KV_max_ptr;

    const int ne31     = gridDim.x;
    const int tid      = threadIdx.x;
    const int sequence = blockIdx.y;
    const int jt       = blockIdx.x;

    mask += fastmodulo(sequence, ne33)*s33 + jt*ncols1*s31;

    __shared__ int buf_iw[WARP_SIZE];
    if (tid < WARP_SIZE) {
        buf_iw[tid] = 1;
    }
    ggml_cuda_pdl_sync();
    __syncthreads();

    int KV_max_sj = (ne30 - 1) * FATTN_KQ_STRIDE;
    for (; KV_max_sj >= 0; KV_max_sj -= FATTN_KQ_STRIDE) {
        int all_inf = 1;

#pragma unroll
        for (int j = 0; j < ncols1; ++j) {
            if (jt*ncols1 + j >= n_rows) {
                break;   // fork: rows past the mask are the last tile's padding queries (their output is dropped): they see nothing
            }
            const float2 tmp = __half22float2(mask[j*s31 + KV_max_sj/2 + tid]);
            all_inf = all_inf && int(isinf(tmp.x)) && int(isinf(tmp.y));
        }

        all_inf = warp_reduce_all(all_inf);
        if (tid % WARP_SIZE == 0) {
            buf_iw[tid / WARP_SIZE] = all_inf;
        }
        __syncthreads();
        all_inf = buf_iw[tid % WARP_SIZE];
        __syncthreads();
        all_inf = warp_reduce_all(all_inf);

        if (!all_inf) {
            break;
        }
    }

    // If the break in the loop was not triggered, KV_max_sj is now -FATTN_KQ_STRIDE.
    // If the break was triggered it's the lower edge of the tile with the first non-masked values.
    // In either case, walk back the decrementation by FATTN_KQ_STRIDE.
    KV_max_sj += FATTN_KQ_STRIDE;

    if (threadIdx.x != 0) {
        return;
    }

    KV_max[sequence*ne31 + jt] = k0_mask + KV_max_sj;   // fork: the cells before the mask's first are all visible (llama_kv_cache::kq_mask_k0)
}

template <int ncols1>
void launch_fattn_mask_to_KV_max(const ggml_cuda_kernel_launch_params & params, const half2 * mask, int * KV_max, int iter_k, int64_t s31, uint3 ne33, int64_t s33,
        int k0_mask, int n_rows) {
    ggml_cuda_kernel_launch(flash_attn_mask_to_KV_max<ncols1>, params, mask, KV_max, iter_k, s31, ne33, s33, k0_mask, n_rows);
}

#define DECL_FATTN_MASK(ncols1) \
    template void launch_fattn_mask_to_KV_max<ncols1>(const ggml_cuda_kernel_launch_params &, const half2 *, int *, int, int64_t, uint3, int64_t, int, int)

DECL_FATTN_MASK(1);
DECL_FATTN_MASK(2);
DECL_FATTN_MASK(4);
DECL_FATTN_MASK(8);
DECL_FATTN_MASK(16);
DECL_FATTN_MASK(32);
DECL_FATTN_MASK(64);

#undef DECL_FATTN_MASK

template<int D> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_combine_results(
        const float  * VKQ_parts_ptr,
        const float2 * VKQ_meta_ptr,
        float * dst_ptr,
        const int parallel_blocks) {
    ggml_cuda_pdl_lc();
    const float  * GGML_CUDA_RESTRICT VKQ_parts = VKQ_parts_ptr;
    const float2 * GGML_CUDA_RESTRICT VKQ_meta  = VKQ_meta_ptr;
    float        * GGML_CUDA_RESTRICT dst       = dst_ptr;
    // Dimension 0: threadIdx.x
    // Dimension 1: blockIdx.x
    // Dimension 2: blockIdx.y
    // Dimension 3: blockIdx.z
    // Memory layout is permuted with [0, 2, 1, 3]

    const int ne01 = gridDim.x;
    const int ne02 = gridDim.y;

    const int col      = blockIdx.x;
    const int head     = blockIdx.y;
    const int sequence = blockIdx.z;

    const int j_dst_unrolled = (sequence*ne01 + col)*ne02 + head;

    VKQ_parts += j_dst_unrolled * parallel_blocks*D;
    VKQ_meta  += j_dst_unrolled * parallel_blocks;
    dst       += j_dst_unrolled *                 D;

    const int tid = threadIdx.x;
    __builtin_assume(tid < D);

    extern __shared__ float2 meta[];
    ggml_cuda_pdl_sync();
    for (int i = tid; i < 2*parallel_blocks; i += D) {
        ((float *) meta)[i] = ((const float *)VKQ_meta) [i];
    }

    __syncthreads();

    float kqmax = meta[0].x;
    for (int l = 1; l < parallel_blocks; ++l) {
        kqmax = max(kqmax, meta[l].x);
    }

    float VKQ_numerator   = 0.0f;
    float VKQ_denominator = 0.0f;
#if defined(GCN) || defined(CDNA)
    // compute the scales once in shared memory, the unrolled loop then needs few registers and keeps the occupancy
    __syncthreads();
    for (int l = tid; l < parallel_blocks; l += D) {
        meta[l].x = expf(meta[l].x - kqmax);
    }
    __syncthreads();
#pragma unroll 4
    for (int l = 0; l < parallel_blocks; ++l) {
        VKQ_denominator += meta[l].x * meta[l].y;
    }
#pragma unroll 8
    for (int l = 0; l < parallel_blocks; ++l) {
        VKQ_numerator += meta[l].x * VKQ_parts[(int64_t) l*D + tid];
    }
#else
#ifdef GGML_USE_HIP
#pragma unroll 8
#endif // GGML_USE_HIP
    for (int l = 0; l < parallel_blocks; ++l) {
        const float KQ_max_scale = expf(meta[l].x - kqmax);

        VKQ_numerator   += KQ_max_scale * VKQ_parts[l*D + tid];
        VKQ_denominator += KQ_max_scale * meta[l].y;
    }
#endif // defined(GCN) || defined(CDNA)

    dst[tid] = fattn_normalize(VKQ_numerator, VKQ_denominator);
}

template <int DV>
void launch_fattn_combine_results(const ggml_cuda_kernel_launch_params & params, const float * parts, const float2 * meta, float * dst, int parallel_blocks) {
    ggml_cuda_kernel_launch(flash_attn_combine_results<DV>, params, parts, meta, dst, parallel_blocks);
}

#define DECL_FATTN_COMBINE(DV) \
    template void launch_fattn_combine_results<DV>(const ggml_cuda_kernel_launch_params &, const float *, const float2 *, float *, int)

DECL_FATTN_COMBINE(40);
DECL_FATTN_COMBINE(64);
DECL_FATTN_COMBINE(72);
DECL_FATTN_COMBINE(80);
DECL_FATTN_COMBINE(96);
DECL_FATTN_COMBINE(112);
DECL_FATTN_COMBINE(128);
DECL_FATTN_COMBINE(160);
DECL_FATTN_COMBINE(256);
DECL_FATTN_COMBINE(512);

#undef DECL_FATTN_COMBINE

#if !defined(GGML_USE_MUSA)

// columns per thread and pass of flash_attn_mask_to_sparse_indices, fewer for 8 queries to limit the registers for the loads
static constexpr __host__ __device__ int flash_attn_mask_to_sparse_indices_cpt(const int ncols1) {
    return ncols1 == 1 ? 64 : 16;
}

// one list per group of ncols1 queries: a column is selected if any query of the group can see it
// coalesced loads of 8 columns, a thread then compacts cpt contiguous columns
// aligned: ne30, s31, s33 are multiples of 8 and the mask is 16 byte aligned, else the 8 columns are loaded one by one
// fork: count_only: the lists' lengths alone (no indices)
template <int ncols1, bool oob, bool aligned, int nthreads, bool count_only = false>
__launch_bounds__(nthreads, 1)
static __global__ void flash_attn_mask_to_sparse_indices(
        const half * mask_ptr, int32_t * indices_ptr, int32_t * counts_ptr, const int ne30, const int n_queries,
        const int n_kv_max, const int64_t s31, const int64_t s33) {
    ggml_cuda_pdl_sync();

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = nthreads/warp_size;
    constexpr int cpt       = flash_attn_mask_to_sparse_indices_cpt(ncols1);
    constexpr int nload     = cpt/8;
    using sel_t = std::conditional_t<nload == 8, uint64_t, std::conditional_t<nload == 4, uint32_t, uint16_t>>;
    static_assert(nload == 8 || nload == 4 || nload == 2, "bad nload");

    const int tid      = threadIdx.x;
    const int warp     = tid / warp_size;
    const int lane     = tid % warp_size;
    const int sequence = blockIdx.y;
    const int group    = blockIdx.x;

    const int q0 = group*ncols1;
    const int q1 = min(q0 + ncols1, n_queries);

    const half * mask = mask_ptr + sequence*s33 + q0*s31;
    int32_t * indices = indices_ptr + (int64_t(sequence)*gridDim.x + group)*n_kv_max;

    __shared__ int warp_counts[nwarps];
    // one byte per 8 columns: bit e is set if column 8*c + e is selected
    __shared__ __align__(8) uint8_t sel_lds[nthreads*nload];

    int row_count = 0;
    for (int i0 = 0; i0 < ne30; i0 += nthreads*cpt) {
        // -inf has all exponent bits set, as does any other non-finite value
        int4 tmp[ncols1][nload];
#pragma unroll
        for (int q = 0; q < ncols1; ++q) {
#pragma unroll
            for (int l = 0; l < nload; ++l) {
                const int i = i0 + 8*(l*nthreads + tid);
                tmp[q][l] = make_int4(0x7c007c00, 0x7c007c00, 0x7c007c00, 0x7c007c00);
                if (oob && q >= q1 - q0) {
                    continue;
                }
                if constexpr (aligned) {
                    if (i < ne30) {
                        ggml_cuda_memcpy_1<16>(&tmp[q][l], mask + q*s31 + i);
                    }
                } else {
                    __align__(16) half h[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        h[e] = i + e < ne30 ? mask[q*s31 + i + e] : __ushort_as_half(0x7c00);
                    }
                    ggml_cuda_memcpy_1<16>(&tmp[q][l], h);
                }
            }
        }
#pragma unroll
        for (int l = 0; l < nload; ++l) {
            uint32_t sel_l = 0;
#pragma unroll
            for (int q = 0; q < ncols1; ++q) {
                const int w[4] = {tmp[q][l].x, tmp[q][l].y, tmp[q][l].z, tmp[q][l].w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    sel_l |= uint32_t((w[k] & 0x00007c00) != 0x00007c00) << (2*k + 0);
                    sel_l |= uint32_t((w[k] & 0x7c000000) != 0x7c000000) << (2*k + 1);
                }
            }
            sel_lds[l*nthreads + tid] = sel_l;
        }
        __syncthreads();

        const int i_t = i0 + tid*cpt;
        sel_t sel_bits;
        memcpy(&sel_bits, sel_lds + tid*nload, sizeof(sel_bits));
        uint64_t sel = sel_bits;

        const int cnt  = __popcll(sel);
        const int incl = warp_prefix_inclusive_sum<int, warp_size>(cnt);
        if (lane == warp_size - 1) {
            warp_counts[warp] = incl;
        }
        __syncthreads();

        int dst   = row_count + incl - cnt;
        int total = 0;
#pragma unroll
        for (int w = 0; w < nwarps; ++w) {
            const int c = warp_counts[w];
            dst   += w < warp ? c : 0;
            total += c;
        }
        while (!count_only && sel != 0 && dst < n_kv_max) {
            indices[dst++] = i_t + __ffsll((unsigned long long) sel) - 1;
            sel &= sel - 1;
        }
        row_count += total;
        __syncthreads();
    }

    const int count = min(row_count, n_kv_max);
    for (int i = count + tid; i < n_kv_max && !count_only; i += nthreads) {
        indices[i] = -1;
    }
    if (tid == 0) {
        counts_ptr[int64_t(sequence)*gridDim.x + group] = count;
    }
    __syncthreads();

    // the dependent grid reads indices, signal once the row is complete
    ggml_cuda_pdl_lc();
}

template <bool aligned, int nthreads>
static void launch_mask_to_sparse_indices(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, const int32_t n_queries, const int32_t ncols1, const int32_t n_kv_max,
        const int64_t s31, const int64_t s33, const dim3 blocks_num, cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params launch_params(blocks_num, dim3(nthreads, 1, 1), 0, stream);
    const auto kernel = ncols1 == 1       ? flash_attn_mask_to_sparse_indices<1, false, aligned, nthreads> :
                        n_queries % 8 != 0 ? flash_attn_mask_to_sparse_indices<8, true,  aligned, nthreads> :
                                             flash_attn_mask_to_sparse_indices<8, false, aligned, nthreads>;
    ggml_cuda_kernel_launch(kernel, launch_params,
        (const half *) mask->data, indices, counts, int(mask->ne[0]), n_queries, n_kv_max, s31, s33);
    CUDA_CHECK(cudaGetLastError());
}

template <bool aligned>
static void launch_mask_to_sparse_indices(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, const int32_t n_queries, const int32_t ncols1, const int32_t n_kv_max,
        const int64_t s31, const int64_t s33, const dim3 blocks_num, cudaStream_t stream) {
    // the smallest block that scans the row in one pass
    const int64_t cpt = flash_attn_mask_to_sparse_indices_cpt(ncols1);
    if (mask->ne[0] <= 256*cpt) {
        launch_mask_to_sparse_indices<aligned, 256>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    } else if (mask->ne[0] <= 512*cpt) {
        launch_mask_to_sparse_indices<aligned, 512>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    } else {
        launch_mask_to_sparse_indices<aligned, 1024>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    }
}
#endif // !defined(GGML_USE_MUSA)

void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max, cudaStream_t stream) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(mask, indices, counts, n_queries, ncols1, n_kv_max, stream);
    GGML_ABORT("sparse flash attention is not supported on MUSA");
#else
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);
    const dim3 blocks_num((n_queries + ncols1 - 1)/ncols1, mask->ne[3], 1);
    // the last group of queries is partial only if ncols1 does not divide n_queries
    GGML_ASSERT(ncols1 == 1 || ncols1 == 8);

    if (mask->ne[0] % 8 == 0 && s31 % 8 == 0 && s33 % 8 == 0 && (uintptr_t) mask->data % 16 == 0) {
        launch_mask_to_sparse_indices<true>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    } else {
        launch_mask_to_sparse_indices<false>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    }
#endif // !defined(GGML_USE_MUSA)
}

// fork: the cells of every 8-query list of a prompt pass, summed into host memory the card writes (no sync): the planner's measured overlap
// (llama-dsplit-fork.cpp sparse_gate_pick). One block adds a call's counts; the calls of a card are ordered on its stream.
// shortcut: two streams of one card running sparse attention at once could lose an add (a plain read-modify-write), a measurement off by one call
static unsigned long long * g_fa_lists[GGML_CUDA_MAX_DEVICES];   // [cells, lists], mapped pinned host memory
static std::mutex g_fa_lists_mu;

static __global__ void flash_attn_lists_sum_fork(const int32_t * counts, const int n, unsigned long long * acc) {
    __shared__ unsigned long long part[256];
    unsigned long long sum = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        sum += (unsigned long long) counts[i];
    }
    part[threadIdx.x] = sum;
    __syncthreads();
    for (int w = blockDim.x/2; w > 0; w /= 2) {
        if (threadIdx.x < w) {
            part[threadIdx.x] += part[threadIdx.x + w];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        volatile unsigned long long * a = acc;
        a[0] = a[0] + part[0];
        a[1] = a[1] + (unsigned long long) n;
    }
}

void ggml_cuda_flash_attn_ext_lists_add_fork(const int32_t * counts, int n_lists, cudaStream_t stream) {
    const int id = ggml_cuda_get_device();
    {
        std::lock_guard<std::mutex> lk(g_fa_lists_mu);
        if (g_fa_lists[id] == nullptr) {
            void * p = nullptr;
            if (cudaHostAlloc(&p, 2*sizeof(unsigned long long), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                (void) cudaGetLastError();
                return;
            }
            memset(p, 0, 2*sizeof(unsigned long long));
            g_fa_lists[id] = (unsigned long long *) p;
        }
    }
    flash_attn_lists_sum_fork<<<1, 256, 0, stream>>>(counts, n_lists, g_fa_lists[id]);
    CUDA_CHECK(cudaGetLastError());
}

// [cells, lists] counted so far over every card (what the passes that ran have added: read after the stream's work, a pass still running is partly in)
void ggml_backend_cuda_fa_lists_fork(unsigned long long * out) {
    out[0] = out[1] = 0;
    std::lock_guard<std::mutex> lk(g_fa_lists_mu);
    for (int id = 0; id < GGML_CUDA_MAX_DEVICES; ++id) {
        if (const volatile unsigned long long * a = g_fa_lists[id]) {
            out[0] += a[0];
            out[1] += a[1];
        }
    }
}

// the lengths of the 8-query lists a gather would build from this mask, without building them (the masked path's measurement)
void ggml_cuda_flash_attn_ext_count_lists_fork(const ggml_tensor * mask, int32_t * counts, int32_t n_queries, int32_t n_kv_max, cudaStream_t stream) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(mask, counts, n_queries, n_kv_max, stream);
#else
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);
    const dim3 blocks_num((n_queries + 7)/8, mask->ne[3], 1);
    const ggml_cuda_kernel_launch_params launch_params(blocks_num, dim3(256, 1, 1), 0, stream);
    // the unaligned load path: right for any mask (counting is not the hot path)
    const auto kernel = n_queries % 8 != 0 ? flash_attn_mask_to_sparse_indices<8, true, false, 256, true> : flash_attn_mask_to_sparse_indices<8, false, false, 256, true>;
    ggml_cuda_kernel_launch(kernel, launch_params, (const half *) mask->data, (int32_t *) nullptr, counts, int(mask->ne[0]), n_queries, n_kv_max, s31, s33);
    CUDA_CHECK(cudaGetLastError());
#endif // GGML_USE_MUSA
}

#ifdef GGML_USE_HIP
bool ggml_cuda_flash_attn_ext_tile_shall_use_sparse(const int cc, const ggml_tensor * dst, const int DKQ, const int DV) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];

    const int n_kv_max = ggml_get_op_params_i32(dst, 4);
    const int64_t n_kv = K->ne[1];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // the sparse tile variants are compiled without logit softcap, see ggml_cuda_flash_attn_ext_tile_may_use_sparse
    if (!mask || mask->ne[0] != n_kv || mask->ne[1] < Q->ne[1] ||
        mask->ne[2] != 1 || dst->src[5] || n_kv_max <= 0 || max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    // CDNA and RDNA: the cost of the sparse kernel grows with the number of gathered rows nq*n_kv_max,
    // the break even depends on the fraction of selected positions n_kv_max/n_kv. Tuned on gfx908, gfx1100 and gfx1201.
    const int64_t n_gather = Q->ne[1]*int64_t(n_kv_max);
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (4*int64_t(n_kv_max) > n_kv) {
            return 2*n_gather <= n_kv;
        }
        return n_gather <= (8*int64_t(n_kv_max) > n_kv ? 4 : 8)*n_kv;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3(cc)) {
        if (2*int64_t(n_kv_max) > n_kv) {
            return false;
        }
        return 4*int64_t(n_kv_max) > n_kv ? n_gather <= 4*n_kv : true;
    }
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        if (2*int64_t(n_kv_max) > n_kv) {
            return false;
        }
        if (4*int64_t(n_kv_max) > n_kv) {
            return n_gather <= n_kv;
        }
        return 8*int64_t(n_kv_max) > n_kv ? n_gather <= 2*n_kv : true;
    }

    if (GGML_CUDA_CC_IS_GCN(cc)) {
        // Sparse compaction is not beneficial when the selected positions exceed 25% of the KV cache.
        if (n_kv_max > n_kv/4) {
            return false;
        }

        const int gqa_ratio = Q->ne[2] / K->ne[2];

        if (DKQ == 72 && DV == 72) {
            return n_kv >= 8192;
        }
        if (DKQ == 80 && DV == 80) {
            return n_kv >= 16384;
        }
        if (DKQ == 96 && DV == 96) {
            return n_kv >= 16384;
        }
        if (DKQ == 112 && DV == 112) {
            return n_kv >= 16384;
        }
        if (DKQ == 160 && DV == 160) {
            return n_kv >= 16384;
        }
        if (DKQ == 128 && DV == 128) {
            return n_kv >= 8192;
        }
        if (DKQ == 192 && DV == 128) {
            return n_kv >= 16384;
        }
        if (DKQ == 256 && DV == 256) {
            if (gqa_ratio == 2) {
                return (n_kv_max <= DKQ && n_kv >= 16384) ||
                       (n_kv >= 32768 && (Q->ne[1] == 1 || n_kv_max <= 2*DKQ));
            }
            return n_kv >= 4096 && (Q->ne[1] == 1 || n_kv_max < n_kv/8);
        }
        if (DKQ == 320 && DV == 256) {
            return n_kv >= 65536 && gqa_ratio >= 64;
        }
        if (DKQ == 512 && DV == 512) {
            return n_kv >= 16384 && gqa_ratio >= 16;
        }
        if (DKQ == 576 && DV == 512) {
            return n_kv >= 32768 && gqa_ratio >= 32;
        }
    }

    return false;
}
#endif // GGML_USE_HIP

bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int cc, const ggml_tensor * dst, const int ncols1, const int ncols2) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(cc, dst, ncols1, ncols2);
    return false;
#else
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // On CDNA only the DKQ=576 kernel variant with ncols2=16 is compiled with sparse support.
    if (amd_mfma_available(cc) && !ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(int(Q->ne[0]), int(V->ne[0]), 1, 16)) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    // fork: the length from which the gather beats the masked dense pass, measured by llama at load for the model's attention on this machine
    // (ggml_flash_attn_ext_set_sparse_min; 0: the rule below). GLM-5.3-Flash 3.0 on an RTX 3090, prompt passes: 1302 us per token at 24-33k cells on the
    // dense path, 924 at 33-42k on the gather - the rule below switched at ~33k.
    const int32_t n_kv_min = ggml_fork_fa_sparse_min(dst);

    // the dense kernel handles up to 64/ncols2 queries per K/V pass, the single-query gather has to beat that
    const int64_t n_gather = (ncols1 == 1 ? std::min<int64_t>(Q->ne[1], 64/ncols2) : ncols1) * (int64_t) n_kv_max;

    return ((GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc)) || amd_mfma_available(cc)) && dst->src[5] == nullptr &&
        mask != nullptr && n_kv_max > 0 && max_bias == 0.0f && logit_softcap == 0.0f &&
        mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 &&
        (n_kv_min > 0 ? K->ne[1] >= n_kv_min : K->ne[1] >= std::max<int64_t>(4096, GGML_CUDA_CC_IS_NVIDIA(cc) ? 2*n_gather : 2LL*n_kv_max));
#endif // !defined(GGML_USE_MUSA)
}

template <int DKQ, int DV, int ncols2, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * Q = dst->src[0];

#if !defined(GGML_USE_MUSA)
    if constexpr (ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 1, ncols2)) {
        // a sparse variant at the full tile width gathers the union of its queries once, prefer it for large batches
        // GGML_CUDA_FA_SPARSE_WIDE=0 (dev): every query gathers its own list, also in a prompt pass
        static const bool wide_on = !getenv("GGML_CUDA_FA_SPARSE_WIDE") || atoi(getenv("GGML_CUDA_FA_SPARSE_WIDE")) != 0;
        constexpr bool has_wide_sparse = ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 64/ncols2, ncols2);
        if (!(wide_on && has_wide_sparse && Q->ne[1] > 32/ncols2) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, ncols2)) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 1, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }
#endif // !defined(GGML_USE_MUSA)

    if constexpr (ncols2 <= 8) {
        if (turing_mma_available(cc) && Q->ne[1] <= 8/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 8/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 16) {
        if (Q->ne[1] <= 16/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if (Q->ne[1] <= 32/ncols2 || (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING) ||
            (GGML_CUDA_CC_IS_AMD(cc) && DKQ > 256)) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32/ncols2, ncols2, type_K, type_V>(ctx, dst);
        return;
    }

    ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64/ncols2, ncols2, type_K, type_V>(ctx, dst);
}

static constexpr int ggml_cuda_flash_attn_ext_mma_f16_ncols2_max(const int dkq) {
    switch (dkq) {
        case  40: return  1;
        case  72: return  1;
        case  96: return  2;
        case 112: return  1;
        case 160: return  1;
        case 192: return 16;
        case 320: return 32;
        case 576: return 16;
        default:  return  8;
    }
}

static int ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(const int cc, const ggml_tensor * dst) {
    const ggml_tensor * KQV     = dst;
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // Edge cases like no mask, ALiBi, unpadded K/V, or misaligned addresses for large data transfers
    //     are put into the template specialization without GQA optimizations.
    // a mask with a head dimension is not shared by the Q heads of a K/V head, an indexed bias is read per Q head (grouping it is slower on RDNA3)
    bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0 &&
        !(ggml_flash_attn_ext_bias_is_indexed(dst) && GGML_CUDA_CC_IS_RDNA3(cc));
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }
    // on Ampere and newer the bias bins of grouped Q heads are staged in shared memory with 16 byte copies
    if (ggml_flash_attn_ext_bias_is_indexed(dst) && cp_async_available(cc) && ((uintptr_t) dst->src[7]->data) % 16 != 0) {
        use_gqa_opt = false;
    }

    if (!use_gqa_opt) {
        return 1;
    }

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    const int ncols2_max = ggml_cuda_flash_attn_ext_mma_f16_ncols2_max(int(Q->ne[0]));

    // On Volta and RDNA it is preferable to minimize wasted compute vs. duplicate I/O for the mask:
    int ncols2 = 1;
    if (cc == GGML_CUDA_CC_VOLTA || (amd_wmma_available(cc) && gqa_ratio % 2 == 0)) {
        while (gqa_ratio % (2*ncols2) == 0 && ncols2 < ncols2_max) {
            ncols2 *= 2;
        }
    } else {
        while (gqa_ratio > ncols2 && ncols2 < ncols2_max) {
            ncols2 *= 2;
        }
    }
    if (Q->ne[0] == 80 && ncols2 == 2) { // Gap in the compiled ncols2 values.
        return 1;
    }
    return ncols2;
}

template <int DKQ, int DV, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);

    switch (ncols2) {
        case 8:
            if constexpr (DKQ == 64 || DKQ == 80 || DKQ == 128 || DKQ == 256 || DKQ == 512) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        case 4:
            if constexpr (DKQ == 64 || DKQ == 80 || DKQ == 128 || DKQ == 256 || DKQ == 512) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        case 2:
            if constexpr (DKQ == 64 || DKQ == 96 || DKQ == 128 || DKQ == 256 || DKQ == 512) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        case 1:
            if constexpr (DKQ <= 256) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        default:
            GGML_ABORT("fatal error");
    }
}

template <ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_head_size(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    // fork: q8_0 / q4_0 are compiled for the head sizes of ggml_cuda_fattn_mma_quant_heads_fork only (ggml_cuda_flash_attn_ext_mma_quant_ok_fork keeps the rest away)
    constexpr bool quant_fork = type_K == GGML_TYPE_Q8_0 || type_K == GGML_TYPE_Q4_0 || type_K == GGML_TYPE_TBQ3_0 || type_K == GGML_TYPE_F8_E4M3;

    switch (Q->ne[0]) {
        case 40:
            GGML_ASSERT(V->ne[0] == 40);
            if constexpr (!quant_fork) { ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 40,  40, type_K, type_V>(ctx, dst); } else { GGML_ABORT("fatal error"); }
            break;
        case 64:
            GGML_ASSERT(V->ne[0] == 64);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 64,  64, type_K, type_V>(ctx, dst);
            break;
        case 72:
            GGML_ASSERT(V->ne[0] == 72);
            if constexpr (!quant_fork) { ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 72,  72, type_K, type_V>(ctx, dst); } else { GGML_ABORT("fatal error"); }
            break;
        case 80:
            GGML_ASSERT(V->ne[0] == 80);
            if constexpr (!quant_fork) { ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 80,  80, type_K, type_V>(ctx, dst); } else { GGML_ABORT("fatal error"); }
            break;
        case 96:
            GGML_ASSERT(V->ne[0] == 96);
            if constexpr (!quant_fork) { ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 96,  96, type_K, type_V>(ctx, dst); } else { GGML_ABORT("fatal error"); }
            break;
        case 112:
            GGML_ASSERT(V->ne[0] == 112);
            if constexpr (!quant_fork) { ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<112, 112, type_K, type_V>(ctx, dst); } else { GGML_ABORT("fatal error"); }
            break;
        case 128:
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<128, 128, type_K, type_V>(ctx, dst);
            break;
        case 160: // Stable Diffusion 1.5: 8 heads at a width of 1280
            GGML_ASSERT(V->ne[0] == 160);
            if constexpr (!quant_fork) { ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<160, 160, type_K, type_V>(ctx, dst); } else { GGML_ABORT("fatal error"); }
            break;
        case 192: {
            // MiMo-V2.5 / V2.5-Pro / V2-Flash: gqa_ratio is 8 (SWA) or 16 (full attn)
            GGML_ASSERT(V->ne[0] == 128);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));
            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);
            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128, 16, type_K, type_V>(ctx, dst);
            } else {
                GGML_ASSERT(gqa_ratio % 8 == 0);
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128,  8, type_K, type_V>(ctx, dst);
            }
        } break;
        case 256:
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<256, 256, type_K, type_V>(ctx, dst);
            break;
        case 320:
            // For Mistral Small 4, go straight to the ncols1 switch (ncols2=32-only build).
            GGML_ASSERT(V->ne[0] == 256);
            {
                float max_bias = 0.0f;
                memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

                const bool use_gqa_opt = mask && max_bias == 0.0f;
                GGML_ASSERT(use_gqa_opt);
                GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
                const int gqa_ratio = Q->ne[2] / K->ne[2];
                GGML_ASSERT(gqa_ratio % 32 == 0);

                if constexpr (!quant_fork) { ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<320, 256, 32, type_K, type_V>(ctx, dst); } else { GGML_ABORT("fatal error"); }
            }
            break;
        case 512:
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<512, 512, type_K, type_V>(ctx, dst);
            break;
        case 576: {
            // For Deepseek, go straight to the ncols1 switch to avoid compiling unnecessary kernels.
            GGML_ASSERT(V->ne[0] == 512);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);

            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio == 20 && GGML_CUDA_CC_IS_NVIDIA(cc)) { // GLM 4.7 Flash
                if (cc >= GGML_CUDA_CC_GB10) {
                    if (Q->ne[1] <= 8) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_BLACKWELL) {
                    if (Q->ne[1] <= 4 && K->ne[1] >= 65536) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 4) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    if (Q->ne[1] <= 4) {
                        if (K->ne[1] <= 16384) {
                            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                            break;
                        }
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 32, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                // Volta:
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512,  4, type_K, type_V>(ctx, dst);
            }
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

// fork: q8_0 / q4_0 K and V of one type at decode size (the 8-column tiles): the MMA kernel reads the blocks and dequantizes them into its f16 tiles, where the
// fallback below first converts every cell of K and V to f16 (template-instances/fattn-mma-f16-instance-q8_0-q8_0-*, q4_0-q4_0-*). --moe fattn-mma-quant=0: the fallback.
int ggml_cuda_fattn_mma_quant_fork = 1;
int ggml_cuda_fattn_kq_i8_fork = [] { const char * e = getenv("GGML_CUDA_FATTN_KQ_I8"); return e ? atoi(e) : 0; }();   // GGML_CUDA_FATTN_KQ_I8=1: test-backend-ops on the int8 path;   // --moe fattn-kq-i8=1: Q·K of that kernel on int8 tensor cores (Q rounded to int8 per 32 values; fattn-mma-f16.cuh, fattn_kq_i8); 0: f16 tiles
int ggml_cuda_fattn_kq_i4emu_fork = [] { const char * e = getenv("GGML_CUDA_FATTN_KQ_I4EMU"); return e ? atoi(e) : 0; }();   // GGML_CUDA_FATTN_KQ_I4EMU=1: on the int8 path with q4_0 / tbq3_0 K, Q rounded to [-7, 7] and tbq3_0 K on odd s4 levels (precision of an int4 Q·K, no s4 kernel)
int ggml_cuda_fattn_kq_f8_fork = [] { const char * e = getenv("GGML_CUDA_FATTN_KQ_F8"); return e ? atoi(e) : 0; }();   // GGML_CUDA_FATTN_KQ_F8=1 or --moe fattn-kq-f8=1: with f8_e4m3 K on cc >= 8.9 (a compiled arch >= 8.9), Q·K of the MMA kernel on e4m3 tensor cores (K's raw bytes, Q e4m3 per 32 values)
int ggml_cuda_fattn_kq_i4_fork = [] { const char * e = getenv("GGML_CUDA_FATTN_KQ_I4"); return e ? atoi(e) : 0; }();   // GGML_CUDA_FATTN_KQ_I4=1 or --moe fattn-kq-i4=1: with q4_0 / tbq3_0 K, Q·K of the MMA kernel on s4 tensor cores (K and Q packed s4 per 32 values, Q on [-7, 7]); takes precedence over int8 for those K types
template <ggml_type type_K, ggml_type type_V>
static bool ggml_cuda_flash_attn_ext_mma_quant_fork(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<type_K, type_V>(ctx, dst);   // the tile f16 would take, its K/V read as blocks
    return true;
}
// the q8_0 / q4_0 K-V pairs compiled into the MMA kernel (GGML_CUDA_FA_QUANTS): same type, K8V4, K4V8
static bool ggml_cuda_fattn_mma_quant_pair_fork(const ggml_type tk, const ggml_type tv) {
    return (tk == GGML_TYPE_Q8_0 && tv == GGML_TYPE_Q8_0 && GGML_CUDA_FA_Q8_0_Q8_0) || (tk == GGML_TYPE_Q4_0 && tv == GGML_TYPE_Q4_0 && GGML_CUDA_FA_Q4_0_Q4_0) ||
           (tk == GGML_TYPE_Q8_0 && tv == GGML_TYPE_Q4_0 && GGML_CUDA_FA_Q8_0_Q4_0) || (tk == GGML_TYPE_Q4_0 && tv == GGML_TYPE_Q8_0 && GGML_CUDA_FA_Q4_0_Q8_0) ||
           (tk == GGML_TYPE_TBQ3_0 && tv == GGML_TYPE_TBQ3_0 && GGML_CUDA_FA_TBQ3_0_TBQ3_0) || (tk == GGML_TYPE_Q8_0 && tv == GGML_TYPE_TBQ3_0 && GGML_CUDA_FA_Q8_0_TBQ3_0) ||
           (tk == GGML_TYPE_TBQ3_0 && tv == GGML_TYPE_Q8_0 && GGML_CUDA_FA_TBQ3_0_Q8_0) ||   // fork: TQ K + q8 V (better than K8+TQ on some models)
           (tk == GGML_TYPE_F8_E4M3 && tv == GGML_TYPE_F8_E4M3 && GGML_CUDA_FA_F8_E4M3_F8_E4M3) ||   // fork: f8_e4m3 converted to f16 on load (e4m3 Q·K: GGML_CUDA_FATTN_KQ_F8)
           (tk == GGML_TYPE_Q8_0 && tv == GGML_TYPE_F8_E4M3 && GGML_CUDA_FA_Q8_0_F8_E4M3) || (tk == GGML_TYPE_F8_E4M3 && tv == GGML_TYPE_Q8_0 && GGML_CUDA_FA_F8_E4M3_Q8_0);
}
// the head sizes the q8_0 / q4_0 MMA instances are compiled for (K, V): the models that run quantized KV. Others keep the conversion to f16.
static bool ggml_cuda_fattn_mma_quant_heads_fork(const int64_t dk, const int64_t dv) {
    return (dk == dv && (dk == 64 || dk == 128 || dk == 256 || dk == 512)) || (dk == 192 && dv == 128) || (dk == 576 && dv == 512);
}
bool ggml_cuda_flash_attn_ext_mma_quant_ok_fork(const ggml_tensor * dst) {   // the MMA kernel reads these K/V blocks itself (ggml_cuda_get_best_fattn_kernel)
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!ggml_cuda_fattn_mma_quant_fork || !turing_mma_available(cc) || !ggml_cuda_fattn_mma_quant_heads_fork(K->ne[0], V->ne[0]) ||
            !ggml_cuda_fattn_mma_quant_pair_fork(K->type, V->type)) {
        return false;
    }
    // tbq3_0 rows are whole blocks of QK_TBQ3_0 values (64; 128 in a -DQK_TBQ3_FORK=128 build): other head sizes do not take the MMA quant path
    if ((K->type == GGML_TYPE_TBQ3_0 && K->ne[0] % QK_TBQ3_0 != 0) || (V->type == GGML_TYPE_TBQ3_0 && V->ne[0] % QK_TBQ3_0 != 0)) {
        return false;
    }
    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);
    // the blocks are dequantized by every column tile that reads them: one tile (decode, small batches) reads K/V once, a prompt of 4096 tokens 64 times over.
    // Past that the fallback converts each cell to f16 once and runs the f16 tiles (Inkling 2, 8k cells, 4096 tokens a layer: 9017 us read as q8_0 blocks
    // against 7161 for f16, 2026-12-10). GGML_CUDA_FATTN_MMA_QUANT_TILES=N: up to N column tiles of 64 read the blocks (0: no limit, the old rule).
    static const int max_tiles = [] { const char * e = getenv("GGML_CUDA_FATTN_MMA_QUANT_TILES"); return e ? atoi(e) : 1; }();
    const bool convertible = K->type != GGML_TYPE_TBQ3_0 && V->type != GGML_TYPE_TBQ3_0;   // tbq3_0 has no conversion path: the MMA kernel or the CPU
    if (convertible && max_tiles > 0 && Q->ne[1] * ncols2 > 64 * (int64_t) max_tiles) {
        return false;
    }
    if (Q->ne[0] == 512) {
        return ncols2 >= 2;   // no ncols2 = 1 tile at 512, as for f16
    }
    if (Q->ne[0] == 192 || Q->ne[0] == 576) {   // the GQA tiles only, as for f16 (the asserts of the head-size switch)
        float max_bias = 0.0f;
        memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));
        const int gqa_ratio = Q->ne[2] / K->ne[2];
        return mask && max_bias == 0.0f && Q->ne[2] % K->ne[2] == 0 && gqa_ratio % (Q->ne[0] == 192 ? 8 : 4) == 0;
    }
    return true;
}

static void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    if (ggml_cuda_flash_attn_ext_mma_quant_ok_fork(dst)) {
#define FATTN_MMA_QUANT_PAIR_FORK(TK, TV, tk, tv)                                                                         \
        if constexpr (GGML_CUDA_FA_##TK##_##TV) {                                                                          \
            if (K->type == tk && V->type == tv && ggml_cuda_flash_attn_ext_mma_quant_fork<tk, tv>(ctx, dst)) { return; }   \
        }
        FATTN_MMA_QUANT_PAIR_FORK(Q8_0, Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0)
        FATTN_MMA_QUANT_PAIR_FORK(Q4_0, Q4_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0)
        FATTN_MMA_QUANT_PAIR_FORK(Q8_0, Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0)
        FATTN_MMA_QUANT_PAIR_FORK(Q4_0, Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0)
        FATTN_MMA_QUANT_PAIR_FORK(TBQ3_0, TBQ3_0, GGML_TYPE_TBQ3_0, GGML_TYPE_TBQ3_0)
        FATTN_MMA_QUANT_PAIR_FORK(Q8_0, TBQ3_0, GGML_TYPE_Q8_0, GGML_TYPE_TBQ3_0)
        FATTN_MMA_QUANT_PAIR_FORK(TBQ3_0, Q8_0, GGML_TYPE_TBQ3_0, GGML_TYPE_Q8_0)
        FATTN_MMA_QUANT_PAIR_FORK(F8_E4M3, F8_E4M3, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3)
        FATTN_MMA_QUANT_PAIR_FORK(Q8_0, F8_E4M3, GGML_TYPE_Q8_0, GGML_TYPE_F8_E4M3)
        FATTN_MMA_QUANT_PAIR_FORK(F8_E4M3, Q8_0, GGML_TYPE_F8_E4M3, GGML_TYPE_Q8_0)
#undef FATTN_MMA_QUANT_PAIR_FORK
    }

    if constexpr (GGML_CUDA_FA_F16_F16) {
        if (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
            return;
        }
    }

    // Fallback: convert K and V to F16.
    ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
}

#define FATTN_VEC_CASE(D, type_K_case, type_V_case)                                                                                \
    if constexpr (GGML_CUDA_FA_##type_K_case##_##type_V_case) {                                                                    \
        if (head_size == (D) && type_K == GGML_TYPE_##type_K_case && type_V == GGML_TYPE_##type_V_case) {                          \
            return ggml_cuda_flash_attn_ext_vec_case<D, GGML_TYPE_##type_K_case, GGML_TYPE_##type_V_case>;                         \
        }                                                                                                                          \
    }                                                                                                                              \

#define FATTN_VEC_CASES_ALL_D(type_K_case, type_V_case) \
    FATTN_VEC_CASE( 64, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(128, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(256, type_K_case, type_V_case)       \

typedef void (* fattn_vec_case_t)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Vector kernel for the given head size and K/V types, nullptr if its template instance was not compiled:
static fattn_vec_case_t ggml_cuda_get_fattn_vec_case(const int64_t head_size, const ggml_type type_K_in, const ggml_type type_V_in) {
    const ggml_type type_K = type_K_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_K_in;
    const ggml_type type_V = type_V_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_V_in;
    FATTN_VEC_CASES_ALL_D(F16,  F16)
    FATTN_VEC_CASES_ALL_D(Q4_0, F16)
    FATTN_VEC_CASES_ALL_D(Q4_1, F16)
    FATTN_VEC_CASES_ALL_D(Q5_0, F16)
    FATTN_VEC_CASES_ALL_D(Q5_1, F16)
    FATTN_VEC_CASES_ALL_D(Q8_0, F16)
    FATTN_VEC_CASES_ALL_D(BF16, F16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F16)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q8_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q8_0)

    FATTN_VEC_CASES_ALL_D(F16,  BF16)
    FATTN_VEC_CASES_ALL_D(Q4_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q4_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q8_0, BF16)
    FATTN_VEC_CASES_ALL_D(BF16, BF16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, BF16)

    FATTN_VEC_CASES_ALL_D(F16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q8_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(BF16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F8_E4M3)

    return nullptr;
}

static void ggml_cuda_flash_attn_ext_vec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    fattn_vec_case_t vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type);
    if (vec_case == nullptr) {
        static bool warned = false;
        if (!warned) {
            GGML_LOG_WARN("%s: no FlashAttention vector kernel compiled for K/V types %s-%s, converting K and V to f16 instead (slow). "
                "Add \"%s-%s\" to GGML_CUDA_FA_QUANTS to compile it.\n",
                __func__, ggml_type_name(K->type), ggml_type_name(V->type), ggml_type_name(K->type), ggml_type_name(V->type));
            warned = true;
        }
        vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], GGML_TYPE_F16, GGML_TYPE_F16);
    }
    GGML_ASSERT(vec_case != nullptr);
    vec_case(ctx, dst);
}

// Best FlashAttention kernel for a specific GPU:
enum best_fattn_kernel {
    BEST_FATTN_KERNEL_NONE    =   0,
    BEST_FATTN_KERNEL_TILE    = 200,
    BEST_FATTN_KERNEL_VEC     = 100,
    BEST_FATTN_KERNEL_MMA_F16 = 400,
};

// K/V types for which there is a vector kernel template instance, other kernels convert these to f16:
static bool ggml_cuda_fattn_kv_type_supported(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_TBQ3_0:   // fork: the MMA kernel only (ggml_cuda_get_best_fattn_kernel)
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_F8_E4M3:
            return true;
        default:
            return false;
    }
}

static best_fattn_kernel ggml_cuda_get_best_fattn_kernel_impl(const int device, const ggml_tensor * dst) {
#ifndef FLASH_ATTN_AVAILABLE
    GGML_UNUSED(device); GGML_UNUSED(dst);
    return BEST_FATTN_KERNEL_NONE;
#endif// FLASH_ATTN_AVAILABLE

    const ggml_tensor * KQV   = dst;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

    if (ggml_flash_attn_ext_has_bias(dst) && !ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // The effective batch size for the kernel can be increased by gqa_ratio.
    // The kernel versions without this optimization are also used for ALiBi, if there is no mask, if the mask has a head dimension,
    //     or if the KV cache is not padded,
    bool gqa_opt_applies = gqa_ratio >= 2 && mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                gqa_opt_applies = false;
                break;
            }
        }
    }

    const int cc = ggml_cuda_info().devices[device].cc;

    switch (K->ne[0]) {
        case  40:
        case  64:
        case  72:
        case  80:
        case  96:
        case 128:
        case 112:
        case 160:
        case 256:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 192:
            if (V->ne[0] != 128 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 8 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 320:
            if (V->ne[0] != 256 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 32 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 512:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 576:
            if (V->ne[0] != 512) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        default:
            return BEST_FATTN_KERNEL_NONE;
    }

    if (!ggml_cuda_fattn_kv_type_supported(K->type) || !ggml_cuda_fattn_kv_type_supported(V->type)) {
        return BEST_FATTN_KERNEL_NONE;
    }
    // fork: TBQ3_0 has no vector or tile kernel and no conversion path: the MMA kernel where it is built, else the CPU's
    if (K->type == GGML_TYPE_TBQ3_0 || V->type == GGML_TYPE_TBQ3_0) {
        return ggml_cuda_flash_attn_ext_mma_quant_ok_fork(dst) ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
    }

    const bool bias_indexed = ggml_flash_attn_ext_bias_is_indexed(dst);
    if (bias_indexed) {
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (Q->ne[0] != 128 && !(Q->ne[0] == 64 && logit_softcap == 0.0f)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        if (logit_softcap == 0.0f && Q->ne[1] == 1 && n_kv % FATTN_KQ_STRIDE == 0 &&
                ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type)) {
            return BEST_FATTN_KERNEL_VEC;
        }
        // before Turing and on AMD the mma kernel does not read K/V through kv_rows
        if (kv_rows && !turing_mma_available(cc)) {
            return BEST_FATTN_KERNEL_TILE;
        }
        // tensor cores are only faster for sufficiently large matrices, from 64 columns, grouped Q heads count as columns (fork: the bias variant runs f16 Q·K)
        if (volta_mma_available(cc) || turing_mma_available(cc)) {
            return Q->ne[1]*ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst) >= 64 ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_TILE;
        }
        return BEST_FATTN_KERNEL_TILE;
    }

    if (mask && mask->ne[2] != 1) {
        // the kv_rows mask is compacted per sequence, it has no head dimension
        if (kv_rows) {
            return BEST_FATTN_KERNEL_NONE;
        }
        // the logit softcap kernels are compiled for these head sizes only
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (logit_softcap != 0.0f && Q->ne[0] != 128 && Q->ne[0] != 256) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }

    // the MMA kernel for DKQ=576 (MLA) reads V from the K data, a separate V needs the tile kernel,
    // which has only the ncols2 = 4 and 16 variants for DKQ=576 and does not read K/V through kv_rows
    if (K->ne[0] == 576 && !V_is_K_view) {
        return kv_rows || gqa_ratio % 4 != 0 ? BEST_FATTN_KERNEL_NONE : BEST_FATTN_KERNEL_TILE;
    }

    // without a bias only the MMA and vec kernels read K/V through kv_rows
    if (kv_rows) {
        if (!(GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && mask)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        float logit_softcap = 0.0f;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

        // the vec kernel reads quantized/bf16/f8 K/V in place, the MMA kernel would convert the whole cache to f16
        // only for K/V pairs with a compiled vec kernel, the f16 fallback of the vec kernel also converts the whole cache
        const bool vec_rows = n_kv % FATTN_KQ_STRIDE == 0 &&
            (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) && K->type != GGML_TYPE_F32 && V->type != GGML_TYPE_F32 &&
            Q->ne[1] == 1 && logit_softcap == 0.0f && ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) != nullptr;
        if (vec_rows) {
            return BEST_FATTN_KERNEL_VEC;
        }
        return Q->ne[0] != 40 && Q->ne[0] != 72 ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
    }

    // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes:
    // 192 satisfies % 64 == 0 but has no vec instance (DKQ != DV); force it onto the MMA path.
    // the vec kernel cases with an indexed bias are selected above
    const bool can_use_vector_kernel = !bias_indexed && Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && Q->ne[0] != 192 && K->ne[1] % FATTN_KQ_STRIDE == 0;

    // fork: --moe fattn-kernel: decode-sized nodes run this kernel where it can run them (the A/B of the kernels; a gather the rules would take becomes a masked scan, same result)
    if (ggml_cuda_fattn_force_fork != 0 && Q->ne[1] <= 2) {
        const bool quant_kv = ggml_is_quantized(K->type) || ggml_is_quantized(V->type);
        if (ggml_cuda_fattn_force_fork == BEST_FATTN_KERNEL_VEC && can_use_vector_kernel) {
            return BEST_FATTN_KERNEL_VEC;
        }
        if (ggml_cuda_fattn_force_fork == BEST_FATTN_KERNEL_TILE && (!quant_kv || ggml_cuda_fattn_tile_use_native_kv(cc, dst))) {
            return BEST_FATTN_KERNEL_TILE;
        }
        if (ggml_cuda_fattn_force_fork == BEST_FATTN_KERNEL_MMA_F16 && turing_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
    }

    // If Turing tensor cores are available, use them:
    if (turing_mma_available(cc)) {
        // fork: K 192 / V 128 (MiMo) has no vector kernel, and the MMA kernel would convert all of K and V to f16 on every token (MiMo q8_0 at 126k cells, 9 full layers: 2.9 GiB
        // written, decode 47-52 to 67-69 ms per token). The tile kernel reads them as they are. A prompt pass stays on MMA: one conversion for all its tokens.
        // With the q8_0 / q4_0 MMA instances the MMA kernel reads the blocks itself (below), no conversion.
        if (Q->ne[0] == 192 && Q->ne[1] <= 2 && (ggml_is_quantized(K->type) || ggml_is_quantized(V->type)) && gqa_opt_applies && ggml_cuda_fattn_tile_use_native_kv(cc, dst) &&
                !ggml_cuda_flash_attn_ext_mma_quant_ok_fork(dst)) {
            return BEST_FATTN_KERNEL_TILE;
        }
        if (can_use_vector_kernel) {
            const bool quantized = ggml_is_quantized(K->type) || ggml_is_quantized(V->type);

            // the sparse gather exists only in the MMA kernel: (DKQ, DV, 1, 8) with GQA > 4, a quantized K/V needs a row converter
            const bool sparse_decode = gqa_opt_applies && gqa_ratio > 4 &&
                (!quantized || (ggml_get_to_fp16_rows_cuda(K->type) && ggml_get_to_fp16_rows_cuda(V->type))) &&
                ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(K->ne[0], V->ne[0], 1, 8) &&
                ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 8);
            if (!quantized) {
                if (!sparse_decode && cc >= GGML_CUDA_CC_ADA_LOVELACE && Q->ne[1] == 1 && Q->ne[3] == 1 &&
                        !(gqa_ratio > 4 && (Q->ne[0] >= 256 || K->ne[1] >= 8192))) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            } else if (!sparse_decode) {
                // fork: a gather over quantized K/V converts only the rows it reads (launch_fattn), so it costs what it costs over f16, far less than any scan of all the cells
                if (ggml_cuda_fattn_rows_fork && gqa_opt_applies && gqa_ratio > 4 &&
                        ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(K->ne[0], V->ne[0], 1, 8) &&
                        ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 8)) {
                    return BEST_FATTN_KERNEL_MMA_F16;
                }
                // fork: the MMA kernel reads q8_0 / q4_0 blocks into its f16 tiles (no conversion pass): half or a quarter of f16's bytes on the tensor cores.
                // The tile kernel took 420 us against MMA f16's 229 us per Qwen3.8 decode layer at 8k cells (RTX 3090, 24 / 2 heads, K 256), 2026-12-09.
                // Where f16 takes the vector kernel (Ada and newer, one token, few heads per KV head or a short context) the quantized vector kernel stays too.
                // One token with one head per KV head takes the vector kernel on every arch, as f16 does (MMA wastes 7 of 8 columns): OLMoE RTX 3090 16/16 heads, K 128:
                // f16 VEC 83.6, q8_0 MMA 63.0, q4_0 MMA 59.6 o/s decode.
                const bool f16_takes_vec = (cc >= GGML_CUDA_CC_ADA_LOVELACE && Q->ne[1] == 1 && Q->ne[3] == 1 &&
                    !(gqa_ratio > 4 && (Q->ne[0] >= 256 || K->ne[1] >= 8192))) ||
                    (!gqa_opt_applies && Q->ne[1] == 1 && ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) != nullptr);
                // Where the q8_0 / q4_0 MMA instances cover the shape, the same kernel as f16 (MMA or vector); the tile kernel only where they do not.
                if (ggml_cuda_flash_attn_ext_mma_quant_ok_fork(dst)) {
                    return f16_takes_vec ? BEST_FATTN_KERNEL_VEC : BEST_FATTN_KERNEL_MMA_F16;
                }
                // fork: quantized K/V with heads sharing a KV head: the tile kernel reads it as it is and scans K once per group of heads, the vector kernel once per head
                // (Qwen3.6 q8_0 at 137k cells, RTX 3090, 16 heads / 2 KV heads: 68-71 against 52-54 t/s decode). Compiled for q8_0 and q4_0 (flash_attn_tile, skip_quant_arch).
                if (Q->ne[1] <= 2 && gqa_opt_applies && gqa_ratio > 1 && ggml_cuda_fattn_tile_use_native_kv(cc, dst)) {
                    return BEST_FATTN_KERNEL_TILE;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 2) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                } else {
                    if (Q->ne[1] == 1) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                }
            }
            if (!gqa_opt_applies && Q->ne[1] == 1) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);

    // the tile kernel for DKQ=576 only has the ncols2 = 4 and 16 variants
    const best_fattn_kernel tile_kernel = Q->ne[0] == 576 && gqa_ratio % 4 != 0 ? BEST_FATTN_KERNEL_NONE : BEST_FATTN_KERNEL_TILE;

    if (volta_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (can_use_vector_kernel && Q->ne[1] * ncols2 <= 2) {
            return BEST_FATTN_KERNEL_VEC;
        }
        if (Q->ne[1] * ncols2 <= 16) {
            return tile_kernel; // On Volta tensor cores are only faster for sufficiently large matrices.
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // On CDNA, the sparse MMA kernel is used for DKQ=576 regardless of the head size heuristics.
    if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

#ifdef GGML_USE_HIP
    // the sparse tile kernel needs ncols2 > 1, it also handles quantized K/V by converting them to f16
    // the conversion of all of K/V is slower than the vector kernel at small batch sizes unless the GQA ratio is large,
    // K/V are contiguous (fast conversion) and, on RDNA, the context is long
    const bool quantized_kv = ggml_is_quantized(K->type) || ggml_is_quantized(V->type);
    const bool fast_convert = ggml_is_contiguously_allocated(K) && ggml_is_contiguously_allocated(V) &&
        (!GGML_CUDA_CC_IS_RDNA(cc) || n_kv >= 8192);
    if (tile_kernel != BEST_FATTN_KERNEL_NONE &&
            gqa_opt_applies && gqa_ratio % 2 == 0 && (!quantized_kv || Q->ne[1] > 2 || (gqa_ratio >= 12 && fast_convert)) &&
            ggml_cuda_flash_attn_ext_tile_shall_use_sparse(cc, dst, Q->ne[0], V->ne[0])) {
        return BEST_FATTN_KERNEL_TILE;
    }
#endif // GGML_USE_HIP

    // AMD MFMA needs a certain minimum batch size to outscale the tile kernel for large head sizes.
    if (amd_mfma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if ((Q->ne[0] <= 64 && Q->ne[1] * ncols2 > 8)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 128 && Q->ne[1] * ncols2 > 16)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 256 && Q->ne[1] * ncols2 > 64)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if (Q->ne[0] > 256 && gqa_opt_applies && Q->ne[1] * ncols2 > 128) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
    }

    const bool use_native_tile_kv = ggml_cuda_fattn_tile_use_native_kv(cc, dst);

    // AMD WMMA is faster than the tile kernel if the wide tiles with high arithmetic intensity can be utilized.
    const int ncols2_wmma = (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) &&
        max_bias == 0.0f && gqa_ratio > 4 && ncols2 < 8 ? 8 : ncols2;   // fork: quantized KV on WMMA, on upstream's ncols2 (#32626)
    if (!use_native_tile_kv &&
            (amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] <= 256) && Q->ne[0] != 40 && Q->ne[0] != 72 &&
            Q->ne[1] * ncols2_wmma > (Q->ne[0] <= 128 ? 8 : 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // Mask-less attention with many queries (e.g. vision encoders) cannot use the GQA tiles above.
    // The WMMA kernel is still much faster than the tile kernel for this case:
    if (amd_wmma_available(cc) && !mask && Q->ne[0] <= 256 && Q->ne[1] >= 128) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // If there are no tensor cores available, use the generic tile kernel:
    if (can_use_vector_kernel) {
        if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
            if (Q->ne[1] == 1) {
                if (!gqa_opt_applies) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        } else {
            if (Q->ne[1] <= 2 && !use_native_tile_kv) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
    }
    return tile_kernel;
}

// fork: the MMA kernel at K 576 / V 512 reads V as the first 512 values of K's rows (V_is_K_view in fattn-mma-f16.cuh). A V of its own (not a view of K) goes to the
// tile kernel, which reads V through its own pointer (K and V converted to f16 apart); before, MMA took it and returned softmax(QK)*K (q4_0 576/512 GQA 4 kv 256: ERR 2).
static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {
    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel_impl(device, dst);
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));
    if (kernel != BEST_FATTN_KERNEL_MMA_F16 || Q->ne[0] != 576 || V_is_K_view) {
        return kernel;
    }
    const bool tile_ok = K->type != GGML_TYPE_TBQ3_0 && V->type != GGML_TYPE_TBQ3_0 && !dst->src[5] && (Q->ne[2] / K->ne[2]) % 4 == 0;
    return tile_ok ? BEST_FATTN_KERNEL_TILE : BEST_FATTN_KERNEL_NONE;
}

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT);

    if (ggml_cuda_fattn_f16_scratch_fork[device]) {
        return ggml_nbytes(dst);
    }

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(device, dst);

    bool need_f16_K = false;
    bool need_f16_V = false;

    switch (kernel) {
        case BEST_FATTN_KERNEL_TILE: {
            const int cc = ggml_cuda_info().devices[device].cc;
            const bool f16_fallback = !ggml_cuda_fattn_tile_use_native_kv(cc, dst);
            need_f16_K = K->type == GGML_TYPE_F32 || f16_fallback;
            need_f16_V = V->type == GGML_TYPE_F32 || f16_fallback;
        } break;
        case BEST_FATTN_KERNEL_MMA_F16:
            need_f16_K = true;
            need_f16_V = true;
            break;
        case BEST_FATTN_KERNEL_VEC: {
            const bool f16_fallback = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) == nullptr;
            need_f16_K = K->type == GGML_TYPE_F32 || f16_fallback;
            need_f16_V = V->type == GGML_TYPE_F32 || f16_fallback;
        } break;
        case BEST_FATTN_KERNEL_NONE:
            break;
    }

    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, need_f16_K, need_f16_V);

    return f16_extra.end - (uintptr_t) dst->data;
}

// fork: one line per distinct case (types, head sizes, GQA, token class, kernel, Q·K mode) naming the kernel that runs; a WARN where quantized K/V takes a slow path
static void ggml_cuda_fattn_log_kernel_fork(const int device, const ggml_tensor * dst, const best_fattn_kernel kernel) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const bool quant_kv = ggml_is_quantized(K->type) || ggml_is_quantized(V->type) || K->type == GGML_TYPE_F8_E4M3 || V->type == GGML_TYPE_F8_E4M3;   // f8: stored narrow too
    const int cc = ggml_cuda_info().devices[device].cc;

    int kq_mode = 0;  // 0: f16 Q·K, 1: int8, 2: int4 emulated on int8, 3: s4, 4: e4m3 (ggml_cuda_flash_attn_ext_mma_f16_case)
    int path    = 0;   // 0: native (K/V read as they are), 1: K/V converted to f16 first, 2: CPU
    bool by_size = false;   // path 1 chosen because it is the faster one at this batch, not for want of a kernel
    const char * family = "cpu";
    switch (kernel) {
        case BEST_FATTN_KERNEL_NONE:
            path = 2;
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            family = "mma";
            if (ggml_cuda_flash_attn_ext_mma_quant_ok_fork(dst)) {
                kq_mode = Q->ne[0] % 32 == 0 ? ggml_cuda_fattn_kq_mode_fork(K->type, cc) : 0;
            } else if (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) {
                path = 1;
                // the kernel could read these blocks, but past one column tile a single f16 conversion is faster (ggml_cuda_flash_attn_ext_mma_quant_ok_fork)
                by_size = ggml_cuda_fattn_mma_quant_fork && turing_mma_available(cc) && ggml_cuda_fattn_mma_quant_heads_fork(K->ne[0], V->ne[0]) &&
                    ggml_cuda_fattn_mma_quant_pair_fork(K->type, V->type);
            }
            break;
        case BEST_FATTN_KERNEL_VEC:
            family = "vec";
            path = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) ? 0 : 1;
            break;
        case BEST_FATTN_KERNEL_TILE:
            family = "tile";
            path = quant_kv && !ggml_cuda_fattn_tile_use_native_kv(cc, dst) ? 1 : 0;
            break;
    }
    const int64_t gqa    = Q->ne[2] / std::max<int64_t>(K->ne[2], 1);
    const int64_t n_tok  = Q->ne[1];
    const int     tokcls = n_tok == 1 ? 0 : n_tok <= 2 ? 1 : n_tok <= 8 ? 2 : n_tok <= 16 ? 3 : n_tok <= 32 ? 4 : 5;
    static const char * tokname[] = {"1", "2", "<=8", "<=16", "<=32", ">32"};

    const uint64_t key = (uint64_t) K->type | (uint64_t) V->type << 8 | (uint64_t) (K->ne[0] & 0xfff) << 16 | (uint64_t) (V->ne[0] & 0xfff) << 28 |
        (uint64_t) (gqa & 0xff) << 40 | (uint64_t) tokcls << 48 | (uint64_t) kernel / 100 << 52 | (uint64_t) kq_mode << 55 | (uint64_t) path << 58 |
        (uint64_t) (device & 0xf) << 60;
    static std::mutex mtx;
    static std::unordered_set<uint64_t> seen;
    {
        std::lock_guard<std::mutex> lock(mtx);
        if (!seen.insert(key).second) {
            return;
        }
    }

    const char * how;
    if (path == 2) {
        how = "no CUDA kernel, the op runs on the CPU";
    } else if (path == 1) {
        how = by_size ? "K/V converted to f16 once, faster than block reads at this batch" : "K/V converted to f16 first";
    } else if (!quant_kv) {
        how = "f16 K/V";
    } else if (kernel != BEST_FATTN_KERNEL_MMA_F16) {
        how = "quantized blocks read in the kernel";
    } else {
        how = kq_mode == 4 ? "f8_e4m3 read in the kernel, fp8 QK (e4m3 mma)" :
              kq_mode == 3 ? "quantized blocks read in the kernel, int4 QK (s4 mma)" :
              kq_mode == 2 ? "quantized blocks read in the kernel, int8 QK on, int4 emulated" :
              kq_mode == 1 ? "quantized blocks read in the kernel, int8 QK on" : "quantized blocks read in the kernel, int8 QK off";
    }
    if (quant_kv && path != 0 && !by_size) {
        GGML_LOG_WARN("fattn kernel: K=%s V=%s hs=%lld/%lld gqa=%lld tokens=%s -> %s (%s) - SLOW path for quantized K/V\n", ggml_type_name(K->type), ggml_type_name(V->type),
            (long long) K->ne[0], (long long) V->ne[0], (long long) gqa, tokname[tokcls], family, how);
    } else {
        GGML_LOG_INFO("fattn kernel: K=%s V=%s hs=%lld/%lld gqa=%lld tokens=%s -> %s (%s)\n", ggml_type_name(K->type), ggml_type_name(V->type),
            (long long) K->ne[0], (long long) V->ne[0], (long long) gqa, tokname[tokcls], family, how);
    }
}

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);
    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst);
    ggml_cuda_fattn_log_kernel_fork(ctx.device, dst, kernel);
    switch (kernel) {
        case BEST_FATTN_KERNEL_NONE:
            GGML_ABORT("fatal error");
        case BEST_FATTN_KERNEL_TILE:
            ggml_cuda_flash_attn_ext_tile(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VEC:
            ggml_cuda_flash_attn_ext_vec(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
            break;
    }
}

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst) {
    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(device, dst);
    if (kernel == BEST_FATTN_KERNEL_NONE && dst->src[0] && dst->src[1] && dst->src[2]) {
        ggml_cuda_fattn_log_kernel_fork(device, dst, kernel);   // the scheduler puts the op on the CPU
    }
    return kernel != BEST_FATTN_KERNEL_NONE;
}
