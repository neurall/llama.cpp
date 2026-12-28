#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "convert.cuh"
#include "cp-async.cuh"
#include "mma.cuh"

#include <cstdint>

#define FATTN_KQ_STRIDE       256
#define HALF_MAX_HALF         __float2half(65504.0f/2) // Use neg. of this instead of -INFINITY to initialize KQ max vals to avoid NaN upon subtraction.
#define SOFTMAX_FTZ_THRESHOLD -20.0f                   // Softmax exp. of values smaller than this are flushed to zero to avoid NaNs.

// log(2) = 0.6931, by adding this to the KQ maximum used for the softmax the numerical range representable
//     by the VKQ accumulators is effectively being shifted up by a factor of 2.
// This reduces issues with numerical overflow but also causes larger values to be flushed to zero.
// However, as the output from FlashAttention will usually be used as an input for a matrix multiplication this should be negligible.
// Still, the value range should be shifted as much as necessary but as little as possible.
// The macro on the following line shifts it by a factor of 2**3=8, as was needed to fix https://github.com/ggml-org/llama.cpp/issues/18606 .
#define FATTN_KQ_MAX_OFFSET (3.0f*0.6931f)

struct fattn_bias_indexed {
    const float   * bias;
    const int32_t * bias_idxs;
    int64_t n_bins;
    int64_t n_keys;
    int64_t query_stride;
    uint3   gqa_ratio; // fastdiv values, the mma kernel wraps the padded Q heads of a K/V head with them

    __device__ fattn_bias_indexed for_head(int64_t first_query, int head) const {
        return {bias + first_query*query_stride + head*n_bins, bias_idxs + first_query*n_keys, n_bins, n_keys, query_stride, gqa_ratio};
    }

    __device__ float add_bin(float mask, int query, int bin) const {
        return bin >= 0 && bin < n_bins ? mask + bias[query*query_stride + bin] : mask;
    }

    __device__ float add(float mask, int query, int key) const {
        return add_bin(mask, query, bias_idxs[query*n_keys + key]);
    }
};

// ggml-cpu returns zero for the 0/0 of a fully masked query.
static __device__ __forceinline__ float fattn_normalize(float value, float rowsum) {
    return value == 0.0f && rowsum == 0.0f ? 0.0f : value/rowsum;
}

using fattn_kernel_t = void (*)(
        const float2 * __restrict__ Q,
        const char   * __restrict__ K,
        const char   * __restrict__ V,
        const half   * __restrict__ mask,
        const float  * __restrict__ sinks,
        const int    * __restrict__ KV_max,
        const int    * __restrict__ KV_rows,
        float        * __restrict__ dst,
        float2       * __restrict__ dst_meta,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t s01,  const int32_t s02,  const int32_t s03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t s11,  const int32_t s12,  const int64_t s13,
                            const int32_t s21,  const int32_t s22,  const int64_t s23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t s31,  const int64_t s32,  const int64_t s33,
        const fattn_bias_indexed bias);

template <typename T_src, typename T_dst>
using fattn_load_tile_t = void (*)(
    const T_src * __restrict__ KV, T_dst * __restrict__ tile_KV, const int D2, const int stride_KV,
    const int k_VKQ_0, const int i_sup, const int32_t * __restrict__ indices);

struct ggml_cuda_flash_attn_ext_f16_extra_data {
    uintptr_t K;
    uintptr_t V;
    uintptr_t end;
};

static inline ggml_cuda_flash_attn_ext_f16_extra_data ggml_cuda_flash_attn_ext_get_f16_extra_data(
        const ggml_tensor * dst, const bool need_f16_K, const bool need_f16_V) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

    ggml_cuda_flash_attn_ext_f16_extra_data data = {};
    data.end = (uintptr_t) dst->data + ggml_nbytes(dst);

    if (need_f16_K && K->type != GGML_TYPE_F16) {
        data.end = GGML_PAD(data.end, 128);
        data.K   = data.end;
        data.end += ggml_nelements(K)*ggml_type_size(GGML_TYPE_F16);
    }

    if (need_f16_V && V->type != GGML_TYPE_F16) {
        if (V_is_K_view) {
            data.V = data.K;
        } else {
            data.end = GGML_PAD(data.end, 128);
            data.V   = data.end;
            data.end += ggml_nelements(V)*ggml_type_size(GGML_TYPE_F16);
        }
    }

    return data;
}

template <int warp_size, int nwarps, int I, int J, int stride_tile,
              bool use_cp_async, bool oob_check, bool use_sparse, bool KV_indirection, bool use_swizzle,
              typename T_src, typename T_dst>
struct flash_attn_load_tile_impl;

template <int warp_size, int nwarps, int I, int J, int stride_tile, bool oob_check, bool use_sparse, bool KV_indirection, bool use_swizzle>
struct flash_attn_load_tile_impl<warp_size, nwarps, I, J, stride_tile, true, oob_check, use_sparse, KV_indirection, use_swizzle, half2, half2> {
    static __device__ __forceinline__ void load(
            const half2 * const __restrict__ KV_in, half2 * const __restrict__ tile_KV, const int D2, const int stride_KV,
            const int k_VKQ_0, const int i_sup, const int32_t * const __restrict__ indices, const int col0) {
        const half2 * const __restrict__ KV = KV_in + col0;   // fork: the slice of the head the tile starts at (half2 units)
        constexpr int cpy_nb = 16;
        constexpr int cpy_ne = cpy_nb / 4;

        static_assert(warp_size == 32, "bad warp_size");
        static_assert(!oob_check || use_sparse, "OOB check not compatible with cp_async");
        static_assert(!use_sparse || KV_indirection, "use_sparse requires KV_indirection");
        static_assert(J % 8 == 0, "bad J");
        static_assert((J/2) % cpy_ne == 0, "bad J");
        GGML_UNUSED(indices);

        // K/V data is loaded with decreasing granularity for D for better memory bandwidth.
        const int chunks_per_row = D2 / cpy_ne;

        auto load_step = [&] __device__ (const int n) {
            const int stride_k = warp_size >> n;
            if (stride_k == 0) {
                return;
            }

            const int k0_start = stride_k == warp_size ? 0 : chunks_per_row - chunks_per_row % (2*stride_k);
            const int k0_stop  =                             chunks_per_row - chunks_per_row % (1*stride_k);
            const int stride_i = warp_size / stride_k;

            if (k0_start == k0_stop) {
                return;
            }

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += nwarps*stride_i) {
                const int i = i0 + threadIdx.y*stride_i + (stride_k == warp_size ? 0 : threadIdx.x / stride_k);

                if (i0 + nwarps*stride_i > I && i >= I) {
                    break;
                }

                constexpr int preload = 64;
                const unsigned int tile_KV_32 = ggml_cuda_cvta_generic_to_shared(tile_KV);

                int64_t i_KV;
                if constexpr (use_sparse) {
                    // padded slots gather row 0, the -inf mask removes their contribution
                    const int32_t index = i < i_sup ? indices[k_VKQ_0 + i] : 0;
                    i_KV = index >= 0 ? index : 0;
                } else if constexpr (KV_indirection) {
                    // K/V rows given per mask column, negative rows are padding
                    i_KV = indices ? max(indices[k_VKQ_0 + i], 0) : k_VKQ_0 + i;
                } else {
                    i_KV = k_VKQ_0 + i;
                }

#pragma unroll
                for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                    const int k = k0 + (stride_k == warp_size ? threadIdx.x : threadIdx.x % stride_k);
                    uint32_t offset = i*stride_tile*sizeof(half2) + k*cpy_nb;
                    if constexpr (use_swizzle) {
                        offset = ggml_cuda_mma::swizzle<stride_tile*sizeof(half2), char>(offset, i);
                    }

                    cp_async_cg_16<preload>(tile_KV_32 + offset, KV + i_KV*stride_KV + k*cpy_ne);
                }
            }
        };
        ggml_cuda_unroll<7>{}(load_step);
    }
};

template <int warp_size, int nwarps, int I, int J, int stride_tile, bool oob_check, bool use_sparse, bool KV_indirection, bool use_swizzle>
struct flash_attn_load_tile_impl<warp_size, nwarps, I, J, stride_tile, false, oob_check, use_sparse, KV_indirection, use_swizzle, half2, half2> {
    static __device__ __forceinline__ void load(
            const half2 * const __restrict__ KV_in, half2 * const __restrict__ tile_KV, const int D2, const int stride_KV,
            const int k_VKQ_0, const int i_sup, const int32_t * const __restrict__ indices, const int col0) {
        const half2 * const __restrict__ KV = KV_in + col0;   // fork: the slice of the head the tile starts at (half2 units)
        constexpr int cpy_nb = 16;
        constexpr int cpy_ne = cpy_nb / 4;

        static_assert(!use_sparse || KV_indirection, "use_sparse requires KV_indirection");
        static_assert(J % 8 == 0, "bad J");
        static_assert((J/2) % cpy_ne == 0, "bad J");
        GGML_UNUSED(indices);

        // K/V data is loaded with decreasing granularity for D for better memory bandwidth.
        const int chunks_per_row = D2 / cpy_ne;

        auto load_step = [&] __device__ (const int n) {
            const int stride_k = warp_size >> n;
            if (stride_k == 0) {
                return;
            }

            const int k0_start = stride_k == warp_size ? 0 : chunks_per_row - chunks_per_row % (2*stride_k);
            const int k0_stop  =                             chunks_per_row - chunks_per_row % (1*stride_k);
            const int stride_i = warp_size / stride_k;

            if (k0_start == k0_stop) {
                return;
            }

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += nwarps*stride_i) {
                const int i = i0 + threadIdx.y*stride_i + (stride_k == warp_size ? 0 : threadIdx.x / stride_k);

                if (i0 + nwarps*stride_i > I && i >= I) {
                    break;
                }

                // fork: a row behind the end is written as zeros right into the tile. Upstream copies it from a row of zeros on the stack, through a pointer that may also be VRAM:
                // nvcc 13.4 dropped the writes to that row in some kernels, whatever its type. The tile then held stale bytes, and with a weight of 0 those gave NaN
                const bool exists = use_sparse || !oob_check || i < i_sup;
#pragma unroll
                for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                    const int k = k0 + (stride_k == warp_size ? threadIdx.x : threadIdx.x % stride_k);

                    const half2 * src;
                    if constexpr (use_sparse) {
                        const int64_t i_KV = max(indices[k_VKQ_0 + min(i, i_sup - 1)], 0);
                        src = KV + i_KV*stride_KV + k*cpy_ne;
                    } else if (exists) {
                        if constexpr (KV_indirection) {
                            const int64_t i_KV = indices ? max(indices[k_VKQ_0 + i], 0) : k_VKQ_0 + i;
                            src = KV + i_KV*stride_KV + k*cpy_ne;
                        } else {
                            src = KV + int64_t(k_VKQ_0 + i)*stride_KV + k*cpy_ne;
                        }
                    } else {
                        src = nullptr;
                    }

                    half2 * dst;
                    if constexpr (use_swizzle) {
                        dst = ggml_cuda_mma::swizzle<stride_tile>(tile_KV, i*stride_tile + k*cpy_ne, i);
                    } else {
                        dst = tile_KV + i*stride_tile + k*cpy_ne;
                    }

                    if (exists) {
                        ggml_cuda_memcpy_1<cpy_nb>(dst, src);
                    } else {
                        *((int4 *) dst) = make_int4(0, 0, 0, 0);
                    }
                }
            }
        };
        ggml_cuda_unroll<7>{}(load_step);
    }
};

template <int warp_size, int nwarps, int I, int J, int stride_tile, bool oob_check, bool use_sparse, bool KV_indirection>
struct flash_attn_load_tile_impl<warp_size, nwarps, I, J, stride_tile, false, oob_check, use_sparse, KV_indirection, false, half2, float> {
    static __device__ __forceinline__ void load(
            const half2 * const __restrict__ KV_in, float * const __restrict__ tile_KV, const int D2, const int stride_KV,
            const int k_VKQ_0, const int i_sup, const int32_t * const __restrict__ indices, const int col0) {
        const half2 * const __restrict__ KV = KV_in + col0;
        constexpr int cpy_nb = 16;
        constexpr int cpy_ne = cpy_nb / 4;
        constexpr int h2_per_chunk = cpy_ne / 2;

        static_assert(!use_sparse || KV_indirection, "use_sparse requires KV_indirection");
        static_assert(J % 8 == 0, "bad J");
        static_assert(J % cpy_ne == 0, "bad J");
        GGML_UNUSED(indices);

        // K/V data is loaded with decreasing granularity for D for better memory bandwidth.
        const int chunks_per_row = D2 / h2_per_chunk;
        const half2 * const __restrict__ KV_0 = use_sparse || (KV_indirection && indices) ? KV : KV + int64_t(k_VKQ_0)*stride_KV;

        auto load_step = [&] __device__ (const int n) {
            const int stride_k = warp_size >> n;
            if (stride_k == 0) {
                return;
            }

            const int k0_start = stride_k == warp_size ? 0 : chunks_per_row - chunks_per_row % (2*stride_k);
            const int k0_stop  =                             chunks_per_row - chunks_per_row % (1*stride_k);
            const int stride_i = warp_size / stride_k;

            if (k0_start == k0_stop) {
                return;
            }

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += nwarps*stride_i) {
                const int i = i0 + threadIdx.y*stride_i + (stride_k == warp_size ? 0 : threadIdx.x / stride_k);

                if (i0 + nwarps*stride_i > I && i >= I) {
                    break;
                }

                const bool exists = use_sparse || !oob_check || i < i_sup;   // fork: as in the loader above
#pragma unroll
                for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                    const int k = k0 + (stride_k == warp_size ? threadIdx.x : threadIdx.x % stride_k);

                    const half2 * src;
                    if constexpr (use_sparse) {
                        const int64_t i_KV = max(indices[k_VKQ_0 + min(i, i_sup - 1)], 0);
                        src = KV + i_KV*stride_KV + k*h2_per_chunk;
                    } else if (exists) {
                        if constexpr (KV_indirection) {
                            if (indices) {
                                const int64_t i_KV = max(indices[k_VKQ_0 + i], 0);
                                src = KV_0 + i_KV*stride_KV + k*h2_per_chunk;
                            } else {
                                src = KV_0 + i*stride_KV + k*h2_per_chunk;
                            }
                        } else {
                            src = KV_0 + i*stride_KV + k*h2_per_chunk;
                        }
                    } else {
                        src = nullptr;
                    }

                    if (!exists) {
                        *((int4 *) (tile_KV + i*stride_tile + k*cpy_ne)) = make_int4(0, 0, 0, 0);
                        continue;
                    }
                    __align__(16) half2 tmp_h2[h2_per_chunk];
                    ggml_cuda_memcpy_1<sizeof(tmp_h2)>(tmp_h2, src);

                    __align__(16) float2 tmp_f2[h2_per_chunk];
#pragma unroll
                    for (int l = 0; l < h2_per_chunk; ++l) {
                        tmp_f2[l] = __half22float2(tmp_h2[l]);
                    }
                    ggml_cuda_memcpy_1<sizeof(tmp_f2)>(tile_KV + i*stride_tile + k*cpy_ne, tmp_f2);
                }
            }
        };
        ggml_cuda_unroll<7>{}(load_step);
    }
};

typedef void (*dequantize_V_t)(const void *, void *, const int64_t);

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q4_0(const void * GGML_CUDA_RESTRICT vx, void * GGML_CUDA_RESTRICT dst, const int64_t i0) {
    const block_q4_0 * x = (const block_q4_0 *) vx;

    const int64_t ib    =  i0          /  QK4_0;
    const int     iqs   =  i0          % (QK4_0/2);
    const int     shift = (i0 % QK4_0) / (QK4_0/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne, 2>(&q, x[ib].qs + iqs);
#if defined(GGML_USE_HIP)
    // Keep this VMEM read close to its packed-byte dequantization. Hoisting it too far
    // increases VGPR pressure substantially in some FlashAttention vector kernels.
    __builtin_amdgcn_sched_group_barrier(0x20, 1, 0);
#endif // defined(GGML_USE_HIP)
    q >>= 4*shift;
    q &= 0x0F0F0F0F;
    q = __vsub4(q, 0x08080808);

    const int8_t * q8 = (const int8_t *) &q;

    if constexpr (std::is_same_v<T, half>) {
#ifdef FP16_AVAILABLE
        const half2 d = __half2half2(x[ib].d);

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]);
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same_v<T, float>) {
        const float d = x[ib].d;

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = d * q8[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q8_0(const void * GGML_CUDA_RESTRICT vx, void * GGML_CUDA_RESTRICT dst, const int64_t i0) {
    const block_q8_0 * x = (const block_q8_0 *) vx;

    const int64_t ib  = i0 / QK8_0;
    const int     iqs = i0 % QK8_0;

    static_assert(ne % 2 == 0, "bad ne");
    int8_t qs[ne];
    ggml_cuda_memcpy_1<ne, 2>(qs, x[ib].qs + iqs);

    if constexpr (std::is_same<T, half>::value) {
#ifdef FP16_AVAILABLE
        const half2 d = __half2half2(x[ib].d);

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(qs[l0 + 0], qs[l0 + 1]);
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same<T, float>::value) {
        const float d = x[ib].d;

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = d * qs[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }
}

// fork: the MMA kernel's quantized K/V tile loaders are in fattn-mma-load-fork.cuh

template <int warp_size, int nwarps, int I, int J, int stride_tile, bool use_cp_async, bool oob_check, bool use_sparse, bool KV_indirection, bool use_swizzle, typename T_src, typename T_dst>
static __device__ __forceinline__ void flash_attn_load_tile(
        const T_src * const __restrict__ KV, T_dst * const __restrict__ tile_KV, const int D2, const int stride_KV,
        const int k_VKQ_0, const int i_sup, const int32_t * const __restrict__ indices, const int col0 = 0) {
    flash_attn_load_tile_impl<warp_size, nwarps, I, J, stride_tile, use_cp_async, oob_check, use_sparse, KV_indirection, use_swizzle, T_src, T_dst>::load(
        KV, tile_KV, D2, stride_KV, k_VKQ_0, i_sup, indices, col0);
}

// Helper function to get a C++ type for calculating pointer offsets from a ggml type:
template <ggml_type type>
static __host__ __device__ auto ggml_cuda_fattn_kv_dtype() {
    if constexpr (type == GGML_TYPE_F16) {
        return half2{};
    } else if constexpr (type == GGML_TYPE_Q8_0) {   // fork: the MMA kernel reads q8_0 / q4_0 K/V as blocks (flash_attn_load_tile_quant_mma)
        return block_q8_0{};
    } else if constexpr (type == GGML_TYPE_Q4_0) {
        return block_q4_0{};
    } else if constexpr (type == GGML_TYPE_TBQ3_0) {   // fork
        return block_tbq3_0{};
    } else if constexpr (type == GGML_TYPE_F8_E4M3) {   // fork: strides in bytes; the loader converts to f16 (or keeps the bytes for e4m3 Q·K)
        return ggml_fp8_e4m3_t{};
    } else {
        static_assert(type == -1, "bad type");
    }
}

void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max, cudaStream_t stream);

template<int D, int ncols1, int ncols2> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_stream_k_fixup_uniform(
        float * dst_ptr,
        const float2 * dst_fixup_ptr,
        const int ne01, const int ne02,
        const int ne12, const int nblocks_stream_k,
        const int gqa_ratio,
        const int blocks_per_tile,
        const uint3 fd_iter_j_z_ne12,
        const uint3 fd_iter_j_z,
        const uint3 fd_iter_j) {
    constexpr int ncols = ncols1*ncols2;
    ggml_cuda_pdl_lc();
    float        * GGML_CUDA_RESTRICT dst       = dst_ptr;
    const float2 * GGML_CUDA_RESTRICT dst_fixup = dst_fixup_ptr;

    const int tile_idx = blockIdx.x; // One block per output tile.
    const int j        = blockIdx.y;
    const int c        = blockIdx.z;
    const int jc       = j*ncols2 + c;
    const int tid      = threadIdx.x;

    // nblocks_stream_k is a multiple of ntiles_dst (== gridDim.x), so each tile gets the same number of blocks.
    const int b_first = tile_idx * blocks_per_tile;
    const int b_last  = b_first + blocks_per_tile - 1;

    const float * dst_fixup_data = ((const float *) dst_fixup) + nblocks_stream_k*(2*2*ncols);

    // z_KV == K/V head index, zt_gqa = Q head start index per K/V head, jt = token position start index
    const uint2 dm0 = fast_div_modulo(tile_idx, fd_iter_j_z_ne12);
    const uint2 dm1 = fast_div_modulo(dm0.y,    fd_iter_j_z);
    const uint2 dm2 = fast_div_modulo(dm1.y,    fd_iter_j);

    const int sequence = dm0.x;
    const int z_KV     = dm1.x;
    const int zt_gqa   = dm2.x;
    const int jt       = dm2.y;

    const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2; // Global Q head start index.

    if (jt*ncols1 + j >= ne01 || zt_gqa*ncols2 + c >= gqa_ratio) {
        return;
    }

    dst += sequence*ne02*ne01*D + jt*ne02*(ncols1*D) + zt_Q*D + (j*ne02 + c)*D + tid;

    ggml_cuda_pdl_sync();
    // Load the partial result that needs a fixup
    float dst_val = *dst;
    float max_val;
    float rowsum;
    {
        const float2 tmp = dst_fixup[b_last*ncols + jc];
        max_val = tmp.x;
        rowsum  = tmp.y;
    }

    // Combine with all previous blocks in this tile.
    for (int bidx = b_last - 1; bidx >= b_first; --bidx) {
        const float dst_add = dst_fixup_data[bidx*ncols*D + jc*D + tid];

        const float2 tmp = dst_fixup[(nblocks_stream_k + bidx)*ncols + jc];

        const float max_val_new = fmaxf(max_val, tmp.x);

        const float diff_val = max_val - max_val_new;
        const float diff_add = tmp.x   - max_val_new;

        const float scale_val = diff_val >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_val) : 0.0f;
        const float scale_add = diff_add >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_add) : 0.0f;

        dst_val = scale_val*dst_val + scale_add*dst_add;
        rowsum  = scale_val*rowsum  + scale_add*tmp.y;

        max_val = max_val_new;
    }

    // Write back final result:
    *dst = fattn_normalize(dst_val, rowsum);
}

// General fixup kernel for the case where the number of blocks per tile is not uniform across tiles
// (blocks_num.x not a multiple of ntiles_dst)
template <int D, int ncols1, int ncols2> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_stream_k_fixup_general(
        float * dst_ptr,
        const float2 * dst_fixup_ptr,
        const int ne01, const int ne02,
        const int gqa_ratio,
        const int total_work,
        const uint3 fd_iter_k_j_z_ne12,
        const uint3 fd_iter_k_j_z,
        const uint3 fd_iter_k_j,
        const uint3 fd_iter_k) {
    float        * GGML_CUDA_RESTRICT dst       = dst_ptr;
    const float2 * GGML_CUDA_RESTRICT dst_fixup = dst_fixup_ptr;
    constexpr int ncols = ncols1*ncols2;

    const int bidx0 = blockIdx.x;
    const int j     = blockIdx.y;
    const int c     = blockIdx.z;
    const int jc    = j*ncols2 + c;
    const int tid   = threadIdx.x;

    const float * dst_fixup_data = ((const float *) dst_fixup) + gridDim.x*(2*2*ncols);

    const int kbc0      = int64_t(bidx0 + 0)*total_work / gridDim.x;
    const int kbc0_stop = int64_t(bidx0 + 1)*total_work / gridDim.x;

    const bool did_not_have_any_data   = kbc0 == kbc0_stop;
    const bool wrote_beginning_of_tile = fastmodulo(kbc0, fd_iter_k) == 0;
    const bool did_not_write_last      = fastdiv(kbc0, fd_iter_k) == fastdiv(kbc0_stop, fd_iter_k) && fastmodulo(kbc0_stop, fd_iter_k) != 0;
    if (did_not_have_any_data || wrote_beginning_of_tile || did_not_write_last) {
        return;
    }

    // z_KV == K/V head index, zt_gqa = Q head start index per K/V head, jt = token position start index
    const uint2 dm0 = fast_div_modulo(kbc0, fd_iter_k_j_z_ne12);
    const uint2 dm1 = fast_div_modulo(dm0.y, fd_iter_k_j_z);
    const uint2 dm2 = fast_div_modulo(dm1.y, fd_iter_k_j);
    const uint2 dm3 = fast_div_modulo(dm2.y, fd_iter_k);

    const int sequence = dm0.x;
    const int z_KV     = dm1.x;
    const int zt_gqa   = dm2.x;
    const int jt       = dm3.x;

    const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2; // Global Q head start index.

    if (jt*ncols1 + j >= ne01 || zt_gqa*ncols2 + c >= gqa_ratio) {
        return;
    }

    dst += sequence*ne02*ne01*D + jt*ne02*(ncols1*D) + zt_Q*D + (j*ne02 + c)*D + tid;

    // Load the partial result that needs a fixup:
    float dst_val = 0.0f;
    float max_val = 0.0f;
    float rowsum  = 0.0f;
    ggml_cuda_pdl_sync();
    {
        dst_val = *dst;

        const float2 tmp = dst_fixup[bidx0*ncols + jc];
        max_val = tmp.x;
        rowsum  = tmp.y;
    }

    // Iterate over previous blocks and compute the combined results.
    // All CUDA blocks that get here must have a previous block that needs a fixup.
    const int tile_kbc0 = fastdiv(kbc0, fd_iter_k);
    int bidx = bidx0 - 1;
    int kbc_stop = kbc0;
    while(true) {
        const int kbc = int64_t(bidx)*total_work / gridDim.x;
        if (kbc == kbc_stop) { // Did not have any data.
            bidx--;
            kbc_stop = kbc;
            continue;
        }

        const float dst_add = dst_fixup_data[bidx*ncols*D + jc*D + tid];

        const float2 tmp = dst_fixup[(gridDim.x + bidx)*ncols + jc];

        // Scale the current and new value accumulators depending on the max. values.
        const float max_val_new = fmaxf(max_val, tmp.x);

        const float diff_val = max_val - max_val_new;
        const float diff_add = tmp.x   - max_val_new;

        const float scale_val = diff_val >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_val) : 0.0f;
        const float scale_add = diff_add >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_add) : 0.0f;

        dst_val = scale_val*dst_val + scale_add*dst_add;
        rowsum  = scale_val*rowsum  + scale_add*tmp.y;

        max_val = max_val_new;

        // If this block started in a previous tile we are done and don't need to combine additional partial results.
        if (fastmodulo(kbc, fd_iter_k) == 0 || fastdiv(kbc, fd_iter_k) < uint32_t(tile_kbc0)) {
            break;
        }
        bidx--;
        kbc_stop = kbc;
    }

    // Write back final result:
    *dst = fattn_normalize(dst_val, rowsum);
}

template <int ncols1>
void launch_fattn_mask_to_KV_max(const ggml_cuda_kernel_launch_params & params, const half2 * mask, int * KV_max, int iter_k, int64_t s31, uint3 ne33, int64_t s33,
        int k0_mask, int n_rows);   // fork: k0_mask, n_rows (flash_attn_mask_to_KV_max in fattn.cu)

template <int DV>
void launch_fattn_combine_results(const ggml_cuda_kernel_launch_params & params, const float * parts, const float2 * meta, float * dst, int parallel_blocks);

// fork: the expert-cache pool lends a graph its CUDA scratch before the graph runs, computed per node (ggml_cuda_fattn_scratch_fork, ggml-cuda.cu). While this is
// set, launch_fattn converts, takes and launches nothing: it adds the pool allocations it would make, in the same order, each from a multiple of 256 (as
// ggml_cuda_pool_scratch places them), to *ggml_cuda_fattn_plan_fork and returns. The kernel choice and the occupancy query run as in a real call, so the bytes are
// the call's own; tests/test-scratch-fork.cpp runs the op and checks them.
extern thread_local size_t * ggml_cuda_fattn_plan_fork;

// fork: the f16 copies of quantized K / V in a graph the pool lends scratch to: from the scratch, which all nodes share, so a graph holds ONE layer's copies. Inside each
// attention node's tensor (upstream, f16_extra) the copies of the layers rarely reuse each other's place and the lend grew by about 37 KB per cell on Qwen3.6 at q8_0, ten
// times what the pool plans with (kv_lend_pc_of), so a 128k prompt was refused. Set once for a device, before its first planned graph, and never cleared: a graph allocated
// earlier has its copies in its tensors and simply does not use them.
extern bool ggml_cuda_fattn_f16_scratch_fork[GGML_CUDA_MAX_DEVICES];
extern bool ggml_cuda_fattn_rows_fork;   // fattn.cu: --moe fattn-rows (see launch_fattn)

// fork: the template kernels launch_fattn_impl launches, and the template values it reads; filled in by launch_fattn where it is instantiated
struct fattn_launch_kernels {
    void (*mask_to_KV_max)(const ggml_cuda_kernel_launch_params &, const half2 *, int *, int, int64_t, uint3, int64_t, int, int);   // upstream's launch wrappers (fattn.cu)
    void (*fixup_uniform)(float *, const float2 *, int, int, int, int, int, int, uint3, uint3, uint3);
    void (*fixup_general)(float *, const float2 *, int, int, int, int, uint3, uint3, uint3, uint3);
    void (*combine)(const ggml_cuda_kernel_launch_params &, const float *, const float2 *, float *, int);
    int    DV;
    int    ncols1;
    int    ncols2;
    size_t K_stride;   // sizeof(T_K_stride)
    size_t V_stride;   // sizeof(T_V_stride)
};

// fattn-common.cu: the host side (f16 conversion, mask scan, grid, fixup); a plain function, so an edit to it rebuilds one object, not every FA instance
void launch_fattn_impl(
    ggml_backend_cuda_context & ctx, ggml_tensor * dst, fattn_kernel_t fattn_kernel, const fattn_launch_kernels & lk,
    const int nwarps, const size_t nbytes_shared,
    const int nbatch_fa, const bool need_f16_K, const bool need_f16_V, const bool stream_k, const bool use_sparse,
    const int warp_size, const bool async_kv_preload, const bool fold_gqa);

template <int DV, int ncols1, int ncols2, typename T_K_stride, typename T_V_stride>
void launch_fattn(
    ggml_backend_cuda_context & ctx, ggml_tensor * dst, fattn_kernel_t fattn_kernel,
    const int nwarps, const size_t nbytes_shared,
    const int nbatch_fa, const bool need_f16_K, const bool need_f16_V, const bool stream_k, const bool use_sparse,
    const int warp_size = WARP_SIZE, const bool async_kv_preload = false, const bool fold_gqa = false
) {
    const fattn_launch_kernels lk = {
        launch_fattn_mask_to_KV_max<ncols1>,
        flash_attn_stream_k_fixup_uniform<DV, ncols1, ncols2>,
        flash_attn_stream_k_fixup_general<DV, ncols1, ncols2>,
        launch_fattn_combine_results<DV>,
        DV, ncols1, ncols2, sizeof(T_K_stride), sizeof(T_V_stride),
    };
    launch_fattn_impl(ctx, dst, fattn_kernel, lk, nwarps, nbytes_shared, nbatch_fa, need_f16_K, need_f16_V, stream_k, use_sparse,
        warp_size, async_kv_preload, fold_gqa);
}
