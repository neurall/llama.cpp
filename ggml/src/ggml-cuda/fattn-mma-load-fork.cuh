#pragma once
// fork: the MMA kernel's loaders of quantized K/V tiles (q8_0, q4_0, tbq3_0, f8_e4m3 into f16; int8 / int4 / e4m3 Q·K tiles) and their
// layout traits. Only fattn-mma-f16.cuh includes this: a change here rebuilds the MMA instances, not the vec / tile kernels that include fattn-common.cuh.

#include "fattn-common.cuh"
#include "mma-fork.cuh"
#include "../ggml-tbq-fork.h"   // the TBQ3_0 levels and index helpers (fattn-common.cuh needs only the block layout, ggml-common.h)

// fork: q8_0 / q4_0 K/V rows dequantized into the f16 tile as they are loaded (the MMA kernel on quantized KV without a conversion pass over every cell first).
// KV: the blocks of the first row (stride_KV in blocks); col0 and the tile's columns in half2 units of the head (a chunk of 4 half2 = 8 values lies in one block).
// Loads are synchronous (no cp.async: the values change on the way); same rows and zero padding as the f16 loader. Values equal ggml's to_fp16 conversion
// (d * q in one rounding to half).
template <int warp_size, int nwarps, int I, int J, int stride_tile, bool oob_check, bool use_sparse, bool KV_indirection, bool use_swizzle, typename T_blk>
static __device__ __forceinline__ void flash_attn_load_tile_quant_mma(
        const T_blk * const __restrict__ KV, half2 * const __restrict__ tile_KV, const int D2, const int stride_KV,
        const int k_VKQ_0, const int i_sup, const int32_t * const __restrict__ indices, const int col0) {
    constexpr int cpy_nb = 16;
    constexpr int cpy_ne = cpy_nb / 4;   // half2 per chunk: 8 values
    static_assert(std::is_same_v<T_blk, block_q8_0> || std::is_same_v<T_blk, block_q4_0> || std::is_same_v<T_blk, block_tbq3_0> ||
                  std::is_same_v<T_blk, ggml_fp8_e4m3_t>, "bad block type");
    static_assert(!use_sparse || KV_indirection, "use_sparse requires KV_indirection");
    static_assert(J % 8 == 0, "bad J");
    static_assert((J/2) % cpy_ne == 0, "bad J");
#ifdef FP16_AVAILABLE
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

            int64_t i_KV = 0;
            bool    zero = false;
            if constexpr (use_sparse) {
                const int32_t index = i < i_sup ? indices[k_VKQ_0 + i] : -1;
                zero = index < 0;
                i_KV = zero ? 0 : index;
            } else if (!oob_check || i < i_sup) {
                if constexpr (KV_indirection) {
                    i_KV = indices ? max(indices[k_VKQ_0 + i], 0) : k_VKQ_0 + i;
                } else {
                    i_KV = k_VKQ_0 + i;
                }
            } else {
                zero = true;
            }
            const T_blk * row = KV + i_KV*stride_KV;

#pragma unroll
            for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                const int k = k0 + (stride_k == warp_size ? threadIdx.x : threadIdx.x % stride_k);

                __align__(16) half2 tmp[cpy_ne] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
                if (!zero) {
                    const int e0 = 2*(col0 + k*cpy_ne);
                    if constexpr (std::is_same_v<T_blk, ggml_fp8_e4m3_t>) {   // f8_e4m3: 8 bytes; e4m3 -> f16 is exact (cvt.rn.f16x2.e4m3x2 on sm_89+, cuda_fp8's software path below)
                        uint16_t p[4];
                        ggml_cuda_memcpy_1<8>(p, (const uint8_t *) row + e0);
#pragma unroll
                        for (int t = 0; t < 4; ++t) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                            tmp[t] = __half2(__nv_cvt_fp8x2_to_halfraw2(p[t], __NV_E4M3));
#else
                            tmp[t] = make_half2(__float2half(ggml_cuda_f8_e4m3_to_fp32(p[t] & 0xFF)), __float2half(ggml_cuda_f8_e4m3_to_fp32(p[t] >> 8)));
#endif // defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                        }
                    } else if constexpr (std::is_same_v<T_blk, block_q8_0>) {
                        dequantize_V_q8_0<half, 8>(row, tmp, e0);
                    } else if constexpr (std::is_same_v<T_blk, block_q4_0>) {
                        dequantize_V_q4_0<half, 4>(row, tmp,     e0);
                        dequantize_V_q4_0<half, 4>(row, tmp + 2, e0 + 4);
                    } else {   // TBQ3_0: 8 values of one block (e0 a multiple of 8, QK_TBQ3_0 too), level times scale as ggml's to_fp16
                        const block_tbq3_0 & blk = row[e0 / QK_TBQ3_0];
                        const float d  = __half2float(blk.d);
                        const int   j0 = e0 % QK_TBQ3_0;
#pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            tmp[t] = make_half2(__float2half(d * tbq3_level(tbq3_index(blk.qs, blk.qh, j0 + 2*t + 0))),
                                                __float2half(d * tbq3_level(tbq3_index(blk.qs, blk.qh, j0 + 2*t + 1))));
                        }
                    }
                }

                half2 * dst;
                if constexpr (use_swizzle) {
                    dst = ggml_cuda_mma::swizzle<stride_tile>(tile_KV, i*stride_tile + k*cpy_ne, i);
                } else {
                    dst = tile_KV + i*stride_tile + k*cpy_ne;
                }
                ggml_cuda_memcpy_1<cpy_nb>(dst, tmp);
            }
        }
    };
    ggml_cuda_unroll<7>{}(load_step);
#else
    GGML_UNUSED_VARS(KV, tile_KV, D2, stride_KV, k_VKQ_0, i_sup, indices, col0);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

template <int warp_size, int nwarps, int I, int J, int stride_tile, bool use_cp_async, bool oob_check, bool use_sparse, bool KV_indirection, bool use_swizzle>
struct flash_attn_load_tile_impl<warp_size, nwarps, I, J, stride_tile, use_cp_async, oob_check, use_sparse, KV_indirection, use_swizzle, block_q8_0, half2> {
    static __device__ __forceinline__ void load(
            const block_q8_0 * const __restrict__ KV, half2 * const __restrict__ tile_KV, const int D2, const int stride_KV,
            const int k_VKQ_0, const int i_sup, const int32_t * const __restrict__ indices, const int col0) {
        flash_attn_load_tile_quant_mma<warp_size, nwarps, I, J, stride_tile, oob_check, use_sparse, KV_indirection, use_swizzle, block_q8_0>(
            KV, tile_KV, D2, stride_KV, k_VKQ_0, i_sup, indices, col0);
    }
};

template <int warp_size, int nwarps, int I, int J, int stride_tile, bool use_cp_async, bool oob_check, bool use_sparse, bool KV_indirection, bool use_swizzle>
struct flash_attn_load_tile_impl<warp_size, nwarps, I, J, stride_tile, use_cp_async, oob_check, use_sparse, KV_indirection, use_swizzle, block_q4_0, half2> {
    static __device__ __forceinline__ void load(
            const block_q4_0 * const __restrict__ KV, half2 * const __restrict__ tile_KV, const int D2, const int stride_KV,
            const int k_VKQ_0, const int i_sup, const int32_t * const __restrict__ indices, const int col0) {
        flash_attn_load_tile_quant_mma<warp_size, nwarps, I, J, stride_tile, oob_check, use_sparse, KV_indirection, use_swizzle, block_q4_0>(
            KV, tile_KV, D2, stride_KV, k_VKQ_0, i_sup, indices, col0);
    }
};

template <int warp_size, int nwarps, int I, int J, int stride_tile, bool use_cp_async, bool oob_check, bool use_sparse, bool KV_indirection, bool use_swizzle>
struct flash_attn_load_tile_impl<warp_size, nwarps, I, J, stride_tile, use_cp_async, oob_check, use_sparse, KV_indirection, use_swizzle, block_tbq3_0, half2> {
    static __device__ __forceinline__ void load(
            const block_tbq3_0 * const __restrict__ KV, half2 * const __restrict__ tile_KV, const int D2, const int stride_KV,
            const int k_VKQ_0, const int i_sup, const int32_t * const __restrict__ indices, const int col0) {
        flash_attn_load_tile_quant_mma<warp_size, nwarps, I, J, stride_tile, oob_check, use_sparse, KV_indirection, use_swizzle, block_tbq3_0>(
            KV, tile_KV, D2, stride_KV, k_VKQ_0, i_sup, indices, col0);
    }
};

// fork: f8_e4m3 K/V (plain e4m3 bytes, one per value, no block scale) converted to f16 into the tile. Synchronous like the blocks: cp.async copies the
// bytes unchanged and the conversion would need a second pass over the tile. e4m3 Q·K (GGML_CUDA_FATTN_KQ_F8) keeps K's raw bytes in the tile instead.
template <int warp_size, int nwarps, int I, int J, int stride_tile, bool use_cp_async, bool oob_check, bool use_sparse, bool KV_indirection, bool use_swizzle>
struct flash_attn_load_tile_impl<warp_size, nwarps, I, J, stride_tile, use_cp_async, oob_check, use_sparse, KV_indirection, use_swizzle, ggml_fp8_e4m3_t, half2> {
    static __device__ __forceinline__ void load(
            const ggml_fp8_e4m3_t * const __restrict__ KV, half2 * const __restrict__ tile_KV, const int D2, const int stride_KV,
            const int k_VKQ_0, const int i_sup, const int32_t * const __restrict__ indices, const int col0) {
        flash_attn_load_tile_quant_mma<warp_size, nwarps, I, J, stride_tile, oob_check, use_sparse, KV_indirection, use_swizzle, ggml_fp8_e4m3_t>(
            KV, tile_KV, D2, stride_KV, k_VKQ_0, i_sup, indices, col0);
    }
};

// fork: Q·K on int8 tensor cores (--moe fattn-kq-i8=1). K's q8_0 / q4_0 values go into the tile as int8 (q4_0 unpacked, both exact) with one float scale per row
// and unit of 32 values (a tbq3_0 block of QK_TBQ3_0 values writes its scale for each of its units): I rows of J int8 (a row J + 16 bytes: the 16 bytes put consecutive rows on other banks), then I x J/32 scales. A K pointer of this type selects it.
// i4 = 1: int4 emulation (GGML_CUDA_FATTN_KQ_I4EMU, q4_0 / tbq3_0 K only): Q on [-7, 7], tbq3_0 K on its odd s4 levels (TBQ3_LEVELS_I4), still in int8 containers.
// i4 = 2: real int4 (GGML_CUDA_FATTN_KQ_I4, q4_0 / tbq3_0 K only): the same values packed as s4, 16 bytes per 32 values, byte j = value j (low nibble) and
// value j + 16 (high nibble) as in q4_0, Q packed the same way (a row J/2 + 16 bytes); Q·K on s4 m16n8k32 (mma_s4).
// i4 = 3: e4m3 (GGML_CUDA_FATTN_KQ_F8, f8_e4m3 K only, sm_89+): K's raw e4m3 bytes in the int8 layout (no unpack, no scale: dK = 1, the scales are not written),
// Q as e4m3 with one scale per 32 values (amax / 448); Q·K on e4m3 m16n8k32 with f32 sums (mma_e4m3).
template <typename T_blk, int i4 = 0> struct fattn_kq_i8 { T_blk b; };
template <typename T> struct fattn_is_kq_f8 : std::false_type {};
template <typename T_blk> struct fattn_is_kq_f8<fattn_kq_i8<T_blk, 3>> : std::true_type {};
template <typename T> struct fattn_is_kq_i8 : std::false_type {};
template <typename T_blk, int i4> struct fattn_is_kq_i8<fattn_kq_i8<T_blk, i4>> : std::true_type {};
template <typename T> struct fattn_is_kq_i4emu : std::false_type {};
template <typename T_blk> struct fattn_is_kq_i4emu<fattn_kq_i8<T_blk, 1>> : std::true_type {};
template <typename T> struct fattn_is_kq_s4 : std::false_type {};
template <typename T_blk> struct fattn_is_kq_s4<fattn_kq_i8<T_blk, 2>> : std::true_type {};
template <int I, int J, bool s4 = false> struct fattn_kq_i8_layout {
    static constexpr int row   = (s4 ? J/2 : J) + 16;
    static constexpr int nblk  = J / 32;
    static constexpr int bytes = I*row + I*nblk*int(sizeof(float));
};

template <int warp_size, int nwarps, int I, int J, int stride_tile, bool use_cp_async, bool oob_check, bool use_sparse, bool KV_indirection, bool use_swizzle, typename T_blk, int i4>
struct flash_attn_load_tile_impl<warp_size, nwarps, I, J, stride_tile, use_cp_async, oob_check, use_sparse, KV_indirection, use_swizzle, fattn_kq_i8<T_blk, i4>, half2> {
    static __device__ __forceinline__ void load(
            const fattn_kq_i8<T_blk, i4> * const __restrict__ KV_w, half2 * const __restrict__ tile_KV, const int D2, const int stride_KV,
            const int k_VKQ_0, const int i_sup, const int32_t * const __restrict__ indices, const int col0) {
        constexpr bool s4 = i4 == 2;
        constexpr bool f8 = i4 == 3;
        using L = fattn_kq_i8_layout<I, J, s4>;
        static_assert(f8 ? std::is_same_v<T_blk, ggml_fp8_e4m3_t> :
                      std::is_same_v<T_blk, block_q8_0> || std::is_same_v<T_blk, block_q4_0> || std::is_same_v<T_blk, block_tbq3_0>, "bad block type");
        static_assert(!i4 || !std::is_same_v<T_blk, block_q8_0>, "int4 Q·K: q4_0 / tbq3_0 K only (q8_0 values do not fit 4 bits)");
        static_assert(J % 32 == 0, "bad J");
        static_assert(L::bytes <= I*stride_tile*int(sizeof(half2)), "the int8 K tile does not fit the f16 one");
        static_assert(!use_sparse || KV_indirection, "use_sparse requires KV_indirection");
        const T_blk * const KV   = (const T_blk *) KV_w;
        char        * const tile = (char *) tile_KV;
        float       * const sd   = (float *) (tile + I*L::row);
        const int nblk = (2*D2) / 32;          // blocks of this slice
        const int blk0 = (2*col0) / 32;        // its first block in the row (col0 in half2, a multiple of 16)
        const int tid  = threadIdx.y*warp_size + threadIdx.x;
        for (int u = tid; u < I*nblk; u += nwarps*warp_size) {
            const int i = u / nblk;
            const int b = u % nblk;
            int64_t i_KV = 0;
            bool    zero = false;
            if constexpr (use_sparse) {
                const int32_t index = i < i_sup ? indices[k_VKQ_0 + i] : -1;
                zero = index < 0;
                i_KV = zero ? 0 : index;
            } else if (!oob_check || i < i_sup) {
                if constexpr (KV_indirection) {
                    i_KV = indices ? max(indices[k_VKQ_0 + i], 0) : k_VKQ_0 + i;
                } else {
                    i_KV = k_VKQ_0 + i;
                }
            } else {
                zero = true;
            }
            __align__(16) int q[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            float d = 0.0f;
            if constexpr (f8) {   // 32 raw e4m3 bytes (strides in bytes), no scale
                if (!zero) {
                    ggml_cuda_memcpy_1<16>(q,     (const char *) (KV + i_KV*stride_KV) + (blk0 + b)*32);
                    ggml_cuda_memcpy_1<16>(q + 4, (const char *) (KV + i_KV*stride_KV) + (blk0 + b)*32 + 16);
                }
            } else if (!zero) {
                // a tbq3_0 block holds QK_TBQ3_0 values: its scale goes to each of its 32-value units, the unit picks its part of the indices
                constexpr int upb = std::is_same_v<T_blk, block_tbq3_0> ? QK_TBQ3_0/32 : 1;
                const int     ub  = blk0 + b;
                const T_blk & blk = KV[i_KV*stride_KV + ub/upb];
                d = __half2float(blk.d);
                if constexpr (std::is_same_v<T_blk, block_q8_0>) {
                    ggml_cuda_memcpy_1<16, 2>(q,     blk.qs);
                    ggml_cuda_memcpy_1<16, 2>(q + 4, blk.qs + 16);
                } else if constexpr (std::is_same_v<T_blk, block_tbq3_0>) {   // the codebook's int8 levels, the scale times their unit
                    const int8_t l8[8] = TBQ3_LEVELS_I8;
                    const int8_t l4[8] = TBQ3_LEVELS_I4;
                    int8_t * qb = (int8_t *) q;
#pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        qb[j] = (i4 ? l4 : l8)[tbq3_index(blk.qs, blk.qh, (ub % upb)*32 + j)];
                    }
                    d *= i4 ? TBQ3_I4_UNIT : TBQ3_I8_UNIT;
                    if constexpr (s4) {   // pack as q4_0 does: byte j = level j (low nibble), level j + 16 (high)
#pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            qb[j] = (qb[j] & 0x0F) | ((qb[j + 16] & 0x0F) << 4);
                        }
                    }
                } else if constexpr (s4) {   // q4_0 as s4: u ^ 8 == u - 8 in 4-bit two's complement, the q4_0 nibble order kept
                    ggml_cuda_memcpy_1<16, 2>(q, blk.qs);
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        q[t] ^= 0x88888888;
                    }
                } else {   // q4_0: byte j holds value j (low nibble) and j + 16 (high), both minus 8
                    int p[4];
                    ggml_cuda_memcpy_1<16, 2>(p, blk.qs);
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        q[t]     = __vsub4( p[t]       & 0x0F0F0F0F, 0x08080808);
                        q[t + 4] = __vsub4((p[t] >> 4) & 0x0F0F0F0F, 0x08080808);
                    }
                }
            }
            if constexpr (s4) {
                ggml_cuda_memcpy_1<16>(tile + i*L::row + b*16, q);
            } else {
                ggml_cuda_memcpy_1<16>(tile + i*L::row + b*32,      q);
                ggml_cuda_memcpy_1<16>(tile + i*L::row + b*32 + 16, q + 4);
            }
            if constexpr (!f8) {
                sd[i*L::nblk + b] = d;
            }
        }
    }
};
