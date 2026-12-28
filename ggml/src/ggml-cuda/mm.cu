#include "common-arch.cuh"
#include "common-context.cuh"
#include "mm.cuh"
#include "convert.cuh"
#include "fp8.cuh"
#include "fusion.cuh"
#include "fwht.cuh"
#include "getrows.cuh"
#include "mmq-few.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "mmid.cuh"
#include "fusion-fork.cuh"   // fork: ggml_cuda_mul_mat_id_begin, the expert-use observer hooks
#include "mm-fork.cuh"
#include "../ggml-kernel-counts-fork.h"
#include "ggml-op-slots-fork.h"
#include "mm-small-k.cuh"

#include <atomic>
#include <map>
#include <mutex>
#include <vector>
#include <cctype>
#include <cstring>

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F32;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const ggml_type ggml_type_val = GGML_TYPE_BF16;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F16;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

template<ggml_type compute_type>
static void ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    // F32 chunks can have padding between rows to preserve the original destination stride.
    GGML_ASSERT(ggml_is_contiguous(dst) ||
        (compute_type == GGML_TYPE_F32 && ggml_is_contiguous_1(dst)));

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ldc = nb1 / sizeof(float);
    const int64_t ne_dst = ggml_nelements(dst);
    cudaStream_t main_stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    float * dst_ddf = (float *) dst->data;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        src0_alloc.alloc(ggml_nelements(src0));

        if (ggml_is_contiguously_allocated(src0)) {
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else {
            const auto convert_func = traits::convert_nc(src0->type);
            if (convert_func != nullptr) {
                convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            } else {
                // fork: block types convert contiguous data only: matrix by matrix, or row by row if the rows have gaps (a card before Pascal, which has no MMQ)
                const auto convert_rows = traits::convert(src0->type);
                GGML_ASSERT(convert_rows != nullptr);
                const bool    rows_contiguous = nb01 == ggml_row_size(src0->type, ne00);
                const int64_t rows_per_call   = rows_contiguous ? ne01 : 1;
                for (int64_t i03 = 0; i03 < ne03; i03++) {
                    for (int64_t i02 = 0; i02 < ne02; i02++) {
                        for (int64_t i01 = 0; i01 < ne01; i01 += rows_per_call) {
                            convert_rows((const char *) src0->data + i03*nb03 + i02*nb02 + i01*nb01,
                                src0_alloc.get() + ((i03*ne02 + i02)*ne01 + i01)*ne00, ne00*rows_per_call, main_stream);
                        }
                    }
                }
            }
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        }
        src0_ptr = src0_alloc.get();
    }

    if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        src1_alloc.alloc(ggml_nelements(src1));

        if (ggml_is_contiguously_allocated(src1)) {
            const auto convert_func = traits::convert(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ggml_nelements(src1), main_stream);
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_alloc.get();
    }

    ggml_cuda_pool_alloc<cuda_t> dst_temp(ctx.pool());
    char * dst_ptr;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    bool prefer_f32_output = false;
    if (compute_type == GGML_TYPE_F16) {
        prefer_f32_output = cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    } else if (compute_type == GGML_TYPE_BF16) {
        prefer_f32_output = !GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_RDNA4_M(cc) && !GGML_CUDA_CC_IS_CDNA(cc);
    }

    if (prefer_f32_output) {
        dst_ptr = (char *) dst_ddf;
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    } else {
        if constexpr (compute_type == GGML_TYPE_F32) {
            dst_ptr = (char *) dst_ddf;  // Direct F32 output
        } else {
            dst_ptr = (char *) dst_temp.alloc(ne_dst);
            nbd2 /= sizeof(float) / sizeof(cuda_t);
            nbd3 /= sizeof(float) / sizeof(cuda_t);
        }
    }

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ldc));
    } else if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ldc,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ldc, ne1*ldc, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        const size_t nb02_eff = s02 * sizeof(cuda_t);
        const size_t nb03_eff = s03 * sizeof(cuda_t);
        const size_t nb12_eff = s12 * sizeof(cuda_t);
        const size_t nb13_eff = s13 * sizeof(cuda_t);

        // cublasGemmBatchedEx receives device pointer arrays and cannot inspect per-batch alignment on the host;
        // on architectures with 16-byte-aligned kernels (e.g. Blackwell TMA), unaligned batch pointers silently corrupt results.
        const bool batched_ptrs_aligned =
            ((uintptr_t) src0_ptr % 16 == 0) && (ne02 == 1 || nb02_eff % 16 == 0) && (ne03 == 1 || nb03_eff % 16 == 0) &&
            ((uintptr_t) src1_ptr % 16 == 0) && (ne12 == 1 || nb12_eff % 16 == 0) && (ne13 == 1 || nb13_eff % 16 == 0) &&
            ((uintptr_t)  dst_ptr % 16 == 0) && (ne12 == 1 || nbd2     % 16 == 0) && (ne13 == 1 || nbd3     % 16 == 0);

        if (batched_ptrs_aligned) {
            // use cublasGemmBatchedEx
            const int64_t ne23 = ne12*ne13;

            ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
            ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

            const int threads_x = 16;
            const int threads_y = 16;
            const dim3 block_dims(threads_x, threads_y);

            const dim3 grid_dims(
                (ne13 + threads_x - 1) / threads_x,
                (ne12 + threads_y - 1) / threads_y
            );
            k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                    src0_ptr, src1_ptr, dst_ptr,
                    ptrs_src.get(), ptrs_dst.get(),
                    ne12, ne13,
                    ne23,
                    nb02_eff, nb03_eff,
                    nb12_eff, nb13_eff,
                    nbd2, nbd3,
                    r2, r3);

            CUDA_CHECK(cudaGetLastError());

            CUBLAS_CHECK(
            cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                           (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                    beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ldc,
                    ne23,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        } else {
            for (int64_t i13 = 0; i13 < ne13; ++i13) {
                const int64_t i03 = i13 / r3;
                for (int64_t i12 = 0; i12 < ne12; ++i12) {
                    const int64_t i02 = i12 / r2;
                    const char * a_i = (const char *) src0_ptr + i02*nb02_eff + i03*nb03_eff;
                    const char * b_i = (const char *) src1_ptr + i12*nb12_eff + i13*nb13_eff;
                          char * c_i = (      char *)  dst_ptr + i12*nbd2     + i13*nbd3;
                    if (compute_type == GGML_TYPE_F32) {
                        CUBLAS_CHECK(
                            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                                    ne01, ne11, ne10,
                                    (const float *) alpha, (const float *) a_i, s01,
                                                           (const float *) b_i, s11,
                                    (const float *) beta,  (float       *) c_i, ldc));
                    } else {
                        CUBLAS_CHECK(
                            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                                    ne01, ne11, ne10,
                                    alpha, a_i, cu_data_type_a, s01,
                                           b_i, cu_data_type_b, s11,
                                    beta,  c_i, cu_data_type,   ldc,
                                    cu_compute_type,
                                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                    }
                }
            }
        }
    }

    // Convert output back to F32 if needed
    if (cu_data_type != CUDA_R_32F) {
        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(traits::ggml_type_val);
        to_fp32_cuda(dst_temp.get(), dst_ddf, ne_dst, main_stream);
    }
}

static constexpr size_t ggml_cuda_cublas_max_src0_convert = 512ull * 1024 * 1024;   // fork: shared with its scratch mirror (ggml_cuda_cublas_scratch_fork)

// fork: the type a cuBLAS matmul computes in; its scratch mirror (ggml_cuda_cublas_scratch_fork) asks the same function (a copy of these rules missed that FP8 weights are converted)
static ggml_type ggml_cuda_cublas_compute_type_fork(const int device, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[device].cc;
    const ggml_prec prec = ggml_prec_get_acc(dst);
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type) || ggml_needs_scale(compute_type)) {
        compute_type = fast_fp16_hardware_available(cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
        if (ggml_cuda_info().devices[device].prefer_fp32_acc) {
            compute_type = GGML_TYPE_BF16;
        }
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) {
        compute_type = GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_BF16 && !fast_bf16_hardware_available(cc)) {
        if (GGML_CUDA_CC_IS_AMD(cc) && src1->ne[1] > 32) {
            compute_type = GGML_TYPE_F32;
        }
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && src1->ne[1] > (cc >= GGML_CUDA_CC_VOLTA ? 8 : 128)) {
            compute_type = GGML_TYPE_F32;
        }
    }
    // F16 is the only compute type that can not satisfy a request for BF16
    if (prec == GGML_PREC_BF16 && compute_type == GGML_TYPE_F16) {
        compute_type = fast_bf16_hardware_available(cc) ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    } else if (prec == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr) {
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            compute_type = GGML_TYPE_F32;
        } else if (env_cpp == "f16" || env_cpp == "fp16") {
            compute_type = GGML_TYPE_F16;
        } else if (env_cpp == "bf16") {
            compute_type = GGML_TYPE_BF16;
        } else if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
    }
    return compute_type;
}

static void ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const ggml_type compute_type = ggml_cuda_cublas_compute_type_fork(ctx.device, src0, src1, dst);

    constexpr size_t max_src0_convert_size = ggml_cuda_cublas_max_src0_convert;
    const size_t src0_f32_size = ggml_nelements(src0) * sizeof(float);

    if (compute_type == GGML_TYPE_F32 &&
            (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
            src0_f32_size > max_src0_convert_size) {
        const size_t f32_row_size = src0_f32_size / src0->ne[1];
        const int64_t rows_per_chunk = std::max<int64_t>(1, (int64_t) (max_src0_convert_size / f32_row_size));

        if (rows_per_chunk < src0->ne[1]) {
            ggml_tensor src0_chunk = *src0;
            ggml_tensor dst_chunk = *dst;

            for (int64_t i01 = 0; i01 < src0->ne[1]; i01 += rows_per_chunk) {
                src0_chunk.ne[1] = std::min(rows_per_chunk, src0->ne[1] - i01);
                src0_chunk.data = (char *) src0->data + i01*src0->nb[1];

                dst_chunk.ne[0] = src0_chunk.ne[1];
                dst_chunk.data = (char *) dst->data + i01*dst->nb[0];

                ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, &src0_chunk, src1, &dst_chunk);
            }
            return;
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}











// a plain 2D float matmul the vector kernel can take column chunk by column chunk (the GPU without BLAS kernels)
bool ggml_cuda_mul_mat_vec_f_chunked_ok(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc, int warp_size) {
    return !ggml_is_quantized(src0->type) && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32
        && src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1
        && ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, 1, /*mul_mat_id =*/ false);
}

// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue or cuBLASLt fp8 fold),
// so the caller can skip the separate ggml_cuda_op_mul_mat_scale pass
// fork: which kernel a MUL_MAT / MUL_MAT_ID ran. Counted per weight type and path (ggml_backend_kernel_counts_fork: the decode window's kernel line),
// and the first use of a path for a type, a row class (up to 1024, up to 8192, more) and a column class (1 .. 8, up to 16, 64, 256, more) is logged
// once with the few-row minimum in force, so a model run shows which kernel served which shape and where the paths cross.
enum { GGML_CUDA_KP_MMVF, GGML_CUDA_KP_MMF, GGML_CUDA_KP_MMVQ, GGML_CUDA_KP_FEW, GGML_CUDA_KP_MMQ, GGML_CUDA_KP_WIDE, GGML_CUDA_KP_OTHER, GGML_CUDA_KP_N };
static const char * const g_cuda_kp_names[2 * GGML_CUDA_KP_N] = {
    "MMVF", "MMF", "MMVQ", "few-row MMQ", "MMQ", "half precision", "cuBLAS or other",
    "MMVF (ids)", "MMF (ids)", "MMVQ (ids)", "few-row MMQ (ids)", "MMQ (ids)", "half precision (ids)", "other (ids)",
};
static std::atomic<uint64_t> g_cuda_kp_calls[GGML_TYPE_COUNT][2 * GGML_CUDA_KP_N];
static std::atomic<uint64_t> g_cuda_kp_seen[GGML_TYPE_COUNT][2 * GGML_CUDA_KP_N];   // bit: row class * 12 + column class
static void ggml_cuda_kernel_note(const int op, const ggml_tensor * src0, const int64_t n, const int path, const int cc) {
    const int p = op * GGML_CUDA_KP_N + path;
    g_cuda_kp_calls[src0->type][p].fetch_add(1, std::memory_order_relaxed);
    const int nc = n <= 1 ? 0 : n <= 8 ? (int) n - 1 : n <= 16 ? 8 : n <= 64 ? 9 : n <= 256 ? 10 : 11;
    const int rc = src0->ne[1] <= 1024 ? 0 : src0->ne[1] <= 8192 ? 1 : 2;
    const uint64_t bit = 1ull << (rc * 12 + nc);
    if (g_cuda_kp_seen[src0->type][p].load(std::memory_order_relaxed) & bit) { return; }
    if (g_cuda_kp_seen[src0->type][p].fetch_or(bit) & bit) { return; }
    bool wmma = false;
    const int few_min = ggml_is_quantized(src0->type) || src0->type == GGML_TYPE_F8_E4M3 ? ggml_cuda_mmq_few_min_ncols_fork(src0, op == 1, cc, &wmma) : 0;
    char few[96];
    if (few_min > 0) { snprintf(few, sizeof(few), "few-row MMQ%s is on from %d columns for this type, row length and GPU", wmma ? " (WMMA)" : "", few_min); }
    else             { snprintf(few, sizeof(few), "few-row MMQ is off for this type, row length and GPU"); }
    GGML_LOG_WARN("%s: kernel choice: %s %s, %lld rows of %lld, %lld column%s: %s (%s)\n", __func__, op ? "MUL_MAT_ID" : "MUL_MAT", ggml_type_name(src0->type),
            (long long) src0->ne[1], (long long) src0->ne[0], (long long) n, n == 1 ? "" : "s", g_cuda_kp_names[p], few);
}
size_t ggml_backend_cuda_kernel_counts_fork(char * buf, size_t len, int slot) {
    static std::mutex mtx;
    static uint64_t base[2][GGML_TYPE_COUNT * 2 * GGML_CUDA_KP_N];
    uint64_t cur[GGML_TYPE_COUNT * 2 * GGML_CUDA_KP_N];
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) { for (int p = 0; p < 2 * GGML_CUDA_KP_N; ++p) { cur[t * 2 * GGML_CUDA_KP_N + p] = g_cuda_kp_calls[t][p].load(std::memory_order_relaxed); } }
    std::lock_guard<std::mutex> lk(mtx);
    return ggml_kernel_counts_text(cur, base[slot != 0], 2 * GGML_CUDA_KP_N, g_cuda_kp_names, buf, len);
}

static bool ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS

    if (ggml_cuda_op_mul_mat_use_fwht(dst) && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return false;
    }

    // mmvq and mmq can fold the weight scale (src[2]) into their epilogue for NVFP4 per-tensor scales, few-row mmq for F8_E4M3
    const bool scale_fold = ggml_get_src_scale(dst, 0) != NULL &&
        (src0->type == GGML_TYPE_NVFP4 || src0->type == GGML_TYPE_F8_E4M3) && ggml_nelements(ggml_get_src_scale(dst, 0)) == 1;
    ggml_cuda_mm_fusion_args_host fusion = {};
    if (scale_fold) {
        fusion.x_scale   = ggml_get_src_scale(dst, 0);
        fusion.prec_src1 = ggml_prec_get_src(dst, 1);
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    // MMVQ, MMQ and MMVF (BF16 and FP8 weights) also read a BF16 src1, MMF only an F32 src1
    if (bad_padding_clear || (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || dst->type != GGML_TYPE_F32) {
        ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
        return false;
    }

    // tiny inner dimension (e.g. NemoChonk's 3-stream hyper-connection mixing): BLAS GEMV/GEMM handle K <= 8 badly
    if (ggml_cuda_should_use_mm_small_k(src0, src1, dst)) {
        ggml_cuda_mul_mat_small_k(ctx, src0, src1, dst);
        return false;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    // from a per-type number of src1 columns up to 24, few-row MMQ is faster than MMVF (F8_E4M3), MMVQ and MMQ
    const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, nullptr, dst, cc);

    if (!use_mmq_few && ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, ne11, /*mul_mat_id =*/ false, ne12*ne13)) {
        // The custom vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        ggml_cuda_kernel_note(0, src0, ne11, GGML_CUDA_KP_MMVF, cc);
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return false;
    }
    // A transposed vector can still use MMVF (i.e. ne01 == 1)
    if (ne01 == 1 && ne11 > MMVF_MAX_BATCH_SIZE && ne2 == 1 && ne3 == 1
            && src0->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_should_use_mmvf(src1, src0->type, cc, warp_size, /*ne11 =*/ 1, /*mul_mat_id =*/ false)) {
        ggml_tensor dst_vec = *dst;
        dst_vec.ne[0] = ne11;
        dst_vec.ne[1] = 1;
        dst_vec.nb[1] = dst_vec.nb[0]*ne11;
        dst_vec.nb[2] = dst_vec.nb[1];
        dst_vec.nb[3] = dst_vec.nb[1];
        ggml_cuda_mul_mat_vec_f(ctx, src1, src0, nullptr, &dst_vec);
        return false;
    }
    if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        ggml_cuda_kernel_note(0, src0, ne11, GGML_CUDA_KP_MMF, cc);
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return false;
    }
    if (!use_mmq_few && ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {
        const bool fold = scale_fold && ggml_cuda_should_fuse_mul_mat_vec_q(dst);
        ggml_cuda_kernel_note(0, src0, ne11, GGML_CUDA_KP_MMVQ, cc);
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst, fold ? &fusion : nullptr);
        return fold;
    }
    if (use_mmq_few) {
        ggml_cuda_kernel_note(0, src0, ne11, GGML_CUDA_KP_FEW, cc);
        ggml_cuda_mul_mat_q_few(ctx, src0, src1, nullptr, dst, scale_fold ? &fusion : nullptr);
        return scale_fold;
    }
    if (ggml_cuda_use_mm_wide_fork(src0, src1, dst, cc)) {
        ggml_cuda_kernel_note(0, src0, ne11, GGML_CUDA_KP_WIDE, cc);
        ggml_cuda_mul_mat_wide_fork(ctx, src0, src1, dst);
        return false;
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        ggml_cuda_kernel_note(0, src0, ne11, GGML_CUDA_KP_MMQ, cc);
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst, scale_fold ? &fusion : nullptr);
        return scale_fold;
    }
    ggml_cuda_kernel_note(0, src0, ne11, GGML_CUDA_KP_OTHER, cc);
    if (src0->type == GGML_TYPE_F8_E4M3 && ggml_prec_get_acc(dst) != GGML_PREC_F32) {
        const ggml_tensor * w_scale      = ggml_get_src_scale(dst, 0);
        const ggml_tensor * weight_scale = w_scale && ggml_nelements(w_scale) == 1 ? w_scale : nullptr;
        if (ggml_cuda_mul_mat_fp8(ctx, src0, src1, dst, weight_scale)) {
            return weight_scale != nullptr;
        }
    }
    if (!ggml_cuda_info().devices[ctx.device].blas_ok && ggml_cuda_mul_mat_vec_f_chunked_ok(src0, src1, dst, cc, warp_size)) {
        // no rocBLAS kernels for this GPU (gfx1103): the vector kernel over 8 columns at a time. The small float weights (Qwen3.6 ssm_alpha/beta, the
        // MoE router) stay on the GPU: rejecting them sent them to CPU memory and split every decode step 141 times (8 t/s against Vulkan's 18)
        for (int64_t c = 0; c < ne11; c += MMVF_MAX_BATCH_SIZE) {
            ggml_tensor s1 = *src1, d = *dst;
            s1.ne[1] = d.ne[1] = std::min<int64_t>(MMVF_MAX_BATCH_SIZE, ne11 - c);
            s1.data = (char *) src1->data + c*src1->nb[1];
            d.data  = (char *) dst->data  + c*dst->nb[1];
            ggml_cuda_mul_mat_vec_f(ctx, src0, &s1, nullptr, &d);
        }
        return false;   // no scale folded: the scale pass runs after (ggml_cuda_compute_forward)
    }
    ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
    return false;
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization
// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || dst->type != GGML_TYPE_F32) {
        return true;
    }

    if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        if (ggml_is_quantized(src0->type)) {
            if (dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc)) {
                return false;
            }
        } else if (ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, dst->ne[2], /*mul_mat_id =*/ true)) {
            return false;
        }
    }

    if (ggml_cuda_should_use_mmq_few(src0, src1, dst->src[2], dst, cc)) {
        return false;
    }

    if (ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2])) {
        return false;
    }

    if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
        return false;
    }

    return true;
}


// fork: what a MUL_MAT_ID does before its kernel, fused or not. Fused without this (upstream #30489's GLU into MMQ, ggml_cuda_try_fuse), the rows of the experts the
// prompt mix's home card skips kept what the lent memory held and went into the experts' sum: '!!!!' or a wrong answer from the mix's first pass on (2026-11-02).
void ggml_cuda_mul_mat_id_begin(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const bool zero) {
    if (g_obs_on.load(std::memory_order_relaxed) || g_obs_prompt_on.load(std::memory_order_relaxed)) {
        ggml_cuda_obs_count(ctx, dst, dst->src[2]);
    }
    if (zero && ggml_fork_mmid_neg_ids(dst) != 0) {
        // ids may be -1 (skipped experts, 2-GPU prefill): the kernels leave those rows unwritten
        CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), ctx.stream()));
    }
}

// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue fold)
static bool ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_mul_mat_id_begin(ctx, dst);
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    // mmvq and mmq can fold the per-expert weight scale (src[3]) into their epilogue for NVFP4
    const bool scale_fold = ggml_get_src_scale(dst, 0) != NULL &&
        src0->type == GGML_TYPE_NVFP4 && ggml_nelements(ggml_get_src_scale(dst, 0)) == src0->ne[2] &&
        ggml_is_contiguous(ggml_get_src_scale(dst, 0));
    ggml_cuda_mm_fusion_args_host fusion = {};
    if (scale_fold) {
        fusion.x_scale   = ggml_get_src_scale(dst, 0);
        fusion.prec_src1 = ggml_prec_get_src(dst, 1);
    }

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    if ((src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32) {
        // up to 24 tokens few-row MMQ is faster than MMQ, on DGX Spark also faster than MMVQ
        const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, ids, dst, cc);

        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
        if (!use_mmq_few && ne2 <= MMVQ_MAX_BATCH_SIZE) {
            if (ggml_is_quantized(src0->type)) {
                const int mmvq_mmid_max = get_mmvq_mmid_max_batch(src0->type, cc);
                if (ne2 <= mmvq_mmid_max) {
                    const bool fold = scale_fold && ggml_cuda_should_fuse_mul_mat_vec_q(dst);
                    ggml_cuda_kernel_note(1, src0, ne2, GGML_CUDA_KP_MMVQ, cc);
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst, fold ? &fusion : nullptr);
                    return fold;
                }
            } else if (ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, ne2, /*mul_mat_id =*/ true)) {
                ggml_cuda_kernel_note(1, src0, ne2, GGML_CUDA_KP_MMVF, cc);
                ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                return false;
            }
        }

        if (use_mmq_few) {
            ggml_cuda_kernel_note(1, src0, ne2, GGML_CUDA_KP_FEW, cc);
            ggml_cuda_mul_mat_q_few(ctx, src0, src1, ids, dst);
            return false;
        }

        if (ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02)) {
            ggml_cuda_kernel_note(1, src0, ne2, GGML_CUDA_KP_MMQ, cc);
            // fork: GGML_FORK_MMID_SRC_TABLE the expert ids, GGML_FORK_MMID_SRC_AUX the table id -> block of an expert cache (graph: the cache chain); ids (src[2]) are the blocks, for the kernels that read them directly
            ggml_cuda_mul_mat_q(ctx, src0, src1, dst->src[GGML_FORK_MMID_SRC_AUX] ? dst->src[GGML_FORK_MMID_SRC_TABLE] : ids, dst, scale_fold ? &fusion : nullptr, dst->src[GGML_FORK_MMID_SRC_AUX]);
            return scale_fold;
        }

        if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
            ggml_cuda_kernel_note(1, src0, ne2, GGML_CUDA_KP_MMF, cc);
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return false;
        }
    }
    ggml_cuda_kernel_note(1, src0, ne2, GGML_CUDA_KP_OTHER, cc);

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) || ggml_needs_scale(src0->type) ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> ids_to_sorted_host;
    ids_to_sorted_host.reserve(2*ne_get_rows);
    std::vector<int32_t> ids_from_sorted_host(ne_get_rows, -1);

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);

    // fork: an expert cache's table (see above): the expert ids and their blocks; a host loop over the blocks of a pool costs blocks x tokens per matmul
    const ggml_tensor * ids_sort = dst->src[GGML_FORK_MMID_SRC_AUX] ? dst->src[GGML_FORK_MMID_SRC_TABLE] : ids;
    const int64_t n_sort = dst->src[GGML_FORK_MMID_SRC_AUX] ? dst->src[GGML_FORK_MMID_SRC_AUX]->ne[1] : ne02;
    std::vector<int32_t> expert_block;
    if (dst->src[GGML_FORK_MMID_SRC_AUX]) {
        expert_block.resize(n_sort);
        CUDA_CHECK(cudaMemcpyAsync(expert_block.data(), dst->src[GGML_FORK_MMID_SRC_AUX]->data, n_sort*sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    }

    std::vector<int32_t> tokens_per_expert(n_sort);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    // one more row than slots, the zero row of the skipped slots (id -1)
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), (ne2*n_expert_used + 1)*ne0*ts_dst_sorted);

    std::vector<char> ids_host(ggml_nbytes(ids_sort));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids_sort->data, ggml_nbytes(ids_sort), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int64_t i02 = 0; i02 < n_sort; ++i02) { // expert matrices
        if (!expert_block.empty() && expert_block[i02] < 0) {
            continue;   // not on the card: its rows stay zero
        }
        for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
            for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids_sort->nb[1] + iex*ids_sort->nb[0]);
                assert(expert_to_use >= -1 && expert_to_use < n_sort);
                if (expert_to_use == i02) {
                    ids_from_sorted_host[i12*n_expert_used + iex] = ids_to_sorted_host.size();
                    ids_to_sorted_host.push_back(i12*ne11 + iex % ne11);
                    tokens_per_expert[i02]++;
                    // TODO: removing the break here was done to make duplicate IDs work but this caused a ~10% performance regression, better solution needed.
                    // break;
                }
            }
        }
    }
    // the skipped slots have no sorted row, they take the zero row after the sorted rows
    const int64_t ne_sorted = ids_to_sorted_host.size();
    GGML_ASSERT(ne_sorted <= ne_get_rows);
    ids_to_sorted_host.resize(ne_get_rows);
    for (int32_t & id : ids_from_sorted_host) {
        if (id < 0) {
            id = ne_sorted;
        }
    }
    if (ne_sorted < ne_get_rows) {
        CUDA_CHECK(cudaMemsetAsync(dst_sorted.ptr + ne_sorted*ne0*ts_dst_sorted, 0, ne0*ts_dst_sorted, stream));
    }

    ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());

    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), 2*ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr + 0*ne_get_rows;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + 1*ne_get_rows;

    // only the slots that are not skipped have a sorted row
    if (ne_sorted > 0) {
        get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
            ne10, nb11, nb12, nb13,
            ne_sorted, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
            ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < n_sort; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + (expert_block.empty() ? i02 : expert_block[i02])*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        memcpy(dst_slice.op_params, dst->op_params, sizeof(dst_slice.op_params));
        ggml_fork_mm_slice_params(&dst_slice); // fork: the slice carries none of the fork's MUL_MAT_ID slots (a MUL_MAT slot of upstream must not read them)
        dst_slice.op     = GGML_OP_MUL_MAT; // ggml_prec_get_acc/ggml_prec_get_src check the op
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
    return false;
}

// epilogue for a scaled MUL_MAT/MUL_MAT_ID (weight scale in src[2] dense / src[3] id)
#define CUDA_MUL_MAT_SCALE_BLOCK_SIZE 256
static __global__ void mul_mat_scale_dense(float * dst, const float * scale,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int64_t sne0, int64_t sne1, int64_t sne2, int64_t sne3,
        size_t snb0, size_t snb1, size_t snb2, size_t snb3) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2*ne3) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = (i / (ne0*ne1)) % ne2;
    const int64_t i3 = i / (ne0*ne1*ne2);
    const size_t si = (i0 % sne0)*snb0 + (i1 % sne1)*snb1 + (i2 % sne2)*snb2 + (i3 % sne3)*snb3;
    dst[i] *= *(const float *) ((const char *) scale + si);
}

// strides are in bytes; channel_stride is zero for per-expert scalar scales
static __global__ void mul_mat_scale_id(float * dst, const float * scale, const int32_t * ids,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ids_s0, int64_t ids_s1,
        size_t channel_stride, size_t expert_stride) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = i / (ne0*ne1);
    const int64_t expert = ids[i1*ids_s0 + i2*ids_s1];
    if (expert < 0) {
        return;
    }
    dst[i] *= *(const float *) ((const char *) scale + i0*channel_stride + expert*expert_stride);
}

static void ggml_cuda_op_mul_mat_scale(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const bool is_id = dst->op == GGML_OP_MUL_MAT_ID;
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    GGML_ASSERT(scale != NULL && scale->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(dst));

    float       * dst_d   = (float       *) dst->data;
    const float * scale_d = (const float *) scale->data;
    cudaStream_t  stream  = ctx.stream();

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];

    // per-expert scale is indexed through ids (scalar [n_expert] or 2D per-channel [n_out, n_expert]);
    // per-tensor / dense scale is a plain broadcast, for MUL_MAT_ID it also goes through ids to leave the skipped slots (id -1) at zero
    const bool per_channel_expert = is_id && scale->ne[0] == ne0 && scale->ne[1] == dst->src[0]->ne[2];
    const bool per_expert = is_id && (ggml_nelements(scale) == dst->src[0]->ne[2] || per_channel_expert);

    if (is_id) {
        const ggml_tensor * ids = dst->src[2];
        const int64_t total  = ne0*ne1*ne2;
        const int64_t blocks = (total + CUDA_MUL_MAT_SCALE_BLOCK_SIZE - 1) / CUDA_MUL_MAT_SCALE_BLOCK_SIZE;
        mul_mat_scale_id<<<blocks, CUDA_MUL_MAT_SCALE_BLOCK_SIZE, 0, stream>>>(
            dst_d, scale_d, (const int32_t *) ids->data, ne0, ne1, ne2,
            ids->nb[0]/sizeof(int32_t), ids->nb[1]/sizeof(int32_t),
            per_channel_expert ? scale->nb[0] : 0, per_channel_expert ? scale->nb[1] : per_expert ? scale->nb[0] : 0);
    } else {
        const int64_t total  = ne0*ne1*ne2*ne3;
        const int64_t blocks = (total + CUDA_MUL_MAT_SCALE_BLOCK_SIZE - 1) / CUDA_MUL_MAT_SCALE_BLOCK_SIZE;
        mul_mat_scale_dense<<<blocks, CUDA_MUL_MAT_SCALE_BLOCK_SIZE, 0, stream>>>(
            dst_d, scale_d, ne0, ne1, ne2, ne3,
            scale->ne[0], scale->ne[1], scale->ne[2], scale->ne[3],
            scale->nb[0], scale->nb[1], scale->nb[2], scale->nb[3]);
    }
    CUDA_CHECK(cudaGetLastError());
}

// fork: the scratch the matmuls take, computed before they run. The expert-cache pool lends a graph its CUDA scratch before the graph runs (llama_moe_cache_alias_fork),
// per card, from the nodes that run on that card (a card that computes a share of the tokens is lent its share). Each function below mirrors one op: the same path
// tests in the same order, the same pool allocations in the same order, each starting at a multiple of 256 (ggml_cuda_pool_scratch), added to `top`. A size-0 request
// never reaches the region. MMQ's part lives next to its code (mmq.cu) and uses the helpers the op itself calls. tests/test-scratch-fork.cpp runs every op on every
// card and checks that the bytes it took equal these: whoever changes an op's allocations without its mirror fails there.
size_t ggml_cuda_mmq_scratch_fork(const int id, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, size_t top);

static inline void ggml_cuda_take_fork(size_t & top, size_t n) {
    if (n > 0) { top = GGML_PAD(top, 256) + n; }
}

// MMVQ's quantized activations (mmvq.cu): in a q8 reuse slot when reuse is on and they fit one (ggml_cuda_q8_reuse_fork: every stream has a lane,
// the slots sit in the graph's own take, counted once in ggml_backend_cuda_nodes_scratch_fork), else from the pool. The kernel's own test, so the
// mirror never counts bytes a slot holds (bug-log 50: +2304..+13824 per matvec lent to nothing)
static void ggml_cuda_mmvq_q8_take_fork(size_t & top, size_t q8_bytes) {
    if (ggml_cuda_q8_reuse_on() && q8_bytes <= Q8R_SLOT_BYTES) {
        return;
    }
    ggml_cuda_take_fork(top, q8_bytes);
}

// ggml_cuda_mul_mat_cublas_impl<compute_type>: the converted inputs, the output in the compute type, the batched pointer arrays
static size_t ggml_cuda_cublas_impl_scratch_fork(int device, ggml_type compute_type, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, size_t top) {
    const size_t ts = compute_type == GGML_TYPE_F32 ? sizeof(float) : sizeof(half);   // cuda_t: float, half or nv_bfloat16
    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);
    if (src0->type != compute_type) {
        ggml_cuda_take_fork(top, ggml_nelements(src0) * ts);
        if (!ggml_is_contiguously_allocated(src0)) { is_src0_cont_2 = true; }
    }
    if (src1->type != compute_type) {
        ggml_cuda_take_fork(top, ggml_nelements(src1) * ts);
        if (!ggml_is_contiguously_allocated(src1)) { is_src1_cont_2 = true; }
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    bool prefer_f32_output = false;
    if (compute_type == GGML_TYPE_F16) {
        prefer_f32_output = cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    } else if (compute_type == GGML_TYPE_BF16) {
        prefer_f32_output = !GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_RDNA4_M(cc) && !GGML_CUDA_CC_IS_CDNA(cc);
    }
    if (!prefer_f32_output && compute_type != GGML_TYPE_F32) {
        ggml_cuda_take_fork(top, ggml_nelements(dst) * ts);   // dst_temp
    }
    const int64_t ne12 = src1->ne[2], ne13 = src1->ne[3];
    const int64_t r2 = ne12/src0->ne[2], r3 = ne13/src0->ne[3];
    if (!(ne12 == 1 && ne13 == 1) && !(r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2)) {   // cublasGemmBatchedEx
        ggml_cuda_take_fork(top, 2*ne12*ne13 * sizeof(void *));   // ptrs_src
        ggml_cuda_take_fork(top,   ne12*ne13 * sizeof(void *));   // ptrs_dst
    }
    return top;
}

// ggml_cuda_mul_mat_cublas: the compute type, then the chunks (they run one after another and free their buffers: the first, largest one is the need)
static size_t ggml_cuda_cublas_scratch_fork(int device, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, size_t top) {
    const ggml_type compute_type = ggml_cuda_cublas_compute_type_fork(device, src0, src1, dst);
    const size_t src0_f32_size = ggml_nelements(src0) * sizeof(float);
    if (compute_type == GGML_TYPE_F32 && (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) && src0_f32_size > ggml_cuda_cublas_max_src0_convert) {
        const size_t  f32_row_size   = src0_f32_size / src0->ne[1];
        const int64_t rows_per_chunk = std::max<int64_t>(1, (int64_t) (ggml_cuda_cublas_max_src0_convert / f32_row_size));
        if (rows_per_chunk < src0->ne[1]) {
            ggml_tensor src0_chunk = *src0;
            ggml_tensor dst_chunk  = *dst;
            src0_chunk.ne[1] = rows_per_chunk;
            dst_chunk.ne[0]  = rows_per_chunk;
            return ggml_cuda_cublas_impl_scratch_fork(device, GGML_TYPE_F32, &src0_chunk, src1, &dst_chunk, top);
        }
    }
    return ggml_cuda_cublas_impl_scratch_fork(device, compute_type, src0, src1, dst, top);
}

// ggml_cuda_mul_mat (src0 x src1 -> dst): fwht, the vector and float kernels take nothing; MMVQ the activations as q8_1; MMQ (mmq.cu); else cuBLAS
size_t ggml_cuda_mm_scratch_fork(int device, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, size_t top) {
    if (ggml_cuda_op_mul_mat_use_fwht(dst)) {   // ggml_cuda_op_fwht accepts everything use_fwht does
        return top;
    }
    const bool bad_padding_clear = src0->buffer && ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;   // no buffer: a node the planner made up
    if (bad_padding_clear || (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || dst->type != GGML_TYPE_F32) {   // as ggml_cuda_mul_mat: MMVQ, MMQ and MMVF read a BF16 src1 too
        return ggml_cuda_cublas_scratch_fork(device, src0, src1, dst, top);
    }
    if (ggml_cuda_should_use_mm_small_k(src0, src1, dst)) {   // the small-K kernel takes nothing
        return top;
    }
    const int     cc        = ggml_cuda_info().devices[device].cc;
    const int     warp_size = ggml_cuda_info().devices[device].warp_size;
    const int64_t ne10 = src1->ne[0], ne11 = src1->ne[1], ne12 = src1->ne[2], ne13 = src1->ne[3];
    const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, nullptr, dst, cc);   // in ggml_cuda_mul_mat's order: few-row MMQ before MMVF and MMVQ
    if (!use_mmq_few && ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, ne11, /*mul_mat_id =*/ false, ne12*ne13)) {
        return top;
    }
    if (src0->ne[1] == 1 && ne11 > MMVF_MAX_BATCH_SIZE && dst->ne[2] == 1 && dst->ne[3] == 1
            && src0->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_should_use_mmvf(src1, src0->type, cc, warp_size, /*ne11 =*/ 1, /*mul_mat_id =*/ false)) {
        return top;
    }
    if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        return top;
    }
    if (!use_mmq_few && ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {
        ggml_cuda_mmvq_q8_take_fork(top, ne13*ne12 * ne11*GGML_PAD(ne10, MATRIX_ROW_PADDING) * sizeof(block_q8_1)/QK8_1);
        return top;
    }
    if (use_mmq_few) {
        return ggml_cuda_mmq_few_scratch_fork(src0, src1, nullptr, top);
    }
    if (ggml_cuda_use_mm_wide_fork(src0, src1, dst, cc)) {
        return ggml_cuda_mm_wide_scratch_fork(src0, src1, top);
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        return ggml_cuda_mmq_scratch_fork(device, src0, src1, nullptr, dst, top);
    }
    size_t need = ggml_cuda_cublas_scratch_fork(device, src0, src1, dst, top);
    if (src0->type == GGML_TYPE_F8_E4M3 && ggml_prec_get_acc(dst) != GGML_PREC_F32 && fp8_mma_hardware_available(cc)) {
        // ggml_cuda_mul_mat_fp8: src1 as FP8, its scale and maximum. The library may refuse the shape at run time, then cuBLAS runs after it freed these: the larger of the two
        size_t fp8 = top;
        ggml_cuda_take_fork(fp8, ggml_nelements(src1));
        ggml_cuda_take_fork(fp8, sizeof(float));
        ggml_cuda_take_fork(fp8, sizeof(float));
        need = std::max(need, fp8);
    }
    return need;
}

// The sorting path's per-expert matmul runs once per expert with that expert's tokens, so its need depends on the routing, which is not known before the graph
// runs: any expert may get 1..T tokens (a token uses an expert once). The need is the most over t = 1..T, and the dispatch picks its kernel by t, so it is not
// monotonic in t: kept as a running maximum per expert shape, from a 256-aligned start (the slices are made as ggml_cuda_mul_mat_id makes them).
static size_t ggml_cuda_mmid_sorted_inner_fork(int device, const ggml_tensor * dst, ggml_type type_src1_sorted, int64_t T) {
    const ggml_tensor * src0 = dst->src[0];
    ggml_tensor s0 = *src0;
    s0.ne[2]    = 1;
    s0.nb[3]    = s0.nb[2];
    s0.op       = GGML_OP_VIEW;
    s0.view_src = const_cast<ggml_tensor *>(src0);
    ggml_tensor s1;
    memset(&s1, 0, sizeof(s1));
    s1.buffer = dst->src[1]->buffer;
    s1.type   = type_src1_sorted;
    s1.ne[0]  = dst->src[1]->ne[0];
    s1.ne[2]  = s1.ne[3] = 1;
    s1.nb[0]  = ggml_type_size(type_src1_sorted);
    s1.nb[1]  = s1.ne[0] * s1.nb[0];
    ggml_tensor d;
    memset(&d, 0, sizeof(d));
    d.op = dst->op;   // the slices are copies of dst: ggml_prec_get_acc reads the precision by the op
    memcpy(d.op_params, dst->op_params, sizeof(d.op_params));
    d.buffer = dst->buffer;
    d.type   = GGML_TYPE_F32;
    d.ne[0]  = dst->ne[0];
    d.ne[2]  = d.ne[3] = 1;
    d.nb[0]  = sizeof(float);
    d.nb[1]  = d.ne[0] * d.nb[0];
    const bool bad_padding_clear = s0.buffer && ggml_backend_buffer_get_usage(s0.buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(&s0) != ggml_backend_buffer_get_alloc_size(s0.buffer, &s0);

    std::string key((const char *) &device, sizeof(device));   // everything the per-expert dispatch reads
    key.append((const char *) &s0.type, sizeof(s0.type));
    key.append((const char *) s0.ne, sizeof(s0.ne));
    key.append((const char *) s0.nb, sizeof(s0.nb));
    key.append((const char *) &type_src1_sorted, sizeof(type_src1_sorted));
    key.append((const char *) &bad_padding_clear, sizeof(bad_padding_clear));
    key.append((const char *) d.op_params, sizeof(d.op_params));
    static std::mutex mtx;
    static std::map<std::string, std::vector<size_t>> most;   // [t-1]: the most over 1..t tokens
    std::lock_guard<std::mutex> lock(mtx);
    std::vector<size_t> & m = most[key];
    while ((int64_t) m.size() < T) {
        const int64_t t = (int64_t) m.size() + 1;
        s1.ne[1] = t;
        s1.nb[2] = s1.nb[3] = t * s1.nb[1];
        d.ne[1]  = t;
        d.nb[2]  = d.nb[3] = t * d.nb[1];
        const size_t need = ggml_cuda_mm_scratch_fork(device, &s0, &s1, &d, 0);
        m.push_back(std::max(need, m.empty() ? (size_t) 0 : m.back()));
    }
    return T > 0 ? m[T - 1] : 0;
}

// ggml_cuda_mul_mat_id (the MUL_MAT_ID node dst): MMVQ, MMQ, MMF, else the sorting path
size_t ggml_cuda_mmid_scratch_fork(int device, const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    const ggml_type type      = src0->type;
    const int       cc        = ggml_cuda_info().devices[device].cc;
    const int       warp_size = ggml_cuda_info().devices[device].warp_size;
    const int64_t   ne10 = src1->ne[0], ne11 = src1->ne[1], ne12 = src1->ne[2], ne13 = src1->ne[3];
    const int64_t   n_used = ids->ne[0];
    const size_t    rows   = (size_t) (ne12 * n_used);   // (token, used expert) pairs
    size_t top = 0;
    const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, ids, dst, cc);   // in ggml_cuda_mul_mat_id's order: few-row MMQ before MMVQ
    if (!use_mmq_few && dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        if (ggml_is_quantized(type)) {
            if (dst->ne[2] <= get_mmvq_mmid_max_batch(type, cc)) {   // MMVQ: the activations as q8_1 (mmvq.cu)
                ggml_cuda_mmvq_q8_take_fork(top, ne13*ne12 * ne11*GGML_PAD(ne10, MATRIX_ROW_PADDING) * sizeof(block_q8_1)/QK8_1);
                return top;
            }
        } else if (GGML_CUDA_CC_IS_AMD(cc)) {   // MMVF: nothing
            return top;
        }
    }
    if (use_mmq_few) {
        return ggml_cuda_mmq_few_scratch_fork(src0, src1, ids, top);
    }
    if (ggml_cuda_should_use_mmq(type, cc, ne12, /*n_experts=*/src0->ne[2])) {
        return ggml_cuda_mmq_scratch_fork(device, src0, src1, ids, dst, top);
    }
    if (ggml_cuda_should_use_mmf(type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
        // mmf.cu: the compact id maps and the tile specs, one per seam plus one per block, at every token count (upstream dropped the > 16 tokens test:
        // 1-16 tokens took 528 + 16 x blocks bytes the mirror missed, bug-log 50); mmf reads ids directly, so src0's blocks even under a table
        ggml_cuda_take_fork(top, rows * sizeof(int32_t));
        ggml_cuda_take_fork(top, rows * sizeof(int32_t));
        ggml_cuda_take_fork(top, ((rows + 15) / 16 + (size_t) src0->ne[2]) * sizeof(ggml_cuda_mm_id_tile_spec));
        return top;
    }
    // the sorting path: the id maps, the activations sorted by expert, the outputs (f32); on top of them, one expert at a time, ggml_cuda_mul_mat
    const ggml_type type_src1_sorted = (type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) || ggml_is_quantized(type) || ggml_needs_scale(type) ? GGML_TYPE_F32 : type;
    ggml_cuda_take_fork(top, 2*rows * sizeof(int32_t));
    ggml_cuda_take_fork(top, rows * (size_t) ne10 * ggml_type_size(type_src1_sorted));
    ggml_cuda_take_fork(top, (size_t) ((dst->ne[2] * n_used + 1) * dst->ne[0]) * sizeof(float));   // + the zero row of the id -1 slots (upstream 14e9bd7cc)
    const size_t inner = ggml_cuda_mmid_sorted_inner_fork(device, dst, type_src1_sorted, ne12);
    return inner > 0 ? GGML_PAD(top, 256) + inner : top;
}


void ggml_cuda_op_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    // fork, diagnostics: GGML_CUDA_DENSE_REPEAT=N runs a prompt-sized (32+ token) dense matmul N times (same result, the output is rewritten) to give a small
    // compute-to-upload ratio of a big one (OLMoE standing in for GLM in scheduler tests); the attention in ggml-cuda.cu reads it too.
    // GGML_CUDA_MMID_REPEAT=N does the same for a prompt-sized expert matmul.
    static const int rep_dense = getenv("GGML_CUDA_DENSE_REPEAT") ? std::max(1, atoi(getenv("GGML_CUDA_DENSE_REPEAT"))) : 1;
    static const int rep_mmid  = getenv("GGML_CUDA_MMID_REPEAT")  ? std::max(1, atoi(getenv("GGML_CUDA_MMID_REPEAT")))  : 1;
    const bool id    = dst->op == GGML_OP_MUL_MAT_ID;
    const int  n_rep = (id ? dst->src[2]->ne[1] : dst->ne[1]) >= 32 ? (id ? rep_mmid : rep_dense) : 1;
    bool scale_folded = false;
    for (int r = 0; r < n_rep; ++r) {
        scale_folded = id ? ggml_cuda_mul_mat_id(ctx, dst) : ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
    }
    if (ggml_get_src_scale(dst, 0) != nullptr && !scale_folded) {
        ggml_cuda_op_mul_mat_scale(ctx, dst);
    }
}
