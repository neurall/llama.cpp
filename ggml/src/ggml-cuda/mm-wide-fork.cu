// fork: one dense product of many tokens in half precision, sums included.
//
// GeForce cards add FP16 products in FP16 at twice the rate of FP32 sums (RTX 3090, 5120 x 5120: 142 against 72 TFLOP/s; our kernel for activations of 8 bits reaches 76 to 95 by weight type), and
// activations in FP16 keep more than blocks of 8 bits do.
//
// Two things keep the sums right. A sum in FP16 ends at 65504, so each token goes in with its largest number brought to [0.5, 1) by a power of two: no sum is larger than the sum of |w| over a row of the
// weights then, and the output takes the power back when it becomes FP32. And every addition rounds: the error grows with the root of a sum's length, by how much depends on the kernel cuBLAS takes for
// the shape and the card. So long rows are cut and the pieces added in FP32. A whole pass of a 14B video network (Q6_K, 14040 tokens) against the same pass with exact products: 8-bit kernel 1.15 %,
// sums of any length 1.45 %, of at most 5120 numbers 0.68 to 0.79 %, 2560 0.59 %, 1280 0.37 %. 5120 costs no time, 2560 5 % of a step. Each of the four passes of a clip is nearer to the exact one
// than with the 8-bit kernel (0.34 to 0.79 % against 0.99 to 1.39 %), and clips of five seeds end as near to the exact clip with either (35.7 dB on average).
//
// The weights become FP16 once, the tokens go through in parts, so the scratch does not grow with the pass.
//
// Taken where the graph allows sums in FP16 (ggml_prec_set_acc(., GGML_PREC_F16)) and only on the GPUs, weight types and pass sizes where it was measured faster than the 8-bit kernel.
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-float.cuh"
#include "convert.cuh"
#include "mm-fork.cuh"

static constexpr int WIDE_THREADS = 256;

// row blockIdx.x of n numbers as FP16, scaled. back[row]: what its outputs are multiplied by
static __global__ void k_rows_to_half(const char * __restrict__ src, const size_t nb, half2 * __restrict__ dst, float * __restrict__ back, const int n4) {
    __shared__ int top; // the largest |x|: as integers the bits of numbers without a sign have the order of the numbers
    if (threadIdx.x == 0) {
        top = 0;
    }
    __syncthreads();

    const float4 * x = (const float4 *) (src + blockIdx.x*nb);
    float m = 0.0f;
    for (int i = threadIdx.x; i < n4; i += WIDE_THREADS) {
        const float4 v = x[i];
        m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    atomicMax(&top, __float_as_int(m));
    __syncthreads();

    // 2^(exponent - 126) <= top < 2^(exponent - 125): the scale is 2^(126 - exponent), its own exponent field 253 - exponent
    const int   e     = max(253 - (top >> 23), 1);
    const float scale = __int_as_float(e << 23);
    if (threadIdx.x == 0) {
        back[blockIdx.x] = __int_as_float((254 - e) << 23);
    }
    half2 * y = dst + (size_t) blockIdx.x*2*n4;
    for (int i = threadIdx.x; i < n4; i += WIDE_THREADS) { // the second read of the row comes from the caches
        const float4 v = x[i];
        y[2*i + 0] = __float22half2_rn(make_float2(v.x*scale, v.y*scale));
        y[2*i + 1] = __float22half2_rn(make_float2(v.z*scale, v.w*scale));
    }
}

// row blockIdx.x of the outputs: its n_sums sums over a stretch of the inputs each, n_next numbers apart, added in FP32
static __global__ void k_rows_from_half(const half2 * __restrict__ src, const size_t n_next, const int n_sums, const float * __restrict__ back, char * __restrict__ dst, const size_t nb, const int n4) {
    const half2 * x     = src + (size_t) blockIdx.x*2*n4;
    float4      * y     = (float4 *) (dst + blockIdx.x*nb);
    const float   scale = back[blockIdx.x];
    for (int i = threadIdx.x; i < n4; i += WIDE_THREADS) {
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < n_sums; k++) {
            const float2 a = __half22float2(x[k*n_next/2 + 2*i + 0]);
            const float2 b = __half22float2(x[k*n_next/2 + 2*i + 1]);
            sum = make_float4(sum.x + a.x, sum.y + a.y, sum.z + b.x, sum.w + b.y);
        }
        y[i] = make_float4(sum.x*scale, sum.y*scale, sum.z*scale, sum.w*scale);
    }
}

// n in equal parts of at most `most`
static int64_t wide_part(const int64_t n, const int64_t most) {
    const int64_t k = (n + most - 1)/most;
    return std::min(n, GGML_PAD((n + k - 1)/k, 64));
}
static int64_t wide_tokens(const int64_t n) { return wide_part(n, 1024); } // more at once is no faster and takes more scratch
static int64_t wide_inputs(const int64_t n) { return wide_part(n, 5120); }

// tokens from which half precision was faster on GA102, by weight type (5120 x 5120, 5120 x 13824, 13824 x 5120): Q6_K 10 to 16 %, Q5_K 3 to 9 %, Q4_K 4 to 8 %. For Q3_K it is even, for Q8_0, Q4_0 and
// the IQ4 types the 8-bit kernel stays ahead by 2 to 18 %
static int64_t wide_least(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q6_K: return 1024;
        case GGML_TYPE_Q5_K: return 2048;
        case GGML_TYPE_Q4_K: return 4096;
        default:             return INT64_MAX;
    }
}

bool ggml_cuda_use_mm_wide_fork(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    if (ggml_prec_get_acc(dst) != GGML_PREC_F16 || cc != GGML_CUDA_CC_AMPERE_GA10X || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || src1->ne[1] < wide_least(src0->type)) {
        return false;
    }
    if (ggml_nrows(src0) != src0->ne[1] || ggml_nrows(src1) != src1->ne[1] || !ggml_is_contiguous(src0) || src0->ne[0] % 8 != 0 || src0->ne[1] % 8 != 0 || src1->nb[1] % sizeof(float4) != 0 ||
            dst->nb[1] % sizeof(float4) != 0) {
        return false;
    }
    // the weights in FP16 take no more room than what goes in and comes out
    return ggml_nelements(src0)*sizeof(half) <= ggml_nbytes(src1) + ggml_nbytes(dst);
}

size_t ggml_cuda_mm_wide_scratch_fork(const ggml_tensor * src0, const ggml_tensor * src1, size_t top) {
    const int64_t part = wide_tokens(src1->ne[1]), sum = wide_inputs(src0->ne[0]), n_sums = (src0->ne[0] + sum - 1)/sum;
    for (const size_t n : { ggml_nelements(src0)*sizeof(half), part*src0->ne[0]*sizeof(half), n_sums*part*src0->ne[1]*sizeof(half), part*sizeof(float) }) {
        top = GGML_PAD(top, 256) + n;
    }
    return top;
}

void ggml_cuda_mul_mat_wide_fork(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int64_t n_in = src0->ne[0], n_out = src0->ne[1], n = src1->ne[1], part = wide_tokens(n), sum = wide_inputs(n_in), n_sums = (n_in + sum - 1)/sum;
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<half>  w(ctx.pool(), n_in*n_out);
    ggml_cuda_pool_alloc<half>  x(ctx.pool(), part*n_in);
    ggml_cuda_pool_alloc<half>  y(ctx.pool(), n_sums*part*n_out);
    ggml_cuda_pool_alloc<float> back(ctx.pool(), part);

    ggml_get_to_fp16_cuda(src0->type)(src0->data, w.get(), n_in*n_out, stream);
    const half one = __float2half(1.0f), zero = __float2half(0.0f);
    for (int64_t i = 0; i < n; i += part) {
        const int64_t m = std::min(part, n - i);
        k_rows_to_half<<<m, WIDE_THREADS, 0, stream>>>((const char *) src1->data + i*src1->nb[1], src1->nb[1], (half2 *) x.get(), back.get(), n_in/4);
        for (int64_t k = 0; k < n_in; k += sum) {
            CUBLAS_CHECK(cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N, n_out, m, std::min(sum, n_in - k), &one, w.get() + k, CUDA_R_16F, n_in, x.get() + k, CUDA_R_16F, n_in, &zero,
                    y.get() + k/sum*part*n_out, CUDA_R_16F, n_out, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        k_rows_from_half<<<m, WIDE_THREADS, 0, stream>>>((const half2 *) y.get(), part*n_out, n_sums, back.get(), (char *) dst->data + i*dst->nb[1], dst->nb[1], n_out/4);
    }
    CUDA_CHECK(cudaGetLastError());
}
