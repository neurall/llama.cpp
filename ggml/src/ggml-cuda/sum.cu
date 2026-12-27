#include "common-context.cuh"
#include "sum.cuh"
#include "sumrows.cuh"

#ifdef GGML_CUDA_USE_CUB
#include <cub/cub.cuh>
using namespace cub;
#endif  // GGML_CUDA_USE_CUB

#include <cstdint>

// fork: false on a card under Turing: its kernels come from CUDA 12 (13 cannot build them), whose CUB names its own kernels differently from the CUB in this
// host code: none of CUB's launches finds its kernel there, so the paths without CUB run
#ifdef GGML_CUDA_USE_CUB
bool ggml_cuda_cub_fork();   // ggml-cuda.cu
#else
static bool ggml_cuda_cub_fork() { return false; }
#endif  // GGML_CUDA_USE_CUB

void sum_f32_cuda(ggml_cuda_pool & pool, const float * x, float * dst, const int64_t ne, cudaStream_t stream) {
#ifdef GGML_CUDA_USE_CUB
    if (!ggml_cuda_cub_fork()) {
        sum_rows_f32_cuda(x, dst, ne, 1, stream);
        return;
    }
    size_t tmp_size = 0;
    CUDA_CHECK(DeviceReduce::Sum(nullptr,       tmp_size, x, dst, ne, stream));
    ggml_cuda_pool_alloc<uint8_t> tmp_alloc(pool, tmp_size);
    CUDA_CHECK(DeviceReduce::Sum(tmp_alloc.ptr, tmp_size, x, dst, ne, stream));
#else
    // Use (inefficient) sum_rows implementation as a fallback.
    // For AMD there is rocPRIM which could be used as a drop-in replacement via hipcub but this would require C++11 -> C++14.
    sum_rows_f32_cuda(x, dst, ne, 1, stream);
    GGML_UNUSED(pool);
#endif // GGML_CUDA_USE_CUB
}

void ggml_cuda_op_sum(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguously_allocated(src0));

    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;

    const int64_t ne = ggml_nelements(src0);

    ggml_cuda_pool & pool = ctx.pool();
    cudaStream_t stream = ctx.stream();

    sum_f32_cuda(pool, src0_d, dst_d, ne, stream);
}

// fork: the scratch the expert-cache pool lends a graph is computed per node before the graph runs (ggml_backend_cuda_nodes_scratch_fork, ggml-cuda.cu). This
// mirrors sum_f32_cuda: CUB's temporary storage for the whole tensor, from CUB's own size query with the same types. tests/test-scratch-fork.cpp checks it.
size_t ggml_cuda_sum_scratch_fork(const ggml_tensor * dst, size_t top) {
#ifdef GGML_CUDA_USE_CUB
    if (!ggml_cuda_cub_fork()) {
        return top;
    }
    size_t tmp_size = 0;
    const int64_t ne = ggml_nelements(dst->src[0]);
    CUDA_CHECK(DeviceReduce::Sum(nullptr, tmp_size, (const float *) nullptr, (float *) nullptr, ne, (cudaStream_t) nullptr));
    if (tmp_size > 0) {
        top = GGML_PAD(top, 256) + tmp_size;
    }
#else
    GGML_UNUSED(dst);
#endif // GGML_CUDA_USE_CUB
    return top;
}
