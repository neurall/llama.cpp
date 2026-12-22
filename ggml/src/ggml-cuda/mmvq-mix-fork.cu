// fork: a shared expert whose weights have another type than the routed experts' (Qwen4: routed IQ4_XS, shared Q8_0) in the routed MoE matvec
// launch. The last grid row runs the shared type's body with the shared rows' own stride (contiguous: K / its block size), the others the routed
// type's, so the routed and the shared gate/up/GLU stay one launch. Both bodies read the same q8_1 activation (same K, ne11 == 1).
// Its own file: the headers the template instances include stay as they are (a change there recompiles every instance).
#include "mmvq-impl-fork.cuh"
#include "common-fastdiv.cuh"
#include "common-launch.cuh"

// c_grp: the one-token form that quantizes its own 32-row group for the down (fusion.q8_out)
template <ggml_type type, ggml_type type_sh, int c_rows_per_block, bool c_grp>
__launch_bounds__((c_grp ? QK8_1 / c_rows_per_block : get_mmvq_mmid_max_batch_for_device<type>())*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe_mix(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    if (blockIdx.y == gridDim.y - 1) {
        mul_mat_vec_q_moe_body<type_sh, c_rows_per_block, true, true, c_grp>(vx_ptr, vy_ptr, ids_ptr, fusion, dst_ptr, ncols_x, nchannels_y, nrows_x,
            ncols_x / ggml_cuda_type_traits<type_sh>::qk, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride);
    } else {
        mul_mat_vec_q_moe_body<type, c_rows_per_block, true, true, c_grp>(vx_ptr, vy_ptr, ids_ptr, fusion, dst_ptr, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride);
    }
}

template <ggml_type type>
static void mmvq_moe_mix_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        int64_t ncols_x, int64_t nrows_x, int64_t stride_row_x, int64_t stride_col_y, int64_t stride_col_dst,
        int64_t nchannels_y, int64_t nchannels_dst, int64_t stride_channel_x, int64_t stride_channel_y, int64_t stride_channel_dst,
        int64_t ncols_dst, int64_t ids_stride, cudaStream_t stream) {
    constexpr int rows_per_block = 2;   // as mul_mat_vec_q_moe_launch
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const bool grp = ncols_dst == 1 && fusion.q8_out != nullptr && nrows_x % QK8_1 == 0 && warp_size == QK8_1;
    const dim3 nums = grp ? dim3(nrows_x / QK8_1, nchannels_dst + 1) : dim3((nrows_x + rows_per_block - 1) / rows_per_block, nchannels_dst + 1);
    const dim3 dims = grp ? dim3(warp_size, QK8_1 / rows_per_block) : dim3(warp_size, ncols_dst);
    const ggml_cuda_kernel_launch_params params = ggml_cuda_kernel_launch_params(nums, dims, 0, stream);
    const uint3 nchannels_y_fd = init_fastdiv_values(nchannels_y);
    if (grp) {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe_mix<type, GGML_TYPE_Q8_0, rows_per_block, true>, params,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride);
    } else {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe_mix<type, GGML_TYPE_Q8_0, rows_per_block, false>, params,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride);
    }
}

// shortcut: a Q8_0 shared expert beside these routed types only (Qwen4 IQ4_XS and the K-quants); add a case when a model needs another pair
bool ggml_cuda_moe_mix_supported_fork(ggml_type routed, ggml_type shared) {
    if (shared != GGML_TYPE_Q8_0) {
        return false;
    }
    switch (routed) {
        case GGML_TYPE_IQ4_XS: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: return true;
        default: return false;
    }
}

void ggml_cuda_mmvq_moe_mix_fork(
        ggml_type type, const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        int64_t ncols_x, int64_t nrows_x, int64_t stride_row_x, int64_t stride_col_y, int64_t stride_col_dst,
        int64_t nchannels_y, int64_t nchannels_dst, int64_t stride_channel_x, int64_t stride_channel_y, int64_t stride_channel_dst,
        int64_t ncols_dst, int64_t ids_stride, cudaStream_t stream) {
#define MIX_CASE(T) case T: mmvq_moe_mix_launch<T>(vx, vy, ids, fusion, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, \
        nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride, stream); break;
    switch (type) {
        MIX_CASE(GGML_TYPE_IQ4_XS)
        MIX_CASE(GGML_TYPE_Q4_K)
        MIX_CASE(GGML_TYPE_Q5_K)
        MIX_CASE(GGML_TYPE_Q6_K)
        default: GGML_ABORT("shared expert mix: routed type %s not compiled", ggml_type_name(type));
    }
#undef MIX_CASE
}
