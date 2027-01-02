// fork: the gate and up of a routed expert in two different quantizations (Hy 4.1 Q3_K_M: 10 of 41 layers) in one launch with their GLU, as
// mul_mat_vec_q_moe_body does for one type. Each matrix is read by its own type's dot product with its own strides, both from the same q8_1 activation.
// Its own file: the headers the template instances include stay as they are (a change there recompiles every instance).
#include "mmvq-impl-fork.cuh"
#include "common-fastdiv.cuh"
#include "common-launch.cuh"

struct mmvq_pair_strides { uint32_t row_up, channel_up, row_gate, channel_gate; };

// the rows' sums of one matrix, each thread's part
template <ggml_type type, int c_rows>
static __device__ __forceinline__ void mmvq_pair_sum(float (&sum)[c_rows], const void * GGML_CUDA_RESTRICT vx, const block_q8_1 * GGML_CUDA_RESTRICT y,
        const int kbx_offset, const int stride_row, const int ncols_x) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr vec_dot_q_cuda_t dot = get_vec_dot_q_cuda(type);
    for (int kbx = threadIdx.x / (qi/vdr); kbx < ncols_x / qk; kbx += vdr * ggml_cuda_get_physical_warp_size() / qi) {
#pragma unroll
        for (int i = 0; i < c_rows; ++i) {
            sum[i] += dot(vx, &y[kbx * (qk/QK8_1)], kbx_offset + i*stride_row + kbx, vdr * (threadIdx.x % (qi/vdr)));
        }
    }
}

// grid (groups of c_rows rows, experts), a warp a token; c_grp: one token, a block holds a 32-row group and writes its q8_1 copy for the down
template <ggml_type type_up, ggml_type type_gate, int c_rows, bool c_grp>
__launch_bounds__((c_grp ? QK8_1 / c_rows : get_mmvq_mmid_max_batch_for_device<type_up>())*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe_pair(
        const void * GGML_CUDA_RESTRICT vx, const block_q8_1 * GGML_CUDA_RESTRICT vy, const int32_t * GGML_CUDA_RESTRICT ids, const ggml_cuda_mm_fusion_args_device fusion,
        float * GGML_CUDA_RESTRICT dst, const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x, const mmvq_pair_strides s,
        const uint32_t stride_col_y, const uint32_t stride_col_dst, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const uint32_t token   = c_grp ? 0 : threadIdx.y;
    const uint32_t channel = blockIdx.y;
    const int      row0    = c_rows*(c_grp ? blockIdx.x*blockDim.y + threadIdx.y : blockIdx.x);
    if (token >= ncols_dst) {
        return;
    }
    __shared__ float grp[c_grp ? QK8_1 : 1];

    ggml_cuda_pdl_sync();
    const int32_t id      = ids[channel + token*ids_stride];
    const bool    q8_tail = fusion.q8_out != nullptr;
    const bool    writes  = threadIdx.x < c_rows && (c_rows == 1 || uint32_t(row0 + threadIdx.x) < nrows_x);
    float result = 0.0f;   // a negative id skips the expert, its rows of the result are zero
    if (id >= 0) {
        const block_q8_1 * y = vy + fastmodulo(channel, nchannels_y)*stride_channel_y + token*stride_col_y;
        float up[c_rows]   = {0.0f};
        float gate[c_rows] = {0.0f};
        mmvq_pair_sum<type_up,   c_rows>(up,   vx,          y, id*s.channel_up   + row0*s.row_up,   s.row_up,   ncols_x);
        mmvq_pair_sum<type_gate, c_rows>(gate, fusion.gate, y, id*s.channel_gate + row0*s.row_gate, s.row_gate, ncols_x);
        ggml_cuda_pdl_lc();
#pragma unroll
        for (int i = 0; i < c_rows; ++i) {
            up[i]   = i == 0 ? warp_reduce_sum<warp_size, true>(up[i])   : warp_reduce_sum<warp_size>(up[i]);
            gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(gate[i]) : warp_reduce_sum<warp_size>(gate[i]);
        }
        if (writes) {
            const float u = up[threadIdx.x], g = gate[threadIdx.x];
            switch (fusion.glu_op) {
                case GGML_GLU_OP_SWIGLU:       result = u * ggml_cuda_op_silu_single(g);                            break;
                case GGML_GLU_OP_GEGLU:        result = u * ggml_cuda_op_gelu_single(g);                            break;
                case GGML_GLU_OP_SWIGLU_OAI:   result = ggml_cuda_op_swiglu_oai_single(g, u);                       break;
                case GGML_GLU_OP_SWIGLU_CLAMP: result = ggml_cuda_op_swiglu_clamp_single(g, u, fusion.glu_limit);   break;
                default:                       result = u * g;                                                      break;
            }
        }
    }
    if (writes) {
        dst[channel*stride_channel_dst + token*stride_col_dst + row0 + threadIdx.x] = result;
        if constexpr (c_grp) {
            grp[row0 % QK8_1 + threadIdx.x] = result;
        }
    }
    if (q8_tail) {
        const int nb = nrows_x / QK8_1;
        if constexpr (c_grp) {
            __syncthreads();
            if (threadIdx.y == 0) {
                q8_store_warp_fork(grp[threadIdx.x], (block_q8_1 *) fusion.q8_out + channel*nb + blockIdx.x, threadIdx.x);
            }
        } else {
            q8_tail_fork(dst + channel*stride_channel_dst, stride_col_dst, row0, min(c_rows, int(nrows_x) - row0), ncols_dst,
                         (block_q8_1 *) fusion.q8_out + channel*nb, int64_t(gridDim.y)*nb, fusion.q8_cnt + channel*nb);
        }
    }
}

// the quantizations whose blocks hold 256 weights, every pair of them
#define PAIR_TYPES(X) X(GGML_TYPE_Q2_K) X(GGML_TYPE_Q3_K) X(GGML_TYPE_Q4_K) X(GGML_TYPE_Q5_K) X(GGML_TYPE_Q6_K) X(GGML_TYPE_IQ4_XS)

static bool pair_type(ggml_type t) {
    switch (t) {
#define PAIR_CASE(T) case T:
        PAIR_TYPES(PAIR_CASE) return true;
#undef PAIR_CASE
        default: return false;
    }
}

bool ggml_cuda_moe_pair_supported_fork(ggml_type up, ggml_type gate) {
    return up != gate && pair_type(up) && pair_type(gate);
}

template <ggml_type type_up, ggml_type type_gate, typename... A>
static void pair_launch(bool grp, const ggml_cuda_kernel_launch_params & params, A... args) {
    if constexpr (type_up != type_gate) {
        if (grp) {
            ggml_cuda_kernel_launch(mul_mat_vec_q_moe_pair<type_up, type_gate, 2, true>,  params, args...);
        } else {
            ggml_cuda_kernel_launch(mul_mat_vec_q_moe_pair<type_up, type_gate, 2, false>, params, args...);
        }
    }
}

template <ggml_type type_up, typename... A>
static void pair_gate(ggml_type gate, A... args) {
    switch (gate) {
#define PAIR_CASE(T) case T: pair_launch<type_up, T>(args...); break;
        PAIR_TYPES(PAIR_CASE)
#undef PAIR_CASE
        default: GGML_ABORT("gate and up in two quantizations: gate type %s not compiled", ggml_type_name(gate));
    }
}

void ggml_cuda_mmvq_moe_pair_fork(
        const ggml_tensor * up, const ggml_tensor * gate, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        int64_t stride_col_y, int64_t stride_col_dst, int64_t nchannels_y, int64_t nchannels_dst, int64_t stride_channel_y, int64_t stride_channel_dst,
        int64_t ncols_dst, int64_t ids_stride, cudaStream_t stream) {
    const int64_t nrows = up->ne[1];
    const int     warp  = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const bool    grp   = ncols_dst == 1 && fusion.q8_out != nullptr && nrows % QK8_1 == 0 && warp == QK8_1;
    const dim3 nums = grp ? dim3(nrows / QK8_1, nchannels_dst) : dim3((nrows + 1) / 2, nchannels_dst);
    const dim3 dims = grp ? dim3(warp, QK8_1 / 2)              : dim3(warp, ncols_dst);
    const ggml_cuda_kernel_launch_params params = ggml_cuda_kernel_launch_params(nums, dims, 0, stream);
    const auto blocks = [](const ggml_tensor * t, int d) { return (uint32_t) (t->nb[d] / ggml_type_size(t->type)); };
    const mmvq_pair_strides s = { blocks(up, 1), blocks(up, 2), blocks(gate, 1), blocks(gate, 2) };
    switch (up->type) {
#define PAIR_CASE(T) case T: pair_gate<T>(gate->type, grp, params, up->data, (const block_q8_1 *) vy, ids, fusion, dst, (uint32_t) up->ne[0], \
            init_fastdiv_values(nchannels_y), (uint32_t) nrows, s, (uint32_t) stride_col_y, (uint32_t) stride_col_dst, (uint32_t) stride_channel_y,  \
            (uint32_t) stride_channel_dst, (uint32_t) ncols_dst, (uint32_t) ids_stride); break;
        PAIR_TYPES(PAIR_CASE)
#undef PAIR_CASE
        default: GGML_ABORT("gate and up in two quantizations: up type %s not compiled", ggml_type_name(up->type));
    }
}
