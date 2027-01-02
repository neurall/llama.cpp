#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "mmvq-impl-fork.cuh"
#include "mmvq-ptq1_0.cuh"
#include "convert.cuh"
#include "quantize.cuh"
#include "fusion.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <algorithm>
extern MMVQ_SWITCH_INSTANCE_FORK(GGML_TYPE_IQ1_M);
extern MMVQ_SWITCH_INSTANCE_FORK(GGML_TYPE_IQ1_S);
extern MMVQ_SWITCH_INSTANCE_FORK(GGML_TYPE_IQ2_S);
extern MMVQ_SWITCH_INSTANCE_FORK(GGML_TYPE_IQ2_XS);
extern MMVQ_SWITCH_INSTANCE_FORK(GGML_TYPE_IQ2_XXS);
extern MMVQ_SWITCH_INSTANCE_FORK(GGML_TYPE_IQ3_S);
extern MMVQ_SWITCH_INSTANCE_FORK(GGML_TYPE_IQ3_XXS);
extern MMVQ_SWITCH_INSTANCE_FORK(GGML_TYPE_IQ4_NL);
extern MMVQ_SWITCH_INSTANCE_FORK(GGML_TYPE_IQ4_XS);
extern MMVQ_SWITCH_INSTANCE_FORK(GGML_TYPE_MXFP4);
extern MMVQ_SWITCH_INSTANCE_FORK(GGML_TYPE_NVFP4);
extern MMVQ_SWITCH_INSTANCE_FORK(GGML_TYPE_Q1_0);
extern MMVQ_SWITCH_INSTANCE_FORK(GGML_TYPE_Q2_0);
extern MMVQ_SWITCH_INSTANCE_FORK(GGML_TYPE_PTQ1_0);
extern MMVQ_SWITCH_INSTANCE_FORK(GGML_TYPE_TQ1_0);
extern MMVQ_SWITCH_INSTANCE_FORK(GGML_TYPE_TQ2_0);
extern MMVQ_SWITCH_INSTANCE_FORK(GGML_TYPE_Q2_K);
extern MMVQ_SWITCH_INSTANCE_FORK(GGML_TYPE_Q3_K);
extern MMVQ_SWITCH_INSTANCE_FORK(GGML_TYPE_Q4_0);
extern MMVQ_SWITCH_INSTANCE_FORK(GGML_TYPE_Q4_1);
extern MMVQ_SWITCH_INSTANCE_FORK(GGML_TYPE_Q4_K);
extern MMVQ_SWITCH_INSTANCE_FORK(GGML_TYPE_Q5_0);
extern MMVQ_SWITCH_INSTANCE_FORK(GGML_TYPE_Q5_1);
extern MMVQ_SWITCH_INSTANCE_FORK(GGML_TYPE_Q5_K);
extern MMVQ_SWITCH_INSTANCE_FORK(GGML_TYPE_Q6_K);
extern MMVQ_SWITCH_INSTANCE_FORK(GGML_TYPE_Q8_0);

int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        cc = ggml_cuda_highest_compiled_arch(cc);
        if (cc == GGML_CUDA_CC_PASCAL || cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}
bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
    // GGML_CUDA_MMVQ_MAXN=N: the per-column kernels up to N columns for every type (1: MMQ from 2 columns), to time MMVQ against MMQ on a GPU
    if (const char * e = getenv("GGML_CUDA_MMVQ_MAXN")) { return ne11 <= atoi(e); }
#if !defined(GGML_USE_HIP)
    // PTQ1_0 has an MMQ path only with Turing+ MMA, which is faster from 8 columns up.
    if (type == GGML_TYPE_PTQ1_0 && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING) {
        return ne11 <= 7;
    }
#endif // !defined(GGML_USE_HIP)
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        switch (type) { // tuned on Radeon 8060S (gfx1151)
            case GGML_TYPE_Q8_0:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        switch (type) { // tuned on Radeon RX 6600M (gfx1032)
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    // VEGA20 devices are the only devices with dense MMQ -> ggml_cuda_should_use_mmq()
    if (cc == GGML_CUDA_CC_VEGA20) {
        switch (type) { // tuned on MI50 (gfx906)
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_Q8_0:
                return ne11 <= 5;
            case GGML_TYPE_NVFP4:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}
int ggml_cuda_mmvq_gate_max_cols_fork() { return MMVQ_GATE_MAX_COLS; }

static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_ext fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_PTQ1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_PTQ1_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_TQ1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ1_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_TQ2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ2_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

static void ggml_cuda_mul_mat_vec_q_impl(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, const ggml_cuda_mm_multi_fork * multi) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);

    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_ext fusion_local{};

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc));
        GGML_ASSERT(  ids || dst->ne[1] <= MMVQ_GATE_MAX_COLS);
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->shared_up) {
            GGML_ASSERT(ids && fusion->gate && fusion->shared_gate && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(ne11 == 1 && ne03 == 1 && ne13 == 1);
            // fork: a shared expert of another type (Q8_0 only, mul_mat_vec_q_moe_mix) reads with its own row stride
            GGML_ASSERT(fusion->shared_gate->type == fusion->shared_up->type &&
                        (fusion->shared_up->type == src0->type || fusion->shared_up->type == GGML_TYPE_Q8_0));
            GGML_ASSERT(ggml_are_same_shape(fusion->shared_up, fusion->shared_gate) && ggml_are_same_stride(fusion->shared_up, fusion->shared_gate));
            GGML_ASSERT(ggml_is_contiguous(fusion->shared_up) && ggml_is_contiguous(fusion->shared_gate));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT((fusion->shared_up->type != src0->type || fusion->shared_up->nb[1] == nb01) && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT(fusion->shared_dst->type == GGML_TYPE_F32 && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = (float *) fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
        }

        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type != src0->type || ggml_are_same_stride(fusion->gate, src0));   // another type: mmvq-pair-fork.cu
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
        if (fusion->q8_out) {   // fork: the multi-token MoE kernel (ggml_cuda_mmvq_moe_q8_tail_ok_fork) or a dense few-column matvec (whole 32-row groups)
            GGML_ASSERT(fusion->q8_cnt && (ids ? ggml_cuda_mmvq_moe_q8_tail_ok_fork(src0, dst, ids, fusion)
                                               : (!fusion->epi && !fusion->shared_up && ne1 <= MMVQ_GATE_MAX_COLS && ne2 == 1 && ne3 == 1 && ne01 % QK8_1 == 0 &&
                                                  ggml_is_contiguous(dst))));
            fusion_local.q8_out = fusion->q8_out;
            fusion_local.q8_cnt = fusion->q8_cnt;
        }
        if (fusion->epi) {   // fork: a few columns, one channel, no ids (ggml_cuda_ew_epi_build_fork checks the chain)
            GGML_ASSERT(!ids && !fusion->shared_up && ne1 <= MMVQ_GATE_MAX_COLS && ne2 == 1 && ne3 == 1 && fusion->epi->n_st > 0);
            fusion_local.epi = *fusion->epi;
        }
    }

    int64_t nrows_launch = ne01;
    if (multi) {   // fork: matrix 0 is src0/dst itself
        GGML_ASSERT(!fusion && !ids && ne1 <= MMVQ_MAX_GROUP_BATCH_SIZE && ne2 == 1 && ne3 == 1 && multi->vx[0] == src0->data && multi->dst[0] == dst_d);
        fusion_local.multi = *multi;
        // the launch asks this count only whether it is a whole number of blocks (powers of two rows): or'ed, it is one when every matrix's count is. The launch counts the grid itself
        nrows_launch = 0;
        for (int m = 0; m < multi->n; ++m) { nrows_launch |= multi->nrows[m]; }
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            ggml_backend_fork_pool_access(src0, (char *) src0->data + size_data, size_alloc - size_data, "mmvq padding clear");
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    // PTQ1_0, plain 2D, up to 8 columns: dedicated kernel that decodes each weight block once for all columns
    // and reads planar-transposed activations (mmvq-ptq1_0.cuh). Only the fusions it implements.
    if (ptq1_0_pt_enabled() && src0->type == GGML_TYPE_PTQ1_0 && !ids && ne12 == 1 && ne13 == 1 &&
            ne11 >= 1 && ne11 <= PTQ1_0_PT_MAX_COLS && ne00 % QK_PTQ1_0 == 0 &&
            fusion_local.x_scale == nullptr && fusion_local.gate_scale == nullptr &&
            fusion_local.shared_up == nullptr && fusion_local.shared_gate == nullptr && fusion_local.shared_dst == nullptr &&
            // fork: the kernel applies neither the fused epilogue nor the GLU output's q8_1 copy for the next matvec, and reads one matrix (no multi);
            // those go the generic path (Bonsai 27B with them taken here: "The capital of France is" -> "an? No, ...", 2026-12-16)
            (!fusion || (!fusion->epi && !fusion->q8_out && !fusion->q8_cnt)) && !multi &&
            (fusion_local.gate == nullptr || fusion_local.glu_op == GGML_GLU_OP_SWIGLU || fusion_local.glu_op == GGML_GLU_OP_GEGLU) &&
            (ne11 == 1 || (fusion_local.gate == nullptr && fusion_local.x_bias == nullptr && fusion_local.gate_bias == nullptr)) &&
            ptq1_0_pt_smem_bytes(ne00 / QK_PTQ1_0, ne11, ne01, fusion_local.gate != nullptr) <=
                ggml_cuda_info().devices[ggml_cuda_get_device()].smpb) {
        ggml_cuda_pool_alloc<char> src1_pt(ctx.pool(), ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1);
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        quantize_row_q8_1_ptq1_0_pt_cuda(src1->data, src1->type, src1_pt.get(), ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);

        const bool done = mul_mat_vec_ptq1_0_pt_switch(
            src0->data, src1_pt.get(), fusion_local, dst_d, ne00, ne01, ne11,
            src0->nb[1] / ts_src0, ne10_padded / QK8_1, dst->nb[1] / ts_dst, 1, 1, stream);
        GGML_ASSERT(done);
        return;
    }

    const size_t q8_bytes = ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1;
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    // [TAG_CONVERT_SCRATCH] upstream: the producer of src1 (RMS_NORM*w) may have written the q8_1 rows already; else the fork's reuse or a quantize
    char * src1_q8 = (char *) ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1);
    if (src1_q8 == nullptr) {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        // fork: the graph's other matvecs of this input may have quantized it already (GGML_CUDA_Q8_REUSE=1, ggml-cuda.cu)
        // a contiguous input quantizes to the same bytes however its rows split over ne11..ne13 (quantize_q8_1 writes row after row), so it is keyed by its
        // row count: Qwen3.8 reads one input as [2560, 1, 2] and as [2560, 2, 1], and 303 of 400 lookups missed (2026-11-20, q1-q8log)
        const bool    q8_flat  = s11 == ne10 && s12 == s11*ne11 && s13 == s12*ne12;
        const int64_t q8_rows  = ne11*ne12*ne13;
        const int64_t q8_ne[4] = { ne10, q8_flat ? q8_rows : ne11, q8_flat ? 1 : ne12, q8_flat ? 1 : ne13 };
        const int64_t q8_s[3]  = { s11, q8_flat ? s11*q8_rows : s12, q8_flat ? s11*q8_rows : s13 };
        bool q8_hit = false;
        src1_q8 = (char *) ggml_cuda_q8_reuse_fork(ctx.device, ctx.curr_stream_no, src1->data, q8_ne, q8_s, ggml_nbytes(src1), q8_bytes, &q8_hit);
        if (src1_q8 == nullptr) {
            src1_q8 = src1_q8_1.alloc(q8_bytes);
        }
        if (!q8_hit) {
            quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8, ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
            static const int who = getenv("GGML_CUDA_Q8_WHO") ? atoi(getenv("GGML_CUDA_Q8_WHO")) : 0;   // dev: which op wrote each input that needs a quantize kernel
            if (who > 0) {
                static std::map<std::string, int> n_by; static int n_all = 0;
                const ggml_tensor * p = src1;
                while (p->view_src && (p->op == GGML_OP_VIEW || p->op == GGML_OP_RESHAPE || p->op == GGML_OP_PERMUTE || p->op == GGML_OP_TRANSPOSE)) { p = p->view_src; }
                const std::string k = std::string(ggml_op_desc(p)) + (p->src[0] ? std::string("<") + ggml_op_desc(p->src[0]) : "") + " r" + std::to_string(ne11*ne12*ne13) + " " + ggml_type_name(src0->type);
                ++n_by[k];
                if (++n_all % who == 0) {
                    for (const auto & e : n_by) { GGML_LOG_WARN("q8 who: %6d %s\n", e.second, e.first.c_str()); }
                    n_by.clear();
                }
            }
        }
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    if (fusion && fusion->shared_up && fusion->shared_up->type != src0->type) {   // fork: a shared expert of another type (mmvq-mix-fork.cu)
        extern void ggml_cuda_mmvq_moe_mix_fork(ggml_type, const void *, const void *, const int32_t *, const ggml_cuda_mm_fusion_args_device &, float *,
            int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, cudaStream_t);
        ggml_cuda_mmvq_moe_mix_fork(src0->type, src0->data, src1_q8, ids_d, fusion_local, dst_d, ne00, ne01, s01, stride_col_y, stride_col_dst,
            nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride, stream);
        return;
    }

    if (fusion && fusion->gate && fusion->gate->type != src0->type) {   // fork: gate and up in two quantizations (mmvq-pair-fork.cu)
        extern void ggml_cuda_mmvq_moe_pair_fork(const ggml_tensor *, const ggml_tensor *, const void *, const int32_t *, const ggml_cuda_mm_fusion_args_device &, float *,
            int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, cudaStream_t);
        GGML_ASSERT(ids && !fusion->shared_up && !fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
        ggml_cuda_mmvq_moe_pair_fork(src0, fusion->gate, src1_q8, ids_d, fusion_local, dst_d, stride_col_y, stride_col_dst,
            nchannels_y, nchannels_dst, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride, stream);
        return;
    }

    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8, ids_d, fusion_local, dst_d, ne00,
        nrows_launch,      ncols_dst,     s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
}

// fork: the gate/up matvec of a MUL_MAT_ID can write its GLU output's q8_1 copy: the MoE kernel (one warp a token, warp of 32; one token too), whole
// 32-row groups, and rows that need no padding for the reader (MATRIX_ROW_PADDING)
bool ggml_cuda_mmvq_moe_q8_tail_ok_fork(const ggml_tensor * src0, const ggml_tensor * dst, const ggml_tensor * ids, const ggml_cuda_mm_fusion_args_host * fusion) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    // GGML_CUDA_MOE1_Q8=0: not at one token (the plain kernel and the down's quantize kernel)
    static const bool one_tok = !getenv("GGML_CUDA_MOE1_Q8") || atoi(getenv("GGML_CUDA_MOE1_Q8")) != 0;
    return ids && fusion && fusion->gate && dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) && dst->ne[2] >= (one_tok ? 1 : 2) &&
           dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc) && dst->ne[0] % MATRIX_ROW_PADDING == 0 && ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size == 32;
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    ggml_cuda_mul_mat_vec_q_impl(ctx, src0, src1, ids, dst, fusion, nullptr);
}

bool ggml_cuda_mul_mat_vec_q_group_supports_type(const ggml_type type) {
    return mmvq_multi_type_fork(type);
}

// upstream #34307 on the fork's kernel: one launch per weight type, in the order of first appearance. The first launch makes the q8_1 rows of src1 or finds them, the others find them
// (ggml_cuda_convert_lookup, ggml_cuda_q8_reuse_fork)
void ggml_cuda_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, const int n) {
    GGML_ASSERT(n >= 1 && n <= MMVQ_MAX_GROUP_SIZE);
    const ggml_tensor * src1 = dsts[0]->src[1];
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1) && src1->ne[1] <= MMVQ_MAX_GROUP_BATCH_SIZE && src1->ne[2] == 1 && src1->ne[3] == 1);

    bool done[MMVQ_MAX_GROUP_SIZE] = {};
    for (int i = 0; i < n; ++i) {
        if (done[i]) {
            continue;
        }
        const ggml_type type = dsts[i]->src[0]->type;
        ggml_cuda_mm_multi_fork multi{};
        for (int j = i; j < n; ++j) {
            const ggml_tensor * src0 = dsts[j]->src[0];
            if (done[j] || src0->type != type) {
                continue;
            }
            GGML_ASSERT(dsts[j]->src[1] == src1 && ggml_is_matrix(src0) && src0->nb[0] == ggml_type_size(type) && src0->ne[0] == src1->ne[0]);
            GGML_ASSERT(dsts[j]->type == GGML_TYPE_F32 && ggml_is_contiguous(dsts[j]) && dsts[j]->ne[0] == src0->ne[1]);
            // the weight padding is not cleared for the later ones, see ggml_cuda_mul_mat_vec_q_impl
            GGML_ASSERT(ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE);
            multi.vx[multi.n]           = src0->data;
            multi.dst[multi.n]          = (float *) dsts[j]->data;
            multi.nrows[multi.n]        = (uint32_t) src0->ne[1];
            multi.stride_row_x[multi.n] = (uint32_t) (src0->nb[1] / ggml_type_size(type));
            multi.n++;
            done[j] = true;
        }
        ggml_cuda_mul_mat_vec_q_impl(ctx, dsts[i]->src[0], src1, nullptr, dsts[i], nullptr, multi.n > 1 ? &multi : nullptr);
    }
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_ext fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, ne00, row_diff, src1_ncols, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}

// fork: times the block heights of the one-token matvec over weight w on its device, once per (device, type, K, rows), and keeps the fastest for the
// run (mmvq_loaded_nwarps). Called at load, before the expert pool takes the card: scratch input and output of its own, a stream of its own (no wait on a
// graph that may hold kernels waiting for the host). A zero input: the weights' bytes are read the same, the time is the real one.
void ggml_cuda_mmvq_tune_fork(int device, const ggml_tensor * w) {
    if (ggml_n_dims(w) != 2 || !ggml_is_quantized(w->type) || w->ne[0] % ggml_blck_size(w->type) != 0) {
        return;
    }
    const int64_t k = w->ne[0], rows = w->ne[1];
    {
        std::lock_guard<std::mutex> lk(g_mmvq_loaded_mu);
        if (g_mmvq_loaded.count({device, (int64_t) w->type, k, rows})) {
            return;
        }
    }
    ggml_cuda_set_device(device);
    const int64_t kpad = GGML_PAD(k, MATRIX_ROW_PADDING);
    void * vy = nullptr; float * dst = nullptr;
    cudaStream_t st = nullptr;
    if (cudaMalloc(&vy, kpad / QK8_1 * sizeof(block_q8_1)) != cudaSuccess || cudaMalloc((void **) &dst, rows * sizeof(float)) != cudaSuccess ||
            cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        if (vy) { cudaFree(vy); } if (dst) { cudaFree(dst); }
        return;
    }
    CUDA_CHECK(cudaMemsetAsync(vy, 0, kpad / QK8_1 * sizeof(block_q8_1), st));
    const auto launch = [&]() {
        mul_mat_vec_q_switch_type(w->data, w->type, vy, nullptr, ggml_cuda_mm_fusion_args_ext{}, dst, (int) k, (int) rows, 1,
                                  (int) (w->nb[1] / ggml_type_size(w->type)), (int) (kpad / QK8_1), (int) rows,
                                  1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, st);
    };
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    const int cand[5] = {0, 1, 2, 4, 8};   // 0: the table's choice
    float us[5];
    for (int i = 0; i < 5; ++i) {
        g_mmvq_force_nw = cand[i];
        launch();   // warm-up: code load and caches
        CUDA_CHECK(cudaEventRecord(e0, st));
        for (int r = 0; r < 8; ++r) { launch(); }
        CUDA_CHECK(cudaEventRecord(e1, st));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        us[i] = 1e3f * ms / 8;
    }
    g_mmvq_force_nw = 0;
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaStreamDestroy(st));
    CUDA_CHECK(cudaFree(vy));
    CUDA_CHECK(cudaFree(dst));
    int best = 0;
    float t_best = us[0];
    for (int i = 1; i < 5; ++i) {
        if (us[i] < 0.95f * us[0] && us[i] < t_best) { best = cand[i]; t_best = us[i]; }
    }
    const double gbs = (double) ggml_nbytes(w) / (t_best * 1e3);
    GGML_LOG_WARN("mmvq tune: CUDA%d %s k=%lld rows=%lld: warps %s%d, us table %.1f, 1:%.1f 2:%.1f 4:%.1f 8:%.1f (%.0f GB/s)\n", device, ggml_type_name(w->type),
                  (long long) k, (long long) rows, best ? "" : "table ", best, us[0], us[1], us[2], us[3], us[4], gbs);
    std::lock_guard<std::mutex> lk(g_mmvq_loaded_mu);
    g_mmvq_loaded[{device, (int64_t) w->type, k, rows}] = best > 0 ? best : -1;
}
