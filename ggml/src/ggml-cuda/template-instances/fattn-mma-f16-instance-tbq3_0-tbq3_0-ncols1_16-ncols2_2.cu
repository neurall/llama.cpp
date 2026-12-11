// fork: the MMA kernel on tbq3_0 K and tbq3_0 V (TBQ3_0: 3-bit Lloyd-Max KV, ggml-tbq-fork.h)
// (generated from fattn-mma-f16-instance-f16-f16-ncols1_16-ncols2_2.cu)

#include "../fattn-mma-f16.cuh"

DECL_FATTN_MMA_F16_CASE(64, 64, 16, 2, GGML_TYPE_TBQ3_0, GGML_TYPE_TBQ3_0);
DECL_FATTN_MMA_F16_CASE(128, 128, 16, 2, GGML_TYPE_TBQ3_0, GGML_TYPE_TBQ3_0);
DECL_FATTN_MMA_F16_CASE(256, 256, 16, 2, GGML_TYPE_TBQ3_0, GGML_TYPE_TBQ3_0);
DECL_FATTN_MMA_F16_CASE(512, 512, 16, 2, GGML_TYPE_TBQ3_0, GGML_TYPE_TBQ3_0);
