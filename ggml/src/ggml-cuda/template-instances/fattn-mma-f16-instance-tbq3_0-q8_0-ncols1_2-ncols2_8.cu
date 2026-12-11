// fork: the MMA kernel on tbq3_0 K and q8_0 V (TBQ3_0: 3-bit Lloyd-Max KV, ggml-tbq-fork.h)
// (generated from fattn-mma-f16-instance-f16-f16-ncols1_2-ncols2_8.cu)

#include "../fattn-mma-f16.cuh"

DECL_FATTN_MMA_F16_CASE(64, 64, 2, 8, GGML_TYPE_TBQ3_0, GGML_TYPE_Q8_0);
DECL_FATTN_MMA_F16_CASE(128, 128, 2, 8, GGML_TYPE_TBQ3_0, GGML_TYPE_Q8_0);
DECL_FATTN_MMA_F16_CASE(192, 128, 2, 8, GGML_TYPE_TBQ3_0, GGML_TYPE_Q8_0);
DECL_FATTN_MMA_F16_CASE(256, 256, 2, 8, GGML_TYPE_TBQ3_0, GGML_TYPE_Q8_0);
DECL_FATTN_MMA_F16_CASE(512, 512, 2, 8, GGML_TYPE_TBQ3_0, GGML_TYPE_Q8_0);
