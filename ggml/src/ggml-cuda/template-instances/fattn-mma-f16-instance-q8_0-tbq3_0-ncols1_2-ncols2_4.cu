// fork: the MMA kernel on q8_0 K and tbq3_0 V (TBQ3_0: 3-bit Lloyd-Max KV, ggml-tbq-fork.h)
// (generated from fattn-mma-f16-instance-f16-f16-ncols1_2-ncols2_4.cu)

#include "../fattn-mma-f16.cuh"

DECL_FATTN_MMA_F16_CASE(64, 64, 2, 4, GGML_TYPE_Q8_0, GGML_TYPE_TBQ3_0);
DECL_FATTN_MMA_F16_CASE(128, 128, 2, 4, GGML_TYPE_Q8_0, GGML_TYPE_TBQ3_0);
DECL_FATTN_MMA_F16_CASE(256, 256, 2, 4, GGML_TYPE_Q8_0, GGML_TYPE_TBQ3_0);
DECL_FATTN_MMA_F16_CASE(512, 512, 2, 4, GGML_TYPE_Q8_0, GGML_TYPE_TBQ3_0);
DECL_FATTN_MMA_F16_CASE(576, 512, 2, 4, GGML_TYPE_Q8_0, GGML_TYPE_TBQ3_0);
