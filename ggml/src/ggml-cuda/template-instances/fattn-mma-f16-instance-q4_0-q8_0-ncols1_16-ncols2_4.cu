// fork: the MMA kernel on q4_0 K and q8_0 V read as blocks (K is the more sensitive one: q8_0 K with q4_0 V keeps most of q8_0's quality)
// (generated from fattn-mma-f16-instance-f16-f16-ncols1_16-ncols2_4.cu)

#include "../fattn-mma-f16.cuh"

DECL_FATTN_MMA_F16_CASE(64, 64, 16, 4, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0);
DECL_FATTN_MMA_F16_CASE(128, 128, 16, 4, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0);
DECL_FATTN_MMA_F16_CASE(256, 256, 16, 4, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0);
DECL_FATTN_MMA_F16_CASE(512, 512, 16, 4, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0);
DECL_FATTN_MMA_F16_CASE(576, 512, 16, 4, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0);
