// fork: the MMA kernel on q4_0 K/V read as blocks and dequantized into its f16 tiles (flash_attn_load_tile_quant_mma); the head sizes of
// the models that run quantized KV, every tile f16 has for them (generated from fattn-mma-f16-instance-f16-f16-ncols1_2-ncols2_8.cu)

#include "../fattn-mma-f16.cuh"

DECL_FATTN_MMA_F16_CASE(64, 64, 2, 8, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0);
DECL_FATTN_MMA_F16_CASE(128, 128, 2, 8, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0);
DECL_FATTN_MMA_F16_CASE(192, 128, 2, 8, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0);
DECL_FATTN_MMA_F16_CASE(256, 256, 2, 8, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0);
DECL_FATTN_MMA_F16_CASE(512, 512, 2, 8, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0);
