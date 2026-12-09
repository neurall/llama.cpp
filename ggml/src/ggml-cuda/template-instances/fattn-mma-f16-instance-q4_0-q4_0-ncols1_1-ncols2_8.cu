// fork: the MMA kernel on q4_0 K/V read as blocks (decode-sized tiles, flash_attn_load_tile_quant_mma)

#include "../fattn-mma-f16.cuh"

DECL_FATTN_MMA_F16_CASE(64, 64, 1, 8, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0);
DECL_FATTN_MMA_F16_CASE(128, 128, 1, 8, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0);
DECL_FATTN_MMA_F16_CASE(256, 256, 1, 8, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0);
DECL_FATTN_MMA_F16_CASE(512, 512, 1, 8, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0);
