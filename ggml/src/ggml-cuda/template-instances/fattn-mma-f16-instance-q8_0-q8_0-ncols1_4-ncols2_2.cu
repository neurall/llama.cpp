// fork: the MMA kernel on q8_0 K/V read as blocks (decode-sized tiles, flash_attn_load_tile_quant_mma)

#include "../fattn-mma-f16.cuh"

DECL_FATTN_MMA_F16_CASE(64, 64, 4, 2, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
DECL_FATTN_MMA_F16_CASE(128, 128, 4, 2, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
DECL_FATTN_MMA_F16_CASE(256, 256, 4, 2, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
DECL_FATTN_MMA_F16_CASE(512, 512, 4, 2, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
