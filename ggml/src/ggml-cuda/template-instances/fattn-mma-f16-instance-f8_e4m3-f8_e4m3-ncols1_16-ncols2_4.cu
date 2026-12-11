// fork: the MMA kernel on f8_e4m3 K and f8_e4m3 V; f8_e4m3 rows are converted e4m3 -> f16 into the f16 tiles as they are loaded (flash_attn_load_tile_quant_mma),
// Q·K on e4m3 tensor cores with GGML_CUDA_FATTN_KQ_F8=1 for f8_e4m3 K (generated from fattn-mma-f16-instance-q8_0-q8_0-ncols1_16-ncols2_4.cu)

#include "../fattn-mma-f16.cuh"

DECL_FATTN_MMA_F16_CASE(64, 64, 16, 4, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3);
DECL_FATTN_MMA_F16_CASE(128, 128, 16, 4, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3);
DECL_FATTN_MMA_F16_CASE(256, 256, 16, 4, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3);
DECL_FATTN_MMA_F16_CASE(512, 512, 16, 4, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3);
DECL_FATTN_MMA_F16_CASE(576, 512, 16, 4, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3);
