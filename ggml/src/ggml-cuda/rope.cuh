#include "common-context.cuh"

#define CUDA_ROPE_BLOCK_SIZE 256

void ggml_cuda_op_rope(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// out: the SET_ROWS or CPY that takes the rope result
void ggml_cuda_op_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * out, int n_rot = 0);   // fork: n_rot, the Hadamard rotation between them (q8_0 / q4_0 / tbq3_0 caches)
void ggml_cuda_op_rope_hdmd_f32_fork(ggml_backend_cuda_context & ctx, ggml_tensor * rope, ggml_tensor * out, int n_rot);   // fork: rope + rotation, f32 out (the query)
void ggml_cuda_op_hdmd_set_rows_fork(ggml_backend_cuda_context & ctx, const float * x, int64_t ne00, int64_t ne01, int64_t ne02, const ggml_tensor * set_rows, int n_rot);   // fork: rotation + quantized store (the value)

void ggml_cuda_op_rms_norm_mul_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul, ggml_tensor * rope, ggml_tensor * out, int n_rot = 0);
