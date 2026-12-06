#pragma once

#include "common.cuh"

// ids != nullptr: MUL_MAT_ID
bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, int cc);

// fork: the pool scratch the few-row MMQ takes (the expert-cache pool's per-node scratch estimate)
size_t ggml_cuda_mmq_few_scratch_fork(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, size_t top);

void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst);
