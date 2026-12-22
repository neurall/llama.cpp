#pragma once

#include "common-context.cuh"

#include "mm.cuh"

// ids != nullptr: MUL_MAT_ID. dst is the MUL_MAT or MUL_MAT_ID node, it holds the src1 precision requested by the graph.
bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);

// fork: the few-row MMQ's minimum of src1 columns in force for src0 on this GPU (0: off), *wmma: its WMMA form (the kernel choice log)
int ggml_cuda_mmq_few_min_ncols_fork(const ggml_tensor * src0, bool has_ids, int cc, bool * wmma);

// fork: the pool scratch the few-row MMQ takes (the expert-cache pool's per-node scratch estimate)
size_t ggml_cuda_mmq_few_scratch_fork(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, size_t top);

// fusion: only the scalar weight scale of an NVFP4 or F8_E4M3 src0 (x_scale) and the requested src1 precision of the MUL_MAT, applied in the write-back.
void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr);
