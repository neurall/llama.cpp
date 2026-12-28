// fork: what the fork's code in ggml-cuda.cu and mm.cu shares. Upstream moved the matmul dispatch out of ggml-cuda.cu into mm.cu (#34513):
// the fork's matmul helpers went with it, the expert-use observers and the per-node scratch planner stayed in ggml-cuda.cu.
// Read by those two files only, so an edit here rebuilds two units.
#pragma once

#include "common.cuh"

#include <cstdlib>

// the q8_1 reuse slots (ggml_cuda_q8_reuse_fork in ggml-cuda.cu, q8reuse-fork.h)
static constexpr int    Q8R_LANES = 8, Q8R_SLOTS = 8;   // a lane per stream of the plan (GGML_STREAMS_MAX, ggml-streams-fork.h)
static constexpr size_t Q8R_SLOT_BYTES = 16384;
static constexpr size_t Q8R_CNT = 4096;   // a lane's counters for kernels that write a q8_1 copy beside their output (q8_tail_fork), after the slots
static constexpr size_t Q8R_BUF_BYTES = (size_t) Q8R_LANES * Q8R_SLOTS * Q8R_SLOT_BYTES + (size_t) Q8R_LANES * Q8R_CNT * sizeof(unsigned);
static bool ggml_cuda_q8_reuse_on() { static const bool on = !getenv("GGML_CUDA_Q8_REUSE") || atoi(getenv("GGML_CUDA_Q8_REUSE")) != 0; return on; }   // on unless GGML_CUDA_Q8_REUSE=0 (2026-11-19: with the hc fuse +2 t/s Qwen3.8 decode)

// mm.cu: the pool scratch of one matmul node, for the per-node planner (ggml_backend_cuda_nodes_scratch_fork in ggml-cuda.cu)
size_t ggml_cuda_mm_scratch_fork(int device, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, size_t top);
size_t ggml_cuda_mmid_scratch_fork(int device, const ggml_tensor * dst);

// mm.cu: whether a float matvec takes the chunked MMVF path
bool ggml_cuda_mul_mat_vec_f_chunked_ok(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc, int warp_size);

// mm.cu: which kernel each MUL_MAT / MUL_MAT_ID ran, per weight type (ggml_backend_kernel_counts_fork, read through get_proc_address in ggml-cuda.cu)
size_t ggml_backend_cuda_kernel_counts_fork(char * buf, size_t len, int slot);

// mm-wide-fork.cu: a product of many tokens in half precision: whether it is taken, its scratch (the weights and one part of the tokens in FP16), the product
bool   ggml_cuda_use_mm_wide_fork(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);
size_t ggml_cuda_mm_wide_scratch_fork(const ggml_tensor * src0, const ggml_tensor * src1, size_t top);
void   ggml_cuda_mul_mat_wide_fork(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
