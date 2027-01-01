#pragma once

#include "common-context.cuh"
#include "ggml-backend-impl.h"

static inline bool ggml_cuda_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return a0 < b1 && b0 < a1;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
// may_alias is a src that the fused kernel reads completely before it writes over it,
// a contiguous src with the same type, data and size as may_alias (e.g. a reshape of it) is skipped too
// check_inputs: also check inputs (sources without an op): an out node can reuse the memory of an input that only the fused nodes read
// fork: why these nodes have no fused kernel (a number of rows, a format), nullptr: they have one. gate, up and the GLU; a matmul and its bias; a rope and its write
const char * ggml_cuda_fuse_no_kernel_fork(const ggml_tensor * a, const ggml_tensor * b, const ggml_tensor * out);

bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                          const int           node_idx,
                                          const int           node_count,
                                          const int *         out_nodes,
                                          const int           out_count,
                                          const ggml_tensor * may_alias    = nullptr,
                                          const bool          check_inputs = false);

// whether a mat-vec node can use the fused MMVQ path
bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor);

// try and fuse nodes starting at node i and return the number of nodes to skip
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// add alloc deps for the fusions that need their inputs to stay alive (called from graph_optimize)
// fork: what the kernel of the experts' weighted sum reads stays until the sum is written, for a graph that no scheduler places (the matrix split)
void ggml_cuda_keep_sums_fork(ggml_cgraph * cgraph, void (*keep)(void * ud, ggml_tensor * tensor, ggml_tensor * until), void * ud);
void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// [TAG_CONVERT_SCRATCH] reserve the converted copy of producer outputs read by quantized matmuls (called from graph_optimize)
void ggml_cuda_convert_add_scratch(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// [TAG_CONVERT_SCRATCH] the rows of src1 as type, written by its producer in this evaluation, or nullptr
const void * ggml_cuda_convert_lookup(const ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_type type);

// fork: the converted copy this matmul may read in place of its src1, or nullptr: it is no src of the node, the stream plan has to be told
const ggml_tensor * ggml_cuda_convert_read_fork(const ggml_tensor * node);

// move MUL_MATs on one src1 together for MMVQ groups, return whether groups exist (called from graph_optimize)
bool ggml_cuda_fusion_reorder_mul_mat_vec_q(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph);
