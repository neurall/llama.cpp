// fork: chains of picture and video networks as one kernel (media-blocks-fork.cu, conv2d.cu)
#pragma once
#include "common-context.cuh"

constexpr int GGML_CUDA_ROPE_AXES_FORK       = 4;
constexpr int GGML_CUDA_MEDIA_BLOCK_KEEP_FORK = GGML_CUDA_ROPE_AXES_FORK + 1;

bool ggml_cuda_media_blocks_on_fork();

// graph_optimize: the tensors that the block from node i reads until its last node, which it returns (-1: no block)
int ggml_cuda_media_block_keep_fork(const ggml_cgraph * cgraph, int i, const ggml_tensor ** keep, int & n_keep);
// returns the nodes to skip after i (0: no block); media: the backend runs a picture or video network
int ggml_cuda_try_fuse_media_block_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, bool media);

// the same for a convolution and the sums, the scale and the bias behind it
int ggml_cuda_try_fuse_conv2d_tail_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
