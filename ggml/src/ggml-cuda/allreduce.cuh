#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

#include <cstddef>

// Opaque pipeline context -- owns all pinned buffers, streams, and events.
struct ggml_cuda_ar_pipeline;

// Allocate a pipeline for n_devices GPUs.
// devices[] holds the GPU device IDs in rank order.
// Returns nullptr on allocation failure.
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(
    const int * devices, size_t n_devices);

// Release all resources owned by the pipeline.
void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * pipeline);

// Execute an in-place AllReduce (sum) across tensors[0..n_devices-1].
// tensors[i] must live on the device managed by backends[i] and be
// contiguous F32, F16, or BF16.
// Preconditions are checked by the CUDA comm dispatcher before calling this.
// Returns true once the reduction work has been enqueued successfully.
bool ggml_cuda_ar_allreduce(
    ggml_cuda_ar_pipeline * pipeline,
    ggml_backend_t        * backends,
    ggml_tensor           ** tensors);

// fork: the same reduction as a kernel of a recorded CUDA graph (one graph a card for a whole token of the joint device, ggml_backend_cuda_comm_record_fork).
// can_record: the tensor fits this path; open: its buffers (once); merge: launched on both cards' streams while they are being recorded
bool ggml_cuda_ar_can_record_fork(const ggml_cuda_ar_pipeline * pipeline, const ggml_tensor * tensor);
bool ggml_cuda_ar_record_open_fork(ggml_cuda_ar_pipeline * pipeline);
void ggml_cuda_ar_merge_recorded_fork(ggml_cuda_ar_pipeline * pipeline, ggml_backend_t * backends, ggml_tensor ** tensors);
