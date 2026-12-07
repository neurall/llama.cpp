#pragma once
// fork: entries of a get_n / set_n batch that form one 2D copy (one tensor, one size, fixed strides on both sides). Pure: tests/test-run2d-fork.cpp.
// Class strided-copy (bug-log 28): a 2D copy's pitch must be at least its width on both sides, cudaMemcpy2D rejects it otherwise.
#include <cstddef>
struct ggml_tensor;
static inline size_t ggml_backend_tensor_run_2d(const struct ggml_tensor * const * tensors, const size_t * offsets, const size_t * sizes, const size_t * data_offsets,
        size_t i, size_t n, size_t * stride_tensor, size_t * stride_data) {
    *stride_tensor = *stride_data = 0;
    // a 2D copy's pitch is at least its width on both sides (cudaMemcpy2D: invalid argument otherwise). Entries that repeat or overlap a place (stride 0
    // or under the entry's size) go one by one: GLM 5.3 one card 2026-12-07 02:21, rows 43026/43027, the first 2-token call ended in get_tensor_2d invalid argument
    if (i + 1 >= n || tensors[i + 1] != tensors[i] || sizes[i + 1] != sizes[i] || offsets[i + 1] < offsets[i] + sizes[i] || data_offsets[i + 1] < data_offsets[i] + sizes[i]) {
        return 1;
    }
    *stride_tensor = offsets[i + 1] - offsets[i];
    *stride_data   = data_offsets[i + 1] - data_offsets[i];
    size_t j = i + 2;
    while (j < n && tensors[j] == tensors[i] && sizes[j] == sizes[i] && offsets[j] == offsets[i] + (j - i) * *stride_tensor &&
           data_offsets[j] == data_offsets[i] + (j - i) * *stride_data) {
        j++;
    }
    return j - i;
}
