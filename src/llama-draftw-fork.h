#pragma once
// fork: a draft model's GPU weights on their way into the target's expert pool (src/llama-model.cpp takes them out, src/llama-context.cpp places them)
#include "ggml-backend.h"
#include <cstdint>
#include <vector>

struct llama_model;
struct llama_dev_weight_fork {
    ggml_tensor *        t   = nullptr;
    ggml_backend_dev_t   dev = nullptr;
    std::vector<uint8_t> data;   // the tensor's bytes until it is placed
};
void llama_model_dev_weights_out_fork(const llama_model & model, std::vector<llama_dev_weight_fork> & out);
void llama_model_own_buffer_fork(const llama_model & model, ggml_backend_buffer_t buf);

// the weights' places one behind the other from `at` on; returns the end. size(i): the bytes tensor i takes in its buffer
template <class F> static size_t llama_draftw_layout_fork(size_t n, size_t align, size_t at, F size, std::vector<size_t> & off) {
    off.assign(n, 0);
    for (size_t i = 0; i < n; ++i) {
        at = (at + align - 1) / align * align;
        off[i] = at;
        at += size(i);
    }
    return at;
}
