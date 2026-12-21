#pragma once
// fork: a draft model's GPU weights on their way into the target's expert pool (src/llama-model.cpp takes them out, src/llama-context.cpp places them)
#include "ggml-backend.h"
#include <cstdint>
#include <cstring>
#include <string>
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

// --moe draft-check=1 (debug): the bytes a card's weight area must hold. The weights are read-only: any other byte is a stray write
#define LLAMA_DRAFTW_POISON 0xA5
struct llama_draftw_part_fork  { size_t at; std::string name; bool gap; };   // from `at` to the next part's start; gap: poison, no weight's bytes
struct llama_draftw_image_fork {
    ggml_backend_dev_t                  dev = nullptr;
    ggml_backend_buffer_t               buf = nullptr;
    std::vector<uint8_t>                img;
    std::vector<llama_draftw_part_fork> parts;
};
struct llama_draftw_diff_fork  { size_t part, lo, hi; };   // the part and its first and last + 1 changed byte, from the area's start

// n weights at off[i], bytes(i) long, room(i) bytes set aside for them (zeros behind the bytes), in an area of W bytes: poison everywhere else, so in front of
// the first weight and behind the last one too
template <class B, class R, class N> static void llama_draftw_image_make_fork(llama_draftw_image_fork & a, const std::vector<size_t> & off, size_t W, B bytes, R room, N name) {
    a.img.assign(W, LLAMA_DRAFTW_POISON);
    a.parts.clear();
    size_t at = 0;
    for (size_t i = 0; i < off.size(); ++i) {
        if (off[i] > at) { a.parts.push_back({ at, i == 0 ? std::string("the left edge") : "the gap in front of " + std::string(name(i)), true }); }
        memset(a.img.data() + off[i], 0, room(i));
        a.parts.push_back({ off[i], name(i), false });
        if (room(i) > bytes(i)) { a.parts.push_back({ off[i] + bytes(i), "the zeros behind " + std::string(name(i)), false }); }
        at = off[i] + room(i);
    }
    if (W > at) { a.parts.push_back({ at, "the right edge", true }); }
}
static inline std::vector<llama_draftw_diff_fork> llama_draftw_diffs_fork(const llama_draftw_image_fork & a, const uint8_t * now) {
    std::vector<llama_draftw_diff_fork> out;
    for (size_t i = 0; i < a.parts.size(); ++i) {
        size_t lo = a.parts[i].at, hi = i + 1 < a.parts.size() ? a.parts[i + 1].at : a.img.size();
        if (memcmp(a.img.data() + lo, now + lo, hi - lo) == 0) { continue; }
        while (a.img[lo] == now[lo]) { lo++; }
        while (a.img[hi - 1] == now[hi - 1]) { hi--; }
        out.push_back({ i, lo, hi });
    }
    return out;
}
