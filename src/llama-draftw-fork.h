#pragma once
// fork: a draft model's GPU weights on their way into the target's expert pool (src/llama-model.cpp takes them out, src/llama-context.cpp places them)
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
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

// a file with only the MTP layers may leave these out, on every architecture: the draft reads its target's (llama_model_base::create_tensor takes the
// name without a block, draft_borrow_fork in src/llama-context.cpp shares them)
static inline bool llama_mtp_head_reads_target_fork(const char * name) {
    const size_t n = strcspn(name, ".");
    for (const char * own : { "token_embd", "output", "output_norm" }) {
        if (strlen(own) == n && strncmp(name, own, n) == 0) { return true; }
    }
    return false;
}

// --moe draft-type (user 2026-12-23: "maybe if doesnt fit and q8 requant to q3", "requants on the fly"): a draft bigger than its share of the pool is made smaller while
// its weights sit in host memory, from any type to any smaller one ("q8 and q2 were just examples"). least: matrices below this many bits a weight stay (a second rounding costs
// guesses, and a draft with experts can leave its cold ones in RAM instead). K types need no importance matrix.
// The type a weight gets for the picked one, COUNT: it stays as it is. The output layer and ffn_down keep 4 bits, as the Q3_K_M files do
static inline ggml_type llama_draft_requant_type_fork(const ggml_tensor * t, const char * name, ggml_type pick, double least = 0) {
    const size_t n = strlen(name);
    if (pick == GGML_TYPE_COUNT || t->ne[1] < 2 || n < 7 || strcmp(name + n - 7, ".weight") != 0 || strstr(name, "norm") || !ggml_is_contiguous(t)) { return GGML_TYPE_COUNT; }
    if (t->type != GGML_TYPE_F32 && (!ggml_get_type_traits(t->type)->to_float || !(t->type == GGML_TYPE_BF16 || t->type == GGML_TYPE_F16 || ggml_is_quantized(t->type)))) { return GGML_TYPE_COUNT; }
    if ((pick == GGML_TYPE_Q3_K || pick == GGML_TYPE_Q2_K) && (strcmp(name, "output.weight") == 0 || strstr(name, "ffn_down"))) { pick = GGML_TYPE_Q4_K; }
    const double bits = 8.0 * ggml_type_size(t->type) / ggml_blck_size(t->type);
    if (bits < least || t->ne[0] % ggml_blck_size(pick) != 0 || ggml_row_size(pick, t->ne[0]) >= ggml_row_size(t->type, t->ne[0])) { return GGML_TYPE_COUNT; }
    return pick;
}
// the first of `types` whose bytes fit every card's part; the last one when none does; COUNT when the file's own fit. size[k][c]: the draft's bytes on card c as types[k]
static inline ggml_type llama_draft_requant_pick_fork(const std::vector<size_t> & own, const std::vector<size_t> & part, const std::vector<ggml_type> & types,
        const std::vector<std::vector<size_t>> & size) {
    const auto fits = [&](const std::vector<size_t> & s) { for (size_t c = 0; c < s.size(); ++c) { if (s[c] > part[c]) { return false; } } return true; };
    if (fits(own) || types.empty()) { return GGML_TYPE_COUNT; }
    for (size_t k = 0; k < types.size(); ++k) { if (fits(size[k])) { return types[k]; } }
    return size.back() == own ? GGML_TYPE_COUNT : types.back();
}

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

// --moe draft-check=1 (debug): how often a draft uses each of its experts, and the share of picks a cache of fewer slots would hold (least recently used leaves)
struct llama_draft_use_fork {
    std::vector<int64_t> cnt;                  // picks per expert
    std::vector<int32_t> lru;                  // the last used in front
    std::vector<int64_t> depth;                // picks found at this place of `lru`: a cache of S slots holds those below S
    int64_t picks = 0, first = 0;              // first: an expert's first pick, a miss at any size
    void add(int32_t e) {
        if (e < 0) { return; }
        if ((size_t) e >= cnt.size()) { cnt.resize(e + 1); depth.resize(e + 1); }
        cnt[e]++; picks++;
        const auto it = std::find(lru.begin(), lru.end(), e);
        if (it == lru.end()) { first++; } else { depth[it - lru.begin()]++; lru.erase(it); }
        lru.insert(lru.begin(), e);
    }
    int32_t cover(double share) const {        // the fewest experts that make up this share of the picks
        std::vector<int64_t> c = cnt;
        std::sort(c.rbegin(), c.rend());
        int64_t s = 0;
        int32_t n = 0;
        while (n < (int32_t) c.size() && s < share * picks) { s += c[n++]; }
        return n;
    }
    double held(size_t slots) const {          // the share of picks a cache of `slots` holds
        int64_t s = 0;
        for (size_t i = 0; i < std::min(slots, depth.size()); ++i) { s += depth[i]; }
        return picks ? (double) s / picks : 0.0;
    }
};

// a draft file often repeats the target's output layer at another quant. The same weights: the median row cosine of n rows of `ne` floats is near 1 (NemoChonk
// Q6_K against Q8_0: 0.9998; a single row may differ, its token was never trained). The median, so such rows do not decide
static inline double llama_draftw_same_rows_fork(const float * a, const float * b, size_t n, size_t ne) {
    std::vector<double> c;
    for (size_t r = 0; r < n; ++r, a += ne, b += ne) {
        double ab = 0, aa = 0, bb = 0;
        for (size_t i = 0; i < ne; ++i) { ab += (double) a[i] * b[i]; aa += (double) a[i] * a[i]; bb += (double) b[i] * b[i]; }
        c.push_back(aa > 0 && bb > 0 ? ab / std::sqrt(aa * bb) : 0.0);
    }
    if (c.empty()) { return 0.0; }
    std::nth_element(c.begin(), c.begin() + c.size() / 2, c.end());
    return c[c.size() / 2];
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
