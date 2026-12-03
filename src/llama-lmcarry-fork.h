#pragma once

// fork (layer-major prompt, fork/docs/layer-major-prompt.md): rows a later layer group reads from an earlier group's graph, carried beside the residual state
// rows (GLM5-Next: the indexer picks of a full-indexer layer, read by the shared-indexer layers after it). Each graph is one group, so what a layer reads from
// an earlier one is an output there, host rows between the groups, an input here. Pure logic (no ggml): tests/test-lmcarry-fork.cpp.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// the call's carried rows by name: row_b bytes a token at most (a pass may write fewer, a reader of the same pass reads the same count from the same offset)
struct lm_carry_store_fork {
    struct slot { std::string name; size_t row_b = 0; bool written = false; std::vector<uint8_t> rows; };
    std::vector<slot> slots;
    int64_t n_tokens = 0;   // the call's tokens, 0: no layer-major call
    int64_t t0       = 0;   // the current pass's first token in the call

    void begin(int64_t n) { n_tokens = n; t0 = 0; for (auto & s : slots) { s.row_b = 0; s.written = false; } }   // the buffers stay for the next call

    // the current pass's rows of name; nullptr outside a call, past its tokens, on another width than the call's first, or on a read before any write
    uint8_t * rows(const char * name, size_t row_b, bool write) {
        if (n_tokens <= 0 || t0 < 0 || t0 >= n_tokens || row_b == 0) { return nullptr; }
        slot * s = nullptr;
        for (auto & x : slots) { if (x.name == name) { s = &x; break; } }
        if (!s) { slots.push_back({}); s = &slots.back(); s->name = name; }
        if (s->row_b == 0) {
            if (!write) { return nullptr; }
            s->row_b = row_b;
            if (s->rows.size() < (size_t) n_tokens * row_b) { s->rows.resize((size_t) n_tokens * row_b); }   // once a call: async copies target it
        }
        if (s->row_b != row_b || (!write && !s->written)) { return nullptr; }
        s->written = s->written || write;
        return s->rows.data() + (size_t) t0 * row_b;
    }
};

// src[il]: the layer whose value layer il reads (< 0: none, il: it computes it itself). A group [lo, hi) reads carried rows when one of its layers reads a
// layer before lo; layer j's value leaves its group [.., hi) when a layer from hi on reads it
static inline bool lm_carry_in_fork(const std::vector<int> & src, int lo, int hi) {
    for (int il = lo; il < hi && il < (int) src.size(); ++il) { if (src[il] >= 0 && src[il] < lo) { return true; } }
    return false;
}
static inline bool lm_carry_out_fork(const std::vector<int> & src, int j, int hi) {
    for (int il = hi; il < (int) src.size(); ++il) { if (src[il] == j) { return true; } }
    return false;
}

// residual checkpoints banked every bs layers (Kimi K3.1 attn_res.block_size): layer il banks its input when il % bs == 0. The checkpoints the layers before il
// banked, so: the attention mix of layer il reads lm_ckpt_before_fork(il), its FFN mix lm_ckpt_before_fork(il + 1), the head lm_ckpt_before_fork(n_layer); a
// group [lo, hi) reads [0, before(lo)) as carried rows and writes [before(lo), before(hi)) for the groups after it. bs 0: no checkpoints
static inline int lm_ckpt_before_fork(int il, int bs) { return bs > 0 && il > 0 ? (il + bs - 1) / bs : 0; }
