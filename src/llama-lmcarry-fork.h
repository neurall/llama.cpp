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
    struct slot {
        std::string name; size_t row_b = 0; bool written = false; std::vector<uint8_t> rows;
        uint8_t * pin = nullptr; size_t pin_b = 0; void * pin_h = nullptr;   // pinned rows (pin_alloc), kept between calls
        uint8_t * mem = nullptr; size_t mem_b = 0; void * mem_h = nullptr;   // pageable rows of the owner's allocator (mem_alloc), when it gives one
        uint8_t * base = nullptr;                                            // this call's rows: pin or rows.data()
    };
    std::vector<slot> slots;
    int64_t n_tokens = 0;   // the call's tokens, 0: no layer-major call
    int64_t t0       = 0;   // the current pass's first token in the call
    // pinned rows (--moe lm-carry-pin, llama-context.cpp sets the hooks: the output card's host buffer type, as the state rows): the copies in and out of the cards
    // at the link's rate and the copies out async. Unset, or an allocation that fails: the vector, CUDA's pageable bounce (Kimi K3.1 12.4k: 143 GB of checkpoint
    // rows a call at 8.6 GB/s). The owner frees them (unpin) before the backend goes, never at static destruction
    void * (*pin_alloc)(size_t bytes, void ** handle) = nullptr;
    void   (*pin_free)(void * handle) = nullptr;
    // every new block asks first (bug-log 30, class pool-owner host side: Kimi K3.1 32k's 8 checkpoint slots, 873 MiB each, were vector resizes the RAM pool never
    // heard of, kept for the context's life, and RAM fell under the floor during the prompt): ask(bytes) before the allocation (the RAM pool gives way), ask_end()
    // after it. mem_alloc / mem_free: the owner's pageable memory (Linux: a mapping of its own, which the pool heap cannot serve from the pool's blocks a second time);
    // unset: the vector. release() frees every block (decode start: decode reads no carried rows)
    size_t (*ask)(size_t bytes, const char * what) = nullptr;
    void   (*ask_end)() = nullptr;
    void * (*mem_alloc)(size_t bytes, void ** handle) = nullptr;
    void   (*mem_free)(void * handle, size_t bytes) = nullptr;

    void begin(int64_t n) { n_tokens = n; t0 = 0; for (auto & s : slots) { s.row_b = 0; s.written = false; s.base = nullptr; } }   // the buffers stay for the next call
    void unpin() { for (auto & s : slots) { if (s.pin_h && pin_free) { pin_free(s.pin_h); } s.pin = nullptr; s.pin_b = 0; s.pin_h = nullptr; s.base = nullptr; } }
    size_t held() const { size_t b = 0; for (const auto & s : slots) { b += s.pin_b + s.mem_b + s.rows.capacity(); } return b; }
    // every block goes (pinned, the owner's, the vector); returns their bytes. The next call's writes allocate again, asking first
    size_t release() {
        size_t b = 0;
        for (auto & s : slots) {
            b += s.pin_b + s.mem_b + s.rows.capacity();
            if (s.pin_h && pin_free) { pin_free(s.pin_h); }
            s.pin = nullptr; s.pin_b = 0; s.pin_h = nullptr;
            if (s.mem_h && mem_free) { mem_free(s.mem_h, s.mem_b); }
            s.mem = nullptr; s.mem_b = 0; s.mem_h = nullptr;
            std::vector<uint8_t>().swap(s.rows);
            s.base = nullptr; s.row_b = 0; s.written = false;
        }
        return b;
    }

    // the current pass's rows of name; nullptr outside a call, past its tokens, on another width than the call's first, or on a read before any write
    uint8_t * rows(const char * name, size_t row_b, bool write) {
        if (n_tokens <= 0 || t0 < 0 || t0 >= n_tokens || row_b == 0) { return nullptr; }
        slot * s = nullptr;
        for (auto & x : slots) { if (x.name == name) { s = &x; break; } }
        if (!s) { slots.push_back({}); s = &slots.back(); s->name = name; }
        if (s->row_b == 0) {
            if (!write) { return nullptr; }
            s->row_b = row_b;
            const size_t need = (size_t) n_tokens * row_b;   // once a call: async copies target it
            s->base = nullptr;
            if (pin_alloc) {
                if (s->pin_b < need) {   // a bigger call: the old block goes first (pinned memory is scarce)
                    if (s->pin_h && pin_free) { pin_free(s->pin_h); }
                    s->pin = nullptr; s->pin_b = 0; s->pin_h = nullptr;
                    void * h = nullptr;
                    if (ask) { ask(need, "carried rows (pinned)"); }
                    if (void * p = pin_alloc(need, &h)) { s->pin = (uint8_t *) p; s->pin_b = need; s->pin_h = h; }
                    if (ask_end) { ask_end(); }
                }
                if (s->pin_b >= need) {   // a pageable copy of an earlier call goes
                    s->base = s->pin; std::vector<uint8_t>().swap(s->rows);
                    if (s->mem_h && mem_free) { mem_free(s->mem_h, s->mem_b); } s->mem = nullptr; s->mem_b = 0; s->mem_h = nullptr;
                }
            }
            if (!s->base && mem_alloc) {
                if (s->mem_b < need) {   // a bigger call: the old block goes first, then the pool is asked for the new one
                    if (s->mem_h && mem_free) { mem_free(s->mem_h, s->mem_b); }
                    s->mem = nullptr; s->mem_b = 0; s->mem_h = nullptr;
                    void * h = nullptr;
                    if (ask) { ask(need, "carried rows"); }
                    if (void * p = mem_alloc(need, &h)) { s->mem = (uint8_t *) p; s->mem_b = need; s->mem_h = h; }
                    if (ask_end) { ask_end(); }
                }
                if (s->mem_b >= need) { s->base = s->mem; std::vector<uint8_t>().swap(s->rows); }
            }
            if (!s->base) {
                if (s->rows.size() < need) {   // the old rows go before the new ones are asked for (nothing of an earlier call is read)
                    std::vector<uint8_t>().swap(s->rows);
                    if (ask) { ask(need, "carried rows"); }
                    s->rows.resize(need);
                    if (ask_end) { ask_end(); }
                }
                s->base = s->rows.data();
            }
        }
        if (s->row_b != row_b || (!write && !s->written)) { return nullptr; }
        s->written = s->written || write;
        return s->base + (size_t) t0 * row_b;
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
