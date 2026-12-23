#pragma once
// fork: the lazily paged layer-input buffer (output_reserve, embeddings_layer_inp_last): only the last `last` rows of each ubatch are written, at that
// ubatch's own rows (extract_layer_inputs), so the pages a batch touches are those rows only. The RAM pool is asked for these bytes, not the whole
// reserve (bug-log 63: DeepSeek-V4.1 + DSpark reserved 3.75 GiB for 16384 rows a layer, the draft reads 129 a ubatch; INV pool-owner failed every cell)
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

static inline size_t llama_layer_inp_touched_floats_fork(size_t float_count, uint32_t n_batch, uint32_t n_ubatch, uint32_t last) {
    if (float_count == 0 || n_batch == 0) { return 0; }
    if (n_ubatch == 0 || n_ubatch > n_batch) { n_ubatch = n_batch; }
    const size_t row_floats = float_count / n_batch;                       // every layer's row together
    const size_t ubatches   = ((size_t) n_batch + n_ubatch - 1) / n_ubatch;
    size_t rows = last == 0 ? n_batch : ubatches * (size_t) (last < n_ubatch ? last : n_ubatch);
    if (rows > n_batch) { rows = n_batch; }
    return rows * row_floats;
}

// Does a pass (rows row0 .. row0 + n_pass - 1 of a call of n_all) hold a row the draft reads, one of the last `last` rows of its sequence? With one sequence in the
// call those are the call's last rows, and no other pass leaves the card. Several sequences: their last rows may lie anywhere, every pass counts.
// (Muse Glimmer 12.7k on one card: 1.7 GB of rows left the card for the 2048 the draft reads, 1302 against 1440 prompt tokens/s, 2026-12-23)
static inline bool llama_layer_inp_pass_read_fork(bool one_seq, size_t row0, size_t n_pass, size_t n_all, uint32_t last) {
    return !one_seq || last == 0 || row0 + n_pass + last > n_all;
}

// Under the micro-batch pipeline a pass's layer inputs go to a pinned slot first and to their rows of the pageable buffer later. A copy from a card straight into
// pageable memory blocks the thread until the pass is done, so the next pass started only then and the cards took turns (Muse Glimmer + its DFlash draft on two
// cards, 12.7k prompt: passes of 350 ms against 175 ms without the draft, 2026-12-23). One slot per pass the pipeline holds, used in turn. The oldest slot is
// emptied first, so where two passes wrote the same rows the later one stays.
struct llama_layer_inp_slots_fork {
    struct piece { const float * src; float * dst; size_t n; };
    std::vector<std::vector<piece>> slot;
    size_t next = 0;   // the slot the next pass takes: the oldest one
    template <class W> void empty(size_t i, W && wait) {   // wait(i): the cards' copies into slot i are done
        if (slot[i].empty()) { return; }
        wait(i);
        for (const piece & p : slot[i]) { std::memcpy(p.dst, p.src, p.n * sizeof(float)); }
        slot[i].clear();
    }
    template <class W> void empty_all(W && wait) { for (size_t k = 0; k < slot.size(); ++k) { empty((next + k) % slot.size(), wait); } }
    template <class W> size_t take(W && wait) { const size_t i = next; empty(i, wait); next = (i + 1) % slot.size(); return i; }
};
