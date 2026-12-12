#pragma once
// fork: the lazily paged layer-input buffer (output_reserve, embeddings_layer_inp_last): only the last `last` rows of each ubatch are written, at that
// ubatch's own rows (extract_layer_inputs), so the pages a batch touches are those rows only. The RAM pool is asked for these bytes, not the whole
// reserve (bug-log 63: DeepSeek-V4.1 + DSpark reserved 3.75 GiB for 16384 rows a layer, the draft reads 129 a ubatch; INV pool-owner failed every cell)
#include <cstddef>
#include <cstdint>

static inline size_t llama_layer_inp_touched_floats_fork(size_t float_count, uint32_t n_batch, uint32_t n_ubatch, uint32_t last) {
    if (float_count == 0 || n_batch == 0) { return 0; }
    if (n_ubatch == 0 || n_ubatch > n_batch) { n_ubatch = n_batch; }
    const size_t row_floats = float_count / n_batch;                       // every layer's row together
    const size_t ubatches   = ((size_t) n_batch + n_ubatch - 1) / n_ubatch;
    size_t rows = last == 0 ? n_batch : ubatches * (size_t) (last < n_ubatch ? last : n_ubatch);
    if (rows > n_batch) { rows = n_batch; }
    return rows * row_floats;
}
