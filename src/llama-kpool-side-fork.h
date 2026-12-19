#pragma once
// fork: the pools of the last set_input_kpool call (same thread), for a model that keeps its pooled keys in the cache rows (hy_v4_flash), and the epoch
// a pool layout change bumps (a removal inside a sequence, a position shift, a copy between sequences, a state load): then every pool is pooled again
#include <atomic>
#include <cstdint>
#include <vector>

struct llama_kv_kpool_side {
    std::vector<int32_t> idxs;      // kpool members of each real pool
    std::vector<int32_t> first;     // first member of each real pool
    std::vector<int32_t> pos;       // pool_pos as set (planar, n_pool a plane)
    std::vector<uint8_t> touched;   // the pool holds a token of this ubatch
    int64_t  n_pool   = 0;          // the graph's pool count (pos planes)
    uint32_t kpool    = 0;
    int32_t  tok_cell = 0;          // a cell of this ubatch
};

llama_kv_kpool_side & llama_kv_kpool_side_fork();
std::atomic<uint32_t> & llama_kv_kpool_epoch_fork();

// the pools to pool again this ubatch: every pool after a layout change, else the pools that hold a token of the ubatch
static inline std::vector<int32_t> kpool_new_list(const std::vector<uint8_t> & touched, bool all) {
    std::vector<int32_t> r;
    for (size_t k = 0; k < touched.size(); ++k) { if (all || touched[k]) { r.push_back((int32_t) k); } }
    return r;
}
