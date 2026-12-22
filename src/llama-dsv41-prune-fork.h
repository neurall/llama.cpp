#pragma once
// fork: DeepSeek 4.1 prompt pruning (port of upstream efa8709c54, the whole-pass case). The layers after the last one that writes its own KV
// (prune_layer) write nothing later tokens read, so a prompt pass needs them only for tokens within keep_window positions of the sequence's
// output position. A pass with no such token stops after prune_layer.

#include <algorithm>
#include <cstdint>
#include <vector>

// the last layer that is its own KV source, or -1
static inline int dsv41_prune_layer_fork(const int32_t * kv_src, int n_layer) {
    int p = -1;
    for (int il = 0; il < n_layer; ++il) {
        if (kv_src[il] == il) {
            p = il;
        }
    }
    return p;
}

// pruning is allowed when the candidate source and every Engram (PLE) layer come at or before prune_layer and a layer follows it
static inline bool dsv41_prune_allowed_fork(int prune_layer, int n_layer, int cand_src, const std::vector<bool> & ple) {
    if (prune_layer < 0 || prune_layer + 1 >= n_layer || cand_src > prune_layer) {
        return false;
    }
    for (int il = prune_layer + 1; il < n_layer; ++il) {
        if (il < (int) ple.size() && ple[il]) {
            return false;
        }
    }
    return true;
}

// the positions before the output that its upper-layer state depends on: each layer after prune_layer writes its own window KV, so the
// window chains through every one of them (upstream keeps only n_swa + n_rs, which lets the kept tokens read window cells a pruned token never
// wrote); a pass farther away than this leaves the output and every later token exactly as the full graph does
static inline int64_t dsv41_keep_window_fork(int prune_layer, int n_layer, int64_t n_swa, int64_t n_rs) {
    return (int64_t) (n_layer - 1 - prune_layer) * n_swa + n_rs;
}

// true when no token of the pass lies within keep_window of its output position (out_pos[t]: the nearest output position over the token's
// sequences, INT32_MAX for a sequence without one; a token without a known output position is kept)
static inline bool dsv41_pass_skips_upper_fork(const int32_t * pos, const int32_t * out_pos, int n_tokens, int64_t keep_window) {
    for (int t = 0; t < n_tokens; ++t) {
        if (out_pos[t] == INT32_MAX || (int64_t) out_pos[t] - (int64_t) pos[t] < keep_window) {
            return false;
        }
    }
    return n_tokens > 0;
}

// how many rows at the end of the pass the upper layers must run: n_tokens when a kept token is followed by a pruned one (several sequences
// mixed) or nothing is pruned, 0 when the whole pass is pruned; the rows before them are pruned and their upper layers skipped
static inline int dsv41_keep_rows_fork(const int32_t * pos, const int32_t * out_pos, int n_tokens, int64_t keep_window) {
    int first = n_tokens;
    for (int t = 0; t < n_tokens; ++t) {
        const bool keep = out_pos[t] == INT32_MAX || (int64_t) out_pos[t] - (int64_t) pos[t] < keep_window;
        if (keep && first == n_tokens) {
            first = t;
        } else if (!keep && first < n_tokens) {
            return n_tokens;
        }
    }
    return n_tokens - first;
}


// the share of a full pass's layer work a pruned one-card pass of the prompt still does: every layer up to prune_layer on all T rows, the
// layers after it only on the rows within keep_window of the output position out_pos (the rows that pass dsv41_keep_rows_fork keeps for one
// sequence); the split planner prices a one-card pass by it, since a split pass keeps every row
static inline double dsv41_pass_work_share_fork(int prune_layer, int n_layer, int64_t pos0, int64_t T, int64_t out_pos, int64_t keep_window) {
    if (prune_layer < 0 || prune_layer + 1 >= n_layer || T <= 0) {
        return 1.0;
    }
    const int64_t first_kept = out_pos - keep_window + 1;   // a token is kept when out_pos - pos < keep_window
    const int64_t rows = std::min<int64_t>(T, std::max<int64_t>(0, pos0 + T - first_kept));
    return ((double) (prune_layer + 1) + (double) (n_layer - 1 - prune_layer) * (double) rows / (double) T) / (double) n_layer;
}

// the pruning of the loaded DeepSeek 4.1 model (set by its graph, read by the split planner): prune_layer -1 when its graphs do not prune
void llama_dsv41_prune_set_fork(int prune_layer, int n_layer, int64_t keep_window);
bool llama_dsv41_prune_get_fork(int * prune_layer, int * n_layer, int64_t * keep_window);
