#pragma once
// fork: matrix split by pass (user 2026-12-25: "prompt pipelined and decode dense split", "planner will decide and split matrices, distribute and collect and merge").
//
// A model whose layers lie whole on their cards sends a prompt through them card after card, several passes at once. One token of an answer then keeps one card
// at work and the others waiting. Here every matrix also lies in parts on all cards: a call of the answer runs on the parts, all cards work on the same token.
// The planner picks per call and uses two functions: matrix_split_fork (from the next pass on every matrix, and the KV, in parts) and matrix_merge_fork (whole layers
// again). A change of mode moves the KV rows in use between their two places. The weights stay in both where the cards have the room: what a card holds twice is
// what it cannot read in place (the rows of a whole matrix are the part), about half the weights. Without that room the cards exchange the parts of twin layers, so
// every part lies in the memory of a whole matrix and nothing is held twice (llama-halves-fork.h); a change of mode then moves the weights too.
//
// The parts lie in plain buffers of each card, taken from its pool. A pass on the parts is not placed and run by the scheduler: its graph is cut over the cards
// (matrix_split_cut_fork) and run there with the sums between the cards (matrix_split_run_fork), by the functions of ggml/src/ggml-matrix-split-fork.h. No device
// stands between: the cards are the context's own backends.
//
// The model's and the cache's tensors stay the same objects on their whole places. While the parts run, the KV's whole place is stale: who reads the KV outside a
// graph merges first.
#include "ggml-cpp.h"
#include "llama-graph.h"
#include "llama-passplan-fork.h"

#include <cstdint>
#include <string>
#include <vector>

struct llama_model;
struct llama_memory_i;

// what a context lends for a change of mode
struct matrix_split_ctx {
    const void *                                    key;        // the context
    const llama_model &                             model;
    llama_memory_i *                                memory;
    const std::vector<ggml_backend_t> &             backends;   // one a card and the CPU's
    const std::vector<ggml_backend_buffer_type_t> & bufts;
    ggml_backend_sched_ptr &                        sched;      // the scheduler of the whole layers
    llm_graph_result_ptr *                          res;        // [2]: the graphs of the mode in force, each mode keeps its own
    llm_graph_result *&                             active;
    size_t                                          max_nodes;
    bool                                            op_offload;
};

// true: the calls from here on run on the parts. fresh: the KV's parts are new. false: whole layers stay (no room, a memory or a card that cannot: said once
// in the log)
bool matrix_split_fork(matrix_split_ctx & c, bool & fresh);
// weights: for a pass on whole layers. false: only the KV comes back, for who reads it outside a graph
void matrix_merge_fork(matrix_split_ctx & c, bool weights);
bool matrix_split_on_fork(const void * key);        // is the context on the parts now
// The graph of the coming pass, by its shape (rows, and what else its graph was built for): a draft's rounds change their rows all the time, and every cut is kept
// for the next round of its shape. cur is the context's current graph of this kind (o), active the one that may run again
void matrix_split_pick_fork(const void * key, int o, const std::array<int64_t, 3> & shape, llm_graph_result_ptr & cur, llm_graph_result *& active);
// A draft whose own graph reads the KV of layer il of the context key, on that layer's card. From the next change to the parts on, the attention of that layer lies
// whole on its card: its KV's part is the KV itself, so the draft reads what the parts wrote. il < 0: the draft is gone
void matrix_split_draft_reads_fork(const void * key, int il);
// a pass on the parts: its graph cut over the cards (per-card graphs, their memory, the places of the sums), then run. A graph cut once runs again without a cut
bool        matrix_split_cut_fork(const void * key, ggml_cgraph * gf);
bool        matrix_split_cut_has_fork(const void * key, const ggml_cgraph * gf);    // is this graph's cut in force
void        matrix_split_cut_drop_fork(const void * key, const ggml_cgraph * gf);   // the graph was built again for whole layers
ggml_status matrix_split_run_fork(const void * key, const ggml_cgraph * gf);
void matrix_split_drop_kv_fork(matrix_split_ctx & c);   // whole layers, and the KV's parts go: the memory is about to be made again
void matrix_split_free_fork(matrix_split_ctx & c);      // the context ends
