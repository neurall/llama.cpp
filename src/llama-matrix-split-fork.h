#pragma once
// fork: matrix split by pass (user 2026-12-25: "prompt pipelined and decode dense split", "planner will decide and split matrices, distribute and collect and merge").
//
// A model whose layers lie whole on their cards sends a prompt through them card after card, several passes at once. One token of an answer then keeps one card
// at work and the others waiting. Here every matrix also lies in parts on all cards: a call of the answer runs on the parts, all cards work on the same token.
// The planner picks per call and uses two functions: matrix_split_fork (from the next pass on every matrix, and the KV, in parts) and matrix_merge_fork (whole layers
// again). A change of mode moves the KV rows in use between their two places; the weights stay in both. What a card holds twice: nothing it can read in place
// (the rows of a whole matrix are the part), so about half the weights come on top.
//
// The model's and the cache's tensors stay the same objects: a mode is where they point (data, buffer), so the graphs, the state files and the server know nothing of it.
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
    ggml_backend_sched_ptr &                        sched;      // the scheduler and the graphs of the mode in force: each mode keeps its own
    llm_graph_result_ptr *                          res;        // [2]
    llm_graph_result *&                             active;
    size_t                                          max_nodes;
    bool                                            op_offload;
};

// true: the calls from here on run on the parts. fresh: their scheduler or their KV is new, the caller reserves a graph. false: whole layers stay (no room, a memory
// or a card that cannot: said once in the log)
bool matrix_split_fork(matrix_split_ctx & c, bool & fresh);
void matrix_merge_fork(matrix_split_ctx & c);
// the scheduler of the whole layers, in force (now) or put away while the parts run: who asks about one card's memory asks this one
ggml_backend_sched_t matrix_split_whole_sched_fork(const void * key, ggml_backend_sched_t now);
bool matrix_split_on_fork(const void * key);        // is the context on the parts now
void matrix_split_drop_kv_fork(matrix_split_ctx & c);   // whole layers, and the KV's parts go: the memory is about to be made again
void matrix_split_free_fork(matrix_split_ctx & c);      // the context ends
