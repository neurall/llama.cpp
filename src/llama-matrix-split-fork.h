#pragma once
// fork: matrix split by pass (user 2026-12-25: "prompt pipelined and decode dense split", "planner will decide and split matrices, distribute and collect and merge").
//
// A model whose layers lie whole on their cards sends a prompt through them card after card, several passes at once. One token of an answer then keeps one card
// at work and the others waiting. Here a call of the answer runs on parts of every matrix, one on each card, all cards work on the same token.
// The planner picks per call and uses two functions: matrix_split_fork (from the next pass on every matrix, and the KV, in parts) and matrix_merge_fork (whole layers
// again). A layer lies on the cards whole or in parts, never both: the cards exchange the parts of twin layers, so every part lies in the memory of a whole matrix
// (llama-halves-fork.h). A layer without a twin on the other cards stays whole. Beside the whole matrices lies only what cannot change places (matrices cut inside
// blocks, the states of recurrent layers, the output matrix).
//
// The KV stays where the pool has it, its halves change places in its rows, and follows it when the pool moves it. A pass on the parts is not placed and run by the
// scheduler: its graph is cut over the cards (matrix_split_cut_fork), lies where the pool lends to every graph, and runs there with the sums between the cards
// (matrix_split_run_fork), by the functions of ggml/src/ggml-matrix-split-fork.h. No device stands between: the cards are the context's own backends.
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

// where the nodes of a cut graph go on a card: into the pool, buf from off on, at most cap bytes
struct matrix_split_place { ggml_backend_dev_t dev; ggml_backend_buffer_t buf; size_t off, cap; };
// what a cut graph takes there: its tensors and the scratch of its kernels (llama_moe_cache_alias_cut_fork lends both)
struct lend_cut { ggml_backend_dev_t dev; size_t peak, scratch; };

// before the pool takes what the cards have left: what this mode needs beside the whole matrices. Not called: the first call on the parts takes it
void matrix_split_prepare_fork(matrix_split_ctx & c);
// true: the calls from here on run on the parts. fresh: the KV's parts are new. false: whole layers stay (no room, a memory or a card that cannot: said once
// in the log)
bool matrix_split_fork(matrix_split_ctx & c, bool & fresh);
// weights: for a pass on whole layers. false: only the KV comes back, for who reads it outside a graph
void matrix_merge_fork(matrix_split_ctx & c, bool weights);
bool matrix_split_on_fork(const void * key);        // is the context on the parts now
// Does an answer of `tokens` tokens (0: not known) pay for the change of place (msplit_pays)? The start times a token of an answer both ways (matrix_split_time_fork), every change of
// place times itself
bool matrix_split_pays_fork(const void * key, uint32_t tokens);
void matrix_split_time_fork(const void * key, bool parts, double us);
// Every call of the context, before the pick: pos = the KV's length when the call is one token of an answer, else -1. What the tokens of an answer took corrects the start's timing
void matrix_split_call_fork(const void * key, int64_t pos);
// The graph of the coming pass, by its shape (rows, and what else its graph was built for): a draft's rounds change their rows all the time, and every cut is kept
// for the next round of its shape. cur is the context's current graph of this kind (o), active the one that may run again
void matrix_split_pick_fork(const void * key, int o, const std::array<int64_t, 3> & shape, llm_graph_result_ptr & cur, llm_graph_result *& active,
                            uint32_t n_users);   // whose tokens the pass holds: each brings a round of its own
// A draft whose own graph reads the KV of layer il of the context key, on that layer's card. From the next change to the parts on, the attention of that layer lies
// whole on its card: its KV's part is the KV itself, so the draft reads what the parts wrote. il < 0: the draft is gone
void matrix_split_draft_reads_fork(const void * key, int il);
// a pass on the parts: its graph cut over the cards (per-card graphs, their memory, the places of the sums), then run. A graph cut once runs again without a cut.
// pool: empty: every card's own buffer type gives the memory
bool        matrix_split_cut_fork(const void * key, ggml_cgraph * gf, const std::vector<matrix_split_place> & pool);
const std::vector<lend_cut> & matrix_split_need_fork(const void * key, const ggml_cgraph * gf);   // of a graph cut into the pool, by card
bool        matrix_split_cut_has_fork(const void * key, const ggml_cgraph * gf);    // is this graph's cut in force
void        matrix_split_cut_drop_fork(const void * key, const ggml_cgraph * gf);   // the graph was built again for whole layers
ggml_status matrix_split_run_fork(const void * key, const ggml_cgraph * gf);
// whole layers, and the KV's parts go: its tensors are about to change. states: the whole memory is made again, the states of its recurrent layers too
void matrix_split_drop_kv_fork(matrix_split_ctx & c, bool states = true);
void matrix_split_free_fork(matrix_split_ctx & c);      // the context ends
