// fork: matrix split of our own. A graph's matrices are cut over several cards, every card computes its rows at the same time, and what the cards add up
// to is summed where the rows meet again. Functions only: no device, no backend and no buffer type stand between the planner and the cards. The planner
// orders (through `leaf`) how each weight and KV tensor is cut; the cut of every other tensor of a graph follows from that by the rule of its operation.
//
//   ggml_msplit_cut    a graph in, one graph per card and the places of the sums out; the cards' memory for it comes from each card's own buffer type
//   ggml_msplit_run    inputs go up, every card's piece is launched, the sums are made between the pieces, the results come to host memory
//
// Where a tensor's values lie:
//   weights, KV   in parts the caller made (`part`): the planner's rows of each card
//   graph nodes   in each card's memory of this object, sized for the card's own rows, or where the caller places them (ggml_msplit_place)
//   inputs        in host memory of this object (the caller writes them there as it does for any graph), sent to every card at each run
//   results       gathered into host memory of this object at the end of a run: read them like any host tensor
#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ggml_backend_meta_split_state ggml_msplit_state;   // the axis a tensor is cut on and how much of it each card holds (ggml-backend.h)

// the planner's order for a weight or a KV tensor. Axis UNKNOWN: not cut, the same on every card
typedef ggml_msplit_state (*ggml_msplit_leaf_t)(const struct ggml_tensor * t, void * ud);
// card j's part of such a tensor, its values in place. A part cut on axis 0 may have the whole tensor's nb[1] and up: its rows then lie as far apart as the whole ones.
// Null: none was made; the tensor is then sent from the host at every run (its buffer must be a host's)
typedef struct ggml_tensor * (*ggml_msplit_part_t)(const struct ggml_tensor * t, size_t card, void * ud);

struct ggml_msplit;

// cards: the backends that compute, in the order of the cuts' entries; host: the backend of what stays on the host (a weight in RAM and what is made of it)
GGML_API struct ggml_msplit * ggml_msplit_new(ggml_backend_t * cards, size_t n_cards, ggml_backend_t host, ggml_msplit_leaf_t leaf, ggml_msplit_part_t part, void * ud);
GGML_API void                 ggml_msplit_free(struct ggml_msplit * m);

// cuts gf for the cards and takes the memory. After it the graph's inputs can be written and ggml_msplit_run can be called, any number of times.
// False: the cards did not give the memory; nothing of gf is changed that a run of it elsewhere would see
GGML_API bool             ggml_msplit_cut(struct ggml_msplit * m, struct ggml_cgraph * gf);
// where a card's nodes lie from the next cut on: in buf from off, at most cap bytes (the planner's pool). Null: memory of this object again
GGML_API void ggml_msplit_place(struct ggml_msplit * m, size_t card, ggml_backend_buffer_t buf, size_t off, size_t cap);
// on: a weight in host memory that has no part on the cards (`part` gives null) waits there: each card gets its rows or columns of it right before the piece of
// the graph that reads them, and their place on the card is free again behind their last reader. For a network larger than the cards together. From the next cut on
GGML_API void   ggml_msplit_late(struct ggml_msplit * m, bool on);
// on (the default): such parts go up on a queue of their own while the piece before theirs computes, where the cards have events. From the next cut on
GGML_API void   ggml_msplit_late_ahead(struct ggml_msplit * m, bool on);
// the card whose memory did not hold the graph cut last, or held it only without the parts that go up ahead; -1: none
GGML_API int    ggml_msplit_short(const struct ggml_msplit * m);
// fills card j's part p of the whole tensor t in host memory, cut as st says; the card's queue does it
GGML_API void   ggml_msplit_send_part(struct ggml_msplit * m, size_t card, const struct ggml_tensor * t, struct ggml_tensor * p, const ggml_msplit_state * st);
GGML_API size_t ggml_msplit_late_bytes(const struct ggml_msplit * m, size_t card);   // sent to the card at each run of the graph cut last
// of the graph cut last: the bytes a card's nodes and the sums take, from the place's start, and the bytes the card's kernels take beside them
GGML_API size_t ggml_msplit_peak   (const struct ggml_msplit * m, size_t card);
GGML_API size_t ggml_msplit_scratch(const struct ggml_msplit * m, size_t card);
// runs the graph cut last. It returns when every card has ended and the results (the nodes with the output flag) lie in host memory
GGML_API enum ggml_status ggml_msplit_run(struct ggml_msplit * m);

// the shape of card j's part of t under the cut st, as a new tensor of ctx without memory (views: a view of what view_src's part is must be made by the caller)
GGML_API struct ggml_tensor * ggml_msplit_part_shape(struct ggml_context * ctx, const struct ggml_tensor * t, const ggml_msplit_state * st, size_t n_cards, size_t j);

// what the run before took: pieces and sums of the graph, and per card the seconds it computed, waited for the other cards' part of a sum, and summed
GGML_API int  ggml_msplit_n_pieces(const struct ggml_msplit * m);
GGML_API int  ggml_msplit_n_sums(const struct ggml_msplit * m);
GGML_API size_t ggml_msplit_sum_bytes(const struct ggml_msplit * m);   // of all sums of the graph cut last: what each card gives to the others

#ifdef __cplusplus
}
#endif
