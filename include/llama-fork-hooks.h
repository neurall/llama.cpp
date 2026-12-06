#pragma once
// fork: points in a request that libllama cannot see itself, called by the server. A header of its own (not llama.h): adding a hook recompiles only
// the files that include it.
#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

// a request starts (a slot takes a task): the next decode call is its prompt's first, however short (--moe dynhot looks up its topic there). prompt: the
// tokens the topic's key pools, own_text = the request's own text (a chat request's user input, the template left out), else its whole prompt; the server's
// prompt cache may decode only the prompt's tail, so the key never comes from the decoded call alone
LLAMA_API void llama_moe_request_begin_fork(const int32_t * prompt, int32_t n_prompt, bool own_text);

// a request is over (its final response is being sent): the MoE cache writes its per-request files (--moe expids: <state dir>/hotmap/<model>.expids)
LLAMA_API void llama_moe_request_end_fork(void);

// the prompt call being decoded now is followed only by the context checkpoint's tail of n tokens (upstream #20288): with --moe tail-refill=1 the MoE cache
// gives back what the big pass borrowed and refills it right after this call, so the tail and the first decode steps find their experts
LLAMA_API void llama_moe_prompt_tail_fork(int32_t n);

// the pass size for the n prompt tokens a request still has before its checkpoint tail: equal passes under what every card's expert pool can lend at the
// request's last cells (cells_end), at most ub. The server cuts its checkpoint one such pass before the tail. 0: no expert pool, or --moe request-pass=0
LLAMA_API int32_t llama_moe_request_pass_fork(int32_t n, int32_t cells_end, int32_t ub);


// The target's h_nextn device rows keep the last n_rows of each decode call (an MTP draft that keeps that many prompt rows); 0: every row (n_batch).
// Turns the device rows on; returns the first row the caller owns (row base + s for seq s), -1 when the rows cannot be on the device.
LLAMA_API int64_t llama_set_embeddings_nextn_tail_fork(struct llama_context * ctx, int32_t n_rows);
// fork (layer-major prompt): whether the builders of this architecture (general.architecture) run the prompt layer by layer, so a call should carry the
// whole prompt (common.cpp sizes n_batch, the server cuts no checkpoint pass before the tail). One list, in llama-arch.cpp
LLAMA_API bool llama_arch_layer_major_fork(const char * arch_name);

// The most tokens one decode call can ring a MoE layer's bell with (one exchange a layer, ggml-bell-fork.h): a verify call longer than this takes the
// scheduler's host steps in every layer. An MTP draft deeper than this - 1 verifies slowly.
LLAMA_API int32_t llama_bell_max_tok_fork(const struct llama_context * ctx);

#ifdef __cplusplus
}
#endif
