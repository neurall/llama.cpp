#pragma once
// fork: the fork's additions to the ggml API (MoE cache callbacks, the decode bell ops, sparse flash attention, Inkling 2's bias mask).
// Kept out of ggml.h, which every file includes: a change here rebuilds only the files that use these. New fork API goes here.
// Stays in ggml.h: the enum values (GGML_TYPE_TBQ3_0, GGML_OP_MOE_BELL..., GGML_TENSOR_FLAG_FORK_OBS).

#include "ggml.h"

#include <string.h>

#ifdef  __cplusplus
extern "C" {
#endif

    // MoE expert-routing observation callback: invoked by the CPU mul_mat_id
    // with the op's expert-id tensor (I32 [n_expert_used, n_tokens]). Used by
    // the llama MoE expert cache to drive LRU placement decisions. `op` is the
    // mul_mat_id node (src[1]: input activations, GGML_FORK_MMID_SRC_AUX: the cache's next-layer router logits) or NULL.
    typedef void (*ggml_moe_obs_cb_t)(const char * tensor_name, const struct ggml_tensor * ids, const struct ggml_tensor * op, void * ud);
    GGML_API void            ggml_set_moe_obs_callback(ggml_moe_obs_cb_t cb, void * ud);
    GGML_API ggml_moe_obs_cb_t ggml_get_moe_obs_callback(void ** ud);
    // called with busy=1 when the CPU starts a MoE-cache host expert matmul (bytes: expert weights it reads),
    // busy=0 when none runs any more
    typedef void (*ggml_moe_phase_cb_t)(int busy, size_t bytes, void * ud);
    GGML_API void              ggml_set_moe_phase_callback(ggml_moe_phase_cb_t cb, void * ud);
    GGML_API ggml_moe_phase_cb_t ggml_get_moe_phase_callback(void ** ud);

    // fork: the MUL_MAT_ID nodes the observation reads: the gate product (by its weight's name), or a node the graph marked (GGML_TENSOR_FLAG_FORK_OBS)
    static inline bool ggml_fork_obs_node(const struct ggml_tensor * node) {
        return (node->flags & GGML_TENSOR_FLAG_FORK_OBS) || (node->src[0] && strstr(node->src[0]->name, "ffn_gate_exps") != NULL);
    }

    // fork: the K/V length from which a flash attention with n_kv_max uses the sparse gather (0: the backend's own rule). Measured by llama at load:
    // the context where gathering the selected cells beats attending to all of them with a mask
    GGML_API void ggml_flash_attn_ext_set_sparse_min(
            struct ggml_tensor * a,
            int32_t              n_kv_min);

    // fork: the decode bell (ggml/src/ggml-bell-fork.h, fork/docs/decode-doorbell-plan-2026-11-18.md): a MoE cache layer of a decode token meets the host
    // through a block of memory both reach by pointer, without leaving the card's graph.
    // ids:   [n_used, 1] I32, the router's picks      table: I32, n_expert entries: an expert's block on this card, < 0 when it has none
    // x:     [n_embd, 1, 1] F32, the layer input      bell:  the layer's struct ggml_bell
    // res:   [n_used, 1] I32, the block of each pick (-1: none). The picks and their blocks are written into the bell, x too when a pick has no block
    GGML_API struct ggml_tensor * ggml_moe_bell(
            struct ggml_context * ctx,
            struct ggml_tensor  * ids,
            struct ggml_tensor  * table,
            struct ggml_tensor  * x,
            void                * bell);

    // down:  [n_embd, n_used, 1] F32, the card's expert rows    ids, slots: as given to and returned by ggml_moe_bell
    // res:   down, in place: the rows of the picks without a block come from the bell, once the host has written them. Every pick on the card: nothing is
    //        read and nobody is waited for
    // fork: ggml_lightning_indexer over the rows of k [n_embd, n_rows] that rows (I32 [n]) names: out [n, tokens], one stream.
    // The indexer reads the cache rows in place (no gather into an f32 copy; an f16 cache keeps the tensor-core kernel)
    GGML_API struct ggml_tensor * ggml_lightning_indexer_rows(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * weights,
            struct ggml_tensor  * mask,
            struct ggml_tensor  * rows);

    GGML_API struct ggml_tensor * ggml_moe_rows(
            struct ggml_context * ctx,
            struct ggml_tensor  * down,
            struct ggml_tensor  * ids,
            struct ggml_tensor  * slots,
            void                * bell);

    // fork: out[kv, t, h] = table[h, b, t] + mask[kv, t], one plane per head (the relative-position bias of Inkling 2 gathered by distance into a
    // flash-attention mask in one pass), b = d if 0 <= d < n_dist - 1 else n_dist - 1, d = tok_pos[t] - kv_pos[kv] (an empty cell: kv_pos INT32_MAX).
    // table F32 [n_head, n_dist, n_tok], kv_pos I32 [n_kv], tok_pos I32 [n_tok], mask F16/F32 [n_kv, n_tok]; out is type (F16 or F32) [n_kv, n_tok, n_head]
    GGML_API struct ggml_tensor * ggml_rel_bias_mask(
            struct ggml_context * ctx,
            struct ggml_tensor  * table,
            struct ggml_tensor  * kv_pos,
            struct ggml_tensor  * tok_pos,
            struct ggml_tensor  * mask,
            enum ggml_type        type);
#ifdef  __cplusplus
}
#endif
