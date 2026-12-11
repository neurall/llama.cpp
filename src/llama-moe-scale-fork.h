#pragma once
// fork: a per-expert scale (NVFP4's second scale, llama_model::w_scales; F32 [1], [n_expert] or [n_out, n_expert]) on the products m [n, n_used, n_tokens] of an expert matmul,
// gathered by the picks' EXPERT ids [n_used, n_tokens]: the ops of build_lora_mm_id. The chains over the expert cache's blocks read the blocks by slot ids,
// and a slot says only where a block is, so each of them applies this to its up, gate and down products. The stream's part chain (build_moe_ffn, cs_chain)
// did not: Inkling 2 Mini at 8 GB read every 12k prompt as garbage, its experts' products about 1e4 too large in every stream pass (2026-11-26).
// pin: the placement of each new op (the stream's parts pin every op to their card). test: tests/test-moe-scale-fork.cpp
#include "ggml.h"

// The expert matmul whose weight scale the caller multiplies in after it (moe_expert_scale_fork). Upstream scales in the op (ggml_mul_mat_id_ext, gathered by
// src[2]), but the cache's products hold card blocks in src[2], not expert ids; and its ggml_mul_mat_id aborts on a weight type that needs a scale (NVFP4,
// F8_E4M3: every such MoE at its first graph). So the op is made by the _ext constructor with a placeholder scale, then dropped: never a source, never read.
static inline ggml_tensor * moe_mul_mat_id_fork(ggml_context * ctx, ggml_tensor * as, ggml_tensor * b, ggml_tensor * ids) {
    if (!ggml_needs_scale(as->type)) {
        return ggml_mul_mat_id(ctx, as, b, ids);
    }
    ggml_tensor * t = ggml_mul_mat_id_ext(ctx, as, b, ids, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1), nullptr);
    t->src[3] = nullptr;   // op-slot: upstream (its weight scale, ggml_get_src_scale): empty, no scale pass
    return t;
}

// The scale's shapes (upstream's loader, llama_weight_scales, takes any of them): [1] one for the tensor, [n_expert] one per expert, [n_out, n_expert] one per
// output channel and expert (gathered over the flat picks: a repeat over the tokens would copy n_out * n_expert floats a token).
template <typename Pin>
static inline ggml_tensor * moe_expert_scale_fork(ggml_context * ctx, ggml_tensor * m, ggml_tensor * w_s, ggml_tensor * ids, Pin pin) {
    if (!w_s) { return m; }
    if (ggml_nelements(w_s) == 1) {
        return pin(ggml_mul(ctx, m, w_s));
    }
    if (w_s->ne[1] > 1) {
        GGML_ASSERT(w_s->ne[0] == m->ne[0] && w_s->ne[2] == 1 && w_s->ne[3] == 1);
        ggml_tensor * flat = ggml_reshape_1d(ctx, ggml_is_contiguous(ids) ? ids : pin(ggml_cont(ctx, ids)), ggml_nelements(ids));
        ggml_tensor * g    = pin(ggml_get_rows(ctx, w_s, flat));   // [n_out, n_used * n_tokens]
        return pin(ggml_mul(ctx, m, ggml_reshape_3d(ctx, g, w_s->ne[0], ids->ne[0], ids->ne[1])));
    }
    ggml_tensor * r = ggml_reshape_3d(ctx, w_s, 1, w_s->ne[0], 1);
    // one token (decode): the reshape is already the gather's shape, a repeat would be a copy kernel per product (Inkling 2 one card: 44 a token, 81 us)
    ggml_tensor * s = ids->ne[1] == 1 ? r : pin(ggml_repeat_4d(ctx, r, 1, w_s->ne[0], ids->ne[1], 1));
    return pin(ggml_mul(ctx, m, pin(ggml_get_rows(ctx, s, ids))));
}

// the expert product under such a scale (this file's multiply, or build_lora_mm_id's: mul(mm, get_rows(...))), else t: the node the expert cache's host
// fields belong on (the skip table with its cache-absent slot, the predictor, the router probabilities: GGML_FORK_MMID_SRC_*, the CPU placement). Set on the scale's
// multiply, the host product of Inkling 2's NVFP4 layers had no table: the CPU computed every pick, the card's picks too, and the merge with the card's
// chain counted those twice (the decode chain: small prompt calls such as a 12k prompt's last 4 tokens, decode with --moe bell=0; 2026-11-26).
// test: tests/test-moe-scale-fork.cpp
static inline ggml_tensor * moe_scaled_product_fork(ggml_tensor * t) {
    const ggml_tensor * f = t && t->op == GGML_OP_MUL && t->src[0] && t->src[0]->op == GGML_OP_MUL_MAT_ID ? t->src[1] : nullptr;
    const bool scale = f && (f->op == GGML_OP_GET_ROWS || ggml_nelements(f) == 1 ||    // per expert; one for the tensor
                             (f->op == GGML_OP_RESHAPE && f->src[0] && f->src[0]->op == GGML_OP_GET_ROWS));   // per channel and expert
    return scale ? t->src[0] : t;
}
