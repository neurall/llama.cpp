#pragma once
// fork: a per-expert scale (NVFP4's second scale, llama_model::get_w_scale: F32 [n_expert]) on the products m [n, n_used, n_tokens] of an expert matmul,
// gathered by the picks' EXPERT ids [n_used, n_tokens]: the ops of build_lora_mm_id. The chains over the expert cache's blocks read the blocks by slot ids,
// and a slot says only where a block is, so each of them applies this to its up, gate and down products. The stream's part chain (build_moe_ffn, cs_chain)
// did not: Inkling 2 Mini at 8 GB read every 12k prompt as garbage, its experts' products about 1e4 too large in every stream pass (2026-11-26).
// pin: the placement of each new op (the stream's parts pin every op to their card). test: tests/test-moe-scale-fork.cpp
#include "ggml.h"

template <typename Pin>
static inline ggml_tensor * moe_expert_scale_fork(ggml_context * ctx, ggml_tensor * m, ggml_tensor * w_s, ggml_tensor * ids, Pin pin) {
    if (!w_s) { return m; }
    ggml_tensor * r = ggml_reshape_3d(ctx, w_s, 1, w_s->ne[0], 1);
    // one token (decode): the reshape is already the gather's shape, a repeat would be a copy kernel per product (Inkling 2 one card: 44 a token, 81 us)
    ggml_tensor * s = ids->ne[1] == 1 ? r : pin(ggml_repeat_4d(ctx, r, 1, w_s->ne[0], ids->ne[1], 1));
    return pin(ggml_mul(ctx, m, pin(ggml_get_rows(ctx, s, ids))));
}

// the expert product under such a scale (this file's multiply, or build_lora_mm_id's: mul(mm, get_rows(...))), else t: the node the expert cache's host
// fields belong on (the skip table src[3] with its cache-absent slot, the predictor src[4], the router probabilities src[6], the CPU placement). Set on the scale's
// multiply, the host product of Inkling 2's NVFP4 layers had no table: the CPU computed every pick, the card's picks too, and the merge with the card's
// chain counted those twice (the decode chain: small prompt calls such as a 12k prompt's last 4 tokens, decode with --moe bell=0; 2026-11-26).
// test: tests/test-moe-scale-fork.cpp
static inline ggml_tensor * moe_scaled_product_fork(ggml_tensor * t) {
    return t && t->op == GGML_OP_MUL && t->src[0] && t->src[0]->op == GGML_OP_MUL_MAT_ID && t->src[1] && t->src[1]->op == GGML_OP_GET_ROWS ? t->src[0] : t;
}
