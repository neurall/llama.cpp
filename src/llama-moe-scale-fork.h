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
    ggml_tensor * s = pin(ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, w_s, 1, w_s->ne[0], 1), 1, w_s->ne[0], ids->ne[1], 1));
    return pin(ggml_mul(ctx, m, pin(ggml_get_rows(ctx, s, ids))));
}
