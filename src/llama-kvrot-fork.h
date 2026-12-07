#pragma once
// fork: when a KV row is stored rotated (Hadamard), who rotates it and who turns it back. One set of rules for the three places that must agree
// (bug-log class kv-type-change, entry 16: a DeepSeek 4 compressed cache got the tier rotation, its reader never turned rows back, q8_0 -> f16 in place
// at request 2 gave NaN). Pure functions: tests/test-kvrot-fork.cpp runs every cache kind through type changes and appends.
//
//   writer  : the graph rotates a new row before the store when kvrot_stored_rotated(type now)          (llama_kv_cache::get_k_rot / get_v_rot)
//   reader  : the graph turns a read row back when kvrot_stored_rotated(type now) and the reader honors it  (same tensors; a reader that ignores them must say so)
//   convert : an in-place type change rotates a row when kvrot_convert_rotates(old, new)               (kv_convert_run, kv_cv_rot)
//
// base: the cache always rotates (upstream attention rotation, n_rot_k / n_rot_v: every type). tier: the cache rotates only while quantized (n_rot_*_tier).

// the tier rotation is on for a cache only when the in-place conversion can run (kv_tail), it is asked for, the attention rotation is not off, the cache
// is not an indexer's (its kernels read their own layout), and every reader of the cache turns rows back by the cache's rotation tensors
static inline bool kvrot_tier_on(bool kv_tail, bool tier_opt, bool attn_rot_disable, bool idx_cache, bool readers_honor_rot) {
    return kv_tail && tier_opt && !attn_rot_disable && !idx_cache && readers_honor_rot;
}

// a row of this type sits rotated in the cache
static inline bool kvrot_stored_rotated(bool base, bool tier, bool quantized) {
    return base || (tier && quantized);
}

// an in-place change from a type to another rotates the row (the Hadamard used is its own inverse: the same product turns it back)
static inline bool kvrot_convert_rotates(bool base, bool tier, bool q_old, bool q_new) {
    return kvrot_stored_rotated(base, tier, q_old) != kvrot_stored_rotated(base, tier, q_new);
}
