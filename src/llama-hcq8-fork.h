// fork: --moe hc-q8=1: the hyper-connection up/down matrices (Qwen3.8 hc_attn_*, hc_ffn_*, output_hc_*), stored BF16, are converted to Q8_0 at load.
//
// They are read every decode token by float matvecs: on Qwen3.8 IQ3_S 194 of them, 1.27 GB a token (2026-11-19 trace:
// mul_mat_vec_f 3.19 ms a token). As Q8_0 (offline test copy): decode +3.5% (67.9 vs 65.6 t/s), perplexity 1.3913 vs 1.3953 (10 x 1024).
// Only tensors in device buffers: a host buffer may map the file's bytes in place, which then no longer match the tensor. Pure: tests/test-hcq8-fork.cpp.
#pragma once

#include "ggml.h"

#include <cctype>
#include <cstdint>
#include <cstring>

static inline bool llama_hcq8_name_fork(const char * name) {
    const char * hc[] = { "hc_attn_up.weight", "hc_attn_down.weight", "hc_ffn_up.weight", "hc_ffn_down.weight", "output_hc_up.weight", "output_hc_down.weight" };
    const size_t n = strlen(name);
    for (const char * s : hc) {
        const size_t m = strlen(s);
        if (n >= m && strcmp(name + n - m, s) == 0 && (n == m || name[n - m - 1] == '.')) { return true; }
    }
    return false;
}

// convert this tensor? bf16: its type is BF16; ne0: its row length (Q8_0 blocks of 32); host: its buffer is host memory
static inline bool llama_hcq8_wanted_fork(bool on, const char * name, bool bf16, int64_t ne0, bool host) {
    return on && bf16 && !host && ne0 % 32 == 0 && llama_hcq8_name_fork(name);
}

// A vector (norm, bias, a one-row matrix) stored as BF16 becomes F32 at load: no backend adds or multiplies F32 by BF16, and the file did not load
// (the published Ergo DSpark draft, "failed to find a compatible buffer type for tensor conf_proj.bias", 2026-12-23). Not where the file's bytes are mapped in place.
static inline bool llama_bf16_vector_wanted_fork(const ggml_tensor * t, bool host, bool mapped) {
    return t->type == GGML_TYPE_BF16 && ggml_is_vector(t) && !(host && mapped);
}

// fork: --moe dense-q8=1: the dense matrices a file keeps as BF16 (ERNIE 5.5 Flash: 16.5 GiB of attention, shared-expert, latent and output
// matrices, read every decode token) become Q8_0 at load. ERNIE, 2 x 3090 at 280 W, same session (2026-11-29, as a side file): decode 30.1 -> 41.7 o/s
// (the dense reads halve and the freed 6.9 GiB go to the expert cache: hit 88.8 -> 90.2%), perplexity 1.6024 -> 1.6078 (12 x 1024).
// Not the router (ffn_gate_inp: it picks the experts), the indexer, the embeddings or the 3-d MLA k_b/v_b.
static inline bool llama_denseq8_name_fork(const char * name) {
    const char * dense[] = { "attn_q_a.weight", "attn_q_b.weight", "attn_kv.weight", "attn_gate.weight", "attn_output.weight", "attn_output_a.weight",
        "attn_output_b.weight", "attn_compressor_kv.weight", "attn_compressor_gate.weight", "ffn_routed_up.weight", "ffn_routed_down.weight",
        "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight" };
    if (strcmp(name, "output.weight") == 0) { return true; }
    if (strncmp(name, "blk.", 4) != 0) { return false; }
    size_t i = 4;
    while (name[i] >= '0' && name[i] <= '9') { ++i; }
    if (i == 4 || name[i] != '.') { return false; }
    const char * rest = name + i + 1;   // the name after blk.N.: blk.3.indexer.attn_q_b.weight is not attn_q_b
    for (const char * s : dense) {
        if (strcmp(rest, s) == 0) { return true; }
    }
    return false;
}

static inline bool llama_denseq8_wanted_fork(bool on, const char * name, bool bf16, int64_t ne0, bool host) {
    return on && bf16 && !host && ne0 % 32 == 0 && llama_denseq8_name_fork(name);
}

// fork: --moe dense-type=TYPE: the type those dense matrices get (q6_k by default, q8_0, q5_k, q4_k; off = BF16 as in the file). ERNIE 5.5 Flash
// (2 x 3090, 280 W, side files, same session, 2026-11-29): Q6_K 46.3 o/s at perplexity 1.5987 (BF16 30.1 o/s, 1.6024; Q8_0 41.7-42.5 o/s, 1.6078).
// A type that needs an importance matrix (IQ*) is not made at load: it falls back to the default. A row that is not whole blocks of the type: Q8_0.
static inline bool llama_dense_opt_is_fork(const char * a, const char * b) {   // case-blind compare; the POSIX one has no header on Windows
    for (; *a && *b; ++a, ++b) { if (tolower((unsigned char) *a) != tolower((unsigned char) *b)) { return false; } }
    return *a == *b;
}
static inline ggml_type llama_dense_type_fork(const char * opt, int64_t ne0) {
    ggml_type t = GGML_TYPE_Q6_K;
    if (opt) {
        if      (llama_dense_opt_is_fork(opt, "off") || strcmp(opt, "0") == 0) { return GGML_TYPE_COUNT; }
        else if (llama_dense_opt_is_fork(opt, "q8_0")) { t = GGML_TYPE_Q8_0; }
        else if (llama_dense_opt_is_fork(opt, "q5_k")) { t = GGML_TYPE_Q5_K; }
        else if (llama_dense_opt_is_fork(opt, "q4_k")) { t = GGML_TYPE_Q4_K; }
    }
    return ne0 % ggml_blck_size(t) == 0 ? t : GGML_TYPE_Q8_0;
}

// fork: threads for one tensor's load-time conversion: one per CPU thread while there are rows for each. The rule before (rows / 64) gave a
// 1024-row matrix 16 of 64 threads.
static inline int64_t llama_dense_threads_fork(int64_t hw, int64_t n_rows) {
    return n_rows < 1 || hw < 1 ? 1 : (n_rows < hw ? n_rows : hw);
}
