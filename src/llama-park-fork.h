#pragma once
// fork: when the target park (llama_context::process_ubatch, a scheduler and graph per decode size) starts. Bug-log 24/32: the park ran for every
// context with an expert pool, draft or not; prompt passes, single-token decode and the 2- and 4-token decode-chain calls each built a scheduler, again
// after every KV move or lend change (~0.5 s each: q35 prompt 4599 against 8123 t/s, GLM 5.3 two cards 878 against 1021; bisect: 9f8c6df10).
// The park pays only where call sizes change round by round: speculative verify. It starts at the first verify call of a server that runs a
// speculative decoder (spec_on: the server's spec object exists, a runtime fact, nothing stored), and once started it keeps every shape.
// tests/test-park-fork.cpp
#include <cstdint>

// spec_on is per request: the server holds a speculative decoder AND this request drafts (a request too big to run beside the draft runs without it,
// user 2026-12-07). A request that does not draft never uses the park, started or not: its calls stay on the scheduler in place.
static inline bool tgt_park_runs(bool started, bool spec_on, int32_t n_tokens, int32_t n_outputs, int32_t bell_max_tok) {
    if (!spec_on) { return false; }
    if (started) { return true; }
    return n_outputs > 1 && n_tokens > 1 && n_tokens <= bell_max_tok;   // a verify call: the drafts' rows checked, a size the bell runs
}

// The slot of a call: its size (0: larger than the bell runs, a prompt's pass), whether it has output rows, and whether its graph leaves a recurrent model's
// undo rows out. The last one apart: beside copy steps a single token comes in both kinds, and one slot for both built its graph again at every change
// (Qwen4 130 -> 112 o/s, Qwen3.6 156 -> 140, 2026-12-27). A slot is made at the first call of its kind, so a kind that never comes costs nothing.
static const int TGT_PARK_PLAIN = 1 << 20;
static inline int tgt_park_key(int n_tokens, int bell_max_tok, int has_output, bool rs_plain) {
    const int n = n_tokens <= bell_max_tok ? n_tokens : 0;
    return n*2 + has_output + (rs_plain && n > 0 ? TGT_PARK_PLAIN : 0);
}
