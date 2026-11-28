#pragma once
// fork: the target's h_nextn device rows (an MTP draft's state rows) kept as the tail of each decode call.
// An MTP draft that keeps only the last R rows of a prompt call (common/speculative.cpp keep_prompt_rows) needs no row for the tokens before them:
// the buffer holds R rows, the token at batch index i of a call of n_call tokens goes to row i - (n_call - R), the earlier ones to the spare row R
// (written, never read), and the caller's own rows start at R + 1. R 0: every token at its batch index (n_batch rows), as upstream.
// 2026-11-28: Qwen3.8 Flash Next MTP, one 3090: 32769 rows of 10240 floats (1280 MiB) at the pool's start took 365 cached experts.
#include <algorithm>
#include <cstdint>

struct h_nextn_tail_fork {
    int64_t n_call = 0;   // tokens of the decode call being run (llama_context::decode sets it)
    int64_t R      = 0;   // rows kept, 0: all (batch index)
};
inline h_nextn_tail_fork & h_nextn_tail_state_fork() { static h_nextn_tail_fork s; return s; }

// the row of the token at batch index i; R when the token's row is not kept (the spare row)
inline int64_t h_nextn_tail_row(int64_t i, int64_t n_call, int64_t R) {
    if (R <= 0) { return i; }
    const int64_t base = std::max<int64_t>(0, n_call - R);
    return i < base ? R : i - base;
}
// the first row the caller owns (row base + s is free for seq s)
inline int64_t h_nextn_tail_base(int64_t n_batch, int64_t R) { return R > 0 ? R + 1 : n_batch; }
// rows the buffer needs
inline int64_t h_nextn_tail_rows(int64_t n_batch, int64_t R, int64_t n_seq) { return h_nextn_tail_base(n_batch, R) + n_seq; }
