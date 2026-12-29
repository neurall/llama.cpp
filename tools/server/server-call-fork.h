// fork: which of the collected tokens go into one decode call when several users are served. The engine plans the passes of a long prompt (their length, the
// layers and matrices that move for them, the way experts reach the cards) for ONE sequence: a call that holds an answer's token of another user beside the
// prompt, or two users' prompts, ran without that plan. So a long run of one user's tokens is a call of its own; answers and short prompts share one.
// Not for the pipeline over several cards: it plans by tokens alone and pays its filling once a call, so there all long prompts share a call (Qwen3.6, two
// prompts of 13,742 tokens on two cards: 9 passes of 3,072 in 6.2 s together, 9 of 1,536 and 12 of 1,152 in 8.7 s one after the other).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

// from this many tokens of one user on the engine plans a call (llama_context::decode)
static constexpr int32_t k_server_long_run_fork = 1024;

// the tokens of the call that starts at `off`, at most n_batch. T has id_slot. together: the long prompts of several users share a call
template <typename T>
static inline int32_t server_call_len_fork(const std::vector<T> & tokens, int32_t off, int32_t n_batch, bool together = false) {
    const int32_t end = std::min((int32_t) tokens.size(), off + n_batch);
    int32_t i = off;
    bool prompts = false;   // the call holds long prompts
    while (i < end) {
        int32_t j = i;   // the end of this user's run, past the call's end too: a long prompt's start stays with its rest
        while (j < (int32_t) tokens.size() && tokens[j].id_slot == tokens[i].id_slot) { ++j; }
        const bool is_long = j - i >= k_server_long_run_fork;
        if (i > off && is_long != prompts) { return i - off; }   // what stands before it
        if (is_long && !together) { return std::min(j, end) - off; }   // the long run alone
        prompts = is_long;
        i = j;
    }
    return end - off;
}
