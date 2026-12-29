// fork: which of the collected tokens go into one decode call when several users are served. The engine plans the passes of a long prompt (their length, the
// layers and matrices that move for them, the way experts reach the cards) for ONE sequence: a call that holds an answer's token of another user beside the
// prompt, or two users' prompts, ran without that plan. So a long run of one user's tokens is a call of its own; answers and short prompts share one.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

// from this many tokens of one user on the engine plans a call (llama_context::decode)
static constexpr int32_t k_server_long_run_fork = 1024;

// the tokens of the call that starts at `off`, at most n_batch. T has id_slot
template <typename T>
static inline int32_t server_call_len_fork(const std::vector<T> & tokens, int32_t off, int32_t n_batch) {
    const int32_t end = std::min((int32_t) tokens.size(), off + n_batch);
    int32_t i = off;
    while (i < end) {
        int32_t j = i;   // the end of this user's run, past the call's end too: a long prompt's start stays with its rest
        while (j < (int32_t) tokens.size() && tokens[j].id_slot == tokens[i].id_slot) { ++j; }
        if (j - i >= k_server_long_run_fork) {
            return i == off ? std::min(j, end) - off : i - off;   // the long run alone, or what stands before it
        }
        i = j;
    }
    return end - off;
}
