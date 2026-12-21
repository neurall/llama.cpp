#pragma once
// fork: the decode thread count decided before the first request (llama_context::thread_tune_feed's start mode, common_threads_at_start_fork), the pure part.
// The walk (thread_plan) and its comparisons (thread_search) are the ones an answer's tokens fed until 2026-12-21; here a comparison's sample is a block of
// warm-up tokens that ran on one count, not a token.
//
// Why: inside an answer the search ran the two counts on alternate tokens (b c b c), at most 5 pairs an answer. PC1, OLMoE IQ2_XXS without a card, 7 servers:
// 64 against 32 threads stayed undecided over 8 answers of 1024 tokens in every one, so the answers ran on the comparison's lead, 32 in three servers and
// 64 in four. Staying on one count the model ran 7.95 ms a token on 32 threads and 10.1 (quiet 64-token windows) to 12.6 (all windows) on 64. Request 1
// also gave another answer than the later requests from its 4th token on ("repeat parts at char 15"): its first tokens ran on other counts than theirs.

#include "llama-estimate-fork.h"

// A block of single-token decodes on one thread count: the first `skip` tokens after a change of count are no sample (the threads that join are woken and
// find their caches cold; the start's log line prints what those tokens took beside the sample's), the mean of the next `len` is one.
struct token_block {
    int skip = 1, len = 4;
    int k = 0; double sum = 0.0, first = 0.0;
    // t: a token's time. True when the block is full: mean() is the sample; reset() before the next block
    bool feed(double t) {
        (k < skip ? first : sum) += t;
        return ++k >= skip + len;
    }
    double mean() const { return sum / len; }
    double skipped() const { return skip > 0 ? first / skip : 0.0; }
    void reset() { k = 0; sum = first = 0.0; }
};

// A comparison of the start: every pair may sample (there is no answer to spare), and it may take as many sampled tokens as a comparison inside answers
// could (thread_search's max_pairs single tokens a count): max_pairs / len pairs of blocks, never under min_pairs.
static inline void thread_start_compare(thread_search & ts, int b, int cand, const token_block & blk) {
    ts = thread_search();
    ts.max_pairs   = std::max(ts.min_pairs, ts.max_pairs / std::max(1, blk.len));
    ts.per_request = ts.max_pairs;
    ts.start(b, cand);
    ts.warm = 0;   // the block drops the tokens after a change of count itself
}

// The tokens a whole comparison takes at most, and the start's budget: what one answer of the default length takes (def_out_len: the start waits one
// answer longer at most), never less than one whole comparison.
static inline int thread_start_tokens(const thread_search & ts, const token_block & blk) { return 2 * ts.max_pairs * (blk.skip + blk.len); }
static inline int thread_start_budget(int def_out_len, int one_comparison) { return std::max(def_out_len, one_comparison); }
