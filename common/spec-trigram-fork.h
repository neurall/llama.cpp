#pragma once
// fork: should the lookup draft (ngram) run? Each generated token is scored for free: had the lookup guessed it from the trigram before it (the token
// that followed that trigram last time in the text, prompt included)? The planner turns the lookup on only when the share of right guesses over a
// full window of generated tokens clears what the spec path costs with a margin, and turns it off again when the share falls under the cost. A bare
// repeat of the trigram is not enough: answers with many repeated trigrams but other continuations lost (2026-12-18 gainers, word trigrams: wins at
// 0.61-0.72 right guesses, losses at 0.35 and under) (user 2026-12-18: "monitor recurrence of token triplets, if frequent planner enable"; "enable only when
// the estimator test is cheap and we are super sure it gains"). Pure rules, no model or GPU: tests/test-spec-trigram-fork.cpp.
#include <cstdint>
#include <vector>

struct spec_trigram_fork {
    // cost: the spec path's own cost per token as a share of a plain decode token (measured: Inkling 12.3 vs 10.5 ms a 1-row round, 0.17);
    // the lookup must find a repeat at least `margin` times as often as that to be switched on
    explicit spec_trigram_fork(double cost, int window = 100, double margin = 3.0) : cost(cost), window(window), margin(margin) {}

    // the prompt and anything before the reply: remembered, not scored
    void history(int32_t tok) { push(tok, false); }
    // a generated token: scored (would the lookup have guessed it?), then remembered
    void gen(int32_t tok) { push(tok, true); }

    // share of the last `window` generated tokens the lookup would have guessed; -1 until a full window was scored
    double rate() const { return (int) hits.size() < window ? -1.0 : (double) n_hit / window; }

    // the decision, with hysteresis: on at margin x cost; off under cost (so at the latest when no guess was right in the last `window` tokens,
    // user: "nothing repeats 100 tokens then off"); on again when repeats come back
    bool on() {
        const double r = rate();
        if (r < 0) { return live = false; }
        if (!live && r >= margin * cost) { live = true; }
        else if (live && r < cost) { live = false; }
        return live;
    }

private:
    double cost; int window; double margin;
    bool live = false;
    int32_t t0 = -1, t1 = -1, t2 = -1;   // the three tokens before
    int n_seen = 0, n_hit = 0;
    size_t head = 0;
    std::vector<uint8_t> hits;   // ring of the last `window` scores
    // trigram -> the token that followed it last time: a fixed direct-mapped table, 65536 slots of 8 bytes (512 KiB), no allocation per token;
    // a collision overwrites, so a guess can be lost but never invented (the estimate errs low: the lookup stays off)
    struct slot { uint32_t check = 0; int32_t tok = -1; };
    std::vector<slot> next = std::vector<slot>(1u << 16);

    void push(int32_t tok, bool scored) {
        if (n_seen >= 3) {
            const uint64_t k = ((uint64_t) (uint32_t) t0 * 0x9E3779B97F4A7C15ull) ^ ((uint64_t) (uint32_t) t1 << 21) ^ (uint32_t) t2;
            const uint64_t h = k * 0xD6E8FEB86659FD93ull;
            slot & e = next[h >> 48];
            const uint32_t check = (uint32_t) h | 1u;   // never 0: an empty slot matches no trigram
            const bool hit = e.check == check && e.tok == tok;
            e.check = check; e.tok = tok;
            if (scored) {
                if ((int) hits.size() < window) { hits.push_back(hit); n_hit += hit; }
                else { n_hit += (int) hit - (int) hits[head]; hits[head] = hit; head = (head + 1) % window; }
            }
        }
        t0 = t1; t1 = t2; t2 = tok; ++n_seen;
    }
};
