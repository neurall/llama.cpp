#pragma once
// fork: should the lookup draft (ngram) run? Each generated token is scored for free: had the lookup guessed it from the trigram before it (the token
// that followed that trigram last time in the text, prompt included)? The planner turns the lookup on only when the share of right guesses over a
// full window of generated tokens clears what the spec path costs with a margin, and turns it off again when the share falls under the cost. A bare
// repeat of the trigram is not enough: answers with many repeated trigrams but other continuations lost (2026-12-18 gainers, word trigrams: wins at
// 0.61-0.72 right guesses, losses at 0.35 and under) (user 2026-12-18: "monitor recurrence of token triplets, if frequent planner enable"; "enable only when
// the estimator test is cheap and we are super sure it gains"). Pure rules, no model or GPU: tests/test-spec-trigram-fork.cpp.
#include <algorithm>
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
    bool   last_hit() const { return last; }   // had the lookup guessed the last scored token?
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
    bool live = false, last = false;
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
                last = hit;
                if ((int) hits.size() < window) { hits.push_back(hit); n_hit += hit; }
                else { n_hit += (int) hit - (int) hits[head]; hits[head] = hit; head = (head + 1) % window; }
            }
        }
        t0 = t1; t1 = t2; t2 = tok; ++n_seen;
    }
};

// fork: copying rests while the text repeats nothing (user 2026-12-27: "start with copying on and if no 100 tokens win turn off but still monitor triplets"). It
// starts awake. After a full window of answer tokens of which the free guess above had fewer than `rest_under` right it rests: no proposal is made, nothing is
// verified. `wake` right guesses in a row wake it, and it stays awake for a full window from there. Replayed on 37 stored answers: right guesses in describing
// 5 of 100 tokens, code edits 26, drawing SVG 56; it rests in 33 % of describing, 0 % of drawing, 13 % of code edits.
// watch: the answer starts at rest and copies after the first `wake` right guesses in a row. The first copy of each size in a request pays for its plan (about 20 ms),
// and the first ones of a code edit of 232 tokens mostly missed: 11 % slower than without copies (Qwen4, 2026-12-27).
struct spec_copy_rest_fork {
    explicit spec_copy_rest_fork(bool watch = false, double rest_under = 0.10, int wake = 2, int window = 100) : resting(watch), rest_under(rest_under), wake(wake), window(window) {}
    // one answer token: did the free guess hold, and the share of right ones over the last window (-1: not a full one yet)
    void token(bool hit, double rate) {
        run = hit ? run + 1 : 0;
        since++;
        if (resting) { rested++; if (run >= wake) { resting = false; since = 0; } }
        else if (since >= window && rate >= 0.0 && rate < rest_under) { resting = true; }
    }
    // a copy round of which n tokens held: `wake` of them in a row keep it awake for a full window, as they would wake it. The free guess knows only the last place of
    // three tokens; a copy goes on from the longest match, right every time where the guess was right 4 of 100 (records written out again, DeepSeek V4.1, 2026-12-29)
    void held(int n) { if (n >= wake) { since = 0; } }
    bool resting;
    int  rested  = 0;    // answer tokens without copying so far
private:
    double rest_under; int wake, window;
    int run = 0, since = 0;
};

// fork: how many tokens a model draft (MTP head) offers this round, from the repetition of the text (user 2026-12-22: "keep track of repeated triplets last
// n tokens and rise on each encountered with decay"): every token that ends a triplet seen within the last `window` tokens lifts the level by 1 / `reps`
// (`reps` repeats for one more draft), every other token multiplies it by `decay`. The depth is d_min plus the whole part of the level: more with each
// repeat, back down when repeats stop. The defaults follow a text whose
// share of repeated triplets climbs from 0 to 0.9 and falls back over 1000 and 4000 tokens: mean distance to the wanted length 0.35 drafts on streams they
// were not tuned on, 0.71 with one repeat a draft and decay 0.5 (2026-12-22).
struct spec_repeat_fork {
    explicit spec_repeat_fork(int window = 8192, double decay = 0.97, int d_max = 5, double reps = 8.0, int d_min = 0)
        : window(window), decay(decay), d_max(d_max), rise(1.0 / std::max(reps, 0.01)), d_min(d_min) {}

    void push(int32_t tok) {
        if (n >= 2) {
            const uint64_t h = (((uint64_t) (uint32_t) t1 * 0x9E3779B97F4A7C15ull) ^ ((uint64_t) (uint32_t) t2 << 21) ^ (uint32_t) tok) * 0xD6E8FEB86659FD93ull;
            slot & e = last[h >> 48];
            const uint32_t check = (uint32_t) h | 1u;   // never 0: an empty slot matches no triplet
            const bool hit = e.check == check && n - e.pos <= window;
            e.check = check; e.pos = n;
            level = hit ? std::min((double) d_max, level + rise) : level * decay;
        }
        t1 = t2; t2 = tok; ++n;
    }
    int depth() const { return std::min(d_max, d_min + (int) (level + 1e-9)); }   // three thirds are one

private:
    int window; double decay; int d_max; double rise; int d_min;
    double level = 0.0;
    int32_t t1 = -1, t2 = -1;
    int n = 0;
    struct slot { uint32_t check = 0; int32_t pos = 0; };
    std::vector<slot> last = std::vector<slot>(1u << 16);   // triplet -> where it was seen last; a collision overwrites: a repeat can be missed, not invented
};

// fork: the draft length from the draft's own recent hit rate: every checked draft counts 1 (held) or 0 (the first one that did not), older ones fade by
// `decay`; the length is the one with the most expected tokens per round time: 1 + r + r^2 + .. against the measured time of a round of k drafts (`ms`),
// or 1 + cost * k while it is not known. While nothing is drafted, the token that
// followed the same triplet last time stands in for the draft (spec_trigram_fork's guess), so the rate can rise again.
struct spec_hitrate_fork {
    explicit spec_hitrate_fork(double decay = 0.95, double cost = 0.15, int d_max = 5, int d_min = 0) : decay(decay), cost(cost), d_max(d_max), d_min(d_min) {}
    void round(int offered, int held) { for (int k = 0; k < offered && k <= held; ++k) { guess(k < held); } }
    void guess(bool hit) { r = r * decay + (hit ? 1.0 - decay : 0.0); }
    int depth(const double * ms = nullptr) const {
        int b = 0; double e = 1.0, p = 1.0, best = 1.0;
        for (int k = 1; k <= d_max; ++k) { p *= r; e += p; const double v = e / (ms && ms[0] > 0.0 && ms[k] > 0.0 ? ms[k] / ms[0] : 1.0 + cost * k); if (v > best) { best = v; b = k; } }
        return b < d_min ? d_min : b;
    }
private:
    double decay, cost; int d_max, d_min; double r = 0.7;
};
