#pragma once
// fork: the draft depth of a server slot (how many draft tokens a round offers the target), picked from estimates the rounds themselves give:
//   tokens of a round at depth d = 1 + the sum over k <= d of the chance that drafts 1..k are all accepted (measured per draft position, at any depth
//                                  that offers it);
//   time of a round at depth d   = the measured round time at the depth in use, plus or minus what one more draft costs a round (the difference seen at
//                                  each change of depth).
// A depth is left only for a neighbour whose estimate is GAIN faster; the change is then measured, and taken back when it lost.
//
// Why estimates and not trials: a change of depth changes the size of the target's verify call and of the draft's catch-up call, and a call of another
// size builds its graph again (the CUDA backend then runs it node by node once and captures it on the call after): 137 ms entering one-token calls, 175 ms
// entering two-token calls (CUPTI trace, Qwen3.8 Flash Next IQ4_XS with its MTP draft, one RTX 3090, 2026-11-28). The tuner before this one compared two
// depths in alternating blocks of 8 rounds, 128 tokens an arm: about 30 changes a comparison. Both arms measured rebuilds ("depth 0 36.0 t/s vs depth 1
// 35.0 t/s" where depth 0 alone ran 56 and depth 1 alone 63), the pick was noise, and a 1024-token reply lost 15 o/s against a pinned depth
// (48 o/s with the tuner, 63-68 pinned).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// the depth the tuner starts at, from the model's size against the free VRAM (measured: Qwen3.8 Flash Next, 1.9x with 95% cache hits, is fastest at 2).
// drafts: a model draft runs (an MTP head, a DSpark, DFlash or plain draft file). It starts at 1 at any model size: what a draft is worth is known only once
// one is offered, and one that does not pay is unloaded and gives its room back
static inline int spec_depth_start_fork(double ratio, bool drafts) {
    return ratio <= 1 ? 3 : ratio <= 2 ? 2 : drafts ? 1 : 0;
}

// the deepest draft an MTP head may offer: its verify call of depth + 1 tokens has to fit the target's bell (bell_tok tokens) and the outputs the target
// context was created for (n_out a sequence; 0: not known). n_max: the configured cap; unset: nobody set it, the bell's room replaces it.
// Before, the room replaced the cap whatever the context could output: depth 4 and 5 asked a context created for 4 outputs (the default cap + 1) for 5
// and 6: GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max) at the first verify call (Qwen3.8 Flash Next, bell room 6, 2026-11-28)
static inline int spec_depth_cap_fork(int n_max, bool unset, int bell_tok, int n_out) {
    int d = unset && bell_tok - 1 > n_max ? bell_tok - 1 : n_max;
    if (n_out > 0) { d = std::min(d, n_out - 1); }
    return std::max(0, d);
}

// the recurrent-state snapshots a sequence of the target keeps for a rejected draft's rollback: the configured need, and at least the deepest draft any
// active type may offer (n_cap: an MTP head's cap with the room it takes once the target exists). No speculative type (need 0): none.
// Before, the need followed the configured cap alone (3): a draft of 4 or 5 tokens was longer than the snapshots and the server rewound through a
// checkpoint of the whole state instead: 123 MiB saved every round (17 ms), restored on a rejected token (11 ms) and the accepted tokens decoded again
// (Qwen3.8 Flash Next pinned at depth 4: 29 o/s where depth 3 gave 64, 2026-11-28)
static inline uint32_t spec_rs_seq_fork(uint32_t need, int n_cap) {
    return need > 0 ? std::max(need, (uint32_t) std::max(0, n_cap)) : 0u;
}

// The rounds the server's warm-up runs before the first request: every size a draft makes (1 .. n_draft tokens) and the widest round of all, a copy's (n_widest:
// the longest proposal and the token before it). The pool counts what the KV may take from the largest round that ran, the draft on the card: with 4 tokens as
// the widest, Ternary-Bonsai on an 8 GB card got a Q8 KV for 14848 tokens in a pool of 906 MiB, and the first copy (13 tokens, 436 MiB with the draft's 238)
// did not fit behind it: HTTP 500 (2026-12-23). A round of 64 tokens or more is sized as a prompt pass.
static inline std::vector<int> spec_warm_rounds_fork(int n_draft, int n_widest) {
    std::vector<int> r;
    for (int n = 1; n <= std::max(1, n_draft); ++n) { r.push_back(n); }
    if (std::min(n_widest, 63) > r.back()) { r.push_back(std::min(n_widest, 63)); }
    return r;
}

struct spec_depth_fork {
    static constexpr int    D_MAX = 8;       // drafts of a round at most (a verify call's tokens less one, GGML_BELL_MAX_TOK)
    static constexpr int    SKIP  = 3;       // rounds after a change of depth that are not measured: their calls build and capture graphs
    static constexpr int    N_MIN = 24;      // measured rounds at a depth that decide a comparison
    static constexpr int    N_FAST = 8;      // measured rounds before a clear case is decided (the margin it needs shrinks to GAIN at N_MIN)
    static constexpr double GAIN  = 1.05;    // a neighbour's estimate must be this much faster
    static constexpr double DECAY = 0.985;   // a measured round weighs this much less a round later: a reply's text changes, the last ~65 rounds decide
    static constexpr int    BOUND = 256;     // measured rounds a depth that lost its comparison is left alone (doubled at each loss in a row, 16x at most),
                                             // and the age at which a draft position's acceptance is no longer believed
    static constexpr int    SETTLE = 8;      // rounds of a block at a request's start: measuring begins when a block is no faster than the one before it

    int     cur    = -1;                       // depth in use; -1: no round yet
    int     skip   = 0;                        // rounds left that are not measured
    int     n_meas = 0;                        // measured rounds since the last change of depth
    double  us = 0.0, w = 0.0;                 // round time at cur: decayed sum and weight
    double  tested[D_MAX + 1] = {};            // [k] rounds that offered draft k with the drafts before it accepted (decayed)
    double  taken [D_MAX + 1] = {};            // [k] ... and accepted draft k too
    double  inc   [D_MAX + 1] = {};            // [d] us that draft d adds to a round (round time at d less at d - 1); 0: not measured
    int     lost  [D_MAX + 1] = {};            // [d] measured rounds before d is tried again
    int     n_lost[D_MAX + 1] = {};            // [d] comparisons d lost in a row
    int     age   [D_MAX + 1] = {};            // [k] measured rounds since draft k was offered last
    int     from    = -1;                      // the change being measured: the depth it left, -1: none
    double  from_us = 0.0;                     // and that depth's round time
    int     n_moves = 0;
    int64_t last_t  = 0;
    int     last_n  = 0;
    char    why[320] = "";                     // the last change or comparison, in words (the caller logs it and clears it)
    bool    settling = false;                  // a request's first rounds: not measured yet
    int     settle_n = 0, settle_blocks = 0;   // rounds in the block, blocks so far
    double  settle_us = 0.0, settle_prev = 0.0;   // the block's time, the block before

    // the chance that draft k is accepted when the drafts before it were; < 0: no round offered it yet
    double q(int k) const {
        // a draft not offered yet, or not for BOUND rounds (the text moved on), counts as the last one before it that was: it is measured once it is offered
        for (int j = k; j >= 1; --j) {
            if (tested[j] >= 4.0 && age[j] <= BOUND) { return taken[j] / tested[j]; }
        }
        return -1.0;
    }
    // expected tokens of a round at depth d; < 0: unknown
    double tokens(int d) const {
        double t = 1.0, p = 1.0;
        for (int k = 1; k <= d; ++k) {
            const double qk = q(k);
            if (qk < 0.0) { return -1.0; }
            p *= qk;
            t += p;
        }
        return t;
    }
    // us that draft d adds to a round: measured, or for a draft after the first the nearest measured one of those (one draft more costs about the same at
    // any depth past the first). The first draft also pays for having a draft at all (the catch-up call, the fixed parts of the draft's calls): 9-11 ms
    // against 5.6 for draft 2 (Qwen3.8 Flash Next IQ4_XS, one RTX 3090, 2026-11-28); taken as draft 2's cost it kept depth 2 from being tried. < 0: none
    double inc_est(int d) const {
        if (d <= 1) { return d == 1 && inc[1] > 0.0 ? inc[1] : -1.0; }
        for (int o = 0; o <= D_MAX; ++o) {
            if (d - o >= 2     && inc[d - o] > 0.0) { return inc[d - o]; }
            if (d + o <= D_MAX && inc[d + o] > 0.0) { return inc[d + o]; }
        }
        return -1.0;
    }
    // estimated round time at cur, cur + 1 or cur - 1; < 0: unknown
    double round_us(int d) const {
        if (w <= 0.0) { return -1.0; }
        const double u = us / w;
        if (d == cur) { return u; }
        const double i = inc_est(std::max(d, cur));
        if (i < 0.0) { return -1.0; }
        return d > cur ? u + i : std::max(0.25 * u, u - i);
    }

    // a request starts: the pause before it is no round. Its first rounds run while the expert cache refills what the prompt took: a fifth slower at the
    // start, level after 20-40 rounds (12k prompt, same model). Measured as they came, depth 0 read 21.3 ms a round (17.8 once level) and draft 1 cost
    // 12.5 ms (8.9): the estimates built on them sent the pick back to depth 0 twice. They are not measured: measuring begins when a block of SETTLE
    // rounds is no faster than the block before it (a short prompt: after two blocks), after 8 blocks at the latest
    void begin() {
        last_t = 0;
        skip   = std::max(skip, SKIP);
        settling = true;
        settle_n = settle_blocks = 0;
        settle_us = settle_prev = 0.0;
    }

    void move_to(int d) {
        cur    = d;
        skip   = SKIP;
        n_meas = 0;
        us = w = 0.0;
        n_moves++;
    }

    // the depth of the next round. now_us: a clock; n_gen: tokens the request has made so far; d_max: the deepest the draft and the bell allow;
    // start: the depth to begin at when nothing ran yet (the stored pick of an earlier run, or the size guess)
    int next(int64_t now_us, int n_gen, int d_max, int start) {
        d_max = std::max(0, std::min(d_max, D_MAX));
        if (last_t != 0 && cur >= 0 && n_gen > last_n) {   // the round that just ended, at depth cur
            const double dt = (double) (now_us - last_t);
            if (skip > 0) {
                skip--;
            } else if (!(w >= 4.0 && dt > 5.0 * us / w)) {   // a stall (another slot, a context shift) is no round
                // what the drafts were worth does not depend on the cache: counted from the first round
                const int acc = std::min(n_gen - last_n - 1, cur);
                for (int k = 1; k <= cur && acc >= k - 1; ++k) {
                    tested[k] = tested[k] * DECAY + 1.0;
                    taken [k] = taken [k] * DECAY + (acc >= k ? 1.0 : 0.0);
                }
                for (int k = 1; k <= D_MAX; ++k) { age[k] = k <= cur ? 0 : std::min(age[k] + 1, BOUND + 1); }
                if (settling) {
                    settle_us += dt;
                    if (++settle_n == SETTLE) {
                        settle_blocks++;
                        if ((settle_prev > 0.0 && settle_us >= 0.95 * settle_prev) || settle_blocks >= 8) { settling = false; }
                        settle_prev = settle_us;
                        settle_us   = 0.0;
                        settle_n    = 0;
                    }
                } else {
                    us = us * DECAY + dt;
                    w  = w  * DECAY + 1.0;
                    for (int & l : lost) { l -= l > 0; }
                    n_meas++;
                }
            }
        }
        last_t = now_us;
        last_n = n_gen;
        if (cur < 0) {
            cur  = std::max(0, std::min(start, d_max));
            skip = SKIP;
            return cur;
        }
        if (cur > d_max) {   // the room shrank (the reply's last tokens): no comparison
            from = -1;
            move_to(d_max);
            return cur;
        }
        if (skip > 0 || settling || n_meas < N_FAST || w <= 0.0) {
            return cur;
        }
        // few rounds decide only a clear case: the margin a comparison needs falls to GAIN (and to none for the change being measured) at N_MIN rounds,
        // and on with the square root of the rounds to half of GAIN at 4 N_MIN: a neighbour 7% faster was not reached from estimates that read it 4-6%
        const double margin = 1.0 + (GAIN - 1.0) * (n_meas < N_MIN ? (double) N_MIN / n_meas : std::max(0.5, std::sqrt((double) N_MIN / n_meas)));
        const double u_cur  = us / w;
        if (from >= 0) {   // the change being measured: both depths are measured now
            const double t_new = tokens(cur), t_old = tokens(from);
            if (t_new < 0.0 || t_old < 0.0) {
                if (n_meas < N_MIN) { return cur; }
            }
            const double r_new = t_new / u_cur, r_old = t_old / from_us;
            const bool   known = t_new > 0.0 && t_old > 0.0;
            // few rounds may keep a clear winner; they never drop a depth (8 rounds of an 0.76 draft show 2 accepted now and then: it was dropped for good)
            const bool   keep  = known && (n_meas >= N_MIN ? r_new >= r_old : r_new >= margin * r_old);
            if (!keep && n_meas < N_MIN) {
                return cur;
            }
            const int    deep = std::max(cur, from);
            const double d_us = cur > from ? u_cur - from_us : from_us - u_cur;
            inc[deep] = std::max(1.0, d_us);   // the two depths measured one after the other: this is what the draft costs now, older values are not mixed in
            snprintf(why, sizeof(why), "spec depth: %d %s: %.2f tokens in %.1f ms a round (%.1f t/s) against %.2f in %.1f ms at depth %d (%.1f t/s); draft %d costs a round %.1f ms",
                    cur, keep ? "kept" : "lost", t_new, u_cur / 1e3, r_new * 1e6, t_old, from_us / 1e3, from, r_old * 1e6, deep, inc[deep] / 1e3);
            const int was = from;
            from = -1;
            if (keep) {
                n_lost[cur] = 0;
            } else {
                lost[cur] = BOUND << std::min(n_lost[cur], 4);
                n_lost[cur]++;
                move_to(was);
                us     = from_us * N_FAST;   // its round time is known: the other neighbour is looked at without measuring this depth again
                w      = N_FAST;
                n_meas = N_FAST;
                skip   = SKIP;
                return cur;
            }
        }
        // the neighbours, by estimate. One whose round time was never measured is tried when it could win at all: one draft more if its tokens alone
        // are GAIN more (it wins only if the draft is nearly free), one draft less if it wins when the last draft costs its full share of the round
        const double t_cur = tokens(cur);
        if (t_cur < 0.0) {
            return cur;
        }
        const double r_cur = t_cur / u_cur;
        int    best   = cur;
        double r_best = margin * r_cur;
        bool   trial  = false;
        for (int d : { cur + 1, cur - 1 }) {
            if (d < 0 || d > d_max || lost[d] > 0) {
                continue;
            }
            const double t = tokens(d), u = round_us(d);
            if (t >= 0.0 && u >= 0.0) {
                if (t / u > r_best) { best = d; r_best = t / u; trial = false; }
                continue;
            }
            if (best != cur) {
                continue;   // one draft more is looked at first
            }
            const bool could = t < 0.0 ? true                                        // no draft was ever offered
                             : d > cur ? t > GAIN * t_cur
                             :           t * (cur + 1) > GAIN * t_cur * cur;         // round time less the last draft's share: u * cur / (cur + 1)
            if (could) { best = d; trial = true; }
        }
        if (best != cur) {
            const double t = tokens(best), u = round_us(best);
            if (trial) {
                snprintf(why, sizeof(why), "spec depth: %d -> %d to measure it (%.2f tokens in %.1f ms a round at depth %d, %.1f t/s; %s at depth %d not known yet)",
                        cur, best, t_cur, u_cur / 1e3, cur, r_cur * 1e6, t < 0.0 ? "the drafts' acceptance" : "the round time", best);
            } else {
                snprintf(why, sizeof(why), "spec depth: %d -> %d: estimate %.2f tokens in %.1f ms a round (%.1f t/s) against %.2f in %.1f ms (%.1f t/s)",
                        cur, best, t, u / 1e3, t / u * 1e6, t_cur, u_cur / 1e3, r_cur * 1e6);
            }
            from    = cur;
            from_us = u_cur;
            move_to(best);
        }
        return cur;
    }

    // the depth to store for the next start: not one that is still being measured
    int settled() const { return from >= 0 ? from : cur; }
};

// fork: the verify window of a lookup draft (ngram-mod, ngram-simple, ...: no draft model), picked every round from the proposal in hand. A lookup proposes
// k tokens that followed an earlier copy of the context; verifying all k is worth it only when enough of them hold, and a window of more rows costs more
// (each row brings its own experts). Expected tokens of a window with j drafts: 1 + q1 + q1 q2 + ... (q_k: the measured share of draft k accepted when
// the drafts before it were, decayed); its cost: the measured round time of a window of that many rows. The window with the most tokens per microsecond
// is taken. Built for the target park (llama-context.cpp): every window size keeps its graph, so a change of size costs nothing and the pick can follow each
// proposal. Before, the depth tuner above (made for an MTP head, where a change rebuilt the graph) held lookup drafts at 1-2 tokens.
// The first round of a size captures its graph: not measured. A size with no measured time: its cost from the measured ones (the line through the two
// nearest, never below the next smaller), and while fewer than two are measured the smallest unmeasured size within the proposal is tried.
// does a model draft pay, by round times measured at the server's start (user 2026-12-23: decided once, before request 1)?
// base: a 1-row round without the draft in VRAM; t[i]: a round of i + 2 rows with the draft's own calls. It has to win 8% at no more than 70% accepted: a close one
// goes (user 2026-12-23: "if it is close then rather not load", "assume 70"), its prompts cost more than its answers win (MiMo V2.6 Flash: answers +1 to 4%,
// prompts -7 to 11%). Not more than 8%: Qwen3-Next 80B came out at 9% on one start and wins 25% in the answers
// q: the share of drafts accepted. replay: the state cannot be cut back, a round with a rejected draft decodes twice
static inline bool spec_start_pays_fork(double base, const double * t, int n, double q = 0.8, bool replay = false) {
    double tok = 1.0, p = 1.0;
    q = std::min(q, 0.7);
    for (int i = 0; i < n; ++i) {
        p *= q;
        tok += p;
        const double c = t[i] * (replay ? 2.0 - p : 1.0);
        if (t[i] > 0.0 && c / tok * 1.08 < base) { return true; }
    }
    return false;
}
// the share accepted: 70% (user 2026-12-23: "assume 70"; the answers of 2026-12-23 took 64 to 73%). The few drafts checked at the start say little: Nano had 6 of 15
// right there and 70 to 73% in its answers, which it won by 32%. Only when under a third of them held does their own share count: such a draft does not fit its target.
// n counts only the drafts after a word the model would have written itself, and under 5 of them say nothing: on the check's text without the chat template
// Gemma 4 31B had 4 of 15 right (3 of the 15 words were its own), was unloaded at every start, and takes 69% in its answers (31.3 s a request against 39.1,
// 2026-12-23). The check now asks through the model's template (spec_start_check_fork, server-context.cpp)
static inline double spec_start_accept_fork(int held, int n) { return n >= 5 && 3 * held < n ? (double) held / n : 0.7; }

// --prefer input | output on the model draft (user 2026-12-23: lost prompt speed is expensive). draft_us: what the draft's own passes added to the prompts so far,
// all_us: what the prompts took with them. input: a draft that slows the prompts by over 10% goes and the copies stay, whatever its answers gain; one that costs
// the prompts little stays. output: the prompts' time does not count, the draft goes only when the answers are slower with it. Neither or both: the whole
// request, as measured. Returns true when the draft goes; draft_us is what spec_window_fork::pays gets
static inline bool spec_prefer_drops_fork(bool in, bool out, double & draft_us, double all_us) {
    if (in == out) { return false; }
    if (out) { draft_us = 0.0; return false; }
    return all_us > draft_us && draft_us > 0.10 * (all_us - draft_us);
}

struct spec_window_fork {
    static constexpr int    T_MAX = 17;   // rows of a window at most: a copy of 16 tokens and the token before it (GGML_BELL_WIDE_TOK)
    static constexpr double DECAY = spec_depth_fork::DECAY;
    double  cost[T_MAX + 1] = {}, cw[T_MAX + 1] = {};   // [t] decayed sum and weight of the round time (us) of windows of t rows
    int     seen[T_MAX + 1] = {};                       // [t] rounds run at t rows (measured from the STEADY-th in a row on)
    double  tested[T_MAX + 1] = {}, taken[T_MAX + 1] = {};   // [k] rounds that offered draft k with the drafts before it accepted / and accepted it
    int     n_off[T_MAX + 1] = {}, n_acc[T_MAX + 1] = {};    // [k] the same counts over the whole process, never aged: the verdict for good (pays)
    int     cur_t = 0;                                  // rows of the window running now (0: none)
    // a proposal that says how long its match with the text's end was (the nprev lookup, common/spec-nprev-fork.h) is weighed by matches of about that
    // length: a 3-token match and a 40-token one hold very differently, one acceptance for both verified too much of the first and too little of the second
    static constexpr int NB = 4;                        // match lengths by doubling: up to 3, 4-7, 8-15, 16 and more
    static int bucket(int match) { return match >= 16 ? 3 : match >= 8 ? 2 : match >= 4 ? 1 : 0; }
    double  mtested[NB] = {}, mtaken[NB] = {};          // [b] drafts of proposals of bucket b offered with the drafts before them accepted / and accepted
    int     cur_b = -1;                                 // bucket of the window running now; -1: its proposal gave no match length
    // the text's class at the round (user 2026-12-14: "per token classification prose code"): a draft holds about twice as long inside code as in prose, and
    // one chance for both lagged about 50 rounds behind each switch. The caller sets cls before pick() (0 prose, 1 code: inside a markdown code fence);
    // each class keeps its own chance per draft position, the round time is shared (it does not depend on the text)
    static constexpr int NC = 2;
    int     cls = 0, cur_c = 0;
    double  ctested[NC][T_MAX + 1] = {}, ctaken[NC][T_MAX + 1] = {};
    // the draft's own confidence of each drafted token (its top-1 probability; user 2026-12-14: "let the tuner learn the threshold instead of the window
    // size"): how often a draft of each confidence holds is learned, and each round's window is weighed with the chances of ITS drafts. A confident run
    // of drafts (code, a copy, boilerplate) gets a long window, the first unsure draft ends it, round by round and position by position. The caller sets
    // conf / n_conf before pick() (n_conf 0: the drafter does not say, the chance by position and class stands in)
    static constexpr int NPB = 8;
    static int pbucket(float p) { return p >= 0.98f ? 7 : p >= 0.95f ? 6 : p >= 0.9f ? 5 : p >= 0.8f ? 4 : p >= 0.7f ? 3 : p >= 0.5f ? 2 : p >= 0.3f ? 1 : 0; }
    double  ptested[NPB] = {}, ptaken[NPB] = {};
    float   conf[T_MAX] = {}, cur_conf[T_MAX] = {};
    int     n_conf = 0, cur_nc = 0;
    void set_conf(const float * p, int n) { n_conf = std::max(0, std::min(n, T_MAX)); for (int i = 0; i < n_conf; ++i) { conf[i] = p[i]; } }
    int64_t t0 = 0;
    int     n0 = 0;
    // a round's time counts from the STEADY-th round in a row of its size on: the rounds right after a size change carry the change (a graph built or taken
    // again, the CUDA backend runs it node by node once and captures it on the next pass). The 1-row round is measured again only between drafting rounds,
    // so every sample of it was such a first round: fold, Qwen4 14k at W10 limits (2026-12-07), 1-row rounds 93 ms against 72 ms for 2 rows and 47-49 ms a
    // token without drafts; the separate draft context settled on 4-row rounds of 122-138 ms for 2.4 tokens, slower than no draft
    static constexpr int STEADY = 3;
    int     prev_t = 0, streak = 0;                     // rows of the last round that ended; rounds in a row at that size
    // copies: a proposal comes now and then, each of another length, so a size of 2 rows or more hardly ever runs three times in a row. Every round of it but its first
    // counts then (the first captures the graph, which the size keeps); what a change of size costs belongs to such a round's price
    bool    scattered = false;
    // a clean sample now costs STEADY rounds of that size, so a size whose time holds still is measured again less often: each new sample that agrees with
    // what the size had (within AGREE) makes its samples age slower, up to 3x (about 90, 180, 270 rounds before it counts as not measured); one that does not
    // agree (the cold start was over, the context grew) brings the size back to the normal age
    static constexpr double AGREE = 0.15;
    int     agree[T_MAX + 1] = {};
    static double decay_of(int a) { static const double d2 = std::sqrt(DECAY), d3 = std::cbrt(DECAY); return a >= 2 ? d3 : a == 1 ? d2 : DECAY; }
    char    why[200] = "";
    // a size never run is priced off the line through the measured ones, and that line can be far off (W10 Inkling 12k + DSpark, 2026-12-14: 1 and 3 rows
    // measured, 4 rows put at a tie with 3, never run). est_at[t]: what the line said when size t was picked unmeasured; xerr: how far off the line was the last
    // time a size it priced got measured (share of the measured time; < 0: not known yet, the next near size is run to learn it)
    double  est_at[T_MAX + 1] = {};
    double  xerr = -1.0;
    // the prior of an earlier run of this model and draft (common_spec_state_key): each window size's round time as a ratio to the 1-row round, and the chance
    // of each draft position. Request 1 of a process started from nothing and explored sizes it then dropped: Inkling 2 Mini + DSpark 16k, 100 W, 2026-12-14:
    // 51 rounds of 2 rows and 76 of 6 rows before 4-row rounds won, decode 9% under request 2 of the same server. Times are stored only as ratios (the 1-row
    // round's level depends on the context length and the power limit, it is measured live); the chances as PRIOR_W rounds, so a live text that differs
    // outweighs them within about 20 rounds
    static constexpr double PRIOR_W = 6.0;
    double  prior_ratio[T_MAX + 1] = {};                // [t] round time of t rows over the 1-row round's (0: not known)
    // "v1 r1 .. rT ; q1 .. q(T-1) ; prose q1 .. ; code q1 ..": the ratios of the sizes measured now (0: not measured) and the chances of the positions offered for about a round
    // (-1: not); empty when the 1-row round is not measured (nothing to relate the others to)
    std::string save() const {
        if (!measured(1)) { return ""; }
        const double c1 = cost[1] / cw[1];
        std::string o = "v1";
        char b[32];
        for (int t = 1; t <= T_MAX; ++t) { snprintf(b, sizeof(b), " %.4f", measured(t) ? cost[t] / cw[t] / c1 : 0.0); o += b; }
        o += " ;";
        for (int k = 1; k < T_MAX; ++k) { snprintf(b, sizeof(b), " %.4f", tested[k] >= 1.0 ? taken[k] / tested[k] : -1.0); o += b; }
        for (int c = 0; c < NC; ++c) {
            o += " ;";
            for (int k = 1; k < T_MAX; ++k) { snprintf(b, sizeof(b), " %.4f", ctested[c][k] >= 1.0 ? ctaken[c][k] / ctested[c][k] : -1.0); o += b; }
        }
        return o;
    }
    // reads what save() wrote; false (nothing changed) on another format
    bool load(const char * str) {
        if (!str || strncmp(str, "v1", 2) != 0) { return false; }
        const char * p = str + 2;
        double r[T_MAX + 1] = {}, qq[T_MAX] = {};
        for (int t = 1; t <= T_MAX; ++t) { char * e = nullptr; r[t] = strtod(p, &e); if (e == p) { return false; } p = e; }
        while (*p == ' ') { ++p; }
        if (*p != ';') { return false; }
        ++p;
        for (int k = 1; k < T_MAX; ++k) { char * e = nullptr; qq[k] = strtod(p, &e); if (e == p) { return false; } p = e; }
        double qc[NC][T_MAX] = {};
        bool has_c = true;   // the classes' chances (absent in a prior written before them)
        for (int c = 0; c < NC && has_c; ++c) {
            while (*p == ' ') { ++p; }
            if (*p != ';') { has_c = false; break; }
            ++p;
            for (int k = 1; k < T_MAX; ++k) { char * e = nullptr; qc[c][k] = strtod(p, &e); if (e == p) { return false; } p = e; }
        }
        if (has_c) {
            for (int c = 0; c < NC; ++c) {
                for (int k = 1; k < T_MAX; ++k) {
                    if (qc[c][k] >= 0.0 && qc[c][k] <= 1.0 && ctested[c][k] < 1.0) { ctested[c][k] = PRIOR_W; ctaken[c][k] = PRIOR_W * qc[c][k]; }
                }
            }
        }
        for (int t = 1; t <= T_MAX; ++t) { prior_ratio[t] = r[t] > 0.0 ? r[t] : 0.0; }
        for (int k = 1; k < T_MAX; ++k) {
            if (qq[k] >= 0.0 && qq[k] <= 1.0 && tested[k] < 1.0) { tested[k] = PRIOR_W; taken[k] = PRIOR_W * qq[k]; }
        }
        return true;
    }

    // a round boundary: the window that ran ended with the request at n_gen tokens (the next round starts now)
    // built_us: time spent building graphs so far (llama_graph_built_us_fork). A size whose graph had to be built again is priced without that: it is paid once and
    // not a round. A 3-row copy of 22 ms read 54 (Qwen4, 2026-12-27), so copies looked dear where they were rare. A size that builds in every round keeps it
    int64_t built0 = 0;
    bool    doubted[T_MAX + 1] = {};   // [t] the last sample of t rows was left out as too dear for its rows
    bool    built_last[T_MAX + 1] = {};
    void round(int64_t now_us, int n_gen, int64_t built_us = 0) {
        // no token yet: a model whose state cannot be cut back (recurrent layers) restores it after a rejected draft and decodes the accepted part again. That is
        // one round, and the second decode is its price. Qwen3-Next 80B + MTP (2026-12-23): only the rounds without a rejection were counted, 137 of 871, 4.0 ms a
        // token believed against 8.6 real, and the draft stayed at 117 o/s against 171 without it
        if (cur_t > 0 && t0 != 0 && n_gen == n0) { return; }
        if (t0 != 0 && n_gen > n0) { all_tok += n_gen - n0; since++; }
        if (cur_t > 0 && t0 != 0 && n_gen > n0) {
            const double raw = (double) (now_us - t0), blt = (double) std::max<int64_t>(0, built_us - built0);
            const double dt  = blt > 0.0 && !built_last[cur_t] ? std::max(0.1 * raw, raw - blt) : raw;
            const bool rebuilt = known[cur_t] && blt > 0.0 && !built_last[cur_t];
            built_last[cur_t] = blt > 0.0;
            const int    acc = std::min(n_gen - n0 - 1, cur_t - 1);
            // every round ages what was seen, offered or not: a draft not offered for long goes back toward the prior and is offered again (the text may
            // have turned into a copy of the context since it last lost)
            for (int k = 1; k < T_MAX; ++k) {
                tested[k] *= DECAY; taken[k] *= DECAY;
                for (int c = 0; c < NC; ++c) { ctested[c][k] *= DECAY; ctaken[c][k] *= DECAY; }
                if (k <= cur_t - 1 && acc >= k - 1) {
                    tested[k] += 1.0; taken[k] += acc >= k ? 1.0 : 0.0;
                    n_off[k]++; n_acc[k] += acc >= k;
                    ctested[cur_c][k] += 1.0; ctaken[cur_c][k] += acc >= k ? 1.0 : 0.0;
                    if (k - 1 < cur_nc) { const int pb = pbucket(cur_conf[k - 1]); ptested[pb] += 1.0; ptaken[pb] += acc >= k ? 1.0 : 0.0; }
                    if (cur_b >= 0) { mtested[cur_b] += 1.0; mtaken[cur_b] += acc >= k ? 1.0 : 0.0; }
                }
            }
            for (int b = 0; b < NB; ++b) { mtested[b] *= DECAY; mtaken[b] *= DECAY; }
            for (int b = 0; b < NPB; ++b) { ptested[b] *= DECAY; ptaken[b] *= DECAY; }
            const bool stall = cw[cur_t] >= 4.0 && dt > 5.0 * cost[cur_t] / cw[cur_t];   // another slot, a context shift: no round of this size
            if (!stall && since > 16) { on_us += raw; on_tok += n_gen - n0; on_n++; }
            // every size's samples age each round, run or not: a size measured once while the answer started cold kept that time for the whole answer
            // (W10 Qwen4 + MTP, 2026-12-06: the 1-row round measured once at 155 ms, then 354 rounds of 4 rows at 98 ms for 2.8 tokens, 28 o/s against 48
            // without drafts). Under one round's weight a size counts as not measured: best() measures the 1-row round again
            for (int t = 1; t <= T_MAX; ++t) { const double d = decay_of(agree[t]); cost[t] *= d; cw[t] *= d; if (t == 1) { own1 *= d; } }
            streak = cur_t == prev_t ? streak + 1 : 1;
            prev_t = cur_t;
            seen[cur_t]++;
            // t rows never cost more than rounds of s rows, t / s of them. A sample above that carries something else (the experts coming back after the prompt): it
            // is left out once, the next one counts whatever it says
            bool over = false;
            if (scattered && !doubted[cur_t] && !measured(cur_t)) {
                for (int s = 2; s < cur_t; ++s) { over = over || (measured(s) && dt > cost[s] / cw[s] * cur_t / s); }
            }
            const bool counts = (streak >= STEADY || (scattered && cur_t > 1 && seen[cur_t] > 1)) && !stall && !rebuilt;
            if (counts) { doubted[cur_t] = over; }
            if (counts && !over) {
                // a size measured again starts from this sample: what is left of the old ones (a quarter of a round's weight at most) was taken in another stretch
                // of the answer, often its cold start (decode-start refill, drive reads), and it kept the 1-row round slow for hundreds of rounds
                if (!measured(cur_t)) {
                    if (est_at[cur_t] > 0.0) { xerr = std::fabs(dt - est_at[cur_t]) / dt; est_at[cur_t] = 0.0; }
                    const bool had = cw[cur_t] > 1e-9;
                    const double old = had ? cost[cur_t] / cw[cur_t] : 0.0;
                    agree[cur_t] = had && std::fabs(dt - old) <= AGREE * old ? std::min(agree[cur_t] + 1, 2) : 0;
                    cost[cur_t] = 0.0; cw[cur_t] = 0.0;
                    if (cur_t == 1) { own1 = 0.0; }
                }
                if (cur_t == 1) { own1 += std::min(own, dt); }
                cost[cur_t] += dt;
                cw  [cur_t] += 1.0;
            }
        } else {
            prev_t = 0; streak = 0;   // no round ended here (a pause, a slot without tokens): the next one starts a new run of rounds
        }
        t0 = now_us; n0 = n_gen; cur_t = 0; cur_b = -1; own = 0.0; built0 = built_us;
    }
    // a round without drafts still makes the first guess (dropped by pick) and has the draft compute the token it kept: that time (us) ends with the draft (pays).
    // W10 Nano, 2026-12-22: the guess left out put the round without the draft at 44 ms, real 36: a draft that lost was kept
    double own = 0.0, own1 = 0.0;   // of the round that runs; summed over the 1-row rounds, weighed as cost[1]
    double own_us() const { return cw[1] > 1e-9 ? own1 / cw[1] : 0.0; }
    // round times measured at the server's start: us[t] of t rows (0: not run). They stand in until an answer has timed a size itself, so no copy is made only to
    // time it. A longer prompt changes the plan of every size once, and that size's next round is slow: it is left out. A 2-row round of 9.1 ms read 18.0, five
    // sizes were tried in the first 25 tokens, and a code edit of 232 tokens lost 17 % (Qwen4, 2026-12-27)
    bool known[T_MAX + 1] = {};
    void warmed(const double * us) {
        if (!(us[1] > 0.0)) { return; }
        cost[1] = us[1]; cw[1] = 1.0; seen[1] = std::max(seen[1], 1);
        for (int t = 2; t <= T_MAX; ++t) { if (us[t] > 0.0) { known[t] = true; prior_ratio[t] = us[t] / us[1]; seen[t] = std::max(seen[t], 2 * STEADY + 2); } }
    }
    void begin() { t0 = 0; since = 0; cur_t = 0; cur_b = -1; prev_t = 0; streak = 0; }   // a pause between requests is no round

    // the chance draft k holds when the drafts before it did: its own rounds while it has about one round's weight, else the deepest draft before it that
    // has (drafts of one proposal hold about alike), else a prior of one taken of two (draft 1 not offered for long falls back to it: it is offered again)
    double q(int k) const {
        for (int j = k; j >= 1; --j) { if (ctested[cls][j] >= 1.0) { return (ctaken[cls][j] + 1.0) / (ctested[cls][j] + 2.0); } }   // the text's class first
        for (int j = k; j >= 1; --j) { if (tested[j] >= 1.0) { return (taken[j] + 1.0) / (tested[j] + 2.0); } }
        return (taken[1] + 1.0) / (tested[1] + 2.0);
    }
    // the chance a draft of a proposal with this match length holds when the drafts before it did (one chance for every draft of it: they are one copy);
    // < 0: no proposal of that length was verified lately, the chance by draft position stands in and such a proposal is offered again
    double q_match(int match) const {
        if (match <= 0) { return -1.0; }
        const int b = bucket(match);
        // beside a model draft (beside set) a length starts from what copies of it held in six recorded answers (Nano, Qwen3.8, real source, 2026-12-22:
        // 3 tokens 0.5-0.6, 6+ 0.86, 12+ 0.97, 24+ 0.99, set a little lower here), weighed as 4 drafts: at one of two a 40-token match lost to the model
        // draft and was never verified, so its chance was never learned
        static const double M0[NB] = { 0.50, 0.65, 0.85, 0.95 };
        if (beside) { return (mtaken[b] + 4.0 * M0[b]) / (mtested[b] + 4.0); }
        return mtested[b] >= 0.25 ? (mtaken[b] + 1.0) / (mtested[b] + 2.0) : -1.0;   // as measured(): a verified draft counts for about 90 rounds
    }
    // the chance draft k of THIS round holds when the ones before it did: learned for its confidence once that bucket has about a round's weight
    double q_conf(int k) const {
        if (k - 1 < n_conf) { const int b = pbucket(conf[k - 1]); if (ptested[b] >= 1.0) { return (ptaken[b] + 1.0) / (ptested[b] + 2.0); } }
        return q(k);
    }
    double others = 0.0;   // tokens the other users get in the same round (spec-joint-fork.h): a longer window makes them wait too
    double tokens(int j, int match = 0) const {
        const double qm = q_match(match);
        double t = 1.0 + others, p = 1.0;
        for (int k = 1; k <= j; ++k) { p *= qm >= 0.0 ? qm : q_conf(k); t += p; }
        return t;
    }
    bool   measured(int t) const { return cw[t] >= 0.25; }   // a sample counts for about 90 rounds (0.985^92 = 0.25), then the size is measured again
    // round time of t rows: measured, or from the measured sizes; < 0: fewer than two sizes measured and t is not one of them
    // the model draft's window beside this lookup window (set by the caller before rate() and pick()): it stands in for round times this one has not measured.
    // Its rounds hold the draft's own steps too, so a copy is never priced too cheap
    const spec_window_fork * beside = nullptr;
    // a copy's window comes in a few lengths: each keeps a graph of its own on the card and has to be timed. A proposal between two takes the shorter
    // Copies that come scattered: lengths by doubling, 2, 3, 5, 9 and 17 rows. Each size's graph is built again whenever the KV grows a step and at a new request,
    // 14 to 28 ms, more than a copy round itself, and nine sizes shared some 20 copy rounds an answer (Qwen4, 2026-12-27)
    bool size_ok(int j) const {
        if (scattered) { return j <= 2 || j == 4 || j == 8 || j == 16; }
        return !beside || j <= 4 || j == 6 || j == 8 || j == 12 || j == 16;
    }
    // a proposal of this window lost to the model draft: what it learned of matches fades, so a length that failed once is tried again
    void dropped() { for (int b = 0; b < NB; ++b) { mtested[b] *= DECAY; mtaken[b] *= DECAY; } }
    double cost_est(int t) const {
        if (measured(t)) { return cost[t] / cw[t]; }
        if (beside) { const double c = beside->cost_est(t); if (c > 0.0) { return c; } }
        if (t > 1 && prior_ratio[t] > 0.0 && measured(1)) {   // an earlier run's ratio on the 1-row round measured now, never under a smaller size's time
            double c = cost[1] / cw[1] * prior_ratio[t];
            for (int s = t - 1; s >= 1; --s) { if (measured(s)) { c = std::max(c, cost[s] / cw[s]); break; } }
            return c;
        }
        int a = 0, b = 0;   // the two measured sizes nearest to t
        for (int d = 1; d <= T_MAX && (a == 0 || b == 0); ++d) {
            for (int s : { t - d, t + d }) {
                if (s < 1 || s > T_MAX || !measured(s)) { continue; }
                if (a == 0) { a = s; } else if (b == 0 && s != a) { b = s; }
            }
        }
        if (a == 0 || b == 0) { return -1.0; }
        const double ca = cost[a] / cw[a], cb = cost[b] / cw[b];
        double c = ca + (cb - ca) * (double) (t - a) / (double) (b - a);
        for (int s = t - 1; s >= 1; --s) { if (measured(s)) { c = std::max(c, cost[s] / cw[s]); break; } }   // more rows never cost less
        return c;
    }
    // drafts to verify of a proposal of n_prop (0: none, the round runs one row); best() only says it, pick() also starts that window's round
    // match: tokens the proposal's source agreed with the text's end (0: not known)
    // a round of j drafts that another rule picked: only its time and acceptance are measured
    void ran(int j) { cur_t = std::min(std::max(j, 0), T_MAX - 1) + 1; cur_c = cls; cur_nc = 0; n_conf = 0; cur_b = -1; }
    int pick(int n_prop, int match = 0) {
        const int b = best(n_prop, match);
        cur_t = b + 1; cur_c = cls; cur_nc = n_conf; for (int i = 0; i < n_conf; ++i) { cur_conf[i] = conf[i]; } n_conf = 0; cur_b = b > 0 && match > 0 ? bucket(match) : -1;
        if (!measured(cur_t) && est_at[cur_t] <= 0.0) { est_at[cur_t] = std::max(0.0, cost_est(cur_t)); }   // the line's price, checked once the size is measured
        return b;
    }
    int best(int n_prop, int match = 0) {
        n_prop = std::max(0, std::min(n_prop, T_MAX - 1));
        int b = 0;
        double r_best = -1.0;
        if (!measured(1) && seen[1] > 0) {   // the round without drafts is what every window is weighed against: its time is measured, never read off the others
            snprintf(why, sizeof(why), "spec window: 0 drafts of %d to measure a 1-row round again", n_prop);
            return 0;
        }
        bool trying = false;   // a size picked to be measured: no rate to weigh it by
        for (int j = 0; j <= n_prop; ++j) {
            if (!size_ok(j)) { continue; }
            const double c = cost_est(j + 1);
            if (c < 0.0) {   // not enough measured: try the smallest size not measured yet
                b = j; trying = true;
                snprintf(why, sizeof(why), "spec window: %d drafts of %d to measure a %d-row round", j, n_prop, j + 1);
                break;
            }
            const double r = tokens(j, match) / c;
            if (r > r_best) { r_best = r; b = j; }
        }
        // a size the line prices within its own error of the best is run to measure it: the one that could gain most, when its rate with the line's price
        // lowered by that error beats the best (an error not known yet: every such size could, the best of them is run)
        if (!trying && r_best > 0.0) {
            int x = -1; double r_x = 0.0;
            for (int j = 0; j <= n_prop; ++j) {
                if (measured(j + 1) || known[j + 1] || !size_ok(j)) { continue; }
                const double c = cost_est(j + 1);
                if (c <= 0.0) { continue; }
                const double r = tokens(j, match) / (c * (1.0 - (xerr < 0.0 ? 0.5 : std::min(xerr, 0.5))));   // the price at most halved: a size the line puts at under half the best rate is never run
                if (r > r_best && r > r_x) { r_x = r; x = j; }
            }
            if (x >= 0) {
                b = x; trying = true;
                snprintf(why, sizeof(why), "spec window: %d drafts of %d to measure a %d-row round the line prices at %.0f us (line off by %.0f%% last time)", x, n_prop, x + 1, cost_est(x + 1), xerr < 0.0 ? -1.0 : xerr * 100.0);
            }
        }
        // drafting is ruled out only once the 2-row round has run past its warm-up into steady samples: the opening rounds of an answer are slow (a graph
        // of a new size, the decode-start refill) and their first drafts often miss. W10 Qwen4 + folded MTP (2026-12-18): 2-row rounds of 47, 34, 31 ms
        // then 24.1, the first 3 drafts missed, and that one 31 ms sample with draft 1 at 0.20 kept 95 of 355 rounds without a draft (+6.8% for +20%)
        if (b == 0 && n_prop > 0 && !why[0] && seen[2] < 2 * STEADY + 2) {
            b = 1;
            snprintf(why, sizeof(why), "spec window: 1 draft of %d: 2-row rounds run %d times, drafting is weighed from %d on", n_prop, seen[2], 2 * STEADY + 2);
        }
        if (b == 0 && n_prop > 0 && !why[0] && !trying) {   // drafting does not pay by what was measured: say the numbers it was weighed by
            snprintf(why, sizeof(why), "spec window: 0 drafts of %d: 1 row %.0f us, 2 rows %.0f us, draft 1 holds %.2f", n_prop, cost_est(1), cost_est(2), q(1));
        }
        return b;
    }
    // what the answers really took with the draft: every round it had, the trials and the rounds it left out too, past an answer's first 16 rounds (its cold start).
    // all_tok: every token, copies too: the prompts' extra time is spread over them
    double on_us = 0.0, on_tok = 0.0, all_tok = 0.0;
    int    on_n = 0, since = 0;
    // does drafting pay by the rounds measured so far (user 2026-12-21: a draft is on or off: measured once against no draft, unloaded once when it does not
    // pay)? 1: the best drafting window gives more tokens per time than the 1-row round, -1: none does, 0: not known (the 1-row round, or the 2-row round past
    // its warm-up, not measured yet). Aged samples count: only the ratios matter. The 1-row round was timed with the draft's VRAM taken and its own call in it
    // (W10 Nano 2026-12-22: 52.8 ms, 11.5 of them that call, against 36-40 without the draft):
    // save_us is what a round would gain with the experts back in it (llama_draft_price_ms_fork), at most half the round is believed
    // start1_us: that round measured by the start check with the draft out of the pool (0: not measured). It beats the subtraction, which promised MiMo V2.6 Flash
    // 18.4 ms where the start check had measured 20.3 and the answers without the draft took 19.3, so a draft that won 5% was unloaded (2026-12-23). Never above c1:
    // the draft only adds to the round it was timed in
    double start1_us = 0.0;
    double base_us(double save_us) const { const double c1 = cost[1] / cw[1]; return std::max({ 0.5 * c1, c1 - own_us() - std::max(0.0, save_us), std::min(start1_us, c1) }); }   // a round once the draft is gone; needs a timed 1-row round
    // prompt_us: what the draft added to the prompts so far. The best window's rate is a promise: Glimmer + DFlash at 100 W (2026-12-23) "paid" by it at 92.0 ms a
    // token without the draft, took 92.4 with it, and its prompts ran at 228 i/s against 335. The draft has to win 3% over all it cost
    int pays(double save_us = 0.0, double prompt_us = 0.0) const {
        const int best = pays_best(save_us);
        if (best <= 0 || on_n < 64 || on_tok < 1.0) { return best; }
        return (on_us / on_tok + prompt_us / std::max(1.0, all_tok)) * 1.03 < base_us(save_us) ? 1 : -1;
    }
    int pays_best(double save_us) const {
        if (cw[1] <= 1e-9 || n_off[1] == 0) { return 0; }
        const double r1 = 1.0 / base_us(save_us);
        double t = 1.0, p = 1.0;
        for (int k = 1; k < T_MAX && n_off[k] > 0; ++k) {   // by every round of the process: a trial of 3 rounds after 90 without drafts says little alone
            p *= (double) n_acc[k] / n_off[k];
            t += p;
            if (cw[k + 1] > 1e-9 && t * cw[k + 1] / cost[k + 1] > r1) { return 1; }
        }
        return cw[2] > 1e-9 && seen[2] >= 2 * STEADY + 2 ? -1 : 0;   // the first 2-row rounds are slow and miss often (best()): they do not rule a draft out
    }
    // the most tokens per microsecond a window of this proposal is expected to give, over the sizes whose round time is known; < 0: no size known yet
    // (the source is then let through, so its rounds get measured)
    double rate(int n_prop, int match = 0) const {
        n_prop = std::max(0, std::min(n_prop, T_MAX - 1));
        double r = -1.0;
        bool drafts = n_prop == 0;   // only the round without a draft is timed: nothing is known of this source yet (Nano, 2026-12-22: 3 copies kept, 4066 dropped)
        for (int j = 0; j <= n_prop; ++j) {
            const double c = size_ok(j) ? cost_est(j + 1) : -1.0;
            if (c > 0.0) { r = std::max(r, tokens(j, match) / c); drafts = drafts || j > 0; }
        }
        return drafts ? r : -1.0;
    }
};

// How many of a prompt's last rows a DFlash / DSpark draft can ever see: its window when every one of its layers has one, 0 (every row) otherwise. A prompt then runs
// no draft and the draft reads only these rows when the answer starts. Muse Glimmer's draft (5 layers, all with a window of 2048) read every row after every pass:
// each pass waited for the one before, so two cards took turns (12.7k prompt: 1344 tokens/s against 2435 without the draft, 2026-12-23).
// out: the prompt gains from it. Its passes overlap (the pipeline), or the target's weights do not all fit its card: the draft's 1.8 GB then cut a pass of 4096 tokens to 384
// (simulated 8 GB card, 12.7k prompt, 2026-12-23). A target that fits one card gains nothing: reading every row cost 30 ms a pass, sitting the prompt out 0.68 s in request 1
// and 0.31 s in request 2 (the draft leaves, comes back and reads its window: 1309 tokens/s against 1440, rows 55470 and 55441, 2026-12-23).
// forced: --moe draft-prompt-rows=N, for a draft without the DSV4 ring.
static inline int32_t spec_dft_keep_rows_fork(bool ring, int32_t n_swa, int32_t n_layer, int32_t n_layer_swa, bool out, int32_t forced) {
    if (!ring && forced > 0) { return forced; }
    return ring || (out && n_swa > 1 && n_layer > 0 && n_layer_swa == n_layer) ? n_swa : 0;
}

// What a draft's K/V cache drops before rows of the target enter it at position `first` (an embeddings batch continues a sequence only at its last
// position + 1; p_end: the cache's last position, -1 when empty). Rows at or after `first` go: the target went back (its memory was cleared, or a request
// kept a shorter prefix). A gap empties the sequence: what it held lies outside what the draft can continue. Returns -2: nothing, -1: the whole
// sequence, else the position to drop from. One rule for the kept prompt rows (inject_kept) and for the pass-by-pass feed (feed_pass), which had none:
// the server's warm-up decodes 1, 2, .. n_max + 1 tokens from position 0 and clears the target's memory after each, so its 2-token call met the
// draft's position 0 of the 1-token call ("inconsistent sequence positions: X = 0, Y = 0"), the feed failed, and the first request answered HTTP 500
// (Inkling 2 Mini + DSpark, 16k prompt, PC1 2026-12-21, rc_1220_ppswitch and the three builds beside it).
static inline int32_t spec_dft_drop_from_fork(int32_t p_end, int32_t first) {
    if (p_end >= first) { return first; }
    return p_end >= 0 && p_end + 1 < first ? -1 : -2;
}

// fork: is this batch of the target a step of the running answer (the sampled token and a round's drafts), or a prompt pass, whose rows a draft keeps for the next answer's
// start? n_max: the draft's own depth, n_round: the longest proposal of any drafter beside it. By n_max alone a copy of 8 tokens beside an MTP draft of 3 was a prompt pass: the
// draft's KV missed its rows, every call after it failed ("inconsistent sequence positions") and the answer went on without the draft (GLM 5.3 row 54963: 47 drafts in 228
// tokens; Nano with copies, 2026-12-22: 1884 failed calls in one log)
static inline bool spec_answer_step_fork(bool answering, int64_t p0, int64_t answer_pos0, int32_t n_rows, int32_t n_max, int32_t n_round) {
    return answering && p0 >= answer_pos0 && n_rows <= std::max(n_max, n_round) + 1;
}

// fork: one policy over two draft sources. The lookup drafter runs first and costs nothing to ask; before, any proposal it had ended the round's drafting,
// so a 3-token match that holds 1 time in 10 kept the MTP head (0.85 a draft) from drafting at all. Now the lookup's proposal is kept only when its best
// window is expected to give at least the model draft's best tokens per time; else it is dropped and the model drafts. A source with nothing measured yet is
// let through (its rate is not known until it runs); measurements age, so a source dropped for long is tried again.
static inline bool spec_keep_lookup_fork(double r_lookup, double r_model) {
    return r_lookup < 0.0 || r_model < 0.0 || r_lookup >= r_model;
}
