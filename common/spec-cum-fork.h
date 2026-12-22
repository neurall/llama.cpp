#pragma once
// fork: how many drafts of a chained draft (MTP) a round offers, decided per round from two things measured while it runs:
//  - the acceptance rate of a draft by its probability (bins of -log2(1 - p), decayed counts), given the drafts before it were accepted;
//  - the time of a round by the number of drafts it offered (the verify call grows with each).
// Draft k is offered when it raises the expected tokens per ms: with E = the tokens the round is expected to commit so far (1 + the joint
// chances of the drafts offered) and c = the joint chance through draft k:  (E + c) / t[k + 1] > E / t[k].
// A fixed depth offers a weak draft as readily as a sure one, and a fixed chance threshold ignores what an extra row costs on this machine.
// No backend code: the rule runs on the host for any device. Only what is offered changes, the target checks every draft as before.
// 2026-11-28: Qwen3.8 Flash Next, MTP draft, one 3090: fixed depth 1 accepted 84-87%, depth 2 lost to depth 1 (43.6 vs 51.1 o/s).
#include <cmath>
#include <cstddef>

struct spec_cum_fork {
    static constexpr int   N_BIN   = 8;
    static constexpr int   N_T     = 18;      // round sizes timed: 0 .. 17 drafts
    static constexpr float PRIOR   = 8.0f;    // drafts the prior rate weighs
    static constexpr float DECAY   = 0.995f;
    static constexpr float UNSEEN  = 0.10f;   // a round size not timed yet: this much of a round per extra draft (low, so it gets tried)
    static constexpr int   REPROBE = 64;      // rounds after which a size is tried again although its time said no (the cost moves with the context)

    float  acc[N_BIN], n[N_BIN];              // decayed counts: accepted, seen
    double t[N_T] = {};                       // ms of a round by drafts offered (EMA), 0: not timed
    int    since[N_T] = {};                   // rounds since that size ran

    spec_cum_fork() {
        for (int b = 0; b < N_BIN; ++b) {
            n[b]   = PRIOR;
            acc[b] = PRIOR * (1.0f - 0.75f * std::ldexp(1.0f, -b));   // the bin's middle probability: a calibrated draft
        }
    }
    static int bin(float p) {
        const float miss = p < 1.0f ? 1.0f - p : 0.0f;
        const int   b    = miss > 0.0f ? (int) std::floor(-std::log2(miss)) : N_BIN - 1;
        return b < 0 ? 0 : b >= N_BIN ? N_BIN - 1 : b;
    }
    float rate(float p) const { const int b = bin(p); return acc[b] / n[b]; }

    // ms of a round of k drafts: timed, or from the nearest timed smaller size
    double round_ms(int k) const {
        if (k >= N_T) { k = N_T - 1; }
        for (int j = k; j >= 0; --j) {
            if (t[j] > 0.0) { return t[j] * (1.0 + UNSEEN * (k - j)); }
        }
        return 1.0 + UNSEEN * k;
    }
    // k drafts are in the round with expected tokens E; the next has joint chance c: offer it?
    bool offer(int k, double E, double c) const {
        if (k + 1 >= N_T) { return false; }
        const double t0 = round_ms(k);
        const double t1 = t[k + 1] > 0.0 && since[k + 1] >= REPROBE ? t0 * (1.0 + UNSEEN) : round_ms(k + 1);
        return (E + c) * t0 > E * t1;
    }
    // a round that offered k drafts took ms (a gap far above that size's time is not a round: a prompt, an idle server)
    void observe_round(int k, double ms) {
        if (k < 0 || k >= N_T || ms <= 0.0) { return; }
        for (int j = 0; j < N_T; ++j) { since[j]++; }
        since[k] = 0;
        if (t[k] > 0.0 && ms > 5.0 * t[k]) { return; }
        t[k] = t[k] > 0.0 ? t[k] + 0.1 * (ms - t[k]) : ms;
    }
    // a verified round: n_offered drafts of probabilities probs, the first n_accepted accepted. The draft after the first rejected one tells nothing.
    void observe(const float * probs, size_t n_offered, size_t n_accepted) {
        for (size_t i = 0; i < n_offered && i <= n_accepted; ++i) {
            const int b = bin(probs[i]);
            n[b]   = n[b] * DECAY + 1.0f;
            acc[b] = acc[b] * DECAY + (i < n_accepted ? 1.0f : 0.0f);
        }
    }
};
