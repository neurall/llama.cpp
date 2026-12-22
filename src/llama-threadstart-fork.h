#pragma once
// fork: the decode thread count decided before the first request (llama_context::thread_tune_feed's start mode, common_threads_at_start_fork), the pure part.
//
// Why before the first request: inside an answer the search ran two counts on alternate tokens. PC1, OLMoE IQ2_XXS without a card, 7 servers: 64 against 32
// threads stayed undecided over 8 answers of 1024 tokens in every one, and the answers ran on the comparison's lead, 32 in three servers and 64 in four.
//
// Why visits and not short alternating blocks: a thread that left the team spins for KMP_BLOCKTIME (200 ms, ggml-cpu.c) before it sleeps, on the SMT sibling of
// a core that computes. Blocks of 5 tokens (50 ms) after 48 or 64 threads therefore timed 32 threads with 16 or 32 spinners beside them: 10.45 ms a token
// against 8.04 in answers that stayed on 32, while 48 read 9.04 against 9.2, and the start took 48 (rc4, 2026-12-21: 110 o/s against 124).

#include <algorithm>
#include <cmath>
#include <vector>

// The threads that fill the memory: a thread reads a byte in 1/read1 (the start-up probe's rate of one thread) and computes on it in 1/kernel (its dot product on rows
// in cache), so bw * (1/read1 + 1/kernel) threads would do if none waited for another's reads. The rate bends there and is flat at twice that count: measured on a
// Threadripper 3975WX (one thread reads 19 of 128 GB/s), Q8_0 24 threads (computed 24), Q6_K 32 (25), Q4_K 40 (29), IQ4_XS 32 (35), Q3_K 32 (36), MXFP4 48 (40), and
// every IQ1 to IQ3 kernel wants all its threads (62 and more). All rates in GB/s of weights; 0: unknown.
static inline int thread_need(double bw, double read1, double kernel) {
    return bw > 0.0 && read1 > 0.0 && kernel > 0.0 ? (int) std::ceil(2.0 * bw * (1.0 / read1 + 1.0 / kernel)) : 0;
}
// The counts worth a visit, the computed start first. need (thread_need) within the true cores: memory is the limit, so that count and the cores; second threads on
// the cores add nothing. Above: compute is the limit. A second thread on three quarters of the cores first, which leaves CPUs to the system (14 of 16 gave 54.8 o/s
// against 50.6 on 12 and 46 on 16, Ryzen 9 8945HS, OLMoE IQ2_S, 2026-12-22), then the cores, a second thread on half of them, all threads.
static inline std::vector<int> thread_start_counts(int need, int cores, int all) {
    cores = cores > 0 ? std::min(cores, all) : all;
    std::vector<int> v;
    auto add = [&](int n) { if (n >= 1 && std::find(v.begin(), v.end(), n) == v.end()) { v.push_back(n); } };
    if (need > 0 && need <= cores) { add(need); add(cores); return v; }
    for (int n : { cores + (3 * (all - cores)) / 4, cores, (cores + all) / 2, all }) { add(n); }
    return v;
}

// Each count is visited, then visited again in the reverse order (a time that drifts with the context costs every count the same). A visit drops its tokens until
// the threads of the count before sleep (settle_us, at least one token), then samples sample_us (at least two tokens). A count that lost by more than `hopeless` in
// the first round is not visited again. The lowest mean wins; of counts closer than their own two visits lie apart, the one with fewer threads.
struct thread_ladder {
    double settle_us = 250e3, sample_us = 150e3, hopeless = 1.25;
    std::vector<int> n;                    // the counts, in the first round's order
    std::vector<double> v1, v2;            // a token's time by count: first and second visit (0: none)
    size_t step = 0;                       // 0 .. 2 * n.size() - 1
    int k = 0; double since = 0.0, sum = 0.0;   // this visit: sampled tokens, time since the change of count, sampled time
    int dropped = 0;

    void start(const std::vector<int> & counts) {
        n = counts; v1.assign(n.size(), 0.0); v2 = v1; step = 0; k = dropped = 0; since = sum = 0.0;
        if (n.size() < 2) { step = 2 * n.size(); }
    }
    bool   done() const { return step >= 2 * n.size(); }
    size_t at()   const { return step < n.size() ? step : 2 * n.size() - 1 - step; }
    int    now()  const { return done() ? best() : n[at()]; }
    double mean(size_t i) const { return v2[i] > 0.0 ? 0.5 * (v1[i] + v2[i]) : v1[i]; }

    // t: the time of a token that ran on now(). True when the last visit ended
    bool feed(double t) {
        if (done()) { return true; }
        if (dropped < 1 || since < settle_us) { since += t; ++dropped; return false; }
        sum += t; ++k;
        if (k < 2 || sum < sample_us) { return false; }
        (step < n.size() ? v1 : v2)[at()] = sum / k;
        const int ran = now();
        do { ++step; } while (!done() && step >= n.size() && v1[at()] > hopeless * *std::min_element(v1.begin(), v1.end()));
        k = 0; sum = 0.0;
        // the second round opens on the count the first one ended on: its threads run already
        const bool same = !done() && now() == ran;
        dropped = same ? 1 : 0; since = same ? settle_us : 0.0;
        return done();
    }
    // also before the end (the caller's tokens ran out): by the visits so far, the first count without any
    int best() const {
        int b = -1;
        for (size_t i = 0; i < n.size(); ++i) { if (v1[i] > 0.0 && (b < 0 || mean(i) < mean(b))) { b = (int) i; } }
        if (b < 0) { return n.empty() ? 1 : n[0]; }
        const auto apart = [&](size_t i) { return v2[i] > 0.0 ? 0.5 * std::fabs(v1[i] - v2[i]) : 0.0; };
        int r = b;
        for (size_t i = 0; i < n.size(); ++i) {
            if (v2[i] > 0.0 && n[i] < n[r] && mean(i) - mean(b) <= std::max(apart(i), apart(b))) { r = (int) i; }
        }
        return n[r];
    }
};
