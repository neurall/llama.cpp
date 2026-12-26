#pragma once
// fork: the stock micro-batch pipeline on the expert cache path. On two or more cards the static split overlaps the cards over a call's passes (Qwen3.6 12k,
// two RTX 3090: 8232 / 8836 prompt i/s), the cache path ran them in turns (one card's 6833 / 7053, 2026-11-26), and the cache path is the default for every
// MoE model (owner 2026-11-26: a loss to the static split is a bug). The pipeline keeps four copies of every card's inputs and never waits between passes, so
// nothing may move under a pass in flight: it runs while the cache holds every expert of its cached layers on the layer's own card (no stream into the blocks,
// no copy to another card) and each card's pool holds, beside those experts, the KV of the whole context and the lend of a full pass at the context's end
// (no eviction later). --moe pipe-stock: unset = this rule, 0 = off, 1 = on whatever the cache holds (research).
#include "llama-passbalance-fork.h"   // plx_schedule
#include <algorithm>
#include <limits>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

struct llama_pipe_in {
    bool    stock_ok    = false;   // the stock conditions: cards holding layers, every layer on a GPU, layer split, KV on the GPUs, async compute and events
    int     opt         = -1;      // --moe pipe-stock: -1 unset, 0 off, 1 on
    int64_t experts     = 0;       // experts of the cached layers
    int64_t at_home     = 0;       // of them held on their layer's own card
    int     cards_short = 0;       // cards whose pool cannot hold the KV of the whole context and a full pass's lend beside the experts it holds (-1: not known yet)
    bool    shared_bufs = false;   // a draft shares this context's compute buffers (LLAMA_SHARE_COMPUTE_BUFFERS=1, child schedulers)
};

// "" = on; otherwise why it is off (for the decision line)
static inline std::string llama_pipe_why_off(const llama_pipe_in & p) {
    if (!p.stock_ok) { return "the stock conditions do not hold (one card, a layer off the GPUs, row split, KV in RAM or no async events)"; }
    // the pipeline needs a scheduler with more copies, and one whose compute buffers a draft shares may not be replaced (GGML_ASSERT in sched_new:
    // Qwen4 + MTP draft with LLAMA_SHARE_COMPUTE_BUFFERS=1 aborted at its first decode, 2026-12-19); this holds for --moe pipe-stock=1 as well
    if (p.shared_bufs) { return "a draft shares the compute buffers (LLAMA_SHARE_COMPUTE_BUFFERS=1): the scheduler cannot take the pipeline's copies"; }
    if (p.opt == 0)  { return "--moe pipe-stock=0"; }
    if (p.opt > 0)   { return ""; }
    if (p.experts <= 0) { return "no expert layer in the cache"; }
    if (p.at_home < p.experts) { return std::to_string(p.experts - p.at_home) + " of " + std::to_string(p.experts) + " experts not on their layer's card (they stream)"; }
    if (p.cards_short != 0) { return p.cards_short < 0 ? "the room beside the experts is not known yet" : std::to_string(p.cards_short) + " card(s) cannot hold the whole context's KV and a full pass beside the experts"; }
    return "";
}

// of the experts a card does not hold (their bytes), how many go into the part of its pool a draft gives back for a prompt; all or none: one that streams turns the pipeline off
static inline int64_t llama_pipe_behind_draft(const std::vector<size_t> & miss, size_t draft) {
    size_t b = 0;
    for (const size_t m : miss) { b += m; }
    return b <= draft ? (int64_t) miss.size() : 0;
}

static inline bool llama_pipe_on(const llama_pipe_in & p) { return llama_pipe_why_off(p).empty(); }

// A draft context (an MTP head, DSpark, DFlash: no expert cache of its own) runs without the micro-batch pipeline. Its calls are a few tokens, a catch-up
// pass at most, so there is nothing to overlap over micro-batches, and it keeps one scheduler per call shape (draft_park) whose graphs all sit in the same
// area of the target's pool. Under the pipeline a scheduler copies its inputs on the host's stream after a wait for its OWN events only, so the next shape's
// copies overwrote bytes the previous shape's graph still read on the card: Qwen3.8 + MTP draft on 2 x 3090 at 100 W, the catch-up's KV row write read f32
// data as its row index (k_set_rows "Out of range Address" on card 1, 2026-12-02; per-shape schedulers since 11-29). Without the pipeline a scheduler's
// inputs go up on the card's own stream, behind every graph queued there before.
// --moe draft-pipe=1 (research): a draft takes the stock answer again, to test the scheduler's fence ledger (ggml-fence-ledger-fork.h) on the old trigger
static inline bool llama_pipe_ctx_on(bool stock_on, bool draft_ctx, int draft_opt = -1) { return stock_on && (!draft_ctx || draft_opt == 1); }

// The prompt paths while the pipeline runs: layer parallel computes each layer's experts on the layer's own card from its blocks, with no host step. The other
// paths copy layers to another card (the stream, the mix, the predictions' arms) or read each layer's picks back to the host (the prompt chain's uploads, the
// decode chain's CPU side), and a host wait per layer stops the host from queueing the next passes: the cards run in turns (Qwen3.6 12k, two RTX 3090,
// 2026-11-26: the planner took the prompt chain for a call under the pipeline, 78 waits of ~42 ms on its routers' ids). True: every other path sits out the call.
static inline bool llama_pipe_lp_only(bool pipe_runs, bool lp_ok) { return pipe_runs && lp_ok; }

// The room rule on one card's pool, in bytes: the pipeline never evicts under a pass in flight, so the pool must hold the experts it holds, the KV of the whole context, the draft
// and the lend of the pass it runs. The lend of a pass of t tokens at the context's cells is the line a + b x t (ppx_lend_line over the measured passes).
// Checking the cache path's largest pass (16384 tokens, 46 GiB at 262144 cells on Qwen3.6) turned the pipeline off on every start; the pipeline runs the stock tuner's passes.
static inline bool llama_pipe_pass_fits(double pool, double held, double kv, double draft, double a, double b, double t) {
    return held + kv + draft + a + b * t <= pool;
}
// the largest pass (a multiple of 256 tokens) the pool lends under that rule; 0: not even the line's constant fits
static inline uint32_t llama_pipe_max_pass(double pool, double held, double kv, double draft, double a, double b) {
    const double room = pool - held - kv - draft - a;
    if (room <= 0.0 || b <= 0.0) { return 0; }
    return (uint32_t) std::min(4294967295.0, room / b) / 256 * 256;
}

// A dense model over several cards: each card its own layers, the passes of a prompt overlap (the pipeline). The split of every pass by tokens has the same balance but copies the weights,
// refills them and cuts the graph into some 500 pieces a pass: Gemma 4 31B, 15795 tokens, two equal cards, 1431.5 against 1733.5 i/s, Glimmer 1.5 30B 2105.5 against 2439.7
// (rows 56558-56571, 2026-12-25). split_opt: --moe dense-split, "1" asks for the split.
static inline bool llama_pipe_dense(bool pipe_on, bool dense, const char * split_opt) {
    return pipe_on && dense && !(split_opt && std::string(split_opt) == "1");
}
// The step of the pass lengths: the matmul's tiles fill the card only at some lengths (q4_K 5376x21504 on an RTX 3090, us a token: 512 tokens 2.38, 544 2.50, 576 2.59, 640 2.33, 675 2.60,
// 704 2.50, 768 2.29; stock's matmul the same), so a calculated length between them loses 5 to 12 %. The smallest added length whose tokens cost no more than those of the base length.
// us[0]: the base length toks[0]; then the longer ones. 1: every length is as good
static inline uint32_t llama_pipe_step(const std::vector<int> & toks, const std::vector<double> & us) {
    for (size_t i = 1; i < toks.size() && i < us.size(); ++i) { if (us[i] / toks[i] <= us[0] / toks[0]) { return i == 1 ? 1 : (uint32_t) (toks[i] - toks[0]); } }
    return 1;
}
struct llama_mat_shape_fork { int type; int64_t cols, rows; int count; };   // count products of a matrix of this shape in one pass (llama_gpu_matrices_us_fork)
// The curve at every length the model's own matrices were timed at: the measured whole passes give the line, the matrices give what a length costs beside its line. The kernel cuts
// a product into tiles of 128 rows x 128 tokens; where the tiles do not fill the card's units evenly it splits them, 7 to 10 % slower a token (3090, 82 units: a matrix of 5120
// rows is 40 tiles a column, so 640, 896 and 1152 tokens lose and 512, 768, 1024, 1280 do not; Qwen3.8 27B, 2026-12-26). It depends on the matrices' heights, their types
// and the card, so it is measured, not a fixed step. toks, us: the measured passes, unchanged in the result; mm_toks, mm_us: the matrices' time in one pass, the same unit
static inline void llama_pipe_curve_by_matrices(std::vector<int> & toks, std::vector<double> & us, const std::vector<int> & mm_toks, const std::vector<double> & mm_us) {
    if (toks.size() < 2 || us.size() != toks.size() || mm_toks.size() < 2 || mm_us.size() != mm_toks.size()) { return; }
    const auto line = [](const std::vector<int> & x, const std::vector<double> & y, double p) {
        size_t i = 1;
        while (i + 1 < x.size() && p > x[i]) { ++i; }
        return y[i - 1] + (y[i] - y[i - 1]) * (p - x[i - 1]) / (x[i] - x[i - 1]);
    };
    std::vector<double> at;   // the matrices at the measured passes' lengths
    for (const int t : toks) { at.push_back(line(mm_toks, mm_us, t)); }
    std::vector<int> x; std::vector<double> y;
    size_t k = 0;
    for (size_t i = 0; i < mm_toks.size(); ++i) {
        while (k < toks.size() && toks[k] <= mm_toks[i]) { x.push_back(toks[k]); y.push_back(us[k]); ++k; }
        if (!x.empty() && x.back() == mm_toks[i]) { continue; }
        x.push_back(mm_toks[i]);
        y.push_back(std::max(1.0, line(toks, us, mm_toks[i]) + mm_us[i] - line(toks, at, mm_toks[i])));
    }
    for (; k < toks.size(); ++k) { x.push_back(toks[k]); y.push_back(us[k]); }
    toks = x; us = y;
}
// The pass of a pipelined call of n tokens (it was 512 for every model and length): k equal passes over `cards` cards take k + cards - 1 times one card's pass, so small passes pay a
// pass's fixed part more often and large ones leave the cards waiting longer at the start and the end. us: one layer's time on the slowest card at toks tokens (the start's
// probe, llama_gpu_layer_curve_fork), a line between two lengths; every card holds the same share of the layers, so the layer count drops out. fit: the largest pass there is
// room for. 0: nothing measured. more: what a pass of p tokens that ends at `end` cells costs beside the measured time (attention over the cells before it), in us's unit
static inline uint32_t llama_pipe_best_pass(uint32_t n, int cards, const std::vector<int> & toks, const std::vector<double> & us, uint32_t fit, uint32_t step = 1,
                                            uint32_t cells0 = 0, const std::function<double(double p, double end)> & more = {}) {
    if (n == 0 || fit == 0 || cards < 1 || toks.size() < 2 || us.size() != toks.size()) { return 0; }
    auto layer = [&](double p) {
        size_t i = 1;
        while (i + 1 < toks.size() && p > toks[i]) { ++i; }
        return us[i - 1] + (us[i] - us[i - 1]) * (p - toks[i - 1]) / (toks[i] - toks[i - 1]);
    };
    uint32_t best = 0;
    double   least = 0.0;
    if (step > 1 && fit >= step && n > step) {   // whole tiles of the card's matmul (llama_pipe_step), the last pass takes the rest
        for (uint32_t p = step; p <= std::min(fit, (n + step - 1) / step * step); p += step) {
            const uint32_t k = (n + p - 1) / p, q = std::min(p, n), rest = n - (k - 1) * p;
            double t = (k - 1) * layer(q) + layer(rest) + (cards - 1) * layer(q);
            if (more) {
                for (uint32_t i = 1; i <= k; ++i) { t += more(i < k ? q : rest, (double) cells0 + std::min(n, i * p)); }
                t += (cards - 1) * more(q, (double) cells0 + n);
            }
            if (best == 0 || t < least) { best = q; least = t; }
        }
        return best;
    }
    for (uint32_t k = (n + fit - 1) / fit; k <= std::max(1u, n / 32); ++k) {   // 32: the smallest prompt pass the engine takes
        const uint32_t p = (n + k - 1) / k;
        const double   t = (k + cards - 1) * layer(p);
        if (best == 0 || t < least) { best = p; least = t; }
    }
    return best;
}
// A length for every pass of a pipelined call, first to last, by the shared search (plx_schedule): each pass is priced where it stands (`more`: the attention kinds' cost over the
// cells before it), so a prompt whose attention changes its type along the way gets other lengths there. Passes that follow each other over `cards` cards take the sum of one
// card's times plus (cards - 1) times the longest pass (two or more equal stages): the search's price per token of the largest pass. Empty: nothing measured
static inline std::vector<uint32_t> llama_pipe_lengths(uint32_t n, int cards, const std::vector<int> & toks, const std::vector<double> & us, uint32_t fit, uint32_t step, uint32_t cells0,
                                                       uint32_t least, const std::function<double(double p, double end)> & more) {
    std::vector<uint32_t> r;
    if (n == 0 || fit == 0 || cards < 1 || toks.size() < 2 || us.size() != toks.size()) { return r; }
    const auto stage = [&](double p) {
        size_t i = 1;
        while (i + 1 < toks.size() && p > toks[i]) { ++i; }
        return us[i - 1] + (us[i] - us[i - 1]) * (p - toks[i - 1]) / (toks[i] - toks[i - 1]);
    };
    const double longest = (double) std::min(n, fit);
    for (const plx_pass & e : plx_schedule(n, fit, least, step, (cards - 1) * stage(longest) / longest, [&](uint32_t done, uint32_t p) {
        plx_pass e;
        e.us = stage(p) + (more ? more((double) p, (double) cells0 + done + p) : 0.0);
        return e;
    })) { r.push_back(e.n); }
    return r;
}
// Where a call's state is saved inside it: the last border between two passes that leaves at least a pass of the longest length behind it (what follows a prompt's text may change by
// more than its last tokens). The tokens before that border; 0: the call has no such border
static inline uint32_t llama_pipe_save_at(const std::vector<uint32_t> & lens) {
    uint64_t left = 0, top = 0;
    for (const uint32_t p : lens) { left += p; top = std::max<uint64_t>(top, p); }
    uint32_t at = 0, done = 0;
    for (size_t i = 0; i + 1 < lens.size(); ++i) {
        done += lens[i]; left -= lens[i];
        if (left >= top) { at = done; }
    }
    return at;
}
// The end of a prompt that is cut off as its own call, so that the server can save a checkpoint before it: one pass of the prompt's own calculated size, the cut on a multiple of
// `align` cells (the KV's pads). The pipeline runs empty at the cut, so the tokens behind it pay the cards' waiting a second time: the end was the largest pass that fits
// (Gemma 4 31B, 15795 tokens: 2632 of them took 1.85 s of 8.97, 1420 i/s against 1880 before the cut; 2026-12-25). n tokens end at `end` cells. 0: nothing measured
static inline uint32_t llama_pipe_last_call(uint32_t n, uint32_t end, uint32_t align, uint32_t p) {   // p: the planner's pass for these n tokens
    if (p == 0 || align == 0 || end < n) { return p; }
    return std::min(n, p + (end - p) % align);
}
static inline uint32_t llama_pipe_last_call(uint32_t n, uint32_t end, uint32_t align, int cards, const std::vector<int> & toks, const std::vector<double> & us, uint32_t fit, uint32_t step = 1) {
    return llama_pipe_last_call(n, end, align, llama_pipe_best_pass(n, cards, toks, us, fit, step));
}

// How many of a model's layers each card of the pipeline holds, in the cards' order: a prompt's passes follow each other at the pace of the slowest card, so the layers go
// where the largest (work / rate) is least. The split by free memory counts the output matrix as a layer and every card as equally fast (Gemma 4 31B, two equal cards: 31 and 29
// layers, 345 and 314 ms a pass, 11 % of the second card's time waiting, 2026-12-25; Qwen3.8 27B with the second card at 100 W: 33 and 31 layers, the first card waited 6.9 s of
// 11.9; 47 and 18: 1787 i/s and 34.3 o/s against 1081 and 29.7, 2026-12-26). need: each layer's bytes with its KV, out_b: the output's on the last card. A card that cannot hold as
// many takes what fits, the others the rest. Empty: the cards do not hold the model together, the split by memory stays. rate: 0 or empty where nothing is measured = equal cards.
// work: what a pass costs in each layer, any unit; empty = every layer the same. A draft layer behind the model's own layers costs a prompt nothing: counted as one, Qwen3.8 27B got
// 33 and 32 of its 65 layers, 33 and 31 of the 64 a prompt computes, and the second card stood still 17 % of the prompt (2026-12-26)
static inline std::vector<int> llama_pipe_layers(const std::vector<double> & need, double out_b, const std::vector<double> & free_b, std::vector<double> rate, std::vector<double> work = {}) {
    const size_t n = free_b.size(), L = need.size();
    if (n < 2 || L < n) { return {}; }
    if (rate.size() != n || std::any_of(rate.begin(), rate.end(), [](double r) { return !(r > 0.0); })) { rate.assign(n, 1.0); }
    // no weight sizes known (a model made in memory): with no work anywhere every layer went to the last card, and the tests of two cards ran on one (2026-12-26)
    if (work.size() != L || std::none_of(work.begin(), work.end(), [](double w) { return w > 0.0; })) { work.assign(L, 1.0); }
    std::vector<double> nb(L + 1, 0.0), wk(L + 1, 0.0);
    for (size_t l = 0; l < L; ++l) { nb[l + 1] = nb[l] + need[l]; wk[l + 1] = wk[l] + work[l]; }
    // one range of the row a card: pace[l] = the least time of the slowest card with the first l layers on the cards so far, from[i][l] = where card i's range starts then
    const double none = std::numeric_limits<double>::infinity();
    std::vector<double> pace(L + 1, none);
    std::vector<std::vector<size_t>> from(n, std::vector<size_t>(L + 1, 0));
    pace[0] = 0.0;
    for (size_t i = 0; i < n; ++i) {
        std::vector<double> next(L + 1, none);
        for (size_t l = 0; l <= L; ++l) {
            for (size_t j = 0; j <= l; ++j) {
                if (pace[j] == none || nb[l] - nb[j] + (i + 1 == n ? out_b : 0.0) > free_b[i]) { continue; }
                const double t = std::max(pace[j], (wk[l] - wk[j]) / rate[i]);
                if (t < next[l]) { next[l] = t; from[i][l] = j; }
            }
        }
        pace = next;
    }
    if (pace[L] == none) { return {}; }
    std::vector<int> k(n, 0);
    for (size_t i = n, l = L; i-- > 0; l = from[i][l]) { k[i] = (int) (l - from[i][l]); }
    return k;
}

// The times of the passes of one call that overlap over the cards, from the stamps of each card's part of a pass (ggml_backend_sched_pipe_passes_fork): t0 where it starts, behind the
// copies of its inputs, t1 where it ends. A card runs the passes one after the other, so between its end of the pass before (p1, empty: this is the call's first) and its start of this one
// it stands still: for its turn in the first pass, then for the card before it or for the host. Returns the pass's time: from the last card's end of the pass before to its end of this one.
static inline int64_t llama_pipe_pass_us(const std::vector<int64_t> & t0, const std::vector<int64_t> & t1, const std::vector<int64_t> & p1, std::vector<int64_t> & busy, std::vector<int64_t> & idle) {
    const size_t n = t0.size();
    const bool   first = p1.size() != n;
    busy.assign(n, 0); idle.assign(n, 0);
    if (n == 0 || t1.size() != n) { return 0; }
    for (size_t i = 0; i < n; ++i) {
        busy[i] = t1[i] - t0[i];
        idle[i] = std::max<int64_t>(0, t0[i] - (first ? t0[0] : p1[i]));
    }
    return t1[n - 1] - (first ? t0[0] : p1[n - 1]);
}
