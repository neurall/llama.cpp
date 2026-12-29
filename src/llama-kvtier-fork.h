// KV tier ladder decisions (qkv-ram-fallback), pure functions so tests/test-kvtier-fork.cpp can run them with no GPU and no model; llama-context.cpp (kv_fit_select) and
// llama-moecache-fork.cpp (llama_moe_cache_kv_ram_fork) call these.
//   tiers: 0 f16, 1 q8_0/q8_0, 2 q4_0/q4_0 (all converted in place in the pool), 3 RAM (whole layers' KV in host memory)
//   --moe kv-fallback=f16,k8v8,k4v4  the tiers allowed, f16 included (default KVX_DEFAULT; "none": f16 only, nothing after it). A tier not in the list is off: "k8v8"
//   starts at q8_0. RAM is the last resort of every list but "none" (user 2026-11-11: "only then move kv to ram as last possible option to keep running"); "ram" alone puts
//   every layer's KV in host memory from the first token (the A/B arm). Order: the cheapest listed tier that holds the request with the experts at their floor (one
//   layer per size class kept behind the KV zone), RAM last (kvx_select).
#pragma once
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>
#include "ggml.h"

static const char * const KVX_DEFAULT = "f16,k8v8,k4v4";

// Tier ids (stable: ids 0-3 keep their old meaning) and the order they are tried in (rank: fewer bytes a cell = higher). 2026-12-09: mixed and 3-bit steps
// (user: "q8 q4 step between q8 and q4 when kv mem runs out", "add tq as last", "and q8 tq"): K8V4 (q8_0 K, q4_0 V: K is the sensitive one), K8+TQ (q8_0 K, TBQ3_0 V),
// TQ (TBQ3_0 both). Bits a value: f16 16, k8v8 8.5, k8v4 6.5, k8tq 5.875, k4v4 4.5, tq 3.25 (tbq3_0: one scale per 64 values since 2026-12-09). Off until listed (kv-fallback) until perplexity says otherwise.
enum { KVX_F16 = 0, KVX_K8V8 = 1, KVX_K4V4 = 2, KVX_RAM = 3, KVX_K8V4 = 4, KVX_K8TQ = 5, KVX_TQ = 6, KVX_N = 7 };
static const char * const KVX_WORD[KVX_N] = { "f16", "k8v8", "k4v4", "ram", "k8v4", "k8tq", "tq" };
static const char * const KVX_NAME[KVX_N] = { "f16", "q8_0/q8_0", "q4_0/q4_0", "RAM", "q8_0/q4_0", "q8_0/tbq3_0", "tbq3_0/tbq3_0" };
static const int KVX_RANK[KVX_N] = { 0, 1, 4, 6, 2, 3, 5 };
static inline int kvx_rank(int t) { return t >= 0 && t < KVX_N ? KVX_RANK[t] : -1; }
static inline bool kvx_in_place(int t) { return t >= 0 && t < KVX_N && t != KVX_RAM; }
// the tokens tier t holds (caps of llama_kv_fit_caps or a test's struct with the same fields)
template <class C> static size_t kvx_cap(const C & c, int t) {
    switch (t) {
        case KVX_F16:  return c.f16;  case KVX_K8V8: return c.k8v8; case KVX_K4V4: return c.k4v4; case KVX_RAM: return c.ram;
        case KVX_K8V4: return c.k8v4; case KVX_K8TQ: return c.k8tq; case KVX_TQ:   return c.tq;   default: return 0;
    }
}
// the lowest rank a request may take: min_tier when given, else the rank above the cache's own (RAM repeats)
static inline int kvx_lo_rank(int kv_tier, int min_tier) { return min_tier < 0 ? std::min(kvx_rank(kv_tier) + 1, KVX_RANK[KVX_RAM]) : kvx_rank(min_tier); }

// the tiers a kv-fallback list allows, ascending (a list that names no tier: f16 only, as "none"). Words are matched without case or blanks; a word that is none of them is left out of the tiers and, with `unknown`,
// reported (a typo like "RAM" or "q8" otherwise reads as "no fallback" and the refusal later prints the list as typed, which looks consistent with it); an empty list too.
static inline std::vector<int> kvx_allowed(const std::string & list, std::vector<std::string> * unknown = nullptr) {
    std::vector<int> allowed;
    if (list == "none") { return { 0 }; }
    if (list.empty() && unknown) { unknown->push_back("(empty list)"); }
    size_t i = 0;
    while (i <= list.size() && !list.empty()) {
        size_t j = list.find(',', i); if (j == std::string::npos) { j = list.size(); }
        std::string e = list.substr(i, j - i);
        e.erase(std::remove_if(e.begin(), e.end(), [](unsigned char c) { return c == ' ' || c == '\t'; }), e.end());
        for (char & c : e) { c = (char) tolower((unsigned char) c); }
        int w = -1;
        for (int t = 0; t < KVX_N; ++t) { if (e == KVX_WORD[t]) { w = t; } }
        if (w >= 0) { allowed.push_back(w); } else if (unknown) { unknown->push_back(list.substr(i, j - i)); }
        i = j + 1;
    }
    if (allowed.empty()) { allowed.push_back(0); }
    allowed.push_back(KVX_RAM);   // RAM: the last resort of every list but "none"
    std::sort(allowed.begin(), allowed.end(), [](int a, int b) { return kvx_rank(a) < kvx_rank(b); });   // tried from the cheapest tier up whatever the order of the list
    allowed.erase(std::unique(allowed.begin(), allowed.end()), allowed.end());
    return allowed;
}

// The tier a request of n_tokens needs: the lowest allowed tier at or above `lo` that holds it; -1 when none does.
// lo: min_tier when given (>= 0), else the tier above the cache's own (a request whose KV filled up goes higher, whatever the estimate said); the RAM tier repeats
// (a request that outgrows the layers moved so far moves more of them), so lo is at most 3. Caps: tokens each tier holds (llama_kv_fit_caps).
template <class C> static int kvx_select(const C & cp, const std::vector<int> & allowed, int kv_tier, int min_tier, size_t n_tokens) {
    const int lo = kvx_lo_rank(kv_tier, min_tier);
    for (int t : allowed) {
        if (kvx_rank(t) < lo) { continue; }
        if (n_tokens <= kvx_cap(cp, t)) { return t; }
    }
    return -1;
}

// What a call does when the KV refuses it. holds: by the estimate the format in force holds the request, so the slot refused for this pass or the estimate is wrong. In order:
// a smaller pass; the next lower format the list allows (q8_0, q4_0); a dense model's layer to RAM; the KV in RAM; stop (user 2026-12-26: "layer eviction after q4 downquant
// as default now prior going to ram as last option"; from 2026-12-23 until then the layers left before q4_0: --moe kv-fallback=f16,k8v8 gives that order).
// A call longer than the least pass stops instead of changing the format when the estimate holds it: the server sends it again in smaller calls.
// Glimmer 30B on 8 GB (2026-12-23) stopped at a 64-token pass with 19 layers still on the card: HTTP 500
enum kvx_step { KVX_STEP_PASS, KVX_STEP_FORMAT, KVX_STEP_LAYER, KVX_STEP_STOP };
static inline kvx_step kvx_refused_step(bool holds, uint32_t n_call, uint32_t pass, uint32_t least, int next_tier, bool layer_left) {
    if (holds && pass > least) { return KVX_STEP_PASS; }
    const bool longer = holds && n_call > least;
    if (kvx_in_place(next_tier) && (!longer || layer_left)) { return KVX_STEP_FORMAT; }
    return layer_left ? KVX_STEP_LAYER : next_tier >= 0 && !longer ? KVX_STEP_FORMAT : KVX_STEP_STOP;
}
// the format after the one in force when the slot refused although the estimate holds the request
static inline int kvx_next_step(int kv_tier) { return kvx_rank(kv_tier) < kvx_rank(KVX_K8V8) ? KVX_K8V8 : kvx_rank(kv_tier) < kvx_rank(KVX_K4V4) ? KVX_K4V4 : KVX_RAM; }
// The layers of a model without experts are entries of the pool, and the caps of the whole pool count their bytes as the KV's: f16 fitted until the last layer had left. tier:
// the pick from those caps. kept: the tokens each format holds with every layer on the card. The lowest format from tier on that sends no layer away; none does: the last
// format in place, and as few layers leave as that takes. RAM (tier) stays RAM: not even the last format holds the request in the whole pool
template <class C> static int kvx_select_layers(const C & kept, const std::vector<int> & allowed, int tier, size_t n_tokens) {
    if (!kvx_in_place(tier)) { return tier; }
    int last = tier;
    for (int t : allowed) {
        if (!kvx_in_place(t) || kvx_rank(t) < kvx_rank(tier)) { continue; }
        if (n_tokens <= kvx_cap(kept, t)) { return t; }
        last = t;
    }
    return last;
}
// the lowest format in place the list allows, from the one in force on: what the KV has before a layer leaves for it
static inline int kvx_last_in_place(const std::vector<int> & allowed, int tier) {
    for (int t : allowed) { if (kvx_in_place(t) && kvx_rank(t) > kvx_rank(tier)) { tier = t; } }
    return tier;
}
// a layer left: the format in force stays when it holds the request now. Without this the next lower format was asked for again: all 19 layers left and the KV went to q4_0
static inline bool kvx_keeps_format(int kv_tier, int min_tier, size_t n_tokens, size_t cap) { return (min_tier < 0 || kvx_rank(kv_tier) >= kvx_rank(min_tier)) && n_tokens <= cap; }

// The same with the layers ahead kept (user 2026-11-11: f16, q8_0, q4_0 in place, THEN shrink the layers held ahead, RAM last): cw holds each tier's tokens beside a
// prompt pass of the wanted size, cp beside the least pass. The lowest in-place tier that holds the request beside the wanted pass; none: the passes shrink, at the
// smallest KV the list allows in place (the last in-place tier that holds it at all); then RAM. With cp alone f16 was kept until not even a 64-token pass fitted
// (Qwen3.6 128k at 4.5 GiB a card: 485 passes of 64 tokens, 293 prompt tokens/s against 2194 with the KV at q8_0).
template <class C> static int kvx_select_pass(const C & cw, const C & cp, const std::vector<int> & allowed, int kv_tier, int min_tier, size_t n_tokens) {
    const int lo = kvx_lo_rank(kv_tier, min_tier);
    for (int t : allowed) { if (kvx_rank(t) >= lo && kvx_in_place(t) && n_tokens <= kvx_cap(cw, t)) { return t; } }
    for (auto it = allowed.rbegin(); it != allowed.rend(); ++it) { if (kvx_rank(*it) >= lo && kvx_in_place(*it) && n_tokens <= kvx_cap(cp, *it)) { return *it; } }
    for (int t : allowed) { if (kvx_rank(t) >= lo && t == KVX_RAM && n_tokens <= cp.ram) { return t; } }
    return -1;
}

// When no in-place tier holds the request beside the wanted pass, kvx_select_pass takes the smallest KV; that pays quality for nothing when a better tier runs the
// call in as few passes (b17360, Qwen3.8 15.5k at 8 GB: q4_0 on request 1 from an unmeasured pass estimate, f16 on request 2, same 2 passes; their first tokens
// differed). holds(t, pass): tier t holds n_tokens beside a pass of that many tokens. The cheapest in-place tier, at or above lo, whose largest pass (binary search
// in [64, pass_max]) gives the fewest passes of the call; -1: no in-place tier holds it even beside a 64-token pass.
template <class H> static int kvx_fewest_passes(const std::vector<int> & allowed, int lo, size_t n_tokens, size_t pass_max, H holds) {
    int best = -1; size_t best_n = SIZE_MAX;
    for (int t : allowed) {
        if (kvx_rank(t) < lo || !kvx_in_place(t) || pass_max < 64 || !holds(t, (size_t) 64)) { continue; }
        size_t a = 64, b = pass_max;   // holds(t, a) is true
        while (a < b) { const size_t m = a + (b - a + 1) / 2; if (holds(t, m)) { a = m; } else { b = m - 1; } }
        const size_t np = (n_tokens + a - 1) / a;
        if (np < best_n) { best_n = np; best = t; }   // allowed is cheapest first: a later tier wins only with fewer passes
    }
    return best;
}

// The engine's rule (llama_context::kv_fit_select): kvx_select_pass, and when its pick does not hold the request beside the wanted pass, the fewest-passes tier.
// caps_at(p): the caps beside a pass of p tokens (p <= 64: cp).
template <class C, class F> static int kvx_select_pass_fewest(const C & cw, const C & cp, const std::vector<int> & allowed, int kv_tier, int min_tier, size_t n_tokens,
                                                              size_t pass_max, F caps_at) {
    const int tier = kvx_select_pass(cw, cp, allowed, kv_tier, min_tier, n_tokens);
    if (tier < 0 || !kvx_in_place(tier) || n_tokens <= kvx_cap(cw, tier)) { return tier; }
    const int lo = kvx_lo_rank(kv_tier, min_tier);
    const int fp = kvx_fewest_passes(allowed, lo, n_tokens, pass_max, [&](int t, size_t p) { return n_tokens <= kvx_cap(p > 64 ? caps_at(p) : cp, t); });
    return fp >= 0 ? fp : tier;
}

// A sliding-window KV is a ring of the window plus one micro-batch (llama_kv_cache_iswa). The first reserve may cut the micro-batch to the card's free VRAM after the
// ring was made: the ring then keeps the cut's tokens as cells no pass reaches. Gemma 4 31B on one 24 GB card (2026-12-24): made for 4096 tokens, 5120 cells, 4000 MiB
// in f16; its passes are 2752 tokens: 3840 cells, 3000 MiB. With the larger ring f16 held 14592 tokens, a 15.9k request went to q8_0 and answered at 55 tokens/s
// against stock's 69. True: the ring, still empty and in no pool, is made again for the micro-batch that runs, which is then the context's largest.
// shortcut: only a model without experts. An expert model's pass may go back up once its pools exist (ub_up_fork), which a smaller ring would stop; upgrade when
// such a model's ring is measured against that
static inline bool kvx_ring_remake(uint32_t n_expert, uint32_t n_swa, bool swa, uint32_t ub_made, uint32_t ub_runs) {
    return n_expert == 0 && swa && n_swa > 0 && ub_runs < ub_made;
}

// The KV's start tier (user 2026-12-04: "one rule to decide f16 or q8 on model start could be how much % of vram say 1/4 of max ctx would take ... if more than 25%
// then q8 from start, as no ppl lost and many gb saved"): 1 (q8_0 K and V from the first request on) when the KV of a quarter of the context, as the records
// were created, takes more than a quarter of the card's memory; else 0 (the request's size picks the tier, kvx_select). kv: bytes of that quarter; total: the card's.
static inline int kvx_start_tier(size_t kv, size_t total) { return total > 0 && kv > total / 4 ? 1 : 0; }

// The forced start tier: --moe kv-start=<word> (an in-place tier: f16, k8v8, k4v4, k8v4, k8tq, tq; case and blanks ignored), else the old --moe kv-q8-start=0|1
// (0 f16, 1 k8v8). -1: neither given (kvx_start_tier decides), or a word that is no in-place tier (then *bad is set to it and the caller warns; kv-start wins).
static inline int kvx_start_opt(const char * word, const char * q8, std::string * bad = nullptr) {
    if (word) {
        std::string e = word;
        e.erase(std::remove_if(e.begin(), e.end(), [](unsigned char c) { return c == ' ' || c == '\t'; }), e.end());
        for (char & c : e) { c = (char) tolower((unsigned char) c); }
        for (int t = 0; t < KVX_N; ++t) { if (kvx_in_place(t) && e == KVX_WORD[t]) { return t; } }
        if (bad) { *bad = word; }
        return -1;
    }
    if (q8) { const int v = atoi(q8); return v == 0 ? KVX_F16 : v == 1 ? KVX_K8V8 : -1; }
    return -1;
}

// The start tier the kv-fallback list allows: st itself when listed, else the in-place listed tier nearest by rank (a tie takes the lower rank, the better
// quality: allowed is ascending); -1 when the list has no in-place tier.
static inline int kvx_start_allowed(int st, const std::vector<int> & allowed) {
    int best = -1, bd = 0;
    for (int t : allowed) {
        if (!kvx_in_place(t)) { continue; }
        const int d = std::abs(kvx_rank(t) - kvx_rank(st));
        if (best < 0 || d < bd) { best = t; bd = d; }
    }
    return best;
}

// --moe kv-keep-experts (default on, =0 off): f16 only while its rows take no more expert blocks than q8_0's would; else q8_0 when q8_0 holds the request. f16 on
// request 2 took 290 blocks from the experts on an 8 GB card (W10 RTX 4060, Inkling 2 Mini 12k: KV 0.95 -> 1.9 GB, decode 5616 -> 6642 ms a 128 steps, 2026-11-30).
// evict_f16, evict_q8: expert bytes the tier's KV takes beyond the zone and the free blocks now.
static inline int kvx_keep_experts(int tier, size_t evict_f16, size_t evict_q8, bool q8_holds) {
    return tier == 0 && q8_holds && evict_f16 > evict_q8 ? 1 : tier;
}

// No time estimate (the layout has no attention probe, or no cached blocks or link rate are known): the format in force stays. The byte rule above decided there
// until 2026-12-25: it has no magnitude, and what it reads is the cards' free blocks at one instant. GLM 5.3 Flash (MLA: no probe) on two 24 GB cards took q8_0
// for 27 MiB of 37 GiB of experts once CUDA's room was still lent at the decision: answers 23.90, 23.72 -> 23.10, 23.25 o/s, and q8_0's quality loss (rows
// 56381-56384). byte_rule: --moe kv-byte-rule=1, the rule as before
static inline int kvx_keep_no_estimate(int tier, size_t evict_f16, size_t evict_q8, bool q8_holds, bool byte_rule) {
    return byte_rule ? kvx_keep_experts(tier, evict_f16, evict_q8, q8_holds) : tier;
}

// --moe kv-keep-experts by time (user 2026-11-30: "estimators decide, measurement corrects"). The byte rule above took q8_0 on PC1 Qwen3.8 12k for 65 MiB of the
// coldest experts of 40 GiB and cost 17% of the prompt speed: q8_0's attention is slower, the misses of those blocks cost milliseconds.
// One cached expert block: its ask rate per token (uses per step / steps), its bytes, its service time per byte when it misses (us/byte: upload, RAM pool or SSD).
struct kvx_blk { double p, bytes, us_b; };
// The time f16's extra eviction costs (ms): the KV takes the bytes from the cache, the coldest blocks drop out first. Decode: each asks p per token and misses;
// a prompt pass of pass_tok tokens asks it at least once with 1 - (1 - p)^pass_tok, once per pass.
// shortcut: the zone takes the blocks at its addresses, the hot ones among them come back and push the coldest out; their one upload is not counted.
// Returns how many blocks go; blk is left sorted coldest first.
static inline size_t kvx_miss_ms(std::vector<kvx_blk> & blk, double evict, double n_pass, double pass_tok, double n_dec, double & pp_ms, double & dec_ms) {
    std::sort(blk.begin(), blk.end(), [](const kvx_blk & a, const kvx_blk & b) { return a.p < b.p; });
    pp_ms = dec_ms = 0.0;
    double took = 0.0;
    size_t n = 0;
    for (const kvx_blk & b : blk) {
        if (took >= evict) { break; }
        n++;
        took += b.bytes;
        const double ms = b.bytes * b.us_b / 1e3;
        dec_ms += n_dec * std::min(1.0, b.p) * ms;
        pp_ms  += n_pass * (1.0 - std::pow(1.0 - std::min(1.0, b.p), pass_tok)) * ms;
    }
    return n;
}
// The service time of one missed expert (us): a decode step's misses are computed on the CPU at the rate its own expert phases measured (cpu, GB/s), or uploaded over
// the link when the CPU computes none (cpu 0); mapped bytes come at the drive's rate when that is slower. W10, 2026-12-22: the link's 13.4 GB/s priced misses the CPU served
static inline double kvx_miss_us(double bytes, double link, double cpu, double mapped, double ssd) {
    return std::max(bytes / ((cpu > 0.0 ? cpu : link) * 1e3), ssd > 0.0 ? mapped / (ssd * 1e3) : 0.0);
}
// The other way round: `room` bytes come back to the cache and the hottest experts that are not on a card fill them. The time a decode step saves (ms): each
// asked p per token and missed. blk: the experts not cached; it is left sorted hottest first
static inline double kvx_fill_ms(std::vector<kvx_blk> & blk, double room) {
    std::sort(blk.begin(), blk.end(), [](const kvx_blk & a, const kvx_blk & b) { return a.p > b.p; });
    double ms = 0.0;
    for (const kvx_blk & b : blk) {
        if (b.bytes > room) { break; }
        room -= b.bytes;
        ms += std::min(1.0, b.p) * b.bytes * b.us_b / 1e3;
    }
    return ms;
}
// One layer's attention at c cells from n timed points C[0..n) (times t): linear between them, past the last the last segment's slope (the quadratic through
// 2k/8k/32k fell past 32k on Qwen3.8: 7.1 ms at 256k for 8.4 at 32k), never below 0.
static inline double kvx_att_at(const double * C, const double * t, int n, double c) {
    if (n < 2) { return n == 1 ? t[0] * c / C[0] : 0.0; }
    int k = 0;
    while (k + 2 < n && c > C[k + 1]) { k++; }
    return std::max(0.0, t[k] + (c - C[k]) * (t[k + 1] - t[k]) / (C[k + 1] - C[k]));
}
// The attention of one layer timed per KV type ([0] f16, [1] q8_0) at n cell counts up to the model's context: pp for T query tokens (a prompt pass), dec for
// one (a decode step), us, the median of the repeats.
// n_pp: the prompt shape is timed at the first n_pp counts only (a full pass at 256k cells takes seconds), past them the last slope.
// P, by: the attention alone (no write) at np pass lengths and the same first n_pp cell counts: how the cost of a cell changes with the length of the pass
struct kvx_att_pts { int n = 0, n_pp = 0; double T = 512, C[8] = {}, pp[2][8] = {}, dec[2][8] = {}; int np = 0; double P[4] = {}, by[2][4][8] = {}; };
// What q8_0's attention costs a request more than f16's (ms): every attention layer (win: 0 = sees the whole context, else its sliding window), the prompt's tokens
// at the prompt's mean cells, the answer's at the prompt plus half the answer. A sparse gate > 0: above it the attention gathers a fixed selection, priced at the gate.
// tot (if asked): each type's whole attention, ms: prompt f16, prompt q8_0, answer f16, answer q8_0.
static inline void kvx_att_extra_ms(const kvx_att_pts & a, const std::vector<double> & win, double gate, double n_prompt, double n_dec, double & pp_ms, double & dec_ms,
                                    double * tot = nullptr) {
    double t[4] = { 0.0, 0.0, 0.0, 0.0 };
    for (double w : win) {
        auto at = [&](double c) { c = w > 0.0 ? std::min(c, w) : c; return gate > 0.0 ? std::min(c, gate) : c; };
        const double cp = at(0.5 * n_prompt), cd = at(n_prompt + 0.5 * n_dec);
        for (int ty = 0; ty < 2; ++ty) {
            t[ty]     += n_prompt * kvx_att_at(a.C, a.pp[ty], a.n_pp > 0 ? a.n_pp : a.n, cp) / a.T / 1e3;
            t[2 + ty] += n_dec * kvx_att_at(a.C, a.dec[ty], a.n, cd) / 1e3;
        }
    }
    pp_ms = t[1] - t[0]; dec_ms = t[3] - t[2];
    if (tot) { for (int k = 0; k < 4; ++k) { tot[k] = t[k]; } }
}
// --moe kv-keep-experts correction: requests of one size bucket (4k x 2^b tokens) run with a KV type store their measured prompt and answer us per token under it.
static inline int kvx_bucket(size_t n_tokens) { int b = 0; while (b < 12 && ((size_t) 4096 << (b + 1)) <= n_tokens) { b++; } return b; }
// one request's measured us per token merged into the stored mean (n requests so far); a side without tokens keeps its mean
struct kvx_meas { double pp = 0.0, dec = 0.0; int n = 0; };
static inline kvx_meas kvx_meas_add(kvx_meas m, double pp_us, double dec_us) {
    const double w = 1.0 / (double) (m.n + 1);
    m.pp  = pp_us  > 0.0 ? (m.pp  > 0.0 ? m.pp  + w * (pp_us  - m.pp)  : pp_us)  : m.pp;
    m.dec = dec_us > 0.0 ? (m.dec > 0.0 ? m.dec + w * (dec_us - m.dec) : dec_us) : m.dec;
    m.n++;
    return m;
}
// f16 while its extra misses cost less time than q8_0's slower attention (or, once both are measured for this size, the faster measured tier); q8_0 only when it holds
// the request. f16_ms, q8_ms: what each tier costs the request more than the other.
static inline int kvx_keep_by_time(int tier, bool q8_holds, double f16_ms, double q8_ms) {
    return tier == 0 && q8_holds && f16_ms > q8_ms ? 1 : tier;
}

// The workload of the last requests (user 2026-11-30): the real prompt and answer tokens of each (the server's prompt_n and predicted_n), not max_tokens, which is a cap.
// Many big documents with short answers weigh the prompt; generation weighs the answer. An empty ring: the request's own prompt and max_tokens.
struct kvx_ring { static constexpr int N = 10; double p[N] = {}, a[N] = {}; int n = 0, at = 0; };
static inline void kvx_ring_add(kvx_ring & r, double prompt, double answer) {
    r.p[r.at] = prompt; r.a[r.at] = answer; r.at = (r.at + 1) % kvx_ring::N; r.n = std::min(r.n + 1, kvx_ring::N);
}
// the answer tokens to price: the ring's median answer, at most the request's max_tokens
static inline double kvx_ring_answer(const kvx_ring & r, double max_tok) {
    if (r.n == 0) { return max_tok; }
    std::vector<double> a(r.a, r.a + r.n);
    std::sort(a.begin(), a.end());
    const double med = r.n % 2 ? a[r.n / 2] : 0.5 * (a[r.n / 2 - 1] + a[r.n / 2]);
    return std::min(med, max_tok);
}
// the prompt's and the answer's share of the ring's tokens (w_in + w_out = 1; empty: from the request, prompt and max_tokens)
static inline void kvx_ring_weights(const kvx_ring & r, double prompt, double max_tok, double & w_in, double & w_out) {
    double P = 0.0, A = 0.0;
    for (int i = 0; i < r.n; ++i) { P += r.p[i]; A += r.a[i]; }
    if (r.n == 0) { P = prompt; A = max_tok; }
    w_in = P + A > 0.0 ? P / (P + A) : 0.5; w_out = 1.0 - w_in;
}

// --prefer (server-wide; also --moe prefer=, a request's "prefer" field): what the planner's levers serve. Words, combinable: speed | quality, input | output
// ("speed,output"). quality: f16, q8_0 only when f16 does not fit, never q4_0 or RAM. speed: the fastest KV by time. input / output: only the prompt's / the
// answer's time counts; both or neither: the whole request at max_tokens. Unset (empty): the workload ring prices the answer (kvx_ring_answer).
struct kvx_prefer { bool set = false, speed = false, quality = false, in = false, out = false; };
static inline bool kvx_prefer_parse(const std::string & v, kvx_prefer & p, std::string * bad = nullptr) {
    p = kvx_prefer();
    std::string w;
    bool ok = true;
    auto word = [&]() {
        if (w.empty()) { return; }
        if      (w == "speed")   { p.speed = true; }
        else if (w == "quality") { p.quality = true; }
        else if (w == "input")   { p.in = true; }
        else if (w == "output")  { p.out = true; }
        else { ok = false; if (bad) { *bad = w; } }
        p.set = true;
        w.clear();
    };
    for (char c : v) {
        if (c == ',' || c == '+' || c == ' ') { word(); } else { w += (char) tolower((unsigned char) c); }
    }
    word();
    if (ok && p.speed && p.quality) { ok = false; if (bad) { *bad = "speed and quality together"; } }
    if (!ok) { p = kvx_prefer(); }
    return ok;
}
static inline const char * kvx_prefer_values() { return "speed, quality, input, output (combinable: speed,output)"; }
// the tiers a preference allows (quality: f16 and q8_0 only), in the list's order
static inline std::vector<int> kvx_prefer_allowed(const kvx_prefer & p, std::vector<int> allowed) {
    if (!p.quality) { return allowed; }
    allowed.erase(std::remove_if(allowed.begin(), allowed.end(), [](int t) { return t > 1; }), allowed.end());
    return allowed.empty() ? std::vector<int>{ 0 } : allowed;
}
// the KV lever: quality keeps f16 where it fits (q8_0 only by the capacity rule before this); else the time pick over the parts the preference counts
static inline int kvx_keep_prefer(const kvx_prefer & p, int tier, bool q8_holds, double miss_pp, double miss_dec, double att_pp, double att_dec) {
    if (p.quality) { return tier; }
    const bool any = p.in || p.out;
    const double wi = !any || p.in ? 1.0 : 0.0, wo = !any || p.out ? 1.0 : 0.0;
    return kvx_keep_by_time(tier, q8_holds, wi * miss_pp + wo * miss_dec, wi * att_pp + wo * att_dec);
}

// no tier in the pool (the list is "ram" alone): the RAM tier moves every layer's KV, not only as many as the request needs
static inline bool kvx_ram_only(const std::vector<int> & allowed) { return !allowed.empty() && allowed.front() == KVX_RAM; }

// the RAM tier takes the pool's KV to q4_0 first when the list allows q4_0 and the cache is below it (the layers moved to host memory hold q4_0)
static inline bool kvx_ram_needs_q4(const std::vector<int> & allowed, int kv_tier) {
    return kvx_rank(kv_tier) < kvx_rank(KVX_K4V4) && std::find(allowed.begin(), allowed.end(), (int) KVX_K4V4) != allowed.end();
}

// cells a prompt's KV can grow to behind a lend0 and a fixed part F with combined row R while the lend grows by pc bytes per cell
static inline size_t kvx_cells(size_t tail_end, size_t lend0, size_t F, size_t R, size_t pc) {
    const size_t fl = lend0 + F;
    return R && tail_end > fl ? (tail_end - fl) / (R + pc) : 0;
}
// at most c_plain (kvx_cells' answer) beside a prompt pass of n tokens whose own lend grows with the cells: above c0 cells it borrows n x (p0 + (cells - c0) x s),
// s = (p1 - p0) / (c1 - c0) (the line between the start-up probes at c0 and c1 cells, p0 and p1 bytes per token; the pass cap reads the same line)
static inline size_t kvx_cells_grow(size_t tail_end, size_t F, size_t R, size_t pc, double n, double p0, double p1, size_t c0, size_t c1, size_t c_plain) {
    if (n <= 0.0 || R == 0 || c1 <= c0 || p1 <= p0 || c_plain <= c0) { return c_plain; }
    const double s    = (p1 - p0) / (double) (c1 - c0);
    const double room = (double) tail_end - (double) F - n * (p0 - s * (double) c0);
    const double cl   = room > 0.0 ? room / ((double) R + (double) pc + n * s) : 0.0;
    if (cl >= (double) c0) { return std::min(c_plain, (size_t) cl); }
    const double r0 = (double) tail_end - (double) F - n * p0;   // no room even at c0 cells: below them the pass borrows at most n x p0
    return std::min(c_plain, std::min(c0, r0 > 0.0 ? (size_t) (r0 / ((double) R + (double) pc)) : (size_t) 0));
}

// The host buffer of the RAM tier (allocated once): cells it holds for a budget of bytes when one cell of every layer takes r_all bytes and each of n_seg arrays is padded to
// 256 bytes (slack), at most cmax. 0 when the budget does not even cover the slack.
static inline size_t kvx_host_cells(size_t budget, size_t n_seg, size_t r_all, size_t cmax) {
    const size_t slack = (n_seg + 1) * 256;
    return r_all && budget > slack ? std::min(cmax, (budget - slack) / r_all) : 0;
}
// the cells the host buffer is sized for when n cells are needed: the next power of two (a later longer request regrows it, each regrow at least doubles), at least
// 4096. Never the record's whole context: a 10M-cell model pinned 67.5 GB of RAM for a 1085-cell request (Llama 4 Scout, 2026-12-19)
static inline size_t kvx_host_grow(size_t n) {
    size_t c = 4096;
    while (c < n) { c *= 2; }
    return c;
}
// an allocation is unreasonable when it asks more than the place it lands on holds, or more than 4x what its work needs plus 64 MiB (a growth step's headroom
// is 2x): the size alarm logs it (SIZE ALARM, run.py fails the row)
// the start-up estimates of a scheduler layout that was given up (the pipeline's 4 copies) are dropped before the new layout is measured: the estimate
// rule keeps the largest value seen per size, so the old graphs (64.5 GB at 16384 tokens on Llama 4) stayed and the KV room came out 0 tokens
template <class TokMap, class CellMap, class EstSet>
static inline size_t need_drop_estimates(TokMap & tok, CellMap & cells, EstSet & est) {
    size_t n = 0;
    for (auto e : est) { n += tok.erase(e); cells.erase(e); }
    est.clear();
    return n;
}
// the graph bytes at u tokens on the line through two probes (u0, s0) and (u1, s1), u0 < u1; a falling line is held flat at s1. One size probed twice (with and without
// token pieces): through the origin, or every smaller size looks as large as that one (DeepSeek V4.1, two users: 512 tokens "predicted at 100595 MiB", no start, 2026-12-29)
static inline double probe_predict_fork(uint32_t u0, size_t s0, uint32_t u1, size_t s1, uint32_t u) {
    if (u1 <= u0) { return (double) s1 * u / u1; }
    const double b = s1 > s0 ? (double) (s1 - s0) / (double) (u1 - u0) : 0.0;
    return (double) s1 + b * ((double) u - (double) u1);
}
// the pass length a memory with recurrent snapshots splits a call by: longer than the tokens it keeps together at a sequence's end (n_rs_seq + 1, split_equal asserts it).
// A call of one token on every card's parts named itself as the length: Qwen3.8 27B with draft, copying and two users aborted at the start (2026-12-29)
static inline uint32_t rs_pass_least_fork(uint32_t pass, uint32_t n_rs_seq, uint32_t most) {
    return n_rs_seq == 0 ? pass : std::max(pass, std::min(most, n_rs_seq + 2));
}
static inline bool size_unreasonable(size_t asked, size_t need, size_t cap) {
    return (cap > 0 && asked > cap) || asked > 4 * need + ((size_t) 64 << 20);
}
// its size, and the place of each layer array in it: every array holds host_cells rows of its stride, padded to 256 bytes; returns the bytes used by all of them
static inline size_t kvx_host_size(size_t host_cells, size_t r_all, size_t n_seg) { return host_cells * r_all + (n_seg + 1) * 256; }
static inline size_t kvx_host_used(size_t host_cells, const std::vector<size_t> & strides) {
    size_t used = 0;
    for (size_t st : strides) { used += (host_cells * st + 255) / 256 * 256; }
    return used;
}

// the K and V types a tier stores (RAM: tier 2's, q4_0 both)
static inline void kvx_types(int t, ggml_type & tk, ggml_type & tv) {
    switch (t) {
        case KVX_K8V8: tk = GGML_TYPE_Q8_0;   tv = GGML_TYPE_Q8_0;   break;
        case KVX_K4V4: case KVX_RAM: tk = GGML_TYPE_Q4_0; tv = GGML_TYPE_Q4_0; break;
        case KVX_K8V4: tk = GGML_TYPE_Q8_0;   tv = GGML_TYPE_Q4_0;   break;
        case KVX_K8TQ: tk = GGML_TYPE_Q8_0;   tv = GGML_TYPE_TBQ3_0; break;
        case KVX_TQ:   tk = GGML_TYPE_TBQ3_0; tv = GGML_TYPE_TBQ3_0; break;
        default:       tk = GGML_TYPE_F16;    tv = GGML_TYPE_F16;    break;
    }
}

// fa: the K-V pairs the CUDA build compiled (its "FA_QUANTS" feature: "all" or "q8_0-q8_0,q4_0-q4_0,..."); empty = no such backend (CPU, Vulkan) = every pair.
// A tier whose pair is not in it would run flash attention on the CPU: kvx_drop_unbuilt leaves it out. f16 (always compiled) and RAM (host KV) stay.
static inline const char * kvx_type_word(ggml_type t) {
    switch (t) { case GGML_TYPE_Q8_0: return "q8_0"; case GGML_TYPE_Q4_0: return "q4_0"; case GGML_TYPE_TBQ3_0: return "tbq3_0"; default: return "f16"; }
}
static inline bool kvx_pair_built(const std::string & fa, int t) {
    if (fa.empty() || fa == "all" || t == KVX_F16 || t == KVX_RAM) { return true; }
    ggml_type tk, tv; kvx_types(t, tk, tv);
    const std::string want = std::string(kvx_type_word(tk)) + "-" + kvx_type_word(tv);
    size_t i = 0;
    while (i <= fa.size()) {
        size_t j = fa.find_first_of(",;", i); if (j == std::string::npos) { j = fa.size(); }
        std::string w = fa.substr(i, j - i);
        while (!w.empty() && std::isspace((unsigned char) w.front())) { w.erase(w.begin()); }
        while (!w.empty() && std::isspace((unsigned char) w.back())) { w.pop_back(); }
        if (w == want) { return true; }
        i = j + 1;
    }
    return false;
}
static inline std::vector<int> kvx_drop_unbuilt(const std::vector<int> & allowed, const std::string & fa, std::vector<int> * dropped = nullptr) {
    std::vector<int> out;
    for (int t : allowed) { if (kvx_pair_built(fa, t)) { out.push_back(t); } else if (dropped) { dropped->push_back(t); } }
    return out;
}

// the head sizes of every model of the process (a target and its draft); a model without any (MLA, no attention layer known) makes it "any": empty
static inline std::vector<std::pair<int, int>> kvx_fa_dims(const std::vector<std::vector<std::pair<int, int>>> & models) {
    std::vector<std::pair<int, int>> r;
    for (const auto & m : models) {
        if (m.empty()) { return {}; }
        r.insert(r.end(), m.begin(), m.end());
    }
    return r;
}

// The flash-attention instances a run can call, for the CUDA tail area (ggml-cuda/fa-set-fork.h: "dk:dv:tk:tv;..."): the head sizes of the model's attention
// layers (dims; empty: any, as MLA, whose graph reads other sizes than its heads) against the K/V type pairs of its caches (types) and of every tier the run
// may convert them to (tiers, kvx_allowed), f16 always (the quantized K/V that a kernel converts first, and the f16 start). 2026-12-11: every instance loaded
// took 1982 MiB of a 3090 where Qwen3.8's 256/256 with f16, q8_0, q4_0 took 114.
static inline std::string kvx_fa_spec(const std::vector<std::pair<int, int>> & dims, std::vector<std::pair<int, int>> types, const std::vector<int> & tiers) {
    types.push_back({ GGML_TYPE_F16, GGML_TYPE_F16 });
    for (int t : tiers) { ggml_type a, b; kvx_types(t, a, b); types.push_back({ a, b }); }
    std::sort(types.begin(), types.end());
    types.erase(std::unique(types.begin(), types.end()), types.end());
    std::vector<std::pair<int, int>> ds = dims.empty() ? std::vector<std::pair<int, int>>{ { 0, 0 } } : dims;
    std::sort(ds.begin(), ds.end());
    ds.erase(std::unique(ds.begin(), ds.end()), ds.end());
    std::string s;
    for (const auto & d : ds) {
        for (const auto & ty : types) {
            s += (s.empty() ? "" : ";") + std::to_string(d.first) + ":" + std::to_string(d.second) + ":" + std::to_string(ty.first) + ":" + std::to_string(ty.second);
        }
    }
    return s;
}
