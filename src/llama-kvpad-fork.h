// How many cells a decode graph reads. Pure functions, tested by tests/test-kvpad-fork.cpp.
//
// A graph reads the cache's cells rounded up to 256 (llama_kv_cache::get_n_kv), so that it can be reused: in decode the count steps once per 256 tokens, and
// each step builds the whole graph again and captures its CUDA graphs again. Qwen3.8-Flash-Next on one RTX 3090 (2026-11-19, perf of the decode thread):
// 62 ms a step with the card idle (kernel launches under capture 18, the scheduler's tables 11, capture host code 16, build + split + allocation 9) against
// 12.9 ms a token: 2% of the decode time. A one-token pass therefore rounds up further, over rows the KV zone already backs and keeps zero.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <vector>

// The pools (groups of kpool cells) a sparse layer's graph scores: every pool the cells the graph reads can hold, rounded to 64 with one pool spare, never fewer
// than the n_pool in use. Counted from the pools in use alone, the shape changed every 64 pools (256 tokens at 4 cells a pool) while the graph read 1024 cells:
// every kept plan of Qwen4 was built again 4 times as often as its cells asked for, 18 of 20 refusals of an answer with copying (2026-12-27, 14 ms each).
// n_kv 0: the pools in use alone.
static inline uint32_t llama_kpool_graph_fork(uint32_t n_pool, uint32_t n_kv, uint32_t kpool) {
    const uint32_t n = std::max(n_pool, n_kv / std::max(1u, kpool));
    return std::max(64u, (n + 1 + 63) / 64 * 64);
}

// The pad of a one-token pass from what a rebuild costs against a token (both measured by the context, microseconds): one rebuild per pad tokens may take half
// a percent of the decode time. 256 (the rule for every other pass) until both are known. Never past 2048: the cells past the ones in use are read and masked,
// by attention that reads every cell at a cost per cell (the measured models: under 0.4 us a cell for a token, a few percent of what the rebuilds cost).
static inline uint32_t llama_kv_decode_pad_fork(double rebuild_us, double token_us) {
    if (!(rebuild_us > 0.0) || !(token_us > 0.0)) { return 256; }
    const double need = rebuild_us / (0.005 * token_us);
    uint32_t p = 256;
    while (p < 2048 && (double) p < need) { p *= 2; }
    return p;
}

// The pad a context goes on with after a measurement. It starts at 1024 (the measured models: a rebuild costs 50 to 100 ms, a token 13 to 55 ms, a
// padded cell under 0.4 us) and only gives the wider reads up when rebuilds turned out cheap (CPU decode: no capture, slow tokens): a quarter of the
// current pad or less. Every other change would build the graph once more for a gain inside the noise.
// With the cost of reading one more cell in a one-token pass known (cell_us: every attention layer, from the attention probe), the pad is the one of 256 ..
// 2048 that costs a token least: a rebuild per pad tokens plus the cells read past the 256-rounding, (pad - 256) / 2 on average. OLMoE (2026-12-10: 4.3 ms
// a rebuild, 2.25 ms a token, 0.17 us a cell) read up to 1024 under the rule above: ~0.07 ms a token against 0.017 at 256, its whole gap to stock (504 vs
// 519 o/s). Unknown cell cost (0): the rule above.
// cell_known: cell_us is a measured or calculated value, so 0 is a cost of zero (no layer reads every cell) and not "unknown": the pad is then the largest,
// the one with the fewest rebuilds. GLM 5.3 Flash (2026-12-25: 226.1 ms a rebuild, 282.32 ms a token, no probe on its MLA layout so cell_us 0) took 256
// under the rule above, 0.88 ms a token for rebuilds against 0.11 at 2048, because a missing input was read as a value. False (the default): 0 is unknown.
static inline uint32_t llama_kv_decode_pad_cost_fork(double rebuild_us, double token_us, double cell_us, bool cell_known = false) {
    if (!(cell_us > 0.0 || (cell_known && cell_us == 0.0)) || !(rebuild_us > 0.0) || !(token_us > 0.0)) { return llama_kv_decode_pad_fork(rebuild_us, token_us); }
    uint32_t best = 256;
    double best_us = rebuild_us / 256.0;
    for (uint32_t p = 512; p <= 2048; p *= 2) {
        const double us = rebuild_us / p + cell_us * (p - 256) / 2.0;
        if (us < best_us) { best = p; best_us = us; }
    }
    return best;
}

static inline uint32_t llama_kv_decode_pad_next_fork(uint32_t cur, double rebuild_us, double token_us, double cell_us = 0.0, bool cell_known = false) {
    const uint32_t m = llama_kv_decode_pad_cost_fork(rebuild_us, token_us, cell_us, cell_known);
    return (uint64_t) m * 4 <= cur ? m : cur;
}

// The pad decided at the start, before the first request, and kept as long as the process runs. The rule above ran in the middle of request 1 (32 tokens behind its
// first rebuild), so that request read one width and every later one another, and a prompt asked twice got two texts (Gemma 4 31B, 2026-12-25: 1024, then 256).
// us: the times of answer tokens decoded one by one, the first of them building its graph again. Returns how many tokens it wants timed before it can say, 0
// when `pad` holds the answer: the pad of the least cost by llama_kv_decode_pad_cost_fork when that saves more than half a percent of a token against 1024,
// else 1024. A smaller gain lies inside the noise of a few tokens: the pick would flip from start to start, and the texts with it. Five tokens tell most
// models (a rebuild of 6 ms against 28 ms a token cannot matter once in 1024 tokens); the others get 16, the steady ones behind the first eight.
static inline int llama_kv_decode_pad_start_fork(const double * us, int n, double cell_us, bool cell_known, uint32_t & pad) {
    pad = 1024;
    if (!(cell_us > 0.0) && !cell_known) { return 0; }   // what a cell costs is not known: nothing to weigh
    if (n < 5) { return 5; }
    std::vector<double> steady(us + (n < 16 ? 4 : 8), us + (n < 16 ? 5 : 16));
    std::sort(steady.begin(), steady.end());
    const double token = steady[steady.size() / 2], rebuild = std::max(0.0, us[0] + us[1] + us[2] + us[3] - 4.0 * token);
    const auto   cost  = [&](uint32_t p) { return rebuild / p + cell_us * (p - 256) / 2.0; };
    const uint32_t best = llama_kv_decode_pad_cost_fork(rebuild, token, cell_us, true);
    if (cost(1024) - cost(best) <= 0.005 * token) { return 0; }
    if (n < 16) { return 16; }
    pad = best;
    return 0;
}

// The two measured numbers of that rule, from the passes of the target context in the order they end. A token's time is the time between the ends of two
// consecutive one-token passes of one request with nothing else between them. The first one-token pass after anything else (a pass of more tokens, a new
// request, the idle time before it) has no time: its sample is dropped, and a rebuild at it opens no window, because the time since the one-token pass
// before it holds the whole prompt or the pause between two requests. The next rebuild of the request is measured instead (the cells read step as the
// answer grows). The window is the one the context always used: the first 4 passes from a rebuild against 4 steady ones (passes at least 8 behind a
// rebuild or a break, running mean), told once 32 passes followed the rebuild with no break.
// Gemma 4 31B on two RTX 3090, a prompt of 12k tokens (2026-12-24): the graph is built again at the first answer token, and the window after it, timed from
// the last one-token pass of the request before, read "building a decode graph again costs 28139.2 ms against 29.39 ms a token": the pad stayed at 1024.
// LLAMA_GRAPH_WHY=1 on the same run: 2.0 to 4.3 ms a rebuild.
// n_tokens: the tokens of the pass. end_us: when it ended. rebuilt: its graph was built again. other: something that is no answer token came since the
// pass before (a new request, a pass of a prompt call). True once, with both numbers, at the first valid window; nothing is measured after it.
struct llama_kv_pad_sampler_fork {
    double  tok_us = 0.0, win_us = 0.0;
    int     n_since = 1 << 30;   // passes since the last rebuild or break
    bool    win_open = false, done = false;
    int64_t prev_end = 0;        // the end of the one-token pass before this one; 0: something else came between
    bool pass(uint32_t n_tokens, int64_t end_us, bool rebuilt, bool other, double & rebuild_us, double & token_us) {
        if (done) { return false; }
        if (n_tokens != 1 || other) { prev_end = 0; win_open = false; }
        if (n_tokens != 1) { return false; }
        const bool   timed = prev_end > 0;
        const double t     = (double) (end_us - prev_end);
        prev_end = end_us;
        if (rebuilt || !timed) { n_since = 0; win_us = 0.0; win_open = rebuilt && timed; }   // the passes after a break are no steady ones either
        if (timed) {
            if (n_since < 4) {
                win_us += t;
            } else if (n_since >= 8) {
                tok_us = tok_us > 0.0 ? 0.9 * tok_us + 0.1 * t : t;
            }
        }
        if (win_open && n_since == 32) {
            win_open = false;
            done     = true;
            rebuild_us = std::max(0.0, win_us - 4.0 * tok_us);
            token_us   = tok_us;
            return true;
        }
        if (n_since < (1 << 30)) { n_since++; }
        return false;
    }
};

// The cells a one-token pass reads. `base`: the count of every other pass (the cells in use rounded up to 256, at most the cache's size). `backed`: the cells
// whose rows are the cache's and finite on every card (the zone's horizon; everything for a cache laid out whole). Never below `base`: when the zone backs
// fewer, the pass that needs them grows it as before.
// `ring`: a sliding-window cache whose cells in use stay near its window (llama_kv_cache::ring_low_fork). It does not grow, so reading further spares no
// rebuild: every cell past `base` is read and masked for nothing. Gemma 4 31B on two cards (2026-12-24; window 1024 from its GGUF, a ring of 5120 cells
// in the pool, 1535 in use): each of its 50 window layers read 2048 cells and more for an answer token, where the stock path's ring of 1536 cells capped
// the read at 1536: 50 and 66 us a layer against 42, 2.7% of the answer speed.
// `whole`: the wide count or `base`, nothing between them: a count that follows how far the zone happens to reach differs from one request to the next, and the
// attention rounds each width differently (kvz_answer_cells, llama-kvzone-fork.h). False: as many of the wide rows as are backed, as before 2026-12-25.
static inline uint32_t llama_kv_n_kv_decode_fork(uint32_t base, uint32_t size, uint32_t pad, uint64_t backed, bool ring = false, bool whole = true) {
    if (pad <= 256 || ring) { return base; }
    const uint64_t wide = ((uint64_t) base + pad - 1) / pad * pad;
    const uint64_t cap  = backed / 256 * 256;
    if (whole) { return (uint32_t) (cap >= std::min<uint64_t>(size, wide) ? std::min<uint64_t>(size, wide) : base); }
    return (uint32_t) std::min<uint64_t>(size, std::max<uint64_t>(base, std::min(wide, cap)));
}

// The cache whose laid rows are that `backed`: a draft without a KV of its own reads the rows of the target's cache (`other`), and the pool knows the rows by
// that owner. Asked by its own address the draft met the zone's count, not the ring's, and its reads ran past the ring (Gemma 4's draft, 2026-12-23).
template <typename T> static inline const T * llama_kv_rows_owner_fork(const T * self, const T * other) { return other ? other : self; }

// The first cell of a one-token pass's mask (llama_kv_cache::kq_mask_k0: the cells before it are visible to the token). `k0_first`: the multiple of 256 at or
// before the token's cell, the start of every other pass. The mask keeps one start and one width (the pad) for as long as the graph keeps its cells: a start
// that follows the token would move every 256 tokens and the graph would be built again for it.
static inline uint32_t llama_kv_decode_k0_fork(uint32_t k0_first, uint32_t n_kv, uint32_t pad) {
    if (pad <= 256) { return k0_first; }
    return std::min(k0_first, n_kv > pad ? n_kv - pad : 0u);
}

// A decode-sized call: one token, or the few tokens of a draft window's verify call and of a draft context's catch-up. Its graph reads the decode pad as a
// one-token pass does. The pad was a one-token pass's alone: a verify call of 2 tokens read the cells in use rounded up to 256, so its graph was built again
// every 256 tokens, and twice when the call's two cells lay on both sides of the step (the cells grew for its last token, the mask start moved for its first
// one in the call after). Qwen3.8-Flash-Next with its MTP draft, depth 1, one RTX 3090 (2026-11-29): 2 or 3 calls of 42 ms instead of 21 ms per 256 tokens,
// 1.2 to 1.7% of the decode time. At most the smallest prompt pass (llama-context.cpp: k_pass_granule, a static_assert there keeps the two equal).
static constexpr uint32_t k_kv_decode_call_max = 32;
static inline bool llama_kv_decode_sized_fork(uint32_t n_tokens) {
    return n_tokens >= 1 && n_tokens <= k_kv_decode_call_max;
}

// Positions the caller may take back after a call of n tokens: a verify call's rejected draft tokens, all but its first one; a prompt pass takes none back.
// A window ring keeps the cells the window reaches again then (llama_kv_cache::ring_trim_fork)
static inline uint32_t llama_kv_take_back_fork(uint32_t n_tokens) { return llama_kv_decode_sized_fork(n_tokens) ? n_tokens - 1 : 0; }

// The first cell of the mask of a decode-sized call of n_tokens. One token: llama_kv_decode_k0_fork. Several: one 256-step earlier, so the start does not
// depend on which side of a step the call's first cell lies (its last cell decides the cells read): the mask keeps one start and one width (the pad and 256)
// for as long as the graph keeps its cells.
static inline uint32_t llama_kv_decode_k0_n_fork(uint32_t k0_first, uint32_t n_kv, uint32_t pad, uint32_t n_tokens) {
    if (pad <= 256 || n_tokens <= 1) { return llama_kv_decode_k0_fork(k0_first, n_kv, pad); }
    return llama_kv_decode_k0_fork(k0_first, n_kv, pad + 256);
}

// Whether a pass's mask may start at k0 (llama_kv_cache::kq_mask_k0) in a model that adds a relative position bias to the scores (Inkling 2). The cells before
// k0 are visible to every token of the pass but not bias-free: each gets the bias of its distance, and the pad bin's -sink past the extent. The fork's
// attention folds the bias into a per-head mask built over the attention mask's columns, so a mask from k0 drops it for those cells (Inkling 2 Mini, experts
// in the pool on a 7 GB card, one token a pass: PPL 1.615 / 1.609 against 1.586, 2026-11-27). Flash attention with the indexed bias adds it for every key.
static inline bool llama_kq_mask_trim_ok_fork(bool rel_bias, bool fa_indexed_bias) {
    return !rel_bias || fa_indexed_bias;
}

// Where the tokens of a pass sit in the cache: token j in cell h + j for j < n1, in cell h2 + (j - n1) after (n1 == n_tokens: one run). A sliding-window
// ring takes its cells from cell 0 again and jumps over the live window, so a later pass is two runs (Inkling 2 Mini, second pass of 12000: cells
// 0 .. 10975, then 12000 ..). out_max_p1: one past the last used cell that is not the pass's own (0: none). older: every such cell holds a position
// before the pass's first one.
struct llama_kv_run_fork {
    int64_t h = -1, n1 = 0, h2 = 0, out_max_p1 = 0;
    bool    older = false;
    bool operator==(const llama_kv_run_fork & o) const { return h == o.h && n1 == o.n1 && h2 == o.h2 && out_max_p1 == o.out_max_p1 && older == o.older; }
};

// The K/V cells [c0, c1) the queries [t0, t0 + nt) of a pass can see, the pass's tokens at consecutive positions in the cells of run. Causal: of the pass's
// own cells, nothing past the block's last token. A sliding window of n_swa positions (0: none) whose first query no longer sees the pass's first token, with
// every other used cell older: only the pass's cells from the first token that query still sees. Otherwise from cell 0 and past every other used cell.
// Both ends on the pad of get_n_kv (pad: llama_kv_cache::n_pad_cells). Inkling 2 Mini, 16k prompt in 2 passes of 12000: every block of 128 queries read
// all 12000 / 24000 cells in 24 layers, 20 of them with a window of 1024 (2026-12-11: 1051 prompt t/s against 1427 in 6 passes of 4000).
static inline void llama_kv_block_cells_fork(const llama_kv_run_fork & run, int64_t t0, int64_t nt, int64_t n_kv, int64_t n_swa, int64_t pad, int64_t & c0, int64_t & c1) {
    const int64_t last = t0 + nt - 1;
    const int64_t j0   = t0 - n_swa + 1;   // the pass's tokens before j0 are out of the first query's window, and so is every older cell
    const bool window  = n_swa > 0 && run.older && j0 > 0;
    const int64_t lo   = window ? j0 : 0;
    int64_t mn = n_kv, mx = 0;
    if (lo < run.n1) {     // the part in the first run
        mn = std::min(mn, run.h + lo);
        mx = std::max(mx, run.h + std::min(last, run.n1 - 1) + 1);
    }
    if (last >= run.n1) {  // the part in the second run
        mn = std::min(mn, run.h2 + std::max(lo, run.n1) - run.n1);
        mx = std::max(mx, run.h2 + last - run.n1 + 1);
    }
    if (!window) {         // the cells of earlier passes are visible too, wherever they are
        mn = 0;
        mx = std::max(mx, run.out_max_p1);
    }
    c0 = mn / pad * pad;
    c1 = std::min(n_kv, (mx + pad - 1) / pad * pad);
}

// The cells a block of queries reads as one or two runs, [a0, a1) and behind it [b0, b1) (b0 == b1: one run). Two when its window reaches over the jump of a
// pass in a sliding-window ring: the pass's last window lies in the lowest cells, the tokens before it behind them (llama_kv_ring_place_fork), so the block
// over that jump sees the end of the one run and the start of the other. As one range (llama_kv_block_cells_fork) it read every cell between: ERNIE 5.5 Flash,
// a pass of 11484 tokens, window 128: 11520 cells for the last block against 512 for each of the 44 before it, a third of the layer's window attention
// (2026-12-25). Each run on the pad, so their sum is on it too.
struct llama_kv_runs_fork {
    int64_t a0 = 0, a1 = 0, b0 = 0, b1 = 0;
    int64_t size() const { return a1 - a0 + b1 - b0; }
};
static inline llama_kv_runs_fork llama_kv_block_runs_fork(const llama_kv_run_fork & run, int64_t t0, int64_t nt, int64_t n_kv, int64_t n_swa, int64_t pad) {
    llama_kv_runs_fork c;
    llama_kv_block_cells_fork(run, t0, nt, n_kv, n_swa, pad, c.a0, c.a1);
    const int64_t last = t0 + nt - 1, j0 = t0 - n_swa + 1;
    if (n_swa <= 0 || !run.older || j0 <= 0 || j0 >= run.n1 || last < run.n1) { return c; }
    const auto lo = [&](int64_t x) { return x / pad * pad; };
    const auto hi = [&](int64_t x) { return std::min(n_kv, (x + pad - 1) / pad * pad); };
    llama_kv_runs_fork s;
    s.a0 = lo(run.h + j0);  s.a1 = hi(run.h + run.n1);
    s.b0 = lo(run.h2);      s.b1 = hi(run.h2 + last - run.n1 + 1);
    if (s.b0 < s.a0) { std::swap(s.a0, s.b0); std::swap(s.a1, s.b1); }
    return s.b0 > s.a1 ? s : c;   // they touch: one range
}
// The runs c of cells as columns of a tensor that holds the runs of w (each run of c lies in one of them)
static inline llama_kv_runs_fork llama_kv_runs_in_fork(const llama_kv_runs_fork & w, const llama_kv_runs_fork & c) {
    const auto col = [&](int64_t x) { return w.b1 > w.b0 && x >= w.b0 ? w.a1 - w.a0 + x - w.b0 : x - w.a0; };
    llama_kv_runs_fork r;
    r.a0 = col(c.a0);  r.a1 = r.a0 + c.a1 - c.a0;
    if (c.b1 > c.b0) { r.b0 = col(c.b0);  r.b1 = r.b0 + c.b1 - c.b0; }
    return r;
}

// The stride between two cells of a token-major KV record: the bytes of one cell's rows in whole units, and an odd number of them. With an even number
// the rows of consecutive cells of a layer fall on the same few places of every power-of-two block of the card's memory (cache sets, pages); an odd
// number walks through every multiple of the unit's power of two in any such block. At most one unit (256 B for float rows) more a cell.
// Measured 2026-12-24 (Gemma 4 31B, answer tokens, window attention reading 1536 cells, us a layer and token): a stride of 393216 B (3 x 128 KiB, the
// second card's 24 window layers) 51.8, with one unit more (393472 B) 42.8; the first card's 425984 B (13 x 32 KiB) 41.3, with 426240 B 40.3; layer-major
// rows (the last release) 41.8. 0.22 ms of an answer token of 29 ms on two cards. `odd` false (--moe kv-row-odd=0): whole units only, as before.
static inline size_t llama_kv_row_stride_fork(size_t bytes, size_t unit, bool odd = true) {
    size_t n = std::max<size_t>(1, (bytes + unit - 1) / unit);
    if (odd && n % 2 == 0) { n++; }
    return n * unit;
}

// Where a pass of n tokens goes in a sliding-window ring whose cells live in the expert pool. Its last n_tail tokens (the window: all the next pass and
// the answer still see) take the lowest run of free cells, the tokens before them the lowest run among the rest. Once the pass is done every cell above
// the window is out of it and is cleared (llama_kv_cache::ring_trim_fork), so the answer's passes read a ring of about the window, whatever the length
// of the prompt pass was: Inkling 2 Mini after 2 passes of 12000 read 13056 ring cells a token in 40 layers, after 6 passes of 4000 5120
// (2026-12-11: 65 against 77 answer t/s). usable: the cell is empty or out of every window. False: no two such runs (the caller's own search).
static inline bool llama_kv_ring_place_fork(const std::vector<bool> & usable, uint32_t n, uint32_t n_tail, uint32_t & h_body, uint32_t & h_tail) {
    if (n_tail == 0 || n <= n_tail) { return false; }
    const uint32_t size = (uint32_t) usable.size();
    const auto first_run = [&](uint32_t len, uint32_t skip0, uint32_t skip1, uint32_t & h) {   // the lowest run of len usable cells outside [skip0, skip1)
        uint32_t run = 0;
        for (uint32_t c = 0; c < size; ++c) {
            run = usable[c] && (c < skip0 || c >= skip1) ? run + 1 : 0;
            if (run == len) { h = c + 1 - len; return true; }
        }
        return false;
    };
    return first_run(n_tail, 0, 0, h_tail) && first_run(n - n_tail, h_tail, h_tail + n_tail, h_body);
}

// f(cell) for each cell a query at position p sees through a window of n positions: position in (p - n, p]. at: the sequence's (position, cell) pairs in
// order of position (llama_kv_cells::seq_pos_get). A walk over the window only, whatever the cache holds.
template <typename Set, typename F>
static inline void llama_kv_window_cells_fork(const Set & at, int32_t p, uint32_t n, F f) {
    for (auto it = at.upper_bound({ p, UINT32_MAX }); it != at.begin() && (int64_t) p - std::prev(it)->first < (int64_t) n; --it) {
        f(std::prev(it)->second);
    }
}

// Queries per block of a sliding-window layer that attends in blocks (build_attn_iswa_impl). A block of b queries reads its window and its own b cells:
// per token call_us / b for the op's fixed cost plus cell_us x b for the cells only the later queries of the block need. Least at
// b = sqrt(call_us / cell_us); the power of two nearest to it, at least the pad the ranges are rounded to (a smaller block reads the same cells).
// Both costs are measured at load (split planner's attention probe: t(c) = a + b c us for its query tokens). 0: not measured, no blocks.
static inline int64_t llama_kv_block_size_fork(double call_us, double cell_us, int64_t pad) {
    if (!(call_us > 0.0) || !(cell_us > 0.0)) { return 0; }
    const double b = std::sqrt(call_us / cell_us);
    int64_t p = pad;
    while ((double) p * 1.4142135623730951 < b) { p *= 2; }
    return p;
}
