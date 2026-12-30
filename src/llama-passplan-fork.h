// The small formulas of the prompt pass planning, pure functions so tests/test-pass-fork.cpp can run them with no GPU and no model; llama-moecache-fork.cpp and
// llama-graph.cpp call these (no second copy).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

// A graph's bytes as a + b x tokens from the sizes measured so far (tokens, bytes, all at one cell count). ONE rule for the pass cap (pp_cap_to_pool), find_slot's
// limit (llama_moe_cache_kv_tail_cap_n_fork) and the least lend (kv_prompt_lend0), so they cannot disagree. The least-squares line through every size; a graph's
// fixed part is never negative, so the slope never exceeds the least bytes per token measured: clamped there, a refit. Two passes of nearly one size give a slope of
// noise (GLM 3.0, 6552 and 6554 tokens: 124.8 MB per token where the graphs measured 1.4). Earlier the two limits took the line through the two largest
// sizes and cut a negative fixed part to 0 while keeping the slope: Qwen3.8 --moe staging=0 had run 6656 and 6860 tokens (0.60 MiB per token between them, the graphs
// measure 0.42), a 7064-token pass was sized 4.2 GiB instead of 2.9 and find_slot refused it ("n_tokens = 7064 > size = 0"), the call ran as two passes, 25% slower.
// One size, or no rising line: the most bytes per token (not below the real slope). False: no size.
// A graph's own bytes, as every pass fit takes them: what it borrows from the start of the pool (stage_off) less what lies in front of it (base_off: the dense
// split's copies when the graph splits). The fits charge those copies once, as mirror_b; a point with them inside counted them twice (Qwen3.6 squeezed
// pf60k: the cap fell to 64 tokens, 531 passes, 337 s against 17.8 s).
// What follows when the room lent to a graph moved something. moved: the KV or a weight has another address than the one the graph was built with, so it must never run. Each
// round moves one of them at least, so it settles within that many rounds, else the pass is refused. wish: the graph would run, another one would be better
enum graph_next { GRAPH_RUN, GRAPH_AGAIN, GRAPH_REFUSE };
static inline graph_next graph_next_fork(int attempt, bool moved, bool wish, size_t n_weights) {
    if (moved) { return (size_t) attempt < 4 + n_weights ? GRAPH_AGAIN : GRAPH_REFUSE; }
    return wish && attempt < 4 ? GRAPH_AGAIN : GRAPH_RUN;
}
static inline size_t ppx_own_bytes(size_t stage_off, size_t base_off) { return stage_off - (base_off < stage_off ? base_off : stage_off); }

static inline bool ppx_lend_line(const std::vector<std::pair<int32_t, size_t>> & pts, double & a, double & b) {
    a = b = 0.0;
    if (pts.empty()) { return false; }
    double mx = 0.0, my = 0.0, rmin = 0.0, rmax = 0.0;
    for (const auto & p : pts) {
        const double r = (double) p.second / (double) p.first;
        rmin = rmin > 0.0 ? std::min(rmin, r) : r;
        rmax = std::max(rmax, r);
        mx += (double) p.first; my += (double) p.second;
    }
    mx /= (double) pts.size(); my /= (double) pts.size();
    double sxx = 0.0, sxy = 0.0;
    for (const auto & p : pts) { sxx += ((double) p.first - mx) * ((double) p.first - mx); sxy += ((double) p.first - mx) * ((double) p.second - my); }
    if (sxx > 0.0 && sxy > 0.0) { b = sxy / sxx; a = std::max(0.0, my - b * mx); }
    if (b <= 0.0) { b = rmax; a = 0.0; }
    if (b > rmin) { b = rmin; a = std::max(0.0, my - b * mx); }
    return b > 0.0;
}

// Byte frames of the pass fits (bughotspots.md: 71 bug-log entries were a size recorded in one frame and charged in another). A graph's size is either its OWN bytes
// (tensors + CUDA scratch, nothing in front) or its LEND from the pool start (own + the dense split's copies in front, base_off). The measured points and the lines
// through them are typed as own bytes; a consumer that needs the lend from the start converts explicitly with ppx_at_start and names what lies in front, so neither
// frame can be passed where the other is meant without a compile error.
struct ppx_own_pt { int32_t n = 0; size_t own = 0; };                 // a graph of n tokens: its own bytes
struct ppx_own_line {                                                   // own bytes = a + b x tokens (ppx_lend_line through own points)
    double a = 0.0, b = 0.0;
    double own(double n) const { return a + b * n; }
};
static inline double ppx_at_start(double own, size_t front) { return own + (double) front; }   // the lend from the pool start of a graph with `front` bytes before it
static inline bool ppx_lend_line(const std::vector<ppx_own_pt> & pts, ppx_own_line & l) {
    std::vector<std::pair<int32_t, size_t>> raw;
    raw.reserve(pts.size());
    for (const auto & p : pts) { raw.push_back({ p.n, p.own }); }
    return ppx_lend_line(raw, l.a, l.b);
}

// How many of n units (a prompt's tokens, the rows of a picture's or clip's layer) a graph with these own bytes holds in `room`, in whole steps. 0: its fixed part alone has no room
static inline int64_t ppx_fits(const ppx_own_line & l, double room, int64_t n, int64_t step = 1) {
    if (room <= l.a) { return 0; }
    const double u = l.b > 0.0 ? (room - l.a) / l.b : (double) n;
    return u >= (double) n ? n : (int64_t) u / step * step;
}

// The fewest equal passes over n units that have room on every GPU. own(k) builds and measures the graph of the largest of k passes and tells its bytes on each GPU. `least`
// passes first; a number that has no room leads to the one that the line through the measured sizes says, at least one more (the first line has no fixed part: nothing below
// its number can fit). most: more are never tried. 0: none has room
template <class Own> static int ppx_passes(int64_t n, const std::vector<double> & room, int least, int most, Own own) {
    std::vector<std::vector<ppx_own_pt>> pts(room.size());
    for (int k = std::max(1, least); k <= most;) {
        const std::vector<double> bytes = own(k);
        int64_t next = 0;
        for (size_t j = 0; j < room.size(); j++) {
            pts[j].push_back({ (int32_t) ((n + k - 1) / k), (size_t) bytes[j] });
            if (bytes[j] > room[j]) {
                ppx_own_line l;
                ppx_lend_line(pts[j], l);
                const int64_t fit = ppx_fits(l, room[j], n);
                next = std::max<int64_t>({ next, k + 1, fit > 0 ? (n + fit - 1) / fit : most });
            }
        }
        if (next == 0) { return k; }
        if (k == most) { return 0; }
        k = (int) std::min<int64_t>(next, most);
    }
    return 0;
}

// No silent floor (bughotspots.md: the pass cap fell to its 64-token floor four times, hundreds of passes each). When the cap's estimate leaves only the floor but
// a pass of more tokens already ran on this card at as many cells or more (ran: tokens and the cells it ran at), the estimate is contradicted by a measurement:
// the largest such pass is the cap. A pass the room then refuses is retried smaller by the server; 531 passes of 64 tokens (337 s against 17.8 s) never recover.
// Stale state: a pass that ran counts only under the same conditions or better (as many cells or more, and no more room than now: room_then <= room_now); a
// pass that ran with more room than the card has now proves nothing (bug N: request 1's 5728-token passes had 1238 MB, request 2 had 700).
struct ppx_ran { int32_t n = 0; size_t cells = 0; double room = 0.0; };   // a pass that ran: tokens, the cells it ran at, the room (lend potential less copies) it had
static inline uint32_t ppx_floor_fallback(uint32_t cap, uint32_t floor_tok, uint32_t ub, const std::vector<ppx_ran> & ran, size_t cells, double room_now) {
    if (cap > floor_tok) { return cap; }
    uint32_t best = cap;
    for (const auto & r : ran) { if (r.cells >= cells && r.room > 0.0 && r.room <= room_now && r.n > (int32_t) best) { best = (uint32_t) r.n; } }
    return std::min(best, ub);
}

// Missing inputs are never 0 (bughotspots.md: 45 bug-log entries read an unmeasured input as 0; an upload over a link with no measured rate priced as free
// made the stream look free). A rate: this link's measurement, else the least rate measured on another link of the box (the slower assumed), else -1: missing,
// and the caller does not price with it.
static inline double ppx_rate_known(double own, const std::vector<double> & others) {
    if (own > 0.0) { return own; }
    double m = -1.0;
    for (double r : others) { if (r > 0.0 && (m < 0.0 || r < m)) { m = r; } }
    return m;
}
// The compute per token a call is priced with: the first figure known, in order (measured by a stream, by the chain, calculated from the matmul rate probed at
// load); -1 when none is (never 0: a call priced with no compute is a different model from every later call, bughotspots.md item 4).
// The pass after the pool refused one of n tokens: the pool's own ratio room / need when the refusal carries it, else the pass-fit estimate at these cells
// (fit), and when that estimate still admits the refused size a bisection (n / 2); always at least one step smaller, on the step, never under the least pass.
// Earlier the context took 0.75 of the pass when the refusal had no numbers and never more than 0.9 of it, neither derived.
static inline uint32_t ppx_refused_pass(uint32_t n, size_t need, size_t room, uint32_t fit, uint32_t least, uint32_t step) {
    uint32_t u = room > 0 && room < need ? (uint32_t) ((double) n * (double) room / (double) need) : fit > 0 && fit < n ? fit : n / 2;
    u = n > step ? std::min(u, n - step) : u;
    return std::max(least, u / step * step);
}
// The stream pass cap with a layer cut into several chunks: each further entry keeps one [n_embd, tokens] f32 until the layer's sum, so the pool cap c (own
// bytes b a token) shrinks to c x b / (b + extra x embd x 4), on the 32-token step (open: not derived, constants audit). Under the least pass this chunk count
// cannot run: 0 (cs_cap earlier returned min(c, 64), a pass the pool was not shown to hold). No further entries, no bytes known, or c 0: c as it is.
static inline uint32_t ppx_cap_with_entries(uint32_t c, double b, int extra, double embd, uint32_t least) {
    if (c == 0 || extra <= 0 || b <= 0.0) { return c; }
    const uint32_t r = (uint32_t) ((double) c * b / (b + (double) extra * embd * (double) sizeof(float))) / 32 * 32;
    return r >= least ? r : 0;
}
// The compute of a prompt token (us): a stream pass's measurement, else the calculation, at most what the prompt chain left past its uploads. That rest is a bound, not a
// measurement: a first pass of 128 tokens spreads its fixed time over them (ERNIE 5.5: 9395 us a token against 241 calculated; every stream looked 4 to 9 times too long for the
// whole start, and a 33k prompt ran on the decode chain, 317 tokens/s against 714).
static inline double ppx_compute_known(double stream_us, double chain_us, double calc_us) {
    return stream_us > 0.0 ? stream_us : chain_us > 0.0 && calc_us > 0.0 ? std::min(chain_us, calc_us) : chain_us > 0.0 ? chain_us : calc_us > 0.0 ? calc_us : -1.0;
}
// The decode chain's fixed part of a pass (hardening item 4: a missing input never reads as 0): learned (>= 0) once a decode-chain call measured it; before
// that the host time of a prompt graph's build and launch (measured on every prompt pass, llama_lm_graph_us_fork), which every pass pays and so bounds the
// fixed part from below. Read as 0 before, the decode chain's first calls were priced without it. Neither known: 0 (nothing to price with).
static inline double ppx_dec_fixed_known(double learned_us, double graph_us) {
    return learned_us >= 0.0 ? learned_us : std::max(0.0, graph_us);
}
// The three learned parts of a decode-chain pass: its misses (calculated d0) x ratio, its 4-token chunks (calculated ch) x kc, the fixed part f (< 0: not known; ratio 0: none learned, read as 1).
// Each learns from the passes it dominates: a 15k-token call teaches the chunks, a 4-token call the misses. Before the fixed part is known a pass of one chunk teaches that and nothing
// else: given to the misses or the chunks, whichever was a hair longer, the graph's launch made MiMo's second pass (2 tokens, 68 ms, calculated 8 + 7) "misses x8" in one start and
// "chunks x4.7" in the next. At x8 the chain was priced out for the whole start: 4 tokens on the prompt chain 330 ms against 108.
struct ppx_dec_parts { double ratio, kc, f; };
static inline void ppx_dec_learn(ppx_dec_parts & p, double n, double took, double d0, double ch) {
    const double r = p.ratio > 0.0 ? p.ratio : 1.0, f = std::max(0.0, p.f);
    if (p.f < 0.0 && n <= 4.0) {
        p.f = std::max(0.0, took - d0 * r - ch * p.kc);
        return;
    }
    if (ch > 0.0 && ch * p.kc >= d0 * r) {   // the chunks dominate: only they learn (a fixed part from such a call would lock small calls out)
        // (no floor of 1: the card's weight read rate is a load-time matmul timing, 95 to 20762 GB/s in the logs; OLMoE 118 tokens: 702 ms calculated, the whole call took 132)
        // suspect: the limits 0.05 and 64 here, 0.25 and 8 below hide a wrong calculation: a factor at its limit says that the chunks or the misses are calculated wrong. They
        // should be a fault line in the log, and each factor kept with the place and length it was measured at (as llama-passprice-fork.h does).
        const double q = std::max(0.05, (took - f - d0 * r) / ch);
        p.kc = std::min(64.0, 0.7 * p.kc + 0.3 * q);
    } else {   // the misses dominate: they learn, and the fixed part is the least such a call left over
        const double q = std::max(0.25, std::min(8.0, (took - f - ch * p.kc) / d0));
        p.ratio = p.ratio > 0.0 ? 0.7 * p.ratio + 0.3 * q : q;
        const double rest = std::max(0.0, took - d0 * p.ratio - ch * p.kc);
        p.f = p.f < 0.0 ? rest : std::min(p.f, rest);
    }
}
// A floor that can rise (bughotspots.md): the lower envelope of samples that are the true value plus a one-sided excess (contention, an
// upload running past its estimate). The least sample is the estimate while the machine stays the same; when it gets slower every new sample is above the
// old floor, and a floor that only falls stays optimistic for good. Here it rises when a run of samples above the usual excess is too long to be chance:
// a sample is far when its excess over the floor is above the mean excess d; far samples come with p = (f + 1) / (n + 2) (Laplace); a run of L in a row
// is expected less than once over the n samples seen when n x p^L < 1, so the floor rises to the run's least sample once the run reaches
// L = floor(ln n / ln(1 / p)) + 1. A sample under the floor lowers it at once. Every number comes from the samples: no window, decay or threshold.
struct ppx_floor {
    double m = 0.0;        // the floor (0: no sample yet)
    double d = 0.0;        // mean excess over the floor
    double n = 0.0, f = 0.0;   // samples and far samples since the floor was last raised
    int    run = 0;        // the current run of far samples
    double run_min = 0.0;  // and its least sample
};
static inline int ppx_floor_run_needed(const ppx_floor & s) {
    const double p = (s.f + 1.0) / (s.n + 2.0);
    return s.n <= 1.0 ? 1 : (int) std::floor(std::log(s.n) / std::log(1.0 / p)) + 1;
}
static inline void ppx_floor_add(ppx_floor & s, double y) {
    if (!(y > 0.0) || !std::isfinite(y)) { return; }
    if (s.n == 0.0) { s = ppx_floor(); s.m = y; s.n = 1.0; return; }
    if (y <= s.m) {   // a new least sample: the excesses are measured from it now (each grows by the drop), this one's is 0
        s.d += s.m - y;
        s.m = y; s.n += 1.0; s.d += (0.0 - s.d) / s.n;
        s.run = 0;
        return;
    }
    const double e = y - s.m;
    const bool above = e > s.d;   // not "far": a macro on Windows (windef.h)
    s.n += 1.0; s.d += (e - s.d) / s.n;
    if (!above) { s.run = 0; return; }
    s.f += 1.0;
    s.run_min = s.run > 0 ? std::min(s.run_min, y) : y;
    s.run++;
    if (s.run >= ppx_floor_run_needed(s)) {   // too long for chance: the machine changed; the floor goes to the run's least sample
        // the noise statistics (d, n, f) stay: they describe the machine's spread, not the floor's level. Reset with the floor, every sample of a slower machine
        // was "above" the fresh mean, p went towards 1 and the run needed grew faster than any run: a floor that rose once to a sample from before the change
        // (1100 of a 1000 -> 1600 step) stayed there for good (test_rising_floor, first run by the extended pre-commit gate)
        s.m = s.run_min;
        s.run = 0;
    }
}
// an upload of `bytes` at `gbs` GB/s, us; -1 when the rate is missing (never 0: a missing rate is not a free upload)
static inline double ppx_upload_us(double bytes, double gbs) { return gbs > 0.0 ? std::max(0.0, bytes) / (gbs * 1e3) : -1.0; }

// Prefetch staging: the slots (full expert tensors uploaded ahead on a second stream) are lent blocks behind the graph and its scratch. As many as the pool still holds behind
// them (cap_b: what the pool can lend at most, stage_off: where the slots start), up to the configured number; never a cut micro-batch. The scheduler keeps slots - 1 uploads
// in flight (ggml_backend_sched_prefetch_prepare), so one slot overlaps nothing: 2 is the least that hides an upload behind a matmul (double buffering), fewer means none.
// plan_k >= 0 (prompt graphs): the pass planner's limit.
static inline int ppx_stage_slots(size_t slot_b, size_t cap_b, size_t stage_off, int n_cfg, int plan_k) {
    int fit = slot_b > 0 && cap_b > stage_off ? (int) std::min<size_t>((size_t) std::max(0, n_cfg), (cap_b - stage_off) / slot_b) : 0;
    if (plan_k >= 0) { fit = std::min(fit, plan_k); }
    return fit >= 2 ? fit : 0;
}

// places of a scheduler's staging ring: the experts' number `n`, and for a model without experts what its dense weights use (--moe dense-prefetch). The start sets n to 0 for
// every model (--moe staging=0 is the default and speaks of experts only), so the dense weights of build 24 never got a place
static inline int ppx_ring_slots(int n, bool dense_pf) { return dense_pf ? std::max(n, 3) : n; }

// The fallback pass size of a prompt of n tokens with micro-batch ub_max when the cache path (max batch mb) takes the tail: full passes of ub_max when the tail fits the cache
// path; otherwise equal passes, so no pass is nearly empty (each re-uploads the experts).
static inline uint32_t ppx_equal_pass(uint32_t n, uint32_t ub_max, uint32_t mb) {
    if (n <= ub_max || ub_max <= mb) { return ub_max; }
    if (n % ub_max <= mb) { return ub_max; }
    const uint32_t passes = (n + ub_max - 1) / ub_max;
    return (n + passes - 1) / passes;
}

// A picked pass in whole steps (grow by 128 tokens or round to multiples of it). The matmul's tiles fill the card only at multiples of 128 tokens (q4_K on an
// RTX 3090, us a token: 640 tokens 2.33, 675 2.60, stock's matmul the same). Never a pass more than the pick makes (each one sends its experts again): the multiple above when it
// fits, the one below when the count stays; the last pass takes the rest. A prompt of one pass, or a pick under one step (a small pool), stays as it is
static inline uint32_t ppx_step_pass(uint32_t n, uint32_t pick, uint32_t fit, uint32_t step) {
    if (step <= 1 || pick < step || pick >= n || pick % step == 0) { return pick; }
    const uint32_t down = pick / step * step, up = down + step;
    if ((n + down - 1) / down == (n + pick - 1) / pick) { return down; }
    return up <= fit ? std::min(up, n) : pick;
}

// A sweep around the planner's pick (--moe pass-bias=N, run.py run -plannerbias): the equal passes of a call when each is `bias` tokens longer or shorter than the pick. Where that
// leaves the count as it is (an expert model's pass of thousands of tokens), one pass fewer or more. The pick stays when no other length fits
static inline uint32_t ppx_bias_pass(uint32_t n, uint32_t pick, int bias, uint32_t fit, uint32_t step) {
    if (bias == 0 || n == 0 || pick == 0) { return pick; }
    const uint32_t want = (uint32_t) std::max<int64_t>(std::max<uint32_t>(1, step), std::min<int64_t>(fit, (int64_t) pick + bias));
    if ((bias > 0) != (want > pick) || want == pick) { return pick; }
    const uint32_t k = (n + pick - 1) / pick, same = (n + want - 1) / want;
    const uint32_t q = same != k ? same : bias > 0 ? std::max<uint32_t>(1, k - 1) : k + 1, len = (n + q - 1) / q;
    return len <= fit ? len : pick;
}

// Dense split: the token where the first range (the card with the slower link) ends. share of the tokens, but each range keeps at least min_tokens (a range smaller than
// that costs more in hand-offs than it saves). Both ranges are never empty: a pass of exactly min_tokens tokens gave the first range all of them and the second none.
static inline int64_t ppx_ds_edge(int64_t n_tokens, int64_t min_tokens, double share) {
    if (n_tokens < 2) { return n_tokens; }   // nothing to split: the caller treats edge >= n_tokens as one range
    const int64_t e = std::max<int64_t>(min_tokens, std::min<int64_t>(n_tokens - min_tokens, (int64_t) llround(share * (double) n_tokens)));
    return std::max<int64_t>(1, std::min<int64_t>(e, n_tokens - 1));
}

// ---- --moe staging=0: the stream into the cache's blocks (llama-moecache-fork.cpp cs_*) ----------------------------------------------------------------------------
// The ring at the pool tail holds two entries of the most common size class (the one in the kernels, the next on its way), or one of the largest class when that is
// more, plus two blocks (a grid block across the ring's start is not the ring's). unit bytes: an entry's experts x the class's block; an entry: a layer's experts / chunks.
static inline size_t ppx_ring_reserve(size_t unit_max_b, size_t unit_com_b, size_t bmax) { return std::max(unit_max_b, 2 * unit_com_b) + 2 * bmax; }

// The most parts a layer of E experts is worth cutting into: one part takes the room of ceil(E / N) blocks, so a further part saves E / (N (N + 1)) of them, less than one
// from here on.
static inline int ppx_parts_most(int E) { int n = 1; while ((int64_t) n * (n + 1) < E) { ++n; } return n; }

// The entries a card computes of one layer beyond the first, with the layer in `chunks` chunks and the card holding `share` of its experts (1: no expert split). A part
// is cut only as far as an entry asks (llama-graph.cpp): half a layer at 2 chunks is one entry.
static inline int ppx_extra_entries(int chunks, double share) { return std::max(1, (int) std::ceil(share * (double) chunks - 1e-9)) - 1; }

// The server's checkpoint cut (llama_moe_request_pass_fork): n tokens are left before the request's 4-token tail and their passes end at `end` cells. The last of
// their equal passes is cut off as its own call (the checkpoint lands before it); this is its size, with the cut on a multiple of `align` cells (the KV and its mask
// are laid out in pads of that many cells). passes(m): the equal passes m tokens take under the pools' cap at the request's last cells, 0 = no plan.
// The cut moves up to the next pad first: the last pass gets shorter and the passes before it a little longer, as long as they need no further pass (they run at
// fewer cells, so they hold at least what the last one holds). Only where that costs a pass does it move down (a longer last pass, if one pass still holds it).
// The last pass runs at the most cells, where the cap measured after the first passes can be lower than the estimate the plan was made with: Kimi K3.1, 12558
// tokens, cap estimated 4416, measured 4160: the old rule made the last pass 4366 (the cut down to 8192), it ran as 2048 + 2318, four passes where three fit, every
// pass streaming the experts from the SSD again. Returns 0 when there is no plan.
template <class Passes>
static inline uint32_t ppx_cut_last(uint32_t n, uint32_t end, uint32_t align, Passes passes) {
    const uint32_t k = n > 0 ? passes(n) : 0;
    if (k == 0) { return 0; }
    const uint32_t p = (n + k - 1) / k;
    if (k == 1 || align == 0 || end < n) { return p; }
    const uint32_t r = (end - p) % align;   // the cut lies r cells past a pad
    if (r == 0) { return p; }
    if (p > align - r && passes(n - (p - (align - r))) == k - 1) { return p - (align - r); }
    if (p + r < n && passes(p + r) == 1) { return p + r; }
    return p;
}

// A stream pass's fixed part (us): it uploads every expert over the link (up_us) and reads those only the SSD has (ssd_b bytes at ssd_gbs) side by side, so the
// slower of the two. The SSD part is the call planner's Ts as well (llama_moe_cache_pp_decide_fork). Without it a pass of Kimi K3.1 was priced at its 20.5 s
// upload while it streamed 290 GiB from the drives in 46-50 s: the chunk count of 4 passes (88 s) beat that of 3 (124 s), the prompt took 4 passes of ~48 s.
static inline double ppx_stream_pass_us(double up_us, double ssd_b, double ssd_gbs) {
    return ssd_gbs > 0.0 && ssd_b > 0.0 ? std::max(up_us, ssd_b / (ssd_gbs * 1e3)) : up_us;
}

// What a prompt of n tokens takes as equal stream passes of at most cap tokens (us): a pass uploads every expert beside its compute (up_us) and computes its tokens
// (comp_us_tok each): the longer of the two. *pass: the pass size. wait: the share of the layers whose upload cannot run beside the compute (ppx_upload_waits): theirs
// adds up.
// pass_us: compute every pass has whatever its length (further entries: ppx_entry)
static inline double ppx_stream_us(uint32_t n, uint32_t cap, double up_us, double comp_us_tok, uint32_t * pass = nullptr, double wait = 0.0, double pass_us = 0.0) {
    if (n == 0 || cap == 0) { if (pass) { *pass = 0; } return 0.0; }
    const uint32_t k = (n + cap - 1) / cap, p = (n + k - 1) / k;
    if (pass) { *pass = p; }
    const double c = comp_us_tok * (double) p + pass_us;
    return (double) k * (std::max(up_us, c) + wait * std::min(up_us, c));
}
// Does an entry's upload wait for the kernels of the one before it? The next entry is placed as a whole while this one computes, so a card needs room for two behind the
// graph (free_b bytes; entry_b: one entry's blocks). GLM 5.3 on 8 GB, 3178 tokens: 2 chunks, 3 passes priced 13.6 s with the upload hidden, took 27.0 s;
// 6 chunks, 1 pass priced 18.5 s, took 18.9 s: the 2 chunks were picked
static inline bool ppx_upload_waits(double free_b, double entry_b) { return free_b < 2.0 * entry_b; }

// What calls of about this size (3 %) really took, by chunks a layer and passes: the time measured stands in for the estimate. miss[i]: candidate i's measured time over its
// estimate est[i]; one that never ran takes the miss of the nearest count that ran with as many passes, else 1. GLM 5.3 on 8 GB, 3178 tokens: 6 chunks in 1 pass 18.9 s (priced
// 18.8), 3 chunks in 2 passes 24.2 s and 32.5 s (priced 16.0 and 18.9): without this every later request took the 2 passes.
// A pass count with no run at this size takes the miss of its last run at up to twice or half the size, that run priced by today's figures (c): prompts are
// rarely of one size, and each new size tried the slow 2 passes again (rows 54955, 54956: 164 and 136 i/s)
// what one further entry in every layer costs: tok_us a token and pass_us a pass, both timed at the start on the card that runs it (llama_dsplit_part_us_fork)
// known false: nothing timed it (0, 0 stand in where the figure is only taken out of a measurement); ppx_pick_chunks then takes further parts for their room only
struct ppx_entry { double tok_us, pass_us; bool known; ppx_entry(double t, double p = 0.0, bool k = true) : tok_us(t), pass_us(p), known(k) {} };
struct ppx_costs { const int * extra; double up_us, comp_us_tok; ppx_entry entry; const double * wait; };
struct ppx_run { uint32_t n; int chunks; uint32_t passes; double us; };
static inline bool ppx_run_near(uint32_t a, uint32_t b) { return std::abs((double) a - (double) b) <= 0.03 * (double) b; }
static inline void ppx_run_add(std::vector<ppx_run> & runs, const ppx_run & r) {   // the last at the back; one per size, chunks and passes, at most 64
    runs.erase(std::remove_if(runs.begin(), runs.end(), [&](const ppx_run & x) { return x.chunks == r.chunks && x.passes == r.passes && ppx_run_near(x.n, r.n); }), runs.end());
    if (runs.size() >= 64) { runs.erase(runs.begin()); }
    runs.push_back(r);
}
static inline void ppx_run_miss(const std::vector<ppx_run> & runs, uint32_t n, const uint32_t * cap, const int * chunks, const double * est, int n_cand, double * miss,
                                const ppx_costs * c = nullptr, bool carry = false) {
    const auto own = [&](int i, const ppx_run & r) {   // this candidate's run at this size
        return cap[i] > 0 && est[i] > 0.0 && r.n > 0 && ppx_run_near(r.n, n) && r.chunks == chunks[i] && r.passes == (n + cap[i] - 1) / cap[i];
    };
    for (int i = 0; i < n_cand; ++i) {
        miss[i] = 1.0;
        if (cap[i] == 0 || est[i] <= 0.0) { continue; }
        // of the counts that ran the nearest speaks for this one (as near: the one with more parts), of its runs the last: what an estimate leaves out of a part shows once more with
        // every part. Ergo, 4096 tokens: 6 parts ran at x2.03 of their estimate, 7 took the x1.02 of 1 part, the last to run, and 25.6 s
        int nearest = -1;
        const auto nearer = [&](int j) {
            const int d = std::abs(chunks[j] - chunks[i]), d0 = nearest < 0 ? d : std::abs(chunks[nearest] - chunks[i]);
            if (d > d0 || (nearest >= 0 && d == d0 && chunks[j] < chunks[nearest])) { return false; }
            nearest = j;
            return true;
        };
        for (const auto & r : runs) {
            for (int j = 0; j < n_cand; ++j) {
                if (own(j, r) && r.passes == (n + cap[i] - 1) / cap[i] && nearer(j)) { miss[i] = r.us * (double) n / (double) r.n / est[j]; }
            }
        }
        if (c == nullptr || nearest >= 0) { continue; }
        for (const auto & r : runs) {
            if (r.n == 0 || r.passes != (n + cap[i] - 1) / cap[i] || r.n > 2 * n || n > 2 * r.n) { continue; }
            for (int j = 0; j < n_cand; ++j) {
                if (chunks[j] != r.chunks || !nearer(j)) { continue; }
                const double e = ppx_stream_us(r.n, (r.n + r.passes - 1) / r.passes, c->up_us, c->comp_us_tok + c->entry.tok_us * (double) c->extra[j], nullptr, c->wait ? c->wait[j] : 0.0, c->entry.pass_us * (double) c->extra[j]);
                if (e > 0.0) { miss[i] = r.us / e; }
            }
        }
    }
    // carry: a pass count that never ran is priced at least as wrong as the best known of those that did. GLM 5.3 on 8 GB, 11457 tokens: 2 passes ran at
    // x1.50 of their estimate (16.1 s), the untried 3 passes kept their bare 13.4 s, were picked and took 23.1 s
    if (!carry) { return; }
    double least = 0.0;
    for (int i = 0; i < n_cand; ++i) { if (miss[i] != 1.0 && (least == 0.0 || miss[i] < least)) { least = miss[i]; } }
    for (int i = 0; i < n_cand; ++i) { if (miss[i] == 1.0 && cap[i] > 0 && est[i] > 0.0) { miss[i] = std::max(1.0, least); } }
}

// The chunk count of a stream call: candidate i (listed by rising chunk count) leaves passes of at most cap[i] tokens (0: it cannot run) and costs extra[i] entries
// per layer, each one more pass over every token of the pass (entry: zeroed outputs, quantized inputs, a sum). Among the candidates within 1% of the lowest
// time: the fewest passes (the upload a pass really takes is what the links' rates promise or more, never less), then the fewest chunks. us[i] (if given): each
// candidate's time, < 0 where it cannot run. -1: none can run.
// cap_err[i] (nullptr: none): how much too high candidate i's cap came out when it was estimated before any pass measured its graph (ppx_cap_err); an estimated cap
// counts that much less, so a candidate whose passes fill its estimate is priced with the pass it may need. Kimi K3.1: 6 chunks estimated 4416,
// measured 4160, 8 chunks 4544 and 4352; both planned 3 passes of 4186 at one time, the 6 picked ran 4. Not for caps from measured graphs.
static inline int ppx_pick_chunks(uint32_t n, const uint32_t * cap_in, const int * extra, int n_cand, double up_us, double comp_us_tok, ppx_entry entry, double * us = nullptr,
                                  const double * cap_err = nullptr, const double * wait = nullptr, const double * miss = nullptr) {   // wait[i]: ppx_stream_us' (nullptr: every upload is hidden); miss[i]: ppx_run_miss
    std::vector<uint32_t> cap((size_t) std::max(0, n_cand));
    for (int i = 0; i < n_cand; ++i) {
        const double e = cap_err ? std::min(1.0, std::max(0.0, cap_err[i])) : 0.0;
        cap[i] = cap_in[i] == 0 ? 0 : std::max<uint32_t>(1, (uint32_t) ((double) cap_in[i] / (1.0 + e)));
    }
    // a further part nobody timed is not free: it is taken for the room it leaves (fewer passes), never for time it seems to save
    std::vector<char> out((size_t) std::max(0, n_cand), 0);
    for (int i = 0, k = 0; i < n_cand && !entry.known; ++i) {
        const int ki = cap[i] == 0 ? 0 : (int) ((n + cap[i] - 1) / cap[i]);
        out[i] = k > 0 && ki >= k;
        if (ki > 0 && !out[i]) { k = ki; }
    }
    double t_min = -1.0;
    for (int i = 0; i < n_cand; ++i) {
        const double t = cap[i] > 0 ? ppx_stream_us(n, cap[i], up_us, comp_us_tok + entry.tok_us * (double) extra[i], nullptr, wait ? wait[i] : 0.0, entry.pass_us * (double) extra[i]) * (miss ? miss[i] : 1.0) : -1.0;
        if (us) { us[i] = t; }
        if (t >= 0.0 && !out[i] && (t_min < 0.0 || t < t_min)) { t_min = t; }
    }
    int best = -1;
    uint32_t kb = 0;
    for (int i = 0; i < n_cand; ++i) {
        if (cap[i] == 0 || out[i]) { continue; }
        const double   t = ppx_stream_us(n, cap[i], up_us, comp_us_tok + entry.tok_us * (double) extra[i], nullptr, wait ? wait[i] : 0.0, entry.pass_us * (double) extra[i]) * (miss ? miss[i] : 1.0);
        const uint32_t k = (n + cap[i] - 1) / cap[i];
        // suspect: 1 % counts as equal, less than two runs of the same pass differ by: a tie can still be decided by chance. It should be the measured spread of repeated
        // passes.
        if (t <= 1.01 * t_min && (best < 0 || k < kb)) { best = i; kb = k; }
    }
    return best;
}

// The same choice from times calculated elsewhere (us < 0: cannot run): the lowest; within 1% of it the fewest passes, then the fewest parts. -1: none can run.
static inline int ppx_pick_timed(uint32_t n, const std::vector<uint32_t> & cap, const std::vector<double> & us) {
    double least = -1.0;
    for (const double t : us) { if (t >= 0.0 && (least < 0.0 || t < least)) { least = t; } }
    int best = -1; uint32_t kb = 0;
    for (size_t i = 0; i < us.size(); ++i) {
        // suspect: 1 % as above.
        if (us[i] < 0.0 || cap[i] == 0 || us[i] > 1.01 * least) { continue; }
        const uint32_t k = (n + cap[i] - 1) / cap[i];
        if (best < 0 || k < kb) { best = (int) i; kb = k; }
    }
    return best;
}

// The caps' estimate error per candidate for ppx_pick_chunks: the caps of a pick made before any pass measured its graph (est) against those of a later pick for
// the same request size and cells (now, the passes between measured). err[i]: how much candidate i's estimate came out too high, 0 when it was not (or when it cannot
// run in one of the two). Per candidate: fewer chunks missed more (Kimi K3.1: 2 chunks 16.9%, 6 chunks 6.2%, 8 chunks 4.4%).
static inline void ppx_cap_err(const uint32_t * est, const uint32_t * now, int n_cand, double * err) {
    for (int i = 0; i < n_cand; ++i) { err[i] = est[i] > 0 && now[i] > 0 && est[i] > now[i] ? (double) est[i] / (double) now[i] - 1.0 : 0.0; }
}
// Where a card's ring reserve starts for a layer in N chunks (cs_ring_floor): one entry of the largest class plus two largest blocks short of tail_end, moved down to the
// block edge of the home it falls in. fe: that start. ring_hi(rc): the class's grid blocks in front of the tail area (the stream never writes the tail area's blocks).
// False when a class holds less than one entry (ceil(E/N) blocks) between fe and there. R: E, B, gn, gbase. S: base, n, B.
template <class R>
static inline int32_t ppx_ring_hi(const R & rc, size_t tail_end) {
    return std::min<int32_t>((int32_t) rc.gn, tail_end > rc.gbase ? (int32_t) ((tail_end - rc.gbase) / rc.B) : 0);
}
template <class R, class S>
static inline bool ppx_ring_floor(const std::vector<R> & rcls, const std::vector<S> & segs, size_t tail_end, int N, size_t & fe) {
    if (rcls.empty() || N <= 0) { return false; }
    size_t Lmax = 0, Bmax = 0;
    for (const auto & rc : rcls) { Lmax = std::max(Lmax, (size_t) ((rc.E + N - 1) / N) * rc.B); Bmax = std::max<size_t>(Bmax, rc.B); }
    fe = tail_end - std::min(Lmax + 2 * Bmax, tail_end);
    for (bool moved = true; moved; ) {
        moved = false;
        for (const auto & sg : segs) {
            const size_t end = sg.base + (size_t) sg.n * sg.B;
            if (sg.B == 0 || fe <= sg.base || fe >= end) { continue; }
            const size_t edge = sg.base + (fe - sg.base) / sg.B * sg.B;
            if (edge < fe) { fe = edge; moved = true; }
        }
    }
    for (const auto & rc : rcls) {
        const int32_t lo = fe > rc.gbase ? (int32_t) ((fe - rc.gbase + rc.B - 1) / rc.B) : 0;
        if (ppx_ring_hi(rc, tail_end) - lo < (rc.E + N - 1) / N) { return false; }
    }
    return true;
}


// A pass the pool refused (its graph did not fit the lend): the call goes on in smaller passes from this token of the call,  whose outputs sit on
// the last token only keeps what ran before the refused pass and goes on from there; a call with logits on earlier tokens (llama-perplexity: every token) has the outputs
// of the passes before it in the output buffer, which a sub-call would overwrite, so the whole call is taken back and runs again from token 0 (Inkling 2 PPL:
// "graph needs 4226 MiB, the external buffer holds 3717 MiB" at the second chunk; the run ended with no PPL).
static inline int64_t ppx_refused_rerun_from(bool outputs_on_last_only, int64_t n_tokens_prev) {
    return outputs_on_last_only ? n_tokens_prev : 0;
}

// A graph's bytes carry the logits of the pass's outputs (one row of the vocabulary per output token, row_b bytes as the graph measures them). The sizes a pool has
// measured came from passes with other outputs than the call to plan: llama-perplexity asks logits for the second half of a chunk, so its first passes hold few rows and
// the passes at the end of the call all of them (Inkling 2 Mini: 2915 MiB at 1707 outputs, 4226 MiB at 2731 outputs, the pool lent 3400). The measured size is taken
// net of its own rows and the rows of the worst pass of the call (the call's outputs sit at its end: at most min(pass, outputs of the call)) are added.
static inline double ppx_need_for_outputs(double measured, double measured_out, double row_b, double n_pass, double n_out_call) {
    return std::max(0.0, measured - measured_out * row_b) + std::min(n_pass, n_out_call) * row_b;
}

// what lies in front of a call's prompt graphs: the dense split's copies and the draft's area (what it keeps while its weights are out). Without the draft's 14.4 MiB
// the first pass of a call lent 721.7 MiB on card 2 where the last one took 725.8, and both cards were waited for between two passes of the pipeline: 173 ms of
// request 1 and 125 of request 2 (NemoChonk Nano + MTP)
static inline size_t ppx_call_front(size_t copies, size_t draft) { return copies + draft; }

// The lend a call starts with. alias_release keeps what the last graph needed, so a call starts with the lend of the call before it, and a stream pass of the new call
// finds those blocks taken until its own release (a sync point after its pass): llama-perplexity's 2048-token pass with 2048 logits rows lent 3163 MiB of a 3717.9 MiB pool,
// the next chunk's first pass needs 1221 MiB, and its stream ring found 555 MiB of class 0 for a layer of 596: "cstream: layer 20 finds too few blocks". The kept lend comes
// down to this call's pass (est_pass, measured or from the line), never below what a decode graph borrows; est_pass 0 (not known) or a bigger pass keeps it.
static inline size_t ppx_call_lend_keep(size_t kept, size_t est_pass, size_t dec_need) {
    if (est_pass == 0 || est_pass >= kept) { return kept; }
    return std::max(est_pass, dec_need);
}

// The SSD rate a stream call measured: every pass of the call reads its pass's mapped bytes again (each pass streams the experts no card holds), so the call's
// bytes are pass_bytes x passes over the call's time. Earlier one pass's bytes went over the whole call's time: a 5-pass call read a fifth of the rate
// (the 8 GB laptop Qwen3.8 14k: 50 GB a pass, 5 passes in 146.4 s measured 0.34 GB/s against the pool readers' 1.75).
static inline double ppx_ssd_rate_gbs(double pass_bytes, double passes, double call_us) {
    if (call_us <= 0.0 || pass_bytes <= 0.0) { return 0.0; }
    return pass_bytes * std::max(1.0, passes) / (call_us * 1e3);
}

// ---- The pass size of a prompt call, calculated
// ----
// time(k passes of p tokens) = k x fixed_us + p x back_us_tok + the sum over the passes of p x (us_cell x cells read) over the attention kinds.
//   fixed_us:    what every pass pays whatever its tokens: the weights that wait in RAM go over the link again. 0: the model is whole on the card
//   back_us_tok: once a call, per token of its largest pass: the weights that pass's graph pushed off the card come back for the answer
//   a kind:      the attention layers of one sort, all together. A layer that sees the whole context reads every cell before the pass, and of the pass itself all cells
//                (the masked ones too) or, from `skip` queries on, about half of them: the kernel leaves out the tiles behind each query. Measured on the CUDA cards,
// the share of all cells up to the pass's end that is read:
//                    queries                  512    1024       2048       4096   8192
//                    empty context            1.00   0.72-0.75  0.62-0.63  0.56   0.53     (the rule below: 0.750, 0.625, 0.563, 0.531)
//                    behind 12288 cells       1.00   0.97       ...        ...    0.81     (0.981, 0.813)
//                So one long pass reads hardly more than many short ones. Until that day every pass was priced at all its cells and prompts were cut into too many
//                passes. A sliding window's layer reads its window and its block of queries whatever the cells (only cells behind a query are left out, none
//                before a window); a sparse selection reads what is there up to its gate; a recurrent layer reads none (no kind)
// Fewer passes save fixed parts, smaller passes save attention: the equal passes with the least sum, none larger than what fits. A token's other compute is the same
// for every size and left out. Whole calls measured (the two-card machine RTX 3090, Qwen3.8 27B, 13.7k tokens): on a simulated 8 GB card (8 GiB of weights in RAM, 0.34 s
// a pass) passes of 512 took 20.0 s, of 2016 12.0 s, of 3520 10.9 s; whole on the card passes of 512 took 9.6 s, of 3520 9.4 s. A single pass's time inside a call
// misleads: the card still works on it while the next pass is counted.
struct ppx_att_kind {
    double us_cell = 0.0;   // us a token per cell read, all layers of the kind together (the load probe's slope of this KV type x the layers); 0: off
    double until   = 0.0;   // the cells from which a token's cost stays flat: 0 never (the layers see the whole context), else the sliding window or the sparse gate
    double block   = 0.0;   // with `until`: a token also reads the queries of its block, at most this many (a window layer attends in blocks); 0: none of them
    double skip    = 0.0;   // the queries from which the kernel leaves out the masked cells of its own pass (the backend says it: ggml_backend_fork_att_skip_fork); 0: never
    // the kind's measured curve, all its layers together: us of a whole pass of P[i] tokens that reads C[j] cells. np 0: none, the straight line us_cell stands
    int np = 0, nc = 0;
    double P[4] = {}, C[8] = {}, us[4][8] = {};
};
// us a token of a kind when a pass of `pass` tokens reads `rows` cells: between the samples a line, past the last one its slope (--moe att-curves=1), else us_cell a cell
static inline double ppx_att_us(const ppx_att_kind & a, double pass, double rows) {
    if (a.np <= 0 || a.nc < 2 || !(pass > 0.0)) { return a.us_cell * rows; }
    const auto line = [](const double * x, const double * y, int n, double at) {
        if (n < 2) { return y[0] * at / x[0]; }
        int k = 0;
        while (k + 2 < n && at > x[k + 1]) { ++k; }
        return std::max(0.0, y[k] + (at - x[k]) * (y[k + 1] - y[k]) / (x[k + 1] - x[k]));
    };
    double t[4];
    for (int i = 0; i < a.np; ++i) { t[i] = line(a.C, a.us[i], a.nc, rows); }
    return line(a.P, t, a.np, pass) / pass;
}
static inline double ppx_att_rows(const ppx_att_kind & a, double pass, double cells_end) {
    const auto own = [&](double q) { return a.skip > 0.0 && q >= a.skip ? std::min(q, 0.5 * q + 256.0) : q; };   // of its own pass (or block) a token reads the cells before it
    const double seen = cells_end - pass + own(pass);
    return a.until > 0.0 ? std::min(seen, a.until + own(std::min(pass, a.block))) : seen;
}
// The attention type that sets what a token costs at `cells` cells of context. The planner's rules file is keyed by it (llama-rules-fork.h): a rule belongs to
// a type, not to a model, so a model nobody has seen takes the rules of its types. "full": most of the cost still grows with the context (layers that see all of
// it, and a window or a sparse selection that is not full yet); "window", "sparse": most of it is flat (the larger of the two); "recurrent": no layer attends.
// us_cell is a kind's weight here: its layers (the count is the same on every machine, a probe's time is not)
static inline const char * ppx_phase(const ppx_att_kind * a, int n, double cells) {
    const double c = std::max(cells, 1.0);
    double grow = 0.0, win = 0.0, spr = 0.0;
    for (int i = 0; i < n; ++i) {
        if (a[i].until <= 0.0 || c < a[i].until) { grow += a[i].us_cell * c; }
        else if (a[i].block > 0.0)               { win  += a[i].us_cell * a[i].until; }
        else                                     { spr  += a[i].us_cell * a[i].until; }
    }
    if (grow + win + spr <= 0.0) { return "recurrent"; }
    return grow >= std::max(win, spr) ? "full" : win >= spr ? "window" : "sparse";
}
struct ppx_pick { uint32_t pass = 0, k = 0; double us = 0.0, fixed_us = 0.0, back_us = 0.0, att_us = 0.0; };
// n tokens after cells0 cells in passes of `pass` tokens (the last one the rest): the equation's sum, us
static inline ppx_pick ppx_passes_us(uint32_t n, double cells0, uint32_t pass, double fixed_us, double back_us_tok, const ppx_att_kind * att, int n_att) {
    ppx_pick o;
    if (n == 0 || pass == 0) { return o; }
    o.pass = std::min(n, pass);
    double done = 0.0;
    for (uint32_t left = n; left > 0; ) {
        const uint32_t p = std::min(left, pass);
        left -= p; done += (double) p; o.k++;
        for (int i = 0; i < n_att; ++i) { o.att_us += (double) p * ppx_att_us(att[i], (double) p, ppx_att_rows(att[i], (double) p, cells0 + done)); }
    }
    o.fixed_us = fixed_us * (double) o.k;
    o.back_us  = back_us_tok * (double) o.pass;
    o.us = o.fixed_us + o.back_us + o.att_us;
    return o;
}
// The pass size with the least time: k equal passes (equal ones read the fewest cells of a layer that sees the whole context: the sum of the passes' squares), k from
// the fewest that fit (`fit`: the largest pass the pools lend) upwards, every count tried: a window's block gives the sum a second dip below the block's size, so no
// stop at the first rise. The search ends where the fixed parts alone reach the best sum (no count beyond can win) or a pass would fall under `least` tokens (the
// pool's least pass, KVZ_LEAST_PASS). Ties keep the fewer passes.
static inline ppx_pick ppx_pass_pick(uint32_t n, double cells0, uint32_t fit, double fixed_us, double back_us_tok, const ppx_att_kind * att, int n_att, uint32_t least = 64) {
    ppx_pick best;
    if (n == 0 || fit == 0) { return best; }
    for (uint32_t k = (n + fit - 1) / fit; k <= n; ++k) {
        const uint32_t p = (n + k - 1) / k;
        if (best.pass > 0 && (p < least || fixed_us * (double) k >= best.us)) { break; }
        const ppx_pick c = ppx_passes_us(n, cells0, p, fixed_us, back_us_tok, att, n_att);
        if (best.pass == 0 || c.us < best.us) { best = c; }
    }
    return best;
}
// The whole plan of a prompt call: every pass's length, first to last.
// sum (if asked): the plan's time and its parts.
// shortcut: equal lengths (ppx_pass_pick): the least sum for layers that see the whole context, wherever the prompt stands, and for flat ones. A model whose cost stops
// growing at a sparse gate wants smaller passes before the gate and the largest after it: a length per territory once a pool with such a model asks here (none does:
// the experts' pools keep their own rule), with the server's call cut at each change of length (a call runs one length)
static inline std::vector<uint32_t> ppx_pass_plan(uint32_t n, double cells0, uint32_t fit, double fixed_us, double back_us_tok, const ppx_att_kind * att, int n_att, uint32_t least = 64,
                                                  ppx_pick * sum = nullptr) {
    const ppx_pick p = ppx_pass_pick(n, cells0, fit, fixed_us, back_us_tok, att, n_att, least);
    if (sum) { *sum = p; }
    std::vector<uint32_t> v;
    for (uint32_t left = n; p.pass > 0 && left > 0; left -= v.back()) { v.push_back(std::min(left, p.pass)); }
    return v;
}

// ---- What each further pass of an expert model costs beside its compute ----
// The price of a pass takes a layer's upload as hidden wherever its compute is longer, so a pass more looked free. GLM 5.3 Flash, 11457 tokens, second card at 100 W:
// a pass brings 93-99 GB of experts; one pass took 11.89 s, passes of 3456 + 3228 + 4773 tokens 4.31 + 4.48 + 5.88 = 14.67 s with the first card's kernels at 7.85 and 8.15 s: the rest is waiting.
// The time a pass's cards stood without a kernel (us): its wall time less the kernels. together: the cards worked side by side (a split pass), the busiest one counts; else one after the other
static inline double ppx_card_wait_us(double wall_us, const double * kern_us, int n, bool together) {
    double most = 0.0, sum = 0.0;
    for (int i = 0; i < n; ++i) { most = std::max(most, kern_us[i]); sum += kern_us[i]; }
    return std::max(0.0, wall_us - (together ? most : sum));
}

// The prompts that ran, pass by pass: what a plan really took stands above any estimate. A pass that starts where the last one ended belongs to the same prompt
struct ppx_prompt_run { uint32_t cells0 = 0, n = 0; std::vector<uint32_t> lens; double us = 0.0; };
static inline void ppx_prompt_run_add(std::vector<ppx_prompt_run> & ran, uint32_t cells0, uint32_t n, double us) {
    if (ran.empty() || ran.back().cells0 + ran.back().n != cells0) {
        if (ran.size() >= 64) { ran.erase(ran.begin()); }
        ran.push_back({ cells0, 0, {}, 0.0 });
    }
    ran.back().n += n; ran.back().us += us; ran.back().lens.push_back(n);
}
// The lengths that ran faster than the plan of k passes for this prompt (n tokens within 3 %, after about the same cells), its newest run per count of passes; empty: the plan
// stays, also when k passes never ran here (nothing to compare). fit: the largest pass the pools lend now
static inline std::vector<uint32_t> ppx_prompt_run_faster(const std::vector<ppx_prompt_run> & ran, uint32_t n, uint32_t cells0, size_t k, uint32_t fit) {
    std::vector<const ppx_prompt_run *> last;   // the newest run of each count
    for (auto r = ran.rbegin(); r != ran.rend(); ++r) {
        if (!ppx_run_near(r->n, n) || std::fabs((double) r->cells0 - (double) cells0) > 0.03 * (double) n) { continue; }
        if (std::none_of(last.begin(), last.end(), [&](const ppx_prompt_run * x) { return x->lens.size() == r->lens.size(); })) { last.push_back(&*r); }
    }
    const auto per_tok = [](const ppx_prompt_run * r) { return r->us / (double) r->n; };
    const ppx_prompt_run * own = nullptr, * best = nullptr;
    for (const ppx_prompt_run * r : last) {
        if (r->lens.size() == k) { own = r; }
        if (best == nullptr || per_tok(r) < per_tok(best)) { best = r; }
    }
    if (own == nullptr || best == own) { return {}; }
    std::vector<uint32_t> v = best->lens;
    const int64_t end = (int64_t) v.back() + (int64_t) n - (int64_t) best->n;   // the last pass takes the few tokens this prompt has more or less
    if (end <= 0) { return {}; }
    v.back() = (uint32_t) end;
    return *std::max_element(v.begin(), v.end()) <= fit ? v : std::vector<uint32_t>();
}

// ---- A model whole on the cards with every matrix cut over them (the joint device): its prompt pass by time ----
// us(a pass of p tokens that ends at c cells) = fixed + p x (tok + elem x the K and V elements a token reads there).
//   fixed: what a pass costs whatever its tokens, measured apart: the host's part of a pass (its time less the cards') and a one-token pass
//   elements: what a token computes against a cell (query heads x key and value length, the kind's layers together): e_whole in the layers that see the whole
//             context (all cells up to the pass's end), e_win in the sliding-window layers, which read their window and the RESERVED pass whatever the pass
//             that runs (the ring holds both): Gemma 4 31B, a reserve of 4096 with passes of 2048 ran 4 % slower
// Measured (two RTX 3090, Gemma 4 31B, passes of 2048 tokens): fixed about 52 ms (host 29 + a one-token pass 23), 0.43-0.49 ms a token, about 7 ns a
// token and cell in the 10 whole-context layers (29 ms more a pass every 2048 cells), 12.5 ns in the 50 window layers by the reserve of 4096 against 2048.
struct ppx_cut_model { double fixed_us = 0.0, tok_us = 0.0, elem_us = 0.0; bool ok = false; };
struct ppx_cut_pass  { uint32_t p = 0; double elems = 0.0, us = 0.0; };   // a pass that ran: tokens, the elements a token read, its time
static inline double ppx_cut_elems(double e_whole, double e_win, double win, double reserve, double c_end) { return e_whole * c_end + e_win * std::min(c_end, win + reserve); }
static inline double ppx_cut_us(const ppx_cut_model & m, uint32_t p, double elems) { return m.fixed_us + (double) p * (m.tok_us + m.elem_us * elems); }
// tok and elem by least squares over the passes of 256 tokens or more: a token's time less the fixed part against the elements it read. No model under two passes.
// Passes that read within 5 % of the same elements (one position, or no layer that sees the whole context) say nothing of a cell: elem 0, all of it a token's time
static inline ppx_cut_model ppx_cut_fit(const std::vector<ppx_cut_pass> & v, double fixed_us) {
    ppx_cut_model m;
    m.fixed_us = std::max(0.0, fixed_us);
    double n = 0.0, sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0, lo = 0.0, hi = 0.0;
    for (const auto & s : v) {
        if (s.p < 256 || !(s.us > 0.0)) { continue; }
        const double x = s.elems, y = std::max(0.0, s.us - m.fixed_us) / (double) s.p;
        lo = n > 0.0 ? std::min(lo, x) : x; hi = std::max(hi, x);
        n += 1.0; sx += x; sy += y; sxx += x * x; sxy += x * y;
    }
    // no fixed cost measured is no model: taken as zero, the smallest passes look best (65 to 72 tokens on a pair of two backends, whose cards report no times)
    if (n < 2.0 || !(fixed_us > 0.0)) { return m; }
    const double den = n * sxx - sx * sx;
    if (hi > 0.0 && hi - lo > 0.05 * hi && den > 0.0) { m.elem_us = std::max(0.0, (n * sxy - sx * sy) / den); }
    m.tok_us = std::max(0.0, (sy - m.elem_us * sx) / n);
    m.ok = true;
    return m;
}
// The pass a context is best reserved for (reserve = pass). A token costs fixed / p + elem x (e_win x (win + p) + e_whole x p / 2) beside what no pass size
// changes: the least is at p = sqrt(fixed / (elem x (e_win + e_whole / 2))). 0: no cost of a cell known (nothing to weigh the fixed part against: the largest that fits)
static inline uint32_t ppx_cut_best_pass(const ppx_cut_model & m, double e_whole, double e_win) {
    const double per_p = m.elem_us * (e_win + e_whole / 2.0);
    return m.ok && per_p > 0.0 && m.fixed_us > 0.0 ? (uint32_t) std::sqrt(m.fixed_us / per_p) : 0u;
}
// what a prompt of n tokens from 0 cells costs in equal passes of p with the context reserved for p, us (the planner's reason in the log, and its 3 % rule)
static inline double ppx_cut_prompt_us(const ppx_cut_model & m, double e_whole, double e_win, double win, uint32_t n, uint32_t p) {
    double us = 0.0, c = 0.0;
    for (uint32_t left = n; left > 0 && p > 0; ) { const uint32_t q = std::min(left, p); left -= q; c += q; us += ppx_cut_us(m, q, ppx_cut_elems(e_whole, e_win, win, p, c)); }
    return us;
}

// where the rows [r0, r1) of a tensor cut by rows lie in a card's part that holds the rows [a, b): the first row of both and their number (0: none)
struct msplit_rows { int64_t first, n; };
static inline msplit_rows msplit_rows_in(int64_t r0, int64_t r1, int64_t a, int64_t b) {
    const int64_t lo = r0 > a ? r0 : a, hi = r1 < b ? r1 : b;
    return { lo, hi > lo ? hi - lo : 0 };
}

// Where card j's part of a tensor cut along one axis lies in the whole tensor's bytes, the one RAM copy included: `count` passes along the axis, `run` bytes
// apart, and in each pass the card's pieces (one for each block of a fused matrix it has elements of). In the part the pieces of a pass lie one behind the
// other and the passes part_run bytes apart. A cut along the last axis is one pass: a byte range. A cut by columns is `count` rows of a piece's bytes with
// the two strides: what a 2D tensor write takes. No copy of the tensor in the parts' layout is needed for either.
//   total, run      the tensor's bytes, and those of one pass along the axis (the axis after it steps by them; the last axis: all bytes)
//   unit_b, unit_n  unit_n elements along the axis take unit_b bytes (a quantized row: one block of the type)
//   ne, nr, n_seg   the cut: block g repeats nr[g] times and card k holds ne[g * n + k] elements of each
// Does an answer of `tokens` tokens pay for its change to the matrices' parts and back? Each token takes whole_us on whole layers and parts_us on the parts; all values measured, none fixed.
// One not known yet (0): yes, the start's pick stands
static inline bool msplit_pays(double tokens, double whole_us, double parts_us, double both_ways_us) {
    return !(tokens > 0.0 && whole_us > 0.0 && parts_us > 0.0 && both_ways_us > 0.0) || tokens * (whole_us - parts_us) > both_ways_us;
}
// The start's time of an answer's token, from tokens run one after the other: the mean over the last half of their time. A card at its power limit lowers its clock only some tenths of a
// second after the load begins. The fastest of four tokens, taken before, called the parts 3 % faster and the answer ran 2 % slower on them (Muse Glimmer 30B, cards at 280 and 100 W)
static inline double settled_token_us(const std::vector<double> & us) {
    double all = 0.0, late = 0.0;
    int n = 0;
    for (double t : us) { all += t; }
    for (size_t i = us.size(); i-- > 0 && (n == 0 || late + us[i] <= all / 2.0); ++n) { late += us[i]; }
    return n > 0 ? late / n : 0.0;
}
// What a token of an answer really took in this process, on whole layers (0) and on the matrices' parts (1), by the KV's length in powers of two cells. The start times both on an empty KV
struct msplit_times {
    double us[2][32] = {};
    static int len(double cells) { int k = 0; for (; cells >= 2.0 && k < 31; cells /= 2.0) { ++k; } return k; }
    void ran(bool parts, double cells, double token_us) {
        double & mine = us[parts][len(cells)], & other = us[!parts][len(cells)];
        // changed by more than what the pick stood on (a power limit came or went): the other place is tried again
        if (mine > 0.0 && other > 0.0 && std::fabs(token_us - mine) > std::fabs(other - mine)) { other = 0.0; }
        mine = token_us;
    }
    // not run at this length: the start's timing, or the longest at a shorter KV. Both are too good rather than too bad, so a place that may win is tried once
    double at(bool parts, double cells, double start_us) const {
        const int k = len(cells);
        if (us[parts][k] > 0.0) { return us[parts][k]; }
        for (int j = 0; j < k; ++j) { start_us = std::max(start_us, us[parts][j]); }
        return start_us;
    }
};
struct msplit_piece { size_t off, at, bytes; };   // of one pass: where it starts in the whole tensor's pass and in the part's
struct msplit_cut   { size_t run = 0, part_run = 0, count = 0; std::vector<msplit_piece> piece; };
static inline msplit_cut msplit_part_cut(size_t total, size_t run, size_t unit_b, size_t unit_n, const int64_t * ne, const uint32_t * nr, uint32_t n_seg, size_t n, size_t j) {
    msplit_cut c;
    c.run   = run;
    c.count = run > 0 ? total / run : 0;
    const auto at = [&](int64_t x) { return (size_t) x * unit_b / unit_n; };
    int64_t x = 0;
    for (uint32_t g = 0; g < n_seg; ++g) {
        for (uint32_t i = 0; i < nr[g]; ++i) {
            for (size_t k = 0; k < n; ++k) {
                const int64_t e = ne[g * n + k];
                if (k == j && e > 0) { c.piece.push_back({ at(x), c.part_run, at(x + e) - at(x) }); c.part_run += at(x + e) - at(x); }
                x += e;
            }
        }
    }
    return c;
}
// the bytes card j's part takes: what the planner prices before a part is made
static inline size_t msplit_part_bytes(const msplit_cut & c) { return c.part_run * c.count; }
