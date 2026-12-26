// The RAM pool's fill sizes its own thread count from what it reads (ggml-rampool-fork.cpp, the fill). The read-thread probe times 1 MiB preads, one in flight
// a thread; the fill and the pool's readers issue one slice at a time through the async engine (ggml-read-fork.h) and wait for its last piece, so between two
// slices a thread has nothing on the drive. Kimi K3.1 on PC1, 2026-11-20: a probe that found the drive's rate at 4 threads (2: 5.38 GB/s, 4: 6.27) left the
// fill at 4.58 GB/s and the prompt stream at 4.4-4.5 GB/s, where b15843's probe had picked 16 threads and the same drive and files read 5.34 and 5.38.
// From the probe's count the fill doubles its threads while a window reads more than 5% faster than the one before; the doubling that bought less is taken
// back (the smallest count near the best, as the probe's own rule). The pool's readers start with the count the fill settled on.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <vector>
#include <utility>

struct rp_thread_tune {
    int    n        = 1;       // threads now
    double last_gbs = 0.0;     // the rate of the last window (0: none yet)
    bool   settled  = false;   // no more doubling
};

// one window's rate at t.n threads: the next count (more threads to start when it grew), or settled
static inline rp_thread_tune rp_tune_step(rp_thread_tune t, double gbs, int cap) {
    if (t.settled) { return t; }
    if (t.last_gbs > 0.0 && gbs < 1.05 * t.last_gbs) { t.n = std::max(1, t.n / 2); t.settled = true; return t; }   // the doubling bought less than 5%: the count before it
    t.last_gbs = gbs;
    if (t.n >= cap) { t.settled = true; return t; }
    t.n = std::min(cap, t.n * 2);
    return t;
}

// The pool's start and its grows against the RAM a request needs beside it (llama-moecache-fork.cpp: rp_start_want, rp_resize). Kimi K3.1 on PC1, 2026-11-20:
// sessions of short requests grew the pool and stored 12.05 GiB kept beside it; the next start took 229.6 GiB where the equation gave 217.0, its 12.5k-token
// prompt needed 13.3 GiB beside the pool (the cross-card staging blocks of a full pass, its buffers) and RAM available fell to 1.5 GiB: the server was killed.
// The need is measured at each request's lowest point and the largest one kept; a learned start above the equation waits for one.
struct rp_size_rule {
    size_t eq;       // the equation's start (common_auto_pin's budget less what the loader pinned)
    size_t avail;    // RAM available now
    size_t kept;     // stored: the RAM the last session left beside its pool (0: none stored)
    size_t need;     // stored: the most RAM a request needed beside the pool, at its lowest point (0: none measured)
    size_t gfloor;   // what a grow leaves free (rp_grow_floor)
};
static inline size_t rp_start_pick(const rp_size_rule & r) {
    // never more than RAM really available less the floor: the budget is taken at the load's start and can be far above it (GLM 5.3 3.5-bit, 2026-11-27: budget
    // 211.3 GiB beside 108.1 available; the pool took the budget, its first two size classes took 104 GiB, the third got 0 blocks and the request failed).
    // Capped here, ggml_rampool_open_fork's share shrinks every class alike.
    const size_t cap = r.avail > r.gfloor ? r.avail - r.gfloor : 0;
    if (r.eq == 0 || r.kept == 0) { return std::min(r.eq, cap); }
    const size_t keep = std::max(std::max(r.kept, r.gfloor), r.need > 0 ? r.need + r.gfloor : 0);
    if (r.avail <= keep) { return std::min(r.eq, cap); }   // less RAM than that room: the equation, computed from what is available now
    const size_t learned = r.avail - keep;
    return std::min(r.need > 0 ? learned : std::min(learned, r.eq), cap);   // no need measured: the learned start only ever lowers the equation's
}
// the RAM a request needed beside the pool: available at the start, less the pool, less the least available since
static inline size_t rp_need_now(size_t avail0, size_t pool, size_t low) {
    return avail0 > pool + low ? avail0 - pool - low : 0;
}
// RAM a request start gives back from the pool (between calls, no graph runs): what the request is expected to take beside the pool on top of the floor, less
// what is free. The growth expected: the largest fall of available RAM inside an earlier request of this process (measured); before the first request, the
// fall since the server's ready point (llama_moe_boot_wait_fork; was the fall since the fill's end, which counted the pool's own pages charged after the
// fill: 219-224 GiB "growth" on Ergo and Kimi K3.1, the whole pool given back, bug-log 25). The staging the first request pins is bounded by
// xstage-piece-fork.h (the RAM over the floor), so it needs no room here. A shrink during a big prompt cannot help: a chunk goes only
// whole, with no block read by the last two graphs, and a layer-major prompt reads a block of every chunk (PC1 2026-12-07: K3.1 32k and Ergo 12k at 224 GiB
// of pool, the in-step give-back freed 0.00 GiB at 2.7-3.4 GiB available, run.py's guard killed both at 0.6-0.7)
// what a request takes for a while and gives back before its end: the RAM available at its end less the least during it. The part a request keeps
// (the prompt cache's spare, the pool heap) already shows in the next request's available RAM and is what the resize's under-floor give-back covers;
// counting it as growth again gave the pool away twice (Qwen4 8 GB, rel_ergo_t3: request 1 fell 4.03 GiB, kept 3.55 of it, the resize grew 1.10 GiB,
// request 2's start gave back 4.14 GiB: its prompt 2173 against 3782 t/s, bug-log 33)
static inline size_t rp_request_transient(size_t avail_end, size_t low) {
    return avail_end > low ? avail_end - low : 0;
}
static inline size_t rp_begin_grow(bool measured, size_t drop_max, size_t avail_filled, size_t avail_now) {
    if (measured) { return drop_max; }   // a request measured: what it held, even 0 (0 is no reason to fall back to the load's fall)
    return avail_filled > avail_now ? avail_filled - avail_now : 0;
}
static inline size_t rp_begin_ask(size_t avail_now, size_t floor, size_t grow) {
    return floor + grow > avail_now ? floor + grow - avail_now : 0;
}
// a grow of `want` bytes stops where the measured need and the grow floor stay free (0 need: none measured, the grow's own rule)
// shortcut: a fresh state measures its first requests only, a later heavier one can still find the pool grown into its room; upgrade with a give-back during a request
static inline size_t rp_grow_cap(size_t want, size_t avail0, size_t pool, size_t need, size_t gfloor) {
    if (need == 0) { return want; }
    const size_t top = avail0 > need + gfloor ? avail0 - need - gfloor : 0;
    return pool >= top ? 0 : std::min(want, top - pool);
}

// The chunk a shrink gives back next (ggml_rampool_shrink_fork): of the candidates (bytes of each class's last chunk, its pressure; skipped or empty: bytes 0),
// the smallest that covers what is still asked (equal size: the lower pressure), else the lowest pressure as before. -1: none. W10 Qwen3.8 2026-11-29: the
// lowest-pressure rule gave 1.00 GiB for a 0.08 GiB ask, 4.1 GiB for 2.3 asked over a request.
static inline int rp_pick_shrink(const std::vector<std::pair<size_t, double>> & cand, size_t left) {
    int cover = -1, low = -1;
    for (size_t i = 0; i < cand.size(); ++i) {
        const auto & [b, pr] = cand[i];
        if (b == 0) { continue; }
        if (low < 0 || pr < cand[(size_t) low].second) { low = (int) i; }
        if (b >= left && (cover < 0 || b < cand[(size_t) cover].first || (b == cand[(size_t) cover].first && pr < cand[(size_t) cover].second))) { cover = (int) i; }
    }
    return cover >= 0 ? cover : low;
}
// The grow between requests may take back the bytes a prompt pass borrowed (rp_give) beyond the cap that keeps the prompt's peak free: the next pass gives
// them back again, decode meanwhile reads them from RAM. lent: borrowed and not grown back; free_now: RAM available now; gfloor: the grow floor.
static inline size_t rp_grow_with_loan(size_t capped, size_t want, size_t lent, size_t free_now, size_t gfloor) {
    const size_t loan = std::min({ want, lent, free_now > gfloor ? (free_now - gfloor) / 2 : (size_t) 0 });
    return std::max(capped, loan);
}

// What the RAM pool takes back at decode start of a request whose prompt passes borrowed from it (rp_give): the whole loan, as far as the RAM available once the
// passes' host buffer is released (free_now) stays above `keep` (the system's floor and the decode graph's own host buffer). Not the grow's half above the grow floor
// (rp_grow_with_loan): these bytes were the pool's before the prompt and the buffer that took them is gone. W10 8 GB, 16 GB RAM, Inkling 12k, 2026-11-29: the
// loan stayed into decode (pool 4.4 -> 1.0 GiB, 27% of decode misses from the SSD, 25.6 -> 12.9 o/s) and the grow after the request added 0.41 GiB.
static inline size_t rp_repay_bytes(size_t lent, size_t free_now, size_t keep) {
    return std::min(lent, free_now > keep ? free_now - keep : (size_t) 0);
}

// Decode-start re-hot of the RAM pool (fork, 2026-12-03): a layer-major prompt fills the pool with the walk's experts, so decode's hot experts the cards do not
// hold are on the SSD. Swaps: the i-th hottest expert outside the pool (out_h ascending, lower = needed sooner) replaces the i-th coldest evictable resident (in_h
// descending) while it is hotter. Returns the number of swaps.
static inline size_t rp_rehot_pairs(const double * out_h, size_t n_out, const double * in_h, size_t n_in) {
    size_t n = 0;
    while (n < n_out && n < n_in && out_h[n] < in_h[n]) { ++n; }
    return n;
}

// The elements the fill reads into RAM (ggml_rampool_fill_fork): never one a card holds or is about to take (heat HUGE_VAL): one tier per expert (user
// 2026-12-04: "top rule. no moe dupes in tiers"; the fill put them into the blocks left over, 836 slices / 6.7 GiB on Ergo, and a slice a card took before the
// fill was never freed again). A card's eviction moves the expert to RAM (the swap), so no RAM copy is kept for it. The hottest first, up to the free blocks,
// then in file order (file neighbours become pool neighbours); the blocks left over are the highest ones.
struct rp_fill_el { double h; int32_t t, e; };
static inline void rp_fill_pick(std::vector<rp_fill_el> & v, size_t n_free) {
    v.erase(std::remove_if(v.begin(), v.end(), [](const rp_fill_el & x) { return x.h == HUGE_VAL; }), v.end());
    std::stable_sort(v.begin(), v.end(), [](const rp_fill_el & a, const rp_fill_el & b) { return a.h < b.h; });
    if (v.size() > n_free) { v.resize(n_free); }
    std::sort(v.begin(), v.end(), [](const rp_fill_el & a, const rp_fill_el & b) { return a.t != b.t ? a.t < b.t : a.e < b.e; });
}

// Reads ahead use what the drive has left beside the demand reads (user 2026-12-03: "keep live counter of decode generated bw, subtract from total bw to see how much
// is free"; "keeping small reserve left"): the bytes they may read in a window of win_s seconds, total_gbs the drive's rate (the fill's saturated windows), dem_gbs
// decode's demand reads now, reserve the share kept free. 0: none (the drive is busy with decode). Rates in GB/s.
static inline double rp_ahead_budget(double total_gbs, double dem_gbs, double reserve, double win_s) {
    const double free_gbs = total_gbs * (1.0 - reserve) - dem_gbs;
    return free_gbs > 0 ? free_gbs * 1e9 * win_s : 0.0;
}

// A layer-by-layer prompt (the walk) reads every slice from the drive once, as far as the pool can: which blocks a missing slice may take (ggml_rampool_walk_fork). The walk is at the
// layers [lo, hi), every layer below lo is finished; last: the last chunk of tokens runs, no later chunk asks the layer's slices again. need: the missing slice's layer,
// ahead: it is read ahead of its upload; vic: the layer of the slice whose block it would take, fresh: that slice came in during this walk. Layers are -1 when unknown.
// 0: no. 1: yes, a resident from before the walk. 2: yes and first: its next use is the next walk's, and it never earned its block in the answers. -1: only when no
// finished layer has a block, the layer with the farthest next use first (the last one still to come): one read later, one read saved for every remaining chunk.
// A slice first uploaded in the last chunk takes no block (it goes straight to the card); else a slice of a layer the walk has not finished stays: it would be read
// again in the same walk (Kimi K3.1 2026-12-26: 422-817 GiB read a prompt, 280 needed).
static inline int rp_walk_victim(int lo, int hi, bool last, int need, bool ahead, int vic, bool fresh) {
    if (last && !ahead && need >= lo && need < hi) { return 0; }
    if (vic >= hi && need >= lo && need < hi && !last) { return -1; }
    if (vic < 0 || vic >= lo) { return 0; }
    return fresh ? 2 : 1;
}

// Blocks per size class at the pool's open (user 2026-12-04: "by subtracting the top 2x24g of hottest you know exactly what moes and what classes and thus ram
// classes ratios", "even for models not fitting in ram"). Was: every class the same share of its GGUF elements, but the cards hold the classes in another ratio, so
// on Ergo one class kept free blocks and the other was short (269 slices from the SSD with everything fitting RAM + VRAM).
// v: every element's heat (h, lower = sooner back, HUGE_VAL = a card holds it or has it queued) and class. A card's element takes no block; each class keeps its
// floor (a layer's worth, capped at what it needs); then the hottest others until bytes; bytes left when all of them fit go to the classes the cards hold (the
// VRAM victims come back there), by their card bytes. Returns blocks per class, at most the class's elements.
struct rp_want_el { double h; int32_t c; };
static inline std::vector<uint64_t> rp_class_want(std::vector<rp_want_el> v, const std::vector<size_t> & size, size_t bytes, const std::vector<uint64_t> & floor_e) {
    const size_t n = size.size();
    std::vector<uint64_t> want(n, 0), card(n, 0), need(n, 0), fl(n, 0);
    for (const auto & x : v) { (x.h == HUGE_VAL ? card : need)[(size_t) x.c]++; }
    uint64_t used = 0;
    for (size_t c = 0; c < n; ++c) { fl[c] = std::min(c < floor_e.size() ? floor_e[c] : 0, need[c]); used += fl[c] * size[c]; }
    v.erase(std::remove_if(v.begin(), v.end(), [](const rp_want_el & x) { return x.h == HUGE_VAL; }), v.end());
    std::stable_sort(v.begin(), v.end(), [](const rp_want_el & a, const rp_want_el & b) { return a.h < b.h; });
    for (const auto & x : v) {
        const size_t c = (size_t) x.c;
        if (want[c] < fl[c]) { want[c]++; continue; }   // inside the floor already counted
        if (used + size[c] > bytes) { continue; }        // a smaller class's element may still fit
        want[c]++; used += size[c];
    }
    uint64_t cb = 0;
    for (size_t c = 0; c < n; ++c) { cb += card[c] * size[c]; }
    const uint64_t left = bytes > used ? bytes - used : 0;
    for (size_t c = 0; c < n; ++c) {
        if (want[c] < need[c] || cb == 0) { continue; }   // a class short of its own elements gets no swap room before them
        want[c] += std::min<uint64_t>(card[c], (uint64_t) ((double) left * (double) (card[c] * size[c]) / (double) cb) / size[c]);
    }
    return want;
}

