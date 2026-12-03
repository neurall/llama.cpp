// The RAM pool's fill sizes its own thread count from what it reads (ggml-rampool-fork.cpp, the fill). The read-thread probe times 1 MiB preads, one in flight
// a thread; the fill and the pool's readers issue one slice at a time through the async engine (ggml-read-fork.h) and wait for its last piece, so between two
// slices a thread has nothing on the drive. Kimi K3.1 on PC1, 2026-11-20: a probe that found the drive's rate at 4 threads (2: 5.38 GB/s, 4: 6.27) left the
// fill at 4.58 GB/s and the prompt stream at 4.4-4.5 GB/s, where b15843's probe had picked 16 threads and the same drive and files read 5.34 and 5.38.
// From the probe's count the fill doubles its threads while a window reads more than 5% faster than the one before; the doubling that bought less is taken
// back (the smallest count near the best, as the probe's own rule). The pool's readers start with the count the fill settled on.
#pragma once

#include <algorithm>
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

// Reads ahead use what the drive has left beside the demand reads (user 2026-12-03: "utilize remaining bw keeping small reserve left"): at most cap of them in flight,
// AIMD on the demand queue: a demand that finds others queued behind ahead reads in flight halves it, an ahead read done while no demand waits grows it by 1/cap
// (about one per round), never above readers - 1 (one reader stays free for decode's own reads), never below 1 (the queue still drains).
static inline double rp_ahead_cap_next(double cap, bool demand_backlog, int readers) {
    const double hi = std::max(1.0, (double) readers - 1.0);
    cap = demand_backlog ? cap * 0.5 : cap + 1.0 / std::max(1.0, cap);
    return std::min(hi, std::max(1.0, cap));
}
