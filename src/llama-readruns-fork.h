// fork: which slices of one expert tensor form ONE file read (cstream's O_DIRECT reads of experts the RAM pool refused). Pure: no file, no GPU.
// Experts e, e+1, ... lie nb[2] apart, so the slices a pass needs (ascending file offsets) mostly touch: one big read at the drive's probed shape
// (ggml-read-fork.h: sr_blk x sr_qd in flight) instead of one small synchronous read per slice (the 8 GB laptop 4060, 0.7 MiB slices: 0.6 GB/s against 2.0 GB/s for 4 MiB x 8).
#pragma once
#include <cstddef>
#include <utility>
#include <vector>

struct rr_run { size_t beg, end; size_t first, count; };   // file bytes [beg, end) on the direct-read grid; slices first .. first + count - 1 lie inside

// off[i], len[i]: file offset and bytes of slice i, off ascending, slices not overlapping. align: the direct-read grid. gap: slices join a run across at most this
// many bytes between them (they are read too). max_bytes: a run's size limit (a single slice may exceed it: it is one run).
static inline std::vector<rr_run> rr_build_runs(const size_t * off, const size_t * len, size_t n, size_t align, size_t gap, size_t max_bytes) {
    std::vector<rr_run> r;
    for (size_t i = 0; i < n; ++i) {
        const size_t b = off[i] & ~(align - 1), e = (off[i] + len[i] + align - 1) & ~(align - 1);
        if (!r.empty()) {
            rr_run & x = r.back();
            if (b <= x.end + gap && e - x.beg <= max_bytes) { if (e > x.end) { x.end = e; } x.count++; continue; }
        }
        r.push_back({ b, e, i, 1 });
    }
    return r;
}

// The RAM pool's reader holds element e of a tensor and takes its neighbours along: of the next `window` queued jobs q[0..], those of the same tensor at e + 1, e + 2, ...
// in turn (the queue interleaves a layer's tensors: up e, gate e, down e, up e + 1), that still wait for a read (free), while the run stays within cap bytes
// (first_bytes the run so far, esz added per element). Returns their queue indices, ascending. A gap in e ends the run.
// One run's byte limit: the drive's measured queue (blk bytes x qd in flight, ggml-read-fork.h sr_blk/sr_qd), so one read keeps the drive busy, at least 4 MiB,
// at most 32 MiB (the landing limit). Used by cstream's batch reads and the RAM pool's readers.
static inline size_t rr_run_cap(size_t blk, int qd) {
    const size_t q = blk * (size_t) (qd > 0 ? qd : 1), lo = (size_t) 4 << 20, hi = (size_t) 32 << 20;
    return q < lo ? lo : q > hi ? hi : q;
}

// cstream's landing slots per link: as many runs in flight as fit the 32 MiB landing limit, 4 to 8 (three tensors are open at once, one more reads ahead).
static inline int rr_slots(size_t run_cap) {
    const size_t n = run_cap > 0 ? ((size_t) 32 << 20) / run_cap : 8;
    return n < 4 ? 4 : n > 8 ? 8 : (int) n;
}
// The order in which the copies first touch each run: copy i takes tensor 0, 1, 2 in turn. slice_run[k][i]: the run of copy i in tensor k, -1 none; n_runs[k]: tensor k's runs.
// Reads started in this order never leave the run a copy waits for behind one that is needed later. Returns (tensor, run).
static inline std::vector<std::pair<int, int>> rr_touch_order(const std::vector<std::vector<int>> & slice_run, const std::vector<size_t> & n_runs) {
    std::vector<std::pair<int, int>> o;
    std::vector<std::vector<char>> seen;
    size_t n = 0;
    for (size_t k = 0; k < slice_run.size(); ++k) { seen.emplace_back(n_runs[k], 0); if (slice_run[k].size() > n) { n = slice_run[k].size(); } }
    for (size_t i = 0; i < n; ++i) {
        for (size_t k = 0; k < slice_run.size(); ++k) {
            const int r = i < slice_run[k].size() ? slice_run[k][i] : -1;
            if (r >= 0 && !seen[k][(size_t) r]) { seen[k][(size_t) r] = 1; o.push_back({ (int) k, r }); }
        }
    }
    return o;
}

// At pool 0 (no RAM pool, low RAM) the CPU kernels must get their expert bytes through the expert-pointer hook whenever an expert tensor has no host bytes:
// `moved` tensors that left the file mapping just now, `with_loc` tensors that already carry a file location (the loader gave them no mapping at all: the 8 GB laptop Inkling
// sim-ram=3000, with `moved` alone the hook stayed off and the CPU dot read no-access memory), or the --moe pool-nomap switch.
static inline bool rr_cpu_hook_wanted(bool pool_on, size_t moved, size_t with_loc, bool force) {
    return !pool_on && (moved > 0 || with_loc > 0 || force);
}

// The hole a read goes through instead of a request of its own: reading it costs less than one more request. From the measured shape: a request of b_small bytes at
// r_small against the best rate r_max has a fixed cost of b_small/r_small - b_small/r_max seconds, in which the drive reads b_small x (r_max/r_small - 1) bytes. At most cap.
// (the 8 GB laptop Micron: the hole was one drive block, 16 MiB once the largest block won: 32 MiB read for two 0.49 MiB slices, the pool filled at 0.07 GB/s of 3.03)
static inline size_t rr_hole_bytes(size_t b_small, double r_small, double r_max, size_t cap) {
    if (!(r_small > 0.0) || !(r_max > r_small)) { return 0; }
    const double h = (double) b_small * (r_max / r_small - 1.0);
    return h >= (double) cap ? cap : (size_t) h;
}

struct rr_cand { int tensor; long long e; bool free; };
// gap_bytes: the run reads through a hole of elements not queued (already in RAM, or claimed) of at most this many bytes; their bytes count against cap. 0: a hole ends the run.
static inline std::vector<size_t> rr_pick_next(int tensor, long long e, const rr_cand * q, size_t n, size_t window, size_t esz, size_t first_bytes, size_t cap, size_t gap_bytes = 0) {
    std::vector<size_t> r;
    long long nxt = e + 1;
    size_t bytes = first_bytes;
    const long long skip = esz > 0 ? (long long) (gap_bytes / esz) : 0;
    for (size_t i = 0; i < n && i < window && bytes + esz <= cap; ++i) {
        if (q[i].tensor != tensor || !q[i].free) { continue; }
        const long long d = q[i].e - nxt;
        if (d < 0 || d > skip) { continue; }
        const size_t add = (size_t) (d + 1) * esz;
        if (bytes + add > cap) { break; }
        r.push_back(i); nxt = q[i].e + 1; bytes += add;
    }
    return r;
}
