// fork: which slices of one expert tensor form ONE file read (cstream's O_DIRECT reads of experts the RAM pool refused). Pure: no file, no GPU.
// Experts e, e+1, ... lie nb[2] apart, so the slices a pass needs (ascending file offsets) mostly touch: one big read at the drive's probed shape
// (ggml-read-fork.h: sr_blk x sr_qd in flight) instead of one small synchronous read per slice (W10 4060, 0.7 MiB slices: 0.6 GB/s against 2.0 GB/s for 4 MiB x 8).
#pragma once
#include <cstddef>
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
