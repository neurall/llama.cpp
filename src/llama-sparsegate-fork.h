#pragma once
// fork: the sparse attention gate from the load-time probe and the measured overlap of a prompt's gather lists (llama-dsplit-fork.cpp dsplit_sparse_bench).
// The probe times, per context length C, the masked pass (td) and the gather (ts) over lists of lp cells on average (its queries' selections are disjoint, so
// an 8-query list covers min(C, 8 x top-k)). A prompt pass counts the cells its real lists hold (the CUDA backend sums the compaction's counts); the overlap
// is that mean over the selection size. The gather at C then reads min(C, overlap x selection) cells a list: its time scales by that against the probe's lp.
#include <algorithm>
#include <cstdint>

// the overlap of the lists: mean cells a list (cells / lists) over the selection size; 0 with nothing counted
static inline double llama_sparse_overlap_fork(uint64_t cells, uint64_t lists, int64_t n_sel) {
    return lists == 0 || n_sel <= 0 ? 0.0 : (double) cells / (double) lists / (double) n_sel;
}

// the gather's time at C with lists of the measured overlap: the probe's time scaled by the cells a list reads (overlap 0: the probe's own lists)
static inline double llama_sparse_gather_us_fork(double ts, double lp, int64_t C, double overlap, int64_t n_sel) {
    if (overlap <= 0.0 || lp <= 0.0) { return ts; }
    return ts * std::min((double) C, overlap * (double) n_sel) / lp;
}

// the gate: the context length from which the gather beats the masked pass, interpolated between the two lengths around the change (0: it never won
// over the measured lengths). C, td, ts, lp: n lengths of the probe, ascending
static inline int32_t llama_sparse_gate_pick_fork(const int64_t * C, const double * td, const double * ts, const double * lp, int n, double overlap, int64_t n_sel) {
    for (int k = 0; k < n; ++k) {
        const double sk = llama_sparse_gather_us_fork(ts[k], lp[k], C[k], overlap, n_sel);
        if (sk >= td[k]) { continue; }
        if (k == 0) { return (int32_t) C[0]; }
        const double s0 = llama_sparse_gather_us_fork(ts[k - 1], lp[k - 1], C[k - 1], overlap, n_sel);
        const double a = td[k - 1] - s0, b = td[k] - sk;   // a <= 0 < b
        return (int32_t) ((double) C[k - 1] + (double) (C[k] - C[k - 1]) * (-a) / std::max(1e-9, b - a));
    }
    return 0;
}
