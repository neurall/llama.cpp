#pragma once
// fork: the sparse attention gate from the load-time probe and the measured overlap of a prompt's gather lists (llama-dsplit-fork.cpp dsplit_sparse_bench).
// The probe times, per context length C, the masked pass (td) and the gather (ts) over lists of lp cells on average (its queries'
// selections are scattered, llama_sparse_probe_cell_fork). A prompt pass counts the cells its real lists hold (the CUDA backend sums the compaction's counts); the overlap
// is that mean over the selection size. The gather at C then reads min(C, overlap x selection) cells a list: its time scales by that against the probe's lp.
#include <algorithm>
#include <cstdint>

// the probe's selections: cell j of query r's n_sel cells among C, one from each of equal stretches of the context, in runs of `run` neighbours (a model that
// picks pools of cells). Real selections are scattered like this, and the gather's reads with them: with each query's cells side by side GLM 5.4's gather took
// 12 us a query in the probe and 46 in a prompt (8k cells, RTX 3090), so the halves of a divided pass gathered where reading every visible cell takes 18
static inline int64_t llama_sparse_probe_cell_fork(int64_t r, int64_t j, int64_t n_sel, int64_t C, int64_t run) {
    run = std::max<int64_t>(1, run);
    const int64_t np = (n_sel + run - 1) / run, nb = C / run;   // runs picked, runs there are
    if (np >= nb) { return j % C; }
    const int64_t p = j / run, lo = p * nb / np, hi = (p + 1) * nb / np;
    uint64_t h = (uint64_t) r * 0x9E3779B97F4A7C15ull + (uint64_t) p * 0xC2B2AE3D27D4EB4Full;
    h ^= h >> 29; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 32;
    return (lo + (int64_t) (h % (uint64_t) (hi - lo))) * run + j % run;
}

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

// the share of a causal pass's K/V cells its queries see on average: the n_q queries are the last positions of n_kv cells, query i sees the cells up to it
// (the masked kernel stops at a tile's last visible cell). The probe times every query over every cell, so its masked time is this share too high:
// Qwen4-35B-A3B 16k prompt in one pass, predicted 4.1x the gather, measured 1.9x (225-231 against 117-122 ms a layer)
static inline double llama_sparse_visible_share_fork(int64_t n_kv, int64_t n_q) {
    if (n_kv <= 0 || n_q <= 1) { return 1.0; }
    const double q = (double) std::min(n_q, n_kv);
    return std::max(0.0, std::min(1.0, ((double) n_kv - 0.5 * (q - 1.0)) / (double) n_kv));
}

// one pass: does the gather beat the masked pass at n_kv cells for n_q queries? Both probe times interpolated between the two lengths around n_kv (past the
// ends: the masked time in proportion to the cells, the gather at its scaled lists), the masked one priced at the cells its queries see.
// shortcut: the gather side keeps full lists (a query before the selection's size gathers fewer cells), upgrade if a short prompt picks the masked pass wrongly
static inline bool llama_sparse_gather_wins_fork(const int64_t * C, const double * td, const double * ts, const double * lp, int n, double overlap,
                                                 int64_t n_sel, int64_t n_kv, int64_t n_q) {
    if (n <= 0 || n_kv <= 0) { return false; }
    int k = 0;
    while (k + 1 < n - 1 && n_kv > C[k + 1]) { ++k; }
    double tdi, si;
    if (n == 1 || n_kv <= C[0] || n_kv >= C[n - 1]) {
        const int e = n_kv <= C[0] ? 0 : n - 1;
        tdi = td[e] * (double) n_kv / (double) C[e];
        const bool scaled = overlap > 0.0 && lp[e] > 0.0;   // else the probe's own lists, which hold min(C, 8 x selection) cells: shorter below C[0]
        si  = llama_sparse_gather_us_fork(ts[e], lp[e], n_kv, overlap, n_sel) * (scaled ? 1.0 : (double) std::min(n_kv, C[e]) / (double) C[e]);
    } else {
        const double w  = (double) (n_kv - C[k]) / (double) (C[k + 1] - C[k]);
        const double s0 = llama_sparse_gather_us_fork(ts[k], lp[k], C[k], overlap, n_sel), s1 = llama_sparse_gather_us_fork(ts[k + 1], lp[k + 1], C[k + 1], overlap, n_sel);
        tdi = td[k] + w * (td[k + 1] - td[k]);
        si  = s0 + w * (s1 - s0);
    }
    return si < tdi * llama_sparse_visible_share_fork(n_kv, n_q);
}
