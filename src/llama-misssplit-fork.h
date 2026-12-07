#pragma once

// fork (expert cache): which of a layer's missed experts go up to the card and which the CPU computes, for a prompt call or a decode token alike.
// Pure logic (no ggml, no cache state): tests/test-misssplit-fork.cpp. The caller sorts the misses dearest-on-the-CPU first (most tokens, mapped first);
// the first k are uploaded, the rest computed on the CPU, and the k that finishes the layer first wins. Uploads and the CPU run side by side: the layer
// ends when both are done, the CPU part reading at rc bytes/us alone and at rcc while uploads share the RAM bandwidth.

#include <algorithm>
#include <vector>

struct moe_miss_split_in_fork {
    std::vector<double> cpu_eq;   // per miss, sorted: RAM-rate bytes the CPU reads to compute it (tokens routed to it x expert bytes); 1e300: the CPU cannot (only the SSD has it)
    std::vector<double> up_us;    // per miss, same order: its upload time in us (bytes / the link's or the O_DIRECT read's rate, + up_fix_us)
    double rc   = 0.0;            // CPU read rate alone, bytes/us (0: not measured)
    double rcc  = 0.0;            // CPU read rate while uploads run, bytes/us
    double bias = 1.0;            // the split's A/B multiplier on the CPU side (decode token times tune it)
    bool   decode = false;        // a decode token: an expert serves one token, its upload reads the same RAM bytes the CPU would and then crosses the link,
                                  // so it is never the cheaper way; only what the CPU cannot compute (cpu_eq 1e300) goes up. Qwen4 8 GB 2026-12-04: all
                                  // misses on the CPU 107.6/107.9 o/s vs the time model's split 106.1/89.4 (--moe decode-up=1: the time model in decode too)
};

// cpu_tail[k] bytes left on the CPU when the first k are uploaded; up_head[k] the first k's upload time
static inline double moe_miss_layer_us_fork(const moe_miss_split_in_fork & in, int k, const std::vector<double> & cpu_tail, const std::vector<double> & up_head) {
    const double tl = up_head[k], bc = cpu_tail[k] * in.bias;
    if (k == 0) { return in.rc > 0 ? bc / in.rc : 1e300; }
    if (bc <= tl * in.rcc) { return std::max(tl, in.rcc > 0 ? bc / in.rcc : 1e300); }   // the CPU part ends inside the uploads
    return tl + (bc - tl * in.rcc) / in.rc;                                                  // the CPU part outlasts them: its rest at the full rate
}

static inline void moe_miss_tails_fork(const moe_miss_split_in_fork & in, std::vector<double> & cpu_tail, std::vector<double> & up_head) {
    const int m = (int) in.cpu_eq.size();
    cpu_tail.assign(m + 1, 0.0); up_head.assign(m + 1, 0.0);
    for (int i = m - 1; i >= 0; --i) { cpu_tail[i] = cpu_tail[i + 1] + in.cpu_eq[i]; }
    for (int i = 0; i < m; ++i)      { up_head[i + 1] = up_head[i] + in.up_us[i]; }
}

// the k (0..m) that ends the layer first; ties keep the smaller k (an upload also evicts a cached expert: never upload for nothing)
static inline int moe_miss_split_fork(const moe_miss_split_in_fork & in) {
    const int m = (int) in.cpu_eq.size();
    if (in.rc <= 0.0) { return m; }   // the CPU's rate unmeasured: nothing is computed there
    if (in.decode) { int k = 0; while (k < m && in.cpu_eq[k] >= 1e300) { ++k; } return k; }   // sorted: the ones the CPU cannot do come first
    std::vector<double> cpu_tail, up_head;
    moe_miss_tails_fork(in, cpu_tail, up_head);
    int k0 = 0;
    for (int k = 1; k <= m; ++k) { if (moe_miss_layer_us_fork(in, k, cpu_tail, up_head) < moe_miss_layer_us_fork(in, k0, cpu_tail, up_head)) { k0 = k; } }
    return k0;
}

// a prompt call with nothing to fetch: every cached layer holds all its experts (slot >= 0 for each id). The prompt chain then has no upload to place
// between layers and must not cut the graph per layer (Qwen4 full card, 25-token call: 41 graph pieces, 207.6 ms against 111.1 for --fork off, 2026-12-04)
static inline bool moe_all_resident_fork(const std::vector<std::vector<int32_t>> & slots) {
    for (const auto & s : slots) { for (int32_t v : s) { if (v < 0) { return false; } } }
    return true;
}
// the prompt call's path when nothing is fetched: one batched graph (no chain cut) replaces the path drawn, unless that path runs layer parallel (each card
// computes its own layers' experts): it fetches nothing either, and it uses both cards. Qwen3.6 12k on two cards (2026-12-07): the override took layer
// parallel's 1574-1634 i/s down to 1180-1308 (b17509 against mtp_fold_rc1, same session)
static inline bool moe_no_fetch_override_fork(bool all_resident, bool layer_parallel) {
    return all_resident && !layer_parallel;
}
