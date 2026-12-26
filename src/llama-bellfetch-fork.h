// fork: does a bell layer's fetch of its missed experts make copies (file reads into the bell's arena or vectors)?
//
// Copies need a cap on their bytes (the commit left) and are worth fetching side by side. A miss read in place needs neither: its pointer is the RAM
// pool's block or the tensor's own host bytes. in_place(k, slice) says so for miss k's slice (0 up, 1 gate, 2 down).
// Pure: tests/test-bellfetch-fork.cpp.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

template <typename F>
static inline bool bell_fetch_copies(int n_miss, F && in_place) {
    for (int k = 0; k < n_miss; ++k) {
        for (int sl = 0; sl < 3; ++sl) {
            if (!in_place(k, sl)) { return true; }
        }
    }
    return false;
}

// A layer's missed experts while the drive still reads some of them: the ones in RAM are computed at once, the others in the order they land. Kimi K3.1 12k, 2026-12-26: a layer
// waited 2.4 ms for its 1.4 experts from the drive and only then computed its 11.7 experts in 0.9 ms; 217 of a token's 401 ms were that wait.
// todo: the picks to compute, miss[i]: pick i's expert (two tokens' picks may share one). next(ids, n) waits until one of the n experts is no longer being read, moves the landed ones
// to the front of ids and returns their number (at least 1). run(picks): computes these picks, each pick's row is its own, so the order changes no result. Returns the rounds.
template <typename Next, typename Run>
static inline int bell_serve_landing(const std::vector<int> & todo, const int32_t * miss, Next && next, Run && run) {
    std::vector<int32_t> out;
    for (int i : todo) { if (std::find(out.begin(), out.end(), miss[i]) == out.end()) { out.push_back(miss[i]); } }
    int rounds = 0;
    while (!out.empty()) {
        const int m = std::max(1, next(out.data(), (int) out.size()));
        std::vector<int> now;
        for (int i : todo) { if (std::find(out.begin(), out.begin() + m, miss[i]) != out.begin() + m) { now.push_back(i); } }
        run(now);
        out.erase(out.begin(), out.begin() + m);
        ++rounds;
    }
    return rounds;
}
