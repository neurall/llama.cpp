// fork: a stored prompt as parts by token position. Prompts with the same start hold the same parts, so a system prompt many users share is in RAM once.
// What goes first when RAM is needed (user 2026-12-29: "lowest temp with system prompt surviving longest so token pos is temp"): the part whose last use is
// oldest, at equal age the one at the later position, and always from a prompt's end, so what stays is a start that can be used.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

template <typename DATA>
struct server_part_fork {
    int32_t n0 = 0, n1 = 0;   // the tokens [n0, n1) it holds
    DATA    main, drft;
    int64_t t_used = 0;
    bool    dft_cells = true;   // the draft had read these tokens too
    bool    dft_ctx   = false;  // stored beside a draft context (one that uses the main model's cells stores no bytes: drft is empty)

    size_t size() const { return main.size() + drft.size(); }
};

template <typename DATA>
using server_parts_fork = std::vector<std::shared_ptr<server_part_fork<DATA>>>;

// the parts of `from` that lie whole inside the first lcp tokens: a prompt with that common start holds them too
template <typename DATA>
server_parts_fork<DATA> server_parts_shared_fork(const server_parts_fork<DATA> & from, int32_t lcp) {
    server_parts_fork<DATA> res;
    for (const auto & p : from) {
        if (p->n1 > lcp) { break; }
        res.push_back(p);
    }
    return res;
}

// where [n0, n1) is cut: pieces of n_min tokens (a shorter common start is not worth sharing), further on of a quarter of their position: starts are what prompts
// share, and a common start of any length loses at most a fifth to a piece that is not all common. 12k tokens: 15 pieces, 1M: 36
inline std::vector<std::pair<int32_t, int32_t>> server_parts_cut_fork(int32_t n0, int32_t n1, int32_t n_min) {
    std::vector<std::pair<int32_t, int32_t>> res;
    while (n0 < n1) {
        const int32_t b = std::min(n1, n0 + std::max(n_min, n0 / 4));
        res.emplace_back(n0, b);
        n0 = b;
    }
    return res;
}

// a use of the first n tokens
template <typename DATA>
void server_parts_touch_fork(server_parts_fork<DATA> & parts, int32_t n, int64_t t) {
    for (auto & p : parts) {
        if (p->n0 < n) { p->t_used = t; }
    }
}

// the end of prompt a (last use, position) goes before the end of prompt b
inline bool server_part_colder_fork(int64_t ta, int32_t n1a, int64_t tb, int32_t n1b) {
    return ta != tb ? ta < tb : n1a > n1b;
}
