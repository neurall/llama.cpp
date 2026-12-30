// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 The llama.cpp-fork authors. Licensed under the Apache License, Version 2.0, see fork/LICENSE.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

// The experts a layer will most likely need, from its router run on the layer before's activation: logits holds n_tokens rows of `stride` floats, the layer's n_exp first.
// Each token votes for its n_used best: every expert with a vote, the most votes first (equal votes: the lower number). Fewer than `enough` (what the free link time carries):
// each token votes for twice as many, the new ones behind those already listed.
// shortcut: at most twice the router's own number, until the hit rate of further guesses is measured in prompt passes
static inline std::vector<int32_t> predlist_by_votes(const float * logits, int64_t n_tokens, int64_t stride, int64_t n_exp, int64_t n_used, int64_t enough) {
    std::vector<int32_t> top((size_t) n_exp), out;
    std::vector<char> listed((size_t) n_exp, 0);
    enough = std::min(enough, n_exp);
    for (int over = 1; over <= 2 && n_used > 0 && n_tokens > 0 && (int64_t) out.size() < enough; ++over) {
        const int64_t k = std::min(over * n_used, n_exp);
        std::vector<int32_t> votes((size_t) n_exp, 0);
        for (int64_t t = 0; t < n_tokens; ++t) {
            const float * x = logits + t * stride;
            for (int64_t e = 0; e < n_exp; ++e) { top[(size_t) e] = (int32_t) e; }
            std::nth_element(top.begin(), top.begin() + (k - 1), top.end(), [x](int32_t a, int32_t b) { return x[a] > x[b] || (x[a] == x[b] && a < b); });
            for (int64_t i = 0; i < k; ++i) { votes[(size_t) top[(size_t) i]]++; }
        }
        const auto from = (std::ptrdiff_t) out.size();
        for (int64_t e = 0; e < n_exp; ++e) { if (votes[(size_t) e] > 0 && !listed[(size_t) e]) { listed[(size_t) e] = 1; out.push_back((int32_t) e); } }
        std::stable_sort(out.begin() + from, out.end(), [&](int32_t a, int32_t b) { return votes[(size_t) a] > votes[(size_t) b]; });
    }
    return out;
}
