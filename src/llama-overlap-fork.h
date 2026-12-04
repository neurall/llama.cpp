#pragma once
// Overlap hot set (fork, user 2026-12-03): per layer the experts hot in BOTH the prompt and decode. p = prompt uses (phot.<layer>), d = decode uses
// (dhot.<layer>), each as a share of its layer's sum. An expert is in the set when it is in the top k of both by share and the smaller share is at least
// `ratio` of the larger one; ordered by the smaller share (most useful to both first), at most `cap` of them. These stay through the prompt (the RAM pool
// evicts them last), so decode starts with them in place instead of reading them back from the SSD in its first hundred tokens.
#include <algorithm>
#include <cstdint>
#include <vector>

static inline std::vector<int32_t> ovl_pick(const uint64_t * p, const uint64_t * d, int32_t n, int32_t k, int32_t cap, double ratio = 0.5) {
    std::vector<int32_t> out;
    if (n <= 0 || k <= 0 || cap <= 0) { return out; }
    double sp = 0.0, sd = 0.0;
    for (int32_t e = 0; e < n; ++e) { sp += (double) p[e]; sd += (double) d[e]; }
    if (sp <= 0.0 || sd <= 0.0) { return out; }   // no prompt or no decode counts: no set
    k = std::min(k, n);
    const auto kth = [&](const uint64_t * v) {   // the k-th largest count: an expert at or above it is in the top k (ties all in)
        std::vector<uint64_t> c(v, v + n);
        std::nth_element(c.begin(), c.begin() + (k - 1), c.end(), std::greater<uint64_t>());
        return c[(size_t) (k - 1)];
    };
    const uint64_t tp = kth(p), td = kth(d);
    std::vector<std::pair<double, int32_t>> cand;
    for (int32_t e = 0; e < n; ++e) {
        if (p[e] == 0 || d[e] == 0 || p[e] < tp || d[e] < td) { continue; }
        const double a = (double) p[e] / sp, b = (double) d[e] / sd, lo = std::min(a, b), hi = std::max(a, b);
        if (lo >= ratio * hi) { cand.push_back({ lo, e }); }
    }
    std::sort(cand.begin(), cand.end(), [](const auto & x, const auto & y) { return x.first != y.first ? x.first > y.first : x.second < y.second; });
    for (size_t i = 0; i < cand.size() && (int32_t) i < cap; ++i) { out.push_back(cand[i].second); }
    return out;
}
