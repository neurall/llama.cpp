// fork: the context of a model without the expert pool grows with the requests (nothing is reserved for a length nobody asked for)
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

// the contexts to try, in order, for a request of n_need tokens (prompt + answer) that n_ctx does not hold; cap: the model's maximum or -ccap.
// Doubling first (a growing chat does not rebuild the KV at every turn), then just what the request needs. Empty: nothing to grow.
static inline std::vector<uint32_t> ctx_grow_steps_fork(uint32_t n_ctx, uint64_t n_need, uint32_t cap) {
    std::vector<uint32_t> out;
    if (n_need <= n_ctx || cap <= n_ctx) { return out; }
    for (const uint64_t want : { std::max<uint64_t>(n_need, 2 * (uint64_t) n_ctx), n_need }) {
        const uint32_t n = (uint32_t) std::min<uint64_t>((want + 255) / 256 * 256, cap);
        if (n > n_ctx && (out.empty() || out.back() != n)) { out.push_back(n); }
    }
    return out;
}
