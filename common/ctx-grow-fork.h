// fork: the context of a model without the expert pool grows with the requests (nothing is reserved for a length nobody asked for)
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

// the answer room of a request that sets no limit (user 2026-12-23: prompt + 4k, capped at what fits)
static constexpr int64_t CTX_GROW_ANSWER_FORK = 4096;
// an answer this close to the end of the context makes it grow: more than one round adds (a draft proposes up to 64 tokens)
static constexpr int32_t CTX_GROW_NEAR_FORK = 256;

// the contexts to try, in order, for a request of n_need tokens (prompt + answer) that n_ctx does not hold; cap: the model's maximum or -ccap.
// Doubling first (a growing chat does not rebuild the KV at every turn), then just what the request needs, then n_least (prompt + a short answer).
// Empty: nothing to grow.
static inline std::vector<uint32_t> ctx_grow_steps_fork(uint32_t n_ctx, uint64_t n_need, uint32_t cap, uint64_t n_least = 0) {
    std::vector<uint32_t> out;
    if (n_need <= n_ctx || cap <= n_ctx) { return out; }
    for (const uint64_t want : { std::max<uint64_t>(n_need, 2 * (uint64_t) n_ctx), n_need, n_least > 0 ? std::min(n_least, n_need) : n_need }) {
        const uint32_t n = (uint32_t) std::min<uint64_t>((want + 255) / 256 * 256, cap);
        if (n > n_ctx && (out.empty() || out.back() != n)) { out.push_back(n); }
    }
    return out;
}
