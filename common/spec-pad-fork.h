#pragma once
// fork: several users draft in one round. A model with a recurrent state (and a KV with a part per user) runs in one pass only users with the same number of rows: 5 rows beside
// 3 are two passes, one after the other. Qwen3.6 35B, two users with its draft, 2026-12-29: 241 of the answer's rounds took two passes, 173 tokens a second against 242 without
// the draft. A shorter draft is filled up where its extra rows cost less than another pass. The rows filled in are checked like any draft: the answer stays the same.
// len[i]: rows of user i in the round, in the order of the batch; cap[i]: rows it may be filled up to (its own len: none). A pass costs pass_us and row_us for each of its rows.
// Neighbours of equal length share a pass (llama_batch_allocr::split_equal). Returns the lengths that take the least time
#include <algorithm>
#include <limits>
#include <vector>

static inline std::vector<int> spec_pad_fork(const std::vector<int> & len, const std::vector<int> & cap, double pass_us, double row_us) {
    const size_t n = len.size();
    std::vector<double> best(n + 1, std::numeric_limits<double>::infinity());
    std::vector<size_t> from(n + 1, 0);
    best[0] = 0.0;
    for (size_t i = 1; i <= n; ++i) {
        int most = 0, room = std::numeric_limits<int>::max();
        for (size_t k = i; k-- > 0; ) {   // users k .. i - 1 in one pass
            most = std::max(most, len[k]);
            room = std::min(room, std::max(cap[k], len[k]));
            if (most > room) { break; }
            const double t = best[k] + pass_us + row_us * (double) most * (double) (i - k);
            if (t < best[i]) { best[i] = t; from[i] = k; }
        }
    }
    std::vector<int> out = len;
    for (size_t i = n; i > 0; i = from[i]) {
        const int most = *std::max_element(len.begin() + from[i], len.begin() + i);
        std::fill(out.begin() + from[i], out.begin() + i, most);
    }
    return out;
}
