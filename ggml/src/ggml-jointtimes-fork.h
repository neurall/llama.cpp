// fork: the cards of the joint device in one graph run (ggml-backend-meta.cpp). The run is cut in steps at every merge of the cards' partial results; a stamp in
// stream order says when a card had its piece of a step ready and when its merge behind that step was done. From them, per card: the time it computed, the time
// it stood ready while another card still computed (what unequal parts cost: the planner moves the parts until no card waits) and the time of the merges.
// Pure functions, no GPU (tests/test-jointtimes-fork.cpp).
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

struct joint_card_us { double compute = 0.0, wait = 0.0, merge = 0.0; };

// ready[j * n_step + i]: card j's piece of step i done (us, one clock); merged[j * n_step + i]: its merge behind step i done (the last step has none: not read).
// t0: the run was issued. Empty: a stamp is missing (0: the card's stream never got there, or the backend has no stamp)
static inline std::vector<joint_card_us> joint_card_times(const int64_t * ready, const int64_t * merged, size_t n_card, size_t n_step, int64_t t0) {
    std::vector<joint_card_us> out(n_card);
    for (size_t j = 0; j < n_card; ++j) {
        for (size_t i = 0; i < n_step; ++i) { if (ready[j * n_step + i] <= 0 || (i + 1 < n_step && merged[j * n_step + i] <= 0)) { return {}; } }
    }
    for (size_t i = 0; i < n_step; ++i) {
        int64_t all = 0;   // the step's last card is ready: the merge can start
        for (size_t j = 0; j < n_card; ++j) { all = std::max(all, ready[j * n_step + i]); }
        for (size_t j = 0; j < n_card; ++j) {
            const int64_t from = i == 0 ? t0 : merged[j * n_step + i - 1], r = ready[j * n_step + i];
            out[j].compute += (double) std::max<int64_t>(0, r - from);
            out[j].wait    += (double) (all - r);
            if (i + 1 < n_step) { out[j].merge += (double) std::max<int64_t>(0, merged[j * n_step + i] - all); }
        }
    }
    return out;
}

// What the cards' times say about the parts: card j did part[j] of every matrix in compute[j], so alone it would take compute[j] / part[j] for all of it. The
// input of the share rule (dsb_matrix_shares): a card that waited gets more, the one waited for less. Empty: no times, or a card without a part
static inline std::vector<double> joint_alone_us(const std::vector<joint_card_us> & t, const std::vector<double> & part) {
    std::vector<double> alone;
    if (t.empty() || t.size() != part.size()) { return alone; }
    for (size_t j = 0; j < t.size(); ++j) {
        if (!(part[j] > 0.0) || !(t[j].compute > 0.0)) { return {}; }
        alone.push_back(t[j].compute / part[j]);
    }
    return alone;
}
