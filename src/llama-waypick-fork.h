#pragma once
// fork: the planner's high-level pick (user 2026-12-27: "a highlevel picker and strategy specific estimation is kept per strategy in its estimatorfunc"). Every strategy has an
// estimator of its own that claims a time from what this PC measured; this function only compares the claims, for text (src/llama-estimate-fork.h, estimate_dense_*) and for
// pictures and video (tools/mtmd/mtmd-split-plan.h) alike. INFINITY: no claim, the way cannot run here or a number it rests on was not measured.

#include <cmath>
#include <cstddef>
#include <vector>

// The place of the lowest claim. claims[0] is the way that asks the least of the PC: another one has to be 3 % faster, claims nearer than that are equal
static inline int way_pick(const std::vector<double> & claims) {
    int    r    = 0;
    double best = claims.empty() ? 0.0 : 0.97 * claims[0];
    for (size_t w = 1; w < claims.size(); ++w) { if (claims[w] < best) { best = claims[w]; r = (int) w; } }
    return r;
}
