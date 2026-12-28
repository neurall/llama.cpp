#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

// !!! Internal header, to be used by mtmd only !!!

// The steps of a picture, video or sound model often ask nearly the same of the middle of the network. What it added in the last step that computed it is
// taken again while the change it would have made is small. That changes the result a little: --moe stepreuse=N allows an error of N percent of what the middle adds,
// without it every step computes everything.
// The error is estimated, not fixed: how much the added part moved for a move of the middle's input is known from the last two steps that computed both
struct mtmd_step_reuse {
    std::vector<float> seen, added; // the input of the middle and what it added, of the last step that computed it
    double follow = -1.0;           // relative change of `added` for a relative change of `seen`, -1: not known yet
    int    n_steps = 0, n_reused = 0;

    // the size of b - a as a part of the size of b
    static double change(const std::vector<float> & a, const std::vector<float> & b) {
        double d = 0.0, s = 0.0;
        for (size_t i = 0; i < b.size(); i++) {
            const double e = (double) b[i] - a[i];
            d += e * e;
            s += (double) b[i] * b[i];
        }
        return s > 0.0 ? std::sqrt(d / s) : d > 0.0 ? INFINITY : 0.0;
    }

    // of `added` when it is taken for this input, infinite: not known
    double error(const std::vector<float> & input) const {
        return follow < 0.0 || input.size() != seen.size() ? INFINITY : follow * change(seen, input);
    }

    // the middle was computed: added_now for this input
    void computed(std::vector<float> input, std::vector<float> added_now) {
        const bool   same = !seen.empty() && input.size() == seen.size() && added_now.size() == added.size();
        const double move = same ? change(seen, input) : 0.0;
        follow = move > 0.0 ? change(added, added_now) / move : -1.0;
        seen   = std::move(input);
        added  = std::move(added_now);
    }
};

double mtmd_step_reuse_allowed(); // --moe stepreuse as a fraction, 0: off
