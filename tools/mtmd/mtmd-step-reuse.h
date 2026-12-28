#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

// !!! Internal header, to be used by mtmd only !!!

// The steps of a picture, video or sound model often ask nearly the same of the middle of the network. What it added in the last step that computed it is
// taken again while the change it would have made is small. That changes the result a little: --moe stepreuse=N allows an error of N percent of what the middle adds,
// 10 without it (user 2026-12-28: on by default), 0: every step computes everything.
// The error is estimated, not fixed: how much the added part moved for a move of the middle's input is known from the last two steps that computed both
struct mtmd_step_reuse {
    std::vector<float> seen, behind; // what went into the middle and what came out of it, of the last step that computed it
    bool   adds   = true;            // the middle adds to its input; false: its output is something else (a sound model's velocity)
    double follow = -1.0;            // relative change of what the middle gives for a relative change of its input, -1: not known yet
    int    n_steps = 0, n_reused = 0;

    // the size of now(i) - before(i) as a part of the size of now(i). One block of eight: every value of a picture's rows (17 MB) took as long as a layer
    template <typename F, typename G>
    static double change(size_t n, F && before, G && now) {
        static constexpr size_t block = 4096;
        double d = 0.0, s = 0.0;
        for (size_t from = 0; from < n; from += 8 * block) {
            for (size_t i = from; i < std::min(n, from + block); i++) {
                const double b = now(i), e = b - before(i);
                d += e * e;
                s += b * b;
            }
        }
        return s > 0.0 ? std::sqrt(d / s) : d > 0.0 ? INFINITY : 0.0;
    }

    // of what the middle gives, when it is taken for this input; infinite: not known
    double error(const std::vector<float> & input) const {
        return follow < 0.0 || input.size() != seen.size() ? INFINITY :
               follow * change(input.size(), [&](size_t i) { return seen[i]; }, [&](size_t i) { return input[i]; });
    }

    // the output of the middle for this input, without computing it
    void take(const std::vector<float> & input, std::vector<float> & out) {
        out.resize(behind.size());
        for (size_t i = 0; i < out.size(); i++) {
            out[i] = adds ? input[i] + (behind[i] - seen[i]) : behind[i];
        }
        n_reused++;
    }

    // the middle was computed; input and out get buffers of the same size to write the next ones into
    void computed(std::vector<float> & input, std::vector<float> & out) {
        const bool   same = !seen.empty() && input.size() == seen.size() && out.size() == behind.size();
        const double move = same ? change(input.size(), [&](size_t i) { return seen[i]; }, [&](size_t i) { return input[i]; }) : 0.0;
        follow = move > 0.0 ? change(out.size(), [&](size_t i) { return adds ? behind[i] - seen[i] : behind[i]; }, [&](size_t i) { return adds ? out[i] - input[i] : out[i]; }) / move : -1.0;
        seen.swap(input);
        behind.swap(out);
    }
};

// when the middle layers of a network may be left out: from the changes that the card measures against the last step that computed them, as parts of the new values
struct mtmd_middle_gauge {
    double follow   = -1.0; // change of what they add for a change of their input, -1: not known yet
    double per_step = 0.0;  // change of their input from one step to the next
    int    since    = 0;    // steps since they were computed, 0: never
    int    n_steps  = 0, n_taken = 0;

    bool   known() const { return since > 0; }
    double error(double change_in) const { return follow < 0.0 ? INFINITY : follow * change_in; }
    double expected() const { return error(per_step * since); } // of the next step

    void taken() {
        n_steps++;
        n_taken++;
        since++;
    }
    void computed(double change_in, double change_added) {
        if (since > 0 && change_in > 0.0) {
            follow   = change_added / change_in;
            per_step = change_in / since;
        }
        n_steps++;
        since = 1;
    }
};

double mtmd_step_reuse_allowed(int n_steps); // --moe stepreuse as a fraction, 0: off, always for fewer than 10 steps
