#pragma once
// Uploads beside compute in a prompt pass: how long both take together, and what the card waits. Knows no attention and no link: the callers give each layer's figures.
#include <algorithm>
#include <vector>

// A prompt pass layer by layer: one upload line and one compute line. A layer's upload starts when the one before is through and one of the `entries` buffers is free
// (a buffer is free once its layer was computed), its compute when its experts arrived and the layer before is done. What the card stands idle beyond the longer of
// the two sums is `wait`: it comes out of the layers' own figures and needs no constant. A repeated layer counts once per visit, its upload too.
struct lay_us { double upload = 0.0, compute = 0.0; };
struct lay_walk { double us = 0.0, wait = 0.0; };
static inline lay_walk pass_walk(const std::vector<lay_us> & layers, int entries) {
    std::vector<double> end;   // of the layers with an upload: when their buffer is free again
    double up = 0.0, at = 0.0, sum_up = 0.0, sum_comp = 0.0;
    for (const auto & l : layers) {
        if (l.upload > 0.0) {
            const size_t i = end.size(), d = (size_t) std::max(1, entries);
            up = std::max(up, i >= d ? end[i - d] : 0.0) + l.upload;
            at = std::max(at, up);
        }
        at += l.compute; sum_up += l.upload; sum_comp += l.compute;
        if (l.upload > 0.0) { end.push_back(at); }
    }
    return { at, at - std::max(sum_up, sum_comp) };
}
