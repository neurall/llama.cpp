#pragma once
// Uploads beside compute in a prompt pass: how long both take together, and what the card waits. Knows no attention and no link: the callers give each layer's figures.
#include <algorithm>
#include <vector>

// A prompt pass layer by layer: one upload line and one compute line. A layer's upload starts when the one before is through and one of the `entries` buffers is free
// (a buffer is free once its layer was computed), its compute when its experts arrived and the layer before is done. What the card stands idle beyond the longer of
// the two sums is `wait`: it comes out of the layers' own figures and needs no constant. A repeated layer counts once per visit, its upload too.
struct lay_us { double upload = 0.0, compute = 0.0; int cls = 0; };   // cls: the size class its experts' blocks come from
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

// The same pass with every layer cut into `parts` groups of experts, each computed when it arrived, its results added up. Uploads go expert by expert into free room;
// a part's room is free again once it was computed. experts: of one layer; room: per size class, how many experts' blocks the card can give to the stream; more_us: what one further
// part adds to a layer's compute at this pass length. -1: a part does not fit into the room.
static inline double parts_walk_us(const std::vector<lay_us> & layers, int parts, int experts, const std::vector<int> & room, double more_us, double * wait = nullptr) {
    const int most = (experts + parts - 1) / std::max(1, parts);   // the largest part
    if (parts < 1 || parts > experts) { return -1.0; }
    for (const auto & l : layers) { if (l.upload > 0.0 && ((size_t) l.cls >= room.size() || room[(size_t) l.cls] < most)) { return -1.0; } }
    std::vector<std::vector<double>> ends;   // per class: when each block of its room is free again, used in turn
    for (const int n : room) { ends.emplace_back((size_t) std::max(0, n), 0.0); }
    std::vector<size_t> nexts(room.size(), 0);
    double up = 0.0, at = 0.0, comp = 0.0;
    for (const auto & l : layers) {
        if (l.upload <= 0.0) { at += l.compute; comp += l.compute; continue; }
        auto & end = ends[(size_t) l.cls]; auto & next = nexts[(size_t) l.cls];
        for (int k = 0, e = 0; k < parts; ++k) {
            const int n = (experts - e) / (parts - k);   // the rest shared out evenly
            for (int i = 0; i < n; ++i) { up = std::max(up, end[(next + (size_t) i) % end.size()]) + l.upload / experts; }
            const double c = l.compute / parts + (k > 0 ? more_us : 0.0);
            at = std::max(at, up) + c; comp += c;
            for (int i = 0; i < n; ++i) { end[(next + (size_t) i) % end.size()] = at; }
            next = (next + (size_t) n) % end.size(); e += n;
        }
    }
    if (wait) { *wait = at - comp; }
    return at;
}
// How many parts: every count is calculated, none is preferred. total_us(N): the whole prompt with N parts, < 0 where N does not fit. The search ends where a part is
// one expert, or once the count can only cost: `stop(N)` says that nothing waits any more and no pass gets longer beyond it. 0: no count fits.
template <class T, class S> static inline int parts_pick(int experts, const T & total_us, const S & stop, double * best_us = nullptr) {
    int best = 0;
    double t = 0.0;
    for (int n = 1; n <= experts; ++n) {
        const double x = total_us(n);
        if (x >= 0.0 && (best == 0 || x < t)) { best = n; t = x; }
        if (x >= 0.0 && stop(n)) { break; }
    }
    if (best_us) { *best_us = t; }
    return best;
}
