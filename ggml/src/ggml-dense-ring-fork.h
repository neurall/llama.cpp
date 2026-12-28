#pragma once
// fork: the buffer for the dense weights that wait in RAM (--moe dense-prefetch): how long it is, where each weight of a pass goes in it, and when. The order of a pass is known before it
// starts, so all of that is computed then. A weight stays until the last split that reads it is done, and the bytes that are free the longest are taken first. The buffer is as long as it
// takes that the card does not wait for an upload and no longer, because its bytes push other weights off the card (user 2026-12-28: "how many to keep and when to evict what").
// Pure, no ggml types. Splits are numbered as in the scheduler; those of other cards and of the CPU count as splits without work.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

// A pass of the graph as the card's own clock saw it. The buffer is planned with the seconds that every split really took: attention, sums and the wait for another card hide an upload as a
// product does, and no formula has to know the model (user 2026-12-28: the planner asks, the estimator answers)
struct dense_clock {
    struct mark { int64_t from = 0, to = 0, end = 0; };   // us: in front of and behind the wait for the split's weight, or its upload in the card's own queue; behind the split's kernels
    int64_t start = 0;
    std::vector<mark> at;
    std::vector<char> own;      // the splits of this card
    double rows = 0.0;          // of a product, on average: the seconds of a pass of another length are in proportion
    bool done() const {
        for (size_t k = 0; k < at.size(); k++) { if (own[k] && at[k].end == 0) { return false; } }
        return start != 0;
    }
    std::vector<double> seconds(double n_rows) const {   // of each split without what it waited for its weight
        std::vector<double> s(at.size(), 0.0);
        int64_t t = start;
        for (size_t k = 0; k < at.size(); k++) {
            if (!own[k]) { continue; }
            s[k] = 1e-6 * (double) std::max<int64_t>(0, at[k].end - t - (at[k].to - at[k].from)) * n_rows / rows;
            t = at[k].end;
        }
        return s;
    }
    double off(double n_rows) const { return std::abs(std::log(n_rows / rows)); }   // how far another length is from this one
};

struct dense_ring {
    struct item  { int first, last; size_t b; };   // a weight: the first and the last split that read it, its bytes
    struct place { size_t off; int after; bool rows; };   // after: its upload may start behind this split, -1: with the pass; `first`: it is not sent ahead. rows: behind what this split gets from other cards
    std::vector<item>   it;                        // in the order of `first`, one for a split
    std::vector<double> s;                         // seconds each split computes: measured (dense_clock), else the products that read these weights
    std::vector<double> x;                         // bytes a split gets from other cards: they come over the same link. Empty: none

    bool ahead(const std::vector<place> & p, size_t i) const { return p[i].after < it[i].first; }

    // a place for every weight in `cap` bytes. n_ev: the ring's fences, weight i uses number i % n_ev. link: bytes a second, 0: not known
    std::vector<place> plan(size_t cap, int n_ev, double link = 0.0) const {
        const int n = (int) it.size();
        std::vector<double> t(s.size() + 1, 0.0);   // when a split would start if no upload held it up
        const auto rows = [&](size_t k) { return link > 0.0 && k < x.size() ? x[k] / link : 0.0; };
        for (size_t k = 0; k < s.size(); k++) { t[k + 1] = t[k] + rows(k) + s[k]; }
        double line = 0.0;   // the link is free again
        std::vector<place> p(n);
        int fence = -1;   // the weights whose fences are used again have been read
        for (int i = 0; i < n; i++) {
            if (i >= n_ev && ahead(p, i - n_ev)) { fence = std::max(fence, it[i - n_ev].last); }
            const item & x = it[i];
            p[i] = { 0, x.first, false };
            if (i + n_ev < n && x.last >= it[i + n_ev].first) { continue; }   // read again so much later that it would hold up the ring
            place best = p[i];
            for (int c = std::max(0, i - n_ev) - 1; c < i; c++) {   // it starts where the buffer or another weight in it ends
                const bool start = c < std::max(0, i - n_ev);
                if (!start && !ahead(p, c)) { continue; }
                const size_t off = start ? 0 : p[c].off + it[c].b;
                int after = fence;
                for (int j = std::max(0, i - n_ev); j < i; j++) {
                    if (ahead(p, j) && p[j].off < off + x.b && off < p[j].off + it[j].b) { after = std::max(after, it[j].last); }
                }
                if (off + x.b <= cap && (after < best.after || (after == best.after && after < x.first && off < best.off))) { best = { off, after, false }; }
            }
            if (best.after < 0 || (best.after < x.first && t[x.first] > t[best.after + 1])) { p[i] = best; }   // else its place is free only when it is needed: nothing hides its upload, the next one gets the place
            if (link <= 0.0) { continue; }
            // a card's uploads run one after the other: a weight that starts just before the rows of another card are ready holds them up, and with them both cards. It goes behind them unless its own
            // reader would wait longer for it (FLUX.2 on two RTX 3090, 2026-12-28: 3 ms in every layer, a quarter of the step)
            for (int k = p[i].after + 1; k < x.first && ahead(p, i); k++) {
                if (rows(k) <= 0.0) { continue; }
                const double held = std::max(line, t[p[i].after + (p[i].rows ? 0 : 1)]) + x.b / link - t[k];
                const double late = std::max(line, t[k] + rows(k)) + x.b / link - t[x.first] - rows(x.first);
                if (held <= 0.0 || late >= held) { break; }
                p[i].after = k;
                p[i].rows  = true;
            }
            line = std::max(line, t[p[i].after + (ahead(p, i) && !p[i].rows ? 1 : 0)] + (p[i].rows ? rows(p[i].after) : 0.0)) + x.b / link;
        }
        return p;
    }

    // seconds a pass waits for uploads with this plan, `link` bytes a second; not counted: the time the rows of other cards take on a free link
    double wait(const std::vector<place> & p, double link) const {
        std::vector<double> done(s.size() + 1, 0.0), come(s.size(), 0.0), up(it.size(), 0.0);   // done[k + 1]: split k is computed; come: its rows are there; up: a weight has arrived
        double line = 0.0, w = 0.0;   // line: the link is free again
        size_t i = 0, q = 0;
        for (size_t k = 0; k < s.size(); k++) {
            for (; q < it.size() && (!ahead(p, q) || p[q].after < (int) k); q++) {
                if (ahead(p, q)) { line = up[q] = std::max(line, p[q].rows ? come[p[q].after] : done[p[q].after + 1]) + it[q].b / link; }
            }
            const double rows = k < x.size() ? x[k] / link : 0.0;
            double at = done[k];
            if (rows > 0.0) { at = line = std::max(line, at) + rows; }
            come[k] = at;
            if (i < it.size() && it[i].first == (int) k) {
                if (!ahead(p, i)) { line = std::max(line, at) + it[i].b / link; }
                at = std::max(at, ahead(p, i) ? up[i] : at + it[i].b / link);
                i++;
            }
            w += at - done[k] - rows;
            done[k + 1] = at + s[k];
        }
        return w;
    }

    // the most bytes of the weights that are read at one time and the k behind them
    size_t need(int k) const {
        size_t most = 0;
        std::vector<item> open;   // still read
        for (size_t i = 0; i < it.size(); i++) {
            open.erase(std::remove_if(open.begin(), open.end(), [&](const item & x) { return x.last < it[i].first; }), open.end());
            open.push_back(it[i]);
            size_t b = 0;
            for (const item & x : open) { b += x.b; }
            for (size_t j = i + 1; j < it.size() && j <= i + k; j++) { b += it[j].b; }
            most = std::max(most, b);
        }
        return most;
    }

    // bytes of the buffer, at most `room`: the fewest that make the pass as fast as more would, 0 when it costs more than it hides. link 0: the speeds are not known yet, then as far ahead as
    // there are fences: this pass is timed and should not wait. hand: k is given
    size_t size(size_t room, double link, int n_ev, int hand = 0) const {
        double send = 0.0, work = 0.0;
        for (const item & x : it) { send += (double) x.b; }
        for (double v : s) { work += v; }
        if (it.empty()) { return 0; }
        if (hand > 0 || link <= 0.0) {
            const size_t c = std::min(room, need(hand > 0 ? hand : n_ev - 1));
            return (double) c < send ? c : 0;
        }
        const double all = send / link, push = std::max(0.0, 1.0 / link - work / send);   // push: a byte of the buffer is a byte of weights more to send, seconds beyond what its product hides
        const double tol = 1e-3 * (all + work), floor = std::max(0.0, all - work);        // tol: a thousandth of the pass is not measurable
        double best = all;
        size_t cap = 0;
        for (int k = 1; k < n_ev; k++) {
            const size_t c = std::min(room, need(k));
            if ((double) c >= send) { break; }   // these weights could stay on the card
            const double w = wait(plan(c, n_ev, link), link);
            if (w + c * push < best - tol) { best = w + c * push; cap = c; }
            if (c == room || w <= floor + tol) { break; }
        }
        return cap;
    }
};
