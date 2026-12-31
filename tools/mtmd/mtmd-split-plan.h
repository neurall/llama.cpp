#pragma once

#include <numeric>

#include "../../src/llama-jobplan-fork.h"

// !!! Internal header, to be used by mtmd only !!!

// the estimators of a picture or video model for the planner (src/llama-jobplan-fork.h), as far as they are pure numbers: what each way to share a step or the decoder costs a GPU, and
// where its pieces can be cut. seconds: of each GPU for all pieces, 0: it takes no part

// Seconds of a network of `all` layers from one of a single layer and one of two: the layers are alike, so these tell what one costs and what the rest does. run(n): the seconds of each
// GPU for n layers, 0: not known, empty: it did not run. The first run of a length loads kernels and finds the graph's places. Short ones are repeated until the GPUs have worked for
// 0.2 s: then their clocks are up
static inline std::vector<double> mtmd_time_by_length(int all, const std::function<std::vector<double>(int n)> & run) {
    std::vector<double> took[2];
    for (int k = 0; k < std::min(2, all); k++) {
        double spent = 0.0;
        for (int i = 0; i < 2 || spent < 0.2; i++) {
            const auto t = run(k + 1);
            if (t.empty() || *std::max_element(t.begin(), t.end()) <= 0.0) {
                return t;
            }
            if (i == 0) {
                continue;
            }
            took[k].resize(t.size(), INFINITY);
            for (size_t j = 0; j < t.size(); j++) {
                took[k][j] = std::min(took[k][j], t[j]);
            }
            spent += *std::max_element(t.begin(), t.end());
        }
    }
    if (all < 2) {
        return took[0];
    }
    for (size_t j = 0; j < took[1].size(); j++) {
        took[1][j] += (took[1][j] - took[0][j]) * (all - 2);
    }
    return took[1];
}

// the first GPU does all of it
static inline std::vector<dsb_card> mtmd_costs_one(const std::vector<double> & seconds) {
    std::vector<dsb_card> res(seconds.size());
    res[0].a = seconds[0];
    return res;
}

// each GPU computes a part of the matrices that can be cut (`cut` of the bytes of the weights) and holds only that; the others it computes and holds whole. sums: bytes of the partial sums
// behind the cut ones in a run, each GPU sends its own and gets the others'. What has no room beside `work` bytes is sent in each pass
static inline std::vector<dsb_card> mtmd_costs_matrices(const std::vector<double> & seconds, const std::vector<gpu_now> & gpus, double weights, double cut, double sums, double work, size_t n_passes) {
    std::vector<dsb_card> res;
    for (size_t j = 0; j < seconds.size(); j++) {
        res.push_back({ seconds[j] * cut / weights, seconds[j] * (1.0 - cut / weights) + 2.0 * sums / gpus[j].link,
                        std::min(1.0, std::max(0.0, gpus[j].room - work - (weights - cut)) / cut), n_passes * cut / gpus[j].link });
    }
    return res;
}

// each GPU computes a part of the rows with all weights. keys: bytes of the keys and values of all rows, when a pass is divided each GPU needs those of the others
static inline std::vector<dsb_card> mtmd_costs_rows(const std::vector<double> & seconds, const std::vector<gpu_now> & gpus, double keys) {
    const double n = std::count_if(seconds.begin(), seconds.end(), [](double s) { return s > 0.0; });
    std::vector<dsb_card> res;
    for (size_t j = 0; j < seconds.size(); j++) {
        res.push_back({ seconds[j], keys > 0.0 ? 2.0 * keys * (n - 1.0) / n / gpus[j].link : 0.0 });
    }
    return res;
}

// The GPUs compute whole layers in turn, each with its own layers: while one computes the others get their next ones, so a GPU has the time of all layers to be sent its own.
// layers: of each GPU. rows: bytes that go from a layer to the next one, each GPU gets and gives them for each of its layers. work: beside the weights, with the places where layers land
static inline std::vector<gpu_share> mtmd_shares_layers(const std::vector<double> & seconds, const std::vector<int> & layers, double weights, double rows, double work) {
    const double all = std::accumulate(layers.begin(), layers.end(), 0.0);
    double step = 0.0;
    for (size_t j = 0; j < layers.size(); j++) {
        step += seconds[j] * layers[j] / all;
    }
    std::vector<gpu_share> res(layers.size());
    for (size_t j = 0; j < layers.size(); j++) {
        if (layers[j] == 0) {
            continue;
        }
        res[j].compute = step;
        res[j].crosses = 2.0 * rows * layers[j];
        res[j].weights = weights * layers[j] / all;
        res[j].work    = work;
    }
    return res;
}

// Both ways of two GPUs for a network whose layers are sent whole and ahead: "layers in turn", and "matrices": each GPU has a half of every layer and gives the other one `crossing` bytes a layer
static constexpr const char * MTMD_LAYERS_IN_TURN = "layers in turn", * MTMD_LAYERS_SHARED = "matrices";
static inline std::vector<job_way> mtmd_ways_of_layers(int layers, double weights, double rows, double crossing, double work) {
    job_way turn, shared;
    turn.name    = MTMD_LAYERS_IN_TURN;
    shared.name  = MTMD_LAYERS_SHARED;
    turn.costs   = shared.costs = [](const std::vector<double> & seconds) { return mtmd_costs_rows(seconds, std::vector<gpu_now>(seconds.size(), { "", 1.0, 0.0 }), 0.0); };
    turn.report  = [=](const std::vector<double> & seconds, std::vector<int> & to) {
        std::vector<int> own;
        for (size_t j = 0; j < to.size(); j++) { own.push_back((int) (layers * (j + 1) / to.size() - layers * j / to.size())); to[j] = (int) (layers * (j + 1) / to.size()); }
        return mtmd_shares_layers(seconds, own, weights, rows, work);
    };
    shared.report = [=](const std::vector<double> & seconds, std::vector<int> & to) {
        std::vector<gpu_share> res(to.size());
        if (to.size() < 2) { return std::vector<gpu_share>(); }
        for (size_t j = 0; j < to.size(); j++) {
            to[j] = j == 0 ? layers / 2 : layers;
            if (j > 1) { continue; } // shortcut: two of them, see mtmd_gen_image_runner::open_shared
            res[j].compute = seconds[j] / 2;
            res[j].crosses = 2.0 * crossing * layers;
            res[j].weights = weights / 2;
            res[j].work    = work / 2;
        }
        return res;
    };
    return { turn, shared };
}

// GPUs that take part beside GPU j on both sides of it: 0, 1 or 2
static inline int mtmd_neighbours(const std::vector<bool> & takes, size_t j) {
    return (int) (std::find(takes.begin(), takes.begin() + j, true) != takes.begin() + j) + (int) (std::find(takes.begin() + j + 1, takes.end(), true) != takes.end());
}

// each GPU decodes a part of every frame. beyond: cells that it also computes at each border to another GPU
static inline std::vector<dsb_card> mtmd_costs_cells(const std::vector<double> & seconds, int cells, double beyond) {
    std::vector<bool> takes;
    for (double s : seconds) {
        takes.push_back(s > 0.0);
    }
    std::vector<dsb_card> res;
    for (size_t j = 0; j < seconds.size(); j++) {
        res.push_back({ seconds[j], seconds[j] * beyond * mtmd_neighbours(takes, j) / cells });
    }
    return res;
}

// takes the borders between the GPUs to where the rows can be cut. passes: rows of each pass of a step and how many of them lie before the picture to make, those stay together.
// at_passes: only between two passes
static inline void mtmd_cut_rows(std::vector<int> & to, const std::vector<std::pair<int, int>> & passes, bool at_passes) {
    const int n = to.back();
    for (int & t : to) {
        int base = 0, best = n;
        for (const auto & p : passes) {
            if (at_passes) {
                best = std::abs(base - t) < std::abs(best - t) ? base : best;
            } else if (t > base && t < base + p.second) {
                t = t - base < base + p.second - t ? base : base + p.second;
            }
            base += p.first;
        }
        t = at_passes ? best : t;
    }
}

// rows of keys and values that go to another GPU in each layer
static inline int mtmd_rows_sent(const std::vector<int> & to, const std::vector<std::pair<int, int>> & passes) {
    int res = 0, base = 0;
    for (const auto & p : passes) {
        int n_gpus = 0;
        for (size_t j = 0; j < to.size(); j++) {
            n_gpus += std::min(to[j], base + p.first) > std::max(j == 0 ? 0 : to[j - 1], base);
        }
        res += n_gpus > 1 ? p.first * (n_gpus - 1) / n_gpus : 0; // what each of them misses
        base += p.first;
    }
    return res;
}

// photos of so many tokens, each one whole on one GPU, which gets the weights (bytes) for each of its photos
static inline job_way mtmd_way_photos(const std::vector<int> & tokens, double weights) {
    std::vector<std::pair<int, int>> items;
    for (int n : tokens) {
        items.push_back({ n, 0 });
    }
    job_way w;
    w.name   = tokens.size() > 1 ? "whole photos on each GPU" : "one GPU";
    w.costs  = [](const std::vector<double> & seconds) { return mtmd_costs_rows(seconds, {}, 0.0); };
    w.report = [items, weights](const std::vector<double> & seconds, std::vector<int> & to) {
        mtmd_cut_rows(to, items, /* at_passes */ true);
        std::vector<gpu_share> res(to.size());
        for (size_t j = 0; j < to.size(); j++) {
            const int from = j == 0 ? 0 : to[j - 1];
            res[j].compute = seconds[j] * (to[j] - from) / to.back();
            res[j].weights = weights;
            res[j].sends   = 0;
            for (int i = 0, at = 0; i < (int) items.size(); at += items[i++].first) {
                res[j].sends += at >= from && at < to[j];
            }
        }
        return res;
    };
    return w;
}
