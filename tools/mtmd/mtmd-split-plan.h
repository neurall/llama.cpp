#pragma once

#include <algorithm>
#include <vector>

#include "../../src/llama-splitplan-fork.h"
#include "../../src/llama-waypick-fork.h"

// !!! Internal header, to be used by mtmd only !!!

// one card or all of them for a picture or video network, by calculated times: how long the card computes one pass is measured on the network's own graph,
// how long a copy takes on its link

struct mtmd_plan_card {
    double compute = 0.0; // seconds of one pass with the whole network on this card, measured
    double link    = 0.0; // bytes a second from RAM
    double room    = 0.0; // bytes for weights, beside the work memory
};

// when a card is done with what it computes and what it receives. ahead: the next matrix crosses the link while this one is computed (--moe dense-prefetch).
// part: of its weights that is sent; while it computes with the others nothing has to cross the link
static inline double mtmd_plan_end(double compute, double send, bool ahead, double part) {
    return ahead ? compute * (1.0 - part) + std::max(compute * part, send) : compute + send;
}

// whether it pays to time the other cards: at best n equal cards leave 1/n of a step's time and nothing to send, and that has to be more than timing them as long as
// the first one took and bringing the weights to them. sending: seconds a step of the first card alone takes longer because it has no room for all
static inline bool mtmd_plan_worth_timing(int n_steps, double step, double sending, int n_cards, double timing, double loading) {
    return n_steps * (step * (1.0 - 1.0 / n_cards) + sending) > (n_cards - 1) * timing + loading;
}

// seconds of one pass on one card: what has no room is sent in each pass
static inline double mtmd_plan_one(const mtmd_plan_card & c, double weights, bool ahead) {
    const double sent = std::max(0.0, weights - c.room);
    return mtmd_plan_end(c.compute, sent / c.link, ahead, sent / weights);
}

// the shares with which all cards end at the same time, their sum is 1: the rule of the text models. Without sending ahead they are only near that
static inline std::vector<float> mtmd_plan_shares(const std::vector<mtmd_plan_card> & cards, double weights) {
    std::vector<dsb_card> in;
    for (const auto & c : cards) {
        in.push_back({ c.compute, 0.0, std::min(1.0, c.room / weights), weights / c.link });
    }
    const std::vector<double> s = dsb_target(in, 1.0, 0.0, -1);
    return std::vector<float>(s.begin(), s.end());
}

// seconds of one pass on all cards. sent: bytes of weights each card receives in a pass, part: of its weights that is; sums: bytes of the partial results that go
// to the other cards and come from them
static inline double mtmd_plan_split(const std::vector<mtmd_plan_card> & cards, const std::vector<float> & shares, const std::vector<double> & sent,
                                     const std::vector<double> & part, double sums, bool ahead) {
    double res = 0.0;
    for (size_t j = 0; j < cards.size(); j++) {
        res = std::max(res, mtmd_plan_end(shares[j] * cards[j].compute, sent[j] / cards[j].link, ahead, part[j]) + 2.0 * sums / cards[j].link);
    }
    return res;
}

// where the rows of the tokens are cut for cards of these speeds: the row behind the last one of each card. passes: rows of each pass of a step and how many of them
// lie before the picture to make, those stay together. at_passes: at the nearest border between two passes, empty when that leaves a card without rows
static inline std::vector<int> mtmd_plan_rows(const std::vector<mtmd_plan_card> & cards, const std::vector<std::pair<int, int>> & passes, bool at_passes) {
    double speed = 0.0;
    int    n     = 0;
    for (const auto & c : cards) {
        speed += 1.0 / c.compute;
    }
    for (const auto & p : passes) {
        n += p.first;
    }
    std::vector<int> res;
    double sum = 0.0;
    for (size_t j = 0; j + 1 < cards.size(); j++) {
        sum += 1.0 / cards[j].compute;
        int to = (int) std::lround(n * sum / speed), base = 0, best = n;
        for (const auto & p : passes) {
            if (at_passes) {
                best = std::abs(base - to) < std::abs(best - to) ? base : best;
            } else if (to > base && to < base + p.second) {
                to = to - base < base + p.second - to ? base : base + p.second;
            }
            base += p.first;
        }
        res.push_back(at_passes ? best : to);
    }
    res.push_back(n);
    for (size_t j = 0; j < res.size(); j++) {
        if (res[j] <= (j == 0 ? 0 : res[j - 1])) {
            return {};
        }
    }
    return res;
}

// rows of keys and values that go to another card in each layer
static inline int mtmd_plan_rows_sent(const std::vector<int> & borders, const std::vector<std::pair<int, int>> & passes) {
    int res = 0, base = 0;
    for (const auto & p : passes) {
        int n_cards = 0;
        for (size_t j = 0; j < borders.size(); j++) {
            n_cards += std::min(borders[j], base + p.first) > std::max(j == 0 ? 0 : borders[j - 1], base);
        }
        res += n_cards > 1 ? p.first * (n_cards - 1) / n_cards : 0; // what each of them misses
        base += p.first;
    }
    return res;
}

// the ways a step can take, in the order of their claims for way_pick: one card, the matrices on all cards, the rows of the tokens on all cards
enum mtmd_plan_way { MTMD_PLAN_ONE, MTMD_PLAN_MATRICES, MTMD_PLAN_ROWS };
