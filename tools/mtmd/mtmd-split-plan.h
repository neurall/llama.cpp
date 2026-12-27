#pragma once

#include <algorithm>
#include <vector>

#include "../../src/llama-splitplan-fork.h"

// !!! Internal header, to be used by mtmd only !!!

// one card or all of them for a picture or video network, by calculated times: how long the card computes one pass is measured on a layer of the same type
// and size, how long a copy takes on its link

struct mtmd_plan_card {
    double compute = 0.0; // seconds of one pass with the whole network on this card
    double link    = 0.0; // bytes a second from RAM
    double room    = 0.0; // bytes for weights, beside the work memory
};

// when a card is done with what it computes and what it receives. ahead: the next matrix crosses the link while this one is computed (--moe dense-prefetch)
static inline double mtmd_plan_end(double compute, double send, bool ahead) {
    return ahead ? std::max(compute, send) : compute + send;
}

// seconds of one pass on one card: what has no room is sent in each pass. ring: bytes of the places it is sent to ahead
static inline double mtmd_plan_one(const mtmd_plan_card & c, double weights, bool ahead, double ring) {
    const double room = ahead && weights > c.room ? std::max(0.0, c.room - ring) : c.room;
    return mtmd_plan_end(c.compute, std::max(0.0, weights - room) / c.link, ahead);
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

// seconds of one pass on all cards. sent: bytes of weights each card receives in a pass, sums: bytes of the partial results that go to the other cards and
// come from them
static inline double mtmd_plan_split(const std::vector<mtmd_plan_card> & cards, const std::vector<float> & shares, const std::vector<double> & sent, double sums, bool ahead) {
    double res = 0.0;
    for (size_t j = 0; j < cards.size(); j++) {
        res = std::max(res, mtmd_plan_end(shares[j] * cards[j].compute, sent[j] / cards[j].link, ahead) + 2.0 * sums / cards[j].link);
    }
    return res;
}

// more cards have to be at least 3 % faster than one
static inline bool mtmd_plan_takes_split(double one, double split) {
    return split < 0.97 * one;
}
