// fork: the longest pause of a user whose answer runs while another user's long prompt is read (--moe answer-pause=MS). The server gives every answer one token
// a round and then reads the prompt's next piece, so a piece is a pause. A shorter piece costs: every call pays a fixed part (the pipeline's filling, the
// experts' upload), and all users finish later. Time of a round = fixed + per_token * n, fitted from the rounds that held an answer and a prompt.
#pragma once

#include <algorithm>
#include <cstdint>
#include <deque>
#include <utility>

struct server_pause_fork {
    std::deque<std::pair<int32_t, double>> rounds;   // prompt tokens, ms

    void add(int32_t n, double ms) {
        if (n <= 0 || !(ms > 0.0)) { return; }
        rounds.emplace_back(n, ms);
        if (rounds.size() > 16) { rounds.pop_front(); }
    }

    // false: the rounds do not differ enough in length to tell the fixed part from the rest
    bool fit(double & fixed, double & per_token) const {
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        int32_t lo = INT32_MAX, hi = 0;
        for (const auto & [n, ms] : rounds) { sx += n; sy += ms; sxx += (double) n * n; sxy += n * ms; lo = std::min(lo, n); hi = std::max(hi, n); }
        const double k = (double) rounds.size();
        if (rounds.size() < 2 || hi < lo + lo / 2) { return false; }
        per_token = (k * sxy - sx * sy) / (k * sxx - sx * sx);
        if (!(per_token > 0.0)) { return false; }
        fixed = std::max(0.0, (sy - per_token * sx) / k);
        return true;
    }

    // tokens of the next piece of a prompt with `left` tokens to read, pieces of equal length on a multiple of 256 cells (the KV's pad)
    int32_t piece(double pause_ms, int32_t left) const {
        const int32_t least = 1024;   // below it the engine plans no passes (llama_context::decode)
        if (pause_ms <= 0.0 || left <= least) { return left; }
        double fixed = 0, per_token = 0, n = (left + 3) / 4;   // not known yet: a quarter, and the rest tells
        // never so short that the fixed part takes more than half of the round: the prompt would take over twice its time
        if (fit(fixed, per_token)) { n = std::max((pause_ms - fixed) / per_token, fixed / per_token); }
        const int32_t most = (int32_t) std::clamp(n, (double) least, (double) left);
        const int32_t calls = (left + most - 1) / most;
        return std::min(left, ((left + calls - 1) / calls + 255) / 256 * 256);
    }
};
