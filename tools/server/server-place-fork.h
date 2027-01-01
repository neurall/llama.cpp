#pragma once
// fork: several models of a chat server loaded at once. A model takes all of the cards when it is alone. When another is asked for and both fit, the new one starts
// with a share and leaves the first its place: from then on both stay. What does not fit makes the one that was used longest ago go

#include <algorithm>
#include <numeric>
#include <string>
#include <vector>

struct place_model {
    std::string name;
    long long last_used = 0;
    bool busy = false;
    std::vector<double> need;  // GiB it takes on each card
    std::vector<double> share; // what it was started with, empty = all there was: it holds that until it goes
    double ram = 0;
};

struct place_plan {
    std::vector<std::string> unload;
    std::vector<double> share; // of the new model on each card, empty = all there is
};

// what a model has to find, in GiB: what it took the last time, else by its files
struct place_need {
    double vram = 0; // on all cards, to be as fast as alone
    double most = 0; // that it can make use of, for the share of what is free
    double ram  = 0;
    double card = 0; // of vram on one card: pictures and clips are computed on one, what is free on two cards does not add up for them
};

// Pictures and clips: the network's layers come from RAM ahead of their use. Wan 2.2 14B has the same step time with 3 GB as with all layers on the card, 11 % more
// with 2 GB (measured 2026-12)
constexpr double PLACE_STREAMED = 3;

// What a model takes beside its files before anything was measured: the card's own context 0.2, the room kept for CUDA 0.5, the graphs of a sound or picture encoder 0.6, the
// first rows of its context and a prompt pass 0.2. Qwen3-ASR (0.8 GiB) was started with 1.2 and had no room for its context. suspect: the encoder's share is that of one model
constexpr double PLACE_BESIDE = 1.5;

// pictures: a network of pictures or clips, by its files; took: GiB of the cards and of RAM the last time it ran, 0 = it did not run yet
inline place_need place_need_of(double size, bool pictures, double took_vram, double took_ram, double all_cards) {
    if (pictures) { return { std::min(size, PLACE_STREAMED), size, size, std::min(size, PLACE_STREAMED) }; }
    if (took_vram > 0) { return { took_vram, took_vram, took_ram }; }
    return { size + PLACE_BESIDE, size + PLACE_BESIDE, std::max(0.0, size - all_cards) };
}

// room: models that may run beside it, < 0 = any number
inline place_plan place_for(const std::vector<double> & cards, std::vector<place_model> running, const place_need & need, double ram_free = 1e9, int room = -1) {
    const auto sum = [](const std::vector<double> & v) { return std::accumulate(v.begin(), v.end(), 0.0); };
    const auto left = [&](bool held) { // of each card beside those that stay: by what they need, or by what they hold
        std::vector<double> res = cards;
        for (const auto & m : running) {
            const auto & takes = held && !m.share.empty() ? m.share : m.need;
            for (size_t c = 0; c < res.size() && c < takes.size(); c++) { res[c] = std::max(0.0, res[c] - takes[c]); }
        }
        return res;
    };
    const auto enough = [&](const std::vector<double> & v) { return need.vram <= sum(v) && std::any_of(v.begin(), v.end(), [&](double c) { return need.card <= c; }); };
    place_plan plan;
    std::sort(running.begin(), running.end(), [](const place_model & a, const place_model & b) { return a.last_used < b.last_used; });
    while (!running.empty()) {
        if (enough(left(false)) && need.ram <= ram_free && (room < 0 || (int) running.size() <= room)) { break; }
        const auto oldest = std::find_if(running.begin(), running.end(), [](const place_model & m) { return !m.busy; });
        if (oldest == running.end()) { break; }
        plan.unload.push_back(oldest->name);
        ram_free += oldest->ram;
        running.erase(oldest);
    }
    if (running.empty()) { return plan; }
    // one without a share holds all that was left: it goes and comes back into its place the next time it is asked for. One with a share stays where it is, unless
    // the new one finds no room beside what it holds
    const bool whole = std::any_of(running.begin(), running.end(), [](const place_model & m) { return m.share.empty(); });
    if (!whole && enough(left(true))) { return plan; } // the new one takes the rest
    std::vector<bool> goes;
    for (const auto & m : running) { goes.push_back(m.share.empty() && !m.busy); }
    const auto places = [&]() {
        std::vector<double> res = cards;
        for (size_t i = 0; i < running.size(); i++) {
            const auto & takes = goes[i] || running[i].share.empty() ? running[i].need : running[i].share;
            for (size_t c = 0; c < res.size() && c < takes.size(); c++) { res[c] = std::max(0.0, res[c] - takes[c]); }
        }
        return res;
    };
    for (size_t i = 0; i < running.size() && !enough(places()); i++) { goes[i] = !running[i].busy; } // the one not used for longest first
    const std::vector<double> place = places();
    const double free = sum(place), others = sum(cards) - free, spare = std::max(0.0, free - need.vram), most = std::max(need.vram, need.most);
    if (free <= 0) { return plan; }
    for (const double c : place) { plan.share.push_back(c / free * std::min(free, need.vram + spare * most / (most + others))); } // what nobody needs is divided by size
    const size_t big = std::max_element(place.begin(), place.end()) - place.begin();
    plan.share[big] = std::max(plan.share[big], std::min(need.card, place[big]));
    for (size_t i = 0; i < running.size(); i++) { if (goes[i]) { plan.unload.push_back(running[i].name); } }
    return plan;
}
