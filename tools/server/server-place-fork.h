#pragma once
// fork: several models of a chat server loaded at once. A model takes all of the cards when it is alone. When another is asked for and both fit, the new one starts
// with a share and leaves the first its place: from then on both stay. What does not fit makes the one that is used least go. One that still runs out of memory gets twice the room, and its request is made again

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>

struct place_model {
    std::string name;
    long long last_used = 0; // ms
    bool busy = false;
    std::vector<double> need;  // GiB it takes on each card
    std::vector<double> share; // what it was started with, empty = all there was: it holds that until it goes
    double ram = 0;
    double uses = 1; // requests since the server runs
};

// who goes first: the fewest uses for the time since the last one
inline bool place_goes_before(const place_model & a, const place_model & b, long long now) {
    const auto waits = [&](const place_model & m) { return (double) std::max(1LL, now - m.last_used); };
    return a.uses * waits(b) != b.uses * waits(a) ? a.uses * waits(b) < b.uses * waits(a) : a.last_used < b.last_used;
}

// does a model say in its log that the card had no room? It counts only when the model then failed
inline bool place_no_room(const std::string & line) {
    for (const char * said : { "NO ROOM ON THE CARD", "out of memory", "failed to allocate", "sim-vram: " }) { if (line.find(said) != std::string::npos) { return true; } }
    return false;
}

// where the weights of a model are, for the corner of the chat page: GiB and layers' worth of them at each place (RAM, then the cards), what is at none of them is on the drive
struct place_where { double gib = 0; int layers = 0; };
inline std::vector<place_where> place_layers(const std::vector<double> & held, double all, int n_layer) {
    std::vector<place_where> res;
    double left = all;
    const auto add = [&](double n) { res.push_back({ n, n >= 0.05 && all > 0 && n_layer > 0 ? std::clamp((int) std::lround(n_layer * n / all), 1, n_layer) : 0 }); };
    for (const double n : held) { add(n); left -= n; }
    add(all > 0 ? std::max(0.0, left) : 0);
    return res;
}

struct place_plan {
    std::vector<std::string> unload;
    std::vector<double> share; // of the new model on each card, empty = all there is
    size_t first = 0; // the card for its parts that compute on one
    bool only = false; // it uses no other card than that
};

// what a model has to find, in GiB: what it took the last time, else by its files
struct place_need {
    double vram = 0; // on all cards, to be as fast as alone
    double most = 0; // that it can make use of, for the share of what is free
    double ram  = 0;
    double card = 0; // of vram on one card: large networks compute on all of them, but their small parts on one, and what another has free does not help these
};

// Pictures and clips: the network's layers come from RAM ahead of their use. Wan 2.2 14B has the same step time with 3 GB as with all layers on the card, 11 % more
// with 2 GB (measured 2026-12)
constexpr double PLACE_STREAMED = 3;

// What a model takes beside its files before anything was measured: the card's own context 0.2, the room kept for CUDA 0.5, the graphs of a sound or picture encoder 0.6, the
// first rows of its context and a prompt pass 0.2. Qwen3-ASR (0.8 GiB) was started with 1.2 and had no room for its context. suspect: the encoder's share is that of one model
constexpr double PLACE_BESIDE = 1.5;
constexpr double PLACE_CONTEXT = 0.7; // of that what every program takes on a card that it only looks at: the context and the room kept for CUDA

// pictures: a network of pictures or clips, by its files. Its text encoder reads the prompt on the card before, with its weights in RAM if need be: that of LTX 2.5 takes 2.4 for its graph, and with 2.1 left
// it did not start. suspect: PLACE_BESIDE for it, from that one model; took: GiB of the cards and of RAM the last time it ran, 0 = it did not run yet
inline place_need place_need_of(double size, bool pictures, double took_vram, double took_ram, double all_cards) {
    if (pictures) { const double least = PLACE_STREAMED + PLACE_BESIDE; return { least, size + PLACE_BESIDE, size, least }; } // a small file is no small network: what it computes with is not in the file
    if (took_vram > 0) { return { took_vram, took_vram, took_ram }; }
    return { size + PLACE_BESIDE, size + PLACE_BESIDE, std::max(0.0, size - all_cards) };
}

// room: models that may run beside it, < 0 = any number
inline place_plan place_for(const std::vector<double> & cards, std::vector<place_model> running, const place_need & need, double ram_free = 1e9, int room = -1, long long now = 0) {
    const auto sum = [](const std::vector<double> & v) { return std::accumulate(v.begin(), v.end(), 0.0); };
    const auto left = [&](bool held) { // of each card beside those that stay: by what they need, or by what they hold
        std::vector<double> res = cards;
        for (const auto & m : running) {
            const auto & takes = held && !m.share.empty() ? m.share : m.need;
            for (size_t c = 0; c < res.size() && c < takes.size(); c++) { res[c] = std::max(0.0, res[c] - takes[c]); }
        }
        return res;
    };
    const auto enough = [&](const std::vector<double> & v) { return need.vram <= sum(v) && (v.empty() || need.card <= v[0]); };
    // a picture model that waits and holds more than it needs makes room for the next one: it took all that was left when it came. suspect: half of what the new one can use
    const auto roomy = [&](const std::vector<double> & v) { return need.card <= 0 || v.empty() || v[0] >= std::min(need.most, cards[0]) / 2; };
    const auto holds_more = [&](const place_model & m) { return !m.busy && sum(m.share) > 2 * sum(m.need); };
    place_plan plan;
    for (const auto & m : running) { now = std::max(now, m.last_used + 1); }
    std::sort(running.begin(), running.end(), [&](const place_model & a, const place_model & b) { return place_goes_before(a, b, now); });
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
    if (!whole && enough(left(true)) && (roomy(left(true)) || std::none_of(running.begin(), running.end(), holds_more))) { return plan; } // the new one takes the rest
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
    for (size_t i = 0; i < running.size() && !roomy(places()); i++) { goes[i] = goes[i] || holds_more(running[i]); }
    const std::vector<double> place = places();
    const double free = sum(place), others = sum(cards) - free, spare = std::max(0.0, free - need.vram), most = std::max(need.vram, need.most);
    if (free <= 0) { return plan; }
    for (const double c : place) { plan.share.push_back(c / free * std::min(free, need.vram + spare * most / (most + others))); } // what nobody needs is divided by size
    plan.share[0] = std::max(plan.share[0], std::min(need.card, place[0]));
    for (size_t i = 0; i < running.size(); i++) { if (goes[i]) { plan.unload.push_back(running[i].name); } }
    return plan;
}

// the cards on which those that stay leave less than a context needs: a new model that opens one of them ends there. None when that would be all
inline std::vector<size_t> place_full(const std::vector<double> & cards, const std::vector<place_model> & running, const std::vector<std::string> & unload) {
    std::vector<size_t> res;
    for (size_t c = 0; c < cards.size(); c++) {
        double left = cards[c];
        for (const auto & m : running) {
            const auto & takes = m.share.empty() ? m.need : m.share;
            if (c < takes.size() && std::find(unload.begin(), unload.end(), m.name) == unload.end()) { left -= takes[c]; }
        }
        if (left < PLACE_CONTEXT) { res.push_back(c); }
    }
    return res.size() < cards.size() ? res : std::vector<size_t>();
}

// The small parts of pictures and clips compute on one card (large networks on all): the one where the fewest others have to go, then the one with the most room that it can use. Text models take all cards as they are
inline place_plan place_best(const std::vector<double> & cards, const std::vector<place_model> & running, const place_need & need, double ram_free = 1e9, int room = -1, long long now = 0) {
    place_plan best;
    double best_room = -1;
    // text that fits on one card beside the others takes that one, the one with the most room: the makers of pictures settle on the other. Alone it takes all cards
    const bool settled = std::none_of(running.begin(), running.end(), [](const place_model & m) { return m.share.empty(); });
    if (need.card <= 0 && cards.size() > 1 && !running.empty() && settled && need.ram <= ram_free && (room < 0 || (int) running.size() <= room)) {
        for (size_t f = 0; f < cards.size(); f++) {
            double left = cards[f];
            for (const auto & m : running) { left -= f < m.share.size() ? m.share[f] : 0; }
            if (left < need.vram || left <= best_room) { continue; }
            best_room = left;
            best.first = f;
            best.only = true;
            best.share.assign(cards.size(), 0.0);
            best.share[f] = left;
        }
        if (best.only) { return best; }
    }
    for (size_t f = 0; f < (need.card > 0 ? std::max<size_t>(1, cards.size()) : 1); f++) {
        const auto turn = [f](std::vector<double> v) { if (f < v.size()) { std::swap(v[0], v[f]); } return v; };
        auto others = running;
        for (auto & m : others) { m.need.resize(cards.size()); m.need = turn(m.need); m.share = turn(m.share); }
        place_plan plan = place_for(turn(cards), others, need, ram_free, room, now);
        double here = plan.share.empty() && !cards.empty() ? cards[f] : plan.share.empty() ? 0 : plan.share[0];
        if (plan.share.empty()) {
            for (const auto & m : others) {
                if (std::find(plan.unload.begin(), plan.unload.end(), m.name) == plan.unload.end() && !m.need.empty()) { here -= m.share.empty() ? m.need[0] : m.share[0]; }
            }
        }
        here = std::min(here, need.most);
        if (best_room < 0 || plan.unload.size() < best.unload.size() || (plan.unload.size() == best.unload.size() && here > best_room)) {
            plan.share = turn(plan.share);
            plan.first = f;
            best = plan;
            best_room = std::max(0.0, here);
        }
    }
    return best;
}
