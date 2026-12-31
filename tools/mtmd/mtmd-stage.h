#pragma once

#include "ggml.h"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <string>
#include <memory>
#include <vector>

// !!! Internal header, to be used by mtmd only !!!

// A picture, video or sound model works in stages (text encoder, network, decoder) that take turns in the same memory of a card.
// Here are only the decisions and their order, the memory itself is behind mtmd_stage_memory.

struct mtmd_stage {
    const char * name = "";
    size_t weights  = 0;         // bytes of the tensors that it reads outside of its layers
    std::vector<size_t> layers;  // bytes of the weights of each layer, in the order of the graph; empty = no part of it can wait
    size_t work     = 0;         // bytes of its graph, measured
    size_t work_min = 0;         // the same in its smallest pieces, 0 = it cannot work in smaller pieces
    size_t kept     = 0;         // bytes of state that live beside the graph
    int    n_calls  = 1;         // steps, chunks

    size_t all_weights() const {
        size_t res = weights;
        for (size_t b : layers) {
            res += b;
        }
        return res;
    }
};

enum mtmd_stage_mode {
    MTMD_STAGE_STAY,      // the weights of the stages before stay on the card
    MTMD_STAGE_OVERWRITE, // its weights take their place
    MTMD_STAGE_STREAM,    // the last n_stay layers stay on the card, the others pass through a ring of two places
    MTMD_STAGE_CPU,       // no way on the card
};

struct mtmd_stage_plan {
    mtmd_stage_mode mode = MTMD_STAGE_CPU;
    int    n_stay       = 0;
    size_t ring         = 0;     // bytes of the ring, each place holds the largest layer that passes through
    bool   small_work   = false; // it has to work in its smallest pieces
    bool   draft_leaves = false; // the draft of the text model waits in RAM until the next answer
};

// fits(bytes): can the card give so much to the draft and all stages together? Asked for the largest need first, so the first yes ends the search
// draft: bytes of the draft of the text model at the front of the room, held: bytes of weights that lie there from the other stages
template <typename F>
static inline mtmd_stage_plan mtmd_stage_decide(const mtmd_stage & s, F && fits, size_t draft, size_t held) {
    const size_t all = s.all_weights();
    for (bool use_min : { false, true }) {
        if (use_min && s.work_min == 0) {
            break;
        }
        mtmd_stage_plan res;
        res.small_work = use_min;
        const size_t fixed = (use_min ? s.work_min : s.work) + s.kept;
        for (bool leaves : { false, true }) {
            if (leaves && draft == 0) {
                break;
            }
            const size_t need = (leaves ? 0 : draft) + fixed + all;
            res.draft_leaves = leaves;
            if (fits(need + held)) {
                res.mode = MTMD_STAGE_STAY;
                return res;
            }
            if (held > 0 && fits(need)) {
                res.mode = MTMD_STAGE_OVERWRITE;
                return res;
            }
        }
        // the most layers that can stay beside the ring that the others need; a ring for fewer than three layers would hold them all
        // the draft leaves: it is copied once, a layer of this stage in every call
        for (size_t n_stream = 3; n_stream <= s.layers.size(); n_stream++) {
            const size_t ring = 2 * *std::max_element(s.layers.begin(), s.layers.begin() + n_stream);
            size_t stay = 0;
            for (size_t i = n_stream; i < s.layers.size(); i++) {
                stay += s.layers[i];
            }
            if (fits(fixed + s.weights + stay + ring)) {
                res.mode         = MTMD_STAGE_STREAM;
                res.n_stay       = (int) (s.layers.size() - n_stream);
                res.ring         = ring;
                res.draft_leaves = draft > 0;
                return res;
            }
        }
    }
    return {};
}

// what lies in the memory of a card while a stage runs whose weights may wait in RAM: `front` bytes for its state and its graph, behind them its weights
struct mtmd_stage_layout {
    size_t front = 0;
    bool   whole = false; // all its weights lie there, else as many as fit and the others are copied when a graph reads them
};

// work: bytes of its graph with all weights on the card, work_ram: with none (the copies lie in the graph's memory). false: no room for it in this size
static inline bool mtmd_stage_lay(size_t room, size_t weights, size_t kept, size_t work, size_t work_ram, mtmd_stage_layout & res) {
    res.whole = kept + work + weights <= room;
    res.front = kept + (res.whole ? work : work_ram);
    return res.front <= room;
}

// which stages keep no copy of their weights in RAM and are read from the drive each time: none when all fit into `ram` bytes,
// else the largest of those that run once, until the rest fits, and at last those that run often
static inline std::vector<bool> mtmd_stage_from_drive(const std::vector<mtmd_stage> & stages, size_t ram) {
    std::vector<bool> res(stages.size(), false);
    size_t sum = 0;
    for (const auto & s : stages) {
        sum += s.all_weights();
    }
    while (sum > ram) {
        size_t best = stages.size();
        for (bool often : { false, true }) {
            for (size_t i = 0; i < stages.size(); i++) {
                const bool candidate = !res[i] && (stages[i].n_calls > 1) == often;
                if (candidate && (best == stages.size() || stages[i].all_weights() > stages[best].all_weights())) {
                    best = i;
                }
            }
            if (best < stages.size()) {
                break;
            }
        }
        if (best == stages.size()) {
            break;
        }
        res[best] = true;
        sum -= stages[best].all_weights();
    }
    return res;
}

// The tensors of `places` are now copies that keep their place in memory while others move the originals; they live as long as the result
static inline std::shared_ptr<ggml_context> mtmd_tensors_of_their_own(std::vector<std::pair<ggml_tensor *, size_t>> & places) {
    std::shared_ptr<ggml_context> res(ggml_init({ ggml_tensor_overhead() * (places.size() + 1), nullptr, true }), ggml_free);
    for (auto & [t, offset] : places) {
        ggml_tensor * own = ggml_dup_tensor(res.get(), t);
        ggml_set_name(own, t->name);
        own->buffer = t->buffer;
        own->data   = t->data;
        t = own;
    }
    return res;
}

// Which layers of a network with `all` bytes take turns in one place in RAM, that of a layer: the fewest whose absence makes room for the others, as far from each other as they can be, so that
// each is read while those between them compute. layers: those of `each` bytes that can. Empty: all fit
static inline std::vector<int> mtmd_layers_rolling(const std::vector<int> & layers, size_t each, size_t all, size_t ram) {
    if (all <= ram || layers.empty()) { return {}; }
    const size_t n = std::min(layers.size(), std::max<size_t>(2, (all - ram + each - 1) / each + 1)); // one place stays taken
    std::vector<int> res;
    for (size_t i = 0; i < n; i++) { res.push_back(layers[(2 * i + 1) * layers.size() / (2 * n)]); }
    return res;
}

// n of these, as far from each other as they can be
static inline std::vector<int> mtmd_spread(const std::vector<int> & of, size_t n) {
    std::vector<int> res;
    n = std::min(n, of.size());
    for (size_t i = 0; i < n; i++) { res.push_back(of[(2 * i + 1) * of.size() / (2 * n)]); }
    return res;
}

// Of the large layers of a network the n that stay on the cards, when all others land there one after the other in every step. First those that take turns in RAM (mtmd_layers_rolling), but
// for one, which then has that place alone: nothing is read from the drive in the steps when n is large enough
static inline std::vector<int> mtmd_layers_fixed(const std::vector<int> & large, const std::vector<int> & turns, size_t n) {
    auto without = [](const std::vector<int> & of, const std::vector<int> & some) {
        std::vector<int> res;
        std::copy_if(of.begin(), of.end(), std::back_inserter(res), [&](int il) { return std::find(some.begin(), some.end(), il) == some.end(); });
        return res;
    };
    if (n >= large.size()) { return large; }
    const size_t k = turns.empty() ? 0 : std::min(n, turns.size() - 1);
    std::vector<int> res = without(turns, mtmd_spread(turns, turns.size() - k));
    const auto more = mtmd_spread(without(large, turns), n - k);
    res.insert(res.end(), more.begin(), more.end());
    std::sort(res.begin(), res.end());
    return res;
}

// seconds of a layer: sent over the link, read from the drive into the one place in RAM, computed. A layer that stays on the cards has only the last
struct mtmd_layer_cost { double send = 0.0, read = 0.0, compute = 0.0; };

// Seconds of a step when the layers that are sent land in n_land places, in their order: one layer is sent at a time, into a place whose layer has computed; it is read while others are sent, from when
// the one read before it has left RAM. The steps follow each other, so the end of one hides sends of the next: the third of three is told
static inline double mtmd_step_seconds(const std::vector<mtmd_layer_cost> & layers, size_t n_land) {
    std::vector<double> done; // when each layer that landed had computed
    double now = 0.0, link = 0.0, ram = 0.0, before = 0.0;
    for (int step = 0; step < 3; step++) {
        before = now;
        for (const auto & l : layers) {
            if (l.send > 0.0) {
                const double place = done.size() < n_land ? 0.0 : done[done.size() - n_land];
                link = std::max({ link, place, l.read > 0.0 ? ram + l.read : 0.0 }) + l.send;
                if (l.read > 0.0) { ram = link; }
                now = std::max(now, link);
            }
            now += l.compute;
            if (l.send > 0.0) { done.push_back(now); }
        }
    }
    return now - before;
}

// How many of n_places are landing places. More of them hide a layer that takes longer to come than the one before it computes, but each is a layer less that stays on the cards: one more is sent, and
// perhaps read from the drive, in every step. costs: of a layer that is sent; read counts only for those that take turns in RAM. As few as reach the shortest step within 1 %
static inline size_t mtmd_land_places(const std::vector<int> & large, const std::vector<int> & turns, size_t n_places, const mtmd_layer_cost & costs) {
    const size_t least = std::min<size_t>(2, n_places);
    size_t best = least;
    double t_best = 0.0;
    for (size_t n = least; n <= std::min(n_places, large.size()); n++) {
        const auto fixed = mtmd_layers_fixed(large, turns, n_places - n);
        auto in = [](const std::vector<int> & v, int il) { return std::find(v.begin(), v.end(), il) != v.end(); };
        const size_t n_turns = std::count_if(turns.begin(), turns.end(), [&](int il) { return !in(fixed, il); });
        std::vector<mtmd_layer_cost> layers;
        for (int il : large) {
            mtmd_layer_cost c = costs;
            if (in(fixed, il)) { c.send = 0.0; }
            if (c.send == 0.0 || n_turns < 2 || !in(turns, il)) { c.read = 0.0; }
            layers.push_back(c);
        }
        const double t = mtmd_step_seconds(layers, n);
        if (n == least || t < 0.99 * t_best) {
            best   = n;
            t_best = t;
        }
    }
    return best;
}

// the memory of a card as the manager sees it: places are taken behind each other and given back in the opposite order
struct mtmd_stage_memory {
    virtual ~mtmd_stage_memory() = default;
    virtual bool fits(size_t bytes) = 0;           // is there so much behind all that is taken?
    virtual bool take(const std::string & what) = 0; // takes a place for it and fills it; false: no room, nothing is taken then
    virtual void give_back() = 0;                  // the last one taken
};

// the only one that asks for memory for the stages. The weights of a stage stay on the card when it is left, until another stage needs the place;
// what it kept beside its graphs goes at once. When the manager goes, by an error or a cancelled request too, everything is given back
class mtmd_stage_manager {
public:
    explicit mtmd_stage_manager(mtmd_stage_memory & memory) : memory(memory) {}
    ~mtmd_stage_manager() { end(); }
    mtmd_stage_manager(const mtmd_stage_manager &) = delete;
    mtmd_stage_manager & operator=(const mtmd_stage_manager &) = delete;

    // takes the weights of the stage under its name (none when weights == 0) and its state under kept_name (none when kept == 0)
    // alone: the weights of the other stages leave in any case. MTMD_STAGE_CPU: no room, nothing is on the card then
    // shortcut: a stage is on the card as a whole or not at all, its layers are not streamed yet (they come with the layer list of the text models)
    mtmd_stage_plan enter(const mtmd_stage & s, const char * kept_name, bool alone = false) {
        leave();
        const size_t all = s.all_weights();
        if (alone) {
            leave_others(s.name);
        }
        size_t own = 0;
        for (const auto & p : parts) {
            own += p.name == s.name ? p.bytes : 0;
        }
        const size_t held = held_bytes();
        mtmd_stage whole = s;
        whole.weights = all;
        whole.layers.clear();
        auto plan = mtmd_stage_decide(whole, [&](size_t bytes) { return bytes <= held || memory.fits(bytes - held); }, 0, held - own);
        if (plan.mode == MTMD_STAGE_CPU) {
            end();
            return plan;
        }
        if (plan.mode == MTMD_STAGE_OVERWRITE) {
            leave_others(s.name);
        }
        const bool here = std::any_of(parts.begin(), parts.end(), [&](const part & p) { return p.name == s.name; });
        if ((all == 0 || here || take(s.name, all)) && (s.kept == 0 || take(kept_name, s.kept))) {
            has_kept = s.kept > 0;
            return plan;
        }
        // the places need a little more than the sum of their bytes: once more without the others
        const bool again = !alone && held > own;
        end();
        return again ? enter(s, kept_name, true) : mtmd_stage_plan();
    }

    // the graphs of the stage are done
    void leave() {
        if (has_kept) {
            pop();
            has_kept = false;
        }
    }

    // the last stage is done
    void end() {
        while (!parts.empty()) {
            pop();
        }
        has_kept = false;
    }

    // weights of other stages lie on the card
    bool has_others(const std::string & name) const {
        return std::any_of(parts.begin(), parts.end() - (has_kept ? 1 : 0), [&](const part & p) { return p.name != name; });
    }

    size_t held_bytes() const {
        size_t res = 0;
        for (const auto & p : parts) {
            res += p.bytes;
        }
        return res;
    }

private:
    struct part {
        std::string name;
        size_t bytes;
    };

    mtmd_stage_memory & memory;
    std::vector<part> parts; // in the order of their places
    bool has_kept = false;   // the last one is the state of the stage that runs

    bool take(const std::string & name, size_t bytes) {
        if (!memory.take(name)) {
            return false;
        }
        parts.push_back({ name, bytes });
        return true;
    }

    void pop() {
        parts.pop_back(); // first: a place is never given back twice
        memory.give_back();
    }

    // a stage at the front keeps its place, one behind others is copied again
    void leave_others(const std::string & name) {
        while (parts.size() > (!parts.empty() && parts[0].name == name ? 1 : 0)) {
            pop();
        }
    }
};
