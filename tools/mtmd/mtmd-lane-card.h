#pragma once

#include "mtmd-model.h"
#include "mtmd-split-plan.h"

#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

// !!! Internal header, to be used by mtmd only !!!

// the operations of the cards take turns in the graph, one matmul or convolution each. The scheduler starts them in the order of the graph and waits when a card's places for weights that go
// ahead are taken: with a whole layer of one card before the next card's, that one had nothing to do meanwhile (2026-12-27: 421 ms a step for 2 x 210).
// A turn starts with its matmul: only the first operation of a piece gets its weight ahead (ggml_backend_sched_prefetch_target).
// card_of: -1 for an operation without a place, it goes with the next one that has a place
static constexpr int MTMD_SCHED_OPS = 65536; // places for operations in the scheduler of a picture or video graph, for each card

void mtmd_lane_order(ggml_cgraph * gf, const std::function<int(ggml_tensor *)> & card_of);

// a picture or video network with the rows of its tokens divided over the cards, each with the whole network: what has no room on a card waits in RAM and is sent
// ahead of its matmul, as on one card. A border between two passes of a step costs nothing, one inside a pass sends the keys and values of its rows to the other cards
struct mtmd_lane_cards {
    using build_t = std::function<ggml_cgraph * ()>;

    // cards: the first one and the others of its make (mtmd_split_cards)
    mtmd_lane_cards(const std::vector<ggml_backend_t> & cards, ggml_backend_t host);
    ~mtmd_lane_cards();

    size_t n_cards() const { return backends.size() - 1; }
    std::vector<size_t> active() const; // the cards that have rows

    // the network's weights in RAM, whole: each other card reads them through tensors of its own
    // prefixes: of the names of those that take a place on the cards
    // ahead: those of them that take none, each graph gets them while it computes
    void set_weights(const std::map<std::string, ggml_tensor *> & weights, const std::vector<std::string> & prefixes, const std::set<const ggml_tensor *> & ahead = {});
    const std::map<std::string, ggml_tensor *> & weights_of(size_t card) const { return weights[card]; }
    // for the graphs: the operation t runs on this card
    void place(size_t card, ggml_tensor * t) const { ggml_backend_sched_set_tensor_backend(sched.get(), t, backends[card]); }

    // bytes at the front of each card's pool for this graph, its scratch, the places of the weights that go ahead and what is kept there. false: an active card has no room for it,
    // whole: beside all its weights
    bool measure(const build_t & build, bool whole = false);
    // the same bytes, with the places in any case or without them, and what each card has for them
    std::vector<double> needs(const build_t & build, bool places);
    double has(size_t card) const;
    // the same for the planner: what the last measure() found on each card, without its seconds
    std::vector<gpu_share> report() const;
    // multiplications of each card in this graph
    std::vector<double> effort(const build_t & build) const;
    // bytes of the weights of this card that find no room beside them
    double sent(size_t card) const;
    double whole() const { return bytes; }
    // the weights take their places. false: no room
    bool lay(const build_t & build);

    bool has_weights(size_t card) const; // all of them lie there
    // all weights lie on their cards, and the graph measured last has room in front of them
    bool stands() const;
    // what they leave free at the front of the first card's pool
    size_t front() const;

    // the graph in the pools of the cards; nullptr: no room. It stays there until done() or a graph of another name; one of the same name (not empty) is not built again: a new graph for
    // each step was recorded anew by CUDA each time, until the card had no memory left for the decoder (2026-12-27)
    ggml_cgraph * alloc(const build_t & build, const std::string & as);
    // computes gf: seconds that each card worked, from the stamps in its stream, one card alone: all of the time. 0: this make of card has no stamps. Empty: it failed
    std::vector<double> time(ggml_cgraph * gf) const;
    ggml_backend_sched_t get_sched() const { return sched.get(); }
    void done();

    std::vector<int> borders; // the row behind the last one of each card
    const char * what = "token rows";
    std::vector<size_t> kept; // bytes in front of the graph on each card, for tensors that several graphs read and write
    bool apart = false;       // no card reads what another one computes: they need no turns

private:
    std::vector<ggml_backend_t> backends; // the cards, then the CPU
    ggml_backend_sched_ptr sched;
    std::vector<std::map<std::string, ggml_tensor *>> weights; // of each card
    std::vector<ggml_tensor *> order;                          // the first card's, the small ones first
    std::vector<ggml_context_ptr> ctx;
    std::vector<size_t> need, room, was;
    std::vector<size_t> bytes_of(const build_t & build, const std::function<size_t(size_t card)> & cap);
    void look(); // how much room the cards have
    size_t there(size_t card) const; // bytes of its weights that lie on it
    bool   has_room(bool whole) const;
    std::vector<bool> lent;
    double bytes = 0.0, always = 0.0; // that belong on a card, and that are sent in any case
    bool is_laid = false;
    ggml_cgraph * built(const build_t & build) const; // in the order of mtmd_lane_order
    int card_of(ggml_tensor * t) const;               // -1: none
    bool all_there() const;                           // no weight of an active card waits in RAM
    std::string   placed_as; // the graph that lies in the pools
    ggml_cgraph * placed_gf = nullptr;

    ggml_backend_dev_t dev(size_t card) const { return ggml_backend_get_device(backends[card]); }
};
