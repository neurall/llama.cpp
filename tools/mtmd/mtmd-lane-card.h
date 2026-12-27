#pragma once

#include "mtmd-model.h"
#include "mtmd-split-plan.h"

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

// !!! Internal header, to be used by mtmd only !!!

// a picture or video network with the rows of its tokens divided over the cards, each with the whole network: what has no room on a card waits in RAM and is sent
// ahead of its matmul, as on one card. A border between two passes of a step costs nothing, one inside a pass sends the keys and values of its rows to the other cards
struct mtmd_lane_cards {
    using build_t = std::function<ggml_cgraph * ()>;

    // cards: the first one and the others of its make (mtmd_split_cards)
    mtmd_lane_cards(const std::vector<ggml_backend_t> & cards, ggml_backend_t host, int max_nodes);
    ~mtmd_lane_cards();

    size_t n_cards() const { return backends.size() - 1; }

    // the network's weights in RAM, whole: each other card reads them through tensors of its own
    void set_weights(const std::map<std::string, ggml_tensor *> & weights, const std::string & prefix);
    const std::map<std::string, ggml_tensor *> & weights_of(size_t card) const { return weights[card]; }
    // for the graphs: the operation t runs on this card
    void place(size_t card, ggml_tensor * t) const { ggml_backend_sched_set_tensor_backend(sched.get(), t, backends[card]); }

    // bytes at the front of each card's pool for this graph, its scratch and the places of the weights that go ahead. false: a card has no room for it
    bool measure(const build_t & build);
    // bytes of the weights of this card that find no room beside them
    double sent(size_t card) const;
    // the weights take their places. false: no room
    bool lay(const build_t & build);

    // the graph in the pools of the cards; nullptr: no room. After it ran and its output was read: done()
    ggml_cgraph * alloc(const build_t & build);
    ggml_backend_sched_t get_sched() const { return sched.get(); }
    void done();

    std::vector<int> borders; // the row behind the last one of each card

private:
    std::vector<ggml_backend_t> backends; // the cards, then the CPU
    ggml_backend_sched_ptr sched;
    std::vector<std::map<std::string, ggml_tensor *>> weights; // of each card
    std::vector<ggml_tensor *> order;                          // the first card's, the small ones first
    std::vector<ggml_context_ptr> ctx;
    std::vector<size_t> need, room, was;
    std::vector<bool> lent;
    double bytes = 0.0;
    bool is_laid = false;

    ggml_backend_dev_t dev(size_t card) const { return ggml_backend_get_device(backends[card]); }
};
