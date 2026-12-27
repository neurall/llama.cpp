#pragma once

#include "mtmd-model.h"

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// !!! Internal header, to be used by mtmd only !!!

struct ggml_msplit;

// a picture or video network on the parts of its matrices, one part on each card, by the matrix split of the text models. The parts that find no room in the
// pools of the cards wait in RAM and go to their card right before the piece of the graph that reads them
struct mtmd_split_cards {
    using build_t = std::function<ggml_cgraph * ()>;

    // first: the backend of the first card; its other cards of the same make join it. host: the backend of the CPU
    mtmd_split_cards(ggml_backend_t first, ggml_backend_t host);
    ~mtmd_split_cards();

    size_t n_cards() const { return cards.size(); }
    // weights: those of the network in RAM, whole. builds: its largest graphs. false: a card has no room for its part of a graph
    bool prepare(const std::map<std::string, ggml_tensor *> & weights, const std::string & prefix, int64_t d_head, const std::vector<build_t> & builds);
    // cuts the graph over the cards, set writes its inputs, then it runs; its results lie in host memory after it
    ggml_cgraph * cut(const build_t & build);
    bool run();
    void close();

private:
    struct card {
        ggml_backend_t backend = nullptr;
        ggml_backend_ptr owned;
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf, scratch; // the parts that stay, and what the kernels take beside the graph
        std::map<const ggml_tensor *, ggml_tensor *> parts;
    };
    std::vector<card> cards;
    ggml_backend_t host;
    ggml_msplit * split = nullptr;
    std::vector<float> shares;
    int64_t d_head = 0, block = 1;

    void lend_scratch(card & c, bool on);
};
