#pragma once

#include "mtmd-model.h"
#include "mtmd-split-plan.h"

#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

// !!! Internal header, to be used by mtmd only !!!

struct ggml_msplit;
typedef struct ggml_backend_meta_split_state ggml_msplit_state;

// the graphs of a picture or video network are not recorded: a recording saves nothing there and takes the memory that CUDA keeps for its kernels
void mtmd_no_recording(ggml_backend_t backend);

// the GPUs that a picture or video model can use: the one it was loaded for, then the others of its make that no chat model has
struct mtmd_cards {
    explicit mtmd_cards(ggml_backend_t first);
    std::vector<ggml_backend_t> all;

private:
    std::vector<ggml_backend_ptr> owned;
};

// a picture or video network on the parts of its matrices, one part on each card, by the matrix split of the text models. The parts that find no room in the
// pools of the cards wait in RAM and go to their card right before the piece of the graph that reads them
struct mtmd_split_cards {
    using build_t = std::function<ggml_cgraph * ()>;

    // shares: of every matrix, one for each of these cards. host: the backend of the CPU
    mtmd_split_cards(const std::vector<ggml_backend_t> & cards, const std::vector<float> & shares, ggml_backend_t host);
    ~mtmd_split_cards();

    // weights: those of the network in RAM, whole. builds: its largest graphs. false: a card has no room for its part of a graph
    // nothing is sent before place(). places: false too when a card has no room for the parts that go ahead
    bool prepare(const std::map<std::string, ggml_tensor *> & weights, const std::string & prefix, int64_t d_head, const std::vector<build_t> & builds, bool places = false);
    std::set<const ggml_tensor *> waits; // set before prepare(): weights whose parts are sent in any case
    static bool ahead(); // the next weights are sent while the card computes with these
    gpu_share report(size_t card) const; // for the planner: what the graphs of prepare() ask of this card, without its seconds
    size_t sent() const; // bytes of the parts that wait in RAM
    bool place();
    // cuts the graph over the cards, set writes its inputs, then it runs; its results lie in host memory after it
    // as: what the graph is, the same again keeps the cut (and the graph, which the caller holds), empty: always cut
    ggml_cgraph * cut(const build_t & build, const std::string & as = "");
    bool run();
    void close();

private:
    struct card {
        ggml_backend_t backend = nullptr;
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf, scratch, work; // the parts that stay, what the kernels take beside the graph, and the graph's own place
        std::map<const ggml_tensor *, ggml_tensor *> parts;
        size_t here = 0, whole = 0; // bytes of its parts that stay, and of all of them
        size_t in_ram = 0;          // of those of `waits`
        size_t taken = 0;           // bytes of the graphs of prepare()
    };
    std::vector<card> cards;
    ggml_backend_t host;
    ggml_msplit * split = nullptr;
    std::vector<float> shares;
    std::string cut_as;            // the graph that is cut
    ggml_cgraph * cut_gf = nullptr;
    int64_t d_head = 0, block = 1;
    double sums = 0.0; // bytes, of all graphs

    ggml_msplit_state cut_of(const ggml_tensor * t) const;

    void lend_scratch(card & c, bool on);
    void open();                          // the split of all cards, its graphs in memory of its own
    void keep(size_t j, size_t bytes);    // which parts of card j stay there: the small ones first, bytes at most
    std::vector<ggml_tensor *> all;       // the network's weights, the small ones first
    std::vector<build_t> graphs;          // those of prepare()
    bool goes_ahead = false;              // the cards have room for the parts of two pieces
};
