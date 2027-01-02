#pragma once

#include "mtmd-stage.h"
#include "mtmd-model.h"
#include "mtmd-parts.h"
#include "mtmd-subcontext.h"

#include <future>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

// !!! Internal header, to be used by mtmd only !!!

// the memory of the stages on a real card: a place in the pool of the text model, or a buffer of its own on a card without a pool

// tensors that take a place together: the weights of a stage, or what it keeps beside its graphs
struct mtmd_stage_part {
    ggml_context_ptr ctx;
    std::map<std::string, ggml_tensor *> tensors; // weights by their name in the file
    std::function<void()> fill;                   // called when they have a place, nullptr: their content is undefined
};

struct mtmd_stage_card : mtmd_stage_memory {
    std::map<std::string, mtmd_stage_part> parts;
    std::set<const ggml_tensor *> ahead; // weights that wait in RAM by the planner's decision: each graph gets them while it computes

    explicit mtmd_stage_card(mtmd_backends & backends) : backends(backends) {}
    ~mtmd_stage_card() { close(); } // the pool names the weights of this model

    // without a pool the weights lie where they were loaded
    bool pooled() const { return !on_cpu && mtmd_pool_on(device()); }

    // the pool is made for these stages, no chat model has one: their weights are laid out in it by the code that moves the layers of the text models
    bool layered() const;
    // lays out the pool for the stage i (prefixes: of the names of the weights of each stage) and its part "kept", the weights of the other stages behind it
    // as far as there is room. false: no room for it in this size. whole: all its weights lie on the card
    bool lay(const mtmd_model & model, const std::vector<std::vector<std::string>> & prefixes, size_t i, const std::vector<std::function<ggml_cgraph * ()>> & builds, bool & whole);
    // bytes of the stage's weights that such a layout leaves in RAM: each graph reads them from there. SIZE_MAX: no room for it in this size
    size_t sent(const mtmd_model & model, const std::vector<std::vector<std::string>> & prefixes, size_t i, const std::vector<std::function<ggml_cgraph * ()>> & builds);
    size_t waiting(const mtmd_model & model, const std::string & prefix) const; // bytes of `ahead` with such names
    // all weights of these names lie on the card, and the stage has room in front of them: lay() has nothing to do
    bool stands(const mtmd_model & model, const std::vector<std::string> & prefixes, const std::vector<std::function<ggml_cgraph * ()>> & builds);
    // the same card laid out by mtmd_lane_cards, which leaves `bytes` free at the front of its pool; 0: no longer. Its owner closes it
    void share(size_t bytes) { is_laid = bytes > 0; has_pool = false; front = bytes; }
    // the weights are at their own places again; the memory of the pool stays
    void lift();
    // the same, and the memory of the pool goes back to the card
    void close();

    bool on_cpu = false; // the stage that runs has no way on the card

    // creates the part `name` with copies of the weights of the model whose names begin with one of the prefixes
    void add_weights(const std::string & name, const mtmd_model & model, const std::vector<std::string> & prefixes);

    size_t bytes(const std::string & name) const;

    // bytes of work memory of the largest of these graphs, as if all parts had their places, with the places for the weights that go ahead when these have room too
    size_t measure(const std::vector<std::function<ggml_cgraph * ()>> & builds);
    // the same with those places in any case, or without them
    size_t measure(const std::vector<std::function<ggml_cgraph * ()>> & builds, bool places) { return measure_up_to(builds, places ? SIZE_MAX / 2 : 0); }

    bool fits(size_t bytes) override;
    bool take(const std::string & name) override;
    void give_back() override;

private:
    struct place {
        mtmd_stage_part * part = nullptr;
        std::unique_ptr<mtmd_pool_hold> hold; // with a pool
        ggml_backend_buffer_ptr buf;          // without a pool
    };

    mtmd_backends & backends;
    std::vector<place> places;

    bool   is_laid  = false;
    bool   has_pool = false; // of this kind
    size_t laid_for = 0;     // the stage
    size_t front    = 0;

    // the weights of a stage that belong on the card, the small ones first
    std::vector<ggml_tensor *> weights_of(const mtmd_model & model, const std::vector<std::string> & prefixes) const;
    // the layout for a stage with these weights and its part "kept"; the weights are in RAM. false: no room
    bool plan(const std::vector<ggml_tensor *> & own, const std::vector<std::function<ggml_cgraph * ()>> & builds, mtmd_stage_layout & l, size_t & weights);

    size_t measure_up_to(const std::vector<std::function<ggml_cgraph * ()>> & builds, size_t cap);
    ggml_backend_dev_t device() const { return ggml_backend_get_device(backends.backend); }
};

// fills tensors from the model file, past the page cache: pairs of a tensor and its offset in the file. Throws when the file cannot be read
void mtmd_read_from_drive(const std::string & path, std::vector<std::pair<ggml_tensor *, size_t>> tensors, ggml_backend_dev_t dev);

// The weights of a picture model on their way into pinned RAM while something else starts (the text encoder and its pool): what is used of its files, and the converted tensors.
// mtmd_model_load takes them for the same file and gives each tensor its place in `buf`
struct mtmd_ahead {
    std::string path;
    std::shared_ptr<mtmd_parts> parts;
    std::vector<mtmd_parts::piece> pieces;
    size_t size = 0;  // of all pieces
    char * base = nullptr;
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buf;
    std::shared_future<bool> placed; // buf is there, or no memory for it
    std::shared_future<void> reading;
    char * place(size_t offset) const; // of a tensor with that offset in parts
    ~mtmd_ahead();
};
// ram_free: what the weights may take; a larger file is not read ahead
// n_text: of the text encoder, whose weights wait in pinned RAM too between two pictures. The pool leaves room on the card for the page tables of both
void mtmd_ahead_start(const std::string & path, size_t ram_free, size_t n_text);
// frees what nobody took. A program calls it before it ends: later, at the end of the process, the card's runtime that gave the memory is gone
void mtmd_ahead_drop();
// the bytes that are taken already for this file
size_t mtmd_ahead_size(const std::string & path);
// null: nothing was read ahead for this file
std::unique_ptr<mtmd_ahead> mtmd_ahead_take(const std::string & path);
