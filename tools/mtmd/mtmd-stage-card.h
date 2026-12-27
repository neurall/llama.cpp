#pragma once

#include "mtmd-stage.h"
#include "mtmd-model.h"
#include "mtmd-subcontext.h"

#include <functional>
#include <map>
#include <memory>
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

    explicit mtmd_stage_card(mtmd_backends & backends) : backends(backends) {}

    // without a pool the weights lie on the card from the start
    bool pooled() const { return mtmd_pool_on(device()); }

    // creates the part `name` with copies of the weights of the model whose names begin with one of the prefixes
    void add_weights(const std::string & name, const mtmd_model & model, const std::vector<std::string> & prefixes);

    size_t bytes(const std::string & name) const;

    // bytes of work memory of the largest of these graphs, as if all parts had their places
    size_t measure(const std::vector<std::function<ggml_cgraph * ()>> & builds);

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

    ggml_backend_dev_t device() const { return ggml_backend_get_device(backends.backend); }
};

// fills tensors from the model file, past the page cache: pairs of a tensor and its offset in the file. Throws when the file cannot be read
void mtmd_read_from_drive(const std::string & path, std::vector<std::pair<ggml_tensor *, size_t>> tensors, ggml_backend_dev_t dev);
