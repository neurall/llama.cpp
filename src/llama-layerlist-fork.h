#pragma once
// fork: the layers of a network as a list of its weight tensors. The code that moves dense layers between RAM and the cards works on this list and never on the network
// itself, so a text model, a picture or video network and a sound model all go through the same code: a dense layer is a dense layer.
// The list is made once at the load and once when the pool starts, never for a token or a graph, and its user drops it before it returns: nothing keeps one, so none
// outlives its owner. A tensor's data, buffer and size are not copied into it, they are read from the tensor when they are used: the buffers change between the load
// and the start of the pool.
// test: tests/test-layerlist-fork.cpp
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <string>
#include <unordered_set>
#include <vector>

struct llama_layer_tensor_fork {
    ggml_tensor * t;
    int           il;    // its layer, -1: it belongs to none (the token table, the output)
    int           fd;    // the file its bytes lie in, for direct reads, -1: not known. The owner opened it and closes it
    size_t        off;   // where they start there
};

struct llama_layer_list_fork {
    const void *                         owner = nullptr;   // the network, only to tell it from another one
    std::string                          section;           // its section of the profile, "": none
    std::vector<ggml_backend_dev_t>      devs;              // the cards it runs on
    std::vector<size_t>                  beside;            // per card: bytes the pool keeps for something else of this network (the two-card split's copies). Empty: none
    std::vector<ggml_backend_dev_t>      layer_dev;         // per layer: the device that holds it, the draft's layers at the end included
    int                                  n_layer = 0;       // the layers without the draft's
    bool                                 ram_fixed = false; // every tensor keeps its place in RAM (or in the file) while it is on the card: leaving copies nothing. The
                                                            // tensors get their blocks in the order of the list then, the most wanted first; else the last layers come first
    std::vector<llama_layer_tensor_fork> tensors;           // in the order of the network's own table: which of them get a block depends on it

    // a tensor that two layers use is in the list once, with the layer it was added for first
    void add(ggml_tensor * t, int il, int fd, size_t off) {
        if (t && seen.insert(t).second) { tensors.push_back({ t, il, fd, off }); }
    }
    // the device of a tensor's layer, nullptr: it belongs to no layer
    ggml_backend_dev_t dev_of(const llama_layer_tensor_fork & e) const { return e.il >= 0 && e.il < (int) layer_dev.size() ? layer_dev[(size_t) e.il] : nullptr; }

private:
    std::unordered_set<const ggml_tensor *> seen;
};

// the layer a tensor's name tells: N of "<prefix>N.<rest>", -1 when it has another form
static inline int llama_layer_of_name_fork(const std::string & name, const std::string & prefix) {
    int il = -1;
    if (name.compare(0, prefix.size(), prefix) != 0 || sscanf(name.c_str() + prefix.size(), "%d", &il) != 1 || il < 0) { return -1; }
    const std::string pre = prefix + std::to_string(il) + ".";
    return name.compare(0, pre.size(), pre) == 0 ? il : -1;
}
