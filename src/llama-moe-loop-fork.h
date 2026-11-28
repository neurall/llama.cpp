#pragma once
// fork: layer slots that share expert tensors (a looped model: inkling2_loop runs layers 6..17 three times a pass, its slots 24..47 are copies of them,
// layers[il] = layers[layer_phys(il)]). The expert cache took a cache layer per slot: 24 of Inkling 2 Mini's 48 were never read (the graph's lookup by tensor
// found the last), their boot experts held 768 blocks the stream could not take ("cstream: layer 20 finds too few blocks", 2026-11-26). One cache layer per
// tensor: each slot's owner is the first slot with the same expert tensor (-1: no experts there).
// test: tests/test-moe-loop-fork.cpp

#include <unordered_map>
#include <vector>

static inline std::vector<int> expert_slot_owner_fork(const std::vector<const void *> & ups) {
    std::vector<int> own(ups.size(), -1);
    std::unordered_map<const void *, int> first;
    for (size_t i = 0; i < ups.size(); ++i) {
        if (ups[i]) { own[i] = first.emplace(ups[i], (int) i).first->second; }
    }
    return own;
}

// the runs a graph makes of each owner slot's experts (0 for a slot that is not an owner)
static inline std::vector<int> expert_slot_runs_fork(const std::vector<int> & own) {
    std::vector<int> n(own.size(), 0);
    for (int o : own) { if (o >= 0 && (size_t) o < n.size()) { n[(size_t) o]++; } }
    return n;
}

// How a later run of a looped layer (a slot whose experts an earlier slot owns) computes its experts. Until 2026-11-28 every later run in a prompt pass took the
// plain path. The prompt chain and the decode chain read the layer's blocks at every run: the prompt chain uploads what the blocks lost since the run before
// (pp_upload by the run's own picks), the decode chain computes what they miss on the host. A stream pass keeps the plain path: its ring has one entry per
// layer, the first run's, and gives that entry's blocks to the layers after it. --moe loop-plain=1: the old rule.
enum llama_loop_path_fork { LOOP_PATH_CACHE, LOOP_PATH_PLAIN };
static inline llama_loop_path_fork llama_moe_loop_path_of_fork(bool later_run, bool prompt, bool stream, bool loop_plain) {
    if (!later_run || (!prompt && !stream)) { return LOOP_PATH_CACHE; }   // the layer's own slot, or a decode step
    if (loop_plain || stream) { return LOOP_PATH_PLAIN; }
    return LOOP_PATH_CACHE;
}
