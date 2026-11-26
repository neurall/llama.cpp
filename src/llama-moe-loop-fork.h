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
