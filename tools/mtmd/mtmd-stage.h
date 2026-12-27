#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

// !!! Internal header, to be used by mtmd only !!!

// A picture, video or sound model works in stages (text encoder, network, decoder) that take turns in the same memory of a card.
// Here is only the arithmetic, nothing is allocated.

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

// room: bytes that the card can give to the draft and all stages together
// draft: bytes of the draft of the text model at the front of the room, held: bytes of weights that lie there from the stages before
static inline mtmd_stage_plan mtmd_stage_decide(const mtmd_stage & s, size_t room, size_t draft, size_t held) {
    const size_t all = s.all_weights();
    for (bool small : { false, true }) {
        if (small && s.work_min == 0) {
            break;
        }
        mtmd_stage_plan res;
        res.small_work = small;
        const size_t fixed = (small ? s.work_min : s.work) + s.kept;
        if (fixed + all <= room) {
            res.draft_leaves = draft + fixed + all > room;
            res.mode = (res.draft_leaves ? 0 : draft) + held + fixed + all <= room ? MTMD_STAGE_STAY : MTMD_STAGE_OVERWRITE;
            return res;
        }
        // the most layers that can stay beside the ring that the others need; a ring for fewer than three layers would hold them all
        // the draft leaves: it is copied once, a layer of this stage in every call
        for (size_t n_stream = 3; n_stream <= s.layers.size(); n_stream++) {
            const size_t ring = 2 * *std::max_element(s.layers.begin(), s.layers.begin() + n_stream);
            size_t stay = 0;
            for (size_t i = n_stream; i < s.layers.size(); i++) {
                stay += s.layers[i];
            }
            if (fixed + s.weights + stay + ring <= room) {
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

// which stages keep no copy of their weights in RAM and are read from the drive each time: none when all fit into `ram` bytes,
// else the largest of those that run once, until the rest fits. A stage that runs often always keeps its copy
static inline std::vector<bool> mtmd_stage_from_drive(const std::vector<mtmd_stage> & stages, size_t ram) {
    std::vector<bool> res(stages.size(), false);
    size_t sum = 0;
    for (const auto & s : stages) {
        sum += s.all_weights();
    }
    while (sum > ram) {
        size_t best = stages.size();
        for (size_t i = 0; i < stages.size(); i++) {
            if (!res[i] && stages[i].n_calls == 1 && (best == stages.size() || stages[i].all_weights() > stages[best].all_weights())) {
                best = i;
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
