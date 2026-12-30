#pragma once
// fork: how many layers of a model have to be on a GPU: one rule for the prompts of text models and encoders, pictures, video and sound

#include <algorithm>

// Auto layer offload: a layer waits in RAM when the link brings the next one in no more time than the GPU computes this one. Then two have to be there, the one that computes
// and the next one; else each layer that waits costs the difference in every run and all that have room stay. The same rule for text, pictures, video and sound
struct layer_need {
    double layer   = 0.0; // bytes of the largest layer
    int    layers  = 0;
    double outside = 0.0; // bytes of the weights of no layer, they are read once a run
    double state   = 0.0;
    double work    = 0.0; // without the places of weights on their way

    static constexpr int LEAST = 2;

    // compute: seconds of a run with all weights there
    bool offload(double compute, double link) const { return layers > LEAST && link > 0.0 && compute > 0.0 && layer / link <= compute / layers; }
    int  stay(double compute, double link) const { return offload(compute, link) ? LEAST : layers; }
    // seconds that a run with `on_card` layers there waits for the others: sending hides behind computing, only what is left of it counts. compute 0: not known, all of it counts
    double waits(double on_card, double compute, double link) const { return (layers - on_card) * std::max(0.0, layer / link - compute / layers); }
    // bytes that this GPU needs for the request. The outside weights are sent too when that takes less than 1 % of a run
    double bytes(double compute, double link) const {
        const bool sent = offload(compute, link) && outside / link < 0.01 * compute;
        return stay(compute, link) * layer + (sent ? 0.0 : outside) + state + work;
    }
};
