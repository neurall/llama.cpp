#pragma once

#include "ggml-backend.h"

#include <algorithm>
#include <numeric>
#include <string>
#include <vector>

// !!! Internal header, to be used by mtmd only !!!

// how the matrices of a picture or video network are cut over several cards, for the matrix split of the text models (ggml-matrix-split-fork.h):
// q, k, v and the first matrix of an MLP by output rows, the matrix behind them by input columns, whole heads on a card; all else is the same on every card

struct mtmd_split_rule {
    int     axis       = -1; // -1: not cut
    int     n_segments = 1;  // 2: gate and up in one matrix, each of them is cut
    int64_t unit       = 1;  // what stays together
};

// name: of a weight of the network, n: its first size. d_head: size of a head, block: the largest block of the quantized types of the model
static inline mtmd_split_rule mtmd_split_rule_of(const std::string & name, int64_t n, int64_t d_head, int64_t block) {
    auto ends = [&](const char * tail) {
        const std::string t = tail;
        return name.size() >= t.size() && name.compare(name.size() - t.size(), t.size(), t) == 0;
    };
    const int64_t heads = std::lcm(d_head, block);
    // by the whole name of the layer: LTX's audio_to_video_attn has heads of another size and a gate for each of them, its attn1 is not cut either
    const bool    attn  = name.find(".attn.") != std::string::npos || name.find(".self_attn.") != std::string::npos || name.find(".cross_attn.") != std::string::npos;
    if (attn) {
        for (const char * m : { ".q", ".k", ".v", ".to_q", ".to_k", ".to_v" }) {
            if (ends((std::string(m) + ".weight").c_str())) { return { 1, 1, heads }; }
            if (ends((std::string(m) + ".bias").c_str()))   { return { 0, 1, heads }; }
        }
        if ((ends(".norm_q.weight") || ends(".norm_k.weight")) && n > d_head) { // a norm over all heads together
            return { 0, 1, heads };
        }
        if (ends(".o.weight") || ends(".to_out.0.weight")) {
            return { 0, 1, heads };
        }
    }
    if (ends(".ffn.0.weight"))          { return { 1, 1, block }; }
    if (ends(".ffn.0.bias"))            { return { 0, 1, block }; }
    if (ends(".img_mlp.gate_up.weight")) { return { 1, 2, block }; }
    if (ends(".ffn.2.weight") || ends(".img_mlp.out.weight")) {
        return { 0, 1, block };
    }
    return {};
}

// n values in units over the cards by their shares, the last card with a share takes the rest
static inline std::vector<int64_t> mtmd_split_counts(int64_t n, int64_t unit, const std::vector<float> & shares) {
    std::vector<int64_t> res(shares.size(), 0);
    const float   sum   = std::accumulate(shares.begin(), shares.end(), 0.0f);
    const int64_t units = n / unit;
    int64_t given = 0;
    float   until = 0.0f;
    size_t  last  = 0;
    for (size_t j = 0; j < shares.size(); j++) {
        until += shares[j];
        const int64_t end = std::min<int64_t>(units, (int64_t) (until / sum * units + 0.5f));
        res[j] = (end - given) * unit;
        given  = end;
        last   = shares[j] > 0.0f ? j : last;
    }
    res[last] += n - given * unit;
    return res;
}

static inline ggml_backend_meta_split_state mtmd_split_state(const mtmd_split_rule & rule, int64_t n, const std::vector<float> & shares) {
    ggml_backend_meta_split_state st = {};
    st.axis       = rule.axis < 0 ? GGML_BACKEND_SPLIT_AXIS_UNKNOWN : (ggml_backend_meta_split_axis) rule.axis;
    st.n_segments = rule.axis < 0 ? 1 : rule.n_segments;
    st.nr[0]      = 1;
    for (int s = 0; rule.axis >= 0 && s < rule.n_segments; s++) {
        const auto counts = mtmd_split_counts(n / rule.n_segments, rule.unit, shares);
        std::copy(counts.begin(), counts.end(), st.ne + s * shares.size());
        st.nr[s] = 1;
    }
    return st;
}
