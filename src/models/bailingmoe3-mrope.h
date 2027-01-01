#pragma once

#include "ggml.h"

#include <algorithm>
#include <array>
#include <cmath>

class llm_graph_result;
struct llama_cparams;
struct llama_hparams;
struct llama_rope_params;

ggml_tensor * bailingmoe3_build_mrope_factors(ggml_context * ctx, llm_graph_result * res, const llama_hparams & hparams,
        const llama_cparams & cparams);
ggml_tensor * bailingmoe3_build_mrope(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * pos, ggml_tensor * factors,
        const llama_hparams & hparams, const llama_rope_params & rp);

// M-RoPE of the VL models: the original code turns the first h + w rope pairs alternately with the height and the width
// position and the last t pairs with the temporal one, and pair i keeps frequency i. ggml has contiguous sections
// [t, h, w], so the pairs are moved into those sections and every slot gets the frequency of the pair it holds.
// Text has t = h = w and comes out the same either way.
static inline int bailingmoe3_mrope_pair(int slot, const std::array<int, GGML_MROPE_SECTIONS> & sections) {
    const int t = sections[0];
    const int h = sections[1];
    const int w = sections[2];

    return slot < t ? h + w + slot : slot < t + h ? 2*(slot - t) : 2*(slot - t - h) + 1;
}

// what ggml divides the frequency of a slot by, n is the number of pairs
static inline float bailingmoe3_mrope_factor(int slot, const std::array<int, GGML_MROPE_SECTIONS> & sections, float freq_base, int n) {
    return std::pow(freq_base, (float) (bailingmoe3_mrope_pair(slot, sections) - slot)/n);
}

// YaRN's correction dimensions and ramp use the original pair index.
static inline float bailingmoe3_mrope_yarn_scale(int pair, int n, int n_ctx_orig, float freq_base,
        float freq_scale, float ext_factor, float beta_fast, float beta_slow) {
    const auto corr_dim = [=](float beta) {
        return n * std::log(n_ctx_orig / (beta * 6.28318530718f)) / std::log(freq_base);
    };
    const float low  = std::max(0.0f, std::floor(corr_dim(beta_fast)));
    const float high = std::min(float(2*n - 1), std::ceil(corr_dim(beta_slow)));
    const float mix = ext_factor * (1.0f - std::clamp((pair - low)/std::max(0.001f, high - low), 0.0f, 1.0f));
    return freq_scale * (1.0f - mix) + mix;
}

// x: [n_rot, n_head, n_tokens], both halves in pair order -> both halves in slot order
static inline ggml_tensor * bailingmoe3_mrope_slots(ggml_context * ctx, ggml_tensor * x, const std::array<int, GGML_MROPE_SECTIONS> & sections) {
    const int64_t n_t  = sections[0];
    const int64_t n_hw = sections[1] + sections[2];
    const int64_t half = x->ne[0]/2;
    const size_t  ts   = ggml_element_size(x);

    ggml_tensor * res = nullptr;
    for (int i = 0; i < 2; ++i) {
        ggml_tensor * t  = ggml_view_3d(ctx, x, n_t,  x->ne[1], x->ne[2], x->nb[1], x->nb[2], (i*half + n_hw)*ts);
        ggml_tensor * hw = ggml_view_3d(ctx, x, n_hw, x->ne[1], x->ne[2], x->nb[1], x->nb[2], i*half*ts);
        hw = ggml_reshape_4d(ctx, ggml_cont(ctx, hw), 2, n_hw/2, x->ne[1], x->ne[2]);
        hw = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, hw, 1, 0, 2, 3)), n_hw, x->ne[1], x->ne[2]);
        ggml_tensor * cur = ggml_concat(ctx, ggml_cont(ctx, t), hw, 0);
        res = res ? ggml_concat(ctx, res, cur, 0) : cur;
    }
    return res;
}
