#pragma once

#include "ggml.h"
#include "ggml-cpp.h"
#include "mtmd-model.h"
#include "mtmd-subcontext.h"

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

// !!! Internal header, to be used by mtmd only !!!

// Picture generation with Qwen-Image-2.1, ported from stable-diffusion.cpp (see licenses/)

// noise levels of the flow-matching steps for a picture of n_tokens latent tokens: n_steps values falling from 1, then 0
std::vector<float> mtmd_gen_image_sigmas(int n_steps, int n_tokens);

// a run of tokens in the sequence of the image model that sees everything before it: a text is causal, a picture sees all of itself
struct mtmd_gen_image_segment {
    int start;
    int end;
    int text_start; // first row of the text encoder that belongs to it
    int image;      // -1 = text, else the index of the picture
};

// the sequence of the image model: the encoded prompt with the input pictures in their places, then the picture to make
struct mtmd_gen_image_layout {
    std::vector<mtmd_gen_image_segment> segments;
    std::vector<int32_t> pos[3]; // rope positions of each token: time, row, column
    int n_prefix = 0;            // tokens before the picture to make

    int n_tokens() const { return (int) pos[0].size(); }
};

// slots: one value for each row of the text encoder, 0 = text, i = the i-th input picture (from 1)
// sizes: rows and columns of latent tokens of the input pictures, the picture to make comes last
// throws when the slots do not match the pictures; four latent tokens take the place of one row
mtmd_gen_image_layout mtmd_gen_image_layout_build(const std::vector<int32_t> & slots, const std::vector<std::pair<int, int>> & sizes);

// normal noise as torch draws it with a new generator on a CUDA card: Philox4x32-10 with a counter per value, so a seed gives the same noise on every system
std::vector<float> mtmd_gen_image_philox(uint64_t seed, size_t n);

// [tokens] per channel to [channels] per token
std::vector<float> mtmd_gen_image_pack(const std::vector<float> & planes, int n_channels);

// builds the graphs, the weights are looked up by name
struct mtmd_graph_qwen_image {
    static constexpr int n_channels  = 64; // values of a latent token
    static constexpr int n_downscale = 16; // pixels per latent token in each direction

    const mtmd_model & model;
    ggml_context_ptr ctx0_ptr;
    ggml_context * ctx0;
    ggml_cgraph * gf;

    explicit mtmd_graph_qwen_image(const mtmd_model & model);

    // "inp_pixels" [width, height, 4] in [-1, 1] to "out" [n_channels, tokens]
    ggml_cgraph * build_encode(int width, int height);
    // "inp_latent" [n_channels, tokens] to "out" [width, height, 4] in [-1, 1]
    ggml_cgraph * build_decode(int width, int height);
    // one pass of the image model: "inp_latent" (the input pictures, then the noisy picture), "inp_text", "inp_time", "inp_pos_*" and "inp_mask_*"
    // to "out", the velocity of the noisy picture [n_channels, tokens]
    ggml_cgraph * build_velocity(const mtmd_gen_image_layout & layout, int n_text);

private:
    ggml_tensor * weight(const std::string & name) const;
    ggml_tensor * input(ggml_type type, const char * name, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1) const;
    ggml_cgraph * finish(ggml_tensor * out) const;

    ggml_tensor * conv(ggml_tensor * x, const std::string & name, int stride = 1, int pad = 1) const;
    ggml_tensor * norm(ggml_tensor * x, const std::string & name) const;
    ggml_tensor * resnet(ggml_tensor * x, const std::string & name) const;
    ggml_tensor * middle(ggml_tensor * x, const std::string & name) const;
    ggml_tensor * avg_down(ggml_tensor * x, int64_t n_out, int factor_t, int factor_s) const;
    ggml_tensor * dup_up(ggml_tensor * x, int64_t n_out, int factor_t) const;
};

// runs the graphs on the shared backends, not thread-safe
struct mtmd_gen_image_runner {
    const mtmd_model & model;
    mtmd_backends & backends;
    int n_threads;

    // rgba: width * height * 4 bytes, both sides a multiple of 16
    bool encode(const uint8_t * rgba, int width, int height, std::vector<float> & latent);
    bool decode(const std::vector<float> & latent, int width, int height, std::vector<uint8_t> & rgba);

    // latent: the input pictures, then the noisy picture; time in [0, 1]
    bool velocity(const mtmd_gen_image_layout & layout, const std::vector<float> & latent, const float * text, int n_text, float time, std::vector<float> & out);

private:
    using inputs = std::vector<std::pair<std::string, std::pair<const void *, size_t>>>;
    bool compute(const std::function<ggml_cgraph * ()> & build, const inputs & inp, std::vector<float> & out);
};
